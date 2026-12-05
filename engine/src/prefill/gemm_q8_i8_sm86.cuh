// src/prefill/gemm_q8_i8_sm86.cuh - SM86/SM89/SM120 fast Q8_0 & BF16 dense prefill via fused INT8 IMMA.16832 / FP16 TC.
#pragma once

#if !defined(__HIPCC__)

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::q8_tc {

inline int mode() {
    static const int m = []() {
        const char* e = std::getenv("STRATA_PF_Q8_TC");
        if (!e || !*e) return 0;
        return std::atoi(e);
    }();
    return m;
}

// ---------- Vectorized Quantizers (Q8_0 / FP16 / BF16 -> row-wise int8 + float scale) ----------

__global__ void __launch_bounds__(256) q8_0_to_row_i8_kernel(const uint8_t* __restrict__ W,
                                                             int8_t* __restrict__ wq,
                                                             float* __restrict__ sw,
                                                             int N, int K) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= N) return;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* row = W + (int64_t) r * nb * 34;

    float amax = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint16_t dh = *reinterpret_cast<const uint16_t*>(row + b * 34);
        amax = fmaxf(amax, fabsf(__half2float(__ushort_as_half(dh))) * 127.0f);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lane == 0) sw[r] = scale;

    int8_t* dst = wq + (int64_t) r * K;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + b * 34;
        const float ratio = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp))) * inv;
        const int8_t q = (int8_t) bp[2 + lane];
        int v = __float2int_rn((float) q * ratio);
        v = max(-127, min(127, v));
        dst[b * 32 + lane] = (int8_t) v;
    }
}

template <bool IS_BF16>
__global__ void __launch_bounds__(256) act16_to_tok_i8_vec_kernel(const uint16_t* __restrict__ X,
                                                                  int8_t* __restrict__ xq,
                                                                  float* __restrict__ sx,
                                                                  int T, int K) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const uint4* src = reinterpret_cast<const uint4*>(X + (int64_t) t * K);
    const int n8 = K >> 3;

    float amax = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 v = src[i];
        if constexpr (IS_BF16) {
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f0 = __uint_as_float(u[j] << 16);
                const float f1 = __uint_as_float(u[j] & 0xffff0000u);
                amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
            }
        } else {
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h2[j]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lane == 0) sx[t] = scale;

    uint2* dst = reinterpret_cast<uint2*>(xq + (int64_t) t * K);
    for (int i = lane; i < n8; i += 32) {
        const uint4 v = src[i];
        int8_t q[8];
        if constexpr (IS_BF16) {
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f0 = __uint_as_float(u[j] << 16);
                const float f1 = __uint_as_float(u[j] & 0xffff0000u);
                q[2 * j]     = (int8_t) max(-127, min(127, __float2int_rn(f0 * inv)));
                q[2 * j + 1] = (int8_t) max(-127, min(127, __float2int_rn(f1 * inv)));
            }
        } else {
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h2[j]);
                q[2 * j]     = (int8_t) max(-127, min(127, __float2int_rn(f.x * inv)));
                q[2 * j + 1] = (int8_t) max(-127, min(127, __float2int_rn(f.y * inv)));
            }
        }
        dst[i] = *reinterpret_cast<uint2*>(q);
    }
}

// ---------- Fused IMMA.16832 G=K Kernel (198 TOPS on RTX 3090, 0 spills, 32 KB SMEM!) ----------

__device__ __forceinline__ uint32_t q8_smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void q8_cp16(void* s, const void* g) {
    uint32_t a = q8_smem_u32(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(g));
}
__device__ __forceinline__ void q8_ldm4(uint32_t r[4], const void* s) {
    uint32_t a = q8_smem_u32(s);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void q8_mma_s8_acc(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// BM=128 tokens, BN=128 outputs (or BN=64 for narrow N like hc_down N=320, router N=256!)
template <int BN>
__global__ void __launch_bounds__(256, 2) fused_i8_imma_gk_kernel(
    const int8_t* __restrict__ Xq, const float* __restrict__ sx,
    const int8_t* __restrict__ Wq, const float* __restrict__ sw,
    float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 128, BK = 64;
    static_assert(BN == 128 || BN == 64);
    constexpr int WN_WARPS = (BN == 128) ? 4 : 2;
    constexpr int WM_WARPS = 8 / WN_WARPS; // 2 (64 rows=4 MT) for BN=128; 4 (32 rows=2 MT) for BN=64
    constexpr int MT_W = (BM / WM_WARPS) / 16; // 4 or 2
    constexpr int NT_W = (BN / WN_WARPS) / 8;  // 4

    __shared__ alignas(16) int8_t sX[2][BM][BK];
    __shared__ alignas(16) int8_t sW[2][BN][BK];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = (WN_WARPS == 4) ? (warp >> 2) : (warp >> 1);
    const int wn = warp & (WN_WARPS - 1);
    const int g = lane >> 2, lt = lane & 3;

    // Swizzle block order in 8-wide T-strips for L2 locality
    const int grid_n = (int) ((N + BN - 1) / BN);
    const int grid_t = (int) ((T + BM - 1) / BM);
    const int bid = blockIdx.x + blockIdx.y * gridDim.x;
    constexpr int GROUP_T = 8;
    const int blocks_per_group = GROUP_T * grid_n;
    const int grp = bid / blocks_per_group;
    const int rem = bid - grp * blocks_per_group;
    const int gt_base = grp * GROUP_T;
    const int gt_size = min(GROUP_T, grid_t - gt_base);
    const int bx_n = rem / gt_size;
    const int by_t = gt_base + (rem - bx_n * gt_size);

    const int t0 = by_t * BM;
    const int n0 = bx_n * BN;

    const int c16 = (tid & 3) << 4;
    const int r_base = tid >> 2; // 0..63
    auto stage = [&](int ks, int buf) {
        const int64_t k_off = (int64_t) ks * BK + c16;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 64 + r_base;
            const int swz = c16 ^ ((r & 3) << 4);
            const int gt = t0 + r;
            if (gt < T) q8_cp16(&sX[buf][r][swz], Xq + (int64_t) gt * K + k_off);
            if constexpr (BN == 128) {
                const int gn = n0 + r;
                if (gn < N) q8_cp16(&sW[buf][r][swz], Wq + (int64_t) gn * K + k_off);
            }
        }
        if constexpr (BN == 64) {
            const int swz = c16 ^ ((r_base & 3) << 4);
            const int gn = n0 + r_base;
            if (gn < N) q8_cp16(&sW[buf][r_base][swz], Wq + (int64_t) gn * K + k_off);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    int32_t acc[MT_W][NT_W][4];
#pragma unroll
    for (int m = 0; m < MT_W; ++m)
#pragma unroll
        for (int n = 0; n < NT_W; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0;

    const int n_steps = (int) (K / BK);
    stage(0, 0);
    for (int ks = 0; ks < n_steps; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < n_steps) {
            stage(ks + 1, cur ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int k_off = sb * 32;
            uint32_t a[MT_W][4];
#pragma unroll
            for (int mt = 0; mt < MT_W; ++mt) {
                const int r = wm * (MT_W * 16) + mt * 16 + (lane & 15);
                const int col = k_off + ((lane >> 4) << 4);
                q8_ldm4(a[mt], &sX[cur][r][col ^ ((r & 3) << 4)]);
            }
            uint32_t b[2][4];
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                const int r = wn * 32 + nt2 * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int col = k_off + (((lane >> 3) & 1) << 4);
                q8_ldm4(b[nt2], &sW[cur][r][col ^ ((r & 3) << 4)]);
            }
#pragma unroll
            for (int mt = 0; mt < MT_W; ++mt) {
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    q8_mma_s8_acc(acc[mt][nt2 * 2 + 0], a[mt], &b[nt2][0]);
                    q8_mma_s8_acc(acc[mt][nt2 * 2 + 1], a[mt], &b[nt2][2]);
                }
            }
        }
        __syncthreads();
    }

    float sw_v[NT_W][2];
#pragma unroll
    for (int nt = 0; nt < NT_W; ++nt) {
        const int c = n0 + wn * 32 + nt * 8 + lt * 2;
        if (c + 1 < N) {
            const float2 w2 = *reinterpret_cast<const float2*>(sw + c);
            sw_v[nt][0] = w2.x; sw_v[nt][1] = w2.y;
        } else {
            sw_v[nt][0] = (c < N) ? sw[c] : 0.0f;
            sw_v[nt][1] = 0.0f;
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT_W; ++mt) {
        const int r0 = t0 + wm * (MT_W * 16) + mt * 16 + g;
        const int r1 = r0 + 8;
        const float x0 = (r0 < T) ? sx[r0] : 0.0f;
        const float x1 = (r1 < T) ? sx[r1] : 0.0f;
#pragma unroll
        for (int nt = 0; nt < NT_W; ++nt) {
            const int c = n0 + wn * 32 + nt * 8 + lt * 2;
            if (r0 < T && c + 1 < N) {
                *reinterpret_cast<float2*>(Y + (int64_t) r0 * ldy + c) =
                    make_float2((float) acc[mt][nt][0] * (x0 * sw_v[nt][0]),
                                (float) acc[mt][nt][1] * (x0 * sw_v[nt][1]));
            } else if (r0 < T && c < N) {
                Y[(int64_t) r0 * ldy + c] = (float) acc[mt][nt][0] * (x0 * sw_v[nt][0]);
            }
            if (r1 < T && c + 1 < N) {
                *reinterpret_cast<float2*>(Y + (int64_t) r1 * ldy + c) =
                    make_float2((float) acc[mt][nt][2] * (x1 * sw_v[nt][0]),
                                (float) acc[mt][nt][3] * (x1 * sw_v[nt][1]));
            } else if (r1 < T && c < N) {
                Y[(int64_t) r1 * ldy + c] = (float) acc[mt][nt][2] * (x1 * sw_v[nt][0]);
            }
        }
    }
#endif
}

template <bool X_IS_BF16, bool W_IS_BF16>
inline bool run_fused_i8_imma(const uint16_t* X, const void* W_src, float* Y,
                              int64_t T, int64_t N, int64_t K, int64_t ldy,
                              uint16_t* scratch, int64_t scratch_elems, cudaStream_t st) {
    if ((K & 63) != 0 || (N & 1) != 0 || (ldy & 1) != 0 || T <= 0 || N <= 0 || K <= 0) return false;
    const size_t cap = (size_t) scratch_elems * 2;
    const auto up256 = [](size_t x) { return (x + 255u) & ~255u; };
    const size_t wi8_bytes = up256((size_t) N * (size_t) K);
    const size_t sw_bytes  = up256((size_t) N * sizeof(float));
    if (wi8_bytes + sw_bytes + 4096u >= cap) return false;

    const size_t avail_for_x = cap - wi8_bytes - sw_bytes;
    const int64_t max_ts = (int64_t) ((avail_for_x - 512u) / (size_t) (K + 4));
    if (max_ts < 128) return false;
    const int64_t ts_step = std::min<int64_t>(T, max_ts & ~127ll);
    if (ts_step <= 0) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(scratch);
    int8_t* wi8 = reinterpret_cast<int8_t*>(base);
    float* sw = reinterpret_cast<float*>(base + wi8_bytes);
    int8_t* xi8 = reinterpret_cast<int8_t*>(base + wi8_bytes + sw_bytes);
    float* sx = reinterpret_cast<float*>(base + wi8_bytes + sw_bytes + up256((size_t) ts_step * (size_t) K));

    if constexpr (W_IS_BF16) {
        act16_to_tok_i8_vec_kernel<true><<<(unsigned) ((N + 7) / 8), 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(W_src), wi8, sw, (int) N, (int) K);
    } else {
        q8_0_to_row_i8_kernel<<<(unsigned) ((N + 7) / 8), 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(W_src), wi8, sw, (int) N, (int) K);
    }

    const bool use_bn64 = (N < 1024);
    for (int64_t t0 = 0; t0 < T; t0 += ts_step) {
        const int64_t tn = std::min<int64_t>(ts_step, T - t0);
        act16_to_tok_i8_vec_kernel<X_IS_BF16><<<(unsigned) ((tn + 7) / 8), 256, 0, st>>>(
            X + t0 * K, xi8, sx, (int) tn, (int) K);
        if (use_bn64) {
            dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((tn + 127) / 128));
            fused_i8_imma_gk_kernel<64><<<grid, 256, 0, st>>>(xi8, sx, wi8, sw, Y + t0 * ldy, tn, N, K, ldy);
        } else {
            dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((tn + 127) / 128));
            fused_i8_imma_gk_kernel<128><<<grid, 256, 0, st>>>(xi8, sx, wi8, sw, Y + t0 * ldy, tn, N, K, ldy);
        }
    }
    return true;
}

// ---------- Mode 1/2 helpers kept for A/B comparison ----------

__global__ void __launch_bounds__(256) scale_i32_inplace_vec4_kernel(int32_t* __restrict__ Y,
                                                                     const float* __restrict__ sw,
                                                                     const float* __restrict__ sx,
                                                                     int T, int N, int ldy) {
    const int n4 = N >> 2;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) T * n4;
    if (idx >= tot) return;
    const int t = (int) (idx / n4);
    const int c4 = (int) (idx - (int64_t) t * n4);
    const float xt = __ldg(sx + t);
    const float4 wv = reinterpret_cast<const float4*>(sw)[c4];
    int4* yp = reinterpret_cast<int4*>(Y + (int64_t) t * ldy) + c4;
    const int4 iv = *yp;
    float4 fv;
    fv.x = (float) iv.x * (wv.x * xt);
    fv.y = (float) iv.y * (wv.y * xt);
    fv.z = (float) iv.z * (wv.z * xt);
    fv.w = (float) iv.w * (wv.w * xt);
    *reinterpret_cast<float4*>(yp) = fv;
}

inline bool run_cublas_i8(cublasHandle_t handle, const uint16_t* X, const void* W_blocks, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy,
                          uint16_t* scratch, int64_t scratch_elems, cudaStream_t st) {
    if ((N & 3) != 0 || (ldy & 3) != 0 || (K & 31) != 0 || T <= 0 || N <= 0 || K <= 0) return false;
    const size_t cap = (size_t) scratch_elems * 2;
    const auto up256 = [](size_t x) { return (x + 255u) & ~255u; };
    const size_t wi8_bytes = up256((size_t) N * (size_t) K);
    const size_t sw_bytes  = up256((size_t) N * sizeof(float));
    if (wi8_bytes + sw_bytes + 4096u >= cap) return false;
    const size_t avail_for_x = cap - wi8_bytes - sw_bytes;
    const int64_t max_ts = (int64_t) ((avail_for_x - 512u) / (size_t) (K + 4));
    if (max_ts < 64) return false;
    const int64_t ts_step = std::min<int64_t>(T, max_ts & ~15ll);
    if (ts_step <= 0) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(scratch);
    int8_t* wi8 = reinterpret_cast<int8_t*>(base);
    float* sw = reinterpret_cast<float*>(base + wi8_bytes);
    int8_t* xi8 = reinterpret_cast<int8_t*>(base + wi8_bytes + sw_bytes);
    float* sx = reinterpret_cast<float*>(base + wi8_bytes + sw_bytes + up256((size_t) ts_step * (size_t) K));

    q8_0_to_row_i8_kernel<<<(unsigned) ((N + 7) / 8), 256, 0, st>>>(
        reinterpret_cast<const uint8_t*>(W_blocks), wi8, sw, (int) N, (int) K);

    const int32_t alpha = 1, beta = 0;
    for (int64_t t0 = 0; t0 < T; t0 += ts_step) {
        const int64_t tn = std::min<int64_t>(ts_step, T - t0);
        act16_to_tok_i8_vec_kernel<false><<<(unsigned) ((tn + 7) / 8), 256, 0, st>>>(
            X + t0 * K, xi8, sx, (int) tn, (int) K);
        cublasStatus_t cst = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) tn, (int) K, &alpha,
            wi8, CUDA_R_8I, (int) K, xi8, CUDA_R_8I, (int) K, &beta,
            reinterpret_cast<int32_t*>(Y + t0 * ldy), CUDA_R_32I, (int) ldy,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (cst != CUBLAS_STATUS_SUCCESS) return false;
        const int64_t tot4 = tn * (N >> 2);
        scale_i32_inplace_vec4_kernel<<<(unsigned) ((tot4 + 255) / 256), 256, 0, st>>>(
            reinterpret_cast<int32_t*>(Y + t0 * ldy), sw, sx, (int) tn, (int) N, (int) ldy);
    }
    return true;
}

__global__ void __launch_bounds__(256) widen_rows_f16_vec4_kernel(float* __restrict__ Y, int N, int ldy) {
    float* row = Y + (int64_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(row);
    const int n4 = N >> 2;
    const int nb = (n4 + 255) >> 8;
    for (int b = nb - 1; b >= 0; --b) {
        const int c4 = b * 256 + threadIdx.x;
        float4 fv{};
        if (c4 < n4) {
            const uint2 u = reinterpret_cast<const uint2*>(h)[c4];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            fv = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        __syncthreads();
        if (c4 < n4) reinterpret_cast<float4*>(row)[c4] = fv;
        __syncthreads();
    }
}

inline bool run_cublas_f16_16f(cublasHandle_t handle, const uint16_t* X, const uint16_t* W_f16, float* Y,
                               int64_t T, int64_t N, int64_t K, int64_t ldy, cudaStream_t st) {
    if ((N & 3) != 0 || (ldy & 3) != 0 || T <= 0 || N <= 0 || K <= 0) return false;
    const __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
    cublasStatus_t cst = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha,
        W_f16, CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta,
        Y, CUDA_R_16F, (int) (ldy * 2),
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
    if (cst != CUBLAS_STATUS_SUCCESS) return false;
    widen_rows_f16_vec4_kernel<<<(unsigned) T, 256, 0, st>>>(Y, (int) N, (int) ldy);
    return true;
}

}  // namespace strata::prefill::q8_tc
#endif
