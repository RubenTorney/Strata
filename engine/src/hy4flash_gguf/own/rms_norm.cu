// Strata's own RMS norm for the Hy4-Flash GGUF engine, written from the contract in own.hpp alone:
//   out[r][c] = x[r][c] * rsqrt(mean_c(x[r][c]^2) + eps) * (w ? w[c] : 1).
// One block a row. The sum of squares is a fixed-shape reduction: thread t adds elements t, t+T, t+2T, ... with fma in
// that order (T a function of `cols` only), the warp partials are added by an xor butterfly and the warp sums in warp
// order, so a row's bits depend on neither `rows` nor the launch. `out` may be `x`: every element is read by the thread
// that later writes it, after the reduction.
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/act_quant.cuh"

namespace strata::hy4_flash::own {
namespace {

int threads_for(std::int64_t cols) { return cols <= 256 ? 64 : cols <= 2048 ? 256 : 512; }

__global__ void rms_norm_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                           long long cols, float eps) {
    __shared__ float warp_sum[32];
    __shared__ float s_inv;
    const long long r = blockIdx.x;
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float acc = 0.0f;
    const bool cached = cols <= (long long) blockDim.x * 8;
    float rv[8];
    if (cached) {
        int k = 0;
        for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
            const float v = xr[c];
            rv[k++] = v;
            acc = __fmaf_rn(v, v, acc);
        }
    } else {
        for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
            const float v = xr[c];
            acc = __fmaf_rn(v, v, acc);
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) total = __fadd_rn(total, warp_sum[i]);
        const float mean = __fdiv_rn(total, (float) cols);
        s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    }
    __syncthreads();
    const float inv = s_inv;
    if (cached) {
        int k = 0;
        for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
            float v = __fmul_rn(rv[k++], inv);
            if (w != nullptr) v = __fmul_rn(v, w[c]);
            orow[c] = v;
        }
    } else {
        for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
            float v = __fmul_rn(xr[c], inv);
            if (w != nullptr) v = __fmul_rn(v, w[c]);
            orow[c] = v;
        }
    }
}


template <int NW>
__global__ void __launch_bounds__(NW * 32)
    rms_norm_1sync_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                     long long cols, float eps) {
    __shared__ float warp_sum[NW];
    const long long r = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const long long cols4 = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + r * cols);
    const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
    float4* o4 = reinterpret_cast<float4*>(out + r * cols);

    constexpr int kMaxReg = 6; // NW=16 -> 16*32*6*4 = 12288 floats cached in regs!
    float4 rv[kMaxReg];
    const bool cached = cols4 <= (long long)(NW * 32 * kMaxReg);
    float acc = 0.0f;
    if (cached) {
        int k = 0;
        for (long long i = tid; i < cols4; i += NW * 32) {
            const float4 v = x4[i];
            rv[k++] = v;
            acc = __fmaf_rn(v.x, v.x, acc);
            acc = __fmaf_rn(v.y, v.y, acc);
            acc = __fmaf_rn(v.z, v.z, acc);
            acc = __fmaf_rn(v.w, v.w, acc);
        }
    } else {
        for (long long i = tid; i < cols4; i += NW * 32) {
            const float4 v = x4[i];
            acc = __fmaf_rn(v.x, v.x, acc);
            acc = __fmaf_rn(v.y, v.y, acc);
            acc = __fmaf_rn(v.z, v.z, acc);
            acc = __fmaf_rn(v.w, v.w, acc);
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) warp_sum[wid] = acc;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < NW; ++i) total = __fadd_rn(total, warp_sum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float) cols), eps)));

    if (cached) {
        int k = 0;
        for (long long i = tid; i < cols4; i += NW * 32) {
            float4 v = rv[k++];
            v.x = __fmul_rn(v.x, inv); v.y = __fmul_rn(v.y, inv);
            v.z = __fmul_rn(v.z, inv); v.w = __fmul_rn(v.w, inv);
            if (w4) {
                const float4 ww = __ldg(w4 + i);
                v.x = __fmul_rn(v.x, ww.x); v.y = __fmul_rn(v.y, ww.y);
                v.z = __fmul_rn(v.z, ww.z); v.w = __fmul_rn(v.w, ww.w);
            }
            o4[i] = v;
        }
    } else {
        for (long long i = tid; i < cols4; i += NW * 32) {
            float4 v = x4[i];
            v.x = __fmul_rn(v.x, inv); v.y = __fmul_rn(v.y, inv);
            v.z = __fmul_rn(v.z, inv); v.w = __fmul_rn(v.w, inv);
            if (w4) {
                const float4 ww = __ldg(w4 + i);
                v.x = __fmul_rn(v.x, ww.x); v.y = __fmul_rn(v.y, ww.y);
                v.z = __fmul_rn(v.z, ww.z); v.w = __fmul_rn(v.w, ww.w);
            }
            o4[i] = v;
        }
    }
}


template <int NW, int MAX_B_PER_W>
__global__ void __launch_bounds__(NW * 32)
    rms_norm_quant_reg_k(const float* __restrict__ x, const float* __restrict__ w,
                         float* __restrict__ out_f32, char* __restrict__ out_q8,
                         int cols, size_t rowb, size_t dsz, float eps) {
    __shared__ float warp_sum[NW];
    const long long r = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblk = cols >> 5;
    const float* xr = x + r * cols;
    float* orow = out_f32 ? (out_f32 + r * cols) : nullptr;
    char* dst = out_q8 + (size_t) r * rowb;

    float rv[MAX_B_PER_W];
    float acc = 0.0f;
    int k = 0;
    for (int b = wid; b < nblk; b += NW) {
        const float v = __ldg(xr + (b << 5) + lane);
        rv[k++] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) warp_sum[wid] = acc;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < NW; ++i) total = __fadd_rn(total, warp_sum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float) cols), eps)));

    k = 0;
    for (int b = wid; b < nblk; b += NW) {
        const int c = (b << 5) + lane;
        float v = __fmul_rn(rv[k++], inv);
        if (w != nullptr) v = __fmul_rn(v, __ldg(w + c));
        if (orow != nullptr) orow[c] = v;

        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const bool live = amax >= kActFlush;
        const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
        float rf = round_half_away_dev(__fmul_rn(v, id));
        rf = fminf(127.0f, fmaxf(-127.0f, rf));
        const int qi = static_cast<int>(rf);
        int sum_q = qi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
        dst[c] = static_cast<char>(qi);
        if (lane == 0) {
            const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
            reinterpret_cast<float*>(dst + cols)[b] = d;
            reinterpret_cast<float*>(dst + cols + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
        }
    }
}

}  // namespace

void rms_norm_block(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols, float eps,
                    void* stream) {
    if (stream == nullptr) throw std::invalid_argument("rms_norm_block: a non-null stream is required");
    if (rows < 0 || cols < 1) throw std::invalid_argument("rms_norm_block: bad shape");
    if (rows == 0) return;
    const auto st = static_cast<cudaStream_t>(stream);
    const bool ok16 = (cols & 3) == 0 &&
                      ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(out) |
                        reinterpret_cast<std::uintptr_t>(w)) & 15u) == 0;
    if (ok16 && cols >= 256) {
        if (cols <= 1024)
            rms_norm_1sync_k<8><<<(unsigned) rows, 256, 0, st>>>(x, w, out, cols, eps);
        else
            rms_norm_1sync_k<16><<<(unsigned) rows, 512, 0, st>>>(x, w, out, cols, eps);
    } else {
        rms_norm_k<<<(unsigned) rows, threads_for(cols), 0, st>>>(x, w, out, cols, eps);
    }
}

void rms_norm_weighted_wide(float* x, const float* w, std::int64_t rows, std::int64_t cols, float eps, void* stream) {
    rms_norm_block(x, w, x, rows, cols, eps, stream);
}

void rms_norm_quant_block(const float* x, const float* w, float* out_f32, void* out_q8,
                          std::int64_t rows, std::int64_t cols, float eps, void* stream) {
    if (stream == nullptr || x == nullptr || out_q8 == nullptr)
        throw std::invalid_argument("rms_norm_quant_block: non-null stream, x, and out_q8 required");
    if (rows < 0 || cols < 32 || (cols & 31) != 0)
        throw std::invalid_argument("rms_norm_quant_block: bad shape");
    if (rows == 0) return;
    const auto st = static_cast<cudaStream_t>(stream);
    const size_t rowb = act_row_size(static_cast<int>(cols));
    const size_t dsz = row_dsz(static_cast<int>(cols));
    if (cols <= 2048) {
        rms_norm_quant_reg_k<8, 8><<<(unsigned) rows, 256, 0, st>>>(x, w, out_f32, static_cast<char*>(out_q8), (int) cols, rowb, dsz, eps);
    } else if (cols <= 6144) {
        rms_norm_quant_reg_k<16, 12><<<(unsigned) rows, 512, 0, st>>>(x, w, out_f32, static_cast<char*>(out_q8), (int) cols, rowb, dsz, eps);
    } else {
        if (out_f32 == nullptr) throw std::invalid_argument("rms_norm_quant_block: cols > 6144 requires out_f32");
        rms_norm_block(x, w, out_f32, rows, cols, eps, stream);
        quantize_act(out_f32, out_q8, (int) cols, (int) rows, stream);
    }
}

}  // namespace strata::hy4_flash::own
