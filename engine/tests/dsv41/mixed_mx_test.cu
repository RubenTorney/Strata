// tests/dsv41/mixed_mx_test.cu - GPU vs CPU & token-vs-window-vs-set parity test for mixed
// MXFP4 + low-bit IQ/K-quant expert layers (e.g. DeepSeek-V4.1-Flash-1214 UD-IQ3_XXS layers
// mixing IQ2_S/IQ3_XXS/Q3_K gate+up with MXFP4 down, plus reverse MXFP4 gate+up + IQ3_S down).
// Zero ggml, zero model.
#include "../../src/dsv41/ds4_gguf.cuh"
#include "../../src/dsv41/ds4_gguf_cpu.hpp"
#include "../../src/dsv41/ds4_iq.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace gg = strata::ds4::gguf;
namespace x3 = strata::dsv41k::exl3;

namespace {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); std::exit(2); \
} } while (0)

uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// Fill valid random quantized weight blocks for type `ty` (sanitizing F16 scales & MXFP4 e8m0 exponents).
void fill_valid_matrix(int ty, int rows, int k, std::mt19937& rng, std::vector<uint8_t>& out) {
    const size_t rb = gg::type_row_bytes(ty, k);
    out.resize((size_t) rows * rb);
    std::uniform_int_distribution<int> byte_d(0, 255);
    for (uint8_t& b : out) b = (uint8_t) byte_d(rng);
    std::uniform_real_distribution<float> sc_d(0.01f, 0.15f);
    if (ty == gg::kTypeMXFP4) {
        const int nb = k / 32;
        std::uniform_int_distribution<int> exp_d(122, 127);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < nb; ++b)
                out[(size_t) r * rb + (size_t) b * 17] = (uint8_t) exp_d(rng);
    } else {
        // Every 256-value IQ/K-quant block stores its primary F16 scale `d` at offset 0 (IQ2_XXS/XS/S,
        // IQ3_XXS/S) or offset 0/2 (Q2_K/Q3_K/Q4_K: Q3_K has d at byte 108, Q2_K has d/dmin at 80..83).
        const int nb = k / 256;
        const size_t bs = rb / (size_t) nb;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = out.data() + (size_t) r * rb + (size_t) b * bs;
                const uint16_t d16 = f32_to_f16(sc_d(rng));
                if (ty == 11) {   // Q3_K: d is last 2 bytes (offset 108 of 110)
                    std::memcpy(p + 108, &d16, 2);
                } else if (ty == 10) {   // Q2_K: dm (d, dmin) at offset 80
                    const uint16_t dm16 = f32_to_f16(sc_d(rng) * 0.5f);
                    std::memcpy(p + 80, &d16, 2);
                    std::memcpy(p + 82, &dm16, 2);
                } else {   // IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22) -> d at byte 0
                    std::memcpy(p, &d16, 2);
                }
            }
        }
    }
}

int run_case(int tg, int td, cudaStream_t s) {
    constexpr int D = 512, FF = 256, NEXP = 4, K = 2, T = 4;
    constexpr float LIM = 7.0f;
    std::mt19937 rng(42 + tg * 31 + td * 7);

    x3::ExpertLayout lay{};
    lay.fmt = gg::kFmtMXFP4;
    lay.gg_type[0] = tg; lay.gg_type[1] = tg; lay.gg_type[2] = td;
    size_t off = 0;
    const size_t rb[3] = {gg::type_row_bytes(tg, D), gg::type_row_bytes(tg, D), gg::type_row_bytes(td, FF)};
    const int nr[3] = {FF, FF, D};
    for (int r = 0; r < 3; ++r) {
        lay.trellis[r] = off;
        lay.suh[r] = lay.svh[r] = off;
        off += ((size_t) nr[r] * rb[r] + 255) & ~(size_t) 255;
    }
    const size_t blob = off;

    std::vector<uint8_t> h_exp(blob * NEXP, 0);
    for (int e = 0; e < NEXP; ++e) {
        for (int r = 0; r < 3; ++r) {
            std::vector<uint8_t> m;
            fill_valid_matrix(r < 2 ? tg : td, nr[r], r < 2 ? D : FF, rng, m);
            std::memcpy(h_exp.data() + (size_t) e * blob + lay.trellis[r], m.data(), m.size());
        }
    }
    uint8_t* d_exp = nullptr;
    CK(cudaMalloc(&d_exp, h_exp.size()));
    CK(cudaMemcpy(d_exp, h_exp.data(), h_exp.size(), cudaMemcpyHostToDevice));

    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> h_x((size_t) T * D), h_sh((size_t) T * D, 0.0f);
    for (float& v : h_x) v = xd(rng);
    float *d_x = nullptr, *d_sh = nullptr, *d_h = nullptr, *d_part = nullptr, *d_out = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sh, h_sh.size() * sizeof(float)));
    CK(cudaMemset(d_sh, 0, h_sh.size() * sizeof(float)));
    CK(cudaMalloc(&d_h, (size_t) T * 8 * FF * sizeof(float)));
    CK(cudaMalloc(&d_part, (size_t) T * 8 * D * sizeof(float)));
    CK(cudaMalloc(&d_out, (size_t) T * D * sizeof(float)));

    // Build T-token routing plans [T][8]
    std::vector<unsigned long long> h_pptr((size_t) T * 8, 0ull);
    std::vector<float> h_pw((size_t) T * 8, 0.0f);
    int picks[T][K] = {{0, 1}, {1, 2}, {2, 3}, {0, 3}};
    float wts[T][K] = {{0.6f, 0.4f}, {0.7f, 0.3f}, {0.55f, 0.45f}, {0.65f, 0.35f}};
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < K; ++i) {
            h_pptr[(size_t) t * 8 + i] = (unsigned long long) (d_exp + (size_t) picks[t][i] * blob);
            h_pw[(size_t) t * 8 + i] = wts[t][i];
        }
    unsigned long long* d_pptr = nullptr;
    float* d_pw = nullptr;
    CK(cudaMalloc(&d_pptr, h_pptr.size() * sizeof(unsigned long long)));
    CK(cudaMemcpy(d_pptr, h_pptr.data(), h_pptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_pw, h_pw.size() * sizeof(float)));
    CK(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice));

    // 1. GPU Token Path (moe_gate_up + moe_down)
    std::vector<float> gpu_tok((size_t) T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        x3::MoeArgs a{};
        a.lay = lay; a.n_embd = D; a.n_ff = FF; a.k = K; a.limit = LIM;
        a.plan_ptr = d_pptr + t * 8;
        a.plan_w = d_pw + t * 8;
        gg::moe_gate_up(a, d_x + (size_t) t * D, d_h, s);
        gg::moe_down(a, d_h, d_sh + (size_t) t * D, d_out + (size_t) t * D, s);
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(gpu_tok.data(), d_out, gpu_tok.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 2. GPU Window Path (win_experts)
    std::vector<unsigned long long> grp_ptr(NEXP);
    std::vector<int> grp_start(NEXP + 1, 0), grp_ent;
    for (int e = 0; e < NEXP; ++e) {
        grp_ptr[e] = (unsigned long long) (d_exp + (size_t) e * blob);
        grp_start[e] = (int) grp_ent.size();
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < K; ++i)
                if (picks[t][i] == e) grp_ent.push_back(t * 8 + i);
    }
    grp_start[NEXP] = (int) grp_ent.size();
    unsigned long long* d_gptr = nullptr;
    int *d_gstart = nullptr, *d_gent = nullptr, *d_ngrp = nullptr;
    int ng = NEXP;
    CK(cudaMalloc(&d_gptr, grp_ptr.size() * sizeof(unsigned long long)));
    CK(cudaMemcpy(d_gptr, grp_ptr.data(), grp_ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gstart, grp_start.size() * sizeof(int)));
    CK(cudaMemcpy(d_gstart, grp_start.data(), grp_start.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gent, grp_ent.size() * sizeof(int)));
    CK(cudaMemcpy(d_gent, grp_ent.data(), grp_ent.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ngrp, sizeof(int)));
    CK(cudaMemcpy(d_ngrp, &ng, sizeof(int), cudaMemcpyHostToDevice));

    x3::WinArgs wa{};
    wa.lay = lay; wa.n_embd = D; wa.n_ff = FF; wa.k = K; wa.T = T; wa.limit = LIM;
    wa.x = d_x; wa.x_stride = D; wa.sh_out = d_sh; wa.out = d_out; wa.out_stride = D;
    wa.plan_ptr = d_pptr; wa.plan_w = d_pw;
    wa.grp_ptr = d_gptr; wa.grp_start = d_gstart; wa.grp_ent = d_gent; wa.n_groups = d_ngrp;
    wa.h = d_h; wa.part = d_part;
    if (!gg::win_experts(wa, s)) {
        std::fprintf(stderr, "FAIL win_experts returned false for %s/%s\n", gg::type_name(tg), gg::type_name(td));
        return 1;
    }
    CK(cudaStreamSynchronize(s));
    std::vector<float> gpu_win((size_t) T * D, 0.0f);
    CK(cudaMemcpy(gpu_win.data(), d_out, gpu_win.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 3. GPU Chunk Set Path (set_gate_up + set_down)
    std::vector<int> bounds(NEXP + 1, 0), row_idx;
    for (int e = 0; e < NEXP; ++e) {
        bounds[e] = (int) row_idx.size();
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < K; ++i)
                if (picks[t][i] == e) row_idx.push_back(t);
    }
    bounds[NEXP] = (int) row_idx.size();
    int *d_b = nullptr, *d_ri = nullptr;
    uint16_t* d_h16 = nullptr;
    float* d_y = nullptr;
    CK(cudaMalloc(&d_b, bounds.size() * sizeof(int)));
    CK(cudaMemcpy(d_b, bounds.data(), bounds.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ri, row_idx.size() * sizeof(int)));
    CK(cudaMemcpy(d_ri, row_idx.data(), row_idx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_h16, row_idx.size() * FF * sizeof(uint16_t)));
    CK(cudaMalloc(&d_y, row_idx.size() * D * sizeof(float)));
    x3::SetArgs sa{};
    sa.lay = lay; sa.wbase = d_exp; sa.stride = blob;
    sa.bounds = d_b; sa.row0 = 0; sa.max_rows = T; sa.n_exp = NEXP;
    sa.n_embd = D; sa.n_ff = FF; sa.limit = LIM;
    gg::set_gate_up(sa, d_x, D, d_ri, d_h16, FF, s);
    gg::set_down(sa, d_h16, FF, d_y, D, s);
    CK(cudaStreamSynchronize(s));
    std::vector<float> h_y(row_idx.size() * D), gpu_set((size_t) T * D, 0.0f);
    CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int e = 0; e < NEXP; ++e)
        for (int r = bounds[e]; r < bounds[e + 1]; ++r) {
            const int t = row_idx[r];
            for (int i = 0; i < K; ++i)
                if (picks[t][i] == e)
                    for (int d = 0; d < D; ++d) gpu_set[(size_t) t * D + d] += wts[t][i] * h_y[(size_t) r * D + d];
        }

    // 4. CPU Lane Path (iq_cpu_fmt + iq_cpu_quant + iq_cpu_gate_up + iq_cpu_down)
    gg::IqCpu fm;
    std::string ferr;
    if (!gg::iq_cpu_fmt(tg, td, D, FF, fm, ferr)) {
        std::fprintf(stderr, "FAIL iq_cpu_fmt(%s, %s): %s\n", gg::type_name(tg), gg::type_name(td), ferr.c_str());
        return 1;
    }
    std::vector<uint8_t> aq((size_t) T * fm.act_bytes), hq((size_t) T * fm.h_bytes);
    for (int t = 0; t < T; ++t) gg::iq_cpu_quant(fm.gu_act, h_x.data() + (size_t) t * D, D, aq.data() + (size_t) t * fm.act_bytes);
    std::vector<float> cpu_out((size_t) T * D, 0.0f);
    for (int e = 0; e < NEXP; ++e) {
        std::vector<int> ts;
        std::vector<float> ws;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < K; ++i)
                if (picks[t][i] == e) { ts.push_back(t); ws.push_back(wts[t][i]); }
        if (ts.empty()) continue;
        const int nt = (int) ts.size();
        std::vector<const void*> ap(nt), hp(nt);
        std::vector<std::vector<float>> ffb(nt, std::vector<float>(FF, 0.0f)), yb(nt, std::vector<float>(D, 0.0f));
        std::vector<float*> ffp(nt), yp(nt);
        for (int i = 0; i < nt; ++i) { ap[i] = aq.data() + (size_t) ts[i] * fm.act_bytes; ffp[i] = ffb[i].data(); }
        const uint8_t* base = h_exp.data() + (size_t) e * blob;
        gg::iq_cpu_gate_up(fm, base + lay.trellis[0], base + lay.trellis[1], ap.data(), nt, ffp.data(), 0, FF, LIM);
        for (int i = 0; i < nt; ++i) {
            gg::iq_cpu_quant(fm.d_act, ffb[i].data(), FF, hq.data() + (size_t) i * fm.h_bytes);
            hp[i] = hq.data() + (size_t) i * fm.h_bytes;
            yp[i] = yb[i].data();
        }
        gg::iq_cpu_down(fm, base + lay.trellis[2], hp.data(), nt, yp.data(), 0, D);
        for (int i = 0; i < nt; ++i)
            for (int d = 0; d < D; ++d) cpu_out[(size_t) ts[i] * D + d] += ws[i] * yb[i][d];
    }

    auto metrics = [](const std::vector<float>& a, const std::vector<float>& b, float& max_d, double& cos_sim) {
        max_d = 0.0f;
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { max_d = 1e9f; cos_sim = 0.0; return; }
            max_d = std::max(max_d, std::fabs(a[i] - b[i]));
            dot += (double) a[i] * b[i]; na += (double) a[i] * a[i]; nb += (double) b[i] * b[i];
        }
        cos_sim = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
    };

    float d_win = 0, d_set = 0, d_cpu = 0;
    double c_win = 0, c_set = 0, c_cpu = 0;
    metrics(gpu_tok, gpu_win, d_win, c_win);
    metrics(gpu_tok, gpu_set, d_set, c_set);
    metrics(gpu_tok, cpu_out, d_cpu, c_cpu);
    std::printf("mixed_mx_test %-8s / %-8s : tok-vs-win max=%.2e cos=%.7f | tok-vs-set max=%.2e cos=%.6f | gpu-vs-cpu max=%.2e cos=%.6f\n",
                gg::type_name(tg), gg::type_name(td), d_win, c_win, d_set, c_set, d_cpu, c_cpu);

    cudaFree(d_exp); cudaFree(d_x); cudaFree(d_sh); cudaFree(d_h); cudaFree(d_part); cudaFree(d_out);
    cudaFree(d_pptr); cudaFree(d_pw); cudaFree(d_gptr); cudaFree(d_gstart); cudaFree(d_gent); cudaFree(d_ngrp);
    cudaFree(d_b); cudaFree(d_ri); cudaFree(d_h16); cudaFree(d_y);

    if (d_win > 1e-4f || c_win < 0.99999 || c_set < 0.995 || c_cpu < 0.995 || gg::launch_errors() != 0) {
        std::fprintf(stderr, "FAIL threshold exceeded for %s/%s\n", gg::type_name(tg), gg::type_name(td));
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    if (!gg::prepare(s)) { std::fprintf(stderr, "gg::prepare failed\n"); return 1; }
    int fails = 0;
    fails += run_case(18, 39, s);   // IQ3_XXS + MXFP4 (1214 UD-IQ3_XXS layers 15-24)
    fails += run_case(22, 39, s);   // IQ2_S   + MXFP4 (1214 UD-IQ3_XXS layers 5-9)
    fails += run_case(11, 39, s);   // Q3_K    + MXFP4 (1214 UD-IQ3_XXS layers 25-34)
    fails += run_case(39, 21, s);   // MXFP4   + IQ3_S (reverse mixed)
    CK(cudaStreamDestroy(s));
    if (fails == 0) std::printf("mixed_mx_test: ALL PASS\n");
    return fails ? 1 : 0;
}
