// Strata. The CPU lane of the DeepSeek-V4.1 engine path for ggml's block types (IQ2_XXS .. Q4_K, the experts of a requantized model):
// ggml-cpu's own row dots (type traits: vec_dot over the Q8_K / Q8_0 activation of vec_dot_type), one row at a time.  Maya's lane for
// these types (native_expert split-base rows) is not in Strata's tree; this one is plain and complete, not tuned.
#include "ds4_gguf_cpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(STRATA_DSV41_TQ_CPU)
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"   // the quant layer (STRATA_OWN_CPU_QUANT) or ggml-cpu's type traits
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"

#include <mutex>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#define DS4_GG_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace strata::ds4::gguf {
namespace {
using namespace strata::kernels::cpu::pq;   // Tr, traits(), row_size_of(), type_size_of(), flavour_*(), to_float(), layer_init()
void init_once() {
    static std::once_flag f;
    std::call_once(f, [] { layer_init(); });
}
size_t row_size(int type, int64_t k) { return row_size_of(type, k); }
}  // namespace

bool gg_cpu_type(int type) {
    // every type ggml-cpu has a row dot for (ds4_gguf.cu's known types); the i-quants with a device kernel are usually
    // placed in VRAM, but a pack may hand any of them to this lane
    switch (type) {
        case 10: case 11: case 12: case 13: case 14: case 16: case 17: case 18: case 19: case 20: case 21: case 22:
        case 23: case 29: return true;
        default: return false;
    }
}

static bool dbg() { static const bool on = std::getenv("DS4_DBG_GG") != nullptr; return on; }
bool gg_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    if (dbg()) std::fprintf(stderr, "gg_cpu_fmt %d %d\n", tg, td);
    init_once();
    if (!gg_cpu_type(tg) || !gg_cpu_type(td)) {
        err = "not ggml block types";
        return false;
    }
    const Tr a = traits(tg);
    const Tr b = traits(td);
    if (!a.has_dot() || !b.has_dot()) {
        err = STRATA_POOL_LIB " has no row dot for these types";
        return false;
    }
    f.tg = tg;
    f.td = td;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_act = a.vec_dot_type;
    f.d_act = b.vec_dot_type;
    f.gu_row = row_size(tg, n_embd);
    f.d_row = row_size(td, n_ff);
    f.act_bytes = row_size(f.gu_act, n_embd);
    f.h_bytes = row_size(f.d_act, n_ff);
    return true;
}

// x (k values) -> the activation type (Q8_K, Q8_0 ..) ggml-cpu's dot takes
void gg_cpu_quant(int act, const float* x, int k, void* dst) {
    init_once();
    if (dbg()) std::fprintf(stderr, "gg_cpu_quant act %d k %d\n", act, k);
    const Tr tc = traits(act);
    if (tc.has_from_float()) {
        tc.from_float(x, dst, k);
        return;
    }
    // (never reached: ggml-cpu and the layer both quantize every activation format a dot takes)
    std::fprintf(stderr, "ds4: no CPU activation quantizer for type %d\n", act);
    std::abort();
}

// Strata's AVX2 multi-token rows for the i-quants (iq256x_rows: each 32-value chunk decoded once, every token applies it).  They
// are ggml-cpu's vec_dot bit for bit (the integer sums are ggml's and the float additions come in ggml's order: ds4_gg_bench --exact,
// and own_ok() below checks it once per type on this CPU against the ggml-cpu build in use), so taking them or not never changes an
// answer, at any number of tokens - the choice is speed only.  Measured on the rows alone: no faster than ggml's dot at one token
// (both wait for the codebook lookups), x1.7-2.9 at 2-4 tokens, x1.4 on IQ3_S already at one; so by default ggml's dot below
// min_tokens(type) and these rows from there.  DS4_GG_IQ256=0 never takes them, =1 always (the old opt-in).
static int g_iq256 = -1;   // -1: from the environment and the CPU, 0 off, 1 always, 2 from min_tokens(type)
void gg_cpu_set_iq256(int mode) { g_iq256 = mode; }
// IQ1_M from one token too: ggml's own IQ1_M dot (and IQ1_S's) uses _pdep_u64 where the build has BMI2, which AMD Zen 1/2 run in
// microcode - 1.8 GB/s against these rows' 33 GB/s on an EPYC 7452 (a 2.00 set decodes 3x slower on one card), 19-31 GB/s on Intel.
// The rows are bit-identical, so taking them at every token count only changes the speed.
static int min_tokens(int type) { return type == 21 ? 1 : type == 29 ? 1 : 2; }
static bool own_ok(int type, int impl) {
    static std::once_flag once[2][32];
    static bool ok[2][32];
    const int k = type & 31;
    std::call_once(once[impl][k], [&] {
        ok[impl][k] = false;
        const Tr tc = traits(type);
        const Tr q8 = traits(tc.vec_dot_type);
        if (!tc.has_dot() || !q8.has_from_float()) return;
        const int n = 1024, rows = 7;
        const size_t rb = row_size_of(type, n), bb = type_size_of(type), ab = row_size_of(tc.vec_dot_type, n);
        uint64_t st = 0x9E3779B97F4A7C15ull + (uint64_t) type;
        auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
        std::vector<uint8_t> w(rb * rows);
        for (auto& b : w) b = (uint8_t) next();
        for (size_t o = 0; o < w.size(); o += bb) {
            const uint16_t d = fp16_bits(0.002f + 0.001f * (float) (next() % 16));
            if (type == 29) {   // IQ1_M keeps its f16 in the top nibbles of the four scale words
                uint16_t sc[4];
                std::memcpy(sc, &w[o + 48], 8);
                for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | ((d >> (4 * j)) & 0xf) << 12);
                std::memcpy(&w[o + 48], sc, 8);
            } else {
                std::memcpy(&w[o], &d, sizeof d);
            }
        }
        for (int nt : {1, 2, 3, 4, 5, 6, 8, 16, 33}) {
            std::vector<std::vector<uint8_t>> a((size_t) nt, std::vector<uint8_t>(ab));
            std::vector<const void*> ap((size_t) nt);
            std::vector<std::vector<float>> o0((size_t) nt, std::vector<float>(rows)), o1 = o0;
            std::vector<float*> p1((size_t) nt);
            for (int t = 0; t < nt; ++t) {
                std::vector<float> x((size_t) n);
                for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                q8.from_float(x.data(), a[(size_t) t].data(), n);
                ap[(size_t) t] = a[(size_t) t].data();
                p1[(size_t) t] = o1[(size_t) t].data();
                for (int r = 0; r < rows; ++r) tc.dot(n, &o0[(size_t) t][(size_t) r], w.data() + (size_t) r * rb, ap[(size_t) t]);
            }
            if (impl == 1) strata::kernels::cpu::iq512x_rows(type, w.data(), rb, n, ap.data(), nt, p1.data(), 0, rows);
            else strata::kernels::cpu::iq256x_rows(type, w.data(), rb, n, ap.data(), nt, p1.data(), 0, rows);
            for (int t = 0; t < nt; ++t)
                if (std::memcmp(o0[(size_t) t].data(), o1[(size_t) t].data(), rows * sizeof(float)) != 0) {
                    if (dbg() || std::getenv("DS4_GG_VERBOSE")) std::fprintf(stderr, "ds4: CPU lane type %d: AVX2 rows differ from ggml-cpu's dot at %d tokens, not used\n", type, nt);
                    return;
                }
        }
        ok[impl][k] = true;
    });
    return ok[impl][k];
}
// the AMD family (0x19 Zen 3/4, 0x1A Zen 5), 0 on any other vendor or if it cannot be read
static int amd_family() {
    static const int fam = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuid(r, 0);
        char v[13];
        std::memcpy(v, &r[1], 4); std::memcpy(v + 4, &r[3], 4); std::memcpy(v + 8, &r[2], 4);
        v[12] = 0;
        if (std::strcmp(v, "AuthenticAMD") != 0) return 0;
        __cpuid(r, 1);
        const unsigned eax = (unsigned) r[0];
#elif defined(__x86_64__)
        unsigned a, b, c, d;
        if (!__get_cpuid(0, &a, &b, &c, &d)) return 0;
        char v[13];
        std::memcpy(v, &b, 4); std::memcpy(v + 4, &d, 4); std::memcpy(v + 8, &c, 4);
        v[12] = 0;
        if (std::strcmp(v, "AuthenticAMD") != 0) return 0;
        if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
        const unsigned eax = a;
#else
        const unsigned eax = 0;   // (not an x86 host: no family)
#endif
        const unsigned base = (eax >> 8) & 0xF;
        return (int) (base == 0xF ? base + ((eax >> 20) & 0xFF) : base);
    }();
    return fam;
}
// DS4_GG_IQ512: 1 takes the AVX-512 rows (bit-identical too) where the CPU has AVX-512 F/BW/VL/DQ/VNNI/VBMI, 0 never; unset: the rule
// below, from the measurements on Zen 4.
static int g_iq512 = -1;
static bool want_512(int type, int nt) {
    if (g_iq512 < 0) {
        const char* v = std::getenv("DS4_GG_IQ512");
        g_iq512 = !strata::kernels::cpu::cpu_avx512_ok() ? 0 : v == nullptr ? 2 : std::atoi(v) != 0 ? 1 : 0;
    }
    if (g_iq512 == 0 || !strata::kernels::cpu::iq512x_supported(type)) return false;
    if (g_iq512 == 1) return true;
    // by CPU (measured, ds4_gg_bench --expert; the rows are bit-identical to ggml's dot everywhere):
    //  Zen 5 (AMD family 0x1A, Strix Halo, 16 threads, GB/s of weights ggml -> AVX-512 rows): one token IQ2_XXS 35 -> 44, IQ2_XS 37 -> 48,
    //  IQ1_M 32 -> 36 (the sign masks by popcount, IQ1_M's indices by pdep: no table loads), IQ3_XXS 43 -> 45; 4 tokens x2.5-3.5; 16 tokens x4.4-4.8;
    //  Zen 4 (family 0x19, Ryzen 5 7600, 6 threads): one token IQ2_XXS 15.9 -> 19.7, IQ2_XS 20.6 -> 24.2, IQ1_M 16.7 -> 17.6-18.2, IQ3_XXS 22.4 -> 23.8
    //  (noise-level); 2 tokens x1.5-2.2; 4 tokens x2.4-3.3; 16 tokens x2.8-4.6;
    //  anything else with AVX-512 (Intel): not measured, so the AVX2 rows
    const int fam = amd_family();
    if (fam < 0x19) return false;
    if (type == 16 || type == 17) return true;
    if (type == 18) return nt >= 2;
    if (type == 29) return nt >= 2 || fam >= 0x1A;
    return false;
}
// 0: ggml-cpu's dot, 1: the AVX2 rows, 2: the AVX-512 rows
static int use_iq256(int type, int nt) {
    if (g_iq256 < 0) {
        const char* v = std::getenv("DS4_GG_IQ256");
        // (ggml-cpu's own answer: built with AVX2 + FMA + F16C, which is also what makes its dots the AVX2 ones these rows match)
        const bool avx2 = flavour_avx2() && flavour_f16c();
        g_iq256 = !avx2 ? 0 : v == nullptr ? 2 : std::atoi(v) != 0 ? 1 : 0;
    }
    if (g_iq256 == 0) return 0;
    if (want_512(type, nt) && own_ok(type, 1)) return 2;
    if (!strata::kernels::cpu::iq256x_supported(type)) return 0;
    if (g_iq256 == 2 && nt < min_tokens(type)) return 0;
    return own_ok(type, 0) ? 1 : 0;
}

#if defined(DS4_GG_X86)
#if defined(__GNUC__) || defined(__clang__)
#define GG_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define GG_AVX2
#endif
namespace {
struct Q3kBlk {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};
struct Q8kBlk {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(Q3kBlk) == 110, "block_q3_K size");
static_assert(sizeof(Q8kBlk) == 292, "block_q8_K size");

GG_AVX2 inline float q3k_hsum8(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// Multi-token AVX2 Q3_K x Q8_K rows: decodes each 256-value Q3_K block once (scales, hmask, signed 3-bit weights
// q3w in [-4..+3] and |q3w| in [0..4]) and applies it across NT=1..4 tokens using 1 vpsignb + 1 vpmaddubsw + 1 vpmaddwd.
// Matches strata's dot_q3_K_q8_K bit-for-bit (0-ULP, checked at startup by q3k_avx2_ok()).
template <int NT>
GG_AVX2 void q3k_rows_t(const uint8_t* w, size_t rb, int nb, const Q8kBlk* const* y, float* const* out, int r0, int r1) {
    alignas(32) static const uint8_t ksh[4][32] = {
        {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
        {4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
        {8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11},
        {12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15},
    };
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m4 = _mm256_set1_epi8(4);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m256i sh0 = _mm256_load_si256((const __m256i*) ksh[0]);
    const __m256i sh1 = _mm256_load_si256((const __m256i*) ksh[1]);
    const __m256i sh2 = _mm256_load_si256((const __m256i*) ksh[2]);
    const __m256i sh3 = _mm256_load_si256((const __m256i*) ksh[3]);
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;

    for (int r = r0; r < r1; ++r) {
        const Q3kBlk* x = (const Q3kBlk*) (w + (size_t) r * rb);
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            uint32_t aux[3];
            std::memcpy(aux, x[i].scales, 12);
            __m128i scales128 = _mm_set_epi32(
                (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
                (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
                (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
                (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
            scales128 = _mm_sub_epi8(scales128, m32);
            const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
            const __m128i ls = _mm256_castsi256_si128(all_scales);
            const __m128i hs = _mm256_extracti128_si256(all_scales, 1);
            const __m256i scv[2] = {_mm256_broadcastsi128_si256(ls), _mm256_broadcastsi128_si256(hs)};
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);

            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();

            for (int j = 0; j < 2; ++j) {
                const __m256i q3bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
                const __m256i s0 = _mm256_shuffle_epi8(scv[j], sh0);
                const __m256i s1 = _mm256_shuffle_epi8(scv[j], sh1);
                const __m256i s2 = _mm256_shuffle_epi8(scv[j], sh2);
                const __m256i s3 = _mm256_shuffle_epi8(scv[j], sh3);

                const int b0 = 4 * j;
                const __m256i mb0 = _mm256_set1_epi8((char) (1 << (b0 + 0)));
                const __m256i mb1 = _mm256_set1_epi8((char) (1 << (b0 + 1)));
                const __m256i mb2 = _mm256_set1_epi8((char) (1 << (b0 + 2)));
                const __m256i mb3 = _mm256_set1_epi8((char) (1 << (b0 + 3)));

                const __m256i q3w0 = _mm256_sub_epi8(_mm256_and_si256(q3bits, m3),
                                                     _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hbits, mb0), mb0), m4));
                const __m256i q3w1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3),
                                                     _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hbits, mb1), mb1), m4));
                const __m256i q3w2 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3),
                                                     _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hbits, mb2), mb2), m4));
                const __m256i q3w3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3),
                                                     _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hbits, mb3), mb3), m4));

                const __m256i q3a0 = _mm256_abs_epi8(q3w0);
                const __m256i q3a1 = _mm256_abs_epi8(q3w1);
                const __m256i q3a2 = _mm256_abs_epi8(q3w2);
                const __m256i q3a3 = _mm256_abs_epi8(q3w3);

                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 128 * j;
                    const __m256i p0 = _mm256_madd_epi16(s0, _mm256_maddubs_epi16(q3a0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 0)), q3w0)));
                    const __m256i p1 = _mm256_madd_epi16(s1, _mm256_maddubs_epi16(q3a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), q3w1)));
                    const __m256i p2 = _mm256_madd_epi16(s2, _mm256_maddubs_epi16(q3a2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 64)), q3w2)));
                    const __m256i p3 = _mm256_madd_epi16(s3, _mm256_maddubs_epi16(q3a3, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 96)), q3w3)));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
                }
            }
            const float dx = _cvtsh_ss(x[i].d);
            for (int t = 0; t < NT; ++t) {
                const float d = y[t][i].d * dx;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = q3k_hsum8(acc[t]);
    }
}

void q3k_rows_avx2(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / 256;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const Q8kBlk* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const Q8kBlk*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: q3k_rows_t<1>(w, rb, nb, y, o, r0, r1); break;
            case 2: q3k_rows_t<2>(w, rb, nb, y, o, r0, r1); break;
            case 3: q3k_rows_t<3>(w, rb, nb, y, o, r0, r1); break;
            default: q3k_rows_t<4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

bool q3k_avx2_ok() {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [] {
        const char* env = std::getenv("DS4_GG_Q3K_MT");
        if (env != nullptr && std::atoi(env) == 0) return;
        if (!flavour_avx2() || !flavour_f16c()) return;
        const Tr tc = traits(11);
        const Tr q8 = traits(tc.vec_dot_type);
        if (!tc.has_dot() || !q8.has_from_float()) return;
        const int n = 1024, rows = 7;
        const size_t rb = row_size_of(11, n), bb = type_size_of(11), ab = row_size_of(tc.vec_dot_type, n);
        uint64_t st = 0x9E3779B97F4A7C15ull + 11ull;
        auto next = [&st] { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
        std::vector<uint8_t> w(rb * rows);
        for (auto& b : w) b = (uint8_t) next();
        for (size_t o = 0; o < w.size(); o += bb) {
            const uint16_t d = fp16_bits(0.002f + 0.001f * (float) (next() % 16));
            std::memcpy(&w[o + 108], &d, sizeof d);
        }
        for (int nt : {1, 2, 3, 4, 5, 6, 8, 16}) {
            std::vector<std::vector<uint8_t>> a((size_t) nt, std::vector<uint8_t>(ab));
            std::vector<const void*> ap((size_t) nt);
            std::vector<std::vector<float>> o0((size_t) nt, std::vector<float>(rows)), o1 = o0;
            std::vector<float*> p1((size_t) nt);
            for (int t = 0; t < nt; ++t) {
                std::vector<float> x((size_t) n);
                for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
                q8.from_float(x.data(), a[(size_t) t].data(), n);
                ap[(size_t) t] = a[(size_t) t].data();
                p1[(size_t) t] = o1[(size_t) t].data();
                for (int r = 0; r < rows; ++r) tc.dot(n, &o0[(size_t) t][(size_t) r], w.data() + (size_t) r * rb, ap[(size_t) t]);
            }
            q3k_rows_avx2(w.data(), rb, n, ap.data(), nt, p1.data(), 0, rows);
            for (int t = 0; t < nt; ++t)
                if (std::memcmp(o0[(size_t) t].data(), o1[(size_t) t].data(), rows * sizeof(float)) != 0) {
                    if (std::getenv("DS4_GG_VERBOSE") || std::getenv("DS4_IQ_VERBOSE"))
                        std::fprintf(stderr, "ds4: CPU lane Q3_K multi-token AVX2 differs at %d tokens, not used\n", nt);
                    return;
                }
        }
        ok = true;
        if (std::getenv("DS4_GG_VERBOSE") || std::getenv("DS4_IQ_VERBOSE"))
            std::fprintf(stderr, "ds4: CPU lane Q3_K multi-token AVX2 verified bit-exact (0-ULP)\n");
    });
    return ok;
}
}  // namespace
#endif

static void dots(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (nt > 0) {
#if defined(DS4_GG_X86)
        if (type == 11 && q3k_avx2_ok()) {
            q3k_rows_avx2(w, rb, n, act, nt, out, r0, r1);
            return;
        }
#endif
        const int impl = use_iq256(type, nt);
        if (impl == 2) {
            strata::kernels::cpu::iq512x_rows(type, w, rb, n, act, nt, out, r0, r1);
            return;
        }
        if (impl == 1) {
            strata::kernels::cpu::iq256x_rows(type, w, rb, n, act, nt, out, r0, r1);
            return;
        }
    }
    const Tr tc = traits(type);
    if (dbg()) std::fprintf(stderr, "gg dots type %d n %d rows %d..%d nt %d\n", type, n, r0, r1, nt);
    for (int r = r0; r < r1; ++r)
        for (int t = 0; t < nt; ++t) tc.dot(n, &out[t][r], w + (size_t) r * rb, act[t]);
}

void gg_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt, float* const* ff, int r0,
                    int r1, float limit) {
    constexpr int kMaxTok = 64;   // (the prompt path: a chunk's tokens an expert)
    static thread_local std::vector<float> tmp[kMaxTok];
    float* uo[kMaxTok];
    if (nt > kMaxTok) {   // (more than a pass takes: in pieces)
        for (int t0 = 0; t0 < nt; t0 += kMaxTok)
            gg_cpu_gate_up(f, gate, up, act + t0, nt - t0 < kMaxTok ? nt - t0 : kMaxTok, ff + t0, r0, r1, limit);
        return;
    }
    for (int t = 0; t < nt; ++t) {
        tmp[t].resize((size_t) r1);
        uo[t] = tmp[t].data();
    }
    dots(f.tg, gate, f.gu_row, f.n_embd, act, nt, ff, r0, r1);
    dots(f.tg, up, f.gu_row, f.n_embd, act, nt, uo, r0, r1);
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) {
            float g = ff[t][r], u = uo[t][r];
            if (limit > 0.0f) {
                g = g < limit ? g : limit;
                u = u < -limit ? -limit : (u > limit ? limit : u);
            }
            ff[t][r] = g / (1.0f + std::exp(-g)) * u;
        }
}

void gg_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    dots(f.td, down, f.d_row, f.n_ff, hq, nt, out, r0, r1);
}

// a row of any ggml block type -> BF16 on the host (the embedding table's reader; Q5_K / Q4_K / Q6_K / Q8_0 rows of a
// GGUF whose dense tensors are not BF16): ggml's own to_float, then the same round-to-nearest-even to BF16 the Q8_0 path uses
bool gg_row_to_bf16(int type, const uint8_t* row, int k, uint16_t* out) {
    init_once();
    static thread_local std::vector<float> f;
    f.resize((size_t) k);
    if (!to_float(type, row, f.data(), k)) return false;
    for (int i = 0; i < k; ++i) {
        uint32_t u;
        std::memcpy(&u, &f[(size_t) i], 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        out[i] = (uint16_t) (u >> 16);
    }
    return true;
}
}  // namespace strata::ds4::gguf
#else
namespace strata::ds4::gguf {
bool gg_cpu_type(int) { return false; }
bool gg_cpu_fmt(int, int, int, int, IqCpu&, std::string& err) {
    err = "this build has no ggml-cpu lane (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
}
void gg_cpu_quant(int, const float*, int, void*) {}
void gg_cpu_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int, float) {}
void gg_cpu_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
bool gg_row_to_bf16(int, const uint8_t*, int, uint16_t*) { return false; }
}  // namespace strata::ds4::gguf
#endif
