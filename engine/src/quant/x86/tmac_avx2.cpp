// src/quant/x86/tmac_avx2.cpp - pure AVX2+FMA+F16C T-MAC bit-plane vpshufb LUT kernels.
//
// Strictly AVX2+FMA+F16C only: 0 EVEX/ZMM instructions, 0 AVX-VNNI instructions, 0 static initializers.
// Uses unsigned biased (+128) uint8 LUT entries so even/odd row widening takes only vpand + vpsrlw (Port 0/1/5)
// instead of Port-5-bound vpunpcklbw/hbw, leaving Port 5 free for back-to-back vpshufb table lookups.
#include "strata/quant/tmac.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(__MSC_VER) || defined(_MSC_VER)
#define TMAC_RESTRICT __restrict
#else
#define TMAC_RESTRICT __restrict__
#endif

namespace strata::quant::tmac_detail {
namespace {

inline void store_tile_rows(float* dst, __m256 fe0, __m256 fe1, __m256 fo0, __m256 fo1) {
    // fe0 = [r0,r2,r4,r6 | r8,r10,r12,r14], fo0 = [r1,r3,r5,r7 | r9,r11,r13,r15]
    const __m256 lo0 = _mm256_unpacklo_ps(fe0, fo0);  // [r0,r1,r2,r3 | r8,r9,r10,r11]
    const __m256 hi0 = _mm256_unpackhi_ps(fe0, fo0);  // [r4,r5,r6,r7 | r12,r13,r14,r15]
    _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(lo0, hi0, 0x20));
    _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(lo0, hi0, 0x31));

    const __m256 lo1 = _mm256_unpacklo_ps(fe1, fo1);  // [r16,r17,r18,r19 | r24,r25,r26,r27]
    const __m256 hi1 = _mm256_unpackhi_ps(fe1, fo1);  // [r20,r21,r22,r23 | r28,r29,r30,r31]
    _mm256_storeu_ps(dst + 16, _mm256_permute2f128_ps(lo1, hi1, 0x20));
    _mm256_storeu_ps(dst + 24, _mm256_permute2f128_ps(lo1, hi1, 0x31));
}

// SHALE_Q38_WAVE33_ZEROSPILL_TURBO: Strictly ZERO-YMM-SPILL Haswell 16-YMM T-MAC block kernel!
// Processes i0 across t=0..NT-1 then i1 across t=0..NT-1 inside a non-unrolled q loop so live YMMs
// stay <= 2*NT + 6 (max 14 YMMs at NT=4, ZERO vmovdqa (%rsp) stack spills in the vpshufb hot loop!).
template <int BITS, int G, bool HAS_BIAS, int NT>
__attribute__((noinline))
void tmac_block_avx2_nospill(const uint8_t* TMAC_RESTRICT bp, int b, const uint8_t* const* TMAC_RESTRICT luts,
                             const float* const* TMAC_RESTRICT scales, const float* const* TMAC_RESTRICT xsums,
                             float (*TMAC_RESTRICT acc_f)[32]) {
    constexpr int kNg = G / 4;
    constexpr int kNp = kNg / 2;
    constexpr size_t kPlaneBytes = (size_t) kNp * kTmacTileM;
    constexpr int16_t kBiasSub = (int16_t) (((1 << BITS) - 1) * kNg * 128);

    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m00ff = _mm256_set1_epi16(0x00FF);

    __m256i acc_e[NT], acc_o[NT];
    for (int t = 0; t < NT; ++t) {
        acc_e[t] = _mm256_setzero_si256();
        acc_o[t] = _mm256_setzero_si256();
    }

    const uint8_t* wp = bp;
    const size_t base_loff = (size_t) b * (size_t) kNg * 16u;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int pi = 0; pi < BITS; ++pi) {
        if (pi > 0) {
            for (int t = 0; t < NT; ++t) {
                acc_e[t] = _mm256_slli_epi16(acc_e[t], 1);
                acc_o[t] = _mm256_slli_epi16(acc_o[t], 1);
            }
        }
        size_t loff = base_loff;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
        for (int q = 0; q < kNp; ++q, wp += 32, loff += 32u) {
            const __m256i w = _mm256_loadu_si256((const __m256i*) wp);
            {
                const __m256i i0 = _mm256_and_si256(w, m0f);
                for (int t = 0; t < NT; ++t) {
                    const __m256i lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (luts[t] + loff)));
                    const __m256i v0 = _mm256_shuffle_epi8(lut0, i0);
                    acc_e[t] = _mm256_add_epi16(acc_e[t], _mm256_and_si256(v0, m00ff));
                    acc_o[t] = _mm256_add_epi16(acc_o[t], _mm256_srli_epi16(v0, 8));
                }
            }
            {
                const __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(w, 4), m0f);
                for (int t = 0; t < NT; ++t) {
                    const __m256i lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (luts[t] + loff + 16u)));
                    const __m256i v1 = _mm256_shuffle_epi8(lut1, i1);
                    acc_e[t] = _mm256_add_epi16(acc_e[t], _mm256_and_si256(v1, m00ff));
                    acc_o[t] = _mm256_add_epi16(acc_o[t], _mm256_srli_epi16(v1, 8));
                }
            }
        }
    }

    const __m256i vbias = _mm256_set1_epi16(kBiasSub);
    const uint16_t* sc = (const uint16_t*) (bp + (size_t) BITS * kPlaneBytes);
    const __m256 se0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (sc + 0)));
    const __m256 se1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (sc + 8)));
    const __m256 so0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (sc + 16)));
    const __m256 so1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (sc + 24)));

    __m256 be0, be1, bo0, bo1;
    if constexpr (HAS_BIAS) {
        const uint16_t* bi = sc + 32;
        be0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (bi + 0)));
        be1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (bi + 8)));
        bo0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (bi + 16)));
        bo1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (bi + 24)));
    }

    for (int t = 0; t < NT; ++t) {
        const __m256i ae = _mm256_sub_epi16(acc_e[t], vbias);
        const __m256i ao = _mm256_sub_epi16(acc_o[t], vbias);
        const __m256 ls = _mm256_set1_ps(scales[t][b]);
        const __m256 qe0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ae)));
        const __m256 qe1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ae, 1)));
        const __m256 qo0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(ao)));
        const __m256 qo1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(ao, 1)));
        __m256 f0 = _mm256_fmadd_ps(_mm256_mul_ps(se0, ls), qe0, _mm256_load_ps(acc_f[t] + 0));
        __m256 f1 = _mm256_fmadd_ps(_mm256_mul_ps(se1, ls), qe1, _mm256_load_ps(acc_f[t] + 8));
        __m256 f2 = _mm256_fmadd_ps(_mm256_mul_ps(so0, ls), qo0, _mm256_load_ps(acc_f[t] + 16));
        __m256 f3 = _mm256_fmadd_ps(_mm256_mul_ps(so1, ls), qo1, _mm256_load_ps(acc_f[t] + 24));
        if constexpr (HAS_BIAS) {
            const __m256 xs = _mm256_set1_ps(xsums[t][b]);
            f0 = _mm256_fmadd_ps(be0, xs, f0);
            f1 = _mm256_fmadd_ps(be1, xs, f1);
            f2 = _mm256_fmadd_ps(bo0, xs, f2);
            f3 = _mm256_fmadd_ps(bo1, xs, f3);
        }
        _mm256_store_ps(acc_f[t] + 0, f0);
        _mm256_store_ps(acc_f[t] + 8, f1);
        _mm256_store_ps(acc_f[t] + 16, f2);
        _mm256_store_ps(acc_f[t] + 24, f3);
    }
}

template <int BITS, int G, bool HAS_BIAS, int NT>
void gemv_tile_avx2_impl(const uint8_t* TMAC_RESTRICT tile, int k, const uint8_t* const* luts,
                         const float* const* scales, const float* const* xsums, float* const* out_tiles) {
    constexpr int kNg = G / 4;
    constexpr int kNp = kNg / 2;
    constexpr size_t kPlaneBytes = (size_t) kNp * kTmacTileM;
    constexpr size_t kBlkBytes = (size_t) BITS * kPlaneBytes + (size_t) kTmacTileM * 2u * (HAS_BIAS ? 2u : 1u);

    const int nb = k / G;
    alignas(32) float acc_f[NT][32];
    std::memset(acc_f, 0, sizeof(acc_f));

    for (int b = 0; b < nb; ++b) {
        bool active = false;
        for (int t = 0; t < NT; ++t) {
            if (scales[t][b] != 0.0f) { active = true; break; }
            if constexpr (HAS_BIAS) {
                if (xsums[t][b] != 0.0f) { active = true; break; }
            }
        }
        if (!active) continue;

        const uint8_t* bp = tile + (size_t) b * kBlkBytes;
        if (b + 1 < nb) {
            const char* pf = (const char*) (bp + kBlkBytes);
            _mm_prefetch(pf + 0, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 192, _MM_HINT_T0);
            if constexpr (kBlkBytes > 256) {
                _mm_prefetch(pf + 256, _MM_HINT_T0);
                _mm_prefetch(pf + 320, _MM_HINT_T0);
            }
            if constexpr (kBlkBytes > 384) {
                _mm_prefetch(pf + 384, _MM_HINT_T0);
                _mm_prefetch(pf + 448, _MM_HINT_T0);
            }
            if constexpr (kBlkBytes > 512) {
                _mm_prefetch(pf + 512, _MM_HINT_T0);
                _mm_prefetch(pf + 576, _MM_HINT_T0);
            }
            /* SHALE_Q38_WAVE68A_Q3LUT_HOTCAP: full cache-line prefetch for B3/G64 (832 B) & B4/G64 blocks */
            if constexpr (kBlkBytes > 640) {
                _mm_prefetch(pf + 640, _MM_HINT_T0);
                _mm_prefetch(pf + 704, _MM_HINT_T0);
            }
            if constexpr (kBlkBytes > 768) {
                _mm_prefetch(pf + 768, _MM_HINT_T0);
            }
        }
        if constexpr (NT <= 2) {
            if (b + 2 < nb) {
                const char* pf2 = (const char*) (bp + 2 * kBlkBytes);
                _mm_prefetch(pf2 + 0, _MM_HINT_T1);
                _mm_prefetch(pf2 + 64, _MM_HINT_T1);
                _mm_prefetch(pf2 + 128, _MM_HINT_T1);
                _mm_prefetch(pf2 + 192, _MM_HINT_T1);
                if constexpr (kBlkBytes > 256) {
                    _mm_prefetch(pf2 + 256, _MM_HINT_T1);
                    _mm_prefetch(pf2 + 320, _MM_HINT_T1);
                }
            }
        }
        tmac_block_avx2_nospill<BITS, G, HAS_BIAS, NT>(bp, b, luts, scales, xsums, acc_f);
    }

    for (int t = 0; t < NT; ++t) {
        store_tile_rows(out_tiles[t],
                        _mm256_load_ps(acc_f[t] + 0), _mm256_load_ps(acc_f[t] + 8),
                        _mm256_load_ps(acc_f[t] + 16), _mm256_load_ps(acc_f[t] + 24));
    }
}

template <int BITS, int G, bool HAS_BIAS, int NT>
void gemv_tile_avx2_pair_impl(const uint8_t* TMAC_RESTRICT tile, int k, const uint8_t* const* luts,
                              const float* const* scales, const float* const* xsums, float* const* out_tiles) {
    static_assert(NT >= 5 && NT <= 8, "pair impl expects NT in 5..8");
    constexpr int NT0 = 4;
    constexpr int NT1 = NT - 4;
    constexpr int kNg = G / 4;
    constexpr int kNp = kNg / 2;
    constexpr size_t kPlaneBytes = (size_t) kNp * kTmacTileM;
    constexpr size_t kBlkBytes = (size_t) BITS * kPlaneBytes + (size_t) kTmacTileM * 2u * (HAS_BIAS ? 2u : 1u);

    const int nb = k / G;
    alignas(32) float acc_f[NT][32];
    std::memset(acc_f, 0, sizeof(acc_f));

    for (int b = 0; b < nb; ++b) {
        bool active0 = false;
        for (int t = 0; t < NT0; ++t) {
            if (scales[t][b] != 0.0f) { active0 = true; break; }
            if constexpr (HAS_BIAS) {
                if (xsums[t][b] != 0.0f) { active0 = true; break; }
            }
        }
        bool active1 = false;
        for (int t = NT0; t < NT; ++t) {
            if (scales[t][b] != 0.0f) { active1 = true; break; }
            if constexpr (HAS_BIAS) {
                if (xsums[t][b] != 0.0f) { active1 = true; break; }
            }
        }
        if (!active0 && !active1) continue;

        const uint8_t* bp = tile + (size_t) b * kBlkBytes;
        if (b + 1 < nb) {
            const char* pf = (const char*) (bp + kBlkBytes);
            _mm_prefetch(pf + 0, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 192, _MM_HINT_T0);
            if constexpr (kBlkBytes > 256) {
                _mm_prefetch(pf + 256, _MM_HINT_T0);
                _mm_prefetch(pf + 320, _MM_HINT_T0);
            }
            if constexpr (kBlkBytes > 384) {
                _mm_prefetch(pf + 384, _MM_HINT_T0);
                _mm_prefetch(pf + 448, _MM_HINT_T0);
            }
            if constexpr (kBlkBytes > 512) {
                _mm_prefetch(pf + 512, _MM_HINT_T0);
                _mm_prefetch(pf + 576, _MM_HINT_T0);
            }
            /* SHALE_Q38_WAVE68A_Q3LUT_HOTCAP: full cache-line prefetch for B3/G64 (832 B) & B4/G64 blocks */
            if constexpr (kBlkBytes > 640) {
                _mm_prefetch(pf + 640, _MM_HINT_T0);
                _mm_prefetch(pf + 704, _MM_HINT_T0);
            }
            if constexpr (kBlkBytes > 768) {
                _mm_prefetch(pf + 768, _MM_HINT_T0);
            }
        }

        if (active0) {
            tmac_block_avx2_nospill<BITS, G, HAS_BIAS, NT0>(bp, b, luts, scales, xsums, acc_f);
        }
        if (active1) {
            tmac_block_avx2_nospill<BITS, G, HAS_BIAS, NT1>(bp, b, luts + NT0, scales + NT0, xsums + NT0, acc_f + NT0);
        }
    }

    for (int t = 0; t < NT; ++t) {
        store_tile_rows(out_tiles[t],
                        _mm256_load_ps(acc_f[t] + 0), _mm256_load_ps(acc_f[t] + 8),
                        _mm256_load_ps(acc_f[t] + 16), _mm256_load_ps(acc_f[t] + 24));
    }
}

template <int BITS, int G, bool HAS_BIAS>
void dispatch_nt_avx2(const uint8_t* tile, int k, const uint8_t* const* luts, const float* const* scales,
                      const float* const* xsums, int n_toks, float* const* out_tiles) {
    int t = 0;
    for (; t + 8 <= n_toks; t += 8) {
        gemv_tile_avx2_pair_impl<BITS, G, HAS_BIAS, 8>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    }
    const int rem = n_toks - t;
    if (rem == 7) {
        gemv_tile_avx2_pair_impl<BITS, G, HAS_BIAS, 7>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    } else if (rem == 6) {
        gemv_tile_avx2_pair_impl<BITS, G, HAS_BIAS, 6>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    } else if (rem == 5) {
        gemv_tile_avx2_pair_impl<BITS, G, HAS_BIAS, 5>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    } else if (rem == 4) {
        gemv_tile_avx2_impl<BITS, G, HAS_BIAS, 4>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    } else if (rem == 3) {
        gemv_tile_avx2_impl<BITS, G, HAS_BIAS, 3>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    } else if (rem == 2) {
        gemv_tile_avx2_impl<BITS, G, HAS_BIAS, 2>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    } else if (rem == 1) {
        gemv_tile_avx2_impl<BITS, G, HAS_BIAS, 1>(tile, k, luts + t, scales + t, xsums + t, out_tiles + t);
    }
}

template <int BITS, int G>
void dispatch_bias_avx2(const uint8_t* tile, int k, bool has_bias, const uint8_t* const* luts,
                        const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles) {
    if (has_bias) dispatch_nt_avx2<BITS, G, true>(tile, k, luts, scales, xsums, n_toks, out_tiles);
    else dispatch_nt_avx2<BITS, G, false>(tile, k, luts, scales, xsums, n_toks, out_tiles);
}

}  // namespace

void build_lut_avx2(const float* TMAC_RESTRICT x, int k, int group_size, uint8_t* TMAC_RESTRICT lut,
                    float* TMAC_RESTRICT lut_scales, float* TMAC_RESTRICT x_sums) {
    const int nb = k / group_size;
    const int ng = group_size / 4;
    const __m256 sign0 = _mm256_setr_ps(-1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f);
    const __m256 sign1 = _mm256_setr_ps(-1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f);
    const __m256 sign2 = _mm256_setr_ps(-1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f);
    const __m256i v128 = _mm256_set1_epi32(128);
    const __m256i vlo = _mm256_set1_epi32(1);
    const __m256i vhi = _mm256_set1_epi32(255);

    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * group_size;
        float max4 = 0.0f;
        float xsum = 0.0f;
        for (int g = 0; g < ng; ++g) {
            const float x0 = xb[4 * g + 0], x1 = xb[4 * g + 1], x2 = xb[4 * g + 2], x3 = xb[4 * g + 3];
            xsum += x0 + x1 + x2 + x3;
            const float m4 = std::fabs(x0) + std::fabs(x1) + std::fabs(x2) + std::fabs(x3);
            if (m4 > max4) max4 = m4;
        }
        x_sums[b] = xsum;
        lut_scales[b] = max4 / 127.0f;
        const float inv = max4 > 0.0f ? (127.0f / max4) : 0.0f;
        uint8_t* lb = lut + (size_t) b * (size_t) ng * 16u;
        for (int g = 0; g < ng; ++g) {
            const __m256 a0 = _mm256_mul_ps(_mm256_set1_ps(xb[4 * g + 0] * inv), sign0);
            const __m256 a1 = _mm256_mul_ps(_mm256_set1_ps(xb[4 * g + 1] * inv), sign1);
            const __m256 a2 = _mm256_mul_ps(_mm256_set1_ps(xb[4 * g + 2] * inv), sign2);
            const __m256 a3 = _mm256_set1_ps(xb[4 * g + 3] * inv);
            const __m256 base = _mm256_add_ps(_mm256_add_ps(a0, a1), a2);
            const __m256 lo_f = _mm256_sub_ps(base, a3);
            const __m256 hi_f = _mm256_add_ps(base, a3);
            __m256i lo_i = _mm256_add_epi32(_mm256_cvtps_epi32(lo_f), v128);
            __m256i hi_i = _mm256_add_epi32(_mm256_cvtps_epi32(hi_f), v128);
            lo_i = _mm256_min_epi32(_mm256_max_epi32(lo_i, vlo), vhi);
            hi_i = _mm256_min_epi32(_mm256_max_epi32(hi_i, vlo), vhi);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo_i, hi_i), 0xD8);
            const __m128i packed =
                _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
            _mm_storeu_si128((__m128i*) (lb + (size_t) g * 16u), packed);
        }
    }
}

void gemv_tile_avx2(const uint8_t* tile, int k, int bits, int group_size, bool has_bias, const uint8_t* const* luts,
                    const float* const* scales, const float* const* xsums, int n_toks, float* const* out_tiles) {
    if (group_size == 32) {
        if (bits == 2) dispatch_bias_avx2<2, 32>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else if (bits == 3) dispatch_bias_avx2<3, 32>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else dispatch_bias_avx2<4, 32>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
    } else {
        if (bits == 2) dispatch_bias_avx2<2, 64>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else if (bits == 3) dispatch_bias_avx2<3, 64>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
        else dispatch_bias_avx2<4, 64>(tile, k, has_bias, luts, scales, xsums, n_toks, out_tiles);
    }
}

}  // namespace strata::quant::tmac_detail
