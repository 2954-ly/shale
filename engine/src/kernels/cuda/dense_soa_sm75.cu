// src/kernels/cuda/dense_soa_sm75.cu - Shale v0.3 Architecture 5A:
//   Zero-padding R_TILE=32 Tile-Local True SoA for dense K-quant & IQ4_XS projections
//   (Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23) + Full-Vocab Q6_K LM Head.
//   Strict invariants: STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0, 0 B weight padding,
//   100% generic over matrix shapes (n_out % 32 == 0, n_in % 256 == 0).

#include "strata/kernels/dense_soa_sm75.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 B");

struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "Q4KBlock must be 144 B");

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(Q5KBlock) == 176, "Q5KBlock must be 176 B");

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};
static_assert(sizeof(Q6KBlock) == 210, "Q6KBlock must be 210 B");

struct IQ4XSBlock {
    half     d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(IQ4XSBlock) == 136, "IQ4XSBlock must be 136 B");

// IQ4_NL codebook packed into 4 uint32 registers (0 SMEM/constant traffic):
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
__device__ __forceinline__ void iq4nl_table16(uint32_t q4, uint32_t& lo, uint32_t& hi) {
    constexpr uint32_t t0 = 0xBFAD9881u;
    constexpr uint32_t t1 = 0xF6EADDCFu;
    constexpr uint32_t t2 = 0x26190D01u;
    constexpr uint32_t t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0 = __byte_perm(t0, t1, q4);
    const uint32_t h0 = __byte_perm(t2, t3, q4);
    const uint32_t m0 = __byte_perm(l0, h0, sel);
    const uint32_t l1 = __byte_perm(t0, t1, q4 >> 16);
    const uint32_t h1 = __byte_perm(t2, t3, q4 >> 16);
    const uint32_t m1 = __byte_perm(l1, h1, sel >> 16);
    lo = __byte_perm(m0, m1, 0x6420);
    hi = __byte_perm(m0, m1, 0x7531);
}

// ============================================================================
// 1. ZERO-STACK GPU STREAMING REPACK KERNELS (AoS -> Tile32 SoA, 0 B padding)
// ============================================================================

__device__ __forceinline__ uint8_t read_q6k_u6(const Q6KBlock& b, int idx) {
    const int h = idx >> 7;
    const int rem = idx & 127;
    const int qgrp = rem >> 5;
    const int l = rem & 31;
    const uint8_t* ql = b.ql + 64 * h;
    const uint8_t* qh = b.qh + 32 * h;
    const uint8_t lb = ql[((qgrp & 1) ? 32 : 0) + l];
    const uint8_t lo = (qgrp >= 2) ? (lb >> 4) : (lb & 0x0Fu);
    const uint8_t hi = (qh[l] >> (2 * qgrp)) & 3u;
    return uint8_t(lo | (hi << 4));
}

__global__ void __launch_bounds__(32) repack_q6k_to_soa32_kernel(
    const Q6KBlock* __restrict__ src, Q6KSoATile32* __restrict__ dst, int n_sb) {
    const int rt   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int row  = rt * 32 + lane;

    const Q6KBlock& b = src[size_t(row) * n_sb + sb];
    Q6KSoATile32& tile = dst[size_t(rt) * n_sb + sb];

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const int base = kc * 32;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        uint32_t h0 = 0, h1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t q00 = read_q6k_u6(b, base +  0 + i);
            const uint8_t q04 = read_q6k_u6(b, base +  4 + i);
            const uint8_t q08 = read_q6k_u6(b, base +  8 + i);
            const uint8_t q12 = read_q6k_u6(b, base + 12 + i);
            const uint8_t q16 = read_q6k_u6(b, base + 16 + i);
            const uint8_t q20 = read_q6k_u6(b, base + 20 + i);
            const uint8_t q24 = read_q6k_u6(b, base + 24 + i);
            const uint8_t q28 = read_q6k_u6(b, base + 28 + i);
            u0 |= uint32_t((q00 & 0x0Fu) | ((q04 & 0x0Fu) << 4)) << (8 * i);
            u1 |= uint32_t((q08 & 0x0Fu) | ((q12 & 0x0Fu) << 4)) << (8 * i);
            u2 |= uint32_t((q16 & 0x0Fu) | ((q20 & 0x0Fu) << 4)) << (8 * i);
            u3 |= uint32_t((q24 & 0x0Fu) | ((q28 & 0x0Fu) << 4)) << (8 * i);
            const uint8_t b0 = ((q00 >> 4) & 3u) | (((q04 >> 4) & 3u) << 2)
                             | (((q08 >> 4) & 3u) << 4) | (((q12 >> 4) & 3u) << 6);
            const uint8_t b1 = ((q16 >> 4) & 3u) | (((q20 >> 4) & 3u) << 2)
                             | (((q24 >> 4) & 3u) << 4) | (((q28 >> 4) & 3u) << 6);
            h0 |= uint32_t(b0) << (8 * i);
            h1 |= uint32_t(b1) << (8 * i);
        }
        tile.ql[kc][lane] = make_uint4(u0, u1, u2, u3);
        tile.qh[kc][lane] = make_uint2(h0, h1);
    }

    uint32_t scw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        scw[i] = uint32_t(uint8_t(b.scales[4 * i + 0]))
               | (uint32_t(uint8_t(b.scales[4 * i + 1])) << 8)
               | (uint32_t(uint8_t(b.scales[4 * i + 2])) << 16)
               | (uint32_t(uint8_t(b.scales[4 * i + 3])) << 24);
    }
    tile.sc[lane] = make_uint4(scw[0], scw[1], scw[2], scw[3]);
    tile.d[lane]  = *reinterpret_cast<const uint16_t*>(&b.d);
}

__global__ void __launch_bounds__(32) repack_q5k_to_soa32_kernel(
    const Q5KBlock* __restrict__ src, Q5KSoATile32* __restrict__ dst, int n_sb) {
    const int rt   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int row  = rt * 32 + lane;

    const Q5KBlock& b = src[size_t(row) * n_sb + sb];
    Q5KSoATile32& tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(&b);
    tile.dm_sc[lane] = make_uint4(hdr[0], hdr[1], hdr[2], hdr[3]);

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const uint8_t* qs32 = b.qs + 32 * (kc >> 1);
        const int hi_sh = (kc & 1) ? 4 : 0;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        uint32_t qh_w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t n00 = (qs32[ 0 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n04 = (qs32[ 4 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n08 = (qs32[ 8 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n12 = (qs32[12 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n16 = (qs32[16 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n20 = (qs32[20 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n24 = (qs32[24 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n28 = (qs32[28 + i] >> hi_sh) & 0x0Fu;
            u0 |= uint32_t(n00 | (n04 << 4)) << (8 * i);
            u1 |= uint32_t(n08 | (n12 << 4)) << (8 * i);
            u2 |= uint32_t(n16 | (n20 << 4)) << (8 * i);
            u3 |= uint32_t(n24 | (n28 << 4)) << (8 * i);

            uint8_t hb = 0;
            hb |= (((b.qh[ 0 + i] >> kc) & 1u) << 0);
            hb |= (((b.qh[ 4 + i] >> kc) & 1u) << 1);
            hb |= (((b.qh[ 8 + i] >> kc) & 1u) << 2);
            hb |= (((b.qh[12 + i] >> kc) & 1u) << 3);
            hb |= (((b.qh[16 + i] >> kc) & 1u) << 4);
            hb |= (((b.qh[20 + i] >> kc) & 1u) << 5);
            hb |= (((b.qh[24 + i] >> kc) & 1u) << 6);
            hb |= (((b.qh[28 + i] >> kc) & 1u) << 7);
            qh_w |= uint32_t(hb) << (8 * i);
        }
        tile.qs[kc][lane] = make_uint4(u0, u1, u2, u3);
        tile.qh[kc][lane] = qh_w;
    }
}

__global__ void __launch_bounds__(32) repack_q4k_to_soa32_kernel(
    const Q4KBlock* __restrict__ src, Q4KSoATile32* __restrict__ dst, int n_sb) {
    const int rt   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int row  = rt * 32 + lane;

    const Q4KBlock& b = src[size_t(row) * n_sb + sb];
    Q4KSoATile32& tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(&b);
    tile.dm_sc[lane] = make_uint4(hdr[0], hdr[1], hdr[2], hdr[3]);

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const uint8_t* qs32 = b.qs + 32 * (kc >> 1);
        const int hi_sh = (kc & 1) ? 4 : 0;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t n00 = (qs32[ 0 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n04 = (qs32[ 4 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n08 = (qs32[ 8 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n12 = (qs32[12 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n16 = (qs32[16 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n20 = (qs32[20 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n24 = (qs32[24 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n28 = (qs32[28 + i] >> hi_sh) & 0x0Fu;
            u0 |= uint32_t(n00 | (n04 << 4)) << (8 * i);
            u1 |= uint32_t(n08 | (n12 << 4)) << (8 * i);
            u2 |= uint32_t(n16 | (n20 << 4)) << (8 * i);
            u3 |= uint32_t(n24 | (n28 << 4)) << (8 * i);
        }
        tile.qs[kc][lane] = make_uint4(u0, u1, u2, u3);
    }
}

__global__ void __launch_bounds__(32) repack_iq4xs_to_soa32_kernel(
    const IQ4XSBlock* __restrict__ src, IQ4XSSoATile32* __restrict__ dst, int n_sb) {
    const int rt   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int lane = threadIdx.x;
    const int row  = rt * 32 + lane;

    const IQ4XSBlock& b = src[size_t(row) * n_sb + sb];
    IQ4XSSoATile32& tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(&b);
    tile.d_sc[lane] = make_uint2(hdr[0], hdr[1]);

    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(b.qs);
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        tile.qs[kc][lane] = make_uint4(q32[kc * 4 + 0], q32[kc * 4 + 1], q32[kc * 4 + 2], q32[kc * 4 + 3]);
    }
}

// ============================================================================
// 2. FORMAT-GENERIC DEVICE SUBBLOCK EVALUATOR (Q4_K / Q5_K / Q6_K / IQ4_XS)
//    All loads use __ldcs (LDG.E.EF.128 / 64 / 32) on 16B/64B aligned planes.
// ============================================================================

template<int TY> struct SoaTileOf;
template<> struct SoaTileOf<14> { using Type = Q6KSoATile32; };
template<> struct SoaTileOf<13> { using Type = Q5KSoATile32; };
template<> struct SoaTileOf<12> { using Type = Q4KSoATile32; };
template<> struct SoaTileOf<23> { using Type = IQ4XSSoATile32; };

__device__ __forceinline__ void k4_scale_min(const uint4& dm_sc, int kc, int& sc_out, int& mn_out) {
    auto sb_byte = [&](int j) -> uint32_t {
        const uint32_t w = (j < 4) ? dm_sc.y : ((j < 8) ? dm_sc.z : dm_sc.w);
        return (w >> (8 * (j & 3))) & 0xFFu;
    };
    if (kc < 4) {
        sc_out = int(sb_byte(kc) & 63u);
        mn_out = int(sb_byte(kc + 4) & 63u);
    } else {
        sc_out = int((sb_byte(kc + 4) & 15u) | ((sb_byte(kc - 4) >> 6) << 4));
        mn_out = int((sb_byte(kc + 4) >> 4) | ((sb_byte(kc) >> 6) << 4));
    }
}

// Evaluate one full superblock (8 kc chunks = 256 K) for `lane` (1 row) across NCOLS activation columns.
// SMEM x layout: sx_qs[qb_local][m][2], sx_d8[qb_local][m], sx_s16[qb_local*2 + {0,1}][m] (stores raw sum(x[0..15])).
template<int TY, int NCOLS, int QB_STRIDE, bool LOW_REG = false>
__device__ __forceinline__ void eval_superblock_dp4a(
    const typename SoaTileOf<TY>::Type* __restrict__ T,
    int lane, int qb_base,
    const int4  (&sx_qs)[QB_STRIDE][NCOLS][2],
    const float (&sx_d8)[QB_STRIDE][NCOLS],
    const int   (&sx_s16)[QB_STRIDE * 2][NCOLS],
    float (&acc)[NCOLS]) {

    if constexpr (TY == 14) {
        // Q6_K: w = d * sc * (q - 32), q in [0..63]
        const uint4 sc_vec = __ldg(&T->sc[lane]);
        const uint16_t d_bits = __ldg(&T->d[lane]);
        const float dw = __half2float(*reinterpret_cast<const half*>(&d_bits));

        float sb_acc[LOW_REG ? 1 : NCOLS];
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) sb_acc[m] = 0.0f;
        }

        uint4 ql_cur = __ldg(&T->ql[0][lane]);
        uint2 qh_cur = __ldg(&T->qh[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 ql_nxt;
            uint2 qh_nxt;
            if (kc + 1 < 8) {
                ql_nxt = __ldg(&T->ql[kc + 1][lane]);
                qh_nxt = __ldg(&T->qh[kc + 1][lane]);
            }
            const int qb = qb_base + kc;
            const uint32_t scw = (kc < 2) ? sc_vec.x : ((kc < 4) ? sc_vec.y : ((kc < 6) ? sc_vec.z : sc_vec.w));
            const int sh = (kc & 1) ? 16 : 0;
            const int sc0 = int(int8_t((scw >> (sh + 0)) & 0xFFu));
            const int sc1 = int(int8_t((scw >> (sh + 8)) & 0xFFu));

            const uint32_t u0 = ql_cur.x, u1 = ql_cur.y, u2 = ql_cur.z, u3 = ql_cur.w;
            const uint32_t h0 = qh_cur.x, h1 = qh_cur.y;
            const int q0 = int((u0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x30303030u));
            const int q1 = int(((u0 >> 4) & 0x0f0f0f0fu) | ((h0 << 2) & 0x30303030u));
            const int q2 = int((u1 & 0x0f0f0f0fu) | (h0 & 0x30303030u));
            const int q3 = int(((u1 >> 4) & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
            const int q4 = int((u2 & 0x0f0f0f0fu) | ((h1 << 4) & 0x30303030u));
            const int q5 = int(((u2 >> 4) & 0x0f0f0f0fu) | ((h1 << 2) & 0x30303030u));
            const int q6 = int((u3 & 0x0f0f0f0fu) | (h1 & 0x30303030u));
            const int q7 = int(((u3 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int d0 = -32 * sx_s16[qb * 2 + 0][m];
                d0 = STRATA_DP4A(q0, xlo.x, d0); d0 = STRATA_DP4A(q1, xlo.y, d0);
                d0 = STRATA_DP4A(q2, xlo.z, d0); d0 = STRATA_DP4A(q3, xlo.w, d0);
                int d1 = -32 * sx_s16[qb * 2 + 1][m];
                d1 = STRATA_DP4A(q4, xhi.x, d1); d1 = STRATA_DP4A(q5, xhi.y, d1);
                d1 = STRATA_DP4A(q6, xhi.z, d1); d1 = STRATA_DP4A(q7, xhi.w, d1);
                if constexpr (LOW_REG) {
                    acc[m] = fmaf(dw * sx_d8[qb][m], __int2float_rn(d0 * sc0 + d1 * sc1), acc[m]);
                } else {
                    sb_acc[m] += sx_d8[qb][m] * __int2float_rn(d0 * sc0 + d1 * sc1);
                }
            }
            if (kc + 1 < 8) { ql_cur = ql_nxt; qh_cur = qh_nxt; }
        }
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) acc[m] += dw * sb_acc[m];
        }

    } else if constexpr (TY == 13 || TY == 12) {
        // Q5_K / Q4_K: w = d * sc * q - dmin * mn, q in [0..31] or [0..15]
        const uint4 dm_sc = __ldg(&T->dm_sc[lane]);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));

        float sb_d[LOW_REG ? 1 : NCOLS], sb_m[LOW_REG ? 1 : NCOLS];
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) { sb_d[m] = 0.0f; sb_m[m] = 0.0f; }
        }

        uint4 qs_cur = __ldg(&T->qs[0][lane]);
        uint32_t qh_cur = 0;
        if constexpr (TY == 13) qh_cur = __ldg(&T->qh[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 qs_nxt;
            uint32_t qh_nxt = 0;
            if (kc + 1 < 8) {
                qs_nxt = __ldg(&T->qs[kc + 1][lane]);
                if constexpr (TY == 13) qh_nxt = __ldg(&T->qh[kc + 1][lane]);
            }
            const int qb = qb_base + kc;
            int sc = 0, mn = 0;
            k4_scale_min(dm_sc, kc, sc, mn);

            const uint32_t u0 = qs_cur.x, u1 = qs_cur.y, u2 = qs_cur.z, u3 = qs_cur.w;
            int q0 = int(u0 & 0x0f0f0f0fu);
            int q1 = int((u0 >> 4) & 0x0f0f0f0fu);
            int q2 = int(u1 & 0x0f0f0f0fu);
            int q3 = int((u1 >> 4) & 0x0f0f0f0fu);
            int q4 = int(u2 & 0x0f0f0f0fu);
            int q5 = int((u2 >> 4) & 0x0f0f0f0fu);
            int q6 = int(u3 & 0x0f0f0f0fu);
            int q7 = int((u3 >> 4) & 0x0f0f0f0fu);
            if constexpr (TY == 13) {
                q0 |= int(((qh_cur >> 0) & 0x01010101u) << 4);
                q1 |= int(((qh_cur >> 1) & 0x01010101u) << 4);
                q2 |= int(((qh_cur >> 2) & 0x01010101u) << 4);
                q3 |= int(((qh_cur >> 3) & 0x01010101u) << 4);
                q4 |= int(((qh_cur >> 4) & 0x01010101u) << 4);
                q5 |= int(((qh_cur >> 5) & 0x01010101u) << 4);
                q6 |= int(((qh_cur >> 6) & 0x01010101u) << 4);
                q7 |= int(((qh_cur >> 7) & 0x01010101u) << 4);
            }

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int dot = 0;
                dot = STRATA_DP4A(q0, xlo.x, dot); dot = STRATA_DP4A(q1, xlo.y, dot);
                dot = STRATA_DP4A(q2, xlo.z, dot); dot = STRATA_DP4A(q3, xlo.w, dot);
                dot = STRATA_DP4A(q4, xhi.x, dot); dot = STRATA_DP4A(q5, xhi.y, dot);
                dot = STRATA_DP4A(q6, xhi.z, dot); dot = STRATA_DP4A(q7, xhi.w, dot);
                const float d8 = sx_d8[qb][m];
                const int s32 = sx_s16[qb * 2 + 0][m] + sx_s16[qb * 2 + 1][m];
                if constexpr (LOW_REG) {
                    acc[m] = fmaf(dmf.x * d8, __int2float_rn(dot * sc),
                                  fmaf(-dmf.y * d8, __int2float_rn(s32 * mn), acc[m]));
                } else {
                    sb_d[m] += d8 * __int2float_rn(dot * sc);
                    sb_m[m] += d8 * __int2float_rn(s32 * mn);
                }
            }
            if (kc + 1 < 8) {
                qs_cur = qs_nxt;
                if constexpr (TY == 13) qh_cur = qh_nxt;
            }
        }
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) acc[m] += fmaf(dmf.x, sb_d[m], -dmf.y * sb_m[m]);
        }

    } else {
        // IQ4_XS (23): w = d * (ls - 32) * kvalues_iq4nl[nib]
        const uint2 d_sc = __ldg(&T->d_sc[lane]);
        const uint16_t d_bits = uint16_t(d_sc.x & 0xFFFFu);
        const float dw = __half2float(*reinterpret_cast<const half*>(&d_bits));
        const uint32_t sc_h = d_sc.x >> 16;
        const uint32_t sc_l = d_sc.y;

        float sb_acc[LOW_REG ? 1 : NCOLS];
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) sb_acc[m] = 0.0f;
        }

        uint4 qs_cur = __ldg(&T->qs[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 qs_nxt;
            if (kc + 1 < 8) qs_nxt = __ldg(&T->qs[kc + 1][lane]);
            const int qb = qb_base + kc;
            const int ls = int(((sc_l >> (4 * (kc & 1) + 8 * (kc >> 1))) & 15u) | (((sc_h >> (2 * kc)) & 3u) << 4)) - 32;

            uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
            iq4nl_table16(qs_cur.x, q0, q4);
            iq4nl_table16(qs_cur.y, q1, q5);
            iq4nl_table16(qs_cur.z, q2, q6);
            iq4nl_table16(qs_cur.w, q3, q7);

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int dot = 0;
                dot = STRATA_DP4A(int(q0), xlo.x, dot); dot = STRATA_DP4A(int(q1), xlo.y, dot);
                dot = STRATA_DP4A(int(q2), xlo.z, dot); dot = STRATA_DP4A(int(q3), xlo.w, dot);
                dot = STRATA_DP4A(int(q4), xhi.x, dot); dot = STRATA_DP4A(int(q5), xhi.y, dot);
                dot = STRATA_DP4A(int(q6), xhi.z, dot); dot = STRATA_DP4A(int(q7), xhi.w, dot);
                if constexpr (LOW_REG) {
                    acc[m] = fmaf(dw * sx_d8[qb][m], __int2float_rn(dot * ls), acc[m]);
                } else {
                    sb_acc[m] += sx_d8[qb][m] * __int2float_rn(dot * ls);
                }
            }
            if (kc + 1 < 8) qs_cur = qs_nxt;
        }
        if constexpr (!LOW_REG) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) acc[m] += dw * sb_acc[m];
        }
    }
}

// Helper: cooperatively load [qb0, qb0 + n_load) Q8_1 blocks across NCOLS into SMEM
template<int TY, int NCOLS, int QB_STRIDE>
__device__ __forceinline__ void load_q81_smem(
    const Q81Block* __restrict__ x, int n_q8, int qb0, int n_load, int tid, int nthreads,
    int4  (&sx_qs)[QB_STRIDE][NCOLS][2],
    float (&sx_d8)[QB_STRIDE][NCOLS],
    int   (&sx_s16)[QB_STRIDE * 2][NCOLS]) {
    const int total = NCOLS * n_load;
    for (int idx = tid; idx < total; idx += nthreads) {
        const int m  = idx / n_load;
        const int lq = idx % n_load;
        const Q81Block* xb = x + size_t(m) * n_q8 + qb0 + lq;
        const int* qp = reinterpret_cast<const int*>(xb->qs);
        const int4 qlo = make_int4(qp[0], qp[1], qp[2], qp[3]);
        const int4 qhi = make_int4(qp[4], qp[5], qp[6], qp[7]);
        sx_qs[lq][m][0] = qlo;
        sx_qs[lq][m][1] = qhi;
        sx_d8[lq][m] = __low2float(xb->ds);
        if constexpr (TY != 23) {
            int s0 = 0, s1 = 0;
            s0 = STRATA_DP4A(0x01010101, qlo.x, s0); s0 = STRATA_DP4A(0x01010101, qlo.y, s0);
            s0 = STRATA_DP4A(0x01010101, qlo.z, s0); s0 = STRATA_DP4A(0x01010101, qlo.w, s0);
            s1 = STRATA_DP4A(0x01010101, qhi.x, s1); s1 = STRATA_DP4A(0x01010101, qhi.y, s1);
            s1 = STRATA_DP4A(0x01010101, qhi.z, s1); s1 = STRATA_DP4A(0x01010101, qhi.w, s1);
            sx_s16[lq * 2 + 0][m] = s0;
            sx_s16[lq * 2 + 1][m] = s1;
        }
    }
}

// ============================================================================
// 3. DECODE KERNEL FAMILY A: Full-K SMEM64 SoA-DP4A (n_sb <= 8, 0 inner syncs!)
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_smem64_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int MAX_QB = 64; // up to K = 2048
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rt      = blockIdx.x * 4 + warp_id;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, threadIdx.x, 128, sx_qs, sx_d8, sx_s16);
    __syncthreads();
    if (row >= n_out) return;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto* tile_base = tiles + size_t(rt) * n_sb;
    for (int sb = 0; sb < n_sb; ++sb) {
        eval_superblock_dp4a<TY, NCOLS, MAX_QB>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s16, acc);
    }
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m];
}

// ============================================================================
// 4. DECODE KERNEL FAMILY B: Staged 1-SB SoA-DP4A (arbitrary K > 2048)
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_staged_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int rt      = blockIdx.x * 4 + warp_id;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[8][NCOLS][2];
    __shared__ float sx_d8[8][NCOLS];
    __shared__ int   sx_s16[16][NCOLS];

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const bool valid = (row < n_out);
    const auto* tile_base = tiles + size_t(rt) * n_sb;

    for (int sb = 0; sb < n_sb; ++sb) {
        load_q81_smem<TY, NCOLS, 8>(x, n_q8, sb * 8, 8, threadIdx.x, 128, sx_qs, sx_d8, sx_s16);
        __syncthreads();
        if (valid) {
            eval_superblock_dp4a<TY, NCOLS, 8>(tile_base + sb, lane, 0, sx_qs, sx_d8, sx_s16, acc);
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m];
    }
}

// ============================================================================
// 5. DECODE KERNEL FAMILY C: Deterministic 8-Warp Split-K CTA (small n_out / large K)
//    1 CTA = 8 warps (256 threads) = 1 tile of 32 rows; warps cooperatively stage
//    up to 8 superblocks (64 Q8_1 blocks) into shared union SMEM (<= 22 KiB at M=8 -> 2 CTAs/SM),
//    zero atomicAdd, zero cudaMemset, 100% bitwise deterministic & CUDA Graph safe!
// ============================================================================
template<int TY, int NCOLS> /* SHALE_Q38_WAVE21_GDN_SHEXP_COAL: 24 warps/SM at M<=4 + uniform LOW_REG */
__launch_bounds__(256, (NCOLS <= 4) ? 3 : 2)
__global__ void dense_soa_dp4a_splitk8w_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS  = 8;
    constexpr int MAX_QB = WARPS * 8;  // 64 Q8_1 blocks (8 superblocks) per cooperative stage
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x);
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ union {
        struct {
            int4  sx_qs[MAX_QB][NCOLS][2];
            float sx_d8[MAX_QB][NCOLS];
            int   sx_s16[MAX_QB * 2][NCOLS];
        } c;
        float partial[WARPS - 1][NCOLS][32];
    } sm;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto* tile_base = tiles + size_t(rt) * n_sb;
    for (int sb0 = 0; sb0 < n_sb; sb0 += WARPS) {
        const int n_sb_chunk = (n_sb - sb0 < WARPS) ? (n_sb - sb0) : WARPS;
        load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, sb0 * 8, n_sb_chunk * 8, int(threadIdx.x), 256,
                                         sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16);
        __syncthreads();
        const int sb = sb0 + warp_id;
        if (sb < n_sb && row < n_out) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB, true>(
                tile_base + sb, lane, warp_id * 8, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16, acc);
        }
        __syncthreads();
    }

    if (warp_id > 0) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sm.partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += sm.partial[w][m][lane];
            y[size_t(m) * n_out + row] = v;
        }
    }
}

// ============================================================================
// 5A. DECODE KERNEL FAMILY C1 (Wave 1 D3-A): 2-Warp Split-K CTA for n_sb == 2 (e.g. L.sh_down 512->2048)
//     grid = n_tiles (64 CTAs on 68 SMs vs 16 CTAs in smem64 -> 4x SM utilization!),
//     64 threads (2 warps = 1 SB/warp), <= 6.5 KiB SMEM, 0 global scratch, 0 __threadfence(), 0-ULP deterministic!
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(64, 4)
__global__ void dense_soa_dp4a_splitk2w_sb2_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int MAX_QB = 16;  // exact K = 512 (n_sb == 2)
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x);
    const int row     = rt * 32 + lane;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];
    __shared__ float partial[NCOLS][32];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 64, sx_qs, sx_d8, sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        eval_superblock_dp4a<TY, NCOLS, MAX_QB, (NCOLS >= 6)>(
            tiles + size_t(rt) * 2u + size_t(warp_id), lane, warp_id * 8, sx_qs, sx_d8, sx_s16, acc);
        if (warp_id == 1) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) partial[m][lane] = acc[m];
        }
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m] + partial[m][lane];
    }
}

// ============================================================================
// 5B. DECODE KERNEL FAMILY C2: Deterministic 4-Warp Split-K CTA (medium n_out, 68-SM wave-tail fix)
//     1 CTA = 4 warps (128 threads) = 1 tile of 32 rows; warps split n_sb (4..8) superblocks,
//     sharing full-K SMEM64 activation load. Eliminates 68-SM wave-tail waste on n_tiles in [128, 768]
//     (e.g., 12288x2048 grid 96 -> 384 CTAs; 8192x2048 grid 64 -> 256 CTAs).
//     Zero atomicAdd, 100% bitwise deterministic & CUDA Graph safe!
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_splitk4w_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS  = 4;
    constexpr int MAX_QB = 64; // up to K = 2048 (n_sb <= 8)
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x);
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];
    __shared__ float partial[WARPS - 1][NCOLS][32];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 128, sx_qs, sx_d8, sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        const auto* tile_base = tiles + size_t(rt) * n_sb;
        for (int sb = warp_id; sb < n_sb; sb += WARPS) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s16, acc);
        }
        if (warp_id > 0) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) partial[warp_id - 1][m][lane] = acc[m];
        }
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += partial[w][m][lane];
            y[size_t(m) * n_out + row] = v;
        }
    }
}

// ============================================================================
// 5C. DECODE KERNEL FAMILY C3 (Shale v0.5 D1):
//     - Low-register SMEM64 DP4A (eliminates sb_d/sb_m/sb_acc register bloat for M=6..8)
//     - Deterministic 2-Warp Split-K CTA (1 CTA = 2 tiles x 2 warps, grid = n_tiles/2,
//       fills 68-SM waves on 12288x2048 & 8192x2048 at M=4..5, zero extra syncs!)
//     - Deterministic 16-Warp Full-X Split-K CTA (blk=512 = 16 warps/SM, 1 SB/warp,
//       for 2048x4096 Q5_K/Q4_K at M=1..6!)
// ============================================================================
template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_smem64_lowreg_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int MAX_QB = 64;
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x) * 4 + warp_id;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 128, sx_qs, sx_d8, sx_s16);
    __syncthreads();
    if (row >= n_out) return;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto* tile_base = tiles + size_t(rt) * n_sb;
    for (int sb = 0; sb < n_sb; ++sb) {
        eval_superblock_dp4a<TY, NCOLS, MAX_QB, true>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s16, acc);
    }
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m];
}

template<int TY, int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_dp4a_splitk2w_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int MAX_QB = 64;
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int sub_t   = warp_id >> 1;
    const int sub_w   = warp_id & 1;
    const int rt      = int(blockIdx.x) * 2 + sub_t;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ int4  sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int   sx_s16[MAX_QB * 2][NCOLS];
    __shared__ float partial[2][NCOLS][32];

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 128, sx_qs, sx_d8, sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        const auto* tile_base = tiles + size_t(rt) * n_sb;
        for (int sb = sub_w; sb < n_sb; sb += 2) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB, (NCOLS >= 6)>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s16, acc);
        }
        if (sub_w == 1) {
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) partial[sub_t][m][lane] = acc[m];
        }
    }
    __syncthreads();
    if (sub_w == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) y[size_t(m) * n_out + row] = acc[m] + partial[sub_t][m][lane];
    }
}

template<int TY, int NCOLS>
__launch_bounds__(512, 1)
__global__ void dense_soa_dp4a_splitk16w_fullx_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS  = 16;
    constexpr int MAX_QB = 128; // up to K = 4096 (n_sb <= 16)
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x);
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ union {
        struct {
            int4  sx_qs[MAX_QB][NCOLS][2];
            float sx_d8[MAX_QB][NCOLS];
            int   sx_s16[MAX_QB * 2][NCOLS];
        } c;
        float partial[WARPS - 1][NCOLS][32];
    } sm;

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 512, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        const auto* tile_base = tiles + size_t(rt) * n_sb;
        for (int sb = warp_id; sb < n_sb; sb += WARPS) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB, (NCOLS >= 6)>(tile_base + sb, lane, sb * 8, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16, acc);
        }
    }
    __syncthreads();
    if (warp_id > 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sm.partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += sm.partial[w][m][lane];
            y[size_t(m) * n_out + row] = v;
        }
    }
}

// ============================================================================
// 6. DECODE KERNEL FAMILY D: Persistent SMEM64 Turing IMMA.8816 for Q6_K (M=3..8)
//    Proven 491.5 GB/s (848.8 us) on 248,320 x 2048 LM Head, REG=86, STACK=0!
// ============================================================================
__device__ __forceinline__ void imma_m8n8k16_s8(int& d0, int& d1, int a, int b, int c0, int c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1)
    );
#else
    (void) a; (void) b; d0 = c0; d1 = c1;
#endif
}

/* SHALE_Q38_WAVE30A_INT4TC_DENSE: Native Turing INT4 Tensor Core (360 TOPS, 0-ULP u4 x s8 exact split) */
__device__ __forceinline__ void imma_m8n8k32_u4s4(int& d0, int& d1, uint32_t a, uint32_t b, int c0, int c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1)
    );
#else
    (void) a; (void) b; d0 = c0; d1 = c1;
#endif
}

__device__ __forceinline__ void imma_m8n8k32_u4u4(int& d0, int& d1, uint32_t a, uint32_t b, int c0, int c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k32.row.col.s32.u4.u4.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1)
    );
#else
    (void) a; (void) b; d0 = c0; d1 = c1;
#endif
}

__device__ __forceinline__ uint32_t i4tc_pack_lo_u4(uint32_t qa, uint32_t qb) {
    return (qa & 0x0F0F0F0Fu) | ((qb & 0x0F0F0F0Fu) << 4);
}

__device__ __forceinline__ uint32_t i4tc_pack_hi_s4(uint32_t qa, uint32_t qb) {
    return ((qa >> 4) & 0x0F0F0F0Fu) | (qb & 0xF0F0F0F0u);
}

// SHALE_V07_GSQ_IQ4XS_FAST: 4-Warp (128T) Low-Register (~46r, 6.5 KB SMEM, 0-spill) Q6_K IMMA8816 for M=2..8 (n_tiles<=256)
template<int NCOLS>
__launch_bounds__(128, 4)
__global__ void dense_soa_q6k_imma8816_m8_4w_kernel(
    const Q6KSoATile32* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;
    const int rt      = int(blockIdx.x);

    __shared__ int    sb_b0[16][32];     // 2,048 B: tokens 0..7
    __shared__ float  sb_d8[8][8];       //   256 B
    __shared__ int    sb_s16[16][8];     //   512 B
    __shared__ uint4  s_ql[4][32];       // 2,048 B
    __shared__ uint2  s_qh[4][32];       // 1,024 B
    __shared__ int8_t sw_sc[32][16];     //   512 B
    __shared__ float  sw_dw[32];         //   128 B (total = 6,528 B)

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int r_loc = warp_id * 8 + r_in8;
    const int col0  = k4 * 2;
    const int col1  = col0 + 1;

    float acc0 = 0.f, acc1 = 0.f;
    const Q6KSoATile32* tile_base = tiles + size_t(rt) * size_t(n_sb);

    const int x_col = tid >> 3;
    const int x_kc  = tid & 7;

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        if (tid < 64) {
            if (x_col < NCOLS) {
                const Q81Block* xb = x + size_t(x_col) * size_t(n_q8) + size_t(sb * 8 + x_kc);
                const int* qp = reinterpret_cast<const int*>(xb->qs);
                const int q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
                const int q4 = __ldg(qp + 4), q5 = __ldg(qp + 5), q6 = __ldg(qp + 6), q7 = __ldg(qp + 7);
                sb_b0[x_kc * 2 + 0][x_col * 4 + 0] = q0; sb_b0[x_kc * 2 + 0][x_col * 4 + 1] = q1;
                sb_b0[x_kc * 2 + 0][x_col * 4 + 2] = q2; sb_b0[x_kc * 2 + 0][x_col * 4 + 3] = q3;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 0] = q4; sb_b0[x_kc * 2 + 1][x_col * 4 + 1] = q5;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 2] = q6; sb_b0[x_kc * 2 + 1][x_col * 4 + 3] = q7;
                sb_d8[x_kc][x_col] = __low2float(__ldg(&xb->ds));
                int s0 = 0, s1 = 0;
                s0 = STRATA_DP4A(0x01010101, q0, s0); s0 = STRATA_DP4A(0x01010101, q1, s0);
                s0 = STRATA_DP4A(0x01010101, q2, s0); s0 = STRATA_DP4A(0x01010101, q3, s0);
                s1 = STRATA_DP4A(0x01010101, q4, s1); s1 = STRATA_DP4A(0x01010101, q5, s1);
                s1 = STRATA_DP4A(0x01010101, q6, s1); s1 = STRATA_DP4A(0x01010101, q7, s1);
                sb_s16[x_kc * 2 + 0][x_col] = -32 * s0;
                sb_s16[x_kc * 2 + 1][x_col] = -32 * s1;
            } else {
                sb_b0[x_kc * 2 + 0][x_col * 4 + 0] = 0; sb_b0[x_kc * 2 + 0][x_col * 4 + 1] = 0;
                sb_b0[x_kc * 2 + 0][x_col * 4 + 2] = 0; sb_b0[x_kc * 2 + 0][x_col * 4 + 3] = 0;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 0] = 0; sb_b0[x_kc * 2 + 1][x_col * 4 + 1] = 0;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 2] = 0; sb_b0[x_kc * 2 + 1][x_col * 4 + 3] = 0;
                sb_d8[x_kc][x_col] = 0.0f;
                sb_s16[x_kc * 2 + 0][x_col] = 0;
                sb_s16[x_kc * 2 + 1][x_col] = 0;
            }
        }

        const Q6KSoATile32* T = tile_base + sb;
        if (warp_id == 2) {
            *reinterpret_cast<uint4*>(sw_sc[lane]) = __ldg(&T->sc[lane]);
            const uint16_t db = __ldg(&T->d[lane]);
            sw_dw[lane] = __half2float(*reinterpret_cast<const half*>(&db));
        }
        s_ql[warp_id][lane] = __ldg(&T->ql[warp_id][lane]);
        s_qh[warp_id][lane] = __ldg(&T->qh[warp_id][lane]);
        const uint4 ql_hi_pf = __ldg(&T->ql[4 + warp_id][lane]);
        const uint2 qh_hi_pf = __ldg(&T->qh[4 + warp_id][lane]);
        __syncthreads();

        float sb0 = 0.f, sb1 = 0.f;
        auto eval_kc4 = [&](int kc_base) {
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int kc = kc_base + ki;
                const uint4 ql = s_ql[ki][r_loc];
                const uint2 qh = s_qh[ki][r_loc];
                const uint32_t ul_lo = (k4 & 2) ? ql.y : ql.x;
                const uint32_t ul_hi = (k4 & 2) ? ql.w : ql.z;
                const uint32_t q4_lo = (k4 & 1) ? ((ul_lo >> 4) & 0x0f0f0f0fu) : (ul_lo & 0x0f0f0f0fu);
                const uint32_t q4_hi = (k4 & 1) ? ((ul_hi >> 4) & 0x0f0f0f0fu) : (ul_hi & 0x0f0f0f0fu);
                const uint32_t hb_lo = (k4 == 0) ? (qh.x << 4) : ((k4 == 1) ? (qh.x << 2) : ((k4 == 2) ? qh.x : (qh.x >> 2)));
                const uint32_t hb_hi = (k4 == 0) ? (qh.y << 4) : ((k4 == 1) ? (qh.y << 2) : ((k4 == 2) ? qh.y : (qh.y >> 2)));
                const int a_lo = int(q4_lo | (hb_lo & 0x30303030u));
                const int a_hi = int(q4_hi | (hb_hi & 0x30303030u));

                int dl0, dl1, dh0, dh1;
                imma_m8n8k16_s8(dl0, dl1, a_lo, sb_b0[kc * 2 + 0][lane], sb_s16[kc * 2 + 0][col0], sb_s16[kc * 2 + 0][col1]);
                imma_m8n8k16_s8(dh0, dh1, a_hi, sb_b0[kc * 2 + 1][lane], sb_s16[kc * 2 + 1][col0], sb_s16[kc * 2 + 1][col1]);

                const int sc0 = int(sw_sc[r_loc][kc * 2 + 0]);
                const int sc1 = int(sw_sc[r_loc][kc * 2 + 1]);
                sb0 += sb_d8[kc][col0] * __int2float_rn(dl0 * sc0 + dh0 * sc1);
                sb1 += sb_d8[kc][col1] * __int2float_rn(dl1 * sc0 + dh1 * sc1);
            }
        };

        eval_kc4(0);
        __syncthreads();
        s_ql[warp_id][lane] = ql_hi_pf;
        s_qh[warp_id][lane] = qh_hi_pf;
        __syncthreads();
        eval_kc4(4);

        const float dw = sw_dw[r_loc];
        acc0 += dw * sb0;
        acc1 += dw * sb1;
        __syncthreads();
    }

    const int r = rt * 32 + r_loc;
    if (r < n_out) {
        if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + r] = acc0;
        if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + r] = acc1;
    }
}


// SHALE_Q38_WAVE28_SHARED_TILE_HEAD: Zero-VRAM Tile32-Indexed Q6_K IMMA.8816 (M=1..8, ~58r, 6.5 KB SMEM, 0-spill)
template<int NCOLS>
__launch_bounds__(128, 4)
__global__ void dense_soa_q6k_imma8816_m8_4w_idx_kernel(
    const Q6KSoATile32* __restrict__ tiles,
    const int32_t* __restrict__ tile_ids,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_tiles) {
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;
    const int out_t   = int(blockIdx.x);
    const int rt      = __ldg(tile_ids + out_t);
    const int n_out   = n_tiles << 5;

    __shared__ int    sb_b0[16][32];
    __shared__ float  sb_d8[8][8];
    __shared__ int    sb_s16[16][8];
    __shared__ uint4  s_ql[4][32];
    __shared__ uint2  s_qh[4][32];
    __shared__ int8_t sw_sc[32][16];
    __shared__ float  sw_dw[32];

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int r_loc = warp_id * 8 + r_in8;
    const int col0  = k4 * 2;
    const int col1  = col0 + 1;

    float acc0 = 0.f, acc1 = 0.f;
    const Q6KSoATile32* tile_base = tiles + size_t(rt) * size_t(n_sb);

    const int x_col = tid >> 3;
    const int x_kc  = tid & 7;

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        if (tid < 64) {
            if (x_col < NCOLS) {
                const Q81Block* xb = x + size_t(x_col) * size_t(n_q8) + size_t(sb * 8 + x_kc);
                const int* qp = reinterpret_cast<const int*>(xb->qs);
                const int q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
                const int q4 = __ldg(qp + 4), q5 = __ldg(qp + 5), q6 = __ldg(qp + 6), q7 = __ldg(qp + 7);
                sb_b0[x_kc * 2 + 0][x_col * 4 + 0] = q0; sb_b0[x_kc * 2 + 0][x_col * 4 + 1] = q1;
                sb_b0[x_kc * 2 + 0][x_col * 4 + 2] = q2; sb_b0[x_kc * 2 + 0][x_col * 4 + 3] = q3;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 0] = q4; sb_b0[x_kc * 2 + 1][x_col * 4 + 1] = q5;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 2] = q6; sb_b0[x_kc * 2 + 1][x_col * 4 + 3] = q7;
                sb_d8[x_kc][x_col] = __low2float(__ldg(&xb->ds));
                int s0 = 0, s1 = 0;
                s0 = STRATA_DP4A(0x01010101, q0, s0); s0 = STRATA_DP4A(0x01010101, q1, s0);
                s0 = STRATA_DP4A(0x01010101, q2, s0); s0 = STRATA_DP4A(0x01010101, q3, s0);
                s1 = STRATA_DP4A(0x01010101, q4, s1); s1 = STRATA_DP4A(0x01010101, q5, s1);
                s1 = STRATA_DP4A(0x01010101, q6, s1); s1 = STRATA_DP4A(0x01010101, q7, s1);
                sb_s16[x_kc * 2 + 0][x_col] = -32 * s0;
                sb_s16[x_kc * 2 + 1][x_col] = -32 * s1;
            } else {
                sb_b0[x_kc * 2 + 0][x_col * 4 + 0] = 0; sb_b0[x_kc * 2 + 0][x_col * 4 + 1] = 0;
                sb_b0[x_kc * 2 + 0][x_col * 4 + 2] = 0; sb_b0[x_kc * 2 + 0][x_col * 4 + 3] = 0;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 0] = 0; sb_b0[x_kc * 2 + 1][x_col * 4 + 1] = 0;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 2] = 0; sb_b0[x_kc * 2 + 1][x_col * 4 + 3] = 0;
                sb_d8[x_kc][x_col] = 0.0f;
                sb_s16[x_kc * 2 + 0][x_col] = 0;
                sb_s16[x_kc * 2 + 1][x_col] = 0;
            }
        }

        const Q6KSoATile32* T = tile_base + sb;
        if (warp_id == 2) {
            *reinterpret_cast<uint4*>(sw_sc[lane]) = __ldg(&T->sc[lane]);
            const uint16_t db = __ldg(&T->d[lane]);
            sw_dw[lane] = __half2float(*reinterpret_cast<const half*>(&db));
        }
        s_ql[warp_id][lane] = __ldg(&T->ql[warp_id][lane]);
        s_qh[warp_id][lane] = __ldg(&T->qh[warp_id][lane]);
        const uint4 ql_hi_pf = __ldg(&T->ql[4 + warp_id][lane]);
        const uint2 qh_hi_pf = __ldg(&T->qh[4 + warp_id][lane]);
        __syncthreads();

        float sb0 = 0.f, sb1 = 0.f;
        auto eval_kc4 = [&](int kc_base) {
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int kc = kc_base + ki;
                const uint4 ql = s_ql[ki][r_loc];
                const uint2 qh = s_qh[ki][r_loc];
                const uint32_t ul_lo = (k4 & 2) ? ql.y : ql.x;
                const uint32_t ul_hi = (k4 & 2) ? ql.w : ql.z;
                const uint32_t q4_lo = (k4 & 1) ? ((ul_lo >> 4) & 0x0f0f0f0fu) : (ul_lo & 0x0f0f0f0fu);
                const uint32_t q4_hi = (k4 & 1) ? ((ul_hi >> 4) & 0x0f0f0f0fu) : (ul_hi & 0x0f0f0f0fu);
                const uint32_t hb_lo = (k4 == 0) ? (qh.x << 4) : ((k4 == 1) ? (qh.x << 2) : ((k4 == 2) ? qh.x : (qh.x >> 2)));
                const uint32_t hb_hi = (k4 == 0) ? (qh.y << 4) : ((k4 == 1) ? (qh.y << 2) : ((k4 == 2) ? qh.y : (qh.y >> 2)));
                const int a_lo = int(q4_lo | (hb_lo & 0x30303030u));
                const int a_hi = int(q4_hi | (hb_hi & 0x30303030u));

                int dl0, dl1, dh0, dh1;
                imma_m8n8k16_s8(dl0, dl1, a_lo, sb_b0[kc * 2 + 0][lane], sb_s16[kc * 2 + 0][col0], sb_s16[kc * 2 + 0][col1]);
                imma_m8n8k16_s8(dh0, dh1, a_hi, sb_b0[kc * 2 + 1][lane], sb_s16[kc * 2 + 1][col0], sb_s16[kc * 2 + 1][col1]);

                const int sc0 = int(sw_sc[r_loc][kc * 2 + 0]);
                const int sc1 = int(sw_sc[r_loc][kc * 2 + 1]);
                sb0 += sb_d8[kc][col0] * __int2float_rn(dl0 * sc0 + dh0 * sc1);
                sb1 += sb_d8[kc][col1] * __int2float_rn(dl1 * sc0 + dh1 * sc1);
            }
        };

        eval_kc4(0);
        __syncthreads();
        s_ql[warp_id][lane] = ql_hi_pf;
        s_qh[warp_id][lane] = qh_hi_pf;
        __syncthreads();
        eval_kc4(4);

        const float dw = sw_dw[r_loc];
        acc0 += dw * sb0;
        acc1 += dw * sb1;
        __syncthreads();
    }

    const int r = out_t * 32 + r_loc;
    if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + r] = acc0;
    if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + r] = acc1;
}

template<int NCOLS>
void launch_q6k_idx_m(const Q6KSoATile32* tiles, const int32_t* tile_ids, const Q81Block* x, float* y,
                      int n_in, int n_tiles, cudaStream_t st) {
    static bool init = false;
    if (!init) {
        (void) cudaFuncSetAttribute(dense_soa_q6k_imma8816_m8_4w_idx_kernel<NCOLS>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 50);
        init = true;
    }
    dense_soa_q6k_imma8816_m8_4w_idx_kernel<NCOLS><<<unsigned(n_tiles), 128, 0, st>>>(
        tiles, tile_ids, x, y, n_in, n_tiles);
}

template<int NCOLS>
__launch_bounds__(128, 2)
__global__ void dense_soa_q6k_imma8816_persist_kernel(
    const Q6KSoATile32* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS = 4;
    constexpr int MAX_SB = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;
    const int n_tiles = (n_out + 31) >> 5;

    __shared__ int    sb_b[MAX_SB * 16][32];
    __shared__ float  sb_d8[MAX_SB * 8][8];
    __shared__ int    sb_s16[MAX_SB * 16][8];
    __shared__ int    sw_a[WARPS][32][5];
    __shared__ int8_t sw_sc[WARPS][32][16];
    __shared__ float  sw_dw[WARPS][32];

    const int total_q8 = 8 * n_q8;
    for (int idx = threadIdx.x; idx < total_q8; idx += WARPS * 32) {
        const int col = idx / n_q8;
        const int qb  = idx % n_q8;
        if (col < NCOLS) {
            const Q81Block* xb = x + size_t(col) * n_q8 + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            const int q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const int q4 = qp[4], q5 = qp[5], q6 = qp[6], q7 = qp[7];
            sb_b[qb * 2 + 0][col * 4 + 0] = q0; sb_b[qb * 2 + 0][col * 4 + 1] = q1;
            sb_b[qb * 2 + 0][col * 4 + 2] = q2; sb_b[qb * 2 + 0][col * 4 + 3] = q3;
            sb_b[qb * 2 + 1][col * 4 + 0] = q4; sb_b[qb * 2 + 1][col * 4 + 1] = q5;
            sb_b[qb * 2 + 1][col * 4 + 2] = q6; sb_b[qb * 2 + 1][col * 4 + 3] = q7;
            sb_d8[qb][col] = __low2float(xb->ds);
            int s0 = 0, s1 = 0;
            s0 = STRATA_DP4A(0x01010101, q0, s0); s0 = STRATA_DP4A(0x01010101, q1, s0);
            s0 = STRATA_DP4A(0x01010101, q2, s0); s0 = STRATA_DP4A(0x01010101, q3, s0);
            s1 = STRATA_DP4A(0x01010101, q4, s1); s1 = STRATA_DP4A(0x01010101, q5, s1);
            s1 = STRATA_DP4A(0x01010101, q6, s1); s1 = STRATA_DP4A(0x01010101, q7, s1);
            sb_s16[qb * 2 + 0][col] = -32 * s0;
            sb_s16[qb * 2 + 1][col] = -32 * s1;
        } else {
            sb_b[qb * 2 + 0][col * 4 + 0] = 0; sb_b[qb * 2 + 0][col * 4 + 1] = 0;
            sb_b[qb * 2 + 0][col * 4 + 2] = 0; sb_b[qb * 2 + 0][col * 4 + 3] = 0;
            sb_b[qb * 2 + 1][col * 4 + 0] = 0; sb_b[qb * 2 + 1][col * 4 + 1] = 0;
            sb_b[qb * 2 + 1][col * 4 + 2] = 0; sb_b[qb * 2 + 1][col * 4 + 3] = 0;
            sb_d8[qb][col] = 0.0f;
            sb_s16[qb * 2 + 0][col] = 0;
            sb_s16[qb * 2 + 1][col] = 0;
        }
    }
    __syncthreads();

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int col0  = (lane & 3) * 2;
    const int col1  = col0 + 1;
    const int total_warps = int(gridDim.x) * WARPS;

    for (int rt = int(blockIdx.x) * WARPS + warp_id; rt < n_tiles; rt += total_warps) {
        const int row0 = rt * 32;
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        const Q6KSoATile32* tile_base = tiles + size_t(rt) * n_sb;

        for (int sb = 0; sb < n_sb; ++sb) {
            const Q6KSoATile32* T = tile_base + sb;
            *reinterpret_cast<uint4*>(sw_sc[warp_id][lane]) = __ldg(&T->sc[lane]);
            const uint16_t db = __ldg(&T->d[lane]);
            sw_dw[warp_id][lane] = __half2float(*reinterpret_cast<const half*>(&db));
            __syncwarp();

            float sb0[4] = {0.f, 0.f, 0.f, 0.f};
            float sb1[4] = {0.f, 0.f, 0.f, 0.f};
            uint4 ql_cur = __ldg(&T->ql[0][lane]);
            uint2 qh_cur = __ldg(&T->qh[0][lane]);

#pragma unroll 1
            for (int kc = 0; kc < 8; ++kc) {
                uint4 ql_nxt;
                uint2 qh_nxt;
                if (kc + 1 < 8) {
                    ql_nxt = __ldg(&T->ql[kc + 1][lane]);
                    qh_nxt = __ldg(&T->qh[kc + 1][lane]);
                }
                const int qb = sb * 8 + kc;
                const float d8_c0 = sb_d8[qb][col0];
                const float d8_c1 = sb_d8[qb][col1];
                const int s16_lo_c0 = sb_s16[qb * 2 + 0][col0];
                const int s16_lo_c1 = sb_s16[qb * 2 + 0][col1];
                const int s16_hi_c0 = sb_s16[qb * 2 + 1][col0];
                const int s16_hi_c1 = sb_s16[qb * 2 + 1][col1];
                const int b_lo = sb_b[qb * 2 + 0][lane];
                const int b_hi = sb_b[qb * 2 + 1][lane];

                const uint32_t u0 = ql_cur.x, u1 = ql_cur.y, u2 = ql_cur.z, u3 = ql_cur.w;
                const uint32_t h0 = qh_cur.x, h1 = qh_cur.y;

                sw_a[warp_id][lane][0] = int((u0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x30303030u));
                sw_a[warp_id][lane][1] = int(((u0 >> 4) & 0x0f0f0f0fu) | ((h0 << 2) & 0x30303030u));
                sw_a[warp_id][lane][2] = int((u1 & 0x0f0f0f0fu) | (h0 & 0x30303030u));
                sw_a[warp_id][lane][3] = int(((u1 >> 4) & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
                __syncwarp();

                int dot_lo0[4], dot_lo1[4];
#pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int a = sw_a[warp_id][rg * 8 + r_in8][k4];
                    imma_m8n8k16_s8(dot_lo0[rg], dot_lo1[rg], a, b_lo, s16_lo_c0, s16_lo_c1);
                }
                __syncwarp();

                sw_a[warp_id][lane][0] = int((u2 & 0x0f0f0f0fu) | ((h1 << 4) & 0x30303030u));
                sw_a[warp_id][lane][1] = int(((u2 >> 4) & 0x0f0f0f0fu) | ((h1 << 2) & 0x30303030u));
                sw_a[warp_id][lane][2] = int((u3 & 0x0f0f0f0fu) | (h1 & 0x30303030u));
                sw_a[warp_id][lane][3] = int(((u3 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));
                __syncwarp();

#pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    const int a = sw_a[warp_id][rg * 8 + r_in8][k4];
                    int dot_hi0, dot_hi1;
                    imma_m8n8k16_s8(dot_hi0, dot_hi1, a, b_hi, s16_hi_c0, s16_hi_c1);
                    const int sc0 = int(sw_sc[warp_id][rg * 8 + r_in8][kc * 2 + 0]);
                    const int sc1 = int(sw_sc[warp_id][rg * 8 + r_in8][kc * 2 + 1]);
                    sb0[rg] += d8_c0 * __int2float_rn(dot_lo0[rg] * sc0 + dot_hi0 * sc1);
                    sb1[rg] += d8_c1 * __int2float_rn(dot_lo1[rg] * sc0 + dot_hi1 * sc1);
                }
                __syncwarp();

                if (kc + 1 < 8) { ql_cur = ql_nxt; qh_cur = qh_nxt; }
            }
#pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
                const float dw = sw_dw[warp_id][rg * 8 + r_in8];
                acc0[rg] += dw * sb0[rg];
                acc1[rg] += dw * sb1[rg];
            }
            __syncwarp();
        }
#pragma unroll
        for (int rg = 0; rg < 4; ++rg) {
            const int r = row0 + rg * 8 + r_in8;
            if (r < n_out) {
                if (col0 < NCOLS) y[size_t(col0) * n_out + r] = acc0[rg];
                if (col1 < NCOLS) y[size_t(col1) * n_out + r] = acc1[rg];
            }
        }
    }
}

// ============================================================================
// 7. FALLBACK FP16 DEQUANT FROM TILE32 SoA (for BLAS fallback if ever invoked)
// ============================================================================
__device__ __forceinline__ uint4 pack8_f32_to_u4(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
    const __half2 h0 = __float22half2_rn(make_float2(f0, f1));
    const __half2 h1 = __float22half2_rn(make_float2(f2, f3));
    const __half2 h2 = __float22half2_rn(make_float2(f4, f5));
    const __half2 h3 = __float22half2_rn(make_float2(f6, f7));
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}

template<int TY>
__global__ void __launch_bounds__(256) dense_soa32_dequant_f16_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    const int n_sb = n_in >> 8;
    const size_t total_blks = size_t(n_out) * size_t(n_sb) * 8u;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    // Coalesce across lane=0..31 within each Tile32 (32 consecutive uint4 loads = 512 B) + 128-bit uint4 stores (64 B/thread).
    const int lane   = int(idx & 31u);
    const size_t tkc = idx >> 5;
    const int kc     = int(tkc & 7u);
    const size_t tsb = tkc >> 3;
    const int sb     = int(tsb % size_t(n_sb));
    const int rt     = int(tsb / size_t(n_sb));
    const int row    = (rt << 5) + lane;

    const auto& T = tiles[size_t(rt) * n_sb + sb];
    uint4* const out4 = reinterpret_cast<uint4*>(
        reinterpret_cast<half*>(dst_f16) + size_t(row) * size_t(n_in) + size_t(sb) * 256u + size_t(kc) * 32u);

    if constexpr (TY == 14) {
        const uint4 sc_vec = __ldg(&T.sc[lane]);
        const uint32_t scw = (kc < 2) ? sc_vec.x : ((kc < 4) ? sc_vec.y : ((kc < 6) ? sc_vec.z : sc_vec.w));
        const int sh = (kc & 1) ? 16 : 0;
        const uint16_t d_bits = __ldg(&T.d[lane]);
        const float d = __half2float(*reinterpret_cast<const half*>(&d_bits));
        const float s0 = d * float(int8_t((scw >> (sh + 0)) & 0xFFu));
        const float s1 = d * float(int8_t((scw >> (sh + 8)) & 0xFFu));
        const uint4 ql = __ldg(&T.ql[kc][lane]);
        const uint2 qh = __ldg(&T.qh[kc][lane]);
        const uint32_t u[4] = { ql.x, ql.y, ql.z, ql.w };
        const uint32_t h[2] = { qh.x, qh.y };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t uw  = u[p];
            const uint32_t hw  = h[p >> 1];
            const int hsh      = 4 * (p & 1);
            const uint32_t qv0 = (uw & 0x0f0f0f0fu) | (((hw >> hsh) & 0x03030303u) << 4);
            const uint32_t qv1 = ((uw >> 4) & 0x0f0f0f0fu) | (((hw >> (hsh + 2)) & 0x03030303u) << 4);
            const float sf     = (p < 2) ? s0 : s1;
            out4[p] = pack8_f32_to_u4(
                sf * float(int((qv0 >>  0) & 0xFFu) - 32), sf * float(int((qv0 >>  8) & 0xFFu) - 32),
                sf * float(int((qv0 >> 16) & 0xFFu) - 32), sf * float(int((qv0 >> 24) & 0xFFu) - 32),
                sf * float(int((qv1 >>  0) & 0xFFu) - 32), sf * float(int((qv1 >>  8) & 0xFFu) - 32),
                sf * float(int((qv1 >> 16) & 0xFFu) - 32), sf * float(int((qv1 >> 24) & 0xFFu) - 32));
        }
    } else if constexpr (TY == 13 || TY == 12) {
        const uint4 dm_sc = __ldg(&T.dm_sc[lane]);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));
        int sc = 0, mn = 0;
        k4_scale_min(dm_sc, kc, sc, mn);
        const float sf = dmf.x * float(sc);
        const float mf = dmf.y * float(mn);
        const uint4 qs = __ldg(&T.qs[kc][lane]);
        const uint32_t u[4] = { qs.x, qs.y, qs.z, qs.w };
        uint32_t qh_w = 0;
        if constexpr (TY == 13) qh_w = __ldg(&T.qh[kc][lane]);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t uw = u[p];
            uint32_t qv0 = uw & 0x0f0f0f0fu;
            uint32_t qv1 = (uw >> 4) & 0x0f0f0f0fu;
            if constexpr (TY == 13) {
                qv0 |= (((qh_w >> (2 * p))     & 0x01010101u) << 4);
                qv1 |= (((qh_w >> (2 * p + 1)) & 0x01010101u) << 4);
            }
            out4[p] = pack8_f32_to_u4(
                fmaf(sf, float((qv0 >>  0) & 0xFFu), -mf), fmaf(sf, float((qv0 >>  8) & 0xFFu), -mf),
                fmaf(sf, float((qv0 >> 16) & 0xFFu), -mf), fmaf(sf, float((qv0 >> 24) & 0xFFu), -mf),
                fmaf(sf, float((qv1 >>  0) & 0xFFu), -mf), fmaf(sf, float((qv1 >>  8) & 0xFFu), -mf),
                fmaf(sf, float((qv1 >> 16) & 0xFFu), -mf), fmaf(sf, float((qv1 >> 24) & 0xFFu), -mf));
        }
    } else {
        const uint2 d_sc = __ldg(&T.d_sc[lane]);
        const uint16_t d_bits = uint16_t(d_sc.x & 0xFFFFu);
        const float dw = __half2float(*reinterpret_cast<const half*>(&d_bits));
        const uint32_t sc_h = d_sc.x >> 16;
        const uint32_t sc_l = d_sc.y;
        const int ls = int(((sc_l >> (4 * (kc & 1) + 8 * (kc >> 1))) & 15u) | (((sc_h >> (2 * kc)) & 3u) << 4)) - 32;
        const float sf = dw * float(ls);
        const uint4 qs = __ldg(&T.qs[kc][lane]);
        uint32_t qv[8];
        iq4nl_table16(qs.x, qv[0], qv[4]);
        iq4nl_table16(qs.y, qv[1], qv[5]);
        iq4nl_table16(qs.z, qv[2], qv[6]);
        iq4nl_table16(qs.w, qv[3], qv[7]);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t qv0 = qv[2 * p];
            const uint32_t qv1 = qv[2 * p + 1];
            out4[p] = pack8_f32_to_u4(
                sf * float(int8_t((qv0 >>  0) & 0xFFu)), sf * float(int8_t((qv0 >>  8) & 0xFFu)),
                sf * float(int8_t((qv0 >> 16) & 0xFFu)), sf * float(int8_t((qv0 >> 24) & 0xFFu)),
                sf * float(int8_t((qv1 >>  0) & 0xFFu)), sf * float(int8_t((qv1 >>  8) & 0xFFu)),
                sf * float(int8_t((qv1 >> 16) & 0xFFu)), sf * float(int8_t((qv1 >> 24) & 0xFFu)));
        }
    }
}

// ============================================================================
// 8. LAUNCH DISPATCHERS (carveout=100 cached once per kernel)
// ============================================================================

static bool dense_v05_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DENSE_V05");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        return true;
    }();
    return on;
}


// ============================================================================
// SHALE_Q38_WAVE20_DECODE_SOA_GR: Native K=2560 (n_sb == 10) Zero-Idle Split-K Kernels
//   1. splitk2w_k10: 128T (2 tiles x 2 warps, 5 SBs/warp), 27.5 KiB union SMEM -> 2 CTAs/SM, 3 syncs vs 20!
//   2. splitk10w_k10<PAIR>: 320T (10 warps x 1 SB/warp, 0 idle warps!), 27.5 KiB union SMEM -> 2 CTAs/SM,
//      0-ULP sequential warp0 reduction + optional paired launch for (wk,wv) & (sh_gate,sh_up).
// ============================================================================
static bool dense_w20_k10_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DENSE_W20_K10");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    return on;
}

template<int TY, int NCOLS> /* SHALE_Q38_WAVE21_GDN_SHEXP_COAL: high-occupancy M<=4 + uniform LOW_REG */
__launch_bounds__(128, (NCOLS <= 4) ? 4 : 2)
__global__ void dense_soa_dp4a_splitk2w_k10_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int MAX_QB = 80;  // exact K = 2560 (n_sb == 10)
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int sub_t   = warp_id >> 1;
    const int sub_w   = warp_id & 1;
    const int rt      = int(blockIdx.x) * 2 + sub_t;
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ union {
        struct {
            int4  sx_qs[MAX_QB][NCOLS][2];
            float sx_d8[MAX_QB][NCOLS];
            int   sx_s16[MAX_QB * 2][NCOLS];
        } c;
        float partial[2][NCOLS][32];
    } sm;

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 128, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (row < n_out) {
        const auto* tile_base = tiles + size_t(rt) * size_t(n_sb);
        for (int sb = sub_w; sb < n_sb; sb += 2) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB, true>(
                tile_base + sb, lane, sb * 8, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16, acc);
        }
    }
    __syncthreads();
    if (sub_w == 1 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sm.partial[sub_t][m][lane] = acc[m];
    }
    __syncthreads();
    if (sub_w == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) y[size_t(m) * size_t(n_out) + row] = acc[m] + sm.partial[sub_t][m][lane];
    }
}

template<int TY, int NCOLS, bool PAIR>
__launch_bounds__(320, 2)
__global__ void dense_soa_dp4a_splitk10w_k10_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles1,
    const typename SoaTileOf<TY>::Type* __restrict__ tiles2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int nt1) {
    constexpr int WARPS  = 10;
    constexpr int MAX_QB = 80;  // exact K = 2560 (n_sb == 10)
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= nt1);
    const auto* tiles    = is_second ? tiles2 : tiles1;
    float* y             = is_second ? y2 : y1;
    const int n_out      = is_second ? n_out2 : n_out1;
    const int rt         = is_second ? (int(blockIdx.x) - nt1) : int(blockIdx.x);
    const int row        = rt * 32 + lane;

    __shared__ union {
        struct {
            int4  sx_qs[MAX_QB][NCOLS][2];
            float sx_d8[MAX_QB][NCOLS];
            int   sx_s16[MAX_QB * 2][NCOLS];
        } c;
        float partial[WARPS - 1][NCOLS][32];
    } sm;

    load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 320, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16);
    __syncthreads();

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (warp_id < n_sb && row < n_out) {
        const auto* tile_base = tiles + size_t(rt) * size_t(n_sb);
        eval_superblock_dp4a<TY, NCOLS, MAX_QB, true>(
            tile_base + warp_id, lane, warp_id * 8, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16, acc);
    }
    __syncthreads();
    if (warp_id > 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sm.partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += sm.partial[w][m][lane];
            y[size_t(m) * size_t(n_out) + row] = v;
        }
    }
}


// ============================================================================
// SHALE_Q38_WAVE26_Q4K5K_IMMA: Turing INT8 Tensor Core (IMMA.8816) for Q4_K(12) & Q5_K(13) at M=2..8
//   0 B extra VRAM, ~48-56 regs, 5.2-11.3 KiB SMEM, 100% deterministic, STACK:0 / LOCAL:0.
//   Env: STRATA_Q4K5K_IMMA (default 2 = min NCOLS; 0 = disable).
// ============================================================================
static int dense_q4k5k_imma_min_m() {
    static const int min_m = [] {
        const char* v = std::getenv("STRATA_Q4K5K_IMMA");
        if (v && v[0] != '\0') return std::atoi(v);
        return 2;
    }();
    return min_m;
}

template<int TY>
__device__ __forceinline__ void eval_q4k5k_imma_kc4(
    int kc_base, int r_loc, int lane, int k4, int col0, int col1,
    const uint4& dm_sc,
    const int      (&sb_b0)[16][32],
    const float    (&sb_d8)[8][8],
    const int      (&sb_s32)[8][8],
    const uint4    (&s_qs)[4][32],
    const uint32_t (&s_qh)[TY == 13 ? 4 : 1][32],
    float& sb_d0, float& sb_d1, float& sb_m0, float& sb_m1) {
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int kc = kc_base + ki;
        const uint4 qs = s_qs[ki][r_loc];
        const uint32_t ul_lo = (k4 & 2) ? qs.y : qs.x;
        const uint32_t ul_hi = (k4 & 2) ? qs.w : qs.z;
        uint32_t a_lo = (k4 & 1) ? ((ul_lo >> 4) & 0x0f0f0f0fu) : (ul_lo & 0x0f0f0f0fu);
        uint32_t a_hi = (k4 & 1) ? ((ul_hi >> 4) & 0x0f0f0f0fu) : (ul_hi & 0x0f0f0f0fu);
        if constexpr (TY == 13) {
            const uint32_t qh = s_qh[ki][r_loc];
            a_lo |= (((qh >> k4)       & 0x01010101u) << 4);
            a_hi |= (((qh >> (k4 + 4)) & 0x01010101u) << 4);
        }

        int dot0 = 0, dot1 = 0;
        imma_m8n8k16_s8(dot0, dot1, int(a_lo), sb_b0[kc * 2 + 0][lane], 0, 0);
        imma_m8n8k16_s8(dot0, dot1, int(a_hi), sb_b0[kc * 2 + 1][lane], dot0, dot1);

        int sc = 0, mn = 0;
        k4_scale_min(dm_sc, kc, sc, mn);
        const float d8_0 = sb_d8[kc][col0];
        const float d8_1 = sb_d8[kc][col1];
        sb_d0 += d8_0 * __int2float_rn(dot0 * sc);
        sb_d1 += d8_1 * __int2float_rn(dot1 * sc);
        sb_m0 += d8_0 * __int2float_rn(sb_s32[kc][col0] * mn);
        sb_m1 += d8_1 * __int2float_rn(sb_s32[kc][col1] * mn);
    }
}

template<int TY, int NCOLS>
__launch_bounds__(128, 4)
__global__ void dense_soa_q4k5k_imma8816_m8_4w_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;
    const int rt      = int(blockIdx.x);

    __shared__ int      sb_b0[16][32];
    __shared__ float    sb_d8[8][8];
    __shared__ int      sb_s32[8][8];
    __shared__ uint4    s_qs[4][32];
    __shared__ uint32_t s_qh[TY == 13 ? 4 : 1][32];
    __shared__ uint4    sw_dm_sc[32];

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int r_loc = warp_id * 8 + r_in8;
    const int col0  = k4 * 2;
    const int col1  = col0 + 1;

    float acc0 = 0.f, acc1 = 0.f;
    const auto* tile_base = tiles + size_t(rt) * size_t(n_sb);

    const int x_col = tid >> 3;
    const int x_kc  = tid & 7;

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        if (tid < 64) {
            if (x_col < NCOLS) {
                const Q81Block* xb = x + size_t(x_col) * size_t(n_q8) + size_t(sb * 8 + x_kc);
                const int* qp = reinterpret_cast<const int*>(xb->qs);
                const int q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
                const int q4 = __ldg(qp + 4), q5 = __ldg(qp + 5), q6 = __ldg(qp + 6), q7 = __ldg(qp + 7);
                sb_b0[x_kc * 2 + 0][x_col * 4 + 0] = q0; sb_b0[x_kc * 2 + 0][x_col * 4 + 1] = q1;
                sb_b0[x_kc * 2 + 0][x_col * 4 + 2] = q2; sb_b0[x_kc * 2 + 0][x_col * 4 + 3] = q3;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 0] = q4; sb_b0[x_kc * 2 + 1][x_col * 4 + 1] = q5;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 2] = q6; sb_b0[x_kc * 2 + 1][x_col * 4 + 3] = q7;
                sb_d8[x_kc][x_col] = __low2float(__ldg(&xb->ds));
                int s32 = 0;
                s32 = STRATA_DP4A(0x01010101, q0, s32); s32 = STRATA_DP4A(0x01010101, q1, s32);
                s32 = STRATA_DP4A(0x01010101, q2, s32); s32 = STRATA_DP4A(0x01010101, q3, s32);
                s32 = STRATA_DP4A(0x01010101, q4, s32); s32 = STRATA_DP4A(0x01010101, q5, s32);
                s32 = STRATA_DP4A(0x01010101, q6, s32); s32 = STRATA_DP4A(0x01010101, q7, s32);
                sb_s32[x_kc][x_col] = s32;
            } else {
                sb_b0[x_kc * 2 + 0][x_col * 4 + 0] = 0; sb_b0[x_kc * 2 + 0][x_col * 4 + 1] = 0;
                sb_b0[x_kc * 2 + 0][x_col * 4 + 2] = 0; sb_b0[x_kc * 2 + 0][x_col * 4 + 3] = 0;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 0] = 0; sb_b0[x_kc * 2 + 1][x_col * 4 + 1] = 0;
                sb_b0[x_kc * 2 + 1][x_col * 4 + 2] = 0; sb_b0[x_kc * 2 + 1][x_col * 4 + 3] = 0;
                sb_d8[x_kc][x_col] = 0.0f;
                sb_s32[x_kc][x_col] = 0;
            }
        }

        const auto* T = tile_base + sb;
        if (warp_id == 2) {
            sw_dm_sc[lane] = __ldg(&T->dm_sc[lane]);
        }
        s_qs[warp_id][lane] = __ldg(&T->qs[warp_id][lane]);
        const uint4 qs_hi_pf = __ldg(&T->qs[4 + warp_id][lane]);
        uint32_t qh_hi_pf = 0;
        if constexpr (TY == 13) {
            s_qh[warp_id][lane] = __ldg(&T->qh[warp_id][lane]);
            qh_hi_pf = __ldg(&T->qh[4 + warp_id][lane]);
        }
        __syncthreads();

        const uint4 dm_sc = sw_dm_sc[r_loc];
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));
        float sb_d0 = 0.f, sb_d1 = 0.f, sb_m0 = 0.f, sb_m1 = 0.f;

        eval_q4k5k_imma_kc4<TY>(0, r_loc, lane, k4, col0, col1, dm_sc,
                                sb_b0, sb_d8, sb_s32, s_qs, s_qh, sb_d0, sb_d1, sb_m0, sb_m1);
        __syncthreads();
        s_qs[warp_id][lane] = qs_hi_pf;
        if constexpr (TY == 13) s_qh[warp_id][lane] = qh_hi_pf;
        __syncthreads();
        eval_q4k5k_imma_kc4<TY>(4, r_loc, lane, k4, col0, col1, dm_sc,
                                sb_b0, sb_d8, sb_s32, s_qs, s_qh, sb_d0, sb_d1, sb_m0, sb_m1);

        acc0 += fmaf(dmf.x, sb_d0, -dmf.y * sb_m0);
        acc1 += fmaf(dmf.x, sb_d1, -dmf.y * sb_m1);
        __syncthreads();
    }

    const int r = rt * 32 + r_loc;
    if (r < n_out) {
        if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + r] = acc0;
        if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + r] = acc1;
    }
}

template<int TY, int NCOLS, bool PAIR>
__launch_bounds__(256, 2)
__global__ void dense_soa_q4k5k_imma8816_m8_sk2_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles1,
    const typename SoaTileOf<TY>::Type* __restrict__ tiles2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int nt1) {
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int half_w  = warp_id >> 2;   // 0 or 1
    const int sub_w   = warp_id & 3;    // 0..3
    const int sub_tid = tid & 127;      // 0..127
    const int n_sb    = n_in >> 8;      // guaranteed even >= 8 by dispatcher
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= nt1);
    const auto* tiles    = is_second ? tiles2 : tiles1;
    float* y             = is_second ? y2 : y1;
    const int n_out      = is_second ? n_out2 : n_out1;
    const int rt         = is_second ? (int(blockIdx.x) - nt1) : int(blockIdx.x);

    struct HalfSmem {
        int      sb_b0[16][32];
        float    sb_d8[8][8];
        int      sb_s32[8][8];
        uint4    s_qs[4][32];
        uint32_t s_qh[TY == 13 ? 4 : 1][32];
        uint4    sw_dm_sc[32];
    };
    __shared__ union {
        HalfSmem h[2];
        float    red[32][8];
    } sm;

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int r_loc = sub_w * 8 + r_in8;
    const int col0  = k4 * 2;
    const int col1  = col0 + 1;

    float acc0 = 0.f, acc1 = 0.f;
    const auto* tile_base = tiles + size_t(rt) * size_t(n_sb);

    const int x_col = sub_tid >> 3;
    const int x_kc  = sub_tid & 7;
    HalfSmem& H = sm.h[half_w];

#pragma unroll 1
    for (int sb = half_w; sb < n_sb; sb += 2) {
        if (sub_tid < 64) {
            if (x_col < NCOLS) {
                const Q81Block* xb = x + size_t(x_col) * size_t(n_q8) + size_t(sb * 8 + x_kc);
                const int* qp = reinterpret_cast<const int*>(xb->qs);
                const int q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
                const int q4 = __ldg(qp + 4), q5 = __ldg(qp + 5), q6 = __ldg(qp + 6), q7 = __ldg(qp + 7);
                H.sb_b0[x_kc * 2 + 0][x_col * 4 + 0] = q0; H.sb_b0[x_kc * 2 + 0][x_col * 4 + 1] = q1;
                H.sb_b0[x_kc * 2 + 0][x_col * 4 + 2] = q2; H.sb_b0[x_kc * 2 + 0][x_col * 4 + 3] = q3;
                H.sb_b0[x_kc * 2 + 1][x_col * 4 + 0] = q4; H.sb_b0[x_kc * 2 + 1][x_col * 4 + 1] = q5;
                H.sb_b0[x_kc * 2 + 1][x_col * 4 + 2] = q6; H.sb_b0[x_kc * 2 + 1][x_col * 4 + 3] = q7;
                H.sb_d8[x_kc][x_col] = __low2float(__ldg(&xb->ds));
                int s32 = 0;
                s32 = STRATA_DP4A(0x01010101, q0, s32); s32 = STRATA_DP4A(0x01010101, q1, s32);
                s32 = STRATA_DP4A(0x01010101, q2, s32); s32 = STRATA_DP4A(0x01010101, q3, s32);
                s32 = STRATA_DP4A(0x01010101, q4, s32); s32 = STRATA_DP4A(0x01010101, q5, s32);
                s32 = STRATA_DP4A(0x01010101, q6, s32); s32 = STRATA_DP4A(0x01010101, q7, s32);
                H.sb_s32[x_kc][x_col] = s32;
            } else {
                H.sb_b0[x_kc * 2 + 0][x_col * 4 + 0] = 0; H.sb_b0[x_kc * 2 + 0][x_col * 4 + 1] = 0;
                H.sb_b0[x_kc * 2 + 0][x_col * 4 + 2] = 0; H.sb_b0[x_kc * 2 + 0][x_col * 4 + 3] = 0;
                H.sb_b0[x_kc * 2 + 1][x_col * 4 + 0] = 0; H.sb_b0[x_kc * 2 + 1][x_col * 4 + 1] = 0;
                H.sb_b0[x_kc * 2 + 1][x_col * 4 + 2] = 0; H.sb_b0[x_kc * 2 + 1][x_col * 4 + 3] = 0;
                H.sb_d8[x_kc][x_col] = 0.0f;
                H.sb_s32[x_kc][x_col] = 0;
            }
        }

        const auto* T = tile_base + sb;
        if (sub_w == 2) {
            H.sw_dm_sc[lane] = __ldg(&T->dm_sc[lane]);
        }
        H.s_qs[sub_w][lane] = __ldg(&T->qs[sub_w][lane]);
        const uint4 qs_hi_pf = __ldg(&T->qs[4 + sub_w][lane]);
        uint32_t qh_hi_pf = 0;
        if constexpr (TY == 13) {
            H.s_qh[sub_w][lane] = __ldg(&T->qh[sub_w][lane]);
            qh_hi_pf = __ldg(&T->qh[4 + sub_w][lane]);
        }
        __syncthreads();

        const uint4 dm_sc = H.sw_dm_sc[r_loc];
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));
        float sb_d0 = 0.f, sb_d1 = 0.f, sb_m0 = 0.f, sb_m1 = 0.f;

        eval_q4k5k_imma_kc4<TY>(0, r_loc, lane, k4, col0, col1, dm_sc,
                                H.sb_b0, H.sb_d8, H.sb_s32, H.s_qs, H.s_qh, sb_d0, sb_d1, sb_m0, sb_m1);
        __syncthreads();
        H.s_qs[sub_w][lane] = qs_hi_pf;
        if constexpr (TY == 13) H.s_qh[sub_w][lane] = qh_hi_pf;
        __syncthreads();
        eval_q4k5k_imma_kc4<TY>(4, r_loc, lane, k4, col0, col1, dm_sc,
                                H.sb_b0, H.sb_d8, H.sb_s32, H.s_qs, H.s_qh, sb_d0, sb_d1, sb_m0, sb_m1);

        acc0 += fmaf(dmf.x, sb_d0, -dmf.y * sb_m0);
        acc1 += fmaf(dmf.x, sb_d1, -dmf.y * sb_m1);
        __syncthreads();
    }

    if (half_w == 1) {
        sm.red[r_loc][col0] = acc0;
        sm.red[r_loc][col1] = acc1;
    }
    __syncthreads();
    if (half_w == 0) {
        const int r = rt * 32 + r_loc;
        if (r < n_out) {
            if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + r] = acc0 + sm.red[r_loc][col0];
            if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + r] = acc1 + sm.red[r_loc][col1];
        }
    }
}

// ============================================================================
// SHALE_Q38_WAVE30A_INT4TC_DENSE: Native Turing INT4 TC (m8n8k32) for Q4_K(12) at M=2..8
//   Zero weight bit-unpacking (direct coalesced uint32_t loads from Q4KSoATile32::qs),
//   ZERO s_qs SMEM (3.0 KiB total -> 6 CTAs/SM), 1 syncthreads/SB, 0-ULP exact, 0-Spill.
//   Env: STRATA_Q4K_I4TC (default 2 = min NCOLS; 0 = disable).
// ============================================================================
static int dense_q4k_i4tc_min_m() {
    static const int min_m = [] {
        const char* v = std::getenv("STRATA_Q4K_I4TC");
        if (v && v[0] != '\0') return std::atoi(v);
        return 2;
    }();
    return min_m;
}

/* SHALE_Q38_WAVE34_IMMA_Q5_Q6_ROUTE: Keep Wave 30A 6-CTA/SM m8_4w (50.96 us) + add 16-row sk2_r16 (6 CTAs/SM) */
template<int NCOLS>
__launch_bounds__(128, 6)
__global__ void dense_soa_q4k_i4tc_m8_4w_kernel(
    const Q4KSoATile32* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;
    const int rt      = int(blockIdx.x);

    __shared__ uint32_t sb_b_hi[8][32];
    __shared__ uint32_t sb_b_lo[8][32];
    __shared__ float    sb_d8[8][8];
    __shared__ int      sb_s32[8][8];
    __shared__ uint4    sw_dm_sc[32];

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int r_loc = warp_id * 8 + r_in8;
    const int col0  = k4 * 2;
    const int col1  = col0 + 1;

    float acc0 = 0.f, acc1 = 0.f;
    const Q4KSoATile32* tile_base = tiles + size_t(rt) * size_t(n_sb);

    const int x_col = tid >> 3;
    const int x_kc  = tid & 7;

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        if (tid < 64) {
            if (x_col < NCOLS) {
                const Q81Block* xb = x + size_t(x_col) * size_t(n_q8) + size_t(sb * 8 + x_kc);
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(xb->qs);
                const uint32_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
                const uint32_t q4 = __ldg(qp + 4), q5 = __ldg(qp + 5), q6 = __ldg(qp + 6), q7 = __ldg(qp + 7);
                sb_b_lo[x_kc][x_col * 4 + 0] = i4tc_pack_lo_u4(q0, q1);
                sb_b_lo[x_kc][x_col * 4 + 1] = i4tc_pack_lo_u4(q2, q3);
                sb_b_lo[x_kc][x_col * 4 + 2] = i4tc_pack_lo_u4(q4, q5);
                sb_b_lo[x_kc][x_col * 4 + 3] = i4tc_pack_lo_u4(q6, q7);
                sb_b_hi[x_kc][x_col * 4 + 0] = i4tc_pack_hi_s4(q0, q1);
                sb_b_hi[x_kc][x_col * 4 + 1] = i4tc_pack_hi_s4(q2, q3);
                sb_b_hi[x_kc][x_col * 4 + 2] = i4tc_pack_hi_s4(q4, q5);
                sb_b_hi[x_kc][x_col * 4 + 3] = i4tc_pack_hi_s4(q6, q7);
                sb_d8[x_kc][x_col] = __low2float(__ldg(&xb->ds));
                int s32 = 0;
                s32 = STRATA_DP4A(0x01010101, int(q0), s32); s32 = STRATA_DP4A(0x01010101, int(q1), s32);
                s32 = STRATA_DP4A(0x01010101, int(q2), s32); s32 = STRATA_DP4A(0x01010101, int(q3), s32);
                s32 = STRATA_DP4A(0x01010101, int(q4), s32); s32 = STRATA_DP4A(0x01010101, int(q5), s32);
                s32 = STRATA_DP4A(0x01010101, int(q6), s32); s32 = STRATA_DP4A(0x01010101, int(q7), s32);
                sb_s32[x_kc][x_col] = s32;
            } else {
                sb_b_lo[x_kc][x_col * 4 + 0] = 0u; sb_b_lo[x_kc][x_col * 4 + 1] = 0u;
                sb_b_lo[x_kc][x_col * 4 + 2] = 0u; sb_b_lo[x_kc][x_col * 4 + 3] = 0u;
                sb_b_hi[x_kc][x_col * 4 + 0] = 0u; sb_b_hi[x_kc][x_col * 4 + 1] = 0u;
                sb_b_hi[x_kc][x_col * 4 + 2] = 0u; sb_b_hi[x_kc][x_col * 4 + 3] = 0u;
                sb_d8[x_kc][x_col] = 0.0f;
                sb_s32[x_kc][x_col] = 0;
            }
        }
        const Q4KSoATile32* T = tile_base + sb;
        if (warp_id == 2) {
            sw_dm_sc[lane] = __ldg(&T->dm_sc[lane]);
        }
        const uint32_t* const qs_warp = reinterpret_cast<const uint32_t*>(&T->qs[0][warp_id * 8]);
        uint32_t a_cur = __ldg(qs_warp + lane);
        __syncthreads();

        const uint4 dm_sc = sw_dm_sc[r_loc];
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));
        float sb_d0 = 0.f, sb_d1 = 0.f, sb_m0 = 0.f, sb_m1 = 0.f;

#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const uint32_t a_nxt = (kc + 1 < 8) ? __ldg(qs_warp + (kc + 1) * 128 + lane) : 0u;
            int d_hi0, d_hi1, d_lo0, d_lo1;
            imma_m8n8k32_u4s4(d_hi0, d_hi1, a_cur, sb_b_hi[kc][lane], 0, 0);
            imma_m8n8k32_u4u4(d_lo0, d_lo1, a_cur, sb_b_lo[kc][lane], 0, 0);
            const int dot0 = (d_hi0 << 4) + d_lo0;
            const int dot1 = (d_hi1 << 4) + d_lo1;
            int sc = 0, mn = 0;
            k4_scale_min(dm_sc, kc, sc, mn);
            if (col0 < NCOLS) {
                const float d8_0 = sb_d8[kc][col0];
                sb_d0 += d8_0 * __int2float_rn(dot0 * sc);
                sb_m0 += d8_0 * __int2float_rn(sb_s32[kc][col0] * mn);
            }
            if (col1 < NCOLS) {
                const float d8_1 = sb_d8[kc][col1];
                sb_d1 += d8_1 * __int2float_rn(dot1 * sc);
                sb_m1 += d8_1 * __int2float_rn(sb_s32[kc][col1] * mn);
            }
            a_cur = a_nxt;
        }

        acc0 += fmaf(dmf.x, sb_d0, -dmf.y * sb_m0);
        acc1 += fmaf(dmf.x, sb_d1, -dmf.y * sb_m1);
        __syncthreads();
    }

    const int r = rt * 32 + r_loc;
    if (r < n_out) {
        if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + r] = acc0;
        if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + r] = acc1;
    }
}

/* SHALE_Q38_WAVE45_BLITZ: 64-thread (2 warps = Split-K=2, 8 rows/CTA = 4x grid!) zero-bar.sync Q4_K INT4 TC kernel.
   Eliminates 53% idle SMs on n_tiles=16 (gX 32->64) & 50% tail wave on n_tiles=40 (gX 80->160) & boosts n_tiles=80 (160->320)! */
template<int NCOLS, bool PAIR>
__launch_bounds__(64, 12)
__global__ void dense_soa_q4k_i4tc_m8_sk2_r8_kernel(
    const Q4KSoATile32* __restrict__ tiles1,
    const Q4KSoATile32* __restrict__ tiles2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int nt1_r8) {
    const int tid     = int(threadIdx.x);
    const int half_w  = tid >> 5;   // 0 or 1 (1 warp per Split-K half -> __syncwarp(), 0 bar.sync!)
    const int lane    = tid & 31;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= nt1_r8);
    const Q4KSoATile32* tiles = is_second ? tiles2 : tiles1;
    float* y             = is_second ? y2 : y1;
    const int n_out      = is_second ? n_out2 : n_out1;
    const int r8_id      = is_second ? (int(blockIdx.x) - nt1_r8) : int(blockIdx.x);
    const int rt         = r8_id >> 2;
    const int r8_off     = (r8_id & 3) * 8;

    struct HalfSmemI4 {
        uint32_t sb_b_hi[8][32];
        uint32_t sb_b_lo[8][32];
        float    sb_d8[8][8];
        int      sb_s32[8][8];
    };
    __shared__ union {
        HalfSmemI4 h[2];
        float      red[8][8];
    } sm;

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int r_loc = r8_off + r_in8;
    const int col0  = k4 * 2;
    const int col1  = col0 + 1;

    float acc0 = 0.f, acc1 = 0.f;
    const Q4KSoATile32* tile_base = tiles + size_t(rt) * size_t(n_sb);
    HalfSmemI4& H = sm.h[half_w];

    const int x_col0 = lane >> 3;  // 0..3
    const int x_kc   = lane & 7;   // 0..7
    if constexpr (NCOLS <= 4) {
        // Zero dead columns 4..7 ONCE before the K loop (never touched again!)
        const int xc_hi = 4 + x_col0;
        H.sb_b_lo[x_kc][xc_hi * 4 + 0] = 0u; H.sb_b_lo[x_kc][xc_hi * 4 + 1] = 0u;
        H.sb_b_lo[x_kc][xc_hi * 4 + 2] = 0u; H.sb_b_lo[x_kc][xc_hi * 4 + 3] = 0u;
        H.sb_b_hi[x_kc][xc_hi * 4 + 0] = 0u; H.sb_b_hi[x_kc][xc_hi * 4 + 1] = 0u;
        H.sb_b_hi[x_kc][xc_hi * 4 + 2] = 0u; H.sb_b_hi[x_kc][xc_hi * 4 + 3] = 0u;
        H.sb_d8[x_kc][xc_hi] = 0.0f;
        H.sb_s32[x_kc][xc_hi] = 0;
    }

#pragma unroll 1
    for (int sb = half_w; sb < n_sb; sb += 2) {
        auto load_col = [&](int xc) __attribute__((always_inline)) {
            if (xc < NCOLS) {
                const Q81Block* xb = x + size_t(xc) * size_t(n_q8) + size_t(sb * 8 + x_kc);
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(xb->qs);
                const uint32_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
                const uint32_t q4 = __ldg(qp + 4), q5 = __ldg(qp + 5), q6 = __ldg(qp + 6), q7 = __ldg(qp + 7);
                H.sb_b_lo[x_kc][xc * 4 + 0] = i4tc_pack_lo_u4(q0, q1);
                H.sb_b_lo[x_kc][xc * 4 + 1] = i4tc_pack_lo_u4(q2, q3);
                H.sb_b_lo[x_kc][xc * 4 + 2] = i4tc_pack_lo_u4(q4, q5);
                H.sb_b_lo[x_kc][xc * 4 + 3] = i4tc_pack_lo_u4(q6, q7);
                H.sb_b_hi[x_kc][xc * 4 + 0] = i4tc_pack_hi_s4(q0, q1);
                H.sb_b_hi[x_kc][xc * 4 + 1] = i4tc_pack_hi_s4(q2, q3);
                H.sb_b_hi[x_kc][xc * 4 + 2] = i4tc_pack_hi_s4(q4, q5);
                H.sb_b_hi[x_kc][xc * 4 + 3] = i4tc_pack_hi_s4(q6, q7);
                H.sb_d8[x_kc][xc] = __low2float(__ldg(&xb->ds));
                int s32 = 0;
                s32 = STRATA_DP4A(0x01010101, int(q0), s32); s32 = STRATA_DP4A(0x01010101, int(q1), s32);
                s32 = STRATA_DP4A(0x01010101, int(q2), s32); s32 = STRATA_DP4A(0x01010101, int(q3), s32);
                s32 = STRATA_DP4A(0x01010101, int(q4), s32); s32 = STRATA_DP4A(0x01010101, int(q5), s32);
                s32 = STRATA_DP4A(0x01010101, int(q6), s32); s32 = STRATA_DP4A(0x01010101, int(q7), s32);
                H.sb_s32[x_kc][xc] = s32;
            } else {
                H.sb_b_lo[x_kc][xc * 4 + 0] = 0u; H.sb_b_lo[x_kc][xc * 4 + 1] = 0u;
                H.sb_b_lo[x_kc][xc * 4 + 2] = 0u; H.sb_b_lo[x_kc][xc * 4 + 3] = 0u;
                H.sb_b_hi[x_kc][xc * 4 + 0] = 0u; H.sb_b_hi[x_kc][xc * 4 + 1] = 0u;
                H.sb_b_hi[x_kc][xc * 4 + 2] = 0u; H.sb_b_hi[x_kc][xc * 4 + 3] = 0u;
                H.sb_d8[x_kc][xc] = 0.0f;
                H.sb_s32[x_kc][xc] = 0;
            }
        };
        load_col(x_col0);
        if constexpr (NCOLS > 4) load_col(4 + x_col0);

        const Q4KSoATile32* T = tile_base + sb;
        const uint4 dm_sc = __ldg(&T->dm_sc[r_loc]);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));
        const uint32_t* const qs_warp = reinterpret_cast<const uint32_t*>(&T->qs[0][r8_off]);
        uint32_t a_cur = __ldg(qs_warp + lane);
        __syncwarp();

        float sb_d0 = 0.f, sb_d1 = 0.f, sb_m0 = 0.f, sb_m1 = 0.f;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const uint32_t a_nxt = (kc + 1 < 8) ? __ldg(qs_warp + (kc + 1) * 128 + lane) : 0u;
            int d_hi0, d_hi1, d_lo0, d_lo1;
            imma_m8n8k32_u4s4(d_hi0, d_hi1, a_cur, H.sb_b_hi[kc][lane], 0, 0);
            imma_m8n8k32_u4u4(d_lo0, d_lo1, a_cur, H.sb_b_lo[kc][lane], 0, 0);
            const int dot0 = (d_hi0 << 4) + d_lo0;
            const int dot1 = (d_hi1 << 4) + d_lo1;
            int sc = 0, mn = 0;
            k4_scale_min(dm_sc, kc, sc, mn);
            const float d8_0 = H.sb_d8[kc][col0];
            const float d8_1 = H.sb_d8[kc][col1];
            sb_d0 += d8_0 * __int2float_rn(dot0 * sc);
            sb_d1 += d8_1 * __int2float_rn(dot1 * sc);
            sb_m0 += d8_0 * __int2float_rn(H.sb_s32[kc][col0] * mn);
            sb_m1 += d8_1 * __int2float_rn(H.sb_s32[kc][col1] * mn);
            a_cur = a_nxt;
        }
        acc0 += fmaf(dmf.x, sb_d0, -dmf.y * sb_m0);
        acc1 += fmaf(dmf.x, sb_d1, -dmf.y * sb_m1);
        __syncwarp();
    }

    __syncthreads();
    if (half_w == 1) {
        sm.red[r_in8][col0] = acc0;
        sm.red[r_in8][col1] = acc1;
    }
    __syncthreads();
    if (half_w == 0) {
        const int r = rt * 32 + r_loc;
        if (r < n_out) {
            if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + r] = acc0 + sm.red[r_in8][col0];
            if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + r] = acc1 + sm.red[r_in8][col1];
        }
    }
}

template<int NCOLS, bool PAIR>
__launch_bounds__(128, 6)
__global__ void dense_soa_q4k_i4tc_m8_sk2_r16_kernel(
    const Q4KSoATile32* __restrict__ tiles1,
    const Q4KSoATile32* __restrict__ tiles2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int nt1_r16) {
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int half_w  = warp_id >> 1;   // 0 or 1 (split-K)
    const int sub_w   = warp_id & 1;    // 0 or 1 (2 warps = 16 rows!)
    const int sub_tid = tid & 63;       // 0..63
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= nt1_r16);
    const Q4KSoATile32* tiles = is_second ? tiles2 : tiles1;
    float* y             = is_second ? y2 : y1;
    const int n_out      = is_second ? n_out2 : n_out1;
    const int r16_id     = is_second ? (int(blockIdx.x) - nt1_r16) : int(blockIdx.x);
    const int rt         = r16_id >> 1;
    const int r16_off    = (r16_id & 1) * 16;

    struct HalfSmemI4 {
        uint32_t sb_b_hi[8][32];
        uint32_t sb_b_lo[8][32];
        float    sb_d8[8][8];
        int      sb_s32[8][8];
    };
    __shared__ union {
        HalfSmemI4 h[2];
        float      red[16][8];
    } sm;

    const int r_in8  = lane >> 2;
    const int k4     = lane & 3;
    const int r_in16 = sub_w * 8 + r_in8;
    const int r_loc  = r16_off + r_in16;
    const int col0   = k4 * 2;
    const int col1   = col0 + 1;

    float acc0 = 0.f, acc1 = 0.f;
    const Q4KSoATile32* tile_base = tiles + size_t(rt) * size_t(n_sb);

    const int x_col = sub_tid >> 3;
    const int x_kc  = sub_tid & 7;
    HalfSmemI4& H = sm.h[half_w];

#pragma unroll 1
    for (int sb = half_w; sb < n_sb; sb += 2) {
        if (x_col < NCOLS) {
            const Q81Block* xb = x + size_t(x_col) * size_t(n_q8) + size_t(sb * 8 + x_kc);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(xb->qs);
            const uint32_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
            const uint32_t q4 = __ldg(qp + 4), q5 = __ldg(qp + 5), q6 = __ldg(qp + 6), q7 = __ldg(qp + 7);
            H.sb_b_lo[x_kc][x_col * 4 + 0] = i4tc_pack_lo_u4(q0, q1);
            H.sb_b_lo[x_kc][x_col * 4 + 1] = i4tc_pack_lo_u4(q2, q3);
            H.sb_b_lo[x_kc][x_col * 4 + 2] = i4tc_pack_lo_u4(q4, q5);
            H.sb_b_lo[x_kc][x_col * 4 + 3] = i4tc_pack_lo_u4(q6, q7);
            H.sb_b_hi[x_kc][x_col * 4 + 0] = i4tc_pack_hi_s4(q0, q1);
            H.sb_b_hi[x_kc][x_col * 4 + 1] = i4tc_pack_hi_s4(q2, q3);
            H.sb_b_hi[x_kc][x_col * 4 + 2] = i4tc_pack_hi_s4(q4, q5);
            H.sb_b_hi[x_kc][x_col * 4 + 3] = i4tc_pack_hi_s4(q6, q7);
            H.sb_d8[x_kc][x_col] = __low2float(__ldg(&xb->ds));
            int s32 = 0;
            s32 = STRATA_DP4A(0x01010101, int(q0), s32); s32 = STRATA_DP4A(0x01010101, int(q1), s32);
            s32 = STRATA_DP4A(0x01010101, int(q2), s32); s32 = STRATA_DP4A(0x01010101, int(q3), s32);
            s32 = STRATA_DP4A(0x01010101, int(q4), s32); s32 = STRATA_DP4A(0x01010101, int(q5), s32);
            s32 = STRATA_DP4A(0x01010101, int(q6), s32); s32 = STRATA_DP4A(0x01010101, int(q7), s32);
            H.sb_s32[x_kc][x_col] = s32;
        } else {
            H.sb_b_lo[x_kc][x_col * 4 + 0] = 0u; H.sb_b_lo[x_kc][x_col * 4 + 1] = 0u;
            H.sb_b_lo[x_kc][x_col * 4 + 2] = 0u; H.sb_b_lo[x_kc][x_col * 4 + 3] = 0u;
            H.sb_b_hi[x_kc][x_col * 4 + 0] = 0u; H.sb_b_hi[x_kc][x_col * 4 + 1] = 0u;
            H.sb_b_hi[x_kc][x_col * 4 + 2] = 0u; H.sb_b_hi[x_kc][x_col * 4 + 3] = 0u;
            H.sb_d8[x_kc][x_col] = 0.0f;
            H.sb_s32[x_kc][x_col] = 0;
        }
        const Q4KSoATile32* T = tile_base + sb;
        const uint4 dm_sc = __ldg(&T->dm_sc[r_loc]);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));
        const uint32_t* const qs_warp = reinterpret_cast<const uint32_t*>(&T->qs[0][r16_off + sub_w * 8]);
        uint32_t a_cur = __ldg(qs_warp + lane);
        if (half_w == 0) asm volatile("bar.sync 1, 64;" ::: "memory");
        else             asm volatile("bar.sync 2, 64;" ::: "memory");

        float sb_d0 = 0.f, sb_d1 = 0.f, sb_m0 = 0.f, sb_m1 = 0.f;

#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const uint32_t a_nxt = (kc + 1 < 8) ? __ldg(qs_warp + (kc + 1) * 128 + lane) : 0u;
            int d_hi0, d_hi1, d_lo0, d_lo1;
            imma_m8n8k32_u4s4(d_hi0, d_hi1, a_cur, H.sb_b_hi[kc][lane], 0, 0);
            imma_m8n8k32_u4u4(d_lo0, d_lo1, a_cur, H.sb_b_lo[kc][lane], 0, 0);
            const int dot0 = (d_hi0 << 4) + d_lo0;
            const int dot1 = (d_hi1 << 4) + d_lo1;
            int sc = 0, mn = 0;
            k4_scale_min(dm_sc, kc, sc, mn);
            const float d8_0 = H.sb_d8[kc][col0];
            const float d8_1 = H.sb_d8[kc][col1];
            sb_d0 += d8_0 * __int2float_rn(dot0 * sc);
            sb_d1 += d8_1 * __int2float_rn(dot1 * sc);
            sb_m0 += d8_0 * __int2float_rn(H.sb_s32[kc][col0] * mn);
            sb_m1 += d8_1 * __int2float_rn(H.sb_s32[kc][col1] * mn);
            a_cur = a_nxt;
        }

        acc0 += fmaf(dmf.x, sb_d0, -dmf.y * sb_m0);
        acc1 += fmaf(dmf.x, sb_d1, -dmf.y * sb_m1);
        if (sb + 2 < n_sb) {
            if (half_w == 0) asm volatile("bar.sync 1, 64;" ::: "memory");
            else             asm volatile("bar.sync 2, 64;" ::: "memory");
        }
    }

    __syncthreads();
    if (half_w == 1) {
        sm.red[r_in16][col0] = acc0;
        sm.red[r_in16][col1] = acc1;
    }
    __syncthreads();
    if (half_w == 0) {
        const int r = rt * 32 + r_loc;
        if (r < n_out) {
            if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + r] = acc0 + sm.red[r_in16][col0];
            if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + r] = acc1 + sm.red[r_in16][col1];
        }
    }
}

template<int NCOLS, bool PAIR>
__launch_bounds__(256, 3)
__global__ void dense_soa_q4k_i4tc_m8_sk2_kernel(
    const Q4KSoATile32* __restrict__ tiles1,
    const Q4KSoATile32* __restrict__ tiles2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int nt1) {
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int half_w  = warp_id >> 2;
    const int sub_w   = warp_id & 3;
    const int sub_tid = tid & 127;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= nt1);
    const Q4KSoATile32* tiles = is_second ? tiles2 : tiles1;
    float* y             = is_second ? y2 : y1;
    const int n_out      = is_second ? n_out2 : n_out1;
    const int rt         = is_second ? (int(blockIdx.x) - nt1) : int(blockIdx.x);

    struct HalfSmemI4 {
        uint32_t sb_b_hi[8][32];
        uint32_t sb_b_lo[8][32];
        float    sb_d8[8][8];
        int      sb_s32[8][8];
    };
    __shared__ union {
        HalfSmemI4 h[2];
        float      red[32][8];
    } sm;

    const int r_in8 = lane >> 2;
    const int k4    = lane & 3;
    const int r_loc = sub_w * 8 + r_in8;
    const int col0  = k4 * 2;
    const int col1  = col0 + 1;

    float acc0 = 0.f, acc1 = 0.f;
    const Q4KSoATile32* tile_base = tiles + size_t(rt) * size_t(n_sb);

    const int x_blk  = sub_tid >> 1;
    const int x_col  = x_blk >> 3;
    const int x_kc   = x_blk & 7;
    const int x_half = sub_tid & 1;
    HalfSmemI4& H = sm.h[half_w];

#pragma unroll 1
    for (int sb = half_w; sb < n_sb; sb += 2) {
        uint32_t lo0 = 0u, lo1 = 0u, hi0 = 0u, hi1 = 0u;
        int ps = 0;
        float d8v = 0.0f;
        if (x_col < NCOLS) {
            const Q81Block* xb = x + size_t(x_col) * size_t(n_q8) + size_t(sb * 8 + x_kc);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(xb->qs) + x_half * 4;
            const uint32_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
            lo0 = i4tc_pack_lo_u4(q0, q1); lo1 = i4tc_pack_lo_u4(q2, q3);
            hi0 = i4tc_pack_hi_s4(q0, q1); hi1 = i4tc_pack_hi_s4(q2, q3);
            ps = STRATA_DP4A(0x01010101, int(q0), ps); ps = STRATA_DP4A(0x01010101, int(q1), ps);
            ps = STRATA_DP4A(0x01010101, int(q2), ps); ps = STRATA_DP4A(0x01010101, int(q3), ps);
            if (x_half == 0) d8v = __low2float(__ldg(&xb->ds));
        }
        H.sb_b_lo[x_kc][x_col * 4 + x_half * 2 + 0] = lo0;
        H.sb_b_lo[x_kc][x_col * 4 + x_half * 2 + 1] = lo1;
        H.sb_b_hi[x_kc][x_col * 4 + x_half * 2 + 0] = hi0;
        H.sb_b_hi[x_kc][x_col * 4 + x_half * 2 + 1] = hi1;
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        if (x_half == 0) {
            H.sb_s32[x_kc][x_col] = ps;
            H.sb_d8[x_kc][x_col]  = d8v;
        }
        const Q4KSoATile32* T = tile_base + sb;
        const uint4 dm_sc = __ldg(&T->dm_sc[r_loc]);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_sc.x));
        const uint32_t* const qs_warp = reinterpret_cast<const uint32_t*>(&T->qs[0][sub_w * 8]);
        uint32_t a_cur = __ldg(qs_warp + lane);
        if (half_w == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
        else             asm volatile("bar.sync 2, 128;" ::: "memory");

        float sb_d0 = 0.f, sb_d1 = 0.f, sb_m0 = 0.f, sb_m1 = 0.f;

#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const uint32_t a_nxt = (kc + 1 < 8) ? __ldg(qs_warp + (kc + 1) * 128 + lane) : 0u;
            int d_hi0, d_hi1, d_lo0, d_lo1;
            imma_m8n8k32_u4s4(d_hi0, d_hi1, a_cur, H.sb_b_hi[kc][lane], 0, 0);
            imma_m8n8k32_u4u4(d_lo0, d_lo1, a_cur, H.sb_b_lo[kc][lane], 0, 0);
            const int dot0 = (d_hi0 << 4) + d_lo0;
            const int dot1 = (d_hi1 << 4) + d_lo1;
            int sc = 0, mn = 0;
            k4_scale_min(dm_sc, kc, sc, mn);
            const float d8_0 = H.sb_d8[kc][col0];
            const float d8_1 = H.sb_d8[kc][col1];
            sb_d0 += d8_0 * __int2float_rn(dot0 * sc);
            sb_d1 += d8_1 * __int2float_rn(dot1 * sc);
            sb_m0 += d8_0 * __int2float_rn(H.sb_s32[kc][col0] * mn);
            sb_m1 += d8_1 * __int2float_rn(H.sb_s32[kc][col1] * mn);
            a_cur = a_nxt;
        }

        acc0 += fmaf(dmf.x, sb_d0, -dmf.y * sb_m0);
        acc1 += fmaf(dmf.x, sb_d1, -dmf.y * sb_m1);
        if (sb + 2 < n_sb) {
            if (half_w == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
            else             asm volatile("bar.sync 2, 128;" ::: "memory");
        }
    }

    __syncthreads();
    if (half_w == 1) {
        sm.red[r_loc][col0] = acc0;
        sm.red[r_loc][col1] = acc1;
    }
    __syncthreads();
    if (half_w == 0) {
        const int r = rt * 32 + r_loc;
        if (r < n_out) {
            if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + r] = acc0 + sm.red[r_loc][col0];
            if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + r] = acc1 + sm.red[r_loc][col1];
        }
    }
}

template<int TY, int NCOLS>
void launch_dense_soa_pair_k10_m(const void* w1_soa, const void* w2_soa, const Q81Block* x,
                                 float* y1, float* y2, int n_in, int n_out1, int n_out2, cudaStream_t st) {
    using TileT = typename SoaTileOf<TY>::Type;
    const int nt1 = n_out1 >> 5;
    const int nt2 = n_out2 >> 5;
    /* SHALE_Q38_WAVE30A_INT4TC_DENSE: Native Turing INT4 TC (m8n8k32) SK2 for paired Q4_K K=2560 at M=2..8 */
    if constexpr (TY == 12 && NCOLS >= 2 && NCOLS <= 8) {
        const int i4_min_m = dense_q4k_i4tc_min_m();
        if (i4_min_m > 0 && NCOLS >= i4_min_m && (nt1 + nt2) >= 24) {
            static const int r8_max_nt = [] {
                const char* v = std::getenv("STRATA_Q4K_R8");
                if (v && v[0] != '\0') return std::atoi(v);
                return 96;   // Wave 45 default: r8 for nt<=96 (gX 32->64, 80->160, 160->320)
            }();
            if (r8_max_nt > 0 && (nt1 + nt2) <= r8_max_nt) {
                static bool init_q4_i4r8p = false;
                if (!init_q4_i4r8p) {
                    (void) cudaFuncSetAttribute(dense_soa_q4k_i4tc_m8_sk2_r8_kernel<NCOLS, true>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                    init_q4_i4r8p = true;
                }
                dense_soa_q4k_i4tc_m8_sk2_r8_kernel<NCOLS, true><<<unsigned((nt1 + nt2) * 4), 64, 0, st>>>(
                    static_cast<const Q4KSoATile32*>(w1_soa), static_cast<const Q4KSoATile32*>(w2_soa),
                    x, y1, y2, n_in, n_out1, n_out2, nt1 * 4);
                return;
            }
            static const bool r16_on = [] {
                const char* v = std::getenv("STRATA_Q4K_R16");
                return !(v && v[0] != '\0' && std::atoi(v) == 0);
            }();
            if (r16_on && (nt1 + nt2) <= 96) {
                static bool init_q4_i4r16p = false;
                if (!init_q4_i4r16p) {
                    (void) cudaFuncSetAttribute(dense_soa_q4k_i4tc_m8_sk2_r16_kernel<NCOLS, true>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                    init_q4_i4r16p = true;
                }
                dense_soa_q4k_i4tc_m8_sk2_r16_kernel<NCOLS, true><<<unsigned((nt1 + nt2) * 2), 128, 0, st>>>(
                    static_cast<const Q4KSoATile32*>(w1_soa), static_cast<const Q4KSoATile32*>(w2_soa),
                    x, y1, y2, n_in, n_out1, n_out2, nt1 * 2);
                return;
            }
            static bool init_q4_i4sk2p = false;
            if (!init_q4_i4sk2p) {
                (void) cudaFuncSetAttribute(dense_soa_q4k_i4tc_m8_sk2_kernel<NCOLS, true>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                init_q4_i4sk2p = true;
            }
            dense_soa_q4k_i4tc_m8_sk2_kernel<NCOLS, true><<<unsigned(nt1 + nt2), 256, 0, st>>>(
                static_cast<const Q4KSoATile32*>(w1_soa), static_cast<const Q4KSoATile32*>(w2_soa),
                x, y1, y2, n_in, n_out1, n_out2, nt1);
            return;
        }
    }
    /* SHALE_Q38_WAVE26_Q4K5K_IMMA: Turing IMMA.8816 SK2 for paired Q4_K/Q5_K K=2560 (wk+wv, sh_gate+sh_up) at M=2..8 */
    if constexpr ((TY == 12 || TY == 13) && NCOLS >= 2 && NCOLS <= 8) {
        const int imma_min_m = dense_q4k5k_imma_min_m();
        if (imma_min_m > 0 && NCOLS >= imma_min_m && (nt1 + nt2) >= 24) {
            static bool init_q45_sk2p = false;
            if (!init_q45_sk2p) {
                (void) cudaFuncSetAttribute(dense_soa_q4k5k_imma8816_m8_sk2_kernel<TY, NCOLS, true>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                init_q45_sk2p = true;
            }
            dense_soa_q4k5k_imma8816_m8_sk2_kernel<TY, NCOLS, true><<<unsigned(nt1 + nt2), 256, 0, st>>>(
                static_cast<const TileT*>(w1_soa), static_cast<const TileT*>(w2_soa),
                x, y1, y2, n_in, n_out1, n_out2, nt1);
            return;
        }
    }
    static bool init_sk10p = false;
    if (!init_sk10p) {
        (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk10w_k10_kernel<TY, NCOLS, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        init_sk10p = true;
    }
    dense_soa_dp4a_splitk10w_k10_kernel<TY, NCOLS, true><<<unsigned(nt1 + nt2), 320, 0, st>>>(
        static_cast<const TileT*>(w1_soa), static_cast<const TileT*>(w2_soa),
        x, y1, y2, n_in, n_out1, n_out2, nt1);
}

template<int TY>
void launch_dense_soa_pair_k10(const void* w1_soa, const void* w2_soa, const Q81Block* x,
                               float* y1, float* y2, int n_in, int n_out1, int n_out2, int ncols, cudaStream_t st) {
    switch (ncols) {
        case 1: launch_dense_soa_pair_k10_m<TY, 1>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 2: launch_dense_soa_pair_k10_m<TY, 2>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 3: launch_dense_soa_pair_k10_m<TY, 3>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 4: launch_dense_soa_pair_k10_m<TY, 4>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 5: launch_dense_soa_pair_k10_m<TY, 5>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 6: launch_dense_soa_pair_k10_m<TY, 6>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 7: launch_dense_soa_pair_k10_m<TY, 7>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 8: launch_dense_soa_pair_k10_m<TY, 8>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, st); break;
        default: break;
    }
}


// ============================================================================
// SHALE_Q38_WAVE22_GRAPH_REVIVAL: Native K=6144 (n_sb == 24, B.wo) 12-Warp Split-K CTA
//   384T (12 warps x 2 passes = 24 SBs, vs 3 passes in splitk8w), 33 KiB union SMEM @ M=8 (1 CTA/SM, 2 CTAs/SM @ M<=4),
//   0-Spill, 100% deterministic warp0 reduction!
// ============================================================================
static bool dense_w22_k24_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DENSE_W22_K24");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    return on;
}

template<int TY, int NCOLS>
__launch_bounds__(384, (NCOLS <= 4) ? 2 : 1)
__global__ void dense_soa_dp4a_splitk12w_k24_kernel(
    const typename SoaTileOf<TY>::Type* __restrict__ tiles,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS  = 12;
    constexpr int MAX_QB = WARPS * 8;  // 96 Q8_1 blocks (12 superblocks) per cooperative stage
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int rt      = int(blockIdx.x);
    const int row     = rt * 32 + lane;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    __shared__ union {
        struct {
            int4  sx_qs[MAX_QB][NCOLS][2];
            float sx_d8[MAX_QB][NCOLS];
            int   sx_s16[MAX_QB * 2][NCOLS];
        } c;
        float partial[WARPS - 1][NCOLS][32];
    } sm;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto* tile_base = tiles + size_t(rt) * size_t(n_sb);
    for (int sb0 = 0; sb0 < n_sb; sb0 += WARPS) {
        const int n_sb_chunk = (n_sb - sb0 < WARPS) ? (n_sb - sb0) : WARPS;
        load_q81_smem<TY, NCOLS, MAX_QB>(x, n_q8, sb0 * 8, n_sb_chunk * 8, int(threadIdx.x), 384,
                                         sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16);
        __syncthreads();
        const int sb = sb0 + warp_id;
        if (sb < n_sb && row < n_out) {
            eval_superblock_dp4a<TY, NCOLS, MAX_QB, true>(
                tile_base + sb, lane, warp_id * 8, sm.c.sx_qs, sm.c.sx_d8, sm.c.sx_s16, acc);
        }
        __syncthreads();
    }

    if (warp_id > 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sm.partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += sm.partial[w][m][lane];
            y[size_t(m) * size_t(n_out) + row] = v;
        }
    }
}

template<int TY, int NCOLS>
void launch_dense_soa_typed_m(const void* w_soa, const Q81Block* x, float* y,
                              int n_in, int n_out, cudaStream_t st) {
    using TileT = typename SoaTileOf<TY>::Type;
    const auto* tiles = static_cast<const TileT*>(w_soa);
    const int n_sb = n_in >> 8;
    const int n_tiles = n_out >> 5;
    const bool v05 = dense_v05_enabled();

    // SHALE_Q38_WAVE23_HOTMOE_IMMA_LMHEAD: Zero-VRAM Turing IMMA.8816 for Q6_K K=2560 (output.weight LM Head) at M=2..8 (46 regs, 6.4 KiB SMEM, 4 CTAs/SM)
    if constexpr (TY == 14 && NCOLS >= 2 && NCOLS <= 8) {
        static const bool q6k_k10_imma = [] {
            const char* v = std::getenv("STRATA_Q6K_K10_IMMA");
            return !(v && v[0] != '\0' && std::atoi(v) == 0);
        }();
        if (q6k_k10_imma && n_sb == 10 && n_tiles >= 128) {
            static bool init_q6k10 = false;
            if (!init_q6k10) {
                (void) cudaFuncSetAttribute(dense_soa_q6k_imma8816_m8_4w_kernel<NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                init_q6k10 = true;
            }
            dense_soa_q6k_imma8816_m8_4w_kernel<NCOLS><<<unsigned(n_tiles), 128, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
    }

    // SHALE_Q38_WAVE30A_INT4TC_DENSE: Native Turing INT4 TC (m8n8k32) for Q4_K(12) at M=2..8 (0 weight unpack, 6 CTAs/SM, 0-ULP)
    if constexpr (TY == 12 && NCOLS >= 2 && NCOLS <= 8) {
        const int i4_min_m = dense_q4k_i4tc_min_m();
        if (i4_min_m > 0 && NCOLS >= i4_min_m) {
            if (n_tiles >= 128) {
                static bool init_q4_i4_4w = false;
                if (!init_q4_i4_4w) {
                    (void) cudaFuncSetAttribute(dense_soa_q4k_i4tc_m8_4w_kernel<NCOLS>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                    init_q4_i4_4w = true;
                }
                dense_soa_q4k_i4tc_m8_4w_kernel<NCOLS><<<unsigned(n_tiles), 128, 0, st>>>(
                    tiles, x, y, n_in, n_out);
                return;
            }
            if ((n_sb & 1) == 0 && n_sb >= 8 && n_tiles >= 16) {
                static const int r8_max_nt = [] {
                    const char* v = std::getenv("STRATA_Q4K_R8");
                    if (v && v[0] != '\0') return std::atoi(v);
                    return 96;
                }();
                if (r8_max_nt > 0 && n_tiles <= r8_max_nt) {
                    static bool init_q4_i4_r8 = false;
                    if (!init_q4_i4_r8) {
                        (void) cudaFuncSetAttribute(dense_soa_q4k_i4tc_m8_sk2_r8_kernel<NCOLS, false>,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                        init_q4_i4_r8 = true;
                    }
                    dense_soa_q4k_i4tc_m8_sk2_r8_kernel<NCOLS, false><<<unsigned(n_tiles * 4), 64, 0, st>>>(
                        tiles, nullptr, x, y, nullptr, n_in, n_out, 0, n_tiles * 4);
                    return;
                }
                static const bool r16_on = [] {
                    const char* v = std::getenv("STRATA_Q4K_R16");
                    return !(v && v[0] != '\0' && std::atoi(v) == 0);
                }();
                if (r16_on && n_tiles <= 96) {
                    static bool init_q4_i4_r16 = false;
                    if (!init_q4_i4_r16) {
                        (void) cudaFuncSetAttribute(dense_soa_q4k_i4tc_m8_sk2_r16_kernel<NCOLS, false>,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                        init_q4_i4_r16 = true;
                    }
                    dense_soa_q4k_i4tc_m8_sk2_r16_kernel<NCOLS, false><<<unsigned(n_tiles * 2), 128, 0, st>>>(
                        tiles, nullptr, x, y, nullptr, n_in, n_out, 0, n_tiles * 2);
                    return;
                }
                static bool init_q4_i4_sk2 = false;
                if (!init_q4_i4_sk2) {
                    (void) cudaFuncSetAttribute(dense_soa_q4k_i4tc_m8_sk2_kernel<NCOLS, false>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                    init_q4_i4_sk2 = true;
                }
                dense_soa_q4k_i4tc_m8_sk2_kernel<NCOLS, false><<<unsigned(n_tiles), 256, 0, st>>>(
                    tiles, nullptr, x, y, nullptr, n_in, n_out, 0, n_tiles);
                return;
            }
        }
    }

    // SHALE_Q38_WAVE26_Q4K5K_IMMA: Turing IMMA.8816 for Q4_K(12) & Q5_K(13) dense projections (wqkv_gate, wq, B.wo) at M=2..8
    if constexpr ((TY == 12 || TY == 13) && NCOLS >= 2 && NCOLS <= 8) {
        const int imma_min_m = dense_q4k5k_imma_min_m();
        if (imma_min_m > 0 && NCOLS >= imma_min_m) {
            if (n_tiles >= 128) {
                static bool init_q45_4w = false;
                if (!init_q45_4w) {
                    (void) cudaFuncSetAttribute(dense_soa_q4k5k_imma8816_m8_4w_kernel<TY, NCOLS>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                    init_q45_4w = true;
                }
                dense_soa_q4k5k_imma8816_m8_4w_kernel<TY, NCOLS><<<unsigned(n_tiles), 128, 0, st>>>(
                    tiles, x, y, n_in, n_out);
                return;
            }
            if ((n_sb & 1) == 0 && n_sb >= 8 && n_tiles >= 16) {
                static bool init_q45_sk2 = false;
                if (!init_q45_sk2) {
                    (void) cudaFuncSetAttribute(dense_soa_q4k5k_imma8816_m8_sk2_kernel<TY, NCOLS, false>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                    init_q45_sk2 = true;
                }
                dense_soa_q4k5k_imma8816_m8_sk2_kernel<TY, NCOLS, false><<<unsigned(n_tiles), 256, 0, st>>>(
                    tiles, nullptr, x, y, nullptr, n_in, n_out, 0, n_tiles);
                return;
            }
        }
    }

    // SHALE_Q38_WAVE20_DECODE_SOA_GR: Native K=2560 (n_sb == 10) zero-idle Split-K10W (n_tiles < 128) & Split-K2W (n_tiles >= 128)
    if (n_sb == 10 && dense_w20_k10_enabled()) {
        if (n_tiles < 128) {
            static bool init_sk10 = false;
            if (!init_sk10) {
                (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk10w_k10_kernel<TY, NCOLS, false>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                init_sk10 = true;
            }
            dense_soa_dp4a_splitk10w_k10_kernel<TY, NCOLS, false><<<unsigned(n_tiles), 320, 0, st>>>(
                tiles, nullptr, x, y, nullptr, n_in, n_out, 0, n_tiles);
            return;
        }
        if ((n_tiles & 1) == 0) {
            static bool init_sk2_k10 = false;
            if (!init_sk2_k10) {
                (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk2w_k10_kernel<TY, NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                init_sk2_k10 = true;
            }
            dense_soa_dp4a_splitk2w_k10_kernel<TY, NCOLS><<<unsigned(n_tiles >> 1), 128, 0, st>>>(
                tiles, x, y, n_in, n_out);
            return;
        }
    }

    // SHALE_Q38_WAVE22_GRAPH_REVIVAL: Native K=6144 (n_sb == 24, B.wo) 12-warp Split-K (2 passes vs 3 in splitk8w)
    if (n_tiles < 128 && n_sb == 24 && dense_w22_k24_enabled()) {
        static bool init_sk12 = false;
        if (!init_sk12) {
            (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk12w_k24_kernel<TY, NCOLS>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            init_sk12 = true;
        }
        dense_soa_dp4a_splitk12w_k24_kernel<TY, NCOLS><<<unsigned(n_tiles), 384, 0, st>>>(tiles, x, y, n_in, n_out);
        return;
    }

    // Small-n_out / large-K (e.g. ssm_out/attn_output 2048x4096): deterministic 16-warp Full-X or 8-warp Split-K CTA
    if (n_tiles < 128 && n_sb >= 8) {
        static const bool sk16_on = [] {
            const char* v = std::getenv("STRATA_DENSE_SK16");
            if (v && v[0] != '\0') return std::atoi(v) != 0;
            return true;
        }();
        if (v05 && sk16_on && n_tiles >= 32 && n_sb > 8 && n_sb <= 16) {
            static bool init_sk16 = false;
            if (!init_sk16) {
                (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk16w_fullx_kernel<TY, NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                init_sk16 = true;
            }
            dense_soa_dp4a_splitk16w_fullx_kernel<TY, NCOLS><<<unsigned(n_tiles), 512, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
        static bool init_sk = false;
        if (!init_sk) {
            (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk8w_kernel<TY, NCOLS>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            init_sk = true;
        }
        dense_soa_dp4a_splitk8w_kernel<TY, NCOLS><<<unsigned(n_tiles), 256, 0, st>>>(tiles, x, y, n_in, n_out);
        return;
    }

    // Wave 1 D3-A: n_sb == 2 (e.g. L.sh_down 512->2048, n_tiles=64): 2-warp Split-K fills 64/68 SMs (4x vs smem64 grid=16)!
    if (v05 && n_sb == 2 && n_tiles >= 32 && n_tiles <= 128) {
        static bool init_sb2 = false;
        if (!init_sb2) {
            (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk2w_sb2_kernel<TY, NCOLS>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            init_sb2 = true;
        }
        dense_soa_dp4a_splitk2w_sb2_kernel<TY, NCOLS><<<unsigned(n_tiles), 64, 0, st>>>(tiles, x, y, n_in, n_out);
        return;
    }

    // SHALE_V07_GSQ_IQ4XS_FAST: 4-warp low-reg (~46r) Q6_K M=2..8 IMMA for medium dense layers (n_tiles<=256; STRATA_Q6K_M8_4W=1 default, =0 A/B)
    if constexpr (TY == 14 && NCOLS >= 2 && NCOLS <= 8) {
        static const bool q6k_m8_4w = [] {
            const char* v = std::getenv("STRATA_Q6K_M8_4W");
            return !(v && v[0] != '\0' && std::atoi(v) == 0);
        }();
        if (q6k_m8_4w && n_sb <= 8 && n_tiles >= 64 && n_tiles <= 256) {
            static bool init_q6m8_4w = false;
            if (!init_q6m8_4w) {
                (void) cudaFuncSetAttribute(dense_soa_q6k_imma8816_m8_4w_kernel<NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                init_q6m8_4w = true;
            }
            dense_soa_q6k_imma8816_m8_4w_kernel<NCOLS><<<unsigned(n_tiles), 128, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
    }

    // Large-n_out Q6_K M=3..8 (e.g. LM Head, or STRATA_Q6K_PERSIST_NT=128 for 8192/12288 A/B): Persistent IMMA.8816!
    if constexpr (TY == 14 && NCOLS >= 3) {
        static const bool imma_allm = [] {
            const char* v = std::getenv("STRATA_Q6K_IMMA_ALLM");
            if (v && v[0] != '\0') return std::atoi(v) != 0;
            return true;
        }();
        static const int persist_nt = [] {
            const char* v = std::getenv("STRATA_Q6K_PERSIST_NT");
            if (v && v[0] != '\0') {
                const int x = std::atoi(v);
                return x > 0 ? x : 128;
            }
            return 128;
        }();
        if (n_sb <= 8 && n_tiles >= persist_nt && (NCOLS == 4 || imma_allm)) {
            static int persist_ctas = 0;
            if (persist_ctas == 0) {
                int sms = 68;
                int dev = 0;
                if (cudaGetDevice(&dev) == cudaSuccess)
                    (void) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
                (void) cudaFuncSetAttribute(dense_soa_q6k_imma8816_persist_kernel<NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                persist_ctas = sms * 2;
            }
            const unsigned grid = unsigned(std::min(persist_ctas, (n_tiles + 3) / 4));
            dense_soa_q6k_imma8816_persist_kernel<NCOLS><<<grid, 128, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
    }

    // Shale v0.5 D1 + Wave 1 D3-B: 2-Warp Split-K CTA (grid = n_tiles/2) fills 68-SM waves cleanly at M=3..8
    // for all types (Q4_K/Q5_K/Q6_K/IQ4_XS), including M=8 on 8192/12288x2048 (eliminates smem64 wave-tail!).
    if constexpr (NCOLS >= 3 && NCOLS <= 8) {
        if (v05 && n_sb >= 4 && n_sb <= 8 && (n_tiles & 1) == 0 &&
            ((n_tiles > 256 && n_tiles <= 384) || (NCOLS == 8 && n_tiles >= 128 && n_tiles <= 256))) {
            static bool init_sk2 = false;
            if (!init_sk2) {
                (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk2w_kernel<TY, NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                init_sk2 = true;
            }
            dense_soa_dp4a_splitk2w_kernel<TY, NCOLS><<<unsigned(n_tiles >> 1), 128, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
    }

    // Medium-n_out / full-K (e.g. 8192x2048 at M=1..7, 12288x2048 at M=1..2): 4-warp Split-K eliminates
    // 68-SM under-occupancy / wave tail.
    if (n_sb >= 4 && n_sb <= 8 &&
        ((n_tiles >= 128 && n_tiles <= 256 && NCOLS <= 7) || (n_tiles > 256 && n_tiles <= 384 && NCOLS <= 2))) {
        static const bool splitk4_on = [] {
            const char* v = std::getenv("STRATA_DENSE_SPLITK4");
            if (v && v[0] != '\0') return std::atoi(v) != 0;
            return true;
        }();
        if (splitk4_on) {
            static bool init_sk4 = false;
            if (!init_sk4) {
                (void) cudaFuncSetAttribute(dense_soa_dp4a_splitk4w_kernel<TY, NCOLS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                init_sk4 = true;
            }
            dense_soa_dp4a_splitk4w_kernel<TY, NCOLS><<<unsigned(n_tiles), 128, 0, st>>>(tiles, x, y, n_in, n_out);
            return;
        }
    }

    // Full-K SMEM64 SoA-DP4A (n_sb <= 8, zero inner syncs!)
    if (n_sb <= 8) {
        static bool init_s64 = false;
        if (!init_s64) {
            (void) cudaFuncSetAttribute(dense_soa_dp4a_smem64_kernel<TY, NCOLS>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            init_s64 = true;
        }
        const unsigned grid = unsigned((n_tiles + 3) / 4);
        dense_soa_dp4a_smem64_kernel<TY, NCOLS><<<grid, 128, 0, st>>>(tiles, x, y, n_in, n_out);
        return;
    }

    // Generic arbitrary K > 2048: staged 1-sb SoA-DP4A
    const unsigned grid = unsigned((n_tiles + 3) / 4);
    dense_soa_dp4a_staged_kernel<TY, NCOLS><<<grid, 128, 0, st>>>(tiles, x, y, n_in, n_out);
}

template<int TY>
void launch_dense_soa_typed(const void* w_soa, const Q81Block* x, float* y,
                            int n_in, int n_out, int ncols, cudaStream_t st) {
    switch (ncols) {
        case 1: launch_dense_soa_typed_m<TY, 1>(w_soa, x, y, n_in, n_out, st); break;
        case 2: launch_dense_soa_typed_m<TY, 2>(w_soa, x, y, n_in, n_out, st); break;
        case 3: launch_dense_soa_typed_m<TY, 3>(w_soa, x, y, n_in, n_out, st); break;
        case 4: launch_dense_soa_typed_m<TY, 4>(w_soa, x, y, n_in, n_out, st); break;
        case 5: launch_dense_soa_typed_m<TY, 5>(w_soa, x, y, n_in, n_out, st); break;
        case 6: launch_dense_soa_typed_m<TY, 6>(w_soa, x, y, n_in, n_out, st); break;
        case 7: launch_dense_soa_typed_m<TY, 7>(w_soa, x, y, n_in, n_out, st); break;
        case 8: launch_dense_soa_typed_m<TY, 8>(w_soa, x, y, n_in, n_out, st); break;
        default: break;
    }
}

}  // namespace

bool dense_soa_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DENSE_SOA");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            return maj > 7 || (maj == 7 && mnr >= 5);
        }
        return false;
    }();
    return on;
}

bool dense_soa32_repack_inplace(int ty, void* d_weights, int n_in, int n_out,
                                void* d_scratch, size_t scratch_bytes, void* stream) {
    if (!dense_soa32_dims_supported(ty, n_in, n_out) || !d_weights || !d_scratch) return false;
    const size_t blk_b = dense_soa32_block_bytes(ty);
    const int n_sb = n_in >> 8;
    const size_t tile_bytes = 32u * size_t(n_sb) * blk_b;
    if (scratch_bytes < tile_bytes) return false;

    const int n_tiles = n_out >> 5;
    const int chunk_tiles = int(std::min<size_t>(size_t(n_tiles), scratch_bytes / tile_bytes));
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(d_weights);

    for (int t0 = 0; t0 < n_tiles; t0 += chunk_tiles) {
        const int nt = std::min(chunk_tiles, n_tiles - t0);
        const size_t off = size_t(t0) * tile_bytes;
        const size_t len = size_t(nt) * tile_bytes;
        const dim3 grid{static_cast<unsigned>(nt), static_cast<unsigned>(n_sb), 1u};
        switch (ty) {
            case 14:
                repack_q6k_to_soa32_kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const Q6KBlock*>(base + off),
                    reinterpret_cast<Q6KSoATile32*>(d_scratch), n_sb);
                break;
            case 13:
                repack_q5k_to_soa32_kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const Q5KBlock*>(base + off),
                    reinterpret_cast<Q5KSoATile32*>(d_scratch), n_sb);
                break;
            case 12:
                repack_q4k_to_soa32_kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const Q4KBlock*>(base + off),
                    reinterpret_cast<Q4KSoATile32*>(d_scratch), n_sb);
                break;
            case 23:
                repack_iq4xs_to_soa32_kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const IQ4XSBlock*>(base + off),
                    reinterpret_cast<IQ4XSSoATile32*>(d_scratch), n_sb);
                break;
            default:
                return false;
        }
        if (cudaMemcpyAsync(base + off, d_scratch, len, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dense_soa32_mmvq(int ty, const void* w_soa, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (!dense_soa32_dims_supported(ty, n_in, n_out) || ncols < 1 || ncols > 8 || !w_soa || !x_q8_1 || !y)
        return false;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (ty) {
        case 14: launch_dense_soa_typed<14>(w_soa, x, y, n_in, n_out, ncols, st); return true;
        case 13: launch_dense_soa_typed<13>(w_soa, x, y, n_in, n_out, ncols, st); return true;
        case 12: launch_dense_soa_typed<12>(w_soa, x, y, n_in, n_out, ncols, st); return true;
        case 23: launch_dense_soa_typed<23>(w_soa, x, y, n_in, n_out, ncols, st); return true;
        default: return false;
    }
}

bool dense_soa32_q6k_mmvq_indexed(const void* w_soa, const int32_t* tile_ids, const void* x_q8_1, float* y, /* SHALE_Q38_WAVE28_SHARED_TILE_HEAD */
                                  int n_in, int n_tiles, int ncols, void* stream) {
    if (!w_soa || !tile_ids || !x_q8_1 || !y || n_in <= 0 || (n_in % 256) != 0 || n_tiles <= 0 || ncols < 1 || ncols > 8)
        return false;
    const auto* tiles = static_cast<const Q6KSoATile32*>(w_soa);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: launch_q6k_idx_m<1>(tiles, tile_ids, x, y, n_in, n_tiles, st); return true;
        case 2: launch_q6k_idx_m<2>(tiles, tile_ids, x, y, n_in, n_tiles, st); return true;
        case 3: launch_q6k_idx_m<3>(tiles, tile_ids, x, y, n_in, n_tiles, st); return true;
        case 4: launch_q6k_idx_m<4>(tiles, tile_ids, x, y, n_in, n_tiles, st); return true;
        case 5: launch_q6k_idx_m<5>(tiles, tile_ids, x, y, n_in, n_tiles, st); return true;
        case 6: launch_q6k_idx_m<6>(tiles, tile_ids, x, y, n_in, n_tiles, st); return true;
        case 7: launch_q6k_idx_m<7>(tiles, tile_ids, x, y, n_in, n_tiles, st); return true;
        case 8: launch_q6k_idx_m<8>(tiles, tile_ids, x, y, n_in, n_tiles, st); return true;
        default: return false;
    }
}

bool dense_soa32_mmvq_pair(int ty, const void* w1_soa, const void* w2_soa, const void* x_q8_1,
                           float* y1, float* y2, int n_in, int n_out1, int n_out2,
                           int ncols, void* stream) {
    if (!dense_w20_k10_enabled() || n_in != 2560 || ncols < 1 || ncols > 8 ||
        !w1_soa || !w2_soa || !x_q8_1 || !y1 || !y2 ||
        !dense_soa32_dims_supported(ty, n_in, n_out1) || !dense_soa32_dims_supported(ty, n_in, n_out2) ||
        (n_out1 + n_out2) > 4096)
        return false;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (ty) {
        case 14: launch_dense_soa_pair_k10<14>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, ncols, st); return true;
        case 13: launch_dense_soa_pair_k10<13>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, ncols, st); return true;
        case 12: launch_dense_soa_pair_k10<12>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, ncols, st); return true;
        case 23: launch_dense_soa_pair_k10<23>(w1_soa, w2_soa, x, y1, y2, n_in, n_out1, n_out2, ncols, st); return true;
        default: return false;
    }
}

bool dense_soa32_dequant_f16(int ty, const void* w_soa, int n_in, int n_out,
                             uint16_t* dst_f16, void* stream) {
    if (!dense_soa32_dims_supported(ty, n_in, n_out) || !w_soa || !dst_f16) return false;
    const int n_sb = n_in >> 8;
    const size_t total_blks = size_t(n_out) * size_t(n_sb) * 8u;
    const unsigned grid = unsigned((total_blks + 255u) / 256u);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (ty) {
        case 14:
            dense_soa32_dequant_f16_kernel<14><<<grid, 256, 0, st>>>(
                static_cast<const Q6KSoATile32*>(w_soa), n_in, n_out, dst_f16);
            return true;
        case 13:
            dense_soa32_dequant_f16_kernel<13><<<grid, 256, 0, st>>>(
                static_cast<const Q5KSoATile32*>(w_soa), n_in, n_out, dst_f16);
            return true;
        case 12:
            dense_soa32_dequant_f16_kernel<12><<<grid, 256, 0, st>>>(
                static_cast<const Q4KSoATile32*>(w_soa), n_in, n_out, dst_f16);
            return true;
        case 23:
            dense_soa32_dequant_f16_kernel<23><<<grid, 256, 0, st>>>(
                static_cast<const IQ4XSSoATile32*>(w_soa), n_in, n_out, dst_f16);
            return true;
        default:
            return false;
    }
}

// ============================================================================
// 9. ARCH 5C: UNIVERSAL 0 B-PADDING DUAL-PLANE SoA FOR Q8_0 (ty == 8)
//    Plane 0: int8_t qs[n_out][n_in]  (256B aligned per row, LDG.E.EF.128)
//    Plane 1: uint16_t d[n_out][n_in/32] (16B aligned per row)
// ============================================================================
namespace {

struct Q80BlockAoS {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(Q80BlockAoS) == 34, "Q80BlockAoS must be 34 B");

__global__ void __launch_bounds__(32) repack_q8_0_to_dualplane_kernel(
    const Q80BlockAoS* __restrict__ src,
    int8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    int n_in) {
    const int row  = int(blockIdx.x);
    const int sb   = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int n_q8 = n_in >> 5;
    const Q80BlockAoS* sbase = src + size_t(row) * size_t(n_q8) + size_t(sb) * 8u;
    int8_t* qrow = dst_qs + size_t(row) * size_t(n_in) + size_t(sb) * 256u;
    uint16_t* drow = dst_d + size_t(row) * size_t(n_q8) + size_t(sb) * 8u;
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        const Q80BlockAoS& blk = sbase[b];
        qrow[b * 32 + lane] = blk.qs[lane];
        if (lane == 0) drow[b] = blk.d;
    }
}

// Zero-SMEM, Zero-Barrier L1-Broadcast Dual-Plane Q8_0 MMVQ (8 rows/CTA, 16 lanes/row, LDG.E.EF.128).
// On sm_75 (64 KiB L1 with carveout=0), x_q8_1 (<= 18 KiB at K=4096, M=4) stays 100% resident in L1 while
// all 8 CTAs/SM (32 warps/SM) stream weights unsynchronized with zero __syncthreads() barrier stalls!
template<int NCOLS, bool PAIR>
__launch_bounds__(128, 4)
__global__ void dense_q8_soa_dp4a_l1_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int hw      = lane >> 4;
    const int sub     = lane & 15;
    const int kb_in   = sub >> 1;
    const int hblk    = sub & 1;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w = is_second ? w2 : w1;
    float* y         = is_second ? y2 : y1;
    const int n_out  = is_second ? n_out2 : n_out1;
    const int bx     = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row    = bx * 8 + warp_id * 2 + hw;
    if (row >= n_out) return;

    const uint4* qs_row4  = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(n_in));
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row) * size_t(n_q8);

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < n_sb; ++sb) {
        const uint4 wv = __ldg(qs_row4 + sb * 16 + sub);
        const uint16_t db = __ldg(d_row + sb * 8 + kb_in);
        const float dw = __half2float(*reinterpret_cast<const half*>(&db));
        const int qb = sb * 8 + kb_in;
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            const Q81Block* xb = x + size_t(m) * n_q8 + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs) + hblk * 4;
            const int x0 = __ldg(qp + 0);
            const int x1 = __ldg(qp + 1);
            const int x2 = __ldg(qp + 2);
            const int x3 = __ldg(qp + 3);
            const float dx = __low2float(__ldg(&xb->ds));
            int dp = 0;
            dp = STRATA_DP4A(int(wv.x), x0, dp);
            dp = STRATA_DP4A(int(wv.y), x1, dp);
            dp = STRATA_DP4A(int(wv.z), x2, dp);
            dp = STRATA_DP4A(int(wv.w), x3, dp);
            acc[m] = fmaf(dw * dx, __int2float_rn(dp), acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < NCOLS; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 16);
        if (sub == 0) y[size_t(m) * size_t(n_out) + row] = v;
    }
}

// Shale v0.5 D1-B: Zero-SMEM L1 Direct IMMA.8816 for Dual-Plane Q8_0 SoA at M=7..8 (+15.5%..+15.7%).
template<int NCOLS, bool PAIR, int W_PER_BLK>
__launch_bounds__(W_PER_BLK * 32, 4)
__global__ void dense_q8_soa_imma_l1_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int r_in8   = lane >> 2;
    const int k4      = lane & 3;
    const int col0    = k4 * 2;
    const int col1    = col0 + 1;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w = is_second ? w2 : w1;
    float* y         = is_second ? y2 : y1;
    const int n_out  = is_second ? n_out2 : n_out1;
    const int bx     = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row0   = (bx * W_PER_BLK + warp_id) * 8;
    const int row    = row0 + r_in8;
    if (row0 >= n_out) return;
    const int row_safe = (row < n_out) ? row : (n_out - 1);

    const int* qs_row = reinterpret_cast<const int*>(w + size_t(row_safe) * size_t(n_in));
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row_safe) * size_t(n_q8);

    const int b_col = r_in8;
    const bool b_valid = (b_col < NCOLS);
    const Q81Block* xb_base = b_valid ? (x + size_t(b_col) * n_q8) : x;

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int qb = 0; qb < n_q8; ++qb) {
        const int a_lo = __ldg(qs_row + qb * 8 + k4);
        const int a_hi = __ldg(qs_row + qb * 8 + 4 + k4);
        const uint16_t db = __ldg(d_row + qb);
        const float dw = __half2float(*reinterpret_cast<const half*>(&db));
        int b_lo = 0, b_hi = 0;
        float dx_b = 0.0f;
        if (b_valid) {
            const Q81Block* xb = xb_base + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            b_lo = __ldg(qp + k4);
            b_hi = __ldg(qp + 4 + k4);
            dx_b = __low2float(__ldg(&xb->ds));
        }
        const float dx0 = __shfl_sync(0xffffffffu, dx_b, col0 * 4);
        const float dx1 = __shfl_sync(0xffffffffu, dx_b, col1 * 4);
        int d0 = 0, d1 = 0;
        imma_m8n8k16_s8(d0, d1, a_lo, b_lo, 0, 0);
        imma_m8n8k16_s8(d0, d1, a_hi, b_hi, d0, d1);
        acc0 = fmaf(dw * dx0, __int2float_rn(d0), acc0);
        acc1 = fmaf(dw * dx1, __int2float_rn(d1), acc1);
    }
    if (row < n_out) {
        if (col0 < NCOLS) y[size_t(col0) * size_t(n_out) + row] = acc0;
        if (col1 < NCOLS) y[size_t(col1) * size_t(n_out) + row] = acc1;
    }
}

template<int NCOLS, bool PAIR, int K_WARPS>
__launch_bounds__(K_WARPS * 32, 4)
__global__ void dense_q8_soa_imma_sk_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int r_in8   = lane >> 2;
    const int k4      = lane & 3;
    const int col0    = k4 * 2;
    const int col1    = col0 + 1;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w = is_second ? w2 : w1;
    float* y         = is_second ? y2 : y1;
    const int n_out  = is_second ? n_out2 : n_out1;
    const int bx     = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row0   = bx * 8;
    const int row    = row0 + r_in8;
    if (row0 >= n_out) return;
    const int row_safe = (row < n_out) ? row : (n_out - 1);

    const int* qs_row = reinterpret_cast<const int*>(w + size_t(row_safe) * size_t(n_in));
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row_safe) * size_t(n_q8);

    const int b_col = r_in8;
    const bool b_valid = (b_col < NCOLS);
    const Q81Block* xb_base = b_valid ? (x + size_t(b_col) * n_q8) : x;

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int qb = warp_id; qb < n_q8; qb += K_WARPS) {
        const int a_lo = __ldg(qs_row + qb * 8 + k4);
        const int a_hi = __ldg(qs_row + qb * 8 + 4 + k4);
        const uint16_t db = __ldg(d_row + qb);
        const float dw = __half2float(*reinterpret_cast<const half*>(&db));
        int b_lo = 0, b_hi = 0;
        float dx_b = 0.0f;
        if (b_valid) {
            const Q81Block* xb = xb_base + qb;
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            b_lo = __ldg(qp + k4);
            b_hi = __ldg(qp + 4 + k4);
            dx_b = __low2float(__ldg(&xb->ds));
        }
        const float dx0 = __shfl_sync(0xffffffffu, dx_b, col0 * 4);
        const float dx1 = __shfl_sync(0xffffffffu, dx_b, col1 * 4);
        int d0 = 0, d1 = 0;
        imma_m8n8k16_s8(d0, d1, a_lo, b_lo, 0, 0);
        imma_m8n8k16_s8(d0, d1, a_hi, b_hi, d0, d1);
        acc0 = fmaf(dw * dx0, __int2float_rn(d0), acc0);
        acc1 = fmaf(dw * dx1, __int2float_rn(d1), acc1);
    }
    __shared__ float s_part[K_WARPS][8][8];
    if (col0 < NCOLS) s_part[warp_id][r_in8][col0] = acc0;
    if (col1 < NCOLS) s_part[warp_id][r_in8][col1] = acc1;
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
        if (col0 < NCOLS) {
            float v = acc0;
#pragma unroll
            for (int w = 1; w < K_WARPS; ++w) v += s_part[w][r_in8][col0];
            y[size_t(col0) * size_t(n_out) + row] = v;
        }
        if (col1 < NCOLS) {
            float v = acc1;
#pragma unroll
            for (int w = 1; w < K_WARPS; ++w) v += s_part[w][r_in8][col1];
            y[size_t(col1) * size_t(n_out) + row] = v;
        }
    }
}


// SHALE_Q38_WAVE11A_PINGPONG_Q5TC: Zero-spill AoS Q5_0(6) / Q5_1(7) -> FP16 dequant kernels (1 thread = 32-elem block, 4 x STG.128)
__global__ void __launch_bounds__(256) dense_q5_0_dequant_f16_kernel(
    const uint8_t* __restrict__ w_aos, int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    const int n_blk = n_in >> 5;
    const size_t total = size_t(n_out) * size_t(n_blk);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint16_t* const p16 = reinterpret_cast<const uint16_t*>(w_aos + idx * 22u);
    const uint16_t d_u = __ldg(p16);
    const float d = __half2float(*reinterpret_cast<const half*>(&d_u));
    const uint32_t qh = uint32_t(__ldg(p16 + 1)) | (uint32_t(__ldg(p16 + 2)) << 16);
    uint16_t qp[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) qp[k] = __ldg(p16 + 3 + k);
    uint4* const out4 = reinterpret_cast<uint4*>(reinterpret_cast<half*>(dst_f16) + idx * 32u);
    auto lo_f = [&](int j) -> float {
        const uint32_t b = (qp[j >> 1] >> ((j & 1) << 3)) & 0xFFu;
        const int q = int(b & 0xFu) | int(((qh >> j) & 1u) << 4);
        return float(q - 16) * d;
    };
    auto hi_f = [&](int j) -> float {
        const uint32_t b = (qp[j >> 1] >> ((j & 1) << 3)) & 0xFFu;
        const int q = int(b >> 4) | int(((qh >> (j + 16)) & 1u) << 4);
        return float(q - 16) * d;
    };
    out4[0] = pack8_f32_to_u4(lo_f(0), lo_f(1), lo_f(2), lo_f(3), lo_f(4), lo_f(5), lo_f(6), lo_f(7));
    out4[1] = pack8_f32_to_u4(lo_f(8), lo_f(9), lo_f(10), lo_f(11), lo_f(12), lo_f(13), lo_f(14), lo_f(15));
    out4[2] = pack8_f32_to_u4(hi_f(0), hi_f(1), hi_f(2), hi_f(3), hi_f(4), hi_f(5), hi_f(6), hi_f(7));
    out4[3] = pack8_f32_to_u4(hi_f(8), hi_f(9), hi_f(10), hi_f(11), hi_f(12), hi_f(13), hi_f(14), hi_f(15));
}

__global__ void __launch_bounds__(256) dense_q5_1_dequant_f16_kernel(
    const uint8_t* __restrict__ w_aos, int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    const int n_blk = n_in >> 5;
    const size_t total = size_t(n_out) * size_t(n_blk);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t* const p32 = reinterpret_cast<const uint32_t*>(w_aos + idx * 24u);
    const uint32_t dm = __ldg(p32);
    const uint16_t d_u = uint16_t(dm & 0xFFFFu);
    const uint16_t m_u = uint16_t(dm >> 16);
    const float d = __half2float(*reinterpret_cast<const half*>(&d_u));
    const float m = __half2float(*reinterpret_cast<const half*>(&m_u));
    const uint32_t qh = __ldg(p32 + 1);
    const uint32_t qw[4] = { __ldg(p32 + 2), __ldg(p32 + 3), __ldg(p32 + 4), __ldg(p32 + 5) };
    uint4* const out4 = reinterpret_cast<uint4*>(reinterpret_cast<half*>(dst_f16) + idx * 32u);
    auto lo_f = [&](int j) -> float {
        const uint32_t b = (qw[j >> 2] >> ((j & 3) << 3)) & 0xFFu;
        const int q = int(b & 0xFu) | int(((qh >> j) & 1u) << 4);
        return fmaf(float(q), d, m);
    };
    auto hi_f = [&](int j) -> float {
        const uint32_t b = (qw[j >> 2] >> ((j & 3) << 3)) & 0xFFu;
        const int q = int(b >> 4) | int(((qh >> (j + 16)) & 1u) << 4);
        return fmaf(float(q), d, m);
    };
    out4[0] = pack8_f32_to_u4(lo_f(0), lo_f(1), lo_f(2), lo_f(3), lo_f(4), lo_f(5), lo_f(6), lo_f(7));
    out4[1] = pack8_f32_to_u4(lo_f(8), lo_f(9), lo_f(10), lo_f(11), lo_f(12), lo_f(13), lo_f(14), lo_f(15));
    out4[2] = pack8_f32_to_u4(hi_f(0), hi_f(1), hi_f(2), hi_f(3), hi_f(4), hi_f(5), hi_f(6), hi_f(7));
    out4[3] = pack8_f32_to_u4(hi_f(8), hi_f(9), hi_f(10), hi_f(11), hi_f(12), hi_f(13), hi_f(14), hi_f(15));
}


// ============================================================================
// SHALE_Q38_WAVE27_Q5SOA_HEADQ4: Zero-Padding Q5_0(6)/Q5_1(7) Plane-SoA Repack & FP16 Dequant
//   soa=3 (Row-Plane):  [qs: uint4[n_out][n_blk]] [qh: u32[n_out][n_blk]] [dm: u16/u32[n_out][n_blk]]
//   soa=4 (Tile32-Col): per tile rt=0..n_out/32-1:
//                       [qs: uint4[n_blk][32]] [qh: u32[n_blk][32]] [dm: u16/u32[n_blk][32]]
//   Exact same byte size as AoS (0 B padding), 100% 16B/64B aligned planes -> LDG.E.EF.128!
// ============================================================================
template<int TY>
__global__ void __launch_bounds__(256) repack_q5_to_soa3_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_in, int n_out) {
    const int n_blk = n_in >> 5;
    const size_t total = size_t(n_out) * size_t(n_blk);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint4*    const dst_qs = reinterpret_cast<uint4*>(dst);
    uint32_t* const dst_qh = reinterpret_cast<uint32_t*>(dst + total * 16u);
    if constexpr (TY == 6) {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src + idx * 22u);
        const uint16_t d_u = p16[0];
        const uint32_t qh  = uint32_t(p16[1]) | (uint32_t(p16[2]) << 16);
        const uint32_t q0  = uint32_t(p16[3]) | (uint32_t(p16[4]) << 16);
        const uint32_t q1  = uint32_t(p16[5]) | (uint32_t(p16[6]) << 16);
        const uint32_t q2  = uint32_t(p16[7]) | (uint32_t(p16[8]) << 16);
        const uint32_t q3  = uint32_t(p16[9]) | (uint32_t(p16[10]) << 16);
        dst_qs[idx] = make_uint4(q0, q1, q2, q3);
        dst_qh[idx] = qh;
        reinterpret_cast<uint16_t*>(dst + total * 20u)[idx] = d_u;
    } else {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src + idx * 24u);
        const uint32_t dm  = p32[0];
        const uint32_t qh  = p32[1];
        dst_qs[idx] = make_uint4(p32[2], p32[3], p32[4], p32[5]);
        dst_qh[idx] = qh;
        reinterpret_cast<uint32_t*>(dst + total * 20u)[idx] = dm;
    }
}

template<int TY>
__global__ void __launch_bounds__(32) repack_q5_to_soa4_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_blk) {
    constexpr size_t BLK_B  = (TY == 6) ? 22u : 24u;
    constexpr size_t TILE_B = (TY == 6) ? 704u : 768u;
    const int rt   = int(blockIdx.x);
    const int b    = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int row  = rt * 32 + lane;
    const size_t src_idx = size_t(row) * size_t(n_blk) + size_t(b);
    uint8_t* const tile = dst + size_t(rt) * size_t(n_blk) * TILE_B;
    uint4*    const t_qs = reinterpret_cast<uint4*>(tile);
    uint32_t* const t_qh = reinterpret_cast<uint32_t*>(tile + size_t(n_blk) * 512u);
    const size_t pos = size_t(b) * 32u + size_t(lane);
    if constexpr (TY == 6) {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src + src_idx * BLK_B);
        const uint16_t d_u = p16[0];
        const uint32_t qh  = uint32_t(p16[1]) | (uint32_t(p16[2]) << 16);
        const uint32_t q0  = uint32_t(p16[3]) | (uint32_t(p16[4]) << 16);
        const uint32_t q1  = uint32_t(p16[5]) | (uint32_t(p16[6]) << 16);
        const uint32_t q2  = uint32_t(p16[7]) | (uint32_t(p16[8]) << 16);
        const uint32_t q3  = uint32_t(p16[9]) | (uint32_t(p16[10]) << 16);
        t_qs[pos] = make_uint4(q0, q1, q2, q3);
        t_qh[pos] = qh;
        reinterpret_cast<uint16_t*>(tile + size_t(n_blk) * 640u)[pos] = d_u;
    } else {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src + src_idx * BLK_B);
        const uint32_t dm  = p32[0];
        const uint32_t qh  = p32[1];
        t_qs[pos] = make_uint4(p32[2], p32[3], p32[4], p32[5]);
        t_qh[pos] = qh;
        reinterpret_cast<uint32_t*>(tile + size_t(n_blk) * 640u)[pos] = dm;
    }
}

template<int TY, int SOA_MODE>
__global__ void __launch_bounds__(256) dense_q5_soa_dequant_f16_kernel(
    const uint8_t* __restrict__ w, int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    const int n_blk = n_in >> 5;
    const size_t total = size_t(n_out) * size_t(n_blk);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    uint4 qs4;
    uint32_t qh;
    float d, m = 0.0f;
    if constexpr (SOA_MODE == 3) {
        qs4 = __ldg(reinterpret_cast<const uint4*>(w) + idx);
        qh  = __ldg(reinterpret_cast<const uint32_t*>(w + total * 16u) + idx);
        if constexpr (TY == 6) {
            const uint16_t d_u = __ldg(reinterpret_cast<const uint16_t*>(w + total * 20u) + idx);
            d = __half2float(*reinterpret_cast<const half*>(&d_u));
        } else {
            const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(w + total * 20u) + idx);
            const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm));
            d = dmf.x; m = dmf.y;
        }
    } else {
        constexpr size_t TILE_B = (TY == 6) ? 704u : 768u;
        const int row  = int(idx / size_t(n_blk));
        const int b    = int(idx - size_t(row) * size_t(n_blk));
        const int rt   = row >> 5;
        const int lane = row & 31;
        const uint8_t* tile = w + size_t(rt) * size_t(n_blk) * TILE_B;
        const size_t pos = size_t(b) * 32u + size_t(lane);
        qs4 = __ldg(reinterpret_cast<const uint4*>(tile) + pos);
        qh  = __ldg(reinterpret_cast<const uint32_t*>(tile + size_t(n_blk) * 512u) + pos);
        if constexpr (TY == 6) {
            const uint16_t d_u = __ldg(reinterpret_cast<const uint16_t*>(tile + size_t(n_blk) * 640u) + pos);
            d = __half2float(*reinterpret_cast<const half*>(&d_u));
        } else {
            const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(tile + size_t(n_blk) * 640u) + pos);
            const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm));
            d = dmf.x; m = dmf.y;
        }
    }
    const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
    uint4* const out4 = reinterpret_cast<uint4*>(reinterpret_cast<half*>(dst_f16) + idx * 32u);
    auto lo_f = [&](int j) -> float {
        const uint32_t b = (qw[j >> 2] >> ((j & 3) << 3)) & 0xFFu;
        const int q = int(b & 0xFu) | int(((qh >> j) & 1u) << 4);
        if constexpr (TY == 6) return float(q - 16) * d;
        else return fmaf(float(q), d, m);
    };
    auto hi_f = [&](int j) -> float {
        const uint32_t b = (qw[j >> 2] >> ((j & 3) << 3)) & 0xFFu;
        const int q = int(b >> 4) | int(((qh >> (j + 16)) & 1u) << 4);
        if constexpr (TY == 6) return float(q - 16) * d;
        else return fmaf(float(q), d, m);
    };
    out4[0] = pack8_f32_to_u4(lo_f(0), lo_f(1), lo_f(2), lo_f(3), lo_f(4), lo_f(5), lo_f(6), lo_f(7));
    out4[1] = pack8_f32_to_u4(lo_f(8), lo_f(9), lo_f(10), lo_f(11), lo_f(12), lo_f(13), lo_f(14), lo_f(15));
    out4[2] = pack8_f32_to_u4(hi_f(0), hi_f(1), hi_f(2), hi_f(3), hi_f(4), hi_f(5), hi_f(6), hi_f(7));
    out4[3] = pack8_f32_to_u4(hi_f(8), hi_f(9), hi_f(10), hi_f(11), hi_f(12), hi_f(13), hi_f(14), hi_f(15));
}

static __device__ const int8_t kDenseIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__global__ void __launch_bounds__(256) dense_iq4nl_aos_dequant_f16_kernel(
    const uint8_t* __restrict__ w_aos, int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    __shared__ float s_iq4nl[16];
    if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = float(kDenseIq4NlLut[threadIdx.x]);
    __syncthreads();
    const int n_blk = n_in >> 5;
    const size_t total = size_t(n_out) * size_t(n_blk);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint8_t* const blk = w_aos + idx * 18u;
    const uint16_t db = uint16_t(__ldg(blk)) | (uint16_t(__ldg(blk + 1)) << 8);
    const float d = __half2float(*reinterpret_cast<const half*>(&db));
    const uint8_t* const qs = blk + 2;
    uint4* const out4 = reinterpret_cast<uint4*>(reinterpret_cast<half*>(dst_f16) + idx * 32u);
    auto emit_lo = [&](int b) -> uint4 {
        return pack8_f32_to_u4(
            d * s_iq4nl[__ldg(qs + b + 0) & 15], d * s_iq4nl[__ldg(qs + b + 1) & 15],
            d * s_iq4nl[__ldg(qs + b + 2) & 15], d * s_iq4nl[__ldg(qs + b + 3) & 15],
            d * s_iq4nl[__ldg(qs + b + 4) & 15], d * s_iq4nl[__ldg(qs + b + 5) & 15],
            d * s_iq4nl[__ldg(qs + b + 6) & 15], d * s_iq4nl[__ldg(qs + b + 7) & 15]);
    };
    auto emit_hi = [&](int b) -> uint4 {
        return pack8_f32_to_u4(
            d * s_iq4nl[__ldg(qs + b + 0) >> 4], d * s_iq4nl[__ldg(qs + b + 1) >> 4],
            d * s_iq4nl[__ldg(qs + b + 2) >> 4], d * s_iq4nl[__ldg(qs + b + 3) >> 4],
            d * s_iq4nl[__ldg(qs + b + 4) >> 4], d * s_iq4nl[__ldg(qs + b + 5) >> 4],
            d * s_iq4nl[__ldg(qs + b + 6) >> 4], d * s_iq4nl[__ldg(qs + b + 7) >> 4]);
    };
    out4[0] = emit_lo(0);
    out4[1] = emit_lo(8);
    out4[2] = emit_hi(0);
    out4[3] = emit_hi(8);
}

__global__ void __launch_bounds__(256) dense_q8_aos_dequant_f16_kernel(
    const uint8_t* __restrict__ w_aos, int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    const int n_q8 = n_in >> 5;
    const size_t total = size_t(n_out) * size_t(n_q8);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint8_t* const blk = w_aos + idx * 34u;
    const uint16_t db = uint16_t(__ldg(blk)) | (uint16_t(__ldg(blk + 1)) << 8);
    const float dw = __half2float(*reinterpret_cast<const half*>(&db));
    const int8_t* const qs = reinterpret_cast<const int8_t*>(blk + 2);
    uint4* const out4 = reinterpret_cast<uint4*>(reinterpret_cast<half*>(dst_f16) + idx * 32u);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int b = g * 8;
        out4[g] = pack8_f32_to_u4(
            dw * float(__ldg(qs + b + 0)), dw * float(__ldg(qs + b + 1)),
            dw * float(__ldg(qs + b + 2)), dw * float(__ldg(qs + b + 3)),
            dw * float(__ldg(qs + b + 4)), dw * float(__ldg(qs + b + 5)),
            dw * float(__ldg(qs + b + 6)), dw * float(__ldg(qs + b + 7)));
    }
}

__global__ void __launch_bounds__(256) dense_q8_soa_dequant_f16_kernel(
    const uint8_t* __restrict__ w_soa, int n_in, int n_out, uint16_t* __restrict__ dst_f16) {
    const int n_q8 = n_in >> 5;
    const size_t total = size_t(n_out) * size_t(n_q8);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    // 128-bit coalesced LDG (2 x uint4) + 128-bit coalesced STG (4 x uint4 = 64 B/thread).
    const uint4* const qp = reinterpret_cast<const uint4*>(w_soa + idx * 32u);
    const uint4 q0 = __ldg(qp);
    const uint4 q1 = __ldg(qp + 1);
    const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(w_soa + size_t(n_out) * size_t(n_in)) + idx);
    const float dw = __half2float(*reinterpret_cast<const half*>(&db));
    uint4* const out4 = reinterpret_cast<uint4*>(reinterpret_cast<half*>(dst_f16) + idx * 32u);
    auto emit = [&](uint32_t a, uint32_t b) -> uint4 {
        return pack8_f32_to_u4(
            dw * float(int8_t((a >>  0) & 0xFFu)), dw * float(int8_t((a >>  8) & 0xFFu)),
            dw * float(int8_t((a >> 16) & 0xFFu)), dw * float(int8_t((a >> 24) & 0xFFu)),
            dw * float(int8_t((b >>  0) & 0xFFu)), dw * float(int8_t((b >>  8) & 0xFFu)),
            dw * float(int8_t((b >> 16) & 0xFFu)), dw * float(int8_t((b >> 24) & 0xFFu)));
    };
    out4[0] = emit(q0.x, q0.y);
    out4[1] = emit(q0.z, q0.w);
    out4[2] = emit(q1.x, q1.y);
    out4[3] = emit(q1.z, q1.w);
}

// SHALE_V07_GSQ_IQ4XS_FAST: Zero-sw_a Register-Butterfly INT8 Tensor Core Q8_0 SoA for M=5..8 (4.6 KB SMEM, 0 __syncwarp, 0 spill!)
__device__ __forceinline__ void q8_u4_bfly4(uint4 w, int k4, int& a0, int& a1, int& a2, int& a3) {
    const int x0 = int(w.x), x1 = int(w.y), x2 = int(w.z), x3 = int(w.w);
    const int p0 = (k4 & 1) ? x0 : x1;
    const int p1 = (k4 & 1) ? x2 : x3;
    const int q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    const int q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
    const int t0 = (k4 & 1) ? q0 : x0;
    const int t1 = (k4 & 1) ? x1 : q0;
    const int t2 = (k4 & 1) ? q1 : x2;
    const int t3 = (k4 & 1) ? x3 : q1;
    const int r0 = (k4 & 2) ? t0 : t2;
    const int r1 = (k4 & 2) ? t1 : t3;
    const int s0 = __shfl_xor_sync(0xffffffffu, r0, 2);
    const int s1 = __shfl_xor_sync(0xffffffffu, r1, 2);
    a0 = (k4 & 2) ? s0 : t0;
    a1 = (k4 & 2) ? s1 : t1;
    a2 = (k4 & 2) ? t2 : s0;
    a3 = (k4 & 2) ? t3 : s1;
}

template<bool PAIR>
__launch_bounds__(128, 6)
__global__ void dense_q8_soa_imma_bfly_m8_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1, int ncols) {
    __shared__ int   s_x0[2][16][32];
    __shared__ float s_dx[2][8][8];

    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int r_in8   = lane >> 2;
    const int k4      = lane & 3;
    const int col0    = k4 * 2;
    const int col1    = col0 + 1;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w = is_second ? w2 : w1;
    float* y         = is_second ? y2 : y1;
    const int n_out  = is_second ? n_out2 : n_out1;
    const int bx     = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row    = (bx * 4 + warp_id) * 8 + r_in8;
    const bool row_ok = (row < n_out);
    const int row_s   = row_ok ? row : (n_out - 1);

    const uint4* qs_row4   = reinterpret_cast<const uint4*>(w + size_t(row_s) * size_t(n_in));
    const uint32_t* d_row2 = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row_s) * size_t(n_q8));

    float acc0 = 0.0f, acc1 = 0.0f;
    const int m     = tid >> 4;
    const int h_idx = tid & 15;
    const int lkc   = h_idx >> 1;
    const int hlf   = h_idx & 1;

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        const int buf = sb & 1;
        uint4    w_cur = row_ok ? __ldg(qs_row4 + sb * 16 + k4) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t d_cur = row_ok ? __ldg(d_row2  + sb * 4)       : 0u;

        int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (m < ncols) {
            const Q81Block* xb = x + size_t(m) * size_t(n_q8) + size_t(sb * 8 + lkc);
            const int* qp = reinterpret_cast<const int*>(xb->qs) + hlf * 4;
            q0 = __ldg(qp + 0); q1 = __ldg(qp + 1); q2 = __ldg(qp + 2); q3 = __ldg(qp + 3);
            if (hlf == 0) s_dx[buf][lkc][m] = __low2float(__ldg(&xb->ds));
        } else if (hlf == 0) {
            s_dx[buf][lkc][m] = 0.0f;
        }
        s_x0[buf][h_idx][m * 4 + 0] = q0;
        s_x0[buf][h_idx][m * 4 + 1] = q1;
        s_x0[buf][h_idx][m * 4 + 2] = q2;
        s_x0[buf][h_idx][m * 4 + 3] = q3;
        __syncthreads();

#pragma unroll
        for (int qbp = 0; qbp < 4; ++qbp) {
            uint4    w_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t d_nxt = 0u;
            if (qbp < 3 && row_ok) {
                w_nxt = __ldg(qs_row4 + sb * 16 + (qbp + 1) * 4 + k4);
                d_nxt = __ldg(d_row2  + sb * 4  + (qbp + 1));
            }
            const int kc0 = qbp * 2;
            const int kc1 = kc0 + 1;
            const float2 dw2 = __half22float2(*reinterpret_cast<const __half2*>(&d_cur));
            int a0, a1, a2, a3;
            q8_u4_bfly4(w_cur, k4, a0, a1, a2, a3);

            int d0 = 0, d1 = 0;
            imma_m8n8k16_s8(d0, d1, a0, s_x0[buf][kc0 * 2 + 0][lane], 0, 0);
            imma_m8n8k16_s8(d0, d1, a1, s_x0[buf][kc0 * 2 + 1][lane], d0, d1);
            acc0 = fmaf(dw2.x * s_dx[buf][kc0][col0], __int2float_rn(d0), acc0);
            acc1 = fmaf(dw2.x * s_dx[buf][kc0][col1], __int2float_rn(d1), acc1);

            int e0 = 0, e1 = 0;
            imma_m8n8k16_s8(e0, e1, a2, s_x0[buf][kc1 * 2 + 0][lane], 0, 0);
            imma_m8n8k16_s8(e0, e1, a3, s_x0[buf][kc1 * 2 + 1][lane], e0, e1);
            acc0 = fmaf(dw2.y * s_dx[buf][kc1][col0], __int2float_rn(e0), acc0);
            acc1 = fmaf(dw2.y * s_dx[buf][kc1][col1], __int2float_rn(e1), acc1);

            w_cur = w_nxt;
            d_cur = d_nxt;
        }
    }

    if (!row_ok) return;
    if (col0 < ncols) y[size_t(col0) * size_t(n_out) + row] = acc0;
    if (col1 < ncols) y[size_t(col1) * size_t(n_out) + row] = acc1;
}

// SHALE_V07_GSQ_TURBO_WAVE2: 16-Row/CTA Dual-Buffered SMEM int4 Broadcast Q8_0 SoA MMVQ (256T, 4.6 KB SMEM, 1 sync/sb, 0 spill)
// Cuts global x_q8_1 LDGs 17.8x vs dp4a_l1 across GSQ-RCO-Q4_K_S's 330 Q8_0 dense matrices!
template<int NCOLS, bool PAIR>
__launch_bounds__(256, 3)
__global__ void dense_q8_soa_dp4a_smem_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    __shared__ int4  s_x[2][NCOLS][16];
    __shared__ float s_dx[2][NCOLS][8];

    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int hw      = lane >> 4;
    const int sub     = lane & 15;
    const int kb_in   = sub >> 1;
    const int n_sb    = n_in >> 8;
    const int n_q8    = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w = is_second ? w2 : w1;
    float* y         = is_second ? y2 : y1;
    const int n_out  = is_second ? n_out2 : n_out1;
    const int bx     = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row    = bx * 16 + warp_id * 2 + hw;
    const bool row_ok = (row < n_out);
    const int row_s   = row_ok ? row : (n_out - 1);

    const uint4* qs_row4  = reinterpret_cast<const uint4*>(w + size_t(row_s) * size_t(n_in));
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row_s) * size_t(n_q8);

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const bool ld_x = (tid < NCOLS * 16);
    const int  lm   = tid >> 4;
    const int  lsub = tid & 15;
    const int  lkb  = lsub >> 1;
    const int  lhbk = lsub & 1;

    const bool ld_d = (tid >= 128 && tid < 128 + NCOLS * 8);
    const int  dm   = (tid - 128) >> 3;
    const int  dkb  = (tid - 128) & 7;

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        const int buf = sb & 1;
        if (ld_x) {
            const Q81Block* xb = x + size_t(lm) * size_t(n_q8) + size_t(sb * 8 + lkb);
            const int* qp = reinterpret_cast<const int*>(xb->qs) + lhbk * 4;
            s_x[buf][lm][lsub] = make_int4(__ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3));
        } else if (ld_d) {
            const Q81Block* xb = x + size_t(dm) * size_t(n_q8) + size_t(sb * 8 + dkb);
            s_dx[buf][dm][dkb] = __low2float(__ldg(&xb->ds));
        }
        const uint4 wv    = row_ok ? __ldg(qs_row4 + sb * 16 + sub) : make_uint4(0u, 0u, 0u, 0u);
        const uint16_t db = row_ok ? __ldg(d_row + sb * 8 + kb_in)  : 0u;
        const float dw    = __half2float(*reinterpret_cast<const half*>(&db));
        __syncthreads();

#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            const int4 xv = s_x[buf][m][sub];
            const float dx = s_dx[buf][m][kb_in];
            int dp = 0;
            dp = STRATA_DP4A(int(wv.x), xv.x, dp);
            dp = STRATA_DP4A(int(wv.y), xv.y, dp);
            dp = STRATA_DP4A(int(wv.z), xv.z, dp);
            dp = STRATA_DP4A(int(wv.w), xv.w, dp);
            acc[m] = fmaf(dw * dx, __int2float_rn(dp), acc[m]);
        }
    }

    if (!row_ok) return;
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 16);
        if (sub == 0) y[size_t(m) * size_t(n_out) + row] = v;
    }
}

template<int NCOLS, bool PAIR>
void launch_q8_soa_m(const void* w1, const void* w2, const Q81Block* x,
                     float* y1, float* y2, int n_in, int n_out1, int n_out2, cudaStream_t st) {
    const auto* p1 = static_cast<const uint8_t*>(w1);
    const auto* p2 = static_cast<const uint8_t*>(w2);
    // Wave 1 D3-D: Wire up zero-SMEM L1 direct IMMA.8816 for Dual-Plane Q8_0 SoA (STRATA_Q8_SOA_IMMA:
    //   0 = default off (dp4a_l1 wins on sm_75 M=1..8), 1 = M=7..8, 2 = M=5..8 for A/B).
    if constexpr (NCOLS >= 5) {
        // SHALE_V07_GSQ_IQ4XS_FAST: Register-Butterfly IMMA.8816 M=5..8 (STRATA_Q8_IMMA_BFLY: 1=default n_out>=4096, 2=>=2048, 0=off)
        static const int q8_bfly_m8 = [] {
            const char* v = std::getenv("STRATA_Q8_IMMA_BFLY");
            return (v && v[0] != '\0') ? std::atoi(v) : 1;
        }();
        const int n_out_tot = n_out1 + (PAIR ? n_out2 : 0);
        if (q8_bfly_m8 >= 1 && (n_in & 255) == 0 && n_out_tot >= (q8_bfly_m8 >= 2 ? 2048 : 4096)) {
            const int it1 = (n_out1 + 31) >> 5;
            const int it2 = PAIR ? ((n_out2 + 31) >> 5) : 0;
            static bool init_bfly8 = false;
            if (!init_bfly8) {
                (void) cudaFuncSetAttribute(dense_q8_soa_imma_bfly_m8_kernel<PAIR>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
                init_bfly8 = true;
            }
            dense_q8_soa_imma_bfly_m8_kernel<PAIR><<<unsigned(it1 + it2), 128, 0, st>>>(
                p1, p2, x, y1, y2, n_in, n_out1, n_out2, it1, NCOLS);
            return;
        }
        static const int imma_mode = [] {
            const char* v = std::getenv("STRATA_Q8_SOA_IMMA");
            if (v && v[0] != '\0') return std::atoi(v);
            return 0;
        }();
        const bool imma_m_ok = (imma_mode >= 2) ? (NCOLS >= 5) : (imma_mode >= 1 && NCOLS >= 7);
        const int total_out = n_out1 + (PAIR ? n_out2 : 0);
        if (imma_m_ok && total_out >= 512) {
            if (total_out >= 4096) {
                static bool init_imma4 = false;
                if (!init_imma4) {
                    (void) cudaFuncSetAttribute(dense_q8_soa_imma_l1_kernel<NCOLS, PAIR, 4>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
                    init_imma4 = true;
                }
                const int t1 = (n_out1 + 31) >> 5;
                const int t2 = PAIR ? ((n_out2 + 31) >> 5) : 0;
                dense_q8_soa_imma_l1_kernel<NCOLS, PAIR, 4><<<unsigned(t1 + t2), 128, 0, st>>>(
                    p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1);
                return;
            }
            if (total_out >= 1024) {
                static bool init_imma2 = false;
                if (!init_imma2) {
                    (void) cudaFuncSetAttribute(dense_q8_soa_imma_l1_kernel<NCOLS, PAIR, 2>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
                    init_imma2 = true;
                }
                const int t1 = (n_out1 + 15) >> 4;
                const int t2 = PAIR ? ((n_out2 + 15) >> 4) : 0;
                dense_q8_soa_imma_l1_kernel<NCOLS, PAIR, 2><<<unsigned(t1 + t2), 64, 0, st>>>(
                    p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1);
                return;
            }
            if (n_in >= 2048) {
                static bool init_imma_sk = false;
                if (!init_imma_sk) {
                    (void) cudaFuncSetAttribute(dense_q8_soa_imma_sk_kernel<NCOLS, PAIR, 4>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 0);
                    init_imma_sk = true;
                }
                const int t1 = (n_out1 + 7) >> 3;
                const int t2 = PAIR ? ((n_out2 + 7) >> 3) : 0;
                dense_q8_soa_imma_sk_kernel<NCOLS, PAIR, 4><<<unsigned(t1 + t2), 128, 0, st>>>(
                    p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1);
                return;
            }
        }
    }
    // SHALE_V07_GSQ_TURBO_WAVE2 + Wave 70G-1C: 16-row/CTA dual-buffered SMEM int4 broadcast for Q8_0 SoA (NCOLS=2..8)
    if constexpr (NCOLS >= 2 && NCOLS <= 8) {
        static const int q8_smem_on = [] {
            const char* v = std::getenv("STRATA_Q8_SOA_SMEM");
            if (v && v[0] != '\0') return std::atoi(v);
            return 1;
        }();
        static const int q8_smem_min_m = [] {
            const char* v = std::getenv("STRATA_Q8_SOA_SMEM_MIN_M");
            if (v && v[0] != '\0') return std::atoi(v);
            return 2;
        }();
        const int total_out_s = n_out1 + (PAIR ? n_out2 : 0);
        const int min_out_s = (q8_smem_on >= 2) ? 256 : 512;
        if (q8_smem_on >= 1 && NCOLS >= q8_smem_min_m && total_out_s >= min_out_s && (n_in & 255) == 0) {
            const int t1s = (n_out1 + 15) >> 4;
            const int t2s = PAIR ? ((n_out2 + 15) >> 4) : 0;
            static bool init_smem = false;
            if (!init_smem) {
                (void) cudaFuncSetAttribute(dense_q8_soa_dp4a_smem_kernel<NCOLS, PAIR>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 0);
                init_smem = true;
            }
            dense_q8_soa_dp4a_smem_kernel<NCOLS, PAIR><<<unsigned(t1s + t2s), 256, 0, st>>>(
                p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1s);
            return;
        }
    }
    const int tiles1 = (n_out1 + 7) >> 3;
    const int tiles2 = PAIR ? ((n_out2 + 7) >> 3) : 0;
    const unsigned grid = unsigned(tiles1 + tiles2);
    // Zero-SMEM L1-broadcast kernel wins across all K (512..4096) and M=1..6: 0 barriers, 64 KiB L1, high occupancy!
    static bool init_l1 = false;
    if (!init_l1) {
        (void) cudaFuncSetAttribute(dense_q8_soa_dp4a_l1_kernel<NCOLS, PAIR>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        init_l1 = true;
    }
    dense_q8_soa_dp4a_l1_kernel<NCOLS, PAIR><<<grid, 128, 0, st>>>(
        p1, p2, x, y1, y2, n_in, n_out1, n_out2, tiles1);
}

template<bool PAIR>
void launch_q8_soa(const void* w1, const void* w2, const Q81Block* x,
                   float* y1, float* y2, int n_in, int n_out1, int n_out2, int ncols, cudaStream_t st) {
    switch (ncols) {
        case 1: launch_q8_soa_m<1, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 2: launch_q8_soa_m<2, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 3: launch_q8_soa_m<3, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 4: launch_q8_soa_m<4, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 5: launch_q8_soa_m<5, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 6: launch_q8_soa_m<6, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 7: launch_q8_soa_m<7, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        case 8: launch_q8_soa_m<8, PAIR>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, st); break;
        default: break;
    }
}

}  // namespace

bool q8_dense_soa_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_DENSE_SOA");
        if (v && v[0] != '\0') return std::atoi(v) != 0;
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            return maj > 7 || (maj == 7 && mnr >= 5);
        }
        return false;
    }();
    return on;
}

bool q8_dense_soa_repack_inplace(void* d_weights, int n_in, int n_out,
                                 void* d_scratch, size_t scratch_bytes, void* stream) {
    if (!q8_dense_soa_dims_supported(8, n_in, n_out) || !d_weights || !d_scratch) return false;
    const size_t qs_bytes = size_t(n_out) * size_t(n_in);
    const size_t d_bytes  = size_t(n_out) * size_t(n_in >> 5) * 2u;
    const size_t total_bytes = qs_bytes + d_bytes;
    if (total_bytes > scratch_bytes) return false;
    const int n_sb = n_in >> 8;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid{static_cast<unsigned>(n_out), static_cast<unsigned>(n_sb), 1u};
    auto* dst_qs = static_cast<int8_t*>(d_scratch);
    auto* dst_d  = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(d_scratch) + qs_bytes);
    repack_q8_0_to_dualplane_kernel<<<grid, 32, 0, st>>>(
        static_cast<const Q80BlockAoS*>(d_weights), dst_qs, dst_d, n_in);
    if (cudaMemcpyAsync(d_weights, d_scratch, total_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        return false;
    return cudaGetLastError() == cudaSuccess;
}

bool dense_q8_soa_mmvq(const void* w_soa, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (!q8_dense_soa_dims_supported(8, n_in, n_out) || ncols < 1 || ncols > 8 || !w_soa || !x_q8_1 || !y)
        return false;
    launch_q8_soa<false>(w_soa, nullptr, static_cast<const Q81Block*>(x_q8_1), y, nullptr,
                         n_in, n_out, 0, ncols, static_cast<cudaStream_t>(stream));
    return true;
}

bool dense_q8_soa_mmvq_pair(const void* w1_soa, const void* w2_soa, const void* x_q8_1,
                            float* y1, float* y2, int n_in, int n_out1, int n_out2,
                            int ncols, void* stream) {
    if (!q8_dense_soa_dims_supported(8, n_in, n_out1) || !q8_dense_soa_dims_supported(8, n_in, n_out2) ||
        ncols < 1 || ncols > 8 || !w1_soa || !w2_soa || !x_q8_1 || !y1 || !y2)
        return false;
    launch_q8_soa<true>(w1_soa, w2_soa, static_cast<const Q81Block*>(x_q8_1), y1, y2,
                        n_in, n_out1, n_out2, ncols, static_cast<cudaStream_t>(stream));
    return true;
}

bool dense_q8_soa_dequant_f16(const void* w_soa, int n_in, int n_out,
                              uint16_t* dst_f16, void* stream) {
    if (n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || !w_soa || !dst_f16) return false;
    const size_t total = size_t(n_out) * size_t(n_in >> 5);
    const unsigned grid = unsigned((total + 255u) / 256u);
    dense_q8_soa_dequant_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w_soa), n_in, n_out, dst_f16);
    return true;
}

bool dense_q8_aos_dequant_f16(const void* w_aos, int n_in, int n_out,
                              uint16_t* dst_f16, void* stream) {
    if (!w_aos || !dst_f16 || n_in <= 0 || n_out <= 0 || (n_in & 31) != 0) return false;
    const size_t total = size_t(n_out) * size_t(n_in >> 5);
    const unsigned grid = unsigned((total + 255u) / 256u);
    dense_q8_aos_dequant_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w_aos), n_in, n_out, dst_f16);
    return true;
}

bool dense_iq4nl_aos_dequant_f16(const void* w_aos, int n_in, int n_out,
                                 uint16_t* dst_f16, void* stream) {
    if (!w_aos || !dst_f16 || n_in <= 0 || n_out <= 0 || (n_in & 31) != 0) return false;
    const size_t total = size_t(n_out) * size_t(n_in >> 5);
    const unsigned grid = unsigned((total + 255u) / 256u);
    dense_iq4nl_aos_dequant_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w_aos), n_in, n_out, dst_f16);
    return true;
}

bool q5_dense_soa_enabled() { /* SHALE_Q38_WAVE27_Q5SOA_HEADQ4 */
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q5_SOA");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    return on;
}

int q5_dense_soa_mode_for(int ty, int n_in, int n_out) {
    if ((ty != 6 && ty != 7) || n_in <= 0 || (n_in & 31) != 0 || n_out < 32) return 0;
    if (n_in >= 1024 && (n_out & 3) == 0) return 3;
    if (n_in < 1024 && (n_out & 31) == 0) return 4;
    return 0;
}

bool q5_dense_soa_repack_inplace(int ty, void* d_weights, int n_in, int n_out, int mode,
                                 void* d_scratch, size_t scratch_bytes, void* stream) {
    if ((ty != 6 && ty != 7) || (mode != 3 && mode != 4) || !d_weights || !d_scratch) return false;
    if (n_in <= 0 || (n_in & 31) != 0 || n_out < 32) return false;
    if (mode == 3 && (n_out & 3) != 0) return false;
    if (mode == 4 && (n_out & 31) != 0) return false;
    const int n_blk = n_in >> 5;
    const size_t total_blk = size_t(n_out) * size_t(n_blk);
    const size_t total_bytes = total_blk * size_t(ty == 6 ? 22u : 24u);
    if (total_bytes > scratch_bytes) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (mode == 3) {
        const unsigned grid = unsigned((total_blk + 255u) / 256u);
        if (ty == 6) repack_q5_to_soa3_kernel<6><<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(d_weights), static_cast<uint8_t*>(d_scratch), n_in, n_out);
        else         repack_q5_to_soa3_kernel<7><<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(d_weights), static_cast<uint8_t*>(d_scratch), n_in, n_out);
    } else {
        const dim3 grid{static_cast<unsigned>(n_out >> 5), static_cast<unsigned>(n_blk), 1u};
        if (ty == 6) repack_q5_to_soa4_kernel<6><<<grid, 32, 0, st>>>(static_cast<const uint8_t*>(d_weights), static_cast<uint8_t*>(d_scratch), n_blk);
        else         repack_q5_to_soa4_kernel<7><<<grid, 32, 0, st>>>(static_cast<const uint8_t*>(d_weights), static_cast<uint8_t*>(d_scratch), n_blk);
    }
    if (cudaMemcpyAsync(d_weights, d_scratch, total_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        return false;
    return cudaGetLastError() == cudaSuccess;
}

bool dense_q5_dequant_f16(int ty, const void* w_aos, int n_in, int n_out,
                          uint16_t* dst_f16, void* stream, int soa) {
    if (!w_aos || !dst_f16 || n_in <= 0 || n_out <= 0 || (n_in & 31) != 0) return false;
    const size_t total = size_t(n_out) * size_t(n_in >> 5);
    const unsigned grid = unsigned((total + 255u) / 256u);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const auto* wp = static_cast<const uint8_t*>(w_aos);
    if (soa == 3) {
        if (ty == 6) { dense_q5_soa_dequant_f16_kernel<6, 3><<<grid, 256, 0, st>>>(wp, n_in, n_out, dst_f16); return true; }
        if (ty == 7) { dense_q5_soa_dequant_f16_kernel<7, 3><<<grid, 256, 0, st>>>(wp, n_in, n_out, dst_f16); return true; }
        return false;
    }
    if (soa == 4) {
        if ((n_out & 31) != 0) return false;
        if (ty == 6) { dense_q5_soa_dequant_f16_kernel<6, 4><<<grid, 256, 0, st>>>(wp, n_in, n_out, dst_f16); return true; }
        if (ty == 7) { dense_q5_soa_dequant_f16_kernel<7, 4><<<grid, 256, 0, st>>>(wp, n_in, n_out, dst_f16); return true; }
        return false;
    }
    if (ty == 6) {
        dense_q5_0_dequant_f16_kernel<<<grid, 256, 0, st>>>(wp, n_in, n_out, dst_f16);
        return true;
    }
    if (ty == 7) {
        dense_q5_1_dequant_f16_kernel<<<grid, 256, 0, st>>>(wp, n_in, n_out, dst_f16);
        return true;
    }
    return false;
}

// ============================================================================
// SHALE_Q38_WAVE20_DECODE_SOA_GR: Coalesced Decode-Once SMEM-Broadcast Q5_0(6)/Q5_1(7) MMVQ + Pair
//   128T (4 warps x 4 rows/warp = 16 rows/CTA, 8 lanes/row), 5 KiB SMEM, 0-spill (<=48 regs).
//   Reads each Q5 block ONCE for all M=1..8 columns (fixes 8x redundant DRAM reads in iq_kernels mmvq_kernel<7>).
// ============================================================================
namespace {

static bool dense_q5_decode_fast_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q5_DECODE_FAST");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    return on;
}

template<int TY, int NCOLS, bool PAIR>
__launch_bounds__(128, 4)
__global__ void dense_q5_dp4a_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    constexpr int CHUNK = 16;  // 16 Q8_1 blocks = 512 K per stage (5 KiB SMEM at M=8)
    constexpr size_t BLK_B = (TY == 6) ? 22u : 24u;

    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int r_in_w  = lane >> 3;
    const int sub     = lane & 7;
    const int n_blk   = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w     = is_second ? w2 : w1;
    float* y             = is_second ? y2 : y1;
    const int n_out      = is_second ? n_out2 : n_out1;
    const int bx         = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row        = bx * 16 + warp_id * 4 + r_in_w;
    const bool valid     = (row < n_out);

    __shared__ int4  s_xq[CHUNK][NCOLS][2];
    __shared__ float s_d8[CHUNK][NCOLS];
    __shared__ int   s_sx[CHUNK][NCOLS];

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const uint8_t* const w_row = valid ? (w + size_t(row) * size_t(n_blk) * BLK_B) : nullptr;

#pragma unroll 1
    for (int b0 = 0; b0 < n_blk; b0 += CHUNK) {
        const int n_load = (n_blk - b0 < CHUNK) ? (n_blk - b0) : CHUNK;
        const int total  = NCOLS * n_load;
        for (int idx = tid; idx < total; idx += 128) {
            const int m  = idx / n_load;
            const int lb = idx - m * n_load;
            const Q81Block* xb = x + size_t(m) * size_t(n_blk) + size_t(b0 + lb);
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            const int4 qlo = make_int4(__ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3));
            const int4 qhi = make_int4(__ldg(qp + 4), __ldg(qp + 5), __ldg(qp + 6), __ldg(qp + 7));
            s_xq[lb][m][0] = qlo;
            s_xq[lb][m][1] = qhi;
            s_d8[lb][m]    = __low2float(__ldg(&xb->ds));
            if constexpr (TY == 7) {
                int sx = 0;
                sx = STRATA_DP4A(0x01010101, qlo.x, sx); sx = STRATA_DP4A(0x01010101, qlo.y, sx);
                sx = STRATA_DP4A(0x01010101, qlo.z, sx); sx = STRATA_DP4A(0x01010101, qlo.w, sx);
                sx = STRATA_DP4A(0x01010101, qhi.x, sx); sx = STRATA_DP4A(0x01010101, qhi.y, sx);
                sx = STRATA_DP4A(0x01010101, qhi.z, sx); sx = STRATA_DP4A(0x01010101, qhi.w, sx);
                s_sx[lb][m] = sx;
            }
        }
        __syncthreads();

        if (valid) {
            for (int lb = sub; lb < n_load; lb += 8) {
                const int b = b0 + lb;
                float dw = 0.0f, mw = 0.0f;
                uint32_t qh = 0u;
                uint32_t qs[4];
                if constexpr (TY == 6) {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(w_row + size_t(b) * 22u);
                    const uint16_t d_u = __ldg(p16);
                    dw = __half2float(*reinterpret_cast<const half*>(&d_u));
                    qh = uint32_t(__ldg(p16 + 1)) | (uint32_t(__ldg(p16 + 2)) << 16);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        qs[i] = uint32_t(__ldg(p16 + 3 + 2 * i)) | (uint32_t(__ldg(p16 + 4 + 2 * i)) << 16);
                } else {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w_row + size_t(b) * 24u);
                    const uint32_t dm_u = __ldg(p32);
                    const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_u));
                    dw = dmf.x;
                    mw = dmf.y;
                    qh = __ldg(p32 + 1);
                    qs[0] = __ldg(p32 + 2); qs[1] = __ldg(p32 + 3);
                    qs[2] = __ldg(p32 + 4); qs[3] = __ldg(p32 + 5);
                }
                int v0[4], v1[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t vl = qs[i];
                    const uint32_t vh = qh >> (4 * i);
                    uint32_t a0 = (vl & 0x0F0F0F0Fu)
                                | ((vh <<  4) & 0x00000010u) | ((vh << 11) & 0x00001000u)
                                | ((vh << 18) & 0x00100000u) | ((vh << 25) & 0x10000000u);
                    uint32_t a1 = ((vl >> 4) & 0x0F0F0F0Fu)
                                | ((vh >> 12) & 0x00000010u) | ((vh >>  5) & 0x00001000u)
                                | ((vh <<  2) & 0x00100000u) | ((vh <<  9) & 0x10000000u);
                    if constexpr (TY == 6) {
                        a0 ^= 0x10101010u; a0 |= (a0 & 0x10101010u) * 0x0Eu;
                        a1 ^= 0x10101010u; a1 |= (a1 & 0x10101010u) * 0x0Eu;
                    }
                    v0[i] = int(a0);
                    v1[i] = int(a1);
                }
#pragma unroll
                for (int m = 0; m < NCOLS; ++m) {
                    const int4 xlo = s_xq[lb][m][0];
                    const int4 xhi = s_xq[lb][m][1];
                    int sumi = 0;
                    sumi = STRATA_DP4A(v0[0], xlo.x, sumi); sumi = STRATA_DP4A(v0[1], xlo.y, sumi);
                    sumi = STRATA_DP4A(v0[2], xlo.z, sumi); sumi = STRATA_DP4A(v0[3], xlo.w, sumi);
                    sumi = STRATA_DP4A(v1[0], xhi.x, sumi); sumi = STRATA_DP4A(v1[1], xhi.y, sumi);
                    sumi = STRATA_DP4A(v1[2], xhi.z, sumi); sumi = STRATA_DP4A(v1[3], xhi.w, sumi);
                    const float d8 = s_d8[lb][m];
                    if constexpr (TY == 6) {
                        acc[m] = fmaf(dw * d8, __int2float_rn(sumi), acc[m]);
                    } else {
                        acc[m] += __int2float_rn(sumi) * (dw * d8) + __int2float_rn(s_sx[lb][m]) * (mw * d8);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid) return;
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 8);
        if (sub == 0) y[size_t(m) * size_t(n_out) + row] = v;
    }
}

template<int TY, bool PAIR>
void launch_dense_q5(const void* w1, const void* w2, const Q81Block* x,
                     float* y1, float* y2, int n_in, int n_out1, int n_out2, int ncols, cudaStream_t st) {
    const int t1 = (n_out1 + 15) >> 4;
    const int t2 = PAIR ? ((n_out2 + 15) >> 4) : 0;
    const unsigned grid = unsigned(t1 + t2);
    const auto* p1 = static_cast<const uint8_t*>(w1);
    const auto* p2 = static_cast<const uint8_t*>(w2);
    switch (ncols) {
        case 1: dense_q5_dp4a_kernel<TY, 1, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 2: dense_q5_dp4a_kernel<TY, 2, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 3: dense_q5_dp4a_kernel<TY, 3, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 4: dense_q5_dp4a_kernel<TY, 4, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 5: dense_q5_dp4a_kernel<TY, 5, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 6: dense_q5_dp4a_kernel<TY, 6, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 7: dense_q5_dp4a_kernel<TY, 7, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 8: dense_q5_dp4a_kernel<TY, 8, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        default: break;
    }
}


template<int TY>
__device__ __forceinline__ void q5_unpack_u4_qh(uint4 qs4, uint32_t qh, int (&v0)[4], int (&v1)[4]) {
    const uint32_t qs[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t vl = qs[i];
        const uint32_t vh = qh >> (4 * i);
        uint32_t a0 = (vl & 0x0F0F0F0Fu)
                    | ((vh <<  4) & 0x00000010u) | ((vh << 11) & 0x00001000u)
                    | ((vh << 18) & 0x00100000u) | ((vh << 25) & 0x10000000u);
        uint32_t a1 = ((vl >> 4) & 0x0F0F0F0Fu)
                    | ((vh >> 12) & 0x00000010u) | ((vh >>  5) & 0x00001000u)
                    | ((vh <<  2) & 0x00100000u) | ((vh <<  9) & 0x10000000u);
        if constexpr (TY == 6) {
            a0 ^= 0x10101010u; a0 |= (a0 & 0x10101010u) * 0x0Eu;
            a1 ^= 0x10101010u; a1 |= (a1 & 0x10101010u) * 0x0Eu;
        }
        v0[i] = int(a0);
        v1[i] = int(a1);
    }
}

// SHALE_Q38_WAVE27_Q5SOA_HEADQ4: Tile32-Col-SoA (`soa=4`) 128T 4-warp Split-K LDG.128 MMVQ (e.g. L.sh_down 640->2560)
template<int TY, int NCOLS, bool PAIR>
__launch_bounds__(128, 4)
__global__ void dense_q5_soa4_dp4a_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    constexpr int CHUNK = 16;
    constexpr size_t TILE_B = (TY == 6) ? 704u : 768u;
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_blk   = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w     = is_second ? w2 : w1;
    float* y             = is_second ? y2 : y1;
    const int n_out      = is_second ? n_out2 : n_out1;
    const int rt         = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row        = rt * 32 + lane;

    __shared__ union {
        struct {
            int4  xq[CHUNK][NCOLS][2];
            float d8[CHUNK][NCOLS];
            int   sx[CHUNK][NCOLS];
        } c;
        float partial[3][NCOLS][32];
    } sm;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const uint8_t* const tile = w + size_t(rt) * size_t(n_blk) * TILE_B;
    const uint4*    const t_qs = reinterpret_cast<const uint4*>(tile);
    const uint32_t* const t_qh = reinterpret_cast<const uint32_t*>(tile + size_t(n_blk) * 512u);
    const uint8_t*  const t_dm = tile + size_t(n_blk) * 640u;

#pragma unroll 1
    for (int b0 = 0; b0 < n_blk; b0 += CHUNK) {
        const int n_load = (n_blk - b0 < CHUNK) ? (n_blk - b0) : CHUNK;
        const int total  = NCOLS * n_load;
        for (int idx = tid; idx < total; idx += 128) {
            const int m  = idx / n_load;
            const int lb = idx - m * n_load;
            const Q81Block* xb = x + size_t(m) * size_t(n_blk) + size_t(b0 + lb);
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            const int4 qlo = make_int4(__ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3));
            const int4 qhi = make_int4(__ldg(qp + 4), __ldg(qp + 5), __ldg(qp + 6), __ldg(qp + 7));
            sm.c.xq[lb][m][0] = qlo;
            sm.c.xq[lb][m][1] = qhi;
            sm.c.d8[lb][m]    = __low2float(__ldg(&xb->ds));
            if constexpr (TY == 7) {
                int sx = 0;
                sx = STRATA_DP4A(0x01010101, qlo.x, sx); sx = STRATA_DP4A(0x01010101, qlo.y, sx);
                sx = STRATA_DP4A(0x01010101, qlo.z, sx); sx = STRATA_DP4A(0x01010101, qlo.w, sx);
                sx = STRATA_DP4A(0x01010101, qhi.x, sx); sx = STRATA_DP4A(0x01010101, qhi.y, sx);
                sx = STRATA_DP4A(0x01010101, qhi.z, sx); sx = STRATA_DP4A(0x01010101, qhi.w, sx);
                sm.c.sx[lb][m] = sx;
            }
        }
        __syncthreads();

        for (int lb = warp_id; lb < n_load; lb += 4) {
            const size_t pos = size_t(b0 + lb) * 32u + size_t(lane);
            const uint4 qs4  = __ldg(t_qs + pos);
            const uint32_t qh = __ldg(t_qh + pos);
            float dw, mw = 0.0f;
            if constexpr (TY == 6) {
                const uint16_t d_u = __ldg(reinterpret_cast<const uint16_t*>(t_dm) + pos);
                dw = __half2float(*reinterpret_cast<const half*>(&d_u));
            } else {
                const uint32_t dm_u = __ldg(reinterpret_cast<const uint32_t*>(t_dm) + pos);
                const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_u));
                dw = dmf.x; mw = dmf.y;
            }
            int v0[4], v1[4];
            q5_unpack_u4_qh<TY>(qs4, qh, v0, v1);
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sm.c.xq[lb][m][0];
                const int4 xhi = sm.c.xq[lb][m][1];
                int sumi = 0;
                sumi = STRATA_DP4A(v0[0], xlo.x, sumi); sumi = STRATA_DP4A(v0[1], xlo.y, sumi);
                sumi = STRATA_DP4A(v0[2], xlo.z, sumi); sumi = STRATA_DP4A(v0[3], xlo.w, sumi);
                sumi = STRATA_DP4A(v1[0], xhi.x, sumi); sumi = STRATA_DP4A(v1[1], xhi.y, sumi);
                sumi = STRATA_DP4A(v1[2], xhi.z, sumi); sumi = STRATA_DP4A(v1[3], xhi.w, sumi);
                const float d8 = sm.c.d8[lb][m];
                if constexpr (TY == 6) {
                    acc[m] = fmaf(dw * d8, __int2float_rn(sumi), acc[m]);
                } else {
                    acc[m] += __int2float_rn(sumi) * (dw * d8) + __int2float_rn(sm.c.sx[lb][m]) * (mw * d8);
                }
            }
        }
        __syncthreads();
    }

    if (warp_id > 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sm.partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0 && row < n_out) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            const float v = acc[m] + sm.partial[0][m][lane] + sm.partial[1][m][lane] + sm.partial[2][m][lane];
            y[size_t(m) * size_t(n_out) + row] = v;
        }
    }
}

// SHALE_Q38_WAVE27_Q5SOA_HEADQ4: Row-Plane SoA (`soa=3`) 128T (4 rows/CTA, 32 lanes along K -> LDG.128)
template<int TY, int NCOLS, bool PAIR>
__launch_bounds__(128, 4)
__global__ void dense_q5_soa3_dp4a_kernel(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    const Q81Block* __restrict__ x,
    float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int tiles1) {
    const int tid     = int(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_blk   = n_in >> 5;

    const bool is_second = PAIR && (int(blockIdx.x) >= tiles1);
    const uint8_t* w     = is_second ? w2 : w1;
    float* y             = is_second ? y2 : y1;
    const int n_out      = is_second ? n_out2 : n_out1;
    const int bx         = is_second ? (int(blockIdx.x) - tiles1) : int(blockIdx.x);
    const int row        = bx * 4 + warp_id;
    const bool valid     = (row < n_out);

    const size_t total = size_t(n_out) * size_t(n_blk);
    const uint4*    const p_qs = reinterpret_cast<const uint4*>(w);
    const uint32_t* const p_qh = reinterpret_cast<const uint32_t*>(w + total * 16u);
    const uint8_t*  const p_dm = w + total * 20u;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    if (valid) {
        const size_t rbase = size_t(row) * size_t(n_blk);
        for (int b = lane; b < n_blk; b += 32) {
            const size_t pos = rbase + size_t(b);
            const uint4 qs4  = __ldg(p_qs + pos);
            const uint32_t qh = __ldg(p_qh + pos);
            float dw, mw = 0.0f;
            if constexpr (TY == 6) {
                const uint16_t d_u = __ldg(reinterpret_cast<const uint16_t*>(p_dm) + pos);
                dw = __half2float(*reinterpret_cast<const half*>(&d_u));
            } else {
                const uint32_t dm_u = __ldg(reinterpret_cast<const uint32_t*>(p_dm) + pos);
                const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dm_u));
                dw = dmf.x; mw = dmf.y;
            }
            int v0[4], v1[4];
            q5_unpack_u4_qh<TY>(qs4, qh, v0, v1);
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const Q81Block* xb = x + size_t(m) * size_t(n_blk) + size_t(b);
                const int* qp = reinterpret_cast<const int*>(xb->qs);
                const int x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
                const int x4 = __ldg(qp + 4), x5 = __ldg(qp + 5), x6 = __ldg(qp + 6), x7 = __ldg(qp + 7);
                int sumi = 0;
                sumi = STRATA_DP4A(v0[0], x0, sumi); sumi = STRATA_DP4A(v0[1], x1, sumi);
                sumi = STRATA_DP4A(v0[2], x2, sumi); sumi = STRATA_DP4A(v0[3], x3, sumi);
                sumi = STRATA_DP4A(v1[0], x4, sumi); sumi = STRATA_DP4A(v1[1], x5, sumi);
                sumi = STRATA_DP4A(v1[2], x6, sumi); sumi = STRATA_DP4A(v1[3], x7, sumi);
                const float d8 = __low2float(__ldg(&xb->ds));
                if constexpr (TY == 6) {
                    acc[m] = fmaf(dw * d8, __int2float_rn(sumi), acc[m]);
                } else {
                    int sx = 0;
                    sx = STRATA_DP4A(0x01010101, x0, sx); sx = STRATA_DP4A(0x01010101, x1, sx);
                    sx = STRATA_DP4A(0x01010101, x2, sx); sx = STRATA_DP4A(0x01010101, x3, sx);
                    sx = STRATA_DP4A(0x01010101, x4, sx); sx = STRATA_DP4A(0x01010101, x5, sx);
                    sx = STRATA_DP4A(0x01010101, x6, sx); sx = STRATA_DP4A(0x01010101, x7, sx);
                    acc[m] += __int2float_rn(sumi) * (dw * d8) + __int2float_rn(sx) * (mw * d8);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
            if (lane == 0) y[size_t(m) * size_t(n_out) + row] = v;
        }
    }
}

template<int TY, bool PAIR>
void launch_dense_q5_soa(int soa, const void* w1, const void* w2, const Q81Block* x,
                         float* y1, float* y2, int n_in, int n_out1, int n_out2, int ncols, cudaStream_t st) {
    const auto* p1 = static_cast<const uint8_t*>(w1);
    const auto* p2 = static_cast<const uint8_t*>(w2);
    if (soa == 4) {
        const int t1 = n_out1 >> 5;
        const int t2 = PAIR ? (n_out2 >> 5) : 0;
        const unsigned grid = unsigned(t1 + t2);
        switch (ncols) {
            case 1: dense_q5_soa4_dp4a_kernel<TY, 1, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
            case 2: dense_q5_soa4_dp4a_kernel<TY, 2, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
            case 3: dense_q5_soa4_dp4a_kernel<TY, 3, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
            case 4: dense_q5_soa4_dp4a_kernel<TY, 4, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
            case 5: dense_q5_soa4_dp4a_kernel<TY, 5, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
            case 6: dense_q5_soa4_dp4a_kernel<TY, 6, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
            case 7: dense_q5_soa4_dp4a_kernel<TY, 7, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
            case 8: dense_q5_soa4_dp4a_kernel<TY, 8, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
            default: break;
        }
        return;
    }
    const int t1 = (n_out1 + 3) >> 2;
    const int t2 = PAIR ? ((n_out2 + 3) >> 2) : 0;
    const unsigned grid = unsigned(t1 + t2);
    switch (ncols) {
        case 1: dense_q5_soa3_dp4a_kernel<TY, 1, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 2: dense_q5_soa3_dp4a_kernel<TY, 2, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 3: dense_q5_soa3_dp4a_kernel<TY, 3, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 4: dense_q5_soa3_dp4a_kernel<TY, 4, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 5: dense_q5_soa3_dp4a_kernel<TY, 5, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 6: dense_q5_soa3_dp4a_kernel<TY, 6, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 7: dense_q5_soa3_dp4a_kernel<TY, 7, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        case 8: dense_q5_soa3_dp4a_kernel<TY, 8, PAIR><<<grid, 128, 0, st>>>(p1, p2, x, y1, y2, n_in, n_out1, n_out2, t1); break;
        default: break;
    }
}

}  // namespace

bool dense_q5_mmvq(int ty, const void* w_aos, const void* x_q8_1, float* y,
                   int n_in, int n_out, int ncols, void* stream, int soa) {
    if ((ty != 6 && ty != 7) || !w_aos || !x_q8_1 || !y ||
        n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || ncols < 1 || ncols > 8)
        return false;
    if (soa == 0 && !dense_q5_decode_fast_enabled()) return false;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (soa == 3 || soa == 4) {
        if (soa == 4 && (n_out & 31) != 0) return false;
        if (ty == 6) launch_dense_q5_soa<6, false>(soa, w_aos, nullptr, x, y, nullptr, n_in, n_out, 0, ncols, st);
        else         launch_dense_q5_soa<7, false>(soa, w_aos, nullptr, x, y, nullptr, n_in, n_out, 0, ncols, st);
        return true;
    }
    if (ty == 6) launch_dense_q5<6, false>(w_aos, nullptr, x, y, nullptr, n_in, n_out, 0, ncols, st);
    else         launch_dense_q5<7, false>(w_aos, nullptr, x, y, nullptr, n_in, n_out, 0, ncols, st);
    return true;
}

bool dense_q5_mmvq_pair(int ty, const void* w1_aos, const void* w2_aos, const void* x_q8_1,
                        float* y1, float* y2, int n_in, int n_out1, int n_out2,
                        int ncols, void* stream, int soa) {
    if ((ty != 6 && ty != 7) || !w1_aos || !w2_aos || !x_q8_1 || !y1 || !y2 ||
        n_in <= 0 || (n_in & 31) != 0 || n_out1 <= 0 || n_out2 <= 0 || ncols < 1 || ncols > 8)
        return false;
    if (soa == 0 && !dense_q5_decode_fast_enabled()) return false;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (soa == 3 || soa == 4) {
        if (soa == 4 && ((n_out1 & 31) != 0 || (n_out2 & 31) != 0)) return false;
        if (ty == 6) launch_dense_q5_soa<6, true>(soa, w1_aos, w2_aos, x, y1, y2, n_in, n_out1, n_out2, ncols, st);
        else         launch_dense_q5_soa<7, true>(soa, w1_aos, w2_aos, x, y1, y2, n_in, n_out1, n_out2, ncols, st);
        return true;
    }
    if (ty == 6) launch_dense_q5<6, true>(w1_aos, w2_aos, x, y1, y2, n_in, n_out1, n_out2, ncols, st);
    else         launch_dense_q5<7, true>(w1_aos, w2_aos, x, y1, y2, n_in, n_out1, n_out2, ncols, st);
    return true;
}

}  // namespace strata::kernels
