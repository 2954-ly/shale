// src/kernels/cuda/iq3_soa_moe.cu - Shale v0.3 Architecture 1+2:
//   1. GPU streaming Tile-Local Slice-First True SoA repack (0 B padding) for IQ3_S (21) & IQ3_XXS (18)
//   2. S=8 LPT Slice-Fused Persistent MoE Megakernel (<21,21>, <18,21>, <21,18>, <18,18>) with FP32 & 100% deterministic DET_INT32
//   3. Unfused SoA MmvqIds & MmvqSlots fallback kernels (for STRATA_MOE_PERSISTENT=0, mixed-family layers, and prompt tails)
// All kernels strictly satisfy STACK == 0 && LOCAL == 0 and SMEM <= 32 KiB on sm_75.
#include "strata/kernels/iq3_soa_moe.hpp"

#define STRATA_Q81_FASTMATH_DIV
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace strata::kernels {

bool iq3_soa_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IQ3_SOA");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool moe_persistent_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MOE_PERSISTENT");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool moe_det_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MOE_DET");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

namespace {

constexpr int kDModel  = 2048;
constexpr int kDFf     = 512;
constexpr int kDownOut = 2048;
constexpr int kNbGU    = kDModel / 256;  // 8
constexpr int kNbDown  = kDFf / 256;     // 2

struct alignas(4) Q81Blk {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Blk) == 36);

// ============================================================================
// Device Helpers: Zero-Branch SWAR & DP4A for IQ3_S (21) and IQ3_XXS (18)
// ============================================================================
__device__ __forceinline__ int soa_dp4a(int a, int b, int c) { return STRATA_DP4A(a, b, c); }

__device__ __forceinline__ uint32_t bfe_u32(uint32_t val, uint32_t pos, uint32_t len) {
#if !defined(__HIPCC__)
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(val), "r"(pos), "r"(len));
    return out;
#else
    return (val >> pos) & ((1u << len) - 1u);
#endif
}

// Branchless SWAR sign negation for 4 non-zero uint8 magnitudes packed in grid4.
// Both iq3s_grid[512] (bytes in {1,3,5,7,9,11,13,15}) and iq3xxs_grid[256] (bytes in {4..62}) contain
// ZERO 0x00 bytes, guaranteeing (grid4 ^ mask) + s_exp has strictly zero inter-byte carry!
__device__ __forceinline__ int swar_sign4(uint32_t grid4, uint32_t nib) {
    const uint32_t s_exp = (nib * 0x00204081u) & 0x01010101u;
    const uint32_t mask  = s_exp * 0xFFu;
    return (int) ((grid4 ^ mask) + s_exp);
}

// Pure-ALU parity expansion of ksigns_iq2xs[idx7] (exact for all 0..127: bit 7 = popc(idx7) & 1).
// Returns 8 sign bits: low nibble for first 4 weights, high nibble for second 4 weights.
__device__ __forceinline__ uint32_t iq3xxs_signs8(uint32_t idx7) {
    return idx7 | ((uint32_t) (__popc(idx7) & 1) << 7);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float swiglu_clamp_val(float g, float u, float limit) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    return (g / (1.0f + expf(-g))) * u;
}

// ---- IQ3_S (T=21) subblock dots ----
__device__ __forceinline__ int subblock_dp4a_iq3s_m1(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t* __restrict__ s_grid, const int (&xv)[8]) {
    int s = 0;
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu)        | ((qh8 << qsh)       & 0x100u)];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)  | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)  | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24)          | ((qh8 << (qsh - 3)) & 0x100u)];
        s = soa_dp4a(swar_sign4(g0, bfe_u32(sgn32, sh +  0, 4)), xv[base_j + 0], s);
        s = soa_dp4a(swar_sign4(g1, bfe_u32(sgn32, sh +  4, 4)), xv[base_j + 1], s);
        s = soa_dp4a(swar_sign4(g2, bfe_u32(sgn32, sh +  8, 4)), xv[base_j + 2], s);
        s = soa_dp4a(swar_sign4(g3, bfe_u32(sgn32, sh + 12, 4)), xv[base_j + 3], s);
    };
    step4(qs_lo, 0,  0, 8);
    step4(qs_hi, 4, 16, 4);
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq3s_gu_smem(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t* __restrict__ s_grid, const int* __restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu)        | ((qh8 << qsh)       & 0x100u)];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)  | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)  | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24)          | ((qh8 << (qsh - 3)) & 0x100u)];
        const int w0 = swar_sign4(g0, bfe_u32(sgn32, sh +  0, 4));
        const int w1 = swar_sign4(g1, bfe_u32(sgn32, sh +  4, 4));
        const int w2 = swar_sign4(g2, bfe_u32(sgn32, sh +  8, 4));
        const int w3 = swar_sign4(g3, bfe_u32(sgn32, sh + 12, 4));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step4(qs_lo, 0,  0, 8);
    step4(qs_hi, 4, 16, 4);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq3s_u4(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t* __restrict__ s_grid, const int4* __restrict__ s_xq4,
    int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int u4_off, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu)        | ((qh8 << qsh)       & 0x100u)];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)  | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)  | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24)          | ((qh8 << (qsh - 3)) & 0x100u)];
        const int w0 = swar_sign4(g0, bfe_u32(sgn32, sh +  0, 4));
        const int w1 = swar_sign4(g1, bfe_u32(sgn32, sh +  4, 4));
        const int w2 = swar_sign4(g2, bfe_u32(sgn32, sh +  8, 4));
        const int w3 = swar_sign4(g3, bfe_u32(sgn32, sh + 12, 4));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = soa_dp4a(w0, xv.x, sumi[t]);
            sumi[t] = soa_dp4a(w1, xv.y, sumi[t]);
            sumi[t] = soa_dp4a(w2, xv.z, sumi[t]);
            sumi[t] = soa_dp4a(w3, xv.w, sumi[t]);
        }
    };
    step4(qs_lo, 0,  0, 8);
    step4(qs_hi, 1, 16, 4);
}

// ---- IQ3_XXS (T=18) subblock dots (256-entry SMEM grid + pure-ALU parity signs) ----
__device__ __forceinline__ int subblock_dp4a_iq3xxs_m1(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t* __restrict__ s_grid, const int (&xv)[8]) {
    int s = 0;
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = iq3xxs_signs8(bfe_u32(aux32, sh7, 7));
        const uint32_t sg1 = iq3xxs_signs8(bfe_u32(aux32, sh7 + 7, 7));
        s = soa_dp4a(swar_sign4(g0, sg0 & 0xFu), xv[base_j + 0], s);
        s = soa_dp4a(swar_sign4(g1, sg0 >> 4),   xv[base_j + 1], s);
        s = soa_dp4a(swar_sign4(g2, sg1 & 0xFu), xv[base_j + 2], s);
        s = soa_dp4a(swar_sign4(g3, sg1 >> 4),   xv[base_j + 3], s);
    };
    step4(qs_lo, 0,  0);
    step4(qs_hi, 4, 14);
    return s;
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq3xxs_gu_smem(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t* __restrict__ s_grid, const int* __restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = iq3xxs_signs8(bfe_u32(aux32, sh7, 7));
        const uint32_t sg1 = iq3xxs_signs8(bfe_u32(aux32, sh7 + 7, 7));
        const int w0 = swar_sign4(g0, sg0 & 0xFu);
        const int w1 = swar_sign4(g1, sg0 >> 4);
        const int w2 = swar_sign4(g2, sg1 & 0xFu);
        const int w3 = swar_sign4(g3, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step4(qs_lo, 0,  0);
    step4(qs_hi, 4, 14);
}

template <int M>
__device__ __forceinline__ void subblock_dp4a_iq3xxs_u4(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t* __restrict__ s_grid, const int4* __restrict__ s_xq4,
    int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int u4_off, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[bfe_u32(qw,  8, 8)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = iq3xxs_signs8(bfe_u32(aux32, sh7, 7));
        const uint32_t sg1 = iq3xxs_signs8(bfe_u32(aux32, sh7 + 7, 7));
        const int w0 = swar_sign4(g0, sg0 & 0xFu);
        const int w1 = swar_sign4(g1, sg0 >> 4);
        const int w2 = swar_sign4(g2, sg1 & 0xFu);
        const int w3 = swar_sign4(g3, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = soa_dp4a(w0, xv.x, sumi[t]);
            sumi[t] = soa_dp4a(w1, xv.y, sumi[t]);
            sumi[t] = soa_dp4a(w2, xv.z, sumi[t]);
            sumi[t] = soa_dp4a(w3, xv.w, sumi[t]);
        }
    };
    step4(qs_lo, 0,  0);
    step4(qs_hi, 1, 14);
}

// ============================================================================
// 1. GPU Streaming Tile-Local SoA Repack Kernels (0 B padding, 0 B stack)
// ============================================================================
template <int T>
__global__ void __launch_bounds__(256) repack_gate_up_soa_kernel(
    const uint8_t* __restrict__ src_gate,
    const uint8_t* __restrict__ src_up,
    uint8_t* __restrict__ dst_base,
    size_t dst_stride,
    int n_experts) {
    static_assert(T == 21 || T == 18);
    constexpr size_t kBlkBytes = (T == 21) ? 110u : 98u;
    constexpr size_t kExpRowBytes = kNbGU * kBlkBytes;
    constexpr size_t kExpMatBytes = kDFf * kExpRowBytes;
    using TileT = typename std::conditional<T == 21, GateUpSoaTile16_IQ3S, GateUpSoaTile16_IQ3XXS>::type;

    // Grid: (64 tiles/expert, n_experts), Block: 256 threads (16 rows x 16 pairs -> 32 lanes per row, 2 elems/thread)
    const int tile_idx = (int) blockIdx.x;  // 0..63
    const int e = (int) blockIdx.y;
    if (e >= n_experts) return;

    const int s8    = tile_idx >> 3;        // 0..7
    const int in_s8 = tile_idx & 7;         // 0..3 Gate, 4..7 Up
    const bool is_up = (in_s8 >= 4);
    const int r0 = s8 * 64 + (in_s8 & 3) * 16;

    const uint8_t* src_mat = (is_up ? src_up : src_gate) + (size_t) e * kExpMatBytes;
    TileT* dst = reinterpret_cast<TileT*>(dst_base + (size_t) e * dst_stride) + tile_idx;

    const int tid = (int) threadIdx.x;  // 0..255
    // Each thread handles 2 (lr, lane) entries: idx = tid and tid + 256 out of 512 (16 rows x 32 lanes)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx  = tid + pass * 256;
        const int lr   = idx >> 5;       // 0..15
        const int lane = idx & 31;       // 0..31
        const int sb   = lane >> 2;      // 0..7 superblock
        const int pair = lane & 3;       // 0..3 pair of 32-weight subblocks
        const uint8_t* blk = src_mat + (size_t) (r0 + lr) * kExpRowBytes + (size_t) sb * kBlkBytes;

        // Copy 16 bytes of qs (2 subblocks x 8 B) -> uint4
        const uint8_t* qs_p = blk + 2 + pair * 16;
        uint32_t q0, q1, q2, q3;
        auto ld_u32_unaligned = [](const uint8_t* p) -> uint32_t {
            return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
        };
        q0 = ld_u32_unaligned(qs_p + 0);
        q1 = ld_u32_unaligned(qs_p + 4);
        q2 = ld_u32_unaligned(qs_p + 8);
        q3 = ld_u32_unaligned(qs_p + 12);
        reinterpret_cast<uint4*>(dst->qs)[idx] = make_uint4(q0, q1, q2, q3);

        if constexpr (T == 21) {
            const uint8_t* sg_p = blk + 74 + pair * 8;
            reinterpret_cast<uint2*>(dst->signs)[idx] = make_uint2(ld_u32_unaligned(sg_p), ld_u32_unaligned(sg_p + 4));
            const uint8_t* qh_p = blk + 66 + pair * 2;
            dst->qh[idx] = (uint16_t) qh_p[0] | ((uint16_t) qh_p[1] << 8);
            dst->scales[idx] = blk[106 + pair];
        } else {
            const uint8_t* ss_p = blk + 66 + pair * 8;
            reinterpret_cast<uint2*>(dst->ss)[idx] = make_uint2(ld_u32_unaligned(ss_p), ld_u32_unaligned(ss_p + 4));
        }
        if (pair == 0) {
            dst->d[lr * 8 + sb] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) repack_down_soa_kernel(
    const uint8_t* __restrict__ src_down,
    uint8_t* __restrict__ dst_base,
    size_t dst_stride,
    int n_experts) {
    static_assert(T == 21 || T == 18);
    constexpr size_t kBlkBytes = (T == 21) ? 110u : 98u;
    constexpr size_t kExpRowBytes = kNbDown * kBlkBytes;
    constexpr size_t kExpMatBytes = kDownOut * kExpRowBytes;
    using TileT = typename std::conditional<T == 21, DownSlice8Tile64_IQ3S, DownSlice8Tile64_IQ3XXS>::type;

    // Grid: (32 row-tiles of 64 rows, n_experts), Block: 256 threads (64 rows x 4 quarters)
    const int t64 = (int) blockIdx.x;  // 0..31
    const int e   = (int) blockIdx.y;
    if (e >= n_experts) return;

    const int tid = (int) threadIdx.x;
    const int lr  = tid & 63;          // 0..63
    const int q   = tid >> 6;          // 0..3 quarter within superblock
    const int row = t64 * 64 + lr;

    const uint8_t* src_mat = src_down + (size_t) e * kExpMatBytes;
    uint8_t* dst_exp = dst_base + (size_t) e * dst_stride;
    TileT* dst_slices = reinterpret_cast<TileT*>(dst_exp);
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst_slices + 8 * 32);

    auto ld_u32_unaligned = [](const uint8_t* p) -> uint32_t {
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };

#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        const uint8_t* blk = src_mat + (size_t) row * kExpRowBytes + (size_t) sb * kBlkBytes;
        const int s8 = sb * 4 + q;
        TileT& dst = dst_slices[s8 * 32 + t64];

        const uint8_t* qs_p = blk + 2 + q * 16;
        reinterpret_cast<uint4*>(dst.qs)[lr] = make_uint4(
            ld_u32_unaligned(qs_p + 0), ld_u32_unaligned(qs_p + 4),
            ld_u32_unaligned(qs_p + 8), ld_u32_unaligned(qs_p + 12));

        if constexpr (T == 21) {
            const uint8_t* sg_p = blk + 74 + q * 8;
            reinterpret_cast<uint2*>(dst.signs)[lr] = make_uint2(ld_u32_unaligned(sg_p), ld_u32_unaligned(sg_p + 4));
            const uint8_t* qh_p = blk + 66 + q * 2;
            dst.qh[lr] = (uint16_t) qh_p[0] | ((uint16_t) qh_p[1] << 8);
            dst.scales[lr] = blk[106 + q];
        } else {
            const uint8_t* ss_p = blk + 66 + q * 8;
            reinterpret_cast<uint2*>(dst.ss)[lr] = make_uint2(ld_u32_unaligned(ss_p), ld_u32_unaligned(ss_p + 4));
        }
        if (q == 0) {
            dst_d[sb * kDownOut + row] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        }
    }
}

// ============================================================================
// 2. S=8 LPT Slice-Fused Persistent MoE Megakernel (<GU_T, DN_T, DET_INT32>)
//    - 77..80 regs, 11.6..13.6 KiB SMEM (<= 32 KiB, carveout=100 -> 64 KiB), 0 B STACK, 0 B LOCAL!
//    - Codebook loaded ONCE per CTA!
//    - h_q8 locked strictly in SMEM (zero global intermediate writes/reads!)
//    - Slice-rotated Phase-2 iteration kills 8-way L2 atomic lockstep!
// ============================================================================
template <int GU_T, int DN_T, bool DET_INT32>
__global__ void __launch_bounds__(128, 6) persistent_slice_fused_moe_s8_kernel(
    const void* const* __restrict__ table,
    size_t down_offset,
    const MoeLptGroups* __restrict__ grp,
    const float* __restrict__ wts,
    const Q81Blk* __restrict__ x_tok,
    float clamp_limit,
    int n_used,
    float* __restrict__ out_f32,
    int32_t* __restrict__ out_i32) {
    static_assert((GU_T == 21 || GU_T == 18) && (DN_T == 21 || DN_T == 18));
    constexpr bool kHasS   = (GU_T == 21 || DN_T == 21);
    constexpr bool kHasXXS = (GU_T == 18 || DN_T == 18);
    constexpr int  kGridS  = kHasS   ? 512 : 1;
    constexpr int  kGridX  = kHasXXS ? 256 : 1;
    constexpr int  kSliceSb = 2;  // S = 8 -> 64 rows = 2 subblocks of 32

    using GuTileT = typename std::conditional<GU_T == 21, GateUpSoaTile16_IQ3S, GateUpSoaTile16_IQ3XXS>::type;
    using DnTileT = typename std::conditional<DN_T == 21, DownSlice8Tile64_IQ3S, DownSlice8Tile64_IQ3XXS>::type;

    // SMEM: 11.6 KiB (XXS+XXS) / 12.6 KiB (S+S) / 13.6 KiB (mixed S+XXS) <= 32 KiB!
    __shared__ uint32_t s_grid_s[kGridS];
    __shared__ uint32_t s_grid_x[kGridX];
    __shared__ int      s_xq[4 * 512];                   // 8,192 B bank-free x for m=2..4
    __shared__ float    s_dx[4 * 64];                    // 1,024 B
    __shared__ float    s_h_buf[4][kSliceSb][32];        // 1,024 B
    __shared__ alignas(16) int4 s_hq4[4 * kSliceSb * 2]; //   256 B (locked-in-SMEM h_q8!)
    __shared__ float    s_hd[4 * kSliceSb];              //    32 B
    __shared__ int      s_task;

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    // Stage codebook(s) ONCE per persistent CTA!
    if constexpr (kHasS) {
        reinterpret_cast<uint4*>(s_grid_s)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3s_grid) + tid);
    }
    if constexpr (kHasXXS) {
        if (tid < 64) {
            reinterpret_cast<uint4*>(s_grid_x)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3xxs_grid) + tid);
        }
    }
    __syncthreads();

    const uint32_t* s_gu_grid = (GU_T == 21) ? s_grid_s : s_grid_x;
    const uint32_t* s_dn_grid = (DN_T == 21) ? s_grid_s : s_grid_x;

    const int U = grp->count;
    const int total_tasks = U * 8;
    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;

    auto quant_to_hq4 = [&](int t, int sb_loc) {
        const float h = s_h_buf[t][sb_loc][lane];
        const float amax = warp_max(fabsf(h));
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qi = q8_1_quant(h, d, amax);
        const uint32_t qb  = (uint32_t) qi & 0xFFu;
        const uint32_t b_1 = __shfl_down_sync(0xffffffffu, qb, 1);
        const uint32_t b_2 = __shfl_down_sync(0xffffffffu, qb, 2);
        const uint32_t b_3 = __shfl_down_sync(0xffffffffu, qb, 3);
        const int packed = (int) (qb | (b_1 << 8) | (b_2 << 16) | (b_3 << 24));
        if ((lane & 3) == 0) {
            reinterpret_cast<int*>(s_hq4)[(t * kSliceSb + sb_loc) * 8 + (lane >> 2)] = packed;
        }
        if (lane == 0) s_hd[t * kSliceSb + sb_loc] = __half2float(__float2half(d));
    };

    // Helper: compute one row dot for Gate or Up tile (m==1 register x)
    auto gu_row_m1 = [&](const GuTileT* T, int lr, const int (&rx0)[8], const int (&rx1)[8], float rdx0, float rdx1) -> float {
        const uint4    qv = __ldcs(reinterpret_cast<const uint4*>(T->qs) + lr * 32 + lane);
        const uint16_t dv = (lane < 8) ? __ldcs(T->d + lr * 8 + lane) : 0;
        const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
        if constexpr (GU_T == 21) {
            const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(T->signs) + lr * 32 + lane);
            const uint16_t qh = __ldcs(T->qh     + lr * 32 + lane);
            const uint8_t  sc = __ldcs(T->scales + lr * 32 + lane);
            const int s0 = subblock_dp4a_iq3s_m1(qv.x, qv.y, sv.x, qh & 0xFFu, s_gu_grid, rx0);
            const int s1 = subblock_dp4a_iq3s_m1(qv.z, qv.w, sv.y, qh >> 8,    s_gu_grid, rx1);
            return warp_sum(d_sb * ((float)(1 + 2 * (int)(sc & 0xFu)) * rdx0 * (float) s0 +
                                    (float)(1 + 2 * (int)(sc >> 4))   * rdx1 * (float) s1));
        } else {
            const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(T->ss) + lr * 32 + lane);
            const int s0 = subblock_dp4a_iq3xxs_m1(qv.x, qv.y, sv.x, s_gu_grid, rx0);
            const int s1 = subblock_dp4a_iq3xxs_m1(qv.z, qv.w, sv.y, s_gu_grid, rx1);
            return warp_sum(d_sb * 0.25f * ((float)(1 + 2 * (int)(sv.x >> 28)) * rdx0 * (float) s0 +
                                            (float)(1 + 2 * (int)(sv.y >> 28)) * rdx1 * (float) s1));
        }
    };

    int* work_ctr_ptr = const_cast<int*>(&grp->work_ctr);

    while (true) {
        if (tid == 0) s_task = atomicAdd(work_ctr_ptr, 1);
        __syncthreads();
        const int task = s_task;
        if (task >= total_tasks) break;

        const int g_idx = task >> 3;
        const int sl    = task & 7;
        const int cur_e = grp->expert[g_idx];
        const int cur_m = (int) grp->n[g_idx];

        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(table[cur_e]);
        const GuTileT* gu_tiles = reinterpret_cast<const GuTileT*>(exp_base);
        const DnTileT* dn_base  = reinterpret_cast<const DnTileT*>(exp_base + down_offset) + sl * 32;
        const uint16_t* dn_d_all = reinterpret_cast<const uint16_t*>(reinterpret_cast<const DnTileT*>(exp_base + down_offset) + 8 * 32);
        const uint16_t* d_ptr   = dn_d_all + (sl >> 2) * kDownOut;
        const int it_shift = sl * 2;

        auto run_slice = [&](auto m_tag) {
            constexpr int M_TOK = decltype(m_tag)::value;
            const int active_m = (M_TOK == 4) ? cur_m : M_TOK;
            if constexpr (M_TOK == 1) {
                const int slot0 = (int) grp->slot[g_idx][0];
                const int tok0  = slot0 / n_used;
                const Q81Blk* xe = x_tok + (size_t) tok0 * 64u;
                const float rdx0 = __low2float(__ldg(&xe[b0].ds));
                const float rdx1 = __low2float(__ldg(&xe[b1].ds));
                int rx0[8], rx1[8];
                const int* p0 = reinterpret_cast<const int*>(xe[b0].qs);
                const int* p1 = reinterpret_cast<const int*>(xe[b1].qs);
#pragma unroll
                for (int j = 0; j < 8; ++j) { rx0[j] = __ldg(p0 + j); rx1[j] = __ldg(p1 + j); }

                const GuTileT* Tg = gu_tiles + sl * 8 + warp;
                const GuTileT* Tu = Tg + 4;
#pragma unroll 1
                for (int lr = 0; lr < 16; ++lr) {
                    float gval, uval;
                    if constexpr (GU_T == 21) {
                        // Paired Tg + Tu loads for automatic ptxas LDG/DP4A overlap!
                        const uint4    qvg = __ldcs(reinterpret_cast<const uint4*>(Tg->qs) + lr * 32 + lane);
                        const uint2    svg = __ldcs(reinterpret_cast<const uint2*>(Tg->signs) + lr * 32 + lane);
                        const uint16_t qhg = __ldcs(Tg->qh     + lr * 32 + lane);
                        const uint8_t  scg = __ldcs(Tg->scales + lr * 32 + lane);
                        const uint16_t dvg = (lane < 8) ? __ldcs(Tg->d + lr * 8 + lane) : 0;

                        const uint4    qvu = __ldcs(reinterpret_cast<const uint4*>(Tu->qs) + lr * 32 + lane);
                        const uint2    svu = __ldcs(reinterpret_cast<const uint2*>(Tu->signs) + lr * 32 + lane);
                        const uint16_t qhu = __ldcs(Tu->qh     + lr * 32 + lane);
                        const uint8_t  scu = __ldcs(Tu->scales + lr * 32 + lane);
                        const uint16_t dvu = (lane < 8) ? __ldcs(Tu->d + lr * 8 + lane) : 0;

                        const float dg = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dvg, sb)));
                        const int sg0 = subblock_dp4a_iq3s_m1(qvg.x, qvg.y, svg.x, qhg & 0xFFu, s_gu_grid, rx0);
                        const int sg1 = subblock_dp4a_iq3s_m1(qvg.z, qvg.w, svg.y, qhg >> 8,    s_gu_grid, rx1);
                        gval = warp_sum(dg * ((float)(1 + 2 * (int)(scg & 0xFu)) * rdx0 * (float) sg0 +
                                              (float)(1 + 2 * (int)(scg >> 4))   * rdx1 * (float) sg1));

                        const float du = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dvu, sb)));
                        const int su0 = subblock_dp4a_iq3s_m1(qvu.x, qvu.y, svu.x, qhu & 0xFFu, s_gu_grid, rx0);
                        const int su1 = subblock_dp4a_iq3s_m1(qvu.z, qvu.w, svu.y, qhu >> 8,    s_gu_grid, rx1);
                        uval = warp_sum(du * ((float)(1 + 2 * (int)(scu & 0xFu)) * rdx0 * (float) su0 +
                                              (float)(1 + 2 * (int)(scu >> 4))   * rdx1 * (float) su1));
                    } else {
                        const uint4    qvg = __ldcs(reinterpret_cast<const uint4*>(Tg->qs) + lr * 32 + lane);
                        const uint2    svg = __ldcs(reinterpret_cast<const uint2*>(Tg->ss) + lr * 32 + lane);
                        const uint16_t dvg = (lane < 8) ? __ldcs(Tg->d + lr * 8 + lane) : 0;

                        const uint4    qvu = __ldcs(reinterpret_cast<const uint4*>(Tu->qs) + lr * 32 + lane);
                        const uint2    svu = __ldcs(reinterpret_cast<const uint2*>(Tu->ss) + lr * 32 + lane);
                        const uint16_t dvu = (lane < 8) ? __ldcs(Tu->d + lr * 8 + lane) : 0;

                        const float dg = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dvg, sb)));
                        const int sg0 = subblock_dp4a_iq3xxs_m1(qvg.x, qvg.y, svg.x, s_gu_grid, rx0);
                        const int sg1 = subblock_dp4a_iq3xxs_m1(qvg.z, qvg.w, svg.y, s_gu_grid, rx1);
                        gval = warp_sum(dg * 0.25f * ((float)(1 + 2 * (int)(svg.x >> 28)) * rdx0 * (float) sg0 +
                                                      (float)(1 + 2 * (int)(svg.y >> 28)) * rdx1 * (float) sg1));

                        const float du = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dvu, sb)));
                        const int su0 = subblock_dp4a_iq3xxs_m1(qvu.x, qvu.y, svu.x, s_gu_grid, rx0);
                        const int su1 = subblock_dp4a_iq3xxs_m1(qvu.z, qvu.w, svu.y, s_gu_grid, rx1);
                        uval = warp_sum(du * 0.25f * ((float)(1 + 2 * (int)(svu.x >> 28)) * rdx0 * (float) su0 +
                                                      (float)(1 + 2 * (int)(svu.y >> 28)) * rdx1 * (float) su1));
                    }
                    if (lane == 0) {
                        s_h_buf[0][warp >> 1][(warp & 1) * 16 + lr] = swiglu_clamp_val(gval, uval, clamp_limit);
                    }
                }
            } else {
                for (int idx = tid; idx < active_m * 64; idx += 128) {
                    const int t = idx >> 6;
                    const int b = idx & 63;
                    const int l = b >> 1;
                    const int h = b & 1;
                    const int tok_t = (int) grp->slot[g_idx][t] / n_used;
                    const Q81Blk& blk = x_tok[(size_t) tok_t * 64u + b];
                    s_dx[idx] = __low2float(__ldg(&blk.ds));
                    const int* p = reinterpret_cast<const int*>(blk.qs);
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_xq[(t * 2 + h) * 256 + j * 32 + l] = __ldg(p + j);
                }
                __syncthreads();

                const GuTileT* Tg = gu_tiles + sl * 8 + warp;
                const GuTileT* Tu = Tg + 4;
                auto do_gu_pass = [&](const GuTileT* T, int lr, bool is_up) {
                    const uint4    qv = __ldcs(reinterpret_cast<const uint4*>(T->qs) + lr * 32 + lane);
                    const uint16_t dv = (lane < 8) ? __ldcs(T->d + lr * 8 + lane) : 0;
                    const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
                    float dw0, dw1;
                    int s0[M_TOK] = {}, s1[M_TOK] = {};
                    if constexpr (GU_T == 21) {
                        const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(T->signs) + lr * 32 + lane);
                        const uint16_t qh = __ldcs(T->qh     + lr * 32 + lane);
                        const uint8_t  sc = __ldcs(T->scales + lr * 32 + lane);
                        dw0 = d_sb * (float)(1 + 2 * (int)(sc & 0xFu));
                        dw1 = d_sb * (float)(1 + 2 * (int)(sc >> 4));
                        subblock_dp4a_iq3s_gu_smem<M_TOK>(qv.x, qv.y, sv.x, qh & 0xFFu, s_gu_grid, s_xq, lane, s0);
                        subblock_dp4a_iq3s_gu_smem<M_TOK>(qv.z, qv.w, sv.y, qh >> 8,    s_gu_grid, s_xq + 256, lane, s1);
                    } else {
                        const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(T->ss) + lr * 32 + lane);
                        dw0 = d_sb * 0.25f * (float)(1 + 2 * (int)(sv.x >> 28));
                        dw1 = d_sb * 0.25f * (float)(1 + 2 * (int)(sv.y >> 28));
                        subblock_dp4a_iq3xxs_gu_smem<M_TOK>(qv.x, qv.y, sv.x, s_gu_grid, s_xq, lane, s0);
                        subblock_dp4a_iq3xxs_gu_smem<M_TOK>(qv.z, qv.w, sv.y, s_gu_grid, s_xq + 256, lane, s1);
                    }
#pragma unroll
                    for (int t = 0; t < M_TOK; ++t) {
                        if (M_TOK < 4 || t < active_m) {
                            const float val = warp_sum(dw0 * s_dx[t * 64 + b0] * (float) s0[t] +
                                                       dw1 * s_dx[t * 64 + b1] * (float) s1[t]);
                            if (lane == 0) {
                                float& dst_h = s_h_buf[t][warp >> 1][(warp & 1) * 16 + lr];
                                dst_h = is_up ? swiglu_clamp_val(dst_h, val, clamp_limit) : val;
                            }
                        }
                    }
                };
#pragma unroll 1
                for (int lr = 0; lr < 16; ++lr) {
                    do_gu_pass(Tg, lr, false);
                    do_gu_pass(Tu, lr, true);
                }
            }

            // Phase 1b: In-SMEM Q8_1 quantization (h_q8 stays in SMEM!)
            __syncthreads();
            if (warp < 2) {
#pragma unroll
                for (int t = 0; t < M_TOK; ++t) {
                    if (M_TOK < 4 || t < active_m) quant_to_hq4(t, warp);
                }
            }
            __syncthreads();

            // Phase 2: Down slice -> weighted atomicAdd directly to L2-resident out (slice-rotated!)
            int   tok_r[M_TOK];
            float rw_r[M_TOK];
#pragma unroll
            for (int t = 0; t < M_TOK; ++t) {
                if (M_TOK < 4 || t < active_m) {
                    const int slot_t = (int) grp->slot[g_idx][t];
                    tok_r[t] = slot_t / n_used;
                    rw_r[t]  = wts[slot_t];
                } else {
                    tok_r[t] = 0;
                    rw_r[t]  = 0.f;
                }
            }

            const int lr64 = (warp & 1) * 32 + lane;
            const int w_hi = warp >> 1;

            if constexpr (M_TOK == 1) {
                // Branchless 2-stage software pipeline across it_raw = 0..14 + epilogue 15!
                int it0   = it_shift & 15;
                int t64_0 = it0 * 2 + w_hi;
                int row_0 = t64_0 * 64 + lr64;
                uint16_t dv_cur = __ldcs(d_ptr + row_0);
                uint4    qv_cur = __ldcs(reinterpret_cast<const uint4*>(dn_base[t64_0].qs) + lr64);
                uint2    sv_cur;
                uint16_t qh_cur = 0;
                uint8_t  sc_cur = 0;
                if constexpr (DN_T == 21) {
                    sv_cur = __ldcs(reinterpret_cast<const uint2*>(dn_base[t64_0].signs) + lr64);
                    qh_cur = __ldcs(dn_base[t64_0].qh     + lr64);
                    sc_cur = __ldcs(dn_base[t64_0].scales + lr64);
                } else {
                    sv_cur = __ldcs(reinterpret_cast<const uint2*>(dn_base[t64_0].ss) + lr64);
                }

                auto emit_dn = [&](int row_out, uint16_t dv, uint4 qv, uint2 sv, uint16_t qh, uint8_t sc) {
                    const float d_sb = __half2float(__ushort_as_half(dv));
                    int s0[1] = {0}, s1[1] = {0};
                    float dw0, dw1;
                    if constexpr (DN_T == 21) {
                        dw0 = d_sb * (float) (1 + 2 * (int) (sc & 0xFu));
                        dw1 = d_sb * (float) (1 + 2 * (int) (sc >> 4));
                        subblock_dp4a_iq3s_u4<1>(qv.x, qv.y, sv.x, qh & 0xFFu, s_dn_grid, s_hq4, 0, kSliceSb * 2, s0);
                        subblock_dp4a_iq3s_u4<1>(qv.z, qv.w, sv.y, qh >> 8,    s_dn_grid, s_hq4, 1, kSliceSb * 2, s1);
                    } else {
                        dw0 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.x >> 28));
                        dw1 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.y >> 28));
                        subblock_dp4a_iq3xxs_u4<1>(qv.x, qv.y, sv.x, s_dn_grid, s_hq4, 0, kSliceSb * 2, s0);
                        subblock_dp4a_iq3xxs_u4<1>(qv.z, qv.w, sv.y, s_dn_grid, s_hq4, 1, kSliceSb * 2, s1);
                    }
                    const float val = rw_r[0] * (dw0 * s_hd[0] * (float) s0[0] + dw1 * s_hd[1] * (float) s1[0]);
                    if constexpr (DET_INT32) atomicAdd(out_i32 + (size_t) tok_r[0] * kDownOut + row_out, __float2int_rn(val * kMoeDetFixScale));
                    else                     atomicAdd(out_f32 + (size_t) tok_r[0] * kDownOut + row_out, val);
                };

#pragma unroll 1
                for (int it_raw = 0; it_raw < 15; ++it_raw) {
                    const int it1   = (it_raw + 1 + it_shift) & 15;
                    const int t64_1 = it1 * 2 + w_hi;
                    const int row_1 = t64_1 * 64 + lr64;
                    const uint16_t dv_nxt = __ldcs(d_ptr + row_1);
                    const uint4    qv_nxt = __ldcs(reinterpret_cast<const uint4*>(dn_base[t64_1].qs) + lr64);
                    uint2 sv_nxt; uint16_t qh_nxt = 0; uint8_t sc_nxt = 0;
                    if constexpr (DN_T == 21) {
                        sv_nxt = __ldcs(reinterpret_cast<const uint2*>(dn_base[t64_1].signs) + lr64);
                        qh_nxt = __ldcs(dn_base[t64_1].qh     + lr64);
                        sc_nxt = __ldcs(dn_base[t64_1].scales + lr64);
                    } else {
                        sv_nxt = __ldcs(reinterpret_cast<const uint2*>(dn_base[t64_1].ss) + lr64);
                    }
                    emit_dn(row_0, dv_cur, qv_cur, sv_cur, qh_cur, sc_cur);
                    row_0 = row_1; dv_cur = dv_nxt; qv_cur = qv_nxt; sv_cur = sv_nxt; qh_cur = qh_nxt; sc_cur = sc_nxt;
                }
                emit_dn(row_0, dv_cur, qv_cur, sv_cur, qh_cur, sc_cur);
            } else {
#pragma unroll 1
                for (int it_raw = 0; it_raw < 16; ++it_raw) {
                    const int it   = (it_raw + it_shift) & 15;
                    const int t64  = it * 2 + w_hi;
                    const int row  = t64 * 64 + lr64;
                    const float d_sb = __half2float(__ushort_as_half(__ldcs(d_ptr + row)));
                    const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(dn_base[t64].qs) + lr64);
                    int s0[M_TOK] = {}, s1[M_TOK] = {};
                    float dw0, dw1;
                    if constexpr (DN_T == 21) {
                        const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(dn_base[t64].signs) + lr64);
                        const uint16_t qh = __ldcs(dn_base[t64].qh     + lr64);
                        const uint8_t  sc = __ldcs(dn_base[t64].scales + lr64);
                        dw0 = d_sb * (float) (1 + 2 * (int) (sc & 0xFu));
                        dw1 = d_sb * (float) (1 + 2 * (int) (sc >> 4));
                        subblock_dp4a_iq3s_u4<M_TOK>(qv.x, qv.y, sv.x, qh & 0xFFu, s_dn_grid, s_hq4, 0, kSliceSb * 2, s0);
                        subblock_dp4a_iq3s_u4<M_TOK>(qv.z, qv.w, sv.y, qh >> 8,    s_dn_grid, s_hq4, 1, kSliceSb * 2, s1);
                    } else {
                        const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(dn_base[t64].ss) + lr64);
                        dw0 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.x >> 28));
                        dw1 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.y >> 28));
                        subblock_dp4a_iq3xxs_u4<M_TOK>(qv.x, qv.y, sv.x, s_dn_grid, s_hq4, 0, kSliceSb * 2, s0);
                        subblock_dp4a_iq3xxs_u4<M_TOK>(qv.z, qv.w, sv.y, s_dn_grid, s_hq4, 1, kSliceSb * 2, s1);
                    }
#pragma unroll
                    for (int t = 0; t < M_TOK; ++t) {
                        if (M_TOK < 4 || t < active_m) {
                            const float acc = dw0 * s_hd[t * kSliceSb + 0] * (float) s0[t] +
                                              dw1 * s_hd[t * kSliceSb + 1] * (float) s1[t];
                            const float val = rw_r[t] * acc;
                            if constexpr (DET_INT32) atomicAdd(out_i32 + (size_t) tok_r[t] * kDownOut + row, __float2int_rn(val * kMoeDetFixScale));
                            else                     atomicAdd(out_f32 + (size_t) tok_r[t] * kDownOut + row, val);
                        }
                    }
                }
            }
            __syncthreads();
        };

        (void) gu_row_m1;
        if      (cur_m == 1) run_slice(std::integral_constant<int, 1>{});
        else if (cur_m == 2) run_slice(std::integral_constant<int, 2>{});
        else                 run_slice(std::integral_constant<int, 4>{});
    }
}

// ============================================================================
// 3. Unfused Tile-Local SoA MmvqIds Kernels (for STRATA_MOE_PERSISTENT=0 & mixed-family layers)
//    All kernels 0 B STACK, 0 B LOCAL, <= 12 KiB SMEM!
// ============================================================================
template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_ids_gate_up_kernel(MmvqIds ids, int rr) {
    static_assert(T == 21 || T == 18);
    using TileT = typename std::conditional<T == 21, GateUpSoaTile16_IQ3S, GateUpSoaTile16_IQ3XXS>::type;
    constexpr int kGridN = (T == 21) ? 512 : 256;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ int      s_xq[4 * 512];   // 8 KiB
    __shared__ float    s_dx[4 * 64];    // 1 KiB

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    if constexpr (T == 21) {
        reinterpret_cast<uint4*>(s_grid)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3s_grid) + tid);
    } else if (tid < 64) {
        reinterpret_cast<uint4*>(s_grid)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3xxs_grid) + tid);
    }
    __syncthreads();

    const MoeLptGroups* grp = reinterpret_cast<const MoeLptGroups*>(ids.group_buf);
    const int U = grp ? grp->count : rr;
    const int total_tiles = U * 64;
    const int t_begin = (int) (((int64_t) blockIdx.x * total_tiles) / gridDim.x);
    const int t_end   = (int) (((int64_t) (blockIdx.x + 1) * total_tiles) / gridDim.x);
    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;

    int prev_g = -1, cur_m = 0, cur_e = 0;
    int rx0[8], rx1[8];
    float rdx0 = 0.f, rdx1 = 0.f;

    for (int ti = t_begin; ti < t_end; ++ti) {
        const int g_idx = ti >> 6;
        const int loc_t = ti & 63;
        const int s8    = loc_t >> 3;
        const int in_s8 = loc_t & 7;
        const bool is_up = (in_s8 >= 4);
        const int row_base = (is_up ? kDFf : 0) + s8 * 64 + (in_s8 & 3) * 16;

        if (g_idx != prev_g) {
            prev_g = g_idx;
            cur_e = grp ? grp->expert[g_idx] : ids.ids[g_idx];
            cur_m = grp ? (int) grp->n[g_idx] : 1;
            if (cur_m == 1) {
                const int slot0 = grp ? (int) grp->slot[g_idx][0] : g_idx;
                const int x_idx = slot0 / ids.x_every;
                const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                    reinterpret_cast<const uint8_t*>(ids.x) + (size_t) x_idx * ids.x_stride);
                rdx0 = __low2float(__ldg(&xe[b0].ds));
                rdx1 = __low2float(__ldg(&xe[b1].ds));
                const int* p0 = reinterpret_cast<const int*>(xe[b0].qs);
                const int* p1 = reinterpret_cast<const int*>(xe[b1].qs);
#pragma unroll
                for (int j = 0; j < 8; ++j) { rx0[j] = __ldg(p0 + j); rx1[j] = __ldg(p1 + j); }
            }
        }

        const TileT* Tile = reinterpret_cast<const TileT*>(
            reinterpret_cast<const uint8_t*>(ids.table[cur_e]) + ids.offset) + loc_t;

        if (cur_m == 1) {
            const int slot0 = grp ? (int) grp->slot[g_idx][0] : g_idx;
            float* y_dst = ids.y + (size_t) slot0 * ids.y_stride + row_base;
#pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int lr = it * 4 + warp;
                const uint4    qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr * 32 + lane);
                const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
                const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
                float acc;
                if constexpr (T == 21) {
                    const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + lr * 32 + lane);
                    const uint16_t qh = __ldcs(Tile->qh     + lr * 32 + lane);
                    const uint8_t  sc = __ldcs(Tile->scales + lr * 32 + lane);
                    const int s0 = subblock_dp4a_iq3s_m1(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, rx0);
                    const int s1 = subblock_dp4a_iq3s_m1(qv.z, qv.w, sv.y, qh >> 8,    s_grid, rx1);
                    acc = warp_sum(d_sb * ((float)(1 + 2 * (int)(sc & 0xFu)) * rdx0 * (float) s0 +
                                           (float)(1 + 2 * (int)(sc >> 4))   * rdx1 * (float) s1));
                } else {
                    const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(Tile->ss) + lr * 32 + lane);
                    const int s0 = subblock_dp4a_iq3xxs_m1(qv.x, qv.y, sv.x, s_grid, rx0);
                    const int s1 = subblock_dp4a_iq3xxs_m1(qv.z, qv.w, sv.y, s_grid, rx1);
                    acc = warp_sum(d_sb * 0.25f * ((float)(1 + 2 * (int)(sv.x >> 28)) * rdx0 * (float) s0 +
                                                   (float)(1 + 2 * (int)(sv.y >> 28)) * rdx1 * (float) s1));
                }
                if (lane == 0) y_dst[lr] = acc;
            }
        } else {
            // Process cur_m (up to 8 if un-LPT grouped!) in chunks of <= 4
            for (int t0 = 0; t0 < cur_m; t0 += 4) {
                const int n_loc = min(4, cur_m - t0);
                __syncthreads();
                for (int idx = tid; idx < n_loc * 64; idx += 128) {
                    const int t = idx >> 6;
                    const int b = idx & 63;
                    const int l = b >> 1;
                    const int h = b & 1;
                    const int slot_t = (int) grp->slot[g_idx][t0 + t];
                    const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                        reinterpret_cast<const uint8_t*>(ids.x) + (size_t) (slot_t / ids.x_every) * ids.x_stride);
                    s_dx[idx] = __low2float(__ldg(&xe[b].ds));
                    const int* p = reinterpret_cast<const int*>(xe[b].qs);
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_xq[(t * 2 + h) * 256 + j * 32 + l] = __ldg(p + j);
                }
                __syncthreads();
#pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const int lr = it * 4 + warp;
                    const uint4    qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr * 32 + lane);
                    const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
                    const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
                    float dw0, dw1;
                    int s0[4] = {}, s1[4] = {};
                    if constexpr (T == 21) {
                        const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + lr * 32 + lane);
                        const uint16_t qh = __ldcs(Tile->qh     + lr * 32 + lane);
                        const uint8_t  sc = __ldcs(Tile->scales + lr * 32 + lane);
                        dw0 = d_sb * (float)(1 + 2 * (int)(sc & 0xFu));
                        dw1 = d_sb * (float)(1 + 2 * (int)(sc >> 4));
                        subblock_dp4a_iq3s_gu_smem<4>(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, s_xq, lane, s0);
                        subblock_dp4a_iq3s_gu_smem<4>(qv.z, qv.w, sv.y, qh >> 8,    s_grid, s_xq + 256, lane, s1);
                    } else {
                        const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(Tile->ss) + lr * 32 + lane);
                        dw0 = d_sb * 0.25f * (float)(1 + 2 * (int)(sv.x >> 28));
                        dw1 = d_sb * 0.25f * (float)(1 + 2 * (int)(sv.y >> 28));
                        subblock_dp4a_iq3xxs_gu_smem<4>(qv.x, qv.y, sv.x, s_grid, s_xq, lane, s0);
                        subblock_dp4a_iq3xxs_gu_smem<4>(qv.z, qv.w, sv.y, s_grid, s_xq + 256, lane, s1);
                    }
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n_loc) {
                            const float acc = warp_sum(dw0 * s_dx[t * 64 + b0] * (float) s0[t] +
                                                       dw1 * s_dx[t * 64 + b1] * (float) s1[t]);
                            if (lane == 0) {
                                const int slot_t = (int) grp->slot[g_idx][t0 + t];
                                ids.y[(size_t) slot_t * ids.y_stride + row_base + lr] = acc;
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_ids_down_kernel(MmvqIds ids, int rr) {
    static_assert(T == 21 || T == 18);
    using TileT = typename std::conditional<T == 21, DownSlice8Tile64_IQ3S, DownSlice8Tile64_IQ3XXS>::type;
    constexpr int kGridN = (T == 21) ? 512 : 256;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ alignas(16) int4 s_xq4[4 * 16 * 2];  // 2 KiB
    __shared__ float            s_dx[4 * 16];       // 256 B

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    if constexpr (T == 21) {
        reinterpret_cast<uint4*>(s_grid)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3s_grid) + tid);
    } else if (tid < 64) {
        reinterpret_cast<uint4*>(s_grid)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3xxs_grid) + tid);
    }
    __syncthreads();

    const MoeLptGroups* grp = reinterpret_cast<const MoeLptGroups*>(ids.group_buf);
    const int U = grp ? grp->count : rr;
    const int total_chunks = U * 16;  // 16 chunks of 128 rows = 2048 rows
    const int c_begin = (int) (((int64_t) blockIdx.x * total_chunks) / gridDim.x);
    const int c_end   = (int) (((int64_t) (blockIdx.x + 1) * total_chunks) / gridDim.x);

    int prev_g = -1, cur_e = 0, cur_m = 0;
    for (int ch = c_begin; ch < c_end; ++ch) {
        const int g_idx = ch >> 4;
        const int t64   = (ch & 15) * 2 + (warp >> 1);
        const int lr64  = (warp & 1) * 32 + lane;
        const int row   = t64 * 64 + lr64;

        if (g_idx != prev_g) {
            prev_g = g_idx;
            cur_e = grp ? grp->expert[g_idx] : ids.ids[g_idx];
            cur_m = grp ? (int) grp->n[g_idx] : 1;
            if (cur_m <= 4) {
                __syncthreads();
                for (int idx = tid; idx < cur_m * 16; idx += 128) {
                    const int t = idx >> 4;
                    const int b = idx & 15;
                    const int slot_t = grp ? (int) grp->slot[g_idx][t] : g_idx;
                    const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                        reinterpret_cast<const uint8_t*>(ids.x) + (size_t) (slot_t / ids.x_every) * ids.x_stride);
                    s_dx[idx] = __low2float(__ldg(&xe[b].ds));
                    const int* p = reinterpret_cast<const int*>(xe[b].qs);
                    s_xq4[idx * 2 + 0] = make_int4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
                    s_xq4[idx * 2 + 1] = make_int4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
                }
                __syncthreads();
            }
        }

        const TileT* dn_slices = reinterpret_cast<const TileT*>(
            reinterpret_cast<const uint8_t*>(ids.table[cur_e]) + ids.offset);
        const uint16_t* dn_d = reinterpret_cast<const uint16_t*>(dn_slices + 8 * 32);
        const float d_sb0 = __half2float(__ushort_as_half(__ldcs(dn_d + row)));
        const float d_sb1 = __half2float(__ushort_as_half(__ldcs(dn_d + kDownOut + row)));

        if (cur_m == 1) {
            float acc = 0.f;
#pragma unroll 1
            for (int s8 = 0; s8 < 8; ++s8) {
                const TileT* Td = dn_slices + s8 * 32 + t64;
                const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Td->qs) + lr64);
                const float d_sb = (s8 < 4) ? d_sb0 : d_sb1;
                const int b0 = s8 * 2, b1 = b0 + 1;
                int s0[1] = {0}, s1[1] = {0};
                float dw0, dw1;
                if constexpr (T == 21) {
                    const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(Td->signs) + lr64);
                    const uint16_t qh = __ldcs(Td->qh     + lr64);
                    const uint8_t  sc = __ldcs(Td->scales + lr64);
                    dw0 = d_sb * (float) (1 + 2 * (int) (sc & 0xFu));
                    dw1 = d_sb * (float) (1 + 2 * (int) (sc >> 4));
                    subblock_dp4a_iq3s_u4<1>(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, s_xq4, b0, 32, s0);
                    subblock_dp4a_iq3s_u4<1>(qv.z, qv.w, sv.y, qh >> 8,    s_grid, s_xq4, b1, 32, s1);
                } else {
                    const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(Td->ss) + lr64);
                    dw0 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.x >> 28));
                    dw1 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.y >> 28));
                    subblock_dp4a_iq3xxs_u4<1>(qv.x, qv.y, sv.x, s_grid, s_xq4, b0, 32, s0);
                    subblock_dp4a_iq3xxs_u4<1>(qv.z, qv.w, sv.y, s_grid, s_xq4, b1, 32, s1);
                }
                acc += dw0 * s_dx[b0] * (float) s0[0] + dw1 * s_dx[b1] * (float) s1[0];
            }
            const int slot0 = grp ? (int) grp->slot[g_idx][0] : g_idx;
            ids.y[(size_t) slot0 * ids.y_stride + row] = acc;
        } else {
            for (int t0 = 0; t0 < cur_m; t0 += 4) {
                const int n_loc = min(4, cur_m - t0);
                if (cur_m > 4) {
                    __syncthreads();
                    for (int idx = tid; idx < n_loc * 16; idx += 128) {
                        const int t = idx >> 4;
                        const int b = idx & 15;
                        const int slot_t = (int) grp->slot[g_idx][t0 + t];
                        const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(
                            reinterpret_cast<const uint8_t*>(ids.x) + (size_t) (slot_t / ids.x_every) * ids.x_stride);
                        s_dx[idx] = __low2float(__ldg(&xe[b].ds));
                        const int* p = reinterpret_cast<const int*>(xe[b].qs);
                        s_xq4[idx * 2 + 0] = make_int4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
                        s_xq4[idx * 2 + 1] = make_int4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
                    }
                    __syncthreads();
                }
                float acc[4] = {};
#pragma unroll 1
                for (int s8 = 0; s8 < 8; ++s8) {
                    const TileT* Td = dn_slices + s8 * 32 + t64;
                    const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Td->qs) + lr64);
                    const float d_sb = (s8 < 4) ? d_sb0 : d_sb1;
                    const int b0 = s8 * 2, b1 = b0 + 1;
                    int s0[4] = {}, s1[4] = {};
                    float dw0, dw1;
                    if constexpr (T == 21) {
                        const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(Td->signs) + lr64);
                        const uint16_t qh = __ldcs(Td->qh     + lr64);
                        const uint8_t  sc = __ldcs(Td->scales + lr64);
                        dw0 = d_sb * (float) (1 + 2 * (int) (sc & 0xFu));
                        dw1 = d_sb * (float) (1 + 2 * (int) (sc >> 4));
                        subblock_dp4a_iq3s_u4<4>(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, s_xq4, b0, 32, s0);
                        subblock_dp4a_iq3s_u4<4>(qv.z, qv.w, sv.y, qh >> 8,    s_grid, s_xq4, b1, 32, s1);
                    } else {
                        const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(Td->ss) + lr64);
                        dw0 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.x >> 28));
                        dw1 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.y >> 28));
                        subblock_dp4a_iq3xxs_u4<4>(qv.x, qv.y, sv.x, s_grid, s_xq4, b0, 32, s0);
                        subblock_dp4a_iq3xxs_u4<4>(qv.z, qv.w, sv.y, s_grid, s_xq4, b1, 32, s1);
                    }
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n_loc) acc[t] += dw0 * s_dx[t * 16 + b0] * (float) s0[t] + dw1 * s_dx[t * 16 + b1] * (float) s1[t];
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_loc) {
                        const int slot_t = (int) grp->slot[g_idx][t0 + t];
                        ids.y[(size_t) slot_t * ids.y_stride + row] = acc[t];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Host-Routed MmvqSlots SoA Fallback Kernels (prompt tail 9 <= n < kStageRows)
// ============================================================================
template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_slots_gate_up_kernel(MmvqSlots slots, int count) {
    static_assert(T == 21 || T == 18);
    using TileT = typename std::conditional<T == 21, GateUpSoaTile16_IQ3S, GateUpSoaTile16_IQ3XXS>::type;
    constexpr int kGridN = (T == 21) ? 512 : 256;
    __shared__ uint32_t s_grid[kGridN];

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    if constexpr (T == 21) {
        reinterpret_cast<uint4*>(s_grid)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3s_grid) + tid);
    } else if (tid < 64) {
        reinterpret_cast<uint4*>(s_grid)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3xxs_grid) + tid);
    }
    __syncthreads();

    const int j = (int) blockIdx.y;
    if (j >= count) return;
    const int loc_t = (int) blockIdx.x;  // 0..63
    const int s8    = loc_t >> 3;
    const int in_s8 = loc_t & 7;
    const bool is_up = (in_s8 >= 4);
    const int row_base = (is_up ? kDFf : 0) + s8 * 64 + (in_s8 & 3) * 16;

    const int sb = lane >> 2;
    const int b0 = lane * 2, b1 = b0 + 1;
    const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(slots.x[j]);
    const float rdx0 = __low2float(__ldg(&xe[b0].ds));
    const float rdx1 = __low2float(__ldg(&xe[b1].ds));
    int rx0[8], rx1[8];
    const int* p0 = reinterpret_cast<const int*>(xe[b0].qs);
    const int* p1 = reinterpret_cast<const int*>(xe[b1].qs);
#pragma unroll
    for (int k = 0; k < 8; ++k) { rx0[k] = __ldg(p0 + k); rx1[k] = __ldg(p1 + k); }

    const TileT* Tile = reinterpret_cast<const TileT*>(slots.w[j]) + loc_t;
    float* y_dst = slots.y[j] + row_base;
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        const int lr = it * 4 + warp;
        const uint4    qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + lr * 32 + lane);
        const uint16_t dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
        const float d_sb = __half2float(__ushort_as_half((uint16_t) __shfl_sync(0xffffffffu, (int) dv, sb)));
        float acc;
        if constexpr (T == 21) {
            const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + lr * 32 + lane);
            const uint16_t qh = __ldcs(Tile->qh     + lr * 32 + lane);
            const uint8_t  sc = __ldcs(Tile->scales + lr * 32 + lane);
            const int s0 = subblock_dp4a_iq3s_m1(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, rx0);
            const int s1 = subblock_dp4a_iq3s_m1(qv.z, qv.w, sv.y, qh >> 8,    s_grid, rx1);
            acc = warp_sum(d_sb * ((float)(1 + 2 * (int)(sc & 0xFu)) * rdx0 * (float) s0 +
                                   (float)(1 + 2 * (int)(sc >> 4))   * rdx1 * (float) s1));
        } else {
            const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(Tile->ss) + lr * 32 + lane);
            const int s0 = subblock_dp4a_iq3xxs_m1(qv.x, qv.y, sv.x, s_grid, rx0);
            const int s1 = subblock_dp4a_iq3xxs_m1(qv.z, qv.w, sv.y, s_grid, rx1);
            acc = warp_sum(d_sb * 0.25f * ((float)(1 + 2 * (int)(sv.x >> 28)) * rdx0 * (float) s0 +
                                           (float)(1 + 2 * (int)(sv.y >> 28)) * rdx1 * (float) s1));
        }
        if (lane == 0) y_dst[lr] = acc;
    }
}

template <int T>
__global__ void __launch_bounds__(128, 4) soa_mmvq_slots_down_kernel(MmvqSlots slots, int count) {
    static_assert(T == 21 || T == 18);
    using TileT = typename std::conditional<T == 21, DownSlice8Tile64_IQ3S, DownSlice8Tile64_IQ3XXS>::type;
    constexpr int kGridN = (T == 21) ? 512 : 256;

    __shared__ uint32_t s_grid[kGridN];
    __shared__ alignas(16) int4 s_xq4[16 * 2];
    __shared__ float            s_dx[16];

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    if constexpr (T == 21) {
        reinterpret_cast<uint4*>(s_grid)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3s_grid) + tid);
    } else if (tid < 64) {
        reinterpret_cast<uint4*>(s_grid)[tid] = __ldg(reinterpret_cast<const uint4*>(iq3xxs_grid) + tid);
    }
    const int j = (int) blockIdx.y;
    if (j >= count) return;
    if (tid < 16) {
        const Q81Blk* xe = reinterpret_cast<const Q81Blk*>(slots.x[j]);
        s_dx[tid] = __low2float(__ldg(&xe[tid].ds));
        const int* p = reinterpret_cast<const int*>(xe[tid].qs);
        s_xq4[tid * 2 + 0] = make_int4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
        s_xq4[tid * 2 + 1] = make_int4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
    }
    __syncthreads();

    const int t64  = (int) blockIdx.x * 2 + (warp >> 1);
    const int lr64 = (warp & 1) * 32 + lane;
    const int row  = t64 * 64 + lr64;

    const TileT* dn_slices = reinterpret_cast<const TileT*>(slots.w[j]);
    const uint16_t* dn_d = reinterpret_cast<const uint16_t*>(dn_slices + 8 * 32);
    const float d_sb0 = __half2float(__ushort_as_half(__ldcs(dn_d + row)));
    const float d_sb1 = __half2float(__ushort_as_half(__ldcs(dn_d + kDownOut + row)));
    float acc = 0.f;
#pragma unroll 1
    for (int s8 = 0; s8 < 8; ++s8) {
        const TileT* Td = dn_slices + s8 * 32 + t64;
        const uint4 qv = __ldcs(reinterpret_cast<const uint4*>(Td->qs) + lr64);
        const float d_sb = (s8 < 4) ? d_sb0 : d_sb1;
        const int b0 = s8 * 2, b1 = b0 + 1;
        int s0[1] = {0}, s1[1] = {0};
        float dw0, dw1;
        if constexpr (T == 21) {
            const uint2    sv = __ldcs(reinterpret_cast<const uint2*>(Td->signs) + lr64);
            const uint16_t qh = __ldcs(Td->qh     + lr64);
            const uint8_t  sc = __ldcs(Td->scales + lr64);
            dw0 = d_sb * (float) (1 + 2 * (int) (sc & 0xFu));
            dw1 = d_sb * (float) (1 + 2 * (int) (sc >> 4));
            subblock_dp4a_iq3s_u4<1>(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, s_xq4, b0, 32, s0);
            subblock_dp4a_iq3s_u4<1>(qv.z, qv.w, sv.y, qh >> 8,    s_grid, s_xq4, b1, 32, s1);
        } else {
            const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(Td->ss) + lr64);
            dw0 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.x >> 28));
            dw1 = d_sb * 0.25f * (float) (1 + 2 * (int) (sv.y >> 28));
            subblock_dp4a_iq3xxs_u4<1>(qv.x, qv.y, sv.x, s_grid, s_xq4, b0, 32, s0);
            subblock_dp4a_iq3xxs_u4<1>(qv.z, qv.w, sv.y, s_grid, s_xq4, b1, 32, s1);
        }
        acc += dw0 * s_dx[b0] * (float) s0[0] + dw1 * s_dx[b1] * (float) s1[0];
    }
    slots.y[j][row] = acc;
}

template <int GU_T, int DN_T, bool DET_INT32>
void launch_persistent_s8(const void* const* table, size_t down_offset, const MoeLptGroups* grp,
                          const float* wts, const Q81Blk* xq, float clamp_limit, int n_tokens, int n_used,
                          void* out_buf, cudaStream_t st) {
#if !defined(__HIPCC__)
    static bool carveout_set[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && !carveout_set[dev]) {
        (void) cudaFuncSetAttribute(persistent_slice_fused_moe_s8_kernel<GU_T, DN_T, DET_INT32>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carveout_set[dev] = true;
    }
#endif
    // Graph-capture-safe dynamic CTA sizing (matches Probe 2 v7 optimum on 68-SM TU102):
    //   n_tokens == 1 (U <= 8, <= 64 tasks)    ->  64 CTA
    //   n_tokens 2..4 (10 < U <= 34)           -> 136 CTA (2 blk/SM)
    //   n_tokens 5..8 (U > 34, ~400 tasks)     -> 272 CTA (4 blk/SM)
    // Extra CTAs when U*8 < n_ctas immediately exit on first atomicAdd >= total_tasks.
    const int n_ctas = (n_tokens <= 1) ? std::min(64, n_used * 8) : (n_tokens <= 4) ? 136 : 272;
    persistent_slice_fused_moe_s8_kernel<GU_T, DN_T, DET_INT32><<<n_ctas, dim3(32, 4), 0, st>>>(
        table, down_offset, grp, wts, xq, clamp_limit, n_used,
        DET_INT32 ? nullptr : reinterpret_cast<float*>(out_buf),
        DET_INT32 ? reinterpret_cast<int32_t*>(out_buf) : nullptr);
}

}  // namespace

void repack_iq3_gate_up_soa_gpu(int ty, const void* src_gate_aos, const void* src_up_aos, void* dst_soa,
                                size_t dst_stride, int n_experts, void* stream) {
    if (n_experts <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(64, (unsigned) n_experts);
    if (ty == 21) {
        repack_gate_up_soa_kernel<21><<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(src_gate_aos), reinterpret_cast<const uint8_t*>(src_up_aos),
            reinterpret_cast<uint8_t*>(dst_soa), dst_stride, n_experts);
    } else if (ty == 18) {
        repack_gate_up_soa_kernel<18><<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(src_gate_aos), reinterpret_cast<const uint8_t*>(src_up_aos),
            reinterpret_cast<uint8_t*>(dst_soa), dst_stride, n_experts);
    }
}

void repack_iq3_down_soa_gpu(int ty, const void* src_down_aos, void* dst_soa, size_t dst_stride,
                             int n_experts, void* stream) {
    if (n_experts <= 0) return;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(32, (unsigned) n_experts);
    if (ty == 21) {
        repack_down_soa_kernel<21><<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(src_down_aos),
            reinterpret_cast<uint8_t*>(dst_soa), dst_stride, n_experts);
    } else if (ty == 18) {
        repack_down_soa_kernel<18><<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(src_down_aos),
            reinterpret_cast<uint8_t*>(dst_soa), dst_stride, n_experts);
    }
}

bool moe_persistent_iq3_soa(int gu_ty, int dn_ty, const void* const* table, size_t down_offset,
                            const void* grp_lpt, const float* wts, const void* xq, float clamp_limit,
                            int n_tokens, int n_used, int n_embd, int n_ff,
                            void* out_buf, bool det_int32, void* stream) {
    if (!iq3_soa_dims_supported(n_embd, n_ff) || !iq3_soa_type_supported(gu_ty) || !iq3_soa_type_supported(dn_ty) ||
        !grp_lpt || !out_buf || n_tokens < 1 || n_tokens > 8 || n_tokens * n_used > 64) {
        return false;
    }
    const auto* grp = reinterpret_cast<const MoeLptGroups*>(grp_lpt);
    const auto* x   = reinterpret_cast<const Q81Blk*>(xq);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);

    if (det_int32) {
        if      (gu_ty == 21 && dn_ty == 21) launch_persistent_s8<21, 21, true>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st);
        else if (gu_ty == 18 && dn_ty == 21) launch_persistent_s8<18, 21, true>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st);
        else if (gu_ty == 21 && dn_ty == 18) launch_persistent_s8<21, 18, true>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st);
        else                                 launch_persistent_s8<18, 18, true>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st);
    } else {
        if      (gu_ty == 21 && dn_ty == 21) launch_persistent_s8<21, 21, false>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st);
        else if (gu_ty == 18 && dn_ty == 21) launch_persistent_s8<18, 21, false>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st);
        else if (gu_ty == 21 && dn_ty == 18) launch_persistent_s8<21, 18, false>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st);
        else                                 launch_persistent_s8<18, 18, false>(table, down_offset, grp, wts, x, clamp_limit, n_tokens, n_used, out_buf, st);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_soa_mmvq_ids_gate_up(int ty, const MmvqIds& ids, int rr, int n_in, int n_out, void* stream) {
    if (!iq3_soa_type_supported(ty) || n_in != kDModel || n_out != 2 * kDFf || rr <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_ctas = (rr <= 8) ? 136 : 204;
    if (ty == 21) soa_mmvq_ids_gate_up_kernel<21><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr);
    else          soa_mmvq_ids_gate_up_kernel<18><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr);
    return cudaGetLastError() == cudaSuccess;
}

bool moe_soa_mmvq_ids_down(int ty, const MmvqIds& ids, int rr, int n_in, int n_out, void* stream) {
    if (!iq3_soa_type_supported(ty) || n_in != kDFf || n_out != kDownOut || rr <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_ctas = (rr <= 8) ? 136 : 272;
    if (ty == 21) soa_mmvq_ids_down_kernel<21><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr);
    else          soa_mmvq_ids_down_kernel<18><<<n_ctas, dim3(32, 4), 0, st>>>(ids, rr);
    return cudaGetLastError() == cudaSuccess;
}

bool moe_soa_mmvq_slots(int ty, const MmvqSlots& slots, int count, int n_in, int n_out, bool is_down, void* stream) {
    if (!iq3_soa_type_supported(ty) || count <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (!is_down) {
        if (n_in != kDModel || n_out != 2 * kDFf) return false;
        const dim3 grid(64, (unsigned) count);
        if (ty == 21) soa_mmvq_slots_gate_up_kernel<21><<<grid, dim3(32, 4), 0, st>>>(slots, count);
        else          soa_mmvq_slots_gate_up_kernel<18><<<grid, dim3(32, 4), 0, st>>>(slots, count);
    } else {
        if (n_in != kDFf || n_out != kDownOut) return false;
        const dim3 grid(16, (unsigned) count);
        if (ty == 21) soa_mmvq_slots_down_kernel<21><<<grid, dim3(32, 4), 0, st>>>(slots, count);
        else          soa_mmvq_slots_down_kernel<18><<<grid, dim3(32, 4), 0, st>>>(slots, count);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int T, int SOA_MODE>
__global__ void __launch_bounds__(256) iq3_soa_dequant_f16_kernel(
    const uint8_t* __restrict__ w_soa, __half* __restrict__ dst_f16, int64_t n_values) {
    static_assert((T == 21 || T == 18) && (SOA_MODE == 1 || SOA_MODE == 2));
    constexpr int K = (SOA_MODE == 1) ? kDModel : kDFf;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_values) return;
    const int row = (int) (idx / K);
    const int col = (int) (idx % K);
    const int S_  = col >> 8;
    const int ib  = (col >> 5) & 7;
    const int in32 = col & 31;
    const int l   = in32 >> 2;
    const int k   = in32 & 3;
    const int half = ib & 1;

    uint32_t q_byte = 0, s_bit = 0;
    float scale = 0.f;
    if constexpr (SOA_MODE == 1) {
        using TileT = typename std::conditional<T == 21, GateUpSoaTile16_IQ3S, GateUpSoaTile16_IQ3XXS>::type;
        const int is_up = (row >= kDFf) ? 1 : 0;
        const int r_ff  = row & 511;
        const int tile_idx = (r_ff >> 6) * 8 + is_up * 4 + ((r_ff >> 4) & 3);
        const int lr   = r_ff & 15;
        const int lane = S_ * 4 + (ib >> 1);
        const int ti   = lr * 32 + lane;
        const TileT* Tile = reinterpret_cast<const TileT*>(w_soa) + tile_idx;
        const float d_w = __half2float(__ushort_as_half(Tile->d[lr * 8 + S_]));
        const uint8_t* qs8 = reinterpret_cast<const uint8_t*>(Tile->qs) + ti * 16 + half * 8;
        if constexpr (T == 21) {
            const uint8_t qh = (uint8_t) ((Tile->qh[ti] >> (8 * half)) & 0xFFu);
            const uint32_t gidx = (uint32_t) qs8[l] | (((uint32_t) (qh >> l) & 1u) << 8);
            q_byte = (iq3s_grid[gidx] >> (8 * k)) & 0xFFu;
            const uint32_t sgn = Tile->signs[ti * 2 + half];
            s_bit = (sgn >> in32) & 1u;
            const uint8_t sc = Tile->scales[ti];
            scale = d_w * (float) (1 + 2 * (half ? (sc >> 4) : (sc & 0xFu)));
        } else {
            q_byte = (iq3xxs_grid[qs8[l]] >> (8 * k)) & 0xFFu;
            const uint32_t aux = Tile->ss[ti * 2 + half];
            const uint32_t sg8 = iq3xxs_signs8((aux >> (7 * (l >> 1))) & 127u);
            s_bit = (sg8 >> ((l & 1) * 4 + k)) & 1u;
            scale = d_w * 0.25f * (float) (1 + 2 * (aux >> 28));
        }
    } else {
        using TileT = typename std::conditional<T == 21, DownSlice8Tile64_IQ3S, DownSlice8Tile64_IQ3XXS>::type;
        const int s8   = S_ * 4 + (ib >> 1);
        const int t64  = row >> 6;
        const int lr64 = row & 63;
        const TileT* dn_slices = reinterpret_cast<const TileT*>(w_soa);
        const uint16_t* dn_d = reinterpret_cast<const uint16_t*>(dn_slices + 8 * 32);
        const TileT* Tile = dn_slices + s8 * 32 + t64;
        const float d_w = __half2float(__ushort_as_half(dn_d[S_ * kDownOut + row]));
        const uint8_t* qs8 = reinterpret_cast<const uint8_t*>(Tile->qs) + lr64 * 16 + half * 8;
        if constexpr (T == 21) {
            const uint8_t qh = (uint8_t) ((Tile->qh[lr64] >> (8 * half)) & 0xFFu);
            const uint32_t gidx = (uint32_t) qs8[l] | (((uint32_t) (qh >> l) & 1u) << 8);
            q_byte = (iq3s_grid[gidx] >> (8 * k)) & 0xFFu;
            const uint32_t sgn = Tile->signs[lr64 * 2 + half];
            s_bit = (sgn >> in32) & 1u;
            const uint8_t sc = Tile->scales[lr64];
            scale = d_w * (float) (1 + 2 * (half ? (sc >> 4) : (sc & 0xFu)));
        } else {
            q_byte = (iq3xxs_grid[qs8[l]] >> (8 * k)) & 0xFFu;
            const uint32_t aux = Tile->ss[lr64 * 2 + half];
            const uint32_t sg8 = iq3xxs_signs8((aux >> (7 * (l >> 1))) & 127u);
            s_bit = (sg8 >> ((l & 1) * 4 + k)) & 1u;
            scale = d_w * 0.25f * (float) (1 + 2 * (aux >> 28));
        }
    }
    const float v = scale * (float) q_byte * (s_bit ? -1.0f : 1.0f);
    dst_f16[idx] = __float2half(v);
}

bool iq3_soa_dequant_f16(int ty, const void* w_soa, int soa_mode, int64_t n_values, uint16_t* dst_f16, void* stream) {
    if (!iq3_soa_type_supported(ty) || (soa_mode != 1 && soa_mode != 2) || n_values <= 0) return false;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const unsigned blocks = (unsigned) ((n_values + 255) / 256);
    if (ty == 21 && soa_mode == 1) iq3_soa_dequant_f16_kernel<21, 1><<<blocks, 256, 0, st>>>((const uint8_t*) w_soa, (__half*) dst_f16, n_values);
    else if (ty == 21 && soa_mode == 2) iq3_soa_dequant_f16_kernel<21, 2><<<blocks, 256, 0, st>>>((const uint8_t*) w_soa, (__half*) dst_f16, n_values);
    else if (ty == 18 && soa_mode == 1) iq3_soa_dequant_f16_kernel<18, 1><<<blocks, 256, 0, st>>>((const uint8_t*) w_soa, (__half*) dst_f16, n_values);
    else                                iq3_soa_dequant_f16_kernel<18, 2><<<blocks, 256, 0, st>>>((const uint8_t*) w_soa, (__half*) dst_f16, n_values);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
