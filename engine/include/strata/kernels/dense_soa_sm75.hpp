#pragma once
// include/strata/kernels/dense_soa_sm75.hpp - Shale v0.3 Architecture 5A:
//   Generic zero-padding Tile-Local True SoA (R_TILE=32) layouts and sm_75 kernels for dense
//   K-quant / IQ4_XS projections (Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23) + Full-Vocab LM Head.
//   Every tile is 32 rows x 1 superblock (256 K) with 0 B padding and 16B/64B plane alignment.

#include <cstddef>
#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace strata::kernels {

// Exact 0 B-padding R_TILE=32 SoA tile structs (only instantiated in CUDA TUs where uint4/uint2 exist).
#if defined(__CUDACC__)
struct alignas(16) Q6KSoATile32 {
    uint4    ql[8][32];   // 4,096 B: [kc=0..7][lane=0..31], linear K-contiguous 32 low-4b nibbles
    uint2    qh[8][32];   // 2,048 B: [kc=0..7][lane=0..31], linear K-contiguous 32 high-2b pairs
    uint4    sc[32];      //   512 B: [lane=0..31], 16 int8 scales
    uint16_t d[32];       //    64 B: [lane=0..31], fp16 d bits
};
static_assert(sizeof(Q6KSoATile32) == 32 * 210, "Q6KSoATile32 must have 0 B padding");

struct alignas(16) Q5KSoATile32 {
    uint4    qs[8][32];   // 4,096 B: [kc=0..7][lane=0..31], linear K-contiguous 32 low-4b nibbles
    uint32_t qh[8][32];   // 1,024 B: [kc=0..7][lane=0..31], 32 high-1b bits (bit b of byte i = k 4*b+i)
    uint4    dm_sc[32];   //   512 B: [lane=0..31], raw half2 dm (4 B) + scales[12] (12 B)
};
static_assert(sizeof(Q5KSoATile32) == 32 * 176, "Q5KSoATile32 must have 0 B padding");

struct alignas(16) Q4KSoATile32 {
    uint4    qs[8][32];   // 4,096 B: [kc=0..7][lane=0..31], linear K-contiguous 32 low-4b nibbles
    uint4    dm_sc[32];   //   512 B: [lane=0..31], raw half2 dm (4 B) + scales[12] (12 B)
};
static_assert(sizeof(Q4KSoATile32) == 32 * 144, "Q4KSoATile32 must have 0 B padding");

struct alignas(16) IQ4XSSoATile32 {
    uint4    qs[8][32];   // 4,096 B: [kc=0..7][lane=0..31], GGML 16B nibble layout (lo=0..15, hi=16..31)
    uint2    d_sc[32];    //   256 B: [lane=0..31], x = d | (scales_h << 16), y = scales_l[0..3]
};
static_assert(sizeof(IQ4XSSoATile32) == 32 * 136, "IQ4XSSoATile32 must have 0 B padding");
#endif

#if defined(__CUDACC__)
#define STRATA_DENSE_SOA_HD __host__ __device__
#else
#define STRATA_DENSE_SOA_HD
#endif

STRATA_DENSE_SOA_HD inline constexpr bool dense_soa32_kquant_type(int ty) {
    return ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

STRATA_DENSE_SOA_HD inline constexpr size_t dense_soa32_block_bytes(int ty) {
    return ty == 12 ? 144u : ty == 13 ? 176u : ty == 14 ? 210u : ty == 23 ? 136u : 0u;
}

STRATA_DENSE_SOA_HD inline constexpr bool dense_soa32_dims_supported(int ty, int n_in, int n_out) {
    return dense_soa32_kquant_type(ty) && n_in > 0 && (n_in % 256) == 0 && n_out > 0 && (n_out % 32) == 0;
}

#undef STRATA_DENSE_SOA_HD

/// STRATA_DENSE_SOA=1 (default ON; set =0 to stay 100% on original AoS C15/M4 path).
bool dense_soa_enabled();

/// GPU streaming in-place repack AoS -> Tile32 SoA (0 B padding), using caller-provided scratch <= 32 MiB.
bool dense_soa32_repack_inplace(int ty, void* d_weights, int n_in, int n_out,
                                void* d_scratch, size_t scratch_bytes, void* stream);

/// Decode MMVQ (M = 1..8) reading Tile32 SoA weights with LDG.E.EF.128 + IDP.4A / IMMA.8816.
bool dense_soa32_mmvq(int ty, const void* w_soa, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

/// Fallback FP16 dequant from Tile32 SoA weights (for BLAS fallback path).
bool dense_soa32_dequant_f16(int ty, const void* w_soa, int n_in, int n_out,
                             uint16_t* dst_f16, void* stream);

}  // namespace strata::kernels
