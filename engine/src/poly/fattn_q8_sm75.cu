// src/poly/fattn_q8_sm75.cu - Shale v0.3 Architecture 4B:
//   sm_75 (Turing) Native mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 Fused Q8_0 FlashAttention
//   - Zero global FP16 KV temporary buffer, zero O(N^2) score buffer
//   - Zero-I2F int8->fp16 unpack via IEEE-754 0x6400 magic bias + XOR 0x80808080 + PRMT + HADD2 + hoisted HMUL2
//   - Dual-mode standalone template kernels (Dense Q-in-Reg Br=128 + QSA Sparse 4-warp Q-in-Reg)
//   - Strictly zero STACK, zero LOCAL, zero LDL, zero STL, zero I2F!
#include "fattn_q8_sm75.hpp"

#if !defined(GGML_USE_HIP) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace strata::poly {

bool fattn_q8_sm75_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_FATTN_Q8_SM75");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

namespace {

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2   = 0.6931471805599453f;

struct FattnDenseParams {
    const float* Q;
    const int8_t* Kc;
    const uint16_t* Ks;
    const int8_t* Vc;
    const uint16_t* Vs;
    float* O;
    float* ml_out;
    size_t kv_stride;
    size_t sc_stride;
    int q_start_pos;
    int N_q;
    int N_kv;
    int n_head;
    int kv_heads;
    float scale_log2e;
    int ring_mask;
    bool whole;
};

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}

__device__ __forceinline__ void ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#endif
}

// Zero-I2F unpack of 4 signed int8 in uint32_t w -> two __half2 scaled by hoisted Q8_0 block scale sc2.
// Proof: u = w ^ 0x80808080 = x + 128; 0x6400 | u = 1024.0h + (x + 128) = 1152.0h + x;
// adding -1152.0h (0xE480) yields exact (half)x for all x in [-128, 127], then HMUL2 by sc2.
__device__ __forceinline__ void unpack_i8x4_scaled_f16x2(
    uint32_t w, __half2 sc2, __half2& out01, __half2& out23) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t raw01 = __byte_perm(u, 0x6400u, 0x5150);
    const uint32_t raw23 = __byte_perm(u, 0x6400u, 0x5352);
    const uint32_t neg1152_bits = 0xE480E480u;
    const __half2 neg1152 = *reinterpret_cast<const __half2*>(&neg1152_bits);
    const __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&raw01), neg1152);
    const __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&raw23), neg1152);
    out01 = __hmul2(h01, sc2);
    out23 = __hmul2(h23, sc2);
}

__device__ __forceinline__ uint32_t pack_f2_to_h2(float a, float b) {
    __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int D, int Bc, int NT>
__device__ __forceinline__ void load_q8_dense_tile_to_f16_smem(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    size_t kv_stride, size_t sc_stride, int kv_h, int ring_mask,
    int k0, int N_kv, __half* __restrict__ s_dst, int tid) {
    constexpr int SB    = D / 32;
    constexpr int N_U4  = D / 16;
    constexpr int TOTAL = Bc * N_U4;
    for (int idx = tid; idx < TOTAL; idx += NT) {
        const int kl   = idx / N_U4;
        const int d16  = idx % N_U4;
        const int gk   = k0 + kl;
        const int c8_0 = (d16 * 2 + 0) ^ (kl & 7);
        const int c8_1 = (d16 * 2 + 1) ^ (kl & 7);
        uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
        uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
        if (gk < N_kv) {
            const int row = ring_mask ? (gk & ring_mask) : gk;
            const uint4 v = *reinterpret_cast<const uint4*>(
                codes + (size_t) row * kv_stride + (size_t) kv_h * D + d16 * 16);
            const __half sc = __ushort_as_half(
                scales[(size_t) row * sc_stride + (size_t) kv_h * SB + (d16 >> 1)]);
            const __half2 sc2 = __half2half2(sc);
            __half2 ha, hb, hc, hd;
            unpack_i8x4_scaled_f16x2(v.x, sc2, ha, hb);
            unpack_i8x4_scaled_f16x2(v.y, sc2, hc, hd);
            *dst0 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
            unpack_i8x4_scaled_f16x2(v.z, sc2, ha, hb);
            unpack_i8x4_scaled_f16x2(v.w, sc2, hc, hd);
            *dst1 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
        } else {
            *dst0 = make_uint4(0, 0, 0, 0);
            *dst1 = make_uint4(0, 0, 0, 0);
        }
    }
}

struct FattnQsaParams {
    const float* Q;
    const int8_t* Kc;
    const uint16_t* Ks;
    const int8_t* Vc;
    const uint16_t* Vs;
    const int8_t* hKc;
    const uint16_t* hKs;
    const int8_t* hVc;
    const uint16_t* hVs;
    size_t kv_stride;
    size_t sc_stride;
    size_t h_kv_stride;
    size_t h_sc_stride;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    float* out;
    long long pos;
    const long long* at;
    int sel_cap;
    int n_head;
    int kv_heads;
    int G;
    float scale_log2e;
    int ring_mask;
    int hot_margin;
};

template <int D, int Bc, int NT, bool HYBRID_UVA = false>
__device__ __forceinline__ void load_q8_sparse_tile_to_f16_smem(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    size_t kv_stride, size_t sc_stride,
    const int8_t* __restrict__ h_codes, const uint16_t* __restrict__ h_scales,
    size_t h_kv_stride, size_t h_sc_stride,
    int kv_h, int ring_mask, int hot_lo,
    const int* __restrict__ s_cell, __half* __restrict__ s_dst, int tid) {
    constexpr int SB    = D / 32;
    constexpr int N_U4  = D / 16;
    constexpr int TOTAL = Bc * N_U4;
    for (int idx = tid; idx < TOTAL; idx += NT) {
        const int kl   = idx / N_U4;
        const int d16  = idx % N_U4;
        const int row  = s_cell[kl];
        const int c8_0 = (d16 * 2 + 0) ^ (kl & 7);
        const int c8_1 = (d16 * 2 + 1) ^ (kl & 7);
        uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
        uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
        if (row >= 0) {
            uint4 v;
            uint16_t sc_bits;
            if constexpr (HYBRID_UVA) {
                if (row >= hot_lo) {
                    const int rr = row & ring_mask;
                    v = *reinterpret_cast<const uint4*>(
                        codes + (size_t) rr * kv_stride + (size_t) kv_h * D + d16 * 16);
                    sc_bits = scales[(size_t) rr * sc_stride + (size_t) kv_h * SB + (d16 >> 1)];
                } else {
                    v = *reinterpret_cast<const uint4*>(
                        h_codes + (size_t) row * h_kv_stride + (size_t) kv_h * D + d16 * 16);
                    sc_bits = h_scales[(size_t) row * h_sc_stride + (size_t) kv_h * SB + (d16 >> 1)];
                }
            } else {
                v = *reinterpret_cast<const uint4*>(
                    codes + (size_t) row * kv_stride + (size_t) kv_h * D + d16 * 16);
                sc_bits = scales[(size_t) row * sc_stride + (size_t) kv_h * SB + (d16 >> 1)];
            }
            const __half sc = __ushort_as_half(sc_bits);
            const __half2 sc2 = __half2half2(sc);
            __half2 ha, hb, hc, hd;
            unpack_i8x4_scaled_f16x2(v.x, sc2, ha, hb);
            unpack_i8x4_scaled_f16x2(v.y, sc2, hc, hd);
            *dst0 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
            unpack_i8x4_scaled_f16x2(v.z, sc2, ha, hb);
            unpack_i8x4_scaled_f16x2(v.w, sc2, hc, hd);
            *dst1 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
        } else {
            *dst0 = make_uint4(0, 0, 0, 0);
            *dst1 = make_uint4(0, 0, 0, 0);
        }
    }
}

// ============================================================================
// Kernel A: Dense Q8_0 Q-in-Registers FlashAttention (Br=128, 8 warps = 256 threads)
//   - D=256, Bc=32: 16 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
//   - D=128, Bc=64: 16 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
//   - D=64,  Bc=64:  8 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
// ============================================================================
template <int D, int GQA, int Bc>
__global__ void __launch_bounds__(256, 1)
fattn_q8_fp16tc_dense_sm75_kernel(FattnDenseParams p) {
    static_assert(D == 64 || D == 128 || D == 256);
    static_assert(Bc == 32 || Bc == 64);
    constexpr int Br          = 128;
    constexpr int NT          = 256;
    constexpr int C16         = D / 16;    // 4, 8, or 16
    constexpr int DT          = D / 8;     // 8, 16, or 32
    constexpr int DT4         = DT / 4;    // 2, 4, or 8
    constexpr int NC          = Bc / 8;    // 4 or 8
    constexpr int NC2         = NC / 2;    // 2 or 4
    constexpr int TOK_PER_CTA = Br / GQA;  // 16..128

    extern __shared__ uint8_t smem_raw[];
    __half* s_KV = reinterpret_cast<__half*>(smem_raw);  // [Bc * D] half (<= 16 KiB)

    const int tid  = threadIdx.x;

    // LPT reverse wave scheduling: longest causal rows first -> eliminates tail wave
    const int bx     = (gridDim.x - 1) - blockIdx.x;
    const int kv_h   = blockIdx.y;
    const int q_tok0 = bx * TOK_PER_CTA;
    if (q_tok0 >= p.N_q) return;

    const int max_q_tok = min(p.N_q - 1, q_tok0 + TOK_PER_CTA - 1);
    const int max_k     = p.whole ? (p.N_kv - 1) : min(p.N_kv - 1, p.q_start_pos + max_q_tok);

    if (max_k < 0) {
        const int w_r0     = (tid >> 5) * 16;
        const int g        = (tid & 31) >> 2;
        const int t        = tid & 3;
        const int r_hi     = w_r0 + g;
        const int r_lo     = r_hi + 8;
        const int q_tok_hi = q_tok0 + (r_hi / GQA);
        const int q_tok_lo = q_tok0 + (r_lo / GQA);
        if (q_tok_hi < p.N_q) {
            const int hd_hi = kv_h * GQA + (r_hi % GQA);
            float* dst_hi = p.O + ((size_t) q_tok_hi * p.n_head + hd_hi) * D;
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                dst_hi[dt * 8 + 2 * t + 0] = 0.0f;
                dst_hi[dt * 8 + 2 * t + 1] = 0.0f;
            }
            if (p.ml_out && t == 0) {
                const size_t hidx = (size_t) q_tok_hi * p.n_head + hd_hi;
                p.ml_out[hidx * 2 + 0] = -INFINITY;
                p.ml_out[hidx * 2 + 1] = 0.0f;
            }
        }
        if (q_tok_lo < p.N_q) {
            const int hd_lo = kv_h * GQA + (r_lo % GQA);
            float* dst_lo = p.O + ((size_t) q_tok_lo * p.n_head + hd_lo) * D;
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                dst_lo[dt * 8 + 2 * t + 0] = 0.0f;
                dst_lo[dt * 8 + 2 * t + 1] = 0.0f;
            }
            if (p.ml_out && t == 0) {
                const size_t hidx = (size_t) q_tok_lo * p.n_head + hd_lo;
                p.ml_out[hidx * 2 + 0] = -INFINITY;
                p.ml_out[hidx * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    // 1. Load Q[128, D] ONCE into per-warp registers q_reg[C16][4] via s_KV staging + ldmatrix.x4
    uint32_t q_reg[C16][4];
    constexpr int Q_PASSES       = Br / Bc;  // 4 (Bc=32) or 2 (Bc=64)
    constexpr int WARPS_PER_PASS = Bc / 16;  // 2 or 4
    for (int pass = 0; pass < Q_PASSES; ++pass) {
        const int r_base = pass * Bc;
        constexpr int CHUNKS = (Bc * D) / 4;
        for (int idx = tid; idx < CHUNKS; idx += NT) {
            const int rl  = (idx * 4) / D;
            const int d0  = (idx * 4) % D;
            const int r   = r_base + rl;
            const int tok = q_tok0 + (r / GQA);
            const int hd  = kv_h * GQA + (r % GQA);
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < p.N_q) {
                qv = *reinterpret_cast<const float4*>(p.Q + ((size_t) tok * p.n_head + hd) * D + d0);
            }
            const int c8_swz = (d0 >> 3) ^ (rl & 7);
            __half2* dst = reinterpret_cast<__half2*>(s_KV + rl * D + c8_swz * 8 + (d0 & 4));
            dst[0] = __float22half2_rn(make_float2(qv.x, qv.y));
            dst[1] = __float22half2_rn(make_float2(qv.z, qv.w));
        }
        __syncthreads();
        const int warp = tid >> 5;
        if (warp >= pass * WARPS_PER_PASS && warp < (pass + 1) * WARPS_PER_PASS) {
            const int rl0    = (warp - pass * WARPS_PER_PASS) * 16;
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                const int qc8 = (c16 * 2 + ld_sub) ^ (ld_r & 7);
                ldmatrix_x4_b16(q_reg[c16][0], q_reg[c16][1], q_reg[c16][2], q_reg[c16][3],
                                s_KV + (rl0 + ld_r) * D + qc8 * 8);
            }
        }
        __syncthreads();
    }

    float m_hi = -INFINITY, m_lo = -INFINITY;
    float l_hi = 0.0f,      l_lo = 0.0f;
    float o_acc[DT][4];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int min_q_end = p.whole ? p.N_kv : min(p.N_kv, p.q_start_pos + q_tok0 + 1);

    for (int k0 = 0; k0 <= max_k; k0 += Bc) {
        // ---- Phase 1: Cooperative Zero-I2F Q8_0 -> FP16 Unpack of K[Bc, D] into s_KV ----
        load_q8_dense_tile_to_f16_smem<D, Bc, NT>(
            p.Kc, p.Ks, p.kv_stride, p.sc_stride, kv_h, p.ring_mask, k0, p.N_kv, s_KV, tid);
        __syncthreads();

        // ---- Phase 2: Pure Back-to-Back LDSM.M88.4(K) + HMMA.1688.F32.F16 ----
        float s_acc[NC][4];
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        {
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                const uint32_t qa0 = q_reg[c16][0], qa1 = q_reg[c16][1];
                const uint32_t qb0 = q_reg[c16][2], qb1 = q_reg[c16][3];
#pragma unroll
                for (int nt2 = 0; nt2 < NC2; ++nt2) {
                    uint32_t k00, k10, k01, k11;
                    const int kr  = nt2 * 16 + ld_r;
                    const int kc8 = (c16 * 2 + ld_sub) ^ (kr & 7);
                    ldmatrix_x4_b16(k00, k10, k01, k11, s_KV + kr * D + kc8 * 8);

                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1],
                                        s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qa0, qa1, k00);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qa0, qa1, k10);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1],
                                        s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qb0, qb1, k01);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qb0, qb1, k11);
                }
            }
        }

        // ---- Phase 3: Online FP32 Softmax -> Pack P in Registers ----
        const bool need_mask = (k0 + Bc > min_q_end);
        const int t          = tid & 3;
        int q_end_hi = p.N_kv, q_end_lo = p.N_kv;
        if (need_mask && !p.whole) {
            const int r_hi = (tid >> 5) * 16 + ((tid & 31) >> 2);
            q_end_hi = min(p.N_kv, p.q_start_pos + q_tok0 + (r_hi / GQA) + 1);
            q_end_lo = min(p.N_kv, p.q_start_pos + q_tok0 + ((r_hi + 8) / GQA) + 1);
        }
        float m_hi_loc = -INFINITY, m_lo_loc = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            if (need_mask) {
                const int gk0 = k0 + nt * 8 + 2 * t + 0;
                const int gk1 = gk0 + 1;
                s_acc[nt][0] = (gk0 < q_end_hi) ? (s_acc[nt][0] * p.scale_log2e) : -INFINITY;
                s_acc[nt][1] = (gk1 < q_end_hi) ? (s_acc[nt][1] * p.scale_log2e) : -INFINITY;
                s_acc[nt][2] = (gk0 < q_end_lo) ? (s_acc[nt][2] * p.scale_log2e) : -INFINITY;
                s_acc[nt][3] = (gk1 < q_end_lo) ? (s_acc[nt][3] * p.scale_log2e) : -INFINITY;
            } else {
                s_acc[nt][0] *= p.scale_log2e;
                s_acc[nt][1] *= p.scale_log2e;
                s_acc[nt][2] *= p.scale_log2e;
                s_acc[nt][3] *= p.scale_log2e;
            }
            m_hi_loc = fmaxf(m_hi_loc, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m_lo_loc = fmaxf(m_lo_loc, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 1));
        m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 2));
        m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 1));
        m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 2));

        const float m_hi_new = fmaxf(m_hi, m_hi_loc);
        const float m_lo_new = fmaxf(m_lo, m_lo_loc);
        const float a_hi = (m_hi > -1e30f && m_hi_new > -1e30f) ? exp2f(m_hi - m_hi_new) : 0.0f;
        const float a_lo = (m_lo > -1e30f && m_lo_new > -1e30f) ? exp2f(m_lo - m_lo_new) : 0.0f;

        float l_hi_loc = 0.0f, l_lo_loc = 0.0f;
        uint32_t p_reg[NC][2];
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            const float p0 = (m_hi_new > -1e30f) ? exp2f(s_acc[nt][0] - m_hi_new) : 0.0f;
            const float p1 = (m_hi_new > -1e30f) ? exp2f(s_acc[nt][1] - m_hi_new) : 0.0f;
            const float p2 = (m_lo_new > -1e30f) ? exp2f(s_acc[nt][2] - m_lo_new) : 0.0f;
            const float p3 = (m_lo_new > -1e30f) ? exp2f(s_acc[nt][3] - m_lo_new) : 0.0f;
            l_hi_loc += p0 + p1;
            l_lo_loc += p2 + p3;
            p_reg[nt][0] = pack_f2_to_h2(p0, p1);
            p_reg[nt][1] = pack_f2_to_h2(p2, p3);
        }
        l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 1);
        l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 2);
        l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 1);
        l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 2);

        l_hi = l_hi * a_hi + l_hi_loc;
        l_lo = l_lo * a_lo + l_lo_loc;
        m_hi = m_hi_new;
        m_lo = m_lo_new;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            o_acc[dt][0] *= a_hi; o_acc[dt][1] *= a_hi;
            o_acc[dt][2] *= a_lo; o_acc[dt][3] *= a_lo;
        }

        // ---- Phase 4: Reuse s_KV Union for Zero-I2F Q8_0 -> FP16 Unpack of V[Bc, D] ----
        __syncthreads();
        load_q8_dense_tile_to_f16_smem<D, Bc, NT>(
            p.Vc, p.Vs, p.kv_stride, p.sc_stride, kv_h, p.ring_mask, k0, p.N_kv, s_KV, tid);
        __syncthreads();

        // ---- Phase 5: Hardware Transpose LDSM.MT88.4(V^T) + HMMA.1688.F32.F16 ----
        {
            const int vt_r = tid & 7;
            const int vt_m = (tid & 31) >> 3;
#pragma unroll
            for (int ks = 0; ks < NC; ++ks) {
                const uint32_t pa0 = p_reg[ks][0];
                const uint32_t pa1 = p_reg[ks][1];
                const int vr = ks * 8 + vt_r;
#pragma unroll
                for (int d4 = 0; d4 < DT4; ++d4) {
                    uint32_t v0, v1, v2, v3;
                    const int vc8 = (d4 * 4 + vt_m) ^ (vr & 7);
                    ldmatrix_x4_trans_b16(v0, v1, v2, v3, s_KV + vr * D + vc8 * 8);

                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 0][0], o_acc[d4 * 4 + 0][1],
                                        o_acc[d4 * 4 + 0][2], o_acc[d4 * 4 + 0][3], pa0, pa1, v0);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 1][0], o_acc[d4 * 4 + 1][1],
                                        o_acc[d4 * 4 + 1][2], o_acc[d4 * 4 + 1][3], pa0, pa1, v1);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 2][0], o_acc[d4 * 4 + 2][1],
                                        o_acc[d4 * 4 + 2][2], o_acc[d4 * 4 + 2][3], pa0, pa1, v2);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 3][0], o_acc[d4 * 4 + 3][1],
                                        o_acc[d4 * 4 + 3][2], o_acc[d4 * 4 + 3][3], pa0, pa1, v3);
                }
            }
        }
        __syncthreads();
    }

    // ---- Phase 6: Epilogue Normalization & Optional Natural-Log ml_out ----
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const int ep_r_hi     = (tid >> 5) * 16 + ((tid & 31) >> 2);
    const int ep_r_lo     = ep_r_hi + 8;
    const int t           = tid & 3;
    const int ep_q_tok0   = ((int) gridDim.x - 1 - (int) blockIdx.x) * TOK_PER_CTA;
    const int ep_q_tok_hi = ep_q_tok0 + (ep_r_hi / GQA);
    const int ep_q_tok_lo = ep_q_tok0 + (ep_r_lo / GQA);
    if (ep_q_tok_hi < p.N_q) {
        const int hd_hi = kv_h * GQA + (ep_r_hi % GQA);
        float* dst_hi = p.O + ((size_t) ep_q_tok_hi * p.n_head + hd_hi) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_hi[dt * 8 + 2 * t + 0] = o_acc[dt][0] * inv_hi;
            dst_hi[dt * 8 + 2 * t + 1] = o_acc[dt][1] * inv_hi;
        }
        if (p.ml_out && t == 0) {
            const size_t hidx = (size_t) ep_q_tok_hi * p.n_head + hd_hi;
            p.ml_out[hidx * 2 + 0] = (m_hi > -1e30f) ? (m_hi * kLn2) : -INFINITY;
            p.ml_out[hidx * 2 + 1] = l_hi;
        }
    }
    if (ep_q_tok_lo < p.N_q) {
        const int hd_lo = kv_h * GQA + (ep_r_lo % GQA);
        float* dst_lo = p.O + ((size_t) ep_q_tok_lo * p.n_head + hd_lo) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_lo[dt * 8 + 2 * t + 0] = o_acc[dt][2] * inv_lo;
            dst_lo[dt * 8 + 2 * t + 1] = o_acc[dt][3] * inv_lo;
        }
        if (p.ml_out && t == 0) {
            const size_t hidx = (size_t) ep_q_tok_lo * p.n_head + hd_lo;
            p.ml_out[hidx * 2 + 0] = (m_lo > -1e30f) ? (m_lo * kLn2) : -INFINITY;
            p.ml_out[hidx * 2 + 1] = l_lo;
        }
    }
}

// ============================================================================
// Kernel B: QSA Sparse Q8_0 FlashAttention (rows > 16, G in [1..8], D in {64, 128, 256})
//   - Grid: (rows, kv_heads), Block: 128 threads (4 warps x 8 keys = Bc=32 keys/step)
//   - Q[8, D] staged in registers q_reg[C16][2] via ldmatrix.x2 (only top 8 rows active)
//   - Zero-I2F load of K/V into 16 KiB s_KV, LDSM.M88.2 / LDSM.MT88.4 + HMMA.1688.F32.F16
//   - 4-warp online merge in 2 halves of D/2 inside s_KV -> 0 extra HBM workspace!
// ============================================================================
template <int D, bool HYBRID_UVA = false>
__global__ void __launch_bounds__(128, (D == 256) ? 2 : 3)
fattn_q8_fp16tc_qsa_sm75_kernel(FattnQsaParams p) {
    static_assert(D == 64 || D == 128 || D == 256);
    constexpr int Bc  = 32;
    constexpr int NT  = 128;
    constexpr int C16 = D / 16;  // 4, 8, or 16
    constexpr int DT  = D / 8;   // 8, 16, or 32
    constexpr int DT4 = DT / 4;  // 2, 4, or 8

    extern __shared__ uint8_t smem_raw[];
    __half* s_KV = reinterpret_cast<__half*>(smem_raw);  // [32 * D] half (<= 16 KiB)
    __shared__ int   s_cell[Bc];
    __shared__ float s_wm[4][8];
    __shared__ float s_wl[4][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7 (query head index within G)
    const int t    = lane & 3;   // 0..3

    const int qi    = blockIdx.x;
    const int kv_h  = blockIdx.y;
    const int n_ids = p.sel_count[qi];

    // 1. Load Q[G, D] (padded to 8 rows) into XOR-swizzled s_KV, then stage into q_reg[C16][2]
    constexpr int Q_CHUNKS = (8 * D) / 4;
    for (int idx = tid; idx < Q_CHUNKS; idx += NT) {
        const int r  = (idx * 4) / D;
        const int d0 = (idx * 4) % D;
        float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < p.G) {
            qv = *reinterpret_cast<const float4*>(p.Q + ((size_t) qi * p.n_head + (size_t) kv_h * p.G + r) * D + d0);
        }
        const int c8_swz = (d0 >> 3) ^ r;
        __half2* dst = reinterpret_cast<__half2*>(s_KV + r * D + c8_swz * 8 + (d0 & 4));
        dst[0] = __float22half2_rn(make_float2(qv.x, qv.y));
        dst[1] = __float22half2_rn(make_float2(qv.z, qv.w));
    }
    __syncthreads();

    uint32_t q_reg[C16][2];
    const int q_ld_r   = lane & 7;
    const int q_ld_sub = (lane >> 3) & 1;
#pragma unroll
    for (int c16 = 0; c16 < C16; ++c16) {
        const int qc8 = (c16 * 2 + q_ld_sub) ^ q_ld_r;
        ldmatrix_x2_b16(q_reg[c16][0], q_reg[c16][1], s_KV + q_ld_r * D + qc8 * 8);
    }
    __syncthreads();

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_acc[DT][2];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; }

    const int vt_r = lane & 7;
    const int vt_m = lane >> 3;
    int hot_lo = 0;
    if constexpr (HYBRID_UVA) {
        const long long cur_pos = p.at ? *p.at : p.pos;
        const long long lo = cur_pos + (long long) p.hot_margin - (long long) (p.ring_mask + 1);
        hot_lo = (lo > 0) ? (int) lo : 0;
    }

    for (int c0 = 0; c0 < n_ids; c0 += Bc) {
        if (tid < Bc) {
            const int c = c0 + tid;
            int cell = (c < n_ids) ? p.sel_ids[(size_t) qi * p.sel_cap + c] : -1;
            if constexpr (!HYBRID_UVA) {
                if (cell >= 0 && p.ring_mask) cell &= p.ring_mask;
            }
            s_cell[tid] = cell;
        }
        __syncthreads();

        // Phase 1: Zero-I2F Q8_0 -> FP16 Unpack of K[Bc=32, D]
        load_q8_sparse_tile_to_f16_smem<D, Bc, NT, HYBRID_UVA>(
            p.Kc, p.Ks, p.kv_stride, p.sc_stride, p.hKc, p.hKs, p.h_kv_stride, p.h_sc_stride,
            kv_h, p.ring_mask, hot_lo, s_cell, s_KV, tid);
        __syncthreads();

        const int w_k0 = warp * 8;
        const bool active = (c0 + w_k0 < n_ids);
        uint32_t pa0 = 0u;

        if (active) {
            // Phase 2: QK^T (8 keys for this warp via LDSM.x2 + HMMA.1688.F32.F16)
            float s0 = 0.0f, s1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                uint32_t k0, k1;
                const int kr  = w_k0 + q_ld_r;
                const int kc8 = (c16 * 2 + q_ld_sub) ^ (kr & 7);
                ldmatrix_x2_b16(k0, k1, s_KV + kr * D + kc8 * 8);
                mma_m16n8k8_f32_f16(s0, s1, z2, z3, q_reg[c16][0], 0u, k0);
                mma_m16n8k8_f32_f16(s0, s1, z2, z3, q_reg[c16][1], 0u, k1);
            }

            // Phase 3: Online FP32 Softmax (per-warp local!)
            const int gk0 = c0 + w_k0 + 2 * t;
            s0 = (gk0 + 0 < n_ids) ? (s0 * p.scale_log2e) : -INFINITY;
            s1 = (gk0 + 1 < n_ids) ? (s1 * p.scale_log2e) : -INFINITY;
            float m_loc = fmaxf(s0, s1);
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 2));
            const float m_new = fmaxf(m_acc, m_loc);
            if (m_new > -1e30f) {
                const float alpha = (m_acc > -1e30f) ? exp2f(m_acc - m_new) : 0.0f;
                const float p0 = exp2f(s0 - m_new);
                const float p1 = exp2f(s1 - m_new);
                float l_loc = p0 + p1;
                l_loc += __shfl_xor_sync(0xffffffffu, l_loc, 1);
                l_loc += __shfl_xor_sync(0xffffffffu, l_loc, 2);
                l_acc = l_acc * alpha + l_loc;
                m_acc = m_new;
                pa0 = pack_f2_to_h2(p0, p1);
#pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
            }
        }

        // Phase 4: Zero-I2F Q8_0 -> FP16 Unpack of V[Bc=32, D]
        __syncthreads();
        load_q8_sparse_tile_to_f16_smem<D, Bc, NT, HYBRID_UVA>(
            p.Vc, p.Vs, p.kv_stride, p.sc_stride, p.hVc, p.hVs, p.h_kv_stride, p.h_sc_stride,
            kv_h, p.ring_mask, hot_lo, s_cell, s_KV, tid);
        __syncthreads();

        // Phase 5: Hardware Transpose LDSM.MT88.4(V^T) + HMMA.1688.F32.F16
        if (active) {
            const int vr = w_k0 + vt_r;
#pragma unroll
            for (int d4 = 0; d4 < DT4; ++d4) {
                uint32_t v0, v1, v2, v3;
                const int vc8 = (d4 * 4 + vt_m) ^ (vr & 7);
                ldmatrix_x4_trans_b16(v0, v1, v2, v3, s_KV + vr * D + vc8 * 8);
                float z2 = 0.0f, z3 = 0.0f;
                mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 0][0], o_acc[d4 * 4 + 0][1], z2, z3, pa0, 0u, v0);
                mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 1][0], o_acc[d4 * 4 + 1][1], z2, z3, pa0, 0u, v1);
                mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 2][0], o_acc[d4 * 4 + 2][1], z2, z3, pa0, 0u, v2);
                mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 3][0], o_acc[d4 * 4 + 3][1], z2, z3, pa0, 0u, v3);
            }
        }
        __syncthreads();
    }

    // 4-warp online merge in 2 halves of D/2 inside s_KV (exact fit: 4 * 8 * (D/2) * 4B = 16,384 B for D=256!)
    if (t == 0) { s_wm[warp][g] = m_acc; s_wl[warp][g] = l_acc; }
    __syncthreads();

    float* s_o = reinterpret_cast<float*>(s_KV);
    const float m_tot   = fmaxf(fmaxf(s_wm[0][g], s_wm[1][g]), fmaxf(s_wm[2][g], s_wm[3][g]));
    const float w_scale = (m_acc > -1e30f && m_tot > -1e30f) ? exp2f(m_acc - m_tot) : 0.0f;

    float l_tot = 0.0f;
    if (m_tot > -1e30f) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_wm[w][g] > -1e30f) l_tot += s_wl[w][g] * exp2f(s_wm[w][g] - m_tot);
        }
    }
    const float inv_l = (l_tot > 0.f) ? (1.0f / l_tot) : 0.0f;

    constexpr int HALF_D  = D / 2;
    constexpr int HALF_DT = DT / 2;
    float* out_base = (g < p.G) ? (p.out + ((size_t) qi * p.n_head + (size_t) kv_h * p.G + g) * D) : nullptr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float* s_half = s_o + warp * (8 * HALF_D);
#pragma unroll
        for (int dt = 0; dt < HALF_DT; ++dt) {
            const int d_off = dt * 8 + 2 * t;
            s_half[g * HALF_D + d_off + 0] = o_acc[half * HALF_DT + dt][0] * w_scale;
            s_half[g * HALF_D + d_off + 1] = o_acc[half * HALF_DT + dt][1] * w_scale;
        }
        __syncthreads();
        if (warp == 0 && out_base != nullptr) {
#pragma unroll
            for (int dt = 0; dt < HALF_DT; ++dt) {
                const int d_off = dt * 8 + 2 * t;
                const float v0 = (s_o[0 * 8 * HALF_D + g * HALF_D + d_off + 0] +
                                  s_o[1 * 8 * HALF_D + g * HALF_D + d_off + 0]) +
                                 (s_o[2 * 8 * HALF_D + g * HALF_D + d_off + 0] +
                                  s_o[3 * 8 * HALF_D + g * HALF_D + d_off + 0]);
                const float v1 = (s_o[0 * 8 * HALF_D + g * HALF_D + d_off + 1] +
                                  s_o[1 * 8 * HALF_D + g * HALF_D + d_off + 1]) +
                                 (s_o[2 * 8 * HALF_D + g * HALF_D + d_off + 1] +
                                  s_o[3 * 8 * HALF_D + g * HALF_D + d_off + 1]);
                out_base[half * HALF_D + d_off + 0] = v0 * inv_l;
                out_base[half * HALF_D + d_off + 1] = v1 * inv_l;
            }
        }
        __syncthreads();
    }
}

void configure_fattn_attrs_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto cfg = [](auto fn, int smem_b) {
            if (smem_b > 0) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_b);
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 1, 32>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 2, 32>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 4, 32>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<256, 8, 32>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 1, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 2, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 4, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 8, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<64,  1, 64>,  8192);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<64,  2, 64>,  8192);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<64,  4, 64>,  8192);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<64,  8, 64>,  8192);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<256, false>, 16384);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<128, false>,  8192);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<64,  false>,  4096);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<256, true>,  16384);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<128, true>,   8192);
        cfg(fattn_q8_fp16tc_qsa_sm75_kernel<64,  true>,   4096);
        cudaGetLastError();
    });
}

template <int D, int GQA, int Bc>
void launch_dense_gqa(const FattnDenseParams& p, cudaStream_t s) {
    constexpr int Br = 128;
    constexpr int TOK_PER_CTA = Br / GQA;
    const dim3 grid((p.N_q + TOK_PER_CTA - 1) / TOK_PER_CTA, p.kv_heads);
    const size_t smem = (size_t) Bc * D * sizeof(__half);
    fattn_q8_fp16tc_dense_sm75_kernel<D, GQA, Bc><<<grid, 256, smem, s>>>(p);
}

template <int D, int Bc>
bool dispatch_dense_gqa(int G, const FattnDenseParams& p, cudaStream_t s) {
    switch (G) {
        case 1: launch_dense_gqa<D, 1, Bc>(p, s); break;
        case 2: launch_dense_gqa<D, 2, Bc>(p, s); break;
        case 4: launch_dense_gqa<D, 4, Bc>(p, s); break;
        case 8: launch_dense_gqa<D, 8, Bc>(p, s); break;
        default: return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fattn_q8_dense_sm75: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int D>
bool launch_qsa_dim(const float* q, Kvq8 kq8, Kvq8 vq8,
                    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                    float* out, int n_head, int kv_heads, int G, int rows,
                    float scale, int ring_mask, cudaStream_t s,
                    int64_t pos, const long long* at, int hot_margin) {
    const size_t kv_stride = kq8.rs ? kq8.rs : (size_t) kv_heads * D;
    const size_t sc_stride = kq8.ss ? kq8.ss : (kv_stride >> 5);
    const size_t h_kv_stride = kq8.h_rs ? kq8.h_rs : (size_t) kv_heads * D;
    const size_t h_sc_stride = kq8.h_ss ? kq8.h_ss : (h_kv_stride >> 5);
    const size_t smem = (size_t) 32 * D * sizeof(__half);
    const bool hybrid_uva = (kq8.h_codes && kq8.h_scales && vq8.h_codes && vq8.h_scales && ring_mask > 0);
    const FattnQsaParams p{
        q, kq8.codes, kq8.scales, vq8.codes, vq8.scales,
        kq8.h_codes, kq8.h_scales, vq8.h_codes, vq8.h_scales,
        kv_stride, sc_stride, h_kv_stride, h_sc_stride,
        sel_ids, sel_count, out, (long long) pos, at,
        sel_cap, n_head, kv_heads, G, scale * kLog2E, ring_mask, std::max(16, hot_margin)
    };
    if (hybrid_uva)
        fattn_q8_fp16tc_qsa_sm75_kernel<D, true><<<dim3(rows, kv_heads), 128, smem, s>>>(p);
    else
        fattn_q8_fp16tc_qsa_sm75_kernel<D, false><<<dim3(rows, kv_heads), 128, smem, s>>>(p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fattn_q8_qsa_sm75: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

bool fattn_q8_sm75_available() {
    if (!fattn_q8_sm75_enabled()) return false;
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (cached[dev] < 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj == 7 && min == 5) {
            cached[dev] = 1;
            configure_fattn_attrs_once();
        } else {
            cached[dev] = 0;
        }
    }
    return cached[dev] == 1;
}

bool fattn_q8_dense_sm75(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                         float* out, int dim, int n_head, int kv_heads, float scale,
                         void* stream, bool whole, float* ml_out, int ring) {
    if (!fattn_q8_sm75_available()) return false;
    if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales || !out) return false;
    if (n < 16 || pos + n <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (kq8.rs != vq8.rs || kq8.ss != vq8.ss) return false;
    if (ring > 0 && (ring & (ring - 1)) != 0) return false;
    const int ring_mask = (ring > 0) ? (ring - 1) : 0;
    const int G = n_head / kv_heads;
    if (G != 1 && G != 2 && G != 4 && G != 8) return false;

    const size_t kv_stride = kq8.rs ? kq8.rs : (size_t) kv_heads * dim;
    const size_t sc_stride = kq8.ss ? kq8.ss : (kv_stride >> 5);
    const FattnDenseParams p{
        q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, out, ml_out,
        kv_stride, sc_stride, (int) pos, n, (int) (pos + n),
        n_head, kv_heads, scale * kLog2E, ring_mask, whole
    };
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (dim) {
        case 64:  return dispatch_dense_gqa<64,  64>(G, p, s);
        case 128: return dispatch_dense_gqa<128, 64>(G, p, s);
        case 256: return dispatch_dense_gqa<256, 32>(G, p, s);
        default:  return false;
    }
}

bool fattn_q8_qsa_sm75(const float* q, Kvq8 kq8, Kvq8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       float* out, int dim, int n_head, int kv_heads, int rows, float scale,
                       int ring, void* stream,
                       int64_t pos, const long long* at, int hot_margin) {
    if (!fattn_q8_sm75_available()) return false;
    if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales || !sel_ids || !sel_count || !out) return false;
    if (rows <= 16 || sel_cap <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (kq8.rs != vq8.rs || kq8.ss != vq8.ss) return false;
    if (ring > 0 && (ring & (ring - 1)) != 0) return false;
    const int ring_mask = (ring > 0) ? (ring - 1) : 0;
    const int G = n_head / kv_heads;
    if (G < 1 || G > 8) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (dim) {
        case 64:  return launch_qsa_dim<64> (q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads, G, rows, scale, ring_mask, s, pos, at, hot_margin);
        case 128: return launch_qsa_dim<128>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads, G, rows, scale, ring_mask, s, pos, at, hot_margin);
        case 256: return launch_qsa_dim<256>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, n_head, kv_heads, G, rows, scale, ring_mask, s, pos, at, hot_margin);
        default:  return false;
    }
}

}  // namespace strata::poly

#else  // HIP / Metal

namespace strata::poly {
bool fattn_q8_sm75_enabled() { return false; }
bool fattn_q8_sm75_available() { return false; }
bool fattn_q8_dense_sm75(const float*, Kvq8, Kvq8, int64_t, int, float*, int, int, int, float,
                         void*, bool, float*, int) { return false; }
bool fattn_q8_qsa_sm75(const float*, Kvq8, Kvq8, const int32_t*, int, const int32_t*,
                       float*, int, int, int, int, float, int, void*,
                       int64_t, const long long*, int) { return false; }
}  // namespace strata::poly

#endif
