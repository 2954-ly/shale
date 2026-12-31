// Included by iq3_soa_moe.cu alongside the existing SoA tile readers.
// Eight warps pipeline the loads for Gate and Up. Keep both accumulators
// unrounded until SwiGLU, then use the original Q8_1 and fixed-point Down path.
#pragma once

struct GateRaw {
    uint4 qv;
    uint2 sv, qs2, sg2;
    uint16_t dv, qh, sc16, qh16;
    uint8_t sc;
};

template <int T>
__device__ __forceinline__ GateRaw gate_load(const typename SoaTraits<T>::GuTile* Tile, int lr, int lane) {
    GateRaw q;
    int ti = lr * 32 + lane;
    q.dv = lane < 8 ? __ldcs(Tile->d + lr * 8 + lane) : 0;
    if constexpr (T != 22) q.qv = __ldcs(reinterpret_cast<const uint4*>(Tile->qs) + ti);
    if constexpr (T == 21) {
        q.sv = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + ti);
        q.qh = __ldcs(Tile->qh + ti);
        q.sc = __ldcs(Tile->scales + ti);
    } else if constexpr (T == 18)
        q.sv = __ldcs(reinterpret_cast<const uint2*>(Tile->ss) + ti);
    else if constexpr (T == 17)
        q.sc16 = __ldcs(Tile->scales + ti);
    else if constexpr (T == 22) {
        q.qs2 = __ldcs(reinterpret_cast<const uint2*>(Tile->qs) + ti);
        q.sg2 = __ldcs(reinterpret_cast<const uint2*>(Tile->signs) + ti);
        q.qh16 = __ldcs(Tile->qh + ti);
        q.sc16 = __ldcs(Tile->scales + ti);
    }
    return q;
}
// IQ3_S magnitudes are odd. PRMT expands the four signs to byte masks.
__device__ __forceinline__ int iq3s_gate_sign(uint32_t grid4, uint32_t nib) {
    uint32_t signs;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(signs) : "r"(nib * 0x10204080u));
    return (int)(grid4 ^ (signs & 0xfefefefeu));
}
__device__ __forceinline__ int iq3s_gate_m1(uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
                                            const uint32_t* __restrict__ s_grid, const int (&xv)[8]) {
    int s = 0, t = 0;
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu) | ((qh8 << qsh) & 0x100u)];
        const uint32_t g1 = s_grid[bfe_u32(qw, 8, 8) | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8) | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24) | ((qh8 << (qsh - 3)) & 0x100u)];
        s = soa_dp4a(iq3s_gate_sign(g0, bfe_u32(sgn32, sh + 0, 4)), xv[base_j + 0], s);
        t = soa_dp4a(iq3s_gate_sign(g1, bfe_u32(sgn32, sh + 4, 4)), xv[base_j + 1], t);
        s = soa_dp4a(iq3s_gate_sign(g2, bfe_u32(sgn32, sh + 8, 4)), xv[base_j + 2], s);
        t = soa_dp4a(iq3s_gate_sign(g3, bfe_u32(sgn32, sh + 12, 4)), xv[base_j + 3], t);
    };
    step4(qs_lo, 0, 0, 8);
    step4(qs_hi, 4, 16, 4);
    return s + t;
}

template <int M>
__device__ __forceinline__ void iq3s_gate_gu_smem(uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
                                                  const uint32_t* __restrict__ s_grid, const int* __restrict__ s_xq,
                                                  int lane, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu) | ((qh8 << qsh) & 0x100u)];
        const uint32_t g1 = s_grid[bfe_u32(qw, 8, 8) | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[bfe_u32(qw, 16, 8) | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24) | ((qh8 << (qsh - 3)) & 0x100u)];
        const int w0 = iq3s_gate_sign(g0, bfe_u32(sgn32, sh + 0, 4));
        const int w1 = iq3s_gate_sign(g1, bfe_u32(sgn32, sh + 4, 4));
        const int w2 = iq3s_gate_sign(g2, bfe_u32(sgn32, sh + 8, 4));
        const int w3 = iq3s_gate_sign(g3, bfe_u32(sgn32, sh + 12, 4));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int* base = s_xq + t * 512 + lane;
            sumi[t] = soa_dp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = soa_dp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step4(qs_lo, 0, 0, 8);
    step4(qs_hi, 4, 16, 4);
}

template <int T>
__device__ __forceinline__ float gate_raw_m1(const GateRaw& q, int lane, int sb, const uint32_t* __restrict__ s_grid,
                                             const int (&rx0)[8], const int (&rx1)[8], float rdx0, float rdx1) {
    const uint16_t dv = q.dv;
    const float d_sb = __half2float(__ushort_as_half((uint16_t)__shfl_sync(0xffffffffu, (int)dv, sb)));

    if constexpr (T == 21) {
        const uint4 qv = q.qv;
        const uint2 sv = q.sv;
        const uint16_t qh = q.qh;
        const uint8_t sc = q.sc;
        const int s0 = iq3s_gate_m1(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, rx0);
        const int s1 = iq3s_gate_m1(qv.z, qv.w, sv.y, qh >> 8, s_grid, rx1);
        return d_sb * ((float)(1 + 2 * (int)(sc & 0xFu)) * rdx0 * (float)s0 +
                       (float)(1 + 2 * (int)(sc >> 4)) * rdx1 * (float)s1);
    } else if constexpr (T == 18) {
        const uint4 qv = q.qv;
        const uint2 sv = q.sv;
        const int s0 = subblock_dp4a_iq3xxs_m1(qv.x, qv.y, sv.x, s_grid, rx0);
        const int s1 = subblock_dp4a_iq3xxs_m1(qv.z, qv.w, sv.y, s_grid, rx1);
        return d_sb * 0.25f *
               ((float)(1 + 2 * (int)(sv.x >> 28)) * rdx0 * (float)s0 +
                (float)(1 + 2 * (int)(sv.y >> 28)) * rdx1 * (float)s1);
    } else if constexpr (T == 16) {
        const uint4 qv = q.qv;
        const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
        const int s0 = subblock_dp4a_iq2xxs_m1(qv.x, qv.y, g2, rx0);
        const int s1 = subblock_dp4a_iq2xxs_m1(qv.z, qv.w, g2, rx1);
        const int q0 = (s0 * ((int)(qv.y >> 27) | 1)) / 8;
        const int q1 = (s1 * ((int)(qv.w >> 27) | 1)) / 8;
        return d_sb * (rdx0 * (float)q0 + rdx1 * (float)q1);
    } else if constexpr (T == 17) {
        const uint4 qv = q.qv;
        const uint16_t sc16 = q.sc16;
        const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
        int s0_lo = 0, s0_hi = 0, s1_lo = 0, s1_hi = 0;
        subblock_dp4a_iq2xs_m1(qv.x, qv.y, g2, rx0, s0_lo, s0_hi);
        subblock_dp4a_iq2xs_m1(qv.z, qv.w, g2, rx1, s1_lo, s1_hi);
        const int sc0 = (int)(sc16 & 0xFFu), sc1 = (int)(sc16 >> 8);
        const int q0 = (s0_lo * (sc0 & 0xF) + s0_hi * (sc0 >> 4) + (s0_lo + s0_hi) / 2) / 4;
        const int q1 = (s1_lo * (sc1 & 0xF) + s1_hi * (sc1 >> 4) + (s1_lo + s1_hi) / 2) / 4;
        return d_sb * (rdx0 * (float)q0 + rdx1 * (float)q1);
    } else {
        const uint2 qs2 = q.qs2;
        const uint2 sg2 = q.sg2;
        const uint16_t qh16 = q.qh16;
        const uint16_t sc16 = q.sc16;
        const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
        int s0_lo = 0, s0_hi = 0, s1_lo = 0, s1_hi = 0;
        subblock_dp4a_iq2s_m1(qs2.x, sg2.x, qh16 & 0xFFu, g2, rx0, s0_lo, s0_hi);
        subblock_dp4a_iq2s_m1(qs2.y, sg2.y, qh16 >> 8, g2, rx1, s1_lo, s1_hi);
        const int sc0 = (int)(sc16 & 0xFFu), sc1 = (int)(sc16 >> 8);
        const int q0 = (s0_lo * (sc0 & 0xF) + s0_hi * (sc0 >> 4) + (s0_lo + s0_hi) / 2) / 4;
        const int q1 = (s1_lo * (sc1 & 0xF) + s1_hi * (sc1 >> 4) + (s1_lo + s1_hi) / 2) / 4;
        return d_sb * (rdx0 * (float)q0 + rdx1 * (float)q1);
    }
}

template <int T, int M>
__device__ __forceinline__ void gate_raw_smem(const GateRaw& q, int lane, int sb, int b0, int b1,
                                              const uint32_t* __restrict__ s_grid, const int* __restrict__ s_xq,
                                              const float* __restrict__ s_dx, int dx_stride, float (&out)[M]) {
    const uint16_t dv = q.dv;
    const float d_sb = __half2float(__ushort_as_half((uint16_t)__shfl_sync(0xffffffffu, (int)dv, sb)));

    if constexpr (T == 21 || T == 18 || T == 16) {
        const uint4 qv = q.qv;
        float dw0, dw1;
        int s0[M] = {}, s1[M] = {};
        if constexpr (T == 21) {
            const uint2 sv = q.sv;
            const uint16_t qh = q.qh;
            const uint8_t sc = q.sc;
            dw0 = d_sb * (float)(1 + 2 * (int)(sc & 0xFu));
            dw1 = d_sb * (float)(1 + 2 * (int)(sc >> 4));
            iq3s_gate_gu_smem<M>(qv.x, qv.y, sv.x, qh & 0xFFu, s_grid, s_xq, lane, s0);
            iq3s_gate_gu_smem<M>(qv.z, qv.w, sv.y, qh >> 8, s_grid, s_xq + 256, lane, s1);
        } else if constexpr (T == 18) {
            const uint2 sv = q.sv;
            dw0 = d_sb * 0.25f * (float)(1 + 2 * (int)(sv.x >> 28));
            dw1 = d_sb * 0.25f * (float)(1 + 2 * (int)(sv.y >> 28));
            subblock_dp4a_iq3xxs_gu_smem<M>(qv.x, qv.y, sv.x, s_grid, s_xq, lane, s0);
            subblock_dp4a_iq3xxs_gu_smem<M>(qv.z, qv.w, sv.y, s_grid, s_xq + 256, lane, s1);
        } else {
            const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
            const int ls0 = (int)(qv.y >> 27) | 1;
            const int ls1 = (int)(qv.w >> 27) | 1;
            subblock_dp4a_iq2xxs_gu_smem<M>(qv.x, qv.y, g2, s_xq, lane, s0);
            subblock_dp4a_iq2xxs_gu_smem<M>(qv.z, qv.w, g2, s_xq + 256, lane, s1);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = d_sb * (s_dx[t * dx_stride + b0] * (float)((s0[t] * ls0) / 8) +
                                 s_dx[t * dx_stride + b1] * (float)((s1[t] * ls1) / 8));
            }
            return;
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[t] = dw0 * s_dx[t * dx_stride + b0] * (float)s0[t] + dw1 * s_dx[t * dx_stride + b1] * (float)s1[t];
        }
    } else {
        const uint2* g2 = reinterpret_cast<const uint2*>(s_grid);
        int s0_lo[M] = {}, s0_hi[M] = {}, s1_lo[M] = {}, s1_hi[M] = {};
        uint16_t sc16;
        if constexpr (T == 17) {
            const uint4 qv = q.qv;
            sc16 = q.sc16;
            subblock_dp4a_iq2xs_gu_smem<M>(qv.x, qv.y, g2, s_xq, lane, s0_lo, s0_hi);
            subblock_dp4a_iq2xs_gu_smem<M>(qv.z, qv.w, g2, s_xq + 256, lane, s1_lo, s1_hi);
        } else {
            const uint2 qs2 = q.qs2;
            const uint2 sg2 = q.sg2;
            const uint16_t qh16 = q.qh16;
            sc16 = q.sc16;
            subblock_dp4a_iq2s_gu_smem<M>(qs2.x, sg2.x, qh16 & 0xFFu, g2, s_xq, lane, s0_lo, s0_hi);
            subblock_dp4a_iq2s_gu_smem<M>(qs2.y, sg2.y, qh16 >> 8, g2, s_xq + 256, lane, s1_lo, s1_hi);
        }
        const int sc0 = (int)(sc16 & 0xFFu), sc1 = (int)(sc16 >> 8);
        const int ls00 = sc0 & 0xF, ls01 = sc0 >> 4, ls10 = sc1 & 0xF, ls11 = sc1 >> 4;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int q0 = (s0_lo[t] * ls00 + s0_hi[t] * ls01 + (s0_lo[t] + s0_hi[t]) / 2) / 4;
            const int q1 = (s1_lo[t] * ls10 + s1_hi[t] * ls11 + (s1_lo[t] + s1_hi[t]) / 2) / 4;
            out[t] = d_sb * (s_dx[t * dx_stride + b0] * (float)q0 + s_dx[t * dx_stride + b1] * (float)q1);
        }
    }
}

template <int GU_T, int DN_T, bool FOLD = false>
__global__ void __launch_bounds__(256, 3)
    persistent_gate_up_sm75(const void* const* __restrict__ table, size_t down_offset,
                            const MoeLptGroups* __restrict__ grp, const float* __restrict__ wts,
                            const Q81Blk* __restrict__ x_tok, float clamp_limit, int n_used,
                            int32_t* __restrict__ out_i32) {
    static_assert(moe_soa_type_any(GU_T) && moe_soa_type_any(DN_T));
    constexpr bool kSameFmt = (GU_T == DN_T);
    constexpr int kGridGu = SoaTraits<GU_T>::kGridWords;
    constexpr int kGridDn = kSameFmt ? 4 : SoaTraits<DN_T>::kGridWords;
    constexpr int kSliceSb = 2; // S = 8 -> 64 rows = 2 subblocks of 32

    using GuTileT = typename SoaTraits<GU_T>::GuTile;
    using DnTileT = typename SoaTraits<DN_T>::DnTile;

    // Two sets of four warps cover the low and high eight rows of each Gate/Up tile.
    __shared__ uint32_t s_grid_gu[kGridGu];
    __shared__ uint32_t s_grid_dn[kGridDn];
    __shared__ int s_xq[4 * 512];                        // 8,192 B bank-free x for m=2..4
    __shared__ float s_dx[4 * 64];                       // 1,024 B
    __shared__ float s_h_buf[4][kSliceSb][32];           // 1,024 B
    __shared__ alignas(16) int4 s_hq4[4 * kSliceSb * 2]; //   256 B (locked-in-SMEM h_q8!)
    __shared__ float s_hd[4 * kSliceSb];                 //    32 B
    __shared__ float s_up_buf[4][kSliceSb][32];
    __shared__ int s_task;

    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    // Stage codebook(s) ONCE per persistent CTA!
    if (tid < 128) soa_load_grid128<GU_T>(s_grid_gu, tid);
    if constexpr (!kSameFmt) {
        if (tid < 128) soa_load_grid128<DN_T>(s_grid_dn, tid);
    }
    __syncthreads();

    const uint32_t* s_gu_grid = s_grid_gu;
    const uint32_t* s_dn_grid = kSameFmt ? s_grid_gu : s_grid_dn;

    const int U = grp->count;
    const int total_tasks = U * 8;
    // Split independent sums between half warps. The first exchange also moves
    // each partial to its owner, preserving the original XOR reduction tree.
    auto fold_pair = [&](float x, float y, int bit) {
        const bool upper = (lane & bit) != 0;
        return (upper ? y : x) + __shfl_xor_sync(0xffffffffu, upper ? x : y, bit);
    };
    auto finish_sum = [&](float x, int bit) {
#pragma unroll
        for (int b = bit; b > 0; b >>= 1) x += __shfl_xor_sync(0xffffffffu, x, b);
        return x;
    };
    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;

    auto quant_to_hq4 = [&](int t, int sb_loc) {
        const float h = swiglu_clamp_val(s_h_buf[t][sb_loc][lane], s_up_buf[t][sb_loc][lane], clamp_limit);
        const float amax = warp_max(fabsf(h));
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qi = q8_1_quant(h, d, amax);
        if constexpr (FOLD) {
            reinterpret_cast<int8_t*>(s_hq4)[(t * kSliceSb + sb_loc) * 32 + lane] = qi;
        } else {
            const uint32_t qb = (uint32_t)qi & 0xFFu;
            const uint32_t b_1 = __shfl_down_sync(0xffffffffu, qb, 1);
            const uint32_t b_2 = __shfl_down_sync(0xffffffffu, qb, 2);
            const uint32_t b_3 = __shfl_down_sync(0xffffffffu, qb, 3);
            const int packed = (int)(qb | (b_1 << 8) | (b_2 << 16) | (b_3 << 24));
            if ((lane & 3) == 0) {
                reinterpret_cast<int*>(s_hq4)[(t * kSliceSb + sb_loc) * 8 + (lane >> 2)] = packed;
            }
        }
        if (lane == 0) s_hd[t * kSliceSb + sb_loc] = __half2float(__float2half(d));
    };

    int* work_ctr_ptr = const_cast<int*>(&grp->work_ctr);

    // Static first wave, then steal remaining slices from the LPT queue.
    int task = blockIdx.x;
    while (task < total_tasks) {
        const int g_idx = task >> 3;
        const int sl = task & 7;
        const int cur_e = grp->expert[g_idx];
        const int cur_m = (int)grp->n[g_idx];

        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(table[cur_e]);
        const GuTileT* gu_tiles = reinterpret_cast<const GuTileT*>(exp_base);
        const DnTileT* dn_base = reinterpret_cast<const DnTileT*>(exp_base + down_offset) + sl * 32;
        const uint16_t* dn_d_all =
            reinterpret_cast<const uint16_t*>(reinterpret_cast<const DnTileT*>(exp_base + down_offset) + 8 * 32);
        const uint16_t* d_ptr = dn_d_all + (sl >> 2) * kDownOut;
        const int it_shift = sl;

        auto run_slice = [&](auto m_tag) {
            constexpr int M_TOK = decltype(m_tag)::value;
            const int active_m = (M_TOK == 4) ? cur_m : M_TOK;
            if constexpr (M_TOK == 1) {
                const int slot0 = (int)grp->slot[g_idx][0];
                const int tok0 = slot0 / n_used;
                const Q81Blk* xe = x_tok + (size_t)tok0 * 64u;
                float rdx0, rdx1;
                int rx0[8], rx1[8];
                if constexpr (FOLD) {
                    // Load all 64 Q8_1 blocks once for the eight warps sharing this token.
                    static_assert(sizeof(Q81Blk) == 9 * sizeof(int));
                    const int* words = reinterpret_cast<const int*>(xe);
                    s_xq[tid] = __ldg(words + tid);
                    s_xq[tid + 256] = __ldg(words + tid + 256);
                    if (tid < 64) s_xq[tid + 512] = __ldg(words + tid + 512);
                    __syncthreads();
                    const int* row = s_xq + lane * 18;
                    rdx0 = __half2float(__ushort_as_half((uint16_t)row[0]));
                    rdx1 = __half2float(__ushort_as_half((uint16_t)row[9]));
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        rx0[j] = row[j + 1];
                        rx1[j] = row[j + 10];
                    }
                } else {
                    rdx0 = __low2float(__ldg(&xe[b0].ds));
                    rdx1 = __low2float(__ldg(&xe[b1].ds));
                    const int* p0 = reinterpret_cast<const int*>(xe[b0].qs);
                    const int* p1 = reinterpret_cast<const int*>(xe[b1].qs);
    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        rx0[j] = __ldg(p0 + j);
                        rx1[j] = __ldg(p1 + j);
                    }
                }

                const GuTileT* Tg = gu_tiles + sl * 8 + (warp & 3);
                const GuTileT* Tu = Tg + 4;
                const int begin = (warp >> 2) * 8;
                auto compute = [&](const GateRaw& g, const GateRaw& u, int lr) {
                    const float gval = gate_raw_m1<GU_T>(g, lane, sb, s_gu_grid, rx0, rx1, rdx0, rdx1);
                    const float uval = gate_raw_m1<GU_T>(u, lane, sb, s_gu_grid, rx0, rx1, rdx0, rdx1);
                    const int row = (warp & 1) * 16 + lr;
                    if constexpr (FOLD) {
                        const float sum = finish_sum(fold_pair(gval, uval, 16), 8);
                        if ((lane & 15) == 0)
                            (lane == 0 ? s_h_buf : s_up_buf)[0][(warp & 3) >> 1][row] = sum;
                    } else {
                        const float gate = warp_sum(gval), up = warp_sum(uval);
                        if (lane == 0) {
                            s_h_buf[0][(warp & 3) >> 1][row] = gate;
                            s_up_buf[0][(warp & 3) >> 1][row] = up;
                        }
                    }
                };
                GateRaw g = gate_load<GU_T>(Tg, begin, lane);
                GateRaw u = gate_load<GU_T>(Tu, begin, lane);
#pragma unroll 1
                for (int j = 0; j < 7; j++) {
                    GateRaw gn = gate_load<GU_T>(Tg, begin + j + 1, lane);
                    GateRaw un = gate_load<GU_T>(Tu, begin + j + 1, lane);
                    compute(g, u, begin + j);
                    g = gn;
                    u = un;
                }
                compute(g, u, begin + 7);
            } else {
                for (int idx = tid; idx < active_m * 64; idx += 256) {
                    const int t = idx >> 6;
                    const int b = idx & 63;
                    const int l = b >> 1;
                    const int h = b & 1;
                    const int tok_t = (int)grp->slot[g_idx][t] / n_used;
                    const Q81Blk& blk = x_tok[(size_t)tok_t * 64u + b];
                    s_dx[idx] = __low2float(__ldg(&blk.ds));
                    const int* p = reinterpret_cast<const int*>(blk.qs);
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_xq[(t * 2 + h) * 256 + j * 32 + l] = __ldg(p + j);
                }
                __syncthreads();

                const GuTileT* Tg = gu_tiles + sl * 8 + (warp & 3);
                const GuTileT* Tu = Tg + 4;
                auto do_gu_pass = [&](const GateRaw& q, int lr, bool is_up) {
                    float acc[M_TOK];
                    gate_raw_smem<GU_T, M_TOK>(q, lane, sb, b0, b1, s_gu_grid, s_xq, s_dx, 64, acc);
                    if constexpr (FOLD) {
                        // Lanes 0,16,8,24 own tokens 0,1,2,3. The padded lane never writes.
                        float sum = fold_pair(acc[0], acc[1], 16);
                        int token = lane >> 4;
                        if constexpr (M_TOK == 4) {
                            sum = fold_pair(sum, fold_pair(acc[2], acc[3], 16), 8);
                            token |= (lane >> 2) & 2;
                        }
                        sum = finish_sum(sum, 16 / M_TOK);
                        if ((lane & (32 / M_TOK - 1)) == 0 && token < active_m)
                            (is_up ? s_up_buf : s_h_buf)[token][(warp & 3) >> 1][(warp & 1) * 16 + lr] = sum;
                    } else {
    #pragma unroll
                        for (int t = 0; t < M_TOK; ++t) {
                            if (M_TOK < 4 || t < active_m) {
                                const float val = warp_sum(acc[t]);
                                if (lane == 0) {
                                    float& dst_h = (is_up ? s_up_buf : s_h_buf)[t][(warp & 3) >> 1][(warp & 1) * 16 + lr];
                                    dst_h = val;
                                }
                            }
                        }
                    }
                };
                const int begin = (warp >> 2) * 8;
                GateRaw g = gate_load<GU_T>(Tg, begin, lane);
#pragma unroll 1
                for (int j = 0; j < 7; j++) {
                    GateRaw u = gate_load<GU_T>(Tu, begin + j, lane);
                    do_gu_pass(g, begin + j, false);
                    g = gate_load<GU_T>(Tg, begin + j + 1, lane);
                    do_gu_pass(u, begin + j, true);
                }
                GateRaw u = gate_load<GU_T>(Tu, begin + 7, lane);
                do_gu_pass(g, begin + 7, false);
                do_gu_pass(u, begin + 7, true);
            }
            // Phase 1b: In-SMEM Q8_1 quantization (h_q8 stays in SMEM!)
            __syncthreads();
            if constexpr (FOLD) {
                if ((warp >> 1) < active_m) quant_to_hq4(warp >> 1, warp & 1);
            } else if (warp < 2) {
#pragma unroll
                for (int t = 0; t < M_TOK; ++t) {
                    if (M_TOK < 4 || t < active_m) quant_to_hq4(t, warp);
                }
            }
            __syncthreads();

            // Phase 2: Down slice -> weighted atomicAdd directly to L2-resident out (slice-rotated!)
            int tok_r[M_TOK];
            float rw_r[M_TOK];
#pragma unroll
            for (int t = 0; t < M_TOK; ++t) {
                if (M_TOK < 4 || t < active_m) {
                    const int slot_t = (int)grp->slot[g_idx][t];
                    tok_r[t] = slot_t / n_used;
                    rw_r[t] = wts[slot_t];
                } else {
                    tok_r[t] = 0;
                    rw_r[t] = 0.f;
                }
            }

            const int lr64 = (warp & 1) * 32 + lane;
            const int w_hi = warp >> 1;

            if constexpr (M_TOK == 1) {
                // Prefetch the next Down tile before consuming the current one.
                int it0 = it_shift & 7;
                int t64_0 = it0 * 4 + w_hi;
                int row_0 = t64_0 * 64 + lr64;
                DnRaw<DN_T> cur = load_dn_raw<DN_T>(dn_base + t64_0, lr64, d_ptr, row_0);

                auto emit_dn = [&](int row_out, const DnRaw<DN_T>& raw) {
                    float acc[1];
                    eval_dn_raw<DN_T, 1>(raw, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc);
                    const float val = rw_r[0] * acc[0];
                    atomicAdd(out_i32 + (size_t)tok_r[0] * kDownOut + row_out, __float2int_rn(val * kMoeDetFixScale));
                };

#pragma unroll 1
                for (int it_raw = 0; it_raw < 7; ++it_raw) {
                    const int it1 = (it_raw + 1 + it_shift) & 7;
                    const int t64_1 = it1 * 4 + w_hi;
                    const int row_1 = t64_1 * 64 + lr64;
                    const DnRaw<DN_T> nxt = load_dn_raw<DN_T>(dn_base + t64_1, lr64, d_ptr, row_1);
                    emit_dn(row_0, cur);
                    row_0 = row_1;
                    cur = nxt;
                }
                emit_dn(row_0, cur);
            } else {
#pragma unroll 1
                for (int it_raw = 0; it_raw < 8; ++it_raw) {
                    const int it = (it_raw + it_shift) & 7;
                    const int t64 = it * 4 + w_hi;
                    const int row = t64 * 64 + lr64;
                    const DnRaw<DN_T> raw = load_dn_raw<DN_T>(dn_base + t64, lr64, d_ptr, row);
                    float acc[M_TOK];
                    eval_dn_raw<DN_T, M_TOK>(raw, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc);
#pragma unroll
                    for (int t = 0; t < M_TOK; ++t) {
                        if (M_TOK < 4 || t < active_m) {
                            const float val = rw_r[t] * acc[t];
                            atomicAdd(out_i32 + (size_t)tok_r[t] * kDownOut + row,
                                      __float2int_rn(val * kMoeDetFixScale));
                        }
                    }
                }
            }
            __syncthreads();
        };

        if (cur_m == 1)
            run_slice(std::integral_constant<int, 1>{});
        else if (cur_m == 2)
            run_slice(std::integral_constant<int, 2>{});
        else
            run_slice(std::integral_constant<int, 4>{});
        if (total_tasks <= gridDim.x) break;
        if (!tid) s_task = gridDim.x + atomicAdd(work_ctr_ptr, 1);
        __syncthreads();
        task = s_task;
    }
}