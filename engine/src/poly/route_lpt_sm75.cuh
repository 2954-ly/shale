// Shared by the standalone router and Qwen4's fused router + shared expert grid.
// Block zero performs top-8 selection and LPT grouping. The next nzb blocks
// clear the accumulation buffer. Other blocks in a fused grid do not enter here.
// Include after the local warp_sum and WARP definitions.
#pragma once

#include <cfloat>

template <typename Groups>
static __device__ __forceinline__ void
route_lpt_block(const float* __restrict__ logits, int n_expert, int n_used, int rows,
                                    int32_t* __restrict__ ids, float* __restrict__ w,
                                    Groups* __restrict__ out, uint4* __restrict__ zero_u4, int n_u4, int nzb) {
    const int tid = int(threadIdx.x);
    if (blockIdx.x > 0) {
        const int zb = int(blockIdx.x) - 1;
        const int stride = nzb * 256;
        for (int i = zb * 256 + tid; i < n_u4; i += stride) {
            zero_u4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    __shared__ int32_t  se[64];
    __shared__ uint64_t s_emask[256];
    __shared__ uint32_t s_m4[2], s_m3[2], s_m2[2], s_m1[2];
    __shared__ uint8_t  s_grp[64];

    const int row = tid >> 5;
    const int lane = tid & 31;
    const int count = rows * n_used;

    s_emask[tid] = 0ULL;
    if (tid == 0) out->work_ctr = 0;
    if (tid < 64) se[tid] = -1;
    __syncthreads();

    if (row < rows) {
        const float* lg = logits + size_t(row) * n_expert;
        float p[8];
        float mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = lane + k * WARP;
            p[k] = e < n_expert ? lg[e] : -INFINITY;
            mx = fmaxf(mx, p[k]);
        }
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o, WARP));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            p[k] = lane + k * WARP < n_expert ? expf(p[k] - mx) : 0.0f;
            sum += p[k];
        }
        const float inv = 1.0f / warp_sum(sum);
        float pick[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            p[k] *= inv;
            pick[k] = lane + k * WARP < n_expert ? p[k] : -INFINITY;
        }
        // Guard non-finite router scores (issue #6/#8): keep every valid expert above -INFINITY so the pick never
        // ends with at == n_expert (an out-of-range id corrupts the host expert table -> CUDA context loss).
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = lane + k * WARP;
            if (e < n_expert && !(pick[k] > -INFINITY)) {
                pick[k] = -FLT_MAX;
                p[k] = 0.0f;
            }
        }
        float wsum = 0.0f, mine = 0.0f;
        int my_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float best = -INFINITY;
            int at = n_expert;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (pick[k] > best) best = pick[k], at = lane + k * WARP;
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) {
                const float b = __shfl_xor_sync(0xffffffff, best, o, WARP);
                const int a = __shfl_xor_sync(0xffffffff, at, o, WARP);
                if (b > best || (b == best && a < at)) best = b, at = a;
            }
            if (at >= n_expert) at = j < n_expert ? j : 0;
            float pw = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (lane + k * WARP == at) pw = p[k], pick[k] = -INFINITY;
            pw = __shfl_sync(0xffffffff, pw, at % WARP, WARP);
            if (!isfinite(pw)) pw = 0.0f;
            wsum += pw;
            if (lane == j) mine = pw, my_id = at;
        }
        if (lane < n_used) {
            const float v = mine / fmaxf(wsum, 6.103515625e-5f);
            const int idx = row * n_used + lane;
            ids[idx] = my_id;
            w[idx] = v;
            se[idx] = my_id;
            atomicOr(reinterpret_cast<unsigned long long*>(&s_emask[my_id]), 1ULL << idx);
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int warp = tid >> 5;
        int prev = 0, lead = tid, is_lead = 0, n_g = 0;
        if (tid < count) {
            const int32_t e = se[tid];
            const uint64_t mask = s_emask[e];
            const uint64_t below_me = (tid == 0) ? 0ULL : ((1ULL << tid) - 1ULL);
            prev = __popcll(mask & below_me);
            if ((prev & 3) == 0) {
                is_lead = 1;
                lead = tid;
                const int rem = __popcll(mask >> tid);
                n_g = rem < 4 ? rem : 4;
            } else {
                const int grp_base = prev & ~3;
                uint64_t m = mask;
                for (int c = 0; c < grp_base; ++c) m &= (m - 1ULL);
                lead = __ffsll((long long) m) - 1;
            }
        }
        const uint32_t b4 = __ballot_sync(0xffffffffu, is_lead && n_g == 4);
        const uint32_t b3 = __ballot_sync(0xffffffffu, is_lead && n_g == 3);
        const uint32_t b2 = __ballot_sync(0xffffffffu, is_lead && n_g == 2);
        const uint32_t b1 = __ballot_sync(0xffffffffu, is_lead && n_g == 1);
        if (lane == 0) {
            s_m4[warp] = b4;
            s_m3[warp] = b3;
            s_m2[warp] = b2;
            s_m1[warp] = b1;
        }
        __syncthreads();
        const uint64_t m4 = (uint64_t) s_m4[0] | ((uint64_t) s_m4[1] << 32);
        const uint64_t m3 = (uint64_t) s_m3[0] | ((uint64_t) s_m3[1] << 32);
        const uint64_t m2 = (uint64_t) s_m2[0] | ((uint64_t) s_m2[1] << 32);
        const uint64_t m1 = (uint64_t) s_m1[0] | ((uint64_t) s_m1[1] << 32);
        const int c4 = __popcll(m4);
        const int c3 = __popcll(m3);
        const int c2 = __popcll(m2);
        const int c1 = __popcll(m1);
        if (tid == 0) out->count = c4 + c3 + c2 + c1;
        if (is_lead) {
            const uint64_t below = tid == 0 ? 0ULL : ((1ULL << tid) - 1ULL);
            int g = 0;
            if      (n_g == 4) g = __popcll(m4 & below);
            else if (n_g == 3) g = c4 + __popcll(m3 & below);
            else if (n_g == 2) g = c4 + c3 + __popcll(m2 & below);
            else               g = c4 + c3 + c2 + __popcll(m1 & below);
            s_grp[tid] = (uint8_t) g;
            out->expert[g] = se[tid];
            out->n[g] = (uint8_t) n_g;
        }
        __syncthreads();
        if (tid < count) {
            out->slot[s_grp[lead]][prev & 3] = (uint8_t) tid;
        }
    } else {
        __syncthreads();
        __syncthreads();
    }
}
