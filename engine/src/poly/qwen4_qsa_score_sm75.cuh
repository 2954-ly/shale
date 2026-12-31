// Included inside qwen4.cu's anonymous namespace (CUDA only).
// One warp scores 16 keys. The eight MMA columns represent four heads of two
// consecutive tokens. Lanes for a padded key or query must participate in MMA.
// HMMA rounds Q to half, unlike the ordinary FP16-pool scorer, so it is opt-in.
#pragma once

template<int ROWS, typename ScoreT>
__global__ void __launch_bounds__(128)
q4_qsa_hmma_sm75(const float* __restrict__ idx_q, const void* __restrict__ idx_pool,
                                  ScoreT* __restrict__ score, int stride, int blocks, long long pos,
                                  const long long* __restrict__ at) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(ROWS >= 1 && ROWS <= 8);
    constexpr int pairs = (ROWS + 1) / 2;
    const int lane = threadIdx.x & 31;
    const int row = lane >> 2, col = lane & 3;
    const int start = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 16;
    if (start >= blocks) return;
    const long long p = at ? at[0] : pos;
    const int valid = min(blocks, int((p + ROWS) / 4));
    if (start >= valid) {
        for (int i = lane; i < 16 * ROWS; i += 32) {
            const int b = start + i % 16;
            if (b < blocks) score[(i / 16) * stride + b] = q4_encode_score<ScoreT>(0.f, false);
        }
        return;
    }

    float sums[pairs][4] = {};
    const uint4* k4 = reinterpret_cast<const uint4*>(idx_pool);
    const float4* q4 = reinterpret_cast<const float4*>(idx_q);
#pragma unroll
    for (int seg = 0; seg < 4; ++seg) {
        // Tail lanes must still participate in every warp-wide MMA and shuffle.
        uint4 keys[2];
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int key = start + row + z * 8;
            keys[z] = __ldcs(k4 + (key < valid ? key : start) * 16 + seg * 4 + col);
        }
#pragma unroll
        for (int pair = 0; pair < pairs; ++pair) {
            const int h = pair * 8 + row;
            const float4* ptr = q4 + (h < ROWS * 4 ? h : 0) * 32 + seg * 8 + col * 2;
            const float4 a = __ldg(ptr), b = __ldg(ptr + 1);
            const __half2 qpack[4] = {
                __floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
                __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)};
            auto& s = sums[pair];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t k0 = reinterpret_cast<const uint32_t*>(&keys[0])[u];
                const uint32_t k1 = reinterpret_cast<const uint32_t*>(&keys[1])[u];
                const uint32_t q = *reinterpret_cast<const uint32_t*>(&qpack[u]);
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                             : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                             : "r"(k0), "r"(k1), "r"(q));
            }
        }
    }
#pragma unroll
    for (int pair = 0; pair < pairs; ++pair) {
        const int t = pair * 2 + (col >> 1);
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int b = start + row + 8 * z;
            const auto& s = sums[pair];
            float v = fmaxf(0.f, s[z * 2]) + fmaxf(0.f, s[z * 2 + 1]);
            v += __shfl_xor_sync(0xffffffff, v, 1);
            // Scalar stores also work with an odd score stride.
            if (!(col & 1) && t < ROWS && b < blocks)
                score[t * stride + b] = q4_encode_score<ScoreT>(v * rsqrtf(128.f), b < (p + t + 1) / 4);
        }
    }
#endif
}

template <int ROWS, typename ScoreT = float>
__global__ void __launch_bounds__(256)
q4_qsa_imma_sm75(const float* __restrict__ idx_q, const int8_t* __restrict__ pool_q,
                               const uint16_t* __restrict__ pool_s, ScoreT* __restrict__ score,
                               int score_stride, int max_blocks, int dim, long long pos, const long long* __restrict__ at) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ alignas(16) int8_t s_q[ROWS][4][128];
    __shared__ float s_qs[ROWS][4];

    static_assert(ROWS >= 1 && ROWS <= 8);
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int g = lane >> 2;
    const int col = lane & 3;
    const int first = int(blockIdx.x) * 128 + warp * 16;
    const long long p = at ? at[0] : pos;
    const int valid = min(max_blocks, int((p + ROWS) / 4));
    // Only a whole CTA can exit before the shared query barrier.
    if (int(blockIdx.x) * 128 >= valid) {
        for (int k = lane; k < ROWS * 16; k += 32) {
            const int b = first + k % 16;
            if (b < max_blocks) score[(k / 16) * score_stride + b] = q4_encode_score<ScoreT>(0.0f, false);
        }
        return;
    }
    q4_qsa_pack_queries<ROWS>(idx_q, s_q, s_qs, warp, lane);
    __syncthreads();

    if (first >= valid) {
        for (int k = lane; k < ROWS * 16; k += 32) {
            const int b = first + k % 16;
            if (b < max_blocks) score[(k / 16) * score_stride + b] = q4_encode_score<ScoreT>(0.0f, false);
        }
        return;
    }
    constexpr int pairs = (ROWS + 1) / 2;
    int dots[2][pairs][2] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint4 a[2];
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int b = first + g + 8 * z;
            a[z] = __ldcs(reinterpret_cast<const uint4*>(pool_q) + (b < valid ? b : first) * 8 + j * 4 + col);
        }
#pragma unroll
        for (int t = 0; t < pairs; ++t) {
            const int h = t * 8 + g;
            const uint4 q = *reinterpret_cast<const uint4*>(&s_q[h < ROWS * 4 ? h / 4 : 0][h & 3][j * 64 + 16 * col]);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    auto& s = dots[z][t];
                    const uint32_t av = reinterpret_cast<const uint32_t*>(&a[z])[u];
                    const uint32_t qv = reinterpret_cast<const uint32_t*>(&q)[u];
                    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                                 : "+r"(s[0]), "+r"(s[1]) : "r"(av), "r"(qv));
                }
            }
        }
    }
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int b = first + g + 8 * z;
        const float ks = __half2float(__ushort_as_half(__ldg(pool_s + (b < valid ? b : first))));
#pragma unroll
        for (int t = 0; t < pairs; ++t) {
            const int r = t * 2 + (col >> 1);
            const int h = (col & 1) * 2;
            const float lo = float(dots[z][t][0]) * (s_qs[r < ROWS ? r : 0][h] * ks);
            const float hi = float(dots[z][t][1]) * (s_qs[r < ROWS ? r : 0][h + 1] * ks);
            const float v0 = lo > 0.f ? lo : 0.f;
            const float v1 = hi > 0.f ? hi : 0.f;
            // Preserve DP4A left-to-right head reduction, including both shuffles.
            const float v2 = __shfl_xor_sync(0xffffffffu, v0, 1);
            const float v3 = __shfl_xor_sync(0xffffffffu, v1, 1);
            if ((col & 1) == 0 && r < ROWS && b < max_blocks)
                score[r * score_stride + b] = q4_encode_score<ScoreT>(((v0 + v1) + v2 + v3) * rsqrtf(float(dim)), b < (p + r + 1) / 4);
        }
    }
#endif
}
