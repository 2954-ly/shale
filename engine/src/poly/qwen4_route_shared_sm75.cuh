// Included by qwen4.cu. The two launches use the existing Q8_1 and router
// scratch buffers. The stream boundary makes both producer outputs visible.
// Input CTAs 0..63 do shared Gate/Up, 64..192 compute two BF16 rows each.
#pragma once

template <int NCOLS>
__global__ void __launch_bounds__(256, 2)
    route_shared_input_kernel(const uint8_t* wg_soa, const uint8_t* wu_soa, const QB* xq, float* h_scratch, QB* out_q8,
                              unsigned* q8_cnt, float limit, const uint16_t* w1, const uint16_t* w2, const float* xn,
                              float* y1, float* y2) {
    constexpr int n_in = 2048;
    if (blockIdx.x < 64) {
        constexpr int n_out = 512;
        const QB* x = xq;

        shared_gate_up_block<NCOLS>(wg_soa, wu_soa, x, h_scratch, out_q8, q8_cnt, n_in, n_out, limit);
    } else {
        constexpr int K_WARPS = 4, n_out1 = 256, n_out2 = 1;
        const float* x = xn;

        const int warp = int(threadIdx.x >> 5) & 3;
        const int lane = int(threadIdx.x & 31);
        const int o_all = (int(blockIdx.x) - 64) * 2 + int(threadIdx.x >> 7);
        // The final half-block must reach the barrier but must not write a second gate score.
        const bool live = o_all < n_out1 + n_out2;
        const bool second = o_all >= n_out1;
        const int o = second ? 0 : o_all;
        const int n_out = second ? n_out2 : n_out1;
        const int n4 = n_in >> 2;
        const uint2* wrow = reinterpret_cast<const uint2*>((second ? w2 : w1) + size_t(o) * n_in);
        float acc[NCOLS];
#pragma unroll
        for (int t = 0; t < NCOLS; ++t) acc[t] = 0.0f;
#pragma unroll 1
        for (int j = warp * 32 + lane; j < n4; j += K_WARPS * 32) {
            const uint2 wv = __ldcs(wrow + j);
            const float w0 = __uint_as_float(wv.x << 16);
            const float w1f = __uint_as_float(wv.x & 0xffff0000u);
            const float w2f = __uint_as_float(wv.y << 16);
            const float w3 = __uint_as_float(wv.y & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < NCOLS; ++t) {
                const float4 xa = __ldg(reinterpret_cast<const float4*>(x + size_t(t) * n_in) + j);
                acc[t] = fmaf(w0, xa.x, acc[t]);
                acc[t] = fmaf(w1f, xa.y, acc[t]);
                acc[t] = fmaf(w2f, xa.z, acc[t]);
                acc[t] = fmaf(w3, xa.w, acc[t]);
            }
        }
        __shared__ float both[2][K_WARPS][NCOLS];
        auto& s_part = both[threadIdx.x >> 7];
#pragma unroll
        for (int t = 0; t < NCOLS; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) s_part[warp][t] = s;
        }
        __syncthreads();
        if (live && warp == 0 && lane < NCOLS) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < K_WARPS; ++w) sum += s_part[w][lane];
            float* const yo = second ? y2 : y1;
            yo[size_t(lane) * n_out + o] = sum;
        }
    }
}
// Block 0 groups experts, 2*NCOLS blocks zero the sum, 128 blocks project shared Down.
template <int NCOLS>
__global__ void __launch_bounds__(256, 2)
    route_shared_output_kernel(const float* logits, int32_t* ids, float* weights, kernels::MoeLptGroups* out,
                               uint4* zero_u4, const uint8_t* w1, const QB* x, float* y1) {
    if (blockIdx.x < 1 + 2 * NCOLS) {
        route_lpt_block(logits, 256, 8, NCOLS, ids, weights, out, zero_u4, NCOLS * 512, 2 * NCOLS);
    } else {
        constexpr int n_in = 512, n_out = 2048;
        const uint8_t* w = w1;
        float* y = y1;
        const int warp_id = int(threadIdx.x) >> 5;
        const int lane = int(threadIdx.x) & 31;
        const int hw = lane >> 4;
        const int sub = lane & 15;
        const int kb_in = sub >> 1;
        const int hblk = sub & 1;
        const int n_sb = n_in >> 8;
        const int n_q8 = n_in >> 5;

        const int bx = int(blockIdx.x) - 1 - 2 * NCOLS;
        const int row = bx * 16 + warp_id * 2 + hw;
        if (row >= n_out) return;

        const uint4* qs_row4 = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(n_in));
        const uint16_t* d_row =
            reinterpret_cast<const uint16_t*>(w + size_t(n_out) * size_t(n_in)) + size_t(row) * size_t(n_q8);

        float acc[NCOLS];
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

        for (int sb = 0; sb < n_sb; ++sb) {
            const uint4 wv = __ldcs(qs_row4 + sb * 16 + sub);
            const uint16_t db = __ldcs(d_row + sb * 8 + kb_in);
            const float dw = __half2float(*reinterpret_cast<const half*>(&db));
            const int qb = sb * 8 + kb_in;
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const QB* xb = x + size_t(m) * n_q8 + qb;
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
}

void q4_route_shared_input(int rows, const void* gate, const void* up, const void* xq, float* h, void* q8,
                           unsigned* cnt, float clamp, const void* router, const void* sg, const float* xn,
                           float* logits, float* score, void* stream) {
    auto launch = [&](auto tag) {
        constexpr int N = decltype(tag)::value;
        route_shared_input_kernel<N><<<193, 256, 0, cs(stream)>>>(
            static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), static_cast<const QB*>(xq), h,
            static_cast<QB*>(q8), cnt, clamp, static_cast<const uint16_t*>(router), static_cast<const uint16_t*>(sg),
            xn, logits, score);
    };
    switch (rows) {
    case 4:
        launch(std::integral_constant<int, 4>{});
        break;
    case 5:
        launch(std::integral_constant<int, 5>{});
        break;
    case 6:
        launch(std::integral_constant<int, 6>{});
        break;
    case 7:
        launch(std::integral_constant<int, 7>{});
        break;
    case 8:
        launch(std::integral_constant<int, 8>{});
        break;
    default:
        throw std::invalid_argument("Qwen4 fused routing requires 4 to 8 rows");
    }
    launched("q4_route_shared_input");
}

void q4_route_shared_output(int rows, const float* logits, int32_t* ids, float* weights, void* groups, void* zero,
                            const void* down, const void* q8, float* fo, void* stream) {
    auto launch = [&](auto tag) {
        constexpr int N = decltype(tag)::value;
        route_shared_output_kernel<N><<<129 + 2 * N, 256, 0, cs(stream)>>>(
            logits, ids, weights, static_cast<kernels::MoeLptGroups*>(groups), static_cast<uint4*>(zero),
            static_cast<const uint8_t*>(down), static_cast<const QB*>(q8), fo);
    };
    switch (rows) {
    case 4:
        launch(std::integral_constant<int, 4>{});
        break;
    case 5:
        launch(std::integral_constant<int, 5>{});
        break;
    case 6:
        launch(std::integral_constant<int, 6>{});
        break;
    case 7:
        launch(std::integral_constant<int, 7>{});
        break;
    case 8:
        launch(std::integral_constant<int, 8>{});
        break;
    default:
        throw std::invalid_argument("Qwen4 fused routing requires 4 to 8 rows");
    }
    launched("q4_route_shared_output");
}
