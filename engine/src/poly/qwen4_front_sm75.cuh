// Included from qwen4.cu, where the ordinary state update and output kernels live.
#pragma once
namespace verify_sm75 {
namespace {
// The original head normalization sums warp partials in ascending order.
__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k)
        s += part[k];
    __syncthreads(); // part is free again
    return s;
}
__global__ void norm_rope_store(Attention a, int n) {
    constexpr int dim = 256;
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const bool is_q = h < 16 * n;
    const bool is_v = h >= 18 * n;
    const int u = is_q ? h : (is_v ? h - 18 * n : h - 16 * n);
    const int t = is_q ? u / 16 : u / 2;
    float val;
    if (!is_v) {
        __shared__ float part[8];
        const float* xr = is_q ? a.qg + u * 512 : a.kraw + u * 256;
        const float* w = is_q ? a.qw : a.kw;
        const float ss = block_sum(xr[i] * xr[i], part);
        const float scale = 1.0f / sqrtf(ss / float(dim) + a.eps);
        if (i >= a.rot)
            val = xr[i] * scale * w[i];
        else {
            const int halfd = a.rot / 2;
            const int j = i < halfd ? i : i - halfd;
            const float p = a.axes ? float(a.axes[t * 3 + (j % a.sections) % 3]) : float(a.at[1] + t);
            const float angle = p * powf(a.theta, float(j));
            const float x0 = xr[j] * scale * w[j], x1 = xr[j + halfd] * scale * w[j + halfd];
            val = i < halfd ? x0 * cosf(angle) - x1 * sinf(angle) : x0 * sinf(angle) + x1 * cosf(angle);
        }
        if (is_q) {
            a.q[u * 256 + i] = val;
            return;
        }
    } else
        val = a.v[u * 256 + i];
    float d = warp_max(fabsf(val)) / 127.0f;
    float inv = d > 0.f ? 1.0f / d : 0.f;
    float q = rintf(val * inv);
    size_t at = size_t(a.at[0] + t) * a.stride + size_t(u % 2) * 256 + i;
    if (!(i & 31)) ((half*)(is_v ? a.vs : a.ks))[at / 32] = __float2half(d);
    (is_v ? a.vc : a.kc)[at] = (int8_t)fminf(fmaxf(q, -127.f), 127.f);
}

struct Gates {
    const uint16_t* wb;
    const float *x, *cv, *dt, *a, *qg;
    float *past, *qkv, *alpha, *beta, *snap;
    size_t stride;
    float eps;
};
__device__ __forceinline__ void gate_write(Gates l, int row, int t, float sum) {
    int h = row & 31;
    if (row < 32)
        l.beta[t * 32 + h] = q4_sigmoid(sum);
    else {
        const float g = sum + l.dt[h];
        l.alpha[t * 32 + h] = expf((g > 20.f ? g : logf(1.f + expf(g))) * l.a[h]);
    }
}

// Combine the BF16 beta/alpha projection with gate activation. The remaining
// 64 CTAs do convolution and normalize Q/K. Preserve the width-specific K split.
template <int NCOLS> __global__ void conv_and_gates(Gates l) {
    constexpr bool wide = NCOLS == 5 || NCOLS == 6;
    constexpr int K_WARPS = wide ? 8 : 4;
    constexpr int ct = wide ? 64 : 16;
    if (blockIdx.x < ct) {
        const int id = blockIdx.x;
        constexpr int n_in = 2048, n_out1 = 64;
        const uint16_t* w1 = l.wb;
        const float* x = l.x;

        if constexpr (wide) {

            const int warp = int(threadIdx.x >> 5);
            const int lane = int(threadIdx.x & 31);
            const int o_all = int(id);
            const int o = o_all;
            const int n4 = n_in >> 2;
            const uint2* wrow = reinterpret_cast<const uint2*>(w1 + size_t(o) * n_in);
            float acc[NCOLS];
#pragma unroll
            for (int t = 0; t < NCOLS; ++t)
                acc[t] = 0.0f;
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
            __shared__ float s_part[K_WARPS][NCOLS];
#pragma unroll
            for (int t = 0; t < NCOLS; ++t) {
                const float s = warp_sum(acc[t]);
                if (lane == 0) s_part[warp][t] = s;
            }
            __syncthreads();
            if (warp == 0 && lane < NCOLS) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < K_WARPS; ++w)
                    sum += s_part[w][lane];

                gate_write(l, o, lane, sum);
            }
        } else {

            const int warp = int(threadIdx.x >> 5);
            const int lane = int(threadIdx.x & 31);
            const int n_tot = n_out1;
            const int o0 = int(id) * 4;
            if (o0 >= n_tot) return;
            const int o1 = min(o0 + 1, n_tot - 1);
            const int o2 = min(o0 + 2, n_tot - 1);
            const int o3 = min(o0 + 3, n_tot - 1);
            const auto row_ptr = [&](int oa) -> const uint4* {
                return reinterpret_cast<const uint4*>(w1 + size_t(oa) * n_in);
            };
            const uint4* wr0 = row_ptr(o0);
            const uint4* wr1 = row_ptr(o1);
            const uint4* wr2 = row_ptr(o2);
            const uint4* wr3 = row_ptr(o3);
            const int n8 = n_in >> 3;
            float a0[NCOLS], a1[NCOLS], a2[NCOLS], a3[NCOLS];
#pragma unroll
            for (int t = 0; t < NCOLS; ++t) {
                a0[t] = 0.f;
                a1[t] = 0.f;
                a2[t] = 0.f;
                a3[t] = 0.f;
            }
#pragma unroll 1
            for (int j = warp * 32 + lane; j < n8; j += K_WARPS * 32) {
                const uint4 v0 = __ldcs(wr0 + j);
                const uint4 v1 = __ldcs(wr1 + j);
                const uint4 v2 = __ldcs(wr2 + j);
                const uint4 v3 = __ldcs(wr3 + j);
                const int xj = j << 1;
#pragma unroll
                for (int t = 0; t < NCOLS; ++t) {
                    const float4 xa = __ldg(reinterpret_cast<const float4*>(x + size_t(t) * n_in) + xj);
                    a0[t] = fmaf(__uint_as_float(v0.x << 16), xa.x, a0[t]);
                    a0[t] = fmaf(__uint_as_float(v0.x & 0xffff0000u), xa.y, a0[t]);
                    a0[t] = fmaf(__uint_as_float(v0.y << 16), xa.z, a0[t]);
                    a0[t] = fmaf(__uint_as_float(v0.y & 0xffff0000u), xa.w, a0[t]);
                    a1[t] = fmaf(__uint_as_float(v1.x << 16), xa.x, a1[t]);
                    a1[t] = fmaf(__uint_as_float(v1.x & 0xffff0000u), xa.y, a1[t]);
                    a1[t] = fmaf(__uint_as_float(v1.y << 16), xa.z, a1[t]);
                    a1[t] = fmaf(__uint_as_float(v1.y & 0xffff0000u), xa.w, a1[t]);
                    a2[t] = fmaf(__uint_as_float(v2.x << 16), xa.x, a2[t]);
                    a2[t] = fmaf(__uint_as_float(v2.x & 0xffff0000u), xa.y, a2[t]);
                    a2[t] = fmaf(__uint_as_float(v2.y << 16), xa.z, a2[t]);
                    a2[t] = fmaf(__uint_as_float(v2.y & 0xffff0000u), xa.w, a2[t]);
                    a3[t] = fmaf(__uint_as_float(v3.x << 16), xa.x, a3[t]);
                    a3[t] = fmaf(__uint_as_float(v3.x & 0xffff0000u), xa.y, a3[t]);
                    a3[t] = fmaf(__uint_as_float(v3.y << 16), xa.z, a3[t]);
                    a3[t] = fmaf(__uint_as_float(v3.y & 0xffff0000u), xa.w, a3[t]);
                }
#pragma unroll
                for (int t = 0; t < NCOLS; ++t) {
                    const float4 xb = __ldg(reinterpret_cast<const float4*>(x + size_t(t) * n_in) + xj + 1);
                    a0[t] = fmaf(__uint_as_float(v0.z << 16), xb.x, a0[t]);
                    a0[t] = fmaf(__uint_as_float(v0.z & 0xffff0000u), xb.y, a0[t]);
                    a0[t] = fmaf(__uint_as_float(v0.w << 16), xb.z, a0[t]);
                    a0[t] = fmaf(__uint_as_float(v0.w & 0xffff0000u), xb.w, a0[t]);
                    a1[t] = fmaf(__uint_as_float(v1.z << 16), xb.x, a1[t]);
                    a1[t] = fmaf(__uint_as_float(v1.z & 0xffff0000u), xb.y, a1[t]);
                    a1[t] = fmaf(__uint_as_float(v1.w << 16), xb.z, a1[t]);
                    a1[t] = fmaf(__uint_as_float(v1.w & 0xffff0000u), xb.w, a1[t]);
                    a2[t] = fmaf(__uint_as_float(v2.z << 16), xb.x, a2[t]);
                    a2[t] = fmaf(__uint_as_float(v2.z & 0xffff0000u), xb.y, a2[t]);
                    a2[t] = fmaf(__uint_as_float(v2.w << 16), xb.z, a2[t]);
                    a2[t] = fmaf(__uint_as_float(v2.w & 0xffff0000u), xb.w, a2[t]);
                    a3[t] = fmaf(__uint_as_float(v3.z << 16), xb.x, a3[t]);
                    a3[t] = fmaf(__uint_as_float(v3.z & 0xffff0000u), xb.y, a3[t]);
                    a3[t] = fmaf(__uint_as_float(v3.w << 16), xb.z, a3[t]);
                    a3[t] = fmaf(__uint_as_float(v3.w & 0xffff0000u), xb.w, a3[t]);
                }
            }
            __shared__ float sp[K_WARPS][4][NCOLS];
#pragma unroll
            for (int t = 0; t < NCOLS; ++t) {
                const float s0 = warp_sum(a0[t]);
                const float s1 = warp_sum(a1[t]);
                const float s2 = warp_sum(a2[t]);
                const float s3 = warp_sum(a3[t]);
                if (lane == 0) {
                    sp[warp][0][t] = s0;
                    sp[warp][1][t] = s1;
                    sp[warp][2][t] = s2;
                    sp[warp][3][t] = s3;
                }
            }
            __syncthreads();
            if (warp == 0 && lane < 4 * NCOLS) {
                const int r = lane / NCOLS;
                const int t = lane - r * NCOLS;
                const int oa = o0 + r;
                if (oa < n_tot) {
                    float sum = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < K_WARPS; ++wi)
                        sum += sp[wi][r][t];
                    gate_write(l, oa, t, sum);
                }
            }
        }
        return;
    }
    // A wide projection needs 256 lanes. Only four warps handle a conv head.
    if (threadIdx.x >= 128) return;
    const int id = blockIdx.x - ct;
    const float *qkv_gate = l.qg, *conv_w = l.cv;
    float *past = l.past, *qkv_out = l.qkv, *snap_past = l.snap;
    constexpr int s_dim = 128, k_heads = 16, v_heads = 32, rows = NCOLS;
    const float eps = l.eps;
    const size_t stride = l.stride;
    constexpr unsigned snaps = (1u << (NCOLS - 1)) - 1;

    const int conv_heads = 2 * k_heads + v_heads;
    const int b = id;
    const int d = threadIdx.x;

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t)(conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t)c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + (size_t)c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t)t * qg_stride + c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + (size_t)c * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t)t * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}
template <int N> void launch(Gates l, cudaStream_t s) {
    constexpr bool wide = N == 5 || N == 6;
    conv_and_gates<N><<<wide ? 128 : 80, wide ? 256 : 128, 0, s>>>(l);
}
} // namespace

void prepare_attention(Attention a, int n, void* stream) {
    norm_rope_store<<<20 * n, 256, 0, cs(stream)>>>(a, n);
    launched("SM75 Q/K norm + RoPE + KV store");
}
static void prepare_gdn(Gates l, int n, void* stream) {
    switch (n) {
    case 4:
        launch<4>(l, cs(stream));
        break;
    case 5:
        launch<5>(l, cs(stream));
        break;
    case 6:
        launch<6>(l, cs(stream));
        break;
    case 7:
        launch<7>(l, cs(stream));
        break;
    case 8:
        launch<8>(l, cs(stream));
        break;

    default:
        throw std::invalid_argument("SM75 GDN verification requires 4-8 rows");
    }
    launched("SM75 GDN gates + convolution");
}
} // namespace verify_sm75
