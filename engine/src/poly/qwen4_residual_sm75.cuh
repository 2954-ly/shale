// The grid first updates four residual streams per token and stores only
// the inverse RMS and quantized rows. Down consumes them in 16 K slices.
// After the second grid barrier, Up reconstructs normalized values on demand.
#pragma once
namespace verify_sm75 {
namespace {
constexpr int kResidualBlocks = 136;
__device__ __forceinline__ void write_residual(Residual h) {
    constexpr int hc = 4;
    const int b = blockIdx.x, t = b / hc, c = b % hc, tid = threadIdx.x;
    __shared__ float part[8];
    float4* r4 = reinterpret_cast<float4*>(h.r + size_t(b) * 2048);
    const float4* wn4 = reinterpret_cast<const float4*>(h.norm + size_t(c) * 2048);
    const float4* fo4 = reinterpret_cast<const float4*>(h.fo + size_t(t) * 2048);
    const float gw = 2.0f * q4_sigmoid(h.prev[b] / float(hc));
    const float sg_w = h.sg ? q4_sigmoid(h.sg[t]) : 0.0f;
    auto update = [&](int j) {
        float4 f = __ldg(fo4 + j);
        if (h.sg) {
            constexpr float scale = 1.0f / 1048576.0f;
            const int4 e = __ldg(reinterpret_cast<const int4*>(h.acc) + t * 512 + j);
            f.x = f.x * sg_w + float(e.x) * scale;
            f.y = f.y * sg_w + float(e.y) * scale;
            f.z = f.z * sg_w + float(e.z) * scale;
            f.w = f.w * sg_w + float(e.w) * scale;
        }
        float4 v = r4[j];
        v.x = fmaf(f.x, gw, v.x);
        v.y = fmaf(f.y, gw, v.y);
        v.z = fmaf(f.z, gw, v.z);
        v.w = fmaf(f.w, gw, v.w);
        r4[j] = v;
        return v;
    };
    const float4 v0 = update(tid), v1 = update(tid + 256);
    const float ss = fmaf(
        v0.x, v0.x,
        fmaf(v0.y, v0.y,
             fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss * (1.0f / 2048.0f) + h.eps);

    QB* q_base = static_cast<QB*>(h.qx) + size_t(b) * 64;
    const int l8 = tid & 7;
    if (tid == 0) h.inverse_rms[b] = inv;
    auto emit4 = [&](int j4, float4 v) {
        const float4 w = __ldg(wn4 + j4);
        float4 o;
        o.x = v.x * inv * w.x;
        o.y = v.y * inv * w.y;
        o.z = v.z * inv * w.z;
        o.w = v.w * inv * w.w;
        float amx = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            amx = fmaxf(amx, __shfl_xor_sync(0xffffffffu, amx, off, 8));
        const float d = amx * (1.0f / 127.0f);
        const float id = amx > 0.0f ? (127.0f / amx) : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(o.x * id)));
        const int q1 = max(-127, min(127, __float2int_rn(o.y * id)));
        const int q2 = max(-127, min(127, __float2int_rn(o.z * id)));
        const int q3 = max(-127, min(127, __float2int_rn(o.w * id)));
        int s = q0 + q1 + q2 + q3;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off, 8);
        QB& blk = q_base[j4 >> 3];
        const uint32_t packed = (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                                ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        memcpy(blk.qs + l8 * 4, &packed, 4);
        if (l8 == 0) blk.ds = __halves2half2(__float2half(d), __float2half(d * (float)s));
    };
    emit4(tid, v0);
    emit4(tid + 256, v1);
}
struct UpScratch {
    uint32_t s_xq[8][8][9];
    float s_dx[8][9];
    uint32_t s_w[32][65];
    alignas(16) uint16_t s_d[32][8];
    float s_red[8][8][33];
};
union DownScratch {
    struct {
        uint32_t s_xq[8][8][9];
        float s_dx[8][9];
        uint32_t s_w[16][65];
        alignas(16) uint16_t s_d[16][8];
    } m;
    float s_red[4][8][17];
};

union Scratch {
    DownScratch down[2];
    UpScratch up;
};

__device__ __forceinline__ void finish(Residual h, Scratch& temp) {
    constexpr int n_embd = 2048, hc = 4;
    int rows = h.n;
    auto* w_up_soa = (const uint8_t*)h.wu;
    auto* lo_xq = (const QB*)h.ql;
    auto* xn = h.inverse_rms;
    auto* mixed = h.out;
    auto* mixed_xq = (QB*)h.qo;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int d_base = (int)blockIdx.x << 5;
    const int n_out = hc * n_embd;

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_up_soa);
    const uint4* w_d4 = reinterpret_cast<const uint4*>(w_up_soa + (size_t)n_out * 256u);

    auto& s_xq = temp.up.s_xq;
    auto& s_dx = temp.up.s_dx;
    auto& s_w = temp.up.s_w;
    auto& s_d = temp.up.s_d;
    auto& s_red = temp.up.s_red;
    {
        const int idx64 = tid >> 2;
        const int sub4 = tid & 3;
        const int t = idx64 >> 3;
        const int b = idx64 & 7;
        if (t < rows) {
            const QB& blk = lo_xq[(size_t)t * 8 + b];
            if (sub4 == 0) s_dx[b][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            s_xq[b][t][sub4 * 2 + 0] = s32[sub4 * 2 + 0];
            s_xq[b][t][sub4 * 2 + 1] = s32[sub4 * 2 + 1];
        } else {
            if (sub4 == 0) s_dx[b][t] = 0.0f;
            s_xq[b][t][sub4 * 2 + 0] = 0u;
            s_xq[b][t][sub4 * 2 + 1] = 0u;
        }
    }

    const int r16 = tid >> 4;
    const int q16 = tid & 15;
    // Prefetch c = 0 weights while loading s_xq!
    uint4 wv0 = __ldcs(w_qs4 + (size_t)(d_base + r16) * 16u + q16);
    uint4 wv1 = __ldcs(w_qs4 + (size_t)(d_base + 16 + r16) * 16u + q16);
    uint4 dv_cur = (tid < 32) ? __ldcs(w_d4 + (size_t)(d_base + tid)) : make_uint4(0u, 0u, 0u, 0u);

    __syncthreads();

    const int b = warp;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const float dx0 = s_dx[b][t0];
    const float dx1 = s_dx[b][t1];
    const uint32_t b0 = s_xq[b][g][tig];
    const uint32_t b1 = s_xq[b][g][4 + tig];

    float mix_out = 0.0f;

    for (int c = 0; c < hc; ++c) {
        s_w[r16][q16 * 4 + 0] = wv0.x;
        s_w[r16][q16 * 4 + 1] = wv0.y;
        s_w[r16][q16 * 4 + 2] = wv0.z;
        s_w[r16][q16 * 4 + 3] = wv0.w;
        s_w[16 + r16][q16 * 4 + 0] = wv1.x;
        s_w[16 + r16][q16 * 4 + 1] = wv1.y;
        s_w[16 + r16][q16 * 4 + 2] = wv1.z;
        s_w[16 + r16][q16 * 4 + 3] = wv1.w;
        if (tid < 32) {
            *reinterpret_cast<uint4*>(s_d[tid]) = dv_cur;
        }
        // Issue software-pipelined prefetch for c + 1!
        if (c + 1 < hc) {
            const int nxt_base = (c + 1) * n_embd + d_base;
            wv0 = __ldcs(w_qs4 + (size_t)(nxt_base + r16) * 16u + q16);
            wv1 = __ldcs(w_qs4 + (size_t)(nxt_base + 16 + r16) * 16u + q16);
            if (tid < 32) dv_cur = __ldcs(w_d4 + (size_t)(nxt_base + tid));
        }
        __syncthreads();

#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int ro = tile * 16;
            const float dw0 = __half2float(*reinterpret_cast<const half*>(&s_d[ro + g][b]));
            const float dw1 = __half2float(*reinterpret_cast<const half*>(&s_d[ro + 8 + g][b]));
            const uint32_t a0 = s_w[ro + g][b * 8 + tig];
            const uint32_t a2 = s_w[ro + g][b * 8 + 4 + tig];
            const uint32_t a1 = s_w[ro + 8 + g][b * 8 + tig];
            const uint32_t a3 = s_w[ro + 8 + g][b * 8 + 4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            q4_mma_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
            s_red[b][t0][ro + g] = dw0 * dx0 * (float)d[0];
            s_red[b][t1][ro + g] = dw0 * dx1 * (float)d[1];
            s_red[b][t0][ro + 8 + g] = dw1 * dx0 * (float)d[2];
            s_red[b][t1][ro + 8 + g] = dw1 * dx1 * (float)d[3];
        }
        __syncthreads();
        if (warp < rows) {
            float gv = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                gv += s_red[w][warp][lane];

            int index = (warp * hc + c) * n_embd + d_base + lane;
            float xv;
            xv = (h.r[index] * xn[warp * hc + c]) * h.norm[c * n_embd + d_base + lane];

            mix_out = fmaf(xv, q4_sigmoid(gv), mix_out);
        }
        if (c + 1 < hc) __syncthreads();
    }
    if (warp < rows) {
        const float val = mix_out * (1.0f / (float)hc);
        mixed[(size_t)warp * n_embd + d_base + lane] = val;
        if (mixed_xq != nullptr) {
            q8_put(mixed_xq + (size_t)warp * (n_embd >> 5), d_base + lane, val);
        }
    }
}

__device__ __forceinline__ void reduce_tiles(Residual h, Scratch& temp) {
    const int half_id = threadIdx.x >> 7, group = blockIdx.x / 16;
    constexpr int hc_dim = 8192, n_out = 260, k_splits = 16;
    const int rows = h.n;
    auto* xn_xq = (const QB*)h.qx;
    auto* w_soa = (const uint8_t*)h.wd;
    float* part_out = h.part;

    const int tid = threadIdx.x & 127;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r_base = group * 32 + (group < 8 ? 16 * half_id : 0);
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;
    const int nb32 = hc_dim >> 5;
    const int n_sb = hc_dim >> 8;
    const int ks = group < 8 ? blockIdx.x % 16 : 2 * (blockIdx.x - 128) + half_id;
    const int blks_per_ks = nb32 / k_splits;
    const int k_start = ks * blks_per_ks;
    const int k_end = k_start + blks_per_ks;

    const uint4* w_qs4 = reinterpret_cast<const uint4*>(w_soa);
    const uint4* w_d4 = reinterpret_cast<const uint4*>(w_soa + (size_t)n_out * (size_t)hc_dim);

    auto& sm = temp.down[half_id];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    for (int kb = k_start; kb < k_end; kb += 8) {
        const int sb = kb >> 3;
        const int idx64 = tid >> 1;
        const int sub2 = tid & 1;
        const int t = idx64 >> 3;
        const int b_in = idx64 & 7;
        if (t < rows) {
            const QB& blk = xn_xq[(size_t)t * nb32 + kb + b_in];
            if (sub2 == 0) sm.m.s_dx[b_in][t] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs) + sub2 * 4;
            sm.m.s_xq[b_in][t][sub2 * 4 + 0] = s32[0];
            sm.m.s_xq[b_in][t][sub2 * 4 + 1] = s32[1];
            sm.m.s_xq[b_in][t][sub2 * 4 + 2] = s32[2];
            sm.m.s_xq[b_in][t][sub2 * 4 + 3] = s32[3];
        } else {
            if (sub2 == 0) sm.m.s_dx[b_in][t] = 0.0f;
            sm.m.s_xq[b_in][t][sub2 * 4 + 0] = 0u;
            sm.m.s_xq[b_in][t][sub2 * 4 + 1] = 0u;
            sm.m.s_xq[b_in][t][sub2 * 4 + 2] = 0u;
            sm.m.s_xq[b_in][t][sub2 * 4 + 3] = 0u;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 128 + tid;
            const int lr = idx >> 4;
            const int q16 = idx & 15;
            if (r_base + lr < n_out) {
                const uint4 wv = __ldcs(w_qs4 + ((size_t)(r_base + lr) * (size_t)n_sb + sb) * 16u + q16);
                sm.m.s_w[lr][q16 * 4 + 0] = wv.x;
                sm.m.s_w[lr][q16 * 4 + 1] = wv.y;
                sm.m.s_w[lr][q16 * 4 + 2] = wv.z;
                sm.m.s_w[lr][q16 * 4 + 3] = wv.w;
            }
        }
        if (tid < 16 && r_base + tid < n_out) {
            *reinterpret_cast<uint4*>(sm.m.s_d[tid]) = __ldcs(w_d4 + (size_t)(r_base + tid) * (size_t)n_sb + sb);
        }
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = warp + pass * 4;
            const float dw0 = v0 ? __half2float(*reinterpret_cast<const half*>(&sm.m.s_d[g][b])) : 0.0f;
            const float dw1 = v1 ? __half2float(*reinterpret_cast<const half*>(&sm.m.s_d[8 + g][b])) : 0.0f;
            const uint32_t a0 = v0 ? sm.m.s_w[g][b * 8 + tig] : 0u;
            const uint32_t a2 = v0 ? sm.m.s_w[g][b * 8 + 4 + tig] : 0u;
            const uint32_t a1 = v1 ? sm.m.s_w[8 + g][b * 8 + tig] : 0u;
            const uint32_t a3 = v1 ? sm.m.s_w[8 + g][b * 8 + 4 + tig] : 0u;
            const uint32_t b0 = sm.m.s_xq[b][g][tig];
            const uint32_t b1 = sm.m.s_xq[b][g][4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            q4_mma_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
            acc[0] = fmaf(dw0 * sm.m.s_dx[b][t0], (float)d[0], acc[0]);
            acc[1] = fmaf(dw0 * sm.m.s_dx[b][t1], (float)d[1], acc[1]);
            acc[2] = fmaf(dw1 * sm.m.s_dx[b][t0], (float)d[2], acc[2]);
            acc[3] = fmaf(dw1 * sm.m.s_dx[b][t1], (float)d[3], acc[3]);
        }
        __syncthreads();
    }
    sm.s_red[warp][t0][g] = acc[0];
    sm.s_red[warp][t1][g] = acc[1];
    sm.s_red[warp][t0][8 + g] = acc[2];
    sm.s_red[warp][t1][8 + g] = acc[3];
    __syncthreads();
    if (tid < rows * 16) {
        const int tk = tid >> 4;
        const int lr = tid & 15;
        if (r_base + lr < n_out) {
            part_out[((size_t)ks * rows + tk) * n_out + r_base + lr] =
                sm.s_red[0][tk][lr] + sm.s_red[1][tk][lr] + sm.s_red[2][tk][lr] + sm.s_red[3][tk][lr];
        }
    }
    // The final CTA for each group sums its slices in fixed order. The
    // injection group has just four columns, so its eight CTAs cover two slices each.
    __threadfence();
    __syncthreads();
    __shared__ unsigned last;
    if (threadIdx.x == 0) {
        const unsigned end = group < 8 ? 15 : 7;
        last = atomicInc(h.cnt + group, end) == end;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    int m = threadIdx.x >> 5;
    if (m >= rows) return;
    const int col = group * 32 + lane;
    if (col >= 260) return;
    float sum = 0.f;
#pragma unroll
    for (int z = 0; z < 16; z++)
        sum += reinterpret_cast<volatile float*>(h.part)[(z * rows + m) * 260 + col];
    if (group == 8)
        h.inj[m * 4 + lane] = sum;
    else {
        const float v = sum * .25f;
        q8_put((QB*)h.ql + m * 8, col, v * q4_sigmoid(v));
    }
}

__global__ void __launch_bounds__(256, 2) residual_kernel(Residual h) {
    __shared__ Scratch temp;
    auto grid = cooperative_groups::this_grid();
    if (blockIdx.x < unsigned(h.n * 4)) write_residual(h);
    grid.sync();
    reduce_tiles(h, temp);
    grid.sync();
    if (blockIdx.x < 64) finish(h, temp);
}
} // namespace

// Probe before graph capture. A cooperative grid must fit in a single wave.
bool residual_supported() {
    int dev = 0, cooperative = 0, sm = 0, capacity = 0;
    cudaFuncAttributes attr{};
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || !cooperative ||
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaFuncGetAttributes(&attr, residual_kernel) != cudaSuccess || attr.binaryVersion != 75 ||
        cudaFuncSetAttribute(residual_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&capacity, residual_kernel, 256, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return capacity * sm >= kResidualBlocks;
}

void residual(Residual h, void* stream) {
    void* args[] = {&h};
    const auto status = cudaLaunchCooperativeKernel((void*)residual_kernel, kResidualBlocks, 256, args, 0, cs(stream));
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("SM75 residual launch: ") + cudaGetErrorString(status));
}
} // namespace verify_sm75
