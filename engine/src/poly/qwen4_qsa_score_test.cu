// Qwen4 small-batch QSA scoring on Turing.
#include "qwen4_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

} // namespace

int main() {
    if (!q4_qsa_tc_available()) {
        std::printf("SKIP qsa_score_tc (requires sm_75 and tiled index scoring)\n");
        return 77;
    }
    constexpr int capacity = 2053;
    std::mt19937 rng(7729);
    auto q = rand_vec(8 * 4 * 128, rng, 1.f);
    std::fill(q.begin(), q.begin() + 128, 0.f);
    std::vector<int8_t> codes(capacity * 128);
    std::vector<__half> keys(codes.size()), scales(capacity);
    for (int i = 0; i < capacity; ++i) {
        scales[i] = __float2half(float(1 + i % 13) / 1024);
        for (int j = 0; j < 128; ++j) {
            const int k = i * 128 + j;
            codes[k] = int(rng() % 255) - 127;
            keys[k] = __float2half(float(codes[k]) / 128);
        }
    }
    float *dq, *a, *b;
    uint16_t *dk, *ds;
    int8_t* dc;
    long long* at;
    ck(cudaMalloc(&dq, q.size() * 4), "q");
    ck(cudaMalloc(&a, capacity * 8 * 4), "a");
    ck(cudaMalloc(&b, capacity * 8 * 4), "b");
    ck(cudaMalloc(&dk, keys.size() * 2), "keys");
    ck(cudaMalloc(&dc, codes.size()), "codes");
    ck(cudaMalloc(&ds, capacity * 2), "scales");
    ck(cudaMalloc(&at, sizeof(long long)), "position");
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(dk, keys.data(), keys.size() * 2, cudaMemcpyHostToDevice), "keys");
    ck(cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice), "codes");
    ck(cudaMemcpy(ds, scales.data(), capacity * 2, cudaMemcpyHostToDevice), "scales");
    auto require = [](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL qsa_score_tc: %s\n", what);
            std::exit(1);
        }
    };
    require(!q4_qsa_try_tc(dq, dc, ds, a, false, 16, 4, 128, 4, 0, 9, nullptr, nullptr), "row guard");
    require(!q4_qsa_try_tc(dq, dc, ds, a, false, 16, 2, 128, 4, 0, 1, nullptr, nullptr), "head guard");
    require(!q4_qsa_try_tc(dq, dc + 1, ds, a, false, 16, 4, 128, 4, 0, 1, nullptr, nullptr), "alignment");
    for (int rows = 1; rows <= 8; ++rows) {
        for (int blocks : {1, 15, 16, 17, 127, 128, 129, capacity}) {
            for (long long pos : {0LL, 3LL * blocks, 4LL * blocks - 3}) {
                ck(cudaMemcpy(at, &pos, sizeof(pos), cudaMemcpyHostToDevice), "position");
                for (bool half : {false, true}) {
                    const size_t bytes = size_t(blocks) * rows * (half ? 2 : 4);
                    std::vector<uint8_t> ref(bytes), got(bytes);
                    ck(cudaMemset(a, 0xab, bytes), "poison reference");
                    ck(cudaMemset(b, 0xcd, bytes), "poison TC");
                    if (half) {
                        q4_qsa_score_i8_f16out(dq, dc, ds, (uint16_t*) a, blocks, blocks, 4, 128, 4, pos, rows, nullptr);
                    } else {
                        q4_qsa_score_i8(dq, dc, ds, a, blocks, blocks, 4, 128, 4, pos, rows, nullptr);
                    }
                    require(q4_qsa_try_tc(dq, dc, ds, b, half, blocks, 4, 128, 4, 0, rows, nullptr, at), "IMMA");
                    ck(cudaMemcpy(ref.data(), a, bytes, cudaMemcpyDeviceToHost), "DP4A scores");
                    ck(cudaMemcpy(got.data(), b, bytes, cudaMemcpyDeviceToHost), "IMMA scores");
                    if (ref != got) {
                        const auto mismatch = std::mismatch(ref.begin(), ref.end(), got.begin());
                        const size_t width = half ? 2 : 4;
                        const size_t index = (mismatch.first - ref.begin()) / width;
                        uint32_t expected = 0, observed = 0;
                        std::memcpy(&expected, ref.data() + index * width, width);
                        std::memcpy(&observed, got.data() + index * width, width);
                        std::fprintf(stderr, "rows=%d blocks=%d pos=%lld width=%zu index=%zu DP4A=%08x IMMA=%08x\n",
                                     rows, blocks, pos, width, index, expected, observed);
                        require(false, "IMMA vs DP4A");
                    }
                    require(q4_qsa_try_tc(dq, dk, nullptr, b, half, blocks, 4, 128, 4, pos, rows, nullptr, nullptr), "HMMA");
                    std::vector<float> f(blocks * rows);
                    std::vector<uint16_t> u(blocks * rows);
                    if (half) ck(cudaMemcpy(u.data(), b, bytes, cudaMemcpyDeviceToHost), "half scores");
                    else ck(cudaMemcpy(f.data(), b, bytes, cudaMemcpyDeviceToHost), "float scores");
                    for (int t = 0; t < rows; ++t) for (int j = 0; j < blocks; ++j) {
                        const int k = t * blocks + j;
                        if (j >= (pos + t + 1) / 4) {
                            require(half ? u[k] == 0xffff : f[k] == -std::numeric_limits<float>::infinity(), "causal mask");
                            continue;
                        }
                        double sum = 0;
                        for (int h = 0; h < 4; ++h) {
                            double dot = 0;
                            for (int d = 0; d < 128; ++d) {
                                const float x = __half2float(__float2half(q[(t * 4 + h) * 128 + d]));
                                dot += double(x) * __half2float(keys[j * 128 + d]);
                            }
                            sum += std::max(0.0, dot);
                        }
                        const double want = sum / std::sqrt(128.0);
                        __half raw;
                        std::memcpy(&raw, &u[k], sizeof(raw));
                        const double value = half ? __half2float(raw) : f[k];
                        require(std::abs(value - want) <= 1e-5 + (half ? 0.0005 : 0.00001) * want, "HMMA reference");
                    }
                }
            }
        }
    }
    cudaFree(dq); cudaFree(a); cudaFree(b); cudaFree(dk); cudaFree(dc); cudaFree(ds); cudaFree(at);
    std::printf("PASS qsa_score_tc (IMMA vs DP4A, HMMA vs rounded inputs, both score formats)\n");
}
