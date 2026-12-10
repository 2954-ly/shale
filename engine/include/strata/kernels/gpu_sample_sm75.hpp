#pragma once
// include/strata/kernels/gpu_sample_sm75.hpp - Shale v0.3 Architecture 5B:
//   Generic GPU-side T > 0 full-vocabulary sampling (repeat/freq/present penalty + top-k + top-p +
//   min-p + temperature + exact CDF draw) eliminating the multi-megabyte PCIe D2H logits transfer
//   and host-side 248K vocabulary scan. Returns <= 32 B (int32_t sampled[n_rows]) to host.

#include <cstdint>

namespace strata::kernels {

struct GpuSampleState {
    bool ready = false;
    int max_rows = 0;
    float*    d_blk_max  = nullptr;  // [max_rows, 64]
    float*    d_cand_val = nullptr;  // [max_rows, 2048]
    int32_t*  d_cand_id  = nullptr;  // [max_rows, 2048]
    int32_t*  d_cand_cnt = nullptr;  // [max_rows]
    int32_t*  d_hist     = nullptr;  // [max_rows, 64]
    float*    d_sum_exp  = nullptr;  // [max_rows]
    int32_t*  d_sampled  = nullptr;  // [max_rows]
    int32_t*  h_sampled  = nullptr;  // pinned [max_rows]
    int32_t*  d_pen_ids  = nullptr;  // [2048]
    int32_t*  d_pen_cnt  = nullptr;  // [2048]
};

struct GpuSampleParams {
    float temperature     = 1.0f;
    float top_p           = 1.0f;
    float min_p           = 0.0f;
    int   top_k           = 0;
    float penalty_repeat  = 1.0f;
    float penalty_freq    = 0.0f;
    float penalty_present = 0.0f;
    float u[8]            = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int32_t* pen_ids = nullptr;
    const int32_t* pen_cnt = nullptr;
    int   n_pen           = 0;
};

/// STRATA_GPU_SAMPLE=1 (default ON on CUDA; set =0 to stay on original D2H logits + CPU Sampler::pick).
bool gpu_sample_enabled();

/// Allocate tiny (~150 KiB) reusable workspace for GPU T > 0 sampling (max_rows <= 8).
bool gpu_sample_sm75_init(GpuSampleState* st, int max_rows);

/// Free workspace.
void gpu_sample_sm75_free(GpuSampleState* st);

/// Run 2-pass GPU sampling over logits [n_rows, n_vocab] (row-major FP32) and copy ONLY n_rows * 4 B
/// (<= 32 B) to st->h_sampled. Any row with a degenerate flat distribution sets h_sampled[r] = -1
/// so the caller can seamlessly fall back to D2H + CPU Sampler::pick for that row.
bool gpu_sample_sm75_launch(GpuSampleState* st, float* d_logits, int n_vocab, int n_rows,
                            const GpuSampleParams& params, void* stream);

}  // namespace strata::kernels
