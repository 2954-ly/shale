#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {
struct Likeliest;
}

namespace strata::kernels {

struct LmHeadPruneSm75GraphEntry {
    int T = 0;
    const float* h_ptr = nullptr;
    float* approx_ptr = nullptr;
    void* picks_ptr = nullptr;
    void* graph_exec = nullptr;   // cudaGraphExec_t
};

struct LmHeadPruneSm75State {
    bool ready = false;
    int n_out = 0;
    int n_in = 0;
    int n_sb = 0;
    int n_tiles = 0;
    void* planeA = nullptr;      // points INSIDE output_.p (in-place repacked)
    void* planeB = nullptr;      // points INSIDE output_.p + planeA_bytes (in-place repacked)
    void* d_xq = nullptr;        // Q81Block[8 * n_sb * 8]
    void* d_pact = nullptr;      // PackedActSB[n_sb]
    void* d_ws = nullptr;        // PruneWorkspace
    void* d_ub = nullptr;        // half[n_tiles * 8 * 16] (~3.80 MiB)
    void* d_surv = nullptr;      // int32_t[8 * 65536] (2.00 MiB)
    LmHeadPruneSm75GraphEntry graphs[16] = {};
    int n_graphs = 0;
};

// Returns true if STRATA_LMHEAD_PRUNE_SM75 is enabled (default 1 on opt-lmhead-prune-sm75; =0 strictly disables).
bool lmhead_prune_sm75_enabled();

// Extra padding bytes required past Q6_K output.weight in the dense slab so PlaneA + PlaneB fit 100% in-place.
size_t lmhead_prune_sm75_extra_inplace_bytes(int n_out, int n_in);

// Repacks Q6_K output.weight IN-PLACE into Split-3/3 PlaneA + PlaneB and allocates ~5.85 MiB workspace.
// Returns true on success. Must be called AFTER mtp_head_q4_ / draft_head_ have copied any rows they need.
bool lmhead_prune_sm75_init(LmHeadPruneSm75State* st, void* output_q6k_inplace, int n_out, int n_in, void* stream);

void lmhead_prune_sm75_destroy(LmHeadPruneSm75State* st);

// 100% mathematically exact, 100% CUDA Graph compatible 2-stage pruned greedy argmax for 1 <= T <= 8.
// Uses caller's `approx_scratch` (existing wlogits_ >= T * n_out floats) with ZERO extra logit VRAM.
void lmhead_prune_sm75_picks(LmHeadPruneSm75State* st, const float* h, float* approx_scratch,
                             strata::poly::Likeliest* d_picks, int T, void* stream);

// Exact full-vocab logits from Split-3/3 PlaneA + PlaneB for non-greedy (temperature > 0) or T > 8 paths.
void lmhead_split33_full_logits(const LmHeadPruneSm75State* st, const float* h, float* out_logits, int T,
                                float scale, void* stream);

}   // namespace strata::kernels
