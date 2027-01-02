// src/poly/qwen4.cpp - Qwen4 MoE (llama.cpp architecture "qwen4exp") forward pass, QSA indexer, PLE engram, and 4-stream MTP.
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
#include "qwen4.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
#include "tp2_weight_slice.hpp"
#endif

#include "fattn.hpp"
#include "fattn_q8_sm75.hpp"
#include "fdec_int8tc_sm75.hpp"
#include "gguf_types.hpp"
#include "mmq.hpp"
#include "q35_scratch_arena.hpp"
#include "qwen4_kernels.hpp"
#include "draft_head_q4.hpp"
#include "runtime.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
#include <cuda.h>
#endif
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dense_soa_sm75.hpp"
#include "strata/poly/cold_budget.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/runtime.hpp"
#endif
#ifdef STRATA_POLY_GDN_MMA
#include "gdn_mma.hpp"
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::poly {
namespace {

constexpr int kConv = 4;
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

void copy_rows(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t n, cudaMemcpyKind kind,
               const char* what) {
    if (dpitch != width || spitch != width) return ck(cudaMemcpy2D(dst, dpitch, src, spitch, width, n, kind), what);
    ck(cudaMemcpy(dst, src, n * width, kind), what);
}

// RTX 20-series decode on Qwen4 is dominated by dynamic MTP/draft/top-k paths.  The
// per-layer recordings still capture correctly, but the capture/instantiate cost and
// the graph/direct boundary lose to plain launches on sm_75.  Default to direct
// launches there; STRATA_QWEN4_GRAPHS=1 restores the generic behaviour explicitly.
int qwen4_graphs_env() {
    const char* v = std::getenv("STRATA_QWEN4_GRAPHS");
    return v && *v ? std::atoi(v) : -1;
}

bool qwen4_sm75() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    return p.major == 7 && p.minor == 5;
#else
    return false;
#endif
}

int qwen4_pf_m5_opt_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_PF_M5_OPT");
        if (v == nullptr || v[0] == '\0') return 15;
        const int x = std::atoi(v);
        return x <= 0 ? 0 : x;
    }();
    return mask;
}

// STRATA_DF2_TAP_MODE (default 1):
//   1 = RadixArk/W1nge parity: tap gr_read(hc_attn) output `xn_` at layer `tap_layer + 1` (e.g. {20,24,28,32,36}),
//       which is RMSNorm'd + sigmoid-gated single-stream hidden state and restores cross-layer can_defer on {19,23,27,31,35}.
//   0 = Legacy: tap raw unnormalized `hc_mean(r_)` at end of `tap_layer` ({19,23,27,31,35}).
int qwen4_df2_tap_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_DF2_TAP_MODE");
        if (v == nullptr || v[0] == '\0') return 1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return mode;
}

}  // namespace

void Qwen4::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = n_qsa_ = 0;
    extra_bytes_ = 0;
    ple_extra_off_ = 0;
    out_hc_ = {};
    d_hc_head_ = {};
    full_snaps_ = false;
}

Qwen4::~Qwen4() {
    stop_ple_warmer();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (prev_b6_rows_ >= 0) kernels::native_mmvq_set_b6_rows(prev_b6_rows_);
#endif
    cancel_async_draft();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (st_gdn_gc_) { cudaStreamSynchronize((cudaStream_t) st_gdn_gc_); cuStreamDestroy((CUstream) st_gdn_gc_); st_gdn_gc_ = nullptr; }
    if (st_df2_gc_) { cudaStreamSynchronize((cudaStream_t) st_df2_gc_); cuStreamDestroy((CUstream) st_df2_gc_); st_df2_gc_ = nullptr; }
    if (ev_gdn_gc_start_) { cudaEventDestroy((cudaEvent_t) ev_gdn_gc_start_); ev_gdn_gc_start_ = nullptr; }
    if (ev_gdn_gc_done_) { cudaEventDestroy((cudaEvent_t) ev_gdn_gc_done_); ev_gdn_gc_done_ = nullptr; }
    if (st_gdn_async_) { cudaStreamSynchronize((cudaStream_t) st_gdn_async_); cudaStreamDestroy((cudaStream_t) st_gdn_async_); st_gdn_async_ = nullptr; }
    if (ev_gdn_async_start_) { cudaEventDestroy((cudaEvent_t) ev_gdn_async_start_); ev_gdn_async_start_ = nullptr; }
    if (ev_gdn_async_done_) { cudaEventDestroy((cudaEvent_t) ev_gdn_async_done_); ev_gdn_async_done_ = nullptr; }
    if (gc_gdn_) { cuGreenCtxDestroy((CUgreenCtx) gc_gdn_); gc_gdn_ = nullptr; }
    if (gc_df2_) { cuGreenCtxDestroy((CUgreenCtx) gc_df2_); gc_df2_ = nullptr; }
#endif
    if (ev_df2_tap_) cudaEventDestroy((cudaEvent_t) ev_df2_tap_);
    df2_.reset();
    basinkv_.reset();
    if (ple_stream_) cudaStreamSynchronize(cs(ple_stream_));
    if (ev_ple_) cudaEventDestroy((cudaEvent_t) ev_ple_);
    if (ev_ple_used_) cudaEventDestroy((cudaEvent_t) ev_ple_used_);
    if (ple_stream_) cudaStreamDestroy(cs(ple_stream_));
    if (kv_stream_) cudaStreamSynchronize(cs(kv_stream_));
    for (int i = 0; i < 2; ++i) {
        if (kv_ev_[i]) cudaEventDestroy((cudaEvent_t) kv_ev_[i]);
        if (kv_use_ev_[i]) cudaEventDestroy((cudaEvent_t) kv_use_ev_[i]);
    }
    if (kv_store_ev_) cudaEventDestroy((cudaEvent_t) kv_store_ev_);
    if (kv_stream_) cudaStreamDestroy(cs(kv_stream_));
    if (mtp_head_q4_) cudaFree(mtp_head_q4_);
    if (mtp_head_q4_act_) cudaFree(mtp_head_q4_act_);
    if (mtp_dvocab_) cudaFree(mtp_dvocab_);
    if (df2_tp2_head_) { cudaFree(df2_tp2_head_); df2_tp2_head_ = nullptr; }
}

void Qwen4::check_draft_block() {
    if (blocks_[(size_t) n_layer_].gdn)
        throw std::runtime_error("the Qwen4 draft block is not a full-attention/QSA layer; --no-draft loads the model without it");
}

void Qwen4::load_geometry() {
    const int graphs_env = qwen4_graphs_env();
    if (graphs_env >= 0) {
        opt_.graphs = graphs_env != 0;
    } else if (decode_graph_sm75() && opt_.graphs) {
        std::fprintf(stderr,
                     "strata-poly: Qwen4 sm_75: whole-trunk decode CUDA graphs enabled "
                     "(STRATA_DECODE_GRAPH_SM75=0 disables)\n");
    } else if (qwen4_sm75() && opt_.graphs) {
        opt_.graphs = false;
        std::fprintf(stderr,
                     "strata-poly: Qwen4 sm_75: CUDA graphs off by default "
                     "(STRATA_QWEN4_GRAPHS=1 restores them)\n");
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    /* SHALE_Q38_WAVE11B_ROCKET: use SM copy2() for prefill routing & warm tables so st_ never stalls behind up_ DMA! */
    {
        const char* kt = std::getenv("STRATA_Q4_KERNEL_TABLES");
        kernel_tables_ = !(kt && kt[0] == '0');
    }
    if (qwen4_sm75() && std::getenv("STRATA_Q8_V70") == nullptr) {
        setenv("STRATA_Q8_V70", "1", 0);
        std::fprintf(stderr, "strata-poly: Qwen4 sm_75: Q8_0 V70 unrolled GEMV on by default "
                             "(STRATA_Q8_V70=0 disables it)\n");
    }
#endif
    gdn_mma_.capture_request();
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported qwen4exp model: ") + what);
    };

    hc_ = shape_i("hyper_connection.count");
    hc_lr_ = shape_i("hyper_connection.low_rank");
    need(hc_ >= 1 && hc_ <= 8, "hyper_connection.count must be in [1, 8]");
    need(hc_lr_ > 0, "bad hyper_connection.low_rank");
    hc_dim_ = hc_ * n_embd_;

    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    if (codes_read() && (n_kv_ * head_dim_) % 32 != 0)
        throw std::runtime_error("--kv " + std::string(opt_.kv_format == KvFmt::kQ4_0 ? "q4_0" : "q8_0") +
                                 " needs n_kv*head_dim to be a multiple of 32; got " + std::to_string(n_kv_ * head_dim_));
    if (is_rk4v4()) {
        if (head_dim_ != 256 || (n_kv_ * head_dim_) % 256 != 0)
            throw std::runtime_error("--kv rk4v4 requires head_dim == 256; got " + std::to_string(head_dim_));
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
        throw std::runtime_error("--kv rk4v4 is currently supported on CUDA sm_75+ only");
#else
        if (!fdec_int8tc_available() || !fattn_q8_sm75_available())
            throw std::runtime_error("--kv rk4v4 requires CUDA sm_75+ with STRATA_FDEC_INT8TC!=0 and STRATA_FATTN_Q8_SM75!=0");
#endif
    }
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? (int) rot->u : head_dim_;
    const MetaValue* ascale = find("attention.scale");
    attn_scale_ = (ascale && ascale->is_num() && ascale->num() > 0.0) ? (float) ascale->num()
                                                                      : (1.f / std::sqrt((float) head_dim_));

    s_dim_ = shape_i("ssm.state_size");
    k_heads_ = shape_i("ssm.group_count");
    v_heads_ = shape_i("ssm.time_step_rank");
    d_inner_ = shape_i("ssm.inner_size");
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;
    full_n_head_ = n_head_; full_n_kv_ = n_kv_;
    full_k_heads_ = k_heads_; full_v_heads_ = v_heads_;
    full_d_inner_ = d_inner_; full_conv_dim_ = conv_dim_;
    if (tp2()) {
        if ((n_head_ % 2) != 0 || (n_kv_ % 2) != 0 || (k_heads_ % 2) != 0 || (v_heads_ % 2) != 0)
            throw std::runtime_error("qwen4 TP=2: attention/GDN head counts must be divisible by 2");
        n_head_ /= 2; n_kv_ /= 2;
        k_heads_ /= 2; v_heads_ /= 2;
        d_inner_ = v_heads_ * s_dim_;
        conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;
    }

    need(n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ <= 256, "bad attention.head_count");
    need(head_dim_ > 0 && shape_i("attention.value_length") == head_dim_,
         "the attention's keys and values differ in length");
    need(n_rot_ > 0 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_, "bad rope.dimension_count");
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    need(s_dim_ > 0 && s_dim_ % 32 == 0 && s_dim_ <= 256, "ssm.state_size is not a multiple of 32 up to 256");
    need(k_heads_ > 0 && v_heads_ % k_heads_ == 0 && d_inner_ == v_heads_ * s_dim_, "bad ssm head counts");

    // IMRoPE dimension sections (identical to Qwen3.5)
    if (const MetaValue* sec = find("rope.dimension_sections")) {
        need(sec->type == MetaType::ARRAY && sec->items.size() >= 3, "bad rope.dimension_sections");
        int sections[4] = {}, covered = 0;
        for (size_t i = 0; i < 4 && i < sec->items.size(); ++i) covered += sections[i] = (int) sec->items[i].u;
        need(covered > 0, "empty rope.dimension_sections");
        for (int pair = 0; pair < n_rot_ / 2; ++pair) {
            const int s = pair % covered;
            need(s < 3 * sections[s % 3], "rope.dimension_sections assigns pairs to unused axis");
        }
        sections_ = covered;
    } else {
        sections_ = 1;
    }
    theta_scale_ = std::pow(shape_f("rope.freq_base"), -2.f / (float) n_rot_);

    // Layer recurrence & QSA compression ratios
    const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
    rec_layers_.assign((size_t) n_all, false);
    if (const MetaValue* rec = find("attention.recurrent_layers")) {
        need(rec->type == MetaType::ARRAY && (int) rec->items.size() >= n_layer_, "bad attention.recurrent_layers");
        for (int i = 0; i < n_all; ++i)
            rec_layers_[(size_t) i] = i < (int) rec->items.size() ? (rec->items[(size_t) i].u != 0) : false;
    } else {
        const MetaValue* interval = find("full_attention_interval");
        const int iv = interval && interval->u > 0 ? (int) interval->u : 4;
        for (int i = 0; i < n_layer_; ++i) rec_layers_[(size_t) i] = ((i + 1) % iv) != 0;
    }

    const MetaValue* ih = find("attention.indexer.head_count");
    const MetaValue* id = find("attention.indexer.key_length");
    const MetaValue* itk = find("attention.indexer.top_k");
    idx_heads_ = ih ? (int) ih->u : 0;
    idx_dim_ = id ? (int) id->u : 0;
    idx_top_k_ = itk ? (int) itk->u : 0;

    compress_ratios_.assign((size_t) n_all, 0);
    int max_ratio = 0;
    if (const MetaValue* cr = find("attention.compress_ratios")) {
        need(cr->type == MetaType::ARRAY && (int) cr->items.size() >= n_layer_, "bad attention.compress_ratios");
        for (int i = 0; i < n_all; ++i) {
            const int r = i < (int) cr->items.size() ? (int) cr->items[(size_t) i].u : 0;
            compress_ratios_[(size_t) i] = r;
            if (r > max_ratio) max_ratio = r;
        }
    }
    /* SHALE_Q38_WAVE10_PF3K: QSA #2396 fallback when converter left attention.compress_ratios as all zeros */
    static const bool qsa_fb = [] {
        const char* v = std::getenv("STRATA_Q4_QSA_FALLBACK");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    if (qsa_fb && max_ratio == 0 && idx_heads_ > 0 && idx_dim_ > 0 && idx_top_k_ > 0 && (idx_top_k_ % 4) == 0) {
        int n_fb = 0;
        for (int i = 0; i < n_layer_; ++i) {
            if (!rec_layers_[(size_t) i] && tensor(i, "indexer.q_proj.weight") != nullptr) {
                compress_ratios_[(size_t) i] = 4;
                ++n_fb;
            }
        }
        if (n_fb > 0) {
            max_ratio = 4;
            std::fprintf(stderr, "strata-poly: Wave 10 QSA #2396 fallback enabled idx_block=4 on %d full-attention layers (top_k=%d)\n",
                         n_fb, idx_top_k_);
        }
    }
    if (max_ratio > 0) {
        need(idx_heads_ > 0 && idx_dim_ > 0 && idx_dim_ % 32 == 0 && idx_dim_ <= 256, "bad indexer geometry");
        need(idx_top_k_ > 0 && idx_top_k_ % max_ratio == 0, "bad indexer.top_k");
        need(max_ratio < kIdxRawRing, "compress_ratio exceeds indexer ring size");
        qsa_sel_cap_ = idx_top_k_ + max_ratio - 1;
    }

    // Optional PLE (Per-Layer Embedding) n-gram engram
    has_ple_ = false;
    ple_layer_ = -1;
    if (const MetaValue* pl = find("ple.layers"); pl && pl->type == MetaType::ARRAY && !pl->items.empty()) {
        need(pl->items.size() == 1, "only single-layer PLE is supported");
        ple_layer_ = (int) pl->items[0].u;
        need(ple_layer_ >= 0 && ple_layer_ < n_layer_, "bad ple.layers index");
        ple_ngram_ = shape_i("ple.ngram_size");
        ple_per_gram_ = shape_i("ple.heads_per_ngram");
        ple_conv_k_ = shape_i("ple.conv_kernel");
        ple_head_dim_ = shape_i("embedding_length_per_layer_input");
        ple_n_heads_ = (ple_ngram_ - 1) * ple_per_gram_;
        ple_dim_ = ple_n_heads_ * ple_head_dim_;
        ple_dil_ = ple_ngram_;
        ple_hist_len_ = (ple_conv_k_ - 1) * ple_dil_;
        need(ple_ngram_ >= 2 && ple_ngram_ <= 8 && ple_per_gram_ >= 1 && ple_conv_k_ >= 1, "bad ple config");
        need(ple_dim_ == n_embd_, "ple_n_heads * ple_head_dim must equal embedding_length");

        ple_eos_ = shape_i("ple.eos_token_id");
        const MetaValue* img = find("ple.image_token_id");
        ple_img_ = (img && img->u != 0) ? (int32_t) img->u : ple_eos_;

        const MetaValue* mult = find("ple.layer_multipliers");
        const MetaValue* offs = find("ple.head_offsets");
        const MetaValue* vocs = find("ple.head_vocab_sizes");
        need(mult && mult->type == MetaType::ARRAY && (int) mult->items.size() == ple_ngram_,
             "bad ple.layer_multipliers");
        need(offs && offs->type == MetaType::ARRAY && (int) offs->items.size() == ple_n_heads_,
             "bad ple.head_offsets");
        need(vocs && vocs->type == MetaType::ARRAY && (int) vocs->items.size() == ple_n_heads_,
             "bad ple.head_vocab_sizes");
        ple_mult_.resize((size_t) ple_ngram_);
        for (int i = 0; i < ple_ngram_; ++i) ple_mult_[(size_t) i] = mult->items[(size_t) i].u;
        ple_offsets_.resize((size_t) ple_n_heads_);
        ple_vocab_sizes_.resize((size_t) ple_n_heads_);
        for (int i = 0; i < ple_n_heads_; ++i) {
            ple_offsets_[(size_t) i] = offs->items[(size_t) i].u;
            ple_vocab_sizes_[(size_t) i] = vocs->items[(size_t) i].u;
            need(ple_vocab_sizes_[(size_t) i] > 0, "zero ple.head_vocab_sizes entry");
        }

        // Keep the 11+ GB PLE table mmap'd on host; never upload to VRAM.
        const TensorInfo* pt = gg_->find("per_layer_token_embd.weight");
        need(pt != nullptr && pt->shape.size() == 2 && (int) pt->shape[0] == ple_head_dim_,
             "missing or bad per_layer_token_embd.weight");
        ple_type_ = pt->type;
        ple_table_rows_ = pt->shape[1];
        ple_table_ = gg_->data(*pt);
        const size_t payload = gg_->payload(*pt);
        need(ple_table_rows_ > 0 && payload % ple_table_rows_ == 0, "bad per_layer_token_embd payload");
        ple_row_bytes_ = payload / (size_t) ple_table_rows_;
        need(ple_type_ == kTypeF32 || type_converts(ple_type_), "unsupported per_layer_token_embd type");
        if (ple_type_ != kTypeF32 && ple_type_ != kTypeF16 && ple_type_ != kTypeBF16) {
            const int bv = type_block_values(ple_type_);
            need(bv > 0 && ple_head_dim_ % bv == 0, "ple_head_dim not divisible by block size");
        }
        for (int i = 0; i < ple_n_heads_; ++i)
            need(ple_offsets_[(size_t) i] + ple_vocab_sizes_[(size_t) i] <= ple_table_rows_,
                 "ple head offset + vocab_size exceeds per_layer_token_embd rows");
        has_ple_ = true;
    }

    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    lane_slots_ = true;
    swiglu_q8_ = true;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // Enable B6=2 (bitwise-exact 2-row-per-block multi-column MMVQ for Q4_K/Q5_K/Q6_K/IQ4_XS) on CUDA unless the user
    // explicitly set STRATA_B6_MMVQ_ROWS; measured +4-5% on Qwen4 DFlash2 with 0 extra VRAM.
    const char* b6_env = std::getenv("STRATA_B6_MMVQ_ROWS");
    if ((!b6_env || !*b6_env) && prev_b6_rows_ < 0) {
        prev_b6_rows_ = kernels::native_mmvq_b6_rows();
        kernels::native_mmvq_set_b6_rows(2);
    }
#endif
}

Dev Qwen4::load_hc_norm(const TensorInfo* t, const std::string& name) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    if (t->shape.size() == 2) return upload(t, name, n_embd_, hc_, kF32);
    return upload(t, name, hc_dim_, 1, kF32);
}

// SHALE_V07_WAVE1_GR_Q8_SOA: Opt-in load-time BF16 -> Dual-Plane Q8_0 SoA GR repack (STRATA_GR_Q8_SOA=1; =0 bit-exact BF16)
Qwen4::GrWeights Qwen4::load_gr(int il, const char* prefix, bool need_inject) {
    auto tname = [&](const char* suf) { return std::string(prefix) + suf; };
    auto get_t = [&](const char* suf) -> const TensorInfo* {
        const std::string s = tname(suf);
        return il >= 0 ? tensor(il, s.c_str()) : gg_->find(s);
    };
    auto full_name = [&](const char* suf) {
        const std::string s = tname(suf);
        return il >= 0 ? blk(il, s.c_str()) : s;
    };
    static const bool gr_q8_soa_on = [] {
        if (const char* v = std::getenv("STRATA_GR_Q8_SOA"); v != nullptr && v[0] != '\0')
            return std::atoi(v) != 0;
        if (const char* v = std::getenv("STRATA_GR_BF16_TO_Q8"); v != nullptr && v[0] != '\0')
            return std::atoi(v) != 0;
        return false;
    }();
    auto upload_gr_mat = [&](const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out) -> Dev {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (gr_q8_soa_on && il >= 0 && il < n_layer_ && t && t->type == kTypeBF16 &&
            (n_in & 255) == 0 && n_out > 0) {
            Dev d = upload_bf16_as_q8_soa(t, name, n_in, n_out);
            if (dense_ && d.type == 8u && d.soa == 2) {
                static bool logged = false;
                if (!logged) {
                    std::fprintf(stderr,
                                 "strata-poly: Wave 1 Load-Time BF16->Q8_0 Dual-Plane SoA GR enabled "
                                 "(STRATA_GR_Q8_SOA=1, arena-native 0-leak)\n");
                    logged = true;
                }
            }
            return d;
        }
#endif
        return upload(t, name, n_in, n_out, kAnyMat);
    };
    GrWeights w{};
    w.norm = load_hc_norm(get_t("_norm.weight"), full_name("_norm.weight"));
    if (need_inject && get_t("_down_inject.weight")) {
        const TensorInfo* tdi = get_t("_down_inject.weight");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        /* VENUS_IQ4NL_F16TC: split fused Q8_0 down_inject [10240, 324] -> Q8_0 SoA down [10240, 320] + F32 inject [10240, 4]
           so Wave 70C FP16TC GR / stay_bf16 / HC_SPLIT and Wave 70D decode fused GR-down all activate! */
        if (il >= 0 && il < n_layer_ && tdi->type == 8u && n_embd_ == 2560 && hc_ == 4 && hc_lr_ == 320) {
            w.down = upload_rows_sliced(tdi, full_name("_down_inject.weight"), hc_dim_, hc_lr_ + hc_,
                                        {{0, hc_lr_}}, kAnyMat);
            w.inject = upload_rows_sliced(tdi, full_name("_down_inject.weight"), hc_dim_, hc_lr_ + hc_,
                                          {{hc_lr_, hc_}}, kF32);
        } else
#endif
        {
            w.down_inject = upload_gr_mat(tdi, full_name("_down_inject.weight"),
                                          hc_dim_, hc_lr_ + hc_);
        }
    } else {
        w.down = upload_gr_mat(get_t("_down.weight"), full_name("_down.weight"), hc_dim_, hc_lr_);
        if (need_inject)
            w.inject = upload(get_t("_inject.weight"), full_name("_inject.weight"), hc_dim_, hc_, kAnyMat);
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (const TensorInfo* tup = get_t("_up.weight"); il >= 0 && il < n_layer_ && tup && tup->type == 20u && (hc_lr_ & 31) == 0) {
        w.up = upload_iq4nl_as_q8(tup, full_name("_up.weight"), hc_lr_, hc_dim_);
    } else
#endif
    {
        w.up = upload_gr_mat(get_t("_up.weight"), full_name("_up.weight"), hc_lr_, hc_dim_);
    }
    return w;
}

void Qwen4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    B.hc_attn = load_gr(il, "hc_attn", true);
    B.hc_ffn = load_gr(il, "hc_ffn", true);
    B.gdn = rec_layers_[(size_t) il];
    B.has_ple = has_ple_ && il == ple_layer_;
    // SHALE_V07_FIX_MTP_QSA_ROUTER_NAN: MTP blk.40 slim 8K VRAM ring has no host KV; disable QSA on it to avoid OOB >8191 & save 32.5 MiB
    B.idx_block = (B.gdn || mtp_ring_window_active(B)) ? 0 : compress_ratios_[(size_t) il];

    L.fixed = B.gdn || kv_ring() == 0;

    if (B.has_ple) {
        B.ple_key = mat("ple_key.weight", ple_dim_, hc_dim_);
        B.ple_value = mat("ple_value.weight", ple_dim_, n_embd_);
        B.ple_norm_key = load_hc_norm(tensor(il, "ple_norm_key.weight"), blk(il, "ple_norm_key.weight"));
        B.ple_norm_query = load_hc_norm(tensor(il, "ple_norm_query.weight"), blk(il, "ple_norm_query.weight"));
        B.ple_norm_conv = load_hc_norm(tensor(il, "ple_norm_conv.weight"), blk(il, "ple_norm_conv.weight"));
        B.ple_conv1d = f32("ple_conv1d.weight", ple_conv_k_, hc_dim_);
        ple_extra_off_ = extra_bytes_;
        extra_bytes_ += (size_t) (ple_ngram_ - 1) * sizeof(int32_t);
    }

    if (B.gdn) {
        if (tp2()) {
            // Wave 70B: generalized VPK = full_v_heads_ / full_k_heads_ (works for both 35B VPK=2 and 125B VPK=3!)
            const int vpk = full_v_heads_ / full_k_heads_;
            const int64_t kh_dim = (int64_t) k_heads_ * s_dim_;
            const int64_t fk_dim = (int64_t) full_k_heads_ * s_dim_;
            const int64_t r_off  = (int64_t) tp_rank_ * kh_dim;
            const int64_t rv_off = (int64_t) tp_rank_ * k_heads_;
            std::vector<std::pair<int64_t, int64_t>> conv_r = {{r_off, kh_dim}, {fk_dim + r_off, kh_dim}};
            std::vector<std::pair<int64_t, int64_t>> z_r;
            std::vector<std::pair<int64_t, int64_t>> vh_r;
            for (int p = 0; p < vpk; ++p) {
                conv_r.push_back({(int64_t) (2 + p) * fk_dim + r_off, kh_dim});
                z_r.push_back({(int64_t) p * fk_dim + r_off, kh_dim});
                vh_r.push_back({(int64_t) p * full_k_heads_ + rv_off, k_heads_});
            }
            std::vector<std::pair<int64_t, int64_t>> qkvz_r = conv_r;
            for (const auto& rg : z_r) qkvz_r.push_back({(int64_t) full_conv_dim_ + rg.first, rg.second});
            std::vector<std::pair<int64_t, int64_t>> ba_r = vh_r;
            for (const auto& rg : vh_r) ba_r.push_back({(int64_t) full_v_heads_ + rg.first, rg.second});
            if (tensor(il, "attn_qkv_gate.weight")) {
                B.wqkv_gate = upload_rows_sliced(tensor(il, "attn_qkv_gate.weight"), blk(il, "attn_qkv_gate.weight"),
                                                 n_embd_, full_conv_dim_ + full_d_inner_, qkvz_r, kAnyMat);
            } else {
                const TensorInfo* t_qkv = tensor(il, "attn_qkv.weight");
                const TensorInfo* t_z   = tensor(il, "attn_gate.weight");
                static const bool fuse_qkvz = [] {
                    const char* v = std::getenv("STRATA_Q4_FUSE_WQKV_GATE");
                    return !(v && v[0] != '\0' && std::atoi(v) == 0);
                }();
                if (fuse_qkvz && t_qkv && t_z && t_qkv->type == t_z->type) {
                    B.wqkv_gate = upload_rows_sliced_concat(t_qkv, full_conv_dim_, conv_r,
                                                            t_z, full_d_inner_, z_r,
                                                            blk(il, "attn_qkv_gate.weight"), n_embd_);
                } else {
                    B.wqkv = upload_rows_sliced(t_qkv, blk(il, "attn_qkv.weight"), n_embd_, full_conv_dim_, conv_r, kAnyMat);
                    B.wz   = upload_rows_sliced(t_z, blk(il, "attn_gate.weight"), n_embd_, full_d_inner_, z_r, kAnyMat);
                }
            }
            if (tensor(il, "ssm_beta_alpha.weight")) {
                B.beta_alpha = upload_rows_sliced(tensor(il, "ssm_beta_alpha.weight"), blk(il, "ssm_beta_alpha.weight"),
                                                  n_embd_, 2 * full_v_heads_, ba_r, kAnyMat);
            } else {
                const TensorInfo* t_beta  = tensor(il, "ssm_beta.weight");
                const TensorInfo* t_alpha = tensor(il, "ssm_alpha.weight");
                static const bool fuse_ba = [] {
                    const char* v = std::getenv("STRATA_Q4_FUSE_BETA_ALPHA");
                    return !(v && v[0] != '\0' && std::atoi(v) == 0);
                }();
                if (fuse_ba && t_beta && t_alpha && t_beta->type == t_alpha->type) {
                    B.beta_alpha = upload_rows_sliced_concat(t_beta, full_v_heads_, vh_r,
                                                             t_alpha, full_v_heads_, vh_r,
                                                             blk(il, "ssm_beta_alpha.weight"), n_embd_);
                } else {
                    B.alpha = upload_rows_sliced(t_alpha, blk(il, "ssm_alpha.weight"), n_embd_, full_v_heads_, vh_r, kAnyMat);
                    B.beta  = upload_rows_sliced(t_beta, blk(il, "ssm_beta.weight"), n_embd_, full_v_heads_, vh_r, kAnyMat);
                }
            }
            B.conv = upload_rows_sliced(tensor(il, "ssm_conv1d.weight"), blk(il, "ssm_conv1d.weight"),
                                        kConv, full_conv_dim_, conv_r, kF32);
            B.dt   = upload_cols_sliced(tensor(il, "ssm_dt.bias"), blk(il, "ssm_dt.bias"),
                                        full_v_heads_, 1, vh_r, kF32);
            B.a    = upload_cols_sliced(tensor(il, "ssm_a"), blk(il, "ssm_a"),
                                        full_v_heads_, 1, vh_r, kF32);
            B.o_norm = f32("ssm_norm.weight", s_dim_);
            B.wo   = upload_cols_sliced(tensor(il, "ssm_out.weight"), blk(il, "ssm_out.weight"),
                                        full_d_inner_, n_embd_, z_r, kAnyMat);
        } else {
            if (tensor(il, "attn_qkv_gate.weight")) {
                B.wqkv_gate = mat("attn_qkv_gate.weight", n_embd_, conv_dim_ + d_inner_);
            } else {
                static const bool fuse_qkvz = [] {
                    const char* v = std::getenv("STRATA_Q4_FUSE_WQKV_GATE");
                    return !(v && v[0] != '\0' && std::atoi(v) == 0);
                }();
                const TensorInfo* t_qkv = tensor(il, "attn_qkv.weight");
                const TensorInfo* t_z   = tensor(il, "attn_gate.weight");
                if (fuse_qkvz && t_qkv && t_z && t_qkv->type == t_z->type &&
                    kernels::dense_soa32_dims_supported((int) t_qkv->type, (int) n_embd_, (int) (conv_dim_ + d_inner_))) {
                    B.wqkv_gate = upload_concat(t_qkv, t_z, blk(il, "attn_qkv_gate.weight"), n_embd_, conv_dim_, d_inner_);
                } else {
                    B.wqkv = mat("attn_qkv.weight", n_embd_, conv_dim_);
                    B.wz = mat("attn_gate.weight", n_embd_, d_inner_);
                }
            }
            if (tensor(il, "ssm_beta_alpha.weight")) {
                B.beta_alpha = mat("ssm_beta_alpha.weight", n_embd_, 2 * v_heads_);
            } else {
                static const bool fuse_ba = [] {
                    const char* v = std::getenv("STRATA_Q4_FUSE_BETA_ALPHA");
                    return !(v && v[0] != '\0' && std::atoi(v) == 0);
                }();
                const TensorInfo* t_beta  = tensor(il, "ssm_beta.weight");
                const TensorInfo* t_alpha = tensor(il, "ssm_alpha.weight");
                if (fuse_ba && t_beta && t_alpha && t_beta->type == t_alpha->type &&
                    kernels::dense_soa32_dims_supported((int) t_beta->type, (int) n_embd_, (int) (2 * v_heads_))) {
                    B.beta_alpha = upload_concat(t_beta, t_alpha, blk(il, "ssm_beta_alpha.weight"), n_embd_, v_heads_, v_heads_);
                } else {
                    B.alpha = mat("ssm_alpha.weight", n_embd_, v_heads_);
                    B.beta = mat("ssm_beta.weight", n_embd_, v_heads_);
                }
            }
            B.conv = f32("ssm_conv1d.weight", kConv, conv_dim_);
            B.dt = f32("ssm_dt.bias", v_heads_);
            B.a = f32("ssm_a", v_heads_);
            B.o_norm = f32("ssm_norm.weight", s_dim_);
            B.wo = mat("ssm_out.weight", d_inner_, n_embd_);
        }
        ++n_gdn_;
    } else {
        if (tp2()) {
            const int64_t q_rows = (int64_t) 2 * n_head_ * head_dim_;
            const int64_t kv_rows = (int64_t) n_kv_ * head_dim_;
            const int64_t o_cols = (int64_t) n_head_ * head_dim_;
            B.wq = upload_rows_sliced(tensor(il, "attn_q.weight"), blk(il, "attn_q.weight"),
                                      n_embd_, (int64_t) 2 * full_n_head_ * head_dim_,
                                      {{(int64_t) tp_rank_ * q_rows, q_rows}}, kAnyMat);
            B.wk = upload_rows_sliced(tensor(il, "attn_k.weight"), blk(il, "attn_k.weight"),
                                      n_embd_, (int64_t) full_n_kv_ * head_dim_,
                                      {{(int64_t) tp_rank_ * kv_rows, kv_rows}}, kAnyMat);
            B.wv = upload_rows_sliced(tensor(il, "attn_v.weight"), blk(il, "attn_v.weight"),
                                      n_embd_, (int64_t) full_n_kv_ * head_dim_,
                                      {{(int64_t) tp_rank_ * kv_rows, kv_rows}}, kAnyMat);
            B.q_norm = f32("attn_q_norm.weight", head_dim_);
            B.k_norm = f32("attn_k_norm.weight", head_dim_);
            B.wo = upload_cols_sliced(tensor(il, "attn_output.weight"), blk(il, "attn_output.weight"),
                                      (int64_t) full_n_head_ * head_dim_, n_embd_,
                                      {{(int64_t) tp_rank_ * o_cols, o_cols}}, kAnyMat);
        } else {
            B.wq = mat("attn_q.weight", n_embd_, (int64_t) 2 * n_head_ * head_dim_);
            B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
            B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
            B.q_norm = f32("attn_q_norm.weight", head_dim_);
            B.k_norm = f32("attn_k_norm.weight", head_dim_);
            B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        }
        if (B.idx_block > 0 && !basinkv_on()) {
            B.idx_q_proj = mat("indexer.q_proj.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
            B.idx_k_proj = mat("indexer.k_proj.weight", n_embd_, idx_dim_);
            B.idx_q_norm = f32("indexer.q_norm.weight", idx_dim_);
            B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
            B.extra_off = extra_bytes_;
            extra_bytes_ += (size_t) (B.idx_block - 1) * (size_t) idx_dim_ * sizeof(float);
            ++n_qsa_;
        }
        ++n_attn_;
    }

    load_moe(il);
#if defined(STRATA_GPU_METAL)
    // Metal's q4_shexp_gate_mul reads sh_gate_inp directly as FP32.
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
#else
    B.sh_gate_inp = upload(tensor(il, "ffn_gate_inp_shexp.weight"), blk(il, "ffn_gate_inp_shexp.weight"),
                           n_embd_, 1, kExactBF16);
#endif

    if (il == n_layer_ - 1) {
        out_hc_ = load_gr(-1, "output_hc", false);
    }
}

void Qwen4::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = load_hc_norm(tensor(n_layer_, "nextn.hnorm.weight"), blk(n_layer_, "nextn.hnorm.weight"));
    d_hc_head_ = load_gr(n_layer_, "nextn.hc_head", false);

    // ---- opt-in Q4_0 draft LM head (STRATA_DRAFT_HEAD_Q4, default 1; =0 keeps the native head) ----
    {
        const char* hq = std::getenv("STRATA_DRAFT_HEAD_Q4");
        draft_head_q4_ = !(hq != nullptr && hq[0] == '0');
        const bool mtp_active = opt_.draft && opt_.window != 1 && (opt_.draft_model.empty() || dg_ != nullptr);
        if (draft_head_q4_ && mtp_active && output_.p) {
            if (!q4_draft_head_type_supported(output_.type))
                throw std::runtime_error("qwen4: STRATA_DRAFT_HEAD_Q4 does not support output.weight GGUF type " +
                                         std::to_string(output_.type));
            const int align = q4_draft_head_type_align(output_.type);
            if ((n_embd_ % align) != 0)
                throw std::runtime_error("qwen4: Q4 draft head requires n_embd divisible by " + std::to_string(align));
            std::vector<int32_t> dv_ids;
            if (!opt_.draft_vocab_file.empty()) {
                std::string err;
                if (!load_draft_vocab_file(opt_.draft_vocab_file, n_vocab_, dv_ids, err))
                    throw std::runtime_error("qwen4: " + err);
                draft_ids_ = dv_ids;   // compact row -> real token id (mapping for the pick)
                mtp_dvocab_ = (int32_t*) dmalloc(dv_ids.size() * sizeof(int32_t), "Q4 draft head vocab map");
                h2d(mtp_dvocab_, dv_ids.data(), dv_ids.size() * sizeof(int32_t));
            }
            const int64_t n_rows = !dv_ids.empty() ? (int64_t) dv_ids.size() : (int64_t) Engine::draft_rows();
            mtp_head_split22_ = q4_draft_head_opt_enabled();
            const size_t q4_bytes =
                mtp_head_split22_ ? q4_draft_head_split22_bytes(n_embd_, n_rows) : q4_draft_head_bytes(n_embd_, n_rows);
            const size_t act_bytes =
                mtp_head_split22_ ? q4_draft_head_split22_act_bytes(n_embd_) : q4_draft_head_act_bytes(n_embd_, 1);
            mtp_head_q4_ = dmalloc(q4_bytes, "Q4 draft head");
            mtp_head_q4_act_ = dmalloc(act_bytes, "Q4 draft head scratch");
            if (mtp_head_split22_) {
                q4_draft_head_split22_pack(output_.p, output_.type, n_embd_, n_vocab_, mtp_dvocab_, n_rows, mtp_head_q4_,
                                           st_);
            } else {
                q4_draft_head_pack(output_.p, output_.type, n_embd_, n_vocab_, mtp_dvocab_, n_rows, mtp_head_q4_, st_);
            }
            ck(cudaStreamSynchronize(cs(st_)), "Q4 draft head pack");
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: qwen4: %s draft head %d/%d rows (src type %u, %.1f MiB; "
                         "target output.weight untouched)\n",
                         mtp_head_split22_ ? "Split-2/2" : "Q4_0", mtp_head_rows_, n_vocab_, (unsigned) output_.type,
                         (double) q4_bytes / 1048576.0);
        } else if (mtp_active && output_.p) {
            std::fprintf(stderr, "strata-poly: qwen4: draft head native (STRATA_DRAFT_HEAD_Q4=0)\n");
        }
    }
}

void Qwen4::load_block_drafter() {
    if (opt_.draft_model.empty() || !opt_.draft || opt_.window <= 1 || dg_) return;
    if (tp2() && tp_rank_ == 1) return;
    if ((split_ && !tp2()) || opt_.batch > 0) {
        std::fprintf(stderr, "strata-poly: DFlash2 drafter disabled (%s)\n",
                     split_ ? "--layer-split is active" : "--batch > 0 is active");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "dflash2 load sync");

    DFlash2Drafter::LoadOptions opts;
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.quant = DFlash2Drafter::WeightQuant::kAuto;
    if (const char* cb = std::getenv("STRATA_POLY_DF2_CB_Q4"); cb && cb[0] == '1') opts.codebook_q4 = true;

    auto d = std::make_unique<DFlash2Drafter>();
    std::string err;
    if (!d->load(opt_.draft_model, device_, err, opts))
        throw std::runtime_error("failed to load DFlash2 drafter (" + opt_.draft_model + "): " + err);

    const uint8_t* te = tok_embd_;
    const uint32_t tt = tok_type_;
    const size_t trow = tok_row_;
    const int ne = n_embd_;
    const int nv = n_vocab_;
    if (!d->bind_host_embed(
            [te, tt, trow, ne, nv](int32_t tok, float* out) {
                if (tok < 0 || tok >= nv) {
                    std::memset(out, 0, (size_t) ne * sizeof(float));
                    return;
                }
                const uint8_t* src = te + (size_t) tok * trow;
                if (tt == kTypeF32) std::memcpy(out, src, (size_t) ne * sizeof(float));
                else type_to_floats(tt, src, out, ne);
            },
            err))
        throw std::runtime_error("failed to bind DFlash2 embeddings: " + err);

    std::vector<int32_t> dv_ids;
    int64_t head_rows = n_vocab_;
    int64_t active_head_rows = n_vocab_;
    if (!opt_.draft_vocab_file.empty()) {
        if (!load_draft_vocab_file(opt_.draft_vocab_file, n_vocab_, dv_ids, err))
            throw std::runtime_error("failed to load DFlash2 --draft-vocab-file: " + err);
        active_head_rows = (int64_t) dv_ids.size();
        std::fprintf(stderr,
                     "strata-poly: [dflash2] draft_vocab_file=%s (%zu/%d rows, overrides --draft-vocab/default)\n",
                     opt_.draft_vocab_file.c_str(), dv_ids.size(), n_vocab_);
    } else {
        if (const char* dv = std::getenv("STRATA_POLY_DF2_VOCAB"); dv && *dv) {
            const int v = std::atoi(dv);
            if (v > 0 && v < n_vocab_) head_rows = v;
        } else if (opt_.draft_vocab > 0 && opt_.draft_vocab < n_vocab_) {
            head_rows = opt_.draft_vocab;
        } else if (opt_.draft_vocab < 0) {
            head_rows = Engine::draft_rows();
        }
        active_head_rows = head_rows;
    }
    // Without --draft-vocab-file, slice output_.p in-place to the first head_rows tokens (zero extra head VRAM);
    // with --draft-vocab-file, bind against full n_vocab_ and gather the selected shortlist rows on GPU.
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (tp2()) {
        const TensorInfo* hsrc = gg_->find("output.weight");
        if (!hsrc) hsrc = gg_->find("token_embd.weight");
        if (!hsrc) throw std::runtime_error("qwen4: missing output.weight for TP=2 DFlash2");
        const size_t rb = shale::tp2::quant_row_bytes(hsrc->type, n_embd_);
        const int64_t up_rows = !dv_ids.empty() ? (int64_t) n_vocab_ : head_rows;
        const size_t up_bytes = (size_t) up_rows * rb;
        void* d_full_head = nullptr;
        ck(cudaMalloc(&d_full_head, up_bytes), "TP2 DFlash2 full head alloc");
        ck(cudaMemcpy(d_full_head, home(*hsrc).data(*hsrc), up_bytes, cudaMemcpyHostToDevice),
           "TP2 DFlash2 full head h2d");
        const bool ok_h = d->bind_head(d_full_head, hsrc->type, head_rows, dv_ids, err, output_.scale);
        if (!ok_h) { cudaFree(d_full_head); throw std::runtime_error("failed to bind DFlash2 LM head: " + err); }
        if (d->uses_own_head()) {
            ck(cudaDeviceSynchronize(), "TP2 DFlash2 head gather sync");
            cudaFree(d_full_head);
        } else {
            df2_tp2_head_ = d_full_head;
        }
        std::fprintf(stderr,
                     "strata-poly: [tp2] DFlash2 Rank-0 head bound from raw GGUF (type=%u, rows=%lld, active=%lld, own_head=%d, quant=%s, vram=%.1f MiB)\n",
                     (unsigned) hsrc->type, (long long) up_rows, (long long) active_head_rows,
                     d->uses_own_head() ? 1 : 0, d->weight_quant_name(),
                     (double) d->vram_bytes() / 1048576.0);
    } else
#endif
    {
        if (!d->bind_head(output_.p, output_.type, head_rows, dv_ids, err, output_.scale))
            throw std::runtime_error("failed to bind DFlash2 LM head: " + err);
    }

    opt_.window = std::min(opt_.window, d->block_size());
    const int max_d = std::max(1, std::min(d->block_size() - 1, opt_.window - 1));
    d->set_max_drafts(max_d);
    if (!d->prepare(d->landing(), err))
        throw std::runtime_error("failed to prepare DFlash2 graphs: " + err);

    df2_tap_mode_ = qwen4_df2_tap_mode();
    df2_tap_slot_.assign((size_t) n_layer_, -1);
    df2_head_tap_slot_.assign((size_t) n_layer_, -1);
    const auto& taps = d->tap_layers();
    std::string tap_list_str;
    for (int s = 0; s < (int) taps.size(); ++s) {
        const int il = taps[(size_t) s];
        if (df2_tap_mode_ != 0 && il + 1 >= 0 && il + 1 < n_layer_) {
            df2_head_tap_slot_[(size_t) (il + 1)] = s;
            if (!tap_list_str.empty()) tap_list_str += ",";
            tap_list_str += std::to_string(il + 1);
        } else if (il >= 0 && il < n_layer_) {
            df2_tap_slot_[(size_t) il] = s;
            if (!tap_list_str.empty()) tap_list_str += ",";
            tap_list_str += std::to_string(il) + "(tail)";
        }
    }

    const size_t tap_floats = (size_t) d->n_taps() * (size_t) n_embd_;
    h_df2_ring_ = (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float), "DFlash2 prompt tap ring");
    d_df2_stage_ = (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float), "DFlash2 prompt tap stage");
    d_df2_backup_ =
        (float*) dmalloc((size_t) DFlash2Drafter::kMaxRows * tap_floats * sizeof(float), "DFlash2 landing backup");
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev_df2_tap");
    ev_df2_tap_ = ev;
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_row_off_ = 0;
    df2_in_replay_ = false;
    df2_ring_dirty_ = false;

    std::fprintf(stderr,
                 "strata-poly: DFlash2 drafter loaded (%s, %d layers, block=%d, taps=%d [%s:%s], head_vocab=%lld/%d, "
                 "causal=%d, %.1f MiB VRAM, capture=%.1f ms)\n",
                 d->weight_quant_name(), d->config().num_layers, d->block_size(), d->n_taps(),
                 df2_tap_mode_ != 0 ? "gr_read_head" : "hc_mean_tail", tap_list_str.c_str(),
                 (long long) active_head_rows, n_vocab_, d->is_causal() ? 1 : 0,
                 (double) d->vram_bytes() / 1048576.0, d->ms_capture);
    df2_ = std::move(d);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    /* SHALE_Q38_WAVE29A_GREENCTX_ASYNC: partition SMs via cuGreenCtxCreate for q4_gdn_replay + DFlash2 overlap (opt-in: default 0 to avoid +180 MiB ctx VRAM on 22GB) */
    static const bool gc_on = [] {
        const char* v = std::getenv("STRATA_GREEN_CTX");
        return v && v[0] != 0 && std::atoi(v) != 0;
    }();
    if (gc_on && gdn_pingpong_enabled()) {
        int want_gdn_sm = 24;
        if (const char* v = std::getenv("STRATA_GREEN_CTX_GDN_SM"); v && v[0] != '\0') {
            const int parsed = std::atoi(v);
            if (parsed >= 2) want_gdn_sm = parsed;
        }
        CUdevice cu_dev = 0;
        CUdevResource sm_all{};
        if (cuDeviceGet(&cu_dev, device_) == CUDA_SUCCESS &&
            cuDeviceGetDevResource(cu_dev, &sm_all, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
            sm_all.sm.smCount >= 16) {
            const int total_sm = (int) sm_all.sm.smCount;
            want_gdn_sm = std::clamp(want_gdn_sm & ~1, 2, total_sm - 8);
            CUdevResource res_gdn{}, res_df2{};
            unsigned int nb = 1;
            CUdevResourceDesc desc_gdn = nullptr, desc_df2 = nullptr;
            CUgreenCtx gc_g = nullptr, gc_d = nullptr;
            CUstream st_g = nullptr, st_d = nullptr;
            int prio_lo = 0, prio_hi = 0;
            (void) cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
            if (cuDevSmResourceSplitByCount(&res_gdn, &nb, &sm_all, &res_df2, 0, (unsigned) want_gdn_sm) == CUDA_SUCCESS &&
                res_gdn.sm.smCount >= 2 && res_df2.sm.smCount >= 2 &&
                cuDevResourceGenerateDesc(&desc_gdn, &res_gdn, 1) == CUDA_SUCCESS &&
                cuDevResourceGenerateDesc(&desc_df2, &res_df2, 1) == CUDA_SUCCESS &&
                cuGreenCtxCreate(&gc_g, desc_gdn, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                cuGreenCtxCreate(&gc_d, desc_df2, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                cuGreenCtxStreamCreate(&st_g, gc_g, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                cuGreenCtxStreamCreate(&st_d, gc_d, CU_STREAM_NON_BLOCKING, prio_hi) == CUDA_SUCCESS) {
                cudaEvent_t e1 = nullptr, e2 = nullptr;
                if (cudaEventCreateWithFlags(&e1, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&e2, cudaEventDisableTiming) == cudaSuccess) {
                    gc_gdn_ = (void*) gc_g;
                    gc_df2_ = (void*) gc_d;
                    st_gdn_gc_ = (void*) st_g;
                    st_df2_gc_ = (void*) st_d;
                    ev_gdn_gc_start_ = (void*) e1;
                    ev_gdn_gc_done_ = (void*) e2;
                    gc_gdn_sm_ = (int) res_gdn.sm.smCount;
                    gc_df2_sm_ = (int) res_df2.sm.smCount;
                    std::fprintf(stderr,
                                 "strata-poly: Wave 29A GreenCtx SM partition active: GDN_replay=%d SM + DFlash2=%d SM "
                                 "(total %d SM, 48-layer trunk stays 100%% full SM)\n",
                                 gc_gdn_sm_, gc_df2_sm_, total_sm);
                } else {
                    if (e1) cudaEventDestroy(e1);
                    if (e2) cudaEventDestroy(e2);
                    cuStreamDestroy(st_g);
                    cuStreamDestroy(st_d);
                    cuGreenCtxDestroy(gc_g);
                    cuGreenCtxDestroy(gc_d);
                }
            } else {
                if (st_g) cuStreamDestroy(st_g);
                if (st_d) cuStreamDestroy(st_d);
                if (gc_g) cuGreenCtxDestroy(gc_g);
                if (gc_d) cuGreenCtxDestroy(gc_d);
            }
        }
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (!st_gdn_gc_ && gdn_pingpong_enabled()) {
        int prio_lo = 0, prio_hi = 0;
        (void) cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        cudaStream_t st_a = nullptr;
        cudaEvent_t e1 = nullptr, e2 = nullptr;
        if (cudaStreamCreateWithPriority(&st_a, cudaStreamNonBlocking, prio_lo) == cudaSuccess &&
            cudaEventCreateWithFlags(&e1, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&e2, cudaEventDisableTiming) == cudaSuccess) {
            st_gdn_async_ = (void*) st_a;
            ev_gdn_async_start_ = (void*) e1;
            ev_gdn_async_done_ = (void*) e2;
        } else {
            if (e1) cudaEventDestroy(e1);
            if (e2) cudaEventDestroy(e2);
            if (st_a) cudaStreamDestroy(st_a);
        }
    }
#endif
#if !defined(STRATA_GPU_METAL)
    if (opt_.window > kSnapPlaces + 1) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t extra = (size_t) (opt_.window - 1 - kSnapPlaces) * recurrent_floats() * sizeof(float);
            if (free_b > extra + (size_t(1536) << 20)) full_snaps_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
}

size_t Qwen4::recurrent_floats() const {
    size_t n = size_t(n_gdn_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
    if (has_ple_ && runs(ple_layer_)) n += size_t(ple_hist_len_) * (size_t) hc_dim_;
    return n;
}

size_t Qwen4::extra_bytes() const { return extra_bytes_; }

int Qwen4::widest() const { return std::max({hc_dim_, d_inner_, n_head_ * head_dim_, 2 * n_embd_}); }

void Qwen4::alloc_caches() {
    const int ring = kv_ring();
    const bool rk4 = is_rk4v4();
    if (ring > 0 && !axes_)
        std::fprintf(stderr, "strata-poly: Qwen4 KV resident: %d cells in VRAM, %d in pinned RAM\n",
                     ring, opt_.max_context);
    if (opt_.kv_format == KvFmt::kQ8_0 && !axes_) {
        const size_t row_bytes = (size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        std::fprintf(stderr, "strata-poly: Qwen4 q8_0 KV cache: %zu bytes a row\n", row_bytes);
    }
    if (opt_.kv_format == KvFmt::kQ4_0 && !axes_) {
        const size_t q4_row_bytes = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        std::fprintf(stderr, "strata-poly: Qwen4 q4_0 KV cache: %zu bytes a row (%zu K + %zu V)\n", 2 * q4_row_bytes,
                     q4_row_bytes, q4_row_bytes);
    }

    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    const size_t width = (size_t) n_kv_ * head_dim_;
    const size_t codes_row = width;
    const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t k_codes_row = rk4 ? (width / 2) : codes_row;
    const size_t k_scales_row = rk4 ? ((size_t) n_kv_ * (head_dim_ / 64) * sizeof(uint16_t)) : scales_row;
    const size_t v_codes_row = rk4 ? (width / 2) : codes_row;
    const size_t v_scales_row = scales_row;
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    if (rk4 && !axes_) {
        std::fprintf(stderr,
                     "strata-poly: Qwen4 rk4v4 4-bit KV cache: %zu bytes/layer/tok "
                     "(K: %zu+%zu B, V: %zu+%zu B; vs q8_0 1088 B, -48.5%%)\n",
                     k_codes_row + k_scales_row + v_codes_row + v_scales_row,
                     k_codes_row, k_scales_row, v_codes_row, v_scales_row);
    }

    int8_t* codes = nullptr;
    uint16_t* scales = nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (opt_.kv_format == KvFmt::kQ8_0 && ring == 0) {
        int attn_n = 0;
        for (int il = 0; il < (int) blocks_.size(); ++il) attn_n += runs(il) && !blocks_[(size_t) il].gdn;
        kv_rs_ = size_t(attn_n) * 2 * width;
        if (kv_rs_) {
            codes = (int8_t*) kv_alloc(kv_rs_, 1);
            scales = (uint16_t*) kv_alloc(kv_rs_ / 32 * sizeof(uint16_t), 1);
        }
    }
#endif

    float* st = state_;
    int basin_idx = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.has_ple) {
            B.ple_hist = st;
            st += ple_n;
        }
        if (B.gdn) {
            B.past = st;
            st += past_n;
            B.s = st;
            st += s_n;
        } else if (basinkv_on()) {
            B.basin_layer = basin_idx++;
        } else {
            if (codes) {
                B.k_codes = codes;
                B.v_codes = codes + width;
                B.k_scales = scales;
                B.v_scales = scales + width / 32;
                codes += 2 * width;
                scales += 2 * width / 32;
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                if (ring == 0) {
                    B.k_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
                    B.v_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
                }
                B.k_codes = (int8_t*) kv_alloc(codes_row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
                B.v_codes = (int8_t*) kv_alloc(codes_row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    B.h_k_q4 = (block_q4_0*) hmalloc(full * q4_row, "pinned RAM attention k_q4");
                    B.h_v_q4 = (block_q4_0*) hmalloc(full * q4_row, "pinned RAM attention v_q4");
                }
            } else if (opt_.kv_format == KvFmt::kQ8_0 || rk4) {
                const bool mtp_slim = (ring > 0) && mtp_ring_window_active(B);
                if (mtp_slim) {
                    // Slim MTP blk.40 to exact power-of-2 sliding window (default 8192) via seq_alloc and skip
                    // full-context pinned host RAM (reclaims ~59.5 MiB VRAM + 544 MiB@512K / 1.06 GiB@1M host RAM).
                    const int mring = mtp_kv_ring();
                    B.k_codes  = (int8_t*)   seq_alloc((size_t) mring * k_codes_row,  "MTP ring k_codes");
                    B.k_scales = (uint16_t*) seq_alloc((size_t) mring * k_scales_row, "MTP ring k_scales");
                    B.v_codes  = (int8_t*)   seq_alloc((size_t) mring * v_codes_row,  "MTP ring v_codes");
                    B.v_scales = (uint16_t*) seq_alloc((size_t) mring * v_scales_row, "MTP ring v_scales");
                    if (!axes_) {
                        ck(cudaMemset(B.k_codes,  0, (size_t) mring * k_codes_row),  "MTP ring k_codes zero");
                        ck(cudaMemset(B.k_scales, 0, (size_t) mring * k_scales_row), "MTP ring k_scales zero");
                        ck(cudaMemset(B.v_codes,  0, (size_t) mring * v_codes_row),  "MTP ring v_codes zero");
                        ck(cudaMemset(B.v_scales, 0, (size_t) mring * v_scales_row), "MTP ring v_scales zero");
                        const size_t tok_b = k_codes_row + k_scales_row + v_codes_row + v_scales_row;
                        std::fprintf(stderr,
                                     "strata-poly: Qwen4 MTP blk.%d slim ring: %d rows (%.2f MiB VRAM, 0 B host RAM; "
                                     "saved %.1f MiB host RAM, window=%d)\n",
                                     il, mring, (double) ((size_t) mring * tok_b) / 1048576.0,
                                     (double) ((size_t) opt_.max_context * tok_b) / 1048576.0, mtp_kv_window());
                    }
                } else {
                    B.k_codes  = (int8_t*)   kv_alloc(k_codes_row, 1);
                    B.k_scales = (uint16_t*) kv_alloc(k_scales_row, 1);
                    B.v_codes  = (int8_t*)   kv_alloc(v_codes_row, 1);
                    B.v_scales = (uint16_t*) kv_alloc(v_scales_row, 1);
                    if (ring > 0 && !axes_) {
                        const size_t full = (size_t) opt_.max_context;
                        const bool map_uva =
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                            B.idx_block > 0 && (ring & (ring - 1)) == 0 && ring > qsa_dense_limit(B.idx_block) &&
                            ([] {
                                const char* v = std::getenv("STRATA_UVA_QSA");
                                return !(v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N'));
                            })();
#else
                            false;
#endif
                        B.h_k_codes  = (int8_t*)   hmalloc(full * k_codes_row,  "pinned RAM attention k_codes", map_uva);
                        B.h_k_scales = (uint16_t*) hmalloc(full * k_scales_row, "pinned RAM attention k_scales", map_uva);
                        B.h_v_codes  = (int8_t*)   hmalloc(full * v_codes_row,  "pinned RAM attention v_codes", map_uva);
                        B.h_v_scales = (uint16_t*) hmalloc(full * v_scales_row, "pinned RAM attention v_scales", map_uva);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                        if (map_uva) {
                            void *dkc = nullptr, *dks = nullptr, *dvc = nullptr, *dvs = nullptr;
                            if (cudaHostGetDevicePointer(&dkc, B.h_k_codes, 0) == cudaSuccess &&
                                cudaHostGetDevicePointer(&dks, B.h_k_scales, 0) == cudaSuccess &&
                                cudaHostGetDevicePointer(&dvc, B.h_v_codes, 0) == cudaSuccess &&
                                cudaHostGetDevicePointer(&dvs, B.h_v_scales, 0) == cudaSuccess) {
                                B.d_h_k_codes  = (int8_t*) dkc;
                                B.d_h_k_scales = (uint16_t*) dks;
                                B.d_h_v_codes  = (int8_t*) dvc;
                                B.d_h_v_scales = (uint16_t*) dvs;
                            } else {
                                cudaGetLastError();
                            }
                        }
#endif
                    }
                }
            } else {
                B.keys = (uint16_t*) kv_alloc(row, 1);
                B.vals = (uint16_t*) kv_alloc(row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    B.h_keys = (uint16_t*) hmalloc(full * row, "pinned RAM attention keys");
                    B.h_vals = (uint16_t*) hmalloc(full * row, "pinned RAM attention vals");
                }
            }
            if (B.idx_block > 0) {
                B.idx_raw_ring = (float*) seq_alloc((size_t) kIdxRawRing * (size_t) idx_dim_ * sizeof(float),
                                                    "QSA indexer raw ring");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                const int pf_mask = q4_pf_512k_v06_mask();
                idx_pool_i8_  = (pf_mask & 4) != 0;
                idx_pool_f16_ = !idx_pool_i8_ && ((pf_mask & 2) != 0);
#else
                idx_pool_i8_  = false;
                idx_pool_f16_ = false;
#endif
                const size_t n_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
                if (idx_pool_i8_) {
                    if (ring > 0) {
                        B.idx_pool = seq_alloc(n_blocks * ((size_t) idx_dim_ + sizeof(uint16_t)),
                                               "QSA indexer INT8 split-plane pool (streamed KV)");
                        B.idx_pool_s = reinterpret_cast<uint16_t*>(
                            static_cast<uint8_t*>(B.idx_pool) + n_blocks * (size_t) idx_dim_);
                    } else {
                        B.idx_pool   = kv_alloc((size_t) idx_dim_, B.idx_block);
                        B.idx_pool_s = (uint16_t*) kv_alloc(sizeof(uint16_t), B.idx_block);
                    }
                } else {
                    const size_t idx_blk_b = idx_pool_block_bytes();
                    if (ring > 0) {
                        B.idx_pool = seq_alloc(n_blocks * idx_blk_b, "QSA indexer pool (streamed KV)");
                    } else {
                        B.idx_pool = kv_alloc(idx_blk_b, B.idx_block);
                    }
                }
            }
        }
    }
    if ((idx_pool_i8_ || idx_pool_f16_) && n_qsa_ > 0) {
        size_t total_blks = 0;
        for (const Block& B : blocks_) {
            if (B.idx_pool && B.idx_block > 0) total_blks += (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
        }
        const size_t fp32_bytes = total_blks * (size_t) idx_dim_ * sizeof(float);
        const size_t cur_bytes  = total_blks * idx_pool_block_bytes();
        const double saved_mib  = (double) (fp32_bytes - cur_bytes) / 1048576.0;
        if (idx_pool_i8_) {
            const size_t fp16_bytes = total_blks * (size_t) idx_dim_ * sizeof(uint16_t);
            const double vs_f16_mib = (double) (fp16_bytes - cur_bytes) / 1048576.0;
            std::fprintf(stderr,
                         "strata-poly: Wave C1 Split-Plane INT8 idx_pool enabled (%d QSA layers, %.1f MiB VRAM, "
                         "saves %.1f MiB vs FP32 / %.1f MiB vs FP16)\n",
                         n_qsa_, (double) cur_bytes / 1048576.0, saved_mib, vs_f16_mib);
        } else {
            std::fprintf(stderr, "strata-poly: Shale v0.6 512K FP16 idx_pool enabled (%d QSA layers, saves %.1f MiB VRAM)\n",
                         n_qsa_, saved_mib);
        }
    }

    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), size_t(1), (size_t) rows_);
    if (axes_) return;

    if (basinkv_on() && basin_idx > 0) {
        BasinKvConfig cfg;
        cfg.n_layers     = basin_idx;
        cfg.n_head_q     = n_head_;
        cfg.n_head_kv    = n_kv_;
        cfg.head_dim     = head_dim_;
        cfg.rope_dim     = n_rot_;
        cfg.block_size   = 16;
        basinkv_partition_window(opt_.basinkv_resident, cfg.block_size,
                                 cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len  = opt_.max_context;
        cfg.transfer_cap = opt_.basinkv_cap;
        cfg.quest_alpha  = opt_.basinkv_alpha;
        cfg.sphere_beta  = opt_.basinkv_beta;
        cfg.index_mode   = basinkv_parse_index_mode(opt_.basinkv_index);
        cfg.host_quant   = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        cfg.device_id    = device_;
        basinkv_ = std::make_unique<BasinKvPool>();
        basinkv_->init(cfg);
        const BasinKvFootprint fp = basinkv_->footprint();
        const double mib = 1.0 / double(1024 * 1024);
        std::fprintf(stderr,
                     "strata-poly: Qwen4 BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                     "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, UVA=%s | "
                     "GPU %.1f MiB (hot %.1f + idx %.1f + meta %.1f), pinned RAM %.1f MiB\n",
                     cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                     cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                     cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                     basinkv_->is_using_uva() ? "on" : "off (staged fallback)",
                     fp.gpu_total_bytes * mib, fp.gpu_hot_kv_bytes * mib, fp.gpu_index_bytes * mib,
                     fp.gpu_meta_bytes * mib, fp.host_pinned_bytes * mib);
        basin_stage_rows_ = std::min(opt_.max_context, std::max(4096, rows_));
        basin_stage_k_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row, "BasinKV prefill stage K");
        basin_stage_v_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row, "BasinKV prefill stage V");
    }

    // Ensure score_ holds both dense attention scores and QSA split-K partial buffers (<= 16 rows).
    const size_t dense_sf = (size_t) chunk_ * (size_t) n_head_ * (size_t) opt_.max_context;
    const size_t qsa_chunks = (qsa_sel_cap_ > 0 && !basinkv_on()) ? (size_t) ((qsa_sel_cap_ + 63) / 64) : 0;
    const size_t qsa_part_sf = qsa_chunks > 0 ? size_t(16) * (size_t) n_head_ * qsa_chunks * (size_t) (head_dim_ + 2) : 0;
    const size_t qsa_score_min = (qsa_sel_cap_ > 0 && !basinkv_on()) ? (size_t) std::max(8, opt_.window) * (size_t) ((opt_.max_context + 3) / 4) : 0;
    score_floats_ = std::max({dense_sf, qsa_part_sf, qsa_score_min});
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    score_ = (float*) dmalloc(score_floats_ * sizeof(float), "the attention's scores");
    if (qsa_sel_cap_ > 0 && !basinkv_on()) {
        score_f16_ = (q4_pf_512k_v06_mask() & 8) != 0;
        const size_t ws_bytes = q4_qsa_topk_ws_bytes(8);
        qsa_topk_ws_ = dmalloc(ws_bytes, "QSA parallel top-k workspace");
        ck(cudaMemset(qsa_topk_ws_, 0, ws_bytes), "QSA top-k workspace zero");
        if (score_f16_) {
            std::fprintf(stderr,
                         "strata-poly: Wave C1 non-negative FP16 score_ + 16-bit exact Top-K enabled "
                         "(%zuM uint16 slots in %.1f MiB, 0 B extra VRAM)\n",
                         (score_floats_ * 2) >> 20, (double) (score_floats_ * sizeof(float)) / 1048576.0);
        }
    }
#endif

    if (has_ple_ && runs(ple_layer_)) {
        ple_ring_.assign((size_t) (opt_.batch + 1), {});
        for (auto& rg : ple_ring_) rg.fill(ple_eos_);
        ple_idx_.resize((size_t) rows_ * (size_t) ple_n_heads_);
        h_ple_emb_ = (float*) hmalloc((size_t) rows_ * (size_t) ple_dim_ * sizeof(float), "pinned PLE embeddings");
        cudaStream_t pst = nullptr;
        ck(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking), "ple_stream");
        ple_stream_ = pst;
        cudaEvent_t pev = nullptr;
        ck(cudaEventCreateWithFlags(&pev, cudaEventDisableTiming), "ev_ple");
        ev_ple_ = pev;
        cudaEvent_t puev = nullptr;
        ck(cudaEventCreateWithFlags(&puev, cudaEventDisableTiming), "ev_ple_used");
        ev_ple_used_ = puev;
    }

    if (ring > 0) {
        int n_uva_qsa = 0;
        for (const Block& B : blocks_)
            if (uva_qsa_direct(B)) ++n_uva_qsa;
        if (n_uva_qsa > 0) {
            std::fprintf(stderr,
                         "strata-poly: Shale v0.3.1 UVA hybrid hot/cold ring QSA enabled on %d/%d attn layers "
                         "(hot_ring=%d, max_context=%d, 0 B extra VRAM)\n",
                         n_uva_qsa, n_attn_, ring, opt_.max_context);
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        /* SHALE_Q38_WAVE18_512K_FLAT: Allocate 1 shared full-context rk4v4 VRAM stage (280 MiB @ 512K) reused across all 12 QSA layers! */
        static const bool layer_kv_on = [] {
            const char* v = std::getenv("STRATA_PF_LAYER_KV_STAGE");
            return !(v && v[0] != '\0' && std::atoi(v) == 0);
        }();
        if (layer_kv_on && rk4 && n_uva_qsa > 0 && opt_.max_context > ring && !layer_kv_kc_) {
            const size_t full = (size_t) opt_.max_context;
            const size_t tok_b = k_codes_row + k_scales_row + v_codes_row + v_scales_row;
            layer_kv_kc_ = (int8_t*)   dmalloc(full * k_codes_row,  "QSA layer-resident rk4v4 k_codes");
            layer_kv_ks_ = (uint16_t*) dmalloc(full * k_scales_row, "QSA layer-resident rk4v4 k_scales");
            layer_kv_vc_ = (int8_t*)   dmalloc(full * v_codes_row,  "QSA layer-resident rk4v4 v_codes");
            layer_kv_vs_ = (uint16_t*) dmalloc(full * v_scales_row, "QSA layer-resident rk4v4 v_scales");
            layer_kv_cap_ = opt_.max_context;
            std::fprintf(stderr,
                         "strata-poly: Wave 18 layer-resident rk4v4 KV stage ready (%lld rows / %.1f MiB VRAM, shared across %d QSA layers)\n",
                         (long long) layer_kv_cap_, (double) (full * tok_b) / 1048576.0, n_uva_qsa);
        }
        if (n_uva_qsa > 0 && opt_.max_context > ring && (q4_pf_512k_v06_mask() & 1)) {
            int min_blk = 0;
            for (const Block& B : blocks_) {
                if (uva_qsa_direct(B) && B.idx_block > 0) {
                    min_blk = (min_blk == 0) ? B.idx_block : std::min(min_blk, B.idx_block);
                }
            }
            if (min_blk > 0) {
                // SHALE_V07_GSQ_TURBO_WAVE2: allow STRATA_COLD_STAGE_ROWS override (e.g. 40960 saves 43 MiB on tight 22GB models)
                const int default_cap = [] (bool is_rk4) {
                    const char* v = std::getenv("STRATA_COLD_STAGE_ROWS");
                    if (v && v[0] != '\0') {
                        const int x = std::atoi(v);
                        if (x >= 8192) return x;
                    }
                    return is_rk4 ? 163840 : 81920;
                }(rk4);
                int cap_rows = std::min(default_cap, opt_.max_context - ring + rows_);
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    if (total_b > 0 && total_b < (size_t(14) << 30)) {
                        cap_rows = std::min(cap_rows, rk4 ? 65536 : 32768);
                    }
                } else {
                    (void) cudaGetLastError();
                }
                cap_rows = ((cap_rows + min_blk - 1) / min_blk) * min_blk;
                const int max_cold_blocks = (opt_.max_context + min_blk - 1) / min_blk;
                const int cap_blocks = cap_rows / min_blk;
                const int max_tiles = (max_cold_blocks + 1023) / 1024;
                cold_stage_cap_rows_ = cap_rows;
                cold_blk_map_cap_ = max_cold_blocks;
                cold_k_codes_  = (int8_t*)   dmalloc((size_t) cap_rows * k_codes_row,  "QSA cold stage k_codes");
                cold_k_scales_ = (uint16_t*) dmalloc((size_t) cap_rows * k_scales_row, "QSA cold stage k_scales");
                cold_v_codes_  = (int8_t*)   dmalloc((size_t) cap_rows * v_codes_row,  "QSA cold stage v_codes");
                cold_v_scales_ = (uint16_t*) dmalloc((size_t) cap_rows * v_scales_row, "QSA cold stage v_scales");
                cold_blk_map_  = (int32_t*)  dmalloc((size_t) max_cold_blocks * sizeof(int32_t), "QSA cold blk_map");
                cold_blk_list_ = (int32_t*)  dmalloc((size_t) cap_blocks * sizeof(int32_t), "QSA cold blk_list");
                cold_cta_sums_ = (int32_t*)  dmalloc((size_t) max_tiles * sizeof(int32_t), "QSA cold cta_sums");
                cold_total_u_  = (int32_t*)  dmalloc(sizeof(int32_t), "QSA cold total_u");
                h_cold_u_      = (int32_t*)  hmalloc(sizeof(int32_t), "QSA cold host total_u");
                const size_t tok_b = k_codes_row + k_scales_row + v_codes_row + v_scales_row;
                const double stage_mib = (double) ((size_t) cap_rows * tok_b +
                                                   ((size_t) max_cold_blocks + (size_t) cap_blocks + (size_t) max_tiles + 1) * sizeof(int32_t)) / 1048576.0;
                std::fprintf(stderr,
                             "strata-poly: Shale v0.6 512K batch-coalesced cold KV stage enabled "
                             "(%s, %d rows / %.1f MiB VRAM, STRATA_PF_512K_V06=%d)\n",
                             rk4 ? "rk4v4" : "q8_0", cap_rows, stage_mib, q4_pf_512k_v06_mask());

                // Partition the exact same ~85 MiB staging pool + cold_blk_map_ metadata for 0-extra-VRAM
                // per-layer GPU cross-step cold-block caching during 256K-1M decode (STRATA_DEC_512K_V06).
                int n_cache_layers = 0;
                for (Block& B : blocks_) {
                    if (uva_qsa_direct(B) && B.idx_block == min_blk) {
                        B.cold_cache_layer = n_cache_layers++;
                    }
                }
                if (n_cache_layers > 0 && cap_blocks >= n_cache_layers * 64) {
                    const int per_layer_blks = cap_blocks / n_cache_layers;
                    int n_sets = 256;
                    while (n_sets > 32 && (per_layer_blks / n_sets) < 2) n_sets >>= 1;
                    const int max_ways = rk4 ? q4_qsa_dec_cache_max_ways() : 8;
                    int ways = std::min(max_ways, per_layer_blks / n_sets);
                    constexpr int kMissCap = 4096;
                    while (ways > 2 &&
                           cold_blk_map_cap_ < n_cache_layers * n_sets * ways + n_cache_layers * n_sets + 2 * kMissCap) {
                        --ways;
                    }
                    const int tags_n = n_cache_layers * n_sets * ways;
                    const int rr_n   = n_cache_layers * n_sets;
                    if (ways >= 2 && cold_blk_map_cap_ >= tags_n + rr_n + 2 * kMissCap) {
                        dec_cache_sets_        = n_sets;
                        dec_cache_ways_        = ways;
                        dec_cache_layer_slots_ = n_sets * ways;
                        dec_cache_tags_n_      = tags_n;
                        dec_cache_rr_n_        = rr_n;
                        dec_cache_tags_        = cold_blk_map_;
                        dec_cache_rr_          = reinterpret_cast<uint32_t*>(cold_blk_map_ + tags_n);
                        dec_cache_miss_blk_    = cold_blk_map_ + tags_n + rr_n;
                        dec_cache_miss_slot_   = dec_cache_miss_blk_ + kMissCap;
                        dec_cold_cache_ready_  = true;
                        dec_cold_cache_needs_clear_ = true;
                        std::fprintf(stderr,
                                     "strata-poly: Shale v0.6 512K decode GPU cold-block cache ready "
                                     "(%s, %d layers x %d sets x %d ways = %d rows/layer, 0 B extra VRAM, STRATA_DEC_512K_V06=%d)\n",
                                     rk4 ? "rk4v4" : "q8_0", n_cache_layers, n_sets, ways,
                                     dec_cache_layer_slots_ * min_blk, q4_dec_512k_v06_mask());
                    }
                }
            }
        }
#endif
        {   // P3 QSA-PA scratch: ONE FP16 pool pair + identity page table + steps, reused by all QSA layers
            const char* v = std::getenv("STRATA_POLY_QSA_PA");
            const bool pa_on = v != nullptr && std::atoi(v) != 0;   // default 0: upstream a5063 native G=8; =1 opts into Commit6 tensor core
            if (pa_on) {
                qsa_pa_cells_ = ring;
                qsa_pa_k_ = (uint16_t*) dmalloc((size_t) ring * n_kv_ * head_dim_ * sizeof(uint16_t), "QSA-PA K fp16 pool");
                qsa_pa_v_ = (uint16_t*) dmalloc((size_t) ring * n_kv_ * head_dim_ * sizeof(uint16_t), "QSA-PA V fp16 pool");
                qsa_pa_page_ = (int32_t*) dmalloc((size_t) ring * sizeof(int32_t), "QSA-PA page table");
                std::vector<int32_t> idt((size_t) ring); for (int i = 0; i < ring; ++i) idt[(size_t) i] = i;
                ck(cudaMemcpy(qsa_pa_page_, idt.data(), (size_t) ring * sizeof(int32_t), cudaMemcpyHostToDevice), "QSA-PA page init");
                const int maxq = std::max(std::max(rows_, opt_.prompt_batch > 0 ? opt_.prompt_batch : 2048), 2048);
                qsa_pa_steps_ = (int32_t*) dmalloc((size_t) maxq * 4 * sizeof(int32_t), "QSA-PA steps");
            }
        }
        const size_t srows = (size_t) std::max(kv_stage_rows(), qsa_sel_cap_ + 64);
        q4_stage_srows_ = std::max((int) srows, opt_.prompt_batch > 0 ? opt_.prompt_batch : 2048);
        if (opt_.kv_format == KvFmt::kQ4_0) {
            q4_stage_k_ = (block_q4_0*) dmalloc((size_t) q4_stage_srows_ * q4_row, "KV Q4 write stage K");
            q4_stage_v_ = (block_q4_0*) dmalloc((size_t) q4_stage_srows_ * q4_row, "KV Q4 write stage V");
        }
        for (int b = 0; b < 2; ++b) {
            KvStage& S = kv_stage_[b];
            if (opt_.kv_format == KvFmt::kQ4_0) {
                S.k_q4 = (block_q4_0*) dmalloc(srows * q4_row, "KV ping-pong k_q4");
                S.v_q4 = (block_q4_0*) dmalloc(srows * q4_row, "KV ping-pong v_q4");
                S.k_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong k_codes");
                S.k_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong k_scales");
                S.v_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong v_codes");
                S.v_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong v_scales");
            } else if (opt_.kv_format == KvFmt::kQ8_0 || rk4) {
                S.k_codes  = (int8_t*)   dmalloc(srows * k_codes_row,  "KV ping-pong k_codes");
                S.k_scales = (uint16_t*) dmalloc(srows * k_scales_row, "KV ping-pong k_scales");
                S.v_codes  = (int8_t*)   dmalloc(srows * v_codes_row,  "KV ping-pong v_codes");
                S.v_scales = (uint16_t*) dmalloc(srows * v_scales_row, "KV ping-pong v_scales");
            } else {
                S.keys = (uint16_t*) dmalloc(srows * row, "KV ping-pong keys");
                S.vals = (uint16_t*) dmalloc(srows * row, "KV ping-pong vals");
            }
        }
        cudaStream_t kst = nullptr;
        ck(cudaStreamCreateWithFlags(&kst, cudaStreamNonBlocking), "kv_stream");
        kv_stream_ = kst;
        for (int b = 0; b < 2; ++b) {
            cudaEvent_t ev = nullptr, uev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "kv_ev");
            ck(cudaEventCreateWithFlags(&uev, cudaEventDisableTiming), "kv_use_ev");
            kv_ev_[b] = ev;
            kv_use_ev_[b] = uev;
        }
        cudaEvent_t sev = nullptr;
        ck(cudaEventCreateWithFlags(&sev, cudaEventDisableTiming), "kv_store_ev");
        kv_store_ev_ = sev;
        const int limit = draft_ ? n_layer_ + 1 : n_layer_;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            if (!runs(il)) continue;
            int next = -1;
            for (int j = il + 1; j < limit; ++j) {
                if (runs(j) && !blocks_[(size_t) j].gdn) {
                    next = j;
                    break;
                }
            }
            blocks_[(size_t) il].next_attn = next;
        }
        if (qsa_sel_cap_ > 0) {
            h_sel_ids_ = (int32_t*) hmalloc((size_t) rows_ * (size_t) qsa_sel_cap_ * sizeof(int32_t), "QSA host sel_ids");
            h_sel_count_ = (int32_t*) hmalloc((size_t) rows_ * sizeof(int32_t), "QSA host sel_count");
            if (opt_.kv_format == KvFmt::kQ4_0) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * q4_row, "QSA gather k_q4");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * q4_row, "QSA gather v_q4");
            } else if (opt_.kv_format == KvFmt::kQ8_0 || rk4) {
                h_qsa_k_  = hmalloc((size_t) qsa_sel_cap_ * k_codes_row,  "QSA gather k_codes");
                h_qsa_v_  = hmalloc((size_t) qsa_sel_cap_ * v_codes_row,  "QSA gather v_codes");
                h_qsa_ks_ = hmalloc((size_t) qsa_sel_cap_ * k_scales_row, "QSA gather k_scales");
                h_qsa_vs_ = hmalloc((size_t) qsa_sel_cap_ * v_scales_row, "QSA gather v_scales");
            } else {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * row, "QSA gather keys");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * row, "QSA gather vals");
            }
        }
    }

    axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's rotary positions");
    blk_axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's indexer block rotary positions");
    h_axes_.resize((size_t) rows_ * 3);
    h_blk_axes_.resize((size_t) rows_ * 3);
#if !defined(STRATA_GPU_METAL)
    const size_t cnt_bytes =
        (size_t) std::max({16, (hc_lr_ + 31) / 32, (n_embd_ + 31) / 32}) * sizeof(unsigned);
    gr_q8_cnt_ = (unsigned*) dmalloc(cnt_bytes, "GR Q8_1 counters");
    zero_vram(gr_q8_cnt_, cnt_bytes);
    if (hc_lr_ % 32 == 0)
        /* SHALE_Q38_WAVE4_TURBO: size GR lo Q8_1 scratch for W=1..16 */
        gr_lo_q8_ = dmalloc(16 * kernels::native_q8_1_bytes(hc_lr_), "GR lo Q8_1 scratch");

    if (gdn_pingpong_enabled()) {
        gdn_pp_active_ = true;
        gdn_active_bank_ = 0;
        gdn_pp_max_win_ = opt_.window;
        small_snap_ple_n_ = (has_ple_ && runs(ple_layer_)) ? ple_n : 0;
        small_snap_stride_ = small_snap_ple_n_ + (size_t) n_gdn_ * past_n;
        gdn_s_alt_ = (float*) dmalloc((size_t) n_gdn_ * s_n * sizeof(float), "GDN ping-pong alt state");
        /* SHALE_Q38_WAVE69C_TREE_VERIFY: allocate full gdn_pp_max_win_ slots so leaf_row == win-1 snapshots safely */
        gdn_small_snap_ = (float*) dmalloc((size_t) gdn_pp_max_win_ * small_snap_stride_ * sizeof(float),
                                           "GDN small conv snaps");
        gdn_qkv_log_ = (float*) dmalloc((size_t) n_gdn_ * (size_t) gdn_pp_max_win_ * (size_t) conv_dim_ * sizeof(float),
                                        "GDN replay qkv log");
        gdn_alpha_log_ = (float*) dmalloc((size_t) n_gdn_ * (size_t) gdn_pp_max_win_ * (size_t) v_heads_ * sizeof(float),
                                          "GDN replay alpha log");
        gdn_beta_log_ = (float*) dmalloc((size_t) n_gdn_ * (size_t) gdn_pp_max_win_ * (size_t) v_heads_ * sizeof(float),
                                         "GDN replay beta log");
        std::vector<float*> h_s0((size_t) n_gdn_, nullptr);
        std::vector<float*> h_s1((size_t) n_gdn_, nullptr);
        std::vector<float*> h_small((size_t) (1 + n_gdn_), nullptr);
        if (small_snap_ple_n_ > 0) h_small[0] = blocks_[(size_t) ple_layer_].ple_hist;
        int g = 0;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            Block& B = blocks_[(size_t) il];
            if (!runs(il) || !B.gdn) continue;
            B.gdn_idx = g;
            B.s_alt = gdn_s_alt_ + (size_t) g * s_n;
            h_s0[(size_t) g] = B.s;
            h_s1[(size_t) g] = B.s_alt;
            h_small[(size_t) (1 + g)] = B.past;
            ++g;
        }
        d_gdn_s_ptrs_[0] = (float**) dmalloc((size_t) n_gdn_ * sizeof(float*), "GDN bank0 ptrs");
        d_gdn_s_ptrs_[1] = (float**) dmalloc((size_t) n_gdn_ * sizeof(float*), "GDN bank1 ptrs");
        d_small_dst_ptrs_ = (float**) dmalloc((size_t) (1 + n_gdn_) * sizeof(float*), "GDN small dst ptrs");
        d_gdn_bank_ = (int*) dmalloc(sizeof(int), "GDN active bank flag");
        zero_vram(d_gdn_bank_, sizeof(int));
        h_gdn_bank_ = (int*) hmalloc(sizeof(int), "GDN active bank host");
        *h_gdn_bank_ = 0;
        gdn_bank_pending_ = false;
        ck(cudaMemcpy(d_gdn_s_ptrs_[0], h_s0.data(), (size_t) n_gdn_ * sizeof(float*), cudaMemcpyHostToDevice), "gdn s0 ptrs");
        ck(cudaMemcpy(d_gdn_s_ptrs_[1], h_s1.data(), (size_t) n_gdn_ * sizeof(float*), cudaMemcpyHostToDevice), "gdn s1 ptrs");
        ck(cudaMemcpy(d_small_dst_ptrs_, h_small.data(), (size_t) (1 + n_gdn_) * sizeof(float*), cudaMemcpyHostToDevice), "gdn small ptrs");
        const double pp_mib = (double) ((size_t) n_gdn_ * s_n + (size_t) (gdn_pp_max_win_ - 1) * small_snap_stride_ +
                                        (size_t) n_gdn_ * (size_t) gdn_pp_max_win_ * (size_t) (conv_dim_ + 2 * v_heads_)) *
                              sizeof(float) / 1048576.0;
        std::fprintf(stderr,
                     "strata-poly: Shale v0.5 D3 GDN zero-snapshot ping-pong enabled (%d layers, win<=%d, %.1f MiB vs 252.4 MiB snaps)\n",
                     n_gdn_, gdn_pp_max_win_, pp_mib);
    }
#endif
    /* SHALE_Q38_WAVE22_GRAPH_REVIVAL: unlock all 12 uva_qsa_direct QSA layers for Per-Layer CUDA Graphs (skip PLE blk.1 for safety) */
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (!runs(il)) continue;
        const Block& B = blocks_[(size_t) il];
        if (B.has_ple) {
            layers_[(size_t) il].fixed = false;
        } else if (!B.gdn && uva_qsa_direct(B)) {
            layers_[(size_t) il].fixed = true;
        }
    }
    all_moe_ids_supported_ = true;
    for (const Layer& L : layers_) {
        if (!L.moe) continue;
        if (!kernels::native_mmvq_ids_supported((int) L.gu_type) ||
            !kernels::native_mmvq_ids_supported((int) L.u_type) ||
            !kernels::native_mmvq_ids_supported((int) L.d_type)) {
            all_moe_ids_supported_ = false;
            break;
        }
    }
}

void Qwen4::assign_scratch() {
    const size_t n = (size_t) buf_rows_;
    const size_t heads = n * (size_t) n_head_ * (size_t) head_dim_;
    const size_t kv = n * (size_t) n_kv_ * (size_t) head_dim_;

    // GR buffers (kept outside recurrent/attention union; gr_xn_ >= 2*hc_dim_ for MTP eh_concat even at buf_rows_==1)
    gr_xn_ = fbuf(std::max<size_t>(n, 2) * (size_t) hc_dim_);
    gr_gate_ = fbuf(n * (size_t) hc_dim_);
    gr_lo_inj_ = fbuf(n * (size_t) (hc_lr_ + hc_));
    gr_lo_ = fbuf(n * (size_t) hc_lr_);
    gr_inj_attn_ = fbuf(n * (size_t) hc_);
    gr_inj_ffn_ = fbuf(n * (size_t) hc_);

    /* SHALE_Q38_WAVE69C_TREE_VERIFY: allocate ~72 KiB leaf KV+idx backup buffer for 12 QSA layers */
    tree_qsa_idx_.assign(blocks_.size(), -1);
    tree_qsa_count_ = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (runs(il) && !blocks_[(size_t) il].gdn) tree_qsa_idx_[(size_t) il] = tree_qsa_count_++;
    }
    if (tree_qsa_count_ > 0 && kv_ring() > 0 && opt_.kv_format == KvFmt::kQ8_0 && !is_rk4v4()) {
        const size_t kc_b = (size_t) n_kv_ * (size_t) head_dim_;
        const size_t ks_b = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
        const size_t ir_b = (size_t) idx_dim_ * sizeof(float);
        const size_t ip_b = (size_t) idx_dim_ * sizeof(float) + sizeof(uint16_t);
        tree_kv_slot_bytes_ = ((2u * kc_b + 2u * ks_b + ir_b + ip_b + 255u) / 256u) * 256u;
        tree_kv_buf_ = (uint8_t*) dmalloc((size_t) tree_qsa_count_ * (size_t) kTreeMaxLeaves * tree_kv_slot_bytes_,
                                          "Wave 69C tree leaf KV backup");
    }

    // PLE prefetched embeddings stay live from begin_step() through blk.1
    if (has_ple_ && runs(ple_layer_)) {
        ple_emb_ = fbuf(n * (size_t) ple_dim_);
    }

    // SHALE_V07_GSQ_TURBO_WAVE2: initialize gdn_mma_ first so prompt-batch scratch can safely reclaim dead proj_/z_/awork_/q8w_/part_out_
    if (gdn_mma_.initialize([&] {
#ifdef STRATA_POLY_GDN_MMA
            return gdn_mma_available(s_dim_, v_heads_, k_heads_);
#else
            return false;
#endif
        })) {
        std::fprintf(stderr, "strata-poly: Qwen4 STRATA_GDN_MMA: %s\n",
                     gdn_mma_.enabled() ? "prefill through chunked GDN MMA (sigmoid gate)"
                                        : "unchanged (unsupported shape, architecture or shared memory)");
    }

    bool all_merged_qkv_gate = !blocks_.empty();
    bool need_stream_part = basinkv_on();
    for (const Block& B : blocks_) {
        if (B.gdn) {
            if (!B.wqkv_gate.p) all_merged_qkv_gate = false;
        } else if (kv_ring() > 0 && !uva_qsa_direct(B) && !mtp_ring_window_active(B)) {
            need_stream_part = true;
        }
    }
#ifdef STRATA_POLY_GDN_MMA
    const bool slim_gdn_split = (buf_rows_ >= kStageRows) && all_merged_qkv_gate && opt_.batch == 0 && !opt_.dump &&
                                gdn_mma_.enabled() && (qwen4_pf_m5_opt_mask() & 4);
#else
    const bool slim_gdn_split = false;
#endif
    const size_t split_n = slim_gdn_split ? std::min<size_t>(n, 64u) : n;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    /* SHALE_Q38_W3_FATTN_GQA12: guard dense_q8_fattn with exact supported GQA ratio so unsupported shapes allocate q8w_/awork_ */
    const int gqa_ratio = (n_kv_ > 0 && (n_head_ % n_kv_) == 0) ? (n_head_ / n_kv_) : 0;
    const bool gqa_fattn_ok = (gqa_ratio == 1 || gqa_ratio == 2 || (gqa_ratio >= 4 && (gqa_ratio % 4) == 0));
    const bool dense_q8_fattn = (opt_.kv_format == KvFmt::kQ8_0 || is_rk4v4()) && fattn_q8_sm75_available() &&
                                (head_dim_ == 64 || head_dim_ == 128 || head_dim_ == 256) && gqa_fattn_ok && !need_stream_part;
#else
    const bool dense_q8_fattn = false;
#endif
    const bool need_awork = (buf_rows_ >= kStageRows) && !dense_q8_fattn;

    // Disjoint phases: GDN vs Attention+QSA vs PLE temporaries
    const std::array<size_t, 8> recurrent = {
        n * (size_t) (conv_dim_ + d_inner_),       // qkv_gate_
        split_n * (size_t) conv_dim_,              // proj_ (nosplit_qkv_gate aliases qkv_gate_ for n>=64)
        n * (size_t) conv_dim_,                    // qkv_
        split_n * (size_t) d_inner_,               // z_ (nosplit_qkv_gate aliases qkv_gate_+conv_dim_ for n>=64)
        n * (size_t) (2 * v_heads_),               // beta_alpha_
        n * (size_t) v_heads_,                     // alpha_
        n * (size_t) v_heads_,                     // beta_
        n * (size_t) d_inner_                      // gated_
    };
    const size_t idx_q_sz = (idx_dim_ > 0 && !basinkv_on()) ? n * (size_t) idx_heads_ * (size_t) idx_dim_ : 0;
    const size_t idx_k_sz = (idx_dim_ > 0 && !basinkv_on()) ? n * (size_t) idx_dim_ : 0;
    const size_t sel_sz = (qsa_sel_cap_ > 0 && !basinkv_on()) ? n * (size_t) qsa_sel_cap_ : 0;
    const std::array<size_t, 12> attention = {
        2 * heads,                                                                  // qg_
        heads,                                                                      // q_
        kv,                                                                         // kraw_
        kv,                                                                         // k_
        kv,                                                                         // v_
        heads,                                                                      // att_
        need_awork ? (heads + heads / 2 + 1 + 3 * n * n_head_) : 0,                 // awork_
        idx_q_sz,                                                                   // idx_qraw_
        idx_q_sz,                                                                   // idx_q_
        idx_k_sz,                                                                   // idx_kraw_
        sel_sz,                                                                     // qsa_sel_ids_
        (qsa_sel_cap_ > 0 && !basinkv_on()) ? n : 0                                 // qsa_sel_count_
    };
    const auto layout = poly_scratch::plan(recurrent, attention);
    const size_t ple_tmp_need = (has_ple_ && runs(ple_layer_))
                                    ? (n * (size_t) hc_dim_ + n * (size_t) n_embd_ + 2 * n * (size_t) hc_dim_)
                                    : 0;
    float* arena = fbuf(std::max(layout.total, ple_tmp_need));
    auto at = [&](size_t off) { return arena != nullptr ? arena + off : nullptr; };

    qkv_gate_ = at(layout.a[0]);
    proj_ = at(layout.a[1]);
    qkv_ = at(layout.a[2]);
    z_ = at(layout.a[3]);
    beta_alpha_ = at(layout.a[4]);
    alpha_ = at(layout.a[5]);
    beta_ = at(layout.a[6]);
    gated_ = at(layout.a[7]);

    qg_ = at(layout.b[0]);
    q_ = at(layout.b[1]);
    kraw_ = at(layout.b[2]);
    k_ = at(layout.b[3]);
    v_ = at(layout.b[4]);
    att_ = at(layout.b[5]);
    awork_ = need_awork ? at(layout.b[6]) : nullptr;
    idx_qraw_ = at(layout.b[7]);
    idx_q_ = at(layout.b[8]);
    idx_kraw_ = at(layout.b[9]);
    qsa_sel_ids_ = (int32_t*) at(layout.b[10]);
    qsa_sel_count_ = (int32_t*) at(layout.b[11]);

    if (has_ple_ && runs(ple_layer_)) {
        ple_k_ = at(0);
        ple_v_ = at(n * (size_t) hc_dim_);
        ple_gated_ = at(n * (size_t) hc_dim_ + n * (size_t) n_embd_);
        ple_conv_in_ = at(2 * n * (size_t) hc_dim_ + n * (size_t) n_embd_);
    }

#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    score_ = fbuf(score_floats_);
#endif
    if (buf_rows_ >= kStageRows && codes_read() && !dense_q8_fattn) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * (size_t) head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    } else {
        work_halves_ = 0;
        q8w_ = nullptr;
    }
    if (need_stream_part) {
        part_out_ = fbuf(heads);
        part_ml_ = fbuf(4 * n * (size_t) n_head_);
    } else {
        part_out_ = nullptr;
        part_ml_ = nullptr;
    }

    const char* fa = std::getenv("STRATA_FATTN");
    if (buf_rows_ >= kStageRows && !(fa && std::atoi(fa) == 0) && !fattn_) {
        fattn_ = fattn_fits(head_dim_, n_head_, n_kv_, buf_rows_, score_floats_);
    }
    const char* fd = std::getenv("STRATA_FDEC");
    if (!(fd && std::atoi(fd) == 0) && !fdec_) {
        fdec_ = fdec_fits(head_dim_, n_head_, n_kv_, (int) opt_.max_context, score_floats_);
        fdec_from_ = fd && std::atoi(fd) == 1 ? 0 : 4096;
    }
    sg_ = fbuf(n);
}

void Qwen4::reset_call() {
    ple_prepared_rows_ = 0;
    ple_wait_needed_ = false;
    gr_deferred_write_ = false;
    gr_deferred_moe_persistent_ = false;
    df2_row_off_ = 0;
}

void Qwen4::on_copy_seq(int from, int to) {
    if (has_ple_ && runs(ple_layer_) && (size_t) from < ple_ring_.size() && (size_t) to < ple_ring_.size()) {
        ple_ring_[(size_t) to] = ple_ring_[(size_t) from];
    }
}

void Qwen4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    if (gr_inj_ffn_) gr_inj_ffn_ += by * (ptrdiff_t) hc_;
    if (ple_emb_) ple_emb_ += by * (ptrdiff_t) ple_dim_;
    if (sg_) sg_ += by;
    df2_row_off_ += (int) by;
}

void Qwen4::begin_step(const int32_t* tokens, int n) {
    flush_pending_gdn_replay();
    if (df2_ && df2_active_ && df2_pending_n_ > 0 && !df2_in_replay_) flush_df2_pending();
    if (!has_ple_ || !runs(ple_layer_)) return;
    prepare_ple(tokens, n, n >= kStageRows, n < kStageRows);
    ple_prepared_rows_ = n;
}

bool Qwen4::defer_begin_step_after_first(int n) const {
#if defined(STRATA_GPU_METAL)
    (void) n;
    return false;
#else
    /* SHALE_Q38_WAVE53C_3TIER_V3: never defer begin_step across Layer 0 when a GDN replay is still pending */
    if (gdn_pending_replay_n_ > 0) return false;
    return (q4_d4_v05_mask() & 4) && has_ple_ && runs(ple_layer_) && ple_layer_ == 1 &&
           lo_ == 0 && n < kStageRows && !rows_of_ && !opt_.dump && (windowed_ || eval_wants_logits_);
#endif
}

void Qwen4::on_after_first_part(const int32_t* tokens, int n) {
    flush_pending_gdn_replay();
    if (df2_ && df2_active_ && df2_pending_n_ > 0 && !df2_in_replay_) flush_df2_pending();
    if (!has_ple_ || !runs(ple_layer_)) return;
    prepare_ple(tokens, n, /*async_stream=*/true, /*direct_metal=*/false);
    if (ple_wait_needed_) {
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ple_, 0), "wait ple");
        ple_wait_needed_ = false;
    }
    ple_prepared_rows_ = n;
}

void Qwen4::on_after_whole_pass() {
#if !defined(STRATA_GPU_METAL)
    if (has_ple_ && runs(ple_layer_) && ev_ple_used_) {
        ck(cudaEventRecord((cudaEvent_t) ev_ple_used_, cs(st_)), "ev_ple_used");
        ple_used_pending_ = true;
    }
#endif
}

// ---- Fused Gated Residual ----

// SHALE_V07_PREFILL_TURBO_F16ACC: match optional disjoint y_tmp_f16 signature in kernels.cu
bool gemm_bf16_f16tc_sm75(void* blas, const uint16_t* w_bf16, const float* x_f32, float* y_f32,
                          void* w_f16_buf, void* x_f16_buf, bool x_cached, int n_in, int n_out, int rows,
                          bool y_is_f16 = false, void* y_tmp_f16 = nullptr);
bool gemm_f16w_f16tc_sm75(void* blas, const void* w_f16_buf, const float* x_f32, float* y_f32,
                          void* x_f16_buf, bool x_cached, int n_in, int n_out, int rows,
                          bool y_is_f16 = false, void* y_tmp_f16 = nullptr);

void Qwen4::gr_finish(const GrWeights& w, bool q_first, float* out_mixed, void* out_xq, float* out_inj, int n,
                      const void* first_i8m, bool xn_is_f16, bool need_mixed_i8m, bool skip_mixed_f32) {
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const bool q_up = needs_q8(w.up) && (hc_lr_ % 32 == 0);
    void* lo_xq_buf = q_up ? q8_ : nullptr;

#if !defined(STRATA_GPU_METAL)
    bool down_done = false;
    if (n >= 1 && n <= 8 && gr_q8_cnt_) {
        void* const dst_lo_q8 = q_up ? gr_lo_q8_ : nullptr;
        if (w.down_inject.p && (w.down_inject.soa == 0 || w.down_inject.soa == 2) && w.down_inject.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down_inject.type, w.down_inject.p,
                                              q_first ? q8_ : nullptr, gr_xn_,
                                              gr_lo_, dst_lo_q8, out_inj, gr_q8_cnt_,
                                              hc_dim_, hc_lr_, hc_, true, n, st_, gr_gate_,
                                              w.down_inject.soa == 2);
            if (down_done) lo_xq_buf = dst_lo_q8;
        } else if (!w.down_inject.p && w.down.p && (w.down.soa == 0 || w.down.soa == 2 || w.down.soa == 3) && !w.inject.p && w.down.scale == 1.0f && (!q_up || dst_lo_q8)) { /* SHALE_Q38_WAVE27_Q5SOA_HEADQ4 */
            down_done = q4_gr_down_silu_quant((int) w.down.type, w.down.p,
                                              q_first ? q8_ : nullptr, gr_xn_,
                                              gr_lo_, dst_lo_q8, nullptr, gr_q8_cnt_,
                                              hc_dim_, hc_lr_, hc_, false, n, st_, gr_gate_,
                                              w.down.soa);
            if (down_done) lo_xq_buf = dst_lo_q8;
        } else if (!w.down_inject.p && w.down.p && w.down.type == 8u && w.down.soa == 2 && w.down.scale == 1.0f &&
                   w.inject.p && w.inject.type == kTypeF32 && w.inject.scale == 1.0f && (!q_up || dst_lo_q8)) { /* Wave 70D: UD-Q4_K_XL INT8 TC GR-Down + F32 inject */
            down_done = q4_gr_down_silu_quant(8, w.down.p,
                                              q_first ? q8_ : nullptr, gr_xn_,
                                              gr_lo_, dst_lo_q8, nullptr, gr_q8_cnt_,
                                              hc_dim_, hc_lr_, hc_, false, n, st_, gr_gate_, 2);
            if (down_done) {
                lo_xq_buf = dst_lo_q8;
                if (out_inj) {
                    if (!q4_gr_inject_f32_splitk((const float*) w.inject.p, gr_xn_, out_inj,
                                                 gr_gate_, gr_q8_cnt_, hc_dim_, hc_, n, st_)) {
                        lin(w.inject, gr_xn_, out_inj, n, nullptr);
                    }
                }
            }
        } else if (!w.down_inject.p && w.down.p && (w.down.soa == 0 || w.down.soa == 3) && w.down.scale == 1.0f && /* SHALE_Q38_WAVE27_Q5SOA_HEADQ4: Q5 AoS or SoA3 down + AoS inject */
                   w.inject.p && w.inject.soa == 0 && w.inject.scale == 1.0f &&
                   (w.down.type == 6u || w.down.type == 7u) && (w.inject.type == 6u || w.inject.type == 7u) &&
                   (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_q5_sep_silu_quant((int) w.down.type, w.down.p,
                                                     (int) w.inject.type, w.inject.p,
                                                     q_first ? q8_ : nullptr,
                                                     gr_lo_, dst_lo_q8, out_inj, gr_q8_cnt_,
                                                     hc_dim_, hc_lr_, hc_, n, st_, w.down.soa,
                                                     gr_gate_); /* SHALE_Q38_WAVE34_IMMA_Q5_Q6_ROUTE */
            if (down_done) lo_xq_buf = dst_lo_q8;
        }
    }
#if !defined(STRATA_GPU_METAL)
    const int m6_mask = pf_m6_opt_mask();
    const bool can_lo_i8m = !q_up && !down_done && n >= kStageRows && (hc_lr_ % 32 == 0) &&
                            can_i8m_prompt(w.up, n) && w.up.n_in == hc_lr_ &&
                            mqx_ && Mmq::q8_bytes(n, hc_lr_) <= mqx_bytes_;
    const bool want_fused_up = (m6_mask & 1) && !out_xq && !q_up && n >= kStageRows &&
                               w.up.p && (int) w.up.type == 8 && w.up.soa == 2 && w.up.scale == 1.0f &&
                               hc_ == 4 && hc_lr_ == 256 && (n_embd_ % 32 == 0) &&
                               w.up.n_in == hc_lr_ && w.up.n_out == hc_dim_ &&
                               can_i8m_prompt(w.up, n) && mqx_ && Mmq::q8_bytes(n, hc_lr_) <= mqx_bytes_ &&
                               q4_gr_up_gate_mean_i8m_sm75_supported();
    /* SHALE_Q38_WAVE11A_PINGPONG_Q5TC: skip redundant mqx_ quantize when w.up runs through 128T FP16TC */
    const bool up_fp16tc = !q_up && !want_fused_up && can_fp16tc_prompt(w.up, n);
    const bool fuse_silu_i8m = (m6_mask & 2) && can_lo_i8m && !up_fp16tc;
#else
    const bool want_fused_up = false;
    const bool fuse_silu_i8m = false;
#endif
    if (xn_is_f16) {
        clear_xh_f16();
        // SHALE_V07_PREFILL_TURBO_F16ACC: compute disjoint y_tmp_f16 after w_f16 inside tc_base for GR down_inject
        size_t tc_bytes = 0;
        void* const tc_base = fp16tc_base(&tc_bytes);
        const size_t gr_w_al = ((size_t) hc_dim_ * (size_t) hc_lr_ * 2u + 255u) & ~size_t(255u);
        const size_t gr_y_bytes = (size_t) n * (size_t) hc_lr_ * 2u;
        void* const gr_y_tmp = (tc_base && gr_w_al + gr_y_bytes <= tc_bytes)
                                   ? (static_cast<uint8_t*>(tc_base) + gr_w_al)
                                   : nullptr;
        if (w.down_inject.type == kTypeBF16) {
            gemm_bf16_f16tc_sm75(blas_, reinterpret_cast<const uint16_t*>(w.down_inject.p), gr_xn_, gr_lo_,
                                 tc_base, gr_xn_, true, hc_dim_, hc_lr_, n, false, gr_y_tmp);
            void* const lo_f16 = xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u,
                                            (size_t) hc_dim_ * (size_t) hc_lr_ * 2u);
            q4_gr_silu_f16_inj4(gr_lo_, gr_lo_inj_, lo_f16, out_inj, hc_lr_, hc_, n, st_);
            gemm_bf16_f16tc_sm75(blas_, reinterpret_cast<const uint16_t*>(w.up.p), gr_lo_, gr_gate_,
                                 tc_base, lo_f16, true, hc_lr_, hc_dim_, n, /*y_is_f16=*/true);
            if (out_mixed == xn_) clear_mq_i8m();
            const int m4_mask = pf_m4_fuse_mask();
            const int m7_mask = pf_m7_opt_mask();
            const bool skip_mq = !need_mixed_i8m && (pf_m11_opt_mask() & 4) && (pf_m10_fp16tc_mask() & 3);
            const bool fuse_gm_i8m = !skip_mq && (m4_mask & 2) && (m4_mask & 4) && out_mixed == xn_ &&
                                     mmq_ && !prompt_lent_ && !work_lent_ && mq_ &&
                                     Mmq::q8_bytes(n, n_embd_) <= mq_bytes_;
            size_t mf16_off = 0;
            void* const mixed_f16 = (((m7_mask & 1) && (m7_mask & 2)) || (pf_m10_fp16tc_mask() & 3)) && out_mixed == xn_
                                        ? xh_f16_buf((size_t) n * (size_t) n_embd_ * 2u, 0, &mf16_off)
                                        : nullptr;
            const bool write_f32 = !(skip_mixed_f32 && !fuse_gm_i8m && mixed_f16 != nullptr && !opt_.dump);
            q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, nullptr, n_embd_, hc_, n, st_,
                                  fuse_gm_i8m ? mq_ : nullptr, true, true, mixed_f16, write_f32, /*gate_is_f16=*/true);
            if (fuse_gm_i8m) {
                mq_i8m_x_ = xn_;
                mq_i8m_n_ = n;
                mq_i8m_k_ = n_embd_;
            }
            if (mixed_f16) {
                xh_f16_x_ = xn_;
                xh_f16_n_ = n;
                xh_f16_k_ = n_embd_;
                xh_f16_off_ = mf16_off;
            }
            return;
        }
        if (!w.down_inject.p && w.down.p && w.up.p) { /* SHALE_Q38_WAVE11B_ROCKET + Wave 70C: 2560-dim Q5/Q8 native FP16 GR pipeline! */
            uint16_t* const w_f16 = reinterpret_cast<uint16_t*>(tc_base);
            if (w.down.type == 8u && w.down.soa == 2)
                kernels::dense_q8_soa_dequant_f16(w.down.p, hc_dim_, hc_lr_, w_f16, st_);
            else if (w.down.type == 8u && w.down.soa == 0)
                kernels::dense_q8_aos_dequant_f16(w.down.p, hc_dim_, hc_lr_, w_f16, st_);
            else
                kernels::dense_q5_dequant_f16((int) w.down.type, w.down.p, hc_dim_, hc_lr_, w_f16, st_, w.down.soa);
            gemm_f16w_f16tc_sm75(blas_, w_f16, gr_xn_, gr_lo_, gr_xn_, true, hc_dim_, hc_lr_, n, false, gr_y_tmp);
            void* const lo_f16 = xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u,
                                            (size_t) hc_dim_ * (size_t) hc_lr_ * 2u);
            q4_gr_silu_f16_inj4(gr_lo_, gr_lo_inj_, lo_f16, out_inj, hc_lr_, hc_, n, st_);
            if (w.up.type == 8u && w.up.soa == 0)
                kernels::dense_q8_aos_dequant_f16(w.up.p, hc_lr_, hc_dim_, w_f16, st_);
            else if (w.up.type == 8u && w.up.soa == 2)
                kernels::dense_q8_soa_dequant_f16(w.up.p, hc_lr_, hc_dim_, w_f16, st_);
            else if (w.up.type == 20u && w.up.soa == 0)
                kernels::dense_iq4nl_aos_dequant_f16(w.up.p, hc_lr_, hc_dim_, w_f16, st_);
            else
                kernels::dense_q5_dequant_f16((int) w.up.type, w.up.p, hc_lr_, hc_dim_, w_f16, st_, w.up.soa);
            gemm_f16w_f16tc_sm75(blas_, w_f16, gr_lo_, gr_gate_, lo_f16, true, hc_lr_, hc_dim_, n, /*y_is_f16=*/true);
            if (out_mixed == xn_) clear_mq_i8m();
            const int m4_mask = pf_m4_fuse_mask();
            const bool skip_mq = !need_mixed_i8m && (pf_m11_opt_mask() & 4) && (pf_m10_fp16tc_mask() & 3);
            const bool fuse_gm_i8m = !skip_mq && (m4_mask & 2) && (m4_mask & 4) && out_mixed == xn_ &&
                                     mmq_ && !prompt_lent_ && !work_lent_ && mq_ &&
                                     Mmq::q8_bytes(n, n_embd_) <= mq_bytes_;
            size_t mf16_off = 0;
            void* const mixed_f16 = (pf_m10_fp16tc_mask() & 3) && out_mixed == xn_
                                        ? xh_f16_buf((size_t) n * (size_t) n_embd_ * 2u, 0, &mf16_off)
                                        : nullptr;
            /* SHALE_Q38_WAVE13_Q2SOA_3K: honor skip_mixed_f32 when all downstream attention/GDN ops consume mixed_f16 via FP16TC */
            const bool write_f32 = !(skip_mixed_f32 && !fuse_gm_i8m && mixed_f16 != nullptr && !opt_.dump);
            q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, nullptr, n_embd_, hc_, n, st_,
                                  fuse_gm_i8m ? mq_ : nullptr, true, true, mixed_f16, write_f32, /*gate_is_f16=*/true);
            if (fuse_gm_i8m) {
                mq_i8m_x_ = xn_;
                mq_i8m_n_ = n;
                mq_i8m_k_ = n_embd_;
            }
            if (mixed_f16) {
                xh_f16_x_ = xn_;
                xh_f16_n_ = n;
                xh_f16_k_ = n_embd_;
                xh_f16_off_ = mf16_off;
            }
            return;
        }
        uint16_t* const w_f16 = reinterpret_cast<uint16_t*>(tc_base);
        q4_q8_soa_dequant_rows_f16(w.down_inject.p, w.down_inject.n_in, w.down_inject.n_out,
                                   0, hc_lr_, w_f16, st_);
        gemm_f16w_f16tc_sm75(blas_, w_f16, gr_xn_, gr_lo_, gr_xn_, true, hc_dim_, hc_lr_, n, false, gr_y_tmp);
        q4_gr_silu_i8m_inj4(gr_lo_, gr_lo_inj_, mqx_, out_inj, hc_lr_, hc_, n, st_);
        down_done = true;
    }
    if (!down_done)
#endif
    {
        if (w.down_inject.p) {
            if (first_i8m && !q_first && !can_fp16tc_prompt(w.down_inject, n)) lin_i8m(w.down_inject, gr_xn_, gr_lo_inj_, n, first_i8m);
            else lin(w.down_inject, gr_xn_, gr_lo_inj_, n, q_first ? q8_ : nullptr);
            q4_gr_split_silu_quant(gr_lo_inj_, (fuse_silu_i8m && want_fused_up) ? nullptr : gr_lo_, lo_xq_buf, out_inj,
                                   hc_lr_, hc_, n, st_, fuse_silu_i8m ? mqx_ : nullptr);
            clear_xh_f16();
        } else {
            if (first_i8m && !q_first && !can_fp16tc_prompt(w.down, n)) lin_i8m(w.down, gr_xn_, gr_lo_, n, first_i8m);
            else lin(w.down, gr_xn_, gr_lo_, n, q_first ? q8_ : nullptr);
            if (w.inject.p && out_inj) {
                if (first_i8m && !q_first && can_i8m_prompt(w.inject, n))
                    lin_i8m(w.inject, gr_xn_, out_inj, n, first_i8m);
                else
                    lin(w.inject, gr_xn_, out_inj, n, (q_first && needs_q8(w.inject)) ? q8_ : nullptr);
            }
            q4_gr_silu_quant(gr_lo_, lo_xq_buf, hc_lr_, hc_, n, st_, fuse_silu_i8m ? mqx_ : nullptr);
            clear_xh_f16();
        }
    }

#if !defined(STRATA_GPU_METAL)
    if (n >= 1 && n <= 8 && w.up.p && (w.up.soa == 0 || w.up.soa == 2 || w.up.soa == 4) && w.up.scale == 1.0f && /* SHALE_Q38_WAVE27_Q5SOA_HEADQ4 */
        q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, lo_xq_buf, gr_lo_, gr_xn_, out_mixed, out_xq, gr_q8_cnt_,
                                 n_embd_, hc_, hc_lr_, n, st_, w.up.soa)) {
        return;
    }
    if (n > 8 && !can_fp16tc_prompt(w.up, n) && w.up.p && w.up.type == 8u && w.up.soa == 2 && w.up.scale == 1.0f &&
        (hc_lr_ & 255) != 0 && (hc_lr_ & 31) == 0 && (n_embd_ & 31) == 0) {
        if (!lo_xq_buf) {
            kernels::native_quantize_q8_1(gr_lo_, q8_, hc_lr_ * n, 1, st_);
            lo_xq_buf = q8_;
        }
        const size_t lo_q8_row = kernels::native_q8_1_bytes(hc_lr_);
        const size_t mix_q8_row = kernels::native_q8_1_bytes(n_embd_);
        for (int r0 = 0; r0 < n; r0 += 8) {
            const int ch = std::min(8, n - r0);
            const void* lo_xq_c = static_cast<const uint8_t*>(lo_xq_buf) + (size_t) r0 * lo_q8_row;
            void* out_xq_c = out_xq ? (static_cast<uint8_t*>(out_xq) + (size_t) r0 * mix_q8_row) : nullptr;
            q4_gr_up_gate_mean_quant(8, w.up.p, lo_xq_c, gr_lo_ + (size_t) r0 * hc_lr_,
                                     gr_xn_ + (size_t) r0 * hc_dim_, out_mixed + (size_t) r0 * n_embd_,
                                     out_xq_c, gr_q8_cnt_, n_embd_, hc_, hc_lr_, ch, st_, 2);
        }
        if (out_mixed == xn_) clear_mq_i8m();
        return;
    }
    if (want_fused_up) {
        void* const lo_i8m = mqx_;
        if (!fuse_silu_i8m && !xn_is_f16) {
            Mmq::quantize(gr_lo_, nullptr, lo_i8m, (int) w.up.type, hc_lr_, hc_lr_, n, st_);
        }
        if (out_mixed == xn_) clear_mq_i8m();
        const int m4_mask = pf_m4_fuse_mask();
        const int m7_mask = pf_m7_opt_mask();
        const bool skip_mq = !need_mixed_i8m && (pf_m11_opt_mask() & 4) && (pf_m10_fp16tc_mask() & 3);
        const bool fuse_gm_i8m = !skip_mq && (m4_mask & 2) && (m4_mask & 4) && out_mixed == xn_ &&
                                 mmq_ && !prompt_lent_ && !work_lent_ && mq_ &&
                                 Mmq::q8_bytes(n, n_embd_) <= mq_bytes_;
        size_t mf16_off = 0;
        void* const mixed_f16 = (((m7_mask & 1) && (m7_mask & 2)) || (pf_m10_fp16tc_mask() & 3)) && out_mixed == xn_
                                    ? xh_f16_buf((size_t) n * (size_t) n_embd_ * 2u, 0, &mf16_off)
                                    : nullptr;
        const bool write_f32 = !(skip_mixed_f32 && !fuse_gm_i8m && mixed_f16 != nullptr && !opt_.dump);
        if (q4_gr_up_gate_mean_i8m_sm75(w.up.p, lo_i8m, gr_xn_, out_mixed, fuse_gm_i8m ? mq_ : nullptr,
                                        n_embd_, hc_, hc_lr_, n, st_, mixed_f16, xn_is_f16, write_f32)) {
            if (fuse_gm_i8m) {
                mq_i8m_x_ = xn_;
                mq_i8m_n_ = n;
                mq_i8m_k_ = n_embd_;
            }
            if (mixed_f16) {
                xh_f16_x_ = xn_;
                xh_f16_n_ = n;
                xh_f16_k_ = n_embd_;
                xh_f16_off_ = mf16_off;
            }
            return;
        }
    }
#else
    (void) xn_is_f16;
    (void) need_mixed_i8m;
    (void) skip_mixed_f32;
    if (q_up && w.up.scale == 1.0f && opt_.metal_optimize &&
        q4_gr_up_gate_mean_quant(w.up.p, (int) w.up.type, lo_xq_buf, gr_xn_, out_mixed, out_xq, n_embd_, hc_, hc_lr_, n, st_)) {
        return;
    }
#endif
    if (fuse_silu_i8m && !up_fp16tc) lin_i8m(w.up, gr_lo_, gr_gate_, n, mqx_);
    else lin(w.up, gr_lo_, gr_gate_, n, lo_xq_buf);
    if (out_mixed == xn_) clear_mq_i8m();
    const int m4_mask = pf_m4_fuse_mask();
    /* SHALE_Q38_WAVE1_GR2560 */
    const bool use_vec4_gm = (m4_mask & 2) && !out_xq && n >= kStageRows && (n_embd_ == 2048 || n_embd_ == 2560) && hc_ == 4;
    const bool fuse_gm_i8m = use_vec4_gm && (m4_mask & 4) && out_mixed == xn_ &&
                             mmq_ && !prompt_lent_ && !work_lent_ && mq_ &&
                             Mmq::q8_bytes(n, n_embd_) <= mq_bytes_;
    q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_,
                          fuse_gm_i8m ? mq_ : nullptr, use_vec4_gm);
    if (fuse_gm_i8m) {
        mq_i8m_x_ = xn_;
        mq_i8m_n_ = n;
        mq_i8m_k_ = n_embd_;
    }
}

void Qwen4::gr_read(const GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n,
                    bool need_mixed_i8m, bool skip_mixed_f32) {
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
#if !defined(STRATA_GPU_METAL)
    const bool can_gr_f16_q8 = (pf_m11_opt_mask() & 2) && !q_first && !out_xq && n >= 256 &&
                               n_embd_ == 2048 && hc_ == 4 && hc_lr_ == 256 &&
                               w.down_inject.p && (int) w.down_inject.type == 8 && w.down_inject.soa == 2 &&
                               w.down_inject.scale == 1.0f && w.down_inject.n_in == hc_dim_ &&
                               w.down_inject.n_out == hc_lr_ + hc_ &&
                               w.up.p && (int) w.up.type == 8 && w.up.soa == 2 && w.up.scale == 1.0f &&
                               w.up.n_in == hc_lr_ && w.up.n_out == hc_dim_ &&
                               (pf_m6_opt_mask() & 1) && blas_ && fp16tc_base() &&
                               xh_f16_buf(256u, (size_t) hc_lr_ * (size_t) hc_dim_ * 2u) != nullptr &&
                               can_i8m_prompt(w.up, n) && mqx_ && Mmq::q8_bytes(n, hc_lr_) <= mqx_bytes_ &&
                               q4_gr_up_gate_mean_i8m_sm75_supported();
    const bool can_gr_f16_bf16 = (pf_m11_opt_mask() & 2) && !q_first && !out_xq && n >= 256 &&
                                 n_embd_ == 2048 && hc_ == 4 && hc_lr_ == 256 &&
                                 w.down_inject.p && w.down_inject.type == kTypeBF16 &&
                                 w.down_inject.scale == 1.0f && w.down_inject.n_in == hc_dim_ &&
                                 w.down_inject.n_out == hc_lr_ + hc_ &&
                                 w.up.p && w.up.type == kTypeBF16 && w.up.scale == 1.0f &&
                                 w.up.n_in == hc_lr_ && w.up.n_out == hc_dim_ &&
                                 (pf_m7_opt_mask() & 1) && blas_ && fp16tc_base() &&
                                 xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u,
                                            (size_t) hc_dim_ * (size_t) hc_lr_ * 2u) != nullptr;
    if (can_gr_f16_q8 || can_gr_f16_bf16) {
        q4_gr_norm_f16_inj4(const_cast<float*>(r_in), nullptr, nullptr, fp(w.norm), gr_xn_,
                            w.down_inject.p, w.down_inject.n_out, hc_lr_, gr_lo_inj_,
                            n_embd_, hc_, n, rms_eps_, st_, false, can_gr_f16_bf16);
        gr_finish(w, false, out_mixed, out_xq, out_inj, n, nullptr, true, need_mixed_i8m, skip_mixed_f32);
        return;
    }
    /* SHALE_Q38_WAVE11B_ROCKET: 2560-dim Q5_0/Q5_1 native FP16 GR path (zero f32_to_f16 + 128T h1688 + fused Q5_1 inject!) */
    static const bool gr_f16_q5_on = [] {
        const char* v = std::getenv("STRATA_PF_GR_F16_Q5");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    if (gr_f16_q5_on && !q_first && !out_xq && n >= 256 && n_embd_ == 2560 && hc_ == 4 && hc_lr_ == 320 &&
        !w.down_inject.p && w.down.p && w.inject.p && w.up.p && out_inj != nullptr &&
        blas_ && fp16tc_base() && xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u, (size_t) hc_dim_ * (size_t) hc_lr_ * 2u) != nullptr) {
        const bool q5_ok = (w.down.type == 6u || w.down.type == 7u) && (w.down.soa == 0 || w.down.soa == 3) && w.down.scale == 1.0f &&
                           w.inject.type == 7u && w.inject.soa == 0 && w.inject.scale == 1.0f &&
                           (w.up.type == 6u || w.up.type == 7u) && (w.up.soa == 0 || w.up.soa == 4) && w.up.scale == 1.0f;
        const bool q8_f32_ok = (w.down.type == 8u && (w.down.soa == 0 || w.down.soa == 2) && w.down.scale == 1.0f &&
                                w.inject.type == kTypeF32 && w.inject.scale == 1.0f &&
                                ((w.up.type == 8u && (w.up.soa == 0 || w.up.soa == 2)) || (w.up.type == 20u && w.up.soa == 0)) && w.up.scale == 1.0f);
        if (q5_ok) {
            q4_gr_norm_f16_q51_inj4_2560(const_cast<float*>(r_in), nullptr, nullptr, fp(w.norm), gr_xn_,
                                         w.inject.p, gr_lo_inj_, n, rms_eps_, st_, false, r_is_bf16_);
            gr_finish(w, false, out_mixed, out_xq, out_inj, n, nullptr, true, need_mixed_i8m, skip_mixed_f32);
            return;
        }
        if (q8_f32_ok) {
            q4_gr_norm_f16_f32_inj4_2560(const_cast<float*>(r_in), nullptr, nullptr, fp(w.norm), gr_xn_,
                                         fp(w.inject), gr_lo_inj_, n, rms_eps_, st_, false, r_is_bf16_);
            gr_finish(w, false, out_mixed, out_xq, out_inj, n, nullptr, true, need_mixed_i8m, skip_mixed_f32);
            return;
        }
    }
#endif
    /* SHALE_Q38_WAVE1_GR2560 */
    const bool fuse_i8m = !q_first && (pf_m4_fuse_mask() & 1) && (n_embd_ == 2048 || n_embd_ == 2560) &&
                          can_i8m_prompt(w_first, n) && w_first.n_in == hc_dim_ &&
                          mqx_ && Mmq::q8_bytes(n, hc_dim_) <= mqx_bytes_;
    q4_gr_norm_quant(r_in, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr, n_embd_, hc_, n, rms_eps_, st_,
                     fuse_i8m ? mqx_ : nullptr);
    clear_xh_f16();
    gr_finish(w, q_first, out_mixed, out_xq, out_inj, n, fuse_i8m ? mqx_ : nullptr, false, need_mixed_i8m,
              skip_mixed_f32);
}

void Qwen4::gr_read_after_write(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                                float* out_mixed, void* out_xq, float* out_inj, int n, bool need_mixed_i8m,
                                bool skip_mixed_f32, bool block_out_is_f16, const float* extra_bo) {
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
#if !defined(STRATA_GPU_METAL)
    const bool can_gr_f16_q8 = (pf_m11_opt_mask() & 2) && !q_first && !out_xq && n >= 256 &&
                               n_embd_ == 2048 && hc_ == 4 && hc_lr_ == 256 &&
                               w.down_inject.p && (int) w.down_inject.type == 8 && w.down_inject.soa == 2 &&
                               w.down_inject.scale == 1.0f && w.down_inject.n_in == hc_dim_ &&
                               w.down_inject.n_out == hc_lr_ + hc_ &&
                               w.up.p && (int) w.up.type == 8 && w.up.soa == 2 && w.up.scale == 1.0f &&
                               w.up.n_in == hc_lr_ && w.up.n_out == hc_dim_ &&
                               (pf_m6_opt_mask() & 1) && blas_ && fp16tc_base() &&
                               xh_f16_buf(256u, (size_t) hc_lr_ * (size_t) hc_dim_ * 2u) != nullptr &&
                               can_i8m_prompt(w.up, n) && mqx_ && Mmq::q8_bytes(n, hc_lr_) <= mqx_bytes_ &&
                               q4_gr_up_gate_mean_i8m_sm75_supported();
    const bool can_gr_f16_bf16 = (pf_m11_opt_mask() & 2) && !q_first && !out_xq && n >= 256 &&
                                 n_embd_ == 2048 && hc_ == 4 && hc_lr_ == 256 &&
                                 w.down_inject.p && w.down_inject.type == kTypeBF16 &&
                                 w.down_inject.scale == 1.0f && w.down_inject.n_in == hc_dim_ &&
                                 w.down_inject.n_out == hc_lr_ + hc_ &&
                                 w.up.p && w.up.type == kTypeBF16 && w.up.scale == 1.0f &&
                                 w.up.n_in == hc_lr_ && w.up.n_out == hc_dim_ &&
                                 (pf_m7_opt_mask() & 1) && blas_ && fp16tc_base() &&
                                 xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u,
                                            (size_t) hc_dim_ * (size_t) hc_lr_ * 2u) != nullptr;
    /* SHALE_Q38_WAVE65_DUALPIPE_STEAL: never drop extra_bo on FP16 GR path */
    if ((can_gr_f16_q8 || can_gr_f16_bf16) && !extra_bo) {
        q4_gr_norm_f16_inj4(r_io, block_out, prev_inj, fp(w.norm), gr_xn_,
                            w.down_inject.p, w.down_inject.n_out, hc_lr_, gr_lo_inj_,
                            n_embd_, hc_, n, rms_eps_, st_, block_out_is_f16, can_gr_f16_bf16);
        gr_finish(w, false, out_mixed, out_xq, out_inj, n, nullptr, true, need_mixed_i8m, skip_mixed_f32);
        return;
    }
    /* SHALE_Q38_WAVE11B_ROCKET: 2560-dim Q5_0/Q5_1 native FP16 GR path (read_after_write) */
    static const bool gr_f16_q5_raw_on = [] {
        const char* v = std::getenv("STRATA_PF_GR_F16_Q5");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    /* SHALE_Q38_WAVE12_3K + SHALE_Q38_WAVE62B_FIX_EXTRA_BO: allow block_out_is_f16=true only when !extra_bo */
    if (gr_f16_q5_raw_on && !extra_bo && !q_first && !out_xq && n >= 256 && n_embd_ == 2560 && hc_ == 4 && hc_lr_ == 320 &&
        !w.down_inject.p && w.down.p && w.inject.p && w.up.p && out_inj != nullptr &&
        blas_ && fp16tc_base() && xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u, (size_t) hc_dim_ * (size_t) hc_lr_ * 2u) != nullptr) {
        const bool q5_ok = (w.down.type == 6u || w.down.type == 7u) && (w.down.soa == 0 || w.down.soa == 3) && w.down.scale == 1.0f &&
                           w.inject.type == 7u && w.inject.soa == 0 && w.inject.scale == 1.0f &&
                           (w.up.type == 6u || w.up.type == 7u) && (w.up.soa == 0 || w.up.soa == 4) && w.up.scale == 1.0f;
        const bool q8_f32_ok = (w.down.type == 8u && (w.down.soa == 0 || w.down.soa == 2) && w.down.scale == 1.0f &&
                                w.inject.type == kTypeF32 && w.inject.scale == 1.0f &&
                                ((w.up.type == 8u && (w.up.soa == 0 || w.up.soa == 2)) || (w.up.type == 20u && w.up.soa == 0)) && w.up.scale == 1.0f);
        if (q5_ok) {
            q4_gr_norm_f16_q51_inj4_2560(r_io, block_out, prev_inj, fp(w.norm), gr_xn_,
                                         w.inject.p, gr_lo_inj_, n, rms_eps_, st_, block_out_is_f16, r_is_bf16_);
            gr_finish(w, false, out_mixed, out_xq, out_inj, n, nullptr, true, need_mixed_i8m, skip_mixed_f32);
            return;
        }
        if (q8_f32_ok) {
            q4_gr_norm_f16_f32_inj4_2560(r_io, block_out, prev_inj, fp(w.norm), gr_xn_,
                                         fp(w.inject), gr_lo_inj_, n, rms_eps_, st_, block_out_is_f16, r_is_bf16_);
            gr_finish(w, false, out_mixed, out_xq, out_inj, n, nullptr, true, need_mixed_i8m, skip_mixed_f32);
            return;
        }
    }
#else
    (void) block_out_is_f16;
#endif
    /* SHALE_Q38_WAVE1_GR2560 */
    const bool fuse_i8m = !q_first && (pf_m4_fuse_mask() & 1) && (n_embd_ == 2048 || n_embd_ == 2560) &&
                          can_i8m_prompt(w_first, n) && w_first.n_in == hc_dim_ &&
                          mqx_ && Mmq::q8_bytes(n, hc_dim_) <= mqx_bytes_;
    const bool pass_extra = extra_bo != nullptr && q_first && (n_embd_ == 2048 || n_embd_ == 2560) &&
                            ((reinterpret_cast<uintptr_t>(extra_bo) & 15u) == 0u);
    if (extra_bo != nullptr && !pass_extra) {
        axpy(extra_bo, 1.f, const_cast<float*>(block_out), n * n_embd_, true, st_);
    }
    q4_gr_write_norm_quant(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr,
                           n_embd_, hc_, n, rms_eps_, st_, fuse_i8m ? mqx_ : nullptr,
                           pass_extra ? extra_bo : nullptr);
    clear_xh_f16();
    gr_finish(w, q_first, out_mixed, out_xq, out_inj, n, fuse_i8m ? mqx_ : nullptr, false, need_mixed_i8m,
              skip_mixed_f32);
}

// ---- PLE N-gram Engram (blk.1) ----

void Qwen4::prepare_ple(const int32_t* tokens, int n, bool async_stream, bool direct_metal) {
    if (!has_ple_ || !runs(ple_layer_) || n <= 0) return;
    if (xh_f16_x_ == ple_emb_) clear_xh_f16();
    if (ple_inflight_) {
        ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple sync");
        ple_inflight_ = false;
    }

    auto hash_token = [&](int t, int32_t tok0, auto&& get_prev) {
        int64_t ctx[8];
        ctx[0] = (int64_t) tok0;
        bool cut = false;
        for (int s = 1; s < ple_ngram_; ++s) {
            const int32_t pt = cut ? -1 : get_prev(s);
            cut = cut || pt < 0 || pt == ple_eos_;
            ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
        }
        int64_t* dst = ple_idx_.data() + (size_t) t * (size_t) ple_n_heads_;
        for (int ng = 2; ng <= ple_ngram_; ++ng) {
            uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
            for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
            const int base = (ng - 2) * ple_per_gram_;
            for (int g = 0; g < ple_per_gram_; ++g) {
                const int h = base + g;
                dst[h] = (int64_t) (mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h]);
            }
        }
    };

    if (rows_of_) {
        std::vector<int32_t> cur((size_t) n);
        for (int r = 0; r < n; ++r) cur[(size_t) r] = tokens[r];
        for (int r = 0; r < n; ++r) {
            const int seq = rows_of_[r].seq;
            const int64_t p = rows_of_[r].pos;
            hash_token(r, cur[(size_t) r], [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (r > 0 && rows_of_[r - 1].seq == seq && rows_of_[r - 1].pos == pp) return cur[(size_t) (r - 1)];
                return ple_ring_[(size_t) seq][(size_t) (pp & (kPleRing - 1))];
            });
        }
        for (int r = 0; r < n; ++r) {
            const int seq = rows_of_[r].seq;
            const int64_t p = rows_of_[r].pos;
            ple_ring_[(size_t) seq][(size_t) (p & (kPleRing - 1))] = cur[(size_t) r];
        }
    } else {
        std::vector<int32_t> cur((size_t) n);
        for (int t = 0; t < n; ++t) cur[(size_t) t] = image_at(pos_ + t) ? ple_img_ : tokens[t];
        auto& rg = ple_ring_[(size_t) bound_];
        const int ple_fs = (tree_fs_ > 0 && tree_fs_ < n) ? tree_fs_ : 0;
        for (int t = 0; t < n; ++t) {
            const int64_t p = (ple_fs > 0 && t >= ple_fs) ? (pos_ + 1) : (pos_ + t);
            hash_token(t, cur[(size_t) t], [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (pp >= pos_) return cur[(size_t) (pp - pos_)];
                return rg[(size_t) (pp & (kPleRing - 1))];
            });
        }
        const int save_n = (ple_fs > 0) ? ple_fs : n;
        const int first_save = std::max(0, save_n - kPleRing);
        for (int t = first_save; t < save_n; ++t) rg[(size_t) ((pos_ + t) & (kPleRing - 1))] = cur[(size_t) t];
    }

#if defined(STRATA_GPU_METAL)
    // On unified memory, begin_step() runs immediately after cudaStreamSynchronize(st_), so small
    // PLE embeddings can be written directly into ple_emb_'s shared host view with zero copy2/event sync.
    float* direct_dst = (direct_metal && n < kStageRows && !async_stream)
                            ? static_cast<float*>(gpu::host_view(ple_emb_))
                            : nullptr;
#else
    (void) direct_metal;
    float* direct_dst = nullptr;
#endif
    float* emb_dst = direct_dst ? direct_dst : h_ple_emb_;
    auto dequant_tok = [&](int t) {
        const int64_t* idx = ple_idx_.data() + (size_t) t * (size_t) ple_n_heads_;
        float* dst = emb_dst + (size_t) t * (size_t) ple_dim_;
        for (int h = 0; h < ple_n_heads_; ++h) {
            const uint8_t* src = ple_table_ + (size_t) idx[h] * ple_row_bytes_;
            type_to_floats(ple_type_, src, dst + (size_t) h * (size_t) ple_head_dim_, ple_head_dim_);
        }
    };
    if (n >= 4 && workers_) workers_->run(n, dequant_tok);
    else for (int t = 0; t < n; ++t) dequant_tok(t);

    if (direct_dst) {
        ple_inflight_ = false;
        ple_wait_needed_ = false;
        return;
    }

    const size_t bytes = (size_t) n * (size_t) ple_dim_ * sizeof(float);
    if (async_stream && ple_stream_) {
        if (ple_used_pending_ && ev_ple_used_) {
            ck(cudaStreamWaitEvent(cs(ple_stream_), (cudaEvent_t) ev_ple_used_, 0), "wait ple_used");
            ple_used_pending_ = false;
        }
        ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(ple_stream_)), "ple h2d");
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(ple_stream_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = true;
    } else if (n < kStageRows) {
        copy2(h_ple_emb_, ple_emb_, n * ple_dim_, nullptr, nullptr, 0, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = false;
        ple_used_pending_ = false;
    } else {
        ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(st_)), "ple h2d");
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = false;
        ple_used_pending_ = false;
    }
}

void Qwen4::ple(Block& B, int n) {
    if (!recording_) {
        if (ple_prepared_rows_ >= n) {
            if (ple_wait_needed_) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ple_, 0), "wait ple");
                ple_wait_needed_ = false;
            }
            ple_prepared_rows_ -= n;
        } else {
            prepare_ple(tok_, n, false);
            ple_prepared_rows_ = 0;
        }
    }
    lin_pair(B.ple_key, B.ple_value, ple_emb_, ple_k_, ple_v_, n, nullptr);
    if (!recording_ && ev_ple_used_) {
        ck(cudaEventRecord((cudaEvent_t) ev_ple_used_, cs(st_)), "ev_ple_used");
        ple_used_pending_ = true;
    }
    q4_ple_gate_norm(ple_k_, ple_v_, r_, fp(B.ple_norm_key), fp(B.ple_norm_query), fp(B.ple_norm_conv),
                     ple_gated_, ple_conv_in_, n_embd_, hc_, n, rms_eps_, st_);
    if (rows_of_) {
        SeqStates ss;
        for (int i = 0, m; i < n && ss.n < SeqStates::kMax; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            ss.first[ss.n] = i;
            ss.rows[ss.n] = m;
            ss.state[ss.n] = seq_state(s, B.ple_hist);
            ss.snap[ss.n++] = snap ? snap + (B.ple_hist - state_) : nullptr;
        }
        if (n <= SeqStates::kMax) {
            q4_ple_conv_res_seqs(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), ss, r_, hc_dim_, ple_conv_k_, ple_dil_, st_);
        } else {
            for (int i = 0, m; i < n; i += m) {
                const int s = rows_of_[i].seq;
                m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
                float* snap = rows_of_[i].snap;
                const size_t off = (size_t) i * (size_t) hc_dim_;
                q4_ple_conv_res(ple_conv_in_ + off, ple_gated_ + off, fp(B.ple_conv1d),
                                seq_state(s, B.ple_hist), r_ + off, hc_dim_, ple_conv_k_, ple_dil_, m, st_,
                                snap ? snap + (B.ple_hist - state_) : nullptr, rec_n_, snap ? 1u : 0u);
            }
        }
    } else {
        if (gdn_pp_active_ && windowed_ && n > 1 && n <= gdn_pp_max_win_) {
            if (tree_fs_ > 0 && tree_fs_ < n) {
                const unsigned snaps_small = (1u << n) - 1u;
                q4_ple_conv_res_tree(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, r_, hc_dim_, ple_conv_k_, ple_dil_,
                                     n, tree_fs_, st_, gdn_small_snap_, small_snap_stride_, snaps_small);
            } else {
                const unsigned snaps_small = (1u << (n - 1)) - 1u;
                q4_ple_conv_res(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, r_, hc_dim_, ple_conv_k_, ple_dil_,
                                n, st_, gdn_small_snap_, small_snap_stride_, snaps_small);
            }
        } else {
            q4_ple_conv_res(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, r_, hc_dim_, ple_conv_k_, ple_dil_,
                            n, st_, snap_bits_ ? snap_at_ + (B.ple_hist - state_) : nullptr, rec_n_, snap_bits_);
        }
    }
}

// ---- PLE Background Page Warmup & Mixed-Type Projection Helper ----

void Qwen4::on_loaded() {
    if (tp2() && tp_rank_ == 1) return;
    if (has_ple_ && runs(ple_layer_)) start_ple_warmer();
}

/* SHALE_Q38_WAVE19_DECODE_TURBO: Parallel multi-threaded PLE warmer eliminates 6.47 ms/step cold SSD page faults in prepare_ple() */
void Qwen4::start_ple_warmer() {
    if (!has_ple_ || !ple_table_ || ple_table_rows_ == 0 || ple_row_bytes_ == 0 || ple_warmer_.joinable()) return;
    const size_t total = saturating_mul_sz((size_t) ple_table_rows_, ple_row_bytes_);
    const size_t avail = host_ram_available();
    const size_t pending_cold = pending_cold_expert_ram_bytes();
    static const int mlock_ple = [] {
        const char* v = std::getenv("STRATA_MLOCK_PLE");
        return (v && v[0] != '\0' && std::atoi(v) != 0) ? 1 : 0;
    }();
    const size_t ple_headroom = mlock_ple ? (size_t(2) << 30) : kPleWarmHeadroomBytes;
    if (!should_warm_ple_table(avail, total, pending_cold, ple_headroom)) {
        std::fprintf(stderr, "strata-poly: Wave 19 PLE warm skipped (ple=%.2f GiB, avail=%.1f GiB, pending=%.1f GiB)\n",
                     (double) total / 1073741824.0, (double) avail / 1073741824.0, (double) pending_cold / 1073741824.0);
        return;
    }
    const uint8_t* base = ple_table_;
    static const int warm_sync = [] {
        const char* v = std::getenv("STRATA_PLE_WARM_SYNC");
        if (v && v[0] != '\0') return std::atoi(v);
        return 1;
    }();
    const size_t sync_headroom = mlock_ple ? (size_t(2) << 30) : (size_t(8) << 30);
    const bool do_sync = (warm_sync != 0) && workers_ != nullptr && avail > total + sync_headroom;
    if (do_sync) {
        const auto t0 = std::chrono::steady_clock::now();
        constexpr size_t kChunk = size_t(16) << 20;
        const int n_chunks = (int) ((total + kChunk - 1u) / kChunk);
#if defined(__linux__)
        const uintptr_t pa = (uintptr_t) base & ~uintptr_t(4095);
        const uintptr_t pb = ((uintptr_t) (base + total) + uintptr_t(4095)) & ~uintptr_t(4095);
        if (pb > pa) (void) madvise((void*) pa, pb - pa, MADV_WILLNEED);
#endif
        std::atomic<uint64_t> sink_acc{0};
        workers_->run(n_chunks, [&](int c) {
            const size_t off = (size_t) c * kChunk;
            const size_t len = std::min(kChunk, total - off);
            uint64_t s = 0;
            for (size_t i = 0; i < len; i += 4096u) s += base[off + i];
            sink_acc.fetch_xor(s, std::memory_order_relaxed);
        });
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "strata-poly: Wave 19 PLE table warmed (SYNC %d chunks, %.2f GiB in %.2f s, avail=%.1f GiB, pending=%.1f GiB, chk=%u)\n",
                     n_chunks, (double) total / 1073741824.0, sec, (double) avail / 1073741824.0,
                     (double) pending_cold / 1073741824.0, (unsigned) (sink_acc.load() & 0xFFu));
#if defined(__linux__)
        if (mlock_ple && pb > pa) {
            const auto tl0 = std::chrono::steady_clock::now();
            constexpr size_t kLockChunk = size_t(256) << 20;
            size_t locked_b = 0;
            int first_err = 0;
            for (uintptr_t cur = pa; cur < pb; cur += kLockChunk) {
                const size_t clen = std::min<size_t>(kLockChunk, (size_t) (pb - cur));
                if (::mlock((const void*) cur, clen) == 0) {
                    locked_b += clen;
                } else {
                    if (first_err == 0) first_err = errno;
                    break;
                }
            }
            const double lsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            std::fprintf(stderr,
                         "strata-poly: Wave 58 mlock() locked PLE %.2f / %.2f GiB in RAM in %.2f s (0 cross-disk eviction, err=%d)\n",
                         (double) locked_b / 1073741824.0, (double) (pb - pa) / 1073741824.0, lsec, first_err);
        }
#endif
        return;
    }
    ple_warm_stop_.store(false, std::memory_order_relaxed);
    ple_warmer_ = std::thread([this, base, total] {
        constexpr size_t kChunk = size_t(4) << 20;
        volatile uint8_t sink = 0;
        for (size_t off = 0; off < total; off += kChunk) {
            if (ple_warm_stop_.load(std::memory_order_relaxed)) break;
            const size_t len = std::min(kChunk, total - off);
#if defined(__linux__)
            const uintptr_t a = (uintptr_t) (base + off) & ~uintptr_t(4095);
            const uintptr_t b = (uintptr_t) (base + off + len);
            if (b > a) (void) madvise((void*) a, b - a, MADV_WILLNEED);
#endif
            for (size_t i = 0; i < len; i += 4096) sink ^= base[off + i];
        }
        (void) sink;
    });
}

void Qwen4::stop_ple_warmer() {
    ple_warm_stop_.store(true, std::memory_order_relaxed);
    if (ple_warmer_.joinable()) ple_warmer_.join();
}

bool Qwen4::lin_mixed(const Dev* const* ws, float* const* ys, int count, int n) {
#if defined(STRATA_GPU_METAL)
    (void) ws;
    (void) ys;
    (void) count;
    (void) n;
    return false;
#else
    if (!xq_ || n < 1 || n > 8 || count < 2 || count > 8) return false;
    const int n_in = ws[0]->n_in;
    kernels::NativeMmvqMany m{};
    int types[8];
    bool same_type = true;
    const int b6 = kernels::native_mmvq_b6_rows();
    bool has_large_b6 = false;
    for (int i = 0; i < count; ++i) {
        const Dev* w = ws[i];
        if (!w || !w->p || w->soa != 0 || w->type == kTypeF32 || w->type == kTypeBF16 || w->scale != 1.0f || w->n_in != n_in)
            return false;
        const int tp = (int) w->type;
        if (b6 > 0 && n >= 2 && w->n_out >= 1024 && (tp == 12 || tp == 13 || tp == 14 || tp == 23))
            has_large_b6 = true;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq_;
        m.y[i] = ys[i];
        m.n_out[i] = w->n_out;
        types[i] = tp;
        same_type = same_type && (tp == types[0]);
    }
    m.count = count;
    if (n == 1) {
        if (same_type && kernels::native_mmvq_many_fits(types[0], m, n_in)) {
            kernels::native_mmvq_many(types[0], m, n_in, st_);
            return true;
        }
        if (kernels::native_mmvq_mixed_fits(types, m, n_in))
            return kernels::native_mmvq_mixed(types, m, n_in, st_);
        return false;
    }
    if (count == 2 && same_type &&
        kernels::native_mmvq_pair(types[0], m.w[0], m.w[1], xq_, m.y[0], m.y[1], n_in, m.n_out[0], n, st_, m.n_out[1]))
        return true;
    if (!has_large_b6 && kernels::native_mmvq_mixed_rows_fits(types, m, n_in, n))
        return kernels::native_mmvq_mixed_rows(types, m, n_in, n, st_);
    return false;
#endif
}

// ---- Gated Delta Net (sigmoid output gate) ----

void Qwen4::gdn(Block& B, int n) {
    // Fast fused decode/verify path (n < 16, merged qkv_gate + beta_alpha, s_dim == 128, single sequence):
    // replaces 2x q4_split_2d + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + B.wo Q8_1 quant
    // (8 launches -> 3 launches, eliminating 150 launches/step and all intermediate split/quant DRAM traffic).
    /* SHALE_Q38_WAVE4_TURBO: include n == 16 in fused GDN decode path */
    if (!rows_of_ && B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 && n <= 16) {
        const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
        float* ys[2] = {qkv_gate_, beta_alpha_};
        if (!lin_mixed(ws, ys, 2, n)) {
            lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
            lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
        }
        const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                          !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                          (d_inner_ % 32 == 0);
        if (gdn_pp_active_ && B.gdn_idx >= 0 && n <= gdn_pp_max_win_) {
            const bool use_ind = (q4_d4_v05_mask() & 1) && d_gdn_bank_ != nullptr;
            if (windowed_ && n > 1) {
                const size_t past_n = size_t(3) * (size_t) conv_dim_;
                float* qkv_log_g = gdn_qkv_log_ + (size_t) B.gdn_idx * (size_t) gdn_pp_max_win_ * (size_t) conv_dim_;
                float* alpha_log_g = gdn_alpha_log_ + (size_t) B.gdn_idx * (size_t) gdn_pp_max_win_ * (size_t) v_heads_;
                float* beta_log_g = gdn_beta_log_ + (size_t) B.gdn_idx * (size_t) gdn_pp_max_win_ * (size_t) v_heads_;
                float* snap_past_g = gdn_small_snap_ + small_snap_ple_n_ + (size_t) B.gdn_idx * past_n;
                const unsigned snaps_past = (1u << (n - 1)) - 1u;
                if (use_ind && tree_fs_ > 0 && tree_fs_ < n) {
                    const unsigned snaps_tree = (1u << n) - 1u;
                    q4_gdn_decode_fused_pp_ind_tree(qkv_gate_, beta_alpha_, fp(B.conv), B.past, qkv_log_g, alpha_log_g, beta_log_g,
                                                    fp(B.dt), fp(B.a), B.s, B.s_alt, d_gdn_bank_, true,
                                                    fp(B.o_norm), gated_, q_wo ? q8_ : nullptr, s_dim_, v_heads_, k_heads_,
                                                    n, tree_fs_, rms_eps_, st_, snap_past_g, small_snap_stride_, snaps_tree);
                } else if (use_ind) {
                    q4_gdn_decode_fused_pp_ind(qkv_gate_, beta_alpha_, fp(B.conv), B.past, qkv_log_g, alpha_log_g, beta_log_g,
                                               fp(B.dt), fp(B.a), B.s, B.s_alt, d_gdn_bank_, true,
                                               fp(B.o_norm), gated_, q_wo ? q8_ : nullptr, s_dim_, v_heads_, k_heads_, n,
                                               rms_eps_, st_, snap_past_g, small_snap_stride_, snaps_past);
                } else {
                    const int b_in = gdn_active_bank_;
                    const int b_out = 1 - b_in;
                    q4_gdn_decode_fused_pp(qkv_gate_, beta_alpha_, fp(B.conv), B.past, qkv_log_g, alpha_log_g, beta_log_g,
                                           fp(B.dt), fp(B.a), (b_in == 0) ? B.s : B.s_alt, (b_out == 0) ? B.s : B.s_alt,
                                           fp(B.o_norm), gated_, q_wo ? q8_ : nullptr, s_dim_, v_heads_, k_heads_, n,
                                           rms_eps_, st_, snap_past_g, small_snap_stride_, snaps_past);
                }
            } else {
                if (use_ind) {
                    q4_gdn_decode_fused_pp_ind(qkv_gate_, beta_alpha_, fp(B.conv), B.past, qkv_, alpha_, beta_,
                                               fp(B.dt), fp(B.a), B.s, B.s_alt, d_gdn_bank_, false,
                                               fp(B.o_norm), gated_, q_wo ? q8_ : nullptr, s_dim_, v_heads_, k_heads_, n,
                                               rms_eps_, st_, nullptr, 0, 0u);
                } else {
                    float* s_cur = (gdn_active_bank_ == 0) ? B.s : B.s_alt;
                    q4_gdn_decode_fused_pp(qkv_gate_, beta_alpha_, fp(B.conv), B.past, qkv_, alpha_, beta_,
                                           fp(B.dt), fp(B.a), s_cur, s_cur, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                           s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, nullptr, 0, 0u);
                }
            }
            lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
        q4_gdn_decode_fused(qkv_gate_, beta_alpha_, fp(B.conv), B.past, qkv_, alpha_, beta_,
                            fp(B.dt), fp(B.a), B.s, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                            s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                            snap_bits_ ? snap_at_ + (B.past - state_) : nullptr,
                            snap_bits_ ? snap_at_ + (B.s - state_) : nullptr,
                            rec_n_, snap_bits_);
        lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
        return;
    }

    bool nosplit_qkv_gate = false;
    bool qkv_gate_is_f16 = false;
    int qkv_gate_stride = 0;
#ifdef STRATA_POLY_GDN_MMA
    nosplit_qkv_gate = !rows_of_ && !recording_ && !snap_bits_ && B.wqkv_gate.p && n >= 64 &&
                       gdn_mma_.enabled() && (qwen4_pf_m5_opt_mask() & 4);
    const bool want_qkv_gate_f16 = nosplit_qkv_gate && !opt_.dump && (pf_m13_opt_mask() & 8) &&
                                   (pf_m8_opt_mask() & 1) && s_dim_ == 128 && n >= 256 &&
                                   B.wqkv_gate.scale == 1.0f && can_fp16tc_prompt(B.wqkv_gate, n) &&
                                   gdn_mma_available(s_dim_, v_heads_, k_heads_);
#else
    const bool want_qkv_gate_f16 = false;
#endif
    float* proj = proj_;
    float* z = z_;
    if (B.wqkv_gate.p) {
        if (want_qkv_gate_f16 && try_lin_fp16tc(B.wqkv_gate, xn_, qkv_gate_, n, true)) {
            qkv_gate_is_f16 = true;
            proj = qkv_gate_;
            z = reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(qkv_gate_) + conv_dim_);
            qkv_gate_stride = conv_dim_ + d_inner_;
        } else {
            if (n >= kStageRows && (pf_m6_opt_mask() & 4)) lin_xn_prompt(B.wqkv_gate, qkv_gate_, n);
            else lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
            if (n == 1) {
                proj = qkv_gate_;
                z = qkv_gate_ + conv_dim_;
            } else if (nosplit_qkv_gate) {
                proj = qkv_gate_;
                z = qkv_gate_ + conv_dim_;
                qkv_gate_stride = conv_dim_ + d_inner_;
            } else {
                q4_split_2d(qkv_gate_, proj_, z_, conv_dim_, d_inner_, n, st_);
            }
        }
    } else {
#ifdef STRATA_POLY_GDN_MMA
        /* SHALE_Q38_WAVE12_3K: direct FP16 output for separate B.wqkv & B.wz (1,152 calls flipped from 64T s1688 -> 128T h1688!) */
        const bool want_sep_f16 = !rows_of_ && !recording_ && !snap_bits_ && !opt_.dump && n >= 256 &&
                                  s_dim_ == 128 && gdn_mma_.enabled() && (pf_m13_opt_mask() & 8) &&
                                  (pf_m8_opt_mask() & 1) && B.wqkv.scale == 1.0f && B.wz.scale == 1.0f &&
                                  can_fp16tc_prompt(B.wqkv, n) && can_fp16tc_prompt(B.wz, n) &&
                                  gdn_mma_available(s_dim_, v_heads_, k_heads_);
        if (want_sep_f16 && try_lin_fp16tc(B.wqkv, xn_, proj_, n, /*y_is_f16=*/true)) {
            if (try_lin_fp16tc(B.wz, xn_, z_, n, /*y_is_f16=*/true)) {
                qkv_gate_is_f16 = true;
            } else {
                // Rare fallback: re-run proj_ as FP32 if B.wz failed FP16TC
                lin_xn_prompt(B.wqkv, proj_, n);
                lin_xn_prompt(B.wz, z_, n);
            }
        } else
#endif
        if (n >= kStageRows && (pf_m6_opt_mask() & 4)) {
            lin_xn_prompt(B.wqkv, proj_, n);
            lin_xn_prompt(B.wz, z_, n);
        } else {
            lin_pair(B.wqkv, B.wz, xn_, proj_, z_, n, xq_);
        }
    }

    float* alpha = alpha_;
    float* beta = beta_;
    if (B.beta_alpha.p) {
        lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
        // CRITICAL: ssm_beta_alpha.weight stores beta FIRST [0..v_heads-1], alpha SECOND [v_heads..2*v_heads-1]!
        if (n == 1) {
            beta = beta_alpha_;
            alpha = beta_alpha_ + v_heads_;
        } else {
            q4_split_2d(beta_alpha_, beta_, alpha_, v_heads_, v_heads_, n, st_);
        }
    } else {
        lin_pair(B.alpha, B.beta, xn_, alpha_, beta_, n, xq_);
    }

    if (rows_of_) {
#if !defined(STRATA_GPU_METAL)
        SeqStates conv, delta;
        for (int i = 0, m; i < n && conv.n < SeqStates::kMax; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            for (SeqStates* q : {&conv, &delta}) {
                q->first[q->n] = i;
                q->rows[q->n] = m;
            }
            conv.state[conv.n] = seq_state(s, B.past);
            conv.snap[conv.n++] = snap ? snap + (B.past - state_) : nullptr;
            delta.state[delta.n] = seq_state(s, B.s);
            delta.snap[delta.n++] = snap ? snap + (B.s - state_) : nullptr;
        }
        if (n <= SeqStates::kMax) {
            conv4_silu_seqs(proj, conv, fp(B.conv), qkv_, conv_dim_, st_);
            gdn_step_seqs_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), delta, z, fp(B.o_norm), gated_,
                                  s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            lin(B.wo, gated_, ao_, n);
            return;
        }
#endif
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = i + 1 < n && rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = rows_of_[i].snap;
            const size_t c = (size_t) i * conv_dim_, h = (size_t) i * v_heads_, d = (size_t) i * d_inner_;
            conv4_silu(proj + c, seq_state(s, B.past), fp(B.conv), qkv_ + c, conv_dim_, m, st_,
                       snap ? snap + (B.past - state_) : nullptr, rec_n_, snap ? 1u : 0u);
            gdn_step_sigmoid(qkv_ + c, alpha + h, beta + h, fp(B.dt), fp(B.a), seq_state(s, B.s), z + d,
                             fp(B.o_norm), gated_ + d, s_dim_, v_heads_, k_heads_, m, rms_eps_, st_,
                             snap ? snap + (B.s - state_) : nullptr, rec_n_, snap ? 1u : 0u);
        }
        lin(B.wo, gated_, ao_, n);
        return;
    }

    bool conv_fused = false;
    bool wo_i8m_ready = false;
    bool wo_f16_ready = false;
#ifdef STRATA_POLY_GDN_MMA
    const bool want_conv_fuse = !recording_ && !snap_bits_ && n >= 64 && s_dim_ == 128 &&
                                gdn_mma_.enabled() && (pf_m8_opt_mask() & 1);
    if (!want_conv_fuse) {
        conv4_silu(proj, B.past, fp(B.conv), qkv_, conv_dim_, n, st_,
                   snap_bits_ ? snap_at_ + (B.past - state_) : nullptr, rec_n_, snap_bits_, qkv_gate_stride);
    }
    size_t gdn_f16_off = 0;
    void* const gdn_f16_buf = (!recording_ && (pf_m10_fp16tc_mask() & 4) && can_fp16tc_prompt(B.wo, n) &&
                               B.wo.n_in == d_inner_ && (s_dim_ % 2 == 0))
                                  ? xh_f16_buf((size_t) n * (size_t) d_inner_ * 2u,
                                               (size_t) B.wo.n_out * (size_t) B.wo.n_in * 2u, &gdn_f16_off)
                                  : nullptr;
    const bool fuse_gdn_out = !gdn_f16_buf && !recording_ && (pf_m4_fuse_mask() & 8) && can_i8m_prompt(B.wo, n) &&
                              B.wo.n_in == d_inner_ && (s_dim_ % 32 == 0) && mqx_ &&
                              Mmq::q8_bytes(n, d_inner_) <= mqx_bytes_;
    const bool want_qkv_f16 = want_conv_fuse && (pf_m15_opt_mask() & 2) && (pf_m13_opt_mask() & 4);
    if (gdn_mma_.enabled() && !recording_ &&
        gdn_mma_step_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), B.s, z, fp(B.o_norm), gated_,
                             s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, snap_bits_ != 0,
                             fuse_gdn_out ? mqx_ : nullptr, (!fuse_gdn_out && !gdn_f16_buf) || opt_.dump,
                             qkv_gate_stride,
                             want_conv_fuse ? proj : nullptr,
                             want_conv_fuse ? B.past : nullptr,
                             want_conv_fuse ? fp(B.conv) : nullptr,
                             want_conv_fuse ? qkv_gate_stride : 0,
                             gdn_f16_buf,
                             qkv_gate_is_f16,
                             (pf_m13_opt_mask() & 8) != 0,
                             want_qkv_f16)) {
        conv_fused = want_conv_fuse;
        wo_i8m_ready = fuse_gdn_out;
        wo_f16_ready = (gdn_f16_buf != nullptr);
        if (wo_f16_ready) {
            xh_f16_x_ = gated_;
            xh_f16_n_ = n;
            xh_f16_k_ = d_inner_;
            xh_f16_off_ = gdn_f16_off;
        }
    } else
#endif
    {
        if (!conv_fused) {
#ifdef STRATA_POLY_GDN_MMA
            if (want_conv_fuse)
#endif
            conv4_silu(proj, B.past, fp(B.conv), qkv_, conv_dim_, n, st_,
                       snap_bits_ ? snap_at_ + (B.past - state_) : nullptr, rec_n_, snap_bits_, qkv_gate_stride);
        }
        if (qkv_gate_stride > 0) {
            q4_split_2d(qkv_gate_, proj_, z_, conv_dim_, d_inner_, n, st_);
            z = z_;
        }
        gdn_step_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), B.s, z, fp(B.o_norm), gated_,
                         s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                         snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, snap_bits_);
    }
    if (wo_i8m_ready) lin_i8m(B.wo, gated_, ao_, n, mqx_);
    else if (wo_f16_ready && want_ao_f16_ && try_lin_fp16tc(B.wo, gated_, ao_, n, /*y_is_f16=*/true)) ao_is_f16_ = true;
    else if (wo_f16_ready) lin(B.wo, gated_, ao_, n);
    else lin(B.wo, gated_, ao_, n);
}

// ---- IMRoPE positions (identical to Qwen3.5) ----

void Qwen4::turn_of(int64_t row, int32_t* thw) const {
    int64_t p = row;
    for (const Image& im : images_) {
        if (row < im.at) break;
        const int64_t ny = (im.n + im.nx - 1) / im.nx, span = std::max<int64_t>(im.nx, ny);
        if (row < im.at + im.n) {
            const int64_t k = row - im.at;
            thw[0] = (int32_t) (p - k);
            thw[1] = (int32_t) (p - k + k / im.nx);
            thw[2] = (int32_t) (p - k + k % im.nx);
            return;
        }
        p -= im.n - span;
    }
    thw[0] = thw[1] = thw[2] = (int32_t) p;
}

int64_t Qwen4::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

const int32_t* Qwen4::turns(int64_t pos, int n, int64_t* first) {
    int32_t thw[3];
    turn_of(pos, thw);
    *first = thw[0];
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return nullptr;
    if (axes_pos_ != pos || axes_n_ != n || axes_set_ != images_set_) {
        for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
        ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
        ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
           "rotary positions");
        axes_pos_ = pos;
        axes_n_ = n;
        axes_set_ = images_set_;
    }
    return axes_;
}

const int32_t* Qwen4::block_turns(int64_t pos, int n, int idx_block) {
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos - (idx_block - 1);
    });
    if (!pictures) return nullptr;
    for (int t = 0; t < n; ++t) {
        const int64_t p = pos + t;
        const int64_t first_p = std::max<int64_t>(0, p - (idx_block - 1));
        turn_of(first_p, h_blk_axes_.data() + (size_t) t * 3);
    }
    ck(cudaStreamSynchronize(cs(st_)), "block rotary positions");
    ck(cudaMemcpy(blk_axes_, h_blk_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
       "block rotary positions");
    return blk_axes_;
}

// ---- QSA / Full Attention & KV Cache ----

void Qwen4::idx_store_pool(Block& B, int64_t pos, int n) {
    if (B.idx_block <= 0) return;
    int64_t first;
    turns(pos, n, &first);
    const int32_t* baxes = recording_ ? nullptr : block_turns(pos, n, B.idx_block);
    const long long* at = recording_ ? at_ : nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (idx_pool_i8_) {
        q4_idx_store_pool_i8(idx_kraw_, fp(B.idx_k_norm), B.idx_raw_ring,
                             static_cast<int8_t*>(B.idx_pool), B.idx_pool_s,
                             idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_,
                             pos, first, n, rms_eps_, st_, at, baxes);
        return;
    }
    if (idx_pool_f16_) {
        q4_idx_store_pool_f16(idx_kraw_, fp(B.idx_k_norm), B.idx_raw_ring, (uint16_t*) B.idx_pool,
                              idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_,
                              pos, first, n, rms_eps_, st_, at, baxes);
        return;
    }
#endif
    q4_idx_store_pool(idx_kraw_, fp(B.idx_k_norm), B.idx_raw_ring, (float*) B.idx_pool,
                      idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_,
                      pos, first, n, rms_eps_, st_, at, baxes);
}

/* SHALE_Q38_WAVE18_512K_FLAT: Layer-major full-context rk4v4 VRAM stage lifecycle (eliminates 21.57s random UVA gather & 14.3s syncs!) */
void Qwen4::on_read_layer_begin(int il, int64_t pos0, int all_tokens) {
    layer_kv_il_ = -1;
    df2_read_end_pos_ = (pos0 >= 0 && all_tokens > 0) ? (pos0 + all_tokens) : 0; /* SHALE_Q38_WAVE42_PF3K */
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (!layer_kv_kc_ || !is_rk4v4() || il < 0 || il >= (int) blocks_.size()) return;
    Block& B = blocks_[(size_t) il];
    const int ring = kv_ring();
    if (B.gdn || B.idx_block <= 0 || ring <= 0 || !B.h_k_codes || !uva_qsa_direct(B)) return;
    if (pos0 < 0 || all_tokens <= 0 || pos0 + all_tokens > layer_kv_cap_) return;
    if (pos0 + all_tokens <= ring) return;  // fits inside 8K VRAM hot ring already
    if (pos0 > 0 && B.h_kv_synced < pos0) flush_block_to_host(B, pos0);
    const size_t width = (size_t) n_kv_ * (size_t) head_dim_;
    const size_t k_crow = width / 2u;
    const size_t k_srow = (size_t) n_kv_ * (size_t) (head_dim_ / 64) * sizeof(uint16_t);
    const size_t v_crow = width / 2u;
    const size_t v_srow = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
    if (pos0 > 0) {
        ck(cudaMemcpyAsync(layer_kv_kc_, B.h_k_codes,  (size_t) pos0 * k_crow, cudaMemcpyHostToDevice, cs(st_)), "layer_kv h2d kc");
        ck(cudaMemcpyAsync(layer_kv_ks_, B.h_k_scales, (size_t) pos0 * k_srow, cudaMemcpyHostToDevice, cs(st_)), "layer_kv h2d ks");
        ck(cudaMemcpyAsync(layer_kv_vc_, B.h_v_codes,  (size_t) pos0 * v_crow, cudaMemcpyHostToDevice, cs(st_)), "layer_kv h2d vc");
        ck(cudaMemcpyAsync(layer_kv_vs_, B.h_v_scales, (size_t) pos0 * v_srow, cudaMemcpyHostToDevice, cs(st_)), "layer_kv h2d vs");
    }
    layer_kv_il_   = il;
    layer_kv_pos0_ = pos0;
    layer_kv_n_    = all_tokens;
#else
    (void) il; (void) pos0; (void) all_tokens;
#endif
}

void Qwen4::on_read_layer_end(int il, int64_t pos0, int all_tokens) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (il < 0 || layer_kv_il_ != il) { layer_kv_il_ = -1; return; }
    layer_kv_il_ = -1;
    Block& B = blocks_[(size_t) il];
    const int ring = kv_ring();
    const size_t width = (size_t) n_kv_ * (size_t) head_dim_;
    const size_t k_crow = width / 2u;
    const size_t k_srow = (size_t) n_kv_ * (size_t) (head_dim_ / 64) * sizeof(uint16_t);
    const size_t v_crow = width / 2u;
    const size_t v_srow = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
    const int64_t end_pos = pos0 + all_tokens;
    // 1. Sequential DtoH commit of new [pos0, end_pos) rows to pinned Host KV
    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes  + (size_t) pos0 * k_crow, (const uint8_t*) layer_kv_kc_ + (size_t) pos0 * k_crow, (size_t) all_tokens * k_crow, cudaMemcpyDeviceToHost, cs(st_)), "layer_kv d2h kc");
    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) pos0 * k_srow, (const uint8_t*) layer_kv_ks_ + (size_t) pos0 * k_srow, (size_t) all_tokens * k_srow, cudaMemcpyDeviceToHost, cs(st_)), "layer_kv d2h ks");
    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes  + (size_t) pos0 * v_crow, (const uint8_t*) layer_kv_vc_ + (size_t) pos0 * v_crow, (size_t) all_tokens * v_crow, cudaMemcpyDeviceToHost, cs(st_)), "layer_kv d2h vc");
    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) pos0 * v_srow, (const uint8_t*) layer_kv_vs_ + (size_t) pos0 * v_srow, (size_t) all_tokens * v_srow, cudaMemcpyDeviceToHost, cs(st_)), "layer_kv d2h vs");
    // 2. Refresh 8K VRAM hot ring with trailing [hot_start, end_pos) rows via fast DtoD
    const int64_t hot_start = std::max<int64_t>(0, end_pos - ring);
    const int64_t hot_len   = end_pos - hot_start;
    auto d2d_ring = [&](int64_t src_row, int64_t dst_slot, int64_t cnt) {
        if (cnt <= 0) return;
        ck(cudaMemcpyAsync((uint8_t*) B.k_codes  + (size_t) dst_slot * k_crow, (const uint8_t*) layer_kv_kc_ + (size_t) src_row * k_crow, (size_t) cnt * k_crow, cudaMemcpyDeviceToDevice, cs(st_)), "layer_kv ring kc");
        ck(cudaMemcpyAsync((uint8_t*) B.k_scales + (size_t) dst_slot * k_srow, (const uint8_t*) layer_kv_ks_ + (size_t) src_row * k_srow, (size_t) cnt * k_srow, cudaMemcpyDeviceToDevice, cs(st_)), "layer_kv ring ks");
        ck(cudaMemcpyAsync((uint8_t*) B.v_codes  + (size_t) dst_slot * v_crow, (const uint8_t*) layer_kv_vc_ + (size_t) src_row * v_crow, (size_t) cnt * v_crow, cudaMemcpyDeviceToDevice, cs(st_)), "layer_kv ring vc");
        ck(cudaMemcpyAsync((uint8_t*) B.v_scales + (size_t) dst_slot * v_srow, (const uint8_t*) layer_kv_vs_ + (size_t) src_row * v_srow, (size_t) cnt * v_srow, cudaMemcpyDeviceToDevice, cs(st_)), "layer_kv ring vs");
    };
    const int64_t p0 = hot_start % ring;
    const int64_t n1 = std::min<int64_t>(hot_len, ring - p0);
    d2d_ring(hot_start, p0, n1);
    if (hot_len > n1) d2d_ring(hot_start + n1, 0, hot_len - n1);
    B.h_kv_synced = std::max(B.h_kv_synced, end_pos);
    if (end_pos > ring) B.ring_wrapped = true;
    dec_cold_cache_needs_clear_ = true;
#else
    (void) il; (void) pos0; (void) all_tokens;
#endif
}

void Qwen4::attn_store(Block& B, int64_t pos, int n, bool kv_proj_done) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    if (!kv_proj_done) {
        const Dev* ws[2] = {&B.wk, &B.wv};
        float* ys[2] = {kraw_, v_};
        if (!lin_mixed(ws, ys, 2, n)) {
            if (n >= kStageRows && (pf_m4_fuse_mask() & 4)) {
                lin_xn_prompt(B.wk, kraw_, n);
                lin_xn_prompt(B.wv, v_, n);
            } else {
                lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, n < kStageRows ? xq_ : nullptr);
            }
        }
    }
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                   nullptr, axes, sections_, at ? at + 1 : nullptr);
    if (basinkv_on()) {
        if (recording_ && !direct_) {
            if (n != 1) throw std::logic_error("BasinKV graph capture supports single-token decode only");
            basinkv_->append_decode_token_graph_f32(B.basin_layer, k_, v_, at, st_);
        } else if (n == 1) {
            basinkv_->append_decode_token_f32(B.basin_layer, k_, v_, (int32_t) pos, st_);
        } else {
            basinkv_->append_prefill_chunk_f32(B.basin_layer, k_, v_, (int32_t) pos, n, st_);
        }
        return;
    }
    if (kv_ring() > 0) {
        if (uva_qsa_direct(B)) {
            const int ring = kv_ring();
            const int kv_stride = n_kv_ * head_dim_;
            if (is_rk4v4()) {
                const int cur_il = (int) (&B - blocks_.data());
                if (!at && layer_kv_kc_ && layer_kv_il_ == cur_il && pos >= 0 && pos + n <= layer_kv_cap_) { /* SHALE_Q38_WAVE18_512K_FLAT: pure VRAM store */
                    store_rk4v4(k_, layer_kv_kc_, layer_kv_ks_, v_, layer_kv_vc_, layer_kv_vs_,
                                kv_stride, (int) pos, n, st_);
                } else {
                    store_rk4v4_uva_ring_kv(k_, B.k_codes, B.k_scales, B.d_h_k_codes, B.d_h_k_scales,
                                            v_, B.v_codes, B.v_scales, B.d_h_v_codes, B.d_h_v_scales,
                                            kv_stride, pos, at, n, ring, st_);
                }
            } else
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
            if (q4_d6b_v05_mask() & 1) {
                store_q8_uva_ring_kv(k_, B.k_codes, B.k_scales, B.d_h_k_codes, B.d_h_k_scales,
                                     v_, B.v_codes, B.v_scales, B.d_h_v_codes, B.d_h_v_scales,
                                     kv_stride, pos, at, n, ring, st_, kv_rs_, 0);
            } else
#endif
            {
                store_q8_uva_ring(k_, B.k_codes, B.k_scales, B.d_h_k_codes, B.d_h_k_scales,
                                  kv_stride, pos, at, n, ring, st_, kv_rs_, 0);
                store_q8_uva_ring(v_, B.v_codes, B.v_scales, B.d_h_v_codes, B.d_h_v_scales,
                                  kv_stride, pos, at, n, ring, st_, kv_rs_, 0);
            }
            if (!recording_) {
                if (pos < prefetched_m_) prefetched_il_ = -1;
                if (pos <= B.h_kv_synced) B.h_kv_synced = std::max(B.h_kv_synced, pos + n);
                if (pos + n > ring) B.ring_wrapped = true;
            }
            return;
        }
        if (mtp_ring_window_active(B)) {
            const int mring = block_kv_ring(B);
            const int kv_stride = n_kv_ * head_dim_;
            if (is_rk4v4()) {
                if (at) {
                    store_rk4v4_at(k_, B.k_codes, B.k_scales, v_, B.v_codes, B.v_scales,
                                   kv_stride, at, n, mring, st_);
                } else {
                    for (int s0 = 0; s0 < n; ) {
                        const int p0 = (int) ((pos + s0) & (mring - 1));
                        const int step = std::min(n - s0, mring - p0);
                        store_rk4v4(k_ + (size_t) s0 * kv_stride, B.k_codes, B.k_scales,
                                    v_ + (size_t) s0 * kv_stride, B.v_codes, B.v_scales,
                                    kv_stride, p0, step, st_);
                        s0 += step;
                    }
                }
            } else if (at) {
                store_q8_at(k_, B.k_codes, B.k_scales, kv_stride, at, n, mring, st_, kv_rs_);
                store_q8_at(v_, B.v_codes, B.v_scales, kv_stride, at, n, mring, st_, kv_rs_);
            } else {
                for (int s0 = 0; s0 < n; ) {
                    const int p0 = (int) ((pos + s0) & (mring - 1));
                    const int step = std::min(n - s0, mring - p0);
                    store_q8(k_ + (size_t) s0 * kv_stride, B.k_codes, B.k_scales, kv_stride, p0, step, st_, kv_rs_);
                    store_q8(v_ + (size_t) s0 * kv_stride, B.v_codes, B.v_scales, kv_stride, p0, step, st_, kv_rs_);
                    s0 += step;
                }
            }
            if (!recording_) {
                if (pos < prefetched_m_) prefetched_il_ = -1;
                if (pos + n > mring) B.ring_wrapped = true;
            }
            return;
        }
        if (!hot_ring_direct(B, pos, n)) {
            store_ring(B, pos, n, k_, v_);
            return;
        }
        if (pos < prefetched_m_) prefetched_il_ = -1;
    }
    const int kv_stride = n_kv_ * head_dim_;
    if (is_rk4v4()) {
        if (at) {
            store_rk4v4_at(k_, B.k_codes, B.k_scales, v_, B.v_codes, B.v_scales, kv_stride, at, n, 0, st_);
        } else {
            store_rk4v4(k_, B.k_codes, B.k_scales, v_, B.v_codes, B.v_scales, kv_stride, pos, n, st_);
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = kv_stride / 32;
        if (at) {
            store_q4_at(k_, B.k_q4, kv_stride, at, n, 0, st_);
            store_q4_at(v_, B.v_q4, kv_stride, at, n, 0, st_);
            dequant_q4_to_q8(B.k_q4, B.k_codes, B.k_scales, kv_stride, n, st_, at);
            dequant_q4_to_q8(B.v_q4, B.v_codes, B.v_scales, kv_stride, n, st_, at);
        } else {
            store_q4(k_, B.k_q4, kv_stride, pos, n, st_);
            store_q4(v_, B.v_q4, kv_stride, pos, n, st_);
            dequant_q4_to_q8(B.k_q4 + (size_t) pos * nb, B.k_codes + (size_t) pos * kv_stride,
                             B.k_scales + (size_t) pos * nb, kv_stride, n, st_);
            dequant_q4_to_q8(B.v_q4 + (size_t) pos * nb, B.v_codes + (size_t) pos * kv_stride,
                             B.v_scales + (size_t) pos * nb, kv_stride, n, st_);
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        if (at) {
            store_q8_at(k_, B.k_codes, B.k_scales, kv_stride, at, n, 0, st_, kv_rs_);
            store_q8_at(v_, B.v_codes, B.v_scales, kv_stride, at, n, 0, st_, kv_rs_);
        } else {
            store_q8(k_, B.k_codes, B.k_scales, kv_stride, pos, n, st_, kv_rs_);
            store_q8(v_, B.v_codes, B.v_scales, kv_stride, pos, n, st_, kv_rs_);
        }
    } else if (at) {
        store_f16_at(k_, B.keys, kv_stride, at, n, 0, st_);
        store_f16_at(v_, B.vals, kv_stride, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys, kv_stride, pos, n, st_);
        store_f16(v_, B.vals, kv_stride, pos, n, st_);
    }
}

bool Qwen4::hot_ring_direct(const Block& B, int64_t pos, int n) const {
    const int ring = kv_ring();
    return decode_graph_sm75() && ring > 0 && !rows_of_ && !B.ring_wrapped &&
           (opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kRk4v4 || opt_.kv_format == KvFmt::kFp16) &&
           pos + n <= ring;
}

bool Qwen4::uva_qsa_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    return false;
#else
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_UVA_QSA");
        return !(v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N'));
    }();
    return enabled;
#endif
}

bool Qwen4::uva_qsa_direct(const Block& B) const {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    (void) B;
    return false;
#else
    const int ring = kv_ring();
    return uva_qsa_enabled() && decode_graph_sm75() && ring > 0 && (ring & (ring - 1)) == 0 &&
           !rows_of_ && !basinkv_on() &&
           (opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kRk4v4) &&
           B.idx_block > 0 && ring > qsa_dense_limit(B.idx_block) &&
           B.d_h_k_codes && B.d_h_k_scales && B.d_h_v_codes && B.d_h_v_scales;
#endif
}

int Qwen4::mtp_kv_window() {
    static const int win = [] {
        const char* v = std::getenv("STRATA_MTP_KV_WINDOW");
        if (v && v[0] != '\0') {
            const int n = std::atoi(v);
            return n > 0 ? n : 0;
        }
        return 8192;
    }();
    return win;
}

int Qwen4::mtp_kv_ring() const {
    const int ring = kv_ring();
    if (ring <= 0) return 0;
    const int win = mtp_kv_window();
    if (win <= 0 || (ring & (ring - 1)) != 0) return ring;
    int p = 1;
    while (p < win && p < ring) p <<= 1;
    return std::min(ring, p);
}

int Qwen4::layer_kv_ring(int il) const {
    if (il >= 0 && il < (int) blocks_.size() && mtp_ring_window_active(blocks_[(size_t) il]))
        return mtp_kv_ring();
    return kv_ring();
}

int Qwen4::block_kv_ring(const Block& B) const {
    return mtp_ring_window_active(B) ? mtp_kv_ring() : kv_ring();
}

bool Qwen4::is_mtp_block(const Block& B) const {
    return (int) blocks_.size() > n_layer_ && &B == &blocks_[(size_t) n_layer_];
}

bool Qwen4::mtp_ring_window_active(const Block& B) const {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    (void) B;
    return false;
#else
    const int ring = kv_ring();
    const int win = mtp_kv_window();
    return is_mtp_block(B) && win > 0 && ring > 0 && (ring & (ring - 1)) == 0 &&
           !rows_of_ && !basinkv_on() &&
           (opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kRk4v4) &&
           decode_graph_sm75() && fdec_int8tc_available();
#endif
}

void Qwen4::flush_block_to_host(Block& B, int64_t upto) {
    const int ring = kv_ring();
    if (ring <= 0 || B.gdn || uva_qsa_direct(B) || mtp_ring_window_active(B)) return;
    const int64_t limit = std::min<int64_t>(upto, ring);
    if (B.h_kv_synced >= limit) return;
    const int64_t r0 = B.h_kv_synced;
    const int64_t m = limit - r0;
    const int kv_stride = n_kv_ * head_dim_;
    if ((opt_.kv_format == KvFmt::kQ8_0 || is_rk4v4()) && B.k_codes && B.h_k_codes) {
        const bool rk4 = is_rk4v4();
        const size_t k_crow = rk4 ? (size_t) (kv_stride / 2) : (size_t) kv_stride;
        const size_t k_srow = rk4 ? (size_t) (kv_stride / 64) * sizeof(uint16_t)
                                  : (size_t) (kv_stride / 32) * sizeof(uint16_t);
        const size_t v_crow = rk4 ? (size_t) (kv_stride / 2) : (size_t) kv_stride;
        const size_t v_srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * k_crow,
                           (const uint8_t*) B.k_codes + (size_t) r0 * k_crow, (size_t) m * k_crow,
                           cudaMemcpyDeviceToHost, cs(st_)), "kv lazy flush k_codes");
        ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * k_srow,
                           (const uint8_t*) B.k_scales + (size_t) r0 * k_srow, (size_t) m * k_srow,
                           cudaMemcpyDeviceToHost, cs(st_)), "kv lazy flush k_scales");
        ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * v_crow,
                           (const uint8_t*) B.v_codes + (size_t) r0 * v_crow, (size_t) m * v_crow,
                           cudaMemcpyDeviceToHost, cs(st_)), "kv lazy flush v_codes");
        ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * v_srow,
                           (const uint8_t*) B.v_scales + (size_t) r0 * v_srow, (size_t) m * v_srow,
                           cudaMemcpyDeviceToHost, cs(st_)), "kv lazy flush v_scales");
        if (kv_store_ev_) ck(cudaEventRecord((cudaEvent_t) kv_store_ev_, cs(st_)), "kv_store_ev");
    } else if (opt_.kv_format == KvFmt::kFp16 && B.keys && B.h_keys) {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                           (const uint8_t*) B.keys + (size_t) r0 * row, (size_t) m * row,
                           cudaMemcpyDeviceToHost, cs(st_)), "kv lazy flush keys");
        ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                           (const uint8_t*) B.vals + (size_t) r0 * row, (size_t) m * row,
                           cudaMemcpyDeviceToHost, cs(st_)), "kv lazy flush vals");
        if (kv_store_ev_) ck(cudaEventRecord((cudaEvent_t) kv_store_ev_, cs(st_)), "kv_store_ev");
    }
    B.h_kv_synced = limit;
}

void Qwen4::store_ring(Block& B, int64_t pos, int n, const float* ks, const float* vs) {
    const int ring = kv_ring();
    const int kv_stride = n_kv_ * head_dim_;
    if (pos < prefetched_m_) prefetched_il_ = -1;
    // Ensure any earlier hot-ring rows [0..min(pos, ring)) written via lazy VRAM path are mirrored before wrapping.
    if (B.h_kv_synced < std::min<int64_t>(pos, ring)) flush_block_to_host(B, std::min<int64_t>(pos, ring));
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min({ring, n - s0, q4_stage_srows_});
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            store_q4(kf, q4_stage_k_, kv_stride, 0, step, st_);
            store_q4(vf, q4_stage_v_, kv_stride, 0, step, st_);
            if (p0 + step <= ring) {
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, step, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, step, st_);
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, n1, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, n1, st_);
                dequant_q4_to_q8(q4_stage_k_ + (size_t) n1 * nb, B.k_codes, B.k_scales, kv_stride, n2, st_);
                dequant_q4_to_q8(q4_stage_v_ + (size_t) n1 * nb, B.v_codes, B.v_scales, kv_stride, n2, st_);
            }
            if (B.h_k_q4) {
                ck(cudaMemcpyAsync((uint8_t*) B.h_k_q4 + (size_t) r0 * q4_row, (const uint8_t*) q4_stage_k_,
                                   (size_t) step * q4_row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_q4");
                ck(cudaMemcpyAsync((uint8_t*) B.h_v_q4 + (size_t) r0 * q4_row, (const uint8_t*) q4_stage_v_,
                                   (size_t) step * q4_row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_q4");
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0 || is_rk4v4()) {
        const bool rk4 = is_rk4v4();
        const size_t k_crow = rk4 ? (size_t) (kv_stride / 2) : (size_t) kv_stride;
        const size_t k_srow = rk4 ? (size_t) (kv_stride / 64) * sizeof(uint16_t)
                                  : (size_t) (kv_stride / 32) * sizeof(uint16_t);
        const size_t v_crow = rk4 ? (size_t) (kv_stride / 2) : (size_t) kv_stride;
        const size_t v_srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                if (rk4) {
                    store_rk4v4(kf, B.k_codes, B.k_scales, vf, B.v_codes, B.v_scales, kv_stride, p0, step, st_);
                } else {
                    store_q8(kf, B.k_codes, B.k_scales, kv_stride, p0, step, st_);
                    store_q8(vf, B.v_codes, B.v_scales, kv_stride, p0, step, st_);
                }
                if (B.h_k_codes) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * k_crow,
                                       (const uint8_t*) B.k_codes + (size_t) p0 * k_crow, (size_t) step * k_crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * k_srow,
                                       (const uint8_t*) B.k_scales + (size_t) p0 * k_srow, (size_t) step * k_srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * v_crow,
                                       (const uint8_t*) B.v_codes + (size_t) p0 * v_crow, (size_t) step * v_crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * v_srow,
                                       (const uint8_t*) B.v_scales + (size_t) p0 * v_srow, (size_t) step * v_srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                if (rk4) {
                    store_rk4v4(kf, B.k_codes, B.k_scales, vf, B.v_codes, B.v_scales, kv_stride, p0, n1, st_);
                    store_rk4v4(kf + (size_t) n1 * kv_stride, B.k_codes, B.k_scales,
                                vf + (size_t) n1 * kv_stride, B.v_codes, B.v_scales, kv_stride, 0, n2, st_);
                } else {
                    store_q8(kf, B.k_codes, B.k_scales, kv_stride, p0, n1, st_);
                    store_q8(vf, B.v_codes, B.v_scales, kv_stride, p0, n1, st_);
                    store_q8(kf + (size_t) n1 * kv_stride, B.k_codes, B.k_scales, kv_stride, 0, n2, st_);
                    store_q8(vf + (size_t) n1 * kv_stride, B.v_codes, B.v_scales, kv_stride, 0, n2, st_);
                }
                if (B.h_k_codes) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * k_crow,
                                       (const uint8_t*) B.k_codes + (size_t) p0 * k_crow, (size_t) n1 * k_crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) (r0 + n1) * k_crow,
                                       (const uint8_t*) B.k_codes, (size_t) n2 * k_crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * k_srow,
                                       (const uint8_t*) B.k_scales + (size_t) p0 * k_srow, (size_t) n1 * k_srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) (r0 + n1) * k_srow,
                                       (const uint8_t*) B.k_scales, (size_t) n2 * k_srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * v_crow,
                                       (const uint8_t*) B.v_codes + (size_t) p0 * v_crow, (size_t) n1 * v_crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) (r0 + n1) * v_crow,
                                       (const uint8_t*) B.v_codes, (size_t) n2 * v_crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * v_srow,
                                       (const uint8_t*) B.v_scales + (size_t) p0 * v_srow, (size_t) n1 * v_srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) (r0 + n1) * v_srow,
                                       (const uint8_t*) B.v_scales, (size_t) n2 * v_srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales 2");
                }
            }
        }
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                store_f16(kf, B.keys, kv_stride, p0, step, st_);
                store_f16(vf, B.vals, kv_stride, p0, step, st_);
                if (B.h_keys) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                       (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) step * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                       (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) step * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                store_f16(kf, B.keys, kv_stride, p0, n1, st_);
                store_f16(vf, B.vals, kv_stride, p0, n1, st_);
                store_f16(kf + (size_t) n1 * kv_stride, B.keys, kv_stride, 0, n2, st_);
                store_f16(vf + (size_t) n1 * kv_stride, B.vals, kv_stride, 0, n2, st_);
                if (B.h_keys) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                       (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) n1 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) (r0 + n1) * row,
                                       (const uint8_t*) B.keys, (size_t) n2 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                       (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) n1 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) (r0 + n1) * row,
                                       (const uint8_t*) B.vals, (size_t) n2 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 2");
                }
            }
        }
    }
    if (kv_store_ev_) ck(cudaEventRecord((cudaEvent_t) kv_store_ev_, cs(st_)), "kv_store_ev");
    if (pos + n > ring) B.ring_wrapped = true;
    if (pos <= B.h_kv_synced) B.h_kv_synced = std::max(B.h_kv_synced, pos + n);
}

void Qwen4::start_kv_stage_dma(const Block& B, int buf, int64_t row0, int m, bool wait_store) {
    if (m <= 0) return;
    if (wait_store && kv_store_ev_) ck(cudaStreamWaitEvent(cs(kv_stream_), (cudaEvent_t) kv_store_ev_, 0), "wait kv store");
    ck(cudaStreamWaitEvent(cs(kv_stream_), (cudaEvent_t) kv_use_ev_[buf], 0), "wait kv stage free");
    KvStage& S = kv_stage_[buf];
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        ck(cudaMemcpyAsync(S.k_q4, (const uint8_t*) B.h_k_q4 + (size_t) row0 * q4_row, (size_t) m * q4_row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_q4");
        ck(cudaMemcpyAsync(S.v_q4, (const uint8_t*) B.h_v_q4 + (size_t) row0 * q4_row, (size_t) m * q4_row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_q4");
    } else if (opt_.kv_format == KvFmt::kQ8_0 || is_rk4v4()) {
        const bool rk4 = is_rk4v4();
        const size_t k_crow = rk4 ? (size_t) n_kv_ * (head_dim_ / 2) : (size_t) n_kv_ * head_dim_;
        const size_t k_srow = rk4 ? (size_t) n_kv_ * (head_dim_ / 64) * sizeof(uint16_t)
                                  : (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t v_crow = rk4 ? (size_t) n_kv_ * (head_dim_ / 2) : (size_t) n_kv_ * head_dim_;
        const size_t v_srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        ck(cudaMemcpyAsync(S.k_codes, (const uint8_t*) B.h_k_codes + (size_t) row0 * k_crow, (size_t) m * k_crow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_codes");
        ck(cudaMemcpyAsync(S.k_scales, (const uint8_t*) B.h_k_scales + (size_t) row0 * k_srow, (size_t) m * k_srow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_scales");
        ck(cudaMemcpyAsync(S.v_codes, (const uint8_t*) B.h_v_codes + (size_t) row0 * v_crow, (size_t) m * v_crow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_codes");
        ck(cudaMemcpyAsync(S.v_scales, (const uint8_t*) B.h_v_scales + (size_t) row0 * v_srow, (size_t) m * v_srow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_scales");
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        ck(cudaMemcpyAsync(S.keys, (const uint8_t*) B.h_keys + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage keys");
        ck(cudaMemcpyAsync(S.vals, (const uint8_t*) B.h_vals + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage vals");
    }
    ck(cudaEventRecord((cudaEvent_t) kv_ev_[buf], cs(kv_stream_)), "kv stage ready");
}

void Qwen4::prefetch_layer(int il, int n) {
    const int ring = kv_ring();
    if (ring <= 0 || rows_of_ || recording_ || shared_ahead_) return;
    const Block& B = blocks_[(size_t) il];
    if (!B.gdn || B.next_attn < 0 || pos_ + n <= ring) return;
    // Only prefetch linear cold chunks when the target attention layer will take the dense path.
    const Block& NB = blocks_[(size_t) B.next_attn];
    if (NB.idx_block > 0 && pos_ + n > qsa_dense_limit(NB.idx_block)) return;
    const int64_t cold = pos_ + n - ring;
    const int m0 = (int) std::min<int64_t>(cold, kv_stage_rows());
    if (prefetched_il_ == B.next_attn && prefetched_m_ == m0) return;
    if (m0 <= pos_) {
        start_kv_stage_dma(NB, 0, 0, m0, false);
        prefetched_il_ = B.next_attn;
        prefetched_m_ = m0;
    }
}

void Qwen4::attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                       bool whole, float* out, float* ml_out, bool fd) {
    if (is_rk4v4() && kq8.codes != nullptr && vq8.codes != nullptr) {
        if (n >= kStageRows) {
            if (!fattn_rk4v4_dense_sm75(q, kq8, vq8, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                        st_, whole, ml_out, 0))
                throw std::runtime_error("qwen4: fattn_rk4v4_dense_sm75 failed in attn_piece");
            return;
        }
        if (!fdec_rk4v4_int8tc_sm75(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                    score_, score_floats_, st_, whole, ml_out, 0))
            throw std::runtime_error("qwen4: fdec_rk4v4_int8tc_sm75 failed in attn_piece");
        return;
    }
    const bool q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (n >= kStageRows) {
        if (q8 && fattn_q8_dense_sm75(q, kq8, vq8, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                      st_, whole, ml_out, 0))
            return;
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q, kc, vc, pos, n, score_, score_floats_, awork_, out, head_dim_, n_head_, n_kv_,
                     attn_scale_, st_, 0, 0, whole, kq8, vq8, kw, vw, q8 ? work_halves_ : 0, nullptr, ml_out);
        return;
    }
    if (!(q8 && fdec_q8_int8tc_sm75(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                    score_, score_floats_, st_, whole, ml_out, 0)) &&
        !(fd && (q8 ? fdec_q8(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                              score_floats_, st_, whole, ml_out)
                    : fdec_f16(q, kc, vc, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                               score_floats_, st_, whole, ml_out))))
        attend(q, kc, vc, pos, n, score_, chunk_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, whole,
               nullptr, 0, score_floats_, kq8, vq8, nullptr, score_floats_, ml_out);
}

void Qwen4::attn_stream_dense(Block& B, int il, int64_t pos, int n, const float* q, float* out) {
    const int ring = kv_ring();
    const bool rk4 = is_rk4v4();
    const bool q8 = codes_read();
    const bool fd = fdec_ && pos >= fdec_from_;
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    const size_t k_cs = rk4 ? (kv_stride / 2) : kv_stride;
    const size_t k_ss = rk4 ? (kv_stride / 64) : (kv_stride / 32);
    const size_t v_cs = rk4 ? (kv_stride / 2) : kv_stride;
    const size_t v_ss = kv_stride / 32;
    if (pos + n <= ring) {
        const Kvq8 kq8{B.k_codes, B.k_scales, k_cs, k_ss}, vq8{B.v_codes, B.v_scales, v_cs, v_ss};
        if (rk4) {
            if (n >= kStageRows) {
                if (!fattn_rk4v4_dense_sm75(q, kq8, vq8, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                            st_, false, nullptr, 0))
                    throw std::runtime_error("qwen4: fattn_rk4v4_dense_sm75 failed in attn_stream_dense");
            } else {
                if (!fdec_rk4v4_int8tc_sm75(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_,
                                            attn_scale_, score_, score_floats_, st_, false, nullptr, 0))
                    throw std::runtime_error("qwen4: fdec_rk4v4_int8tc_sm75 failed in attn_stream_dense");
            }
            return;
        }
        if (n >= kStageRows) {
            uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
            if (!(q8 && fattn_q8_dense_sm75(q, kq8, vq8, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                            st_, false, nullptr, 0)) &&
                !(fattn_ && (q8 ? fattn_q8(q, kq8, vq8, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                           score_floats_, st_)
                                : fattn_f16(q, B.keys, B.vals, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                            score_, score_floats_, st_))))
                attend_batch(blas_, q, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, score_floats_,
                             awork_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                             q8 ? kq8 : Kvq8{}, q8 ? vq8 : Kvq8{}, kw, vw, q8 ? work_halves_ : 0);
        } else if (!(q8 && fdec_q8_int8tc_sm75(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_,
                                               attn_scale_, score_, score_floats_, st_, false, nullptr, 0)) &&
                   !(fd && (q8 ? fdec_q8(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                         score_, score_floats_, st_)
                               : fdec_f16(q, B.keys, B.vals, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_,
                                          attn_scale_, score_, score_floats_, st_)))) {
            attend(q, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, chunk_, out, head_dim_, n_head_,
                   n_kv_, attn_scale_, st_, 0, 0, false, nullptr, 0, score_floats_,
                   q8 ? kq8 : Kvq8{}, q8 ? vq8 : Kvq8{});
        }
        return;
    }

    const int64_t total = pos + n;
    const int64_t cold = total - ring;
    const int stage_rows = kv_stage_rows();
    const size_t hq = (size_t) n_head_ * head_dim_;
    const bool codes_any = q8 || rk4;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;

    const auto eval_piece = [&](const uint16_t* kc, const uint16_t* vc, Kvq8 kp, Kvq8 vp, int64_t r0, int m,
                                bool first_piece) {
        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            attn_piece(q_sub, kc, vc, kp, vp, (pos + t0) - r0, n_causal, false, dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, kc, vc, kp, vp, (int64_t) m - n_full, n_full, true, dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    };

    const int m0 = (int) std::min<int64_t>(cold, stage_rows);
    const bool have_prefetch = prefetched_il_ == il && prefetched_m_ == m0 && m0 <= pos && !shared_ahead_;
    prefetched_il_ = -1;
    if (!have_prefetch) start_kv_stage_dma(B, 0, 0, m0, m0 > pos || shared_ahead_);
    for (int64_t c0 = 0, step = 0, step_idx = 0; c0 < cold; c0 += step, ++step_idx) {
        const int buf = (int) (step_idx & 1);
        step = std::min<int64_t>(cold - c0, stage_rows);
        if (c0 + step < cold) {
            const int64_t next_c0 = c0 + step;
            const int next_m = (int) std::min<int64_t>(cold - next_c0, stage_rows);
            start_kv_stage_dma(B, buf ^ 1, next_c0, next_m, next_c0 + next_m > pos || shared_ahead_);
        }
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_[buf], 0), "wait kv stage");
        const KvStage& S = kv_stage_[buf];
        if (opt_.kv_format == KvFmt::kQ4_0) {
            dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, (int) kv_stride, (int) step, st_);
            dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, (int) kv_stride, (int) step, st_);
        }
        eval_piece(codes_any ? nullptr : S.keys, codes_any ? nullptr : S.vals,
                   codes_any ? Kvq8{S.k_codes, S.k_scales, k_cs, k_ss} : Kvq8{},
                   codes_any ? Kvq8{S.v_codes, S.v_scales, v_cs, v_ss} : Kvq8{}, c0, (int) step, c0 == 0);
        ck(cudaEventRecord((cudaEvent_t) kv_use_ev_[buf], cs(st_)), "kv stage used");
    }

    const int p0 = (int) (cold % ring);
    const int m1 = ring - p0;
    const int m2 = p0;
    eval_piece(codes_any ? nullptr : B.keys + (size_t) p0 * kv_stride,
               codes_any ? nullptr : B.vals + (size_t) p0 * kv_stride,
               codes_any ? Kvq8{B.k_codes + (size_t) p0 * k_cs, B.k_scales + (size_t) p0 * k_ss, k_cs, k_ss} : Kvq8{},
               codes_any ? Kvq8{B.v_codes + (size_t) p0 * v_cs, B.v_scales + (size_t) p0 * v_ss, v_cs, v_ss} : Kvq8{},
               cold, m1, false);
    if (m2 > 0)
        eval_piece(codes_any ? nullptr : B.keys, codes_any ? nullptr : B.vals,
                   codes_any ? Kvq8{B.k_codes, B.k_scales, k_cs, k_ss} : Kvq8{},
                   codes_any ? Kvq8{B.v_codes, B.v_scales, v_cs, v_ss} : Kvq8{},
                   cold + m1, m2, false);
}

// --kv-resident + QSA sparse: gather only the <= 2051 selected rows per token from pinned host RAM into kv_stage_[0].
void Qwen4::attn_stream_qsa(Block& B, int il, int64_t pos, int n, const float* q, float* out,
                            const float* idx_q, const void* idx_pool) {
    const int ring = kv_ring();
    const bool rk4 = is_rk4v4();
    const bool q8 = codes_read();
    const int top_blocks = qsa_top_blocks(B.idx_block);
    const int max_blocks = (int) ((pos + n) / B.idx_block);
    const size_t score_elems = score_f16_ ? (score_floats_ * 2) : score_floats_;
    const int raw_q_chunk = std::max(1, std::min(n, (int) (score_elems / std::max(1, max_blocks))));
    const int q_chunk = (raw_q_chunk >= 32) ? (raw_q_chunk & ~31) : raw_q_chunk;
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    const size_t k_crow = rk4 ? (kv_stride / 2) : kv_stride;
    const size_t k_srow = rk4 ? (size_t) n_kv_ * (head_dim_ / 64) * sizeof(uint16_t)
                              : (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t v_crow = rk4 ? (kv_stride / 2) : kv_stride;
    const size_t v_srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t f16_row = kv_stride * sizeof(uint16_t);
    const float* iq_base = idx_q ? idx_q : idx_q_;
    const void* pool_base = idx_pool ? idx_pool : B.idx_pool;
    const size_t n_pool_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
    const uint16_t* pool_s_base = idx_pool_i8_
        ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(pool_base) + n_pool_blocks * (size_t) idx_dim_)
        : nullptr;

    for (int off = 0; off < n; off += q_chunk) {
        const int m = std::min(q_chunk, n - off);
        const float* iq_off = iq_base + (size_t) off * (size_t) idx_heads_ * (size_t) idx_dim_;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (score_f16_) {
            auto* sc16 = reinterpret_cast<uint16_t*>(score_);
            if (idx_pool_i8_) {
                q4_qsa_score_i8_f16out(iq_off, static_cast<const int8_t*>(pool_base), pool_s_base,
                                       sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
            } else if (idx_pool_f16_) {
                q4_qsa_score_f16_f16out(iq_off, (const uint16_t*) pool_base,
                                        sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
            } else {
                q4_qsa_score_f16out(iq_off, (const float*) pool_base,
                                    sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
            }
            q4_qsa_topk_f16(sc16, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            top_blocks, B.idx_block, pos + off, m, st_, nullptr);
        } else if (idx_pool_i8_) {
            q4_qsa_score_i8(iq_off, static_cast<const int8_t*>(pool_base), pool_s_base,
                            score_, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        top_blocks, B.idx_block, pos + off, m, st_, nullptr);
        } else if (idx_pool_f16_) {
            q4_qsa_score_f16(iq_off, (const uint16_t*) pool_base,
                             score_, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        top_blocks, B.idx_block, pos + off, m, st_, nullptr);
        } else
#endif
        {
            q4_qsa_score(iq_off, (const float*) pool_base,
                         score_, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        top_blocks, B.idx_block, pos + off, m, st_, nullptr);
        }
        // If all rows of this sub-batch still fit in VRAM ring without wrapping, attend directly from VRAM.
        if (pos + off + m <= ring) {
            static const bool qsa_pa = [] { const char* v = std::getenv("STRATA_POLY_QSA_PA"); return v != nullptr && std::atoi(v) != 0; }();   // default 0 = upstream a5063 G=8
            if (qsa_pa && q8 && qsa_pa_k_ && pos + off + m <= qsa_pa_cells_) {
                const int active = (int) (pos + off + m);
                const int cur_start = (int) (pos + off);
                const int dq_start = (qsa_pa_valid_il_ == il && qsa_pa_valid_hi_ == cur_start && active > qsa_pa_valid_hi_) ? qsa_pa_valid_hi_ : 0;
                q4_qsa_pa_dequant(B.k_codes, B.k_scales, qsa_pa_k_, n_kv_, head_dim_, active, st_, dq_start);
                q4_qsa_pa_dequant(B.v_codes, B.v_scales, qsa_pa_v_, n_kv_, head_dim_, active, st_, dq_start);
                qsa_pa_valid_il_ = il;
                qsa_pa_valid_hi_ = active;
                q4_qsa_pa_steps(qsa_sel_count_, qsa_pa_steps_, m, st_);
                strata::kernels::QsaShapes shp;
                shp.n_head = n_head_; shp.n_head_kv = n_kv_; shp.head_dim = head_dim_; shp.n_rot = n_rot_;
                shp.idx_n_head = idx_heads_; shp.idx_dim = idx_dim_; shp.idx_block = B.idx_block; shp.idx_top_k = idx_top_k_; shp.page_size = 1;
                strata::kernels::QsaAttnPools pl; pl.k_pool = qsa_pa_k_; pl.v_pool = qsa_pa_v_; pl.page_table = qsa_pa_page_;
                if (strata::kernels::qsa_prompt_attn_batch(q + (size_t) off * hq, pl, qsa_sel_ids_, qsa_pa_steps_,
                                                          qsa_sel_cap_, shp, out + (size_t) off * hq, m, st_)) {
                    continue;
                }
            }
            const Kvq8 kq_vram = rk4 ? Kvq8{B.k_codes, B.k_scales, k_crow, k_srow / sizeof(uint16_t)}
                                     : (q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{});
            const Kvq8 vq_vram = rk4 ? Kvq8{B.v_codes, B.v_scales, v_crow, v_srow / sizeof(uint16_t)}
                                     : (q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{});
            q4_qsa_attend(q + (size_t) off * hq, (q8 || rk4) ? nullptr : B.keys, (q8 || rk4) ? nullptr : B.vals,
                          kq_vram, vq_vram,
                          qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, out + (size_t) off * hq,
                          score_, score_floats_, head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_,
                          0, nullptr, 16, nullptr, nullptr, nullptr, rk4);
            continue;
        }
        ck(cudaMemcpyAsync(h_sel_ids_, qsa_sel_ids_, (size_t) m * (size_t) qsa_sel_cap_ * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "qsa sel_ids d2h");
        ck(cudaMemcpyAsync(h_sel_count_, qsa_sel_count_, (size_t) m * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "qsa sel_count d2h");
        ck(cudaStreamSynchronize(cs(st_)), "qsa stream gather sync");
        KvStage& S = kv_stage_[0];
        for (int t = 0; t < m; ++t) {
            const int cnt = h_sel_count_[t];
            const int32_t* ids = h_sel_ids_ + (size_t) t * (size_t) qsa_sel_cap_;
            if (opt_.kv_format == KvFmt::kQ4_0) {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * q4_row, (const uint8_t*) B.h_k_q4 + c * q4_row, q4_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * q4_row, (const uint8_t*) B.h_v_q4 + c * q4_row, q4_row);
                }
                ck(cudaMemcpyAsync(S.k_q4, h_qsa_k_, (size_t) cnt * q4_row, cudaMemcpyHostToDevice, cs(st_)), "qsa k_q4");
                ck(cudaMemcpyAsync(S.v_q4, h_qsa_v_, (size_t) cnt * q4_row, cudaMemcpyHostToDevice, cs(st_)), "qsa v_q4");
                dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, (int) kv_stride, cnt, st_);
                dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, (int) kv_stride, cnt, st_);
            } else if (opt_.kv_format == KvFmt::kQ8_0 || rk4) {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * k_crow, (const uint8_t*) B.h_k_codes + c * k_crow, k_crow);
                    std::memcpy((uint8_t*) h_qsa_ks_ + (size_t) j * k_srow, (const uint8_t*) B.h_k_scales + c * k_srow, k_srow);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * v_crow, (const uint8_t*) B.h_v_codes + c * v_crow, v_crow);
                    std::memcpy((uint8_t*) h_qsa_vs_ + (size_t) j * v_srow, (const uint8_t*) B.h_v_scales + c * v_srow, v_srow);
                }
                ck(cudaMemcpyAsync(S.k_codes, h_qsa_k_, (size_t) cnt * k_crow, cudaMemcpyHostToDevice, cs(st_)), "qsa kc");
                ck(cudaMemcpyAsync(S.k_scales, h_qsa_ks_, (size_t) cnt * k_srow, cudaMemcpyHostToDevice, cs(st_)), "qsa ks");
                ck(cudaMemcpyAsync(S.v_codes, h_qsa_v_, (size_t) cnt * v_crow, cudaMemcpyHostToDevice, cs(st_)), "qsa vc");
                ck(cudaMemcpyAsync(S.v_scales, h_qsa_vs_, (size_t) cnt * v_srow, cudaMemcpyHostToDevice, cs(st_)), "qsa vs");
            } else {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * f16_row, (const uint8_t*) B.h_keys + c * f16_row, f16_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * f16_row, (const uint8_t*) B.h_vals + c * f16_row, f16_row);
                }
                ck(cudaMemcpyAsync(S.keys, h_qsa_k_, (size_t) cnt * f16_row, cudaMemcpyHostToDevice, cs(st_)), "qsa k16");
                ck(cudaMemcpyAsync(S.vals, h_qsa_v_, (size_t) cnt * f16_row, cudaMemcpyHostToDevice, cs(st_)), "qsa v16");
            }
            // Attend over contiguous rows [0..cnt) using dense INT8-TC Flash-Decode or attend() for this 1 token!
            if (rk4) {
                if (!fdec_rk4v4_int8tc_sm75(q + (size_t) (off + t) * hq,
                                            Kvq8{S.k_codes, S.k_scales, k_crow, k_srow / sizeof(uint16_t)},
                                            Kvq8{S.v_codes, S.v_scales, v_crow, v_srow / sizeof(uint16_t)},
                                            cnt - 1, 1, nullptr, 0,
                                            out + (size_t) (off + t) * hq, head_dim_, n_head_, n_kv_, attn_scale_,
                                            score_, score_floats_, st_, false, nullptr, 0))
                    throw std::runtime_error("qwen4: fdec_rk4v4_int8tc_sm75 failed in attn_stream_qsa");
            } else if (!(q8 && fdec_q8_int8tc_sm75(q + (size_t) (off + t) * hq, Kvq8{S.k_codes, S.k_scales},
                                            Kvq8{S.v_codes, S.v_scales}, cnt - 1, 1, nullptr, 0,
                                            out + (size_t) (off + t) * hq, head_dim_, n_head_, n_kv_, attn_scale_,
                                            score_, score_floats_, st_, false, nullptr, 0))) {
                attend(q + (size_t) (off + t) * hq, q8 ? nullptr : S.keys, q8 ? nullptr : S.vals, cnt - 1, 1,
                       score_, 1, out + (size_t) (off + t) * hq, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                       0, 0, false, nullptr, 0, score_floats_,
                       q8 ? Kvq8{S.k_codes, S.k_scales} : Kvq8{}, q8 ? Kvq8{S.v_codes, S.v_scales} : Kvq8{});
            }
            ck(cudaStreamSynchronize(cs(st_)), "qsa token sync");
        }
    }
}

void Qwen4::attn_run_stream(Block& B, int il, int64_t pos, int n) {
    if (recording_) throw std::logic_error("a streamed attention layer is not recorded");
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    if (B.idx_block > 0) {
        lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        idx_store_pool(B, pos, n);
    }
    // Batch q/k/v of one layer into one native_mmvq_many launch (each matrix keeps its own call's bits).
    bool qkv_done = false;
    {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        qkv_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (!qkv_done) lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, nullptr);
    if (is_rk4v4()) q_fwht256_inplace(q_, n, n_head_, st_);
    attn_store(B, pos, n, qkv_done);
    if (B.idx_block > 0 && pos + n > qsa_dense_limit(B.idx_block)) {
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);
        attn_stream_qsa(B, il, pos, n, q_, att_);
    } else {
        attn_stream_dense(B, il, pos, n, q_, att_);
    }
#if !defined(STRATA_GPU_METAL)
    const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                      !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                      ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else if ((pf_m10_fp16tc_mask() & 4) && !recording_ && (head_dim_ % 4 == 0) &&
               can_fp16tc_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_) {
        size_t att_f16_off = 0;
        if (void* const af16 = xh_f16_buf((size_t) n * (size_t) B.wo.n_in * 2u,
                                          (size_t) B.wo.n_out * (size_t) B.wo.n_in * 2u, &att_f16_off)) {
            q4_mul_sigmoid_f16(att_, qg_, af16, head_dim_, n_head_, n, opt_.dump, st_);
            xh_f16_x_ = att_;
            xh_f16_n_ = n;
            xh_f16_k_ = B.wo.n_in;
            xh_f16_off_ = att_f16_off;
            lin(B.wo, att_, ao_, n);
        } else {
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
            lin(B.wo, att_, ao_, n);
        }
    } else if ((pf_m8_opt_mask() & 2) && !recording_ && (head_dim_ % 32 == 0) &&
               can_i8m_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_ && mqx_ &&
               Mmq::q8_bytes(n, B.wo.n_in) <= mqx_bytes_) {
        q4_mul_sigmoid_i8m(att_, qg_, mqx_, head_dim_, n_head_, n, opt_.dump, st_);
        lin_i8m(B.wo, att_, ao_, n, mqx_);
    } else
#endif
    {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

static bool w68j_per_layer_graph_defer() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_W68_GRAPH_DEFER");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    return on;
}

bool Qwen4::head_graph_ok(int il, int n) const {
    if (!layers_[(size_t) il].fixed || n <= 0 || in_read_ || rows_of_ || halves_ ||
        r_is_bf16_ || gr_deferred_moe_persistent_ || deferred_fo_add_ != nullptr || df2_row_off_ != 0)
        return false;
    const Block& B = blocks_[(size_t) il];
    if (B.has_ple) return false; // preserve ev_ple_ async wait on the single PLE layer
    // SHALE_Q38_WAVE68J4_GDN_ONLY_EXACT: restrict per-layer head+route graphs strictly to the 35 pure
    // stateless GDN layers with indirect ping-pong bank (d_gdn_bank_). QSA layers transition across the
    // kv_ring=8192 boundary mid-decode (triggering room_key + B.ring_wrapped + dec_cold_cache shifts);
    // keeping all 12 QSA layers un-graphed guarantees 100% bit-exact 8K->512K & Vision behavior!
    if (!B.gdn) return false;
    return gdn_pp_active_ && B.gdn_idx >= 0 && d_gdn_bank_ != nullptr && n <= gdn_pp_max_win_;
}

void Qwen4::on_head_graph_replay(int il, int n) {
    gr_deferred_write_ = false;
    Block& B = blocks_[(size_t) il];
    if (!B.gdn && kv_ring() > 0 && uva_qsa_direct(B)) {
        if (pos_ < prefetched_m_) prefetched_il_ = -1;
        if (pos_ <= B.h_kv_synced) B.h_kv_synced = std::max(B.h_kv_synced, pos_ + n);
        if (pos_ + n > kv_ring()) B.ring_wrapped = true;
    }
}

bool Qwen4::defer_tail_skip_graph(int, int) const {
    // SHALE_Q38_WAVE68J2_GDN_EXACT: never capture L.tail in per-layer graph mode!
    // layer_tail() consumes dynamic host pointer deferred_fo_add_ (CPU MoE output) and df2_row_off_
    // on DFlash2 tap layers (5,15,25,35,45) + layers 0 & 47; un-graphed tail costs only ~0.06 ms/rd.
    return opt_.graphs && !whole_rec_;
}

int Qwen4::head_key(int il, int n) const {
    const int def_bit = gr_deferred_write_ ? 4 : 0;
    const int df2_bit = (df2_ && df2_active_) ? 8 : 0;
    if (blocks_[(size_t) il].gdn) {
        int base = 0;
        if (gdn_pp_active_) {
            const int is_win = (windowed_ && n > 1 && n <= gdn_pp_max_win_) ? 2 : 0;
            base = ((q4_d4_v05_mask() & 1) && d_gdn_bank_ != nullptr) ? is_win : (is_win | gdn_active_bank_);
        }
        return (base | def_bit | df2_bit) | ((tree_fs_ > 0 && tree_fs_ < n) ? ((tree_fs_ & 7) << 4) : 0);
    }
    if (basinkv_on() && basinkv_) {
        return ((pos_ < basinkv_->resident_tokens() ? room_key(n) : 30) << 2) | (gr_deferred_write_ ? 1 : 0) | ((df2_ && df2_active_) ? 2 : 0);
    }
    return (room_key(n) << 2) | (gr_deferred_write_ ? 1 : 0) | ((df2_ && df2_active_) ? 2 : 0);
}

void Qwen4::on_keep_truncate(int64_t new_pos, int, int) {
    const int ring = kv_ring();
    if (ring > 0) {
        bool need_restore = false;
        for (Block& B : blocks_) {
            if (!B.gdn) {
                if (uva_qsa_direct(B)) B.h_kv_synced = std::max(B.h_kv_synced, new_pos);
                if (B.ring_wrapped && new_pos < ring && !mtp_ring_window_active(B)) need_restore = true;
            }
        }
        if (need_restore) sync_hot_ring(new_pos);
        for (Block& B : blocks_) {
            if (!B.gdn) B.h_kv_synced = std::min(B.h_kv_synced, new_pos);
        }
    }
    if (!basinkv_) return;
    for (int il = 0; il < n_layer_; ++il) {
        if (runs(il) && blocks_[(size_t) il].basin_layer >= 0)
            basinkv_->truncate_layer(blocks_[(size_t) il].basin_layer, (int32_t) new_pos, st_);
    }
}

void Qwen4::on_after_keep(int64_t new_pos) {
    const int ring = kv_ring();
    if (ring > 0) {
        for (Block& B : blocks_) {
            if (!B.gdn) {
                if (uva_qsa_direct(B)) {
                    B.h_kv_synced = new_pos;
                    if (new_pos > ring) B.ring_wrapped = true;
                } else if (mtp_ring_window_active(B)) {
                    if (new_pos > block_kv_ring(B)) B.ring_wrapped = true;
                } else {
                    B.h_kv_synced = std::min(B.h_kv_synced, new_pos);
                }
            }
        }
    }
    if (!basinkv_ || !draft_ || (int) blocks_.size() <= n_layer_) return;
    const int bl = blocks_[(size_t) n_layer_].basin_layer;
    if (bl >= 0) basinkv_->truncate_layer(bl, (int32_t) new_pos, st_);
}

bool Qwen4::can_record(int n) const {
    if (in_read_ && df2_ && df2_active_) return false;
    if (!basinkv_on()) return true;
    return n == 1 && basinkv_ && basinkv_->is_using_uva();
}

bool Qwen4::layer_fixed_for_whole(int il, int n) const {
    if (layers_[(size_t) il].fixed) return true;
    if (basinkv_on() || rows_of_) return false;
    const Block& B = blocks_[(size_t) il];
    if (uva_qsa_direct(B) || mtp_ring_window_active(B)) return true;
    return hot_ring_direct(B, pos_, n) && room(n) <= kv_ring();
}

bool Qwen4::whole_graphs_only() const {
    return decode_graph_sm75() && qwen4_graphs_env() != 1;
}

bool Qwen4::router_rows_to_host(int n) const {
    if (whole_rec_) return false;
    if (decode_graph_sm75() && !bell_ && !opt_.dump && n < kStageRows && all_cached() &&
        card_slots_ready() && n * n_used_ <= card_rows() && all_moe_ids_supported_)
        return false;
    return true;
}

void Qwen4::maybe_clear_dec_cold_cache(int64_t cur_pos) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (!dec_cold_cache_ready_ || recording_) return;
    if (dec_cold_cache_needs_clear_ || cur_pos + 64 < dec_cache_max_pos_) {
        ck(cudaMemsetAsync(dec_cache_tags_, 0xFF, (size_t) dec_cache_tags_n_ * sizeof(int32_t), cs(st_)),
           "dec cold cache tags clear");
        ck(cudaMemsetAsync(dec_cache_rr_, 0x00, (size_t) dec_cache_rr_n_ * sizeof(uint32_t), cs(st_)),
           "dec cold cache rr clear");
        dec_cold_cache_needs_clear_ = false;
        dec_cache_max_pos_ = cur_pos;
    } else if (cur_pos > dec_cache_max_pos_) {
        dec_cache_max_pos_ = cur_pos;
    }
#else
    (void) cur_pos;
#endif
}

void Qwen4::on_before_capture() {
    maybe_clear_dec_cold_cache(pos_);
    if (basinkv_) basinkv_->join_all_pending(st_);
}

void Qwen4::on_end_capture() {
    if (basinkv_) basinkv_->join_bg_in_capture(st_);
}

void Qwen4::on_graph_launch() {
    maybe_clear_dec_cold_cache(pos_);
    if (kv_ring() > 0) {
        for (Block& B : blocks_) {
            if (!B.gdn && (uva_qsa_direct(B) || mtp_ring_window_active(B))) {
                const int bring = block_kv_ring(B);
                if (bring > 0 && pos_ + opt_.window > bring) B.ring_wrapped = true;
            }
        }
    }
    if (basinkv_) {
        basinkv_->join_all_pending(st_);
        basinkv_->mark_device_state_dirty();
    }
}

void Qwen4::attn_basinkv_exact(Block& B, int64_t pos, int n, const float* q, float* out) {
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const bool fd = fdec_ && pos >= fdec_from_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;
    const Kvq8 empty_q8{};

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        basinkv_->materialize_range_f16(B.basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (pos + t0) - r0, n_causal, false,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (int64_t) m - n_full, n_full, true,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    }
}

void Qwen4::attn_basinkv(Block& B, int, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const bool graph_cap = recording_ && !direct_;
    const long long* at = graph_cap ? at_ : nullptr;
    // Batch q/k/v of one layer into one native_mmvq_many launch (each matrix keeps its own call's bits).
    bool qkv_done = false;
    {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        qkv_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (!qkv_done) lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);

    const int res = basinkv_->resident_tokens();
    uint16_t* hk = basinkv_->hot_k(B.basin_layer);
    uint16_t* hv = basinkv_->hot_v(B.basin_layer);

    if (graph_cap) {
        if (n != 1) throw std::logic_error("BasinKV graph capture supports single-token decode only");
        attn_store(B, pos, 1, qkv_done);
        const long long* d_epos = basinkv_->d_eff_pos(B.basin_layer);
        const int eff_room = pos < res ? std::min({room(1), res, opt_.max_context}) : std::min(res, opt_.max_context);
        const int64_t bucket_pos = pos < res ? pos : (int64_t) res - 1;
        if (!(fdec_ && bucket_pos >= fdec_from_ &&
              fdec_f16(q_, hk, hv, pos, 1, d_epos, eff_room, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                       score_floats_, st_)))
            attend(q_, hk, hv, pos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   d_epos, eff_room, 0, Kvq8{}, Kvq8{}, nullptr, score_floats_);
        basinkv_->submit_lookahead_graph_f32(B.basin_layer, q_, st_);
    } else if (n == 1) {
        attn_store(B, pos, 1, qkv_done);
        const int64_t epos = basinkv_->effective_pos(pos);
        if (!(fdec_ && epos >= fdec_from_ &&
              fdec_f16(q_, hk, hv, epos, 1, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                       score_floats_, st_)))
            attend(q_, hk, hv, epos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, score_floats_);
        basinkv_->submit_lookahead_f32(B.basin_layer, q_, st_);
    } else if (pos + n <= res) {
        attn_store(B, pos, n, qkv_done);
        if (n >= kStageRows) {
            if (!(fattn_ && fattn_f16(q_, hk, hv, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                      score_floats_, st_)))
                attend_batch(blas_, q_, hk, hv, pos, n, score_, score_floats_, awork_, att_, head_dim_, n_head_, n_kv_,
                             attn_scale_, st_);
        } else if (!(fdec_ && pos >= fdec_from_ &&
                     fdec_f16(q_, hk, hv, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                              score_floats_, st_))) {
            attend(q_, hk, hv, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, score_floats_);
        }
    } else if (n < kStageRows && (windowed_ || in_keep_replay_)) {
        // Long-context speculative decoding window / keep replay: compute K/V once, then step by contiguous
        // block segments so every token attends over the zero-hole sparse hot slab with exact causal ordering.
        if (!qkv_done) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
        head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_,
                       st_, nullptr, axes, sections_, nullptr);
        const int blk_sz = basinkv_->config().block_size;
        const size_t kv_stride = (size_t) n_kv_ * head_dim_;
        const size_t hq_stride = (size_t) n_head_ * head_dim_;
        for (int off = 0; off < n;) {
            const int64_t cur_pos = pos + off;
            const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
            const int seg_n = std::min(n - off, rem_in_blk);
            for (int t = 0; t < seg_n; ++t) {
                const size_t row_off = (size_t) (off + t) * kv_stride;
                basinkv_->append_decode_token_f32(B.basin_layer, k_ + row_off, v_ + row_off, (int32_t) (cur_pos + t),
                                                  st_);
            }
            const int64_t epos = basinkv_->effective_pos(cur_pos);
            const float* q_seg = q_ + (size_t) off * hq_stride;
            float* out_seg = att_ + (size_t) off * hq_stride;
            if (!(fdec_ && epos >= fdec_from_ &&
                  fdec_f16(q_seg, hk, hv, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_, n_kv_, attn_scale_,
                           score_, score_floats_, st_)))
                attend(q_seg, hk, hv, epos, seg_n, score_, chunk_, out_seg, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                       0, 0, false, nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, score_floats_);
            off += seg_n;
        }
        const float* q_last = q_ + (size_t) (n - 1) * hq_stride;
        basinkv_->submit_lookahead_f32(B.basin_layer, q_last, st_);
    } else {
        // Long-context prefill chunk (including prompt tail 1 < n < kStageRows): exact chunked online softmax
        // over materialized host KV + prime sparse working set with the final prompt query for decode token 0.
        attn_store(B, pos, n, qkv_done);
        attn_basinkv_exact(B, pos, n, q_, att_);
        const float* q_last = q_ + (size_t) (n - 1) * (size_t) n_head_ * (size_t) head_dim_;
        const int prime_cap = std::min(64, basinkv_->config().sparse_blocks);
        if (prime_cap > 0) basinkv_->submit_lookahead_f32(B.basin_layer, q_last, st_, prime_cap);
    }

#if !defined(STRATA_GPU_METAL)
    const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                      !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                      ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else if ((pf_m10_fp16tc_mask() & 4) && !recording_ && (head_dim_ % 4 == 0) &&
               can_fp16tc_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_) {
        size_t att_f16_off = 0;
        if (void* const af16 = xh_f16_buf((size_t) n * (size_t) B.wo.n_in * 2u,
                                          (size_t) B.wo.n_out * (size_t) B.wo.n_in * 2u, &att_f16_off)) {
            q4_mul_sigmoid_f16(att_, qg_, af16, head_dim_, n_head_, n, opt_.dump, st_);
            xh_f16_x_ = att_;
            xh_f16_n_ = n;
            xh_f16_k_ = B.wo.n_in;
            xh_f16_off_ = att_f16_off;
            lin(B.wo, att_, ao_, n);
        } else {
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
            lin(B.wo, att_, ao_, n);
        }
    } else if ((pf_m8_opt_mask() & 2) && !recording_ && (head_dim_ % 32 == 0) &&
               can_i8m_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_ && mqx_ &&
               Mmq::q8_bytes(n, B.wo.n_in) <= mqx_bytes_) {
        q4_mul_sigmoid_i8m(att_, qg_, mqx_, head_dim_, n_head_, n, opt_.dump, st_);
        lin_i8m(B.wo, att_, ao_, n, mqx_);
    } else
#endif
    {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

void Qwen4::attn_tree_sub(Block& B, int il, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const bool q8 = codes_read();
    const bool rk4 = is_rk4v4();
    const int ring = kv_ring();
    const bool uva_direct = uva_qsa_direct(B);
    const bool use_qsa = B.idx_block > 0 && (pos + n > qsa_dense_limit(B.idx_block));
    if (B.idx_block > 0) idx_store_pool(B, pos, n);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, nullptr);
    attn_store(B, pos, n, /*kv_proj_done=*/true);
    const Kvq8 kq8 = q8 ? Kvq8{B.k_codes, B.k_scales, kv_rs_} : Kvq8{};
    const Kvq8 vq8 = q8 ? Kvq8{B.v_codes, B.v_scales, kv_rs_} : Kvq8{};
    const uint16_t* kc = q8 ? nullptr : B.keys;
    const uint16_t* vc = q8 ? nullptr : B.vals;
    if (use_qsa) {
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);
        const int top_blocks = qsa_top_blocks(B.idx_block);
        const int max_blocks = (int) ((pos + n) / B.idx_block);
        const bool use_hybrid = uva_direct && (pos + n + 16 > ring || B.ring_wrapped);
        Kvq8 kq8_qsa = kq8, vq8_qsa = vq8;
        int qsa_ring = 0;
        if (use_hybrid) {
            kq8_qsa.h_codes = B.d_h_k_codes; kq8_qsa.h_scales = B.d_h_k_scales;
            vq8_qsa.h_codes = B.d_h_v_codes; vq8_qsa.h_scales = B.d_h_v_scales;
            qsa_ring = ring;
        }
        const int hot_margin = std::max(16, n);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (score_f16_) {
            auto* sc16 = reinterpret_cast<uint16_t*>(score_);
            if (idx_pool_i8_)
                q4_qsa_score_i8_f16out(idx_q_, static_cast<const int8_t*>(B.idx_pool), B.idx_pool_s,
                                       sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos, n, st_, nullptr);
            else if (idx_pool_f16_)
                q4_qsa_score_f16_f16out(idx_q_, (const uint16_t*) B.idx_pool, sc16, max_blocks, max_blocks,
                                        idx_heads_, idx_dim_, B.idx_block, pos, n, st_, nullptr);
            else
                q4_qsa_score_f16out(idx_q_, (const float*) B.idx_pool, sc16, max_blocks, max_blocks,
                                    idx_heads_, idx_dim_, B.idx_block, pos, n, st_, nullptr);
            q4_qsa_topk_f16(sc16, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            top_blocks, B.idx_block, pos, n, st_, nullptr, qsa_topk_ws_);
        } else if (idx_pool_i8_) {
            q4_qsa_score_i8(idx_q_, static_cast<const int8_t*>(B.idx_pool), B.idx_pool_s,
                            score_, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos, n, st_, nullptr);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        top_blocks, B.idx_block, pos, n, st_, nullptr, qsa_topk_ws_);
        } else
#endif
        {
            q4_qsa_score(idx_q_, (const float*) B.idx_pool, score_, max_blocks, max_blocks,
                         idx_heads_, idx_dim_, B.idx_block, pos, n, st_, nullptr);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        top_blocks, B.idx_block, pos, n, st_, nullptr, qsa_topk_ws_);
        }
        Kvq8 kq8_call = kq8_qsa, vq8_call = vq8_qsa;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (use_hybrid && q8 && dec_cold_cache_ready_ && B.cold_cache_layer >= 0 && B.idx_block > 0 &&
            n <= 16 && top_blocks <= 1024 && (q4_dec_512k_v06_mask() & 1) != 0) {
            maybe_clear_dec_cold_cache(pos);
            q4_qsa_dec_cache_lookup_fill(
                qsa_sel_ids_, qsa_sel_count_, qsa_sel_cap_, n, top_blocks, B.idx_block,
                pos, nullptr, hot_margin, qsa_ring,
                dec_cache_tags_ + (size_t) B.cold_cache_layer * (size_t) dec_cache_layer_slots_,
                dec_cache_rr_   + (size_t) B.cold_cache_layer * (size_t) dec_cache_sets_,
                dec_cache_sets_, dec_cache_ways_, B.cold_cache_layer * dec_cache_layer_slots_,
                dec_cache_miss_blk_, dec_cache_miss_slot_, 4096, cold_total_u_,
                B.d_h_k_codes, B.d_h_k_scales, B.d_h_v_codes, B.d_h_v_scales,
                cold_k_codes_, cold_k_scales_, cold_v_codes_, cold_v_scales_,
                n_kv_ * head_dim_, n_kv_ * (head_dim_ / 32), st_, 0, 0);
            kq8_call.c_codes = cold_k_codes_; kq8_call.c_scales = cold_k_scales_;
            vq8_call.c_codes = cold_v_codes_; vq8_call.c_scales = cold_v_scales_;
        }
#endif
        q4_qsa_attend(q_, kc, vc, kq8_call, vq8_call, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                      att_, score_, score_floats_, head_dim_, n_head_, n_kv_, n,
                      attn_scale_, qsa_ring, st_, pos, nullptr, hot_margin, nullptr, nullptr, nullptr, rk4);
    } else if (!(q8 && fdec_q8_int8tc_sm75(q_, kq8, vq8, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_,
                                           attn_scale_, score_, score_floats_, st_, false, nullptr, 0, nullptr, nullptr, 0))) {
        attend(q_, kc, vc, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_,
               0, 0, false, nullptr, 0, score_floats_, kq8, vq8, nullptr, score_floats_);
    }
}

void Qwen4::attn(Block& B, int il, int64_t pos, int n) {
    if (rows_of_) return attn_rows(B, il, n);
    if (basinkv_on()) return attn_basinkv(B, il, pos, n);
    if (tree_fs_ > 0 && tree_fs_ < n && !recording_ && n <= 8 && !is_rk4v4() && kv_ring() > 0 &&
        opt_.kv_format == KvFmt::kQ8_0 && tree_kv_buf_ != nullptr) {
        const int fs = tree_fs_;
        const int n_leaves = std::min(kTreeMaxLeaves, n - fs);
        tree_last_fs_ = fs;
        tree_last_n_ = n;
        tree_last_pos_ = pos;
        // 1. Batched QKV + indexer projection for ALL n rows in 1 call
        bool idx_proj_done = false, qkv_proj_done = false;
        if (B.idx_block > 0) {
            const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
            float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
            if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
        }
        if (!qkv_proj_done) {
            const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
            float* ys3[3] = {qg_, kraw_, v_};
            qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
        }
        if (B.idx_block > 0 && !idx_proj_done) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
        if (!qkv_proj_done) {
            lin(B.wq, xn_, qg_, n, xq_);
            lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
        }
        // 2. Run anchor (row 0 @ pos), each leaf (row b @ pos+1 + save KV/idx), then primary chain (1..fs-1 @ pos+1)
        const size_t s_qg = (size_t) n_head_ * (size_t) (2 * head_dim_);
        const size_t s_kv = (size_t) n_kv_ * (size_t) head_dim_;
        const size_t s_hq = (size_t) n_head_ * (size_t) head_dim_;
        const size_t s_iq = (size_t) idx_heads_ * (size_t) idx_dim_;
        const size_t s_ik = (size_t) idx_dim_;
        float *o_qg = qg_, *o_kr = kraw_, *o_v = v_, *o_q = q_, *o_att = att_, *o_iqr = idx_qraw_, *o_ikr = idx_kraw_, *o_iq = idx_q_;
        auto run_slice = [&](int64_t lpos, int roff, int m) {
            qg_ = o_qg + (size_t) roff * s_qg;
            kraw_ = o_kr + (size_t) roff * s_kv;
            v_ = o_v + (size_t) roff * s_kv;
            q_ = o_q + (size_t) roff * s_hq;
            att_ = o_att + (size_t) roff * s_hq;
            if (idx_qraw_) idx_qraw_ = o_iqr + (size_t) roff * s_iq;
            if (idx_kraw_) idx_kraw_ = o_ikr + (size_t) roff * s_ik;
            if (idx_q_) idx_q_ = o_iq + (size_t) roff * s_iq;
            attn_tree_sub(B, il, lpos, m);
            qg_ = o_qg; kraw_ = o_kr; v_ = o_v; q_ = o_q; att_ = o_att;
            idx_qraw_ = o_iqr; idx_kraw_ = o_ikr; idx_q_ = o_iq;
        };
        tree_fs_ = 0;
        run_slice(pos, 0, 1);
        const int ring = kv_ring();
        const int qi = tree_qsa_idx_[(size_t) il];
        const size_t kc_b = (size_t) n_kv_ * (size_t) head_dim_;
        const size_t ks_b = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
        const size_t ir_b = (size_t) idx_dim_ * sizeof(float);
        const int64_t p1 = pos + 1;
        const size_t rslot = (size_t) (p1 & (ring - 1));
        for (int li = 0; li < n_leaves; ++li) {
            run_slice(p1, fs + li, 1);
            if (qi >= 0) {
                uint8_t* dst = tree_kv_buf_ + ((size_t) qi * (size_t) kTreeMaxLeaves + (size_t) li) * tree_kv_slot_bytes_;
                size_t off = 0;
                ck(cudaMemcpyAsync(dst + off, B.k_codes + rslot * kc_b, kc_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree save kc"); off += kc_b;
                ck(cudaMemcpyAsync(dst + off, (const uint8_t*) B.k_scales + rslot * ks_b, ks_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree save ks"); off += ks_b;
                ck(cudaMemcpyAsync(dst + off, B.v_codes + rslot * kc_b, kc_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree save vc"); off += kc_b;
                ck(cudaMemcpyAsync(dst + off, (const uint8_t*) B.v_scales + rslot * ks_b, ks_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree save vs"); off += ks_b;
                if (B.idx_block > 0 && B.idx_raw_ring) {
                    const size_t ir_slot = (size_t) (p1 & (kIdxRawRing - 1));
                    ck(cudaMemcpyAsync(dst + off, B.idx_raw_ring + ir_slot * (size_t) idx_dim_, ir_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree save ir"); off += ir_b;
                    if (idx_pool_i8_ && B.idx_pool && B.idx_pool_s) {
                        const size_t blk = (size_t) (p1 / B.idx_block);
                        ck(cudaMemcpyAsync(dst + off, static_cast<const uint8_t*>(B.idx_pool) + blk * (size_t) idx_dim_, (size_t) idx_dim_, cudaMemcpyDeviceToDevice, cs(st_)), "tree save ip"); off += (size_t) idx_dim_;
                        ck(cudaMemcpyAsync(dst + off, B.idx_pool_s + blk, sizeof(uint16_t), cudaMemcpyDeviceToDevice, cs(st_)), "tree save ips");
                    }
                }
            }
        }
        if (fs > 1) run_slice(p1, 1, fs - 1);
        tree_fs_ = fs;
        // 3. Batched gate-sigmoid + Wo for ALL n rows
        const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 && ((n_head_ * head_dim_) % 32 == 0);
        if (q_wo) {
            q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
            lin(B.wo, att_, ao_, n, q8_);
        } else {
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
            lin(B.wo, att_, ao_, n);
        }
        return;
    }
    int eff_room = 0;
    if (recording_) {
        const int64_t keep_pos = pos_;
        pos_ = pos;
        eff_room = room(n);
        pos_ = keep_pos;
    }
    const bool uva_direct = uva_qsa_direct(B);
    const bool mtp_win_direct = mtp_ring_window_active(B);
    const bool hot_direct = uva_direct || mtp_win_direct ||
                            (hot_ring_direct(B, pos, n) && (!recording_ || eff_room <= kv_ring()));
    if (kv_ring() > 0 && !hot_direct) return attn_run_stream(B, il, pos, n);

    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    const bool q8 = codes_read();
    const bool rk4 = is_rk4v4();

    // SHALE_V07_FIX_MTP_QSA_ROUTER_NAN: never enter un-wrapped QSA on MTP slim 8K ring
    const bool use_qsa = !mtp_win_direct && B.idx_block > 0 && (at ? (eff_room > idx_top_k_) : (pos + n > qsa_dense_limit(B.idx_block)));
    // Always update QSA indexer raw ring and pooled keys (even while pos+n <= 2051) so later long context has all pools!
#if defined(STRATA_GPU_METAL)
    if (B.idx_block > 0) {
        if (use_qsa) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        else lin(B.idx_k_proj, xn_, idx_kraw_, n);
    }
    lin(B.wq, xn_, qg_, n, xq_);
    if (B.idx_block > 0) idx_store_pool(B, pos, n);
    const bool qkv_proj_done = false;
#else
    bool idx_proj_done = false;
    bool qkv_proj_done = false;
    if (B.idx_block > 0 && use_qsa) {
        const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
        float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
        if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
    }
    if (!qkv_proj_done) {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (B.idx_block > 0) {
        if (!idx_proj_done) {
            if (n >= kStageRows && (pf_m4_fuse_mask() & 4)) {
                if (use_qsa) lin_xn_prompt(B.idx_q_proj, idx_qraw_, n);
                lin_xn_prompt(B.idx_k_proj, idx_kraw_, n);
            } else {
                if (use_qsa) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, n < kStageRows ? xq_ : nullptr);
                else lin(B.idx_k_proj, xn_, idx_kraw_, n, n < kStageRows ? xq_ : nullptr);
            }
        }
        idx_store_pool(B, pos, n);
    }
    bool qg_is_f16 = false; /* SHALE_Q38_WAVE13_Q2SOA_3K: direct FP16 B.wq -> 128T h1688 (eliminates last 208 s1688_256x128!) */
    if (!qkv_proj_done) {
        const bool want_wq_f16 = !opt_.dump && !rows_of_ && !recording_ && n >= 256 &&
                                 (pf_m10_fp16tc_mask() & 4) && (head_dim_ % 4 == 0) &&
                                 B.wq.scale == 1.0f && can_fp16tc_prompt(B.wq, n) &&
                                 can_fp16tc_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_ &&
                                 xh_f16_buf((size_t) n * (size_t) B.wo.n_in * 2u, (size_t) B.wo.n_out * (size_t) B.wo.n_in * 2u) != nullptr;
        if (want_wq_f16 && try_lin_fp16tc(B.wq, xn_, qg_, n, /*y_is_f16=*/true)) {
            qg_is_f16 = true;
        } else {
            lin_xn_prompt(B.wq, qg_, n);
        }
    }
#endif
#if !defined(STRATA_GPU_METAL)
    if (qg_is_f16)
        head_norm_rope_f16_in(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                              st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    else
#endif
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    if (rk4) q_fwht256_inplace(q_, n, n_head_, st_);
    attn_store(B, pos, n, qkv_proj_done);

    const size_t rk4_cs   = (size_t) n_kv_ * (size_t) (head_dim_ / 2);
    const size_t rk4_k_ss = (size_t) n_kv_ * (size_t) (head_dim_ / 64);
    const size_t rk4_v_ss = (size_t) n_kv_ * (size_t) (head_dim_ / 32);
    const bool use_layer_kv = rk4 && !recording_ && at == nullptr && layer_kv_kc_ && layer_kv_il_ == il && pos + n <= layer_kv_cap_; /* SHALE_Q38_WAVE18_512K_FLAT */
    const Kvq8 kq8 = use_layer_kv ? Kvq8{layer_kv_kc_, layer_kv_ks_, rk4_cs, rk4_k_ss}
                                  : (rk4 ? Kvq8{B.k_codes, B.k_scales, rk4_cs, rk4_k_ss}
                                         : (q8 ? Kvq8{B.k_codes, B.k_scales, kv_rs_} : Kvq8{}));
    const Kvq8 vq8 = use_layer_kv ? Kvq8{layer_kv_vc_, layer_kv_vs_, rk4_cs, rk4_v_ss}
                                  : (rk4 ? Kvq8{B.v_codes, B.v_scales, rk4_cs, rk4_v_ss}
                                         : (q8 ? Kvq8{B.v_codes, B.v_scales, kv_rs_} : Kvq8{}));
    const uint16_t* kc = (q8 || rk4) ? nullptr : B.keys;
    const uint16_t* vc = (q8 || rk4) ? nullptr : B.vals;

#if !defined(STRATA_GPU_METAL)
    const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                      !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                      ((n_head_ * head_dim_) % 32 == 0);
    const bool want_fdec_q8 = !opt_.dump && q_wo && ((q4_d6b_v05_mask() & 4) != 0) && n < kStageRows;
    bool q8_wo_done = false;
#endif

    if (use_qsa) {
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
        const int top_blocks = qsa_top_blocks(B.idx_block);
        const int max_blocks = at ? (eff_room / B.idx_block) : (int) ((pos + n) / B.idx_block);
        const int score_stride = (max_blocks + 7) & ~7;
        const size_t hq = (size_t) n_head_ * head_dim_;
        const size_t iq = (size_t) idx_heads_ * idx_dim_;
        const size_t score_elems = score_f16_ ? (score_floats_ * 2) : score_floats_;
        const int raw_q_chunk = at ? n : std::max(1, std::min(n, (int) (score_elems / std::max(1, score_stride))));
        const int q_chunk = (raw_q_chunk >= 32) ? (raw_q_chunk & ~31) : raw_q_chunk;
        const int ring = kv_ring();
        const bool use_hybrid = !use_layer_kv && uva_direct && (at ? (eff_room >= ring) : (pos + n + 16 > ring || B.ring_wrapped)); /* SHALE_Q38_WAVE18_512K_FLAT */
        Kvq8 kq8_qsa = kq8;
        Kvq8 vq8_qsa = vq8;
        int qsa_ring = 0;
        if (use_hybrid) {
            kq8_qsa.h_codes  = B.d_h_k_codes;
            kq8_qsa.h_scales = B.d_h_k_scales;
            vq8_qsa.h_codes  = B.d_h_v_codes;
            vq8_qsa.h_scales = B.d_h_v_scales;
            if (rk4) {
                kq8_qsa.h_rs = rk4_cs;
                kq8_qsa.h_ss = rk4_k_ss;
                vq8_qsa.h_rs = rk4_cs;
                vq8_qsa.h_ss = rk4_v_ss;
            }
            qsa_ring = ring;
        }
#if !defined(STRATA_GPU_METAL)
        bool all_qsa_fused = want_fdec_q8;
        const size_t q8_row_b = kernels::native_q8_1_bytes(n_head_ * head_dim_);
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        const bool pf_512k = !recording_ && at == nullptr && !want_fdec_q8 && n > 16 && (q8 || rk4) &&
                             (q4_pf_512k_v06_mask() & 1);
        if (pf_512k) {
            const bool use_preq = idx_pool_i8_ && idx_qraw_ != nullptr && idx_dim_ == 128 && idx_heads_ == 4;
            int8_t* preq_q = nullptr;
            float* preq_s = nullptr;
            if (use_preq) {
                // Reuse dead idx_qraw_ buffer ([n, 4, 128] floats = 2048 B/tok -> 512 B/tok q_i8 + 16 B/tok q_scale, 0 B extra VRAM).
                preq_q = reinterpret_cast<int8_t*>(idx_qraw_);
                const size_t preq_q_bytes = (((size_t) n * (size_t) idx_heads_ * 128u) + 15u) & ~size_t(15);
                preq_s = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(idx_qraw_) + preq_q_bytes);
                q4_idx_quant_q_i8(idx_q_, preq_q, preq_s, idx_heads_, idx_dim_, n, st_);
            }
            // Phase A: Fill full-batch qsa_sel_ids_[0..n) and qsa_sel_count_[0..n) across score_ chunks.
            for (int off = 0; off < n; off += q_chunk) {
                const int m = std::min(q_chunk, n - off);
                if (score_f16_) {
                    auto* sc16 = reinterpret_cast<uint16_t*>(score_);
                    if (use_preq && m >= 16) {
                        q4_qsa_score_i8_preq_f16out(preq_q + (size_t) off * iq,
                                                    preq_s + (size_t) off * (size_t) idx_heads_,
                                                    static_cast<const int8_t*>(B.idx_pool), B.idx_pool_s,
                                                    sc16, score_stride, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
                    } else if (idx_pool_i8_) {
                        q4_qsa_score_i8_f16out(idx_q_ + (size_t) off * iq, static_cast<const int8_t*>(B.idx_pool), B.idx_pool_s,
                                               sc16, score_stride, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
                    } else if (idx_pool_f16_) {
                        q4_qsa_score_f16_f16out(idx_q_ + (size_t) off * iq, (const uint16_t*) B.idx_pool,
                                                sc16, score_stride, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
                    } else {
                        q4_qsa_score_f16out(idx_q_ + (size_t) off * iq, (const float*) B.idx_pool,
                                            sc16, score_stride, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
                    }
                    q4_qsa_topk_f16(sc16, score_stride,
                                    qsa_sel_ids_ + (size_t) off * (size_t) qsa_sel_cap_, qsa_sel_cap_,
                                    qsa_sel_count_ + off,
                                    top_blocks, B.idx_block, pos + off, m, st_, nullptr, qsa_topk_ws_);
                } else {
                    if (use_preq && m >= 16) {
                        q4_qsa_score_i8_preq(preq_q + (size_t) off * iq,
                                             preq_s + (size_t) off * (size_t) idx_heads_,
                                             static_cast<const int8_t*>(B.idx_pool), B.idx_pool_s,
                                             score_, score_stride, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
                    } else if (idx_pool_i8_) {
                        q4_qsa_score_i8(idx_q_ + (size_t) off * iq, static_cast<const int8_t*>(B.idx_pool), B.idx_pool_s,
                                        score_, score_stride, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
                    } else if (idx_pool_f16_) {
                        q4_qsa_score_f16(idx_q_ + (size_t) off * iq, (const uint16_t*) B.idx_pool, score_, score_stride, max_blocks,
                                         idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
                    } else {
                        q4_qsa_score(idx_q_ + (size_t) off * iq, (const float*) B.idx_pool, score_, score_stride, max_blocks,
                                     idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, nullptr);
                    }
                    q4_qsa_topk(score_, score_stride,
                                qsa_sel_ids_ + (size_t) off * (size_t) qsa_sel_cap_, qsa_sel_cap_,
                                qsa_sel_count_ + off,
                                top_blocks, B.idx_block, pos + off, m, st_, nullptr, qsa_topk_ws_);
                }
            }
            const int hot_margin = std::max(16, n);
            const int64_t hot_lo64 = use_hybrid ? std::max<int64_t>(0, pos + (int64_t) hot_margin - (int64_t) ring) : 0;
            if (use_hybrid && hot_lo64 > 0) {
                if (cold_k_codes_ && B.idx_block > 0) {
                    const int k_cs_i = rk4 ? (int) rk4_cs   : (n_kv_ * head_dim_);
                    const int k_ss_i = rk4 ? (int) rk4_k_ss : (n_kv_ * (head_dim_ / 32));
                    const int v_cs_i = rk4 ? (int) rk4_cs   : 0;
                    const int v_ss_i = rk4 ? (int) rk4_v_ss : 0;

                    // SHALE_V07_GSQ_WAVE4_COLD_BORROW: Borrow idle [gu_, mqx_ + mqx_bytes_) (~115.7 MiB @ PB=1024) as a ~111K-row
                    // coalesced prefill cold-KV stage (0 B extra permanent VRAM; disjoint from scratch_batch_ & score_).
                    int      stage_cap_blocks = cold_stage_cap_rows_ / B.idx_block;
                    int8_t*  stage_kc         = cold_k_codes_;
                    uint16_t* stage_ks        = cold_k_scales_;
                    int8_t*  stage_vc         = cold_v_codes_;
                    uint16_t* stage_vs        = cold_v_scales_;
                    int32_t* stage_blk_list   = cold_blk_list_;
                    static const bool pf_cold_borrow_on = [] {
                        const char* v = std::getenv("STRATA_PF_COLD_BORROW");
                        return !(v && v[0] != '\0' && std::atoi(v) == 0);
                    }();
                    if (pf_cold_borrow_on && !prompt_lent_ && gu_ && mqx_ && mqx_bytes_ > 0) {
                        uint8_t* const b_base = reinterpret_cast<uint8_t*>(gu_);
                        uint8_t* const b_end  = reinterpret_cast<uint8_t*>(mqx_) + mqx_bytes_;
                        const bool disjoint_scratch = !two_scratch_ || !scratch_batch_ ||
                                                      reinterpret_cast<const uint8_t*>(scratch_batch_) >= b_end;
                        if (disjoint_scratch && b_end > b_base) {
                            const size_t borrow_bytes = (size_t) (b_end - b_base);
                            const size_t kc_rb = (size_t) k_cs_i;
                            const size_t ks_rb = (size_t) k_ss_i * sizeof(uint16_t);
                            const size_t vc_rb = (size_t) (v_cs_i > 0 ? v_cs_i : k_cs_i);
                            const size_t vs_rb = (size_t) (v_ss_i > 0 ? v_ss_i : k_ss_i) * sizeof(uint16_t);
                            const size_t blk_b = (size_t) B.idx_block * (kc_rb + ks_rb + vc_rb + vs_rb) + sizeof(int32_t);
                            int pf_cap_blocks = (borrow_bytes > 4096u && blk_b > 0)
                                                    ? (int) ((borrow_bytes - 4096u) / blk_b)
                                                    : 0;
                            pf_cap_blocks = std::min(pf_cap_blocks, cold_blk_map_cap_);
                            if (pf_cap_blocks > stage_cap_blocks) {
                                auto a256 = [](size_t x) -> size_t { return (x + 255u) & ~size_t(255u); };
                                const size_t pf_cap_rows = (size_t) pf_cap_blocks * (size_t) B.idx_block;
                                size_t off_b = 0;
                                int8_t*   b_kc = reinterpret_cast<int8_t*>(b_base + off_b);   off_b += a256(pf_cap_rows * kc_rb);
                                uint16_t* b_ks = reinterpret_cast<uint16_t*>(b_base + off_b); off_b += a256(pf_cap_rows * ks_rb);
                                int8_t*   b_vc = reinterpret_cast<int8_t*>(b_base + off_b);   off_b += a256(pf_cap_rows * vc_rb);
                                uint16_t* b_vs = reinterpret_cast<uint16_t*>(b_base + off_b); off_b += a256(pf_cap_rows * vs_rb);
                                int32_t*  b_bl = reinterpret_cast<int32_t*>(b_base + off_b);  off_b += a256((size_t) pf_cap_blocks * sizeof(int32_t));
                                if (off_b <= borrow_bytes) {
                                    clear_mq_i8m();
                                    stage_kc = b_kc;
                                    stage_ks = b_ks;
                                    stage_vc = b_vc;
                                    stage_vs = b_vs;
                                    stage_blk_list = b_bl;
                                    stage_cap_blocks = pf_cap_blocks;
                                    static bool logged_borrow = false;
                                    if (!logged_borrow) {
                                        logged_borrow = true;
                                        std::fprintf(stderr,
                                                     "strata-poly: Wave 4 zero-VRAM prefill cold-KV borrow active "
                                                     "(%.1f MiB idle gu_..mqx_ -> %zu rows / %d blocks vs %d perm rows, 0 B extra VRAM)\n",
                                                     (double) borrow_bytes / 1048576.0, pf_cap_rows, pf_cap_blocks,
                                                     cold_stage_cap_rows_);
                                    }
                                }
                            }
                        }
                    }

                    auto run_staged_range = [&](int r0, int rm, auto&& self) -> void {
                        const int64_t rpos = pos + r0;
                        const int rm_margin = std::max(16, n - r0);
                        const int hot_lo = (int) std::max<int64_t>(0, rpos + (int64_t) rm_margin - (int64_t) ring);
                        int32_t* const sub_sel = qsa_sel_ids_ + (size_t) r0 * (size_t) qsa_sel_cap_;
                        int32_t* const sub_cnt = qsa_sel_count_ + r0;
                        if (hot_lo <= 0) {
                            q4_qsa_attend(q_ + (size_t) r0 * hq, kc, vc, kq8, vq8, sub_sel, qsa_sel_cap_, sub_cnt,
                                          att_ + (size_t) r0 * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, rm,
                                          attn_scale_, ring, st_, rpos, nullptr, rm_margin, nullptr, nullptr, nullptr, rk4);
                            return;
                        }
                        const int n_cold_blocks = (hot_lo + B.idx_block - 1) / B.idx_block;
                        if (n_cold_blocks > cold_blk_map_cap_) {
                            q4_qsa_attend(q_ + (size_t) r0 * hq, kc, vc, kq8_qsa, vq8_qsa, sub_sel, qsa_sel_cap_, sub_cnt,
                                          att_ + (size_t) r0 * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, rm,
                                          attn_scale_, qsa_ring, st_, rpos, nullptr, rm_margin, nullptr, nullptr, nullptr, rk4);
                            return;
                        }
                        dec_cold_cache_needs_clear_ = true;
                        // SHALE_V07_GSQ_WAVE4_COLD_BORROW: Keep remapped cold slots strictly < hot_lo even when hot_lo % idx_block != 0
                        const int max_safe_blocks = std::max(1, hot_lo / B.idx_block);
                        const int eff_cap_blocks  = std::min(stage_cap_blocks, max_safe_blocks);
                        q4_qsa_cold_dedup(sub_sel, sub_cnt, qsa_sel_cap_, rm, hot_lo, B.idx_block,
                                          cold_blk_map_, stage_blk_list, eff_cap_blocks,
                                          cold_cta_sums_, cold_total_u_, st_);
                        ck(cudaMemcpyAsync(h_cold_u_, cold_total_u_, sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
                           "qsa cold u d2h");
                        ck(cudaStreamSynchronize(cs(st_)), "qsa cold u sync");
                        const int u_blocks = *h_cold_u_;
                        if (u_blocks <= 0) {
                            q4_qsa_attend(q_ + (size_t) r0 * hq, kc, vc, kq8, vq8, sub_sel, qsa_sel_cap_, sub_cnt,
                                          att_ + (size_t) r0 * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, rm,
                                          attn_scale_, ring, st_, rpos, nullptr, rm_margin, nullptr, nullptr, nullptr, rk4);
                            return;
                        }
                        if (u_blocks > eff_cap_blocks) {
                            static int w4_split_log = 0;
                            if (w4_split_log < 4) {
                                ++w4_split_log;
                                std::fprintf(stderr,
                                             "strata-poly: Wave 4 split #%d: pos=%lld r0=%d rm=%d hot_lo=%d u_blocks=%d eff_cap=%d stage_cap=%d\n",
                                             w4_split_log, (long long) pos, r0, rm, hot_lo, u_blocks, eff_cap_blocks, stage_cap_blocks);
                            }
                            // SHALE_V07_GSQ_WAVE4_COLD_BORROW: Strictly 8-aligned binary split down to >=32 rows/chunk (>16 keeps fattn_q8_qsa_sm75 active
                            // and 32 * 512 = 16,384 <= 29,865 borrowed blocks guarantees zero uncoalesced PCIe UVA fallback!).
                            if (rm >= 63) {
                                const int half = ((rm / 2) + 7) & ~7;
                                if (half >= 32 && rm - half >= 31) {
                                    self(r0, half, self);
                                    self(r0 + half, rm - half, self);
                                    return;
                                }
                            }
                            q4_qsa_attend(q_ + (size_t) r0 * hq, kc, vc, kq8_qsa, vq8_qsa, sub_sel, qsa_sel_cap_, sub_cnt,
                                          att_ + (size_t) r0 * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, rm,
                                          attn_scale_, qsa_ring, st_, rpos, nullptr, rm_margin, nullptr, nullptr, nullptr, rk4);
                            return;
                        }
                        q4_qsa_cold_gather_remap(sub_sel, sub_cnt, qsa_sel_cap_, rm, hot_lo, B.idx_block,
                                                 cold_blk_map_, stage_blk_list, u_blocks,
                                                 B.d_h_k_codes, B.d_h_k_scales, B.d_h_v_codes, B.d_h_v_scales,
                                                 stage_kc, stage_ks, stage_vc, stage_vs,
                                                 k_cs_i, k_ss_i, st_, v_cs_i, v_ss_i);
                        Kvq8 kq8_staged = kq8;
                        Kvq8 vq8_staged = vq8;
                        kq8_staged.h_codes  = stage_kc;
                        kq8_staged.h_scales = stage_ks;
                        vq8_staged.h_codes  = stage_vc;
                        vq8_staged.h_scales = stage_vs;
                        if (rk4) {
                            kq8_staged.h_rs = rk4_cs;
                            kq8_staged.h_ss = rk4_k_ss;
                            vq8_staged.h_rs = rk4_cs;
                            vq8_staged.h_ss = rk4_v_ss;
                        }
                        q4_qsa_attend(q_ + (size_t) r0 * hq, kc, vc, kq8_staged, vq8_staged, sub_sel, qsa_sel_cap_, sub_cnt,
                                      att_ + (size_t) r0 * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, rm,
                                      attn_scale_, ring, st_, rpos, nullptr, rm_margin, nullptr, nullptr, nullptr, rk4);
                    };
                    run_staged_range(0, n, run_staged_range);
                    if (stage_kc != cold_k_codes_ && gu_ && mqx_ && mqx_bytes_ > 0) {
                        uint8_t* const b_base = reinterpret_cast<uint8_t*>(gu_);
                        uint8_t* const b_end  = reinterpret_cast<uint8_t*>(mqx_) + mqx_bytes_;
                        if (b_end > b_base) {
                            ck(cudaMemsetAsync(b_base, 0, (size_t) (b_end - b_base), cs(st_)), "clear wave4 borrow");
                        }
                    }
                } else {
                    q4_qsa_attend(q_, kc, vc, kq8_qsa, vq8_qsa, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                  att_, score_, score_floats_, head_dim_, n_head_, n_kv_, n,
                                  attn_scale_, qsa_ring, st_, pos, nullptr, hot_margin, nullptr, nullptr, nullptr, rk4);
                }
            } else {
                const int eff_ring = (use_hybrid && (ring & (ring - 1)) == 0) ? ring : 0;
                q4_qsa_attend(q_, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                              att_, score_, score_floats_, head_dim_, n_head_, n_kv_, n,
                              attn_scale_, eff_ring, st_, pos, nullptr, hot_margin, nullptr, nullptr, nullptr, rk4);
            }
            all_qsa_fused = false;
        } else
#endif
        for (int off = 0; off < n; off += q_chunk) {
            const int m = std::min(q_chunk, n - off);
            const int hot_margin = std::max(16, n - off);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
            if (score_f16_) {
                auto* sc16 = reinterpret_cast<uint16_t*>(score_);
                if (idx_pool_i8_) {
                    q4_qsa_score_i8_f16out(idx_q_ + (size_t) off * iq, static_cast<const int8_t*>(B.idx_pool), B.idx_pool_s,
                                           sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, at);
                } else if (idx_pool_f16_) {
                    q4_qsa_score_f16_f16out(idx_q_ + (size_t) off * iq, (const uint16_t*) B.idx_pool,
                                            sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, at);
                } else {
                    q4_qsa_score_f16out(idx_q_ + (size_t) off * iq, (const float*) B.idx_pool,
                                        sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, at);
                }
                q4_qsa_topk_f16(sc16, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                top_blocks, B.idx_block, pos + off, m, st_, at, qsa_topk_ws_);
            } else if (idx_pool_i8_) {
                q4_qsa_score_i8(idx_q_ + (size_t) off * iq, static_cast<const int8_t*>(B.idx_pool), B.idx_pool_s,
                                score_, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, at);
                q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            top_blocks, B.idx_block, pos + off, m, st_, at, qsa_topk_ws_);
            } else if (idx_pool_f16_) {
                q4_qsa_score_f16(idx_q_ + (size_t) off * iq, (const uint16_t*) B.idx_pool, score_, max_blocks, max_blocks,
                                 idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, at);
                q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            top_blocks, B.idx_block, pos + off, m, st_, at, qsa_topk_ws_);
            } else
#endif
            {
                q4_qsa_score(idx_q_ + (size_t) off * iq, (const float*) B.idx_pool, score_, max_blocks, max_blocks,
                             idx_heads_, idx_dim_, B.idx_block, pos + off, m, st_, at);
                q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            top_blocks, B.idx_block, pos + off, m, st_, at, qsa_topk_ws_);
            }
            Kvq8 kq8_call = kq8_qsa;
            Kvq8 vq8_call = vq8_qsa;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
            if (use_hybrid && (q8 || rk4) && dec_cold_cache_ready_ && B.cold_cache_layer >= 0 && B.idx_block > 0 &&
                m <= 16 && top_blocks <= 1024 && (q4_dec_512k_v06_mask() & 1) != 0) {
                if (!recording_) maybe_clear_dec_cold_cache(pos);
                const int k_cs_i = rk4 ? (int) rk4_cs   : (n_kv_ * head_dim_);
                const int k_ss_i = rk4 ? (int) rk4_k_ss : (n_kv_ * (head_dim_ / 32));
                const int v_cs_i = rk4 ? (int) rk4_cs   : 0;
                const int v_ss_i = rk4 ? (int) rk4_v_ss : 0;
                q4_qsa_dec_cache_lookup_fill(
                    qsa_sel_ids_, qsa_sel_count_, qsa_sel_cap_, m, top_blocks, B.idx_block,
                    pos + off, at, hot_margin, qsa_ring,
                    dec_cache_tags_ + (size_t) B.cold_cache_layer * (size_t) dec_cache_layer_slots_,
                    dec_cache_rr_   + (size_t) B.cold_cache_layer * (size_t) dec_cache_sets_,
                    dec_cache_sets_, dec_cache_ways_, B.cold_cache_layer * dec_cache_layer_slots_,
                    dec_cache_miss_blk_, dec_cache_miss_slot_, 4096, cold_total_u_,
                    B.d_h_k_codes, B.d_h_k_scales, B.d_h_v_codes, B.d_h_v_scales,
                    cold_k_codes_, cold_k_scales_, cold_v_codes_, cold_v_scales_,
                    k_cs_i, k_ss_i, st_, v_cs_i, v_ss_i);
                kq8_call.c_codes  = cold_k_codes_;
                kq8_call.c_scales = cold_k_scales_;
                vq8_call.c_codes  = cold_v_codes_;
                vq8_call.c_scales = cold_v_scales_;
            }
#endif
#if !defined(STRATA_GPU_METAL)
            bool chunk_fused = false;
            void* const q8_off = want_fdec_q8 ? (void*) ((uint8_t*) q8_ + (size_t) off * q8_row_b) : nullptr;
            const float* const qg_off = want_fdec_q8 ? (qg_ + (size_t) off * (size_t) n_head_ * (size_t) (2 * head_dim_)) : nullptr;
            q4_qsa_attend(q_ + (size_t) off * hq, kc, vc, kq8_call, vq8_call, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                          att_ + (size_t) off * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                          attn_scale_, qsa_ring, st_, pos + off, at, hot_margin, q8_off, qg_off, &chunk_fused, rk4);
            if (!chunk_fused) all_qsa_fused = false;
#else
            q4_qsa_attend(q_ + (size_t) off * hq, kc, vc, kq8_call, vq8_call, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                          att_ + (size_t) off * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                          attn_scale_, qsa_ring, st_, pos + off, at, hot_margin);
#endif
        }
#if !defined(STRATA_GPU_METAL)
        q8_wo_done = all_qsa_fused;
#endif
    } else if (n >= kStageRows) {
        if (rk4) {
            if (mtp_win_direct) {
                const int mring = block_kv_ring(B);
                const int mwin  = std::min(mtp_kv_window(), mring);
                if (!fdec_rk4v4_int8tc_sm75(q_, kq8, vq8, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_,
                                            attn_scale_, score_, score_floats_, st_, false, nullptr, mring,
                                            nullptr, nullptr, mwin))
                    throw std::runtime_error("qwen4: fdec_rk4v4_int8tc_sm75 failed (mtp window)");
            } else if (!fattn_rk4v4_dense_sm75(q_, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                               st_, false, nullptr, 0)) {
                throw std::runtime_error("qwen4: fattn_rk4v4_dense_sm75 failed");
            }
        } else if (q8 && mtp_win_direct && (pos + n > block_kv_ring(B) || B.ring_wrapped)) {
            const int mring = block_kv_ring(B);
            const int mwin  = std::min(mtp_kv_window(), mring);
            if (!fdec_q8_int8tc_sm75(q_, kq8, vq8, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_,
                                     attn_scale_, score_, score_floats_, st_, false, nullptr, mring,
                                     nullptr, nullptr, mwin))
                throw std::runtime_error("qwen4: fdec_q8_int8tc_sm75 failed (mtp window)");
        } else {
            uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
            if (!(q8 && fattn_q8_dense_sm75(q_, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                            st_, false, nullptr, 0)) &&
                !(fattn_ && (q8 ? fattn_q8(q_, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                           score_floats_, st_)
                                : fattn_f16(q_, B.keys, B.vals, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                            score_, score_floats_, st_))))
                attend_batch(blas_, q_, kc, vc, pos, n, score_, score_floats_, awork_, att_, head_dim_, n_head_, n_kv_,
                             attn_scale_, st_, 0, 0, false, kq8, vq8, kw, vw, q8 ? work_halves_ : 0);
        }
    } else if (rk4) {
        const int mring = mtp_win_direct ? block_kv_ring(B) : 0;
        const int mwin  = mtp_win_direct ? std::min(mtp_kv_window(), mring) : 0;
        if (!fdec_rk4v4_int8tc_sm75(q_, kq8, vq8, pos, n, at, at ? eff_room : 0,
#if !defined(STRATA_GPU_METAL)
                                    want_fdec_q8 ? nullptr : att_,
#else
                                    att_,
#endif
                                    head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_, false,
                                    nullptr, mring
#if !defined(STRATA_GPU_METAL)
                                    , want_fdec_q8 ? q8_ : nullptr, want_fdec_q8 ? qg_ : nullptr, mwin
#else
                                    , nullptr, nullptr, mwin
#endif
                                    ))
            throw std::runtime_error("qwen4: fdec_rk4v4_int8tc_sm75 failed");
#if !defined(STRATA_GPU_METAL)
        q8_wo_done = want_fdec_q8;
#endif
    } else if (q8 && fdec_q8_int8tc_sm75(q_, kq8, vq8, pos, n, at, at ? eff_room : 0,
#if !defined(STRATA_GPU_METAL)
                                         want_fdec_q8 ? nullptr : att_,
#else
                                         att_,
#endif
                                         head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_, false,
                                         nullptr, mtp_win_direct ? block_kv_ring(B) : 0
#if !defined(STRATA_GPU_METAL)
                                         , want_fdec_q8 ? q8_ : nullptr, want_fdec_q8 ? qg_ : nullptr,
                                         mtp_win_direct ? std::min(mtp_kv_window(), block_kv_ring(B)) : 0
#else
                                         , nullptr, nullptr,
                                         mtp_win_direct ? std::min(mtp_kv_window(), block_kv_ring(B)) : 0
#endif
                                         )) {
#if !defined(STRATA_GPU_METAL)
        q8_wo_done = want_fdec_q8;
#endif
    } else if (!(fdec_ && pos >= fdec_from_ &&
                 (q8 ? fdec_q8(q_, kq8, vq8, pos, n, at, at ? eff_room : 0, att_, head_dim_, n_head_, n_kv_,
                               attn_scale_, score_, score_floats_, st_)
                     : fdec_f16(q_, B.keys, B.vals, pos, n, at, at ? eff_room : 0, att_, head_dim_, n_head_, n_kv_,
                                attn_scale_, score_, score_floats_, st_)))) {
        attend(q_, kc, vc, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_,
               0, 0, false, at, at ? eff_room : 0, score_floats_, kq8, vq8, nullptr, score_floats_);
    }

#if !defined(STRATA_GPU_METAL)
    if (q_wo) {
        if (!q8_wo_done) q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else if ((pf_m10_fp16tc_mask() & 4) && !recording_ && (head_dim_ % 4 == 0) &&
               can_fp16tc_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_) {
        size_t att_f16_off = 0;
        if (void* const af16 = xh_f16_buf((size_t) n * (size_t) B.wo.n_in * 2u,
                                          (size_t) B.wo.n_out * (size_t) B.wo.n_in * 2u, &att_f16_off)) {
            q4_mul_sigmoid_f16(att_, qg_, af16, head_dim_, n_head_, n, opt_.dump, st_, qg_is_f16);
            xh_f16_x_ = att_;
            xh_f16_n_ = n;
            xh_f16_k_ = B.wo.n_in;
            xh_f16_off_ = att_f16_off;
            if (want_ao_f16_ && try_lin_fp16tc(B.wo, att_, ao_, n, /*y_is_f16=*/true)) ao_is_f16_ = true;
            else lin(B.wo, att_, ao_, n);
        } else {
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
            lin(B.wo, att_, ao_, n);
        }
    } else if ((pf_m8_opt_mask() & 2) && !recording_ && (head_dim_ % 32 == 0) &&
               can_i8m_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_ && mqx_ &&
               Mmq::q8_bytes(n, B.wo.n_in) <= mqx_bytes_) {
        q4_mul_sigmoid_i8m(att_, qg_, mqx_, head_dim_, n_head_, n, opt_.dump, st_);
        lin_i8m(B.wo, att_, ao_, n, mqx_);
    } else
#endif
    {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

void Qwen4::attn_rows(Block& B, int il, int n) {
    const long long* at = at_;
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    const bool rk4 = is_rk4v4();
    const bool codes = q8 || q4;
    const int ring = kv_ring();
    const size_t kv = (size_t) n_kv_ * head_dim_, hq = (size_t) n_head_ * head_dim_;
    const size_t iq = (size_t) idx_heads_ * idx_dim_;

    if (B.idx_block > 0) {
        lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        if (n <= Q4IdxSeqs::kMax) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
            if (idx_pool_i8_) {
                Q4IdxSeqsI8 iseq;
                const size_t n_pool_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
                for (int r = 0; r < n; ++r) {
                    iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_raw_ring);
                    void* bp = seq_buf(rows_of_[r].seq, B.idx_pool);
                    iseq.pool_q[r] = static_cast<int8_t*>(bp);
                    iseq.pool_s[r] = (ring > 0)
                        ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(bp) + n_pool_blocks * (size_t) idx_dim_)
                        : static_cast<uint16_t*>(seq_buf(rows_of_[r].seq, B.idx_pool_s));
                }
                q4_idx_store_pool_seqs_i8(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                          theta_scale_, sections_, n, rms_eps_, st_);
            } else if (idx_pool_f16_) {
                Q4IdxSeqsF16 iseq;
                for (int r = 0; r < n; ++r) {
                    iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_raw_ring);
                    iseq.pool[r] = (uint16_t*) seq_buf(rows_of_[r].seq, B.idx_pool);
                }
                q4_idx_store_pool_seqs_f16(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                           theta_scale_, sections_, n, rms_eps_, st_);
            } else
#endif
            {
                Q4IdxSeqs iseq;
                for (int r = 0; r < n; ++r) {
                    iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_raw_ring);
                    iseq.pool[r] = (float*) seq_buf(rows_of_[r].seq, B.idx_pool);
                }
                q4_idx_store_pool_seqs(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                       theta_scale_, sections_, n, rms_eps_, st_);
            }
        } else {
            const size_t n_pool_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
            for (int i = 0, m; i < n; i += m) {
                const Row& r = rows_of_[i];
                m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                if (idx_pool_i8_) {
                    void* bp = seq_buf(r.seq, B.idx_pool);
                    uint16_t* ps = (ring > 0)
                        ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(bp) + n_pool_blocks * (size_t) idx_dim_)
                        : static_cast<uint16_t*>(seq_buf(r.seq, B.idx_pool_s));
                    q4_idx_store_pool_i8(idx_kraw_ + (size_t) i * idx_dim_, fp(B.idx_k_norm),
                                         (float*) seq_buf(r.seq, B.idx_raw_ring),
                                         static_cast<int8_t*>(bp), ps,
                                         idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, 0, 0, m, rms_eps_, st_,
                                         at + 2 * i, nullptr);
                } else if (idx_pool_f16_) {
                    q4_idx_store_pool_f16(idx_kraw_ + (size_t) i * idx_dim_, fp(B.idx_k_norm),
                                          (float*) seq_buf(r.seq, B.idx_raw_ring), (uint16_t*) seq_buf(r.seq, B.idx_pool),
                                          idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, 0, 0, m, rms_eps_, st_,
                                          at + 2 * i, nullptr);
                } else
#endif
                {
                    q4_idx_store_pool(idx_kraw_ + (size_t) i * idx_dim_, fp(B.idx_k_norm),
                                      (float*) seq_buf(r.seq, B.idx_raw_ring), (float*) seq_buf(r.seq, B.idx_pool),
                                      idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, 0, 0, m, rms_eps_, st_,
                                      at + 2 * i, nullptr);
                }
            }
        }
    }

    // Batch q/k/v of one layer into one native_mmvq_many launch (each matrix keeps its own call's bits).
    bool qkv_done = false;
    {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        qkv_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (!qkv_done) {
        lin(B.wq, xn_, qg_, n, xq_);
        lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
    }

    // Check if any sequence exceeds idx_top_k_ (requiring QSA sparse path).
    bool any_sparse = false;
    if (B.idx_block > 0) {
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
            const int64_t keep = pos_;
            pos_ = r.pos;
            const int sized = room(m);
            pos_ = keep;
            if (sized > idx_top_k_) {
                any_sparse = true;
                break;
            }
        }
        if (any_sparse) {
#if !defined(STRATA_GPU_METAL)
            head_norm_rope_rows(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_,
                                theta_scale_, n, rms_eps_, st_, sections_, at + 1);
#else
            for (int i = 0, m; i < n; i += m) {
                m = i + 1 < n && rows_of_[i + 1].seq == rows_of_[i].seq ? 2 : 1;
                head_norm_rope(idx_qraw_ + (size_t) i * iq, idx_dim_, fp(B.idx_q_norm), idx_q_ + (size_t) i * iq,
                               idx_dim_, idx_heads_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr,
                               sections_, at + 2 * i + 1);
            }
#endif
        }
    }

    for (int i = 0, m; i < n; i += m) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
        head_norm_rope(qg_ + 2 * (size_t) i * hq, 2 * head_dim_, fp(B.q_norm), q_ + (size_t) i * hq, head_dim_,
                       n_head_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        if (rk4) q_fwht256_inplace(q_ + (size_t) i * hq, m, n_head_, st_);
        head_norm_rope(kraw_ + (size_t) i * kv, head_dim_, fp(B.k_norm), k_ + (size_t) i * kv, head_dim_,
                       n_kv_, n_rot_, theta_scale_, 0, m, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        if (ring > 0) {
            store_ring(B, r.pos, m, k_ + (size_t) i * kv, v_ + (size_t) i * kv);
            if (B.idx_block > 0 && r.pos + m > qsa_dense_limit(B.idx_block))
                attn_stream_qsa(B, il, r.pos, m, q_ + (size_t) i * hq, att_ + (size_t) i * hq,
                                idx_q_ + (size_t) i * iq, seq_buf(r.seq, B.idx_pool));
            else
                attn_stream_dense(B, il, r.pos, m, q_ + (size_t) i * hq, att_ + (size_t) i * hq);
            continue;
        }
        Kvq8 kq{}, vq{};
        uint16_t *kc = nullptr, *vc = nullptr;
        if (rk4) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales), kv / 2, kv / 64};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales), kv / 2, kv / 32};
            store_rk4v4_at(k_ + (size_t) i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales,
                           v_ + (size_t) i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales,
                           (int) kv, ai, m, 0, st_);
        } else if (q4) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales), 0};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales), 0};
            block_q4_0* kb = (block_q4_0*) seq_buf(r.seq, B.k_q4);
            block_q4_0* vb = (block_q4_0*) seq_buf(r.seq, B.v_q4);
            store_q4_at(k_ + (size_t) i * kv, kb, (int) kv, ai, m, 0, st_);
            store_q4_at(v_ + (size_t) i * kv, vb, (int) kv, ai, m, 0, st_);
            dequant_q4_to_q8(kb, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, m, st_, ai);
            dequant_q4_to_q8(vb, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, m, st_, ai);
        } else if (q8) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales), kv_rs_};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales), kv_rs_};
            store_q8_at(k_ + (size_t) i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, m, 0, st_, kv_rs_);
            store_q8_at(v_ + (size_t) i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, m, 0, st_, kv_rs_);
        } else {
            kc = (uint16_t*) seq_buf(r.seq, B.keys);
            vc = (uint16_t*) seq_buf(r.seq, B.vals);
            store_f16_at(k_ + (size_t) i * kv, kc, (int) kv, ai, m, 0, st_);
            store_f16_at(v_ + (size_t) i * kv, vc, (int) kv, ai, m, 0, st_);
        }
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = room(m);
        pos_ = keep;
        if (B.idx_block > 0 && sized > idx_top_k_) {
            const int max_blocks = sized / B.idx_block;
            const void* pool = seq_buf(r.seq, B.idx_pool);
            const uint16_t* pool_s = idx_pool_i8_ ? static_cast<const uint16_t*>(seq_buf(r.seq, B.idx_pool_s)) : nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
            if (score_f16_) {
                auto* sc16 = reinterpret_cast<uint16_t*>(score_);
                if (idx_pool_i8_) {
                    q4_qsa_score_i8_f16out(idx_q_ + (size_t) i * iq, static_cast<const int8_t*>(pool), pool_s,
                                           sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, r.pos, m, st_, ai);
                } else if (idx_pool_f16_) {
                    q4_qsa_score_f16_f16out(idx_q_ + (size_t) i * iq, (const uint16_t*) pool,
                                            sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, r.pos, m, st_, ai);
                } else {
                    q4_qsa_score_f16out(idx_q_ + (size_t) i * iq, (const float*) pool,
                                        sc16, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, r.pos, m, st_, ai);
                }
                q4_qsa_topk_f16(sc16, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                qsa_top_blocks(B.idx_block), B.idx_block, r.pos, m, st_, ai);
            } else if (idx_pool_i8_) {
                q4_qsa_score_i8(idx_q_ + (size_t) i * iq, static_cast<const int8_t*>(pool), pool_s,
                                score_, max_blocks, max_blocks, idx_heads_, idx_dim_, B.idx_block, r.pos, m, st_, ai);
                q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            qsa_top_blocks(B.idx_block), B.idx_block, r.pos, m, st_, ai);
            } else if (idx_pool_f16_) {
                q4_qsa_score_f16(idx_q_ + (size_t) i * iq, (const uint16_t*) pool, score_, max_blocks, max_blocks,
                                 idx_heads_, idx_dim_, B.idx_block, r.pos, m, st_, ai);
                q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            qsa_top_blocks(B.idx_block), B.idx_block, r.pos, m, st_, ai);
            } else
#endif
            {
                q4_qsa_score(idx_q_ + (size_t) i * iq, (const float*) pool, score_, max_blocks, max_blocks,
                             idx_heads_, idx_dim_, B.idx_block, r.pos, m, st_, ai);
                q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            qsa_top_blocks(B.idx_block), B.idx_block, r.pos, m, st_, ai);
            }
            q4_qsa_attend(q_ + (size_t) i * hq, kc, vc, kq, vq, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                          att_ + (size_t) i * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                          attn_scale_, 0, st_, 0, nullptr, 16, nullptr, nullptr, nullptr, rk4);
        } else if (rk4) {
            if (!fdec_rk4v4_int8tc_sm75(q_ + (size_t) i * hq, kq, vq, r.pos, m, ai, sized,
                                        att_ + (size_t) i * hq, head_dim_, n_head_, n_kv_, attn_scale_,
                                        score_, score_floats_, st_, false, nullptr, 0))
                throw std::runtime_error("qwen4: fdec_rk4v4_int8tc_sm75 failed in attn_rows");
        } else if (!(codes && fdec_q8_int8tc_sm75(q_ + (size_t) i * hq, kq, vq, r.pos, m, ai, sized,
                                                  att_ + (size_t) i * hq, head_dim_, n_head_, n_kv_, attn_scale_,
                                                  score_, score_floats_, st_, false, nullptr, 0)) &&
                   !(fdec_ && r.pos >= fdec_from_ &&
                     (codes ? fdec_q8(q_ + (size_t) i * hq, kq, vq, r.pos, m, ai, sized, att_ + (size_t) i * hq,
                                      head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)
                            : fdec_f16(q_ + (size_t) i * hq, kc, vc, r.pos, m, ai, sized, att_ + (size_t) i * hq,
                                       head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)))) {
            attend(q_ + (size_t) i * hq, kc, vc, r.pos, m, score_, chunk_, att_ + (size_t) i * hq, head_dim_, n_head_,
                   n_kv_, attn_scale_, st_, 0, 0, false, ai, sized, 0, kq, vq);
        }
    }
#if !defined(STRATA_GPU_METAL)
    const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                      !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                      ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else if ((pf_m10_fp16tc_mask() & 4) && !recording_ && (head_dim_ % 4 == 0) &&
               can_fp16tc_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_) {
        size_t att_f16_off = 0;
        if (void* const af16 = xh_f16_buf((size_t) n * (size_t) B.wo.n_in * 2u,
                                          (size_t) B.wo.n_out * (size_t) B.wo.n_in * 2u, &att_f16_off)) {
            q4_mul_sigmoid_f16(att_, qg_, af16, head_dim_, n_head_, n, opt_.dump, st_);
            xh_f16_x_ = att_;
            xh_f16_n_ = n;
            xh_f16_k_ = B.wo.n_in;
            xh_f16_off_ = att_f16_off;
            if (want_ao_f16_ && try_lin_fp16tc(B.wo, att_, ao_, n, /*y_is_f16=*/true)) ao_is_f16_ = true;
            else lin(B.wo, att_, ao_, n);
        } else {
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
            lin(B.wo, att_, ao_, n);
        }
    } else if ((pf_m8_opt_mask() & 2) && !recording_ && (head_dim_ % 32 == 0) &&
               can_i8m_prompt(B.wo, n) && B.wo.n_in == n_head_ * head_dim_ && mqx_ &&
               Mmq::q8_bytes(n, B.wo.n_in) <= mqx_bytes_) {
        q4_mul_sigmoid_i8m(att_, qg_, mqx_, head_dim_, n_head_, n, opt_.dump, st_);
        lin_i8m(B.wo, att_, ao_, n, mqx_);
    } else
#endif
    {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

// ---- Layer Composition & Output ----

void Qwen4::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    /* SHALE_Q38_WAVE2_FULL_HW: prevent cross-pack stale activation cache under layer-major read() */
    if (in_read_ && reads_by_layer()) clear_mq_i8m();
    if (il == lo_) {
        gr_deferred_write_ = false;
        gr_deferred_moe_persistent_ = false;
    }
    const bool deferred = gr_deferred_write_;
    gr_deferred_write_ = false;
    const bool deferred_moe = std::exchange(gr_deferred_moe_persistent_, false);
    const bool deferred_moe_det = gr_deferred_moe_det_;
    static const bool dec_up_prof = [] {
        const char* v = std::getenv("STRATA_DEC_UP_PROF");
        return v && v[0] != 0 && std::atoi(v) != 0;
    }();
    static int dec_up_prof_cnt = 0;
    const bool do_up_prof = dec_up_prof && tp_rank_ == 0 && !in_read_ && !recording_ && n >= 1 && n <= 8 && (il == 0 || il == 3) && dec_up_prof_cnt < 10;
    cudaEvent_t ue[6] = {};
    if (do_up_prof) {
        ++dec_up_prof_cnt;
        for (int i = 0; i < 6; ++i) cudaEventCreate(&ue[i]);
        cudaEventRecord(ue[0], cs(st_));
    }
    /* SHALE_Q38_WAVE12_3K: unpack native BF16 r_ to FP32 ONLY on blk.1 (PLE) or rare n<256 tail packs; 47/48 layers stay 100% BF16! */
    r_temp_unpacked_ = false;
#if !defined(STRATA_GPU_METAL)
    if (r_is_bf16_) {
        static const bool gr_f16_q5_chk = [] {
            const char* v = std::getenv("STRATA_PF_GR_F16_Q5");
            return !(v && v[0] != '\0' && std::atoi(v) == 0);
        }();
        auto q5_gr_ok = [&](const GrWeights& gw) {
            if (gw.down_inject.p || !gw.down.p || !gw.inject.p || !gw.up.p) return false;
            const bool q5 = (gw.down.type == 6u || gw.down.type == 7u) && (gw.down.soa == 0 || gw.down.soa == 3) && gw.down.scale == 1.0f &&
                            gw.inject.type == 7u && gw.inject.soa == 0 && gw.inject.scale == 1.0f &&
                            (gw.up.type == 6u || gw.up.type == 7u) && (gw.up.soa == 0 || gw.up.soa == 4) && gw.up.scale == 1.0f;
            const bool q8 = (gw.down.type == 8u && (gw.down.soa == 0 || gw.down.soa == 2) && gw.down.scale == 1.0f &&
                             gw.inject.type == kTypeF32 && gw.inject.scale == 1.0f &&
                             ((gw.up.type == 8u && (gw.up.soa == 0 || gw.up.soa == 2)) || (gw.up.type == 20u && gw.up.soa == 0)) && gw.up.scale == 1.0f);
            return q5 || q8;
        };
        static const bool df2_stay_bf16 = [] { /* SHALE_Q38_WAVE35_PREFILL_STAYBF16 */
            const char* v = std::getenv("STRATA_PF_DF2_STAY_BF16");
            return !(v && v[0] != '\0' && std::atoi(v) == 0);
        }();
        const bool df2_bf16_ok = !df2_ || (df2_stay_bf16 &&
            (df2_tap_mode_ == 0 || il >= (int) df2_head_tap_slot_.size() || df2_head_tap_slot_[(size_t) il] < 0));
        const bool stay_bf16 = !B.has_ple && !rows_of_ && !recording_ && !opt_.dump && !deferred && !deferred_moe &&
                               gr_f16_q5_chk && n >= 256 && n_embd_ == 2560 && hc_ == 4 && hc_lr_ == 320 &&
                               q5_gr_ok(B.hc_attn) && q5_gr_ok(B.hc_ffn) && blas_ && fp16tc_base() &&
                               xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u, (size_t) hc_dim_ * (size_t) hc_lr_ * 2u) != nullptr &&
                               df2_bf16_ok;
        if (!stay_bf16) { /* SHALE_Q38_WAVE14_FIX_BLK1_OVERLAP: use disjoint idle gr_xn_ (80 MiB) instead of overlapping r_+elems! */
            const size_t elems = (size_t) n * (size_t) hc_dim_;
            uint16_t* const tmp_bf16 = reinterpret_cast<uint16_t*>(gr_xn_);
            ck(cudaMemcpyAsync(tmp_bf16, r_, elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, cs(st_)), "bf16 r unpack d2d");
            bf16_to_f32(tmp_bf16, r_, elems, st_);
            r_is_bf16_ = false;
            r_temp_unpacked_ = true;
        }
    }
#endif
    if (B.has_ple) {
        ple(B, n);
        dbg("ple", il, r_, hc_dim_);
    }
    void* const eff_xq = (mmq_ && n >= kStageRows && (pf_m4_fuse_mask() & 2)) ? nullptr : xq_;
    const bool df2_skip_early = in_read_ && read_end_ > 0 && df2_ && df2_->config().use_sliding_window &&
                                (pos_ + n <= read_end_ - kDf2Ring);
    const int df2_head_slot = (df2_tap_mode_ != 0 && df2_ && df2_active_ && !df2_skip_early && !rows_of_ && !in_step_ &&
                               il < (int) df2_head_tap_slot_.size())
                                  ? df2_head_tap_slot_[(size_t) il]
                                  : -1;
    bool skip_attn_f32 = false;
#if !defined(STRATA_GPU_METAL)
    if (!opt_.dump && !rows_of_ && !recording_ && !basinkv_on() && n >= 256 && (pf_m13_opt_mask() & 1) &&
        df2_head_slot < 0) {
        auto uses_f16tc = [&](const Dev& d) -> bool {
            if (!d.p || d.n_in != n_embd_) return false;
            if (d.type == kTypeBF16) {
                const size_t cnt = (size_t) d.n_in * (size_t) d.n_out;
                return (pf_m7_opt_mask() & 1) && wf_ && cnt <= bf16_max_ &&
                       xh_f16_buf((size_t) n * (size_t) d.n_in * 2u, cnt * 2u) != nullptr;
            }
            return can_fp16tc_prompt(d, n);
        };
        if (B.gdn) {
            const bool qkv_ok = B.wqkv_gate.p ? uses_f16tc(B.wqkv_gate)
                                              : (uses_f16tc(B.wqkv) && uses_f16tc(B.wz));
            const bool ba_ok  = B.beta_alpha.p ? uses_f16tc(B.beta_alpha)
                                               : (uses_f16tc(B.alpha) && uses_f16tc(B.beta));
            skip_attn_f32 = qkv_ok && ba_ok;
        } else {
            const bool qkv_ok = uses_f16tc(B.wq) && uses_f16tc(B.wk) && uses_f16tc(B.wv);
            const bool idx_ok = B.idx_block <= 0 || (uses_f16tc(B.idx_q_proj) && uses_f16tc(B.idx_k_proj));
            skip_attn_f32 = qkv_ok && idx_ok;
        }
    }
#endif
    static const bool tp2_hc_split_env = [] {
        const char* v = std::getenv("STRATA_TP2_HC_SPLIT");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    bool hc_chunk_has_image = false;
    for (const Image& im : images_)
        if (im.at < pos_ + n && im.at + im.n > pos_) { hc_chunk_has_image = true; break; }
    const bool hc_half = tp2() && tp2_hc_split_env && in_read_ && reads_by_layer() && r_is_bf16_ &&
                         !deferred && !deferred_moe && !deferred_fo_add_ && !hc_chunk_has_image &&
                         il >= 2 && !opt_.dump && !rows_of_ && !recording_ && n >= 512 && ((n & 1) == 0) &&
                         !(read_end_ > 0 && (pos_ + n > read_end_ - kDf2Ring)) && (!tp_rt_ || !tp_rt_->wire_f32_exact);
    tp_hc_r_sharded_ = hc_half;
    const int hc_mid = tp2_hc_split0(n);
    const int hc_own = (tp_rank_ == 0) ? hc_mid : (n - hc_mid);
    const int hc_r0  = (tp_rank_ == 0) ? 0 : hc_mid;
#if !defined(STRATA_GPU_METAL)
    if (deferred_moe) { /* SHALE_Q38_WAVE65_DUALPIPE_STEAL: flush any pending deferred_fo_add_ before deferred_moe */
        if (deferred_fo_add_) flush_deferred_fo_add();
        auto needs_q8 = [&](const Dev& d) {
            return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
                   !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
        };
        const Dev& w_first = B.hc_attn.down_inject.p ? B.hc_attn.down_inject : B.hc_attn.down;
        const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
        q4_moe_persistent_gr_write_norm_quant(r_, fo_, sg_, d_, gr_inj_ffn_, fp(B.hc_attn.norm),
                                              gr_xn_, q_first ? q8_ : nullptr, n_embd_, hc_, n,
                                              rms_eps_, deferred_moe_det, st_);
        gr_finish(B.hc_attn, q_first, xn_, eff_xq, gr_inj_attn_, n, nullptr, false, false, skip_attn_f32);
    } else
#endif
    if (hc_half) {
        float* const r_own  = reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(r_) + (size_t) hc_r0 * (size_t) hc_dim_);
        float* const xn_own = xn_ + (size_t) hc_r0 * (size_t) n_embd_;
        float* const ia_own = gr_inj_attn_ + (size_t) hc_r0 * (size_t) hc_;
        gr_read(B.hc_attn, r_own, xn_own, nullptr, ia_own, hc_own, false, false);
        size_t ag_f16_off = 0;
        void* const ag_f16 = xh_f16_buf((size_t) n * (size_t) n_embd_ * 2u, 0, &ag_f16_off);
        tp2_prefill_ag_half_f32(xn_, n, n_embd_, ag_f16, skip_attn_f32 && ag_f16 != nullptr, hc_mid);
        clear_mq_i8m();
        if (ag_f16) { xh_f16_x_ = xn_; xh_f16_n_ = n; xh_f16_k_ = n_embd_; xh_f16_off_ = ag_f16_off; }
        else clear_xh_f16();
    } else if (deferred) {
        const float* const extra_def = (deferred_fo_add_ && deferred_fo_add_n_ == n) ? std::exchange(deferred_fo_add_, nullptr) : nullptr;
        if (extra_def) deferred_fo_add_n_ = 0;
        else if (deferred_fo_add_) flush_deferred_fo_add();
        gr_read_after_write(B.hc_attn, r_, fo_, gr_inj_ffn_, xn_, eff_xq, gr_inj_attn_, n, false, skip_attn_f32, false, extra_def);
    } else {
        if (deferred_fo_add_) flush_deferred_fo_add();
        gr_read(B.hc_attn, r_, xn_, eff_xq, gr_inj_attn_, n, false, skip_attn_f32);
    }
    dbg("attn_in", il, xn_, n_embd_);
    if (df2_head_slot >= 0) {
        const int nt = df2_->n_taps();
        if (!in_read_ && df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
            float* dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) df2_head_slot) * (size_t) n_embd_;
            DFlash2Drafter::tap_copy_rows(xn_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
        } else if (!recording_) {
            const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
            const size_t spitch = (size_t) n_embd_ * sizeof(float);
            const int64_t p0 = pos_;
            int off = 0;
            while (off < n) {
                const int rslot = (int) ((p0 + off) % kDf2Ring);
                const int m = std::min(n - off, kDf2Ring - rslot);
                float* dst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) df2_head_slot) * (size_t) n_embd_;
                const float* src = xn_ + (size_t) off * (size_t) n_embd_;
                ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost, cs(st_)),
                   "df2 head tap d2h");
                off += m;
            }
            if (df2_head_slot == 0) {
                if (df2_ring_hi_ <= df2_ring_lo_ || p0 < df2_ring_lo_ || p0 > df2_ring_hi_) df2_ring_lo_ = p0;
                df2_ring_hi_ = std::max(df2_ring_hi_, p0 + n);
                if (df2_ring_hi_ - df2_ring_lo_ > kDf2Ring) df2_ring_lo_ = df2_ring_hi_ - kDf2Ring;
            }
            df2_ring_dirty_ = true;
        }
    }
    bool can_ao_f16 = false;
#if !defined(STRATA_GPU_METAL)
    if (!opt_.dump && !rows_of_ && !recording_ && n >= 256 && (pf_m15_opt_mask() & 4) &&
        (pf_m11_opt_mask() & 2) && !eff_xq && n_embd_ == 2048 && hc_ == 4 && hc_lr_ == 256 &&
        B.hc_ffn.down_inject.p && B.hc_ffn.down_inject.scale == 1.0f &&
        B.hc_ffn.down_inject.n_in == hc_dim_ && B.hc_ffn.down_inject.n_out == hc_lr_ + hc_ &&
        B.hc_ffn.up.p && B.hc_ffn.up.scale == 1.0f &&
        B.hc_ffn.up.n_in == hc_lr_ && B.hc_ffn.up.n_out == hc_dim_ && blas_ && fp16tc_base()) {
        const bool ffn_f16_q8 = (int) B.hc_ffn.down_inject.type == 8 && B.hc_ffn.down_inject.soa == 2 &&
                                (int) B.hc_ffn.up.type == 8 && B.hc_ffn.up.soa == 2 &&
                                (pf_m6_opt_mask() & 1) &&
                                xh_f16_buf(256u, (size_t) hc_lr_ * (size_t) hc_dim_ * 2u) != nullptr &&
                                can_i8m_prompt(B.hc_ffn.up, n) && mqx_ && Mmq::q8_bytes(n, hc_lr_) <= mqx_bytes_ &&
                                q4_gr_up_gate_mean_i8m_sm75_supported();
        const bool ffn_f16_bf16 = B.hc_ffn.down_inject.type == kTypeBF16 && B.hc_ffn.up.type == kTypeBF16 &&
                                  (pf_m7_opt_mask() & 1) &&
                                  xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u,
                                             (size_t) hc_dim_ * (size_t) hc_lr_ * 2u) != nullptr;
        if (ffn_f16_q8 || ffn_f16_bf16) {
            const Dev& wf_ffn = B.hc_ffn.down_inject;
            const bool q_first_ffn = wf_ffn.type != kTypeF32 && wf_ffn.type != kTypeBF16 &&
                                     !(mmq_ && n >= kStageRows && Mmq::fits((int) wf_ffn.type, wf_ffn.n_out, wf_ffn.n_in)) &&
                                     (n_embd_ % 32 == 0);
            can_ao_f16 = !q_first_ffn;
        }
    }
    /* SHALE_Q38_WAVE12_3K + Wave 70C: enable ao_is_f16_ (128T h1688 B.wo, zero f16_to_f32!) for 2560-dim Q5/Q8 GR layers! */
    if (!can_ao_f16 && !opt_.dump && !rows_of_ && !recording_ && n >= 256 && (pf_m15_opt_mask() & 4) &&
        !eff_xq && n_embd_ == 2560 && hc_ == 4 && hc_lr_ == 320 &&
        !B.hc_ffn.down_inject.p && B.hc_ffn.down.p && B.hc_ffn.inject.p && B.hc_ffn.up.p &&
        (((B.hc_ffn.down.type == 6u || B.hc_ffn.down.type == 7u) && (B.hc_ffn.down.soa == 0 || B.hc_ffn.down.soa == 3) && B.hc_ffn.down.scale == 1.0f &&
          B.hc_ffn.inject.type == 7u && B.hc_ffn.inject.soa == 0 && B.hc_ffn.inject.scale == 1.0f &&
          (B.hc_ffn.up.type == 6u || B.hc_ffn.up.type == 7u) && (B.hc_ffn.up.soa == 0 || B.hc_ffn.up.soa == 4) && B.hc_ffn.up.scale == 1.0f) ||
         (B.hc_ffn.down.type == 8u && (B.hc_ffn.down.soa == 0 || B.hc_ffn.down.soa == 2) && B.hc_ffn.down.scale == 1.0f &&
          B.hc_ffn.inject.type == kTypeF32 && B.hc_ffn.inject.scale == 1.0f &&
          ((B.hc_ffn.up.type == 8u && (B.hc_ffn.up.soa == 0 || B.hc_ffn.up.soa == 2)) || (B.hc_ffn.up.type == 20u && B.hc_ffn.up.soa == 0)) && B.hc_ffn.up.scale == 1.0f)) &&
        blas_ && fp16tc_base() && xh_f16_buf((size_t) n * (size_t) hc_lr_ * 2u, (size_t) hc_dim_ * (size_t) hc_lr_ * 2u) != nullptr) {
        static const bool gr_f16_q5_ao = [] {
            const char* v = std::getenv("STRATA_PF_GR_F16_Q5");
            return !(v && v[0] != '\0' && std::atoi(v) == 0);
        }();
        if (gr_f16_q5_ao) can_ao_f16 = true;
    }
#endif
    if (do_up_prof) cudaEventRecord(ue[1], cs(st_));
    want_ao_f16_ = can_ao_f16;
    ao_is_f16_ = false;
    if (B.gdn) gdn(B, n);
    else attn(B, il, pos_, n);
    if (do_up_prof) cudaEventRecord(ue[2], cs(st_));
    const bool ao_f16 = std::exchange(ao_is_f16_, false);
    want_ao_f16_ = false;
    if (hc_half) {
        tp2_prefill_rs_half(ao_, n, n_embd_, ao_f16, hc_mid);
        deferred_ao_bf16_ = r_is_bf16_;
        deferred_ao_is_f16_ = ao_f16;
        float* const r_own  = reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(r_) + (size_t) hc_r0 * (size_t) hc_dim_);
        const float* const ao_own = ao_f16
            ? reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(ao_) + (size_t) hc_r0 * (size_t) n_embd_)
            : (ao_ + (size_t) hc_r0 * (size_t) n_embd_);
        float* const xn_own = xn_ + (size_t) hc_r0 * (size_t) n_embd_;
        float* const ia_own = gr_inj_attn_ + (size_t) hc_r0 * (size_t) hc_;
        float* const if_own = gr_inj_ffn_  + (size_t) hc_r0 * (size_t) hc_;
        gr_read_after_write(B.hc_ffn, r_own, ao_own, ia_own, xn_own, nullptr, if_own, hc_own, true, false, ao_f16);
        size_t ag_f16_off = 0;
        void* const ag_f16 = xh_f16_buf((size_t) n * (size_t) n_embd_ * 2u, 0, &ag_f16_off);
        tp2_prefill_ag_half_f32(xn_, n, n_embd_, ag_f16, false, hc_mid);
        clear_mq_i8m();
        if (ag_f16) { xh_f16_x_ = xn_; xh_f16_n_ = n; xh_f16_k_ = n_embd_; xh_f16_off_ = ag_f16_off; }
        else clear_xh_f16();
    } else {
        if (tp2()) tp2_allreduce(ao_, n, n_embd_, ao_f16, (uint32_t) (2 * il));
        if (do_up_prof) cudaEventRecord(ue[3], cs(st_));
        if (!ao_f16) dbg("attn", il, ao_, n_embd_);
        deferred_ao_bf16_ = r_is_bf16_;
        deferred_ao_is_f16_ = ao_f16;
        gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, eff_xq, gr_inj_ffn_, n, true, false, ao_f16);
    }
    if (do_up_prof) cudaEventRecord(ue[4], cs(st_));
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
    if (do_up_prof) {
        cudaEventRecord(ue[5], cs(st_));
        cudaEventSynchronize(ue[5]);
        float t[5] = {};
        for (int i = 0; i < 5; ++i) cudaEventElapsedTime(&t[i], ue[i], ue[i + 1]);
        std::fprintf(stderr, "strata-poly: DEC_UP_PROF il=%d(%s) n=%d | gr_a=%.3fms attn=%.3fms ar=%.3fms gr_f=%.3fms rtr=%.3fms sum=%.3fms\n",
                     il, B.gdn ? "GDN" : "QSA", n, t[0], t[1], t[2], t[3], t[4], t[0]+t[1]+t[2]+t[3]+t[4]);
        for (int i = 0; i < 6; ++i) cudaEventDestroy(ue[i]);
    }
}


bool Qwen4::moe_rows_defer_sum(int n) const {
#if defined(STRATA_GPU_METAL)
    (void) n;
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4_FUSE_MOE_SUM_2IN_BF16");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    /* SHALE_Q38_WAVE39C_PREFILL_QUAD: unlock 0-ULP fused moe_sum + 2in BF16 write under DFlash2 prefill too */
    return on && !tp2() && r_is_bf16_ && deferred_ao_bf16_ && n_embd_ == 2560 && hc_ == 4 && (n_used_ == 8 || n_used_ == 10) && n >= 1 && !opt_.dump;
#endif
}

void Qwen4::layer_tail(Layer&, int il, int n) {
    if (tp2()) {
        if (std::exchange(tp_hc_r_sharded_, false)) {
            if (deferred_fo_add_) flush_deferred_fo_add();
            const int hc_mid = tp2_hc_split0(n);
            const int hc_own = (tp_rank_ == 0) ? hc_mid : (n - hc_mid);
            const int hc_r0  = (tp_rank_ == 0) ? 0 : hc_mid;
            tp2_prefill_rs_half(fo_, n, n_embd_, false, hc_mid);
            void* const r_own  = reinterpret_cast<uint16_t*>(r_) + (size_t) hc_r0 * (size_t) hc_dim_;
            const void* const ao_own = deferred_ao_is_f16_
                ? static_cast<const void*>(reinterpret_cast<const uint16_t*>(ao_) + (size_t) hc_r0 * (size_t) n_embd_)
                : static_cast<const void*>(ao_ + (size_t) hc_r0 * (size_t) n_embd_);
            const float* const fo_own = fo_ + (size_t) hc_r0 * (size_t) n_embd_;
            const float* const ia_own = gr_inj_attn_ + (size_t) hc_r0 * (size_t) hc_;
            const float* const if_own = gr_inj_ffn_  + (size_t) hc_r0 * (size_t) hc_;
            if (std::exchange(deferred_ao_bf16_, false)) {
                q4_gr_write_2in_bf16_2560(r_own, ao_own, ia_own, fo_own, if_own, hc_own, st_, deferred_ao_is_f16_);
            } else {
                q4_gr_write_bf16_2560(r_own, fo_own, if_own, hc_own, st_);
            }
            return;
        }
#if !defined(STRATA_GPU_METAL)
        if (deferred_fo_add_) flush_deferred_fo_add();
        if (std::exchange(moe_left_, false)) {
            if (std::exchange(moe_left_persistent_, false)) {
                tp2_allreduce_moe_persistent(fo_, sg_, d_, n_embd_, n, moe_left_det_, (uint32_t) (2 * il + 1));
            } else {
                tp2_allreduce_moe_combine(fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, n_embd_, n_used_, n,
                                          (uint32_t) (2 * il + 1));
            }
        } else
#endif
        {
            tp2_allreduce(fo_, n, n_embd_, false, (uint32_t) (2 * il + 1));
        }
    }
    bool tap_done = false;
    const bool df2_skip_early = in_read_ && read_end_ > 0 && df2_ && df2_->config().use_sliding_window &&
                                (pos_ + n <= read_end_ - kDf2Ring);
    const int df2_tail_slot = (df2_ && df2_active_ && !df2_skip_early && !rows_of_ && !in_step_ &&
                               il < (int) df2_tap_slot_.size())
                                  ? df2_tap_slot_[(size_t) il]
                                  : -1;
#if defined(STRATA_GPU_METAL)
    // Inside a whole-pass recording, defer the FFN residual write into the next layer's hc_attn
    // gr_read_after_write (eliminating 1 kernel dispatch, 1 memory barrier, and 1 full r_ round-trip per layer).
    const bool can_defer = whole_rec_ && !opt_.dump && il + 1 < hi_ && !blocks_[(size_t) (il + 1)].has_ple &&
                           df2_tail_slot < 0;
    if (can_defer) {
        gr_deferred_write_ = true;
        return;
    }
    q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, n, st_);
#else
    if (std::exchange(moe_left_, false)) { /* SHALE_Q38_WAVE65_DUALPIPE_STEAL: never leak deferred_fo_add_ across moe_left_ */
        if (deferred_fo_add_) flush_deferred_fo_add();
        float* tap_dst = nullptr;
        int64_t tap_stride = 0;
        if (df2_tail_slot >= 0 && !in_read_ && df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
            const int nt = df2_->n_taps();
            tap_dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) df2_tail_slot) * (size_t) n_embd_;
            tap_stride = (int64_t) nt * n_embd_;
            tap_done = true;
        }
        if (std::exchange(moe_left_persistent_, false)) {
            const bool can_defer_moe = (q4_gr_v05_mask() & 2) && whole_rec_ && !opt_.dump &&
                                       il + 1 < hi_ && !blocks_[(size_t) (il + 1)].has_ple &&
                                       tap_dst == nullptr && n_embd_ == 2048 && hc_ == 4 &&
                                       n >= 1 && n <= 8 && df2_tail_slot < 0;
            if (can_defer_moe) {
                gr_deferred_moe_persistent_ = true;
                gr_deferred_moe_det_ = moe_left_det_;
                return;
            }
            q4_moe_persistent_gr_write(r_, fo_, sg_, d_, gr_inj_ffn_, tap_dst, tap_stride,
                                       n_embd_, hc_, n, moe_left_det_, st_);
        } else {
            q4_moe_combine_gr_write(r_, fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, gr_inj_ffn_,
                                    tap_dst, tap_stride, n_embd_, n_used_, hc_, n, st_);
        }
    } else {
        // CUDA parity with the Metal path: when nothing between this layer's tail and the next layer's
        // head reads r_, defer the residual write into that head's gr_read_after_write so its norm kernel
        // performs the write in registers (bitwise: q4_gr_norm_kernel<WRITE_PREV> does r = fmaf(fo, gw, r)
        // exactly as q4_gr_write does), saving one launch and one r_ round-trip per layer.
        /* SHALE_Q38_WAVE68J_FUSED_GRAPHS: preserve cross-layer gr_deferred_write_ across per-layer graphs by flushing dynamic deferred_fo_add_ into static fo_! */
        const bool per_layer_defer = opt_.graphs && !whole_rec_ && !recording_ && w68j_per_layer_graph_defer();
        const bool can_defer = !opt_.dump && !shared_ahead_ && !(in_read_ && reads_by_layer()) && !halves_ && !moe_rows_sum_deferred_ &&
                               (!opt_.graphs || whole_rec_ || per_layer_defer) &&
                               il + 1 < hi_ && !blocks_[(size_t) (il + 1)].has_ple && df2_tail_slot < 0;
        if (can_defer) {
            const bool keep_def_for_norm = !per_layer_defer && !r_is_bf16_ && deferred_fo_add_ && deferred_fo_add_n_ == n &&
                                           (n_embd_ == 2048 || n_embd_ == 2560) &&
                                           ((reinterpret_cast<uintptr_t>(deferred_fo_add_) & 15u) == 0u);
            if (deferred_fo_add_ && !keep_def_for_norm) flush_deferred_fo_add();
            gr_deferred_write_ = true;
            return;
        }
        if (r_is_bf16_) {
            if (deferred_fo_add_) flush_deferred_fo_add();
            if (std::exchange(moe_rows_sum_deferred_, false)) { /* SHALE_Q38_WAVE15_QSA48_MOEFUSE: 0-ULP zero-fo-write fused moe_sum + 2in BF16 write! */
                deferred_ao_bf16_ = false;
                q4_moe_sum_write_2in_bf16_2560(r_, ao_, gr_inj_attn_, fo_, dx_, moe_rows_dw_, moe_rows_sh_gate_,
                                               gr_inj_ffn_, n_used_, n, st_, deferred_ao_is_f16_, moe_rows_dx_f16_);
            } else if (std::exchange(deferred_ao_bf16_, false)) {
                q4_gr_write_2in_bf16_2560(r_, ao_, gr_inj_attn_, fo_, gr_inj_ffn_, n, st_, deferred_ao_is_f16_);
            } else {
                q4_gr_write_bf16_2560(r_, fo_, gr_inj_ffn_, n, st_);
            }
        } else {
            moe_rows_sum_deferred_ = false;
            deferred_ao_bf16_ = false;
            /* SHALE_Q38_WAVE38B_DECODE_FUSE: consume deferred_fo_add_ inside fused 2-source float4 HC=4 GR write! */
            const float* const extra_def = std::exchange(deferred_fo_add_, nullptr);
            const int extra_n = std::exchange(deferred_fo_add_n_, 0);
            if (extra_def && extra_n == n && hc_ == 4 && (n_embd_ & 3) == 0) {
                q4_gr_write_2src(r_, fo_, extra_def, gr_inj_ffn_, n_embd_, hc_, n, st_);
            } else {
                if (extra_def && extra_n > 0) axpy(extra_def, 1.f, fo_, extra_n * n_embd_, true, st_);
                q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, n, st_);
            }
            if (std::exchange(r_temp_unpacked_, false)) { /* SHALE_Q38_WAVE14_FIX_BLK1_OVERLAP: disjoint idle gr_xn_ for repack */
                const size_t elems = (size_t) n * (size_t) hc_dim_;
                uint16_t* const tmp_bf16 = reinterpret_cast<uint16_t*>(gr_xn_);
                f32_to_bf16(r_, tmp_bf16, elems, st_);
                ck(cudaMemcpyAsync(r_, tmp_bf16, elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, cs(st_)), "bf16 r repack d2d");
                r_is_bf16_ = true;
            }
        }
    }
#endif
    dbg("l_last", il, r_, hc_dim_);
    if (!tap_done && df2_tail_slot >= 0) {
        const int slot = df2_tail_slot;
        const int nt = df2_->n_taps();
        if (!in_read_ && df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
            float* dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
            DFlash2Drafter::tap_hc_mean(r_, dst, (int64_t) nt * n_embd_, n_embd_, hc_, n, st_);
            tap_done = true;
        } else if (!recording_) {
            // SHALE_Q38_WAVE42_PF3K: h_df2_ring_ only retains the last kDf2Ring (2064) tokens; skip dead prefix D2H (100% bit-exact!)
            const bool skip_dead_prefix = (in_read_ && df2_read_end_pos_ > kDf2Ring && (pos_ + n) <= (df2_read_end_pos_ - kDf2Ring));
            if (!skip_dead_prefix) {
                // Prompt prefill (read() or large eval()): write HC mean into dead gr_gate_, then D2H into pinned ring. (SHALE_Q38_WAVE24_DFLASH2_IMMA: BF16-safe!)
                if (r_is_bf16_) DFlash2Drafter::tap_hc_mean_bf16(reinterpret_cast<const uint16_t*>(r_), gr_gate_, n_embd_, n_embd_, hc_, n, st_);
                else            DFlash2Drafter::tap_hc_mean(r_, gr_gate_, n_embd_, n_embd_, hc_, n, st_);
                const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
                const size_t spitch = (size_t) n_embd_ * sizeof(float);
                const int64_t p0 = pos_;
                int off = 0;
                while (off < n) {
                    const int rslot = (int) ((p0 + off) % kDf2Ring);
                    const int m = std::min(n - off, kDf2Ring - rslot);
                    float* dst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                    const float* src = gr_gate_ + (size_t) off * (size_t) n_embd_;
                    ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost, cs(st_)),
                       "df2 tap d2h");
                    off += m;
                }
                if (slot == 0) {
                    if (df2_ring_hi_ <= df2_ring_lo_ || p0 < df2_ring_lo_ || p0 > df2_ring_hi_) df2_ring_lo_ = p0;
                    df2_ring_hi_ = std::max(df2_ring_hi_, p0 + n);
                    if (df2_ring_hi_ - df2_ring_lo_ > kDf2Ring) df2_ring_lo_ = df2_ring_hi_ - kDf2Ring;
                }
                df2_ring_dirty_ = true;
            }
        }
    }
    /* SHALE_Q38_WAVE29A_GREENCTX_ASYNC: early speculative DFlash2 context ingestion right after last tap layer (e.g. L45) */
    if (tap_done && df2_tail_slot >= 0 && windowed_ && !in_read_ && !recording_ && !df2_in_replay_ &&
        df2_row_off_ == 0 && n >= 1 && n <= DFlash2Drafter::kMaxRows && gdn_pingpong_enabled()) {
        static const bool early_ctx_on = [] {
            const char* v = std::getenv("STRATA_DF2_EARLY_CTX");
            return v && v[0] != 0 && std::atoi(v) != 0;
        }();
        const int nt = df2_->n_taps();
        if (early_ctx_on && df2_tail_slot == nt - 1 &&
            (df2_->config().use_sliding_window || pos_ + n <= DFlash2Drafter::kRing)) {
            ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap early");
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap early");
            std::string err;
            if (df2_->context_async(df2_->landing(), n, pos_, err)) {
                df2_early_ctx_pos0_ = pos_;
                df2_early_ctx_n_ = n;
            }
        }
    }
}

void Qwen4::flush_df2_pending() {
    if (!df2_ || !df2_active_ || df2_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
    std::string err;
    const bool ok = (df2_pending_n_ <= DFlash2Drafter::kMaxRows)
                        ? df2_->context_async(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err)
                        : df2_->context(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err);
    if (!ok) throw std::runtime_error("DFlash2 context flush failed: " + err);
    df2_kv_max_pos_ = std::max(df2_kv_max_pos_, df2_pending_pos0_ + df2_pending_n_);
    df2_kv_foreign_ = false;
    df2_pending_n_ = 0;
}

void Qwen4::upload_df2_ring(int64_t pos0, int64_t n) {
    if (!df2_ || !df2_active_ || n <= 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "df2 ring sync");
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : kDf2Ring;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
    while (cur < end) {
        const int rslot = (int) (cur % kDf2Ring);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (kDf2Ring - rslot)});
        ck(cudaMemcpy(d_df2_stage_, h_df2_ring_ + (size_t) rslot * tap_floats,
                      (size_t) m * tap_floats * sizeof(float), cudaMemcpyHostToDevice),
           "df2 stage h2d");
        if (!df2_->context(d_df2_stage_, m, cur, err))
            throw std::runtime_error("DFlash2 prefill context failed: " + err);
        cur += m;
    }
    df2_kv_max_pos_ = std::max(df2_kv_max_pos_, end);
    df2_kv_foreign_ = false;
    df2_ring_dirty_ = false;
}

void Qwen4::on_eval_done(int64_t pos0, int n) {
    df2_early_ctx_n_ = 0;
    if (!df2_ || !df2_active_ || n <= 0) return;
    if (in_read_) return;   // Deferred to single-shot on_read_done() at end of Engine::read()!
    if (df2_ring_dirty_) {
        if (df2_pending_n_ > 0) flush_df2_pending();
        upload_df2_ring(pos0, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
        df2_pending_pos0_ = pos0;
        df2_pending_n_ = n;
    }
}

void Qwen4::on_read_done(int64_t pos0, int n) {
    df2_read_end_pos_ = 0; /* SHALE_Q38_WAVE42_PF3K */
    if (!df2_ || !df2_active_ || n <= 0) return;
    if (df2_pending_n_ > 0) flush_df2_pending();
    if (df2_ring_dirty_) upload_df2_ring(pos0, n);
}

void Qwen4::on_keep_replay(bool active) {
    in_keep_replay_ = active;
    df2_early_ctx_n_ = 0;
    if (!df2_ || !df2_active_) return;
    const size_t bytes =
        (size_t) DFlash2Drafter::kMaxRows * (size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float);
    if (active) {
        df2_in_replay_ = true;
        ck(cudaMemcpyAsync(d_df2_backup_, df2_->landing(), bytes, cudaMemcpyDeviceToDevice, cs(st_)), "df2 backup");
    } else {
        ck(cudaMemcpyAsync(df2_->landing(), d_df2_backup_, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "df2 restore");
        df2_in_replay_ = false;
    }
}

void Qwen4::on_keep(int64_t pos0, int n) {
    if (!df2_ || !df2_active_ || n <= 0) {
        df2_early_ctx_n_ = 0;
        return;
    }
    /* SHALE_Q38_WAVE29A_GREENCTX_ASYNC: reuse KV rows already ingested right after Layer 45 */
    if (df2_early_ctx_n_ > 0 && df2_early_ctx_pos0_ == pos0 && n <= df2_early_ctx_n_) {
        df2_pending_pos0_ = pos0;
        df2_pending_n_ = 0;
        df2_kv_max_pos_ = std::max(df2_kv_max_pos_, pos0 + n);
        df2_kv_foreign_ = false;
        df2_early_ctx_n_ = 0;
        return;
    }
    df2_early_ctx_n_ = 0;
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
    df2_pending_pos0_ = pos0;
    df2_pending_n_ = n;
}

bool Qwen4::gdn_pingpong_enabled() const {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    /* SHALE_Q38_WAVE4_TURBO: unlock GDN ping-pong for opt_.window <= 16 */
    if (!q4_gdn_v05_enabled() || opt_.window <= 1 || opt_.window > 16 || opt_.batch > 0 || n_gdn_ <= 0 || s_dim_ != 128)
        return false;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (!runs(il) || !blocks_[(size_t) il].gdn) continue;
        if (!blocks_[(size_t) il].wqkv_gate.p || !blocks_[(size_t) il].beta_alpha.p) return false;
    }
    return true;
#endif
}

void Qwen4::flush_pending_gdn_replay() {
    if (gdn_pending_replay_n_ <= 0) return;
    const int n = gdn_pending_replay_n_;
    const float* snap_slot = gdn_pending_snap_slot_;
    gdn_pending_replay_n_ = 0;
    gdn_pending_snap_slot_ = nullptr;
    const size_t past_n = size_t(3) * (size_t) conv_dim_;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (st_gdn_async_ && ev_gdn_async_start_ && ev_gdn_async_done_) {
        ck(cudaEventRecord((cudaEvent_t) ev_gdn_async_start_, cs(st_)), "gdn async start");
        ck(cudaStreamWaitEvent((cudaStream_t) st_gdn_async_, (cudaEvent_t) ev_gdn_async_start_, 0), "gdn async wait");
        q4_restore_small_snap(d_small_dst_ptrs_, snap_slot, small_snap_ple_n_, past_n, n_gdn_, st_gdn_async_);
        q4_gdn_replay_all_layers(gdn_qkv_log_, gdn_alpha_log_, gdn_beta_log_,
                                 d_gdn_s_ptrs_[gdn_active_bank_], n_gdn_, gdn_pp_max_win_,
                                 s_dim_, v_heads_, k_heads_, n, st_gdn_async_);
        ck(cudaEventRecord((cudaEvent_t) ev_gdn_async_done_, (cudaStream_t) st_gdn_async_), "gdn async done");
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_gdn_async_done_, 0), "gdn async join");
        return;
    }
#endif
    q4_restore_small_snap(d_small_dst_ptrs_, snap_slot, small_snap_ple_n_, past_n, n_gdn_, st_);
    q4_gdn_replay_all_layers(gdn_qkv_log_, gdn_alpha_log_, gdn_beta_log_,
                             d_gdn_s_ptrs_[gdn_active_bank_], n_gdn_, gdn_pp_max_win_,
                             s_dim_, v_heads_, k_heads_, n, st_);
}

bool Qwen4::on_keep_fast(int n, int win) {
    if (!gdn_pp_active_) return false;
    flush_pending_gdn_replay();
    gdn_replay_active_ = false;
    if (win <= 1) return true;
    if (n == win) {
        gdn_active_bank_ = 1 - gdn_active_bank_;
        if ((q4_d4_v05_mask() & 1) && d_gdn_bank_) {
            if ((decode_bubble_v06_mask() & 8) && h_gdn_bank_ && draft_) {
                *h_gdn_bank_ = gdn_active_bank_;
                gdn_bank_pending_ = true;
            } else {
                q4_set_i32(d_gdn_bank_, gdn_active_bank_, st_);
            }
        }
        return true;
    }
    const size_t past_n = size_t(3) * (size_t) conv_dim_;
    const float* snap_slot = gdn_small_snap_ + (size_t) (n - 1) * small_snap_stride_;
    static const bool defer_gdn_replay = [] {
        const char* v = std::getenv("STRATA_GDN_DEFER_REPLAY");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    /* SHALE_Q38_WAVE29A_GREENCTX_ASYNC: run GDN replay on dedicated GreenCtx SM partition so DFlash2 runs concurrently */
    if (st_gdn_gc_ && ev_gdn_gc_start_ && ev_gdn_gc_done_ && df2_ && df2_active_) {
        ck(cudaEventRecord((cudaEvent_t) ev_gdn_gc_start_, cs(st_)), "gdn gc start");
        ck(cudaStreamWaitEvent((cudaStream_t) st_gdn_gc_, (cudaEvent_t) ev_gdn_gc_start_, 0), "gdn gc wait");
        q4_restore_small_snap(d_small_dst_ptrs_, snap_slot, small_snap_ple_n_, past_n, n_gdn_, st_gdn_gc_);
        q4_gdn_replay_all_layers(gdn_qkv_log_, gdn_alpha_log_, gdn_beta_log_,
                                 d_gdn_s_ptrs_[gdn_active_bank_], n_gdn_, gdn_pp_max_win_,
                                 s_dim_, v_heads_, k_heads_, n, st_gdn_gc_);
        ck(cudaEventRecord((cudaEvent_t) ev_gdn_gc_done_, (cudaStream_t) st_gdn_gc_), "gdn gc done");
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_gdn_gc_done_, 0), "gdn gc join");
        gdn_replay_active_ = true;
    } else if (defer_gdn_replay && st_gdn_async_ && df2_ && df2_active_) {
        /* SHALE_Q38_WAVE44_TURBO: let prio_hi DFlash2 launch FIRST, then backfill prio_lo GDN replay behind select_kernel + CPU gap! */
        gdn_pending_replay_n_ = n;
        gdn_pending_snap_slot_ = snap_slot;
    } else {
        q4_restore_small_snap(d_small_dst_ptrs_, snap_slot, small_snap_ple_n_, past_n, n_gdn_, st_);
        q4_gdn_replay_all_layers(gdn_qkv_log_, gdn_alpha_log_, gdn_beta_log_,
                                 d_gdn_s_ptrs_[gdn_active_bank_], n_gdn_, gdn_pp_max_win_,
                                 s_dim_, v_heads_, k_heads_, n, st_);
    }
    on_keep_truncate(pos_ + n, n, win);
    return true;
}

bool Qwen4::tree_verify_supported() const {
    return gdn_pp_active_ && df2_ != nullptr && !is_rk4v4() && kv_ring() > 0 &&
           opt_.kv_format == KvFmt::kQ8_0 && d_gdn_bank_ != nullptr && !rows_of_ && tree_kv_buf_ != nullptr;
}

int Qwen4::block_alt_tokens(int32_t* toks, float* probs, float* top1_prob, int max_n) const {
    return (df2_ && df2_active_) ? df2_->draft_alt_tokens(toks, probs, top1_prob, max_n) : 0;
}

bool Qwen4::on_keep_tree_branch(int leaf_row, int32_t leaf_tok, int win) {
    if (!gdn_pp_active_ || tree_last_fs_ <= 0 || leaf_row < tree_last_fs_ || leaf_row >= win) return false;
    flush_pending_gdn_replay();
    gdn_replay_active_ = false;
    const int li = leaf_row - tree_last_fs_;
    if (li < 0 || li >= kTreeMaxLeaves) return false;
    // 1. Copy leaf_row's DFlash2 tap hidden state -> row 1 so on_keep(pos_, 2) feeds [anchor, leaf] into DFlash2!
    if (df2_ && df2_active_ && df2_->landing()) {
        const size_t row_f = (size_t) df2_->n_taps() * (size_t) n_embd_;
        ck(cudaMemcpyAsync(df2_->landing() + row_f, df2_->landing() + (size_t) leaf_row * row_f,
                           row_f * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "tree tap copy");
    }
    on_keep(pos_, 2);
    // 2. Restore PLE token ring at pos_+1
    if (has_ple_ && runs(ple_layer_)) {
        ple_ring_[(size_t) bound_][(size_t) ((pos_ + 1) & (kPleRing - 1))] = leaf_tok;
    }
    // 3. Restore PLE+GDN conv state after [anchor, leaf] and replay 2-step GDN [0, leaf_row] onto S_prev!
    const size_t past_n = size_t(3) * (size_t) conv_dim_;
    const float* snap_slot = gdn_small_snap_ + (size_t) leaf_row * small_snap_stride_;
    q4_restore_small_snap(d_small_dst_ptrs_, snap_slot, small_snap_ple_n_, past_n, n_gdn_, st_);
    q4_gdn_replay_branch_all_layers(gdn_qkv_log_, gdn_alpha_log_, gdn_beta_log_,
                                    d_gdn_s_ptrs_[gdn_active_bank_], n_gdn_, gdn_pp_max_win_,
                                    s_dim_, v_heads_, k_heads_, leaf_row, st_);
    // 4. Restore saved Q8 KV + indexer slot at pos_+1 across all 12 QSA layers (both VRAM ring & host UVA)
    const int ring = kv_ring();
    const int64_t p1 = pos_ + 1;
    const size_t rslot = (size_t) (p1 & (ring - 1));
    const size_t kc_b = (size_t) n_kv_ * (size_t) head_dim_;
    const size_t ks_b = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
    const size_t ir_b = (size_t) idx_dim_ * sizeof(float);
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const int qi = tree_qsa_idx_[(size_t) il];
        if (qi < 0) continue;
        Block& B = blocks_[(size_t) il];
        const uint8_t* src = tree_kv_buf_ + ((size_t) qi * (size_t) kTreeMaxLeaves + (size_t) li) * tree_kv_slot_bytes_;
        size_t off = 0;
        ck(cudaMemcpyAsync(B.k_codes + rslot * kc_b, src + off, kc_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest kc");
        if (B.d_h_k_codes) ck(cudaMemcpyAsync(B.d_h_k_codes + (size_t) p1 * kc_b, src + off, kc_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest hkc");
        off += kc_b;
        ck(cudaMemcpyAsync((uint8_t*) B.k_scales + rslot * ks_b, src + off, ks_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest ks");
        if (B.d_h_k_scales) ck(cudaMemcpyAsync((uint8_t*) B.d_h_k_scales + (size_t) p1 * ks_b, src + off, ks_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest hks");
        off += ks_b;
        ck(cudaMemcpyAsync(B.v_codes + rslot * kc_b, src + off, kc_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest vc");
        if (B.d_h_v_codes) ck(cudaMemcpyAsync(B.d_h_v_codes + (size_t) p1 * kc_b, src + off, kc_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest hvc");
        off += kc_b;
        ck(cudaMemcpyAsync((uint8_t*) B.v_scales + rslot * ks_b, src + off, ks_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest vs");
        if (B.d_h_v_scales) ck(cudaMemcpyAsync((uint8_t*) B.d_h_v_scales + (size_t) p1 * ks_b, src + off, ks_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest hvs");
        off += ks_b;
        if (B.idx_block > 0 && B.idx_raw_ring) {
            const size_t ir_slot = (size_t) (p1 & (kIdxRawRing - 1));
            ck(cudaMemcpyAsync(B.idx_raw_ring + ir_slot * (size_t) idx_dim_, src + off, ir_b, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest ir"); off += ir_b;
            if (idx_pool_i8_ && B.idx_pool && B.idx_pool_s) {
                const size_t blk = (size_t) (p1 / B.idx_block);
                ck(cudaMemcpyAsync(static_cast<uint8_t*>(B.idx_pool) + blk * (size_t) idx_dim_, src + off, (size_t) idx_dim_, cudaMemcpyDeviceToDevice, cs(st_)), "tree rest ip"); off += (size_t) idx_dim_;
                ck(cudaMemcpyAsync(B.idx_pool_s + blk, src + off, sizeof(uint16_t), cudaMemcpyDeviceToDevice, cs(st_)), "tree rest ips");
            }
        }
    }
    on_keep_truncate(pos_ + 2, 2, win);
    return true;
}

bool Qwen4::keep_bank_copy(void** dst_dev, const void** src_host) const {
    if (!gdn_bank_pending_ || !d_gdn_bank_ || !h_gdn_bank_) return false;
    *dst_dev = d_gdn_bank_;
    *src_host = h_gdn_bank_;
    return true;
}

void Qwen4::clear_keep_bank_pending() {
    gdn_bank_pending_ = false;
}

void Qwen4::flush_keep_bank_pending() {
    if (!gdn_bank_pending_) return;
    gdn_bank_pending_ = false;
    if (d_gdn_bank_) q4_set_i32(d_gdn_bank_, gdn_active_bank_, st_);
}

void Qwen4::on_state_barrier() {
    flush_pending_gdn_replay();
    if (!gdn_pp_active_ || gdn_active_bank_ == 0) return;
    const size_t s_n = (size_t) v_heads_ * (size_t) s_dim_ * (size_t) s_dim_;
    q4_gdn_copy_bank(d_gdn_s_ptrs_[0], d_gdn_s_ptrs_[1], n_gdn_, s_n, st_);
    gdn_active_bank_ = 0;
    gdn_bank_pending_ = false;
    if (h_gdn_bank_) *h_gdn_bank_ = 0;
    if ((q4_d4_v05_mask() & 1) && d_gdn_bank_) q4_set_i32(d_gdn_bank_, 0, st_);
}

void Qwen4::on_reset() {
    gdn_pending_replay_n_ = 0;
    gdn_pending_snap_slot_ = nullptr;
    gdn_active_bank_ = 0;
    gdn_bank_pending_ = false;
    dec_cold_cache_needs_clear_ = true;
    dec_cache_max_pos_ = 0;
    if (h_gdn_bank_) *h_gdn_bank_ = 0;
    if (gdn_pp_active_ && (q4_d4_v05_mask() & 1) && d_gdn_bank_) q4_set_i32(d_gdn_bank_, 0, st_);
    for (Block& B : blocks_) {
        B.h_kv_synced = 0;
        B.ring_wrapped = false;
    }
    cancel_async_draft();
    df2_early_ctx_n_ = 0;
    gdn_replay_active_ = false;
    if (df2_ && df2_active_) {
        df2_->reset();
        df2_pending_pos0_ = 0;
        df2_pending_n_ = 0;
        df2_ring_dirty_ = false;
        df2_kv_foreign_ = false;
        df2_kv_max_pos_ = 0;
        df2_ring_lo_ = 0;
        df2_ring_hi_ = 0;
    }
    if (basinkv_) basinkv_->reset_all(st_);
}

// DFlash2 at run time.  Off: no hidden-tap capture in the layers (and no fusion disabled for it), no tap flush or
// ring upload, no drafter pass -- the forward is the plain one, the same launches as --no-dflash2.  The drafter's
// memory stays; re-arming costs nothing until its taps are captured again.
void Qwen4::on_output_soa_repacked(int mode) { /* SHALE_Q38_WAVE28_SHARED_TILE_HEAD: sync Tile32 SoA IMMA LM Head to full or tile32-indexed shared DFlash2 */
    if (!df2_ || df2_->uses_own_head() || (!df2_->uses_tile32_shared_head() && df2_->head_rows() != n_vocab_)) return;
    const int df2_mode = (mode == 1 && df2_->uses_tile32_shared_head()) ? 4 : mode;
    std::string err;
    if (!df2_->set_head_soa(df2_mode, err))
        throw std::runtime_error("DFlash2 set_head_soa failed: " + err);
    std::fprintf(stderr, "strata-poly: DFlash2 shared output.weight upgraded to Tile32 SoA (dhead_soa=%d, rows=%lld, 0 B extra VRAM)\n",
                 df2_mode, (long long) df2_->head_rows());
}

void Qwen4::set_df2_active(bool on) {
    if (!on) cancel_async_draft();
    df2_active_ = on;
    if (!on) {
        df2_pending_pos0_ = 0;
        df2_pending_n_ = 0;
        df2_early_ctx_n_ = 0;
        df2_ring_dirty_ = false;
        df2_in_replay_ = false;
        gdn_replay_active_ = false;
    }
}

/* SHALE_Q38_WAVE29A_GREENCTX_ASYNC: shared launch helper for GreenCtx + non-blocking async DFlash2 */
bool Qwen4::launch_df2_common(int32_t token, int& nd_out) {
    nd_out = 0;
    if (!df2_ || !df2_active_) return false;
    static const int df2_max_d_env = [] {
        const char* v = std::getenv("STRATA_DF2_MAX_D");
        return (v && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    int nd = std::min(room, df2_->block_size() - 1);
    if (df2_max_d_env >= 1 && df2_max_d_env < nd) nd = df2_max_d_env;
    if (nd < 1) return false;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    void* gc_override = (gdn_replay_active_ && st_df2_gc_) ? st_df2_gc_ : nullptr;
    gdn_replay_active_ = false;
    df2_->set_launch_stream(gc_override);
    void* active_st = df2_->active_stream();

    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (df2_pending_n_ > 0) {
        if (df2_pending_pos0_ + df2_pending_n_ == pos_) {
            ck(cudaStreamWaitEvent(cs(active_st), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
            n_new = df2_pending_n_;
            pos0 = df2_pending_pos0_;
            taps = df2_->landing();
        }
        df2_pending_n_ = 0;
    }

    if (supports_spec_reject() && block_draft_spec_.temperature > 0.0f && gpu_sample_.d_draft_slots) {
        DFlash2Drafter::SpecParams sp{}; /* SHALE_Q38_WAVE41_T07_TURBO */
        sp.temperature = block_draft_spec_.temperature;
        sp.top_p = block_draft_spec_.top_p;
        sp.min_p = block_draft_spec_.min_p;
        sp.top_k = block_draft_spec_.top_k;
        sp.penalty_repeat = block_draft_spec_.penalty_repeat;
        sp.penalty_freq = block_draft_spec_.penalty_freq;
        sp.penalty_present = block_draft_spec_.penalty_present;
        sp.pen_ids = block_draft_spec_.pen_ids;
        sp.pen_cnt = block_draft_spec_.pen_cnt;
        sp.n_pen = block_draft_spec_.n_pen;
        sp.prob_mode = block_draft_spec_.prob_mode;
        for (int i = 0; i < DFlash2Drafter::kMaxDrafts; ++i) {
            sp.u[i] = block_draft_spec_.u[i];
            sp.win_drop[i] = block_draft_spec_.win_drop[i];
        }
        df2_->set_spec_params(sp, gpu_sample_.d_draft_slots);
    } else {
        df2_->clear_spec_params();
    }

    std::string err;
    if (!df2_->draft_launch(taps, n_new, pos0, token, err))
        throw std::runtime_error("DFlash2 draft_launch failed: " + err);
    if (n_new > 0) {
        df2_kv_max_pos_ = std::max(df2_kv_max_pos_, pos0 + n_new);
        df2_kv_foreign_ = false;
    }
    nd_out = nd;
    return true;
}

bool Qwen4::prefetch_draft_async(int32_t token) {
    if (!df2_ || !df2_active_) {
        flush_pending_gdn_replay();
        return false;
    }
    cancel_async_draft();
    int nd = 0;
    if (!launch_df2_common(token, nd)) {
        flush_pending_gdn_replay();
        return false;
    }
    df2_async_in_flight_ = true;
    df2_async_anchor_ = token;
    df2_async_pos_ = pos_;
    df2_async_nd_ = nd;
    /* SHALE_Q38_WAVE44_TURBO: DFlash2 prio_hi is now queued on s14; launch prio_lo GDN replay right behind it! */
    flush_pending_gdn_replay();
    return true;
}

void Qwen4::cancel_async_draft() {
    if (!df2_async_in_flight_) return;
    df2_async_in_flight_ = false;
    df2_async_anchor_ = -1;
    df2_async_pos_ = -1;
    df2_async_nd_ = 0;
    if (df2_) {
        std::string err;
        (void) df2_->draft_finish(nullptr, nullptr, err);
    }
}

void Qwen4::guess_block(int32_t token) {
    block_n_ = 0;
    if (!df2_ || !df2_active_) return;
    int nd = 0;
    if (df2_async_in_flight_) {
        if (df2_async_anchor_ == token && df2_async_pos_ == pos_) {
            nd = df2_async_nd_;
            df2_async_in_flight_ = false;
            df2_async_anchor_ = -1;
            df2_async_pos_ = -1;
            df2_async_nd_ = 0;
        } else {
            cancel_async_draft();
            if (!launch_df2_common(token, nd)) return;
        }
    } else {
        if (!launch_df2_common(token, nd)) {
            flush_pending_gdn_replay();
            return;
        }
        flush_pending_gdn_replay();
    }
    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    std::string err;
    if (!df2_->draft_finish(toks, probs, err))
        throw std::runtime_error("DFlash2 draft_finish failed: " + err);
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
}

void Qwen4::output_rows(int first, int rows, float* h) {
    gr_read(out_hc_, r_ + (size_t) first * (size_t) hc_dim_, h, nullptr, nullptr, rows);
}

// ---- MoE Routing & Shared Expert (same math as Qwen3.5) ----

void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}

bool Qwen4::route_card(int il, int n, int32_t* ids, float* w) {
    /* SHALE_Q38_WAVE57_GPU_BIASED_ROUTE: 0-Spill GPU tiered cache-bias + exact-top-K for decode windows (n <= 16);
       long prompt batches (n > 16) stay 100% unbiased to guarantee exact NIAH 3/3 recall! */
#if !defined(STRATA_GPU_METAL)
    if (opt_.cache_bias > 0.f && n <= 16 && d_res_mask_ && il >= 0 && il < n_layer_) {
        route_rows_biased_sm75(rl_, d_res_mask_ + (size_t) il * res_mask_words_,
                               n_expert_, n_used_, n, cache_bias_for_layer(il), cache_bias_exact_top(),
                               ids, w, st_);
        return true;
    }
#endif
    route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
    return true;
}

bool Qwen4::route_card_group(int, int n, int32_t* ids, float* w, void* group_buf) {
    return route_rows_and_group_sm75(rl_, n_expert_, n_used_, n, ids, w, group_buf, st_);
}

bool Qwen4::route_card_group_lpt(int, int n, int32_t* ids, float* w, void* group_buf, void* zero_out, int n_embd) {
    return route_rows_and_group_lpt_sm75(rl_, n_expert_, n_used_, n, ids, w, group_buf, zero_out, n_embd, st_);
}

bool Qwen4::fuse_sh_gate(const Layer& L, int il, int n) const {
#if defined(STRATA_GPU_METAL)
    (void) L;
    (void) il;
    (void) n;
    return false;
#else
    if (ahead_slots_ > 0 || n >= kStageRows || il < 0 || il >= (int) blocks_.size()) return false;
    const Dev& g = L.gate_inp;
    const Dev& s = blocks_[(size_t) il].sh_gate_inp;
    return g.p && s.p && g.type == s.type && (g.type == kTypeF32 || g.type == kTypeBF16) &&
           g.n_in == s.n_in && g.scale == 1.0f && s.scale == 1.0f;
#endif
}

void Qwen4::router_scores(const Layer& L, int n) {
    const int il = (int) (&L - layers_.data());
    if (fuse_sh_gate(L, il, n)) {
        lin_pair(L.gate_inp, blocks_[(size_t) il].sh_gate_inp, xn_, rl_, sg_, n, xq_);
        return;
    }
    Engine::router_scores(L, n);
}

void Qwen4::moe_shared(const Layer& L, int il, int n) {
#if !defined(STRATA_GPU_METAL)
    const bool q_down = L.sh_down.p && L.sh_down.type != kTypeF32 && L.sh_down.type != kTypeBF16 &&
                        !(mmq_ && n >= kStageRows && Mmq::fits((int) L.sh_down.type, L.sh_down.n_out, L.sh_down.n_in)) &&
                        (n_ff_shexp_ % 32 == 0);
    if (q_down && n >= 1 && n <= 8 && (q4_gr_v05_mask() & 8) && xq_ && gr_q8_cnt_ &&
        L.sh_gate.p && L.sh_up.p &&
        (int) L.sh_gate.type == 8 && (int) L.sh_up.type == 8 &&
        L.sh_gate.soa == 2 && L.sh_up.soa == 2 &&
        L.sh_gate.scale == 1.0f && L.sh_up.scale == 1.0f &&
        L.sh_gate.n_in == n_embd_ && L.sh_up.n_in == n_embd_ &&
        L.sh_gate.n_out == n_ff_shexp_ && L.sh_up.n_out == n_ff_shexp_ &&
        q4_shexp_q8_soa_swiglu_q8_1(L.sh_gate.p, L.sh_up.p, xq_, h_, q8_, gr_q8_cnt_,
                                    n_embd_, n_ff_shexp_, n, clamp_shexp_[(size_t) il], st_)) {
        lin(L.sh_down, h_, fo_, n, q8_);
    } else {
        const Dev* ws[2] = {&L.sh_gate, &L.sh_up};
        float* ys[2] = {g_, u_};
        if (!lin_mixed(ws, ys, 2, n)) {
            if (n >= kStageRows && (pf_m4_fuse_mask() & 4)) {
                lin_xn_prompt(L.sh_gate, g_, n);
                lin_xn_prompt(L.sh_up, u_, n);
            } else {
                lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, n < kStageRows ? xq_ : nullptr);
            }
        }
        if (q_down) {
            q4_swiglu_clamp_q8_1(g_, u_, q8_, n_ff_shexp_, n, clamp_shexp_[(size_t) il], st_);
            lin(L.sh_down, h_, fo_, n, q8_);
        } else {
            swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
            clear_xh_f16();
            lin(L.sh_down, h_, fo_, n);
        }
    }
    /* SHALE_Q38_WAVE21_GDN_SHEXP_COAL: fused Q4_K sh_gate_inp + mul_sigmoid (3 launches -> 1) + always pass xq_ in fallback! */
    const Dev& shg = blocks_[(size_t) il].sh_gate_inp;
    const bool shg_fused = !fuse_sh_gate(L, il, n) && !moe_sum_later(n) && n < kStageRows && xq_ != nullptr &&
                           shg.p && shg.type == 12u && shg.soa == 0 && shg.scale == 1.0f &&
                           q4_shexp_q4k_gate_mul(shg.p, xq_, fo_, sg_, n_embd_, n, st_);
    if (!shg_fused) {
        if (!fuse_sh_gate(L, il, n)) lin(shg, xn_, sg_, n, n < kStageRows ? xq_ : nullptr);
        if (!moe_sum_later(n)) {
            if (moe_batch_gate_fuse_ && n >= kStageRows) moe_shared_gate_ = sg_;
            else mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
        }
    }
#else
    lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
    const bool q_down = (!std::isfinite(clamp_shexp_[(size_t) il]) || clamp_shexp_[(size_t) il] <= 0.f) &&
                        n < kStageRows && L.sh_down.p &&
                        L.sh_down.type != kTypeF32 && L.sh_down.type != kTypeBF16 && (n_ff_shexp_ % 32 == 0);
    if (q_down) {
        kernels::native_swiglu_quantize_q8_1(g_, u_, q8_, n_ff_shexp_, n, st_);
        lin(L.sh_down, h_, fo_, n, q8_);
    } else {
        swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n);
    }
    q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
#endif
}

// ---- 4-Stream MTP Draft Block (blk.40) ----

void Qwen4::draft_input_q4(const int32_t* tokens, int64_t row, const float* h, int n, bool synced_metal) {
    const size_t e = (size_t) n_embd_;
#if defined(STRATA_GPU_METAL)
    float* direct_cur = (synced_metal && n < kStageRows) ? static_cast<float*>(gpu::host_view(cur_)) : nullptr;
#else
    (void) synced_metal;
    float* direct_cur = nullptr;
#endif
    if (direct_cur) {
        for (int t = 0; t < n; ++t) input(tokens[t], row + t, direct_cur + (size_t) t * e);
    } else if (recording_) {
        if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
        else ck(cudaMemcpyAsync(cur_, h_r_, (size_t) n * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
    } else {
        if (!ev_hr_) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_hr_ = ev;
        } else {
            ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
        }
        const auto one = [&](int t) { input(tokens[t], row + t, h_r_ + (size_t) t * e); };
        if (n >= 64 && workers_) {
            for (int t = 0; t < n; ++t)
                if ((tokens[t] < 0 || tokens[t] >= n_vocab_) && !image_at(row + t))
                    throw std::runtime_error("a token id is outside the vocabulary");
            workers_->run(n, one);
        } else {
            for (int t = 0; t < n; ++t) one(t);
        }
        if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
        else ck(cudaMemcpyAsync(cur_, h_r_, (size_t) n * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
        ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    }

    // gr_xn_ is sized >= max(buf_rows_, 2) * hc_dim_, holding n * hc_ rows of 2*n_embd_ floats when n <= max(1, buf_rows_/2).
    // lin() enters the prompt MMQ path whenever rows >= kStageRows, which requires prompt/work buffers not to be lent
    // to the expert cache. When prompt_lent_ || work_lent_ (e.g. a prompt of < kStageRows tokens or keep() on an 8-16 GB
    // card), keep each lin() call strictly below kStageRows (chunked by <= 8, matching native_mmvq's 8-row tile).
    q4_mtp_eh_concat(cur_, h, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, n, rms_eps_, st_);
    const int total_s = n * hc_;
    if (total_s <= rows_ && !(prompt_lent_ || work_lent_)) {
        lin(d_proj_, gr_xn_, r_, total_s);
    } else {
        const int chunk = std::max(1, std::min({8, kStageRows - 1, rows_}));
        for (int s = 0; s < total_s; s += chunk) {
            const int ms = std::min(chunk, total_s - s);
            lin(d_proj_, gr_xn_ + (size_t) s * (size_t) (2 * n_embd_), r_ + (size_t) s * e, ms);
        }
    }
    gr_read(blocks_[(size_t) n_layer_].hc_attn, r_, xn_, xq_, gr_inj_attn_, n);
}

void Qwen4::block_attend(int64_t pos, int n) { attn(blocks_[(size_t) n_layer_], n_layer_, pos, n); }

void Qwen4::block_rows(int64_t pos, int n) {
    Block& B = blocks_[(size_t) n_layer_];
    if (B.idx_block > 0 && !basinkv_on()) {
        lin(B.idx_k_proj, xn_, idx_kraw_, n);
        idx_store_pool(B, pos, n);
    }
    attn_store(B, pos, n);
}

void Qwen4::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t dh = (size_t) hc_dim_;
    if (block_layer_ && first < n) {
        const int step_cap = std::max(1, std::min(buf_rows_ / 2, std::max(1, rows_ / hc_)));
        for (int at = first; at < n; at += step_cap) {
            const int m = std::min(step_cap, n - at);
            draft_input_q4(tokens + at, pos_ + at, hn_ + (size_t) at * dh, m);
            block_rows(pos_ + at, m);
        }
    }
    copy2(hn_ + (size_t) n * dh, hn_, hc_dim_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

// Shale v0.3 Arch 3A-Plus: draft_rows(first, n) may be recorded once per (first, n) and replayed when it is a single
// chunk whose launches read every position from at_: the indexer's small-row pool (q4_idx_store_pool with at), the
// KV store (store_*_at) straight into the hot ring, and lin() below kStageRows rows (no prompt MMQ path).
bool Qwen4::draft_rows_graph_ok(int first, int n) {
    if (!block_layer_ || first >= n || basinkv_on() || rows_of_) return false;
    const int m = n - first;
    const int step_cap = std::max(1, std::min(buf_rows_ / 2, std::max(1, rows_ / hc_)));
    if (m > step_cap || m * hc_ >= kStageRows || m >= kStageRows) return false;
    const Block& B = blocks_[(size_t) n_layer_];
    if (B.idx_block > 0 && m > kIdxRawRing - B.idx_block) return false;
    const int64_t pos = pos_ + first;
    // Shale v0.3.5: allow graphed draft_rows() after earlier screenshots in the conversation;
    // only skip graph capture when an image actually overlaps this window's rotary/block positions.
    if (!images_.empty()) {
        const int64_t pad_back = B.idx_block > 0 ? (B.idx_block - 1) : 0;
        for (const Image& im : images_) {
            if (im.at < pos + m && im.at + im.n > pos - pad_back) return false;
        }
    }
    if (kv_ring() > 0) {
        if (!uva_qsa_direct(B) && !mtp_ring_window_active(B) && !hot_ring_direct(B, pos, m)) return false;
        if (pos < prefetched_m_) prefetched_il_ = -1;   // attn_store()'s host bookkeeping for the hot ring
    }
    return true;
}

void Qwen4::draft_step(int32_t token, int i) { (void) draft_step_picks(token, i, nullptr); }

bool Qwen4::draft_step_picks(int32_t token, int i, Likeliest* out) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + hc_dim_;
    draft_input_q4(&token, pos_ + i, i == 0 ? hn_ : own, 1, /*synced_metal=*/true);
    block_attend(pos_ + i, 1);
    gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, 1);
    moe_router(L, 1);
#if defined(STRATA_GPU_METAL)
    const bool draft_card = all_cached() && card_moe(1) && L.card != 0 &&
                            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                            kernels::native_mmvq_ids_supported((int) L.u_type) &&
                            kernels::native_mmvq_ids_supported((int) L.d_type);
#else
    const bool draft_card = decode_graph_sm75() && all_cached() && card_moe(1) && L.card != 0 &&
                            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                            kernels::native_mmvq_ids_supported((int) L.u_type) &&
                            kernels::native_mmvq_ids_supported((int) L.d_type);
#endif
    if (!draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;
    if (!(draft_card && moe_card(L, n_layer_, 1))) {
        if (moe_sum_later(1)) mul_sigmoid(fo_, sg_, n_embd_, 1, 1, true, st_);
        if (draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        if (moe(L, n_layer_, 1)) moe_add(1);
    }
#if !defined(STRATA_GPU_METAL)
    if (std::exchange(moe_left_, false)) {
        if (std::exchange(moe_left_persistent_, false)) {
            q4_moe_persistent_gr_write(r_, fo_, sg_, d_, gr_inj_ffn_, nullptr, 0,
                                       n_embd_, hc_, 1, moe_left_det_, st_);
        } else {
            q4_moe_combine_gr_write(r_, fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, gr_inj_ffn_,
                                    nullptr, 0, n_embd_, n_used_, hc_, 1, st_);
        }
    } else
#endif
    {
        q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, 1, st_);
    }
    // Save raw 4-stream residual for next chained draft step (i + 1)
    copy2(r_, own, hc_dim_, nullptr, nullptr, 0, st_);
    // Final MTP head collapses 4 streams via nextn.hc_head_* then projects via shared output.weight
    gr_read(d_hc_head_, r_, xn_, xq_, nullptr, 1);
    if (mtp_head_q4_) {
        if (mtp_head_split22_) {
            Likeliest* dst = out ? out : h_guess_;
            const bool pass_spec = gpu_sample_.ready && kernels::spec_reject_enabled() &&
                                   gpu_sample_.d_draft_spec && gpu_sample_.h_draft_spec &&
                                   gpu_sample_.d_draft_slots && gpu_sample_.h_draft_spec->temperature > 0.0f;
            q4_draft_head_split22_pick(mtp_head_q4_, xn_, mtp_head_q4_act_, logits_, n_embd_, mtp_head_rows_,
                                       output_.scale, dst, st_,
                                       pass_spec ? gpu_sample_.d_draft_spec : nullptr,
                                       pass_spec ? mtp_dvocab_ : nullptr,
                                       pass_spec ? gpu_sample_.d_draft_slots : nullptr);
            return true;
        }
        q4_draft_head_gemv(mtp_head_q4_, xn_, mtp_head_q4_act_, logits_, n_embd_, mtp_head_rows_, 1, output_.scale, st_);
        finish_logits(logits_, 1);
        return false;
    }
    Dev head = draft_head_dev();   // output_, or the compact --draft-vocab-file head
    lin(head, xn_, logits_, 1, xq_);
    finish_logits(logits_, 1);
    return false;
}

// ---- State & Cache Serialization (Conversations / Checkpoints) ----

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.has_ple && B.ple_hist) {
        const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
        ck(cudaMemcpyAsync(dst + (size_t) (B.ple_hist - state_) * sizeof(float), B.ple_hist, ple_n * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "save ple_hist");
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = (pos >= s + 1) ? rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] : ple_eos_;
        std::memcpy(dst + state_n_ * sizeof(float) + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
    }
    if (B.past) {
        const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
        ck(cudaMemcpyAsync(dst + (size_t) (B.past - state_) * sizeof(float), B.past, n * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "save gdn state");
    }
    if (!B.gdn && B.idx_block > 0 && B.idx_raw_ring) {
        uint8_t* edst = dst + state_n_ * sizeof(float) + B.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const int tail = (int) (pos % B.idx_block);
        std::memset(edst, 0, (size_t) (B.idx_block - 1) * row_b);
        for (int k = 0; k < tail; ++k) {
            const int64_t p = pos - tail + k;
            const int slot = (int) (p & (kIdxRawRing - 1));
            ck(cudaMemcpyAsync(edst + (size_t) k * row_b, B.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                               cudaMemcpyDeviceToHost, cs(st_)), "save idx raw tail");
        }
    }
}

void Qwen4::save_extra_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.has_ple && B.ple_hist) {
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = (pos >= s + 1) ? rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] : ple_eos_;
        std::memcpy(dst + state_n_ * sizeof(float) + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
    }
    if (!B.gdn && B.idx_block > 0 && B.idx_raw_ring) {
        uint8_t* edst = dst + state_n_ * sizeof(float) + B.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const int tail = (int) (pos % B.idx_block);
        std::memset(edst, 0, (size_t) (B.idx_block - 1) * row_b);
        for (int k = 0; k < tail; ++k) {
            const int64_t p = pos - tail + k;
            const int slot = (int) (p & (kIdxRawRing - 1));
            ck(cudaMemcpyAsync(edst + (size_t) k * row_b, B.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                               cudaMemcpyDeviceToHost, cs(st_)), "save idx raw tail");
        }
    }
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    /* SHALE_Q38_WAVE53C_3TIER_V3: discard any dangling deferred GDN replay from prior request & sync async stream */
    gdn_pending_replay_n_ = 0;
    gdn_pending_snap_slot_ = nullptr;
    gdn_replay_active_ = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (st_gdn_async_) ck(cudaStreamSynchronize((cudaStream_t) st_gdn_async_), "load extra gdn async");
    if (st_gdn_gc_) ck(cudaStreamSynchronize((cudaStream_t) st_gdn_gc_), "load extra gdn gc");
#endif
    gdn_active_bank_ = 0;
    gdn_bank_pending_ = false;
    dec_cold_cache_needs_clear_ = true;
    dec_cache_max_pos_ = 0;
    if (h_gdn_bank_) *h_gdn_bank_ = 0;
    if (gdn_pp_active_ && (q4_d4_v05_mask() & 1) && d_gdn_bank_) q4_set_i32(d_gdn_bank_, 0, st_);
    if (has_ple_ && runs(ple_layer_)) {
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        std::memcpy(prev, src + ple_extra_off_, (size_t) n_prev * sizeof(int32_t));
        auto& rg = ple_ring_[(size_t) bound_];
        rg.fill(ple_eos_);
        for (int s = 0; s < n_prev; ++s)
            if (pos >= s + 1) rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] = prev[s];
    }
    bool copied = false;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.gdn || B.idx_block <= 0 || !B.idx_raw_ring) continue;
        const uint8_t* esrc = src + B.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const int tail = (int) (pos % B.idx_block);
        for (int k = 0; k < tail; ++k) {
            const int64_t p = pos - tail + k;
            const int slot = (int) (p & (kIdxRawRing - 1));
            h2d(B.idx_raw_ring + (size_t) slot * idx_dim_, esrc + (size_t) k * row_b, row_b);
            copied = true;
        }
    }
    if (copied) ck(cudaStreamSynchronize(cs(st_)), "load extra");
    if (df2_ && df2_active_) {
        df2_pending_pos0_ = 0;
        df2_pending_n_ = 0;
        df2_ring_dirty_ = false;
        if (df2_kv_foreign_ || pos <= 0 || pos > df2_kv_max_pos_) {
            df2_->reset();
            df2_kv_foreign_ = false;
            df2_kv_max_pos_ = 0;
            df2_ring_lo_ = 0;
            df2_ring_hi_ = 0;
        } else {
            // Same-conversation prefix hit / rollback: preserve valid KV ring slots < pos,
            // and restore any wrapped-over tail positions still resident in pinned h_df2_ring_.
            const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : kDf2Ring;
            const int64_t win_lo = std::max<int64_t>(0, pos - keep);
            const int64_t wrapped_hi = df2_kv_max_pos_ - kDf2Ring;
            if (wrapped_hi > win_lo && df2_ring_lo_ < df2_ring_hi_) {
                const int64_t r_lo = std::max(win_lo, df2_ring_lo_);
                const int64_t r_hi = std::min({pos, df2_ring_hi_, wrapped_hi + 16});
                if (r_lo < r_hi) upload_df2_ring(r_lo, r_hi - r_lo);
            }
            df2_kv_max_pos_ = pos;
        }
    }
    if (basinkv_) {
        basinkv_->truncate_all((int32_t) pos, st_);
        return;
    }
    sync_hot_ring(pos);
}

void Qwen4::sync_hot_ring(int64_t pos) {
    const int ring = kv_ring();
    if (ring <= 0) return;
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "sync_hot_ring kv_stream");
    prefetched_il_ = -1;
    if (pos <= 0) return;
    cover(pos);
    const int64_t hot_lo = std::max<int64_t>(0, pos - ring);
    const int kv_stride = n_kv_ * head_dim_;
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const int nb = kv_stride / 32;
        for (const Block& B : blocks_) {
            if (!B.h_k_q4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                const int chunk = std::min(m, q4_stage_srows_);
                ck(cudaMemcpy(q4_stage_k_, (const uint8_t*) B.h_k_q4 + (size_t) r * q4_row,
                              (size_t) chunk * q4_row, cudaMemcpyHostToDevice), "sync_hot_ring k_q4");
                ck(cudaMemcpy(q4_stage_v_, (const uint8_t*) B.h_v_q4 + (size_t) r * q4_row,
                              (size_t) chunk * q4_row, cudaMemcpyHostToDevice), "sync_hot_ring v_q4");
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                r += chunk;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0 || is_rk4v4()) {
        const bool rk4 = is_rk4v4();
        const size_t k_crow = rk4 ? (size_t) (kv_stride / 2) : (size_t) kv_stride;
        const size_t k_srow = rk4 ? (size_t) (kv_stride / 64) * sizeof(uint16_t)
                                  : (size_t) (kv_stride / 32) * sizeof(uint16_t);
        const size_t v_crow = rk4 ? (size_t) (kv_stride / 2) : (size_t) kv_stride;
        const size_t v_srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (Block& B : blocks_) {
            if (!B.k_codes || !B.h_k_codes) continue;
            const int64_t copy_end = std::min(pos, B.h_kv_synced);
            for (int64_t r = hot_lo; r < copy_end; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(copy_end - r, ring - p0);
                ck(cudaMemcpy((uint8_t*) B.k_codes + (size_t) p0 * k_crow, (const uint8_t*) B.h_k_codes + (size_t) r * k_crow,
                              (size_t) m * k_crow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.k_scales + (size_t) p0 * k_srow, (const uint8_t*) B.h_k_scales + (size_t) r * k_srow,
                              (size_t) m * k_srow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.v_codes + (size_t) p0 * v_crow, (const uint8_t*) B.h_v_codes + (size_t) r * v_crow,
                              (size_t) m * v_crow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.v_scales + (size_t) p0 * v_srow, (const uint8_t*) B.h_v_scales + (size_t) r * v_srow,
                              (size_t) m * v_srow, cudaMemcpyHostToDevice), "sync_hot_ring");
                r += m;
            }
            if (pos <= ring) B.ring_wrapped = false;
        }
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (Block& B : blocks_) {
            if (!B.keys || !B.h_keys) continue;
            const int64_t copy_end = std::min(pos, B.h_kv_synced);
            for (int64_t r = hot_lo; r < copy_end; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(copy_end - r, ring - p0);
                ck(cudaMemcpy((uint8_t*) B.keys + (size_t) p0 * row, (const uint8_t*) B.h_keys + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.vals + (size_t) p0 * row, (const uint8_t*) B.h_vals + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring");
                r += m;
            }
            if (pos <= ring) B.ring_wrapped = false;
        }
    }
}

size_t Qwen4::card_row_bytes() const {
    if (basinkv_on()) return (size_t) n_attn_ * 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    size_t kv_b = 0;
    if (opt_.kv_format == KvFmt::kQ4_0)
        kv_b = (size_t) n_attn_ * 2 * (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    else if (is_rk4v4())
        kv_b = (size_t) n_attn_ *
               ((size_t) n_kv_ * (head_dim_ / 2) * 2 +
                (size_t) n_kv_ * (head_dim_ / 64) * sizeof(uint16_t) +
                (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else if (opt_.kv_format == KvFmt::kQ8_0)
        kv_b = (size_t) n_attn_ * 2 * ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else
        kv_b = (size_t) n_attn_ * 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    // One idx_pool slot per row that ends an idx_block (DeepSeek4 pattern).
    const size_t idx_b = (size_t) n_qsa_ * idx_pool_block_bytes();
    return kv_b + idx_b;
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "save rows kv_stream");
    if (n == 0) return;

    if (basinkv_on()) {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), bytes = (size_t) n * row;
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            basinkv_->export_rows_f16(B.basin_layer, (int32_t) first, (int32_t) n,
                                      (uint16_t*) dst, (uint16_t*) (dst + bytes), st_);
            dst += 2 * bytes;
        }
        return;
    }

    const int ring = kv_ring();
    if (ring > 0 && (opt_.kv_format == KvFmt::kQ8_0 || is_rk4v4() || opt_.kv_format == KvFmt::kFp16)) {
        bool flushed = false;
        const int64_t need = std::min<int64_t>(first + n, ring);
        for (Block& B : blocks_) {
            if (!B.gdn && B.h_kv_synced < need) {
                flush_block_to_host(B, need);
                flushed = true;
            }
        }
        if (flushed) ck(cudaStreamSynchronize(cs(st_)), "save rows lazy flush");
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        for (const Block& B : blocks_) {
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_k_q4 + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_v_q4 + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.k_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows k_q4"); dst += bytes;
                ck(cudaMemcpy(dst, (const uint8_t*) B.v_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows v_q4"); dst += bytes;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0 || is_rk4v4()) {
        const bool rk4 = is_rk4v4();
        const size_t k_crow = rk4 ? (size_t) n_kv_ * (head_dim_ / 2) : (size_t) n_kv_ * head_dim_;
        const size_t k_srow = rk4 ? (size_t) n_kv_ * (head_dim_ / 64) * sizeof(uint16_t)
                                  : (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t v_crow = rk4 ? (size_t) n_kv_ * (head_dim_ / 2) : (size_t) n_kv_ * head_dim_;
        const size_t v_srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc_k = (!rk4 && kv_rs_) ? kv_rs_ : k_crow;
        const size_t ps_k = (!rk4 && kv_rs_) ? kv_rs_ / 32 * sizeof(uint16_t) : k_srow;
        const size_t pc_v = (!rk4 && kv_rs_) ? kv_rs_ : v_crow;
        const size_t ps_v = (!rk4 && kv_rs_) ? kv_rs_ / 32 * sizeof(uint16_t) : v_srow;
        const auto save_vram_ring = [&](const void* cache, int mring, size_t width) {
            const int64_t valid_lo = std::max<int64_t>(first, first + n - mring);
            if (valid_lo > first) {
                std::memset(dst, 0, (size_t) (valid_lo - first) * width);
                dst += (size_t) (valid_lo - first) * width;
            }
            for (int64_t r = valid_lo; r < first + n; ) {
                const int p0 = (int) (r % mring);
                const int step = (int) std::min<int64_t>(first + n - r, mring - p0);
                ck(cudaMemcpy(dst, (const uint8_t*) cache + (size_t) p0 * width, (size_t) step * width,
                              cudaMemcpyDeviceToHost), "save rows mtp ring");
                dst += (size_t) step * width;
                r += step;
            }
        };
        const auto save = [&](const void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy(dst, (const uint8_t*) cache + at, (size_t) n * width);
            else copy_rows(dst, width, (const uint8_t*) cache + at, pitch, width, (size_t) n, cudaMemcpyDeviceToHost, "save rows");
            dst += (size_t) n * width;
        };
        for (const Block& B : blocks_) {
            if (!B.k_codes) continue;
            if (ring > 0 && !B.h_k_codes) {
                const int mring = block_kv_ring(B);
                save_vram_ring(B.k_codes,  mring, k_crow);
                save_vram_ring(B.k_scales, mring, k_srow);
                save_vram_ring(B.v_codes,  mring, v_crow);
                save_vram_ring(B.v_scales, mring, v_srow);
            } else {
                const bool h = ring > 0;
                save(h ? (const void*) B.h_k_codes  : (const void*) B.k_codes,  h, (size_t) first * (h ? k_crow : pc_k), pc_k, k_crow);
                save(h ? (const void*) B.h_k_scales : (const void*) B.k_scales, h, (size_t) first * (h ? k_srow : ps_k), ps_k, k_srow);
                save(h ? (const void*) B.h_v_codes  : (const void*) B.v_codes,  h, (size_t) first * (h ? v_crow : pc_v), pc_v, v_crow);
                save(h ? (const void*) B.h_v_scales : (const void*) B.v_scales, h, (size_t) first * (h ? v_srow : ps_v), ps_v, v_srow);
            }
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        for (const Block& B : blocks_) {
            if (!B.keys) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_keys + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_vals + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.keys + at, bytes, cudaMemcpyDeviceToHost), "save rows"); dst += bytes;
                ck(cudaMemcpy(dst, (const uint8_t*) B.vals + at, bytes, cudaMemcpyDeviceToHost), "save rows"); dst += bytes;
            }
        }
    }

    // Save QSA pooled indexer keys at the row index that completes each block.
    const size_t key_b = idx_pool_block_bytes();
    for (const Block& B : blocks_) {
        if (!B.idx_pool || B.idx_block <= 0) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        std::memset(dst, 0, (size_t) n * key_b);
        if (b1 > b0) {
            if (idx_pool_i8_) {
                const size_t qb = (size_t) idx_dim_;
                const size_t sb = sizeof(uint16_t);
                uint8_t* d0 = dst + (size_t) (b0 * r + r - 1 - first) * key_b;
                ck(cudaMemcpy2D(d0, (size_t) r * key_b,
                                static_cast<const uint8_t*>(B.idx_pool) + (size_t) b0 * qb, qb, qb, (size_t) (b1 - b0),
                                cudaMemcpyDeviceToHost), "save idx_pool_q");
                ck(cudaMemcpy2D(d0 + qb, (size_t) r * key_b,
                                B.idx_pool_s + (size_t) b0, sb, sb, (size_t) (b1 - b0),
                                cudaMemcpyDeviceToHost), "save idx_pool_s");
            } else {
                ck(cudaMemcpy2D(dst + (size_t) (b0 * r + r - 1 - first) * key_b, (size_t) r * key_b,
                                (const uint8_t*) B.idx_pool + (size_t) b0 * key_b, key_b, key_b, (size_t) (b1 - b0),
                                cudaMemcpyDeviceToHost), "save idx_pool");
            }
        }
        dst += (size_t) n * key_b;
    }
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "load rows kv_stream");
    prefetched_il_ = -1;
    dec_cold_cache_needs_clear_ = true;
    dec_cache_max_pos_ = 0;
    df2_kv_foreign_ = true;
    df2_ring_lo_ = 0;
    df2_ring_hi_ = 0;
    if (n == 0) return;

    if (basinkv_on()) {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            const uint16_t* k_src = (const uint16_t*) (src + sk);
            const uint16_t* v_src = (const uint16_t*) (src + all + sk);
            basinkv_->import_rows_f16(B.basin_layer, k_src, v_src, (int32_t) first, (int32_t) n, st_);
            src += 2 * all;
        }
        return;
    }

    const int ring = kv_ring();
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const int kv_stride = n_kv_ * head_dim_;
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        const size_t sk = (size_t) (first - from) * q4_row, all = (size_t) count * q4_row;
        for (const Block& B : blocks_) {
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_k_q4 + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_v_q4 + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy((uint8_t*) B.k_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows k_q4");
                dequant_q4_to_q8(B.k_q4 + (size_t) first * nb, B.k_codes + (size_t) first * kv_stride,
                                 B.k_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
                ck(cudaMemcpy((uint8_t*) B.v_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows v_q4");
                dequant_q4_to_q8(B.v_q4 + (size_t) first * nb, B.v_codes + (size_t) first * kv_stride,
                                 B.v_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
            }
        }
        if (ring == 0) ck(cudaStreamSynchronize(cs(st_)), "load rows q4 unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0 || is_rk4v4()) {
        const bool rk4 = is_rk4v4();
        const size_t k_crow = rk4 ? (size_t) n_kv_ * (head_dim_ / 2) : (size_t) n_kv_ * head_dim_;
        const size_t k_srow = rk4 ? (size_t) n_kv_ * (head_dim_ / 64) * sizeof(uint16_t)
                                  : (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t v_crow = rk4 ? (size_t) n_kv_ * (head_dim_ / 2) : (size_t) n_kv_ * head_dim_;
        const size_t v_srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc_k = (!rk4 && kv_rs_) ? kv_rs_ : k_crow;
        const size_t ps_k = (!rk4 && kv_rs_) ? kv_rs_ / 32 * sizeof(uint16_t) : k_srow;
        const size_t pc_v = (!rk4 && kv_rs_) ? kv_rs_ : v_crow;
        const size_t ps_v = (!rk4 && kv_rs_) ? kv_rs_ / 32 * sizeof(uint16_t) : v_srow;
        const auto load_vram_ring = [&](void* cache, int mring, size_t width) {
            const int64_t valid_lo = std::max<int64_t>(first, first + n - mring);
            for (int64_t r = valid_lo; r < first + n; ) {
                const int p0 = (int) (r % mring);
                const int step = (int) std::min<int64_t>(first + n - r, mring - p0);
                ck(cudaMemcpy((uint8_t*) cache + (size_t) p0 * width, src + (size_t) (r - from) * width,
                              (size_t) step * width, cudaMemcpyHostToDevice), "load rows mtp ring");
                r += step;
            }
            src += (size_t) count * width;
        };
        const auto load = [&](void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy((uint8_t*) cache + at, src + (size_t) (first - from) * width, (size_t) n * width);
            else copy_rows((uint8_t*) cache + at, pitch, src + (size_t) (first - from) * width, width, width,
                           (size_t) n, cudaMemcpyHostToDevice, "load rows");
            src += (size_t) count * width;
        };
        for (const Block& B : blocks_) {
            if (!B.k_codes) continue;
            if (ring > 0 && !B.h_k_codes) {
                const int mring = block_kv_ring(B);
                load_vram_ring(B.k_codes,  mring, k_crow);
                load_vram_ring(B.k_scales, mring, k_srow);
                load_vram_ring(B.v_codes,  mring, v_crow);
                load_vram_ring(B.v_scales, mring, v_srow);
            } else {
                const bool h = ring > 0;
                load(h ? (void*) B.h_k_codes  : (void*) B.k_codes,  h, (size_t) first * (h ? k_crow : pc_k), pc_k, k_crow);
                load(h ? (void*) B.h_k_scales : (void*) B.k_scales, h, (size_t) first * (h ? k_srow : ps_k), ps_k, k_srow);
                load(h ? (void*) B.h_v_codes  : (void*) B.v_codes,  h, (size_t) first * (h ? v_crow : pc_v), pc_v, v_crow);
                load(h ? (void*) B.h_v_scales : (void*) B.v_scales, h, (size_t) first * (h ? v_srow : ps_v), ps_v, v_srow);
            }
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const Block& B : blocks_) {
            if (!B.keys) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_keys + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_vals + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy((uint8_t*) B.keys + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows"); src += all;
                ck(cudaMemcpy((uint8_t*) B.vals + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows"); src += all;
            }
        }
    }

    const size_t key_b = idx_pool_block_bytes();
    for (const Block& B : blocks_) {
        if (!B.idx_pool || B.idx_block <= 0) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        if (b1 > b0) {
            if (idx_pool_i8_) {
                const size_t qb = (size_t) idx_dim_;
                const size_t sb = sizeof(uint16_t);
                const uint8_t* s0 = src + (size_t) (b0 * r + r - 1 - from) * key_b;
                ck(cudaMemcpy2D(static_cast<uint8_t*>(B.idx_pool) + (size_t) b0 * qb, qb,
                                s0, (size_t) r * key_b, qb, (size_t) (b1 - b0),
                                cudaMemcpyHostToDevice), "load idx_pool_q");
                ck(cudaMemcpy2D(B.idx_pool_s + (size_t) b0, sb,
                                s0 + qb, (size_t) r * key_b, sb, (size_t) (b1 - b0),
                                cudaMemcpyHostToDevice), "load idx_pool_s");
            } else {
                ck(cudaMemcpy2D((uint8_t*) B.idx_pool + (size_t) b0 * key_b, key_b,
                                src + (size_t) (b0 * r + r - 1 - from) * key_b, (size_t) r * key_b,
                                key_b, (size_t) (b1 - b0), cudaMemcpyHostToDevice), "load idx_pool");
            }
        }
        src += (size_t) count * key_b;
    }
    if (ring > 0) {
        for (Block& B : blocks_) {
            if (!B.gdn) B.h_kv_synced = std::max(B.h_kv_synced, first + n);
        }
        sync_hot_ring(first + n);
    }
}

}  // namespace strata::poly
