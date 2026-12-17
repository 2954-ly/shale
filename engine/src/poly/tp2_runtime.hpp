// tp2_runtime.hpp - Pure C++17 Header for Shale v0.8 (TP=2) Runtime & NVLink P2P API
// Safe to #include from both g++/clang++ (.cpp: engine.cpp, qwen4.cpp, main.cpp) and nvcc (.cu).
// Place at: /root/polystrata/engine/src/poly/tp2_runtime.hpp
#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace shale::tp2 {

// ============================================================================
// 1. Qwen4-35B-A3B TP=2 Sharding Plan
//    Pure Head-Parallel Attention (8Q + 1KV / GPU, 0 attn merge)
//    GDN Grouped-Head Split (8K + 16V / GPU)
//    MoE + Shared Expert FF Split (256 / GPU = exact 1 QK_K superblock)
//    Vocab-Parallel LM Head (124160 / GPU)
// ============================================================================
struct Qwen4Tp2Shard {
    int rank = 0;           // 0 or 1
    int world_size = 2;

    // Full Attention (GQA 16:2 -> 8Q + 1KV per GPU)
    int q_head_lo = 0, q_head_n = 0;
    int kv_head_lo = 0, kv_head_n = 0;

    // GDN Recurrent (NKH=16, NVH=32 -> 8K + 16V per GPU)
    int gdn_k_lo = 0, gdn_k_n = 0;
    std::vector<int> gdn_v_heads;       // global value head indices owned by this rank
    std::vector<int> gdn_v_to_local_k;  // local key head index [0..gdn_k_n-1] for each local v head
    bool gdn_v_contiguous = true;       // true if owned v_heads form a single contiguous range

    // MoE + Shared Expert (n_ff=512 -> 256 per GPU)
    int moe_ff_lo = 0, moe_ff_n = 0;
    int shared_ff_lo = 0, shared_ff_n = 0;

    // Vocab-Parallel LM Head
    int vocab_lo = 0, vocab_n = 0;

    // v_interleaved=false: v_head v belongs to key head v / vpk (contiguous blocks: [0..15] / [16..31])
    // v_interleaved=true:  v_head v belongs to key head v % n_gdn_k (strided: [0..7, 16..23] / [8..15, 24..31])
    static Qwen4Tp2Shard make(int rank,
                              int n_q_head = 16,
                              int n_kv_head = 2,
                              int n_gdn_k = 16,
                              int n_gdn_v = 32,
                              int n_ff = 512,
                              int n_ff_shared = 512,
                              int n_vocab = 248320,
                              bool v_interleaved = false) {
        if (rank != 0 && rank != 1) throw std::runtime_error("Qwen4Tp2Shard: rank must be 0 or 1");
        if (n_q_head % 2 != 0 || n_kv_head % 2 != 0)
            throw std::runtime_error("Qwen4Tp2Shard: attention heads not divisible by 2");
        if (n_gdn_k % 2 != 0 || n_gdn_v % 2 != 0 || (n_gdn_v % n_gdn_k) != 0)
            throw std::runtime_error("Qwen4Tp2Shard: GDN heads not divisible by 2");

        Qwen4Tp2Shard s;
        s.rank = rank;
        s.world_size = 2;

        s.q_head_n = n_q_head / 2;
        s.q_head_lo = rank * s.q_head_n;
        s.kv_head_n = n_kv_head / 2;
        s.kv_head_lo = rank * s.kv_head_n;

        s.gdn_k_n = n_gdn_k / 2;
        s.gdn_k_lo = rank * s.gdn_k_n;
        const int vpk = n_gdn_v / n_gdn_k;
        const int v_per_rank = n_gdn_v / 2;
        s.gdn_v_heads.reserve(v_per_rank);
        s.gdn_v_to_local_k.reserve(v_per_rank);
        for (int v = 0; v < n_gdn_v; ++v) {
            const int k = v_interleaved ? (v % n_gdn_k) : (v / vpk);
            if (k >= s.gdn_k_lo && k < s.gdn_k_lo + s.gdn_k_n) {
                s.gdn_v_heads.push_back(v);
                s.gdn_v_to_local_k.push_back(k - s.gdn_k_lo);
            }
        }
        if ((int)s.gdn_v_heads.size() != v_per_rank)
            throw std::runtime_error("Qwen4Tp2Shard: GDN vhead split size mismatch");
        s.gdn_v_contiguous = true;
        for (size_t i = 1; i < s.gdn_v_heads.size(); ++i) {
            if (s.gdn_v_heads[i] != s.gdn_v_heads[i - 1] + 1) {
                s.gdn_v_contiguous = false;
                break;
            }
        }

        s.moe_ff_n = n_ff / 2;
        s.moe_ff_lo = rank * s.moe_ff_n;
        s.shared_ff_n = n_ff_shared / 2;
        s.shared_ff_lo = rank * s.shared_ff_n;

        const int v_half = (n_vocab + 1) / 2;
        s.vocab_lo = (rank == 0) ? 0 : v_half;
        s.vocab_n = (rank == 0) ? v_half : (n_vocab - v_half);
        return s;
    }
};

// ============================================================================
// 2. Lock-Free Dual-GPU Spin Coordinator (Zero OS Wakeup Jitter)
// ============================================================================
class DualSpinCoordinator {
public:
    explicit DualSpinCoordinator(int dev0 = 0, int dev1 = 1) : dev_{dev0, dev1} {
        worker_ = std::thread([this]() {
            cudaSetDevice(dev_[1]);
            uint64_t seen = 0;
            while (!quit_.load(std::memory_order_relaxed)) {
                const uint64_t cur = seq_.load(std::memory_order_acquire);
                if (cur != seen) {
                    seen = cur;
                    err1_ = nullptr;
                    try {
                        if (fn_) fn_(ctx_, 1);
                    } catch (...) {
                        err1_ = std::current_exception();
                    }
                    done_.store(cur, std::memory_order_release);
                }
            }
        });
    }

    ~DualSpinCoordinator() {
        quit_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
    }

    DualSpinCoordinator(const DualSpinCoordinator&) = delete;
    DualSpinCoordinator& operator=(const DualSpinCoordinator&) = delete;

    template <typename F>
    void run(F&& f) {
        auto thunk = [](void* ctx, int rank) { (*static_cast<F*>(ctx))(rank); };
        ctx_ = &f;
        fn_ = thunk;
        const uint64_t next = seq_.load(std::memory_order_relaxed) + 1;
        seq_.store(next, std::memory_order_release);

        std::exception_ptr err0 = nullptr;
        try {
            cudaSetDevice(dev_[0]);
            f(0);
        } catch (...) {
            err0 = std::current_exception();
        }
        while (done_.load(std::memory_order_acquire) != next) {}
        if (err0) std::rethrow_exception(err0);
        if (err1_) std::rethrow_exception(err1_);
    }

private:
    int dev_[2];
    std::thread worker_;
    std::atomic<uint64_t> seq_{0};
    std::atomic<uint64_t> done_{0};
    std::atomic<bool> quit_{false};
    void (*fn_)(void*, int) = nullptr;
    void* ctx_ = nullptr;
    std::exception_ptr err1_ = nullptr;
};

// ============================================================================
// 3. Per-Rank Device Communication State & Runtime API (Implemented in tp2_runtime.cu)
// ============================================================================
struct RankCommBuf {
    int dev = 0;
    int max_dec_elems = 0;
    size_t max_pf_u4 = 0;

    uint64_t* dec_mbox = nullptr;
    uint64_t* peer_dec_mbox = nullptr;
    uint32_t* step_tag = nullptr;

    void* pf_recv = nullptr;       // uint4* [2][max_pf_u4]
    void* peer_pf_recv = nullptr;
    uint32_t* pf_flag = nullptr;   // [2]
    uint32_t* peer_pf_flag = nullptr;
    uint32_t* pf_done_cnt = nullptr;

    unsigned long long* argmax_keys = nullptr;
    uint32_t* err = nullptr;       // bit0=timeout, bit1=fp16_overflow/nan, bit4=logit_nan
};

struct Tp2Runtime {
    int devs[2] = {0, 1};
    RankCommBuf r[2];
    Qwen4Tp2Shard shard[2];
    uint32_t* h_tag_pinned = nullptr;
    uint32_t dec_step_seq = 0;
    uint32_t pf_seq = 0;
    bool wire_f32_exact = false;   // env STRATA_TP2_AR_F32=1 for exact L1 parity verification
    bool initialized = false;

    void init(int dev0, int dev1, int max_dec_tokens, int max_pf_tokens, int hidden,
              int n_q_head = 16, int n_kv_head = 2, int n_gdn_k = 16, int n_gdn_v = 32,
              int n_ff = 512, int n_ff_shared = 512, int n_vocab = 248320,
              bool gdn_v_interleaved = false);
    void destroy();

    // Decode Graph-safe step tag management
    uint32_t next_decode_step_tag();
    void upload_decode_step_tag(int rank, cudaStream_t st) const;

    // Next Prefill sequence counter (call once per AllReduce site before dispatching both ranks)
    uint32_t next_prefill_seq() { return ++pf_seq; }

    // Decode AllReduce (CUDA Graph safe, LL 64-bit self-tagged posted peer push)
    void allreduce_decode_f32(int rank, float* x, int n_elems, uint32_t call_id, cudaStream_t st) const;
    void allreduce_decode_f16(int rank, void* x_half, int n_elems, uint32_t call_id, cudaStream_t st) const;

    // Prefill AllReduce (1-hop uint4 double-buffered push + local reduce)
    void allreduce_prefill_f32(int rank, float* x, size_t n_elems, uint32_t seq, cudaStream_t st) const;
    void allreduce_prefill_f16(int rank, void* x_half, size_t n_elems, uint32_t seq, cudaStream_t st) const;

    // Prefill Phase-2 HC Half-Row Split (Reduce-Scatter + AllGather = 8+8 MiB zero extra traffic)
    void prefill_reduce_scatter_half_f16(int rank, const void* local_full_in, void* local_own_out,
                                         int M_rows, int hidden, uint32_t seq, cudaStream_t st) const;
    void prefill_allgather_half_f16(int rank, void* local_full_buf,
                                    int M_rows, int hidden, uint32_t seq, cudaStream_t st) const;

    // Vocab-Parallel LM Head Local Argmax (zero full-logit transfer)
    void vocab_argmax(int rank, const float* logits, int T, float* best_v, int* best_i, cudaStream_t st) const;

    // Query and clear device error flags across both GPUs (returns OR'd bitmask)
    uint32_t check_errors() const;
};

} // namespace shale::tp2
