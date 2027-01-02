// src/poly/expert_card.hpp - Wave 70A: NVLink/P2P dual-GPU routed expert accelerator (--expert-gpu).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

struct Layer;

/// Pack one routed expert e of layer L into Q3_K_SoA32 (gate+up) + Q4_0_SoA32 (down) in dst.
void w70_pack_expert_q3k_soa32(const Layer& L, int e, int n_embd, int n_ff,
                               uint8_t* dst, size_t gu_bytes, size_t d_bytes);

class ExpertCard {
public:
    struct Job {
        const uint8_t* slot;
        float w;
        int row;
        int e;
    };

    ExpertCard(int device, int n_layer, int n_expert, int n_embd, int n_ff, int home_device = -1);
    ~ExpertCard();
    ExpertCard(const ExpertCard&) = delete;
    ExpertCard& operator=(const ExpertCard&) = delete;

    int device() const { return device_; }
    bool p2p_enabled() const { return p2p_; }
    size_t claim(int reserve_mib, size_t most);
    bool put(const Layer& L, int il, int e, size_t slot_bytes);
    bool put_raw(int il, int e, const uint8_t* src, size_t copy_bytes, size_t slot_bytes);
    void enable_q3k_layer(int il, size_t gu_bytes, size_t d_bytes);
    bool is_q3k_layer(int il) const { return (size_t) il < is_q3k_.size() && is_q3k_[(size_t) il] != 0u; }
    void scales(int il, const std::vector<float>& gate, const std::vector<float>& up);
    const uint8_t* slot(int il, int e) const {
        return slots_.empty() ? nullptr : slots_[(size_t) il * (size_t) n_expert_ + (size_t) e];
    }
    int held() const { return held_; }
    size_t used() const { return used_; }
    size_t arena_bytes() const { return arena_bytes_; }

    void start(const Layer& L, int il, const float* x, int m, const Job* jobs, int n, float limit, bool gelu,
               float situ_beta, float situ_lb, float* dst_rows = nullptr, void* bell = nullptr, uint32_t seq = 0,
               const void* home_xq = nullptr, bool use_p2p = false);
    void finish_into(float* rows);
    void finish_into_gpu(void* home_stream, float* home_fo);
    void sync();

private:
    int device_ = 0, home_device_ = -1, n_layer_ = 0, n_expert_ = 0, n_embd_ = 0, n_ff_ = 0;
    bool p2p_ = false;
    std::vector<uint8_t*> slots_;
    std::vector<uint8_t> is_q3k_;
    size_t q3k_gu_bytes_ = 0, q3k_d_bytes_ = 0;
    std::vector<float*> s_gate_, s_up_;
    uint8_t* arena_ = nullptr;
    size_t arena_bytes_ = 0, used_ = 0;
    int held_ = 0;
    void* stream_ = nullptr;
    void* ev_done_ = nullptr;
    void* ev_home_read_ = nullptr;
    bool home_read_recorded_ = false;
    float *xf_ = nullptr, *g_ = nullptr, *h_ = nullptr, *d_ = nullptr, *acc_ = nullptr, *out_ = nullptr;
    float *home_acc_ = nullptr;
    void *xq_ = nullptr, *q8_ = nullptr;
    int pending_ = 0;
    int p2p_pending_ = 0;
};

}  // namespace strata::poly
