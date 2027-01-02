// src/poly/expert_card.cpp - Wave 70A: NVLink/P2P + Fused SwiGLU/Q8_1 + Q3_K_SoA32/Native ExpertCard.
#include "expert_card.hpp"

#include "engine.hpp"
#include "gguf_types.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::poly {

namespace {
struct OnDevice {
    int home = 0;
    explicit OnDevice(int dev) {
        ck(cudaGetDevice(&home), "--expert-gpu");
        ck(cudaSetDevice(dev), "--expert-gpu");
    }
    ~OnDevice() { cudaSetDevice(home); }
};

static inline uint64_t ec_fnv_u64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFu;
        h *= 1099511628211ULL;
    }
    return h;
}
static inline std::string ec_hex16(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return std::string(buf);
}
#ifdef __linux__
static bool ec_pread_all(int fd, uint8_t* dst, size_t n, size_t off) {
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, n - done, (off_t) (off + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}
static bool ec_write_all(int fd, const uint8_t* src, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::write(fd, src + done, n - done);
        if (w <= 0) return false;
        done += (size_t) w;
    }
    return true;
}
#endif
}  // namespace

ExpertCard::ExpertCard(int device, int n_layer, int n_expert, int n_embd, int n_ff, int home_device)
    : device_(device), home_device_(home_device), n_layer_(n_layer), n_expert_(n_expert), n_embd_(n_embd), n_ff_(n_ff) {
    slots_.assign((size_t) n_layer * (size_t) n_expert, nullptr);
    is_q3k_.assign((size_t) n_layer, 0u);
    s_gate_.assign((size_t) n_layer, nullptr);
    s_up_.assign((size_t) n_layer, nullptr);
    {
        OnDevice on(device_);
        cudaStream_t s = nullptr;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "--expert-gpu stream");
        stream_ = s;
        const size_t ff = (size_t) n_ff, row = (size_t) n_embd;
        ck(cudaMalloc((void**) &xf_, (size_t) kCpuRows * row * sizeof(float)), "--expert-gpu scratch");
        ck(cudaMalloc(&xq_, kernels::native_q8_1_bytes(n_embd) * (size_t) kCpuRows), "--expert-gpu scratch");
        ck(cudaMalloc((void**) &g_, (size_t) kSlots * 2 * ff * sizeof(float)), "--expert-gpu scratch");
        ck(cudaMalloc((void**) &h_, (size_t) kSlots * ff * sizeof(float)), "--expert-gpu scratch");
        ck(cudaMalloc(&q8_, kernels::native_q8_1_bytes(n_ff) * (size_t) kSlots), "--expert-gpu scratch");
        ck(cudaMalloc((void**) &d_, (size_t) kSumRows * row * sizeof(float)), "--expert-gpu scratch");
        ck(cudaMalloc((void**) &acc_, (size_t) kCpuRows * row * sizeof(float)), "--expert-gpu scratch");
        ck(cudaMallocHost((void**) &out_, (size_t) kCpuRows * row * sizeof(float)), "--expert-gpu scratch");
    }

    const bool want_p2p = [] {
        const char* v = std::getenv("STRATA_ECARD_P2P");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    if (want_p2p && home_device_ >= 0 && home_device_ != device_) {
        int c0 = 0, c1 = 0;
        if (cudaDeviceCanAccessPeer(&c0, device_, home_device_) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&c1, home_device_, device_) == cudaSuccess && c0 && c1) {
            {
                OnDevice on(device_);
                cudaError_t e = cudaDeviceEnablePeerAccess(home_device_, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                else ck(e, "--expert-gpu peer dev->home");
                cudaEvent_t ev = nullptr;
                ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "--expert-gpu ev_done");
                ev_done_ = ev;
            }
            {
                OnDevice on(home_device_);
                cudaError_t e = cudaDeviceEnablePeerAccess(device_, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                else ck(e, "--expert-gpu peer home->dev");
                ck(cudaMalloc((void**) &home_acc_, (size_t) kCpuRows * (size_t) n_embd * sizeof(float)),
                   "--expert-gpu home_acc");
                cudaEvent_t ev = nullptr;
                ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "--expert-gpu ev_home_read");
                ev_home_read_ = ev;
            }
            p2p_ = true;
            std::fprintf(stderr,
                         "strata-poly: Wave 70A --expert-gpu %d <-> GPU %d NVLink/P2P enabled (0-sync GPU-GPU MoE!)\n",
                         device_, home_device_);
        }
    }
}

ExpertCard::~ExpertCard() {
    int home = 0;
    if (cudaGetDevice(&home) != cudaSuccess) return;
    cudaSetDevice(device_);
    if (stream_) cudaStreamSynchronize((cudaStream_t) stream_);
    for (void* p : {(void*) xf_, xq_, (void*) g_, (void*) h_, q8_, (void*) d_, (void*) acc_, (void*) arena_})
        if (p) cudaFree(p);
    for (float* p : s_gate_)
        if (p) cudaFree(p);
    for (float* p : s_up_)
        if (p) cudaFree(p);
    if (out_) cudaFreeHost(out_);
    if (ev_done_) cudaEventDestroy((cudaEvent_t) ev_done_);
    if (stream_) cudaStreamDestroy((cudaStream_t) stream_);
    if (home_device_ >= 0) {
        cudaSetDevice(home_device_);
        if (home_acc_) cudaFree(home_acc_);
        if (ev_home_read_) cudaEventDestroy((cudaEvent_t) ev_home_read_);
    }
    cudaSetDevice(home);
}

size_t ExpertCard::claim(int reserve_mib, size_t most) {
    OnDevice on(device_);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "--expert-gpu");
    const size_t reserve = (size_t) std::max(reserve_mib, 0) << 20;
    if (free_b <= reserve + kTail || most == 0) return 0;
    arena_bytes_ = std::min(free_b - reserve - kTail, most);
    ck(cudaMalloc((void**) &arena_, arena_bytes_ + kTail), "--expert-gpu experts");
    ck(cudaMemset(arena_, 0, arena_bytes_ + kTail), "--expert-gpu experts");
    return arena_bytes_;
}

void ExpertCard::enable_q3k_layer(int il, size_t gu_bytes, size_t d_bytes) {
    if (il >= 0 && il < n_layer_) {
        is_q3k_[(size_t) il] = 1u;
        q3k_gu_bytes_ = gu_bytes;
        q3k_d_bytes_ = d_bytes;
    }
}

bool ExpertCard::put(const Layer& L, int il, int e, size_t slot_bytes) {
    if (used_ + slot_bytes > arena_bytes_) return false;
    OnDevice on(device_);
    uint8_t* s = arena_ + used_;
    const size_t x = (size_t) e;
    ck(cudaMemcpy(s, L.exp_gate + x * L.gu_stride, L.gu_bytes, cudaMemcpyHostToDevice), "--expert-gpu experts");
    ck(cudaMemcpy(s + L.gu_bytes, L.exp_up + x * L.u_stride, L.u_bytes, cudaMemcpyHostToDevice), "--expert-gpu experts");
    ck(cudaMemcpy(s + L.gu2(), L.exp_down + x * L.d_bytes, L.d_bytes, cudaMemcpyHostToDevice), "--expert-gpu experts");
    used_ += slot_bytes;
    slots_[(size_t) il * (size_t) n_expert_ + x] = s;
    ++held_;
    return true;
}

bool ExpertCard::put_raw(int il, int e, const uint8_t* src, size_t copy_bytes, size_t slot_bytes) {
    if (used_ + slot_bytes > arena_bytes_) return false;
    OnDevice on(device_);
    uint8_t* s = arena_ + used_;
    ck(cudaMemcpy(s, src, copy_bytes, cudaMemcpyHostToDevice), "--expert-gpu experts raw");
    used_ += slot_bytes;
    slots_[(size_t) il * (size_t) n_expert_ + (size_t) e] = s;
    ++held_;
    return true;
}

void ExpertCard::scales(int il, const std::vector<float>& gate, const std::vector<float>& up) {
    OnDevice on(device_);
    const auto copy = [&](const std::vector<float>& v, float*& to) {
        if (v.empty() || to) return;
        ck(cudaMalloc((void**) &to, v.size() * sizeof(float)), "--expert-gpu scales");
        ck(cudaMemcpy(to, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "--expert-gpu scales");
    };
    copy(gate, s_gate_[(size_t) il]);
    copy(up, s_up_[(size_t) il]);
}

void ExpertCard::start(const Layer& L, int il, const float* x, int m, const Job* jobs, int n, float limit, bool gelu,
                       float situ_beta, float situ_lb, float* dst_rows, void* bell, uint32_t seq,
                       const void* home_xq, bool use_p2p) {
    if (m < 1 || m > kCpuRows)
        throw std::invalid_argument("--expert-gpu: row count " + std::to_string(m) + " outside 1.." +
                                    std::to_string(kCpuRows));
    OnDevice on(device_);
    if (pending_) {
        ck(cudaStreamSynchronize((cudaStream_t) stream_), "--expert-gpu experts");
        pending_ = 0;
    }
    cudaStream_t st = (cudaStream_t) stream_;
    const size_t row = (size_t) n_embd_, ff = (size_t) n_ff_;
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_), q8_row = kernels::native_q8_1_bytes(n_ff_);
    const bool do_p2p = use_p2p && p2p_ && !dst_rows && home_xq != nullptr;

    ck(cudaMemsetAsync(acc_, 0, (size_t) m * row * sizeof(float), st), "--expert-gpu acc zero");
    if (do_p2p) {
        ck(cudaMemcpyPeerAsync(xq_, device_, home_xq, home_device_, (size_t) m * xq_row, st),
           "--expert-gpu p2p xq");
    } else {
        ck(cudaMemcpyAsync(xf_, x, (size_t) m * row * sizeof(float), cudaMemcpyHostToDevice, st), "--expert-gpu input");
        kernels::native_quantize_q8_1(xf_, xq_, n_embd_, m, st);
    }

    // Wave 68C/70A: Sort jobs by slot pointer so shared experts across W=8 tokens coalesce in L2!
    Job sorted_stack[256];
    std::vector<Job> sorted_vec;
    const Job* jptr = jobs;
    if (n > 1) {
        Job* dst_j = (n <= 256) ? sorted_stack : (sorted_vec.resize((size_t) n), sorted_vec.data());
        std::copy(jobs, jobs + n, dst_j);
        std::sort(dst_j, dst_j + n, [](const Job& a, const Job& b) {
            return a.slot != b.slot ? a.slot < b.slot : a.row < b.row;
        });
        jptr = dst_j;
    }

    static const bool fuse_down_acc = [] {
        const char* v = std::getenv("STRATA_FUSED_MOE_DOWN_ACC");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    const bool q3k = is_q3k_layer(il);
    const size_t down_off = q3k ? (2u * q3k_gu_bytes_) : L.gu2();
    const int per = kernels::native_mmvq_slots_wide() ? kSlots : 8;
    const int gu_rows = (!q3k && L.mixed()) ? n_ff_ : 2 * n_ff_;
    ScaledRows sum{};
    for (int i0 = 0, k; i0 < n; i0 += k) {
        k = std::min({per, n - i0, kSumRows});
        if (i0 + k < n && jptr[i0 + k - 1].slot == jptr[i0 + k].slot) {
            const uint8_t* sp = jptr[i0 + k].slot;
            int kc = k;
            while (kc > 0 && jptr[i0 + kc - 1].slot == sp) --kc;
            if (kc > 0) k = kc;
        }
        kernels::MmvqSlots gate_up{}, up{}, down{};
        for (int j = 0; j < k; ++j) {
            const Job& c = jptr[i0 + j];
            gate_up.w[j] = c.slot;
            gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
            gate_up.y[j] = g_ + (size_t) j * 2 * ff;
            if (!q3k) {
                up.w[j] = c.slot + L.gu_bytes;
                up.x[j] = gate_up.x[j];
                up.y[j] = gate_up.y[j] + ff;
            }
            down.w[j] = c.slot + down_off;
            down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
            down.y[j] = d_ + (size_t) j * row;
        }

        if (q3k) {
            kernels::native_mmvq_slots_q3k_soa32(gate_up, k, n_embd_, 2 * n_ff_, st);
        } else {
            const bool one = (k > 1 || L.gu_type == 12u || L.gu_type == 11u || L.gu_type == 13u) &&
                             kernels::native_mmvq_slots((int) L.gu_type, gate_up, k, n_embd_, gu_rows, st);
            for (int j = 0; j < k && !one; ++j)
                kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1, st);
            if (L.mixed() && !(k > 1 && kernels::native_mmvq_slots((int) L.u_type, up, k, n_embd_, n_ff_, st)))
                for (int j = 0; j < k; ++j)
                    kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_, 1, st);
        }

        ExpertScales es;
        es.gate = q3k ? nullptr : s_gate_[(size_t) il];
        es.up = q3k ? nullptr : s_up_[(size_t) il];
        for (int j = 0; j < k && (es.gate || es.up); ++j) es.e[j] = jptr[i0 + j].e;
        const ExpertScales* esp = es.gate || es.up ? &es : nullptr;

        if (situ_beta > 0) {
            situ_rows(g_, h_, n_ff_, k, situ_beta, situ_lb, st, nullptr, esp);
            kernels::native_quantize_q8_1(h_, q8_, n_ff_, k, st);
        } else if (gelu) {
            geglu_rows(g_, h_, n_ff_, k, st, esp);
            kernels::native_quantize_q8_1(h_, q8_, n_ff_, k, st);
        } else if ((n_ff_ % 32) == 0 && !esp) {
            swiglu_clamp_q8_rows(g_, q8_, n_ff_, k, limit, st, nullptr);
        } else {
            swiglu_clamp_rows(g_, h_, n_ff_, k, limit, st, esp);
            kernels::native_quantize_q8_1(h_, q8_, n_ff_, k, st);
        }

        bool fused_dn = false;
        if (fuse_down_acc && (q3k || L.d_type == 6u || L.d_type == 2u)) {
            kernels::MmvqScale sc{};
            for (int j = 0; j < k; ++j) {
                const Job& c = jptr[i0 + j];
                down.y[j] = acc_ + (size_t) c.row * row;
                sc.w[j] = c.w;
            }
            if (q3k) fused_dn = kernels::native_mmvq_slots_q40_soa32(down, k, n_ff_, n_embd_, st, &sc);
            else fused_dn = kernels::native_mmvq_slots((int) L.d_type, down, k, n_ff_, n_embd_, st, &sc);
        }
        if (!fused_dn) {
            for (int j = 0; j < k; ++j) down.y[j] = d_ + (size_t) j * row;
            if (q3k) {
                kernels::native_mmvq_slots_q40_soa32(down, k, n_ff_, n_embd_, st);
            } else {
                const bool one_d = (k > 1 || L.d_type == 6u || L.d_type == 2u || L.d_type == 7u || L.d_type == 8u) &&
                                   kernels::native_mmvq_slots((int) L.d_type, down, k, n_ff_, n_embd_, st);
                for (int j = 0; j < k && !one_d; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_, n_embd_, 1, st);
            }
            for (int j = 0; j < k; ++j) {
                const Job& c = jptr[i0 + j];
                sum.x[j] = down.y[j];
                sum.acc[j] = acc_ + (size_t) c.row * row;
                sum.w[j] = c.w;
            }
            add_scaled(sum, k, n_embd_, st);
        }
    }

    if (do_p2p) {
        if (home_read_recorded_) {
            ck(cudaStreamWaitEvent(st, (cudaEvent_t) ev_home_read_, 0), "--expert-gpu p2p wait home");
        }
        ck(cudaMemcpyPeerAsync(home_acc_, home_device_, acc_, device_, (size_t) m * row * sizeof(float), st),
           "--expert-gpu p2p output");
        ck(cudaEventRecord((cudaEvent_t) ev_done_, st), "--expert-gpu p2p ev_done");
        p2p_pending_ = m;
        pending_ = 0;
    } else if (dst_rows) {
        ck(cudaMemcpyAsync(dst_rows, acc_, (size_t) m * row * sizeof(float), cudaMemcpyDeviceToHost, st),
           "--expert-gpu output");
        if (bell) bell_ack((ExpertBell*) bell, seq, st);
        pending_ = 0;
    } else {
        ck(cudaMemcpyAsync(out_, acc_, (size_t) m * row * sizeof(float), cudaMemcpyDeviceToHost, st),
           "--expert-gpu output");
        pending_ = m;
    }
}

void ExpertCard::sync() {
    OnDevice on(device_);
    if (stream_) cudaStreamSynchronize((cudaStream_t) stream_);
    pending_ = 0;
    p2p_pending_ = 0;
}

void ExpertCard::finish_into(float* rows) {
    if (!pending_) return;
    {
        OnDevice on(device_);
        ck(cudaStreamSynchronize((cudaStream_t) stream_), "--expert-gpu experts");
    }
    const size_t count = (size_t) pending_ * (size_t) n_embd_;
    pending_ = 0;
    for (size_t i = 0; i < count; ++i) rows[i] += out_[i];
}

void ExpertCard::finish_into_gpu(void* home_stream, float* home_fo) {
    if (!p2p_pending_) return;
    ck(cudaStreamWaitEvent((cudaStream_t) home_stream, (cudaEvent_t) ev_done_, 0), "--expert-gpu p2p wait done");
    axpy(home_acc_, 1.f, home_fo, p2p_pending_ * n_embd_, true, home_stream);
    ck(cudaEventRecord((cudaEvent_t) ev_home_read_, (cudaStream_t) home_stream), "--expert-gpu p2p read ev");
    home_read_recorded_ = true;
    p2p_pending_ = 0;
}

void Engine::fill_expert_card() {
    if (opt_.expert_gpu < 0 || n_moe_ == 0) return;
    int here = 0, cards = 0;
    ck(cudaGetDevice(&here), "--expert-gpu");
    ck(cudaGetDeviceCount(&cards), "--expert-gpu");
    if (opt_.expert_gpu >= cards || opt_.expert_gpu == here)
        throw std::runtime_error("--expert-gpu " + std::to_string(opt_.expert_gpu) + ": this process sees " +
                                 std::to_string(cards) + " CUDA device(s) and runs the model on device " +
                                 std::to_string(here) + "; name another one");
    ecard_ = std::make_unique<ExpertCard>(opt_.expert_gpu, n_layer_, n_expert_, n_embd_, n_ff_exp_, here);

    const bool want_q3k = [&] {
        const char* v = std::getenv("STRATA_ECARD_Q3K");
        return v && v[0] != '\0' && std::atoi(v) != 0 &&
               (n_embd_ % 256) == 0 && (n_ff_exp_ % 32) == 0;
    }();
    const size_t q3k_gu_b = (size_t) n_ff_exp_ * (size_t) (n_embd_ / 256) * 110u;
    const size_t q3k_d_b  = (size_t) n_embd_ * (size_t) (n_ff_exp_ / 32) * 18u;
    const size_t q3k_slot_b = ((2u * q3k_gu_b + q3k_d_b + kTail + 63u) / 64u) * 64u;

    struct Cand {
        int il, e;
        size_t bytes;
        size_t copy_bytes;
        bool q3k;
        double value;
    };
    std::vector<Cand> cands;
    size_t lacked = 0;
    size_t skipped_warm = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe || !kernels::native_mmvq_supported((int) L.gu_type) ||
            !kernels::native_mmvq_supported((int) L.u_type) || !kernels::native_mmvq_supported((int) L.d_type))
            continue;
        const bool layer_q3k = want_q3k && !warm_is_hi(il) &&
                               L.h_s_gate.empty() && L.h_s_up.empty() && L.h_s_down.empty() &&
                               strata::quant::can_dequant((strata::quant::Type) L.gu_type) &&
                               strata::quant::can_dequant((strata::quant::Type) L.u_type) &&
                               strata::quant::can_dequant((strata::quant::Type) L.d_type);
        if (layer_q3k) ecard_->enable_q3k_layer(il, q3k_gu_b, q3k_d_b);
        const size_t unit = std::lcm(std::lcm(std::lcm(type_block_bytes(L.gu_type), type_block_bytes(L.u_type)),
                                              type_block_bytes(L.d_type)),
                                     size_t(8));
        const size_t nat_bytes = (L.gu2() + L.d_bytes + kTail + unit - 1) / unit * unit;
        const size_t bytes = layer_q3k ? q3k_slot_b : nat_bytes;
        const size_t cbytes = layer_q3k ? (2u * q3k_gu_b + q3k_d_b) : (L.gu2() + L.d_bytes);
        const bool has_warm = !L.warm_slot.empty();
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            if (has_warm && L.warm_slot[(size_t) e]) { ++skipped_warm; continue; }
            const size_t i = (size_t) il * n_expert_ + e;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            cands.push_back({il, e, bytes, cbytes, layer_q3k, used / (double) bytes});
            lacked += bytes;
        }
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : (a.e != b.e ? a.e < b.e : a.il < b.il); });
    const int reserve = opt_.expert_gpu_reserve_mib >= 0 ? opt_.expert_gpu_reserve_mib : 512;
    const size_t avail = ecard_->claim(reserve, lacked);

    std::vector<Cand> chosen;
    chosen.reserve(cands.size());
    size_t acc_b = 0;
    size_t total_copy_b = 0;
    size_t max_slot_b = 0;
    for (const Cand& c : cands) {
        if (acc_b + c.bytes > avail) continue;
        acc_b += c.bytes;
        total_copy_b += c.copy_bytes;
        max_slot_b = std::max(max_slot_b, c.bytes);
        chosen.push_back(c);
    }
    std::sort(chosen.begin(), chosen.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });

    const Clock::time_point t0 = Clock::now();
    bool cache_hit = false;
#ifdef __linux__
    const char* cdir_env = std::getenv("STRATA_Q2_CACHE_DIR");
    std::string cpath, ctmp;
    int wfd = -1;
    if (want_q3k && cdir_env && cdir_env[0] != '\0' && !chosen.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cdir_env, ec);
        uint64_t hk = 14695981039346656037ULL;
        hk = ec_fnv_u64(hk, 0x4543415244373041ULL);
        hk = ec_fnv_u64(hk, (uint64_t) layers_.size());
        hk = ec_fnv_u64(hk, (uint64_t) n_expert_);
        hk = ec_fnv_u64(hk, (uint64_t) n_embd_);
        hk = ec_fnv_u64(hk, (uint64_t) n_ff_exp_);
        hk = ec_fnv_u64(hk, (uint64_t) gg_->bytes());
        hk = ec_fnv_u64(hk, (uint64_t) chosen.size());
        for (const Cand& c : chosen)
            hk = ec_fnv_u64(hk, ((uint64_t) (uint32_t) c.il << 32) | ((uint64_t) (uint32_t) c.e << 1) | (c.q3k ? 1u : 0u));
        cpath = std::string(cdir_env) + "/ecard_" + ec_hex16(hk) + ".bin";
        ctmp = cpath + ".tmp";
        if (std::filesystem::exists(cpath, ec) && std::filesystem::file_size(cpath, ec) == total_copy_b) {
            const int rfd = ::open(cpath.c_str(), O_RDONLY | O_CLOEXEC);
            if (rfd >= 0) {
                std::vector<uint8_t> buf(max_slot_b);
                size_t foff = 0;
                bool ok = true;
                for (const Cand& c : chosen) {
                    if (!ec_pread_all(rfd, buf.data(), c.copy_bytes, foff)) { ok = false; break; }
                    if (!ecard_->put_raw(c.il, c.e, buf.data(), c.copy_bytes, c.bytes)) { ok = false; break; }
                    foff += c.copy_bytes;
                }
                ::close(rfd);
                if (ok && ecard_->held() == (int) chosen.size()) cache_hit = true;
            }
        }
        if (!cache_hit) {
            for (const auto& de : std::filesystem::directory_iterator(cdir_env, ec)) {
                const std::string fn = de.path().filename().string();
                if (fn.rfind("ecard_", 0) == 0) std::filesystem::remove(de.path(), ec);
            }
            wfd = ::open(ctmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        }
    }
#endif

    if (!cache_hit && !chosen.empty()) {
        constexpr int kBatch = 64;
        std::vector<uint8_t> h_batch((size_t) kBatch * max_slot_b);
        for (size_t b0 = 0; b0 < chosen.size(); b0 += kBatch) {
            const int cnt = (int) std::min<size_t>(kBatch, chosen.size() - b0);
            auto work = [&](int k) {
                const Cand& c = chosen[b0 + (size_t) k];
                const Layer& L = layers_[(size_t) c.il];
                uint8_t* dst = h_batch.data() + (size_t) k * max_slot_b;
                if (c.q3k) {
                    w70_pack_expert_q3k_soa32(L, c.e, n_embd_, n_ff_exp_, dst, q3k_gu_b, q3k_d_b);
                } else {
                    const size_t x = (size_t) c.e;
                    std::memcpy(dst, L.exp_gate + x * L.gu_stride, L.gu_bytes);
                    std::memcpy(dst + L.gu_bytes, L.exp_up + x * L.u_stride, L.u_bytes);
                    std::memcpy(dst + L.gu2(), L.exp_down + x * L.d_bytes, L.d_bytes);
                }
            };
            if (workers_) workers_->run(cnt, work);
            else for (int k = 0; k < cnt; ++k) work(k);
            for (int k = 0; k < cnt; ++k) {
                const Cand& c = chosen[b0 + (size_t) k];
                const uint8_t* src = h_batch.data() + (size_t) k * max_slot_b;
                ecard_->put_raw(c.il, c.e, src, c.copy_bytes, c.bytes);
#ifdef __linux__
                if (wfd >= 0 && !ec_write_all(wfd, src, c.copy_bytes)) {
                    ::close(wfd); wfd = -1; ::unlink(ctmp.c_str());
                }
#endif
            }
        }
#ifdef __linux__
        if (wfd >= 0) {
            ::close(wfd); wfd = -1;
            std::error_code ec; std::filesystem::rename(ctmp, cpath, ec);
        }
#endif
    }

    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.moe && (!L.h_s_gate.empty() || !L.h_s_up.empty())) ecard_->scales(il, L.h_s_gate, L.h_s_up);
    }
    const int total_vram = cached_ + warm_cached_ + ecard_->held();
    const int total_moe = n_moe_ * n_expert_;
    std::fprintf(stderr,
                 "strata-poly: Wave 70A --expert-gpu %d (%s, %s, P2P=%d): %d of %zu remaining experts loaded "
                 "(skipped %zu GPU0-warm; %zu MiB, %d MiB left free, %.2f s) -> DUAL-GPU TOTAL: %d/%d (%.1f%%)!\n",
                 opt_.expert_gpu, want_q3k ? "Q3_K_SoA32+Q4_0_SoA32/HI-native" : "NATIVE",
                 cache_hit ? "CACHE HIT" : "BUILT", ecard_->p2p_enabled() ? 1 : 0,
                 ecard_->held(), cands.size(), skipped_warm, ecard_->used() >> 20, reserve,
                 ms_since(t0) / 1000.0, total_vram, total_moe,
                 100.0 * (double) total_vram / (double) std::max(1, total_moe));
}

}  // namespace strata::poly
