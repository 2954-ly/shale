// src/poly/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"

#include "strata/platform/cpu_relax.hpp"
#include "strata/poly/cpu_topology.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <utility>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::poly {
namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsStep = 4;   // a gate and up task's rows are a multiple of this, from it up to kRowsPerTask
constexpr int kRowsPerDownTask = 16;
constexpr int kRowsOnCaller = 4;   // up to this many rows' activations are quantized by the caller's thread
constexpr int kSpinsBeforeSleep = 4000;   // short spin (~120-200 us) before sleeping so host/control threads aren't starved
// SHALE_Q38_WAVE5_CPU_VRAM: 64B cache-line padded atomic + fast inline SiLU + dynamic Down block skip
struct alignas(64) PaddedAtomicInt {
    std::atomic<int> v{0};
};
inline float fast_expf_neg(float x) noexcept {
    // Accurate fast exp(-x) for SiLU (max rel err < 3e-5, zero libm PLT call)
    const float t = std::clamp(-x, -88.0f, 88.0f) * 1.4426950408889634f;
    const float fi = std::floor(t);
    const float f = t - fi;
    const float p = 1.0f + f * (0.69314718f + f * (0.24022651f + f * (0.05550411f + f * 0.00961813f)));
    const uint32_t bits = (uint32_t) ((int32_t) fi + 127) << 23;
    float e2 = 0.0f;
    std::memcpy(&e2, &bits, 4);
    return e2 * p;
}
inline float fast_silu(float g) noexcept { return g / (1.0f + fast_expf_neg(g)); }
inline float tmac_down_skip_thr() noexcept {
    static const float thr = [] {
        const char* v = std::getenv("STRATA_TMAC_DOWN_SKIP");
        if (!v || !*v) return 0.0f;
        const float f = (float) std::atof(v);
        return (f > 0.0f && f < 0.5f) ? f : 0.0f;
    }();
    return thr;
}

namespace Q = strata::quant;

// A weight type's rows: its dot product and the quantizer of the activations that product reads, from Strata's quant
// layer (src/quant) in the arithmetic this CPU's ggml-cpu build runs, so the products are the ones ggml-cpu gave.
// The layer has no rows for the float types (F32, F16, BF16): those are multiplied here, a value at a time, with the
// activations left as floats and the sum kept in a double.  That is not ggml-cpu's order of additions.
using ActFn = void (*)(const float* x, void* y, int64_t n);
using DotFn = void (*)(int n, float* s, const void* w, const void* a);

void act_floats(const float* x, void* y, int64_t n) { std::memcpy(y, x, (size_t) n * sizeof(float)); }

void dot_f32(int n, float* s, const void* w, const void* a) {
    const float* wf = (const float*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) wf[i] * af[i];
    *s = (float) acc;
}

void dot_f16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wh = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::fp16_to_fp32(wh[i]) * af[i];
    *s = (float) acc;
}

void dot_bf16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wb = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::f32_from_bits((uint32_t) wb[i] << 16) * af[i];
    *s = (float) acc;
}

struct Rows {
    DotFn dot = nullptr;
    Q::DotRowsFn dots = nullptr;   // the same products for several activation rows at once, where there is one
    Q::DotX4Fn x4 = nullptr;       // four weight rows against one activation row, each value dot's bits, where there is one
    ActFn act = nullptr;
    int blck = 1;          // values a block of the weights
    int act_blck = 1;      // values a block of the activations
    size_t act_block = 4;  // bytes a block of the activations
    int act_type = 0;      // which activations: two types with the same one share a row of them
    size_t row(int64_t n) const { return (size_t) (n / act_blck) * act_block; }
};

Rows rows_of(int type) {
    Rows r;
    const Q::TypeInfo* t = Q::type_info(type);
    if (t == nullptr) return r;
    if (t->type == Q::Type::F32 || t->type == Q::Type::F16 || t->type == Q::Type::BF16) {
        r.dot = t->type == Q::Type::F32 ? dot_f32 : t->type == Q::Type::F16 ? dot_f16 : dot_bf16;
        r.act = act_floats;
        return r;
    }
    const Q::TypeInfo* a = t->has_dot ? Q::type_info(t->act) : nullptr;
    if (a == nullptr) return r;
    const Q::Arith arith = Q::default_arith();
    const Q::DotKernel* dot = Q::dot_kernel(t->type, arith);
    const Q::ActKernel* act = Q::act_kernel(t->act, arith);
    if (dot == nullptr || act == nullptr) return r;
    r.dot = dot->fn;
    r.dots = Q::dot_rows_kernel(t->type, arith);
    // the layer's four-row kernel of dot's own level only: one of another level (AVX-512 beside the AVX2 Q4_K the
    // table keeps) need not give dot's bits.  cpu_x4_test checks that each one taken here does.
    const Q::DotX4Kernel* x4 = Q::dot_x4_kernel(t->type, arith, dot->isa);
    if (x4 != nullptr && x4->isa == dot->isa) r.x4 = x4->fn;
    r.act = act->fn;
    r.blck = t->blck;
    r.act_blck = a->blck;
    r.act_block = a->bytes;
    r.act_type = (int) t->act;
    return r;
}

thread_local bool in_task = false;   // this thread is running a task of a batch

constexpr int kUses = 8;   // an expert's uses taken together by the gate and up products

// s[q][k] = weight row q of the nr rows at w (row_bytes apart) times activation row a[k], for k < m: four rows a call
// where the format has a four-row kernel and no several-activations kernel covers the uses, else a row a call.  Every
// value is the bits of t.dot's for that pair, whichever way it is taken.
void products(const Rows& t, int n, int nr, int m, float (*s)[kUses], const uint8_t* w, size_t row_bytes,
              const void* const* a) {
    if (nr == 4 && t.x4 && !(m > 1 && t.dots)) {
        for (int k = 0; k < m; ++k) {
            float o[4];
            t.x4(n, o, w, row_bytes, a[k]);
            for (int q = 0; q < 4; ++q) s[q][k] = o[q];
        }
        return;
    }
    for (int q = 0; q < nr; ++q) {
        const uint8_t* row = w + (size_t) q * row_bytes;
        if (m > 1 && t.dots) t.dots(n, m, s[q], row, a);
        else for (int k = 0; k < m; ++k) t.dot(n, s[q] + k, row, a[k]);
    }
}

}  // namespace

CpuDotX4 cpu_dot_x4(int type) {
    const Rows r = rows_of(type);
    CpuDotX4 out;
    if (r.x4 != nullptr) out.one = r.dot, out.four = r.x4;
    return out;
}

Workers::Workers(int threads) : busy_((size_t) std::max(threads - 1, 0)) {
    for (int i = 1; i < threads; ++i) th_.emplace_back([this, i] { loop(i - 1); });
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.  The tasks it ran come off left together, once it finds no more.
bool Workers::drain(Batch& b) {
    int ran = 0;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        ++ran;
    }
    if (ran) b.left.fetch_sub(ran, std::memory_order_release);
    return ran > 0;
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing its Batch free for long.  When a batch has been posted since the worker last looked, it raises its
// Busy mark and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more: the mark
// is stored and cur_ loaded in that order, and run() stores cur_ and loads the marks in that order (all seq_cst), so
// either the worker finds cur_ empty or run() finds the mark up.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop(int i) {
    lower_background_thread_priority();
    std::atomic<int>& busy = busy_[(size_t) i].on;
    int idle = 0;
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                busy.store(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                busy.store(0, std::memory_order_release);
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (++idle < kSpinsBeforeSleep) {
            strata_cpu_pause();
            continue;
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
    }
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    drain(b);
    cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
    while (b.left.load(std::memory_order_acquire) != 0) strata_cpu_pause();
    for (Busy& w : busy_)
        while (w.on.load() != 0) strata_cpu_pause();
}

Aside::Aside() : th_([this] { loop(); }) {}

Aside::~Aside() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    th_.join();
}

// It pauses between functions, as an idle worker does, and sleeps once that has gone on for long: the next comes a
// few hundred microseconds after the last while a model answers.
void Aside::loop() {
    lower_background_thread_priority();
    uint32_t seen = 0;
    int idle = 0;
    while (true) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (quit_.load(std::memory_order_relaxed)) return;
        if (now != seen) {
            seen = now;
            try {
                (*fn_)();
            } catch (...) {
                failed_ = std::current_exception();
            }
            done_.store(now, std::memory_order_release);
            idle = 0;
            continue;
        }
        if (++idle < kSpinsBeforeSleep) {
            strata_cpu_pause();
            continue;
        }
        // start() counts posted_ up before it reads sleeping_, and wait() returns at once when posted_ has moved
        sleeping_.store(true);
        posted_.wait(seen);
        sleeping_.store(false);
        idle = 0;
    }
}

void Aside::start(const std::function<void()>& fn) {
    finish();   // one function at a time: the one before is done first
    fn_ = &fn;
    posted_.fetch_add(1);
    if (sleeping_.load()) posted_.notify_one();
}

void Aside::finish() {
    const uint32_t want = posted_.load(std::memory_order_relaxed);
    while (done_.load(std::memory_order_acquire) != want) strata_cpu_pause();
    if (failed_) std::rethrow_exception(std::exchange(failed_, nullptr));
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    for (const int type : {gu_type, d_type}) {
        const Rows t = rows_of(type);
        if (t.dot == nullptr) {
            err = "the CPU has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % t.blck || n % t.act_blck) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late, const std::function<void(int)>* wait,
                 float situ_beta, float situ_lb) {
    const Rows tg = rows_of(gu_type), tu = rows_of(u_type), td = rows_of(d_type);
    const size_t gu_row = Q::row_bytes(gu_type, n_embd);
    const size_t u_row = Q::row_bytes(u_type, n_embd);
    const size_t d_row = Q::row_bytes(d_type, n_ff);
    const size_t a_bytes = tg.row(n_embd);
    const size_t au_bytes = tu.row(n_embd);
    const size_t h_bytes = td.row(n_ff);
    const bool own_act = tu.act_type != tg.act_type;   // up's dot product takes another quantization

    bool any_lut_gu = false, any_lut_d = false, any_raw_gu = false, any_raw_d = false;
    bool any_aos_q3k = false;
    int lut_g_grp = 0, lut_u_grp = 0, lut_d_grp = 0;
    for (int i = 0; i < n; ++i) {
        if (experts[i].aos_q3k_q40) any_aos_q3k = true;
        if (experts[i].tmac_gate && experts[i].tmac_up) {
            any_lut_gu = true;
            lut_g_grp = experts[i].tmac_gu_fmt.group_size;
            lut_u_grp = experts[i].tmac_u_fmt.group_size;
        } else {
            any_raw_gu = true;
        }
        if (experts[i].tmac_down) {
            any_lut_d = true;
            lut_d_grp = experts[i].tmac_d_fmt.group_size;
        } else {
            any_raw_d = true;
        }
    }
    const Rows t_q3k = any_aos_q3k ? rows_of(11) : Rows{};
    const Rows t_q40 = any_aos_q3k ? rows_of(2)  : Rows{};
    const size_t q3k_row_b = any_aos_q3k ? Q::row_bytes(11, n_embd) : 0u;
    const size_t q40_row_b = any_aos_q3k ? Q::row_bytes(2, n_ff) : 0u;
    const size_t q3k_a_bytes = any_aos_q3k ? t_q3k.row(n_embd) : 0u;
    const size_t q40_h_bytes = any_aos_q3k ? t_q40.row(n_ff) : 0u;
    const bool own_act_q3k = any_aos_q3k && (t_q3k.act_type != tg.act_type);
    const bool own_hq_q40  = any_aos_q3k && (t_q40.act_type != td.act_type);
    const Q::TmacIsa tmac_isa = (any_lut_gu || any_lut_d) ? Q::tmac_best_isa() : Q::TmacIsa::Scalar;
    const bool own_lut_u = any_lut_gu && (lut_u_grp != lut_g_grp);
    const size_t x_lut_b = any_lut_gu ? Q::tmac_lut_bytes(n_embd) : 0;
    const size_t x_blk_g = any_lut_gu ? Q::tmac_lut_blocks(n_embd, lut_g_grp) : 0;
    const size_t x_blk_u = own_lut_u ? Q::tmac_lut_blocks(n_embd, lut_u_grp) : 0;
    const size_t h_lut_b = any_lut_d ? Q::tmac_lut_bytes(n_ff) : 0;
    const size_t h_blk_d = any_lut_d ? Q::tmac_lut_blocks(n_ff, lut_d_grp) : 0;

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, act_u, hq, act_q3k, hq_q40;
    static thread_local std::vector<uint8_t> x_lut, x_lut_u, h_lut;
    static thread_local std::vector<float> x_lsc, x_lxs, x_lsc_u, x_lxs_u, h_lsc, h_lxs;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run;
    if (any_raw_gu) {
        act.resize((size_t) rows * a_bytes);
        if (own_act) act_u.resize((size_t) rows * au_bytes);
        if (own_act_q3k) act_q3k.resize((size_t) rows * q3k_a_bytes);
    }
    if (any_raw_d) {
        hq.resize((size_t) n * h_bytes);
        if (own_hq_q40) hq_q40.resize((size_t) n * q40_h_bytes);
    }
    if (any_lut_gu) {
        x_lut.resize((size_t) rows * x_lut_b);
        x_lsc.resize((size_t) rows * x_blk_g);
        x_lxs.resize((size_t) rows * x_blk_g);
        if (own_lut_u) {
            x_lut_u.resize((size_t) rows * x_lut_b);
            x_lsc_u.resize((size_t) rows * x_blk_u);
            x_lxs_u.resize((size_t) rows * x_blk_u);
        }
    }
    if (any_lut_d) {
        h_lut.resize((size_t) n * h_lut_b);
        h_lsc.resize((size_t) n * h_blk_d);
        h_lxs.resize((size_t) n * h_blk_d);
    }
    h.resize((size_t) n * n_ff);
    // Quantizing the activations (or building T-MAC LUTs) takes ~1 us a row.  A few rows are done here: sharing
    // them out cost a round of the workers, more than the rows.  Many rows on one thread kept the others waiting.
    uint8_t* actp = any_raw_gu ? act.data() : nullptr;
    uint8_t* actup = any_raw_gu ? (own_act ? act_u.data() : actp) : nullptr;
    uint8_t* act_q3kp = any_aos_q3k ? (own_act_q3k ? act_q3k.data() : actp) : nullptr;
    const size_t q3k_a_step = own_act_q3k ? q3k_a_bytes : a_bytes;
    uint8_t* xlutp = any_lut_gu ? x_lut.data() : nullptr;
    float* xlscp = any_lut_gu ? x_lsc.data() : nullptr;
    float* xlxsp = any_lut_gu ? x_lxs.data() : nullptr;
    uint8_t* xlutup = any_lut_gu ? (own_lut_u ? x_lut_u.data() : xlutp) : nullptr;
    float* xlscup = any_lut_gu ? (own_lut_u ? x_lsc_u.data() : xlscp) : nullptr;
    float* xlxsup = any_lut_gu ? (own_lut_u ? x_lxs_u.data() : xlxsp) : nullptr;
    const ActFn act_from = tg.act, au_from = tu.act, q3k_act_from = t_q3k.act;
    const auto quantize = [&](int t) {
        const float* xt = x + (size_t) t * n_embd;
        if (any_raw_gu) {
            act_from(xt, actp + (size_t) t * a_bytes, n_embd);
            if (own_act) au_from(xt, actup + (size_t) t * au_bytes, n_embd);
            if (own_act_q3k) q3k_act_from(xt, act_q3kp + (size_t) t * q3k_a_bytes, n_embd);
        }
        if (any_lut_gu) {
            Q::tmac_build_lut(xt, n_embd, lut_g_grp, xlutp + (size_t) t * x_lut_b, xlscp + (size_t) t * x_blk_g,
                              xlxsp + (size_t) t * x_blk_g, tmac_isa);
            if (own_lut_u) {
                Q::tmac_build_lut(xt, n_embd, lut_u_grp, xlutup + (size_t) t * x_lut_b,
                                  xlscup + (size_t) t * x_blk_u, xlxsup + (size_t) t * x_blk_u, tmac_isa);
            }
        }
    };
    if (rows <= kRowsOnCaller)
        for (int t = 0; t < rows; ++t) quantize(t);
    else
        workers.run(rows, quantize);
    const size_t au_step = own_act ? au_bytes : a_bytes;

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    // the runs in the order their products are taken: the late experts' last, so their reads go on meanwhile
    static thread_local std::vector<int> order;
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    float* hp = h.data();
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
    // Rows a task: about four tasks a thread, so the last round leaves few threads idle.  When T-MAC tiles are
    // present, align task boundaries to 32-row tiles (kTmacTileM).
    const int threads = std::max(workers.threads(), 1);
    int per;
    if (any_lut_gu) {
        /* SHALE_Q38_WAVE5_CPU_VRAM: coarsen T-MAC tasks to 64 rows when >= 4 tasks/thread to halve atomic contention */
        const int tiles_total = n_run * ((n_ff + Q::kTmacTileM - 1) / Q::kTmacTileM);
        per = (n_ff >= 2 * Q::kTmacTileM && tiles_total >= 4 * threads) ? (2 * Q::kTmacTileM) : Q::kTmacTileM;
    } else {
        per = (n_run * n_ff) / (4 * threads);
        per = std::clamp(per - per % kRowsStep, kRowsStep, kRowsPerTask);
    }
    const int gu_tasks = (n_ff + per - 1) / per;
    // The task that finishes an expert's run quantizes its uses' rows (or builds down LUTs) for the down products:
    // a round of the workers less than doing it after all of them.
    uint8_t* hqp = any_raw_d ? hq.data() : nullptr;
    uint8_t* hqp_q40 = any_aos_q3k ? (own_hq_q40 ? hq_q40.data() : hqp) : nullptr;
    const size_t q40_h_step = own_hq_q40 ? q40_h_bytes : h_bytes;
    uint8_t* hlutp = any_lut_d ? h_lut.data() : nullptr;
    float* hlscp = any_lut_d ? h_lsc.data() : nullptr;
    float* hlxsp = any_lut_d ? h_lxs.data() : nullptr;
    const ActFn hq_from = td.act, q40_hq_from = t_q40.act;
    /* SHALE_Q38_WAVE5_CPU_VRAM: 64B cache-line padded left_of to eliminate 16-core MESI false sharing */
    static thread_local std::vector<PaddedAtomicInt> left_of;
    if (left_of.size() < (size_t) n_run) left_of = std::vector<PaddedAtomicInt>((size_t) n_run);
    for (int u = 0; u < n_run; ++u) left_of[(size_t) u].v.store(gu_tasks, std::memory_order_relaxed);
    PaddedAtomicInt* leftp = left_of.data();
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    workers.run(first + n_run * gu_tasks, [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
        if (late && late[byp[i0]]) (*wait)(byp[i0]);
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * per, r1 = std::min(n_ff, r0 + per);
        if (e.tmac_gate && e.tmac_up) {
            const size_t g_tile_b = Q::tmac_tile_bytes(n_embd, e.tmac_gu_fmt);
            const size_t u_tile_b = Q::tmac_tile_bytes(n_embd, e.tmac_u_fmt);
            const size_t u_blk_step = own_lut_u ? x_blk_u : x_blk_g;
            for (int r = r0; r < r1; r += Q::kTmacTileM) {
                const int nr = std::min(Q::kTmacTileM, r1 - r);
                const size_t tile_idx = (size_t) (r / Q::kTmacTileM);
                const uint8_t* g_tile = e.tmac_gate + tile_idx * g_tile_b;
                const uint8_t* u_tile = e.tmac_up + tile_idx * u_tile_b;
                for (int i = i0; i < i1;) {
                    const int m = std::min(kUses, i1 - i);
                    const uint8_t *gluts[kUses], *uluts[kUses];
                    const float *gscs[kUses], *gxss[kUses], *uscs[kUses], *uxss[kUses];
                    alignas(32) float gbuf[kUses][Q::kTmacTileM], ubuf[kUses][Q::kTmacTileM];
                    float *gout[kUses], *uout[kUses];
                    for (int k = 0; k < m; ++k) {
                        const size_t row_id = (size_t) experts[byp[i + k]].row;
                        gluts[k] = xlutp + row_id * x_lut_b;
                        gscs[k] = xlscp + row_id * x_blk_g;
                        gxss[k] = xlxsp + row_id * x_blk_g;
                        uluts[k] = xlutup + row_id * x_lut_b;
                        uscs[k] = xlscup + row_id * u_blk_step;
                        uxss[k] = xlxsup + row_id * u_blk_step;
                        gout[k] = gbuf[k];
                        uout[k] = ubuf[k];
                    }
                    Q::tmac_gemv_tile(g_tile, n_embd, e.tmac_gu_fmt, gluts, gscs, gxss, m, gout, tmac_isa);
                    Q::tmac_gemv_tile(u_tile, n_embd, e.tmac_u_fmt, uluts, uscs, uxss, m, uout, tmac_isa);
                    for (int k = 0; k < m; ++k, ++i) {
                        const int j = byp[i];
                        float* dst = hp + (size_t) j * n_ff + r;
                        for (int q = 0; q < nr; ++q) {
                            float g = gbuf[k][q] * e.gate_scale, uv = ubuf[k][q] * e.up_scale;
                            if (situ_beta > 0.f) {
                                if (situ_lb > 0.f) uv = situ_lb * std::tanh(uv / situ_lb);
                                dst[q] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
                                continue;
                            }
                            if (gelu) {
                                dst[q] = 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uv;
                                continue;
                            }
                            g = std::min(g, limit);
                            uv = std::clamp(uv, -limit, limit);
                            dst[q] = fast_silu(g) * uv;
                        }
                    }
                }
            }
        } else {
            // Four weight rows at a time (Rows::x4, a format's four-row kernel), the last few one by one.
            const bool is_q3k = e.aos_q3k_q40 != 0u;
            const Rows& eg_t = is_q3k ? t_q3k : tg;
            const Rows& eu_t = is_q3k ? t_q3k : tu;
            const size_t eg_row = is_q3k ? q3k_row_b : gu_row;
            const size_t eu_row = is_q3k ? q3k_row_b : u_row;
            for (int r = r0; r < r1;) {
                const int nr = r + 4 <= r1 ? 4 : 1;
                const uint8_t* gate = e.gate + (size_t) r * eg_row;
                const uint8_t* up = e.up + (size_t) r * eu_row;
                for (int i = i0; i < i1;) {
                    const int m = std::min(kUses, i1 - i);
                    float gs[4][kUses], us[4][kUses];
                    const void *as[kUses], *aus[kUses];
                    if (is_q3k) {
                        for (int k = 0; k < m; ++k) {
                            as[k] = act_q3kp + (size_t) experts[byp[i + k]].row * q3k_a_step;
                            aus[k] = as[k];
                        }
                    } else {
                        for (int k = 0; k < m; ++k) {
                            as[k] = actp + (size_t) experts[byp[i + k]].row * a_bytes;
                            aus[k] = actup + (size_t) experts[byp[i + k]].row * au_step;
                        }
                    }
                    products(eg_t, n_embd, nr, m, gs, gate, eg_row, as);
                    products(eu_t, n_embd, nr, m, us, up, eu_row, aus);
                    for (int k = 0; k < m; ++k, ++i) {
                        const int j = byp[i];
                        for (int q = 0; q < nr; ++q) {
                            float g = gs[q][k] * e.gate_scale, uv = us[q][k] * e.up_scale;
                            float& hv = hp[(size_t) j * n_ff + r + q];
                            if (situ_beta > 0.f) {
                                if (situ_lb > 0.f) uv = situ_lb * std::tanh(uv / situ_lb);
                                hv = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
                                continue;
                            }
                            if (gelu) {
                                hv = 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uv;
                                continue;
                            }
                            g = std::min(g, limit);
                            uv = std::clamp(uv, -limit, limit);
                            hv = g / (1.f + std::exp(-g)) * uv;
                        }
                    }
                }
                r += nr;
            }
        }
        // the last of the run's tasks sees every other one's rows (release by each, acquire by the last)
        if (leftp[u].v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const float dskip = tmac_down_skip_thr();
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                if (e.tmac_down) {
                    float* sc_j = hlscp + (size_t) j * h_blk_d;
                    float* xs_j = hlxsp + (size_t) j * h_blk_d;
                    Q::tmac_build_lut(hp + (size_t) j * n_ff, n_ff, e.tmac_d_fmt.group_size,
                                      hlutp + (size_t) j * h_lut_b, sc_j, xs_j, tmac_isa);
                    if (dskip > 0.0f && h_blk_d > 0) {
                        float mx = 0.0f;
                        for (size_t b = 0; b < h_blk_d; ++b) if (sc_j[b] > mx) mx = sc_j[b];
                        const float cut = mx * dskip;
                        for (size_t b = 0; b < h_blk_d; ++b) {
                            if (sc_j[b] < cut) { sc_j[b] = 0.0f; xs_j[b] = 0.0f; }
                        }
                    }
                } else if (e.aos_q3k_q40 && own_hq_q40) {
                    q40_hq_from(hp + (size_t) j * n_ff, hqp_q40 + (size_t) j * q40_h_bytes, n_ff);
                } else {
                    hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff);
                }
            }
        }
    });

    static const bool multirow_down = [] {
        const char* v = std::getenv("STRATA_EXPERIMENT_DOWN_MULTIROW");
        return v && std::strcmp(v, "1") == 0;
    }();
    const int d_per = any_lut_d ? Q::kTmacTileM : kRowsPerDownTask;
    const int d_tasks = (n_embd + d_per - 1) / d_per;
    workers.run(d_tasks, [&](int t) {
        const int r0 = t * d_per, r1 = std::min(n_embd, r0 + d_per);
        const int span = r1 - r0;
        if (any_lut_d) {
            static thread_local std::vector<float> tile_one;
            tile_one.resize((size_t) Q::kTmacTileM * (size_t) n);
            const size_t tile_idx = (size_t) (r0 / Q::kTmacTileM);
            for (int u = 0; u < n_run; ++u) {
                const int i0 = runp[u], i1 = runp[u + 1];
                const CpuExpert& e = experts[byp[i0]];
                if (e.tmac_down) {
                    const size_t d_tile_b = Q::tmac_tile_bytes(n_ff, e.tmac_d_fmt);
                    const uint8_t* d_tile = e.tmac_down + tile_idx * d_tile_b;
#if defined(__x86_64__) || defined(_M_X64)
                    /* SHALE_Q38_WAVE40_CPP_TURBO: 0-ULP cross-expert DDR3 latency hiding prefetch */
                    if (u + 1 < n_run) {
                        const CpuExpert& en = experts[byp[runp[u + 1]]];
                        if (en.tmac_down) {
                            const char* pfn = reinterpret_cast<const char*>(en.tmac_down + tile_idx * d_tile_b);
                            _mm_prefetch(pfn + 0, _MM_HINT_T0);
                            _mm_prefetch(pfn + 64, _MM_HINT_T0);
                            _mm_prefetch(pfn + 128, _MM_HINT_T0);
                            _mm_prefetch(pfn + 192, _MM_HINT_T0);
                            _mm_prefetch(pfn + 256, _MM_HINT_T0);
                            _mm_prefetch(pfn + 320, _MM_HINT_T0);
                        }
                    }
#endif
                    for (int i = i0; i < i1;) {
                        const int m = std::min(kUses, i1 - i);
                        const uint8_t* dluts[kUses];
                        const float *dscs[kUses], *dxss[kUses];
                        alignas(32) float dbuf[kUses][Q::kTmacTileM];
                        float* dout[kUses];
                        for (int k = 0; k < m; ++k) {
                            const size_t j = (size_t) byp[i + k];
                            dluts[k] = hlutp + j * h_lut_b;
                            dscs[k] = hlscp + j * h_blk_d;
                            dxss[k] = hlxsp + j * h_blk_d;
                            dout[k] = dbuf[k];
                        }
                        Q::tmac_gemv_tile(d_tile, n_ff, e.tmac_d_fmt, dluts, dscs, dxss, m, dout, tmac_isa);
                        for (int k = 0; k < m; ++k, ++i) {
                            const int j = byp[i];
                            for (int q = 0; q < span; ++q) tile_one[(size_t) q * n + j] = dbuf[k][q];
                        }
                    }
                } else {
                    const bool is_q40 = e.aos_q3k_q40 != 0u;
                    const Rows& ed_t = is_q40 ? t_q40 : td;
                    const size_t ed_row = is_q40 ? q40_row_b : d_row;
                    const uint8_t* hbase = is_q40 ? hqp_q40 : hqp;
                    const size_t hstep = is_q40 ? q40_h_step : h_bytes;
                    for (int r = r0; r < r1;) {
                        const int nr = ed_t.x4 && r + 4 <= r1 ? 4 : 1;
                        const uint8_t* down = e.down + (size_t) r * ed_row;
                        for (int i = i0; i < i1; ++i) {
                            const int j = byp[i];
                            const uint8_t* hj = hbase + (size_t) j * hstep;
                            if (nr == 4) {
                                float o[4];
                                ed_t.x4(n_ff, o, down, ed_row, hj);
                                for (int q = 0; q < 4; ++q) tile_one[(size_t) (r - r0 + q) * n + j] = o[q];
                            } else {
                                float o1 = 0.f;
                                ed_t.dot(n_ff, &o1, down, hj);
                                tile_one[(size_t) (r - r0) * n + j] = o1;
                            }
                        }
                        r += nr;
                    }
                }
            }
            /* SHALE_Q38_WAVE29A_GREENCTX_ASYNC: row-major contiguous writeback to pinned h_cpu_/h_cpu_def_ (0-ULP) */
            static const bool contig_out = [] {
                const char* v = std::getenv("STRATA_CPU_OUT_CONTIG");
                return !(v && v[0] != '\0' && std::atoi(v) == 0);
            }();
            if (contig_out) {
                int j0 = 0;
                for (int row = 0; row < rows; ++row) {
                    int j1 = j0;
                    while (j1 < n && experts[j1].row == row) ++j1;
                    float* dst = out + (size_t) row * n_embd + r0;
                    for (int q = 0; q < span; ++q) {
                        const float* s = tile_one.data() + (size_t) q * n;
                        float acc = 0.f;
                        for (int j = j0; j < j1; ++j) acc += experts[j].weight * s[j];
                        dst[q] = acc;
                    }
                    j0 = j1;
                }
            } else {
                for (int q = 0; q < span; ++q) {
                    const float* s = tile_one.data() + (size_t) q * n;
                    int j = 0;
                    for (int row = 0; row < rows; ++row) {
                        float acc = 0.f;
                        for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                        out[(size_t) row * n_embd + r0 + q] = acc;
                    }
                }
            }
            return;
        }

        static thread_local std::vector<float> one;   // an output value of every use, for each of up to four rows
        one.resize((size_t) 4 * n);
        const bool can_x4_all = td.x4 && (!any_aos_q3k || t_q40.x4);
        for (int r = r0; r < r1;) {
            const int nr = can_x4_all && r + 4 <= r1 ? 4 : 1;   // four rows a call where the format has a four-row kernel
            for (int u = 0; u < n_run; ++u) {
                const CpuExpert& eu = experts[byp[runp[u]]];
                const bool is_q40 = eu.aos_q3k_q40 != 0u;
                const Rows& ed_t = is_q40 ? t_q40 : td;
                const size_t ed_row = is_q40 ? q40_row_b : d_row;
                const uint8_t* hbase = is_q40 ? hqp_q40 : hqp;
                const size_t hstep = is_q40 ? q40_h_step : h_bytes;
                const uint8_t* down = eu.down + (size_t) r * ed_row;
                if (multirow_down && rows > 1 && nr == 1 && ed_t.dots && runp[u + 1] - runp[u] > 1) {
                    for (int i = runp[u]; i < runp[u + 1];) {
                        const int m = std::min(kUses, runp[u + 1] - i);
                        const void* a[kUses];
                        float o[kUses];
                        for (int k = 0; k < m; ++k) a[k] = hbase + (size_t) byp[i + k] * hstep;
                        ed_t.dots(n_ff, m, o, down, a);
                        for (int k = 0; k < m; ++k) one[(size_t) byp[i + k]] = o[k];
                        i += m;
                    }
                    continue;
                }
                for (int i = runp[u]; i < runp[u + 1]; ++i) {
                    const int j = byp[i];
                    const uint8_t* hj = hbase + (size_t) j * hstep;
                    if (nr == 4) {
                        float o[4];
                        ed_t.x4(n_ff, o, down, ed_row, hj);
                        for (int q = 0; q < 4; ++q) one[(size_t) q * n + j] = o[q];
                    } else {
                        ed_t.dot(n_ff, one.data() + j, down, hj);
                    }
                }
            }
            // a token's sum in the order its experts were given: the order it has in a call of its own
            /* SHALE_Q38_WAVE29A_GREENCTX_ASYNC: row-major contiguous writeback (0-ULP) */
            static const bool contig_out_raw = [] {
                const char* v = std::getenv("STRATA_CPU_OUT_CONTIG");
                return !(v && v[0] != '\0' && std::atoi(v) == 0);
            }();
            if (contig_out_raw) {
                int j0 = 0;
                for (int row = 0; row < rows; ++row) {
                    int j1 = j0;
                    while (j1 < n && experts[j1].row == row) ++j1;
                    float* dst = out + (size_t) row * n_embd + r;
                    for (int q = 0; q < nr; ++q) {
                        const float* s = one.data() + (size_t) q * n;
                        float acc = 0.f;
                        for (int j = j0; j < j1; ++j) acc += experts[j].weight * s[j];
                        dst[q] = acc;
                    }
                    j0 = j1;
                }
            } else {
                for (int q = 0; q < nr; ++q) {
                    const float* s = one.data() + (size_t) q * n;
                    int j = 0;
                    for (int row = 0; row < rows; ++row) {
                        float acc = 0.f;
                        for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                        out[(size_t) row * n_embd + r + q] = acc;
                    }
                }
            }
            r += nr;
        }
    });
}

}  // namespace strata::poly
