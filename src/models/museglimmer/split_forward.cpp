// src/models/museglimmer/split_forward.cpp - a split's run over the cards (split_run.hpp): the later cards' scratch and the
// hand-off, a window's graphs, a prompt chunk's or a picture's rows card by card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {

// Card-0 device layout for SplitShared::PipeState (used by both init_pipe and pipe_card0_bytes so sizing never drifts).
template <class AllocHead, class AllocC0>
void lay_pipe_card0(SplitShared::PipeState& pipe, const Geometry& g, int rows, bool drafter, bool mx8,
                    bool with_ws, AllocHead&& alloc_head, AllocC0&& alloc_c0) {
    const int64_t E = g.n_embd;
    const size_t x_b = (size_t) rows * (size_t) E * 4;
    const size_t act_b = (size_t) rows * (size_t) E * 2;
    SplitShared::PipeHead& h = pipe.head;
    h.xn = static_cast<float*>(alloc_head(x_b));
    h.act = alloc_head(std::max<size_t>(wg::act_bytes(E), act_b));
    if (mx8) {
        h.mx_in = static_cast<float*>(alloc_head(x_b));
        h.mx_q = alloc_head(bk::native_q8_1_bytes((int) E, rows));
    }
    if (with_ws) {
        window_workspace(g, h.ws.partial_floats, h.ws.tickets_n, mx8);
        const size_t groups = (size_t) ((rows + wg::kRows - 1) / wg::kRows);
        h.ws.partial_floats *= groups;
        h.ws.tickets_n *= groups;
        if (h.ws.tickets_n) {
            h.ws.partial = static_cast<float*>(alloc_head(h.ws.partial_floats * 4));
            h.ws.tickets = static_cast<int32_t*>(alloc_head(h.ws.tickets_n * 4));
        }
    }
    if (drafter && g.draft.layers > 0) {
        const size_t kd_b = (size_t) rows * (size_t) g.draft.n_kv * (size_t) g.draft.hd * 4;
        h.dtmp = static_cast<float*>(alloc_head(x_b));
        h.dk = static_cast<float*>(alloc_head(kd_b));
        h.dv = static_cast<float*>(alloc_head(kd_b));
        for (int c = 0; c < 2; ++c) {
            pipe.dacc[c] = static_cast<float*>(alloc_c0(x_b));
            pipe.cpos_d[c] = static_cast<int32_t*>(alloc_c0((size_t) rows * 3 * 4));
        }
    }
}

template <class Body>
core::CapturedGraph* capture_pipe_graph(model::GraphLru<core::CapturedGraph>& cache,
                                        const std::vector<uint64_t>& key, cudaStream_t st, Body&& body,
                                        std::string& err) {
    if (core::CapturedGraph* g = cache.find(key)) return g;
    for (int attempt = 0; attempt < 2; ++attempt) {
        cache.make_room();
        core::CapturedGraph fresh;
        if (!fresh.begin(st, err)) return nullptr;
        try {
            body();
        } catch (const std::exception& e) {
            abandon_capture(st);
            err = e.what();
            return nullptr;
        } catch (...) {
            abandon_capture(st);
            throw;
        }
        if (fresh.end(st, err)) return &cache.insert(key, std::move(fresh));
        if (attempt == 0 && fresh.status() == cudaErrorMemoryAllocation && cache.size() > 0) {
            (void) cudaGetLastError();
            err.clear();
            cache.clear();
            continue;
        }
        return nullptr;
    }
    return nullptr;
}

}  // namespace

uint64_t pipe_card0_bytes(const Geometry& g, int rows, bool drafter, bool mx8) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 256));
        return mark;
    };
    int devs = 0;
    const bool has_gpu = cudaGetDeviceCount(&devs) == cudaSuccess && devs > 0;
    if (!has_gpu) (void) cudaGetLastError();
    SplitShared::PipeState dummy;
    lay_pipe_card0(dummy, g, rows, drafter, mx8, has_gpu, count, count);
    return sum;
}

SplitShared::~SplitShared() {
    sync();
    reset_pipe();
    batch.clear();
    for (Card& c : cards) {
        const core::OnDevice on(c.dev);
        c.sh.reset();
        if (c.done) cudaEventDestroy(c.done);
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    for (void* p : host) cudaFreeHost(p);
}

bool SplitShared::sync() const {
    bool ok = true;
    for (const Card& c : cards)
        if (c.stream) {
            const core::OnDevice on(c.dev);
            ok &= cudaStreamSynchronize(c.stream) == cudaSuccess;
        }
    if (!cards.empty() && (pipe.c0_stream || pipe.head_stream)) {
        const core::OnDevice on(cards[0].dev);
        if (pipe.c0_stream) ok &= cudaStreamSynchronize(pipe.c0_stream) == cudaSuccess;
        if (pipe.head_stream) ok &= cudaStreamSynchronize(pipe.head_stream) == cudaSuccess;
    }
    return ok;
}

void SplitShared::reset_pipe() {
    if (!cards.empty()) {
        const core::OnDevice on0(cards[0].dev);
        for (int i = 0; i < 2; ++i) {
            pipe.g0[i].clear();
            pipe.g1_head[i].clear();
            if (pipe.c0_done[i]) {
                cudaEventDestroy(pipe.c0_done[i]);
                pipe.c0_done[i] = nullptr;
            }
        }
        if (pipe.c0_stream) {
            cudaStreamDestroy(pipe.c0_stream);
            pipe.c0_stream = nullptr;
        }
        if (pipe.head_stream) {
            cudaStreamDestroy(pipe.head_stream);
            pipe.head_stream = nullptr;
        }
        for (void* p : pipe.head.bufs) cudaFree(p);
        pipe.head = PipeHead{};
        for (void* p : pipe.c0_bufs) cudaFree(p);
        pipe.c0_bufs.clear();
    }
    if (cards.size() >= 2) {
        const core::OnDevice on1(cards[1].dev);
        for (int i = 0; i < 2; ++i) {
            pipe.g1_c1[i].clear();
            if (pipe.c1_done[i]) {
                cudaEventDestroy(pipe.c1_done[i]);
                pipe.c1_done[i] = nullptr;
            }
        }
    }
    for (void* p : pipe.host_bufs) cudaFreeHost(p);
    pipe.host_bufs.clear();
    for (int i = 0; i < 2; ++i) {
        pipe.into[i] = Hand{};
        pipe.io_h[i] = nullptr;
        pipe.cpos_h[i] = nullptr;
        pipe.dacc[i] = nullptr;
        pipe.cpos_d[i] = nullptr;
    }
    pipe.next_chain = 0;
    pipe.ready = false;
}

bool SplitShared::init_pipe(const MuseGlimmerModel& m, int rows) {
    if (m.cut().cards() != 2 || m.device_of(0) == m.device_of(1) || m.kv_host_vmm() || m.sessions() <= 1) return false;
    const Geometry& g = m.geo();
    const int64_t E = g.n_embd;
    const size_t x_b = (size_t) rows * (size_t) E * 4;
    const size_t act_b = (size_t) rows * (size_t) E * 2;
    auto fail = [&] {
        (void) cudaGetLastError();
        reset_pipe();
        return false;
    };
    // Double-buffered mapped handoff Card 0 -> Card 1.
    void* hp = nullptr;
    const size_t hand_bytes = 2 * (x_b + act_b);
    if (cudaHostAlloc(&hp, hand_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return fail();
    pipe.host_bufs.push_back(hp);
    std::memset(hp, 0, hand_bytes);
    void* hd = nullptr;
    if (cudaHostGetDevicePointer(&hd, hp, 0) != cudaSuccess) return fail();
    uint8_t* at = static_cast<uint8_t*>(hd);
    for (int c = 0; c < 2; ++c) {
        pipe.into[c].x = reinterpret_cast<float*>(at);
        pipe.into[c].act = reinterpret_cast<float*>(at + x_b);
        at += x_b + act_b;
    }
    // Double-buffered pinned staging for tokens/positions (and drafter context positions).
    const size_t io_bytes = (size_t) 2 * (size_t) rows * 4;
    void* io_all = nullptr;
    if (cudaMallocHost(&io_all, 2 * io_bytes) != cudaSuccess) return fail();
    pipe.host_bufs.push_back(io_all);
    std::memset(io_all, 0, 2 * io_bytes);
    for (int c = 0; c < 2; ++c) pipe.io_h[c] = static_cast<int32_t*>(io_all) + (size_t) c * 2 * (size_t) rows;
    if (m.has_drafter()) {
        const size_t cpos_bytes = (size_t) rows * 3 * 4;
        void* cp_all = nullptr;
        if (cudaMallocHost(&cp_all, 2 * cpos_bytes) != cudaSuccess) return fail();
        pipe.host_bufs.push_back(cp_all);
        std::memset(cp_all, 0, 2 * cpos_bytes);
        for (int c = 0; c < 2; ++c) pipe.cpos_h[c] = static_cast<int32_t*>(cp_all) + (size_t) c * (size_t) rows * 3;
    }
    // Card 0 streams, events, head scratch, and per-chain drafter buffers.
    {
        const core::OnDevice on0(cards[0].dev);
        if (cudaStreamCreateWithFlags(&pipe.c0_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&pipe.head_stream, cudaStreamNonBlocking) != cudaSuccess)
            return fail();
        for (int c = 0; c < 2; ++c)
            if (cudaEventCreateWithFlags(&pipe.c0_done[c], cudaEventDisableTiming) != cudaSuccess) return fail();
        bool ok = true;
        auto alloc_into = [&](std::vector<void*>& dst, size_t bytes) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            dst.push_back(p);
            return p;
        };
        PipeHead& h = pipe.head;
        lay_pipe_card0(
            pipe, g, rows, m.has_drafter(), m.pack().mx8, /*with_ws=*/true,
            [&](size_t bytes) { return alloc_into(h.bufs, bytes); },
            [&](size_t bytes) { return alloc_into(pipe.c0_bufs, bytes); });
        if (ok && h.ws.tickets_n && cudaMemset(h.ws.tickets, 0, h.ws.tickets_n * 4) != cudaSuccess) ok = false;
        if (!ok) return fail();
    }
    // Card 1 completion events per chain.
    {
        const core::OnDevice on1(cards[1].dev);
        for (int c = 0; c < 2; ++c)
            if (cudaEventCreateWithFlags(&pipe.c1_done[c], cudaEventDisableTiming) != cudaSuccess) return fail();
    }
    pipe.ready = true;
    return true;
}

bool SplitShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    const int n = m.cut().cards();
    const size_t E = (size_t) m.geo().n_embd;
    cards.resize((size_t) n);
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.device_of(c);
        const core::OnDevice on(cd.dev);
        if (cudaEventCreateWithFlags(&cd.done, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        if (c == 0) continue;
        if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(cd.dev);
            return false;
        }
        cd.sh = std::make_unique<Shared>();
        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(cd.dev) + ": " + err;
            return false;
        }
    }
    // the hand-off: each later card's input (x fp32, act bf16), then the rows back
    const size_t x = (size_t) rows * E * 4, act = (size_t) rows * E * 2;
    int taps = 0;
    for (int j = 0; j < kTaps; ++j) taps += m.has_drafter() && m.card_of(kTapLayers[j]) > 0;
    const size_t bytes = (size_t) (n - 1) * (x + act) + x + (size_t) taps * x;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for the split's hand-off";
        return false;
    }
    host.push_back(p);
    std::memset(p, 0, bytes);
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "the split's hand-off is not mapped";
        return false;
    }
    uint8_t* at = static_cast<uint8_t*>(d);
    into.assign((size_t) n, Hand{});
    for (int c = 1; c < n; ++c) {
        Hand& h = into[(size_t) c];
        h.x = reinterpret_cast<float*>(at);
        h.act = reinterpret_cast<float*>(at + x);
        at += x + act;
    }
    ret = reinterpret_cast<float*>(at);
    at += x;
    tap.assign(kTaps, nullptr);
    for (int j = 0; j < kTaps; ++j)
        if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
            tap[(size_t) j] = reinterpret_cast<float*>(at);
            at += x;
        }
    if (n == 2 && m.device_of(0) != m.device_of(1) && !m.kv_host_vmm() && m.sessions() > 1 && !init_pipe(m, rows))
        basalt::log::warn("basalt museglimmer", "split pipeline scratch unavailable; falling back to serial split batches");
    return true;
}

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, sh_->R, err)) return false;
    sh_->split = std::move(sp);
    return true;
}

bool Session::split_sync() const {
    return !sh_ || !sh_->split || sh_->split->sync();
}

// The main card sends its layers' rows to the next card.
void Session::split_main_body(int rows, int64_t dma_prefix, SplitGraph* share) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    {
        bk::PdlScope pdl(true, true);
        embed_tokens(m_, x.io, rows, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        layers(x, 0, m_.cut().end(0), rows, stream_, false, dma_prefix, share);
    }
    const SplitShared::Hand& h = sp.into[1];
    bk::copy_from_mapped(h.x, x.x, n, stream_);
    bk::copy_from_mapped(h.act, static_cast<const float*>(x.act), n / 2, stream_);
}

void Session::split_head_body(int rows, int head, float* logits) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    for (int j = 0; j < kTaps; ++j)   // the later cards' taps, in j order after the main card's
        if (sp.tap[(size_t) j]) {
            bk::copy_from_mapped(x.mlp, sp.tap[(size_t) j], n, stream_);
            drafter_tap(j, x.mlp, rows);
        }
    if (head <= 0) return;
    bk::copy_from_mapped(x.xn + (size_t) (rows - head) * E, sp.ret + (size_t) (rows - head) * E, (int64_t) head * E, stream_);
    bk::PdlScope pdl(true, true);
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// A later card: the rows of the card before it, its layers, the rows on to the next card or (the last) back to the main one.
void Session::split_card_body(int card, int rows, int64_t dma_prefix, SplitGraph* share) {
    SplitShared& sp = *sh_->split;
    SplitShared::Card& cd = sp.cards[(size_t) card];
    Shared& x = *cd.sh;
    const cudaStream_t st = cd.stream;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    const SplitShared::Hand& in = sp.into[(size_t) card];
    bk::copy_from_mapped(x.x, in.x, n, st);
    bk::copy_from_mapped(static_cast<float*>(x.act), in.act, n / 2, st);
    {
        bk::PdlScope pdl(true, true);
        layers(x, m_.cut().begin(card), m_.cut().end(card), rows, st, false, dma_prefix, share);
    }
    if (card + 1 < m_.cut().cards()) {
        const SplitShared::Hand& out = sp.into[(size_t) card + 1];
        bk::copy_from_mapped(out.x, x.x, n, st);
        bk::copy_from_mapped(out.act, static_cast<const float*>(x.act), n / 2, st);
    } else {
        bk::copy_from_mapped(sp.ret, x.xn, n, st);
    }
}

// Capture the entire window before submitting its first graph. A failed submission leaves
// only a finite prefix of the chain in flight, with no waits on unsubmitted work.
bool Session::split_window(int rows, int head, float* logits, uint64_t shape, std::string& err, int64_t dma_prefix,
                           bool share) {
    if (share) shape |= 1ull << 61;
    SplitShared& sp = *sh_->split;
    const int n = m_.cut().cards();
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !sp.sync()) {
        err = "a card's stream failed";
        return false;
    }
    for (int c = 1; c < n; ++c) {   // the rows' tokens and positions, as the main card staged them
        SplitShared::Card& cd = sp.cards[(size_t) c];
        const core::OnDevice on(cd.dev);
        const auto e = cudaMemcpyAsync(cd.sh->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, cd.stream);
        if (e != cudaSuccess) {
            err = std::string("split input copy: ") + cudaGetErrorString(e);
            return false;
        }
    }
    std::vector<SplitGraph>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) rows};
        for (int i = 0; i < view_->n; ++i) {
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
            if (m_.kv_host_vmm()) {
                key.push_back((uint64_t) host_dma_prefix(view_->reqs[i].pos));
                key.push_back((uint64_t) host_stage_bucket(view_->reqs[i].pos + view_->reqs[i].n_tokens, m_.context()));
            }
        }
        gs = sp.batch.find(key);
    } else if (auto it = split_graphs_.find(shape); it != split_graphs_.end()) {
        gs = &it->second;
    }
    if (!gs) {
        std::vector<SplitGraph> fresh((size_t) n + 1);
        for (int c = 0; c < n; ++c) {
            const core::OnDevice on(m_.device_of(c));
            const cudaStream_t st = c > 0 ? sp.cards[(size_t) c].stream : stream_;
            SplitGraph& graph = fresh[(size_t) c];
            if (!graph.tail.begin(st, err)) return false;
            try {
                if (c > 0) split_card_body(c, rows, dma_prefix, share ? &graph : nullptr);
                else split_main_body(rows, dma_prefix, share ? &graph : nullptr);
            } catch (...) {
                abandon_capture(st);
                throw;
            }
            if (!graph.tail.end(st, err)) return false;
        }
        if (head > 0 || std::any_of(sp.tap.begin(), sp.tap.end(), [](const float* p) { return p != nullptr; })) {
            if (!fresh.back().tail.begin(stream_, err)) return false;
            split_head_body(rows, head, logits);
            if (!fresh.back().tail.end(stream_, err)) return false;
        }
        gs = view_ ? &sp.batch.insert(std::move(key), std::move(fresh)) : &(split_graphs_[shape] = std::move(fresh));
    }
    auto stream = [&](int c) { return c == 0 ? stream_ : sp.cards[(size_t) c].stream; };
    auto launch = [&](int c) {
        if (c == n) return !gs->back().tail.valid() || gs->back().tail.launch(stream_, err);
        const core::OnDevice on(m_.device_of(c));
        const SplitGraph& graph = (*gs)[(size_t) c];
        if (!graph.groups.empty() && !run_heads(graph, c, err)) return false;
        if (!graph.tail.launch(stream(c), err)) return false;
        const auto e = cudaEventRecord(sp.cards[(size_t) c].done, stream(c));
        if (e == cudaSuccess) return true;
        err = std::string("split event record: ") + cudaGetErrorString(e);
        return false;
    };
    auto wait = [&](int from, int to) {
        const core::OnDevice on(m_.device_of(to));
        const auto e = cudaStreamWaitEvent(stream(to), sp.cards[(size_t) from].done, 0);
        if (e == cudaSuccess) return true;
        err = std::string("split stream wait: ") + cudaGetErrorString(e);
        return false;
    };
    return launch_split(n, launch, wait);
}

namespace {

std::vector<uint64_t> pipe_graph_key(const model::BatchView& v) {
    std::vector<uint64_t> key;
    key.reserve(1 + (size_t) v.n * 3);
    key.push_back((uint64_t) v.w.rows);
    for (int i = 0; i < v.n; ++i)
        key.insert(key.end(),
                   {(uint64_t) (uintptr_t) v.ss[i], (uint64_t) v.w.segs[(size_t) i].rows, (uint64_t) v.head[i]});
    return key;
}

}  // namespace

void Session::pipe_c0_body(int rows, int chain, cudaStream_t st) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    {
        bk::PdlScope pdl(true, true);
        embed_tokens(m_, x.io, rows, x.x, st);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, st);
        layers(x, 0, m_.cut().end(0), rows, st, false, 0, nullptr, sp.pipe.dacc[chain]);
    }
    const SplitShared::Hand& h = sp.pipe.into[chain];
    bk::copy_from_mapped(h.x, x.x, n, st);
    bk::copy_from_mapped(h.act, static_cast<const float*>(x.act), n / 2, st);
}

void Session::pipe_c1_body(int rows, int chain, cudaStream_t st) {
    SplitShared& sp = *sh_->split;
    Shared& x = *sp.cards[1].sh;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    const SplitShared::Hand& in = sp.pipe.into[chain];
    bk::copy_from_mapped(x.x, in.x, n, st);
    bk::copy_from_mapped(static_cast<float*>(x.act), in.act, n / 2, st);
    {
        bk::PdlScope pdl(true, true);
        layers(x, m_.cut().begin(1), m_.cut().end(1), rows, st, false, 0, nullptr);
    }
    bk::copy_from_mapped(sp.ret, x.xn, n, st);
}

void Session::pipe_head_body(const model::BatchView& v, int chain, cudaStream_t st) {
    SplitShared& sp = *sh_->split;
    SplitShared::PipeHead& h = sp.pipe.head;
    const int rows = v.w.rows;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    for (int j = 0; j < kTaps; ++j)
        if (sp.tap[(size_t) j]) {
            bk::copy_from_mapped(h.xn, sp.tap[(size_t) j], n, st);
            drafter_tap(j, h.xn, rows, st, sp.pipe.dacc[chain], h.act, h.dtmp, &h.ws);
        }
    bk::copy_from_mapped(h.xn, sp.ret, n, st);
    {
        bk::PdlScope pdl(true, true);
        wg::pack(h.xn, E, E, rows, h.act, st);
        const Mat& hm = m_.head();
        head_product(h, hm, sh_->hraw, hm.rows, rows, h.act, st);
        softcap_rows(sh_->hraw, hm.rows, rows, g_.n_vocab, g_.out_mult, g_.softcap, sh_->blog, st);
    }
    if (ds_ && !no_context(v)) pipe_batch_commit(v, chain, st);
}

bool Session::batch_forward_stage0(const model::BatchView& v, std::string& err) {
    bool ok_exit = false;
    struct Guard {
        Session& lead;
        const model::BatchView& v;
        bool& ok;
        ~Guard() {
            lead.view_ = nullptr;
            for (int i = 0; i < v.n; ++i) {
                auto* s = static_cast<Session*>(v.ss[i]);
                s->in_stage0_ = false;
                if (!ok) s->stale_ = true;
            }
            if (!ok) {
                lead.pending_takes_.clear();
                lead.active_batch_.clear();
            }
        }
    } guard{*this, v, ok_exit};
    for (int i = 0; i < v.n; ++i) static_cast<Session*>(v.ss[i])->mirrored_ = 0;
    view_ = &v;
    const core::OnDevice on(m_.device_of(0));
    SplitShared::PipeState& p = sh_->split->pipe;
    const int chain = pipe_chain_;
    const cudaStream_t st = v.stream;
    const auto key = pipe_graph_key(v);
    core::CapturedGraph* g =
        capture_pipe_graph(p.g0[chain], key, st, [&] { pipe_c0_body(v.w.rows, chain, st); }, err);
    if (!g) return false;
    if (!g->launch(st, err)) return false;
    if (const cudaError_t e = cudaEventRecord(p.c0_done[chain], st); e != cudaSuccess) {
        err = std::string("split pipeline c0 event: ") + cudaGetErrorString(e);
        return false;
    }
    ok_exit = true;
    return true;
}

bool Session::batch_forward_stage1(const model::BatchView& v, std::string& err) {
    SplitShared& sp = *sh_->split;
    SplitShared::PipeState& p = sp.pipe;
    const int chain = pipe_chain_;
    bool c1_submitted = false;
    bool c1_waited_c0 = false;
    bool head_submitted = false;
    bool ok_exit = false;
    struct Guard {
        Session& lead;
        SplitShared& sp;
        int dev0, dev1, chain;
        bool &c1_sub, &c1_waited, &head_sub, &ok;
        ~Guard() {
            lead.view_ = nullptr;
            if (ok) return;
            // On any early failure, retire outstanding Card 1 and Card 0 stage-1 work before releasing this chain.
            if (!c1_waited) {
                const core::OnDevice on0(dev0);
                cudaEventSynchronize(sp.pipe.c0_done[chain]);
            }
            if (c1_sub) {
                const core::OnDevice on1(dev1);
                cudaStreamSynchronize(sp.cards[1].stream);
            }
            if (head_sub) {
                const core::OnDevice on0(dev0);
                cudaStreamSynchronize(sp.pipe.head_stream);
            }
        }
    } guard{*this, sp, m_.device_of(0), m_.device_of(1), chain, c1_submitted, c1_waited_c0, head_submitted, ok_exit};
    batch_stream_ = v.stream;
    view_ = &v;
    const auto key = pipe_graph_key(v);
    {
        const core::OnDevice on(m_.device_of(1));
        SplitShared::Card& cd = sp.cards[1];
        const cudaStream_t st1 = cd.stream;
        if (const cudaError_t e = cudaMemcpyAsync(cd.sh->io, p.io_h[chain], (size_t) 2 * (size_t) x_->R * 4,
                                                  cudaMemcpyHostToDevice, st1);
            e != cudaSuccess) {
            err = std::string("split pipeline input copy: ") + cudaGetErrorString(e);
            return false;
        }
        c1_submitted = true;
        if (const cudaError_t e = cudaStreamWaitEvent(st1, p.c0_done[chain], 0); e != cudaSuccess) {
            err = std::string("split pipeline c1 wait: ") + cudaGetErrorString(e);
            return false;
        }
        c1_waited_c0 = true;
        core::CapturedGraph* g =
            capture_pipe_graph(p.g1_c1[chain], key, st1, [&] { pipe_c1_body(v.w.rows, chain, st1); }, err);
        if (!g) return false;
        if (!g->launch(st1, err)) return false;
        if (const cudaError_t e = cudaEventRecord(p.c1_done[chain], st1); e != cudaSuccess) {
            err = std::string("split pipeline c1 event: ") + cudaGetErrorString(e);
            return false;
        }
    }
    {
        const core::OnDevice on(m_.device_of(0));
        const cudaStream_t st0 = v.stream;
        if (const cudaError_t e = cudaStreamWaitEvent(st0, p.c1_done[chain], 0); e != cudaSuccess) {
            err = std::string("split pipeline head wait: ") + cudaGetErrorString(e);
            return false;
        }
        head_submitted = true;
        if (sh_->draft_done)
            if (const cudaError_t e = cudaStreamWaitEvent(st0, sh_->draft_done, 0); e != cudaSuccess) {
                err = std::string("split pipeline draft wait: ") + cudaGetErrorString(e);
                return false;
            }
        core::CapturedGraph* g =
            capture_pipe_graph(p.g1_head[chain], key, st0, [&] { pipe_head_body(v, chain, st0); }, err);
        if (!g) return false;
        if (!g->launch(st0, err)) return false;
    }
    ok_exit = true;
    return true;
}

// ---- a prompt chunk or a picture's rows: each card's prompt path in turn, the residual and the next layer's input
// copied to the next card (no rounding at the cut); the main card's stream waits for the last card.
void Session::split_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0, bool staged, int next) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    if (!staged) {
        if (tokens) sh_->prompt.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0));
        else sh_->prompt.picture(pic, n, pos0, caches_, stream_, m_.cut().end(0));
    }
    const PromptPath* prev = &sh_->prompt;
    cudaStream_t prev_st = stream_;
    for (int c = 1; c < m_.cut().cards(); ++c) {
        const SplitShared::Card& before = sp.cards[(size_t) c - 1];
        SplitShared::Card& cd = sp.cards[(size_t) c];
        {
            const core::OnDevice on(before.dev);
            split_check(cudaEventRecord(before.done, prev_st), "cudaEventRecord");
        }
        const core::OnDevice on(cd.dev);
        PromptPath& p = cd.sh->prompt;
        p.taps_to(&sh_->prompt, stream_, next > 0);
        split_check(cudaStreamWaitEvent(cd.stream, before.done, 0), "cudaStreamWaitEvent");
        const int32_t* pos = p.positions(n, pos0, cd.stream);
        split_check(cudaMemcpyPeerAsync(p.x_rows(), cd.dev, prev->x_rows(), before.dev, (size_t) n * E * 4, cd.stream), "cudaMemcpyPeerAsync");
        if (m_.pack().mx8 || m_.layer(m_.cut().begin(c)).stq_qgkv.blob) {   // the next layer's input as fp32 normed rows
            split_check(cudaMemcpyPeerAsync(p.xn_rows(), cd.dev, prev->xn_rows(), before.dev, (size_t) n * E * 4, cd.stream), "cudaMemcpyPeerAsync");
        } else {
            split_check(cudaMemcpyPeerAsync(p.a4_rows(), cd.dev, prev->a4_rows(), before.dev, basalt::prefill::fp4_dense::act_bytes(n, E), cd.stream), "cudaMemcpyPeerAsync");
            split_check(cudaMemcpyPeerAsync(p.gs_rows(), cd.dev, prev->gs_rows(), before.dev, (size_t) n * 4, cd.stream), "cudaMemcpyPeerAsync");
        }
        if (next) {
            // The main card can reuse its rows once the second has read them, before it runs its layers.
            split_check(cudaEventRecord(cd.done, cd.stream), "cudaEventRecord");
            const core::OnDevice primary(before.dev);
            split_check(cudaStreamWaitEvent(stream_, cd.done, 0), "cudaStreamWaitEvent");
        }
        p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false);
        prev = &p;
        prev_st = cd.stream;
    }
    const SplitShared::Card& last = sp.cards.back();
    {
        const core::OnDevice on(last.dev);
        split_check(cudaEventRecord(last.done, prev_st), "cudaEventRecord");
    }
    if (next) {
        if (m_.has_drafter()) sh_->prompt.rotate_taps();
        sh_->prompt.chunk(tokens + n, next, pos0 + n, caches_, stream_, false, m_.cut().end(0));
    }
    split_check(cudaStreamWaitEvent(stream_, last.done, 0), "cudaStreamWaitEvent");
    if (next && m_.has_drafter()) sh_->prompt.finish_taps(last.sh->prompt, last.dev, n, stream_);
}

}  // namespace basalt::models::museglimmer
