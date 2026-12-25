// src/models/museglimmer/split_run.hpp - what a split's sessions share on the cards (split.hpp): each later card's forward
// scratch, prompt path and stream, and the hand-off between the cards. Each graph runs after the
// preceding card's event. The main card runs the head after the last card returns its rows.
// A prompt chunk or picture crosses the split by a peer copy (staged by the driver without peer access).
#pragma once

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_window.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

inline void split_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + core::cuda_error_text(status));
}

// A failed body may have left a capture open on either card.
inline void abandon_capture(cudaStream_t stream) {
    cudaStreamCaptureStatus state;
    if (cudaStreamIsCapturing(stream, &state) != cudaSuccess || state == cudaStreamCaptureStatusNone) return;
    cudaGraph_t graph = nullptr;
    cudaStreamEndCapture(stream, &graph);
    if (graph) cudaGraphDestroy(graph);
}

// Only enqueue a wait after the corresponding graph and its completion event were submitted.
template<class Launch, class Wait>
bool launch_split(int cards, Launch launch, Wait wait) {
    for (int c = 0; c < cards; ++c)
        if (!launch(c) || !wait(c, (c + 1) % cards)) return false;
    return launch(cards);   // optional head and drafter taps back on the main card
}

class MuseGlimmerModel;
struct Shared;

// A regular card has one graph. For shared attention, each global layer ends the preceding
// graph at the exchange, runs the two groups side by side, then rejoins the card's stream.
struct SplitGraph {
    struct Group {
        core::CapturedGraph send, local, remote;
    };
    std::vector<Group> groups;
    core::CapturedGraph tail;
};

struct SplitShared {
    struct Card {
        int dev = 0;
        cudaStream_t stream = nullptr;     ///< the card's windows and prompt chunks
        std::unique_ptr<Shared> sh;        ///< its forward scratch (no head) and its prompt path
        cudaEvent_t done = nullptr;        ///< the next card can read this card's rows
    };
    std::vector<Card> cards;               ///< [card]; [0] the main card's: its event only (the sessions' scratch is Shared)
    /// Mapped residual [rows][n_embd] fp32 and attention input [rows][n_embd] bf16.
    struct Hand {
        float* x = nullptr;
        float* act = nullptr;
    };
    std::vector<Hand> into;
    float* ret = nullptr;                  ///< the last card's final-normed rows [rows][n_embd] fp32, back to the main card
    /// With a drafter: tap j's rows [rows][n_embd] fp32 when its layer is on a later card (the main card runs its block after
    /// the rows come back, in j order); else null.
    std::vector<float*> tap;
    std::vector<void*> host;               ///< the page-locked allocations
    /// One graph per card plus the main card's optional final graph.
    model::GraphLru<std::vector<SplitGraph>> batch{128};

    /// Card-0 head/commit scratch exclusive to the 2-card split-pipeline stage-1 stream so stage-1 head + drafter
    /// commit never collide with concurrent stage-0 layers on Card 0.
    struct PipeHead {
        float* xn = nullptr;                       ///< [R][E] fp32 (sp.tap[j], then sp.ret)
        void* act = nullptr;                       ///< bf16 [R][E]
        float* mx_in = nullptr;                    ///< [R][E] fp32 (MXFP8 packs)
        void* mx_q = nullptr;                      ///< Q8_1 [R][E] (MXFP8 packs)
        kernels::wgemm::Workspace ws;              ///< split-K workspace for head & drafter taps/commit
        float* dtmp = nullptr;                     ///< [R][E] fp32 (drafter tap_into temp)
        float *dk = nullptr, *dv = nullptr;        ///< [R][draft n_kv * hd] fp32 (batch_commit)
        std::vector<void*> bufs;
    };

    /// Double-buffered state for 2-card overlapped microbatch decode (SplitPipe).
    struct PipeState {
        bool ready = false;
        int next_chain = 0;                        ///< alternating pipeline slot 0/1 (main thread only)
        cudaStream_t c0_stream = nullptr;          ///< Card 0 stage-0 stream
        cudaStream_t head_stream = nullptr;        ///< Card 0 stage-1 head/commit/take/draw stream
        cudaEvent_t c0_done[2] = {};               ///< Card 0 event recorded at end of stage0(chain)
        cudaEvent_t c1_done[2] = {};               ///< Card 1 event recorded at end of stage1 Card 1(chain)
        Hand into[2] = {};                         ///< mapped host x + act (Card 0 -> Card 1) per chain
        int32_t* io_h[2] = {};                     ///< pinned host [2 * R] tokens + positions per chain
        int32_t* cpos_h[2] = {};                   ///< pinned host [R * 3] drafter context positions per chain
        float* dacc[2] = {};                       ///< Card 0 [R][E] drafter tap accumulator per chain
        int32_t* cpos_d[2] = {};                   ///< Card 0 [R][3] drafter context positions per chain
        PipeHead head;
        std::vector<void*> c0_bufs;
        std::vector<void*> host_bufs;
        /// Separate graph caches per chain & stage: g0 touched only on main thread, g1_* only on stage-1 worker thread.
        model::GraphLru<core::CapturedGraph> g0[2] = {model::GraphLru<core::CapturedGraph>{32},
                                                      model::GraphLru<core::CapturedGraph>{32}};
        model::GraphLru<core::CapturedGraph> g1_c1[2] = {model::GraphLru<core::CapturedGraph>{32},
                                                         model::GraphLru<core::CapturedGraph>{32}};
        model::GraphLru<core::CapturedGraph> g1_head[2] = {model::GraphLru<core::CapturedGraph>{32},
                                                           model::GraphLru<core::CapturedGraph>{32}};
    } pipe;

    ~SplitShared();
    bool init(const MuseGlimmerModel& m, int rows, std::string& err);
    bool init_pipe(const MuseGlimmerModel& m, int rows);
    void reset_pipe();
    /// Every card's work done.
    bool sync() const;
};

/// Main-card device bytes allocated by SplitShared::init_pipe (for placement, split_fit, and dry-run planning).
uint64_t pipe_card0_bytes(const struct Geometry& g, int rows, bool drafter, bool mx8);

}  // namespace basalt::models::museglimmer
