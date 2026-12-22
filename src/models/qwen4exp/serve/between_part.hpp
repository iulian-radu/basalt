// src/models/qwen4exp/serve/between_part.hpp - the part size of a read whose parts alternate with other slots' windows, with a
// peer card: the estimated pause of a large part against the longest pause the slots should see.
//
// From the large part on, every expert that is not on the main card streams over the link once a part, whatever the part's
// size, so few large parts read a prompt faster than many small ones. The slots wait for the whole part. Nothing here reads
// engine state.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

inline constexpr int kBetweenRowsPeer = 4096;         ///< the part when the large one pauses too long, or no estimate exists
inline constexpr int kBetweenRowsPeerLarge = 12288;   ///< the large part
inline constexpr double kBetweenPauseMax = 0.75;      ///< the longest estimated pause of a large part, in seconds

/// What a part costs. A zero link or SM rate is unknown.
struct BetweenPart {
    int64_t rows = 0;
    uint64_t missing_bytes = 0;   ///< experts that are not on the main card
    uint64_t lent_bytes = 0;      ///< cache slots the part borrows: their experts stream too, and are copied back after it
    double macs_per_row = 0.0;    ///< multiply-adds of a row's routed experts over all layers
    double link_bytes = 0.0;      ///< host-to-device bytes per second
    double sm_hz = 0.0;           ///< the main card's SMs x clock
};

/// The seconds the running slots wait for the part; negative when a rate is unknown. The experts stream while the layers
/// compute, so the longer of the two counts. The expert products stand for all of a row's compute: `kMacsPerSmCycle` is
/// the whole read's rate, attention included, fitted to the slowest expert format, so a faster format is estimated high.
inline double between_part_pause(const BetweenPart& p) {
    constexpr double kMacsPerSmCycle = 57.0;
    constexpr double kFixed = 0.14;   // the windows' restart and the part's set-up
    if (p.link_bytes <= 0.0 || p.sm_hz <= 0.0) return -1.0;
    const double stream = (double) (p.missing_bytes + p.lent_bytes) / p.link_bytes;
    const double compute = (double) p.rows * p.macs_per_row / kMacsPerSmCycle / p.sm_hz;
    return std::max(stream, compute) + (double) p.lent_bytes / p.link_bytes + kFixed;
}

/// The part size for an estimated pause (negative: unknown).
inline int between_rows_for_pause(double pause) {
    return pause >= 0.0 && pause <= kBetweenPauseMax ? kBetweenRowsPeerLarge : kBetweenRowsPeer;
}

/// The shortest read that is split into parts of `rows`: two parts, but at most 16384 rows, so that a read kept whole does
/// not pause the slots much longer than a large part.
inline int64_t between_min_rows(int rows) { return std::min<int64_t>(2 * (int64_t) rows, 16384); }

}  // namespace basalt::models::qwen4exp::serve
