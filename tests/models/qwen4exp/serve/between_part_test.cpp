// tests/models/qwen4exp/serve/between_part_test.cpp - the part size of a read between the slots' windows, with a peer card
#include "models/qwen4exp/serve/between_part.hpp"

#include <cmath>
#include <cstdio>

using namespace basalt::models::qwen4exp::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {
constexpr double kMacs = 1.0e9;   // a row's expert multiply-adds
}

int main() {
    constexpr uint64_t GiB = 1ull << 30;
    const auto pause = [](uint64_t missing, uint64_t lent, double link, double sm_hz, double macs = kMacs) {
        return between_part_pause({kBetweenRowsPeerLarge, missing, lent, macs, link, sm_hz});
    };
    const auto near = [](double a, double b) { return std::fabs(a - b) < 0.01; };
    constexpr double kLink = 28e9, kFast = 5.4e11, kSlow = 1.1e11;

    // every expert on the card and buffers of its own: the compute alone
    CHECK(near(pause(0, 0, kLink, kFast), 0.539));
    CHECK(between_rows_for_pause(pause(0, 0, kLink, kFast)) == kBetweenRowsPeerLarge);
    // a few experts off the card: streaming is the longer side, and the lent slots count twice
    CHECK(near(pause(7 * GiB, 4 * GiB, kLink, kFast), 0.715));
    CHECK(between_rows_for_pause(pause(7 * GiB, 4 * GiB, kLink, kFast)) == kBetweenRowsPeerLarge);
    // most experts off the card, a slow link, a slow card: each alone keeps the small part
    CHECK(between_rows_for_pause(pause(39 * GiB, 4 * GiB, kLink, kFast)) == kBetweenRowsPeer);
    CHECK(between_rows_for_pause(pause(7 * GiB, 4 * GiB, kLink / 4, kFast)) == kBetweenRowsPeer);
    CHECK(between_rows_for_pause(pause(0, 0, kLink, kSlow)) == kBetweenRowsPeer);
    // a row that costs more compute pauses longer: a larger model keeps the small part on the same card
    CHECK(near(pause(0, 0, kLink, kFast, 2 * kMacs), 0.938));
    CHECK(between_rows_for_pause(pause(0, 0, kLink, kFast, 2 * kMacs)) == kBetweenRowsPeer);
    // an unknown rate gives no estimate
    CHECK(pause(0, 0, 0.0, kFast) < 0.0 && pause(0, 0, kLink, 0.0) < 0.0);
    CHECK(between_rows_for_pause(-1.0) == kBetweenRowsPeer);
    CHECK(between_rows_for_pause(kBetweenPauseMax) == kBetweenRowsPeerLarge);
    // the shortest split read: two parts, at most 16384 rows
    CHECK(between_min_rows(4096) == 8192 && between_min_rows(8192) == 16384 && between_min_rows(12288) == 16384);

    if (g_fail == 0) std::printf("between_part_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
