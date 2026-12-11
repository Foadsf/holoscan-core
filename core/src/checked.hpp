// Small checked-conversion helpers shared by the core sources (CO-12).
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <cstdint>
namespace holoscan_core {
// llround() of an out-of-range double is UB: clamp first.
inline int64_t llround_clamped(double v) {
    if (!std::isfinite(v)) return 0;
    if (v > 9.0e18) return 9000000000000000000LL;
    if (v < -9.0e18) return -9000000000000000000LL;
    return static_cast<int64_t>(std::llround(v));
}
// Finite double -> int, clamped to [lo, hi]; non-finite -> fallback.
inline int finite_clamped_int(double v, int lo, int hi, int fallback) {
    if (!std::isfinite(v)) return fallback;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(std::lround(v));
}
}  // namespace holoscan_core
