// holoscan-core: capture-time sensing helpers — rolling-shutter row time, OIS-shifted projection,
// gyro blur gate, keyframe selection, co-located flash photometric stereo, stereo disparity bounds.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace holoscan_core {

// Time at which image row `row` (0..height-1) started exposing, given the first-row timestamp and the
// first-to-last-row readout skew. Monotone in row; equals t0 at row 0 and t0 + skew at the last row.
inline int64_t scanline_time_ns(int64_t t0_ns, int row, int height, int64_t skew_ns) {
    if (height <= 1) return t0_ns;
    return t0_ns + (skew_ns * row) / (height - 1);
}

struct Intrinsics {
    double fx = 0, fy = 0, cx = 0, cy = 0;
};

// Pinhole projection with an OIS lens shift (pixels) moving the principal point.
inline bool project_with_ois(const Intrinsics& k, double ois_dx, double ois_dy, const double Xc[3], double* u,
                             double* v) {
    if (Xc[2] <= 0) return false;
    *u = k.fx * Xc[0] / Xc[2] + k.cx + ois_dx;
    *v = k.fy * Xc[1] / Xc[2] + k.cy + ois_dy;
    return true;
}

// Bounded stereo disparity for a rig of baseline B (m) and focal f (px) over [z_min, z_max] (m).
struct DisparityRange {
    double d_min = 0, d_max = 0;
};
DisparityRange stereo_disparity_range(double f_px, double baseline_m, double z_min_m, double z_max_m);

// Motion blur predicted from the gyro: |omega| (rad/s) * focal (px) * exposure (s).
inline double gyro_blur_px(double omega_rad_s, double focal_px, double exposure_s) {
    return omega_rad_s * focal_px * exposure_s;
}

class GyroBlurGate {
public:
    explicit GyroBlurGate(double max_blur_px = 1.0) : max_blur_px_(max_blur_px) {}
    bool accept(double omega_rad_s, double focal_px, double exposure_s) const {
        return gyro_blur_px(omega_rad_s, focal_px, exposure_s) <= max_blur_px_;
    }

private:
    double max_blur_px_;
};

// Picks keyframes: accepts a frame when it passes the blur gate and at least `min_interval_ns` passed
// since the last keyframe, or the integrated rotation since then exceeds `min_rotation_rad`.
class KeyframeSelector {
public:
    KeyframeSelector(int64_t min_interval_ns, double min_rotation_rad)
        : min_interval_ns_(min_interval_ns), min_rotation_rad_(min_rotation_rad) {}
    void add_rotation(double angle_rad) { rotation_since_ += angle_rad; }
    bool offer(int64_t t_ns, bool sharp);

private:
    int64_t min_interval_ns_;
    double min_rotation_rad_;
    int64_t last_ns_ = INT64_MIN;
    double rotation_since_ = 0;
};

// Co-located flash photometric stereo for one pixel: given K >= 3 flash-on intensities s[k], the matching
// ambient intensity a (flash off), and K light vectors l[k] (direction to the light divided by squared
// distance, times source intensity), solves s[k] - a = rho * (l[k] . n) in least squares.
// Returns false when the light vectors are degenerate. n is unit length, rho >= 0.
bool photometric_normal(const double* s, double a, const double (*l)[3], int K, double n[3], double* rho);

}  // namespace holoscan_core
