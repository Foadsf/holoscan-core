// Synthetic views for the dense tests: per-row poses, a textured slanted plane, a sphere.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "holoscan_core/dense.hpp"

namespace synth {

struct View {
    int w, h;
    double f, cx, cy;
    std::vector<double> R, C;  // per row
    std::vector<uint8_t> img;
    std::vector<float> depth;
    holoscan_core::RowPoseView rpv() const {
        holoscan_core::RowPoseView v;
        v.width = w;
        v.height = h;
        v.fx = v.fy = f;
        v.cx = cx;
        v.cy = cy;
        v.image = img.data();
        v.stride = w;
        v.R = R.data();
        v.C = C.data();
        return v;
    }
};

inline void rot_y(double a, double* R) {
    const double c = std::cos(a), s = std::sin(a);
    const double M[9] = {c, 0, s, 0, 1, 0, -s, 0, c};
    for (int i = 0; i < 9; ++i) R[i] = M[i];
}

// Camera-to-world rotation looking from p toward target (world up +y, camera y down).
inline void look_at(const double p[3], const double t[3], double* R) {
    double z[3] = {t[0] - p[0], t[1] - p[1], t[2] - p[2]};
    const double nz = std::sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
    for (double& v : z) v /= nz;
    const double up[3] = {0, -1, 0};
    double x[3] = {up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]};
    const double nx = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    for (double& v : x) v /= nx;
    const double y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
    for (int i = 0; i < 3; ++i) {
        R[3 * i] = x[i];
        R[3 * i + 1] = y[i];
        R[3 * i + 2] = z[i];
    }
}

inline double hash01(int64_t x, int64_t y) {
    uint64_t h = static_cast<uint64_t>(x) * 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(y) * 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 29;
    return static_cast<double>(h & 0xFFFFFF) / 16777215.0;
}

// Bilinear value noise on a 2 mm grid plus a smooth component.
inline double texture(double X, double Y) {
    const double g = 0.002;
    const double gx = X / g, gy = Y / g;
    const auto ix = static_cast<int64_t>(std::floor(gx)), iy = static_cast<int64_t>(std::floor(gy));
    const double fx = gx - ix, fy = gy - iy;
    const double v = hash01(ix, iy) * (1 - fx) * (1 - fy) + hash01(ix + 1, iy) * fx * (1 - fy) +
                     hash01(ix, iy + 1) * (1 - fx) * fy + hash01(ix + 1, iy + 1) * fx * fy;
    return 40 + 160 * v + 30 * std::sin(40 * X) * std::cos(37 * Y);
}

}  // namespace synth
