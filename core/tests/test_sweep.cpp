// Plane sweep + SGM on a textured slanted plane seen by three rolling-shutter views (moving and rotating
// during readout). Oracle: median relative depth error < 1 % on >= 50 % of the inner pixels.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <vector>

#include "check.hpp"
#include "synth.hpp"

using namespace holoscan_core;

namespace {

// Plane z - 0.1 x = 0.5. Camera i sits at x = base_x and moves along +x at 0.2 m/s while yawing at
// 0.3 rad/s during a 30 ms readout.
synth::View make_view(double base_x, double t0, double baseline_scale) {
    synth::View v{160, 120, 150.0, 79.5, 59.5, {}, {}, {}, {}};
    v.R.resize(9 * v.h);
    v.C.resize(3 * v.h);
    v.img.resize(static_cast<size_t>(v.w) * v.h);
    v.depth.resize(static_cast<size_t>(v.w) * v.h);
    for (int r = 0; r < v.h; ++r) {
        const double t = t0 + 0.030 * r / (v.h - 1);
        synth::rot_y(0.3 * t, &v.R[9 * r]);
        v.C[3 * r] = (base_x + 0.2 * t) * baseline_scale;
        v.C[3 * r + 1] = 0;
        v.C[3 * r + 2] = 0;
    }
    for (int y = 0; y < v.h; ++y) {
        const double* R = &v.R[9 * y];
        const double* C = &v.C[3 * y];
        for (int x = 0; x < v.w; ++x) {
            const double xc = (x - v.cx) / v.f, yc = (y - v.cy) / v.f;
            double d[3];
            for (int i = 0; i < 3; ++i) d[i] = R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2];
            const double t = (0.5 - C[2] + 0.1 * C[0]) / (d[2] - 0.1 * d[0]);
            const double X = C[0] + t * d[0], Y = C[1] + t * d[1];
            v.img[static_cast<size_t>(y) * v.w + x] =
                static_cast<uint8_t>(std::min(255.0, std::max(0.0, synth::texture(X, Y))));
            v.depth[static_cast<size_t>(y) * v.w + x] = static_cast<float>(t);  // z-depth: ray has unit z in camera
        }
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    const double scale = check::has_flag(argc, argv, "--wrong-baseline") ? 1.25 : 1.0;
    const synth::View ref = make_view(0.0, 0.0, 1.0);
    const synth::View a = make_view(-0.03, -0.1, 1.0), b = make_view(0.03, 0.1, 1.0);
    synth::View a_used = a, b_used = b;  // poses handed to the sweep (scaled in the negative control)
    for (int r = 0; r < a.h; ++r) {
        a_used.C[3 * r] = a.C[3 * r] * scale;
        b_used.C[3 * r] = b.C[3 * r] * scale;
    }
    const RowPoseView srcs[2] = {a_used.rpv(), b_used.rpv()};
    SweepParams p;
    p.num_depths = 64;
    p.depth_min = 0.3;
    p.depth_max = 1.0;
    std::vector<float> depth(static_cast<size_t>(ref.w) * ref.h);
    const int n = plane_sweep_sgm(ref.rpv(), srcs, 2, p, depth.data());
    std::vector<double> rel;
    int inner = 0;
    for (int y = 10; y < ref.h - 10; ++y)
        for (int x = 25; x < ref.w - 25; ++x) {
            ++inner;
            const float z = depth[static_cast<size_t>(y) * ref.w + x];
            if (z > 0) rel.push_back(std::fabs(z - ref.depth[static_cast<size_t>(y) * ref.w + x]) / ref.depth[static_cast<size_t>(y) * ref.w + x]);
        }
    std::sort(rel.begin(), rel.end());
    const double median = rel.empty() ? 1.0 : rel[rel.size() / 2];
    std::printf("  valid %d, inner coverage %.2f, median rel err %.4f\n", n, rel.size() / double(inner), median);
    CHECK(rel.size() >= 0.5 * inner);
    CHECK(median < 0.01);
    return check::finish("test_sweep");
}
