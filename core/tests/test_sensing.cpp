// Sensing helpers: scanline time, OIS projection, disparity bounds, blur gate, keyframes, photometric stereo.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>

#include "check.hpp"
#include "holoscan_core/sensing.hpp"

using namespace holoscan_core;

int main(int argc, char** argv) {
    // Scanline time: endpoints and monotonicity.
    CHECK(scanline_time_ns(1000, 0, 480, 32000000) == 1000);
    CHECK(scanline_time_ns(1000, 479, 480, 32000000) == 1000 + 32000000);
    bool mono = true;
    for (int r = 1; r < 480; ++r) mono &= scanline_time_ns(0, r, 480, 32000000) >= scanline_time_ns(0, r - 1, 480, 32000000);
    CHECK(mono);

    // OIS shift moves the projection by exactly the shift, at any depth.
    Intrinsics k{500, 500, 320, 240};
    double u0, v0, u1, v1;
    const double X1[3] = {0.1, -0.05, 0.4}, X2[3] = {0.2, -0.1, 0.8};
    CHECK(project_with_ois(k, 0, 0, X1, &u0, &v0) && project_with_ois(k, 1.5, -2.0, X1, &u1, &v1));
    CHECK(std::fabs(u1 - u0 - 1.5) < 1e-12 && std::fabs(v1 - v0 + 2.0) < 1e-12);
    CHECK(project_with_ois(k, 0, 0, X2, &u1, &v1) && std::fabs(u1 - u0) < 1e-9);  // same ray, other depth

    // Disparity range for the MVP rig (f 1120 px, B 14.5 mm, 0.3-1.0 m).
    const DisparityRange d = stereo_disparity_range(1120, 0.0145, 0.30, 1.0);
    CHECK(std::fabs(d.d_max - 1120 * 0.0145 / 0.30) < 1e-9 && std::fabs(d.d_min - 16.24) < 1e-9);

    GyroBlurGate gate(1.0);
    CHECK(gate.accept(0.066, 252, 0.008) && !gate.accept(1.0, 252, 0.008));

    KeyframeSelector ks(100000000, 0.05);
    CHECK(ks.offer(0, true) && !ks.offer(50000000, true) && !ks.offer(150000000, false) && ks.offer(150000000, true));
    ks.add_rotation(0.06);
    CHECK(ks.offer(160000000, true));

    // Photometric stereo: exact recovery with an ambient offset.
    const double n_true[3] = {0.3, -0.2, 0.932737905};
    const double rho_true = 0.7, ambient = 0.21;
    const double l[4][3] = {{0.5, 0.1, 1.0}, {-0.4, 0.3, 1.0}, {0.1, -0.6, 1.0}, {0.2, 0.2, 0.8}};
    double s[4];
    for (int i = 0; i < 4; ++i)
        s[i] = ambient + rho_true * (l[i][0] * n_true[0] + l[i][1] * n_true[1] + l[i][2] * n_true[2]);
    const double a_used = check::has_flag(argc, argv, "--no-ambient-subtraction") ? 0.0 : ambient;
    double n[3], rho;
    CHECK(photometric_normal(s, a_used, l, 4, n, &rho));
    CHECK(std::fabs(rho - rho_true) < 1e-9);
    CHECK(std::fabs(n[0] - n_true[0]) < 1e-6 && std::fabs(n[1] - n_true[1]) < 1e-6);
    const double degenerate[3][3] = {{0, 0, 1}, {0, 0, 2}, {0, 0, 3}};
    CHECK(!photometric_normal(s, ambient, degenerate, 3, n, &rho));
    return check::finish("test_sensing");
}
