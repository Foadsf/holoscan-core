// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>

#include "holoscan_core/dense.hpp"

namespace holoscan_core {

void backproject_rs(const RowPoseView& v, double u, double row, double depth, double X[3]) {
    if (!X) return;
    // CO-19: height == 0 made the clamp yield -1 and index row -1; CO-12: a
    // non-finite row or zero fx/fy makes the lround/division UB.
    if (v.height <= 0 || v.width <= 0 || !v.R || !v.C || !std::isfinite(row) || !std::isfinite(u) ||
        !std::isfinite(depth)) {
        X[0] = X[1] = X[2] = 0;
        return;
    }
    if (v.fx == 0 || v.fy == 0) {
        const double* C = v.C;
        X[0] = C[0]; X[1] = C[1]; X[2] = C[2];
        return;
    }
    const double rc = std::min(std::max(row, 0.0), static_cast<double>(v.height - 1));
    const int r = std::min(std::max(static_cast<int>(std::lround(rc)), 0), v.height - 1);
    const double* R = v.R + 9 * r;
    const double* C = v.C + 3 * r;
    const double xc = (u - v.cx) / v.fx * depth, yc = (row - v.cy) / v.fy * depth, zc = depth;
    for (int i = 0; i < 3; ++i) X[i] = C[i] + R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2] * zc;
}

bool project_rs(const RowPoseView& v, const double X[3], double row_guess, double* u, double* vrow) {
    if (v.height <= 0 || v.width <= 0 || !v.R || !v.C || !X || !u || !vrow) return false;  // CO-19
    double row = std::isfinite(row_guess) ? row_guess : 0.0;  // CO-12: lround(NaN/inf) is UB
    double uu = 0, vv = 0;
    for (int it = 0; it < 3; ++it) {
        const double rc = std::min(std::max(row, 0.0), static_cast<double>(v.height - 1));
        const int r = std::min(std::max(static_cast<int>(std::lround(rc)), 0), v.height - 1);
        const double* R = v.R + 9 * r;
        const double* C = v.C + 3 * r;
        const double d0 = X[0] - C[0], d1 = X[1] - C[1], d2 = X[2] - C[2];
        // camera coordinates: R^T (X - C)
        const double xc = R[0] * d0 + R[3] * d1 + R[6] * d2;
        const double yc = R[1] * d0 + R[4] * d1 + R[7] * d2;
        const double zc = R[2] * d0 + R[5] * d1 + R[8] * d2;
        if (zc <= 1e-6) return false;
        uu = v.fx * xc / zc + v.cx;
        vv = v.fy * yc / zc + v.cy;
        if (!std::isfinite(vv) || !std::isfinite(uu)) return false;  // CO-12: inf row -> lround UB next round
        if (std::fabs(vv - row) < 0.25) break;
        row = vv;
    }
    if (uu < 0 || vv < 0 || uu > v.width - 1 || vv > v.height - 1) return false;
    *u = uu;
    *vrow = vv;
    return true;
}

}  // namespace holoscan_core
