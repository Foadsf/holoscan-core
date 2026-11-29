// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>

#include "holoscan_core/sensing.hpp"

namespace holoscan_core {

DisparityRange stereo_disparity_range(double f_px, double baseline_m, double z_min_m, double z_max_m) {
    DisparityRange r;
    if (z_min_m <= 0 || z_max_m < z_min_m) return r;
    r.d_min = f_px * baseline_m / z_max_m;
    r.d_max = f_px * baseline_m / z_min_m;
    return r;
}

bool KeyframeSelector::offer(int64_t t_ns, bool sharp) {
    if (!sharp) return false;
    const bool first = last_ns_ == INT64_MIN;
    if (first || t_ns - last_ns_ >= min_interval_ns_ || rotation_since_ >= min_rotation_rad_) {
        last_ns_ = t_ns;
        rotation_since_ = 0;
        return true;
    }
    return false;
}

bool photometric_normal(const double* s, double a, const double (*l)[3], int K, double n[3], double* rho) {
    if (K < 3) return false;
    double G[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, b[3] = {0, 0, 0};
    for (int k = 0; k < K; ++k) {
        const double r = s[k] - a;  // the ambient term cancels exactly
        for (int i = 0; i < 3; ++i) {
            b[i] += l[k][i] * r;
            for (int j = 0; j < 3; ++j) G[i][j] += l[k][i] * l[k][j];
        }
    }
    // Solve G g = b by Cramer's rule (G is symmetric positive semi-definite).
    const double det = G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1]) -
                       G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0]) +
                       G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0]);
    double scale = 0;
    for (int i = 0; i < 3; ++i) scale = std::max(scale, G[i][i]);
    if (!(std::fabs(det) > 1e-12 * scale * scale * scale)) return false;
    double g[3];
    for (int c = 0; c < 3; ++c) {
        double M[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) M[i][j] = (j == c) ? b[i] : G[i][j];
        g[c] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) /
               det;
    }
    const double norm = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    if (norm <= 0) return false;
    for (int i = 0; i < 3; ++i) n[i] = g[i] / norm;
    *rho = norm;
    return true;
}

}  // namespace holoscan_core
