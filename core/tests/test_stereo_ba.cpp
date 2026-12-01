// Tests for stereo in the VI-BA (a second, rigidly mounted camera seeing the tracked points): on a synthetic
// visual-inertial scene with a weak accelerometer, (1) the analytic Jacobian of the stereo rows matches finite
// differences, (2) with exact tele depths the VI-BA recovers the true scale from a 25 % wrong start, and (3) with tele
// depths 3 % long the scale follows them (so the rows, not the accelerometer, fix it).
// Negative control --bias: the depths of (2) are made 3 % long, so (2) must fail.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../src/rs_problem.hpp"
#include "check.hpp"
#include "holoscan_core/pose.hpp"

using namespace holoscan_core;

namespace {

constexpr double kS = 0.5;  // metric = kS * visual
const V3 kG = v3(0.0, 9.80665, 0.0);

double noise(uint64_t i) {  // deterministic ~N(0, 1) (sum of 4 uniforms, scaled)
    double s = 0;
    for (int k = 0; k < 4; ++k) {
        uint64_t h = (i * 4 + k + 1) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 31;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
        s += static_cast<double>(h & 0xFFFFFF) / 16777215.0 - 0.5;
    }
    return s * std::sqrt(3.0);
}

// metric trajectory and its derivatives (tau in seconds)
V3 pos(double t) { return v3(0.02 * std::sin(2.6 * t), 0.012 * std::sin(3.1 * t + 0.4), 0.015 * (1 - std::cos(2.2 * t))); }
V3 vel(double t) {
    return v3(0.052 * std::cos(2.6 * t), 0.0372 * std::cos(3.1 * t + 0.4), 0.033 * std::sin(2.2 * t));
}
V3 accl(double t) {
    return v3(-0.1352 * std::sin(2.6 * t), -0.11532 * std::sin(3.1 * t + 0.4), 0.0726 * std::cos(2.2 * t));
}

struct Scene {
    Intrinsics K;
    GyroIntegrator g;
    FrameTiming tm;
    std::vector<int64_t> t_acc;
    std::vector<V3> acc;
    SfmResult sfm;
    ScaleResult sc;
    StereoView sv;
};

Scene make_scene(double depth_bias, double s_start) {
    Scene S;
    S.K.fx = S.K.fy = 500;
    S.K.cx = 320;
    S.K.cy = 240;
    const int n = 40, W = 640, H = 480;
    const int64_t T0 = 2000000000;
    const int64_t g0 = T0 - 200000000, g1 = T0 + static_cast<int64_t>(n * 33333333LL) + 200000000;
    std::vector<int64_t> tg;
    std::vector<V3> wg;
    for (int64_t t = g0; t <= g1; t += 2500000) {  // 400 Hz
        const double tau = (t - g0) * 1e-9;
        tg.push_back(t);
        wg.push_back(v3(0.05 * std::sin(1.3 * tau), 0.04 * std::cos(0.9 * tau), 0.02));
    }
    S.g = GyroIntegrator(tg, wg);
    auto tau_of = [&](double t_s) { return t_s; };  // seconds since the gyro's t0
    for (size_t k = 0; k < tg.size(); ++k) {
        const double ts = (tg[k] - S.g.t0_ns) * 1e-9;
        const M3 R = S.g.rotation_s(ts);
        S.t_acc.push_back(tg[k]);
        S.acc.push_back(mtv(R, accl(tau_of(ts)) - kG) + v3(0.05 * noise(3 * k), 0.05 * noise(3 * k + 1), 0.05 * noise(3 * k + 2)));
    }
    for (int i = 0; i < n; ++i) {
        S.tm.t_sensor_ns.push_back(T0 + i * 33333333LL);
        S.tm.exposure_s.push_back(0.004);
        S.tm.skew_s.push_back(0.015);
    }
    S.tm.height = H;
    const std::vector<double> an = S.tm.anchors(S.g, 0.0);
    const V3 p0 = pos(an[0]);
    // points (metric, world)
    std::vector<V3> Xw;
    for (int k = 0; k < 120; ++k)
        Xw.push_back(v3(0.35 * noise(1000 + k), 0.25 * noise(2000 + k), 0.9 + 0.15 * noise(3000 + k)));
    // the tele: 2x the focal length, 11 mm mostly vertical baseline, a small rotation
    S.sv.fx = S.sv.fy = 950;
    S.sv.cx = 320;
    S.sv.cy = 240;
    const double a = 0.003;
    S.sv.R = M3{{std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a), 0, 0, 0, 1}};
    S.sv.t = v3(0.0005, 0.011, 0.0014);
    Tracks& tr = S.sfm.tracks;
    tr.n_tracks = static_cast<int>(Xw.size());
    uint64_t q = 0;
    for (int f = 0; f < n; ++f)
        for (int k = 0; k < tr.n_tracks; ++k) {
            double v = S.K.cy, u = S.K.cx, z = 0;
            for (int it = 0; it < 4; ++it) {
                const double t = S.tm.row_time(S.g, f, v, 0.0);
                const V3 pc = mtv(S.g.rotation_s(t), Xw[k] - pos(t));
                z = pc[2];
                u = S.K.fx * pc[0] / pc[2] + S.K.cx;
                v = S.K.fy * pc[1] / pc[2] + S.K.cy;
            }
            if (u < 0 || v < 0 || u > W - 1 || v > H - 1 || z <= 0) continue;
            tr.frame.push_back(f);
            tr.track.push_back(k);
            tr.u.push_back(u + 0.2 * noise(10000 + q));
            tr.v.push_back(v + 0.2 * noise(20000 + q));
            tr.depth.push_back(f % 2 == 0 ? z * depth_bias * (1 + 0.002 * noise(30000 + q)) : NAN);
            ++q;
        }
    for (int f = 0; f < n; ++f) S.sfm.positions.push_back((1.0 / kS) * (pos(an[f]) - p0));
    for (const V3& X : Xw) S.sfm.points.push_back((1.0 / kS) * (X - p0));
    S.sfm.rms_px = 0.3;
    S.sc.s = s_start;
    for (int f = 0; f < n; ++f) S.sc.v.push_back(vel(an[f]));
    S.sc.g_w = kG;
    return S;
}

// analytic vs finite-difference Jacobian of the stereo rows at a perturbed state
int jacobian_check(Scene& S) {
    const int n = S.tm.n();
    IntraFrameMotion intra(S.sc.s, S.sc.v, S.sc.g_w, S.sc.b_a, S.tm, S.g, S.t_acc, S.acc, S.sfm.b_g, 0.0);
    ViSetup vs;
    vs.intra = &intra;
    const std::vector<double> an = S.tm.anchors(S.g, 0.0);
    for (int i = 0; i + 1 < n; ++i) {
        vs.pre.push_back(preintegrate(S.g, S.t_acc, S.acc, S.g.t0_ns + std::llround(an[i] * 1e9),
                                      S.g.t0_ns + std::llround(an[i + 1] * 1e9), S.sfm.b_g));
        vs.dalpha.push_back(V3{});
        vs.dbeta.push_back(V3{});
    }
    vs.stereo = S.sv;
    vs.kin_jerk = 100.0;
    RsProblem prob(S.K, S.g, S.tm, S.sfm.tracks, norm(S.sfm.positions[n - 1]), &vs);
    std::vector<double> x;
    for (int f = 1; f < n; ++f)
        for (int c = 0; c < 3; ++c) x.push_back(S.sfm.positions[f][c] * (1 + 0.01 * noise(40000 + 3 * f + c)));
    for (size_t t = 0; t < S.sfm.points.size(); ++t)
        for (int c = 0; c < 3; ++c) x.push_back(S.sfm.points[t][c] * (1 + 0.01 * noise(50000 + 3 * t + c)));
    x.insert(x.end(), {0.001, -0.002, 0.0015, 0.0005, S.sc.s * 1.1});
    for (int f = 0; f < n; ++f)
        for (int c = 0; c < 3; ++c) x.push_back(S.sc.v[f][c] + 0.01 * noise(60000 + 3 * f + c));
    x.insert(x.end(), {kG[0], kG[1], kG[2], 0.01, -0.02, 0.03});
    std::vector<double> r0, r1;
    prob.residuals(x, &r0);
    lm::Jacobian J;
    prob.jacobian(x, r0, &J);
    const lm::Structure& st = prob.structure();
    const int nw = prob.nwide(), ns = prob.nstereo();
    std::printf("stereo rows: %d (of %d observations)\n", ns, nw);
    double worst = 0;
    int checked = 0;
    for (int j = 0; j < ns; j += 37) {
        const int ob = nw + j, tk = st.obs_track[ob];
        const size_t row = 2 * static_cast<size_t>(ob);
        auto num = [&](size_t li, double h) {
            std::vector<double> xp = x, xm = x;
            xp[li] += h;
            xm[li] -= h;
            prob.residuals(xp, &r1);
            const double a = r1[row];
            prob.residuals(xm, &r1);
            return (a - r1[row]) / (2 * h);
        };
        auto cmp = [&](double an_, double nu) {
            const double e = std::fabs(an_ - nu) / std::max(1.0, std::fabs(nu));
            worst = std::max(worst, e);
            ++checked;
        };
        for (int c = 0; c < 3; ++c) cmp(J.JX[6 * static_cast<size_t>(ob) + c], num(st.pt0 + 3 * tk + c, 1e-6));
        const int nc = st.ncols(ob);
        for (int k = 0; k < nc; ++k) {
            const int col = st.obs_cols[st.obs_off[ob] + k];
            const bool fd = col >= prob.cBG() && col <= prob.cTD();  // finite differences in the problem too
            const double nu = num(st.logical(col), fd ? 1e-5 : 1e-6);
            const double an_ = J.Jc[2 * static_cast<size_t>(st.obs_off[ob]) + k];
            if (fd) {
                if (std::fabs(an_ - nu) / std::max(1.0, std::fabs(nu)) > 0.05) worst = std::max(worst, 1.0);
            } else {
                cmp(an_, nu);
            }
        }
    }
    std::printf("stereo Jacobian: %d entries, worst relative error %.2e\n", checked, worst);
    CHECK(ns > 0);
    CHECK(worst < 1e-4);
    // kinematic rows (after the gauge, b_g, t_d and inertial rows)
    double worst_k = 0;
    int nk = 0;
    for (int e = 5 + prob.n_inertial(); e < 5 + prob.n_inertial() + prob.n_kin(); e += 7) {
        const size_t row = 2 * static_cast<size_t>(st.nobs()) + e;
        for (int k = st.ext_off[e]; k < st.ext_off[e + 1]; ++k) {
            const size_t li = st.logical(st.ext_cols[k]);
            std::vector<double> xp = x, xm = x;
            const double h = 1e-6;
            xp[li] += h;
            xm[li] -= h;
            prob.residuals(xp, &r1);
            const double a = r1[row];
            prob.residuals(xm, &r1);
            const double nu = (a - r1[row]) / (2 * h);
            worst_k = std::max(worst_k, std::fabs(J.Je[k] - nu) / std::max(1.0, std::fabs(nu)));
            ++nk;
        }
    }
    std::printf("kinematic Jacobian: %d entries, worst relative error %.2e\n", nk, worst_k);
    CHECK(prob.n_kin() == 3 * (n - 1));
    CHECK(worst_k < 1e-4);
    return ns;
}

double solve(double depth_bias, bool stereo) {
    Scene S = make_scene(depth_bias, 1.25 * kS);
    ViBaOptions vo;
    if (stereo) vo.stereo = S.sv;
    IntraFrameMotion intra;
    const bool ok = vi_bundle_adjust(S.K, S.g, S.tm, S.t_acc, S.acc, &S.sfm, &S.sc, &intra, vo, nullptr);
    CHECK(ok);
    std::printf("VI-BA %s, tele depths x%.2f: s / s_true = %.5f (+- %.5f), rms %.3f px\n",
                stereo ? "with stereo" : "IMU only", depth_bias, S.sc.s / kS, S.sc.sigma_s / kS, S.sfm.rms_px);
    return S.sc.s / kS;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bias = check::has_flag(argc, argv, "--bias");
    Scene S = make_scene(1.0, kS);
    jacobian_check(S);
    const double r_exact = solve(bias ? 1.03 : 1.0, true);
    CHECK(std::fabs(r_exact - 1.0) < 0.005);
    const double r_long = solve(1.03, true);
    CHECK(std::fabs(r_long / 1.03 - 1.0) < 0.01);
    solve(1.0, false);  // for the record: what the weak accelerometer alone gives
    return check::finish("test_stereo_ba");
}
