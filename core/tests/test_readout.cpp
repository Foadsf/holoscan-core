// Tests for the rolling-shutter readout as a VI-BA unknown (ViBaOptions::readout), on a synthetic visual-inertial
// scene with an 11 mm tele whose rows are read in 15 ms while the BA is told 18 ms (+20 %):
//   (1) the readout column of the wide and tele rows matches central differences (at rho_ref != 1, rho != rho_ref);
//   (2) turning at about 0.4 rad/s, "auto" frees the readout and recovers 15 ms within 2 %;
//   (3) turning at 0.004 rad/s the data do not pin it, and "auto" keeps the prior (the gate holds it);
//   (4) with a 4 % prior the data disagree with it by more than 3 sigma, and "auto" keeps the prior.
// Negative control --off: (2) with the readout left out ("off") must fail.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/rs_problem.hpp"
#include "check.hpp"
#include "holoscan_core/pose.hpp"

using namespace holoscan_core;

namespace {

constexpr double kS = 0.5;  // metric = kS * visual
constexpr double kSkewTrue = 0.015, kSkewPrior = 0.018;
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
    FrameTiming tm;  // as the BA is told: the prior readout
    std::vector<int64_t> t_acc;
    std::vector<V3> acc;
    SfmResult sfm;
    ScaleResult sc;
    StereoView sv;
};

// rate: gyro amplitude (rad/s). Observations are made with the true readout; tm carries the prior one.
Scene make_scene(double rate) {
    Scene S;
    S.K.fx = S.K.fy = 500;
    S.K.cx = 320;
    S.K.cy = 240;
    const int n = 50, W = 640, H = 480;
    const int64_t T0 = 2000000000;
    const int64_t g0 = T0 - 200000000, g1 = T0 + static_cast<int64_t>(n * 33333333LL) + 200000000;
    std::vector<int64_t> tg;
    std::vector<V3> wg;
    for (int64_t t = g0; t <= g1; t += 2500000) {  // 400 Hz
        const double tau = (t - g0) * 1e-9;
        tg.push_back(t);
        wg.push_back(rate * v3(std::sin(2.1 * tau), 0.9 * std::cos(1.7 * tau), 0.3 * std::sin(1.1 * tau + 0.5)));
    }
    S.g = GyroIntegrator(tg, wg);
    for (size_t k = 0; k < tg.size(); ++k) {
        const double ts = (tg[k] - S.g.t0_ns) * 1e-9;
        const M3 R = S.g.rotation_s(ts);
        S.t_acc.push_back(tg[k]);
        S.acc.push_back(mtv(R, accl(ts) - kG) + v3(0.05 * noise(3 * k), 0.05 * noise(3 * k + 1), 0.05 * noise(3 * k + 2)));
    }
    FrameTiming truth;
    for (int i = 0; i < n; ++i) {
        truth.t_sensor_ns.push_back(T0 + i * 33333333LL);
        truth.exposure_s.push_back(0.004);
        truth.skew_s.push_back(kSkewTrue);
    }
    truth.height = H;
    // the BA's frames: the same centre rows (anchors), a readout 20 % long
    S.tm = truth.with_readout(kSkewPrior / kSkewTrue);
    const std::vector<double> an = truth.anchors(S.g, 0.0);
    const V3 p0 = pos(an[0]);
    std::vector<V3> Xw;
    for (int k = 0; k < 300; ++k)
        Xw.push_back(v3(0.7 * noise(1000 + k), 0.55 * noise(2000 + k), 0.9 + 0.2 * noise(3000 + k)));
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
            for (int it = 0; it < 5; ++it) {
                const double t = truth.row_time(S.g, f, v, 0.0);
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
            tr.depth.push_back(f % 2 == 0 ? z * (1 + 0.002 * noise(30000 + q)) : NAN);
            ++q;
        }
    // drop tracks seen fewer than 3 times (as the tracker does)
    const std::vector<int> len = tr.lengths();
    std::vector<char> keep(tr.n_tracks);
    std::vector<V3> Xk;
    for (int t = 0; t < tr.n_tracks; ++t)
        if ((keep[t] = len[t] >= 3)) Xk.push_back(Xw[t]);
    tr = tr.keep(keep);
    for (int f = 0; f < n; ++f) S.sfm.positions.push_back((1.0 / kS) * (pos(an[f]) - p0));
    for (const V3& X : Xk) S.sfm.points.push_back((1.0 / kS) * (X - p0));
    S.sfm.rms_px = 0.3;
    S.sc.s = kS;
    for (int f = 0; f < n; ++f) S.sc.v.push_back(vel(an[f]));
    S.sc.g_w = kG;
    return S;
}

// analytic vs central-difference readout column of the wide and tele rows
void jacobian_check(const Scene& S) {
    const int n = S.tm.n();
    const double rho_ref = 0.9, rho = 0.95;
    const FrameTiming tmr = S.tm.with_readout(rho_ref);
    IntraFrameMotion intra(S.sc.s, S.sc.v, S.sc.g_w, S.sc.b_a, tmr, S.g, S.t_acc, S.acc, S.sfm.b_g, 0.0);
    ViSetup vs;
    vs.intra = &intra;
    const std::vector<double> an = tmr.anchors(S.g, 0.0);
    for (int i = 0; i + 1 < n; ++i) {
        vs.pre.push_back(preintegrate(S.g, S.t_acc, S.acc, S.g.t0_ns + std::llround(an[i] * 1e9),
                                      S.g.t0_ns + std::llround(an[i + 1] * 1e9), S.sfm.b_g));
        vs.dalpha.push_back(V3{});
        vs.dbeta.push_back(V3{});
    }
    vs.stereo = S.sv;
    vs.kin_jerk = 100.0;
    vs.readout = 2;
    vs.rho_ref = rho_ref;
    RsProblem prob(S.K, S.g, tmr, S.sfm.tracks, norm(S.sfm.positions[n - 1]), &vs);
    std::vector<double> x;
    for (int f = 1; f < n; ++f)
        for (int c = 0; c < 3; ++c) x.push_back(S.sfm.positions[f][c] * (1 + 0.01 * noise(40000 + 3 * f + c)));
    for (size_t t = 0; t < S.sfm.points.size(); ++t)
        for (int c = 0; c < 3; ++c) x.push_back(S.sfm.points[t][c] * (1 + 0.01 * noise(50000 + 3 * t + c)));
    x.insert(x.end(), {0.001, -0.002, 0.0015, 0.0005, S.sc.s * 1.1});
    for (int f = 0; f < n; ++f)
        for (int c = 0; c < 3; ++c) x.push_back(S.sc.v[f][c] + 0.05 * noise(60000 + 3 * f + c));
    x.insert(x.end(), {kG[0], kG[1], kG[2], 0.01, -0.02, 0.03});
    x.push_back(rho);
    CHECK(static_cast<int>(x.size()) == prob.lR() + 1);
    std::vector<double> r0, r1;
    prob.residuals(x, &r0);
    lm::Jacobian J;
    prob.jacobian(x, r0, &J);
    const lm::Structure& st = prob.structure();
    const size_t li = prob.lR();
    const double h = 1e-5;
    std::vector<double> xp = x, xm = x;
    xp[li] += h;
    xm[li] -= h;
    std::vector<double> rp, rm;
    prob.residuals(xp, &rp);
    prob.residuals(xm, &rm);
    double worst_w = 0, worst_s = 0, scale_w = 0;
    int nw = 0, ns = 0;
    for (int ob = 0; ob < st.nobs(); ob += 13) {
        const int nc = st.ncols(ob);
        CHECK(st.obs_cols[st.obs_off[ob] + nc - 1] == prob.cR());
        const bool stereo = ob >= prob.nwide();
        for (int a = 0; a < (stereo ? 1 : 2); ++a) {
            const size_t row = 2 * static_cast<size_t>(ob) + a;
            const double nu = (rp[row] - rm[row]) / (2 * h);
            const double an_ = J.Jc[2 * static_cast<size_t>(st.obs_off[ob]) + a * nc + nc - 1];
            // the analytic column is built on the forward-difference t_d column: allow its truncation error
            const double e = std::fabs(an_ - nu) / std::max(1.0, std::fabs(nu));
            if (stereo) {
                worst_s = std::max(worst_s, e);
                ++ns;
            } else {
                worst_w = std::max(worst_w, e);
                scale_w = std::max(scale_w, std::fabs(nu));
                ++nw;
            }
        }
    }
    // the prior row
    const size_t prow = r0.size() - 1;
    const double pnu = (rp[prow] - rm[prow]) / (2 * h);
    std::printf("readout column: wide %d entries (|d| up to %.1f px), worst rel. error %.2e; tele %d, worst %.2e; "
                "prior row %.4f vs %.4f\n",
                nw, scale_w, worst_w, ns, worst_s, J.Je.back(), pnu);
    CHECK(nw > 100 && ns > 10);
    CHECK(scale_w > 1.0);  // the column is not trivially zero
    CHECK(worst_w < 2e-3);
    CHECK(worst_s < 2e-3);
    CHECK(std::fabs(J.Je.back() - pnu) < 1e-6 * std::fabs(pnu));
    // held: the data rows do not see it
    prob.set_readout_mode(1);
    prob.jacobian(x, r0, &J);
    double held = 0;
    for (int ob = 0; ob < st.nobs(); ++ob) {
        const int nc = st.ncols(ob);
        held = std::max(held, std::fabs(J.Jc[2 * static_cast<size_t>(st.obs_off[ob]) + nc - 1]));
        held = std::max(held, std::fabs(J.Jc[2 * static_cast<size_t>(st.obs_off[ob]) + 2 * nc - 1]));
    }
    CHECK(held == 0.0);
}

ReadoutFit solve(double rate, const std::string& mode, double* s_ratio, double prior_sigma = 0.1) {
    Scene S = make_scene(rate);
    ViBaOptions vo;
    vo.stereo = S.sv;
    vo.readout = mode;
    vo.readout_prior_sigma = prior_sigma;
    IntraFrameMotion intra;
    const bool ok = vi_bundle_adjust(S.K, S.g, S.tm, S.t_acc, S.acc, &S.sfm, &S.sc, &intra, vo, nullptr);
    CHECK(ok);
    const ReadoutFit& r = S.sfm.readout;
    *s_ratio = S.sc.s / kS;
    std::printf("rate %.3f rad/s, readout %s: %.3f ms (true %.1f, prior %.1f) +- %.3f, %s; data sigma %.4f, "
                "corr(t_d) %.3f; s / s_true %.4f, rms %.3f px [%s]\n",
                rate, mode.c_str(), 1e3 * kSkewPrior * r.scale, 1e3 * kSkewTrue, 1e3 * kSkewPrior,
                1e3 * kSkewPrior * r.sigma, r.freed ? "freed" : "held", r.sigma_data, r.corr_td, *s_ratio,
                S.sfm.rms_px, r.gate.c_str());
    CHECK(intra.valid() == (r.scale == 1.0));
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    const bool off = check::has_flag(argc, argv, "--off");
    jacobian_check(make_scene(0.4));
    double s = 0;
    const ReadoutFit turn = solve(0.4, off ? "off" : "auto", &s);
    const double est = kSkewPrior * turn.scale;
    CHECK(std::fabs(est / kSkewTrue - 1.0) < 0.02);
    CHECK(turn.freed);
    CHECK(std::fabs(s - 1.0) < 0.01);
    const ReadoutFit still = solve(0.004, "auto", &s);
    CHECK(!still.freed);
    CHECK(still.scale == 1.0);
    // (4) the same turning scene with a 4 % prior: the data (-17 %) disagree with it by 4 sigma, so it is held.
    const ReadoutFit clash = solve(0.4, "auto", &s, 0.04);
    CHECK(!clash.freed);
    CHECK(clash.scale == 1.0);
    CHECK(clash.consistency > 3.0);
    return check::finish("test_readout");
}
