// Tests for the keyframe (two-level) solver of the bundle adjustments and for the pose check.
// On a synthetic visual-inertial scene (rolling shutter, 60 frames, 140 points):
//  (1) Skyline::mul equals the dense symmetric product;
//  (2) pose_keyframes keeps the first and the last frame and respects the maximum gap;
//  (3) one damped step of the VI problem solved by keyframe-preconditioned conjugate gradients equals the direct
//      (Cholesky) step, and so do the diagonal entries of the inverse used for the scale's sigma;
//  (4) the vision-only BA and the VI-BA give the same positions and scale with and without keyframes, also with the
//      rolling-shutter readout as a free unknown;
//  (5) with the iteration capped so that no solve converges, every step falls back to factorisation and the results
//      equal the direct ones;
//  (6) check_pose passes the figures of a converged phone scan and fails those of a diverged one.
// --digest NAME writes the keyframe results to <dir>/two_level_NAME.bin; --compare A B requires two such files to be
// identical byte for byte (ctest runs them under different HOLOSCAN_CORE_THREADS).
// Negative control --perturb: the keyframe runs of (4) get one frame's observations shifted by 0.5 px, so (4) must
// fail. --diverged: (6) is fed the diverged scan's figures as the converged ones, so (6) must fail.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/rs_problem.hpp"
#include "check.hpp"
#include "holoscan_core/linalg.hpp"
#include "holoscan_core/pose.hpp"
#include "holoscan_core/recon.hpp"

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

// metric trajectory and its derivatives (seconds since the gyro's first sample)
V3 pos(double t) { return v3(0.06 * std::sin(2.6 * t), 0.04 * std::sin(3.1 * t + 0.4), 0.05 * (1 - std::cos(2.2 * t))); }
V3 vel(double t) { return v3(0.156 * std::cos(2.6 * t), 0.124 * std::cos(3.1 * t + 0.4), 0.11 * std::sin(2.2 * t)); }
V3 accl(double t) {
    return v3(-0.4056 * std::sin(2.6 * t), -0.3844 * std::sin(3.1 * t + 0.4), 0.242 * std::cos(2.2 * t));
}

struct Scene {
    Intrinsics K;
    GyroIntegrator g;
    FrameTiming tm;
    std::vector<int64_t> t_acc;
    std::vector<V3> acc;
    SfmResult sfm;  // tracks, and the true positions / points in visual units
    ScaleResult sc;
};

Scene make_scene() {
    Scene S;
    S.K.fx = S.K.fy = 500;
    S.K.cx = 320;
    S.K.cy = 240;
    const int n = 60, W = 640, H = 480;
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
    for (size_t k = 0; k < tg.size(); ++k) {
        const double ts = (tg[k] - S.g.t0_ns) * 1e-9;
        S.t_acc.push_back(tg[k]);
        S.acc.push_back(mtv(S.g.rotation_s(ts), accl(ts) - kG) +
                        v3(0.02 * noise(3 * k), 0.02 * noise(3 * k + 1), 0.02 * noise(3 * k + 2)));
    }
    for (int i = 0; i < n; ++i) {
        S.tm.t_sensor_ns.push_back(T0 + i * 33333333LL);
        S.tm.exposure_s.push_back(0.004);
        S.tm.skew_s.push_back(0.015);
    }
    S.tm.height = H;
    const std::vector<double> an = S.tm.anchors(S.g, 0.0);
    const V3 p0 = pos(an[0]);
    std::vector<V3> Xw;
    for (int k = 0; k < 140; ++k)
        Xw.push_back(v3(0.35 * noise(1000 + k), 0.25 * noise(2000 + k), 0.9 + 0.15 * noise(3000 + k)));
    Tracks& tr = S.sfm.tracks;
    tr.n_tracks = static_cast<int>(Xw.size());
    uint64_t q = 0;
    for (int f = 0; f < n; ++f)
        for (int k = 0; k < tr.n_tracks; ++k) {
            // a third of the tracks live for a part of the scan only, as tracks do
            if (k % 3 == 1 && (f < (k % 20) || f > (k % 20) + 25)) continue;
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
            ++q;
        }
    for (int f = 0; f < n; ++f) S.sfm.positions.push_back((1.0 / kS) * (pos(an[f]) - p0));
    for (const V3& X : Xw) S.sfm.points.push_back((1.0 / kS) * (X - p0));
    S.sfm.rms_px = 0.3;
    S.sc.s = kS;
    for (int f = 0; f < n; ++f) S.sc.v.push_back(vel(an[f]));
    S.sc.g_w = kG;
    return S;
}

std::vector<char> mask_of(const std::vector<int>& kf, int n) {
    std::vector<char> m(n, 0);
    for (int f : kf) m[f] = 1;
    return m;
}

void skyline_mul() {
    const int n = 40;
    std::vector<int> first(n);
    for (int i = 0; i < n; ++i) first[i] = i < 30 ? std::max(0, i - 1 - i % 5) : (i % 2 ? 0 : 7);
    Skyline A;
    A.init(first);
    A.zero();
    std::vector<double> D(n * n, 0.0), v(n), y(n), yd(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = first[i]; j <= i; ++j) {
            const double a = i == j ? 5.0 + noise(7 * i) : 0.3 * noise(100 * i + j);
            A.add(i, j, a);
            D[i * n + j] = D[j * n + i] = a;
        }
    for (int i = 0; i < n; ++i) v[i] = noise(900 + i);
    A.mul(v.data(), y.data());
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) yd[i] += D[i * n + j] * v[j];
        worst = std::max(worst, std::fabs(y[i] - yd[i]));
    }
    std::printf("Skyline::mul: worst difference from the dense product %.2e\n", worst);
    CHECK(worst < 1e-12);
}

// One damped step and the inverse diagonal of the VI problem at a perturbed state: direct vs keyframes.
void step_check(Scene& S, const std::vector<char>& mask) {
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
    vs.kin_jerk = 100.0;
    const double ref = norm(S.sfm.positions[n - 1]);
    RsProblem direct(S.K, S.g, S.tm, S.sfm.tracks, ref, &vs);
    RsProblem keyed(S.K, S.g, S.tm, S.sfm.tracks, ref, &vs, &mask);
    CHECK(!direct.structure().two_level());
    CHECK(keyed.structure().two_level());
    std::vector<double> x;
    for (int f = 1; f < n; ++f)
        for (int c = 0; c < 3; ++c) x.push_back(S.sfm.positions[f][c] + 0.002 * noise(40000 + 3 * f + c));
    for (size_t t = 0; t < S.sfm.points.size(); ++t)
        for (int c = 0; c < 3; ++c) x.push_back(S.sfm.points[t][c] * (1 + 0.01 * noise(50000 + 3 * t + c)));
    x.insert(x.end(), {0.001, -0.002, 0.0015, 0.0005, S.sc.s * 1.1});
    for (int f = 0; f < n; ++f)
        for (int c = 0; c < 3; ++c) x.push_back(S.sc.v[f][c] + 0.01 * noise(60000 + 3 * f + c));
    x.insert(x.end(), {kG[0], kG[1], kG[2], 0.01, -0.02, 0.03});
    std::vector<double> dx[2], q[2];
    const std::vector<int> cols = {direct.cS(), 0, 1, 2, 3 * (n / 2), 3 * (n / 2) + 1};
    for (int k = 0; k < 2; ++k) {
        RsProblem& p = k ? keyed : direct;
        const lm::Structure& st = p.structure();
        std::vector<double> r, sw;
        p.residuals(x, &r);
        lm::robust(r, 1.5, st.nobs(), &sw);
        lm::Jacobian J;
        p.jacobian(x, r, &J);
        lm::Normal N;
        lm::build_normal(st, J, r, sw, &N);
        CHECK(lm::step(st, N, 1e-4, &dx[k]));
        CHECK(lm::inverse_diagonal(st, N, cols, &q[k]));
    }
    double num = 0, den = 0, worst_q = 0;
    CHECK(dx[0].size() == dx[1].size());
    for (size_t i = 0; i < dx[0].size() && i < dx[1].size(); ++i) {
        num = std::max(num, std::fabs(dx[0][i] - dx[1][i]));
        den = std::max(den, std::fabs(dx[0][i]));
    }
    for (size_t i = 0; i < cols.size(); ++i) worst_q = std::max(worst_q, std::fabs(q[1][i] / q[0][i] - 1.0));
    std::printf("step: %d unknowns, coarse %d; keyframes vs direct: step %.2e of its size, inverse diagonal %.2e\n",
                keyed.structure().na, keyed.structure().nco, num / den, worst_q);
    // conjugate gradients stop at 1e-6 of the preconditioned residual: an inexact step, the same minimum (4)
    CHECK(den > 0 && num / den < 1e-3);
    CHECK(worst_q < 1e-4);
}

struct Solved {
    std::vector<V3> P_ba, P_vi;
    double s = 0, sigma_s = 0, rms = 0;
    ReadoutFit ro;
};

Solved solve(const Scene& S0, const std::vector<char>& mask, bool perturb, const char* readout = "off") {
    Scene S = S0;
    const int n = S.tm.n();
    if (perturb)
        for (size_t o = 0; o < S.sfm.tracks.size(); ++o)
            if (S.sfm.tracks.frame[o] == n / 2) S.sfm.tracks.u[o] += 0.5;
    std::vector<V3> P0 = S.sfm.positions, X0 = S.sfm.points;
    for (int f = 1; f < n; ++f)
        for (int c = 0; c < 3; ++c) P0[f][c] += 0.002 * noise(70000 + 3 * f + c);
    for (size_t t = 0; t < X0.size(); ++t)
        for (int c = 0; c < 3; ++c) X0[t][c] *= 1 + 0.01 * noise(80000 + 3 * t + c);
    BaOptions bo;
    bo.keyframe = mask;
    Solved out;
    SfmResult ba = bundle_adjust(S.K, S.g, S.tm, S.sfm.tracks, P0, X0, 0.0, bo);
    out.P_ba = ba.positions;
    ScaleResult sc = S.sc;
    sc.s = 1.1 * kS * norm(S.sfm.positions[n - 1]) / std::max(norm(ba.positions[n - 1]), 1e-12);
    ViBaOptions vo;
    vo.keyframe = mask;
    vo.readout = readout;
    IntraFrameMotion intra;
    CHECK(vi_bundle_adjust(S.K, S.g, S.tm, S.t_acc, S.acc, &ba, &sc, &intra, vo, nullptr));
    out.P_vi = ba.positions;
    out.ro = ba.readout;
    for (V3& p : out.P_vi) p = sc.s * p;
    out.s = sc.s;
    out.sigma_s = sc.sigma_s;
    out.rms = ba.rms_px;
    return out;
}

double worst(const std::vector<V3>& a, const std::vector<V3>& b) {
    double w = 0, ext = 0;
    if (a.size() != b.size()) return 1.0;
    for (size_t i = 0; i < a.size(); ++i) {
        w = std::max(w, norm(a[i] - b[i]));
        ext = std::max(ext, norm(a[i] - a[0]));
    }
    return w / std::max(ext, 1e-12);
}

bool same_file(const std::string& a, const std::string& b) {
    std::vector<char> d[2];
    const std::string* p[2] = {&a, &b};
    for (int k = 0; k < 2; ++k) {
        FILE* f = std::fopen(p[k]->c_str(), "rb");
        if (!f) return false;
        char buf[4096];
        size_t got;
        while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) d[k].insert(d[k].end(), buf, buf + got);
        std::fclose(f);
    }
    return !d[0].empty() && d[0] == d[1];
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string digest;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--compare" && i + 2 < argc) {
            const std::string a = dir + "/two_level_" + argv[i + 1] + ".bin", b = dir + "/two_level_" + argv[i + 2] + ".bin";
            const bool same = same_file(a, b);
            std::printf("%s vs %s: %s\n", a.c_str(), b.c_str(), same ? "identical" : "DIFFERENT (or missing)");
            CHECK(same);
            return check::finish("test_two_level --compare");
        }
        if (std::string(argv[i]) == "--digest" && i + 1 < argc) digest = argv[i + 1];
    }
    const bool perturb = check::has_flag(argc, argv, "--perturb"), diverged = check::has_flag(argc, argv, "--diverged");

    skyline_mul();

    Scene S = make_scene();
    const int n = S.tm.n();
    KeyframeOptions ko;
    const std::vector<int> kf = pose_keyframes(S.sfm.tracks, S.K, S.g, S.tm, 0.0, ko);
    std::printf("keyframes: %zu of %d frames\n", kf.size(), n);
    CHECK(kf.size() >= 3 && kf.size() < static_cast<size_t>(n));
    CHECK(!kf.empty() && kf.front() == 0 && kf.back() == n - 1);
    for (size_t i = 1; i < kf.size(); ++i) {
        CHECK(kf[i] > kf[i - 1]);
        CHECK((S.tm.t_sensor_ns[kf[i]] - S.tm.t_sensor_ns[kf[i - 1]]) * 1e-9 <= ko.max_gap_s + 1e-9);
    }
    const std::vector<char> mask = mask_of(kf, n);

    step_check(S, mask);

    const Solved direct = solve(S, {}, false), keyed = solve(S, mask, perturb);
    const double d_ba = worst(direct.P_ba, keyed.P_ba), d_vi = worst(direct.P_vi, keyed.P_vi);
    std::printf("BA positions: keyframes vs direct %.2e of the path's extent; VI-BA %.2e, s / s_true %.6f vs %.6f, "
                "sigma_s %.3e vs %.3e, rms %.3f px\n",
                d_ba, d_vi, keyed.s / kS, direct.s / kS, keyed.sigma_s, direct.sigma_s, keyed.rms);
    CHECK(std::fabs(direct.s / kS - 1.0) < 0.02);  // the scene is solvable at all
    CHECK(d_ba < 1e-5);
    CHECK(d_vi < 1e-5);
    CHECK(std::fabs(keyed.s / direct.s - 1.0) < 1e-5);
    CHECK(std::fabs(keyed.sigma_s / direct.sigma_s - 1.0) < 1e-3);

    // With the rolling-shutter readout as a free unknown (online readout): one more global column in the coarse
    // level, same answer.
    // "auto": the gate's data-only covariance and the posterior sigma must be the direct ones too.
    for (const char* mode : {"free", "auto"}) {
        const Solved direct_ro = solve(S, {}, false, mode), keyed_ro = solve(S, mask, false, mode);
        const double r_vi = worst(direct_ro.P_vi, keyed_ro.P_vi);
        std::printf("readout %s: VI-BA keyframes vs direct %.2e of the path's extent, s %.6f vs %.6f, readout x%.6f "
                    "+- %.3e vs x%.6f +- %.3e, data sigma %.3e vs %.3e, freed %d vs %d\n",
                    mode, r_vi, keyed_ro.s / kS, direct_ro.s / kS, keyed_ro.ro.scale, keyed_ro.ro.sigma,
                    direct_ro.ro.scale, direct_ro.ro.sigma, keyed_ro.ro.sigma_data, direct_ro.ro.sigma_data,
                    keyed_ro.ro.freed, direct_ro.ro.freed);
        CHECK(r_vi < 1e-5);
        CHECK(std::fabs(keyed_ro.s / direct_ro.s - 1.0) < 1e-5);
        CHECK(keyed_ro.ro.freed == direct_ro.ro.freed);
        CHECK(std::isfinite(keyed_ro.ro.sigma) && std::fabs(keyed_ro.ro.sigma / direct_ro.ro.sigma - 1.0) < 1e-3);
        if (std::string(mode) == "auto")
            CHECK(std::fabs(keyed_ro.ro.sigma_data / direct_ro.ro.sigma_data - 1.0) < 1e-6);
    }

    // The fallback: with the iteration capped at 3 no solve converges, so every step (and the inverse diagonal) is
    // solved by factorisation of the same reduced system.
    lm::cg_iteration_cap() = 3;
    const Solved forced = solve(S, mask, false);
    lm::cg_iteration_cap() = 500;
    const double f_ba = worst(direct.P_ba, forced.P_ba), f_vi = worst(direct.P_vi, forced.P_vi);
    std::printf("fallback (cap 3): BA %.2e, VI-BA %.2e of the path's extent, sigma_s %.3e\n", f_ba, f_vi, forced.sigma_s);
    CHECK(f_ba < 1e-8);
    CHECK(f_vi < 1e-8);
    CHECK(std::fabs(forced.s / direct.s - 1.0) < 1e-8);
    CHECK(std::fabs(forced.sigma_s / direct.sigma_s - 1.0) < 1e-6);

    // The pose check on the figures the phone reported (SM-N950F, 2026-12-01): a converged 10 s scan and the 30 s scan
    // whose pose stage diverged (and was meshed into a 7 m wide box).
    const PoseCheck good = diverged ? check_pose(1.908, 0.459, 3.247, 0.0124, NAN, 22.57, 30.2)
                                    : check_pose(0.591, 1.0, 0.3828, 0.00055, 2.0, 0.501, 10.0);
    const PoseCheck bad = check_pose(1.908, 0.459, 3.247, 0.0124, NAN, 22.57, 30.2);
    CHECK(good.ok() && good.warnings.empty());
    CHECK(!bad.ok() && bad.failures.size() == 2);
    CHECK(!check_pose(0.5, 1.0, NAN, 0.0, NAN, 1.0, 10.0).ok());
    CHECK(!check_pose(0.5, 1.0, -0.3, 0.0, NAN, 1.0, 10.0).ok());
    CHECK(!check_pose(1.6, 0.9, 0.4, 0.001, NAN, 1.0, 10.0).ok());   // RMS alone
    CHECK(!check_pose(0.6, 0.45, 0.4, 0.001, NAN, 1.0, 10.0).ok());  // inliers alone
    const PoseCheck vague = check_pose(0.6, 0.95, 0.4, 0.03, NAN, 1.0, 10.0);  // 7.5 % scale sigma: a warning
    CHECK(vague.ok() && vague.warnings.size() == 1);

    if (!digest.empty()) {
        const std::string path = dir + "/two_level_" + digest + ".bin";
        FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr);
        if (f) {
            for (const std::vector<V3>* P : {&keyed.P_ba, &keyed.P_vi})
                for (const V3& p : *P) std::fwrite(&p[0], sizeof(double), 3, f);
            std::fwrite(&keyed.s, sizeof(double), 1, f);
            std::fwrite(&keyed.sigma_s, sizeof(double), 1, f);
            std::fclose(f);
        }
    }
    return check::finish("test_two_level");
}
