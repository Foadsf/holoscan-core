// Tests for the heading prior on the gyro bias (pose.hpp "heading"), on a synthetic visual-inertial scene turning at
// about 0.4 rad/s for 3 s with a magnetometer (hard iron, 0.3 uT noise, 100 Hz):
//   (1) heading_prior alone at the true b_g: a still field asks for no heading change and gives the hard iron back;
//       a field turning about gravity at 2 deg/s asks for the opposite turn of the gyro world;
//   (2) a field step on 40 % of the samples is rejected by the magnitude / dip gates, and (1) still holds;
//   (3) VI-BA "auto" with that magnetometer: gated in, scale and b_g within 1e-3 / 1e-4 of "off" (never worse);
//       A prior dropped after fitting (HeadingGate::max_shift 0) leaves the result bit-identical to "off";
//   (4) VI-BA "auto" with a field turning about gravity at 5 deg/s (magnitude and dip unchanged, so only the
//       vision-vs-heading consistency gate can see it): rejected, and the result is bit-identical to "off".
// Negative control --no-gate: (4) with the consistency gate opened must fail.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "check.hpp"
#include "holoscan_core/pose.hpp"

using namespace holoscan_core;

namespace {

constexpr double kS = 0.5;  // metric = kS * visual
const V3 kG = v3(0.0, 9.80665, 0.0);
const V3 kUp = v3(0.0, -1.0, 0.0);
const V3 kField = v3(20.0, 35.0, 10.0);  // uT, world; dip about -57 deg
const V3 kHardIron = v3(30.0, -12.0, 45.0);
constexpr double kDeg = 57.29577951308232;

double noise(uint64_t i) {  // deterministic ~N(0, 1)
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
V3 vel(double t) { return v3(0.052 * std::cos(2.6 * t), 0.0372 * std::cos(3.1 * t + 0.4), 0.033 * std::sin(2.2 * t)); }
V3 accl(double t) { return v3(-0.1352 * std::sin(2.6 * t), -0.11532 * std::sin(3.1 * t + 0.4), 0.0726 * std::cos(2.2 * t)); }

struct Scene {
    Intrinsics K;
    GyroIntegrator g;
    FrameTiming tm;
    std::vector<int64_t> t_acc;
    std::vector<V3> acc;
    SfmResult sfm;
    ScaleResult sc;
};

Scene make_scene() {
    Scene S;
    S.K.fx = S.K.fy = 500;
    S.K.cx = 320;
    S.K.cy = 240;
    const int n = 90, W = 640, H = 480;
    const double rate = 0.4;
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
        S.t_acc.push_back(tg[k]);
        S.acc.push_back(mtv(S.g.rotation_s(ts), accl(ts) - kG) +
                        v3(0.05 * noise(3 * k), 0.05 * noise(3 * k + 1), 0.05 * noise(3 * k + 2)));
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
    for (int k = 0; k < 300; ++k) Xw.push_back(v3(0.7 * noise(1000 + k), 0.55 * noise(2000 + k), 0.9 + 0.2 * noise(3000 + k)));
    Tracks& tr = S.sfm.tracks;
    tr.n_tracks = static_cast<int>(Xw.size());
    uint64_t q = 0;
    for (int f = 0; f < n; ++f)
        for (int k = 0; k < tr.n_tracks; ++k) {
            double v = S.K.cy, u = S.K.cx, z = 0;
            for (int it = 0; it < 5; ++it) {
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

// Magnetometer in the camera frame: raw = R^T m_w(t) + b + noise. turn_deg_s turns the world field about gravity;
// step_uT is added to the samples in [t_a, t_b) s.
HeadingSamples magnetometer(const GyroIntegrator& g, double turn_deg_s, double step_uT, double t_a, double t_b) {
    HeadingSamples hs;
    hs.source = "mag";
    hs.bias_driver = kHardIron + v3(5, 5, 5);
    uint64_t q = 0;
    for (int64_t t = g.t0_ns; t <= g.t0_ns + static_cast<int64_t>(g.t.back() * 1e9); t += 10000000, ++q) {
        const double ts = (t - g.t0_ns) * 1e-9;
        const V3 mw = so3_exp((turn_deg_s / kDeg * ts) * kUp) * kField;
        V3 raw = mtv(g.rotation_s(ts), mw) + kHardIron + v3(0.3 * noise(70000 + 3 * q), 0.3 * noise(70001 + 3 * q),
                                                              0.3 * noise(70002 + 3 * q));
        if (ts >= t_a && ts < t_b) raw = raw + v3(step_uT, 0, 0);
        hs.t_ns.push_back(t);
        hs.v.push_back(raw);
    }
    return hs;
}

// Evaluated at the true b_g (0). A field turning about gravity by +a looks like the gyro world turning by -a: the
// prior must ask for that heading change (to within 3 of its sigmas plus 15 % for how well a constant bias can
// mimic a linear turn on this path); a still field must ask for none.
void heading_alone(const Scene& S, double turn_deg_s, double step_uT) {
    const HeadingSamples hs = magnetometer(S.g, turn_deg_s, step_uT, 1.2, 2.6);
    HeadingState st;
    HeadingPrior hp;
    HeadingFit fit;
    double drift = NAN;
    const bool ok = heading_prior(S.g, hs, V3{}, kG, HeadingGate(), true, &st, &hp, &fit, &drift);
    CHECK(ok);
    const double want = -turn_deg_s * fit.span_s;
    std::printf("heading alone (turn %.1f deg/s, step %.0f uT): %d/%d samples, %d/%d bins, rejected mag %.2f dip "
                "%.2f, sigma %.3f deg, rank %d; drift asked %.3f deg (want %.3f, yaw sigma %.3f), hard iron "
                "[%.2f %.2f %.2f]\n",
                turn_deg_s, step_uT, fit.samples_ok, fit.samples, fit.bins_ok, fit.bins, fit.rej_magnitude,
                fit.rej_dip, fit.sigma_deg, fit.rank, drift, want, fit.yaw_sigma_heading_deg, fit.hard_iron[0],
                fit.hard_iron[1], fit.hard_iron[2]);
    CHECK(std::fabs(drift - want) < 3 * fit.yaw_sigma_heading_deg + 0.15 * std::fabs(want));
    // even a clean magnetometer is weak over a 3 s path: the 0.5 deg bin floor and the hard iron trading with a drift
    CHECK(fit.yaw_sigma_heading_deg > 0 && fit.yaw_sigma_heading_deg < 3.0);
    if (turn_deg_s == 0) CHECK(norm(fit.hard_iron - kHardIron) < 0.5);
    if (step_uT > 0) {
        const double frac = 1.4 / 3.4;  // samples inside the step
        CHECK(1.0 - static_cast<double>(fit.samples_ok) / fit.samples > 0.8 * frac);
    } else {
        CHECK(fit.samples_ok > 0.95 * fit.samples);
    }
}

struct Solved {
    SfmResult sfm;
    ScaleResult sc;
};

Solved solve(const std::string& mode, const HeadingSamples* hs, double max_consistency = 3.0, double max_shift = 3.0) {
    Scene S = make_scene();
    ViBaOptions vo;
    vo.heading_mode = mode;
    vo.heading = hs;
    vo.heading_gate.max_consistency = max_consistency;
    vo.heading_gate.max_shift = max_shift;
    IntraFrameMotion intra;
    CHECK(vi_bundle_adjust(S.K, S.g, S.tm, S.t_acc, S.acc, &S.sfm, &S.sc, &intra, vo, nullptr));
    const HeadingFit& h = S.sfm.heading;
    std::printf("VI-BA heading %s: s / s_true %.6f, b_g [%.6f %.6f %.6f], rms %.3f px, applied %d, yaw sigma vision "
                "%.4f / heading %.4f deg, drift vision %.3f final %.3f [%s]\n",
                mode.c_str(), S.sc.s / kS, S.sfm.b_g[0], S.sfm.b_g[1], S.sfm.b_g[2], S.sfm.rms_px, h.applied,
                h.yaw_sigma_vision_deg, h.yaw_sigma_heading_deg, h.drift_vision_deg, h.drift_final_deg,
                h.gate.c_str());
    return {S.sfm, S.sc};
}

bool identical(const Solved& a, const Solved& b) {
    if (a.sc.s != b.sc.s || a.sfm.b_g != b.sfm.b_g || a.sfm.t_d != b.sfm.t_d) return false;
    for (size_t f = 0; f < a.sfm.positions.size(); ++f)
        if (a.sfm.positions[f] != b.sfm.positions[f]) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const bool no_gate = check::has_flag(argc, argv, "--no-gate");
    const Scene S = make_scene();
    heading_alone(S, 0.0, 0.0);
    heading_alone(S, 2.0, 0.0);
    heading_alone(S, 0.0, 8.0);
    const Solved off = solve("off", nullptr);
    const HeadingSamples good = magnetometer(S.g, 0.0, 0.0, 0, 0);
    const Solved on = solve("auto", &good);
    CHECK(on.sfm.heading.applied);
    CHECK(std::fabs(on.sc.s / off.sc.s - 1.0) < 1e-3);
    CHECK(norm(on.sfm.b_g - off.sfm.b_g) < 1e-4);
    // never worse: the b_g error (truth 0) in the heading's direction does not grow beyond noise
    CHECK(std::fabs(dot(on.sfm.b_g, kUp)) < std::fabs(dot(off.sfm.b_g, kUp)) + 1e-4);
    // the pass with the prior changes the result (so the identity checks below can fail) ...
    CHECK(!identical(on, off));
    // ... and a prior dropped after fitting (post-fit gate at 0 sigma: any shift drops it) leaves "off"'s result
    const Solved dropped = solve("auto", &good, 3.0, 0.0);
    CHECK(!dropped.sfm.heading.applied);
    CHECK(dropped.sfm.heading.gate.rfind("dropped", 0) == 0);
    CHECK(identical(dropped, off));
    const HeadingSamples turning = magnetometer(S.g, 5.0, 0.0, 0, 0);
    const Solved bad = solve("auto", &turning, no_gate ? 1e6 : 3.0);
    std::printf("turning field: consistency %.2f (gate %.1f), drift vision %.3f deg\n", bad.sfm.heading.consistency,
                no_gate ? 1e6 : 3.0, bad.sfm.heading.drift_vision_deg);
    CHECK(!bad.sfm.heading.applied);
    CHECK(identical(bad, off));
    // "report" never changes the result
    CHECK(identical(solve("report", &good), off));
    return check::finish("test_heading");
}
