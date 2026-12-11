// holoscan-core: the pose stage on the device — a C++ port of python/holoscan_core/{imu,tracks,sfm,scale,viba,
// pipeline}.py, which stays the reference implementation (tests compare both on the same inputs).
//
// gyro attitude -> Shi-Tomasi + pyramidal KLT tracks (gyro-predicted) -> known-rotation linear SfM ->
// rolling-shutter bundle adjustment (LM, Huber, Schur, track-level slider rejection) -> errors-in-variables
// metric scale -> tightly coupled visual-inertial BA (scale, t_d, b_g, b_a) -> gravity-aligned metric poses.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "holoscan_core/linalg.hpp"

namespace holoscan_core {

// ---------------------------------------------------------------------------------------------- IMU
// Camera-to-world attitude from the gyro (world = camera at the first sample), midpoint rule, with a first-order
// correction for an extra bias db: R(t; db) = R0(t) Exp(-R0^T S(t) db), S(t) = int R0.
class GyroIntegrator {
public:
    GyroIntegrator() = default;
    GyroIntegrator(const std::vector<int64_t>& t_ns, const std::vector<V3>& omega_c);
    int64_t t0_ns = 0;
    std::vector<double> t;      // seconds since t0
    std::vector<V3> theta;      // per-interval rotation increments
    std::vector<M3> R, S;
    M3 rotation_s(double t_s, const V3* db = nullptr) const;
    M3 rotation_ns(double t_ns, const V3* db = nullptr) const { return rotation_s((t_ns - t0_ns) * 1e-9, db); }

private:
    void locate(double ts, int* k, double* a) const;
};

// np.interp of a 3-vector stream sampled at t_src (ns) onto t (ns); clamps at the ends.
V3 interp3(const std::vector<int64_t>& t_src, const std::vector<V3>& v, double t_ns);

struct Preint {
    double dt = 0;
    V3 alpha{}, beta{};
    M3 A{}, B{};
};
// Accelerometer preintegration between boot times ta and tb in world-attitude form (see imu.py).
Preint preintegrate(const GyroIntegrator& g, const std::vector<int64_t>& t_acc, const std::vector<V3>& acc_c,
                    int64_t ta_ns, int64_t tb_ns, const V3& db_g);

// White-noise density (m/s^2/sqrt(Hz)) of the accelerometer above handheld motion; NaN when too short.
double accel_noise_density(const std::vector<int64_t>& t_ns, const std::vector<V3>& acc);

// ---------------------------------------------------------------------------------------------- timing
struct FrameTiming {
    std::vector<int64_t> t_sensor_ns;
    std::vector<double> exposure_s, skew_s;
    int height = 0;
    int n() const { return static_cast<int>(t_sensor_ns.size()); }
    double anchor(const GyroIntegrator& g, int f, double t_d) const {
        if (f < 0 || f >= n()) return t_d;  // CO-10: unchecked per-frame index
        return (t_sensor_ns[f] - g.t0_ns) * 1e-9 + t_d + exposure_s[f] / 2 + skew_s[f] / 2;
    }
    double row_time(const GyroIntegrator& g, int f, double v, double t_d) const {
        if (f < 0 || f >= n()) return t_d;
        // CO-10: height == 1 divided by (height - 1) == 0 -> inf.
        const double skew_term = height > 1 ? skew_s[f] * v / (height - 1) : 0.0;
        return (t_sensor_ns[f] - g.t0_ns) * 1e-9 + t_d + exposure_s[f] / 2 + skew_term;
    }
    std::vector<double> anchors(const GyroIntegrator& g, double t_d) const;
    // The same frames with every readout (skew) times `scale`, about each frame's centre row: the first-row stamps
    // move by -(scale - 1) skew / 2 so that anchor() is unchanged (t_d keeps its meaning).
    FrameTiming with_readout(double scale) const;
};

// ---------------------------------------------------------------------------------------------- tracks
struct Tracks {
    std::vector<int> frame;
    std::vector<int> track;
    std::vector<double> u, v;   // pixel coordinates (OpenCV convention)
    // Optional (empty = none): metric depth (camera z, metres) of each observation measured by a second, calibrated
    // camera (wide | tele stereo); NaN where that observation has none. keep() and select_obs() carry it.
    std::vector<double> depth;
    int n_tracks = 0;
    size_t size() const { return frame.size(); }
    std::vector<int> lengths() const;
    Tracks keep(const std::vector<char>& mask_tracks) const;   // keep tracks, renumber densely
    Tracks select_obs(const std::vector<char>& mask_obs) const;  // keep observations, same track ids
};

// Shared solver-boundary validator (CO-14/CO-16): every observation's frame and
// track ids must be in range and its pixels finite, or the solvers' unchecked
// indexing (by_frame, RsProblem, lm::Structure) reads/writes out of bounds.
inline bool tracks_valid(const Tracks& tr, int n_frames) {
    if (n_frames <= 0 || tr.n_tracks < 0 || tr.frame.size() != tr.track.size() || tr.frame.size() != tr.u.size() ||
        tr.frame.size() != tr.v.size())
        return false;
    if (!tr.depth.empty() && tr.depth.size() != tr.frame.size()) return false;
    for (size_t o = 0; o < tr.frame.size(); ++o) {
        if (tr.frame[o] < 0 || tr.frame[o] >= n_frames || tr.track[o] < 0 || tr.track[o] >= tr.n_tracks ||
            !std::isfinite(tr.u[o]) || !std::isfinite(tr.v[o]))
            return false;
    }
    return true;
}


struct Intrinsics {
    double fx = 0, fy = 0, cx = 0, cy = 0;
    double dist[5] = {0, 0, 0, 0, 0};  // OpenCV k1 k2 p1 p2 k3
    std::string source, dist_source = "none";
    bool has_distortion() const {
        return dist[0] != 0 || dist[1] != 0 || dist[2] != 0 || dist[3] != 0 || dist[4] != 0;
    }
    void distort_normalized(double x, double y, double* xd, double* yd) const;
    void undistort_normalized(double xd, double yd, double* x, double* y) const;
    void undistort_pixel(double u, double v, double* uo, double* vo) const;
};

struct GrayImage {
    const uint8_t* data = nullptr;
    int width = 0, height = 0, stride = 0;
};

struct TrackerParams {
    int max_features = 400;
    double fb_tol_px = 0.7;
    int min_dist = 7;
    int win = 21;
    int levels = 4;          // maxLevel (pyramid has levels + 1 images)
    int max_iter = 40;
    double eps = 0.01;
    double quality = 0.005;
    int block = 5;
};

// Shi-Tomasi corners + pyramidal Lucas-Kanade, initialised by the gyro rotation homography and checked
// forward-backward; empty cells are re-seeded. R_rel[i] = R_c(i)^T R_c(i+1). Tracks shorter than 3 are dropped.
// `progress(i, n)` (optional) is called after each frame; returning false cancels (empty result).
Tracks track_frames(const std::vector<GrayImage>& images, const Intrinsics& K, const std::vector<M3>& R_rel,
                    const TrackerParams& p = TrackerParams(),
                    const std::function<bool(int, int)>& progress = nullptr);

// Building blocks, exposed for tests.
std::vector<std::array<float, 2>> good_features(const GrayImage& img, const std::vector<std::array<float, 2>>& existing,
                                                int max_new, int min_dist, double quality, int block);

// ---------------------------------------------------------------------------------------------- SfM
// The rolling-shutter readout as fitted by the VI-BA: a factor on the prior readout (header skew or profile).
struct ReadoutFit {
    std::string mode = "off";    // ViBaOptions::readout
    double scale = 1;            // estimate / prior (1 when held at the prior)
    double prior_sigma = NAN;    // relative
    double sigma = NAN;          // posterior (with the prior), relative; NaN when not computed
    double sigma_data = NAN;     // from the data alone (prior row removed), relative, at the gate
    double corr_td = NAN;        // correlation with t_d from the data alone, at the gate
    double data_scale = NAN;     // the data's own estimate at the gate (one Gauss-Newton step without the prior)
    double consistency = NAN;    // |data_scale - 1| / sqrt(prior_sigma^2 + sigma_data^2)
    bool freed = false;
    std::string gate;            // why it was freed or held
};

struct SfmResult {
    std::vector<V3> positions;   // camera centres at frame anchors (arbitrary scale)
    std::vector<V3> points;
    V3 b_g{};
    double t_d = 0;
    Tracks tracks;
    double rms_px = 0, inlier_ratio = 0;
    std::string info_json = "{}";
    ReadoutFit readout;
};

struct LinearInitInfo {
    double eig_ratio = 0, positive_depth = 0, median_err_px = 0;
    int iterations = 0;
};

bool linear_init(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm, const Tracks& tr, double t_d0,
                 std::vector<V3>* P, std::vector<V3>* X, LinearInitInfo* info);

// Intra-frame camera displacement from the accelerometer, metric (see scale.IntraFrameMotion).
struct ScaleResult;
class IntraFrameMotion {
public:
    IntraFrameMotion() = default;
    IntraFrameMotion(double s, const std::vector<V3>& v, const V3& g_w, const V3& b_a, const FrameTiming& tm,
                     const GyroIntegrator& g, const std::vector<int64_t>& t_acc, const std::vector<V3>& acc,
                     const V3& b_g, double t_d);
    bool valid() const { return !tg_.empty(); }
    V3 metric(int frame, double row, double t_d) const;
    // Metric displacement from time tk to t (seconds on the gyro clock) of a camera moving at vk at tk, and its
    // velocity at t: the accelerometer integrated with this object's gravity and bias.
    V3 displacement(const V3& vk, double tk, double t) const { return D(vk, tk, t); }
    V3 velocity(const V3& vk, double tk, double t) const { return vk + interp(V_, t) - interp(V_, tk); }
    double s = 1;
    std::vector<V3> v;

private:
    const FrameTiming* tm_ = nullptr;
    const GyroIntegrator* g_ = nullptr;
    std::vector<double> tg_;
    std::vector<V3> V_, X_;
    V3 interp(const std::vector<V3>& Y, double t) const;
    V3 D(const V3& vk, double tk, double t) const;
};

struct BaOptions {
    int max_iter = 60;
    double huber_px = 1.5, outlier_px = 4.0;
    std::vector<double> reject_k{4.0, 3.0, 3.0};
    double track_frac = 0.1;
    // One flag per frame (first and last set); empty: none. Does not change the problem, only how each step is
    // solved: conjugate gradients preconditioned on the keyframes instead of a dense factorisation (rs_problem.hpp).
    std::vector<char> keyframe;
    V3 b_g0{};  // starting gyro bias (a warm start from an earlier adjustment)
};

SfmResult bundle_adjust(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm, const Tracks& tr,
                        const std::vector<V3>& P0, const std::vector<V3>& X0, double t_d0,
                        const BaOptions& opt = BaOptions(), const std::atomic<bool>* cancel = nullptr);

// Per-anchor 3x3 covariance of the BA positions (visual units), points/rotations/t_d held fixed.
std::vector<M3> position_covariance(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm,
                                    const SfmResult& sfm, double outlier_px = 4.0);

struct ScaleResult {
    double s = 1;
    V3 g_w{};
    V3 b_a{};
    std::vector<V3> v;
    double residual_rms_m = 0, linear_s = 0, g_norm_linear = 0;
    double sigma_vis_m = 0, sigma_acc = 0, sigma_s = 0;
    double chi2_inertial = NAN;  // vi_bundle_adjust: inertial chi2 per row of its last pass (in its noise units)
};

ScaleResult estimate_scale(const std::vector<V3>& P, const std::vector<int64_t>& anchor_ns, const GyroIntegrator& g,
                           const std::vector<int64_t>& t_acc, const std::vector<V3>& acc, const V3& b_g,
                           const std::vector<M3>* cov_p, double sig_acc = -1, int iters = 12, double sigma_ba = 0.2);

M3 gravity_alignment(const V3& g_w);

// A second camera rigidly mounted to the first (the tele of a wide | tele pair): pinhole model of its undistorted
// pixels and X_2 = R X_1 + t, t in metres.
struct StereoView {
    double fx = 0, fy = 0, cx = 0, cy = 0;
    M3 R = eye3();
    V3 t{};
    bool valid() const { return fx > 0 && fy > 0 && norm(t) > 0; }
};

struct ViBaOptions {
    int outer = 3, max_iter = 40;
    double huber_px = 1.5, outlier_px = 4.0, sigma_ba = 0.2;
    // With a valid stereo view and tracks carrying depth, each observation with a depth is also an observation in
    // the second camera: its 1-D residual is the second camera's pixel error along the epipolar line between the
    // point (metric: s times its camera-frame position) and the measured match, so the rig baseline fixes s.
    StereoView stereo;
    // As BaOptions::keyframe: the same problem, each step solved with a keyframe preconditioner.
    std::vector<char> keyframe;
    // Rolling-shutter readout as an unknown: a factor rho on tm's skew (about each frame's centre row, so the frame
    // anchors and t_d keep their meaning), with a prior rho = 1 +- readout_prior_sigma.
    //   "off"   no readout unknown (the readout is tm's);
    //   "fixed" held at the prior; its data-only information is still evaluated and reported;
    //   "auto"  freed after the first VI pass when the data alone pin it (ReadoutGate), else held;
    //   "free"  freed from the first VI pass on.
    // The intra-frame translation it implies is collinear with a per-frame velocity change, so only the rotation
    // during readout (gyro) and the velocity ties (accelerometer, kinematic rows) make it observable.
    // When it ends != 1, *intra is left invalid: build it on tm.with_readout(sfm->readout.scale).
    std::string readout = "off";
    double readout_prior_sigma = 0.1;
};

// Gate for freeing the readout ("auto"). Information: the data alone must give it a relative sigma of at most
// max_sigma (100x the information of the default 10 % prior) and a correlation with t_d of at most max_corr in
// magnitude. Consistency: the data's own estimate must lie within max_consistency combined sigmas of the prior (a
// 3-sigma chi-square test, one degree of freedom), and so must the freed fit, or it is held at the prior again. The
// formal sigma treats every pixel as independent and on a scan with little rotation during readout it is far too
// small: there the readout soaks up model errors and runs tens of percent off the prior, which the consistency test
// catches.
struct ReadoutGate {
    double max_sigma = 0.01;
    double max_corr = 0.9;
    double max_consistency = 3.0;
};

// ---------------------------------------------------------------------------------------------- keyframes
// The adjustments above cost O(frames^3) per step once tracks outlive many frames (the reduced camera system is
// dense). Keyframes make each step cheap without changing the problem: they carry the coarse level of the solver's
// preconditioner (BaOptions::keyframe, lm.hpp) and the linear initialisation (keyframes.cpp).
struct KeyframeOptions {
    // A frame becomes a keyframe when, against the last one, the median track has moved this far beyond what the
    // gyro rotation explains (parallax: 40x the tracker's ~0.5 px noise, ~2 % of the image width at 1280 px) ...
    double parallax_px = 20.0;
    // ... or fewer than this fraction of the last keyframe's tracks are still seen ...
    double min_shared = 0.5;
    // ... or the next frame would be later than this (bounds the inertial interval between keyframes).
    double max_gap_s = 0.25;
};
// Keyframe indices, ascending; always the first and the last frame. Tracks in undistorted pixels.
std::vector<int> pose_keyframes(const Tracks& tr, const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm,
                                double t_d, const KeyframeOptions& opt = KeyframeOptions());

// Tightly coupled VI-BA; refines sfm and sc in place; returns false on a numerical failure (inputs untouched).
bool vi_bundle_adjust(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm,
                      const std::vector<int64_t>& t_acc, const std::vector<V3>& acc, SfmResult* sfm, ScaleResult* sc,
                      IntraFrameMotion* intra, const ViBaOptions& opt = ViBaOptions(),
                      const std::function<void(const std::string&)>& log = nullptr,
                      const std::atomic<bool>* cancel = nullptr);

}  // namespace holoscan_core
