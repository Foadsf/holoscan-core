// holoscan-core (internal): the rolling-shutter bundle-adjustment problem (sfm._Problem) and, with a ViSetup, the
// tightly coupled visual-inertial problem (viba._VIProblem) on the same unknown layout.
//
// logical x = [P[1:] (3(n-1)), X (3m), b_g (3), t_d, | VI: s, v (3n), g (3), b_a (3), | readout: rho]
// residuals = 2 per observation (pixels), | VI with a stereo view: 2 per observation that has a depth (the second
//             camera's pixel error along the epipolar line, then 0), | gauge, b_g prior (3), t_d prior, | VI: per
//             interval rp (3), rv (3), then b_a prior (3) and |g| (1), all inertial rows times w_in, | kinematic
//             rows (3 per interval), | heading: its b_g prior (3), | readout: its prior (1).
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>

#include "holoscan_core/pose.hpp"
#include "lm.hpp"

namespace holoscan_core {

constexpr double kPriorBg = 0.1;   // sfm.PRIOR_BG_RAD_S
constexpr double kPriorTd = 0.05;  // sfm.PRIOR_TD_S
constexpr double kGravity = 9.80665;

struct ViSetup {
    const IntraFrameMotion* intra = nullptr;  // offsets at td_ref (read at construction only)
    double td_ref = 0;
    std::vector<Preint> pre;                  // per anchor interval, at td_ref
    std::vector<V3> dalpha, dbeta;            // d(alpha, beta)/d(t_d)
    double sig_acc = 0.01, w_in = 1, sigma_ba = 0.2, sig_g = 0.01;
    StereoView stereo;                        // valid: observations with a track depth are seen by it too
    // > 0: kinematic rows (3 per interval, after the inertial ones, times w_in) tie the velocities to the path
    // without the accelerometer: s (P[k+1] - P[k]) - dt (v_k + v_k+1) / 2, sigma = jerk dt^3 / 12 (trapezoid rule).
    // Without them a down-weighted accelerometer leaves v free, and v drives the intra-frame (rolling-shutter)
    // motion, which vision then uses: the rolling-shutter degeneracy.
    double kin_jerk = 0;
    // Readout unknown rho (last camera column, logical last), a factor on the readout of the FrameTiming the problem
    // was built with, which carries rho_ref already (FrameTiming::with_readout): an observation's row time is
    // anchor + (rho / rho_ref) (row_time - anchor) and its intra-frame offset (rho / rho_ref) off (the velocity part
    // is exact, the accelerometer part first order; each VI pass re-linearises at the new rho). One extra row at the
    // very end: (rho - 1) / sig_rho. readout: 0 none, 1 held (its data Jacobian is zero, so LM keeps it), 2 free.
    int readout = 0;
    double rho_ref = 1, sig_rho = 0.1;
    // Heading prior (HeadingPrior, already scaled to pixel units): 3 rows heading_U (b_g - heading_mu) over the b_g
    // columns, after the kinematic rows and before the readout prior. Off when heading is false.
    bool heading = false;
    M3 heading_U = zero3();
    V3 heading_mu{};
};

// keyframe (one flag per frame, first and last set; null: none): gives lm a coarse level (lm::Structure), so each step
// is solved by conjugate gradients preconditioned on the keyframes instead of factoring the dense reduced system:
// O(rows) per iteration + O(keyframes^3) per step instead of O(frames^3). Same rows, unknowns and solution.
class RsProblem : public lm::Problem {
public:
    RsProblem(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm, const Tracks& tr, double scale_ref,
              const ViSetup* vi = nullptr, const std::vector<char>* keyframe = nullptr);

    const lm::Structure& structure() const override { return st_; }
    void residuals(const std::vector<double>& x, std::vector<double>* r) override;
    void jacobian(const std::vector<double>& x, const std::vector<double>& r, lm::Jacobian* J) override;

    struct State {
        std::vector<V3> P;
        const double* X = nullptr;
        V3 bg{};
        double td = 0;
        double s = 1;
        const double* v = nullptr;
        V3 g{}, ba{};
        double rho = 1;
    };
    State unpack(const std::vector<double>& x) const;
    // Pixel projection of observation o (after set_offsets for VI); z = camera depth.
    void project(const State& st, const std::vector<double>& anchors, int o, double* u, double* v, double* z) const;
    std::vector<double> anchors(double td) const { return tm_.anchors(g_, td); }
    void set_offsets(const State& st);
    // Inertial rows (unweighted by w_in), 6 per interval then b_a (3) and |g| (1).
    void inertial(const State& st, double* out) const;

    // Stereo observation j (0 <= j < nstereo()): its 1-D residual (second-camera pixels along the epipolar line).
    double stereo_residual(const State& st, int j) const { return stereo_residual(st, st.bg, st.td, j); }
    int stereo_source(int j) const { return src_[j]; }

    int n() const { return n_; }
    int m() const { return m_; }
    int nobs() const { return nobs_ + nst_; }  // all observations (the pixel rows of lm::Structure)
    int nwide() const { return nobs_; }        // observations in the first camera (track entries)
    int nstereo() const { return nst_; }
    int nvis() const { return 3 * (n_ - 1) + 3 * m_ + 4; }
    // logical indices
    int lBG() const { return 3 * (n_ - 1) + 3 * m_; }
    int lTD() const { return lBG() + 3; }
    int lS() const { return lTD() + 1; }
    // camera indices
    int cP(int f) const { return 3 * (f - 1); }
    int cBG() const { return 3 * (n_ - 1); }
    int cTD() const { return cBG() + 3; }
    int cS() const { return cTD() + 1; }
    int cV(int k) const { return cS() + 1 + 3 * k; }
    int cG() const { return cS() + 1 + 3 * n_; }
    int cBA() const { return cG() + 3; }
    int cR() const { return cBA() + 3; }        // readout (when vi()->readout > 0)
    int lR() const { return lS() + 1 + 3 * n_ + 6; }
    int n_inertial() const { return vi_ ? 6 * (n_ - 1) + 4 : 0; }
    int n_kin() const { return vi_ && vis_.kin_jerk > 0 ? 3 * (n_ - 1) : 0; }
    int n_heading() const { return vi_ && vis_.heading ? 3 : 0; }
    bool has_readout() const { return vi_ && vis_.readout > 0; }
    // 2: the data rows see the readout (free), 1: they do not (held); the gate evaluates it at 2 and goes back.
    void set_readout_mode(int m) { vis_.readout = m; }
    const ViSetup* vi() const { return vi_ ? &vis_ : nullptr; }

private:
    const Intrinsics& K_;
    const GyroIntegrator& g_;
    const FrameTiming& tm_;
    const Tracks& tr_;
    double scale_ref_;
    bool vi_ = false;
    ViSetup vis_;
    int n_, m_, nobs_, nst_ = 0;
    std::vector<int> src_;         // stereo: source observation of each stereo row
    std::vector<double> tu_, tv_, eu_, ev_;  // stereo: measured second-camera pixel, unit epipolar direction
    std::vector<int> k0_;          // BA: left anchor of each observation's interpolation pair
    std::vector<int> kk_;          // VI: left anchor of the interval holding the row
    std::vector<double> dtr_;      // VI: row time - frame anchor (at rho_ref)
    std::vector<V3> D0_, off_;     // VI: metric offsets at td_ref; current offsets (visual units)
    std::vector<V3> v0_;
    lm::Structure st_;

    V3 point(const State& st, int o) const {
        const int tk = tr_.track[o];
        return v3(st.X[3 * tk], st.X[3 * tk + 1], st.X[3 * tk + 2]);
    }
    double readout_ratio(const State& st) const { return has_readout() ? st.rho / vis_.rho_ref : 1.0; }
    void obs_residual(const State& st, const std::vector<double>& anchors, int o, double* r2) const {
        obs_residual(st, st.bg, st.td, anchors, o, r2);
    }
    // with the gyro bias and time offset given explicitly (the Jacobian's finite differences perturb only these,
    // so they need not copy the state)
    void obs_residual(const State& st, const V3& bg, double td, const std::vector<double>& anchors, int o,
                      double* r2) const;
    void project(const State& st, const V3& bg, double td, const std::vector<double>& anchors, int o, double* u,
                 double* v, double* z) const;
    double stereo_residual(const State& st, const V3& bg, double td, int j) const;
};

}  // namespace holoscan_core
