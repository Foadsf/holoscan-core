// holoscan-core: rolling-shutter SfM with gyro rotations — linear init, robust BA with track-level rejection,
// position covariance. Port of python/holoscan_core/sfm.py (see that file for the reasoning behind each choice).
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "holoscan_core/json.hpp"
#include "parallel.hpp"
#include "rs_problem.hpp"

namespace holoscan_core {

namespace {

// Left anchor of the bracketing interval, clipped so that k0 + 1 is valid (sfm.interp_weights, order 2).
inline int left_anchor(int frame, double t, const std::vector<double>& anchors) {
    // CO-14: frame out of range read anchors[frame] OOB; n == 1 made k0+1 OOB.
    const int n = static_cast<int>(anchors.size());
    if (n < 2 || frame < 0 || frame >= n) return 0;
    const int ia = t >= anchors[frame] ? frame : frame - 1;
    return std::max(0, std::min(ia, n - 2));
}

inline void lagrange2(const std::vector<double>& a, int k0, double t, double* w0, double* w1) {
    if (k0 < 0 || k0 + 1 >= static_cast<int>(a.size())) { *w0 = 1; *w1 = 0; return; }  // CO-14
    const double T0 = a[k0], T1 = a[k0 + 1];
    if (T0 == T1) { *w0 = 1; *w1 = 0; return; }  // CO-14: duplicate anchors -> 0/0 NaN
    *w0 = (t - T1) / (T0 - T1);
    *w1 = (t - T0) / (T1 - T0);
}

inline V3 bearing(const Intrinsics& K, double u, double v) {
    const V3 x = v3((u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0);
    return (1.0 / norm(x)) * x;
}

// D (2x3) R^T: d(uv)/d(X) for pc = R^T (X - p).
inline void proj_jac(const Intrinsics& K, const V3& pc, const M3& R, double JX[6]) {
    double D[6] = {0, 0, 0, 0, 0, 0};
    if (pc[2] > 1e-6) {
        const double z = pc[2];
        D[0] = K.fx / z;
        D[2] = -K.fx * pc[0] / (z * z);
        D[4] = K.fy / z;
        D[5] = -K.fy * pc[1] / (z * z);
    }
    for (int a = 0; a < 2; ++a)
        for (int c = 0; c < 3; ++c) JX[3 * a + c] = D[3 * a] * R[3 * c] + D[3 * a + 1] * R[3 * c + 1] + D[3 * a + 2] * R[3 * c + 2];
}

}  // namespace

// ------------------------------------------------------------------------------------------- RsProblem
RsProblem::RsProblem(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm, const Tracks& tr,
                     double scale_ref, const ViSetup* vi, const std::vector<char>* keyframe)
    : K_(K), g_(g), tm_(tm), tr_(tr), scale_ref_(scale_ref),
      vi_(vi != nullptr && vi->intra != nullptr),  // CO-14: a null intra was dereferenced below
      n_(tm.n()), m_(tr.n_tracks), nobs_(static_cast<int>(tr.size())) {
    st_.m = m_;
    st_.pt0 = 3 * (n_ - 1);
    st_.na = 3 * (n_ - 1) + 4 + (vi_ ? 1 + 3 * n_ + 6 + (vi->readout > 0 ? 1 : 0) : 0);
    const bool keyed = keyframe && static_cast<int>(keyframe->size()) == n_ && (*keyframe)[0] && (*keyframe)[n_ - 1] &&
                       std::count(keyframe->begin(), keyframe->end(), 0) > 0;
    const std::vector<double> a0 = tm.anchors(g, vi_ ? vi->td_ref : 0.0);
    if (vi_) {
        vis_ = *vi;
        vis_.intra = nullptr;
        kk_.resize(nobs_);
        dtr_.resize(nobs_);
        D0_.resize(nobs_);
        off_.assign(nobs_, V3{});
        v0_ = vi->intra->v;
        for (int o = 0; o < nobs_; ++o) {
            const int f = tr.frame[o];
            const double t = tm.row_time(g, f, tr.v[o], vi->td_ref);
            kk_[o] = t >= a0[f] ? f : std::max(f - 1, 0);
            dtr_[o] = t - a0[f];
            D0_[o] = vi->intra->metric(f, tr.v[o], vi->td_ref);
        }
    } else {
        // t - anchor[frame] does not depend on t_d (both shift with it), so the bracket is fixed.
        k0_.resize(nobs_);
        for (int o = 0; o < nobs_; ++o) {
            const int f = tr.frame[o];
            k0_[o] = left_anchor(f, tm.row_time(g, f, tr.v[o], 0.0), a0);
        }
    }
    int cols[16];
    for (int o = 0; o < nobs_; ++o) {
        int k = 0;
        if (vi_) {
            const int f = tr.frame[o];
            if (f >= 1)
                for (int c = 0; c < 3; ++c) cols[k++] = cP(f) + c;
        } else {
            for (int j = 0; j < 2; ++j) {
                const int a = k0_[o] + j;
                if (a >= 1)
                    for (int c = 0; c < 3; ++c) cols[k++] = cP(a) + c;
            }
        }
        for (int c = 0; c < 3; ++c) cols[k++] = cBG() + c;
        cols[k++] = cTD();
        if (vi_) {
            cols[k++] = cS();
            for (int c = 0; c < 3; ++c) cols[k++] = cV(kk_[o]) + c;
            if (has_readout()) cols[k++] = cR();
        }
        st_.add_obs(tr.track[o], cols, k);
    }
    // stereo rows: the same unknowns as their source observation (VI layout)
    if (vi_ && vis_.stereo.valid() && tr.depth.size() == tr.size()) {
        const StereoView& sv = vis_.stereo;
        auto pix = [&](const V3& Y, double* u, double* v) {
            *u = sv.fx * Y[0] / Y[2] + sv.cx;
            *v = sv.fy * Y[1] / Y[2] + sv.cy;
        };
        for (int o = 0; o < nobs_; ++o) {
            const double d = tr.depth[o];
            if (!(d > 0) || !std::isfinite(d)) continue;
            const V3 ray = v3((tr.u[o] - K.cx) / K.fx, (tr.v[o] - K.cy) / K.fy, 1.0);
            const V3 Y = sv.R * (d * ray) + sv.t, Ya = sv.R * ((0.999 * d) * ray) + sv.t,
                     Yb = sv.R * ((1.001 * d) * ray) + sv.t;
            if (Y[2] <= 1e-6 || Ya[2] <= 1e-6 || Yb[2] <= 1e-6) continue;
            double u, v, ua, va, ub, vb;
            pix(Y, &u, &v);
            pix(Ya, &ua, &va);
            pix(Yb, &ub, &vb);
            const double l = std::hypot(ub - ua, vb - va);
            if (!(l > 1e-9)) continue;
            src_.push_back(o);
            tu_.push_back(u);
            tv_.push_back(v);
            eu_.push_back((ub - ua) / l);
            ev_.push_back((vb - va) / l);
            const int f = tr.frame[o];
            int k = 0;
            if (f >= 1)
                for (int c = 0; c < 3; ++c) cols[k++] = cP(f) + c;
            for (int c = 0; c < 3; ++c) cols[k++] = cBG() + c;
            cols[k++] = cTD();
            cols[k++] = cS();
            for (int c = 0; c < 3; ++c) cols[k++] = cV(kk_[o]) + c;
            if (has_readout()) cols[k++] = cR();
            st_.add_obs(tr.track[o], cols, k);
        }
        nst_ = static_cast<int>(src_.size());
    }
    for (int c = 0; c < 3; ++c) cols[c] = cP(n_ - 1) + c;
    st_.add_ext(cols, 3);
    for (int c = 0; c < 3; ++c) {
        cols[0] = cBG() + c;
        st_.add_ext(cols, 1);
    }
    cols[0] = cTD();
    st_.add_ext(cols, 1);
    if (vi_) {
        for (int k = 0; k + 1 < n_; ++k) {
            for (int c = 0; c < 3; ++c) {  // rp
                int q = 0;
                cols[q++] = cS();
                cols[q++] = cP(k + 1) + c;
                if (k >= 1) cols[q++] = cP(k) + c;
                cols[q++] = cV(k) + c;
                cols[q++] = cG() + c;
                for (int j = 0; j < 3; ++j) cols[q++] = cBA() + j;
                cols[q++] = cTD();
                st_.add_ext(cols, q);
            }
            for (int c = 0; c < 3; ++c) {  // rv
                int q = 0;
                cols[q++] = cV(k + 1) + c;
                cols[q++] = cV(k) + c;
                cols[q++] = cG() + c;
                for (int j = 0; j < 3; ++j) cols[q++] = cBA() + j;
                cols[q++] = cTD();
                st_.add_ext(cols, q);
            }
        }
        for (int c = 0; c < 3; ++c) {
            cols[0] = cBA() + c;
            st_.add_ext(cols, 1);
        }
        for (int c = 0; c < 3; ++c) cols[c] = cG() + c;
        st_.add_ext(cols, 3);
        if (vis_.kin_jerk > 0)
            for (int k = 0; k + 1 < n_; ++k)
                for (int c = 0; c < 3; ++c) {
                    int q = 0;
                    cols[q++] = cS();
                    cols[q++] = cP(k + 1) + c;
                    if (k >= 1) cols[q++] = cP(k) + c;
                    cols[q++] = cV(k) + c;
                    cols[q++] = cV(k + 1) + c;
                    st_.add_ext(cols, q);
                }
        if (has_readout()) {
            cols[0] = cR();
            st_.add_ext(cols, 1);
        }
        // skyline order: per frame [p_f, v_f], then b_g, t_d, s, g, b_a, rho
        st_.perm.assign(st_.na, -1);
        int r = 0;
        for (int f = 0; f < n_; ++f) {
            if (f >= 1)
                for (int c = 0; c < 3; ++c) st_.perm[cP(f) + c] = r++;
            for (int c = 0; c < 3; ++c) st_.perm[cV(f) + c] = r++;
        }
        for (int c = 0; c < 3; ++c) st_.perm[cBG() + c] = r++;
        st_.perm[cTD()] = r++;
        st_.perm[cS()] = r++;
        for (int c = 0; c < 3; ++c) st_.perm[cG() + c] = r++;
        for (int c = 0; c < 3; ++c) st_.perm[cBA() + c] = r++;
        if (has_readout()) st_.perm[cR()] = r++;
    }
    if (keyed) {
        // Coarse level for lm (see lm::Structure): the keyframes' unknowns and the globals. A frame between two
        // keyframes a < b interpolates them: linearly in the BA (its rows interpolate positions linearly anyway);
        // in the VI problem by the cubic Hermite spline through the keyframes' positions and velocities, with
        // v = s dP/dt, so that an interpolated correction keeps positions and velocities consistent (a linear one
        // would violate every inertial row inside the gap and the coarse level would lock).
        const std::vector<char>& kf = *keyframe;
        std::vector<int> cco(st_.na, -1);
        int r = 0;
        for (int f = 0; f < n_; ++f) {
            if (f >= 1)
                for (int c = 0; c < 3; ++c) cco[cP(f) + c] = kf[f] ? r++ : -2;
            if (vi_)
                for (int c = 0; c < 3; ++c) cco[cV(f) + c] = kf[f] ? r++ : -2;
        }
        for (int c = 0; c < st_.na; ++c)
            if (cco[c] == -1) cco[c] = r++;
        st_.nco = r;
        std::vector<std::vector<std::pair<int, double>>> pro(st_.na);
        st_.chain_order.assign(st_.na, -1);
        int ch = 0, a = 0;
        const double s0 = vi_ ? vi->intra->s : 1.0;
        for (int f = 0; f < n_; ++f) {
            if (kf[f]) {
                a = f;
                continue;
            }
            int b = f + 1;
            while (!kf[b]) ++b;
            // CO-14: duplicate anchors make T == 0 (u = 0/0 NaN) and s0 == 0 makes T/s0 inf.
            const double T = a0[b] - a0[a];
            const double Ts = T > 0 ? T : 1.0, s0s = s0 != 0 ? s0 : 1.0;
            const double u = T > 0 ? (a0[f] - a0[a]) / T : 0.0;
            for (int c = 0; c < 3; ++c) {
                auto& pp = pro[cP(f) + c];
                st_.chain_order[cP(f) + c] = ch++;
                if (!vi_) {
                    if (a >= 1) pp.emplace_back(cco[cP(a) + c], 1.0 - u);
                    pp.emplace_back(cco[cP(b) + c], u);
                    continue;
                }
                const double h00 = 2 * u * u * u - 3 * u * u + 1, h10 = u * u * u - 2 * u * u + u,
                             h01 = -2 * u * u * u + 3 * u * u, h11 = u * u * u - u * u;
                if (a >= 1) pp.emplace_back(cco[cP(a) + c], h00);
                pp.emplace_back(cco[cP(b) + c], h01);
                pp.emplace_back(cco[cV(a) + c], Ts / s0s * h10);
                pp.emplace_back(cco[cV(b) + c], Ts / s0s * h11);
            }
            if (vi_)
                for (int c = 0; c < 3; ++c) {
                    auto& pv = pro[cV(f) + c];
                    st_.chain_order[cV(f) + c] = ch++;
                    const double d00 = 6 * u * u - 6 * u, d10 = 3 * u * u - 4 * u + 1, d01 = -6 * u * u + 6 * u,
                                 d11 = 3 * u * u - 2 * u;
                    if (a >= 1) pv.emplace_back(cco[cP(a) + c], s0s / Ts * d00);
                    pv.emplace_back(cco[cP(b) + c], s0s / Ts * d01);
                    pv.emplace_back(cco[cV(a) + c], d10);
                    pv.emplace_back(cco[cV(b) + c], d11);
                }
        }
        st_.pro_off.assign(1, 0);
        for (int c = 0; c < st_.na; ++c) {
            if (cco[c] >= 0) pro[c].assign(1, {cco[c], 1.0});
            for (const auto& e : pro[c]) {
                st_.pro_col.push_back(e.first);
                st_.pro_w.push_back(e.second);
            }
            st_.pro_off.push_back(static_cast<int>(st_.pro_col.size()));
        }
    }    st_.finalize();
}

RsProblem::State RsProblem::unpack(const std::vector<double>& x) const {
    State s;
    s.P.assign(n_, V3{});
    for (int f = 1; f < n_; ++f) s.P[f] = v3(x[3 * (f - 1)], x[3 * (f - 1) + 1], x[3 * (f - 1) + 2]);
    s.X = x.data() + 3 * (n_ - 1);
    const int b = lBG();
    s.bg = v3(x[b], x[b + 1], x[b + 2]);
    s.td = x[b + 3];
    if (vi_) {
        const int o = lS();
        s.s = x[o];
        s.v = x.data() + o + 1;
        s.g = v3(x[o + 1 + 3 * n_], x[o + 2 + 3 * n_], x[o + 3 + 3 * n_]);
        s.ba = v3(x[o + 4 + 3 * n_], x[o + 5 + 3 * n_], x[o + 6 + 3 * n_]);
        if (has_readout()) s.rho = x[lR()];
    }
    return s;
}

void RsProblem::set_offsets(const State& st) {
    if (!vi_) return;
    for (int o = 0; o < nobs_; ++o) {
        const int k = kk_[o];
        const V3 dv = v3(st.v[3 * k] - v0_[k][0], st.v[3 * k + 1] - v0_[k][1], st.v[3 * k + 2] - v0_[k][2]);
        off_[o] = (1.0 / st.s) * (D0_[o] + dtr_[o] * dv);
    }
}

void RsProblem::project(const State& st, const std::vector<double>& anchors, int o, double* u, double* v,
                        double* z) const {
    project(st, st.bg, st.td, anchors, o, u, v, z);
}

void RsProblem::project(const State& st, const V3& bg, double td, const std::vector<double>& anchors, int o,
                        double* u, double* v, double* z) const {
    const int f = tr_.frame[o];
    double t = tm_.row_time(g_, f, tr_.v[o], td);
    V3 p;
    if (vi_) {
        const double rr = readout_ratio(st);
        if (rr != 1.0) t += (rr - 1.0) * dtr_[o];
        p = st.P[f] + rr * off_[o];
    } else {
        double w0, w1;
        lagrange2(anchors, k0_[o], t, &w0, &w1);
        p = w0 * st.P[k0_[o]] + w1 * st.P[k0_[o] + 1];
    }
    const M3 R = g_.rotation_s(t, &bg);
    const V3 pc = mtv(R, point(st, o) - p);
    *z = pc[2];
    *u = K_.fx * pc[0] / pc[2] + K_.cx;
    *v = K_.fy * pc[1] / pc[2] + K_.cy;
}

void RsProblem::obs_residual(const State& st, const V3& bg, double td, const std::vector<double>& anchors, int o,
                             double* r2) const {
    double u, v, z;
    project(st, bg, td, anchors, o, &u, &v, &z);
    if (z > 1e-6) {
        r2[0] = u - tr_.u[o];
        r2[1] = v - tr_.v[o];
    } else {
        r2[0] = r2[1] = 50.0;
    }
}

double RsProblem::stereo_residual(const State& st, const V3& bg, double td, int j) const {
    const int o = src_[j], f = tr_.frame[o];
    const double rr = readout_ratio(st);
    double t = tm_.row_time(g_, f, tr_.v[o], td);
    if (rr != 1.0) t += (rr - 1.0) * dtr_[o];
    const M3 R = g_.rotation_s(t, &bg);
    const V3 pc = mtv(R, point(st, o) - (st.P[f] + rr * off_[o]));
    const StereoView& sv = vis_.stereo;
    const V3 Y = sv.R * (st.s * pc) + sv.t;
    if (pc[2] <= 1e-6 || Y[2] <= 1e-6) return 50.0;
    const double u = sv.fx * Y[0] / Y[2] + sv.cx, v = sv.fy * Y[1] / Y[2] + sv.cy;
    return eu_[j] * (u - tu_[j]) + ev_[j] * (v - tv_[j]);
}

void RsProblem::inertial(const State& st, double* out) const {
    const double d = st.td - vis_.td_ref;
    const double s3 = std::sqrt(3.0);
    for (int k = 0; k + 1 < n_; ++k) {
        const Preint& p = vis_.pre[k];
        const V3 alpha = p.alpha + d * vis_.dalpha[k], beta = p.beta + d * vis_.dbeta[k];
        const double dt = p.dt, sp = vis_.sig_acc * std::pow(dt, 1.5) / s3, sv = vis_.sig_acc * std::sqrt(dt);
        const V3 dq = st.P[k + 1] - st.P[k];
        const V3 vk = v3(st.v[3 * k], st.v[3 * k + 1], st.v[3 * k + 2]);
        const V3 vk1 = v3(st.v[3 * k + 3], st.v[3 * k + 4], st.v[3 * k + 5]);
        const V3 rp = st.s * dq - dt * vk - (0.5 * dt * dt) * st.g - alpha + p.A * st.ba;
        const V3 rv = vk1 - vk - dt * st.g - beta + p.B * st.ba;
        for (int c = 0; c < 3; ++c) {
            out[6 * k + c] = rp[c] / sp;
            out[6 * k + 3 + c] = rv[c] / sv;
        }
    }
    double* tail = out + 6 * (n_ - 1);
    for (int c = 0; c < 3; ++c) tail[c] = st.ba[c] / vis_.sigma_ba;
    tail[3] = (std::max(norm(st.g), 1e-9) - kGravity) / vis_.sig_g;
}

void RsProblem::residuals(const std::vector<double>& x, std::vector<double>* r) {
    const State st = unpack(x);
    set_offsets(st);
    const std::vector<double> an = vi_ ? std::vector<double>() : anchors(st.td);
    r->resize(st_.nres());
    parallel_for(nobs_, [&](int o) { obs_residual(st, an, o, &(*r)[2 * o]); }, 256);
    parallel_for(nst_, [&](int j) {
        double* rj = &(*r)[2 * (static_cast<size_t>(nobs_) + j)];
        rj[0] = stereo_residual(st, j);
        rj[1] = 0.0;
    }, 256);
    double* e = r->data() + 2 * st_.nobs();
    e[0] = 10.0 * (norm(st.P[n_ - 1]) - scale_ref_);
    for (int c = 0; c < 3; ++c) e[1 + c] = st.bg[c] / kPriorBg;
    e[4] = st.td / kPriorTd;
    if (vi_) {
        inertial(st, e + 5);
        for (int i = 0; i < n_inertial(); ++i) e[5 + i] *= vis_.w_in;
        double* ek = e + 5 + n_inertial();
        for (int k = 0; k < n_kin() / 3; ++k) {
            const double dt = vis_.pre[k].dt, sk = vis_.kin_jerk * dt * dt * dt / 12.0;
            for (int c = 0; c < 3; ++c)
                ek[3 * k + c] = vis_.w_in *
                                (st.s * (st.P[k + 1][c] - st.P[k][c]) - 0.5 * dt * (st.v[3 * k + c] + st.v[3 * k + 3 + c])) /
                                sk;
        }
        if (has_readout()) ek[n_kin()] = (st.rho - 1.0) / vis_.sig_rho;
    }
}

void RsProblem::jacobian(const std::vector<double>& x, const std::vector<double>& r0, lm::Jacobian* J) {
    const State st = unpack(x);
    set_offsets(st);
    const double rr = readout_ratio(st);
    const std::vector<double> an = vi_ ? std::vector<double>() : anchors(st.td);
    const std::vector<double> an_h = vi_ ? std::vector<double>() : anchors(st.td + 1e-5);
    J->JX.resize(6 * static_cast<size_t>(st_.nobs()));
    J->Jc.resize(2 * st_.obs_cols.size());
    J->Je.resize(st_.ext_cols.size());
    const double hs[4] = {1e-6, 1e-6, 1e-6, 1e-5};
    // observations write disjoint slots of J (their own rows), so they run in parallel with identical results
    parallel_for(nobs_, [&](int o) {
        const int f = tr_.frame[o], nc = st_.ncols(o);
        double* jc = &J->Jc[2 * static_cast<size_t>(st_.obs_off[o])];
        double* JX = &J->JX[6 * static_cast<size_t>(o)];
        double t = tm_.row_time(g_, f, tr_.v[o], st.td);
        double w[2] = {1.0, 0.0};
        V3 p;
        if (vi_) {
            if (rr != 1.0) t += (rr - 1.0) * dtr_[o];
            p = st.P[f] + rr * off_[o];
        } else {
            lagrange2(an, k0_[o], t, &w[0], &w[1]);
            p = w[0] * st.P[k0_[o]] + w[1] * st.P[k0_[o] + 1];
        }
        const M3 R = g_.rotation_s(t, &st.bg);
        const V3 pc = mtv(R, point(st, o) - p);
        proj_jac(K_, pc, R, JX);
        int k = 0;
        auto put3 = [&](double coef) {
            for (int c = 0; c < 3; ++c) {
                jc[k + c] = coef * JX[c];
                jc[nc + k + c] = coef * JX[3 + c];
            }
            k += 3;
        };
        if (vi_) {
            if (f >= 1) put3(-1.0);
        } else {
            for (int j = 0; j < 2; ++j)
                if (k0_[o] + j >= 1) put3(-w[j]);
        }
        for (int j = 0; j < 4; ++j) {
            V3 bg = st.bg;
            double td = st.td;
            if (j < 3) bg[j] += hs[j]; else td += hs[j];
            double rp[2];
            obs_residual(st, bg, td, j == 3 ? an_h : an, o, rp);
            jc[k] = (rp[0] - r0[2 * o]) / hs[j];
            jc[nc + k] = (rp[1] - r0[2 * o + 1]) / hs[j];
            ++k;
        }
        if (vi_) {
            // p = P + rr off, off = (D0 + dtr dv) / s, rr = rho / rho_ref
            const V3& of = off_[o];
            const double jo0 = JX[0] * of[0] + JX[1] * of[1] + JX[2] * of[2];
            const double jo1 = JX[3] * of[0] + JX[4] * of[1] + JX[5] * of[2];
            jc[k] = rr * jo0 / st.s;
            jc[nc + k] = rr * jo1 / st.s;
            ++k;
            put3(-rr * dtr_[o] / st.s);
            if (has_readout()) {
                // d t / d rho = dtr / rho_ref (the t_d column is d r / d t), d p / d rho = off / rho_ref
                const bool on = vis_.readout > 1;
                const int ktd = k - 5;  // ... t_d, s, v(3), rho
                jc[k] = on ? (dtr_[o] * jc[ktd] - jo0) / vis_.rho_ref : 0.0;
                jc[nc + k] = on ? (dtr_[o] * jc[nc + ktd] - jo1) / vis_.rho_ref : 0.0;
                ++k;
            }
        }
    }, 64);
    // stereo rows: r = e . pix2(R2 m + t2), m = s pc = R^T (s (X - P) - (D0 + dtr dv)), so dm/dX = s R^T,
    // dm/dP = -s R^T, dm/ds = R^T (X - P), dm/dv = -dtr R^T; b_g, t_d by finite differences as above
    const StereoView& stv = vis_.stereo;
    parallel_for(nst_, [&](int j) {
        const int ob = nobs_ + j, o = src_[j], f = tr_.frame[o], nc = st_.ncols(ob);
        double* jc = &J->Jc[2 * static_cast<size_t>(st_.obs_off[ob])];
        double* JX = &J->JX[6 * static_cast<size_t>(ob)];
        std::fill(jc, jc + 2 * nc, 0.0);
        std::fill(JX, JX + 6, 0.0);
        double t = tm_.row_time(g_, f, tr_.v[o], st.td);
        if (rr != 1.0) t += (rr - 1.0) * dtr_[o];
        const M3 R = g_.rotation_s(t, &st.bg);
        const V3 d = point(st, o) - st.P[f];
        const V3 pc = mtv(R, d - rr * off_[o]);
        const V3 Y = stv.R * (st.s * pc) + stv.t;
        if (pc[2] <= 1e-6 || Y[2] <= 1e-6) return;
        // a = e^T D (1x3), D the pinhole derivative at Y; b = a R2; row of d r / d m
        const double z = Y[2];
        const double a[3] = {eu_[j] * stv.fx / z, ev_[j] * stv.fy / z,
                             -(eu_[j] * stv.fx * Y[0] + ev_[j] * stv.fy * Y[1]) / (z * z)};
        double b[3];
        for (int c = 0; c < 3; ++c) b[c] = a[0] * stv.R[c] + a[1] * stv.R[3 + c] + a[2] * stv.R[6 + c];
        // d m_k / d X_c = s R[c][k]
        for (int c = 0; c < 3; ++c) JX[c] = st.s * (b[0] * R[3 * c] + b[1] * R[3 * c + 1] + b[2] * R[3 * c + 2]);
        int k = 0;
        if (f >= 1)
            for (int c = 0; c < 3; ++c) jc[k++] = -JX[c];
        for (int q = 0; q < 4; ++q) {
            V3 bg = st.bg;
            double td = st.td;
            if (q < 3) bg[q] += hs[q]; else td += hs[q];
            jc[k++] = (stereo_residual(st, bg, td, j) - r0[2 * static_cast<size_t>(ob)]) / hs[q];
        }
        const V3 dm_ds = mtv(R, d);
        jc[k++] = b[0] * dm_ds[0] + b[1] * dm_ds[1] + b[2] * dm_ds[2];
        for (int c = 0; c < 3; ++c) jc[k++] = -rr * dtr_[o] / st.s * JX[c];
        if (has_readout() && vis_.readout > 1) {  // m = R^T (s (X - P) - rr s off): as for the wide rows
            const V3& of = off_[o];
            jc[k] = (dtr_[o] * jc[k - 5] - (JX[0] * of[0] + JX[1] * of[1] + JX[2] * of[2])) / vis_.rho_ref;
        }
    }, 64);
    double* je = J->Je.data();
    const V3& pl = st.P[n_ - 1];
    const double nl = std::max(norm(pl), 1e-12);
    for (int c = 0; c < 3; ++c) *je++ = 10.0 * pl[c] / nl;
    for (int c = 0; c < 3; ++c) *je++ = 1.0 / kPriorBg;
    *je++ = 1.0 / kPriorTd;
    if (vi_) {
        const double s3 = std::sqrt(3.0), wi = vis_.w_in;
        for (int k = 0; k + 1 < n_; ++k) {
            const Preint& p = vis_.pre[k];
            const double dt = p.dt, sp = vis_.sig_acc * std::pow(dt, 1.5) / s3, sv = vis_.sig_acc * std::sqrt(dt);
            const V3 dq = st.P[k + 1] - st.P[k];
            for (int c = 0; c < 3; ++c) {
                *je++ = wi * dq[c] / sp;
                *je++ = wi * st.s / sp;
                if (k >= 1) *je++ = -wi * st.s / sp;
                *je++ = -wi * dt / sp;
                *je++ = -wi * 0.5 * dt * dt / sp;
                for (int j = 0; j < 3; ++j) *je++ = wi * p.A[3 * c + j] / sp;
                *je++ = -wi * vis_.dalpha[k][c] / sp;
            }
            for (int c = 0; c < 3; ++c) {
                *je++ = wi / sv;
                *je++ = -wi / sv;
                *je++ = -wi * dt / sv;
                for (int j = 0; j < 3; ++j) *je++ = wi * p.B[3 * c + j] / sv;
                *je++ = -wi * vis_.dbeta[k][c] / sv;
            }
        }
        for (int c = 0; c < 3; ++c) *je++ = wi / vis_.sigma_ba;
        const double gn = std::max(norm(st.g), 1e-9);
        for (int c = 0; c < 3; ++c) *je++ = wi * st.g[c] / gn / vis_.sig_g;
        for (int k = 0; k < n_kin() / 3; ++k) {
            const double dt = vis_.pre[k].dt, sk = vis_.kin_jerk * dt * dt * dt / 12.0;
            for (int c = 0; c < 3; ++c) {
                *je++ = wi * (st.P[k + 1][c] - st.P[k][c]) / sk;
                *je++ = wi * st.s / sk;
                if (k >= 1) *je++ = -wi * st.s / sk;
                *je++ = -wi * 0.5 * dt / sk;
                *je++ = -wi * 0.5 * dt / sk;
            }
        }
        if (has_readout()) *je++ = 1.0 / vis_.sig_rho;
    }
}

// ------------------------------------------------------------------------------------------- triangulation
namespace {

void triangulate(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm, const Tracks& tr,
                 const std::vector<V3>& P, double td, const V3* bg, std::vector<V3>* X, std::vector<double>* err) {
    const std::vector<double> an = tm.anchors(g, td);
    const size_t N = tr.size();
    std::vector<M3> A(tr.n_tracks, zero3());
    std::vector<V3> b(tr.n_tracks, V3{});
    std::vector<M3> Rs(N);
    std::vector<V3> ps(N);
    for (size_t o = 0; o < N; ++o) {
        const int f = tr.frame[o];
        const double t = tm.row_time(g, f, tr.v[o], td);
        Rs[o] = g.rotation_s(t, bg);
        const V3 d = Rs[o] * bearing(K, tr.u[o], tr.v[o]);
        const int k0 = left_anchor(f, t, an);
        double w0, w1;
        lagrange2(an, k0, t, &w0, &w1);
        ps[o] = w0 * P[k0] + w1 * P[k0 + 1];
        const M3 M = eye3() - outer(d, d);
        A[tr.track[o]] += M;
        b[tr.track[o]] += M * ps[o];
    }
    X->assign(tr.n_tracks, V3{});
    for (int t = 0; t < tr.n_tracks; ++t) {
        M3 Ai, At = A[t];
        for (int k = 0; k < 3; ++k) At[4 * k] += 1e-12;
        if (inv3(At, &Ai)) (*X)[t] = Ai * b[t];
    }
    err->resize(N);
    for (size_t o = 0; o < N; ++o) {
        const V3 pc = mtv(Rs[o], (*X)[tr.track[o]] - ps[o]);
        if (pc[2] > 1e-9) {
            const double u = K.fx * pc[0] / pc[2] + K.cx, v = K.fy * pc[1] / pc[2] + K.cy;
            (*err)[o] = std::hypot(u - tr.u[o], v - tr.v[o]);
        } else {
            (*err)[o] = 1e3;
        }
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------- linear init
bool linear_init(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm, const Tracks& tr, double t_d0,
                 std::vector<V3>* P_out, std::vector<V3>* X_out, LinearInitInfo* info_out) {
    const int n = tm.n(), m = tr.n_tracks, N = static_cast<int>(tr.size());
    const int iters = 5;
    const double huber_px = 1.5, reject_px = 8.0;
    if (n < 2 || m < 1 || !tracks_valid(tr, n)) return false;  // CO-14/CO-16
    const std::vector<double> an = tm.anchors(g, t_d0);
    std::vector<V3> d(N);
    std::vector<int> k0(N);
    std::vector<double> w0(N), w1(N);
    for (int o = 0; o < N; ++o) {
        const int f = tr.frame[o];
        const double t = tm.row_time(g, f, tr.v[o], t_d0);
        d[o] = g.rotation_s(t) * bearing(K, tr.u[o], tr.v[o]);
        k0[o] = left_anchor(f, t, an);
        lagrange2(an, k0[o], t, &w0[o], &w1[o]);
    }
    // anchors touched by each track: a contiguous range [lo, hi]
    std::vector<int> lo(m, n), hi(m, -1);
    for (int o = 0; o < N; ++o) {
        lo[tr.track[o]] = std::min(lo[tr.track[o]], k0[o]);
        hi[tr.track[o]] = std::max(hi[tr.track[o]], k0[o] + 1);
    }
    std::vector<double> wobs(N, 1.0);
    double best_score = INFINITY;
    bool have = false;
    const int n3 = 3 * n;
    for (int it = 0; it < iters; ++it) {
        Mat S(n3, n3);
        std::vector<M3> Bt(m, zero3());
        std::vector<std::vector<M3>> H(m);
        for (int t = 0; t < m; ++t)
            if (hi[t] >= lo[t]) H[t].assign(hi[t] - lo[t] + 1, zero3());
        for (int o = 0; o < N; ++o) {
            const double ww = wobs[o] * wobs[o];
            if (ww == 0.0) continue;
            const M3 q = ww * (eye3() - outer(d[o], d[o]));
            const int t = tr.track[o];
            const int a[2] = {k0[o], k0[o] + 1};
            const double wa[2] = {w0[o], w1[o]};
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    const double c = wa[i] * wa[j];
                    for (int r = 0; r < 3; ++r)
                        for (int cc = 0; cc < 3; ++cc) S(3 * a[i] + r, 3 * a[j] + cc) += c * q[3 * r + cc];
                }
                H[t][a[i] - lo[t]] += (-wa[i]) * q;
            }
            Bt[t] += q;
        }
        double scale = 1e-300;
        for (int t = 0; t < m; ++t) scale = std::max(scale, trace(Bt[t]));
        std::vector<M3> Bi(m, zero3());
        for (int t = 0; t < m; ++t) {
            M3 Bd = Bt[t];
            for (int k = 0; k < 3; ++k) Bd[4 * k] += 1e-9 * scale;
            inv3(Bd, &Bi[t]);
        }
        // Point elimination. Every entry of S takes one term per track, tracks ascending; the rows go to fixed
        // blocks of frames processed in parallel, each block walking the tracks in that order (same bits as the
        // serial loop, any thread count).
        std::vector<std::vector<M3>> G(m);
        parallel_for(m, [&](int t) {
            const int L = static_cast<int>(H[t].size());
            G[t].resize(L);
            for (int a = 0; a < L; ++a) G[t][a] = H[t][a] * Bi[t];
        }, 16);
        constexpr int kFrames = 8;
        parallel_for((n + kFrames - 1) / kFrames, [&](int blk) {
            const int f0 = blk * kFrames, f1 = std::min(n, f0 + kFrames);
            for (int t = 0; t < m; ++t) {
                if (hi[t] < f0 || lo[t] >= f1) continue;
                const int L = static_cast<int>(H[t].size());
                for (int a = std::max(lo[t], f0) - lo[t]; a <= std::min(hi[t], f1 - 1) - lo[t]; ++a)
                    for (int b = 0; b < L; ++b) {
                        const M3 Q = G[t][a] * transpose(H[t][b]);
                        const int ra = 3 * (lo[t] + a), rb = 3 * (lo[t] + b);
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c) S(ra + r, rb + c) -= Q[3 * r + c];
                    }
            }
        });
        double tr_s = 0;
        for (int i = 0; i < n3; ++i) tr_s += S(i, i);
        const double lift = (tr_s + 1.0) / n;
        for (int i = 0; i < n3; ++i)
            for (int j = 0; j < i; ++j) {
                const double v = 0.5 * (S(i, j) + S(j, i));
                S(i, j) = S(j, i) = v;
            }
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b)
                for (int k = 0; k < 3; ++k) S(3 * a + k, 3 * b + k) += lift;
        std::vector<double> ev;
        Mat V;
        if (!smallest_eigs(S, 2, &ev, &V)) return have;
        std::vector<V3> P(n), X(m, V3{});
        for (int a = 0; a < n; ++a) P[a] = v3(V(3 * a, 0), V(3 * a + 1, 0), V(3 * a + 2, 0));
        for (int t = 0; t < m; ++t) {
            V3 acc{};
            for (size_t a = 0; a < H[t].size(); ++a) acc += mtv(H[t][a], P[lo[t] + static_cast<int>(a)]);
            X[t] = -1.0 * (Bi[t] * acc);
        }
        const V3 p0 = P[0];
        for (auto& p : P) p -= p0;
        for (auto& x : X) x -= p0;
        std::vector<double> depth(N), dsel;
        for (int o = 0; o < N; ++o) {
            const V3 pt = w0[o] * P[k0[o]] + w1[o] * P[k0[o] + 1];
            depth[o] = dot(d[o], X[tr.track[o]] - pt);
            if (wobs[o] > 0) dsel.push_back(depth[o]);
        }
        if (dsel.empty()) break;
        double med = median(dsel);
        if (med < 0) {
            for (auto& p : P) p = -1.0 * p;
            for (auto& x : X) x = -1.0 * x;
            for (auto& v : depth) v = -v;
            med = -med;
        }
        if (med == 0) break;  // CO-14: s = 1/0 -> inf positions
        const double s = 1.0 / med;
        for (auto& p : P) p = s * p;
        for (auto& v : depth) v *= s;
        std::vector<double> err;
        triangulate(K, g, tm, tr, P, t_d0, nullptr, &X, &err);
        double score = 0;
        int pos = 0;
        for (int o = 0; o < N; ++o) {
            const double e = std::min(err[o], reject_px);
            score += e * e;
            pos += depth[o] > 0;
        }
        score /= N;
        if (!have || score < best_score) {
            best_score = score;
            have = true;
            *P_out = P;
            *X_out = X;
            if (info_out) {
                info_out->eig_ratio = ev[1] / std::max(ev[0], 1e-300);
                info_out->positive_depth = static_cast<double>(pos) / N;
                info_out->median_err_px = median(err);
                info_out->iterations = it + 1;
            }
        }
        for (int o = 0; o < N; ++o) {
            const double hub = std::min(1.0, huber_px / std::max(err[o], 1e-9));
            wobs[o] = (err[o] < reject_px && depth[o] > 0) ? std::sqrt(hub) : 0.0;
        }
    }
    return have;
}

// ------------------------------------------------------------------------------------------- bundle adjustment
namespace {

void errors(const RsProblem& prob, const std::vector<double>& x, std::vector<double>* err, std::vector<double>* z,
            const Tracks& tr) {
    const RsProblem::State st = prob.unpack(x);
    const std::vector<double> an = prob.vi() ? std::vector<double>() : prob.anchors(st.td);
    err->resize(tr.size());
    z->resize(tr.size());
    for (int o = 0; o < static_cast<int>(tr.size()); ++o) {
        double u, v;
        prob.project(st, an, o, &u, &v, &(*z)[o]);
        (*err)[o] = std::hypot(u - tr.u[o], v - tr.v[o]);
    }
}

}  // namespace

SfmResult bundle_adjust(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm, const Tracks& tr0,
                        const std::vector<V3>& P0, const std::vector<V3>& X0, double t_d0, const BaOptions& opt,
                        const std::atomic<bool>* cancel) {
    const int n = tm.n();
    SfmResult res;
    // CO-14: n == 0 made norm(P0[n-1]) OOB; mismatched P0/X0 sizes and invalid
    // tracks made the solver index out of bounds. Return an empty result.
    if (n < 2 || !tracks_valid(tr0, n) || static_cast<int>(P0.size()) != n ||
        static_cast<int>(X0.size()) != tr0.n_tracks)
        return res;
    res.tracks = tr0;
    Tracks& tr = res.tracks;
    std::vector<double> x;
    for (int f = 1; f < n; ++f) x.insert(x.end(), P0[f].begin(), P0[f].end());
    for (const auto& p : X0) x.insert(x.end(), p.begin(), p.end());
    x.insert(x.end(), {opt.b_g0[0], opt.b_g0[1], opt.b_g0[2], t_d0});
    const double scale_ref = norm(P0[n - 1]);
    std::string info = "{";
    std::vector<double> err, z;
    std::vector<char> inl;
    const int R = static_cast<int>(opt.reject_k.size());
    for (int rnd = 0; rnd <= R; ++rnd) {
        RsProblem prob(K, g, tm, tr, scale_ref, nullptr, static_cast<int>(opt.keyframe.size()) == n ? &opt.keyframe : nullptr);
        const lm::Info lmi = lm::levenberg_marquardt(prob, &x, opt.huber_px, opt.max_iter, cancel);
        errors(prob, x, &err, &z, tr);
        const size_t N = tr.size();
        inl.assign(N, 0);
        size_t ninl = 0;
        for (size_t o = 0; o < N; ++o) ninl += (inl[o] = err[o] < opt.outlier_px && z[o] > 0);
        char buf[256];
        std::snprintf(buf, sizeof buf, "%s\"round%d\": {\"iterations\": %d, \"cost\": %s, \"lambda\": %s, \"inliers\": %s, \"tracks\": %d",
                      rnd ? ", " : "", rnd, lmi.iterations, json_num(lmi.cost).c_str(), json_num(lmi.lambda).c_str(),
                      json_num(N ? static_cast<double>(ninl) / N : 0.0).c_str(), tr.n_tracks);
        info += buf;
        const RsProblem::State st = prob.unpack(x);
        if (rnd == R || lmi.cancelled) {
            info += "}";
            res.positions = st.P;
            res.points.resize(tr.n_tracks);
            for (int t = 0; t < tr.n_tracks; ++t) res.points[t] = v3(st.X[3 * t], st.X[3 * t + 1], st.X[3 * t + 2]);
            res.b_g = st.bg;
            res.t_d = st.td;
            break;
        }
        std::vector<double> ez;
        for (size_t o = 0; o < N; ++o)
            if (z[o] > 0) ez.push_back(err[o]);
        const double sigma = ez.empty() ? opt.outlier_px : median(ez) / 1.1774;
        std::vector<char> good(N);
        std::vector<double> nb(tr.n_tracks, 0.0), no(tr.n_tracks, 0.0);
        for (size_t o = 0; o < N; ++o) {
            const bool bad = err[o] >= opt.reject_k[rnd] * sigma || z[o] <= 0;
            good[o] = !bad;
            no[tr.track[o]] += 1;
            nb[tr.track[o]] += bad;
        }
        const Tracks tr_in = tr.select_obs(good);
        const std::vector<int> len = tr_in.lengths();
        std::vector<char> keep(tr.n_tracks);
        int kept = 0;
        for (int t = 0; t < tr.n_tracks; ++t) {
            keep[t] = nb[t] / std::max(no[t], 1.0) <= opt.track_frac && len[t] >= 3;
            kept += keep[t];
        }
        std::snprintf(buf, sizeof buf, ", \"sigma_px\": %s, \"threshold_px\": %s, \"tracks_dropped\": %d}",
                      json_num(sigma).c_str(), json_num(opt.reject_k[rnd] * sigma).c_str(), tr.n_tracks - kept);
        info += buf;
        std::vector<double> xn;
        for (int f = 1; f < n; ++f) xn.insert(xn.end(), st.P[f].begin(), st.P[f].end());
        for (int t = 0; t < tr.n_tracks; ++t)
            if (keep[t]) xn.insert(xn.end(), st.X + 3 * t, st.X + 3 * t + 3);
        xn.insert(xn.end(), {st.bg[0], st.bg[1], st.bg[2], st.td});
        tr = tr_in.keep(keep);
        x.swap(xn);
    }
    info += ", \"intra_frame\": \"lagrange2\"}";
    res.info_json = info;
    double ss = 0;
    size_t ni = 0;
    for (size_t o = 0; o < inl.size(); ++o)
        if (inl[o]) {
            ss += err[o] * err[o];
            ++ni;
        }
    res.rms_px = ni ? std::sqrt(ss / ni) : NAN;
    res.inlier_ratio = inl.empty() ? 0.0 : static_cast<double>(ni) / inl.size();
    return res;
}

// ------------------------------------------------------------------------------------------- covariance
std::vector<M3> position_covariance(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm,
                                    const SfmResult& sfm, double outlier_px) {
    const Tracks& tr = sfm.tracks;
    const int n = static_cast<int>(sfm.positions.size());
    if (n < 2 || n != tm.n() || !tracks_valid(tr, tm.n()) || static_cast<int>(sfm.points.size()) != tr.n_tracks ||
        !(sfm.rms_px > 0))
        return std::vector<M3>(std::max(n, 0), zero3());  // CO-14: rms == 0 -> inv_r2 inf
    const std::vector<double> an = tm.anchors(g, sfm.t_d);
    std::vector<int> first(3 * n);
    for (int i = 0; i < 3 * n; ++i) first[i] = std::max(0, 3 * (i / 3 - 1));  // blocks (k, k+1) coupled
    Skyline I;
    I.init(first);
    I.zero();
    const double inv_r2 = 1.0 / (sfm.rms_px * sfm.rms_px);
    for (size_t o = 0; o < tr.size(); ++o) {
        const int f = tr.frame[o];
        const double t = tm.row_time(g, f, tr.v[o], sfm.t_d);
        const int k0 = left_anchor(f, t, an);
        double w[2];
        lagrange2(an, k0, t, &w[0], &w[1]);
        const V3 p = w[0] * sfm.positions[k0] + w[1] * sfm.positions[k0 + 1];
        const M3 R = g.rotation_s(t, &sfm.b_g);
        const V3 pc = mtv(R, sfm.points[tr.track[o]] - p);
        if (!(pc[2] > 1e-9)) continue;
        const double u = K.fx * pc[0] / pc[2] + K.cx, v = K.fy * pc[1] / pc[2] + K.cy;
        if (!(std::hypot(u - tr.u[o], v - tr.v[o]) < outlier_px)) continue;
        double J[6];
        proj_jac(K, pc, R, J);  // sign irrelevant for J^T J
        M3 JtJ;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) JtJ[3 * i + j] = (J[i] * J[j] + J[3 + i] * J[3 + j]) * inv_r2;
        const int a[2] = {k0, k0 + 1};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                const double c = w[i] * w[j];
                for (int r = 0; r < 3; ++r)
                    for (int cc = 0; cc < 3; ++cc)
                        if (3 * a[i] + r >= 3 * a[j] + cc) I.add(3 * a[i] + r, 3 * a[j] + cc, c * JtJ[3 * r + cc]);
            }
    }
    double dmax = 0;
    for (int i = 0; i < 3 * n; ++i) dmax = std::max(dmax, I.diag(i));
    Skyline F = I;
    if (!F.factor()) {
        F = I;
        for (int i = 0; i < 3 * n; ++i) F.diag(i) += 1e-9 * dmax;
        if (!F.factor()) return std::vector<M3>(n, zero3());
    }
    std::vector<M3> cov(n);
    std::vector<double> e(3 * n);
    for (int f = 0; f < n; ++f)
        for (int c = 0; c < 3; ++c) {
            std::fill(e.begin(), e.end(), 0.0);
            e[3 * f + c] = 1.0;
            F.solve(e.data());
            for (int r = 0; r < 3; ++r) cov[f][3 * r + c] = e[3 * f + r];
        }
    return cov;
}

}  // namespace holoscan_core
