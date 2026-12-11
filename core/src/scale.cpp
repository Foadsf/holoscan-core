// holoscan-core: metric scale, gravity and accelerometer bias (errors-in-variables with variance-component
// estimation), intra-frame accelerometer motion and gravity alignment. Port of python/holoscan_core/scale.py.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>

#include "checked.hpp"
#include "rs_problem.hpp"

namespace holoscan_core {

namespace {

// Rows of a sparse least-squares problem, solved through skyline normal equations.
struct Rows {
    std::vector<int> off{0}, col;
    std::vector<double> val, r;
    void add(std::initializer_list<int> c, std::initializer_list<double> v, double rr) {
        col.insert(col.end(), c);
        val.insert(val.end(), v);
        off.push_back(static_cast<int>(col.size()));
        r.push_back(rr);
    }
    void add(const int* c, const double* v, int k, double rr) {
        col.insert(col.end(), c, c + k);
        val.insert(val.end(), v, v + k);
        off.push_back(static_cast<int>(col.size()));
        r.push_back(rr);
    }
    size_t size() const { return r.size(); }
};

// N = J^T J (skyline, ordering perm) and g = J^T r (skyline order).
void normal(const Rows& R, const std::vector<int>& perm, Skyline* N, std::vector<double>* g) {
    const int nz = static_cast<int>(perm.size());
    ProfileBuilder pb(nz);
    std::vector<int> grp;
    for (size_t i = 0; i < R.size(); ++i) {
        grp.clear();
        for (int k = R.off[i]; k < R.off[i + 1]; ++k) grp.push_back(perm[R.col[k]]);
        pb.group(grp);
    }
    N->init(pb.first());
    N->zero();
    g->assign(nz, 0.0);
    for (size_t i = 0; i < R.size(); ++i)
        for (int a = R.off[i]; a < R.off[i + 1]; ++a) {
            const int ia = perm[R.col[a]];
            (*g)[ia] += R.val[a] * R.r[i];
            for (int b = R.off[i]; b < R.off[i + 1]; ++b) {
                const int ib = perm[R.col[b]];
                if (ib <= ia) N->add(ia, ib, R.val[a] * R.val[b]);
            }
        }
}

// Errors-in-variables system for y = [s, v (3n), g (3), b_a (3)], P exact (scale._ev_rows).
std::vector<double> ev_solve(const std::vector<V3>& P, const std::vector<Preint>& pre, double sig_acc, double sigma_ba) {
    const int n = static_cast<int>(P.size());
    const int ny = 1 + 3 * n + 6, iv = 1, ig = 1 + 3 * n, ib = 4 + 3 * n;
    Rows R;
    const double s3 = std::sqrt(3.0);
    for (int i = 0; i + 1 < n; ++i) {
        const Preint& p = pre[i];
        const double dt = p.dt;
        if (!(dt > 0) || !std::isfinite(dt)) continue;  // CO-11: non-positive dt -> NaN/inf rows
        const double sp = sig_acc * std::pow(dt, 1.5) / s3, sv = sig_acc * std::sqrt(dt);
        for (int c = 0; c < 3; ++c) {
            const int cols[8] = {0, iv + 3 * i + c, ig + c, ib, ib + 1, ib + 2};
            const double vals[8] = {(P[i + 1][c] - P[i][c]) / sp, -dt / sp, -0.5 * dt * dt / sp, p.A[3 * c] / sp,
                                    p.A[3 * c + 1] / sp, p.A[3 * c + 2] / sp};
            R.add(cols, vals, 6, p.alpha[c] / sp);  // A y = b; stored as residual rows A y - b
        }
        for (int c = 0; c < 3; ++c) {
            const int cols[8] = {iv + 3 * (i + 1) + c, iv + 3 * i + c, ig + c, ib, ib + 1, ib + 2};
            const double vals[8] = {1.0 / sv, -1.0 / sv, -dt / sv, p.B[3 * c] / sv, p.B[3 * c + 1] / sv,
                                    p.B[3 * c + 2] / sv};
            R.add(cols, vals, 6, p.beta[c] / sv);
        }
    }
    for (int c = 0; c < 3; ++c) R.add({ib + c}, {1.0 / sigma_ba}, 0.0);
    std::vector<int> perm(ny);
    for (int f = 0; f < n; ++f)
        for (int c = 0; c < 3; ++c) perm[iv + 3 * f + c] = 3 * f + c;
    perm[0] = 3 * n;
    for (int c = 0; c < 6; ++c) perm[ig + c] = 3 * n + 1 + c;
    Skyline N;
    std::vector<double> g;
    normal(R, perm, &N, &g);  // g = A^T b
    std::vector<double> y(ny, 0.0);
    if (!N.factor()) return y;
    N.solve(g.data());
    for (int i = 0; i < ny; ++i) y[i] = g[perm[i]];
    return y;
}

// scale._Bilinear: z = [s, q (3n), v (3n), g (3), b_a (3)].
struct Bilinear {
    const std::vector<V3>& P;
    const std::vector<Preint>& pre;
    std::vector<M3> W;
    double sba, sg = 0.01;
    int n, iq, iv, ig, ib, nz, m_vis;
    std::vector<int> perm;
    Bilinear(const std::vector<V3>& P_, const std::vector<Preint>& pre_, std::vector<M3> W_, double sba_)
        : P(P_), pre(pre_), W(std::move(W_)), sba(sba_), n(static_cast<int>(P_.size())) {
        iq = 1;
        iv = 1 + 3 * n;
        ig = 1 + 6 * n;
        ib = 4 + 6 * n;
        nz = 7 + 6 * n;
        m_vis = 3 * n;
        perm.resize(nz);
        for (int f = 0; f < n; ++f)
            for (int c = 0; c < 3; ++c) {
                perm[iq + 3 * f + c] = 6 * f + c;
                perm[iv + 3 * f + c] = 6 * f + 3 + c;
            }
        perm[0] = 6 * n;
        for (int c = 0; c < 6; ++c) perm[ig + c] = 6 * n + 1 + c;
    }
    void linearise(const std::vector<double>& z, double sig_acc, Rows* R) const {
        *R = Rows();
        const double s = z[0], s3 = std::sqrt(3.0);
        auto q = [&](int f) { return v3(z[iq + 3 * f], z[iq + 3 * f + 1], z[iq + 3 * f + 2]); };
        auto vv = [&](int f) { return v3(z[iv + 3 * f], z[iv + 3 * f + 1], z[iv + 3 * f + 2]); };
        const V3 g = v3(z[ig], z[ig + 1], z[ig + 2]), ba = v3(z[ib], z[ib + 1], z[ib + 2]);
        for (int i = 0; i < n; ++i) {
            const V3 e = W[i] * (P[i] - q(i));
            for (int c = 0; c < 3; ++c) {
                const int cols[3] = {iq + 3 * i, iq + 3 * i + 1, iq + 3 * i + 2};
                const double vals[3] = {-W[i][3 * c], -W[i][3 * c + 1], -W[i][3 * c + 2]};
                R->add(cols, vals, 3, e[c]);
            }
        }
        for (int k = 0; k + 1 < n; ++k) {
            const Preint& p = pre[k];
            const double dt = p.dt;
            if (!(dt > 0) || !std::isfinite(dt)) continue;  // CO-11
            const double sp = sig_acc * std::pow(dt, 1.5) / s3, sv = sig_acc * std::sqrt(dt);
            const V3 dq = q(k + 1) - q(k);
            const V3 rp = s * dq - dt * vv(k) - (0.5 * dt * dt) * g - p.alpha + p.A * ba;
            const V3 rv = vv(k + 1) - vv(k) - dt * g - p.beta + p.B * ba;
            for (int c = 0; c < 3; ++c) {
                const int cols[9] = {0, iq + 3 * (k + 1) + c, iq + 3 * k + c, iv + 3 * k + c, ig + c, ib, ib + 1, ib + 2};
                const double vals[9] = {dq[c] / sp, s / sp, -s / sp, -dt / sp, -0.5 * dt * dt / sp,
                                        p.A[3 * c] / sp, p.A[3 * c + 1] / sp, p.A[3 * c + 2] / sp};
                R->add(cols, vals, 8, rp[c] / sp);
            }
            for (int c = 0; c < 3; ++c) {
                const int cols[6] = {iv + 3 * (k + 1) + c, iv + 3 * k + c, ig + c, ib, ib + 1, ib + 2};
                const double vals[6] = {1.0 / sv, -1.0 / sv, -dt / sv, p.B[3 * c] / sv, p.B[3 * c + 1] / sv,
                                        p.B[3 * c + 2] / sv};
                R->add(cols, vals, 6, rv[c] / sv);
            }
        }
        for (int c = 0; c < 3; ++c) R->add({ib + c}, {1.0 / sba}, ba[c] / sba);
        const double gn = std::max(norm(g), 1e-9);
        R->add({ig, ig + 1, ig + 2}, {g[0] / gn / sg, g[1] / gn / sg, g[2] / gn / sg}, (gn - kGravity) / sg);
    }
};

std::vector<M3> whitening(const std::vector<M3>& cov) {
    std::vector<M3> W(cov.size());
    for (size_t i = 0; i < cov.size(); ++i) {
        V3 lam;
        M3 U;
        eig3_sym(cov[i], &lam, &U);
        const double lmax = std::max(std::max(lam[0], std::max(lam[1], lam[2])), 1e-300);
        for (int j = 0; j < 3; ++j) {
            const double l = std::max(lam[j], 1e-12 * lmax);
            for (int k = 0; k < 3; ++k) W[i][3 * j + k] = U[3 * k + j] / std::sqrt(l);  // Lambda^-1/2 U^T
        }
    }
    return W;
}

double solve_entry(Skyline& F, int nz, int i) {  // (N^-1)_{ii}, F factored
    std::vector<double> e(nz, 0.0);
    e[i] = 1.0;
    F.solve(e.data());
    return e[i];
}

}  // namespace

ScaleResult estimate_scale(const std::vector<V3>& P, const std::vector<int64_t>& anchor_ns, const GyroIntegrator& g,
                           const std::vector<int64_t>& t_acc, const std::vector<V3>& acc, const V3& b_g,
                           const std::vector<M3>* cov_p, double sig_acc, int iters, double sigma_ba) {
    if (!(sig_acc > 0) || !std::isfinite(sig_acc)) {
        sig_acc = accel_noise_density(t_acc, acc);
        if (!std::isfinite(sig_acc) || sig_acc <= 0) sig_acc = 0.01;
    }
    const double sig_acc0 = 0.05;
    const int n = static_cast<int>(P.size());
    if (n < 2 || static_cast<int>(anchor_ns.size()) != n) return ScaleResult{};  // CO-11: n == 0 -> pre(-1) huge alloc
    // CO-11: anchors must be strictly increasing and finite, else preintegrate
    // intervals have dt <= 0 and the scale solve is NaN.
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(static_cast<double>(anchor_ns[i]))) return ScaleResult{};
    for (int i = 1; i < n; ++i)
        if (anchor_ns[i] <= anchor_ns[i - 1]) return ScaleResult{};
    std::vector<Preint> pre(n - 1);
    for (int i = 0; i + 1 < n; ++i) pre[i] = preintegrate(g, t_acc, acc, anchor_ns[i], anchor_ns[i + 1], b_g);
    const std::vector<double> y = ev_solve(P, pre, sig_acc0, sigma_ba);
    const double s_lin = y[0];
    const V3 g_lin = v3(y[1 + 3 * n], y[2 + 3 * n], y[3 + 3 * n]);
    const bool vce = cov_p != nullptr;
    std::vector<M3> cov;
    if (vce) {
        cov = *cov_p;
    } else {
        std::vector<double> dn;
        for (int i = 0; i + 1 < n; ++i) dn.push_back(norm(P[i + 1] - P[i]));
        const double sig = 1e-9 * std::max(median(dn), 1e-12);
        cov.assign(n, (sig * sig) * eye3());
    }
    const std::vector<M3> W0 = whitening(cov);
    double k_vis = 1.0;
    const V3 gd = (1.0 / std::max(norm(g_lin), 1e-9)) * g_lin;
    std::vector<double> z(7 + 6 * n);
    z[0] = s_lin > 0 ? s_lin : 1.0;
    for (int f = 0; f < n; ++f)
        for (int c = 0; c < 3; ++c) {
            z[1 + 3 * f + c] = P[f][c];
            z[1 + 3 * n + 3 * f + c] = y[1 + 3 * f + c];
        }
    for (int c = 0; c < 3; ++c) {
        z[1 + 6 * n + c] = kGravity * gd[c];
        z[4 + 6 * n + c] = y[4 + 3 * n + c];
    }
    std::vector<M3> W = W0;
    Rows R;
    Skyline N;
    std::vector<double> gv;
    for (int outer = 0; outer < std::max(iters, 1); ++outer) {
        W = W0;
        for (auto& w : W) w = (1.0 / std::sqrt(k_vis)) * w;
        Bilinear prob(P, pre, W, sigma_ba);
        for (int gn = 0; gn < 20; ++gn) {
            prob.linearise(z, sig_acc, &R);
            normal(R, prob.perm, &N, &gv);
            if (!N.factor()) break;
            N.solve(gv.data());
            double dmax = 0, zmax = 0;
            const double dz0 = -gv[prob.perm[0]];
            for (int i = 0; i < prob.nz; ++i) {
                const double dz = -gv[prob.perm[i]];
                z[i] += dz;
                dmax = std::max(dmax, std::fabs(dz));
                zmax = std::max(zmax, std::fabs(z[i]));
            }
            if (std::fabs(dz0) < 1e-7 * std::fabs(z[0]) && dmax < 1e-9 * (1.0 + zmax)) break;
        }
        if (!vce) break;
        prob.linearise(z, sig_acc, &R);
        normal(R, prob.perm, &N, &gv);
        double vv = 0;
        for (int i = 0; i < prob.m_vis; ++i) vv += R.r[i] * R.r[i];
        double red;
        if (prob.nz <= 4000 && N.factor()) {
            // m_vis - tr(N^-1 J_vis^T J_vis); J_vis of frame i is -W_i on q_i
            double tr = 0;
            std::vector<double> e(prob.nz);
            for (int i = 0; i < n; ++i) {
                M3 Ni;
                for (int c = 0; c < 3; ++c) {
                    std::fill(e.begin(), e.end(), 0.0);
                    e[prob.perm[prob.iq + 3 * i + c]] = 1.0;
                    N.solve(e.data());
                    for (int r = 0; r < 3; ++r) Ni[3 * r + c] = e[prob.perm[prob.iq + 3 * i + r]];
                }
                tr += trace(W[i] * Ni * transpose(W[i]));
            }
            red = prob.m_vis - tr;
        } else {
            red = prob.m_vis * static_cast<double>(R.size() - prob.nz) / R.size();
        }
        const double f = vv / std::max(red, 1.0);
        k_vis = std::max(k_vis * f, 1e-6);
        if (std::fabs(f - 1.0) < 0.02 || k_vis <= 1e-6) break;
    }
    Bilinear prob(P, pre, W, sigma_ba);
    ScaleResult out;
    out.s = z[0];
    out.g_w = v3(z[prob.ig], z[prob.ig + 1], z[prob.ig + 2]);
    out.b_a = v3(z[prob.ib], z[prob.ib + 1], z[prob.ib + 2]);
    out.v.resize(n);
    double rr = 0;
    std::vector<double> sv;
    for (int f = 0; f < n; ++f) {
        out.v[f] = v3(z[prob.iv + 3 * f], z[prob.iv + 3 * f + 1], z[prob.iv + 3 * f + 2]);
        const V3 dq = P[f] - v3(z[prob.iq + 3 * f], z[prob.iq + 3 * f + 1], z[prob.iq + 3 * f + 2]);
        rr += dot(dq, dq);
        M3 C;
        if (!inv3(transpose(W[f]) * W[f], &C)) C = zero3();
        sv.push_back(std::sqrt(std::max(trace(C), 0.0) / 3.0));
    }
    out.residual_rms_m = std::fabs(out.s) * std::sqrt(rr / n);
    out.linear_s = s_lin;
    out.g_norm_linear = norm(g_lin);
    out.sigma_vis_m = std::fabs(out.s) * median(sv);
    out.sigma_acc = sig_acc;
    prob.linearise(z, sig_acc, &R);
    normal(R, prob.perm, &N, &gv);
    out.sigma_s = N.factor() ? std::sqrt(std::max(solve_entry(N, prob.nz, prob.perm[0]), 0.0)) : NAN;
    return out;
}

// ------------------------------------------------------------------------------------------- intra-frame motion
IntraFrameMotion::IntraFrameMotion(double s_, const std::vector<V3>& v_, const V3& g_w, const V3& b_a,
                                   const FrameTiming& tm, const GyroIntegrator& g, const std::vector<int64_t>& t_acc,
                                   const std::vector<V3>& acc, const V3& b_g, double t_d)
    : s(s_), v(v_), tm_(&tm), g_(&g) {
    const std::vector<double> an = tm.anchors(g, t_d);
    // CO-11: empty anchors -> an[0]/an.back() UB; non-monotonic anchors -> hi < lo
    // and the negative span wraps to a ~2^64 allocation. Leave the object invalid.
    if (an.empty()) return;
    for (size_t i = 0; i < an.size(); ++i)
        if (!std::isfinite(an[i])) return;
    for (size_t i = 1; i < an.size(); ++i)
        if (an[i] <= an[i - 1]) return;
    const double lo = std::min(an[0], tm.row_time(g, 0, 0.0, t_d)) - 0.01;
    double skew = 0;
    for (double k : tm.skew_s) skew = std::max(skew, k);
    const double hi = an.back() + skew + 0.01;
    const double span = hi - lo;
    if (!(span > 0) || span > 3600.0) return;  // at most one hour of 1 kHz samples
    const size_t N = static_cast<size_t>(std::ceil(span * 1000.0));
    tg_.resize(N);
    for (size_t i = 0; i < N; ++i) tg_[i] = lo + static_cast<double>(i) / 1000.0;
    std::vector<V3> a(N);
    for (size_t i = 0; i < N; ++i) {
        const M3 R = g.rotation_s(tg_[i], &b_g);
        const double tn = static_cast<double>(g.t0_ns + llround_clamped(tg_[i] * 1e9));  // CO-12
        a[i] = R * (interp3(t_acc, acc, tn) - b_a) + g_w;
    }
    V_.assign(N, V3{});
    X_.assign(N, V3{});
    for (size_t i = 1; i < N; ++i) {
        const double h = tg_[i] - tg_[i - 1];
        V_[i] = V_[i - 1] + (0.5 * h) * (a[i] + a[i - 1]);
        X_[i] = X_[i - 1] + (0.5 * h) * (V_[i] + V_[i - 1]);
    }
}

V3 IntraFrameMotion::interp(const std::vector<V3>& Y, double t) const {
    const size_t n = tg_.size();
    if (n == 0 || Y.empty()) return V3{};  // CO-11: invalid (empty-grid) object
    if (t <= tg_[0]) return Y[0];
    if (t >= tg_[n - 1]) return Y[n - 1];
    const size_t i = static_cast<size_t>(std::upper_bound(tg_.begin(), tg_.end(), t) - tg_.begin()) - 1;
    const double f = (t - tg_[i]) / (tg_[i + 1] - tg_[i]);
    return Y[i] + f * (Y[i + 1] - Y[i]);
}

V3 IntraFrameMotion::D(const V3& vk, double tk, double t) const {
    return (t - tk) * (vk - interp(V_, tk)) + interp(X_, t) - interp(X_, tk);
}

V3 IntraFrameMotion::metric(int frame, double row, double t_d) const {
    if (!valid() || !tm_ || !g_) return V3{};  // CO-11
    const double t = tm_->row_time(*g_, frame, row, t_d);
    const double tf = tm_->anchor(*g_, frame, t_d);
    const int k = t >= tf ? frame : std::max(frame - 1, 0);
    const double tk = tm_->anchor(*g_, k, t_d);
    return D(v[k], tk, t) - D(v[k], tk, tf);
}

M3 gravity_alignment(const V3& g_w) {
    if (!(norm(g_w) > 0)) return eye3();  // CO-11: zero gravity -> division by zero, NaN matrix
    const V3 a = (1.0 / norm(g_w)) * g_w;
    const V3 b = v3(0, 0, -1);
    const V3 v = cross(a, b);
    const double c = dot(a, b);
    if (norm(v) < 1e-12) return c > 0 ? eye3() : M3{{1, 0, 0, 0, -1, 0, 0, 0, -1}};
    const M3 K = hat(v);
    return eye3() + K + (1.0 / (1.0 + c)) * (K * K);
}

}  // namespace holoscan_core
