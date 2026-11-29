// holoscan-core: tightly coupled visual-inertial bundle adjustment. Port of python/holoscan_core/viba.py.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

#include "holoscan_core/json.hpp"
#include "rs_problem.hpp"

namespace holoscan_core {

namespace {

void preintegrated(const GyroIntegrator& g, const FrameTiming& tm, const std::vector<int64_t>& t_acc,
                   const std::vector<V3>& acc, const V3& b_g, double t_d, std::vector<Preint>* pre,
                   std::vector<V3>* dal, std::vector<V3>* dbe, double h = 1e-4) {
    const int n = tm.n();
    auto at = [&](double td, std::vector<int64_t>* a, std::vector<Preint>* p) {
        a->resize(n);
        for (int f = 0; f < n; ++f) (*a)[f] = g.t0_ns + static_cast<int64_t>(std::llround(tm.anchor(g, f, td) * 1e9));
        p->resize(n - 1);
        for (int i = 0; i + 1 < n; ++i) (*p)[i] = preintegrate(g, t_acc, acc, (*a)[i], (*a)[i + 1], b_g);
    };
    std::vector<int64_t> a0, a1;
    std::vector<Preint> ph;
    at(t_d, &a0, pre);
    at(t_d + h, &a1, &ph);
    double dh = 0;
    for (int f = 0; f < n; ++f) dh += static_cast<double>(a1[f] - a0[f]);
    dh = dh / n * 1e-9;
    dal->resize(n - 1);
    dbe->resize(n - 1);
    for (int i = 0; i + 1 < n; ++i) {
        (*dal)[i] = (1.0 / dh) * (ph[i].alpha - (*pre)[i].alpha);
        (*dbe)[i] = (1.0 / dh) * (ph[i].beta - (*pre)[i].beta);
    }
}

}  // namespace

bool vi_bundle_adjust(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm,
                      const std::vector<int64_t>& t_acc, const std::vector<V3>& acc, SfmResult* sfm, ScaleResult* sc,
                      IntraFrameMotion* intra, const ViBaOptions& opt,
                      const std::function<void(const std::string&)>& log, const std::atomic<bool>* cancel) {
    double sig_acc = accel_noise_density(t_acc, acc);
    if (!std::isfinite(sig_acc) || sig_acc <= 0) sig_acc = 0.01;
    std::vector<V3> P = sfm->positions, X = sfm->points, v = sc->v;
    V3 bg = sfm->b_g, gw = sc->g_w, ba = sc->b_a;
    double td = sfm->t_d, s = sc->s, rms = sfm->rms_px;
    const int n = static_cast<int>(P.size());
    // Tracks live as long as the problem that references them.
    std::vector<std::unique_ptr<Tracks>> trs;
    trs.emplace_back(new Tracks(sfm->tracks));
    std::unique_ptr<RsProblem> prob;
    std::vector<double> x, err, z;
    std::vector<char> inl;
    std::string hist = "[";
    for (int it = 0; it < opt.outer; ++it) {
        const Tracks& tr = *trs.back();
        IntraFrameMotion off(s, v, gw, ba, tm, g, t_acc, acc, bg, td);
        ViSetup vs;
        vs.intra = &off;
        vs.td_ref = td;
        preintegrated(g, tm, t_acc, acc, bg, td, &vs.pre, &vs.dalpha, &vs.dbeta);
        vs.sig_acc = sig_acc;
        vs.w_in = rms;
        vs.sigma_ba = opt.sigma_ba;
        prob.reset(new RsProblem(K, g, tm, tr, norm(P[n - 1]), &vs));
        x.clear();
        for (int f = 1; f < n; ++f) x.insert(x.end(), P[f].begin(), P[f].end());
        for (const auto& p : X) x.insert(x.end(), p.begin(), p.end());
        x.insert(x.end(), {bg[0], bg[1], bg[2], td, s});
        for (const auto& vk : v) x.insert(x.end(), vk.begin(), vk.end());
        x.insert(x.end(), {gw[0], gw[1], gw[2], ba[0], ba[1], ba[2]});
        const lm::Info lmi = lm::levenberg_marquardt(*prob, &x, opt.huber_px, opt.max_iter, cancel);
        if (lmi.cancelled) return false;
        RsProblem::State st = prob->unpack(x);
        if (!std::isfinite(st.s) || st.s <= 0) return false;
        P = st.P;
        X.resize(tr.n_tracks);
        for (int t = 0; t < tr.n_tracks; ++t) X[t] = v3(st.X[3 * t], st.X[3 * t + 1], st.X[3 * t + 2]);
        bg = st.bg;
        td = st.td;
        s = st.s;
        for (int f = 0; f < n; ++f) v[f] = v3(st.v[3 * f], st.v[3 * f + 1], st.v[3 * f + 2]);
        gw = st.g;
        ba = st.ba;
        prob->set_offsets(st);
        const std::vector<double> an;
        err.resize(tr.size());
        z.resize(tr.size());
        inl.assign(tr.size(), 0);
        double ss = 0;
        size_t ni = 0;
        for (int o = 0; o < static_cast<int>(tr.size()); ++o) {
            double u, vv;
            prob->project(st, an, o, &u, &vv, &z[o]);
            err[o] = std::hypot(u - tr.u[o], vv - tr.v[o]);
            if (err[o] < opt.outlier_px && z[o] > 0) {
                inl[o] = 1;
                ss += err[o] * err[o];
                ++ni;
            }
        }
        rms = std::sqrt(ss / std::max<size_t>(ni, 1));
        std::vector<double> rin(prob->n_inertial());
        prob->inertial(st, rin.data());
        double chi = 0;
        for (int i = 0; i < 6 * (n - 1); ++i) chi += rin[i] * rin[i];
        chi /= std::max(6 * (n - 1), 1);
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "%s{\"iterations\": %d, \"cost\": %s, \"rms_px\": %s, \"inliers\": %s, \"s\": %s, \"t_d\": %s, "
                      "\"chi2_inertial\": %s}",
                      it ? ", " : "", lmi.iterations, json_num(lmi.cost).c_str(), json_num(rms).c_str(),
                      json_num(tr.size() ? static_cast<double>(ni) / tr.size() : 0.0).c_str(), json_num(s).c_str(),
                      json_num(td).c_str(), json_num(chi).c_str());
        hist += buf;
        if (log) {
            std::snprintf(buf, sizeof buf, "VI-BA[%d]: rms %.3f px, s %.4f, t_d %.3f ms, inertial chi2/row %.2f, %d it",
                          it, rms, s, td * 1e3, chi, lmi.iterations);
            log(buf);
        }
        if (it == opt.outer - 1) break;
        const Tracks tr_in = tr.select_obs(inl);
        const std::vector<int> len = tr_in.lengths();
        std::vector<char> keep(tr.n_tracks);
        std::vector<V3> Xk;
        for (int t = 0; t < tr.n_tracks; ++t)
            if ((keep[t] = len[t] >= 3)) Xk.push_back(X[t]);
        trs.emplace_back(new Tracks(tr_in.keep(keep)));
        X.swap(Xk);
    }
    hist += "]";
    // Posterior: whitened information J^T J / rms^2 with the scale gauge made hard (x 1e4).
    const lm::Structure& S = prob->structure();
    std::vector<double> r, sw;
    prob->residuals(x, &r);
    lm::robust(r, opt.huber_px, prob->nobs(), &sw);
    sw[2 * prob->nobs()] *= 1e4;
    lm::Jacobian J;
    prob->jacobian(x, r, &J);
    lm::Normal N;
    lm::build_normal(S, J, r, sw, &N);
    Skyline F;
    std::vector<M3> Ci;
    std::vector<double> rhs;
    double var_s = NAN;
    std::vector<double> sig_p;
    if (lm::reduced(S, N, 0.0, &F, &Ci, &rhs)) {
        std::vector<double> e(S.na);
        auto entry = [&](int c) {
            std::fill(e.begin(), e.end(), 0.0);
            e[S.perm[c]] = 1.0;
            F.solve(e.data());
            return e[S.perm[c]] * rms * rms;
        };
        var_s = entry(prob->cS());
        const int stride = std::max(1, (n - 1) / 200);  // diagnostic only: subsample long captures
        for (int f = 1; f < n; f += stride) {
            double q = 0;
            for (int c = 0; c < 3; ++c) q += std::max(entry(prob->cP(f) + c), 0.0);
            sig_p.push_back(std::sqrt(q / 3.0));
        }
    }
    const RsProblem::State st = prob->unpack(x);
    std::vector<double> rin(prob->n_inertial());
    prob->inertial(st, rin.data());
    double res = 0;
    for (int k = 0; k + 1 < n; ++k) {
        const double dt = prob->vi()->pre[k].dt, sp = sig_acc * std::pow(dt, 1.5) / std::sqrt(3.0);
        for (int c = 0; c < 3; ++c) res += (rin[6 * k + c] * sp) * (rin[6 * k + c] * sp);
    }
    sc->s = s;
    sc->g_w = gw;
    sc->b_a = ba;
    sc->v = v;
    sc->residual_rms_m = std::sqrt(res / std::max(n - 1, 1));
    sc->sigma_vis_m = sig_p.empty() ? NAN : std::fabs(s) * median(sig_p);
    sc->sigma_acc = sig_acc;
    sc->sigma_s = std::sqrt(std::max(var_s, 0.0));
    const Tracks& tr = *trs.back();
    sfm->positions = P;
    sfm->points = X;
    sfm->b_g = bg;
    sfm->t_d = td;
    sfm->tracks = tr;
    sfm->rms_px = rms;
    sfm->inlier_ratio = inl.empty() ? 0.0 : static_cast<double>(std::count(inl.begin(), inl.end(), 1)) / inl.size();
    std::string info = sfm->info_json;
    const std::string lag = "\"intra_frame\": \"lagrange2\"";
    const size_t at = info.find(lag);
    if (at != std::string::npos) info.replace(at, lag.size(), "\"intra_frame\": \"imu\"");
    if (!info.empty() && info.back() == '}') info.pop_back();
    info += ", \"vi_ba\": " + hist + "}";
    sfm->info_json = info;
    if (intra) *intra = IntraFrameMotion(s, v, gw, ba, tm, g, t_acc, acc, bg, td);
    return true;
}

}  // namespace holoscan_core
