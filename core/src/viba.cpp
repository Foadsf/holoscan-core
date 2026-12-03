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
    const std::vector<char>* keyframe = static_cast<int>(opt.keyframe.size()) == n ? &opt.keyframe : nullptr;
    std::unique_ptr<RsProblem> prob;
    std::vector<double> x, err, z;
    std::vector<char> inl;
    std::string hist = "[";
    // With stereo, the accelerometer's weight is estimated against an independent metric source (variance component
    // estimation). The noise density measured above 30 Hz misses bias drift, scale error and timing; on hand-held
    // scans held at a target the inertial rows then outweigh thousands of stereo rows and drag the scale and the
    // geometry with them. Pass "vision+stereo" solves with every inertial row weighted 1e-3 (v, g and b_a are still
    // fitted to the accelerometer: nothing else constrains them); its chi2 mostly measures the visual path's jitter,
    // so it only gives a starting inflation from above. Each "vce" pass then solves jointly and rescales the
    // inflation so the accelerometer's chi2 per row matches its redundancy, until it settles (|change| < 10 %, at
    // most kVce passes, each change capped at 10x). The accelerometer's weight therefore only rises from "off" to
    // consistent. Outliers are not rejected before the "vi" passes.
    const bool stereo_on = opt.stereo.valid() && sfm->tracks.depth.size() == sfm->tracks.size();
    constexpr int kVce = 6;
    double infl = 1.0;
    double chi_last = NAN;
    bool pre = stereo_on;
    int vce_left = kVce;
    // expected chi2 per inertial row at consistency: rows minus the inertial-only unknowns (v, g, b_a), per row
    const double chi_e = std::max(0.1, (6.0 * (n - 1) - 3.0 * n - 6.0) / std::max(6.0 * (n - 1), 1.0));
    // Readout unknown (ViBaOptions::readout). Each pass is built on tm with the current readout (anchors unchanged),
    // kept alive as long as its problem. It is held during the stereo weighting passes, so the accelerometer's weight
    // is set at the prior readout.
    const bool ro = opt.readout == "fixed" || opt.readout == "auto" || opt.readout == "free";
    ReadoutFit rf;
    rf.mode = ro ? opt.readout : "off";
    rf.prior_sigma = ro ? opt.readout_prior_sigma : NAN;
    rf.gate = opt.readout == "free" ? "freed by option" : opt.readout == "fixed" ? "held by option" : "";
    bool ro_free = opt.readout == "free", ro_reverted = false;
    const ReadoutGate gate;
    double rho = 1.0;
    std::vector<std::unique_ptr<FrameTiming>> tms;
    // Data-only covariance of (rho, t_d) at x: the readout's prior row weighted 0, everything else free, the scale
    // gauge hard; whitened by rms^2 like the scale posterior below. False when the reduced system is singular.
    // *step: the Gauss-Newton step of rho on the data alone, so rho + *step is the data's own estimate.
    auto readout_cov = [&](double* var_r, double* var_td, double* cov, double* step) {
        const int mode = prob->vi()->readout;
        prob->set_readout_mode(2);
        const lm::Structure& S = prob->structure();
        std::vector<double> r, sw;
        prob->residuals(x, &r);
        lm::robust(r, opt.huber_px, prob->nobs(), &sw);
        sw[2 * prob->nobs()] *= 1e4;
        sw.back() = 0.0;  // the readout prior is the last row
        lm::Jacobian J;
        prob->jacobian(x, r, &J);
        prob->set_readout_mode(mode);
        lm::Normal N;
        lm::build_normal(S, J, r, sw, &N);
        Skyline F;
        std::vector<M3> Ci;
        std::vector<double> rhs;
        if (!lm::reduced(S, N, 0.0, &F, &Ci, &rhs)) return false;
        F.solve(rhs.data());
        *step = rhs[S.perm[prob->cR()]];
        std::vector<double> e(S.na, 0.0);
        e[S.perm[prob->cR()]] = 1.0;
        F.solve(e.data());
        *var_r = e[S.perm[prob->cR()]] * rms * rms;
        *cov = e[S.perm[prob->cTD()]] * rms * rms;
        std::fill(e.begin(), e.end(), 0.0);
        e[S.perm[prob->cTD()]] = 1.0;
        F.solve(e.data());
        *var_td = e[S.perm[prob->cTD()]] * rms * rms;
        return std::isfinite(*var_r) && *var_r > 0 && std::isfinite(*var_td) && *var_td > 0 && std::isfinite(*step);
    };
    // Heading prior (ViBaOptions::heading_mode, pose.hpp "heading"). Gated on the final solution without it: vision's
    // b_g covariance there against the heading's estimate, in the directions the heading informs. When it passes, that
    // solution is kept (snap) and one more pass runs with the prior; if the fitted b_g then leaves vision's, the kept
    // solution is restored. A prior that is rejected or dropped therefore leaves the result bit-identical to "off".
    const bool hd = (opt.heading_mode == "report" || opt.heading_mode == "auto") && opt.heading &&
                    !opt.heading->empty();
    HeadingFit hf;
    hf.mode = opt.heading_mode == "report" || opt.heading_mode == "auto" ? opt.heading_mode : "off";
    if (opt.heading) hf.source = opt.heading->source;
    if (hf.mode != "off" && !hd) hf.gate = "rejected: the capture has no samples of the source";
    HeadingState hst;
    HeadingPrior hp;
    bool h_on = false, h_decided = false, snap_take = false;
    struct Snap {
        std::unique_ptr<RsProblem> prob;
        size_t ntrs = 0, ntms = 0;
        std::vector<V3> P, X, v;
        V3 bg{}, gw{}, ba{};
        double td = 0, s = 0, rms = 0, rho = 1, chi_last = NAN, infl = 1;
        std::vector<double> x, err, z;
        std::vector<char> inl;
        bool ro_free = false, ro_reverted = false;
        ReadoutFit rf;
    } snap;
    V3 bg_gate{};
    M3 C_vis = zero3();
    // b_g block of the covariance at x (whitened by rms^2, scale gauge hard, as the posterior below)
    auto bg_cov = [&](M3* C) {
        const lm::Structure& S = prob->structure();
        std::vector<double> r, sw;
        prob->residuals(x, &r);
        lm::robust(r, opt.huber_px, prob->nobs(), &sw);
        sw[2 * prob->nobs()] *= 1e4;
        lm::Jacobian J;
        prob->jacobian(x, r, &J);
        lm::Normal N;
        lm::build_normal(S, J, r, sw, &N);
        std::vector<double> b;
        if (!lm::inverse_block(S, N, {prob->cBG(), prob->cBG() + 1, prob->cBG() + 2}, &b)) return false;
        for (int i = 0; i < 9; ++i) {
            (*C)[i] = 0.5 * (b[i] + b[3 * (i % 3) + i / 3]) * rms * rms;
            if (!std::isfinite((*C)[i])) return false;
        }
        return true;
    };
    // chi-square of a b_g difference d in the subspace the heading informs (eigenvectors of A), covariance
    // A^+ (heading, when with_heading) + C (vision); *dof its dimension; the 3-sigma (p = 0.0027) quantile in *thr
    // ksig: the gate in sigmas (the quantiles below are at 3 sigma)
    auto subspace_chi2 = [](const M3& A, const V3& d, const M3& C, bool with_heading, double ksig, int* dof,
                            double* thr) -> double {
        const double kq = ksig / 3.0;
        V3 ev;
        M3 V;
        eig3_sym(A, &ev, &V);
        const double emax = std::max({ev[0], ev[1], ev[2], 0.0});
        std::vector<V3> vs;
        std::vector<double> lam;
        for (int i = 0; i < 3; ++i)
            if (ev[i] > 1e-9 * emax && ev[i] > 0) {
                vs.push_back(col(V, i));
                lam.push_back(ev[i]);
            }
        const int r = static_cast<int>(vs.size());
        *dof = r;
        static const double q3[4] = {0.0, 9.0, 11.829, 14.156};
        *thr = q3[r] * kq * kq;
        if (r == 0) return NAN;
        Mat Cs(r, r);
        std::vector<double> ds(r);
        for (int i = 0; i < r; ++i) {
            ds[i] = dot(vs[i], d);
            for (int j = 0; j < r; ++j) Cs(i, j) = dot(vs[i], C * vs[j]) + (with_heading && i == j ? 1.0 / lam[i] : 0.0);
        }
        std::vector<double> z = ds;
        if (!cholesky(&Cs)) return NAN;
        cholesky_solve(Cs, z.data());
        double c2 = 0;
        for (int i = 0; i < r; ++i) c2 += ds[i] * z[i];
        return c2;
    };
    int last = opt.outer - 1;
    for (int it = stereo_on ? -1 : 0; it <= last; ++it) {
        const Tracks& tr = *trs.back();
        if (ro) tms.emplace_back(new FrameTiming(tm.with_readout(rho)));
        const FrameTiming& tmi = ro ? *tms.back() : tm;
        IntraFrameMotion off(s, v, gw, ba, tmi, g, t_acc, acc, bg, td);
        ViSetup vs;
        vs.intra = &off;
        vs.td_ref = td;
        preintegrated(g, tmi, t_acc, acc, bg, td, &vs.pre, &vs.dalpha, &vs.dbeta);
        vs.sig_acc = sig_acc * infl;
        vs.w_in = pre ? 1e-3 * rms : rms;
        vs.sigma_ba = opt.sigma_ba;
        vs.stereo = opt.stereo;
        // hand-held jerk stays well below 100 m/s^3 (tremor ~0.1 mm at 10 Hz is ~25): 0.3 mm per 33 ms interval
        vs.kin_jerk = stereo_on ? 100.0 : 0.0;
        vs.readout = !ro ? 0 : ro_free && it >= 0 ? 2 : 1;
        vs.rho_ref = rho;
        vs.sig_rho = opt.readout_prior_sigma;
        if (h_on) {  // re-linearised at this pass's b_g and gravity, the gate's decisions kept
            HeadingFit tmp = hf;
            double dr;
            if (heading_prior(g, *opt.heading, bg, gw, opt.heading_gate, false, &hst, &hp, &tmp, &dr)) {
                vs.heading = true;
                vs.heading_U = rms * hp.U;  // whitened rows in the pixel units of the other rows
                vs.heading_mu = hp.mu;
            }
        }
        if (snap_take) {  // the solution without the heading, kept with its problem (which references trs and tms)
            snap.prob = std::move(prob);
            snap_take = false;
        }
        prob.reset(new RsProblem(K, g, tmi, tr, norm(P[n - 1]), &vs, keyframe));
        x.clear();
        for (int f = 1; f < n; ++f) x.insert(x.end(), P[f].begin(), P[f].end());
        for (const auto& p : X) x.insert(x.end(), p.begin(), p.end());
        x.insert(x.end(), {bg[0], bg[1], bg[2], td, s});
        for (const auto& vk : v) x.insert(x.end(), vk.begin(), vk.end());
        x.insert(x.end(), {gw[0], gw[1], gw[2], ba[0], ba[1], ba[2]});
        if (ro) x.push_back(rho);
        const lm::Info lmi = lm::levenberg_marquardt(*prob, &x, opt.huber_px, opt.max_iter, cancel);
        if (lmi.cancelled) return false;
        RsProblem::State st = prob->unpack(x);
        if (!std::isfinite(st.s) || st.s <= 0 || !std::isfinite(st.rho) || st.rho <= 0) return false;
        P = st.P;
        X.resize(tr.n_tracks);
        for (int t = 0; t < tr.n_tracks; ++t) X[t] = v3(st.X[3 * t], st.X[3 * t + 1], st.X[3 * t + 2]);
        bg = st.bg;
        td = st.td;
        s = st.s;
        for (int f = 0; f < n; ++f) v[f] = v3(st.v[3 * f], st.v[3 * f + 1], st.v[3 * f + 2]);
        gw = st.g;
        ba = st.ba;
        rho = st.rho;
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
        // stereo rows: inliers by the same pixel threshold (second-camera pixels); an outlier loses its depth
        const int ns = prob->nstereo();
        std::vector<char> st_out(ns, 0);
        double ss2 = 0;
        int ni2 = 0;
        for (int j = 0; j < ns; ++j) {
            const double e = std::fabs(prob->stereo_residual(st, j));
            if (e < opt.outlier_px && inl[prob->stereo_source(j)]) {
                ss2 += e * e;
                ++ni2;
            } else {
                st_out[j] = 1;
            }
        }
        const double rms2 = ns ? std::sqrt(ss2 / std::max(ni2, 1)) : NAN;
        std::vector<double> rin(prob->n_inertial());
        prob->inertial(st, rin.data());
        double chi = 0;
        for (int i = 0; i < 6 * (n - 1); ++i) chi += rin[i] * rin[i];
        chi /= std::max(6 * (n - 1), 1);  // in units of the noise used in this pass (sig_acc * infl)
        chi_last = chi;
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "%s{\"iterations\": %d, \"cost\": %s, \"rms_px\": %s, \"inliers\": %s, \"s\": %s, \"t_d\": %s, "
                      "\"chi2_inertial\": %s",
                      hist.size() > 1 ? ", " : "", lmi.iterations, json_num(lmi.cost).c_str(), json_num(rms).c_str(),
                      json_num(tr.size() ? static_cast<double>(ni) / tr.size() : 0.0).c_str(), json_num(s).c_str(),
                      json_num(td).c_str(), json_num(chi).c_str());
        hist += buf;
        if (ns) {
            std::snprintf(buf, sizeof buf,
                          ", \"stereo_obs\": %d, \"stereo_inliers\": %d, \"stereo_rms_px\": %s, \"pass\": %s, "
                          "\"acc_sigma_inflation\": %s",
                          ns, ni2, json_num(rms2).c_str(),
                          json_quote(pre ? "vision+stereo" : it < 0 ? "vce" : "vi").c_str(),
                          json_num(pre ? NAN : infl).c_str());
            hist += buf;
        }
        if (ro) {
            std::snprintf(buf, sizeof buf, ", \"readout_scale\": %s, \"readout_free\": %s", json_num(rho).c_str(),
                          vs.readout > 1 ? "true" : "false");
            hist += buf;
        }
        if (hd) {
            std::snprintf(buf, sizeof buf, ", \"heading_prior\": %s", vs.heading ? "true" : "false");
            hist += buf;
        }
        hist += "}";
        if (log) {
            std::snprintf(buf, sizeof buf, "VI-BA[%d]: rms %.3f px, s %.4f, t_d %.3f ms, inertial chi2/row %.2f, %d it",
                          it, rms, s, td * 1e3, chi, lmi.iterations);
            std::string line = buf;
            if (ns) {
                std::snprintf(buf, sizeof buf, ", stereo %d/%d inliers rms %.3f tele px", ni2, ns, rms2);
                line += buf;
                if (!pre) {
                    std::snprintf(buf, sizeof buf, ", accel noise x%.2f", infl);
                    line += buf;
                }
            }
            log(line);
        }
        if (it < 0) {
            double nf = infl * std::sqrt(std::max(chi, 1e-12) / chi_e);
            if (!pre) nf = std::min(10.0 * infl, std::max(0.1 * infl, nf));
            nf = std::max(1.0, nf);
            const bool settled = !pre && std::fabs(std::log(nf / infl)) < 0.1;
            if (log) {
                std::snprintf(buf, sizeof buf, "VI-BA: accelerometer noise density %.5f x%.2f -> x%.2f%s", sig_acc,
                              pre ? 1.0 : infl, nf, settled || vce_left == 0 ? " (settled)" : "");
                log(buf);
            }
            infl = nf;
            pre = false;
            if (!settled && vce_left-- > 0) --it;  // another joint pass at the new weight
            continue;                              // no outlier rejection before the "vi" passes
        }
        if (ro && it == 0) {
            // the observability gate, after the first joint pass (at the prior readout unless "free")
            double vr = NAN, vt = NAN, cv = NAN, dr = NAN;
            const bool info = readout_cov(&vr, &vt, &cv, &dr);
            rf.sigma_data = info ? std::sqrt(vr) : NAN;
            rf.corr_td = info ? cv / std::sqrt(vr * vt) : NAN;
            rf.data_scale = info ? rho + dr : NAN;
            rf.consistency = info ? std::fabs(rf.data_scale - 1.0) /
                                        std::sqrt(rf.prior_sigma * rf.prior_sigma + vr) : NAN;
            const bool pass = info && rf.sigma_data <= gate.max_sigma && std::fabs(rf.corr_td) <= gate.max_corr &&
                              rf.consistency <= gate.max_consistency;
            if (opt.readout == "auto") {
                if (!info)
                    std::snprintf(buf, sizeof buf, "held: the data alone do not determine it (singular)");
                else
                    std::snprintf(buf, sizeof buf,
                                  "%s: data-only sigma %.4f (gate %.4f), |corr t_d| %.3f (gate %.2f), data x%.4f is "
                                  "%.1f sigma from the prior (gate %.1f)",
                                  pass ? "freed" : "held", rf.sigma_data, gate.max_sigma, std::fabs(rf.corr_td),
                                  gate.max_corr, rf.data_scale, rf.consistency, gate.max_consistency);
                rf.gate = buf;
                if (pass) {
                    ro_free = true;
                    if (it == last) ++last;  // one freed pass at least
                }
            }
            if (log) {
                std::snprintf(buf, sizeof buf,
                              "VI-BA: readout (%s) data-only sigma %.2f %%, corr(t_d) %.3f, data x%.4f%s%s",
                              opt.readout.c_str(), 100 * rf.sigma_data, rf.corr_td, rf.data_scale,
                              rf.gate.empty() ? "" : " -> ", rf.gate.c_str());
                log(buf);
            }
        }
        if (ro && it == last && opt.readout == "auto" && ro_free && !ro_reverted) {
            // The freed fit must stay consistent with the prior: a readout that runs off it is absorbing a model error
            // the gate's linear step did not show. Hold it at the prior again and redo one pass.
            const double zr = std::fabs(rho - 1.0) / std::sqrt(rf.prior_sigma * rf.prior_sigma +
                                                               rf.sigma_data * rf.sigma_data);
            if (!(zr <= gate.max_consistency)) {
                std::snprintf(buf, sizeof buf, "held after fitting: x%.4f is %.1f sigma from the prior (gate %.1f)",
                              rho, zr, gate.max_consistency);
                rf.gate = buf;
                if (log) log(std::string("VI-BA: readout ") + buf);
                ro_free = false;
                ro_reverted = true;
                rho = 1.0;
                ++last;
            }
        }
        if (hd && it == last && !h_decided) {
            h_decided = true;
            bg_gate = bg;
            const bool cov_ok = bg_cov(&C_vis);
            HeadingPrior p0;
            double drift = NAN;
            const bool h_ok = heading_prior(g, *opt.heading, bg, gw, opt.heading_gate, true, &hst, &p0, &hf, &drift);
            hf.drift_vision_deg = drift;
            if (h_ok && !cov_ok) hf.gate = "rejected: vision's b_g covariance is singular";
            if (h_ok && cov_ok) hf.yaw_sigma_vision_deg = std::sqrt(std::max(dot(p0.dyaw, C_vis * p0.dyaw), 0.0)) * 57.29577951308232;
            if (h_ok && cov_ok) {
                int dof;
                double thr;
                const double c2 =
                    subspace_chi2(p0.A, p0.mu - bg, C_vis, true, opt.heading_gate.max_consistency, &dof, &thr);
                hf.consistency = std::isfinite(c2) ? opt.heading_gate.max_consistency * std::sqrt(std::max(c2, 0.0) / thr) : NAN;
                const bool pass = std::isfinite(c2) && c2 <= thr;
                std::snprintf(buf, sizeof buf, "%s: vision and heading %s (chi2 %.2f, %d dof, gate %.2f)",
                              !pass ? "rejected" : opt.heading_mode == "auto" ? "applied" : "report only",
                              pass ? "agree" : "disagree", c2, dof, thr);
                hf.gate = buf;
                if (pass && opt.heading_mode == "auto") {
                    snap.ntrs = trs.size();
                    snap.ntms = tms.size();
                    snap.P = P;
                    snap.X = X;
                    snap.v = v;
                    snap.bg = bg;
                    snap.gw = gw;
                    snap.ba = ba;
                    snap.td = td;
                    snap.s = s;
                    snap.rms = rms;
                    snap.rho = rho;
                    snap.chi_last = chi_last;
                    snap.infl = infl;
                    snap.x = x;
                    snap.err = err;
                    snap.z = z;
                    snap.inl = inl;
                    snap.ro_free = ro_free;
                    snap.ro_reverted = ro_reverted;
                    snap.rf = rf;
                    snap_take = true;
                    h_on = true;
                    ++last;  // one pass with the prior
                }
            }
            if (log) {
                std::snprintf(buf, sizeof buf,
                              "VI-BA: heading (%s, %s) %d/%d bins (mag %.0f %%, dip %.0f %%, horizontal %.0f %%, "
                              "innovation %.0f %% rejected), sigma %.2f deg, vision drift %.2f deg over %.1f s -> ",
                              hf.source.c_str(), hf.mode.c_str(), hf.bins_ok, hf.bins, 100 * hf.rej_magnitude,
                              100 * hf.rej_dip, 100 * hf.rej_horizontal, 100 * hf.rej_innovation, hf.sigma_deg,
                              hf.drift_vision_deg, hf.span_s);
                log(buf + hf.gate);
            }
        }
        if (h_on && it == last) {
            // The fitted b_g must stay as consistent with vision's as the gate found the heading: else the prior is
            // pulling b_g where the linearised gate did not see it go. Drop it: restore the solution without it.
            int dof = 0;
            double thr = 0;
            const bool rows = prob->n_heading() > 0;
            const double c2 =
                rows ? subspace_chi2(hp.A, bg - bg_gate, C_vis, false, opt.heading_gate.max_shift, &dof, &thr) : NAN;
            if (!(c2 <= thr)) {
                if (rows)
                    std::snprintf(buf, sizeof buf,
                                  "dropped after fitting: b_g moved chi2 %.2f from vision's (%d dof, gate %.2f)", c2, dof,
                                  thr);
                else
                    std::snprintf(buf, sizeof buf, "dropped: the prior could not be re-linearised");
                hf.gate = buf;
                if (log) log(std::string("VI-BA: heading ") + buf + "; the solution without it is kept");
                prob = std::move(snap.prob);  // before trs/tms shrink: the prior's problem references their tails
                trs.resize(snap.ntrs);
                tms.resize(snap.ntms);
                P = snap.P;
                X = snap.X;
                v = snap.v;
                bg = snap.bg;
                gw = snap.gw;
                ba = snap.ba;
                td = snap.td;
                s = snap.s;
                rms = snap.rms;
                rho = snap.rho;
                chi_last = snap.chi_last;
                infl = snap.infl;
                x = snap.x;
                err = snap.err;
                z = snap.z;
                inl = snap.inl;
                ro_free = snap.ro_free;
                ro_reverted = snap.ro_reverted;
                rf = snap.rf;
                h_on = false;
                break;
            }
        }
        if (it == last) break;
        Tracks trm = tr;
        for (int j = 0; j < ns; ++j)
            if (st_out[j]) trm.depth[prob->stereo_source(j)] = NAN;
        const Tracks tr_in = trm.select_obs(inl);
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
    if (S.two_level()) {
        // each entry is an iterative solve here, so the position sigma (a diagnostic, reported as a median) is
        // sampled at 16 frames
        std::vector<int> cols{prob->cS()};
        const bool want_r = ro && prob->vi()->readout > 1;
        if (want_r) cols.push_back(prob->cR());
        const size_t p0 = cols.size();
        const int stride = std::max(1, (n - 1) / 16);
        for (int f = 1; f < n; f += stride)
            for (int c = 0; c < 3; ++c) cols.push_back(prob->cP(f) + c);
        std::vector<double> q;
        if (lm::inverse_diagonal(S, N, cols, &q)) {
            var_s = q[0] * rms * rms;
            if (want_r) rf.sigma = std::sqrt(std::max(q[1], 0.0)) * rms;
            for (size_t i = p0; i + 2 < q.size(); i += 3)
                sig_p.push_back(std::sqrt((std::max(q[i], 0.0) + std::max(q[i + 1], 0.0) + std::max(q[i + 2], 0.0)) *
                                          rms * rms / 3.0));
        }
    } else if (lm::reduced(S, N, 0.0, &F, &Ci, &rhs)) {
        std::vector<double> e(S.na);
        auto entry = [&](int c) {
            std::fill(e.begin(), e.end(), 0.0);
            e[S.perm[c]] = 1.0;
            F.solve(e.data());
            return e[S.perm[c]] * rms * rms;
        };
        var_s = entry(prob->cS());
        if (ro && prob->vi()->readout > 1) rf.sigma = std::sqrt(std::max(entry(prob->cR()), 0.0));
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
        const double dt = prob->vi()->pre[k].dt, sp = prob->vi()->sig_acc * std::pow(dt, 1.5) / std::sqrt(3.0);
        for (int c = 0; c < 3; ++c) res += (rin[6 * k + c] * sp) * (rin[6 * k + c] * sp);
    }
    sc->s = s;
    sc->g_w = gw;
    sc->b_a = ba;
    sc->v = v;
    sc->residual_rms_m = std::sqrt(res / std::max(n - 1, 1));
    sc->sigma_vis_m = sig_p.empty() ? NAN : std::fabs(s) * median(sig_p);
    sc->sigma_acc = sig_acc * infl;  // as used: inflated against vision + stereo when the BA has stereo rows
    sc->sigma_s = std::sqrt(std::max(var_s, 0.0));
    sc->chi2_inertial = chi_last;
    const Tracks& tr = *trs.back();
    sfm->positions = P;
    sfm->points = X;
    sfm->b_g = bg;
    sfm->t_d = td;
    sfm->tracks = tr;
    sfm->rms_px = rms;
    sfm->inlier_ratio = inl.empty() ? 0.0 : static_cast<double>(std::count(inl.begin(), inl.end(), 1)) / inl.size();
    rf.scale = rho;
    rf.freed = ro && prob->vi()->readout > 1;
    if (ro && !rf.freed) rf.sigma = rf.prior_sigma;  // held at the prior: known to the prior only
    sfm->readout = rf;
    if (hd) {
        hf.applied = h_on && prob->n_heading() > 0;
        HeadingFit tmp = hf;
        HeadingPrior pf;
        double drift = NAN;
        if (hst.bin_ok.size() && heading_prior(g, *opt.heading, bg, gw, opt.heading_gate, false, &hst, &pf, &tmp, &drift))
            hf.drift_final_deg = drift;
        if (hf.applied) {
            hf.bg_shift = bg - bg_gate;
            hf.yaw_shift_deg = dot(pf.dyaw, hf.bg_shift) * 57.29577951308232;
        }
        if (log) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "VI-BA: heading %s; drift against %s %.2f deg (vision alone %.2f)",
                          hf.applied ? "applied" : "not applied", hf.source.c_str(), hf.drift_final_deg,
                          hf.drift_vision_deg);
            log(buf);
        }
    }
    sfm->heading = hf;
    if (ro && log) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "VI-BA: readout x%.4f +- %.4f (%s)", rho, rf.sigma, rf.freed ? "fitted" : "prior");
        log(buf);
    }
    std::string info = sfm->info_json;
    const std::string lag = "\"intra_frame\": \"lagrange2\"";
    const size_t at = info.find(lag);
    if (at != std::string::npos) info.replace(at, lag.size(), "\"intra_frame\": \"imu\"");
    if (!info.empty() && info.back() == '}') info.pop_back();
    info += ", \"vi_ba\": " + hist + "}";
    sfm->info_json = info;
    // on another readout the motion needs the caller's tm.with_readout(rho), which must outlive it
    if (intra) *intra = rho == 1.0 ? IntraFrameMotion(s, v, gw, ba, tm, g, t_acc, acc, bg, td) : IntraFrameMotion();
    return true;
}

}  // namespace holoscan_core
