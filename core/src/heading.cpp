// holoscan-core: heading prior on the gyro bias from the magnetometer or the OS rotation vector (see pose.hpp,
// "heading").
//
// Both sources become per-bin rows of one linear least-squares problem in z = [nuisances, d], d the correction to
// b_g restricted to its yaw effect (R(t; b_g + d) = Exp(theta(t) up) R(t; b_g), theta(t) = j(t) . d, j from the
// GyroIntegrator by finite differences):
//   mag:    3 rows per bin, raw - R^T m_w - b, nuisances m_w (3) and b (3); d turns the world field, so its column is
//           R^T (up x m_w) j^T. Vertical and magnitude components of the residual fix m_w and b only: d sees the yaw.
//           Fitting b jointly with d keeps a time-linear heading drift from hiding in the hard iron (a scan that turns
//           steadily makes the two nearly collinear).
//   rotvec: 1 row per bin, the twist about z of (OS world <- gyro world) against the median sample's, nuisance its
//           constant.
// d's information is the Schur complement of the nuisances.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "holoscan_core/pose.hpp"

namespace holoscan_core {

namespace {

constexpr double kRadToDeg = 57.29577951308232;

// Solve the small SPD system A x = b in place (b becomes x); false when A is not positive definite.
bool spd_solve(Mat A, double* b) {
    if (!cholesky(&A)) return false;
    cholesky_solve(A, b);
    return true;
}

// 1.4826 * median absolute value (a robust sigma of zero-mean residuals).
double robust_sigma(const std::vector<double>& v) {
    if (v.empty()) return NAN;
    std::vector<double> d(v.size());
    for (size_t i = 0; i < v.size(); ++i) d[i] = std::fabs(v[i]);
    return 1.4826 * median(d);
}

// Rotation angle about axis z of a rotation matrix (the twist of a swing-twist split; exact for a pure z rotation).
double twist_z(const M3& M) { return std::atan2(M[3] - M[1], M[0] + M[4]); }

}  // namespace

bool heading_prior(const GyroIntegrator& g, const HeadingSamples& hs, const V3& bg, const V3& gw,
                   const HeadingGate& gate, bool decide, HeadingState* st, HeadingPrior* prior, HeadingFit* fit,
                   double* drift_deg) {
    *prior = HeadingPrior();
    *drift_deg = NAN;
    const bool mag = hs.source == "mag";
    fit->source = hs.source;
    const double gnorm = norm(gw);
    if (hs.empty() || g.t.size() < 2 || !(gnorm > 0) || (!mag && hs.source != "rotvec") ||
        (mag && hs.v.size() != hs.t_ns.size()) || (!mag && hs.R.size() != hs.t_ns.size())) {
        fit->gate = "rejected: no usable samples";
        return false;
    }
    const V3 up = (-1.0 / gnorm) * gw;
    std::vector<int> idx;
    std::vector<double> ts;
    for (size_t k = 0; k < hs.t_ns.size(); ++k) {
        const double t = static_cast<double>(hs.t_ns[k] - g.t0_ns) * 1e-9;
        if (t >= g.t.front() && t <= g.t.back()) {
            idx.push_back(static_cast<int>(k));
            ts.push_back(t);
        }
    }
    const int N = static_cast<int>(idx.size());
    fit->samples = N;
    if (N < 20) {
        fit->gate = "rejected: fewer than 20 samples inside the gyro's span";
        return false;
    }
    if (decide) st->sample_ok.assign(N, 1);
    if (static_cast<int>(st->sample_ok.size()) != N) {
        fit->gate = "rejected: state does not match the samples";
        return false;
    }
    std::vector<char>& ok = st->sample_ok;
    std::vector<M3> R(N);
    for (int i = 0; i < N; ++i) R[i] = g.rotation_s(ts[i], &bg);
    // yaw sensitivity j_i = d theta_i / d b_g: R(t; bg + h e_k) = Exp(phi) R(t; bg), theta = up . phi
    std::vector<V3> jy(N, V3{});
    const double hb = 1e-4;
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < 3; ++k) {
            V3 b2 = bg;
            b2[k] += hb;
            jy[i][k] = dot(up, so3_log(g.rotation_s(ts[i], &b2) * transpose(R[i]))) / hb;
        }

    // ---- per-sample gates and the linearisation point
    V3 mw{}, b{};
    double horiz = 0;  // horizontal field (uT), turns the angle floor into the mag's units
    std::vector<double> psi;
    if (mag) {
        // raw_i = R_i^T m_w + b over the accepted samples (normal equations, z = (m_w, b))
        auto fit_hard_iron = [&](double* resid) -> bool {
            Mat H(6, 6);
            double z[6] = {0, 0, 0, 0, 0, 0};
            int cnt = 0;
            for (int i = 0; i < N; ++i) {
                if (!ok[i]) continue;
                ++cnt;
                const V3& y = hs.v[idx[i]];
                for (int r = 0; r < 3; ++r) {
                    double a[6] = {R[i][r], R[i][3 + r], R[i][6 + r], 0, 0, 0};
                    a[3 + r] = 1.0;
                    for (int p = 0; p < 6; ++p) {
                        z[p] += a[p] * y[r];
                        for (int q = 0; q < 6; ++q) H(p, q) += a[p] * a[q];
                    }
                }
            }
            if (cnt < 10 || !spd_solve(H, z)) return false;
            mw = v3(z[0], z[1], z[2]);
            b = v3(z[3], z[4], z[5]);
            double ss = 0;
            for (int i = 0; i < N; ++i)
                if (ok[i]) {
                    const V3 e = hs.v[idx[i]] - mtv(R[i], mw) - b;
                    ss += dot(e, e);
                }
            *resid = std::sqrt(ss / std::max(3 * cnt - 6, 1));
            return true;
        };
        std::vector<double> fm(N), dip(N), hor(N);
        double resid = NAN;
        int rm = 0, rd = 0, rh = 0;
        for (int round = 0; round < 3; ++round) {
            if (!fit_hard_iron(&resid)) {
                if (decide) {
                    fit->rej_magnitude = static_cast<double>(rm) / N;
                    fit->rej_dip = static_cast<double>(rd) / N;
                    fit->rej_horizontal = static_cast<double>(rh) / N;
                }
                const int left = static_cast<int>(std::count(ok.begin(), ok.end(), 1));
                fit->gate = left < 10 ? "rejected: fewer than 10 samples pass the magnitude, dip and horizontal gates"
                                      : "rejected: the hard-iron fit is singular";
                return false;
            }
            for (int i = 0; i < N; ++i) {
                const V3 w = R[i] * (hs.v[idx[i]] - b);
                fm[i] = norm(w);
                const double vz = dot(w, up);
                dip[i] = fm[i] > 0 ? std::asin(std::max(-1.0, std::min(1.0, vz / fm[i]))) : 0.0;
                hor[i] = fm[i] > 0 ? std::sqrt(std::max(fm[i] * fm[i] - vz * vz, 0.0)) / fm[i] : 0.0;
            }
            if (!decide || round == 2) break;
            std::vector<double> mm, md;
            for (int i = 0; i < N; ++i)
                if (ok[i]) {
                    mm.push_back(fm[i]);
                    md.push_back(dip[i]);
                }
            const double m0 = median(mm), d0 = median(md);
            rm = rd = rh = 0;
            for (int i = 0; i < N; ++i) {
                const bool a = std::fabs(fm[i] / m0 - 1.0) <= gate.max_mag_dev;
                const bool d = std::fabs(dip[i] - d0) * kRadToDeg <= gate.max_dip_dev_deg;
                const bool h = hor[i] >= gate.min_horizontal;
                rm += !a;
                rd += !d;
                rh += !h;
                ok[i] = a && d && h;
            }
        }
        if (decide) {
            fit->rej_magnitude = static_cast<double>(rm) / N;
            fit->rej_dip = static_cast<double>(rd) / N;
            fit->rej_horizontal = static_cast<double>(rh) / N;
        }
        std::vector<double> mm, md;
        for (int i = 0; i < N; ++i)
            if (ok[i]) {
                mm.push_back(fm[i]);
                md.push_back(dip[i]);
            }
        fit->field_uT = median(mm);
        fit->dip_deg = median(md) * kRadToDeg;
        fit->resid_uT = resid;
        fit->hard_iron = b;
        fit->hard_iron_driver = hs.bias_driver;
        horiz = norm(mw - dot(mw, up) * up);
        if (!(horiz > 0)) {
            fit->gate = "rejected: no horizontal field";
            return false;
        }
    } else {
        int ra = 0;
        if (decide) {
            for (int i = 0; i < N; ++i) {
                const double a = idx[i] < static_cast<int>(hs.accuracy.size()) ? hs.accuracy[idx[i]] : -1.0;
                ok[i] = !(a > gate.max_rotvec_accuracy_rad);
                ra += !ok[i];
            }
            fit->rej_accuracy = static_cast<double>(ra) / N;
        }
        int mid = -1;
        for (int i = 0; i < N; ++i)
            if (ok[i] && (mid < 0 || i <= N / 2)) mid = i;
        if (mid < 0) {
            fit->gate = "rejected: every sample's accuracy is too poor";
            return false;
        }
        // (OS world <- gyro world) turns against the gyro world: R -> Exp(theta up) R gives -theta about z
        const M3 Dref = hs.R[idx[mid]] * transpose(R[mid]);
        psi.resize(N);
        double prev = NAN;
        for (int i = 0; i < N; ++i) {
            double p = twist_z((hs.R[idx[i]] * transpose(R[i])) * transpose(Dref));
            if (std::isfinite(prev)) p = prev + std::remainder(p - prev, 2 * 3.141592653589793);
            prev = p;
            psi[i] = p;
        }
    }
    int nok = 0;
    for (int i = 0; i < N; ++i) nok += ok[i] != 0;
    fit->samples_ok = nok;

    // ---- bins: mean rows of the accepted samples, linearised at (m_w, b, d = 0) / (psi0 = 0, d = 0)
    const int m = mag ? 3 : 1, nn = mag ? 6 : 1, nz = nn + 3;
    const int nb = static_cast<int>((ts[N - 1] - ts[0]) / gate.bin_s) + 1;
    std::vector<int> n_all(nb, 0), n_ok(nb, 0);
    std::vector<double> bt(nb, 0.0), r0(static_cast<size_t>(nb) * m, 0.0), J(static_cast<size_t>(nb) * m * nz, 0.0);
    std::vector<V3> bj(nb, V3{});
    const V3 uxm = cross(up, mw);
    for (int i = 0; i < N; ++i) {
        const int k = std::min(nb - 1, static_cast<int>((ts[i] - ts[0]) / gate.bin_s));
        ++n_all[k];
        if (!ok[i]) continue;
        ++n_ok[k];
        bt[k] += ts[i];
        bj[k] += jy[i];
        double* rk = &r0[static_cast<size_t>(k) * m];
        double* Jk = &J[static_cast<size_t>(k) * m * nz];
        if (mag) {
            const V3 e = hs.v[idx[i]] - mtv(R[i], mw) - b;
            const V3 c = mtv(R[i], uxm);  // d r / d theta
            for (int r = 0; r < 3; ++r) {
                rk[r] += e[r];
                double* Jr = Jk + r * nz;
                for (int q = 0; q < 3; ++q) Jr[q] -= R[i][3 * q + r];  // -R^T
                Jr[3 + r] -= 1.0;
                for (int q = 0; q < 3; ++q) Jr[6 + q] += c[r] * jy[i][q];
            }
        } else {
            rk[0] += psi[i];
            Jk[0] -= 1.0;
            for (int q = 0; q < 3; ++q) Jk[1 + q] -= jy[i][q];
        }
    }
    std::vector<char> usable(nb, 0);
    int n_usable = 0;
    for (int k = 0; k < nb; ++k) {
        usable[k] = n_ok[k] >= 3 && 2 * n_ok[k] >= n_all[k];
        n_usable += usable[k];
        if (n_ok[k] > 0) {
            const double f = 1.0 / n_ok[k];
            bt[k] *= f;
            bj[k] = f * bj[k];
            for (int r = 0; r < m; ++r) r0[static_cast<size_t>(k) * m + r] *= f;
            for (int q = 0; q < m * nz; ++q) J[static_cast<size_t>(k) * m * nz + q] *= f;
        }
    }
    fit->bins = nb;
    if (decide) st->bin_ok = usable;
    if (static_cast<int>(st->bin_ok.size()) != nb) {
        fit->gate = "rejected: state does not match the bins";
        return false;
    }
    std::vector<char>& bok = st->bin_ok;
    for (int k = 0; k < nb; ++k) bok[k] = bok[k] && usable[k];

    auto normal = [&](double sigma, Mat* H, std::vector<double>* gv) {
        *H = Mat(nz, nz);
        gv->assign(nz, 0.0);
        const double w = 1.0 / (sigma * sigma);
        for (int k = 0; k < nb; ++k) {
            if (!bok[k]) continue;
            for (int r = 0; r < m; ++r) {
                const double* Jr = &J[(static_cast<size_t>(k) * m + r) * nz];
                const double e = r0[static_cast<size_t>(k) * m + r];
                for (int p = 0; p < nz; ++p) {
                    (*gv)[p] += w * Jr[p] * e;
                    for (int q = 0; q < nz; ++q) (*H)(p, q) += w * Jr[p] * Jr[q];
                }
            }
        }
    };
    // all unknowns fitted; residual rows of every usable bin
    auto solve = [&](double sigma, std::vector<double>* res) -> bool {
        Mat H;
        std::vector<double> gv;
        normal(sigma, &H, &gv);
        std::vector<double> z(nz);
        for (int p = 0; p < nz; ++p) z[p] = -gv[p];
        if (!spd_solve(H, z.data())) return false;
        res->assign(static_cast<size_t>(nb) * m, NAN);
        for (int k = 0; k < nb; ++k) {
            if (!usable[k]) continue;
            for (int r = 0; r < m; ++r) {
                const double* Jr = &J[(static_cast<size_t>(k) * m + r) * nz];
                double e = r0[static_cast<size_t>(k) * m + r];
                for (int p = 0; p < nz; ++p) e += Jr[p] * z[p];
                (*res)[static_cast<size_t>(k) * m + r] = e;
            }
        }
        return true;
    };
    auto count_ok = [&]() { return static_cast<int>(std::count(bok.begin(), bok.end(), 1)); };
    const double floor = gate.sigma_floor_deg / kRadToDeg * (mag ? horiz : 1.0);
    std::vector<double> res;
    if (decide) {
        // robust sigma per row, innovation gate per bin (chi-square, m dof, at the innov_k-sigma level), twice
        static const double q3[4] = {0.0, 9.0, 11.829, 14.156};
        const double qk = q3[m] * (gate.innov_k / 3.0) * (gate.innov_k / 3.0);
        double sigma = NAN;
        const int n_before = count_ok();
        for (int round = 0; round < 2; ++round) {
            if (count_ok() * m < nz + 2 || !solve(std::isfinite(sigma) ? sigma : 1.0, &res)) break;
            std::vector<double> v;
            for (int k = 0; k < nb; ++k)
                if (bok[k])
                    for (int r = 0; r < m; ++r) v.push_back(res[static_cast<size_t>(k) * m + r]);
            sigma = std::max(floor, robust_sigma(v));
            for (int k = 0; k < nb; ++k) {
                if (!bok[k]) continue;
                double c2 = 0;
                for (int r = 0; r < m; ++r) c2 += res[static_cast<size_t>(k) * m + r] * res[static_cast<size_t>(k) * m + r];
                if (!(c2 <= qk * sigma * sigma)) bok[k] = 0;
            }
        }
        fit->rej_innovation = n_usable ? static_cast<double>(n_before - count_ok()) / n_usable : 0.0;
        // lag-1 correlation of adjacent accepted bins' residuals: neighbouring disturbances are not independent
        double s01 = 0, s00 = 0;
        if (std::isfinite(sigma) && count_ok() * m >= nz + 2 && solve(sigma, &res))
            for (int k = 0; k < nb; ++k)
                if (bok[k])
                    for (int r = 0; r < m; ++r) {
                        const double e = res[static_cast<size_t>(k) * m + r];
                        s00 += e * e;
                        if (k + 1 < nb && bok[k + 1]) s01 += e * res[static_cast<size_t>(k + 1) * m + r];
                    }
        const double rho = s00 > 0 ? std::max(0.0, std::min(0.95, s01 / s00)) : 0.0;
        fit->lag1 = s00 > 0 ? s01 / s00 : NAN;
        st->sigma = sigma * std::sqrt((1 + rho) / (1 - rho));
    }
    const double sigma = st->sigma;
    // bin sigma as an angle: mag rows are field components, the heading is the horizontal one over the horizontal field
    fit->sigma_deg = sigma / (mag ? horiz : 1.0) * kRadToDeg;
    int nbok = 0, first = -1, last = -1;
    for (int k = 0; k < nb; ++k)
        if (bok[k]) {
            ++nbok;
            if (first < 0) first = k;
            last = k;
        }
    fit->bins_ok = nbok;
    fit->accepted = static_cast<double>(nbok) / nb;
    fit->span_s = nbok ? bt[last] - bt[first] : 0.0;
    if (!(sigma > 0) || nbok * m < nz + 2 || fit->accepted < gate.min_accepted || fit->span_s < gate.min_span_s) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "rejected: %d of %d bins accepted (%.0f %%, need %.0f %%) over %.1f s (need %.1f)",
                      nbok, nb, 100 * fit->accepted, 100 * gate.min_accepted, fit->span_s, gate.min_span_s);
        fit->gate = buf;
        return false;
    }

    // ---- condensed prior on d: Schur complement of the nuisances
    Mat H;
    std::vector<double> gv;
    normal(sigma, &H, &gv);
    Mat Hnn(nn, nn);
    for (int p = 0; p < nn; ++p)
        for (int q = 0; q < nn; ++q) Hnn(p, q) = H(p, q);
    M3 A = zero3();
    V3 gd{};
    std::vector<double> c(nn);
    for (int j = 0; j < 3; ++j) {  // Hnn^-1 Hnd_j
        for (int p = 0; p < nn; ++p) c[p] = H(p, nn + j);
        if (!spd_solve(Hnn, c.data())) {
            fit->gate = "rejected: singular nuisance block";
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            double s = H(nn + i, nn + j);
            for (int p = 0; p < nn; ++p) s -= H(nn + i, p) * c[p];
            A[3 * i + j] = s;
        }
    }
    for (int p = 0; p < nn; ++p) c[p] = gv[p];
    if (!spd_solve(Hnn, c.data())) {
        fit->gate = "rejected: singular nuisance block";
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        double s = gv[nn + i];
        for (int p = 0; p < nn; ++p) s -= H(nn + i, p) * c[p];
        gd[i] = s;
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < i; ++j) A[3 * i + j] = A[3 * j + i] = 0.5 * (A[3 * i + j] + A[3 * j + i]);
    V3 ev;
    M3 V;
    eig3_sym(A, &ev, &V);
    const double emax = std::max({ev[0], ev[1], ev[2], 0.0});
    const V3 dyaw = bj[last] - bj[first];
    V3 d{};
    double vy = 0;
    for (int i = 0; i < 3; ++i) {
        if (!(ev[i] > 1e-9 * emax) || !(ev[i] > 0)) continue;
        const V3 vi = col(V, i);
        d = d + (-dot(vi, gd) / ev[i]) * vi;
        vy += dot(vi, dyaw) * dot(vi, dyaw) / ev[i];
        const double s = std::sqrt(ev[i]);
        for (int q = 0; q < 3; ++q) prior->U[3 * prior->rank + q] = s * vi[q];
        prior->A = prior->A + ev[i] * outer(vi, vi);
        ++prior->rank;
    }
    prior->mu = bg + d;
    prior->dyaw = dyaw;
    prior->valid = prior->rank > 0;
    fit->rank = prior->rank;
    fit->yaw_sigma_heading_deg = std::sqrt(vy) * kRadToDeg;
    // the heading change over the scan the source asks of this b_g
    *drift_deg = dot(dyaw, d) * kRadToDeg;
    if (!prior->valid) {
        fit->gate = "rejected: the heading does not inform b_g";
        return false;
    }
    return true;
}

}  // namespace holoscan_core
