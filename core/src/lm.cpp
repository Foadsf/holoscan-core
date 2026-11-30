// holoscan-core (internal): robust LM with Schur elimination (see lm.hpp).
// SPDX-License-Identifier: Apache-2.0
#include "lm.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

#include "parallel.hpp"

namespace holoscan_core {
namespace lm {

// Fixed, not the worker count, so the summation order (and the result) is the same on every machine. 16 copies
// of the reduced camera matrix envelope: 43 MB for scan 123348 (910 columns, 333k entries).
constexpr int kSchurPartitions = 16;

void Structure::finalize() {
    if (perm.empty()) {
        perm.resize(na);
        for (int i = 0; i < na; ++i) perm[i] = i;
    }
    track_cols.assign(m, {});
    for (int o = 0; o < nobs(); ++o)
        for (int k = obs_off[o]; k < obs_off[o + 1]; ++k) track_cols[obs_track[o]].push_back(obs_cols[k]);
    for (auto& tc : track_cols) {
        std::sort(tc.begin(), tc.end());
        tc.erase(std::unique(tc.begin(), tc.end()), tc.end());
    }
    obs_local.resize(obs_cols.size());
    for (int o = 0; o < nobs(); ++o) {
        const auto& tc = track_cols[obs_track[o]];
        for (int k = obs_off[o]; k < obs_off[o + 1]; ++k)
            obs_local[k] = static_cast<int>(std::lower_bound(tc.begin(), tc.end(), obs_cols[k]) - tc.begin());
    }
    ProfileBuilder pb(na);
    std::vector<int> g;
    for (const auto& tc : track_cols) {
        g.clear();
        for (int c : tc) g.push_back(perm[c]);
        pb.group(g);
    }
    for (int e = 0; e < next(); ++e) {
        g.clear();
        for (int k = ext_off[e]; k < ext_off[e + 1]; ++k) g.push_back(perm[ext_cols[k]]);
        pb.group(g);
    }
    first = pb.first();
}

double robust(const std::vector<double>& r, double k, int nobs, std::vector<double>* sw) {
    sw->assign(r.size(), 1.0);
    double cost = 0;
    for (int o = 0; o < nobs; ++o) {
        const double e = std::hypot(r[2 * o], r[2 * o + 1]);
        cost += e <= k ? 0.5 * e * e : k * (e - 0.5 * k);
        const double w = std::sqrt(std::min(1.0, k / std::max(e, 1e-12)));
        (*sw)[2 * o] = (*sw)[2 * o + 1] = w;
    }
    for (size_t i = 2 * static_cast<size_t>(nobs); i < r.size(); ++i) cost += 0.5 * r[i] * r[i];
    return cost;
}

void build_normal(const Structure& s, const Jacobian& J, const std::vector<double>& r, const std::vector<double>& sw,
                  Normal* N) {
    N->A.init(s.first);
    N->A.zero();
    N->ga.assign(s.na, 0.0);
    N->C.assign(s.m, zero3());
    N->gx.assign(s.m, V3{});
    N->B.resize(s.m);
    for (int t = 0; t < s.m; ++t) N->B[t].assign(3 * s.track_cols[t].size(), 0.0);
    std::vector<int> ip;
    std::vector<double> jv;
    for (int o = 0; o < s.nobs(); ++o) {
        const int t = s.obs_track[o], nc = s.ncols(o), c0 = s.obs_off[o];
        ip.resize(nc);
        jv.resize(nc);
        for (int a = 0; a < nc; ++a) ip[a] = s.perm[s.obs_cols[c0 + a]];
        std::vector<double>& Bt = N->B[t];
        M3& C = N->C[t];
        V3& gx = N->gx[t];
        for (int row = 0; row < 2; ++row) {
            const double w = sw[2 * o + row];
            const double rr = w * r[2 * o + row];
            const double* jc = &J.Jc[2 * static_cast<size_t>(c0) + static_cast<size_t>(row) * nc];
            const double jx[3] = {w * J.JX[6 * o + 3 * row], w * J.JX[6 * o + 3 * row + 1], w * J.JX[6 * o + 3 * row + 2]};
            for (int a = 0; a < nc; ++a) jv[a] = w * jc[a];
            for (int a = 0; a < nc; ++a) {
                if (jv[a] == 0.0) continue;
                N->ga[ip[a]] += jv[a] * rr;
                for (int b = 0; b < nc; ++b)
                    if (ip[b] <= ip[a] && jv[b] != 0.0) N->A.add(ip[a], ip[b], jv[a] * jv[b]);
                double* bl = &Bt[3 * static_cast<size_t>(s.obs_local[c0 + a])];
                bl[0] += jv[a] * jx[0];
                bl[1] += jv[a] * jx[1];
                bl[2] += jv[a] * jx[2];
            }
            for (int i = 0; i < 3; ++i) {
                gx[i] += jx[i] * rr;
                for (int j = 0; j < 3; ++j) C[3 * i + j] += jx[i] * jx[j];
            }
        }
    }
    const size_t e0 = 2 * static_cast<size_t>(s.nobs());
    for (int e = 0; e < s.next(); ++e) {
        const double w = sw[e0 + e];
        const double rr = w * r[e0 + e];
        const int k0 = s.ext_off[e], nc = s.ext_off[e + 1] - k0;
        for (int a = 0; a < nc; ++a) {
            const double va = w * J.Je[k0 + a];
            if (va == 0.0) continue;
            const int ia = s.perm[s.ext_cols[k0 + a]];
            N->ga[ia] += va * rr;
            for (int b = 0; b < nc; ++b) {
                const int ib = s.perm[s.ext_cols[k0 + b]];
                const double vb = w * J.Je[k0 + b];
                if (ib <= ia && vb != 0.0) N->A.add(ia, ib, va * vb);
            }
        }
    }
    double dmax = 0;
    for (const auto& C : N->C) dmax = std::max({dmax, C[0], C[4], C[8]});
    N->dc_max = std::max(dmax, 1e-9);
}

bool reduced(const Structure& s, const Normal& N, double lam, Skyline* S, std::vector<M3>* Ci, std::vector<double>* rhs) {
    *S = N.A;
    for (int i = 0; i < s.na; ++i) {
        const double d = S->diag(i);
        S->diag(i) += lam * std::max(d, 1e-9);
    }
    rhs->resize(s.na);
    for (int i = 0; i < s.na; ++i) (*rhs)[i] = -N.ga[i];
    Ci->resize(s.m);
    // Point elimination, the bulk of an LM step (sum over tracks of L^2 updates, L = camera columns a track
    // touches). Tracks go into a FIXED number of contiguous partitions, each accumulating into its own copy of the
    // envelope, summed in partition order afterwards: the result does not depend on the worker count.
    const int P = std::max(1, std::min(kSchurPartitions, s.m));
    std::vector<Skyline> Sp(static_cast<size_t>(P));
    std::vector<std::vector<double>> rp(static_cast<size_t>(P));
    std::atomic<bool> ok{true};
    parallel_for(P, [&](int p) {
        Skyline& Sl = Sp[static_cast<size_t>(p)];
        Sl.init(S->first_vector());
        std::vector<double>& rl = rp[static_cast<size_t>(p)];
        rl.assign(s.na, 0.0);
        std::vector<double> BC;
        std::vector<int> ip;
        const int t0 = static_cast<int>(static_cast<long long>(s.m) * p / P);
        const int t1 = static_cast<int>(static_cast<long long>(s.m) * (p + 1) / P);
        for (int t = t0; t < t1 && ok.load(std::memory_order_relaxed); ++t) {
            M3 Cd = N.C[t];
            for (int k = 0; k < 3; ++k) Cd[4 * k] += lam * std::max(N.C[t][4 * k], 1e-9) + 1e-12 * N.dc_max;
            if (!inv3(Cd, &(*Ci)[t])) {
                ok = false;
                return;
            }
            const M3& Q = (*Ci)[t];
            const auto& cols = s.track_cols[t];
            const int L = static_cast<int>(cols.size());
            const std::vector<double>& B = N.B[t];
            BC.resize(3 * static_cast<size_t>(L));
            ip.resize(L);
            for (int a = 0; a < L; ++a) {
                ip[a] = s.perm[cols[a]];
                for (int j = 0; j < 3; ++j)
                    BC[3 * a + j] = B[3 * a] * Q[j] + B[3 * a + 1] * Q[3 + j] + B[3 * a + 2] * Q[6 + j];
                rl[ip[a]] += BC[3 * a] * N.gx[t][0] + BC[3 * a + 1] * N.gx[t][1] + BC[3 * a + 2] * N.gx[t][2];
            }
            for (int a = 0; a < L; ++a)
                for (int b = 0; b < L; ++b)
                    if (ip[b] <= ip[a])
                        Sl.add(ip[a], ip[b],
                               -(BC[3 * a] * B[3 * b] + BC[3 * a + 1] * B[3 * b + 1] + BC[3 * a + 2] * B[3 * b + 2]));
        }
    });
    if (!ok) return false;
    for (int p = 0; p < P; ++p) {
        S->accumulate(Sp[static_cast<size_t>(p)]);
        const std::vector<double>& rl = rp[static_cast<size_t>(p)];
        for (int i = 0; i < s.na; ++i) (*rhs)[i] += rl[i];
    }
    return S->factor();
}

bool step(const Structure& s, const Normal& N, double lam, std::vector<double>* dx) {
    Skyline S;
    std::vector<M3> Ci;
    std::vector<double> rhs;
    if (!reduced(s, N, lam, &S, &Ci, &rhs)) return false;
    S.solve(rhs.data());
    dx->assign(s.nx(), 0.0);
    for (int c = 0; c < s.na; ++c) (*dx)[s.logical(c)] = rhs[s.perm[c]];
    for (int t = 0; t < s.m; ++t) {
        V3 v = N.gx[t];
        const auto& cols = s.track_cols[t];
        const std::vector<double>& B = N.B[t];
        for (size_t a = 0; a < cols.size(); ++a) {
            const double d = rhs[s.perm[cols[a]]];
            v[0] += B[3 * a] * d;
            v[1] += B[3 * a + 1] * d;
            v[2] += B[3 * a + 2] * d;
        }
        const V3 dX = Ci[t] * v;
        for (int k = 0; k < 3; ++k) (*dx)[s.pt0 + 3 * t + k] = -dX[k];
    }
    for (double v : *dx)
        if (!std::isfinite(v)) return false;
    return true;
}

Info levenberg_marquardt(Problem& p, std::vector<double>* x, double huber_px, int max_iter,
                         const std::atomic<bool>* cancel, double rtol) {
    const Structure& s = p.structure();
    std::vector<double> r, sw, rn, swn, dx, xn(x->size());
    p.residuals(*x, &r);
    double cost = robust(r, huber_px, s.nobs(), &sw);
    double lam = 1e-4;
    Info info;
    Jacobian J;
    Normal N;
    int it = 0;
    for (it = 0; it < max_iter; ++it) {
        if (cancel && cancel->load()) {
            info.cancelled = true;
            break;
        }
        p.jacobian(*x, r, &J);
        build_normal(s, J, r, sw, &N);
        double cost_new = 0;
        while (true) {
            if (step(s, N, lam, &dx)) {
                for (size_t i = 0; i < xn.size(); ++i) xn[i] = (*x)[i] + dx[i];
                p.residuals(xn, &rn);
                cost_new = robust(rn, huber_px, s.nobs(), &swn);
                if (std::isfinite(cost_new) && cost_new < cost) break;
            }
            lam *= 4.0;
            if (lam > 1e8) {
                info.iterations = it + 1;
                info.cost = cost;
                info.lambda = lam;
                return info;
            }
        }
        x->swap(xn);
        r.swap(rn);
        sw.swap(swn);
        const bool done = cost - cost_new < rtol * cost;
        cost = cost_new;
        lam = std::max(lam / 3.0, 1e-9);
        if (done) break;
    }
    info.iterations = std::min(it + 1, max_iter);
    info.cost = cost;
    info.lambda = lam;
    return info;
}

}  // namespace lm
}  // namespace holoscan_core
