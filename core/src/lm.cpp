// holoscan-core (internal): robust LM with Schur elimination (see lm.hpp).
// SPDX-License-Identifier: Apache-2.0
#include "lm.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "parallel.hpp"

namespace holoscan_core {
namespace lm {

// Fixed, not the worker count, so the summation order (and the result) is the same on every machine. 16 copies
// of the reduced camera matrix envelope: 43 MB for scan 123348 (910 columns, 333k entries).
constexpr int kSchurPartitions = 16;

namespace {

// Where an LM solve spends its time; printed to stderr per solve with HOLOSCAN_CORE_PROFILE set.
struct Prof {
    double jac = 0, normal = 0, elim = 0, factor = 0, solve = 0, resid = 0;
    int steps = 0, cg = 0, capped = 0, direct = 0;
};
thread_local Prof g_prof;
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Appends (pos, w) to a row under construction, merging repeated columns; returns the slot.
int slot(std::vector<int>* cols, int c) {
    for (size_t i = 0; i < cols->size(); ++i)
        if ((*cols)[i] == c) return static_cast<int>(i);
    cols->push_back(c);
    return static_cast<int>(cols->size()) - 1;
}

}  // namespace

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
    obs_ip.resize(obs_cols.size());
    for (int o = 0; o < nobs(); ++o) {
        const auto& tc = track_cols[obs_track[o]];
        for (int k = obs_off[o]; k < obs_off[o + 1]; ++k) {
            obs_local[k] = static_cast<int>(std::lower_bound(tc.begin(), tc.end(), obs_cols[k]) - tc.begin());
            obs_ip[k] = perm[obs_cols[k]];
        }
    }
    ext_ip.resize(ext_cols.size());
    for (size_t k = 0; k < ext_cols.size(); ++k) ext_ip[k] = perm[ext_cols[k]];
    track_obs_off.assign(m + 1, 0);
    for (int o = 0; o < nobs(); ++o) ++track_obs_off[obs_track[o] + 1];
    for (int t = 0; t < m; ++t) track_obs_off[t + 1] += track_obs_off[t];
    track_obs.resize(nobs());
    {
        std::vector<int> fill(track_obs_off.begin(), track_obs_off.end() - 1);
        for (int o = 0; o < nobs(); ++o) track_obs[fill[obs_track[o]]++] = o;
    }
    ProfileBuilder pb(na);
    std::vector<int> g;
    if (!two_level()) {
        for (const auto& tc : track_cols) {
            g.clear();
            for (int c : tc) g.push_back(perm[c]);
            pb.group(g);
        }
    } else {
        // the reduced system is not formed: A keeps the couplings of the rows themselves
        for (int o = 0; o < nobs(); ++o) pb.group(obs_ip.begin() + obs_off[o], obs_ip.begin() + obs_off[o + 1]);
    }
    for (int e = 0; e < next(); ++e) pb.group(ext_ip.begin() + ext_off[e], ext_ip.begin() + ext_off[e + 1]);
    first = pb.first();
    if (!two_level()) return;
    {
        ProfileBuilder pf(na);
        for (const auto& tc : track_cols) {
            g.clear();
            for (int c : tc) g.push_back(perm[c]);
            pf.group(g);
        }
        for (int e = 0; e < next(); ++e) pf.group(ext_ip.begin() + ext_off[e], ext_ip.begin() + ext_off[e + 1]);
        first_fill = pf.first();
    }

    // The coarse problem's structure: every row with its camera columns replaced by the coarse columns they
    // interpolate (only its track lists and profile are used; its matrices are projected from this problem's).
    coarse = std::make_shared<Structure>();
    Structure& co = *coarse;
    co.na = nco;
    co.m = m;
    std::vector<int> row;
    auto project = [&](const std::vector<int>& cols, int k0, int k1) {
        row.clear();
        for (int k = k0; k < k1; ++k)
            for (int q = pro_off[cols[k]]; q < pro_off[cols[k] + 1]; ++q) slot(&row, pro_col[q]);
    };
    for (int o = 0; o < nobs(); ++o) {
        project(obs_cols, obs_off[o], obs_off[o + 1]);
        co.add_obs(obs_track[o], row.data(), static_cast<int>(row.size()));
    }
    for (int e = 0; e < next(); ++e) {
        project(ext_cols, ext_off[e], ext_off[e + 1]);
        co.add_ext(row.data(), static_cast<int>(row.size()));
    }
    co.finalize();
    tmap_off.assign(m, {});
    tmap_pos.assign(m, {});
    tmap_w.assign(m, {});
    for (int t = 0; t < m; ++t) {
        const auto& ct = co.track_cols[t];
        tmap_off[t].push_back(0);
        for (int c : track_cols[t]) {
            for (int q = pro_off[c]; q < pro_off[c + 1]; ++q) {
                tmap_pos[t].push_back(static_cast<int>(std::lower_bound(ct.begin(), ct.end(), pro_col[q]) - ct.begin()));
                tmap_w[t].push_back(pro_w[q]);
            }
            tmap_off[t].push_back(static_cast<int>(tmap_pos[t].size()));
        }
    }
    // The chain band: chain columns coupled by a row.
    n_chain = 0;
    for (int c = 0; c < na; ++c) n_chain = std::max(n_chain, chain_order[c] + 1);
    ProfileBuilder pc(n_chain);
    auto chain_group = [&](const std::vector<int>& cols, int k0, int k1) {
        g.clear();
        for (int k = k0; k < k1; ++k)
            if (chain_order[cols[k]] >= 0) g.push_back(chain_order[cols[k]]);
        if (g.size() > 1) pc.group(g);
    };
    for (int o = 0; o < nobs(); ++o) chain_group(obs_cols, obs_off[o], obs_off[o + 1]);
    for (int e = 0; e < next(); ++e) chain_group(ext_cols, ext_off[e], ext_off[e + 1]);
    chain_first = pc.first();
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

namespace {

// Two-level: the coarse normal equations P^T [A, B; B^T, C] P and the chain band, from the fine ones.
void project_two_level(const Structure& s, Normal* N) {
    const Structure& co = *s.coarse;
    if (!N->coarse) N->coarse = std::make_shared<Normal>();
    Normal& Nc = *N->coarse;
    Nc.A.init(co.first);
    Nc.A.zero();
    N->chain.init(s.chain_first);
    N->chain.zero();
    std::vector<int> col_of(s.na);  // skyline row -> camera column
    for (int c = 0; c < s.na; ++c) col_of[s.perm[c]] = c;
    for (int i = 0; i < s.na; ++i) {
        const int ci = col_of[i], ki = s.chain_order[ci];
        for (int j = N->A.first(i); j <= i; ++j) {
            const double a = N->A.get(i, j);
            if (a == 0.0) continue;
            const int cj = col_of[j], kj = s.chain_order[cj];
            if (ki >= 0 && kj >= 0) N->chain.add(std::max(ki, kj), std::min(ki, kj), a);
            // Ac(p, q) = sum over the FULL symmetric A of w_ip w_jq A_ij, stored for p >= q
            for (int p = s.pro_off[ci]; p < s.pro_off[ci + 1]; ++p)
                for (int q = s.pro_off[cj]; q < s.pro_off[cj + 1]; ++q) {
                    const int cp = s.pro_col[p], cq = s.pro_col[q];
                    if (i == j && cq > cp) continue;  // a diagonal entry: each unordered pair once
                    const double v = a * s.pro_w[p] * s.pro_w[q];
                    Nc.A.add(std::max(cp, cq), std::min(cp, cq), i != j && cp == cq ? 2.0 * v : v);
                }
        }
    }
    Nc.B.resize(s.m);
    for (int t = 0; t < s.m; ++t) {
        std::vector<double>& Bc = Nc.B[t];
        Bc.assign(3 * co.track_cols[t].size(), 0.0);
        const std::vector<double>& B = N->B[t];
        const std::vector<int>& off = s.tmap_off[t];
        for (size_t a = 0; a + 1 < off.size(); ++a)
            for (int q = off[a]; q < off[a + 1]; ++q) {
                const double w = s.tmap_w[t][q];
                double* bl = &Bc[3 * static_cast<size_t>(s.tmap_pos[t][q])];
                bl[0] += w * B[3 * a];
                bl[1] += w * B[3 * a + 1];
                bl[2] += w * B[3 * a + 2];
            }
    }
    Nc.C = N->C;  // the point blocks do not depend on the camera columns
    Nc.gx = N->gx;
    Nc.dc_max = N->dc_max;
    Nc.ga.assign(co.na, 0.0);  // the caller's right-hand sides go through TwoLevel::precond
}

}  // namespace
void build_normal(const Structure& s, const Jacobian& J, const std::vector<double>& r, const std::vector<double>& sw,
                  Normal* N) {
    N->A.init(s.first);
    N->A.zero();
    N->ga.assign(s.na, 0.0);
    N->C.assign(s.m, zero3());
    N->gx.assign(s.m, V3{});
    N->B.resize(s.m);
    for (int t = 0; t < s.m; ++t) N->B[t].assign(3 * s.track_cols[t].size(), 0.0);
    // One observation's two rows into the camera block (A, ga) and its point's blocks.
    auto add_obs = [&](int o, Skyline& A, std::vector<double>& ga, std::vector<double>& jv) {
        const int t = s.obs_track[o], nc = s.ncols(o), c0 = s.obs_off[o];
        const int* ip = &s.obs_ip[c0];
        jv.resize(nc);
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
                ga[ip[a]] += jv[a] * rr;
                for (int b = 0; b < nc; ++b)
                    if (ip[b] <= ip[a] && jv[b] != 0.0) A.add(ip[a], ip[b], jv[a] * jv[b]);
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
    };
    if (s.two_level()) {
        // Tracks in a FIXED number of contiguous partitions, each with its own camera block, summed in partition
        // order (a point's blocks belong to one partition): the result does not depend on the worker count. The
        // camera block of a two-level structure is a band, so a copy per partition is small.
        const int P = std::max(1, std::min(kSchurPartitions, s.m));
        N->part_A.resize(static_cast<size_t>(P));
        N->part_ga.resize(static_cast<size_t>(P));
        parallel_for(P, [&](int p) {
            Skyline& A = N->part_A[static_cast<size_t>(p)];
            if (A.first_vector() != s.first) A.init(s.first);
            A.zero();
            std::vector<double>& ga = N->part_ga[static_cast<size_t>(p)];
            ga.assign(s.na, 0.0);
            std::vector<double> jv;
            const int t0 = static_cast<int>(static_cast<long long>(s.m) * p / P);
            const int t1 = static_cast<int>(static_cast<long long>(s.m) * (p + 1) / P);
            for (int k = s.track_obs_off[t0]; k < s.track_obs_off[t1]; ++k) add_obs(s.track_obs[k], A, ga, jv);
        });
        for (int p = 0; p < P; ++p) {
            N->A.accumulate(N->part_A[static_cast<size_t>(p)]);
            const std::vector<double>& ga = N->part_ga[static_cast<size_t>(p)];
            for (int i = 0; i < s.na; ++i) N->ga[i] += ga[i];
        }
    } else {
        std::vector<double> jv;
        for (int o = 0; o < s.nobs(); ++o) add_obs(o, N->A, N->ga, jv);
    }
    const size_t e0 = 2 * static_cast<size_t>(s.nobs());
    for (int e = 0; e < s.next(); ++e) {
        const double w = sw[e0 + e];
        const double rr = w * r[e0 + e];
        const int k0 = s.ext_off[e], nc = s.ext_off[e + 1] - k0;
        for (int a = 0; a < nc; ++a) {
            const double va = w * J.Je[k0 + a];
            if (va == 0.0) continue;
            const int ia = s.ext_ip[k0 + a];
            N->ga[ia] += va * rr;
            for (int b = 0; b < nc; ++b) {
                const int ib = s.ext_ip[k0 + b];
                const double vb = w * J.Je[k0 + b];
                if (ib <= ia && vb != 0.0) N->A.add(ia, ib, va * vb);
            }
        }
    }
    double dmax = 0;
    for (const auto& C : N->C) dmax = std::max({dmax, C[0], C[4], C[8]});
    N->dc_max = std::max(dmax, 1e-9);
    if (s.two_level()) project_two_level(s, N);
}

namespace {

// reduced() on a camera block A0 (N.A, or N.A copied into a wider profile).
bool reduced_on(const Structure& s, const Normal& N, const Skyline& A0, double lam, Skyline* S, std::vector<M3>* Ci,
                std::vector<double>* rhs) {
    const double t_r0 = now_ms();
    *S = A0;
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
    const double t_f = now_ms();
    const bool fok = S->factor();
    g_prof.factor += now_ms() - t_f;
    g_prof.elim += t_f - t_r0;
    return fok;
}

// The reduced camera system of a two-level structure, formed and factored (the direct solve): N.A copied into the
// profile the elimination fills.
bool reduced_filled(const Structure& s, const Normal& N, double lam, Skyline* S, std::vector<M3>* Ci,
                    std::vector<double>* rhs) {
    Skyline A0;
    A0.init(s.first_fill);
    A0.zero();
    for (int i = 0; i < s.na; ++i)
        for (int j = std::max(N.A.first(i), s.first_fill[i]); j <= i; ++j) A0.add(i, j, N.A.get(i, j));
    return reduced_on(s, N, A0, lam, S, Ci, rhs);
}

}  // namespace

bool reduced(const Structure& s, const Normal& N, double lam, Skyline* S, std::vector<M3>* Ci, std::vector<double>* rhs) {
    if (s.two_level()) return reduced_filled(s, N, lam, S, Ci, rhs);
    return reduced_on(s, N, N.A, lam, S, Ci, rhs);
}

// ----------------------------------------------------------------------------------------------- two-level solve
namespace {

// What a two-level step keeps between its conjugate-gradient iterations. Vectors are in skyline order.
struct TwoLevel {
    const Structure& s;
    const Normal& N;
    double lam = 0;
    Skyline coarse, chain;                // factored: P^T S P and the damped chain band
    std::vector<M3> Ci;                   // inverted damped point blocks
    std::vector<int> ip_off, ip;          // per point: skyline rows of its track columns
    std::vector<double> rc, tc;           // scratch
    std::vector<std::vector<double>> part;

    TwoLevel(const Structure& s_, const Normal& N_) : s(s_), N(N_) {}

    bool factor(double lambda) {
        lam = lambda;
        std::vector<double> rhs;
        if (!reduced(*s.coarse, *N.coarse, lam, &coarse, &Ci, &rhs)) return false;
        chain = N.chain;
        for (int i = 0; i < s.n_chain; ++i) {
            const double d = chain.diag(i);
            chain.diag(i) += lam * std::max(d, 1e-9);
        }
        if (!chain.factor()) return false;
        if (ip_off.empty()) {
            ip_off.assign(1, 0);
            for (int t = 0; t < s.m; ++t) {
                for (int c : s.track_cols[t]) ip.push_back(s.perm[c]);
                ip_off.push_back(static_cast<int>(ip.size()));
            }
        }
        return true;
    }

    // y += sign * sum over points of B_t C_t^-1 (B_t^T v), or with px (3 per point) of B_t C_t^-1 px_t. Points go
    // into a FIXED number of contiguous partitions, each with its own accumulator, summed in partition order: the
    // result does not depend on the worker count. Each point's block B_t is read twice in a row (it stays in the
    // cache): the product is bound by memory traffic, and a precomputed B_t C_t^-1 would double it.
    void points_mul(const double* v, const double* px, double sign, double* y) {
        const int P = std::max(1, std::min(kSchurPartitions, s.m));
        part.resize(static_cast<size_t>(P));
        parallel_for(P, [&](int p) {
            std::vector<double>& acc = part[static_cast<size_t>(p)];
            acc.assign(s.na, 0.0);
            const int t0 = static_cast<int>(static_cast<long long>(s.m) * p / P);
            const int t1 = static_cast<int>(static_cast<long long>(s.m) * (p + 1) / P);
            for (int t = t0; t < t1; ++t) {
                const int* rows = &ip[ip_off[t]];
                const int L = ip_off[t + 1] - ip_off[t];
                const double* B = N.B[t].data();
                double b[3] = {0, 0, 0};
                if (px) {
                    for (int k = 0; k < 3; ++k) b[k] = px[3 * t + k];
                } else {
                    for (int a = 0; a < L; ++a) {
                        const double d = v[rows[a]];
                        b[0] += B[3 * a] * d;
                        b[1] += B[3 * a + 1] * d;
                        b[2] += B[3 * a + 2] * d;
                    }
                }
                const M3& Q = Ci[t];
                const double q[3] = {Q[0] * b[0] + Q[1] * b[1] + Q[2] * b[2], Q[3] * b[0] + Q[4] * b[1] + Q[5] * b[2],
                                     Q[6] * b[0] + Q[7] * b[1] + Q[8] * b[2]};
                for (int a = 0; a < L; ++a) acc[rows[a]] += B[3 * a] * q[0] + B[3 * a + 1] * q[1] + B[3 * a + 2] * q[2];
            }
        });
        for (int p = 0; p < P; ++p) {
            const std::vector<double>& acc = part[static_cast<size_t>(p)];
            for (int i = 0; i < s.na; ++i) y[i] += sign * acc[i];
        }
    }

    // y = S v, S = A + lam D - B C^-1 B^T the damped reduced camera system, without forming it.
    void schur_mul(const double* v, double* y) {
        N.A.mul(v, y);
        for (int i = 0; i < s.na; ++i) y[i] += lam * std::max(N.A.get(i, i), 1e-9) * v[i];
        points_mul(v, nullptr, -1.0, y);
    }

    // z = M^-1 r = P (P^T S P)^-1 P^T r + (chain band)^-1 r_chain
    void precond(const double* r, double* z) {
        rc.assign(s.nco, 0.0);
        tc.assign(s.n_chain, 0.0);
        for (int c = 0; c < s.na; ++c) {
            const double rv = r[s.perm[c]];
            for (int k = s.pro_off[c]; k < s.pro_off[c + 1]; ++k) rc[s.pro_col[k]] += s.pro_w[k] * rv;
            if (s.chain_order[c] >= 0) tc[s.chain_order[c]] = rv;
        }
        coarse.solve(rc.data());
        if (s.n_chain) chain.solve(tc.data());
        for (int c = 0; c < s.na; ++c) {
            double v = s.chain_order[c] >= 0 ? tc[s.chain_order[c]] : 0.0;
            for (int k = s.pro_off[c]; k < s.pro_off[c + 1]; ++k) v += s.pro_w[k] * rc[s.pro_col[k]];
            z[s.perm[c]] = v;
        }
    }

    // Preconditioned conjugate gradients on S x = b. *converged: the residual's M^-1 norm has fallen by kTol within
    // cg_iteration_cap() iterations (otherwise the caller solves by factorisation). False when S is not positive
    // along a search direction.
    static constexpr double kTol = 1e-6;
    bool pcg(const std::vector<double>& b, std::vector<double>* x, bool* converged) {
        *converged = false;
        const size_t n = static_cast<size_t>(s.na);
        x->assign(n, 0.0);
        std::vector<double> r = b, z(n), p(n), Sp(n);
        precond(r.data(), z.data());
        double rz = 0;
        for (size_t i = 0; i < n; ++i) {
            p[i] = z[i];
            rz += r[i] * z[i];
        }
        const double rz0 = rz;
        if (!(rz0 > 0.0)) {
            *converged = rz0 == 0.0;
            return *converged;
        }
        const int cap = cg_iteration_cap();
        for (int k = 0; k < cap; ++k) {
            schur_mul(p.data(), Sp.data());
            double pSp = 0;
            for (size_t i = 0; i < n; ++i) pSp += p[i] * Sp[i];
            if (!(pSp > 0.0) || !std::isfinite(pSp)) return false;
            const double alpha = rz / pSp;
            for (size_t i = 0; i < n; ++i) {
                (*x)[i] += alpha * p[i];
                r[i] -= alpha * Sp[i];
            }
            ++g_prof.cg;
            precond(r.data(), z.data());
            double rzn = 0;
            for (size_t i = 0; i < n; ++i) rzn += r[i] * z[i];
            if (!(rzn > kTol * kTol * rz0)) {
                *converged = true;
                break;
            }
            const double beta = rzn / rz;
            for (size_t i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
            rz = rzn;
        }
        return true;
    }
};


// Conjugate-gradient solves that missed their tolerance, per run, before the run turns to factorisation.
constexpr int kMaxCapped = 2;

bool step_two_level(const Structure& s, const Normal& N, double lam, std::vector<double>* dx) {
    std::vector<double> sol;
    std::vector<M3> Ci;
    bool have = false;
    if (g_prof.capped < kMaxCapped) {
        TwoLevel tl(s, N);
        if (!tl.factor(lam)) return false;
        const double t_b = now_ms();
        std::vector<double> b(s.na), px(3 * static_cast<size_t>(s.m));
        for (int t = 0; t < s.m; ++t)
            for (int k = 0; k < 3; ++k) px[3 * t + k] = N.gx[t][k];
        for (int i = 0; i < s.na; ++i) b[i] = -N.ga[i];
        tl.points_mul(nullptr, px.data(), 1.0, b.data());  // b = -(ga - B C^-1 gx)
        const bool ok = tl.pcg(b, &sol, &have);
        g_prof.solve += now_ms() - t_b;
        if (!ok) return false;
        if (have) Ci.swap(tl.Ci);
        else ++g_prof.capped;
    }
    if (!have) {
        Skyline S;
        if (!reduced_filled(s, N, lam, &S, &Ci, &sol)) return false;
        const double t_b = now_ms();
        S.solve(sol.data());
        g_prof.solve += now_ms() - t_b;
        ++g_prof.direct;
    }
    for (int c = 0; c < s.na; ++c) (*dx)[s.logical(c)] = sol[s.perm[c]];
    for (int t = 0; t < s.m; ++t) {  // dX = -C^-1 (gx + B^T d)
        V3 v = N.gx[t];
        const auto& cols = s.track_cols[t];
        const std::vector<double>& B = N.B[t];
        for (size_t a = 0; a < cols.size(); ++a) {
            const double d = sol[s.perm[cols[a]]];
            v[0] += B[3 * a] * d;
            v[1] += B[3 * a + 1] * d;
            v[2] += B[3 * a + 2] * d;
        }
        const V3 dX = Ci[t] * v;
        for (int k = 0; k < 3; ++k) (*dx)[s.pt0 + 3 * t + k] = -dX[k];
    }
    return true;
}
}  // namespace

int& cg_iteration_cap() {
    static int cap = 500;
    return cap;
}

bool step(const Structure& s, const Normal& N, double lam, std::vector<double>* dx) {
    ++g_prof.steps;
    dx->assign(s.nx(), 0.0);
    if (s.two_level()) {
        if (!step_two_level(s, N, lam, dx)) return false;
    } else {
        Skyline S;
        std::vector<M3> Ci;
        std::vector<double> rhs;
        if (!reduced(s, N, lam, &S, &Ci, &rhs)) return false;
        const double t_b = now_ms();
        S.solve(rhs.data());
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
        g_prof.solve += now_ms() - t_b;
    }
    for (double v : *dx)
        if (!std::isfinite(v)) return false;
    return true;
}

bool inverse_diagonal(const Structure& s, const Normal& N, const std::vector<int>& cam_cols,
                      std::vector<double>* entries) {
    entries->assign(cam_cols.size(), NAN);
    std::vector<double> e(s.na), sol;
    if (s.two_level()) {
        TwoLevel tl(s, N);
        if (!tl.factor(0.0)) return false;
        bool all = true;
        for (size_t i = 0; i < cam_cols.size() && all; ++i) {
            std::fill(e.begin(), e.end(), 0.0);
            e[s.perm[cam_cols[i]]] = 1.0;
            if (!tl.pcg(e, &sol, &all)) return false;
            (*entries)[i] = sol[s.perm[cam_cols[i]]];
        }
        if (all) return true;
        Skyline S;  // the iteration missed its tolerance: by factorisation, all of them
        std::vector<M3> Ci;
        std::vector<double> rhs;
        if (!reduced_filled(s, N, 0.0, &S, &Ci, &rhs)) return false;
        for (size_t i = 0; i < cam_cols.size(); ++i) {
            std::fill(e.begin(), e.end(), 0.0);
            e[s.perm[cam_cols[i]]] = 1.0;
            S.solve(e.data());
            (*entries)[i] = e[s.perm[cam_cols[i]]];
        }
        return true;
    }
    Skyline S;
    std::vector<M3> Ci;
    std::vector<double> rhs;
    if (!reduced(s, N, 0.0, &S, &Ci, &rhs)) return false;
    for (size_t i = 0; i < cam_cols.size(); ++i) {
        std::fill(e.begin(), e.end(), 0.0);
        e[s.perm[cam_cols[i]]] = 1.0;
        S.solve(e.data());
        (*entries)[i] = e[s.perm[cam_cols[i]]];
    }
    return true;
}

bool inverse_block(const Structure& s, const Normal& N, const std::vector<int>& cam_cols, std::vector<double>* block) {
    const size_t k = cam_cols.size();
    block->assign(k * k, NAN);
    std::vector<double> e(s.na), sol;
    auto put = [&](size_t i, const std::vector<double>& x) {
        for (size_t j = 0; j < k; ++j) (*block)[i * k + j] = x[s.perm[cam_cols[j]]];
    };
    if (s.two_level()) {
        TwoLevel tl(s, N);
        if (!tl.factor(0.0)) return false;
        bool all = true;
        for (size_t i = 0; i < k && all; ++i) {
            std::fill(e.begin(), e.end(), 0.0);
            e[s.perm[cam_cols[i]]] = 1.0;
            if (!tl.pcg(e, &sol, &all)) return false;
            put(i, sol);
        }
        if (all) return true;
    }
    Skyline S;
    std::vector<M3> Ci;
    std::vector<double> rhs;
    if (!(s.two_level() ? reduced_filled(s, N, 0.0, &S, &Ci, &rhs) : reduced(s, N, 0.0, &S, &Ci, &rhs))) return false;
    for (size_t i = 0; i < k; ++i) {
        std::fill(e.begin(), e.end(), 0.0);
        e[s.perm[cam_cols[i]]] = 1.0;
        S.solve(e.data());
        put(i, e);
    }
    return true;
}

Info levenberg_marquardt(Problem& p, std::vector<double>* x, double huber_px, int max_iter,
                         const std::atomic<bool>* cancel, double rtol) {
    const Structure& s = p.structure();
    g_prof = Prof{};
    const double t_lm = now_ms();
    Info info;
    struct Report {
        const Structure& s;
        double t0;
        Info* info;
        ~Report() {
            info->cg_iterations = g_prof.cg;
            info->direct_steps = g_prof.direct;
            if (!std::getenv("HOLOSCAN_CORE_PROFILE")) return;
            std::fprintf(stderr,
                         "LM na %d (coarse %d) m %d nobs %d next %d | it %d steps %d cg %d direct %d total %.0f ms: jac %.0f "
                         "normal %.0f elim %.0f factor %.0f solve %.0f resid %.0f\n",
                         s.na, s.two_level() ? s.nco : s.na, s.m, s.nobs(), s.next(), info->iterations, g_prof.steps,
                         g_prof.cg, g_prof.direct, now_ms() - t0, g_prof.jac, g_prof.normal, g_prof.elim, g_prof.factor, g_prof.solve,
                         g_prof.resid);
        }
    };
    const Report report{s, t_lm, &info};
    std::vector<double> r, sw, rn, swn, dx, xn(x->size());
    p.residuals(*x, &r);
    double cost = robust(r, huber_px, s.nobs(), &sw);
    double lam = 1e-4;
    Jacobian J;
    Normal N;
    int it = 0;
    for (it = 0; it < max_iter; ++it) {
        if (cancel && cancel->load()) {
            info.cancelled = true;
            break;
        }
        const double t_j = now_ms();
        p.jacobian(*x, r, &J);
        const double t_n = now_ms();
        build_normal(s, J, r, sw, &N);
        g_prof.jac += t_n - t_j;
        g_prof.normal += now_ms() - t_n;
        double cost_new = 0;
        while (true) {
            if (step(s, N, lam, &dx)) {
                for (size_t i = 0; i < xn.size(); ++i) xn[i] = (*x)[i] + dx[i];
                const double t_r = now_ms();
                p.residuals(xn, &rn);
                cost_new = robust(rn, huber_px, s.nobs(), &swn);
                g_prof.resid += now_ms() - t_r;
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
