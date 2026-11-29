// holoscan-core (internal): robust Levenberg-Marquardt with the 3x3 point blocks eliminated (Schur complement)
// and the reduced camera system solved by skyline Cholesky. Port of sfm._robust / _Schur / _lm.
//
// A problem's unknowns are a logical vector x = [camera-side head (pt0), points (3m), camera-side tail]. Its
// residuals are 2 per observation (pixel rows, Huber-weighted on the 2-D error) followed by plain least-squares
// "extra" rows (gauge, priors, inertial). The Jacobian sparsity is fixed per problem (Structure), so the normal
// equations are accumulated directly per row without forming a sparse matrix.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <vector>

#include "holoscan_core/linalg.hpp"

namespace holoscan_core {
namespace lm {

struct Structure {
    int na = 0;    // camera-side unknowns (all but the points)
    int m = 0;     // points
    int pt0 = 0;   // logical index of the first point unknown
    std::vector<int> perm;  // camera index -> skyline row (identity when empty at finalize())
    std::vector<int> obs_track, obs_off{0}, obs_cols;  // per observation: camera columns (point block implied)
    std::vector<int> ext_off{0}, ext_cols;             // per extra row: camera columns
    // filled by finalize()
    std::vector<int> obs_local;                        // position of each obs column in its track's list
    std::vector<std::vector<int>> track_cols;          // sorted camera columns coupled to each point
    std::vector<int> first;                            // skyline profile

    int nobs() const { return static_cast<int>(obs_track.size()); }
    int next() const { return static_cast<int>(ext_off.size()) - 1; }
    int ncols(int o) const { return obs_off[o + 1] - obs_off[o]; }
    size_t nres() const { return 2 * static_cast<size_t>(nobs()) + next(); }
    size_t nx() const { return static_cast<size_t>(na) + 3 * static_cast<size_t>(m); }
    int logical(int c) const { return c < pt0 ? c : c + 3 * m; }
    void add_obs(int track, const int* cols, int k) {
        obs_track.push_back(track);
        obs_cols.insert(obs_cols.end(), cols, cols + k);
        obs_off.push_back(static_cast<int>(obs_cols.size()));
    }
    void add_ext(const int* cols, int k) {
        ext_cols.insert(ext_cols.end(), cols, cols + k);
        ext_off.push_back(static_cast<int>(ext_cols.size()));
    }
    void finalize();
};

struct Jacobian {
    std::vector<double> JX;  // 6 per observation: d(uv)/d(point), 2x3 row-major
    std::vector<double> Jc;  // observation o: rows 0,1 of ncols(o) values at 2*obs_off[o]
    std::vector<double> Je;  // extra row e: values at ext_off[e]
};

class Problem {
public:
    virtual ~Problem() = default;
    virtual const Structure& structure() const = 0;
    virtual void residuals(const std::vector<double>& x, std::vector<double>* r) = 0;
    // Jacobian at x, r = residuals(x) (unweighted; finite differences may use it).
    virtual void jacobian(const std::vector<double>& x, const std::vector<double>& r, Jacobian* J) = 0;
};

// Huber cost on each observation's 2-D error (first 2*nobs rows) plus 0.5 |rest|^2; sw = sqrt IRLS row weights.
double robust(const std::vector<double>& r, double k, int nobs, std::vector<double>* sw);

struct Normal {
    Skyline A;               // camera-side J^T J (skyline order)
    std::vector<double> ga;  // camera-side J^T r (skyline order)
    std::vector<M3> C;       // per point J^T J
    std::vector<V3> gx;      // per point J^T r
    std::vector<std::vector<double>> B;  // per point: coupling with its track columns, L x 3
    double dc_max = 0;
};

void build_normal(const Structure& s, const Jacobian& J, const std::vector<double>& r, const std::vector<double>& sw,
                  Normal* N);
// Reduced camera system A + lam diag(A) - sum B C^-1 B^T, factored in *S; *rhs = -(ga - sum B C^-1 gx).
bool reduced(const Structure& s, const Normal& N, double lam, Skyline* S, std::vector<M3>* Ci, std::vector<double>* rhs);
// Damped Gauss-Newton step in the logical layout; false when the reduced system is not positive definite.
bool step(const Structure& s, const Normal& N, double lam, std::vector<double>* dx);

struct Info {
    int iterations = 0;
    double cost = 0, lambda = 0;
    bool cancelled = false;
};

Info levenberg_marquardt(Problem& p, std::vector<double>* x, double huber_px, int max_iter,
                         const std::atomic<bool>* cancel = nullptr, double rtol = 1e-7);

}  // namespace lm
}  // namespace holoscan_core
