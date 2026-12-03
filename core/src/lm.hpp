// holoscan-core (internal): robust Levenberg-Marquardt with the 3x3 point blocks eliminated (Schur complement)
// and the reduced camera system solved by skyline Cholesky, or, for long captures, by conjugate gradients with a
// keyframe (two-grid) preconditioner. Port of sfm._robust / _Schur / _lm.
//
// A problem's unknowns are a logical vector x = [camera-side head (pt0), points (3m), camera-side tail]. Its
// residuals are 2 per observation (pixel rows, Huber-weighted on the 2-D error) followed by plain least-squares
// "extra" rows (gauge, priors, inertial). The Jacobian sparsity is fixed per problem (Structure), so the normal
// equations are accumulated directly per row without forming a sparse matrix.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <memory>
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

    // Optional coarse level (empty = none: every step factors the reduced camera system).
    //
    // Why: once tracks outlive many frames the reduced camera system is dense, and factoring it costs O(na^3) per
    // step (a 907-frame scan: 25 to 40 min of pose stage on the SM-N950F). With a coarse level, step() solves the
    // SAME reduced system by conjugate gradients, so the result is that of the direct solve; the coarse level only
    // preconditions it:
    //   M^-1 = P (P^T S P)^-1 P^T  +  (chain block of J^T W J)^-1
// Every step is the exact one: when the iteration has not reached its tolerance within its cap, that step is
// solved by factorisation instead, and after two such steps the rest of the run is (a truncated step is still a
// descent step, but it makes the run stop early: +11 % of scale on a stereo scan whose steps all hit the cap).
    // P maps `nco` coarse unknowns (the keyframes' and the global ones) to all camera columns: a coarse column maps
    // to itself, a chain column (a frame between two keyframes) interpolates its two keyframes. P^T S P is the
    // reduced camera system of the same problem with the trajectory restricted to that interpolation: every row
    // kept, points eliminated exactly, nco wide. The second term corrects each chain frame against its own rows
    // (chain columns in `chain_order`, a banded system: chain frames couple only to their neighbours).
    // Cost per step: O(rows) per CG iteration + O(nco^3) once.
    int nco = 0;
    std::vector<int> pro_off, pro_col;  // per camera column c: coarse columns pro_col[pro_off[c] .. pro_off[c + 1])
    std::vector<double> pro_w;          // and their weights
    std::vector<int> chain_order;       // per camera column: position in the chain band, -1 for a coarse column

    // filled by finalize()
    std::vector<int> obs_local;                        // position of each obs column in its track's list
    std::vector<std::vector<int>> track_cols;          // sorted camera columns coupled to each point
    std::vector<int> first;                            // skyline profile
    std::vector<int> obs_ip, ext_ip;                   // skyline row of each obs_cols / ext_cols entry
    std::vector<int> track_obs_off, track_obs;         // per track: its observations, ascending
    std::shared_ptr<Structure> coarse;                 // the problem on the coarse columns (two-level only)
    // per track, per entry of track_cols[t]: the entries of coarse->track_cols[t] it feeds, with weights
    std::vector<std::vector<int>> tmap_off, tmap_pos;
    std::vector<std::vector<double>> tmap_w;
    std::vector<int> chain_first;                      // skyline profile of the chain band
    std::vector<int> first_fill;                       // profile of the reduced system itself (direct fallback)
    int n_chain = 0;

    bool two_level() const { return nco > 0 && static_cast<int>(pro_off.size()) == na + 1; }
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
    // Two-level structures only (A's envelope then holds the rows' own couplings, not the fill of the points).
    Skyline chain;                   // chain block of A (chain_order)
    std::shared_ptr<Normal> coarse;  // P^T (normal equations) P on Structure::coarse
    std::vector<Skyline> part_A;     // scratch of build_normal: A and ga per track partition
    std::vector<std::vector<double>> part_ga;
};

void build_normal(const Structure& s, const Jacobian& J, const std::vector<double>& r, const std::vector<double>& sw,
                  Normal* N);
// Reduced camera system A + lam diag(A) - sum B C^-1 B^T, factored in *S; *rhs = -(ga - sum B C^-1 gx). On a
// two-level structure it is formed in the profile the elimination fills (the direct solve, O(na^3)).
bool reduced(const Structure& s, const Normal& N, double lam, Skyline* S, std::vector<M3>* Ci, std::vector<double>* rhs);
// Damped Gauss-Newton step in the logical layout; false when the reduced system is not positive definite.
bool step(const Structure& s, const Normal& N, double lam, std::vector<double>* dx);
// Diagonal entries of the inverse of the undamped reduced camera system at the given camera columns; false on a
// numerical failure.
bool inverse_diagonal(const Structure& s, const Normal& N, const std::vector<int>& cam_cols,
                      std::vector<double>* entries);
// The k x k block (row-major) of that inverse at the given camera columns (a covariance block); false on a numerical
// failure.
bool inverse_block(const Structure& s, const Normal& N, const std::vector<int>& cam_cols, std::vector<double>* block);

// Cap on the conjugate-gradient iterations of one solve (500). Tests lower it to force the factorisation fallback.
int& cg_iteration_cap();

struct Info {
    int iterations = 0;
    double cost = 0, lambda = 0;
    bool cancelled = false;
    int cg_iterations = 0;  // two-level structures: conjugate-gradient iterations over all steps
    int direct_steps = 0;   // ... and the steps solved by factorisation because the iteration did not converge
};

Info levenberg_marquardt(Problem& p, std::vector<double>* x, double huber_px, int max_iter,
                         const std::atomic<bool>* cancel = nullptr, double rtol = 1e-7);

}  // namespace lm
}  // namespace holoscan_core
