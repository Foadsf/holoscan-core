// holoscan-core: the small linear algebra the on-device pose stage needs, with no external dependency.
// 3-vectors and row-major 3x3 matrices, SO(3) exp/log, a dense matrix, a skyline (profile) Cholesky solver for
// the sparse-banded normal equations of bundle adjustment and the scale estimator, and a symmetric eigensolver.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace holoscan_core {

using V3 = std::array<double, 3>;
using M3 = std::array<double, 9>;  // row-major

inline V3 v3(double x, double y, double z) { return V3{{x, y, z}}; }
inline V3 operator+(const V3& a, const V3& b) { return V3{{a[0] + b[0], a[1] + b[1], a[2] + b[2]}}; }
inline V3 operator-(const V3& a, const V3& b) { return V3{{a[0] - b[0], a[1] - b[1], a[2] - b[2]}}; }
inline V3 operator*(double s, const V3& a) { return V3{{s * a[0], s * a[1], s * a[2]}}; }
inline V3& operator+=(V3& a, const V3& b) { a[0] += b[0]; a[1] += b[1]; a[2] += b[2]; return a; }
inline V3& operator-=(V3& a, const V3& b) { a[0] -= b[0]; a[1] -= b[1]; a[2] -= b[2]; return a; }
inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }
inline V3 cross(const V3& a, const V3& b) {
    return V3{{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
}
inline bool is_zero(const V3& a) { return a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0; }

inline M3 eye3() { return M3{{1, 0, 0, 0, 1, 0, 0, 0, 1}}; }
inline M3 zero3() { return M3{{0, 0, 0, 0, 0, 0, 0, 0, 0}}; }
inline M3 operator*(const M3& a, const M3& b) {
    M3 c;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    return c;
}
inline M3 operator+(const M3& a, const M3& b) { M3 c; for (int i = 0; i < 9; ++i) c[i] = a[i] + b[i]; return c; }
inline M3 operator-(const M3& a, const M3& b) { M3 c; for (int i = 0; i < 9; ++i) c[i] = a[i] - b[i]; return c; }
inline M3 operator*(double s, const M3& a) { M3 c; for (int i = 0; i < 9; ++i) c[i] = s * a[i]; return c; }
inline M3& operator+=(M3& a, const M3& b) { for (int i = 0; i < 9; ++i) a[i] += b[i]; return a; }
inline V3 operator*(const M3& a, const V3& v) {
    return V3{{a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
               a[6] * v[0] + a[7] * v[1] + a[8] * v[2]}};
}
inline V3 mtv(const M3& a, const V3& v) {  // a^T v
    return V3{{a[0] * v[0] + a[3] * v[1] + a[6] * v[2], a[1] * v[0] + a[4] * v[1] + a[7] * v[2],
               a[2] * v[0] + a[5] * v[1] + a[8] * v[2]}};
}
inline M3 transpose(const M3& a) { return M3{{a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}}; }
inline M3 outer(const V3& a, const V3& b) {
    return M3{{a[0] * b[0], a[0] * b[1], a[0] * b[2], a[1] * b[0], a[1] * b[1], a[1] * b[2], a[2] * b[0],
               a[2] * b[1], a[2] * b[2]}};
}
inline M3 hat(const V3& v) { return M3{{0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0}}; }
inline double trace(const M3& a) { return a[0] + a[4] + a[8]; }
inline V3 col(const M3& a, int j) { return V3{{a[j], a[3 + j], a[6 + j]}}; }

M3 so3_exp(const V3& w);
V3 so3_log(const M3& R);
double rot_angle_deg(const M3& Ra, const M3& Rb);
// Inverse of a symmetric 3x3 (returns false when singular; out untouched).
bool inv3(const M3& a, M3* out);
// Symmetric 3x3 eigen-decomposition (Jacobi): ascending eigenvalues, eigenvectors in the columns of V.
void eig3_sym(const M3& a, V3* ev, M3* V);

// Dense row-major matrix.
struct Mat {
    int rows = 0, cols = 0;
    std::vector<double> a;
    Mat() = default;
    Mat(int r, int c) : rows(r), cols(c), a(static_cast<size_t>(r) * c, 0.0) {}
    double& operator()(int i, int j) { return a[static_cast<size_t>(i) * cols + j]; }
    double operator()(int i, int j) const { return a[static_cast<size_t>(i) * cols + j]; }
};

// In-place dense Cholesky of a symmetric positive definite matrix (lower triangle used). False if not SPD.
bool cholesky(Mat* A);
void cholesky_solve(const Mat& L, double* b);

// The `k` smallest eigenpairs of a symmetric positive (semi)definite dense matrix by subspace (block inverse)
// iteration on its Cholesky factor. Eigenvalues ascending in *ev, eigenvectors in the columns of *V (n x k).
bool smallest_eigs(const Mat& S, int k, std::vector<double>* ev, Mat* V, int max_iter = 300);

// Symmetric positive definite matrix in skyline (variable-band) storage: row i keeps columns first[i]..i of the
// lower triangle. Cholesky fill stays inside that envelope, so a block-banded system with a few dense border
// rows/columns placed last factors in O(sum of squared row lengths).
class Skyline {
public:
    void init(const std::vector<int>& first);
    int size() const { return static_cast<int>(first_.size()); }
    int first(int i) const { return first_[i]; }
    const std::vector<int>& first_vector() const { return first_; }
    void zero();
    // A(i, j) += v for i >= j (the caller passes the lower-triangle element). Out-of-envelope writes are dropped
    // and counted (they indicate a structure bug).
    void add(int i, int j, double v) {
        if (j > i) { int t = i; i = j; j = t; }
        if (j < first_[i]) { ++dropped_; return; }
        a_[off_[i] + (j - first_[i])] += v;
    }
    double get(int i, int j) const {
        if (j > i) { int t = i; i = j; j = t; }
        if (j < first_[i]) return 0.0;
        return a_[off_[i] + (j - first_[i])];
    }
    double& diag(int i) { return a_[off_[i] + (i - first_[i])]; }
    bool factor();                   // in place; false when not positive definite
    void solve(double* b) const;     // after factor()
    void mul(const double* v, double* y) const;  // y = A v (before factor()), serial
    size_t dropped() const { return dropped_; }
    size_t storage() const { return a_.size(); }
    // this += o, elementwise; o must share this envelope (init from the same first)
    void accumulate(const Skyline& o) {
        for (size_t k = 0; k < a_.size(); ++k) a_[k] += o.a_[k];
        dropped_ += o.dropped_;
    }

private:
    std::vector<int> first_;
    std::vector<size_t> off_;
    std::vector<double> a_;
    size_t dropped_ = 0;
};

// Builds a skyline profile from groups of mutually coupled unknowns (every pair inside a group may be nonzero).
class ProfileBuilder {
public:
    explicit ProfileBuilder(int n) : first_(n) { for (int i = 0; i < n; ++i) first_[i] = i; }
    template <class It> void group(It b, It e) {
        int lo = 1 << 30;
        for (It k = b; k != e; ++k) if (*k < lo) lo = *k;
        for (It k = b; k != e; ++k) if (lo < first_[*k]) first_[*k] = lo;
    }
    void group(const std::vector<int>& g) { group(g.begin(), g.end()); }
    const std::vector<int>& first() const { return first_; }

private:
    std::vector<int> first_;
};

// Median and linear-interpolated percentile (numpy's default) of a copy of v.
double median(std::vector<double> v);
double percentile(std::vector<double> v, double q);

}  // namespace holoscan_core
