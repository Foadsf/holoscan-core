// holoscan-core: small dense/skyline linear algebra for the pose stage (see linalg.hpp).
// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/linalg.hpp"

#include <algorithm>
#include <cstdint>

namespace holoscan_core {

M3 so3_exp(const V3& w) {
    const double th = norm(w);
    double a, b;
    if (th < 1e-8) {
        a = 1.0 - th * th / 6.0;
        b = 0.5 - th * th / 24.0;
    } else {
        a = std::sin(th) / th;
        b = (1.0 - std::cos(th)) / (th * th);
    }
    const M3 K = hat(w);
    return eye3() + a * K + b * (K * K);
}

V3 so3_log(const M3& R) {
    double c = (trace(R) - 1.0) / 2.0;
    c = std::max(-1.0, std::min(1.0, c));
    const double th = std::acos(c);
    const V3 v{{R[7] - R[5], R[2] - R[6], R[3] - R[1]}};
    const double f = th < 1e-6 ? 0.5 + th * th / 12.0 : th / (2.0 * std::sin(th));
    return f * v;
}

double rot_angle_deg(const M3& Ra, const M3& Rb) {
    return norm(so3_log(transpose(Ra) * Rb)) * 180.0 / 3.14159265358979323846;
}

bool inv3(const M3& m, M3* out) {
    const double c00 = m[4] * m[8] - m[5] * m[7], c01 = m[5] * m[6] - m[3] * m[8], c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!(std::fabs(det) > 1e-300) || !std::isfinite(det)) return false;
    const double id = 1.0 / det;
    M3 r;
    r[0] = c00 * id;
    r[1] = (m[2] * m[7] - m[1] * m[8]) * id;
    r[2] = (m[1] * m[5] - m[2] * m[4]) * id;
    r[3] = c01 * id;
    r[4] = (m[0] * m[8] - m[2] * m[6]) * id;
    r[5] = (m[2] * m[3] - m[0] * m[5]) * id;
    r[6] = c02 * id;
    r[7] = (m[1] * m[6] - m[0] * m[7]) * id;
    r[8] = (m[0] * m[4] - m[1] * m[3]) * id;
    *out = r;
    return true;
}

// Cyclic Jacobi on a small symmetric matrix (in place): A becomes diagonal, V accumulates the rotations.
static void jacobi(Mat* A, Mat* V) {
    const int n = A->rows;
    *V = Mat(n, n);
    for (int i = 0; i < n; ++i) (*V)(i, i) = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0, tot = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = 0; q < n; ++q) {
                tot += (*A)(p, q) * (*A)(p, q);
                if (p != q) off += (*A)(p, q) * (*A)(p, q);
            }
        if (off <= 1e-30 * tot || off == 0.0) break;
        for (int p = 0; p < n - 1; ++p)
            for (int q = p + 1; q < n; ++q) {
                const double apq = (*A)(p, q);
                if (std::fabs(apq) < 1e-300) continue;
                const double theta = ((*A)(q, q) - (*A)(p, p)) / (2.0 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < n; ++k) {  // A <- A G
                    const double akp = (*A)(k, p), akq = (*A)(k, q);
                    (*A)(k, p) = c * akp - s * akq;
                    (*A)(k, q) = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {  // A <- G^T A
                    const double apk = (*A)(p, k), aqk = (*A)(q, k);
                    (*A)(p, k) = c * apk - s * aqk;
                    (*A)(q, k) = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = (*V)(k, p), vkq = (*V)(k, q);
                    (*V)(k, p) = c * vkp - s * vkq;
                    (*V)(k, q) = s * vkp + c * vkq;
                }
            }
    }
}

// Sorts the eigenpairs of a Jacobi result ascending.
static void sorted_eigs(const Mat& D, const Mat& V, std::vector<double>* ev, Mat* Vs) {
    const int n = D.rows;
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return D(a, a) < D(b, b); });
    ev->resize(n);
    *Vs = Mat(n, n);
    for (int j = 0; j < n; ++j) {
        (*ev)[j] = D(ord[j], ord[j]);
        for (int i = 0; i < n; ++i) (*Vs)(i, j) = V(i, ord[j]);
    }
}

void eig3_sym(const M3& a, V3* ev, M3* V) {
    Mat A(3, 3), W;
    for (int i = 0; i < 9; ++i) A.a[i] = a[i];
    jacobi(&A, &W);
    std::vector<double> e;
    Mat Vs;
    sorted_eigs(A, W, &e, &Vs);
    for (int i = 0; i < 3; ++i) (*ev)[i] = e[i];
    for (int i = 0; i < 9; ++i) (*V)[i] = Vs.a[i];
}

bool cholesky(Mat* A) {
    const int n = A->rows;
    for (int j = 0; j < n; ++j) {
        double s = (*A)(j, j);
        for (int k = 0; k < j; ++k) s -= (*A)(j, k) * (*A)(j, k);
        if (!(s > 0.0) || !std::isfinite(s)) return false;
        const double d = std::sqrt(s);
        (*A)(j, j) = d;
        for (int i = j + 1; i < n; ++i) {
            double t = (*A)(i, j);
            const double* ri = &A->a[static_cast<size_t>(i) * n];
            const double* rj = &A->a[static_cast<size_t>(j) * n];
            for (int k = 0; k < j; ++k) t -= ri[k] * rj[k];
            (*A)(i, j) = t / d;
        }
    }
    return true;
}

void cholesky_solve(const Mat& L, double* b) {
    const int n = L.rows;
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L(i, k) * b[k];
        b[i] = s / L(i, i);
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int k = i + 1; k < n; ++k) s -= L(k, i) * b[k];
        b[i] = s / L(i, i);
    }
}

// Modified Gram-Schmidt on the columns of W (n x k).
static void orthonormalize(Mat* W) {
    const int n = W->rows, k = W->cols;
    for (int j = 0; j < k; ++j) {
        for (int p = 0; p < j; ++p) {
            double d = 0;
            for (int i = 0; i < n; ++i) d += (*W)(i, p) * (*W)(i, j);
            for (int i = 0; i < n; ++i) (*W)(i, j) -= d * (*W)(i, p);
        }
        double s = 0;
        for (int i = 0; i < n; ++i) s += (*W)(i, j) * (*W)(i, j);
        s = std::sqrt(s);
        if (s < 1e-300) {  // degenerate column: replace by a unit vector
            for (int i = 0; i < n; ++i) (*W)(i, j) = (i == j % n) ? 1.0 : 0.0;
            --j;
            continue;
        }
        for (int i = 0; i < n; ++i) (*W)(i, j) /= s;
    }
}

bool smallest_eigs(const Mat& S, int k, std::vector<double>* ev, Mat* Vout, int max_iter) {
    const int n = S.rows;
    const int p = std::min(n, std::max(k + 4, 2 * k));  // guard vectors speed up convergence
    double dmax = 0;
    for (int i = 0; i < n; ++i) dmax = std::max(dmax, S(i, i));
    Mat L = S;
    double shift = 1e-14 * std::max(dmax, 1e-300);
    bool ok = false;
    for (int t = 0; t < 8 && !ok; ++t, shift *= 100.0) {
        L = S;
        for (int i = 0; i < n; ++i) L(i, i) += shift;
        ok = cholesky(&L);
    }
    if (!ok) return false;
    Mat W(n, p);
    uint64_t st = 0x9E3779B97F4A7C15ull;  // deterministic start
    for (auto& x : W.a) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        x = static_cast<double>(st % 2000003) / 1000001.5 - 1.0;
    }
    orthonormalize(&W);
    std::vector<double> prev(k, 0.0), col(n);
    std::vector<double> theta;
    Mat Y;
    for (int it = 0; it < max_iter; ++it) {
        for (int j = 0; j < p; ++j) {
            for (int i = 0; i < n; ++i) col[i] = W(i, j);
            cholesky_solve(L, col.data());
            for (int i = 0; i < n; ++i) W(i, j) = col[i];
        }
        orthonormalize(&W);
        // Rayleigh-Ritz: H = W^T S W
        Mat SW(n, p);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < p; ++j) {
                double s = 0;
                const double* si = &S.a[static_cast<size_t>(i) * n];
                for (int q = 0; q < n; ++q) s += si[q] * W(q, j);
                SW(i, j) = s;
            }
        Mat H(p, p), Q;
        for (int a = 0; a < p; ++a)
            for (int b = 0; b < p; ++b) {
                double s = 0;
                for (int i = 0; i < n; ++i) s += W(i, a) * SW(i, b);
                H(a, b) = s;
            }
        for (int a = 0; a < p; ++a)
            for (int b = a + 1; b < p; ++b) H(a, b) = H(b, a) = 0.5 * (H(a, b) + H(b, a));
        jacobi(&H, &Q);
        sorted_eigs(H, Q, &theta, &Y);
        Mat Wn(n, p);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < p; ++j) {
                double s = 0;
                for (int q = 0; q < p; ++q) s += W(i, q) * Y(q, j);
                Wn(i, j) = s;
            }
        W = Wn;
        bool conv = it > 2;
        for (int j = 0; j < k; ++j) {
            if (std::fabs(theta[j] - prev[j]) > 1e-13 * std::max(std::fabs(theta[j]), 1e-300) + 1e-300) conv = false;
            prev[j] = theta[j];
        }
        if (conv) break;
    }
    ev->assign(theta.begin(), theta.begin() + k);
    *Vout = Mat(n, k);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < k; ++j) (*Vout)(i, j) = W(i, j);
    return true;
}

void Skyline::init(const std::vector<int>& first) {
    first_ = first;
    const int n = static_cast<int>(first_.size());
    off_.assign(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        if (first_[i] > i) first_[i] = i;
        if (first_[i] < 0) first_[i] = 0;
        off_[i + 1] = off_[i] + static_cast<size_t>(i - first_[i] + 1);
    }
    a_.assign(off_[n], 0.0);
    dropped_ = 0;
}

void Skyline::zero() {
    std::fill(a_.begin(), a_.end(), 0.0);
    dropped_ = 0;
}

bool Skyline::factor() {
    const int n = size();
    for (int i = 0; i < n; ++i) {
        const int fi = first_[i];
        double* Li = &a_[off_[i]];
        for (int j = fi; j <= i; ++j) {
            const int fj = first_[j];
            const double* Lj = &a_[off_[j]];
            const int k0 = std::max(fi, fj);
            double s = Li[j - fi];
            const double* x = Li + (k0 - fi);
            const double* y = Lj + (k0 - fj);
            for (int k = k0; k < j; ++k) s -= *x++ * *y++;
            if (j < i) {
                Li[j - fi] = s / Lj[j - fj];
            } else {
                if (!(s > 0.0) || !std::isfinite(s)) return false;
                Li[i - fi] = std::sqrt(s);
            }
        }
    }
    return true;
}

void Skyline::solve(double* b) const {
    const int n = size();
    for (int i = 0; i < n; ++i) {
        const int fi = first_[i];
        const double* Li = &a_[off_[i]];
        double s = b[i];
        for (int k = fi; k < i; ++k) s -= Li[k - fi] * b[k];
        b[i] = s / Li[i - fi];
    }
    for (int i = n - 1; i >= 0; --i) {
        const int fi = first_[i];
        const double* Li = &a_[off_[i]];
        const double x = b[i] / Li[i - fi];
        b[i] = x;
        for (int k = fi; k < i; ++k) b[k] -= Li[k - fi] * x;
    }
}

double median(std::vector<double> v) { return percentile(std::move(v), 50.0); }

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return std::nan("");
    std::sort(v.begin(), v.end());
    const double pos = q / 100.0 * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, v.size() - 1);
    const double f = pos - static_cast<double>(lo);
    return v[lo] + (v[hi] - v[lo]) * f;
}

}  // namespace holoscan_core
