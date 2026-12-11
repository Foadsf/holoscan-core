// holoscan-core: gyro attitude, accelerometer preintegration and noise density, frame timing, lens model.
// Port of python/holoscan_core/imu.py, scale.accel_noise_density and geom.{distort,undistort}_normalized.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>

#include "checked.hpp"
#include "holoscan_core/pose.hpp"

namespace holoscan_core {

GyroIntegrator::GyroIntegrator(const std::vector<int64_t>& t_ns, const std::vector<V3>& w) {
    // CO-10: the constructor assumed w.size() == t_ns.size(); truncate to the
    // shorter stream instead of reading past it.
    const size_t n = std::min(t_ns.size(), w.size());
    t0_ns = n ? t_ns[0] : 0;
    t.resize(n);
    for (size_t k = 0; k < n; ++k) t[k] = static_cast<double>(t_ns[k] - t0_ns) * 1e-9;
    theta.resize(n ? n - 1 : 0);
    R.assign(n, eye3());
    S.assign(n, zero3());
    for (size_t k = 0; k + 1 < n; ++k) {
        const double dt = t[k + 1] - t[k];
        // Mean of the interval's end samples: Android rates are instantaneous; holding w[k] delays the attitude
        // by half a sample period, which t_d would absorb as a bias.
        theta[k] = (0.5 * dt) * (w[k] + w[k + 1]);
        R[k + 1] = R[k] * so3_exp(theta[k]);
        S[k + 1] = S[k] + (0.5 * dt) * (R[k] + R[k + 1]);
    }
}

void GyroIntegrator::locate(double ts, int* k, double* a) const {
    const int n = static_cast<int>(t.size());
    if (n < 2) {  // CO-10: n == 0 made min(i, -2) select 0 and read t[1]; n == 1 likewise
        *k = 0;
        *a = 0;
        return;
    }
    int i = static_cast<int>(std::upper_bound(t.begin(), t.end(), ts) - t.begin()) - 1;
    i = std::max(0, std::min(i, n - 2));
    const double dt = t[i + 1] - t[i];
    *k = i;
    *a = dt > 0 ? std::max(0.0, std::min(1.0, (ts - t[i]) / dt)) : 0.0;  // duplicate timestamps: dt == 0
}

M3 GyroIntegrator::rotation_s(double ts, const V3* db) const {
    if (t.size() < 2 || theta.empty() || R.empty()) return eye3();  // CO-10: empty/short stream
    int k;
    double a;
    locate(ts, &k, &a);
    M3 Rt = R[k] * so3_exp(a * theta[k]);
    if (db && !is_zero(*db)) {
        const M3 St = S[k] + a * (S[k + 1] - S[k]);
        const V3 corr = mtv(Rt, St * (*db));
        Rt = Rt * so3_exp(-1.0 * corr);
    }
    return Rt;
}

std::vector<double> FrameTiming::anchors(const GyroIntegrator& g, double t_d) const {
    std::vector<double> a(t_sensor_ns.size());
    for (int f = 0; f < n(); ++f) a[f] = anchor(g, f, t_d);
    return a;
}

FrameTiming FrameTiming::with_readout(double scale) const {
    FrameTiming r = *this;
    if (scale == 1.0 || !std::isfinite(scale)) return r;  // CO-12: llround(inf/NaN) is UB
    for (int f = 0; f < n(); ++f) {
        const double d_ns = (scale - 1.0) * skew_s[f] * 0.5e9;
        const int64_t delta = llround_clamped(std::min(std::max(d_ns, -1.0e15), 1.0e15));
        r.t_sensor_ns[f] -= delta;
        r.skew_s[f] = scale * skew_s[f];
    }
    return r;
}

V3 interp3(const std::vector<int64_t>& ts, const std::vector<V3>& v, double t_ns) {
    // CO-10: empty input read ts[0]/v[0]; mismatched sizes read past the shorter one.
    if (ts.empty() || v.empty()) return V3{};
    const size_t n = std::min(ts.size(), v.size());
    const double x = t_ns - static_cast<double>(ts[0]);
    if (x <= 0.0) return v[0];
    if (x >= static_cast<double>(ts[n - 1] - ts[0])) return v[n - 1];
    // first index with ts - ts0 > x
    size_t lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        if (static_cast<double>(ts[mid] - ts[0]) <= x) lo = mid; else hi = mid;
    }
    const double x0 = static_cast<double>(ts[lo] - ts[0]), x1 = static_cast<double>(ts[hi] - ts[0]);
    const double f = x1 > x0 ? (x - x0) / (x1 - x0) : 0.0;
    return v[lo] + f * (v[hi] - v[lo]);
}

Preint preintegrate(const GyroIntegrator& g, const std::vector<int64_t>& t_acc, const std::vector<V3>& acc,
                    int64_t ta, int64_t tb, const V3& db) {
    Preint p;
    p.dt = static_cast<double>(tb - ta) * 1e-9;
    const double nd = std::ceil(std::min(std::max(p.dt * 1000.0, 20.0), 1.0e6));
    const int n = std::isfinite(nd) ? static_cast<int>(nd) : 20;
    const double h = p.dt / n;
    std::vector<M3> Rk(n + 1);
    std::vector<V3> aw(n + 1);
    for (int k = 0; k <= n; ++k) {
        const double tk = static_cast<double>(ta) + (static_cast<double>(k) / n) * static_cast<double>(tb - ta);
        Rk[k] = g.rotation_ns(tk, &db);
        aw[k] = Rk[k] * interp3(t_acc, acc, tk);
    }
    p.alpha = p.beta = V3{};
    p.A = p.B = zero3();
    for (int k = 0; k < n; ++k) {
        p.alpha += h * p.beta + (h * h / 6.0) * (2.0 * aw[k] + aw[k + 1]);
        p.A += h * p.B + (h * h / 6.0) * (2.0 * Rk[k] + Rk[k + 1]);
        p.beta += (0.5 * h) * (aw[k] + aw[k + 1]);
        p.B += (0.5 * h) * (Rk[k] + Rk[k + 1]);
    }
    return p;
}

double accel_noise_density(const std::vector<int64_t>& t_ns, const std::vector<V3>& acc) {
    const int seg = 256;
    const double f_lo = 30.0;
    if (t_ns.size() < 2) return std::nan("");
    std::vector<double> d(t_ns.size() - 1);
    for (size_t i = 0; i + 1 < t_ns.size(); ++i) d[i] = static_cast<double>(t_ns[i + 1] - t_ns[i]);
    const double fs = 1e9 / median(d);
    const int nseg = static_cast<int>(acc.size()) / seg;
    if (nseg < 1 || fs * 0.4 <= f_lo) return std::nan("");
    V3 mean{};
    for (const auto& a : acc) mean += a;
    mean = (1.0 / acc.size()) * mean;
    const double pi = 3.14159265358979323846;
    std::vector<double> win(seg), cs(seg), sn(seg);
    double wsum = 0;
    for (int i = 0; i < seg; ++i) {
        win[i] = 0.5 - 0.5 * std::cos(2.0 * pi * i / (seg - 1));
        wsum += win[i] * win[i];
        cs[i] = std::cos(2.0 * pi * i / seg);
        sn[i] = std::sin(2.0 * pi * i / seg);
    }
    std::vector<double> band;
    for (int k = 0; k <= seg / 2; ++k) {
        const double f = k * fs / seg;
        if (f < f_lo || f > 0.4 * fs) continue;
        double pk = 0;  // sum over axes of the averaged periodogram
        for (int ax = 0; ax < 3; ++ax) {
            double acc_p = 0;
            for (int s = 0; s < nseg; ++s) {
                double m = 0;
                for (int i = 0; i < seg; ++i) m += acc[s * seg + i][ax] - mean[ax];
                m /= seg;
                double re = 0, im = 0;
                for (int i = 0; i < seg; ++i) {
                    const double x = (acc[s * seg + i][ax] - mean[ax] - m) * win[i];
                    const int idx = (k * i) % seg;
                    re += x * cs[idx];
                    im -= x * sn[idx];
                }
                acc_p += re * re + im * im;
            }
            pk += 2.0 * (acc_p / nseg) / (fs * wsum);
        }
        band.push_back(pk / 3.0);
    }
    if (band.empty()) return std::nan("");
    return std::sqrt(median(band) / 2.0);
}

void Intrinsics::distort_normalized(double x, double y, double* xd, double* yd) const {
    const double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3], k3 = dist[4];
    const double r2 = x * x + y * y;
    const double rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    *xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
    *yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
}

void Intrinsics::undistort_normalized(double xd, double yd, double* xo, double* yo) const {
    const double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3], k3 = dist[4];
    double x = xd, y = yd;
    for (int it = 0; it < 30; ++it) {
        double ux, uy;
        distort_normalized(x, y, &ux, &uy);
        const double rx = ux - xd, ry = uy - yd;
        if (std::max(std::fabs(rx), std::fabs(ry)) < 1e-15) break;
        const double r2 = x * x + y * y;
        const double rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        const double drad = 2.0 * (k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2));
        const double j11 = rad + x * x * drad + 2 * p1 * y + 6 * p2 * x;
        const double j12 = x * y * drad + 2 * p1 * x + 2 * p2 * y;
        const double j21 = j12;
        const double j22 = rad + y * y * drad + 6 * p1 * y + 2 * p2 * x;
        const double det = j11 * j22 - j12 * j21;
        if (det == 0 || !std::isfinite(det)) break;  // CO-10: division by a zero Jacobian -> inf/NaN
        x -= (j22 * rx - j12 * ry) / det;
        y -= (j11 * ry - j21 * rx) / det;
    }
    *xo = x;
    *yo = y;
}

void Intrinsics::undistort_pixel(double u, double v, double* uo, double* vo) const {
    if (!has_distortion()) {
        *uo = u;
        *vo = v;
        return;
    }
    double x, y;
    undistort_normalized((u - cx) / fx, (v - cy) / fy, &x, &y);
    *uo = x * fx + cx;
    *vo = y * fy + cy;
}

}  // namespace holoscan_core
