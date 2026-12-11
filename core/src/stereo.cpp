// holoscan-core: wide | tele stereo frames and metric scale from them (stereo.hpp).
// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/stereo.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "parallel.hpp"

namespace holoscan_core {

namespace {

constexpr uint32_t kMagic = 0x52545349u;  // "ISTR"
constexpr uint32_t kVersion = 1;

template <class T>
T rd(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);  // the header is little-endian, as are all targets
    return v;
}

double bilinear(const GrayImage& g, double x, double y, bool* inside) {
    if (x < 0 || y < 0 || x > g.width - 1.001 || y > g.height - 1.001) {
        *inside = false;
        return 0;
    }
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const double ax = x - x0, ay = y - y0;
    const uint8_t* r0 = g.data + static_cast<size_t>(y0) * g.stride + x0;
    const uint8_t* r1 = r0 + g.stride;
    return (1 - ay) * ((1 - ax) * r0[0] + ax * r0[1]) + ay * ((1 - ax) * r1[0] + ax * r1[1]);
}

void project(const Intrinsics& K, const V3& X, double* u, double* v) {
    const double x = X[0] / X[2], y = X[1] / X[2];
    double xd = x, yd = y;
    if (K.has_distortion()) K.distort_normalized(x, y, &xd, &yd);
    *u = K.fx * xd + K.cx;
    *v = K.fy * yd + K.cy;
}

}  // namespace

uint32_t fnv1a32(const uint8_t* p, size_t n) {
    uint32_t h = 0x811C9DC5u;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x01000193u;
    return h;
}

bool decode_stereo_header(const uint8_t* b, size_t n, StereoPairHeader* h) {
    if (!b || n < kStereoHeaderBytes) return false;
    if (rd<uint32_t>(b) != kMagic || rd<uint32_t>(b + 4) != kVersion || rd<uint32_t>(b + 60) != fnv1a32(b, 60))
        return false;
    h->seq = rd<uint32_t>(b + 8);
    h->flags = rd<uint32_t>(b + 12);
    h->wide_ts = rd<int64_t>(b + 16);
    h->tele_ts = rd<int64_t>(b + 24);
    h->process_ts = rd<int64_t>(b + 32);
    uint16_t* f[] = {&h->wide_w, &h->wide_h, &h->tele_w, &h->tele_h, &h->wide_x,
                     &h->wide_y, &h->tele_x, &h->tele_y, &h->half_w, &h->half_h};
    for (int i = 0; i < 10; ++i) *f[i] = rd<uint16_t>(b + 40 + 2 * i);
    return true;
}

bool stereo_rig_from_profile(const Json& profile, StereoRig* rig, std::string* error) {
    const Json& c = profile["cameras"]["2.tele"];
    const Json& e = profile["extrinsics"]["2.tele_from_2.wide"];
    if (!c.is_object() || !e.is_object()) {
        *error = "stereo needs a profile with cameras \"2.tele\" and extrinsics \"2.tele_from_2.wide\"";
        return false;
    }
    Intrinsics& K = rig->tele;
    K.fx = c["fx"].num(0);
    K.fy = c["fy"].num(0);
    K.cx = c["cx"].num(0);
    K.cy = c["cy"].num(0);
    const std::vector<double> d = c["dist"].numbers();
    for (size_t i = 0; i < 5 && i < d.size(); ++i) K.dist[i] = d[i];
    const Json& R = e["R"];
    const std::vector<double> t = e["t_m"].numbers();
    if (K.fx <= 0 || K.fy <= 0 || !R.is_array() || R.size() != 3 || t.size() != 3) {
        *error = "stereo profile: bad 2.tele intrinsics or 2.tele_from_2.wide";
        return false;
    }
    for (int r = 0; r < 3; ++r) {
        const std::vector<double> row = R[static_cast<size_t>(r)].numbers();
        if (row.size() != 3) {
            *error = "stereo profile: R must be 3x3";
            return false;
        }
        for (int k = 0; k < 3; ++k) rig->R[3 * r + k] = row[k];
    }
    rig->t = V3{{t[0], t[1], t[2]}};
    rig->source = profile["name"].is_string() ? profile["name"].str() : "profile";
    return true;
}

std::vector<StereoPointScale> stereo_point_scales(const GrayImage& wide, const Intrinsics& Kw, const GrayImage& tele,
                                                  const StereoRig& rig, const std::vector<V3>& X_c, double s_lo,
                                                  double s_hi, int half, double min_ncc) {
    // CO-17: s_lo <= 0 or s_hi <= s_lo made q_hi = 1/s_lo inf/negative -> a
    // degenerate search; return no scales instead of meaningless ones.
    if (!(s_lo > 0) || !(s_hi > s_lo) || !std::isfinite(s_lo) || !std::isfinite(s_hi) || half < 0 || !wide.data ||
        !tele.data || wide.width <= 0 || wide.height <= 0 || tele.width <= 0 || tele.height <= 0 || !(Kw.fx > 0) ||
        !(Kw.fy > 0))
        return {};
    std::vector<StereoPointScale> out(X_c.size());
    const int side = 2 * half + 1, ns = side * side;
    parallel_for(static_cast<int>(X_c.size()), [&](int i) {
        const V3& X = X_c[static_cast<size_t>(i)];
        if (X[2] <= 1e-6) return;
        double u0, v0;
        project(Kw, X, &u0, &v0);
        // wide patch and the normalised ray of each of its pixels
        std::vector<double> a(ns), rx(ns), ry(ns);
        bool in = true;
        double ma = 0;
        for (int k = 0; k < ns; ++k) {
            const double u = u0 + (k % side - half), v = v0 + (k / side - half);
            a[k] = bilinear(wide, u, v, &in);
            double xu, yu;
            Kw.undistort_pixel(u, v, &xu, &yu);
            rx[k] = (xu - Kw.cx) / Kw.fx;
            ry[k] = (yu - Kw.cy) / Kw.fy;
            ma += a[k];
        }
        if (!in) return;
        ma /= ns;
        double va = 0;
        for (double& x : a) {
            x -= ma;
            va += x * x;
        }
        if (va / ns < 16.0) return;  // std < 4 DN: no texture to match
        // candidates uniform in 1/s, so the tele position moves almost uniformly along the epipolar line
        auto tele_centre = [&](double s, double* u, double* v) {
            const V3 Xt = rig.R * (s * X) + rig.t;
            if (Xt[2] <= 1e-6) return false;
            project(rig.tele, Xt, u, v);
            return true;
        };
        double ua, va_, ub, vb;
        if (!tele_centre(s_lo, &ua, &va_) || !tele_centre(s_hi, &ub, &vb)) return;
        const double steps_d = std::ceil(std::hypot(ub - ua, vb - va_) / 0.5);
        const int nc = std::isfinite(steps_d) ? static_cast<int>(std::min(800.0, std::max(8.0, steps_d))) : 800;
        const double q_lo = 1.0 / s_hi, q_hi = 1.0 / s_lo;
        std::vector<double> score(nc + 1, -2.0);
        std::vector<double> b(ns);
        for (int c = 0; c <= nc; ++c) {
            const double s = 1.0 / (q_lo + (q_hi - q_lo) * c / nc), Z = s * X[2];
            bool ok = true;
            double mb = 0;
            for (int k = 0; k < ns && ok; ++k) {
                const V3 Xt = rig.R * V3{{Z * rx[k], Z * ry[k], Z}} + rig.t;
                if (Xt[2] <= 1e-6) {
                    ok = false;
                    break;
                }
                double u, v;
                project(rig.tele, Xt, &u, &v);
                b[k] = bilinear(tele, u, v, &ok);
                mb += b[k];
            }
            if (!ok) continue;
            mb /= ns;
            double sab = 0, sbb = 0;
            for (int k = 0; k < ns; ++k) {
                const double d = b[k] - mb;
                sab += a[k] * d;
                sbb += d * d;
            }
            if (sbb > 1e-9) score[c] = sab / std::sqrt(va * sbb);
        }
        const int best = static_cast<int>(std::max_element(score.begin(), score.end()) - score.begin());
        StereoPointScale& r = out[static_cast<size_t>(i)];
        r.ncc = score[best];
        if (best == 0 || best == nc || score[best] < min_ncc) return;
        // unique: the candidates within 0.05 of the peak form one lobe around it, at most 4 tele px wide (a wider
        // lobe is an edge along the epipolar line), and nothing else along the line comes that close
        const double near = score[best] - 0.05;
        int l = best, rr = best;
        while (l > 0 && score[l - 1] > near) --l;
        while (rr < nc && score[rr + 1] > near) ++rr;
        if ((rr - l) * std::hypot(ub - ua, vb - va_) / nc > 4.0) return;
        for (int c = 0; c <= nc; ++c)
            if ((c < l || c > rr) && score[c] > near) return;
        const double y0 = score[best - 1], y1 = score[best], y2 = score[best + 1];
        const double den = y0 - 2 * y1 + y2;
        const double off = den < 0 ? std::max(-0.5, std::min(0.5, 0.5 * (y0 - y2) / den)) : 0.0;
        r.s = 1.0 / (q_lo + (q_hi - q_lo) * (best + off) / nc);
        r.ok = true;
    }, 4);
    return out;
}

}  // namespace holoscan_core
