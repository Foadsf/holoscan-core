// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/marker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "marker_dict.hpp"

namespace holoscan_core {
namespace {

struct Pt {
    double x, y;
};

Pt operator-(Pt a, Pt b) { return {a.x - b.x, a.y - b.y}; }
Pt operator+(Pt a, Pt b) { return {a.x + b.x, a.y + b.y}; }
Pt operator*(double s, Pt a) { return {s * a.x, s * a.y}; }
double cross(Pt a, Pt b) { return a.x * b.y - a.y * b.x; }
double len(Pt a) { return std::sqrt(a.x * a.x + a.y * a.y); }

struct Img {
    const uint8_t* p;
    int w, h, stride;
    double at(double x, double y) const {  // bilinear, clamped to the image
        x = std::min(std::max(x, 0.0), w - 1.0);
        y = std::min(std::max(y, 0.0), h - 1.0);
        const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
        const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
        const double fx = x - x0, fy = y - y0;
        const uint8_t* r0 = p + static_cast<size_t>(y0) * stride;
        const uint8_t* r1 = p + static_cast<size_t>(y1) * stride;
        return (1 - fy) * ((1 - fx) * r0[x0] + fx * r0[x1]) + fy * ((1 - fx) * r1[x0] + fx * r1[x1]);
    }
    bool inside(Pt q, double m = 0) const { return q.x >= -m && q.y >= -m && q.x <= w - 1 + m && q.y <= h - 1 + m; }
};

// Projective map of the unit square onto a quad: (0,0)->q0, (1,0)->q1, (1,1)->q2, (0,1)->q3 (Heckbert 1989).
struct SquareToQuad {
    double a, b, c, d, e, f, g, hh;
    bool ok = false;
    explicit SquareToQuad(const Pt q[4]) {
        const double sx = q[0].x - q[1].x + q[2].x - q[3].x, sy = q[0].y - q[1].y + q[2].y - q[3].y;
        const double dx1 = q[1].x - q[2].x, dx2 = q[3].x - q[2].x, dy1 = q[1].y - q[2].y, dy2 = q[3].y - q[2].y;
        const double den = dx1 * dy2 - dx2 * dy1;
        if (std::fabs(den) < 1e-12) return;
        g = (sx * dy2 - dx2 * sy) / den;
        hh = (dx1 * sy - sx * dy1) / den;
        a = q[1].x - q[0].x + g * q[1].x;
        b = q[3].x - q[0].x + hh * q[3].x;
        c = q[0].x;
        d = q[1].y - q[0].y + g * q[1].y;
        e = q[3].y - q[0].y + hh * q[3].y;
        f = q[0].y;
        ok = true;
    }
    Pt map(double u, double v) const {
        const double z = g * u + hh * v + 1.0;
        return {(a * u + b * v + c) / z, (d * u + e * v + f) / z};
    }
};

double shoelace(const Pt* q, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += cross(q[i], q[(i + 1) % n]);
    return 0.5 * s;
}

std::vector<Pt> convex_hull(std::vector<Pt> p) {  // Andrew's monotone chain
    std::sort(p.begin(), p.end(), [](Pt a, Pt b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    if (p.size() < 3) return p;
    std::vector<Pt> h(2 * p.size());
    size_t k = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        while (k >= 2 && cross(h[k - 1] - h[k - 2], p[i] - h[k - 2]) <= 0) --k;
        h[k++] = p[i];
    }
    for (size_t i = p.size() - 1, t = k + 1; i > 0; --i) {
        while (k >= t && cross(h[k - 1] - h[k - 2], p[i - 1] - h[k - 2]) <= 0) --k;
        h[k++] = p[i - 1];
    }
    h.resize(k - 1);
    return h;
}

// Four hull points spanning the largest quadrilateral: the farthest pair, then the farthest point on each side.
bool quad_from_hull(const std::vector<Pt>& hull, Pt q[4]) {
    const size_t n = hull.size();
    if (n < 4) return false;
    size_t ia = 0, ic = 0;
    double best = -1;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            const Pt d = hull[i] - hull[j];
            const double dd = d.x * d.x + d.y * d.y;
            if (dd > best) {
                best = dd;
                ia = i;
                ic = j;
            }
        }
    const Pt A = hull[ia], C = hull[ic], ac = C - A;
    double bmax = 0, dmin = 0;
    size_t ib = n, id = n;
    for (size_t i = 0; i < n; ++i) {
        const double s = cross(ac, hull[i] - A);
        if (s > bmax) {
            bmax = s;
            ib = i;
        }
        if (s < dmin) {
            dmin = s;
            id = i;
        }
    }
    if (ib == n || id == n) return false;
    q[0] = A;
    q[1] = hull[ib];
    q[2] = C;
    q[3] = hull[id];
    if (shoelace(q, 4) < 0) std::swap(q[1], q[3]);  // clockwise in the image (y down)
    return true;
}

struct Line {  // point + unit direction
    Pt p, d;
};

bool intersect(const Line& a, const Line& b, Pt* out) {
    const double den = cross(a.d, b.d);
    if (std::fabs(den) < 1e-9) return false;
    const double t = cross(b.p - a.p, b.d) / den;
    *out = a.p + t * a.d;
    return true;
}

// Sub-pixel edges: along each side, profiles across the edge from reach_in inside to reach_out outside; the edge is
// the centroid of the dark-to-light gradient, which a symmetric blur of the step leaves in place however wide the
// blur is, as long as the window holds the whole ramp. (The midpoint between the window's own min and max does not:
// on a ramp wider than the window it sits at the window centre, so a blurred edge stayed where the threshold put it,
// and motion blur sheared the corners.) Only the positive gradient counts, which ignores the code bits inside the
// border and dark squares beyond the quiet zone. A total-least-squares line through the edge points; corners where
// neighbouring lines meet.
bool refine_corners(const Img& im, Pt q[4], double reach_in, double reach_out) {
    Pt cen{0, 0};
    for (int i = 0; i < 4; ++i) cen = cen + 0.25 * q[i];
    Line lines[4];
    for (int i = 0; i < 4; ++i) {
        const Pt a = q[i], b = q[(i + 1) % 4];
        const double L = len(b - a);
        if (L < 4) return false;
        const Pt dir = (1.0 / L) * (b - a);
        Pt nrm{-dir.y, dir.x};
        const Pt mid = 0.5 * (a + b);
        if (nrm.x * (cen.x - mid.x) + nrm.y * (cen.y - mid.y) > 0) nrm = -1.0 * nrm;  // outwards
        std::vector<Pt> pts;
        const int ns = std::max(6, std::min(40, static_cast<int>(L / 2)));
        const double step = 0.25;
        const int n_in = std::max(4, static_cast<int>(std::ceil(reach_in / step)));
        const int n_out = std::max(4, static_cast<int>(std::ceil(reach_out / step)));
        std::vector<double> prof(static_cast<size_t>(n_in + n_out + 1)), g(static_cast<size_t>(n_in + n_out));
        for (int k = 0; k < ns; ++k) {
            const double t = 0.15 + 0.7 * (k + 0.5) / ns;
            const Pt p = a + t * (b - a);
            double lo = 1e9, hi = -1e9;
            for (int j = -n_in; j <= n_out; ++j) {
                const Pt s = p + (step * j) * nrm;
                const double v = im.at(s.x, s.y);
                prof[static_cast<size_t>(j + n_in)] = v;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            if (hi - lo < 20) continue;
            double gmax = 0;
            for (size_t j = 0; j < g.size(); ++j) gmax = std::max(gmax, g[j] = prof[j + 1] - prof[j]);
            if (gmax <= 0) continue;
            const double floor_g = 0.2 * gmax;  // ignore noise on the flats
            double sw = 0, sx = 0;
            for (size_t j = 0; j < g.size(); ++j)
                if (g[j] > floor_g) {
                    const double w = g[j] - floor_g;
                    sw += w;
                    sx += w * step * (static_cast<double>(j) - n_in + 0.5);
                }
            if (sw > 0) pts.push_back(p + (sx / sw) * nrm);
        }
        if (pts.size() < 4) return false;
        Pt m{0, 0};
        for (const Pt& p : pts) m = m + (1.0 / pts.size()) * p;
        double sxx = 0, sxy = 0, syy = 0;
        for (const Pt& p : pts) {
            const Pt d = p - m;
            sxx += d.x * d.x;
            sxy += d.x * d.y;
            syy += d.y * d.y;
        }
        const double ang = 0.5 * std::atan2(2 * sxy, sxx - syy);
        lines[i] = {m, {std::cos(ang), std::sin(ang)}};
    }
    Pt r[4];
    for (int i = 0; i < 4; ++i) {
        if (!intersect(lines[(i + 3) % 4], lines[i], &r[i])) return false;
        if (len(r[i] - q[i]) > reach_out + 1.5) return false;
    }
    std::copy(r, r + 4, q);
    return true;
}

struct DictView {
    int n, corr, count;
    const uint64_t* codes;
};

DictView dict_of(MarkerDict d) {
    if (d == MarkerDict::k5x5_100)
        return {marker_dict::k5x5_100Bits, marker_dict::k5x5_100Correction, marker_dict::k5x5_100Count,
                marker_dict::k5x5_100};
    return {marker_dict::k4x4_50Bits, marker_dict::k4x4_50Correction, marker_dict::k4x4_50Count, marker_dict::k4x4_50};
}

int popcount64(uint64_t v) {
    int c = 0;
    for (; v; v &= v - 1) ++c;
    return c;
}

// Reads the cell grid with q[0] as the top-left corner; returns false when the border is not dark or the quiet
// zone not light.
bool read_code(const Img& im, const Pt q[4], int n, uint64_t* code) {
    const SquareToQuad H(q);
    if (!H.ok) return false;
    const int G = n + 2;
    auto cell = [&](double r, double c) {
        double s = 0;
        for (int a = -1; a <= 1; ++a)
            for (int b = -1; b <= 1; ++b) {
                const Pt p = H.map((c + 0.5 + 0.22 * b) / G, (r + 0.5 + 0.22 * a) / G);
                s += im.at(p.x, p.y);
            }
        return s / 9.0;
    };
    double black = 0, white = 0;
    int nb = 0, nw = 0, outside = 0;
    std::vector<double> border;
    for (int i = 0; i < G; ++i) {
        const int rc[4][2] = {{0, i}, {G - 1, i}, {i, 0}, {i, G - 1}};
        for (const auto& x : rc) {
            if ((x[0] == 0 || x[0] == G - 1) && (x[1] == 0 || x[1] == G - 1) && x != rc[0] && x != rc[1]) continue;
            border.push_back(cell(x[0], x[1]));
        }
        const int qz[4][2] = {{-1, i}, {G, i}, {i, -1}, {i, G}};
        for (const auto& x : qz) {
            const Pt p = H.map((x[1] + 0.5) / G, (x[0] + 0.5) / G);
            if (!im.inside(p)) {
                ++outside;
                continue;
            }
            white += cell(x[0], x[1]);
            ++nw;
        }
    }
    for (double v : border) black += v;
    nb = static_cast<int>(border.size());
    if (outside > 2 * G || nw == 0 || nb == 0) return false;
    black /= nb;
    white /= nw;
    if (white - black < 25) return false;
    const double thr = 0.5 * (black + white);
    int bad = 0;
    for (double v : border) bad += v > thr;
    if (bad > nb / 8) return false;
    uint64_t v = 0;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            if (cell(r + 1, c + 1) > thr) v |= uint64_t(1) << (r * n + c);
    *code = v;
    return true;
}

}  // namespace

bool parse_marker_dict(const std::string& name, MarkerDict* out) {
    if (name == "4x4_50") *out = MarkerDict::k4x4_50;
    else if (name == "5x5_100") *out = MarkerDict::k5x5_100;
    else return false;
    return true;
}

std::vector<MarkerDetection> detect_markers(const uint8_t* img, int w, int h, int stride, MarkerDict dict,
                                            double min_side_px) {
    std::vector<MarkerDetection> out;
    if (!img || w < 16 || h < 16 || stride < w) return out;
    const Img im{img, w, h, stride};
    const DictView dv = dict_of(dict);
    const size_t W1 = static_cast<size_t>(w) + 1;
    // CO-20: the integral image was uint32_t; for images ~8000 px wide the summed
    // area (radius ~ w/25, area * 255) exceeds 2^32 and wraps, breaking the mask.
    std::vector<uint64_t> ii(W1 * (h + 1), 0);
    for (int y = 0; y < h; ++y) {
        uint64_t row = 0;
        const uint8_t* src = img + static_cast<size_t>(y) * stride;
        for (int x = 0; x < w; ++x) {
            row += src[x];
            ii[(y + 1) * W1 + x + 1] = ii[y * W1 + x + 1] + row;
        }
    }
    std::vector<uint8_t> dark(static_cast<size_t>(w) * h);
    std::vector<int32_t> label(static_cast<size_t>(w) * h);
    std::vector<int32_t> stack;
    const int m = std::min(w, h);
    const int radii[2] = {std::max(3, m / 80), std::max(7, m / 25)};
    for (int rad : radii) {
        for (int y = 0; y < h; ++y) {
            const int y0 = std::max(0, y - rad), y1 = std::min(h, y + rad + 1);
            for (int x = 0; x < w; ++x) {
                const int x0 = std::max(0, x - rad), x1 = std::min(w, x + rad + 1);
                const uint64_t s = ii[y1 * W1 + x1] - ii[y0 * W1 + x1] - ii[y1 * W1 + x0] + ii[y0 * W1 + x0];
                const uint64_t area = static_cast<uint64_t>(y1 - y0) * static_cast<uint64_t>(x1 - x0);
                dark[static_cast<size_t>(y) * w + x] =
                    static_cast<uint64_t>(img[static_cast<size_t>(y) * stride + x]) * area + 7 * area < s;
            }
        }
        std::fill(label.begin(), label.end(), -1);
        int next = 0;
        for (int y0 = 0; y0 < h; ++y0)
            for (int x0 = 0; x0 < w; ++x0) {
                const size_t s0 = static_cast<size_t>(y0) * w + x0;
                if (!dark[s0] || label[s0] >= 0) continue;
                // flood fill, collecting each row's leftmost and rightmost pixel
                const int lab = next++;
                stack.assign(1, static_cast<int32_t>(s0));
                label[s0] = lab;
                int xmin = x0, xmax = x0, ymin = y0, ymax = y0;
                long count = 0;
                std::vector<int> rmin, rmax;  // indexed by y - y0 (rows only grow downwards from y0)
                while (!stack.empty()) {
                    const int32_t s = stack.back();
                    stack.pop_back();
                    const int x = s % w, y = s / w;
                    ++count;
                    xmin = std::min(xmin, x);
                    xmax = std::max(xmax, x);
                    ymin = std::min(ymin, y);
                    ymax = std::max(ymax, y);
                    const size_t ry = static_cast<size_t>(y - y0);
                    if (ry >= rmin.size()) {
                        rmin.resize(ry + 1, w);
                        rmax.resize(ry + 1, -1);
                    }
                    rmin[ry] = std::min(rmin[ry], x);
                    rmax[ry] = std::max(rmax[ry], x);
                    const int nb[4][2] = {{x - 1, y}, {x + 1, y}, {x, y - 1}, {x, y + 1}};
                    for (const auto& q : nb) {
                        if (q[0] < 0 || q[1] < 0 || q[0] >= w || q[1] >= h) continue;
                        const size_t t = static_cast<size_t>(q[1]) * w + q[0];
                        if (dark[t] && label[t] < 0) {
                            label[t] = lab;
                            stack.push_back(static_cast<int32_t>(t));
                        }
                    }
                }
                const int bw = xmax - xmin + 1, bh = ymax - ymin + 1;
                if (bw < min_side_px * 0.7 || bh < min_side_px * 0.7 || bw > 0.9 * w || bh > 0.9 * h) continue;
                if (count < 2.0 * min_side_px) continue;
                std::vector<Pt> pts;
                for (size_t ry = 0; ry < rmin.size(); ++ry) {
                    if (rmax[ry] < 0) continue;
                    const double yy = static_cast<double>(y0 + static_cast<int>(ry));
                    pts.push_back({rmin[ry] - 0.5, yy - 0.5});
                    pts.push_back({rmin[ry] - 0.5, yy + 0.5});
                    pts.push_back({rmax[ry] + 0.5, yy - 0.5});
                    pts.push_back({rmax[ry] + 0.5, yy + 0.5});
                }
                const std::vector<Pt> hull = convex_hull(pts);
                Pt q[4];
                if (!quad_from_hull(hull, q)) continue;
                const double qa = shoelace(q, 4), ha = std::fabs(shoelace(hull.data(), static_cast<int>(hull.size())));
                // a loose gate here, the strict one on the refined quad below: blur rounds the blob's corners, and
                // the hull-vertex quad cuts them off, ~10 % of the area of a 30 px marker, which lost small markers
                if (qa < 0.80 * ha) continue;
                double smin = 1e9, smax = 0;
                for (int i = 0; i < 4; ++i) {
                    const double s = len(q[(i + 1) % 4] - q[i]);
                    smin = std::min(smin, s);
                    smax = std::max(smax, s);
                }
                if (smin < min_side_px || smin < 0.25 * smax) continue;
                const double cell = smin / (dv.n + 2);
                // inside: up to 0.8 of the black border; outside: 1.2 cells of quiet zone, enough for the whole ramp
                // of a few px of blur on the 4-5 px cells of small markers
                const double r_in = std::min(8.0, std::max(1.5, 0.8 * cell));
                const double r_out = std::min(10.0, std::max(2.0, 1.2 * cell));
                if (!refine_corners(im, q, r_in, r_out) || !refine_corners(im, q, r_in, r_out)) continue;
                if (std::fabs(shoelace(q, 4)) < 0.92 * ha) continue;  // the refined corners are sharp again
                int best_h = 99, best_k = 0, best_id = -1;
                for (int k = 0; k < 4; ++k) {
                    const Pt r[4] = {q[k], q[(k + 1) % 4], q[(k + 2) % 4], q[(k + 3) % 4]};
                    uint64_t code;
                    if (!read_code(im, r, dv.n, &code)) break;
                    for (int i = 0; i < dv.count; ++i) {
                        const int hd = popcount64(code ^ dv.codes[i]);
                        if (hd < best_h) {
                            best_h = hd;
                            best_k = k;
                            best_id = i;
                        }
                    }
                }
                // OpenCV's default error-correction rate (0.6 of the dictionary's capacity): the full capacity
                // decoded board clutter into ids that are not on the board on real scans
                if (best_id < 0 || best_h > static_cast<int>(0.6 * dv.corr)) continue;
                MarkerDetection det;
                det.id = best_id;
                det.hamming = best_h;
                for (int j = 0; j < 4; ++j) {
                    det.corners[j][0] = q[(j + best_k) % 4].x;
                    det.corners[j][1] = q[(j + best_k) % 4].y;
                }
                bool dup = false;
                for (MarkerDetection& o : out) {
                    if (o.id != det.id) continue;
                    const double dx = o.corners[0][0] - det.corners[0][0], dy = o.corners[0][1] - det.corners[0][1];
                    if (std::sqrt(dx * dx + dy * dy) < 0.3 * smin) {
                        dup = true;
                        if (det.hamming < o.hamming) o = det;
                        break;
                    }
                }
                if (!dup) out.push_back(det);
            }
    }
    return out;
}

namespace {

bool solve3(const double A[9], const double b[3], double x[3]) {
    const double det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
                       A[2] * (A[3] * A[7] - A[4] * A[6]);
    if (std::fabs(det) < 1e-18) return false;
    for (int c = 0; c < 3; ++c) {  // Cramer
        double M[9];
        std::memcpy(M, A, sizeof M);
        for (int r = 0; r < 3; ++r) M[3 * r + c] = b[r];
        x[c] = (M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) +
                M[2] * (M[3] * M[7] - M[4] * M[6])) / det;
    }
    return true;
}

// Ray-to-point distance as pixels: the perpendicular offset over the depth along the ray, times f.
double ray_px(const MarkerRay& r, const double X[3], double f_px) {
    const double v[3] = {X[0] - r.C[0], X[1] - r.C[1], X[2] - r.C[2]};
    const double z = v[0] * r.d[0] + v[1] * r.d[1] + v[2] * r.d[2];
    if (z <= 1e-9) return 1e9;
    const double p[3] = {v[0] - z * r.d[0], v[1] - z * r.d[1], v[2] - z * r.d[2]};
    return std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) / z * f_px;
}

}  // namespace

std::vector<MarkerEstimate> triangulate_markers(const std::vector<MarkerRay>& rays, double f_px,
                                                double min_angle_deg) {
    std::vector<int> ids;
    for (const MarkerRay& r : rays)
        if (std::find(ids.begin(), ids.end(), r.id) == ids.end()) ids.push_back(r.id);
    std::sort(ids.begin(), ids.end());
    std::vector<MarkerEstimate> out;
    for (int id : ids) {
        MarkerEstimate e;
        e.id = id;
        e.n_views = 1 << 30;
        e.min_angle_deg = 180;
        double sq = 0;
        long nsq = 0;
        bool ok = true;
        for (int k = 0; k < 4 && ok; ++k) {
            std::vector<const MarkerRay*> rs;
            for (const MarkerRay& r : rays)
                if (r.id == id && r.corner == k) rs.push_back(&r);
            double X[3] = {0, 0, 0};
            for (int it = 0; it < 8; ++it) {
                if (rs.size() < 3) {
                    ok = false;
                    break;
                }
                double A[9] = {0}, b[3] = {0};
                for (const MarkerRay* r : rs) {
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j) {
                            const double P = (i == j) - r->d[i] * r->d[j];
                            A[3 * i + j] += P;
                            b[i] += P * r->C[j];
                        }
                }
                if (!solve3(A, b, X)) {
                    ok = false;
                    break;
                }
                // a wild ray drags the first solution by pixels, so a fixed cut would drop the good rays with it:
                // cut at 4x the median residual, tightening to 3 px
                std::vector<double> res;
                for (const MarkerRay* r : rs) res.push_back(ray_px(*r, X, f_px));
                std::vector<double> sorted = res;
                std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
                const double cut = std::max(3.0, 4.0 * sorted[sorted.size() / 2]);
                std::vector<const MarkerRay*> keep;
                for (size_t i = 0; i < rs.size(); ++i)
                    if (res[i] < cut) keep.push_back(rs[i]);
                if (keep.size() == rs.size()) break;
                rs.swap(keep);
            }
            if (!ok) break;
            double amax = 0;  // widest pair of viewing directions
            for (size_t i = 0; i < rs.size(); ++i)
                for (size_t j = i + 1; j < rs.size(); ++j) {
                    const double c = rs[i]->d[0] * rs[j]->d[0] + rs[i]->d[1] * rs[j]->d[1] + rs[i]->d[2] * rs[j]->d[2];
                    amax = std::max(amax, std::acos(std::min(1.0, std::max(-1.0, c))));
                }
            amax *= 180.0 / 3.14159265358979323846;
            if (amax < min_angle_deg) {
                ok = false;
                break;
            }
            e.min_angle_deg = std::min(e.min_angle_deg, amax);
            e.n_views = std::min(e.n_views, static_cast<int>(rs.size()));
            for (const MarkerRay* r : rs) {
                const double px = ray_px(*r, X, f_px);
                sq += px * px;
                ++nsq;
            }
            std::copy(X, X + 3, e.corners[k]);
        }
        if (!ok) continue;
        e.rms_px = std::sqrt(sq / std::max(1L, nsq));
        auto dist = [&](int a, int b) {
            const double dx = e.corners[a][0] - e.corners[b][0], dy = e.corners[a][1] - e.corners[b][1],
                         dz = e.corners[a][2] - e.corners[b][2];
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        };
        double smin = 1e300, smax = 0, ssum = 0;
        for (int k = 0; k < 4; ++k) {
            const double s = dist(k, (k + 1) % 4);
            smin = std::min(smin, s);
            smax = std::max(smax, s);
            ssum += s;
        }
        e.edge = ssum / 4;
        if (e.edge <= 0) continue;
        e.side_spread = (smax - smin) / e.edge;
        const double d0 = dist(0, 2), d1 = dist(1, 3);
        e.diag_ratio = std::min(d0, d1) / std::max(d0, d1);
        out.push_back(e);
    }
    return out;
}

}  // namespace holoscan_core
