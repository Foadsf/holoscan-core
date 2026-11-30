// Marker detector: markers rendered under perspective (anti-aliased, blurred, noisy) must decode to their id with
// sub-pixel corners in drawing order; a textured background must give no detections. Negative control --mirror
// renders every marker mirrored, which is not a valid code, so the id checks must fail.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "../src/marker_dict.hpp"
#include "check.hpp"
#include "holoscan_core/marker.hpp"

using namespace holoscan_core;

namespace {

struct H3 {
    double m[9];
};

// Unit square -> quad (0,0)->q0, (1,0)->q1, (1,1)->q2, (0,1)->q3.
H3 square_to_quad(const double q[4][2]) {
    const double sx = q[0][0] - q[1][0] + q[2][0] - q[3][0], sy = q[0][1] - q[1][1] + q[2][1] - q[3][1];
    const double dx1 = q[1][0] - q[2][0], dx2 = q[3][0] - q[2][0], dy1 = q[1][1] - q[2][1], dy2 = q[3][1] - q[2][1];
    const double den = dx1 * dy2 - dx2 * dy1;
    const double g = (sx * dy2 - dx2 * sy) / den, h = (dx1 * sy - sx * dy1) / den;
    return {{q[1][0] - q[0][0] + g * q[1][0], q[3][0] - q[0][0] + h * q[3][0], q[0][0],
             q[1][1] - q[0][1] + g * q[1][1], q[3][1] - q[0][1] + h * q[3][1], q[0][1], g, h, 1}};
}

H3 inverse(const H3& a) {
    const double* m = a.m;
    H3 r{{m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
          m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
          m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3]}};
    return r;  // up to scale, which a homography ignores
}

struct Marker {
    int bits;            // 4 or 5
    uint64_t code;
    int id;
    double q[4][2];      // drawn TL, TR, BR, BL of the black border, in pixels
};

uint32_t lcg(uint32_t* s) {
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

// Background: smooth mid-grey texture plus blobs (dark squares without a code) to tempt the detector.
std::vector<uint8_t> render(int w, int h, const std::vector<Marker>& ms, bool mirror, double blur, double noise,
                            uint32_t seed, double motion_px = 0, double motion_deg = 0) {
    std::vector<double> f(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            f[static_cast<size_t>(y) * w + x] =
                128 + 40 * std::sin(0.07 * x + 0.3) * std::cos(0.05 * y) + 25 * std::sin(0.013 * (x + 2 * y));
    for (int b = 0; b < 6; ++b) {  // plain dark squares and frames: quads that must not decode
        uint32_t s = seed + 17 * b;
        const int x0 = static_cast<int>(lcg(&s) % (w - 60)), y0 = static_cast<int>(lcg(&s) % (h - 60));
        const int side = 25 + static_cast<int>(lcg(&s) % 30);
        for (int y = y0; y < y0 + side; ++y)
            for (int x = x0; x < x0 + side; ++x) {
                const bool frame = b % 2 && x > x0 + 6 && x < x0 + side - 7 && y > y0 + 6 && y < y0 + side - 7;
                f[static_cast<size_t>(y) * w + x] = frame ? 225 : 25;
            }
    }
    const int S = 4;  // supersampling
    for (const Marker& mk : ms) {
        const int G = mk.bits + 2;
        const H3 inv = inverse(square_to_quad(mk.q));
        double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
        for (const auto& c : mk.q) {
            xmin = std::fmin(xmin, c[0]);
            xmax = std::fmax(xmax, c[0]);
            ymin = std::fmin(ymin, c[1]);
            ymax = std::fmax(ymax, c[1]);
        }
        const double pad = (xmax - xmin) / G + 2;
        for (int y = std::max(0, static_cast<int>(ymin - pad)); y < std::min(h, static_cast<int>(ymax + pad)); ++y)
            for (int x = std::max(0, static_cast<int>(xmin - pad)); x < std::min(w, static_cast<int>(xmax + pad));
                 ++x) {
                double acc = 0;
                int hit = 0;
                for (int i = 0; i < S; ++i)
                    for (int j = 0; j < S; ++j) {
                        const double px = x - 0.5 + (j + 0.5) / S, py = y - 0.5 + (i + 0.5) / S;
                        const double* m = inv.m;
                        const double z = m[6] * px + m[7] * py + m[8];
                        const double u = (m[0] * px + m[1] * py + m[2]) / z * G, v = (m[3] * px + m[4] * py + m[5]) / z * G;
                        if (u < -1 || v < -1 || u >= G + 1 || v >= G + 1) continue;
                        ++hit;
                        double val = 230;  // quiet zone
                        if (u >= 0 && v >= 0 && u < G && v < G) {
                            int c = static_cast<int>(u), r = static_cast<int>(v);
                            if (mirror) c = G - 1 - c;
                            const bool interior = r >= 1 && c >= 1 && r <= mk.bits && c <= mk.bits;
                            val = interior && ((mk.code >> ((r - 1) * mk.bits + (c - 1))) & 1) ? 230 : 20;
                        }
                        acc += val;
                    }
                if (hit) {
                    double& p = f[static_cast<size_t>(y) * w + x];
                    p = (acc + p * (S * S - hit)) / (S * S);
                }
            }
    }
    if (blur > 0) {  // separable Gaussian
        const int r = static_cast<int>(std::ceil(3 * blur));
        std::vector<double> k(2 * r + 1), t(f.size());
        double ks = 0;
        for (int i = -r; i <= r; ++i) ks += k[i + r] = std::exp(-0.5 * i * i / (blur * blur));
        for (double& v : k) v /= ks;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double s = 0;
                for (int i = -r; i <= r; ++i) s += k[i + r] * f[static_cast<size_t>(y) * w + std::min(w - 1, std::max(0, x + i))];
                t[static_cast<size_t>(y) * w + x] = s;
            }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double s = 0;
                for (int i = -r; i <= r; ++i) s += k[i + r] * t[static_cast<size_t>(std::min(h - 1, std::max(0, y + i))) * w + x];
                f[static_cast<size_t>(y) * w + x] = s;
            }
    }
    if (motion_px > 0) {  // linear motion blur: the mean along a segment of motion_px through each pixel (bilinear)
        const double a = motion_deg * 3.14159265358979323846 / 180, ca = std::cos(a), sa = std::sin(a);
        const int ns = std::max(2, static_cast<int>(std::ceil(motion_px * 8)));
        std::vector<double> t(f.size());
        auto at = [&](double x, double y) {
            x = std::fmin(w - 1.001, std::fmax(0, x));
            y = std::fmin(h - 1.001, std::fmax(0, y));
            const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
            const double fx = x - x0, fy = y - y0;
            const double* r0 = &f[static_cast<size_t>(y0) * w + x0];
            const double* r1 = r0 + w;
            return (1 - fy) * ((1 - fx) * r0[0] + fx * r0[1]) + fy * ((1 - fx) * r1[0] + fx * r1[1]);
        };
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double s = 0;
                for (int i = 0; i < ns; ++i) {
                    const double u = motion_px * ((i + 0.5) / ns - 0.5);
                    s += at(x + u * ca, y + u * sa);
                }
                t[static_cast<size_t>(y) * w + x] = s / ns;
            }
        f.swap(t);
    }
    std::vector<uint8_t> img(f.size());
    uint32_t s = seed;
    for (size_t i = 0; i < f.size(); ++i) {
        double g = 0;  // Irwin-Hall approximation of a unit Gaussian
        for (int k = 0; k < 12; ++k) g += (lcg(&s) & 0xffff) / 65536.0;
        const double v = f[i] + noise * (g - 6);
        img[i] = static_cast<uint8_t>(std::lround(std::fmin(255, std::fmax(0, v))));
    }
    return img;
}

Marker make(int bits, int id, double cx, double cy, double side, double rot_deg, double persp) {
    Marker m{};
    m.bits = bits;
    m.id = id;
    m.code = bits == 4 ? marker_dict::k4x4_50[id] : marker_dict::k5x5_100[id];
    const double a = rot_deg * 3.14159265358979323846 / 180, c = std::cos(a), s = std::sin(a);
    const double base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    for (int k = 0; k < 4; ++k) {
        // a keystone: the top edge shrinks by persp, as a marker tilted away from the camera
        const double sc = 1 - persp * (base[k][1] < 0 ? 1 : -1) * 0.5;
        const double x = base[k][0] * sc * side / 2, y = base[k][1] * side / 2;
        m.q[k][0] = cx + c * x - s * y;
        m.q[k][1] = cy + s * x + c * y;
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    const bool mirror = check::has_flag(argc, argv, "--mirror");
    MarkerDict d;
    CHECK(parse_marker_dict("4x4_50", &d) && d == MarkerDict::k4x4_50);
    CHECK(parse_marker_dict("5x5_100", &d) && d == MarkerDict::k5x5_100);
    CHECK(!parse_marker_dict("6x6_250", &d));

    struct Case {
        double blur, noise;
        double tol;  // px, max corner error
    };
    const Case cases[] = {{0.0, 0.0, 0.15}, {0.8, 2.0, 0.25}, {1.5, 4.0, 0.4}};
    const int W = 640, H = 480;
    double worst = 0;
    int found = 0, expected = 0;
    for (const Case& cs : cases) {
        for (int dict = 0; dict < 2; ++dict) {
            const int bits = dict == 0 ? 4 : 5;
            std::vector<Marker> ms = {make(bits, 0, 140, 130, 120, 0, 0.0), make(bits, 7, 470, 140, 90, 33, 0.2),
                                      make(bits, 23, 150, 360, 70, 200, 0.35), make(bits, 41, 450, 360, 150, -100, 0.1)};
            const std::vector<uint8_t> img = render(W, H, ms, mirror, cs.blur, cs.noise, 1234u + 7 * dict);
            const auto dets = detect_markers(img.data(), W, H, W, bits == 4 ? MarkerDict::k4x4_50 : MarkerDict::k5x5_100);
            CHECK(dets.size() == ms.size());
            for (const Marker& m : ms) {
                ++expected;
                const MarkerDetection* hit = nullptr;
                for (const auto& dt : dets)
                    if (dt.id == m.id) hit = &dt;
                CHECK(hit != nullptr);
                if (!hit) continue;
                ++found;
                CHECK(hit->hamming == 0);
                double e = 0;
                for (int k = 0; k < 4; ++k)
                    e = std::fmax(e, std::hypot(hit->corners[k][0] - m.q[k][0], hit->corners[k][1] - m.q[k][1]));
                worst = std::fmax(worst, e);
                if (e > cs.tol)
                    std::printf("  blur %.1f noise %.0f dict %d id %d: corner error %.3f px > %.2f\n", cs.blur,
                                cs.noise, bits, m.id, e, cs.tol);
                CHECK(e <= cs.tol);
            }
        }
    }
    std::printf("markers found %d of %d, worst corner error %.3f px\n", found, expected, worst);

    // Small markers (30-36 px, cells of 4-5 px, as the 14 mm ChArUco markers at 0.46 m) under motion blur. A
    // corner pulled inwards along the blur shrinks the marker along the motion, by an amount that changes from view
    // to view, which triangulation turns into a sheared square. The mean signed radial error (detected minus drawn,
    // along the outward direction from the centre) must stay within 0.1 px; up to 3 px of blur every corner within
    // 0.35 px and the shear (symmetric off-diagonal of the drawn -> detected map) within 0.005, 0.01 at 5 px.
    // All 15 must be found: the 30 px one was lost to the shape gate before it moved to the refined quad.
    {
        struct Motion {
            double px, deg;
        };
        const Motion motions[] = {{0, 0}, {2.0, 0}, {3.0, 0}, {3.0, 90}, {5.0, 90}, {3.0, 30}};
        double worst_m = 0;
        for (const Motion& mo : motions) {
            for (int dict = 0; dict < 2; ++dict) {
                const int bits = dict == 0 ? 4 : 5;
                std::vector<Marker> ms;
                int id = 1;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 5; ++c, ++id)
                        ms.push_back(make(bits, id, 70 + 120 * c, 90 + 150 * r, 30 + 1.5 * c, -8 + 4.0 * r + 3 * c,
                                          0.05 * r));
                const std::vector<uint8_t> img =
                    render(W, H, ms, mirror, 0.7, 2.0, 4321u + 3 * dict, mo.px, mo.deg);
                const auto dets =
                    detect_markers(img.data(), W, H, W, bits == 4 ? MarkerDict::k4x4_50 : MarkerDict::k5x5_100);
                double rad = 0, emax = 0, shear_max = 0;
                int nc = 0, nf = 0;
                for (const Marker& m : ms) {
                    const MarkerDetection* hit = nullptr;
                    for (const auto& dt : dets)
                        if (dt.id == m.id) hit = &dt;
                    if (!hit) {
                        std::printf("    missed id %d (side %.1f px)\n", m.id, std::hypot(m.q[1][0] - m.q[0][0], m.q[1][1] - m.q[0][1]));
                        continue;
                    }
                    ++nf;
                    double cx = 0, cy = 0;
                    for (const auto& q : m.q) {
                        cx += q[0] / 4;
                        cy += q[1] / 4;
                    }
                    // shear: the symmetric off-diagonal part of the 2x2 map drawn offsets -> detected offsets
                    // (least squares over the four corners about the drawn centre); it lengthens one diagonal
                    double sxx = 0, sxy = 0, syy = 0, bxx = 0, bxy = 0, byx = 0, byy = 0;
                    for (int k = 0; k < 4; ++k) {
                        const double ox = m.q[k][0] - cx, oy = m.q[k][1] - cy, on = std::hypot(ox, oy);
                        const double ex = hit->corners[k][0] - m.q[k][0], ey = hit->corners[k][1] - m.q[k][1];
                        rad += (ex * ox + ey * oy) / on;
                        emax = std::fmax(emax, std::hypot(ex, ey));
                        ++nc;
                        sxx += ox * ox;
                        sxy += ox * oy;
                        syy += oy * oy;
                        bxx += ex * ox;
                        bxy += ex * oy;
                        byx += ey * ox;
                        byy += ey * oy;
                    }
                    const double det = sxx * syy - sxy * sxy;
                    const double a01 = (bxy * sxx - bxx * sxy) / det, a10 = (byx * syy - byy * sxy) / det;
                    shear_max = std::fmax(shear_max, std::fabs(0.5 * (a01 + a10)));
                }
                rad /= std::max(1, nc);
                worst_m = std::fmax(worst_m, emax);
                std::printf("  small markers, motion %.1f px at %.0f deg, dict %d: found %d of %zu, mean radial %+.3f px, "
                            "max corner error %.3f px, max shear %.4f\n",
                            mo.px, mo.deg, bits, nf, ms.size(), rad, emax, shear_max);
                CHECK(nf == static_cast<int>(ms.size()));
                CHECK(std::fabs(rad) <= 0.1);
                if (mo.px <= 3.0) {  // the marker-scale stage keeps frames blurred <= 2 px
                    CHECK(emax <= 0.35);
                    CHECK(shear_max <= 0.005);
                } else {  // blur wider than a cell: single corners scatter, the systematic part must stay small
                    CHECK(shear_max <= 0.01);
                }
            }
        }
        std::printf("small markers under motion blur: worst corner error %.3f px\n", worst_m);
    }

    // A bare background with dark squares and frames: nothing to find.
    const std::vector<uint8_t> bg = render(W, H, {}, false, 0.8, 3.0, 99u);
    CHECK(detect_markers(bg.data(), W, H, W, MarkerDict::k4x4_50).empty());
    CHECK(detect_markers(bg.data(), W, H, W, MarkerDict::k5x5_100).empty());

    // Stride larger than the width: the detector must not read the padding.
    {
        std::vector<Marker> ms = {make(4, 3, 320, 240, 100, 10, 0.1)};
        const std::vector<uint8_t> img = render(W, H, ms, mirror, 0.8, 2.0, 5u);
        const int stride = W + 32;
        std::vector<uint8_t> padded(static_cast<size_t>(stride) * H, 0);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) padded[static_cast<size_t>(y) * stride + x] = img[static_cast<size_t>(y) * W + x];
        const auto dets = detect_markers(padded.data(), W, H, stride, MarkerDict::k4x4_50);
        CHECK(dets.size() == 1 && dets[0].id == 3);
    }
    // Triangulation: a 60 mm marker seen from an arc of 40 views at 0.35 m (f 1000 px, 0.3 px noise) must give its
    // edge within 0.5 %. --corner-bias pushes every image corner 1 px outwards (the size bias of a detector whose
    // corners sit off the edge step; OpenCV's sub-pixel corners on the real ChArUco scans are biased -0.5 px), which
    // the 0.5 % tolerance must catch.
    {
        const bool bias = check::has_flag(argc, argv, "--corner-bias");
        const double f = 1000, E = 0.060, dist = 0.35;
        double M[4][3];  // marker in the plane z = 0, rotated 20 degrees about z, centred at (0.02, -0.01, 0)
        const double base[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}, a = 0.35;
        for (int k = 0; k < 4; ++k) {
            const double x = base[k][0] * E / 2, y = base[k][1] * E / 2;
            M[k][0] = 0.02 + std::cos(a) * x - std::sin(a) * y;
            M[k][1] = -0.01 + std::sin(a) * x + std::cos(a) * y;
            M[k][2] = 0;
        }
        auto run = [&](double span_deg, std::vector<MarkerEstimate>* est) {
            std::vector<MarkerRay> rays;
            uint32_t s = 77;
            auto gauss = [&]() {
                double g = 0;
                for (int k = 0; k < 12; ++k) g += (lcg(&s) & 0xffff) / 65536.0;
                return g - 6;
            };
            for (int v = 0; v < 40; ++v) {
                const double th = (span_deg * (v / 39.0 - 0.5)) * 3.14159265358979323846 / 180;
                const double C[3] = {dist * std::sin(th), 0.05 * std::sin(3 * th), dist * std::cos(th)};
                double z[3] = {0.02 - C[0], -0.01 - C[1], -C[2]};  // look at the marker centre
                const double zn = std::sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
                for (double& q : z) q /= zn;
                double x[3] = {z[2], 0, -z[0]};  // y_world x z, roughly horizontal
                const double xn = std::sqrt(x[0] * x[0] + x[2] * x[2]);
                x[0] /= xn;
                x[2] /= xn;
                const double y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
                double uv[4][2], cu = 0, cv = 0;
                for (int k = 0; k < 4; ++k) {
                    const double P[3] = {M[k][0] - C[0], M[k][1] - C[1], M[k][2] - C[2]};
                    const double xc = P[0] * x[0] + P[1] * x[1] + P[2] * x[2], yc = P[0] * y[0] + P[1] * y[1] + P[2] * y[2],
                                 zc = P[0] * z[0] + P[1] * z[1] + P[2] * z[2];
                    uv[k][0] = f * xc / zc;
                    uv[k][1] = f * yc / zc;
                    cu += uv[k][0] / 4;
                    cv += uv[k][1] / 4;
                }
                for (int k = 0; k < 4; ++k) {
                    double u = uv[k][0] + 0.3 * gauss(), w = uv[k][1] + 0.3 * gauss();
                    if (bias) {
                        const double ru = uv[k][0] - cu, rv = uv[k][1] - cv, rn = std::hypot(ru, rv);
                        u += ru / rn;
                        w += rv / rn;
                    }
                    MarkerRay r;
                    r.id = 0;
                    r.corner = k;
                    std::copy(C, C + 3, r.C);
                    double d[3];
                    for (int i = 0; i < 3; ++i) d[i] = u / f * x[i] + w / f * y[i] + z[i];
                    const double dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    for (int i = 0; i < 3; ++i) r.d[i] = d[i] / dn;
                    rays.push_back(r);
                }
            }
            MarkerRay junk;  // a stray ray far off must be rejected as an outlier, not bend the corner
            junk.id = 0;
            junk.corner = 2;
            junk.C[2] = dist;
            junk.d[0] = 0.3;
            junk.d[2] = -std::sqrt(1 - 0.09);
            rays.push_back(junk);
            *est = triangulate_markers(rays, f, 3.0);
        };
        std::vector<MarkerEstimate> est;
        run(50.0, &est);
        CHECK(est.size() == 1);
        if (!est.empty()) {
            const double rel = est[0].edge / E - 1;
            std::printf("triangulated edge %.3f mm (%+.2f %%), views %d, rms %.2f px, spread %.4f, diag %.4f\n",
                        1e3 * est[0].edge, 100 * rel, est[0].n_views, est[0].rms_px, est[0].side_spread,
                        est[0].diag_ratio);
            CHECK(std::fabs(rel) < 0.005);
            CHECK(est[0].n_views == 40);
            CHECK(est[0].diag_ratio > 0.99);
        }
        run(2.0, &est);  // nearly no parallax: no estimate
        CHECK(est.empty());
    }
    return check::finish("test_marker");
}
