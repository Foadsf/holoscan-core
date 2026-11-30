// Stereo: the pair header decodes (and a corrupted one does not), and the epipolar scale search recovers the scale
// of a reconstruction from a wide | tele pair. A textured, tilted plane is rendered through the SM-N950F's measured
// wide and tele lens models with the provisional rig; points on it are handed over in a frame scaled by 1/1.07, so
// the search must return 1.07. Negative control --long-baseline searches with the baseline 2 % long, so the scale
// comes out 2 % high and the check must fail.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "check.hpp"
#include "holoscan_core/stereo.hpp"

using namespace holoscan_core;

namespace {

// smooth value noise on the plane (metres), three octaves, 0..255
double hash01(int x, int y, int o) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u + o * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0;
}
double noise(double x, double y, int o) {
    const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    double ax = x - x0, ay = y - y0;
    ax = ax * ax * (3 - 2 * ax);
    ay = ay * ay * (3 - 2 * ay);
    const double a = hash01(x0, y0, o), b = hash01(x0 + 1, y0, o), c = hash01(x0, y0 + 1, o), d = hash01(x0 + 1, y0 + 1, o);
    return (1 - ay) * ((1 - ax) * a + ax * b) + ay * ((1 - ax) * c + ax * d);
}
double texture(double x, double y) {
    return 255 * (0.5 * noise(x / 0.004, y / 0.004, 1) + 0.3 * noise(x / 0.0017, y / 0.0017, 2) +
                  0.2 * noise(x / 0.0009, y / 0.0009, 3));
}

// plane n.X = d in the wide frame; in-plane axes e1, e2 through the point P0
struct Plane {
    V3 n, e1, e2, P0;
    double d;
};

// image of the plane seen from a camera at origin o with world-from-camera rotation Rwc (rows), intrinsics K
std::vector<uint8_t> render(const Intrinsics& K, const M3& Rwc, const V3& o, const Plane& pl, int w, int h) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * h);
    for (int v = 0; v < h; ++v)
        for (int u = 0; u < w; ++u) {
            double xu, yu;
            K.undistort_pixel(u, v, &xu, &yu);
            const V3 dc{{(xu - K.cx) / K.fx, (yu - K.cy) / K.fy, 1.0}};
            const V3 dw = Rwc * dc;
            const double den = pl.n[0] * dw[0] + pl.n[1] * dw[1] + pl.n[2] * dw[2];
            const double lam = (pl.d - (pl.n[0] * o[0] + pl.n[1] * o[1] + pl.n[2] * o[2])) / den;
            const V3 X = o + lam * dw;
            const V3 r = X - pl.P0;
            const double s = r[0] * pl.e1[0] + r[1] * pl.e1[1] + r[2] * pl.e1[2];
            const double t = r[0] * pl.e2[0] + r[1] * pl.e2[1] + r[2] * pl.e2[2];
            img[static_cast<size_t>(v) * w + u] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, texture(s, t))));
        }
    return img;
}

void put32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
void put64(uint8_t* p, int64_t v) { std::memcpy(p, &v, 8); }

}  // namespace

int main(int argc, char** argv) {
    const bool long_baseline = check::has_flag(argc, argv, "--long-baseline");

    // header: encode as the shim documents it, decode, and reject one flipped bit
    uint8_t hb[64] = {0};
    put32(hb, 0x52545349u);
    put32(hb + 4, 1);
    put32(hb + 8, 77);
    put32(hb + 12, 3);
    put64(hb + 16, 123456789000LL);
    put64(hb + 24, 123456789040LL);
    put64(hb + 32, 123456799000LL);
    const uint16_t u16[10] = {1440, 1080, 1440, 1080, 360, 0, 360, 0, 720, 1080};
    std::memcpy(hb + 40, u16, sizeof u16);
    put32(hb + 60, fnv1a32(hb, 60));
    StereoPairHeader h;
    CHECK(decode_stereo_header(hb, 64, &h));
    CHECK(h.seq == 77 && h.both_fresh() && h.half_w == 720 && h.wide_x == 360 && std::fabs(h.offset_us() - 0.04) < 1e-9);
    hb[20] ^= 1;
    CHECK(!decode_stereo_header(hb, 64, &h));
    CHECK(fnv1a32(reinterpret_cast<const uint8_t*>("a"), 1) == 0xE40C292Cu);  // FNV-1a test vector

    // the rig and lenses of profiles/sm-n950f-stereo.json (rounded)
    Intrinsics Kw;
    Kw.fx = 1136.68;
    Kw.fy = 1136.94;
    Kw.cx = 376.52;
    Kw.cy = 536.37;
    const double dw[5] = {0.151, -0.391, 0.0006, 0.00026, 0};
    std::memcpy(Kw.dist, dw, sizeof dw);
    StereoRig rig;
    rig.tele.fx = 2154.0;
    rig.tele.fy = 2150.0;
    rig.tele.cx = 390.9;
    rig.tele.cy = 519.9;
    const double dt[5] = {0.29, -1.68, 0.0008, 0.0013, 0};
    std::memcpy(rig.tele.dist, dt, sizeof dt);
    const double a = 0.0042;  // ~0.24 deg about z
    rig.R = M3{{std::cos(a), std::sin(a), 0, -std::sin(a), std::cos(a), 0, 0, 0, 1}};
    rig.t = V3{{0.00052, 0.01102, 0.00138}};
    const int W = 720, H = 1080;

    // a plane 0.5 m away, tilted 20 deg about x and 15 deg about y
    const double ax = 20 * M_PI / 180, ay = 15 * M_PI / 180;
    Plane pl;
    pl.n = V3{{std::sin(ay), -std::sin(ax) * std::cos(ay), std::cos(ax) * std::cos(ay)}};
    pl.P0 = V3{{0.0, 0.0, 0.5}};
    pl.d = pl.n[2] * 0.5;
    pl.e1 = V3{{std::cos(ay), 0, -std::sin(ay)}};
    pl.e2 = V3{{pl.n[1] * pl.e1[2] - pl.n[2] * pl.e1[1], pl.n[2] * pl.e1[0] - pl.n[0] * pl.e1[2],
                pl.n[0] * pl.e1[1] - pl.n[1] * pl.e1[0]}};
    const std::vector<uint8_t> wide = render(Kw, eye3(), V3{{0, 0, 0}}, pl, W, H);
    // tele: X_t = R X_w + t  =>  camera centre -R^T t, world-from-camera R^T
    const M3 Rt = transpose(rig.R);
    const std::vector<uint8_t> tele = render(rig.tele, Rt, -1.0 * (Rt * rig.t), pl, W, H);

    // points: a grid of wide pixels on the plane, handed over in a frame scaled by 1/1.07
    const double s_true = 1.07;
    std::vector<V3> pts;
    for (int v = 300; v <= 780; v += 40)
        for (int u = 200; u <= 520; u += 40) {
            double xu, yu;
            Kw.undistort_pixel(u, v, &xu, &yu);
            const V3 d{{(xu - Kw.cx) / Kw.fx, (yu - Kw.cy) / Kw.fy, 1.0}};
            const double lam = pl.d / (pl.n[0] * d[0] + pl.n[1] * d[1] + pl.n[2] * d[2]);
            pts.push_back((lam / s_true) * d);
        }
    StereoRig search = rig;
    if (long_baseline) search.t = 1.02 * rig.t;
    const GrayImage gw{wide.data(), W, H, W}, gt{tele.data(), W, H, W};
    const auto res = stereo_point_scales(gw, Kw, gt, search, pts, 0.75, 1.45);
    std::vector<double> s;
    for (const auto& r : res)
        if (r.ok) s.push_back(r.s);
    std::sort(s.begin(), s.end());
    const double med = s.empty() ? 0 : s[s.size() / 2];
    double mad = 0;
    {
        std::vector<double> dev;
        for (double x : s) dev.push_back(std::fabs(x - med));
        std::sort(dev.begin(), dev.end());
        mad = dev.empty() ? 0 : dev[dev.size() / 2];
    }
    std::printf("stereo scale: %zu of %zu points ok, median %.5f (true %.2f), MAD %.5f\n", s.size(), pts.size(), med,
                s_true, mad);
    CHECK(s.size() * 2 > pts.size());
    CHECK(std::fabs(med / s_true - 1) < 0.003);

    // a flat (untextured) tele image gives no ok points
    const std::vector<uint8_t> flat(static_cast<size_t>(W) * H, 128);
    const GrayImage gf{flat.data(), W, H, W};
    int ok_flat = 0;
    for (const auto& r : stereo_point_scales(gw, Kw, gf, rig, pts, 0.75, 1.45)) ok_flat += r.ok;
    CHECK(ok_flat == 0);
    return check::finish("test_stereo");
}
