// Tele in the dense stage: a textured, tilted plane is rendered through the SM-N950F's measured wide lens (as an ideal
// pinhole, the dense stage's undistorted keyframe) and its tele lens with distortion, both from a world pose that is
// not the identity. The tele is turned into a plane-sweep source by tele_sweep_view (resampled to the wide's focal
// length, placed by the rig) and swept against the wide alone: the depths must match the plane. A second sweep adds a
// wide source 20 mm to the side and checks that the tele does not degrade it. Negative control --long-baseline builds
// the tele view with the rig baseline 3 % long, so the depths come out about 3 % long and the check must fail.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "check.hpp"
#include "holoscan_core/recon.hpp"

using namespace holoscan_core;

namespace {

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

struct Plane {
    V3 n, e1, e2, P0;
    double d;  // n.X = d (world)
};

// image of the plane from a camera at world centre o with world-from-camera rotation Rwc; K distorts unless pinhole
std::vector<uint8_t> render(const Intrinsics& K, const M3& Rwc, const V3& o, const Plane& pl, int w, int h) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * h);
    for (int v = 0; v < h; ++v)
        for (int u = 0; u < w; ++u) {
            double xu = u, yu = v;
            if (K.has_distortion()) K.undistort_pixel(u, v, &xu, &yu);
            const V3 dw = Rwc * V3{{(xu - K.cx) / K.fx, (yu - K.cy) / K.fy, 1.0}};
            const double lam = (pl.d - dot(pl.n, o)) / dot(pl.n, dw);
            const V3 r = o + lam * dw - pl.P0;
            img[static_cast<size_t>(v) * w + u] =
                static_cast<uint8_t>(std::min(255.0, std::max(0.0, texture(dot(r, pl.e1), dot(r, pl.e2)))));
        }
    return img;
}

// z-depth of the plane at wide pixel (u, v) of a pinhole camera (Rwc, o)
double plane_depth(const Intrinsics& K, const M3& Rwc, const V3& o, const Plane& pl, double u, double v) {
    const V3 dw = Rwc * V3{{(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0}};
    return (pl.d - dot(pl.n, o)) / dot(pl.n, dw);
}

struct Stats {
    int valid = 0, within1 = 0;
    double median_signed = NAN, median_abs = NAN;
};

Stats compare(const std::vector<float>& d, const Intrinsics& K, const M3& Rwc, const V3& o, const Plane& pl, int w,
              int h) {
    Stats s;
    std::vector<double> sg, ab;
    for (int v = 0; v < h; ++v)
        for (int u = 0; u < w; ++u) {
            const float z = d[static_cast<size_t>(v) * w + u];
            if (!(z > 0)) continue;
            const double e = z / plane_depth(K, Rwc, o, pl, u, v) - 1.0;
            sg.push_back(e);
            ab.push_back(std::fabs(e));
            s.within1 += std::fabs(e) < 0.01;
        }
    s.valid = static_cast<int>(sg.size());
    if (!sg.empty()) {
        std::sort(sg.begin(), sg.end());
        std::sort(ab.begin(), ab.end());
        s.median_signed = sg[sg.size() / 2];
        s.median_abs = ab[ab.size() / 2];
    }
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    const bool long_baseline = check::has_flag(argc, argv, "--long-baseline");

    // profiles/sm-n950f-stereo.json, rounded; the wide keyframe is the undistorted pinhole
    Intrinsics Kw;
    Kw.fx = 1136.68;
    Kw.fy = 1136.94;
    Kw.cx = 376.52;
    Kw.cy = 536.37;
    StereoRig rig;
    rig.tele.fx = 2154.0;
    rig.tele.fy = 2151.1;
    rig.tele.cx = 390.9;
    rig.tele.cy = 519.9;
    const double dt[5] = {0.2407, -0.9538, -0.0033, -0.0019, 0};
    std::memcpy(rig.tele.dist, dt, sizeof dt);
    const double a = 0.0042;  // ~0.24 deg about z
    rig.R = M3{{std::cos(a), std::sin(a), 0, -std::sin(a), std::cos(a), 0, 0, 0, 1}};
    rig.t = V3{{0.00052, 0.01102, 0.00138}};
    const int W = 720, H = 1080;

    // the wide camera: turned 10 deg about the world y axis, centre (0.10, 0.02, 0)
    const double yaw = 10 * M_PI / 180;
    const M3 Rw{{std::cos(yaw), 0, std::sin(yaw), 0, 1, 0, -std::sin(yaw), 0, std::cos(yaw)}};
    const V3 Cw{{0.10, 0.02, 0.0}};
    // a plane about 0.5 m in front of it, tilted 20 deg about x and 15 deg about y (in the camera frame)
    const double ax = 20 * M_PI / 180, ay = 15 * M_PI / 180;
    const V3 nc{{std::sin(ay), -std::sin(ax) * std::cos(ay), std::cos(ax) * std::cos(ay)}};
    const V3 e1c{{std::cos(ay), 0, -std::sin(ay)}};
    Plane pl;
    pl.n = Rw * nc;
    pl.e1 = Rw * e1c;
    pl.e2 = cross(pl.n, pl.e1);
    pl.P0 = Cw + Rw * V3{{0, 0, 0.5}};
    pl.d = dot(pl.n, pl.P0);

    const std::vector<uint8_t> wide = render(Kw, Rw, Cw, pl, W, H);
    // tele: X_t = R X_w + t  =>  world-from-tele Rw R^T, centre Cw - Rw R^T t
    const M3 RwT = Rw * transpose(rig.R);
    const std::vector<uint8_t> tele = render(rig.tele, RwT, Cw - Rw * (transpose(rig.R) * rig.t), pl, W, H);

    // global shutter: every row has the frame's pose
    std::vector<double> Rrows(9 * H), Crows(3 * H);
    for (int r = 0; r < H; ++r) {
        std::copy(Rw.begin(), Rw.end(), Rrows.begin() + 9 * r);
        std::copy(Cw.begin(), Cw.end(), Crows.begin() + 3 * r);
    }
    RowPoseView ref;
    ref.width = W;
    ref.height = H;
    ref.fx = Kw.fx;
    ref.fy = Kw.fy;
    ref.cx = Kw.cx;
    ref.cy = Kw.cy;
    ref.image = wide.data();
    ref.stride = W;
    ref.R = Rrows.data();
    ref.C = Crows.data();

    StereoRig build = rig;
    if (long_baseline) build.t = 1.03 * rig.t;
    DenseView tv;
    tele_sweep_view(build, Kw.fx, tele.data(), W, H, W, Rrows, Crows, &tv);
    std::printf("tele view %dx%d, fx %.2f (wide %.2f)\n", tv.v.width, tv.v.height, tv.v.fx, Kw.fx);
    CHECK(std::abs(tv.v.width - 380) <= 1 && std::abs(tv.v.height - 570) <= 1);
    CHECK(std::fabs(tv.v.fx - Kw.fx) < 1e-9);

    SweepParams sp;
    sp.num_depths = 96;
    sp.depth_min = 0.35;
    sp.depth_max = 0.8;
    std::vector<float> d(static_cast<size_t>(W) * H, 0.f);
    plane_sweep_sgm(ref, &tv.v, 1, sp, d.data());
    const Stats st = compare(d, Kw, Rw, Cw, pl, W, H);
    std::printf("wide vs tele: %d valid (%.1f %% of the frame), %.1f %% within 1 %%, median error %+.3f %% (|.| %.3f %%)\n",
                st.valid, 100.0 * st.valid / (W * H), 100.0 * st.within1 / std::max(st.valid, 1), 100 * st.median_signed,
                100 * st.median_abs);
    CHECK(st.valid > 0.15 * W * H);  // the tele sees the middle ~28 % of the wide frame
    CHECK(std::fabs(st.median_signed) < 0.01);
    CHECK(st.within1 > 0.6 * st.valid);

    // a wide source 20 mm to the side (4 % of the depth, the dense stage's smallest keyframe baseline), alone and with
    // the tele: the tele must not make it worse
    const V3 Cs = Cw + Rw * V3{{0.02, 0, 0}};
    const std::vector<uint8_t> side = render(Kw, Rw, Cs, pl, W, H);
    std::vector<double> Csrows(3 * H);
    for (int r = 0; r < H; ++r) std::copy(Cs.begin(), Cs.end(), Csrows.begin() + 3 * r);
    RowPoseView sv = ref;
    sv.image = side.data();
    sv.C = Csrows.data();
    std::vector<float> d1(d.size(), 0.f), d2(d.size(), 0.f);
    plane_sweep_sgm(ref, &sv, 1, sp, d1.data());
    const RowPoseView both[2] = {sv, tv.v};
    plane_sweep_sgm(ref, both, 2, sp, d2.data());
    const Stats s1 = compare(d1, Kw, Rw, Cw, pl, W, H), s2 = compare(d2, Kw, Rw, Cw, pl, W, H);
    std::printf("wide source: %d valid, median |error| %.3f %%; with the tele: %d valid, median |error| %.3f %%, "
                "median error %+.3f %%\n",
                s1.valid, 100 * s1.median_abs, s2.valid, 100 * s2.median_abs, 100 * s2.median_signed);
    CHECK(s2.valid >= 0.95 * s1.valid);
    CHECK(s2.median_abs <= 1.1 * s1.median_abs + 1e-4);
    CHECK(std::fabs(s2.median_signed) < 0.005);
    return check::finish("test_stereo_dense");
}
