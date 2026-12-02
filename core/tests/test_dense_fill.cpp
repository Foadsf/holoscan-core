// Coarse-to-fine depth and the visibility filter (dense_fill.cpp).
// 1. A slanted plane whose texture is only at low spatial frequency (plus per-view pixel noise), seen by three
//    rolling-shutter views: the full-resolution texture test rejects most of it. Oracle: depth_coarse_to_fine with
//    3 levels covers >= 50 % of the inner pixels and at least twice what 1 level covers, median relative depth error
//    < 2 %, 95th percentile < 8 % (the coarse levels' precision). Negative control --no-coarse (1 level) must fail the
//    coverage check.
// 2. True depth maps of the plane for seven views; a floater (a square 8 cm in front of the plane) is added to the
//    maps of the reference and two neighbours (agreeing with each other, as a false match shared by close views
//    can), while three other views see the plane behind it; a thin pole in front of the plane is in the reference
//    and three neighbours' maps and missing from two. Oracle: filter_depth_visibility removes >= 95 % of the floater
//    pixels and keeps >= 95 % of the plane and of the pole pixels, and a repeat gives the same map.
//    Negative control --no-free-space (free_space_tol huge) must fail the floater check.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "check.hpp"
#include "synth.hpp"

using namespace holoscan_core;

namespace {

constexpr double kPlaneZ = 0.5, kSlope = 0.1;  // plane z - 0.1 x = 0.5

// low-frequency value noise on a 40 mm grid: its texture is visible at 1/2 and 1/4 resolution only
double smooth_texture(double X, double Y) {
    const double g = 0.040;
    const double gx = X / g, gy = Y / g;
    const auto ix = static_cast<int64_t>(std::floor(gx)), iy = static_cast<int64_t>(std::floor(gy));
    const double fx = gx - ix, fy = gy - iy;
    const double sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const double v = synth::hash01(ix, iy) * (1 - sx) * (1 - sy) + synth::hash01(ix + 1, iy) * sx * (1 - sy) +
                     synth::hash01(ix, iy + 1) * (1 - sx) * sy + synth::hash01(ix + 1, iy + 1) * sx * sy;
    return 100 + 60 * v;
}

synth::View make_view(int id, double base_x, double t0) {
    synth::View v{160, 120, 150.0, 79.5, 59.5, {}, {}, {}, {}};
    v.R.resize(9 * v.h);
    v.C.resize(3 * v.h);
    v.img.resize(static_cast<size_t>(v.w) * v.h);
    v.depth.resize(static_cast<size_t>(v.w) * v.h);
    for (int r = 0; r < v.h; ++r) {
        const double t = t0 + 0.030 * r / (v.h - 1);
        synth::rot_y(0.3 * t, &v.R[9 * r]);
        v.C[3 * r] = base_x + 0.2 * t;
        v.C[3 * r + 1] = 0;
        v.C[3 * r + 2] = 0;
    }
    for (int y = 0; y < v.h; ++y) {
        const double* R = &v.R[9 * y];
        const double* C = &v.C[3 * y];
        for (int x = 0; x < v.w; ++x) {
            const double xc = (x - v.cx) / v.f, yc = (y - v.cy) / v.f;
            double d[3];
            for (int i = 0; i < 3; ++i) d[i] = R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2];
            const double t = (kPlaneZ - C[2] + kSlope * C[0]) / (d[2] - kSlope * d[0]);
            const double X = C[0] + t * d[0], Y = C[1] + t * d[1];
            const double noise = 4.0 * (synth::hash01(id * 100003 + x, y) - 0.5) * 1.7;  // ~2 DN rms per view
            v.img[static_cast<size_t>(y) * v.w + x] =
                static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::round(smooth_texture(X, Y) + noise))));
            v.depth[static_cast<size_t>(y) * v.w + x] = static_cast<float>(t);
        }
    }
    return v;
}

// z-depth of the first hit along pixel (x, y) of v among: an axis-aligned square at z = zq (|X|, |Y| < half), a
// vertical pole (|X - px| < pr, any Y) at z = zp; 0 when neither is hit
float hit_square(const synth::View& v, int x, int y, double zq, double cxq, double half) {
    const double* R = &v.R[9 * y];
    const double* C = &v.C[3 * y];
    const double xc = (x - v.cx) / v.f, yc = (y - v.cy) / v.f;
    double d[3];
    for (int i = 0; i < 3; ++i) d[i] = R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2];
    const double t = (zq - C[2]) / d[2];
    const double X = C[0] + t * d[0], Y = C[1] + t * d[1];
    return (std::fabs(X - cxq) < half && std::fabs(Y) < half) ? static_cast<float>(t) : 0.f;
}

float hit_pole(const synth::View& v, int x, int y, double zp, double px, double pr) {
    const double* R = &v.R[9 * y];
    const double* C = &v.C[3 * y];
    const double xc = (x - v.cx) / v.f, yc = (y - v.cy) / v.f;
    double d[3];
    for (int i = 0; i < 3; ++i) d[i] = R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2];
    const double t = (zp - C[2]) / d[2];
    const double X = C[0] + t * d[0];
    return std::fabs(X - px) < pr ? static_cast<float>(t) : 0.f;
}

int coarse_part(bool no_coarse) {
    const synth::View ref = make_view(0, 0.0, 0.0);
    const synth::View a = make_view(1, -0.06, -0.1), b = make_view(2, 0.06, 0.1);
    const RowPoseView srcs[2] = {a.rpv(), b.rpv()};
    SweepParams p;
    p.num_depths = 64;
    p.depth_min = 0.3;
    p.depth_max = 1.0;
    auto run = [&](int levels, std::vector<double>* rel, int* inner) {
        CoarseToFineParams cp;
        cp.levels = levels;
        std::vector<float> depth(static_cast<size_t>(ref.w) * ref.h);
        std::vector<uint8_t> lv(depth.size());
        CoarseToFineStats st;
        depth_coarse_to_fine(ref.rpv(), srcs, 2, p, cp, nullptr, depth.data(), lv.data(), &st);
        rel->clear();
        *inner = 0;
        for (int y = 10; y < ref.h - 10; ++y)
            for (int x = 25; x < ref.w - 25; ++x) {
                ++*inner;
                const size_t i = static_cast<size_t>(y) * ref.w + x;
                if (depth[i] > 0) rel->push_back(std::fabs(depth[i] - ref.depth[i]) / ref.depth[i]);
            }
        std::sort(rel->begin(), rel->end());
        std::printf("  levels %d: from full / 1/2 / 1/4: %lld / %lld / %lld\n", levels, st.px_level[0],
                    st.px_level[1], st.px_level[2]);
    };
    std::vector<double> rel1, rel3;
    int inner = 0;
    run(1, &rel1, &inner);
    run(no_coarse ? 1 : 3, &rel3, &inner);
    const double cov1 = rel1.size() / double(inner), cov3 = rel3.size() / double(inner);
    const double med = rel3.empty() ? 1.0 : rel3[rel3.size() / 2];
    const double p95 = rel3.empty() ? 1.0 : rel3[rel3.size() * 95 / 100];
    std::printf("  coverage 1 level %.3f, coarse-to-fine %.3f; median rel err %.4f, p95 %.4f\n", cov1, cov3, med, p95);
    CHECK(cov3 >= 0.5);
    CHECK(cov3 >= 2.0 * cov1);
    CHECK(med < 0.02);
    CHECK(p95 < 0.08);  // a 1/2-resolution match: ~0.25 px of 2 px quanta over a 9 px disparity is ~5 %
    return 0;
}

int visibility_part(bool no_free_space) {
    // seven views spread along x; the floater square sits 8 cm in front of the plane, the pole 5 cm
    std::vector<synth::View> v;
    const double xs[7] = {0.0, -0.03, 0.03, -0.06, 0.06, -0.09, 0.09};
    for (int k = 0; k < 7; ++k) v.push_back(make_view(10 + k, xs[k], 0.05 * k));
    const double fz = 0.42, fcx = -0.06, fhalf = 0.012;  // floater
    const double pz = 0.45, ppx = 0.05, prad = 0.004;    // pole
    const bool floater_in[7] = {true, true, true, false, false, false, false};
    const bool pole_in[7] = {true, true, true, true, false, true, false};
    std::vector<std::vector<float>> maps(7);
    std::vector<uint8_t> is_floater(static_cast<size_t>(v[0].w) * v[0].h, 0), is_pole(is_floater.size(), 0);
    for (int k = 0; k < 7; ++k) {
        maps[k] = v[k].depth;
        for (int y = 0; y < v[k].h; ++y)
            for (int x = 0; x < v[k].w; ++x) {
                const size_t i = static_cast<size_t>(y) * v[k].w + x;
                const float zf = hit_square(v[k], x, y, fz, fcx, fhalf);
                const float zp = hit_pole(v[k], x, y, pz, ppx, prad);
                if (pole_in[k] && zp > 0 && zp < maps[k][i]) {
                    maps[k][i] = zp;
                    if (k == 0) is_pole[i] = 1;
                }
                if (floater_in[k] && zf > 0 && zf < maps[k][i]) {
                    maps[k][i] = zf;
                    if (k == 0) is_floater[i] = 1;
                }
            }
    }
    std::vector<RowPoseView> others;
    std::vector<const float*> od;
    for (int k = 1; k < 7; ++k) {
        others.push_back(v[k].rpv());
        od.push_back(maps[k].data());
    }
    VisibilityParams vp;
    if (no_free_space) vp.free_space_tol = 1e9f;
    auto run = [&]() {
        std::vector<float> d = maps[0];
        long long fs = 0;
        filter_depth_visibility(v[0].rpv(), d.data(), nullptr, others.data(), od.data(), nullptr, 6, vp, &fs);
        return d;
    };
    const std::vector<float> d = run();
    int fl = 0, fl_kept = 0, po = 0, po_kept = 0, pl = 0, pl_kept = 0;
    for (int y = 10; y < v[0].h - 10; ++y)
        for (int x = 10; x < v[0].w - 10; ++x) {
            const size_t i = static_cast<size_t>(y) * v[0].w + x;
            const bool kept = d[i] > 0;
            if (is_floater[i]) fl += 1, fl_kept += kept;
            else if (is_pole[i]) po += 1, po_kept += kept;
            else pl += 1, pl_kept += kept;
        }
    std::printf("  floater %d px, kept %d; pole %d px, kept %d; plane %d px, kept %d\n", fl, fl_kept, po, po_kept, pl,
                pl_kept);
    CHECK(fl > 50 && po > 50);
    CHECK(fl_kept <= 0.05 * fl);
    CHECK(po_kept >= 0.95 * po);
    CHECK(pl_kept >= 0.95 * pl);
    CHECK(run() == d);  // repeatable (each pixel writes only itself)
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    coarse_part(check::has_flag(argc, argv, "--no-coarse"));
    visibility_part(check::has_flag(argc, argv, "--no-free-space"));
    return check::finish("test_dense_fill");
}
