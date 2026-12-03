// Long-range track association (track_merge.hpp) on a rendered scene: a textured surface at two depths, a camera
// that sweeps away and comes back with up to 30 deg of roll, and KLT-like tracks cut every 30 frames. The stage must
// re-join tracks of the same scene point across the gap (recall) and never join two different points (precision).
// Negative control --no-gyro: identity rotations instead of the gyro, so the descriptors are not derotated and views
// rolled against each other no longer match: the recall checks must fail.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

#include "check.hpp"
#include "holoscan_core/track_merge.hpp"
#include "synth.hpp"

using namespace holoscan_core;

namespace {

constexpr int W = 320, H = 240, NF = 240, SEG = 30;
constexpr double F = 280.0, CX = 159.5, CY = 119.5;

double depth_at(double X) { return X < 0.0 ? 1.0 : 0.8; }

// value noise on 8 mm and 25 mm grids
double tex(double X, double Y) {
    auto vn = [](double x, double y, double g, int64_t salt) {
        const double gx = x / g, gy = y / g;
        const auto ix = static_cast<int64_t>(std::floor(gx)), iy = static_cast<int64_t>(std::floor(gy));
        const double fx = gx - ix, fy = gy - iy;
        const double sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
        return synth::hash01(ix + salt, iy) * (1 - sx) * (1 - sy) + synth::hash01(ix + 1 + salt, iy) * sx * (1 - sy) +
               synth::hash01(ix + salt, iy + 1) * (1 - sx) * sy + synth::hash01(ix + 1 + salt, iy + 1) * sx * sy;
    };
    return 20 + 140 * vn(X, Y, 0.008, 0) + 90 * vn(X, Y, 0.025, 977);
}

M3 camera_rotation(int f) {
    const double ph = 2 * M_PI * f / NF;
    const double p[3] = {0.12 * std::sin(ph), 0.03 * std::sin(2 * ph), 0.0};
    const double t[3] = {0.0, 0.0, 0.9};
    double R[9];
    synth::look_at(p, t, R);
    const double roll = 30.0 * M_PI / 180.0 * std::sin(ph);
    const M3 Rl{{R[0], R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8]}};
    const M3 Rz{{std::cos(roll), -std::sin(roll), 0, std::sin(roll), std::cos(roll), 0, 0, 0, 1}};
    return Rl * Rz;
}

V3 camera_centre(int f) {
    const double ph = 2 * M_PI * f / NF;
    return v3(0.12 * std::sin(ph), 0.03 * std::sin(2 * ph), 0.0);
}

// the surface point a camera at C sees along direction d (the near plane covers X >= 0)
V3 hit(const V3& C, const V3& d) {
    double l = (0.8 - C[2]) / d[2];
    V3 X = C + l * d;
    if (X[0] < 0.0) {
        l = (1.0 - C[2]) / d[2];
        X = C + l * d;
    }
    return X;
}

std::vector<uint8_t> render(const M3& R, const V3& C) {
    std::vector<uint8_t> img(W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double acc = 0;
            for (int s = 0; s < 4; ++s) {
                const double u = x - 0.25 + 0.5 * (s & 1), v = y - 0.25 + 0.5 * (s >> 1);
                const V3 X = hit(C, R * v3((u - CX) / F, (v - CY) / F, 1.0));
                acc += tex(X[0], X[1]);
            }
            img[y * W + x] = static_cast<uint8_t>(std::lround(std::min(255.0, std::max(0.0, acc / 4))));
        }
    return img;
}

}  // namespace

int main(int argc, char** argv) {
    const bool no_gyro = check::has_flag(argc, argv, "--no-gyro");
    std::vector<std::vector<uint8_t>> pix(NF);
    std::vector<GrayImage> imgs(NF);
    std::vector<M3> R(NF), R_gyro(NF);
    for (int f = 0; f < NF; ++f) {
        R[f] = camera_rotation(f);
        pix[f] = render(R[f], camera_centre(f));
        imgs[f] = GrayImage{pix[f].data(), W, H, W};
        R_gyro[f] = no_gyro ? eye3() : R[f];
    }
    // scene points on a 1.5 cm grid of both surfaces; tracks cut every SEG frames
    std::vector<V3> pts;
    for (double X = -0.30; X <= 0.30; X += 0.015)
        for (double Y = -0.22; Y <= 0.22; Y += 0.015) pts.push_back(v3(X, Y, depth_at(X)));
    Tracks tr;
    std::map<std::pair<int, int>, int> tid;
    std::vector<int> truth;  // scene point of each observation
    for (int f = 0; f < NF; ++f)
        for (size_t p = 0; p < pts.size(); ++p) {
            const V3 c = mtv(R[f], pts[p] - camera_centre(f));
            if (c[2] <= 0) continue;
            const double u = F * c[0] / c[2] + CX, v = F * c[1] / c[2] + CY;
            if (u < 16 || v < 16 || u > W - 17 || v > H - 17) continue;
            if (norm(hit(camera_centre(f), R[f] * v3((u - CX) / F, (v - CY) / F, 1.0)) - pts[p]) > 1e-3) continue;  // occluded
            const auto key = std::make_pair(static_cast<int>(p), f / SEG);
            auto it = tid.find(key);
            if (it == tid.end()) it = tid.emplace(key, static_cast<int>(tid.size())).first;
            tr.frame.push_back(f);
            tr.track.push_back(it->second);
            tr.u.push_back(u);
            tr.v.push_back(v);
            truth.push_back(static_cast<int>(p));
        }
    tr.n_tracks = static_cast<int>(tid.size());
    Intrinsics K;
    K.fx = K.fy = F;
    K.cx = CX;
    K.cy = CY;
    TrackMergeParams prm;
    prm.ransac_px = 1.0;
    TrackMergeInfo info;
    const Tracks out = merge_tracks_long_range(imgs, tr, K, R_gyro, prm, &info);
    std::printf("%s\n", info.json().c_str());
    // precision: every merged track holds one scene point
    std::map<int, std::set<int>> pts_of;
    for (size_t o = 0; o < out.size(); ++o) pts_of[out.track[o]].insert(truth[o]);
    int wrong = 0;
    for (const auto& kv : pts_of) wrong += kv.second.size() > 1;
    // recall: scene points seen in several segments whose tracks ended up joined across a gap of >= 45 frames
    std::map<int, std::set<int>> segs_of_track;  // merged track -> frames' segments
    for (size_t o = 0; o < out.size(); ++o) segs_of_track[out.track[o]].insert(out.frame[o] / SEG);
    int long_tracks = 0;
    for (const auto& kv : segs_of_track) long_tracks += (*kv.second.rbegin() - *kv.second.begin()) >= 2;
    std::printf("merges %d, wrong tracks %d, tracks spanning >= 3 segments %d (of %d tracks)\n", info.merges, wrong,
                long_tracks, out.n_tracks);
    CHECK(info.pairs_verified >= 3);
    CHECK(info.merges >= 1400);
    CHECK(long_tracks >= 400);
    CHECK(wrong <= info.merges / 500);
    CHECK(out.size() == tr.size());
    // guided matching (camera centres and points from an adjustment): the true ones here
    {
        std::vector<V3> P(NF), X(tr.n_tracks);
        for (int f = 0; f < NF; ++f) P[f] = camera_centre(f);
        for (size_t o = 0; o < tr.size(); ++o) X[tr.track[o]] = pts[truth[o]];
        TrackMergeInfo gi;
        const Tracks g = merge_tracks_long_range(imgs, tr, K, R_gyro, prm, &gi, &P, &X);
        std::map<int, std::set<int>> gp;
        for (size_t o = 0; o < g.size(); ++o) gp[g.track[o]].insert(truth[o]);
        int gw = 0;
        for (const auto& kv : gp) gw += kv.second.size() > 1;
        std::printf("guided: %s, wrong tracks %d\n", gi.json().c_str(), gw);
        CHECK(gi.merges >= 1400);
        CHECK(gw <= gi.merges / 500);
    }
    // the same input gives the same output
    TrackMergeInfo info2;
    const Tracks out2 = merge_tracks_long_range(imgs, tr, K, R_gyro, prm, &info2);
    CHECK(out2.track == out.track && info2.merges == info.merges);
    // building blocks: an exact essential matrix from 8 noise-free correspondences fits them
    {
        const M3 Rr = camera_rotation(30), Ra = camera_rotation(0);
        const V3 t = camera_centre(30) - camera_centre(0);
        std::vector<std::array<double, 4>> m;
        for (int k = 0; k < 12; ++k) {
            const V3 X = pts[37 * k + 11];
            const V3 a = mtv(Ra, X - camera_centre(0)), b = mtv(Rr, X - camera_centre(30));
            m.push_back({a[0] / a[2], a[1] / a[2], b[0] / b[2], b[1] / b[2]});
        }
        M3 E;
        CHECK(essential_8pt(m, nullptr, static_cast<int>(m.size()), &E));
        double worst = 0;
        for (const auto& q : m) worst = std::max(worst, std::sqrt(sampson_sq(E, q)) * F);
        CHECK(worst < 1e-3);
        (void)t;
    }
    return check::finish("test_track_merge");
}
