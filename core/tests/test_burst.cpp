// Burst merge (burst.hpp) on a synthetic burst with known motion and known noise.
//
// Scene: random Gaussian blobs (see Scene) with a flat strip, rendered exactly at any
// position. Frame k shows the scene through G_k(u) = u + a_k + B_k u + bump(u): a translation and rotation the seed
// knows, plus a smooth 1.5 px displacement field it does not (parallax off the seed plane). Gaussian noise sigma 4.
// Thresholds, fixed before the first run:
//   noise gain (residual std of the reference / of the merge, against the clean scene) >= 1.8 with 4 neighbours
//     (sqrt(5) = 2.24 at best);
//   shift of the merge against the clean scene < 0.03 px, globally and in each quadrant (geometry unchanged);
//   high-pass signal gain of the merge in [0.90, 1.05] (no smoothing of detail);
//   a bright square that moves in the neighbours and is absent from the reference leaves no ghost: |mean(merge -
//     scene)| < 1 DN over its footprint;
//   a seed 40 px off (beyond the search range) blends nothing wrong: residual std >= 0.95 x the reference's;
//   identical frames give the reference bit-exactly; n = 0 copies it.
// --write-hash / --check-hash: output digest under HOLOSCAN_CORE_THREADS=1 and the default thread count.
// Negative controls (must fail): --no-reject (every neighbour pixel merged: the moving square ghosts), --no-flow (the
// seed alone: the unseen 1.5 px field is not corrected).
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "check.hpp"
#include "holoscan_core/burst.hpp"

using namespace holoscan_core;

namespace {

constexpr int W = 320, H = 240;
constexpr double kPi = 3.14159265358979323846;

struct Rng {
    uint64_t s;
    double uniform() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((s >> 11) + 0.5) / 9007199254740992.0;
    }
    double gauss() { return std::sqrt(-2.0 * std::log(uniform())) * std::cos(2 * kPi * uniform()); }
};

// Random Gaussian blobs (sigma 1.5-4 px, +-15..45 DN, one per 100 px^2) on 128: aperiodic texture with edges of
// every orientation, exact at any position. (A first version used 40 random sinusoids; that scene is quasi-periodic,
// so a seed 40 px off re-locked onto false periods, which says nothing about the merge.)
struct Scene {
    static constexpr double kX0 = -96, kY0 = -96, kCell = 16;
    static constexpr int kNx = (W + 192) / 16, kNy = (H + 192) / 16;
    struct Blob {
        double x, y, s, a;
    };
    std::vector<std::vector<Blob>> cells;
    explicit Scene(uint64_t seed) : cells(static_cast<size_t>(kNx) * kNy) {
        Rng r{seed};
        const int nb = static_cast<int>((W + 192.0) * (H + 192.0) / 100.0);
        for (int i = 0; i < nb; ++i) {
            Blob b{kX0 + (W + 192.0) * r.uniform(), kY0 + (H + 192.0) * r.uniform(), 1.5 + 2.5 * r.uniform(),
                   (r.uniform() < 0.5 ? -1.0 : 1.0) * (15.0 + 30.0 * r.uniform())};
            const int cx = static_cast<int>((b.x - kX0) / kCell), cy = static_cast<int>((b.y - kY0) / kCell);
            cells[static_cast<size_t>(std::min(cy, kNy - 1)) * kNx + std::min(cx, kNx - 1)].push_back(b);
        }
    }
    double at(double x, double y) const {
        if (x < 60) return 100.0;  // flat strip (untextured tiles)
        double s = 128;
        const int cx = static_cast<int>(std::floor((x - kX0) / kCell)), cy = static_cast<int>(std::floor((y - kY0) / kCell));
        for (int j = std::max(0, cy - 1); j <= std::min(kNy - 1, cy + 1); ++j)
            for (int i = std::max(0, cx - 1); i <= std::min(kNx - 1, cx + 1); ++i)
                for (const Blob& b : cells[static_cast<size_t>(j) * kNx + i]) {
                    const double d2 = (x - b.x) * (x - b.x) + (y - b.y) * (y - b.y);
                    if (d2 < 9.0 * b.s * b.s) s += b.a * std::exp(-0.5 * d2 / (b.s * b.s));
                }
        return s;
    }
};

struct Motion {  // scene position seen at neighbour pixel u: G(u) = u + a + B u + bump(u)
    double a[2], B[4];
    bool bump = true;
    void G(double u, double v, double* x, double* y) const {
        *x = u + a[0] + B[0] * u + B[1] * v + (bump ? 1.5 * std::sin(2 * kPi * v / H) : 0.0);
        *y = v + a[1] + B[2] * u + B[3] * v + (bump ? 1.0 * std::cos(2 * kPi * u / W) : 0.0);
    }
    // neighbour pixel showing scene point (x, y): fixed point of G(u) = x
    void inv(double x, double y, double* u, double* v) const {
        double uu = x, vv = y;
        for (int it = 0; it < 30; ++it) {
            double gx, gy;
            G(uu, vv, &gx, &gy);
            uu -= gx - x;
            vv -= gy - y;
        }
        *u = uu;
        *v = vv;
    }
};

std::vector<uint8_t> render(const Scene& s, const Motion* m, double sigma, uint64_t seed, int sq_x = -1, int sq_y = -1) {
    std::vector<uint8_t> img(static_cast<size_t>(W) * H);
    Rng r{seed};
    for (int v = 0; v < H; ++v)
        for (int u = 0; u < W; ++u) {
            double x = u, y = v;
            if (m) m->G(u, v, &x, &y);
            double val = s.at(x, y);
            if (sq_x >= 0 && u >= sq_x && u < sq_x + 30 && v >= sq_y && v < sq_y + 30) val = 230;
            val += sigma * r.gauss();
            img[static_cast<size_t>(v) * W + u] = static_cast<uint8_t>(std::lround(std::fmin(255.0, std::fmax(0.0, val))));
        }
    return img;
}

struct Region {
    int x0, y0, x1, y1;
};

// Least-squares translation d with M(x) ~ S(x + d) over a region (one Gauss-Newton step from 0).
void shift_of(const std::vector<uint8_t>& M, const Scene& s, const Region& g, double* dx, double* dy) {
    double a = 0, b = 0, c = 0, e0 = 0, e1 = 0;
    for (int y = g.y0; y < g.y1; ++y)
        for (int x = g.x0; x < g.x1; ++x) {
            const double gx = 0.5 * (s.at(x + 1, y) - s.at(x - 1, y)), gy = 0.5 * (s.at(x, y + 1) - s.at(x, y - 1));
            const double e = M[static_cast<size_t>(y) * W + x] - s.at(x, y);
            a += gx * gx;
            b += gx * gy;
            c += gy * gy;
            e0 += gx * e;
            e1 += gy * e;
        }
    const double det = a * c - b * b;
    *dx = (c * e0 - b * e1) / det;
    *dy = (a * e1 - b * e0) / det;
}

double resid_std(const std::vector<uint8_t>& M, const Scene& s, const Region& g) {
    double s1 = 0, s2 = 0;
    int n = 0;
    for (int y = g.y0; y < g.y1; ++y)
        for (int x = g.x0; x < g.x1; ++x) {
            const double e = M[static_cast<size_t>(y) * W + x] - s.at(x, y);
            s1 += e;
            s2 += e * e;
            ++n;
        }
    return std::sqrt(s2 / n - (s1 / n) * (s1 / n));
}

// <M - mean, hp> / <hp, hp> with hp = scene - 5x5 box mean of the scene (the detail the merge must keep)
double highpass_gain(const std::vector<uint8_t>& M, const Scene& s, const Region& g) {
    double num = 0, den = 0;
    for (int y = g.y0; y < g.y1; ++y)
        for (int x = g.x0; x < g.x1; ++x) {
            double box = 0, mbox = 0;
            for (int yy = -2; yy <= 2; ++yy)
                for (int xx = -2; xx <= 2; ++xx) {
                    box += s.at(x + xx, y + yy);
                    mbox += M[static_cast<size_t>(y + yy) * W + x + xx];
                }
            const double hp = s.at(x, y) - box / 25.0;
            const double mhp = M[static_cast<size_t>(y) * W + x] - mbox / 25.0;
            num += mhp * hp;
            den += hp * hp;
        }
    return num / den;
}

uint64_t fnv(const std::vector<uint8_t>& b) {
    uint64_t h = 1469598103934665603ULL;
    for (uint8_t c : b) h = (h ^ c) * 1099511628211ULL;
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 && argv[1][0] != '-' ? argv[1] : ".";
    const bool no_reject = check::has_flag(argc, argv, "--no-reject");
    const bool no_flow = check::has_flag(argc, argv, "--no-flow");
    const Scene scene(7);
    const double sigma = 4.0;
    const int n = 4;
    std::vector<Motion> mo(n);
    for (int k = 0; k < n; ++k) {
        const double t = k < 2 ? k - 2.0 : k - 1.0;  // -2, -1, 1, 2 frames from the reference
        const double rot = 0.2 * kPi / 180.0 * t;
        mo[k] = Motion{{3.3 * t, -2.1 * t}, {std::cos(rot) - 1.0, -std::sin(rot), std::sin(rot), std::cos(rot) - 1.0}};
    }
    const std::vector<uint8_t> ref = render(scene, nullptr, sigma, 1);
    std::vector<std::vector<uint8_t>> nb;
    for (int k = 0; k < n; ++k)  // the moving square: absent from the reference, elsewhere in every neighbour
        nb.push_back(render(scene, &mo[k], sigma, 100 + k, 200 + 12 * k, 150 - 9 * k));
    std::vector<const uint8_t*> px;
    std::vector<int> strides(n, W);
    std::vector<BurstSeedMap> seeds;  // the global motion only (no bump)
    for (int k = 0; k < n; ++k) {
        px.push_back(nb[k].data());
        Motion g = mo[k];
        g.bump = false;
        seeds.push_back([g](double x, double y, double* u, double* v) { g.inv(x, y, u, v); });
    }
    BurstParams bp;
    if (no_reject) {
        bp.reject_lo = 1e6;
        bp.reject_hi = 2e6;
    }
    if (no_flow) {
        bp.search_coarse = bp.search = 0;
        bp.lk_iters = 0;
    }
    std::vector<uint8_t> out(static_cast<size_t>(W) * H);
    BurstStats st;
    CHECK(burst_merge(ref.data(), W, H, W, px.data(), strides.data(), W, H, seeds.data(), n, bp, out.data(), &st));
    std::printf("merge: eff_frames %.3f, mean_weight %.3f, sigma_D %.3f DN, noise %.2f DN, flow median %.3f p95 %.3f px, "
                "%.1f ms\n",
                st.eff_frames, st.mean_weight, st.sigma_d_dn, st.noise_dn, st.flow_median_px, st.flow_p95_px, st.ms);

    // textured interior away from the border, the flat strip and the moving square's footprints
    const Region tex{80, 16, 190, H - 16};
    const double r_ref = resid_std(ref, scene, tex), r_out = resid_std(out, scene, tex);
    const double gain = r_ref / r_out;
    std::printf("noise gain %.3f (reference %.3f DN, merge %.3f DN)\n", gain, r_ref, r_out);
    CHECK(gain >= 1.8);
    const Region flat{16, 16, 44, H - 16};
    std::printf("flat strip gain %.3f\n", resid_std(ref, scene, flat) / resid_std(out, scene, flat));
    double dx, dy;
    shift_of(out, scene, tex, &dx, &dy);
    std::printf("shift %.4f %.4f px\n", dx, dy);
    CHECK(std::hypot(dx, dy) < 0.03);
    const Region quads[4] = {{80, 16, 135, 120}, {135, 16, 190, 120}, {80, 120, 135, H - 16}, {135, 120, 190, H - 16}};
    for (const Region& q : quads) {
        shift_of(out, scene, q, &dx, &dy);
        std::printf("  quadrant (%d, %d): shift %.4f %.4f px\n", q.x0, q.y0, dx, dy);
        CHECK(std::hypot(dx, dy) < 0.03);
    }
    const double hg = highpass_gain(out, scene, tex), hg_ref = highpass_gain(ref, scene, tex);
    std::printf("high-pass gain %.4f (reference %.4f)\n", hg, hg_ref);
    CHECK(hg >= 0.90 && hg <= 1.05);
    // ghost: footprints of the squares in reference coordinates
    double bias = 0, eref = 0;
    int cnt = 0;
    for (int y = 1; y < H - 1; ++y)
        for (int x = 1; x < W - 1; ++x) {
            bool in = false;
            for (int k = 0; k < n && !in; ++k) {
                double u, v;
                mo[k].inv(x, y, &u, &v);
                const int sx = 200 + 12 * k, sy = 150 - 9 * k;
                in = u >= sx && u < sx + 30 && v >= sy && v < sy + 30;
            }
            if (!in) continue;
            bias += out[static_cast<size_t>(y) * W + x] - scene.at(x, y);
            eref += ref[static_cast<size_t>(y) * W + x] - scene.at(x, y);
            ++cnt;
        }
    std::printf("moving square: %d px, mean(merge - scene) %.3f DN (reference %.3f)\n", cnt, bias / cnt, eref / cnt);
    CHECK(cnt > 1000 && std::fabs(bias / cnt) < 1.0);

    // a seed 40 px off: nothing wrong may be blended
    {
        std::vector<BurstSeedMap> bad;
        for (int k = 0; k < n; ++k) {
            Motion g = mo[k];
            g.bump = false;
            bad.push_back([g](double x, double y, double* u, double* v) {
                g.inv(x, y, u, v);
                *u += 40.0;
            });
        }
        std::vector<uint8_t> o2(out.size());
        BurstStats s2;
        CHECK(burst_merge(ref.data(), W, H, W, px.data(), strides.data(), W, H, bad.data(), n, bp, o2.data(), &s2));
        const Region core{80, 16, 150, H - 16};  // still inside every neighbour after the 40 px offset
        const double r2 = resid_std(o2, scene, core), r0 = resid_std(ref, scene, core);
        std::printf("seed 40 px off: eff_frames %.3f, residual %.3f DN (reference %.3f)\n", s2.eff_frames, r2, r0);
        CHECK(r2 >= 0.95 * r0);
    }
    // identical frames: bit-exact; n = 0: a copy
    {
        std::vector<const uint8_t*> same(n, ref.data());
        std::vector<BurstSeedMap> id(n, [](double x, double y, double* u, double* v) {
            *u = x;
            *v = y;
        });
        std::vector<uint8_t> o3(out.size()), o4(out.size());
        CHECK(burst_merge(ref.data(), W, H, W, same.data(), strides.data(), W, H, id.data(), n, BurstParams(), o3.data()));
        int ndiff = 0, maxd = 0;
        for (size_t q = 0; q < ref.size(); ++q)
            if (o3[q] != ref[q]) {
                ++ndiff;
                maxd = std::max(maxd, std::abs(o3[q] - ref[q]));
            }
        if (ndiff) std::printf("identical frames: %d pixels differ (max %d)\n", ndiff, maxd);
        CHECK(o3 == ref);
        CHECK(burst_merge(ref.data(), W, H, W, nullptr, nullptr, 0, 0, nullptr, 0, BurstParams(), o4.data()));
        CHECK(o4 == ref);
        CHECK(!burst_merge(ref.data(), 8, 8, 8, nullptr, nullptr, 0, 0, nullptr, 0, BurstParams(), o4.data()));
    }

    const std::string hash_file = dir + "/burst_hash.txt";
    if (check::has_flag(argc, argv, "--write-hash")) {
        std::ofstream(hash_file) << fnv(out) << "\n";
    } else if (check::has_flag(argc, argv, "--check-hash")) {
        std::ifstream f(hash_file);
        uint64_t h = 0;
        CHECK(static_cast<bool>(f >> h));
        std::printf("digest %llu vs 1-thread %llu\n", static_cast<unsigned long long>(fnv(out)),
                    static_cast<unsigned long long>(h));
        CHECK(h == fnv(out));
    }
    return check::finish("test_burst");
}
