// holoscan-core: burst merge of aligned neighbouring frames into a reference frame (see burst.hpp, docs/BURST.md).
// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/burst.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

#include "holoscan_core/recon.hpp"  // image_noise
#include "parallel.hpp"

namespace holoscan_core {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Plane {  // float image with a validity mask
    int w = 0, h = 0;
    std::vector<float> v;
    std::vector<uint8_t> m;
};

// Seed-map nodes at (i s, j s); bilinear in between, the edge cells extrapolated linearly beyond the last node.
struct Grid {
    int gw = 0, gh = 0, s = 8;
    std::vector<double> u, v;
    void eval(double x, double y, double* uo, double* vo) const {
        const double fx = x / s, fy = y / s;
        const int i = std::min(std::max(static_cast<int>(std::floor(fx)), 0), gw - 2);
        const int j = std::min(std::max(static_cast<int>(std::floor(fy)), 0), gh - 2);
        const double a = fx - i, b = fy - j;
        const size_t k = static_cast<size_t>(j) * gw + i;
        *uo = (1 - b) * ((1 - a) * u[k] + a * u[k + 1]) + b * ((1 - a) * u[k + gw] + a * u[k + gw + 1]);
        *vo = (1 - b) * ((1 - a) * v[k] + a * v[k + 1]) + b * ((1 - a) * v[k + gw] + a * v[k + gw + 1]);
    }
};

Grid make_grid(const BurstSeedMap& f, int w, int h, int s) {
    Grid g;
    g.s = std::max(1, s);
    g.gw = (w - 1) / g.s + 2;
    g.gh = (h - 1) / g.s + 2;
    g.u.resize(static_cast<size_t>(g.gw) * g.gh);
    g.v.resize(g.u.size());
    for (int j = 0; j < g.gh; ++j)  // serial: the seed map need not be thread-safe
        for (int i = 0; i < g.gw; ++i) {
            const size_t k = static_cast<size_t>(j) * g.gw + i;
            f(static_cast<double>(i) * g.s, static_cast<double>(j) * g.s, &g.u[k], &g.v[k]);
        }
    return g;
}

inline bool sample_u8(const uint8_t* img, int w, int h, int stride, double x, double y, float* out) {
    if (!(x >= 0 && y >= 0 && x <= w - 1 && y <= h - 1)) return false;
    const int x0 = std::min(static_cast<int>(x), w - 2), y0 = std::min(static_cast<int>(y), h - 2);
    const double a = x - x0, b = y - y0;
    const uint8_t* p = img + static_cast<size_t>(y0) * stride + x0;
    *out = static_cast<float>((1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * p[stride] + a * p[stride + 1]));
    return true;
}

inline bool sample_f(const Plane& P, double x, double y, float* out) {
    if (!(x >= 0 && y >= 0 && x <= P.w - 1 && y <= P.h - 1)) return false;
    const int x0 = std::min(static_cast<int>(x), P.w - 2), y0 = std::min(static_cast<int>(y), P.h - 2);
    const size_t k = static_cast<size_t>(y0) * P.w + x0;
    if (!(P.m[k] && P.m[k + 1] && P.m[k + P.w] && P.m[k + P.w + 1])) return false;
    const double a = x - x0, b = y - y0;
    *out = static_cast<float>((1 - b) * ((1 - a) * P.v[k] + a * P.v[k + 1]) +
                              b * ((1 - a) * P.v[k + P.w] + a * P.v[k + P.w + 1]));
    return true;
}

// 2x2 box mean; a coarse pixel is valid only when its four fine pixels are.
Plane down(const Plane& a) {
    Plane b;
    b.w = a.w / 2;
    b.h = a.h / 2;
    b.v.assign(static_cast<size_t>(b.w) * b.h, 0.0f);
    b.m.assign(b.v.size(), 0);
    parallel_for(b.h, [&](int y) {
        for (int x = 0; x < b.w; ++x) {
            const size_t k = static_cast<size_t>(2 * y) * a.w + 2 * x;
            if (a.m[k] && a.m[k + 1] && a.m[k + a.w] && a.m[k + a.w + 1]) {
                b.v[static_cast<size_t>(y) * b.w + x] = 0.25f * (a.v[k] + a.v[k + 1] + a.v[k + a.w] + a.v[k + a.w + 1]);
                b.m[static_cast<size_t>(y) * b.w + x] = 1;
            }
        }
    });
    return b;
}

// Tile flow on one level: tile (i, j) covers [i S, i S + T) x [j S, j S + T), S = T / 2; its displacement d means
// W(x + d) ~ R(x) over the tile. Pixels between tile centres interpolate bilinearly; beyond them the edge value holds.
struct Field {
    int nx = 1, ny = 1, S = 8, T = 16;
    std::vector<float> dx, dy;
    std::vector<uint8_t> textured;
    void at(double x, double y, float* ox, float* oy) const {
        double fx = (x - 0.5 * (T - 1)) / S, fy = (y - 0.5 * (T - 1)) / S;
        fx = std::min(std::max(fx, 0.0), static_cast<double>(nx - 1));
        fy = std::min(std::max(fy, 0.0), static_cast<double>(ny - 1));
        const int i0 = std::min(static_cast<int>(fx), nx - 1), j0 = std::min(static_cast<int>(fy), ny - 1);
        const int i1 = std::min(i0 + 1, nx - 1), j1 = std::min(j0 + 1, ny - 1);
        const double a = fx - i0, b = fy - j0;
        const size_t k00 = static_cast<size_t>(j0) * nx + i0, k01 = static_cast<size_t>(j0) * nx + i1;
        const size_t k10 = static_cast<size_t>(j1) * nx + i0, k11 = static_cast<size_t>(j1) * nx + i1;
        *ox = static_cast<float>((1 - b) * ((1 - a) * dx[k00] + a * dx[k01]) + b * ((1 - a) * dx[k10] + a * dx[k11]));
        *oy = static_cast<float>((1 - b) * ((1 - a) * dy[k00] + a * dy[k01]) + b * ((1 - a) * dy[k10] + a * dy[k11]));
    }
};

inline int tiles_along(int len, int T, int S) { return len <= T ? 1 : (len - T) / S + 1; }

double tile_cost(const Plane& R, const Plane& W, int x0, int y0, int x1, int y1, int ox, int oy) {
    double s = 0;
    int c = 0;
    for (int y = y0; y < y1; ++y) {
        const int ys = y + oy;
        if (ys < 0 || ys >= W.h) continue;
        for (int x = x0; x < x1; ++x) {
            const int xs = x + ox;
            if (xs < 0 || xs >= W.w) continue;
            const size_t k = static_cast<size_t>(ys) * W.w + xs;
            if (!W.m[k]) continue;
            const double d = static_cast<double>(W.v[k]) - R.v[static_cast<size_t>(y) * R.w + x];
            s += d * d;
            ++c;
        }
    }
    return c > 0 && 2 * c >= (x1 - x0) * (y1 - y0) ? s / c : kInf;
}

// Sub-pixel offset of a parabola through (-1, a), (0, b), (1, c); 0 when not a minimum.
inline double parabola(double a, double b, double c) {
    if (!(std::isfinite(a) && std::isfinite(b) && std::isfinite(c))) return 0.0;
    const double den = a - 2 * b + c;
    if (!(den > 0)) return 0.0;
    return std::min(0.5, std::max(-0.5, 0.5 * (a - c) / den));
}

Field align_level(const Plane& R, const Plane& W, const Field* coarse, int T, int search, double tex_thr, int lk_iters) {
    Field f;
    f.T = T;
    f.S = std::max(1, T / 2);
    f.nx = tiles_along(R.w, T, f.S);
    f.ny = tiles_along(R.h, T, f.S);
    const size_t nt = static_cast<size_t>(f.nx) * f.ny;
    f.dx.assign(nt, 0.0f);
    f.dy.assign(nt, 0.0f);
    f.textured.assign(nt, 0);
    const int side = 2 * search + 1;
    parallel_for(static_cast<int>(nt), [&](int t) {
        const int i = t % f.nx, j = t / f.nx;
        const int x0 = i * f.S, y0 = j * f.S;
        const int x1 = std::min(x0 + T, R.w), y1 = std::min(y0 + T, R.h);
        double gx0 = 0, gy0 = 0;
        if (coarse) {
            float cx, cy;
            coarse->at((x0 + 0.5 * (x1 - x0 - 1) - 0.5) / 2.0, (y0 + 0.5 * (y1 - y0 - 1) - 0.5) / 2.0, &cx, &cy);
            gx0 = 2.0 * cx;
            gy0 = 2.0 * cy;
        }
        // structure tensor of the reference over the tile (central differences)
        double a = 0, b = 0, c = 0;
        int cnt = 0;
        for (int y = std::max(y0, 1); y < std::min(y1, R.h - 1); ++y)
            for (int x = std::max(x0, 1); x < std::min(x1, R.w - 1); ++x) {
                const size_t k = static_cast<size_t>(y) * R.w + x;
                const double gx = 0.5 * (R.v[k + 1] - R.v[k - 1]), gy = 0.5 * (R.v[k + R.w] - R.v[k - R.w]);
                a += gx * gx;
                b += gx * gy;
                c += gy * gy;
                ++cnt;
            }
        double dx = gx0, dy = gy0;
        if (cnt > 0) {
            const double am = a / cnt, bm = b / cnt, cm = c / cnt;
            const double lmin = 0.5 * (am + cm) - std::sqrt(0.25 * (am - cm) * (am - cm) + bm * bm);
            if (lmin > tex_thr) {
                f.textured[t] = 1;
                const int bx = static_cast<int>(std::lround(gx0)), by = static_cast<int>(std::lround(gy0));
                std::vector<double> cost(static_cast<size_t>(side) * side);
                int best = -1;
                for (int oy = -search; oy <= search; ++oy)
                    for (int ox = -search; ox <= search; ++ox) {
                        const int q = (oy + search) * side + (ox + search);
                        cost[q] = tile_cost(R, W, x0, y0, x1, y1, bx + ox, by + oy);
                        if (std::isfinite(cost[q]) && (best < 0 || cost[q] < cost[best])) best = q;
                    }
                if (best >= 0) {
                    const int ox = best % side - search, oy = best / side - search;
                    double sx = 0, sy = 0;
                    if (ox > -search && ox < search) sx = parabola(cost[best - 1], cost[best], cost[best + 1]);
                    if (oy > -search && oy < search) sy = parabola(cost[best - side], cost[best], cost[best + side]);
                    dx = bx + ox + sx;
                    dy = by + oy + sy;
                    // Lucas-Kanade with the reference gradient, d += -H^-1 sum g (W(x + d) - R(x)), from the integer
                    // optimum (the parabola is biased towards whole pixels; it stays the fallback on divergence)
                    const double d0x = dx, d0y = dy;
                    if (lk_iters > 0) {
                        dx = bx + ox;
                        dy = by + oy;
                    }
                    for (int it = 0; it < lk_iters; ++it) {
                        double ha = 0, hb = 0, hc = 0, e0 = 0, e1 = 0;
                        for (int y = std::max(y0, 1); y < std::min(y1, R.h - 1); ++y)
                            for (int x = std::max(x0, 1); x < std::min(x1, R.w - 1); ++x) {
                                float wv;
                                if (!sample_f(W, x + dx, y + dy, &wv)) continue;
                                const size_t k = static_cast<size_t>(y) * R.w + x;
                                const double gx = 0.5 * (R.v[k + 1] - R.v[k - 1]);
                                const double gy = 0.5 * (R.v[k + R.w] - R.v[k - R.w]);
                                const double e = wv - R.v[k];
                                ha += gx * gx;
                                hb += gx * gy;
                                hc += gy * gy;
                                e0 += gx * e;
                                e1 += gy * e;
                            }
                        const double det = ha * hc - hb * hb;
                        if (!(det > 0)) break;
                        const double ux = -(hc * e0 - hb * e1) / det, uy = -(ha * e1 - hb * e0) / det;
                        dx += ux;
                        dy += uy;
                        if (std::hypot(dx - d0x, dy - d0y) > 1.5) {  // diverged: keep the search result
                            dx = d0x;
                            dy = d0y;
                            break;
                        }
                        if (std::hypot(ux, uy) < 1e-3) break;
                    }
                }
            }
        }
        f.dx[t] = static_cast<float>(dx);
        f.dy[t] = static_cast<float>(dy);
    });
    // Outliers (a wrong minimum in weak or repetitive texture): a tile more than 1 px (at this level) from the
    // component-wise median of its 3 x 3 tile neighbourhood takes that median.
    std::vector<float> mx = f.dx, my = f.dy;
    parallel_for(static_cast<int>(nt), [&](int t) {
        const int i = t % f.nx, j = t / f.nx;
        float vx[9], vy[9];
        int c = 0;
        for (int jj = std::max(0, j - 1); jj <= std::min(f.ny - 1, j + 1); ++jj)
            for (int ii = std::max(0, i - 1); ii <= std::min(f.nx - 1, i + 1); ++ii) {
                vx[c] = f.dx[static_cast<size_t>(jj) * f.nx + ii];
                vy[c] = f.dy[static_cast<size_t>(jj) * f.nx + ii];
                ++c;
            }
        std::nth_element(vx, vx + c / 2, vx + c);
        std::nth_element(vy, vy + c / 2, vy + c);
        if (std::hypot(f.dx[t] - vx[c / 2], f.dy[t] - vy[c / 2]) > 1.0f) {
            mx[t] = vx[c / 2];
            my[t] = vy[c / 2];
        }
    });
    f.dx.swap(mx);
    f.dy.swap(my);
    return f;
}

// Reference noise per intensity bin (256 / bins DN wide): image_noise's estimate (std of the 3x3-box residual in
// 16 x 16 blocks, 10th percentile, same corrections) over the blocks whose mean falls in the bin; a bin with fewer
// than 8 blocks takes the global value. Shot noise makes bright bins noisier than the global (darkest-flat) value.
void noise_by_bin(const Plane& R, double global, int bins, double* out) {
    const int w = R.w, h = R.h, b = 16;
    std::vector<std::vector<double>> stds(bins);
    for (int by = 0; by + b <= h; by += b)
        for (int bx = 0; bx + b <= w; bx += b) {
            double s = 0, s2 = 0, sum = 0;
            int c = 0;
            for (int y = by; y < by + b; ++y)
                for (int x = bx; x < bx + b; ++x) {
                    const size_t k = static_cast<size_t>(y) * w + x;
                    sum += R.v[k];
                    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) continue;
                    double m = 0;
                    for (int yy = -1; yy <= 1; ++yy)
                        for (int xx = -1; xx <= 1; ++xx) m += R.v[k + static_cast<ptrdiff_t>(yy) * w + xx];
                    const double r = R.v[k] - m / 9.0;
                    s += r;
                    s2 += r * r;
                    ++c;
                }
            if (c < b * b / 2) continue;
            const double mu = s / c;
            const int bin = std::min(bins - 1, static_cast<int>(sum / (b * b)) / (256 / bins));
            stds[bin].push_back(std::sqrt(std::max(0.0, s2 / c - mu * mu)));
        }
    for (int i = 0; i < bins; ++i) {
        if (stds[i].size() < 8) {
            out[i] = global;
            continue;
        }
        std::sort(stds[i].begin(), stds[i].end());
        const double p10 = stds[i][static_cast<size_t>(0.1 * (stds[i].size() - 1))];
        out[i] = std::max(0.5, p10 / std::sqrt(8.0 / 9.0) / (1.0 - 1.2816 / std::sqrt(2.0 * b * b)));
    }
}

}  // namespace

bool burst_merge(const uint8_t* ref, int w, int h, int stride, const uint8_t* const* nbr, const int* nbr_stride,
                 int nbr_w, int nbr_h, const BurstSeedMap* seed, int n, const BurstParams& p, uint8_t* out,
                 BurstStats* stats) {
    if (!ref || !out || w < 16 || h < 16 || stride < w || n < 0 || p.tile < 4 || p.levels < 1 ||
        !(p.reject_hi > p.reject_lo) || (n > 0 && (!nbr || !nbr_stride || !seed || nbr_w < 2 || nbr_h < 2)))
        return false;
    for (int k = 0; k < n; ++k)
        if (!nbr[k] || nbr_stride[k] < nbr_w || !seed[k]) return false;
    const auto t0 = std::chrono::steady_clock::now();
    BurstStats st;
    st.neighbours = n;
    const size_t np = static_cast<size_t>(w) * h;
    if (n == 0) {
        for (int y = 0; y < h; ++y) std::memcpy(out + static_cast<size_t>(y) * w, ref + static_cast<size_t>(y) * stride, w);
        if (stats) *stats = st;
        return true;
    }
    const double sigma = std::max(image_noise(ref, w, h, stride), 0.5);
    st.noise_dn = sigma;

    // reference pyramid
    std::vector<Plane> Rp(1);
    Rp[0].w = w;
    Rp[0].h = h;
    Rp[0].v.resize(np);
    Rp[0].m.assign(np, 1);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) Rp[0].v[static_cast<size_t>(y) * w + x] = ref[static_cast<size_t>(y) * stride + x];
    int levels = 1;
    while (levels < p.levels && (Rp.back().w / 2) >= 2 * p.tile && (Rp.back().h / 2) >= 2 * p.tile) {
        Rp.push_back(down(Rp.back()));
        ++levels;
    }

    std::vector<std::vector<float>> A(n), D(n);
    std::vector<std::vector<uint8_t>> Dm(n);
    std::vector<float> flows;
    for (int k = 0; k < n; ++k) {
        const Grid g = make_grid(seed[k], w, h, p.grid);
        // seed-warped neighbour on the reference grid
        Plane W0;
        W0.w = w;
        W0.h = h;
        W0.v.assign(np, 0.0f);
        W0.m.assign(np, 0);
        parallel_for(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                double u, v;
                g.eval(x, y, &u, &v);
                float s;
                const size_t q = static_cast<size_t>(y) * w + x;
                if (sample_u8(nbr[k], nbr_w, nbr_h, nbr_stride[k], u, v, &s)) {
                    W0.v[q] = s;
                    W0.m[q] = 1;
                }
            }
        });
        std::vector<Plane> Wp(1);
        Wp[0] = std::move(W0);
        for (int l = 1; l < levels; ++l) Wp.push_back(down(Wp.back()));
        Field f;
        for (int l = levels - 1; l >= 0; --l) {
            const double sl = sigma / std::pow(2.0, l);
            // textured: the smaller structure-tensor eigenvalue above twice its pure-noise value (sigma_l^2 / 2 for
            // central differences), i.e. the signal's gradient power at least equal to the noise's
            f = align_level(Rp[l], Wp[l], l == levels - 1 ? nullptr : &f, p.tile,
                            l == levels - 1 ? p.search_coarse : p.search, sl * sl, p.lk_iters);
        }
        for (size_t t = 0; t < f.dx.size(); ++t)
            if (f.textured[t]) flows.push_back(std::hypot(f.dx[t], f.dy[t]));
        Wp.clear();
        // aligned neighbour: one bilinear sample of the raw image through the seed map at the corrected position
        std::vector<float>& Ak = A[k];
        std::vector<uint8_t> Am(np, 0);
        Ak.assign(np, 0.0f);
        parallel_for(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                float ddx, ddy;
                f.at(x, y, &ddx, &ddy);
                double u, v;
                g.eval(x + ddx, y + ddy, &u, &v);
                float s;
                const size_t q = static_cast<size_t>(y) * w + x;
                if (sample_u8(nbr[k], nbr_w, nbr_h, nbr_stride[k], u, v, &s)) {
                    Ak[q] = s;
                    Am[q] = 1;
                }
            }
        });
        // 3x3 mean difference to the reference; valid when all nine samples are
        D[k].assign(np, 0.0f);
        Dm[k].assign(np, 0);
        std::vector<float>& Dk = D[k];
        std::vector<uint8_t>& Dmk = Dm[k];
        parallel_for(h, [&](int y) {
            if (y == 0 || y == h - 1) return;
            for (int x = 1; x < w - 1; ++x) {
                double s = 0;
                bool ok = true;
                for (int yy = y - 1; yy <= y + 1 && ok; ++yy)
                    for (int xx = x - 1; xx <= x + 1; ++xx) {
                        const size_t q = static_cast<size_t>(yy) * w + xx;
                        if (!Am[q]) {
                            ok = false;
                            break;
                        }
                        s += static_cast<double>(Ak[q]) - Rp[0].v[q];
                    }
                if (ok) {
                    Dk[static_cast<size_t>(y) * w + x] = static_cast<float>(s / 9.0);
                    Dmk[static_cast<size_t>(y) * w + x] = 1;
                }
            }
        });
    }

    // sigma_D per reference intensity bin: 1.4826 x median |D| over all neighbours (histogram, 1/64 DN steps)
    constexpr int kBins = 8, kSteps = 64 * 64;
    std::vector<uint64_t> hist(static_cast<size_t>(kBins + 1) * kSteps, 0);  // row kBins: all pixels
    for (int k = 0; k < n; ++k)
        for (size_t q = 0; q < np; ++q) {
            if (!Dm[k][q]) continue;
            const int s = std::min(kSteps - 1, static_cast<int>(std::fabs(D[k][q]) * 64.0));
            const int b = std::min(kBins - 1, static_cast<int>(Rp[0].v[q]) / (256 / kBins));
            ++hist[static_cast<size_t>(b) * kSteps + s];
            ++hist[static_cast<size_t>(kBins) * kSteps + s];
        }
    auto median_of = [&](int b, uint64_t* count) {
        uint64_t tot = 0;
        for (int s = 0; s < kSteps; ++s) tot += hist[static_cast<size_t>(b) * kSteps + s];
        *count = tot;
        if (tot == 0) return 0.0;
        uint64_t acc = 0;
        for (int s = 0; s < kSteps; ++s) {
            acc += hist[static_cast<size_t>(b) * kSteps + s];
            if (2 * acc >= tot) return (s + 0.5) / 64.0;
        }
        return kSteps / 64.0;
    };
    // The measured value is clamped to [0.5, 2] x the pure-noise std of D predicted from the reference alone
    // (sigma_bin x sqrt(2) / 3: two frames' noise, 3x3 mean): a frame misaligned almost everywhere (so that the median
    // itself measures misalignment) cannot widen the acceptance, and correlated sensor noise (demosaicing) may still
    // widen it up to 2x.
    double model[kBins];
    noise_by_bin(Rp[0], sigma, kBins, model);
    uint64_t c_all = 0;
    const double s_all = 1.4826 * median_of(kBins, &c_all);
    double sd[kBins];
    std::vector<double> sds;
    for (int b = 0; b < kBins; ++b) {
        uint64_t c = 0;
        const double m = median_of(b, &c);
        const double pred = model[b] * std::sqrt(2.0) / 3.0;
        sd[b] = std::min(2.0 * pred, std::max(0.5 * pred, c >= 2000 ? 1.4826 * m : s_all));
        if (c >= 2000) sds.push_back(sd[b]);
    }
    if (sds.empty()) sds.push_back(s_all);
    std::nth_element(sds.begin(), sds.begin() + sds.size() / 2, sds.end());
    st.sigma_d_dn = sds[sds.size() / 2];

    // weights and the merge
    std::vector<double> row_w(h, 0.0), row_den(h, 0.0);
    const double lo = p.reject_lo, hi = p.reject_hi;
    parallel_for(h, [&](int y) {
        double sw = 0, sden = 0;
        for (int x = 0; x < w; ++x) {
            const size_t q = static_cast<size_t>(y) * w + x;
            const double r = Rp[0].v[q];
            const double s = sd[std::min(kBins - 1, static_cast<int>(r) / (256 / kBins))];
            double num = r, den = 1.0;
            for (int k = 0; k < n; ++k) {
                if (!Dm[k][q]) continue;
                const double z = std::fabs(D[k][q]) / s;
                const double wk = z <= lo ? 1.0 : (z >= hi ? 0.0 : (hi - z) / (hi - lo));
                num += wk * A[k][q];
                den += wk;
                sw += wk;
            }
            sden += den;
            out[q] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::round(num / den))));
        }
        row_w[y] = sw;
        row_den[y] = sden;
    });
    double sw = 0, sden = 0;
    for (int y = 0; y < h; ++y) {
        sw += row_w[y];
        sden += row_den[y];
    }
    st.mean_weight = sw / (static_cast<double>(np) * n);
    st.eff_frames = sden / static_cast<double>(np);
    if (!flows.empty()) {
        std::vector<float> fl = flows;
        std::nth_element(fl.begin(), fl.begin() + fl.size() / 2, fl.end());
        st.flow_median_px = fl[fl.size() / 2];
        const size_t i95 = std::min(fl.size() - 1, static_cast<size_t>(0.95 * fl.size()));
        std::nth_element(fl.begin(), fl.begin() + i95, fl.end());
        st.flow_p95_px = fl[i95];
    }
    st.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stats) *stats = st;
    return true;
}

}  // namespace holoscan_core
