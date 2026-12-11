// holoscan-core: feature tracks for the pose stage — Shi-Tomasi corners and pyramidal Lucas-Kanade (Bouguet),
// gyro-predicted and checked forward-backward. Port of python/holoscan_core/tracks.py, which uses OpenCV's
// goodFeaturesToTrack / calcOpticalFlowPyrLK; this follows the same algorithms and parameters without OpenCV.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "holoscan_core/pose.hpp"
#include "parallel.hpp"

namespace holoscan_core {

namespace {

inline int reflect101(int i, int n) {
    if (n <= 1) return 0;  // CO-15: n == 0 looped forever; n == 1 was already guarded
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

struct FImg {
    int w = 0, h = 0;
    std::vector<float> p;
    float at(int x, int y) const { return p[static_cast<size_t>(reflect101(y, h)) * w + reflect101(x, w)]; }
    float bilinear(float x, float y) const {
        const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
        const float ax = x - x0, ay = y - y0;
        if (x0 >= 0 && y0 >= 0 && x0 + 1 < w && y0 + 1 < h) {
            const float* r0 = &p[static_cast<size_t>(y0) * w + x0];
            const float* r1 = r0 + w;
            return (1 - ay) * ((1 - ax) * r0[0] + ax * r0[1]) + ay * ((1 - ax) * r1[0] + ax * r1[1]);
        }
        return (1 - ay) * ((1 - ax) * at(x0, y0) + ax * at(x0 + 1, y0)) +
               ay * ((1 - ax) * at(x0, y0 + 1) + ax * at(x0 + 1, y0 + 1));
    }
    float at0(int x, int y) const { return x < 0 || y < 0 || x >= w || y >= h ? 0.f : p[static_cast<size_t>(y) * w + x]; }
    // Bilinear with a zero border: cv::calcOpticalFlowPyrLK pads its derivative images with BORDER_CONSTANT, so a
    // window overlapping the image edge gets no gradient there (reflecting the derivative values would flip the
    // sign of the gradient against the reflected intensity and make the iteration diverge near the border).
    float bilinear0(float x, float y) const {
        const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
        const float ax = x - x0, ay = y - y0;
        return (1 - ay) * ((1 - ax) * at0(x0, y0) + ax * at0(x0 + 1, y0)) +
               ay * ((1 - ax) * at0(x0, y0 + 1) + ax * at0(x0 + 1, y0 + 1));
    }
};

// The image functions below write into caller-owned images: the tracker keeps two pyramids and reuses their
// buffers frame after frame (allocating and first touching them per frame cost as much as filling them).
void from_gray(const GrayImage& g, FImg* f) {
    f->w = g.width;
    f->h = g.height;
    f->p.resize(static_cast<size_t>(f->w) * f->h);
    parallel_for(f->h, [&](int y) {
        const uint8_t* src = &g.data[static_cast<size_t>(y) * g.stride];
        float* dst = &f->p[static_cast<size_t>(y) * f->w];
        for (int x = 0; x < f->w; ++x) dst[x] = src[x];
    }, 32);
}

FImg from_gray(const GrayImage& g) {
    FImg f;
    from_gray(g, &f);
    return f;
}

// cv::pyrDown: 5-tap binomial, reflect-101 border, size ((w+1)/2, (h+1)/2).
void pyr_down(const FImg& s, FImg* dst, FImg* scratch) {
    static const float k[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    FImg& d = *dst;
    d.w = (s.w + 1) / 2;
    d.h = (s.h + 1) / 2;
    FImg& tmp = *scratch;  // horizontal pass at full height
    tmp.w = d.w;
    tmp.h = s.h;
    tmp.p.resize(static_cast<size_t>(tmp.w) * tmp.h);
    // Interior pixels read their taps directly (same taps, same order of operations as the reflecting path, so the
    // values are the same); only the border goes through reflect101.
    parallel_for(s.h, [&](int y) {
        const float* row = &s.p[static_cast<size_t>(y) * s.w];
        float* out = &tmp.p[static_cast<size_t>(y) * tmp.w];
        auto border = [&](int x) {
            float a = 0;
            for (int i = 0; i < 5; ++i) a += k[i] * s.at(2 * x + i - 2, y);
            out[x] = a;
        };
        const int xa = std::min(1, d.w), xb = std::max(xa, std::min(d.w, (s.w - 3) / 2 + 1));
        for (int x = 0; x < xa; ++x) border(x);
        for (int x = xa; x < xb; ++x) {
            float a = 0;
            for (int i = 0; i < 5; ++i) a += k[i] * row[2 * x + i - 2];
            out[x] = a;
        }
        for (int x = xb; x < d.w; ++x) border(x);
    }, 8);
    d.p.resize(static_cast<size_t>(d.w) * d.h);
    parallel_for(d.h, [&](int y) {
        float* out = &d.p[static_cast<size_t>(y) * d.w];
        if (2 * y - 2 < 0 || 2 * y + 2 > tmp.h - 1) {
            for (int x = 0; x < d.w; ++x) {
                float a = 0;
                for (int i = 0; i < 5; ++i) a += k[i] * tmp.at(x, 2 * y + i - 2);
                out[x] = a;
            }
            return;
        }
        const float* r[5];
        for (int i = 0; i < 5; ++i) r[i] = &tmp.p[static_cast<size_t>(2 * y + i - 2) * tmp.w];
        for (int x = 0; x < d.w; ++x) {
            float a = 0;
            for (int i = 0; i < 5; ++i) a += k[i] * r[i][x];
            out[x] = a;
        }
    }, 8);
}

// Scharr derivatives normalised to intensity per pixel.
void scharr(const FImg& s, FImg* dx, FImg* dy) {
    dx->w = dy->w = s.w;
    dx->h = dy->h = s.h;
    dx->p.resize(s.p.size());
    dy->p.resize(s.p.size());
    parallel_for(s.h, [&](int y) {
        float* ox = &dx->p[static_cast<size_t>(y) * s.w];
        float* oy = &dy->p[static_cast<size_t>(y) * s.w];
        auto px = [&](int x, float a, float b, float c, float d, float f, float g, float h, float i) {
            ox[x] = (3 * (c - a) + 10 * (f - d) + 3 * (i - g)) / 32.f;
            oy[x] = (3 * (g - a) + 10 * (h - b) + 3 * (i - c)) / 32.f;
        };
        auto border = [&](int x) {
            px(x, s.at(x - 1, y - 1), s.at(x, y - 1), s.at(x + 1, y - 1), s.at(x - 1, y), s.at(x + 1, y),
               s.at(x - 1, y + 1), s.at(x, y + 1), s.at(x + 1, y + 1));
        };
        if (y < 1 || y >= s.h - 1 || s.w < 3) {
            for (int x = 0; x < s.w; ++x) border(x);
            return;
        }
        const float* r0 = &s.p[static_cast<size_t>(y - 1) * s.w];
        const float* r1 = r0 + s.w;
        const float* r2 = r1 + s.w;
        border(0);
        for (int x = 1; x < s.w - 1; ++x)
            px(x, r0[x - 1], r0[x], r0[x + 1], r1[x - 1], r1[x + 1], r2[x - 1], r2[x], r2[x + 1]);
        border(s.w - 1);
    }, 8);
}

struct Pyramid {
    std::vector<FImg> img, dx, dy;
    FImg scratch;
};

void build_pyramid(const GrayImage& g, int max_level, int win, Pyramid* out) {
    Pyramid& p = *out;
    size_t levels = 1;
    int w = g.width, h = g.height;
    for (int l = 0; l < max_level; ++l) {
        w = (w + 1) / 2;
        h = (h + 1) / 2;
        if (w <= win || h <= win) break;
        ++levels;
    }
    p.img.resize(levels);
    p.dx.resize(levels);
    p.dy.resize(levels);
    from_gray(g, &p.img[0]);
    for (size_t l = 1; l < levels; ++l) pyr_down(p.img[l - 1], &p.img[l], &p.scratch);
    for (size_t l = 0; l < levels; ++l) scharr(p.img[l], &p.dx[l], &p.dy[l]);
}

// out[j*win + i] = I.bilinear(x + i, y + j): one set of bilinear weights for the whole window.
void sample_window(const FImg& I, float x, float y, int win, float* out, bool zero_border = false) {
    const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    if (x0 >= 0 && y0 >= 0 && x0 + win < I.w && y0 + win < I.h) {
        const float ax = x - x0, ay = y - y0;
        const float w00 = (1 - ay) * (1 - ax), w01 = (1 - ay) * ax, w10 = ay * (1 - ax), w11 = ay * ax;
        for (int j = 0; j < win; ++j) {
            const float* r0 = &I.p[static_cast<size_t>(y0 + j) * I.w + x0];
            const float* r1 = r0 + I.w;
            float* o = out + static_cast<size_t>(j) * win;
            for (int i = 0; i < win; ++i) o[i] = w00 * r0[i] + w01 * r0[i + 1] + w10 * r1[i] + w11 * r1[i + 1];
        }
        return;
    }
    for (int j = 0; j < win; ++j)
        for (int i = 0; i < win; ++i)
            out[static_cast<size_t>(j) * win + i] = zero_border ? I.bilinear0(x + i, y + j) : I.bilinear(x + i, y + j);
}

// Bouguet pyramidal LK for one point; `next` holds the initial guess (level-0 pixels) and receives the result.
bool lk_point(const Pyramid& A, const Pyramid& B, float px, float py, float* nx, float* ny, const TrackerParams& prm) {
    const int L = static_cast<int>(std::min(A.img.size(), B.img.size())) - 1;
    const int win = prm.win, half = (win - 1) / 2;
    const float min_eig = 1e-4f * 1024.f;  // OpenCV's threshold in its fixed-point gradient scale
    thread_local std::vector<float> Iw, Gx, Gy, Jw;
    Iw.resize(static_cast<size_t>(win) * win);
    Gx.resize(Iw.size());
    Gy.resize(Iw.size());
    Jw.resize(Iw.size());
    float gx = *nx / static_cast<float>(1 << L), gy = *ny / static_cast<float>(1 << L);
    bool ok = true;
    for (int l = L; l >= 0; --l) {
        const float sc = 1.f / static_cast<float>(1 << l);
        const float ux = px * sc - half, uy = py * sc - half;
        const FImg& I = A.img[l];
        if (std::floor(ux) < -win || std::floor(ux) >= I.w || std::floor(uy) < -win || std::floor(uy) >= I.h) {
            if (l == 0) return false;
            gx *= 2;
            gy *= 2;
            continue;
        }
        double a11 = 0, a12 = 0, a22 = 0;
        sample_window(I, ux, uy, win, Iw.data());
        sample_window(A.dx[l], ux, uy, win, Gx.data(), true);
        sample_window(A.dy[l], ux, uy, win, Gy.data(), true);
        for (size_t k = 0; k < Iw.size(); ++k) {
            a11 += Gx[k] * Gx[k];
            a12 += Gx[k] * Gy[k];
            a22 += Gy[k] * Gy[k];
        }
        const double D = a11 * a22 - a12 * a12;
        const double me = (a22 + a11 - std::sqrt((a11 - a22) * (a11 - a22) + 4.0 * a12 * a12)) / (2.0 * win * win);
        if (me < min_eig || D < 1.1920929e-07) {
            if (l == 0) ok = false;
            if (l > 0) { gx *= 2; gy *= 2; }
            continue;
        }
        const FImg& J = B.img[l];
        float pdx = 0, pdy = 0;
        for (int it = 0; it < prm.max_iter; ++it) {
            const float vx = gx - half, vy = gy - half;
            if (std::floor(vx) < -win || std::floor(vx) >= J.w || std::floor(vy) < -win || std::floor(vy) >= J.h) {
                if (l == 0) ok = false;
                break;
            }
            double b1 = 0, b2 = 0;
            sample_window(J, vx, vy, win, Jw.data());
            for (size_t k = 0; k < Jw.size(); ++k) {
                const float diff = Jw[k] - Iw[k];
                b1 += diff * Gx[k];
                b2 += diff * Gy[k];
            }
            const float ddx = static_cast<float>((a12 * b2 - a22 * b1) / D);
            const float ddy = static_cast<float>((a12 * b1 - a11 * b2) / D);
            gx += ddx;
            gy += ddy;
            if (ddx * ddx + ddy * ddy <= prm.eps * prm.eps) break;
            if (it > 0 && std::fabs(ddx + pdx) < 0.01f && std::fabs(ddy + pdy) < 0.01f) {
                gx -= ddx * 0.5f;
                gy -= ddy * 0.5f;
                break;
            }
            pdx = ddx;
            pdy = ddy;
        }
        if (!ok) return false;
        if (l > 0) {
            gx *= 2;
            gy *= 2;
        }
    }
    *nx = gx;
    *ny = gy;
    return ok;
}

}  // namespace

namespace {

// Buffers of the corner detector, kept between frames: allocating and first touching nine image-sized arrays per
// frame cost more than the arithmetic.
struct DetectorScratch {
    std::vector<float> xx, xy, yy, sxx, sxy, syy, eig;  // products, their row sums, the score
    std::vector<uint8_t> mask;
    struct C { float e; int x, y; };
    std::vector<std::vector<C>> band;  // candidates per band of rows
    std::vector<float> row_max;
    std::vector<C> cand;
};

std::vector<std::array<float, 2>> detect(const FImg& I, const std::vector<std::array<float, 2>>& existing, int max_new,
                                         int min_dist, double quality, int block, DetectorScratch* sc) {
    std::vector<std::array<float, 2>> out;
    if (max_new <= 0) return out;
    const int w = I.w, h = I.h;
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float>&xx = sc->xx, &xy = sc->xy, &yy = sc->yy, &eig = sc->eig;
    for (std::vector<float>* v : {&sc->xx, &sc->xy, &sc->yy, &sc->sxx, &sc->sxy, &sc->syy, &sc->eig}) v->resize(n);
    // Sobel 3x3 derivatives, then box sums of the structure tensor over block x block (reflect-101).
    // As in the pyramid: interior pixels read their neighbours directly, in the reflecting path's order of
    // operations (each box sum starts at 0 and adds its taps from -r to r), so the scores are the same.
    parallel_for(h, [&](int y) {  // Sobel products
        float* oxx = &xx[static_cast<size_t>(y) * w];
        float* oxy = &xy[static_cast<size_t>(y) * w];
        float* oyy = &yy[static_cast<size_t>(y) * w];
        auto px = [&](int x, float a, float b, float c, float d, float f, float gg, float hh, float ii) {
            const float dx = (c - a) + 2 * (f - d) + (ii - gg), dy = (gg - a) + 2 * (hh - b) + (ii - c);
            oxx[x] = dx * dx;
            oxy[x] = dx * dy;
            oyy[x] = dy * dy;
        };
        auto border = [&](int x) {
            px(x, I.at(x - 1, y - 1), I.at(x, y - 1), I.at(x + 1, y - 1), I.at(x - 1, y), I.at(x + 1, y),
               I.at(x - 1, y + 1), I.at(x, y + 1), I.at(x + 1, y + 1));
        };
        if (y < 1 || y >= h - 1 || w < 3) {
            for (int x = 0; x < w; ++x) border(x);
            return;
        }
        const float* r0 = &I.p[static_cast<size_t>(y - 1) * w];
        const float* r1 = r0 + w;
        const float* r2 = r1 + w;
        border(0);
        for (int x = 1; x < w - 1; ++x)
            px(x, r0[x - 1], r0[x], r0[x + 1], r1[x - 1], r1[x + 1], r2[x - 1], r2[x], r2[x + 1]);
        border(w - 1);
    }, 8);
    // Box sums of the three products over block x block (reflect-101), then the score. One pass sums all three
    // channels along the rows; a second sums them down the columns and turns them into the score at once (the
    // summed channels are never stored). Every sum starts at 0 and adds its taps from -r to r, the order of the
    // reflecting path, so the scores are bit for bit those of filtering each channel on its own.
    const int r = block / 2;
    std::vector<float>&hxx = sc->sxx, &hxy = sc->sxy, &hyy = sc->syy;  // the row sums
    parallel_for(h, [&](int y) {
        const std::vector<float>* src[3] = {&xx, &xy, &yy};
        std::vector<float>* dst[3] = {&hxx, &hxy, &hyy};
        for (int ch = 0; ch < 3; ++ch) {
            const float* row = &(*src[ch])[static_cast<size_t>(y) * w];
            float* po = &(*dst[ch])[static_cast<size_t>(y) * w];
            auto border = [&](int x) {
                float a = 0;
                for (int i = -r; i <= r; ++i) a += row[reflect101(x + i, w)];
                po[x] = a;
            };
            const int xa = std::min(r, w), xb = std::max(xa, w - r);
            for (int x = 0; x < xa; ++x) border(x);
            for (int x = xa; x < xb; ++x) po[x] = 0;
            for (int i = -r; i <= r; ++i)
                for (int x = xa; x < xb; ++x) po[x] += row[x + i];
            for (int x = xb; x < w; ++x) border(x);
        }
    }, 8);
    parallel_for(h, [&](int y) {
        thread_local std::vector<float> col[3];
        const std::vector<float>* src[3] = {&hxx, &hxy, &hyy};
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<float>& po = col[ch];
            po.resize(static_cast<size_t>(w));
            const std::vector<float>& t = *src[ch];
            if (y < r || y >= h - r) {
                for (int x = 0; x < w; ++x) {
                    float a = 0;
                    for (int i = -r; i <= r; ++i) a += t[static_cast<size_t>(reflect101(y + i, h)) * w + x];
                    po[x] = a;
                }
                continue;
            }
            for (int x = 0; x < w; ++x) po[x] = 0;
            for (int i = -r; i <= r; ++i) {
                const float* row = &t[static_cast<size_t>(y + i) * w];
                for (int x = 0; x < w; ++x) po[x] += row[x];
            }
        }
        float* oe = &eig[static_cast<size_t>(y) * w];
        for (int x = 0; x < w; ++x) {
            const float a = col[0][x] * 0.5f, b = col[1][x], c = col[2][x] * 0.5f;
            oe[x] = (a + c) - std::sqrt((a - c) * (a - c) + b * b);
        }
    }, 8);
    // mask: 4 px border and discs of radius min_dist around existing points
    std::vector<uint8_t>& mask = sc->mask;
    mask.assign(n, 1);
    const int bd = 4;
    for (int y = 0; y < h; ++y) {
        uint8_t* m = &mask[static_cast<size_t>(y) * w];
        if (y < bd || y >= h - bd) {
            std::fill(m, m + w, static_cast<uint8_t>(0));
        } else {
            for (int x = 0; x < std::min(bd, w); ++x) m[x] = 0;
            for (int x = std::max(0, w - bd); x < w; ++x) m[x] = 0;
        }
    }
    for (const auto& e : existing) {
        const int cx = static_cast<int>(e[0]), cy = static_cast<int>(e[1]);
        for (int y = std::max(0, cy - min_dist); y <= std::min(h - 1, cy + min_dist); ++y)
            for (int x = std::max(0, cx - min_dist); x <= std::min(w - 1, cx + min_dist); ++x)
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= min_dist * min_dist)
                    mask[static_cast<size_t>(y) * w + x] = 0;
    }
    // cv::goodFeaturesToTrack takes the maximum inside the mask: once the strong corners carry tracks, the
    // threshold drops and weaker corners re-seed (a global maximum starves the re-seeding).
    sc->row_max.assign(h, 0.f);
    parallel_for(h, [&](int y) {
        float m = 0;
        for (size_t k = static_cast<size_t>(y) * w; k < static_cast<size_t>(y + 1) * w; ++k)
            if (mask[k]) m = std::max(m, eig[k]);
        sc->row_max[y] = m;
    }, 8);
    float emax = 0;
    for (int y = 0; y < h; ++y) emax = std::max(emax, sc->row_max[y]);
    const float thr = static_cast<float>(quality) * emax;
    using C = DetectorScratch::C;
    // candidates in row-major order: bands of rows scanned in parallel, concatenated in band order
    const int kBands = 64, rows = std::max(h - 2, 0);
    sc->band.resize(kBands);
    parallel_for(kBands, [&](int bnd) {
        std::vector<C>& cb = sc->band[bnd];
        cb.clear();
        const int y0 = 1 + static_cast<int>(static_cast<long long>(rows) * bnd / kBands);
        const int y1 = 1 + static_cast<int>(static_cast<long long>(rows) * (bnd + 1) / kBands);
        for (int y = y0; y < y1; ++y)
            for (int x = 1; x < w - 1; ++x) {
                const size_t k = static_cast<size_t>(y) * w + x;
                const float e = eig[k];
                if (e <= thr || e <= 0 || !mask[k]) continue;
                bool mx = true;  // 3x3 dilation non-maximum suppression
                for (int j = -1; j <= 1 && mx; ++j)
                    for (int i = -1; i <= 1; ++i)
                        if (eig[k + static_cast<ptrdiff_t>(j) * w + i] > e) { mx = false; break; }
                if (mx) cb.push_back({e, x, y});
            }
    });
    std::vector<C>& cand = sc->cand;
    cand.clear();
    for (const auto& cb : sc->band) cand.insert(cand.end(), cb.begin(), cb.end());
    // Strongest first; equal scores keep row-major order (what a stable sort of the row-major list gives). The
    // greedy pass below reads only a prefix (it stops after max_new corners), so the list is sorted in blocks as
    // far as it is read: the same order as sorting all of it, without sorting the tens of thousands of weak ones.
    auto stronger = [](const C& a, const C& b) {
        return a.e > b.e || (a.e == b.e && (a.y < b.y || (a.y == b.y && a.x < b.x)));
    };
    size_t sorted = 0;
    auto sort_upto = [&](size_t n_want) {
        const size_t e = std::min(n_want, cand.size());
        if (e <= sorted) return;
        std::partial_sort(cand.begin() + static_cast<std::ptrdiff_t>(sorted), cand.begin() + static_cast<std::ptrdiff_t>(e),
                          cand.end(), stronger);
        sorted = e;
    };
    sort_upto(static_cast<size_t>(max_new) * 8 + 64);
    const int cell = std::max(min_dist, 1);
    const int gw = (w + cell - 1) / cell, gh = (h + cell - 1) / cell;
    std::vector<std::vector<std::array<float, 2>>> grid(static_cast<size_t>(gw) * gh);
    const float md2 = static_cast<float>(min_dist) * min_dist;
    for (size_t ci = 0; ci < cand.size(); ++ci) {
        if (ci == sorted) sort_upto(2 * sorted);
        const C& c = cand[ci];
        const int gx = c.x / cell, gy = c.y / cell;
        bool good = true;
        for (int yy2 = std::max(0, gy - 1); yy2 <= std::min(gh - 1, gy + 1) && good; ++yy2)
            for (int xx2 = std::max(0, gx - 1); xx2 <= std::min(gw - 1, gx + 1) && good; ++xx2)
                for (const auto& q : grid[static_cast<size_t>(yy2) * gw + xx2]) {
                    const float ddx = q[0] - c.x, ddy = q[1] - c.y;
                    if (ddx * ddx + ddy * ddy < md2) { good = false; break; }
                }
        if (!good) continue;
        const std::array<float, 2> pt{{static_cast<float>(c.x), static_cast<float>(c.y)}};
        grid[static_cast<size_t>(gy) * gw + gx].push_back(pt);
        out.push_back(pt);
        if (static_cast<int>(out.size()) >= max_new) break;
    }
    return out;
}

}  // namespace

std::vector<std::array<float, 2>> good_features(const GrayImage& g, const std::vector<std::array<float, 2>>& existing,
                                                int max_new, int min_dist, double quality, int block) {
    if (max_new <= 0) return {};
    DetectorScratch sc;
    return detect(from_gray(g), existing, max_new, min_dist, quality, block, &sc);
}
std::vector<int> Tracks::lengths() const {
    std::vector<int> n(n_tracks, 0);
    for (int t : track) ++n[t];
    return n;
}

Tracks Tracks::keep(const std::vector<char>& m) const {
    std::vector<int> ids(n_tracks, -1);
    int k = 0;
    for (int t = 0; t < n_tracks; ++t)
        if (m[t]) ids[t] = k++;
    Tracks o;
    o.n_tracks = k;
    for (size_t i = 0; i < size(); ++i)
        if (m[track[i]]) {
            o.frame.push_back(frame[i]);
            o.track.push_back(ids[track[i]]);
            o.u.push_back(u[i]);
            o.v.push_back(v[i]);
            if (!depth.empty()) o.depth.push_back(depth[i]);
        }
    return o;
}

Tracks Tracks::select_obs(const std::vector<char>& m) const {
    Tracks o;
    o.n_tracks = n_tracks;
    for (size_t i = 0; i < size(); ++i)
        if (m[i]) {
            o.frame.push_back(frame[i]);
            o.track.push_back(track[i]);
            o.u.push_back(u[i]);
            o.v.push_back(v[i]);
            if (!depth.empty()) o.depth.push_back(depth[i]);
        }
    return o;
}

Tracks track_frames(const std::vector<GrayImage>& images, const Intrinsics& K, const std::vector<M3>& R_rel,
                    const TrackerParams& p, const std::function<bool(int, int)>& progress) {
    Tracks t;
    if (images.empty()) return t;
    DetectorScratch scratch;
    Pyramid pa, pb;
    build_pyramid(images[0], p.levels, p.win, &pa);
    std::vector<std::array<float, 2>> cur = detect(pa.img[0], {}, p.max_features, p.min_dist, p.quality, p.block, &scratch);
    std::vector<int> ids(cur.size());
    for (size_t i = 0; i < cur.size(); ++i) ids[i] = static_cast<int>(i);
    int next_id = static_cast<int>(cur.size());
    auto emit = [&](int f) {
        for (size_t i = 0; i < cur.size(); ++i) {
            t.frame.push_back(f);
            t.track.push_back(ids[i]);
            t.u.push_back(cur[i][0]);
            t.v.push_back(cur[i][1]);
        }
    };
    emit(0);
    const M3 Km{{K.fx, 0, K.cx, 0, K.fy, K.cy, 0, 0, 1}};
    const M3 Kinv{{1 / K.fx, 0, -K.cx / K.fx, 0, 1 / K.fy, -K.cy / K.fy, 0, 0, 1}};
    double t_pyr = 0, t_lk = 0, t_det = 0;  // seconds, reported with HOLOSCAN_CORE_PROFILE
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (size_t i = 0; i + 1 < images.size(); ++i) {
        const double t0 = now();
        build_pyramid(images[i + 1], p.levels, p.win, &pb);
        const double t1 = now();
        const int w = images[i + 1].width, h = images[i + 1].height;
        if (!cur.empty()) {
            const M3 H = Km * transpose(R_rel[i]) * Kinv;  // pixel in i -> pixel in i+1 for a pure rotation
            std::vector<std::array<float, 2>> res(cur.size());
            std::vector<char> okv(cur.size(), 0);
            parallel_for(static_cast<int>(cur.size()), [&](int k) {
                const V3 ph = H * v3(cur[k][0], cur[k][1], 1.0);
                float nx = static_cast<float>(ph[0] / ph[2]), ny = static_cast<float>(ph[1] / ph[2]);
                if (!lk_point(pa, pb, cur[k][0], cur[k][1], &nx, &ny, p)) return;

                float bx = cur[k][0], by = cur[k][1];
                if (!lk_point(pb, pa, nx, ny, &bx, &by, p)) return;
                const float ex = bx - cur[k][0], ey = by - cur[k][1];
                if (std::sqrt(ex * ex + ey * ey) >= p.fb_tol_px) return;
                if (!(nx >= 2 && nx < w - 3 && ny >= 2 && ny < h - 3)) return;
                res[k] = {{nx, ny}};
                okv[k] = 1;
            }, 16);
            std::vector<std::array<float, 2>> nxt;
            std::vector<int> nids;
            for (size_t k = 0; k < cur.size(); ++k)
                if (okv[k]) {
                    nxt.push_back(res[k]);
                    nids.push_back(ids[k]);
                }
            cur.swap(nxt);
            ids.swap(nids);
        }
        const int want = p.max_features - static_cast<int>(cur.size());
        const double t2 = now();
        auto fresh = detect(pb.img[0], cur, want, p.min_dist, p.quality, p.block, &scratch);
        t_pyr += t1 - t0;
        t_lk += t2 - t1;
        t_det += now() - t2;
        for (const auto& q : fresh) {
            cur.push_back(q);
            ids.push_back(next_id++);
        }
        emit(static_cast<int>(i + 1));
        std::swap(pa, pb);
        if (progress && !progress(static_cast<int>(i + 1), static_cast<int>(images.size()))) return Tracks();
    }
    if (std::getenv("HOLOSCAN_CORE_PROFILE"))
        std::fprintf(stderr, "tracker: %zu frames %dx%d, pyramid %.1f s, KLT %.1f s, detector %.1f s\n", images.size(),
                     images[0].width, images[0].height, t_pyr, t_lk, t_det);
    t.n_tracks = next_id;
    const auto len = t.lengths();
    std::vector<char> keep(next_id);
    for (int k = 0; k < next_id; ++k) keep[k] = len[k] >= 3;
    return t.keep(keep);
}

}  // namespace holoscan_core
