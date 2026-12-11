// holoscan-core: small image operations of the dense stage (dense.image_noise / texture_mask, geom.undistort_image),
// with OpenCV-compatible borders so results match the Python reference.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>

#include "holoscan_core/recon.hpp"
#include "parallel.hpp"

namespace holoscan_core {

namespace {

inline int reflect101(int i, int n) {
    if (n <= 1) return 0;  // CO-15: n == 0 looped forever (i = 0 -> -2 -> 2 -> ...); n == 1 was already guarded
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

}  // namespace

void box_blur(const float* in, int w, int h, int k, float* out) {
    if (!in || !out || w <= 0 || h <= 0 || k <= 0) return;  // CO-15: a 0-size image must not reach reflect101's callers
    const int r = k / 2;
    std::vector<double> tmp(static_cast<size_t>(w) * h);
    const double inv = 1.0 / k;
    // rows are independent in both passes: the result does not depend on the thread count
    parallel_for(h, [&](int y) {
        const float* row = in + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            double s = 0;
            for (int d = -r; d <= r; ++d) s += row[reflect101(x + d, w)];
            tmp[static_cast<size_t>(y) * w + x] = s * inv;
        }
    }, 8);
    parallel_for(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            double s = 0;
            for (int d = -r; d <= r; ++d) s += tmp[static_cast<size_t>(reflect101(y + d, h)) * w + x];
            out[static_cast<size_t>(y) * w + x] = static_cast<float>(s * inv);
        }
    }, 8);
}

static std::vector<float> to_float(const uint8_t* img, int w, int h, int stride) {
    std::vector<float> a(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) a[static_cast<size_t>(y) * w + x] = img[static_cast<size_t>(y) * stride + x];
    return a;
}

double image_noise(const uint8_t* img, int w, int h, int stride) {
    const std::vector<float> a = to_float(img, w, h, stride);
    std::vector<float> m(a.size());
    box_blur(a.data(), w, h, 3, m.data());
    std::vector<double> res(a.size());
    for (size_t i = 0; i < a.size(); ++i) res[i] = static_cast<double>(a[i]) - m[i];
    const int b = 16, hb = h / b, wb = w / b;
    if (hb == 0 || wb == 0) {
        double s = 0, s2 = 0;
        for (double v : res) s += v;
        const double mu = s / res.size();
        for (double v : res) s2 += (v - mu) * (v - mu);
        return std::sqrt(s2 / res.size()) / std::sqrt(8.0 / 9.0);
    }
    std::vector<double> stds(static_cast<size_t>(hb) * wb);
    parallel_for(hb, [&](int by) {  // each block's sums in the serial order; blocks land at their own index
        for (int bx = 0; bx < wb; ++bx) {
            double s = 0, s2 = 0;
            for (int y = by * b; y < (by + 1) * b; ++y)
                for (int x = bx * b; x < (bx + 1) * b; ++x) s += res[static_cast<size_t>(y) * w + x];
            const double mu = s / (b * b);
            for (int y = by * b; y < (by + 1) * b; ++y)
                for (int x = bx * b; x < (bx + 1) * b; ++x) {
                    const double d = res[static_cast<size_t>(y) * w + x] - mu;
                    s2 += d * d;
                }
            stds[static_cast<size_t>(by) * wb + bx] = std::sqrt(s2 / (b * b));
        }
    });
    return percentile(stds, 10.0) / std::sqrt(8.0 / 9.0) / (1.0 - 1.2816 / std::sqrt(2.0 * b * b));
}

std::vector<uint8_t> texture_mask(const uint8_t* img, int w, int h, int stride, int k, double n_sigma, int grow) {
    const std::vector<float> a = to_float(img, w, h, stride);
    std::vector<float> a2(a.size()), mu(a.size()), mu2(a.size());
    for (size_t i = 0; i < a.size(); ++i) a2[i] = a[i] * a[i];
    box_blur(a.data(), w, h, k, mu.data());
    box_blur(a2.data(), w, h, k, mu2.data());
    const double thr = n_sigma * std::max(image_noise(img, w, h, stride), 0.5);
    std::vector<uint8_t> ok(a.size());
    parallel_for(h, [&](int y) {
        for (size_t i = static_cast<size_t>(y) * w; i < static_cast<size_t>(y + 1) * w; ++i) {
            const double var = std::max(static_cast<double>(mu2[i]) - static_cast<double>(mu[i]) * mu[i], 0.0);
            ok[i] = std::sqrt(var) >= thr ? 1 : 0;
        }
    }, 8);
    if (!grow) return ok;
    std::vector<uint8_t> t(ok.size()), out(ok.size());
    parallel_for(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            uint8_t v = 0;
            for (int d = std::max(0, x - grow); d <= std::min(w - 1, x + grow) && !v; ++d) v = ok[static_cast<size_t>(y) * w + d];
            t[static_cast<size_t>(y) * w + x] = v;
        }
    }, 8);
    parallel_for(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            uint8_t v = 0;
            for (int d = std::max(0, y - grow); d <= std::min(h - 1, y + grow) && !v; ++d) v = t[static_cast<size_t>(d) * w + x];
            out[static_cast<size_t>(y) * w + x] = v;
        }
    }, 8);
    return out;
}

namespace {

// Where each output pixel of undistort_image samples the input: the top-left tap and the bilinear weights in
// 1/32 px (OpenCV remap quantises the sub-pixel position to 1/32 px, so mx - x0 is exactly k / 32). It depends only
// on the intrinsics and the image size, so the dense stage computes it once instead of once per view.
struct UndistortMap {
    double fx, fy, cx, cy, dist[5];
    int w, h;
    std::vector<int32_t> x0, y0;
    std::vector<uint8_t> ax32, ay32;
    bool same(const Intrinsics& K, int w2, int h2) const {
        return fx == K.fx && fy == K.fy && cx == K.cx && cy == K.cy && w == w2 && h == h2 &&
               std::memcmp(dist, K.dist, sizeof dist) == 0;
    }
};

std::shared_ptr<const UndistortMap> undistort_map(const Intrinsics& K, int w, int h) {
    static std::mutex mu;
    static std::shared_ptr<const UndistortMap> last;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (last && last->same(K, w, h)) return last;
    }
    // CO-12: a zero/non-finite fx (or non-finite distortion) makes mx/my inf/NaN
    // and the floor() cast below UB. Fall back to the identity map (callers treat
    // a zero fx as "no calibration" elsewhere); undistort_image still bounds-checks.
    bool dist_ok = true;
    for (int i = 0; i < 5; ++i)
        if (!std::isfinite(K.dist[i])) dist_ok = false;
    if (!(K.fx > 0) || !(K.fy > 0) || !std::isfinite(K.fx) || !std::isfinite(K.fy) || !std::isfinite(K.cx) ||
        !std::isfinite(K.cy) || !dist_ok) {
        auto m = std::make_shared<UndistortMap>();
        m->fx = K.fx; m->fy = K.fy; m->cx = K.cx; m->cy = K.cy;
        std::memcpy(m->dist, K.dist, sizeof m->dist);
        m->w = w; m->h = h;
        const size_t n0 = static_cast<size_t>(std::max(w, 0)) * std::max(h, 0);
        m->x0.assign(n0, 0); m->y0.assign(n0, 0); m->ax32.assign(n0, 0); m->ay32.assign(n0, 0);
        for (int v = 0; v < h; ++v)
            for (int u = 0; u < w; ++u) { m->x0[static_cast<size_t>(v) * w + u] = u; m->y0[static_cast<size_t>(v) * w + u] = v; }
        std::lock_guard<std::mutex> lk(mu);
        last = m;
        return last;
    }
    auto m = std::make_shared<UndistortMap>();
    m->fx = K.fx;
    m->fy = K.fy;
    m->cx = K.cx;
    m->cy = K.cy;
    std::memcpy(m->dist, K.dist, sizeof m->dist);
    m->w = w;
    m->h = h;
    const size_t n = static_cast<size_t>(w) * h;
    m->x0.resize(n);
    m->y0.resize(n);
    m->ax32.resize(n);
    m->ay32.resize(n);
    parallel_for(h, [&](int v) {
        for (int u = 0; u < w; ++u) {
            double xd, yd;
            K.distort_normalized((u - K.cx) / K.fx, (v - K.cy) / K.fy, &xd, &yd);
            const double mx = std::round((xd * K.fx + K.cx) * 32.0) / 32.0;
            const double my = std::round((yd * K.fy + K.cy) * 32.0) / 32.0;
            const size_t k = static_cast<size_t>(v) * w + u;
            // CO-12: out-of-range or non-finite distorted coordinates map outside the image (x0=-2 -> px() returns 0),
            // avoiding both int-cast and uint8_t fractional-cast UB.
            if (!std::isfinite(mx) || !std::isfinite(my) || std::fabs(mx) > 1e6 || std::fabs(my) > 1e6) {
                m->x0[k] = -2;
                m->y0[k] = -2;
                m->ax32[k] = 0;
                m->ay32[k] = 0;
                continue;
            }
            const int x0 = static_cast<int>(std::floor(mx)), y0 = static_cast<int>(std::floor(my));
            m->x0[k] = x0;
            m->y0[k] = y0;
            m->ax32[k] = static_cast<uint8_t>(std::min(std::max(static_cast<int>(std::lround((mx - x0) * 32.0)), 0), 32));
            m->ay32[k] = static_cast<uint8_t>(std::min(std::max(static_cast<int>(std::lround((my - y0) * 32.0)), 0), 32));
        }
    }, 8);
    std::lock_guard<std::mutex> lk(mu);
    last = m;
    return last;
}

}  // namespace

std::vector<uint8_t> undistort_image(const Intrinsics& K, const uint8_t* img, int w, int h, int stride) {
    if (!img || w <= 0 || h <= 0 || stride < w) return {};
    std::vector<uint8_t> out(static_cast<size_t>(w) * h, 0);
    if (!K.has_distortion()) {
        for (int y = 0; y < h; ++y) std::memcpy(&out[static_cast<size_t>(y) * w], img + static_cast<size_t>(y) * stride, w);
        return out;
    }
    auto px = [&](int x, int y) -> double {
        return (x < 0 || y < 0 || x >= w || y >= h) ? 0.0 : img[static_cast<size_t>(y) * stride + x];
    };
    const std::shared_ptr<const UndistortMap> map = undistort_map(K, w, h);
    const UndistortMap& m = *map;
    parallel_for(h, [&](int v) {
        for (int u = 0; u < w; ++u) {
            const size_t k = static_cast<size_t>(v) * w + u;
            const int x0 = m.x0[k], y0 = m.y0[k];
            const double ax = m.ax32[k] / 32.0, ay = m.ay32[k] / 32.0;
            const double val = (1 - ay) * ((1 - ax) * px(x0, y0) + ax * px(x0 + 1, y0)) +
                               ay * ((1 - ax) * px(x0, y0 + 1) + ax * px(x0 + 1, y0 + 1));
            out[k] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::round(val))));
        }
    }, 8);
    return out;
}

}  // namespace holoscan_core
