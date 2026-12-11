// SPDX-License-Identifier: Apache-2.0
// Rolling-shutter-aware plane sweep (fronto-parallel z-depth labels, uniform in inverse depth) with a
// Census 5x5 matching cost, 8-path semi-global aggregation, winner-take-all with a uniqueness test and
// parabolic sub-label refinement.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "holoscan_core/dense.hpp"
#include "parallel.hpp"

namespace holoscan_core {
namespace {

constexpr uint16_t kInvalidCost = 24 * 8;  // mean Hamming distance x 8, worst case

inline double label_inv_depth(const SweepParams& p, double label) {
    const double a = 1.0 / p.depth_max, b = 1.0 / p.depth_min;
    return a + (b - a) * label / std::max(p.num_depths - 1, 1);
}

// cost[(y*w + x)*D + d], valid[(y*w+x)*D + d] = number of sources that saw the hypothesis
void build_cost(const RowPoseView& ref, const RowPoseView* src, int ns, const SweepParams& p,
                std::vector<uint16_t>& cost, std::vector<uint8_t>& valid) {
    const int w = ref.width, h = ref.height, D = p.num_depths;
    // census codes: the views' own (RowPoseView::census) where given, else computed here
    std::vector<std::vector<uint32_t>> own(ns + 1);
    auto codes = [&](const RowPoseView& v, std::vector<uint32_t>& buf) -> const uint32_t* {
        if (v.census) return v.census;
        buf.resize(static_cast<size_t>(v.width) * v.height);
        census5x5(v.image, v.width, v.height, v.stride, buf.data());
        return buf.data();
    };
    const uint32_t* cref = codes(ref, own[0]);
    std::vector<const uint32_t*> cs(ns);
    for (int s = 0; s < ns; ++s) cs[s] = codes(src[s], own[s + 1]);
    cost.assign(static_cast<size_t>(w) * h * D, kInvalidCost);
    valid.assign(static_cast<size_t>(w) * h * D, 0);
    // rows are independent (each restarts its projection guesses), so they run in parallel
    parallel_for(std::max(h - 4, 0), [&](int yi) {
        const int y = yi + 2;
        std::vector<double> guess(ns, y);
        for (int x = 2; x < w - 2; ++x) {
            const uint32_t c0 = cref[y * w + x];
            const size_t base = (static_cast<size_t>(y) * w + x) * D;
            for (int d = 0; d < D; ++d) {
                double X[3];
                backproject_rs(ref, x, y, 1.0 / label_inv_depth(p, d), X);
                int sum = 0, n = 0;
                for (int s = 0; s < ns; ++s) {
                    double u, v;
                    if (!project_rs(src[s], X, guess[s], &u, &v)) continue;
                    guess[s] = v;
                    const int ui = static_cast<int>(std::lround(u)), vi = static_cast<int>(std::lround(v));
                    if (ui < 2 || vi < 2 || ui >= src[s].width - 2 || vi >= src[s].height - 2) continue;
                    sum += popcount32(c0 ^ cs[s][static_cast<size_t>(vi) * src[s].width + ui]);
                    ++n;
                }
                if (n > 0) {
                    cost[base + d] = static_cast<uint16_t>((sum * 8 + n / 2) / n);
                    valid[base + d] = static_cast<uint8_t>(std::min(n, 255));
                }
            }
        }
    });
}

// One SGM path direction; adds its path costs into S.
void aggregate_path(const std::vector<uint16_t>& C, int w, int h, int D, int dx, int dy, int p1, int p2,
                    std::vector<uint16_t>& L, std::vector<uint16_t>& S) {
    // Every scanline of this direction is independent: walk each one from its first pixel (the one whose
    // predecessor is outside the image) in parallel. Each pixel lies on exactly one scanline.
    std::vector<int> starts;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int px = x - dx, py = y - dy;
            if (px < 0 || py < 0 || px >= w || py >= h) starts.push_back(y * w + x);
        }
    std::vector<uint16_t> minL(static_cast<size_t>(w) * h, 0);
    parallel_for(static_cast<int>(starts.size()), [&](int si) {
        for (int x = starts[si] % w, y = starts[si] / w; x >= 0 && y >= 0 && x < w && y < h; x += dx, y += dy) {
            const size_t p = static_cast<size_t>(y) * w + x;
            const uint16_t* c = &C[p * D];
            uint16_t* l = &L[p * D];
            const int px = x - dx, py = y - dy;
            uint16_t best = std::numeric_limits<uint16_t>::max();
            if (px < 0 || py < 0 || px >= w || py >= h) {
                for (int d = 0; d < D; ++d) {
                    l[d] = c[d];
                    best = std::min(best, l[d]);
                }
            } else {
                const size_t q = static_cast<size_t>(py) * w + px;
                const uint16_t* lp = &L[q * D];
                const int mprev = minL[q];
                for (int d = 0; d < D; ++d) {
                    int v = lp[d];
                    if (d > 0) v = std::min(v, lp[d - 1] + p1);
                    if (d + 1 < D) v = std::min(v, lp[d + 1] + p1);
                    v = std::min(v, mprev + p2);
                    l[d] = static_cast<uint16_t>(c[d] + v - mprev);
                    best = std::min(best, l[d]);
                }
            }
            minL[p] = best;
            uint16_t* s = &S[p * D];
            for (int d = 0; d < D; ++d) s[d] = static_cast<uint16_t>(std::min<int>(s[d] + l[d], 65535));
        }
    }, 8);
}

float select_depth(const uint16_t* s, const uint8_t* valid, int D, const SweepParams& p) {
    int best = 0;
    for (int d = 1; d < D; ++d)
        if (s[d] < s[best]) best = d;
    int second = std::numeric_limits<int>::max();
    for (int d = 0; d < D; ++d)
        if (std::abs(d - best) > 1) second = std::min<int>(second, s[d]);
    if (valid[best] < p.min_valid_sources) return 0.f;
    if (second != std::numeric_limits<int>::max() && s[best] >= p.uniqueness * second) return 0.f;
    if (best == 0 || best == D - 1) return 0.f;  // at the sweep limits: likely outside the range
    const double c0 = s[best - 1], c1 = s[best], c2 = s[best + 1];
    const double den = c0 - 2 * c1 + c2;
    const double off = den > 0 ? 0.5 * (c0 - c2) / den : 0.0;
    return static_cast<float>(1.0 / label_inv_depth(p, best + std::max(-0.5, std::min(0.5, off))));
}

}  // namespace

int plane_sweep_sgm(const RowPoseView& ref, const RowPoseView* sources, int num_sources, const SweepParams& p,
                    float* depth_out) {
    const int w = ref.width, h = ref.height, D = p.num_depths;
    // CO-6/CO-21: validate first, touch memory second. The Vulkan backend caps D
    // at 256; the CPU path now does too, and rejects non-finite or unordered depth
    // ranges, negative SGM penalties (CO-L1) and null views (CO-4/CO-21 class).
    if (!depth_out || w <= 0 || h <= 0 || static_cast<int64_t>(w) * h > 268435456LL) return 0;
    if (!sources || num_sources <= 0 || num_sources > 8 || D < 3 || D > 256 || w < 5 || h < 5 ||
        !std::isfinite(p.depth_min) || !std::isfinite(p.depth_max) || !(0 < p.depth_min && p.depth_min < p.depth_max) ||
        p.p1 < 0 || p.p2 < 0 || !ref.image || !ref.R || !ref.C || ref.stride < w) {
        std::memset(depth_out, 0, sizeof(float) * static_cast<size_t>(w) * h);
        return 0;
    }
    for (int s = 0; s < num_sources; ++s)
        if (!sources[s].image || !sources[s].R || !sources[s].C || sources[s].stride < sources[s].width ||
            sources[s].width <= 0 || sources[s].height <= 0) {
            std::memset(depth_out, 0, sizeof(float) * static_cast<size_t>(w) * h);
            return 0;
        }
    std::memset(depth_out, 0, sizeof(float) * static_cast<size_t>(w) * h);
    std::vector<uint16_t> C;
    std::vector<uint8_t> valid;
    build_cost(ref, sources, num_sources, p, C, valid);
    std::vector<uint16_t> L(C.size()), S(C.size(), 0);
    const int dirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
    for (const auto& dxy : dirs) aggregate_path(C, w, h, D, dxy[0], dxy[1], p.p1, p.p2, L, S);
    int count = 0;
    for (int y = 2; y < h - 2; ++y) {
        for (int x = 2; x < w - 2; ++x) {
            const size_t q = static_cast<size_t>(y) * w + x;
            const float z = select_depth(&S[q * D], &valid[q * D], D, p);
            depth_out[q] = z;
            if (z > 0) ++count;
        }
    }
    return count;
}

int filter_depth_consistency(const RowPoseView& ref, float* ref_depth, const RowPoseView* others,
                             const float* const* other_depths, int num_others, float rel_tol, int min_agree) {
    const int w = ref.width, h = ref.height;
    if (!ref_depth || w <= 0 || h <= 0 || num_others < 0 || (num_others > 0 && (!others || !other_depths))) return 0;
    for (int k = 0; k < num_others; ++k)
        if (!other_depths[k] || !others[k].R || !others[k].C) return 0;
    // Rows are independent (a pixel reads only its own ref depth and the others' depths); counts are summed per row.
    std::vector<int> kept_row(static_cast<size_t>(std::max(h, 0)), 0);
    parallel_for(h, [&](int y) {
        int& kept = kept_row[y];
        for (int x = 0; x < w; ++x) {
            float& z = ref_depth[static_cast<size_t>(y) * w + x];
            if (z <= 0) continue;
            double X[3];
            backproject_rs(ref, x, y, z, X);
            int agree = 0;
            for (int k = 0; k < num_others; ++k) {
                double u, v;
                if (!project_rs(others[k], X, y, &u, &v)) continue;
                const int ui = static_cast<int>(std::lround(u)), vi = static_cast<int>(std::lround(v));
                const float zo = other_depths[k][static_cast<size_t>(vi) * others[k].width + ui];
                if (zo <= 0) continue;
                // depth of X in the other view at row vi
                const double* R = others[k].R + 9 * vi;
                const double* C = others[k].C + 3 * vi;
                const double zc = R[2] * (X[0] - C[0]) + R[5] * (X[1] - C[1]) + R[8] * (X[2] - C[2]);
                if (std::fabs(zc - zo) <= rel_tol * zo) ++agree;
            }
            if (agree >= min_agree) ++kept;
            else z = 0.f;
        }
    }, 4);
    int kept = 0;
    for (int k : kept_row) kept += k;
    return kept;
}

}  // namespace holoscan_core
