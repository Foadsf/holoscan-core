// holoscan-core: coarse-to-fine depth and multi-view visibility filtering (dense.hpp).
//
// Why coarse-to-fine: a 5x5 Census window only sees texture at the pixel scale. Plain surfaces (a stone table top,
// matt paint) carry their texture at lower spatial frequencies, so at full resolution they fail the texture test
// and the depth there was discarded. The same sweep at 1/2 and 1/4 resolution sees that texture (its window covers
// 10x10 and 20x20 full-resolution pixels, and averaging lowers the noise), and each level's depth is texture-gated
// with that level's own noise. A coarse depth only fills full-resolution pixels without a finer depth, and only
// where it agrees with the finer depths around it (no blending across depth edges).
//
// Why visibility: a depth can agree with its neighbours by chance (repeated texture, a shared SGM fill) and float in
// front of the true surface. Another view that sees past it (its own depth there is clearly farther) is evidence
// that the space is empty; a depth is kept only while that evidence does not outweigh the agreeing views.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "holoscan_core/dense.hpp"
#include "holoscan_core/recon.hpp"  // texture_mask
#include "parallel.hpp"

namespace holoscan_core {
namespace {

struct ScaledView {
    std::vector<uint8_t> img;
    std::vector<double> R, C;
    std::vector<uint32_t> census;  // census5x5 of img: handed to the sweep (RowPoseView::census)
    RowPoseView v;
};

// 2x2 box average; intrinsics follow the pixel-centre convention (x' = (x + 0.5) / 2 - 0.5); row y' is exposed
// between full rows 2y' and 2y'+1: centre averaged, rotation of row 2y' (the two rows are ~40 us apart).
void half_view(const RowPoseView& s, ScaledView* o) {
    const int w = s.width / 2, h = s.height / 2;
    o->img.assign(static_cast<size_t>(w) * h, 0);
    o->R.assign(static_cast<size_t>(h) * 9, 0.0);
    o->C.assign(static_cast<size_t>(h) * 3, 0.0);
    for (int y = 0; y < h; ++y) {
        const uint8_t* a = s.image + static_cast<size_t>(2 * y) * s.stride;
        const uint8_t* b = a + s.stride;
        for (int x = 0; x < w; ++x)
            o->img[static_cast<size_t>(y) * w + x] =
                static_cast<uint8_t>((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) / 4);
        for (int k = 0; k < 9; ++k) o->R[9 * y + k] = s.R[9 * (2 * y) + k];
        for (int k = 0; k < 3; ++k) o->C[3 * y + k] = 0.5 * (s.C[3 * (2 * y) + k] + s.C[3 * (2 * y + 1) + k]);
    }
    RowPoseView& v = o->v;
    v.width = w;
    v.height = h;
    v.fx = s.fx / 2;
    v.fy = s.fy / 2;
    v.cx = (s.cx + 0.5) / 2 - 0.5;
    v.cy = (s.cy + 0.5) / 2 - 0.5;
    v.image = o->img.data();
    v.stride = w;
    v.R = o->R.data();
    v.C = o->C.data();
    o->census.resize(static_cast<size_t>(w) * h);
    census5x5(v.image, w, h, v.stride, o->census.data());
    v.census = o->census.data();
}

int run_sweep(const SweepFn& sweep, const RowPoseView& ref, const RowPoseView* src, int ns, const SweepParams& p,
              float* d, bool* accel) {
    int got = -1;
    if (sweep) got = sweep(ref, src, ns, p, d);
    if (got >= 0) {
        if (accel) *accel = true;
        return got;
    }
    if (accel) *accel = false;
    return plane_sweep_sgm(ref, src, ns, p, d);
}

}  // namespace

int depth_coarse_to_fine(const RowPoseView& ref, const RowPoseView* sources, int num_sources, const SweepParams& p,
                         const CoarseToFineParams& cp, const SweepFn& sweep, float* depth_out, uint8_t* level_out,
                         CoarseToFineStats* stats) {
    const int W = ref.width, H = ref.height;
    // CO-6: a negative num_sources made pyr[l].resize(num_sources + 1) a huge resize.
    if (!depth_out || W <= 0 || H <= 0 || !ref.image || !ref.R || !ref.C || ref.stride < W || num_sources < 0 ||
        (num_sources > 0 && !sources))
        return 0;
    for (int k = 0; k < num_sources; ++k)
        if (!sources[k].image || !sources[k].R || !sources[k].C || sources[k].width <= 0 || sources[k].height <= 0 ||
            sources[k].stride < sources[k].width)
            return 0;
    const size_t N = static_cast<size_t>(W) * H;
    const int levels = std::max(1, std::min(cp.levels, 4));
    CoarseToFineStats st;
    // level pyramids of the reference and the sources
    std::vector<std::vector<ScaledView>> pyr(static_cast<size_t>(levels));  // [level][0 = ref, 1.. = sources]
    for (int l = 1; l < levels; ++l) {
        pyr[l].resize(static_cast<size_t>(num_sources) + 1);
        for (int k = 0; k <= num_sources; ++k) {
            const RowPoseView& s = l == 1 ? (k == 0 ? ref : sources[k - 1]) : pyr[l - 1][k].v;
            half_view(s, &pyr[l][k]);
        }
    }
    // level 0: the sweep at full resolution, texture-gated as before
    std::vector<float> fine(N, 0.f);
    bool accel = false;
    run_sweep(sweep, ref, sources, num_sources, p, fine.data(), &accel);
    st.maps_accel += accel;
    st.maps_cpu += !accel;
    {
        const std::vector<uint8_t> tex = texture_mask(ref.image, W, H, ref.stride);
        for (size_t i = 0; i < N; ++i)
            if (!tex[i]) fine[i] = 0.f;
    }
    std::vector<uint8_t> level(N, 255);
    for (size_t i = 0; i < N; ++i)
        if (fine[i] > 0) level[i] = 0;
    st.px_level[0] = static_cast<long long>(std::count(level.begin(), level.end(), uint8_t{0}));
    // coarser levels fill what the finer ones left, finest first
    for (int l = 1; l < levels; ++l) {
        const RowPoseView& cr = pyr[l][0].v;
        std::vector<RowPoseView> cs;
        for (int k = 1; k <= num_sources; ++k) cs.push_back(pyr[l][k].v);
        const int w = cr.width, h = cr.height, s = 1 << l;
        if (w < 16 || h < 16) break;
        std::vector<float> dc(static_cast<size_t>(w) * h, 0.f);
        run_sweep(sweep, cr, cs.data(), num_sources, p, dc.data(), &accel);
        st.maps_accel += accel;
        st.maps_cpu += !accel;
        const std::vector<uint8_t> tex = texture_mask(cr.image, w, h, cr.stride);
        // a coarse depth is usable where it is textured at its own scale and agrees with the finer depths in its
        // 3x3 neighbourhood (in full-resolution pixels), if there are any: at a depth edge the coarse depth blends
        // both sides and the finer ones disagree with it
        std::vector<uint8_t> ok(static_cast<size_t>(w) * h, 0);
        parallel_for(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                const size_t q = static_cast<size_t>(y) * w + x;
                const float z = dc[q];
                if (!(z > 0) || !tex[q]) continue;
                int n = 0, agree = 0;
                const int x0 = std::max(0, (x - 1) * s), x1 = std::min(W, (x + 2) * s);
                const int y0 = std::max(0, (y - 1) * s), y1 = std::min(H, (y + 2) * s);
                for (int yy = y0; yy < y1; ++yy)
                    for (int xx = x0; xx < x1; ++xx) {
                        const float f = fine[static_cast<size_t>(yy) * W + xx];
                        if (!(f > 0)) continue;
                        ++n;
                        agree += std::fabs(f - z) <= cp.level_tol * f;
                    }
                ok[q] = (n == 0 || 2 * agree >= n) ? 1 : 0;
            }
        });
        // fill: bilinear in inverse depth from the 4 nearest coarse pixels when all are usable and agree, else the
        // nearest usable coarse pixel
        const float tol = cp.level_tol;
        parallel_for(H, [&](int Y) {
            const double yc = (Y + 0.5) / s - 0.5;
            const int yi = std::min(std::max(static_cast<int>(std::floor(yc)), 0), h - 1);
            const int yj = std::min(yi + 1, h - 1);
            const double fy = std::min(std::max(yc - yi, 0.0), 1.0);
            const int yn = std::min(std::max(static_cast<int>(std::lround(yc)), 0), h - 1);
            for (int X = 0; X < W; ++X) {
                const size_t P = static_cast<size_t>(Y) * W + X;
                if (fine[P] > 0) continue;
                const double xc = (X + 0.5) / s - 0.5;
                const int xi = std::min(std::max(static_cast<int>(std::floor(xc)), 0), w - 1);
                const int xj = std::min(xi + 1, w - 1);
                const double fx = std::min(std::max(xc - xi, 0.0), 1.0);
                const size_t q00 = static_cast<size_t>(yi) * w + xi, q01 = static_cast<size_t>(yi) * w + xj,
                             q10 = static_cast<size_t>(yj) * w + xi, q11 = static_cast<size_t>(yj) * w + xj;
                float z = 0.f;
                if (ok[q00] && ok[q01] && ok[q10] && ok[q11]) {
                    const float a = dc[q00], b = dc[q01], c = dc[q10], d = dc[q11];
                    const float lo = std::min(std::min(a, b), std::min(c, d)), hi = std::max(std::max(a, b), std::max(c, d));
                    if (hi <= lo * (1 + tol)) {
                        const double inv = (1 - fy) * ((1 - fx) / a + fx / b) + fy * ((1 - fx) / c + fx / d);
                        z = static_cast<float>(1.0 / inv);
                    }
                }
                if (!(z > 0)) {
                    const int xn = std::min(std::max(static_cast<int>(std::lround(xc)), 0), w - 1);
                    const size_t qn = static_cast<size_t>(yn) * w + xn;
                    if (ok[qn]) z = dc[qn];
                }
                if (z > 0) {
                    depth_out[P] = z;  // staged: written into `fine` after the loop (rows read only `fine`)
                    level[P] = static_cast<uint8_t>(l);
                } else {
                    depth_out[P] = 0.f;
                }
            }
        });
        long long added = 0;
        for (size_t i = 0; i < N; ++i)
            if (level[i] == l) {
                fine[i] = depth_out[i];
                ++added;
            }
        st.px_level[l] = added;
    }
    std::memcpy(depth_out, fine.data(), N * sizeof(float));
    if (level_out) std::memcpy(level_out, level.data(), N);
    int count = 0;
    for (size_t i = 0; i < N; ++i) count += depth_out[i] > 0;
    if (stats) {
        for (int l = 0; l < 4; ++l) stats->px_level[l] += st.px_level[l];
        stats->maps_accel += st.maps_accel;
        stats->maps_cpu += st.maps_cpu;
    }
    return count;
}

int filter_depth_visibility(const RowPoseView& ref, float* ref_depth, const uint8_t* ref_level,
                            const RowPoseView* others, const float* const* other_depths,
                            const uint8_t* const* other_levels, int num_others, const VisibilityParams& vp,
                            long long* removed_free_space) {
    const int w = ref.width, h = ref.height;
    if (!ref_depth || w <= 0 || h <= 0 || num_others < 0 || (num_others > 0 && (!others || !other_depths))) return 0;
    for (int k = 0; k < num_others; ++k)
        if (!other_depths[k] || !others[k].R || !others[k].C) return 0;
    std::vector<int> kept_row(static_cast<size_t>(h), 0), fs_row(static_cast<size_t>(h), 0);
    std::vector<float> out(ref_depth, ref_depth + static_cast<size_t>(w) * h);
    parallel_for(h, [&](int y) {
        int kept = 0, fs = 0;
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            const float z = ref_depth[i];
            if (!(z > 0)) continue;
            const int lr = ref_level ? std::min<int>(ref_level[i], 3) : 0;
            double X[3];
            backproject_rs(ref, x, y, z, X);
            int support = 0, violate = 0;
            for (int k = 0; k < num_others; ++k) {
                double u, v;
                if (!project_rs(others[k], X, y, &u, &v)) continue;
                const int ui = static_cast<int>(std::lround(u)), vi = static_cast<int>(std::lround(v));
                const size_t j = static_cast<size_t>(vi) * others[k].width + ui;
                const float zo = other_depths[k][j];
                if (!(zo > 0)) continue;
                const double* R = others[k].R + 9 * vi;
                const double* C = others[k].C + 3 * vi;
                const double zc = R[2] * (X[0] - C[0]) + R[5] * (X[1] - C[1]) + R[8] * (X[2] - C[2]);
                const int lo = (other_levels && other_levels[k]) ? std::min<int>(other_levels[k][j], 3) : 0;
                // agreement tolerance grows with the coarser of the two depths' levels (their precision halves per level)
                const double tol = vp.rel_tol * (1 << std::max(lr, lo));
                // |zc - zo| <= tol zo, or within inv_tol in inverse depth (|1/zc - 1/zo| ~ |zc - zo| / zo^2)
                const double abs_tol = std::max(tol * zo, vp.inv_tol * zo * zc);
                if (std::fabs(zc - zo) <= abs_tol) {
                    ++support;
                } else if (zc < zo) {
                    // the other view sees past X (X sits in space it saw empty) only if every depth around the
                    // projection is clearly farther: a 1 px projection error at a thin part's silhouette lands on
                    // the background and must not count as seeing past it
                    const int W = others[k].width, Hh = others[k].height;
                    float zmin = zo;
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int xx = ui + dx, yy = vi + dy;
                            if (xx < 0 || yy < 0 || xx >= W || yy >= Hh) continue;
                            const float zn = other_depths[k][static_cast<size_t>(yy) * W + xx];
                            if (zn > 0) zmin = std::min(zmin, zn);
                        }
                    if (zmin - zc > std::max(std::max<double>(vp.free_space_tol, 2 * tol) * zmin, 2 * abs_tol))
                        ++violate;
                }
            }
            if (support >= vp.min_agree && violate <= support) {
                ++kept;
            } else {
                out[i] = 0.f;
                if (support >= vp.min_agree) ++fs;
            }
        }
        kept_row[y] = kept;
        fs_row[y] = fs;
    });
    std::memcpy(ref_depth, out.data(), out.size() * sizeof(float));
    long long kept = 0, fs = 0;
    for (int y = 0; y < h; ++y) {
        kept += kept_row[y];
        fs += fs_row[y];
    }
    if (removed_free_space) *removed_free_space += fs;
    return static_cast<int>(kept);
}

int filter_depth_speckles(float* depth, int w, int h, float rel_tol, int min_px, double inv_tol) {
    if (!depth || w <= 0 || h <= 0) return 0;
    const size_t N = static_cast<size_t>(w) * h;
    std::vector<int32_t> label(N, -1);
    std::vector<int32_t> stack, region;
    int removed = 0;
    for (size_t s = 0; s < N; ++s) {
        if (!(depth[s] > 0) || label[s] >= 0) continue;
        region.clear();
        stack.assign(1, static_cast<int32_t>(s));
        label[s] = 1;
        while (!stack.empty()) {
            const int32_t p = stack.back();
            stack.pop_back();
            region.push_back(p);
            const int x = p % w, y = p / w;
            const float z = depth[p];
            const int nx[4] = {x - 1, x + 1, x, x}, ny[4] = {y, y, y - 1, y + 1};
            for (int k = 0; k < 4; ++k) {
                if (nx[k] < 0 || ny[k] < 0 || nx[k] >= w || ny[k] >= h) continue;
                const int32_t q = ny[k] * w + nx[k];
                if (label[q] >= 0 || !(depth[q] > 0)) continue;
                if (std::fabs(depth[q] - z) > std::max<double>(rel_tol * z, inv_tol * z * depth[q])) continue;
                label[q] = 1;
                stack.push_back(q);
            }
        }
        if (static_cast<int>(region.size()) < min_px) {
            for (int32_t p : region) depth[p] = 0.f;
            removed += static_cast<int>(region.size());
        }
    }
    return removed;
}

}  // namespace holoscan_core
