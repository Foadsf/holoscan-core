// SPDX-License-Identifier: Apache-2.0
// Vertex colour from the keyframes: per view, project the mesh (rolling-shutter row poses), rasterise its depth into
// a coarse z-buffer, keep the vertices the z-buffer says are visible, and fold their colour into a weighted linear-
// light mean. Rasterising the final mesh (rather than trusting the depth maps, which have holes) gives exact
// occlusion; colouring after meshing keeps the TSDF at two floats per voxel.
#include "holoscan_core/colour.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include "parallel.hpp"

namespace holoscan_core {

void ycbcr_to_rgb(double y, double cb, double cr, uint8_t encoding, double rgb[3]) {
    double kr = 0.299, kb = 0.114;  // BT.601
    bool limited = false;
    switch (encoding) {
        case kEncBt601Limited: limited = true; break;
        case kEncBt709Limited: limited = true; kr = 0.2126; kb = 0.0722; break;
        case kEncBt709Full: kr = 0.2126; kb = 0.0722; break;
        default: break;  // JFIF, or unknown (Camera2's default for YUV_420_888)
    }
    const double yy = limited ? (y - 16.0) / 219.0 : y / 255.0;
    const double pb = (cb - 128.0) / (limited ? 224.0 : 255.0);
    const double pr = (cr - 128.0) / (limited ? 224.0 : 255.0);
    const double kg = 1.0 - kr - kb;
    rgb[0] = yy + 2.0 * (1.0 - kr) * pr;
    rgb[1] = yy - (2.0 * kb * (1.0 - kb) * pb + 2.0 * kr * (1.0 - kr) * pr) / kg;
    rgb[2] = yy + 2.0 * (1.0 - kb) * pb;
    for (int c = 0; c < 3; ++c) rgb[c] = std::min(1.0, std::max(0.0, rgb[c]));
}

double srgb_to_linear(double c) {
    c = std::min(1.0, std::max(0.0, c));
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

double linear_to_srgb(double c) {
    c = std::min(1.0, std::max(0.0, c));
    return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

const char* colour_encoding_name(uint8_t e) {
    switch (e) {
        case kEncJfif: return "jfif";
        case kEncBt601Limited: return "bt601_limited";
        case kEncBt709Limited: return "bt709_limited";
        case kEncBt709Full: return "bt709_full";
        default: return "unknown_as_jfif";
    }
}

namespace {

// srgb_to_linear by table (4096 intervals, linear interpolation: error < 2e-6), the per-sample hot path
float srgb_to_linear_fast(double c) {
    static const std::vector<float> lut = [] {
        std::vector<float> t(4097);
        for (int i = 0; i <= 4096; ++i) t[i] = static_cast<float>(srgb_to_linear(i / 4096.0));
        return t;
    }();
    const double x = std::min(1.0, std::max(0.0, c)) * 4096.0;
    const int i = std::min(4095, static_cast<int>(x));
    return lut[i] + static_cast<float>(x - i) * (lut[i + 1] - lut[i]);
}

// Bilinear sample of an 8-bit plane whose element (x, y) is at base[y * stride + x * step]; x, y clamped inside.
double bilinear(const uint8_t* base, int w, int h, int stride, int step, double x, double y) {
    x = std::min(std::max(x, 0.0), static_cast<double>(w - 1));
    y = std::min(std::max(y, 0.0), static_cast<double>(h - 1));
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    const double ax = x - x0, ay = y - y0;
    const uint8_t* r0 = base + static_cast<size_t>(y0) * stride;
    const uint8_t* r1 = base + static_cast<size_t>(y1) * stride;
    return (1 - ay) * ((1 - ax) * r0[x0 * step] + ax * r0[x1 * step]) + ay * ((1 - ax) * r1[x0 * step] + ax * r1[x1 * step]);
}

// Rolling-shutter projection (project_rs without the image bounds): pixel, row and z in that row's camera.
bool project(const RowPoseView& v, const float* X, double* u, double* row, double* z) {
    if (v.height <= 0 || v.width <= 0 || !v.R || !v.C || !X) return false;  // CO-19
    double r = 0.5 * (v.height - 1), uu = 0, vv = 0, zc = 0;
    for (int it = 0; it < 3; ++it) {
        const double rc = std::min(std::max(r, 0.0), static_cast<double>(v.height - 1));
        const int ri = std::min(std::max(static_cast<int>(std::lround(rc)), 0), v.height - 1);
        const double* R = v.R + 9 * ri;
        const double* C = v.C + 3 * ri;
        const double d0 = X[0] - C[0], d1 = X[1] - C[1], d2 = X[2] - C[2];
        zc = R[2] * d0 + R[5] * d1 + R[8] * d2;
        if (zc <= 1e-6) return false;
        uu = v.fx * (R[0] * d0 + R[3] * d1 + R[6] * d2) / zc + v.cx;
        vv = v.fy * (R[1] * d0 + R[4] * d1 + R[7] * d2) / zc + v.cy;
        if (!std::isfinite(vv) || !std::isfinite(uu)) return false;  // CO-12
        if (std::fabs(vv - r) < 0.25) break;
        r = vv;
    }
    *u = uu;
    *row = vv;
    *z = zc;
    return true;
}

}  // namespace

bool sample_linear_rgb(const ColourSource& s, double u, double v, float rgb[3], float* luma_code) {
    const RowPoseView& g = s.view;
    double ud = u, vd = v;
    if (s.K && s.K->has_distortion()) {
        double xd, yd;
        s.K->distort_normalized((u - g.cx) / g.fx, (v - g.cy) / g.fy, &xd, &yd);
        ud = xd * g.fx + g.cx;
        vd = yd * g.fy + g.cy;
    }
    if (!s.luma || !(ud >= 0 && vd >= 0 && ud <= g.width - 1 && vd <= g.height - 1)) return false;
    const double y = bilinear(s.luma, g.width, g.height, s.luma_stride, 1, ud, vd);
    double cb = 128.0, cr = 128.0;
    if (s.chroma.cbcr) {
        const double sub = s.chroma.sub, cx = (ud + 0.5) / sub - 0.5, cy = (vd + 0.5) / sub - 0.5;
        const int stride = 2 * s.chroma.w;
        cb = bilinear(s.chroma.cbcr, s.chroma.w, s.chroma.h, stride, 2, cx, cy);
        cr = bilinear(s.chroma.cbcr + 1, s.chroma.w, s.chroma.h, stride, 2, cx, cy);
    }
    double c[3];
    ycbcr_to_rgb(y, cb, cr, s.chroma.cbcr ? s.chroma.encoding : static_cast<uint8_t>(kEncJfif), c);
    for (int k = 0; k < 3; ++k) rgb[k] = static_cast<float>(srgb_to_linear_fast(c[k]) * s.gain);
    if (luma_code) *luma_code = static_cast<float>(y);
    return true;
}

void colour_mesh(Mesh* m, const std::vector<ColourSource>& views, const ColourOptions& o, ColourStats* st) {
    if (!m || !mesh_valid(*m)) return;  // CO-8: face indices are read unchecked below
    const auto t0 = std::chrono::steady_clock::now();
    const size_t nv = m->vertices.size() / 3, nf = m->faces.size() / 3;
    ColourStats stats;
    stats.vertices = nv;
    m->colors.assign(3 * nv, 128);
    if (nv == 0) {
        if (st) *st = stats;
        return;
    }
    const float* V = m->vertices.data();
    const int32_t* F = m->faces.data();
    // area-weighted vertex normals; the extractor orients faces towards free space (positive SDF), i.e. outwards
    std::vector<double> N(3 * nv, 0.0);
    for (size_t t = 0; t < nf; ++t) {
        const float* a = V + 3 * static_cast<size_t>(F[3 * t]);
        const float* b = V + 3 * static_cast<size_t>(F[3 * t + 1]);
        const float* c = V + 3 * static_cast<size_t>(F[3 * t + 2]);
        const double e1[3] = {double(b[0]) - a[0], double(b[1]) - a[1], double(b[2]) - a[2]};
        const double e2[3] = {double(c[0]) - a[0], double(c[1]) - a[1], double(c[2]) - a[2]};
        const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        for (int k = 0; k < 3; ++k)
            for (int d = 0; d < 3; ++d) N[3 * static_cast<size_t>(F[3 * t + k]) + d] += n[d];
    }
    auto normalise = [&](std::vector<double>& A) {
        for (size_t i = 0; i < nv; ++i) {
            const double l = std::sqrt(A[3 * i] * A[3 * i] + A[3 * i + 1] * A[3 * i + 1] + A[3 * i + 2] * A[3 * i + 2]);
            for (int d = 0; d < 3; ++d) A[3 * i + d] = l > 0 ? A[3 * i + d] / l : 0.0;
        }
    };
    normalise(N);
    // vertex adjacency (CSR, from the faces in order): normal smoothing and hole filling
    std::vector<int32_t> deg(nv + 1, 0), adj;
    for (size_t t = 0; t < 3 * nf; ++t) deg[F[t] + 1] += 2;
    for (size_t i = 0; i < nv; ++i) deg[i + 1] += deg[i];
    adj.resize(deg[nv]);
    {
        std::vector<int32_t> fill(deg.begin(), deg.end() - 1);
        for (size_t t = 0; t < nf; ++t)
            for (int k = 0; k < 3; ++k) {
                const int32_t a = F[3 * t + k];
                adj[fill[a]++] = F[3 * t + (k + 1) % 3];
                adj[fill[a]++] = F[3 * t + (k + 2) % 3];
            }
    }
    // Per-vertex normals of a noisy depth-fusion surface tilt by tens of degrees from voxel to voxel; the viewing-
    // angle test uses neighbourhood-averaged ones (Jacobi passes: independent of the vertex order).
    for (int pass = 0; pass < o.normal_passes; ++pass) {
        std::vector<double> S(N);
        parallel_for(static_cast<int>(nv), [&](int i) {
            for (int32_t e = deg[i]; e < deg[i + 1]; ++e)
                for (int d = 0; d < 3; ++d) S[3 * static_cast<size_t>(i) + d] += N[3 * static_cast<size_t>(adj[e]) + d];
        }, 4096);
        normalise(S);
        N.swap(S);
    }
    std::vector<double> acc(3 * nv, 0.0), wsum(nv, 0.0);
    std::vector<uint16_t> n_in(nv, 0), n_front(nv, 0);  // views with the vertex in frame / also facing it
    std::vector<float> pu(nv), pv(nv), pz(nv);
    std::vector<float> zb;
    std::vector<std::vector<int32_t>> bands;
    const int n_items = static_cast<int>(nv);
    const int div = std::max(1, o.zbuf_div);
    const double half = 0.5 * (div - 1);
    constexpr int kBandRows = 16;
    for (const ColourSource& s : views) {
        const RowPoseView& v = s.view;
        if (v.width <= 0 || v.height <= 0 || !s.luma) continue;
        ++stats.views;
        const auto tr = std::chrono::steady_clock::now();
        parallel_for(n_items, [&](int i) {
            double u, r, z;
            if (project(v, V + 3 * static_cast<size_t>(i), &u, &r, &z)) {
                pu[i] = static_cast<float>(u);
                pv[i] = static_cast<float>(r);
                pz[i] = static_cast<float>(z);
            } else {
                pz[i] = -1.f;
            }
        }, 4096);
        const int zw = (v.width + div - 1) / div, zh = (v.height + div - 1) / div;
        if (o.visibility) {
            // z-buffer of the mesh; triangles binned by bands of z-buffer rows, each band rasterised by one worker
            zb.assign(static_cast<size_t>(zw) * zh, std::numeric_limits<float>::infinity());
            const int nb = (zh + kBandRows - 1) / kBandRows;
            bands.resize(nb);
            for (auto& b : bands) b.clear();
            for (size_t t = 0; t < nf; ++t) {
                const int32_t a = F[3 * t], b = F[3 * t + 1], c = F[3 * t + 2];
                if (pz[a] <= 0 || pz[b] <= 0 || pz[c] <= 0) continue;
                const double y0 = (std::min({pv[a], pv[b], pv[c]}) - half) / div;
                const double y1 = (std::max({pv[a], pv[b], pv[c]}) - half) / div;
                const double x0 = (std::min({pu[a], pu[b], pu[c]}) - half) / div;
                const double x1 = (std::max({pu[a], pu[b], pu[c]}) - half) / div;
                if (y1 < 0 || x1 < 0 || y0 > zh - 1 || x0 > zw - 1) continue;
                const int b0 = std::max(0, static_cast<int>(std::ceil(y0))) / kBandRows;
                const int b1 = std::min(zh - 1, static_cast<int>(std::floor(y1))) / kBandRows;
                for (int k = b0; k <= b1; ++k) bands[k].push_back(static_cast<int32_t>(t));
            }
            parallel_for(nb, [&](int band) {
                const int r_lo = band * kBandRows, r_hi = std::min(zh, r_lo + kBandRows);
                for (int32_t t : bands[band]) {
                    const int32_t id[3] = {F[3 * t], F[3 * t + 1], F[3 * t + 2]};
                    double x[3], y[3], z[3];
                    for (int k = 0; k < 3; ++k) {
                        x[k] = (pu[id[k]] - half) / div;
                        y[k] = (pv[id[k]] - half) / div;
                        z[k] = pz[id[k]];
                    }
                    const double area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
                    if (std::fabs(area) < 1e-12) continue;
                    const int ry0 = std::max(r_lo, static_cast<int>(std::ceil(std::min({y[0], y[1], y[2]}))));
                    const int ry1 = std::min(r_hi - 1, static_cast<int>(std::floor(std::max({y[0], y[1], y[2]}))));
                    const int rx0 = std::max(0, static_cast<int>(std::ceil(std::min({x[0], x[1], x[2]}))));
                    const int rx1 = std::min(zw - 1, static_cast<int>(std::floor(std::max({x[0], x[1], x[2]}))));
                    for (int py = ry0; py <= ry1; ++py)
                        for (int px = rx0; px <= rx1; ++px) {
                            // barycentric weights of the pixel centre
                            const double w0 = ((x[1] - px) * (y[2] - py) - (x[2] - px) * (y[1] - py)) / area;
                            const double w1 = ((x[2] - px) * (y[0] - py) - (x[0] - px) * (y[2] - py)) / area;
                            const double w2 = 1.0 - w0 - w1;
                            if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
                            const float zz = static_cast<float>(w0 * z[0] + w1 * z[1] + w2 * z[2]);
                            float& cell = zb[static_cast<size_t>(py) * zw + px];
                            if (zz < cell) cell = zz;
                        }
                }
            });
        }
        stats.raster_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
        parallel_for(n_items, [&](int i) {
            const double z = pz[i], u = pu[i], r = pv[i];
            if (z <= 0 || u < 0 || r < 0 || u > v.width - 1 || r > v.height - 1) return;
            const size_t i3 = 3 * static_cast<size_t>(i);
            const int ri = std::min(std::max(static_cast<int>(std::lround(r)), 0), v.height - 1);
            const double* C = v.C + 3 * ri;
            const double d[3] = {C[0] - V[i3], C[1] - V[i3 + 1], C[2] - V[i3 + 2]};
            const double dist = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const double cosv = (N[i3] * d[0] + N[i3 + 1] * d[1] + N[i3 + 2] * d[2]) / dist;
            if (n_in[i] < 65535) ++n_in[i];
            if (!(cosv >= o.min_cos)) return;
            if (n_front[i] < 65535) ++n_front[i];
            if (o.visibility) {
                const int zx = std::min(zw - 1, std::max(0, static_cast<int>(std::lround((u - half) / div))));
                const int zy = std::min(zh - 1, std::max(0, static_cast<int>(std::lround((r - half) / div))));
                const float zref = zb[static_cast<size_t>(zy) * zw + zx];
                // own-surface depth spread inside one z-buffer cell grows with the slope (tan of the view angle)
                const double tan_v = std::sqrt(std::max(0.0, 1.0 - cosv * cosv)) / cosv;
                const double tol = 2.0 * o.voxel + z * div / v.fx * tan_v;
                if (std::isfinite(zref) && z > zref + tol) return;
            }
            float rgb[3], lc;
            if (!sample_linear_rgb(s, u, r, rgb, &lc)) return;
            double w = s.weight * cosv * cosv / (z * z);
            if (lc >= 250.f) w *= 0.05;  // clipped highlight: specular or saturated, a poor albedo sample
            for (int k = 0; k < 3; ++k) acc[i3 + k] += w * rgb[k];
            wsum[i] += w;
        }, 4096);
    }
    // finish: weighted means, then fill unseen vertices from coloured neighbours (Jacobi passes, order independent)
    std::vector<float> lin(3 * nv, 0.f);
    std::vector<uint8_t> known(nv, 0);
    for (size_t i = 0; i < nv; ++i) {
        if (wsum[i] > 0) {
            known[i] = 1;
            ++stats.coloured;
            for (int k = 0; k < 3; ++k) lin[3 * i + k] = static_cast<float>(std::min(1.0, acc[3 * i + k] / wsum[i]));
        } else if (!n_in[i]) {
            ++stats.unseen_out_of_frame;
        } else if (!n_front[i]) {
            ++stats.unseen_grazing;
        } else {
            ++stats.unseen_occluded;
        }
    }
    if (stats.coloured < nv && stats.coloured > 0 && o.fill_passes > 0) {
        std::vector<uint8_t> next_known;
        std::vector<float> next_lin;
        for (int pass = 0; pass < o.fill_passes; ++pass) {
            next_known = known;
            next_lin = lin;
            bool any = false;
            for (size_t i = 0; i < nv; ++i) {
                if (known[i]) continue;
                double s3[3] = {0, 0, 0};
                int cnt = 0;
                for (int32_t e = deg[i]; e < deg[i + 1]; ++e)
                    if (known[adj[e]]) {
                        for (int k = 0; k < 3; ++k) s3[k] += lin[3 * static_cast<size_t>(adj[e]) + k];
                        ++cnt;
                    }
                if (!cnt) continue;
                for (int k = 0; k < 3; ++k) next_lin[3 * i + k] = static_cast<float>(s3[k] / cnt);
                next_known[i] = 1;
                ++stats.filled;
                any = true;
            }
            known.swap(next_known);
            lin.swap(next_lin);
            if (!any) break;
        }
    }
    for (size_t i = 0; i < nv; ++i) {
        if (!known[i]) {
            ++stats.uncoloured;
            continue;  // stays mid grey
        }
        for (int k = 0; k < 3; ++k)
            m->colors[3 * i + k] = static_cast<uint8_t>(std::lround(255.0 * linear_to_srgb(lin[3 * i + k])));
    }
    stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (st) *st = stats;
}

}  // namespace holoscan_core
