// holoscan-core: long-range track association (see track_merge.hpp).
// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/track_merge.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <numeric>
#include <vector>

#include "checked.hpp"
#include "holoscan_core/dense.hpp"  // popcount32
#include "parallel.hpp"

namespace holoscan_core {
namespace {

constexpr int kBits = 256;
constexpr double kPatternRadius = 12.0;

// Fixed sampling pattern: 256 point pairs, roughly Gaussian (sum of three uniforms) within kPatternRadius.
const std::array<std::array<float, 4>, kBits>& pattern() {
    static const std::array<std::array<float, 4>, kBits> pat = [] {
        std::array<std::array<float, 4>, kBits> p{};
        uint64_t s = 0x9E3779B97F4A7C15ull;
        auto uni = [&]() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            return static_cast<double>(s >> 11) / 9007199254740992.0;  // [0, 1)
        };
        auto gauss = [&]() { return (uni() + uni() + uni() - 1.5) * (kPatternRadius / 1.5); };
        for (auto& q : p)
            for (auto& c : q) c = static_cast<float>(std::max(-kPatternRadius, std::min(kPatternRadius, gauss())));
        return p;
    }();
    return pat;
}

inline int mean3(const GrayImage& g, int x, int y) {
    const uint8_t* r0 = g.data + static_cast<size_t>(y - 1) * g.stride + x - 1;
    const uint8_t* r1 = r0 + g.stride;
    const uint8_t* r2 = r1 + g.stride;
    return r0[0] + r0[1] + r0[2] + r1[0] + r1[1] + r1[2] + r2[0] + r2[1] + r2[2];
}

inline int hamming(const uint32_t* a, const uint32_t* b) {
    int d = 0;
    for (int i = 0; i < 8; ++i) d += popcount32(a[i] ^ b[i]);
    return d;
}

// Jacobi eigen-decomposition of a symmetric n x n matrix (row-major); returns the eigenvector of the smallest
// eigenvalue.
std::vector<double> smallest_eigvec(std::vector<double> A, int n) {
    std::vector<double> V(n * n, 0.0);
    for (int i = 0; i < n; ++i) V[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
        if (off < 1e-30) break;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double th = 0.5 * (A[q * n + q] - A[p * n + p]) / apq;
                const double t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < n; ++k) {  // A = J^T A J
                    const double akp = A[k * n + p], akq = A[k * n + q];
                    A[k * n + p] = c * akp - s * akq;
                    A[k * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    const double apk = A[p * n + k], aqk = A[q * n + k];
                    A[p * n + k] = c * apk - s * aqk;
                    A[q * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = V[k * n + p], vkq = V[k * n + q];
                    V[k * n + p] = c * vkp - s * vkq;
                    V[k * n + q] = s * vkp + c * vkq;
                }
            }
    }
    int m = 0;
    for (int i = 1; i < n; ++i)
        if (A[i * n + i] < A[m * n + m]) m = i;
    std::vector<double> v(n);
    for (int k = 0; k < n; ++k) v[k] = V[k * n + m];
    return v;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 32);
    }
};

// Pattern maps. Reference view a: offsets as they are. View b: the offset around the feature's position in a's
// (undistorted) image, mapped into b through the pure-rotation homography, then distorted.
struct MapCtx {
    const Intrinsics* K;
    double ua, va;   // feature in a's undistorted pixels (reference) / identity centre
    M3 H;            // a-undistorted-pixel -> b-undistorted-pixel (homogeneous)
    bool identity;
    double u0, v0;   // the feature's own pixel in the sampled image (identity map)
    double scale;    // offsets in a's view times this (depth in a / depth in b: the patch's size change)
};

std::array<double, 2> map_offset(const void* c, double du, double dv) {
    const MapCtx& m = *static_cast<const MapCtx*>(c);
    if (m.identity) return {m.u0 + du, m.v0 + dv};
    const V3 x = m.H * v3(m.ua + m.scale * du, m.va + m.scale * dv, 1.0);
    if (x[2] == 0 || !std::isfinite(x[2])) return {1e9, 1e9};  // CO-12: x[2]==0 -> inf/NaN, lround UB in brief256
    const double xn = (x[0] / x[2] - m.K->cx) / m.K->fx, yn = (x[1] / x[2] - m.K->cy) / m.K->fy;
    double xd = xn, yd = yn;
    if (m.K->has_distortion()) m.K->distort_normalized(xn, yn, &xd, &yd);
    return {m.K->fx * xd + m.K->cx, m.K->fy * yd + m.K->cy};
}

int find(std::vector<int>& p, int x) {
    while (p[x] != x) {
        p[x] = p[p[x]];
        x = p[x];
    }
    return x;
}

}  // namespace

std::string TrackMergeInfo::json() const {
    char b[512];
    std::snprintf(b, sizeof(b),
                  "{\"anchors\": %d, \"pairs_tried\": %d, \"pairs_verified\": %d, \"matches\": %d, \"inliers\": %d, "
                  "\"merges\": %d, \"conflicts\": %d, \"tracks_before\": %d, \"tracks_after\": %d, \"ms\": %.1f}",
                  anchors, pairs_tried, pairs_verified, matches, inliers, merges, conflicts, tracks_before,
                  tracks_after, ms);
    return b;
}

bool brief256(const GrayImage& g, const void* ctx, PatternMap map, uint32_t out[8]) {
    if (!g.data || g.width <= 0 || g.height <= 0 || g.stride < g.width || !out) return false;  // CO-2/CO-16
    const auto& pat = pattern();
    for (int i = 0; i < 8; ++i) out[i] = 0;
    for (int k = 0; k < kBits; ++k) {
        const auto a = map(ctx, pat[k][0], pat[k][1]);
        const auto b = map(ctx, pat[k][2], pat[k][3]);
        if (!std::isfinite(a[0]) || !std::isfinite(a[1]) || !std::isfinite(b[0]) || !std::isfinite(b[1]))
            return false;  // CO-12
        const int ax = finite_clamped_int(a[0], -1000000, 1000000, -1), ay = finite_clamped_int(a[1], -1000000, 1000000, -1);
        const int bx = finite_clamped_int(b[0], -1000000, 1000000, -1), by = finite_clamped_int(b[1], -1000000, 1000000, -1);
        if (ax < 1 || ay < 1 || bx < 1 || by < 1 || ax >= g.width - 1 || bx >= g.width - 1 || ay >= g.height - 1 ||
            by >= g.height - 1)
            return false;
        if (mean3(g, ax, ay) < mean3(g, bx, by)) out[k >> 5] |= 1u << (k & 31);
    }
    return true;
}

bool essential_8pt(const std::vector<std::array<double, 4>>& m, const int* idx, int k, M3* E) {
    // rows (x2 x1, x2 y1, x2, y2 x1, y2 y1, y2, x1, y1, 1) . e = 0 with m = (x1, y1, x2, y2)
    std::vector<double> A(81, 0.0);
    for (int j = 0; j < k; ++j) {
        const auto& q = m[idx ? idx[j] : j];
        const double r[9] = {q[2] * q[0], q[2] * q[1], q[2], q[3] * q[0], q[3] * q[1], q[3], q[0], q[1], 1.0};
        for (int a = 0; a < 9; ++a)
            for (int b = 0; b < 9; ++b) A[a * 9 + b] += r[a] * r[b];
    }
    const std::vector<double> e = smallest_eigvec(A, 9);
    double nn = 0;
    for (double v : e) nn += v * v;
    if (!(nn > 0)) return false;
    for (int i = 0; i < 9; ++i) (*E)[i] = e[i];
    return true;
}

double sampson_sq(const M3& E, const std::array<double, 4>& m) {
    const V3 x1 = v3(m[0], m[1], 1.0), x2 = v3(m[2], m[3], 1.0);
    const V3 Ex1 = E * x1, Etx2 = mtv(E, x2);
    const double e = dot(x2, Ex1);
    const double d = Ex1[0] * Ex1[0] + Ex1[1] * Ex1[1] + Etx2[0] * Etx2[0] + Etx2[1] * Etx2[1];
    return d > 0 ? e * e / d : INFINITY;
}

Tracks merge_tracks_long_range(const std::vector<GrayImage>& imgs, const Tracks& tr, const Intrinsics& K,
                               const std::vector<M3>& R_cw, const TrackMergeParams& p, TrackMergeInfo* info,
                               const std::vector<V3>* P, const std::vector<V3>* X) {
    const bool guided = P && X && static_cast<int>(P->size()) == static_cast<int>(imgs.size()) &&
                        static_cast<int>(X->size()) == tr.n_tracks;
    const auto t0 = std::chrono::steady_clock::now();
    TrackMergeInfo inf;
    inf.tracks_before = tr.n_tracks;
    const int n = static_cast<int>(imgs.size());
    // CO-14/CO-16: unchecked frame/track ids and R_cw[anchors[b]] indexing.
    if (imgs.empty() || !tracks_valid(tr, n) || R_cw.size() != imgs.size()) return tr;
    if (p.anchor_every <= 0 || p.min_inliers < 0) return tr;
    // observations per frame, and each track's frames
    std::vector<std::vector<int>> obs_of(n);
    for (size_t o = 0; o < tr.size(); ++o) obs_of[tr.frame[o]].push_back(static_cast<int>(o));
    std::vector<int> anchors;
    for (int f = 0; f < n; f += std::max(1, p.anchor_every))
        if (static_cast<int>(obs_of[f].size()) >= p.min_inliers) anchors.push_back(f);
    inf.anchors = static_cast<int>(anchors.size());
    // undistorted pixel of every observation
    std::vector<double> uu(tr.size()), vv(tr.size());
    for (size_t o = 0; o < tr.size(); ++o) {
        if (K.has_distortion() && !p.pixels_undistorted) K.undistort_pixel(tr.u[o], tr.v[o], &uu[o], &vv[o]);
        else uu[o] = tr.u[o], vv[o] = tr.v[o];
    }
    // features per anchor: a spread subset of its observations
    std::vector<std::vector<int>> feats(anchors.size());
    for (size_t a = 0; a < anchors.size(); ++a) {
        const auto& os = obs_of[anchors[a]];
        const int cap = std::max(1, p.max_features);
        if (static_cast<int>(os.size()) <= cap) feats[a] = os;
        else
            for (int k = 0; k < cap; ++k) feats[a].push_back(os[static_cast<size_t>(k) * os.size() / cap]);
    }
    // the anchor's own descriptors (identity map)
    std::vector<std::vector<std::array<uint32_t, 8>>> desc(anchors.size());
    std::vector<std::vector<char>> dok(anchors.size());
    parallel_for(static_cast<int>(anchors.size()), [&](int a) {
        const GrayImage& g = imgs[anchors[a]];
        desc[a].resize(feats[a].size());
        dok[a].assign(feats[a].size(), 0);
        for (size_t i = 0; i < feats[a].size(); ++i) {
            const int o = feats[a][i];
            MapCtx c{&K, uu[o], vv[o], eye3(), false, 0, 0, 1.0};  // same construction as the mapped view
            dok[a][i] = brief256(g, &c, map_offset, desc[a][i].data()) ? 1 : 0;
        }
    });
    // track frames, to skip pairs that already share a KLT track
    std::vector<int> first(tr.n_tracks, n), last(tr.n_tracks, -1);
    for (size_t o = 0; o < tr.size(); ++o) {
        first[tr.track[o]] = std::min(first[tr.track[o]], tr.frame[o]);
        last[tr.track[o]] = std::max(last[tr.track[o]], tr.frame[o]);
    }
    // candidate pairs (a earlier, b later): far apart in time, similar view, no shared track
    const double cos_max = std::cos(p.max_view_angle_deg * M_PI / 180.0);
    std::vector<std::pair<int, int>> pairs;
    for (size_t b = 0; b < anchors.size(); ++b) {
        std::vector<std::pair<double, int>> cand;
        const V3 zb = col(R_cw[anchors[b]], 2);
        for (size_t a = 0; a < b; ++a) {
            if (anchors[b] - anchors[a] < p.min_gap_frames) continue;
            const double c = dot(col(R_cw[anchors[a]], 2), zb);
            if (c < cos_max) continue;
            bool shared = false;
            for (int o : obs_of[anchors[a]])
                if (last[tr.track[o]] >= anchors[b]) {
                    shared = true;
                    break;
                }
            if (!shared) cand.push_back({-c, static_cast<int>(a)});
        }
        std::sort(cand.begin(), cand.end());
        for (int k = 0; k < std::min(static_cast<int>(cand.size()), p.pairs_per_anchor); ++k)
            pairs.push_back({cand[k].second, static_cast<int>(b)});
    }
    inf.pairs_tried = static_cast<int>(pairs.size());
    // match and verify each pair (independent: parallel, results kept per pair, merged in pair order)
    std::vector<std::vector<std::pair<int, int>>> verified(pairs.size());  // (obs in a, obs in b)
    std::vector<int> n_matches(pairs.size(), 0);
    const double thr = p.ransac_px / std::max(K.fx, 1.0);
    parallel_for(static_cast<int>(pairs.size()), [&](int pi) {
        const int a = pairs[pi].first, b = pairs[pi].second;
        const int fa = anchors[a], fb = anchors[b];
        // H: a-undistorted pixel -> b-undistorted pixel for a pure rotation: x_b ~ K R_b^T R_a K^-1 x_a
        const M3 Kp{{K.fx, 0, K.cx, 0, K.fy, K.cy, 0, 0, 1}};
        M3 Ki;
        inv3(Kp, &Ki);
        const M3 H = Kp * transpose(R_cw[fb]) * R_cw[fa] * Ki;
        M3 Hi;
        inv3(H, &Hi);
        // b's descriptors in a's view: each b feature mapped to a's image first (centre of the pattern there).
        // Guided (P, X given): the feature's point projects into a at xp, the search stays within guide_px of it,
        // and the pattern takes the patch's size change (depth in a over depth in b).
        const size_t na = feats[a].size(), nb = feats[b].size();
        std::vector<std::array<uint32_t, 8>> db(nb);
        std::vector<char> okb(nb, 0);
        std::vector<std::array<double, 2>> xp(nb, {NAN, NAN});
        for (size_t j = 0; j < nb; ++j) {
            const int o = feats[b][j];
            const V3 xa = Hi * v3(uu[o], vv[o], 1.0);
            double sc = 1.0;
            if (guided) {
                const V3& Xw = (*X)[tr.track[o]];
                const V3 ca = mtv(R_cw[fa], Xw - (*P)[fa]), cb = mtv(R_cw[fb], Xw - (*P)[fb]);
                if (!(ca[2] > 0 && cb[2] > 0)) continue;
                sc = ca[2] / cb[2];
                xp[j] = {K.fx * ca[0] / ca[2] + K.cx, K.fy * ca[1] / ca[2] + K.cy};
            }
            MapCtx c{&K, xa[0] / xa[2], xa[1] / xa[2], H, false, 0, 0, sc};
            okb[j] = brief256(imgs[fb], &c, map_offset, db[j].data()) ? 1 : 0;
        }
        // Guided: the pose error between two parts of a scan far apart in time is close to a uniform image shift
        // over the field of view. First vote for that shift with every candidate within guide_px whose descriptor
        // is close (a 2D histogram of offsets, 2 px cells), then match within refine_px of prediction + shift, where
        // the ratio test can separate a feature from repeated texture (a chessboard's period is ~40 px at 0.6 m).
        double sx = 0, sy = 0, r_px = p.guide_px;
        const double gp = p.guide_px;
        if (guided) {
            const int nbin = static_cast<int>(std::ceil(gp)) + 1;  // 2 px cells over [-gp, gp]
            std::vector<int> hist(static_cast<size_t>(nbin) * nbin, 0);
            for (size_t i = 0; i < na; ++i) {
                if (!dok[a][i]) continue;
                const int oa = feats[a][i];
                for (size_t j = 0; j < nb; ++j) {
                    if (!okb[j]) continue;
                    const double dx = uu[oa] - xp[j][0], dy = vv[oa] - xp[j][1];
                    if (!(dx * dx + dy * dy <= gp * gp)) continue;
                    if (hamming(desc[a][i].data(), db[j].data()) > p.vote_hamming) continue;
                    const int bx = static_cast<int>(std::floor((dx + gp) / 2.0)), by = static_cast<int>(std::floor((dy + gp) / 2.0));
                    if (bx >= 0 && by >= 0 && bx < nbin && by < nbin) ++hist[static_cast<size_t>(by) * nbin + bx];
                }
            }
            int best = -1, bv = 0;
            for (int by = 0; by < nbin; ++by)
                for (int bx = 0; bx < nbin; ++bx) {
                    int v = 0;  // 3x3 cells (6 px box)
                    for (int ky = std::max(0, by - 1); ky <= std::min(nbin - 1, by + 1); ++ky)
                        for (int kx = std::max(0, bx - 1); kx <= std::min(nbin - 1, bx + 1); ++kx) v += hist[static_cast<size_t>(ky) * nbin + kx];
                    if (v > bv) {
                        bv = v;
                        best = by * nbin + bx;
                    }
                }
            if (best < 0 || bv < p.min_inliers / 2) {
                n_matches[pi] = 0;
                return;
            }
            sx = (best % nbin) * 2.0 + 1.0 - gp;
            sy = (best / nbin) * 2.0 + 1.0 - gp;
            r_px = p.refine_px;
        }
        // nearest neighbours with ratio and distance tests: mutual (global), or within r_px of prediction + shift
        std::vector<int> best_ab(na, -1), best_ba(nb, -1), dist_ab(na, 1 << 20), second_ab(na, 1 << 20);
        std::vector<int> dist_ba(nb, 1 << 20), second_ba(nb, 1 << 20);
        const double g2 = r_px * r_px;
        for (size_t i = 0; i < na; ++i) {
            if (!dok[a][i]) continue;
            const int oa = feats[a][i];
            for (size_t j = 0; j < nb; ++j) {
                if (!okb[j]) continue;
                if (guided) {
                    const double dx = uu[oa] - xp[j][0] - sx, dy = vv[oa] - xp[j][1] - sy;
                    if (!(dx * dx + dy * dy <= g2)) continue;
                }
                const int d = hamming(desc[a][i].data(), db[j].data());
                if (d < dist_ab[i]) {
                    second_ab[i] = dist_ab[i];
                    dist_ab[i] = d;
                    best_ab[i] = static_cast<int>(j);
                } else if (d < second_ab[i]) {
                    second_ab[i] = d;
                }
                if (d < dist_ba[j]) {
                    second_ba[j] = dist_ba[j];
                    dist_ba[j] = d;
                    best_ba[j] = static_cast<int>(i);
                } else if (d < second_ba[j]) {
                    second_ba[j] = d;
                }
            }
        }        std::vector<std::array<double, 4>> m;
        std::vector<std::pair<int, int>> mo;
        for (size_t i = 0; i < na; ++i) {
            const int j = best_ab[i];
            if (j < 0 || best_ba[j] != static_cast<int>(i) || dist_ab[i] > p.max_hamming ||
                dist_ab[i] >= p.ratio * second_ab[i] || dist_ba[j] >= p.ratio * second_ba[j])
                continue;
            const int oa = feats[a][i], ob = feats[b][j];
            m.push_back({(uu[oa] - K.cx) / K.fx, (vv[oa] - K.cy) / K.fy, (uu[ob] - K.cx) / K.fx, (vv[ob] - K.cy) / K.fy});
            mo.push_back({oa, ob});
        }        n_matches[pi] = static_cast<int>(m.size());
        if (static_cast<int>(m.size()) < std::max(p.min_inliers, 8)) return;
        Rng rng(static_cast<uint64_t>(fa) * 1000003ull + static_cast<uint64_t>(fb));
        int best_n = 0;
        M3 bestE{};
        int idx[8];
        for (int it = 0; it < p.ransac_iters; ++it) {
            for (int k = 0; k < 8; ++k) {
                bool dup;
                do {
                    idx[k] = static_cast<int>(rng.next() % m.size());
                    dup = false;
                    for (int q = 0; q < k; ++q) dup |= idx[q] == idx[k];
                } while (dup);
            }
            M3 E;
            if (!essential_8pt(m, idx, 8, &E)) continue;
            int cnt = 0;
            for (const auto& q : m) cnt += sampson_sq(E, q) < thr * thr;
            if (cnt > best_n) {
                best_n = cnt;
                bestE = E;
            }
        }
        if (best_n < p.min_inliers) return;
        // refit on the inliers, then keep those within the limit
        std::vector<int> in;
        for (size_t q = 0; q < m.size(); ++q)
            if (sampson_sq(bestE, m[q]) < thr * thr) in.push_back(static_cast<int>(q));
        M3 E2;
        if (essential_8pt(m, in.data(), static_cast<int>(in.size()), &E2)) bestE = E2;
        std::vector<int> in2;
        for (size_t q = 0; q < m.size(); ++q)
            if (sampson_sq(bestE, m[q]) < thr * thr) in2.push_back(static_cast<int>(q));
        // Local consistency: a feature matched to its neighbour slides along the epipolar line, where the Sampson
        // distance cannot see it. After removing the rotation (gyro homography), the displacement of a correct match
        // is parallax, smooth across neighbouring features; keep a match whose displacement is within
        // p.local_px of the median of its nearest inlier neighbours in a's image.
        std::vector<std::array<double, 4>> dsp(in2.size());  // a pixel (x, y), displacement (dx, dy)
        for (size_t k = 0; k < in2.size(); ++k) {
            const int oa = mo[in2[k]].first, ob = mo[in2[k]].second;
            const V3 xb = H * v3(uu[oa], vv[oa], 1.0);
            dsp[k] = {uu[oa], vv[oa], uu[ob] - xb[0] / xb[2], vv[ob] - xb[1] / xb[2]};
        }
        std::vector<std::pair<int, int>> keep;
        const int nn = std::min(p.local_neighbours, static_cast<int>(in2.size()) - 1);
        for (size_t k = 0; k < in2.size() && nn >= 3; ++k) {
            std::vector<std::pair<double, int>> d2;
            for (size_t q = 0; q < in2.size(); ++q)
                if (q != k) d2.push_back({std::hypot(dsp[q][0] - dsp[k][0], dsp[q][1] - dsp[k][1]), static_cast<int>(q)});
            std::partial_sort(d2.begin(), d2.begin() + nn, d2.end());
            std::vector<double> dx, dy;
            for (int q = 0; q < nn; ++q) {
                dx.push_back(dsp[d2[q].second][2]);
                dy.push_back(dsp[d2[q].second][3]);
            }
            if (std::hypot(dsp[k][2] - median(dx), dsp[k][3] - median(dy)) <= p.local_px) keep.push_back(mo[in2[k]]);
        }
        if (static_cast<int>(keep.size()) < p.min_inliers ||
            static_cast<double>(keep.size()) < p.min_inlier_ratio * static_cast<double>(m.size()))
            return;
        verified[pi] = std::move(keep);
    });
    // merge in pair order: union-find over tracks, refusing a union whose tracks share a frame
    std::vector<int> parent(tr.n_tracks);
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<std::vector<int>> frames_of(tr.n_tracks);
    for (size_t o = 0; o < tr.size(); ++o) frames_of[tr.track[o]].push_back(tr.frame[o]);
    for (auto& f : frames_of) std::sort(f.begin(), f.end());
    for (size_t pi = 0; pi < pairs.size(); ++pi) {
        inf.matches += n_matches[pi];
        if (verified[pi].empty()) continue;
        ++inf.pairs_verified;
        inf.inliers += static_cast<int>(verified[pi].size());
        for (const auto& mo : verified[pi]) {
            int ra = find(parent, tr.track[mo.first]), rb = find(parent, tr.track[mo.second]);
            if (ra == rb) continue;
            const auto& A = frames_of[ra];
            const auto& B = frames_of[rb];
            std::vector<int> u;
            u.reserve(A.size() + B.size());
            std::merge(A.begin(), A.end(), B.begin(), B.end(), std::back_inserter(u));
            if (std::adjacent_find(u.begin(), u.end()) != u.end()) {
                ++inf.conflicts;
                continue;
            }
            if (rb < ra) std::swap(ra, rb);
            parent[rb] = ra;
            frames_of[ra] = std::move(u);
            frames_of[rb].clear();
            ++inf.merges;
        }
    }
    // renumber densely in order of first observation
    Tracks out = tr;
    std::vector<int> id(tr.n_tracks, -1);
    int next = 0;
    for (size_t o = 0; o < tr.size(); ++o) {
        const int r = find(parent, tr.track[o]);
        if (id[r] < 0) id[r] = next++;
        out.track[o] = id[r];
    }
    out.n_tracks = next;
    inf.tracks_after = next;
    inf.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (info) *info = inf;
    return out;
}

}  // namespace holoscan_core
