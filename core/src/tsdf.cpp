// SPDX-License-Identifier: Apache-2.0
// Voxel-hash TSDF (8^3 blocks) with ray-based integration and marching-tetrahedra extraction.
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "holoscan_core/dense.hpp"
#include "parallel.hpp"

namespace holoscan_core {
namespace {

constexpr int kB = 8;  // block edge in voxels

struct Block {
    std::array<float, kB * kB * kB> sdf;
    std::array<float, kB * kB * kB> w;
    Block() {
        sdf.fill(1.f);
        w.fill(0.f);
    }
};

inline int64_t pack(int x, int y, int z) {
    const int64_t o = 1 << 20;
    return ((x + o) & 0x1FFFFF) | (((y + o) & 0x1FFFFF) << 21) | (((z + o) & 0x1FFFFF) << 42);
}
// CO-13: pack() masks coordinates to 21 bits, so anything beyond +/-2^20 aliases
// silently onto another block. Range-check first; out-of-range voxels are skipped.
inline bool pack_checked(int x, int y, int z, int64_t* key) {
    const int64_t o = 1 << 20;
    if (x < -o || x >= o || y < -o || y >= o || z < -o || z >= o) return false;
    *key = pack(x, y, z);
    return true;
}

inline int floordiv(int a, int b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }

// One weighted-mean update of a voxel (integration and carving share it, so both round the same way).
inline void blend(float* sdf_v, float* w_v, float sdf, float weight) {
    const float w0 = *w_v;
    *sdf_v = (*sdf_v * w0 + sdf * weight) / (w0 + weight);
    *w_v = std::min(w0 + weight, 255.f);
}

struct EdgeKey {
    int64_t a, b;
    bool operator==(const EdgeKey& o) const { return a == o.a && b == o.b; }
};
struct EdgeHash {
    size_t operator()(const EdgeKey& k) const {
        return std::hash<int64_t>()(k.a) ^ (std::hash<int64_t>()(k.b) * 0x9E3779B97F4A7C15ull);
    }
};

}  // namespace

struct TsdfVolume::Impl {
    double vsize, trunc;
    std::unordered_map<int64_t, Block> blocks;

    const Block* find_block(int bx, int by, int bz) const {
        int64_t key;
        if (!pack_checked(bx, by, bz, &key)) return nullptr;
        auto it = blocks.find(key);
        return it == blocks.end() ? nullptr : &it->second;
    }
    // Voxel (integer grid) value lookup; returns false when unobserved.
    bool voxel(int x, int y, int z, float* sdf, float* w) const {
        const int bx = floordiv(x, kB), by = floordiv(y, kB), bz = floordiv(z, kB);
        const Block* b = find_block(bx, by, bz);
        if (!b) return false;
        const int i = (x - bx * kB) + kB * ((y - by * kB) + kB * (z - bz * kB));
        *sdf = b->sdf[i];
        *w = b->w[i];
        return *w > 0;
    }
    // last block touched: consecutive updates along a ray mostly stay in one block (map nodes do not move)
    int64_t last_key = INT64_MIN;
    Block* last = nullptr;
    void update(int x, int y, int z, float sdf, float weight) {
        // CO-13: enforce the same 21-bit voxel range for update, carve, and extract (including x+1 corners in extract).
        int64_t vkey;
        if (!pack_checked(x, y, z, &vkey) || !pack_checked(x + 1, y + 1, z + 1, &vkey)) return;
        const int bx = floordiv(x, kB), by = floordiv(y, kB), bz = floordiv(z, kB);
        int64_t key;
        if (!pack_checked(bx, by, bz, &key)) return;
        if (key != last_key) {
            last = &blocks[key];
            last_key = key;
        }
        Block& b = *last;
        const int i = (x - bx * kB) + kB * ((y - by * kB) + kB * (z - bz * kB));
        blend(&b.sdf[i], &b.w[i], sdf, weight);
    }
};

TsdfVolume::TsdfVolume(double voxel_size, double truncation) : impl_(new Impl{voxel_size, truncation, {}}) {}
TsdfVolume::~TsdfVolume() { delete impl_; }
size_t TsdfVolume::block_count() const { return impl_->blocks.size(); }

void TsdfVolume::integrate(const RowPoseView& v, const float* depth, int pixel_step, float max_depth) {
    integrate(v, depth, pixel_step, max_depth, nullptr);
}

void TsdfVolume::integrate(const RowPoseView& v, const float* depth, int pixel_step, float max_depth,
                           const uint8_t* level) {
    const double vs = impl_->vsize, mu = impl_->trunc;
    // CO-13: voxel_size <= 0 or non-finite makes step inf/UB; truncation <= 0 divides by zero at sdf / mu.
    if (!std::isfinite(vs) || !(vs > 0) || !std::isfinite(mu) || !(mu > 0) || !depth || v.width <= 0 || v.height <= 0 ||
        !(v.fx > 0) || !(v.fy > 0) || !v.R || !v.C)
        return;
    pixel_step = std::max(pixel_step, 1);
    for (int y = 0; y < v.height; y += pixel_step) {
        const double* R = v.R + 9 * y;
        const double* C = v.C + 3 * y;
        for (int x = 0; x < v.width; x += pixel_step) {
            const float z = depth[static_cast<size_t>(y) * v.width + x];
            if (!(z > 0) || z > max_depth) continue;
            // a depth from pyramid level l was matched once for 4^l pixels: each carries 4^-l of a measurement
            const int l = level ? std::min<int>(level[static_cast<size_t>(y) * v.width + x], 3) : 0;
            const float wgt = 1.f / static_cast<float>(1 << (2 * l));
            const double xc = (x - v.cx) / v.fx, yc = (y - v.cy) / v.fy;
            const double n = std::sqrt(xc * xc + yc * yc + 1.0);
            double dir[3];
            for (int i = 0; i < 3; ++i) dir[i] = (R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2]) / n;
            const double r = z * n;  // range along the ray
            // CO-13/CO-12: cap the band walk (a huge mu/vs ratio is not a real band)
            // and skip non-finite voxel coords instead of casting them to int (UB).
            const double steps_d = std::ceil(2 * mu / (0.5 * vs));
            if (!std::isfinite(steps_d) || steps_d > 100000) continue;
            const int steps = static_cast<int>(steps_d);
            for (int k = 0; k <= steps; ++k) {
                const double t = r - mu + k * (0.5 * vs);
                if (t <= 0) continue;
                const double gx = (C[0] + t * dir[0]) / vs + 0.5, gy = (C[1] + t * dir[1]) / vs + 0.5,
                             gz = (C[2] + t * dir[2]) / vs + 0.5;
                if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) continue;
                // CO-12: a finite but huge coordinate still overflows the int cast.
                if (gx < -2.0e9 || gx > 2.0e9 || gy < -2.0e9 || gy > 2.0e9 || gz < -2.0e9 || gz > 2.0e9) continue;
                const int ix = static_cast<int>(std::floor(gx));
                const int iy = static_cast<int>(std::floor(gy));
                const int iz = static_cast<int>(std::floor(gz));
                // signed distance of the voxel centre along this ray
                const double tc = (ix * vs - C[0]) * dir[0] + (iy * vs - C[1]) * dir[1] + (iz * vs - C[2]) * dir[2];
                const double sdf = r - tc;
                if (sdf < -mu) continue;
                impl_->update(ix, iy, iz, static_cast<float>(std::min(1.0, sdf / mu)), wgt);
            }
        }
    }
}

long long TsdfVolume::carve(const RowPoseView& v, const float* depth, int pixel_step, float max_depth, float weight) {
    const double vs = impl_->vsize, mu = impl_->trunc;
    if (!std::isfinite(vs) || !(vs > 0) || !std::isfinite(mu) || !(mu > 0) || !depth || v.width <= 0 || v.height <= 0 ||
        !(v.fx > 0) || !(v.fy > 0) || !v.R || !v.C)
        return 0;  // CO-13: vs <= 0 / non-finite made t stall or decrease forever in the march loop
    const double block = vs * kB;
    pixel_step = std::max(pixel_step, 1);
    // Two passes, the same updates as walking the rays one after another and updating as they go:
    //  1. march every ray (rows in parallel) and list, in ray order, the voxels it would visit: allocated blocks
    //     only, each voxel once per run of steps, voxels with a sample (w > 0; carving never adds one). Carving
    //     allocates no block, so the walk does not depend on the updates.
    //  2. apply them. A voxel's update depends only on that voxel (sdf < 1, then the running mean), so the voxels can
    //     be split between threads by block as long as each one sees its own visits in ray order.
    struct Visit {
        Block* b;
        uint32_t i;
    };
    const int y0 = pixel_step / 2;
    const int rows = y0 < v.height ? (v.height - 1 - y0) / pixel_step + 1 : 0;
    std::vector<std::vector<Visit>> visits(static_cast<size_t>(rows));
    parallel_for(rows, [&](int ri) {
        const int y = y0 + ri * pixel_step;
        std::vector<Visit>& out = visits[static_cast<size_t>(ri)];
        const double* R = v.R + 9 * y;
        const double* C = v.C + 3 * y;
        for (int x = pixel_step / 2; x < v.width; x += pixel_step) {
            const float z = depth[static_cast<size_t>(y) * v.width + x];
            if (!(z > 0) || z > max_depth) continue;
            const double xc = (x - v.cx) / v.fx, yc = (y - v.cy) / v.fy;
            const double n = std::sqrt(xc * xc + yc * yc + 1.0);
            double dir[3];
            for (int i = 0; i < 3; ++i) dir[i] = (R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2]) / n;
            const double r = z * n;
            const double t_end = r - 2.0 * mu;  // free space: clearly in front of the measured surface
            int64_t last_voxel = INT64_MIN, last_block = INT64_MIN;
            Block* bp = nullptr;
            int iter = 0;
            auto advance = [&](double& t_cur, double dt) -> bool {
                const double t_next = t_cur + dt;
                if (!(t_next > t_cur) || ++iter > 1000000) return false;
                t_cur = t_next;
                return true;
            };
            for (double t = 0.1 * r; t < t_end;) {
                const double P[3] = {C[0] + t * dir[0], C[1] + t * dir[1], C[2] + t * dir[2]};
                const double qx = P[0] / vs + 0.5, qy = P[1] / vs + 0.5, qz = P[2] / vs + 0.5;
                if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz) || qx < -2.0e9 || qx > 2.0e9 ||
                    qy < -2.0e9 || qy > 2.0e9 || qz < -2.0e9 || qz > 2.0e9) {
                    if (!advance(t, 0.5 * vs)) break;
                    continue;
                }
                const int ix = static_cast<int>(std::floor(qx));
                const int iy = static_cast<int>(std::floor(qy));
                const int iz = static_cast<int>(std::floor(qz));
                const int bx = floordiv(ix, kB), by = floordiv(iy, kB), bz = floordiv(iz, kB);
                int64_t bkey;
                if (!pack_checked(bx, by, bz, &bkey)) {  // CO-13: out-of-range block
                    if (!advance(t, 0.5 * block)) break;
                    continue;
                }
                if (bkey != last_block) {
                    last_block = bkey;
                    auto it = impl_->blocks.find(bkey);
                    bp = it == impl_->blocks.end() ? nullptr : &it->second;
                }
                if (!bp) {
                    if (!advance(t, 0.5 * block)) break;  // no observed voxel here: skip ahead
                    continue;
                }
                int64_t key;
                if (!pack_checked(ix, iy, iz, &key)) {  // CO-13
                    if (!advance(t, 0.5 * vs)) break;
                    continue;
                }
                if (key != last_voxel) {
                    last_voxel = key;
                    // only voxels something else put a surface sample into; empty space stays unallocated
                    const uint32_t i = static_cast<uint32_t>((ix - bx * kB) + kB * ((iy - by * kB) + kB * (iz - bz * kB)));
                    if (bp->w[i] > 0) out.push_back({bp, i});
                }
                if (!advance(t, 0.5 * vs)) break;
            }
        }
    }, 4);
    const int nt = std::max(1, std::min(worker_count(), 64));
    std::vector<long long> counts(static_cast<size_t>(nt), 0);
    parallel_for(nt, [&](int k) {
        long long c = 0;
        for (const auto& row : visits)
            for (const Visit& q : row) {
                // a block's owner: any fixed split works, since blocks do not interact
                if (static_cast<int>((reinterpret_cast<uintptr_t>(q.b) / sizeof(Block)) % static_cast<uintptr_t>(nt)) != k)
                    continue;
                Block& b = *q.b;
                if (!(b.sdf[q.i] < 1.f)) continue;
                blend(&b.sdf[q.i], &b.w[q.i], 1.f, weight);
                ++c;
            }
        counts[static_cast<size_t>(k)] = c;
    });
    long long updated = 0;
    for (long long c : counts) updated += c;
    return updated;
}

bool TsdfVolume::sample(const double X[3], float* sdf) const {
    const double vs = impl_->vsize;
    if (!std::isfinite(vs) || !(vs > 0) || !std::isfinite(impl_->trunc) || !(impl_->trunc > 0) || !X || !sdf)
        return false;  // CO-13
    const double gx = X[0] / vs, gy = X[1] / vs, gz = X[2] / vs;
    if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz) || gx < -2.0e9 || gx > 2.0e9 ||
        gy < -2.0e9 || gy > 2.0e9 || gz < -2.0e9 || gz > 2.0e9)
        return false;  // CO-12
    const int x0 = static_cast<int>(std::floor(gx)), y0 = static_cast<int>(std::floor(gy)),
              z0 = static_cast<int>(std::floor(gz));
    const double fx = gx - x0, fy = gy - y0, fz = gz - z0;
    double acc = 0;
    for (int c = 0; c < 8; ++c) {
        const int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
        float s, w;
        if (!impl_->voxel(x0 + dx, y0 + dy, z0 + dz, &s, &w)) return false;
        acc += s * (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
    }
    *sdf = static_cast<float>(acc * impl_->trunc);
    return true;
}

Mesh TsdfVolume::extract(float min_weight) const {
    Mesh empty;
    if (!std::isfinite(impl_->vsize) || !(impl_->vsize > 0) || !std::isfinite(impl_->trunc) || !(impl_->trunc > 0))
        return empty;  // CO-13
    static const int kTets[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7}, {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
    Mesh m;
    std::unordered_map<EdgeKey, int32_t, EdgeHash> edge_vertex;
    const double vs = impl_->vsize;
    auto vertex_on_edge = [&](const int (&p)[8][3], const float* s, int a, int b) {
        int64_t ka = pack(p[a][0], p[a][1], p[a][2]), kb = pack(p[b][0], p[b][1], p[b][2]);
        if (ka > kb) std::swap(ka, kb), std::swap(a, b);
        const EdgeKey key{ka, kb};
        auto it = edge_vertex.find(key);
        if (it != edge_vertex.end()) return it->second;
        const float t = s[a] / (s[a] - s[b]);
        const auto idx = static_cast<int32_t>(m.vertices.size() / 3);
        for (int i = 0; i < 3; ++i)
            m.vertices.push_back(static_cast<float>((p[a][i] + t * (p[b][i] - p[a][i])) * vs));
        edge_vertex.emplace(key, idx);
        return idx;
    };
    auto emit = [&](int32_t i0, int32_t i1, int32_t i2, const double out_dir[3]) {
        const float* v0 = &m.vertices[3 * i0];
        const float* v1 = &m.vertices[3 * i1];
        const float* v2 = &m.vertices[3 * i2];
        const double e1[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
        const double e2[3] = {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
        const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const bool flip = n[0] * out_dir[0] + n[1] * out_dir[1] + n[2] * out_dir[2] < 0;
        m.faces.push_back(i0);
        m.faces.push_back(flip ? i2 : i1);
        m.faces.push_back(flip ? i1 : i2);
    };
    for (const auto& kv : impl_->blocks) {
        const int64_t key = kv.first;
        const int bx = static_cast<int>(key & 0x1FFFFF) - (1 << 20);
        const int by = static_cast<int>((key >> 21) & 0x1FFFFF) - (1 << 20);
        const int bz = static_cast<int>((key >> 42) & 0x1FFFFF) - (1 << 20);
        for (int lz = 0; lz < kB; ++lz)
            for (int ly = 0; ly < kB; ++ly)
                for (int lx = 0; lx < kB; ++lx) {
                    int p[8][3];
                    float s[8];
                    bool ok = true;
                    for (int c = 0; c < 8 && ok; ++c) {
                        p[c][0] = bx * kB + lx + (c & 1);
                        p[c][1] = by * kB + ly + ((c >> 1) & 1);
                        p[c][2] = bz * kB + lz + ((c >> 2) & 1);
                        float w;
                        ok = impl_->voxel(p[c][0], p[c][1], p[c][2], &s[c], &w) && w >= min_weight;
                    }
                    if (!ok) continue;
                    for (const auto& t : kTets) {
                        int in[4], out[4], ni = 0, no = 0;
                        for (int k = 0; k < 4; ++k) (s[t[k]] < 0 ? in[ni++] : out[no++]) = t[k];
                        if (ni == 0 || ni == 4) continue;
                        double ci[3] = {0, 0, 0}, co[3] = {0, 0, 0};
                        for (int k = 0; k < ni; ++k)
                            for (int i = 0; i < 3; ++i) ci[i] += p[in[k]][i] / double(ni);
                        for (int k = 0; k < no; ++k)
                            for (int i = 0; i < 3; ++i) co[i] += p[out[k]][i] / double(no);
                        const double dir[3] = {co[0] - ci[0], co[1] - ci[1], co[2] - ci[2]};
                        if (ni == 1 || ni == 3) {
                            const int apex = ni == 1 ? in[0] : out[0];
                            const int* others = ni == 1 ? out : in;
                            emit(vertex_on_edge(p, s, apex, others[0]), vertex_on_edge(p, s, apex, others[1]),
                                 vertex_on_edge(p, s, apex, others[2]), dir);
                        } else {
                            const int32_t a = vertex_on_edge(p, s, in[0], out[0]);
                            const int32_t b = vertex_on_edge(p, s, in[0], out[1]);
                            const int32_t c = vertex_on_edge(p, s, in[1], out[1]);
                            const int32_t d = vertex_on_edge(p, s, in[1], out[0]);
                            emit(a, b, c, dir);
                            emit(a, c, d, dir);
                        }
                    }
                }
    }
    return m;
}

}  // namespace holoscan_core
