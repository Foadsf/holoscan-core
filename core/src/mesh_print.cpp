// holoscan-core: printable meshes - topology checks, cleanup and the height-field solid (mesh_print.hpp).
// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/mesh_print.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "holoscan_core/json.hpp"
#include "holoscan_core/linalg.hpp"

namespace holoscan_core {
namespace {

struct Dsu {
    std::vector<uint32_t> p;
    explicit Dsu(size_t n) : p(n) { std::iota(p.begin(), p.end(), 0u); }
    uint32_t find(uint32_t x) {
        while (p[x] != x) {
            p[x] = p[p[x]];
            x = p[x];
        }
        return x;
    }
    void unite(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) p[std::max(a, b)] = std::min(a, b);
    }
};

struct HalfEdge {
    uint64_t key;  // min vertex << 32 | max vertex
    uint32_t id;   // 3 * face + corner; the half-edge runs from that corner to the next
};

inline uint32_t next_corner(uint32_t id) { return id - id % 3 + (id % 3 + 1) % 3; }

std::vector<HalfEdge> sorted_half_edges(const std::vector<int32_t>& F) {
    std::vector<HalfEdge> he;
    he.reserve(F.size());
    for (uint32_t i = 0; i < F.size(); ++i) {
        const uint32_t u = static_cast<uint32_t>(F[i]), v = static_cast<uint32_t>(F[next_corner(i)]);
        if (u == v) continue;
        const uint64_t key = u < v ? (uint64_t(u) << 32) | v : (uint64_t(v) << 32) | u;
        he.push_back({key, i});
    }
    std::sort(he.begin(), he.end(),
              [](const HalfEdge& a, const HalfEdge& b) { return a.key != b.key ? a.key < b.key : a.id < b.id; });
    return he;
}

bool degenerate_face(const std::vector<float>& Vx, const int32_t* F) {
    if (F[0] == F[1] || F[1] == F[2] || F[0] == F[2]) return true;
    const float* a = &Vx[3 * static_cast<size_t>(F[0])];
    const float* b = &Vx[3 * static_cast<size_t>(F[1])];
    const float* c = &Vx[3 * static_cast<size_t>(F[2])];
    return is_zero(cross(v3(double(b[0]) - a[0], double(b[1]) - a[1], double(b[2]) - a[2]),
                         v3(double(c[0]) - a[0], double(c[1]) - a[1], double(c[2]) - a[2])));
}

// Closes boundary loops of at most max_edges edges (no repeated vertex) with a fan around the loop's centroid. The
// new faces traverse each loop edge opposite to its existing face, so orientation stays consistent.
void fill_holes(std::vector<float>* Vx, std::vector<int32_t>* F, int max_edges, CleanStats* s) {
    const std::vector<HalfEdge> he = sorted_half_edges(*F);
    std::vector<std::pair<uint32_t, uint32_t>> B;  // boundary half-edges (from, to) as their face traverses them
    for (size_t i = 0; i < he.size();) {
        size_t j = i + 1;
        while (j < he.size() && he[j].key == he[i].key) ++j;
        if (j - i == 1)
            B.emplace_back(static_cast<uint32_t>((*F)[he[i].id]), static_cast<uint32_t>((*F)[next_corner(he[i].id)]));
        i = j;
    }
    std::sort(B.begin(), B.end());
    std::vector<uint8_t> used(B.size(), 0);
    std::vector<uint32_t> loop, tmp;
    for (size_t s0 = 0; s0 < B.size(); ++s0) {
        if (used[s0]) continue;
        loop.clear();
        const uint32_t u0 = B[s0].first;
        size_t cur = s0;
        bool closed = false;
        for (;;) {
            used[cur] = 1;
            loop.push_back(B[cur].first);
            const uint32_t v = B[cur].second;
            if (v == u0) {
                closed = true;
                break;
            }
            size_t k = static_cast<size_t>(
                std::lower_bound(B.begin(), B.end(), std::make_pair(v, uint32_t(0))) - B.begin());
            while (k < B.size() && B[k].first == v && used[k]) ++k;
            if (k >= B.size() || B[k].first != v) break;  // open chain (around a non-manifold edge)
            cur = k;
        }
        bool ok = closed && loop.size() >= 3 && loop.size() <= static_cast<size_t>(std::max(0, max_edges));
        if (ok) {
            tmp = loop;
            std::sort(tmp.begin(), tmp.end());
            ok = std::adjacent_find(tmp.begin(), tmp.end()) == tmp.end();
        }
        if (!ok) {
            ++s->loops_left;
            continue;
        }
        ++s->holes_filled;
        const size_t n = loop.size();
        if (n == 3) {
            F->insert(F->end(), {static_cast<int32_t>(loop[1]), static_cast<int32_t>(loop[0]), static_cast<int32_t>(loop[2])});
            continue;
        }
        double c[3] = {0, 0, 0};
        for (uint32_t v : loop)
            for (int d = 0; d < 3; ++d) c[d] += (*Vx)[3 * size_t(v) + d];
        const int32_t ci = static_cast<int32_t>(Vx->size() / 3);
        for (int d = 0; d < 3; ++d) Vx->push_back(static_cast<float>(c[d] / n));
        for (size_t i = 0; i < n; ++i)
            F->insert(F->end(), {static_cast<int32_t>(loop[(i + 1) % n]), static_cast<int32_t>(loop[i]), ci});
    }
}

}  // namespace

MeshCheck check_mesh(const Mesh& m) {
    MeshCheck c;
    const size_t nv = m.vertices.size() / 3, nf = m.faces.size() / 3;
    const std::vector<int32_t>& F = m.faces;
    c.faces = nf;
    std::vector<uint8_t> used(nv, 0);
    for (int32_t i : F) used[static_cast<size_t>(i)] = 1;
    c.vertices = static_cast<size_t>(std::count(used.begin(), used.end(), uint8_t(1)));
    for (size_t t = 0; t < nf; ++t) {
        c.degenerate_faces += degenerate_face(m.vertices, &F[3 * t]);
        const float* a = &m.vertices[3 * static_cast<size_t>(F[3 * t])];
        const float* b = &m.vertices[3 * static_cast<size_t>(F[3 * t + 1])];
        const float* d = &m.vertices[3 * static_cast<size_t>(F[3 * t + 2])];
        c.volume += dot(v3(a[0], a[1], a[2]), cross(v3(b[0], b[1], b[2]), v3(d[0], d[1], d[2]))) / 6.0;
    }
    const std::vector<HalfEdge> he = sorted_half_edges(F);
    Dsu dsu(nf);
    for (size_t i = 0; i < he.size();) {
        size_t j = i + 1;
        while (j < he.size() && he[j].key == he[i].key) ++j;
        ++c.edges;
        if (j - i == 1) {
            ++c.boundary_edges;
        } else if (j - i == 2) {
            const bool fa = F[he[i].id] < F[next_corner(he[i].id)], fb = F[he[i + 1].id] < F[next_corner(he[i + 1].id)];
            c.misoriented_edges += fa == fb;
        } else {
            ++c.nonmanifold_edges;
        }
        for (size_t k = i + 1; k < j; ++k) dsu.unite(he[i].id / 3, he[k].id / 3);
        i = j;
    }
    for (size_t t = 0; t < nf; ++t) c.components += dsu.find(static_cast<uint32_t>(t)) == t;
    c.euler = static_cast<long long>(c.vertices) - static_cast<long long>(c.edges) + static_cast<long long>(nf);
    // fans: around each vertex, faces that share an edge through it are joined; more than one group = pinched
    std::vector<uint32_t> start(nv + 1, 0), list;
    for (size_t t = 0; t < nf; ++t)
        if (!(F[3 * t] == F[3 * t + 1] || F[3 * t + 1] == F[3 * t + 2] || F[3 * t] == F[3 * t + 2]))
            for (int k = 0; k < 3; ++k) ++start[static_cast<size_t>(F[3 * t + k]) + 1];
    for (size_t v = 0; v < nv; ++v) start[v + 1] += start[v];
    list.resize(start[nv]);
    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
    for (size_t t = 0; t < nf; ++t)
        if (!(F[3 * t] == F[3 * t + 1] || F[3 * t + 1] == F[3 * t + 2] || F[3 * t] == F[3 * t + 2]))
            for (int k = 0; k < 3; ++k) list[fill[static_cast<size_t>(F[3 * t + k])]++] = static_cast<uint32_t>(t);
    std::vector<std::pair<int32_t, uint32_t>> wk;
    std::vector<uint32_t> par;
    for (size_t v = 0; v < nv; ++v) {
        const uint32_t d = start[v + 1] - start[v];
        if (d < 2) continue;
        wk.clear();
        par.resize(d);
        std::iota(par.begin(), par.end(), 0u);
        for (uint32_t k = 0; k < d; ++k) {
            const uint32_t t = list[start[v] + k];
            for (int q = 0; q < 3; ++q)
                if (F[3 * t + q] != static_cast<int32_t>(v)) wk.emplace_back(F[3 * t + q], k);
        }
        std::sort(wk.begin(), wk.end());
        auto root = [&](uint32_t x) {
            while (par[x] != x) x = par[x] = par[par[x]];
            return x;
        };
        for (size_t i = 1; i < wk.size(); ++i)
            if (wk[i].first == wk[i - 1].first) {
                const uint32_t a = root(wk[i].second), b = root(wk[i - 1].second);
                if (a != b) par[std::max(a, b)] = std::min(a, b);
            }
        uint32_t groups = 0;
        for (uint32_t k = 0; k < d; ++k) groups += root(k) == k;
        c.nonmanifold_vertices += groups > 1;
    }
    return c;
}

std::string mesh_check_json(const MeshCheck& c) {
    auto z = [](size_t v) { return std::to_string(v); };
    return "{\"vertices\": " + z(c.vertices) + ", \"faces\": " + z(c.faces) + ", \"edges\": " + z(c.edges) +
           ", \"boundary_edges\": " + z(c.boundary_edges) + ", \"nonmanifold_edges\": " + z(c.nonmanifold_edges) +
           ", \"misoriented_edges\": " + z(c.misoriented_edges) + ", \"nonmanifold_vertices\": " +
           z(c.nonmanifold_vertices) + ", \"degenerate_faces\": " + z(c.degenerate_faces) + ", \"components\": " +
           z(c.components) + ", \"euler\": " + std::to_string(c.euler) + ", \"volume_m3\": " + json_num(c.volume) +
           ", \"watertight\": " + (c.watertight() ? "true" : "false") + ", \"manifold\": " +
           (c.manifold() ? "true" : "false") + "}";
}

CleanStats clean_mesh(Mesh* m, const CleanParams& p) {
    CleanStats s;
    const size_t nv = m->vertices.size() / 3;
    std::vector<int32_t> F;
    F.reserve(m->faces.size());
    for (size_t t = 0; t < m->faces.size() / 3; ++t) {
        if (degenerate_face(m->vertices, &m->faces[3 * t])) {
            ++s.degenerate_faces;
            continue;
        }
        F.insert(F.end(), m->faces.begin() + 3 * t, m->faces.begin() + 3 * t + 3);
    }
    const size_t nf = F.size() / 3;
    Dsu dv(nv);
    for (size_t t = 0; t < nf; ++t) {
        dv.unite(static_cast<uint32_t>(F[3 * t]), static_cast<uint32_t>(F[3 * t + 1]));
        dv.unite(static_cast<uint32_t>(F[3 * t]), static_cast<uint32_t>(F[3 * t + 2]));
    }
    std::vector<size_t> cnt(nv, 0);
    for (size_t t = 0; t < nf; ++t) ++cnt[dv.find(static_cast<uint32_t>(F[3 * t]))];
    size_t largest = 0, big = 0;  // the largest component is always kept (ties: lowest root)
    for (size_t r = 0; r < nv; ++r)
        if (cnt[r] > big) big = cnt[r], largest = r;
    const size_t keep_min =
        std::max(p.min_component_faces, static_cast<size_t>(std::ceil(p.min_component_frac * static_cast<double>(nf))));
    std::vector<uint8_t> keep(nv, 0);
    for (size_t r = 0; r < nv; ++r) {
        if (!cnt[r]) continue;
        keep[r] = cnt[r] >= keep_min || r == largest;
        if (keep[r]) {
            ++s.components_kept;
        } else {
            ++s.components_dropped;
            s.faces_dropped += cnt[r];
        }
    }
    std::vector<int32_t> G;
    G.reserve(F.size());
    for (size_t t = 0; t < nf; ++t)
        if (keep[dv.find(static_cast<uint32_t>(F[3 * t]))]) G.insert(G.end(), F.begin() + 3 * t, F.begin() + 3 * t + 3);
    std::vector<float> Vx = m->vertices;
    fill_holes(&Vx, &G, p.max_hole_edges, &s);
    // drop unreferenced vertices, keeping the order of the rest
    const size_t nv2 = Vx.size() / 3;
    std::vector<int32_t> remap(nv2, -1);
    for (int32_t i : G) remap[static_cast<size_t>(i)] = 0;
    Mesh out;
    for (size_t v = 0; v < nv2; ++v)
        if (remap[v] == 0) {
            remap[v] = static_cast<int32_t>(out.vertices.size() / 3);
            out.vertices.insert(out.vertices.end(), Vx.begin() + 3 * v, Vx.begin() + 3 * v + 3);
        }
    out.faces.resize(G.size());
    for (size_t i = 0; i < G.size(); ++i) out.faces[i] = remap[static_cast<size_t>(G[i])];
    *m = std::move(out);
    return s;
}

std::string clean_stats_json(const CleanStats& s) {
    auto z = [](size_t v) { return std::to_string(v); };
    return "{\"degenerate_faces\": " + z(s.degenerate_faces) + ", \"components_dropped\": " + z(s.components_dropped) +
           ", \"faces_dropped\": " + z(s.faces_dropped) + ", \"components_kept\": " + z(s.components_kept) +
           ", \"holes_filled\": " + z(s.holes_filled) + ", \"loops_left\": " + z(s.loops_left) + "}";
}

bool solid_plinth(const Mesh& surf, const PlinthParams& p, Mesh* solid, std::string* info_json) {
    solid->vertices.clear();
    solid->faces.clear();
    const size_t nf = surf.faces.size() / 3;
    if (nf == 0) return false;
    const std::vector<float>& V = surf.vertices;
    const std::vector<int32_t>& F = surf.faces;
    const double inf = std::numeric_limits<double>::infinity();
    double mn[2] = {inf, inf}, mx[2] = {-inf, -inf};
    for (int32_t i : F)
        for (int d = 0; d < 2; ++d) {
            mn[d] = std::min(mn[d], double(V[3 * size_t(i) + d]));
            mx[d] = std::max(mx[d], double(V[3 * size_t(i) + d]));
        }
    double cell = p.cell_m;
    if (!(cell > 0)) {
        std::vector<float> len(3 * nf);
        for (size_t i = 0; i < 3 * nf; ++i) {
            const float* a = &V[3 * size_t(F[i])];
            const float* b = &V[3 * size_t(F[i - i % 3 + (i % 3 + 1) % 3])];
            len[i] = static_cast<float>(std::sqrt(double(b[0] - a[0]) * (b[0] - a[0]) + double(b[1] - a[1]) * (b[1] - a[1]) +
                                                  double(b[2] - a[2]) * (b[2] - a[2])));
        }
        std::nth_element(len.begin(), len.begin() + len.size() / 2, len.end());
        cell = 2.0 * len[len.size() / 2];
        if (!(cell > 0)) cell = 1e-3;
    }
    const int pad = std::max(0, p.close_cells) + 2;
    int nx = 0, ny = 0;
    auto dims = [&]() {
        nx = static_cast<int>(std::floor((mx[0] - mn[0]) / cell)) + 2 + 2 * pad;
        ny = static_cast<int>(std::floor((mx[1] - mn[1]) / cell)) + 2 + 2 * pad;
    };
    dims();
    while (static_cast<size_t>(nx) * static_cast<size_t>(ny) > std::max<size_t>(p.max_nodes, 64)) {
        cell *= 1.25;
        dims();
    }
    const double x0 = mn[0] - pad * cell, y0 = mn[1] - pad * cell;
    const size_t nn = static_cast<size_t>(nx) * ny;
    std::vector<double> H(nn, -inf);
    // top: highest surface point over each node (triangles seen edge-on from above add nothing)
    for (size_t t = 0; t < nf; ++t) {
        const float* A = &V[3 * size_t(F[3 * t])];
        const float* Bv = &V[3 * size_t(F[3 * t + 1])];
        const float* Cv = &V[3 * size_t(F[3 * t + 2])];
        const double ax = A[0], ay = A[1], bx = Bv[0], by = Bv[1], cx = Cv[0], cy = Cv[1];
        const double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (!(std::fabs(area) > 0)) continue;
        const int i0 = std::max(0, static_cast<int>(std::ceil((std::min({ax, bx, cx}) - x0) / cell)));
        const int i1 = std::min(nx - 1, static_cast<int>(std::floor((std::max({ax, bx, cx}) - x0) / cell)));
        const int j0 = std::max(0, static_cast<int>(std::ceil((std::min({ay, by, cy}) - y0) / cell)));
        const int j1 = std::min(ny - 1, static_cast<int>(std::floor((std::max({ay, by, cy}) - y0) / cell)));
        for (int j = j0; j <= j1; ++j)
            for (int i = i0; i <= i1; ++i) {
                const double X = x0 + i * cell, Y = y0 + j * cell;
                const double w0 = ((bx - X) * (cy - Y) - (by - Y) * (cx - X)) / area;
                const double w1 = ((cx - X) * (ay - Y) - (cy - Y) * (ax - X)) / area;
                const double w2 = 1.0 - w0 - w1;
                if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
                double& h = H[size_t(j) * nx + i];
                h = std::max(h, w0 * A[2] + w1 * Bv[2] + w2 * Cv[2]);
            }
    }
    const int ncx = nx - 1, ncy = ny - 1;
    const size_t nc = static_cast<size_t>(ncx) * ncy;
    auto node = [&](int i, int j) { return size_t(j) * nx + i; };
    std::vector<uint8_t> O(nc, 0);
    size_t observed_nodes = 0;
    for (size_t n = 0; n < nn; ++n) observed_nodes += H[n] > -inf;
    for (int j = 0; j < ncy; ++j)
        for (int i = 0; i < ncx; ++i)
            O[size_t(j) * ncx + i] = H[node(i, j)] > -inf || H[node(i + 1, j)] > -inf || H[node(i, j + 1)] > -inf ||
                                     H[node(i + 1, j + 1)] > -inf;
    const size_t observed_cells = static_cast<size_t>(std::count(O.begin(), O.end(), uint8_t(1)));
    // closing (4-neighbour dilations, then as many erosions); the padding keeps it away from the grid edge
    auto morph = [&](bool dilate) {
        std::vector<uint8_t> N = O;
        for (int j = 1; j < ncy - 1; ++j)
            for (int i = 1; i < ncx - 1; ++i) {
                const size_t c = size_t(j) * ncx + i;
                const int nb = O[c - 1] + O[c + 1] + O[c - ncx] + O[c + ncx];
                if (dilate && !O[c] && nb > 0) N[c] = 1;
                if (!dilate && O[c] && nb < 4) N[c] = 0;
            }
        O.swap(N);
    };
    for (int r = 0; r < p.close_cells; ++r) morph(true);
    for (int r = 0; r < p.close_cells; ++r) morph(false);
    // interior holes of the footprint: empty cells not reachable from the grid edge
    std::vector<int> queue;
    {
        std::vector<uint8_t> out(nc, 0);
        for (int j = 0; j < ncy; ++j)
            for (int i = 0; i < ncx; ++i)
                if ((i == 0 || j == 0 || i == ncx - 1 || j == ncy - 1) && !O[size_t(j) * ncx + i]) {
                    out[size_t(j) * ncx + i] = 1;
                    queue.push_back(j * ncx + i);
                }
        for (size_t q = 0; q < queue.size(); ++q) {
            const int c = queue[q], i = c % ncx, j = c / ncx;
            const int nb[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
            for (const auto& b : nb) {
                if (b[0] < 0 || b[1] < 0 || b[0] >= ncx || b[1] >= ncy) continue;
                const size_t k = size_t(b[1]) * ncx + b[0];
                if (!O[k] && !out[k]) {
                    out[k] = 1;
                    queue.push_back(static_cast<int>(k));
                }
            }
        }
        for (size_t c = 0; c < nc; ++c)
            if (!out[c]) O[c] = 1;
    }
    // largest 4-connected region (ties: the first in raster order)
    size_t islands_dropped = 0;
    {
        std::vector<int> lab(nc, -1);
        int best = -1, nlab = 0;
        size_t best_n = 0;
        for (size_t s = 0; s < nc; ++s) {
            if (!O[s] || lab[s] >= 0) continue;
            queue.assign(1, static_cast<int>(s));
            lab[s] = nlab;
            for (size_t q = 0; q < queue.size(); ++q) {
                const int c = queue[q], i = c % ncx, j = c / ncx;
                const int nb[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
                for (const auto& b : nb) {
                    if (b[0] < 0 || b[1] < 0 || b[0] >= ncx || b[1] >= ncy) continue;
                    const size_t k = size_t(b[1]) * ncx + b[0];
                    if (O[k] && lab[k] < 0) {
                        lab[k] = nlab;
                        queue.push_back(static_cast<int>(k));
                    }
                }
            }
            if (queue.size() > best_n) best_n = queue.size(), best = nlab;
            ++nlab;
        }
        for (size_t c = 0; c < nc; ++c)
            if (O[c] && lab[c] != best) O[c] = 0, ++islands_dropped;
    }
    // cells meeting only at a corner would pinch the solid there (a non-manifold vertex): join them
    size_t corner_fixes = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (int j = 1; j < ncy; ++j)
            for (int i = 1; i < ncx; ++i) {
                const size_t a = size_t(j - 1) * ncx + i - 1, b = a + 1, c = a + ncx, d = c + 1;
                if (O[a] && O[d] && !O[b] && !O[c]) {
                    O[b] = O[c] = 1;
                } else if (O[b] && O[c] && !O[a] && !O[d]) {
                    O[a] = O[d] = 1;
                } else {
                    continue;
                }
                ++corner_fixes;
                changed = true;
            }
    }
    std::vector<uint8_t> need(nn, 0);
    size_t footprint = 0;
    for (int j = 0; j < ncy; ++j)
        for (int i = 0; i < ncx; ++i)
            if (O[size_t(j) * ncx + i]) {
                ++footprint;
                need[node(i, j)] = need[node(i + 1, j)] = need[node(i, j + 1)] = need[node(i + 1, j + 1)] = 1;
            }
    if (!footprint) return false;
    // unobserved nodes: nearest-observed initial values (breadth first), then harmonic (Laplace) relaxation with the
    // observed nodes fixed and zero-flux at the footprint edge
    std::vector<uint8_t> known(nn, 0), have(nn, 0);
    queue.clear();
    for (size_t n = 0; n < nn; ++n)
        if (H[n] > -inf) {
            known[n] = have[n] = 1;
            queue.push_back(static_cast<int>(n));
        }
    for (size_t q = 0; q < queue.size(); ++q) {
        const int n = queue[q], i = n % nx, j = n / nx;
        const int nb[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
        for (const auto& b : nb) {
            if (b[0] < 0 || b[1] < 0 || b[0] >= nx || b[1] >= ny) continue;
            const size_t k = node(b[0], b[1]);
            if (!have[k]) {
                have[k] = 1;
                H[k] = H[n];
                queue.push_back(static_cast<int>(k));
            }
        }
    }
    std::vector<int> U;
    for (size_t n = 0; n < nn; ++n)
        if (need[n] && !known[n]) U.push_back(static_cast<int>(n));
    for (int it = 0; it < p.smooth_iters && !U.empty(); ++it)
        for (int n : U) {
            const int i = n % nx, j = n / nx;
            double sum = 0;
            int cnt = 0;
            const int nb[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
            for (const auto& b : nb) {
                if (b[0] < 0 || b[1] < 0 || b[0] >= nx || b[1] >= ny) continue;
                const size_t k = node(b[0], b[1]);
                if (need[k] || known[k]) sum += H[k], ++cnt;
            }
            if (cnt) H[size_t(n)] = sum / cnt;
        }
    double zmin = inf, zmax = -inf;
    for (size_t n = 0; n < nn; ++n)
        if (need[n]) zmin = std::min(zmin, H[n]), zmax = std::max(zmax, H[n]);
    const double base = std::max(p.base_m, 1e-4);
    const double zb = zmin - base;
    std::vector<int32_t> T(nn, -1), Bt(nn, -1);
    int32_t nvtx = 0;
    for (int pass = 0; pass < 2; ++pass)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const size_t n = node(i, j);
                if (!need[n]) continue;
                (pass ? Bt : T)[n] = nvtx++;
                solid->vertices.insert(solid->vertices.end(), {static_cast<float>(x0 + i * cell),
                                                               static_cast<float>(y0 + j * cell),
                                                               static_cast<float>(pass ? zb : H[n])});
            }
    std::vector<int32_t>& S = solid->faces;
    auto wall = [&](size_t a, size_t b) {  // the top traverses a -> b along this border edge
        S.insert(S.end(), {T[b], T[a], Bt[a], T[b], Bt[a], Bt[b]});
    };
    auto filled = [&](int i, int j) { return i >= 0 && j >= 0 && i < ncx && j < ncy && O[size_t(j) * ncx + i]; };
    for (int j = 0; j < ncy; ++j)
        for (int i = 0; i < ncx; ++i) {
            if (!O[size_t(j) * ncx + i]) continue;
            const size_t n00 = node(i, j), n10 = n00 + 1, n01 = n00 + nx, n11 = n01 + 1;
            S.insert(S.end(), {T[n00], T[n10], T[n11], T[n00], T[n11], T[n01]});        // top, normal +z
            S.insert(S.end(), {Bt[n00], Bt[n11], Bt[n10], Bt[n00], Bt[n01], Bt[n11]});  // bottom, normal -z
            if (!filled(i, j - 1)) wall(n00, n10);
            if (!filled(i + 1, j)) wall(n10, n11);
            if (!filled(i, j + 1)) wall(n11, n01);
            if (!filled(i - 1, j)) wall(n01, n00);
        }
    if (info_json)
        *info_json = "{\"cell_m\": " + json_num(cell) + ", \"base_m\": " + json_num(base) + ", \"grid\": [" +
                     std::to_string(nx) + ", " + std::to_string(ny) + "], \"observed_nodes\": " +
                     std::to_string(observed_nodes) + ", \"filled_nodes\": " + std::to_string(U.size()) +
                     ", \"observed_cells\": " + std::to_string(observed_cells) + ", \"footprint_cells\": " +
                     std::to_string(footprint) + ", \"islands_dropped_cells\": " + std::to_string(islands_dropped) +
                     ", \"corner_fixes\": " + std::to_string(corner_fixes) + ", \"z_base_m\": " + json_num(zb) +
                     ", \"height_m\": " + json_num(zmax - zb) + ", \"footprint_m\": [" + json_num(mx[0] - mn[0]) +
                     ", " + json_num(mx[1] - mn[1]) + "]}";
    return true;
}

}  // namespace holoscan_core
