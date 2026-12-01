// Mesh exports and printable meshes.
// Oracles: (1) binary STL of a closed sphere: 84 + 50 n bytes, header not "solid", facet count = PLY face count,
// unit outward normals, vertices = PLY vertices x 1000 (mm); (2) the sphere checks closed, 2-manifold, one shell,
// Euler 2, enclosed volume within 3 % of 4/3 pi r^3; (3) cleanup of the sphere with its polar cap removed and two
// floating fragments added drops both fragments, closes the cap hole and gives a closed manifold again, and a hole
// longer than max_hole_edges stays open; (4) the plinth of an open height-field disc with two interior holes is
// closed, 2-manifold, one shell of genus 0, outward-oriented, keeps the observed heights, has a flat bottom
// base_m under the lowest top point and a volume between the inner and outer footprint bounds.
// --drop-face removes one face of the solid before the checks (negative control: must fail).
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "holoscan_core/mesh_print.hpp"
#include "holoscan_core/recon.hpp"

using namespace holoscan_core;

namespace {

const double kPi = 3.14159265358979323846;

Mesh sphere(double r, int nlat, int nlon, const double c[3]) {
    Mesh m;
    auto add = [&](double x, double y, double z) {
        m.vertices.insert(m.vertices.end(), {float(c[0] + x), float(c[1] + y), float(c[2] + z)});
    };
    add(0, 0, r);
    for (int k = 1; k < nlat; ++k)
        for (int j = 0; j < nlon; ++j) {
            const double th = kPi * k / nlat, ph = 2 * kPi * j / nlon;
            add(r * std::sin(th) * std::cos(ph), r * std::sin(th) * std::sin(ph), r * std::cos(th));
        }
    add(0, 0, -r);
    const int S = 1 + (nlat - 1) * nlon;
    auto ring = [&](int k, int j) { return 1 + (k - 1) * nlon + (j % nlon); };
    for (int j = 0; j < nlon; ++j) m.faces.insert(m.faces.end(), {0, ring(1, j), ring(1, j + 1)});
    for (int k = 1; k < nlat - 1; ++k)
        for (int j = 0; j < nlon; ++j) {
            const int a = ring(k, j), b = ring(k, j + 1), cc = ring(k + 1, j), d = ring(k + 1, j + 1);
            m.faces.insert(m.faces.end(), {a, cc, d, a, d, b});
        }
    for (int j = 0; j < nlon; ++j) m.faces.insert(m.faces.end(), {S, ring(nlat - 1, j + 1), ring(nlat - 1, j)});
    return m;
}

double height(double x, double y) {
    return 0.01 + 0.004 * x / 0.1 + 0.003 * std::exp(-((x - 0.06) * (x - 0.06) + (y - 0.045) * (y - 0.045)) / 2e-4);
}

bool in_disc(double x, double y, double cx, double cy, double r) {
    return (x - cx) * (x - cx) + (y - cy) * (y - cy) < r * r;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 && argv[1][0] != '-' ? argv[1] : ".";
    const bool drop_face = check::has_flag(argc, argv, "--drop-face");

    // ---- (1) binary STL vs PLY
    const double c0[3] = {0.1, -0.2, 0.3}, r = 0.05;
    const Mesh sph = sphere(r, 16, 32, c0);
    const std::string ply = dir + "/mesh_print_sphere.ply", stl = dir + "/mesh_print_sphere.stl";
    CHECK(write_ply_mesh(ply.c_str(), sph));
    CHECK(write_stl(stl, sph));
    Mesh back;
    CHECK(read_ply_mesh(ply.c_str(), &back));
    CHECK(back.vertices == sph.vertices && back.faces == sph.faces);
    std::vector<unsigned char> b;
    if (FILE* f = std::fopen(stl.c_str(), "rb")) {
        unsigned char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
        std::fclose(f);
    }
    const size_t nf = sph.faces.size() / 3;
    CHECK(b.size() == 84 + 50 * nf);
    if (b.size() == 84 + 50 * nf) {
        CHECK(std::memcmp(b.data(), "solid", 5) != 0);
        CHECK(std::memcmp(b.data(), kStlHeader, std::strlen(kStlHeader)) == 0);
        uint32_t count;
        std::memcpy(&count, &b[80], 4);
        CHECK(count == back.faces.size() / 3);
        double worst_unit = 0, worst_mm = 0;
        size_t inward = 0;
        for (size_t t = 0; t < nf; ++t) {
            float rec[12];
            uint16_t attr;
            std::memcpy(rec, &b[84 + 50 * t], 48);
            std::memcpy(&attr, &b[84 + 50 * t + 48], 2);
            CHECK(attr == 0);
            const double n = std::sqrt(double(rec[0]) * rec[0] + double(rec[1]) * rec[1] + double(rec[2]) * rec[2]);
            worst_unit = std::max(worst_unit, std::fabs(n - 1.0));
            double cen[3] = {0, 0, 0};
            for (int k = 0; k < 3; ++k)
                for (int d = 0; d < 3; ++d) {
                    const float want = static_cast<float>(1000.0 * double(sph.vertices[3 * size_t(sph.faces[3 * t + k]) + d]));
                    worst_mm = std::max(worst_mm, std::fabs(double(rec[3 + 3 * k + d]) - want));
                    cen[d] += rec[3 + 3 * k + d] / 3.0;
                }
            double out = 0;
            for (int d = 0; d < 3; ++d) out += rec[d] * (cen[d] - 1000.0 * c0[d]);
            inward += out <= 0;
        }
        std::printf("  stl: %zu facets, max | |n| - 1 | %.2e, max vertex error %.2e mm, inward normals %zu\n", nf,
                    worst_unit, worst_mm, inward);
        CHECK(worst_unit < 1e-6);
        CHECK(worst_mm == 0.0);
        CHECK(inward == 0);
    }
    Mesh empty;
    CHECK(write_stl(dir + "/mesh_print_empty.stl", empty));

    // ---- (2) checks on the closed sphere
    const MeshCheck cs = check_mesh(sph);
    const double vol = 4.0 / 3.0 * kPi * r * r * r;
    std::printf("  sphere: %s\n", mesh_check_json(cs).c_str());
    CHECK(cs.watertight() && cs.manifold() && cs.components == 1 && cs.euler == 2 && cs.degenerate_faces == 0);
    CHECK(std::fabs(cs.volume - vol) < 0.03 * vol);

    // ---- (3) cleanup: polar cap removed (a 32-edge hole), a floating tetrahedron and a lone triangle added
    Mesh holed = sph;
    holed.faces.erase(holed.faces.begin(), holed.faces.begin() + 3 * 32);
    const int32_t base = static_cast<int32_t>(holed.vertices.size() / 3);
    const float tet[4][3] = {{1, 1, 1}, {1.01f, 1, 1}, {1, 1.01f, 1}, {1, 1, 1.01f}};
    for (const auto& p : tet) holed.vertices.insert(holed.vertices.end(), {p[0], p[1], p[2]});
    holed.vertices.insert(holed.vertices.end(), {2, 2, 2, 2.01f, 2, 2, 2, 2.01f, 2});
    holed.faces.insert(holed.faces.end(), {base, base + 2, base + 1, base, base + 1, base + 3, base, base + 3,
                                           base + 2, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6});
    const MeshCheck ch = check_mesh(holed);
    CHECK(ch.boundary_edges == 32 + 3 && ch.components == 3);
    Mesh fixed = holed;
    const CleanStats st = clean_mesh(&fixed);
    const MeshCheck cf = check_mesh(fixed);
    std::printf("  clean: %s -> %s\n", clean_stats_json(st).c_str(), mesh_check_json(cf).c_str());
    CHECK(st.components_dropped == 2 && st.faces_dropped == 5 && st.holes_filled == 1 && st.loops_left == 0);
    CHECK(cf.watertight() && cf.manifold() && cf.components == 1 && cf.euler == 2);
    CleanParams small;
    small.max_hole_edges = 31;
    Mesh open = holed;
    const CleanStats so = clean_mesh(&open, small);
    const MeshCheck co = check_mesh(open);
    CHECK(so.holes_filled == 0 && so.loops_left == 1 && co.boundary_edges == 32);

    // ---- (4) plinth of an open height-field disc (1 mm grid, radius 45 mm) with two holes
    Mesh hf;
    const int N = 100;
    const double h = 0.001;
    for (int j = 0; j <= N; ++j)
        for (int i = 0; i <= N; ++i)
            hf.vertices.insert(hf.vertices.end(), {float(i * h), float(j * h), float(height(i * h, j * h))});
    auto vid = [&](int i, int j) { return static_cast<int32_t>(j * (N + 1) + i); };
    const double R = 0.045;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            const double x = (i + 0.5) * h, y = (j + 0.5) * h;
            if (!in_disc(x, y, 0.05, 0.05, R) || in_disc(x, y, 0.04, 0.05, 0.006) || in_disc(x, y, 0.065, 0.06, 0.004))
                continue;
            hf.faces.insert(hf.faces.end(), {vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j), vid(i + 1, j + 1),
                                             vid(i, j + 1)});
        }
    PlinthParams pp;
    pp.cell_m = h;
    Mesh solid;
    std::string info;
    CHECK(solid_plinth(hf, pp, &solid, &info));
    std::printf("  plinth: %s\n", info.c_str());
    Mesh solid2;
    std::string info2;
    solid_plinth(hf, pp, &solid2, &info2);
    CHECK(solid2.vertices == solid.vertices && solid2.faces == solid.faces && info2 == info);  // deterministic
    if (drop_face && !solid.faces.empty()) solid.faces.resize(solid.faces.size() - 3);
    const MeshCheck sc = check_mesh(solid);
    std::printf("  solid: %s\n", mesh_check_json(sc).c_str());
    CHECK(sc.watertight() && sc.manifold() && sc.components == 1 && sc.euler == 2 && sc.degenerate_faces == 0);
    double zmin_top = 1e9, zb = 1e9, worst = 0, zmax_top = -1e9;
    size_t checked = 0;
    const size_t nvs = solid.vertices.size() / 3;
    for (size_t v = 0; v < nvs; ++v) zb = std::min(zb, double(solid.vertices[3 * v + 2]));
    for (size_t v = 0; v < nvs; ++v) {
        const double x = solid.vertices[3 * v], y = solid.vertices[3 * v + 1], z = solid.vertices[3 * v + 2];
        if (z == zb) continue;  // bottom
        zmin_top = std::min(zmin_top, z);
        zmax_top = std::max(zmax_top, z);
        if (in_disc(x, y, 0.05, 0.05, R - 0.002) && !in_disc(x, y, 0.04, 0.05, 0.008) &&
            !in_disc(x, y, 0.065, 0.06, 0.006)) {
            worst = std::max(worst, std::fabs(z - height(x, y)));
            ++checked;
        }
    }
    std::printf("  top: %zu observed nodes checked, max height error %.2e m; base %.4f m\n", checked, worst,
                zmin_top - zb);
    CHECK(checked > 4000 && worst < 1e-6);
    CHECK(std::fabs(zmin_top - zb - pp.base_m) < 1e-6);
    const double a_in = kPi * (R - 2 * h) * (R - 2 * h), a_out = kPi * (R + 2 * h) * (R + 2 * h);
    CHECK(sc.volume > a_in * (zmin_top - zb) && sc.volume < a_out * (zmax_top - zb));
    return check::finish("test_mesh_print");
}
