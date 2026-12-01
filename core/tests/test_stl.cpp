// Binary STL export (write_stl) of a closed sphere against its PLY (write_ply_mesh / read_ply_mesh).
// Oracle: 84 + 50 n bytes, header kStlHeader and not "solid", facet count = PLY face count, zero attribute words,
// unit outward normals, vertices = PLY vertices x 1000 (millimetres) exactly; a zero-area facet gets a zero normal;
// an empty mesh gives an 84-byte file.
// --metres compares the vertices against the PLY in metres (negative control: must fail).
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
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

std::vector<unsigned char> slurp(const std::string& path) {
    std::vector<unsigned char> b;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        unsigned char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
        std::fclose(f);
    }
    return b;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 && argv[1][0] != '-' ? argv[1] : ".";
    const double scale = check::has_flag(argc, argv, "--metres") ? 1.0 : 1000.0;
    const double c0[3] = {0.1, -0.2, 0.3}, r = 0.05;
    Mesh sph = sphere(r, 16, 32, c0);
    sph.faces.insert(sph.faces.end(), {1, 1, 2});  // a zero-area facet (repeated vertex) at the end
    const std::string ply = dir + "/stl_sphere.ply", stl = dir + "/stl_sphere.stl";
    CHECK(write_ply_mesh(ply.c_str(), sph));
    CHECK(write_stl(stl, sph));
    Mesh back;
    CHECK(read_ply_mesh(ply.c_str(), &back));
    CHECK(back.vertices == sph.vertices && back.faces == sph.faces);
    const std::vector<unsigned char> b = slurp(stl);
    const size_t nf = back.faces.size() / 3;
    CHECK(b.size() == 84 + 50 * nf);
    if (b.size() == 84 + 50 * nf) {
        CHECK(std::memcmp(b.data(), "solid", 5) != 0);
        CHECK(std::memcmp(b.data(), kStlHeader, std::strlen(kStlHeader)) == 0);
        for (size_t i = std::strlen(kStlHeader); i < 80; ++i) CHECK(b[i] == ' ');
        uint32_t count;
        std::memcpy(&count, &b[80], 4);
        CHECK(count == nf);
        double worst_unit = 0, worst_mm = 0;
        size_t inward = 0;
        for (size_t t = 0; t < nf; ++t) {
            float rec[12];
            uint16_t attr;
            std::memcpy(rec, &b[84 + 50 * t], 48);
            std::memcpy(&attr, &b[84 + 50 * t + 48], 2);
            CHECK(attr == 0);
            for (int k = 0; k < 3; ++k)
                for (int d = 0; d < 3; ++d) {
                    const float want = static_cast<float>(scale * double(back.vertices[3 * size_t(back.faces[3 * t + k]) + d]));
                    worst_mm = std::max(worst_mm, std::fabs(double(rec[3 + 3 * k + d]) - want));
                }
            if (t + 1 == nf) {  // the zero-area facet
                CHECK(rec[0] == 0 && rec[1] == 0 && rec[2] == 0);
                continue;
            }
            const double n = std::sqrt(double(rec[0]) * rec[0] + double(rec[1]) * rec[1] + double(rec[2]) * rec[2]);
            worst_unit = std::max(worst_unit, std::fabs(n - 1.0));
            double out = 0;
            for (int d = 0; d < 3; ++d) {
                const double cen = (double(rec[3 + d]) + rec[6 + d] + rec[9 + d]) / 3.0;
                out += rec[d] * (cen - 1000.0 * c0[d]);
            }
            inward += out <= 0;
        }
        std::printf("  stl: %zu facets, max | |n| - 1 | %.2e, max vertex error %.2e mm, inward normals %zu\n", nf,
                    worst_unit, worst_mm, inward);
        CHECK(worst_unit < 1e-6);
        CHECK(worst_mm == 0.0);
        CHECK(inward == 0);
    }
    Mesh empty;
    const std::string e = dir + "/stl_empty.stl";
    CHECK(write_stl(e, empty));
    const std::vector<unsigned char> eb = slurp(e);
    CHECK(eb.size() == 84 && eb[80] == 0 && eb[81] == 0 && eb[82] == 0 && eb[83] == 0);
    return check::finish("test_stl");
}
