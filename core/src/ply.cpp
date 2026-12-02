// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "holoscan_core/dense.hpp"

namespace holoscan_core {
namespace {

// Vertex records: float x, y, z then, with colour, uchar red, green, blue (15 bytes, packed).
bool write_vertices(FILE* f, const float* xyz, const uint8_t* rgb, size_t n) {
    if (!rgb) return std::fwrite(xyz, sizeof(float), 3 * n, f) == 3 * n;
    std::vector<unsigned char> buf;
    const size_t chunk = 65536;
    for (size_t s = 0; s < n; s += chunk) {
        const size_t e = s + chunk < n ? s + chunk : n;
        buf.resize((e - s) * 15);
        for (size_t i = s; i < e; ++i) {
            unsigned char* o = &buf[(i - s) * 15];
            std::memcpy(o, xyz + 3 * i, 12);
            std::memcpy(o + 12, rgb + 3 * i, 3);
        }
        if (std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) return false;
    }
    return true;
}

const char* kColourProps = "property uchar red\nproperty uchar green\nproperty uchar blue\n";

}  // namespace

bool read_ply_mesh(const char* path, Mesh* m, std::string* error) {
    auto fail = [&](const std::string& e) {
        if (error) *error = e;
        return false;
    };
    FILE* f = std::fopen(path, "rb");
    if (!f) return fail("cannot open");
    std::string head;
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
        head += line;
        if (std::strncmp(line, "end_header", 10) == 0) break;
        if (head.size() > 65536) break;
    }
    std::istringstream hs(head);
    std::string ln, element;
    size_t nv = 0, nf = 0;
    int vprops = 0;
    bool fmt_ok = false, face_ok = false, xyz_float = true;
    while (std::getline(hs, ln)) {
        std::istringstream ls(ln);
        std::string w;
        ls >> w;
        if (w == "format") {
            std::string kind;
            ls >> kind;
            fmt_ok = kind == "binary_little_endian";
        } else if (w == "element") {
            ls >> element;
            if (element == "vertex") ls >> nv;
            else if (element == "face") ls >> nf;
        } else if (w == "property" && element == "vertex") {
            std::string type;
            ls >> type;
            xyz_float = xyz_float && type == "float";
            ++vprops;
        } else if (w == "property" && element == "face") {
            std::string list, ct, it;
            ls >> list >> ct >> it;
            face_ok = list == "list" && (ct == "uchar" || ct == "uint8") && (it == "int" || it == "uint" || it == "int32");
        }
    }
    if (!fmt_ok || vprops != 3 || !xyz_float || (nf && !face_ok)) {
        std::fclose(f);
        return fail("not a binary little-endian PLY with float x y z and uchar/int faces");
    }
    m->vertices.assign(3 * nv, 0.f);
    m->faces.clear();
    m->faces.reserve(3 * nf);
    bool ok = std::fread(m->vertices.data(), 4, 3 * nv, f) == 3 * nv;
    for (size_t i = 0; i < nf && ok; ++i) {
        unsigned char k = 0;
        int32_t idx[3];
        ok = std::fread(&k, 1, 1, f) == 1 && k == 3 && std::fread(idx, 4, 3, f) == 3;
        for (int d = 0; d < 3 && ok; ++d) {
            ok = idx[d] >= 0 && static_cast<size_t>(idx[d]) < nv;
            m->faces.push_back(idx[d]);
        }
    }
    std::fclose(f);
    return ok ? true : fail("truncated or not triangles");
}

bool write_ply_mesh(const char* path, const Mesh& m) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    const size_t nv = m.vertices.size() / 3, nf = m.faces.size() / 3;
    const uint8_t* rgb = m.colors.size() == 3 * nv && nv ? m.colors.data() : nullptr;
    std::fprintf(f,
                 "ply\nformat binary_little_endian 1.0\ncomment holoscan-core\nelement vertex %zu\n"
                 "property float x\nproperty float y\nproperty float z\n%selement face %zu\n"
                 "property list uchar int vertex_indices\nend_header\n",
                 nv, rgb ? kColourProps : "", nf);
    bool ok = write_vertices(f, m.vertices.data(), rgb, nv);
    for (size_t i = 0; i < nf && ok; ++i) {
        const unsigned char three = 3;
        ok = std::fwrite(&three, 1, 1, f) == 1 && std::fwrite(&m.faces[3 * i], sizeof(int32_t), 3, f) == 3;
    }
    return std::fclose(f) == 0 && ok;
}

bool write_ply_points(const char* path, const float* xyz, size_t n, const uint8_t* rgb) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    std::fprintf(f,
                 "ply\nformat binary_little_endian 1.0\ncomment holoscan-core\nelement vertex %zu\n"
                 "property float x\nproperty float y\nproperty float z\n%send_header\n",
                 n, rgb ? kColourProps : "");
    const bool ok = write_vertices(f, xyz, rgb, n);
    return std::fclose(f) == 0 && ok;
}

}  // namespace holoscan_core
