// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstring>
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
