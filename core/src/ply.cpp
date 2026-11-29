// SPDX-License-Identifier: Apache-2.0
#include <cstdio>

#include "holoscan_core/dense.hpp"

namespace holoscan_core {

bool write_ply_mesh(const char* path, const Mesh& m) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    const size_t nv = m.vertices.size() / 3, nf = m.faces.size() / 3;
    std::fprintf(f,
                 "ply\nformat binary_little_endian 1.0\ncomment holoscan-core\nelement vertex %zu\n"
                 "property float x\nproperty float y\nproperty float z\nelement face %zu\n"
                 "property list uchar int vertex_indices\nend_header\n",
                 nv, nf);
    bool ok = std::fwrite(m.vertices.data(), sizeof(float), m.vertices.size(), f) == m.vertices.size();
    for (size_t i = 0; i < nf && ok; ++i) {
        const unsigned char three = 3;
        ok = std::fwrite(&three, 1, 1, f) == 1 && std::fwrite(&m.faces[3 * i], sizeof(int32_t), 3, f) == 3;
    }
    return std::fclose(f) == 0 && ok;
}

bool write_ply_points(const char* path, const float* xyz, size_t n) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    std::fprintf(f,
                 "ply\nformat binary_little_endian 1.0\ncomment holoscan-core\nelement vertex %zu\n"
                 "property float x\nproperty float y\nproperty float z\nend_header\n",
                 n);
    const bool ok = std::fwrite(xyz, sizeof(float), 3 * n, f) == 3 * n;
    return std::fclose(f) == 0 && ok;
}

}  // namespace holoscan_core
