// stl_from_ply <mesh.ply> <out.stl>: writes the mesh of a binary PLY (write_ply_mesh layout) with the core's
// write_stl. Test helper for python/tests/test_stl_export.py, which checks that C++ and Python give the same bytes.
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <string>

#include "holoscan_core/recon.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: stl_from_ply <mesh.ply> <out.stl>\n");
        return 2;
    }
    holoscan_core::Mesh m;
    std::string err;
    if (!holoscan_core::read_ply_mesh(argv[1], &m, &err)) {
        std::fprintf(stderr, "%s: %s\n", argv[1], err.c_str());
        return 1;
    }
    return holoscan_core::write_stl(argv[2], m) ? 0 : 1;
}
