// holoscan_mesh_print: printable STL from a reconstruction's mesh.ply (the same steps as holoscan_recon --printable),
// for meshes already exported, e.g. pulled from the phone.
// usage: holoscan_mesh_print <mesh.ply> <out.stl> [--raw | --surface] [--cell-mm MM] [--base-mm 3] [--hole-edges 60]
//                            [--min-faces 100] [--min-frac 0.002]
// Default: cleanup, then the closed height-field solid on a flat base. --surface writes the cleaned open surface
// instead, --raw the input mesh unchanged (what the reconstruction writes as mesh.stl). Prints the topology checks
// as JSON on stdout. Coordinates: metres in, millimetres out, z up.
// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "holoscan_core/mesh_print.hpp"
#include "holoscan_core/recon.hpp"

using namespace holoscan_core;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: holoscan_mesh_print <mesh.ply> <out.stl> [--raw | --surface] [--cell-mm MM] [--base-mm 3] "
                             "[--hole-edges 60] [--min-faces 100] [--min-frac 0.002]\n");
        return 2;
    }
    CleanParams cp;
    PlinthParams pp;
    bool surface = false, raw_only = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        const bool val = i + 1 < argc;
        if (a == "--surface") surface = true;
        else if (a == "--raw") raw_only = true;
        else if (a == "--cell-mm" && val) pp.cell_m = std::atof(argv[++i]) / 1000.0;
        else if (a == "--base-mm" && val) pp.base_m = std::atof(argv[++i]) / 1000.0;
        else if (a == "--hole-edges" && val) cp.max_hole_edges = std::atoi(argv[++i]);
        else if (a == "--min-faces" && val) cp.min_component_faces = static_cast<size_t>(std::atol(argv[++i]));
        else if (a == "--min-frac" && val) cp.min_component_frac = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    Mesh m;
    std::string err;
    if (!read_ply_mesh(argv[1], &m, &err)) {
        std::fprintf(stderr, "%s: %s\n", argv[1], err.c_str());
        return 1;
    }
    const MeshCheck raw = check_mesh(m);
    if (raw_only) {
        if (!write_stl(argv[2], m)) {
            std::fprintf(stderr, "cannot write %s\n", argv[2]);
            return 1;
        }
        std::printf("{\"surface\": %s}\n", mesh_check_json(raw).c_str());
        return 0;
    }
    const CleanStats cs = clean_mesh(&m, cp);
    const MeshCheck cc = check_mesh(m);
    std::string pinfo = "null", solid_json = "null";
    const Mesh* out = &m;
    Mesh solid;
    if (!surface) {
        if (!solid_plinth(m, pp, &solid, &pinfo)) {
            std::fprintf(stderr, "empty mesh: no solid\n");
            return 1;
        }
        solid_json = mesh_check_json(check_mesh(solid));
        out = &solid;
    }
    if (!write_stl(argv[2], *out)) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("{\"surface\": %s,\n \"clean\": %s,\n \"cleaned_surface\": %s,\n \"plinth\": %s,\n \"solid\": %s,\n"
                " \"seconds\": %.3f}\n",
                mesh_check_json(raw).c_str(), clean_stats_json(cs).c_str(), mesh_check_json(cc).c_str(), pinfo.c_str(),
                solid_json.c_str(), s);
    return 0;
}
