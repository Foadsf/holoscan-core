// holoscan-core: printable meshes. Topology checks (boundary, non-manifold and misoriented edges, non-manifold
// vertices, components, Euler characteristic, enclosed volume), a cleanup of the open TSDF surface (degenerate faces,
// small disconnected components, small holes) and a closed solid for 3D printing: the gravity-up height field of the
// cleaned surface over its footprint, on a flat base ("plinth"), closed and 2-manifold by construction.
// All of it is sequential and deterministic (no dependence on thread count).
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <string>

#include "holoscan_core/dense.hpp"

namespace holoscan_core {

struct MeshCheck {
    size_t vertices = 0;              // referenced by at least one face
    size_t faces = 0;
    size_t edges = 0;
    size_t boundary_edges = 0;        // used by one face
    size_t nonmanifold_edges = 0;     // used by three or more faces
    size_t misoriented_edges = 0;     // two faces traverse it in the same direction
    size_t nonmanifold_vertices = 0;  // the faces around the vertex form more than one fan
    size_t degenerate_faces = 0;      // repeated vertex index or zero area
    size_t components = 0;            // edge-connected
    long long euler = 0;              // V - E + F (2 per sphere-like closed shell)
    double volume = 0;                // signed enclosed volume (m^3 for a mesh in metres); meaningful when closed
    // closed and consistently oriented: every edge has exactly two faces that traverse it in opposite directions
    bool watertight() const {
        return faces > 0 && boundary_edges == 0 && nonmanifold_edges == 0 && misoriented_edges == 0;
    }
    bool manifold() const { return nonmanifold_edges == 0 && nonmanifold_vertices == 0; }
};

MeshCheck check_mesh(const Mesh& m);
std::string mesh_check_json(const MeshCheck& c);

struct CleanParams {
    // components (vertex-connected) with fewer faces than max(min_component_faces, min_component_frac x all faces)
    // are dropped
    size_t min_component_faces = 100;
    double min_component_frac = 0.002;
    // boundary loops of at most this many edges (and no repeated vertex) are closed with a fan around their centroid
    int max_hole_edges = 60;
};

struct CleanStats {
    size_t degenerate_faces = 0;
    size_t components_dropped = 0, faces_dropped = 0, components_kept = 0;
    size_t holes_filled = 0, loops_left = 0;  // loops_left: boundary loops kept open (outer borders, big holes)
};

CleanStats clean_mesh(Mesh* m, const CleanParams& p = CleanParams());
std::string clean_stats_json(const CleanStats& s);

struct PlinthParams {
    double cell_m = 0;       // height-field grid spacing; 0: 2 x the median edge length of the surface
    double base_m = 0.003;   // base thickness under the lowest point of the top surface
    int close_cells = 3;     // morphological closing of the footprint (cells), bridges gaps between patches
    int smooth_iters = 300;  // Gauss-Seidel sweeps of the harmonic fill of unobserved grid nodes
    size_t max_nodes = 4000000;  // the cell grows when the grid would be larger
};

// Closed solid of an open surface whose up direction is +z (the reconstruction's gravity frame). Top: the highest
// surface point above each grid node (unobserved nodes inside the footprint get the harmonic interpolation of the
// observed ones, which fills every hole); footprint: grid cells touched by the surface, closed, with interior holes
// filled, largest 4-connected region, no cells meeting only at a corner; walls down to a flat bottom at
// min(top) - base_m. Undercuts are not represented (one height per node). Returns false for an empty surface.
bool solid_plinth(const Mesh& surface, const PlinthParams& p, Mesh* solid, std::string* info_json);

}  // namespace holoscan_core
