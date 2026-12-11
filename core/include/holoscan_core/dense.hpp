// holoscan-core: dense reconstruction primitives — Census 5x5, rolling-shutter-aware plane-sweep with
// semi-global matching, multi-view depth consistency, voxel-hash TSDF with marching tetrahedra.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace holoscan_core {

// Census 5x5: 24 bits, neighbours in row-major order skipping the centre; bit k (k = 0 for the top-left
// neighbour) is set when that neighbour is strictly darker than the centre. Pixels within 2 px of the
// border get 0. `out` has w*h entries (row-major, no padding).
void census5x5(const uint8_t* img, int w, int h, int stride, uint32_t* out);

inline int popcount32(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    return static_cast<int>((((v + (v >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
}

// A pinhole view with one camera pose per image row (rolling shutter): row r was exposed with
// camera-to-world rotation R[r] (row-major 3x3) and centre C[r] (world). Images are undistorted.
struct RowPoseView {
    int width = 0, height = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0;
    const uint8_t* image = nullptr;
    int stride = 0;
    const double* R = nullptr;  // height * 9
    const double* C = nullptr;  // height * 3
    // Optional: census5x5(image) (width * height codes), computed ahead so that a sweep need not compute it; a
    // sweep computes the codes of a view without them. It must equal what census5x5 gives for image.
    const uint32_t* census = nullptr;
};

// Projects world point X into view v, solving for the row whose pose sees it (fixed-point iterations
// starting at `row_guess`). Returns false when behind the camera or outside the image.
bool project_rs(const RowPoseView& v, const double X[3], double row_guess, double* u, double* vrow);

// Back-projects pixel (u, row) at z-depth `depth` (along that row's optical axis) to world.
void backproject_rs(const RowPoseView& v, double u, double row, double depth, double X[3]);

struct SweepParams {
    int num_depths = 64;
    double depth_min = 0.1, depth_max = 1.0;  // labels are uniform in inverse depth
    int p1 = 10, p2 = 120;                    // SGM penalties on the cost scale (mean Hamming x 8)
    float uniqueness = 0.97f;                 // best < uniqueness * second-best (non-adjacent)
    int min_valid_sources = 1;
};

// Fills depth_out (w*h z-depths, 0 = invalid) for `ref` from `sources`. Returns the valid pixel count.
int plane_sweep_sgm(const RowPoseView& ref, const RowPoseView* sources, int num_sources, const SweepParams& p,
                    float* depth_out);

// Keeps ref depths that agree (relative tolerance) with at least `min_agree` of the other depth maps.
int filter_depth_consistency(const RowPoseView& ref, float* ref_depth, const RowPoseView* others,
                             const float* const* other_depths, int num_others, float rel_tol, int min_agree);

// A plane sweep with the plane_sweep_sgm contract (the Vulkan backend, say); returning -1 falls back to the CPU.
using SweepFn = std::function<int(const RowPoseView&, const RowPoseView*, int, const SweepParams&, float*)>;

struct CoarseToFineParams {
    int levels = 3;            // 1 = full resolution only (the texture-gated sweep); 3 adds 1/2 and 1/4
    float level_tol = 0.02f;   // a coarse depth must agree with the finer depths around it within this (relative)
};
struct CoarseToFineStats {
    long long px_level[4] = {0, 0, 0, 0};  // depths taken from each level (0 = full resolution)
    int maps_accel = 0, maps_cpu = 0;      // sweeps run by `sweep` / on the CPU
};

// Depth for `ref` from the texture-gated sweep at full resolution, with the holes filled from the same sweep at
// 1/2, 1/4 ... resolution (each texture-gated at its own scale, and only where it agrees with the finer depths
// around it). level_out (optional, w*h) receives the level of each depth (255 = none). Returns the valid count.
int depth_coarse_to_fine(const RowPoseView& ref, const RowPoseView* sources, int num_sources, const SweepParams& p,
                         const CoarseToFineParams& cp, const SweepFn& sweep, float* depth_out, uint8_t* level_out,
                         CoarseToFineStats* stats);

struct VisibilityParams {
    float rel_tol = 0.01f;        // agreement, for two full-resolution depths (doubles per level of the coarser one)
    float free_space_tol = 0.03f; // the other view's depth is at least this much (relative) farther: it sees past X
    int min_agree = 2;
    // Agreement floor in inverse depth (1/m): the sweep labels are uniform in 1/z, so two independent sweeps of the
    // same surface differ by about one label; a relative tolerance below the label step rejects correct depths.
    // recon sets it to one label of the reference's sweep. 0: relative tolerance only.
    double inv_tol = 0.0;
};

// Speckle filter: removes 4-connected regions (neighbours within rel_tol of each other) of fewer than min_px valid
// depths. Isolated small regions are the floaters of the fused mesh; a thin real part (a knob, a cable) is one long
// connected region and stays. inv_tol (1/m) is a floor on the neighbour test in inverse depth: neighbouring depths
// one or two sweep labels apart belong to one surface. Returns the number of depths removed.
int filter_depth_speckles(float* depth, int w, int h, float rel_tol, int min_px, double inv_tol = 0.0);
// Multi-view filter: a ref depth is kept when at least min_agree other maps agree with it and no more maps see
// past it (free-space violations) than agree. Levels (optional) are depth_coarse_to_fine's. Returns the kept count;
// removed_free_space (optional) accumulates depths that had enough agreement but were outvoted by free space.
int filter_depth_visibility(const RowPoseView& ref, float* ref_depth, const uint8_t* ref_level,
                            const RowPoseView* others, const float* const* other_depths,
                            const uint8_t* const* other_levels, int num_others, const VisibilityParams& vp,
                            long long* removed_free_space);

struct Mesh {
    std::vector<float> vertices;  // xyz
    std::vector<int32_t> faces;   // triangle vertex indices
    std::vector<uint8_t> colors;  // sRGB per vertex (3 bytes), or empty: no colour
};

// Every face index in range and the arrays well-formed; exporters and colour_mesh
// must reject (not read through) a mesh that fails this (CO-8).
inline bool mesh_valid(const Mesh& m) {
    if (m.vertices.size() % 3 != 0 || m.faces.size() % 3 != 0) return false;
    const size_t nv = m.vertices.size() / 3;
    if (!m.colors.empty() && m.colors.size() != 3 * nv) return false;
    for (int32_t f : m.faces)
        if (f < 0 || static_cast<size_t>(f) >= nv) return false;
    return true;
}

class TsdfVolume {
public:
    TsdfVolume(double voxel_size, double truncation);
    ~TsdfVolume();
    TsdfVolume(const TsdfVolume&) = delete;
    TsdfVolume& operator=(const TsdfVolume&) = delete;

    // Ray-based update: every valid pixel (sampled every `pixel_step`) updates the voxels within the
    // truncation band along its own row's ray, so rolling-shutter poses are honoured exactly.
    void integrate(const RowPoseView& view, const float* depth, int pixel_step, float max_depth);
    // The same with depth_coarse_to_fine's levels (may be null): a level-l depth weighs 4^-l (one match spread
    // over 4^l pixels), so a surface seen only at coarse levels needs more views to reach the extraction weight.
    void integrate(const RowPoseView& view, const float* depth, int pixel_step, float max_depth, const uint8_t* level);
    // Free-space carving: along the ray of every pixel_step-th valid depth, voxels more than 2 truncations in front
    // of the measured surface that hold a sample (sdf < 1) are updated towards "empty" (sdf +1) with `weight`. A blob
    // that other views see through (a floater) loses its zero crossing; a surface seen by many views keeps it. Only
    // allocated blocks are visited. Returns the number of voxel updates.
    long long carve(const RowPoseView& view, const float* depth, int pixel_step, float max_depth, float weight);
    // Marching tetrahedra over voxels whose 8 corners have weight >= min_weight.
    Mesh extract(float min_weight) const;
    size_t block_count() const;
    // Signed distance at a world point (trilinear), false when unobserved.
    bool sample(const double X[3], float* sdf) const;

    struct Impl;

private:
    Impl* impl_;
};

// Binary PLY; vertices carry uchar red, green, blue when the mesh has colours (rgb: 3 bytes per point, optional).
bool write_ply_mesh(const char* path, const Mesh& m);
bool write_ply_points(const char* path, const float* xyz, size_t n, const uint8_t* rgb = nullptr);
// Reads a triangle mesh written by write_ply_mesh (binary little-endian, float x y z, optionally uchar red green blue
// into Mesh::colors, uchar-counted int faces) or a point set written by write_ply_points (no faces).
bool read_ply_mesh(const char* path, Mesh* m, std::string* error = nullptr);

}  // namespace holoscan_core
