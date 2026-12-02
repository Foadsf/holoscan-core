// holoscan-core: dense reconstruction primitives — Census 5x5, rolling-shutter-aware plane-sweep with
// semi-global matching, multi-view depth consistency, voxel-hash TSDF with marching tetrahedra.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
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

struct Mesh {
    std::vector<float> vertices;  // xyz
    std::vector<int32_t> faces;   // triangle vertex indices
    std::vector<uint8_t> colors;  // sRGB per vertex (3 bytes), or empty: no colour
};

class TsdfVolume {
public:
    TsdfVolume(double voxel_size, double truncation);
    ~TsdfVolume();
    TsdfVolume(const TsdfVolume&) = delete;
    TsdfVolume& operator=(const TsdfVolume&) = delete;

    // Ray-based update: every valid pixel (sampled every `pixel_step`) updates the voxels within the
    // truncation band along its own row's ray, so rolling-shutter poses are honoured exactly.
    void integrate(const RowPoseView& view, const float* depth, int pixel_step, float max_depth);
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
// Reads a triangle mesh written by write_ply_mesh without colour (binary little-endian, float x y z, uchar-counted
// int faces); a PLY with vertex colours is refused.
bool read_ply_mesh(const char* path, Mesh* m, std::string* error = nullptr);

}  // namespace holoscan_core
