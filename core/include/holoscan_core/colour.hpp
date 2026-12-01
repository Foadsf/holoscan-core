// holoscan-core: colour of the reconstruction. Decodes the capture's YCbCr (FrameHeaderV1 chroma, docs/FORMAT.md)
// and colours mesh vertices from the keyframes after meshing: every vertex is projected into every keyframe with
// that frame's rolling-shutter row poses, kept only where a z-buffer of the mesh itself says it is visible, and
// averaged in linear light with weights for viewing angle, distance and sharpness. Without chroma the same path
// gives grey levels from the luma.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "holoscan_core/capture.hpp"
#include "holoscan_core/dense.hpp"
#include "holoscan_core/pose.hpp"

namespace holoscan_core {

// Y, Cb, Cr (8-bit codes) to gamma-encoded R'G'B' in [0, 1] for a ColourEncoding (unknown = JFIF).
void ycbcr_to_rgb(double y, double cb, double cr, uint8_t encoding, double rgb[3]);
double srgb_to_linear(double c);  // IEC 61966-2-1 transfer, input and output in [0, 1]
double linear_to_srgb(double c);
const char* colour_encoding_name(uint8_t encoding);

// One keyframe as a colour source. `view` holds the undistorted pinhole geometry and row poses the depth stage
// used (its image is not read); the colour comes from the raw frame, sampled through the lens distortion of K.
struct ColourSource {
    RowPoseView view;
    const Intrinsics* K = nullptr;  // distortion of the raw frame; nullptr or no coefficients: none
    const uint8_t* luma = nullptr;  // raw Y plane, view.width x view.height
    int luma_stride = 0;
    ChromaPlane chroma;             // cbcr == nullptr: grey from the luma
    double gain = 1.0;              // linear-light factor (exposure x ISO normalisation to the scan's reference)
    double weight = 1.0;            // per-view weight (sharpness)
};

// Linear RGB (0..1, gain applied, not clamped above 1) of a source at undistorted pixel (u, v). False outside the
// raw frame. *luma_code returns the 8-bit luma sampled (for clipping tests).
bool sample_linear_rgb(const ColourSource& s, double u, double v, float rgb[3], float* luma_code = nullptr);

struct ColourOptions {
    double voxel = 0.004;      // TSDF voxel (m): sets the visibility tolerance
    int zbuf_div = 2;          // z-buffer pixel = zbuf_div x zbuf_div image pixels
    double min_cos = 0.1;      // views below this cos(smoothed normal, ray) are ignored (weights also fall as cos^2)
    int normal_passes = 2;     // neighbour-averaging passes on the normals used for the viewing angle
    int fill_passes = 16;      // neighbour-averaging passes for vertices no keyframe saw
    bool visibility = true;    // false: no occlusion test (negative control of the tests)
};

struct ColourStats {
    size_t vertices = 0, coloured = 0, filled = 0, uncoloured = 0;
    // why the vertices without a direct sample got none: in no frame / only grazing or back-facing / only occluded
    size_t unseen_out_of_frame = 0, unseen_grazing = 0, unseen_occluded = 0;
    int views = 0;
    double ms = 0, raster_ms = 0;  // total; of which projecting and rasterising the z-buffers
};

// Fills m->colors (sRGB, 3 bytes per vertex). Vertices seen by no view take the mean of coloured neighbours
// (fill_passes rings), the rest mid grey. Deterministic for any thread count: views are folded in a fixed order.
void colour_mesh(Mesh* m, const std::vector<ColourSource>& views, const ColourOptions& o, ColourStats* st);

}  // namespace holoscan_core
