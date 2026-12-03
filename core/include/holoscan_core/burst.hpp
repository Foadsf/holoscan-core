// holoscan-core: burst merge — neighbouring video frames aligned to a reference frame and averaged into it, to lower
// its noise before tracking and dense depth (docs/BURST.md). The reference keeps its own pixel grid, so its geometry
// (lens, rolling-shutter row times, pose) is unchanged: a neighbour pixel only enters where it is aligned to the
// reference within the noise.
//
// Alignment, per neighbour: a seed map (the motion predicted from the poses or the gyro) takes every reference pixel
// to the neighbour's raw image; a coarse-to-fine tile flow (integer search, parabola, Lucas-Kanade on textured tiles)
// corrects what the seed misses (parallax off the seed plane, pose error). The neighbour is sampled once, through the
// seed map at the flow-corrected position (one bilinear interpolation of the raw pixels).
//
// Merge: per pixel, the 3x3 mean difference D between the aligned neighbour and the reference is compared with its
// own noise, measured from the frames (median |D| per intensity bin, over all neighbours: a robust statistic, so the
// misaligned minority does not set it). |D| up to reject_lo sigma: full weight; beyond reject_hi: none; linear in
// between. Output = (reference + sum w_k aligned_k) / (1 + sum w_k), rounded to 8 bits.
//
// Deterministic: every output depends only on its inputs, never on the thread count.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <functional>

namespace holoscan_core {

// (x, y): reference pixel; (*u, *v): the neighbour's raw pixel predicted for it. Evaluated on a grid of nodes every
// BurstParams::grid pixels and interpolated in between, so it may be slow (a rolling-shutter projection, say).
using BurstSeedMap = std::function<void(double x, double y, double* u, double* v)>;

struct BurstParams {
    int tile = 16;            // alignment tile edge (px at every pyramid level); tiles overlap by half
    int levels = 3;           // pyramid levels (each halves the size); the coarsest one searches search_coarse
    int search_coarse = 4;    // integer search radius at the coarsest level (px at that level)
    int search = 1;           // integer search radius at the finer levels, around the upsampled estimate
    int lk_iters = 5;         // Lucas-Kanade refinements per textured tile, every level
    double reject_lo = 2.0;   // |D| / sigma_D up to this: weight 1
    double reject_hi = 4.0;   // from this: weight 0
    int grid = 8;             // seed-map node spacing (px)
};

struct BurstStats {
    int neighbours = 0;
    double noise_dn = 0;          // reference noise (image_noise), DN
    double sigma_d_dn = 0;        // calibrated std of D, median over the intensity bins
    double mean_weight = 0;       // mean merge weight over neighbours and pixels (0..1)
    double eff_frames = 1;        // mean over pixels of 1 + sum of weights
    double flow_median_px = 0;    // |flow| left after the seed on the textured finest tiles: median
    double flow_p95_px = 0;       // and 95th percentile
    double ms = 0;
};

// ref: w x h (w, h >= 16), row stride `stride`. nbr[k]: neighbour k's raw image with stride nbr_stride[k] and size
// nbr_w x nbr_h (all neighbours the same size, usually the reference's); seed[k]: its seed map. out: w*h bytes
// (stride w); may not alias ref. n = 0 copies ref. Returns false on bad arguments (nothing written).
bool burst_merge(const uint8_t* ref, int w, int h, int stride, const uint8_t* const* nbr, const int* nbr_stride,
                 int nbr_w, int nbr_h, const BurstSeedMap* seed, int n, const BurstParams& p, uint8_t* out,
                 BurstStats* stats = nullptr);

}  // namespace holoscan_core
