// holoscan-core: long-range track association (a light loop closure for the batch pose stage).
// SPDX-License-Identifier: Apache-2.0
//
// KLT tracks end after a few seconds (appearance change, the forward-backward check), so nothing ties the start of a
// scan to its end: the bundle adjustment sees only short-range constraints and the path drifts. On the hand-held
// ChArUco scan stcal4 the static board, triangulated from the reconstructed path, reprojected 4 to 17 px off per
// 100-frame segment (0.2 to 2.4 deg or 6 to 21 mm per segment) while the adjustment's own residual was 0.31 px, and
// each keyframe's depth map was off the board by its own -2.1 to +1.3 %.
//
// This stage re-identifies features between frames far apart in time. Anchor frames (every anchor_every frames) carry
// a binary descriptor at each tracked feature. For two anchors that look the same way (optical axes within
// max_view_angle_deg by the gyro) and share no KLT track, the descriptors of the later anchor are sampled through the
// pure-rotation homography K R_a^T R_b K^-1 (gyro rotations, lens distortion applied), so in-plane and out-of-plane
// rotation between the views do not change them. Mutual nearest neighbours that pass a ratio and a distance test are
// verified by an essential-matrix RANSAC (8 points, Sampson distance, deterministic seeds); the inliers' tracks are
// merged when they do not share a frame. Output: the same observations with merged track ids.
// Deterministic: fixed sample order and seeds, pairs processed in a fixed order (results do not depend on the thread
// count).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "holoscan_core/linalg.hpp"
#include "holoscan_core/pose.hpp"

namespace holoscan_core {

struct TrackMergeParams {
    int anchor_every = 10;            // frames between anchor frames
    int min_gap_frames = 45;          // anchor pairs at least this far apart (1.5 s at 30 fps)
    double max_view_angle_deg = 25;   // optical axes of the two anchors within this (gyro)
    int pairs_per_anchor = 3;         // earlier anchors tried per anchor (the most similar views)
    int max_features = 300;           // descriptors per anchor (spread over the anchor's observations)
    int max_hamming = 64;             // of 256 bits
    double ratio = 0.8;               // best < ratio * second best
    double ransac_px = 1.5;           // Sampson distance limit, pixels
    int ransac_iters = 500;
    int min_inliers = 20;
    double min_inlier_ratio = 0.5;    // of the mutual matches
    int local_neighbours = 6;         // local consistency: nearest inlier neighbours in the earlier anchor
    double local_px = 2.0;            // ... whose median displacement (rotation removed) a match must stay within
    bool pixels_undistorted = false;  // tr.u, tr.v are already undistorted pixels (samples are still taken in imgs)
    double guide_px = 60.0;           // guided matching: the shift vote looks this far from the predicted position
    int vote_hamming = 56;            // ... counting candidates this close in descriptor
    double refine_px = 8.0;           // ... then matches within this of prediction + voted shift
};

struct TrackMergeInfo {
    int anchors = 0, pairs_tried = 0, pairs_verified = 0, matches = 0, inliers = 0, merges = 0, conflicts = 0;
    int tracks_before = 0, tracks_after = 0;
    double ms = 0;
    std::string json() const;
};

// imgs: the frames the tracks were measured in (raw, distorted pixels); tr: tracks in those pixels; R_cw: per frame
// the camera-to-world rotation from the gyro (any fixed world). With P (camera centre per frame) and X (point per
// track of tr) from an adjustment, matching is guided: a feature of the later anchor is searched within guide_px of
// its point's projection into the earlier one, with the pattern scaled by the depth ratio (the scan's distance to
// the scene changes). Returns tr with merged track ids, renumbered densely in order of first observation.
Tracks merge_tracks_long_range(const std::vector<GrayImage>& imgs, const Tracks& tr, const Intrinsics& K,
                               const std::vector<M3>& R_cw, const TrackMergeParams& p, TrackMergeInfo* info,
                               const std::vector<V3>* P = nullptr, const std::vector<V3>* X = nullptr);

// Building blocks (exposed for tests).
// 256-bit descriptor of image g at pixel (u, v): pairs of samples of a 3x3 mean at pattern offsets mapped by map
// (offset in the reference view -> pixel in g). Returns false when a sample leaves the image.
using PatternMap = std::array<double, 2> (*)(const void* ctx, double du, double dv);
bool brief256(const GrayImage& g, const void* ctx, PatternMap map, uint32_t out[8]);
// Essential matrix from >= 8 normalized correspondences (x2^T E x1 = 0), least squares; false if degenerate.
bool essential_8pt(const std::vector<std::array<double, 4>>& m, const int* idx, int k, M3* E);
double sampson_sq(const M3& E, const std::array<double, 4>& m);

}  // namespace holoscan_core
