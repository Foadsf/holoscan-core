// SPDX-License-Identifier: Apache-2.0
// Square fiducial markers (ArUco DICT_4X4_50 and DICT_5X5_100 codes) without OpenCV: adaptive threshold, connected
// components, quad fit, sub-pixel edge refinement and bit decoding with the dictionary's error correction.
// Used for metric scale from a printed marker of known edge (docs/scale-marker-60mm.svg).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace holoscan_core {

enum class MarkerDict { k4x4_50, k5x5_100 };

// "4x4_50" / "5x5_100"; false for anything else.
bool parse_marker_dict(const std::string& name, MarkerDict* out);

struct MarkerDetection {
    int id = -1;
    int hamming = 0;          // corrected bit errors
    double corners[4][2]{};   // pixels (x right, y down): the marker's top-left, top-right, bottom-right, bottom-left
                              // as drawn, i.e. clockwise in the image whatever the marker's rotation
};

// Detects every marker of the dictionary in an 8-bit grey image. Markers need a light quiet zone around the black
// border and an edge of at least min_side_px pixels. Corners are sub-pixel (edge lines fitted to the intensity
// step, then intersected). At most one detection per id and position.
std::vector<MarkerDetection> detect_markers(const uint8_t* img, int w, int h, int stride, MarkerDict dict,
                                            double min_side_px = 16.0);

// One observation of a marker corner: the camera centre and the unit viewing ray in the world frame (for a rolling
// shutter, the pose of the row the corner lies on).
struct MarkerRay {
    int id = -1;
    int corner = 0;  // 0..3 as in MarkerDetection
    double C[3]{};
    double d[3]{};
};

struct MarkerEstimate {
    int id = -1;
    int n_views = 0;          // observations of the least observed corner, after outlier rejection
    double corners[4][3]{};   // world frame
    double edge = 0;          // mean of the four sides, world units
    double side_spread = 0;   // (longest - shortest side) / edge
    double diag_ratio = 0;    // shorter / longer diagonal (1 for a square)
    double rms_px = 0;        // ray-to-corner RMS, as pixels at focal length f_px
    double min_angle_deg = 0; // smallest spread of viewing directions among the corners
};

// Least-squares intersection of each corner's rays with residual-based outlier rejection (3 px at f_px). A marker
// is returned only when every corner has >= 3 views spread by at least min_angle_deg. Scale of a reconstruction
// from a printed marker of edge E: E / edge.
std::vector<MarkerEstimate> triangulate_markers(const std::vector<MarkerRay>& rays, double f_px,
                                                double min_angle_deg = 3.0);

}  // namespace holoscan_core
