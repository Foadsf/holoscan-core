// SPDX-License-Identifier: Apache-2.0
// Shared declarations of the plane-sweep shaders (sweep_cost, sgm_path, sgm_select). All three use one descriptor
// set layout and one push-constant block, so one descriptor set serves the whole sweep.
//
// cen:  census codes of every view (reference first, each view_w*view_h codes at its own offset), then at word `tab`
//       the view table: per view kViewWords words (fx, fy, cx, cy as float bits; width, height; census offset; pose
//       offset). Sources may differ from the reference in size and intrinsics (a tele view), as in core/src/sgm.cpp.
// pose: per view (reference first, at its pose offset) view_h*9 floats of row-major camera-to-world R, then view_h*3
//       floats of the camera centre, relative to an origin near the reference camera (fp32 has no room for absolute
//       world coordinates)
// cv:   per pixel D2 = ceil(D/2) words, two 16-bit halves each: cost (mean Hamming x 8, <= 192) | sources << 8
// sv:   per pixel D2 words, two 16-bit halves each: the SGM sum over the 8 paths
// dep:  w*h z-depths, 0 = invalid
layout(std430, set = 0, binding = 0) readonly buffer Census { uint c[]; } cen;
layout(std430, set = 0, binding = 1) readonly buffer Poses { float v[]; } pose;
layout(std430, set = 0, binding = 2) buffer CostValid { uint v[]; } cv;
layout(std430, set = 0, binding = 3) buffer SumBuf { uint v[]; } sv;
layout(std430, set = 0, binding = 4) buffer Depth { float v[]; } dep;

layout(push_constant) uniform PC {
    int w, h, D, D2, ns;
    int dx, dy;                 // sgm_path: direction
    int min_valid;
    float fx, fy, cx, cy;
    float inv_a, inv_b;         // label l has inverse depth inv_a + (inv_b - inv_a) * l / (D - 1)
    int p1, p2;
    float uniqueness;
    int tab;                    // word offset of the view table in cen
} pc;

const uint kInvalidCost = 192u;  // 24 * 8, as holoscan_core::sgm.cpp
const int kViewWords = 8;

float label_inv_depth(float l) {
    return pc.inv_a + (pc.inv_b - pc.inv_a) * l / float(max(pc.D - 1, 1));
}
