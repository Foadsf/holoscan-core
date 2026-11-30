// holoscan-core: wide | tele stereo frames (a rooted SM-N950F with android-instruments' camera shim in stereo mode:
// camera 2 delivers the wide camera's centre crop in the left half and the telephoto's in the right half, with a
// 64-byte pair header in luma row 0; layout from that shim's documented interface, see python/holoscan_core/stereo.py)
// and metric scale from them: each reconstructed point is searched along the tele's epipolar line, parameterised by
// the scale of the reconstruction, so the baseline of the rig fixes the scale.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "holoscan_core/json.hpp"
#include "holoscan_core/linalg.hpp"
#include "holoscan_core/pose.hpp"

namespace holoscan_core {

constexpr int kStereoHeaderBytes = 64;
constexpr uint32_t kStereoFreshWide = 1, kStereoFreshTele = 2;

struct StereoPairHeader {
    uint32_t seq = 0, flags = 0;
    int64_t wide_ts = 0, tele_ts = 0, process_ts = 0;
    uint16_t wide_w = 0, wide_h = 0, tele_w = 0, tele_h = 0, wide_x = 0, wide_y = 0, tele_x = 0, tele_y = 0;
    uint16_t half_w = 0, half_h = 0;
    double offset_us() const { return (tele_ts - wide_ts) * 1e-3; }
    bool both_fresh() const { return (flags & (kStereoFreshWide | kStereoFreshTele)) == (kStereoFreshWide | kStereoFreshTele); }
};

uint32_t fnv1a32(const uint8_t* p, size_t n);
// The header at the start of luma row 0 (n >= 64 bytes): false if absent or corrupt (magic, version, check value).
bool decode_stereo_header(const uint8_t* row0, size_t n, StereoPairHeader* h);

// The tele half's lens model and the rig from a stereo profile: cameras "2.tele" and extrinsics
// "2.tele_from_2.wide" (R row-major, t_m in metres; X_tele = R X_wide + t).
struct StereoRig {
    Intrinsics tele;
    M3 R = eye3();
    V3 t{{0, 0, 0}};
    std::string source;
};
bool stereo_rig_from_profile(const Json& profile, StereoRig* rig, std::string* error);

struct StereoPointScale {
    double s = 0;     // scale that makes the point's tele patch match
    double ncc = -1;  // at the peak
    bool ok = false;
};

// For points X_c in the wide camera's frame (reconstruction units), the factor s in [s_lo, s_hi] such that s * X_c
// seen by the tele matches the wide image best. The wide patch (2 half + 1)^2 around each point's projection is
// mapped into the tele as a fronto-parallel patch at depth s * z and compared by normalised cross-correlation over
// candidate s spaced so the tele position moves at most half a pixel. A point is ok with a peak NCC >= min_ncc,
// not at the ends of the range, a textured wide patch and a unique peak.
std::vector<StereoPointScale> stereo_point_scales(const GrayImage& wide, const Intrinsics& Kw, const GrayImage& tele,
                                                  const StereoRig& rig, const std::vector<V3>& X_c, double s_lo,
                                                  double s_hi, int half = 4, double min_ncc = 0.8);

}  // namespace holoscan_core
