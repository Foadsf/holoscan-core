// holoscan-core: reads a capture file (unchunked MCAP, profile "holoscan_core" or legacy "scan3d") written by
// CaptureWriter: frame headers and Y8 images of one camera, sensor events by type, and the JSON attachments.
// The whole file is held in memory and images point into it (no copies).
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "holoscan_core/capture.hpp"
#include "holoscan_core/json.hpp"

namespace holoscan_core {

struct CaptureFrame {
    std::string camera_id;
    FrameHeaderV1 header;
    const uint8_t* pixels = nullptr;  // row_stride * height bytes (Y8), inside CaptureFile::bytes
    // Wide | tele stereo frames (recon's stereo preparation): pixels/width/height then describe the wide half and
    // tele the tele half (same size and stride); stereo_pair_ok marks a synchronous pair with both images fresh.
    const uint8_t* tele = nullptr;
    double stereo_offset_us = 0;
    bool stereo_pair_ok = false;
    // Chroma after the Y plane (FrameHeaderV1::chroma_format), resolved at load so it stays valid when stereo
    // preparation narrows width/height to the wide half (the half's chroma is the left part of these samples).
    ChromaPlane chroma;
};

struct SensorSample {
    int64_t t_ns;
    int32_t accuracy;
    float v[6];
};

struct CaptureFile {
    std::vector<uint8_t> bytes;
    std::string profile, library;
    Json device, session, stats;
    std::vector<CaptureFrame> frames;                     // sorted by t_sensor_ns
    // Lit frames of a flash-interleaved capture, set aside by recon's prepare_flash (empty otherwise)
    std::vector<CaptureFrame> lit_frames;
    // ... and the frame after each lit one, whose top rows the LED still lights (the HAL switches mid-readout)
    std::vector<CaptureFrame> spill_frames;
    std::map<int32_t, std::vector<SensorSample>> sensors;  // sorted by t_ns (stable)
    int data_crc_ok = -1;                                  // -1 unknown, 0 mismatch, 1 ok
    std::vector<std::string> camera_ids() const;
    // First stream among the given types (preference order) with at least one sample; nullptr if none.
    const std::vector<SensorSample>* sensor(std::initializer_list<int32_t> types) const;
};

// Loads `path`; camera_id empty = all cameras. Returns false and sets *error on failure.
bool load_capture_file(const std::string& path, const std::string& camera_id, CaptureFile* out, std::string* error);

}  // namespace holoscan_core
