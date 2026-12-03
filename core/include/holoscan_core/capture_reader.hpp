// holoscan-core: reads a capture file (unchunked MCAP, profile "holoscan_core" or legacy "scan3d") written by
// CaptureWriter: frame headers and Y8 images of one camera, sensor events by type, and the JSON attachments.
// The file is mapped (POSIX; read into one block elsewhere) and images point into it (no copies).
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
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

// A capture file's bytes. On POSIX the file is mapped privately (copy on write): nothing is copied or zero-filled
// up front, the pages are read as the stages touch them, and under memory pressure the kernel drops clean pages
// instead of swapping them (an 860 MB scan no longer costs 860 MB of anonymous memory). Elsewhere, or when the
// mapping fails, the file is read into one heap block. The mapping is read-only: call make_writable() on a range
// before writing into it (stereo preparation patches one row per frame); the change stays in this process.
class CaptureBytes {
public:
    CaptureBytes() = default;
    ~CaptureBytes();
    CaptureBytes(const CaptureBytes&) = delete;
    CaptureBytes& operator=(const CaptureBytes&) = delete;
    CaptureBytes(CaptureBytes&& o) noexcept { take(o); }
    CaptureBytes& operator=(CaptureBytes&& o) noexcept {
        if (this != &o) {
            reset();
            take(o);
        }
        return *this;
    }
    bool open(const std::string& path, std::string* error);
    uint8_t* data() { return p_; }
    const uint8_t* data() const { return p_; }
    size_t size() const { return n_; }
    bool mapped() const { return mapped_; }
    // Makes [p, p + len) (inside data()) writable; false if that failed.
    bool make_writable(const uint8_t* p, size_t len);
    // The mapping is opened for one front-to-back pass (read-ahead, pages behind may go first); after the load,
    // later stages read frames out of order, so the kernel's normal policy fits better.
    void end_sequential();

private:
    void reset();
    void take(CaptureBytes& o) noexcept {  // the pointer moves with the mapping or the heap block it points into
        p_ = o.p_;
        n_ = o.n_;
        mapped_ = o.mapped_;
        heap_ = std::move(o.heap_);
        o.p_ = nullptr;
        o.n_ = 0;
        o.mapped_ = false;
    }
    uint8_t* p_ = nullptr;
    size_t n_ = 0;
    bool mapped_ = false;
    std::unique_ptr<uint8_t[]> heap_;
};

struct CaptureFile {
    CaptureBytes bytes;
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
