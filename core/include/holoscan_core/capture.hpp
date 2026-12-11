// holoscan-core: the capture contract (docs/FORMAT.md) — fixed little-endian message layouts and the
// MCAP capture writer used on the phone and by the desktop tests.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <map>
#include <string>

#include "holoscan_core/mcap_writer.hpp"

namespace holoscan_core {

constexpr const char* kCaptureProfile = "holoscan_core";
constexpr const char* kSchemaEncoding = "holoscan-core-c-struct";
constexpr const char* kMessageEncoding = "holoscan-core-le";
constexpr const char* kFrameSchemaName = "holoscan_core.FrameV1";
constexpr const char* kSensorSchemaName = "holoscan_core.SensorEventV1";

// Pixel formats of the frame payload.
enum PixelFormat : uint32_t { kPixY8 = 1 };

// Optional chroma after the Y plane (header byte 120). Old files carry 0 there (the reserved bytes are zero).
enum ChromaFormat : uint8_t {
    kChromaNone = 0,
    kChromaCbCr8 = 1,  // interleaved Cb, Cr bytes, ceil(w/s) x ceil(h/s) samples, s = chroma_subsample; rows compact
};

// How Y, Cb, Cr map to R'G'B' (header byte 122). Camera2 YUV_420_888 streams are JFIF unless a dataspace says
// otherwise, so 0 (unknown) is decoded as JFIF.
enum ColourEncoding : uint8_t {
    kEncUnknown = 0,
    kEncJfif = 1,          // BT.601 matrix, full range (Android DATASPACE_JFIF)
    kEncBt601Limited = 2,  // BT.601 matrix, video range 16-235 / 16-240
    kEncBt709Limited = 3,
    kEncBt709Full = 4,
};

// FrameHeaderV1 flag bits.
enum FrameFlags : uint32_t {
    kFlagTorch = 1u << 0,          // torch/flash was requested on for this frame
    kFlagAeLocked = 1u << 1,
    kFlagAfLocked = 1u << 2,
    kFlagOisOn = 1u << 3,
    kFlagFlashFired = 1u << 4,     // CaptureResult.FLASH_STATE == FIRED
    kFlagIntrinsicsFromCalibration = 1u << 5,  // fx..cy come from LENS_INTRINSIC_CALIBRATION
};

// Timestamp base of t_sensor_ns (CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE).
enum TimestampSource : uint32_t { kTsUnknown = 0, kTsRealtime = 1 };

// 128 bytes, little-endian, packed by explicit offsets (see docs/FORMAT.md). Followed by the payload.
struct FrameHeaderV1 {
    int64_t t_sensor_ns = 0;            // SENSOR_TIMESTAMP: start of exposure of the first row
    int64_t exposure_ns = 0;
    int64_t frame_duration_ns = 0;
    int64_t rolling_shutter_skew_ns = 0;  // first-row to last-row readout (0 if unknown)
    int64_t frame_number = 0;
    int32_t iso = 0;
    float focus_distance_diopters = 0;
    float focal_length_mm = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;  // per-frame intrinsics in payload pixels; 0 = unknown
    float ois_shift_x_px = 0, ois_shift_y_px = 0;
    uint16_t width = 0, height = 0;
    uint32_t row_stride = 0;            // bytes per payload row
    uint32_t pixel_format = kPixY8;
    uint32_t flags = 0;
    uint32_t payload_bytes = 0;
    float gyro_norm_rad_s = 0;          // |omega| at frame time when known, else NaN
    uint32_t timestamp_source = kTsUnknown;
    int64_t t_arrival_ns = 0;           // elapsedRealtimeNanos() when the image reached the app
    uint8_t chroma_format = kChromaNone;  // chroma plane after the Y plane (ChromaFormat)
    uint8_t chroma_subsample = 0;         // luma pixels per chroma sample along each axis
    uint8_t colour_encoding = kEncUnknown;
};

// Chroma plane of a frame payload: interleaved Cb, Cr at w x h samples (row stride 2 w bytes), each covering
// `sub` x `sub` luma pixels. Returns nullptr when the frame has none or the payload is too short for it.
struct ChromaPlane {
    const uint8_t* cbcr = nullptr;
    int w = 0, h = 0, sub = 0;
    uint8_t encoding = kEncUnknown;
};
ChromaPlane chroma_plane(const FrameHeaderV1& h, const uint8_t* payload);
// Bytes a frame of this header must carry (Y plane at row_stride, plus the chroma
// tail when present); 0 when the header cannot describe a valid Y8 frame (CO-3).
size_t frame_payload_size(const FrameHeaderV1& h);
// Bytes of the CbCr plane a frame of this size carries at subsample s (0 when s is 0).
size_t chroma_bytes(int width, int height, int s);

constexpr size_t kFrameHeaderBytes = 128;
constexpr uint32_t kFrameMagic = 0x46443353u;  // "S3DF" read as little-endian u32
constexpr uint16_t kFrameVersion = 1;

void encode_frame_header(const FrameHeaderV1& h, uint8_t out[kFrameHeaderBytes]);
bool decode_frame_header(const uint8_t* in, size_t n, FrameHeaderV1* h);

// 40 bytes: one Android SensorEvent.
struct SensorEventV1 {
    int64_t t_ns = 0;      // SensorEvent.timestamp (elapsedRealtimeNanos base)
    int32_t type = 0;      // Android Sensor.TYPE_* id
    int32_t accuracy = 0;
    float v[6] = {0, 0, 0, 0, 0, 0};  // values[0..5]; uncalibrated sensors carry the bias in v[3..5]
};

constexpr size_t kSensorEventBytes = 40;
void encode_sensor_event(const SensorEventV1& e, uint8_t out[kSensorEventBytes]);
bool decode_sensor_event(const uint8_t* in, size_t n, SensorEventV1* e);

// Topic name of an Android sensor type ("/sensor/gyroscope_uncalibrated", "/sensor/type_42").
std::string sensor_topic(int32_t type);

extern const char* const kFrameSchemaText;
extern const char* const kSensorSchemaText;

// Writes a capture file: schemas, lazily created channels, device/session attachments and a metadata
// record, all with caller-supplied timestamps so output is reproducible.
class CaptureWriter {
public:
    bool open(const std::string& path, const std::string& library, const std::string& device_json,
              const std::string& session_json, uint64_t create_time_ns,
              const std::map<std::string, std::string>& metadata);
    bool write_frame(const std::string& camera_id, const FrameHeaderV1& h, const uint8_t* pixels,
                     uint64_t publish_time_ns);
    bool write_sensor(const SensorEventV1& e, uint64_t publish_time_ns);
    // Adds the stats attachment (JSON) and closes the file.
    bool close(const std::string& stats_json, uint64_t time_ns);

    uint64_t frames() const { return frames_; }
    uint64_t sensor_events() const { return sensor_events_; }
    uint64_t bytes() const { return mcap_.bytes_written(); }
    bool is_open() const { return mcap_.is_open(); }

private:
    McapWriter mcap_;
    uint16_t frame_schema_ = 0, sensor_schema_ = 0;
    std::map<std::string, uint16_t> camera_channels_;
    std::map<int32_t, uint16_t> sensor_channels_;
    uint64_t frames_ = 0, sensor_events_ = 0;
};

}  // namespace holoscan_core
