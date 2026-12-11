// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/capture.hpp"

#include <cstring>

namespace holoscan_core {
namespace {

template <typename T>
void put(uint8_t* base, size_t off, T v) {
    std::memcpy(base + off, &v, sizeof v);
}
template <typename T>
T get(const uint8_t* base, size_t off) {
    T v;
    std::memcpy(&v, base + off, sizeof v);
    return v;
}

}  // namespace

const char* const kFrameSchemaText =
    "# holoscan_core.FrameV1: little-endian, 128-byte header then payload_bytes of pixels\n"
    "u32 magic=0x46443353 @0; u16 version=1 @4; u16 header_size=128 @6\n"
    "i64 t_sensor_ns @8; i64 exposure_ns @16; i64 frame_duration_ns @24; i64 rolling_shutter_skew_ns @32\n"
    "i64 frame_number @40; i32 iso @48; f32 focus_distance_diopters @52; f32 focal_length_mm @56\n"
    "f32 fx @60; f32 fy @64; f32 cx @68; f32 cy @72; f32 ois_shift_x_px @76; f32 ois_shift_y_px @80\n"
    "u16 width @84; u16 height @86; u32 row_stride @88; u32 pixel_format @92 (1=Y8); u32 flags @96\n"
    "u32 payload_bytes @100; f32 gyro_norm_rad_s @104; u32 timestamp_source @108 (0=unknown,1=realtime)\n"
    "i64 t_arrival_ns @112; u8 chroma_format @120 (0=none,1=CbCr8 interleaved after the Y plane)\n"
    "u8 chroma_subsample @121; u8 colour_encoding @122 (0=unknown,1=JFIF,2=BT.601 limited,3=BT.709 limited,"
    "4=BT.709 full); u8[5] reserved @123\n";

const char* const kSensorSchemaText =
    "# holoscan_core.SensorEventV1: little-endian, 40 bytes\n"
    "i64 t_ns @0; i32 type @8 (android.hardware.Sensor TYPE_*); i32 accuracy @12; f32 values[6] @16\n";

void encode_frame_header(const FrameHeaderV1& h, uint8_t out[kFrameHeaderBytes]) {
    std::memset(out, 0, kFrameHeaderBytes);
    put<uint32_t>(out, 0, kFrameMagic);
    put<uint16_t>(out, 4, kFrameVersion);
    put<uint16_t>(out, 6, static_cast<uint16_t>(kFrameHeaderBytes));
    put<int64_t>(out, 8, h.t_sensor_ns);
    put<int64_t>(out, 16, h.exposure_ns);
    put<int64_t>(out, 24, h.frame_duration_ns);
    put<int64_t>(out, 32, h.rolling_shutter_skew_ns);
    put<int64_t>(out, 40, h.frame_number);
    put<int32_t>(out, 48, h.iso);
    put<float>(out, 52, h.focus_distance_diopters);
    put<float>(out, 56, h.focal_length_mm);
    put<float>(out, 60, h.fx);
    put<float>(out, 64, h.fy);
    put<float>(out, 68, h.cx);
    put<float>(out, 72, h.cy);
    put<float>(out, 76, h.ois_shift_x_px);
    put<float>(out, 80, h.ois_shift_y_px);
    put<uint16_t>(out, 84, h.width);
    put<uint16_t>(out, 86, h.height);
    put<uint32_t>(out, 88, h.row_stride);
    put<uint32_t>(out, 92, h.pixel_format);
    put<uint32_t>(out, 96, h.flags);
    put<uint32_t>(out, 100, h.payload_bytes);
    put<float>(out, 104, h.gyro_norm_rad_s);
    put<uint32_t>(out, 108, h.timestamp_source);
    put<int64_t>(out, 112, h.t_arrival_ns);
    put<uint8_t>(out, 120, h.chroma_format);
    put<uint8_t>(out, 121, h.chroma_subsample);
    put<uint8_t>(out, 122, h.colour_encoding);
}

bool decode_frame_header(const uint8_t* in, size_t n, FrameHeaderV1* h) {
    if (!in || !h || n < kFrameHeaderBytes || get<uint32_t>(in, 0) != kFrameMagic ||
        get<uint16_t>(in, 4) != kFrameVersion || get<uint16_t>(in, 6) < kFrameHeaderBytes)
        return false;
    h->t_sensor_ns = get<int64_t>(in, 8);
    h->exposure_ns = get<int64_t>(in, 16);
    h->frame_duration_ns = get<int64_t>(in, 24);
    h->rolling_shutter_skew_ns = get<int64_t>(in, 32);
    h->frame_number = get<int64_t>(in, 40);
    h->iso = get<int32_t>(in, 48);
    h->focus_distance_diopters = get<float>(in, 52);
    h->focal_length_mm = get<float>(in, 56);
    h->fx = get<float>(in, 60);
    h->fy = get<float>(in, 64);
    h->cx = get<float>(in, 68);
    h->cy = get<float>(in, 72);
    h->ois_shift_x_px = get<float>(in, 76);
    h->ois_shift_y_px = get<float>(in, 80);
    h->width = get<uint16_t>(in, 84);
    h->height = get<uint16_t>(in, 86);
    h->row_stride = get<uint32_t>(in, 88);
    h->pixel_format = get<uint32_t>(in, 92);
    h->flags = get<uint32_t>(in, 96);
    h->payload_bytes = get<uint32_t>(in, 100);
    h->gyro_norm_rad_s = get<float>(in, 104);
    h->timestamp_source = get<uint32_t>(in, 108);
    h->t_arrival_ns = get<int64_t>(in, 112);
    h->chroma_format = get<uint8_t>(in, 120);
    h->chroma_subsample = get<uint8_t>(in, 121);
    h->colour_encoding = get<uint8_t>(in, 122);
    // CO-2: every image consumer indexes rows as y * row_stride + x with x < width,
    // so a stride below the width reads out of bounds. Zero-size frames are invalid.
    if (h->width == 0 || h->height == 0 || h->row_stride < h->width) return false;
    return true;
}

size_t frame_payload_size(const FrameHeaderV1& h) {
    if (h.pixel_format != kPixY8 || h.width == 0 || h.height == 0 || h.row_stride < h.width) return 0;
    const uint64_t y64 = static_cast<uint64_t>(h.row_stride) * h.height;
    if (y64 > SIZE_MAX) return 0;
    uint64_t total = y64;
    if (h.chroma_format == kChromaCbCr8) {
        if (h.chroma_subsample == 0) return 0;
        const size_t cb = chroma_bytes(h.width, h.height, h.chroma_subsample);
        if (cb == 0 || cb > SIZE_MAX - total) return 0;
        total += cb;
    }
    return static_cast<size_t>(total);
}

size_t chroma_bytes(int width, int height, int s) {
    if (s <= 0 || width <= 0 || height <= 0) return 0;
    const uint64_t cw = (static_cast<uint64_t>(width) + s - 1) / s;
    const uint64_t ch = (static_cast<uint64_t>(height) + s - 1) / s;
    if (cw > SIZE_MAX / 2 || ch > (SIZE_MAX / 2) / cw) return 0;
    return static_cast<size_t>(2 * cw * ch);
}

ChromaPlane chroma_plane(const FrameHeaderV1& h, const uint8_t* payload) {
    ChromaPlane c;
    if (!payload || h.pixel_format != kPixY8 || h.chroma_format != kChromaCbCr8 || h.chroma_subsample == 0) return c;
    const uint64_t y_bytes = static_cast<uint64_t>(h.row_stride) * h.height;
    const int s = h.chroma_subsample;
    const size_t cb = chroma_bytes(h.width, h.height, s);
    if (cb == 0 || y_bytes > SIZE_MAX || y_bytes + cb > static_cast<uint64_t>(h.payload_bytes)) return c;
    c.cbcr = payload + static_cast<size_t>(y_bytes);
    c.w = (h.width + s - 1) / s;
    c.h = (h.height + s - 1) / s;
    c.sub = s;
    c.encoding = h.colour_encoding;
    return c;
}

void encode_sensor_event(const SensorEventV1& e, uint8_t out[kSensorEventBytes]) {
    put<int64_t>(out, 0, e.t_ns);
    put<int32_t>(out, 8, e.type);
    put<int32_t>(out, 12, e.accuracy);
    for (int i = 0; i < 6; ++i) put<float>(out, 16 + 4 * static_cast<size_t>(i), e.v[i]);
}

bool decode_sensor_event(const uint8_t* in, size_t n, SensorEventV1* e) {
    if (!in || !e || n < kSensorEventBytes) return false;
    e->t_ns = get<int64_t>(in, 0);
    e->type = get<int32_t>(in, 8);
    e->accuracy = get<int32_t>(in, 12);
    for (int i = 0; i < 6; ++i) e->v[i] = get<float>(in, 16 + 4 * static_cast<size_t>(i));
    return true;
}

std::string sensor_topic(int32_t type) {
    switch (type) {
        case 1: return "/sensor/accelerometer";
        case 2: return "/sensor/magnetic_field";
        case 4: return "/sensor/gyroscope";
        case 6: return "/sensor/pressure";
        case 9: return "/sensor/gravity";
        case 10: return "/sensor/linear_acceleration";
        case 11: return "/sensor/rotation_vector";
        case 14: return "/sensor/magnetic_field_uncalibrated";
        case 15: return "/sensor/game_rotation_vector";
        case 16: return "/sensor/gyroscope_uncalibrated";
        case 35: return "/sensor/accelerometer_uncalibrated";
        default: return "/sensor/type_" + std::to_string(type);
    }
}

bool CaptureWriter::open(const std::string& path, const std::string& library, const std::string& device_json,
                         const std::string& session_json, uint64_t create_time_ns,
                         const std::map<std::string, std::string>& metadata) {
    if (!mcap_.open(path, kCaptureProfile, library)) return false;
    frame_schema_ = mcap_.add_schema(kFrameSchemaName, kSchemaEncoding, kFrameSchemaText);
    sensor_schema_ = mcap_.add_schema(kSensorSchemaName, kSchemaEncoding, kSensorSchemaText);
    mcap_.add_attachment("device.json", "application/json", create_time_ns, create_time_ns, device_json);
    mcap_.add_attachment("session.json", "application/json", create_time_ns, create_time_ns, session_json);
    mcap_.add_metadata("holoscan_core", metadata);
    return frame_schema_ != 0 && sensor_schema_ != 0 && !mcap_.failed();
}

bool CaptureWriter::write_frame(const std::string& camera_id, const FrameHeaderV1& h, const uint8_t* pixels,
                                uint64_t publish_time_ns) {
    // CO-3: an inflated payload_bytes would make write_message read past the
    // caller's buffer; a null pixels pointer would crash. The expected size is
    // computed from the header (Y plane + chroma tail) and must match exactly.
    if (!pixels || h.payload_bytes != frame_payload_size(h)) return false;
    auto it = camera_channels_.find(camera_id);
    if (it == camera_channels_.end()) {
        const uint16_t ch = mcap_.add_channel(frame_schema_, "/camera/" + camera_id + "/image", kMessageEncoding,
                                              {{"camera_id", camera_id}});
        if (!ch) return false;
        it = camera_channels_.emplace(camera_id, ch).first;
    }
    uint8_t hdr[kFrameHeaderBytes];
    encode_frame_header(h, hdr);
    const bool ok = mcap_.write_message(it->second, static_cast<uint64_t>(h.t_sensor_ns), publish_time_ns, hdr,
                                        sizeof hdr, pixels, h.payload_bytes);
    if (ok) ++frames_;
    return ok;
}

bool CaptureWriter::write_sensor(const SensorEventV1& e, uint64_t publish_time_ns) {
    auto it = sensor_channels_.find(e.type);
    if (it == sensor_channels_.end()) {
        const uint16_t ch = mcap_.add_channel(sensor_schema_, sensor_topic(e.type), kMessageEncoding,
                                              {{"sensor_type", std::to_string(e.type)}});
        if (!ch) return false;
        it = sensor_channels_.emplace(e.type, ch).first;
    }
    uint8_t buf[kSensorEventBytes];
    encode_sensor_event(e, buf);
    const bool ok = mcap_.write_message(it->second, static_cast<uint64_t>(e.t_ns), publish_time_ns, buf, sizeof buf);
    if (ok) ++sensor_events_;
    return ok;
}

bool CaptureWriter::close(const std::string& stats_json, uint64_t time_ns) {
    if (!mcap_.is_open()) return false;
    mcap_.add_attachment("stats.json", "application/json", time_ns, time_ns, stats_json);
    return mcap_.close();
}

}  // namespace holoscan_core
