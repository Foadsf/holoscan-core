// Bounded producer/consumer capture sink: camera and IMU threads enqueue, one writer thread drives the
// core's C API (hsc_capture_*). Producers never block: a full queue drops and counts.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "holoscan_core/capture.hpp"

namespace hsc_app {

uint64_t boottime_ns();  // CLOCK_BOOTTIME == SystemClock.elapsedRealtimeNanos()

class NativeCapture {
public:
    ~NativeCapture();
    // payload_bytes: the largest payload of a frame, Y8 (width*height) plus the chroma plane
    // (holoscan_core::chroma_bytes at kChromaSubsample). Returns false if the file cannot be created.
    bool open(const std::string& path, const std::string& camera_id, const std::string& device_json,
              const std::string& session_json, uint64_t create_ns, const std::string& run_id,
              size_t payload_bytes, size_t frame_slots, size_t sensor_capacity);
    // header128: encoded FrameHeaderV1 of a luma-only frame. plane: Y plane with row_stride bytes per row (copied
    // compact). u, v: the 4:2:0 chroma planes of the same image (ceil(w/2) x ceil(h/2) samples, uv_row_stride bytes
    // per row, uv_pixel_stride between samples), or nullptr. With usable chroma the slot gets Cb, Cr after the Y
    // plane, each the mean of 2 x 2 chroma samples (4 x 4 luma pixels), and the stored header says so
    // (payload_bytes, chroma_format, chroma_subsample); otherwise the frame stays luma-only.
    bool offer_frame(const uint8_t* header128, const uint8_t* plane, size_t plane_capacity, int width,
                     int height, int row_stride, int pixel_stride, const uint8_t* u, size_t u_capacity,
                     const uint8_t* v, size_t v_capacity, int uv_row_stride, int uv_pixel_stride,
                     uint64_t arrival_ns);
    static constexpr int kChromaSubsample = 4;
    void offer_sensor(const holoscan_core::SensorEventV1& e, uint64_t arrival_ns);
    // Drains the queues, writes stats.json into the file and closes it. Returns the stats as JSON.
    std::string close(bool* ok);

private:
    struct Slot {
        std::vector<uint8_t> bytes;  // 128-byte header then payload
        uint64_t arrival_ns = 0;
    };
    struct Sensor {
        holoscan_core::SensorEventV1 e;
        uint64_t arrival_ns;
    };
    void writer_loop();
    std::string stats_json() const;

    void* cap_ = nullptr;
    std::string camera_id_;
    size_t payload_bytes_ = 0, sensor_capacity_ = 0;
    std::vector<Slot> slots_;
    std::vector<Slot*> free_;
    std::deque<Slot*> ready_frames_;
    std::deque<Sensor> ready_sensors_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopping_ = false;
    std::thread writer_;
    uint64_t last_arrival_ns_ = 0;
    std::atomic<uint64_t> frames_{0}, sensor_events_{0}, dropped_frames_{0}, queue_overflows_{0},
        sensor_dropped_{0}, write_errors_{0};
};

}  // namespace hsc_app
