// SPDX-License-Identifier: Apache-2.0
#include "native_capture.hpp"

#include <time.h>

#include <cstdio>
#include <cstring>

#include "holoscan_core/c_api.h"

namespace hsc_app {

uint64_t boottime_ns() {
    timespec ts{};
    clock_gettime(CLOCK_BOOTTIME, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

NativeCapture::~NativeCapture() {
    bool ok = false;
    if (cap_ || writer_.joinable()) close(&ok);
}

bool NativeCapture::open(const std::string& path, const std::string& camera_id, const std::string& device_json,
                         const std::string& session_json, uint64_t create_ns, const std::string& run_id,
                         size_t payload_bytes, size_t frame_slots, size_t sensor_capacity) {
    cap_ = hsc_capture_open(path.c_str(), "holoscan-core-android/0.2.0", device_json.c_str(), session_json.c_str(),
                            create_ns, run_id.c_str());
    if (!cap_) return false;
    camera_id_ = camera_id;
    payload_bytes_ = payload_bytes;
    sensor_capacity_ = sensor_capacity;
    slots_.resize(frame_slots);
    for (Slot& s : slots_) {
        s.bytes.resize(holoscan_core::kFrameHeaderBytes + payload_bytes);
        free_.push_back(&s);
    }
    writer_ = std::thread(&NativeCapture::writer_loop, this);
    return true;
}

bool NativeCapture::offer_frame(const uint8_t* header128, const uint8_t* plane, size_t plane_capacity, int width,
                                int height, int row_stride, int pixel_stride, const uint8_t* u, size_t u_capacity,
                                const uint8_t* v, size_t v_capacity, int uv_row_stride, int uv_pixel_stride,
                                uint64_t arrival_ns) {
    const size_t w = static_cast<size_t>(width), h = static_cast<size_t>(height);
    const bool shape_ok = width > 0 && height > 0 && w * h <= payload_bytes_ && row_stride >= width &&
                          pixel_stride >= 1 &&
                          (h - 1) * static_cast<size_t>(row_stride) + (w - 1) * static_cast<size_t>(pixel_stride) +
                                  1 <= plane_capacity;
    // chroma planes of YUV_420_888: half resolution, rounded up
    const size_t w2 = (w + 1) / 2, h2 = (h + 1) / 2;
    const size_t c_bytes = holoscan_core::chroma_bytes(width, height, kChromaSubsample);
    const size_t uv_need = shape_ok && uv_row_stride > 0 && uv_pixel_stride >= 1
                               ? (h2 - 1) * static_cast<size_t>(uv_row_stride) +
                                         (w2 - 1) * static_cast<size_t>(uv_pixel_stride) + 1
                               : 0;
    const bool chroma_ok = shape_ok && u && v && uv_need > 0 && uv_need <= u_capacity && uv_need <= v_capacity &&
                           w * h + c_bytes <= payload_bytes_;
    Slot* s = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopping_ || !shape_ok || free_.empty()) {
            if (!stopping_ && shape_ok) queue_overflows_++;
            dropped_frames_++;
            return false;
        }
        s = free_.back();
        free_.pop_back();
    }
    std::memcpy(s->bytes.data(), header128, holoscan_core::kFrameHeaderBytes);
    uint8_t* dst = s->bytes.data() + holoscan_core::kFrameHeaderBytes;
    for (size_t y = 0; y < h; ++y) {
        const uint8_t* src = plane + y * static_cast<size_t>(row_stride);
        if (pixel_stride == 1) {
            std::memcpy(dst + y * w, src, w);
        } else {
            for (size_t x = 0; x < w; ++x) dst[y * w + x] = src[x * static_cast<size_t>(pixel_stride)];
        }
    }
    if (chroma_ok) {
        // Cb, Cr interleaved, one sample per 4 x 4 luma pixels: the rounded mean of the 2 x 2 chroma samples inside
        const size_t cw = (w + kChromaSubsample - 1) / kChromaSubsample, ch = (h + kChromaSubsample - 1) / kChromaSubsample;
        const size_t rs = static_cast<size_t>(uv_row_stride), ps = static_cast<size_t>(uv_pixel_stride);
        uint8_t* c = dst + w * h;
        for (size_t j = 0; j < ch; ++j) {
            const size_t y0 = 2 * j, y1 = y0 + 1 < h2 ? y0 + 1 : y0;
            for (size_t i = 0; i < cw; ++i) {
                const size_t x0 = 2 * i, x1 = x0 + 1 < w2 ? x0 + 1 : x0;
                const size_t a = y0 * rs + x0 * ps, b = y0 * rs + x1 * ps, d = y1 * rs + x0 * ps, e = y1 * rs + x1 * ps;
                c[2 * (j * cw + i)] = static_cast<uint8_t>((u[a] + u[b] + u[d] + u[e] + 2) / 4);
                c[2 * (j * cw + i) + 1] = static_cast<uint8_t>((v[a] + v[b] + v[d] + v[e] + 2) / 4);
            }
        }
        uint8_t* hd = s->bytes.data();
        const uint32_t payload = static_cast<uint32_t>(w * h + c_bytes);
        std::memcpy(hd + 100, &payload, 4);  // payload_bytes (little-endian targets only: arm, x86)
        hd[120] = holoscan_core::kChromaCbCr8;
        hd[121] = static_cast<uint8_t>(kChromaSubsample);
    }
    s->arrival_ns = arrival_ns;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopping_) {
            free_.push_back(s);
            dropped_frames_++;
            return false;
        }
        ready_frames_.push_back(s);
    }
    cv_.notify_one();
    return true;
}

void NativeCapture::offer_sensor(const holoscan_core::SensorEventV1& e, uint64_t arrival_ns) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopping_) return;
        if (ready_sensors_.size() >= sensor_capacity_) {
            sensor_dropped_++;
            queue_overflows_++;
            return;
        }
        ready_sensors_.push_back({e, arrival_ns});
    }
    cv_.notify_one();
}

void NativeCapture::writer_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [this] { return stopping_ || !ready_frames_.empty() || !ready_sensors_.empty(); });
        if (ready_frames_.empty() && ready_sensors_.empty()) {
            if (stopping_) return;
            continue;
        }
        std::deque<Sensor> sensors;
        sensors.swap(ready_sensors_);
        Slot* frame = nullptr;
        if (!ready_frames_.empty()) {
            frame = ready_frames_.front();
            ready_frames_.pop_front();
        }
        lk.unlock();
        for (const Sensor& s : sensors) {
            uint8_t buf[holoscan_core::kSensorEventBytes];
            holoscan_core::encode_sensor_event(s.e, buf);
            if (hsc_capture_write_sensor(cap_, buf, s.arrival_ns)) sensor_events_++; else write_errors_++;
            if (s.arrival_ns > last_arrival_ns_) last_arrival_ns_ = s.arrival_ns;
        }
        if (frame) {
            if (hsc_capture_write_frame(cap_, camera_id_.c_str(), frame->bytes.data(),
                                        frame->bytes.data() + holoscan_core::kFrameHeaderBytes, frame->arrival_ns)) {
                frames_++;
            } else {
                write_errors_++;
            }
            if (frame->arrival_ns > last_arrival_ns_) last_arrival_ns_ = frame->arrival_ns;
        }
        lk.lock();
        if (frame) free_.push_back(frame);
    }
}

std::string NativeCapture::stats_json() const {
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "{\"frames\":%llu,\"sensor_events\":%llu,\"dropped_frames\":%llu,\"queue_overflows\":%llu,"
                  "\"sensor_dropped\":%llu,\"write_errors\":%llu}",
                  (unsigned long long)frames_.load(), (unsigned long long)sensor_events_.load(),
                  (unsigned long long)dropped_frames_.load(), (unsigned long long)queue_overflows_.load(),
                  (unsigned long long)sensor_dropped_.load(), (unsigned long long)write_errors_.load());
    return buf;
}

std::string NativeCapture::close(bool* ok) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (writer_.joinable()) writer_.join();
    const std::string stats = stats_json();
    *ok = false;
    if (cap_) {
        const uint64_t t = last_arrival_ns_ > 0 ? last_arrival_ns_ + 1 : boottime_ns();
        *ok = hsc_capture_close(cap_, stats.c_str(), t) != 0;
        cap_ = nullptr;
    }
    return stats;
}

}  // namespace hsc_app
