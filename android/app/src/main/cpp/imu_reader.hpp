// IMU capture through the NDK sensor API on its own looper thread.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <android/looper.h>
#include <android/sensor.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "native_capture.hpp"

namespace hsc_app {

// Last ~2 s of gyro magnitudes (bias-corrected for the uncalibrated sensor), for the per-frame blur norm and
// live telemetry. Written by the sensor thread, read by the camera and UI threads.
class GyroTap {
public:
    void push(int64_t t_ns, float norm);
    // Mean |omega| (rad/s) over [t0, t1]; NaN when no sample falls inside (or the sensor is absent).
    float mean_norm(int64_t t0, int64_t t1) const;
    // JSON {"gyro_hz", "norm_rad_s", "samples"} over the last 0.5 s.
    std::string stats() const;

private:
    static constexpr int kCap = 1024;
    mutable std::mutex mu_;
    int64_t t_[kCap] = {};
    float w_[kCap] = {};
    int head_ = 0, count_ = 0;
};

GyroTap& gyro_tap();

class ImuReader {
public:
    ~ImuReader() { stop(); }
    // Picks gyro (16 else 4) and accelerometer (1 else 35) at their fastest rate, plus every other present
    // stream of: gyroscope (4), uncalibrated accelerometer (35), magnetometer (14, 2), barometer (6), game rotation
    // vector (15), rotation vector (11). Returns a JSON description of what was chosen; "gyro_type"/"accel_type"
    // are 0 if absent, "extras" lists [type, period_us]. Events go to sink (may be null: telemetry only) and to
    // gyro_tap().
    std::string start(const std::string& package_name, NativeCapture* sink);
    void set_sink(NativeCapture* sink) { sink_.store(sink); }
    std::string describe() const;  // the JSON start() returns
    void stop();

private:
    void loop();

    std::atomic<NativeCapture*> sink_{nullptr};
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::string package_;
    ASensorManager* mgr_ = nullptr;
    const ASensor* gyro_ = nullptr;
    const ASensor* accel_ = nullptr;
    int gyro_type_ = 0, accel_type_ = 0;
    int gyro_rate_us_ = 0, accel_rate_us_ = 0;
    // Every other pose-relevant stream the phone has, recorded alongside (the reconstruction picks its inputs;
    // having both calibrated and uncalibrated IMU streams lets one scan be rebuilt either way).
    struct Extra {
        const ASensor* s;
        int type;
        int rate_us;
    };
    static constexpr int kMaxExtras = 8;
    Extra extras_[kMaxExtras] = {};
    int n_extras_ = 0;
    std::atomic<bool> ready_{false};
    std::atomic<bool> failed_{false};
};

}  // namespace hsc_app
