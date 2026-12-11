// SPDX-License-Identifier: Apache-2.0
#include "imu_reader.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace hsc_app {

void GyroTap::push(int64_t t_ns, float norm) {
    std::lock_guard<std::mutex> lk(mu_);
    t_[head_] = t_ns;
    w_[head_] = norm;
    head_ = (head_ + 1) % kCap;
    if (count_ < kCap) ++count_;
}

float GyroTap::mean_norm(int64_t t0, int64_t t1) const {
    std::lock_guard<std::mutex> lk(mu_);
    double sum = 0;
    int n = 0;
    for (int i = 0; i < count_; ++i) {
        const int k = (head_ - 1 - i + kCap) % kCap;
        if (t_[k] < t0) break;  // samples are in time order, newest first
        if (t_[k] <= t1) {
            sum += w_[k];
            ++n;
        }
    }
    return n ? static_cast<float>(sum / n) : std::numeric_limits<float>::quiet_NaN();
}

std::string GyroTap::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    char buf[160];
    if (count_ == 0) return "{\"gyro_hz\":0,\"norm_rad_s\":null,\"samples\":0}";
    const int64_t newest = t_[(head_ - 1 + kCap) % kCap];
    double sum = 0;
    int n = 0;
    int64_t oldest = newest;
    for (int i = 0; i < count_; ++i) {
        const int k = (head_ - 1 - i + kCap) % kCap;
        if (newest - t_[k] > 500000000LL) break;
        sum += w_[k];
        oldest = t_[k];
        ++n;
    }
    const double span = static_cast<double>(newest - oldest) * 1e-9;
    std::snprintf(buf, sizeof buf, "{\"gyro_hz\":%.1f,\"norm_rad_s\":%.4f,\"samples\":%d}",
                  span > 0 ? (n - 1) / span : 0.0, n ? sum / n : 0.0, count_);
    return buf;
}

GyroTap& gyro_tap() {
    static GyroTap tap;
    return tap;
}

namespace {

constexpr int kTypeAccelerometer = 1, kTypeGyroscope = 4, kTypeMagneticField = 2, kTypeGyroUncal = 16, kTypeAccelUncal = 35;
constexpr int kExtraTypes[] = {4, 35, 1, 16, 14, 2, 6, 15, 11};  // recorded when present and not the primary pick
constexpr int kFallbackRateUs = 5000;  // 200 Hz when the sensor reports no minimum delay

ASensorManager* get_manager(const std::string& pkg) {
#if __ANDROID_API__ >= 26
    return ASensorManager_getInstanceForPackage(pkg.c_str());
#else
    // getInstanceForPackage appeared in API 26; below that the deprecated singleton is the only entry.
    if (__builtin_available(android 26, *)) return ASensorManager_getInstanceForPackage(pkg.c_str());
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    return ASensorManager_getInstance();
#pragma clang diagnostic pop
#endif
}

const ASensor* pick(ASensorManager* m, int preferred, int fallback, int* type) {
    if (const ASensor* s = ASensorManager_getDefaultSensor(m, preferred)) {
        *type = preferred;
        return s;
    }
    if (const ASensor* s = ASensorManager_getDefaultSensor(m, fallback)) {
        *type = fallback;
        return s;
    }
    *type = 0;
    return nullptr;
}

int fastest_rate_us(const ASensor* s) {
    const int d = s ? ASensor_getMinDelay(s) : 0;
    return d > 0 ? d : kFallbackRateUs;
}

}  // namespace

std::string ImuReader::start(const std::string& package_name, NativeCapture* sink) {
    stop();
    sink_.store(sink);
    package_ = package_name;
    mgr_ = get_manager(package_);
    if (!mgr_) return "{\"gyro_type\":0,\"accel_type\":0,\"error\":\"no ASensorManager\"}";
    gyro_ = pick(mgr_, kTypeGyroUncal, kTypeGyroscope, &gyro_type_);
    accel_ = pick(mgr_, kTypeAccelerometer, kTypeAccelUncal, &accel_type_);
    gyro_rate_us_ = fastest_rate_us(gyro_);
    accel_rate_us_ = fastest_rate_us(accel_);
    n_extras_ = 0;
    for (int type : kExtraTypes) {
        if (type == gyro_type_ || type == accel_type_ || n_extras_ >= kMaxExtras) continue;
        if (const ASensor* s = ASensorManager_getDefaultSensor(mgr_, type)) extras_[n_extras_++] = {s, type, fastest_rate_us(s)};
    }
    ready_ = false;
    failed_ = false;
    running_ = true;
    thread_ = std::thread(&ImuReader::loop, this);
    for (int i = 0; i < 200 && !ready_ && !failed_; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return describe();
}

std::string ImuReader::describe() const {
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "{\"gyro_type\":%d,\"accel_type\":%d,\"gyro_period_us\":%d,\"accel_period_us\":%d,\"queue\":%s,\"extras\":[",
                  gyro_type_, accel_type_, gyro_rate_us_, accel_rate_us_, (ready_ && !failed_) ? "true" : "false");
    std::string out = buf;
    for (int i = 0; i < n_extras_; ++i) {
        std::snprintf(buf, sizeof buf, "%s[%d,%d]", i ? "," : "", extras_[i].type, extras_[i].rate_us);
        out += buf;
    }
    return out + "]}";
}

void ImuReader::stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
}

void ImuReader::loop() {
    ALooper* looper = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
    ASensorEventQueue* q = ASensorManager_createEventQueue(mgr_, looper, 1, nullptr, nullptr);
    if (!q) {
        failed_ = true;
        return;
    }
    struct Pick { const ASensor* s; int rate; };
    Pick picks[2 + kMaxExtras] = {{gyro_, gyro_rate_us_}, {accel_, accel_rate_us_}};
    const int n_picks = 2 + n_extras_;
    for (int i = 0; i < n_extras_; ++i) picks[2 + i] = {extras_[i].s, extras_[i].rate_us};
    for (int i = 0; i < n_picks; ++i) {
        const Pick& p = picks[i];
        if (!p.s) continue;
        ASensorEventQueue_enableSensor(q, p.s);
        ASensorEventQueue_setEventRate(q, p.s, p.rate);
    }
    ready_ = true;
    ASensorEvent ev[32];
    while (running_) {
        int fd, events;
        void* data;
        if (ALooper_pollOnce(100, &fd, &events, &data) < 0) continue;
        ssize_t n;
        while ((n = ASensorEventQueue_getEvents(q, ev, 32)) > 0) {
            const uint64_t arrival = boottime_ns();
            NativeCapture* sink = sink_.load();
            for (ssize_t i = 0; i < n; ++i) {
                holoscan_core::SensorEventV1 e;
                e.t_ns = ev[i].timestamp;
                e.type = ev[i].type;
                // #22: ev[i].acceleration.status is only a status for the calibrated vector sensors.
                // In the ASensorEvent union it overlays x_bias for uncalibrated sensors (16/35/14) and
                // the quaternion w for rotation vectors (11/15), so reading it there records the low
                // byte of a float as a bogus accuracy. Emit 0 for those types.
                e.accuracy = (e.type == kTypeAccelerometer || e.type == kTypeGyroscope
                        || e.type == kTypeMagneticField) ? ev[i].acceleration.status : 0;
                std::memcpy(e.v, ev[i].data, sizeof e.v);
                if (e.type == gyro_type_) {  // the tap follows the primary gyro only (extras would double-count)
                    // uncalibrated gyro: data[0..2] rate, data[3..5] the driver's drift estimate
                    const float* d = ev[i].data;
                    const bool unc = e.type == kTypeGyroUncal;
                    const float x = d[0] - (unc ? d[3] : 0.f), y = d[1] - (unc ? d[4] : 0.f),
                                z = d[2] - (unc ? d[5] : 0.f);
                    gyro_tap().push(e.t_ns, std::sqrt(x * x + y * y + z * z));
                }
                if (sink) sink->offer_sensor(e, arrival);
            }
        }
    }
    for (int i = 0; i < n_picks; ++i) {
        if (picks[i].s) ASensorEventQueue_disableSensor(q, picks[i].s);
    }
    ASensorManager_destroyEventQueue(mgr_, q);
}

}  // namespace hsc_app
