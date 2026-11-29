// JNI entry points of io.github.foadsf.holoscan.NativeCapture.
// SPDX-License-Identifier: Apache-2.0
#include <jni.h>

#include <memory>
#include <mutex>
#include <string>

#include "imu_reader.hpp"
#include "native_capture.hpp"
#include "holoscan_core/c_api.h"

namespace {

std::mutex g_mu;  // open/close are rare and called from one worker thread; offers use a snapshot pointer
std::unique_ptr<hsc_app::NativeCapture> g_cap;
std::unique_ptr<hsc_app::ImuReader> g_imu;

std::string str(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string r(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return r;
}

}  // namespace

extern "C" {

#define JNI(ret, name) JNIEXPORT ret JNICALL Java_io_github_foadsf_holoscan_NativeCapture_##name

JNI(jint, abiVersion)(JNIEnv*, jclass) { return hsc_abi_version(); }

JNI(jlong, nowNs)(JNIEnv*, jclass) { return static_cast<jlong>(hsc_app::boottime_ns()); }

JNI(jboolean, open)(JNIEnv* env, jclass, jstring path, jstring camera, jstring device, jstring session,
                    jlong create_ns, jstring run_id, jint payload_bytes, jint frame_slots, jint sensor_capacity) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_cap = std::make_unique<hsc_app::NativeCapture>();
    if (!g_cap->open(str(env, path), str(env, camera), str(env, device), str(env, session),
                     static_cast<uint64_t>(create_ns), str(env, run_id), static_cast<size_t>(payload_bytes),
                     static_cast<size_t>(frame_slots), static_cast<size_t>(sensor_capacity))) {
        g_cap.reset();
        return JNI_FALSE;
    }
    return JNI_TRUE;
}

// Never blocks: false means the frame was dropped (queue full, bad shape, or no open capture).
JNI(jboolean, offerFrame)(JNIEnv* env, jclass, jbyteArray header, jobject plane, jint width, jint height,
                          jint row_stride, jint pixel_stride, jlong arrival_ns) {
    hsc_app::NativeCapture* cap = g_cap.get();
    auto* p = static_cast<const uint8_t*>(env->GetDirectBufferAddress(plane));
    if (!cap || !p || !header || env->GetArrayLength(header) != 128) return JNI_FALSE;
    const size_t capacity = static_cast<size_t>(env->GetDirectBufferCapacity(plane));
    uint8_t hdr[128];
    env->GetByteArrayRegion(header, 0, 128, reinterpret_cast<jbyte*>(hdr));
    return cap->offer_frame(hdr, p, capacity, width, height, row_stride, pixel_stride,
                            static_cast<uint64_t>(arrival_ns)) ? JNI_TRUE : JNI_FALSE;
}

JNI(jstring, startImu)(JNIEnv* env, jclass, jstring package_name) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_cap) return env->NewStringUTF("{\"error\":\"no capture\"}");
    if (g_imu) {  // telemetry reader already running: route its events into the capture
        g_imu->set_sink(g_cap.get());
        return env->NewStringUTF(g_imu->describe().c_str());
    }
    g_imu = std::make_unique<hsc_app::ImuReader>();
    return env->NewStringUTF(g_imu->start(str(env, package_name), g_cap.get()).c_str());
}

JNI(void, stopImu)(JNIEnv*, jclass) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_imu.reset();
}

// Telemetry-only IMU (no capture file): feeds gyroNorm()/imuStats() for the steady gate and the live HUD.
// startImu() later reuses the running reader and routes its events into the capture.
JNI(jstring, startTelemetry)(JNIEnv* env, jclass, jstring package_name) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_imu) return env->NewStringUTF("{\"already\":true}");
    g_imu = std::make_unique<hsc_app::ImuReader>();
    return env->NewStringUTF(g_imu->start(str(env, package_name), nullptr).c_str());
}

// Mean |omega| (rad/s) over [t0, t1] on CLOCK_BOOTTIME; NaN if no gyro sample falls inside.
JNI(jfloat, gyroNorm)(JNIEnv*, jclass, jlong t0, jlong t1) {
    return hsc_app::gyro_tap().mean_norm(static_cast<int64_t>(t0), static_cast<int64_t>(t1));
}

JNI(jstring, imuStats)(JNIEnv* env, jclass) { return env->NewStringUTF(hsc_app::gyro_tap().stats().c_str()); }

// Returns the stats JSON, or null if the file could not be finalised.
JNI(jstring, close)(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_imu.reset();
    if (!g_cap) return nullptr;
    bool ok = false;
    const std::string stats = g_cap->close(&ok);
    g_cap.reset();
    return ok ? env->NewStringUTF(stats.c_str()) : nullptr;
}

// Writes a tiny capture (2 synthetic frames, 4 sensor events) straight through the C API. Returns the file
// size in bytes, or a negative value on failure.
JNI(jlong, selfTest)(JNIEnv* env, jclass, jstring path) {
    const std::string p = str(env, path);
    void* cap = hsc_capture_open(p.c_str(), "holoscan-core-android-selftest", "{\"schema\":\"holoscan_core.device/1\"}",
                                 "{\"schema\":\"holoscan_core.session/1\"}", 1000, "selftest");
    if (!cap) return -1;
    constexpr int w = 8, h = 4;
    uint8_t px[w * h];
    holoscan_core::FrameHeaderV1 fh;
    fh.width = w;
    fh.height = h;
    fh.row_stride = w;
    fh.payload_bytes = w * h;
    fh.timestamp_source = holoscan_core::kTsRealtime;
    uint8_t hdr[holoscan_core::kFrameHeaderBytes];
    for (int f = 0; f < 2; ++f) {
        for (int i = 0; i < w * h; ++i) px[i] = static_cast<uint8_t>(i * 7 + f);
        fh.frame_number = f;
        fh.t_sensor_ns = 2000 + f * 33000000;
        fh.t_arrival_ns = fh.t_sensor_ns + 1000;
        holoscan_core::encode_frame_header(fh, hdr);
        if (!hsc_capture_write_frame(cap, "selftest", hdr, px, static_cast<uint64_t>(fh.t_arrival_ns))) return -2;
    }
    for (int k = 0; k < 4; ++k) {
        holoscan_core::SensorEventV1 e;
        e.t_ns = 1500 + k * 5000000;
        e.type = k % 2 ? 1 : 16;
        e.v[0] = 0.1f * static_cast<float>(k);
        uint8_t ev[holoscan_core::kSensorEventBytes];
        holoscan_core::encode_sensor_event(e, ev);
        if (!hsc_capture_write_sensor(cap, ev, static_cast<uint64_t>(e.t_ns + 100))) return -3;
    }
    if (!hsc_capture_close(cap, "{\"frames\":2,\"sensor_events\":4}", 100000000)) return -4;
    return 0;
}

}  // extern "C"
