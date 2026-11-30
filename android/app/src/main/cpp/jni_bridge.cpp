// JNI entry points of io.github.foadsf.holoscan.NativeCapture.
// SPDX-License-Identifier: Apache-2.0
#include <jni.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "imu_reader.hpp"
#include "native_capture.hpp"
#include "holoscan_core/c_api.h"
#include "holoscan_core/json.hpp"
#include "holoscan_core/recon.hpp"

namespace {

std::mutex g_mu;  // open/close are rare and called from one worker thread; offers use a snapshot pointer
std::unique_ptr<hsc_app::NativeCapture> g_cap;
std::unique_ptr<hsc_app::ImuReader> g_imu;
std::atomic<bool> g_recon_cancel{false};
std::mutex g_recon_mu;  // one reconstruction at a time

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

// On-device reconstruction (holoscan_core::run_recon): poses, dense depth, TSDF mesh, exports into out_dir.
// options JSON: {"camera", "accel", "num_depths", "dense", "vi_outer", "max_features"}; profile JSON: rig profile or "".
// listener: onProgress(String stage, double fraction) and onLog(String line), called on this (the caller's)
// thread only; blocking in onProgress pauses the pipeline (thermal guard). Returns recon.json, or
// {"error": ..., "cancelled": bool}.
JNI(jstring, reconstruct)(JNIEnv* env, jclass, jstring capture, jstring out_dir, jstring profile_json,
                          jstring options_json, jobject listener) {
    using holoscan_core::Json;
    using holoscan_core::json_quote;
    auto fail = [&](const std::string& e) {
        const std::string j = "{\"error\":" + json_quote(e) + ",\"cancelled\":" + (g_recon_cancel ? "true" : "false") + "}";
        return env->NewStringUTF(j.c_str());
    };
    std::unique_lock<std::mutex> busy(g_recon_mu, std::try_to_lock);
    if (!busy.owns_lock()) return fail("a reconstruction is already running");
    g_recon_cancel = false;
    holoscan_core::ReconOptions opt;
    std::string perr;
    const std::string pj = str(env, profile_json);
    if (!pj.empty()) {
        opt.profile = Json::parse(pj, &perr);
        if (!perr.empty()) return fail("profile JSON: " + perr);
    }
    const std::string oj = str(env, options_json);
    if (!oj.empty()) {
        const Json o = Json::parse(oj, &perr);
        if (!perr.empty()) return fail("options JSON: " + perr);
        if (o["camera"].is_string()) opt.camera_id = o["camera"].str();
        if (o["accel"].is_string()) opt.accel = o["accel"].str();
        if (o["num_depths"].is_number()) opt.num_depths = static_cast<int>(o["num_depths"].num());
        if (o["vi_outer"].is_number()) opt.vi_outer = static_cast<int>(o["vi_outer"].num());
        if (o["max_features"].is_number()) opt.max_features = static_cast<int>(o["max_features"].num());
        if (o["mem_budget_mb"].is_number()) opt.mem_budget_bytes = o["mem_budget_mb"].num() * 1048576.0;
        if (o.has("dense")) opt.dense = o["dense"].boolean(true);
    }
    jclass lc = listener ? env->GetObjectClass(listener) : nullptr;
    jmethodID on_prog = lc ? env->GetMethodID(lc, "onProgress", "(Ljava/lang/String;D)V") : nullptr;
    jmethodID on_log = lc ? env->GetMethodID(lc, "onLog", "(Ljava/lang/String;)V") : nullptr;
    if (env->ExceptionCheck()) env->ExceptionClear();
    const std::thread::id me = std::this_thread::get_id();  // worker threads are not attached to the JVM
    auto call = [&](jmethodID m, const std::string& s, const double* frac) {
        if (!m || std::this_thread::get_id() != me) return;
        jstring js = env->NewStringUTF(s.c_str());
        if (frac) env->CallVoidMethod(listener, m, js, *frac);
        else env->CallVoidMethod(listener, m, js);
        env->DeleteLocalRef(js);
        if (env->ExceptionCheck()) env->ExceptionClear();
    };
    holoscan_core::ReconOutput out;
    std::string err;
    const bool ok = holoscan_core::run_recon(
        str(env, capture), str(env, out_dir), opt, &out, &err,
        [&](const std::string& line) { call(on_log, line, nullptr); },
        [&](const std::string& stage, double f) { call(on_prog, stage, &f); }, &g_recon_cancel);
    if (!ok) return fail(err.empty() ? "reconstruction failed" : err);
    return env->NewStringUTF(out.summary_json.c_str());
}

JNI(void, cancelRecon)(JNIEnv*, jclass) { g_recon_cancel = true; }

}  // extern "C"
