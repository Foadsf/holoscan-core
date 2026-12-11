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
#include "holoscan_core/marker.hpp"
#include "holoscan_core/recon.hpp"
#ifdef HOLOSCAN_CORE_HAS_VK
#include "vk_sweep.hpp"
#endif

namespace {

std::mutex g_mu;  // guards g_cap/g_imu: open/close/startImu/stopImu take it; offerFrame takes a shared_ptr
                   // snapshot under it, so close() cannot destroy the capture under an in-flight offer (AN-1)
std::shared_ptr<hsc_app::NativeCapture> g_cap;
std::unique_ptr<hsc_app::ImuReader> g_imu;
std::atomic<bool> g_recon_cancel{false};
std::mutex g_recon_mu;  // one reconstruction at a time
#ifdef HOLOSCAN_CORE_HAS_VK
// Plane-sweep GPU backend, created by the first reconstruction that asks for it (guarded by g_recon_mu).
// "auto" uses it only when the synthetic CPU/GPU self-test on this device says so (vk_sweep_auto_ok: parity passed
// on an integrated or discrete GPU; never a software Vulkan device; a virtual one only if not far slower than the
// CPU). The emulator's SwiftShader passes parity at about 100 x the CPU's time.
std::unique_ptr<holoscan_core::VkSweep> g_vk;
bool g_vk_tried = false, g_vk_auto = false;
std::string g_vk_info;  // self-test JSON, or the creation error
#endif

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
    try {
        std::shared_ptr<hsc_app::NativeCapture> old_cap;
        auto next = std::make_shared<hsc_app::NativeCapture>();
        if (!next->open(str(env, path), str(env, camera), str(env, device), str(env, session),
                        static_cast<uint64_t>(create_ns), str(env, run_id), static_cast<size_t>(payload_bytes),
                        static_cast<size_t>(frame_slots), static_cast<size_t>(sensor_capacity))) {
            return JNI_FALSE;
        }
        {
            std::lock_guard<std::mutex> lk(g_mu);
            // Detach g_imu before dropping any prior g_cap so ImuReader::loop never dereferences a freed sink.
            if (g_imu) g_imu->set_sink(nullptr);
            old_cap = std::move(g_cap);
            g_cap = std::move(next);
        }
        return JNI_TRUE;
    } catch (...) {
        return JNI_FALSE;
    }
}

// Never blocks: false means the frame was dropped (queue full, bad shape, or no open capture).
// u_plane / v_plane (the image's chroma planes, or null) add colour to the stored frame; see offer_frame.
JNI(jboolean, offerFrame)(JNIEnv* env, jclass, jbyteArray header, jobject plane, jint width, jint height,
                          jint row_stride, jint pixel_stride, jobject u_plane, jobject v_plane, jint uv_row_stride,
                          jint uv_pixel_stride, jlong arrival_ns) {
    try {
        // AN-1: take a shared_ptr snapshot under g_mu and offer on that.
        std::shared_ptr<hsc_app::NativeCapture> cap;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            cap = g_cap;
        }
        if (!cap || !plane || !header || env->GetArrayLength(header) != 128) return JNI_FALSE;
        auto* p = static_cast<const uint8_t*>(env->GetDirectBufferAddress(plane));
        const jlong cap_len = env->GetDirectBufferCapacity(plane);
        if (!p || cap_len <= 0) return JNI_FALSE;
        const size_t capacity = static_cast<size_t>(cap_len);
        auto* u = u_plane ? static_cast<const uint8_t*>(env->GetDirectBufferAddress(u_plane)) : nullptr;
        auto* v = v_plane ? static_cast<const uint8_t*>(env->GetDirectBufferAddress(v_plane)) : nullptr;
        const jlong u_len = u ? env->GetDirectBufferCapacity(u_plane) : 0;
        const jlong v_len = v ? env->GetDirectBufferCapacity(v_plane) : 0;
        const size_t u_cap = u_len > 0 ? static_cast<size_t>(u_len) : 0;
        const size_t v_cap = v_len > 0 ? static_cast<size_t>(v_len) : 0;
        uint8_t hdr[128];
        env->GetByteArrayRegion(header, 0, 128, reinterpret_cast<jbyte*>(hdr));
        return cap->offer_frame(hdr, p, capacity, width, height, row_stride, pixel_stride, u, u_cap, v, v_cap,
                                uv_row_stride, uv_pixel_stride, static_cast<uint64_t>(arrival_ns))
                   ? JNI_TRUE
                   : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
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
    std::unique_ptr<hsc_app::ImuReader> imu;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        imu = std::move(g_imu);
    }
    imu.reset();  // join looper outside g_mu so offerFrame never blocks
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
    try {
        std::unique_ptr<hsc_app::ImuReader> imu;
        std::shared_ptr<hsc_app::NativeCapture> cap;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            imu = std::move(g_imu);
            cap = std::move(g_cap);
        }
        // Join the IMU looper and flush/close MCAP outside g_mu so in-flight offerFrame calls never block.
        imu.reset();
        if (!cap) return nullptr;
        bool ok = false;
        const std::string stats = cap->close(&ok);
        return ok ? env->NewStringUTF(stats.c_str()) : nullptr;
    } catch (...) {
        return nullptr;
    }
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
        if (!hsc_capture_write_frame(cap, "selftest", hdr, px, static_cast<uint64_t>(fh.t_arrival_ns))) {
            // #24: a write failure must still close (and free) the writer; the early return leaked it.
            hsc_capture_close(cap, "{\"error\":\"selftest write_frame failed\"}", 100000000);
            return -2;
        }
    }
    for (int k = 0; k < 4; ++k) {
        holoscan_core::SensorEventV1 e;
        e.t_ns = 1500 + k * 5000000;
        e.type = k % 2 ? 1 : 16;
        e.v[0] = 0.1f * static_cast<float>(k);
        uint8_t ev[holoscan_core::kSensorEventBytes];
        holoscan_core::encode_sensor_event(e, ev);
        if (!hsc_capture_write_sensor(cap, ev, static_cast<uint64_t>(e.t_ns + 100))) {
            hsc_capture_close(cap, "{\"error\":\"selftest write_sensor failed\"}", 100000000);
            return -3;
        }
    }
    if (!hsc_capture_close(cap, "{\"frames\":2,\"sensor_events\":4}", 100000000)) return -4;
    return 0;
}

// On-device reconstruction (holoscan_core::run_recon): poses, dense depth, TSDF mesh, exports into out_dir.
// options JSON: {"camera", "accel", "num_depths", "dense", "vi_outer", "max_features", "mem_budget_mb",
// "total_mem_mb" and "avail_mem_mb" (device RAM: the processing profile, holoscan_core::processing_profile),
// "depth_backend": "auto" (default: Vulkan when its self-test here passed parity on a real GPU, see
// vk_sweep_auto_ok, else CPU) | "vulkan" (forced, software devices included) | "cpu",
// "marker": "off" (default here) | "4x4_50" | "5x5_100", "marker_size_mm" (60), "marker_ids" ([] = any),
// "marker_apply" (true: metric scale from the marker when one is found), "defer_exports" (true: mesh.stl and
// points.step are left for writeDeferredExport)}. Outputs: trajectory.tum, recon.json, mesh.ply, mesh.glb, mesh.stl,
// points.ply, points.step.
// profile JSON: rig profile or "".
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
    try {
    std::unique_lock<std::mutex> busy(g_recon_mu, std::try_to_lock);
    if (!busy.owns_lock()) return fail("a reconstruction is already running");
    // AN-14: do NOT reset g_recon_cancel here. A cancel issued while this run was queued (or between the
    // Java pre-check and this call) must survive into run_recon. The flag is cleared only when this run
    // finishes, below: a stale cancel from an earlier run is gone by then, and a cancel for the next run
    // is kept on the Java side (ScanActivity's per-run cancelled set) until that run starts.
    struct ClearCancelOnExit {
        ~ClearCancelOnExit() { g_recon_cancel = false; }
    };
    ClearCancelOnExit clear_cancel;
    holoscan_core::ReconOptions opt;
    std::string perr;
    const std::string pj = str(env, profile_json);
    if (!pj.empty()) {
        opt.profile = Json::parse(pj, &perr);
        if (!perr.empty()) return fail("profile JSON: " + perr);
    }
    const std::string oj = str(env, options_json);
    std::string backend = "auto";
    double total_mb = 0, avail_mb = 0;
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
        if (o["depth_backend"].is_string()) backend = o["depth_backend"].str();
        if (o["marker"].is_string() && o["marker"].str() != "off") opt.marker_dict = o["marker"].str();
        if (o["marker_size_mm"].is_number()) opt.marker_size_m = o["marker_size_mm"].num() / 1000.0;
        if (o["marker_ids"].is_array())
            for (size_t i = 0; i < o["marker_ids"].size(); ++i)
                opt.marker_ids.push_back(static_cast<int>(o["marker_ids"][i].num()));
        if (o.has("marker_apply")) opt.marker_apply = o["marker_apply"].boolean(true);
        if (o.has("defer_exports")) opt.defer_exports = o["defer_exports"].boolean(false);
        total_mb = o["total_mem_mb"].num(0);
        avail_mb = o["avail_mem_mb"].num(0);
    }
    // CAP-22: the processing profile from the device RAM (an explicit mem_budget_mb wins)
    if (total_mb > 0) holoscan_core::apply_processing_profile(&opt, total_mb, avail_mb);
    if (!opt.marker_dict.empty()) {
        holoscan_core::MarkerDict md;
        if (!holoscan_core::parse_marker_dict(opt.marker_dict, &md)) return fail("marker: off, 4x4_50 or 5x5_100");
        if (!(opt.marker_size_m > 0.001 && opt.marker_size_m < 2.0)) return fail("marker_size_mm: 1 to 2000");
    }
    if (backend != "auto" && backend != "vulkan" && backend != "cpu") return fail("depth_backend: auto, vulkan or cpu");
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
#ifdef HOLOSCAN_CORE_HAS_VK
    if (backend != "cpu") {
        if (!g_vk_tried) {
            g_vk_tried = true;
            holoscan_core::VkSweepSelftest st;
            holoscan_core::vk_sweep_selftest(&g_vk_info, 160, 120, 64, false, &st);
            g_vk_auto = holoscan_core::vk_sweep_auto_ok(st);
            std::string verr;
            g_vk = holoscan_core::VkSweep::create(&verr);
            if (!g_vk) g_vk_info = verr;
        }
        call(on_log, "vulkan sweep self-test: " + g_vk_info, nullptr);
        if (g_vk && (g_vk_auto || backend == "vulkan")) {
            opt.sweep_backend = "vulkan:" + g_vk->device_name();
            opt.sweep = [&](const holoscan_core::RowPoseView& r, const holoscan_core::RowPoseView* s, int ns,
                            const holoscan_core::SweepParams& sp, float* d) {
                std::string e;
                const int n = g_vk->run(r, s, ns, sp, d, &e);
                if (n < 0) call(on_log, "vulkan sweep fell back to the CPU: " + e, nullptr);
                return n;
            };
        } else if (backend == "vulkan") {
            return fail("no usable Vulkan sweep: " + g_vk_info);
        }
    }
#else
    if (backend == "vulkan") return fail("this build has no Vulkan backend");
#endif
    holoscan_core::ReconOutput out;
    std::string err;
    const bool ok = holoscan_core::run_recon(
        str(env, capture), str(env, out_dir), opt, &out, &err,
        [&](const std::string& line) { call(on_log, line, nullptr); },
        [&](const std::string& stage, double f) { call(on_prog, stage, &f); }, &g_recon_cancel);
    if (!ok) return fail(err.empty() ? "reconstruction failed" : err);
    return env->NewStringUTF(out.summary_json.c_str());
    } catch (const std::exception& e) {
        return fail(e.what());
    } catch (...) {
        return fail("native exception");
    }
}

JNI(void, cancelRecon)(JNIEnv*, jclass) { g_recon_cancel = true; }

// Clears a cancel left over from a finished run (e.g. one that arrived after the native call returned but
// before the Java side noticed the run was done): without it the next run would abort at once. Only called
// when no reconstruction is running; a cancel for a queued run lives in ScanActivity, not in this flag.
JNI(void, clearReconCancel)(JNIEnv*, jclass) { g_recon_cancel = false; }

// A deferred export of a finished reconstruction (holoscan_core::write_deferred_export): kind "stl" (mesh.stl from
// mesh.ply) or "step" (points.step from points.ply). Returns "" on success, else the error.
JNI(jstring, writeDeferredExport)(JNIEnv* env, jclass, jstring dir, jstring kind) {
    try {
        std::string err;
        if (holoscan_core::write_deferred_export(str(env, dir), str(env, kind), &err)) err.clear();
        else if (err.empty()) err = "deferred export failed";
        return env->NewStringUTF(err.c_str());
    } catch (const std::exception& e) {
        return env->NewStringUTF(e.what());
    } catch (...) {
        return env->NewStringUTF("native exception");
    }
}

// CPU vs Vulkan plane sweep on a synthetic scene (vk_sweep_selftest JSON); {"available":false,...} without Vulkan.
JNI(jstring, vkSweepSelftest)(JNIEnv* env, jclass, jint width, jint height, jint depths) {
#ifdef HOLOSCAN_CORE_HAS_VK
    std::string json;
    holoscan_core::vk_sweep_selftest(&json, width, height, depths);
    return env->NewStringUTF(json.c_str());
#else
    (void)width;
    (void)height;
    (void)depths;
    return env->NewStringUTF("{\"available\":false,\"error\":\"built without the Vulkan backend\"}");
#endif
}

}  // extern "C"
