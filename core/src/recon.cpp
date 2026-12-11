// holoscan-core: capture -> metric poses -> dense mesh on the device. Port of python/holoscan_core/pipeline.py
// (estimate_poses, recon_summary, run), dense.py (reconstruct, select_keyframes, depth_range) and blur.py.
// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/recon.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <system_error>
#include <thread>

#include <cstring>

#include "holoscan_core/colour.hpp"
#include "holoscan_core/marker.hpp"
#include "holoscan_core/stereo.hpp"
#include "checked.hpp"
#include "holoscan_core/track_merge.hpp"
#include "parallel.hpp"

namespace holoscan_core {

namespace {

constexpr int32_t kAccel = 1, kGyro = 4, kGyroUncal = 16, kAccelUncal = 35;

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

std::string jv3(const V3& v) {
    return "[" + json_num(v[0]) + ", " + json_num(v[1]) + ", " + json_num(v[2]) + "]";
}

std::string jbool(bool b) { return b ? "true" : "false"; }

std::string strip_braces(const std::string& obj) {
    if (obj.size() >= 2 && obj.front() == '{' && obj.back() == '}') return obj.substr(1, obj.size() - 2);
    return obj;
}

// recon.json "readout": the readout the outputs use and how the VI-BA got it
std::string readout_json(const PoseEstimate& pr, const ReadoutFit& rf) {
    const double p = pr.readout_prior_ms;
    return "{\"prior_ms\": " + json_num(p) + ", \"prior_source\": " + json_quote(pr.readout_source) +
           ", \"mode\": " + json_quote(rf.mode) + ", \"readout_ms\": " + json_num(p * rf.scale) +
           ", \"sigma_ms\": " + json_num(p * rf.sigma) + ", \"scale\": " + json_num(rf.scale) +
           ", \"prior_sigma\": " + json_num(rf.prior_sigma) + ", \"freed\": " + jbool(rf.freed) +
           ", \"data_sigma\": " + json_num(rf.sigma_data) + ", \"corr_t_d\": " + json_num(rf.corr_td) +
           ", \"data_scale\": " + json_num(rf.data_scale) + ", \"consistency_sigma\": " + json_num(rf.consistency) +
           ", \"stamp_shift_ms\": " + json_num(-0.5 * (rf.scale - 1.0) * p) + ", \"gate\": " + json_quote(rf.gate) +
           "}";
}

std::string join(const std::string& dir, const char* name) {
    if (dir.empty()) return name;
    const char last = dir.back();
    return (last == '/' || last == '\\') ? dir + name : dir + "/" + name;
}

const Json& profile_camera(const Json& profile, const std::string& camera_id) {
    return profile["cameras"][camera_id];
}

void emit(const ReconLog& log, const std::string& s) {
    if (log) log(s);
}

// Wall time per stage: when each stage name is first reported. run_recon resets it and writes stage_ms; one
// reconstruction runs on one thread, so a thread_local is enough.
struct StageClock {
    std::vector<std::pair<std::string, std::chrono::steady_clock::time_point>> starts;
    void mark(const char* stage) {
        if (starts.empty() || starts.back().first != stage) {
            for (const auto& s : starts)
                if (s.first == stage) return;  // a stage reported again later (e.g. "export" 1.0) keeps its start
            starts.emplace_back(stage, std::chrono::steady_clock::now());
        }
    }
    std::string json() const {
        std::string s = "{";
        const auto end = std::chrono::steady_clock::now();
        for (size_t i = 0; i < starts.size(); ++i) {
            const auto t1 = i + 1 < starts.size() ? starts[i + 1].second : end;
            if (i) s += ", ";
            s += json_quote(starts[i].first) + ": " +
                 json_num(std::chrono::duration<double, std::milli>(t1 - starts[i].second).count());
        }
        return s + "}";
    }
};
thread_local StageClock g_stage_clock;

void report(const ReconProgress& p, const char* stage, double frac) {
    g_stage_clock.mark(stage);
    if (p) p(stage, frac);
}

bool cancelled(const std::atomic<bool>* c) { return c && c->load(); }

}  // namespace

// ------------------------------------------------------------------------------------------------ geometry
M3 device_from_camera(const std::string& facing, int sensor_orientation) {
    const double th = sensor_orientation * M_PI / 180.0;
    const V3 y = v3(-std::sin(th), -std::cos(th), 0.0);
    const V3 z = v3(0.0, 0.0, facing != "front" ? -1.0 : 1.0);
    const V3 x = cross(y, z);
    M3 R{{x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]}};
    for (double& v : R) v = std::round(v * 1e12) / 1e12;
    return R;
}

M3 camera_rotation(const Json& device, const std::string& camera_id, const Json& profile) {
    const Json& cam = profile_camera(profile, camera_id);
    if (cam.has("R_dc")) {
        const Json& r = cam["R_dc"];
        M3 R = eye3();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) R[3 * i + j] = r[i][j].num();
        return R;
    }
    const Json& c = device["cameras"][camera_id];
    const std::string facing = c["facing"].is_string() ? c["facing"].str() : "back";
    const int so = c.has("sensor_orientation") ? static_cast<int>(c["sensor_orientation"].num(90)) : 90;
    return device_from_camera(facing, so);
}

void center_crop(double W0, double H0, double w, double h, double* ox, double* oy, double* s) {
    // largest centred w:h window of a W0 x H0 frame, then scaled to w x h: offset (ox, oy) in W0-frame units, scale s
    // CO-17: a zero/negative W0/H0 or w/h made s inf/NaN below; callers validate, this is the last line of defence.
    if (!(W0 > 0) || !(H0 > 0) || !(w > 0) || !(h > 0)) { *ox = *oy = 0; *s = 0; return; }
    double cw = W0, ch = W0 * h / w;
    if (ch > H0) {
        ch = H0;
        cw = H0 * w / h;
    }
    *ox = (W0 - cw) / 2;
    *oy = (H0 - ch) / 2;
    *s = w / cw;
}

double focus_breathing_scale(double f_mm, double d_cal, double d_scan, double delta) {
    const double f = f_mm * 1e-3;  // thin lens: image distance v(D) = f / (1 - f D), fx proportional to v
    // CO-17: a zero denominator (1 - f*(d_scan+delta) == 0) gave an inf scale.
    const double den = 1 - f * (d_scan + delta);
    if (!std::isfinite(f) || !std::isfinite(den) || std::fabs(den) < 1e-12) return 1.0;
    const double num = 1 - f * (d_cal + delta);
    if (!std::isfinite(num)) return 1.0;
    return num / den;
}

bool resolve_intrinsics(const FrameHeaderV1& h, const Json& device, const std::string& camera_id,
                        const Json& profile, Intrinsics* K, std::string* error) {
    const int w = h.width, hh = h.height;
    const std::string pname = profile["name"].is_string() ? profile["name"].str() : "?";
    const Json& cam = profile_camera(profile, camera_id);
    const Json& dev = device["cameras"][camera_id];
    if (h.fx > 0 && h.fy > 0 && std::isfinite(h.fx) && std::isfinite(h.fy) && std::isfinite(h.cx) &&
        std::isfinite(h.cy)) {
        K->fx = h.fx;
        K->fy = h.fy;
        K->cx = h.cx;
        K->cy = h.cy;
        K->source = "frame header";
    } else if (cam.is_object() && cam.size()) {
        // Camera2 centre-crops a stream whose aspect differs from the profile's frame (SCALER_CROP_REGION rule)
        // CO-17: the device branch checked lens_distortion for finiteness but this
        // profile branch never did; W0 == 0 gave s = inf and inf fx/fy.
        const double W0 = cam["width"].num(), H0 = cam["height"].num();
        if (!(W0 > 0) || !(H0 > 0) || !std::isfinite(W0) || !std::isfinite(H0) || w <= 0 || hh <= 0) {
            *error = "profile camera needs a positive width/height";
            return false;
        }
        const double fx0 = cam["fx"].num(), fy0 = cam["fy"].num(), cx0 = cam["cx"].num(), cy0 = cam["cy"].num();
        if (!(fx0 > 0) || !(fy0 > 0) || !std::isfinite(fx0) || !std::isfinite(fy0) || !std::isfinite(cx0) ||
            !std::isfinite(cy0)) {
            *error = "profile camera needs finite positive fx/fy and finite cx/cy";
            return false;
        }
        double ox, oy, s;
        center_crop(W0, H0, w, hh, &ox, &oy, &s);
        K->fx = cam["fx"].num() * s;
        K->fy = cam["fy"].num() * s;
        K->cx = (cam["cx"].num() - ox + 0.5) * s - 0.5;
        K->cy = (cam["cy"].num() - oy + 0.5) * s - 0.5;
        K->source = "profile " + pname;
        if (ox > 0.25 || oy > 0.25) K->source += fmt(" (centre crop of %gx%g)", W0, H0);
    } else {
        const Json& fl = dev["focal_lengths_mm"];
        const double f_mm = (fl.is_array() && fl.size()) ? fl[0].num() : h.focal_length_mm;
        const Json& size = dev["physical_size_mm"];
        if (w > 0 && hh > 0 && std::isfinite(f_mm) && f_mm > 0 && size.is_array() && size.size() &&
            std::isfinite(size[0].num()) && size[0].num() > 0) {
            // the stream spans the full sensor width only when it is at least as wide as the sensor's aspect
            double ox, oy, s;
            const double sw = size[0].num(),
                         sh = (size.size() > 1 && std::isfinite(size[1].num()) && size[1].num() > 0) ? size[1].num()
                                                                                                     : sw * hh / w;
            center_crop(sw, sh, w, hh, &ox, &oy, &s);
            K->fx = K->fy = f_mm * s;
            K->cx = w / 2.0 - 0.5;
            K->cy = hh / 2.0 - 0.5;
            K->source = "spec-sheet estimate (focal length / sensor width)";
        } else {
            *error = "no intrinsics: capture has no calibration, no profile given, no focal length/sensor size";
            return false;
        }
    }
    // distortion: device metadata (Android [k1,k2,k3,p1,p2]) > profile (OpenCV order) > none
    for (double& d : K->dist) d = 0;
    K->dist_source = "none";
    if (dev.has("lens_distortion") && !dev["lens_distortion"].is_null()) {
        const std::vector<double> d = dev["lens_distortion"].numbers();
        bool fin = d.size() == 5;
        for (double v : d) fin = fin && std::isfinite(v);
        if (!fin) {
            *error = "lens_distortion needs 5 finite coefficients [k1,k2,k3,p1,p2]";
            return false;
        }
        const double o[5] = {d[0], d[1], d[3], d[4], d[2]};
        std::copy(o, o + 5, K->dist);
        K->dist_source = "device metadata lens_distortion";
    } else if (cam.has("dist") && !cam["dist"].is_null()) {
        const std::vector<double> d = cam["dist"].numbers();
        if (d.size() != 4 && d.size() != 5) {
            *error = "profile dist needs [k1,k2,p1,p2(,k3)]";
            return false;
        }
        for (double v : d)
            if (!std::isfinite(v)) {  // CO-17: profile dist was never checked finite
                *error = "profile dist needs finite coefficients";
                return false;
            }
        std::copy(d.begin(), d.end(), K->dist);
        K->dist_source = "profile " + pname + " dist";
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ blur
std::vector<double> frame_blur_px(const GyroIntegrator& g, const std::vector<int64_t>& t_sensor_ns,
                                  const std::vector<double>& exposure_s, double f_px, double t_d, const V3& b_g,
                                  int samples) {
    // CO-5: duplicate gyro timestamps give dt == 0 and theta == 0, so (1/dt)*theta
    // is inf * 0 = NaN; ni == 0 made tm.front()/w.front() UB; samples == 1 divided
    // by (samples - 1.0) == 0.
    if (samples < 2) samples = 2;
    const size_t ni = g.theta.size();
    if (ni == 0 || g.t.size() < ni + 1) return std::vector<double>(t_sensor_ns.size(), 0.0);
    std::vector<double> tm;
    std::vector<V3> w;
    tm.reserve(ni);
    w.reserve(ni);
    for (size_t i = 0; i < ni; ++i) {
        const double dt = g.t[i + 1] - g.t[i];
        // Issue #27 / CO-5: skip zero-length intervals (duplicate timestamps) instead of inserting synthetic 0 rates.
        if (!(dt > 0)) continue;
        w.push_back((1.0 / dt) * g.theta[i] - b_g);
        tm.push_back(0.5 * (g.t[i] + g.t[i + 1]));
    }
    if (tm.empty()) return std::vector<double>(t_sensor_ns.size(), 0.0);
    auto interp = [&](double t) {  // np.interp per component (clamped)
        if (!std::isfinite(t)) return V3{};
        if (t <= tm.front()) return w.front();
        if (t >= tm.back()) return w.back();
        const size_t k = static_cast<size_t>(std::upper_bound(tm.begin(), tm.end(), t) - tm.begin()) - 1;
        const double dtm = tm[k + 1] - tm[k];
        const double a = dtm > 0 ? (t - tm[k]) / dtm : 0.0;  // duplicate interval mid-times
        return (1 - a) * w[k] + a * w[k + 1];
    };
    std::vector<double> out(t_sensor_ns.size());
    for (size_t f = 0; f < out.size(); ++f) {
        const double t0 = (static_cast<double>(t_sensor_ns[f]) - g.t0_ns) * 1e-9 + t_d;
        double s = 0;
        for (int k = 0; k < samples; ++k) s += norm(interp(t0 + exposure_s[f] * k / (samples - 1.0)));
        out[f] = s / samples * f_px * exposure_s[f];
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ poses
void PoseEstimate::pose_at_rows(int frame, std::vector<double>* R9, std::vector<double>* C3) const {
    const int h = timing.height, n = static_cast<int>(p_wc.size());
    R9->resize(9 * static_cast<size_t>(h));
    C3->resize(3 * static_cast<size_t>(h));
    const double td = sfm.t_d;
    std::vector<double> an;
    if (!intra.valid()) an = timing.anchors(gyro, td);
    for (int r = 0; r < h; ++r) {
        const double t = timing.row_time(gyro, frame, r, td);
        const M3 R = R_align * gyro.rotation_s(t, &sfm.b_g);
        std::copy(R.begin(), R.end(), R9->begin() + 9 * r);
        V3 C;
        if (intra.valid()) {
            C = p_wc[frame] + R_align * (scale_fix * intra.metric(frame, r, td));
        } else {  // sfm.interp_weights with INTERP_ORDER 2 (linear between the bracketing anchors)
            const int k = std::min(2, n);
            const int ia = t >= an[frame] ? frame : frame - 1;
            const int k0 = std::max(0, std::min(ia - (k / 2 - 1), n - k));
            if (k == 1) {
                C = p_wc[k0];
            } else {
                const double T0 = an[k0], T1 = an[k0 + 1];
                C = ((t - T1) / (T0 - T1)) * p_wc[k0] + ((t - T0) / (T1 - T0)) * p_wc[k0 + 1];
            }
        }
        std::copy(C.begin(), C.end(), C3->begin() + 3 * r);
    }
}

bool estimate_poses(CaptureFile* cap, const ReconOptions& opt, PoseEstimate* out, std::string* error,
                    const ReconLog& log, const ReconProgress& progress, const std::atomic<bool>* cancel) {
    if (cap->frames.empty()) {
        *error = "capture has no frames";
        return false;
    }
    const std::string cam = opt.camera_id.empty() ? cap->frames[0].camera_id : opt.camera_id;
    cap->frames.erase(std::remove_if(cap->frames.begin(), cap->frames.end(),
                                     [&](const CaptureFrame& f) { return f.camera_id != cam; }),
                      cap->frames.end());
    auto& frames = cap->frames;
    const int n = static_cast<int>(frames.size());
    if (n < 5) {
        *error = fmt("camera %s: only %d frames", cam.c_str(), n);
        return false;
    }
    for (const auto& f : frames)
        if (f.header.pixel_format != kPixY8 || f.header.width != frames[0].header.width ||
            f.header.height != frames[0].header.height || !f.pixels) {
            *error = "frames must be Y8 with one size";
            return false;
        }
    out->camera_id = cam;
    std::vector<std::string> warnings;

    // camera clock (pipeline.apply_camera_clock)
    int unknown = 0;
    for (const auto& f : frames) unknown += f.header.timestamp_source != kTsRealtime;
    const Json& offj = cap->session["camera_clock_offset_ns"];
    bool has_off = false;
    int64_t off = 0;
    if (!offj.is_null()) {
        const double v = offj.num(NAN);
        if (std::isfinite(v) && std::fabs(v) <= 9.0e18) {  // CO-12: llround of a huge double is UB
            has_off = true;
            off = static_cast<int64_t>(std::llround(v));
        } else {
            warnings.push_back("session camera_clock_offset_ns is not a number; ignored");
        }
    }
    bool off_applied = false;
    if (!unknown) {
        if (has_off && off)
            warnings.push_back(fmt("camera_clock_offset_ns %lld ignored: frames are stamped on the REALTIME clock",
                                   static_cast<long long>(off)));
    } else if (has_off) {
        for (auto& f : frames)
            if (f.header.timestamp_source != kTsRealtime) f.header.t_sensor_ns += off;
        off_applied = true;
        warnings.push_back(fmt("%d/%d frames have an UNKNOWN timestamp source; applied camera_clock_offset_ns %lld "
                               "from the session metadata",
                               unknown, n, static_cast<long long>(off)));
    } else {
        warnings.push_back(fmt("%d/%d frames have an UNKNOWN timestamp source and the session has no "
                               "camera_clock_offset_ns: assuming the camera clock equals the IMU clock "
                               "(t_d absorbs any offset)",
                               unknown, n));
    }
    const std::string clock_json =
        "{\"timestamp_source\": " +
        json_quote(!unknown ? "realtime" : unknown == n ? "unknown" : "mixed") +
        ", \"unknown_frames\": " + std::to_string(unknown) + ", \"camera_clock_offset_applied\": " +
        jbool(off_applied) + ", \"camera_clock_offset_ns\": " + std::to_string(off_applied ? off : 0) + "}";

    // rolling shutter (pipeline.apply_rolling_shutter_fallback)
    int zero = 0;
    for (const auto& f : frames) zero += f.header.rolling_shutter_skew_ns <= 0;
    const Json& msj = profile_camera(opt.profile, cam)["rolling_shutter_ms"];
    const double ms = msj.is_null() ? NAN : msj.num(NAN);
    std::string rs_src = zero ? "none" : "header", rs_ms = "null";
    if (zero && std::isfinite(ms) && ms > 0) {
        for (auto& f : frames)
            if (f.header.rolling_shutter_skew_ns <= 0) f.header.rolling_shutter_skew_ns = std::llround(ms * 1e6);
        rs_src = "profile";
        rs_ms = json_num(ms);
        warnings.push_back(fmt("%d/%d frames report no rolling-shutter skew; using the profile readout %g ms", zero, n, ms));
    } else if (zero) {
        warnings.push_back(fmt("%d/%d frames report no rolling-shutter skew and the profile has no rolling_shutter_ms: "
                               "treating the shutter as global (skew 0)",
                               zero, n));
    }
    // Camera2 SENSOR_TIMESTAMP / ROLLING_SHUTTER_SKEW refer to the active array's first and last rows, but a stream
    // of another aspect is a centre crop of it (the SM-N950F reports 32.0 ms skew for 1440x1080 and 1280x720
    // alike): move each timestamp to the first stream row and shrink the skew to the band (pipeline.apply_crop_timing)
    std::string crop_json = "null";
    {
        const Json& aa = cap->device["cameras"][cam]["active_array"];
        const Json& pc = profile_camera(opt.profile, cam);
        double W0 = 0, H0 = 0;
        if (aa.is_array() && aa.size() == 4 && aa[2].num() > aa[0].num() && aa[3].num() > aa[1].num()) {
            W0 = aa[2].num() - aa[0].num();
            H0 = aa[3].num() - aa[1].num();
        } else if (pc.is_object() && pc["width"].num(0) > 0 && pc["height"].num(0) > 0) {
            W0 = pc["width"].num();
            H0 = pc["height"].num();
        }
        for (auto& f : frames) {
            if (W0 <= 0 || f.header.rolling_shutter_skew_ns <= 0 || f.header.height < 2) continue;
            double ox, oy, s;
            center_crop(W0, H0, f.header.width, f.header.height, &ox, &oy, &s);
            if (oy < 0.25) continue;
            const double skew = static_cast<double>(f.header.rolling_shutter_skew_ns), first = oy + 0.5 / s - 0.5;
            f.header.t_sensor_ns += std::llround(skew * first / (H0 - 1));
            f.header.rolling_shutter_skew_ns = std::llround(skew * (f.header.height - 1) / s / (H0 - 1));
            crop_json = "{\"active_rows\": " + json_num(H0) + ", \"first_row\": " + json_num(first) +
                        ", \"offset_ms\": " + json_num(skew * first / (H0 - 1) * 1e-6) +
                        ", \"stream_skew_ms\": " + json_num(f.header.rolling_shutter_skew_ns * 1e-6) + "}";
        }
    }
    const std::string rs_json = "{\"rolling_shutter_source\": " + json_quote(rs_src) + ", \"rolling_shutter_ms\": " +
                                rs_ms + ", \"crop_timing\": " + crop_json + "}";
    for (const auto& w : warnings) emit(log, "warning: " + w);

    Intrinsics& K = out->K;
    if (!resolve_intrinsics(frames[0].header, cap->device, cam, opt.profile, &K, error)) return false;
    if (opt.focus_breathing == "thin_lens" && K.source.rfind("profile", 0) == 0) {
        const Json& pc = profile_camera(opt.profile, cam);
        std::vector<double> fd;
        double f_mm = 0;
        for (const auto& f : frames)
            if (f.header.focus_distance_diopters > 0) {
                fd.push_back(f.header.focus_distance_diopters);
                f_mm = f.header.focal_length_mm;
            }
        if (pc.has("focus_diopters") && !fd.empty() && f_mm > 0) {
            const double d_cal = pc["focus_diopters"].num(), d_scan = median(fd);
            const double delta = pc.has("focus_offset_diopters") ? pc["focus_offset_diopters"].num() : 0.0;
            const double s = focus_breathing_scale(f_mm, d_cal, d_scan, delta);
            K.fx *= s;
            K.fy *= s;
            K.source += fmt(", focus breathing x%.5f (scan %.3f D, calibration %.3f D, f %.2f mm)", s, d_scan, d_cal,
                            f_mm);
        } else {
            K.source += ", focus breathing not applied (no calibration focus or no reported focus)";
        }
        emit(log, "intrinsics: " + K.source);
    }
    const M3 R_dc = camera_rotation(cap->device, cam, opt.profile);

    // IMU in the camera frame: uncalibrated gyro first (BA estimates the bias), calibrated accel first
    const auto* gs = cap->sensor({kGyroUncal, kGyro});
    const auto* as = opt.accel == "uncal" ? cap->sensor({kAccelUncal, kAccel}) : cap->sensor({kAccel, kAccelUncal});
    auto type_of = [&](const std::vector<SensorSample>* p) {
        for (const auto& kv : cap->sensors)
            if (&kv.second == p) return kv.first;
        return 0;
    };
    out->gyro_type = type_of(gs);
    out->accel_type = type_of(as);
    emit(log, fmt("imu: gyro type %d, accel type %d", out->gyro_type, out->accel_type));
    if (!gs || !as || gs->size() < 10 || as->size() < 10) {
        *error = "capture has too few gyroscope/accelerometer events for visual-inertial recon";
        return false;
    }
    std::vector<int64_t> tg;
    std::vector<V3> wg;
    for (const auto& s : *gs) {
        tg.push_back(s.t_ns);
        wg.push_back(mtv(R_dc, v3(s.v[0], s.v[1], s.v[2])));
    }
    out->t_acc.clear();
    out->acc.clear();
    for (const auto& s : *as) {
        out->t_acc.push_back(s.t_ns);
        out->acc.push_back(mtv(R_dc, v3(s.v[0], s.v[1], s.v[2])));
    }
    report(progress, "gyro", 0.0);
    out->gyro = GyroIntegrator(tg, wg);
    const GyroIntegrator& gyro = out->gyro;
    FrameTiming& tm = out->timing;
    tm.t_sensor_ns.clear();
    tm.exposure_s.clear();
    tm.skew_s.clear();
    for (const auto& f : frames) {
        tm.t_sensor_ns.push_back(f.header.t_sensor_ns);
        tm.exposure_s.push_back(f.header.exposure_ns * 1e-9);
        tm.skew_s.push_back(f.header.rolling_shutter_skew_ns * 1e-9);
    }
    tm.height = frames[0].header.height;
    out->readout_prior_ms = 0;
    for (double k : tm.skew_s) out->readout_prior_ms += k * 1e3 / n;
    out->readout_source = rs_src;
    report(progress, "gyro", 1.0);

    // tracks
    const std::vector<double> a0 = tm.anchors(gyro, opt.t_d0);
    std::vector<M3> R_rel(n - 1);
    {
        M3 prev = gyro.rotation_s(a0[0]);
        for (int i = 0; i + 1 < n; ++i) {
            const M3 cur = gyro.rotation_s(a0[i + 1]);
            R_rel[i] = transpose(prev) * cur;
            prev = cur;
        }
    }
    std::vector<GrayImage> imgs(n);
    for (int i = 0; i < n; ++i)
        imgs[i] = GrayImage{frames[i].pixels, frames[i].header.width, frames[i].header.height,
                            static_cast<int>(frames[i].header.row_stride)};
    TrackerParams tp;
    tp.max_features = opt.max_features;
    report(progress, "tracks", 0.0);
    Tracks tr = track_frames(imgs, K, R_rel, tp, [&](int i, int nn) {
        report(progress, "tracks", static_cast<double>(i + 1) / nn);
        return !cancelled(cancel);
    });
    if (cancelled(cancel)) {
        *error = "cancelled";
        return false;
    }
    if (K.has_distortion()) {
        for (size_t o = 0; o < tr.size(); ++o) K.undistort_pixel(tr.u[o], tr.v[o], &tr.u[o], &tr.v[o]);
        emit(log, fmt("lens distortion [%.4f, %.4f, %.4f, %.4f, %.4f] (%s): observations undistorted", K.dist[0],
                      K.dist[1], K.dist[2], K.dist[3], K.dist[4], K.dist_source.c_str()));
    }
    emit(log, fmt("tracks: %d tracks, %zu observations over %d frames (%s)", tr.n_tracks, tr.size(), n, K.source.c_str()));
    if (tr.n_tracks < 8) {
        *error = fmt("only %d feature tracks: not enough texture or motion", tr.n_tracks);
        return false;
    }

    // linear init and rolling-shutter BA
    report(progress, "init", 0.0);
    // Keyframes (keyframes.cpp). Both adjustments keep every frame and every observation; the keyframes only
    // precondition their linear solves. The linear initialisation runs on every frame: starting the adjustment
    // from a keyframe solution moved the result (+11 % of metric scale on the ChArUco scan stcal4).
    std::vector<int> kf;
    std::vector<char> kf_mask;
    if (opt.pose_keyframes) {
        kf = pose_keyframes(tr, K, gyro, tm, opt.t_d0, opt.keyframes);
        if (static_cast<int>(kf.size()) >= n || kf.size() < 5) kf.clear();  // nothing to gain / too few
    }
    const bool keyed = !kf.empty();
    if (keyed) {
        kf_mask.assign(n, 0);
        for (int f : kf) kf_mask[f] = 1;
        emit(log, fmt("keyframes: %zu of %d frames (parallax %.0f px, gap <= %.2f s)", kf.size(), n,
                      opt.keyframes.parallax_px, opt.keyframes.max_gap_s));
    }
    std::vector<V3> P0, X0;
    LinearInitInfo li;
    if (!linear_init(K, gyro, tm, tr, opt.t_d0, &P0, &X0, &li)) {
        *error = "linear initialisation failed";
        return false;
    }    emit(log, fmt("linear init: eig_ratio %.1f, positive depth %.3f", li.eig_ratio, li.positive_depth));
    report(progress, "ba", 0.0);
    BaOptions bo;
    bo.keyframe = kf_mask;
    SfmResult sfm = bundle_adjust(K, gyro, tm, tr, P0, X0, opt.t_d0, bo, cancel);
    if (cancelled(cancel)) {
        *error = "cancelled";
        return false;
    }
    emit(log, fmt("BA: rms %.3f px, inliers %.3f, t_d %.3f ms, b_g [%.5f, %.5f, %.5f]", sfm.rms_px, sfm.inlier_ratio,
                  sfm.t_d * 1e3, sfm.b_g[0], sfm.b_g[1], sfm.b_g[2]));
    // Long-range tracks (track_merge.hpp): with the gyro bias and t_d of this adjustment the gyro rotations hold over
    // the whole scan, so features are re-identified between frames far apart in time; the adjustment then runs again
    // from its own solution with the merged tracks (merges it cannot reconcile are dropped by its outlier rounds).
    std::string merge_json;
    if (opt.long_tracks) {
        const std::vector<double> an = tm.anchors(gyro, sfm.t_d);
        std::vector<M3> R_cw(n);
        for (int i = 0; i < n; ++i) R_cw[i] = gyro.rotation_s(an[i], &sfm.b_g);
        TrackMergeParams mp = opt.track_merge;
        mp.pixels_undistorted = true;  // the adjustment's tracks are undistorted pixels
        TrackMergeInfo mi;
        const Tracks merged = merge_tracks_long_range(imgs, sfm.tracks, K, R_cw, mp, &mi, &sfm.positions, &sfm.points);
        emit(log, fmt("long-range tracks: %d anchors, %d of %d pairs verified (%d inliers of %d matches), %d merges "
                      "(%d refused: shared frame), tracks %d -> %d (%.0f ms)",
                      mi.anchors, mi.pairs_verified, mi.pairs_tried, mi.inliers, mi.matches, mi.merges, mi.conflicts,
                      mi.tracks_before, mi.tracks_after, mi.ms));
        std::string ba2 = "null";
        if (mi.merges > 0) {
            std::vector<V3> X1(merged.n_tracks);
            std::vector<char> set(merged.n_tracks, 0);
            for (size_t o = 0; o < merged.size(); ++o) {
                const int t = merged.track[o];
                if (!set[t]) X1[t] = sfm.points[sfm.tracks.track[o]];
                set[t] = 1;
            }
            BaOptions bo2 = bo;
            bo2.b_g0 = sfm.b_g;
            // the first adjustment already cleaned the tracks: one wide round only drops merges it cannot reconcile
            // (rerunning its relative 3-sigma rounds would thin out good tracks a second time)
            bo2.reject_k = {8.0};
            SfmResult s2 = bundle_adjust(K, gyro, tm, merged, sfm.positions, X1, sfm.t_d, bo2, cancel);
            if (cancelled(cancel)) {
                *error = "cancelled";
                return false;
            }
            // tracks that still span the gap after the outlier rounds
            int spanning = 0;
            {
                std::vector<int> lo(s2.tracks.n_tracks, n), hi(s2.tracks.n_tracks, -1);
                for (size_t o = 0; o < s2.tracks.size(); ++o) {
                    lo[s2.tracks.track[o]] = std::min(lo[s2.tracks.track[o]], s2.tracks.frame[o]);
                    hi[s2.tracks.track[o]] = std::max(hi[s2.tracks.track[o]], s2.tracks.frame[o]);
                }
                for (int t = 0; t < s2.tracks.n_tracks; ++t) spanning += hi[t] - lo[t] >= mp.min_gap_frames * 2;
            }
            emit(log, fmt("BA with long-range tracks: rms %.3f px (was %.3f), inliers %.3f, t_d %.3f ms, %d tracks "
                          "span >= %d frames", s2.rms_px, sfm.rms_px, s2.inlier_ratio, s2.t_d * 1e3, spanning,
                          mp.min_gap_frames * 2));
            ba2 = "{\"rms_px\": " + json_num(s2.rms_px) + ", \"rms_px_before\": " + json_num(sfm.rms_px) +
                  ", \"inlier_ratio\": " + json_num(s2.inlier_ratio) + ", \"long_tracks_kept\": " +
                  std::to_string(spanning) + "}";
            sfm = std::move(s2);
        }
        merge_json = mi.json();
        merge_json.back() = ',';
        merge_json += " \"ba\": " + ba2 + "}";
    }

    // loosely coupled scale, then the tightly coupled VI-BA
    report(progress, "scale", 0.0);
    auto anchor_ns = [&](double td) {
        const std::vector<double> a = tm.anchors(gyro, td);
        std::vector<int64_t> r(a.size());
        for (size_t i = 0; i < a.size(); ++i) r[i] = gyro.t0_ns + llround_clamped(a[i] * 1e9);  // CO-12
        return r;
    };
    const std::vector<M3> cov = position_covariance(K, gyro, tm, sfm);
    const ScaleResult sc0 = estimate_scale(sfm.positions, anchor_ns(sfm.t_d), gyro, out->t_acc, out->acc, sfm.b_g, &cov);
    emit(log, fmt("scale (loose): s %.4f (naive %.4f), sigma_acc %.5f", sc0.s, sc0.linear_s, sc0.sigma_acc));

    // Wide | tele stereo in the VI-BA: the tele depth of BA observations in synchronous pairs taken while the phone
    // turns slowly (the tele's rows are read at other times than the wide's, and its skew is not reported, so
    // rotation during readout would bias the match along the epipolar line).
    StereoView sview;
    std::string stereo_ba_json;
    double s_stereo = 0;
    if (opt.stereo_ba && opt.stereo != "off" && opt.vi_outer > 0 && frames[0].tele) {
        StereoRig rig;
        std::string err;
        if (!stereo_rig_from_profile(opt.profile, &rig, &err)) {
            stereo_ba_json = "{\"error\": " + json_quote(err) + "}";
            emit(log, "stereo BA: " + err);
        } else {
            report(progress, "stereo", 0.0);
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<double> span(n);
            for (int i = 0; i < n; ++i) span[i] = tm.exposure_s[i] + tm.skew_s[i];
            const std::vector<double> rot = frame_blur_px(gyro, tm.t_sensor_ns, span, 1.0, sfm.t_d, sfm.b_g);
            std::vector<int> per(n, 0), cand;
            Tracks& tr2 = sfm.tracks;
            for (size_t o = 0; o < tr2.size(); ++o) ++per[tr2.frame[o]];
            for (int i = 0; i < n; ++i)
                if (frames[i].stereo_pair_ok && frames[i].tele && span[i] > 0 &&
                    rot[i] / span[i] <= opt.stereo_ba_max_rate_rad_s && per[i] >= 10)
                    cand.push_back(i);
            std::vector<int> use;
            const int want = std::max(1, opt.stereo_ba_frames);
            if (static_cast<int>(cand.size()) <= want) {
                use = cand;
            } else {
                for (int k = 0; k < want; ++k) use.push_back(cand[static_cast<size_t>(k) * cand.size() / want]);
            }
            std::vector<std::vector<int>> obs_of(n);
            for (size_t o = 0; o < tr2.size(); ++o) obs_of[tr2.frame[o]].push_back(static_cast<int>(o));
            tr2.depth.assign(tr2.size(), NAN);
            std::vector<double> fac;
            int tried = 0, matched = 0;
            for (int i : use) {
                std::vector<int> os = obs_of[i];
                const int cap_n = std::max(1, opt.stereo_ba_points);
                if (static_cast<int>(os.size()) > cap_n) {  // spread, deterministic
                    std::vector<int> sub;
                    for (int k = 0; k < cap_n; ++k) sub.push_back(os[static_cast<size_t>(k) * os.size() / cap_n]);
                    os.swap(sub);
                }
                std::vector<V3> rays;
                for (int o : os) rays.push_back(v3((tr2.u[o] - K.cx) / K.fx, (tr2.v[o] - K.cy) / K.fy, 1.0));
                const CaptureFrame& f = frames[i];
                const int w = static_cast<int>(f.header.width), hh = static_cast<int>(f.header.height);
                const int stride = static_cast<int>(f.header.row_stride);
                const GrayImage gw{f.pixels, w, hh, stride}, gt{f.tele, w, hh, stride};
                // unit-depth rays: the searched factor is the depth in metres
                const std::vector<StereoPointScale> res =
                    stereo_point_scales(gw, K, gt, rig, rays, opt.stereo_depth_min_m, opt.stereo_depth_max_m);
                tried += static_cast<int>(os.size());
                for (size_t k = 0; k < os.size(); ++k) {
                    if (!res[k].ok) continue;
                    const int o = os[k];
                    tr2.depth[o] = res[k].s;
                    ++matched;
                    // visual-unit depth of the BA point at this observation (anchor centre, row rotation)
                    const M3 R = gyro.rotation_s(tm.row_time(gyro, i, tr2.v[o], sfm.t_d), &sfm.b_g);
                    const V3 pc = mtv(R, sfm.points[tr2.track[o]] - sfm.positions[i]);
                    if (std::fabs(pc[2]) > 1e-12) fac.push_back(res[k].s / pc[2]);
                }
            }
            const double match_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (matched >= 30 && !fac.empty()) {
                s_stereo = median(fac);
                sview.fx = rig.tele.fx;
                sview.fy = rig.tele.fy;
                sview.cx = rig.tele.cx;
                sview.cy = rig.tele.cy;
                sview.R = rig.R;
                sview.t = rig.t;
            } else {
                tr2.depth.clear();
            }
            stereo_ba_json = "{\"rig\": " + json_quote(rig.source) + ", \"baseline_mm\": " + json_num(1000 * norm(rig.t)) +
                             ", \"max_rate_rad_s\": " + json_num(opt.stereo_ba_max_rate_rad_s) +
                             ", \"frames_eligible\": " + std::to_string(cand.size()) + ", \"frames_searched\": " +
                             std::to_string(use.size()) + ", \"observations_tried\": " + std::to_string(tried) +
                             ", \"observations_matched\": " + std::to_string(matched) + ", \"s_stereo_init\": " +
                             json_num(s_stereo > 0 || s_stereo < 0 ? s_stereo : NAN) + ", \"s_loose\": " +
                             json_num(sc0.s) + ", \"match_ms\": " + json_num(match_ms);
            emit(log, fmt("stereo BA: %zu of %zu eligible pairs searched (|w| <= %.3f rad/s), %d of %d observations "
                          "matched, stereo scale %.4f vs loose %.4f (%.0f ms)",
                          use.size(), cand.size(), opt.stereo_ba_max_rate_rad_s, matched, tried, s_stereo, sc0.s,
                          match_ms));
            report(progress, "stereo", 1.0);
        }
    }
    const bool stereo_in_ba = sview.valid() && s_stereo > 0;
    ScaleResult sc = sc0;
    ScaleResult sc_init = sc0;
    // A start for the VI-BA from a scale alone: velocities from the scaled positions, gravity from the mean
    // specific force and no accelerometer bias.
    auto start_from = [&](double s0) {
        const std::vector<double> an = tm.anchors(gyro, sfm.t_d);
        const std::vector<int64_t> ans = anchor_ns(sfm.t_d);
        sc_init.s = s0;
        sc_init.v.assign(n, V3{});
        for (int k = 0; k < n; ++k) {
            const int a = std::max(k - 1, 0), b = std::min(k + 1, n - 1);
            if (an[b] > an[a]) sc_init.v[k] = (s0 / (an[b] - an[a])) * (sfm.positions[b] - sfm.positions[a]);
        }
        V3 fsum{};
        for (int k = 0; k < n; ++k)
            fsum = fsum + gyro.rotation_s(an[k], &sfm.b_g) * interp3(out->t_acc, out->acc, static_cast<double>(ans[k]));
        const double gn = norm(fsum);
        sc_init.g_w = gn > 0 ? (-9.80665 / gn) * fsum : v3(0, 9.80665, 0);
        sc_init.b_a = V3{};
    };
    if (stereo_in_ba && !(std::fabs(sc0.s / s_stereo - 1.0) < 0.1)) {
        // the IMU scale is far from the stereo one (or negative): start the VI-BA from the stereo scale
        start_from(s_stereo);
        emit(log, fmt("stereo BA: loose scale %.4f is %.0f %% off the stereo scale %.4f; VI-BA starts from stereo",
                      sc0.s, 100 * (sc0.s / s_stereo - 1.0), s_stereo));
    } else if (!(sc0.s > 0) && sc0.linear_s > 0) {
        // On long scans the loosely coupled estimate can come out negative (its velocities are then meaningless
        // too). A negative scale is no start: the VI-BA would spend its first pass undoing it. The linear estimate
        // understates the scale but has the right sign.
        start_from(sc0.linear_s);
        emit(log, fmt("loose scale %.4f is not positive; VI-BA starts from the linear estimate %.4f", sc0.s,
                      sc0.linear_s));
    }
    if (!stereo_ba_json.empty())
        stereo_ba_json += ", \"init\": " + json_quote(stereo_in_ba ? (sc_init.s == sc0.s ? "loose" : "stereo") : "none");
    out->intra = IntraFrameMotion();
    if (opt.vi_outer > 0) {
        report(progress, "viba", 0.0);
        SfmResult sfm_vi = sfm;
        ScaleResult sc_vi = sc_init;
        IntraFrameMotion intra;
        ViBaOptions vo;
        vo.outer = opt.vi_outer;
        vo.keyframe = kf_mask;
        if (stereo_in_ba) vo.stereo = sview;
        // a global shutter (no skew from the header or the profile) has no readout to fit
        vo.readout = out->readout_prior_ms > 0 ? opt.readout : "off";
        vo.readout_prior_sigma = opt.readout_prior_sigma;
        const bool ok = vi_bundle_adjust(K, gyro, tm, out->t_acc, out->acc, &sfm_vi, &sc_vi, &intra, vo,
                                         [&](const std::string& s) { emit(log, s); }, cancel);
        if (cancelled(cancel)) {
            *error = "cancelled";
            return false;
        }
        if (ok && std::isfinite(sc_vi.s) && sc_vi.s > 0) {
            sfm = std::move(sfm_vi);
            sc = sc_vi;
            if (sfm.readout.scale != 1.0) {
                // the fitted readout replaces the prior for every later stage (same anchors, see with_readout)
                tm = tm.with_readout(sfm.readout.scale);
                intra = IntraFrameMotion(sc.s, sc.v, sc.g_w, sc.b_a, tm, gyro, out->t_acc, out->acc, sfm.b_g, sfm.t_d);
            }
            out->intra = intra;
            out->stereo_in_ba = stereo_in_ba;
        } else {
            emit(log, fmt("VI-BA returned s = %g; keeping the loosely coupled scale", sc_vi.s));
        }
    }
    if (!stereo_ba_json.empty()) {
        if (stereo_in_ba)
            stereo_ba_json += ", \"s_final\": " + json_num(sc.s) + ", \"in_ba\": " + jbool(out->stereo_in_ba);
        out->stereo_ba_json = stereo_ba_json + "}";
    }
    if (out->stereo_in_ba) out->scale_source = "stereo_ba";
    emit(log, fmt("scale: s %.4f +- %.4f, t_d %.3f ms, b_a [%.3f, %.3f, %.3f]", sc.s, sc.sigma_s, sfm.t_d * 1e3,
                  sc.b_a[0], sc.b_a[1], sc.b_a[2]));

    // metric, gravity-aligned outputs
    out->anchor_ns = anchor_ns(sfm.t_d);
    const std::vector<double> as_ = tm.anchors(gyro, sfm.t_d);
    const M3 Ra = gravity_alignment(sc.g_w);
    out->R_align = Ra;
    out->R_wc.resize(n);
    out->p_wc.resize(n);
    for (int i = 0; i < n; ++i) {
        out->R_wc[i] = Ra * gyro.rotation_s(as_[i], &sfm.b_g);
        out->p_wc[i] = Ra * (sc.s * sfm.positions[i]);
    }
    out->points_w.resize(sfm.points.size());
    for (size_t i = 0; i < sfm.points.size(); ++i) out->points_w[i] = Ra * (sc.s * sfm.points[i]);
    double path_m = 0;
    for (int i = 1; i < n; ++i) path_m += norm(out->p_wc[i] - out->p_wc[i - 1]);
    const PoseCheck pc = check_pose(sfm.rms_px, sfm.inlier_ratio, sc.s, sc.sigma_s, sc.chi2_inertial, path_m,
                                    as_[n - 1] - as_[0]);
    for (const auto& w : pc.warnings) {
        warnings.push_back(w);
        emit(log, "warning: " + w);
    }
    if (!pc.ok()) {
        std::string why;
        for (const auto& f : pc.failures) why += (why.empty() ? "" : "; ") + f;
        emit(log, "pose check FAILED: " + why);
        if (opt.pose_check) {
            *error = "the camera path did not converge (" + why + "): scan again, moving slower over a textured scene";
            return false;
        }
        for (const auto& f : pc.failures) warnings.push_back("pose check failed: " + f);
    }
    const double f_px = 0.5 * (K.fx + K.fy);
    const std::vector<double> host = frame_blur_px(gyro, tm.t_sensor_ns, tm.exposure_s, f_px, sfm.t_d, sfm.b_g);
    out->blur_px.resize(n);
    int n_hdr = 0;
    std::vector<double> dh;
    for (int i = 0; i < n; ++i) {
        const double gn = frames[i].header.gyro_norm_rad_s;
        if (std::isfinite(gn)) {
            out->blur_px[i] = gn * f_px * tm.exposure_s[i];
            dh.push_back(std::fabs(out->blur_px[i] - host[i]));
            ++n_hdr;
        } else {
            out->blur_px[i] = host[i];
        }
    }
    double bsum = 0, bmax = out->blur_px[0];
    int above = 0;
    for (double b : out->blur_px) {
        bsum += b;
        bmax = std::max(bmax, b);
        above += b > kBlurThresholdPx;
    }
    std::string blur_json = "{\"mean_px\": " + json_num(bsum / n) + ", \"p95_px\": " +
                            json_num(percentile(out->blur_px, 95.0)) + ", \"max_px\": " + json_num(bmax) +
                            ", \"threshold_px\": " + json_num(kBlurThresholdPx) +
                            ", \"frames_above_threshold\": " + std::to_string(above) + ", \"source\": " +
                            json_quote(n_hdr == n ? "header gyro_norm_rad_s" : n_hdr == 0 ? "gyro (host-side)"
                                                                                            : "mixed header/host gyro") +
                            ", \"frames_from_header\": " + std::to_string(n_hdr);
    if (n_hdr) blur_json += ", \"header_vs_host_median_abs_diff_px\": " + json_num(median(dh));
    blur_json += "}";
    std::string kf_json = "{\"enabled\": " + jbool(keyed) + ", \"count\": " + std::to_string(keyed ? kf.size() : n) +
                          ", \"frames\": " + std::to_string(n);
    if (keyed)
        kf_json += ", \"parallax_px\": " + json_num(opt.keyframes.parallax_px) + ", \"min_shared\": " +
                   json_num(opt.keyframes.min_shared) + ", \"max_gap_s\": " + json_num(opt.keyframes.max_gap_s);
    kf_json += "}";
    std::string warn_json = "[";
    for (size_t i = 0; i < warnings.size(); ++i) warn_json += (i ? ", " : "") + json_quote(warnings[i]);
    warn_json += "]";
    out->info_json = "{\"linear_init\": {\"eig_ratio\": " + json_num(li.eig_ratio) + ", \"positive_depth\": " +
                     json_num(li.positive_depth) + ", \"median_err_px\": " + json_num(li.median_err_px) +
                     ", \"iterations\": " + std::to_string(li.iterations) + "}, \"long_tracks\": " +
                     (merge_json.empty() ? std::string("null") : merge_json) + ", \"ba\": " + sfm.info_json +
                     ", \"n_tracks\": " + std::to_string(sfm.tracks.n_tracks) + ", \"n_obs\": " +
                     std::to_string(sfm.tracks.size()) + ", \"intrinsics_source\": " + json_quote(K.source) +
                     ", \"sigma_vis_m\": " + json_num(sc.sigma_vis_m) + ", \"sigma_acc\": " + json_num(sc.sigma_acc) +
                     ", \"scale_sigma\": " + json_num(sc.sigma_s) + ", \"scale_loose\": " + json_num(sc0.s) +
                     ", \"camera_clock\": " + clock_json + ", \"rolling_shutter\": " + rs_json +
                     ", \"readout\": " + readout_json(*out, sfm.readout) + ", \"blur\": " + blur_json + ", \"pose_keyframes\": " +
                     kf_json + ", \"pose_check\": " + pc.json() + ", \"warnings\": " + warn_json +
                     (out->stereo_ba_json.empty() ? std::string() : ", \"stereo_ba\": " + out->stereo_ba_json) + "}";
    out->sfm = std::move(sfm);
    out->scale = sc;
    out->scale_loose = sc0.s;
    return true;
}

PoseCheck check_pose(double reproj_rms_px, double inlier_ratio, double scale, double scale_sigma,
                     double chi2_inertial, double path_length_m, double duration_s) {
    PoseCheck c;
    c.reproj_rms_px = reproj_rms_px;
    c.inlier_ratio = inlier_ratio;
    c.scale = scale;
    c.scale_rel_sigma = scale > 0 ? scale_sigma / scale : NAN;
    c.chi2_inertial = chi2_inertial;
    c.path_length_m = path_length_m;
    c.mean_speed_m_s = duration_s > 0 ? path_length_m / duration_s : NAN;
    if (!(std::isfinite(scale) && scale > 0)) c.failures.push_back(fmt("scale %g is not a positive number", scale));
    if (!(reproj_rms_px <= kPoseMaxRmsPx))
        c.failures.push_back(fmt("reprojection RMS %.2f px is above %.1f px", reproj_rms_px, kPoseMaxRmsPx));
    if (!(inlier_ratio >= kPoseMinInlierRatio))
        c.failures.push_back(fmt("only %.0f %% of the tracked observations fit (at least %.0f %% needed)",
                                 100.0 * inlier_ratio, 100.0 * kPoseMinInlierRatio));
    if (!std::isfinite(path_length_m)) c.failures.push_back("the camera path is not finite");
    if (c.scale_rel_sigma > kPoseMaxScaleSigma)
        c.warnings.push_back(fmt("metric scale is uncertain: +- %.1f %% (gate %.0f %%); the scan had too little "
                                 "acceleration to fix the size",
                                 100.0 * c.scale_rel_sigma, 100.0 * kPoseMaxScaleSigma));
    return c;
}

std::string PoseCheck::json() const {
    std::string f = "[", w = "[";
    for (size_t i = 0; i < failures.size(); ++i) f += (i ? ", " : "") + json_quote(failures[i]);
    for (size_t i = 0; i < warnings.size(); ++i) w += (i ? ", " : "") + json_quote(warnings[i]);
    return "{\"ok\": " + jbool(ok()) + ", \"reproj_rms_px\": " + json_num(reproj_rms_px) + ", \"max_rms_px\": " +
           json_num(kPoseMaxRmsPx) + ", \"inlier_ratio\": " + json_num(inlier_ratio) + ", \"min_inlier_ratio\": " +
           json_num(kPoseMinInlierRatio) + ", \"scale_rel_sigma\": " + json_num(scale_rel_sigma) +
           ", \"max_scale_rel_sigma\": " + json_num(kPoseMaxScaleSigma) + ", \"chi2_inertial\": " +
           json_num(chi2_inertial) + ", \"path_length_m\": " + json_num(path_length_m) + ", \"mean_speed_m_s\": " +
           json_num(mean_speed_m_s) + ", \"failures\": " + f + "], \"warnings\": " + w + "]}";
}

// ------------------------------------------------------------------------------------------------ marker scale
bool marker_scale(const CaptureFile& cap, PoseEstimate* pr, const ReconOptions& opt, const ReconLog& log) {
    pr->marker_json.clear();
    MarkerDict dict;
    if (opt.marker_dict.empty() || !parse_marker_dict(opt.marker_dict, &dict)) {
        if (!opt.marker_dict.empty()) {
            pr->marker_json = "{\"error\": " + json_quote("unknown marker dictionary " + opt.marker_dict) + "}";
            emit(log, "marker scale: unknown dictionary " + opt.marker_dict);
        }
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int n = static_cast<int>(pr->p_wc.size());
    // sharp frames, spread evenly over the scan
    std::vector<int> cand;
    for (int i = 0; i < n; ++i)
        if (pr->blur_px.empty() || pr->blur_px[i] <= 2 * kBlurThresholdPx) cand.push_back(i);
    std::vector<int> frames;
    const int want = std::max(1, opt.marker_max_frames);
    if (static_cast<int>(cand.size()) <= want) {
        frames = cand;
    } else {
        for (int k = 0; k < want; ++k) frames.push_back(cand[static_cast<size_t>(k) * cand.size() / want]);
    }
    std::vector<std::vector<MarkerDetection>> found(frames.size());
    {
        const int nt = std::max(1, std::min(static_cast<int>(std::thread::hardware_concurrency()), 8));
        std::atomic<size_t> next{0};
        auto work = [&]() {
            for (size_t j; (j = next++) < frames.size();) {
                const CaptureFrame& f = cap.frames[frames[j]];
                const FrameHeaderV1& h = f.header;
                auto d = detect_markers(f.pixels, h.width, h.height, static_cast<int>(h.row_stride), dict, 16.0);
                if (!opt.marker_ids.empty())
                    d.erase(std::remove_if(d.begin(), d.end(),
                                           [&](const MarkerDetection& m) {
                                               return std::find(opt.marker_ids.begin(), opt.marker_ids.end(), m.id) ==
                                                      opt.marker_ids.end();
                                           }),
                            d.end());
                found[j] = std::move(d);
            }
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < nt; ++t) pool.emplace_back(work);
        work();
        for (std::thread& t : pool) t.join();
    }
    const Intrinsics& K = pr->K;
    std::vector<MarkerRay> rays;
    int frames_with = 0, n_det = 0;
    std::vector<double> R9, C3;
    for (size_t j = 0; j < frames.size(); ++j) {
        if (found[j].empty()) continue;
        ++frames_with;
        n_det += static_cast<int>(found[j].size());
        pr->pose_at_rows(frames[j], &R9, &C3);
        const int h = static_cast<int>(C3.size() / 3);
        if (h <= 0) continue;  // CO-17: h == 0 made the row clamp below yield -1 -> R9[-9] OOB
        for (const MarkerDetection& m : found[j])
            for (int k = 0; k < 4; ++k) {
                double u, v;
                K.undistort_pixel(m.corners[k][0], m.corners[k][1], &u, &v);
                const int row = std::min(h - 1, std::max(0, static_cast<int>(std::lround(m.corners[k][1]))));
                const double dc[3] = {(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0};
                MarkerRay r;
                r.id = m.id;
                r.corner = k;
                double dn = 0;
                for (int a = 0; a < 3; ++a) {
                    r.d[a] = R9[9 * row + 3 * a] * dc[0] + R9[9 * row + 3 * a + 1] * dc[1] + R9[9 * row + 3 * a + 2] * dc[2];
                    r.C[a] = C3[3 * row + a];
                    dn += r.d[a] * r.d[a];
                }
                dn = std::sqrt(dn);
                for (double& x : r.d) x /= dn;
                rays.push_back(r);
            }
    }
    const std::vector<MarkerEstimate> est = triangulate_markers(rays, K.fx, 3.0);
    std::vector<double> factors;
    std::string mj = "[";
    for (size_t i = 0; i < est.size(); ++i) {
        const MarkerEstimate& e = est[i];
        // a flat printed square: equal sides, equal diagonals, rays that meet
        const bool good = e.n_views >= 5 && e.side_spread < 0.05 && e.diag_ratio > 0.95 && e.rms_px < 1.5;
        // CO-17: a tiny-but-nonzero edge gave a huge factor applied to all poses/points.
        const double f = e.edge > 1e-6 && std::isfinite(e.edge) ? opt.marker_size_m / e.edge : 0.0;
        if (good) factors.push_back(f);
        mj += std::string(i ? ", " : "") + "{\"id\": " + std::to_string(e.id) + ", \"views\": " +
              std::to_string(e.n_views) + ", \"edge_m\": " + json_num(e.edge) + ", \"factor\": " + json_num(f) +
              ", \"side_spread\": " + json_num(e.side_spread) + ", \"diag_ratio\": " + json_num(e.diag_ratio) +
              ", \"rms_px\": " + json_num(e.rms_px) + ", \"min_angle_deg\": " + json_num(e.min_angle_deg) +
              ", \"accepted\": " + jbool(good) + "}";
    }
    mj += "]";
    const double factor = factors.empty() ? 0.0 : median(factors);
    const bool apply = opt.marker_apply && factor > 0;
    std::string ids = "[";
    for (size_t i = 0; i < opt.marker_ids.size(); ++i) ids += (i ? ", " : "") + std::to_string(opt.marker_ids[i]);
    ids += "]";
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::string j = "{\"dict\": " + json_quote(opt.marker_dict) + ", \"ids\": " + ids + ", \"size_m\": " +
                    json_num(opt.marker_size_m) + ", \"frames_searched\": " + std::to_string(frames.size()) +
                    ", \"frames_with_marker\": " + std::to_string(frames_with) + ", \"detections\": " +
                    std::to_string(n_det) + ", \"markers\": " + mj + ", \"markers_accepted\": " +
                    std::to_string(factors.size()) + ", \"stage_ms\": " + json_num(ms);
    if (factor > 0) {
        // the IMU scale's error against the marker; the 5 % gate is the project's scale gate
        // the error of the scale the reconstruction was in (relative_to: imu, or stereo when that was applied)
        const double imu_err = 1.0 / factor - 1.0;
        j += ", \"factor\": " + json_num(factor) + ", \"relative_to\": " + json_quote(pr->scale_source) +
             ", \"imu_scale_error_pct\": " + json_num(100 * imu_err) +
             ", \"imu_within_5pct\": " + jbool(std::fabs(imu_err) < 0.05);
        if (factors.size() > 1) {
            std::vector<double> dev;
            for (double f : factors) dev.push_back(std::fabs(f - factor));
            j += ", \"factor_mad\": " + json_num(median(dev));
        }
    }
    j += ", \"applied\": " + jbool(apply) + "}";
    pr->marker_json = j;
    emit(log, fmt("marker scale: %d of %d frames show %s markers (%d detections), %d of %d accepted, factor %.4f%s "
                  "(%.0f ms)",
                  frames_with, static_cast<int>(frames.size()), opt.marker_dict.c_str(), n_det,
                  static_cast<int>(factors.size()), static_cast<int>(est.size()), factor,
                  apply ? " applied" : "", ms));
    if (!apply) return factor != 0;
    for (V3& p : pr->p_wc) p = factor * p;
    for (V3& X : pr->points_w) X = factor * X;
    pr->scale_fix *= factor;
    pr->scale_source = "marker";
    return true;
}

bool prepare_stereo(CaptureFile* cap, ReconOptions* o, std::string* json, std::string* error, const ReconLog& log) {
    json->clear();
    if (o->stereo == "off" || cap->frames.empty()) return true;
    const std::string cam = o->camera_id.empty() ? cap->frames[0].camera_id : o->camera_id;
    const CaptureFrame* first = nullptr;
    for (const auto& f : cap->frames)
        if (f.camera_id == cam) {
            first = &f;
            break;
        }
    StereoPairHeader h;
    if (!first || !first->pixels || first->header.pixel_format != kPixY8 ||
        !decode_stereo_header(first->pixels, first->header.row_stride, &h))
        return true;  // not a stereo stream
    const Json& wide = o->profile["cameras"]["2.wide"];
    if (!wide.is_object() || !o->profile["cameras"]["2.tele"].is_object() ||
        !o->profile["extrinsics"]["2.tele_from_2.wide"].is_object()) {
        *error = "this capture is a wide | tele stereo stream (camera 2 with the stereo shim): reconstruct it with a "
                 "stereo profile (cameras 2.wide, 2.tele, extrinsics 2.tele_from_2.wide), e.g. "
                 "profiles/sm-n950f-stereo.json";
        return false;
    }
    if (h.half_w == 0 || h.half_h == 0 || 2u * h.half_w > first->header.width || h.half_h > first->header.height) {
        *error = fmt("stereo header: halves %dx%d do not fit the %ux%u frame", h.half_w, h.half_h, first->header.width,
                     first->header.height);
        return false;
    }
    int n = 0, bad = 0, synced = 0;
    std::vector<double> offs;
    const uint32_t full_w = first->header.width;  // first is narrowed in the loop
    for (auto& f : cap->frames) {
        if (f.camera_id != cam || !f.pixels) continue;
        ++n;
        StereoPairHeader fh;
        const bool ok = decode_stereo_header(f.pixels, f.header.row_stride, &fh) && fh.half_w == h.half_w &&
                        fh.half_h == h.half_h && f.header.width == full_w;
        if (ok) {
            // the header occupies row 0 of the wide half: replace that row by row 1
            uint8_t* px = cap->bytes.data() + (f.pixels - cap->bytes.data());
            if (!cap->bytes.make_writable(px, h.half_w)) {
                *error = "stereo: cannot patch the header row (capture mapping not writable)";
                return false;
            }
            std::memcpy(px, px + f.header.row_stride, h.half_w);
            offs.push_back(fh.offset_us());
        } else {
            ++bad;
        }
        f.tele = f.pixels + h.half_w;
        f.header.width = h.half_w;
        f.header.height = h.half_h;
        f.header.flags &= ~kFlagIntrinsicsFromCalibration;  // per-frame intrinsics describe the whole frame
        f.header.fx = f.header.fy = f.header.cx = f.header.cy = 0;
        f.stereo_offset_us = ok ? fh.offset_us() : NAN;
        f.stereo_pair_ok = ok && fh.both_fresh() && std::fabs(fh.offset_us()) <= o->stereo_max_offset_us;
        synced += f.stereo_pair_ok;
    }
    // the stream's camera id resolves to the wide half's lens; the camera-2 device metadata (distortion) is the
    // logical camera's, not the wide half's, so it is dropped
    o->profile = o->profile.with("cameras", o->profile["cameras"].with(cam, wide));
    const Json& devcam = cap->device["cameras"][cam];
    if (devcam.has("lens_distortion"))
        cap->device = cap->device.with("cameras", cap->device["cameras"].with(cam, devcam.with("lens_distortion", Json())));
    std::sort(offs.begin(), offs.end());
    *json = "{\"half\": [" + std::to_string(h.half_w) + ", " + std::to_string(h.half_h) + "], \"wide_crop_origin\": [" +
            std::to_string(h.wide_x) + ", " + std::to_string(h.wide_y) + "], \"tele_crop_origin\": [" +
            std::to_string(h.tele_x) + ", " + std::to_string(h.tele_y) + "], \"frames\": " + std::to_string(n) +
            ", \"bad_header\": " + std::to_string(bad) + ", \"synchronous_pairs\": " + std::to_string(synced) +
            ", \"max_offset_us\": " + json_num(o->stereo_max_offset_us) + ", \"offset_us_median\": " +
            json_num(offs.empty() ? NAN : offs[offs.size() / 2]) + "}";
    emit(log, fmt("stereo: wide | tele stream, reconstructing on the %dx%d wide half; %d of %d pairs synchronous "
                  "(|offset| <= %.0f us), %d bad headers",
                  h.half_w, h.half_h, synced, n, o->stereo_max_offset_us, bad));
    return true;
}

bool stereo_scale(const CaptureFile& cap, PoseEstimate* pr, const ReconOptions& opt, const std::string& prep_json,
                  const ReconLog& log) {
    pr->stereo_json.clear();
    if (prep_json.empty()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    StereoRig rig;
    std::string err;
    if (!stereo_rig_from_profile(opt.profile, &rig, &err)) {
        pr->stereo_json = "{\"stream\": " + prep_json + ", \"error\": " + json_quote(err) + "}";
        emit(log, "stereo scale: " + err);
        return false;
    }
    const int n = static_cast<int>(pr->p_wc.size());
    std::vector<int> cand;
    for (int i = 0; i < n && i < static_cast<int>(cap.frames.size()); ++i)
        if (cap.frames[i].stereo_pair_ok && cap.frames[i].tele &&
            (pr->blur_px.empty() || pr->blur_px[i] <= kBlurThresholdPx))
            cand.push_back(i);
    std::vector<int> frames;
    const int want = std::max(1, opt.stereo_max_frames);
    if (static_cast<int>(cand.size()) <= want) {
        frames = cand;
    } else {
        for (int k = 0; k < want; ++k) frames.push_back(cand[static_cast<size_t>(k) * cand.size() / want]);
    }
    // Absolute depth search along each wide ray, independent of the IMU scale (which can be off by tens of percent,
    // or have the wrong sign on a scan with little translation): point factor = stereo depth / current depth.
    const double s_lo = opt.stereo_depth_min_m, s_hi = opt.stereo_depth_max_m;
    const Intrinsics& K = pr->K;
    std::vector<double> all, per_frame;
    int tried = 0;
    std::vector<double> R9, C3;
    for (int i : frames) {
        const CaptureFrame& f = cap.frames[i];
        const int w = static_cast<int>(f.header.width), hh = static_cast<int>(f.header.height);
        const int stride = static_cast<int>(f.header.row_stride);
        pr->pose_at_rows(i, &R9, &C3);
        const int rows = static_cast<int>(C3.size() / 3);
        const M3 Rt = transpose(pr->R_wc[i]);
        std::vector<V3> Xc;
        for (const V3& X : pr->points_w) {
            V3 x = Rt * (X - pr->p_wc[i]);
            if (std::fabs(x[2]) <= 1e-9) continue;
            int row = static_cast<int>(std::lround(K.fy * x[1] / x[2] + K.cy));
            if (row < 0 || row >= rows) continue;
            // the point's own row rotation (rolling shutter) about the frame's anchor centre: the row centres add
            // metric accelerometer displacements, which do not match positions in a wrong IMU scale; the centre's
            // motion within a frame (~1 mm at 0.5 m) is random noise on the factor, the rotation is not
            const M3 Rr{{R9[9 * row], R9[9 * row + 3], R9[9 * row + 6], R9[9 * row + 1], R9[9 * row + 4],
                         R9[9 * row + 7], R9[9 * row + 2], R9[9 * row + 5], R9[9 * row + 8]}};
            x = Rr * (X - pr->p_wc[i]);
            if (std::fabs(x[2]) <= 1e-9) continue;
            const double u = K.fx * x[0] / x[2] + K.cx, v = K.fy * x[1] / x[2] + K.cy;
            if (u < 16 || v < 16 || u > w - 17 || v > hh - 17) continue;
            Xc.push_back(x);
        }
        // a negative scale puts every point behind the camera: the ray is the same, the factor negative
        int behind = 0;
        for (const V3& x : Xc) behind += x[2] < 0;
        const double sg = 2 * behind > static_cast<int>(Xc.size()) ? -1.0 : 1.0;
        std::vector<V3> Xn;
        std::vector<double> z;
        for (const V3& x : Xc)
            if (sg * x[2] > 0) {
                Xn.push_back((1.0 / x[2]) * x);  // unit depth: the searched "scale" is the depth in metres
                z.push_back(x[2]);
            }
        if (Xn.size() > 600) {  // spread, deterministic
            std::vector<V3> sub;
            std::vector<double> zs;
            for (size_t k = 0; k < 600; ++k) {
                sub.push_back(Xn[k * Xn.size() / 600]);
                zs.push_back(z[k * z.size() / 600]);
            }
            Xn.swap(sub);
            z.swap(zs);
        }
        tried += static_cast<int>(Xn.size());
        const GrayImage gw{f.pixels, w, hh, stride}, gt{f.tele, w, hh, stride};
        std::vector<double> s;
        const std::vector<StereoPointScale> res = stereo_point_scales(gw, K, gt, rig, Xn, s_lo, s_hi);
        for (size_t k = 0; k < res.size(); ++k)
            if (res[k].ok) s.push_back(res[k].s / z[k]);
        all.insert(all.end(), s.begin(), s.end());
        if (s.size() >= 10) per_frame.push_back(median(s));
    }
    const bool enough = all.size() >= 30 && per_frame.size() >= 3;
    const double factor = enough ? median(all) : 0.0;
    double mad = NAN;
    if (per_frame.size() > 1 && factor != 0) {
        std::vector<double> dev;
        for (double v : per_frame) dev.push_back(std::fabs(v - factor));
        mad = median(dev);
    }
    // with stereo in the VI-BA the poses are already in its scale: the factor is a consistency check only
    const bool apply = opt.stereo_apply && factor != 0 && !pr->stereo_in_ba;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::string j = "{\"stream\": " + prep_json + ", \"rig\": " + json_quote(rig.source) + ", \"baseline_mm\": " +
                    json_num(1000 * norm(rig.t)) + ", \"frames_searched\": " + std::to_string(frames.size()) +
                    ", \"frames_with_10_matches\": " + std::to_string(per_frame.size()) + ", \"points_tried\": " +
                    std::to_string(tried) + ", \"points_matched\": " + std::to_string(all.size()) +
                    ", \"search\": [" + json_num(s_lo) + ", " + json_num(s_hi) + "], \"stage_ms\": " + json_num(ms);
    if (factor != 0) {
        const double imu_err = 1.0 / factor - 1.0;
        j += ", \"factor\": " + json_num(factor) + ", \"factor_frame_mad\": " + json_num(mad) +
             ", \"imu_scale_error_pct\": " + json_num(100 * imu_err) + ", \"imu_within_5pct\": " +
             jbool(std::fabs(imu_err) < 0.05);
    } else {
        j += ", \"error\": " + json_quote("too few matched points (need 30 over 3 frames)");
    }
    j += ", \"applied\": " + jbool(apply) + ", \"after_stereo_ba\": " + jbool(pr->stereo_in_ba) + "}";
    pr->stereo_json = j;
    emit(log, fmt("stereo scale: %zu frames, %zu of %d points matched, factor %.4f (frame MAD %.4f)%s (%.0f ms)",
                  frames.size(), all.size(), tried, factor, mad, apply ? " applied" : "", ms));
    if (!apply) return factor != 0;
    for (V3& p : pr->p_wc) p = factor * p;
    for (V3& X : pr->points_w) X = factor * X;
    pr->scale_fix *= factor;
    pr->scale_source = "stereo";
    return true;
}

// ------------------------------------------------------------------------------------------------ dense
namespace {

std::unique_ptr<DenseView> make_view(const CaptureFile& cap, const PoseEstimate& pr, int i) {
    std::unique_ptr<DenseView> d(new DenseView);
    const FrameHeaderV1& h = cap.frames[i].header;
    d->img = undistort_image(pr.K, cap.frames[i].pixels, h.width, h.height, static_cast<int>(h.row_stride));
    pr.pose_at_rows(i, &d->R, &d->C);
    RowPoseView& v = d->v;
    v.width = h.width;
    v.height = h.height;
    v.fx = pr.K.fx;
    v.fy = pr.K.fy;
    v.cx = pr.K.cx;
    v.cy = pr.K.cy;
    v.image = d->img.data();
    v.stride = h.width;
    v.R = d->R.data();
    v.C = d->C.data();
    return d;
}

void depth_range(const PoseEstimate& pr, int i, double* lo, double* med, double* hi) {
    const V3 ax = col(pr.R_wc[i], 2);
    std::vector<double> z;
    for (const V3& X : pr.points_w) {
        const double d = dot(X - pr.p_wc[i], ax);
        if (d > 0.02) z.push_back(d);
    }
    if (z.size() < 10) z = {0.2, 1.0};
    *lo = 0.8 * percentile(z, 2.0);
    *med = percentile(z, 50.0);
    *hi = 1.25 * percentile(z, 98.0);
}

// Sources of a keyframe: frames with a 4-25 % baseline (of the median depth) on each side in time. "near": the two
// nearest in time on each side. "spread": on each side the nearest in time and the one whose baseline is closest to
// kWideBaseline: depth precision grows with the baseline (one sweep label is ~1 px of disparity at 5 %), and the
// near source keeps the match robust where the wide one is occluded.
constexpr double kWideBaseline = 0.12;

void select_keyframes(const std::vector<V3>& P, double depth_med, const std::vector<double>& blur,
                      std::vector<int>* refs_out, std::map<int, std::vector<int>>* sources,
                      const std::string& policy = "near") {
    const double min_ratio = 0.04, thresh = kBlurThresholdPx, margin = 0.25;
    const int window = 3, n = static_cast<int>(P.size());
    std::vector<int> refs{0};
    for (int i = 1; i < n; ++i) {
        if (norm(P[i] - P[refs.back()]) > min_ratio * depth_med) {
            int pick = i;
            if (!blur.empty()) {
                int best = -1;
                for (int k = i; k < std::min(i + window, n); ++k)
                    if (norm(P[k] - P[refs.back()]) > min_ratio * depth_med && (best < 0 || blur[k] < blur[best])) best = k;
                if (blur[i] > thresh || blur[i] - blur[best] > margin) pick = best;
            }
            refs.push_back(pick);
            i = pick;
        }
    }
    sources->clear();
    for (int r : refs) {
        std::vector<int> before, after;
        for (int k = 0; k < n; ++k) {
            const double b = norm(P[k] - P[r]) / depth_med;
            if (b > 0.04 && b < 0.25) (k < r ? before : after).push_back(k);
        }
        std::vector<int> pick;
        if (policy == "spread") {
            // per side: the nearest in time, then the one closest to the wide baseline
            for (std::vector<int>* side : {&before, &after}) {
                if (side->empty()) continue;
                const int first = side == &before ? side->back() : side->front();
                pick.push_back(first);
                int wide = -1;
                double best = 1e9;
                for (int k : *side) {
                    const double e = std::fabs(norm(P[k] - P[r]) / depth_med - kWideBaseline);
                    if (k != first && e < best) best = e, wide = k;
                }
                if (wide >= 0) pick.push_back(wide);
            }
        } else {
            for (int j = static_cast<int>(before.size()) - 1; j >= 0 && j >= static_cast<int>(before.size()) - 2; --j)
                pick.push_back(before[j]);
            for (size_t j = 0; j < after.size() && j < 2; ++j) pick.push_back(after[j]);
        }
        if (pick.size() >= 2) (*sources)[r] = pick;
    }
    refs_out->clear();
    for (int r : refs)
        if (sources->count(r)) refs_out->push_back(r);
}

// --dense-debug: raw little-endian arrays, one file per frame and stage (index.json lists them)
void dump_raw(const std::string& dir, const std::string& name, const void* p, size_t bytes) {
    if (dir.empty()) return;
    FILE* f = std::fopen(join(dir, name.c_str()).c_str(), "wb");
    if (!f) return;
    std::fwrite(p, 1, bytes, f);
    std::fclose(f);
}

void dump_depth(const std::string& dir, const char* stage, int r, const std::vector<float>& d) {
    dump_raw(dir, fmt("%s_%04d.f32", stage, r), d.data(), d.size() * sizeof(float));
}

void dump_view(const std::string& dir, int frame, const RowPoseView& v) {
    const size_t px = static_cast<size_t>(v.width) * v.height;
    std::vector<uint8_t> img(px);
    for (int y = 0; y < v.height; ++y)
        std::memcpy(&img[static_cast<size_t>(y) * v.width], v.image + static_cast<size_t>(y) * v.stride, v.width);
    dump_raw(dir, fmt("img_%04d.u8", frame), img.data(), px);
    dump_raw(dir, fmt("R_%04d.f64", frame), v.R, sizeof(double) * 9 * v.height);
    dump_raw(dir, fmt("C_%04d.f64", frame), v.C, sizeof(double) * 3 * v.height);
}

void dump_index(const std::string& dir, const DensePlan& plan, const RowPoseView& v0, int num_depths) {
    std::string idx = "{\"width\": " + std::to_string(v0.width) + ", \"height\": " + std::to_string(v0.height) +
                      ", \"fx\": " + json_num(v0.fx) + ", \"fy\": " + json_num(v0.fy) + ", \"cx\": " +
                      json_num(v0.cx) + ", \"cy\": " + json_num(v0.cy) + ", \"median_depth_m\": " +
                      json_num(plan.depth_med) + ", \"focal_px\": " + json_num(plan.fx) + ", \"num_depths\": " +
                      std::to_string(num_depths) + ", \"refs\": [";
    for (size_t j = 0; j < plan.refs.size(); ++j) {
        const int r = plan.refs[j];
        std::string src;
        for (int k : plan.sources.at(r)) src += (src.empty() ? "" : ", ") + std::to_string(k);
        idx += (j ? ", " : "") + std::string("{\"frame\": ") + std::to_string(r) + ", \"depth_min\": " +
               json_num(plan.range.at(r).first) + ", \"depth_max\": " + json_num(plan.range.at(r).second) +
               ", \"sources\": [" + src + "]}";
    }
    idx += "]}\n";
    dump_raw(dir, "index.json", idx.data(), idx.size());
}

}  // namespace

bool reconstruct_dense(const CaptureFile& cap, const PoseEstimate& pr, const std::string& out_dir,
                       const ReconOptions& opt, std::string* dense_json, Mesh* mesh_out, std::string* error,
                       const ReconLog& log, const ReconProgress& progress, const std::atomic<bool>* cancel) {
    report(progress, "depth", 0.0);  // a keyframe failure below is a depth-stage failure, not the previous stage's
    const int n = static_cast<int>(pr.p_wc.size());
    std::vector<double> meds(n);
    for (int i = 0; i < n; ++i) {
        double lo, hi;
        depth_range(pr, i, &lo, &meds[i], &hi);
    }
    DensePlan plan;
    plan.depth_med = median(meds);
    plan.fx = pr.K.fx;
    select_keyframes(pr.p_wc, plan.depth_med, pr.blur_px, &plan.refs, &plan.sources, opt.dense_sources);
    for (int r : plan.refs) {
        double lo, med, hi;
        depth_range(pr, r, &lo, &med, &hi);
        plan.range[r] = {lo, hi};
    }
    if (!opt.dense_debug_dir.empty()) {
        // every frame (view, position, blur, depth range), so that a replay can plan keyframes and sources anew
        std::error_code ec;
        std::filesystem::create_directories(opt.dense_debug_dir, ec);
        std::string fj = "{\"frames\": [";
        for (int i = 0; i < n; ++i) {
            double lo, med, hi;
            depth_range(pr, i, &lo, &med, &hi);
            fj += (i ? ", " : "") + std::string("{\"p\": ") + jv3(pr.p_wc[i]) + ", \"blur\": " +
                  json_num(pr.blur_px.empty() ? 0.0 : pr.blur_px[i]) + ", \"range\": [" + json_num(lo) + ", " +
                  json_num(med) + ", " + json_num(hi) + "]}";
            const std::unique_ptr<DenseView> v = make_view(cap, pr, i);
            dump_view(opt.dense_debug_dir, i, v->v);
        }
        fj += "], \"blur\": " + std::string(pr.blur_px.empty() ? "false" : "true") + ", \"focal_px\": " +
              json_num(pr.K.fx) + "}\n";
        dump_raw(opt.dense_debug_dir, "frames.json", fj.data(), fj.size());
    }
    if (!pr.blur_px.empty() && !plan.refs.empty()) {
        double ks = 0, km = 0, as = 0;
        int ab = 0;
        for (int r : plan.refs) {
            ks += pr.blur_px[r];
            km = std::max(km, pr.blur_px[r]);
            ab += pr.blur_px[r] > kBlurThresholdPx;
        }
        for (double b : pr.blur_px) as += b;
        plan.blur_json = "{\"keyframes_mean\": " + json_num(ks / plan.refs.size()) + ", \"keyframes_max\": " +
                         json_num(km) + ", \"all_frames_mean\": " + json_num(as / pr.blur_px.size()) +
                         ", \"threshold_px\": " + json_num(kBlurThresholdPx) + ", \"keyframes_above_threshold\": " +
                         std::to_string(ab) + "}";
    }
    plan.blur_px = pr.blur_px;
    // exposure x ISO normalised to the median keyframe in linear light (AE may be unlocked; AWB is locked at capture)
    std::vector<double> expo;
    for (int r : plan.refs) {
        const FrameHeaderV1& h = cap.frames[r].header;
        if (h.exposure_ns > 0 && h.iso > 0) expo.push_back(static_cast<double>(h.exposure_ns) * h.iso);
    }
    const double expo_ref = expo.empty() ? 0.0 : median(expo);
    plan.colour_of = [&cap, &pr, expo_ref](int r, const RowPoseView& v) {
        const CaptureFrame& fr = cap.frames[r];
        ColourSource s;
        s.view = v;
        s.K = &pr.K;
        s.luma = fr.pixels;
        s.luma_stride = static_cast<int>(fr.header.row_stride);
        s.chroma = fr.chroma;
        const double e = static_cast<double>(fr.header.exposure_ns) * fr.header.iso;
        s.gain = expo_ref > 0 && e > 0 ? expo_ref / e : 1.0;
        s.weight = pr.blur_px.empty() ? 1.0 : 1.0 / (1.0 + pr.blur_px[r] * pr.blur_px[r]);
        return s;
    };
    return dense_from_plan(plan, [&](int i) { return make_view(cap, pr, i); }, out_dir, opt, dense_json, mesh_out,
                           error, log, progress, cancel);
}

bool dense_from_plan(const DensePlan& plan, const DenseViewFn& view_of, const std::string& out_dir,
                     const ReconOptions& opt, std::string* dense_json, Mesh* mesh_out, std::string* error,
                     const ReconLog& log, const ReconProgress& progress, const std::atomic<bool>* cancel) {
    report(progress, "depth", 0.0);
    const std::vector<int>& refs = plan.refs;
    const double depth_med = plan.depth_med;
    const std::string& dbg = opt.dense_debug_dir;
    if (!dbg.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dbg, ec);
    }
    emit(log, fmt("dense: %zu keyframes, median depth %.3f m", refs.size(), depth_med));
    if (refs.empty()) {
        *error = "dense: no keyframe has two sources with 4-25 % baseline (move the phone more)";
        return false;
    }
    const int nr = static_cast<int>(refs.size());
    // Views of recent frames (consecutive keyframes share sources). The first keyframe's view is made here: its size
    // sets the memory budget and the dump index. The CPU lane below makes the others.
    std::map<int, std::shared_ptr<DenseView>> cache;
    cache.emplace(refs[0], std::shared_ptr<DenseView>(view_of(refs[0])));
    const int w0 = cache.at(refs[0])->v.width, h0 = cache.at(refs[0])->v.height;
    SweepParams sp;
    sp.num_depths = opt.num_depths;
    if (opt.mem_budget_bytes > 0 && w0 > 0 && h0 > 0) {  // SGM holds cost, valid, L and S per pixel and depth: 7 bytes
        const double px = static_cast<double>(w0) * h0;
        const double fit_d = px > 0 ? std::floor(opt.mem_budget_bytes / (px * 7.0)) : 0.0;
        const int fit = std::isfinite(fit_d)
                            ? static_cast<int>(std::min(std::max(fit_d, 0.0), static_cast<double>(sp.num_depths)))
                            : sp.num_depths;
        if (fit < sp.num_depths) {
            sp.num_depths = std::max(32, fit);
            emit(log, fmt("dense: memory budget %.0f MB -> %d depth planes (requested %d)",
                          opt.mem_budget_bytes / 1048576.0, sp.num_depths, opt.num_depths));
        }
    }
    if (!dbg.empty()) dump_index(dbg, plan, cache.at(refs[0])->v, sp.num_depths);
    auto label_step = [&](int r) {  // one sweep label of keyframe r, in inverse depth (1/m)
        const std::pair<double, double>& rg = plan.range.at(r);
        return (1.0 / rg.first - 1.0 / rg.second) / std::max(sp.num_depths - 1, 1);
    };
    CoarseToFineParams cp;
    cp.levels = std::max(1, opt.dense_levels);
    CoarseToFineStats cstats;
    const double vox = opt.voxel_m > 0 ? opt.voxel_m : std::min(0.01, std::max(0.0015, 2.0 * depth_med / plan.fx));
    // Truncation: at least 4 voxels, and at least dense_trunc_labels sweep labels of depth at the median depth (median
    // over keyframes of the label step). Two views of one surface differ by about a label; with a narrower band their
    // samples do not overlap and the fused surface breaks up into layers and holes.
    double trunc = 4.0 * vox;
    {
        std::vector<double> steps;
        for (int r : refs) steps.push_back(depth_med * depth_med * label_step(r));
        if (!steps.empty()) trunc = std::max(trunc, opt.dense_trunc_labels * median(steps));
    }
    // the multi-view filter checks each map against `win` neighbours on either side
    const int win = opt.dense_visibility ? 3 : 2;
    const bool speckle = opt.dense_speckle_px >= 0 && opt.dense_visibility;
    const int min_px = opt.dense_speckle_px > 0 ? opt.dense_speckle_px : std::max(16, w0 * h0 / 10000);

    // Depth, multi-view filter and fusion as a pipeline. The main thread drives the sweeps (the GPU when opt.sweep is
    // set; depth_coarse_to_fine runs one per pyramid level); a serial CPU lane prepares keyframe j + 1 (undistorted
    // views, census codes, colour source) while keyframe j sweeps, and filters and fuses keyframe j - win once j's
    // depths exist. Every step gets the inputs it had in the serial order and the lane runs its tasks in that order
    // (TSDF updates included), so the output is the serial one; HOLOSCAN_CORE_OVERLAP=0 runs the same tasks inline.
    struct Prep {
        std::shared_ptr<DenseView> ref;
        std::vector<std::shared_ptr<DenseView>> src;
        std::vector<uint32_t> census;  // census5x5 of the reference, then of each source (full resolution)
        ColourSource cs;
    };
    std::vector<Prep> preps(nr);
    std::vector<std::vector<float>> depths(nr), raw(nr);
    std::vector<std::vector<uint8_t>> levels(nr);
    TsdfVolume tsdf(vox, trunc);
    std::vector<float> pts;
    std::vector<uint8_t> pts_rgb;
    long long kept_total = 0, removed_fs = 0, speckle_removed = 0;
    long long by_level[4] = {0, 0, 0, 0};
    int next_fuse = 0;
    std::vector<std::promise<void>> prepared(nr);
    std::vector<std::future<void>> prepared_f;
    for (auto& p : prepared) prepared_f.push_back(p.get_future());
    auto prepare = [&](int j) {
        const int r = refs[j];
        const std::vector<int>& sources = plan.sources.at(r);
        Prep& P = preps[j];
        auto view = [&](int k) {
            auto it = cache.find(k);
            if (it != cache.end()) return it->second;
            std::shared_ptr<DenseView> v(view_of(k));
            cache.emplace(k, v);
            return v;
        };
        int first = r;
        for (int k : sources) first = std::min(first, k);
        for (auto it = cache.begin(); it != cache.end() && it->first < first;) it = cache.erase(it);
        P.ref = view(r);
        for (int k : sources) P.src.push_back(view(k));
        const RowPoseView& rv = P.ref->v;
        const size_t px = static_cast<size_t>(rv.width) * rv.height;
        P.census.resize(px * (1 + P.src.size()));
        for (size_t v = 0; v <= P.src.size(); ++v) {
            const RowPoseView& cv = v == 0 ? rv : P.src[v - 1]->v;
            census5x5(cv.image, cv.width, cv.height, cv.stride, P.census.data() + px * v);
        }
        if (!dbg.empty()) {
            dump_view(dbg, r, rv);
            for (size_t k = 0; k < P.src.size(); ++k) dump_view(dbg, sources[k], P.src[k]->v);
        }
        // Colour sources: the keyframes' raw frames (YCbCr when the capture carries chroma, else luma = grey), through
        // plan.colour_of (reconstruct_dense); a replay without the capture colours grey from the undistorted image.
        if (plan.colour_of) {
            P.cs = plan.colour_of(r, rv);
        } else {
            P.cs.view = rv;
            P.cs.luma = rv.image;
            P.cs.luma_stride = rv.stride;
        }
    };
    auto fuse = [&](int i) {  // filter keyframe i against its neighbours' unfiltered depths, then fuse it
        const int r = refs[i];
        const RowPoseView& v = preps[i].ref->v;
        std::vector<float>& d = depths[i];
        std::vector<RowPoseView> nv;
        std::vector<const float*> nd;
        std::vector<const uint8_t*> nl;
        for (int k = std::max(0, i - win); k < std::min(nr, i + win + 1); ++k)
            if (k != i) {
                nv.push_back(preps[k].ref->v);
                nd.push_back(raw[k].data());
                nl.push_back(levels[k].data());
            }
        if (!nv.empty()) {
            const int agree = std::min(opt.min_agree, static_cast<int>(nv.size()));
            if (opt.dense_visibility) {
                VisibilityParams vp;
                vp.min_agree = agree;
                vp.inv_tol = opt.dense_inv_tol_labels * label_step(r);
                kept_total += filter_depth_visibility(v, d.data(), levels[i].data(), nv.data(), nd.data(), nl.data(),
                                                      static_cast<int>(nv.size()), vp, &removed_fs);
            } else {
                kept_total += filter_depth_consistency(v, d.data(), nv.data(), nd.data(), static_cast<int>(nv.size()),
                                                       0.01f, agree);
            }
        }
        if (i >= win) std::vector<float>().swap(raw[i - win]);  // no later window reaches back to i - win
        if (speckle) {  // each map on its own
            const int rm = filter_depth_speckles(d.data(), v.width, v.height, 0.02f, min_px, 2.0 * label_step(r));
            speckle_removed += rm;
            kept_total -= rm;
        }
        const std::vector<uint8_t>& lv = levels[i];
        for (size_t p = 0; p < d.size(); ++p)
            if (d[p] > 0 && lv[p] < 4) ++by_level[lv[p]];
        dump_depth(dbg, "consistent", r, d);
        tsdf.integrate(v, d.data(), 1, static_cast<float>(3.0 * depth_med), lv.data());
        const ColourSource& cs = preps[i].cs;
        for (int row = 0; row < v.height; row += 2)
            for (int u = 0; u < v.width; u += 2) {
                const double z = d[static_cast<size_t>(row) * v.width + u];
                if (!(std::isfinite(z) && z > 0)) continue;
                const V3 xc = v3((u - v.cx) / v.fx * z, (row - v.cy) / v.fy * z, z);
                const double* R = v.R + 9 * row;
                const double* C = v.C + 3 * row;
                for (int a = 0; a < 3; ++a)
                    pts.push_back(static_cast<float>(R[3 * a] * xc[0] + R[3 * a + 1] * xc[1] + R[3 * a + 2] * xc[2] + C[a]));
                float rgb[3] = {0.2140f, 0.2140f, 0.2140f};  // mid grey (sRGB 128) where the raw frame has no sample
                sample_linear_rgb(cs, u, row, rgb);
                for (int a = 0; a < 3; ++a)
                    pts_rgb.push_back(static_cast<uint8_t>(std::lround(255.0 * linear_to_srgb(rgb[a]))));
            }
    };  // the filtered depths stay: carving below needs every map
    double sweep_ms = 0;
    SerialLane lane;  // after everything its tasks touch: see SerialLane
    auto post_prepare = [&](int j) {
        lane.post([&, j] {
            prepare(j);
            prepared[j].set_value();
        });
    };
    const auto t_depth = std::chrono::steady_clock::now();
    post_prepare(0);
    for (int j = 0; j < nr; ++j) {
        if (cancelled(cancel)) {
            *error = "cancelled";
            return false;
        }
        report(progress, "depth", static_cast<double>(j) / nr);
        prepared_f[j].wait();
        if (j + 1 < nr) post_prepare(j + 1);
        Prep& P = preps[j];
        RowPoseView rv = P.ref->v;
        const size_t npx = static_cast<size_t>(rv.width) * rv.height;
        rv.census = P.census.data();
        std::vector<RowPoseView> srcs;
        for (const auto& s : P.src) {
            srcs.push_back(s->v);
            srcs.back().census = P.census.data() + npx * srcs.size();
        }
        SweepParams spj = sp;
        spj.depth_min = plan.range.at(refs[j]).first;
        spj.depth_max = plan.range.at(refs[j]).second;
        std::vector<float> d(npx, 0.0f);
        std::vector<uint8_t> lv(npx, 255);
        const auto t_sw = std::chrono::steady_clock::now();
        // the full-resolution sweep, texture-gated, with its holes filled from the coarser levels (the census codes
        // handed in serve the full-resolution sweep; the coarse views carry none and compute their own)
        depth_coarse_to_fine(rv, srcs.data(), static_cast<int>(srcs.size()), spj, cp, opt.sweep, d.data(), lv.data(),
                             &cstats);
        sweep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sw).count();
        P.src.clear();
        std::vector<uint32_t>().swap(P.census);
        lane.post([&, j, dj = std::move(d), lj = std::move(lv)]() mutable {
            dump_depth(dbg, "masked", refs[j], dj);
            if (!dbg.empty()) dump_raw(dbg, fmt("level_%04d.u8", refs[j]), lj.data(), lj.size());
            raw[j] = dj;
            depths[j] = std::move(dj);
            levels[j] = std::move(lj);
            for (; next_fuse <= j - win; ++next_fuse) fuse(next_fuse);
        });
    }
    const int maps_accel = cstats.maps_accel, maps_cpu = cstats.maps_cpu;
    report(progress, "depth", 1.0);
    const double depth_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_depth).count();
    const std::string backend = opt.sweep ? (opt.sweep_backend.empty() ? "accel" : opt.sweep_backend) : "cpu";
    emit(log, fmt("dense: depth stage %.0f ms (sweep %.0f ms) on %s: %d maps accelerated, %d on the CPU", depth_ms,
                  sweep_ms, backend.c_str(), maps_accel, maps_cpu));
    report(progress, "fusion", 0.0);  // the maps not yet filtered and fused (the rest overlapped the sweeps)
    lane.post([&] {
        for (; next_fuse < nr; ++next_fuse) fuse(next_fuse);
    });
    lane.wait();
    cache.clear();
    emit(log, fmt("dense: CPU lane %.0f ms (%s the sweeps)", lane.busy_ms(),
                  lane.overlapped() ? "overlapping" : "serial with"));
    if (speckle) emit(log, fmt("dense: speckle filter (< %d px) removed %lld depths", min_px, speckle_removed));
    emit(log, fmt("dense: depth pyramid %d levels: %lld / %lld / %lld swept depths from full / 1/2 / 1/4; after "
                  "the multi-view filter %lld / %lld / %lld (%lld removed by free space)",
                  cp.levels, cstats.px_level[0], cstats.px_level[1], cstats.px_level[2], by_level[0], by_level[1],
                  by_level[2], removed_fs));
    long long carved = 0;
    if (opt.dense_carve_weight > 0) {  // after all keyframes are integrated, so the order does not matter
        for (int i = 0; i < nr; ++i)
            carved += tsdf.carve(preps[i].ref->v, depths[i].data(), 2, static_cast<float>(3.0 * depth_med),
                                 static_cast<float>(opt.dense_carve_weight));
        emit(log, fmt("dense: free-space carving: %lld voxel updates", carved));
    }
    std::map<int, ColourSource> csrc;
    int n_chroma = 0;
    double gain_lo = 1.0, gain_hi = 1.0;
    uint8_t col_enc = kEncUnknown;
    for (int i = 0; i < nr; ++i) {
        const ColourSource& s = preps[i].cs;
        gain_lo = std::min(gain_lo, s.gain);
        gain_hi = std::max(gain_hi, s.gain);
        if (s.chroma.cbcr) {
            ++n_chroma;
            col_enc = s.chroma.encoding;
        }
        csrc.emplace(refs[i], s);
    }
    report(progress, "fusion", 1.0);
    report(progress, "mesh", 0.0);
    Mesh mesh = tsdf.extract(2.0f);
    if (mesh.faces.empty()) {  // no surface seen consistently by two keyframes: a failed scan, not an empty result
        *error = fmt("dense: empty mesh: %lld depths agree between the %zu keyframes (scan a textured object and "
                     "move the phone around it)", kept_total, refs.size());
        return false;
    }
    report(progress, "mesh", 0.5);
    // Keyframes are 4 % of the depth apart, so neighbours see nearly the same surface: colour from at most
    // kMaxColourViews of them, the sharpest of each run of consecutive keyframes (cost is vertices x views).
    constexpr size_t kMaxColourViews = 32;
    std::vector<ColourSource> cviews;
    const size_t n_buckets = std::min(refs.size(), kMaxColourViews);
    for (size_t b = 0; b < n_buckets; ++b) {
        size_t best = b * refs.size() / n_buckets;
        for (size_t j = best + 1; j < (b + 1) * refs.size() / n_buckets; ++j)
            if (!plan.blur_px.empty() && plan.blur_px[refs[j]] < plan.blur_px[refs[best]]) best = j;
        cviews.push_back(csrc.at(refs[best]));
    }
    ColourOptions copt;
    copt.voxel = vox;
    ColourStats cst;
    colour_mesh(&mesh, cviews, copt, &cst);
    const char* col_source = n_chroma == 0 ? "luma" : (n_chroma == static_cast<int>(refs.size()) ? "chroma" : "mixed");
    emit(log, fmt("colour: %s from %d of %zu keyframes (%s), %zu of %zu vertices seen, %zu filled from neighbours "
                  "(unseen: %zu out of frame, %zu grazing, %zu occluded), %.0f ms (z-buffers %.0f ms)",
                  col_source, cst.views, refs.size(), colour_encoding_name(col_enc), cst.coloured, cst.vertices,
                  cst.filled, cst.unseen_out_of_frame, cst.unseen_grazing, cst.unseen_occluded, cst.ms, cst.raster_ms));
    report(progress, "export", 0.0);
    if (!write_ply_mesh(join(out_dir, "mesh.ply").c_str(), mesh)) {
        *error = "cannot write mesh.ply";
        return false;
    }
    const bool glb = write_glb(join(out_dir, "mesh.glb"), mesh);
    if (!opt.defer_exports && !write_stl(join(out_dir, "mesh.stl"), mesh)) {
        *error = "cannot write mesh.stl";
        return false;
    }
    const size_t npts = pts.size() / 3;
    if (!write_ply_points(join(out_dir, "points.ply").c_str(), pts.data(), npts, pts_rgb.data())) {
        *error = "cannot write points.ply";
        return false;
    }
    // deferred: write_deferred_export makes it from points.ply when asked; the count is what it will write
    const long step_pts = opt.defer_exports ? static_cast<long>(step_point_count(npts))
                                            : write_step_points(join(out_dir, "points.step"), pts.data(), npts);
    if (step_pts < 0) {
        *error = "cannot write points.step";
        return false;
    }
    emit(log, fmt("dense: %lld consistent depths, %zu points, mesh %zu vertices / %zu faces, voxel %.1f mm, "
                  "truncation %.1f mm", kept_total, npts, mesh.vertices.size() / 3, mesh.faces.size() / 3, vox * 1e3,
                  trunc * 1e3));
    std::string bbox = "null";  // mesh extent (m) along x, y, z
    if (!mesh.vertices.empty()) {
        float mn[3], mx[3];
        for (int d = 0; d < 3; ++d) mn[d] = mx[d] = mesh.vertices[d];
        for (size_t i = 3; i < mesh.vertices.size(); ++i) {
            mn[i % 3] = std::min(mn[i % 3], mesh.vertices[i]);
            mx[i % 3] = std::max(mx[i % 3], mesh.vertices[i]);
        }
        bbox = "[" + json_num(mx[0] - mn[0]) + ", " + json_num(mx[1] - mn[1]) + ", " + json_num(mx[2] - mn[2]) + "]";
    }
    std::string kf = "[";
    for (size_t j = 0; j < refs.size(); ++j) kf += (j ? ", " : "") + std::to_string(refs[j]);
    kf += "]";
    *dense_json = "{\"keyframes\": " + kf + ", \"voxel_m\": " + json_num(vox) + ", \"truncation_m\": " +
                  json_num(trunc) + ", \"n_points\": " +
                  std::to_string(npts) + ", \"num_depths\": " + std::to_string(sp.num_depths) + ", \"mesh_vertices\": " + std::to_string(mesh.vertices.size() / 3) +
                  ", \"mesh_faces\": " + std::to_string(mesh.faces.size() / 3) + ", \"consistent_depths\": " +
                  std::to_string(kept_total) + ", \"median_depth_m\": " + json_num(depth_med) +
                  ", \"mesh_glb\": " + jbool(glb) + ", \"step_points\": " + std::to_string(step_pts) +
                  ", \"bbox_m\": " + bbox + ", \"keyframe_blur_px\": " + plan.blur_json + ", \"depth_backend\": " +
                  json_quote(backend) + ", \"depth_maps_accel\": " + std::to_string(maps_accel) +
                  ", \"depth_maps_cpu\": " + std::to_string(maps_cpu) + ", \"depth_stage_ms\": " +
                  json_num(depth_ms) + ", \"sweep_ms\": " + json_num(sweep_ms) + ", \"mesh_stl\": true" +
                  ", \"deferred_exports\": " + (opt.defer_exports ? "[\"mesh.stl\", \"points.step\"]" : "[]") +
                  ", \"depth_levels\": " +
                  std::to_string(cp.levels) + ", \"swept_depths_by_level\": [" + std::to_string(cstats.px_level[0]) +
                  ", " + std::to_string(cstats.px_level[1]) + ", " + std::to_string(cstats.px_level[2]) + ", " +
                  std::to_string(cstats.px_level[3]) + "], \"multiview_filter\": " +
                  json_quote(opt.dense_visibility ? "visibility" : "consistency") + ", \"removed_free_space\": " +
                  std::to_string(removed_fs) + ", \"removed_speckles\": " + std::to_string(speckle_removed) + ", \"carved_voxel_updates\": " + std::to_string(carved) + ", \"colour\": {\"source\": " +
                  json_quote(col_source) + ", \"encoding\": " +
                  json_quote(n_chroma ? colour_encoding_name(col_enc) : "none") + ", \"keyframes\": " +
                  std::to_string(cst.views) + ", \"keyframes_with_chroma\": " + std::to_string(n_chroma) +
                  ", \"vertices_seen\": " + std::to_string(cst.coloured) + ", \"vertices_filled\": " +
                  std::to_string(cst.filled) + ", \"vertices_uncoloured\": " + std::to_string(cst.uncoloured) +
                  ", \"unseen\": {\"out_of_frame\": " + std::to_string(cst.unseen_out_of_frame) + ", \"grazing\": " +
                  std::to_string(cst.unseen_grazing) + ", \"occluded\": " + std::to_string(cst.unseen_occluded) + "}" +
                  ", \"exposure_gain\": [" + json_num(gain_lo) + ", " + json_num(gain_hi) + "], \"ms\": " +
                  json_num(cst.ms) + "}}";
    if (mesh_out) *mesh_out = std::move(mesh);
    return true;
}

bool load_dense_dump(const std::string& dir, const ReconOptions& opt, DensePlan* plan, DenseViewFn* view_of,
                     std::string* error) {
    std::string text;
    {
        FILE* f = std::fopen(join(dir, "index.json").c_str(), "rb");
        if (!f) {
            *error = "cannot read " + join(dir, "index.json");
            return false;
        }
        char buf[4096];
        for (size_t k; (k = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, k);
        std::fclose(f);
    }
    std::string perr;
    const Json idx = Json::parse(text, &perr);
    if (!perr.empty() || !idx["refs"].is_array()) {
        *error = "bad index.json: " + perr;
        return false;
    }
    *plan = DensePlan();
    plan->depth_med = idx["median_depth_m"].num(0);
    plan->fx = idx["focal_px"].num(idx["fx"].num(0));
    for (size_t j = 0; j < idx["refs"].size(); ++j) {
        const Json& e = idx["refs"][j];
        // CO-17: frame ids / depth ranges from an untrusted index.json were used
        // in allocations and indexing with no validation.
        const double fr = e["frame"].num(0);
        if (!std::isfinite(fr) || fr < 0 || fr > 1000000) {
            *error = "bad index.json: frame id out of range";
            return false;
        }
        const int r = static_cast<int>(fr);
        const double dmn = e["depth_min"].num(0), dmx = e["depth_max"].num(0);
        if (!std::isfinite(dmn) || !std::isfinite(dmx) || !(dmn > 0) || !(dmx > dmn)) {
            *error = "bad index.json: depth range must satisfy 0 < depth_min < depth_max";
            return false;
        }
        plan->refs.push_back(r);
        plan->range[r] = {dmn, dmx};
        for (double k : e["sources"].numbers()) {
            if (!std::isfinite(k) || k < 0 || k > 1000000) {
                *error = "bad index.json: source frame id out of range";
                return false;
            }
            plan->sources[r].push_back(static_cast<int>(k));
        }
    }
    // with every frame dumped (frames.json), plan keyframes and sources anew with this build's select_keyframes
    if (FILE* f = std::fopen(join(dir, "frames.json").c_str(), "rb")) {
        std::string ft;
        char buf[4096];
        for (size_t k; (k = std::fread(buf, 1, sizeof buf, f)) > 0;) ft.append(buf, k);
        std::fclose(f);
        const Json fr = Json::parse(ft, &perr);
        if (perr.empty() && fr["frames"].is_array()) {
            std::vector<V3> P;
            std::vector<double> blur, meds;
            std::vector<std::pair<double, double>> rng;
            for (size_t i = 0; i < fr["frames"].size(); ++i) {
                const Json& e = fr["frames"][i];
                const std::vector<double> p = e["p"].numbers(), r = e["range"].numbers();
                if (p.size() != 3 || r.size() != 3) break;
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) || !std::isfinite(r[0]) ||
                    !std::isfinite(r[1]) || !std::isfinite(r[2]) || !(0 < r[0] && r[0] < r[2]))
                    break;
                P.push_back(V3{{p[0], p[1], p[2]}});
                blur.push_back(e["blur"].num(0));
                meds.push_back(r[1]);
                rng.push_back({r[0], r[2]});
            }
            if (P.size() == fr["frames"].size() && !P.empty()) {
                if (!fr["blur"].boolean(true)) blur.clear();
                plan->depth_med = median(meds);
                plan->refs.clear();
                plan->range.clear();
                select_keyframes(P, plan->depth_med, blur, &plan->refs, &plan->sources, opt.dense_sources);
                for (int r : plan->refs) {
                    if (r < 0 || static_cast<size_t>(r) >= rng.size()) {  // CO-17
                        *error = "bad frames.json: keyframe id out of range";
                        return false;
                    }
                    plan->range[r] = rng[static_cast<size_t>(r)];
                }
            }
        }
    }
    // CO-17: w/h from index.json fed d->img.assign(w*h) with negative values
    // casting to a huge size_t -> bad_alloc/throw.
    const double wd = idx["width"].num(0), hd = idx["height"].num(0);
    if (!std::isfinite(wd) || !std::isfinite(hd) || wd < 1 || hd < 1 || wd > 100000 || hd > 100000 ||
        wd * hd > 1e9) {
        *error = "bad index.json: width/height out of range";
        return false;
    }
    const int w = static_cast<int>(wd), h = static_cast<int>(hd);
    const double fx = idx["fx"].num(0), fy = idx["fy"].num(0), cx = idx["cx"].num(0), cy = idx["cy"].num(0);
    if (!std::isfinite(fx) || !std::isfinite(fy) || !(fx > 0) || !(fy > 0) || !std::isfinite(cx) || !std::isfinite(cy)) {
        *error = "bad index.json: intrinsics out of range";
        return false;
    }
    *view_of = [dir, w, h, fx, fy, cx, cy](int i) {
        std::unique_ptr<DenseView> d(new DenseView);
        d->img.assign(static_cast<size_t>(w) * h, 0);
        d->R.assign(static_cast<size_t>(h) * 9, 0.0);
        d->C.assign(static_cast<size_t>(h) * 3, 0.0);
        auto rd = [&](const char* pat, void* p, size_t bytes) {
            FILE* f = std::fopen(join(dir, fmt(pat, i).c_str()).c_str(), "rb");
            if (!f) return;
            const size_t got = std::fread(p, 1, bytes, f);
            (void)got;
            std::fclose(f);
        };
        rd("img_%04d.u8", d->img.data(), d->img.size());
        rd("R_%04d.f64", d->R.data(), d->R.size() * sizeof(double));
        rd("C_%04d.f64", d->C.data(), d->C.size() * sizeof(double));
        RowPoseView& v = d->v;
        v.width = w;
        v.height = h;
        v.fx = fx;
        v.fy = fy;
        v.cx = cx;
        v.cy = cy;
        v.image = d->img.data();
        v.stride = w;
        v.R = d->R.data();
        v.C = d->C.data();
        return d;
    };
    return !plan->refs.empty();
}

// ------------------------------------------------------------------------------------------------ profile
ProcessingProfile processing_profile(double total_ram_mb, double avail_ram_mb) {
    ProcessingProfile p;
    p.total_ram_mb = total_ram_mb;
    p.avail_ram_mb = avail_ram_mb;
    p.threads = worker_count();
    if (!(total_ram_mb > 0)) {
        p.name = "none";
        return p;
    }
    p.name = total_ram_mb >= 4500 ? "full" : total_ram_mb >= 2800 ? "balanced" : "light";
    p.budget_mb = p.name == "full" ? 2400 : p.name == "balanced" ? 1200 : 512;
    p.depth_budget_mb = total_ram_mb / 8.0;
    if (avail_ram_mb > 0 && avail_ram_mb < 2.0 * p.depth_budget_mb) {
        p.depth_budget_mb = 0.5 * avail_ram_mb;
        p.memory_limited = true;
    }
    return p;
}

std::string ProcessingProfile::json() const {
    return "{\"name\": " + json_quote(name) + ", \"total_ram_mb\": " + json_num(total_ram_mb) +
           ", \"avail_ram_mb\": " + json_num(avail_ram_mb) + ", \"budget_mb\": " + json_num(budget_mb) +
           ", \"depth_budget_mb\": " + json_num(depth_budget_mb) + ", \"memory_limited\": " + jbool(memory_limited) +
           ", \"threads\": " + std::to_string(threads) + "}";
}

ProcessingProfile apply_processing_profile(ReconOptions* opt, double total_ram_mb, double avail_ram_mb) {
    const ProcessingProfile p = processing_profile(total_ram_mb, avail_ram_mb);
    if (p.depth_budget_mb > 0 && !(opt->mem_budget_bytes > 0)) opt->mem_budget_bytes = p.depth_budget_mb * 1048576.0;
    opt->processing_json = p.json();
    return p;
}

// ------------------------------------------------------------------------------------------------ run
bool run_recon(const std::string& capture_path, const std::string& out_dir, const ReconOptions& opt,
               ReconOutput* out, std::string* error, const ReconLog& log, const ReconProgress& progress,
               const std::atomic<bool>* cancel) {
    g_stage_clock = StageClock{};
    const BigCoreScope big_cores_only;  // see parallel.hpp: the little cores slowed the pose stages
    report(progress, "load", 0.0);
    {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        if (ec) {
            *error = "cannot create " + out_dir + ": " + ec.message();
            return false;
        }
    }
    CaptureFile cap;
    if (!load_capture_file(capture_path, opt.camera_id, &cap, error)) return false;
    if (cap.data_crc_ok == 0) {
        *error = "capture data CRC mismatch (file corrupted)";
        return false;
    }
    report(progress, "load", 1.0);
    // a wide | tele stereo stream reconstructs on the wide half; o carries the profile view for it
    ReconOptions o = opt;
    std::string stereo_prep;
    if (!prepare_stereo(&cap, &o, &stereo_prep, error, log)) return false;
    std::string flash_prep;  // an interleaved flash capture: poses and depth from the unlit frames only
    prepare_flash(&cap, &flash_prep, log);
    PoseEstimate pr;
    if (!estimate_poses(&cap, o, &pr, error, log, progress, cancel)) return false;
    if (!stereo_prep.empty()) {
        report(progress, "stereo", 0.0);
        stereo_scale(cap, &pr, o, stereo_prep, log);
        report(progress, "stereo", 1.0);
    }
    if (!o.marker_dict.empty()) {
        report(progress, "marker", 0.0);
        marker_scale(cap, &pr, o, log);
        report(progress, "marker", 1.0);
    }
    if (!write_tum(join(out_dir, "trajectory.tum"), pr.anchor_ns, pr.R_wc, pr.p_wc)) {
        *error = "cannot write trajectory.tum";
        return false;
    }
    const Intrinsics& K = pr.K;
    double path = 0;
    for (size_t i = 1; i < pr.p_wc.size(); ++i) path += norm(pr.p_wc[i] - pr.p_wc[i - 1]);
    std::string s = "{\n  \"schema\": \"holoscan_core.recon/1\",\n  \"camera_id\": " + json_quote(pr.camera_id) +
                    ",\n  \"intrinsics\": {\"fx\": " + json_num(K.fx) + ", \"fy\": " + json_num(K.fy) +
                    ", \"cx\": " + json_num(K.cx) + ", \"cy\": " + json_num(K.cy) + ", \"source\": " +
                    json_quote(K.source) + ", \"dist_opencv_k1k2p1p2k3\": [" + json_num(K.dist[0]) + ", " +
                    json_num(K.dist[1]) + ", " + json_num(K.dist[2]) + ", " + json_num(K.dist[3]) + ", " +
                    json_num(K.dist[4]) + "], \"dist_source\": " + json_quote(K.dist_source) + "},\n  \"frames\": " +
                    std::to_string(pr.anchor_ns.size()) + ",\n  \"t_d_s\": " + json_num(pr.sfm.t_d) +
                    ",\n  \"readout_ms\": " + json_num(pr.readout_prior_ms * pr.sfm.readout.scale) +
                    ",\n  \"readout_sigma_ms\": " + json_num(pr.readout_prior_ms * pr.sfm.readout.sigma) +
                    ",\n  \"readout_freed\": " + jbool(pr.sfm.readout.freed) +
                    ",\n  \"b_g_extra_rad_s\": " + jv3(pr.sfm.b_g) + ",\n  \"reproj_rms_px\": " +
                    json_num(pr.sfm.rms_px) + ",\n  \"inlier_ratio\": " + json_num(pr.sfm.inlier_ratio) +
                    ",\n  \"scale\": " + json_num(pr.scale.s) + ",\n  \"scale_linear\": " +
                    json_num(pr.scale.linear_s) + ",\n  \"g_norm_linear\": " + json_num(pr.scale.g_norm_linear) +
                    ",\n  \"b_a\": " + jv3(pr.scale.b_a) + ",\n  \"imu_types\": {\"gyro\": " +
                    std::to_string(pr.gyro_type) + ", \"accel\": " + std::to_string(pr.accel_type) +
                    "},\n  \"scale_residual_m\": " +
                    json_num(pr.scale.residual_rms_m) + ",\n  \"path_length_m\": " + json_num(path) + ",\n  " +
                    strip_braces(pr.info_json) + ",\n  \"engine\": \"holoscan_core native (C++)\"";
    // "scale" stays the IMU estimate; scale_source says which one the outputs are in
    if (!pr.stereo_json.empty()) s += ",\n  \"stereo_scale\": " + pr.stereo_json;
    if (!pr.marker_json.empty()) s += ",\n  \"marker_scale\": " + pr.marker_json;
    s += ",\n  \"scale_source\": " + json_quote(pr.scale_source);
    if (!o.processing_json.empty()) s += ",\n  \"processing_profile\": " + o.processing_json;
    if (!flash_prep.empty()) s += ",\n  \"flash\": " + flash_prep;
    if (o.dense) {
        std::string dj;
        if (!reconstruct_dense(cap, pr, out_dir, o, &dj, out ? &out->mesh : nullptr, error, log, progress, cancel))
            return false;
        s += ",\n  \"dense\": " + dj;
        const Json d = Json::parse(dj);
        if (out) out->n_points = static_cast<size_t>(d["n_points"].num());
    }
    s += ",\n  \"stage_ms\": " + g_stage_clock.json() + ",\n  \"threads\": " + std::to_string(worker_count()) +
         ",\n  \"big_cores_pinned\": " + std::string(big_cores_only.active() ? "true" : "false");
    s += "\n}\n";
    FILE* f = std::fopen(join(out_dir, "recon.json").c_str(), "w");
    if (!f) {
        *error = "cannot write recon.json";
        return false;
    }
    std::fwrite(s.data(), 1, s.size(), f);
    std::fclose(f);
    if (out) out->summary_json = s;
    report(progress, "export", 1.0);
    return true;
}

}  // namespace holoscan_core
