// Regression tests for the holoscan-core bug hunt (CO-1..CO-22, AN-4b).
// Each CHECK names the bug it covers. Run under ASan/UBSan with a timeout:
// CO-1 and CO-15 are hangs on the unfixed code, never run them unbounded.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

#include "check.hpp"
#include "holoscan_core/capture.hpp"
#include "holoscan_core/capture_reader.hpp"
#include "holoscan_core/colour.hpp"
#include "holoscan_core/dense.hpp"
#include "holoscan_core/json.hpp"
#include "holoscan_core/marker.hpp"
#include "holoscan_core/mcap_writer.hpp"
#include "holoscan_core/pose.hpp"
#include "holoscan_core/recon.hpp"
#include "holoscan_core/stereo.hpp"
#include "holoscan_core/track_merge.hpp"

using namespace holoscan_core;

namespace {

template <typename T>
void put(std::vector<uint8_t>& b, size_t off, T v) {
    std::memcpy(&b[off], &v, sizeof v);
}
void put_bytes(std::vector<uint8_t>& b, size_t off, const void* p, size_t n) {
    std::memcpy(&b[off], p, n);
}
bool write_file(const std::string& path, const std::vector<uint8_t>& b) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    return !!f;
}
std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// A valid capture with one 16x8 frame, written by the writer under test.
std::string write_sample(const std::string& dir) {
    const std::string path = dir + "/bughunt.mcap";
    CaptureWriter w;
    CHECK(w.open(path, "holoscan-core-test", "{\"model\":\"test\"}", "{\"cameras\":[]}", 1000, {{"run_id", "t1"}}));
    std::vector<uint8_t> px(16 * 8, 128);
    FrameHeaderV1 h;
    h.t_sensor_ns = 5000000;
    h.exposure_ns = 8000000;
    h.width = 16;
    h.height = 8;
    h.row_stride = 16;
    h.payload_bytes = 16 * 8;
    CHECK(w.write_frame("0", h, px.data(), h.t_sensor_ns + 1000));
    CHECK(w.close("{\"frames\":1}", 999999999));
    return path;
}

RowPoseView dummy_view(int w, int h, std::vector<double>* R, std::vector<double>* C) {
    R->assign(static_cast<size_t>(std::max(h, 0)) * 9, 0.0);
    C->assign(static_cast<size_t>(std::max(h, 0)) * 3, 0.0);
    for (int y = 0; y < h; ++y) {
        (*R)[9 * y + 0] = 1;
        (*R)[9 * y + 4] = 1;
        (*R)[9 * y + 8] = 1;
    }
    RowPoseView v;
    v.width = w;
    v.height = h;
    v.fx = 100;
    v.fy = 100;
    v.cx = w / 2.0;
    v.cy = h / 2.0;
    v.R = R->data();
    v.C = C->data();
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    // BUGHUNT_ONLY=co13 runs just that section (used to verify each test
    // fails on pristine HEAD even when an earlier section crashes there).
    const char* only = std::getenv("BUGHUNT_ONLY");
    auto run = [&](const char* name) { return !only || std::strcmp(only, name) == 0; };

    if (run("co-1")) {  // CO-1: crafted 54-byte MCAP, record len = 2^64 - 9 (0xFFFFFFFFFFFFFFF7).
        // On the unfixed code the record loop wraps and hangs, growing the frame
        // vector until the OOM killer intervenes. Must return false, fast.
        std::vector<uint8_t> b(54, 0);
        const uint8_t magic[8] = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};
        put_bytes(b, 0, magic, 8);
        b[8] = 0x01;  // header record
        put<uint64_t>(b, 9, 0xFFFFFFFFFFFFFFF7ull);
        put_bytes(b, 17, "\x02", 1);  // footer opcode at foot = 54-8-29
        put<uint64_t>(b, 18, 20);
        put_bytes(b, 46, magic, 8);
        CHECK(write_file(dir + "/co1.mcap", b));
        CaptureFile cf;
        std::string err;
        CHECK(!load_capture_file(dir + "/co1.mcap", "", &cf, &err));
        // A record length just past the end of the file must also fail, not loop.
        put<uint64_t>(b, 9, 1000);
        CHECK(write_file(dir + "/co1b.mcap", b));
        CaptureFile cf2;
        CHECK(!load_capture_file(dir + "/co1b.mcap", "", &cf2, &err));
    }

    if (run("co-2")) {  // CO-2: a frame with row_stride < width must not load.
        const std::string path = write_sample(dir);
        std::vector<uint8_t> b = read_file(path);
        // Find the frame header magic "S3DF" and patch row_stride (offset 88) to 15.
        bool patched = false;
        for (size_t i = 0; i + 4 <= b.size(); ++i) {
            if (b[i] == 'S' && b[i + 1] == '3' && b[i + 2] == 'D' && b[i + 3] == 'F') {
                put<uint32_t>(b, i + 88, 15);
                patched = true;
                break;
            }
        }
        CHECK(patched);
        CHECK(write_file(dir + "/co2.mcap", b));
        CaptureFile cf;
        std::string err;
        CHECK(!load_capture_file(dir + "/co2.mcap", "", &cf, &err));
    }

    if (run("co-3")) {  // CO-3: inflated payload_bytes / null pixels must fail without an OOB read.
        CaptureWriter w;
        CHECK(w.open(dir + "/co3.mcap", "holoscan-core-test", "{}", "{}", 1000, {{"run_id", "t1"}}));
        std::vector<uint8_t> px(128, 0);
        FrameHeaderV1 h;
        h.width = 16;
        h.height = 8;
        h.row_stride = 16;
        h.payload_bytes = 10000;  // the buffer only holds 128 bytes
        CHECK(!w.write_frame("0", h, px.data(), 1000));
        h.payload_bytes = 128;
        CHECK(!w.write_frame("0", h, nullptr, 1000));
        CHECK(w.write_frame("0", h, px.data(), 1000));  // the exact size still works
        CHECK(w.close("{}", 1000));
    }

    if (run("co-5")) {  // CO-5: duplicate gyro timestamps must give a finite blur, not NaN.
        GyroIntegrator g({0, 1000000, 1000000, 2000000, 3000000}, std::vector<V3>(5, V3{{0.1, 0, 0}}));
        const std::vector<double> blur = frame_blur_px(g, {1500000}, {0.008}, 1000.0, 0.0, V3{}, 5);
        CHECK(blur.size() == 1 && std::isfinite(blur[0]));
        GyroIntegrator empty;
        CHECK(frame_blur_px(empty, {1000000}, {0.008}, 1000.0, 0.0, V3{}, 5) ==
              std::vector<double>{0.0});
        GyroIntegrator one({0}, std::vector<V3>(1, V3{{0.1, 0, 0}}));
        const std::vector<double> b1 = frame_blur_px(one, {0}, {0.008}, 1000.0, 0.0, V3{}, 1);
        CHECK(b1.size() == 1 && std::isfinite(b1[0]));  // samples == 1 used to divide by 0
    }

    if (run("co-6")) {  // CO-6: negative dims / huge num_depths must return cleanly, not memset/crash.
        std::vector<uint8_t> img(16 * 16, 128);
        std::vector<uint32_t> cen(16 * 16, 0);
        census5x5(img.data(), -5, 16, 16, cen.data());
        census5x5(img.data(), 16, -5, 16, cen.data());
        census5x5(nullptr, 16, 16, 16, cen.data());
        std::vector<double> R, C;
        RowPoseView ref = dummy_view(16, 16, &R, &C);
        ref.image = img.data();
        ref.stride = 16;
        std::vector<float> depth(16 * 16, 0);
        SweepParams p;
        p.num_depths = 1000;  // above the 256 cap shared with the Vulkan backend
        CHECK(plane_sweep_sgm(ref, &ref, 1, p, depth.data()) == 0);
        p.num_depths = 64;
        ref.width = -5;
        CHECK(plane_sweep_sgm(ref, &ref, 1, p, depth.data()) == 0);
        ref.width = 16;
        CHECK(plane_sweep_sgm(ref, &ref, 1, p, nullptr) == 0);
        CHECK(depth_coarse_to_fine(ref, &ref, -2, p, CoarseToFineParams(), SweepFn(), depth.data(), nullptr,
                                   nullptr) == 0);
    }

    if (run("co-7")) {  // CO-7: a PLY whose counts exceed the file must fail cleanly, not overflow.
        std::ofstream f(dir + "/co7.ply", std::ios::binary);
        f << "ply\nformat binary_little_endian 1.0\nelement vertex 18446744073709551615\n"
             "property float x\nproperty float y\nproperty float z\nelement face 0\n"
             "property list uchar int vertex_indices\nend_header\n";
        f.close();
        Mesh m;
        std::string err;
        CHECK(!read_ply_mesh((dir + "/co7.ply").c_str(), &m, &err));
        std::ofstream f2(dir + "/co7b.ply", std::ios::binary);
        f2 << "ply\nformat binary_little_endian 1.0\nelement vertex 1000000\n"
              "property float x\nproperty float y\nproperty float z\nelement face 0\n"
              "property list uchar int vertex_indices\nend_header\n";
        f2.close();
        CHECK(!read_ply_mesh((dir + "/co7b.ply").c_str(), &m, &err));
    }

    if (run("co-8")) {  // CO-8: exporters must reject a mesh with out-of-range face indices.
        Mesh bad;
        bad.vertices = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        bad.faces = {0, 1, 5};  // 5 is past the 3 vertices
        CHECK(!write_glb(dir + "/co8.glb", bad));
        CHECK(!write_stl(dir + "/co8.stl", bad));
        bad.faces = {0, 1, -1};
        CHECK(!write_glb(dir + "/co8.glb", bad));
        CHECK(!write_stl(dir + "/co8.stl", bad));
        Mesh good;
        good.vertices = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        good.faces = {0, 1, 2};
        CHECK(write_glb(dir + "/co8g.glb", good));
        CHECK(write_stl(dir + "/co8g.stl", good));
        // write_tum with mismatched vector sizes must fail, not read OOB.
        CHECK(!write_tum(dir + "/co8.tum", {0, 1}, {eye3()}, {V3{{0, 0, 0}}}));
        // A zero rotation matrix must not produce NaN quaternions.
        CHECK(write_tum(dir + "/co8z.tum", {0}, {zero3()}, {V3{{0, 0, 0}}}));
        const std::vector<uint8_t> tum = read_file(dir + "/co8z.tum");
        const std::string ts(tum.begin(), tum.end());
        CHECK(ts.find("nan") == std::string::npos && ts.find("inf") == std::string::npos);
    }

    if (run("co-9")) {  // CO-9: an uncoloured GLB and an empty PLY must not call fwrite(null, ..., 0).
        Mesh m;
        m.vertices = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        m.faces = {0, 1, 2};  // no colours: the colour chunk is empty
        CHECK(write_glb(dir + "/co9.glb", m));
        CHECK(write_ply_points((dir + "/co9.ply").c_str(), nullptr, 0, nullptr));
        Mesh empty;
        CHECK(write_ply_mesh((dir + "/co9m.ply").c_str(), empty));
    }

    if (run("co-10")) {  // CO-10: 0/1-sample gyro streams and empty interp3 input must not read OOB.
        GyroIntegrator empty;
        CHECK(empty.rotation_s(0.0)[0] == 1.0 && empty.rotation_s(0.0)[4] == 1.0);
        GyroIntegrator one({1000000}, std::vector<V3>(1, V3{{0.1, 0, 0}}));
        CHECK(one.rotation_s(0.0)[0] == 1.0);
        CHECK(interp3({}, {}, 0.0) == V3{});
        // Mismatched w/t_ns sizes: the constructor truncates instead of reading past.
        GyroIntegrator mismatched({0, 1000000, 2000000}, std::vector<V3>(1, V3{{0.1, 0, 0}}));
        CHECK(mismatched.rotation_s(0.0)[0] == 1.0);
        // FrameTiming with height 1 must not divide by (height - 1).
        FrameTiming tm;
        tm.t_sensor_ns = {1000000};
        tm.exposure_s = {0.008};
        tm.skew_s = {0.001};
        tm.height = 1;
        CHECK(std::isfinite(tm.row_time(empty, 0, 0.0, 0.0)));
        CHECK(tm.anchor(empty, 5, 0.0) == 0.0);  // out-of-range frame index
    }

    if (run("co-11")) {  // CO-11: degenerate scale inputs must not allocate ~2^64 entries or NaN.
        ScaleResult r0 = estimate_scale({}, {}, GyroIntegrator(), {}, {}, V3{}, nullptr);
        CHECK(std::isfinite(r0.s));
        std::vector<V3> P = {V3{{0, 0, 0}}, V3{{1, 0, 0}}};
        ScaleResult r1 = estimate_scale(P, {2000000, 1000000}, GyroIntegrator(), {}, {}, V3{}, nullptr);
        CHECK(std::isfinite(r1.s));  // non-monotonic anchors
        CHECK(gravity_alignment(V3{{0, 0, 0}}) == eye3());  // zero gravity
        FrameTiming tm;  // no frames -> empty anchors -> invalid IntraFrameMotion
        IntraFrameMotion intra(1.0, {}, V3{}, V3{}, tm, GyroIntegrator(), {}, {}, V3{}, 0.0);
        CHECK(!intra.valid());
        CHECK(intra.metric(0, 0, 0.0) == V3{});
    }

    if (run("co-12")) {  // CO-12: zero intrinsics must not reach an unchecked float->int cast.
        // dist[0] != 0 so has_distortion() is true and undistort_map actually
        // runs: with fx == 0 the map math divides by zero and the floor() cast
        // of NaN is UB (UBSan float-cast-overflow fires on the unfixed code).
        Intrinsics K;
        K.fx = 0;
        K.fy = 0;
        K.dist[0] = 0.1;
        std::vector<uint8_t> img(16 * 16, 128);
        const std::vector<uint8_t> out = undistort_image(K, img.data(), 16, 16, 16);
        CHECK(out.size() == 16 * 16);
        CHECK(out == img);  // the fix returns the identity map for bad intrinsics
    }

    if (run("co-13")) {  // CO-13: voxel_size <= 0 integrates/carves nothing; far voxels must not alias.
        TsdfVolume bad(0, 0.1);
        std::vector<double> R, C;
        RowPoseView v = dummy_view(16, 16, &R, &C);
        std::vector<uint8_t> img(16 * 16, 128);
        v.image = img.data();
        v.stride = 16;
        std::vector<float> depth(16 * 16, 1.0f);
        bad.integrate(v, depth.data(), 1, 2.0f);
        CHECK(bad.block_count() == 0);
        CHECK(bad.carve(v, depth.data(), 1, 2.0f, 1.0f) == 0);
        TsdfVolume vol(0.01, 0.04);
        // Camera centre 3e7 m away: voxel coords ~3e9, far past +/-2^20.
        for (size_t y = 0; y < 16; ++y) C[3 * y] = 3e7;
        vol.integrate(v, depth.data(), 1, 2.0f);
        CHECK(vol.block_count() == 0);  // out-of-range voxels are skipped, not aliased
    }

    if (run("co-14")) {  // CO-14/CO-16: solver entry points must reject inconsistent tracks.
        Tracks tr;
        tr.frame = {0, 5};  // frame 5 does not exist in a 2-frame timing
        tr.track = {0, 0};
        tr.u = {10, 20};
        tr.v = {10, 20};
        tr.n_tracks = 1;
        FrameTiming tm;
        tm.t_sensor_ns = {0, 33000000};
        tm.exposure_s = {0.008, 0.008};
        tm.skew_s = {0.001, 0.001};
        tm.height = 8;
        Intrinsics K;
        K.fx = 100;
        K.fy = 100;
        GyroIntegrator g({0, 33000000}, std::vector<V3>(2, V3{{0, 0, 0}}));
        CHECK(pose_keyframes(tr, K, g, tm, 0.0).empty());
        SfmResult ba = bundle_adjust(K, g, tm, tr, {}, {}, 0.0);
        CHECK(ba.positions.empty());
        CHECK(!linear_init(K, g, tm, tr, 0.0, nullptr, nullptr, nullptr));
        std::vector<GrayImage> imgs;
        std::vector<M3> Rcw;
        CHECK(merge_tracks_long_range(imgs, tr, K, Rcw, TrackMergeParams(), nullptr, nullptr, nullptr).size() ==
              tr.size());
        // n == 0 frames: bundle_adjust must not read P0[-1].
        SfmResult ba0 = bundle_adjust(K, g, FrameTiming(), Tracks(), {}, {}, 0.0);
        CHECK(ba0.positions.empty());
    }

    if (run("co-15")) {  // CO-15: 1-px and 0-px images through box_blur must return (no hang).
        std::vector<float> in(5, 1.0f), out(5, 0.0f);
        box_blur(in.data(), 1, 5, 3, out.data());
        CHECK(out[0] == 1.0f);
        box_blur(in.data(), 5, 1, 3, out.data());
        CHECK(out[0] == 1.0f);
        std::vector<float> empty_in, empty_out;
        box_blur(empty_in.data(), 0, 0, 3, empty_out.data());
    }

    if (run("co-17")) {  // CO-17: stereo scale range and dense-dump dimensions are validated.
        GrayImage wide{nullptr, 16, 16, 16}, tele{nullptr, 16, 16, 16};
        Intrinsics Kw;
        Kw.fx = 100;
        Kw.fy = 100;
        StereoRig rig;
        CHECK(stereo_point_scales(wide, Kw, tele, rig, {V3{{0, 0, 1}}}, 0.0, 1.0, 2, 0.5).empty());
        CHECK(stereo_point_scales(wide, Kw, tele, rig, {V3{{0, 0, 1}}}, 1.0, 0.5, 2, 0.5).empty());
        // A dump whose index.json declares a negative width must fail, not bad_alloc.
        std::ofstream idx(dir + "/dump/index.json");
        idx.close();
        std::filesystem::create_directories(dir + "/dump");
        std::ofstream idx2(dir + "/dump/index.json");
        idx2 << "{\"refs\": [{\"frame\": 0, \"depth_min\": 0.1, \"depth_max\": 1.0, \"sources\": []}], "
                "\"width\": -5, \"height\": 10, \"fx\": 100, \"fy\": 100, \"cx\": 8, \"cy\": 5}";
        idx2.close();
        DensePlan plan;
        DenseViewFn view_of;
        ReconOptions opt;
        std::string err;
        CHECK(!load_dense_dump(dir + "/dump", opt, &plan, &view_of, &err));
    }

    if (run("co-18")) {  // CO-18: trailing garbage and unpaired surrogates must fail the parse.
        std::string err;
        Json j = Json::parse("{\"a\": 1} garbage", &err);
        CHECK(j.is_null() && !err.empty());
        Json j2 = Json::parse("\"\\uD800\"", &err);
        CHECK(j2.is_null() && !err.empty());
        Json j3 = Json::parse("\"\\uDC00\"", &err);
        CHECK(j3.is_null() && !err.empty());
        Json j4 = Json::parse("{\"a\": [1, 2]}", &err);
        CHECK(!j4.is_null() && err.empty() && j4["a"].size() == 2);
        Json j5 = Json::parse("\"\\uD83D\\uDE00\"", &err);  // a valid paired surrogate
        CHECK(!j5.is_null() && err.empty());
    }

    if (run("co-19")) {  // CO-19: zero-height views must not clamp a row to -1.
        std::vector<double> R, C;
        RowPoseView v = dummy_view(10, 0, &R, &C);
        double u, vr;
        double X[3] = {0, 0, 0};
        CHECK(!project_rs(v, X, 0, &u, &vr));
        backproject_rs(v, 5, 0, 1.0, X);
        CHECK(X[0] == 0 && X[1] == 0 && X[2] == 0);
    }

    if (run("co-20")) {  // CO-20: integral image is uint64_t; a large image must not wrap it.
        // 4200x4200: w*h*255 = 4.5e9 > 2^32, so a uint32_t integral image wraps.
        const int W = 4200, H = 4200;
        std::vector<uint8_t> img(static_cast<size_t>(W) * H, 255);
        for (int y = 2000; y < 2300; ++y)
            for (int x = 2000; x < 2300; ++x) img[static_cast<size_t>(y) * W + x] = 0;
        const std::vector<MarkerDetection> det = detect_markers(img.data(), W, H, W, MarkerDict::k4x4_50, 16.0);
        CHECK(det.empty());  // a plain black square is not a marker; must not crash/spurious-detect
    }

    if (run("co-22")) {  // CO-22: ByteBuilder records oversize strings instead of truncating silently.
        ByteBuilder b;
        b.str("hello");
        CHECK(b.buf.size() == 4 + 5);  // the >4 GiB failure flag is in the fixed header only
        // The >4 GiB path cannot be exercised without a 4 GiB string; the id cap
        // is exercised by the writer returning 0 past 65535 schemas in code review.
        // (Documented in the report; no allocation-heavy test is run here.)
    }

    if (run("an4b")) {  // AN-4(b): concurrent deferred exports from one directory must all succeed
        // (each uses a unique .part.<pid>.<counter> temp name).
        Mesh m;
        m.vertices = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        m.faces = {0, 1, 2};
        std::filesystem::create_directories(dir + "/deferred");
        CHECK(write_ply_mesh((dir + "/deferred/mesh.ply").c_str(), m));
        std::vector<int> results(4, 0);
        std::vector<std::thread> pool;
        for (int t = 0; t < 4; ++t)
            pool.emplace_back([&, t] {
                std::string err;
                results[t] = write_deferred_export(dir + "/deferred", "stl", &err) ? 1 : 0;
            });
        for (auto& th : pool) th.join();
        CHECK(results[0] && results[1] && results[2] && results[3]);
        CHECK(std::filesystem::exists(dir + "/deferred/mesh.stl"));
    }

    return check::finish("test_bughunt");
}
