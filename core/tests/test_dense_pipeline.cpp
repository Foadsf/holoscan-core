// The dense stage's speed-ups must not change its output:
//  1. undistort_image (a remap table computed once per intrinsics, rows in parallel) equals the per-pixel loop it
//     replaced, byte for byte, on a random image under a strong lens model.
//  2. reconstruct_dense with the CPU lane overlapping the sweeps writes the same mesh.ply, mesh.stl and points.ply
//     bytes as the serial schedule (HOLOSCAN_CORE_OVERLAP=0). The scene has 12 keyframes, so the consistency
//     filter's +-2 window and the lens remap are exercised; an "accelerated" sweep (the CPU sweep behind a short
//     wait, as a GPU would block) takes most maps and declines every third, which then runs on the CPU fallback.
//     The census codes the lane computes ahead (RowPoseView::census) must be census5x5 of each view.
// --digest NAME writes the overlapped run's export bytes to <dir>/dense_pipeline_NAME.bin; --compare A B requires two
// such files to be identical (ctest runs NAME under 1 and 3 workers: results may not depend on the thread count).
// --quantise16: the oracle of 1 quantises to 1/16 px instead of OpenCV's 1/32, so it must differ (negative control).
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "check.hpp"
#include "holoscan_core/recon.hpp"
#include "synth.hpp"

using namespace holoscan_core;

namespace {

constexpr int kN = 12, kW = 160, kH = 120;
constexpr double kF = 150.0, kCx = 79.5, kCy = 59.5, kDepth = 0.5, kStep = 0.025;  // 5 % baseline per frame

// undistort_image as it was before the remap table (per pixel, serial); q = sub-pixel quantisation steps per pixel
std::vector<uint8_t> undistort_reference(const Intrinsics& K, const uint8_t* img, int w, int h, int stride, double q) {
    std::vector<uint8_t> out(static_cast<size_t>(w) * h, 0);
    auto px = [&](int x, int y) -> double {
        return (x < 0 || y < 0 || x >= w || y >= h) ? 0.0 : img[static_cast<size_t>(y) * stride + x];
    };
    for (int v = 0; v < h; ++v)
        for (int u = 0; u < w; ++u) {
            double xd, yd;
            K.distort_normalized((u - K.cx) / K.fx, (v - K.cy) / K.fy, &xd, &yd);
            const double mx = std::round((xd * K.fx + K.cx) * q) / q;
            const double my = std::round((yd * K.fy + K.cy) * q) / q;
            const int x0 = static_cast<int>(std::floor(mx)), y0 = static_cast<int>(std::floor(my));
            const double ax = mx - x0, ay = my - y0;
            const double val = (1 - ay) * ((1 - ax) * px(x0, y0) + ax * px(x0 + 1, y0)) +
                               ay * ((1 - ax) * px(x0, y0 + 1) + ax * px(x0 + 1, y0 + 1));
            out[static_cast<size_t>(v) * w + u] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::round(val))));
        }
    return out;
}

struct Scene {
    std::vector<std::vector<uint8_t>> images;
    CaptureFile cap;
    PoseEstimate pr;
};

void make_scene(Scene* s) {
    std::vector<int64_t> tg;
    for (int k = 0; k <= 100; ++k) tg.push_back(static_cast<int64_t>(k) * 5000000);  // 0 .. 500 ms, no rotation
    s->pr.gyro = GyroIntegrator(tg, std::vector<V3>(tg.size(), v3(0, 0, 0)));
    s->pr.K.fx = s->pr.K.fy = kF;
    s->pr.K.cx = kCx;
    s->pr.K.cy = kCy;
    s->pr.K.dist[0] = 0.02;  // mild: the views get undistorted through the remap table
    s->pr.K.dist[1] = -0.01;
    s->pr.timing.height = kH;
    s->images.resize(kN);
    for (int i = 0; i < kN; ++i) {
        const double cx_w = (i - kN / 2) * kStep;
        std::vector<uint8_t>& img = s->images[i];
        img.assign(static_cast<size_t>(kW) * kH, 128);
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) {
                const double X = cx_w + kDepth * (x - kCx) / kF, Y = kDepth * (y - kCy) / kF;
                if (std::fabs(X) > 0.2 || std::fabs(Y) > 0.10) continue;  // textured patch on a flat background
                const double v = synth::texture(0.5 * X, 0.5 * Y);
                img[static_cast<size_t>(y) * kW + x] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, v)));
            }
        CaptureFrame f;
        f.camera_id = "0";
        f.header.width = kW;
        f.header.height = kH;
        f.header.row_stride = kW;
        f.header.payload_bytes = kW * kH;
        f.header.t_sensor_ns = 20000000 + static_cast<int64_t>(i) * 33000000;
        f.header.frame_number = i;
        f.pixels = img.data();
        s->cap.frames.push_back(f);
        s->pr.timing.t_sensor_ns.push_back(f.header.t_sensor_ns);
        s->pr.timing.exposure_s.push_back(0.0);
        s->pr.timing.skew_s.push_back(0.0);
        s->pr.anchor_ns.push_back(f.header.t_sensor_ns);
        s->pr.R_wc.push_back(eye3());
        s->pr.p_wc.push_back(v3(cx_w, 0, 0));
    }
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i) s->pr.points_w.push_back(v3(0.03 * i, 0.03 * j, kDepth));
}

void set_overlap(bool on) {
#ifdef _WIN32
    _putenv_s("HOLOSCAN_CORE_OVERLAP", on ? "1" : "0");
#else
    setenv("HOLOSCAN_CORE_OVERLAP", on ? "1" : "0", 1);
#endif
}

std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// the export bytes of one run, or "" when it failed
std::string run(const Scene& s, bool overlap, const std::filesystem::path& dir, int* accel, int* cpu, int* keyframes,
                int* census_bad) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    set_overlap(overlap);
    ReconOptions opt;
    opt.num_depths = 48;
    int calls = 0;
    *census_bad = 0;
    opt.sweep = [&calls, census_bad](const RowPoseView& r, const RowPoseView* src, int ns, const SweepParams& p,
                                      float* d) {
        for (int v = 0; v <= ns; ++v) {  // the codes handed over must be census5x5 of the view
            const RowPoseView& rv = v == 0 ? r : src[v - 1];
            std::vector<uint32_t> want(static_cast<size_t>(rv.width) * rv.height);
            census5x5(rv.image, rv.width, rv.height, rv.stride, want.data());
            if (!rv.census || !std::equal(want.begin(), want.end(), rv.census)) ++*census_bad;
        }
        if (calls++ % 3 == 2) return -1;  // declined: this map runs on the CPU fallback
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        return plane_sweep_sgm(r, src, ns, p, d);
    };
    opt.sweep_backend = "test";
    std::string json, err;
    Mesh mesh;
    if (!reconstruct_dense(s.cap, s.pr, dir.string(), opt, &json, &mesh, &err)) {
        std::printf("  reconstruct_dense failed: %s\n", err.c_str());
        return "";
    }
    const Json j = Json::parse(json);
    *accel = static_cast<int>(j["depth_maps_accel"].num());
    *cpu = static_cast<int>(j["depth_maps_cpu"].num());
    *keyframes = static_cast<int>(j["keyframes"].size());
    return read_file(dir / "mesh.ply") + read_file(dir / "mesh.stl") + read_file(dir / "points.ply");
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path base = argc > 1 && argv[1][0] != '-' ? argv[1] : ".";
    std::string digest;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--compare" && i + 2 < argc) {
            const std::string x = read_file(base / ("dense_pipeline_" + std::string(argv[i + 1]) + ".bin"));
            const std::string y = read_file(base / ("dense_pipeline_" + std::string(argv[i + 2]) + ".bin"));
            std::printf("  %s vs %s: %zu / %zu bytes, %s\n", argv[i + 1], argv[i + 2], x.size(), y.size(),
                        !x.empty() && x == y ? "identical" : "DIFFERENT (or missing)");
            CHECK(!x.empty() && x == y);
            return check::finish("test_dense_pipeline --compare");
        }
        if (a == "--digest" && i + 1 < argc) digest = argv[i + 1];
    }
    const bool q16 = check::has_flag(argc, argv, "--quantise16");

    // 1. remap table vs per-pixel loop, under a strong lens model with tangential terms
    {
        const int w = 331, h = 197, stride = 340;  // odd sizes and a padded stride
        Intrinsics K;
        K.fx = 260.0;
        K.fy = 258.5;
        K.cx = 166.3;
        K.cy = 97.8;
        const double dist[5] = {0.151, -0.391, 0.0006, 0.0003, 0.05};
        std::copy(dist, dist + 5, K.dist);
        std::vector<uint8_t> img(static_cast<size_t>(stride) * h);
        uint64_t st = 99;
        for (auto& p : img) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            p = static_cast<uint8_t>(st & 0xff);
        }
        const std::vector<uint8_t> got = undistort_image(K, img.data(), w, h, stride);
        const std::vector<uint8_t> again = undistort_image(K, img.data(), w, h, stride);  // from the cached table
        const std::vector<uint8_t> want = undistort_reference(K, img.data(), w, h, stride, q16 ? 16.0 : 32.0);
        size_t differ = 0;
        for (size_t k = 0; k < want.size(); ++k) differ += got[k] != want[k];
        std::printf("  undistort: %zu of %zu pixels differ from the per-pixel loop%s\n", differ, want.size(),
                    q16 ? " (oracle at 1/16 px)" : "");
        CHECK(differ == 0);
        CHECK(again == got);
    }

    // 2. overlapped vs serial schedule
    Scene s;
    make_scene(&s);
    int acc_o = 0, cpu_o = 0, kf_o = 0, bad_o = 0, acc_s = 0, cpu_s = 0, kf_s = 0, bad_s = 0;
    // per-invocation directories: ctest -j runs the 1- and 3-worker cases at the same time
    const std::string tag = digest.empty() ? (q16 ? "q16" : "plain") : digest;
    const std::string over = run(s, true, base / ("dense_pipeline_" + tag + "_overlap"), &acc_o, &cpu_o, &kf_o, &bad_o);
    const std::string ser = run(s, false, base / ("dense_pipeline_" + tag + "_serial"), &acc_s, &cpu_s, &kf_s, &bad_s);
    std::printf("  census handed to the sweep: %d / %d views wrong or missing (overlapped / serial)\n", bad_o, bad_s);
    CHECK(bad_o == 0 && bad_s == 0);
    std::printf("  overlapped: %zu bytes, %d keyframes (%d accelerated, %d CPU); serial: %zu bytes; %s\n",
                over.size(), kf_o, acc_o, cpu_o, ser.size(), !over.empty() && over == ser ? "identical" : "DIFFERENT");
    CHECK(!over.empty());
    CHECK(kf_o >= 8);              // enough keyframes for the +-2 window to slide
    CHECK(acc_o > 0 && cpu_o > 0);  // both sweep paths ran
    CHECK(over == ser);
    // 3. deferred exports: mesh.stl and points.step made later from mesh.ply / points.ply are the eager bytes
    {
        const std::filesystem::path eager = base / ("dense_pipeline_" + tag + "_overlap");
        const std::filesystem::path later = base / ("dense_pipeline_" + tag + "_deferred");
        std::error_code ec;
        std::filesystem::remove_all(later, ec);
        std::filesystem::create_directories(later, ec);
        for (const char* n : {"mesh.ply", "points.ply"})
            std::filesystem::copy_file(eager / n, later / n, std::filesystem::copy_options::overwrite_existing, ec);
        std::string e1, e2, e3;
        const bool ok_stl = write_deferred_export(later.string(), "stl", &e1);
        const bool ok_step = write_deferred_export(later.string(), "step", &e2);
        const bool bad_kind = write_deferred_export(later.string(), "obj", &e3);
        const std::string a = read_file(eager / "mesh.stl"), b = read_file(later / "mesh.stl");
        const std::string c = read_file(eager / "points.step"), d = read_file(later / "points.step");
        std::printf("  deferred exports: mesh.stl %zu / %zu bytes %s, points.step %zu / %zu bytes %s%s%s\n", a.size(),
                    b.size(), !a.empty() && a == b ? "identical" : "DIFFERENT", c.size(), d.size(),
                    !c.empty() && c == d ? "identical" : "DIFFERENT", e1.empty() ? "" : (" " + e1).c_str(),
                    e2.empty() ? "" : (" " + e2).c_str());
        CHECK(ok_stl && ok_step && !bad_kind);
        CHECK(!a.empty() && a == b);
        CHECK(!c.empty() && c == d);
        CHECK(!std::filesystem::exists(later / "mesh.stl.part") && !std::filesystem::exists(later / "points.step.part"));
    }
    if (!digest.empty() && !over.empty()) {
        std::ofstream f(base / ("dense_pipeline_" + digest + ".bin"), std::ios::binary);
        f.write(over.data(), static_cast<std::streamsize>(over.size()));
    }
    return check::finish("test_dense_pipeline");
}
