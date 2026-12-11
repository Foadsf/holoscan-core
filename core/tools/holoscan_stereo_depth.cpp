// holoscan-core: raw wide | tele stereo depths of a camera-2 stereo capture, with no reconstruction. For each chosen
// synchronous pair, every pixel of a grid in the wide half is searched along its tele epipolar line over an absolute
// depth range (stereo_point_scales), and the accepted matches are written as CSV: frame,u,v,depth_m,ncc. A check
// against an independent truth (python -m holoscan_core.stereo_depth_truth) then tells whether the stereo depths
// are metric, separately from the pose stage.
//
//   holoscan_stereo_depth scan.mcap out.csv --profile profiles/sm-n950f-stereo.json [--every 30] [--grid 8]
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "holoscan_core/recon.hpp"
#include "holoscan_core/stereo.hpp"

using namespace holoscan_core;

static int run_tool(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: holoscan_stereo_depth scan.mcap out.csv --profile P.json [--every N] [--grid PX] "
                             "[--depth LO HI]\n");
        return 2;
    }
    ReconOptions opt;
    int every = 30, grid = 8;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--profile") && i + 1 < argc) {
            std::ifstream f(argv[++i], std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            std::string err;
            opt.profile = Json::parse(ss.str(), &err);
            if (!err.empty()) {
                std::fprintf(stderr, "profile: %s\n", err.c_str());
                return 2;
            }
        } else if (!std::strcmp(argv[i], "--every") && i + 1 < argc) {
            every = std::max(1, std::atoi(argv[++i]));
        } else if (!std::strcmp(argv[i], "--grid") && i + 1 < argc) {
            grid = std::max(1, std::atoi(argv[++i]));
        } else if (!std::strcmp(argv[i], "--depth") && i + 2 < argc) {
            opt.stereo_depth_min_m = std::atof(argv[++i]);
            opt.stereo_depth_max_m = std::atof(argv[++i]);
        } else {
            std::fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    CaptureFile cap;
    std::string err, prep;
    if (!load_capture_file(argv[1], "", &cap, &err) || cap.frames.empty()) {
        std::fprintf(stderr, "%s\n", err.empty() ? "no frames" : err.c_str());
        return 1;
    }
    opt.camera_id = cap.frames[0].camera_id;
    auto log = [](const std::string& s) { std::fprintf(stderr, "%s\n", s.c_str()); };
    if (!prepare_stereo(&cap, &opt, &prep, &err, log)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (prep.empty()) {
        std::fprintf(stderr, "not a stereo capture\n");
        return 1;
    }
    StereoRig rig;
    if (!stereo_rig_from_profile(opt.profile, &rig, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::FILE* out = std::fopen(argv[2], "w");
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    std::fprintf(out, "frame,u,v,depth_m,ncc\n");
    int fi = -1, done = 0;
    long total = 0;
    for (const CaptureFrame& f : cap.frames) {
        if (f.camera_id != opt.camera_id) continue;
        ++fi;
        if (fi % every || !f.stereo_pair_ok || !f.tele) continue;
        Intrinsics K;
        if (!resolve_intrinsics(f.header, cap.device, opt.camera_id, opt.profile, &K, &err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        const int w = static_cast<int>(f.header.width), h = static_cast<int>(f.header.height);
        std::vector<V3> rays;
        std::vector<std::pair<int, int>> px;
        for (int v = 16; v < h - 16; v += grid)
            for (int u = 16; u < w - 16; u += grid) {
                double xu, yu;
                K.undistort_pixel(u, v, &xu, &yu);
                rays.push_back(V3{{(xu - K.cx) / K.fx, (yu - K.cy) / K.fy, 1.0}});
                px.emplace_back(u, v);
            }
        const GrayImage gw{f.pixels, w, h, static_cast<int>(f.header.row_stride)};
        const GrayImage gt{f.tele, w, h, static_cast<int>(f.header.row_stride)};
        const auto res = stereo_point_scales(gw, K, gt, rig, rays, opt.stereo_depth_min_m, opt.stereo_depth_max_m);
        int n = 0;
        for (size_t k = 0; k < res.size(); ++k)
            if (res[k].ok) {
                std::fprintf(out, "%d,%d,%d,%.6f,%.4f\n", fi, px[k].first, px[k].second, res[k].s, res[k].ncc);
                ++n;
            }
        total += n;
        ++done;
        std::fprintf(stderr, "frame %d: %d of %zu pixels matched\n", fi, n, res.size());
    }
    std::fclose(out);
    std::fprintf(stderr, "%d frames, %ld depths\n", done, total);
    return 0;
}

// CO-4: a bad_alloc (or any exception) from the reconstruction must print an
// error and exit 1, not terminate the process across an unguarded main.
int main(int argc, char** argv) {
    try {
        return run_tool(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "error: unknown exception\n");
        return 1;
    }
}
