// holoscan_recon: native reconstruction of a capture (same outputs as `python -m holoscan_core.cli recon`).
// usage: holoscan_recon <capture.mcap> <out_dir> [--profile rig.json] [--camera ID] [--no-dense] [--vi-outer N]
//                       [--accel uncal] [--quiet]
// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "holoscan_core/recon.hpp"

using namespace holoscan_core;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: holoscan_recon <capture.mcap> <out_dir> [--profile rig.json] [--camera ID] [--no-dense] "
                     "[--vi-outer N] [--accel uncal] [--quiet]\n");
        return 2;
    }
    ReconOptions opt;
    bool quiet = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--profile" && i + 1 < argc) {
            std::ifstream f(argv[++i], std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            std::string err;
            opt.profile = Json::parse(ss.str(), &err);
            if (!f || !err.empty()) {
                std::fprintf(stderr, "cannot read profile %s: %s\n", argv[i], err.c_str());
                return 2;
            }
        } else if (a == "--camera" && i + 1 < argc) {
            opt.camera_id = argv[++i];
        } else if (a == "--no-dense") {
            opt.dense = false;
        } else if (a == "--vi-outer" && i + 1 < argc) {
            opt.vi_outer = std::atoi(argv[++i]);
        } else if (a == "--accel" && i + 1 < argc) {
            opt.accel = argv[++i];
        } else if (a == "--quiet") {
            quiet = true;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::string last;
    ReconOutput out;
    std::string err;
    const bool ok = run_recon(
        argv[1], argv[2], opt, &out, &err,
        [&](const std::string& s) {
            if (!quiet) std::printf("%s\n", s.c_str());
        },
        [&](const std::string& stage, double) {
            if (stage != last && !quiet) std::printf("[%7.2f s] %s\n", secs(), stage.c_str());
            last = stage;
        });
    if (!ok) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::printf("done in %.2f s: %s\n", secs(), argv[2]);
    return 0;
}
