// holoscan_recon: native reconstruction of a capture (same outputs as `python -m holoscan_core.cli recon`).
// usage: holoscan_recon <capture.mcap> <out_dir> [--profile rig.json] [--camera ID] [--no-dense] [--vi-outer N]
//                       [--readout auto|fixed|free|off] [--readout-sigma REL] [--focus-breathing off|thin_lens] [--long-tracks|--no-long-tracks] [--accel uncal] [--gpu | --gpu-only] [--marker DICT [--marker-size-mm MM]
//                       [--marker-ids 0,3] [--marker-report-only]] [--quiet]
// --marker 4x4_50 takes the metric scale from the printed docs/scale-marker-60mm.svg (any id unless --marker-ids);
// --marker-report-only keeps the IMU scale and reports the marker/IMU ratio.
// A wide | tele stereo capture (camera 2 with the stereo shim) needs a stereo profile (profiles/sm-n950f-stereo.json):
// it is reconstructed on the wide half, and tele matches of tracked features in slowly turning pairs enter the
// VI-BA as tele observations, which fix its scale (--no-stereo-ba: scale the IMU result by the median stereo
// factor instead); --stereo off skips stereo, --stereo-report-only keeps the IMU scale and reports the ratio.
// --gpu runs the plane sweep on the Vulkan backend (CPU fallback per keyframe); --gpu-only fails without Vulkan.
// --dense-debug DIR writes every keyframe's image, row poses and per-stage depth maps to DIR. With --dense-from, the
// first argument is such a DIR instead of a capture: the dense stage is replayed from it (no pose stage) into out_dir.
// --defer-exports leaves mesh.stl and points.step out (as the app does); `holoscan_recon --write-deferred <recon_dir>
// stl|step` writes one of them later from mesh.ply / points.ply (the same bytes).
// --device-profile applies the processing profile of this machine (CAP-22: MemTotal / MemAvailable from
// /proc/meminfo), as the app does with the phone's RAM.
// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "holoscan_core/recon.hpp"
#ifdef HOLOSCAN_CORE_HAS_VK
#include <memory>

#include "vk_sweep.hpp"
#endif

using namespace holoscan_core;

static int run_tool(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--write-deferred") == 0) {
        std::string err;
        if (write_deferred_export(argv[2], argv[3], &err)) return 0;
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: holoscan_recon <capture.mcap> <out_dir> [--profile rig.json] [--camera ID] [--no-dense] "
                     "[--all-frames] [--no-pose-check] [--vi-outer N] [--readout auto|fixed|free|off] [--readout-sigma REL] [--focus-breathing off|thin_lens] [--long-tracks|--no-long-tracks] "
                     "[--accel uncal] [--gpu | --gpu-only] [--marker 4x4_50|5x5_100] "
                     "[--marker-size-mm 60] [--marker-ids 0,3] [--marker-report-only] [--stereo auto|off] "
                     "[--stereo-report-only] [--no-stereo-ba] [--stereo-ba-rate RAD_S] [--stereo-frames N] "
                     "[--dense-debug DIR] [--dense-from] [--defer-exports] [--device-profile] [--quiet]\n"
                     "       holoscan_recon --write-deferred <recon_dir> stl|step\n");
        return 2;
    }
    ReconOptions opt;
    bool quiet = false, dense_from = false, device_profile = false;
    int gpu = 0;  // 1 --gpu, 2 --gpu-only
    double vk_gpu_ms = 0, vk_host_ms = 0;  // summed over the Vulkan sweeps: submit-to-fence, census + packing + readback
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
        } else if (a == "--all-frames") {  // adjust every frame (no keyframes): the pre-keyframe behaviour, slow
            opt.pose_keyframes = false;
        } else if (a == "--no-pose-check") {  // keep a pose estimate that fails the sanity check (to inspect it)
            opt.pose_check = false;
        } else if (a == "--kf-parallax" && i + 1 < argc) {
            opt.keyframes.parallax_px = std::atof(argv[++i]);
        } else if (a == "--kf-gap" && i + 1 < argc) {
            opt.keyframes.max_gap_s = std::atof(argv[++i]);
        } else if (a == "--vi-outer" && i + 1 < argc) {
            opt.vi_outer = std::atoi(argv[++i]);
        } else if (a == "--readout" && i + 1 < argc) {
            opt.readout = argv[++i];
            if (opt.readout != "auto" && opt.readout != "fixed" && opt.readout != "free" && opt.readout != "off") {
                std::fprintf(stderr, "--readout: auto, fixed, free or off\n");
                return 2;
            }
        } else if (a == "--readout-sigma" && i + 1 < argc) {
            opt.readout_prior_sigma = std::atof(argv[++i]);
            if (!(opt.readout_prior_sigma > 0)) {
                std::fprintf(stderr, "--readout-sigma: a positive relative sigma\n");
                return 2;
            }
        } else if (a == "--long-tracks") {
            opt.long_tracks = true;
        } else if (a == "--no-long-tracks") {
            opt.long_tracks = false;
        } else if (a == "--focus-breathing" && i + 1 < argc) {
            opt.focus_breathing = argv[++i];
            if (opt.focus_breathing != "off" && opt.focus_breathing != "thin_lens") {
                std::fprintf(stderr, "--focus-breathing: off or thin_lens\n");
                return 2;
            }
        } else if (a == "--accel" && i + 1 < argc) {
            opt.accel = argv[++i];
        } else if (a == "--gpu" || a == "--gpu-only") {
            gpu = a == "--gpu" ? 1 : 2;
        } else if (a == "--marker" && i + 1 < argc) {
            opt.marker_dict = argv[++i];
        } else if (a == "--marker-size-mm" && i + 1 < argc) {
            opt.marker_size_m = std::atof(argv[++i]) / 1000.0;
        } else if (a == "--marker-ids" && i + 1 < argc) {
            std::stringstream ids(argv[++i]);
            for (std::string tok; std::getline(ids, tok, ',');) opt.marker_ids.push_back(std::atoi(tok.c_str()));
        } else if (a == "--marker-report-only") {
            opt.marker_apply = false;
        } else if (a == "--stereo" && i + 1 < argc) {
            opt.stereo = argv[++i];
        } else if (a == "--stereo-report-only") {
            opt.stereo_apply = false;
            opt.stereo_ba = false;
        } else if (a == "--no-stereo-ba") {
            opt.stereo_ba = false;
        } else if (a == "--stereo-frames" && i + 1 < argc) {
            opt.stereo_max_frames = std::atoi(argv[++i]);
        } else if (a == "--stereo-ba-rate" && i + 1 < argc) {
            opt.stereo_ba_max_rate_rad_s = std::atof(argv[++i]);
        } else if (a == "--dense-debug" && i + 1 < argc) {
            opt.dense_debug_dir = argv[++i];
        } else if (a == "--dense-from") {
            dense_from = true;
        } else if (a == "--dense-levels" && i + 1 < argc) {
            opt.dense_levels = std::atoi(argv[++i]);
        } else if (a == "--no-visibility") {
            opt.dense_visibility = false;
        } else if (a == "--dense-sources" && i + 1 < argc) {
            opt.dense_sources = argv[++i];
        } else if (a == "--inv-tol-labels" && i + 1 < argc) {
            opt.dense_inv_tol_labels = std::atof(argv[++i]);
        } else if (a == "--carve" && i + 1 < argc) {
            opt.dense_carve_weight = std::atof(argv[++i]);
        } else if (a == "--num-depths" && i + 1 < argc) {
            opt.num_depths = std::atoi(argv[++i]);
        } else if (a == "--trunc-labels" && i + 1 < argc) {
            opt.dense_trunc_labels = std::atof(argv[++i]);
        } else if (a == "--speckle-px" && i + 1 < argc) {
            opt.dense_speckle_px = std::atoi(argv[++i]);
        } else if (a == "--device-profile") {
            device_profile = true;
        } else if (a == "--defer-exports") {
            opt.defer_exports = true;
        } else if (a == "--quiet") {
            quiet = true;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    // CO-17: the CLI passed --num-depths / --vi-outer / --marker-size-mm /
    // --dense-levels / --kf-parallax through atoi/atof with no range check.
    if (opt.num_depths < 3 || opt.num_depths > 256) {
        std::fprintf(stderr, "--num-depths must be 3..256\n");
        return 2;
    }
    if (opt.vi_outer < 0) {
        std::fprintf(stderr, "--vi-outer must be >= 0\n");
        return 2;
    }
    if (opt.marker_size_m <= 0 || !std::isfinite(opt.marker_size_m)) {
        std::fprintf(stderr, "--marker-size-mm must be > 0\n");
        return 2;
    }
    if (opt.dense_levels < 1 || opt.dense_levels > 4) {
        std::fprintf(stderr, "--dense-levels must be 1..4\n");
        return 2;
    }
    if (opt.keyframes.parallax_px < 0 || !std::isfinite(opt.keyframes.parallax_px)) {
        std::fprintf(stderr, "--kf-parallax must be >= 0\n");
        return 2;
    }
    if (device_profile) {
        double total_kb = 0, avail_kb = 0;
        std::ifstream mi("/proc/meminfo");
        for (std::string key; mi >> key;) {
            double v = 0;
            mi >> v;
            if (key == "MemTotal:") total_kb = v;
            if (key == "MemAvailable:") avail_kb = v;
            mi.ignore(256, '\n');
        }
        const ProcessingProfile pp = apply_processing_profile(&opt, total_kb / 1024.0, avail_kb / 1024.0);
        if (!quiet) std::printf("processing profile: %s\n", pp.json().c_str());
    }
#ifdef HOLOSCAN_CORE_HAS_VK
    std::unique_ptr<VkSweep> vk;
    if (gpu) {
        std::string verr;
        vk = VkSweep::create(&verr);
        if (vk) {
            opt.sweep_backend = "vulkan:" + vk->device_name();
            opt.sweep = [&vk, quiet, &vk_gpu_ms, &vk_host_ms](const RowPoseView& r, const RowPoseView* s, int ns,
                                                              const SweepParams& sp, float* d) {
                std::string e;
                const int n = vk->run(r, s, ns, sp, d, &e);
                if (n < 0 && !quiet) std::printf("vulkan sweep fell back to the CPU: %s\n", e.c_str());
                if (n >= 0) {
                    vk_gpu_ms += vk->last_gpu_ms();
                    vk_host_ms += vk->last_host_ms();
                }
                return n;
            };
            if (!quiet) std::printf("depth backend: %s\n", opt.sweep_backend.c_str());
        } else {
            std::fprintf(stderr, "no usable Vulkan device: %s\n", verr.c_str());
            if (gpu == 2) return 1;
        }
    }
#else
    if (gpu) {
        std::fprintf(stderr, "this build has no Vulkan backend\n");
        if (gpu == 2) return 1;
    }
#endif
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::string last;
    ReconOutput out;
    std::string err;
    const ReconLog log_fn = [&](const std::string& s) {
        if (!quiet) std::printf("%s\n", s.c_str());
        std::fflush(stdout);
    };
    const ReconProgress progress_fn = [&](const std::string& stage, double) {
        if (stage != last && !quiet) std::printf("[%7.2f s] %s\n", secs(), stage.c_str());
        std::fflush(stdout);
        last = stage;
    };
    bool ok;
    if (dense_from) {
        // replay the dense stage of a --dense-debug dump (argv[1]) into argv[2]: same poses, no pose stage
        DensePlan plan;
        DenseViewFn view_of;
        std::string dj;
        std::error_code ec;
        std::filesystem::create_directories(argv[2], ec);
        ok = load_dense_dump(argv[1], opt, &plan, &view_of, &err) &&
             dense_from_plan(plan, view_of, argv[2], opt, &dj, &out.mesh, &err, log_fn, progress_fn);
        if (ok) {
            FILE* f = std::fopen((std::string(argv[2]) + "/dense.json").c_str(), "w");
            if (f) {
                std::fprintf(f, "%s\n", dj.c_str());
                std::fclose(f);
            }
        }
    } else {
        ok = run_recon(argv[1], argv[2], opt, &out, &err, log_fn, progress_fn);
    }
    if (!ok) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    if (vk_gpu_ms > 0 && !quiet)
        std::printf("vulkan sweeps: GPU %.0f ms, host %.0f ms\n", vk_gpu_ms, vk_host_ms);
    std::printf("done in %.2f s: %s\n", secs(), argv[2]);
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
