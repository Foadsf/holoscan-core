// holoscan-core: on-device reconstruction of a capture file — a C++ port of python/holoscan_core/{pipeline,dense,
// blur}.py. Pose stage (gyro, KLT, rolling-shutter BA, metric scale, VI-BA, gravity frame) then the dense stage
// (keyframes, plane-sweep SGM, texture mask, multi-view consistency, TSDF, marching tetrahedra) and the exports
// (trajectory.tum, recon.json, mesh.ply, mesh.glb, mesh.stl, points.ply). The Python package stays the reference.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "holoscan_core/capture_reader.hpp"
#include "holoscan_core/colour.hpp"
#include "holoscan_core/dense.hpp"
#include "holoscan_core/pose.hpp"
#include "holoscan_core/track_merge.hpp"

namespace holoscan_core {

constexpr double kBlurThresholdPx = 1.0;  // blur.BLUR_THRESHOLD_PX

struct ReconOptions {
    std::string camera_id;          // empty: the first frame's camera
    Json profile;                   // rig profile (object) or Null
    int max_features = 400;
    // Long-range track association (track_merge.hpp): features re-identified between frames far apart in time
    // join one track, so the adjustment ties the start of a scan to its end. false: KLT tracks only.
    bool long_tracks = false;
    TrackMergeParams track_merge;
    double t_d0 = 0.0;
    int vi_outer = 3;
    // Keyframes precondition the linear solves of both bundle adjustments (same problem, same solution; a step
    // costs O(frames + keyframes^3) instead of O(frames^3)). false: the direct dense solves.
    bool pose_keyframes = true;
    KeyframeOptions keyframes;
    // false: a pose estimate that fails check_pose() is still returned (its failures become warnings).
    bool pose_check = true;
    // Rolling-shutter readout in the VI-BA (ViBaOptions::readout): "auto" frees it when the data alone pin it,
    // "fixed" keeps the header / profile value, "free" always fits it, "off" leaves the unknown out. The prior is
    // the header skew (or the profile's rolling_shutter_ms) with a relative sigma readout_prior_sigma.
    std::string readout = "auto";
    double readout_prior_sigma = 0.1;
    // Focus breathing (FUS-15). "thin_lens": a profile lens calibrated at focus D_cal (profile camera
    // "focus_diopters") gets fx, fy times (1 - f (D_cal + delta)) / (1 - f (D_scan + delta)), the thin-lens image
    // distance ratio, with D_scan the scan's median reported focus, f the header focal length and delta the profile's
    // "focus_offset_diopters" (reported to true focus, 0 when absent). Skipped when the profile camera has no
    // focus_diopters (the stereo halves: the bridge reports a focus it does not apply). "off": as calibrated.
    std::string focus_breathing = "off";
    bool dense = true;
    int num_depths = 96;
    // > 0: cap the plane-sweep cost volume (width x height x depths x 7 bytes) to this many bytes by lowering
    // num_depths (not below 32); the summary records the depths actually used.
    double mem_budget_bytes = 0;
    double voxel_m = 0.0;           // 0: clip(2 depth_med / fx, 1.5 mm, 10 mm)
    int min_agree = 2;
    // Depth pyramid (depth_coarse_to_fine): 1 = full resolution only, 3 = also 1/2 and 1/4 to fill plain surfaces.
    int dense_levels = 3;
    // Multi-view filter: true = agreement plus free-space violations over +-3 keyframes (filter_depth_visibility),
    // false = agreement only over +-2 keyframes (filter_depth_consistency, the filter before dense_levels existed).
    bool dense_visibility = true;
    // Sweep sources per keyframe: "near" = the two nearest in time on each side; "spread" = on each side the nearest
    // and the one closest to a 12 % baseline (select_keyframes in recon.cpp).
    std::string dense_sources = "spread";
    // Visibility agreement floor in sweep labels of the reference (VisibilityParams::inv_tol); 0: 1 % only.
    double dense_inv_tol_labels = 1.0;
    // TSDF truncation: max(4 voxels, this many sweep labels of depth at the median depth). 0: 4 voxels (the
    // truncation before this option existed). Default 0: on scan 175125, 2 labels (18 mm) raised the free-space
    // floaters from 1.7 % to 4.0 % of the mesh vertices.
    double dense_trunc_labels = 0.0;
    // Free-space carving weight per ray (TsdfVolume::carve, every 2nd pixel of each keyframe's filtered depth);
    // 0: off. On scan 175125, free-space floaters per mesh vertex: weight 1: 0.89 %, 8: 0.50 %, 32: 0.46 %
    // (old dense stage: 0.68 %), with the same coverage.
    double dense_carve_weight = 8.0;
    // Speckle filter after the multi-view filter (filter_depth_speckles): regions below this many pixels are
    // dropped. 0: width x height / 10000 (92 px at 1280x720); < 0: off.
    int dense_speckle_px = 0;
    // Non-empty: the dense stage writes each keyframe's image, row poses and depth map after every stage into this
    // directory (index.json describes the files). For measuring coverage; empty in production.
    std::string dense_debug_dir;
    // Accelerometer stream: "" = calibrated (1) if recorded, else uncalibrated (35); "uncal" = 35 first, using
    // its raw values (v[0..2]; the driver's bias estimate in v[3..5] is ignored, the scale stage estimates b_a).
    std::string accel;
    // Optional accelerated plane sweep (the Vulkan VkSweep, say) with the plane_sweep_sgm contract. Returning -1
    // runs that keyframe on the CPU instead. sweep_backend names it in recon.json ("cpu" when sweep is empty).
    std::function<int(const RowPoseView&, const RowPoseView*, int, const SweepParams&, float*)> sweep;
    std::string sweep_backend;
    // Metric scale from printed square markers of known edge (marker.hpp, docs/scale-marker-60mm.svg). Empty
    // marker_dict: off. The markers' corners are triangulated with the rolling-shutter row poses; scale factor =
    // marker_size_m / triangulated edge (median over the markers that pass the shape checks).
    std::string marker_dict;          // "4x4_50" or "5x5_100"
    std::vector<int> marker_ids;      // empty: every id of the dictionary
    double marker_size_m = 0.060;     // black edge
    bool marker_apply = true;         // rescale poses, points and mesh; false: only report the IMU/marker ratio
    int marker_max_frames = 60;       // frames searched, spread over the scan (sharp ones only)
    // Wide | tele stereo captures (camera 2 with the android-instruments stereo shim, stereo.hpp). "auto": a capture
    // whose frames carry the pair header is reconstructed on the wide half with the profile's "2.wide" lens, and the
    // metric scale is measured from the tele half and the rig (profile "2.tele", "2.tele_from_2.wide"); "off": not.
    std::string stereo = "auto";
    bool stereo_apply = true;         // rescale poses, points and mesh; false: only report the IMU/stereo ratio
    int stereo_max_frames = 40;       // synchronous, sharp pairs searched, spread over the scan
    double stereo_max_offset_us = 500;  // |tele_ts - wide_ts| of a usable pair
    double stereo_depth_min_m = 0.15;  // absolute depth searched along each wide ray (not relative to the IMU scale)
    double stereo_depth_max_m = 3.0;
    // Stereo in the VI-BA: tracked features in up to stereo_ba_frames synchronous pairs (at most stereo_ba_points
    // each) taken while the gyro rate over exposure + readout stays below stereo_ba_max_rate_rad_s are matched in the
    // tele, and each match is a tele observation of the BA point. The later stereo scale stage then only reports.
    bool stereo_ba = true;
    int stereo_ba_frames = 60;
    int stereo_ba_points = 300;
    double stereo_ba_max_rate_rad_s = 0.05;
    // true: mesh.stl and points.step are not written with the reconstruction; write_deferred_export makes them from
    // mesh.ply and points.ply when they are asked for (same bytes). They repeat those files: on scan 114350 (825
    // frames) 118 MB and 13 MB of the 316 MB of exports. recon.json lists them under dense.deferred_exports.
    bool defer_exports = false;
    // recon.json "processing_profile" (ProcessingProfile::json), when one was applied; empty: none.
    std::string processing_json;
};

// CAP-22: the processing profile, sized from the device. The tier follows the total RAM (the MVP configuration's
// 512 MB / 2400 MB working budgets: light below 2.8 GB, balanced below 4.5 GB, full above). The plane-sweep budget
// (ReconOptions::mem_budget_bytes) is 1/8 of the total RAM: on the SM-N950F (5377 MB) 672 MB, which keeps 96 depths
// at 1280x720. It comes from the total, not from the momentary free memory, so a phone reconstructs a scan the same
// way on every run; only when less than twice the budget is free is it lowered to half the free memory, and
// memory_limited says so. threads: the workers the pose and dense stages use (worker_count).
struct ProcessingProfile {
    std::string name;        // "full", "balanced", "light", or "none" (total RAM unknown: nothing applied)
    double total_ram_mb = 0;
    double avail_ram_mb = 0;  // free when the reconstruction started (0: unknown)
    double budget_mb = 0;     // working-memory budget of the tier
    double depth_budget_mb = 0;
    bool memory_limited = false;
    int threads = 0;
    std::string json() const;
};
ProcessingProfile processing_profile(double total_ram_mb, double avail_ram_mb);
// Sets opt->mem_budget_bytes (unless already set) and opt->processing_json from processing_profile.
ProcessingProfile apply_processing_profile(ReconOptions* opt, double total_ram_mb, double avail_ram_mb);

// Stages, in order: load, gyro, tracks, init, ba, scale, viba, depth, fusion, mesh, export.
// frac is the progress within the stage (0..1). Called from the reconstructing thread.
using ReconProgress = std::function<void(const std::string& stage, double frac)>;
using ReconLog = std::function<void(const std::string& line)>;

struct PoseEstimate {
    PoseEstimate() = default;
    PoseEstimate(const PoseEstimate&) = delete;  // intra points at timing/gyro
    PoseEstimate& operator=(const PoseEstimate&) = delete;
    std::string camera_id;
    Intrinsics K;
    FrameTiming timing;
    GyroIntegrator gyro;
    std::vector<int64_t> t_acc;
    std::vector<V3> acc;
    int gyro_type = 0, accel_type = 0;  // Android sensor types the pose stage used
    SfmResult sfm;
    ScaleResult scale;
    double readout_prior_ms = 0;     // mean stream readout before the VI-BA (header skew or profile, crop-timed)
    std::string readout_source;      // "header", "profile" or "none"
    double scale_loose = 0;
    M3 R_align = eye3();
    std::vector<int64_t> anchor_ns;
    std::vector<M3> R_wc;
    std::vector<V3> p_wc, points_w;
    IntraFrameMotion intra;          // invalid: interpolate anchors linearly
    std::vector<double> blur_px;
    std::string info_json = "{}";    // linear_init ... warnings (recon_summary's **pr.info)
    double scale_fix = 1.0;          // applied marker factor: also scales intra (accelerometer) displacements
    std::string marker_json;         // "marker_scale" object; empty when the marker stage did not run
    std::string stereo_json;         // "stereo_scale" object; empty when the capture is not a stereo stream
    std::string scale_source = "imu";  // which scale the outputs are in: imu, stereo_ba, stereo or marker
    bool stereo_in_ba = false;       // the VI-BA used tele observations (its s is the stereo-constrained scale)
    std::string stereo_ba_json;      // "stereo_ba" object; empty when the capture is not a stereo stream

    // Camera-to-world rotation (row-major) and centre for rows [0, height) of a frame (rolling shutter).
    void pose_at_rows(int frame, std::vector<double>* R9, std::vector<double>* C3) const;
};

// Pose stage on a loaded capture (frames of other cameras are ignored; frame times may be adjusted in place by the
// camera-clock / rolling-shutter fallbacks). Returns false with *error on failure or cancel.
bool estimate_poses(CaptureFile* cap, const ReconOptions& opt, PoseEstimate* out, std::string* error,
                    const ReconLog& log = nullptr, const ReconProgress& progress = nullptr,
                    const std::atomic<bool>* cancel = nullptr);

// Sanity check of a pose estimate: a diverged adjustment still returns numbers, and a mesh built on them is
// garbage that took minutes to compute. Limits (docs/UNITS.md, "Pose check"):
//   reprojection RMS of the inliers <= kPoseMaxRmsPx, the adjustments' Huber knee: beyond it the typical
//     observation is in the outlier branch of the cost, i.e. the fit treats its own data as outliers (a converged
//     scan sits at the tracker's noise, 0.3 to 0.7 px);
//   inlier ratio >= kPoseMinInlierRatio: below one half the solution is not the consensus of the observations
//     (the breakdown point of any robust estimate);
//   finite, positive scale.
// A scale sigma above kPoseMaxScaleSigma (the 5 % scale gate) is a warning: the shape may be fine, the size is not
// known to the gate.
constexpr double kPoseMaxRmsPx = 1.5;
constexpr double kPoseMinInlierRatio = 0.5;
constexpr double kPoseMaxScaleSigma = 0.05;
struct PoseCheck {
    double reproj_rms_px = NAN, inlier_ratio = NAN;
    double scale = NAN, scale_rel_sigma = NAN;
    double chi2_inertial = NAN;                      // recorded, not gated
    double path_length_m = NAN, mean_speed_m_s = NAN;  // recorded, not gated
    std::vector<std::string> failures, warnings;
    bool ok() const { return failures.empty(); }
    std::string json() const;
};
PoseCheck check_pose(double reproj_rms_px, double inlier_ratio, double scale, double scale_sigma,
                     double chi2_inertial, double path_length_m, double duration_s);

// Marker scale stage (opt.marker_*): searches frames for the markers, triangulates them and, with marker_apply,
// rescales pr (p_wc, points_w, scale_fix). Sets pr->marker_json. Returns true when a marker gave a scale.
bool marker_scale(const CaptureFile& cap, PoseEstimate* pr, const ReconOptions& opt, const ReconLog& log = nullptr);

// Stereo preparation (opt->stereo): when the capture's frames carry the wide | tele pair header, narrows them in
// place to the wide half (row 0 replaced by row 1), records the tele half and pair sync per frame, and points the
// profile's camera entry at "2.wide". *json is empty for a non-stereo capture. Fails for a stereo capture without
// a stereo profile.
bool prepare_stereo(CaptureFile* cap, ReconOptions* opt, std::string* json, std::string* error,
                    const ReconLog& log = nullptr);

// Flash interleave preparation: when session.json says controls.flash.mode "interleave" (only then: a torch toggled
// mid-scan also mixes lit and unlit frames) and the capture holds lit (kFlagTorch) and unlit frames, moves the lit ones
// from cap->frames to cap->lit_frames and the frame after each to cap->spill_frames (the LED switches mid-readout, so
// its top rows are lit), so the pose and dense stages see one lighting. Returns false and leaves *json
// empty for any other capture. The frame flags only feed a consistency report (period_matches, irregular_gaps).
bool prepare_flash(CaptureFile* cap, std::string* json, const ReconLog& log = nullptr);

// Stereo scale stage: on synchronous, sharp pairs, each reconstructed point is searched along the tele's epipolar
// line (stereo_point_scales); factor = median. With stereo_apply, rescales pr. Sets pr->stereo_json.
bool stereo_scale(const CaptureFile& cap, PoseEstimate* pr, const ReconOptions& opt, const std::string& prep_json,
                  const ReconLog& log = nullptr);

// Dense stage; writes mesh.ply, mesh.glb, mesh.stl, points.ply, points.step into out_dir and returns the "dense"
// JSON object. Fails (and writes nothing) when no keyframe has two usable sources or when the fused volume gives an
// empty mesh.
bool reconstruct_dense(const CaptureFile& cap, const PoseEstimate& pr, const std::string& out_dir,
                       const ReconOptions& opt, std::string* dense_json, Mesh* mesh, std::string* error,
                       const ReconLog& log = nullptr, const ReconProgress& progress = nullptr,
                       const std::atomic<bool>* cancel = nullptr);

// The dense stage after keyframe selection: what reconstruct_dense hands to dense_from_plan, and what a dense debug
// dump (ReconOptions::dense_debug_dir) stores so that holoscan_dense can replay the stage without the pose stage.
struct DenseView {
    std::vector<uint8_t> img;  // undistorted, width x height
    std::vector<double> R, C;  // row poses (RowPoseView)
    RowPoseView v;             // points into img, R, C
};
struct DensePlan {
    std::vector<int> refs;                             // keyframes
    std::map<int, std::vector<int>> sources;           // per keyframe
    std::map<int, std::pair<double, double>> range;    // per keyframe: sweep depth_min, depth_max
    double depth_med = 0;                              // median scene depth (m)
    double fx = 0;                                     // focal length (px), for the default voxel size
    std::string blur_json = "null";                    // "keyframe_blur_px" of the summary
    std::vector<double> blur_px;                       // per frame (may be empty): picks the colour keyframes
    // Colour source of a keyframe (reconstruct_dense: its raw frame through K, exposure-normalised); empty (a dump
    // replay): grey from the undistorted image of the view.
    std::function<ColourSource(int frame, const RowPoseView& view)> colour_of;
};
using DenseViewFn = std::function<std::unique_ptr<DenseView>(int frame)>;

bool dense_from_plan(const DensePlan& plan, const DenseViewFn& view_of, const std::string& out_dir,
                     const ReconOptions& opt, std::string* dense_json, Mesh* mesh, std::string* error,
                     const ReconLog& log = nullptr, const ReconProgress& progress = nullptr,
                     const std::atomic<bool>* cancel = nullptr);
// Reads a dense debug dump back (index.json, img/R/C of every keyframe and source). When the dump holds every frame
// (frames.json), keyframes and sources are planned anew with opt.dense_sources.
bool load_dense_dump(const std::string& dir, const ReconOptions& opt, DensePlan* plan, DenseViewFn* view_of,
                     std::string* error);

struct ReconOutput {
    std::string summary_json;  // recon.json content
    Mesh mesh;                 // empty without the dense stage
    size_t n_points = 0;
};

// pipeline.run: load, poses, trajectory.tum, dense, recon.json. out_dir must exist.
bool run_recon(const std::string& capture_path, const std::string& out_dir, const ReconOptions& opt,
               ReconOutput* out, std::string* error, const ReconLog& log = nullptr,
               const ReconProgress& progress = nullptr, const std::atomic<bool>* cancel = nullptr);

// ------------------------------------------------------------------------------------------- building blocks
// geom.resolve_intrinsics / camera_rotation. A profile or sensor of another aspect than the stream is centre-cropped
// (Camera2 SCALER_CROP_REGION rule): center_crop gives the crop offset in source units and the source-to-stream scale.
void center_crop(double W0, double H0, double w, double h, double* ox, double* oy, double* s);
bool resolve_intrinsics(const FrameHeaderV1& h, const Json& device, const std::string& camera_id,
                        const Json& profile, Intrinsics* K, std::string* error);
M3 camera_rotation(const Json& device, const std::string& camera_id, const Json& profile);
// ReconOptions::focus_breathing "thin_lens": fx(D_scan) / fx(D_cal) for focal length f_mm and reported focus in
// diopters, delta = reported-to-true focus offset.
double focus_breathing_scale(double f_mm, double d_cal, double d_scan, double delta);
M3 device_from_camera(const std::string& facing, int sensor_orientation);

// blur.frame_blur_px.
std::vector<double> frame_blur_px(const GyroIntegrator& g, const std::vector<int64_t>& t_sensor_ns,
                                  const std::vector<double>& exposure_s, double f_px, double t_d, const V3& b_g,
                                  int samples = 5);

// Image ops (OpenCV-compatible borders: box filters reflect-101, dilation ignores outside pixels).
void box_blur(const float* in, int w, int h, int k, float* out);
double image_noise(const uint8_t* img, int w, int h, int stride);
std::vector<uint8_t> texture_mask(const uint8_t* img, int w, int h, int stride, int k = 5, double n_sigma = 3.0,
                                  int grow = 4);
// Ideal pinhole image with the same K (bilinear, outside = 0); copies when there is no distortion.
std::vector<uint8_t> undistort_image(const Intrinsics& K, const uint8_t* img, int w, int h, int stride);

// Exports.
bool write_tum(const std::string& path, const std::vector<int64_t>& t_ns, const std::vector<M3>& R,
               const std::vector<V3>& p);
void quat_from_matrix(const M3& R, double q[4]);  // scipy as_quat order: x y z w
bool write_glb(const std::string& path, const Mesh& m);  // false (nothing written) for an empty mesh
// Binary STL (dense.write_stl): 80-byte header kStlHeader padded with spaces, uint32 facet count, then per facet
// the unit normal (from the winding; zero for a zero-area facet), three vertices and a zero uint16. Coordinates in
// millimetres (the mesh is in metres), z up. One facet per mesh face, in face order; an empty mesh gives 84 bytes.
constexpr const char* kStlHeader = "holoscan_core mesh, binary STL, millimetres, z up";
bool write_stl(const std::string& path, const Mesh& m);
// ISO 10303-21 (AP214) point cloud for CAD: CARTESIAN_POINTs in millimetres inside a GEOMETRIC_CURVE_SET of one
// product. More than max_points points are thinned with a uniform stride. Returns the number of points written,
// or -1 on an I/O error (0 points writes nothing).
long write_step_points(const std::string& path, const float* xyz_m, size_t n, size_t max_points = 200000);
// Points write_step_points writes for n points (its thinning), without writing them.
size_t step_point_count(size_t n, size_t max_points = 200000);
// Deferred exports (ReconOptions::defer_exports) of the reconstruction in dir: "stl" writes mesh.stl from mesh.ply,
// "step" writes points.step from points.ply, the same bytes run_recon writes when it does not defer them (the PLY
// files hold the same float coordinates, in the same order). Written under a temporary name, then renamed.
bool write_deferred_export(const std::string& dir, const std::string& kind, std::string* error = nullptr);

}  // namespace holoscan_core
