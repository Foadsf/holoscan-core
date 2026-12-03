# HoloScan Core requirements traceability matrix

Dated 2026-11-29. Audit of the code that became HoloScan Core 0.2.0 (android-3dscan a07159c plus the 0.2.0 changes, commit 4ec2a26) against the three HoloScan design inputs. Paths are given under their HoloScan Core names. Evidence is from reading and grepping the files named below. The twin gate table was re-measured after the audit (see below); line numbers may have drifted since.

## Sources and key

| Tag | Document |
|---|---|
| DOC | `Android Smartphone 3D Scanning Algorithms.md` (design conversation exported from Gemini, 3794 lines; not in this repository) |
| UI | `holoscan_core_platform_agnostic_3d_scanner_ui_ux_prototype.html` (3559 lines, four views; adapted as `android/app/src/main/assets/scanner_ui.html`) |
| MVP | `holoscan-core-mvp-sm-n970f.zip` (MVP archive for the Galaxy Note10; not in this repository) |
| SD | repo `docs/SPEC_DEVIATIONS.md` (the repo's own deviation list) |

Status values: **done** (implemented and read), **partial**, **missing**, **deviation** (a different, documented or evident choice, or the spec item is not possible on stock Android). "done" says nothing about verification; read the Verification column. Verification "none" means no test, CI job or twin gate exercises it.

The six twin gates: ATE_sim3 < 15 mm, scale < 5 %, rot < 1 deg, t_d < 0.5 ms, accuracy < 12 mm, F@10mm > 0.65.

Caveat on twin evidence: it is a simulator (640x480 render, no specular, ideal motion per SD), not a phone. No row below is verified on physical hardware. The README itself says the app is not validated on a phone.

## Status counts

134 requirement rows: **done 60, partial 24, missing 38, deviation 12.**

"done" is implementation only. Of the 60, nine have verification "none": CAP-05, CAP-09, CAP-12, FUS-01, UIX-06, UIX-07, UIX-11, PKG-05, PKG-06. Many more are verified only by the local twin e2e (not in CI) or by an emulator that exercises flow, not quality. No row is verified on a physical phone.

| Area | done | partial | missing | deviation |
|---|---|---|---|---|
| CAP capture/edge | 10 | 5 | 5 | 3 |
| FUS fusion/timing | 10 | 0 | 7 | 1 |
| CAL calibration | 2 | 3 | 3 | 1 |
| POS pose/SfM | 6 | 1 | 4 | 0 |
| DEN dense/output | 6 | 1 | 5 | 2 |
| CMP compute | 2 | 0 | 5 | 0 |
| HAA rings | 1 | 1 | 2 | 2 |
| FRM formal | 8 | 2 | 1 | 0 |
| UIX UI/UX | 4 | 4 | 4 | 1 |
| DEV compatibility | 3 | 2 | 1 | 1 |
| PKG packaging/CI | 6 | 2 | 1 | 1 |
| PRV privacy | 2 | 3 | 0 | 0 |

## Twin gate evidence (`results-twin/regression-0.2.0.json`)

The three stored twin captures (seeds 23, 11, 7), re-reconstructed with the 0.2.0 code and evaluated against ground truth:

| Run | ATE mm | scale % | rot deg | t_d ms | accuracy mm | F@10 | Gate |
|---|---|---|---|---|---|---|---|
| e2e-640x480-s23 | 0.69 | 0.79 | 0.773 | 0.038 | 6.26 | 0.895 | PASS |
| e2e-640x480-s11 | 0.54 | 0.65 | 0.890 | 0.040 | 5.58 | 0.930 | PASS |
| twin-640x480-s7 | 0.81 | 0.18 | 0.900 | 0.017 | 4.43 | 0.958 | PASS |

All three pass all six gates. The audit originally found two stale failing `e2e.json` files from before fa85aa6; they are superseded by this table. The rotation error has the thinnest margin (0.77–0.90° against 1°). Each reconstruction takes 800–1375 s, so the twin e2e is not in CI (local CLI `holoscan-core twin-e2e`). Rows citing "twin e2e" mean "passes on three seeds locally, not run in CI".

## 1. Capture and edge (CAP)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| CAP-01 | DOC:88-130 | Edge/core separation behind an `ICaptureSource` interface | deviation | `docs/FORMAT.md`; MCAP file is the boundary | `python/tests/test_capture_io.py` | Separation exists, but via a file format, not an interface. Twin app (`python/holoscan_core/twin_app.py`) writes the same MCAP. |
| CAP-02 | DOC:88-130, MVP README | MCAP capture store with timestamps and device metadata | done | `core/src/mcap_writer.cpp`, `core/src/capture.cpp`, `python/holoscan_core/mcapio.py`, `python/holoscan_core/capture.py` | `test_capture_io.py` (native vs Python byte-identical, official reader validates, corruption detected); `core/tests/test_capture.cpp` + `test_capture_negative` | No chunking (`chunk_count` 0, mcap_writer.cpp:207), no compression. Fine for short scans; large files on long scans. |
| CAP-03 | MVP | Camera2 NDK capture (C++) | deviation | `android/app/.../CameraCapture.java` (Java Camera2, YUV_420_888 ImageReader, 8 buffers) | emulator matrix API 21-35 (flow only) | Java replaces NDK camera for API 21 reach. Host never sees pixels from a real sensor in CI. |
| CAP-04 | DOC:3770-3775 | Lock exposure, ISO, WB, focus at scan start | partial | `CameraCapture.java:229-253` `convergeAndLock()` | none (emulator runs the flow, cannot judge lock quality) | AE_MODE_ON then AE lock, AWB lock, AF trigger and lock, then the AF distance held with AF off (`holdFocus()`) where the camera has manual focus. Not manual exposure/ISO as DOC requires. Outcome recorded in `session.json` (`controls.focus`, with a warning when the held focus is over 1 D from the profile's calibration focus). |
| CAP-05 | DOC:17-66 | Disable NR, edge, OIS, video stabilisation where supported | done | `CameraCapture.java` (setIfSupported calls; OIS data mode at :202) | none | Flags recorded per frame (`FramePairer.java`). Device may ignore the request; only the report shows the outcome. |
| CAP-06 | DOC:17-66 | Record OIS shift per frame for later compensation | partial | `CameraCapture.java:202-203`, `FramePairer.java` (mean OIS sample, API 33+) | none for the recorder; `project_with_ois` tested in `core/tests/test_sensing.cpp` | Recorded but unused by the host (SD "open"). Library `project_with_ois` (`sensing.hpp:22`) is not in `c_api.h`. Note8 target is below API 33, so the data would not exist anyway. |
| CAP-07 | DOC:17-66 | Per-frame metadata: exposure, ISO, focus, rolling-shutter skew, intrinsics, flags | done | `FramePairer.java`, `docs/FORMAT.md` (128-byte `FrameV1`) | `test_capture_io.py` header round-trip | Skew is 0 below API 23. |
| CAP-08 | DOC:17-66, MVP config `gyro_blur_reject_rad_s` 0.65 | Gyro-predicted blur gate to drop blurry frames | done | `python/holoscan_core/blur.py:14,29`; `dense.py:47` `select_keyframes`; capture-side counter `FramePairer.java:45,215` (1.5 px) | `python/tests/test_host_gaps.py` (blur from gyro/header, keyframes prefer sharp) | Host decides; the phone only counts. Not a live rejection (see CAP-10). |
| CAP-09 | DOC:3745-3792 | Wait until the phone is steady before recording | done | `ScanRunner.java:184` `steadyGate()` (0.05 rad/s, 500 ms) | none | No unit test for the gate logic. |
| CAP-10 | DOC:17-66 | Live keyframe selection and blur gate during capture | partial | Library only: `core/include/holoscan_core/sensing.hpp` `GyroBlurGate`, `KeyframeSelector` | `core/tests/test_sensing.cpp` | Not in `c_api.h`, not called from the app or Python (grep confirmed). Host selects after the fact instead. |
| CAP-11 | DOC:17-66 | Camera and IMU clock alignment | done | `python/holoscan_core/pipeline.py:73` `apply_camera_clock` (offset to BOOTTIME when source UNKNOWN) | `test_host_gaps.py` (offset only for unknown source) | Residual `t_d` is estimated later (FUS-07). |
| CAP-12 | DOC:3770-3775 | Non-blocking buffered writer; camera callback never waits on storage | done | `android/app/src/main/cpp/native_capture.cpp:38` (writer thread, bounded queues, drops counted into `stats.json`) | none for the overflow path | `core/tests/test_capture.cpp` covers the writer, not queue overflow. |
| CAP-13 | DOC:1479-1496, 3770 | Concurrent wide + ultra-wide on logical ID 20, skew <= 1.5 ms | partial | Rooted SM-N950F only: android-instruments' camera shim (stereo mode) delivers wide \| tele halves on camera 2 with a pair header. The app's default scan records it when the first frames of camera 2 carry the pair header and a `<model>-stereo` profile ships, else camera 0 (`ScanRunner.openStereo`, report `capture_mode`); `--es camera 2 --es width 1440 --es height 1080` still forces it. `python/holoscan_core/stereo.py` decodes the header, splits the halves and keeps pairs with both images fresh and \|tele_ts - wide_ts\| <= 500 us | `python/tests/test_stereo.py` (synthetic camera-2 capture; corrupt header, stale and lagging pairs rejected); `python/tests/test_capture_mode.py` (the twin's model of the stereo-or-mono choice) | SM-N950F 2026-11-30: an 8 s static scan through the app gave 242 frames, all headers valid, 210 pairs within 500 us (median 34 us) after a 1 s start-up ramp. Unrooted phones: still one camera (the HAL declares wide + tele conflicting, `dualprobe`). The native reconstruction now reads such a capture on the wide half and measures the metric scale from the tele half (CAL-07). Scan 114350 fell back to mono ("camera 2 gave 0 of 8 frames with a wide \| tele pair header"); the app now says before the scan when the tele will be missing (camera 2 not listed, or the last stereo attempt failed) and keeps a MONO warning on the HUD after a fallback (`StereoStatus`, `StereoStatusTest`). |
| CAP-14 | DOC:17-66, 3775 | Alternating ambient/strobe flash for photometric stereo | done | opt-in `flash=interleave` (`FlashPlan.java`, `CameraCapture.startFlashBurst`: repeating burst, one lit request in `flash_period`, manual exposure); header bit 0 per frame; lit frames set aside by `core/src/flash.cpp` `prepare_flash`; twin mirror `twin_app.flash_lit` | `FlashPlanTest`, `core/tests/test_flash.cpp` + `test_flash_negative`, `python/tests/test_flash.py`; phone: `docs/studies/flash.md` phase 0 | Intent only (UIX-09). Records on camera 0, never the stereo stream. |
| CAP-15 | DOC:3770-3775 | RAW10 / dual-pixel / PDAF capture | missing | none (Y plane only, `pixel_format` 1) | none | |
| CAP-16 | DOC:3770 | Full-resolution keyframes (MVP wrote 4x downsampled) | done | `FramePairer.java`, `docs/FORMAT.md` (compact Y8 rows at stream size) | `test_capture_io.py` | Twin runs at 640x480 only. |
| CAP-17 | DOC:3745-3792 Gate 1 | Device probe: camera IDs, intrinsics, distortion, OIS, timestamp source, capabilities | done | `DeviceInfo.java`, `ScanRunner.java` probe action | emulator job (`android/ci/emulator_test.sh`) runs probe | Reports camera facts; no IMU rate or Vulkan flags (see FUS-01, CMP-01). |
| CAP-18 | DOC:3745-3792 Gate 1 | On-phone self-test | done | `ScanRunner.java` selftest action (writes `report_<run>.json` atomically) | emulator job | Selftest runs the CPU vs Vulkan sweep parity at two sizes and reports `vulkan_sweep` (device, parity, timings, or the error). |
| CAP-19 | DOC:1403-1475 | Zero-copy AHardwareBuffer frame path | deviation | `FramePairer.java` copies the Y plane | none | Needed for API 21 reach; SD documents it. |
| CAP-20 | UI Capture view | Front camera scanning | partial | camera choice code in `ScanRunner.java` (default first back camera) | none | SD: front cameras unverified on hardware. |
| CAP-21 | DOC:17-66, MVP config (42 C cap) | Thermal governor: throttle or stop at 42 C | partial | `ScanRunner.java` records `PowerManager` thermal status (API 29+); `ReconRunner.java:30,223` pauses the on-phone reconstruction at THERMAL_STATUS_SEVERE | none | The scan itself only records it. No `/sys` die-temperature polling, no 42 C rule. |
| CAP-22 | MVP config (512/2400 MB budgets) | Memory budgets chosen from device RAM | done | `core/src/recon.cpp` `processing_profile` / `apply_processing_profile`: tier full / balanced / light from the total RAM (budgets 2400 / 1200 / 512 MB); plane-sweep budget 1/8 of the total RAM, lowered to half the free memory only when less than twice the budget is free (`memory_limited`); `recon.json` `processing_profile`. App: `ReconRunner.java` passes `total_mem_mb` and `avail_mem_mb`; CLI `--device-profile` | `core/tests/test_profile.cpp` + `test_profile_negative` (the old 0.4 x free-memory rule must fail) | Only the sweep is budgeted. The capture is mapped (`CaptureBytes`), so it no longer counts as anonymous memory. |
| CAP-23 | DOC:1403-1475 | CPU affinity, SCHED_FIFO, mlockall for the capture threads | partial | reconstruction, not capture: `core/src/parallel.hpp` `BigCoreScope` pins the reconstruction thread (and the workers it starts) to all but the slowest core tier of a big.LITTLE CPU; `recon.json` records `threads` and `big_cores_pinned` | `core/tests/test_parallel.cpp` (core choice on Note8, tri-cluster, homogeneous, 2+6 layouts) | SM-N950F scan 123348, pose stages: 152 s on all 8 cores vs 117 s on the 4 big ones (CLI); in the app 105 vs 97 s. Capture threads are not pinned; SCHED_FIFO and mlockall stay aspirational for an unrooted app. |

## 2. Sensor fusion and timing (FUS)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| FUS-01 | DOC:1403-1475 | IMU at the sensor's maximum rate | done | `android/app/src/main/cpp/imu_reader.cpp:99-142` (`ASensorEventQueue`, min delay, 200 Hz fallback) | none (the emulator has synthetic sensors; no rate assertion) | `gyro_hz` is reported by `GyroTap::stats` (:35) but no test gates it. |
| FUS-02 | DOC:1403-1475, 3770 | Zero-IPC `AHardwareBuffer` DirectChannel for IMU | missing | none (MVP has `imu_direct_channel.cpp`; this repo dropped it) | none | SD "open". Needs API 26+, so also a reach trade-off. |
| FUS-03 | DOC:17-66 | Prefer uncalibrated gyro and accel with bias fields | partial | `imu_reader.cpp:105` gyro type 16 preferred, type 4 fallback; `:106` accel type 1 (calibrated) preferred, type 35 fallback | none | Gyro matches the spec; accel prefers the opposite of the design. |
| FUS-04 | DOC:1403-1475 | Magnetometer and barometer capture/fusion | partial | capture only: `android/app/src/main/cpp/imu_reader.cpp` `kExtraTypes` records magnetometer (2, 14), barometer (6) and the rotation vectors (11, 15) at their fastest rates | none | Recorded since 0.4.0, not used by the reconstruction. |
| FUS-05 | DOC:17-66 | Gyro attitude integration | done | `python/holoscan_core/imu.py:13` `GyroIntegrator` (midpoint rule per fa85aa6) | `python/tests/test_imu.py` (no lag) | |
| FUS-06 | DOC:17-66, Lean `Imu.lean` | Accelerometer preintegration between keyframes | done | `imu.py:63` `preintegrate` | `test_ba.py::test_vi_jacobian`, `test_scale.py` | |
| FUS-07 | DOC:17-66 | Estimate camera-IMU time offset `t_d` | done | `python/holoscan_core/viba.py:125` `vi_bundle_adjust` | `test_ba.py::test_vi_ba_recovers_scale_and_offset`; twin gate t_d | Gate t_d: s23 0.038 ms pass, s7 0.453 pass, s11 0.609 FAIL. Not stable across seeds. |
| FUS-08 | DOC:17-66 | Estimate gyro bias | done | `viba.py`, `sfm.py` (`b_g`) | `test_ba.py`; twin e2e | |
| FUS-09 | DOC:17-66 | Estimate accel bias and gravity | done | `viba.py`, `scale.py:308` `gravity_alignment` | `test_scale.py`; twin e2e | |
| FUS-10 | DOC:17-66 | Metric scale from IMU | done | `python/holoscan_core/scale.py:175` `estimate_scale`, refined in VI-BA | `test_scale.py` (noise density, survives noise, exact); twin scale error 0.76 / 0.79 / 3.05 % | |
| FUS-11 | DOC:17-66, Lean `RollingShutter.lean` | Rolling-shutter-aware projection in BA | done | `core/src/geometry.cpp:9,17` (`backproject_rs`, `project_rs`); `python/holoscan_core/sfm.py` | `test_ba.py::test_visual_jacobian`; twin e2e | Row-pose model. Skew from header or profile fallback (`pipeline.py:104`). |
| FUS-12 | DOC:17-66 | Intra-frame motion during readout | done | `scale.py:238` `IntraFrameMotion` | `test_scale.py` (intra-frame motion) | |
| FUS-13 | DOC:17-66 | Online self-calibration of readout time | done | online: a readout factor in the native VI-BA (`core/src/viba.cpp`, `sfm.cpp` `RsProblem`), prior from header or profile, freed by an observability and prior-consistency gate (`ReadoutGate`, `holoscan_recon --readout`); offline reference: `python -m holoscan_core.rs_calib` (readout, t_d, gyro bias and gain) | `test_readout` (15 ms recovered from an 18 ms prior at 0.4 rad/s; held at 0.004 rad/s and against a contradicting 4 % prior; analytic Jacobian; negative control); `test_rs_calib.py`; recorded phone scans on a Kaggle host, online against rs_calib: rsclose1 27.57 / 27.08 ms, rsclose0 32.47 / 31.72, rsclose720 24.22 / 24.18; ChArUco scale with `auto`: stcal4 −0.94 % (held), stcal5 −1.27 → −1.18 % (freed) | Native recon only (the Python pipeline still takes the prior). Observable on a close board turned during readout; on hand-held stcal scans the gate holds it, so a wrong prior (32 ms on stcal4, −6.37 %) is not corrected online. A freed estimate is not a calibration: stcal5 freed at 31.7 ms against 27.08. |
| FUS-14 | DOC:17-66 | Online OIS state estimation | missing | none | none | Ties to CAP-06. |
| FUS-15 | DOC:17-66 | Focus-breathing / focal length versus focus distance model | partial | Opt-in thin-lens model (`--focus-breathing thin_lens`, `ReconOptions::focus_breathing`, `focus_breathing_scale` in `core/src/recon.cpp`): fx and fy scale by (1 - f(D_cal + delta)) / (1 - f(D_scan + delta)) from the profile's calibration focus and AF offset and the scan's median header focus. Off by default | `core/tests/test_intrinsics.cpp` (scale 1 at the calibration focus, the 3.63 D value, < 1 nearer) | Not validated on the phone: stereo streams report a requested, not applied, focus (`controls.focus` `unverified`), and on stcal4 the board self-calibration does not determine fx to better than 2 % (`docs/PHONE_BENCH.md`). |
| FUS-16 | DOC:17-66 | Real-time sliding-window VIO at 30-60 Hz | deviation | `pipeline.py:122-183` is a batch solve | twin e2e (800-1375 s) | Split-phase design assumed an online front end; batch only here. |
| FUS-17 | DOC:17-66 | Marginalisation of old states | missing | none | none | Follows from FUS-16. |
| FUS-18 | DOC:17-66 | Loop closure | partial | Opt-in long-range track association after the first BA (`--long-tracks`, `core/src/track_merge.cpp`): BRIEF descriptors derotated through the gyro, a guided image-shift vote from the BA's points and positions, then an 8 px match, essential-matrix RANSAC and a local-displacement check, merges tracks across gaps of 45 frames or more, then a second BA. No place recognition, no pose graph | `core/tests/test_track_merge.cpp` (two-depth scene with cut tracks: ≥ 1400 merges, ≤ 1 in 500 wrong; deterministic; negative control without the gyro must fail) | stcal4 (phone scan, laptop host): board corners consistent within 2 px 17 → 55, corner RMS 3.85 → 2.16 mm; path-vs-PnP scale −1.03 → −4.51 %, pose time 1.75×. Off by default (`docs/PHONE_BENCH.md`). |

## 3. Calibration (CAL)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| CAL-01 | DOC:88-130 | Intrinsics resolution: device > profile | done | `python/holoscan_core/geom.py` `resolve_intrinsics`, `resolve_distortion` | `python/tests/test_distortion.py` (6 tests) | Resolution order documented in `docs/UNITS.md`. |
| CAL-02 | DOC:17-66 | Lens distortion in the model | done | `geom.py:86,104` `undistort_points`, `undistort_image`; `android_to_opencv_distortion` | `test_distortion.py` | Applied on the host. SD still says "no distortion" for the twin; the twin renders pinhole. |
| CAL-03 | DOC:88-130, MVP `config/rig_profile_sm_n970f.toml` | `rig_profile.toml` | deviation | `profiles/sm-n950f.json`, `profiles/sm-n950f-measured.json` | none | TOML replaced by JSON. MVP profile was nominal numbers only and had no aux-sensor section. |
| CAL-04 | DOC:3745-3792 Gate 3 | Empirical measured profile for the target phone | partial | `profiles/sm-n950f-measured.json` (ChArUco intrinsics, k1 k2 p1 p2, 32.0 ms readout); the app's default on an SM-N950F (`ReconRunner.defaultProfileName`) | scan 123348 on the phone: board 90.00 deg / 0.9 % anisotropy vs 86.1 deg / 7.5 % with the pinhole profile | Fit RMS 0.162 px, but the run failed its own cx,cy split-half check (4.19 px vs 3.0). Measured on a Note8, not the Note10 DOC targets. Provenance: android-instruments run 155558-d0aa. The twin does not use it. |
| CAL-05 | DOC:3745-3792 Gate 3 | AprilGrid/ChArUco calibration sweep tool | missing | none in this repo (a ChArUco pipeline exists in android-instruments `tools/calib/`) | none | Intrinsics here come from device, profile or spec only. |
| CAL-06 | DOC:3745-3792 Gate 3 | Camera-IMU extrinsics and time offset calibrated against a target | partial | `pipeline.py:55` `imu_in_camera` uses sensor-orientation geometry; `t_d` estimated in VI-BA | `test_ba.py` | Rotation `R_dc` comes from Android axes, not a calibrated extrinsic. |
| CAL-07 | DOC:3745-3792 Gate 3 | Stereo extrinsics (T_C2C0) and metric baseline | partial | `python -m holoscan_core.stereo calib`: ChArUco intrinsics of both halves (starting from measured priors cropped by the header's origins), `stereoCalibrate` with fixed intrinsics, per-pair PnP scatter, bootstrap baseline interval; writes a profile with cameras `2.wide`, `2.tele` and `2.tele_from_2.wide` | `test_stereo.py`: synthetic rig (10.2 mm baseline, measured lens models) recovered to 0.1 mm baseline; corners triangulated from single held-out pairs give the board size within 0.12 %; negative controls (2 % long baseline, offset gate opened, swapped halves) fail | Phone: provisional `profiles/sm-n950f-stereo.json` (11.1 mm baseline, held-out single-pair board size +1.05..+1.40 % median; fits on different subsets differ by up to 4.7 mm along the axis and 0.8 % in tele focal length). Used in the VI-BA as tele observations of tracked features (`core/src/sfm.cpp` stereo rows, `core/src/viba.cpp` accelerometer variance components and kinematic rows, `core/src/recon.cpp`; C++ `test_stereo_ba` + `test_stereo_ba_negative`), then by the stereo scale stage as a check (`stereo_scale`, `core/src/stereo.cpp`; `test_stereo` + `test_stereo_negative`). Raw stereo depths vs the ChArUco plane (`holoscan_stereo_depth` + `stereo_depth_truth`): -1.84 % (st3, 370 mm), -1.11 % (stcal4, 0.5-0.76 m), inside the 5 % gate. Whole reconstruction, stcal4 (IMU scale collapsed): ChArUco path truth -6.37 % with stereo in the VI-BA (+24.5 % with the old global factor), points metric to 0.5 % by the per-point stereo check; still outside the 5 % gate. stcal5 (pose stage used to fail, IMU scale 23.7x off): -2.70 % (95 % -2.95..-2.41), 23 mm path residual over 758 mm, inside the gate. |
| CAL-08 | DOC:3745-3792 Gate 3 | Export to Kalibr/OpenVINS for cross-checking | missing | none | none | |
| CAL-09 | UI Rig & Calib | Calibration view with sliders, invariants, profile JSON preview | partial | `android/app/src/main/assets/scanner_ui.html` (untracked) Calib view | none | Computes invariants and shows JSON; no on-phone calibration capture. |

## 4. Pose, SfM and VIO (POS)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| POS-01 | DOC:17-66 | Feature tracks with gyro-predicted search | done | `python/holoscan_core/tracks.py:39` `track_frames` (KLT) | twin e2e; indirectly `test_ba.py` via synthetic tracks | No standalone unit test for the tracker. |
| POS-02 | DOC:17-66 | Initialisation from gyro rotations | done | `python/holoscan_core/sfm.py:148` `linear_init` | twin e2e | |
| POS-03 | DOC:17-66 | Robust bundle adjustment with outlier rejection | done | `sfm.py:149` (Huber 1.5 px, reject 8 px, Schur elimination) | `test_ba.py::test_visual_jacobian`, `::test_ba_rejects_sliding_tracks` | Sister lesson on sliding tracks applied. |
| POS-04 | DOC:17-66 | Tightly coupled visual-inertial BA | done | `viba.py:125` | `test_ba.py::test_vi_jacobian`, `::test_vi_ba_recovers_scale_and_offset`; twin e2e | Batch, not windowed. |
| POS-05 | DOC:17-66 | Gravity-aligned output frame | done | `pipeline.py:169` via `scale.py:308` | `test_scale.py`; twin rotation gate | |
| POS-06 | DOC:17-66 | Trajectory export | done | `pipeline.py:186` `write_tum`; `recon.json` at :196 | twin e2e reads it | |
| POS-07 | DOC:3745-3792 Gate 4 | All six twin gates pass | partial | `python/holoscan_core/evaluate.py:121` `gate`, `twin_e2e.py` | twin e2e (see table above) | 3 of 3 stored runs pass; not in CI. |
| POS-08 | DOC:3745-3792 Gate 1-4 | Pose quality on a real phone | partial | `python -m holoscan_core.phone_bench` scores a real scan against the printed ChArUco board with a lens-model-free truth (board corners triangulated on the reconstructed path at each row's time): corner RMS, edge scale, per-segment scale, mesh-to-board distance, plus the `charuco_truth` path scale | `python/tests/test_phone_bench.py` (rendered board: true path recovered, a 2 % long path reads 2 %) | Results in `results-phone/sm-n950f/`. Print size not yet measured, and no repeat scans yet (capture protocol handed over), so precision across scans is open. |
| POS-09 | DOC:3745-3792 Gate 3 | Trajectory vs desktop reference (Kalibr/COLMAP) | missing | none | none | |
| POS-10 | DOC:88-130 | COLMAP project export | missing | none | none | Parallax exports COLMAP text; this repo does not. |
| POS-11 | DOC:17-66 | Absolute scale from a marker | implemented | `core/src/marker.cpp` (ArUco 4x4_50/5x5_100 detector without OpenCV, sub-pixel edge-line corners; corners triangulated with rolling-shutter row poses), `marker_scale` in `core/src/recon.cpp`, `docs/scale-marker-60mm.svg`; app default: DICT_4X4_50 id 0, 60 mm | `core/tests/test_marker.cpp` (24 rendered markers <= 0.15 px corner error; 30-36 px markers under up to 5 px of motion blur all found, mean radial error <= 0.1 px, shear <= 0.005 up to 3 px; no detections on clutter; 60 mm edge triangulated to 0.01 %; negative controls `--mirror`, `--corner-bias` must fail); real scan below; truth by `python -m holoscan_core.charuco_truth` | Real SM-N950F scan 123348 (ChArUco board, 14 mm markers), reconstructed on the phone. The truth is ChArUco PnP with the measured lens model, poses matched by frame at the board's row time; the IMU scale alone reads about -9 %, and the gate is 5 %. The current app (measured profile by default, gradient-centroid edges, 22 of 40 markers accepted) gives -0.05 % (95 % -0.48..+0.32). The 0.4.0 app (pinhole profile) gives +0.84 % (95 % +0.40..+1.22); it was first reported as -0.98 % by a truth that matched each frame to the previous frame's pose. Before the edge fix, the measured profile sheared the triangulated squares (diagonal ratio 0.93, 6 of 40 accepted). A residual 0.15-0.2 px inward bias on image-horizontal edges follows the camera's anisotropic blur. The printed board is 0.9 % longer in y than in x. The printed 60 mm marker itself is not yet scanned. |

## 5. Dense, mesh and output (DEN)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| DEN-01 | DOC:17-66 | Census matching cost | done | `core/src/census.cpp` (5x5) | `core/tests/test_sweep.cpp`; Vulkan parity (CMP-01) | |
| DEN-02 | DOC:17-66 | Semi-global aggregation | done | `core/src/sgm.cpp:63` (8 paths, uniqueness test) | `test_sweep.cpp` + `test_sweep_negative` (wrong baseline fails) | |
| DEN-03 | DOC:17-66, 1479-1496 | SGM on rectified (heterogeneous) stereo pairs | deviation | `core/src/sgm.cpp` runs over a multi-view plane sweep, `dense.py:134` (96 depths) | twin e2e | Single camera, so no stereo pair exists (CAP-13). SD documents it. |
| DEN-04 | DOC:17-66 | Texture mask and multi-view consistency filter | done | `dense.py` `texture_mask`; `core/src/dense_fill.cpp` `depth_coarse_to_fine` (mask per pyramid level), `filter_depth_visibility` (>= 2 agree within max(1 %, 1 label), free-space votes), `filter_depth_speckles`; `tsdf.cpp` `carve` | `python/tests/test_dense_mask.py`; `core/tests/test_dense_fill.cpp` + 2 negatives; twin F@10 0.84-0.93 | The old filter (`filter_consistency`, 1 %) stays behind `ReconOptions::dense_visibility = false`. |
| DEN-05 | DOC:17-66, Lean `Tsdf.lean` | Spatial-hash TSDF fusion | done | `core/src/tsdf.cpp` (8^3 blocks, ray integration) | `core/tests/test_tsdf.cpp` + `test_tsdf_negative` | |
| DEN-06 | DOC:17-66 | Marching cubes surface extraction | deviation | `tsdf.cpp:2` marching tetrahedra | `test_tsdf.cpp` | Same result class, different tessellation. |
| DEN-07 | DOC:17-66 | Flash photometric normals, robust (Huber) | partial | `core/src/photometric.cpp:28` `photometric_normal`; host: `python/holoscan_core/flash_ps.py` (Huber IRLS, light at the moving LED, ambient from the unlit neighbours) | `core/tests/test_sensing.cpp` + `test_sensing_negative`; `docs/studies/flash.md` phase 3 | Core solver still plain least squares and unfed: the host study did not show a gain worth porting (see the study). |
| DEN-08 | DOC:17-66 | Fuse normals with depth into the TSDF | missing | none | none | Not attempted: phase 3 normals did not beat the mesh normals (`docs/studies/flash.md`). |
| DEN-09 | DOC:17-66 | 2D Gaussian splatting / `KHR_gaussian_splatting` | missing | `dense.py` `write_glb` writes POSITION/NORMAL/indices only | `test_host_gaps.py` (glb matches ply) | |
| DEN-10 | DOC:3745-3792 Gate 4 | PLY and GLB mesh output | done | `dense.py:17` `write_ply`, `write_glb`; `points.ply`, `mesh.ply`, `mesh.glb`. The app defers `mesh.stl` and `points.step` and writes them on export from the PLY files (`write_deferred_export`, same bytes) | `test_host_gaps.py`; `test_dense_pipeline.cpp` (deferred STL and STEP equal the eager bytes) | |
| DEN-11 | DOC:17-66 | Coloured or textured mesh | implemented (native core; vertex colour, no texture atlas) | Capture: Cb, Cr at one sample per 4 × 4 pixels after the Y plane (`FramePairer.java`, `native_capture.cpp`, header bytes 120–122, `docs/FORMAT.md`). Colour: `core/src/colour.cpp` (multi-view vertex colour with a mesh z-buffer), called from `reconstruct_dense` in `core/src/recon.cpp`. Export: `core/src/ply.cpp` (`red green blue`), `write_glb` in `core/src/export.cpp` (`COLOR_0`). The Python reference (`dense.py:17` `write_ply`) still takes V and F only. | `core/tests/test_colour.cpp` (synthetic checkerboard and occluding sphere, negative control `--no-visibility`, 1-thread hash pair), `python/tests/test_colour.py`, `test_capture_io.py` | Parallax exported coloured point clouds. Not yet scanned in colour on the phone. |
| DEN-12 | DOC:88-377 sim3d gate | Surface accuracy and F-score against ground truth | done | `evaluate.py` (Umeyama at :14, surface metrics, `gate`) | twin e2e | Ground truth is synthetic. |
| DEN-13 | DOC:3745-3792 Gate 4 | On-device reconstruction | missing | none; recon is host Python plus native lib | none | 800-1375 s per twin run on a workstation. |
| DEN-14 | DOC:3745-3792 Gate 4 | Caliper-verified watertight mesh from a real scan | missing | none | none | Needs hardware plus a reference object. `phone_bench` measures the mesh against the board plane (`dense_mesh`), not against a caliper. |

## 6. Compute backends (CMP)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| CMP-01 | DOC:88-377 | Vulkan compute: census kernel with CPU parity | done | `core/vulkan/census5x5.comp`, `vk_census.cpp` (runtime-loaded), committed SPIR-V header | `core/vulkan/test_vk_census.cpp`; `.github/workflows/vulkan.yml` (lavapipe; skipped test counts as failure; regenerate with glslc and re-test) | Built into the app since the sweep backend (CMP-02). |
| CMP-02 | DOC:88-377 | Vulkan stages: rectify, SGM, photometric, TSDF, splat | partial | Rolling-shutter plane-sweep cost + 8-path SGM + WTA on the GPU: `sweep_cost.comp`, `sgm_path.comp`, `sgm_select.comp`, `vk_sweep.cpp`; recon `ReconOptions::sweep`, app `depth_backend` (auto/vulkan/cpu), `holoscan_recon --gpu` | `core/vulkan/test_vk_sweep.cpp` (5 sizes, agree ≥ 0.97, negative control); on-phone `selftest` action (Mali-G71 passes) | Photometric, TSDF and splat stay on the CPU. Census codes are still computed on the CPU and uploaded. `sgm_path.comp` keeps each thread's labels in registers (16 threads per scanline, 4 scanlines per workgroup, one barrier per pixel): 8 paths of 1280x720x96 take 460 ms instead of 970 ms on the Mali-G71, with bit-identical depth maps. |
| CMP-03 | DOC:88-377 | Capability fallbacks (subgroup, float atomics, cooperative matrix) | missing | none (grep for subgroup/atomic/cooperative found nothing) | none | |
| CMP-04 | DOC:1403-1475 | AHardwareBuffer / dma-buf import into Vulkan | missing | none | none | |
| CMP-05 | DOC:1479-1496 | NPU via cooperative matrix / IREE | missing | none | none | Android-hpc lesson: NNAPI deprecated since Android 15 and mobile GPUs lack fp64. Treat as aspirational. |
| CMP-06 | DOC:1479-1496 | Heterogeneous scheduler across CPU, GPU, NPU | partial | depth on Vulkan when the on-phone parity self-test passes on a real GPU, not a software Vulkan device (`depth_backend`, `vk_sweep_auto_ok`); pose stages on the big CPU cores (`parallel.hpp`), parallel and deterministic (Schur elimination, skyline Cholesky, Jacobian, tracker image passes) | `core/tests/test_parallel.cpp` (blocked Cholesky equals the row loop bit for bit; negative control `--reorder` must fail) | No GPU pose stages, no NPU path (the SM-N950F has none). |
| CMP-07 | DOC:88-130 | Portable CPU core building on several OS and arches | partial | `core/` CMake (no dependencies); NDK for 4 Android ABIs (android.yml); Linux x86_64 host (ci.yml `core`); Windows (ci.yml `python`) | ci.yml ctest, android.yml | Desktop targets dropped from CI on 2026-12-03 by user decision (the product is the Android app): no macOS or Linux arm64 build, no ctest on Windows. Python lint and pytest run on Windows only, where the twin runs. |

## 7. Hardware access rings (HAA)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| HAA-01 | DOC:1276-1285 | Ring 2: public SDK/NDK APIs only | done | whole `android/app`; no root use | emulator matrix | MVP was also Ring 2 only. |
| HAA-02 | DOC:1276-1285 | Ring 1: vendor HAL / DirectChannel / fastrpc | missing | none | none | Only DirectChannel is feasible unrooted (FUS-02). |
| HAA-03 | DOC:1276-1285 | Ring 0: mainline Linux, IIO, V4L2 direct sensor access | deviation | none | none | Not possible on stock Android; repo states a vendor-agnostic scope (SD). Do not count as a gap. |
| HAA-04 | DOC:1289-1397 | `haa_core.h` C11 ABI (dma-buf, sync-fence, DirectChannel, IIO, V4L2) | deviation | `core/include/.../c_api.h` exports census, plane sweep, filter, TSDF and capture only | none for the ABI as such; used end to end by twin e2e | MVP's `haa_core.h` is already a smaller version of the DOC ABI; neither exists here. |
| HAA-05 | DOC:3745-3792 Gate 5 | Empirical HAL audit before choosing Ring 1/0 | partial | `DeviceInfo.java` probe, `ScanRunner.java` probe | emulator only | No Note10 probe results exist in the repo. |
| HAA-06 | DOC:1403-1475 | sync-fence and dma-buf paths | missing | none | none | |

## 8. Formal invariants and proofs (FRM)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| FRM-01 | DOC:407-1219 | Lean 4 SE3 and rig chain: `SE3.comp_act`, `SE3.inv_left`, `rig_wide_chain_exact` | done | `lean/ScannerMath/Geometry.lean:161,201,216` | `.github/workflows/lean.yml` (`lake build`) | Core Lean, no Mathlib. |
| FRM-02 | DOC:407-1219 | OIS recovery and depth decoupling: `ois_shift_exact_recovery`, `translation_decouples_across_depth` | done | `Optics.lean:38,57` | lean.yml | |
| FRM-03 | DOC:407-1219 | Stereo bound and depth recovery | done | `Stereo.lean:30,39` | lean.yml | |
| FRM-04 | DOC:407-1219 | Rolling-shutter time monotonic and bounded | done | `RollingShutter.lean:24,38` | lean.yml | |
| FRM-05 | DOC:407-1219 | IMU preintegration invariants | done | `Imu.lean:32,56` | lean.yml | |
| FRM-06 | DOC:407-1219 | Photometric: ambient cancel, Gram PSD, WLS uniqueness | done | `Photometric.lean:22,75,105` | lean.yml | Code path itself is missing (DEN-07). |
| FRM-07 | DOC:407-1219 | TSDF truncation, fixed point, zero-crossing | done | `Tsdf.lean:24,51,65` | lean.yml | |
| FRM-08 | DOC:407-1219 | No `sorry`/`admit`/`native_decide`; axiom audit | done | `lean/AxiomsCheck.lean`; `lean.yml:37-40` grep gate | lean.yml (axioms limited to propext, Quot.sound, Classical.choice) | `lean/README.md` claims 186 theorems; my line-start grep of `theorem`/`lemma` found 99. Not reconciled (counting method may differ). |
| FRM-09 | DOC:407-1219 | Proofs connected to the C++/Python code | missing | none | none | Lean states the maths; nothing proves or tests that `geometry.cpp` or `tsdf.cpp` implements it, apart from numeric unit tests with similar statements. |
| FRM-10 | MVP `tests/test_core_invariants.cpp` | Seven C++ invariant tests (stereo, OIS, rolling shutter, photometric, TSDF, census, MCAP round-trip) | partial | `core/tests/test_sensing.cpp`, `test_sweep.cpp`, `test_tsdf.cpp`, `test_capture.cpp` | ctest in ci.yml | Stereo disparity bound and OIS are tested only on the unused library functions; census and TSDF on real code. |
| FRM-11 | DOC:88-377 | sim3d parity gate (six metrics) | partial | `evaluate.py:121`, `twin_e2e.py` | local twin e2e only | See the gate table. |

## 9. UI and UX (UIX)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| UIX-01 | UI Capture view | Capture view with start, status and HUD | done | `android/app/src/main/assets/scanner_ui.html`; `ScanActivity.java` JS bridge (`startScan`, `deviceReport`, `share`, `lastReport`, `nativeUi`, `appVersion`) | emulator flow (no UI assertion) | UI file untracked. |
| UIX-02 | UI Inspect view | 3D viewer for the mesh | missing | Inspect is reduced to a device and camera capabilities list | none | No renderer on the phone, consistent with DEN-13. |
| UIX-03 | UI Inspect view | Calipers, Z-slice, measuring tools | missing | none | none | |
| UIX-04 | UI Reconstruct view | Reconstruct view with last-scan quality and host recon | partial | `scanner_ui.html` | none | Shows scan quality and instructions for the host; does not run a recon. |
| UIX-05 | UI Rig & Calib view | Calibration controls | partial | see CAL-09 | none | |
| UIX-06 | UI | Dark and daylight themes, left/right-hand layouts | done | `scanner_ui.html` (`data-theme`, `data-hand`) | none | |
| UIX-07 | UI | Touch targets >= 44 px | done | `scanner_ui.html` (min-height 44-48 px) | none | |
| UIX-08 | UI | Container-query responsive layout | deviation | `@media` at 720 px | none | Container queries not used; works on old WebViews. |
| UIX-09 | UI | Flash mode toggle | partial | UI torch on/off; interleave by intent extra only (`ScanActivity.Bridge.setFlash` refuses it) | none | Interleave stays a measurement mode until a consumer helps on phone truth scans. |
| UIX-10 | UI | Thermal simulation panel | missing | none | none | Real status is recorded (CAP-21). |
| UIX-11 | UI | Works without a modern WebView | done | `ScanActivity.java` native fallback UI when no WebView or Chromium < 49 | none | |
| UIX-12 | UI "platform agnostic" | Same UI usable outside the app | partial | DEMO mode when `window.Android` is absent | none | Clearly labelled demo. No desktop wrapper. |
| UIX-13 | UI | Share or export results | partial | `ScanActivity.java:387` text-only ACTION_SEND of reports | none | Shares reports, not meshes or captures. |

## 10. Device-agnostic and compatibility (DEV)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| DEV-01 | DOC:88-130 | Runs across Android versions | done | `android/app/build.gradle.kts` (minSdk 21, targetSdk 35) | `.github/workflows/android.yml:77-82` emulator API 21, 24, 26, 29, 31, 34 (+35 per workflow) x86_64 | Emulator only. |
| DEV-02 | DOC:88-130 | Multiple ABIs | done | build.gradle.kts (armeabi-v7a, arm64-v8a, x86, x86_64) | android.yml manifest checks | No ARM runtime test. |
| DEV-03 | DOC:3745-3792 Gate 1 | Validated on the target phone | missing | none | none | README: not validated on a physical phone. Phone scans are now measured against a board (POS-08), but no gate is evaluated on them. |
| DEV-04 | DOC:3552-3723 | Target device is the Note10 SM-N970F | deviation | profiles and twin are SM-N950F (Note8) | twin e2e | DOC targets the Note10. Note8 (API <= 29) differs: no OIS data API 33, different logical cameras. |
| DEV-05 | DOC:88-377 | Sim matches real phone difficulty | partial | `docs/SPEC_DEVIATIONS.md` | twin e2e | SD says the twin is kinder than a phone; android-instruments has twin physics calibration (gyro, blur, orientation) in memory notes. |
| DEV-06 | DOC:88-130 | Device quirks handled generically | partial | clock offset (CAP-11), skew fallback, intrinsics rescale, AE-lock fallbacks | `test_host_gaps.py` | No vendor-specific handling; none verified on devices. |
| DEV-07 | DOC:88-130 | 16 KB page-size devices | done | `android/app/src/main/cpp/CMakeLists.txt` link options; android.yml zipalign and ELF LOAD alignment | android.yml | |

## 11. Packaging, release and CI (PKG)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| PKG-01 | MVP `build-apk.yml` | CI builds an APK | done | `.github/workflows/android.yml` (debug and release, artifact `holoscan-core-apks`) | android.yml | Gradle NDK 26.1.10909125 (MVP used NDK 27). |
| PKG-02 | MVP | Host verify job before APK | done | ci.yml (core ctest, ruff, pytest `-m "not twin"`) | ci.yml | Jobs are separate workflows, not a gate on the APK build. |
| PKG-03 | DOC | Signed release | deviation | `a07159c` signs release APKs with the debug key | none | Public debug key, so users cannot verify the publisher; fine for GitHub releases, not for F-Droid. |
| PKG-04 | DOC | F-Droid or store metadata | partial | `fastlane/metadata/android/en-US/*` (untracked) | none | No F-Droid recipe in repo. |
| PKG-05 | DOC | Licence | done | `LICENSE` (Apache-2.0) | none | Android-instruments and parallax are GPL-3.0; code cannot move in without a licence decision. |
| PKG-06 | DOC | Issue templates for device reports | done | `.github/ISSUE_TEMPLATE/bug_report`, `device_report`, `config` (untracked) | none | |
| PKG-07 | DOC:88-377 | Twin e2e in CI | missing | `twin_e2e.py` is a local CLI | none | The only evidence of the six gates is local. |
| PKG-08 | DOC:407-1219 | Lean in CI | done | `.github/workflows/lean.yml` | lean.yml | |
| PKG-09 | DOC:88-377 | Vulkan parity in CI | done | `.github/workflows/vulkan.yml` | vulkan.yml | |
| PKG-10 | AGENTS.md | Uncommitted work landed | partial | 17 modified files and several untracked paths in `git status` | none | CI results for the working tree are unknown. |

## 12. Privacy and safety (PRV)

| ID | Source | Requirement | Status | Implementation | Verification | Notes |
|---|---|---|---|---|---|---|
| PRV-01 | DOC:88-130 | No network permission | done | `android/app/src/main/AndroidManifest.xml` (CAMERA, HIGH_SAMPLING_RATE_SENSORS only) | `android.yml:38-48` fails on INTERNET | |
| PRV-02 | DOC:88-130 | No backup of scan data | done | manifest `allowBackup=false` | android.yml (manifest checks) | |
| PRV-03 | DOC:88-130 | Processing stays local | partial | scan on the phone; recon on the host | none | Local, but the user must move captures by hand; on-device recon is missing (DEN-13). |
| PRV-04 | DOC:17-66 | Thermal safety | partial | see CAP-21 | none | |
| PRV-05 | DOC:88-130 | Reports contain device identifiers only the user chooses to share | partial | `ScanActivity.java:387` text share | none | Device report includes model and camera data; the user triggers the share. |

## Sister-repo lessons

Source: READMEs, `docs/plan.md`, `docs/handoff-2026-11-15.md` and unit docs of the owner's repos, read with `gh api` (read-only). The plan states the older seven repos are retired references; android-instruments is the consolidation.

| Repo | Lesson | Applies to | Status in code | Where |
|---|---|---|---|---|
| parallax | Lock exposure, WB, focus; turn OIS, EIS and HAL distortion correction off | CAP-04, CAP-05 | done (AE lock instead of manual) | `CameraCapture.java` |
| parallax | Map factory intrinsics and distortion (`LENS_INTRINSIC_CALIBRATION`, `LENS_DISTORTION`) | CAL-01, CAL-02 | done | `FramePairer.java`, `geom.py` |
| parallax | Rolling-shutter BA with per-row poses | FUS-11 | done | `core/src/geometry.cpp`, `sfm.py` |
| parallax | Skip keyframes while the phone turns fast (gyro blur) | CAP-08, CAP-10 | done on host, not live | `blur.py`, `dense.py:47` |
| parallax | Metric scale from `LENS_POSE_TRANSLATION` or a printed ArUco marker | POS-11, CAL-07 | partial | printed marker implemented (POS-11); a measured wide-tele baseline (ChArUco, not `LENS_POSE_TRANSLATION`) gives the reconstruction scale on rooted SM-N950F stereo captures |
| parallax | Gravity-up export | POS-05 | done | `scale.py:308` |
| parallax | COLMAP export | POS-10 | missing | none |
| parallax | Coloured point cloud export | DEN-11 | implemented (native core) | `points.ply` and `mesh.ply` with `red green blue` |
| parallax | Adapt processing profile to RAM and cores (full / balanced / light) | CAP-22 | done | `processing_profile` in `core/src/recon.cpp` (tier and sweep budget from total RAM; workers = fast cores, `parallel.hpp`) |
| parallax | CI fails any build that adds INTERNET | PRV-01 | done | `android.yml:38-48` |
| parallax | CI thresholds were 10 to 40 times looser than README claims (plan finding) | POS-07, FRM-11 | partial | gates are fixed in `docs/UNITS.md`; one run fails t_d at 0.609 ms against 0.5 |
| android-instruments | A unit is done when its test passes in CI; "works on the phone" only when a results file says so | whole matrix | partial | CI exists for core/Lean/Vulkan; no `results/` folder here; hardware claims are all missing |
| android-instruments | Negative controls must fail | FRM-10, DEN-02, DEN-05 | done | `core/tests/CMakeLists.txt` (`*_negative`, WILL_FAIL) |
| android-instruments | The oracle must not share code with the thing under test | DEN-12, POS-07 | partial | twin renders with its own scene code; shares the camera model with the reconstruction |
| android-instruments | Metric scale from ChArUco, never from nominal baselines | CAL-05, CAL-07 | partial | measured profile imported (CAL-04); `charuco_truth` (scan metric truth) and `stereo calib` (wide-tele baseline from a ChArUco board) |
| android-instruments | OpenCV 4.13 CharucoDetector returns corners +0.5 px off; run one cornerSubPix pass | CAL-05, POS-11 | adopted differently | The marker detector here fits lines to the edge step instead of refining corners. On scan 123348 its corners fit the board geometry with 0.52 px homography RMS and -0.13 px radial bias against OpenCV ArUco + cornerSubPix at 0.78 px and -0.53 px |
| android-instruments | Camera 0 AF reports 0.82 D too far and repeats only to 0.2 D | CAP-04, FUS-15 | missing (focus distance used nowhere) | none |
| android-instruments | Printer driver rescales prints (0.947 measured); use measured board size as truth | CAL-05 | n/a | none |
| android-instruments | Third-party dual physical streams on logical camera were never proven; Note10 reports no `lens.poseTranslation` or `intrinsicCalibration` | CAP-13, CAL-07 | missing | none; confirms Gate 2 is a real risk |
| android-instruments | Note8 telephoto needs HAL1 bridge and root | HAA-02, HAA-03 | adopted (consumer only) | The bridge stays in android-instruments (GPL); holoscan-core consumes its stereo stream through the public camera API and reimplements the header decoder from the documented layout (`stereo.py`) |
| android-instruments | Keep files under 400 lines, functions under 60; core free of Android/JNI | maintainability | partial | `core/` is Android-free; size limits not enforced here |
| android-hpc | Verify every backend against an fp64 CPU reference | CMP-01 | done for census (CPU parity) | `test_vk_census.cpp` |
| android-hpc | CI on lavapipe; skip must fail | CMP-01 | done | `vulkan.yml` |
| android-hpc | OpenCL must be dlopen-ed; needs `<uses-native-library>` on Android 12+ | CMP-06 | missing | none |
| android-hpc | NNAPI deprecated since Android 15; "nnapi-reference" is a CPU | CMP-05 | missing, treat as deviation | none |
| android-hpc | Sign CI builds with one public debug key so updates install over each other | PKG-03 | done | `a07159c` |
| android-hpc | Pin workers only on big.LITTLE; GPU timestamp queries | CAP-23 | adopted differently | Pinning is in `parallel.hpp`. android-hpc's rule (cores at >= 70 % of the best frequency are big) counts the SM-N950F's A53s (73 % of the clock, 3.5x slower) as big, so the rule here drops the slowest tier. No GPU timestamp queries (on Mali they are unreliable per android-hpc). |
| android-multicam | Pick stereo pair as two physical sub-cameras sharing a YUV size | CAP-13 | missing | none |
| android-multicam | If camera clock is not REALTIME, estimate the gyro/camera offset once per run | CAP-11 | done | `pipeline.py:73` |
| android-multicam | Size the output region from device RAM | CAP-22 | adopted differently | the plane-sweep cost volume (depth labels) is sized from the total RAM (`processing_profile`); the TSDF region is not capped |
| android-multicam | Handheld motion from gyro plus depth centroid is "not SLAM-grade" | FUS-16 | n/a | batch VI-BA is stronger |
| android-multicam | Imported `stereo_calibration.json` takes priority over lens pose | CAL-07 | missing | none |
| floss-android-microscope | Outputs were fabricated (constant "SNR gain", GLES labelled Vulkan, NNAPI that was not); retire | honesty of reports | partial | The selftest reports the measured Vulkan device and CPU/GPU parity, or the error, never a claimed backend |
| floss-android-microscope | A single 807-line C++ god-file mixing JNI and maths cannot be tested | structure | done | `core/` separate from `android/app/.../cpp` |
| neural-enhance-bench | No neural network inside; PSNR measured against its own input | metric hygiene | done | `evaluate.py` compares to independent ground truth |
| neural-enhance-bench | Overlapping tiles with Hann blending for memory-safe inference | CMP-05 | missing | no neural stage exists |
| sfm-snr-mfsr | One 1,864-line file duplicated; README headers did not exist | repo hygiene | done | `docs/ARCHITECTURE.md` matches layout |
| sfm-snr-mfsr | Adjoint test ran against its own copy of the operator | FRM-09 | partial | Jacobian tests in `test_ba.py` use the shipped code |
| sfm-snr-mfsr | Denoise before SfM adds +65 to +87 % triangulated landmarks (claim in README, not independently tested) | POS-01 | missing | no pre-filter before tracking; unverified claim |
| android-microscope | Gyro "wait to settle" after shutter press | CAP-09 | done | `ScanRunner.java:184` |
| android-microscope | Pure-logic imaging package unit-tested on the JVM | structure | done | `core/` + `python/tests` |
| android-microscope | CI fails any build that adds INTERNET | PRV-01 | done | `android.yml` |
| android-microscope | Scale bar approximate until calibrated; AF calibration is poor | CAP-04 | n/a | |

## Top gaps by value

Each is a missing or partial row. Size: S under 2 days, M under 2 weeks, L over 2 weeks.

1. **DEV-03 / POS-08 / DEN-14: nothing is validated on a physical phone.** Every number comes from a simulator or an emulator, and the README says so. DOC Gate 1 is unmet. A 10-second capture from a real phone read through the existing host pipeline would turn a lot of "done" rows into evidence. Size: M.
2. **POS-07 / PKG-07: the six-gate result is not reproducible or stable.** One of three stored runs passes; t_d is 0.609 ms against 0.5 on seed 11; seed 7 fails rot and accuracy; twin e2e is not in CI. Fixing this protects every claim about the pose stage. Size: M (a reduced-size twin e2e in CI is S to M; stabilising `t_d` across seeds is the harder part).
3. **CAP-13 / CAL-07: no concurrent wide + ultra-wide capture.** The single largest design feature (metric baseline, stereo depth, Gate 2) is absent, and the owner's own sister lessons say third-party dual streams were never proven. Size: L.
4. **CAP-14 / DEN-07 / DEN-08: flash photometric stereo has no capture path, no robust solver and no fusion.** The library function and Lean proofs exist, but nothing feeds or consumes them. Size: L.
5. **DEN-13 / CMP-02: reconstruction runs only on the host and Vulkan covers only the census kernel.** A scan cannot become a mesh on the phone; Gate 4 and the "no cloud, local" promise depend on this. Size: L.
6. **FUS-16 / FUS-17 / FUS-18: no real-time or windowed VIO, no loop closure.** The pipeline is a batch solve taking minutes to tens of minutes; live feedback and drift control are not possible. Size: L.
7. **CAL-05 / CAL-04: no on-repo calibration tool and the measured profile fails its own check.** Intrinsics from the profile have a principal point uncertain by a few pixels, and the readout time is estimated online only when a scan makes it observable (FUS-13). Size: M.
8. **CAP-04 / FUS-15: exposure is AE-locked rather than manual, and focus is held at a fixed distance (where the camera has manual focus) but not modelled.** Sister repo data shows AF reporting errors of 0.8 diopter on the Note8, which silently moves intrinsics. Size: S to M.
9. **CAP-10 / CAP-21: live keyframe selection and thermal control exist only as unused library code or logged status.** Both are small to wire in (`GyroBlurGate`, `KeyframeSelector` are tested already). Size: S.
10. **FUS-02 / FUS-04: no IMU DirectChannel, no magnetometer or barometer.** DirectChannel gives sustained high-rate gyro timing; mag/baro would help heading and height drift. Size: M.

Close calls left out of the top ten: DEN-09 (splatting) and CMP-05 (NPU) are aspirational with low evidence of value; POS-10 (COLMAP export) is S and would unlock desktop cross-checks; PKG-03 (debug-key signing) matters before any F-Droid submission.

## What I could not read or verify

- `android/app/src/main/cpp/jni_bridge.cpp`, `android/app/src/main/cpp/native_capture.cpp` (only grepped), `FrameHeader.java`, `ScanParams.java`, `Report.java` were not read in full.
- The Lean code body (DOC lines ~700-1180) and the MVP code body (DOC lines ~1550-3540) were skipped as duplicates of `lean/` and the extracted zip; theorem names were confirmed by grep in the repo's Lean files.
- `lean/README.md` says 186 theorems; my grep found 99 line-start `theorem`/`lemma` declarations. Not reconciled.
- Whether `docs/SPEC_DEVIATIONS.md` is stale against the uncommitted distortion work (it still says "no distortion" in the twin section) was not resolved.
- Seed 7 as "pre-fix" is an inference from file dates and content, not verified. The remark in the user's memory that seeds 7/42 were fixed in sim3d (a139894) concerns another repo and was not checked.
- Sister repos were read via README, `docs/plan.md`, handoff and a handful of unit docs only; source code and CI of those repos were not opened.
- No emulator, CI run, build or test was executed; "verified" always refers to the existence and content of a test or job file, plus the stored twin JSON, not a fresh pass.
