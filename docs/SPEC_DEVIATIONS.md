# Deviations from the source design

HoloScan Core started from three inputs: a design conversation ("Android Smartphone 3D Scanning Algorithms"), an MVP archive targeting one phone (`holoscan-core-mvp-sm-n970f.zip`, Samsung Galaxy Note10, Exynos 9825, arm64 only, API 31) and a platform-agnostic UI prototype. This file lists where the implementation differs from them and why. Items marked **open** are known gaps. [TRACEABILITY.md](TRACEABILITY.md) goes requirement by requirement.

## Scope and naming

| Source | Here | Why |
|---|---|---|
| Name "HoloScan" | Project "HoloScan Core"; Python package `holoscan_core`, command `holoscan-core`, app id `io.github.foadsf.holoscan` | NVIDIA's Holoscan SDK owns `holoscan` on PyPI and as a command; the suffixed names avoid a clash |
| One phone (SM-N970F), arm64-v8a, API 31 | minSdk 21 (Android 5.0) to targetSdk 35, ABIs arm64-v8a, armeabi-v7a, x86, x86_64, 16 KB page aligned | The goal is as many Android versions and devices as possible, vendor and architecture agnostic |
| `rig_profile.toml` | `profiles/*.json` | No TOML parser in the Python standard library before 3.11 and none in the NDK; JSON needs no dependency on either side |
| Kotlin + WebView HUD + touch overlay | Java; the HUD is the UI prototype adapted as a local asset (`assets/scanner_ui.html`) in a WebView over the camera preview, fed by a JS bridge (telemetry every 200 ms, final report). A native status line and button replace it when the WebView is missing or too old (no CSS variables, Chromium < 49) | No Kotlin runtime or AndroidX dependency. The page is bundled and loads nothing remote, so the app still has no INTERNET permission |
| Signed APK in CI | Debug and release-unsigned APKs | A FLOSS repository cannot hold a release key; users sign their own builds |

## Capture path

| Source | Here | Why |
|---|---|---|
| "3-ring" access: Ring 0/1 kernel IIO and vendor HALs, Ring 2 public APIs | Public SDK/NDK only (Camera2, `ASensorManager`) | Kernel IIO nodes and vendor HALs need root or a vendor signature and differ per device; they defeat vendor agnosticism. Nothing in the pipeline depends on them |
| Sensor direct channel (`ASensorDirectChannel`, shared memory) | `ASensorEventQueue` on a dedicated looper thread at the sensor's minimum delay (the manifest declares `HIGH_SAMPLING_RATE_SENSORS`, which API 31+ requires above 200 Hz) | The direct channel is optional and unsupported on many devices; the queue works on every API level. **Open**: optional direct channel where available |
| Simultaneous multi-camera (logical camera, wide + ultrawide stereo) | One stream per scan. The default scan records wide \| tele stereo where a phone delivers both cameras in one stream and a stereo calibration for its model ships (rooted SM-N950F with android-instruments' camera shim: camera 2, 1440×1080); everywhere else it records camera 0 alone. The report's `capture_mode` gives the choice and the reason | Concurrent physical streams are vendor-specific (`LOGICAL_MULTI_CAMERA` support varies), the SM-N950F's HAL refuses them (`dualprobe`), and the extrinsic calibration they need is not available generically. **Open**: multi-camera capture where `getConcurrentCameraIds` allows it |
| Zero-copy `AHardwareBuffer` frames | The Y plane is copied once into a bounded native queue (12 slots) | `AImageReader` with hardware buffers needs API 26; one copy of the luma plane is cheap and keeps API 21 support. A full queue drops and counts frames; the camera callback never blocks |
| Gyro blur gate (drop frames above a rate threshold) | Every frame is recorded with `gyro_norm_rad_s` (mean bias-corrected rate over its exposure and readout); the app counts frames whose predicted blur exceeds 1 px and the HUD shows it live; the host drops them from keyframe selection | Dropping on the phone loses data irrecoverably; the threshold depends on exposure and resolution |
| Steady start | The scan waits (up to a timeout) until the gyro rate stays below 0.05 rad/s for 500 ms, and reports whether it passed | Starting while the phone still swings wastes the first second of frames |
| Manual exposure | AE and AWB are locked after convergence (exposure time and ISO are then recorded per frame) rather than set manually. Focus is manual where the camera allows it: AF runs once, then its distance is held with AF off (`session.json` `controls.focus`, docs/FORMAT.md); other cameras keep the AF lock. The focus distance is not used to correct intrinsics | Manual sensor control is `MANUAL_SENSOR`-only and its ranges vary; locking after convergence works on every LIMITED device. **Open**: manual mode where available |
| OIS compensation | OIS is requested off where the device allows it and the applied OIS, noise-reduction and edge modes are reported; OIS shifts are recorded (API 33+) but not used | Units and sign of `OisSample` shifts vary across devices; using them without per-device validation would add error. **Open** |
| Frames before AE/AF convergence | Not recorded: recording starts after the lock settles. The report's `duration_ms` is the requested value; `recorded_ms` is measured | Exposure changes break photometric consistency for dense matching |
| Intrinsics | `LENS_INTRINSIC_CALIBRATION` (API 23+) rescaled to the payload assuming a centred crop of the pre-correction active array, else a rig profile, else a spec-sheet estimate | Many phones (including the SM-N950F) publish no calibration. **Open**: a calibration tool; the measured SM-N950F profile in `profiles/` fails its own split-half check on the principal point (4.2 px > 3 px) |
| Lens distortion | `LENS_DISTORTION` (API 28+, else `LENS_RADIAL_DISTORTION`) is recorded and the host undistorts tracks and keyframes (Brown–Conrady, Android coefficient order) | Wide phone lenses distort by several pixels at the edges |
| Camera clock | The timestamp source is recorded; for an `UNKNOWN` source the app estimates the camera-to-boottime offset as the minimum of arrival minus stamp and reports it | Many devices stamp frames on a clock other than the sensor clock |
| Front cameras | `R_dc` derived for `LENS_FACING_FRONT` | **Open**: not verified on hardware |
| Magnetometer, barometer, flash photometric stereo, on-device reconstruction | Flash: the interleaved lit/unlit capture exists (opt-in, `docs/studies/flash.md`); photometric normals are a host study only. Others not implemented | **Open**: the design proposes them as extras; none is needed for the metric mesh |

## Reconstruction

| Source | Here | Why |
|---|---|---|
| Tightly coupled VIO (filter or sliding window) | Offline batch: gyro attitude, rolling-shutter SfM with gyro rotations, a loosely coupled accelerometer scale as the initial value, then one tightly coupled visual-inertial bundle adjustment (pixels and preintegrated accelerometer rows share the camera centres) | The capture is processed after the scan, so a batch solution is both simpler and more accurate than a real-time filter |
| SGM on rectified stereo pairs | SGM (Census 5×5 cost, 8 paths) over the depth labels of a multi-view plane sweep that projects with per-row rolling-shutter poses, run at full, 1/2 and 1/4 resolution, each with a noise-relative texture mask at its own scale (coarse depths fill the full-resolution holes where they agree with the finer ones), then a multi-view visibility filter (agreement with ≥ 2 of ±3 neighbouring keyframes within max(1 %, one sweep label), outvoted by views that see past the depth), a speckle filter and free-space carving in the TSDF | Rectification assumes global-shutter pinhole pairs; a phone moving during readout breaks that assumption |
| Marching cubes | Marching tetrahedra on a voxel-hash TSDF | No case tables (which are a common source of transcription bugs), watertight by construction |
| Camera-IMU lever arm | Assumed zero | 1–2 cm on a phone; it biases the accelerometer by ω²r, negligible at handheld rates ([UNITS.md](UNITS.md)) |
| Windowed VIO with loop closure | One global batch per scan | A scan is a few tens of seconds; a global batch has no drift to close. **Open** for long scans |
| Mesh output | `mesh.ply`, `mesh.glb` (binary glTF 2.0) and `mesh.stl` (binary STL, mm), written without dependencies | glTF is what viewers and web pages load directly; STL is what slicers and CAD import |
| Camera centre of a rolling-shutter row | Visual-only BA: linear interpolation between frame anchors. VI-BA: the row's frame anchor plus the accelerometer-integrated displacement within the frame | Hand tremor (6–12 Hz) is sampled at ~3 points per period by 30 fps anchors, so no interpolation follows it; BA then inflates the anchors' high-frequency motion and a scale fitted to those positions comes out 9–11 % low on synthetic data and 10–30 % low on the twin, worse the better BA converges. The accelerometer measures that motion directly |
| Scale from accelerometer | Initial value: maximum-likelihood fit with the visual positions as noisy measurements of a free trajectory (variance-component estimation). Final: the VI-BA, with its posterior standard deviation reported | Regressing the accelerometer on visual displacements is an errors-in-variables problem that attenuates the scale |
| Scale from a printed marker (Parallax: OpenCV ArUco) | Own ArUco DICT_4X4_50/5X5_100 detector (no OpenCV dependency): its corners are intersections of lines fitted to the edge step. Each corner is triangulated from all views with the rolling-shutter row poses, and the scale is the known edge over the triangulated edge. It replaces the IMU scale when a marker passes the shape checks; `recon.json` keeps both (`scale`, `marker_scale`, `scale_source`) | OpenCV is not in the core's dependencies. Its ArUco corners on the real ChArUco scans sat 0.5 px inside the marker, which is a 2–4 % size bias on a small marker |
| Camera-IMU offset `t_d` | Estimated inside the VI-BA (preintegrated terms linearised in `t_d`), with a weak 50 ms prior | From images alone `t_d` is nearly unobservable: per-frame positions absorb it, and under constant attitude it is exactly unobservable. The accelerometer rows make it observable |
| Bundle adjustment solver | Levenberg–Marquardt with analytic Jacobians (forward differences only for `b_g`, `t_d`), Huber IRLS on 2-D pixel errors, points eliminated by Schur complement, track-level outlier rejection (σ-relative thresholds, a track goes when > 10 % of its observations are outliers) | A generic trust-region solver with finite-difference sparse Jacobians reported convergence while barely moving from its start |

## Verification

| Source | Here |
|---|---|
| "Verified" C++ invariants compiled in the sandbox | Core unit tests in CI on Linux x86_64; the NDK build, JVM unit tests and on-device tests on emulators API 21–35 (android.yml); Vulkan parity on lavapipe. Desktop targets (macOS, Linux arm64, Windows core tests) were dropped on 2026-12-03 by user decision: the product is the Android app, and Windows stays only for the twin and host tools |
| Lean 4 skeleton (never run by its author, imported Mathlib) | Core Lean only, no Mathlib; every theorem builds, a grep gate rejects `sorry`/`admit`/`axiom`/`native_decide`, and an axiom audit allows only `propext`, `Quot.sound`, `Classical.choice` ([lean/README.md](../lean/README.md)) |
| Vulkan probe on a Mali-G76 | Vulkan 1.0 compute loaded at run time; bit-exact parity of the GPU and CPU Census 5×5 on Mesa lavapipe in CI, with a negative control that must fail. The plane sweep + SGM runs on the GPU in the app (Mali-G71 on the SM-N950F, parity self-test on the phone) and on host GPUs; fp32 on the GPU, so parity is ≥ 97 % of pixels within 1 % depth rather than bit-exact |
| Tests on the phone | The sim3d SM-N950F digital twin over real adb (install, intents, files, pull), plus Android emulators API 21–35 in CI. **Open**: no physical-phone validation yet |

## The twin is kinder than a phone

The twin is a model of the phone's cameras, IMU and this app's capture behaviour (`python/holoscan_core/twin_app.py`), served over the adb protocol. It does not run Android and does not execute the APK: the installed APK is checked and stored, and the model writes the files the real app would write. The APK's own code runs only on emulators (CI) and phones. A twin pass shows that the reconstruction, file formats and host flows work end to end. It does not show the accuracy of a physical phone. In particular:

- **Resolution**: `holoscan-core twin-e2e` renders 640×480 (CPU ray tracer); the app records 1280×720. At 320×240 the per-frame hand tremor (~0.9 px) falls below the tracking noise (~1.2 px), and the accelerometer scale comes out 12–17 % low.
- **Scene**: a textured synthetic object with ideal Lambertian shading; no specular highlights, no auto-exposure drift. The SM-N950F profile publishes no distortion, so the undistortion path is tested on synthetic data only.
- **Motion**: a helical orbit (one loop in 20 s) with multi-sine tremor at 5.9–11.3 Hz; real hands are broadband and less regular.
- **IMU**: modelled bias, noise, misalignment and scale; no temperature drift, no sensor-hub batching jitter.
- **Timing**: an injected 3 ms camera-IMU offset; real offsets can be larger and drift.
