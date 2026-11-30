# Changelog

## Unreleased

- Exposure cap: hand-held scans blurred at the ~20 ms indoor exposure AE picks. After AE converges, a longer exposure is replaced by a manual one at 4 ms (`--es exposure_cap_us N`, 0 = off) with ISO raised by the same factor, up to the sensor's maximum. Needs MANUAL_SENSOR; otherwise AE is locked as before. The session's `controls.exposure` records the mode, the AE values, the manual values and any brightness shortfall. On the SM-N950F, a static desk scene: AE chose 20 ms at ISO 125, the cap gave 4 ms at ISO 625 with no shortfall. Mean luma was 129.6 vs 128.5, and temporal noise 1.6 vs 3.2 DN (SNR 87 vs 43). Blur per unit rotation is 5x lower.
- `dualprobe` action: opens several cameras at once (`--es camera 0,2`) and reports per-camera frame rate and frame-time sync. On the SM-N950F the wide and telephoto cannot stream together: the HAL declares them conflicting, and with that lifted the ISP firmware fails to build a second chain (details in android-instruments `docs/units/camera-bridge.md`).
- Every pose sensor is recorded, not just one gyro and one accelerometer. Alongside the primaries (gyro 16 else 4, accel 1 else 35) the capture now holds every other stream the phone has of: gyroscope (4), uncalibrated accelerometer (35), magnetometer (14, 2), barometer (6), game rotation vector (15), rotation vector (11), each at its fastest rate. The report's `imu.extras` lists them. On the SM-N950F: 2 kHz of gyro/accel across four streams, magnetometers and rotation vectors at 100 Hz, barometer at 10 Hz, about 2,400 events/s with no drops.
- Reconstruction option `accel`: `"uncal"` builds the pose from the uncalibrated accelerometer (35) instead of the calibrated one (1). Use `holoscan_recon --accel uncal` or the headless `--es accel uncal`. `recon.json` records the streams used under `imu_types`.
- `imulog` action: logs every pose sensor with no camera into `imu_<run>.mcap`, for a static Allan-variance noise model or a six-face accelerometer calibration. `duration_ms` now goes up to 4 h. First 20 s on the SM-N950F lying still:
  - The calibrated and uncalibrated accelerometer streams are identical; the driver's bias estimate is 0.002 m/s². Choosing one over the other cannot explain the 9 % scale error.
  - |a| at rest reads 10.124 m/s² against a local g of about 9.812, which is 3.2 % high. It is a scale factor or a bias along gravity; a six-face tumble separates the two.
  - The gyro's driver bias is (0.025, −0.010, −0.010) rad/s, and the noise std at 500 Hz is 0.0016 rad/s.
- `python -m holoscan_core.imucal imu_<run>.mcap --g <local g>` analyses an `imulog` capture:
  - Allan deviation per axis, giving the noise density and the bias instability.
  - Static-pose detection.
  - A six-face accelerometer fit: per-axis scale factor and bias with |diag(k)(a − b)| = g.
  - From the 20 s log: gyro about 8×10⁻⁵ rad/s/√Hz, accel about 7.5×10⁻⁴ m/s²/√Hz. The bias instability needs the hour-long log.

## 0.3.3 (2026-11-30)

- Every scan now gets reconstructed. A scan finished while another one was reconstructing used to get only a short "a reconstruction is already running" toast and was then dropped. This turned up in the first real desk test: three scans in a row, only the first reconstructed on the phone. The app now queues reconstructions on its single reconstruction thread and runs them in order.
  - Headless `--es action reconstruct` requests queue the same way instead of failing.
  - A UI request for a run that is already waiting or running is not queued twice.
  - Cancelling the running reconstruction moves on to the next queued one.
  - Progress and done events carry `run` and `queued`. A new `onReconQueued` event updates the count as soon as a scan joins the queue. The Reconstruct view shows "Run <id>: … | N more queued" and stays busy between queued runs. After a failed run it shows the error instead of the last progress message.
- The first metric check on a real scan measured the scale 9 % low (12 % with the factory lens profile) against a ChArUco board, which fails the 5 % gate. It is not fixed in this release; see "Not yet" in the release notes.

## 0.3.2 (2026-11-30)

- Aiming preview: the scanner UI now shows the live camera picture while idle (it used to open the camera only once a scan started, despite the class doc's "live preview"). It is a preview-only Camera2 session (`IdlePreview`), sized like the UI scan's stream so the picture does not jump at record. It hands the camera to the scan, blocking until the device is released, and reopens after the scan. It also closes when the app goes to the background. Checked on the SM-N950F: the camera releases and reopens around a UI scan and around a headless adb scan, both in the same second. The scan was 303 frames, 0 dropped, `1280x720+preview ok`, AE and AF locked. Home releases the camera and returning reopens it.
- Torch while aiming: the flash pill now drives the idle preview too, so you aim under the light you will scan with.
- Fixed: once the torch was on, the UI could not turn it off. The cycle went torch → photometric, the app refuses photometric (not implemented), telemetry kept reporting torch, so every tap landed on photometric again. The pill now toggles off ↔ torch.
- The preview fills the view with a centre crop instead of stretching the buffer, and is rotated back for landscape displays. On the Note8 the view (1440×2564) is within 0.2 % of the buffer aspect, so nothing visible changes there.

## 0.3.1 (2026-11-30)

First test on the physical SM-N950F. Every UI scan failed to reconstruct on the phone, silently: the UI records 1280×720 (16:9), the bundled profile is 1440×1080 (4:3), and the core refused the aspect mismatch. The twin and CI only ever used 4:3 captures.

- Intrinsics: a stream whose aspect differs from the profile's frame is the profile's centre band (Camera2 crop rule), in the C++ core and the Python reference; the spec-sheet fallback uses the cropped sensor side too. Measured on the phone: the ChArUco corners of a 1280×720 stream map onto a 1440×1080 stream of the same static pose by this rule with 0.24 px RMS (two 1440×1080 captures agree to 0.19 px; a full-frame stretch is 63 px off).
- Rolling-shutter timing: Camera2 reports timestamp and skew for the whole sensor active array, so the phone reports 32.0 ms skew for 1440×1080 and 1280×720 alike. For a cropped stream the timestamp now moves to the band's first row and the skew shrinks to the band (`recon.json` `rolling_shutter.crop_timing`). On a twin capture cropped the way the HAL crops it, the t_d error was 1.27 ms (gate 0.5 ms) with the intrinsics fix alone and is 0.018 ms with this (native) / 0.013 ms (Python); all six gates pass. On a real 16:9 phone scan it lowers the reprojection RMS (0.128 → 0.123 px) and the inertial χ², and moves t_d by 3.99 ms (predicted 4.01 ms).
- The twin writes the same full-array timing for non-4:3 streams, so it models the phone.
- A reconstruction always leaves `recon_<run>/status.json`, and the HUD's failure toast includes the reason.
- 4:3 captures are unchanged (bit-identical trajectory and mesh on the s7 twin capture).
- Also checked: the phone's raw gyro bias (25.6 mrad/s, ten times the twin's) does not hurt. Injected into the twin capture, the bundle adjustment recovers it to within 1.3 mrad/s and all gates still pass.

## 0.3.0 (2026-11-29)

The phone now reconstructs on its own: the pose stage, plane sweep, TSDF mesh and exports run in the C++ core, and the app runs them right after a scan.

Core (C++):

- Native pose stage ported from the Python reference: gyro attitude, gyro-predicted pyramidal KLT (OpenCV-equivalent Shi-Tomasi and Bouguet LK without OpenCV), linear init, rolling-shutter LM bundle adjustment, scale, tightly coupled VI-BA. `holoscan_recon` CLI and `holoscan_core::run_recon` (progress, log, cancel).
- Exports: `mesh.glb`, `mesh.ply`, `points.ply`, `points.step` (ISO 10303-21 point set, mm), `trajectory.tum`, `recon.json` (with mesh bounding box and depth planes used).
- Memory budget option caps the depth-sweep cost volume (width × height × depths × 7 bytes) by lowering the number of depth planes.
- Twin gates (native CLI, full dense) pass on all four stored captures, no gate relaxed: worst ATE 0.60 mm, scale 1.66 %, rotation 0.92°, t_d 0.05 ms, accuracy 6.1 mm, F@10 0.90. Tracker parity fix: LK derivative windows read zeros outside the image (as OpenCV pads them); reflected derivatives had made iterations diverge near the border and cost ~10 % of tracks (s23 rotation 1.38° → 0.79°).

App (versionCode 3):

- On-device reconstruction after each UI scan (JNI `reconstruct`/`cancelRecon`), with live stage progress, a thermal pause while the phone is SEVERE or hotter (API 29+) and a depth-sweep memory budget of 40 % of available RAM. Headless: `--es action reconstruct --es run_id R --es source_run S [--es profile <model>]` writes `report_R.json`; `profile` picks a bundled rig profile for a capture made on another phone (a missing one fails the run instead of falling back to estimated intrinsics).
- HUD: pause/resume/reset of a recording, torch, reconstruction progress and result, mesh viewer loading the phone's own `mesh.glb` through the bridge (no file or network access for the WebView), rig profile card.
- Export through the share sheet (glb, ply, STEP points, MCAP, report) via a read-only, non-exported content provider. Still no INTERNET permission and no androidx.
- Bundled rig profiles (`profiles/<model>.json`); intrinsics from them are flagged as a factory model, not a per-unit calibration.
- Photometric flash capture is not implemented; the UI is told so.

Twin: the app model gains the `reconstruct` action (runs the same C++ core on the host; it does not execute the APK). CI emulators (API 24–35) reconstruct their own scan (the emulator camera gives too little baseline, so an honest dense error passes; a crash, missing report or JNI link error fails), then reconstruct a twin SM-N950F capture (release `fixtures-v1`, sha256-pinned) on the device and must match the host reconstruction of it (scale within 3 %, bounding box within 10 %, > 200k faces).

Verification: CI emulators API 24–35 reconstruct the twin fixture on the device with results equal to the host's (555,356 faces, scale 0.392578, 98–166 s per run); full twin e2e of this APK passes all six gates (seed 7: ATE 0.81 mm, scale 0.18 %, rotation 0.90°, t_d 0.017 ms, accuracy 4.5 mm, F@10 0.957; `results-twin/e2e-0.3.0-s7`). Not validated on a physical phone.

## 0.2.0 (2026-11-29)

First HoloScan Core release, seeded from android-3dscan 0.2.0 with its history. Renamed throughout: app id `io.github.foadsf.holoscan`, Python package `holoscan_core`, command `holoscan-core`, MCAP profile `holoscan_core` (android-3dscan `scan3d` captures still load), C ABI prefix `hsc_`, report schema `holoscan_core.report/1`. Added `docs/TRACEABILITY.md`.

Changes since android-3dscan 0.1.0:

App (versionCode 2):

- Scanner HUD: the UI prototype adapted as a bundled WebView page over the camera preview, with live telemetry (gyro rate, predicted blur, exposure, ISO, frames) and a result card (including thermal state). Native fallback screen when the WebView is missing or older than Chromium 49.
- Steady-start gate: recording waits until the gyro stays below 0.05 rad/s for 500 ms (3 s timeout); the report says whether it passed.
- Per-frame `gyro_norm_rad_s` is the mean bias-corrected rate over the frame's exposure and readout; frames predicted to blur by more than 1 px are counted.
- AWB lock next to AE and AF lock; OIS requested off where possible; applied OIS, noise-reduction and edge modes, exposure and ISO reported.
- Lens distortion, focus-distance calibration, capabilities, OIS modes, lock availability and physical camera ids in the device report.
- Camera-to-boottime clock offset estimated for `UNKNOWN` timestamp sources.
- Capture-size fallback when the requested stream combination fails; thermal status at start and end.
- Launcher icon (adaptive on API 26+, layer list below); F-Droid metadata; issue templates for device reports.
- Guarded API 23 camera keys that were read unguarded on API 21/22.

Host:

- Undistortion of tracks and keyframes (Brown–Conrady, Android coefficient order), with tests.
- Blur-aware keyframe selection; clock-offset handling; rolling-shutter skew fallback; warnings in `recon.json`.
- `mesh.glb` (binary glTF 2.0) next to `mesh.ply`.
- Measured SM-N950F rig profile (`profiles/sm-n950f-measured.json`); it fails its own principal-point split-half check and is not the default.
- Twin model follows the new app contract.

Verification: all six gates pass on three stored twin captures re-reconstructed with this code (`results-twin/regression-0.2.0.json`). Not validated on a physical phone.

## 0.1.0 (2026-11-28)

First release: capture app (API 21–35, four ABIs), C++ core with optional Vulkan, Python reconstruction, Lean proofs, twin end-to-end passing all six gates.
