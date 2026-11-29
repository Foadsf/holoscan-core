# Changelog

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
