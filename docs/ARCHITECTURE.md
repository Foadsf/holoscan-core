# Architecture

holoscan-core splits scanning into a thin, portable capture step on the phone and a heavier reconstruction step that runs wherever there is compute (a laptop today; the C++ core is built to move on-device later).

```
phone (android/)                          host (python/ + core/)
┌──────────────────────────────┐          ┌───────────────────────────────────────────────────┐
│ Camera2 YUV (Y, CbCr) ──┐    │          │ capture.py   load MCAP, frames + IMU              │
│ NDK ASensorEventQueue ──┼─► bounded     │ tracks.py    KLT tracks, gyro-predicted           │
│   gyro_uncal, accel     │   queues ──►  │ sfm.py       rolling-shutter SfM: gyro rotations, │
│ CaptureResult metadata ─┘   writer      │              linear init + bundle adjustment      │
│                     thread ─► scan.mcap ─►            (positions, points, b_g, t_d)        │
│ core/ (C++17): MCAP writer   │   adb    │ scale.py     metric scale, gravity, accel bias    │
│ report_<run>.json            │   pull   │ dense.py ─► core/ plane sweep (Census + SGM) x3   │
└──────────────────────────────┘          │     ─► visibility filter ─► TSDF+carving ─► mesh  │
                                          │ evaluate.py  gates against ground truth (twin)    │
                                          └───────────────────────────────────────────────────┘
```

## Components

| Path | Language | Role |
|---|---|---|
| `android/` | Java + C++ (NDK) | Capture app: Camera2 + IMU into MCAP. minSdk 21, targetSdk 35, ABIs arm64-v8a, armeabi-v7a, x86, x86_64, 16 KB page aligned, no INTERNET permission, no AndroidX or Play Services |
| `core/` | C++17, C ABI | MCAP capture writer, frame/sensor encoding, Census 5×5, rolling-shutter-aware plane sweep, TSDF (voxel hash) with marching tetrahedra, vertex colour from the keyframes, PLY and GLB. Ships through the NDK; also built on Linux (host unit tests) and Windows (twin, host tools); no dependencies |
| `core/vulkan/` | C++ + GLSL | Optional Vulkan compute backend loaded at runtime (no link-time Vulkan dependency): Census 5×5 (bit-exact) and the rolling-shutter plane sweep + 8-path SGM (fp32; ≥ 97 % of pixels within 1 % depth of the CPU). Parity tests with negative controls run in CI on Mesa lavapipe; the app re-checks parity on the phone before using the GPU, and does not use a software Vulkan device (SwiftShader on emulators) |
| `python/holoscan_core/` | Python ≥ 3.10 | Capture I/O, pose estimation, scale, dense driver (ctypes to `core/`), evaluation, CLI, and the sim3d twin model of the app |
| `lean/` | Lean 4 | Machine-checked algebra behind the pipeline (projection, rolling shutter, IMU preintegration, TSDF invariants); no Mathlib, axiom-audited in CI |
| `profiles/` | JSON | Rig profiles for phones that publish no `LENS_INTRINSIC_CALIBRATION` |

## Why this split

- **Vendor agnostic by construction.** The app uses only public SDK/NDK APIs available on every Android phone since 5.0 (Camera2, `ASensorManager`). Optional features (rolling-shutter skew, intrinsics, OIS samples, high-rate sensors) are recorded when the platform exposes them and the pipeline falls back when it does not. No vendor SDK, no root, no privileged path.
- **One capture contract.** Everything downstream reads the same MCAP file, so a capture from any phone, from the twin or from a future on-device recorder goes through the same reconstruction and the same tests.
- **Portable core.** The C++ core has a C ABI (`core/include/holoscan_core/c_api.h`). The phone links it into `libholoscan_core_jni.so`; the host loads it through ctypes. Vulkan is optional and loaded dynamically, so the same binary runs on phones without a usable Vulkan driver.

## Pose pipeline (python/holoscan_core)

1. **Intrinsics** from the frame header, else a rig profile, else a spec-sheet estimate ([UNITS.md](UNITS.md)).
2. **Gyro attitude**: integrate the uncalibrated gyro in the camera frame (`R_dc` from `SENSOR_ORIENTATION` and `LENS_FACING`), with a first-order bias correction so BA can refine `b_g` without re-integrating.
3. **Tracks**: Shi–Tomasi corners and pyramidal KLT, predicted by the gyro rotation between frames, with forward-backward checks.
4. **Linear initialisation**: with rotations known, `[d]× (X − p(t)) = 0` is linear in camera positions and points. Points are eliminated (Schur complement) and the smallest eigenvector of the translation-invariant system gives the positions; robust IRLS on top.
5. **Bundle adjustment** (`sfm.py`): per-row rolling-shutter poses (gyro rotation at the row time, linear interpolation of the anchor positions), Levenberg–Marquardt with Huber IRLS and Schur elimination of the points, over positions, points, gyro bias and camera-IMU offset `t_d`. Between solves it rejects outliers per track, not only per observation: with thresholds k·σ (σ the robust pixel sigma, k = 4, 3, 3), a track loses its outlier observations, and the whole track goes if more than 10 % of its observations exceed the line. Features on occluding contours and T-junctions slide over the surface as the view changes. A per-observation test removes only their worst observations, and the rest bend the gyro bias (on the twin: 2.4 % of the tracks, 1.4° of yaw drift).
6. **Loosely coupled scale** (`scale.py`): accelerometer preintegration between frame anchors against the visual trajectory. The visual positions are modelled as noisy measurements of a free trajectory (maximum likelihood with variance-component estimation), with `|g|` constrained to 9.80665. This is only the initial value for step 7: interpolated rows cannot follow hand tremor, so these positions understate the scale.
7. **Visual-inertial BA** (`viba.py`): one Levenberg–Marquardt problem over positions, points, `b_g`, `t_d`, scale, velocities, gravity and accelerometer bias. A row's camera centre is its frame anchor plus the accelerometer-integrated displacement within the frame (exact in scale and velocity); the inertial rows are whitened with the noise density measured from the accelerometer stream. Reports the scale's posterior standard deviation.
8. **Dense**: keyframes, plane sweep with rolling-shutter row poses (Census 5×5 cost, 8-path semi-global aggregation over depth labels), texture mask, multi-view consistency filter, TSDF fusion, mesh. SGM fills textureless pixels from their surroundings: on the twin's uniform background these fills became floaters up to 10 cm off the surface (13 % of the points, 73 % of the mean error). The mask keeps pixels whose 5×5 intensity std exceeds 3× the image's own noise sigma (block estimate), grown by 4 px. A depth survives only if it agrees within 1 % with at least two of the four neighbouring keyframes. Each map is checked against its neighbours' unfiltered depths, so the result does not depend on processing order.

The native core solves steps 5 and 7 with keyframes (`core/src/keyframes.cpp`, `lm.cpp`). Every frame is an unknown and tracks outlive many frames, so the reduced camera system left after eliminating the points is dense: a direct factorisation costs O(frames³) per step. The cost function is not changed. Each Levenberg–Marquardt step solves the same reduced system by conjugate gradients, applied from the per-track blocks without forming it, with a two-grid preconditioner: the keyframes (chosen by rotation-compensated parallax, shared tracks and a 0.25 s maximum gap) carry a coarse system that is factored directly, and the frames between them a banded one. A step then costs O(observations) per iteration plus O(keyframes³) once. Every step stays the exact one: a solve that has not reached its tolerance (10⁻⁶ of the preconditioned residual) within 500 iterations is redone by factorisation, and after two such solves the rest of that run is factored. On the recorded captures this happens in the stereo VI-BA only, where the accelerometer rows are down-weighted and the frames between keyframes are tied together through the points alone. All sums run over a fixed number of partitions in a fixed order, so the result does not depend on the thread count. The linear initialisation (step 4) runs on every frame: starting the adjustment from a solution on the keyframes moved its result (+11 % of metric scale on a ChArUco scan whose time offset is weakly observable). Its eigen solver stops once the Ritz values move by no more than round-off can move them (n·ε·max diag); before, its test was relative to near-zero eigenvalues, was never met, and each of the five passes ran 300 iterations. A pose check ([UNITS.md](UNITS.md)) ends the reconstruction when the result is not a solution. The Python reference keeps the direct solves.

## Testing layers

| Layer | Where | What it shows |
|---|---|---|
| Core unit tests | `core/tests` (ctest, Linux x86_64) | encoding, MCAP structure, Census, plane sweep and TSDF on synthetic scenes |
| Vulkan parity | `vulkan.yml` on lavapipe | GPU and CPU Census agree bit for bit; a broken shader is detected |
| Python | `python/tests` | capture I/O byte-identical to C++; scale estimator unbiased and calibrated over seeds; BA Jacobians against finite differences; VI-BA recovering scale and `t_d` on a synthetic rolling-shutter capture where the loosely coupled scale is biased (negative control) |
| Twin end-to-end | `holoscan-core twin-e2e` against sim3d's SM-N950F twin over real adb | the APK installs, the intent contract works, the capture reconstructs and passes the gates in [UNITS.md](UNITS.md) |
| Emulators | `android.yml` (API 21–35) | the APK installs and runs probe/selftest/scan on each Android version |
| Lean | `lean.yml` | the algebra is proved, with no `sorry` and no non-standard axioms |

A twin pass shows that software, formats and app flows work end to end; it is not a measurement of a physical phone's accuracy.
