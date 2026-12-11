# Units, frames, timing and acceptance gates

## Units

SI throughout: metres, seconds, radians, m/s², rad/s. Timestamps are signed 64-bit nanoseconds. Reports state milliseconds (`_ms`), millimetres (`_mm`) or degrees (`_deg`) only where the key names the unit.

## Clocks

- `t_sensor_ns` (frame header): Camera2 `SENSOR_TIMESTAMP`. With `SENSOR_INFO_TIMESTAMP_SOURCE = REALTIME` it is on `CLOCK_BOOTTIME`, the same clock as `SensorEvent.timestamp`. On devices reporting `UNKNOWN` the offset is unknown and becomes part of `t_d`.
- `t_d` (estimated by the pipeline): the camera-IMU offset. The true start of exposure of row 0 is `t_sensor + t_d`.
- Row time: `t(v) = t_sensor + t_d + exposure/2 + skew · v/(h−1)`, where `skew` is `SENSOR_ROLLING_SHUTTER_SKEW`. Rows are `0 … h−1`; the last row is exposed a full `skew` after row 0. The Lean model (`lean/ScannerMath/RollingShutter.lean`), this note, and the C++ core (`FrameTiming::row_time`) all use the same `v/(h−1)` convention.
- Frame anchor (the pose a trajectory reports for a frame): `t_sensor + t_d + exposure/2 + skew/2`, the mid-exposure of the middle row.
- `t_arrival_ns`: when the frame reached the app. It is used only for diagnostics, never for geometry.

## Frames

- **Camera**: OpenCV convention. x points right, y down, z forward. Pixel centres are at integer coordinates.
- **Device**: Android sensor frame. x right, y up, z out of the screen, in natural orientation.
- **R_dc**: the rotation from camera to device. It comes from `LENS_FACING` and `SENSOR_ORIENTATION` θ: y_c = (−sin θ, −cos θ, 0), z_c = (0, 0, −1) for back cameras or (0, 0, +1) for front cameras, and x_c = y_c × z_c. A rig profile may override it with an `R_dc` matrix. Front cameras are not verified on hardware.
- **World**: metric. The origin is the first camera centre and z points up (opposite to gravity). Yaw about gravity is unobservable and is fixed by the first camera.
- **Poses**: camera-to-world, `X_w = R_wc X_c + p_wc`.
- **Lever arm**: the camera-IMU lever arm is assumed to be zero. On a phone it is about 1–2 cm, and it only biases the accelerometer term by ω²·r, which is negligible at handheld rates.

## Intrinsics resolution

Sources are tried in this order:

1. Per-frame `LENS_INTRINSIC_CALIBRATION` (frame header `fx > 0`).
2. A rig profile in `profiles/`, scaled to the capture size with `(c + 0.5)·s − 0.5`.
3. A spec-sheet estimate from the focal length and the physical sensor width.

The source is recorded in `recon.json`.

## Acceptance gates (fixed before the first evaluated run)

`holoscan-core evaluate` exits 0 when every gate passes, 1 when any gate fails and 3 when a metric is missing.

| Metric | Gate | Definition |
|---|---|---|
| `ate_sim3_mm` | < 15 | RMS position error after a Sim(3) Umeyama alignment of the frame anchors to ground truth |
| `scale_error_pct` | < 5 | \|1/s − 1\|·100, with s the Sim(3) scale (metric scale from the accelerometer) |
| `rot_err_deg` | < 1 | RMS camera-orientation error after the best single global rotation. It catches the position-vs-orientation yaw that position ATE cannot see on orbits |
| `t_d_err_ms` | < 0.5 | \|t_d − t_d,true\| |
| `accuracy_mm` | < 12 | Mean distance from dense points (SE(3)-aligned, so scale errors count) to the ground-truth mesh surface |
| `fscore_10mm` | > 0.65 | Harmonic mean of precision (points within 10 mm of the GT surface) and recall (visible GT surface within 10 mm of a point) |

Recall is measured against the GT surface the camera actually saw: every 4th depth pixel of every frame, back-projected with its row pose. It is not measured against the whole mesh.

These gates apply to twin runs (`results-twin/`). A twin pass shows that the software and formats work end to end. It is not a measurement of a physical phone's accuracy; see [SPEC_DEVIATIONS.md](SPEC_DEVIATIONS.md).

## Pose check (native core)

A diverged adjustment still returns numbers. Before any dense work, the native pose stage checks its own result; a failure ends the reconstruction with status `failed` instead of meshing it. These limits are not accuracy gates: they are the weakest conditions under which the pose estimate is a solution at all.

| Measure | Limit | Why this value |
|---|---|---|
| `reproj_rms_px` (inlier observations, final adjustment) | ≤ 1.5 px | The Huber knee of both adjustments. Above it the typical observation sits in the outlier branch of the cost: the fit treats its own data as outliers. A converged scan sits at the tracker's noise, 0.3 to 0.7 px |
| `inlier_ratio` (observations within 4 px, in front of the camera) | ≥ 0.5 | Below one half the estimate is not the consensus of its observations (the breakdown point of any robust estimate) |
| scale | finite and > 0 | |

A scale sigma above 5 % of the scale (the scale gate) is a warning, not a failure: the shape may be fine, the size is not known to the gate. `recon.json` records the measures and limits under `pose_check`, together with the inertial chi² per row and the mean camera speed (recorded, not limited). `holoscan_recon --no-pose-check` keeps a failing estimate for inspection and lists the failures under `warnings`.
