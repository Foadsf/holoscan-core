# Units, frames, timing and acceptance gates

## Units

SI throughout: metres, seconds, radians, m/s², rad/s. Timestamps are signed 64-bit nanoseconds. Reports state milliseconds (`_ms`), millimetres (`_mm`) or degrees (`_deg`) only where the key names the unit.

## Clocks

- `t_sensor_ns` (frame header): Camera2 `SENSOR_TIMESTAMP`. With `SENSOR_INFO_TIMESTAMP_SOURCE = REALTIME` it is on `CLOCK_BOOTTIME`, the same clock as `SensorEvent.timestamp`. On devices reporting `UNKNOWN` the offset is unknown and becomes part of `t_d`.
- `t_d` (estimated by the pipeline): the camera-IMU offset. The true start of exposure of row 0 is `t_sensor + t_d`.
- Row time: `t(v) = t_sensor + t_d + exposure/2 + skew · v/(h−1)`, where `skew` is `SENSOR_ROLLING_SHUTTER_SKEW`.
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

## Heading prior (native core, off by default)

`holoscan_recon --heading report|auto` (`ReconOptions::heading`) turns the magnetometer or the OS rotation vector into a prior on the gyro bias b_g, the only freedom of the reconstruction's attitude (gyro with one constant bias correction): heading drift is b_g error integrated over the scan. Units: field in µT (camera frame, like the gyro), angles in degrees in `recon.json`, b_g in rad/s. Only the heading (rotation about gravity) enters: the b_g correction acts through its yaw component alone, and tilt stays with gravity and vision. The gates were set on physical grounds before any scan was evaluated and are not tuned to a result.

| Gate | Value | Why this value |
|---|---|---|
| \|field\| against the scan's median | within 5 % | Earth's field varies by less than 1 µT across a room; a steel desk, a microscope stand or the phone's own electronics shift it by several µT |
| dip against the scan's median | within 5° | Steel bends the field's direction as much as its size |
| horizontal / total field | ≥ 0.2 | Below it the heading of the field is ill defined |
| rotation-vector heading accuracy (when reported) | ≤ 0.35 rad | 20°: the OS says its own heading is unknown |
| bin innovation (0.25 s bins) | χ² of the bin residual ≤ the 3σ quantile | A bin that the joint fit cannot explain is a local disturbance |
| bin sigma floor | 0.5° | Unmodelled soft iron and small disturbances; the sigma is also inflated by √((1+ρ)/(1−ρ)) for the lag-1 correlation ρ of adjacent bins |
| accepted bins | ≥ 50 % of the bins, spanning ≥ 2 s | Less is not a heading record of the scan |
| vision against heading | χ² ≤ the 3σ quantile (9.0 / 11.8 / 14.2 for 1 / 2 / 3 dof) | Evaluated on the final VI solution without the prior, in the directions of b_g the heading informs, with vision's b_g covariance there. When it passes, one more pass runs with the prior; the fitted b_g must stay within the same 3σ of vision's (`HeadingGate::max_shift`), or the prior is dropped and the solution without it is kept. Rejected or dropped, the result is bit-identical to `off` |

Magnetometer (`mag`, type 14, else 2): the hard iron is not the driver's (on the SM-N950F scans it is 15–45 µT off) but is fitted on the scan jointly with the field and the yaw part of the b_g correction (raw = R(t)ᵀ m_w + b, linear). Fitting the hard iron at a fixed b_g instead lets it absorb a time-linear heading drift on a scan that turns steadily, and overstates the heading's information about tenfold (measured on scan 175125: 0.43° against 3.7°). Soft iron is not identifiable from a scan's rotation and stays in the residual. `recon.json` `heading` records the counts, rejection fractions, fitted and driver hard iron, field, dip, bin sigma, the chi², `yaw_sigma_vision_deg` and `yaw_sigma_heading_deg` (the 1σ heading change over the scan that b_g's uncertainty allows, vision alone and heading alone), `drift_vision_deg` / `drift_final_deg` (the heading change over the scan the source asks of the solution) and, when applied, the b_g shift and the heading change it makes.
