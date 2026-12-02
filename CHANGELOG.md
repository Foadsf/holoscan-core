# Changelog

## Unreleased

- Pose stage on long scans. On the SM-N950F a 30 s scan (907 frames) spent 35 min in the pose stage, and one such scan came back as `ok` with a 7 m wide mesh. Every 30 fps frame is an unknown of both bundle adjustments and tracks outlive about 72 frames, so the reduced camera system left after eliminating the points is dense: every Levenberg–Marquardt step paid a dense Cholesky, O(frames³), and the linear initialisation ran 1500 subspace iterations whatever the scan. Measured on the phone with `holoscan_recon` from the shell (4 threads on the big cores, same core as the app, online readout on), against the app's own stage times for the same captures: 302 frames, pose stage 219 s → 38 s (tracks 58.8 → 11.7, init 36.4 → 2.1, BA 68.0 → 16.3, VI-BA 53.8 → 6.8), path 0.5012 m both; 907 frames, 2085 s → 217 s (tracks 163.7 → 31.6, init 294.6 → 23.1, BA 736.5 → 101.3, VI-BA 883.7 → 60.0), scale 0.6768 against 0.6767, path 2.5151 m against 2.5150 m. The scan that diverged (175719) now stops at the pose check after 600 s instead of meshing a 7 m box after 2914 s. The depth stage is unchanged (73 s and 166 s on these two scans), so a 30 s scan takes about 6.5 min in all.
  - Same problem, cheaper steps. The cost function keeps every frame and every row. Each step solves the same reduced camera system by conjugate gradients, applied from the per-track blocks without forming it, with a two-grid preconditioner: keyframes (rotation-compensated parallax of 20 px, half of the tracks shared, at most 0.25 s apart) carry a coarse system that is factored directly, the frames between them a banded one. Sums run over 16 fixed partitions in a fixed order: results do not depend on the thread count. A solve that misses its tolerance (10⁻⁶) within 500 iterations is redone by factorisation, and after two such solves the rest of that adjustment run is factored, so every step is the exact one; this happens in the wide | tele stereo VI-BA, which therefore runs at its old speed. `--all-frames` keeps the direct solves throughout.
  - The linear initialisation still runs on every frame (starting from a solution on the keyframes moved the result: +11 % of scale on the ChArUco scan stcal4), but its eigen solver now stops when converged. Its test was relative to eigenvalues that are near zero by construction, sat below round-off and was never met, so each of the five passes ran all 300 iterations of subspace iteration although the vector had converged after about 10. The test now includes the round-off floor (n·ε·max diag); the result changes at round-off level. The dense Cholesky, both triangular substitutions and the point elimination of this stage run in parallel in an order that keeps every sum's operands in the serial order (bit-identical).
  - Tracker: the corner detector took 63 % of the tracking stage (nine image-sized arrays allocated per frame, a reflecting border lookup on every tap, a serial candidate scan). Buffers are reused, interior pixels read their taps directly, candidates are collected per band of rows. The tracks are bit-identical.
  - `parallel_for` keeps its worker threads. The pose stage now runs tens of thousands of short parallel sections, and starting threads for each cost more than many of the sections (phone, 302 frames: 68.6 s → 42.6 s). Workers take the caller's CPU affinity per job, so big-core pinning still applies; `HOLOSCAN_CORE_POOL=0` restores a thread per section.
  - On a keyframe structure `lm::reduced` forms the system with the points' fill-in (the direct solve), so the online-readout gate and the readout's posterior sigma are those of the direct path.
  - The VI-BA starts from the linear scale estimate when the loosely coupled one is not positive (it is negative on the recorded 30 s scans, and the first pass was spent undoing it).
- Pose check. A pose estimate whose inlier reprojection RMS exceeds 1.5 px (the Huber knee of the adjustments) or that fits fewer than half of its observations ends the reconstruction with status `failed` before any dense work ([docs/UNITS.md](docs/UNITS.md)); `recon.json` gains `pose_check`, and `holoscan_recon --no-pose-check` keeps a failing estimate for inspection. The diverged scan above reported 1.91 px and 46 %. The loosely coupled scale, the linear gravity norm and the inertial chi² were examined as further limits and left out: they misfire on scans whose scale checks out against a ChArUco board.
- Test: `test_two_level` compares the keyframe solver with the direct solve (one step, the inverse diagonal, both adjustments end to end), runs the same problem under 1 and 3 workers and requires identical bytes, and feeds the pose check the figures of a converged and of the diverged phone scan. Negative controls: a perturbed keyframe run and the diverged figures passed off as converged must fail. `test_parallel` covers the worker pool (repeated, nested and concurrent sections).- The pose stages run in parallel and on the fast cores. On the SM-N950F, the on-phone reconstruction of scan 123348 (measured profile, GPU depth) takes 140 s, down from 283 s in 0.4.1; the pose stages take 97 s (tracks 21.5, init 25.0, BA 26.0, VI-BA 22.5). The output is the same: the result does not depend on the thread count, and host outputs are byte-identical between 1 and 8 threads.
- STL export. The reconstruction writes `mesh.stl` next to `mesh.ply` and `mesh.glb`: binary STL, geometry only (STL has no standard vertex colour; the colours stay in PLY and GLB), one facet per PLY face, unit normals from the winding, coordinates in millimetres (slicers read a unitless STL as mm), z up. The C++ core and Python write the same bytes. The app links it as `stl_url` in `onReconDone`, `status.json` and the report, and `exportFile("stl")` shares it as `model/stl`. The button in the web UI is not part of this change.
- Test: `test_stl` (ctest) writes a closed sphere as PLY and STL and checks the size (84 + 50 bytes per facet), the header (never `solid`), facet count = PLY face count, unit outward normals, a zero normal for a zero-area facet, vertices = PLY vertices × 1000 exactly, and the 84-byte empty file. Its negative control (`--metres`, vertices compared in metres) must fail. `test_stl_export.py` checks the Python writer the same way, checks that the C++ writer (core test helper `stl_from_ply`) and the Python writer give byte-identical files, and checks the twin's `stl_url`.
- Online rolling-shutter readout (FUS-13). The VI-BA now carries a factor on the prior readout (the header skew or the profile's `rolling_shutter_ms`) as an unknown, with a prior row of 10 % (`--readout-sigma`). The factor scales each row's time from the frame's centre row, so the frame anchors and t_d keep their meaning. `holoscan_recon --readout auto|fixed|free|off`, default `auto`; a global-shutter stream (prior 0) is `off`.
  - **Gate (`auto`).** After the first joint VI pass, the readout is freed only if three things hold. First, the data alone give it a relative sigma of at most 1 %. Second, its correlation with t_d is at most 0.9. Third, the data's own estimate (one Gauss-Newton step with the prior row at weight 0) lies within 3 combined sigmas of the prior. A freed fit that leaves that 3-sigma band is held at the prior again for one more pass. Otherwise the readout stays at the prior, and the run is byte-identical to one without the unknown.
  - **Why the consistency test.** The formal sigma counts every pixel as independent. On the hand-held ChArUco scans it reads 0.5–0.8 %, yet the freed readout ran 19–80 % off the prior while the pixel RMS improved by only 0.001–0.01 px, and the stcal4 scale error grew from −0.94 to −5.25 %. With little rotation during readout, the readout soaks up model errors.
  - **Reports.** `recon.json` gains a `readout` object (prior and its source, mode, estimate and sigma in ms, data-only sigma, correlation with t_d, the data's own estimate and its distance from the prior in sigmas, whether it was freed, and the gate's reason) and top-level `readout_ms`, `readout_sigma_ms`, `readout_freed`. The app's `status.json` metrics and the twin model carry the same three keys.
  - **Results.** Recorded SM-N950F scans, reconstructed on a Kaggle CPU host (not on the phone), compared against rs_calib (readout) and against ChArUco path truth (scale):

    | Scan | Prior | Online readout (auto) | rs_calib | Freed |
    |---|---|---|---|---|
    | rsclose1 (stereo wide half) | 26.5 ms (profile) | 27.57 ± 0.08 ms | 27.08 ms (+1.8 %) | yes |
    | rsclose0 (camera 0, 1440×1080) | 32.0 ms (header) | 32.47 ± 0.03 ms | 31.72 ms (+2.4 %) | yes |
    | rsclose720 (camera 0, 1280×720) | 23.97 ms (header) | 24.22 ± 0.01 ms | 24.18 ms (+0.2 %) | yes |

    | Scan | Before (no readout unknown) | `free` | `auto` | Gate |
    |---|---|---|---|---|
    | stcal4, 26.5 ms prior | −0.94 % (95 % −1.77..0.01) | −5.26 % (readout 47.6 ms) | **−0.94 %** | held: data x1.53, 5.3 σ from the prior |
    | stcal4, 32 ms prior (wrong) | −6.37 % (95 % −7.25..−5.29) | −5.99 % (readout 50.1 ms) | **−6.37 %** | held: data x1.40, 4.0 σ from the prior |
    | stcal5, 26.5 ms prior | −1.27 % (95 % −1.58..−0.94) | −1.18 % (readout 31.7 ms) | **−1.18 %** (95 % −1.49..−0.84) | freed: data x1.14, 1.4 σ |

    The "before" column was re-run on the same host. It differs from the Windows numbers further down (−1.03 / −6.37 / −1.31 %) only in floating point.
  - **Limits.** The readout is observable on a close board turned during the readout, which is the rsclose design. On the stcal scans it is not: the wrong 32 ms prior on stcal4 cannot be corrected online, and the gate says so rather than making it worse. stcal5 is freed and its scale is unchanged within noise, but its readout estimate (31.7 ms) is 17 % above rs_calib's. So a freed readout is not by itself a calibration; `python -m holoscan_core.rs_calib` on a close ChArUco scan stays the reference. On rsclose0 and rsclose720 (camera 0) the VI passes already disagree with the IMU (inertial χ²/row 34–84 against about 0.5 on the stereo scans), with or without the readout; this is not looked into here.
  - Results do not depend on the thread count: `trajectory.tum` is byte-identical between 1 and 4 threads (rsclose720, `--readout free`), and `recon.json` differs only in `stage_ms` and `threads`. Twin (simulated, seed 7, native recon): all six e2e gates pass with `auto` (held, byte-identical to before) and `free` (x1.0053 ± 0.015).
- Colour. Scans were grey because the app recorded only the luma plane of each camera image and nothing after it carried colour (the mesh files held positions only).
  - Capture: a frame now stores the camera's chroma after the Y plane, Cb and Cr at one sample per 4 × 4 pixels (12.5 % more bytes per frame), described by three bytes that were reserved in the frame header (`docs/FORMAT.md`). Old scans read as before and reconstruct in grey; tools that only need luma read new scans unchanged.
  - Reconstruction (native core): mesh vertices are coloured from up to 32 keyframes after meshing. Each vertex is projected with the keyframe's rolling-shutter row poses, kept where a z-buffer of the mesh says it is visible, and averaged in linear light, weighted by viewing angle, distance and sharpness; exposure × ISO is normalised across keyframes. `recon.json` gains `dense.colour`. The result does not depend on the thread count.
  - Export: `mesh.ply` and `points.ply` carry `red green blue`; `mesh.glb` carries `COLOR_0` (linear, as glTF requires) and a non-metallic material, and the app's 3D view shows it.
  - Twin: the twin writes chroma the same way and its ground truth gains the rendered colour of the visible points; `holoscan-core evaluate` adds a colour check when both are present.
  - Tests: `test_colour` (C++) colours a synthetic checkerboard with an occluding sphere to within 1 level away from colour edges; without the visibility test the sphere's colour leaks onto the plane and the negative control fails. Not yet measured on the phone.
- App UI decluttered around one path: scan, reconstruct, view, export. The web UI (`assets/scanner_ui.html`) now has two main tabs, Scan and 3D Model, plus an Advanced sheet. Not yet tried on a phone; checked in a desktop browser in demo mode at 375×812, 412×915 and 812×375.
  - Scan: the camera view carries a torch button, one guidance line and the shutter, with the scan length (5/10/20/30 s) as a visible segmented control. The guidance shows only what changes what the user does: "Hold still", "Keep moving sideways", "Slow down" (blur over the limit) and "Move sideways more" (gyro rate under 0.08 rad/s for 1.5 s while recording, a rotation proxy because the telemetry has no translation). The coverage dome shows only when the app reports coverage. Cancel and the time left appear only while a scan runs; the shutter pauses and resumes.
  - After a scan, one card: "Scan complete" with a blur tip when more than 15 % of frames were blurry, and one primary button. UI scans already start their on-phone reconstruction, so the button shows that run's progress and opens the 3D Model tab; it starts a run only when none is running or done for that scan.
  - 3D Model: a progress card (percentage, the stage in plain words, Cancel), then the viewer with Measure, Export / Share and View (render modes, cut, zoom, size). Failures get a plain explanation; "dense: no keyframe has two sources with 4-25 % baseline" reads "Not enough sideways movement" with what to do, and the raw error stays under Technical details.
  - Export sheet: GLB, STL and PLY as large cards, STEP points, raw MCAP and the report JSON under More formats. STL calls `exportFile("stl")`; until the STL backend lands, the app answers with its "unknown export" toast.
  - Advanced sheet: the telemetry pills, the gyro and blur gauges, overlay switches, Reconstruction details, Rig & calibration, Device capabilities, share report, device report, theme and handedness. Nothing was removed; the disabled "n/a" overlay chips (stereo disparity, coarse TSDF) are gone, and the feature-track overlay is off by default because the app does not report tracks.
  - Touch targets are at least 48 px. The bridge calls, the `holoscan_core.*` callbacks and demo mode are unchanged; `?demo=1&fail=1` replays the baseline failure.
- Fix: the app's `depth_backend` `auto` no longer takes a software Vulkan device. The emulators for API 29 to 35 expose SwiftShader, which passes the parity self-test but ran the 160×120×64 self-test sweep 26 to 105 times slower than the CPU (4.7–7.3 s against 46–211 ms in CI), so the fixture reconstruction timed out after 30 minutes in every `emulator (29 | 31 | 34 | 35)` job. `auto` now decides by device type once parity has passed (`vk_sweep_auto_ok`): an integrated or discrete GPU is taken as before, a device of CPU type (SwiftShader, lavapipe) is refused, and a virtual or unclassified device is refused when its self-test sweep was more than 10 times slower than the CPU's. `depth_backend` `vulkan` still forces the GPU sweep on any device. The self-test JSON (the `selftest` action's `vulkan_sweep`, the reconstruction log) gains `device_type`, `auto` and `auto_reason`. Not run on the phone: by the code a device that reports an integrated or discrete GPU (the usual report of a phone GPU such as the Mali-G71; not read from the phone here) is chosen exactly as before, on parity alone.
- Fix: a dense stage that fuses no surface is an error, not a success with 0 faces. `reconstruct_dense` returned `ok` with `mesh_faces: 0` when no depth survived the texture mask and the consistency filter; the app then reported status `ok` and offered a `mesh.glb` that was never written. It now fails with `dense: empty mesh: N depths agree between the M keyframes (scan a textured object and move the phone around it)` before any export is written, the app shows the `mesh` stage as failed, and the Python reference (`dense.reconstruct`) raises the same message, so the twin reports it the same way.
- Tests: `test_dense_empty` runs `reconstruct_dense` on a synthetic 7-view capture: a plane with a textured patch gives a mesh, a textureless one must fail with the message above and write no `mesh.ply`; its negative control (`--textured-as-empty`) must fail. `test_vk_sweep --auto-policy` checks the backend choice on fixed self-test results (SwiftShader's CI numbers refused, a slow virtual device refused, integrated and discrete GPUs taken on parity alone); its negative control (`--inject-error`) must fail. The lavapipe job also checks that the live self-test reports `"device_type":"cpu"` and `"auto":false`.
- The pose stages run in parallel and on the fast cores. On the SM-N950F, the on-phone reconstruction of scan 123348 (measured profile, GPU depth) takes 140 s, down from 283 s in 0.4.1; the pose stages take 97 s (tracks 21.5, init 25.0, BA 26.0, VI-BA 22.5). The output is the same: the result does not depend on the thread count, and host outputs are byte-identical between 1 and 8 threads.
  - Schur elimination: 16 fixed track partitions, each with its own reduced matrix, summed in partition order.
  - Skyline Cholesky: blocks of 32 rows, the rows inside a block against earlier blocks in parallel. Bit-identical to the plain row loop.
  - Jacobian and residuals: one task per observation. The finite-difference Jacobian no longer copies the whole state per perturbation; it perturbs the gyro bias and time offset in place.
  - Initialisation: the smallest-eigenvector solve back-substitutes all columns at once, row by row, instead of one column at a time down the skyline (which missed the cache on every row). Before this, the eigen solve was 29.9 s of the host's init stage.
  - Tracker: image pyramid, Scharr gradients and the corner score run row-parallel.
- Big-core pinning. On a big.LITTLE CPU the reconstruction pins itself (and the workers it starts) to all but the slowest core tier, read from `cpu_capacity`, else `cpuinfo_max_freq`, and restores the old mask afterwards. Only applied when at least 4 cores remain; `HOLOSCAN_CORE_AFFINITY=0` turns it off. Frequency understates the gap: the SM-N950F's Cortex-A53s run at 73 % of the big cores' clock but were 3.5x slower here. Pose stages on the SM-N950F, CLI on scan 123348: 152 s on all 8 cores, 117 s on the 4 big ones, 414 s on the 4 little ones. In the app, 105 s unpinned and 97 s pinned.
- `recon.json` gains `stage_ms` (wall time per stage), `threads` and `big_cores_pinned`.
- Test: `test_parallel` checks the blocked Cholesky against the row loop entry for entry, and the core choice on Note8, tri-cluster, homogeneous and 2-big layouts. Its negative control (`--reorder`, a reference that sums in reverse) must fail, which shows the check can see a summation-order change. Twin seeds 7, 11 and 23 pass all six gates.
- Reconstruction with the phone locked. Behind the keyguard Android put the app in the `background` cpuset (on the SM-N950F CPUs 0–1, two little cores), which big-core pinning cannot leave, so every stage ran 4–6× slower. A foreground service (`ReconService`, type `mediaProcessing`, `dataSync` on API 34) is now held while reconstructions are queued or running, with an ongoing notification showing the run, stage and overall progress, and a partial wake lock (capped at 6 h). The work itself, the adb intent interface and the report JSON are unchanged. On API 33+ the UI asks for the notification permission together with the camera; without it the service still runs, only the notification is hidden. On the SM-N950F (Android 13), static scan st3, pose stages:
  - Unlocked (`top-app`): BA 42.2 s, VI-BA 36.0 s, 91 s in all.
  - Locked before this change (`background`): BA 251 s, VI-BA 188 s, 493 s.
  - Locked now: the process stays in `/foreground` (CPUs 0–2, 4–7, `oom_score_adj` 50) for the whole run, whether the phone was locked after the start or before it. BA 61–64 s, VI-BA 41–47 s, 118–127 s in all (4 runs). The service and its notification are gone after each run, and the wake lock is released.
  - The remaining 1.3–1.5× against an unlocked run is not the cpuset: the recon thread and its workers stay on the big cores at their top clock, memory bus at its top clock, and keeping the screen on behind the keyguard gives the same times. The `foreground` and `top-app` groups differ only in their schedtune group here. A likely contributor is that `parallel_for` starts fresh threads on every call (thousands per second in BA), whose wake-up placement depends on that group; not measured.

- Wide | tele stereo, offline side. On a rooted SM-N950F, android-instruments' camera shim in stereo mode makes camera 2 deliver the wide camera's centre crop in the left half and the telephoto's in the right half of each 1440×1080 frame, with a 64-byte pair header in luma row 0. The app already records that stream unchanged (`--es camera 2 --es width 1440 --es height 1080`). New `python -m holoscan_core.stereo`:
  - `info scan.mcap`: decodes every header, counts stale pairs (a camera delivered no new image), dropped pairs and pairs whose |tele_ts − wide_ts| exceeds 500 µs, and reports when the offset settles.
  - `calib scan.mcap --out rig.json [--wide-prior P --tele-prior P]`: ChArUco intrinsics of both halves, starting from measured full-stream models shifted by the header's crop origins. Then the wide-to-tele extrinsics (`stereoCalibrate`, intrinsics fixed) with a per-pair PnP scatter and a bootstrap baseline interval. Writes a profile with cameras `2.wide`, `2.tele` and `2.tele_from_2.wide`. It refuses when the right half does not magnify, which catches swapped halves or Samsung falling back to a wide crop.
  - `stereo.triangulate`: metric 3-D points from one synchronous pair.
  - The header decoder is written here from the documented layout; no android-instruments code is used.
- Test: `test_stereo` writes a synthetic camera-2 capture: a ChArUco board rendered through the measured wide and tele lens models with a 10.2 mm baseline and 0.4° between the cameras. 4 start-up pairs have the tele 8 ms behind while the phone moves. Results:
  - The calibration recovers the baseline within 0.1 mm and the across-axis offset within 0.05 mm.
  - On 6 held-out poses, corners triangulated from a single pair give the board's size within 0.12 % (declared limit: median 0.4 %, each 1 %).
  - Negative controls fail as they must: a corrupted header, a 2 % long baseline (+1.9..+2.1 % board size), the offset gate opened (the lagging pairs bias the extrinsics), and swapped halves.
  - All of this is synthetic.
- First stereo scan on the SM-N950F through holoscan-core (shim enabled, 8 s static scan of the ChArUco sheet, `--es camera 2 --es width 1440 --es height 1080`). The data are real; the extrinsics below are not yet calibrated:
  - 242 frames at 30 fps, every header valid, no dropped pairs, no stale pairs. The frame's `t_sensor` equals the header's `wide_ts`.
  - The tele − wide offset starts at +2.9 ms and falls about 0.17 ms per frame to below 0.5 ms within 30 frames (1 s). Three later frames are outliers (−0.74, +0.73, +0.66 ms). The 210 accepted pairs are within 34 µs median and 80 µs p95.
  - From this single board pose, with the measured full-stream lens models cropped to the halves, per-pair PnP gives a first wide-to-tele offset of about 11.9 mm, mostly along image y (the cameras sit side by side, and the sensor is mounted at 90°). The scatter is 1.1–1.3 mm per frame, so this is a rough figure. A calibration needs many board poses.
- Corner detection fixes, found on that scan:
  - OpenCV 4.13's `CharucoDetector` returns corners about +0.5 px off in x and y. `stereo.detect` refines them on the original image: on synthetic renders the bias goes from +0.49 px to 0.002 px and the RMS from 0.70 to 0.06 px.
  - Markers are found on a 5×5 median, with corners next to a single marker accepted, so the printer streaks on the sheet no longer hide them. In the wide half, 63 of 63 corners are found instead of 23.
  - `test_stereo` gains a test with the unrefined path as its negative control. With unbiased corners, the held-out single-pair board size is within −0.23..+0.02 %.
  - The tele's principal point is now held to 4× its reported standard error. A fixed 2 px failed at 3 px off with a std of 1.4 px: a narrow camera's principal point trades off against the rig rotation.

- Live view while recording a camera with no preview stream. The camera-2 stereo bridge configures a single stream, so headless and camera-2 scans used to record blind: the first hand-held calibration attempt had the board in view for only 5 of 45 s. The app now shows the frames it records, downscaled and upright, at about 5 fps. For the stereo stream that is wide on top and tele below. Checked on the SM-N950F with a screenshot during a camera-2 scan.
- Stereo needs a camera-service restart before each session (rooted SM-N950F, android-instruments' shim). Only the first camera-2 session after `setprop ctl.restart vendor.camera-provider-2-5; setprop ctl.restart cameraserver` gets pairs. In later sessions the HAL rejects the dual-mode zoom (`zoom=301 -22`), Samsung's fusion gets the wide image only, and the scan records zero frames. Reproduced twice. The fix belongs in the shim (android-instruments).

- First wide–tele calibration on the SM-N950F (hand-held 45 s scan stcal4 of the ChArUco sheet, 1357 frames, 1317 synchronous pairs). Provisional, so no profile is shipped yet:
  - **Joint fit:** `stereo.joint_refine`, a bundle adjustment of both lens models, the rig and one board pose per frame. The wide lens is held at the measured camera-0 model, cropped to the half. On its own, the wide fit agrees with that model (fx 1133.6 ± 3.6 against 1136.7). Holding it removes a shared focal-length scale that trades against the board distance.
  - **Frame selection:** only frames where the gyro shows the phone nearly still are used. Rolling shutter over the ~30 ms readout makes a moving frame no single snapshot.
  - **Rig, fitted on 41 frames below 0.05 rad/s:** the tele sits 0.84, 11.31, +4.5 mm from the wide, rotated 0.4°. Tele fx is 2162, magnification 1.90; android-instruments' image-matching estimate is 1.88.
  - **Rig, fitted on the 15 frames below 0.03 rad/s:** 1.05, 11.39, −0.18 mm, tele fx 2144. The across-axis offset (11.3–11.4 mm) agrees between the subsets; the along-axis offset and the tele focal length do not yet (4.7 mm, 0.8 %).
  - **Metric check:** board corners triangulated from single pairs the fit did not use (n 64, at about 0.7 m) give the board size +0.25 % median, IQR −1.4..+2.1 %. The 15-frame fit gives +0.5 to +2.0 %. A single pair has about 40 px of disparity, so 1 px of noise is 2.4 %.
- Calibration fixes found on the real scans:
  - The marker search also runs without the median filter and keeps the better result. At 0.7 m the wide half's markers are a few pixels across, and the median erased them (177 frames with the board found, up from 83).
  - Corner refinement windows follow the corner spacing.
  - OpenCV's fits cost roughly the cube of the view count: 10 views 0.18 s, 20 views 1.4 s, and 177 views did not finish in 24 min. Each fit now uses at most 40 views, spread in time.
  - The joint fit uses dense Levenberg–Marquardt. The sparse trust-region solver had not converged after 3000 evaluations; LM converges in 7–10.
  - `calib` prints step timings, and `--bootstrap N` sets the interval refits (200 refits on 40 pairs take about 24 min).
  - `test_stereo` adds a joint-fit test: tele focal length within 0.1 %, offset within 0.05 mm across and 0.5 mm along the axis, and single-pair board size within 0.4 %, starting 1.5 % and 3 mm off.

- New provisional profile `profiles/sm-n950f-stereo.json`: the wide and tele halves of the camera-2 stereo stream and the rig, from the still frames of two phone scans (stcal4 hand-held, stcal5 stop-and-go: 89 frames, 85 pairs).
  - **Rig:** the tele sits at (0.52, 11.02, +1.38) mm from the wide, an 11.1 mm baseline, rotated 0.24°.
  - **Tele:** fx 2154; magnification 1.895.
  - **Held-out check:** single-pair board size +1.05 / +1.40 % median on 86 stcal4 pairs the fit did not use.
  - **Spread:** three fits on different subsets give 11.0–11.4 mm across the axis, −0.2..+4.5 mm along it, and tele fx 2144–2162. The profile records this spread next to the formal errors.
  - Used by the reconstruction's stereo scale stage (below). The app merges its `2.wide`, `2.tele` and rig entries into the phone's measured profile, so camera-0 and camera-2 scans run with the same profile.
- Reconstruction uses the tele half. A capture whose frames carry the stereo pair header is reconstructed on the 720×1080 wide half with the `2.wide` lens. A new stereo scale stage runs after the pose stage, on up to 40 sharp, synchronous pairs (|tele − wide| ≤ 500 µs) spread over the scan:
  - Each reconstructed point is searched along its tele epipolar line over absolute depths of 0.15–3 m. The wide 9×9 patch is mapped fronto-parallel into the tele and scored by NCC. A match needs NCC ≥ 0.8, a single peak lobe at most 4 tele px wide, and nothing else along the line within 0.05 of the peak.
  - Point factor = stereo depth / reconstructed depth; the factor is the median over all matched points. The search does not depend on the IMU scale, so a scan whose IMU scale collapsed (or flipped sign) still gets a factor.
  - It replaces the IMU scale unless `--stereo-report-only` is given. A printed marker, when present, still has the last word. `recon.json` gains `stereo_scale` (points matched, factor, per-frame MAD, the IMU scale error it implies) and `scale_source` (imu, stereo or marker). New `holoscan_recon` options are `--stereo auto|off`, `--stereo-report-only` and `--stereo-frames N`.
  - `test_stereo` (C++) renders a textured, tilted plane through both lens models and the rig: 113 of 117 points match, median factor 1.06999 for a true 1.07. A flat tele matches nothing. A 2 % wrong baseline fails the check (`test_stereo_negative`).
- New `holoscan_stereo_depth` (raw stereo depths of a capture on a pixel grid, no reconstruction) and `python -m holoscan_core.stereo_depth_truth`. The latter compares those depths with the depth of the ChArUco board plane from PnP along the same rays, so the stereo is checked apart from the pose stage. Tested on a synthetic capture with a +3 % depth bias and with none.
- **Stereo depths on the phone are metric to about 2 %:**
  - st3, 13 pairs at 370 mm, 3615 depths on the board: −1.84 % (frame medians 95 % −2.09..−1.57).
  - stcal4, 34 pairs at 502–763 mm, 7895 depths: −1.11 % (95 % −1.81..−0.21).
  - Both are inside the 5 % gate. Both read slightly short, while the held-out triangulated board size of the profile fit read +1.05/+1.40 %. The rig is still provisional.
- **The scale applied to a whole reconstruction is only as good as the pose stage:**
  - st3: the camera barely moved (2 mm span). The IMU scale is 57.5 % low by stereo, with frames agreeing within 0.6 % MAD. The weak path truth says 63 % low (95 % 55–69 %).
  - stcal4: the IMU scale collapsed to about 0 (the camera mostly held still at the board). Stereo matched 5801 points, but the per-frame factors scatter by 17 % MAD. With the factor applied, ChArUco path truth reads +24.5 % with a 29 mm RMS residual over a 363 mm span: the pose stage's own geometry is distorted there, and one factor cannot fix that.
  - stcal5 (60 s stop-and-go): the pose stage failed outright. It gave t_d 1865 ms, an IMU scale 23.7× too large against ChArUco, and a 98 mm path residual over 758 mm. Stereo puts the IMU scale 31× too large, with per-frame factors scattering about 60 %. Both say the IMU scale is unusable; neither scan's path can be scaled into a metric one.
- Fixed: the native capture reader read the file size with `ftell` (32-bit `long` on Windows), so captures above 2 GiB (a 60 s 1440×1080 stereo scan is 2.8 GB) failed to load on the host. Android arm64 was not affected.
- `charuco_truth` handles stereo captures: it splits the frames and uses the `2.wide` lens, and takes the readout from the profile when the stream reports no skew.
- Hand-held "still" is not still. In the stop-and-go scan the stillest 10 % of frames are at 0.032 rad/s, and the pauses between moves sit at 0.07–0.1 rad/s, which is 2–4 px of rolling-shutter skew over a 30 ms readout. Only the first ~8 s and the last ~5 s held below 0.035 rad/s. The scanner HUD shows |ω| live, and a calibration hold should wait for it to drop below 0.02.

- **The tele is now part of the bundle adjustment.** For a wide | tele capture, tracked features in up to 60 synchronous pairs (at most 300 per pair) are matched in the tele. Only pairs taken while the gyro rate over exposure + readout stays below 0.05 rad/s are used: the tele's rows are read at other times than the wide's, and its skew is not reported. Each match becomes a tele observation of the same 3-D point in the VI-BA:
  - **Residual:** the tele pixel error along the epipolar line between the metric point (s times its camera-frame position, through the rig) and the match. So the 11 mm baseline fixes the scale s directly. Jacobians are analytic, except for the gyro bias and time offset, which use finite differences as the other rows do.
  - **Starting scale:** when the IMU's loose scale is more than 10 % off the stereo one, or negative, the VI-BA starts from the stereo scale. Velocities then come from the scaled path, gravity from the mean specific force, and the accelerometer bias from zero.
  - **Accelerometer weight:** set against vision + stereo by variance component estimation. A first pass weights the inertial rows 1e-3; then joint passes rescale the accelerometer noise until its χ² per row matches its redundancy. So the accelerometer's weight only rises from "off" to consistent. The noise density measured above 30 Hz misses bias drift, scale error and timing. On the calibration scans, the inertial rows otherwise outweighed thousands of stereo rows (χ²/row 1300 on stcal4) and dragged the scale with them.
  - **Kinematic rows:** these tie each frame's velocity to the path without the accelerometer (trapezoid rule, tolerance from a 100 m/s³ jerk, 0.3 mm per 33 ms). Without them, a down-weighted accelerometer leaves the velocities free. The velocities drive the intra-frame motion in the rolling-shutter model, and vision then uses them (the rolling-shutter degeneracy): on stcal4 the path residual against ChArUco grew from 29 to 51 mm.
  - **After the VI-BA:** the stereo scale stage only reports (`after_stereo_ba`), and `scale_source` is `stereo_ba`. `recon.json` gains `stereo_ba` (pairs, matches, starting and final scale), and per-pass stereo inliers, tele rms and accelerometer inflation under `vi_ba`.
  - **Options:** new `holoscan_recon` options `--no-stereo-ba` (back to the global factor) and `--stereo-ba-rate`. `--stereo-report-only` also turns the stereo rows off.
  - **Scope:** C++ only; the Python reference has no stereo rows. Scans without stereo are unchanged: on camera-0 scan 123348, `trajectory.tum` is byte-identical between the old and new binaries.
- Test: `test_stereo_ba` builds a synthetic visual-inertial scene with a weak accelerometer and an 11 mm tele rig:
  - The stereo and kinematic Jacobians match central differences (worst 1.1e-7 and 9e-11 relative).
  - From a 25 % wrong start, the VI-BA recovers s within 0.05 % (σ 0.35 %); the accelerometer alone gives +1.5 % ± 2.5 %.
  - With tele depths 3 % long, s follows them (+3.05 %), so the tele rows, not the accelerometer, set the scale.
  - Its negative control (`--bias`, long depths checked against the true scale) fails as it must.
- **Results on the phone's scans** (host, the same code as on the phone):
  - st3 (2 mm of camera motion): 3111 tele observations, 0.14 tele px rms. The accelerometer settles at 50× its measured noise. The per-point stereo check after the BA reads 1.0000. The path is too short for the ChArUco path truth (95 % interval −41..−8 %), and the posterior scale σ (7.8 %) says the same: stereo fixes the points' metric depth, not a 2 mm path's length.
  - stcal4 (hand-held, 363 mm span at 0.66 m): 9100 tele observations, 0.52 tele px rms; the accelerometer settles at 505× its measured noise. ChArUco path truth: **−6.37 %** (95 % −7.29..−5.36), path residual 27.7 mm. Before: +24.5 % and 29 mm with the global stereo factor, and an IMU scale of about 0 without it. The per-point stereo check reads 1.005, so the points are metric to 0.5 %, but the path is 6 % short of them. The scale moves with the accelerometer's weight: vision + stereo alone gives s 0.160 (about +4 % by the same truth), the final VI-BA 0.144. This scan still fails the 5 % gate.
  - stcal5 (60 s stop-and-go, 758 mm span at 0.69 m), where the pose stage used to fail outright (t_d 1865 ms, IMU scale 23.7× too large by ChArUco): the loose IMU scale is −28.5, so the VI-BA starts from stereo (0.154). 6735 tele observations, 0.78 tele px rms; the accelerometer settles at 637× its measured noise, and t_d at −23.2 ms. ChArUco path truth: **−2.70 %** (95 % −2.95..−2.41), path residual 23.0 mm, **inside the 5 % gate**. Per-point stereo check: 1.010.
  - On the SM-N950F, st3 gives the same as the host: s 0.1945 ± 0.0153, the same weighting passes, post-check 1.0000. The phone sat behind the lock screen, where Android keeps the app in the `background` cpuset (CPUs 0–1, two little cores), which big-core pinning cannot leave. So every stage ran 4–6× slower than in an unlocked run (BA 251 s against 42 s; tele matching 7.9 s against 0.5 s on the host).
- Fixed: a dense-stage failure (too little baseline for keyframes) was reported against the VI-BA stage in the app, because the depth stage had not announced itself yet. Checked on the phone: st3 now fails in `depth`.

- New `python -m holoscan_core.rs_calib scan.mcap --profile P [--camera 2]`: the rolling-shutter readout, the camera–gyro time offset, the gyro bias and a per-axis gyro gain, from a scan of the ChArUco board measured with the gyro.
  - **Model:** one global fit. Each frame's camera centre is solved inside every evaluation, and it moves within the frame at the velocity of the neighbouring frames' centres. A free per-frame velocity would make the readout unobservable in front of a plane. The gain is fitted because the readout comes out as shear divided by gyro rotation, so a gyro reading 5 % high gives a readout 5 % short.
  - **Reports:** even/odd-frame fits as the honest spread, and the fit with the readout held at the profile's value and with the gain held at 1.
  - Test: synthetic corners from a gyro reading 5–10 % high, with a bias. Readouts of 24 and 32 ms are recovered from the same 28 ms prior (within 0.5 ms), along with t_d (0.3 ms) and the gain (0.5 %). The negative control: holding the gain at 1 must fit worse.
  - **On the phone's scans it does not pin the readout.** The hand-held calibration scans turn at a median 0.05–0.09 rad/s, which is 2–3 px of readout shear, and translation in front of the board mimics that. stcal4 gave 35.8 ms, with even/odd fits of 32.3 and 31.4; stcal5 gave 33.2, with even/odd fits of 20.5 and 21.0. On stcal5 the corner RMS is the same at 33.2 and 32.0 ms (0.593 px). The gyro gain differs between the two scans (camera x 0.946 against 1.025), so no gain or readout goes into the profile. The static st3 scan shows no mains-flicker bands either (the row spectrum is flat), so flicker cannot time the rows in this room.
  - What would pin it: a capture with the phone held in place and turned briskly (pan and tilt at 0.5–1 rad/s, so 10–20 px of shear) in front of the board.
- **Measured wide readout: 26.5 ms, not 32.** The fix that pins the readout is the board covering many rows, more than turning faster.
  - rsfast1 turned faster (median 0.12 rad/s), but the board, at 0.62 m, covered about 27 % of the rows. It gave 27.2 ms on the full fit, but its even/odd fits gave 16.8 and 18.9 ms: the readout still traded against t_d.
  - rsclose1 had the board at 0.28 m, covering a median 558 of 1080 rows, turned at 0.24 rad/s. It pinned the readout:
    - Readout 27.08 ms (even/odd 25.86 and 26.65), t_d −6.4 ms (−5.95 and −6.26).
    - The gyro gain came out at 0.999, 0.990 and 0.996, so the earlier gain "errors" were the readout/t_d trade-off, not the gyro.
  - `profiles/sm-n950f-stereo.json` now holds 26.5 ms for `2.wide`, with its source. 32.0 ms was camera 0's header skew.
  - **Camera 0's own stream is fine at 32 ms.** rsclose0 is the same close-up taken through camera 0 (1440×1080, 695 board frames, median 0.41 rad/s). It gives 31.72 ms (even/odd 31.70 and 31.65), so the header is right. The two streams also differ in their camera–gyro offset (+2.7 ms against −6.4 ms), so the stereo shim's wide half is read and timestamped differently from camera 0. `sm-n950f-measured.json` keeps 32.0 and records the check. The mono reconstruction takes the header's skew anyway, which outranks the profile.
  - **The centre-crop timing for the app's default 1280×720 stream holds.** The 16:9 band starts at row 379 of the 3024-row active array.

    | rsclose720 (824 board frames, median 0.48 rad/s) | Predicted | Measured |
    |---|---|---|
    | Readout over 720 rows | 23.97 ms | **24.18 ms** (even/odd 24.34 and 24.21) |
    | Camera–gyro offset | +6.68 ms (rsclose0's +2.67 plus 4.01 ms to the band's first row) | **+6.24 ms** (6.27 and 6.28) |

    The readout is within 0.9 % and the offset within 0.45 ms, so the row timing used by the reconstruction and by `charuco_truth` on 1280×720 scans is confirmed.
  - On rsclose0 the gyro gain came out at 1.025 about the camera's x and y axes and exactly 1.000 about z (holding it at 1 raises the corner RMS from 1.38 to 1.58 px). On rsclose720 it is 1.005, 1.002 and 0.996, and on the stereo stream ≈1. So the gyro scale is right, and the rsclose0 x/y values come from that scan. One candidate is a focal length off at its closer focus, which scales tilt but not roll; this is not checked.
  - Re-run on the calibration scans with stereo in the VI-BA (ChArUco truth):

    | Scan | Scale error at 32 ms | Scale error at 26.5 ms | Residual at 32 ms | Residual at 26.5 ms |
    |---|---|---|---|---|
    | stcal4 | −6.37 % (95 % −7.29..−5.36) | **−1.03 %** (95 % −1.84..−0.18) | 27.7 mm | 23.7 mm |
    | stcal5 | −2.70 % (95 % −2.95..−2.41) | **−1.31 %** (95 % −1.61..−0.99) | 23.0 mm | 26.3 mm |

    stcal4 now passes the 5 % gate. stcal5's path residual rose by 3 mm. Scored with 32 ms in the truth instead, stcal4 still reads −1.03 %, so the gain comes from the reconstruction, not from the scoring.
- `stereo.detect` drops ChArUco corners whose sub-pixel window leaves the image. Before this, a close-up board made OpenCV's `cornerSubPix` assert.

Not yet (compute): the pose stages are still CPU-only, with no explicit NEON and no GPU path; there is no NPU/NNAPI path. Capture threads are not pinned. `parallel_for` starts new threads per call instead of keeping a pool.
Not yet (cameras):
- The rig is provisional: the along-axis offset and the tele focal length are not pinned.
- `charuco_truth` still uses the unrefined detector. A uniform half-pixel shift acts like a 0.03° camera rotation, so its scale numbers should barely move; not yet re-run.
- The tele enters the bundle adjustment as sparse observations of tracked features, not yet as dense stereo depth.
- Each readout was measured once, on one phone, from one close-up scan per stream: the stereo wide half (26.5 ms) and camera 0 at 1440×1080 (31.7 ms, matching its header). The app's default 1280×720 stream measured 24.2 ms, matching its crop timing. The tele's readout is not measured.
- Tele matching ignores the tele's own rolling shutter, so it only uses pairs below 0.05 rad/s.
- Stereo needs root and the android-instruments shim, so unrooted phones still use one camera.

## 0.4.1 (2026-11-30)

- On-device reconstruction now uses the measured lens profile when one ships for the phone model (`profiles/<model>-measured.json`, else `<model>.json`). For the SM-N950F this replaces the pinhole profile. On scan 123348, reconstructed on the phone with the measured profile:
  - The ChArUco board comes out 90.00° and 0.9 % anisotropic (the print itself), against 86.1° and 7.5 % with the pinhole profile.
  - Bundle-adjustment reprojection RMS halves, 0.070 px against 0.129 px.
  - The metric scale against the ChArUco PnP truth is −0.05 % (95 % −0.48..+0.32), against +0.84 % with the pinhole profile.

  `--es profile <name>` still selects a profile explicitly; the twin and the emulator CI keep the pinhole `sm-n950f`.
- Marker corners no longer shear the triangulated markers. On scan 123348 with the measured lens profile, 22 of 40 markers now pass the shape checks, up from 6. The resulting scale is −0.05 % against the ChArUco PnP truth (see below). Two detector changes:
  - The edge position is the centroid of the dark-to-light gradient over a window that holds the whole blurred ramp. It was the midpoint of the window's min and max, which on a ramp wider than the window stayed wherever the threshold had put the edge.
  - The quad shape gate now runs on the refined corners. On the coarse hull quad, blur-rounded corners cost a 30 px marker about 10 % of its area, and it was rejected.
- How it was found, using scan 123348. Ideal marker corners give 89.9° corners and a diagonal ratio of 0.991 through the same poses, row times and triangulation. These are predicted in each frame from a homography to the nearby chessboard X-corners, which is local, so a wavy sheet doesn't matter. The pose path is therefore clean, and the shear came from the corners. The residual is a 0.15–0.2 px inward bias on horizontal edges only. It follows the camera's anisotropic blur (σ 0.78 px vertical, 0.57 px horizontal on the chessboard edges). Every edge estimator tried shows it, and triangulation turns an image-fixed bias into a view-dependent shear (91.5° at worst now).
- Test: `test_marker` renders 30–36 px markers under up to 5 px of motion blur in three directions. All must be found, with a mean radial error within 0.1 px. Up to 3 px of blur, every corner must be within 0.35 px and the shear within 0.005; at 5 px the shear must be within 0.01.
- New `python -m holoscan_core.charuco_truth scan.mcap recon_dir --profile <measured profile>`: the metric truth for a real scan with a ChArUco board in view. It runs PnP with an independently measured lens model and fits a similarity to the reconstruction's camera path, with a bootstrap 95 % interval. Each pose is taken from the same frame's trajectory row, interpolated to the board's own mean row time.
- Correction to the 0.4.0 scale numbers. The PnP truth used then matched poses by nearest `t_sensor`. The trajectory anchor sits ~20–30 ms after `t_sensor`, so every frame was scored against the previous frame's pose, and that one-frame lag biased the scale by about −1.8 %. Corrected, on scan 123348:
  - The 0.4.0 phone run (pinhole profile) is +0.84 % (95 % +0.40..+1.22), not −0.98 %.
  - The host run with the spec-sheet fx 975 is +4.35 %, not +2.45 %.
  - The current phone default (measured profile, new detector) is −0.05 % (95 % −0.48..+0.32).

  This closes the earlier gap to the structure check (+0.57 %). The structure check triangulates the chessboard with the reconstruction's own lens model, so it only shows that the markers and the board agree, not that the metric is right: with fx 975 it still reads +0.34 %. The printed board is itself 0.9 % longer in y than in x, and the sheet is flat to 0.37 mm RMS.

Not yet: the scanner still does not use all of the phone.
- **Cameras:** one rear camera only (wide, at 1280×720 of 4032×3024). The telephoto is unused, so there is no stereo baseline. On a rooted SM-N950F, android-instruments' camera shim (commit bbab45c) delivers wide|tele pairs side by side on camera 2 at 28 fps, synchronised within 70 µs after warm-up; holoscan-core does not consume that stream yet. There is no wide–tele extrinsic calibration yet. RAW is unused.
- **Sensors:** every pose sensor is recorded, but reconstruction uses only the gyro and accelerometer. The magnetometer, barometer, rotation vectors and OIS data are unused, and there is no measured IMU noise model.
- **Compute:** only depth runs on the GPU. The pose stages (about 260 s of a 308 s phone run) are CPU-only, with no explicit NEON and no big-core pinning (the thread pool spreads work over all 8 cores, including the 4 slow ones). There is no NPU/NNAPI path for phones that have one.

## 0.4.0 (2026-11-30)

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
- Depth on the GPU: the plane sweep and the 8-path SGM now run as Vulkan 1.0 compute (`core/vulkan/vk_sweep.cpp`; shaders `sweep_cost`, `sgm_path`, `sgm_select`), in the app and in `holoscan_recon --gpu` (`--gpu-only` fails without Vulkan).
  - Census stays on the CPU. Costs and aggregation are fp32 on the GPU, so parity with the CPU is ≥ 97 % of pixels within 1 % depth, not bit-exact.
  - A keyframe the GPU cannot take (more than 8 sources, more than 256 depths, a cost volume over `maxStorageBufferRange`) runs on the CPU. `recon.json` `dense` records `depth_backend`, `depth_maps_accel`, `depth_maps_cpu`, `depth_stage_ms` and `sweep_ms`.
  - App option `depth_backend` (intent extra): `auto` (default) uses the GPU only when the parity self-test passed on this phone; `vulkan` forces it; `cpu` turns it off. The `selftest` action reports `vulkan_sweep` parity and timings.
  - Tests: `test_vk_sweep` checks parity at 5 sizes up to 640×480×128, with a negative control (oracle scaled by 1.03) that must fail; it runs in the Vulkan CI on lavapipe.
  - Host, RTX A2000, real scan 123404 (21 keyframes, 96 depths): the sweep took 13.3 s vs 114.1 s on the CPU (8.6×) and the whole run 207 s vs 304 s. 98.2 % of points agree within 1 mm.
  - Phone, Mali-G71 self-test: 640×360×96 took 362 ms on the GPU vs 1341 ms on the CPU, with agreement 1.0.
  - Phone, full reconstruction in the app of scan 123404 (302 frames, 19 depth maps), CPU run started at thermal status 0 and stayed there: the depth stage took 35.7 s on the GPU vs 175 s on the CPU (4.9×), the sweep 30.7 s vs 172 s (5.6×), and the whole run 308 s vs 446 s. All 19 maps ran on the GPU. 98.1 % of points agree within 1 mm (99.6 % within 2 mm), and the bounding boxes match. An earlier CPU run with the phone already hot took 1916 s. The pose stages (tracks, init, BA, VI-BA: about 260 s) now dominate and still run on the CPU.
- Metric scale from a printed marker. Print [docs/scale-marker-60mm.svg](docs/scale-marker-60mm.svg) (ArUco DICT_4X4_50 id 0, 60 mm black edge) at 100 % and lay it next to the object. Single-camera phones then get metres without trusting the accelerometer.
  - The detector is new code, not OpenCV: adaptive threshold, quad fit, corners from lines fitted to the edge step, and the dictionary's codes with OpenCV's 0.6 error-correction rate.
  - Each corner is triangulated from every view where it appears, using the pose of the image row it lies on (rolling shutter).
  - A marker counts when its four sides agree within 5 %, its diagonals within 5 % and its rays meet within 1.5 px. The scale factor is the printed edge over the triangulated edge, as the median over the markers that count.
  - The app looks for marker id 0 by default. Intent extras: `marker` (`off`, `4x4_50`, `5x5_100`), `marker_size_mm`, `marker_ids` (`0,3`), `marker_apply` (`false` reports without rescaling). Command line: `holoscan_recon --marker 4x4_50 [--marker-size-mm 60] [--marker-ids 0] [--marker-report-only]`.
  - `recon.json` keeps the IMU `scale` and adds `marker_scale` (per-marker edges, `factor`, `imu_scale_error_pct`, `imu_within_5pct`) and `scale_source`.
  - Checked on the real SM-N950F scan 123348, using the 14 mm markers of the ChArUco board as the "printed marker". The truth is an independent ChArUco PnP similarity on the camera centres (215 frames), computed with the lens model measured on this phone (android-instruments calibration, `profiles/sm-n950f-measured.json`). That model fits the scan's own board views best: 0.31 px held-out RMS, against 0.62 px for the pinhole profile.
    - On the phone, in the app (0.4.0, pinhole profile fx 1010 px, dense on the GPU, 272 s), 23 of 40 markers were accepted. The factor was 1.089, and the scale error came out at −0.98 % (95 % −1.5 to −0.6 %), against about −9 % from the accelerometer alone. This passes the 5 % gate on a real phone scan for the first time. The marker stage took 2.0 s on the phone for 60 frames.
    - On the host with the spec-sheet focal length (975 px, 3.5 % short), the result was +2.45 %.
    - On the host with the measured distortion applied, the bundle adjustment reprojection RMS halves (0.07 vs 0.13 px). But the triangulated squares shear (median diagonal ratio 0.93), only 6 markers pass, and the result is −2.2 %. The app therefore keeps the pinhole profile until that shear is understood.
  - Against the board's known geometry, this detector's corners give a 0.52 px homography RMS and a −0.13 px radial bias. OpenCV ArUco with sub-pixel refinement gives 0.78 px and −0.53 px.
  - Not yet:
    - A scan of the printed 60 mm marker itself.
    - The shear with the measured distortion model.
    - A Python port: the C++ core has the marker scale; the Python reference pipeline does not.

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
