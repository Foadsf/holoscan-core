# Study: the rear flash LED as an active 3D sensor

## Verdict

- **The interleaved lit and unlit capture works on the SM-N950F and ships as an opt-in mode.** Per-request flash through Camera2 is deterministic: header bit 0 matched the image on every one of 98 lit frames, with no false lit frame. The tone curve can be made linear, giving flash signal proportional to exposure within 0.9 %. Mains flicker is negligible in this room.
- **The HAL does not switch the LED at frame boundaries.** The LED reaches half power 4.5–4.9 ms after a lit frame's first row starts exposing, and goes off at the same point of the next frame (0.4 ms RMS jitter). A lit frame's top rows are dark, and the frame after it has lit top rows: 13 % of the rows at 640 × 480, 2 % at 1280 × 720, whose crop hides most of it. Reconstruction therefore sets aside the lit frame and the frame after it, and a burst needs at least 3 frames (default 4).
- **Intra-frame row bands work but are not a product path.** Only Samsung's camera flash node switches the LED while the camera is open, and it needs root. Each write takes about 0.7 ms, so userspace can square-wave the LED up to about 500 Hz. Turn-on is slow (time constant about 0.76 ms) and turn-off fast (under one row). At 200 Hz, 19 % of a frame's rows are fully lit and 46 % fully unlit.
- **Photometric stereo with the moving LED (phase 3) does not work well enough to use.** On the twin, with true poses and the true surface, flash normals are off by 28° median (19° on the best-conditioned third). The light moves with the camera, so the angle between normal and light changes by only 0.16 (median) over a 6 s orbit, and every point's Gram matrix has a condition number of 100 or more. Mesh normals are better than that, so the core solver stays unfed and nothing was fused (DEN-08).
- **Phase 2 was not shown to help, and parts of it are moot.**
  - In the interleaved mode the plane sweep sees only unlit frames, so flash highlights never reach the matching, and there is nothing to mask.
  - Albedo from the flash-only image needs normals, the step that failed above.
  - Shadow depth edges are a few pixels wide (2.7–4.9 px for 5–10 cm steps at 0.4 m). Testing them needs the edge truth scan, which was not made.
- **Not measured on the phone yet:** the beam profile, the inverse-square falloff, and the SNR at 0.3, 0.5 and 1 m (they need the phone on a stand facing a white wall), and the flash-against-no-flash truth scans. The protocol went to the coordinator (below). Nothing is on by default, and no gate was changed.

## Data and what is and isn't a phone measurement

Phone results come from the rooted SM-N950F, camera 0 (the wide camera with the rear LED), recorded on 2026-12-03 with the phone lying still on a desk facing whatever was in front of it. The distance to that scene was not measured. They are in `flash/phase0/summary.json` and `flash/phase0/rs.json`. Twin results come from the sim3d twin, carry `"sim3d_twin": true`, are in `flash/twin/`, and are never phone measurements. The gates in `docs/UNITS.md` are unchanged.

## What the flash can and cannot do (physics budget)

- **No time of flight.** A frame integrates for milliseconds, and the LED switches in hundreds of microseconds (measured below), so no phase can be resolved. The modulation that works is per frame (a lock-in at frame rate) or within one frame through the rolling shutter. Rows are 33 µs apart in the 1280 × 720 stream and 67 µs at 640 × 480.
- **Inverse-square cues need linear radiometry and a calibrated beam.** The default tone curve is not linear; `tonemap=linear` makes it so (measured below). The beam and the camera's vignetting multiply, so they are calibrated together against a matte wall (`python -m holoscan_core.flash beam`, not yet run).
- **Thin shadows.** The LED is about 1 cm from the lens. A depth step from z1 to z2 casts a shadow f·b·(1/z1 − 1/z2) wide. At f ≈ 976 px (1280 × 720), b = 1 cm, z1 = 0.4 m and z2 = 0.5 m that is 4.9 px; from 0.4 to 0.45 m it is 2.7 px. The shadow falls on one side of the occluder only.
- **Near range only.** Irradiance falls as 1/r².
- **The light moves with the camera.** For photometric stereo, the light directions to a surface point are almost its viewing directions, and a hand-held arc puts them on a narrow cone (phase 3).

## Phase 0: measurements on a still phone

All captures are camera 0 through the app's own capture path (`flash=interleave`, `tonemap`, `exposure_us`, `iso`), pulled and analysed with `python -m holoscan_core.flash`.

| Item | Result |
|---|---|
| 0.1 Per-frame alternation | Period 2, linear curve: 59 of 59 lit frames by bit 0 are bright; 0 flag-against-image disagreements, and `FLASH_STATE` FIRED on exactly those frames. Period 3, default curve: 39 of 39, 0 disagreements. `request_result_mismatch` is 0. |
| Where in the frame the LED switches | Half on 4.54 ms (640 × 480) and 4.93 ms (1280 × 720) after the first active-array row starts exposing (1 ms exposures, std 0.40 and 0.42 ms). Half off 4.81 and 4.97 ms into the next frame. With a 4 ms exposure the half point reads 5.94 ms, because of the slow rise. Rows of the next frame that are lit: 13.4 % at 640 × 480, 1.9 % at 1280 × 720. |
| 0.2 Linear radiometry | Linear curve at ISO 200: flash signal 18.37, 36.59 and 72.69 luma at 2.5, 5 and 10 ms. Fitted line through the origin 3.64 luma per ms at ISO 100 equivalent, worst residual 0.9 %. Default curve (negative control): 57.9, 88.1, 113.0, worst residual 44 %, free-line intercept 45 luma. The 20 ms points are excluded from both fits: the LED is on for one frame period starting mid-readout, so a 20 ms exposure leaves the central rows partly unlit (61 luma, not 145). RAW was not needed. |
| 0.3 Flash-only SNR (unknown distance, central 20 %) | Linear curve, 10 ms, ISO 200: flash 72.7 luma over 12.6 ambient. Per-pixel noise of one flash-only image 3.7 luma (measured over 29 lit frames): SNR 19.7 per pixel. One unlit frame's noise is 1.6 luma; the lit frame's shot noise makes up the rest. Not yet measured at 0.3, 0.5 and 1 m. |
| 0.4 Beam profile and falloff | Not measured (white-wall protocol below). |
| 0.5 Mains flicker | Flash off, linear curve, ISO 200. The 100 Hz component of the difference between consecutive frames is 0.21 % of the ambient at 4 ms, 0.04 % at 10 ms (one flicker period) and 0.02 % at 20 ms. In a flash-only image at 4 ms that is about 0.03 % of the flash signal: negligible here. Exposures that are a multiple of 10 ms cut it by a further factor of 5. |
| 0.6 Rolling-shutter pulses (root) | The LED class node `/sys/class/leds/torch-sec1/brightness` (s2mpb02, 0–15) changes nothing while the camera is open. `/sys/class/camera/flash/rear_flash` and `rear_torch_flash` light the LED. A write takes 0.69–0.71 ms median (an I2C transfer; p99 up to 1.07 ms). At 1 and 2 kHz the loop falls behind (p99 lateness 0.34 s and 1.9 s), so about 500 Hz is the ceiling. Fitted from 200 Hz, 50 % duty (100 µs exposure, 1280 × 720): row time 33.30 µs, against 33.38 µs from the header's 32.0 ms full-array skew cropped to the stream; LED switching at the end of the write; turn-on time constant about 0.76 ms; turn-off under one row; 19 % of rows fully lit and 46 % fully unlit. Fit residual 0.16 of the lit level (RMS) against a 0.47 spread of the data, well above the noise, so part of it is model error. At 500 Hz and above the LED never reaches full power, and the rise/amplitude fit degenerates. |

## Phase 1: the opt-in interleaved capture

`--es flash interleave [--ei flash_period 3..8]` (default 4) runs a repeating burst of `flash_period` Camera2 requests, the first with `FLASH_MODE` TORCH. Exposure is manual: AE is switched off at what it converged to (capped as usual), so the light cannot move it. Header bit 0 marks the lit frames, from the capture result. Reconstruction (`core/src/flash.cpp`) sets aside each lit frame and the frame after it (spill) when `session.json` says `controls.flash.mode` `interleave`, and only then: a torch toggled from the HUD mid-scan, or a continuous torch the HAL lit late, also mixes lit and unlit frames, and keeps every frame. Tracking, the VI-BA and the plane sweep then see one lighting. `recon.json` gains `flash`, which reports the counts and whether the lit frames' spacing matches the recorded period. The format is in `docs/FORMAT.md` (Flash). Interleave records on camera 0 and never tries the wide | tele stereo stream, whose flash control is unmeasured. The UI keeps torch on/off only.

The twin lights the same frames with sim3d's camera-attached torch (shadows included), switched at the measured 4.7 ms per row, so its lit frames have dark top rows and its spill frames lit top rows like the phone's.

On the twin, the same orbit (6 s, 320 × 240, seed 7) was recorded plain and interleaved (period 4) and reconstructed with the native `holoscan_recon`. It was scored by `evaluate.py` with the unchanged gates (`flash/twin/phase1_recon.json`). The interleaved capture's 45 lit and 45 spill frames left the pose and dense stages, which ran on its 90 clean frames:

| | Plain (180 frames) | Interleaved (90 clean frames) |
|---|---|---|
| ATE (Sim3) | 1.47 mm | 1.50 mm |
| Scale error | 6.8 % (fails 5 %) | 4.8 % |
| Rotation error | 2.30° (fails 1°) | 1.44° (fails 1°) |
| t_d error | 0.18 ms | 0.08 ms |
| Surface accuracy | 4.32 mm | 4.04 mm |
| F-score at 10 mm | 0.85 | 0.75 |

Both fail the rotation gate, the plain one also the scale gate. That is this seed's known VI-BA heading error: the same 2.30° and 6.8 % are recorded in PR #13 without any flash. The interleaved poses are no worse on this single seed. The coverage cost of using half the frames shows in the F-score. At 1280 × 720, where the spill is only 2 % of the rows, the spill frames could probably be kept for tracking. That was not tested.

## Phase 2

- **Specular masking in the plane sweep: not needed in this mode.** The sweep uses only unlit frames, so the flash's highlights never enter the matching. With a continuous torch they would. The normal-towards-camera constraint a highlight carries is the phase-3 problem in another form.
- **Colour with the room light removed: not implemented.** The flash-only colour is albedo × beam × cos / r². Removing the cosine needs normals better than the mesh's, which phase 3 could not give. There is also no colour truth to score it against.
- **Depth edges from shadows: not evaluated.** The geometry says 2.7–4.9 px at 1280 × 720 for 5–10 cm depth steps at 0.4 m, on one side of each occluder. Scoring it needs the sharp-edged box scan.

## Phase 3: photometric normals with the moving LED

`python/holoscan_core/flash_ps.py`:
- Per surface point, the flash-only value is the lit sample minus the time-interpolated samples of the same 3D point in the clean neighbours, with rolling-shutter row poses.
- It is scaled by r² over the beam, against the direction to the LED at C + R·(1 cm, 0, 0).
- It is solved by least squares with Huber reweighting (the core's `photometric_normal` with ambient 0).

Synthetic check: with a wide spread of lights it recovers normals to 0.19° median. With lights on a narrow 54° arc and 0.5 % noise it gets 1.6° median, but the condition number is about 1200, so it amplifies noise strongly.

On the twin with oracle geometry (`flash/twin/oracle.json`: 320 × 240, 6 s, seed 7, period 2, every row lit; an optimistic bound, run before the spill model), over 20 000 points on the true surface:

| | Points | Median error |
|---|---|---|
| Condition number < 1000 | 3406 | 19.1° |
| 1000–10 000 | 3234 | 26.2° |
| > 10 000 | 3362 | 38.9° |
| All solved | 9997 | 28.2° (p90 76°) |
| Negative control: no ambient subtraction | 10 016 | 36.5° |
| Negative control: lights from the wrong frame | — | none pass the condition limit |

No point reached a condition number under 50. With the true normals, the per-point correlation between the flash signal and n·l is 0.23, and n·l spans only 0.16 across a point's views. The small shading change is swamped by what else varies between views: Blinn-Phong highlights, texture sampled at a different footprint per view, and 8-bit sRGB quantisation of a difference. A real reconstruction adds pose and mesh error on top. So the recon-based path (`flash_ps recon`) was not run on phone scans, and DEN-08 (fusion) was not attempted. What could change this: a light that does not sit on the lens (an external flash), or scans that orbit the object on two axes.

## Truth scans still to do (protocol sent to the coordinator)

1. **White wall.** The phone on a stand, square to a matte white wall, back of the phone at 0.30, 0.50 and 1.00 m (tape-measured): `flash.beam` for the beam profile and inverse-square falloff, `flash.snr` per distance.
2. **The same hand-held motion twice, flash interleaved and off, on four objects:**
   - the ChArUco board, scored with the accuracy session's `phone_bench` (dense flatness and coverage);
   - a sphere or cylinder of calliper-measured diameter;
   - a sharp-edged box;
   - a textureless matte object.

Only the opt-in mode exists for these. A flash step would need to beat no-flash on them before becoming a default.

## Verified and not verified

- Verified on the phone:
  - bit 0 against the image (98 lit frames), the request/result tallies and the linear tone curve;
  - linearity to 0.9 % over 2.5–10 ms, and the negative control on the default curve;
  - flicker in this room;
  - the LED's switching point, jitter and spill at two stream sizes;
  - which sysfs node drives the LED with the camera open, write cost, turn-on and turn-off, and the row time;
  - the app's debug build installed with `install -r`, and the phone left with no test files and adb back to non-root.
- Verified on the host and twin:
  - `test_flash` and its negative control (C++);
  - `FlashPlanTest` (JVM);
  - `python/tests/test_flash.py`: the analysers on synthetic captures with known answers, the negative controls, and the twin's extras, report fields and LED timing;
  - the twin oracle and twin reconstructions above.
- Not verified:
  - the beam, the falloff and SNR against distance;
  - any hand-held phone scan in interleave mode, including whether its unlit frames track as well as a plain scan's on the phone;
  - interleave on the stereo stream;
  - phases 2 and 3 on phone truth;
  - devices other than the SM-N950F.

## Reproduce

- Phase 0 on the phone: `python tools/ledpulse/phase0.py --serial <serial> --work <scratch> --out <dir> --steps alt,lin,lindef,flk,rs --ledpulse build/ledpulse/ledpulse`. The `rs` step needs `adb root`. Build ledpulse dynamically linked (a static Bionic binary aborts on TLS alignment): `<ndk>/toolchains/llvm/prebuilt/<host>/bin/aarch64-linux-android24-clang -O2 -o build/ledpulse/ledpulse tools/ledpulse/ledpulse.c`.
- Analysers: `python -m holoscan_core.flash {alternation,switch,snr,linearity,flicker,beam,rsbands} ...`.
- Twin phase 1: `docs/studies/flash/scripts/twin_recon.py`. Twin phase 3 with oracle geometry: `docs/studies/flash/scripts/twin_oracle.py` (both need sim3d's `src` on `PYTHONPATH`).
- Photometric normals on a reconstruction: `python -m holoscan_core.flash_ps recon SCAN.mcap RECON_DIR`.
