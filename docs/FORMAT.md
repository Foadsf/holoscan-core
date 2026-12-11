# Capture format (MCAP profile `holoscan_core`)

A scan is one [MCAP](https://mcap.dev) file written on the phone by the C++ core (`core/src/capture.cpp`, `core/src/mcap_writer.cpp`) and read on the host by `python/holoscan_core/mcapio.py`. The Python writer produces byte-identical files (tested in `python/tests/test_capture_io.py`), and any MCAP reader can open the file, list its channels and dump messages.

## Records

| Record | Content |
|---|---|
| Header | profile `holoscan_core`, library `holoscan-core <version>` |
| Schema | `holoscan_core.FrameV1` and `holoscan_core.SensorEventV1`, encoding `holoscan-core-c-struct`; the schema data is a plain-text description of the layout below |
| Channel | `/camera/<id>/image` per camera, `/sensor/<name>` per Android sensor type (`/sensor/gyroscope_uncalibrated`, `/sensor/accelerometer`, unknown types as `/sensor/type_<n>`), message encoding `holoscan-core-le` |
| Message | log time = frame `t_sensor_ns` or `SensorEvent.timestamp`; publish time = arrival time |
| Attachment `device.json` | phone model, Android version, every camera's characteristics (sizes, orientation, facing, timestamp source, intrinsics if published), sensor list |
| Attachment `session.json` | the scan parameters and the controls actually applied (AE/AF lock outcome, exposure, ISO, `controls.focus` and `controls.flash`: see below) |
| Attachment `stats.json` | frames, sensor events, drops, queue overflows, write errors |
| Metadata `holoscan_core` | `run_id` |

All integers and floats are little-endian. Timestamps are signed 64-bit nanoseconds on `CLOCK_BOOTTIME` when the camera reports `SENSOR_INFO_TIMESTAMP_SOURCE = REALTIME`.

## `holoscan_core.FrameV1` (128-byte header + payload)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0 | u32 | magic | `0x46443353` ("S3DF") |
| 4 | u16 | version | 1 |
| 6 | u16 | header_bytes | 128 |
| 8 | i64 | t_sensor_ns | `SENSOR_TIMESTAMP`: start of exposure of row 0 |
| 16 | i64 | exposure_ns | |
| 24 | i64 | frame_duration_ns | |
| 32 | i64 | rolling_shutter_skew_ns | row 0 to last row; 0 if unknown (API < 23) |
| 40 | i64 | frame_number | |
| 48 | i32 | iso | |
| 52 | f32 | focus_distance_diopters | |
| 56 | f32 | focal_length_mm | |
| 60 | f32 ×4 | fx, fy, cx, cy | payload pixels, OpenCV convention; 0 = unknown |
| 76 | f32 ×2 | ois_shift_x_px, ois_shift_y_px | mean OIS sample shift, as reported (API 33+) |
| 84 | u16 ×2 | width, height | payload size |
| 88 | u32 | row_stride | bytes per payload row (the app writes compact rows: stride = width) |
| 92 | u32 | pixel_format | 1 = Y8 (luma plane of YUV_420_888) at the start of the payload |
| 96 | u32 | flags | bit 0 torch (the capture result reports `FLASH_MODE` TORCH: every frame of a continuous-torch scan, the lit frames of a flash-interleaved one), 1 AE locked, 2 focus held (AF locked, or AF off with the lens stationary; always clear on a wide | tele stereo stream, whose bridge echoes the requested AF mode), 3 OIS on, 4 flash fired, 5 intrinsics from `LENS_INTRINSIC_CALIBRATION` |
| 100 | u32 | payload_bytes | Y plane (`row_stride × height`) plus the chroma plane when present |
| 104 | f32 | gyro_norm_rad_s | NaN when unknown |
| 108 | u32 | timestamp_source | 0 unknown, 1 realtime |
| 112 | i64 | t_arrival_ns | `elapsedRealtimeNanos()` on arrival; diagnostics only |
| 120 | u8 | chroma_format | 0 = none (every file written before colour: these bytes were reserved and zero); 1 = CbCr8, see below |
| 121 | u8 | chroma_subsample | `s`: luma pixels per chroma sample along each axis (the app and the twin write 4) |
| 122 | u8 | colour_encoding | YCbCr matrix and range: 0 unknown (decoded as JFIF), 1 JFIF (BT.601, full range), 2 BT.601 limited, 3 BT.709 limited, 4 BT.709 full |
| 123 | — | reserved | zero |

### Chroma plane (`chroma_format` 1)

The payload is the Y plane followed by `2 × ceil(width / s) × ceil(height / s)` bytes: interleaved Cb, Cr, row-major, rows compact. Sample `(i, j)` is the mean of the camera's chroma over luma pixels `[s·i, s·i + s) × [s·j, s·j + s)` (the app averages 2 × 2 samples of the 4:2:0 planes), so its centre is at luma pixel `(s·i + (s − 1)/2, s·j + (s − 1)/2)`. At `s = 4` colour adds 12.5 % to a frame; on the phone one chroma sample still covers less surface than a TSDF voxel, so the mesh colour loses nothing to it. A reader that only needs luma reads `row_stride × height` bytes and ignores the rest, so luma-only tools keep working on colour scans, and colour-aware readers treat a frame with `chroma_format` 0 as grey.

`colour_encoding` is what the camera said: Camera2 delivers `YUV_420_888` as JFIF unless the image's dataspace says otherwise (`Image.getDataSpace()`, API 33+); older devices record 1. R′G′B′ from the matrix is taken as sRGB-encoded.

### Held focus (`session.json` `controls.focus`)

Before recording, the app runs AF once, reads where it settled (`LENS_FOCUS_DISTANCE`), and requests that distance with AF off for the whole scan, so the focal length cannot move with refocusing. `mode` is `manual` when three consecutive capture results pass the hold rule recorded in `hold_rule`: `distance` (the camera's `LENS_INFO_FOCUS_DISTANCE_CALIBRATION` is APPROXIMATE or CALIBRATED, so the reported distance is in diopters) needs AF off, the lens not moving and the requested distance within 0.05 D; `lens_state` (UNCALIBRATED or not reported, where the reported distance need not echo the request) needs AF off and a reported lens state that is not MOVING; `manual_requested_not_seen` when they do not within 1.5 s; `af_locked` / `af_unlocked` on cameras without manual focus (no `MANUAL_SENSOR`, no AF mode OFF, or a minimum focus distance of 0), which keep the AF lock; `fixed` without a focuser; `unverified` on a wide | tele stereo stream (`capture_mode.mode` `stereo`), whose bridge reports the requested focus and AF off back without applying them, with `held` false and, in `reported_mode`, the mode its capture results would otherwise give. `held`, `af_diopters` (where AF settled) and `diopters` (the distance requested) go with it, and `note` explains anything short of `manual`. Every frame's `focus_distance_diopters` then reports the held distance. When the phone's bundled profile gives the focus its intrinsics were measured at (`cameras.<id>.focus_diopters`), `calibration` holds `profile`, `focus_diopters` and `delta_diopters`, plus a `warning` (also in the scan report's `warnings`) when the gap exceeds 1 D. The twin holds 2.3 D.

### Flash (`session.json` `controls.flash`, report `flash`)

The scan intent's `flash` extra is `off`, `torch` (continuous) or `interleave`; without it the UI's torch choice holds. `interleave` (opt-in, intent only; `flash_period` 3–8, default 4) records on the first back camera, never the wide | tele stereo stream, switches AE off at the exposure and ISO it converged to (capped by `exposure_cap_us` as usual), and repeats a burst of `flash_period` requests whose first has `FLASH_MODE` TORCH, so one frame in `flash_period` is lit. It is refused, with the reason in `note`, without `MANUAL_SENSOR` or a flash unit. `controls.flash` holds `mode` (what ran: `off`, `torch` or `interleave`), `period` (0 unless interleaved), `lit_phase` (0: the first frame of each burst), `tonemap_requested` and `tonemap_reported`. The `tonemap` extra `linear` asks for a linear contrast curve (`TONEMAP_MODE_CONTRAST_CURVE` through (0, 0) and (1, 1)); `exposure_us` and `iso` fix the exposure for measurements (`controls.exposure.mode` `manual_forced`). The report's `flash` adds per recorded frame what was requested and reported: `frames`, `lit_requested`, `lit_reported`, `request_result_mismatch`, `fired_on_lit` and `fired_on_unlit` (`FLASH_STATE` FIRED), and the mean luma of the lit and unlit frames by row third (`mean_luma_lit_thirds`, `mean_luma_unlit_thirds`, top first), where a lit frame lit for part of its readout shows. Reconstruction sets the lit frames, and the frame after each (the LED switches mid-readout), aside when `controls.flash.mode` is `interleave`, and only then: a torch toggled from the HUD mid-scan also mixes lit and unlit frames and keeps them all. Poses and depth come from the clean unlit frames; `recon.json` `flash` reports the counts and whether the lit frames' spacing matches `period`. The twin lights the same frames with sim3d's camera-attached torch and reports `tonemap_reported` `not_modelled`.

## `holoscan_core.SensorEventV1` (40 bytes)

| Offset | Type | Field |
|---|---|---|
| 0 | i64 | t_ns (`SensorEvent.timestamp`) |
| 8 | i32 | type (Android `Sensor.TYPE_*`) |
| 12 | i32 | accuracy |
| 16 | f32 ×6 | values[0..5]; uncalibrated sensors carry their bias estimate in values[3..5] |

## Compatibility rules

- A reader rejects a frame whose magic or version it does not know, and skips channels whose schema it does not know.
- New fields go into the reserved bytes or a new schema version (`holoscan_core.FrameV2`); offsets of existing fields never move.
- Frame and sensor messages are written in arrival order. Readers sort by log time.

## Reconstruction outputs (`holoscan-core recon -o DIR`)

| File | Content |
|---|---|
| `trajectory.tum` | `t_s tx ty tz qx qy qz qw` per frame anchor (mid-exposure of the middle row), metric, gravity along −z |
| `recon.json` | schema `holoscan_core.recon/1`: intrinsics and their source, `t_d`, gyro and accel bias, scale, gravity, BA statistics, dense statistics (`dense.colour`: source `chroma`, `luma` or `mixed`, encoding, keyframes used, vertices seen / filled / uncoloured, exposure gains; `dense.deferred_exports`: the files left for later, see below), and `processing_profile` when the device profile was applied (`name` full / balanced / light, `total_ram_mb`, `avail_ram_mb`, `budget_mb`, `depth_budget_mb`, `memory_limited`, `threads`) |
| `points.ply` | dense point cloud (binary little-endian PLY): `float x y z`, `uchar red green blue` (sRGB) |
| `mesh.ply` | TSDF mesh (marching tetrahedra): vertices `float x y z`, `uchar red green blue` (sRGB), then the faces |
| `mesh.glb` | the same mesh as glTF 2.0: `POSITION`, `NORMAL`, `COLOR_0` (linear RGB as the glTF specification requires, unsigned short normalized VEC4) and a non-metallic material |
| `mesh.stl` | the same mesh as binary STL, in millimetres (see below) |
| `points.step` | ISO 10303-21 point set in millimetres (thinned to at most 200 000 points) |

Colour (native core, `core/src/colour.cpp`): after meshing, every vertex is projected into up to 32 keyframes with their rolling-shutter row poses, kept where a z-buffer of the mesh says it is visible, and averaged in linear light, weighted by viewing angle, distance and sharpness, with each keyframe's exposure × ISO normalised to the median keyframe. Vertices no keyframe sees take their neighbours' colour. A luma-only capture gives grey levels by the same path. The Python reference pipeline writes no colour.

### `mesh.stl`

Binary STL: an 80-byte header that starts with `holoscan_core mesh, binary STL, millimetres, z up` and is padded with spaces (it never starts with `solid`, which readers take for ASCII STL), the facet count as a little-endian uint32, then 50 bytes per facet: the unit normal from the winding (zero for a zero-area facet), three vertices (float32) and a zero uint16. There is one facet per `mesh.ply` face, in the same order. Coordinates are the reconstruction's metric frame (gravity along −z) times 1000, because slicers read a unitless STL as millimetres. It is the same surface as `mesh.ply`, unchanged, as geometry only: binary STL has no standard vertex colour, so the colours stay in `mesh.ply` and `mesh.glb`. It is written only when the dense stage produced a mesh (an empty mesh fails the reconstruction before any export). The C++ core (`write_stl`) and Python (`dense.write_stl`) write the same bytes.

The app's reconstruction result (`onReconDone`, `status.json`, and the `recon` object of `report_<run>.json`) links the files as `mesh_url` (`mesh.glb`), `ply_url` (`mesh.ply`) and `stl_url` (`mesh.stl`). The web UI shares them with `exportFile("glb" | "ply" | "stl" | "points_step")`; the STL goes out as `model/stl`.

Deferred exports: the app reconstructs with `defer_exports`, so `recon_<run>/` holds no `mesh.stl` or `points.step` until they are exported. `exportFile("stl")` and `exportFile("points_step")` first write the missing file from `mesh.ply` or `points.ply` (`write_deferred_export`: the same bytes the reconstruction would have written, under a temporary name and then renamed). With adb, `holoscan_recon --write-deferred recon_<run> stl|step` does the same. `dense.deferred_exports` lists the deferred files (`[]` when none), and `dense.step_points` gives the count the STEP file will hold. Reconstructions made before this change keep both files.
