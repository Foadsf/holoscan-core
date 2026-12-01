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
| Attachment `session.json` | the scan parameters and the controls actually applied (AE/AF lock outcome, exposure, ISO) |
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
| 92 | u32 | pixel_format | 1 = Y8 (luma plane of YUV_420_888) |
| 96 | u32 | flags | bit 0 torch, 1 AE locked, 2 AF locked, 3 OIS on, 4 flash fired, 5 intrinsics from `LENS_INTRINSIC_CALIBRATION` |
| 100 | u32 | payload_bytes | |
| 104 | f32 | gyro_norm_rad_s | NaN when unknown |
| 108 | u32 | timestamp_source | 0 unknown, 1 realtime |
| 112 | i64 | t_arrival_ns | `elapsedRealtimeNanos()` on arrival; diagnostics only |
| 120 | — | reserved | zero |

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
| `recon.json` | schema `holoscan_core.recon/1`: intrinsics and their source, `t_d`, gyro and accel bias, scale, gravity, BA statistics, dense statistics |
| `points.ply` | dense point cloud (binary little-endian PLY) |
| `mesh.ply` | TSDF mesh (marching tetrahedra) |
| `mesh.glb` | the same mesh as binary glTF 2.0 with area-weighted vertex normals |
| `mesh.stl` | the same mesh as binary STL, in millimetres (see below) |
| `points.step` | ISO 10303-21 point set in millimetres (thinned to at most 200 000 points) |
| `mesh_print.stl` | only with `--printable` (app: `--es printable true`): a closed solid for 3D printing, binary STL in millimetres (see below) |

### `mesh.stl`

Binary STL: an 80-byte header that starts with `holoscan_core mesh, binary STL, millimetres, z up` and is padded with spaces (it never starts with `solid`, which readers take for ASCII STL), the facet count as a little-endian uint32, then 50 bytes per facet: the unit normal from the winding (zero for a zero-area facet), three vertices (float32) and a zero uint16. There is one facet per `mesh.ply` face, in the same order. Coordinates are the reconstruction's metric frame (gravity along −z) times 1000, because slicers read a unitless STL as millimetres. The mesh is the open TSDF surface, so it has holes and loose fragments; it is not a closed solid. The C++ core (`write_stl`) and Python (`dense.write_stl`) write the same bytes.

### `mesh_print.stl` (printable solid)

`mesh.ply` is cleaned (zero-area faces removed; components with fewer than max(100, 0.2 % of all) faces dropped; boundary loops of at most 60 edges closed with a fan around their centroid), then closed into a solid on a flat base. The top of the solid is the highest surface point above each node of a horizontal grid whose spacing is twice the median edge length. Grid nodes the scan did not see, inside the footprint, get the harmonic interpolation of the ones it did see. The footprint is the set of cells the surface touches, closed by 3 cells, with its interior holes filled; only its largest connected region is kept, and cells that touch only at a corner are joined. Walls go down to a flat bottom 3 mm below the lowest top point. The result is closed and 2-manifold by construction: every edge has two faces that traverse it in opposite directions, and no vertex is pinched. Surfaces under an overhang are not represented, because the solid has one height per grid node. `recon.json` `dense.print` holds the checks of the raw surface, the cleaned surface and the solid (`boundary_edges`, `nonmanifold_edges`, `misoriented_edges`, `nonmanifold_vertices`, `components`, `euler`, `volume_m3`, `watertight`, `manifold`), the cleanup counts and the grid. `holoscan_mesh_print mesh.ply out.stl` does the same to an exported mesh.

The app's reconstruction result (`onReconDone`, `status.json`, and the `recon` object of `report_<run>.json`) links the files as `mesh_url` (`mesh.glb`), `ply_url` (`mesh.ply`), `stl_url` (`mesh.stl`) and, when the solid was written, `print_stl_url` (`mesh_print.stl`). The web UI shares them with `exportFile("glb" | "ply" | "stl" | "print_stl" | "points_step")`; the STL files go out as `model/stl`.
