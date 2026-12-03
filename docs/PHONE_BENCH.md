# Phone accuracy and precision benchmark

`python -m holoscan_core.phone_bench` scores a reconstruction of a real SM-N950F scan against a printed ChArUco board in the scene (10 x 8 squares of 20 mm, 14 mm 5x5_100 markers: the stcal sheet). Results are files in `results-phone/<model>/`, written by the tool, tagged `"source": "phone"` (a real capture) with the host that ran the reconstruction. They are never twin results, and the gates of [UNITS.md](UNITS.md) do not apply to them (those are twin gates).

```sh
python -m holoscan_core.phone_bench run scan_stcal4.mcap recon_stcal4 --scan stcal4 --config main --profile app-profile.json --host "laptop cpu" -o results-phone/sm-n950f
python -m holoscan_core.phone_bench table results-phone/sm-n950f/bench_*.json
```

## Truth

- **The board.** It is flat, and its corners lie on a 20 mm grid. The print size is not yet measured: printers rescale (android-instruments measured 0.947 on one print), and this sheet read about 0.9 % longer in y than in x on scan 123348. `--square-mm` and `--square-mm-y` take the measured sizes once they exist ([capture protocol](#repeat-scans)). Until then, every absolute size below carries the print's unknown scale, which is common to all scans and configurations. Comparisons between configurations and the spread across scans do not depend on it.
- **No lens model in the truth.** Every board metric uses the reconstruction's own path, intrinsics and readout, and the board's geometry. A focal-length error in a profile cannot move the truth and the result together.

## Metrics

| Key | What it measures |
|---|---|
| `board.corners` | ChArUco corners triangulated from all frames that see them (each observation at its own row time on the reconstructed path), keeping only observations within 2 px. A path that is not consistent with itself leaves few corners. |
| `board.corner_rms_se3_mm` | Corner positions against the true grid after a rigid fit: scale errors count. Compare `accuracy_mm`. |
| `board.corner_rms_sim3_mm`, `corner_flatness_rms_mm` | The shape error alone (similarity fit), and the RMS distance of the corners from their own plane. |
| `board.edge_scale_error_pct` | Median length of neighbouring-corner edges against the square size. |
| `board_segments` | The same edge scale with corners triangulated within each 100-frame segment alone: `median_pct` is the path's local metric scale, and `sd_pct` how much it changes along the scan. |
| `dense_mesh.*` | Mesh vertices over the board's inner area, moved into the board frame by the rigid corner fit: distance to the board plane (`to_board_rms_mm`, `to_board_median_abs_mm`), to their own plane (`flatness_rms_mm`), area coverage, and off-surface vertices. Only vertices within 15 mm of the plane count, so an RMS is bounded by the band (uniform noise over ±15 mm reads 8.7 mm). |
| `path_scale` | `charuco_truth`: PnP camera centres with the profile lens against the trajectory (similarity fit). PnP distance is proportional to fx, so a profile focal length that is wrong at the scan's focus moves this truth. Kept as the repo's established cross-check. |
| `selfcal` (`--selfcal`) | fx, fy, cx, cy from this scan's own board views. On stcal4 (board at 0.5–0.75 m, 720 px wide half) fx is not determined: fixing the distortion gives −2.0 % against the profile, and freeing k3 gives +0.24 % with an RMS only 0.007 px lower. Reported, not used as truth. |

The synthetic test (`python/tests/test_phone_bench.py`) renders the board along a known path: it recovers the board to 0.02 % in edge scale and 0.19 mm in corner RMS, and a path 2 % too long must read +2 %.

## Results

`results-phone/sm-n950f/`, one file per scan and configuration. `main` is the default reconstruction, and `long-tracks` adds `--long-tracks`. Both use the measured profile with the stereo entries merged in (as the app does), camera 2 and the app's marker options. They were reconstructed on a laptop CPU at 4 threads.

| scan | config | edge scale % | edge sd mm | corners SE3 mm | corners Sim3 mm | corner flat mm | mesh-board RMS mm | mesh-board med mm | mesh flat mm | coverage % | path scale % | path scale (selfcal lens) % | segment scale median % | segment scale SD % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stcal4 | long-tracks | -1.39 | 0.51 | 2.16 | 2.07 | 1.61 | 7.71 | 5.62 | 4.54 | 99.96 | -4.51 | - | -0.40 | +1.74 |
| stcal4 | main | +0.30 | 0.49 | 3.85 | 3.76 | 3.06 | 9.08 | 8.28 | 3.91 | 91.81 | -1.03 | - | -0.36 | +1.90 |
| stcal5 | main | -2.44 | 1.06 | 2.66 | 2.29 | 1.84 | 5.32 | 3.70 | 2.82 | 100.00 | -1.22 | - | -1.48 | +1.35 |

Corners passing the 2 px check: stcal4 17 (main), 55 (long-tracks); stcal5 62. On stcal5, --long-tracks verified 0 of 189 frame pairs and merged nothing, and its trajectory is byte-identical to main's, so it has no row of its own (its dense stage was not re-run).

What the table shows:

- **The pose drift.** On stcal4 the board's corners agree within 2 px inside each stretch where the board is in view (frames 0–399, 500–999, 1100–1399), but between stretches they disagree by 10 to 36 px. That disagreement is why few corners pass and the mesh is layered.
- **Long tracks remove most of the drift between the later stretches.** Corners, corner RMS and the mesh-to-board distance all improve.
- **stcal5 keeps the board in view throughout.** Every 100-frame segment sees all 63 corners, and 62 pass the 2 px check, so there is no gap for long tracks to close. Its per-segment scale still ranges from −4.1 to +1.2 % (SD 1.35 %): the path's scale changes along a scan even without drift between stretches.
- **The scale gets worse with long tracks.** Neither the edge scale nor the path scale improves, so `--long-tracks` stays off by default until repeat scans with a measured print show which scale is right.

## Repeat scans

The stored board scans differ in stream, distance and motion, so none of them are repeats of each other, and the spread across them is not a precision measurement. The capture protocol for five repeat scans of one fixed scene (the sheet measured with a ruler, plus two caliper-measured objects) has been handed to the coordinator. Within a scan, `board_segments.sd_pct` measures how the path's scale changes along the scan.
