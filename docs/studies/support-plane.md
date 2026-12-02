# Study: detect and remove the support plane

Status: feasibility study, 2026-12-01. Nothing in the core pipeline or the app changes yet; integration waits for a go.

The request (2026-12-01): "the app should allow me to detect and remove/ignore the flat surface that I put the object on."

## Verdict

Feasible, cheap and robust enough to ship as a default-on toggle. The recon's world frame is already gravity-aligned (z up, [UNITS.md](../UNITS.md)), so the support plane is "the strongest horizontal layer of points below where the cameras converge". That constrained search found the table on every real scan tried, with a normal within 0.2–1.6° of gravity. Plain RANSAC picked a wall or the ChArUco sheet instead on two of four inputs. The table's reconstructed surface is not thin: away from the object its heights spread from −8 to +9 mm (p5–p95). A single crop height therefore trades leftover table against the object's lower edge. A two-band crop solves that: 6 mm under the object's footprint, 25 mm elsewhere. With isolation added (keep the cluster at the focus point), it removed 98.2 % of the table and 100 % of the clutter (chair, radiator), and kept everything of the microscope above its bottom 6 mm. Crop after meshing is the recommended insertion point. On the phone, masking depth before fusion would save about 2 s of a 296 s reconstruction, gives the same result, and cannot be undone without re-running. Estimated phone cost of the crop: well under 1 s and a few MB. Integration effort: about 6–9 working days.

## Data and what is and isn't a phone measurement

| Input | Source | Used for |
|---|---|---|
| `scan_175125` phone recon (`mesh.ply` 455 k faces, `points.ply`, `recon.json`, `trajectory.tum`) | phone (SM-N950F, native C++ engine, v0.4.1) | every method; the only scan with a phone trajectory |
| `scan_175125` re-fusion | host: the phone's poses, native plane sweep on the host CPU, global-shutter approximation | crop-after vs mask-before on identical depth maps (host result) |
| `scan_175159` phone `mesh.ply` | phone | detection only (no trajectory was exported, so no focus point) |
| ChArUco sheet phone `mesh.ply` | phone | detection only; the sheet stands vertically on a desk |
| `scan_175719` phone recon | phone | not used: diverged (scale 3.25, bbox 7 m, 1780 faces) |

All "host ms" figures are Python on a laptop, not phone timings. Phone costs below are estimates, labelled as such.

## 1. Detection

### Methods

- **Gravity + focus** (`support_plane.gravity_plane`). The focus point is the least-squares point nearest every optical axis in `trajectory.tum`: where the user aimed. For 175125 it lies 78 mm above the table, inside the microscope. Keep the points below the focus within a horizontal radius (default 1.5 × the focus height above the lowest points, at least 0.15 m). Take the strongest 2 mm bin of a height histogram along +z. Then run RANSAC on that band with the normal limited to 10° from +z. Re-select the band by distance to the fitted plane and refit until the normal settles. Finish with least squares on the inliers.
- **Plain RANSAC** (`support_plane.ransac_plane`): largest plane, no prior. This is the baseline.
- Inputs compared: mesh vertices, dense `points.ply`, and (host re-fusion) the consistency-filtered depth samples before fusion. The sparse BA points are not exported by the phone; the host Python pipeline could provide them (see "Not verified").

### Results

Inlier RMS is over points within 4 mm of the plane. Tilt is the angle between the plane normal and the VI-BA gravity.

| Scan / input | Method | Tilt to gravity | Inlier RMS | Result | Host time |
|---|---|---|---|---|---|
| 175125 mesh vertices | gravity + focus | 0.17° | 2.07 mm | table | 0.4–1.0 s |
| 175125 mesh vertices | plain RANSAC (1000 it.) | 0.66° | 2.10 mm | table | 12.4 s |
| 175125 `points.ply` | gravity + focus | 0.43° | 2.18 mm | table | 0.2 s |
| 175125 `points.ply` | plain RANSAC | 86.6° | 2.18 mm | **wall / radiator (wrong)** | 27.2 s |
| 175125 depth samples, host re-fusion | gravity + focus | within 0.76° and 1.7 mm of the mesh-based plane | | table | 0.15 s |
| 175159 mesh, no focus | gravity | 0.97° | 2.03 mm | table | 0.5 s |
| 175159 mesh, no focus | plain RANSAC | 1.55° | 2.11 mm | table | 29.0 s |
| ChArUco mesh, no focus | gravity | 1.63° | 1.55 mm | desk | 0.5 s |
| ChArUco mesh, no focus | plain RANSAC | 89.2° | 1.71 mm | **the vertical sheet (wrong)** | 22.9 s |

![ChArUco scene: red = gravity plane (desk), blue = plain RANSAC (the sheet), yellow = both](support-plane/charuco_gravity_vs_ransac.png)

**Tilted support.** Real 175125 mesh, rotated about the focus point to simulate a tilted table:

| Simulated tilt | Normal error (prior 10°) | Normal error (prior 25°) |
|---|---|---|
| 3° | 0.10° | 0.10° |
| 8° | 0.53° | 0.53° |
| 12° | 0.55° | 0.31° |
| 20° | 8.65° (outside the prior: fails as designed) | 0.69° |

Re-selecting the band by distance to the current plane is what makes this work. Without that step, the height histogram cut a tilted table into a horizontal strip, and the error was already 3.5° at 8° of tilt.

**How flat the table is.** These are heights above the fitted plane of the annotated table faces in 175125 (outside the object's footprint, within 0.25 m of the focus):

| p5 | p10 | p25 | p50 | p75 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| −8.0 mm | −5.8 mm | −2.4 mm | 0.6 mm | 3.3 mm | 6.6 mm | 9.1 mm | 13.8 mm |

The 2 mm "inlier RMS" above is truncated by the 4 mm threshold. The real spread of this weakly textured stone-pattern table at 0.44 m depth is about σ ≈ 6 mm (MAD). Fitted over growing radii, the table shows no bowl, but some per-patch offsets of several millimetres. By comparison, the strongly textured ChArUco sheet (a known flat) reconstructs with MAD ≈ 2.9 mm. This spread, not detection, limits removal. The `dense-coverage` work on depth quality shrinks it directly.

**Detection verdict.** Use gravity + focus. The gravity prior is what rejects walls, radiators and an upright sheet. The focus window is what rejects floors and chair seats. The detector is also 20–60× cheaper than plain RANSAC. Mesh vertices, dense points and depth samples all give the same plane within 1°, so detection can sit wherever removal sits.

## 2. Removal

### Methods compared (on the phone's 175125 mesh)

- **Plain crop** (`crop_faces`): faces whose centroid lies within `tol` of the plane, or below it, go.
- **Crop + isolate** (`isolate`): then keep only the spatial cluster nearest the focus point. Clusters are computed on a 1 cm occupancy grid with a 2-cell bridge. The phone's mesh is hundreds of fragments, so mesh connectivity would keep a sliver.
- **Two-band crop + isolate** (`two_band_crop`, `Footprint`): the footprint is where the focus cluster's faces higher than 20 mm project onto the plane, grown by 15 mm. Under it, `tol` applies (the object's bottom edge survives). Elsewhere the whole noisy table layer up to 25 mm goes.

The annotation ([support-plane-175125-footprint.json](support-plane-175125-footprint.json)) is a hand-drawn footprint polygon of the microscope, drawn on a top-down height map. Table faces are faces outside it, within 0.25 m of the focus and within 25 mm of the plane. Object faces are faces inside it above the plane, plus overhanging parts more than 25 mm above the plane. Clutter is everything else (farther out, or below the table). "Object faces removed" is an upper bound, because it includes the table visible directly against the object. At 6 mm, 95 % of those faces lie within 1 cm of a face more than 20 mm high. So the loss is the contact band, the bottom `tol` of the object fused with the table, not table in gaps. Numbers from `python -m holoscan_core.support_plane` and `scripts/sweep.py`:

| Strategy | tol | Table removed | Object faces removed (upper bound) | Clutter removed | Faces kept |
|---|---|---|---|---|---|
| plain crop | 6 mm | 87.9 % | 10.8 % | 66.2 % | 254 747 |
| plain crop | 10 mm | 96.3 % | 16.8 % | 76.6 % | 225 737 |
| plain crop | 15 mm | 99.4 % | 23.0 % | 80.4 % | 204 329 |
| crop + isolate | 6 mm | 87.9 % | 10.8 % | 86.0 % | 253 362 |
| crop + isolate | 10 mm | 96.3 % | 16.8 % | 96.1 % | 224 419 |
| **two-band + isolate** | **4 mm** | **97.8 %** | **7.9 %** | **100 %** | 245 260 |
| **two-band + isolate** | **6 mm** | **98.2 %** | **10.8 %** | **100 %** | 236 872 |
| two-band + isolate | 10 mm | 98.9 % | 16.8 % | 100 % | 220 136 |

With a single tolerance, every millimetre that removes more table also removes more object. The two-band crop gets the table removal of a 10–15 mm crop at the object loss of a 4–6 mm crop. Host time on 455 k faces: 0.13–0.16 s for a plain crop, 0.67–0.83 s for two-band + isolate.

![Two-band crop on the phone mesh: grey kept, red table/below, yellow contact band, blue clutter](support-plane/175125_classes.png)

![Plain 6 mm crop: the table's upper tail survives as grey specks](support-plane/175125_plain_crop.png)

I also checked the result against the scan's own camera frames (frames 30, 150 and 270, classes overlaid with `scripts/camoverlay.py`). The kept faces cover the microscope. The table specks that a plain crop keeps are gone. The removed contact band is the bottom rim of the horseshoe base. Those overlays are not committed, because they show the user's room.

### Crop after meshing vs mask before fusion

Identical depth maps (26 keyframes, from the phone's poses), fused three ways on the host. This is a host result.

| Arm | Table faces left (of 150 705) | Object faces left (of 297 739) | Mesh faces | Fuse + extract | Plane + mask/crop |
|---|---|---|---|---|---|
| A: fuse all, crop after (two-band + isolate) | 2 927 (98.1 % removed) | 265 187 (−10.9 %) | 499 134 → 268 114 | 4.52 s | 1.52 s |
| B1: mask before, uniform 6 mm | 18 485 (87.7 % removed) | 259 727 (−12.8 %) | 280 128 | 1.89 s | 2.15 s |
| B2: mask before, two-band | 4 655 (96.9 % removed) | 259 571 (−12.8 %) | 265 602 | 0.99 s | 1.17 s |

![Crop after meshing (top) vs mask before fusion (bottom)](support-plane/175125_crop_vs_mask.png)

The object boundary looks the same. Masking drops 25 % of the depth samples and cuts fusion + extraction by 78 % on the host. On the phone, though, fusion and meshing take 2.1 s + 1.1 s of a 296 s reconstruction (175125 `stage_ms`). The saving is therefore about 2 s, under 1 %. The price is that "show me the table again" needs a full re-run. Crop after meshing wins.

### Underside cap

`underside_cap` rasterises, onto the plane, the object vertices within 20 mm of it (3 mm cells). It closes the raster and fills its holes, then emits downward-facing triangles: 3 288 faces for 175125, following the horseshoe base. The cap has gaps where the base's contact edge was never reconstructed. It is not watertight by itself; stitching it to the walls belongs with the `stl-printable-mesh` work.

![Object only, with the optional cap (yellow)](support-plane/175125_object.png)

### Failure modes

- **Thin parts touching the table.** Anything lower than `tol` (6 mm) above the table goes; the synthetic test `test_crop_keeps_parts_thicker_than_tol_and_drops_thinner` pins this down. Parts lower than 20 mm that reach more than 15 mm beyond the tall body (a flat cable, a thin base plate) fall in the 25 mm band and go too. On 175125 the microscope's base survives, minus its bottom 6 mm.
- **Flat-bottomed objects.** No problem: the underside is never observed, the sides are kept, and the cap closes the bottom.
- **Tilted support.** Handled within the 10° prior (0.5° error at 8°). Beyond it, detection returns the nearest admissible plane, so the app needs the tap fallback below.
- **Object on a smaller support** (on a book, on a box): the strongest layer near the focus can be the table, not the book. Tap fallback.
- **No convergence point.** In linear pans or walk-around scans with parallel axes, the focus solve is ill-conditioned; check its conditioning and fall back to the centroid of points above the plane. The 175125 scan converges well.
- **Diverged reconstructions** (175719): there is no meaningful plane. Gate on the recon's own quality checks, and on `layer_share` and the tilt.

## 3. Object isolation

Keeping the cluster nearest the focus point handles the clutter in these scans: chair seats and radiators are below the table and go with the plane, and the far table edge is a separate cluster. Clutter removal on 175125 is 100 % with isolation, against 66–81 % for a plain crop. Seed: the cluster with the most faces within 5 cm of the focus. Mesh connectivity does not work on today's fragmented meshes. A 1 cm grid with a 2-cell bridge does, and it costs 0.2–0.5 s on the host for 455 k faces. The kept parts that looked like clutter in a first pass were the microscope's tube overhanging the hand-drawn footprint, 14–16 cm above the table: correctly kept.

## 4. UX proposal (for the `ui-declutter` owner, not implemented here)

One control, one fallback, nothing else on the main screen.

1. **"Object only" toggle in the result/export view, on by default** when detection is confident (normal within 10° of gravity, the layer holds ≥ 10 % of the points near the focus, the recon passed its own checks). It applies plane removal, the two-band crop and isolation. Flipping it is instant (< 1 s on the phone, estimated), because the full mesh stays on disk and the crop is applied to the preview and to the export only. When it's on, the removed region flashes red for half a second, so the user sees what went.
2. **"Wrong surface? Tap it."** If the user disagrees, they tap the surface in the 3D preview. The tapped point seeds the same gravity-constrained fit (its height replaces the histogram peak), and the preview updates. This also covers an object on a book, and supports tilted more than 10° (widen the prior around the tapped normal).
3. **Behind a "⋯" (advanced), off the main screen:** a "Cut height" slider (`tol` under the footprint, 2–15 mm, default 6 mm) for objects with thin parts, and "Close bottom" for STL export (the cap).

No plane overlay or extra buttons by default. Without a confident plane, the toggle shows "No table found" and stays off.

## 5. Cost

| Item | Host (measured, Python) | Phone (estimate, C++) |
|---|---|---|
| Detection on ≤ 200 k mesh vertices | 0.2–1.0 s | < 0.1 s (histogram, then RANSAC on a subsampled band) |
| Two-band crop + isolation, 455 k faces | 0.7–0.8 s | 0.1–0.3 s (two passes over faces, a 3D grid label of about 0.8 M cells for a 1.15 × 0.93 × 0.77 m scene) |
| Underside cap | < 0.1 s | < 0.05 s |
| Memory | | about 10 MB peak: per-face centroids and flags, about 6 MB at 455 k faces; occupancy and labels, about 4 MB |
| Mask before fusion (not recommended) | 0.9–1.8 s for 26 maps | saves about 2 s of fusion and meshing |

Against today's 141–300 s reconstruction, the recommended path adds well under 1 %.

## Recommended pipeline insertion point

1. **Detect at the end of the native reconstruction** (`recon.cpp`, after TSDF extraction), on the mesh vertices, using the focus point from the poses. Write a `support_plane` block to `recon.json`: `n`, `d`, `tilt_deg`, `rms_m`, `layer_share`, `focus`, the footprint raster and a `confident` flag. Older recons without the block get it computed at export from `mesh.ply` and `trajectory.tum`.
2. **Remove at export/preview time** (two-band crop + isolation, optional cap), driven by the app's toggle. Write the object-only mesh next to the full mesh, so nothing is lost.
3. **Don't mask before fusion.** Revisit only if fusion ever becomes a large share of the phone time.

The `stl-printable-mesh` cleanup should run after the crop: its mesh repair and watertight closing are where the cap gets stitched.

## Effort estimate for integration

| Work | Estimate |
|---|---|
| C++ port in `core/` (gravity plane, constrained RANSAC, footprint raster, two-band crop, grid isolation, cap), C ABI, Python binding, parity test against this module | 2–3 days |
| `recon.cpp`: detection after meshing, `recon.json` block, object-only export (ply/glb/stl), coordinated with `stl-printable-mesh` | 1 day |
| App: toggle, tap-to-select and the removal flash in the viewer (with the `ui-declutter` owner), the intent extra and report field, and the twin model `twin_app.py` changed in the same commit (see `AGENTS.md`) | 2–3 days |
| Validation: 3–5 new phone scans annotated as here (a thin-part object, a flat-bottomed object, a tilted board, an object on a book); twin e2e | 1–2 days |
| **Total** | **6–9 days** |

## Risks

- **Depth noise sets the floor.** The bottom `tol` of the object goes, and 6 mm is needed at today's σ ≈ 6 mm table noise. Better dense depth lowers it directly.
- **Thin parts and wide low parts** go with the table (see failure modes). Mitigations: the cut-height slider, and footprint growth.
- **Wrong support** (object on a book, steep ramp): the tap fallback.
- **Gravity error.** Measured table tilts were 0.17–0.97° on three phone scans and 1.63° on the ChArUco desk, all well inside the 10° prior.
- **Evaluation depth.** One fully annotated scan, of one object. The removal numbers are from that scan; the detection numbers cover three scenes.

## Verified and not verified

Verified:

- detection on three real phone meshes;
- the gravity prior rejecting real walls and sheets;
- tilt robustness on a real mesh with a simulated tilt;
- removal metrics on one annotated phone mesh, inspected in mesh renders and against the scan's own frames;
- crop vs mask on identical depth maps (host result);
- unit tests on synthetic scenes (`python/tests/test_support_plane.py`, 10 tests, including negative controls: plain RANSAC takes the wall, and a plain crop keeps the table tail).

Not verified:

- phone run times: the phone column of the cost table is an estimate;
- a second fully annotated scan: 175159 has no exported trajectory, and the 175719 phone result diverged. Full host reconstructions to provide them are queued for Kaggle once the scan dataset finishes uploading;
- detection on the sparse BA points;
- objects other than the microscope, a really tilted support, and an object standing on a smaller support;
- the re-fusion uses one pose per frame (global shutter). The phone uses per-row poses, so absolute depth quality differs from the phone's, though both arms of the comparison share it.

## Reproduce

```sh
python -m holoscan_core.support_plane recon/mesh.ply --recon recon --two-band --isolate --cap \
    --footprint docs/studies/support-plane-175125-footprint.json -o object.ply --json report.json
```

`docs/studies/support-plane/scripts/` holds the study harnesses: `sweep.py` (removal table), `dense_masked.py` (crop vs mask; needs the native core library), `camoverlay.py` (frame overlays), `flatness.py` and `viz.py`. They take their paths as arguments.
