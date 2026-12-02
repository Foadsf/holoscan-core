# Burst merge of neighbouring frames

`holoscan_recon --burst-dense R [--burst-ref-only] [--burst-track R]` (ReconOptions `burst_dense`, `burst_dense_ref_only`, `burst_track`). Off by default; see [Results](#results) for why.

## What it does

The scan is 30 fps video, so every frame has neighbours that saw almost the same surface a few tens of milliseconds earlier or later. Aligning those neighbours to a frame and averaging them lowers that frame's noise by up to √(2R + 1) without changing its geometry: the frame keeps its own pixel grid, lens model, rolling-shutter row times and pose, and a neighbour pixel only enters where it agrees with the frame within the noise.

- `--burst-dense R`: frames i−R..i+R are merged into every view of the dense stage (each keyframe and each of its sweep sources; `--burst-ref-only`: the keyframes only) before the plane sweep and the texture mask. A neighbour blurrier than the frame by more than `burst_max_extra_blur_px` (0.5 px of gyro-predicted motion blur) is left out. The colour of the mesh still comes from the raw frames.
- `--burst-track R`: the same for every frame before KLT tracking. This holds one merged copy of the luma of every frame (n × w × h bytes, 0.9 MB per 1280×720 frame).

The C++ core implements it (`core/src/burst.cpp`, `burst.hpp`); the Python reference does not, which is acceptable while it is off by default.

## Method

1. **Seed.** A map from every reference pixel to the neighbour's raw pixel, evaluated on a grid of nodes every 8 px and interpolated bilinearly in between.
   - Dense views have poses: the seed is the plane at the frame's median scene depth, fronto-parallel to each reference row, carried through the reference row's pose, the neighbour's row poses (the row that sees the point, by fixed-point iteration) and the lens distortion.
   - Tracked frames have no poses yet: the seed is the gyro rotation between the two frames, through the lens. The translation between frames is left to the flow.
2. **Tile flow.** The neighbour is warped by the seed onto the reference grid. Then a coarse-to-fine flow corrects what the seed misses: parallax off the seed plane, translation, pose error. It runs on 3 pyramid levels, with 16 px tiles overlapping by half.
   - At each level, every tile whose structure tensor's smaller eigenvalue exceeds twice its pure-noise value is aligned: an integer search (±4 px at the coarsest level, ±1 px below), then Lucas–Kanade with the reference gradient. The Lucas–Kanade step starts from the integer optimum, because the parabola fit is biased towards whole pixels.
   - Other tiles inherit the coarser level's estimate. A tile more than 1 px from the median of its 3×3 neighbourhood takes that median.
3. **Sample once.** The aligned neighbour is one bilinear sample of the raw image, through the seed at the flow-corrected position.
4. **Robust merge.** D is the 3×3 mean difference between the aligned neighbour and the reference. Its noise is measured from the frames: 1.4826 × the median |D| per intensity bin, over all neighbours. That measurement is clamped to [0.5, 2] × the value predicted from the reference's own noise in that bin (image_noise's estimator per bin, × √2 / 3).
   - The weight is 1 up to 2 σ, falls linearly to 0 at 4 σ, and stays 0 beyond.
   - The output is (reference + Σ w·aligned) / (1 + Σ w), rounded to 8 bits.

Every output pixel depends only on its inputs: the result does not depend on the thread count (ctest `test_burst_1thread` / `test_burst`).

## Unit test

`core/tests/test_burst.cpp` uses a synthetic burst. The scene is aperiodic Gaussian blobs with a flat strip. Four neighbours are seen through known translations and rotations that the seed knows, plus a smooth 1.5 px displacement field that it does not know, with noise σ = 4 DN. The thresholds were fixed before the first run:

| Check | Threshold | Result |
|---|---|---|
| noise gain (residual std, reference / merge) | ≥ 1.8 | 2.83 |
| shift of the merge against the clean scene, globally and per quadrant | < 0.03 px | ≤ 0.017 px |
| high-pass signal gain | 0.90–1.05 | 0.967 |
| moving square absent from the reference: mean(merge − scene) on its footprint | \|·\| < 1 DN | −0.05 DN |
| seed 40 px off: residual std | ≥ 0.95 × reference | 1.05 × |
| identical frames; no neighbours | bit-exact | bit-exact |

The gain exceeds √5 = 2.24 because the bilinear resampling also smooths the neighbours' noise. The high-pass gain shows that this costs 3 % of the finest detail.

There are two negative controls, and both must fail:
- `--no-reject`: every pixel is merged, and the moving square ghosts.
- `--no-flow`: the seed alone shifts the merge by up to 0.6 px.

So the flow is load-bearing, and the rejection alone does not protect geometry in weak texture.

The first version of the test used a sum of 40 sinusoids. With that quasi-periodic scene, a seed 40 px off re-locked onto false periods and blended them (residual 1.27 × the reference). That says something about periodic texture, not about the merge, so the scene was replaced. A truly periodic pattern, such as a checkerboard, can still lock one period off. Inside the pattern the content then matches, and at its border D rejects it.

## Results

Short version: the merge does not improve the 3D result enough to pay for itself, so it is off by default.
- The tracking merge (`--burst-track 2`) is harmful.
- The dense merge (`--burst-dense 2`) raises dense coverage. Most of that gain comes from the merged frame passing the texture mask more often (its noise estimate falls). Lowering the texture-mask threshold gets more of the gain at no cost.
- On top of a lowered threshold, the merge adds 2.6–4.5 coverage points and no reduction of mesh noise on flat regions, for +48 % wall time on the phone.

The gates below were not changed for these runs.

All runs used the C++ CLI (`holoscan_recon`, CPU, Kaggle) on commit 77924ac, or on its parent before the rebase onto the dense-stage pipeline. The rebase changed no number: dense2 on 175125 gives the same mesh before and after it, with or without `HOLOSCAN_CORE_OVERLAP=0`, and with `HOLOSCAN_CORE_THREADS=1`.

The metrics:
- **Mesh cover:** the share of keyframe pixels covered by the fused mesh. It is reported for all pixels, for low-texture pixels (structure tensor below the noise threshold) and for dark pixels (luma < 45).
- **Plane std:** the robust standard deviation (1.4826 × MAD) of mesh vertices about the dominant RANSAC plane, with the inlier share. This is the noise of the mesh on flat regions.
- **Scale:** the recovered metric scale factor. A merge that leaves geometry alone must not move it.

### Tracking merge: off

| scan | variant | tracks | mean length | reprojection RMS px | scale | burst CPU s |
|---|---|---|---|---|---|---|
| 175125 | base | 828 | 35.5 | 0.592 | 0.3822 | – |
| | both2 | 465 | 59.4 | 0.655 | 0.3824 | 251 |
| 175159 | base | 2802 | 20.1 | 0.691 | 0.6615 | – |
| | both2 | 2003 | 23.0 | 0.816 | 1.0419 (+58 %) | 856 |
| desk 163247 | base | 2259 | 51.9 | 0.118 | 0.0302 | – |
| | both2 | 2207 | 53.0 | 0.119 | 0.0440 (+46 %) | 836 |
| stcal4 (stereo) | base | 1607 | 140.6 | 0.310 | 0.1531 | – |
| | both2 | 1486 | 138.8 | 0.295 | 0.1599 (+4.4 %) | 1276 |

Tracks get longer, but there are fewer of them and the reprojection error rises. The metric scale moves by 4–58 %. A merge in front of the tracker can lose frames to the keyframe and pose stages, and every frame pays the full alignment. There is no reason to turn it on.

### Dense merge against the current pipeline

The tracking and poses are identical to base (the merge runs after them).

| scan | variant | mesh cover all / low-tex / dark % | plane std mm (inliers) | mesh verts | burst CPU s |
|---|---|---|---|---|---|
| 175125 | base | 28.2 / 17.9 / 40.3 | 2.82 (31.5 %) | 307456 | – |
| | dense2 | 51.8 / 50.2 / 43.9 | 2.76 (46.2 %) | 712198 | 126 |
| | dense1 | 40.3 / 34.0 / 41.7 | 2.73 (40.3 %) | 454275 | 63 |
| | dense2, keyframes only | 50.2 / 48.6 / 40.5 | 2.71 (47.4 %) | 657240 | 25 |
| 175159 | base | 29.1 / 20.2 / 55.4 | 3.29 (20.0 %) | 355838 | – |
| | dense2 | 44.6 / 40.0 / 61.7 | 3.19 (33.8 %) | 622946 | 293 |
| desk 163247 | base | 59.7 / 24.7 / 52.8 | 2.06 (22.9 %) | 3072703 | – |
| | dense2 | 67.1 / 33.7 / 64.8 | 2.16 (21.0 %) | 3791213 | 563 |
| stcal4 (stereo) | base | 56.9 / 39.8 / 42.1 | 2.91 (15.2 %) | 2730544 | – |
| | dense2 | 61.4 / 46.6 / 49.6 | 3.02 (14.2 %) | 3105401 | 239 |

Coverage rises on every scan, mostly in low-texture regions. Plane noise does not consistently fall: it is 2–3 % lower on the microscope scans and 4–5 % higher on the desk and stcal4. The scale is unchanged, by construction.

The merge's own statistics, as effective frames per view out of a possible 5:
- Microscope scans: 2.9, with a mean neighbour weight of 0.5. On 175159, 110 of 966 neighbours were left out as blurrier than the frame.
- Desk: 4.7.
- stcal4: 4.3.

So on the desk and stcal4 the merge is nearly a full 5-frame average, and the mesh noise still does not fall.

### Control: the texture mask

The merged view has less noise, so more of its pixels pass the texture mask (structure tensor > 3 × the noise floor). To separate that effect from better matching, `--texture-sigma` lowers the threshold on the raw frames (no merge).

| scan | variant | mesh cover all / low-tex / dark % | plane std mm (inliers) | mesh verts | burst CPU s |
|---|---|---|---|---|---|
| 175125 | base (threshold 3) | 28.2 / 17.9 / 40.3 | 2.82 (31.5 %) | 307456 | – |
| | threshold 2 | 60.4 / 63.0 / 49.7 | 2.80 (46.0 %) | 1172884 | – |
| | threshold 1.75 | 62.5 / 66.2 / 51.0 | 2.80 (46.2 %) | 1377459 | – |
| | threshold 1.75 + dense2 | 65.1 / 68.9 / 55.5 | 2.82 (45.2 %) | 1496936 | 140 |
| 175159 | threshold 1.75 | 53.3 / 52.8 / 63.4 | 3.41 (45.4 %) | 870571 | – |
| | threshold 1.75 + dense2 | 57.8 / 57.9 / 70.2 | 3.45 (42.0 %) | 1121565 | 316 |

Lowering the threshold alone beats the merge on coverage (62.5 % against 51.8 % on 175125), with the same plane noise and no cost. With a lowered threshold, the merge adds 2.6 points on 175125 and 4.5 on 175159, and plane noise rises slightly (+0.02 and +0.04 mm).

This PR does not change the texture-mask default: that belongs to the dense-coverage work, which has its own evaluation.

### Time on the phone

SM-N950F, `--gpu`, scan 175125. The merge runs on the dense stage's CPU lane, overlapped with the GPU sweeps.

| variant | wall | depth stage | burst on the CPU lane | mesh verts |
|---|---|---|---|---|
| base | 104.2 s | 47.0 s | – | 305435 |
| dense2 | 151.6 s | 92.7 s | 81.0 s | 707832 |
| threshold 1.75 | 90.6 s | 37.8 s | – | 1373936 |
| threshold 1.75 + dense2 | 133.8 s | 80.5 s | 67.7 s | 1491931 |

The merge makes the CPU lane the bottleneck of the depth stage, at about +45 s per scan (+48 %).

### ChArUco scale

The dense merge does not touch the poses, so its scale error equals base by construction. The tracking merge's effect on scale is in the table above. The ChArUco truth for the stereo calibration scans is in the PR description.

### When it might pay

The noise gain is real: 2.8× in the unit test. On these scans it does not reach the mesh, because the census plane sweep is already robust to sensor noise at 720p and the remaining errors are geometric. It may pay for scans in poor light, where the noise is several times larger (σ_D here is 1–3.7 DN), or as the front end of a super-resolution stage. Neither was measured here. The super-resolution part of the gap was not built, since the denoise alone did not move the 3D metrics.
