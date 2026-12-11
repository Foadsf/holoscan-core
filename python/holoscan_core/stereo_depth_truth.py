"""Metric check of raw wide | tele stereo depths against a ChArUco board, with no reconstruction involved.

    holoscan_stereo_depth scan.mcap depths.csv --profile profiles/sm-n950f-stereo.json --every 30
    python -m holoscan_core.stereo_depth_truth scan.mcap depths.csv --profile profiles/sm-n950f-stereo.json

For each frame in the CSV the board is detected in the wide half (refined detector) and its pose solved by PnP with
the profile's "2.wide" lens; every stereo depth whose pixel lies on the board (inside the detected corners' hull,
shrunk by 10 px) is compared with the board plane's depth along the same ray. Ratio stereo / plane, median over all
such pixels: the scale error of the stereo depths themselves. The PnP truth shares the wide lens model with the
stereo search but not the tele lens or the rig, which set the stereo depth.
"""
from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import cv2
import numpy as np

from .capture import load_capture
from .charuco_truth import crop_intrinsics
from .stereo import decode_pair_header, detect, make_board, make_detector, split_halves


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mcap")
    ap.add_argument("csv")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--camera", default="2")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    try:
        d = np.loadtxt(a.csv, delimiter=",", skiprows=1, ndmin=2)
    except (OSError, ValueError) as e:
        print(f"malformed stereo depths CSV {a.csv}: {e}", file=sys.stderr)
        return 2
    if not len(d) or d.shape[1] < 4:
        print(f"no stereo depths in the CSV (shape {d.shape})", file=sys.stderr)
        return 1
    frames = sorted({int(v) for v in d[:, 0]})
    cap = load_capture(a.mcap, camera_id=a.camera)
    if not cap.frames:
        print(f"{a.mcap}: no frames from camera {a.camera}", file=sys.stderr)
        return 2
    bad = [f for f in frames if f < 0 or f >= len(cap.frames)]
    if bad:
        print(f"CSV frame indices out of range for {len(cap.frames)} frames: {bad}", file=sys.stderr)
        return 2
    cam = json.loads(Path(a.profile).read_text(encoding="utf-8"))["cameras"]["2.wide"]
    board, det = make_board(), None
    det = make_detector(board)
    obj_all = board.getChessboardCorners()
    ratios, per_frame = [], []
    for fi in frames:
        img = cap.frames[fi].image
        h = decode_pair_header(img[0])
        if h is None:
            continue
        wide = split_halves(img, h)[0]
        K, dist = crop_intrinsics(cam, wide.shape[1], wide.shape[0])
        r = detect(det, board, wide, 12)
        if r is None:
            continue
        ids, pts = r
        obj = obj_all[ids.ravel()].astype(np.float64)
        ok, rv, tv = cv2.solvePnP(obj, pts, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        ok, rv, tv = cv2.solvePnP(obj, pts, K, dist, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        if not ok or float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, 1)))) > 1.5:
            continue
        R, _ = cv2.Rodrigues(rv)
        n = R[:, 2]                      # board normal in the camera frame
        c = float(n @ tv.ravel())        # plane: n . X = c
        hull = cv2.convexHull(pts.astype(np.float32))
        sel = d[d[:, 0] == fi]
        on = np.array([cv2.pointPolygonTest(hull, (float(u), float(v)), True) > 10 for u, v in sel[:, 1:3]])
        if on.sum() < 10:
            continue
        sel = sel[on]
        rays = cv2.undistortPoints(sel[:, 1:3].reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        rays = np.column_stack([rays, np.ones(len(rays))])
        dn = rays @ n
        if np.any(dn == 0):
            # A ray parallel to the board plane never meets it: drop those pixels instead of dividing by zero.
            keep = dn != 0
            sel, rays, dn = sel[keep], rays[keep], dn[keep]
            if not len(sel):
                continue
        z_plane = c / dn             # depth (z) of the plane along each ray
        pos = z_plane > 0
        if not np.any(pos):
            continue
        sel, z_plane = sel[pos], z_plane[pos]
        q = sel[:, 3] / z_plane
        ratios.extend(q.tolist())
        per_frame.append((fi, len(q), float(np.median(q)), float(np.median(z_plane))))
    if len(per_frame) < 3:
        print(f"only {len(per_frame)} frames with the board and stereo depths on it", file=sys.stderr)
        return 1
    q = np.array(ratios)
    fm = np.array([p[2] for p in per_frame])
    rng = np.random.default_rng(0)
    bs = [np.median(fm[rng.integers(0, len(fm), len(fm))]) for _ in range(1000)]
    out = {
        "frames": len(per_frame),
        "depths_on_board": int(len(q)),
        "depth_scale_error_pct": 100 * (float(np.median(q)) - 1),
        "frame_median_error_pct_ci95": [100 * (float(np.percentile(bs, 2.5)) - 1), 100 * (float(np.percentile(bs, 97.5)) - 1)],
        "pixel_iqr_pct": [100 * (float(np.percentile(q, 25)) - 1), 100 * (float(np.percentile(q, 75)) - 1)],
        "board_distance_mm": [1000 * min(p[3] for p in per_frame), 1000 * max(p[3] for p in per_frame)],
        "per_frame": [{"frame": p[0], "n": p[1], "error_pct": 100 * (p[2] - 1), "distance_mm": 1000 * p[3]} for p in per_frame],
    }
    if a.json:
        print(json.dumps(out))
    else:
        print(f"{out['frames']} frames, {out['depths_on_board']} stereo depths on the board at "
              f"{out['board_distance_mm'][0]:.0f}-{out['board_distance_mm'][1]:.0f} mm")
        print(f"stereo depth scale error {out['depth_scale_error_pct']:+.2f} % (frame medians 95 % "
              f"{out['frame_median_error_pct_ci95'][0]:+.2f}..{out['frame_median_error_pct_ci95'][1]:+.2f}; "
              f"pixel IQR {out['pixel_iqr_pct'][0]:+.1f}..{out['pixel_iqr_pct'][1]:+.1f})")
        for p in out["per_frame"]:
            print(f"  frame {p['frame']:5d}: {p['n']:4d} depths, {p['error_pct']:+6.2f} % at {p['distance_mm']:.0f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
