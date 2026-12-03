"""Check of the dense stage's keyframe depth maps against a ChArUco board seen in the capture.

    holoscan_recon scan.mcap out/ --profile rig.json --dump-depth out/depth
    python -m holoscan_core.dense_depth_truth scan.mcap out/depth --profile rig.json [--camera 2]

For each dumped keyframe map (the filtered depths the TSDF fuses) the board is detected in that frame (refined
detector) and its pose solved by PnP with the profile's lens ("2.wide" for a wide | tele capture, else the camera's).
Every map pixel inside the detected corners' hull, shrunk by 10 px, is a board pixel; the board plane's z-depth along
that pixel's ray is the reference. Reports the coverage (board pixels with a depth), the depth ratio dense / plane
(median: scale error; IQR and the share within 1 %: noise) and the same per map. The maps are on the undistorted
pinhole grid of the reconstruction. PnP treats the frame as global-shutter, the maps use per-row poses, so a frame
taken while turning fast carries a small extra error; both are in the reconstruction's metric scale.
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


def board_mask(pts_undist: np.ndarray, w: int, h: int, shrink_px: float = 10.0) -> np.ndarray:
    """Pixels inside the convex hull of the (undistorted) corners, at least shrink_px from its edge."""
    m = np.zeros((h, w), np.uint8)
    hull = cv2.convexHull(pts_undist.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(m, hull, 1)
    if shrink_px > 0:
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        m = (dist > shrink_px).astype(np.uint8)
    return m.astype(bool)


def plane_depth(K: np.ndarray, n: np.ndarray, c: float, w: int, h: int) -> np.ndarray:
    """z-depth of the plane n . X = c along every pixel ray of the pinhole K (w x h)."""
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    den = n[0] * (u - K[0, 2]) / K[0, 0] + n[1] * (v - K[1, 2]) / K[1, 1] + n[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return c / den


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mcap")
    ap.add_argument("depth_dir", type=Path)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--camera", default="2")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    index = json.loads((a.depth_dir / "depth_maps.json").read_text(encoding="utf-8"))
    prof = json.loads(open(a.profile, encoding="utf-8").read())["cameras"]
    cap = load_capture(a.mcap, camera_id=a.camera)
    board = make_board()
    det = make_detector(board)
    obj_all = board.getChessboardCorners()
    ratios, per = [], []
    board_px = with_depth = 0
    for e in index:
        fi, w, h = int(e["frame"]), int(e["width"]), int(e["height"])
        img = cap.frames[fi].image
        hdr = decode_pair_header(img[0])
        if hdr is not None:
            img, cam = split_halves(img, hdr)[0], prof["2.wide"]
        else:
            cam = prof[a.camera]
        if img.shape[:2] != (h, w):
            print(f"frame {fi}: image {img.shape[1]}x{img.shape[0]} but depth map {w}x{h}", file=sys.stderr)
            return 1
        K, dist = crop_intrinsics(cam, w, h)
        r = detect(det, board, img, 12)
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
        n = R[:, 2]
        c = float(n @ tv.ravel())
        und = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, dist, P=K).reshape(-1, 2)
        mask = board_mask(und, w, h)
        if mask.sum() < 100:
            continue
        z = np.fromfile(a.depth_dir / e["file"], dtype="<f4").reshape(h, w)
        zp = plane_depth(K, n, c, w, h)
        have = mask & (z > 0) & np.isfinite(zp) & (zp > 0)
        board_px += int(mask.sum())
        with_depth += int(have.sum())
        if have.sum() < 10:
            per.append({"frame": fi, "board_px": int(mask.sum()), "with_depth": int(have.sum()),
                        "tele_views": e.get("tele_views", 0)})
            continue
        q = z[have] / zp[have]
        ratios.append(q)
        per.append({"frame": fi, "board_px": int(mask.sum()), "with_depth": int(have.sum()),
                    "tele_views": e.get("tele_views", 0), "error_pct": 100 * (float(np.median(q)) - 1),
                    "within_1pct": float(np.mean(np.abs(q - 1) < 0.01)),
                    "distance_mm": 1000 * float(np.median(zp[have]))})
    if not ratios:
        print(f"no keyframe map has depths on the board ({len(per)} of {len(index)} maps see it)", file=sys.stderr)
        return 1
    q = np.concatenate(ratios)
    out = {
        "maps": len(index),
        "maps_with_board": len(per),
        "board_pixels": board_px,
        "board_pixels_with_depth": with_depth,
        "coverage": with_depth / board_px if board_px else 0.0,
        "depth_scale_error_pct": 100 * (float(np.median(q)) - 1),
        "pixel_iqr_pct": [100 * (float(np.percentile(q, 25)) - 1), 100 * (float(np.percentile(q, 75)) - 1)],
        "within_1pct": float(np.mean(np.abs(q - 1) < 0.01)),
        "within_3pct": float(np.mean(np.abs(q - 1) < 0.03)),
        "per_map": per,
    }
    if a.json:
        print(json.dumps(out))
    else:
        print(f"{out['maps_with_board']} of {out['maps']} keyframe maps see the board; {with_depth} of {board_px} board "
              f"pixels have a depth ({100 * out['coverage']:.1f} %)")
        print(f"dense depth / board plane: {out['depth_scale_error_pct']:+.2f} % (pixel IQR "
              f"{out['pixel_iqr_pct'][0]:+.2f}..{out['pixel_iqr_pct'][1]:+.2f} %), {100 * out['within_1pct']:.1f} % "
              f"within 1 %, {100 * out['within_3pct']:.1f} % within 3 %")
        for p in per:
            if "error_pct" in p:
                print(f"  frame {p['frame']:5d} ({p['tele_views']} tele): {p['with_depth']:6d} of {p['board_px']:6d} "
                      f"board px, {p['error_pct']:+6.2f} %, {100 * p['within_1pct']:5.1f} % within 1 %, "
                      f"{p['distance_mm']:.0f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
