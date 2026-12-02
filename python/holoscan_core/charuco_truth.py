"""Metric truth for a real scan with a ChArUco board in view: the board-frame camera path by PnP, with a lens model
measured independently of the reconstruction, against the reconstruction's own camera path (similarity fit).

    python -m holoscan_core.charuco_truth scan.mcap recon_dir --profile profiles/sm-n950f-measured.json

Each reconstruction pose is taken from the trajectory row of the SAME frame (trajectory.tum has one row per frame,
at that frame's mid-row anchor, about t_sensor + t_d + exposure/2 + skew/2), interpolated to the board's own mean
row time. Matching on the nearest t_sensor instead picks the previous frame's row (the anchor is ~20-30 ms later
than t_sensor), and a one-frame lag biased scan 123348 by -1.8 %.

Do not score against PnP with the reconstruction's own intrinsics: a wrong focal length then moves the truth and the
candidate together. The truth lens model must come from a separate calibration (--profile).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .capture import load_capture

DICTS = {"4x4_50": cv2.aruco.DICT_4X4_50, "5x5_100": cv2.aruco.DICT_5X5_100}


def crop_intrinsics(cam: dict, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """K and dist of a profile camera for a centred crop of the profile's field scaled to width x height."""
    a = width / height
    cw, ch = (cam["width"], cam["width"] / a) if a >= cam["width"] / cam["height"] else (cam["height"] * a, cam["height"])
    ox, oy, s = (cam["width"] - cw) / 2, (cam["height"] - ch) / 2, width / cw
    K = np.array([[cam["fx"] * s, 0, (cam["cx"] - ox + 0.5) * s - 0.5],
                  [0, cam["fy"] * s, (cam["cy"] - oy + 0.5) * s - 0.5], [0, 0, 1.0]])
    return K, np.array((cam.get("dist") or [0.0] * 5)[:5], float)


def similarity_scale(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """Umeyama scale mapping A onto B and the RMS position residual (units of B)."""
    ma, mb = A.mean(0), B.mean(0)
    Xa, Xb = A - ma, B - mb
    U, S, Vt = np.linalg.svd(Xb.T @ Xa / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rw = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (np.sum(Xa ** 2) / len(A)))
    res = B - (s * (Rw @ A.T).T + (mb - s * Rw @ ma))
    return s, float(np.sqrt(np.mean(np.sum(res ** 2, 1))))


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a TUM quaternion (x, y, z, w)."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def twist_z(M: np.ndarray) -> float:
    """Rotation angle about z of a rotation matrix (exact for a pure z rotation)."""
    return float(np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mcap")
    ap.add_argument("recon_dir", type=Path)
    ap.add_argument("--profile", type=Path, required=True, help="independently measured lens model (rig profile)")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--squares", default="10x8")
    ap.add_argument("--square-mm", type=float, default=20.0)
    ap.add_argument("--marker-mm", type=float, default=14.0)
    ap.add_argument("--dict", default="5x5_100", choices=sorted(DICTS))
    ap.add_argument("--json", action="store_true", help="print one JSON object instead of text")
    a = ap.parse_args(argv)

    rec = json.loads((a.recon_dir / "recon.json").read_text())
    tum = np.loadtxt(a.recon_dir / "trajectory.tum")
    cap = load_capture(a.mcap, camera_id=a.camera)
    if len(tum) != len(cap.frames):
        print(f"trajectory has {len(tum)} rows for {len(cap.frames)} frames: rows must be one per frame", file=sys.stderr)
        return 2
    prof = json.loads(a.profile.read_text())["cameras"]
    key = a.camera
    from .stereo import decode_pair_header, split_halves
    if decode_pair_header(cap.frames[0].image[0]) is not None:
        # a wide | tele stereo stream: the reconstruction ran on the wide half with the profile's "2.wide" lens
        key = "2.wide"
        for f in cap.frames:
            h = decode_pair_header(f.image[0])
            if h is not None:
                f.image = split_halves(f.image, h)[0]
            else:
                f.image = f.image[:, : f.image.shape[1] // 2]
    H, W = cap.frames[0].image.shape[:2]
    rs = rec.get("rolling_shutter") or {}
    skew_ms = ((rs.get("crop_timing") or {}).get("stream_skew_ms") or cap.frames[0].header.rolling_shutter_skew_ns * 1e-6
               or prof[key].get("rolling_shutter_ms") or 0.0)
    K, dist = crop_intrinsics(prof[key], W, H)
    nx, ny = (int(v) for v in a.squares.split("x"))
    board = cv2.aruco.CharucoBoard((nx, ny), a.square_mm / 1000, a.marker_mm / 1000,
                                   cv2.aruco.getPredefinedDictionary(DICTS[a.dict]))
    det = cv2.aruco.CharucoDetector(board)
    obj_all = board.getChessboardCorners()
    rows = []  # frame, true centre (3), reconstruction centre (3), reprojection px
    rot = []  # board time, R_wb
    for fi, f in enumerate(cap.frames):
        cc, ci, _, _ = det.detectBoard(f.image)
        if ci is None or len(ci) < 12:
            continue
        obj = obj_all[ci.ravel()].astype(np.float64)
        img = cc.reshape(-1, 2).astype(np.float64)
        ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        ok, rv, tv = cv2.solvePnP(obj, img, K, dist, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        e = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, 1))))
        if not ok or e > 1.5:
            continue
        tb = tum[fi, 0] + (img[:, 1].mean() - (H - 1) / 2) / H * skew_ms * 1e-3
        if not tum[0, 0] <= tb <= tum[-1, 0]:
            continue
        R, _ = cv2.Rodrigues(rv)
        C_rec = [np.interp(tb, tum[:, 0], tum[:, j]) for j in (1, 2, 3)]
        rows.append((fi, *(-R.T @ tv).ravel(), *C_rec, e))
        # board in the reconstruction's world (z up): R_wb = R_wc R_cb, constant for a perfect path
        rot.append((tb, quat_matrix(tum[fi, 4:8]) @ R))
    if len(rows) < 10:
        print(f"only {len(rows)} usable board poses", file=sys.stderr)
        return 1
    Rr = np.array(rows)
    # heading drift against the board: the twist about the world's z of R_wb against the first pose, a line through it
    t_b = np.array([r[0] for r in rot])
    yaw = np.unwrap([twist_z(r[1] @ rot[0][1].T) for r in rot])
    line = np.polyfit(t_b - t_b[0], yaw, 1)
    yaw_res = yaw - np.polyval(line, t_b - t_b[0])
    tilt = [np.degrees(np.arccos(np.clip((r[1] @ rot[0][1].T)[2, 2], -1.0, 1.0))) for r in rot]
    A, B = Rr[:, 4:7], Rr[:, 1:4]
    s, rms = similarity_scale(A, B)
    rng = np.random.default_rng(0)
    bs = [similarity_scale(A[i], B[i])[0] for i in (rng.integers(0, len(A), len(A)) for _ in range(400))]
    err = [100 * (1 / x - 1) for x in bs]
    out = {
        "poses": len(A),
        "reproj_median_px": float(np.median(Rr[:, 7])),
        "skew_ms": skew_ms,
        "scale_error_pct": 100 * (1 / s - 1),
        "ci95_pct": [float(np.percentile(err, 2.5)), float(np.percentile(err, 97.5))],
        "residual_rms_mm": 1000 * rms,
        "camera_span_mm": 1000 * float(np.linalg.norm(B.max(0) - B.min(0))),
        "median_distance_mm": 1000 * float(np.median(np.linalg.norm(B, axis=1))),
        "yaw_drift_deg": float(np.degrees(line[0] * (t_b[-1] - t_b[0]))),
        "yaw_resid_rms_deg": float(np.degrees(np.sqrt(np.mean(yaw_res ** 2)))),
        "tilt_median_deg": float(np.median(tilt)),
        "board_span_s": float(t_b[-1] - t_b[0]),
    }
    if a.json:
        print(json.dumps(out))
    else:
        print(f"{out['poses']} board poses (reprojection median {out['reproj_median_px']:.2f} px, skew {skew_ms:.2f} ms)")
        print(f"metric scale error {out['scale_error_pct']:+.2f} % (95 % {out['ci95_pct'][0]:+.2f}..{out['ci95_pct'][1]:+.2f})")
        print(f"position residual RMS {out['residual_rms_mm']:.2f} mm over a {out['camera_span_mm']:.0f} mm camera span "
              f"at {out['median_distance_mm']:.0f} mm")
        print(f"heading drift against the board {out['yaw_drift_deg']:+.3f} deg over {out['board_span_s']:.1f} s "
              f"(residual {out['yaw_resid_rms_deg']:.3f} deg RMS), tilt median {out['tilt_median_deg']:.3f} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
