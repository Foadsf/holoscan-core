"""Phone accuracy and precision benchmark: a real scan of a ChArUco board against the board's physical geometry.

    python -m holoscan_core.phone_bench run SCAN.mcap RECON_DIR --scan stcal4 --profile PROFILE.json -o results-phone/sm-n950f
    python -m holoscan_core.phone_bench table results-phone/sm-n950f/bench_*.json

`run` scores one reconstruction; `table` gathers runs into the accuracy table (per scan) and the precision table
(spread across scans of the same board, per configuration).

Truth is the printed board: 20 mm squares on a flat sheet (--square-mm, --square-mm-y for a measured print). Every
metric except `path_scale` uses the reconstruction's own camera path, intrinsics and readout, and no other lens model:
- board: each ChArUco corner is triangulated from all frames that see it, each observation at its own row time on the
  reconstructed trajectory (rolling shutter). Edge lengths between neighbouring corners against the square size give the
  metric scale error and its x / y split; a rigid fit of the true corner grid gives `corner_rms_se3_mm` (scale errors
  count, like the `accuracy_mm` gate) and a similarity fit gives the shape error alone; a plane fit gives flatness.
- dense: the mesh (or point cloud) is moved into the board frame by that rigid fit; the vertices over the inner area
  within +-15 mm of the board plane are scored: distance to the board plane (truth, so a depth bias counts), to their
  own plane (flatness), coverage and off-surface vertices.
- path_scale: charuco_truth's method (PnP camera centres with the --profile lens against the trajectory). A focal
  length error in --profile moves that truth (PnP distance is proportional to fx), so it is reported as a cross-check.
- selfcal: the board views of this scan alone give fx, fy, cx, cy (distortion held at the profile's), so a focal length
  that moved with the focus (focus breathing) shows here against the profile.

Results are files tagged `"source": "phone"` (a real capture) and name the host that ran the reconstruction.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA = "holoscan_core.phone_bench/1"
BAND_M = 0.015      # vertices within this distance of the board plane count as board surface
CLUTTER_M = 0.150   # ... and those between BAND_M and this, over the board, as off-surface


# ---------------------------------------------------------------------------------------------- inputs

def read_ply_vertices(path: Path) -> np.ndarray:
    b = path.read_bytes()
    try:
        end = b.index(b"end_header\n") + len(b"end_header\n")
    except ValueError as e:
        raise ValueError(f"{path}: no end_header") from e
    try:
        header = b[:end].decode()
    except UnicodeDecodeError as e:
        raise ValueError(f"{path}: header is not ASCII") from e
    types = {"float": "<f4", "uchar": "u1", "int": "<i4", "uint": "<u4", "double": "<f8", "float32": "<f4"}
    nv, props, cur, fmt_ok = 0, [], None, False
    for ln in header.splitlines():
        t = ln.split()
        if not t:
            continue
        if t[:2] == ["format", "binary_little_endian"]:
            fmt_ok = True
        elif t[:2] == ["element", "vertex"]:
            if len(t) != 3:
                raise ValueError(f"{path}: malformed element line {ln!r}")
            try:
                nv = int(t[2])
            except ValueError as e:
                raise ValueError(f"{path}: bad vertex count {t[2]!r}") from e
            if nv < 0:
                raise ValueError(f"{path}: negative vertex count {nv}")
            cur = "v"
        elif t[:1] == ["element"]:
            cur = t[1] if len(t) >= 2 else None
        elif t[0] == "property" and cur == "v":
            if len(t) < 3:
                raise ValueError(f"{path}: malformed property line {ln!r}")
            if t[1] == "list":
                continue
            if t[1] not in types:
                raise ValueError(f"{path}: unknown property type {t[1]!r} in {ln!r}")
            props.append((t[2], types[t[1]]))
    if not fmt_ok:
        raise ValueError(f"{path}: only binary_little_endian PLY is supported")
    names = [p[0] for p in props]
    if not {"x", "y", "z"} <= set(names):
        raise ValueError(f"{path}: vertex properties lack x/y/z: {names}")
    dt = np.dtype(props)
    if len(b) - end < dt.itemsize * nv:
        raise ValueError(f"{path}: truncated PLY body ({len(b) - end} bytes for {nv} vertices)")
    v = np.frombuffer(b, dt, nv, end)
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def load_frames(mcap: str, camera: str):
    """Frames of the reconstructed camera; a wide | tele stream gives its wide half (what the reconstruction used)."""
    from .capture import load_capture
    from .stereo import decode_pair_header, split_halves
    cap = load_capture(mcap, camera_id=camera)
    stereo = bool(cap.frames) and decode_pair_header(cap.frames[0].image[0]) is not None
    if stereo:
        for f in cap.frames:
            h = decode_pair_header(f.image[0])
            f.image = split_halves(f.image, h)[0] if h is not None else f.image[:, : f.image.shape[1] // 2]
    return cap, stereo


class Trajectory:
    """trajectory.tum (one row per frame at its anchor): camera-to-world pose at any time inside the scan."""

    def __init__(self, tum: np.ndarray):
        from scipy.spatial.transform import Rotation, Slerp
        self.t = tum[:, 0]
        self.p = tum[:, 1:4]
        self.slerp = Slerp(self.t, Rotation.from_quat(tum[:, 4:8]))

    def pose(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.clip(t, self.t[0], self.t[-1])
        R = self.slerp(t).as_matrix()
        p = np.stack([np.interp(t, self.t, self.p[:, j]) for j in range(3)], 1)
        return R, p


# ---------------------------------------------------------------------------------------------- geometry

def rigid_fit(A: np.ndarray, B: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t with B ~ s R A + t (Umeyama; s = 1 without scale)."""
    ma, mb = A.mean(0), B.mean(0)
    Xa, Xb = A - ma, B - mb
    U, S, Vt = np.linalg.svd(Xb.T @ Xa / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (np.sum(Xa ** 2) / len(A))) if with_scale else 1.0
    return s, R, mb - s * R @ ma


def plane_rms(P: np.ndarray) -> float:
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    return float(np.sqrt(np.mean(((P - c) @ n) ** 2)))


def triangulate(C: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Point closest (weighted least squares) to the rays C + lambda b (b unit)."""
    w = np.ones(len(C)) if w is None else w
    P = np.eye(3)[None] - b[:, :, None] * b[:, None, :]
    A = np.einsum("n,nij->ij", w, P)
    y = np.einsum("n,nij,nj->i", w, P, C)
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]  # degenerate (parallel) rays: least-squares point


def board_corners(cap, rec: dict, traj: Trajectory, board, det, every: int = 1, min_obs: int = 4):
    """Triangulate every ChArUco corner from its observations on the reconstruction's own path and lens.

    Returns ids, points (N, 3) in the reconstruction world, per-corner RMS reprojection error (px), observation
    count and the number of frames with the board."""
    import cv2
    from .stereo import detect
    if not cap.frames:
        return (np.array([], int), np.empty((0, 3)), np.array([]), np.array([], int), 0)
    K = rec["intrinsics"]
    Km = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1.0]])
    dist = np.array(K.get("dist_opencv_k1k2p1p2k3") or [0.0] * 5, float)
    H = cap.frames[0].image.shape[0]
    readout_s = float(rec.get("readout_ms") or 0.0) * 1e-3
    obs: dict[int, list] = {}
    n_board = 0
    for fi in range(0, min(len(cap.frames), len(traj.t)), every):
        d = detect(det, board, cap.frames[fi].image, min_corners=6)
        if d is None:
            continue
        n_board += 1
        ids, pts = d
        xn = cv2.undistortPoints(pts.reshape(-1, 1, 2), Km, dist).reshape(-1, 2)
        t = traj.t[fi] + (pts[:, 1] - (H - 1) / 2) / (H - 1) * readout_s   # row time (anchor = middle row)
        R, p = traj.pose(t)
        rays = np.einsum("nij,nj->ni", R, np.c_[xn, np.ones(len(xn))])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        for k, i in enumerate(ids):
            obs.setdefault(int(i), []).append((p[k], rays[k], R[k], pts[k], fi))
    board_corners.last_obs = obs   # per corner: (centre, ray, R, pixel), for segment_scales
    out_ids, out_X, out_rms, out_n = [], [], [], []
    for i, o in sorted(obs.items()):
        if len(o) < min_obs:
            continue
        C = np.array([x[0] for x in o])
        b = np.array([x[1] for x in o])
        Rs = np.array([x[2] for x in o])
        uv = np.array([x[3] for x in o])
        # Skip obviously collinear/parallel ray sets before triangulation; the final parallax check below also
        # re-verifies the surviving inlier subset.
        bm = b.mean(0) / max(np.linalg.norm(b.mean(0)), 1e-12)
        if np.degrees(np.arccos(np.clip(np.min(b @ bm), -1, 1))) < 0.5:
            continue
        w = np.ones(len(o))
        for _ in range(4):   # reweight: drop observations off by more than 2 px (bad frames, bad corners)
            X = triangulate(C, b, w)
            Xc = np.einsum("nji,nj->ni", Rs, X - C)          # world -> camera
            ok = Xc[:, 2] > 0
            if ok.sum() < max(min_obs, 1):
                # No in-front observation can support this corner: skip it before projectPoints, which raises
                # on an empty point set (all corners behind the cameras).
                w = np.zeros(len(o))
                break
            proj = cv2.projectPoints(Xc[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), Km, dist)[0].reshape(-1, 2)
            e = np.full(len(o), np.inf)
            e[ok] = np.linalg.norm(proj - uv[ok], axis=1)
            w = (e < 2.0).astype(float)
            if w.sum() < min_obs:
                break
        if w.sum() < min_obs:
            continue
        # parallax: the rays must span an angle, or the depth is not determined
        bb = b[w > 0]
        if np.degrees(np.arccos(np.clip(np.min(bb @ bb.mean(0) / np.linalg.norm(bb.mean(0))), -1, 1))) < 1.0:
            continue
        out_ids.append(i)
        out_X.append(X)
        out_rms.append(float(np.sqrt(np.mean(e[w > 0] ** 2))))
        out_n.append(int(w.sum()))
    return np.array(out_ids, int), np.array(out_X).reshape(-1, 3), np.array(out_rms), np.array(out_n), n_board


def segment_scales(obs: dict, nx: int, sq_x: float, sq_y: float, seg: int = 100) -> dict:
    """Board edge scale from corners triangulated within each segment of `seg` frames alone: the local metric scale
    of the path, and its spread over the scan (a drifting path gives each segment its own size)."""
    cols = nx - 1
    last = max((x[4] for o in obs.values() for x in o), default=-1)
    rows = []
    for s0 in range(0, last + 1, seg):
        Xs = {}
        for i, o in obs.items():
            oo = [x for x in o if s0 <= x[4] < s0 + seg]
            if len(oo) < 6:
                continue
            b = np.array([x[1] for x in oo])
            m = b.mean(0) / np.linalg.norm(b.mean(0))
            if np.degrees(np.arccos(np.clip(np.min(b @ m), -1, 1))) < 0.5:
                continue
            Xs[i] = triangulate(np.array([x[0] for x in oo]), b)
        r = [np.linalg.norm(Xs[i + 1] - Xs[i]) / sq_x for i in Xs if i % cols != cols - 1 and i + 1 in Xs]
        r += [np.linalg.norm(Xs[i + cols] - Xs[i]) / sq_y for i in Xs if i + cols in Xs]
        if len(r) >= 10:
            rows.append((s0, len(Xs), 100 * (float(np.median(r)) - 1)))
    if not rows:
        return {}
    e = np.array([r[2] for r in rows])
    return {"segment_frames": seg, "segments": [{"first_frame": a, "corners": b, "edge_scale_error_pct": c} for a, b, c in rows],
            "median_pct": float(np.median(e)), "sd_pct": float(np.std(e, ddof=1)) if len(e) > 1 else 0.0,
            "range_pct": float(e.max() - e.min())}


def board_metrics(ids, X, nx: int, sq_x: float, sq_y: float) -> dict:
    """Metric checks of triangulated corners against the true grid (corner id = row * (nx - 1) + col)."""
    cols = nx - 1
    truth = np.c_[(ids % cols + 1) * sq_x, (ids // cols + 1) * sq_y, np.zeros(len(ids))]
    pos = {int(i): k for k, i in enumerate(ids)}
    ex, ey = [], []
    for k, i in enumerate(ids):
        if i % cols != cols - 1 and i + 1 in pos:
            ex.append(np.linalg.norm(X[pos[i + 1]] - X[k]))
        if i + cols in pos:
            ey.append(np.linalg.norm(X[pos[i + cols]] - X[k]))
    ex, ey = np.array(ex), np.array(ey)
    _, R, t = rigid_fit(X, truth, with_scale=False)
    se3 = truth - (X @ R.T + t)
    s, Rs, ts = rigid_fit(X, truth, with_scale=True)
    sim3 = truth - (s * X @ Rs.T + ts)
    allx = np.r_[ex / sq_x, ey / sq_y]
    edges = np.r_[ex - sq_x, ey - sq_y]
    # No neighbouring corner pairs: the edge metrics are missing (None), not NaN from an empty median/mean.
    return {
        "corners": int(len(ids)),
        "edges": int(len(allx)),
        "edge_scale_error_pct": 100 * float(np.median(allx) - 1) if len(allx) else None,
        "edge_scale_error_x_pct": 100 * float(np.median(ex) / sq_x - 1) if len(ex) else None,
        "edge_scale_error_y_pct": 100 * float(np.median(ey) / sq_y - 1) if len(ey) else None,
        "edge_error_mean_mm": 1000 * float(np.mean(edges)) if len(edges) else None,
        "edge_error_sd_mm": 1000 * float(np.std(edges)) if len(edges) else None,
        "edge_error_mad_mm": 1000 * float(1.4826 * np.median(np.abs(edges - np.median(edges)))) if len(edges) else None,
        "corner_rms_se3_mm": 1000 * float(np.sqrt(np.mean(np.sum(se3 ** 2, 1)))),
        "corner_rms_sim3_mm": 1000 * float(np.sqrt(np.mean(np.sum(sim3 ** 2, 1)))),
        "sim3_scale_error_pct": 100 * float(1 / s - 1),
        "corner_flatness_rms_mm": 1000 * plane_rms(X),
    }, (R, t)


def dense_metrics(V: np.ndarray, R: np.ndarray, t: np.ndarray, nx: int, ny: int, sq_x: float, sq_y: float,
                  cell: float = 0.002) -> dict:
    """Vertices in the board frame (B = R V + t) over the inner area against the board plane z = 0."""
    B = V @ R.T + t
    x0, x1, y0, y1 = sq_x, (nx - 1) * sq_x, sq_y, (ny - 1) * sq_y
    inside = (B[:, 0] >= x0) & (B[:, 0] <= x1) & (B[:, 1] >= y0) & (B[:, 1] <= y1)
    z = B[:, 2]
    on = inside & (np.abs(z) <= BAND_M)
    if on.sum() < 50:
        return {"vertices_on_board": int(on.sum())}
    P = B[on]
    ix = np.clip(np.floor((P[:, 0] - x0) / cell).astype(int), 0, int(np.ceil((x1 - x0) / cell)) - 1)
    iy = np.clip(np.floor((P[:, 1] - y0) / cell).astype(int), 0, int(np.ceil((y1 - y0) / cell)) - 1)
    ncx, ncy = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    za = np.abs(z[on])
    return {
        "vertices_on_board": int(on.sum()),
        "board_area_coverage_pct": 100 * len(np.unique(iy * ncx + ix)) / (ncx * ncy),
        "to_board_mean_mm": 1000 * float(np.mean(z[on])),
        "to_board_rms_mm": 1000 * float(np.sqrt(np.mean(z[on] ** 2))),
        "to_board_median_abs_mm": 1000 * float(np.median(za)),
        "to_board_p90_abs_mm": 1000 * float(np.percentile(za, 90)),
        "within_2mm_pct": 100 * float(np.mean(za <= 0.002)),
        "within_5mm_pct": 100 * float(np.mean(za <= 0.005)),
        "flatness_rms_mm": 1000 * plane_rms(P),
        "off_surface_15_150mm": int((inside & (np.abs(z) > BAND_M) & (np.abs(z) <= CLUTTER_M)).sum()),
    }


def selfcal(cap, board, det, prof_cam: dict | None, max_views: int = 60) -> dict | None:
    """fx, fy, cx, cy from this scan's own board views, distortion held at the profile's (or free with k3)."""
    import cv2
    from .stereo import detect
    if not cap.frames:
        return None
    H, W = cap.frames[0].image.shape[:2]
    views = []
    step = max(1, len(cap.frames) // (4 * max_views))
    for fi in range(0, len(cap.frames), step):
        d = detect(det, board, cap.frames[fi].image, min_corners=20)
        if d is not None:
            views.append(d)
    if len(views) < 8:
        return None
    views = [views[i] for i in np.linspace(0, len(views) - 1, min(max_views, len(views))).astype(int)]
    obj_all = board.getChessboardCorners().astype(np.float32)
    obj = [obj_all[i] for i, _ in views]
    img = [p.astype(np.float32) for _, p in views]
    out = {"views": len(views)}
    if prof_cam is not None:
        K0 = np.array([[prof_cam["fx"], 0, prof_cam["cx"]], [0, prof_cam["fy"], prof_cam["cy"]], [0, 0, 1.0]])
        d0 = np.array((prof_cam.get("dist") or [0.0] * 5)[:5], float)
    else:
        f0 = 0.8 * max(W, H)
        K0, d0 = np.array([[f0, 0, (W - 1) / 2], [0, f0, (H - 1) / 2], [0, 0, 1.0]]), np.zeros(5)
    fixed_dist = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
                  | cv2.CALIB_FIX_TANGENT_DIST)
    for name, flags in (("dist_fixed", fixed_dist), ("dist_free_k3", cv2.CALIB_USE_INTRINSIC_GUESS)):
        try:
            rms, K, d, _, _, sd, _, _ = cv2.calibrateCameraExtended(obj, img, (W, H), K0.copy(), d0.copy(), flags=flags)
        except cv2.error as e:
            out[name] = {"error": str(e).splitlines()[-1]}
            continue
        sd = sd.ravel()
        out[name] = {"rms_px": float(rms), "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]),
                     "cy": float(K[1, 2]), "dist": d.ravel()[:5].tolist(),
                     "std": {"fx": float(sd[0]), "fy": float(sd[1]), "cx": float(sd[2]), "cy": float(sd[3])}}
        if prof_cam is not None:
            out[name]["fx_vs_profile_pct"] = 100 * float(K[0, 0] / prof_cam["fx"] - 1)
            out[name]["fy_vs_profile_pct"] = 100 * float(K[1, 1] / prof_cam["fy"] - 1)
    return out


def profile_camera(profile: dict, rec: dict, stereo: bool, W: int, H: int) -> dict | None:
    """The profile lens the reconstruction used, at the reconstructed image size."""
    from .charuco_truth import crop_intrinsics
    cams = profile.get("cameras", {})
    key = "2.wide" if stereo else str(rec.get("camera_id", "0"))
    if key not in cams:
        return None
    K, dist = crop_intrinsics(cams[key], W, H)
    return {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "dist": dist.tolist()}


def focus_summary(cap) -> dict:
    fd = np.array([f.header.focus_distance_diopters for f in cap.frames], float)
    fd = fd[np.isfinite(fd) & (fd > 0)]
    if not len(fd):
        return {}
    return {"median_diopters": float(np.median(fd)), "p5_diopters": float(np.percentile(fd, 5)),
            "p95_diopters": float(np.percentile(fd, 95))}


def path_scale(a, rec: dict, profile_path: Path) -> dict:
    """charuco_truth (PnP camera centres with profile_path's lens against the trajectory), as a dict."""
    import contextlib
    import io
    from . import charuco_truth
    buf = io.StringIO()
    args = [a.mcap, str(a.recon_dir), "--profile", str(profile_path), "--camera", str(rec.get("camera_id", a.camera)),
            "--squares", a.squares, "--square-mm", str(a.square_mm), "--marker-mm", str(a.marker_mm), "--json"]
    with contextlib.redirect_stdout(buf):
        rc = charuco_truth.main(args)
    return json.loads(buf.getvalue().strip().splitlines()[-1]) if rc == 0 else {"error": rc}


# ---------------------------------------------------------------------------------------------- commands

def run(a) -> int:
    from .stereo import make_board, make_detector
    t0 = time.time()
    rec = json.loads((a.recon_dir / "recon.json").read_text(encoding="utf-8"))
    tum = np.loadtxt(a.recon_dir / "trajectory.tum", ndmin=2)
    cap, stereo = load_frames(a.mcap, str(rec.get("camera_id", a.camera)))
    if not cap.frames:
        print(f"{a.mcap}: no frames from camera {rec.get('camera_id', a.camera)}", file=sys.stderr)
        return 2
    if len(tum) != len(cap.frames):
        print(f"trajectory has {len(tum)} rows for {len(cap.frames)} frames", file=sys.stderr)
        return 2
    H, W = cap.frames[0].image.shape[:2]
    nx, ny = (int(v) for v in a.squares.split("x"))
    sq_x = a.square_mm / 1000
    sq_y = (a.square_mm_y or a.square_mm) / 1000
    board = make_board(a.squares, a.square_mm, a.marker_mm, a.dict)
    det = make_detector(board)
    traj = Trajectory(tum)
    ids, X, rms, nobs, n_board = board_corners(cap, rec, traj, board, det, every=a.every)
    out: dict = {
        "schema": SCHEMA, "source": "phone", "device": a.device, "scan": a.scan, "config": a.config,
        "capture": Path(a.mcap).name, "stereo": stereo, "frames": len(cap.frames), "image": [W, H],
        "host": a.host or "unspecified", "python": platform.python_version(),
        "board": {"squares": a.squares, "square_mm": [a.square_mm, a.square_mm_y or a.square_mm]},
        "recon": {k: rec.get(k) for k in ("scale_source", "readout_ms", "readout_freed", "t_d_s", "reproj_rms_px",
                                          "inlier_ratio", "path_length_m", "intrinsics")},
        "focus": focus_summary(cap),
        "board_frames": n_board,
    }
    if len(ids) >= 12:
        bm, (R, t) = board_metrics(ids, X, nx, sq_x, sq_y)
        bm["corner_reproj_rms_px_median"] = float(np.median(rms))
        bm["observations_median"] = float(np.median(nobs))
        out["board"].update(bm)
        for name in ("mesh.ply", "points.ply"):
            p = a.recon_dir / name
            if p.is_file():
                out["dense_" + name.split(".")[0]] = dense_metrics(read_ply_vertices(p), R, t, nx, ny, sq_x, sq_y)
    else:
        out["board"]["error"] = f"only {len(ids)} corners triangulated"
    out["board_segments"] = segment_scales(board_corners.last_obs, nx, sq_x, sq_y)
    profile = json.loads(a.profile.read_text(encoding="utf-8")) if a.profile else {}
    pc = profile_camera(profile, rec, stereo, W, H) if profile else None
    if a.selfcal:
        out["selfcal"] = selfcal(cap, board, det, pc)
    if a.profile:
        out["path_scale"] = path_scale(a, rec, a.profile)
        sc = (out.get("selfcal") or {}).get("dist_fixed") or {}
        if "fx" in sc and pc is not None:
            # the same check with this scan's own lens (selfcal), so a profile focal length off at the scan's focus
            # does not move the truth: a profile for exactly this image, distortion kept
            import tempfile
            key = "2.wide" if stereo else str(rec.get("camera_id", a.camera))
            cam = {"width": W, "height": H, "fx": sc["fx"], "fy": sc["fy"], "cx": sc["cx"], "cy": sc["cy"],
                   "dist": pc["dist"], **{k: v for k, v in profile["cameras"][key].items() if k == "rolling_shutter_ms"}}
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "selfcal.json"
                p.write_text(json.dumps({"name": "selfcal", "cameras": {key: cam}}), encoding="utf-8")
                out["path_scale_selfcal"] = path_scale(a, rec, p)
    out["bench_s"] = round(time.time() - t0, 1)
    text = json.dumps(out, indent=1, default=float)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        dst = a.out / f"bench_{a.scan}_{a.config}.json"
        dst.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {dst}")
    print(text)
    return 0


METRICS = [("board", "edge_scale_error_pct", "edge scale %"), ("board", "edge_error_sd_mm", "edge sd mm"),
           ("board", "corner_rms_se3_mm", "corners SE3 mm"), ("board", "corner_rms_sim3_mm", "corners Sim3 mm"),
           ("board", "corner_flatness_rms_mm", "corner flat mm"), ("dense_mesh", "to_board_rms_mm", "mesh-board RMS mm"),
           ("dense_mesh", "to_board_median_abs_mm", "mesh-board med mm"), ("dense_mesh", "flatness_rms_mm", "mesh flat mm"),
           ("dense_mesh", "board_area_coverage_pct", "coverage %"), ("path_scale", "scale_error_pct", "path scale %"),
           ("path_scale_selfcal", "scale_error_pct", "path scale (selfcal lens) %"),
           ("board_segments", "median_pct", "segment scale median %"), ("board_segments", "sd_pct", "segment scale SD %")]


def table(a) -> int:
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.files]
    runs = [r for r in runs if r.get("schema") == SCHEMA]
    def val(r, sec, k):
        v = (r.get(sec) or {}).get(k)
        return v if isinstance(v, (int, float)) else None
    lines = ["| scan | config | " + " | ".join(m[2] for m in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for r in sorted(runs, key=lambda r: (r["scan"], r["config"])):
        cells = [f"{v:+.2f}" if (v := val(r, s, k)) is not None and "pct" in k and "coverage" not in k
                 else (f"{v:.2f}" if v is not None else "-") for s, k, _ in METRICS]
        lines.append(f"| {r['scan']} | {r['config']} | " + " | ".join(cells) + " |")
    lines += ["", "Precision (across scans, per configuration): mean / SD / n", "",
              "| config | " + " | ".join(m[2] for m in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for cfg in sorted({r["config"] for r in runs}):
        cells = []
        for s, k, _ in METRICS:
            v = np.array([x for r in runs if r["config"] == cfg and (x := val(r, s, k)) is not None])
            cells.append(f"{v.mean():.2f} / {v.std(ddof=1):.2f} / {len(v)}" if len(v) > 1 else "-")
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="score one reconstruction")
    r.add_argument("mcap")
    r.add_argument("recon_dir", type=Path)
    r.add_argument("--scan", required=True, help="scan id (e.g. stcal4)")
    r.add_argument("--config", default="main", help="label of the reconstruction settings")
    r.add_argument("--profile", type=Path, help="lens model for the PnP path cross-check and the selfcal prior")
    r.add_argument("--camera", default="0")
    r.add_argument("--device", default="SM-N950F")
    r.add_argument("--host", default="", help="where the reconstruction ran (e.g. 'kaggle cpu', 'phone')")
    r.add_argument("--squares", default="10x8")
    r.add_argument("--square-mm", type=float, default=20.0)
    r.add_argument("--square-mm-y", type=float, default=0.0, help="measured square height when it differs (print)")
    r.add_argument("--marker-mm", type=float, default=14.0)
    r.add_argument("--dict", default="5x5_100")
    r.add_argument("--every", type=int, default=1, help="use every n-th frame for the corner triangulation")
    r.add_argument("--selfcal", action="store_true", help="also calibrate fx, fy, cx, cy from this scan's board views")
    r.add_argument("-o", "--out", type=Path)
    t = sub.add_parser("table", help="accuracy and precision tables from bench JSON files")
    t.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else table(a)


if __name__ == "__main__":
    sys.exit(main())
