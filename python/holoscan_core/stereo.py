"""Wide | tele stereo frames from a rooted SM-N950F, and their ChArUco calibration.

android-instruments' camera shim (``persist.instruments.camera.bridge_mode=stereo``) makes framework camera 2
deliver, in each YUV frame, the wide camera's centre crop in the left half and the telephoto's in the right
half, both from the same Samsung dual-mode frame pair. The app records camera 2 like any other camera
(``--es camera 2 --es width 1440 --es height 1080``), so a scan holds these frames unchanged.

The first 64 bytes of luma row 0 carry a pair header. Layout, little-endian (implemented here from the
interface description in android-instruments ``docs/units/camera-bridge.md``, "Stereo mode"):

====== =============================================================================================
bytes  field
====== =============================================================================================
0      magic 0x52545349 ("ISTR")
4      version 1
8      seq: 1, 2, ... per composed pair; gaps mean dropped pairs
12     flags: bit 0 wide fresh, bit 1 tele fresh (the timestamp changed since the previous pair)
16     wide_ts, ns, CLOCK_BOOTTIME
24     tele_ts, ns, CLOCK_BOOTTIME
32     process_ts, ns, CLOCK_BOOTTIME, when the pair was composed
40-59  u16: wide_w, wide_h, tele_w, tele_h, wide_x, wide_y, tele_x, tele_y, half_w, half_h
60     FNV-1a 32 of bytes 0-59
====== =============================================================================================

The crop origins are in each camera's own frame, so a half's intrinsics are that camera's with the principal
point shifted by the origin. Pairs are exposure-synchronous only once the offset tele_ts - wide_ts has settled
(1-3 s after the stream starts; within 70 us after that on the SM-N950F), so pairs are selected by that offset.

    python -m holoscan_core.stereo info scan.mcap
    python -m holoscan_core.stereo calib scan.mcap --out rig.json [--wide-prior P --tele-prior P]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

MAGIC, VERSION, HEADER_BYTES = 0x52545349, 1, 64
FLAG_WIDE_FRESH, FLAG_TELE_FRESH = 1, 2
_PAIR = struct.Struct("<IIIIqqq10H")  # the 60 checked bytes; the check value follows
assert _PAIR.size == 60


def fnv1a32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


@dataclass
class PairHeader:
    seq: int
    flags: int
    wide_ts: int
    tele_ts: int
    process_ts: int
    wide_w: int
    wide_h: int
    tele_w: int
    tele_h: int
    wide_x: int
    wide_y: int
    tele_x: int
    tele_y: int
    half_w: int
    half_h: int

    @property
    def offset_us(self) -> float:
        return (self.tele_ts - self.wide_ts) / 1000.0

    def encode(self) -> bytes:
        body = _PAIR.pack(MAGIC, VERSION, *asdict(self).values())
        return body + struct.pack("<I", fnv1a32(body))


def decode_pair_header(row0) -> PairHeader | None:
    """The pair header at the start of luma row 0 (bytes or a uint8 array), or None if absent or corrupt."""
    b = bytes(np.asarray(row0, np.uint8).ravel()[:HEADER_BYTES]) if not isinstance(row0, (bytes, bytearray)) \
        else bytes(row0[:HEADER_BYTES])
    if len(b) < HEADER_BYTES:
        return None
    v = _PAIR.unpack_from(b, 0)
    if v[0] != MAGIC or v[1] != VERSION or struct.unpack_from("<I", b, 60)[0] != fnv1a32(b[:60]):
        return None
    return PairHeader(*v[2:])


def split_halves(img: np.ndarray, h: PairHeader) -> tuple[np.ndarray, np.ndarray]:
    """Wide (left) and tele (right) halves, each half_h x half_w, in the halves' own pixel frames.

    Row 0 of the left half carries the header, so it is replaced by row 1 (a one-row edge, never a corner).
    """
    if h.half_w < 2 or h.half_h < 2:
        raise ValueError(f"pair header halves are {h.half_w}x{h.half_h}: need at least 2x2 "
                         "(row 0 of the left half is replaced by row 1)")
    if img.shape[1] < 2 * h.half_w or img.shape[0] < h.half_h:
        raise ValueError(f"frame {img.shape[1]}x{img.shape[0]} smaller than two {h.half_w}x{h.half_h} halves")
    wide = img[:h.half_h, :h.half_w].copy()
    wide[0] = wide[1]
    tele = img[:h.half_h, h.half_w:2 * h.half_w].copy()
    return wide, tele


def half_intrinsics(cam: dict, crop_x: int, crop_y: int, half_w: int, half_h: int) -> dict:
    """A profile camera (its full stream) as seen through a crop with origin (crop_x, crop_y)."""
    out = dict(cam)
    out.update(width=half_w, height=half_h, cx=cam["cx"] - crop_x, cy=cam["cy"] - crop_y)
    return out


def K_of(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1.0]])
    return K, np.array((cam.get("dist") or [0.0] * 5)[:5], float)


@dataclass
class PairSelection:
    accepted: list[int]       # frame indices
    no_header: int
    stale: int                # a camera did not deliver a new image for this pair
    offset: int               # |tele_ts - wide_ts| above the limit
    seq_gaps: int             # pairs the shim composed that never reached the recording
    offsets_us: list[float]   # every decoded frame, in frame order


def select_pairs(headers: list[PairHeader | None], max_offset_us: float = 500.0) -> PairSelection:
    """Frames usable as synchronous pairs: valid header, both images fresh, |tele_ts - wide_ts| within the limit."""
    acc, nh, st, off, gaps, offs = [], 0, 0, 0, 0, []
    prev_seq = None
    for i, h in enumerate(headers):
        if h is None:
            nh += 1
            continue
        offs.append(h.offset_us)
        if prev_seq is not None and h.seq > prev_seq + 1:
            gaps += h.seq - prev_seq - 1
        prev_seq = h.seq
        if (h.flags & (FLAG_WIDE_FRESH | FLAG_TELE_FRESH)) != (FLAG_WIDE_FRESH | FLAG_TELE_FRESH):
            st += 1
        elif abs(h.offset_us) > max_offset_us:
            off += 1
        else:
            acc.append(i)
    return PairSelection(acc, nh, st, off, gaps, offs)


# ---------------------------------------------------------------------------------------------- calibration

DICTS = {"4x4_50": "DICT_4X4_50", "5x5_100": "DICT_5X5_100"}


def make_board(squares: str = "10x8", square_mm: float = 20.0, marker_mm: float = 14.0, dict_name: str = "5x5_100"):
    import cv2
    try:
        nx, ny = (int(v) for v in squares.split("x"))
    except (ValueError, AttributeError) as e:
        raise ValueError(f"squares must be 'NxM' with positive integers, got {squares!r}") from e
    if nx <= 0 or ny <= 0:
        raise ValueError(f"squares must be 'NxM' with positive integers, got {squares!r}")
    if dict_name not in DICTS:
        raise ValueError(f"unknown charuco dict {dict_name!r} (known: {sorted(DICTS)})")
    if square_mm <= 0 or marker_mm <= 0:
        raise ValueError(f"square_mm and marker_mm must be positive, got {square_mm} and {marker_mm}")
    return cv2.aruco.CharucoBoard((nx, ny), square_mm / 1000, marker_mm / 1000,
                                  cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTS[dict_name])))


def make_detector(board):
    """A charuco detector for printed boards: a corner next to a single marker counts, and the threshold
    window is widened (printer streaks split marker borders)."""
    import cv2
    dp = cv2.aruco.DetectorParameters()
    dp.adaptiveThreshWinSizeMax = 43
    cp = cv2.aruco.CharucoParameters()
    cp.minMarkers = 1
    return cv2.aruco.CharucoDetector(board, cp, dp)


def detect(det, board, img: np.ndarray, min_corners: int, median: int = 5,
           refine: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    """Charuco corner ids and image points (N, 2) float64, or None with fewer than min_corners.

    Markers are searched on a median-filtered copy and on the original, and the search with more corners wins.
    The median closes thin printer streaks: on the SM-N950F's wide half of the user's sheet it finds 63 of 63
    corners against 23 without it. It also erases markers only a few pixels across, which is when the board is
    far away, and then the original wins. Corners are refined on the original image (OpenCV 4.13's
    CharucoDetector alone is about +0.5 px off), with a window kept inside a quarter of the corner spacing.
    refine=False returns the detector's own corners (the negative control in the tests).
    """
    import cv2
    best = (None, None)
    for m in ((median, 0) if median else (0,)):
        cc, ci, _, _ = det.detectBoard(cv2.medianBlur(img, m) if m else img)
        if ci is not None and (best[1] is None or len(ci) > len(best[1])):
            best = (cc, ci)
    cc, ci = best
    if ci is None or len(ci) < min_corners:
        return None
    pts = cc.reshape(-1, 2).astype(np.float32)
    if refine:
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(d, np.inf)
        spacing = float(np.median(d.min(1)))
        win = int(np.clip(spacing / 4, 2, 5))
        # a corner whose refinement window leaves the image cannot be refined (cornerSubPix asserts): drop it
        h, w = img.shape[:2]
        m = ((pts[:, 0] >= win + 1) & (pts[:, 0] <= w - win - 2) & (pts[:, 1] >= win + 1) & (pts[:, 1] <= h - win - 2))
        pts, ci = pts[m], ci.ravel()[m]
        if len(ci) < min_corners:
            return None
        pts = cv2.cornerSubPix(img, pts.reshape(-1, 1, 2), (win, win), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-3)).reshape(-1, 2)
    return ci.ravel().astype(int), pts.astype(np.float64)


def _mono(board, views, size, prior: dict | None, fix_k3: bool = True):
    """calibrateCamera on charuco views [(ids, pts)]; with a prior, it starts from (and is anchored by) it."""
    import cv2
    obj_all = board.getChessboardCorners().astype(np.float32)
    obj = [obj_all[ids] for ids, _ in views]
    img = [p.astype(np.float32) for _, p in views]
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    K0, d0 = (K_of(prior) if prior else (None, None))
    if prior is not None:
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, d, rv, tv, sd_in, _, per_view = cv2.calibrateCameraExtended(
        obj, img, size, K0.copy() if K0 is not None else None, d0.copy() if d0 is not None else None, flags=flags)
    std = sd_in.ravel()
    return {"rms_px": float(rms), "K": K, "dist": d.ravel()[:5], "per_view_px": per_view.ravel().tolist(),
            "std": {"fx": float(std[0]), "fy": float(std[1]), "cx": float(std[2]), "cy": float(std[3])},
            "rvecs": rv, "tvecs": tv}


def _stereo(board, pairs, Kw, dw, Kt, dt, size):
    """stereoCalibrate with fixed intrinsics: R, T (tele from wide, metres) and the RMS."""
    import cv2
    obj_all = board.getChessboardCorners().astype(np.float32)
    O, A, B = [], [], []
    for (iw, pw), (it, pt) in pairs:
        common, ia, ib = np.intersect1d(iw, it, return_indices=True)
        O.append(obj_all[common])
        A.append(pw[ia].astype(np.float32))
        B.append(pt[ib].astype(np.float32))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-12)
    rms, *_, R, T, _, _ = cv2.stereoCalibrate(O, A, B, Kw, dw, Kt, dt, size, flags=cv2.CALIB_FIX_INTRINSIC,
                                              criteria=crit)
    return float(rms), R, T.ravel()


def _per_pair_extrinsics(board, pairs, Kw, dw, Kt, dt):
    """T_tele_from_wide from each pair on its own (PnP in both halves): the scatter is an independent check."""
    import cv2
    obj_all = board.getChessboardCorners().astype(np.float64)
    out = []
    for (iw, pw), (it, pt) in pairs:
        poses = []
        for ids, p, K, d in ((iw, pw, Kw, dw), (it, pt, Kt, dt)):
            ok, rv, tv = cv2.solvePnP(obj_all[ids], p, K, d, flags=cv2.SOLVEPNP_IPPE)
            if ok:
                ok, rv, tv = cv2.solvePnP(obj_all[ids], p, K, d, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
            if not ok or rv is None or tv is None:
                poses = None  # a failed PnP feeds garbage into Rodrigues: skip the pair, don't crash the run
                break
            poses.append((cv2.Rodrigues(rv)[0], tv.ravel()))
        if poses is None:
            continue
        (Rw, tw), (Rt, tt) = poses
        R = Rt @ Rw.T
        out.append((R, tt - R @ tw))
    return out


def _project(X, rv, tv, k):
    """OpenCV pinhole + radial-tangential (k1, k2, p1, p2) projection of board points X (N, 3), vectorised."""
    from scipy.spatial.transform import Rotation
    Xc = Rotation.from_rotvec(rv).apply(X) + tv
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    fx, fy, cx, cy, k1, k2, p1, p2 = k
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.c_[fx * xd + cx, fy * yd + cy]


def joint_refine(board, wide_views, tele_views, wide: dict, tele: dict, R, t, loss_px: float = 1.0,
                 max_nfev: int = 200, method: str = "trf", fix_wide: bool = False) -> dict:
    """Sparse bundle adjustment of both lens models, the rig and one board pose per frame.

    A pair constrains both cameras through one board pose plus the fixed rig, so the tele's focal length cannot
    trade off against the board distance (it must agree with the wide's distance at every pose, and the poses
    span a range of distances). Frames seen by one camera only still add their corners. Huber loss at loss_px.
    wide_views / tele_views: aligned per-frame detections (ids, pts) or None.
    """
    import cv2
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation
    obj = board.getChessboardCorners().astype(np.float64)
    Kw, dw = K_of(wide)
    Kt, dt = K_of(tele)
    R = np.asarray(R, float)
    t = np.asarray(t, float).ravel()
    frames = [(a, b) for a, b in zip(wide_views, tele_views) if a is not None or b is not None]
    poses = []
    for a, b in frames:  # initial board-to-wide pose, from whichever camera saw the board
        if a is not None:
            ok, rv, tv = cv2.solvePnP(obj[a[0]], a[1], Kw, dw)
            poses.append(np.r_[rv.ravel(), tv.ravel()])
        else:
            ok, rv, tv = cv2.solvePnP(obj[b[0]], b[1], Kt, dt)
            Rt = cv2.Rodrigues(rv)[0]
            Rw = R.T @ Rt
            poses.append(np.r_[cv2.Rodrigues(Rw)[0].ravel(), R.T @ (tv.ravel() - t)])
    kw = np.r_[Kw[0, 0], Kw[1, 1], Kw[0, 2], Kw[1, 2], dw[:4]]
    kt = np.r_[Kt[0, 0], Kt[1, 1], Kt[0, 2], Kt[1, 2], dt[:4]]
    x0 = np.r_[kw, kt, Rotation.from_matrix(R).as_rotvec(), t, np.concatenate(poses)]
    nf = len(frames)
    obs = []  # (frame, camera, ids, pts)
    for f, (a, b) in enumerate(frames):
        if a is not None:
            obs.append((f, 0, a[0], a[1]))
        if b is not None:
            obs.append((f, 1, b[0], b[1]))
    nres = sum(2 * len(o[2]) for o in obs)
    S = lil_matrix((nres, len(x0)), dtype=np.int8)
    row = 0
    for f, cam, ids, _ in obs:
        n = 2 * len(ids)
        S[row:row + n, (0 if cam == 0 else 8) + np.arange(8)] = 1
        if cam == 1:
            S[row:row + n, 16 + np.arange(6)] = 1
        S[row:row + n, 22 + 6 * f + np.arange(6)] = 1
        row += n

    def resid(x):
        rr = Rotation.from_rotvec(x[16:19])
        out = []
        for f, cam, ids, pts in obs:
            p = x[22 + 6 * f: 28 + 6 * f]
            if cam == 0:
                pr = _project(obj[ids], p[:3], p[3:], x[0:8])
            else:  # board -> wide -> tele
                Rb = rr * Rotation.from_rotvec(p[:3])
                pr = _project(obj[ids], Rb.as_rotvec(), rr.apply(p[3:]) + x[19:22], x[8:16])
            out.append((pr - pts).ravel())
        return np.concatenate(out)

    # fix_wide: hold the wide lens model (an independent, better-conditioned calibration). A shared scale of both
    # focal lengths trades against the board distances when the board tilts are modest; holding the wide removes it.
    free = np.ones(len(x0), bool)
    if fix_wide:
        free[0:8] = False
    fi = np.nonzero(free)[0]

    def resid_free(z):
        x = x0.copy()
        x[fi] = z
        return resid(x)

    if method == "lm":  # dense Levenberg-Marquardt: converges far faster on the f / distance coupling (small sets)
        sol = least_squares(resid_free, x0[fi], method="lm", x_scale="jac", max_nfev=max_nfev)
    else:
        sol = least_squares(resid_free, x0[fi], jac_sparsity=S.tocsr()[:, fi], loss="huber", f_scale=loss_px,
                            x_scale="jac", method="trf", max_nfev=max_nfev)
    x = x0.copy()
    x[fi] = sol.x
    r = resid(x).reshape(-1, 2)
    e = np.linalg.norm(r, axis=1)
    # standard errors of the lens and rig parameters from the Gauss-Newton covariance (residual-scaled)
    dof = max(1, r.size - len(fi))
    s2 = float(np.sum(r ** 2) / dof)
    std = np.zeros(22)
    try:
        Jf = sol.jac.toarray() if hasattr(sol.jac, "toarray") else sol.jac
        cov = np.linalg.pinv(Jf.T @ Jf) * s2
        lens = fi < 22
        std[fi[lens]] = np.sqrt(np.clip(np.diag(cov)[lens], 0, None))
    except (np.linalg.LinAlgError, MemoryError):
        std = np.full(22, np.nan)

    def cam(k, sd, size):
        return {"width": size[0], "height": size[1], "fx": float(k[0]), "fy": float(k[1]), "cx": float(k[2]),
                "cy": float(k[3]), "dist": [float(v) for v in k[4:8]] + [0.0],
                "dist_order": "OpenCV [k1, k2, p1, p2, k3]",
                "std": {"fx": float(sd[0]), "fy": float(sd[1]), "cx": float(sd[2]), "cy": float(sd[3])},
                "convention": "OpenCV (pixel centres at integer coordinates)"}

    size = (wide["width"], wide["height"])
    Rj = Rotation.from_rotvec(x[16:19]).as_matrix()
    cams = np.array([o[1] for o in obs for _ in range(len(o[2]))])
    return {"wide": cam(x[0:8], std[0:8], size) | {"fit_rms_px": float(np.sqrt(np.mean(e[cams == 0] ** 2)))},
            "tele": cam(x[8:16], std[8:16], size) | {"fit_rms_px": float(np.sqrt(np.mean(e[cams == 1] ** 2)))},
            "R": Rj, "t": x[19:22], "t_std_m": std[19:22].tolist(), "rot_std_deg": float(np.degrees(np.linalg.norm(std[16:19]))),
            "frames": nf, "pairs": sum(1 for a, b in frames if a is not None and b is not None),
            "residual_p95_px": float(np.percentile(e, 95)), "nfev": int(sol.nfev), "status": int(sol.status)}


def triangulate(wide: dict, tele: dict, R, t, pw: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """3-D points (N, 3) in the wide camera's frame, metres, from matched wide / tele pixels and the rig."""
    import cv2
    Kw, dw = K_of(wide)
    Kt, dt = K_of(tele)
    nw = cv2.undistortPoints(pw.reshape(-1, 1, 2).astype(np.float64), Kw, dw).reshape(-1, 2)
    nt = cv2.undistortPoints(pt.reshape(-1, 1, 2).astype(np.float64), Kt, dt).reshape(-1, 2)
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([np.asarray(R, float), np.asarray(t, float).reshape(3, 1)])
    X = cv2.triangulatePoints(P1, P2, nw.T, nt.T)
    return (X[:3] / X[3]).T


def _rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def calibrate(wide_views, tele_views, size, wide_prior: dict | None = None, tele_prior: dict | None = None,
              min_common: int = 8, bootstrap: int = 200, board=None, max_views: int = 40) -> dict:
    """Intrinsics of both halves and the wide-to-tele extrinsics from synchronous charuco views.

    wide_views / tele_views: per accepted pair, the detection (ids, pts) or None. size: (half_w, half_h).
    Returns the result dict; result["ok"] is False with result["why"] when it cannot judge.
    """
    board = board or make_board()

    def spread(items):  # evenly spaced in time: neighbouring frames of a scan add little but cost a lot
        if len(items) <= max_views:
            return items
        return [items[int(i)] for i in np.linspace(0, len(items) - 1, max_views)]

    wv = spread([v for v in wide_views if v is not None])
    tv = spread([v for v in tele_views if v is not None])
    pairs = spread([(a, b) for a, b in zip(wide_views, tele_views)
                    if a is not None and b is not None and len(np.intersect1d(a[0], b[0])) >= min_common])
    res: dict = {"views": {"wide": len(wv), "tele": len(tv), "pairs": len(pairs)}}
    if len(wv) < 4 or len(tv) < 4 or len(pairs) < 3:
        res.update(ok=False, why="too few views: need >= 4 per camera and >= 3 common pairs")
        return res
    import time
    timing = {}
    t0 = time.perf_counter()

    def lap(name):
        nonlocal t0
        timing[name] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        print(f"[calib] {name}: {timing[name]:.1f} s", file=sys.stderr, flush=True)

    mw = _mono(board, wv, size, wide_prior)
    lap(f"wide intrinsics ({len(wv)} views)")
    mt = _mono(board, tv, size, tele_prior)
    lap(f"tele intrinsics ({len(tv)} views)")
    rms, R, T = _stereo(board, pairs, mw["K"], mw["dist"], mt["K"], mt["dist"], size)
    lap(f"extrinsics ({len(pairs)} pairs)")
    pp = _per_pair_extrinsics(board, pairs, mw["K"], mw["dist"], mt["K"], mt["dist"])
    pp_base = np.array([np.linalg.norm(t) for _, t in pp])
    pp_rot = np.array([_rot_deg(Ri @ R.T) for Ri, _ in pp])
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(bootstrap if len(pairs) >= 5 else 0):
        sel = [pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]
        boot.append(np.linalg.norm(_stereo(board, sel, mw["K"], mw["dist"], mt["K"], mt["dist"], size)[2]))
    if boot:
        lap(f"bootstrap ({len(boot)} refits)")
    res["timing_s"] = timing

    def cam(m):
        K, d = m["K"], m["dist"]
        return {"width": size[0], "height": size[1], "fx": float(K[0, 0]), "fy": float(K[1, 1]),
                "cx": float(K[0, 2]), "cy": float(K[1, 2]), "dist": [float(x) for x in d],
                "dist_order": "OpenCV [k1, k2, p1, p2, k3]", "fit_rms_px": m["rms_px"], "std": m["std"],
                "convention": "OpenCV (pixel centres at integer coordinates)"}

    res.update(
        ok=True,
        wide=cam(mw), tele=cam(mt),
        tele_from_wide={"R": R.tolist(), "t_m": T.tolist(), "baseline_mm": 1000 * float(np.linalg.norm(T)),
                        "rotation_deg": _rot_deg(R), "stereo_rms_px": rms},
        magnification=float(mt["K"][0, 0] / mw["K"][0, 0]),
        per_pair={"baseline_mm_median": 1000 * float(np.median(pp_base)),
                  "baseline_mm_iqr": [1000 * float(np.percentile(pp_base, 25)), 1000 * float(np.percentile(pp_base, 75))],
                  "rotation_dev_deg_median": float(np.median(pp_rot))},
        baseline_ci95_mm=[1000 * float(np.percentile(boot, 2.5)), 1000 * float(np.percentile(boot, 97.5))] if boot else None,
    )
    # sanity: the telephoto must magnify; swapped halves or a fallback to the wide crop fail here
    res["checks"] = {"tele_magnifies": res["magnification"] > 1.2}
    if not all(res["checks"].values()):
        res.update(ok=False, why="the right half does not magnify: halves swapped, or the tele fell back to a wide crop")
    return res


# ------------------------------------------------------------------------------------------------------ CLI

def _load(path: str, camera: str):
    from .capture import load_capture
    cap = load_capture(path, camera_id=camera)
    if not cap.frames:
        raise SystemExit(f"{path}: no frames from camera {camera}")
    return cap, [decode_pair_header(f.image[0]) for f in cap.frames]


def _info(a) -> int:
    cap, hdrs = _load(a.mcap, a.camera)
    sel = select_pairs(hdrs, a.max_offset_us)
    h0 = next((h for h in hdrs if h is not None), None)
    offs = np.array(sel.offsets_us) if sel.offsets_us else np.zeros(0)
    out = {"frames": len(hdrs), "with_header": len(hdrs) - sel.no_header, "accepted": len(sel.accepted),
           "stale": sel.stale, "offset_rejected": sel.offset, "seq_gaps": sel.seq_gaps,
           "offset_us": {"median": float(np.median(offs)), "max_abs": float(np.abs(offs).max())} if len(offs) else None,
           "first_header": asdict(h0) if h0 else None}
    if len(offs):
        bad = np.nonzero(np.abs(offs) > a.max_offset_us)[0]
        settle = int(bad[-1]) + 1 if len(bad) else 0
        out["settled_after_frames"] = settle
    print(json.dumps(out, indent=2))
    return 0 if h0 is not None else 1


def _calib(a) -> int:
    cap, hdrs = _load(a.mcap, a.camera)
    sel = select_pairs(hdrs, a.max_offset_us)
    if not sel.accepted:
        print("no synchronous pairs with a valid header", file=sys.stderr)
        return 1
    board = make_board(a.squares, a.square_mm, a.marker_mm, a.dict)
    det = make_detector(board)
    h0 = hdrs[sel.accepted[0]]
    wide_views, tele_views = [], []
    for i in sel.accepted[::a.step]:
        w, t = split_halves(cap.frames[i].image, hdrs[i])
        wide_views.append(detect(det, board, w, a.min_corners))
        tele_views.append(detect(det, board, t, a.min_corners))
    print(f"[calib] detected: wide {sum(v is not None for v in wide_views)}, tele "
          f"{sum(v is not None for v in tele_views)} of {len(wide_views)} pairs", file=sys.stderr, flush=True)

    def prior(p, key, x, y):
        if not p:
            return None
        try:
            cam = json.loads(Path(p).read_text(encoding="utf-8"))["cameras"][key]
        except (KeyError, TypeError) as e:
            raise ValueError(f"profile {p} has no camera {key!r}") from e
        return half_intrinsics(cam, x, y, h0.half_w, h0.half_h)

    res = calibrate(wide_views, tele_views, (h0.half_w, h0.half_h),
                    prior(a.wide_prior, a.wide_key, h0.wide_x, h0.wide_y),
                    prior(a.tele_prior, a.tele_key, h0.tele_x, h0.tele_y), board=board, bootstrap=a.bootstrap)
    res["selection"] = {k: v for k, v in asdict(sel).items() if k not in ("accepted", "offsets_us")}
    res["selection"]["accepted"] = len(sel.accepted)
    res["crop"] = {k: getattr(h0, k) for k in ("wide_w", "wide_h", "tele_w", "tele_h", "wide_x", "wide_y",
                                                "tele_x", "tele_y", "half_w", "half_h")}
    if a.out and res.get("ok"):
        prof = {"name": a.name, "description": "Wide | tele halves of the camera-2 stereo stream, calibrated with "
                "holoscan_core.stereo on synchronous pairs.",
                "provenance": {"capture": Path(a.mcap).name, "board": {"squares": a.squares, "square_mm": a.square_mm,
                               "marker_mm": a.marker_mm, "dict": a.dict}, "views": res["views"],
                               "selection": res["selection"], "crop": res["crop"]},
                "cameras": {"2.wide": res["wide"], "2.tele": res["tele"]},
                "extrinsics": {"2.tele_from_2.wide": res["tele_from_wide"] | {
                    "baseline_ci95_mm": res["baseline_ci95_mm"], "per_pair": res["per_pair"]}}}
        Path(a.out).write_text(json.dumps(prof, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("wide", "tele")} | {
        "wide_fx": res.get("wide", {}).get("fx"), "tele_fx": res.get("tele", {}).get("fx")}, indent=2))
    return 0 if res.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("info", "calib"):
        p = sub.add_parser(name)
        p.add_argument("mcap")
        p.add_argument("--camera", default="2")
        p.add_argument("--max-offset-us", type=float, default=500.0)
    p = sub.choices["calib"]
    p.add_argument("--out", help="write a rig profile with cameras 2.wide, 2.tele and their extrinsics")
    p.add_argument("--name", default="sm-n950f-stereo")
    p.add_argument("--squares", default="10x8")
    p.add_argument("--square-mm", type=float, default=20.0)
    p.add_argument("--marker-mm", type=float, default=14.0)
    p.add_argument("--dict", default="5x5_100", choices=sorted(DICTS))
    p.add_argument("--min-corners", type=int, default=12)
    p.add_argument("--step", type=int, default=1, help="use every n-th accepted pair")
    p.add_argument("--bootstrap", type=int, default=200, help="refits for the baseline interval (0 = none)")
    p.add_argument("--wide-prior", help="profile whose camera --wide-key is the wide camera's full stream")
    p.add_argument("--wide-key", default="0")
    p.add_argument("--tele-prior", help="profile whose camera --tele-key is the tele camera's full stream")
    p.add_argument("--tele-key", default="2")
    a = ap.parse_args(argv)
    return _info(a) if a.cmd == "info" else _calib(a)


if __name__ == "__main__":
    sys.exit(main())
