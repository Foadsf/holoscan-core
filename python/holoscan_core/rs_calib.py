"""Rolling-shutter readout and camera-gyro time offset from a scan of a ChArUco board, measured with the gyro.

    python -m holoscan_core.rs_calib scan.mcap --profile profiles/sm-n950f-stereo.json --camera 2

A frame's row v is read at t_sensor + t_d + exposure/2 + r v / (H - 1): r is the readout time of the H rows. While the
phone turns, each row sees the board from a slightly different attitude, and the gyro says by how much. The board's
corners are known 3-D points, so the shear they show in moving frames measures r.

Model (one global fit): unknowns are r, t_d, an extra gyro bias b_g (3) and the board's orientation in the gyro
world (3). Each frame's camera centre at mid-readout is solved inside every evaluation (Gauss-Newton, vectorised),
and it moves within the frame at the velocity of the neighbouring frames' centres (finite differences, refreshed
once). A free per-frame velocity would not do: in front of a plane, a translation along the rows mimics a rotation,
so r would be unobservable. Corners are compared as undistorted pixels (the profile's lens model).

Reported: r and t_d with formal standard errors and the spread between fits on even and odd frames (the honest
uncertainty), the corner RMS at the fit and with r held at the profile's value.

For the wide | tele stereo stream the left (wide) half is used, with the profile's "2.wide" lens.

Observability, measured: the signal is the rotation during the readout, w r f (at 0.3 rad/s, 32 ms and f 1137 px:
11 px of shear), against what translation along the rows can mimic in front of a plane. The hand-held ChArUco
calibration scans (stcal4, stcal5) turn at a median 0.05-0.09 rad/s, which is 2-3 px, and do NOT pin it: their
fits gave 31-36 ms (stcal4: full / even / odd frames) and 20-33 ms (stcal5), with the corner RMS identical at 33.2 and
32.0 ms; the gyro gain wandered between them (camera x 0.946 against 1.025). Record for it instead: the board (or any
textured scene) at 0.5-1 m, the phone held in place and turned briskly about its own axes (pan and tilt at
0.5-1 rad/s, a few seconds each way), so that rotation dominates; check the even / odd agreement before using r.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geom import so3_exp, so3_log
from .imu import GyroIntegrator


@dataclass
class BoardFrame:
    t_ns: int                 # frame timestamp (first row, before t_d)
    exposure_s: float
    ids: np.ndarray           # (N,) board corner ids
    xy: np.ndarray            # (N, 2) undistorted normalised image coordinates
    rows: np.ndarray          # (N,) pixel row of each corner (distorted image)
    R_cb: np.ndarray          # board -> camera rotation from a global-shutter PnP (initialisation)
    C_b: np.ndarray           # camera centre in the board frame from that PnP


@dataclass
class ReadoutFit:
    r_s: float
    t_d_s: float
    b_g: np.ndarray
    w_wb: np.ndarray
    rms_px: float
    sigma_r_s: float
    sigma_td_s: float
    n_frames: int
    n_corners: int
    gain: np.ndarray = field(default_factory=lambda: np.ones(3))
    sigma_gain: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    centres: np.ndarray = field(repr=False, default=None)


class Gyro:
    """Camera-frame gyro samples with a bias and a per-axis gain applied: w = k * (w_raw - b). The integrator is
    rebuilt when (b, k) change and reused otherwise."""

    def __init__(self, t_ns: np.ndarray, w_raw: np.ndarray):
        self.t_ns, self.w = np.asarray(t_ns, np.int64), np.asarray(w_raw, float)
        self.t0_ns = int(self.t_ns[0])
        self._key, self._g = None, None

    def trimmed(self, t0_ns: int, t1_ns: int) -> Gyro:
        m = (self.t_ns >= t0_ns) & (self.t_ns <= t1_ns)
        return Gyro(self.t_ns[m], self.w[m])

    def rotation_s(self, t_s: np.ndarray, b: np.ndarray, k: np.ndarray) -> np.ndarray:
        key = (*np.round(b, 12), *np.round(k, 12))
        if key != self._key:
            self._g, self._key = GyroIntegrator(self.t_ns, (self.w - b) * k), key
        return self._g.rotation_s(t_s)


class _Problem:
    def __init__(self, frames: list[BoardFrame], board_xyz: np.ndarray, gyro: Gyro, height: int,
                 f_px: float, max_gap_s: float = 0.07):
        self.frames, self.gyro, self.H, self.f = frames, gyro, height, f_px
        self.F = len(frames)
        self.cnt = np.array([len(fr.ids) for fr in frames])
        self.start = np.concatenate([[0], np.cumsum(self.cnt)[:-1]])
        self.fidx = np.repeat(np.arange(self.F), self.cnt)
        self.X = np.concatenate([board_xyz[fr.ids] for fr in frames])
        self.xy = np.concatenate([fr.xy for fr in frames])
        self.vrel = np.concatenate([fr.rows / (height - 1) for fr in frames])
        self.base = np.array([(fr.t_ns - gyro.t0_ns) * 1e-9 + fr.exposure_s / 2 for fr in frames])
        self.C0 = np.array([fr.C_b for fr in frames])
        self.max_gap = max_gap_s
        self.vel = np.zeros((self.F, 3))
        self.set_velocities(self.C0, td=0.0, r=0.0)

    def set_velocities(self, C: np.ndarray, td: float, r: float) -> None:
        tm = self.base + td + r / 2
        v = np.zeros((self.F, 3))
        for i in range(self.F):
            a = i - 1 if i > 0 and tm[i] - tm[i - 1] < self.max_gap else i
            b = i + 1 if i + 1 < self.F and tm[i + 1] - tm[i] < self.max_gap else i
            if b != a:
                v[i] = (C[b] - C[a]) / (tm[b] - tm[a])
        self.vel = v

    def residuals(self, p: np.ndarray, want_centres: bool = False):
        td, r, bg, w, k = p[0], p[1], p[2:5], p[5:8], p[8:11]
        R_wb = so3_exp(w)
        t = self.base[self.fidx] + td + r * self.vrel
        dt = (self.vrel - 0.5) * r                              # row time - mid-readout time
        R_bc = R_wb.T @ self.gyro.rotation_s(t, bg, k)         # camera -> board at each corner's row time
        Rt = np.swapaxes(R_bc, 1, 2)
        C = self.C0.copy()
        for _ in range(6):                                     # Gauss-Newton on every frame's centre at once
            c = C[self.fidx] + self.vel[self.fidx] * dt[:, None]
            xc = np.einsum("nij,nj->ni", Rt, self.X - c)
            z = np.maximum(xc[:, 2], 1e-3)  # a trial step can put corners behind the camera
            e = self.f * (xc[:, :2] / z[:, None] - self.xy)
            Jp = np.zeros((len(z), 2, 3))
            Jp[:, 0, 0] = Jp[:, 1, 1] = self.f / z
            Jp[:, 0, 2] = -self.f * xc[:, 0] / z ** 2
            Jp[:, 1, 2] = -self.f * xc[:, 1] / z ** 2
            J = -Jp @ Rt                                       # d e / d C
            JtJ = np.add.reduceat(np.einsum("nki,nkj->nij", J, J), self.start, axis=0)
            Jte = np.add.reduceat(np.einsum("nki,nk->ni", J, e), self.start, axis=0)
            bad = ~(np.all(np.isfinite(JtJ), axis=(1, 2)) & np.all(np.isfinite(Jte), axis=1))
            JtJ[bad], Jte[bad] = np.eye(3), 0.0
            lam = 1e-9 * np.trace(JtJ, axis1=1, axis2=2) + 1e-6
            C = C - (np.linalg.pinv(JtJ + lam[:, None, None] * np.eye(3)) @ Jte[..., None])[..., 0]
        c = C[self.fidx] + self.vel[self.fidx] * dt[:, None]
        xc = np.einsum("nij,nj->ni", Rt, self.X - c)
        e = self.f * (xc[:, :2] / np.maximum(xc[:, 2:3], 1e-3) - self.xy)
        e = np.where(np.isfinite(e), e, 1e3)
        return (e.ravel(), C) if want_centres else e.ravel()


def initial_board_rotation(frames: list[BoardFrame], gyro: Gyro, td: float, r: float, b: np.ndarray,
                           k: np.ndarray) -> np.ndarray:
    """Chordal mean of R_wb = R_wc(t_mid) R_cb over the frames."""
    t = np.array([(fr.t_ns - gyro.t0_ns) * 1e-9 + fr.exposure_s / 2 + td + r / 2 for fr in frames])
    M = np.einsum("nij,njk->ik", gyro.rotation_s(t, b, k), np.array([fr.R_cb for fr in frames]))
    U, _, Vt = np.linalg.svd(M)
    return so3_log(U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt)


def fit_readout(frames: list[BoardFrame], board_xyz: np.ndarray, gyro: Gyro, height: int, f_px: float,
                r0: float = 0.03, td0: float = 0.0, fix_r: float | None = None, fit_gain: bool = True,
                b0: np.ndarray | None = None, loss_px: float = 1.0, verbose: bool = False) -> ReadoutFit:
    """Fit r, t_d, the gyro bias b, the board orientation and (fit_gain) a per-axis gyro gain k, w = k (w_raw - b).

    The gain matters: the readout is measured as (observed shear) / (gyro rotation during the readout), so a gyro
    reading 5 % high gives a readout 5 % short. The board's own rotation over many frames fixes the gain.
    """
    from scipy.optimize import least_squares

    gyro = gyro.trimmed(frames[0].t_ns - 1_000_000_000, frames[-1].t_ns + 1_000_000_000)
    prob = _Problem(frames, board_xyz, gyro, height, f_px)
    # attitude first: t_d, b, k and the board orientation from the PnP rotations alone (r only shifts mid-readout)
    t_mid = np.array([(fr.t_ns - gyro.t0_ns) * 1e-9 + fr.exposure_s / 2 for fr in frames])
    R_cb = np.array([fr.R_cb for fr in frames])
    r_init = r0 if fix_r is None else fix_r
    b_init = np.zeros(3) if b0 is None else np.asarray(b0, float)
    nq = 10 if fit_gain else 7

    def rot_res(q):
        k = q[7:10] if fit_gain else np.ones(3)
        # predicted camera->board R_wb^T R_wc against the measured R_cb^T: R_cb R_wb^T R_wc = I
        R = R_cb @ so3_exp(q[4:7]).T @ gyro.rotation_s(t_mid + q[0] + r_init / 2, q[1:4], k)
        return so3_log(R).ravel()

    q0 = np.concatenate([[td0], b_init, initial_board_rotation(frames, gyro, td0, r_init, b_init, np.ones(3)),
                         np.ones(3)])[:nq]
    q = least_squares(rot_res, q0, loss="soft_l1", f_scale=0.005, diff_step=1e-4).x
    p = np.concatenate([[q[0], r_init], q[1:4], q[4:7], q[7:10] if fit_gain else np.ones(3)])
    if verbose:
        print(f"  attitude: t_d {1e3 * p[0]:.2f} ms, b {np.round(p[2:5], 4)}, gain {np.round(p[8:11], 4)}",
              file=sys.stderr, flush=True)
    free = np.ones(11, bool)
    if fix_r is not None:
        free[1] = False
    if not fit_gain:
        free[8:11] = False

    def fun(pf):
        pp = p.copy()
        pp[free] = pf
        return prob.residuals(pp)

    # finite-difference steps of 1e-4 (0.1 ms, 0.1 mrad/s, 0.1 mrad): the inner Gauss-Newton leaves tiny wiggles
    # that make 1e-6 steps noisy and the solver crawl (thousands of evaluations on a real scan)
    kw = {"loss": "soft_l1", "f_scale": loss_px, "diff_step": 1e-4, "x_scale": "jac", "ftol": 1e-6, "xtol": 1e-6,
          "max_nfev": 80}
    for k in range(3):  # velocities from the fitted centres, then refit
        sol = least_squares(fun, p[free], **kw)
        p[free] = sol.x
        e, C = prob.residuals(p, want_centres=True)
        if verbose:
            print(f"  round {k}: r {1e3 * p[1]:.2f} ms, t_d {1e3 * p[0]:.2f} ms, gain {np.round(p[8:11], 4)}, "
                  f"{sol.nfev} evaluations", file=sys.stderr, flush=True)
        if k < 2:
            prob.set_velocities(C, p[0], p[1])
    e, C = prob.residuals(p, want_centres=True)
    en = np.hypot(e[0::2], e[1::2])
    # formal covariance (Gauss-Newton, residual variance from the robust inliers)
    J = sol.jac
    s2 = float(np.mean(en[en < 3 * loss_px] ** 2)) / 2
    try:
        cov = np.linalg.inv(J.T @ J) * s2
    except np.linalg.LinAlgError:
        cov = np.full((J.shape[1], J.shape[1]), np.nan)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    sig = np.full(11, np.nan)
    sig[free] = sd
    return ReadoutFit(r_s=float(p[1]), t_d_s=float(p[0]), b_g=p[2:5].copy(), w_wb=p[5:8].copy(),
                      rms_px=float(np.sqrt(np.mean(en ** 2))), sigma_r_s=float(sig[1]), sigma_td_s=float(sig[0]),
                      n_frames=len(frames), n_corners=int(prob.cnt.sum()), gain=p[8:11].copy(),
                      sigma_gain=sig[8:11].copy(), centres=C)


# ------------------------------------------------------------------------------------------ frames cache
def save_frames_cache(path: Path, frames: list[BoardFrame]) -> None:
    """Board frames as .npz (plain arrays only). Pickle is never used for this cache: a cache file is data, and
    unpickling one would execute arbitrary code from whoever supplied the file."""
    data: dict[str, np.ndarray] = {"n_frames": np.array([len(frames)])}
    for i, fr in enumerate(frames):
        data[f"{i}_t_ns"] = np.array([fr.t_ns], dtype=np.int64)
        data[f"{i}_exposure_s"] = np.array([fr.exposure_s], dtype=np.float64)
        data[f"{i}_ids"] = np.asarray(fr.ids, dtype=np.int64)
        data[f"{i}_xy"] = np.asarray(fr.xy, dtype=np.float64)
        data[f"{i}_rows"] = np.asarray(fr.rows, dtype=np.float64)
        data[f"{i}_R_cb"] = np.asarray(fr.R_cb, dtype=np.float64)
        data[f"{i}_C_b"] = np.asarray(fr.C_b, dtype=np.float64)
    with open(path, "wb") as f:  # through a handle so np.savez does not append ".npz" to the given name
        np.savez(f, **data)


def load_frames_cache(path: Path) -> list[BoardFrame]:
    """Read a cache written by save_frames_cache. Anything that is not an .npz file — including the old pickle
    caches — is refused, never unpickled."""
    import zipfile
    with open(path, "rb") as f:
        if f.read(4) != b"PK\x03\x04":
            raise ValueError(f"{path}: not an .npz frames cache (old pickle caches are refused: re-run detection)")
    try:
        with np.load(path, allow_pickle=False) as z:
            n = int(z["n_frames"][0])
            if n < 0:
                raise ValueError(f"negative n_frames {n}")
            return [BoardFrame(int(z[f"{i}_t_ns"][0]), float(z[f"{i}_exposure_s"][0]), z[f"{i}_ids"].copy(),
                               z[f"{i}_xy"].copy(), z[f"{i}_rows"].copy(), z[f"{i}_R_cb"].copy(), z[f"{i}_C_b"].copy())
                    for i in range(n)]
    except (KeyError, IndexError, ValueError, zipfile.BadZipFile, EOFError, OSError) as e:
        raise ValueError(f"{path}: malformed frames cache ({e})") from e


# ---------------------------------------------------------------------------------------------------------- CLI
def board_frames_from_capture(cap, K: np.ndarray, dist: np.ndarray, board, det, min_corners: int = 12,
                              max_pnp_px: float = 3.0, every: int = 1) -> list[BoardFrame]:
    import cv2

    from .stereo import detect
    obj_all = board.getChessboardCorners().astype(np.float64)
    out = []
    for fr in cap.frames[::every]:
        d = detect(det, board, fr.image, min_corners)
        if d is None:
            continue
        ids, uv = d
        obj = obj_all[ids]
        ok, rv, tv = cv2.solvePnP(obj, uv, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        ok, rv, tv = cv2.solvePnP(obj, uv, K, dist, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        if not ok or float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - uv) ** 2, 1)))) > max_pnp_px:
            continue
        R, _ = cv2.Rodrigues(rv)
        xy = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        out.append(BoardFrame(int(fr.header.t_sensor_ns), fr.header.exposure_ns * 1e-9, ids, xy, uv[:, 1].copy(),
                              R, (-R.T @ tv).ravel()))
    return out


def main(argv: list[str] | None = None) -> int:
    from .capture import load_capture
    from .charuco_truth import crop_intrinsics
    from .geom import camera_rotation
    from .pipeline import imu_in_camera
    from .stereo import decode_pair_header, make_board, make_detector, split_halves

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mcap")
    ap.add_argument("--profile", type=Path, required=True, help="lens model (and readout prior) of the camera")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--squares", default="10x8")
    ap.add_argument("--square-mm", type=float, default=20.0)
    ap.add_argument("--marker-mm", type=float, default=14.0)
    ap.add_argument("--dict", default="5x5_100")
    ap.add_argument("--every", type=int, default=1, help="use every N-th frame (consecutive frames give velocities)")
    ap.add_argument("--frames-cache", type=Path, help="npz cache of the detected board frames (written if missing)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    profile = json.loads(a.profile.read_text(encoding="utf-8"))
    cap = load_capture(a.mcap, camera_id=a.camera)
    if not cap.frames:
        print(f"{a.mcap}: no frames from camera {a.camera}", file=sys.stderr)
        return 2
    key = a.camera
    if decode_pair_header(cap.frames[0].image[0]) is not None:
        key = "2.wide"
        for f in cap.frames:
            h = decode_pair_header(f.image[0])
            f.image = split_halves(f.image, h)[0] if h is not None else f.image[:, : f.image.shape[1] // 2]
            if h is not None:
                f.image = f.image.copy()
                f.image[0] = f.image[1]  # the header row
    H, W = cap.frames[0].image.shape[:2]
    cam = profile["cameras"][key]
    K, dist = crop_intrinsics(cam, W, H)
    r_prior = float(cam.get("rolling_shutter_ms") or 0.0) * 1e-3
    R_dc = camera_rotation(cap.device, a.camera, profile)
    tg, wg, _, _ = imu_in_camera(cap, R_dc)
    gyro = Gyro(tg, wg)
    board = make_board(a.squares, a.square_mm, a.marker_mm, a.dict)
    if a.frames_cache and a.frames_cache.exists():
        frames = load_frames_cache(a.frames_cache)
    else:
        frames = board_frames_from_capture(cap, K, dist, board, make_detector(board), every=a.every)
        if a.frames_cache:
            save_frames_cache(a.frames_cache, frames)
    if len(frames) < 20:
        print(f"only {len(frames)} frames with the board", file=sys.stderr)
        return 1
    obj = board.getChessboardCorners().astype(np.float64)
    f_px = 0.5 * (K[0, 0] + K[1, 1])
    print(f"{len(frames)} board frames; fitting", file=sys.stderr, flush=True)
    fit = fit_readout(frames, obj, gyro, H, f_px, r0=r_prior or 0.03, verbose=True)
    print("even / odd frames", file=sys.stderr, flush=True)
    halves = [fit_readout(frames[k::2], obj, gyro, H, f_px, r0=fit.r_s, td0=fit.t_d_s, b0=fit.b_g, verbose=True)
              for k in (0, 1)]
    print("readout held at the profile's value", file=sys.stderr, flush=True)
    held = (fit_readout(frames, obj, gyro, H, f_px, td0=fit.t_d_s, fix_r=r_prior, b0=fit.b_g, verbose=True)
            if r_prior > 0 else None)
    print("gyro gain held at 1", file=sys.stderr, flush=True)
    nogain = fit_readout(frames, obj, gyro, H, f_px, r0=fit.r_s, td0=fit.t_d_s, b0=fit.b_g, fit_gain=False,
                         verbose=True)
    # rotation rate over each frame's readout, for the record
    rate = []
    for fr in frames:
        t0 = (fr.t_ns - gyro.t0_ns) * 1e-9 + fit.t_d_s
        R = gyro.rotation_s(np.array([t0, t0 + max(fit.r_s, 1e-3)]), fit.b_g, fit.gain)
        rate.append(np.linalg.norm(so3_log(R[0].T @ R[1])) / max(fit.r_s, 1e-3))
    out = {
        "camera": key,
        "frames": fit.n_frames,
        "corners": fit.n_corners,
        "readout_ms": 1e3 * fit.r_s,
        "readout_sigma_ms": 1e3 * fit.sigma_r_s,
        "readout_even_odd_ms": [1e3 * h.r_s for h in halves],
        "t_d_ms": 1e3 * fit.t_d_s,
        "t_d_sigma_ms": 1e3 * fit.sigma_td_s,
        "t_d_even_odd_ms": [1e3 * h.t_d_s for h in halves],
        "gyro_bias_rad_s": fit.b_g.tolist(),
        "gyro_gain": fit.gain.tolist(),
        "gyro_gain_sigma": fit.sigma_gain.tolist(),
        "gyro_gain_even_odd": [h.gain.tolist() for h in halves],
        "readout_ms_gain_held_1": 1e3 * nogain.r_s,
        "rms_px_gain_held_1": nogain.rms_px,
        "rms_px": fit.rms_px,
        "prior_readout_ms": 1e3 * r_prior,
        "rms_px_at_prior": held.rms_px if held else None,
        "t_d_ms_at_prior": 1e3 * held.t_d_s if held else None,
        "rate_rad_s_median": float(np.median(rate)),
        "rate_rad_s_p90": float(np.percentile(rate, 90)),
    }
    if a.json:
        print(json.dumps(out))
    else:
        print(f"{out['frames']} board frames, {out['corners']} corners, |w| median {out['rate_rad_s_median']:.3f} "
              f"rad/s (p90 {out['rate_rad_s_p90']:.3f})")
        print(f"readout {out['readout_ms']:.2f} ms (formal +- {out['readout_sigma_ms']:.2f}; even/odd frames "
              f"{out['readout_even_odd_ms'][0]:.2f} / {out['readout_even_odd_ms'][1]:.2f})")
        print(f"t_d {out['t_d_ms']:.2f} ms (formal +- {out['t_d_sigma_ms']:.2f}; even/odd "
              f"{out['t_d_even_odd_ms'][0]:.2f} / {out['t_d_even_odd_ms'][1]:.2f})")
        msg = f"corner rms {out['rms_px']:.3f} px"
        if held:
            msg += f"; with the profile's {out['prior_readout_ms']:.1f} ms: {out['rms_px_at_prior']:.3f} px " \
                   f"(t_d {out['t_d_ms_at_prior']:.2f} ms)"
        print(msg)
        g, eo = out["gyro_gain"], out["gyro_gain_even_odd"]
        print(f"gyro gain (camera x, y, z) {g[0]:.4f} {g[1]:.4f} {g[2]:.4f}; even {eo[0][0]:.4f} {eo[0][1]:.4f} "
              f"{eo[0][2]:.4f}, odd {eo[1][0]:.4f} {eo[1][1]:.4f} {eo[1][2]:.4f}")
        print(f"with the gain held at 1: readout {out['readout_ms_gain_held_1']:.2f} ms, corner rms "
              f"{out['rms_px_gain_held_1']:.3f} px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
