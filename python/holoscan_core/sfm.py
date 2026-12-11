"""Rolling-shutter structure from motion with gyro rotations.

Each observation (frame i, track j, pixel u,v) is taken at row time t = t_sensor_i + t_d + exposure_i/2 +
skew_i * v/(h-1). Rotations come from the gyro, R(t; b_g); camera positions are per-frame anchors at
mid-readout, interpolated between anchors (first pass) or displaced by accelerometer-integrated motion within the
frame (refinement pass, see interp_weights). Stage 1 solves positions and points linearly ([d]x (X - p(t)) = 0);
stage 2 is a robust bundle adjustment over positions, points, gyro bias b_g and the camera-IMU offset t_d.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .imu import GyroIntegrator
from .tracks import Tracks


@dataclass
class FrameTiming:
    t_sensor_ns: np.ndarray  # (n,)
    exposure_s: np.ndarray
    skew_s: np.ndarray
    height: int

    def anchors(self, gyro: GyroIntegrator, t_d: float) -> np.ndarray:
        return (self.t_sensor_ns - gyro.t0_ns) * 1e-9 + t_d + self.exposure_s / 2 + self.skew_s / 2

    def row_times(self, gyro: GyroIntegrator, frame: np.ndarray, v: np.ndarray, t_d: float) -> np.ndarray:
        return ((self.t_sensor_ns[frame] - gyro.t0_ns) * 1e-9 + t_d + self.exposure_s[frame] / 2
                + self.skew_s[frame] * v / (self.height - 1))


@dataclass
class SfmResult:
    positions: np.ndarray      # (n, 3) camera centres at frame anchors (arbitrary scale)
    points: np.ndarray         # (m, 3)
    b_g: np.ndarray            # extra gyro bias (camera frame), rad/s
    t_d: float                 # camera-IMU offset, s (true start of exposure = t_sensor + t_d)
    tracks: Tracks
    rms_px: float
    inlier_ratio: float
    info: dict = field(default_factory=dict)


INTERP_ORDER = 2  # Lagrange order of the anchor interpolation used by the first BA pass (2 = linear)


def interp_weights(anchor_t: np.ndarray, t: np.ndarray, frame: np.ndarray, order: int = INTERP_ORDER
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Position interpolation p(t) = sum_k w_k p[idx_k]: Lagrange polynomial through `order` consecutive
    anchors around t (windows shift inwards at the ends, so the first/last frames extrapolate).

    No polynomial through 30 Hz anchors follows 6-12 Hz hand tremor between anchors (about 3 samples per
    period: midway gain 0.47 linear, 0.65 cubic). BA then inflates the anchors' high-frequency motion to fit
    the off-anchor rows, which biases the accelerometer scale low. The refinement pass therefore takes the
    intra-frame motion from the accelerometer (`bundle_adjust(..., offset_fn=...)`)."""
    n = len(anchor_t)
    if np.any(np.diff(anchor_t) <= 0):
        raise ValueError("interp_weights needs strictly increasing anchor times (duplicate frame anchors)")
    k = min(order, n)
    ia = np.where(t >= anchor_t[frame], frame, frame - 1)  # left anchor of the bracketing interval
    k0 = np.clip(ia - (k // 2 - 1), 0, n - k)
    idx = k0[:, None] + np.arange(k)[None, :]
    T = anchor_t[idx]
    w = np.ones((len(t), k))
    for j in range(k):
        for i in range(k):
            if i != j:
                w[:, j] *= (t - T[:, i]) / (T[:, j] - T[:, i])
    return idx, w


def interp_pos(P: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.einsum("nk,nkc->nc", w, P[idx])


def bearings(K: np.ndarray, uv: np.ndarray) -> np.ndarray:
    x = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))]
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def triangulate(K, gyro: GyroIntegrator, timing: FrameTiming, tr: Tracks, P: np.ndarray, t_d: float,
                b_g: np.ndarray | None = None, offset_fn=None) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares ray intersection per track for given positions; returns points and per-obs pixel error."""
    t = timing.row_times(gyro, tr.frame, tr.uv[:, 1], t_d)
    R = gyro.rotation_s(t, b_g)
    d = np.einsum("nij,nj->ni", R, bearings(K, tr.uv))
    if offset_fn is not None:
        p = P[tr.frame] + offset_fn(tr.frame, tr.uv[:, 1], t_d)
    else:
        p = interp_pos(P, *interp_weights(timing.anchors(gyro, t_d), t, tr.frame))
    M = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    A = np.zeros((tr.n_tracks, 3, 3))
    b = np.zeros((tr.n_tracks, 3))
    np.add.at(A, tr.track, M)
    np.add.at(b, tr.track, np.einsum("nij,nj->ni", M, p))
    X = np.linalg.solve(A + 1e-12 * np.eye(3), b[..., None])[..., 0]
    pc = np.einsum("nji,nj->ni", R, X[tr.track] - p)
    z = np.where(pc[:, 2] > 1e-9, pc[:, 2], 1e-9)
    uv = np.c_[K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2]]
    err = np.where(pc[:, 2] > 1e-9, np.linalg.norm(uv - tr.uv, axis=1), 1e3)
    return X, err


def _linear_system(d, idx, w, track, n, m):
    """Sparse A for [d]x (X_track - sum_k w_k p_idx_k) = 0 over all 3(n+m) unknowns."""
    D = np.zeros((len(d), 3, 3))  # [d]x
    D[:, 0, 1], D[:, 0, 2], D[:, 1, 0] = -d[:, 2], d[:, 1], d[:, 2]
    D[:, 1, 2], D[:, 2, 0], D[:, 2, 1] = -d[:, 0], -d[:, 1], d[:, 0]
    obs = np.arange(len(d))
    rows, cols, vals = [], [], []
    terms = [(3 * n + 3 * track, np.ones(len(d)))] + [(3 * idx[:, k], -w[:, k]) for k in range(idx.shape[1])]
    for col0, coef in terms:
        for r in range(3):
            for c in range(3):
                rows.append(3 * obs + r)
                cols.append(col0 + c)
                vals.append(coef * D[:, r, c])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(3 * len(d), 3 * (n + m)))


def _solve_positions(A, n: int, m: int):
    """Minimise |A [P; X]| with sum(P) = 0, |P| = 1. Points are eliminated (Schur complement of the
    block-diagonal point block), so the norm constraint acts on positions only and cannot collapse onto a few
    far points. Pinning p_0 = 0 instead would bias the Rayleigh quotient towards shifting all other positions
    away from the origin (a larger |P| for the price of frame 0's rows only)."""
    npos = 3 * n
    N = (A.T @ A).tocsr()
    Npp, Npx = N[:npos, :npos].toarray(), N[:npos, npos:]
    C = N[npos:, npos:].tocoo()
    B = np.zeros((m, 3, 3))
    np.add.at(B, (C.row // 3, C.row % 3, C.col % 3), C.data)
    scale = max(float(np.trace(B, axis1=1, axis2=2).max()), 1e-300)
    Binv = np.linalg.inv(B + 1e-9 * scale * np.eye(3))
    r = (3 * np.arange(m)[:, None, None] + np.arange(3)[None, :, None]).repeat(3, 2)
    c = (3 * np.arange(m)[:, None, None] + np.arange(3)[None, None, :]).repeat(3, 1)
    Bi = sp.csr_matrix((Binv.ravel(), (r.ravel(), c.ravel())), shape=(3 * m, 3 * m))
    S = Npp - (Npx @ Bi @ Npx.T).toarray()
    T = np.tile(np.eye(3), (n, 1)) / np.sqrt(n)  # translation directions: lift them out of the spectrum
    S = 0.5 * (S + S.T) + (np.trace(S) + 1.0) * (T @ T.T)
    ev, V = np.linalg.eigh(S)
    Pv = V[:, 0]
    X = -(Bi @ (Npx.T @ Pv)).reshape(m, 3)
    return ev, Pv, X


def linear_init(K, gyro: GyroIntegrator, timing: FrameTiming, tr: Tracks, t_d0: float = 0.0, iters: int = 5,
                huber_px: float = 1.5, reject_px: float = 8.0):
    """Known-rotation linear SfM (points eliminated, |P| = 1), made robust by IRLS with bounded Huber weights
    on the pixel error of the previous iterate; gross outliers get zero. Depth-normalised weights are NOT used:
    they reward points at infinity and the homogeneous problem collapses. The best iterate is returned."""
    n, m = len(timing.t_sensor_ns), tr.n_tracks
    t = timing.row_times(gyro, tr.frame, tr.uv[:, 1], t_d0)
    d = np.einsum("nij,nj->ni", gyro.rotation_s(t), bearings(K, tr.uv))
    idx, wi = interp_weights(timing.anchors(gyro, t_d0), t, tr.frame)
    A0 = _linear_system(d, idx, wi, tr.track, n, m)
    w = np.ones(len(d))
    best = None
    for it in range(iters):
        ev, Pv, X = _solve_positions(sp.diags(np.repeat(w, 3)) @ A0, n, m)
        P = Pv.reshape(n, 3)
        X, P = X - P[0], P - P[0]  # origin at the first camera
        pt = interp_pos(P, idx, wi)
        depth = np.einsum("ni,ni->n", d, X[tr.track] - pt)
        pos = depth[w > 0]
        med = float(np.median(pos)) if len(pos) else float("nan")
        if not np.isfinite(med) or med == 0.0:
            break  # every observation rejected (or no finite depth): keep the best iterate so far
        if med < 0:
            P, X, depth = -P, -X, -depth
            med = -med
        s = 1.0 / med
        P, X, depth = P * s, X * s, depth * s
        X, err = triangulate(K, gyro, timing, tr, P, t_d0)
        score = float(np.mean(np.minimum(err, reject_px) ** 2))
        info = {"eig_ratio": float(ev[1] / max(ev[0], 1e-300)), "positive_depth": float(np.mean(depth > 0)),
                "median_err_px": float(np.median(err)), "iterations": it + 1}
        if best is None or score < best[0]:
            best = (score, P, X, info)
        hub = np.minimum(1.0, huber_px / np.maximum(err, 1e-9))
        w = np.where((err < reject_px) & (depth > 0), np.sqrt(hub), 0.0)
    if best is None:
        raise ValueError("linear_init: no iterate with a finite positive median depth (all observations rejected)")
    return best[1], best[2], best[3]


# Weak priors (in pixel-noise units) that keep b_g and t_d bounded where the images do not constrain them, e.g.
# t_d under constant attitude, where it shifts anchors and rows together. Phone gyro biases are < 0.05 rad/s and
# camera-IMU offsets tens of ms at most; with thousands of observations the data dominate whenever observable.
PRIOR_BG_RAD_S = 0.1
PRIOR_TD_S = 0.05


class _Problem:
    """Residuals: 2 per observation (pixels), the scale gauge, then priors on b_g (3) and t_d (1)."""
    n_extra = 5

    def __init__(self, K, gyro, timing, tr, scale_ref: float, offset_fn=None, t_d_ref: float = 0.0):
        self.K, self.gyro, self.timing, self.tr = K, gyro, timing, tr
        self.n, self.m = len(timing.t_sensor_ns), tr.n_tracks
        self.scale_ref = scale_ref
        self.pt0, self.nobs = 3 * (self.n - 1), len(tr.frame)  # first point unknown; robust (pixel) observations
        self.nres = 2 * self.nobs + self.n_extra
        # With offset_fn, a row's camera centre is its own frame's anchor plus an IMU-derived displacement
        # (held fixed during the solve); otherwise it is interpolated between anchors.
        self.off = None if offset_fn is None else offset_fn(tr.frame, tr.uv[:, 1], t_d_ref)

    def unpack(self, x):
        n, m = self.n, self.m
        P = np.r_[np.zeros(3), x[:3 * (n - 1)]].reshape(n, 3)
        X = x[3 * (n - 1):3 * (n - 1) + 3 * m].reshape(m, 3)
        return P, X, x[-4:-1], x[-1]

    def _geometry(self, x):
        P, X, bg, td = self.unpack(x)
        tr = self.tr
        t = self.timing.row_times(self.gyro, tr.frame, tr.uv[:, 1], td)
        if self.off is not None:
            idx, w = tr.frame[:, None], np.ones((len(t), 1))
            p = P[tr.frame] + self.off
        else:
            idx, w = interp_weights(self.timing.anchors(self.gyro, td), t, tr.frame)
            p = interp_pos(P, idx, w)
        R = self.gyro.rotation_s(t, bg)
        return np.einsum("nji,nj->ni", R, X[tr.track] - p), R, idx, w

    def project(self, x):
        pc = self._geometry(x)[0]
        z = pc[:, 2]
        u = self.K[0, 0] * pc[:, 0] / z + self.K[0, 2]
        v = self.K[1, 1] * pc[:, 1] / z + self.K[1, 2]
        return np.c_[u, v], z

    def residuals(self, x):
        uv, z = self.project(x)
        r = (uv - self.tr.uv).ravel()
        r = np.where(np.repeat(z, 2) > 1e-6, r, 50.0)
        P, _, bg, td = self.unpack(x)
        gauge = 10.0 * (np.linalg.norm(P[-1]) - self.scale_ref)  # scale gauge: keep |p_last| fixed
        return np.r_[r, gauge, bg / PRIOR_BG_RAD_S, td / PRIOR_TD_S]

    def jacobian(self, x, r0):
        """Sparse Jacobian of `residuals` at x (r0 = residuals(x)): analytic in positions and points, forward
        differences in the four shared parameters (b_g, t_d)."""
        pc, R, idx, w = self._geometry(x)
        n, tr = self.n, self.tr
        nobs = len(tr.frame)
        z = pc[:, 2]
        good = z > 1e-6
        zs = np.where(good, z, 1.0)
        D = np.zeros((nobs, 2, 3))
        D[:, 0, 0] = self.K[0, 0] / zs
        D[:, 0, 2] = -self.K[0, 0] * pc[:, 0] / zs ** 2
        D[:, 1, 1] = self.K[1, 1] / zs
        D[:, 1, 2] = -self.K[1, 1] * pc[:, 1] / zs ** 2
        D[~good] = 0.0
        JX = np.einsum("nab,ncb->nac", D, R)  # d uv / d X = D R^T; d uv / d p = -D R^T
        self.JX = JX                           # reused by viba for the in-frame offset columns
        rr = (2 * np.arange(nobs))[:, None, None] + np.arange(2)[None, :, None]
        cc = np.arange(3)[None, None, :]
        rows = [np.broadcast_to(rr, JX.shape).ravel()]
        cols = [np.broadcast_to(3 * (n - 1) + 3 * tr.track[:, None, None] + cc, JX.shape).ravel()]
        vals = [JX.ravel()]
        for k in range(idx.shape[1]):
            ok = idx[:, k] >= 1  # anchor 0 is the gauge origin
            M = -w[ok, k][:, None, None] * JX[ok]
            rows.append(np.broadcast_to(rr[ok], M.shape).ravel())
            cols.append(np.broadcast_to(3 * (idx[ok, k] - 1)[:, None, None] + cc, M.shape).ravel())
            vals.append(M.ravel())
        nx = len(x)
        for j, h in enumerate((1e-6, 1e-6, 1e-6, 1e-5)):
            xp = x.copy()
            xp[nx - 4 + j] += h
            col = (self.residuals(xp)[:2 * nobs] - r0[:2 * nobs]) / h
            rows.append(np.arange(2 * nobs))
            cols.append(np.full(2 * nobs, nx - 4 + j))
            vals.append(col)
        P = self.unpack(x)[0]
        rows.append(np.full(3, 2 * nobs))
        cols.append(3 * (n - 2) + np.arange(3))
        vals.append(10.0 * P[-1] / max(np.linalg.norm(P[-1]), 1e-12))
        rows.append(2 * nobs + 1 + np.arange(4))
        cols.append(nx - 4 + np.arange(4))
        vals.append(1.0 / np.array([PRIOR_BG_RAD_S] * 3 + [PRIOR_TD_S]))
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.nres, nx))


def _robust(r: np.ndarray, k: float, nobs: int):
    """Huber on each observation's 2-D pixel error (the first 2 nobs residuals); the rest (gauge, inertial and
    prior rows) are plain least squares. Returns the cost and the square-root IRLS row weights."""
    e = np.linalg.norm(r[:2 * nobs].reshape(-1, 2), axis=1)
    rest = r[2 * nobs:]
    cost = float(np.sum(np.where(e <= k, 0.5 * e * e, k * (e - 0.5 * k))) + 0.5 * rest @ rest)
    sw = np.sqrt(np.minimum(1.0, k / np.maximum(e, 1e-12)))
    return cost, np.r_[np.repeat(sw, 2), np.ones(len(rest))]


class _Schur:
    """Normal equations J^T J dx = -J^T r with the 3x3 point blocks eliminated; the camera-side system (all
    unknowns except the points) is dense."""

    def __init__(self, J, r, pt0: int, m: int):
        nx = J.shape[1]
        self.ix = np.arange(pt0, pt0 + 3 * m)
        self.ia = np.setdiff1d(np.arange(nx), self.ix)
        N = (J.T @ J).tocsr()
        self.g = J.T @ r
        self.A = N[self.ia][:, self.ia].toarray()
        self.B = N[self.ia][:, self.ix].tocsr()
        Cd = N[self.ix][:, self.ix]
        k = 3 * np.arange(m)
        self.blk = np.stack([Cd[k + a][:, k + b].diagonal() for a in range(3) for b in range(3)],
                            axis=1).reshape(m, 3, 3)
        self.nx = nx

    def reduced(self, lam: float):
        Ad = self.A + lam * np.diag(np.maximum(np.diag(self.A), 1e-9))
        if len(self.blk) == 0:
            Cinv = sp.csr_matrix((0, 0))
            BC = self.B @ Cinv
            return Ad, BC, Cinv
        dc = np.maximum(np.einsum("nii->ni", self.blk), 1e-9)
        Ci = np.linalg.inv(self.blk + (lam * dc + 1e-12 * dc.max())[:, :, None] * np.eye(3)[None])
        Cinv = sp.block_diag(list(Ci), format="csr")
        BC = self.B @ Cinv
        return Ad - (BC @ self.B.T).toarray(), BC, Cinv

    def step(self, lam: float) -> np.ndarray:
        S, BC, Cinv = self.reduced(lam)
        dxa = np.linalg.solve(S, -(self.g[self.ia] - BC @ self.g[self.ix]))
        dx = np.zeros(self.nx)
        dx[self.ia] = dxa
        dx[self.ix] = -(Cinv @ (self.g[self.ix] + self.B.T @ dxa))
        return dx


def _lm(prob, x: np.ndarray, huber_px: float, max_iter: int, rtol: float = 1e-7):
    """Levenberg-Marquardt with IRLS Huber weights for a problem exposing residuals(x), jacobian(x, r), pt0, m
    and nobs; the points are eliminated (`_Schur`), so each step is one dense camera-side solve."""
    r = prob.residuals(x)
    cost, sw = _robust(r, huber_px, prob.nobs)
    lam, it = 1e-4, 0
    for it in range(max_iter):
        sch = _Schur(sp.diags(sw) @ prob.jacobian(x, r), sw * r, prob.pt0, prob.m)
        while True:
            dx = sch.step(lam)
            r_new = prob.residuals(x + dx)
            cost_new, sw_new = _robust(r_new, huber_px, prob.nobs)
            if cost_new < cost:
                break
            lam *= 4.0
            if lam > 1e8:
                return x, {"iterations": it + 1, "cost": cost, "lambda": lam}
        x, r, sw = x + dx, r_new, sw_new
        done = cost - cost_new < rtol * cost
        cost, lam = cost_new, max(lam / 3.0, 1e-9)
        if done:
            break
    return x, {"iterations": it + 1, "cost": cost, "lambda": lam}


# Outlier passes between BA solves: thresholds in units of the robust per-axis pixel sigma (median 2-D error /
# 1.1774, the Rayleigh median), and the largest fraction of a track's observations that may exceed it before the
# whole track is dropped.
REJECT_K = (4.0, 3.0, 3.0)
TRACK_OUTLIER_FRAC = 0.1


def bundle_adjust(K, gyro, timing, tr: Tracks, P0, X0, t_d0=0.0, max_nfev=60, huber_px=1.5, outlier_px=4.0,
                  reject_k=REJECT_K, track_frac=TRACK_OUTLIER_FRAC, b_g0=None, offset_fn=None) -> SfmResult:
    """Solve, then for each k in `reject_k`: drop observations whose 2-D error exceeds k robust sigmas and every
    track with more than `track_frac` of its observations over that line, and solve again from the current
    estimate. Dropping whole tracks matters: features on occluding contours and T-junctions slide over the surface
    as the view changes, so no fixed point explains them. Per-observation rejection removes only their worst
    observations, and the rest of such a track still pulls the solution, mainly the gyro bias: rotation and
    translation trade off in an orbit (on the twin, 2.4 % of the tracks moved b_g by 0.014 rad/s, 1.4 deg of yaw
    drift over 6 s). `outlier_px` only sets the reported inlier ratio and RMS.

    offset_fn(frame, row, t_d) -> (N, 3) displacement of each observation's camera centre from its frame anchor
    (visual units), e.g. from the accelerometer (`scale.IntraFrameMotion`); None interpolates."""
    bg0 = np.zeros(3) if b_g0 is None else np.asarray(b_g0, dtype=np.float64)
    x = np.r_[P0[1:].ravel(), X0.ravel(), bg0, t_d0]
    scale_ref = float(np.linalg.norm(P0[-1]))
    info = {}
    for rnd in range(len(reject_k) + 1):
        prob = _Problem(K, gyro, timing, tr, scale_ref, offset_fn, float(x[-1]))
        x, lm = _lm(prob, x, huber_px, max_nfev)
        uv, z = prob.project(x)
        err = np.linalg.norm(uv - tr.uv, axis=1)
        inl = (err < outlier_px) & (z > 0)
        info[f"round{rnd}"] = {**lm, "inliers": float(inl.mean()), "tracks": int(tr.n_tracks)}
        if rnd == len(reject_k):
            break
        sigma = float(np.median(err[z > 0])) / 1.1774 if np.any(z > 0) else outlier_px
        bad = (err >= reject_k[rnd] * sigma) | (z <= 0)
        n_obs = np.bincount(tr.track, minlength=tr.n_tracks)
        frac = np.bincount(tr.track, bad.astype(np.float64), tr.n_tracks) / np.maximum(n_obs, 1)
        P, X, bg, td = prob.unpack(x)
        tr_in = Tracks(tr.frame[~bad], tr.track[~bad], tr.uv[~bad], tr.n_tracks)
        keep = (frac <= track_frac) & (tr_in.lengths() >= 3)
        info[f"round{rnd}"].update(sigma_px=sigma, threshold_px=reject_k[rnd] * sigma,
                                   tracks_dropped=int(tr.n_tracks - keep.sum()))
        tr = tr_in.keep(keep)
        if tr.n_tracks == 0 or len(tr.frame) == 0:
            raise ValueError("bundle_adjust: no inlier observations survive (all tracks rejected)")
        x = np.r_[P[1:].ravel(), X[keep].ravel(), bg, td]
    P, X, bg, td = prob.unpack(x)
    info["intra_frame"] = "imu" if offset_fn is not None else f"lagrange{INTERP_ORDER}"
    if not inl.any():
        raise ValueError("bundle_adjust: no inlier observations survive (all tracks rejected)")
    rms = float(np.sqrt(np.mean(err[inl] ** 2)))
    if not np.isfinite(rms):
        raise ValueError("bundle_adjust: non-finite final RMS")
    return SfmResult(P, X, bg, float(td), tr, rms, float(inl.mean()), info)


def position_covariance(K, gyro: GyroIntegrator, timing: FrameTiming, sfm: SfmResult, outlier_px: float = 4.0,
                        dense_max: int = 1000, offset_fn=None) -> np.ndarray:
    """Per-anchor 3x3 covariance of the BA camera positions (visual units), with points, rotations and t_d held
    at the solution and pixel noise = the inlier RMS. It ignores point uncertainty, which is shared between
    neighbouring frames and therefore mostly low-frequency; the scale estimator needs the frame-to-frame part.
    Marginals come from the full banded information matrix (anchors are coupled by the interpolation) when
    n <= dense_max, else from its diagonal blocks."""
    tr, n = sfm.tracks, len(sfm.positions)
    t = timing.row_times(gyro, tr.frame, tr.uv[:, 1], sfm.t_d)
    R = gyro.rotation_s(t, sfm.b_g)
    if offset_fn is not None:
        idx, w = tr.frame[:, None], np.ones((len(t), 1))
        p = sfm.positions[tr.frame] + offset_fn(tr.frame, tr.uv[:, 1], sfm.t_d)
    else:
        idx, w = interp_weights(timing.anchors(gyro, sfm.t_d), t, tr.frame)
        p = interp_pos(sfm.positions, idx, w)
    pc = np.einsum("nji,nj->ni", R, sfm.points[tr.track] - p)
    z = pc[:, 2]
    uv = np.c_[K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2]]
    ok = (z > 1e-9) & (np.linalg.norm(uv - tr.uv, axis=1) < outlier_px)
    D = np.zeros((len(z), 2, 3))
    D[:, 0, 0] = K[0, 0] / z
    D[:, 0, 2] = -K[0, 0] * pc[:, 0] / z ** 2
    D[:, 1, 1] = K[1, 1] / z
    D[:, 1, 2] = -K[1, 1] * pc[:, 1] / z ** 2
    J = -np.einsum("nab,ncb->nac", D, R)[ok]               # d uv / d p(t) = -D R^T
    JtJ = np.einsum("nai,naj->nij", J, J) / sfm.rms_px ** 2
    idx, w = idx[ok], w[ok]
    k = idx.shape[1]
    if n <= dense_max:
        info = np.zeros((n, n, 3, 3))
        for a in range(k):
            for b in range(k):
                np.add.at(info, (idx[:, a], idx[:, b]), (w[:, a] * w[:, b])[:, None, None] * JtJ)
        info = info.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        cov = np.linalg.pinv(info, hermitian=True).reshape(n, 3, n, 3)
        return cov[np.arange(n), :, np.arange(n), :]
    info = np.zeros((n, 3, 3))
    for a in range(k):
        np.add.at(info, idx[:, a], (w[:, a] ** 2)[:, None, None] * JtJ)
    return np.linalg.pinv(info, hermitian=True)
