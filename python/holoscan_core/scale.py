"""Metric scale, gravity and accelerometer bias from visual positions and accelerometer preintegration.

The visual positions P_i (world = first camera frame, arbitrary scale) are treated as noisy measurements of a
free metric trajectory x_i, not as exact regressors:

    W_i (s P_i - x_i) / s = e_vis                           (visual position noise, covariance C_i from BA)
    x_b - x_a - v_a dt - 0.5 g dt^2 - alpha + A b_a = e_p    (accelerometer, sigma_p ~ dt^1.5)
    v_b - v_a - g dt - beta + B b_a = e_v                   (accelerometer, sigma_v ~ dt^0.5)

Why: regressing the accelerometer on visual displacements (s dP = alpha + ...) is an errors-in-variables problem.
The scale information sits in the 5-15 Hz hand tremor, where 0.3 mm of frame-to-frame visual noise, double
differenced over a frame period, is comparable to the tremor acceleration; the naive fit then attenuates s by
1/(1 + noise/signal), 20-25 % on the twin. Longer preintegration windows do not help: they average the tremor out
and leave too little excitation to separate scale from gravity and bias.

The errors-in-variables model is only identified when one noise level is known (a classical result: otherwise the
fit drives the visual noise to zero and falls back to the biased regression). The visual covariance therefore
comes from the bundle adjustment (`sfm.position_covariance`); the accelerometer level is estimated by
variance-component estimation. With the 1/s in the visual rows frozen at the previous iterate, every step is a
sparse linear least-squares solve; |g| = 9.80665 enters as a linearised constraint row.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import spsolve

from .imu import GyroIntegrator, preintegrate

G = 9.80665


@dataclass
class ScaleResult:
    s: float
    g_w: np.ndarray       # gravity in the first-camera world frame (m/s^2)
    b_a: np.ndarray       # accelerometer bias (camera frame)
    v: np.ndarray         # (n, 3) velocities at anchors
    residual_rms_m: float  # RMS of the visual position residual s P - x (metres)
    linear_s: float        # naive errors-in-variables estimate (P as exact regressor), biased low; diagnostic
    g_norm_linear: float
    sigma_vis_m: float = 0.0  # median visual position sigma used (metres)
    sigma_acc: float = 0.0    # accelerometer noise density used (m/s^2/sqrt(Hz)), measured from the stream
    sigma_s: float = 0.0      # posterior standard deviation of s (same units as s)


def subsample_anchors(anchor_ns: np.ndarray, spacing_s: float, min_count: int = 6) -> np.ndarray:
    """Indices of anchors about spacing_s apart (all anchors when spacing_s <= 0)."""
    if spacing_s <= 0:
        return np.arange(len(anchor_ns))
    t = (anchor_ns - anchor_ns[0]) * 1e-9
    if t[-1] / spacing_s < min_count - 1:
        spacing_s = t[-1] / (min_count - 1)
    idx = [0]
    for i in range(1, len(t)):
        if t[i] - t[idx[-1]] >= spacing_s - 1e-9:
            idx.append(i)
    if idx[-1] != len(t) - 1 and t[-1] - t[idx[-1]] > 0.5 * spacing_s:
        idx.append(len(t) - 1)
    return np.asarray(idx)


def _whitening(cov_p, n: int) -> np.ndarray:
    """(n, 3, 3) matrices W with W^T W = C^-1 from a scalar sigma, (n,) sigmas or (n, 3, 3) covariances."""
    c = np.asarray(cov_p, dtype=float)
    if c.ndim <= 1:
        sig = np.broadcast_to(c, (n,))
        return np.eye(3)[None] / sig[:, None, None]
    lam, U = np.linalg.eigh(c)
    lam = np.maximum(lam, 1e-12 * lam.max(axis=1, keepdims=True).clip(min=1e-300))
    return np.einsum("nj,nkj->njk", 1.0 / np.sqrt(lam), U)


class _Bilinear:
    """Residuals and sparse Jacobian for z = [s, q (3n), v (3n), g (3), b_a (3)]: q is the trajectory in visual
    units, so the visual noise stays on P (W (P - q)) and the inertial rows see the metric trajectory s q."""

    def __init__(self, P, pre, W, sigma_ba, sig_g=0.01):
        self.P, self.pre, self.W, self.sba, self.sg = P, pre, W, sigma_ba, sig_g
        n = self.n = len(P)
        self.iq, self.iv, self.ig, self.ib = 1, 1 + 3 * n, 1 + 6 * n, 4 + 6 * n
        self.nz = 7 + 6 * n
        self.m_vis, self.m_acc = 3 * n, 6 * (n - 1)
        self.dt = np.array([p[0] for p in pre])
        self.alpha = np.array([p[1] for p in pre])
        self.beta = np.array([p[2] for p in pre])
        self.A = np.array([p[3] for p in pre])
        self.B = np.array([p[4] for p in pre])

    def split(self, z):
        n = self.n
        return (float(z[0]), z[self.iq:self.iv].reshape(n, 3), z[self.iv:self.ig].reshape(n, 3),
                z[self.ig:self.ig + 3], z[self.ib:self.ib + 3])

    def linearise(self, z, sig_acc, jac: bool = True):
        """Residual r(z) and Jacobian J(z) (csr; None when jac is False); the |g| row is linearised around the
        current g."""
        s, q, v, g, ba = self.split(z)
        n, dt = self.n, self.dt
        sp = sig_acc * dt ** 1.5 / np.sqrt(3.0)
        sv = sig_acc * np.sqrt(dt)
        dq = q[1:] - q[:-1]
        rp = (s * dq - v[:-1] * dt[:, None] - 0.5 * g * (dt * dt)[:, None] - self.alpha
              + np.einsum("nij,j->ni", self.A, ba)) / sp[:, None]
        rv = (v[1:] - v[:-1] - g * dt[:, None] - self.beta + np.einsum("nij,j->ni", self.B, ba)) / sv[:, None]
        gn = max(float(np.linalg.norm(g)), 1e-9)
        r = np.concatenate([np.einsum("nij,nj->ni", self.W, self.P - q).ravel(),
                            np.c_[rp, rv].ravel(), ba / self.sba, [(gn - G) / self.sg]])
        if not jac:
            return r, None
        rows, cols, vals = [], [], []

        def put(r0, c0, M):  # M: (k, a, b) blocks placed at rows r0[k] + 0..a, cols c0[k] + 0..b
            k, a, b = M.shape
            rr = r0[:, None, None] + np.arange(a)[None, :, None]
            cc = c0[:, None, None] + np.arange(b)[None, None, :]
            rr, cc = np.broadcast_to(rr, M.shape), np.broadcast_to(cc, M.shape)
            rows.append(rr.ravel())
            cols.append(cc.ravel())
            vals.append(M.ravel())

        i, k = np.arange(n), np.arange(n - 1)
        I3 = np.eye(3)
        put(3 * i, self.iq + 3 * i, -self.W)
        ra = self.m_vis + 6 * k          # position rows
        rb = ra + 3                      # velocity rows
        wp, wv = (1.0 / sp)[:, None, None], (1.0 / sv)[:, None, None]
        put(ra, np.zeros_like(k), (dq / sp[:, None])[:, :, None])
        put(ra, self.iq + 3 * (k + 1), s * wp * I3)
        put(ra, self.iq + 3 * k, -s * wp * I3)
        put(ra, self.iv + 3 * k, -dt[:, None, None] * wp * I3)
        put(ra, np.full_like(k, self.ig), -0.5 * (dt * dt)[:, None, None] * wp * I3)
        put(ra, np.full_like(k, self.ib), self.A * wp)
        put(rb, self.iv + 3 * (k + 1), wv * I3)
        put(rb, self.iv + 3 * k, -wv * I3)
        put(rb, np.full_like(k, self.ig), -dt[:, None, None] * wv * I3)
        put(rb, np.full_like(k, self.ib), self.B * wv)
        r0 = self.m_vis + self.m_acc
        put(np.array([r0]), np.array([self.ib]), (I3 / self.sba)[None])
        put(np.array([r0 + 3]), np.array([self.ig]), (g / gn / self.sg)[None, None, :])
        J = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(len(r), self.nz))
        return r, J


def _vis_redundancy(J, N, prob: _Bilinear, dense_max: int = 4000) -> float:
    """Redundancy of the visual rows, m_vis - tr(N^-1 J_vis^T J_vis) (exact when small enough)."""
    if prob.nz <= dense_max:
        Jv = J[:prob.m_vis].toarray()
        Ni = np.linalg.pinv(N.toarray(), hermitian=True)
        return float(prob.m_vis - np.sum((Jv @ Ni) * Jv))
    return float(prob.m_vis * (J.shape[0] - prob.nz) / J.shape[0])


def accel_noise_density(t_ns: np.ndarray, acc: np.ndarray, f_lo: float = 30.0, seg: int = 256) -> float:
    """White-noise density (m/s^2/sqrt(Hz)) of the accelerometer: median of the averaged periodogram between
    f_lo and 0.8 x Nyquist, where handheld motion (< 15 Hz) has no power. An on-chip low-pass filter makes this
    an underestimate, which only makes the scale estimator assume more visual noise (the safe direction)."""
    _dt = float(np.median(np.diff(t_ns)))
    if not np.isfinite(_dt) or _dt <= 0:
        raise ValueError("accel_noise_density: accelerometer timestamps are not strictly increasing "
                         f"(median interval {_dt} ns)")
    fs = 1e9 / _dt
    x = acc - acc.mean(0)
    nseg = len(x) // seg
    if nseg < 1 or fs * 0.4 <= f_lo:
        return float("nan")
    win = np.hanning(seg)
    segs = x[:nseg * seg].reshape(nseg, seg, 3) - x[:nseg * seg].reshape(nseg, seg, 3).mean(1, keepdims=True)
    X = np.fft.rfft(segs * win[None, :, None], axis=1)
    psd = 2.0 * (np.abs(X) ** 2).mean(0) / (fs * (win ** 2).sum())  # one-sided, per axis
    f = np.fft.rfftfreq(seg, 1.0 / fs)
    m = (f >= f_lo) & (f <= 0.4 * fs)
    return float(np.sqrt(np.median(psd[m].mean(1)) / 2.0))


def estimate_scale(P: np.ndarray, anchor_ns: np.ndarray, gyro: GyroIntegrator, t_acc_ns: np.ndarray,
                   acc_c: np.ndarray, b_g: np.ndarray, cov_p=None, spacing_s: float = 0.0,
                   sig_acc: float | None = None, iters: int = 12, sigma_ba: float = 0.2) -> ScaleResult:
    """cov_p: shape of the visual position covariance in visual units, as (n, 3, 3), (n,) sigmas or a scalar
    sigma (from `sfm.position_covariance`). Without it the estimate degenerates to the naive (biased-low)
    regression. sig_acc: accelerometer noise density; measured from the 400 Hz stream when None.

    The accelerometer level is held fixed and the visual covariance is rescaled by variance-component
    estimation, which identifies it (the model is not identified when both levels are free)."""
    if sig_acc is None:
        sig_acc = accel_noise_density(t_acc_ns, acc_c)
        if not np.isfinite(sig_acc) or sig_acc <= 0:
            sig_acc = 0.01
    sig_acc0 = 0.05
    sel = subsample_anchors(anchor_ns, spacing_s)
    P, anchor_ns = P[sel], anchor_ns[sel]
    n = len(P)
    pre = [preintegrate(gyro, t_acc_ns, acc_c, int(anchor_ns[i]), int(anchor_ns[i + 1]), b_g) for i in range(n - 1)]
    y = np.linalg.lstsq(*_ev_rows(P, pre, sig_acc0, sigma_ba), rcond=None)[0]
    s_lin, g_lin = float(y[0]), y[1 + 3 * n:4 + 3 * n]
    vce = cov_p is not None
    if cov_p is None:
        cov_p = 1e-9 * max(float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1))), 1e-12)
    else:
        cov_p = np.asarray(cov_p, dtype=float)
        if cov_p.ndim == 3:
            cov_p = cov_p[sel]
        elif cov_p.ndim == 1:
            cov_p = cov_p[sel]
    W0 = _whitening(cov_p, n)
    k_vis = 1.0                                      # visual covariance factor (VCE)
    gd = g_lin / max(np.linalg.norm(g_lin), 1e-9)
    z = np.r_[s_lin if s_lin > 0 else 1.0, P.ravel(), y[1:1 + 3 * n], G * gd, y[4 + 3 * n:]]
    for _ in range(max(iters, 1)):
        prob = _Bilinear(P, pre, W0 / np.sqrt(k_vis), sigma_ba)
        for _gn in range(20):                       # Gauss-Newton at fixed weights
            r, J = prob.linearise(z, sig_acc)
            N = (J.T @ J).tocsc()
            dz = spsolve(N, -(J.T @ r))
            z = z + dz
            if abs(dz[0]) < 1e-7 * abs(z[0]) and np.max(np.abs(dz)) < 1e-9 * (1.0 + np.max(np.abs(z))):
                break
        if not vce:
            break
        r, J = prob.linearise(z, sig_acc)
        N = (J.T @ J).tocsc()
        vis = r[:prob.m_vis]
        f = float(vis @ vis) / max(_vis_redundancy(J, N, prob), 1.0)
        k_vis = max(k_vis * f, 1e-6)  # floor: noise-free positions would otherwise drive the weight to infinity
        if abs(f - 1.0) < 0.02 or k_vis <= 1e-6:
            break
    W = prob.W
    s, q, v, g, ba = prob.split(z)
    C = np.linalg.pinv(np.einsum("nji,njk->nik", W, W))
    sig_vis = float(abs(s) * np.median(np.sqrt(np.trace(C, axis1=1, axis2=2) / 3.0)))
    _, J = prob.linearise(z, sig_acc)
    e0 = np.zeros(prob.nz)
    e0[0] = 1.0
    sig_s = float(np.sqrt(max(spsolve((J.T @ J).tocsc(), e0)[0], 0.0)))
    return ScaleResult(s, g, ba, v, float(abs(s) * np.sqrt(np.mean(((P - q) ** 2).sum(1)))), s_lin,
                       float(np.linalg.norm(g_lin)), sig_vis, float(sig_acc), sig_s)


class IntraFrameMotion:
    """Camera displacement within a frame from the accelerometer, given the scale stage's metric velocities,
    gravity and bias: x(t) - x(t_k) = (v_k - V(t_k)) (t - t_k) + X(t) - X(t_k), with V, X the first and second
    running integrals of the world-frame acceleration R(t) (f - b_a) + g on a 1 kHz grid.

    A row at time t of frame f uses the interval starting at its left anchor k (k = f after the anchor, f - 1
    before it); the displacement from the frame anchor is D_k(t) - D_k(t_f). Calling the object gives that
    displacement in visual units (divided by s), the form `sfm.bundle_adjust(offset_fn=...)` expects."""

    def __init__(self, sc: ScaleResult, timing, gyro: GyroIntegrator, t_acc_ns: np.ndarray, acc_c: np.ndarray,
                 b_g: np.ndarray, t_d: float, grid_hz: float = 1000.0):
        from .imu import resample
        self.timing, self.gyro, self.s = timing, gyro, sc.s
        self.anchor_t = timing.anchors(gyro, t_d)
        self.v = sc.v
        lo = min(self.anchor_t[0], timing.row_times(gyro, np.array([0]), np.array([0.0]), t_d)[0]) - 0.01
        hi = self.anchor_t[-1] + float(timing.skew_s.max()) + 0.01
        self.tg = np.arange(lo, hi, 1.0 / grid_hz)
        R = gyro.rotation_s(self.tg, b_g)
        f = resample(t_acc_ns, acc_c, gyro.t0_ns + np.round(self.tg * 1e9).astype(np.int64))
        a = np.einsum("nij,nj->ni", R, f - sc.b_a) + sc.g_w
        h = np.diff(self.tg)[:, None]
        self.V = np.r_[np.zeros((1, 3)), np.cumsum(0.5 * (a[1:] + a[:-1]) * h, axis=0)]
        self.X = np.r_[np.zeros((1, 3)), np.cumsum(0.5 * (self.V[1:] + self.V[:-1]) * h, axis=0)]

    def _interp(self, Y, t):
        return np.stack([np.interp(t, self.tg, Y[:, c]) for c in range(3)], 1)

    def _D(self, vk, tk, t):
        return (vk - self._interp(self.V, tk)) * (t - tk)[:, None] + self._interp(self.X, t) - self._interp(self.X, tk)

    def metric(self, frame: np.ndarray, row: np.ndarray, t_d: float) -> np.ndarray:
        t = self.timing.row_times(self.gyro, frame, np.asarray(row, dtype=np.float64), t_d)
        anchors = self.timing.anchors(self.gyro, t_d)
        tf = anchors[frame]
        k = np.where(t >= tf, frame, np.maximum(frame - 1, 0))
        vk, tk = self.v[k], anchors[k]
        return self._D(vk, tk, t) - self._D(vk, tk, tf)

    def __call__(self, frame: np.ndarray, row: np.ndarray, t_d: float) -> np.ndarray:
        return self.metric(frame, row, t_d) / self.s


def _ev_rows(P, pre, sig_acc, sigma_ba=0.2):
    """Errors-in-variables linear system for x = [s, v (3n), g (3), b_a (3)] (P as exact regressor)."""
    n = len(P)
    nx = 1 + 3 * n + 6
    I3 = np.eye(3)
    A_rows, b_rows = [], []
    for i, (dt, alpha, beta, Am, Bm) in enumerate(pre):
        sp, sv = sig_acc * dt ** 1.5 / np.sqrt(3.0), sig_acc * np.sqrt(dt)
        Ap = np.zeros((3, nx))
        Ap[:, 0] = P[i + 1] - P[i]
        Ap[:, 1 + 3 * i:4 + 3 * i] = -dt * I3
        Ap[:, 1 + 3 * n:4 + 3 * n] = -0.5 * dt * dt * I3
        Ap[:, 4 + 3 * n:] = Am
        Av = np.zeros((3, nx))
        Av[:, 1 + 3 * (i + 1):4 + 3 * (i + 1)] = I3
        Av[:, 1 + 3 * i:4 + 3 * i] = -I3
        Av[:, 1 + 3 * n:4 + 3 * n] = -dt * I3
        Av[:, 4 + 3 * n:] = Bm
        A_rows += [Ap / sp, Av / sv]
        b_rows += [alpha / sp, beta / sv]
    Ab = np.zeros((3, nx))
    Ab[:, 4 + 3 * n:] = I3 / sigma_ba
    A_rows.append(Ab)
    b_rows.append(np.zeros(3))
    return np.vstack(A_rows), np.concatenate(b_rows)


def gravity_alignment(g_w: np.ndarray) -> np.ndarray:
    """Rotation R_aw taking the first-camera world frame to a frame with gravity along -z."""
    a = g_w / np.linalg.norm(g_w)
    b = np.array([0.0, 0.0, -1.0])
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))
