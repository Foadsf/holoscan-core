"""Gyro attitude integration with a first-order bias correction, and accelerometer preintegration.

Rotations are camera-to-world, world = camera frame at the first gyro sample. For a gyro bias change b the
attitude is R(t; b) = R0(t) Exp(-R0(t)^T S(t) b) with S(t) = int_t0^t R0(s) ds (exact to first order in b).
"""
from __future__ import annotations

import numpy as np

from .geom import so3_exp


def _offset_s(t_ns, t0_ns: int) -> np.ndarray:
    """Convert timestamps to seconds relative to t0_ns without losing ns precision above 2**53."""
    arr = np.asarray(t_ns)
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.int64) - np.int64(t0_ns)) * 1e-9
    return (arr.astype(np.float64) - float(t0_ns)) * 1e-9


class GyroIntegrator:
    def __init__(self, t_ns: np.ndarray, omega_c: np.ndarray, b0: np.ndarray | None = None):
        t_ns = np.asarray(t_ns, dtype=np.int64)
        if len(t_ns) < 2:
            raise ValueError("GyroIntegrator needs at least 2 gyro samples")
        if np.any(np.diff(t_ns) <= 0):
            raise ValueError("gyro timestamps must be strictly increasing (duplicate or out-of-order sample)")
        self.t0_ns = int(t_ns[0])
        self.t = (np.asarray(t_ns, dtype=np.int64) - self.t0_ns) * 1e-9
        self.b0 = np.zeros(3) if b0 is None else np.asarray(b0, dtype=np.float64)
        w = np.asarray(omega_c, dtype=np.float64) - self.b0
        dt = np.diff(self.t)
        # Rotation increment over [t_k, t_k+1] from the mean of its end samples. Android samples are instantaneous
        # rates; holding w[k] over the interval delays the attitude by half a sample period (1.25 ms at 400 Hz),
        # which the camera-IMU offset t_d absorbed as a bias.
        self.theta = 0.5 * (w[:-1] + w[1:]) * dt[:, None]
        steps = so3_exp(self.theta)
        R = np.empty((len(self.t), 3, 3))
        R[0] = np.eye(3)
        S = np.zeros((len(self.t), 3, 3))
        for k in range(len(dt)):
            R[k + 1] = R[k] @ steps[k]
            S[k + 1] = S[k] + 0.5 * (R[k] + R[k + 1]) * dt[k]
        self.R, self.S = R, S

    def _locate(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = np.clip(np.searchsorted(self.t, t_s, side="right") - 1, 0, len(self.t) - 2)
        dt = self.t[k + 1] - self.t[k]
        # A zero-length interval (duplicate timestamp) has no interior: sit at its start rather than 0/0.
        a = np.where(dt > 0, (t_s - self.t[k]) / np.where(dt == 0, 1.0, dt), 0.0)
        return k, np.clip(a, 0.0, 1.0)

    def rotation(self, t_ns: np.ndarray, db: np.ndarray | None = None) -> np.ndarray:
        """R_wc at boot times t_ns (array), optionally with an extra gyro bias db."""
        return self.rotation_s(_offset_s(t_ns, self.t0_ns), db)

    def rotation_s(self, t_s: np.ndarray, db: np.ndarray | None = None) -> np.ndarray:
        k, a = self._locate(np.asarray(t_s, dtype=np.float64))
        R = self.R[k] @ so3_exp(self.theta[k] * a[..., None])
        if db is not None and np.any(db):
            S = self.S[k] + (self.S[k + 1] - self.S[k]) * a[..., None, None]
            corr = np.einsum("...ji,...jk,k->...i", R, S, np.asarray(db, dtype=np.float64))
            R = R @ so3_exp(-corr)
        return R

    def covers(self, t_ns: np.ndarray) -> bool:
        t_s = _offset_s(t_ns, self.t0_ns)
        return bool(np.all(t_s >= self.t[0]) and np.all(t_s <= self.t[-1]))


def resample(t_src_ns: np.ndarray, v: np.ndarray, t_dst_ns: np.ndarray) -> np.ndarray:
    t0 = int(t_src_ns[0])
    ts = _offset_s(t_src_ns, t0)
    td = _offset_s(t_dst_ns, t0)
    return np.stack([np.interp(td, ts, v[:, i]) for i in range(v.shape[1])], 1)


def preintegrate(gyro: GyroIntegrator, t_acc_ns: np.ndarray, acc_c: np.ndarray, ta_ns: int, tb_ns: int,
                 db_g: np.ndarray | None = None, substeps: int = 200):
    """Accelerometer preintegration between boot times ta and tb, in world-attitude form.

    Returns (dt, alpha_w, beta_w, A, B) with
        p_b = p_a + v_a dt + 0.5 g dt^2 + alpha_w - A b_a,     v_b = v_a + g dt + beta_w - B b_a
    where alpha_w = int int R(s) f(s), beta_w = int R(s) f(s), f the specific force in the camera frame and
    A = int int R(s) ds^2, B = int R(s) ds (world frame; b_a in the camera frame).
    """
    ta_i, tb_i = int(ta_ns), int(tb_ns)
    dt = (tb_i - ta_i) * 1e-9
    n = max(int(np.ceil(dt * 1000)), substeps // 10, 4)
    u = np.linspace(0.0, dt, n + 1)
    R = gyro.rotation_s((ta_i - gyro.t0_ns) * 1e-9 + u, db_g)
    acc_t0 = int(t_acc_ns[0])
    ts_acc = _offset_s(t_acc_ns, acc_t0)
    td_acc = (ta_i - acc_t0) * 1e-9 + u
    f = np.stack([np.interp(td_acc, ts_acc, acc_c[:, i]) for i in range(acc_c.shape[1])], 1)
    a_w = np.einsum("nij,nj->ni", R, f)
    h = dt / n
    # trapezoid for velocity, and exact double integral of the piecewise-linear acceleration
    beta = np.zeros(3)
    alpha = np.zeros(3)
    Bm = np.zeros((3, 3))
    Am = np.zeros((3, 3))
    for k in range(n):
        alpha += beta * h + (2 * a_w[k] + a_w[k + 1]) * h * h / 6.0
        Am += Bm * h + (2 * R[k] + R[k + 1]) * h * h / 6.0
        beta += 0.5 * (a_w[k] + a_w[k + 1]) * h
        Bm += 0.5 * (R[k] + R[k + 1]) * h
    return dt, alpha, beta, Am, Bm
