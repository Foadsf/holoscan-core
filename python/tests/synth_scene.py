"""Synthetic rolling-shutter capture for BA tests: the handheld trajectory of test_scale (identity attitude, hand
tremor), random points in front of the camera, observations projected at each row's true exposure time (row
position solved by fixed-point iteration), camera-IMU offset t_d, white pixel noise."""
import numpy as np

from holoscan_core.geom import distort_normalized
from holoscan_core.imu import GyroIntegrator
from holoscan_core.sfm import FrameTiming
from holoscan_core.tracks import Tracks

G_W = np.array([0.0, 0.0, -9.80665])
TREMOR = [(5.9, 0.8e-3, 0.0), (7.5, 0.6e-3, 1.0), (10.3, 0.5e-3, 2.0)]  # Hz, metres, phase
K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
W, H = 640, 480


def pos(t):
    p = np.c_[0.10 * np.sin(0.3 * t), 0.05 * t, 0.02 * np.cos(0.5 * t)]
    for k, (f, a, ph) in enumerate(TREMOR):
        w = 2 * np.pi * f
        p[:, k] += a * np.sin(w * t + ph)
        p[:, (k + 1) % 3] += 0.5 * a * np.sin(w * t + 2 * ph)
    return p


def acc(t):
    a = np.c_[-0.10 * 0.09 * np.sin(0.3 * t), 0.0 * t, -0.02 * 0.25 * np.cos(0.5 * t)]
    for k, (f, amp, ph) in enumerate(TREMOR):
        w = 2 * np.pi * f
        a[:, k] -= amp * w * w * np.sin(w * t + ph)
        a[:, (k + 1) % 3] -= 0.5 * amp * w * w * np.sin(w * t + 2 * ph)
    return a


def omega(t):
    """Camera-frame angular velocity (rad/s): slow sweeps (~0.15 rad) plus rotational tremor."""
    w = np.c_[0.08 * np.sin(0.7 * t), 0.10 * np.sin(0.5 * t + 1.0), 0.05 * np.sin(0.9 * t + 2.0)]
    return w + 0.01 * np.c_[np.sin(2 * np.pi * 8.1 * t), np.sin(2 * np.pi * 6.7 * t + 1), np.sin(2 * np.pi * 9.3 * t)]


def scene(seed=0, dur=4.0, fps=30.0, t_d=0.003, n_pts=150, noise_px=0.3, acc_noise=0.02, rotate=True, dist=None):
    """dist: OpenCV [k1, k2, p1, p2, k3]; observations are then the DISTORTED pixels (rows timed by them)."""
    rng = np.random.default_rng(seed)
    t_imu = np.arange(0.0, dur + 0.2, 1 / 400)
    t_ns = (1_000_000_000 + np.round(t_imu * 1e9)).astype(np.int64)
    gyro = GyroIntegrator(t_ns, omega(t_imu) if rotate else np.zeros((len(t_ns), 3)))
    R_imu = gyro.rotation_s(t_imu)                                   # world (= first camera) <- camera
    f_acc = np.einsum("nji,nj->ni", R_imu, acc(t_imu) - G_W) + rng.normal(0, acc_noise, (len(t_ns), 3))
    n = int(dur * fps) - 3
    t_sensor = t_ns[0] + np.round((0.02 + np.arange(n) / fps) * 1e9).astype(np.int64)
    timing = FrameTiming(t_sensor, np.full(n, 0.004), np.full(n, 0.024), H)
    X = np.c_[rng.uniform(-0.35, 0.35, n_pts), rng.uniform(-0.25, 0.45, n_pts), rng.uniform(0.6, 1.2, n_pts)]
    fr, tk = np.repeat(np.arange(n), n_pts), np.tile(np.arange(n_pts), n)
    v = np.full(len(fr), H / 2)
    for _ in range(6):
        t = timing.row_times(gyro, fr, v, t_d)
        pc = np.einsum("nji,nj->ni", gyro.rotation_s(t), X[tk] - pos(t))
        xn, yn = pc[:, 0] / pc[:, 2], pc[:, 1] / pc[:, 2]
        if dist is not None:
            xn, yn = distort_normalized(xn, yn, dist)
        u, v = K[0, 0] * xn + K[0, 2], K[1, 1] * yn + K[1, 2]
    ok = (u > 2) & (u < W - 2) & (v > 2) & (v < H - 2) & (pc[:, 2] > 0)
    uv = np.c_[u, v][ok] + rng.normal(0, noise_px, (int(ok.sum()), 2))
    tr = Tracks(fr[ok], tk[ok], uv, n_pts)
    tr = tr.keep(tr.lengths() >= 3)
    P_true = pos(timing.anchors(gyro, t_d))
    return gyro, timing, tr, t_ns, f_acc, P_true, t_d
