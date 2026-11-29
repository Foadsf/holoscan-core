"""Accelerometer scale on a synthetic handheld trajectory: the estimator must survive sub-millimetre visual noise
that biases the naive regression (negative control), and the IMU intra-frame motion must match the truth."""
import numpy as np

from holoscan_core.imu import GyroIntegrator
from holoscan_core.scale import IntraFrameMotion, accel_noise_density, estimate_scale
from holoscan_core.sfm import FrameTiming

G_W = np.array([0.0, 0.0, -9.80665])
TREMOR = [(5.9, 0.8e-3, 0.0), (7.5, 0.6e-3, 1.0), (10.3, 0.5e-3, 2.0)]  # Hz, metres, phase


def _pos(t):
    p = np.c_[0.10 * np.sin(0.3 * t), 0.05 * t, 0.02 * np.cos(0.5 * t)]
    for k, (f, a, ph) in enumerate(TREMOR):
        w = 2 * np.pi * f
        p[:, k] += a * np.sin(w * t + ph)
        p[:, (k + 1) % 3] += 0.5 * a * np.sin(w * t + 2 * ph)
    return p


def _acc(t):
    a = np.c_[-0.10 * 0.09 * np.sin(0.3 * t), 0.0 * t, -0.02 * 0.25 * np.cos(0.5 * t)]
    for k, (f, amp, ph) in enumerate(TREMOR):
        w = 2 * np.pi * f
        a[:, k] -= amp * w * w * np.sin(w * t + ph)
        a[:, (k + 1) % 3] -= 0.5 * amp * w * w * np.sin(w * t + 2 * ph)
    return a


def _setup(noise_m, seed=0, s_true=2.5, fps=30.0, dur=6.0):
    rng = np.random.default_rng(seed)
    t_imu = np.arange(0.0, dur + 0.1, 1 / 400)
    t_ns = (1_000_000_000 + np.round(t_imu * 1e9)).astype(np.int64)
    gyro = GyroIntegrator(t_ns, np.zeros((len(t_ns), 3)))           # attitude constant: camera = world
    acc = _acc(t_imu) - G_W + rng.normal(0, 0.02, (len(t_ns), 3))  # specific force, white noise 0.02 m/s^2
    n = int(dur * fps) - 2
    t_sensor = t_ns[0] + np.round((0.02 + np.arange(n) / fps) * 1e9).astype(np.int64)
    timing = FrameTiming(t_sensor, np.full(n, 0.004), np.full(n, 0.024), 240)
    anc = timing.anchors(gyro, 0.0)
    anc_ns = (gyro.t0_ns + np.round(anc * 1e9)).astype(np.int64)
    P = (_pos(anc) + rng.normal(0, noise_m, (n, 3))) / s_true
    return gyro, t_ns, acc, timing, anc, anc_ns, P, s_true


def test_noise_density_measured():
    gyro, t_ns, acc, *_ = _setup(0.0)
    q = accel_noise_density(t_ns, acc)
    assert abs(q - 0.02 / np.sqrt(400)) < 0.2 * 0.02 / np.sqrt(400), q


def test_scale_survives_visual_noise():
    # Unbiased and calibrated over seeds (a single seed only tests scatter): mean error within 3 standard errors,
    # every seed within 3.5 posterior sigmas, posterior sigma of the right size.
    for noise in (0.3e-3, 1.0e-3):
        err, sig = [], []
        for seed in range(6):
            gyro, t_ns, acc, timing, anc, anc_ns, P, s_true = _setup(noise, seed=seed)
            # deliberately wrong prior on the visual noise: variance-component estimation must rescale it
            r = estimate_scale(P, anc_ns, gyro, t_ns, acc, np.zeros(3), cov_p=0.2 * noise / s_true)
            e = r.s / s_true - 1
            assert abs(e) < 3.5 * r.sigma_s / r.s, (noise, seed, e, r.sigma_s / r.s)
            assert 0.5 < r.sigma_vis_m / noise < 1.5, r.sigma_vis_m
            # negative control: the naive regression is biased low by the same noise
            assert r.linear_s / s_true < 0.9, r.linear_s / s_true
            err.append(e)
            sig.append(r.sigma_s / r.s)
        sig_rms = np.sqrt(np.mean(np.square(sig)))
        assert abs(np.mean(err)) < 3.0 * sig_rms / np.sqrt(len(err)), (noise, err, sig_rms)
        ratio = np.std(err) / np.sqrt(np.mean(np.square(sig)))
        assert 0.3 < ratio < 2.5, (noise, ratio)


def test_scale_exact_without_noise():
    gyro, t_ns, acc, timing, anc, anc_ns, P, s_true = _setup(0.0)
    r = estimate_scale(P, anc_ns, gyro, t_ns, acc, np.zeros(3), cov_p=1e-5)
    assert abs(r.s / s_true - 1) < 0.01, r.s / s_true
    assert abs(np.linalg.norm(r.g_w) - 9.80665) < 0.01


def test_intra_frame_motion_matches_truth():
    gyro, t_ns, acc, timing, anc, anc_ns, P, s_true = _setup(0.0)
    r = estimate_scale(P, anc_ns, gyro, t_ns, acc, np.zeros(3), cov_p=1e-5)
    ifm = IntraFrameMotion(r, timing, gyro, t_ns, acc, np.zeros(3), 0.0)
    fr = np.repeat(np.arange(5, 150), 3)
    rows = np.tile([0.0, 120.0, 239.0], 145)
    t = timing.row_times(gyro, fr, rows, 0.0)
    truth = _pos(t) - _pos(anc[fr])
    err = ifm.metric(fr, rows, 0.0) - truth
    assert np.sqrt((err ** 2).sum(1).mean()) < 0.05e-3, np.sqrt((err ** 2).sum(1).mean())
    assert np.sqrt((truth ** 2).sum(1).mean()) > 0.5e-3  # the test has real intra-frame motion to follow
