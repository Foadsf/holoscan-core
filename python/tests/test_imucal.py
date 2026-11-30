# SPDX-License-Identifier: Apache-2.0
import numpy as np

from holoscan_core.imucal import allan_axis, six_face_fit, static_segments


def test_allan_white_noise_density():
    rng = np.random.default_rng(1)
    rate, nd = 500.0, 0.002  # density units/sqrt(Hz) -> per-sample std nd * sqrt(rate)
    x = rng.normal(0.0, nd * np.sqrt(rate), int(rate * 600))
    ax = allan_axis(x, rate)
    assert abs(ax.noise_density / nd - 1) < 0.05


def test_six_face_recovers_scale_and_bias():
    g = 9.812
    k_true = np.array([0.97, 1.01, 0.99])
    b_true = np.array([0.12, -0.05, 0.20])
    rng = np.random.default_rng(2)
    poses = []
    for ax in range(3):
        for sgn in (1, -1):
            u = np.zeros(3)
            u[ax] = sgn
            u = u + rng.normal(0, 0.05, 3)  # not exactly square on the table
            u /= np.linalg.norm(u)
            poses.append(g * u / k_true + b_true)  # raw reading: true = k (raw - b)
    fit = six_face_fit(np.array(poses), g)
    assert fit.ok
    assert np.allclose(fit.k, k_true, atol=1e-6)
    assert np.allclose(fit.b, b_true, atol=1e-6)
    assert fit.rms_before > 0.05 and fit.rms_after < 1e-6


def test_six_face_single_pose_not_ok():
    fit = six_face_fit(np.array([[9.7, 0.2, 2.8], [9.71, 0.2, 2.8]]), 9.812)
    assert not fit.ok


def test_static_segments_finds_still_blocks():
    rate = 100.0
    t = np.arange(0, 30, 1 / rate)
    acc = np.zeros((len(t), 3))
    acc[:, 2] = 9.8
    moving = (t > 10) & (t < 14)
    acc[moving] += np.random.default_rng(3).normal(0, 2.0, (moving.sum(), 3))
    segs = static_segments((t * 1e9).astype(np.int64), acc, None, None)
    assert len(segs) == 2
