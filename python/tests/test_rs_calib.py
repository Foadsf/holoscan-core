"""rs_calib: rolling-shutter readout, camera-gyro offset and gyro gain from board corners seen by a turning camera.

Synthetic: a ChArUco-sized grid at 0.6 m, a hand-held-like attitude and path, and a gyro that reads 5-10 % high with
a bias. Corners are generated row by row with a known readout and offset. Two readouts (24 and 32 ms) are both
recovered from the same 28 ms prior, so the fit cannot just return its prior. Holding the gain at 1 (the negative
control) must bias the readout, which shows why the gain is fitted.
"""
import numpy as np
import pytest

from holoscan_core.geom import so3_exp
from holoscan_core.imu import GyroIntegrator
from holoscan_core.rs_calib import BoardFrame, Gyro, fit_readout

F_PX, W, H = 1137.0, 720, 1080
GAIN = np.array([0.92, 0.91, 0.955])  # true rate = gain * (raw - bias)
BIAS = np.array([0.008, -0.025, 0.01])


def make_scan(r_true: float, td_true: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    T0 = 10_000_000_000
    tg = T0 - 300_000_000 + np.arange(0, int(6.6e9), 2_500_000)  # 400 Hz
    s = (tg - tg[0]) * 1e-9
    w = np.stack([0.25 * np.sin(2.1 * s), 0.3 * np.sin(1.7 * s + 1.0), 0.15 * np.sin(1.1 * s + 2.0)], 1)
    truth = GyroIntegrator(tg, w)
    raw = Gyro(tg, w / GAIN + BIAS)
    R_wb = so3_exp(np.array([0.03, -0.05, 0.02]))
    xs, ys = np.meshgrid(np.arange(9) * 0.02, np.arange(7) * 0.02)
    board = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)

    def centre(t):  # camera centre in the board frame (t in s since the gyro's t0)
        return np.array([0.08 + 0.04 * np.sin(1.3 * t), 0.06 + 0.03 * np.sin(0.9 * t + 0.5), -0.6 + 0.03 * np.sin(0.7 * t)])

    frames = []
    for i in range(180):
        t_ns = T0 + i * 33_333_333
        base = (t_ns - truth.t0_ns) * 1e-9 + 0.002  # + exposure / 2
        ids, xy, rows = [], [], []
        for k, X in enumerate(board):
            v = H / 2
            for _ in range(5):
                t = base + td_true + r_true * v / (H - 1)
                R_bc = R_wb.T @ truth.rotation_s(np.array([t]))[0]
                xc = R_bc.T @ (X - centre(t))
                u, v = F_PX * xc[0] / xc[2] + W / 2, F_PX * xc[1] / xc[2] + H / 2
            if 0 <= u < W and 0 <= v < H:
                u, v = u + 0.15 * rng.standard_normal(), v + 0.15 * rng.standard_normal()
                ids.append(k)
                xy.append([(u - W / 2) / F_PX, (v - H / 2) / F_PX])
                rows.append(v)
        if len(ids) < 12:
            continue
        tm = base + td_true + r_true / 2
        R_cb = (R_wb.T @ truth.rotation_s(np.array([tm]))[0]).T @ so3_exp(0.003 * rng.standard_normal(3))
        frames.append(BoardFrame(t_ns, 0.004, np.array(ids), np.array(xy), np.array(rows), R_cb,
                                 centre(tm) + 0.002 * rng.standard_normal(3)))
    return frames, board, raw


@pytest.mark.parametrize("r_true", [0.024, 0.032])
def test_readout_offset_and_gyro_gain_are_recovered(r_true):
    td_true = -0.021
    frames, board, gyro = make_scan(r_true, td_true)
    assert len(frames) > 150
    fit = fit_readout(frames, board, gyro, H, F_PX, r0=0.028)
    assert abs(fit.r_s - r_true) < 0.5e-3, fit.r_s
    assert abs(fit.t_d_s - td_true) < 0.3e-3, fit.t_d_s
    assert np.abs(fit.gain - GAIN).max() < 0.005, fit.gain
    assert np.abs(fit.b_g - BIAS).max() < 2e-3, fit.b_g
    assert fit.rms_px < 0.3
    assert fit.sigma_r_s < 0.3e-3
    # negative control: a gyro taken at face value (gain 1) cannot explain the data as well
    nogain = fit_readout(frames, board, gyro, H, F_PX, r0=0.028, fit_gain=False)
    assert nogain.rms_px > 1.2 * fit.rms_px
