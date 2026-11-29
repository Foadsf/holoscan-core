"""Gyro integration has no time lag: on a one-axis sinusoid sampled at 400 Hz the integrated angle matches the
analytic one to << 0.1 ms of equivalent delay; holding each sample over its interval (negative control) lags by
half a sample period (1.25 ms), which BA would absorb into the camera-IMU offset."""
import numpy as np

from holoscan_core.geom import so3_log
from holoscan_core.imu import GyroIntegrator


def _lag_ms(angle, t, A, f):
    rate = A * 2 * np.pi * f * np.cos(2 * np.pi * f * t)
    exact = A * np.sin(2 * np.pi * f * t)
    m = np.abs(rate) > 0.5 * np.abs(rate).max()
    return 1e3 * float(np.median((exact[m] - angle[m]) / rate[m]))   # angle(t) ~ exact(t - lag)


def test_gyro_integration_has_no_lag():
    hz, A, f = 400.0, 0.3, 2.0
    t = np.arange(0.0, 2.0, 1 / hz)
    w = np.zeros((len(t), 3))
    w[:, 2] = A * 2 * np.pi * f * np.cos(2 * np.pi * f * t)
    g = GyroIntegrator((1e9 * t).astype(np.int64), w)
    tq = np.linspace(0.05, 1.9, 777)                          # between samples too
    ang = so3_log(g.rotation_s(tq))[:, 2]
    assert abs(_lag_ms(ang, tq, A, f)) < 0.05, _lag_ms(ang, tq, A, f)
    zoh = np.r_[0.0, np.cumsum(w[:-1, 2] / hz)]               # negative control: zero-order hold
    assert abs(_lag_ms(zoh, t, A, f) - 0.5e3 / hz) < 0.1, _lag_ms(zoh, t, A, f)
