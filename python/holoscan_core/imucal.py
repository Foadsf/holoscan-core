"""IMU calibration from an `imulog` capture (no camera).

Two measurements, both from one phone lying still:

* Allan deviation of each gyro and accelerometer axis. It gives the white-noise density (the -1/2 slope read at
  tau = 1 s) and the bias instability (the curve's floor / 0.664). Log for about an hour, phone flat and untouched.
* Six-face accelerometer fit: per-axis scale factor k and bias b such that |diag(k) (a - b)| = g on every static
  pose. Put the phone on each of its six faces (screen up, screen down, each long edge, each short edge) for at
  least 5 s, in one log. One pose alone cannot tell a scale factor from a bias along gravity; six poses can.

    python -m holoscan_core.imucal imu_<run>.mcap [--g 9.812] [--json out.json]
"""
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field

import numpy as np

from .capture import load_capture

G_DEFAULT = 9.80665


def allan_deviation(x: np.ndarray, rate_hz: float, n_tau: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of a rate signal x (one axis), at log-spaced cluster sizes.
    Returns (tau_s, adev)."""
    x = np.asarray(x, float)
    n = len(x)
    theta = np.concatenate([[0.0], np.cumsum(x)]) / rate_hz  # integrated signal
    m_all = np.unique(np.logspace(0, np.log10(max(n // 9, 1)), n_tau).astype(int))
    tau, adev = [], []
    for m in m_all:
        t = m / rate_hz
        d = theta[2 * m:] - 2 * theta[m:-m] + theta[:-2 * m]
        if len(d) < 2:
            break
        tau.append(t)
        adev.append(np.sqrt(np.mean(d * d) / (2 * t * t)))
    return np.asarray(tau), np.asarray(adev)


@dataclass
class AllanAxis:
    noise_density: float      # units/sqrt(Hz): white-noise line read at tau = 1 s
    bias_instability: float   # units: min(adev) / 0.664
    tau_min_s: float          # where the floor is
    span_s: float             # record length


def allan_axis(x: np.ndarray, rate_hz: float) -> AllanAxis:
    tau, ad = allan_deviation(x, rate_hz)
    # white noise: adev = N / sqrt(tau); fit N on the short-tau end (tau <= 0.1 s, at least 3 points)
    sel = tau <= max(0.1, tau[min(2, len(tau) - 1)])
    n_d = float(np.exp(np.mean(np.log(ad[sel]) + 0.5 * np.log(tau[sel]))))
    i = int(np.argmin(ad))
    return AllanAxis(n_d, float(ad[i] / 0.664), float(tau[i]), len(x) / rate_hz)


def static_segments(t_ns: np.ndarray, acc: np.ndarray, gyro_t_ns: np.ndarray | None, gyro: np.ndarray | None,
                    win_s: float = 1.0, min_s: float = 3.0, acc_std: float = 0.05, gyro_max: float = 0.03
                    ) -> list[tuple[int, int]]:
    """Index ranges [i0, i1) of acc that stay still for at least min_s (per window of win_s: accel std below
    acc_std on every axis and, when a gyro is given, mean |omega| below gyro_max)."""
    t = (t_ns - t_ns[0]) / 1e9
    edges = np.arange(0.0, t[-1] + win_s, win_s)
    idx = np.searchsorted(t, edges)
    still = []
    for a, b in zip(idx[:-1], idx[1:]):
        ok = b - a >= 10 and bool(np.all(acc[a:b].std(0) < acc_std))
        if ok and gyro is not None and gyro_t_ns is not None:
            g0, g1 = np.searchsorted(gyro_t_ns, [t_ns[a], t_ns[b - 1]])
            ok = g1 > g0 and float(np.linalg.norm(gyro[g0:g1], axis=1).mean()) < gyro_max
        still.append((ok, a, b))
    segs, cur = [], None
    for ok, a, b in still:
        if ok:
            cur = (cur[0], b) if cur else (a, b)
        elif cur:
            segs.append(cur)
            cur = None
    if cur:
        segs.append(cur)
    # trim a window off each end (the hand arriving / leaving), keep the long ones
    out = []
    for a, b in segs:
        if (t[b - 1] - t[a]) >= min_s + 2 * win_s:
            a2, b2 = np.searchsorted(t, [t[a] + win_s, t[b - 1] - win_s])
            out.append((int(a2), int(b2)))
    return out


@dataclass
class SixFace:
    k: list[float]                 # per-axis scale factor (multiply)
    b: list[float]                 # per-axis bias, m/s^2 (subtract first)
    rms_before: float              # rms of |a| - g over the poses, raw
    rms_after: float               # after the fit
    poses: int
    pose_means: list[list[float]] = field(default_factory=list)
    axis_coverage: list[float] = field(default_factory=list)  # per axis: max |mean a| / g over poses, both signs
    ok: bool = False
    note: str = ""


def six_face_fit(means: np.ndarray, g: float) -> SixFace:
    """Fit k, b with |diag(k)(a - b)| = g over the static pose means (Gauss-Newton, 6 unknowns)."""
    means = np.asarray(means, float)
    p = np.concatenate([np.ones(3), np.zeros(3)])

    def resid(p):
        v = p[:3] * (means - p[3:])
        return np.linalg.norm(v, axis=1) - g

    for _ in range(50):
        r = resid(p)
        J = np.empty((len(means), 6))
        eps = 1e-6
        for j in range(6):
            q = p.copy()
            q[j] += eps
            J[:, j] = (resid(q) - r) / eps
        dp, *_ = np.linalg.lstsq(J, -r, rcond=None)
        p = p + dp
        if np.max(np.abs(dp)) < 1e-10:
            break
    cov = [max(float(np.max(means[:, i])), 0) / g + max(float(-np.min(means[:, i])), 0) / g for i in range(3)]
    before = float(np.sqrt(np.mean((np.linalg.norm(means, axis=1) - g) ** 2)))
    after = float(np.sqrt(np.mean(resid(p) ** 2)))
    # each axis needs gravity along it in both directions to separate its k from its b
    ok = len(means) >= 6 and all(c > 1.6 for c in cov)
    note = "" if ok else "need >= 6 static poses with gravity along +/- each axis (cover per axis > 1.6)"
    return SixFace(p[:3].tolist(), p[3:].tolist(), before, after, len(means), means.tolist(), cov, ok, note)


def calibrate(path: str, g: float = G_DEFAULT) -> dict:
    cap = load_capture(path)
    S = {int(k): np.asarray(v, dtype=np.float64) for k, v in cap.sensors.items()}
    T = {int(k): cap.sensor_times(int(k)) for k in S}
    out: dict = {"capture": path, "g": g, "streams": {}}
    for typ, a in sorted(S.items()):
        if len(a) < 10:
            continue
        t = T[typ]
        dt = float(np.median(np.diff(t)))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"stream {typ}: sensor timestamps are not strictly increasing "
                             f"(median interval {dt} ns)")
        rate = 1e9 / dt
        out["streams"][typ] = {"n": int(len(a)), "rate_hz": rate, "span_s": float((t[-1] - t[0]) / 1e9)}
    acc_t = next((t for t in (35, 1) if t in S), None)
    gyr_t = next((t for t in (16, 4) if t in S), None)
    allan = {}
    for typ, unit in ((gyr_t, "rad/s"), (acc_t, "m/s^2")):
        if typ is None or len(S[typ]) < 10:
            continue
        a = S[typ]
        t = T[typ]
        dt = float(np.median(np.diff(t)))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"stream {typ}: sensor timestamps are not strictly increasing "
                             f"(median interval {dt} ns)")
        rate = 1e9 / dt
        allan[typ] = {"unit": unit, "axes": [asdict(allan_axis(a[:, 2 + i], rate)) for i in range(3)]}
    out["allan"] = allan
    if acc_t is not None and len(S[acc_t]) > 0:
        a = S[acc_t]
        ta = T[acc_t]
        acc = a[:, 2:5]
        gt, gy = None, None  # bias-corrected gyro for the stillness test
        if 4 in S:
            gt, gy = T[4], S[4][:, 2:5]
        elif 16 in S:
            gt, gy = T[16], S[16][:, 2:5] - S[16][:, 5:8]
        segs = static_segments(ta, acc, gt, gy)
        means = np.array([acc[i0:i1].mean(0) for i0, i1 in segs]) if segs else np.zeros((0, 3))
        out["static_poses"] = [{"t0_s": float((ta[i0] - ta[0]) / 1e9), "t1_s": float((ta[i1 - 1] - ta[0]) / 1e9),
                                "mean": m.tolist(), "norm": float(np.linalg.norm(m))} for (i0, i1), m in zip(segs, means)]
        if len(means) >= 1:
            out["norm_over_g"] = float(np.mean(np.linalg.norm(means, axis=1)) / g)
        if len(means) >= 2:
            out["six_face"] = asdict(six_face_fit(means, g))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("capture")
    ap.add_argument("--g", type=float, default=G_DEFAULT, help="local gravity, m/s^2 (default standard g)")
    ap.add_argument("--json", help="write the result here")
    a = ap.parse_args(argv)
    r = calibrate(a.capture, a.g)
    s = json.dumps(r, indent=2, default=float)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(s)
    print(s if not a.json else json.dumps({k: r[k] for k in r if k in ("norm_over_g", "six_face", "allan")},
                                          indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
