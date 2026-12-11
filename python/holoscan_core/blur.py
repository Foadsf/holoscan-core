"""Host-side motion blur estimate per frame from the gyroscope (the header's gyro_norm_rad_s is NaN in captures).

Rotation by omega during the exposure T smears a point near the image centre by about |omega| f T pixels. Every
row integrates over the same T, so the rolling-shutter readout shears the image (handled by the per-row poses) but
adds no blur: there is deliberately no skew term. Translation blur is ignored (hand speed ~0.1 m/s x 8 ms = 0.8 mm
against metres of depth)."""
from __future__ import annotations

import numpy as np

BLUR_THRESHOLD_PX = 1.0   # frames smeared by more than this are skipped as keyframes when a sharper one exists


def frame_blur_px(gyro, t_sensor_ns: np.ndarray, exposure_s: np.ndarray, f_px: float, t_d: float = 0.0,
                  b_g: np.ndarray | None = None, samples: int = 5) -> np.ndarray:
    """(n,) blur length in pixels: mean over the exposure window of |omega - b_g| * f * exposure."""
    dt = np.diff(gyro.t)
    if len(dt) == 0:
        raise ValueError("frame_blur_px needs at least 2 gyro samples")
    # Rate per gyro interval; a zero-length interval (duplicate timestamp) carries no rotation, so its rate is 0
    # rather than 0/0 = NaN.
    w = np.divide(gyro.theta, dt[:, None], out=np.zeros_like(gyro.theta), where=dt[:, None] != 0)
    if b_g is not None:
        w = w - np.asarray(b_g, dtype=np.float64)
    tm = 0.5 * (gyro.t[:-1] + gyro.t[1:])
    t_arr = np.asarray(t_sensor_ns)
    if np.issubdtype(t_arr.dtype, np.integer):
        t0 = (t_arr.astype(np.int64) - np.int64(gyro.t0_ns)) * 1e-9 + t_d
    else:
        t0 = (t_arr.astype(np.float64) - float(gyro.t0_ns)) * 1e-9 + t_d
    exp = np.asarray(exposure_s, dtype=np.float64)
    ts = t0[:, None] + exp[:, None] * np.linspace(0.0, 1.0, samples)[None, :]
    wi = np.stack([np.interp(ts.ravel(), tm, w[:, k]) for k in range(3)], 1).reshape(len(t0), samples, 3)
    return np.linalg.norm(wi, axis=2).mean(1) * f_px * exp


def blur_from_header(header_gyro_norm: np.ndarray, host_px: np.ndarray, f_px: float, exposure_s: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame blur: the phone's header gyro_norm_rad_s x f x exposure where finite (older captures: NaN),
    else the host-side gyro estimate. Returns (blur_px, from_header mask)."""
    g = np.asarray(header_gyro_norm, dtype=np.float64)
    fin = np.isfinite(g)
    return np.where(fin, np.where(fin, g, 0.0) * f_px * np.asarray(exposure_s), host_px), fin


def blur_stats(blur_px: np.ndarray, thresh_px: float, from_header: np.ndarray | None = None,
               host_px: np.ndarray | None = None) -> dict:
    b = np.asarray(blur_px, dtype=np.float64)
    n_hdr = 0 if from_header is None else int(np.sum(from_header))
    out = {"mean_px": float(b.mean()), "p95_px": float(np.percentile(b, 95)), "max_px": float(b.max()),
           "threshold_px": float(thresh_px), "frames_above_threshold": int((b > thresh_px).sum()),
           "source": ("header gyro_norm_rad_s" if n_hdr == len(b) else
                      "gyro (host-side)" if n_hdr == 0 else "mixed header/host gyro"),
           "frames_from_header": n_hdr}
    if n_hdr and host_px is not None:  # cross-check of the two estimates on the frames that have both
        d = np.abs(b[from_header] - np.asarray(host_px)[from_header])
        out["header_vs_host_median_abs_diff_px"] = float(np.median(d))
    return out
