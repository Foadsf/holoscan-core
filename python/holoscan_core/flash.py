"""Flash (rear LED) as a sensor: phase-0 measurements on interleaved captures (docs/studies/flash.md).

A scan with ``flash=interleave`` lights one frame in ``period`` (header flag bit 0, from the capture result's
FLASH_MODE) at a manual exposure. On a still phone each lit frame minus the mean of its unlit neighbours is the
flash-only image: the room light cancels, the LED's contribution stays. Everything here works on the luma (Y) plane,
which is linear in scene radiance only when the scan used ``tonemap=linear`` (checked by ``linearity``).

    python -m holoscan_core.flash alternation scan_R.mcap
    python -m holoscan_core.flash switch scan_R.mcap
    python -m holoscan_core.flash snr scan_R.mcap [--roi 0.2]
    python -m holoscan_core.flash linearity scan_A.mcap scan_B.mcap ...
    python -m holoscan_core.flash flicker scan_R.mcap
    python -m holoscan_core.flash beam scan_R.mcap --distance-m 0.5 --profile profiles/sm-n950f-measured.json
    python -m holoscan_core.flash rsbands scan_R.mcap ledpulse.log

Each prints one JSON object.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .capture import FLAG_FLASH_FIRED, FLAG_TORCH, Capture, load_capture

MAINS_HZ = 50.0  # the flicker is at twice this


def lit_mask(cap: Capture) -> np.ndarray:
    return np.array([bool(f.header.flags & FLAG_TORCH) for f in cap.frames])


def frame_luma(cap: Capture) -> np.ndarray:
    """Mean luma of each frame by row third (N, 3), top first."""
    out = np.empty((len(cap.frames), 3))
    for i, f in enumerate(cap.frames):
        h = f.image.shape[0]
        for b in range(3):
            out[i, b] = f.image[b * h // 3:(b + 1) * h // 3].mean()
    return out


def two_level_split(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Otsu threshold of a 1-D sample (the brightness that best splits it into two groups) and the bright mask."""
    s = np.sort(x)
    if len(s) == 0:
        raise ValueError("two_level_split needs at least one sample")
    best, thr = -1.0, float(s[0])
    for k in range(1, len(s)):
        a, b = s[:k], s[k:]
        between = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if between > best:
            best, thr = between, 0.5 * (s[k - 1] + s[k])
    return thr, x > thr


def alternation(cap: Capture) -> dict[str, Any]:
    """Phase 0.1: does bit 0 (and FLASH_STATE) match the frame's brightness, on every frame and in every row third?

    A frame is "bright" by a two-level split of its mean luma. Where in the readout the LED switches is ``switch``'s
    job (the row thirds are reported, but a scene's own light differs from third to third)."""
    lit = lit_mask(cap)
    fired = np.array([bool(f.header.flags & FLAG_FLASH_FIRED) for f in cap.frames])
    if not len(lit):
        return {"error": "no frames"}
    y = frame_luma(cap)
    thr, bright = two_level_split(y.mean(1))
    seq = "".join("L" if v else "u" for v in lit[:24])
    period = cap.session.get("controls", {}).get("flash", {}).get("period")
    lit_idx = np.flatnonzero(lit)
    gaps = np.diff(lit_idx) if len(lit_idx) > 1 else np.array([])
    return {"frames": len(lit), "lit_flag": int(lit.sum()), "fired_flag": int(fired.sum()), "bright": int(bright.sum()),
            "threshold_luma": round(thr, 2), "flag_vs_bright_disagree": int((lit != bright).sum()),
            "fired_vs_flag_disagree": int((fired != lit).sum()),
            "lit_mean_luma_thirds": np.round(y[lit].mean(0), 2).tolist() if lit.any() else None,
            "unlit_mean_luma_thirds": np.round(y[~lit].mean(0), 2).tolist() if (~lit).any() else None,
            "period_session": period, "lit_gaps": sorted(set(int(g) for g in gaps)),
            "first_frames": seq, "exposure_ns": sorted(set(int(f.header.exposure_ns) for f in cap.frames)),
            "iso": sorted(set(int(f.header.iso) for f in cap.frames))}


def flash_pairs(cap: Capture) -> list[tuple[int, int, int]]:
    """(lit, unlit before, unlit after) index triples: the nearest unlit frame on each side, at most 3 frames away."""
    lit = lit_mask(cap)
    out = []
    for i in np.flatnonzero(lit):
        a = next((j for j in range(i - 1, max(-1, i - 4), -1) if not lit[j]), None)
        b = next((j for j in range(i + 1, min(len(lit), i + 4)) if not lit[j]), None)
        if a is not None and b is not None:
            out.append((int(i), a, b))
    return out


def switch(cap: Capture) -> dict[str, Any]:
    """When in the readout the HAL switches the LED: the row where each lit frame reaches half its full flash (on) and
    where the next frame drops below half (off), against clean unlit frames (neither lit nor right after a lit one).
    Times are from the start of the first active-array row's exposure (a stream of another aspect is a centre crop,
    as pipeline.apply_crop_timing), at the half level of the row's exposure window: on = crop offset + row x row time
    + exposure / 2. Needs flash_period >= 3."""
    lit = lit_mask(cap)
    P = np.array([f.image.mean(1) for f in cap.frames])
    clean = [k for k in range(1, len(lit)) if not lit[k] and not lit[k - 1]]
    if not clean or not lit.any():
        return {"error": "needs lit frames and clean unlit frames (flash_period >= 3)"}
    ref = P[clean].mean(0)
    h0 = cap.frames[0].header
    h, w = h0.height, h0.width
    aa = cap.device.get("cameras", {}).get(cap.frames[0].camera_id, {}).get("active_array")
    W0, H0 = (aa[2] - aa[0], aa[3] - aa[1]) if aa and len(aa) == 4 else (w, h)
    band = min(1.0, (h / w) / (H0 / W0))  # stream rows as a fraction of the active rows (centre crop)
    skew_ms = h0.rolling_shutter_skew_ns * 1e-6
    row_ms, first_ms = skew_ms * band / max(1, h - 1), skew_ms * (1 - band) / 2
    on_rows, off_rows = [], []
    for i in np.flatnonzero(lit):
        if i + 1 >= len(lit):
            continue
        d, d1 = P[i] - ref, P[i + 1] - ref
        full = float(np.median(d[int(0.6 * h):int(0.8 * h)]))
        if full < 5:
            continue
        # np.argmax returns 0 when nothing crosses: only record a row when the crossing actually happens, so a
        # dim or mistimed flash is skipped instead of reported as an instant switch at row 0.
        if np.any(d > 0.5 * full) and np.any(d1 < 0.5 * full):
            on_rows.append(int(np.argmax(d > 0.5 * full)))
            off_rows.append(int(np.argmax(d1 < 0.5 * full)))
    if not on_rows or not off_rows:
        return {"error": "no lit frame with a clear on/off switch (LED never reaches half level, or never drops "
                        "below it in the next frame)"}
    e_ms = h0.exposure_ns * 1e-6
    on_ms = first_ms + np.array(on_rows) * row_ms + e_ms / 2
    off_ms = first_ms + np.array(off_rows) * row_ms + e_ms / 2
    return {"lit_frames": len(on_rows), "rows": h, "row_time_us": round(row_ms * 1e3, 3),
            "first_stream_row_ms": round(first_ms, 3), "exposure_ms": round(e_ms, 3),
            "half_on_row_median": float(np.median(on_rows)), "half_off_row_next_frame_median": float(np.median(off_rows)),
            "led_half_on_ms_after_frame_start": {"median": round(float(np.median(on_ms)), 3),
                                                 "std": round(float(np.std(on_ms)), 3)},
            "led_half_off_ms_after_next_frame_start": {"median": round(float(np.median(off_ms)), 3),
                                                       "std": round(float(np.std(off_ms)), 3)},
            "spill_rows_next_frame_frac": round(float(np.median(off_rows)) / h, 3)}


def flash_only(cap: Capture, i: int, a: int, b: int) -> np.ndarray:
    """Lit frame minus the time-interpolated ambient of its unlit neighbours (still phone: no warping), float."""
    ta, tb, ti = (cap.frames[k].header.t_sensor_ns for k in (a, b, i))
    w = (ti - ta) / (tb - ta) if tb != ta else 0.5
    amb = (1 - w) * cap.frames[a].image.astype(np.float64) + w * cap.frames[b].image.astype(np.float64)
    return cap.frames[i].image.astype(np.float64) - amb


def central_roi(shape: tuple[int, int], frac: float) -> tuple[slice, slice]:
    h, w = shape
    dh, dw = max(1, int(h * frac / 2)), max(1, int(w * frac / 2))
    return slice(h // 2 - dh, h // 2 + dh), slice(w // 2 - dw, w // 2 + dw)


def snr(cap: Capture, roi: float = 0.2) -> dict[str, Any]:
    """Phase 0.3: flash-only signal over its noise in a central ROI.

    Per-pixel noise of one unlit frame comes from consecutive unlit pairs (var(u1 - u2) / 2); one flash-only pixel
    (lit minus the mean of two unlit) then has variance sigma^2 * (1 + 1/2) when the lit frame's noise is like the
    unlit one's (an upper bound on the SNR: shot noise grows with the light). The measured spread of the flash-only
    pixels across lit frames is reported too, and is the number to trust."""
    pairs = flash_pairs(cap)
    if not pairs:
        return {"error": "no lit frame with unlit neighbours on both sides"}
    lit = lit_mask(cap)
    r = central_roi(cap.frames[0].image.shape, roi)
    fo = np.stack([flash_only(cap, *p)[r] for p in pairs])
    un = [k for k in range(len(lit) - 1) if not lit[k] and not lit[k + 1]]
    d = np.stack([cap.frames[k].image[r].astype(np.float64) - cap.frames[k + 1].image[r] for k in un]) if un else None
    sigma_unlit = float(np.sqrt(np.mean(d.var(axis=0)) / 2)) if d is not None and len(d) > 1 else float("nan")
    signal = float(fo.mean())
    temporal = float(np.sqrt(np.mean(fo.var(axis=0)))) if len(fo) > 1 else float("nan")
    lit_max = float(max(cap.frames[p[0]].image[r].max() for p in pairs))
    return {"pairs": len(pairs), "roi_frac": roi, "flash_signal_luma": round(signal, 3),
            "ambient_luma": round(float(np.mean([cap.frames[p[1]].image[r].mean() for p in pairs])), 3),
            "sigma_unlit_px": round(sigma_unlit, 3), "sigma_flash_only_px_measured": round(temporal, 3),
            "snr_px_measured": round(signal / temporal, 2) if temporal > 0 else None,
            "snr_px_from_unlit_noise": round(signal / (sigma_unlit * math.sqrt(1.5)), 2) if sigma_unlit > 0 else None,
            "lit_max_luma": lit_max, "saturated": lit_max >= 254,
            "exposure_ns": int(cap.frames[pairs[0][0]].header.exposure_ns), "iso": int(cap.frames[pairs[0][0]].header.iso)}


def linearity(caps: list[Capture], roi: float = 0.2, max_exposure_ms: float | None = None) -> dict[str, Any]:
    """Phase 0.2: flash-only signal against exposure x ISO over several still captures of the same scene.

    Linear radiometry means signal = k * exposure * ISO through the origin. Reports the fit, its relative residuals
    and the intercept of a free line (a black-level or tone-curve offset shows there). Captures above max_exposure_ms
    are listed but not fitted (on the SM-N950F the LED is on for one frame period from mid-readout, so a long exposure
    leaves the central rows partly unlit)."""
    rows, excluded = [], []
    for c in caps:
        if not c.frames:
            continue
        if max_exposure_ms is not None and c.frames[0].header.exposure_ns * 1e-6 > max_exposure_ms:
            excluded.append(str(c.path.name))
            continue
        s = snr(c, roi)
        if "error" in s:
            continue
        rows.append((s["exposure_ns"] * 1e-6 * s["iso"] / 100.0, s["flash_signal_luma"], s["ambient_luma"],
                     s["saturated"], str(c.path.name)))
    if len(rows) < 2:
        return {"error": "need two or more interleaved captures with lit frames"}
    x = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    xx = float(x @ x)
    if xx == 0.0 or not np.isfinite(xx) or float(np.ptp(x)) == 0.0:
        return {"error": "exposure x ISO is zero or constant across the captures: cannot fit a line through the origin"}
    k = float(x @ y / xx)
    slope, icpt = np.polyfit(x, y, 1)
    rel = (y - k * x) / np.maximum(y, 1e-9)
    return {"points": [{"exposure_ms_x_iso_100": round(r[0], 4), "flash_luma": r[1], "ambient_luma": r[2],
                        "saturated": r[3], "capture": r[4]} for r in rows],
            "excluded_above_max_exposure": excluded, "k_luma_per_ms_iso100": round(k, 4), "rel_residual_max": round(float(np.max(np.abs(rel))), 4),
            "free_line_slope": round(float(slope), 4), "free_line_intercept_luma": round(float(icpt), 3)}


def row_time_ns(cap: Capture, i: int = 0) -> float:
    h = cap.frames[i].header
    return h.rolling_shutter_skew_ns / max(1, h.height - 1)


def flicker(cap: Capture, mains_hz: float = MAINS_HZ) -> dict[str, Any]:
    """Phase 0.5: 2 x mains flicker in the unlit frames and in unlit-minus-unlit differences.

    Rows are exposed one row time apart, so flicker appears as horizontal bands whose phase moves from frame to frame
    (30 fps is not a divisor of 100 Hz). The 2 x mains sinusoid is fitted, with the header's row time, to the
    difference of consecutive unlit row profiles: the static scene cancels there (a single frame's profile is mostly
    the scene's own vertical structure), and what is left is the error flicker leaves in a flash-only image. An
    exposure of a whole number of flicker periods integrates the flicker away."""
    lit = lit_mask(cap)
    f = 2 * mains_hz
    if not len(lit):
        return {"error": "no frames"}
    dt = row_time_ns(cap) * 1e-9
    h = cap.frames[0].image.shape[0]
    t = np.arange(h) * dt
    A = np.stack([np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t), np.ones(h)], 1)

    def amp(profile: np.ndarray) -> float:
        c, *_ = np.linalg.lstsq(A, profile, rcond=None)
        return float(np.hypot(c[0], c[1]))

    unl = [k for k in range(len(lit)) if not lit[k]]
    if not unl:
        return {"error": "no unlit frames"}
    prof = {k: cap.frames[k].image.mean(1) for k in unl}
    diffs = [prof[k] - prof[k + 1] for k in unl if k + 1 in prof]
    a_diff = [amp(d) for d in diffs]
    mean_luma = float(np.mean([prof[k].mean() for k in unl]))
    exp_s = cap.frames[0].header.exposure_ns * 1e-9
    return {"flicker_hz": f, "row_time_us": round(dt * 1e6, 3), "exposure_ms": round(exp_s * 1e3, 4),
            "exposure_in_flicker_periods": round(exp_s * f, 3), "unlit_frames": len(unl),

            "diff_amplitude_luma_median": round(float(np.median(a_diff)), 4) if a_diff else None,
            # Black unlit frames have no ambient to relate the amplitude to: report None, not inf.
            "diff_amplitude_rel_to_ambient": round(float(np.median(a_diff)) / mean_luma, 5)
            if a_diff and mean_luma > 0 else None,
            "ambient_luma": round(mean_luma, 2)}


def angle_map(shape: tuple[int, int], fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Angle (rad) of each pixel's ray from the optical axis (pinhole, no distortion)."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    x, y = (u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy
    return np.arctan(np.hypot(x, y))


def intrinsics_for(cap: Capture, profile: dict | None) -> tuple[float, float, float, float]:
    f = cap.frames[0]
    h = f.header
    if h.fx > 0:
        return h.fx, h.fy, h.cx, h.cy
    cam = (profile or {}).get("cameras", {}).get(f.camera_id, {})
    if cam.get("fx") and cam.get("width"):
        s = h.width / float(cam["width"])  # profile intrinsics at its own size; same aspect assumed
        return cam["fx"] * s, cam["fy"] * s, cam["cx"] * s, cam["cy"] * s
    raise ValueError("no intrinsics in the frame headers or the profile")


def beam(cap: Capture, distance_m: float, profile: dict | None = None, bins_deg: float = 2.0) -> dict[str, Any]:
    """Phase 0.4: the LED's angular profile from a flat matte wall facing the phone square on at distance_m.

    For a Lambertian wall at distance d perpendicular to the axis, a pixel at ray angle theta sees the wall at range
    d / cos(theta), lit at incidence theta and viewed at theta: flash luma = rho * E(theta) * cos(theta) / (d /
    cos theta)^2 * (camera vignetting V(theta)). The reported profile divides out the geometric cos^3 and leaves
    E(theta) * V(theta) / E(0), the beam times the lens's own falloff; the camera's vignetting is measured
    separately with the flash off on the same wall (ambient image, also reported). center_luma_x_d2 should be the
    same at every distance if the falloff is inverse-square."""
    pairs = flash_pairs(cap)
    if not pairs:
        return {"error": "no lit frame with unlit neighbours on both sides"}
    fo = np.mean([flash_only(cap, *p) for p in pairs], axis=0)
    amb = np.mean([cap.frames[p[1]].image.astype(np.float64) for p in pairs], axis=0)
    fx, fy, cx, cy = intrinsics_for(cap, profile)
    th = angle_map(fo.shape, fx, fy, cx, cy)
    geo = np.cos(th) ** 3
    deg = np.degrees(th)
    edges = np.arange(0, deg.max() + bins_deg, bins_deg)
    prof, ambp = [], []
    c0 = float(np.median(fo[deg < bins_deg])) if (deg < bins_deg).any() else float("nan")
    a0 = float(np.median(amb[deg < bins_deg])) if (deg < bins_deg).any() else float("nan")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (deg >= lo) & (deg < hi)
        if m.sum() < 50:
            continue
        prof.append([round(0.5 * (lo + hi), 2), round(float(np.median(fo[m] / geo[m])) / c0, 4)])
        ambp.append([round(0.5 * (lo + hi), 2), round(float(np.median(amb[m])) / a0, 4)])
    return {"distance_m": distance_m, "pairs": len(pairs), "center_flash_luma": round(c0, 3),
            "center_luma_x_d2": round(c0 * distance_m ** 2, 4), "center_ambient_luma": round(a0, 3),
            "beam_x_vignetting_vs_deg": prof, "ambient_vs_deg": ambp,
            "exposure_ns": int(cap.frames[pairs[0][0]].header.exposure_ns), "iso": int(cap.frames[pairs[0][0]].header.iso)}


# ---------------------------------------------------------------------------------------------- rolling shutter
def read_ledlog(path: str | Path) -> tuple[dict[str, str], np.ndarray]:
    """ledpulse's log: header fields and rows (t_req, t_before, t_after, level) in BOOTTIME ns.

    Every data row must have exactly 4 integers; a malformed line is a ValueError naming the line, not a raw
    int()/reshape failure downstream."""
    meta: dict[str, str] = {}
    rows = []
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("#"):
            meta.update(kv.split("=", 1) for kv in line[1:].split() if "=" in kv)
        elif line.strip():
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"{path}:{ln}: ledlog row needs 4 integers, got {len(parts)}: {line!r}")
            try:
                rows.append([int(v) for v in parts])
            except ValueError as e:
                raise ValueError(f"{path}:{ln}: ledlog row is not integers: {line!r}") from e
    return meta, np.array(rows, dtype=np.int64).reshape(-1, 4)


def led_waveform(t: np.ndarray, t_on: np.ndarray, t_off: np.ndarray, rise_s: float, fall_s: float) -> np.ndarray:
    """LED output (0-1) at times t (any shape) for switching events with first-order rise and fall time constants."""
    ev_t = np.concatenate([t_on, t_off])
    ev_on = np.concatenate([np.ones(len(t_on), bool), np.zeros(len(t_off), bool)])
    order = np.argsort(ev_t, kind="stable")
    ev_t, ev_on = ev_t[order], ev_on[order]
    tau = np.where(ev_on, rise_s, fall_s)
    target = ev_on.astype(np.float64)
    decay = np.exp(-np.diff(ev_t) / np.maximum(tau[:-1], 1e-12))
    start = np.empty(len(ev_t))  # LED level when each event happens
    level = 0.0
    for k in range(len(ev_t)):
        start[k] = level
        if k + 1 < len(ev_t):
            level = target[k] + (level - target[k]) * decay[k]
    k = np.searchsorted(ev_t, t, side="right") - 1
    out = np.zeros(np.shape(t))
    m = k >= 0
    kk = k[m]
    out[m] = target[kk] + (start[kk] - target[kk]) * np.exp(-(t[m] - ev_t[kk]) / np.maximum(tau[kk], 1e-12))
    return out

def rsbands(cap: Capture, log_path: str | Path, clock_offset_ns: int | None = None,
            ref_until_s: float | None = None) -> dict[str, Any]:
    """Phase 0.6: rows of frames recorded while ledpulse square-waves the LED.

    Row r of a frame integrates the LED over [t_sensor + r * row_time, + exposure]. The LED's real switching times are
    the log's write times plus an unknown latency; with a first-order rise and fall, the row profiles (luma minus an
    LED-off reference profile) are fitted for latency, rise and fall time constants, amplitude and the row time.
    Jitter: spread of the logged write durations and of the lateness of each write against its due time. Usable
    lit/unlit row bands: rows whose fitted LED level is within 10 % of fully on or off. The LED-off reference is the
    mean row profile of the frames before ref_until_s (BOOTTIME s; default: 0.1 s before this log's first write), so
    a sequence of pulse trains in one capture can share the frames recorded before the first one."""
    meta, log = read_ledlog(log_path)
    if len(log) < 4:
        return {"error": "ledpulse log has fewer than 4 writes"}
    if not cap.frames:
        return {"error": "no frames in the capture"}
    off = clock_offset_ns if clock_offset_ns is not None else int(cap.session.get("camera_clock_offset_ns", 0) or 0)
    # a sysfs write to the camera flash node is a synchronous I2C transfer (~1 ms on the SM-N950F): the LED is taken
    # to switch when the write returns, plus the fitted latency
    t_write = log[:, 2] * 1e-9
    on_rows, off_rows = log[:, 3] > 0, log[:, 3] == 0
    late_us = (log[:, 1] - log[:, 0]) * 1e-3
    dur_us = (log[:, 2] - log[:, 1]) * 1e-3
    t_lo, t_hi = t_write[0], t_write[-1]
    fr = [f for f in cap.frames if t_lo + 0.05 < (f.header.t_sensor_ns + off) * 1e-9 < t_hi - 0.05]
    if not fr:
        return {"error": "no frame inside the pulse train (clock offset?)",
                "pulse_s": [t_lo, t_hi], "frames_s": [(cap.frames[0].header.t_sensor_ns + off) * 1e-9,
                                                      (cap.frames[-1].header.t_sensor_ns + off) * 1e-9]}
    cut = ref_until_s if ref_until_s is not None else t_lo - 0.1
    before = [f for f in cap.frames if (f.header.t_sensor_ns + off) * 1e-9 < cut]
    if not before:
        return {"error": "no LED-off frame before the pulse train for the reference profile"}
    ref = np.mean([f.image.mean(1) for f in before], axis=0) if before else np.zeros(fr[0].image.shape[0])
    prof = np.stack([f.image.mean(1) - ref for f in fr])
    h = prof.shape[1]
    # the flash's brightness differs from row to row (scene, beam): each row's fully-lit level is its 95th percentile
    # over the frames (the pulses fall at other phases in other frames), and the fit runs on the 0-1 lit fraction
    amp_row = np.percentile(prof, 95, axis=0)
    keep = amp_row > max(4 * float(np.median(np.abs(prof - np.median(prof, 0)))), 0.2 * float(np.median(amp_row)))
    if keep.sum() < 20:
        return {"error": "the pulses left no visible bands (LED not switching?)", "frames": len(fr),
                "profile_rms_luma": round(float(np.sqrt(np.mean(prof ** 2))), 3)}
    prof = prof[:, keep] / amp_row[keep]
    exp_s = fr[0].header.exposure_ns * 1e-9
    t0s = np.array([(f.header.t_sensor_ns + off) * 1e-9 for f in fr])
    rt0 = fr[0].header.rolling_shutter_skew_ns * 1e-9 / max(1, h - 1)

    sub = (np.arange(16) + 0.5) / 16 * exp_s  # midpoint rule over each row's exposure

    rows = np.flatnonzero(keep)

    def model(lat, rise, fall, row_t):
        T = t0s[:, None, None] + rows[None, :, None] * row_t + sub[None, None, :]
        return led_waveform(T, t_write[on_rows] + lat, t_write[off_rows] + lat, rise, fall).mean(-1)

    def fit_amp(m):
        a = float((m * prof).sum() / max((m * m).sum(), 1e-12))
        return a, float(np.sqrt(np.mean((prof - a * m) ** 2)))

    best = None
    try:
        freq_hz = float(meta.get("freq_hz", 1000))
    except (TypeError, ValueError):
        return {"error": f"ledpulse log freq_hz {meta.get('freq_hz')!r} is not a number"}
    if not np.isfinite(freq_hz) or freq_hz <= 0:
        return {"error": f"ledpulse log freq_hz {freq_hz} must be positive"}
    period = 1.0 / freq_hz
    # coarse grid: latency over one period, then rise/fall, then row time around the header's
    for lat in np.linspace(-period, 2 * period, 61):
        a, e = fit_amp(model(lat, 1e-5, 1e-5, rt0))
        if best is None or e < best[0]:
            best = (e, lat, 1e-5, 1e-5, rt0, a)
    for row_t in rt0 * np.linspace(0.7, 1.05, 36):
        for lat in best[1] + np.linspace(-period / 4, period / 4, 11):
            a, e = fit_amp(model(lat, best[2], best[3], row_t))
            if e < best[0]:
                best = (e, lat, best[2], best[3], row_t, a)
    for rise in [3e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3]:
        for fall in [3e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3]:
            a, e = fit_amp(model(best[1], rise, fall, best[4]))
            if e < best[0]:
                best = (e, best[1], rise, fall, best[4], a)
    # polish all four jointly from the grid optimum (time constants in log, so they stay positive)
    from scipy.optimize import minimize

    x0 = np.array([best[1] * 1e6, np.log(best[2] * 1e6), np.log(best[3] * 1e6), best[4] * 1e6])

    def cost(x):
        return fit_amp(model(x[0] * 1e-6, np.exp(x[1]) * 1e-6, np.exp(x[2]) * 1e-6, x[3] * 1e-6))[1]

    res = minimize(cost, x0, method="Nelder-Mead",
                   options={"xatol": 0.05, "fatol": 1e-4, "maxiter": 600, "initial_simplex": np.array(
                       [x0, x0 + [period * 1e6 / 20, 0, 0, 0], x0 + [0, 1.0, 0, 0], x0 + [0, 0, 1.0, 0],
                        x0 + [0, 0, 0, best[4] * 1e6 * 0.01]])})
    if res.fun < best[0]:
        x = res.x
        a, e = fit_amp(model(x[0] * 1e-6, np.exp(x[1]) * 1e-6, np.exp(x[2]) * 1e-6, x[3] * 1e-6))
        best = (e, x[0] * 1e-6, float(np.exp(x[1])) * 1e-6, float(np.exp(x[2])) * 1e-6, x[3] * 1e-6, a)
    e, lat, rise, fall, row_t, a = best
    m = model(lat, rise, fall, row_t)
    usable_on = float(np.mean(m > 0.9))
    usable_off = float(np.mean(m < 0.1))
    return {"ledpulse": meta, "frames_fitted": len(fr), "rows": h, "exposure_us": round(exp_s * 1e6, 2),
            "row_time_us_header": round(rt0 * 1e6, 3), "row_time_us_fitted": round(row_t * 1e6, 3),
            "latency_us": round(lat * 1e6, 1), "rise_tau_us": rise * 1e6, "fall_tau_us": fall * 1e6,
            "rows_used": int(keep.sum()), "amplitude_fraction": round(a, 3), "fit_rms_fraction": round(e, 3),
            "row_lit_level_luma_median": round(float(np.median(amp_row[keep])), 3),
            "profile_rms_fraction": round(float(np.sqrt(np.mean((prof - prof.mean()) ** 2))), 3),
            "write_late_us": {"median": round(float(np.median(late_us)), 2),
                              "p99": round(float(np.percentile(late_us, 99)), 2), "max": round(float(late_us.max()), 2)},
            "write_duration_us": {"median": round(float(np.median(dur_us)), 2),
                                  "p99": round(float(np.percentile(dur_us, 99)), 2), "max": round(float(dur_us.max()), 2)},
            "rows_fully_on_frac": round(usable_on, 3), "rows_fully_off_frac": round(usable_off, 3)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m holoscan_core.flash", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("alternation", "switch", "snr", "flicker"):
        p = sub.add_parser(name)
        p.add_argument("mcap")
        if name == "snr":
            p.add_argument("--roi", type=float, default=0.2)
    p = sub.add_parser("linearity")
    p.add_argument("mcaps", nargs="+")
    p.add_argument("--max-exposure-ms", type=float)
    p = sub.add_parser("beam")
    p.add_argument("mcap")
    p.add_argument("--distance-m", type=float, required=True)
    p.add_argument("--profile")
    p = sub.add_parser("rsbands")
    p.add_argument("mcap")
    p.add_argument("log")
    p.add_argument("--clock-offset-ns", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "linearity":
        out = linearity([load_capture(m) for m in a.mcaps], max_exposure_ms=a.max_exposure_ms)
    else:
        cap = load_capture(a.mcap)
        if a.cmd == "alternation":
            out = alternation(cap)
        elif a.cmd == "switch":
            out = switch(cap)
        elif a.cmd == "snr":
            out = snr(cap, a.roi)
        elif a.cmd == "flicker":
            out = flicker(cap)
        elif a.cmd == "beam":
            prof = json.loads(Path(a.profile).read_text(encoding="utf-8")) if a.profile else None
            out = beam(cap, a.distance_m, prof)
        else:
            out = rsbands(cap, a.log, a.clock_offset_ns)
    json.dump(out, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
