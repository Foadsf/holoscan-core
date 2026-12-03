"""Flash interleave: the twin's model of the app's flash extras and report fields, and the phase-0 analysers in
holoscan_core.flash on synthetic captures whose answer is known."""
from __future__ import annotations

import json

import numpy as np
import pytest

from holoscan_core import flash
from holoscan_core.capture import FLAG_AE_LOCKED, FLAG_FLASH_FIRED, FLAG_TORCH, CaptureWriter, FrameHeader, load_capture
from holoscan_core.twin_app import (capture_mode, flash_controls, flash_lit, flash_report, flash_row_weights,
                                    scan_params)

# ScanRunner.flashReport keys (app), so the twin's report has the same fields
APP_FLASH_REPORT_KEYS = {"mode", "period", "lit_phase", "tonemap_requested", "tonemap_reported", "frames",
                         "lit_requested", "lit_reported", "request_result_mismatch", "fired_on_lit", "fired_on_unlit",
                         "mean_luma_lit_thirds", "mean_luma_unlit_thirds"}


def test_twin_parses_the_flash_extras_like_the_app():
    p = scan_params({"flash": " Interleave ", "flash_period": 9, "tonemap": "linear", "exposure_us": 10000,
                     "iso": 400})
    assert p["flash"] == "interleave" and p["flash_period"] == 8 and p["tonemap"] == "linear"
    assert p["exposure_s"] == pytest.approx(0.01) and p["iso"] == 400
    d = scan_params({})
    assert d["flash"] is None and d["flash_period"] == 4 and d["tonemap"] is None
    assert d["exposure_s"] == pytest.approx(0.004) and d["iso"] == 100  # unchanged defaults
    assert scan_params({"flash": "strobe"})["flash"] is None


def test_interleave_lights_the_first_frame_of_each_burst():
    p = scan_params({"flash": "interleave", "flash_period": 3})
    assert [flash_lit(p, i) for i in range(7)] == [True, False, False, True, False, False, True]
    assert all(flash_lit(scan_params({"flash": "torch"}), i) for i in range(4))
    assert not any(flash_lit(scan_params({}), i) for i in range(4))


def test_twin_switches_the_led_mid_readout_like_the_phone():
    # SM-N950F: on about 6.2 ms after the lit frame starts, off one frame later; top rows dark, next frame's top lit
    p = scan_params({"flash": "interleave", "flash_period": 4, "fps": 30})
    h = 240
    w0, w1 = flash_row_weights(p, 0, h), flash_row_weights(p, 1, h)
    assert w0[0] == 0 and w0[-1] == 1 and 0 < np.argmax(w0 == 1) < h // 3
    assert w1[0] == pytest.approx(1) and w1[-1] == 0 and np.allclose(w0 + w1, 1.0)   # the light moves from one frame to the next
    assert flash_row_weights(p, 2, h) is None and flash_row_weights(p, 3, h) is None
    assert np.allclose(flash_row_weights(p, 4, h), w0)
    assert scan_params({"flash": "interleave", "flash_period": 2})["flash_period"] == 3  # app: FlashPlan.MIN_PERIOD


def test_twin_flash_report_has_the_app_fields():
    p = scan_params({"flash": "interleave", "flash_period": 3})
    img = np.full((30, 40), 50, np.uint8)
    frames = [(0.0, img + (40 if i % 3 == 0 else 0)) for i in range(6)]
    r = flash_report(p, frames)
    assert set(r) == APP_FLASH_REPORT_KEYS
    assert r["lit_requested"] == r["lit_reported"] == 2 and r["request_result_mismatch"] == 0
    assert r["mean_luma_lit_thirds"] == [90.0] * 3 and r["mean_luma_unlit_thirds"] == [50.0] * 3
    assert flash_controls(scan_params({}))["mode"] == "off" and flash_controls(scan_params({}))["period"] == 0


def test_interleave_without_camera_skips_the_stereo_attempt():
    m = capture_mode("SM-N950F", ["0", "2"], scan_params({"flash": "interleave"}))
    assert m["reason"].startswith("flash interleave: recorded on camera 0") and "stereo_probe" not in m


def test_twin_lit_frame_adds_the_torch():
    pytest.importorskip("sim3d")
    from holoscan_core.twin_app import _render_one, build_sim
    p = scan_params({"flash": "interleave", "width": 96, "height": 72, "camera": "0"})
    cfg, cam, traj, _mesh, renderer = build_sim(p)
    t = float(traj.t_start + 0.5)
    _, g0, d0, *_ = _render_one(cfg, cam, renderer, 0, t, lit=False)
    _, g1, d1, *_ = _render_one(cfg, cam, renderer, 0, t, lit=True)
    assert np.array_equal(d0, d1)                      # same instant, same geometry
    diff = g1.astype(float) - g0.astype(float)
    hit = np.asarray(d0).reshape(g0.shape) > 0
    assert diff[hit].mean() > 3.0 and abs(diff[~hit].mean() if (~hit).any() else 0.0) < 1.0
    assert build_sim(scan_params({"width": 96, "height": 72}))[4].flash_renderer is None

# ------------------------------------------------------------------------------------------- synthetic captures
H, W = 96, 128


def write(path, images, lit, exposure_ns=10_000_000, skew_ns=None, t0_ns=1_000_000_000, fps=30.0, iso=100,
          session=None, fired=None):
    w = CaptureWriter(path, "test", json.dumps({"cameras": {}}), json.dumps(session or {}), t0_ns, {})
    skew = skew_ns if skew_ns is not None else 23_000 * (H - 1)
    for i, img in enumerate(images):
        f = FLAG_AE_LOCKED | (FLAG_TORCH if lit[i] else 0) | (FLAG_FLASH_FIRED if (fired or lit)[i] else 0)
        t = t0_ns + int(i * 1e9 / fps)
        h = FrameHeader(t_sensor_ns=t, exposure_ns=exposure_ns, frame_duration_ns=int(1e9 / fps),
                        rolling_shutter_skew_ns=skew, frame_number=i, iso=iso, width=W, height=H, row_stride=W,
                        payload_bytes=W * H, flags=f, t_arrival_ns=t + 50_000_000)
        w.write_frame("0", h, np.ascontiguousarray(img, np.uint8).tobytes(), t + 50_000_000)
    w.close("{}", t0_ns + 10**10)
    return load_capture(path)


def scene(rng, n, period, flash_luma, ambient=60.0, noise=1.5):
    v, u = np.mgrid[0:H, 0:W]
    amb = ambient + 20 * u / W
    beam = flash_luma * np.exp(-((u - W / 2) ** 2 + (v - H / 2) ** 2) / (2 * 60.0 ** 2))
    lit = [i % period == 0 for i in range(n)]
    imgs = [np.clip(np.round(amb + (beam if lit[i] else 0) + rng.normal(0, noise, (H, W))), 0, 255) for i in range(n)]
    return imgs, lit


def test_alternation_and_snr(tmp_path):
    rng = np.random.default_rng(1)
    imgs, lit = scene(rng, 30, 3, 40.0)
    cap = write(tmp_path / "a.mcap", imgs, lit, session={"controls": {"flash": {"period": 3}}})
    a = flash.alternation(cap)
    assert a["lit_flag"] == 10 and a["bright"] == 10 and a["flag_vs_bright_disagree"] == 0
    assert a["lit_gaps"] == [3] and a["first_frames"].startswith("Luu")
    s = flash.snr(cap, roi=0.2)
    assert s["pairs"] == 9  # the last lit frame (27) has unlit neighbours; frame 0 has none before it
    assert s["flash_signal_luma"] == pytest.approx(40.0 * 0.995, rel=0.03)
    assert s["sigma_unlit_px"] == pytest.approx(1.5, rel=0.15)
    assert s["snr_px_measured"] == pytest.approx(40 / (1.5 * np.sqrt(1.5)), rel=0.25)


def test_alternation_catches_a_mislabelled_frame(tmp_path):
    # negative control: the flag says frame 4 is lit but its pixels are not (request not applied)
    rng = np.random.default_rng(2)
    imgs, lit = scene(rng, 12, 3, 40.0)
    lit[4] = True
    a = flash.alternation(write(tmp_path / "b.mcap", imgs, lit))
    assert a["flag_vs_bright_disagree"] == 1


def test_switch_finds_the_mid_readout_led_edge(tmp_path):
    # the LED goes on at row 30 of the lit frame and off at row 30 of the next one (period 4: L s u u)
    rng = np.random.default_rng(3)
    imgs, lit = scene(rng, 24, 4, 60.0)
    v, u = np.mgrid[0:H, 0:W]
    beam = 60.0 * np.exp(-((u - W / 2) ** 2 + (v - H / 2) ** 2) / (2 * 60.0 ** 2))
    for i in range(24):
        if lit[i]:
            imgs[i][:30] -= np.round(beam[:30])
        elif i > 0 and lit[i - 1]:
            imgs[i][:30] += np.round(beam[:30])
    cap = write(tmp_path / "s.mcap", imgs, lit, exposure_ns=1_000_000, skew_ns=50_000 * (H - 1))
    r = flash.switch(cap)
    assert r["half_on_row_median"] == 30 and r["half_off_row_next_frame_median"] == 30
    assert r["led_half_on_ms_after_frame_start"]["median"] == pytest.approx(30 * 0.05 + 0.5, abs=1e-3)
    assert r["spill_rows_next_frame_frac"] == pytest.approx(30 / H, abs=0.01)
    # negative control: period 2 leaves no clean unlit frame to compare with
    imgs2, lit2 = scene(rng, 12, 2, 60.0)
    assert "error" in flash.switch(write(tmp_path / "s2.mcap", imgs2, lit2))

def test_linearity_through_the_origin(tmp_path):
    caps = []
    for k, e_ms in enumerate([2.5, 5.0, 10.0]):
        rng = np.random.default_rng(10 + k)
        imgs, lit = scene(rng, 12, 2, 8.0 * e_ms, ambient=6.0 * e_ms)
        caps.append(write(tmp_path / f"l{k}.mcap", imgs, lit, exposure_ns=int(e_ms * 1e6)))
    r = flash.linearity(caps)
    assert r["rel_residual_max"] < 0.05 and abs(r["free_line_intercept_luma"]) < 1.5


def test_linearity_detects_a_tone_curve(tmp_path):
    # negative control: a gamma-encoded signal is not proportional to exposure
    caps = []
    for k, e_ms in enumerate([2.5, 5.0, 10.0]):
        rng = np.random.default_rng(20 + k)
        imgs, lit = scene(rng, 12, 2, 8.0 * e_ms, ambient=6.0 * e_ms, noise=0.5)
        imgs = [255 * (im / 255.0) ** (1 / 2.2) for im in imgs]
        caps.append(write(tmp_path / f"g{k}.mcap", imgs, lit, exposure_ns=int(e_ms * 1e6)))
    assert flash.linearity(caps)["rel_residual_max"] > 0.1


def flicker_frames(rng, n, exp_s, row_s, amp=0.05, f=100.0, fps=30.0):
    """Unlit frames of a scene under 100 Hz flicker: each row integrates 1 + amp * sin over its exposure."""
    imgs = []
    for i in range(n):
        t_row = i / fps + np.arange(H) * row_s
        ph = 2 * np.pi * f
        mean = 1 + amp * (np.cos(ph * t_row) - np.cos(ph * (t_row + exp_s))) / (ph * exp_s)
        imgs.append(np.clip(np.round(100 * mean[:, None] + rng.normal(0, 0.5, (H, W))), 0, 255))
    return imgs


def test_flicker_cancels_at_a_whole_number_of_periods(tmp_path):
    row = 100e-6
    out = {}
    for name, exp_s in (("short", 0.002), ("whole", 0.010)):
        imgs = flicker_frames(np.random.default_rng(5), 12, exp_s, row)
        cap = write(tmp_path / f"{name}.mcap", imgs, [False] * 12, exposure_ns=int(exp_s * 1e9),
                    skew_ns=int(row * 1e9 * (H - 1)))
        out[name] = flash.flicker(cap)
    assert out["short"]["diff_amplitude_rel_to_ambient"] > 0.01
    assert out["whole"]["diff_amplitude_rel_to_ambient"] < 0.002
    assert out["whole"]["exposure_in_flicker_periods"] == pytest.approx(1.0)


def test_rsbands_recovers_latency_rise_and_row_time(tmp_path):
    rng = np.random.default_rng(7)
    freq, duty, lat, rise, fall = 400.0, 0.5, 300e-6, 50e-6, 20e-6
    row_true, exp_s = 80e-6, 60e-6
    t0 = 1.0
    n_cycles = int(1.2 * freq)
    due = t0 + np.repeat(np.arange(n_cycles) / freq, 2) + np.tile([0.0, duty / freq], n_cycles)
    level = np.tile([5, 0], n_cycles)
    log = tmp_path / "led.log"
    with open(log, "w") as fh:
        fh.write(f"# ledpulse path=x level=5 freq_hz={freq} duty={duty} rt=1\n")
        for d, lv in zip(due, level):
            ns = int(d * 1e9)
            fh.write(f"{ns} {ns + 2000} {ns + 12000} {lv}\n")
    t_write = due + 12e-6  # the analyser takes the switch at the end of the write (t_after) plus the latency
    imgs, lit = [], []
    for i in range(40):
        ts = 0.85 + i / 30.0
        T = ts + np.arange(H)[:, None] * row_true + (np.arange(16) + 0.5)[None, :] / 16 * exp_s
        wave = flash.led_waveform(T, t_write[level > 0] + lat, t_write[level == 0] + lat, rise, fall).mean(1)
        imgs.append(np.clip(np.round(50 + 80 * wave[:, None] + rng.normal(0, 1.0, (H, W))), 0, 255))
        lit.append(False)
    cap = write(tmp_path / "rs.mcap", imgs, lit, exposure_ns=int(exp_s * 1e9), t0_ns=850_000_000,
                skew_ns=int(row_true / 0.9 * 1e9 * (H - 1)))
    r = flash.rsbands(cap, log, clock_offset_ns=0)
    assert r["frames_fitted"] >= 30
    assert r["row_time_us_fitted"] == pytest.approx(80.0, rel=0.02)
    assert r["latency_us"] == pytest.approx(300.0, abs=60.0)
    assert r["rise_tau_us"] == pytest.approx(50.0, rel=0.6)
    assert r["amplitude_fraction"] == pytest.approx(1.0, rel=0.1)
    assert r["row_lit_level_luma_median"] == pytest.approx(80.0, rel=0.1)
    assert r["write_duration_us"]["median"] == pytest.approx(10.0)
    assert r["rows_fully_on_frac"] > 0.3 and r["rows_fully_off_frac"] > 0.3
