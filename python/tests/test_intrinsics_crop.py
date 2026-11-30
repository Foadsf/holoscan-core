"""A stream whose aspect differs from the rig profile's frame is centre-cropped by Camera2 (SCALER_CROP_REGION rule).
Measured on the physical SM-N950F (2026-11-30): ChArUco corners of a 1280x720 stream map onto the same static
pose's 1440x1080 stream by this rule with 0.24 px RMS (two 1440x1080 captures agree to 0.19 px; a full-frame stretch
is 63 px off). The UI scans at 1280x720 and used to fail with "profile aspect ... differs"."""
from types import SimpleNamespace

import numpy as np
import pytest

from holoscan_core.geom import center_crop, resolve_intrinsics

PROFILE = {"name": "p", "cameras": {"0": {"width": 1440, "height": 1080, "fx": 1136.5, "fy": 1136.5, "cx": 719.5,
                                           "cy": 539.5}}}


def hdr(w, h):
    return SimpleNamespace(width=w, height=h, fx=0.0, fy=0.0, cx=0.0, cy=0.0, focal_length_mm=0.0)


def project(K, X):
    return np.c_[K.fx * X[:, 0] / X[:, 2] + K.cx, K.fy * X[:, 1] / X[:, 2] + K.cy]


@pytest.mark.parametrize("w,h", [(1280, 720), (1920, 1080), (640, 360), (1080, 1080), (720, 1280)])
def test_crop_matches_cropping_the_profile_frame(w, h):
    """Project with the stream intrinsics == project with the profile intrinsics, crop the centre band, rescale."""
    full = resolve_intrinsics(hdr(1440, 1080), {}, "0", PROFILE)
    k = resolve_intrinsics(hdr(w, h), {}, "0", PROFILE)
    ox, oy, s = center_crop(1440, 1080, w, h)
    X = np.random.default_rng(0).uniform([-1, -1, 2], [1, 1, 4], (200, 3))
    uv_full = project(full, X)
    expect = np.c_[(uv_full[:, 0] - ox + 0.5) * s - 0.5, (uv_full[:, 1] - oy + 0.5) * s - 0.5]
    assert np.abs(project(k, X) - expect).max() < 1e-9
    assert abs(k.cx - (w - 1) / 2) < 1e-9 and abs(k.cy - (h - 1) / 2) < 1e-9   # centred profile stays centred
    assert ("centre crop" in k.source) == ((w, h) not in ((640, 480), (1440, 1080)))


def test_measured_phone_crop():
    assert center_crop(1440, 1080, 1280, 720) == pytest.approx((0.0, 135.0, 1280 / 1440))
    assert center_crop(1440, 1080, 1440, 1080) == (0.0, 0.0, 1.0)
    assert center_crop(1440, 1080, 1080, 1080) == pytest.approx((180.0, 0.0, 1.0))
    k = resolve_intrinsics(hdr(1280, 720), {}, "0", PROFILE)
    assert (k.fx, k.cx, k.cy) == pytest.approx((1010.222, 639.5, 359.5), abs=1e-3)


@pytest.mark.parametrize("w,h,shift", [(1280, 720, True), (1440, 1080, False)])
def test_crop_timing_maps_stream_rows_to_sensor_rows(w, h, shift):
    """Camera2 timestamp/skew span the active array; after apply_crop_timing, row r at t + r/(h-1)*skew must be the
    exposure start of the sensor row it was cropped from."""
    from holoscan_core.pipeline import apply_crop_timing
    t0, skew = 10_000_000_000, 32_000_000
    hd = SimpleNamespace(width=w, height=h, t_sensor_ns=t0, rolling_shutter_skew_ns=skew)
    cap = SimpleNamespace(device={"cameras": {"0": {"active_array": [0, 0, 4032, 3024]}}}, frames=[SimpleNamespace(header=hd)])
    info = apply_crop_timing(cap, "0", PROFILE)
    _, oy, s = center_crop(4032, 3024, w, h)
    r = np.arange(h)
    sensor_row = oy + (r + 0.5) / s - 0.5
    want = t0 + sensor_row / 3023 * skew
    got = hd.t_sensor_ns + r / (h - 1) * hd.rolling_shutter_skew_ns
    # cropped: exact to integer rounding; full frame: untouched, off only by the half-bin (~10 us) the pipeline ignores
    assert np.abs(got - want).max() < (2.0 if shift else 2e4)
    assert (info["crop_timing"] is not None) == shift
    assert shift or (hd.t_sensor_ns, hd.rolling_shutter_skew_ns) == (t0, skew)
    if shift:
        assert info["crop_timing"]["offset_ms"] == pytest.approx(4.01, abs=0.01)
        assert info["crop_timing"]["stream_skew_ms"] == pytest.approx(23.97, abs=0.01)


def test_spec_sheet_uses_the_cropped_sensor_side():
    dev = {"cameras": {"0": {"focal_lengths_mm": [4.0], "physical_size_mm": [5.6, 4.2]}}}
    wide = resolve_intrinsics(hdr(1280, 720), dev, "0", {})
    assert wide.fx == pytest.approx(4.0 / 5.6 * 1280)       # 16:9 spans the 4:3 sensor's full width
    square = resolve_intrinsics(hdr(1080, 1080), dev, "0", {})
    assert square.fx == pytest.approx(4.0 / 4.2 * 1080)     # 1:1 spans its height; width is cropped
