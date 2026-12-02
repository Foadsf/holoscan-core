"""The twin's model of the app's stereo-or-mono choice (ScanRunner.openStereo): report field ``capture_mode``."""
from __future__ import annotations

import json

from holoscan_core.twin_app import PROFILES_DIR, STEREO_CHECK_FRAMES, capture_mode, scan_params


def test_default_scan_on_the_note8_twin_falls_back_with_the_header_reason():
    # the shipped SM-N950F stereo profile names camera 2 at 1440x1080; the twin renders no pair header
    p = scan_params({})
    m = capture_mode("SM-N950F", ["0", "1", "2"], p)
    assert m["requested"] == "auto" and m["mode"] == "mono" and m["camera_id"] == "0"
    assert m["stereo_probe"] == {"camera": "2", "size": "1440x1080", "checked_frames": STEREO_CHECK_FRAMES,
                                 "header_frames": 0, "waited_ms": 0}
    assert m["reason"].startswith("camera 2 gave 0 of 8 frames with a wide | tele pair header")


def test_no_camera_2_and_no_profile(tmp_path):
    p = scan_params({})
    m = capture_mode("SM-N950F", ["0", "1"], p)
    assert m["reason"] == "no camera 2 for the wide | tele stream" and "checked_frames" not in m["stereo_probe"]
    m = capture_mode("Pixel 7", ["0", "1", "2"], p, profiles=tmp_path)
    assert m["reason"] == "no stereo calibration for Pixel 7 (no bundled pixel 7-stereo profile)"
    assert "stereo_probe" not in m


def test_profile_without_a_sized_wide_entry(tmp_path):
    (tmp_path / "x1-stereo.json").write_text(json.dumps({"cameras": {"2.tele": {"width": 720, "height": 1080}}}))
    m = capture_mode("X1", ["0", "2"], scan_params({}), profiles=tmp_path)
    assert m["reason"] == "the X1-stereo profile has no <camera>.wide entry with a size"


def test_explicit_camera_skips_the_stereo_attempt():
    p = scan_params({"camera": "0"})
    m = capture_mode("SM-N950F", ["0", "2"], p)
    assert m == {"requested": "camera", "camera_id": "0", "reason": "camera 0 requested", "mode": "mono",
                 "header_frames": 0, "checked_frames": STEREO_CHECK_FRAMES}


def test_shipped_stereo_profile_matches_the_size_the_app_asks_for():
    # negative control on the parse: the app opens 2 x wide width by wide height; a profile change must show up here
    c = json.loads((PROFILES_DIR / "sm-n950f-stereo.json").read_text(encoding="utf-8"))["cameras"]["2.wide"]
    assert (2 * c["width"], c["height"]) == (1440, 1080)
