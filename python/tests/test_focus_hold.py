"""Held focus vs the profile's calibration focus: the twin's controls.focus mirrors ScanRunner.focus() in the app."""
import json

from holoscan_core import twin_app


def test_measured_profile_records_its_calibration_focus():
    prof = json.loads((twin_app.PROFILES_DIR / "sm-n950f-measured.json").read_text())
    assert prof["cameras"]["0"]["focus_diopters"] == 2.5


def test_twin_focus_is_held_near_the_calibration_focus():
    f = twin_app.focus_controls("SM-N950F", "0", twin_app.TWIN_FOCUS_DIOPTERS)
    assert f["mode"] == "manual" and f["held"] and f["diopters"] == twin_app.TWIN_FOCUS_DIOPTERS
    k = f["calibration"]
    assert k["profile"] == "sm-n950f-measured" and k["focus_diopters"] == 2.5
    assert k["delta_diopters"] == round(twin_app.TWIN_FOCUS_DIOPTERS - 2.5, 3)
    assert "warning" not in k


def test_far_focus_warns_and_threshold_is_exclusive():
    far = twin_app.focus_controls("SM-N950F", "0", 6.0)["calibration"]
    assert far["delta_diopters"] == 3.5 and "measured at 2.50 D" in far["warning"]
    edge = twin_app.focus_controls("SM-N950F", "0", 2.5 + twin_app.FOCUS_WARN_DIOPTERS)["calibration"]
    assert "warning" not in edge


def test_hold_rule_follows_focus_distance_calibration():
    # mirrors FocusHold.rule() (android/app/src/test/.../FocusHoldTest.java): distance only where it is in diopters
    for cal, rule in ((0, "lens_state"), (1, "distance"), (2, "distance"), (None, "lens_state"),
                      ("UNCALIBRATED", "lens_state"), ("APPROXIMATE", "distance"), ("CALIBRATED", "distance"),
                      ("unknown", "lens_state")):
        assert twin_app.focus_hold_rule(cal) == rule, cal
    assert twin_app.focus_controls("SM-N950F", "0", 3.6, 0)["hold_rule"] == "lens_state"
    assert twin_app.focus_controls("SM-N950F", "0", 3.6, 2)["hold_rule"] == "distance"


def test_stereo_bridge_focus_is_unverified():
    # mirrors ScanRunner.focus() on a wide | tele stream: the bridge echoes the request, so nothing shows the hold
    f = twin_app.focus_controls("SM-N950F", "2", 3.6, stereo_bridge=True)
    assert f["mode"] == "unverified" and f["held"] is False and f["requested_mode"] == "manual"
    assert "without applying them" in f["note"] and f["diopters"] == 3.6
    # the same request on a mono stream is held, with no note
    m = twin_app.focus_controls("SM-N950F", "2", 3.6)
    assert m["mode"] == "manual" and m["held"] is True and "note" not in m
    far = twin_app.focus_controls("SM-N950F", "0", 6.0, stereo_bridge=True)["calibration"]["warning"]
    assert far.startswith("focus near at 6.00 D")


def test_no_calibration_block_without_a_profile_focus(tmp_path):
    # negative controls: a camera the profile lacks, a model with no profile, a profile without focus_diopters
    assert "calibration" not in twin_app.focus_controls("SM-N950F", "2", 6.0)
    assert "calibration" not in twin_app.focus_controls("Pixel 9", "0", 6.0)
    (tmp_path / "x1.json").write_text(json.dumps({"cameras": {"0": {"fx": 1.0}}}))
    assert "calibration" not in twin_app.focus_controls("X1", "0", 6.0, profiles_dir=tmp_path)
    (tmp_path / "x1-measured.json").write_text(json.dumps({"cameras": {"0": {"focus_diopters": 3.0}}}))
    assert twin_app.focus_controls("X1", "0", 6.0, profiles_dir=tmp_path)["calibration"]["profile"] == "x1-measured"
