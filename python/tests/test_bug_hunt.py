"""Regression tests for the holoscan-core Python bug hunt (PY-1–PY-28).

Each test fails on pristine main (verified by stashing the source fixes) and passes fixed. Fixtures are synthetic
captures built with CaptureWriter; no twin, phone or native library is needed."""
from __future__ import annotations

import json
import pickle
import struct
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from holoscan_core.capture import (FLAG_TORCH, TYPE_ACCELEROMETER, TYPE_GYROSCOPE_UNCALIBRATED, CaptureWriter,
                                   FrameHeader, SensorEvent, load_capture)
from holoscan_core.mcapio import McapError, McapWriter, read_mcap

H, W = 96, 128


def _frame(i, img=None, lit=False, exposure_ns=10_000_000, t0_ns=1_000_000_000, fps=30.0):
    t = t0_ns + int(i * 1e9 / fps)
    return FrameHeader(t_sensor_ns=t, exposure_ns=exposure_ns, frame_duration_ns=int(1e9 / fps),
                       rolling_shutter_skew_ns=23_000 * (H - 1), frame_number=i, iso=100, width=W, height=H,
                       row_stride=W, payload_bytes=W * H, flags=FLAG_TORCH if lit else 0, t_arrival_ns=t + 50_000_000)


def _write(path, n=6, lit=(), images=None, session=None, device=None, sensors=(), t0_ns=1_000_000_000):
    """A capture with n frames (lit[i] sets FLAG_TORCH) and optional sensor events (t_ns, type, values)."""
    w = CaptureWriter(path, "test", json.dumps(device or {"cameras": {}}), json.dumps(session or {}), t0_ns, {})
    for i in range(n):
        img = np.full((H, W), 60, np.uint8) if images is None else np.ascontiguousarray(images[i], np.uint8)
        w.write_frame("0", _frame(i, lit=i in lit, t0_ns=t0_ns), img.tobytes(), _frame(i, t0_ns=t0_ns).t_arrival_ns)
    for t_ns, typ, vals in sensors:
        w.write_sensor(SensorEvent(t_ns, typ, 3, vals), t_ns + 7)
    w.close("{}", t0_ns + 10**10)
    return load_capture(path)


def _gyro_events(t0, n, dt_ns=2_500_000):
    return [(t0 + k * dt_ns, TYPE_GYROSCOPE_UNCALIBRATED, (0.01, -0.02, 0.03, 0.001, 0.0, -0.001)) for k in range(n)]


def _valid_mcap(path):
    w = McapWriter(path, "test-profile", "test-lib")
    w.close()
    return path


# ---------------------------------------------------------------- PY-1: exact int64 sensor timestamps

def test_py1_timestamps_above_2_53_survive_exactly(tmp_path):
    t0 = 2**53 + 1
    cap = _write(tmp_path / "a.mcap", n=1, sensors=_gyro_events(t0, 5))
    ts = cap.sensor_times(TYPE_GYROSCOPE_UNCALIBRATED)
    assert ts.dtype == np.int64
    assert [int(v) for v in ts] == [t0 + k * 2_500_000 for k in range(5)]
    assert len({int(v) for v in ts}) == 5  # 1 ns apart at that magnitude stays distinct on Windows & Linux
    # Verify GyroIntegrator and frame_blur_px keep exact precision above 2**53
    from holoscan_core.blur import frame_blur_px
    from holoscan_core.imu import GyroIntegrator
    g = GyroIntegrator(ts, cap.sensors[TYPE_GYROSCOPE_UNCALIBRATED][:, 2:5])
    assert g.covers(ts)
    assert np.all(np.isfinite(frame_blur_px(g, np.array([t0 + 1_000_000], dtype=np.int64), np.array([0.005]), 500.0)))


# ---------------------------------------------------------------- PY-2/PY-26: duplicate timestamps

def test_py2_gyro_integrator_rejects_duplicate_timestamps():
    from holoscan_core.imu import GyroIntegrator
    t = np.array([0, 1_000_000, 2_000_000, 2_000_000], dtype=np.int64)
    with pytest.raises(ValueError, match="strictly increasing"):
        GyroIntegrator(t, np.zeros((4, 3)))


def test_py26_calibrate_on_duplicated_timestamps(tmp_path):
    from holoscan_core.imucal import calibrate
    t0 = 1_000_000_000
    # every timestamp twice: the median interval is 0 on the raw stream
    ev = []
    for k in range(10):
        for _ in range(2):
            ev.append((t0 + k * 2_500_000, TYPE_ACCELEROMETER, (0.1, 9.8, 0.2)))
            ev.append((t0 + k * 2_500_000, TYPE_GYROSCOPE_UNCALIBRATED, (0.01, 0.02, 0.03, 0.0, 0.0, 0.0)))
    _write(tmp_path / "a.mcap", n=1, sensors=ev)
    r = calibrate(str(tmp_path / "a.mcap"))
    assert r["streams"][TYPE_ACCELEROMETER]["rate_hz"] == pytest.approx(400.0)  # dedup at load, then 2.5 ms


def test_py26_accel_noise_density_rejects_zero_interval():
    from holoscan_core.scale import accel_noise_density
    t = np.array([0, 0, 0, 0, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="strictly increasing"):
        accel_noise_density(t, np.zeros((5, 3)))


# ---------------------------------------------------------------- PY-3: NaN blur from a zero-length gyro interval

def test_py3_frame_blur_is_finite_over_a_zero_length_gyro_interval():
    from holoscan_core.blur import frame_blur_px
    gyro = SimpleNamespace(t=np.array([0.0, 1.0, 1.0, 2.0]),  # the middle interval has dt == 0
                           theta=np.array([[0.01, 0, 0], [0.0, 0, 0], [0.01, 0, 0]]), t0_ns=0)
    blur = frame_blur_px(gyro, np.array([1_000_000_000]), np.array([0.01]), 500.0)
    assert np.all(np.isfinite(blur)) and blur[0] > 0


# ---------------------------------------------------------------- PY-14: NaN interpolation weights

def test_py14_interp_weights_rejects_duplicate_anchors():
    from holoscan_core.sfm import interp_weights
    with pytest.raises(ValueError, match="strictly increasing"):
        interp_weights(np.array([0.0, 0.033, 0.033, 0.099]), np.array([0.05]), np.array([1]))


# ---------------------------------------------------------------- PY-15: degenerate BA / pose check / strict JSON

def test_py15_bundle_adjust_with_no_inliers_raises():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import synth_scene as ss
    from holoscan_core.sfm import bundle_adjust, linear_init
    gyro, timing, tr, _t, _a, _p, t_d = ss.scene()
    P0, X0, _info = linear_init(ss.K, gyro, timing, tr, t_d)
    # mirror every point through its observing camera centre: all points end up behind the cameras
    Xb = X0.copy()
    for j in range(tr.n_tracks):
        f0 = tr.frame[tr.track == j][0]
        Xb[j] = 2 * P0[f0] - X0[j]
    with pytest.raises(ValueError, match="no inlier"):
        bundle_adjust(ss.K, gyro, timing, tr, P0, Xb, t_d)  # default reject_k too, not bypassed!
    with pytest.raises(ValueError, match="no inlier"):
        bundle_adjust(ss.K, gyro, timing, tr, P0, Xb, t_d, reject_k=())


def test_py15_pose_check_and_recon_summary_fields():
    from holoscan_core.pipeline import pose_check, recon_summary
    pr = SimpleNamespace(camera_id="0", anchor_ns=np.arange(5),
                         intr=SimpleNamespace(fx=500.0, fy=500.0, cx=320.0, cy=240.0, source="test",
                                              dist=np.zeros(5), dist_source="none"),
                         sfm=SimpleNamespace(t_d=0.003, b_g=np.zeros(3), rms_px=0.5, inlier_ratio=0.9),
                         scale=SimpleNamespace(s=1.0, sigma_s=0.01, linear_s=1.0, g_norm_linear=9.8, b_a=np.zeros(3),
                                               residual_rms_m=0.01),
                         timing=SimpleNamespace(skew_s=np.array([0.02, 0.02, 0.02, 0.02, 0.02])),
                         p_wc=np.zeros((5, 3)), info={})
    assert pose_check(pr)["ok"] is True
    pr.sfm.rms_px = 5.0
    assert pose_check(pr)["ok"] is False and pose_check(pr)["failures"]
    pr.sfm.rms_px = 0.5
    s = recon_summary(pr)
    assert s["readout_ms"] == pytest.approx(20.0) and s["readout_sigma_ms"] == pytest.approx(0.0)
    assert s["readout_freed"] is False and s["pose_check"]["ok"] is True
    json.dumps(s, allow_nan=False)  # strict JSON: no NaN/Infinity tokens


# ---------------------------------------------------------------- PY-17: pickle frames cache

def test_py17_frames_cache_roundtrips_as_npz_and_refuses_pickle(tmp_path):
    from holoscan_core.rs_calib import BoardFrame, load_frames_cache, save_frames_cache
    fr = BoardFrame(123, 0.01, np.array([0, 1]), np.zeros((2, 2)), np.zeros(2), np.eye(3), np.zeros(3))
    p = tmp_path / "cache.npz"
    save_frames_cache(p, [fr])
    back = load_frames_cache(p)
    assert len(back) == 1 and back[0].t_ns == 123 and back[0].exposure_s == pytest.approx(0.01)
    bad = tmp_path / "cache.pkl"
    bad.write_bytes(pickle.dumps([1, 2, 3]))
    with pytest.raises(ValueError, match="not an .npz"):
        load_frames_cache(bad)


# ---------------------------------------------------------------- PY-8: malformed MCAP

def test_py8_inflated_string_length_is_mcap_error(tmp_path):
    p = _valid_mcap(tmp_path / "a.mcap")
    b = bytearray(p.read_bytes())
    struct.pack_into("<I", b, 17, 0xFFFFFFF0)  # header record's profile length prefix
    p.write_bytes(b)
    with pytest.raises(McapError):
        read_mcap(p)


def test_py8_non_utf8_string_is_mcap_error(tmp_path):
    p = _valid_mcap(tmp_path / "a.mcap")
    b = bytearray(p.read_bytes())
    b[21:23] = b"\xff\xfe"  # profile bytes
    p.write_bytes(b)
    with pytest.raises(McapError):
        read_mcap(p)


# ---------------------------------------------------------------- PY-9: malformed attachments / frames

def test_py9_bad_device_json_names_the_attachment(tmp_path):
    w = CaptureWriter(tmp_path / "a.mcap", "test", "{not json", "{}", 1_000_000_000, {})
    w.close("{}", 1_000_000_001)
    with pytest.raises(ValueError, match="device.json"):
        load_capture(tmp_path / "a.mcap")


def test_py9_list_device_json_is_value_error(tmp_path):
    w = CaptureWriter(tmp_path / "a.mcap", "test", "[1, 2]", "{}", 1_000_000_000, {})
    w.close("{}", 1_000_000_001)
    with pytest.raises(ValueError, match="device.json"):
        load_capture(tmp_path / "a.mcap")


def test_py9_row_stride_validated(tmp_path):
    for stride, payload in ((0, 0), (4, 4 * H)):
        w = CaptureWriter(tmp_path / "a.mcap", "test", "{}", "{}", 1_000_000_000, {})
        h = FrameHeader(t_sensor_ns=1_000_000_000, exposure_ns=10_000_000, frame_duration_ns=33_333_333,
                        rolling_shutter_skew_ns=1_000_000, frame_number=0, iso=100, width=W, height=H,
                        row_stride=stride, payload_bytes=payload, t_arrival_ns=1_050_000_000)
        w.write_frame("0", h, bytes(payload), 1_050_000_000)
        w.close("{}", 1_000_000_001)
        with pytest.raises(ValueError, match="row_stride"):
            load_capture(tmp_path / "a.mcap")


def test_py9_unknown_channel_id_is_value_error(tmp_path):
    # Actually test load_capture reading a message whose channel_id is absent from channels.
    p = tmp_path / "unknown_ch.mcap"
    w = McapWriter(p, "holoscan_core", "test")
    sid = w.add_schema("holoscan_core.FrameV1", "holoscan-core-c-struct", b"")
    cid = w.add_channel(sid, "/cam/0", "holoscan-core-le", {"camera_id": "0"})
    w.write_message(cid, 1000, 1000, bytes(128))
    w.close()
    # Patch the message's channel_id (u16 right after OP_MESSAGE(0x05) + u64 len) from cid to 999.
    b = bytearray(p.read_bytes())
    idx = b.index(struct.pack("<B", 0x05) + struct.pack("<Q", 22 + 128))
    struct.pack_into("<H", b, idx + 9, 999)
    p.write_bytes(b)
    with pytest.raises(ValueError, match="unknown channel"):
        load_capture(p)


# ---------------------------------------------------------------- PY-18: writer validation

def test_py18_writer_rejects_unknown_channel_and_bad_time(tmp_path):
    w = McapWriter(tmp_path / "a.mcap", "test", "test")
    sid = w.add_schema("s", "raw", b"")
    cid = w.add_channel(sid, "/x", "raw", {})
    with pytest.raises(ValueError, match="unknown channel"):
        w.write_message(999, 0, 0, b"")
    with pytest.raises(ValueError, match="log_time"):
        w.write_message(cid, 2**63, 0, b"")
    # np.int64 timestamps must still be accepted
    w.write_message(cid, np.int64(1000), np.int64(1000), b"ok")
    w.close()


# ---------------------------------------------------------------- PY-10/PY-11: native guards

def test_py10_sweep_args_validated_before_any_native_call():
    from holoscan_core import native
    v = native.View((100.0, 100.0, 2.0, 2.0), np.tile(np.eye(3), (4, 1, 1)), np.zeros((4, 3)),
                    np.zeros((4, 4), np.uint8), 4, 4)
    with pytest.raises(ValueError, match="depth_min"):
        native.plane_sweep(v, [], depth_min=2.0, depth_max=1.0)
    with pytest.raises(ValueError, match="depth_min"):
        native.plane_sweep(v, [], depth_min=0.1, depth_max=float("inf"))
    with pytest.raises(ValueError, match="levels"):
        native.depth_coarse_to_fine(v, [], depth_min=0.1, depth_max=1.0, levels=0)


def test_py10_sweep_return_code_raises_only_on_negative(monkeypatch):
    from holoscan_core import native

    class FakeLib:
        def __init__(self, rc):
            self.rc = rc

        def hsc_plane_sweep(self, *a):
            return self.rc

        def hsc_depth_coarse_to_fine(self, *a):
            return self.rc

    v = native.View((100.0, 100.0, 2.0, 2.0), np.tile(np.eye(3), (4, 1, 1)), np.zeros((4, 3)),
                    np.zeros((4, 4), np.uint8), 4, 4)
    # Positive return codes are valid pixel counts (>= 0), NOT errors!
    monkeypatch.setattr(native, "lib", lambda: FakeLib(123))
    assert native.plane_sweep(v, []).shape == (4, 4)
    assert native.depth_coarse_to_fine(v, [])[0].shape == (4, 4)
    # Negative return codes (-1) are errors.
    monkeypatch.setattr(native, "lib", lambda: FakeLib(-1))
    with pytest.raises(RuntimeError, match="hsc_plane_sweep failed"):
        native.plane_sweep(v, [])
    with pytest.raises(RuntimeError, match="hsc_depth_coarse_to_fine failed"):
        native.depth_coarse_to_fine(v, [])


def test_py11_tsdf_and_writer_lengths_validated(monkeypatch):
    from holoscan_core import native

    class FakeLib:
        def hsc_capture_write_frame(self, *a):
            raise AssertionError("native called")

        def hsc_capture_write_sensor(self, *a):
            raise AssertionError("native called")

    monkeypatch.setattr(native, "lib", lambda: FakeLib())
    with pytest.raises(ValueError, match="voxel"):
        native.Tsdf(0.0, 0.01)
    with pytest.raises(ValueError, match="voxel"):
        native.Tsdf(float("nan"), 0.01)
    w = object.__new__(native.NativeCaptureWriter)
    w._h = 1
    with pytest.raises(ValueError, match="128 bytes"):
        w.write_frame("0", b"x" * 10, b"", 0)
    with pytest.raises(ValueError, match="40 bytes"):
        w.write_sensor(b"x" * 10, 0)
    hdr = bytearray(128)
    struct.pack_into("<I", hdr, 100, 4)
    with pytest.raises(ValueError, match="payload_bytes"):
        w.write_frame("0", bytes(hdr), b"xx", 0)


# ---------------------------------------------------------------- PY-4: flash exclusion

def test_py4_interleave_excludes_lit_frames_and_the_next(tmp_path):
    from holoscan_core.pipeline import flash_exclusion
    cap = _write(tmp_path / "a.mcap", n=6, lit={0, 3},
                 session={"controls": {"flash": {"mode": "interleave", "period": 3}}})
    info = flash_exclusion(cap)
    assert info is not None
    assert info["lit_frames"] == 2 and info["spill_frames"] == 2 and info["unlit_frames"] == 2
    assert info["period_recorded"] == 3 and info["period_median"] == 3 and info["period_matches"] is True
    assert len(cap.frames) == 2


def test_py4_torch_mode_keeps_every_frame(tmp_path):
    from holoscan_core.pipeline import flash_exclusion
    cap = _write(tmp_path / "a.mcap", n=6, lit={0, 3},
                 session={"controls": {"flash": {"mode": "torch"}}})
    assert flash_exclusion(cap) is None and len(cap.frames) == 6


# ---------------------------------------------------------------- PY-5: inspect shows the device

def test_py5_inspect_outputs_the_device(tmp_path, capsys):
    from holoscan_core.cli import cmd_inspect
    _write(tmp_path / "a.mcap", n=1, device={"model": "test-model", "sdk_int": 21})
    assert cmd_inspect(SimpleNamespace(capture=str(tmp_path / "a.mcap"))) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["device"]["model"] == "test-model" and out["device"]["sdk_int"] == 21


# ---------------------------------------------------------------- PY-6/PY-19: behind-camera / parallel-ray corners

def test_py6_board_corners_drops_behind_camera_corners(monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import test_phone_bench as tpb

    from holoscan_core import phone_bench as pb
    from holoscan_core.stereo import make_detector
    board, cap, tum, rec = tpb.scene.__wrapped__()
    det = make_detector(board)
    # every camera at one pose: the rays to a corner are parallel, so the triangulated point lands behind the
    # cameras and the in-front set is empty (43 of 96 projectPoints calls on base take an empty set)
    t2 = tum.copy()
    t2[:, 1:4] = tum[0, 1:4]
    t2[:, 4:8] = tum[0, 4:8]
    # simulate the OpenCV versions where projectPoints raises on an empty point set (issue #29); on the pinned
    # opencv-python-headless 5.1.0 it returns empty arrays instead, so the guard is what keeps this safe there
    orig = cv2.projectPoints

    def guarded(obj, *a, **k):
        if np.asarray(obj).size == 0:
            raise cv2.error("projectPoints: empty point set")
        return orig(obj, *a, **k)

    monkeypatch.setattr(cv2, "projectPoints", guarded)
    ids, _X, _rms, _n, _nb = pb.board_corners(cap, rec, pb.Trajectory(t2), board, det)
    assert len(ids) == 0


def test_py19_triangulate_parallel_rays_and_empty_edges():
    from holoscan_core import phone_bench as pb
    C = np.zeros((5, 3))
    C[:, 0] = np.arange(5) * 0.1
    b = np.tile(np.array([0.0, 0.0, 1.0]), (5, 1))
    X = pb.triangulate(C, b)
    assert np.all(np.isfinite(X))
    rng = np.random.default_rng(0)
    m, _ = pb.board_metrics(np.array([0, 5, 20, 40]), rng.normal(size=(4, 3)) * 0.01, 10, 0.020, 0.020)
    assert m["edges"] == 0
    assert m["edge_scale_error_pct"] is None and m["edge_error_mean_mm"] is None
    assert m["edge_error_sd_mm"] is None and m["edge_error_mad_mm"] is None


# ---------------------------------------------------------------- PY-7: flash period docs

def test_py7_format_and_phase0_agree_on_period_3_to_8_default_4():
    root = Path(__file__).resolve().parents[2]
    fmt = (root / "docs" / "FORMAT.md").read_text(encoding="utf-8")
    assert "`flash_period` 3–8, default 4" in fmt and "2–8, default 3" not in fmt
    ph = (root / "tools" / "ledpulse" / "phase0.py").read_text(encoding="utf-8")
    assert '"flash_period": 2' not in ph and "alt3_linear" in ph and "period_effective" in ph


# ---------------------------------------------------------------- PY-12/PY-13: flash analysers

def _switch_scene(tmp_path):
    """Lit frames bright only in their lower rows; the next frame stays fully bright (no off crossing)."""
    imgs = []
    for i in range(6):
        img = np.full((H, W), 60, np.uint8)
        if i in (0, 3):
            img[48:] = 100
        elif i in (1, 4):
            img[:] = 100
        imgs.append(img)
    return _write(tmp_path / "a.mcap", n=6, lit={0, 3}, images=imgs,
                  session={"controls": {"flash": {"period": 3}}})


def test_py12_switch_without_an_off_crossing_is_an_error_not_row_0(tmp_path):
    from holoscan_core import flash
    r = flash.switch(_switch_scene(tmp_path))
    assert "error" in r


def test_py13_flash_degenerate_inputs(tmp_path):
    from holoscan_core import flash
    with pytest.raises(ValueError, match="at least one sample"):
        flash.two_level_split(np.array([]))
    # all-black unlit frames: no ambient to relate the flicker amplitude to
    cap = _write(tmp_path / "a.mcap", n=6, lit={0, 3},
                 images=[np.zeros((H, W), np.uint8) for _ in range(6)])
    assert flash.flicker(cap)["diff_amplitude_rel_to_ambient"] is None
    # zero exposure x ISO across two captures: no line through the origin to fit
    caps = []
    for i in range(2):
        w = CaptureWriter(tmp_path / f"c{i}.mcap", "test", "{}", "{}", 1_000_000_000, {})
        for k in range(6):
            img = np.full((H, W), 60 + (40 if k % 3 == 0 else 0), np.uint8)
            w.write_frame("0", _frame(k, lit=k % 3 == 0, exposure_ns=0), img.tobytes(),
                          _frame(k, exposure_ns=0).t_arrival_ns)
        w.close("{}", 1_000_000_001)
        caps.append(load_capture(tmp_path / f"c{i}.mcap"))
    assert "error" in flash.linearity(caps)
    # freq_hz == 0 in the ledlog header
    log = tmp_path / "led.log"
    log.write_text("# freq_hz=0\n" + "\n".join("1000000000 1000000001 1000000002 1" for _ in range(4)))
    assert "error" in flash.rsbands(cap, log)
    bad = tmp_path / "bad.log"
    bad.write_text("# freq_hz=1000\n1 2 3\n")
    with pytest.raises(ValueError, match="needs 4 integers"):
        flash.read_ledlog(bad)


# ---------------------------------------------------------------- PY-16: evaluate guards

def test_py16_evaluate_degenerate_ground_truth():
    from holoscan_core.evaluate import gt_poses_at, surface_metrics, umeyama
    with pytest.raises(ValueError, match="at least 2"):
        umeyama(np.zeros((1, 3)), np.zeros((1, 3)), True)
    with pytest.raises(ValueError, match="coincident"):
        umeyama(np.ones((3, 3)), np.ones((3, 3)), True)
    gt = {"t_ns": np.array([0, 1, 1, 2]), "p_wc": np.zeros((4, 3)), "R_wc": np.tile(np.eye(3), (4, 1, 1))}
    with pytest.raises(ValueError, match="strictly increasing"):
        gt_poses_at(gt, np.array([0, 1]))
    est = np.array([[0.0, 0.0, 1.0]])
    # Missing GT mesh -> inconclusive (None)
    m = surface_metrics(est, {"mesh_vertices": np.zeros((0, 3)), "mesh_faces": np.zeros((0, 3), int),
                              "visible_points": np.zeros((0, 3))})
    assert m["accuracy_mm"] is None and m["completeness_mm"] is None and m["fscore_10mm"] is None
    # Empty candidate cloud when GT IS present -> FAIL (fscore 0.0, accuracy inf), never inconclusive!
    gt_ok = {"mesh_vertices": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
             "mesh_faces": np.array([[0, 1, 2]]),
             "visible_points": np.array([[0.1, 0.1, 0.0]])}
    m = surface_metrics(np.zeros((0, 3)), gt_ok)
    assert m["accuracy_mm"] == float("inf") and m["fscore_2mm"] == 0.0


def test_py16_read_tum_malformed(tmp_path):
    from holoscan_core.evaluate import read_tum
    p = tmp_path / "t.tum"
    p.write_text("0 0 0\n")
    with pytest.raises(ValueError, match="8 columns"):
        read_tum(p)


# ---------------------------------------------------------------- PY-20: geom validation

def test_py20_geom_malformed_device_and_profile(tmp_path):
    from holoscan_core.geom import _resolve_pinhole, camera_rotation, load_profile
    hdr = SimpleNamespace(width=640, height=480, camera_id="0", focal_length_mm=0.0, fx=0.0, fy=0.0)
    with pytest.raises(ValueError, match="focal_lengths_mm"):
        _resolve_pinhole(hdr, {"cameras": {"0": {"focal_lengths_mm": 4.5}}}, "0", {})
    with pytest.raises(ValueError, match="physical_size_mm"):
        _resolve_pinhole(hdr, {"cameras": {"0": {"focal_lengths_mm": [4.5], "physical_size_mm": 5.0}}}, "0", {})
    p = tmp_path / "prof.json"
    p.write_text("[1, 2]")
    with pytest.raises(ValueError, match="JSON object"):
        load_profile(p)
    with pytest.raises(ValueError, match="not a rotation"):
        camera_rotation({}, "0", {"cameras": {"0": {"R_dc": [[2, 0, 0], [0, 1, 0], [0, 0, 1]]}}})
    # sensor_orientation: None falls back to 90 (matching C++ recon.cpp), non-integer string raises ValueError
    assert camera_rotation({"cameras": {"0": {"sensor_orientation": None}}}, "0", {}).shape == (3, 3)
    with pytest.raises(ValueError, match="sensor_orientation"):
        camera_rotation({"cameras": {"0": {"sensor_orientation": "bad"}}}, "0", {})


# ---------------------------------------------------------------- PY-21: dense guards

def test_py21_dense_rejects_a_stationary_scan(tmp_path):
    from holoscan_core.dense import reconstruct
    pr = SimpleNamespace(p_wc=np.zeros((5, 3)), R_wc=np.tile(np.eye(3), (5, 1, 1)),
                         points_w=np.zeros((0, 3)), intr=SimpleNamespace(fx=500.0))
    with pytest.raises(ValueError, match="no keyframes"):
        reconstruct(None, pr, tmp_path)


# ---------------------------------------------------------------- PY-22: CLI exit codes

def test_py22_cli_returns_2_on_malformed_inputs(tmp_path, capsys):
    from holoscan_core.cli import main
    p = _valid_mcap(tmp_path / "a.mcap")
    b = bytearray(p.read_bytes())
    struct.pack_into("<I", b, 17, 0xFFFFFFF0)
    p.write_bytes(b)
    assert main(["inspect", str(p)]) == 2
    assert "Traceback" not in capsys.readouterr().err
    _write(tmp_path / "c.mcap", n=1)
    prof = tmp_path / "prof.json"
    prof.write_text("[1, 2]")
    assert main(["recon", str(tmp_path / "c.mcap"), "-o", str(tmp_path / "out"), "--profile", str(prof)]) == 2
    assert "Traceback" not in capsys.readouterr().err


# ---------------------------------------------------------------- PY-23: stereo guards

def test_py23_stereo_validates_inputs(monkeypatch):
    from holoscan_core.stereo import _per_pair_extrinsics, make_board, split_halves
    with pytest.raises(ValueError, match="at least 2x2"):
        split_halves(np.zeros((4, 8), np.uint8), SimpleNamespace(half_w=4, half_h=1))
    with pytest.raises(ValueError, match="squares must be"):
        make_board("bad")
    with pytest.raises(ValueError, match="unknown charuco dict"):
        make_board(dict_name="nope")

    def fail_pnp(*a, **k):
        return False, None, None

    monkeypatch.setattr(cv2, "solvePnP", fail_pnp)
    board = make_board()
    ids = np.arange(6)
    pts = np.array([[320.0 + 10 * i, 240.0] for i in range(6)])
    assert _per_pair_extrinsics(board, [((ids, pts), (ids, pts))], np.eye(3), np.zeros(5), np.eye(3),
                                np.zeros(5)) == []


# ---------------------------------------------------------------- PY-24: support plane guards

def test_py24_support_plane_degenerate_inputs(tmp_path):
    from holoscan_core import support_plane as sp
    with pytest.raises(ValueError, match="at least 3 points"):
        sp.gravity_plane(np.zeros((0, 3)))
    X = sp.focus_point(np.zeros((3, 3)), np.tile(np.eye(3), (3, 1, 1)))  # parallel optical axes
    assert np.all(np.isfinite(X))
    p = tmp_path / "a.ply"
    p.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 10\nproperty float x\n"
                  b"property float y\nproperty float z\nend_header\n" + bytes(12 * 5))
    with pytest.raises(ValueError, match="truncated PLY body"):
        sp.read_ply(p)


# ---------------------------------------------------------------- PY-25: run_id sanitisation

def test_py25_run_id_validation():
    from holoscan_core.twin_app import recon_done, validate_run_id
    for bad in ("../x", "a/b", "a..b", ".hidden", "", "-x", "a" * 65):
        with pytest.raises(ValueError, match="run_id"):
            validate_run_id(bad)
    assert validate_run_id("ok-1_X.2") == "ok-1_X.2"
    summary = {"frames": 5, "n_tracks": 10, "reproj_rms_px": 0.5, "inlier_ratio": 0.9, "scale": 1.0,
               "scale_sigma": 0.01, "t_d_s": 0.003, "path_length_m": 1.2, "readout_ms": 20.0,
               "readout_sigma_ms": 1.0, "readout_freed": False,
               "dense": {"mesh_vertices": 100, "mesh_faces": 50, "n_points": 1000,
                         "bbox_m": [0.1, 0.2, 0.3]}}
    m = recon_done(summary, "recon_x", 1.5, None, [])["metrics"]
    assert m["bbox_m"] == [0.1, 0.2, 0.3] and m["readout_ms"] == 20.0 and m["readout_freed"] is False


# ---------------------------------------------------------------- PY-27: empty captures / bad indices

def test_py27_empty_capture_and_bad_frame_index(tmp_path, capsys):
    from holoscan_core import charuco_truth, rs_calib, stereo_depth_truth
    _write(tmp_path / "a.mcap", n=3)
    recon = tmp_path / "recon"
    recon.mkdir()
    (recon / "recon.json").write_text("{}")
    (recon / "trajectory.tum").write_text("0 0 0 0 0 0 0 1\n")
    assert charuco_truth.main([str(tmp_path / "a.mcap"), str(recon), "--profile", "/nonexistent.json",
                               "--camera", "9"]) == 2
    assert "no frames" in capsys.readouterr().err
    prof = tmp_path / "prof.json"
    prof.write_text(json.dumps({"cameras": {"0": {}}}))
    assert rs_calib.main([str(tmp_path / "a.mcap"), "--profile", str(prof), "--camera", "9"]) == 2
    assert "no frames" in capsys.readouterr().err
    csv = tmp_path / "d.csv"
    csv.write_text("frame,u,v,depth\n99,10,10,1.0\n")
    assert stereo_depth_truth.main([str(tmp_path / "a.mcap"), str(csv), "--profile", "/nonexistent.json",
                                    "--camera", "0"]) == 2
    assert "out of range" in capsys.readouterr().err


# ---------------------------------------------------------------- PY-28: malformed PLY

def _ply(tmp_path, name, header, body=b""):
    p = tmp_path / name
    p.write_bytes(header + b"end_header\n" + body)
    return p


def test_py28_ply_readers_validate(tmp_path):
    from holoscan_core import flash_ps
    from holoscan_core.phone_bench import read_ply_vertices
    hdr_bad_type = (b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                    b"property frobnicate x\nproperty float y\nproperty float z\n")
    with pytest.raises(ValueError, match="unknown property type"):
        read_ply_vertices(_ply(tmp_path, "a.ply", hdr_bad_type, bytes(12)))
    with pytest.raises(ValueError, match="unknown property type"):
        flash_ps.read_mesh_ply(_ply(tmp_path, "b.ply", hdr_bad_type, bytes(12)))
    hdr_no_x = (b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                b"property float y\nproperty float z\nproperty float w\n")
    with pytest.raises(ValueError, match="lack x/y/z"):
        read_ply_vertices(_ply(tmp_path, "c.ply", hdr_no_x, bytes(12)))
    with pytest.raises(ValueError, match="lack x/y/z"):
        flash_ps.read_mesh_ply(_ply(tmp_path, "d.ply", hdr_no_x, bytes(12)))
    hdr_trunc = (b"ply\nformat binary_little_endian 1.0\nelement vertex 10\n"
                 b"property float x\nproperty float y\nproperty float z\n")
    with pytest.raises(ValueError, match="truncated"):
        read_ply_vertices(_ply(tmp_path, "e.ply", hdr_trunc, bytes(12 * 5)))
    with pytest.raises(ValueError, match="truncated"):
        flash_ps.read_mesh_ply(_ply(tmp_path, "f.ply", hdr_trunc, bytes(12 * 5)))
