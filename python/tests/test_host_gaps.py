"""Host-side gap fixes: blur-aware keyframes, camera clock offset, rolling-shutter fallback, GLB export, and the
twin app's capture carrying the real app's contract (finite header gyro norm, clock offset, device keys)."""
import json
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from holoscan_core.blur import blur_from_header, blur_stats, frame_blur_px
from holoscan_core.capture import TS_REALTIME, TS_UNKNOWN, CaptureWriter, FrameHeader, SensorEvent, load_capture
from holoscan_core.dense import select_keyframes, write_glb, write_ply
from holoscan_core.imu import GyroIntegrator
from holoscan_core.pipeline import apply_camera_clock, apply_rolling_shutter_fallback


def test_blur_from_gyro_and_header_preference():
    t = np.arange(0, 2_000_000_000, 2_500_000, dtype=np.int64)
    w = np.tile([0.0, 0.0, 0.5], (len(t), 1))
    g = GyroIntegrator(t, w)
    ts = np.array([500_000_000, 900_000_000], np.int64)
    b = frame_blur_px(g, ts, np.full(2, 0.004), 500.0)
    assert np.allclose(b, 0.5 * 500.0 * 0.004, rtol=1e-6)               # |w| f T = 1 px
    b2 = frame_blur_px(g, ts, np.full(2, 0.004), 500.0, b_g=np.array([0.0, 0.0, 0.5]))
    assert np.allclose(b2, 0.0, atol=1e-9)                              # bias-corrected
    used, fin = blur_from_header(np.array([2.0, np.nan]), b, 500.0, np.full(2, 0.004))
    assert fin.tolist() == [True, False] and used[0] == pytest.approx(4.0) and used[1] == pytest.approx(b[1])
    st = blur_stats(used, 1.0, fin, b)
    assert st["frames_from_header"] == 1 and st["source"] == "mixed header/host gyro"


def _pr(blur):
    P = np.c_[np.arange(100) * 0.01, np.zeros(100), np.zeros(100)]
    return SimpleNamespace(p_wc=P, blur_px=blur)


def test_keyframes_prefer_sharp_frames():
    blur = np.full(100, 0.2)
    plain, _ = select_keyframes(_pr(None), 1.0)
    assert 5 in plain                                                    # baseline 4 cm is first exceeded at frame 5
    blur[5] = 3.0                                                        # that frame is smeared
    refs, _ = select_keyframes(_pr(blur), 1.0)
    assert 5 not in refs and 6 in refs
    blur[5:8] = 3.0                                                      # all three alternatives are blurry too: the
    refs, _ = select_keyframes(_pr(blur), 1.0)                           # default stays (no sharper frame exists)
    assert 5 in refs
    sharp, _ = select_keyframes(_pr(np.full(100, 0.2)), 1.0)             # uniform sharpness: identical to no blur data
    assert sharp == plain


def _capture(path, src, session, shift_ns=0, skew=0, n=6):
    dev = json.dumps({"cameras": {"0": {}}})
    w = CaptureWriter(path, "t", dev, json.dumps(session), 1, {"run_id": "r"})
    for i in range(n):
        h = FrameHeader(t_sensor_ns=1_000_000_000 + i * 33_000_000 + shift_ns, exposure_ns=4_000_000,
                        rolling_shutter_skew_ns=skew, width=4, height=3, row_stride=4, payload_bytes=12,
                        timestamp_source=src)
        w.write_frame("0", h, bytes(12), h.t_sensor_ns)
    w.write_sensor(SensorEvent(1, 4, 3, (0, 0, 0)), 1)
    w.close("{}", 2)
    return load_capture(path)


def test_camera_clock_offset_applied_only_for_unknown_source(tmp_path):
    shift = 250_000_000                                                  # camera clock runs 250 ms late
    truth = _capture(tmp_path / "t.mcap", TS_UNKNOWN, {})
    cap = _capture(tmp_path / "a.mcap", TS_UNKNOWN, {"camera_clock_offset_ns": -shift}, shift_ns=shift)
    warn: list[str] = []
    info = apply_camera_clock(cap, warn)
    assert [f.header.t_sensor_ns for f in cap.frames] == [f.header.t_sensor_ns for f in truth.frames]
    assert info["camera_clock_offset_applied"] and info["timestamp_source"] == "unknown" and warn
    # negative control: no metadata key -> nothing is shifted, and the summary says so
    cap = _capture(tmp_path / "b.mcap", TS_UNKNOWN, {}, shift_ns=shift)
    warn = []
    info = apply_camera_clock(cap, warn)
    assert not info["camera_clock_offset_applied"] and cap.frames[0].header.t_sensor_ns == 1_000_000_000 + shift
    assert "no camera_clock_offset_ns" in warn[0]
    # REALTIME frames are never shifted, even if the key is present
    cap = _capture(tmp_path / "c.mcap", TS_REALTIME, {"camera_clock_offset_ns": 5})
    warn = []
    info = apply_camera_clock(cap, warn)
    assert info["timestamp_source"] == "realtime" and cap.frames[0].header.t_sensor_ns == 1_000_000_000


def test_rolling_shutter_fallback(tmp_path):
    prof = {"cameras": {"0": {"rolling_shutter_ms": 32.0}}}
    cap = _capture(tmp_path / "a.mcap", TS_REALTIME, {})
    warn: list[str] = []
    info = apply_rolling_shutter_fallback(cap, "0", prof, warn)
    assert info["rolling_shutter_source"] == "profile" and cap.frames[0].header.rolling_shutter_skew_ns == 32_000_000
    cap = _capture(tmp_path / "b.mcap", TS_REALTIME, {})
    warn = []
    info = apply_rolling_shutter_fallback(cap, "0", {}, warn)
    assert info["rolling_shutter_source"] == "none" and cap.frames[0].header.rolling_shutter_skew_ns == 0 and warn
    cap = _capture(tmp_path / "c.mcap", TS_REALTIME, {}, skew=24_000_000)         # the header wins when present
    warn = []
    assert apply_rolling_shutter_fallback(cap, "0", prof, warn)["rolling_shutter_source"] == "header" and not warn


def _parse_glb(path):
    b = open(path, "rb").read()
    magic, ver, total = struct.unpack_from("<III", b, 0)
    assert magic == 0x46546C67 and ver == 2 and total == len(b) and total % 4 == 0
    jl, jt = struct.unpack_from("<II", b, 12)
    assert jt == 0x4E4F534A and jl % 4 == 0
    doc = json.loads(b[20:20 + jl])
    off = 20 + jl
    bl, bt = struct.unpack_from("<II", b, off)
    assert bt == 0x004E4942 and bl % 4 == 0 and off + 8 + bl == len(b)
    return doc, b[off + 8:off + 8 + bl]


def test_glb_matches_ply(tmp_path):
    rng = np.random.default_rng(0)
    V = rng.normal(size=(7, 3)).astype(np.float32)                       # 7 vertices: 84 bytes, JSON needs padding
    F = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6]], np.int32)
    write_ply(tmp_path / "m.ply", V, F)
    assert write_glb(tmp_path / "m.glb", V, F)
    doc, binary = _parse_glb(tmp_path / "m.glb")
    ply_head = open(tmp_path / "m.ply", "rb").read(200).split(b"end_header")[0].decode()
    assert f"element vertex {len(V)}" in ply_head
    acc = doc["accessors"]
    assert acc[0]["count"] == len(V) and acc[1]["count"] == len(V) and acc[2]["count"] == F.size
    assert doc["buffers"][0]["byteLength"] == len(binary)
    assert np.allclose(acc[0]["min"], V.min(0)) and np.allclose(acc[0]["max"], V.max(0))
    bv = doc["bufferViews"]
    pos = np.frombuffer(binary, "<f4", len(V) * 3, bv[0]["byteOffset"]).reshape(-1, 3)
    idx = np.frombuffer(binary, "<u4", F.size, bv[2]["byteOffset"]).reshape(-1, 3)
    assert np.array_equal(pos, V) and np.array_equal(idx, F)
    nrm = np.frombuffer(binary, "<f4", len(V) * 3, bv[1]["byteOffset"]).reshape(-1, 3)
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-5)
    assert not write_glb(tmp_path / "e.glb", np.zeros((0, 3)), np.zeros((0, 3), np.int32))   # empty: nothing written
    assert not (tmp_path / "e.glb").exists()


def _twin_inputs(n_frames=8, fps=30):
    from holoscan_core import twin_app
    rate = 400.0
    t_imu = np.arange(-0.3, 0.3 + n_frames / fps, 1 / rate)
    imu = {"t_ns": (t_imu * 1e9).astype(np.int64), "gyro": np.tile([0.0, 0.0, 0.2], (len(t_imu), 1)),
           "accel": np.tile([0.0, 0.0, 9.8], (len(t_imu), 1))}
    cam = SimpleNamespace(fx=500.0, fy=500.0, width=16, height=12)
    frames = [(i / fps, np.zeros((12, 16), np.uint8), None) for i in range(n_frames)]
    p = {"exposure_s": 0.004, "rolling_shutter_s": 0.024, "fps": fps, "camera": "0", "t_d_s": 0.003}
    return twin_app, p, cam, frames, imu


def test_twin_header_gyro_norm_is_finite(tmp_path):
    twin_app, p, cam, frames, imu = _twin_inputs()
    dev = {"cameras": {"0": {"timestamp_source": "REALTIME"}}}
    to_boot = lambda t: (10_000_000_000 + np.round(np.asarray(t) * 1e9)).astype(np.int64)  # noqa: E731
    stats = twin_app.write_capture(str(tmp_path / "t.mcap"), p, dev, {}, "r", cam, frames, imu, to_boot)
    assert stats["_blurry_frames"] == 0
    cap = load_capture(tmp_path / "t.mcap")
    g = np.array([f.header.gyro_norm_rad_s for f in cap.frames])
    assert np.isfinite(g).all() and np.allclose(g, 0.2, atol=1e-6)
    assert all(f.header.timestamp_source == TS_REALTIME for f in cap.frames)
    # a window with no gyro samples is NaN, not zero
    assert math.isnan(twin_app.header_gyro_norms(np.array([10**12]), 10**7, imu["t_ns"], imu["gyro"])[0])
    # UNKNOWN camera clock: frames say so and the contract offset is exp + readout + 30 ms arrival lag
    dev_u = {"cameras": {"0": {"timestamp_source": "UNKNOWN"}}}
    twin_app.write_capture(str(tmp_path / "u.mcap"), p, dev_u, {}, "r", cam, frames, imu, to_boot)
    capu = load_capture(tmp_path / "u.mcap")
    assert all(f.header.timestamp_source == TS_UNKNOWN for f in capu.frames)
    off = min(f.header.t_arrival_ns - f.header.t_sensor_ns for f in capu.frames)
    assert off == twin_app.camera_clock_offset_ns(p)


def test_twin_magnetometer_is_earths_field_plus_hard_iron(tmp_path):
    twin_app, p, cam, frames, imu = _twin_inputs()
    from scipy.spatial.transform import Rotation
    rots = {}

    class Traj:  # turning about a tilted axis
        def camera_pose(self, t, cam, _):
            return rots.setdefault(t, Rotation.from_rotvec([0.3 * t, -0.5 * t, 0.2 + 0.4 * t]).as_matrix()), None

    t_mag = imu["t_ns"][::twin_app.MAG_DECIMATE] * 1e-9
    raw = twin_app.magnetometer(Traj(), cam, t_mag, 7)
    m = raw - twin_app.MAG_HARD_IRON_D
    assert np.allclose(np.linalg.norm(m, axis=1), 49.0, atol=2.0)
    # the angle to gravity, in the device frame: 90 + 67 deg (the field dips 67 deg below the horizon)
    down_d = np.array([(R @ twin_app.R_DC_BACK_90.T).T @ [0.0, 0.0, -1.0] for R in (rots[t] for t in t_mag)])
    dip = np.degrees(np.arcsin(np.sum(m * down_d, 1) / np.linalg.norm(m, axis=1)))
    assert abs(np.median(dip) - 67.0) < 1.0
    dev = {"cameras": {"0": {"timestamp_source": "REALTIME"}}}
    to_boot = lambda t: (10_000_000_000 + np.round(np.asarray(t) * 1e9)).astype(np.int64)  # noqa: E731
    twin_app.write_capture(str(tmp_path / "m.mcap"), p, dev, {}, "r", cam, frames, imu, to_boot, mag=(t_mag, raw))
    s = load_capture(tmp_path / "m.mcap", load_images=False).sensors[twin_app.TYPE_MAGNETIC_FIELD_UNCALIBRATED]
    assert len(s) == len(t_mag)
    assert np.allclose(s[:, 2:5], raw, atol=1e-4)  # float32 on disk
    assert np.allclose(s[:, 5:8], twin_app.MAG_DRIVER_BIAS_D, atol=1e-4)


def test_twin_device_json_has_contract_keys():
    sim3d = pytest.importorskip("sim3d.twin.device")
    del sim3d
    from pathlib import Path

    import sim3d as pkg
    root = Path(next(iter(pkg.__path__))) / "src" / "sim3d" / "twin" / "profiles" / "SM-N950F"
    if not (root / "probe_template.json").is_file():
        root = Path(next(iter(pkg.__path__))) / "twin" / "profiles" / "SM-N950F"
    if not (root / "probe_template.json").is_file():
        pytest.skip("twin profile not found")
    from holoscan_core import twin_app
    app = SimpleNamespace(device=SimpleNamespace(profile=SimpleNamespace(root=root)))
    cam = twin_app.device_json(app, {"camera": "0", "imu_rate_hz": 400.0})["cameras"]["0"]
    for k in ("lens_distortion", "focus_distance_calibration", "capabilities", "ois_modes", "ae_lock_available",
              "awb_lock_available", "physical_ids"):
        assert k in cam, k
    assert cam["lens_distortion"] is None and "MANUAL_SENSOR" in cam["capabilities"]
