"""Behaviour model of the holoscan-core app on the sim3d digital twin (entry point ``sim3d.twin.apps``).

Same intents, file names and report fields as android/app (ScanActivity):

    am start -n io.github.foadsf.holoscan/.ScanActivity --es action scan --es run_id R [--ei duration_ms 6000] \
        [--ei width 320 --ei height 240] [--ei fps 30] [--ei orbit_ms 20000] [--es camera 0] [--ei t_d_us 3000] \
        [--ei seed 7] [--ei render_workers 0] [--es flash off|torch|interleave --ei flash_period 4] \
        [--es tonemap linear] [--ei exposure_us 0 --ei iso 0]

Defaults match the app except the size: the app records 1280x720, the twin renders 320x240 by default because
its CPU ray tracer costs ~3 s per frame per core at that size (see docs/SPEC_DEVIATIONS.md). Frames are
independent, so they render in worker processes (`render_workers`, 0 = all cores but two; output is identical
to serial rendering because each frame's noise is seeded by its index).

``flash interleave`` lights one frame in ``flash_period`` with sim3d's camera-attached torch, switched mid-readout at
the time measured on the SM-N950F (``flash_row_weights``), and reports ``controls.flash`` and ``flash`` like the app.

Without ``camera`` the app first tries the wide | tele stereo stream (report field ``capture_mode``); the twin has no
stereo shim, so it records camera 0 and reports the reason the app would give (``capture_mode()``).

writes ``files/scan_<run>.mcap`` and ``files/report_<run>.json`` (schema holoscan_core.report/1). The frames and IMU
come from sim3d's physics: a handheld helical orbit with tremor, a rolling-shutter ray-traced camera, CMOS
noise and an IMU with bias, noise, misalignment and quantisation. Like the SM-N950F, the frame headers carry
no intrinsics (no LENS_INTRINSIC_CALIBRATION); reconstruction gets them from a rig profile.

Ground truth goes to ``/data/local/tmp/sim3d_gt/<run>/gt.npz`` (outside the app's files, so the capture
contract stays blind). An injected camera-IMU offset ``t_d`` makes the reported SENSOR_TIMESTAMP early:
true start-of-exposure = t_sensor + t_d.
"""
from __future__ import annotations

import io
import json
import posixpath
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import PACKAGE, __version__
from .capture import (CHROMA_CBCR8, CHROMA_SUBSAMPLE, ENC_JFIF, FLAG_AE_LOCKED, FLAG_AF_LOCKED, FLAG_FLASH_FIRED,
                      FLAG_TORCH, TS_REALTIME, TS_UNKNOWN,
                      TYPE_ACCELEROMETER, TYPE_GYROSCOPE_UNCALIBRATED, CaptureWriter, FrameHeader, SensorEvent,
                      rgb_to_y_cbcr)
from .geom import center_crop

try:  # sim3d is only present where the twin runs; importing this module elsewhere must still work
    from sim3d.twin.device import Intent, VirtualApp
except ImportError:  # pragma: no cover
    VirtualApp = object  # type: ignore[assignment,misc]
    Intent = Any  # type: ignore[assignment,misc]

GT_ROOT = "/data/local/tmp/sim3d_gt"
from .blur import BLUR_THRESHOLD_PX as BLUR_PX_LIMIT  # one value for app HUD, twin and host keyframes
STEADY_THRESHOLD_RAD_S, STEADY_HOLD_MS = 0.05, 500
CAPABILITY_NAMES = {0: "BACKWARD_COMPATIBLE", 1: "MANUAL_SENSOR", 2: "MANUAL_POST_PROCESSING", 3: "RAW",
                    4: "PRIVATE_REPROCESSING", 5: "READ_SENSOR_SETTINGS", 6: "BURST_CAPTURE", 7: "YUV_REPROCESSING",
                    8: "DEPTH_OUTPUT", 9: "CONSTRAINED_HIGH_SPEED_VIDEO", 10: "MOTION_TRACKING",
                    11: "LOGICAL_MULTI_CAMERA", 12: "MONOCHROME", 13: "SECURE_IMAGE_DATA", 14: "SYSTEM_CAMERA",
                    15: "OFFLINE_PROCESSING"}
F_1440 = 1136.5  # twin wide-camera focal length at 1440 px width (sim3d calibration, docs/TWIN.md)
# Focus the twin holds for the whole scan (AF off), as the app does after one AF: the orbit keeps the camera about
# 0.44 m from the target (radius 0.40 m, 0.12-0.22 m above it), where AF would settle.
TWIN_FOCUS_DIOPTERS = 2.3
FOCUS_WARN_DIOPTERS = 1.0  # same as ScanRunner.FOCUS_WARN_DIOPTERS
PROFILES_DIR = Path(__file__).resolve().parents[2] / "profiles"
# Android device frame <- camera frame for a back camera with SENSOR_ORIENTATION 90 (columns: camera x, y, z).
R_DC_BACK_90 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _clamp(v: Any, lo: int, hi: int, default: int) -> int:
    try:
        return min(max(int(v), lo), hi)
    except (TypeError, ValueError):
        return default


def scan_params(ex: dict[str, Any]) -> dict[str, Any]:
    w = _clamp(ex.get("width"), 64, 1440, 320) // 2 * 2
    h = _clamp(ex.get("height"), 48, 1080, 240) // 2 * 2
    return {"duration_s": _clamp(ex.get("duration_ms"), 1000, 30000, 6000) / 1000.0, "width": w, "height": h,
            "fps": _clamp(ex.get("fps"), 2, 30, 30), "camera": str(ex.get("camera", "0")),
            "camera_requested": ex.get("camera") is not None,
            # period of one full orbit: a handheld scan circles the object in ~20 s, the scan covers part of it
            "orbit_s": _clamp(ex.get("orbit_ms"), 2000, 120000, 20000) / 1000.0,
            "t_d_s": _clamp(ex.get("t_d_us"), -20000, 20000, 3000) * 1e-6, "seed": _clamp(ex.get("seed"), 0, 2**31, 7),
            "scene": str(ex.get("scene", "calibration_stage")), "rolling_shutter_s": 0.024,
            "exposure_s": _clamp(ex.get("exposure_us"), 0, 1000000, 0) * 1e-6 or 0.004,
            "iso": _clamp(ex.get("iso"), 0, 100000, 0) or 100,
            "imu_rate_hz": 400.0, "render_workers": _clamp(ex.get("render_workers"), 0, 64, 0),
            **flash_params(ex)}


# app: FlashPlan (MIN_PERIOD, MAX_PERIOD, DEFAULT_PERIOD) and ScanParams' flash / flash_period / tonemap extras
FLASH_MODES = ("off", "torch", "interleave")
FLASH_MIN_PERIOD, FLASH_MAX_PERIOD, FLASH_DEFAULT_PERIOD = 3, 8, 4
# Twin flash: sim3d's camera-attached torch (LightSource kind "body_torch": albedo x cos(incidence) x intensity / r^2
# plus Blinn-Phong specular, ray-traced shadows), rendered without ambient and added to the unlit frame's radiance.
# Intensity 0.1 at the orbit's 0.44 m gives about half the scene light's diffuse term; sim3d offsets the light from the
# camera centre in world axes (1 cm along x), not along the phone's body.
FLASH_TWIN_INTENSITY, FLASH_TWIN_OFFSET_M = 0.1, (0.01, 0.0, 0.0)
# The SM-N950F's HAL switches the LED on FLASH_ON_DELAY_S after a lit frame's first active-array row starts exposing
# and off one frame period later (half-on 4.5-4.9 ms at 640x480 and 1280x720 with 1 ms exposures, 0.4 ms RMS jitter;
# docs/studies/flash.md), so a lit frame's top rows are dark and the next frame's top rows are lit. The twin renders
# the whole 4:3 array and applies the same timing per row.
FLASH_ON_DELAY_S = 0.0047


def flash_row_weights(p: dict[str, Any], i: int, h: int) -> np.ndarray | None:
    """Fraction of each row's exposure during which the LED is on in frame i (None: no light at all)."""
    if p.get("flash") == "torch":
        return np.ones(h)
    if p.get("flash") != "interleave":
        return None
    period, dt, e = p["flash_period"], 1.0 / p["fps"], p["exposure_s"]
    t_row = i * dt + np.arange(h) / max(1, h - 1) * p["rolling_shutter_s"]
    w = np.zeros(h)
    for j in (i, i - 1):  # the LED of a burst started in this frame or the one before
        if j >= 0 and j % period == 0:
            on = j * dt + FLASH_ON_DELAY_S
            w += np.clip((np.minimum(t_row + e, on + dt) - np.maximum(t_row, on)) / e, 0.0, 1.0)
    return w if w.any() else None


def flash_params(ex: dict[str, Any]) -> dict[str, Any]:
    """The flash extras as the app parses them (FlashPlan.mode / period, ScanParams tonemap)."""
    m = str(ex.get("flash", "")).strip().lower()
    return {"flash": m if m in FLASH_MODES else None,
            "flash_period": _clamp(ex.get("flash_period"), FLASH_MIN_PERIOD, FLASH_MAX_PERIOD, FLASH_DEFAULT_PERIOD),
            "tonemap": "linear" if ex.get("tonemap") == "linear" else None}


def flash_lit(p: dict[str, Any], i: int) -> bool:
    """Frame i is lit: interleave lights the first frame of every burst of flash_period (app: FlashPlan)."""
    if p.get("flash") == "torch":
        return True
    return p.get("flash") == "interleave" and i % p["flash_period"] == 0


def flash_controls(p: dict[str, Any]) -> dict[str, Any]:
    """session.json controls.flash (app: ScanRunner.flashControls). The twin has no tone curve to switch."""
    inter = p.get("flash") == "interleave"
    out: dict[str, Any] = {"mode": p.get("flash") or "off", "period": p["flash_period"] if inter else 0,
                           "lit_phase": 0, "tonemap_requested": p.get("tonemap") or "default",
                           "tonemap_reported": "not_modelled"}
    if p.get("tonemap"):
        out["note"] = "twin: frames keep sim3d's tone curve; the linear contrast curve is not modelled"
    return out


def flash_report(p: dict[str, Any], frames: list[Any]) -> dict[str, Any]:
    """The report's flash block (app: ScanRunner.flashReport) from the rendered frames."""
    lit = [flash_lit(p, i) for i in range(len(frames))]
    out = flash_controls(p)

    def thirds(sel: list[int]) -> list[float] | None:
        if not sel:
            return None
        h = frames[0][1].shape[0]
        return [round(float(np.mean([frames[i][1][b * h // 3:(b + 1) * h // 3].mean() for i in sel])), 2)
                for b in range(3)]

    n_lit = int(sum(lit))
    out.update(frames=len(frames), lit_requested=n_lit, lit_reported=n_lit, request_result_mismatch=0,
               fired_on_lit=n_lit, fired_on_unlit=0,
               mean_luma_lit_thirds=thirds([i for i, v in enumerate(lit) if v]),
               mean_luma_unlit_thirds=thirds([i for i, v in enumerate(lit) if not v]))
    return out


def flash_renderer(cfg, mesh, landmarks, traj):
    """A second sim3d renderer that draws only the flash: no ambient, one body_torch light with shadows."""
    from dataclasses import replace

    from sim3d.lighting import LightingScenario, LightSource
    from sim3d.renderers.tier1_cpu_raycaster import Tier1CpuRaycaster
    torch = LightSource("phone_torch", "body_torch", FLASH_TWIN_OFFSET_M, intensity=FLASH_TWIN_INTENSITY,
                        cct_kelvin=5600.0, cast_shadows=True)
    lit = replace(cfg, lighting=LightingScenario(name="twin_flash", ambient_radiance=0.0, lights=(torch,)))
    return Tier1CpuRaycaster(lit, mesh, landmarks, traj)

STEREO_CHECK_FRAMES = 8  # app: FramePairer.STEREO_CHECK_FRAMES
PROFILES_DIR = Path(__file__).resolve().parents[2] / "profiles"


def capture_mode(model: str, camera_ids: list[str], p: dict[str, Any],
                 profiles: Path = PROFILES_DIR) -> dict[str, Any]:
    """The report's ``capture_mode`` as the app's ScanRunner.openStereo decides it. A default scan (no ``camera``
    extra) tries the wide | tele stereo stream when a ``<model>-stereo`` profile ships; the twin renders no stereo
    pair header (it has no android-instruments shim), so its scans always fall back to one camera, with the reason
    the app would give."""
    m: dict[str, Any] = {"requested": "camera" if p.get("camera_requested") else "auto"}
    reason = f"camera {p['camera']} requested"
    if not p.get("camera_requested") and p.get("flash") == "interleave":
        reason = (f"flash interleave: recorded on camera {p['camera']}, the first back camera (the flash control of the "
                  "wide | tele stereo bridge is not measured)")
    elif not p.get("camera_requested"):
        name = re.sub(r"[^a-z0-9._-]", "_", f"{model}-stereo".lower())
        path = profiles / f"{name}.json"
        cams = json.loads(path.read_text(encoding="utf-8")).get("cameras", {}) if path.is_file() else None
        wide = next(((k[:-5], c) for k, c in (cams or {}).items() if k.endswith(".wide") and isinstance(c, dict)), None)
        if cams is None:
            reason = f"no stereo calibration for {model} (no bundled {model.lower()}-stereo profile)"
        elif wide is None or not wide[1].get("width") or not wide[1].get("height"):
            reason = f"the {model}-stereo profile has no <camera>.wide entry with a size"
        else:
            sid, c = wide
            m["stereo_probe"] = {"camera": sid, "size": f"{2 * int(c['width'])}x{int(c['height'])}"}
            if sid not in camera_ids:
                reason = f"no camera {sid} for the wide | tele stream"
            else:
                m["stereo_probe"].update({"checked_frames": STEREO_CHECK_FRAMES, "header_frames": 0, "waited_ms": 0})
                reason = (f"camera {sid} gave 0 of {STEREO_CHECK_FRAMES} frames with a wide | tele pair header "
                          "(needs root and android-instruments' camera shim in stereo mode)")
    m.update({"camera_id": p["camera"], "reason": reason, "mode": "mono", "header_frames": 0,
              "checked_frames": STEREO_CHECK_FRAMES})
    return m


def build_sim(p: dict[str, Any]):
    """sim3d experiment, trajectory, scene and renderer for one scan."""
    from sim3d.config import (CameraSpec, ExperimentConfig, FaultConfig, ImuSpec, RigConfig, SceneConfig,
                              TrajectoryConfig)
    from sim3d.renderers.tier1_cpu_raycaster import Tier1CpuRaycaster
    from sim3d.scene import build_scene
    from sim3d.trajectory import build_trajectory

    f = F_1440 * p["width"] / 1440.0
    cam = CameraSpec("cam0", p["width"], p["height"], f, f, p["width"] / 2.0, p["height"] / 2.0,
                     distortion_model="PINHOLE", fps=float(p["fps"]), rolling_shutter_s=p["rolling_shutter_s"],
                     exposure_s=p["exposure_s"])
    cfg = ExperimentConfig(
        name="holoscan_core_twin", backend="tier1_cpu", master_seed=p["seed"],
        rig=RigConfig(name="sm-n950f-wide", cameras=(cam,), imu=ImuSpec(rate_hz=p["imu_rate_hz"])),
        trajectory=TrajectoryConfig(pattern="helical_orbit", duration_s=max(p["orbit_s"], p["duration_s"] + 0.6),
                                    radius_m=0.40,
                                    z_min_m=0.18, z_max_m=0.28, target_xyz=(0.0, 0.0, 0.06), n_knots=12,
                                    tremor_pos_amp_m=0.0008, tremor_rot_amp_rad=0.0018),
        scene=SceneConfig(preset=p["scene"], n_landmarks=300),
        faults=FaultConfig(rolling_shutter_scale=1.0, cmos_noise_enabled=True, imu_noise_enabled=True))
    traj = build_trajectory(cfg.trajectory, tremor=cfg.tremor, master_seed=cfg.master_seed)
    mesh, landmarks, _rgb = build_scene(cfg.scene, cfg.master_seed)
    renderer = Tier1CpuRaycaster(cfg, mesh, landmarks, traj)
    # lit frames add a flash-only render (flash_lit); built only for scans that light any frame
    lights = p.get("flash") in ("interleave", "torch")
    renderer.flash_renderer = flash_renderer(cfg, mesh, landmarks, traj) if lights else None
    return cfg, cam, traj, mesh, renderer


def device_json(app: Any, p: dict[str, Any]) -> dict[str, Any]:
    """device.json as the app writes it (camera keys: see docs/FORMAT.md)."""
    tmpl_path = app.device.profile.root / "probe_template.json"
    tmpl = json.loads(tmpl_path.read_text(encoding="utf-8")) if tmpl_path.is_file() else {}
    dev = tmpl.get("device", {})
    entry = next((e for e in tmpl.get("cameras", {}).get("entries", []) if e.get("id") == p["camera"]), {})
    chars = entry.get("characteristics", {})
    physical_ids = entry.get("physical_ids") or []
    if not isinstance(chars, dict):
        chars = {}
    return {"schema": "holoscan_core.device/1", "manufacturer": dev.get("manufacturer"), "model": dev.get("model"),
            "sdk_int": dev.get("sdk_int"), "abis": dev.get("abis", []),
            "cameras": {p["camera"]: {
                "facing": {0: "front", 1: "back", 2: "external"}.get(chars.get("android.lens.facing", 1), "back"),
                "sensor_orientation": chars.get("android.sensor.orientation", 90),
                "timestamp_source": ("REALTIME" if chars.get("android.sensor.info.timestampSource", 1) == 1
                                     else "UNKNOWN"),
                "physical_size_mm": chars.get("android.sensor.info.physicalSize"),
                "pixel_array": chars.get("android.sensor.info.pixelArraySize"),
                "active_array": chars.get("android.sensor.info.activeArraySize"),
                "focal_lengths_mm": chars.get("android.lens.info.availableFocalLengths"),
                "intrinsic_calibration": chars.get("android.lens.intrinsicCalibration"),
                "pose_translation": chars.get("android.lens.poseTranslation"),
                # LENS_DISTORTION, Android order [k1, k2, k3, p1, p2] (5 floats only; API 23-27 6-float radial is separate)
                "lens_distortion": (chars.get("android.lens.distortion")
                                    if isinstance(chars.get("android.lens.distortion"), list)
                                    and len(chars.get("android.lens.distortion")) == 5 else None),
                "lens_radial_distortion": chars.get("android.lens.radialDistortion"),
                "focus_distance_calibration": chars.get("android.lens.info.focusDistanceCalibration"),
                "capabilities": [CAPABILITY_NAMES.get(c, str(c))
                                 for c in chars.get("android.request.availableCapabilities", [])],
                "ois_modes": chars.get("android.lens.info.availableOpticalStabilization", []),
                "ae_lock_available": bool(chars.get("android.control.aeLockAvailable", False)),
                "awb_lock_available": bool(chars.get("android.control.awbLockAvailable", False)),
                "physical_ids": list(physical_ids or [])}},
            "sensors": [{"type": TYPE_GYROSCOPE_UNCALIBRATED, "name": "twin gyroscope (uncalibrated)",
                         "rate_hz": p["imu_rate_hz"]},
                        {"type": TYPE_ACCELEROMETER, "name": "twin accelerometer", "rate_hz": p["imu_rate_hz"]}]}


def focus_hold_rule(calibration: Any) -> str:
    """FocusHold.rule() in the app: judge the hold by the reported distance only where LENS_FOCUS_DISTANCE is in
    diopters (LENS_INFO_FOCUS_DISTANCE_CALIBRATION APPROXIMATE = 1 or CALIBRATED = 2, as int or name), else by the
    lens state (UNCALIBRATED or not reported)."""
    if isinstance(calibration, str):
        return "distance" if calibration.upper() in ("APPROXIMATE", "CALIBRATED") else "lens_state"
    return "distance" if calibration in (1, 2) else "lens_state"


def focus_controls(model: str | None, camera: str, diopters: float, calibration: Any = None,
                   profiles_dir: Path = PROFILES_DIR, stereo_bridge: bool = False) -> dict[str, Any]:
    """controls.focus of session.json as the app's ScanRunner.focus(): focus held manually at ``diopters`` (judged by
    ``focus_hold_rule(calibration)``), and how far that is from the focus the bundled profile's intrinsics were
    measured at (``cameras.<id>.focus_diopters``). ``stereo_bridge``: the stream is the wide | tele stereo bridge,
    which echoes the requested focus and AF mode without applying them, so the hold is unverified (the twin itself
    always records mono)."""
    f: dict[str, Any] = {"mode": "unverified" if stereo_bridge else "manual", "held": not stereo_bridge,
                         "af_diopters": round(diopters, 4), "diopters": round(diopters, 4),
                         "hold_rule": focus_hold_rule(calibration)}
    if stereo_bridge:
        f["reported_mode"] = "manual"
        f["note"] = ("the wide | tele stereo bridge reports the requested focus and AF mode back without applying "
                     "them: whether focus held is not known")

    def path(name: str) -> Path:
        return profiles_dir / (re.sub(r"[^a-z0-9._-]", "_", name.lower()) + ".json")

    model = model or ""
    name = model + "-measured" if path(model + "-measured").is_file() else model  # ReconRunner.defaultProfileName
    try:
        cal = json.loads(path(name).read_text(encoding="utf-8"))["cameras"][camera]["focus_diopters"]
    except (OSError, ValueError, KeyError, TypeError):
        return f
    k: dict[str, Any] = {"profile": name.lower(), "focus_diopters": cal,
                         "delta_diopters": round(diopters - cal, 3)}
    if abs(diopters - cal) > FOCUS_WARN_DIOPTERS:
        k["warning"] = (f"focus {'near' if stereo_bridge else 'held'} at {diopters:.2f} D but the {name.lower()} intrinsics were measured at "
                        f"{cal:.2f} D: the focal length may differ from the profile")
    f["calibration"] = k
    return f


_WORKER: dict[str, Any] = {}


def _render_one(cfg, cam, renderer, i: int, t: float, lit: np.ndarray | bool | None = None):
    from sim3d.sensors import apply_cmos_and_optics
    from sim3d.trajectory import OisOscillator, OisSpec
    fr = renderer.render_camera_stream(cam, np.array([t]), OisOscillator(OisSpec(enabled=False), dt=0.001))[0]
    lin = fr.rgb_linear.reshape(cam.height, cam.width, 3)
    w = np.ones(cam.height) if lit is True else lit if isinstance(lit, np.ndarray) else None
    if w is not None:  # the torch's light, same instant and rows, for the fraction of each row's exposure it is on
        fl = renderer.flash_renderer.render_camera_stream(cam, np.array([t]), OisOscillator(OisSpec(enabled=False),
                                                                                           dt=0.001))[0]
        lin = lin + fl.rgb_linear.reshape(cam.height, cam.width, 3) * w[:, None, None]
    rgb = apply_cmos_and_optics(lin, cam, cfg.faults, cfg.master_seed, i)
    # like the app: the Y plane plus Cb, Cr at one sample per 4 x 4 pixels (JFIF; the luma is the grey the twin
    # always wrote, 0.299 R + 0.587 G + 0.114 B)
    gray, cbcr = rgb_to_y_cbcr(rgb)
    # every 4th pixel's rendered colour goes to the ground truth (visible_rgb), never into the capture
    rgb_gt = np.clip(np.round(rgb[::4, ::4]), 0, 255).astype(np.uint8)
    return float(fr.t_true_s), gray, fr.depth_m, cbcr, rgb_gt


def _worker_init(p: dict[str, Any]) -> None:
    cfg, cam, _traj, _mesh, renderer = build_sim(p)
    _WORKER.update(cfg=cfg, cam=cam, renderer=renderer, p=p)


def _worker_frames(job: tuple[list[int], list[float]]):
    w = _WORKER
    return [(i, *_render_one(w["cfg"], w["cam"], w["renderer"], i, t, flash_row_weights(w["p"], i, w["cam"].height)))
            for i, t in zip(*job)]


def render_workers(p: dict[str, Any], n_frames: int) -> int:
    """Worker processes for rendering: the `render_workers` extra, else all cores but two (frames are independent
    and each is seeded by its index, so the result does not depend on the count)."""
    import os
    req = p.get("render_workers", 0)
    k = req if req > 0 else max(1, (os.cpu_count() or 1) - 2)
    return max(1, min(k, n_frames // 4 or 1))


def render_scan(p: dict[str, Any], stop=lambda: False):
    """Render frames and IMU. Returns (cam, frames [(t_true_s, gray, depth, cbcr, rgb_gt)], imu dict, traj, mesh)."""
    from sim3d.sensors import synthesize_imu

    cfg, cam, traj, mesh, renderer = build_sim(p)
    t0 = traj.t_start + 0.3
    n = int(p["duration_s"] * p["fps"])
    times = t0 + np.arange(n) / p["fps"]
    imu = synthesize_imu(traj, cfg.rig.imu, cfg.faults, cfg.master_seed)
    t_imu = np.asarray(imu["t_ns"]) * 1e-9
    keep = (t_imu >= times[0] - 0.25) & (t_imu <= times[-1] + 0.25)  # sensors run only while scanning
    imu = {k: (np.asarray(v)[keep] if np.ndim(v) and len(v) == len(t_imu) else v) for k, v in imu.items()}
    workers = render_workers(p, n)
    frames: list[Any] = [None] * n
    if workers == 1:
        for i, t in enumerate(times):
            if stop():
                return None
            frames[i] = _render_one(cfg, cam, renderer, i, float(t), flash_row_weights(p, i, cam.height))
        return cam, frames, imu, traj, mesh
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = [(list(range(k, min(k + 4, n))), [float(t) for t in times[k:k + 4]]) for k in range(0, n, 4)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(p,)) as ex:
        futs = [ex.submit(_worker_frames, j) for j in jobs]
        for f in as_completed(futs):
            if stop():
                for g in futs:
                    g.cancel()
                return None
            for i, *fr in f.result():
                frames[i] = tuple(fr)
    return cam, frames, imu, traj, mesh


def ground_truth(p, cam, frames, imu, traj, mesh, to_boot) -> dict[str, np.ndarray]:
    t_s = imu["t_ns"] * 1e-9
    R = np.empty((len(t_s), 3, 3))
    P = np.empty((len(t_s), 3))
    for k, t in enumerate(t_s):
        R[k], P[k] = traj.camera_pose(float(t), cam, None)
    # visible surface: back-project every 4th depth pixel of every frame with its row pose
    pts, cols = [], []
    h, w = cam.height, cam.width
    vv, uu = np.mgrid[0:h:4, 0:w:4]
    for fr in frames:
        t_true, depth = fr[0], fr[2]
        d = depth.reshape(h, w)[vv, uu]
        ok = d > 0
        if len(fr) > 4:  # rendered colour of the same pixels, in the order the points are appended (row-major)
            cols.append(fr[4][ok])
        rows = vv[ok]
        x = (uu[ok] + 0.5 - cam.cx) / cam.fx * d[ok]
        y = (vv[ok] + 0.5 - cam.cy) / cam.fy * d[ok]
        for r in np.unique(rows):
            Rr, pr = traj.camera_pose(t_true + r / (h - 1) * p["rolling_shutter_s"], cam, None)
            m = rows == r
            pts.append(np.stack([x[m], y[m], d[ok][m]], 1) @ Rr.T + pr)
    from sim3d.math_se3 import GRAVITY_W
    gt = {"t_ns": to_boot(t_s), "R_wc": R, "p_wc": P, "visible_points": np.concatenate(pts).astype(np.float32),
          "mesh_vertices": mesh.vertices.astype(np.float32), "mesh_faces": mesh.faces.astype(np.int32),
          "gravity_w": np.asarray(GRAVITY_W, dtype=np.float64), "t_d_s": np.float64(p["t_d_s"]),
          "K_opencv": np.array([cam.fx, cam.fy, cam.cx - 0.5, cam.cy - 0.5]), "R_dc": R_DC_BACK_90}
    if cols and len(cols) == len(frames):
        gt["visible_rgb"] = np.concatenate(cols).astype(np.uint8)  # sRGB codes, one row per visible point
    return gt


def header_gyro_norms(t_sensor_ns: np.ndarray, window_ns: int, t_gyro_ns: np.ndarray, gyro: np.ndarray,
                      bias: np.ndarray | None = None) -> np.ndarray:
    """Mean bias-corrected |gyro| over [t_sensor, t_sensor + window] (BOOTTIME), the header's gyro_norm_rad_s;
    NaN where the window holds no gyro sample."""
    w = np.linalg.norm(np.asarray(gyro, dtype=np.float64) - (0.0 if bias is None else bias), axis=1)
    c = np.concatenate([[0.0], np.cumsum(w)])
    lo = np.searchsorted(t_gyro_ns, t_sensor_ns, side="left")
    hi = np.searchsorted(t_gyro_ns, t_sensor_ns + window_ns, side="right")
    n = hi - lo
    return np.where(n > 0, (c[hi] - c[lo]) / np.maximum(n, 1), np.nan)


def camera_clock_offset_ns(p: dict[str, Any]) -> int:
    """What the app computes when the camera clock is UNKNOWN: min over frames of (arrival - t_sensor)."""
    return int((p["exposure_s"] + p["rolling_shutter_s"]) * 1e9) + 30_000_000


def write_capture(path_host: str, p: dict[str, Any], dev: dict, session: dict, run_id: str, cam, frames, imu,
                  to_boot) -> dict[str, Any]:
    exp_ns, ro_ns = int(p["exposure_s"] * 1e9), int(p["rolling_shutter_s"] * 1e9)
    # The twin renders row r of the stream at t + r / (h - 1) * rolling_shutter_s. Like the phone (Camera2), the header
    # reports timestamp and skew for the active array's first and last rows; a stream of another aspect is its centre
    # band (pipeline.apply_crop_timing undoes this). No-op for a 4:3 stream on the 4:3 array.
    aa = dev["cameras"][p["camera"]].get("active_array") or [0, 0, cam.width, cam.height]
    H0 = float(aa[3] - aa[1])
    _, oy, s = center_crop(float(aa[2] - aa[0]), H0, cam.width, cam.height)
    first = oy + 0.5 / s - 0.5 if oy >= 0.25 else 0.0
    if first:
        ro_ns = int(round(p["rolling_shutter_s"] * 1e9 * (H0 - 1) * s / (cam.height - 1)))
    lead_s = ro_ns * 1e-9 * first / (H0 - 1)
    create_ns = int(to_boot(np.array([frames[0][0] - 0.2]))[0])
    w = CaptureWriter(path_host, f"holoscan-core-twin/{__version__}", json.dumps(dev), json.dumps(session), create_ns,
                      {"run_id": run_id})
    msgs: list[tuple[int, int, Any]] = []
    t_ns = to_boot(imu["t_ns"] * 1e-9)
    gyro_d, acc_d = imu["gyro"] @ R_DC_BACK_90.T, imu["accel"] @ R_DC_BACK_90.T
    ts_known = dev["cameras"][p["camera"]].get("timestamp_source") == "REALTIME"
    t_sens = to_boot(np.array([f[0] for f in frames]) - p["exposure_s"] / 2 - p["t_d_s"] - lead_s)
    # the twin's uncalibrated gyro reports a zero bias estimate (values[3:6]), so the correction is zero
    gnorm = header_gyro_norms(t_sens, exp_ns + ro_ns, t_ns, gyro_d, np.zeros(3))
    for i, fr in enumerate(frames):
        gray = fr[1]
        cbcr = fr[3] if len(fr) > 3 else None  # (t_true, gray, depth) frames stay luma-only
        t_sensor = int(t_sens[i])
        hd = FrameHeader(t_sensor_ns=t_sensor, exposure_ns=exp_ns, frame_duration_ns=int(1e9 / p["fps"]),
                         rolling_shutter_skew_ns=ro_ns, frame_number=i, iso=p.get("iso", 100),
                         focus_distance_diopters=TWIN_FOCUS_DIOPTERS,
                         focal_length_mm=4.3, width=cam.width, height=cam.height, row_stride=cam.width,
                         payload_bytes=cam.width * cam.height + (0 if cbcr is None else cbcr.size),
                         flags=FLAG_AE_LOCKED | FLAG_AF_LOCKED | (FLAG_TORCH | FLAG_FLASH_FIRED if flash_lit(p, i) else 0),
                         gyro_norm_rad_s=float(gnorm[i]), timestamp_source=TS_REALTIME if ts_known else TS_UNKNOWN,
                         t_arrival_ns=t_sensor + exp_ns + ro_ns + 30_000_000)
        if cbcr is not None:
            hd.chroma_format, hd.chroma_subsample, hd.colour_encoding = CHROMA_CBCR8, CHROMA_SUBSAMPLE, ENC_JFIF
        msgs.append((hd.t_arrival_ns, 0, (hd, gray.tobytes() + (b"" if cbcr is None else cbcr.tobytes()))))
    for k in range(len(t_ns)):
        msgs.append((int(t_ns[k]) + 2_000_000, 1, SensorEvent(int(t_ns[k]), TYPE_GYROSCOPE_UNCALIBRATED, 0,
                                                              (*gyro_d[k], 0.0, 0.0, 0.0))))
        msgs.append((int(t_ns[k]) + 2_000_000, 2, SensorEvent(int(t_ns[k]), TYPE_ACCELEROMETER, 3, tuple(acc_d[k]))))
    msgs.sort(key=lambda m: (m[0], m[1]))
    for arrival, kind, payload in msgs:
        if kind == 0:
            w.write_frame(p["camera"], payload[0], payload[1], arrival)
        else:
            w.write_sensor(payload, arrival)
    stats = {"frames": w.frames, "sensor_events": w.sensor_events, "dropped_frames": 0, "queue_overflows": 0}
    w.close(json.dumps(stats), msgs[-1][0] + 1)
    f_px = 0.5 * (cam.fx + cam.fy)
    blur = gnorm * f_px * p["exposure_s"]
    stats["_blurry_frames"] = int(np.sum(blur > BLUR_PX_LIMIT))
    stats["_gyro_norm_rad_s"] = float(np.nanmean(gnorm)) if np.isfinite(gnorm).any() else None
    return stats


RECON_STAGES = ("load", "gyro", "tracks", "init", "ba", "viba", "depth", "fusion", "mesh", "export")

_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def validate_run_id(run_id: str) -> str:
    """A run_id becomes part of file names (report_<run_id>.json, scan_<run_id>.mcap): only [A-Za-z0-9._-],
    starting alphanumeric, no '..', at most 64 chars (matches Android ScanParams.sanitize)."""
    run_id = str(run_id)
    if not _RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
        raise ValueError(f"run_id {run_id!r} is not safe for a file name (want [A-Za-z0-9][A-Za-z0-9._-]{{0,63}}, no '..')")
    return run_id


def recon_done(summary: dict[str, Any], out_rel: str, seconds: float, error: str | None,
               warnings: list[str]) -> dict[str, Any]:
    """The onReconDone payload of the app (ReconRunner.run), from recon.json."""
    ok = error is None
    st = "done" if ok else "pending"
    d: dict[str, Any] = {"status": "ok" if ok else "failed", "error": error or "", "dir": out_rel, "seconds": seconds,
                         "stages": [{"name": s, "status": st} for s in RECON_STAGES],
                         "warnings": warnings + list(summary.get("warnings", []))}
    if ok:
        dense = summary.get("dense") or {}
        metrics = {"frames": summary.get("frames"), "n_tracks": summary.get("n_tracks"),
                   "reproj_rms_px": summary.get("reproj_rms_px"), "inlier_ratio": summary.get("inlier_ratio"),
                   "scale": summary.get("scale"), "scale_sigma": summary.get("scale_sigma"),
                   "t_d_ms": None if summary.get("t_d_s") is None else 1e3 * summary["t_d_s"]}
        if "readout_ms" in summary:  # as ReconRunner.metrics: the readout the outputs use
            metrics.update(readout_ms=summary.get("readout_ms"), readout_sigma_ms=summary.get("readout_sigma_ms"),
                           readout_freed=bool(summary.get("readout_freed")))
        metrics.update({"path_length_m": summary.get("path_length_m"), "vertices": dense.get("mesh_vertices"),
                        "faces": dense.get("mesh_faces"), "points": dense.get("n_points"),
                        "bbox_m": dense.get("bbox_m"), "seconds": seconds})
        d.update(mesh_url=f"bridge:{out_rel}/mesh.glb", ply_url=f"bridge:{out_rel}/mesh.ply",
                 stl_url=f"bridge:{out_rel}/mesh.stl", recon=summary, metrics=metrics)
    return d


class ScanApp(VirtualApp):  # type: ignore[misc,valid-type]
    package = PACKAGE
    label = "HoloScan Core"

    def report(self, run_id: str, body: dict[str, Any]) -> str:
        run_id = validate_run_id(run_id)
        path = posixpath.join(self.files_dir, f"report_{run_id}.json")
        body = {"schema": "holoscan_core.report/1", "run_id": run_id, "app_version": __version__, **body,
                "sim3d_twin": {"twin": True, "profile": self.device.profile.root.name,
                               "physics": "sim3d tier1_cpu raycaster + synthesize_imu"}}
        self.device.vfs.write(path, (json.dumps(body, indent=2) + "\n").encode())
        return path

    def run(self, intent: Intent) -> None:
        ex = intent.extras
        action = str(ex.get("action", "ui"))
        if action == "ui":
            self.log("I", "HoloScan", "scan UI shown; waiting for an action intent")
            self.stop_event.wait()
            return
        run_id = str(ex.get("run_id") or time.strftime("%H%M%S-twin"))
        try:
            run_id = validate_run_id(run_id)
        except ValueError as e:
            self.log("E", "HoloScan", str(e))
            return
        p = scan_params(ex)
        if action == "probe":
            self.report(run_id, {"action": "probe", "status": "ok", "device": device_json(self, p), "errors": []})
        elif action == "selftest":
            self.report(run_id, {"action": "selftest", "status": "ok", "errors": [],
                                 "native": {"census": "not run (twin has no NDK runtime)"},
                                 "vulkan_sweep": [{"available": False, "parity": "skipped",
                                                   "error": "twin has no GPU"}]})
        elif action == "scan":
            self.scan(run_id, p)
        elif action == "reconstruct":
            self.reconstruct(run_id, str(ex.get("source_run") or run_id), p, ex.get("profile"))
        else:
            self.report(run_id, {"action": action, "status": "error", "errors": [f"unknown action {action}"]})
        self.log("I", "HoloScan", f"{action} {run_id} done")

    def reconstruct(self, run_id: str, source: str, p: dict[str, Any], profile: str | None = None) -> None:
        """Models the app's on-device reconstruction (ScanActivity.startRecon -> holoscan_core::run_recon): rebuilds
        scan_<source>.mcap into recon_<source>/ and reports the same 'recon' payload the app sends to its UI. The twin
        runs the same C++ core as a host process (holoscan_recon, $HOLOSCAN_RECON or PATH) or, without it, the
        Python reference pipeline; it never executes the APK."""
        import os
        import shutil
        import subprocess

        try:
            source = validate_run_id(source)
        except ValueError as e:
            self.report(run_id, {"action": "reconstruct", "status": "error", "source_run": source,
                                 "errors": [str(e)]})
            return
        src = posixpath.join(self.files_dir, f"scan_{source}.mcap")
        host_src = Path(self.device.vfs.host(src))
        if not host_src.is_file():
            self.report(run_id, {"action": "reconstruct", "status": "error", "source_run": source,
                                 "errors": [f"no capture scan_{source}.mcap"]})
            return
        out_dev = posixpath.join(self.files_dir, f"recon_{source}")
        self.device.vfs.mkdir(out_dev, parents=True)
        host_out = Path(self.device.vfs.host(out_dev))
        profiles = Path(__file__).resolve().parents[2] / "profiles"
        if profile:  # --es profile <name>: a bundled profile by name, as the app's assets; missing = error, no fallback
            named = profiles / (re.sub(r"[^a-z0-9._-]", "_", str(profile).lower()) + ".json")
            if not named.is_file():
                self.report(run_id, {"action": "reconstruct", "status": "error", "source_run": source,
                                     "errors": [f"no bundled rig profile {profile}"]})
                return
            prof: str | None = str(named)
        else:
            prof = os.environ.get("HOLOSCAN_PROFILE") or str(profiles / "sm-n950f.json")
            prof = prof if Path(prof).is_file() else None
        exe = os.environ.get("HOLOSCAN_RECON") or shutil.which("holoscan_recon")
        warnings = ["twin: reconstruction ran on the host (" + ("native C++ core" if exe else "Python reference")
                    + "), not inside the APK"]
        if prof is None:
            warnings.append("no rig profile found: intrinsics from the capture metadata")
        t0 = time.time()
        err = None
        try:
            if exe:
                # --defer-exports: the app leaves mesh.stl and points.step for export time (ReconRunner)
                cmd = [exe, str(host_src), str(host_out), "--camera", p["camera"], "--defer-exports"] + (
                    ["--profile", prof] if prof else [])
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, check=False)
                if r.returncode != 0:
                    err = (r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[-1]
            else:
                from .pipeline import run as py_run
                py_run(host_src, host_out, prof, camera_id=p["camera"], log=lambda s: None)
                (host_out / "mesh.stl").unlink(missing_ok=True)  # deferred in the app, as with the native core
        except Exception as e:  # noqa: BLE001 - reported, like the app does
            err = str(e)
        seconds = round(time.time() - t0, 1)
        summary = {}
        if err is None:
            try:
                summary = json.loads((host_out / "recon.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                err = f"no recon.json: {e}"
        done = recon_done(summary, f"recon_{source}", seconds, err, warnings)
        self.report(run_id, {"action": "reconstruct", "status": "ok" if err is None else "error", "source_run": source,
                             "recon": done, "errors": [] if err is None else [err]})

    def scan(self, run_id: str, p: dict[str, Any]) -> None:
        if p["camera"] not in self.device.camera_ids():
            self.report(run_id, {"action": "scan", "status": "error", "errors": [f"no camera {p['camera']}"]})
            return
        t_wall = time.time()
        self.log("I", "HoloScan", f"scan {run_id}: {p['width']}x{p['height']} {p['fps']} fps {p['duration_s']} s")
        out = render_scan(p, stop=self.stop_event.is_set)
        if out is None:
            return
        cam, frames, imu, traj, mesh = out
        base_ns = self.device.boottime_ns()
        t_ref = frames[0][0] - 0.25

        def to_boot(t_s):
            return (base_ns + np.round((np.asarray(t_s) - t_ref) * 1e9)).astype(np.int64)

        dev = device_json(self, p)
        session = {"schema": "holoscan_core.session/1", "run_id": run_id, "camera_id": p["camera"], "width": p["width"],
                   "height": p["height"], "target_fps": p["fps"], "duration_ms": int(p["duration_s"] * 1000),
                   "controls": {"ae_lock": True, "af_lock": True, "awb_lock": True, "ois": "off",
                                "noise_reduction": "off", "edge": "off",
                                "exposure_ns": int(p["exposure_s"] * 1e9), "iso": p.get("iso", 100),
                                "focus": focus_controls(
                                    dev.get("model"), p["camera"], TWIN_FOCUS_DIOPTERS,
                                    dev["cameras"][p["camera"]].get("focus_distance_calibration")),
                                "flash": flash_controls(p)},
                   "preview": False, "thermal_status": None}
        fcal = session["controls"]["focus"].get("calibration") or {}
        warnings = [fcal["warning"]] if "warning" in fcal else []
        unknown_clock = dev["cameras"][p["camera"]].get("timestamp_source") != "REALTIME"
        if unknown_clock:  # value to ADD to t_sensor_ns to get BOOTTIME
            session["camera_clock_offset_ns"] = camera_clock_offset_ns(p)
        mcap_dev = posixpath.join(self.files_dir, f"scan_{run_id}.mcap")
        stats = write_capture(str(self.device.vfs.host(mcap_dev)), p, dev, session, run_id, cam, frames, imu,
                              to_boot)
        gt = ground_truth(p, cam, frames, imu, traj, mesh, to_boot)
        buf = io.BytesIO()
        np.savez_compressed(buf, **gt)
        gt_dir = posixpath.join(GT_ROOT, run_id)
        self.device.vfs.mkdir(gt_dir, parents=True)
        self.device.vfs.write(posixpath.join(gt_dir, "gt.npz"), buf.getvalue())
        blurry, gyro_mean = stats.pop("_blurry_frames"), stats.pop("_gyro_norm_rad_s")
        self.report(run_id, {"action": "scan", "status": "ok", "mcap": mcap_dev, **stats,
                             "steady": {"gyro": True, "passed": True, "waited_ms": 0,
                                        "threshold_rad_s": STEADY_THRESHOLD_RAD_S, "hold_ms": STEADY_HOLD_MS,
                                        "norm_rad_s": gyro_mean},
                             "camera_configure": f"{p['width']}x{p['height']} ok",
                             "capture_mode": capture_mode(str(dev.get("model") or ""),
                                                          [str(c) for c in self.device.camera_ids()], p),
                             "torch": p.get("flash") == "torch", "flash": flash_report(p, frames),
                             "blurry_frames": blurry, "blur_px_limit": BLUR_PX_LIMIT,
                             "camera_clock_offset_ns_final": session.get("camera_clock_offset_ns"),
                             "duration_ms": int(p["duration_s"] * 1000), "warnings": warnings, "errors": [],
                             "render_wall_s": round(time.time() - t_wall, 1)})
