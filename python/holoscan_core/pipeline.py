"""Pose pipeline: capture -> gyro attitude -> KLT tracks -> rolling-shutter SfM -> metric scale -> gravity frame.

Output poses are camera-to-world (R_wc, p_wc) at frame anchors (mid-exposure of the middle row), in a metric
world frame whose origin is the first camera centre and whose z axis points up (against gravity)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .blur import BLUR_THRESHOLD_PX, blur_from_header, blur_stats, frame_blur_px
from .capture import (FLAG_FLASH_FIRED, FLAG_TORCH, TS_REALTIME, TYPE_ACCELEROMETER,
                      TYPE_ACCELEROMETER_UNCALIBRATED, TYPE_GYROSCOPE, TYPE_GYROSCOPE_UNCALIBRATED, Capture,
                      load_capture)
from .geom import Intrinsics, camera_rotation, center_crop, load_profile, resolve_intrinsics
from .imu import GyroIntegrator
from .scale import IntraFrameMotion, ScaleResult, estimate_scale, gravity_alignment
from .sfm import (FrameTiming, SfmResult, bundle_adjust, interp_pos, interp_weights, linear_init,
                  position_covariance)
from .tracks import Tracks, track_frames
from .viba import vi_bundle_adjust


@dataclass
class PoseResult:
    camera_id: str
    intr: Intrinsics
    timing: FrameTiming
    gyro: GyroIntegrator
    sfm: SfmResult
    scale: ScaleResult
    R_align: np.ndarray            # gravity-aligned world <- first-camera world
    anchor_ns: np.ndarray          # boot ns of each frame anchor (with estimated t_d)
    R_wc: np.ndarray               # (n, 3, 3) metric, gravity-aligned
    p_wc: np.ndarray               # (n, 3) metres
    points_w: np.ndarray           # sparse points (metres, aligned world)
    info: dict = field(default_factory=dict)
    intra: IntraFrameMotion | None = None  # accelerometer intra-frame motion (None: interpolate anchors)
    blur_px: np.ndarray | None = None      # (n,) gyro-derived motion blur per frame (blur.py)

    def pose_at_rows(self, frame: int, rows: np.ndarray, t_d: float | None = None):
        """Camera-to-world rotation and centre for image rows of one frame (rolling shutter)."""
        td = self.sfm.t_d if t_d is None else t_d
        fr = np.full(len(rows), frame)
        t = self.timing.row_times(self.gyro, fr, rows.astype(np.float64), td)
        R = self.R_align @ self.gyro.rotation_s(t, self.sfm.b_g)
        if self.intra is not None:
            return R, self.p_wc[frame] + self.intra.metric(fr, rows, td) @ self.R_align.T
        anchors = self.timing.anchors(self.gyro, td)
        p = interp_pos(self.p_wc, *interp_weights(anchors, t, fr))
        return R, p


def flash_exclusion(cap: Capture) -> dict | None:
    """Set the lit frames aside for an interleave capture (docs/FORMAT.md, matching core/src/flash.cpp):
    every lit frame and the frame after each (spill). Only applies when controls.flash.mode is 'interleave'
    and 0 < n_lit < len(frames). Mutates cap.frames; returns the recon.json 'flash' dict or None."""
    flash = (cap.session.get("controls") or {}).get("flash", {}) or {}
    if not isinstance(flash, dict) or flash.get("mode") != "interleave":
        return None
    n_lit = sum(1 for f in cap.frames if f.header.flags & FLAG_TORCH)
    if n_lit == 0 or n_lit == len(cap.frames):
        return None
    try:
        period_recorded = int(flash.get("period") or 0)
    except (TypeError, ValueError):
        period_recorded = 0
    unlit, spill, gaps = [], [], []
    fired_unlit = 0
    last = -1
    after_lit = False
    for k, f in enumerate(cap.frames):
        is_lit = bool(f.header.flags & FLAG_TORCH)
        if is_lit:
            if last >= 0:
                gaps.append(k - last)
            last = k
        elif after_lit:
            spill.append(f)
        else:
            if f.header.flags & FLAG_FLASH_FIRED:
                fired_unlit += 1
            unlit.append(f)
        after_lit = is_lit
    cap.frames = unlit
    gaps.sort()
    period_median = gaps[len(gaps) // 2] if gaps else 0
    irregular_gaps = sum(1 for g in gaps if g != period_recorded)
    return {
        "lit_frames": int(n_lit),
        "spill_frames": int(len(spill)),
        "unlit_frames": int(len(unlit)),
        "period_recorded": int(period_recorded),
        "period_median": int(period_median),
        "irregular_gaps": int(irregular_gaps),
        "period_matches": bool(period_median == period_recorded),
        "fired_on_unlit": int(fired_unlit),
        "pose_and_dense": "clean unlit frames only",
    }


def pose_check(pr: PoseResult) -> dict:
    """The docs/UNITS.md pose gates (matching core/src/recon.cpp PoseCheck::json())."""
    max_rms_px, min_inlier_ratio, max_scale_rel_sigma = 1.5, 0.5, 0.05
    rms = float(pr.sfm.rms_px)
    inlier = float(pr.sfm.inlier_ratio)
    scale = float(pr.scale.s)
    sigma = float(pr.scale.sigma_s)
    scale_rel_sigma = sigma / scale if (np.isfinite(scale) and scale > 0 and np.isfinite(sigma)) else None
    path_length_m = float(np.sum(np.linalg.norm(np.diff(pr.p_wc, axis=0), axis=1))) if len(pr.p_wc) >= 2 else 0.0
    failures: list[str] = []
    warnings: list[str] = []
    if not (np.isfinite(scale) and scale > 0):
        failures.append(f"scale {scale:g} is not a positive number")
    if not (np.isfinite(rms) and rms <= max_rms_px):
        failures.append(f"reprojection RMS {rms:.2f} px is above {max_rms_px:.1f} px")
    if not (np.isfinite(inlier) and inlier >= min_inlier_ratio):
        failures.append(f"only {100.0 * inlier:.0f} % of tracked observations fit (at least {100.0 * min_inlier_ratio:.0f} % needed)")
    if not np.isfinite(path_length_m):
        failures.append("the camera path is not finite")
    if scale_rel_sigma is not None and scale_rel_sigma > max_scale_rel_sigma:
        warnings.append(f"metric scale is uncertain: +- {100.0 * scale_rel_sigma:.1f} % (gate {100.0 * max_scale_rel_sigma:.0f} %)")
    return {
        "ok": len(failures) == 0,
        "reproj_rms_px": rms if np.isfinite(rms) else None,
        "max_rms_px": max_rms_px,
        "inlier_ratio": inlier if np.isfinite(inlier) else None,
        "min_inlier_ratio": min_inlier_ratio,
        "scale_rel_sigma": scale_rel_sigma,
        "max_scale_rel_sigma": max_scale_rel_sigma,
        "path_length_m": path_length_m if np.isfinite(path_length_m) else None,
        "failures": failures,
        "warnings": warnings,
    }


def imu_in_camera(cap: Capture, R_dc: np.ndarray):
    # Uncalibrated gyro first: no online bias jumps (BA estimates the bias); calibrated accel first.
    gs = cap.sensor(TYPE_GYROSCOPE_UNCALIBRATED, TYPE_GYROSCOPE)
    as_ = cap.sensor(TYPE_ACCELEROMETER, TYPE_ACCELEROMETER_UNCALIBRATED)
    if gs is None or as_ is None or len(gs[1]) < 10 or len(as_[1]) < 10:
        raise ValueError("capture has too few gyroscope/accelerometer events for visual-inertial recon")
    g, a = gs[1], as_[1]
    # v_c = R_dc^T v_d (row vectors: v @ R_dc)
    return cap.sensor_times(gs[0]), g[:, 2:5] @ R_dc, cap.sensor_times(as_[0]), a[:, 2:5] @ R_dc


def frame_timing(cap: Capture) -> FrameTiming:
    h = cap.frames[0].header
    return FrameTiming(np.array([f.header.t_sensor_ns for f in cap.frames], np.int64),
                       np.array([f.header.exposure_ns for f in cap.frames]) * 1e-9,
                       np.array([f.header.rolling_shutter_skew_ns for f in cap.frames]) * 1e-9, h.height)


def apply_camera_clock(cap: Capture, warnings: list[str]) -> dict:
    """Frames stamped with an UNKNOWN time base (timestamp_source 0) may not share the IMU (BOOTTIME) clock.
    If the capture metadata carries session["camera_clock_offset_ns"] (value to ADD to t_sensor_ns), apply it to
    those frames; otherwise assume BOOTTIME and warn (t_d then has to absorb any offset)."""
    n = len(cap.frames)
    unknown = [f for f in cap.frames if f.header.timestamp_source != TS_REALTIME]
    info = {"timestamp_source": ("realtime" if not unknown else "unknown" if len(unknown) == n else "mixed"),
            "unknown_frames": len(unknown), "camera_clock_offset_applied": False, "camera_clock_offset_ns": 0}
    off = cap.session.get("camera_clock_offset_ns")
    try:
        off = None if off is None else int(round(float(off)))
    except (TypeError, ValueError):
        warnings.append(f"session camera_clock_offset_ns {off!r} is not a number; ignored")
        off = None
    if not unknown:
        if off:
            warnings.append(f"camera_clock_offset_ns {off} ignored: frames are stamped on the REALTIME clock")
        return info
    if off is not None:
        for f in unknown:
            f.header.t_sensor_ns += off
        info.update(camera_clock_offset_applied=True, camera_clock_offset_ns=off)
        warnings.append(f"{len(unknown)}/{n} frames have an UNKNOWN timestamp source; applied "
                        f"camera_clock_offset_ns {off} from the session metadata")
    else:
        warnings.append(f"{len(unknown)}/{n} frames have an UNKNOWN timestamp source and the session has no "
                        "camera_clock_offset_ns: assuming the camera clock equals the IMU clock "
                        "(t_d absorbs any offset)")
    return info


def apply_rolling_shutter_fallback(cap: Capture, camera_id: str, profile: dict, warnings: list[str]) -> dict:
    """Header rolling_shutter_skew_ns == 0 means unreported: use the profile readout (cameras[id].rolling_shutter_ms)
    else keep 0 (global shutter) and warn."""
    zero = [f for f in cap.frames if f.header.rolling_shutter_skew_ns <= 0]
    info = {"rolling_shutter_source": "header" if not zero else "none", "rolling_shutter_ms": None}
    ms = profile.get("cameras", {}).get(camera_id, {}).get("rolling_shutter_ms")
    if zero and ms is not None and float(ms) > 0:
        for f in zero:
            f.header.rolling_shutter_skew_ns = int(round(float(ms) * 1e6))
        info.update(rolling_shutter_source="profile", rolling_shutter_ms=float(ms))
        warnings.append(f"{len(zero)}/{len(cap.frames)} frames report no rolling-shutter skew; using the profile "
                        f"readout {float(ms):g} ms")
    elif zero:
        warnings.append(f"{len(zero)}/{len(cap.frames)} frames report no rolling-shutter skew and the profile has "
                        "no rolling_shutter_ms: treating the shutter as global (skew 0)")
    info.update(apply_crop_timing(cap, camera_id, profile))
    return info


def apply_crop_timing(cap: Capture, camera_id: str, profile: dict) -> dict:
    """Camera2 SENSOR_TIMESTAMP and SENSOR_ROLLING_SHUTTER_SKEW refer to the first and last rows of the sensor active
    array, but a stream of another aspect is a centre crop of it (the SM-N950F reports 32.0 ms skew for 1440x1080
    and 1280x720 alike). Move each frame's timestamp to its first stream row and shrink the skew to the band's rows,
    so row r is exposed at t + r / (h - 1) * skew as the rest of the pipeline assumes."""
    aa = cap.device.get("cameras", {}).get(camera_id, {}).get("active_array")
    pc = profile.get("cameras", {}).get(camera_id, {})
    if aa and len(aa) == 4 and aa[2] > aa[0] and aa[3] > aa[1]:
        W0, H0 = float(aa[2] - aa[0]), float(aa[3] - aa[1])
    elif pc.get("width") and pc.get("height"):
        W0, H0 = float(pc["width"]), float(pc["height"])
    else:
        return {"crop_timing": None}
    out = None
    for f in cap.frames:
        h = f.header
        _, oy, s = center_crop(W0, H0, h.width, h.height)
        if oy < 0.25 or h.rolling_shutter_skew_ns <= 0 or h.height < 2:
            continue
        skew = float(h.rolling_shutter_skew_ns)
        h.t_sensor_ns += int(round(skew * (oy + 0.5 / s - 0.5) / (H0 - 1)))
        h.rolling_shutter_skew_ns = int(round(skew * (h.height - 1) / s / (H0 - 1)))
        out = {"active_rows": H0, "first_row": oy + 0.5 / s - 0.5, "offset_ms": skew * (oy + 0.5 / s - 0.5) / (H0 - 1) * 1e-6,
               "stream_skew_ms": h.rolling_shutter_skew_ns * 1e-6}
    return {"crop_timing": out}


def estimate_poses(cap: Capture, profile: dict, camera_id: str | None = None, max_features: int = 400,
                   t_d0: float = 0.0, vi_outer: int = 3, log=print) -> PoseResult:
    if not cap.frames:
        raise ValueError("capture has no frames")
    camera_id = camera_id or cap.frames[0].camera_id
    cap.frames = [f for f in cap.frames if f.camera_id == camera_id]
    flash_info = flash_exclusion(cap)
    if len(cap.frames) < 5:
        raise ValueError(f"camera {camera_id}: only {len(cap.frames)} frames")
    warnings: list[str] = []
    clock = apply_camera_clock(cap, warnings)
    rs = apply_rolling_shutter_fallback(cap, camera_id, profile, warnings)
    for w in warnings:
        log(f"warning: {w}")
    intr = resolve_intrinsics(cap.frames[0].header, cap.device, camera_id, profile)
    K = intr.K
    R_dc = camera_rotation(cap.device, camera_id, profile)
    tg, wg, ta, fa = imu_in_camera(cap, R_dc)
    gyro = GyroIntegrator(tg, wg)
    timing = frame_timing(cap)
    anchors0 = timing.anchors(gyro, t_d0)
    Rf = gyro.rotation_s(anchors0)
    R_rel = [Rf[i].T @ Rf[i + 1] for i in range(len(Rf) - 1)]
    tr = track_frames([f.image for f in cap.frames], K, R_rel, max_features=max_features)
    if intr.has_distortion:  # BA and VI-BA are pinhole: feed them ideal (undistorted) pixel coordinates
        tr = Tracks(tr.frame, tr.track, intr.undistort_points(tr.uv), tr.n_tracks)
        log(f"lens distortion {np.round(intr.dist, 4).tolist()} ({intr.dist_source}): observations undistorted")
    log(f"tracks: {tr.n_tracks} tracks, {len(tr.frame)} observations over {len(cap.frames)} frames ({intr.source})")
    P0, X0, li = linear_init(K, gyro, timing, tr, t_d0)
    log(f"linear init: eig_ratio {li['eig_ratio']:.1f}, positive depth {li['positive_depth']:.3f}")
    sfm = bundle_adjust(K, gyro, timing, tr, P0, X0, t_d0)
    log(f"BA: rms {sfm.rms_px:.3f} px, inliers {sfm.inlier_ratio:.3f}, t_d {sfm.t_d * 1e3:.3f} ms, "
        f"b_g {np.round(sfm.b_g, 5).tolist()}")
    # Loosely coupled scale (initial values), then the tightly coupled visual-inertial BA: interpolating 30 Hz
    # anchors cannot follow hand tremor, so the visual-only positions are biased where the scale lives (viba.py).
    anchor_s = timing.anchors(gyro, sfm.t_d)
    anchor_ns = np.int64(gyro.t0_ns) + np.round(anchor_s * 1e9).astype(np.int64)
    cov = position_covariance(K, gyro, timing, sfm)
    sc0 = estimate_scale(sfm.positions, anchor_ns, gyro, ta, fa, sfm.b_g, cov_p=cov)
    log(f"scale (loose): s {sc0.s:.4f} (naive {sc0.linear_s:.4f}), sigma_acc {sc0.sigma_acc:.5f}")
    sc, intra = sc0, None
    if vi_outer > 0:
        sfm_vi, sc_vi, intra_vi = vi_bundle_adjust(K, gyro, timing, sfm, sc0, ta, fa, outer=vi_outer, log=log)
        if np.isfinite(sc_vi.s) and sc_vi.s > 0:
            sfm, sc, intra = sfm_vi, sc_vi, intra_vi
        else:
            log(f"VI-BA returned s = {sc_vi.s}; keeping the loosely coupled scale")
    log(f"scale: s {sc.s:.4f} +- {sc.sigma_s:.4f}, t_d {sfm.t_d * 1e3:.3f} ms, b_a {np.round(sc.b_a, 3).tolist()}")
    anchor_s = timing.anchors(gyro, sfm.t_d)
    anchor_ns = np.int64(gyro.t0_ns) + np.round(anchor_s * 1e9).astype(np.int64)
    Ra = gravity_alignment(sc.g_w)
    R_wc = Ra @ gyro.rotation_s(anchor_s, sfm.b_g)
    p_wc = (sc.s * sfm.positions) @ Ra.T
    pts = (sc.s * sfm.points) @ Ra.T
    f_px = 0.5 * (intr.fx + intr.fy)
    exp_s = timing.exposure_s
    blur_host = frame_blur_px(gyro, timing.t_sensor_ns, exp_s, f_px, sfm.t_d, sfm.b_g)
    gn = np.array([f.header.gyro_norm_rad_s for f in cap.frames])
    blur, from_hdr = blur_from_header(gn, blur_host, f_px, exp_s)
    info = {"linear_init": li, "ba": sfm.info, "n_tracks": int(sfm.tracks.n_tracks),
            "n_obs": int(len(sfm.tracks.frame)), "intrinsics_source": intr.source,
            "sigma_vis_m": sc.sigma_vis_m, "sigma_acc": sc.sigma_acc, "scale_sigma": sc.sigma_s,
            "scale_loose": sc0.s, "camera_clock": clock, "rolling_shutter": rs,
            "blur": blur_stats(blur, BLUR_THRESHOLD_PX, from_hdr, blur_host), "warnings": warnings}
    if flash_info is not None:
        info["flash"] = flash_info
    return PoseResult(camera_id, intr, timing, gyro, sfm, sc, Ra, anchor_ns, R_wc, p_wc, pts, info, intra, blur)


def write_tum(path: Path, t_ns: np.ndarray, R: np.ndarray, p: np.ndarray) -> None:
    """TUM trajectory: t[s] x y z qx qy qz qw (camera-to-world)."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()
    with open(path, "w", encoding="ascii") as f:
        for t, pi, qi in zip(t_ns, p, q):
            f.write(f"{t * 1e-9:.9f} {pi[0]:.6f} {pi[1]:.6f} {pi[2]:.6f} "
                    f"{qi[0]:.8f} {qi[1]:.8f} {qi[2]:.8f} {qi[3]:.8f}\n")


def recon_summary(pr: PoseResult) -> dict:
    return {"schema": "holoscan_core.recon/1", "camera_id": pr.camera_id,
            "intrinsics": {"fx": pr.intr.fx, "fy": pr.intr.fy, "cx": pr.intr.cx, "cy": pr.intr.cy,
                           "source": pr.intr.source, "dist_opencv_k1k2p1p2k3": pr.intr.dist.tolist(),
                           "dist_source": pr.intr.dist_source},
            "frames": int(len(pr.anchor_ns)), "t_d_s": pr.sfm.t_d, "b_g_extra_rad_s": pr.sfm.b_g.tolist(),
            "reproj_rms_px": pr.sfm.rms_px, "inlier_ratio": pr.sfm.inlier_ratio, "scale": pr.scale.s,
            "scale_linear": pr.scale.linear_s, "g_norm_linear": pr.scale.g_norm_linear,
            "b_a": pr.scale.b_a.tolist(), "scale_residual_m": pr.scale.residual_rms_m,
            "pose_check": pose_check(pr),
            # The readout the outputs use: the header skew (the Python pipeline never fits the readout, so it is
            # not freed). twin_app.recon_done reports these; they must not be None on a Python recon.
            "readout_ms": float(np.median(pr.timing.skew_s)) * 1e3,
            "readout_sigma_ms": float(np.std(pr.timing.skew_s)) * 1e3, "readout_freed": False,
            "path_length_m": float(np.sum(np.linalg.norm(np.diff(pr.p_wc, axis=0), axis=1))), **pr.info}


def run(capture_path: str | Path, out_dir: str | Path, profile_path: str | Path | None = None,
        camera_id: str | None = None, dense: bool = True, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = load_capture(capture_path, camera_id=camera_id)
    if cap.data_crc_ok is False:
        raise ValueError("capture data CRC mismatch (file corrupted)")
    pr = estimate_poses(cap, load_profile(profile_path), camera_id, log=log)
    pc = pose_check(pr)
    if not pc["ok"]:
        raise ValueError(f"pose check failed: {'; '.join(pc['failures'])} (docs/UNITS.md gates)")
    write_tum(out / "trajectory.tum", pr.anchor_ns, pr.R_wc, pr.p_wc)
    summary = recon_summary(pr)
    if dense:
        from .dense import reconstruct
        summary["dense"] = reconstruct(cap, pr, out, log=log)
    # Strict JSON: a NaN/Infinity anywhere (a diverged fit) must fail here, not land in recon.json as a bare token.
    (out / "recon.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary
