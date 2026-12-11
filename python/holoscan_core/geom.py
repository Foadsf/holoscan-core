"""SO(3) helpers (vectorised) and rig conventions: intrinsics resolution and the camera-to-device rotation."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


def hat(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def so3_exp(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = hat(w)
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th**2 / 6.0, np.sin(ths) / ths)
    b = np.where(small, 0.5 - th**2 / 24.0, (1.0 - np.cos(ths)) / ths**2)
    return np.eye(3) + a * K + b * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    f = np.where(th < 1e-6, 0.5 + th**2 / 12.0, th / (2.0 * np.where(th < 1e-6, 1.0, s)))
    return v * f[..., None]


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    return np.degrees(np.linalg.norm(so3_log(np.swapaxes(Ra, -1, -2) @ Rb), axis=-1))


def device_from_camera(facing: str, sensor_orientation: int) -> np.ndarray:
    """R_dc: Android device (sensor) frame <- camera frame (x right, y down, z forward in the image).

    Back camera: optical axis -z_dev; the image "down" direction is device -y rotated by SENSOR_ORIENTATION.
    Front camera: optical axis +z_dev, same rule for "down" (the front case is not verified on hardware).
    """
    th = np.radians(sensor_orientation)
    y = np.array([-np.sin(th), -np.cos(th), 0.0])
    z = np.array([0.0, 0.0, -1.0 if facing != "front" else 1.0])
    x = np.cross(y, z)
    return np.round(np.stack([x, y, z], axis=1), 12)


@dataclass
class Intrinsics:
    """Pinhole intrinsics plus the OpenCV radial-tangential distortion [k1, k2, p1, p2, k3] of the raw image.

    Everything after the front end (tracks, BA, dense) works in the undistorted image with the same K; with
    all-zero distortion `undistort_*` return their input unchanged (no remap, bit-identical results)."""
    fx: float
    fy: float
    cx: float
    cy: float
    source: str
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    dist_source: str = "none"

    def __post_init__(self):
        d = np.zeros(5)
        v = np.asarray(self.dist, dtype=np.float64).ravel()
        d[:min(5, len(v))] = v[:5]
        self.dist = d
        self._maps: dict = {}

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def has_distortion(self) -> bool:
        return bool(np.any(self.dist != 0.0))

    def undistort_points(self, uv: np.ndarray) -> np.ndarray:
        """Raw pixel coordinates (N, 2) -> pixel coordinates of the ideal pinhole image with the same K."""
        uv = np.asarray(uv, dtype=np.float64)
        if not self.has_distortion or len(uv) == 0:
            return uv
        x, y = undistort_normalized((uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy, self.dist)
        return np.stack([x * self.fx + self.cx, y * self.fy + self.cy], 1)

    def distort_points(self, uv: np.ndarray) -> np.ndarray:
        """Inverse of undistort_points: ideal pinhole pixels -> raw (distorted) pixels."""
        uv = np.asarray(uv, dtype=np.float64)
        if not self.has_distortion or len(uv) == 0:
            return uv
        x, y = (uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy
        xd, yd = distort_normalized(x, y, self.dist)
        return np.stack([xd * self.fx + self.cx, yd * self.fy + self.cy], 1)

    def undistort_image(self, img: np.ndarray) -> np.ndarray:
        if not self.has_distortion:
            return img
        h, w = img.shape[:2]
        if (w, h) not in self._maps:
            self._maps[(w, h)] = cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K, (w, h), cv2.CV_32FC1)
        mx, my = self._maps[(w, h)]
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def distort_normalized(x: np.ndarray, y: np.ndarray, dist) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV radial-tangential model on normalised coordinates; dist = [k1, k2, p1, p2, k3]."""
    k1, k2, p1, p2, k3 = (list(np.ravel(dist)) + [0.0] * 5)[:5]
    r2 = x * x + y * y
    rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def undistort_normalized(xd: np.ndarray, yd: np.ndarray, dist, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of distort_normalized by Newton's method with the analytic 2x2 Jacobian (vectorised).

    Pure NumPy, so it does not depend on OpenCV's undistortPointsIter (removed in OpenCV 5)."""
    k1, k2, p1, p2, k3 = (list(np.ravel(dist)) + [0.0] * 5)[:5]
    xd, yd = np.asarray(xd, dtype=np.float64), np.asarray(yd, dtype=np.float64)
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        fx, fy = distort_normalized(x, y, dist)
        rx, ry = fx - xd, fy - yd
        if max(np.abs(rx).max(initial=0.0), np.abs(ry).max(initial=0.0)) < 1e-15:
            break
        r2 = x * x + y * y
        rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        drad = 2.0 * (k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2))      # d rad / d x = x * drad
        j11 = rad + x * x * drad + 2 * p1 * y + 6 * p2 * x
        j12 = x * y * drad + 2 * p1 * x + 2 * p2 * y
        j21 = x * y * drad + 2 * p1 * x + 2 * p2 * y
        j22 = rad + y * y * drad + 6 * p1 * y + 2 * p2 * x
        det = j11 * j22 - j12 * j21
        x = x - (j22 * rx - j12 * ry) / det
        y = y - (j11 * ry - j21 * rx) / det
    return x, y


def android_to_opencv_distortion(lens_distortion) -> np.ndarray:
    """Android LENS_DISTORTION [k1, k2, k3, p1, p2] -> OpenCV [k1, k2, p1, p2, k3]."""
    d = [float(v) for v in lens_distortion]
    if len(d) != 5 or not all(np.isfinite(d)):
        raise ValueError(f"lens_distortion needs 5 finite coefficients [k1,k2,k3,p1,p2], got {lens_distortion!r}")
    return np.array([d[0], d[1], d[3], d[4], d[2]])


def resolve_distortion(device: dict, camera_id: str, profile: dict) -> tuple[np.ndarray, str]:
    """Per-capture device metadata (Android order) > rig profile (OpenCV order) > none."""
    dcams = device.get("cameras", {}) if isinstance(device, dict) else {}
    c = dcams.get(camera_id, {}) if isinstance(dcams, dict) else {}
    if not isinstance(c, dict):
        raise ValueError(f"device camera {camera_id}: expected an object, got {type(c).__name__}")
    if c.get("lens_distortion") is not None:
        return android_to_opencv_distortion(c["lens_distortion"]), "device metadata lens_distortion"
    pcams = profile.get("cameras", {}) if isinstance(profile, dict) else {}
    cam = pcams.get(camera_id, {}) if isinstance(pcams, dict) else {}
    if not isinstance(cam, dict):
        raise ValueError(f"profile camera {camera_id}: expected an object, got {type(cam).__name__}")
    if cam.get("dist") is not None:
        raw = cam["dist"]
        if not isinstance(raw, (list, tuple, np.ndarray)):
            raise ValueError(f"profile dist needs [k1,k2,p1,p2(,k3)], got {raw!r}")
        try:
            d = [float(v) for v in raw]
        except (TypeError, ValueError) as e:
            raise ValueError(f"profile dist needs numeric coefficients, got {raw!r}") from e
        if len(d) not in (4, 5) or not all(np.isfinite(d)):
            raise ValueError(f"profile dist needs 4 or 5 finite coefficients [k1,k2,p1,p2(,k3)], got {raw!r}")
        return np.array(d + [0.0] * (5 - len(d))), f"profile {profile.get('name', '?')} dist"
    return np.zeros(5), "none"


def load_profile(path: str | Path | None) -> dict:
    """The full JSON object in `path` — an intrinsic profile, or {} when no profile was given. The caller picks
    fields with .get(), so a non-object here would fail there; reject it up front instead."""
    if not path:
        return {}
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"profile {path}: top level must be a JSON object, got {type(obj).__name__}")
    return obj


def center_crop(W0: float, H0: float, w: float, h: float) -> tuple[float, float, float]:
    """Largest centred w:h window of a W0 x H0 frame, scaled to w x h: (offset x, offset y) in W0-frame units, scale."""
    cw, ch = W0, W0 * h / w
    if ch > H0:
        cw, ch = H0 * w / h, H0
    return (W0 - cw) / 2, (H0 - ch) / 2, w / cw


def resolve_intrinsics(header, device: dict, camera_id: str, profile: dict) -> Intrinsics:
    intr = _resolve_pinhole(header, device, camera_id, profile)
    intr.dist, intr.dist_source = resolve_distortion(device, camera_id, profile)
    return intr


def _resolve_pinhole(header, device: dict, camera_id: str, profile: dict) -> Intrinsics:
    """Per-frame header (if calibrated) > rig profile > spec-sheet estimate from device.json.

    All values use the OpenCV convention (pixel centres at integer coordinates)."""
    w, h = header.width, header.height
    if header.fx > 0 and header.fy > 0 and np.isfinite(header.fx) and np.isfinite(header.fy) and np.isfinite(header.cx) and np.isfinite(header.cy):
        return Intrinsics(header.fx, header.fy, header.cx, header.cy, "frame header")
    pcams = profile.get("cameras", {}) if isinstance(profile, dict) else {}
    cam = pcams.get(camera_id) if isinstance(pcams, dict) else None
    if cam is not None and not isinstance(cam, dict):
        raise ValueError(f"profile camera {camera_id}: expected an object, got {type(cam).__name__}")
    if cam:
        # Camera2 centre-crops a stream whose aspect differs from the profile's frame (SCALER_CROP_REGION rule)
        try:
            W0, H0 = float(cam["width"]), float(cam["height"])
            fx0, fy0, cx0, cy0 = float(cam["fx"]), float(cam["fy"]), float(cam["cx"]), float(cam["cy"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"profile camera {camera_id}: missing or non-numeric intrinsics ({e})") from e
        if not (np.isfinite(W0) and W0 > 0 and np.isfinite(H0) and H0 > 0 and w > 0 and h > 0):
            raise ValueError(f"profile camera {camera_id}: width/height must be positive")
        if not (np.isfinite(fx0) and fx0 > 0 and np.isfinite(fy0) and fy0 > 0 and np.isfinite(cx0) and np.isfinite(cy0)):
            raise ValueError(f"profile camera {camera_id}: fx/fy must be finite positive and cx/cy finite")
        ox, oy, s = center_crop(W0, H0, w, h)
        src = f"profile {profile.get('name', '?')}" + (f" (centre crop of {W0:g}x{H0:g})" if ox > 0.25 or oy > 0.25 else "")
        return Intrinsics(fx0 * s, fy0 * s, (cx0 - ox + 0.5) * s - 0.5, (cy0 - oy + 0.5) * s - 0.5, src)
    cams = device.get("cameras", {}) if isinstance(device, dict) else {}
    c = cams.get(camera_id, {}) if isinstance(cams, dict) else {}
    if not isinstance(c, dict):
        raise ValueError(f"device camera {camera_id}: expected an object, got {type(c).__name__}")
    fl = c.get("focal_lengths_mm")
    if fl is None or (isinstance(fl, (list, tuple, np.ndarray)) and len(fl) == 0):
        f_mm = header.focal_length_mm or 0.0
    else:
        if not isinstance(fl, (list, tuple, np.ndarray)):
            raise ValueError(f"device camera {camera_id}: focal_lengths_mm must be a list, got {fl!r}")
        try:
            f_mm = float(fl[0])
        except (TypeError, ValueError) as e:
            raise ValueError(f"device camera {camera_id}: focal_lengths_mm[0] is not a number: {fl[0]!r}") from e
    size = c.get("physical_size_mm")
    if size is not None:
        if not isinstance(size, (list, tuple, np.ndarray)) or len(size) == 0:
            raise ValueError(f"device camera {camera_id}: physical_size_mm must be a non-empty list, got {size!r}")
        try:
            size = [float(v) for v in size]
        except (TypeError, ValueError) as e:
            raise ValueError(f"device camera {camera_id}: physical_size_mm is not numeric: {size!r}") from e
    if np.isfinite(f_mm) and f_mm > 0 and size and np.isfinite(size[0]) and size[0] > 0 and w > 0 and h > 0:
        # the stream spans the full sensor width only when it is at least as wide as the sensor's aspect
        sh = size[1] if len(size) > 1 and np.isfinite(size[1]) and size[1] > 0 else size[0] * h / w
        fx = f_mm * center_crop(size[0], sh, w, h)[2]
        return Intrinsics(fx, fx, w / 2.0 - 0.5, h / 2.0 - 0.5, "spec-sheet estimate (focal length / sensor width)")
    raise ValueError("no intrinsics: capture has no calibration, no profile given, no focal length/sensor size")


def camera_rotation(device: dict, camera_id: str, profile: dict) -> np.ndarray:
    cams = profile.get("cameras", {}) if isinstance(profile, dict) else {}
    cam = cams.get(camera_id, {}) if isinstance(cams, dict) else {}
    if not isinstance(cam, dict):
        raise ValueError(f"profile camera {camera_id}: expected an object, got {type(cam).__name__}")
    if "R_dc" in cam:
        try:
            R = np.asarray(cam["R_dc"], dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ValueError(f"profile camera {camera_id}: R_dc is not a 3x3 numeric matrix: {cam['R_dc']!r}") from e
        if R.shape != (3, 3) or not np.all(np.isfinite(R)):
            raise ValueError(f"profile camera {camera_id}: R_dc must be a finite 3x3 matrix, got shape {R.shape}")
        # A rotation is orthonormal with det +1; 1e-3 accepts hand-rounded entries but rejects gross errors.
        if float(np.max(np.abs(R @ R.T - np.eye(3)))) > 1e-3 or abs(float(np.linalg.det(R)) - 1.0) > 1e-3:
            raise ValueError(f"profile camera {camera_id}: R_dc is not a rotation (not orthonormal or det != +1)")
        return R
    dcams = device.get("cameras", {}) if isinstance(device, dict) else {}
    c = dcams.get(camera_id, {}) if isinstance(dcams, dict) else {}
    if not isinstance(c, dict):
        raise ValueError(f"device camera {camera_id}: expected an object, got {type(c).__name__}")
    so = c.get("sensor_orientation")
    if so is None:
        so = 90
    try:
        so = int(so)
    except (TypeError, ValueError) as e:
        raise ValueError(f"device camera {camera_id}: sensor_orientation {so!r} is not an integer") from e
    return device_from_camera(c.get("facing", "back"), so)
