"""ctypes binding of the C++ core (core/include/holoscan_core/c_api.h).

The library is looked up in $HOLOSCAN_CORE_LIB, next to this package, then in ../build/core (a source checkout).
"""
from __future__ import annotations

import ctypes as C
import math
import os
import struct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ABI_VERSION = 2
_NAMES = {"win32": ["holoscan_core.dll", "libholoscan_core.dll"], "darwin": ["libholoscan_core.dylib"]}.get(sys.platform, ["libholoscan_core.so"])


class NativeUnavailable(RuntimeError):
    pass


class S3dView(C.Structure):
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("fx", C.c_double), ("fy", C.c_double),
                ("cx", C.c_double), ("cy", C.c_double), ("image", C.c_void_p), ("stride", C.c_int),
                ("R", C.c_void_p), ("C", C.c_void_p)]


class S3dSweepParams(C.Structure):
    _fields_ = [("num_depths", C.c_int), ("depth_min", C.c_double), ("depth_max", C.c_double),
                ("p1", C.c_int), ("p2", C.c_int), ("uniqueness", C.c_float), ("min_valid_sources", C.c_int)]


def _candidates() -> list[Path]:
    out = []
    if os.environ.get("HOLOSCAN_CORE_LIB"):
        out.append(Path(os.environ["HOLOSCAN_CORE_LIB"]))
    here = Path(__file__).resolve().parent
    root = here.parent.parent
    for d in (here, root / "build" / "core", root / "build" / "core" / "Release"):
        out += [d / n for n in _NAMES]
    return out


@lru_cache(maxsize=1)
def lib() -> C.CDLL:
    errors = []
    for p in _candidates():
        if p.is_file():
            try:
                L = C.CDLL(str(p))
                break
            except OSError as e:
                errors.append(f"{p}: {e}")
    else:
        raise NativeUnavailable("holoscan_core native library not found (build core/ or set HOLOSCAN_CORE_LIB). " + "; ".join(errors))
    if L.hsc_abi_version() != ABI_VERSION:
        raise NativeUnavailable(f"ABI mismatch: library {L.hsc_abi_version()}, expected {ABI_VERSION}")
    vp, i, d, f, u64 = C.c_void_p, C.c_int, C.c_double, C.c_float, C.c_uint64
    sigs = {
        "hsc_census5x5": (None, [vp, i, i, i, vp]),
        "hsc_plane_sweep": (i, [C.POINTER(S3dView), C.POINTER(S3dView), i, C.POINTER(S3dSweepParams), vp]),
        "hsc_filter_consistency": (i, [C.POINTER(S3dView), vp, C.POINTER(S3dView), C.POINTER(vp), i, f, i]),
        "hsc_depth_coarse_to_fine": (i, [C.POINTER(S3dView), C.POINTER(S3dView), i, C.POINTER(S3dSweepParams), i, f,
                                         vp, vp, C.POINTER(C.c_longlong)]),
        "hsc_filter_visibility": (i, [C.POINTER(S3dView), vp, vp, C.POINTER(S3dView), C.POINTER(vp), C.POINTER(vp), i,
                                      f, f, i, d, C.POINTER(C.c_longlong)]),
        "hsc_filter_speckles": (i, [vp, i, i, f, i, d]),
        "hsc_tsdf_carve": (C.c_longlong, [vp, C.POINTER(S3dView), vp, i, f, f]),
        "hsc_tsdf_create": (vp, [d, d]),
        "hsc_tsdf_destroy": (None, [vp]),
        "hsc_tsdf_integrate": (None, [vp, C.POINTER(S3dView), vp, i, f]),
        "hsc_tsdf_integrate_levels": (None, [vp, C.POINTER(S3dView), vp, i, f, vp]),
        "hsc_tsdf_extract": (C.c_longlong, [vp, f, C.POINTER(C.c_longlong)]),
        "hsc_tsdf_copy_mesh": (None, [vp, vp, vp]),
        "hsc_tsdf_block_count": (C.c_longlong, [vp]),
        "hsc_capture_open": (vp, [C.c_char_p, C.c_char_p, C.c_char_p, C.c_char_p, u64, C.c_char_p]),
        "hsc_capture_write_frame": (i, [vp, C.c_char_p, C.c_char_p, C.c_char_p, u64]),
        "hsc_capture_write_sensor": (i, [vp, C.c_char_p, u64]),
        "hsc_capture_close": (i, [vp, C.c_char_p, u64]),
    }
    for name, (res, args) in sigs.items():
        fn = getattr(L, name)
        fn.restype, fn.argtypes = res, args
    return L


def available() -> bool:
    try:
        lib()
        return True
    except NativeUnavailable:
        return False


class View:
    """Rolling-shutter view: per-row camera-to-world rotation R (h,3,3) and centre C (h,3), z-depth convention."""

    def __init__(self, K: tuple[float, float, float, float], R_rows: np.ndarray, C_rows: np.ndarray,
                 image: np.ndarray | None, width: int, height: int):
        self.width, self.height = width, height
        self.K = K
        self.R = np.ascontiguousarray(R_rows, dtype=np.float64).reshape(height, 9)
        self.C = np.ascontiguousarray(C_rows, dtype=np.float64).reshape(height, 3)
        self.image = None if image is None else np.ascontiguousarray(image, dtype=np.uint8)

    def struct(self) -> S3dView:
        fx, fy, cx, cy = self.K
        img = self.image.ctypes.data if self.image is not None else None
        stride = self.image.strides[0] if self.image is not None else self.width
        return S3dView(self.width, self.height, fx, fy, cx, cy, img, stride, self.R.ctypes.data, self.C.ctypes.data)


def census5x5(img: np.ndarray) -> np.ndarray:
    img = np.ascontiguousarray(img, dtype=np.uint8)
    out = np.zeros(img.shape, np.uint32)
    lib().hsc_census5x5(img.ctypes.data, img.shape[1], img.shape[0], img.strides[0], out.ctypes.data)
    return out


def _check_sweep_args(ref: View, num_depths: int, depth_min: float, depth_max: float) -> None:
    if ref.width <= 0 or ref.height <= 0:
        raise ValueError(f"sweep needs a non-empty reference view, got {ref.width}x{ref.height}")
    if num_depths < 1:
        raise ValueError(f"sweep needs num_depths >= 1, got {num_depths}")
    if not (math.isfinite(depth_min) and math.isfinite(depth_max) and 0 < depth_min < depth_max):
        raise ValueError(f"sweep needs finite 0 < depth_min ({depth_min}) < depth_max ({depth_max})")


def plane_sweep(ref: View, sources: list[View], num_depths=64, depth_min=0.1, depth_max=1.0, p1=10, p2=120,
                uniqueness=0.97, min_valid_sources=1) -> np.ndarray:
    _check_sweep_args(ref, num_depths, depth_min, depth_max)
    srcs = (S3dView * len(sources))(*[s.struct() for s in sources])
    params = S3dSweepParams(num_depths, depth_min, depth_max, p1, p2, uniqueness, min_valid_sources)
    depth = np.zeros((ref.height, ref.width), np.float32)
    r = ref.struct()
    # C ABI returns -1 on error, valid pixel count (>= 0) on success (core/include/holoscan_core/c_api.h).
    rc = lib().hsc_plane_sweep(C.byref(r), srcs, len(sources), C.byref(params), depth.ctypes.data)
    if rc < 0:
        raise RuntimeError(f"hsc_plane_sweep failed (return code {rc}; depth {depth_min}..{depth_max} m, "
                           f"{num_depths} depths, {len(sources)} sources)")
    return depth


def filter_consistency(ref: View, ref_depth: np.ndarray, others: list[View], other_depths: list[np.ndarray],
                       rel_tol=0.01, min_agree=1) -> int:
    od = [np.ascontiguousarray(d, np.float32) for d in other_depths]
    ptrs = (C.c_void_p * len(od))(*[d.ctypes.data for d in od])
    ov = (S3dView * len(others))(*[o.struct() for o in others])
    r = ref.struct()
    assert ref_depth.dtype == np.float32 and ref_depth.flags.c_contiguous
    return lib().hsc_filter_consistency(C.byref(r), ref_depth.ctypes.data, ov, ptrs, len(od), rel_tol, min_agree)


def depth_coarse_to_fine(ref: View, sources: list[View], num_depths=64, depth_min=0.1, depth_max=1.0, levels=3,
                         level_tol=0.02, p1=10, p2=120, uniqueness=0.97,
                         min_valid_sources=1) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Texture-gated sweep at full resolution with its holes filled from 1/2, 1/4 ... (C++ depth_coarse_to_fine,
    CPU sweep). Returns (depth, level per pixel with 255 = none, depths taken from each level)."""
    _check_sweep_args(ref, num_depths, depth_min, depth_max)
    if levels < 1:
        raise ValueError(f"depth_coarse_to_fine needs levels >= 1, got {levels}")
    srcs = (S3dView * len(sources))(*[s.struct() for s in sources])
    params = S3dSweepParams(num_depths, depth_min, depth_max, p1, p2, uniqueness, min_valid_sources)
    depth = np.zeros((ref.height, ref.width), np.float32)
    level = np.zeros((ref.height, ref.width), np.uint8)
    px = (C.c_longlong * 4)()
    r = ref.struct()
    # C ABI returns -1 on error, valid pixel count (>= 0) on success.
    rc = lib().hsc_depth_coarse_to_fine(C.byref(r), srcs, len(sources), C.byref(params), levels, level_tol,
                                        depth.ctypes.data, level.ctypes.data, px)
    if rc < 0:
        raise RuntimeError(f"hsc_depth_coarse_to_fine failed (return code {rc}; depth {depth_min}..{depth_max} m, "
                           f"{num_depths} depths, {levels} levels, {len(sources)} sources)")
    return depth, level, [int(v) for v in px]


def filter_visibility(ref: View, ref_depth: np.ndarray, ref_level: np.ndarray | None, others: list[View],
                      other_depths: list[np.ndarray], other_levels: list[np.ndarray] | None, rel_tol=0.01,
                      free_space_tol=0.03, min_agree=2, inv_tol=0.0) -> tuple[int, int]:
    """C++ filter_depth_visibility (in place on ref_depth). Returns (kept, removed by free space)."""
    od = [np.ascontiguousarray(d, np.float32) for d in other_depths]
    ptrs = (C.c_void_p * len(od))(*[d.ctypes.data for d in od])
    ol = None if other_levels is None else [np.ascontiguousarray(v, np.uint8) for v in other_levels]
    lptrs = None if ol is None else (C.c_void_p * len(ol))(*[v.ctypes.data for v in ol])
    rl = None if ref_level is None else np.ascontiguousarray(ref_level, np.uint8)
    ov = (S3dView * len(others))(*[o.struct() for o in others])
    removed = C.c_longlong(0)
    r = ref.struct()
    assert ref_depth.dtype == np.float32 and ref_depth.flags.c_contiguous
    kept = lib().hsc_filter_visibility(C.byref(r), ref_depth.ctypes.data, None if rl is None else rl.ctypes.data, ov,
                                       ptrs, lptrs, len(od), rel_tol, free_space_tol, min_agree, inv_tol,
                                       C.byref(removed))
    return int(kept), int(removed.value)


def filter_speckles(depth: np.ndarray, rel_tol=0.02, min_px=92, inv_tol=0.0) -> int:
    """C++ filter_depth_speckles (in place). Returns the number of depths removed."""
    assert depth.dtype == np.float32 and depth.flags.c_contiguous
    return int(lib().hsc_filter_speckles(depth.ctypes.data, depth.shape[1], depth.shape[0], rel_tol, min_px, inv_tol))


class Tsdf:
    def __init__(self, voxel: float, truncation: float):
        if not (math.isfinite(voxel) and voxel > 0):
            raise ValueError(f"Tsdf voxel size must be finite and positive, got {voxel}")
        if not (math.isfinite(truncation) and truncation > 0):
            raise ValueError(f"Tsdf truncation must be finite and positive, got {truncation}")
        self._h = lib().hsc_tsdf_create(voxel, truncation)
        if not self._h:
            raise OSError(f"hsc_tsdf_create failed (voxel={voxel}, truncation={truncation})")

    def __del__(self):
        h, self._h = getattr(self, "_h", None), None
        if h:
            lib().hsc_tsdf_destroy(h)

    def integrate(self, view: View, depth: np.ndarray, pixel_step=1, max_depth=2.0,
                  level: np.ndarray | None = None) -> None:
        """level: depth_coarse_to_fine's level per pixel (a level-l depth weighs 4^-l); None = all full resolution."""
        d = np.ascontiguousarray(depth, np.float32)
        s = view.struct()
        if level is None:
            lib().hsc_tsdf_integrate(self._h, C.byref(s), d.ctypes.data, pixel_step, max_depth)
        else:
            lv = np.ascontiguousarray(level, np.uint8)
            lib().hsc_tsdf_integrate_levels(self._h, C.byref(s), d.ctypes.data, pixel_step, max_depth, lv.ctypes.data)

    def carve(self, view: View, depth: np.ndarray, pixel_step=2, max_depth=2.0, weight=1.0) -> int:
        """Free-space carving (C++ TsdfVolume::carve). Returns the number of voxel updates."""
        d = np.ascontiguousarray(depth, np.float32)
        s = view.struct()
        return int(lib().hsc_tsdf_carve(self._h, C.byref(s), d.ctypes.data, pixel_step, max_depth, weight))

    def extract(self, min_weight=1.0) -> tuple[np.ndarray, np.ndarray]:
        nv = C.c_longlong(0)
        nf = lib().hsc_tsdf_extract(self._h, min_weight, C.byref(nv))
        v = np.zeros((nv.value, 3), np.float32)
        f = np.zeros((nf, 3), np.int32)
        lib().hsc_tsdf_copy_mesh(self._h, v.ctypes.data, f.ctypes.data)
        return v, f

    def block_count(self) -> int:
        return int(lib().hsc_tsdf_block_count(self._h))


class NativeCaptureWriter:
    """The phone's C++ CaptureWriter driven from Python (byte-parity tests and desktop tools)."""

    def __init__(self, path, library, device_json, session_json, create_time_ns, run_id):
        self._h = lib().hsc_capture_open(str(path).encode(), library.encode(), device_json.encode(),
                                         session_json.encode(), create_time_ns, run_id.encode())
        if not self._h:
            raise OSError(f"hsc_capture_open failed for {path}")

    def write_frame(self, camera_id: str, header128: bytes, pixels: bytes, publish_ns: int) -> None:
        if len(header128) != 128:
            raise ValueError(f"frame header must be 128 bytes, got {len(header128)}")
        (payload_bytes,) = struct.unpack_from("<I", header128, 100)
        if len(pixels) != payload_bytes:
            raise ValueError(f"pixels are {len(pixels)} bytes but the header says payload_bytes={payload_bytes}")
        if not lib().hsc_capture_write_frame(self._h, camera_id.encode(), header128, pixels, publish_ns):
            raise OSError("hsc_capture_write_frame failed")

    def write_sensor(self, event40: bytes, publish_ns: int) -> None:
        if len(event40) != 40:
            raise ValueError(f"sensor event must be 40 bytes, got {len(event40)}")
        if not lib().hsc_capture_write_sensor(self._h, event40, publish_ns):
            raise OSError("hsc_capture_write_sensor failed")

    def close(self, stats_json: str, time_ns: int) -> None:
        h, self._h = self._h, None
        if not lib().hsc_capture_close(h, stats_json.encode(), time_ns):
            raise OSError("hsc_capture_close failed")
