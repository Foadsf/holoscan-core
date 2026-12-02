"""Dense stage: rolling-shutter plane-sweep SGM on keyframes (native core), texture mask (noise-relative),
multi-view consistency filter (a depth must agree with >= 2 neighbouring keyframes), TSDF fusion,
marching-tetrahedra mesh. Every view carries per-row poses from the pose pipeline."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np

from . import native
from .blur import BLUR_THRESHOLD_PX


def write_ply(path: Path, V: np.ndarray, F: np.ndarray | None = None) -> None:
    """Binary little-endian PLY (float32 vertices, optional int32 triangles)."""
    V = np.ascontiguousarray(V, dtype="<f4")
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(V)}",
            "property float x", "property float y", "property float z"]
    if F is not None:
        head += [f"element face {len(F)}", "property list uchar int vertex_indices"]
    with open(path, "wb") as f:
        f.write(("\n".join(head + ["end_header"]) + "\n").encode("ascii"))
        f.write(V.tobytes())
        if F is not None:
            rec = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", (3,))])
            rec["n"], rec["i"] = 3, F
            f.write(rec.tobytes())


STL_HEADER = b"holoscan_core mesh, binary STL, millimetres, z up"   # core recon.hpp kStlHeader
STL_FACET = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])  # 50 bytes, packed


def write_stl(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    """Binary STL, one facet per face in face order, coordinates in millimetres (V in metres), z up. Header: STL_HEADER
    padded with spaces to 80 bytes (never "solid...", which readers take for ASCII STL), then the uint32 facet count.
    Normals: unit, from the winding; zero for a zero-area facet. Same bytes as the core's write_stl."""
    P = (np.asarray(V, np.float32).astype(np.float64) * 1000.0).astype(np.float32)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    tri = P[F]                                                             # (n, 3, 3) float32 mm
    t = tri.astype(np.float64)
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    n = np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                  a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)
    ln = np.sqrt(n[:, 0] * n[:, 0] + n[:, 1] * n[:, 1] + n[:, 2] * n[:, 2])
    ok = (ln > 0) & np.isfinite(ln)
    n[ok] /= ln[ok, None]
    n[~ok] = 0.0
    rec = np.zeros(len(F), STL_FACET)
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(STL_HEADER.ljust(80, b" ") + struct.pack("<I", len(F)))
        f.write(rec.tobytes())


def pinhole_image(pr, cap, i: int) -> np.ndarray:
    """Frame i in the ideal pinhole geometry of pr.intr (lens distortion removed; no-op without distortion)."""
    return pr.intr.undistort_image(cap.frames[i].image)


def _view(pr, cap, i: int, with_image: bool = True) -> native.View:
    h = pr.timing.height
    R, C = pr.pose_at_rows(i, np.arange(h))
    fr = cap.frames[i]
    intr = pr.intr
    return native.View((intr.fx, intr.fy, intr.cx, intr.cy), R, C, pinhole_image(pr, cap, i) if with_image else None,
                       fr.header.width, fr.header.height)


def select_keyframes(pr, depth_med: float, min_ratio: float = 0.04, blur_px: np.ndarray | None = None,
                     blur_thresh: float = BLUR_THRESHOLD_PX, window: int = 3, blur_margin: float = 0.25
                     ) -> tuple[list[int], dict[int, list[int]]]:
    """Reference frames spaced by ~min_ratio x depth of baseline; sources: neighbours with 4-25 % baseline.

    Blur-aware (blur_px per frame, defaults to pr.blur_px): the first frame that satisfies the baseline criterion
    is the default reference; among it and the next window-1 frames (all of which satisfy it too) the sharpest
    replaces it when the default is above blur_thresh or is blurrier than that sharpest by more than blur_margin
    px. Without an alternative (or without blur data) the default stays."""
    P = pr.p_wc
    if blur_px is None:
        blur_px = getattr(pr, "blur_px", None)
    refs = [0]
    i = 1
    while i < len(P):
        if np.linalg.norm(P[i] - P[refs[-1]]) > min_ratio * depth_med:
            pick = i
            if blur_px is not None:
                cand = [k for k in range(i, min(i + window, len(P)))
                        if np.linalg.norm(P[k] - P[refs[-1]]) > min_ratio * depth_med]
                best = min(cand, key=lambda k: blur_px[k])
                if blur_px[i] > blur_thresh or blur_px[i] - blur_px[best] > blur_margin:
                    pick = best
            refs.append(pick)
            i = pick
        i += 1
    sources = {}
    for r in refs:
        b = np.linalg.norm(P - P[r], axis=1) / depth_med
        cand = np.flatnonzero((b > 0.04) & (b < 0.25))
        if len(cand) == 0:
            continue
        before, after = cand[cand < r], cand[cand > r]
        pick = list(before[-2:][::-1]) + list(after[:2]) if len(before) + len(after) else []
        if len(pick) >= 2:
            sources[r] = [int(k) for k in pick[:4]]
    return [r for r in refs if r in sources], sources


def image_noise(img: np.ndarray) -> float:
    """Pixel noise sigma (grey levels): std of the 3x3 mean residual (8/9 of the pixel variance for white noise)
    in 16x16 blocks, 10th percentile over blocks (texture raises a block's std, never lowers it), corrected for
    the downward bias of that percentile with 256 samples per block."""
    a = img.astype(np.float32)
    res = a - cv2.blur(a, (3, 3))
    b = 16
    hb, wb = res.shape[0] // b, res.shape[1] // b
    if hb == 0 or wb == 0:
        return float(np.std(res)) / np.sqrt(8.0 / 9.0)
    blocks = res[: hb * b, : wb * b].reshape(hb, b, wb, b).std(axis=(1, 3))
    return float(np.percentile(blocks, 10)) / np.sqrt(8.0 / 9.0) / (1.0 - 1.2816 / np.sqrt(2.0 * b * b))


def texture_mask(img: np.ndarray, k: int = 5, n_sigma: float = 3.0, grow: int = 4) -> np.ndarray:
    """Pixels whose k x k intensity std exceeds n_sigma x the image noise, dilated by `grow` px. SGM fills
    textureless areas (here the uniform background) from their surroundings; those depths are not measured."""
    a = img.astype(np.float32)
    mu = cv2.blur(a, (k, k))
    std = np.sqrt(np.maximum(cv2.blur(a * a, (k, k)) - mu * mu, 0.0))
    ok = (std >= n_sigma * max(image_noise(img), 0.5)).astype(np.uint8)
    return cv2.dilate(ok, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0 if grow else ok > 0


def depth_range(pr, i: int) -> tuple[float, float, float]:
    """Depth bounds from the sparse points in front of frame i (2nd-98th percentile, with margins)."""
    R, p = pr.R_wc[i], pr.p_wc[i]
    z = (pr.points_w - p) @ R[:, 2]
    z = z[z > 0.02]
    if len(z) < 10:
        z = np.array([0.2, 1.0])
    lo, med, hi = np.percentile(z, [2, 50, 98])
    return 0.8 * lo, med, 1.25 * hi


def reconstruct(cap, pr, out: Path, voxel: float | None = None, num_depths: int = 96, min_agree: int = 2,
                log=print) -> dict:
    if not native.available():
        raise native.NativeUnavailable("dense stage needs the holoscan_core core library (set HOLOSCAN_CORE_LIB)")
    meds = [depth_range(pr, i)[1] for i in range(len(pr.p_wc))]
    depth_med = float(np.median(meds))
    refs, sources = select_keyframes(pr, depth_med)
    log(f"dense: {len(refs)} keyframes, median depth {depth_med:.3f} m")
    views, depths = {}, {}
    for r in refs:
        lo, _, hi = depth_range(pr, r)
        views[r] = _view(pr, cap, r)
        srcs = [_view(pr, cap, k) for k in sources[r]]
        depths[r] = native.plane_sweep(views[r], srcs, num_depths=num_depths, depth_min=lo, depth_max=hi)
        depths[r][~texture_mask(pinhole_image(pr, cap, r))] = 0.0
    # every map is checked against its neighbours' unfiltered depths, so the result does not depend on order
    raw = {r: depths[r].copy() for r in refs}
    kept_total = 0
    for j, r in enumerate(refs):
        nb = [refs[k] for k in range(max(0, j - 2), min(len(refs), j + 3)) if k != j]
        if nb:
            kept_total += native.filter_consistency(views[r], depths[r], [views[k] for k in nb],
                                                    [raw[k] for k in nb], rel_tol=0.01,
                                                    min_agree=min(min_agree, len(nb)))
    vox = voxel or float(np.clip(2.0 * depth_med / pr.intr.fx, 0.0015, 0.01))
    tsdf = native.Tsdf(vox, 4.0 * vox)
    pts = []
    for r in refs:
        tsdf.integrate(views[r], depths[r], pixel_step=1, max_depth=3.0 * depth_med)
        pts.append(_backproject(views[r], depths[r], step=2))
    V, F = tsdf.extract(min_weight=2.0)
    if len(F) == 0:  # as core/src/recon.cpp: no surface seen consistently by two keyframes is a failed scan
        raise ValueError(f"dense: empty mesh: {kept_total} depths agree between the {len(refs)} keyframes "
                         "(scan a textured object and move the phone around it)")
    points = np.concatenate(pts) if pts else np.zeros((0, 3))
    write_ply(out / "mesh.ply", V, F)
    glb = write_glb(out / "mesh.glb", V, F)
    write_stl(out / "mesh.stl", V, F)
    write_ply(out / "points.ply", points)
    log(f"dense: {kept_total} consistent depths, {len(points)} points, mesh {len(V)} vertices / {len(F)} faces, "
        f"voxel {vox * 1e3:.1f} mm")
    return {"keyframes": refs, "voxel_m": vox, "n_points": int(len(points)), "mesh_vertices": int(len(V)),
            "mesh_faces": int(len(F)), "consistent_depths": int(kept_total), "median_depth_m": depth_med,
            "mesh_glb": glb, "mesh_stl": True, "keyframe_blur_px": _blur_summary(pr, refs)}


def _blur_summary(pr, refs: list[int]) -> dict | None:
    b = getattr(pr, "blur_px", None)
    if b is None or not len(refs):
        return None
    k, a = b[refs], b
    return {"keyframes_mean": float(k.mean()), "keyframes_max": float(k.max()), "all_frames_mean": float(a.mean()),
            "threshold_px": BLUR_THRESHOLD_PX, "keyframes_above_threshold": int((k > BLUR_THRESHOLD_PX).sum())}


def write_glb(path: Path, V: np.ndarray, F: np.ndarray) -> bool:
    """Binary glTF 2.0 (.glb) of a triangle mesh: POSITION (float32, min/max), area-weighted NORMAL, uint32 indices.
    Returns False (and writes nothing) for an empty mesh, which glTF cannot describe (accessor min/max)."""
    V = np.ascontiguousarray(V, dtype="<f4")
    F = np.ascontiguousarray(F, dtype="<u4")
    if len(V) == 0 or len(F) == 0:
        return False
    tri = V[F].astype(np.float64)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])          # area-weighted face normals
    N = np.zeros((len(V), 3))
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    N = np.ascontiguousarray(N, dtype="<f4")
    pos, nrm, idx = V.tobytes(), N.tobytes(), F.tobytes()
    binary = pos + nrm + idx                                               # all lengths are multiples of 4
    doc = {"asset": {"version": "2.0", "generator": "holoscan_core"},
           "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "mode": 4}]}],
           "buffers": [{"byteLength": len(binary)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos), "target": 34962},
                           {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm), "target": 34962},
                           {"buffer": 0, "byteOffset": len(pos) + len(nrm), "byteLength": len(idx), "target": 34963}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
                          "min": V.min(0).astype(float).tolist(), "max": V.max(0).astype(float).tolist()},
                         {"bufferView": 1, "componentType": 5126, "count": len(V), "type": "VEC3"},
                         {"bufferView": 2, "componentType": 5125, "count": int(F.size), "type": "SCALAR"}]}
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)
    return True


def _backproject(view: native.View, depth: np.ndarray, step: int = 2) -> np.ndarray:
    fx, fy, cx, cy = view.K
    vv, uu = np.mgrid[0:view.height:step, 0:view.width:step]
    d = depth[vv, uu]
    ok = np.isfinite(d) & (d > 0)
    rows = vv[ok]
    xc = np.stack([(uu[ok] - cx) / fx * d[ok], (rows - cy) / fy * d[ok], d[ok]], 1)
    R = view.R.reshape(-1, 3, 3)[rows]
    return np.einsum("nij,nj->ni", R, xc) + view.C[rows]
