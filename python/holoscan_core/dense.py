"""Dense stage: rolling-shutter plane-sweep SGM on keyframes (native core) at full, 1/2 and 1/4 resolution, each
texture-gated at its own scale (noise-relative), coarse depths filling the full-resolution holes; multi-view
visibility filter (a depth must agree with >= 2 neighbouring keyframes, and no more of them may see past it than
agree); TSDF fusion, marching-tetrahedra mesh. Every view carries per-row poses from the pose pipeline."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np

from . import native
from .blur import BLUR_THRESHOLD_PX

WIDE_BASELINE = 0.12  # recon.cpp kWideBaseline: the wide source's baseline / median depth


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
                     blur_thresh: float = BLUR_THRESHOLD_PX, window: int = 3, blur_margin: float = 0.25,
                     policy: str = "spread") -> tuple[list[int], dict[int, list[int]]]:
    """Reference frames spaced by ~min_ratio x depth of baseline; sources: neighbours with 4-25 % baseline.

    Blur-aware (blur_px per frame, defaults to pr.blur_px): the first frame that satisfies the baseline criterion
    is the default reference; among it and the next window-1 frames (all of which satisfy it too) the sharpest
    replaces it when the default is above blur_thresh or is blurrier than that sharpest by more than blur_margin
    px. Without an alternative (or without blur data) the default stays.

    Sources (policy): "near" = the two nearest in time on each side; "spread" = on each side the nearest and the
    one whose baseline is closest to WIDE_BASELINE (depth precision grows with baseline; the near one keeps the match
    where the wide one is occluded). recon.cpp select_keyframes."""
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
        if policy == "spread":
            pick = []
            sides = ((before, before[-1] if len(before) else None), (after, after[0] if len(after) else None))
            for side, first in sides:
                if first is None:
                    continue
                pick.append(int(first))
                rest = [int(k) for k in side if k != first]
                if rest:  # first minimum of |baseline - wide| in index order, as std::fabs < best in C++
                    e = [abs(float(np.linalg.norm(P[k] - P[r])) / depth_med - WIDE_BASELINE) for k in rest]
                    pick.append(rest[int(np.argmin(e))])
        else:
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
                levels: int = 3, visibility: bool = True, sources_policy: str = "spread", inv_tol_labels: float = 1.0,
                speckle_px: int = 0, carve_weight: float = 8.0, log=print) -> dict:
    """Same steps as the C++ dense stage (recon.cpp dense_from_plan): per keyframe the texture-gated sweep with its
    holes filled from 1/2 and 1/4 resolution (native.depth_coarse_to_fine; levels=1: full resolution only), then
    the multi-view filter (visibility: agreement within max(1 %, inv_tol_labels sweep labels) and free space over +-3
    keyframes; else agreement within 1 % over +-2), the speckle filter (regions < speckle_px, 0: w*h/10000, < 0: off),
    TSDF fusion with free-space carving (carve_weight, 0: off) and marching tetrahedra."""
    meds = [depth_range(pr, i)[1] for i in range(len(pr.p_wc))]
    depth_med = float(np.median(meds))
    # Validate before any native call: a non-positive median depth (all sparse points behind the cameras) makes
    # every baseline comparison false, and an empty keyframe set crashes the speckle block on depths[refs[0]].
    if not np.isfinite(depth_med) or depth_med <= 0:
        raise ValueError(f"dense: median sparse depth {depth_med} is not finite and positive "
                         "(no points in front of the cameras?)")
    refs, sources = select_keyframes(pr, depth_med, policy=sources_policy)
    if not refs:
        raise ValueError("dense: no keyframes (no frame reaches the baseline criterion: stationary scan or no "
                         "points in front of the cameras)")
    if not native.available():
        raise native.NativeUnavailable("dense stage needs the holoscan_core core library (set HOLOSCAN_CORE_LIB)")
    log(f"dense: {len(refs)} keyframes, median depth {depth_med:.3f} m")
    views, depths, lv = {}, {}, {}
    by_level = np.zeros(4, np.int64)
    label = {}  # one sweep label in inverse depth (1/m) per keyframe
    for r in refs:
        lo, _, hi = depth_range(pr, r)
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"dense: keyframe {r} has no usable depth range [{lo}, {hi}]")
        label[r] = (1.0 / lo - 1.0 / hi) / max(num_depths - 1, 1)
        views[r] = _view(pr, cap, r)
        srcs = [_view(pr, cap, k) for k in sources[r]]
        depths[r], lv[r], px = native.depth_coarse_to_fine(views[r], srcs, num_depths=num_depths, depth_min=lo,
                                                           depth_max=hi, levels=levels)
        by_level += px
    # every map is checked against its neighbours' unfiltered depths, so the result does not depend on order
    raw = {r: depths[r].copy() for r in refs}
    kept_total = removed_fs = 0
    win = 3 if visibility else 2
    for j, r in enumerate(refs):
        nb = [refs[k] for k in range(max(0, j - win), min(len(refs), j + win + 1)) if k != j]
        if not nb:
            continue
        if visibility:
            kept, rm = native.filter_visibility(views[r], depths[r], lv[r], [views[k] for k in nb],
                                                [raw[k] for k in nb], [lv[k] for k in nb], rel_tol=0.01,
                                                free_space_tol=0.03, min_agree=min(min_agree, len(nb)),
                                                inv_tol=inv_tol_labels * label[r])
            kept_total += kept
            removed_fs += rm
        else:
            kept_total += native.filter_consistency(views[r], depths[r], [views[k] for k in nb],
                                                    [raw[k] for k in nb], rel_tol=0.01,
                                                    min_agree=min(min_agree, len(nb)))
    removed_sp = 0
    if visibility and speckle_px >= 0:
        h, w = depths[refs[0]].shape
        min_px = speckle_px if speckle_px > 0 else max(16, w * h // 10000)
        for r in refs:
            removed_sp += native.filter_speckles(depths[r], rel_tol=0.02, min_px=min_px, inv_tol=2.0 * label[r])
        kept_total -= removed_sp
    log(f"dense: depth pyramid {levels} levels: {by_level[0]} / {by_level[1]} / {by_level[2]} swept depths from "
        f"full / 1/2 / 1/4; {removed_fs} removed by free space, {removed_sp} by the speckle filter")
    vox = voxel or float(np.clip(2.0 * depth_med / pr.intr.fx, 0.0015, 0.01))
    tsdf = native.Tsdf(vox, 4.0 * vox)
    pts = []
    for r in refs:
        tsdf.integrate(views[r], depths[r], pixel_step=1, max_depth=3.0 * depth_med, level=lv[r])
        pts.append(_backproject(views[r], depths[r], step=2))
    carved = 0
    if carve_weight > 0:  # after all keyframes are integrated, as in recon.cpp
        for r in refs:
            carved += tsdf.carve(views[r], depths[r], pixel_step=2, max_depth=3.0 * depth_med, weight=carve_weight)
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
            "bbox_m": [[float(v) for v in V.min(0)], [float(v) for v in V.max(0)]],
            "mesh_glb": glb, "mesh_stl": True, "keyframe_blur_px": _blur_summary(pr, refs), "depth_levels": levels,
            "swept_depths_by_level": [int(v) for v in by_level],
            "multiview_filter": "visibility" if visibility else "consistency", "removed_free_space": int(removed_fs),
            "removed_speckles": int(removed_sp), "carved_voxel_updates": int(carved), "truncation_m": 4.0 * vox}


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
