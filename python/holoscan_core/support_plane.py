"""Support-plane study prototype: find the table/floor an object stands on and remove it from the reconstruction.

Study code (docs/studies/support-plane.md); the pipeline and the app do not call it yet.

Detection works on any point set in the recon's world frame, where z points up (docs/UNITS.md):
  * ``gravity_plane``: the normal starts as world +z (the VI-BA's gravity), the height is the strongest horizontal
    layer of points near the scan's focus point (where the optical axes converge), then a RANSAC whose normal may
    tilt at most ``max_tilt_deg`` away from +z refines it; a least-squares fit on the inliers gives the final plane.
  * ``ransac_plane``: plain 3-point RANSAC with no prior (the baseline it is compared with).
Removal: ``crop_faces`` (after meshing) or ``mask_depth`` (before fusion). ``isolate`` keeps the cluster of
surviving faces nearest the focus point (drops chairs, radiators, the far end of the table); ``underside_cap``
closes the object's footprint with a flat cap on the plane.

The plane is ``n . x + d = 0`` with the unit normal ``n`` pointing to the side the cameras are on, so the signed
distance ``n . x + d`` is the height above the support.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Plane:
    n: np.ndarray                  # unit normal, towards the cameras
    d: float                       # n . x + d = 0
    method: str = ""
    inliers: int = 0
    n_points: int = 0
    rms_m: float = float("nan")    # RMS distance of the inliers to the plane
    tilt_deg: float = float("nan")  # angle between n and world +z (gravity)
    info: dict = field(default_factory=dict)

    def distance(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, float) @ self.n + self.d

    def to_json(self) -> dict:
        r = asdict(self)
        r["n"] = [float(v) for v in self.n]
        return r


# ---------------------------------------------------------------- I/O


def read_ply(path) -> tuple[np.ndarray, np.ndarray | None]:
    """Binary little-endian PLY as written by holoscan-core (float32 x y z, optional RGB; optional uchar/int32 faces)."""
    types = {"float": "<f4", "uchar": "u1", "uint8": "u1", "int": "<i4", "uint": "<u4", "double": "<f8"}
    with open(path, "rb") as f:
        nv = nf = 0
        fmt_ok = False
        cur = None
        vprops: list[tuple[str, str]] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            s = line.decode("ascii", errors="replace").strip()
            t = s.split()
            if t[:1] == ["format"]:
                if "binary_little_endian" not in s:
                    raise ValueError(f"{path}: only binary_little_endian PLY is supported")
                fmt_ok = True
            elif t[:2] == ["element", "vertex"]:
                try:
                    nv = int(t[-1])
                except (IndexError, ValueError) as e:
                    raise ValueError(f"{path}: malformed element line {s!r}") from e
                if nv < 0:
                    raise ValueError(f"{path}: negative vertex count {nv}")
                cur = "v"
            elif t[:2] == ["element", "face"]:
                try:
                    nf = int(t[-1])
                except (IndexError, ValueError) as e:
                    raise ValueError(f"{path}: malformed element line {s!r}") from e
                if nf < 0:
                    raise ValueError(f"{path}: negative face count {nf}")
                cur = "f"
            elif t[:1] == ["element"]:
                cur = t[1] if len(t) >= 2 else None
            elif t[:1] == ["property"] and cur == "v" and len(t) >= 3 and t[1] in types:
                vprops.append((t[2], types[t[1]]))
            elif s == "end_header":
                break
        if not fmt_ok:
            raise ValueError(f"{path}: only binary_little_endian PLY is supported")
        dt = np.dtype(vprops) if vprops and {"x", "y", "z"} <= {p[0] for p in vprops} else np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
        raw = f.read(dt.itemsize * nv)
        if len(raw) < dt.itemsize * nv:
            raise ValueError(f"{path}: truncated PLY body ({len(raw)} bytes for {nv} vertices)")
        v = np.frombuffer(raw, dt, nv)
        V = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
        F = None
        if nf:
            frec = f.read(13 * nf)
            if len(frec) < 13 * nf:
                raise ValueError(f"{path}: truncated PLY body ({len(frec)} bytes for {nf} faces)")
            rec = np.frombuffer(frec, dtype=[("n", "u1"), ("i", "<i4", (3,))])
            if not np.all(rec["n"] == 3):
                raise ValueError(f"{path}: only triangle faces are supported")
            F = rec["i"].astype(np.int64)
    return V, F


def write_ply(path, V: np.ndarray, F: np.ndarray | None = None) -> None:
    from .dense import write_ply as _w
    _w(Path(path), V, F)


def compact(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop vertices no face uses and renumber."""
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    remap = np.cumsum(used) - 1
    return V[used], remap[F]


# ---------------------------------------------------------------- geometry helpers


def focus_point(p_wc: np.ndarray, R_wc: np.ndarray) -> np.ndarray:
    """Least-squares point closest to every optical axis (camera centre p, direction R[:, 2]): where the user aimed.

    lstsq, not solve: parallel optical axes make A singular, and the least-squares point is still defined."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, a in zip(np.asarray(p_wc, float), np.asarray(R_wc, float)[:, :, 2]):
        M = np.eye(3) - np.outer(a, a)
        A += M
        b += M @ c
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_plane_lsq(P: np.ndarray) -> tuple[np.ndarray, float]:
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][-1]
    return n, -float(n @ c)


def _orient(n: np.ndarray, d: float, toward: np.ndarray) -> tuple[np.ndarray, float]:
    return (n, d) if n @ toward + d >= 0 else (-n, -d)


def _tilt(n: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(n @ UP), 0.0, 1.0))))


def _finish(P: np.ndarray, n: np.ndarray, d: float, thresh: float, toward: np.ndarray, method: str,
            n_total: int, info: dict, refine: int = 3) -> Plane:
    for _ in range(refine):                          # least squares on the inliers, re-select, repeat
        inl = np.abs(P @ n + d) < thresh
        if inl.sum() < 3:
            break
        n, d = fit_plane_lsq(P[inl])
    n, d = _orient(n, d, toward)
    r = P @ n + d
    inl = np.abs(r) < thresh
    rms = float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else float("nan")
    return Plane(n, float(d), method, int(inl.sum()), int(n_total), rms, _tilt(n), info)


# ---------------------------------------------------------------- detection


def ransac_plane(P: np.ndarray, thresh: float = 0.004, iters: int = 500, toward: np.ndarray | None = None,
                 prior: np.ndarray | None = None, max_tilt_deg: float | None = None, seed: int = 0,
                 method: str = "ransac") -> Plane:
    """Largest plane by inlier count. With ``prior`` and ``max_tilt_deg`` only normals within that angle of the
    prior are scored (a gravity-constrained RANSAC)."""
    P = np.asarray(P, float)
    if len(P) < 3:
        raise ValueError("ransac_plane needs at least 3 points")
    rng = np.random.default_rng(seed)
    toward = P.mean(0) + UP if toward is None else np.asarray(toward, float)
    cos_min = np.cos(np.radians(max_tilt_deg)) if (prior is not None and max_tilt_deg is not None) else -1.0
    best, best_n, best_d = -1, None, 0.0
    idx = rng.integers(0, len(P), size=(iters, 3))
    for i, j, k in idx:
        n = np.cross(P[j] - P[i], P[k] - P[i])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if prior is not None and abs(n @ prior) < cos_min:
            continue
        d = -float(n @ P[i])
        c = int(np.count_nonzero(np.abs(P @ n + d) < thresh))
        if c > best:
            best, best_n, best_d = c, n, d
    if best_n is None:
        raise ValueError("ransac_plane: no admissible hypothesis")
    return _finish(P, best_n, best_d, thresh, toward, method, len(P), {"iters": iters, "thresh_m": thresh})


def gravity_plane(P: np.ndarray, focus: np.ndarray | None = None, toward: np.ndarray | None = None,
                  radius: float | None = None, bin_m: float = 0.002, thresh: float = 0.004,
                  max_tilt_deg: float = 10.0, iters: int = 300, seed: int = 0) -> Plane:
    """Support plane with the gravity prior.

    1. Keep the points within ``radius`` (horizontal) of the focus point and below it (the object is above its
       support, and clutter far from where the user aimed does not vote). Default radius: 1.5 x the focus height
       above the lowest kept point, at least 0.15 m.
    2. Height histogram along +z (``bin_m``); the strongest layer is the support.
    3. Gravity-constrained RANSAC on the points within 3 x ``thresh`` of that layer (normal within
       ``max_tilt_deg`` of +z: a tilted support or a gravity error of a few degrees), then least squares."""
    P = np.asarray(P, float)
    if len(P) < 3:
        raise ValueError(f"gravity_plane needs at least 3 points, got {len(P)}")
    sel = np.ones(len(P), bool)
    info: dict = {}
    if focus is not None:
        focus = np.asarray(focus, float)
        below = P[:, 2] <= focus[2]
        if radius is None:
            zlo = np.percentile(P[below, 2], 1) if below.any() else focus[2] - 0.1
            radius = max(0.15, 1.5 * (focus[2] - zlo))
        sel = below & (np.hypot(P[:, 0] - focus[0], P[:, 1] - focus[1]) < radius)
        info["radius_m"] = float(radius)
        if sel.sum() < 50:                           # too few: fall back to every point below the focus
            sel = below if below.sum() >= 50 else np.ones(len(P), bool)
    Q = P[sel]
    z = Q[:, 2]
    edges = np.arange(z.min(), z.max() + 2 * bin_m, bin_m)
    h, _ = np.histogram(z, bins=edges)
    hs = np.convolve(h, [0.25, 0.5, 0.25], mode="same")
    k = int(np.argmax(hs))
    z0 = 0.5 * (edges[k] + edges[k + 1])
    info.update({"layer_z_m": float(z0), "layer_share": float(h[max(0, k - 1):k + 2].sum() / max(1, len(z))),
                 "candidates": int(len(Q))})
    band = Q[np.abs(z - z0) < 3 * thresh]
    if toward is None:
        toward = focus if focus is not None else Q.mean(0) + UP
    n, d = UP.copy(), -z0
    for it in range(5):                              # a tilted support crosses height bins: re-select the band by
        if len(band) < 3:                            # distance to the current plane and refit until it settles
            break
        pl = ransac_plane(band, thresh, iters, toward, prior=UP, max_tilt_deg=max_tilt_deg, seed=seed + it)
        moved = np.degrees(np.arccos(np.clip(abs(pl.n @ n), 0.0, 1.0)))
        n, d = pl.n, pl.d
        band = Q[np.abs(Q @ n + d) < 3 * thresh]
        if moved < 0.05 and it:
            break
    info["band_iterations"] = it + 1
    # final fit and statistics against every candidate point, not just the band
    return _finish(Q, n, d, thresh, np.asarray(toward, float), "gravity", len(Q), info)


# ---------------------------------------------------------------- removal / isolation


def crop_faces(V: np.ndarray, F: np.ndarray, plane: Plane, tol: float) -> np.ndarray:
    """Face keep-mask: a face survives when its centroid is more than ``tol`` above the plane (the plane band and
    everything below it go)."""
    return plane.distance(V[F].mean(1)) > tol


def mask_depth(depth: np.ndarray, K, R_rows: np.ndarray, C_rows: np.ndarray, plane: Plane, tol: float,
               footprint: "Footprint | None" = None, tol_out: float | None = None) -> int:
    """Zero (in place) the depth samples within ``tol`` of the plane or below it; returns how many were dropped.
    With a ``footprint`` the tolerance is two-band, as in ``two_band_crop``: ``tol`` under the footprint,
    ``tol_out`` elsewhere. Rolling-shutter view: per-row camera-to-world R (h,3,3) and centre C (h,3), z-depth
    convention (native.View)."""
    fx, fy, cx, cy = K
    h, w = depth.shape
    R = np.asarray(R_rows, float).reshape(h, 3, 3)
    C = np.asarray(C_rows, float).reshape(h, 3)
    u = (np.arange(w) - cx) / fx
    v = (np.arange(h) - cy) / fy
    # height of pixel (r, c) = n . (R_r [u_c, v_r, 1] z + C_r) + d = z * (a_r * u_c + b_r) + e_r
    nR = np.einsum("j,rjk->rk", plane.n, R)          # n^T R_r, (h, 3)
    a, b = nR[:, 0], nR[:, 1] * v + nR[:, 2]
    e = C @ plane.n + plane.d
    dist = depth * (a[:, None] * u[None, :] + b[:, None]) + e[:, None]
    valid = (depth > 0) & np.isfinite(depth)
    thr = np.full(depth.shape, tol)
    if footprint is not None and tol_out is not None:
        thr[:] = tol_out
        rr, cc = np.nonzero(valid & (dist <= tol_out) & (dist > tol))
        if len(rr):                                   # only the ambiguous band needs the footprint lookup
            z = depth[rr, cc]
            X = np.einsum("nij,nj->ni", R[rr], np.stack([u[cc] * z, v[rr] * z, z], 1)) + C[rr]
            inside = footprint.contains(X)
            thr[rr[inside], cc[inside]] = tol
    drop = valid & (dist <= thr)
    depth[drop] = 0.0
    return int(drop.sum())


def isolate(V: np.ndarray, F: np.ndarray, keep: np.ndarray, focus: np.ndarray, cell: float = 0.01,
            gap_cells: int = 2, seed_radius: float = 0.05) -> np.ndarray:
    """Restrict ``keep`` to the spatial cluster nearest the focus point (``isolate_points`` on face centroids)."""
    return isolate_points(V[F].mean(1), keep, focus, cell, gap_cells, seed_radius)


def isolate_points(X: np.ndarray, keep: np.ndarray, focus: np.ndarray, cell: float = 0.01, gap_cells: int = 2,
                   seed_radius: float = 0.05) -> np.ndarray:
    """Restrict ``keep`` to the spatial cluster nearest the focus point.

    The dense mesh of a weakly textured object is many fragments, so mesh connectivity would keep a sliver.
    Instead: occupancy grid of the kept points (``cell``), dilated by ``gap_cells`` (bridges gaps up to about
    2 x gap_cells x cell), 26-connected labels; the cluster with the most points within ``seed_radius`` of the
    focus wins (the nearest cluster when none is that close)."""
    from scipy import ndimage
    keep = keep.copy()
    if not keep.any():
        return keep
    cen = X[keep]
    lo = cen.min(0) - (gap_cells + 1) * cell
    ijk = np.floor((cen - lo) / cell).astype(np.int64)
    shape = ijk.max(0) + gap_cells + 2
    occ = np.zeros(shape, bool)
    occ[tuple(ijk.T)] = True
    grown = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), bool), iterations=gap_cells) if gap_cells else occ
    lab, nlab = ndimage.label(grown, structure=np.ones((3, 3, 3), bool))
    face_lab = lab[tuple(ijk.T)]
    dist = np.linalg.norm(cen - np.asarray(focus, float), axis=1)
    near = dist < seed_radius
    if near.any():
        target = np.bincount(face_lab[near]).argmax()
    else:
        target = face_lab[np.argmin(dist)]
    sub = face_lab == target
    keep[np.flatnonzero(keep)[~sub]] = False
    return keep


class Footprint:
    """The object's footprint on the support plane: a raster (``cell``) of where the tall part of the focus
    cluster projects along the plane normal, grown by ``grow``. Built once from points (depth samples before
    fusion, or face centroids after meshing) and queried for any 3D point."""

    def __init__(self, X: np.ndarray, plane: Plane, focus: np.ndarray, h_tall: float = 0.02, cell: float = 0.005,
                 grow: float = 0.015):
        from scipy import ndimage
        self.plane, self.cell = plane, cell
        self.e1, self.e2, self.o = plane_basis(plane)
        X = np.asarray(X, float)
        tall = isolate_points(X, plane.distance(X) > h_tall, focus)
        g = int(np.ceil(grow / cell))
        if not tall.any():
            self.lo, self.m = np.zeros(2), np.zeros((1, 1), bool)
            return
        uv = self._uv(X[tall])
        self.lo = uv.min(0) - (g + 1) * cell
        ij = np.floor((uv - self.lo) / cell).astype(np.int64)
        m = np.zeros(ij.max(0) + g + 2, bool)
        m[tuple(ij.T)] = True
        if g:
            yy, xx = np.mgrid[-g:g + 1, -g:g + 1]
            m = ndimage.binary_dilation(m, structure=(xx * xx + yy * yy) <= g * g)
        self.m = m

    def _uv(self, X: np.ndarray) -> np.ndarray:
        D = np.asarray(X, float) - self.o
        return np.stack([D @ self.e1, D @ self.e2], 1)

    def contains(self, X: np.ndarray) -> np.ndarray:
        ij = np.floor((self._uv(X) - self.lo) / self.cell).astype(np.int64)
        ok = (ij >= 0).all(1) & (ij[:, 0] < self.m.shape[0]) & (ij[:, 1] < self.m.shape[1])
        out = np.zeros(len(ij), bool)
        out[ok] = self.m[ij[ok, 0], ij[ok, 1]]
        return out

    @property
    def area_m2(self) -> float:
        return float(self.m.sum()) * self.cell ** 2


def footprint_mask(V: np.ndarray, F: np.ndarray, plane: Plane, focus: np.ndarray, h_tall: float = 0.02,
                   cell: float = 0.005, grow: float = 0.015) -> np.ndarray:
    """Per-face flag: the face's centroid projects (along the plane normal) into the object's footprint, i.e. within
    ``grow`` of a face of the focus cluster that stands more than ``h_tall`` above the plane."""
    c = V[F].mean(1)
    return Footprint(c, plane, focus, h_tall, cell, grow).contains(c)


def two_band_crop(V: np.ndarray, F: np.ndarray, plane: Plane, focus: np.ndarray, tol_in: float = 0.006,
                  tol_out: float = 0.025, h_tall: float = 0.02, grow: float = 0.015) -> np.ndarray:
    """Face keep-mask with a tolerance that depends on where the face is: under the object's footprint
    (``footprint_mask``) only ``tol_in`` above the plane goes, so the object's lower edge survives; elsewhere the
    whole noisy table layer up to ``tol_out`` goes. Below the plane everything goes."""
    h = plane.distance(V[F].mean(1))
    return (h > tol_out) | ((h > tol_in) & footprint_mask(V, F, plane, focus, h_tall, grow=grow))


def plane_basis(plane: Plane) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal (e1, e2) spanning the plane and the plane point closest to the origin."""
    n = plane.n
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2, -plane.d * n


def underside_cap(V: np.ndarray, F: np.ndarray, plane: Plane, contact: float = 0.02, cell: float = 0.003,
                  close_cells: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Flat cap on the plane under the object's footprint: the vertices of ``F`` within ``contact`` of the plane,
    rasterised on the plane (``cell``), morphologically closed and hole-filled, emitted as two triangles per cell
    facing down (-n). Not watertight by itself: the stl-printable-mesh work owns stitching."""
    from scipy import ndimage
    used = np.unique(F.ravel())
    X = V[used]
    h = plane.distance(X)
    X = X[(h > 0) & (h < contact)]
    if len(X) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    e1, e2, o = plane_basis(plane)
    uv = np.stack([(X - o) @ e1, (X - o) @ e2], 1)
    lo = uv.min(0) - (close_cells + 1) * cell
    ij = np.floor((uv - lo) / cell).astype(np.int64)
    m = np.zeros(ij.max(0) + close_cells + 2, bool)
    m[tuple(ij.T)] = True
    if close_cells:
        m = ndimage.binary_closing(m, structure=np.ones((3, 3), bool), iterations=close_cells)
    m = ndimage.binary_fill_holes(m)
    ii, jj = np.nonzero(m)
    gj = m.shape[1] + 1
    vid = lambda a, b: a * gj + b  # noqa: E731
    quads = np.stack([vid(ii, jj), vid(ii + 1, jj), vid(ii + 1, jj + 1), vid(ii, jj + 1)], 1)
    tris = np.concatenate([quads[:, [0, 2, 1]], quads[:, [0, 3, 2]]])  # wound so the normal is -n (downwards)
    used_v, inv = np.unique(tris.ravel(), return_inverse=True)
    a, b = used_v // gj, used_v % gj
    uvv = lo + np.stack([a, b], 1) * cell
    Vc = o + uvv[:, :1] * e1 + uvv[:, 1:] * e2
    return Vc, inv.reshape(-1, 3)


# ---------------------------------------------------------------- evaluation against a hand-drawn footprint


def point_in_polygon(xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorised over points."""
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi)
        inside ^= cross
        j = i
    return inside


def evaluate_removal(V: np.ndarray, F: np.ndarray, keep: np.ndarray, plane: Plane, footprint_xy: np.ndarray,
                     table_radius: float, centre_xy: np.ndarray, table_band: float = 0.025,
                     object_min_h: float = 0.0) -> dict:
    """Removal metrics against a manual annotation in world x/y (single-object scenes).

    Object faces: centroid inside the footprint polygon and higher than ``object_min_h`` above the plane, or
    within ``table_radius`` of ``centre_xy`` and more than ``table_band`` above the plane (overhanging parts).
    Table faces: outside the footprint, within ``table_radius`` and within ``table_band`` of the plane.
    Clutter: the rest (beyond ``table_radius``, or more than ``table_band`` below the plane): chairs, radiator.
    Faces inside the footprint in the plane band count as object, so ``object_removed`` is an upper bound: it
    includes the table seen through gaps between the object's parts."""
    c = V[F].mean(1)
    h = plane.distance(c)
    inside = point_in_polygon(c[:, :2], np.asarray(footprint_xy, float))
    near = np.hypot(c[:, 0] - centre_xy[0], c[:, 1] - centre_xy[1]) < table_radius
    obj = (inside & (h > object_min_h)) | (~inside & near & (h >= table_band))
    table = ~inside & near & (np.abs(h) < table_band)
    clutter = ~obj & ~table & ~(inside & near)
    removed = ~keep
    return {"faces": int(len(F)), "object_faces": int(obj.sum()), "table_faces": int(table.sum()),
            "clutter_faces": int(clutter.sum()),
            "table_removed_frac": float(removed[table].mean()) if table.any() else float("nan"),
            "object_removed_frac": float(removed[obj].mean()) if obj.any() else float("nan"),
            "object_removed": int((removed & obj).sum()),
            "clutter_removed_frac": float(removed[clutter].mean()) if clutter.any() else float("nan"),
            "kept_faces": int(keep.sum())}


# ---------------------------------------------------------------- CLI


def _load_focus(recon: Path | None) -> np.ndarray | None:
    if recon is None or not (recon / "trajectory.tum").is_file():
        return None
    from .evaluate import read_tum
    _, p, R = read_tum(recon / "trajectory.tum")
    return focus_point(p, R)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m holoscan_core.support_plane",
                                 description="detect the support plane of a scan and crop it (study prototype)")
    ap.add_argument("mesh", help="mesh.ply from a recon (world frame, z up)")
    ap.add_argument("--recon", type=Path, help="recon directory (trajectory.tum gives the focus point)")
    ap.add_argument("--detect-on", choices=["mesh", "points"], default="mesh",
                    help="fit the plane to the mesh vertices or to points.ply next to the mesh")
    ap.add_argument("--method", choices=["gravity", "ransac"], default="gravity")
    ap.add_argument("--thresh", type=float, default=0.004, help="plane inlier threshold, m")
    ap.add_argument("--tol", type=float, default=0.006, help="crop: faces this close to the plane (or below) go, m")
    ap.add_argument("--max-tilt", type=float, default=10.0, help="gravity method: max normal tilt, deg")
    ap.add_argument("--two-band", action="store_true",
                    help="--tol under the object's footprint, --tol-out elsewhere (needs --recon)")
    ap.add_argument("--tol-out", type=float, default=0.025, help="two-band: tolerance off the footprint, m")
    ap.add_argument("--isolate", action="store_true", help="keep only the cluster at the focus point")
    ap.add_argument("--cap", action="store_true", help="add a flat cap under the object's footprint")
    ap.add_argument("--footprint", type=Path, help="JSON annotation {footprint_xy, centre_xy, table_radius} -> metrics")
    ap.add_argument("-o", "--out", type=Path, help="cropped mesh.ply")
    ap.add_argument("--json", type=Path, help="report JSON")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    V, F = read_ply(a.mesh)
    if F is None:
        ap.error("mesh has no faces")
    focus = _load_focus(a.recon)
    P = V[np.unique(F.ravel())] if a.detect_on == "mesh" else read_ply(Path(a.mesh).with_name("points.ply"))[0]
    rng = np.random.default_rng(a.seed)
    if len(P) > 200_000:                             # detection does not need every vertex
        P = P[rng.choice(len(P), 200_000, replace=False)]
    t0 = time.perf_counter()
    if a.method == "gravity":
        plane = gravity_plane(P, focus=focus, thresh=a.thresh, max_tilt_deg=a.max_tilt, seed=a.seed)
    else:
        plane = ransac_plane(P, a.thresh, iters=1000, toward=focus, seed=a.seed)
    t_det = time.perf_counter() - t0
    t0 = time.perf_counter()
    if (a.isolate or a.two_band) and focus is None:
        ap.error("--isolate and --two-band need --recon with trajectory.tum")
    keep = two_band_crop(V, F, plane, focus, a.tol, a.tol_out) if a.two_band else crop_faces(V, F, plane, a.tol)
    if a.isolate:
        keep = isolate(V, F, keep, focus)
    t_rm = time.perf_counter() - t0
    rep = {"schema": "holoscan_core.support_plane/0", "mesh": str(a.mesh), "plane": plane.to_json(),
           "focus": None if focus is None else focus.tolist(), "tol_m": a.tol, "faces_in": int(len(F)),
           "faces_kept": int(keep.sum()), "detect_ms": 1e3 * t_det, "remove_ms": 1e3 * t_rm}
    if a.footprint:
        ann = json.loads(a.footprint.read_text(encoding="utf-8"))
        rep["metrics"] = evaluate_removal(V, F, keep, plane, np.array(ann["footprint_xy"]),
                                          ann["table_radius"], np.array(ann["centre_xy"]))
    if a.out:
        Vk, Fk = compact(V, F[keep])
        if a.cap:
            Vc, Fc = underside_cap(Vk, Fk, plane)
            Fk = np.concatenate([Fk, Fc + len(Vk)])
            Vk = np.concatenate([Vk, Vc])
            rep["cap_faces"] = int(len(Fc))
        write_ply(a.out, Vk, Fk)
    text = json.dumps(rep, indent=2)
    if a.json:
        a.json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
