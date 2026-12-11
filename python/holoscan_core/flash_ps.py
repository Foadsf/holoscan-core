"""Phase 3 of docs/studies/flash.md: photometric normals from the rear LED, a light that moves with the camera.

Each lit frame of an interleaved scan sees a surface point X lit by the LED at C_k + R_k o (o = LED offset in the
camera frame, 1 cm on the SM-N950F). With the ambient taken from the same point in the neighbouring unlit frames, the
flash-only intensity is

    f_k = rho * E * B(theta_k) * V(phi_k) * max(0, n . l_k) / r_k^2

(B: LED beam, V: camera vignetting, r_k = |LED_k - X|, l_k the unit vector to the LED). s_k = f_k r_k^2 / (B V) is then
linear in g = rho E n, and K >= 3 views with independent l_k give n and the albedo by least squares: the core's
photometric_normal() with ambient a = 0, here with Huber reweighting (DEN-07). The light directions are nearly the
view directions, so the views must spread around the point; the Gram matrix's condition number is kept per point.

Two geometry sources:
- ``oracle``: ground-truth poses and mesh of a sim3d twin scan (isolates the photometric step);
- ``recon``: the reconstruction's trajectory.tum, recon.json intrinsics and mesh.ply (the real pipeline).

    python -m holoscan_core.flash_ps recon SCAN.mcap RECON_DIR [--radiometry linear|srgb] [--beam beam.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .capture import FLAG_TORCH, Capture, load_capture

PoseFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # times (n,) -> R_wc (n, 3, 3), C (n, 3)


# ---------------------------------------------------------------------------------------------- radiometry
def linearise(img: np.ndarray, mode: str) -> np.ndarray:
    """Luma code values (0-255) to linear light (0-1): 'linear' (tonemap=linear scans), 'srgb' (the twin)."""
    x = img.astype(np.float64) / 255.0
    if mode == "srgb":
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    if mode == "linear":
        return x
    raise ValueError(f"unknown radiometry {mode!r}")


def beam_fn(beam: dict | None) -> Callable[[np.ndarray], np.ndarray]:
    """B(theta) x V(theta) / B(0) V(0) from flash.beam()'s output (degrees), 1 without one."""
    if not beam or not beam.get("beam_x_vignetting_vs_deg"):
        return lambda th: np.ones_like(th)
    tab = np.array(beam["beam_x_vignetting_vs_deg"], dtype=np.float64)
    return lambda th: np.interp(np.degrees(th), tab[:, 0], tab[:, 1], left=tab[0, 1], right=tab[-1, 1])


# ---------------------------------------------------------------------------------------------- geometry
@dataclass
class Camera:
    fx: float
    fy: float
    cx: float  # OpenCV convention (pixel centres at integers)
    cy: float
    width: int
    height: int
    dist: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    def project(self, Xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = Xc[:, 2]
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], 1), z


def project_rs(X: np.ndarray, cam: Camera, pose: PoseFn, t_row0: float, row_dt: float, iters: int = 2):
    """Pixels, depths and camera centres of world points in a rolling-shutter frame whose row v is exposed at
    t_row0 + v row_dt: project with the centre row's pose, then re-project at each point's own row."""
    n = len(X)
    t = np.full(n, t_row0 + row_dt * (cam.height - 1) / 2)
    for _ in range(iters + 1):
        R, C = pose(t)
        Xc = np.einsum("nji,nj->ni", R, X - C)
        uv, z = cam.project(Xc)
        t = t_row0 + row_dt * np.clip(uv[:, 1], 0, cam.height - 1)
    return uv, z, R, C


def bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = img.shape
    u = np.clip(uv[:, 0], 0, w - 1.001)
    v = np.clip(uv[:, 1], 0, h - 1.001)
    u0, v0 = u.astype(int), v.astype(int)
    a, b = u - u0, v - v0
    return ((1 - a) * (1 - b) * img[v0, u0] + a * (1 - b) * img[v0, u0 + 1] + (1 - a) * b * img[v0 + 1, u0]
            + a * b * img[v0 + 1, u0 + 1])


def zbuffer_visible(uv: np.ndarray, z: np.ndarray, cam: Camera, cell: int = 3, rel_tol: float = 0.02,
                    abs_tol: float = 0.004) -> np.ndarray:
    """Points nearest the camera in their cell (vertex splat z-buffer) within a depth tolerance."""
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < cam.width - 1) & (uv[:, 1] < cam.height - 1)
    gw, gh = cam.width // cell + 1, cam.height // cell + 1
    cid = (uv[:, 1] // cell).astype(np.int64) * gw + (uv[:, 0] // cell).astype(np.int64)
    zb = np.full(gw * gh, np.inf)
    np.minimum.at(zb, cid[ok], z[ok])
    vis = np.zeros(len(z), bool)
    vis[ok] = z[ok] <= zb[cid[ok]] * (1 + rel_tol) + abs_tol
    return vis


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------------------------- solver
def solve_normals(S: np.ndarray, L: np.ndarray, W: np.ndarray, huber: float = 1.345, iters: int = 4):
    """Per point p: g = argmin sum_k w_pk rho_huber(s_pk - l_pk . g). S (P, K), L (P, K, 3), W (P, K) 0/1 validity.
    Returns n (P, 3), albedo |g| (P,), condition number of the weighted Gram matrix (P,), views used (P,)."""
    P = len(S)
    w = W.astype(np.float64).copy()
    g = np.zeros((P, 3))
    for it in range(iters + 1):
        G = np.einsum("pk,pki,pkj->pij", w, L, L) + 1e-12 * np.eye(3)
        b = np.einsum("pk,pki,pk->pi", w, L, S)
        g = np.linalg.solve(G, b[..., None])[..., 0]
        if it == iters:
            break
        r = S - np.einsum("pki,pi->pk", L, g)
        sc = 1.4826 * np.median(np.where(W > 0, np.abs(r), np.nan), axis=1, keepdims=True)
        sc = np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)
        a = np.abs(r) / (huber * sc)
        w = W * np.where(a <= 1, 1.0, 1.0 / np.maximum(a, 1e-12))
    ev = np.linalg.eigvalsh(np.einsum("pk,pki,pkj->pij", W.astype(np.float64), L, L))
    cond = ev[:, 2] / np.maximum(ev[:, 0], 1e-15)
    rho = np.linalg.norm(g, axis=1)
    return g / np.maximum(rho[:, None], 1e-15), rho, cond, W.sum(1)


@dataclass
class LitView:
    image: np.ndarray        # linear flash-only image is built from these three
    t_row0: float
    ambient: list[tuple[np.ndarray, float, float]]  # (linear image, t_row0, weight)


def observe(X: np.ndarray, Nref: np.ndarray, cam: Camera, pose: PoseFn, row_dt: float, views: list[LitView],
            led_offset_c: np.ndarray, beam: Callable[[np.ndarray], np.ndarray], min_cos: float = 0.1,
            led_offset_world: bool = False, ambient: bool = True):
    """S, L, W for solve_normals: flash-only intensity scaled by r^2 / beam at every visible, front-facing point.
    Nref (the mesh normals) only gates back faces and grazing views; it does not enter the solution. The LED sits at
    C + R o (o in the camera frame), or C + o with led_offset_world (sim3d's body_torch). ambient=False skips the
    unlit neighbours (a negative control: the room light then biases every s_k)."""
    P, K = len(X), len(views)
    S, L, W = np.zeros((P, K)), np.zeros((P, K, 3)), np.zeros((P, K))
    for k, v in enumerate(views):
        uv, z, R, C = project_rs(X, cam, pose, v.t_row0, row_dt)
        led = C + (led_offset_c[None, :] if led_offset_world else np.einsum("nij,j->ni", R, led_offset_c))
        d = led - X
        r = np.linalg.norm(d, axis=1)
        lk = d / np.maximum(r[:, None], 1e-12)
        vis = zbuffer_visible(uv, z, cam) & (np.sum(Nref * lk, 1) > min_cos)
        lit = bilinear(v.image, uv)
        amb = np.zeros(P)
        okamb = np.ones(P, bool)
        for img_a, t_a, wgt in (v.ambient if ambient else []):
            uva, za, _, _ = project_rs(X, cam, pose, t_a, row_dt)
            okamb &= (za > 0) & (uva[:, 0] >= 0) & (uva[:, 1] >= 0) & (uva[:, 0] < cam.width - 1) & (
                uva[:, 1] < cam.height - 1)
            amb += wgt * bilinear(img_a, uva)
        # angle of the LED ray from the LED axis (= camera axis) for the beam profile
        axis = R[:, :, 2]
        th = np.arccos(np.clip(np.sum(-lk * axis, 1), -1, 1))
        f = lit - amb
        S[:, k] = f * r ** 2 / np.maximum(beam(th), 1e-6)
        L[:, k] = lk
        W[:, k] = (vis & okamb & (lit < 0.98)).astype(float)  # saturated lit pixels carry no shading
    return S, L, W


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.abs(np.sum(a * b, 1)), -1, 1)))


def summary(n_ps: np.ndarray, n_true: np.ndarray, cond: np.ndarray, used: np.ndarray, max_cond: float,
            n_mesh: np.ndarray | None = None) -> dict[str, Any]:
    good = (used >= 3) & (cond < max_cond)
    out: dict[str, Any] = {"points": int(len(n_ps)), "solved": int(good.sum()), "max_cond": max_cond,
                           "views_median": float(np.median(used[good])) if good.any() else None}
    if good.any():
        e = angle_deg(n_ps[good], n_true[good])
        out["flash_normal_err_deg"] = {"median": round(float(np.median(e)), 2), "p90": round(float(np.percentile(e, 90)), 2)}
        if n_mesh is not None:
            m = angle_deg(n_mesh[good], n_true[good])
            out["mesh_normal_err_deg"] = {"median": round(float(np.median(m)), 2),
                                          "p90": round(float(np.percentile(m, 90)), 2)}
    return out


# ---------------------------------------------------------------------------------------------- recon geometry
def read_tum(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.spatial.transform import Rotation
    a = np.loadtxt(path, ndmin=2)
    return a[:, 0], a[:, 1:4], Rotation.from_quat(a[:, 4:8]).as_matrix()


def tum_pose_fn(t: np.ndarray, p: np.ndarray, R: np.ndarray) -> PoseFn:
    from scipy.spatial.transform import Rotation, Slerp
    sl = Slerp(t, Rotation.from_matrix(R))

    def f(ts: np.ndarray):
        tc = np.clip(ts, t[0], t[-1])
        return sl(tc).as_matrix(), np.stack([np.interp(tc, t, p[:, i]) for i in range(3)], 1)
    return f


def read_mesh_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    b = path.read_bytes()
    try:
        end = b.index(b"end_header\n") + len(b"end_header\n")
    except ValueError as e:
        raise ValueError(f"{path}: no end_header") from e
    try:
        header = b[:end].decode()
    except UnicodeDecodeError as e:
        raise ValueError(f"{path}: header is not ASCII") from e
    nv = nf = 0
    vprops: list[tuple[str, str]] = []
    cur = None
    fmt_ok = False
    types = {"float": "<f4", "uchar": "u1", "int": "<i4", "double": "<f8"}
    for ln in header.splitlines():
        t = ln.split()
        if not t:
            continue
        if t[:2] == ["format", "binary_little_endian"]:
            fmt_ok = True
        elif t[:2] == ["element", "vertex"]:
            if len(t) != 3:
                raise ValueError(f"{path}: malformed element line {ln!r}")
            try:
                nv = int(t[2])
            except ValueError as e:
                raise ValueError(f"{path}: bad vertex count {t[2]!r}") from e
            if nv < 0:
                raise ValueError(f"{path}: negative vertex count {nv}")
            cur = "v"
        elif t[:2] == ["element", "face"]:
            if len(t) != 3:
                raise ValueError(f"{path}: malformed element line {ln!r}")
            try:
                nf = int(t[2])
            except ValueError as e:
                raise ValueError(f"{path}: bad face count {t[2]!r}") from e
            if nf < 0:
                raise ValueError(f"{path}: negative face count {nf}")
            cur = "f"
        elif t[:1] == ["element"]:
            cur = t[1] if len(t) >= 2 else None
        elif t[:1] == ["property"] and cur == "v":
            if len(t) < 3:
                raise ValueError(f"{path}: malformed property line {ln!r}")
            if t[1] not in types:
                raise ValueError(f"{path}: unknown property type {t[1]!r} in {ln!r}")
            vprops.append((t[2], types[t[1]]))
    if not fmt_ok:
        raise ValueError(f"{path}: only binary_little_endian PLY is supported")
    names = [p[0] for p in vprops]
    if not {"x", "y", "z"} <= set(names):
        raise ValueError(f"{path}: vertex properties lack x/y/z: {names}")
    dt = np.dtype(vprops)
    if len(b) - end < dt.itemsize * nv:
        raise ValueError(f"{path}: truncated PLY body ({len(b) - end} bytes for {nv} vertices)")
    v = np.frombuffer(b, dt, nv, end)
    V = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    off = end + v.nbytes
    if len(b) - off < 13 * nf:
        raise ValueError(f"{path}: truncated PLY body ({len(b) - off} bytes for {nf} faces)")
    f = np.frombuffer(b, np.dtype([("n", "u1"), ("i", "<i4", (3,))]), nf, off)
    if nf and not np.all(f["n"] == 3):
        raise ValueError(f"{path}: only triangle faces are supported")
    faces = f["i"].astype(np.int64)
    if nf and (faces.min() < 0 or faces.max() >= nv):
        raise ValueError(f"{path}: face index out of range for {nv} vertices")
    return V, faces


def recon_geometry(cap: Capture, recon_dir: Path, radiometry: str):
    """Camera, pose function and lit views from a reconstruction of an interleaved capture."""
    rj = json.loads((recon_dir / "recon.json").read_text(encoding="utf-8"))
    K = rj["intrinsics"]
    t_tum, p_tum, R_tum = read_tum(recon_dir / "trajectory.tum")
    lit = np.array([bool(f.header.flags & FLAG_TORCH) for f in cap.frames])
    unlit_idx = np.flatnonzero(~lit)
    if len(unlit_idx) != len(t_tum):
        raise ValueError(f"{len(unlit_idx)} unlit frames but {len(t_tum)} trajectory rows")
    h0 = cap.frames[0].header
    w, h = h0.width, h0.height
    if "stereo" in rj:
        raise ValueError("stereo captures are not interleaved")
    readout = rj.get("readout_ms") or h0.rolling_shutter_skew_ns * 1e-6
    row_dt = readout * 1e-3 / max(1, h - 1)
    # anchor = mid exposure of the centre row (core FrameTiming::anchor): the stamp-to-anchor offset of the unlit
    # frames carries t_d and the camera clock, and applies to the lit frames too
    stamp = np.array([f.header.t_sensor_ns * 1e-9 for f in cap.frames])
    off = float(np.median(t_tum - stamp[unlit_idx]))
    t_row0 = stamp + off - readout * 1e-3 / 2
    cam = Camera(K["fx"], K["fy"], K["cx"], K["cy"], w, h, tuple(K.get("dist_opencv_k1k2p1p2k3", [0] * 5)))
    pose = tum_pose_fn(t_tum, p_tum, R_tum)
    imgs = [linearise(f.image, radiometry) for f in cap.frames]
    views = []
    for i in np.flatnonzero(lit):
        a = next((j for j in range(i - 1, max(-1, i - 4), -1) if not lit[j]), None)
        b = next((j for j in range(i + 1, min(len(lit), i + 4)) if not lit[j]), None)
        if a is None or b is None:
            continue
        wb = (stamp[i] - stamp[a]) / (stamp[b] - stamp[a])
        views.append(LitView(imgs[i], t_row0[i], [(imgs[a], t_row0[a], 1 - wb), (imgs[b], t_row0[b], wb)]))
    return cam, pose, row_dt, views


def run_recon(mcap: str, recon_dir: str, radiometry: str, beam: dict | None, led_offset_m: tuple[float, float, float],
              max_points: int, max_cond: float) -> dict[str, Any]:
    cap = load_capture(mcap)
    rd = Path(recon_dir)
    cam, pose, row_dt, views = recon_geometry(cap, rd, radiometry)
    V, F = read_mesh_ply(rd / "mesh.ply")
    N = vertex_normals(V, F)
    sel = np.linspace(0, len(V) - 1, min(max_points, len(V))).astype(int)
    S, L, W = observe(V[sel], N[sel], cam, pose, row_dt, views, np.array(led_offset_m), beam_fn(beam))
    n_ps, rho, cond, used = solve_normals(S, L, W)
    out = summary(n_ps, N[sel], cond, used, max_cond)
    out["note"] = "no truth here: flash_normal_err_deg is the angle to the reconstructed mesh's own normals"
    out.update(lit_views=len(views), radiometry=radiometry)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m holoscan_core.flash_ps", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("recon")
    p.add_argument("mcap")
    p.add_argument("recon_dir")
    p.add_argument("--radiometry", default="linear", choices=["linear", "srgb"])
    p.add_argument("--beam")
    p.add_argument("--led-offset-m", type=float, nargs=3, default=(0.01, 0.0, 0.0))
    p.add_argument("--max-points", type=int, default=20000)
    p.add_argument("--max-cond", type=float, default=50.0)
    a = ap.parse_args(argv)
    beam = json.loads(Path(a.beam).read_text(encoding="utf-8")) if a.beam else None
    out = run_recon(a.mcap, a.recon_dir, a.radiometry, beam, tuple(a.led_offset_m), a.max_points, a.max_cond)
    json.dump(out, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
