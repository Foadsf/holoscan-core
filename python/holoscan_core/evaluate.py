"""Evaluation against ground truth (twin or lab): trajectory (Sim3/SE3 ATE, scale, rotation), time offset and
surface accuracy / completeness / F-score. Gates are defined in docs/UNITS.md and stated before any run."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geom import rot_angle_deg

GATES = {"ate_sim3_mm": 15.0, "scale_error_pct": 5.0, "rot_err_deg": 1.0, "t_d_err_ms": 0.5,
         "accuracy_mm": 12.0, "fscore_10mm": 0.65}


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimising |dst - (s R src + t)|."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 2 or len(src) != len(dst):
        raise ValueError(f"umeyama needs at least 2 matching points, got {len(src)} and {len(dst)}")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    # Coincident source points: the scale divides by the spread (zero), so there is no alignment to find.
    if float(xs.var(0).sum()) == 0.0:
        raise ValueError("umeyama: source points are coincident")
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / xs.var(0).sum()) if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def gt_poses_at(gt, t_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GT camera rotation (nearest sample) and position (linear) at boot times."""
    tg = gt["t_ns"].astype(np.int64)
    if len(tg) < 2:
        raise ValueError("ground truth needs at least 2 poses to interpolate")
    if np.any(np.diff(tg) <= 0):
        raise ValueError("ground-truth timestamps must be strictly increasing (duplicate or out-of-order poses)")
    k = np.clip(np.searchsorted(tg, t_ns), 1, len(tg) - 1)
    a = ((t_ns - tg[k - 1]) / (tg[k] - tg[k - 1]))[:, None]
    p = (1 - a) * gt["p_wc"][k - 1] + a * gt["p_wc"][k]
    near = np.where(a[:, 0] < 0.5, k - 1, k)
    return gt["R_wc"][near], p


def trajectory_metrics(t_ns, p_est, R_est, gt) -> dict:
    R_gt, p_gt = gt_poses_at(gt, t_ns)
    s, R, t = umeyama(p_est, p_gt, True)
    ate_sim3 = np.sqrt(np.mean(np.sum((s * p_est @ R.T + t - p_gt) ** 2, 1)))
    _, R1, t1 = umeyama(p_est, p_gt, False)
    ate_se3 = np.sqrt(np.mean(np.sum((p_est @ R1.T + t1 - p_gt) ** 2, 1)))
    # rotation error after the best global rotation (yaw is not seen by position ATE on orbits)
    Rg = R_gt @ np.swapaxes(R_est, 1, 2)
    U, _, Vt = np.linalg.svd(Rg.sum(0))
    Ra = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    rot = rot_angle_deg(Ra @ R_est, R_gt)
    return {"ate_sim3_mm": 1e3 * float(ate_sim3), "ate_se3_mm": 1e3 * float(ate_se3),
            "scale_error_pct": (100.0 * abs(1.0 / s - 1.0)) if (np.isfinite(s) and s > 0) else float("inf"),
            "sim3_scale": float(s),
            "rot_err_deg": float(np.sqrt(np.mean(rot ** 2))), "rot_err_max_deg": float(rot.max()),
            "n_poses": int(len(t_ns)), "align": {"R": R1.tolist(), "t": t1.tolist()}}


def sample_mesh(V: np.ndarray, F: np.ndarray, spacing: float, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.ceil(area / spacing ** 2 * 2)).astype(int)
    idx = np.repeat(np.arange(len(F)), n)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    flip = r1 + r2 > 1
    r1, r2 = np.where(flip, 1 - r1, r1), np.where(flip, 1 - r2, r2)
    return a[idx] + r1[:, None] * (b[idx] - a[idx]) + r2[:, None] * (c[idx] - a[idx])


def surface_metrics(est_pts_world: np.ndarray, gt, thresholds_mm=(2.0, 5.0, 10.0)) -> dict:
    """Accuracy: est -> GT mesh surface. Completeness: GT visible surface -> est. F-score at each threshold.

    Missing ground truth (no GT mesh or no visible GT points) gives None (inconclusive). An empty estimated
    point cloud when ground truth IS present fails the gate (accuracy inf, fscore 0.0)."""
    V = np.asarray(gt.get("mesh_vertices", []), dtype=np.float64)
    F = np.asarray(gt.get("mesh_faces", []))
    vis = np.asarray(gt.get("visible_points", []), dtype=np.float64)
    if len(V) == 0 or len(F) == 0:
        return {"n_est": int(len(est_pts_world)), "n_gt_visible": int(len(vis)), "accuracy_mm": None,
                "accuracy_median_mm": None, "completeness_mm": None,
                **{f"fscore_{int(t)}mm": None for t in thresholds_mm}}
    if len(est_pts_world) == 0:
        return {"n_est": 0, "n_gt_visible": int(len(vis)), "accuracy_mm": float("inf"),
                "accuracy_median_mm": float("inf"),
                "completeness_mm": float("inf") if len(vis) else None,
                **{f"fscore_{int(t)}mm": (0.0 if len(vis) else None) for t in thresholds_mm}}
    mesh_pts = sample_mesh(V, F, 0.0005)
    d_acc = cKDTree(mesh_pts).query(est_pts_world)[0] * 1e3
    out = {"n_est": int(len(est_pts_world)), "n_gt_visible": int(len(vis)),
           "accuracy_mm": float(np.mean(d_acc)), "accuracy_median_mm": float(np.median(d_acc))}
    if len(vis):
        d_cmp = cKDTree(est_pts_world).query(vis)[0] * 1e3
        out["completeness_mm"] = float(np.mean(d_cmp))
    else:
        d_cmp = np.zeros(0)
        out["completeness_mm"] = None
    for t in thresholds_mm:
        p = float(np.mean(d_acc < t))
        if len(vis):
            r = float(np.mean(d_cmp < t))
            out[f"precision_{int(t)}mm"], out[f"recall_{int(t)}mm"] = p, r
            out[f"fscore_{int(t)}mm"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
        else:
            out[f"precision_{int(t)}mm"], out[f"recall_{int(t)}mm"] = p, None
            out[f"fscore_{int(t)}mm"] = None
    return out


def read_tum(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.spatial.transform import Rotation
    try:
        a = np.loadtxt(path, ndmin=2)
    except (OSError, ValueError) as e:
        raise ValueError(f"malformed TUM trajectory {path}: {e}") from e
    if a.ndim != 2 or a.shape[1] < 8 or len(a) == 0:
        raise ValueError(f"malformed TUM trajectory {path}: expected rows of 8 columns, got shape {a.shape}")
    return np.round(a[:, 0] * 1e9).astype(np.int64), a[:, 1:4], Rotation.from_quat(a[:, 4:8]).as_matrix()


def read_ply_vertices(path) -> np.ndarray:
    """Vertex positions (n, 3) of a holoscan-core PLY, with or without vertex colours."""
    return read_ply_vertex_colours(path)[0]


def read_ply_vertex_colours(path) -> tuple[np.ndarray, np.ndarray | None]:
    """Vertices (n, 3) and, when the PLY has uchar red/green/blue after float x, y, z, their colours (n, 3) uint8."""
    with open(path, "rb") as f:
        n, props, in_vertex, fmt_ok, saw_end = 0, [], False, False, False
        for _ in range(1000):
            raw = f.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="replace").strip()
            parts = line.split()
            if parts[:2] == ["format", "binary_little_endian"]:
                fmt_ok = True
            elif parts[:1] == ["element"]:
                in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                if in_vertex:
                    try:
                        n = int(parts[2])
                    except ValueError as e:
                        raise ValueError(f"{path}: bad vertex count {line!r}") from e
                    if n < 0:
                        raise ValueError(f"{path}: negative vertex count {n}")
            elif parts[:1] == ["property"] and in_vertex:
                props.append(tuple(parts[1:]))
            if line == "end_header":
                saw_end = True
                break
        if not saw_end or not fmt_ok:
            raise ValueError(f"{path}: malformed or non-binary-little-endian PLY header")
        if props == [("float", "x"), ("float", "y"), ("float", "z")]:
            need = 12 * n
            buf = f.read(need)
            if len(buf) != need:
                raise ValueError(f"{path}: truncated PLY vertices (expected {need} bytes, got {len(buf)})")
            return np.frombuffer(buf, dtype="<f4").reshape(n, 3).astype(np.float64), None
        if props != [("float", "x"), ("float", "y"), ("float", "z"), ("uchar", "red"), ("uchar", "green"),
                     ("uchar", "blue")]:
            raise ValueError(f"unsupported PLY vertex layout {props}")
        need = 15 * n
        buf = f.read(need)
        if len(buf) != need:
            raise ValueError(f"{path}: truncated PLY coloured vertices (expected {need} bytes, got {len(buf)})")
        a = np.frombuffer(buf, dtype=np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)]))
        return a["xyz"].astype(np.float64), a["rgb"].copy()


# Colour gate (twin scans with rendered colour only; fixed 2026-12-01 before the first evaluated run). The error
# of a vertex is the larger of |(R-G) - (R-G)gt| and |(B-G) - (B-G)gt| in sRGB levels against the rendered colour
# of the nearest visible ground-truth point: brightness-free, so a grey mesh of a coloured scene fails it, and a
# swapped or mis-scaled chroma fails it. COLOUR_MIN_SPREAD: below it the scene is too grey for the check to mean
# anything, and it is reported as inconclusive.
COLOUR_GATE = {"colour_chroma_err_median_levels": 12.0}
COLOUR_MIN_SPREAD = 10.0


def colour_metrics(vertices_world: np.ndarray, rgb: np.ndarray, gt, max_dist_mm: float = 5.0) -> dict:
    """Mesh vertex colours against the rendered colours of the nearest visible ground-truth points."""
    d, j = cKDTree(gt["visible_points"].astype(np.float64)).query(vertices_world)
    near = d * 1e3 <= max_dist_mm
    if not near.any():
        return {"colour_n": 0}
    est, ref = rgb[near].astype(np.float64), gt["visible_rgb"][j[near]].astype(np.float64)

    def chroma(c):
        return np.stack([c[:, 0] - c[:, 1], c[:, 2] - c[:, 1]], 1)

    e_chroma = np.abs(chroma(est) - chroma(ref)).max(axis=1)
    e_rgb = np.abs(est - ref).max(axis=1)
    return {"colour_n": int(near.sum()),
            "colour_chroma_err_median_levels": float(np.median(e_chroma)),
            "colour_chroma_err_p90_levels": float(np.percentile(e_chroma, 90)),
            "colour_rgb_err_median_levels": float(np.median(e_rgb)),
            "colour_gt_chroma_spread_levels": float(np.abs(chroma(ref)).max(axis=1).mean())}


def evaluate_dir(recon_dir, gt_path) -> dict:
    """Metrics of a recon directory (trajectory.tum, recon.json, points.ply) against a gt.npz."""
    import json
    from pathlib import Path
    d = Path(recon_dir)
    gt = dict(np.load(gt_path))
    t_ns, p, R = read_tum(d / "trajectory.tum")
    m = trajectory_metrics(t_ns, p, R, gt)
    rec = json.loads((d / "recon.json").read_text(encoding="utf-8"))
    if "t_d_s" in gt and "t_d_s" in rec:
        m["t_d_err_ms"] = 1e3 * abs(float(rec["t_d_s"]) - float(gt["t_d_s"]))
    if (d / "points.ply").is_file():
        R1, t1 = np.asarray(m["align"]["R"]), np.asarray(m["align"]["t"])
        pts = read_ply_vertices(d / "points.ply") @ R1.T + t1  # metric (SE3) alignment: scale errors count
        m.update(surface_metrics(pts, gt))
    if (d / "mesh.ply").is_file() and "visible_rgb" in gt:  # twin scan with colour ground truth
        try:
            V, rgb = read_ply_vertex_colours(d / "mesh.ply")
        except ValueError:  # a mesh layout without the colour properties (the Python reference writes none)
            V, rgb = np.empty((0, 3)), None
        if rgb is not None and len(V):
            R1, t1 = np.asarray(m["align"]["R"]), np.asarray(m["align"]["t"])
            m.update(colour_metrics(V @ R1.T + t1, rgb, gt))
            m["colour_source"] = (rec.get("dense") or {}).get("colour", {}).get("source")
    m.pop("align")
    g = gate(m)
    if "colour_chroma_err_median_levels" in m:  # extra check; the fixed gates above are untouched
        conclusive = m["colour_gt_chroma_spread_levels"] >= COLOUR_MIN_SPREAD
        for k, lim in COLOUR_GATE.items():
            g["checks"][k] = {"value": m[k], "limit": lim, "pass": bool(m[k] < lim) if conclusive else None}
        vals = [c["pass"] for c in g["checks"].values()]
        g["pass"], g["inconclusive"] = all(v is True for v in vals), any(v is None for v in vals)
    return {"metrics": m, "gate": g}


def gate(metrics: dict) -> dict:
    checks = {}
    for k, lim in GATES.items():
        v = metrics.get(k)
        if v is None:
            checks[k] = {"value": None, "limit": lim, "pass": None}
            continue
        ok = v > lim if k.startswith("fscore") else v < lim
        checks[k] = {"value": v, "limit": lim, "pass": bool(ok)}
    vals = [c["pass"] for c in checks.values()]
    return {"checks": checks, "pass": all(v is True for v in vals), "inconclusive": any(v is None for v in vals)}
