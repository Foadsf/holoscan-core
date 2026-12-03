"""Phase 3 on the sim3d twin with oracle geometry: render an interleaved scan (lit frames carry sim3d's body_torch),
then recover surface normals from the flash alone with the true poses and surface, and compare with the true normals.
Twin evidence only, never a phone measurement.

    PYTHONPATH=<sim3d/src>:python python docs/studies/flash/scripts/twin_oracle.py --out docs/studies/flash/twin
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from holoscan_core.flash_ps import Camera, LitView, linearise, observe, solve_normals, summary, tum_pose_fn
from holoscan_core.twin_app import FLASH_TWIN_OFFSET_M, render_scan, scan_params


def surface_samples(V: np.ndarray, F: np.ndarray, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(fn, axis=1)
    f = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    X = (1 - s)[:, None] * a[f] + (s * (1 - r2))[:, None] * b[f] + (s * r2)[:, None] * c[f]
    return X, fn[f] / np.maximum(np.linalg.norm(fn[f], axis=1, keepdims=True), 1e-15)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--duration-ms", type=int, default=6000)
    ap.add_argument("--period", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--points", type=int, default=20000)
    ap.add_argument("--dump", action="store_true", help="also save the observations (oracle_obs.npz)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = scan_params({"flash": "interleave", "flash_period": a.period, "width": a.width, "height": a.height,
                     "duration_ms": a.duration_ms, "seed": a.seed, "camera": "0"})
    t0 = time.time()
    cam_s, frames, _imu, traj, mesh = render_scan(p)
    t_render = time.time() - t0
    h, w = cam_s.height, cam_s.width
    row_dt = p["rolling_shutter_s"] / (h - 1)
    ts = np.arange(frames[0][0] - 0.05, frames[-1][0] + p["rolling_shutter_s"] + 0.05, 0.001)
    Rs, Cs = zip(*(traj.camera_pose(float(t), cam_s, None) for t in ts))
    pose = tum_pose_fn(ts, np.array(Cs), np.array(Rs))
    cam = Camera(cam_s.fx, cam_s.fy, cam_s.cx - 0.5, cam_s.cy - 0.5, w, h)
    imgs = [linearise(fr[1], "srgb") for fr in frames]
    lit = [i % a.period == 0 for i in range(len(frames))]
    views = []
    for i in range(1, len(frames) - 1):
        if lit[i] and not lit[i - 1] and not lit[i + 1]:
            views.append(LitView(imgs[i], frames[i][0], [(imgs[i - 1], frames[i - 1][0], 0.5),
                                                         (imgs[i + 1], frames[i + 1][0], 0.5)]))
    rng = np.random.default_rng(1)
    X, Nt = surface_samples(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int), a.points, rng)
    res = {"sim3d_twin": True, "params": {k: p[k] for k in ("width", "height", "fps", "duration_s", "seed",
                                                            "flash_period", "exposure_s")},
           "render_s": round(t_render, 1), "lit_views": len(views), "geometry": "oracle (true poses and surface)"}
    off = np.array(FLASH_TWIN_OFFSET_M)
    for name, kw in (("flash_normals", {}), ("no_ambient_negative", {"ambient": False})):
        S, L, W = observe(X, Nt, cam, pose, row_dt, views, off, lambda th: np.ones_like(th), led_offset_world=True,
                          **kw)
        if name == "flash_normals" and a.dump:
            np.savez_compressed(out / "oracle_obs.npz", S=S, L=L, W=W, X=X, Nt=Nt)
        n_ps, rho, cond, used = solve_normals(S, L, W)
        res[name] = {f"max_cond_{c}": summary(n_ps, Nt, cond, used, c) for c in (10.0, 50.0, 1e9)}
    # a second negative control: light directions from the wrong lit frame (shifted by one) must not fit
    S, L, W = observe(X, Nt, cam, pose, row_dt, views, off, lambda th: np.ones_like(th), led_offset_world=True)
    n_ps, rho, cond, used = solve_normals(S, np.roll(L, 1, axis=1), W * np.roll(W, 1, axis=1))
    res["shuffled_lights_negative"] = {"max_cond_50.0": summary(n_ps, Nt, cond, used, 50.0)}
    (out / "oracle.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
