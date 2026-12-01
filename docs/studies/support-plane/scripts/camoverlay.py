"""Overlay per-face classes (kept/plane/clutter) on the scan's own undistorted frames.
usage: camoverlay.py mesh.ply recon_dir capture.mcap out.png tol picks [keep_npy]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from holoscan_core import support_plane as sp
from holoscan_core.capture import load_capture
from holoscan_core.evaluate import read_tum

mesh, rdir, mcap, out, tol = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5])
picks = [float(x) for x in sys.argv[6].split(",")]
V, F = sp.read_ply(mesh)
rec = json.loads((rdir / "recon.json").read_text())
K = rec["intrinsics"]
Km = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]])
dist = np.array(K["dist_opencv_k1k2p1p2k3"])
_, p, R = read_tum(rdir / "trajectory.tum")
focus = sp.focus_point(p, R)
pl = sp.gravity_plane(V[np.unique(F.ravel())], focus=focus)
keep = sp.two_band_crop(V, F, pl, focus, tol_in=tol) if "twoband" in out else sp.crop_faces(V, F, pl, tol)
iso = sp.isolate(V, F, keep, focus)
cls = np.zeros(len(F), int); cls[~keep] = 1; cls[keep & ~iso] = 2; cls[~keep & sp.footprint_mask(V, F, pl, focus)] = 3
col = np.array([[0.1, 0.9, 0.2, 0.55], [0.95, 0.15, 0.1, 0.55], [0.2, 0.4, 1.0, 0.55], [1.0, 0.85, 0.0, 0.8]])
cap = load_capture(mcap, camera_id=rec["camera_id"])
fig, axs = plt.subplots(1, len(picks), figsize=(7 * len(picks), 4.6))
for ax, pk in zip(np.atleast_1d(axs), picks):
    k = int(pk * (len(p) - 1))
    img = cap.frames[k].image
    und = cv2.undistort(img, Km, dist)
    c = (V[F].reshape(-1, 3) - p[k]) @ R[k]
    c = c.reshape(-1, 3, 3)
    z = c[:, :, 2]
    ok = (z > 0.05).all(1)
    u = K["fx"] * c[:, :, 0] / z + K["cx"]; w = K["fy"] * c[:, :, 1] / z + K["cy"]
    H, W = img.shape[:2]
    ok &= (u > -20).all(1) & (u < W + 20).all(1) & (w > -20).all(1) & (w < H + 20).all(1)
    idx = np.flatnonzero(ok); idx = idx[np.argsort(-z[idx].mean(1))]
    ax.imshow(und, cmap="gray")
    ax.add_collection(PolyCollection(np.stack([u[idx], w[idx]], -1), facecolors=col[cls[idx]], edgecolors="none",
                                     antialiased=False))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); ax.set_title(f"frame {k}: green kept, red table, yellow removed under footprint, blue clutter", fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=70)
print("plane", pl.to_json())
