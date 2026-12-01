"""Removal strategies x tolerance on an annotated recon; metrics table (markdown)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from holoscan_core import support_plane as sp
from holoscan_core.evaluate import read_tum

mesh, rdir, ann_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
V, F = sp.read_ply(mesh)
ann = json.loads(ann_path.read_text())
poly, cxy, rad = np.array(ann["footprint_xy"]), np.array(ann["centre_xy"]), ann["table_radius"]
_, p, R = read_tum(rdir / "trajectory.tum")
focus = sp.focus_point(p, R)
P = V[np.unique(F.ravel())]
pl = sp.gravity_plane(P, focus=focus)
print(f"plane tilt {pl.tilt_deg:.2f} rms {pl.rms_m*1e3:.2f} mm")
c = V[F].mean(1)
h = pl.distance(c)
inside = sp.point_in_polygon(c[:, :2], poly)
# height distribution of annotated table faces (outside footprint, near, |h| < 25 mm)
near = np.hypot(c[:, 0] - cxy[0], c[:, 1] - cxy[1]) < rad
tb = ~inside & near & (np.abs(h) < 0.025)
q = np.percentile(h[tb], [5, 10, 25, 50, 75, 90, 95, 99]) * 1e3
print("table-face height percentiles (5,10,25,50,75,90,95,99) mm:", q.round(1))
ob = inside & (h > 0)
print("object faces (inside, h>0):", ob.sum(), " share with h<5/10/15/20 mm:",
      [round(float((h[ob] < t).mean()), 4) for t in (0.005, 0.01, 0.015, 0.02)])

rows = []
for strat in ("crop", "crop+isolate", "two-band+isolate"):
    for tol in (0.004, 0.006, 0.008, 0.010, 0.015, 0.020):
        t0 = time.perf_counter()
        if strat == "two-band+isolate":
            keep = sp.two_band_crop(V, F, pl, focus, tol_in=tol)
        else:
            keep = sp.crop_faces(V, F, pl, tol)
        if "isolate" in strat:
            keep = sp.isolate(V, F, keep, focus)
        dt = time.perf_counter() - t0
        m = sp.evaluate_removal(V, F, keep, pl, poly, rad, cxy, table_band=0.025)
        rows.append((strat, tol, m, dt))
print("| strategy | tol mm | table removed | object faces removed (upper bound) | clutter removed | faces kept | host ms |")
print("|---|---|---|---|---|---|---|")
for s, t, m, dt in rows:
    print(f"| {s} | {t*1e3:.0f} | {m['table_removed_frac']*100:.1f} % | {m['object_removed']} / {m['object_faces']} "
          f"({m['object_removed_frac']*100:.2f} %) | {m['clutter_removed_frac']*100:.1f} % | {m['kept_faces']} | {dt*1e3:.0f} |")
