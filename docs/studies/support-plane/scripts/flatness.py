"""How flat is the reconstructed table? Plane fits vs radius around the focus, and a quadratic fit."""
import sys
from pathlib import Path

import numpy as np

from holoscan_core import support_plane as sp
from holoscan_core.evaluate import read_tum

mesh, rdir = sys.argv[1], Path(sys.argv[2])
V, F = sp.read_ply(mesh)
_, p, R = read_tum(rdir / "trajectory.tum")
focus = sp.focus_point(p, R)
P = V[np.unique(F.ravel())]
pl = sp.gravity_plane(P, focus=focus)
h = pl.distance(P)
r = np.hypot(P[:, 0] - focus[0], P[:, 1] - focus[1])
band = np.abs(h) < 0.025
print(f"local plane: tilt {pl.tilt_deg:.2f} deg, rms {pl.rms_m*1e3:.2f} mm, d {pl.d:.4f}")
for rmax in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
    m = band & (r < rmax)
    T = P[m]
    for _ in range(3):
        n, d = sp.fit_plane_lsq(T)
        res = T @ n + d
        T = T[np.abs(res - np.median(res)) < 3 * 1.4826 * np.median(np.abs(res - np.median(res)))]
    n, d = sp.fit_plane_lsq(T)
    res = P[m] @ n + d
    mad = 1.4826 * np.median(np.abs(res))
    print(f"r<{rmax:.2f}: n_pts {m.sum():6d} tilt {np.degrees(np.arccos(abs(n[2]))):.2f} deg  MAD-sigma {mad*1e3:.2f} mm"
          f"  rms {np.sqrt(np.mean(res**2))*1e3:.2f} mm  p95|res| {np.percentile(np.abs(res),95)*1e3:.1f} mm")
# ring medians of height above the local plane
for a, b in [(0, .05), (.05, .1), (.1, .15), (.15, .2), (.2, .25), (.25, .3), (.3, .4)]:
    m = band & (r >= a) & (r < b)
    if m.sum():
        print(f"ring {a:.2f}-{b:.2f}: n {m.sum():6d} median h {np.median(h[m])*1e3:6.2f} mm  p10 {np.percentile(h[m],10)*1e3:6.2f}  p90 {np.percentile(h[m],90)*1e3:6.2f}")
# quadratic surface z = f(x, y) on the band within 0.3
m = band & (r < 0.3)
x, y, z = (P[m] - focus).T
A = np.c_[np.ones_like(x), x, y, x * x, x * y, y * y]
c, *_ = np.linalg.lstsq(A, z, rcond=None)
res = z - A @ c
A1 = A[:, :3]; c1, *_ = np.linalg.lstsq(A1, z, rcond=None); res1 = z - A1 @ c1
print(f"r<0.3 LSQ plane rms {np.sqrt(np.mean(res1**2))*1e3:.2f} mm, quadratic rms {np.sqrt(np.mean(res**2))*1e3:.2f} mm, "
      f"curvature terms (1/m) xx {2*c[3]:.3f} xy {c[4]:.3f} yy {2*c[5]:.3f}")
