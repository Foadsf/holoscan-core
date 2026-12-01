"""Study renders: orthographic shaded views of a mesh with per-face colour classes."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

COL = {0: (0.75, 0.75, 0.75), 1: (0.85, 0.25, 0.2), 2: (0.25, 0.45, 0.9), 3: (0.95, 0.7, 0.1)}


def view_R(az_deg, el_deg):
    """World->view rotation: camera looks along -z_view, elevation above the horizon, azimuth about world z."""
    a, e = np.radians(az_deg), np.radians(el_deg)
    fwd = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # viewing direction
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return np.stack([right, up, -fwd])


def draw(ax, V, F, cls, centre, half, az, el, title, max_faces=400000, poly=None):
    R = view_R(az, el)
    q = (V - centre) @ R.T
    tri = q[F]
    c = tri.mean(1)
    ok = (np.abs(c[:, 0]) < half) & (np.abs(c[:, 1]) < half)
    idx = np.flatnonzero(ok)
    if len(idx) > max_faces:
        idx = np.random.default_rng(0).choice(idx, max_faces, replace=False)
    t = tri[idx]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.3, 0.4, 1.0]); light /= np.linalg.norm(light)
    shade = np.clip(np.abs(n @ light), 0.15, 1)[:, None]
    base = np.array([COL[k] for k in cls[idx]])
    fc = np.clip(base * (0.35 + 0.65 * shade), 0, 1)
    order = np.argsort(t[:, :, 2].mean(1))  # far first (larger z_view = nearer camera)
    ax.add_collection(PolyCollection(t[order][:, :, :2], facecolors=fc[order], edgecolors="none", antialiased=False))
    if poly is not None:
        P3 = np.c_[poly, np.full(len(poly), centre[2])]
        pq = (P3 - centre) @ R.T
        ax.plot(np.r_[pq[:, 0], pq[:1, 0]], np.r_[pq[:, 1], pq[:1, 1]], "g-", lw=1.2)
    ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect("equal")
    ax.set_facecolor("white"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)


def panel(out, V, F, cls, centre, half, title, views=((0, 90), (-60, 35), (30, 10)), poly=None, suptitle=""):
    fig, axs = plt.subplots(1, len(views), figsize=(6 * len(views), 6))
    for ax, (az, el) in zip(np.atleast_1d(axs), views):
        draw(ax, V, F, cls, centre, half, az, el, f"{title}  az {az} el {el}", poly=poly if el == 90 else None)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)
