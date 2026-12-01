"""Support-plane study prototype on synthetic scenes (known geometry; not phone measurements)."""
import numpy as np
import pytest

from holoscan_core import support_plane as sp


def _tris(P, s=1e-4):
    """One tiny triangle per point (centroid = the point): turns point sets into meshes for the face tools."""
    P = np.asarray(P, float)
    off = np.array([[s, 0, 0], [-s / 2, s, 0], [-s / 2, -s, 0]])
    V = (P[:, None, :] + off[None]).reshape(-1, 3)
    return V, np.arange(len(V)).reshape(-1, 3)


def _scene(rng, table_sigma=0.002, n_table=20000, wall=True):
    """Table z = -0.4 (noisy), box 0.10 x 0.06 x 0.08 m on it, a big vertical wall at x = 0.5 (larger than the
    table, so plain RANSAC prefers it), cameras above at z = 0."""
    xy = rng.uniform(-0.25, 0.25, (n_table, 2))
    table = np.c_[xy, -0.4 + rng.normal(0, table_sigma, n_table)]
    out = (np.abs(xy[:, 0]) > 0.05) | (np.abs(xy[:, 1]) > 0.03)
    table = table[out]
    m = 4000
    u = rng.uniform(-1, 1, (m, 2))
    box = np.concatenate([np.c_[0.05 * np.sign(u[:, 0]), 0.03 * u[:, 1], -0.4 + 0.04 * (1 + u[:, 0])],
                          np.c_[0.05 * u[:, 0], 0.03 * np.sign(u[:, 1]), -0.4 + 0.04 * (1 + u[:, 1])],
                          np.c_[0.05 * u[:, 0], 0.03 * u[:, 1], np.full(m, -0.32)]])
    parts = {"table": table, "box": box}
    if wall:
        yz = rng.uniform(0, 1, (3 * n_table, 2))
        parts["wall"] = np.c_[np.full(len(yz), 0.5) + rng.normal(0, 0.002, len(yz)), -0.6 + 1.2 * yz[:, 0],
                              -0.9 + 0.9 * yz[:, 1]]
    return parts


def test_gravity_plane_finds_table_where_ransac_takes_the_wall():
    rng = np.random.default_rng(1)
    s = _scene(rng)
    P = np.concatenate(list(s.values()))
    focus = np.array([0.0, 0.0, -0.36])
    g = sp.gravity_plane(P, focus=focus)
    assert g.tilt_deg < 0.5
    assert abs(g.d - 0.4) < 0.001                       # n ~ +z, so d ~ 0.4 for z = -0.4
    assert g.rms_m < 0.003
    assert g.distance(focus[None])[0] > 0               # normal points to the object side
    r = sp.ransac_plane(P, 0.004, iters=300, toward=focus)
    assert r.tilt_deg > 80                              # the baseline picks the wall: why the prior matters


def test_gravity_plane_follows_a_tilted_support_within_the_prior():
    rng = np.random.default_rng(2)
    s = _scene(rng, wall=False)
    P = np.concatenate(list(s.values()))
    for deg in (3.0, 8.0):
        a = np.radians(deg)
        Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        c = np.array([0, 0, -0.4])
        Q = (P - c) @ Rx.T + c
        g = sp.gravity_plane(Q, focus=c + Rx @ np.array([0, 0, 0.04]), thresh=0.004)
        assert abs(g.tilt_deg - deg) < 0.3, (deg, g.tilt_deg)


def test_crop_keeps_parts_thicker_than_tol_and_drops_thinner():
    rng = np.random.default_rng(3)
    xy = rng.uniform(-0.1, 0.1, (5000, 2))
    table = np.c_[xy, rng.normal(0, 0.001, len(xy))]
    plate3 = np.c_[rng.uniform(0.15, 0.2, (500, 2)), np.full(500, 0.003)]     # 3 mm thin part
    plate10 = np.c_[rng.uniform(0.25, 0.3, (500, 2)), np.full(500, 0.010)]    # 10 mm part
    below = np.c_[rng.uniform(-0.1, 0.1, (300, 2)), np.full(300, -0.2)]       # chair seat under the table
    P = np.concatenate([table, plate3, plate10, below])
    V, F = _tris(P)
    pl = sp.Plane(np.array([0, 0, 1.0]), 0.0)
    keep = sp.crop_faces(V, F, pl, tol=0.006)
    n1, n2, n3 = len(table), len(plate3), len(plate10)
    assert keep[:n1].mean() < 0.001
    assert not keep[n1:n1 + n2].any()                   # failure mode: thinner than tol -> gone
    assert keep[n1 + n2:n1 + n2 + n3].all()
    assert not keep[n1 + n2 + n3:].any()                # below the support -> gone


def test_two_band_crop_keeps_low_edge_under_footprint_and_drops_table_bumps():
    rng = np.random.default_rng(4)
    s = _scene(rng, table_sigma=0.006, wall=False)      # phone-like table noise (sigma ~6 mm)
    rim = np.c_[rng.uniform(-0.05, 0.05, 400), np.full(400, -0.03), np.full(400, -0.4 + 0.009)]  # base rim at 9 mm
    P = np.concatenate([s["table"], s["box"], rim])
    V, F = _tris(P)
    pl = sp.Plane(np.array([0, 0, 1.0]), 0.4)
    focus = np.array([0.0, 0.0, -0.36])
    nt, nb = len(s["table"]), len(s["box"])
    plain = sp.crop_faces(V, F, pl, 0.006)
    two = sp.two_band_crop(V, F, pl, focus, tol_in=0.006, tol_out=0.025)
    assert plain[:nt].mean() > 0.10                     # plain crop: the noisy table's upper tail survives
    assert two[:nt].mean() < 0.02                       # two-band: it goes (footprint ring excepted)
    assert two[nt + nb:].all()                          # the rim at 9 mm, inside the footprint, stays
    assert two[nt:nt + nb][P[nt:nt + nb, 2] > -0.4 + 0.006].all()


def test_isolate_drops_far_cluster():
    rng = np.random.default_rng(5)
    obj = rng.normal([0, 0, 0.05], 0.02, (2000, 3))
    chair = rng.normal([0.6, 0.2, 0.05], 0.03, (2000, 3))
    V, F = _tris(np.concatenate([obj, chair]))
    keep = sp.isolate(V, F, np.ones(len(F), bool), focus=np.array([0, 0, 0.05]))
    assert keep[:2000].mean() > 0.99 and not keep[2000:].any()


def test_mask_depth_drops_the_plane_and_keeps_the_object():
    h, w, f = 60, 80, 70.0
    K = (f, f, w / 2, h / 2)
    # camera at z = 0.5 looking straight down (camera z = world -z), global shutter
    R = np.tile(np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]]), (h, 1, 1))
    C = np.tile([0.0, 0.0, 0.5], (h, 1))
    depth = np.full((h, w), 0.5)                        # the table at z = 0
    depth[20:40, 30:50] = 0.45                          # a 5 cm block
    depth[0, 0] = 0.0                                   # invalid sample stays invalid
    pl = sp.Plane(np.array([0, 0, 1.0]), 0.0)
    n = sp.mask_depth(depth, K, R, C, pl, tol=0.006)
    assert n == h * w - 400 - 1
    assert (depth[20:40, 30:50] == 0.45).all()
    assert (depth[:20] == 0).all() and (depth[40:] == 0).all()


def test_mask_depth_two_band_spares_low_samples_under_the_footprint():
    h, w, f = 60, 80, 70.0
    K = (f, f, w / 2, h / 2)
    R = np.tile(np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]]), (h, 1, 1))
    C = np.tile([0.0, 0.0, 0.5], (h, 1))
    depth = np.full((h, w), 0.5)
    depth[20:40, 30:50] = 0.45                          # 5 cm block under the camera
    depth[20:40, 50:52] = 0.49                          # 1 cm rim beside it (inside the grown footprint)
    depth[5:10, 5:10] = 0.485                           # 1.5 cm table bump far from the block
    pl = sp.Plane(np.array([0, 0, 1.0]), 0.0)
    v, u = np.mgrid[20:40, 30:50]
    X = np.c_[(u.ravel() - w / 2) / f * 0.45, -(v.ravel() - h / 2) / f * 0.45, np.full(u.size, 0.05)]
    fp = sp.Footprint(X, pl, focus=np.array([0, 0, 0.05]), grow=0.03)
    sp.mask_depth(depth, K, R, C, pl, 0.006, footprint=fp, tol_out=0.025)
    assert (depth[20:40, 30:52] > 0).all()              # block and rim survive
    assert (depth[5:10, 5:10] == 0).all()               # the far bump goes with the table
    d2 = np.full((h, w), 0.5); d2[5:10, 5:10] = 0.485
    sp.mask_depth(d2, K, R, C, pl, 0.006)               # uniform 6 mm: the bump would survive
    assert (d2[5:10, 5:10] > 0).all()


def test_underside_cap_lies_on_plane_and_faces_down():
    rng = np.random.default_rng(6)
    ring = rng.uniform(0, 2 * np.pi, 3000)
    P = np.c_[0.03 * np.cos(ring), 0.03 * np.sin(ring), rng.uniform(0.001, 0.015, 3000)]  # a cup's lower wall
    V, F = _tris(P)
    pl = sp.Plane(np.array([0, 0, 1.0]), 0.0)
    Vc, Fc = sp.underside_cap(V, F, pl, cell=0.002)
    assert len(Fc) > 0
    assert np.abs(Vc[:, 2]).max() < 1e-9
    tri = Vc[Fc]
    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    assert (nz < 0).all()
    area = 0.5 * np.abs(nz).sum()
    assert area == pytest.approx(np.pi * 0.03 ** 2, rel=0.25)  # the hole inside the ring is filled


def test_focus_point_is_where_axes_converge():
    target = np.array([0.1, -0.2, -0.4])
    rng = np.random.default_rng(7)
    p = rng.uniform(-0.2, 0.2, (30, 3)) + [0, 0, 0.0]
    R = []
    for c in p:
        z = (target - c) / np.linalg.norm(target - c)
        x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x)
        R.append(np.stack([x, np.cross(z, x), z], 1))
    assert np.allclose(sp.focus_point(p, np.array(R)), target, atol=1e-9)


def test_ply_roundtrip(tmp_path):
    V = np.random.default_rng(8).normal(size=(10, 3))
    F = np.array([[0, 1, 2], [3, 4, 5], [7, 8, 9]])
    sp.write_ply(tmp_path / "m.ply", V, F)
    V2, F2 = sp.read_ply(tmp_path / "m.ply")
    assert np.allclose(V2, V.astype(np.float32)) and (F2 == F).all()
    Vc, Fc = sp.compact(V2, F2[[0, 2]])
    assert len(Vc) == 6 and Fc.max() == 5
