"""Bundle adjustment on a synthetic rolling-shutter capture (synth_scene): analytic Jacobians against finite
differences, and the visual-inertial BA recovering metric scale and camera-IMU offset where the loosely coupled
scale (visual positions, interpolated rows) is biased low by the unmodelled tremor (negative control)."""
import numpy as np
import pytest
from synth_scene import K, scene

from holoscan_core.scale import IntraFrameMotion, _Bilinear, estimate_scale
from holoscan_core.sfm import _Problem, bundle_adjust, linear_init, position_covariance, triangulate
from holoscan_core.tracks import Tracks
from holoscan_core.viba import _preintegrated, _VIProblem, vi_bundle_adjust


def _fd_check(prob, x, cols, steps, tol):
    r0 = prob.residuals(x)
    J = prob.jacobian(x, r0).tocsc()
    for j, h in zip(cols, steps):
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        fd = (prob.residuals(xp) - prob.residuals(xm)) / (2 * h)
        a = J[:, j].toarray().ravel()
        err = np.abs(fd - a).max() / max(np.abs(fd).max(), 1e-12)
        assert err < tol, (j, err)


@pytest.fixture(scope="module")
def synth():
    gyro, timing, tr, t_ns, fa, P_true, td = scene(seed=3)
    s_true = 2.0                                         # visual units = metres / s_true
    X, _ = triangulate(K, gyro, timing, tr, P_true - P_true[0], td)
    return gyro, timing, tr, t_ns, fa, (P_true - P_true[0]) / s_true, X / s_true, td, s_true


def test_visual_jacobian(synth):
    gyro, timing, tr, t_ns, fa, P, X, td, _ = synth
    rng = np.random.default_rng(0)
    for off in (None, lambda f, v, t: 1e-3 * np.c_[v / timing.height, np.sin(f), 0 * v]):
        prob = _Problem(K, gyro, timing, tr, float(np.linalg.norm(P[-1])), off, td)
        x = np.r_[P[1:].ravel(), X.ravel(), 1e-3 * rng.normal(size=3), td] + 1e-4 * rng.normal(size=prob.pt0 + 3 * prob.m + 4)
        nx = len(x)
        cols = list(rng.choice(prob.pt0, 5, replace=False)) + list(prob.pt0 + rng.choice(3 * prob.m, 5, replace=False))
        _fd_check(prob, x, cols, [1e-6] * 10, 1e-4)
        _fd_check(prob, x, range(nx - 4, nx), [1e-6, 1e-6, 1e-6, 1e-5], 2e-2)  # forward-differenced columns


def test_vi_jacobian(synth):
    gyro, timing, tr, t_ns, fa, P, X, td, s_true = synth
    n = len(P)
    anc_ns = (gyro.t0_ns + np.round(timing.anchors(gyro, td) * 1e9)).astype(np.int64)
    sc = estimate_scale(P, anc_ns, gyro, t_ns, fa, np.zeros(3), cov_p=1e-6)
    off = IntraFrameMotion(sc, timing, gyro, t_ns, fa, np.zeros(3), td)
    pre, dal, dbe = _preintegrated(gyro, timing, t_ns, fa, np.zeros(3), td)
    bil = _Bilinear(np.zeros((n, 3)), pre, np.zeros((n, 3, 3)), 0.2)
    vis = _Problem(K, gyro, timing, tr, float(np.linalg.norm(P[-1])), off, td)
    prob = _VIProblem(vis, bil, dal, dbe, td, 1e-3, 0.4, off)
    rng = np.random.default_rng(1)
    v = sc.v + 1e-3 * rng.normal(size=sc.v.shape)        # away from the linearisation point of the offsets
    x = prob.pack(np.r_[P[1:].ravel(), X.ravel(), np.zeros(3), td], sc.s * 1.01, v, sc.g_w, sc.b_a)
    cols = list(rng.choice(prob.pt0, 4, replace=False)) + [prob.nvis] + list(prob.nvis + 1 + rng.choice(3 * n + 6, 8))
    _fd_check(prob, x, cols, [1e-7] * 4 + [1e-6] + [1e-6] * 8, 1e-3)


def test_vi_ba_recovers_scale_and_offset(synth):
    gyro, timing, tr, t_ns, fa, P_vis_true, _, td, _ = synth
    P0, X0, _ = linear_init(K, gyro, timing, tr, 0.0)
    sfm = bundle_adjust(K, gyro, timing, tr, P0, X0, 0.0)
    anc_ns = (gyro.t0_ns + np.round(timing.anchors(gyro, sfm.t_d) * 1e9)).astype(np.int64)
    loose = estimate_scale(sfm.positions, anc_ns, gyro, t_ns, fa, sfm.b_g,
                           cov_p=position_covariance(K, gyro, timing, sfm))
    metric_true = P_vis_true * 2.0
    s_loose = loose.s * np.linalg.norm(sfm.positions[-1]) / np.linalg.norm(metric_true[-1])
    sv, sc, _ = vi_bundle_adjust(K, gyro, timing, sfm, loose, t_ns, fa)
    s_vi = sc.s * np.linalg.norm(sv.positions[-1]) / np.linalg.norm(metric_true[-1])
    assert abs(s_vi - 1) < max(3 * sc.sigma_s / sc.s, 0.01), (s_vi, sc.sigma_s / sc.s)
    assert abs(sv.t_d - td) < 0.5e-3, sv.t_d
    ate = np.sqrt(np.mean(np.sum((sc.s * sv.positions - metric_true) ** 2, 1)))
    assert ate < 2e-3, ate
    assert s_loose < 0.95, s_loose                       # negative control: interpolated rows bias it low


def test_ba_rejects_sliding_tracks(synth):
    """Tracks that drift across the image like features on occluding contours (4 px/s on 10 % of the tracks)
    bend the gyro bias when kept (negative control); the track-level rejection drops exactly those tracks, and
    the solution matches the clean one."""
    gyro, timing, tr, *_ = synth
    rng = np.random.default_rng(7)
    sl = rng.choice(tr.n_tracks, 15, replace=False)
    uv, t = tr.uv.copy(), timing.t_sensor_ns[tr.frame] * 1e-9
    moved = np.isin(tr.track, sl)
    for k in sl:
        s = tr.track == k
        uv[s, 0] += 4.0 * (t[s] - t[s].mean())
    trs = Tracks(tr.frame, tr.track, uv, tr.n_tracks)
    P0, X0, _ = linear_init(K, gyro, timing, trs, 0.0)
    kept = bundle_adjust(K, gyro, timing, trs, P0, X0, 0.0, reject_k=())
    rej = bundle_adjust(K, gyro, timing, trs, P0, X0, 0.0)
    assert np.linalg.norm(kept.b_g) > 5e-4, kept.b_g      # true bias is 0
    assert np.linalg.norm(rej.b_g) < 2e-4, rej.b_g
    assert rej.tracks.n_tracks == tr.n_tracks - len(sl), rej.info
    key = lambda f, u: set(zip(f.tolist(), np.round(u, 6).ravel().tolist()[::2]))   # (frame, u) of observations
    assert not key(rej.tracks.frame, rej.tracks.uv) & key(tr.frame[moved], uv[moved])
