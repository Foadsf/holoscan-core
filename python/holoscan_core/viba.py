"""Tightly coupled visual-inertial bundle adjustment.

The metric scale lives in the high-frequency part of the trajectory (hand tremor, 5-15 Hz), which 30 Hz frame
anchors sample at about 3 points per period. A visual-only BA has to model rolling-shutter rows between anchors
by interpolation, which cannot follow the tremor, so it inflates the anchors' high-frequency motion; a loosely
coupled scale fit on those positions comes out low (10-30 % on the twin, worse the better BA converges).

Here pixel rows and preintegrated accelerometer rows share the camera centres: unknowns are the anchor positions
(visual units), points, gyro bias b_g, camera-IMU offset t_d, scale s, velocities, gravity and accelerometer
bias, solved by one Levenberg-Marquardt problem with the points eliminated (Schur complement). A row's camera
centre is its frame anchor plus the accelerometer-integrated displacement within the frame, which is exact in
the scale and the interval's start velocity; its dependence on gravity, accelerometer bias and t_d, and the
t_d-derivative of the preintegrated terms, are refreshed between outer iterations (micrometre-level within a
readout). Weak priors bound b_g and t_d (sfm.PRIOR_*). Inertial rows are whitened with the accelerometer noise density measured from the stream and then
expressed in pixels (times the visual RMS), so both groups carry their own noise level."""
from __future__ import annotations

import dataclasses

import numpy as np
import scipy.sparse as sp

from .imu import preintegrate
from .scale import IntraFrameMotion, ScaleResult, _Bilinear, accel_noise_density
from .sfm import SfmResult, _lm, _Problem, _robust, _Schur
from .tracks import Tracks


class _VIProblem:
    """x = [P[1:] (3(n-1)), X (3m), b_g (3), t_d, s, v (3n), g (3), b_a (3)]; residuals = visual pixel rows +
    gauge row (`sfm._Problem`), then the inertial rows of `scale._Bilinear` with q bound to the anchors."""

    def __init__(self, vis: _Problem, bil: _Bilinear, dalpha, dbeta, td_ref: float, sig_acc: float, w_in: float,
                 intra: IntraFrameMotion):
        self.vis, self.bil = vis, bil
        # In-frame offset of each observation, live in s and v: (D0 + (t - t_f)(v_k - v0_k)) / s, exact in v (the
        # displacement is linear in the interval's start velocity); g, b_a and t_d enter through D0 only.
        tr, tm = vis.tr, vis.timing
        t = tm.row_times(vis.gyro, tr.frame, tr.uv[:, 1], td_ref)
        tf = tm.anchors(vis.gyro, td_ref)[tr.frame]
        self.kk = np.where(t >= tf, tr.frame, np.maximum(tr.frame - 1, 0))
        self.dtr = t - tf
        self.D0 = intra.metric(tr.frame, tr.uv[:, 1], td_ref)
        self.v0 = np.asarray(intra.v, dtype=np.float64).copy()
        n = self.n = vis.n
        self.m, self.pt0, self.nobs = vis.m, vis.pt0, vis.nobs
        self.nvis = 3 * (n - 1) + 3 * vis.m + 4
        self.nx = self.nvis + 7 + 3 * n
        self.alpha0, self.beta0 = bil.alpha.copy(), bil.beta.copy()
        self.dalpha, self.dbeta, self.td_ref = dalpha, dbeta, td_ref
        self.sig_acc, self.w_in = sig_acc, w_in
        cm = np.full(bil.nz, -1)                   # _Bilinear column -> x column (q_0 is the gauge origin)
        cm[0] = self.nvis
        cm[bil.iq + 3:bil.iv] = np.arange(3 * (n - 1))
        cm[bil.iv:bil.ig] = self.nvis + 1 + np.arange(3 * n)
        cm[bil.ig:bil.ig + 6] = self.nvis + 1 + 3 * n + np.arange(6)
        self.cm = cm

    def pack(self, x_vis, s, v, g, ba):
        return np.r_[x_vis, s, np.ravel(v), g, ba]

    def split_in(self, x):
        n, o = self.n, self.nvis
        return (float(x[o]), x[o + 1:o + 1 + 3 * n].reshape(n, 3), x[o + 1 + 3 * n:o + 4 + 3 * n],
                x[o + 4 + 3 * n:o + 7 + 3 * n])

    def inertial(self, x, jac: bool):
        d = x[self.nvis - 1] - self.td_ref
        self.bil.alpha = self.alpha0 + d * self.dalpha
        self.bil.beta = self.beta0 + d * self.dbeta
        s, v, g, ba = self.split_in(x)
        z = np.r_[s, np.zeros(3), x[:3 * (self.n - 1)], v.ravel(), g, ba]
        r, J = self.bil.linearise(z, self.sig_acc, jac)
        return self.w_in * r[self.bil.m_vis:], J

    def _set_offsets(self, x):
        s, v = self.split_in(x)[:2]
        self.vis.off = (self.D0 + self.dtr[:, None] * (v - self.v0)[self.kk]) / s
        return s

    def residuals(self, x):
        self._set_offsets(x)
        return np.r_[self.vis.residuals(x[:self.nvis]), self.inertial(x, False)[0]]

    def jacobian(self, x, r0):
        nv = self.vis.nres
        s = self._set_offsets(x)
        Jv = self.vis.jacobian(x[:self.nvis], r0[:nv])
        # pixel rows through the offsets: d uv / d p = -JX, d p / d s = -off / s, d p / d v_k = (t - t_f) / s
        JX, nobs = self.vis.JX, self.nobs
        rr = np.broadcast_to((2 * np.arange(nobs))[:, None] + np.arange(2), (nobs, 2))
        ds = np.einsum("nac,nc->na", JX, self.vis.off) / s
        dv = -JX * (self.dtr / s)[:, None, None]
        rows = [rr.ravel(), np.broadcast_to(rr[:, :, None], dv.shape).ravel()]
        cols = [np.full(2 * nobs, self.nvis),
                np.broadcast_to((self.nvis + 1 + 3 * self.kk)[:, None, None] + np.arange(3), dv.shape).ravel()]
        vals = [ds.ravel(), dv.ravel()]
        Jo = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nv, self.nx))
        Jb = self.inertial(x, True)[1][self.bil.m_vis:].tocoo()
        keep = self.cm[Jb.col] >= 0
        rows, cols, vals = [Jb.row[keep]], [self.cm[Jb.col[keep]]], [self.w_in * Jb.data[keep]]
        dt = self.bil.dt
        spos, svel = self.sig_acc * dt ** 1.5 / np.sqrt(3.0), self.sig_acc * np.sqrt(dt)
        tdc = np.c_[-self.dalpha / spos[:, None], -self.dbeta / svel[:, None]].ravel()  # anchors move with t_d
        rows.append(np.arange(len(tdc)))
        cols.append(np.full(len(tdc), self.nvis - 1))
        vals.append(self.w_in * tdc)
        Ji = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(Jb.shape[0], self.nx))
        return sp.vstack([sp.hstack([Jv, sp.csr_matrix((nv, self.nx - self.nvis))]) + Jo, Ji]).tocsr()


def _preintegrated(gyro, timing, t_acc_ns, acc_c, b_g, t_d, h=1e-4):
    def at(td):
        a = (gyro.t0_ns + np.round(timing.anchors(gyro, td) * 1e9)).astype(np.int64)
        return a, [preintegrate(gyro, t_acc_ns, acc_c, int(a[i]), int(a[i + 1]), b_g) for i in range(len(a) - 1)]
    a0, pre = at(t_d)
    a1, pre_h = at(t_d + h)
    dh = (a1 - a0).mean() * 1e-9
    dal = (np.array([p[1] for p in pre_h]) - np.array([p[1] for p in pre])) / dh
    dbe = (np.array([p[2] for p in pre_h]) - np.array([p[2] for p in pre])) / dh
    return pre, dal, dbe


def vi_bundle_adjust(K, gyro, timing, sfm: SfmResult, sc: ScaleResult, t_acc_ns, acc_c, sig_acc: float | None = None,
                     outer: int = 3, max_iter: int = 40, huber_px: float = 1.5, outlier_px: float = 4.0,
                     sigma_ba: float = 0.2, log=None):
    """Refine a visual BA (`sfm`) and a loosely coupled scale (`sc`) jointly. Returns the refined SfmResult,
    ScaleResult (sigma_s from the posterior), the final IntraFrameMotion and a per-iteration log."""
    if sig_acc is None:
        sig_acc = accel_noise_density(t_acc_ns, acc_c)
        if not np.isfinite(sig_acc) or sig_acc <= 0:
            sig_acc = 0.01
    P, X, bg, td, tr = sfm.positions, sfm.points, sfm.b_g, sfm.t_d, sfm.tracks
    s, v, g, ba = sc.s, sc.v, sc.g_w, sc.b_a
    n, rms = len(P), sfm.rms_px
    hist = []
    for it in range(outer):
        cur = dataclasses.replace(sc, s=s, v=v, g_w=g, b_a=ba)
        off = IntraFrameMotion(cur, timing, gyro, t_acc_ns, acc_c, bg, td)
        pre, dal, dbe = _preintegrated(gyro, timing, t_acc_ns, acc_c, bg, td)
        bil = _Bilinear(np.zeros((n, 3)), pre, np.zeros((n, 3, 3)), sigma_ba)
        vis = _Problem(K, gyro, timing, tr, float(np.linalg.norm(P[-1])), off, td)
        prob = _VIProblem(vis, bil, dal, dbe, td, sig_acc, rms, off)
        x = prob.pack(np.r_[P[1:].ravel(), X.ravel(), bg, td], s, v, g, ba)
        x, lm = _lm(prob, x, huber_px, max_iter)
        P, X, bg, td = vis.unpack(x[:prob.nvis])
        s, v, g, ba = prob.split_in(x)
        prob._set_offsets(x)
        uv, zc = vis.project(x[:prob.nvis])
        err = np.linalg.norm(uv - tr.uv, axis=1)
        inl = (err < outlier_px) & (zc > 0)
        if not inl.any():
            raise ValueError("vi_bundle_adjust: no inlier observations survive")
        rms = float(np.sqrt(np.mean(err[inl] ** 2)))
        chi_in = float(np.mean((prob.inertial(x, False)[0][:bil.m_acc] / prob.w_in) ** 2))
        hist.append({"iterations": lm["iterations"], "cost": lm["cost"], "rms_px": rms, "inliers": float(inl.mean()),
                     "s": s, "t_d": float(td), "chi2_inertial": chi_in})
        if log:
            log(f"VI-BA[{it}]: rms {rms:.3f} px, s {s:.4f}, t_d {td * 1e3:.3f} ms, inertial chi2/row {chi_in:.2f}, "
                f"{lm['iterations']} it")
        if it == outer - 1:
            break
        tr_in = Tracks(tr.frame[inl], tr.track[inl], tr.uv[inl], tr.n_tracks)
        keep = tr_in.lengths() >= 3
        tr, X = tr_in.keep(keep), X[keep]
        if tr.n_tracks == 0 or len(tr.frame) == 0:
            raise ValueError("vi_bundle_adjust: no inlier observations survive (all tracks rejected)")
    # posterior: whitened information = J^T J / rms^2 (inertial rows are already in pixel units). The scale gauge
    # (|p_last| fixed) is soft in the solve; held soft here it would trade |P| against s and inflate sigma_s.
    r = prob.residuals(x)
    _, sw = _robust(r, huber_px, prob.nobs)
    sw[2 * prob.nobs] *= 1e4
    sch = _Schur(sp.diags(sw) @ prob.jacobian(x, r), sw * r, prob.pt0, prob.m)
    Cov = np.linalg.pinv(sch.reduced(0.0)[0], hermitian=True) * rms ** 2
    ia = sch.ia
    var_s = Cov[np.searchsorted(ia, prob.nvis), np.searchsorted(ia, prob.nvis)]
    jp = np.searchsorted(ia, np.arange(3 * (n - 1)))
    sig_p = np.sqrt(np.maximum(np.diag(Cov)[jp], 0.0)).reshape(n - 1, 3)
    r_in = prob.inertial(x, False)[0][:bil.m_acc].reshape(n - 1, 6)[:, :3] / prob.w_in
    res_m = float(np.sqrt(np.mean(((r_in * (sig_acc * bil.dt ** 1.5 / np.sqrt(3.0))[:, None]) ** 2).sum(1))))
    sc_out = dataclasses.replace(sc, s=s, g_w=g, b_a=ba, v=v, residual_rms_m=res_m,
                                 sigma_vis_m=float(abs(s) * np.median(np.sqrt((sig_p ** 2).mean(1)))),
                                 sigma_acc=float(sig_acc), sigma_s=float(np.sqrt(max(var_s, 0.0))))
    info = dict(sfm.info, vi_ba=hist, intra_frame="imu")
    sfm_out = SfmResult(P, X, bg, float(td), tr, rms, float(inl.mean()), info)
    intra = IntraFrameMotion(sc_out, timing, gyro, t_acc_ns, acc_c, bg, float(td))
    return sfm_out, sc_out, intra
