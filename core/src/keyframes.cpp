// holoscan-core: keyframes for the pose stage. The bundle adjustments solve for keyframes only; every other frame
// is placed afterwards by inertial propagation between its two keyframes and a position-only refinement against
// the adjusted points.
//
// Why: at 30 fps a hand-held scan moves ~4 px of parallax per frame, and a track lives ~70 frames. With every
// frame an unknown, each point couples ~70 cameras, the reduced camera system is 100 % dense, and one LM step
// costs O(frames^3) (Cholesky) + O(tracks * length^2) (elimination): a 907-frame scan took 25 to 40 min on the
// SM-N950F against 2 to 3 min for 302 frames. Consecutive frames carry almost the same information (the tracker's
// error is correlated from frame to frame), so the adjustment is run on frames that differ by a set parallax.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>

#include "holoscan_core/pose.hpp"
#include "parallel.hpp"

namespace holoscan_core {

namespace {

// d(uv)/dX for camera-frame point pc and camera-to-world rotation R (the pinhole derivative times R^T).
void proj_jac(const Intrinsics& K, const V3& pc, const M3& R, double JX[6]) {
    const double z = pc[2];
    const double D[6] = {K.fx / z, 0.0, -K.fx * pc[0] / (z * z), 0.0, K.fy / z, -K.fy * pc[1] / (z * z)};
    for (int a = 0; a < 2; ++a)
        for (int c = 0; c < 3; ++c)
            JX[3 * a + c] = D[3 * a] * R[3 * c] + D[3 * a + 1] * R[3 * c + 1] + D[3 * a + 2] * R[3 * c + 2];
}

// First observation of each frame (observations sorted by frame, stable), n + 1 entries, and the order.
void by_frame(const Tracks& tr, int n, std::vector<int>* off, std::vector<int>* order) {
    off->assign(n + 1, 0);
    for (int f : tr.frame) ++(*off)[f + 1];
    for (int f = 0; f < n; ++f) (*off)[f + 1] += (*off)[f];
    order->resize(tr.size());
    std::vector<int> at(off->begin(), off->end() - 1);
    for (size_t o = 0; o < tr.size(); ++o) (*order)[at[tr.frame[o]]++] = static_cast<int>(o);
}

}  // namespace

std::vector<int> pose_keyframes(const Tracks& tr, const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm,
                                double t_d, const KeyframeOptions& opt) {
    const int n = tm.n();
    std::vector<int> kf;
    if (n <= 0) return kf;
    std::vector<int> off, order;
    by_frame(tr, n, &off, &order);
    std::vector<M3> R(n);
    std::vector<double> an(n);
    for (int f = 0; f < n; ++f) {
        an[f] = tm.anchor(g, f, t_d);
        R[f] = g.rotation_s(an[f]);
    }
    std::vector<int> stamp(tr.n_tracks, -1);
    std::vector<double> ul(tr.n_tracks), vl(tr.n_tracks);
    int last = -1, n_last = 0;
    auto make = [&](int f) {
        kf.push_back(f);
        last = f;
        n_last = off[f + 1] - off[f];
        for (int q = off[f]; q < off[f + 1]; ++q) {
            const int o = order[q];
            stamp[tr.track[o]] = f;
            ul[tr.track[o]] = tr.u[o];
            vl[tr.track[o]] = tr.v[o];
        }
    };
    make(0);
    std::vector<double> d;
    for (int f = 1; f < n; ++f) {
        if (f == n - 1) {  // the last frame closes the scale gauge and the last interval
            make(f);
            break;
        }
        // where the last keyframe's pixels would be after the gyro rotation alone; the rest is parallax
        const M3 Rr = transpose(R[f]) * R[last];
        d.clear();
        for (int q = off[f]; q < off[f + 1]; ++q) {
            const int o = order[q], t = tr.track[o];
            if (stamp[t] != last) continue;
            const V3 x = Rr * v3((ul[t] - K.cx) / K.fx, (vl[t] - K.cy) / K.fy, 1.0);
            if (!(x[2] > 1e-6)) continue;
            d.push_back(std::hypot(K.fx * x[0] / x[2] + K.cx - tr.u[o], K.fy * x[1] / x[2] + K.cy - tr.v[o]));
        }
        const bool few = static_cast<double>(d.size()) < opt.min_shared * n_last;
        const bool moved = !d.empty() && median(d) >= opt.parallax_px;
        const bool late = an[f + 1] - an[last] > opt.max_gap_s;  // the next frame would exceed the gap
        if (few || moved || late) make(f);
    }
    return kf;
}

FrameTiming keyframe_timing(const FrameTiming& tm, const std::vector<int>& kf) {
    FrameTiming o;
    o.height = tm.height;
    for (int f : kf) {
        o.t_sensor_ns.push_back(tm.t_sensor_ns[f]);
        o.exposure_s.push_back(tm.exposure_s[f]);
        o.skew_s.push_back(tm.skew_s[f]);
    }
    return o;
}

Tracks keyframe_tracks(const Tracks& tr, const std::vector<int>& kf, int n_frames, int min_len) {
    std::vector<int> idx(n_frames, -1);
    for (size_t i = 0; i < kf.size(); ++i) idx[kf[i]] = static_cast<int>(i);
    std::vector<int> len(tr.n_tracks, 0);
    for (size_t o = 0; o < tr.size(); ++o)
        if (idx[tr.frame[o]] >= 0) ++len[tr.track[o]];
    std::vector<int> ids(tr.n_tracks, -1);
    Tracks out;
    for (int t = 0; t < tr.n_tracks; ++t)
        if (len[t] >= min_len) {
            ids[t] = out.n_tracks++;
            out.tag.push_back(tr.tag.empty() ? t : tr.tag[t]);
        }
    for (size_t o = 0; o < tr.size(); ++o) {
        const int f = idx[tr.frame[o]], t = ids[tr.track[o]];
        if (f < 0 || t < 0) continue;
        out.frame.push_back(f);
        out.track.push_back(t);
        out.u.push_back(tr.u[o]);
        out.v.push_back(tr.v[o]);
    }
    return out;
}

bool densify_poses(const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm, const Tracks& tr,
                   const std::vector<int>& kf, const SfmResult& sfm_k, const ScaleResult* sc_k,
                   const std::vector<int64_t>& t_acc, const std::vector<V3>& acc, SfmResult* sfm, std::vector<V3>* v_out,
                   DensifyInfo* info, double huber_px, double outlier_px) {
    const int n = tm.n(), nk = static_cast<int>(kf.size());
    if (nk < 2 || kf.front() != 0 || kf.back() != n - 1 || static_cast<int>(sfm_k.positions.size()) != nk) return false;
    if (static_cast<int>(sfm_k.tracks.tag.size()) != sfm_k.tracks.n_tracks) return false;
    const double td = sfm_k.t_d;
    const V3 bg = sfm_k.b_g;
    const bool vi = sc_k != nullptr && static_cast<int>(sc_k->v.size()) == nk && sc_k->s > 0;
    const double s = vi ? sc_k->s : 1.0;
    std::vector<double> an(n);
    for (int f = 0; f < n; ++f) an[f] = tm.anchor(g, f, td);

    // prediction: with the VI-BA's velocities, gravity and bias, integrate the accelerometer from the keyframe
    // before and back from the keyframe after, blended by time; without them, a straight line between keyframes
    std::vector<V3> P(n), v(n, V3{});
    std::vector<int> prev_k(n, 0);  // index (into kf) of the keyframe at or before each frame
    IntraFrameMotion im;
    if (vi) im = IntraFrameMotion(s, v, sc_k->g_w, sc_k->b_a, tm, g, t_acc, acc, bg, td);
    for (int i = 0; i + 1 < nk; ++i) {
        const int a = kf[i], b = kf[i + 1];
        P[a] = sfm_k.positions[i];
        P[b] = sfm_k.positions[i + 1];
        if (vi) {
            v[a] = sc_k->v[i];
            v[b] = sc_k->v[i + 1];
        }
        prev_k[a] = i;
        for (int f = a + 1; f < b; ++f) {
            prev_k[f] = i;
            const double w = (an[f] - an[a]) / (an[b] - an[a]);
            if (vi) {
                const V3 pa = P[a] + (1.0 / s) * im.displacement(v[a], an[a], an[f]);
                const V3 pb = P[b] + (1.0 / s) * im.displacement(v[b], an[b], an[f]);
                P[f] = (1.0 - w) * pa + w * pb;
                v[f] = (1.0 - w) * im.velocity(v[a], an[a], an[f]) + w * im.velocity(v[b], an[b], an[f]);
            } else {
                P[f] = (1.0 - w) * P[a] + w * P[b];
            }
        }
    }
    prev_k[n - 1] = nk - 1;
    std::vector<V3> vfd;  // without the VI-BA: velocity (visual units / s) from the predicted path
    if (vi) {
        im.v = v;
    } else {
        vfd.resize(n);
        for (int f = 0; f < n; ++f) {
            const int a = std::max(f - 1, 0), b = std::min(f + 1, n - 1);
            vfd[f] = (1.0 / std::max(an[b] - an[a], 1e-9)) * (P[b] - P[a]);
        }
    }

    // observations of the adjusted points, per frame, with what does not depend on the frame's position
    std::vector<int> point_of(tr.n_tracks, -1);
    for (int t = 0; t < sfm_k.tracks.n_tracks; ++t) {
        const int id = sfm_k.tracks.tag[t];
        if (id >= 0 && id < tr.n_tracks) point_of[id] = t;
    }
    std::vector<int> off, order;
    by_frame(tr, n, &off, &order);
    const size_t N = tr.size();
    std::vector<M3> Ro(N);
    std::vector<V3> dof(N);
    parallel_for(static_cast<int>(N), [&](int o) {
        if (point_of[tr.track[o]] < 0) return;
        const int f = tr.frame[o];
        const double t = tm.row_time(g, f, tr.v[o], td);
        Ro[o] = g.rotation_s(t, &bg);
        dof[o] = vi ? (1.0 / s) * im.metric(f, tr.v[o], td) : (t - an[f]) * vfd[f];
    }, 256);
    auto project = [&](int o, const V3& Pf, double uv[2], V3* pc) {
        *pc = mtv(Ro[o], sfm_k.points[point_of[tr.track[o]]] - (Pf + dof[o]));
        if (!((*pc)[2] > 1e-9)) return false;
        uv[0] = K.fx * (*pc)[0] / (*pc)[2] + K.cx;
        uv[1] = K.fy * (*pc)[1] / (*pc)[2] + K.cy;
        return true;
    };

    // refinement of each non-keyframe position (3 unknowns): Huber on the pixel errors plus the prediction as a
    // prior. The prior's sigma is 2 mm (inertial propagation over a keyframe gap is better than that), or half the
    // keyframe gap without the VI-BA; one pixel of error weighs as one sigma. Frames are independent.
    std::vector<char> is_kf(n, 0);
    for (int f : kf) is_kf[f] = 1;
    std::vector<char> refined(n, 0);
    const std::vector<V3> P0 = P;
    parallel_for(n, [&](int f) {
        if (is_kf[f]) return;
        int usable = 0;
        for (int q = off[f]; q < off[f + 1]; ++q) usable += point_of[tr.track[order[q]]] >= 0;
        if (usable < 8) return;
        const int i = prev_k[f];
        const double gap = norm(sfm_k.positions[i + 1] - sfm_k.positions[i]);
        const double sp = vi ? 0.002 / s : std::max(0.5 * gap, 1e-12);
        const double wp = 1.0 / (sp * sp);
        V3 Pf = P0[f];
        for (int it = 0; it < 10; ++it) {
            M3 H = zero3();
            V3 b{};
            for (int c = 0; c < 3; ++c) {
                H[4 * c] = wp;
                b[c] = wp * (Pf[c] - P0[f][c]);
            }
            for (int q = off[f]; q < off[f + 1]; ++q) {
                const int o = order[q];
                if (point_of[tr.track[o]] < 0) continue;
                double uv[2];
                V3 pc;
                if (!project(o, Pf, uv, &pc)) continue;
                const double r[2] = {uv[0] - tr.u[o], uv[1] - tr.v[o]};
                const double e = std::hypot(r[0], r[1]);
                if (!(e < 50.0)) continue;  // far outside the track's own noise: not this point
                const double w = std::min(1.0, huber_px / std::max(e, 1e-12));
                double J[6];
                proj_jac(K, pc, Ro[o], J);  // d(uv)/dX; d(uv)/dP = -J
                for (int a = 0; a < 3; ++a) {
                    b[a] -= w * (J[a] * r[0] + J[3 + a] * r[1]);
                    for (int c = 0; c < 3; ++c) H[3 * a + c] += w * (J[a] * J[c] + J[3 + a] * J[3 + c]);
                }
            }
            M3 Hi;
            if (!inv3(H, &Hi)) break;
            const V3 dP = -1.0 * (Hi * b);
            if (!std::isfinite(dP[0] + dP[1] + dP[2])) break;
            Pf = Pf + dP;
            if (norm(dP) < 1e-9 * (norm(Pf) + sp)) break;
        }
        P[f] = Pf;
        refined[f] = 1;
    });

    // all-frame observations of the adjusted points that fit
    std::vector<char> inl(N, 0);
    std::vector<double> err(N, 0.0);
    parallel_for(static_cast<int>(N), [&](int o) {
        if (point_of[tr.track[o]] < 0) return;
        double uv[2];
        V3 pc;
        if (!project(o, P[tr.frame[o]], uv, &pc)) return;
        err[o] = std::hypot(uv[0] - tr.u[o], uv[1] - tr.v[o]);
        inl[o] = err[o] < outlier_px;
    }, 256);
    double ss = 0;
    size_t ni = 0, nu = 0;
    Tracks all;
    all.n_tracks = sfm_k.tracks.n_tracks;
    for (size_t o = 0; o < N; ++o) {
        const int t = point_of[tr.track[o]];
        if (t < 0) continue;
        ++nu;
        if (!inl[o]) continue;
        ss += err[o] * err[o];
        ++ni;
        all.frame.push_back(tr.frame[o]);
        all.track.push_back(t);
        all.u.push_back(tr.u[o]);
        all.v.push_back(tr.v[o]);
    }
    all.tag = sfm_k.tracks.tag;
    *sfm = sfm_k;
    sfm->positions = P;
    sfm->tracks = std::move(all);
    if (v_out) *v_out = v;
    if (info) {
        info->refined = static_cast<int>(std::count(refined.begin(), refined.end(), 1));
        info->predicted = n - nk - info->refined;
        info->rms_px = ni ? std::sqrt(ss / ni) : NAN;
        info->inlier_ratio = nu ? static_cast<double>(ni) / nu : 0.0;
        double dmax = 0;
        for (int f = 0; f < n; ++f) dmax = std::max(dmax, s * norm(P[f] - P0[f]));
        info->max_correction = dmax;
    }
    return true;
}

}  // namespace holoscan_core
