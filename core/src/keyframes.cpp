// holoscan-core: keyframes for the pose stage. Both bundle adjustments keep every frame and every observation; the
// keyframes carry the coarse level of the preconditioner that solves their linear systems (lm.hpp).
//
// Why: at 30 fps a hand-held scan moves ~4 px of parallax per frame, and a track lives ~70 frames. With every
// frame an unknown, each point couples ~70 cameras, the reduced camera system is 100 % dense, and a direct step
// costs O(frames^3): a 907-frame scan took 25 to 40 min in the pose stage on the SM-N950F against 2 to 3 min for
// 302 frames. Running the adjustments on keyframes alone changed the answer (+13 % of metric scale on a ChArUco
// scan whose time offset is weakly observable), and so did starting them from a keyframe solution (+11 %): the
// keyframes may only change how each step is solved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>

#include "holoscan_core/pose.hpp"

namespace holoscan_core {

namespace {

// First observation of each frame (observations sorted by frame, stable), n + 1 entries, and the order.
bool by_frame(const Tracks& tr, int n, std::vector<int>* off, std::vector<int>* order) {
    if (!tracks_valid(tr, n)) return false;  // CO-16: an out-of-range frame id wrote OOB
    off->assign(n + 1, 0);
    for (int f : tr.frame) ++(*off)[f + 1];
    for (int f = 0; f < n; ++f) (*off)[f + 1] += (*off)[f];
    order->resize(tr.size());
    std::vector<int> at(off->begin(), off->end() - 1);
    for (size_t o = 0; o < tr.size(); ++o) (*order)[at[tr.frame[o]]++] = static_cast<int>(o);
    return true;
}

}  // namespace

std::vector<int> pose_keyframes(const Tracks& tr, const Intrinsics& K, const GyroIntegrator& g, const FrameTiming& tm,
                                double t_d, const KeyframeOptions& opt) {
    const int n = tm.n();
    std::vector<int> kf;
    if (n <= 0) return kf;
    std::vector<int> off, order;
    if (!by_frame(tr, n, &off, &order)) return kf;  // CO-16
    if (tr.n_tracks <= 0) return kf;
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

}  // namespace holoscan_core
