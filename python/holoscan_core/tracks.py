"""Feature tracks: Shi-Tomasi corners tracked with pyramidal KLT, initialised by the gyro-predicted rotation
homography and checked forward-backward. Tracks are re-seeded in empty image cells."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Tracks:
    frame: np.ndarray   # (N,) frame index of each observation
    track: np.ndarray   # (N,) track id
    uv: np.ndarray      # (N, 2) pixel coordinates (OpenCV convention)
    n_tracks: int

    def lengths(self) -> np.ndarray:
        return np.bincount(self.track, minlength=self.n_tracks)

    def keep(self, mask_tracks: np.ndarray) -> "Tracks":
        """Keep observations of selected tracks and renumber them densely."""
        sel = mask_tracks[self.track]
        ids = np.cumsum(mask_tracks) - 1
        return Tracks(self.frame[sel], ids[self.track[sel]], self.uv[sel], int(mask_tracks.sum()))


def _seed(img: np.ndarray, existing: np.ndarray, max_new: int, cell: int, min_dist: int) -> np.ndarray:
    mask = np.full(img.shape, 255, np.uint8)
    for u, v in existing:
        cv2.circle(mask, (int(u), int(v)), min_dist, 0, -1)
    b = 4
    mask[:b], mask[-b:], mask[:, :b], mask[:, -b:] = 0, 0, 0, 0
    pts = cv2.goodFeaturesToTrack(img, maxCorners=max_new, qualityLevel=0.005, minDistance=min_dist, mask=mask,
                                  blockSize=5)
    return np.empty((0, 2), np.float32) if pts is None else pts.reshape(-1, 2)


def track_frames(images: list[np.ndarray], K: np.ndarray, R_rel: list[np.ndarray], max_features: int = 400,
                 fb_tol_px: float = 0.7, min_dist: int = 7) -> Tracks:
    """images[i] gray uint8; R_rel[i] = R_c(i)^T R_c(i+1) (camera i+1 to camera i), from the gyro."""
    Kinv = np.linalg.inv(K)
    obs_f, obs_t, obs_uv = [], [], []
    cur = _seed(images[0], np.empty((0, 2)), max_features, 20, min_dist)
    ids = np.arange(len(cur))
    next_id = len(cur)
    obs_f += [0] * len(cur)
    obs_t += list(ids)
    obs_uv += list(cur)
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    for i in range(len(images) - 1):
        a, b = images[i], images[i + 1]
        if len(cur):
            H = K @ R_rel[i].T @ Kinv  # pixel in i -> pixel in i+1 for a pure rotation
            ph = np.c_[cur, np.ones(len(cur))] @ H.T
            guess = (ph[:, :2] / ph[:, 2:3]).astype(np.float32)
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, cur.astype(np.float32), guess.copy(), **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, cur.astype(np.float32).copy(), **lk)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - cur, axis=1) < fb_tol_px)
            h, w = b.shape
            ok &= (nxt[:, 0] >= 2) & (nxt[:, 0] < w - 3) & (nxt[:, 1] >= 2) & (nxt[:, 1] < h - 3)
            cur, ids = nxt[ok], ids[ok]
        new = _seed(b, cur, max(max_features - len(cur), 0), 20, min_dist)
        cur = np.vstack([cur, new]) if len(new) else cur
        ids = np.concatenate([ids, np.arange(next_id, next_id + len(new))])
        next_id += len(new)
        obs_f += [i + 1] * len(cur)
        obs_t += list(ids)
        obs_uv += list(cur)
    t = Tracks(np.array(obs_f, np.int32), np.array(obs_t, np.int64), np.array(obs_uv, np.float64), next_id)
    return t.keep(t.lengths() >= 3)
