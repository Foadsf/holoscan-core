"""Lens distortion (OpenCV radial-tangential): conversion and source priority, undistort/distort round trip,
exact no-op without distortion, and bundle adjustment on a scene projected WITH distortion (negative control:
feeding the raw distorted observations to the pinhole BA is clearly worse)."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from synth_scene import K, scene

from holoscan_core.geom import (Intrinsics, android_to_opencv_distortion, distort_normalized, resolve_intrinsics)
from holoscan_core.sfm import bundle_adjust, linear_init
from holoscan_core.tracks import Tracks

DIST = np.array([0.20, -0.15, 0.0020, -0.0015, 0.0])   # OpenCV [k1, k2, p1, p2, k3]; ~25 px at the corners
HDR = SimpleNamespace(width=640, height=480, fx=0.0, fy=0.0, cx=0.0, cy=0.0, focal_length_mm=0.0)
PROFILE = {"name": "p", "cameras": {"0": {"width": 640, "height": 480, "fx": 500.0, "fy": 500.0, "cx": 319.5,
                                           "cy": 239.5, "dist": [0.2, -0.15, 0.002, -0.0015, 0.0]}}}


def test_android_order_is_converted():
    d = android_to_opencv_distortion([0.1, 0.2, 0.3, 0.4, 0.5])        # Android: k1 k2 k3 p1 p2
    assert d.tolist() == [0.1, 0.2, 0.4, 0.5, 0.3]                     # OpenCV: k1 k2 p1 p2 k3
    with pytest.raises(ValueError):
        android_to_opencv_distortion([0.1, 0.2])


def test_source_priority_device_over_profile():
    dev = {"cameras": {"0": {"lens_distortion": [0.01, 0.02, 0.03, 0.04, 0.05]}}}
    i = resolve_intrinsics(HDR, dev, "0", PROFILE)
    assert i.dist.tolist() == [0.01, 0.02, 0.04, 0.05, 0.03] and "device" in i.dist_source
    i = resolve_intrinsics(HDR, {"cameras": {"0": {"lens_distortion": None}}}, "0", PROFILE)
    assert i.dist.tolist() == DIST.tolist() and "profile" in i.dist_source
    i = resolve_intrinsics(HDR, {}, "0", {k: v for k, v in PROFILE.items()} | {"cameras": {"0": {
        **PROFILE["cameras"]["0"], "dist": None}}})
    assert not i.has_distortion and i.dist_source == "none"


def test_round_trip_and_matches_opencv_projection():
    intr = Intrinsics(500.0, 500.0, 319.5, 239.5, "t", DIST)
    rng = np.random.default_rng(0)
    uv = np.c_[rng.uniform(0, 639, 500), rng.uniform(0, 479, 500)]
    back = intr.distort_points(intr.undistort_points(uv))
    assert np.abs(back - uv).max() < 1e-6
    ideal = intr.undistort_points(uv)
    assert np.abs(intr.distort_points(ideal) - uv).max() < 1e-6
    # independent check of the forward model against cv2.projectPoints
    X = np.c_[(ideal[:, 0] - 319.5) / 500.0, (ideal[:, 1] - 239.5) / 500.0, np.ones(len(ideal))]
    ref, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), intr.K, DIST)
    assert np.abs(ref.reshape(-1, 2) - uv).max() < 1e-6
    x, y = distort_normalized(X[:, 0], X[:, 1], DIST)
    assert np.abs(x * 500.0 + 319.5 - uv[:, 0]).max() < 1e-6 and np.abs(y * 500.0 + 239.5 - uv[:, 1]).max() < 1e-6


def test_zero_distortion_is_exact_noop():
    intr = Intrinsics(500.0, 500.0, 319.5, 239.5, "t")
    img = np.random.default_rng(1).integers(0, 255, (48, 64), dtype=np.uint8)
    uv = np.random.default_rng(2).uniform(0, 60, (10, 2))
    assert intr.undistort_image(img) is img                           # no remap at all
    assert intr.undistort_points(uv) is uv and intr.distort_points(uv) is uv
    assert not Intrinsics(500.0, 500.0, 319.5, 239.5, "t", np.zeros(5)).has_distortion


def test_image_undistort_straightens_a_line():
    intr = Intrinsics(500.0, 500.0, 319.5, 239.5, "t", DIST)
    ideal = np.c_[np.arange(40, 600, 4.0), np.full(140, 40.0)]        # a straight row near the top
    raw = intr.distort_points(ideal)
    img = np.zeros((480, 640), np.uint8)
    for u, v in raw:
        img[int(round(v)), int(round(u))] = 255
    img = cv2.dilate(img, np.ones((3, 3), np.uint8))
    assert raw[:, 1].std() > 1.5                                       # bent by the lens
    und = intr.undistort_image(img)
    ys, xs = np.nonzero(und > 100)
    keep = (xs > 60) & (xs < 580)
    assert ys[keep].std() < 0.9, ys[keep].std()   # the 3-px stroke itself has std ~0.8


STRONG = np.array([0.45, -0.30, 0.004, -0.003, 0.0])   # scene points stay within r < 0.7, so a strong lens


def _fit_scale(P, Q):
    s = float((P * Q).sum() / (P * P).sum())
    return s, float(np.sqrt(np.mean(np.sum((s * P - Q) ** 2, 1))))


def _solve(tr, gyro, timing):
    P0, X0, _ = linear_init(K, gyro, timing, tr, 0.0)
    return bundle_adjust(K, gyro, timing, tr, P0, X0, 0.0)


def test_ba_with_distortion_model_beats_raw_observations():
    gyro, timing, tr, t_ns, fa, P_true, td = scene(seed=3, dist=STRONG)
    intr = Intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2], "t", STRONG)
    P_true = P_true - P_true[0]
    good = _solve(Tracks(tr.frame, tr.track, intr.undistort_points(tr.uv), tr.n_tracks), gyro, timing)
    bad = _solve(tr, gyro, timing)                                      # negative control: ignore the lens
    _, e_good = _fit_scale(good.positions, P_true)
    _, e_bad = _fit_scale(bad.positions, P_true)
    assert good.rms_px < 0.5, good.rms_px
    assert e_good < 5e-3, e_good
    # without the model the BA's outlier rejection throws away the edge tracks and the survivors still fit worse
    assert good.tracks.n_tracks >= 0.9 * tr.n_tracks, (good.tracks.n_tracks, tr.n_tracks)
    assert bad.tracks.n_tracks < 0.75 * tr.n_tracks, (bad.tracks.n_tracks, tr.n_tracks)
    assert bad.rms_px > 1.5 * good.rms_px, (bad.rms_px, good.rms_px)
    assert e_bad > 3 * e_good, (e_bad, e_good)
