import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from holoscan_core.charuco_truth import crop_intrinsics, similarity_scale

PROFILES = Path(__file__).resolve().parents[2] / "profiles"


def test_crop_matches_the_native_reconstruction():
    # recon.json of scan 123348 reconstructed on the phone (C++ crop of the same profile to 1280x720)
    cam = json.loads((PROFILES / "sm-n950f-measured.json").read_text())["cameras"]["0"]
    K, dist = crop_intrinsics(cam, 1280, 720)
    assert abs(K[0, 0] - 1010.3848666598884) < 1e-6
    assert abs(K[1, 1] - 1010.6126818708605) < 1e-6
    assert abs(K[0, 2] - 654.6312468272602) < 1e-6
    assert abs(K[1, 2] - 356.7136294841648) < 1e-6
    assert np.allclose(dist, cam["dist"])


def test_similarity_recovers_a_known_scale():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 3, 200)
    A = np.c_[0.05 * np.cos(t), 0.04 * np.sin(2 * t), 0.01 * t]  # a curved path of ~0.1 m
    R = Rotation.from_euler("xyz", [10, -40, 70], degrees=True).as_matrix()
    B = 1.0234 * A @ R.T + np.array([0.1, -0.2, 0.45]) + rng.normal(0, 1e-4, A.shape)
    s, rms = similarity_scale(A, B)
    assert abs(s - 1.0234) < 2e-3
    assert rms < 3e-4
