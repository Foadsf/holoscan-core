import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from holoscan_core.charuco_truth import crop_intrinsics, quat_matrix, similarity_scale, twist_z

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


def test_heading_drift_helpers():
    # TUM quaternion order (x, y, z, w) as scipy; the twist about z of a tilted rotation is its z part
    q = Rotation.from_euler("zyx", [37, 12, -8], degrees=True)
    assert np.allclose(quat_matrix(q.as_quat()), q.as_matrix())
    Rz = Rotation.from_euler("z", 23, degrees=True).as_matrix()
    assert abs(np.degrees(twist_z(Rz)) - 23) < 1e-9
    # a path drifting 0.3 deg/s about z: the board in that world turns by the drift, R_wb_i R_wb_0^T = Rz(drift)
    Rwb0 = Rotation.from_euler("xyz", [5, -3, 40], degrees=True).as_matrix()
    drift = [np.degrees(twist_z(Rotation.from_euler("z", 0.3 * t, degrees=True).as_matrix() @ Rwb0 @ Rwb0.T))
             for t in (0, 5, 10)]
    assert np.allclose(drift, [0, 1.5, 3.0])
