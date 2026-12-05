"""phone_bench: the board metrics recover a known geometry from rendered views, and a wrong scale shows."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from holoscan_core import phone_bench as pb
from holoscan_core.stereo import make_board, make_detector

W, H, F = 960, 720, 900.0


def _look_at(C, target=np.array([0.1, 0.08, 0.0])):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)   # camera-to-world


def _render(board, R_wc, C):
    """Board (z = 0 plane, metres) seen by a pinhole camera at C with camera-to-world rotation R_wc."""
    px_per_m = 4000
    bw, bh = board.getChessboardSize()
    sq = board.getSquareLength()
    tex = board.generateImage((int(bw * sq * px_per_m), int(bh * sq * px_per_m)), marginSize=0)
    K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])
    R_cw = R_wc.T
    t = -R_cw @ C
    # texture pixel (u, v) -> board point (u / px_per_m, v / px_per_m, 0); OpenCV boards have y down the image
    Hm = K @ np.c_[R_cw[:, 0], R_cw[:, 1], t] @ np.diag([1 / px_per_m, 1 / px_per_m, 1.0])
    img = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=255)
    return cv2.GaussianBlur(img, (3, 3), 0.6)


@pytest.fixture(scope="module")
def scene():
    board = make_board("10x8", 20.0, 14.0)
    n = 24
    ang = np.linspace(-0.5, 0.5, n)
    Cs = np.stack([0.1 + 0.35 * np.sin(ang), 0.08 + 0.05 * np.cos(3 * ang), -0.4 * np.cos(ang)], 1)
    Rs = [_look_at(C) for C in Cs]
    frames = [SimpleNamespace(image=_render(board, R, C), header=None) for R, C in zip(Rs, Cs)]
    from scipy.spatial.transform import Rotation
    tum = np.c_[np.arange(n) / 30.0, Cs, Rotation.from_matrix(np.array(Rs)).as_quat()]
    rec = {"intrinsics": {"fx": F, "fy": F, "cx": (W - 1) / 2, "cy": (H - 1) / 2,
                          "dist_opencv_k1k2p1p2k3": [0, 0, 0, 0, 0]}, "readout_ms": 0.0}
    return board, SimpleNamespace(frames=frames), tum, rec


def _score(scene, path_scale=1.0):
    board, cap, tum, rec = scene
    t = tum.copy()
    t[:, 1:4] *= path_scale
    ids, X, rms, nobs, nb = pb.board_corners(cap, rec, pb.Trajectory(t), board, make_detector(board))
    assert nb >= 20 and len(ids) >= 40
    m, (R, tt) = pb.board_metrics(ids, X, 10, 0.020, 0.020)
    m["segments"] = pb.segment_scales(pb.board_corners.last_obs, 10, 0.020, 0.020, seg=12)
    return m, R, tt, X


def test_true_geometry_recovered(scene):
    m, R, t, X = _score(scene)
    assert abs(m["edge_scale_error_pct"]) < 0.15
    assert m["corner_rms_se3_mm"] < 0.3
    assert m["corner_flatness_rms_mm"] < 0.1
    assert abs(m["segments"]["median_pct"]) < 0.3 and len(m["segments"]["segments"]) == 2
    # a mesh lying on the triangulated board scores near zero against the board plane; a 3 mm offset shows as 3 mm
    g = np.stack(np.meshgrid(np.linspace(0.03, 0.17, 40), np.linspace(0.03, 0.13, 30)), -1).reshape(-1, 2)
    V_board = np.c_[g, np.zeros(len(g))]
    V = (V_board - t) @ R               # board -> reconstruction frame
    d = pb.dense_metrics(V, R, t, 10, 8, 0.020, 0.020)
    assert d["to_board_rms_mm"] < 0.2 and d["flatness_rms_mm"] < 0.2
    d3 = pb.dense_metrics(V + 0.003 * R[2], R, t, 10, 8, 0.020, 0.020)
    assert abs(abs(d3["to_board_mean_mm"]) - 3.0) < 0.2


def test_wrong_scale_shows(scene):
    """Negative control: a path 2 % too long must read about +2 % on the board edges and fail a 0.5 mm SE3 limit."""
    m, *_ = _score(scene, path_scale=1.02)
    assert 1.7 < m["edge_scale_error_pct"] < 2.3
    assert m["corner_rms_se3_mm"] > 0.5
    assert abs(m["sim3_scale_error_pct"] - 2.0) < 0.4
    assert 1.6 < m["segments"]["median_pct"] < 2.4


def test_table_runs(tmp_path, capsys):
    import json
    for scan, e in (("a", 1.0), ("b", -0.5)):
        (tmp_path / f"bench_{scan}.json").write_text(json.dumps(
            {"schema": pb.SCHEMA, "scan": scan, "config": "main", "board": {"edge_scale_error_pct": e}}))
    assert pb.main(["table", *map(str, sorted(tmp_path.glob("*.json")))]) == 0
    out = capsys.readouterr().out
    assert "0.25 / 1.06 / 2" in out


def test_board_corners_skips_point_behind_all_cameras(monkeypatch):
    # The first synthetic corner's rays intersect behind the cameras. The
    # other five are visible, keeping the detector's six-corner minimum.
    centres = np.c_[np.linspace(0.0, 0.15, 4), np.zeros((4, 2))]
    corners = np.array([
        [0.0, 0.0, -1.0], [0.02, 0.01, 2.0], [0.04, 0.01, 2.0],
        [0.06, 0.01, 2.0], [0.02, 0.03, 2.0], [0.04, 0.03, 2.0],
    ])
    corner_ids = np.array([3, 5, 7, 9, 11, 13])
    principal = np.array([(W - 1) / 2, (H - 1) / 2])
    frames = []
    detections = {}
    for centre in centres:
        image = np.zeros((H, W), dtype=np.uint8)
        frames.append(SimpleNamespace(image=image))
        relative = corners - centre
        pixels = F * relative[:, :2] / relative[:, 2:] + principal
        detections[id(image)] = corner_ids, pixels

    from holoscan_core import stereo
    monkeypatch.setattr(stereo, "detect", lambda _det, _board, image, **_: detections[id(image)])
    tum = np.c_[np.arange(4), centres, np.tile([0, 0, 0, 1], (4, 1))]
    rec = {"intrinsics": {"fx": F, "fy": F, "cx": principal[0], "cy": principal[1]}}

    ids, points, rms, counts, n_board = pb.board_corners(
        SimpleNamespace(frames=frames), rec, pb.Trajectory(tum), board=None, det=None,
    )

    assert n_board == 4
    np.testing.assert_array_equal(ids, corner_ids[1:])
    np.testing.assert_array_equal(counts, np.full(5, 4))
    np.testing.assert_allclose(points, corners[1:], atol=1e-8)
    np.testing.assert_allclose(rms, np.zeros(5), atol=1e-8)
