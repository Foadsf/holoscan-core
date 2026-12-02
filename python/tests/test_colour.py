"""Colour in the capture and in the evaluation: the twin writes chroma like the app, old (luma-only) frames stay as
they were, and the twin colour gate tells a coloured mesh from a grey or chroma-swapped one."""
from __future__ import annotations

import numpy as np

from holoscan_core.capture import CHROMA_CBCR8, ENC_JFIF, load_capture, rgb_to_y_cbcr
from holoscan_core.evaluate import COLOUR_GATE, colour_metrics, read_ply_vertex_colours, read_ply_vertices

from test_host_gaps import _twin_inputs


def _to_boot(t):
    return (10_000_000_000 + np.round(np.asarray(t) * 1e9)).astype(np.int64)


def test_twin_capture_carries_chroma_and_luma_only_frames_stay_luma_only(tmp_path):
    twin_app, p, cam, frames, imu = _twin_inputs()
    dev = {"cameras": {"0": {"timestamp_source": "REALTIME"}}}
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, (12, 16, 3)).astype(np.float64)
    gray, cbcr = rgb_to_y_cbcr(rgb)
    coloured = [(t, gray, d, cbcr, None) for t, _g, d in frames]
    twin_app.write_capture(str(tmp_path / "c.mcap"), p, dev, {}, "r", cam, coloured, imu, _to_boot)
    cap = load_capture(tmp_path / "c.mcap")
    f = cap.frames[0]
    assert (f.header.chroma_format, f.header.chroma_subsample, f.header.colour_encoding) == (CHROMA_CBCR8, 4, ENC_JFIF)
    assert f.header.payload_bytes == 16 * 12 + 2 * 4 * 3
    assert np.array_equal(f.image, gray) and np.array_equal(f.chroma, cbcr)
    # the old frame tuples (no chroma): the file is what the twin wrote before colour existed
    twin_app.write_capture(str(tmp_path / "y.mcap"), p, dev, {}, "r", cam, frames, imu, _to_boot)
    old = load_capture(tmp_path / "y.mcap")
    assert all(fr.chroma is None and fr.header.chroma_format == 0 and fr.header.payload_bytes == 16 * 12
               for fr in old.frames)
    assert np.array_equal(old.frames[0].image, frames[0][1])


def _write_ply(path, xyz, rgb=None):
    n = len(xyz)
    props = "property float x\nproperty float y\nproperty float z\n"
    if rgb is not None:
        props += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    head = (f"ply\nformat binary_little_endian 1.0\ncomment holoscan-core\nelement vertex {n}\n{props}"
            "element face 0\nproperty list uchar int vertex_indices\nend_header\n").encode("ascii")
    if rgb is None:
        body = xyz.astype("<f4").tobytes()
    else:
        a = np.empty(n, dtype=np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)]))
        a["xyz"], a["rgb"] = xyz, rgb
        body = a.tobytes()
    path.write_bytes(head + body)


def test_ply_colour_reader(tmp_path):
    rng = np.random.default_rng(5)
    xyz = rng.normal(size=(7, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, (7, 3), dtype=np.uint8)
    _write_ply(tmp_path / "c.ply", xyz, rgb)
    V, C = read_ply_vertex_colours(tmp_path / "c.ply")
    assert np.allclose(V, xyz) and np.array_equal(C, rgb)
    _write_ply(tmp_path / "g.ply", xyz)
    V, C = read_ply_vertex_colours(tmp_path / "g.ply")
    assert np.allclose(V, xyz) and C is None
    # the surface gate reads points.ply through read_ply_vertices: 15-byte coloured records must not be read as 12
    assert np.allclose(read_ply_vertices(tmp_path / "c.ply"), xyz)
    assert np.allclose(read_ply_vertices(tmp_path / "g.ply"), xyz)


def test_colour_gate_separates_coloured_grey_and_swapped():
    rng = np.random.default_rng(7)
    pts = rng.uniform(-0.1, 0.1, (4000, 3))
    # a saturated two-colour scene, split along x
    rgb = np.where(pts[:, :1] > 0, [[210, 40, 40]], [[40, 60, 210]]).astype(np.uint8)
    gt = {"visible_points": pts.astype(np.float32), "visible_rgb": rgb}
    limit = COLOUR_GATE["colour_chroma_err_median_levels"]
    noisy = np.clip(rgb + rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
    good = colour_metrics(pts + rng.normal(0, 2e-4, pts.shape), noisy, gt)
    assert good["colour_n"] > 3900 and good["colour_chroma_err_median_levels"] < limit
    grey = np.repeat((0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).astype(np.uint8)[:, None], 3, 1)
    assert colour_metrics(pts, grey, gt)["colour_chroma_err_median_levels"] > 10 * limit  # the bug this PR fixes
    assert colour_metrics(pts, rgb[:, ::-1], gt)["colour_chroma_err_median_levels"] > 10 * limit  # Cb/Cr swapped
    assert colour_metrics(pts + 1.0, rgb, gt) == {"colour_n": 0}  # nothing within reach: no verdict
