"""Binary STL export: facet count = PLY face count, valid header, unit outward normals, millimetre coordinates, the
same bytes as the core's writer, and the STL links in the twin's reconstruction report."""
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from holoscan_core.dense import STL_FACET, STL_HEADER, write_ply, write_stl

ROOT = Path(__file__).resolve().parents[2]


def _octahedron(r=0.05, c=(0.1, -0.2, 0.3)):
    V = np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]], np.float64) + c
    F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], np.int32)
    return V.astype(np.float32), F


def _read_stl(path):
    b = Path(path).read_bytes()
    (n,) = struct.unpack_from("<I", b, 80)
    return b, n, np.frombuffer(b, STL_FACET, n, 84)


def _ply_faces(path):
    head = Path(path).read_bytes().split(b"end_header")[0].decode()
    return int(next(ln.split()[-1] for ln in head.splitlines() if ln.startswith("element face")))


def test_stl_matches_ply(tmp_path):
    V, F = _octahedron()
    F = np.vstack([F, [[0, 0, 2]]])                                   # plus one zero-area facet
    write_ply(tmp_path / "m.ply", V, F)
    write_stl(tmp_path / "m.stl", V, F)
    b, n, rec = _read_stl(tmp_path / "m.stl")
    assert len(b) == 84 + 50 * n
    assert n == _ply_faces(tmp_path / "m.ply") == len(F)
    assert not b.startswith(b"solid") and b[:80] == STL_HEADER.ljust(80, b" ")
    assert np.array_equal(rec["v"], (V.astype(np.float64) * 1000.0).astype(np.float32)[F])   # millimetres
    assert np.all(rec["attr"] == 0)
    nrm = rec["n"][:-1].astype(np.float64)
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-6)    # unit
    cen = rec["v"][:-1].astype(np.float64).mean(1) - np.array([100.0, -200.0, 300.0])
    assert np.all((nrm * cen).sum(1) > 0)                              # outward for the closed solid
    assert np.all(rec["n"][-1] == 0)                                   # zero-area facet: zero normal
    write_stl(tmp_path / "e.stl", np.zeros((0, 3)), np.zeros((0, 3), np.int32))
    assert (tmp_path / "e.stl").read_bytes() == STL_HEADER.ljust(80, b" ") + b"\0\0\0\0"


def _tool():
    if os.environ.get("HOLOSCAN_MESH_PRINT"):
        return Path(os.environ["HOLOSCAN_MESH_PRINT"])
    for d in (ROOT / "build" / "core", ROOT / "build" / "core" / "Release"):
        for name in ("holoscan_mesh_print", "holoscan_mesh_print.exe"):
            if (d / name).is_file():
                return d / name
    return None


def test_stl_same_bytes_as_core(tmp_path):
    exe = _tool()
    if exe is None:
        pytest.skip("holoscan_mesh_print not built (cmake core) and HOLOSCAN_MESH_PRINT unset")
    rng = np.random.default_rng(3)
    V = rng.normal(scale=0.2, size=(200, 3)).astype(np.float32)
    F = rng.integers(0, 200, size=(500, 3)).astype(np.int32)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    write_ply(tmp_path / "r.ply", V, F)
    write_stl(tmp_path / "py.stl", V, F)
    subprocess.run([str(exe), str(tmp_path / "r.ply"), str(tmp_path / "cpp.stl"), "--raw"], check=True,
                   capture_output=True)
    assert (tmp_path / "cpp.stl").read_bytes() == (tmp_path / "py.stl").read_bytes()


def test_twin_report_links_stl():
    from holoscan_core.twin_app import recon_done
    d = recon_done({"dense": {"mesh_faces": 10}}, "recon_x", 1.0, None, [])
    assert d["stl_url"] == "bridge:recon_x/mesh.stl" and "print_stl_url" not in d
    d = recon_done({"dense": {"mesh_faces": 10, "print": {"stl": True}}}, "recon_x", 1.0, None, [])
    assert d["print_stl_url"] == "bridge:recon_x/mesh_print.stl"
    assert "stl_url" not in recon_done({}, "recon_x", 1.0, "boom", [])
