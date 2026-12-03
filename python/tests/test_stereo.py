"""Stereo stream decoding and wide-tele calibration on synthetic camera-2 frames with a known rig.

The frames are rendered like the shim delivers them: wide crop left, tele crop right, the pair header in the
first 64 bytes of luma row 0. Each half is rendered through its camera's lens model (the measured SM-N950F
wide and tele models, cropped), so the calibration must recover distortion as well as the extrinsics.
Negative controls: a corrupted header is rejected; swapped halves fail the magnification check; and with the
offset gate opened, start-up pairs whose tele image is 8 ms older than the wide one bias the baseline.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from holoscan_core import stereo
from holoscan_core.capture import CaptureWriter, FrameHeader, load_capture
from holoscan_core.charuco_truth import similarity_scale
from holoscan_core.geom import undistort_normalized

W, H, HALF = 1440, 1080, 720
CROP = (360, 0)
# full-stream models (1440x1080) like the measured ones: camera 0 wide, camera 2 tele
WIDE = {"fx": 1136.68, "fy": 1136.94, "cx": 736.52, "cy": 536.37, "dist": [0.151, -0.391, 0.0006, 0.00026, 0.0]}
TELE = {"fx": 2163.25, "fy": 2165.46, "cx": 755.94, "cy": 555.35, "dist": [0.323, -1.884, 0.00076, 0.00134, 0.0]}
R_TW = Rotation.from_euler("xyz", [0.20, -0.35, 0.10], degrees=True).as_matrix()  # tele from wide
T_TW = np.array([0.0102, -0.0004, 0.0008])  # metres


def _half(cam):
    return stereo.half_intrinsics(dict(cam, width=W, height=H), *CROP, HALF, H)


BOARD = stereo.make_board()
_PPM = 10000.0  # board texture: 0.1 mm per pixel
_TEX = cv2.GaussianBlur(BOARD.generateImage((2000, 1600), marginSize=0, borderBits=1), (0, 0), 1.2).astype(np.float32)


def _rays(cam, size):
    """Unit-depth rays of every pixel of a half through its lens model (iterative undistortion, checked)."""
    K, d = stereo.K_of(cam)
    u, v = np.meshgrid(np.arange(size[0], dtype=np.float64), np.arange(size[1], dtype=np.float64))
    px = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    # pure-NumPy Newton inverse: cv2.undistortPointsIter is gone in OpenCV 5 (the CI's opencv-python-headless)
    xu, yu = undistort_normalized((u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], d, iters=60)
    n = np.stack([xu, yu], 1)
    back, _ = cv2.projectPoints(np.c_[n.reshape(-1, 2), np.ones(len(px))], np.zeros(3), np.zeros(3), K, d)
    assert np.abs(back.reshape(-1, 2) - px.reshape(-1, 2)).max() < 1e-3
    return np.c_[n.reshape(-1, 2), np.ones(len(px))]


_RAY_CACHE: dict = {}


def render(cam, R, t, rng):
    """The board seen by a camera with board-to-camera pose (R, t), as a 1080 x 720 uint8 half."""
    key = id(cam)
    if key not in _RAY_CACHE:
        _RAY_CACHE[key] = _rays(cam, (HALF, H))
    d = _RAY_CACHE[key]
    nrm = R[:, 2]
    s = (nrm @ t) / (d @ nrm)
    Xb = (s[:, None] * d - t) @ R  # R^T (X_c - t)
    mx = (Xb[:, 0] * _PPM - 0.5).reshape(H, HALF).astype(np.float32)
    my = (Xb[:, 1] * _PPM - 0.5).reshape(H, HALF).astype(np.float32)
    img = cv2.remap(_TEX, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=200)
    img = 40 + img * (180 / 255.0)
    img = cv2.GaussianBlur(img, (0, 0), 0.6) + rng.normal(0, 1.5, img.shape)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def board_poses(n, rng):
    """Board-to-wide poses: board centre near the optical axis at 0.35-0.55 m, tilted up to 25 degrees."""
    centre = np.array([0.1, 0.08, 0.0])
    out = []
    for _ in range(n):
        R = Rotation.from_euler("xyz", [rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-15, 15)],
                                degrees=True).as_matrix()
        c = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), rng.uniform(0.35, 0.55)])
        out.append((R, c - R @ centre))
    return out


def frame(Rw, tw, hdr: stereo.PairHeader, rng, tele_pose=None):
    Rt, tt = tele_pose if tele_pose is not None else (R_TW @ Rw, R_TW @ tw + T_TW)
    img = np.hstack([render(WIDE_H, Rw, tw, rng), render(TELE_H, Rt, tt, rng)])
    img[0, :stereo.HEADER_BYTES] = np.frombuffer(hdr.encode(), np.uint8)
    return img


WIDE_H, TELE_H = _half(WIDE), _half(TELE)


def header(seq, wide_ts, offset_ns, flags=3):
    return stereo.PairHeader(seq, flags, wide_ts, wide_ts + offset_ns, wide_ts + 3_000_000, W, H, W, H,
                             CROP[0], CROP[1], CROP[0], CROP[1], HALF, H)


def write_capture(path: Path, frames: list[np.ndarray], t0: int):
    w = CaptureWriter(path, "test", json.dumps({"model": "SM-N950F"}), json.dumps({"camera_id": "2"}), t0, {})
    for i, img in enumerate(frames):
        h = FrameHeader(t_sensor_ns=t0 + i * 35_700_000, width=W, height=H, row_stride=W, payload_bytes=W * H,
                        frame_number=i)
        w.write_frame("2", h, img.tobytes(), h.t_sensor_ns)
    w.close("{}", t0 + len(frames) * 35_700_000)


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """A camera-2 capture: 4 start-up pairs with an 8 ms tele lag while the phone moves, then 16 synchronous ones."""
    rng = np.random.default_rng(3)
    poses = board_poses(20, rng)
    t0 = 10_000_000_000
    frames = []
    for i, (Rw, tw) in enumerate(poses):
        ts = t0 + i * 35_700_000
        if i < 4:
            # tele exposed 8 ms earlier, the phone moving at 0.3 m/s and 1 rad/s: its pose is off by 2.4 mm, 0.46 deg
            dR = Rotation.from_rotvec([0.0, 0.008, 0.0]).as_matrix()
            Rp, tp = dR @ Rw, dR @ tw + np.array([0.0024, 0.0, 0.0])
            frames.append(frame(Rw, tw, header(i + 1, ts, -8_000_000), rng, (R_TW @ Rp, R_TW @ tp + T_TW)))
        else:
            frames.append(frame(Rw, tw, header(i + 1, ts, 40_000), rng))
    path = tmp_path_factory.mktemp("stereo") / "scan_stereo.mcap"
    write_capture(path, frames, t0)
    prof = tmp_path_factory.mktemp("prof") / "priors.json"
    # priors 1 % off in focal length and 6 px off in the principal point: the calibration must move off them
    pw = dict(WIDE, width=W, height=H, fx=WIDE["fx"] * 1.01, fy=WIDE["fy"] * 1.01, cx=WIDE["cx"] + 6)
    pt = dict(TELE, width=W, height=H, fx=TELE["fx"] * 0.99, fy=TELE["fy"] * 0.99, cy=TELE["cy"] - 6)
    prof.write_text(json.dumps({"cameras": {"0": pw, "2": pt}}))
    return path, prof


@pytest.mark.parametrize("bias", [1.03, 1.0])
def test_stereo_depth_truth_measures_a_depth_bias(scan, tmp_path, capsys, bias):
    """stereo_depth_truth recovers a known depth scale on board pixels (and 0 with none: the negative control)."""
    from holoscan_core import stereo_depth_truth
    path, _ = scan
    poses = board_poses(20, np.random.default_rng(3))
    d = _rays(WIDE_H, (HALF, H))
    rows = []
    for i in range(4, 20):
        R, t = poses[i]
        z = (R[:, 2] @ t) / (d @ R[:, 2])
        for v in range(24, H - 24, 24):
            for u in range(24, HALF - 24, 24):
                rows.append((i, u, v, bias * z[v * HALF + u], 0.95))
    csv = tmp_path / "d.csv"
    np.savetxt(csv, np.array(rows), delimiter=",", header="frame,u,v,depth_m,ncc", comments="", fmt="%.6f")
    prof = tmp_path / "p.json"
    prof.write_text(json.dumps({"cameras": {"2.wide": dict(WIDE_H, width=HALF, height=H)}}))
    assert stereo_depth_truth.main([str(path), str(csv), "--profile", str(prof), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["frames"] >= 12
    assert abs(out["depth_scale_error_pct"] - 100 * (bias - 1)) < 0.3, out["depth_scale_error_pct"]


@pytest.mark.parametrize("bias", [1.03, 1.0])
def test_dense_depth_truth_measures_bias_and_coverage(scan, tmp_path, capsys, bias):
    """dense_depth_truth reads dumped keyframe maps (undistorted pinhole grid) and recovers a known depth scale and
    the share of board pixels with a depth (every other column emptied: 50 %); bias 1.0 is the negative control."""
    from holoscan_core import dense_depth_truth
    path, _ = scan
    poses = board_poses(20, np.random.default_rng(3))
    K, _ = stereo.K_of(WIDE_H)
    u, v = np.meshgrid(np.arange(HALF, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    dd = tmp_path / "depth"
    dd.mkdir()
    index = []
    for i in range(4, 20):
        R, t = poses[i]
        z = bias * (R[:, 2] @ t) / (rays @ R[:, 2])
        z[:, 1::2] = 0.0
        z.astype("<f4").tofile(dd / f"depth_{i}.f32")
        index.append({"frame": i, "width": HALF, "height": H, "tele_views": 1, "file": f"depth_{i}.f32"})
    (dd / "depth_maps.json").write_text(json.dumps(index))
    prof = tmp_path / "p.json"
    prof.write_text(json.dumps({"cameras": {"2.wide": dict(WIDE_H, width=HALF, height=H)}}))
    assert dense_depth_truth.main([str(path), str(dd), "--profile", str(prof), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["maps_with_board"] >= 12
    assert abs(out["depth_scale_error_pct"] - 100 * (bias - 1)) < 0.05, out["depth_scale_error_pct"]
    assert abs(out["coverage"] - 0.5) < 0.01, out["coverage"]
    assert out["within_1pct"] > 0.99 if bias == 1.0 else out["within_1pct"] < 0.01


def test_header_roundtrip_and_rejection():
    h = header(7, 123_456_789_000, 55_000)
    b = h.encode()
    assert len(b) == stereo.HEADER_BYTES
    assert stereo.decode_pair_header(b) == h
    assert stereo.decode_pair_header(np.frombuffer(b + bytes(100), np.uint8)) == h
    bad = bytearray(b)
    bad[20] ^= 1  # one bit of wide_ts
    assert stereo.decode_pair_header(bytes(bad)) is None
    bad = bytearray(b)
    bad[4] = 2  # version 2 with a matching check value is still rejected
    bad[60:64] = stereo.fnv1a32(bytes(bad[:60])).to_bytes(4, "little")
    assert stereo.decode_pair_header(bytes(bad)) is None
    assert stereo.decode_pair_header(bytes(64)) is None
    assert stereo.fnv1a32(b"") == 0x811C9DC5 and stereo.fnv1a32(b"a") == 0xE40C292C  # FNV-1a 32 test vectors


def test_pair_selection():
    hs = [None, header(1, 0, -8_000_000), header(2, 1, 600_000), header(3, 2, 40_000),
          header(4, 3, 40_000, flags=1), header(7, 4, -30_000)]
    sel = stereo.select_pairs(hs, 500)
    assert sel.accepted == [3, 5]
    assert (sel.no_header, sel.offset, sel.stale, sel.seq_gaps) == (1, 2, 1, 2)
    assert sel.offsets_us == [-8000.0, 600.0, 40.0, 40.0, -30.0]


def test_split_masks_the_header_row():
    img = np.arange(H * W, dtype=np.uint32).reshape(H, W).astype(np.uint8)
    h = header(1, 0, 0)
    img[0, :64] = np.frombuffer(h.encode(), np.uint8)
    wide, tele = stereo.split_halves(img, h)
    assert wide.shape == tele.shape == (H, HALF)
    assert np.array_equal(wide[0], wide[1]) and np.array_equal(wide[1:], img[1:, :HALF])
    assert np.array_equal(tele, img[:, HALF:])


def test_calibration_recovers_the_rig(scan, tmp_path):
    path, prof = scan
    out = tmp_path / "rig.json"
    rc = stereo.main(["calib", str(path), "--out", str(out), "--wide-prior", str(prof), "--tele-prior", str(prof)])
    assert rc == 0
    rig = json.loads(out.read_text())
    ex = rig["extrinsics"]["2.tele_from_2.wide"]
    R, t = np.array(ex["R"]), np.array(ex["t_m"])
    assert rig["provenance"]["selection"]["offset"] == 4  # the start-up pairs were dropped
    # Across the optical axis the offset is fixed by the image positions: 0.05 mm. Along it, the offset is the
    # difference of the two cameras' board distances, so a focal-length error e moves it by e * distance (0.05 %
    # at 0.45 m is 0.23 mm). The bound follows the focal-length bound below (0.2 % of ~0.45 m).
    assert np.linalg.norm((t - T_TW)[:2]) < 5e-5, t
    assert abs(t[2] - T_TW[2]) < 1e-3, t
    assert abs(ex["baseline_mm"] - 1000 * np.linalg.norm(T_TW)) < 0.1
    lo, hi = ex["baseline_ci95_mm"]  # over pairs with the intrinsics fixed, so it omits their uncertainty
    assert lo <= ex["baseline_mm"] <= hi and hi - lo < 0.5
    # A narrow camera's principal point and the rig rotation trade off (1 px at the tele's f 2163 is 0.026 deg):
    # on these 16 views the tele's principal point lands 3 px off with a reported std of 1.4 px, and the rotation
    # 0.13 deg off. So each principal point is held to 4 times its own standard error, and the rig as a whole
    # by the held-out triangulation below, which is what it is used for.
    for key, true in (("2.wide", WIDE_H), ("2.tele", TELE_H)):
        c = rig["cameras"][key]
        assert abs(c["fx"] / true["fx"] - 1) < 2e-3, (key, c["fx"])
        for p in ("cx", "cy"):
            assert abs(c[p] - true[p]) < 4 * c["std"][p], (key, p, c[p], true[p], c["std"][p])
        assert c["fit_rms_px"] < 0.3
    # What the rig is for: metric 3-D from one synchronous pair. On 6 board poses not used for calibration,
    # the triangulated corners must give the board's true size (declared before the first run: median within
    # 0.4 %, every pose within 1 %).
    rng = np.random.default_rng(11)
    det = stereo.make_detector(BOARD)
    obj_all = BOARD.getChessboardCorners().astype(np.float64)
    errs, wrong = [], []
    for Rw, tw in board_poses(6, rng):
        w, t2 = stereo.split_halves(frame(Rw, tw, header(1, 0, 0), rng), header(1, 0, 0))
        (iw, pw), (it, pt) = stereo.detect(det, BOARD, w, 12), stereo.detect(det, BOARD, t2, 12)
        common, ia, ib = np.intersect1d(iw, it, return_indices=True)
        for tt, acc in ((t, errs), (1.02 * t, wrong)):  # negative control: a baseline 2 % long
            X = stereo.triangulate(rig["cameras"]["2.wide"], rig["cameras"]["2.tele"], R, tt, pw[ia], pt[ib])
            acc.append(100 * (similarity_scale(obj_all[common], X)[0] - 1))
    print("held-out board scale error %:", np.round(errs, 3), "with a 2 % long baseline:", np.round(wrong, 2))
    assert abs(np.median(errs)) < 0.4 and max(abs(e) for e in errs) < 1.0, errs
    assert abs(np.median(wrong)) > 1.5, wrong


def test_info(scan, capsys):
    assert stereo.main(["info", str(scan[0])]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["frames"], out["accepted"], out["offset_rejected"], out["settled_after_frames"]) == (20, 16, 4, 4)
    assert out["first_header"]["half_w"] == HALF


def test_detector_corners_are_unbiased():
    """OpenCV 4.13's CharucoDetector alone returns corners about +0.5 px off in x and y (seen here and in
    android-instruments); stereo.detect refines them on the original image. Negative control: median=0 path."""
    rng = np.random.default_rng(5)
    obj = BOARD.getChessboardCorners().astype(np.float64)
    det = stereo.make_detector(BOARD)
    errs = {0: [], 5: []}
    for Rw, tw in board_poses(3, rng):
        img = render(WIDE_H, Rw, tw, rng)
        K, d = stereo.K_of(WIDE_H)
        for med in errs:
            ids, p = stereo.detect(det, BOARD, img, 12, median=med, refine=bool(med))
            pr, _ = cv2.projectPoints(obj[ids], cv2.Rodrigues(Rw)[0], tw, K, d)
            errs[med].append(p - pr.reshape(-1, 2))
    good, raw = np.vstack(errs[5]), np.vstack(errs[0])
    assert np.abs(good.mean(0)).max() < 0.03 and np.sqrt((good ** 2).sum(1).mean()) < 0.15
    # Negative control where the installed OpenCV has the offset (4.13: about +0.5 px): the unrefined path shows it.
    # Other builds have none (5.1: -0.007 px, and an OpenCV 4 build on Kaggle: -0.005 px), so the version number
    # does not decide it; there the unrefined path must be unbiased too.
    off = raw.mean(0)
    assert off.min() > 0.3 or np.abs(off).max() < 0.1, off


def test_joint_refine_recovers_tele_and_rig(scan):
    """The joint fit, with the wide lens held, must recover the tele lens and the rig from a start 1.5 % off in
    tele focal length and 3 mm / 0.5 deg off in the rig (the real scan's mono fits started further off)."""
    path, _ = scan
    cap = load_capture(path, camera_id="2")
    det = stereo.make_detector(BOARD)
    wv, tv = [], []
    for f in cap.frames[4:]:
        h = stereo.decode_pair_header(f.image[0])
        w, t = stereo.split_halves(f.image, h)
        wv.append(stereo.detect(det, BOARD, w, 12))
        tv.append(stereo.detect(det, BOARD, t, 12))
    tele0 = dict(TELE_H, fx=TELE_H["fx"] * 0.985, fy=TELE_H["fy"] * 0.985, cx=TELE_H["cx"] + 5)
    R0 = Rotation.from_rotvec([0.0, 0.0087, 0.0]).as_matrix() @ R_TW
    j = stereo.joint_refine(BOARD, wv, tv, WIDE_H, tele0, R0, T_TW + [0.0, 0.0, 0.003], method="lm",
                            max_nfev=5000, fix_wide=True)
    assert j["status"] > 0
    assert np.linalg.norm((j["t"] - T_TW)[:2]) < 5e-5 and abs(j["t"][2] - T_TW[2]) < 5e-4, j["t"]
    assert abs(j["tele"]["fx"] / TELE_H["fx"] - 1) < 1e-3, j["tele"]["fx"]
    assert j["wide"]["fx"] == WIDE_H["fx"]  # held
    # the rotation trades against the tele principal point (see test_calibration_recovers_the_rig): each is held
    # to its own standard error, and the rig as a whole by the board size triangulated from each pair
    for p in ("cx", "cy"):
        assert abs(j["tele"][p] - TELE_H[p]) < 4 * j["tele"]["std"][p], (p, j["tele"][p], j["tele"]["std"][p])
    obj = BOARD.getChessboardCorners().astype(np.float64)
    errs = []
    for a, b in zip(wv, tv):
        if a is None or b is None:
            continue
        c, ia, ib = np.intersect1d(a[0], b[0], return_indices=True)
        X = stereo.triangulate(WIDE_H, j["tele"], j["R"], j["t"], a[1][ia], b[1][ib])
        errs.append(100 * (similarity_scale(obj[c], X)[0] - 1))
    assert abs(np.median(errs)) < 0.4 and max(abs(e) for e in errs) < 1.0, errs


def test_offset_gate_matters(scan):
    """Negative control: accept the 8 ms start-up pairs and the extrinsics are visibly wrong."""
    path, prof = scan
    cap = load_capture(path, camera_id="2")
    hdrs = [stereo.decode_pair_header(f.image[0]) for f in cap.frames]
    det = stereo.make_detector(BOARD)

    def run(idx):
        wv, tv = [], []
        for i in idx:
            w, t = stereo.split_halves(cap.frames[i].image, hdrs[i])
            wv.append(stereo.detect(det, BOARD, w, 12))
            tv.append(stereo.detect(det, BOARD, t, 12))
        return stereo.calibrate(wv, tv, (HALF, H), WIDE_H, TELE_H, bootstrap=0)

    gated = run(stereo.select_pairs(hdrs, 500).accepted)
    open_ = run(stereo.select_pairs(hdrs, 1e9).accepted)
    # the offset across the optical axis (the along-axis part follows the focal lengths, see above)
    err = lambda r: np.linalg.norm((np.array(r["tele_from_wide"]["t_m"]) - T_TW)[:2])
    assert err(gated) < 5e-5
    assert err(open_) > 3 * err(gated) and err(open_) > 1e-4, (err(gated), err(open_))


def test_swapped_halves_fail(scan):
    """Negative control: with the halves swapped the right half does not magnify, and calibration refuses."""
    path, _ = scan
    cap = load_capture(path, camera_id="2")
    det = stereo.make_detector(BOARD)
    wv, tv = [], []
    for f in cap.frames[4:]:
        h = stereo.decode_pair_header(f.image[0])
        w, t = stereo.split_halves(f.image, h)
        wv.append(stereo.detect(det, BOARD, t, 12))
        tv.append(stereo.detect(det, BOARD, w, 12))
    r = stereo.calibrate(wv, tv, (HALF, H), TELE_H, WIDE_H, bootstrap=0)
    assert r["ok"] is False and r["checks"]["tele_magnifies"] is False
