"""Crop-after-mesh vs mask-before-fusion on identical depth maps.

Views come from the phone's trajectory.tum (one pose per frame: global-shutter approximation, the same for both
arms), keyframes/sources from dense.select_keyframes, depth from the native plane sweep + texture mask +
consistency filter (as dense.reconstruct). usage: dense_masked.py recon_dir capture.mcap annotation.json out_dir"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from holoscan_core import native
from holoscan_core import support_plane as sp
from holoscan_core.capture import load_capture
from holoscan_core.dense import _backproject, depth_range, select_keyframes, texture_mask
from holoscan_core.evaluate import read_tum

rdir, mcap, ann_path, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
rec = json.loads((rdir / "recon.json").read_text())
ann = json.loads(ann_path.read_text())
poly, cxy, rad = np.array(ann["footprint_xy"]), np.array(ann["centre_xy"]), ann["table_radius"]
Ki = rec["intrinsics"]
K = (Ki["fx"], Ki["fy"], Ki["cx"], Ki["cy"])
Km = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])
dist = np.array(Ki["dist_opencv_k1k2p1p2k3"])
_, p, R = read_tum(rdir / "trajectory.tum")
focus = sp.focus_point(p, R)
pts, _ = sp.read_ply(rdir / "points.ply")
pts = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 30000), replace=False)]
pr = SimpleNamespace(p_wc=p, R_wc=R, points_w=pts, blur_px=None)
depth_med = float(rec["dense"]["median_depth_m"])
refs, sources = select_keyframes(pr, depth_med)
cache = out / "depths.npz"
cap = load_capture(mcap, camera_id=rec["camera_id"])
H, W = cap.frames[0].image.shape[:2]


def view(i, img=True):
    return native.View(K, np.tile(R[i], (H, 1, 1)), np.tile(p[i], (H, 1)),
                       cv2.undistort(cap.frames[i].image, Km, dist) if img else None, W, H)


T = {}
if cache.is_file():
    z = np.load(cache)
    depths = {int(r): d for r, d in zip(z["refs"], z["depths"])}
    T["sweep_s"] = float(z["sweep_s"])
else:
    t0 = time.perf_counter()
    views, depths = {}, {}
    for r in refs:
        lo, _, hi = depth_range(pr, r)
        views[r] = view(r)
        depths[r] = native.plane_sweep(views[r], [view(k) for k in sources[r]], num_depths=96, depth_min=lo,
                                       depth_max=hi)
        depths[r][~texture_mask(views[r].image)] = 0.0
    raw = {r: depths[r].copy() for r in refs}
    for j, r in enumerate(refs):
        nb = [refs[k] for k in range(max(0, j - 2), min(len(refs), j + 3)) if k != j]
        native.filter_consistency(views[r], depths[r], [views[k] for k in nb], [raw[k] for k in nb], rel_tol=0.01,
                                  min_agree=min(2, len(nb)))
    T["sweep_s"] = time.perf_counter() - t0
    np.savez_compressed(cache, refs=np.array(refs), depths=np.stack([depths[r] for r in refs]), sweep_s=T["sweep_s"])
print(f"{len(refs)} keyframes, depth stage {T['sweep_s']:.1f} s (host CPU)", flush=True)
geo = {r: view(r, img=False) for r in refs}
vox = 0.0015


def fuse(dm):
    t0 = time.perf_counter()
    ts = native.Tsdf(vox, 4 * vox)
    for r in refs:
        ts.integrate(geo[r], dm[r], pixel_step=1, max_depth=3.0 * depth_med)
    t1 = time.perf_counter()
    V, F = ts.extract(min_weight=2.0)
    t2 = time.perf_counter()
    return V.astype(np.float64), F.astype(np.int64), t1 - t0, t2 - t1, ts.block_count()


# ---- arm A: fuse everything, crop after meshing (two-band + isolate)
VA, FA, tfA, teA, bA = fuse(depths)
t0 = time.perf_counter()
plA = sp.gravity_plane(VA[np.unique(FA.ravel())], focus=focus)
tdetA = time.perf_counter() - t0
t0 = time.perf_counter()
keepA = sp.isolate(VA, FA, sp.two_band_crop(VA, FA, plA, focus, tol_in=0.006), focus)
tcropA = time.perf_counter() - t0
base = sp.evaluate_removal(VA, FA, np.ones(len(FA), bool), plA, poly, rad, cxy, table_band=0.025)
mA = sp.evaluate_removal(VA, FA, keepA, plA, poly, rad, cxy, table_band=0.025)
sp.write_ply(out / "A_full.ply", VA, FA)
sp.write_ply(out / "A_crop.ply", *sp.compact(VA, FA[keepA]))

# ---- arm B: plane + footprint from the depth samples, mask, then fuse (plus isolate on the mesh)
res = {"A": {"fuse_s": tfA, "extract_s": teA, "blocks": bA, "faces": len(FA), "detect_s": tdetA, "crop_s": tcropA,
             "plane": plA.to_json(), "metrics": mA, "unmasked_counts": base}}
for name, two in (("B_uniform", False), ("B_two_band", True)):
    t0 = time.perf_counter()
    X = np.concatenate([_backproject(geo[r], depths[r], step=4) for r in refs])
    plB = sp.gravity_plane(X, focus=focus)
    fp = sp.Footprint(X, plB, focus) if two else None
    tdet = time.perf_counter() - t0
    t0 = time.perf_counter()
    dm = {r: depths[r].copy() for r in refs}
    dropped = sum(sp.mask_depth(dm[r], K, geo[r].R, geo[r].C, plB, 0.006, fp, 0.025 if two else None) for r in refs)
    tmask = time.perf_counter() - t0
    valid = sum(int((d > 0).sum()) for d in depths.values())
    VB, FB, tfB, teB, bB = fuse(dm)
    t0 = time.perf_counter()
    keepB = sp.isolate(VB, FB, np.ones(len(FB), bool), focus)
    tiso = time.perf_counter() - t0
    mB = sp.evaluate_removal(VB, FB, keepB, plA, poly, rad, cxy, table_band=0.025)  # same plane/annotation as A
    sp.write_ply(out / f"{name}.ply", *sp.compact(VB, FB[keepB]))
    res[name] = {"detect_s": tdet, "mask_s": tmask, "dropped_frac": dropped / valid, "fuse_s": tfB,
                 "extract_s": teB, "blocks": bB, "faces": len(FB), "isolate_s": tiso, "plane": plB.to_json(),
                 "footprint_m2": None if fp is None else fp.area_m2, "metrics": mB,
                 "plane_vs_A_deg": float(np.degrees(np.arccos(np.clip(plB.n @ plA.n, -1, 1)))),
                 "plane_offset_vs_A_mm": float(1e3 * (plB.d - plA.d))}
(out / "report.json").write_text(json.dumps(res, indent=1))


def kept(m, cls):
    return m[f"{cls}_faces"] - (m[f"{cls}_removed"] if cls == "object" else round(m[f"{cls}_removed_frac"] * m[f"{cls}_faces"]))


bt, bo = base["table_faces"], base["object_faces"]
print("| arm | table faces left (of unmasked) | object faces left (of unmasked) | mesh faces | fuse+extract s | plane/mask/crop s |")
print("|---|---|---|---|---|---|")
print(f"| A crop after | {kept(mA, 'table')} / {bt} | {kept(mA, 'object')} / {bo} | {len(FA)} -> {int(keepA.sum())} | {tfA + teA:.2f} | {tdetA + tcropA:.2f} |")
for name in ("B_uniform", "B_two_band"):
    r = res[name]; m = r["metrics"]
    kt = round((1 - m["table_removed_frac"]) * m["table_faces"]); ko = m["object_faces"] - m["object_removed"]
    print(f"| {name} | {kt} / {bt} | {ko} / {bo} | {r['faces']} -> {m['kept_faces']} | {r['fuse_s'] + r['extract_s']:.2f} | {r['detect_s'] + r['mask_s'] + r['isolate_s']:.2f} |")
print(json.dumps({k: {kk: v[kk] for kk in v if kk.endswith("_s") or kk in ("blocks", "dropped_frac", "plane_vs_A_deg", "plane_offset_vs_A_mm", "footprint_m2")} for k, v in res.items()}, indent=1))
