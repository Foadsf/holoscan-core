"""Phase 1 on the sim3d twin: the same orbit recorded with and without the interleaved flash, each reconstructed by the
native core (holoscan_recon) and scored against ground truth with python/holoscan_core/evaluate.py. The interleaved
capture's lit frames must leave the pose and dense stages (recon.json "flash"), and its result must stay within the
gates of docs/UNITS.md like the plain one. Twin evidence only, never a phone measurement.

    PYTHONPATH=<sim3d/src>:python python docs/studies/flash/scripts/twin_recon.py --work <scratch> --out docs/studies/flash/twin \
        --recon build/core/Release/holoscan_recon.exe
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from holoscan_core.evaluate import evaluate_dir
from holoscan_core.twin_app import (PROFILES_DIR, TWIN_FOCUS_DIOPTERS, camera_clock_offset_ns, device_json,
                                    flash_controls, focus_controls, ground_truth, render_scan, scan_params,
                                    write_capture)


def capture(p: dict, work: Path, name: str, template_root: Path) -> tuple[Path, Path, float]:
    t0 = time.time()
    cam, frames, imu, traj, mesh = render_scan(p)
    t_ref = frames[0][0] - 0.25
    base_ns = 10**12

    def to_boot(t_s):
        return (base_ns + np.round((np.asarray(t_s) - t_ref) * 1e9)).astype(np.int64)

    app = SimpleNamespace(device=SimpleNamespace(profile=SimpleNamespace(root=template_root)))
    dev = device_json(app, p)
    session = {"schema": "holoscan_core.session/1", "run_id": name, "camera_id": p["camera"], "width": p["width"],
               "height": p["height"], "target_fps": p["fps"], "duration_ms": int(p["duration_s"] * 1000),
               "controls": {"ae_lock": True, "af_lock": True, "awb_lock": True,
                            "exposure_ns": int(p["exposure_s"] * 1e9), "iso": p["iso"],
                            "focus": focus_controls(dev.get("model"), p["camera"], TWIN_FOCUS_DIOPTERS),
                            "flash": flash_controls(p)}}
    if dev["cameras"][p["camera"]].get("timestamp_source") != "REALTIME":
        session["camera_clock_offset_ns"] = camera_clock_offset_ns(p)
    mcap = work / f"scan_{name}.mcap"
    write_capture(str(mcap), p, dev, session, name, cam, frames, imu, to_boot)
    gt = ground_truth(p, cam, frames, imu, traj, mesh, to_boot)
    buf = io.BytesIO()
    np.savez_compressed(buf, **gt)
    gt_path = work / f"gt_{name}.npz"
    gt_path.write_bytes(buf.getvalue())
    return mcap, gt_path, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recon", required=True)
    ap.add_argument("--template-root", required=True, help="sim3d/src/sim3d/twin/profiles/SM-N950F")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--duration-ms", type=int, default=6000)
    ap.add_argument("--period", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rerender", action="store_true", help="render even when the work dir has the capture")
    a = ap.parse_args()
    a.recon = str(Path(a.recon).resolve())
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"sim3d_twin": True, "gates": "docs/UNITS.md via evaluate.py, unchanged"}
    base = {"width": a.width, "height": a.height, "duration_ms": a.duration_ms, "seed": a.seed, "camera": "0"}
    for name, extra in (("plain", {}), ("interleave", {"flash": "interleave", "flash_period": a.period})):
        p = scan_params({**base, **extra})
        mcap, gt = work / f"scan_flt_{name}.mcap", work / f"gt_flt_{name}.npz"
        if mcap.is_file() and gt.is_file() and not a.rerender:  # reuse a capture rendered by an earlier run
            t_render = 0.0
        else:
            mcap, gt, t_render = capture(p, work, f"flt_{name}", Path(a.template_root))
        rd = work / f"recon_flt_{name}"
        t0 = time.time()
        r = subprocess.run([a.recon, str(mcap), str(rd), "--camera", "0", "--profile",
                            str(PROFILES_DIR / "sm-n950f.json")], capture_output=True, text=True, check=False)
        entry: dict = {"extras": extra, "render_s": round(t_render, 1), "recon_s": round(time.time() - t0, 1),
                       "recon_rc": r.returncode}
        if r.returncode != 0:
            entry["error"] = (r.stderr.strip().splitlines() or ["?"])[-1]
        else:
            rj = json.loads((rd / "recon.json").read_text(encoding="utf-8"))
            entry.update(frames=rj.get("frames"), flash=rj.get("flash"), evaluation=evaluate_dir(rd, gt))
        res[name] = entry
        print(name, json.dumps(entry)[:600], flush=True)
    (out / "phase1_recon.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
