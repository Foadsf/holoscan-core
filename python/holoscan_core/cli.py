"""holoscan-core command line: inspect | recon | evaluate | twin-e2e.

Exit codes: 0 pass / success, 1 gate failed, 2 usage or input error, 3 inconclusive (missing data)."""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

from . import __version__


def cmd_inspect(a) -> int:
    from .capture import load_capture
    cap = load_capture(a.capture, load_images=False)
    cams: dict[str, int] = {}
    for f in cap.frames:
        cams[f.camera_id] = cams.get(f.camera_id, 0) + 1
    out = {"library": cap.library, "data_crc_ok": cap.data_crc_ok, "summary_crc_ok": cap.summary_crc_ok,
           "frames": cams, "sensors": {str(k): int(len(v)) for k, v in cap.sensors.items()},
           "device": cap.device, "stats": cap.stats, "metadata": cap.metadata}
    if cap.frames:
        h = cap.frames[0].header
        ts = [f.header.t_sensor_ns for f in cap.frames]
        out["first_frame"] = {"width": h.width, "height": h.height, "exposure_ms": h.exposure_ns * 1e-6,
                              "skew_ms": h.rolling_shutter_skew_ns * 1e-6, "calibrated": h.fx > 0,
                              "duration_s": (ts[-1] - ts[0]) * 1e-9}
    print(json.dumps(out, indent=2, default=str))
    return 0 if cap.data_crc_ok is not False else 1


def cmd_recon(a) -> int:
    from .pipeline import run
    s = run(a.capture, a.out, a.profile, a.camera, dense=not a.no_dense)
    print(json.dumps({k: s[k] for k in ("frames", "reproj_rms_px", "scale", "t_d_s", "path_length_m")}, indent=2))
    return 0


def cmd_evaluate(a) -> int:
    from .evaluate import evaluate_dir
    r = evaluate_dir(a.recon, a.gt)
    text = json.dumps(r, indent=2)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    g = r["gate"]
    if g["pass"]:
        return 0
    if any(c.get("pass") is False for c in g["checks"].values()):
        return 1
    return 3 if g["inconclusive"] else 1


def cmd_twin_e2e(a) -> int:
    from .twin_e2e import run_e2e
    return run_e2e(a)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="holoscan-core", description=__doc__)
    ap.add_argument("--version", action="version", version=f"holoscan_core {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect", help="summarise and CRC-check a capture")
    p.add_argument("capture")
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("recon", help="poses + dense reconstruction from a capture")
    p.add_argument("capture")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--profile", help="rig profile JSON (intrinsics when the capture has none)")
    p.add_argument("--camera")
    p.add_argument("--no-dense", action="store_true")
    p.set_defaults(fn=cmd_recon)
    p = sub.add_parser("evaluate", help="compare a recon directory with ground truth (gt.npz)")
    p.add_argument("recon")
    p.add_argument("--gt", required=True)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("twin-e2e", help="scan on the sim3d twin over adb, pull, reconstruct, evaluate")
    p.add_argument("--serial", default="127.0.0.1:5600")
    p.add_argument("--run-id", default="e2e")
    p.add_argument("--duration-ms", type=int, default=6000)
    # 640x480: at 320x240 the per-frame tremor (~0.9 px) is below the tracking noise and the scale gate fails
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--apk", help="install this APK on the twin first (the real app build)")
    p.add_argument("--profile", default=str(Path(__file__).resolve().parents[2] / "profiles" / "sm-n950f.json"))
    p.add_argument("--results", default="results-twin")
    p.add_argument("--timeout-s", type=int, default=1800)
    p.set_defaults(fn=cmd_twin_e2e)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (FileNotFoundError, ValueError, struct.error) as e:
        print(f"holoscan_core: error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        # Keep cv2 / numpy imports lazy so --help/--version/inspect stay fast; still map OpenCV / LinAlgError /
        # NativeUnavailable cleanly to input/environment error exit code 2.
        if (type(e).__module__.startswith("cv2") or type(e).__name__ in ("LinAlgError", "NativeUnavailable")):
            print(f"holoscan_core: error: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
