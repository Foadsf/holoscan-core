"""End-to-end run against the sim3d SM-N950F twin through real adb: scan intent -> report -> pull capture and
ground truth -> recon -> evaluate. Results go to <results>/<run_id>/ and carry a `sim3d_twin` key: they are twin
evidence, never phone measurements."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

PKG = "io.github.foadsf.holoscan"
FILES = f"/storage/emulated/0/Android/data/{PKG}/files"


def _adb(serial: str, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    exe = shutil.which("adb")
    if exe is None:
        raise FileNotFoundError("adb (Android platform-tools) is not on PATH")
    return subprocess.run([exe, "-s", serial, *args], capture_output=True, text=True, timeout=timeout)


def _wait_report(serial: str, run_id: str, timeout_s: int) -> dict | None:
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        r = _adb(serial, "shell", "cat", f"{FILES}/report_{run_id}.json")
        if r.returncode == 0 and r.stdout.strip().startswith("{"):
            try:
                return json.loads(r.stdout)
            except json.JSONDecodeError:
                pass  # still being written
        time.sleep(2.0)
    return None


def run_e2e(a) -> int:
    from .evaluate import evaluate_dir
    from .pipeline import run as recon
    if _adb(a.serial, "shell", "getprop", "ro.sim3d.twin").stdout.strip() != "1":
        print(f"{a.serial} is not the sim3d twin (ro.sim3d.twin != 1); start it with `sim3d twin up`")
        return 3
    out = Path(a.results) / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    if getattr(a, "apk", None):
        r = _adb(a.serial, "install", "-r", "-g", str(a.apk), timeout=300)
        if r.returncode != 0 or "Success" not in r.stdout:
            print(f"adb install {a.apk} failed: {r.stdout.strip()} {r.stderr.strip()}")
            return 2
    if PKG not in _adb(a.serial, "shell", "pm", "list", "packages", PKG).stdout:
        print(f"{PKG} is not installed on {a.serial}; pass --apk android/app/build/outputs/apk/debug/app-debug.apk")
        return 2
    _adb(a.serial, "shell", "rm", "-f", f"{FILES}/report_{a.run_id}.json")
    cmd = ["shell", "am", "start", "-n", f"{PKG}/.ScanActivity", "--es", "action", "scan", "--es", "run_id",
           a.run_id, "--ei", "duration_ms", str(a.duration_ms), "--ei", "width", str(a.width), "--ei", "height",
           str(a.height), "--ei", "fps", str(a.fps), "--ei", "seed", str(a.seed)]
    r = _adb(a.serial, *cmd)
    if r.returncode != 0 or "Error" in r.stdout:
        print(f"am start failed: {r.stdout.strip()} {r.stderr.strip()}")
        return 2
    rep = _wait_report(a.serial, a.run_id, a.timeout_s)
    if rep is None or rep.get("status") != "ok":
        print(f"no successful report within {a.timeout_s} s: {rep}")
        return 3
    for remote, local in ((rep["mcap"], "scan.mcap"), (f"/data/local/tmp/sim3d_gt/{a.run_id}/gt.npz", "gt.npz")):
        if _adb(a.serial, "pull", remote, str(out / local), timeout=600).returncode != 0:
            print(f"adb pull {remote} failed")
            return 3
    (out / "device_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    t0 = time.time()
    summary = recon(out / "scan.mcap", out / "recon", a.profile)
    ev = evaluate_dir(out / "recon", out / "gt.npz")
    result = {"schema": "holoscan_core.e2e/1", "sim3d_twin": rep.get("sim3d_twin", True), "run_id": a.run_id,
              "params": {"duration_ms": a.duration_ms, "width": a.width, "height": a.height, "fps": a.fps,
                         "seed": a.seed},
              "recon_wall_s": round(time.time() - t0, 1), "recon": summary, **ev}
    (out / "e2e.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(ev, indent=2))
    return 0 if ev["gate"]["pass"] else (3 if ev["gate"]["inconclusive"] else 1)
