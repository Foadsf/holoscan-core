"""Phase-0 flash measurements on a still phone (docs/studies/flash.md): scans with the app's flash extras, pulled and
analysed with holoscan_core.flash. Needs the phone on a stand, aimed at a static scene, and the app installed.

    python tools/ledpulse/phase0.py --serial <adb serial> --work <scratch dir> --out docs/studies/flash/phase0 \
        [--steps alt,lin,lindef,flk,rs] [--ledpulse build/ledpulse/ledpulse]

The rolling-shutter step (rs) needs `adb root` (LineageOS userdebug) and the ledpulse binary (tools/ledpulse/
ledpulse.c, built with the NDK). Captures go to --work (large), summaries to --out. The phone keeps nothing: each
capture and report this script made is deleted from the app's folder after it is pulled (only its own run ids).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from holoscan_core import flash  # noqa: E402
from holoscan_core.capture import load_capture  # noqa: E402

PKG = "io.github.foadsf.holoscan"
FILES = f"/storage/emulated/0/Android/data/{PKG}/files"
# The LED class node (/sys/class/leds/torch-sec1/brightness) is ignored while the camera holds the flash; Samsung's
# camera flash node switches it (measured 2026-12-03, docs/studies/flash.md)
LED = "/sys/class/camera/flash/rear_flash"
PREFIX = "flp0_"


class Phone:
    def __init__(self, serial: str):
        self.serial = serial
        self.exe = shutil.which("adb") or "adb"

    def adb(self, *args: str, timeout: int = 120, check: bool = False) -> subprocess.CompletedProcess:
        r = subprocess.run([self.exe, "-s", self.serial, *args], capture_output=True, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"adb {' '.join(args)}: {r.stdout.strip()} {r.stderr.strip()}")
        return r

    def sh(self, cmd: str, timeout: int = 120) -> str:
        return self.adb("shell", cmd, timeout=timeout).stdout

    def scan(self, run_id: str, extras: dict[str, object], timeout_s: int = 90, during=None) -> dict:
        self.sh(f"rm -f {FILES}/report_{run_id}.json")
        self.sh("input keyevent KEYCODE_WAKEUP")
        args = ["shell", "am", "start", "-n", f"{PKG}/.ScanActivity", "--es", "action", "scan", "--es", "run_id", run_id]
        for k, v in extras.items():
            args += ["--ei" if isinstance(v, int) else "--es", k, str(v)]
        r = self.adb(*args)
        if r.returncode != 0 or "Error" in r.stdout:
            raise RuntimeError(f"am start: {r.stdout} {r.stderr}")
        if during is not None:
            during(run_id)
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            out = self.sh(f"cat {FILES}/report_{run_id}.json 2>/dev/null")
            if out.strip().startswith("{"):
                try:
                    return json.loads(out)
                except json.JSONDecodeError:
                    pass
            time.sleep(1.5)
        raise TimeoutError(f"no report for {run_id}")

    def pull_and_clean(self, run_id: str, rep: dict, work: Path) -> Path:
        local = work / f"scan_{run_id}.mcap"
        self.adb("pull", rep["mcap"], str(local), timeout=900, check=True)
        (work / f"report_{run_id}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        assert run_id.startswith(PREFIX)
        self.sh(f"rm -f {FILES}/scan_{run_id}.mcap {FILES}/report_{run_id}.json")
        return local

    def recording(self, run_id: str, timeout_s: float = 30) -> bool:
        """True once the scan's capture file grows (frames are being written)."""
        t_end, last = time.time() + timeout_s, -1
        while time.time() < t_end:
            out = self.sh(f"stat -c %s {FILES}/scan_{run_id}.mcap 2>/dev/null").strip()
            size = int(out) if out.isdigit() else -1
            if last > 0 and size > last + 2_000_000:
                return True
            last = size
            time.sleep(0.3)
        return False


def run_steps(ph: Phone, steps: list[str], work: Path, out: Path, ledpulse: Path | None) -> dict:
    res: dict[str, object] = {}
    small = {"camera": "0", "width": 640, "height": 480, "fps": 30, "duration_ms": 3000}

    def one(name: str, extras: dict[str, object], analyse) -> None:
        rid = PREFIX + name
        rep = ph.scan(rid, {**small, **extras})
        if rep.get("status") != "ok":
            res[name] = {"error": rep.get("errors"), "flash": rep.get("flash")}
            return
        cap = load_capture(ph.pull_and_clean(rid, rep, work))
        res[name] = {"extras": extras, "report_flash": rep.get("flash"),
                     "period_effective": ((cap.session.get("controls") or {}).get("flash") or {}).get("period"),
                     "exposure": rep.get("session", {}).get("controls", {}).get("exposure"),
                     "analysis": analyse(cap)}
        (out / f"{name}.json").write_text(json.dumps(res[name], indent=1), encoding="utf-8")
        print(name, json.dumps(res[name]["analysis"])[:300], flush=True)

    if "alt" in steps:  # 0.1 per-frame alternation, AE converged then manual
        # Period 2 does not exist: FlashPlan clamps it to 3, so the old alt2_linear step measured period 3 twice.
        # alt3_linear is the same step at the real minimum period, differing from alt3_default only in tonemap.
        one("alt3_linear", {"flash": "interleave", "flash_period": 3, "tonemap": "linear", "duration_ms": 4000},
            flash.alternation)
        one("alt3_default", {"flash": "interleave", "flash_period": 3, "duration_ms": 4000}, flash.alternation)
    if "lin" in steps or "lindef" in steps:  # 0.2 linearity: flash signal against exposure at a fixed ISO
        for tm in (["linear"] if "lin" in steps else []) + (["default"] if "lindef" in steps else []):
            caps = []
            for e_us in (2500, 5000, 10000, 20000):
                name = f"lin_{tm}_e{e_us}"
                ex = {"flash": "interleave", "flash_period": 3, "exposure_us": e_us, "iso": 200}
                if tm == "linear":
                    ex["tonemap"] = "linear"
                one(name, ex, lambda c: {"snr": flash.snr(c), "alternation": flash.alternation(c)})
                p = work / f"scan_{PREFIX}{name}.mcap"
                if p.is_file():
                    caps.append(load_capture(p))
            res[f"linearity_{tm}"] = flash.linearity(caps)
            (out / f"linearity_{tm}.json").write_text(json.dumps(res[f"linearity_{tm}"], indent=1), encoding="utf-8")
            print(f"linearity_{tm}", json.dumps(res[f"linearity_{tm}"])[:400], flush=True)
    if "flk" in steps:  # 0.5 mains flicker with the flash off (no lit band can leak in) at 4, 10 and 20 ms
        for e_us in (4000, 10000, 20000):
            one(f"flk_e{e_us}", {"flash": "off", "tonemap": "linear", "exposure_us": e_us, "iso": 200},
                lambda c: {"flicker": flash.flicker(c)})
    if "rs" in steps:
        res["rs"] = rs_step(ph, work, out, ledpulse)
    return res


RS_SETTINGS = [(200, 0.5), (500, 0.5), (1000, 0.5), (2000, 0.5), (500, 0.25)]
RS_SECONDS = 1.2


def rs_step(ph: Phone, work: Path, out: Path, ledpulse: Path | None) -> dict:
    """0.6: square-wave the LED from root during an unlit scan with a short exposure; fit each setting's row bands."""
    if ledpulse is None or not ledpulse.is_file():
        return {"error": "no ledpulse binary"}
    if ph.sh("id").find("uid=0") < 0:
        return {"error": "adb is not root (run `adb root` on the userdebug build)"}
    ph.adb("push", str(ledpulse), "/data/local/tmp/ledpulse", check=True)
    ph.sh("chmod 755 /data/local/tmp/ledpulse")
    level = 1  # rear_flash: 1 = on, 0 = off
    rid = PREFIX + "rs"
    logs: list[tuple[int, float, str]] = []

    def during(run_id: str) -> None:
        if not ph.recording(run_id):
            return
        time.sleep(1.5)  # unlit reference frames first
        for f, d in RS_SETTINGS:
            log = f"/data/local/tmp/ledpulse_{f}_{int(d * 100)}.log"
            ph.sh(f"/data/local/tmp/ledpulse {LED} {level} {f} {d} {RS_SECONDS} {log}", timeout=30)
            logs.append((f, d, log))
            time.sleep(0.3)

    rep = ph.scan(rid, {"camera": "0", "width": 1280, "height": 720, "fps": 30, "duration_ms": 12000, "flash": "off",
                        "tonemap": "linear", "exposure_us": 100, "iso": 1600}, timeout_s=120, during=during)
    result: dict[str, object] = {"led_node": LED, "on_value": level, "report_flash": rep.get("flash"),
                                 "exposure": rep.get("session", {}).get("controls", {}).get("exposure")}
    if rep.get("status") != "ok":
        result["error"] = rep.get("errors")
        return result
    cap = load_capture(ph.pull_and_clean(rid, rep, work))
    fits = []
    ref_until = None  # LED-off reference: frames before the first pulse train
    for f, d, log in logs:
        local = work / Path(log).name
        ph.adb("pull", log, str(local), check=True)
        ph.sh(f"rm -f {log}")
        try:
            if ref_until is None:
                lg = flash.read_ledlog(local)[1]
                ref_until = float(lg[0, 1]) * 1e-9 - 0.1 if len(lg) else None
            fits.append({"freq_hz": f, "duty": d, **flash.rsbands(cap, local, ref_until_s=ref_until)})
        except Exception as e:  # noqa: BLE001 - recorded as a failed fit
            fits.append({"freq_hz": f, "duty": d, "error": str(e)})
        print("rs", f, d, json.dumps(fits[-1])[:300], flush=True)
    result["fits"] = fits
    (out / "rs.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--serial", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="alt,lin,lindef,flk,rs")
    ap.add_argument("--ledpulse")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    ph = Phone(a.serial)
    if ph.sh("getprop ro.sim3d.twin").strip() == "1":
        print("this is the sim3d twin: phase 0 measures the phone only")
        return 2
    res = run_steps(ph, a.steps.split(","), work, out, Path(a.ledpulse) if a.ledpulse else None)
    print(json.dumps({k: ("error" in v) if isinstance(v, dict) else None for k, v in res.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
