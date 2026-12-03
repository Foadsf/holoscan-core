#!/bin/sh
# Runs on the CI host against a booted emulator/device: install the APK, then selftest, probe and (API >= 24)
# a short scan and an on-device reconstruction of it, polling report_<run>.json written by the app; with a fixture
# capture, also a reconstruction of that. Usage: emulator_test.sh <apk> [out-dir] [fixture.mcap]
# Reports live in the app's external files dir (internal files dir when no external storage is mounted); the app
# also logs "report <path> status=<s>" to logcat (tag HoloScan).
set -eu

APK=$1
OUT=${2:-ci-out}
FIXTURE=${3:-}
PKG=io.github.foadsf.holoscan
DIR=/sdcard/Android/data/$PKG/files
mkdir -p "$OUT"

API=$(adb shell getprop ro.build.version.sdk | tr -d '\r')
echo "== API $API"
adb install -r "$APK"
if [ "$API" -ge 23 ]; then adb shell pm grant "$PKG" android.permission.CAMERA; fi
adb shell input keyevent 82 || true
adb shell wm dismiss-keyguard 2>/dev/null || true

# app_cat <file>: the app writes to its external files dir, or to its internal files dir when no external
# storage is mounted (e.g. the API 21 emulator image); the debug APK is debuggable, so run-as can read the latter.
app_cat() {
  adb exec-out "if [ -f $DIR/$1 ]; then cat $DIR/$1; else run-as $PKG cat files/$1; fi" 2>/dev/null
}

# start_action <action> <run_id> [am extras...]; waits for the report and leaves it in $OUT/report_<run>.json
run_action() {
  action=$1; run=$2; shift 2
  adb shell am start -W -n "$PKG/.ScanActivity" --es action "$action" --es run_id "$run" "$@"
  i=0
  while [ "$i" -lt "${POLL_S:-120}" ]; do
    if app_cat "report_$run.json" | tr -d '\r' > "$OUT/report_$run.json" \
       && grep -q '"status"' "$OUT/report_$run.json"; then
      cat "$OUT/report_$run.json"
      return 0
    fi
    i=$((i + 1)); sleep 1
  done
  echo "timeout waiting for report_$run.json"; adb logcat -d -s HoloScan AndroidRuntime:E | tail -50
  echo "--- crash buffer (native crashes)"; adb logcat -d -b crash | tail -60
  return 1
}

# check <report> <python expression over d>
check() {
  python3 - "$1" "$2" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("schema") == "holoscan_core.report/1", d
assert d["status"] == "ok", d.get("errors")
assert eval(sys.argv[2]), (sys.argv[2], d)
print("check ok:", sys.argv[2])
PY
}

# check_ran <report> <python expression over d>: like check, but the action may end in an honest error
check_ran() {
  python3 - "$1" "$2" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("schema") == "holoscan_core.report/1", d
assert eval(sys.argv[2]), (sys.argv[2], d)
print("check ok:", sys.argv[2], "| status", d["status"], d.get("errors"))
PY
}

run_action selftest "st$API"
check "$OUT/report_st$API.json" 'd["action"] == "selftest" and d["native"]["capture_bytes"] > 0'

run_action probe "pr$API"
check "$OUT/report_pr$API.json" 'd["action"] == "probe" and "cameras" in d["device"] and len(d["device"]["sensors"]) >= 0'

if [ "$API" -ge 24 ]; then
  run_action scan "sc$API" --ei duration_ms 3000 --ei width 640 --ei height 480 --ei fps 15
  check "$OUT/report_sc$API.json" 'd["action"] == "scan" and d["frames"] > 0 and d["sensor_events"] >= 0'
  # contract keys added in 0.2.0: honest applied controls, steady gate outcome, configure log, blur counter
  check "$OUT/report_sc$API.json" 'all(k in d["session"]["controls"] for k in ("awb_lock", "ois", "noise_reduction", "edge"))'
  check "$OUT/report_sc$API.json" 'set(("passed", "gyro", "waited_ms")) <= set(d["steady"]) and "ok" in d["camera_configure"]'
  check "$OUT/report_sc$API.json" 'd["blurry_frames"] >= 0 and "lens_distortion" in list(d["device"]["cameras"].values())[0]'
  # held focus (docs/FORMAT.md): every camera reports how focus was held, and a scan report carries warnings
  check "$OUT/report_sc$API.json" 'd["session"]["controls"]["focus"]["mode"] in ("manual", "manual_requested_not_seen", "af_locked", "af_unlocked", "fixed", "unverified") and isinstance(d["warnings"], list)'
  # UNKNOWN camera clocks must carry the offset the host needs to align frames with the IMU
  check "$OUT/report_sc$API.json" 'list(d["device"]["cameras"].values())[0]["timestamp_source"] == "REALTIME" or "camera_clock_offset_ns" in d["session"]'
  # The report names the capture's path. On recent images the shell user may not read Android/data, so fall back
  # to run-as (the debuggable app's own uid can read its external files dir), then to the internal files dir.
  MCAP=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("mcap", ""))' "$OUT/report_sc$API.json")
  [ -n "$MCAP" ] || MCAP="$DIR/scan_sc$API.mcap"
  F="$OUT/scan_sc$API.mcap"
  if ! adb pull "$MCAP" "$F"; then
    echo "adb pull $MCAP failed; trying run-as"
    adb exec-out run-as "$PKG" cat "$MCAP" > "$F" || true
    if [ ! -s "$F" ]; then adb exec-out run-as "$PKG" cat "files/scan_sc$API.mcap" > "$F" || true; fi
  fi
  if [ ! -s "$F" ]; then
    echo "could not read the capture $MCAP"; adb shell ls -l "$(dirname "$MCAP")" || true
    adb shell run-as "$PKG" ls -l files || true
    exit 1
  fi
  ls -l "$F"
  holoscan-core inspect "$OUT/scan_sc$API.mcap"
  # On-device reconstruction (JNI -> holoscan_core::run_recon) of that capture. The emulator's virtual scene may
  # not give a solvable scan, so an honest pipeline error passes; a crash, a missing report or a JNI link error
  # does not. A successful run must have written the mesh exports.
  POLL_S=900 run_action reconstruct "rc$API" --es source_run "sc$API"
  check_ran "$OUT/report_rc$API.json" 'd["action"] == "reconstruct" and d["recon"]["status"] in ("ok", "failed") and len(d["recon"]["stages"]) == 10'
  check_ran "$OUT/report_rc$API.json" '"LinkError" not in json.dumps(d) and "NoSuchMethod" not in json.dumps(d)'
  check_ran "$OUT/report_rc$API.json" 'd["recon"]["status"] != "ok" or (d["recon"]["metrics"]["faces"] > 0 and d["recon"]["mesh_url"].endswith("mesh.glb"))'
  # A solvable capture (twin SM-N950F scan, release fixtures-v1) reconstructed on the device with the bundled
  # sm-n950f profile must succeed and agree with the host reconstruction of the same capture (holoscan_recon:
  # bbox 0.5625 x 0.549 x 0.1785 m, scale 0.3926, 555k faces). Copied in as the app's uid so it can read it.
  if [ -n "$FIXTURE" ] && [ -s "$FIXTURE" ]; then
    D=$(dirname "$MCAP")
    adb push "$FIXTURE" /data/local/tmp/fx.mcap
    adb shell chmod 644 /data/local/tmp/fx.mcap
    adb shell run-as "$PKG" cp /data/local/tmp/fx.mcap "$D/scan_fx$API.mcap" \
      || adb shell cp /data/local/tmp/fx.mcap "$D/scan_fx$API.mcap"
    POLL_S=1800 run_action reconstruct "fx$API" --es source_run "fx$API" --es profile sm-n950f
    check "$OUT/report_fx$API.json" 'd["recon"]["status"] == "ok" and d["recon"]["mesh_url"].endswith("mesh.glb") and d["recon"]["stl_url"].endswith("mesh.stl")'
    check "$OUT/report_fx$API.json" 'd["recon"]["metrics"]["faces"] > 200000 and d["recon"]["metrics"]["reproj_rms_px"] < 1.5'
    check "$OUT/report_fx$API.json" 'abs(d["recon"]["metrics"]["scale"] / 0.3926 - 1) < 0.03'
    check "$OUT/report_fx$API.json" 'all(abs(a / b - 1) < 0.1 for a, b in zip(d["recon"]["metrics"]["bbox_m"], (0.5625, 0.549, 0.1785)))'
    echo "fixture metrics:"; python3 -c 'import json, sys; print(json.dumps(json.load(open(sys.argv[1]))["recon"]["metrics"]))' "$OUT/report_fx$API.json"
    adb shell run-as "$PKG" rm -rf "$D/recon_fx$API" "$D/scan_fx$API.mcap" || true
  fi
else
  echo "scan skipped on API $API (< 24)"
fi
