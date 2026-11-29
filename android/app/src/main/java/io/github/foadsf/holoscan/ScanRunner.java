package io.github.foadsf.holoscan;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.os.Build;
import android.os.Process;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** The holoscan_core actions probe, selftest and scan: each ends by writing report_<run>.json atomically. */
final class ScanRunner {
    private static final int FRAME_SLOTS = 12;
    private static final int SENSOR_QUEUE = 16384;
    private static final byte[] MCAP_MAGIC = {(byte) 0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};

    private final Context ctx;
    private final File dir;

    ScanRunner(Context ctx, File dir) {
        this.ctx = ctx;
        this.dir = dir;
    }

    /** Runs the action and always writes the report. Returns the finished report. */
    JSONObject run(ScanParams p) {
        new File(dir, "report_" + p.runId + ".json").delete(); // a poller must never see a stale report
        JSONObject report = Report.start(p.action, p.runId, appVersion());
        try {
            switch (p.action) {
                case "probe": probe(report); break;
                case "selftest": selfTest(report, p); break;
                case "scan": scan(report, p); break;
                default: Report.error(report, "unknown action " + p.action);
            }
        } catch (Throwable t) {
            Report.error(report, t.toString());
        }
        try {
            File out = Report.write(dir, p.runId, report);
            android.util.Log.i("HoloScan", "report " + out + " status=" + report.optString("status"));
        } catch (IOException e) {
            android.util.Log.e("HoloScan", "report write failed", e);
        }
        return report;
    }

    private String appVersion() {
        try {
            return ctx.getPackageManager().getPackageInfo(ctx.getPackageName(), 0).versionName;
        } catch (PackageManager.NameNotFoundException e) {
            return "unknown";
        }
    }

    private boolean hasCamera() {
        return ctx.checkPermission(Manifest.permission.CAMERA, Process.myPid(), Process.myUid())
                == PackageManager.PERMISSION_GRANTED;
    }

    private void probe(JSONObject report) throws CameraAccessException {
        CameraManager cm = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
        List<String> ids = cm == null ? new ArrayList<String>() : Arrays.asList(cm.getCameraIdList());
        Report.put(report, "device", DeviceInfo.device(ctx, cm, ids, true));
    }

    private void selfTest(JSONObject report, ScanParams p) throws IOException {
        File tmp = new File(ctx.getCacheDir(), "selftest_" + p.runId + ".mcap");
        JSONObject nat = new JSONObject();
        Report.put(report, "native", nat);
        Report.put(nat, "abi_version", NativeCapture.abiVersion());
        long rc = NativeCapture.selfTest(tmp.getAbsolutePath());
        long size = tmp.length();
        Report.put(nat, "capture_rc", rc);
        Report.put(nat, "capture_bytes", size);
        Report.put(nat, "mcap_magic", startsWithMagic(tmp));
        tmp.delete();
        if (rc != 0) Report.error(report, "native capture failed rc=" + rc);
        if (size <= 0) Report.error(report, "selftest capture is empty");
        if (!nat.optBoolean("mcap_magic")) Report.error(report, "selftest capture lacks the MCAP magic");
        JSONObject vk = new JSONObject();
        Report.put(vk, "available", false);
        Report.put(vk, "parity", "skipped");
        Report.put(vk, "error", "Vulkan backend is not built into this app");
        Report.put(report, "vulkan", vk);
    }

    private static boolean startsWithMagic(File f) throws IOException {
        byte[] b = new byte[MCAP_MAGIC.length];
        try (FileInputStream in = new FileInputStream(f)) {
            return in.read(b) == b.length && Arrays.equals(b, MCAP_MAGIC);
        }
    }

    private void scan(JSONObject report, ScanParams p) throws Exception {
        if (!hasCamera()) {
            Report.error(report, "camera permission not granted");
            return;
        }
        CameraManager cm = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
        String id = p.camera != null ? p.camera : defaultCamera(cm);
        if (id == null || !Arrays.asList(cm.getCameraIdList()).contains(id)) {
            Report.error(report, "no camera " + id);
            return;
        }
        CameraCapture cam = new CameraCapture(cm, id, p.width, p.height, p.fps);
        if (preview != null) cam.setPreview(preview);
        if (torchWanted) cam.setTorch(true);
        boolean nativeOpen = false;
        // IMU first: the steady gate and the HUD need gyro history before recording starts
        NativeCapture.startTelemetry(ctx.getPackageName());
        try {
            phase = "opening camera";
            cam.open();
            live = cam;
            Report.put(report, "camera_configure", cam.configureLog());
            phase = "converging AE/AF/AWB";
            cam.convergeAndLock();
            JSONObject device = DeviceInfo.device(ctx, cm, Arrays.asList(id), false);
            JSONObject session = session(p, id, cam);
            File mcap = new File(dir, "scan_" + p.runId + ".mcap");
            nativeOpen = NativeCapture.open(mcap.getAbsolutePath(), id, device.toString(), session.toString(),
                    NativeCapture.nowNs(), p.runId, cam.size().getWidth() * cam.size().getHeight(), FRAME_SLOTS, SENSOR_QUEUE);
            if (!nativeOpen) {
                Report.error(report, "cannot create " + mcap);
                return;
            }
            Report.put(report, "imu", new JSONObject(NativeCapture.startImu(ctx.getPackageName())));
            phase = "hold still";
            Report.put(report, "steady", steadyGate());
            phase = "recording";
            long t0 = System.nanoTime();
            recordStartNs = t0;
            durationMs = p.durationMs;
            // Paused time does not count; frames are not written while paused (the IMU keeps logging, so the
            // gyro integration bridges the gap). stop() ends the recording early.
            long recorded = 0, last = t0, pausedMs = 0;
            int pauses = 0;
            boolean wasPaused = false;
            cam.pairer().setRecording(true);
            while (recorded < p.durationMs && !stopRequested) {
                Thread.sleep(20);
                long now = System.nanoTime();
                boolean pz = paused;
                if (pz) pausedMs += (now - last) / 1_000_000L;
                else recorded += (now - last) / 1_000_000L;
                if (pz != wasPaused) {
                    cam.pairer().setRecording(!pz);
                    if (pz) pauses++;
                    wasPaused = pz;
                }
                last = now;
                recordedMs = recorded;
            }
            cam.pairer().setRecording(false);
            phase = "finishing";
            Report.put(report, "recorded_ms", recorded);
            Report.put(report, "paused_ms", pausedMs);
            Report.put(report, "pauses", pauses);
            Report.put(report, "stopped_early", stopRequested);
            Report.put(report, "torch", cam.torchOn());
            Report.put(report, "mcap", mcap.getAbsolutePath());
            Report.put(report, "device", device);
            Report.put(report, "session", session);
            Report.put(report, "thermal_status_end", thermalStatus());
        } finally {
            live = null;
            cam.close();
            if (nativeOpen) finish(report, cam, p);
            else NativeCapture.stopImu();
            phase = "idle";
        }
    }

    // live state for the HUD (worker thread writes, UI thread reads)
    volatile String phase = "idle";
    volatile CameraCapture live;
    volatile long recordStartNs;
    volatile long recordedMs;
    volatile int durationMs;
    volatile boolean paused;
    private volatile boolean stopRequested, torchWanted;
    private volatile android.view.Surface preview;

    /** Pause/resume only take effect while recording. */
    void setPaused(boolean on) {
        paused = on;
    }

    /** Ends the recording now; the capture is still finalised and reported. */
    void stop() {
        stopRequested = true;
        paused = false;
    }

    /** Torch for this scan; applied at once if the camera is already open. False without a flash unit. */
    boolean setTorch(boolean on) {
        torchWanted = on;
        CameraCapture c = live;
        return c == null || c.setTorch(on);
    }

    boolean torchOn() {
        CameraCapture c = live;
        return c != null ? c.torchOn() : torchWanted;
    }

    /** Optional on-screen preview surface for the next scan. */
    ScanRunner withPreview(android.view.Surface s) {
        preview = s;
        return this;
    }

    static final float STEADY_RAD_S = 0.05f;
    static final long STEADY_HOLD_MS = 500, STEADY_TIMEOUT_MS = 3000;

    /**
     * Waits until the gyro magnitude stays under STEADY_RAD_S for STEADY_HOLD_MS (the IMU bias and the first
     * keyframe both want a still start), up to STEADY_TIMEOUT_MS. Never fails the scan: the outcome is recorded
     * so the host can down-weight a moving start. Skipped without a gyro.
     */
    private JSONObject steadyGate() throws InterruptedException {
        JSONObject o = new JSONObject();
        long start = System.nanoTime();
        boolean passed = false, gyro = false;
        float last = Float.NaN;
        while (elapsedMs(start) < STEADY_TIMEOUT_MS) {
            long now = NativeCapture.nowNs();
            last = NativeCapture.gyroNorm(now - STEADY_HOLD_MS * 1_000_000L, now);
            if (Float.isNaN(last)) {
                if (elapsedMs(start) > 300) break; // no gyro samples at all
            } else {
                gyro = true;
                // the window must be fully covered, not just its last few samples
                float head = NativeCapture.gyroNorm(now - STEADY_HOLD_MS * 1_000_000L, now - (STEADY_HOLD_MS - 50) * 1_000_000L);
                if (!Float.isNaN(head) && last < STEADY_RAD_S) {
                    passed = true;
                    break;
                }
            }
            Thread.sleep(25);
        }
        Report.put(o, "gyro", gyro);
        Report.put(o, "passed", passed);
        Report.put(o, "waited_ms", elapsedMs(start));
        Report.put(o, "threshold_rad_s", STEADY_RAD_S);
        Report.put(o, "hold_ms", STEADY_HOLD_MS);
        Report.put(o, "norm_rad_s", Float.isNaN(last) ? JSONObject.NULL : (Object) (double) last);
        return o;
    }

    private static long elapsedMs(long t0) {
        return (System.nanoTime() - t0) / 1_000_000L;
    }

    /** PowerManager thermal status (API 29+): 0 none ... 6 shutdown; null below 29. Hot phones throttle and drop. */
    private Object thermalStatus() {
        if (Build.VERSION.SDK_INT < 29) return JSONObject.NULL;
        android.os.PowerManager pm = (android.os.PowerManager) ctx.getSystemService(Context.POWER_SERVICE);
        return pm == null ? JSONObject.NULL : (Object) pm.getCurrentThermalStatus();
    }

    private void finish(JSONObject report, CameraCapture cam, ScanParams p) throws org.json.JSONException {
        String stats = NativeCapture.close();
        if (stats == null) {
            Report.error(report, "could not finalise the capture file");
            return;
        }
        JSONObject s = new JSONObject(stats);
        int frames = s.optInt("frames");
        Report.put(report, "frames", frames);
        Report.put(report, "sensor_events", s.optInt("sensor_events"));
        Report.put(report, "dropped_frames", s.optInt("dropped_frames") + cam.pairer().unpairedFrames());
        Report.put(report, "queue_overflows", s.optInt("queue_overflows"));
        Report.put(report, "write_errors", s.optInt("write_errors"));
        Report.put(report, "duration_ms", p.durationMs);
        FramePairer fp = cam.pairer();
        if (fp != null) {
            Report.put(report, "blurry_frames", fp.blurryFrames);
            Report.put(report, "blur_px_limit", FramePairer.BLUR_PX_LIMIT);
            Long off = fp.clockOffsetNs();
            Report.put(report, "camera_clock_offset_ns_final", off == null ? JSONObject.NULL : (Object) off);
        }
        if (frames == 0) Report.error(report, "no frames captured");
        if (s.optInt("write_errors") > 0) Report.error(report, "capture write errors");
    }

    private JSONObject session(ScanParams p, String id, CameraCapture cam) {
        JSONObject s = new JSONObject();
        Report.put(s, "schema", "holoscan_core.session/1");
        Report.put(s, "run_id", p.runId);
        Report.put(s, "camera_id", id);
        Report.put(s, "width", cam.size().getWidth());
        Report.put(s, "height", cam.size().getHeight());
        Report.put(s, "target_fps", p.fps);
        Report.put(s, "duration_ms", p.durationMs);
        JSONArray range = new JSONArray();
        if (cam.fpsRange() != null) range.put(cam.fpsRange().getLower()).put(cam.fpsRange().getUpper());
        Report.put(s, "ae_fps_range", range);
        JSONObject c = new JSONObject();
        Report.put(c, "ae_lock", cam.aeLocked);
        Report.put(c, "af_lock", cam.afLocked);
        Report.put(c, "awb_lock", cam.awbLocked);
        // what the capture results report the HAL applied, not what was requested
        FramePairer fp = cam.pairer();
        Report.put(c, "ois", fp.oisMode == null ? "unknown" : fp.oisMode == 0 ? "off" : "on");
        Report.put(c, "noise_reduction", mode(fp.nrMode, "off", "fast", "high_quality", "minimal", "zero_shutter_lag"));
        Report.put(c, "edge", mode(fp.edgeMode, "off", "fast", "high_quality", "zero_shutter_lag"));
        Report.put(c, "exposure_ns", fp.lastExposureNs);
        Report.put(c, "iso", fp.lastIso);
        Report.put(s, "controls", c);
        Report.put(s, "preview", cam.previewActive());
        Long off = fp.clockOffsetNs();
        // only when the camera clock is UNKNOWN: add to frame t_sensor_ns to land on CLOCK_BOOTTIME (the IMU clock)
        if (off != null) Report.put(s, "camera_clock_offset_ns", off);
        Report.put(s, "thermal_status", thermalStatus());
        return s;
    }

    private static String mode(Integer m, String... names) {
        if (m == null) return "unknown";
        return m >= 0 && m < names.length ? names[m] : "mode_" + m;
    }

    private static String defaultCamera(CameraManager cm) throws CameraAccessException {
        String[] ids = cm.getCameraIdList();
        for (String id : ids) {
            Integer f = cm.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING);
            if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) return id;
        }
        return ids.length > 0 ? ids[0] : null;
    }
}
