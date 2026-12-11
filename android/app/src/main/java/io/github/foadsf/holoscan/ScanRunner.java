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
                case "dualprobe": dualProbe(report, p); break;
                case "imulog": imuLog(report, p); break;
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
        // CPU vs GPU plane sweep + SGM: the small size the app's "auto" backend gates on, and a scan-sized one
        JSONArray vk = new JSONArray();
        int[][] sizes = {{160, 120, 64}, {640, 360, 96}};
        for (int[] s : sizes) {
            try {
                vk.put(new JSONObject(NativeCapture.vkSweepSelftest(s[0], s[1], s[2])));
            } catch (Throwable t) {
                JSONObject e = new JSONObject();
                Report.put(e, "error", t.toString());
                vk.put(e);
            }
        }
        Report.put(report, "vulkan_sweep", vk);
    }

    /**
     * Can the rear cameras stream at the same time? Opens every camera in p.camera ("0,2"; default: all back
     * cameras) at p.width x p.height, streams for p.durationMs, and reports per camera the frame rate and, for each
     * later camera, the offset of its frames to the nearest frame of the first camera. Records nothing.
     */
    private void dualProbe(JSONObject report, ScanParams p) throws Exception {
        if (!hasCamera()) {
            Report.error(report, "camera permission not granted");
            return;
        }
        CameraManager cm = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
        List<String> ids = new ArrayList<>();
        if (p.camera != null) {
            for (String s : p.camera.split("[,+ ]")) if (!s.isEmpty()) ids.add(s);
        } else {
            for (String id : cm.getCameraIdList()) {
                Integer f = cm.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING);
                if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) ids.add(id);
            }
        }
        JSONArray conc = new JSONArray();
        if (Build.VERSION.SDK_INT >= 30) {
            for (java.util.Set<String> set : cm.getConcurrentCameraIds()) conc.put(new JSONArray(set));
        }
        Report.put(report, "concurrent_camera_ids_api30", conc);
        List<CameraCapture> cams = new ArrayList<>();
        JSONArray out = new JSONArray();
        Report.put(report, "cameras", out);
        try {
            for (String id : ids) {
                JSONObject o = new JSONObject();
                Report.put(o, "id", id);
                out.put(o);
                CameraCapture c = null;
                try {
                    // The constructor reads the camera's characteristics, which can throw for a bad id as
                    // well as open() can: report it per camera instead of aborting the whole probe (AN-11).
                    c = new CameraCapture(cm, id, p.width, p.height, p.fps);
                    c.recordTimestamps(4096);
                    c.open();
                    cams.add(c);
                    Report.put(o, "opened", true);
                    Report.put(o, "configure", c.configureLog());
                } catch (Exception e) {
                    Report.put(o, "opened", false);
                    Report.put(o, "error", e.toString());
                    if (c != null) c.close();
                }
            }
            long t0 = System.nanoTime();
            int[] start = new int[cams.size()];
            Thread.sleep(800); // warm-up before counting
            for (int i = 0; i < cams.size(); i++) start[i] = cams.get(i).resultCount();
            long tc = System.nanoTime();
            Thread.sleep(Math.max(1000, p.durationMs));
            double secs = (System.nanoTime() - tc) * 1e-9;
            long[] ref = cams.isEmpty() ? new long[0] : cams.get(0).timestamps();
            int k = 0;
            for (int i = 0; i < out.length(); i++) {
                JSONObject o = out.getJSONObject(i);
                if (!o.optBoolean("opened")) continue;
                CameraCapture c = cams.get(k);
                Report.put(o, "size", c.size().getWidth() + "x" + c.size().getHeight());
                Report.put(o, "fps_measured", (c.resultCount() - start[k]) / secs);
                if (k > 0 && ref.length > 0) Report.put(o, "sync_to_first", syncStats(ref, c.timestamps()));
                k++;
            }
            Report.put(report, "streamed_together", cams.size());
            Report.put(report, "elapsed_s", (System.nanoTime() - t0) * 1e-9);
            if (cams.size() < ids.size()) Report.error(report, "only " + cams.size() + " of " + ids.size() + " cameras streamed");
        } finally {
            for (CameraCapture c : cams) c.close();
        }
    }

    /** |offset| of each frame of b to the nearest frame of a (same clock): median, max, and the signed median. */
    static JSONObject syncStats(long[] a, long[] b) {
        JSONObject o = new JSONObject();
        if (a.length == 0 || b.length == 0) return o;
        long[] sorted = a.clone();
        Arrays.sort(sorted);
        double[] abs = new double[b.length], sgn = new double[b.length];
        for (int i = 0; i < b.length; i++) {
            int j = Arrays.binarySearch(sorted, b[i]);
            if (j < 0) j = -j - 1;
            long best = Long.MAX_VALUE;
            for (int q = Math.max(0, j - 1); q <= Math.min(sorted.length - 1, j); q++) {
                if (Math.abs(b[i] - sorted[q]) < Math.abs(best)) best = b[i] - sorted[q];
            }
            sgn[i] = best * 1e-6;
            abs[i] = Math.abs(sgn[i]);
        }
        Arrays.sort(abs);
        Arrays.sort(sgn);
        Report.put(o, "n", b.length);
        Report.put(o, "abs_median_ms", abs[abs.length / 2]);
        Report.put(o, "abs_max_ms", abs[abs.length - 1]);
        Report.put(o, "signed_median_ms", sgn[sgn.length / 2]);
        return o;
    }

    private static boolean startsWithMagic(File f) throws IOException {
        byte[] b = new byte[MCAP_MAGIC.length];
        try (FileInputStream in = new FileInputStream(f)) {
            return in.read(b) == b.length && Arrays.equals(b, MCAP_MAGIC);
        }
    }

    /**
     * IMU-only log (no camera) of every pose sensor at its fastest rate, for an Allan-variance noise model: lay the
     * phone flat and still, run for an hour (duration_ms up to 4 h). Writes imu_<run>.mcap; frames stay 0.
     */
    private void imuLog(JSONObject report, ScanParams p) throws Exception {
        CameraManager cm = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
        JSONObject device = DeviceInfo.device(ctx, cm, new java.util.ArrayList<String>(), false);
        JSONObject session = new JSONObject();
        Report.put(session, "action", "imulog");
        Report.put(session, "run_id", p.runId);
        Report.put(session, "duration_ms", p.durationMs);
        File mcap = new File(dir, "imu_" + p.runId + ".mcap");
        if (!NativeCapture.open(mcap.getAbsolutePath(), "", device.toString(), session.toString(),
                NativeCapture.nowNs(), p.runId, 16, 1, SENSOR_QUEUE)) {
            Report.error(report, "cannot create " + mcap);
            return;
        }
        try {
            JSONObject imu = new JSONObject(NativeCapture.startImu(ctx.getPackageName()));
            Report.put(report, "imu", imu);
            if (!checkImu(report, imu)) return;
            phase = "logging IMU";
            long t0 = System.nanoTime();
            recordStartNs = t0;
            durationMs = p.durationMs;
            while (!stopRequested && (recordedMs = elapsedMs(t0)) < p.durationMs) Thread.sleep(200);
            Report.put(report, "recorded_ms", elapsedMs(t0));
            Report.put(report, "stopped_early", stopRequested);
        } finally {
            String stats = NativeCapture.close();
            phase = "idle";
            if (stats == null) {
                Report.error(report, "could not finalise " + mcap);
            } else {
                JSONObject s = new JSONObject(stats);
                Report.put(report, "sensor_events", s.optInt("sensor_events"));
                Report.put(report, "stats", s);
                Report.put(report, "mcap", mcap.getAbsolutePath());
            }
        }
    }

    private void scan(JSONObject report, ScanParams p) throws Exception {
        if (!hasCamera()) {
            Report.error(report, "camera permission not granted");
            return;
        }
        CameraManager cm = (CameraManager) ctx.getSystemService(Context.CAMERA_SERVICE);
        String monoId = p.camera != null ? p.camera : defaultCamera(cm);
        if (monoId == null || !Arrays.asList(cm.getCameraIdList()).contains(monoId)) {
            Report.error(report, "no camera " + monoId);
            return;
        }
        JSONObject mode = new JSONObject();
        Report.put(report, "capture_mode", mode);
        Report.put(mode, "requested", p.camera != null ? "camera" : "auto");
        // the flash extra overrides the UI's torch choice; interleave runs its own burst (FlashPlan)
        boolean interleave = FlashPlan.INTERLEAVE.equals(p.flash);
        if (FlashPlan.TORCH.equals(p.flash)) torchWanted = true;
        else if (p.flash != null) torchWanted = false;
        CameraCapture cam = null;
        boolean nativeOpen = false;
        // IMU first: the steady gate and the HUD need gyro history before recording starts
        NativeCapture.startTelemetry(ctx.getPackageName());
        try {
            phase = "opening camera";
            // why[0]: reason for the choice; why[1]: the stereo camera id when its stream was accepted
            String[] why = {"camera " + p.camera + " requested", null};
            if (p.camera == null && interleave) {
                why[0] = "flash interleave: recorded on camera " + monoId + ", the first back camera (the flash control of "
                        + "the wide | tele stereo bridge is not measured)";
            } else if (p.camera == null) {
                cam = openStereo(cm, p, mode, why);
                StereoStatus.recordProbe(cam != null, why[0], android.os.SystemClock.elapsedRealtime());
                if (cam == null && stereoExpected(ctx)) captureWarning = StereoStatus.fallbackWarning(why[0]);
            }
            String id = cam != null ? why[1] : monoId;
            if (cam == null) {
                cam = new CameraCapture(cm, monoId, p.width, p.height, p.fps);
                if (preview != null) cam.setPreview(preview);
                configure(cam, p, interleave);
                cam.open();
            }
            Report.put(mode, "camera_id", id);
            Report.put(mode, "reason", why[0]);
            Report.put(report, "camera_configure", cam.configureLog());
            phase = "converging AE/AF/AWB";
            cam.convergeAndLock();
            // Publish the live camera under torchLock (AN-3): setTorch from the UI cannot race the initial
            // torchWanted handoff or leave the torch stuck in the wrong state.
            synchronized (torchLock) {
                if (torchWanted != cam.torchOn()) cam.setTorch(torchWanted);
                live = cam;
            }
            // what the stream is, whatever was asked for: frames carrying the wide | tele pair header are stereo
            FramePairer fp0 = cam.pairer();
            Report.put(mode, "mode", fp0.stereoStream() ? "stereo" : "mono");
            Report.put(mode, "header_frames", fp0.stereoHeaders());
            Report.put(mode, "checked_frames", fp0.stereoChecked());
            JSONObject device = DeviceInfo.device(ctx, cm, Arrays.asList(id), false);
            JSONObject session = session(p, id, cam);
            JSONObject fcal = session.getJSONObject("controls").getJSONObject("focus").optJSONObject("calibration");
            JSONArray warnings = new JSONArray();
            if (fcal != null && fcal.has("warning")) warnings.put(fcal.optString("warning"));
            Report.put(report, "warnings", warnings);
            File mcap = new File(dir, "scan_" + p.runId + ".mcap");
            nativeOpen = NativeCapture.open(mcap.getAbsolutePath(), id, device.toString(), session.toString(),
                    NativeCapture.nowNs(), p.runId,
                    NativeCapture.payloadBytes(cam.size().getWidth(), cam.size().getHeight()), FRAME_SLOTS, SENSOR_QUEUE);
            if (!nativeOpen) {
                Report.error(report, "cannot create " + mcap);
                return;
            }
            JSONObject imu = new JSONObject(NativeCapture.startImu(ctx.getPackageName()));
            Report.put(report, "imu", imu);
            checkImu(report, imu);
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
            Report.put(report, "flash", flashReport(cam));
            Report.put(report, "mcap", mcap.getAbsolutePath());
            Report.put(report, "device", device);
            Report.put(report, "session", session);
            Report.put(report, "thermal_status_end", thermalStatus());
        } finally {
            live = null;
            if (cam != null) cam.close();
            if (nativeOpen) finish(report, cam, p);
            else NativeCapture.stopImu();
            phase = "idle";
        }
    }

    /** Stereo pair headers must show up within this long after camera 2 opens, else the scan falls back to mono. */
    static final long STEREO_WAIT_MS = 2500;

    /**
     * The default scan's stereo attempt. Needs a bundled <model>-stereo profile (the wide and tele halves and the rig,
     * calibrated on this model) and a camera that then delivers wide | tele pairs with their header: on a rooted
     * SM-N950F, camera 2 with android-instruments' camera shim in stereo mode. Returns the opened camera at the
     * profile's stream size (no preview: the stereo bridge configures one stream; the HUD mirrors the frames), or
     * null with the reason in why[0] after closing whatever it opened. why[1] gets the camera id on success.
     */
    private CameraCapture openStereo(CameraManager cm, ScanParams p, JSONObject mode, String[] why) throws Exception {
        String model = Build.MODEL == null ? "" : Build.MODEL;
        String prof = ReconRunner.bundledProfile(ctx, model + "-stereo");
        if (prof.isEmpty()) {
            why[0] = "no stereo calibration for " + model + " (no bundled " + model.toLowerCase(java.util.Locale.US)
                    + "-stereo profile)";
            return null;
        }
        String sid = null;
        int w = 0, h = 0;
        JSONObject cams;
        try {
            cams = new JSONObject(prof).optJSONObject("cameras");
        } catch (org.json.JSONException e) {
            cams = null;
        }
        if (cams != null) {
            for (java.util.Iterator<String> it = cams.keys(); it.hasNext();) {
                String k = it.next();
                JSONObject c = cams.optJSONObject(k);
                if (k.endsWith(".wide") && c != null) {
                    sid = k.substring(0, k.length() - ".wide".length());
                    w = 2 * c.optInt("width");
                    h = c.optInt("height");
                }
            }
        }
        if (sid == null || w <= 0 || h <= 0) {
            why[0] = "the " + model + "-stereo profile has no <camera>.wide entry with a size";
            return null;
        }
        JSONObject probe = new JSONObject();
        Report.put(mode, "stereo_probe", probe);
        Report.put(probe, "camera", sid);
        Report.put(probe, "size", w + "x" + h);
        if (!Arrays.asList(cm.getCameraIdList()).contains(sid)) {
            why[0] = "no camera " + sid + " for the wide | tele stream";
            return null;
        }
        CameraCapture c;
        try {
            // The constructor reads the stereo camera's characteristics: a throw here is a failed stereo
            // attempt, not a failed scan, and must fall back to mono (AN-11).
            c = new CameraCapture(cm, sid, w, h, p.fps);
        } catch (Exception e) {
            why[0] = "camera " + sid + " did not open: " + e.getMessage();
            return null;
        }
        configure(c, p, false);
        long t0 = System.nanoTime();
        try {
            c.open();
            if (c.size().getWidth() != w || c.size().getHeight() != h) {
                why[0] = "camera " + sid + " streams " + c.size().getWidth() + "x" + c.size().getHeight() + ", not " + w + "x" + h;
                Report.put(probe, "configure", c.configureLog());
                c.close();
                return null;
            }
            while (elapsedMs(t0) < STEREO_WAIT_MS && c.pairer().stereoChecked() < FramePairer.STEREO_CHECK_FRAMES) {
                Thread.sleep(20);
            }
        } catch (Exception e) {
            why[0] = "camera " + sid + " did not open: " + e.getMessage();
            Report.put(probe, "configure", c.configureLog());
            c.close();
            return null;
        }
        FramePairer fp = c.pairer();
        Report.put(probe, "checked_frames", fp.stereoChecked());
        Report.put(probe, "header_frames", fp.stereoHeaders());
        Report.put(probe, "waited_ms", elapsedMs(t0));
        if (!fp.stereoStream()) {
            why[0] = "camera " + sid + " gave " + fp.stereoHeaders() + " of " + fp.stereoChecked()
                    + " frames with a wide | tele pair header (needs root and android-instruments' camera shim in stereo mode)";
            c.close();
            return null;
        }
        why[0] = "wide | tele pairs on camera " + sid + " and a bundled " + model + "-stereo calibration";
        why[1] = sid;
        return c;
    }

    /** Torch, exposure, tone curve and flash interleave of a camera before open(). */
    private void configure(CameraCapture c, ScanParams p, boolean interleave) {
        if (torchWanted && !interleave) c.setTorch(true);
        c.setExposureCapUs(p.exposureCapUs);
        c.setManualExposure(p.exposureUs, p.iso);
        c.setLinearTonemap("linear".equals(p.tonemap));
        if (interleave && !c.setFlashInterleave(p.flashPeriod)) c.flashNote = "interleave refused: no flash unit";
    }

    /** session.json controls.flash: what was asked and what ran (the per-frame tallies go to the report). */
    private static JSONObject flashControls(CameraCapture cam) {
        JSONObject o = new JSONObject();
        Report.put(o, "mode", cam.flashPeriod() > 0 ? cam.flashMode : cam.torchOn() ? FlashPlan.TORCH : FlashPlan.OFF);
        Report.put(o, "period", cam.flashPeriod());
        Report.put(o, "lit_phase", 0); // the first request of each burst is the lit one
        Report.put(o, "tonemap_requested", cam.tonemapRequested);
        Report.put(o, "tonemap_reported", cam.tonemapReported);
        if (cam.flashNote != null) Report.put(o, "note", cam.flashNote);
        return o;
    }

    /** The report's flash block: per-frame request/result agreement, FLASH_STATE, and mean luma lit vs unlit. */
    private static JSONObject flashReport(CameraCapture cam) {
        JSONObject o = flashControls(cam);
        FlashPlan.Tally t = cam.pairer().flash;
        synchronized (t) {
            Report.put(o, "frames", t.frames);
            Report.put(o, "lit_requested", t.litRequested);
            Report.put(o, "lit_reported", t.litReported);
            Report.put(o, "request_result_mismatch", t.mismatch);
            Report.put(o, "fired_on_lit", t.firedOnLit);
            Report.put(o, "fired_on_unlit", t.firedOnUnlit);
        }
        Report.put(o, "mean_luma_lit_thirds", bands(cam.pairer().meanLumaBands(1)));
        Report.put(o, "mean_luma_unlit_thirds", bands(cam.pairer().meanLumaBands(0)));
        return o;
    }

    private static Object bands(double[] b) {
        if (b == null) return JSONObject.NULL;
        try {
            JSONArray a = new JSONArray();
            for (double v : b) a.put(Math.round(v * 100) / 100.0);
            return a;
        } catch (org.json.JSONException e) { // put(double) throws on NaN / infinity only
            return JSONObject.NULL;
        }
    }

    /** A bundled <model>-stereo profile ships: the default scan tries wide | tele stereo first. */
    static boolean stereoExpected(Context ctx) {
        return !ReconRunner.bundledProfile(ctx, (Build.MODEL == null ? "" : Build.MODEL) + "-stereo").isEmpty();
    }

    /** The camera id of the stereo profile's "<id>.wide" entry, or null. */
    static String stereoCameraId(Context ctx) {
        try {
            JSONObject cams = new JSONObject(ReconRunner.bundledProfile(ctx, (Build.MODEL == null ? "" : Build.MODEL)
                    + "-stereo")).optJSONObject("cameras");
            if (cams == null) return null;
            for (java.util.Iterator<String> it = cams.keys(); it.hasNext();) {
                String k = it.next();
                if (k.endsWith(".wide")) return k.substring(0, k.length() - ".wide".length());
            }
        } catch (org.json.JSONException e) {
            return null;
        }
        return null;
    }

    // live state for the HUD (worker thread writes, UI thread reads)
    /** Set when a default scan fell back to mono where stereo was expected; shown by the HUD for the whole scan. */
    volatile String captureWarning;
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

    private final Object torchLock = new Object();

    /** Torch for this scan; applied at once if the camera is already open. False without a flash unit. */
    boolean setTorch(boolean on) {
        CameraCapture c;
        synchronized (torchLock) {
            torchWanted = on;
            c = live;
        }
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

    /**
     * A capture without IMU is unrecoverable at reconstruction (no gyro for poses or scale), so a failed sensor
     * queue or a missing gyro must not stay buried inside the "imu" blob (AN-10): it is a report error, loud
     * in report.errors and the status, before any frame is recorded.
     */
    static boolean checkImu(JSONObject report, JSONObject imu) {
        if (imu.has("error") || !imu.optBoolean("queue", true)) {
            Report.error(report, "IMU sensor queue failed (" + imu.optString("error", "no sensor queue")
                    + "): the capture has no gyro/accel and cannot be reconstructed metrically");
            return false;
        } else if (imu.optInt("gyro_type", 0) == 0) {
            Report.error(report, "no gyroscope on this device (gyro_type 0): the capture has no gyro and "
                    + "cannot be reconstructed metrically");
            return false;
        } else if (imu.optInt("accel_type", 0) == 0) {
            Report.error(report, "no accelerometer on this device (accel_type 0): the capture has no accel "
                    + "and cannot be reconstructed metrically");
            return false;
        }
        return true;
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
        JSONObject ex = new JSONObject();
        Report.put(ex, "mode", cam.exposureMode);
        Report.put(ex, "cap_us", p.exposureCapUs);
        Report.put(ex, "ae_exposure_ns", cam.aeExposureNs);
        Report.put(ex, "ae_iso", cam.aeIso);
        if (cam.manualExposureNs > 0) {
            Report.put(ex, "manual_exposure_ns", cam.manualExposureNs);
            Report.put(ex, "manual_iso", cam.manualIso);
            Report.put(ex, "gain_shortfall", cam.gainShortfall);
        }
        if (cam.exposureNote != null) Report.put(ex, "note", cam.exposureNote);
        Report.put(c, "exposure", ex);
        Report.put(c, "focus", focus(cam, id));
        Report.put(c, "flash", flashControls(cam));
        Report.put(s, "controls", c);
        Report.put(s, "preview", cam.previewActive());
        Long off = fp.clockOffsetNs();
        // only when the camera clock is UNKNOWN: add to frame t_sensor_ns to land on CLOCK_BOOTTIME (the IMU clock)
        if (off != null) Report.put(s, "camera_clock_offset_ns", off);
        Report.put(s, "thermal_status", thermalStatus());
        return s;
    }

    /**
     * A held focus further than this from the focus the bundled profile's intrinsics were measured at gets a
     * warning. 1 D is above the 0.8 D error of the Note8's reported AF distance (docs/TRACEABILITY.md), so a smaller
     * gap is not evidence of anything; at 1 D a unit-focusing 4.3 mm lens changes its focal length by about 0.4 %,
     * five standard errors of the measured fx.
     */
    static final double FOCUS_WARN_DIOPTERS = 1.0;

    /** controls.focus of session.json: how focus is held, and how far from the profile's calibration focus. */
    private JSONObject focus(CameraCapture cam, String id) {
        JSONObject f = new JSONObject();
        // a wide | tele stereo stream: the bridge echoes the requested focus and AF off without applying them, so
        // its results cannot show that focus held (mode "unverified", held false; the frames' bit 2 stays clear)
        boolean bridge = cam.pairer().focusUnverified();
        Report.put(f, "mode", bridge ? "unverified" : cam.focusMode);
        Report.put(f, "held", FocusHold.reportedHeld(cam.focusHeld, bridge));
        if (bridge) Report.put(f, "reported_mode", cam.focusMode);
        Report.put(f, "af_diopters", finite(cam.afFocusDiopters));
        Report.put(f, "diopters", finite(cam.focusDiopters));
        Report.put(f, "hold_rule", cam.focusRule == null ? JSONObject.NULL : (Object) cam.focusRule);
        if (bridge) {
            Report.put(f, "note", "the wide | tele stereo bridge reports the requested focus and AF mode back without "
                    + "applying them: whether focus held is not known");
        } else if (cam.focusNote != null) {
            Report.put(f, "note", cam.focusNote);
        }
        String name = ReconRunner.defaultProfileName(ctx);
        String prof = ReconRunner.bundledProfile(ctx, name);
        double cal = Double.NaN;
        try {
            JSONObject cams = prof.isEmpty() ? null : new JSONObject(prof).optJSONObject("cameras");
            JSONObject pc = cams == null ? null : cams.optJSONObject(id);
            if (pc != null) cal = pc.optDouble("focus_diopters", Double.NaN);
        } catch (org.json.JSONException e) {
            cal = Double.NaN;
        }
        if (Double.isNaN(cal)) return f;
        JSONObject k = new JSONObject();
        Report.put(k, "profile", name.toLowerCase(java.util.Locale.US));
        Report.put(k, "focus_diopters", cal);
        boolean held = FocusHold.reportedHeld(cam.focusHeld, bridge);
        double d = held ? cam.focusDiopters : cam.afFocusDiopters;
        if (!Double.isNaN(d)) {
            Report.put(k, "delta_diopters", Math.round((d - cal) * 1000) / 1000.0);
            if (Math.abs(d - cal) > FOCUS_WARN_DIOPTERS) {
                Report.put(k, "warning", String.format(java.util.Locale.US, "focus %s at %.2f D but the %s intrinsics "
                        + "were measured at %.2f D: the focal length may differ from the profile",
                        held ? "held" : "near", d, name.toLowerCase(java.util.Locale.US), cal));
            }
        }
        Report.put(f, "calibration", k);
        return f;
    }

    private static Object finite(float v) {
        return Float.isNaN(v) || Float.isInfinite(v) ? JSONObject.NULL : (Object) (Math.round(v * 1e4) / 1e4);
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
