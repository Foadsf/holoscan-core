package io.github.foadsf.holoscan;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.graphics.Color;
import android.webkit.JavascriptInterface;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.Process;
import android.net.Uri;
import android.util.Base64;
import android.util.Size;
import android.view.Gravity;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.PrintWriter;
import java.io.RandomAccessFile;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Entry point. {@code am start -n io.github.foadsf.holoscan/.ScanActivity --es action scan --es run_id R ...}
 * runs one action headlessly and writes report_R.json; without an action it shows the scanner UI: live preview,
 * a HUD with gyro rate, motion and predicted blur, and a device-report share button.
 */
public class ScanActivity extends Activity {
    private static final int REQ_CAMERA = 1;
    private static final long HUD_PERIOD_MS = 200;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());
    private TextView status, hud;
    private TextureView previewView;
    private android.widget.ImageView mirrorView;
    private WebView web;
    private final ExecutorService reconExec = Executors.newSingleThreadExecutor();
    private volatile ScanRunner running;
    private volatile ReconRunner recon;
    /** Runs submitted to reconExec and not finished yet, in order; the first one is reconstructing. */
    private final java.util.List<String> reconRuns = new java.util.ArrayList<>();
    /** Run ids cancelled before their reconstruction started (AN-14): applied when the run starts. */
    private final java.util.Set<String> cancelledReconRuns = new java.util.HashSet<>();
    /** Deferred exports in flight, keyed by (recon dir, kind): a second tap for the same export while the
     * first is still writing is ignored instead of running the same temp file twice (AN-4a). */
    private final java.util.Set<String> deferredExports = new java.util.HashSet<>();
    private volatile String lastReport, lastReportRun, lastScanRun, lastScanCamera, lastReconDir;
    private volatile boolean discardScan, torchPref;
    /** Aiming preview while the UI is idle; null while a scan or headless action owns the camera. UI thread only. */
    private IdlePreview aim;
    private boolean uiMode, resumed;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        installCrashLog();
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        buildUi();
        if (state == null) handle(getIntent());
        else uiMode = "ui".equals(ScanParams.fromIntent(getIntent()).action);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handle(intent);
    }

    @Override
    protected void onResume() {
        super.onResume();
        resumed = true;
        ui.post(hudTick);
        startAim();
    }

    @Override
    protected void onPause() {
        super.onPause();
        resumed = false;
        ui.removeCallbacks(hudTick);
        stopAim(); // release the camera for other apps while we are in the background
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(requestCode, permissions, results);
        if (requestCode == REQ_CAMERA) startAim();
    }

    /**
     * Opens the aiming preview when the scanner UI is in front, idle, allowed to use the camera and has a
     * surface. It is sized like a UI scan's stream so the picture does not jump when recording starts.
     */
    private void startAim() {
        if (!uiMode || !resumed || aim != null || running != null || !hasCamera() || !previewView.isAvailable()) return;
        ScanParams p = uiScanParams(1000);
        String id = backCamera();
        Surface s = id == null ? null : previewSurface(p);
        if (s == null) return;
        try {
            IdlePreview a = new IdlePreview((CameraManager) getSystemService(Context.CAMERA_SERVICE), id, s, torchPref);
            aim = a;
            a.start();
        } catch (Exception e) {
            android.util.Log.w("HoloScan", "aiming preview unavailable", e);
        }
    }

    /** Closes the aiming preview, blocking until the camera is released. */
    private void stopAim() {
        IdlePreview a = aim;
        aim = null;
        if (a != null) a.close();
    }

    private static ScanParams uiScanParams(int durationMs) {
        return ScanParams.fromIntent(new Intent().putExtra("action", "scan").putExtra("duration_ms", Math.max(1000, durationMs)));
    }

    @Override
    protected void onDestroy() {
        stopAim();
        super.onDestroy();
        worker.shutdown(); // a running action finishes (and writes its report) in the background
        reconExec.shutdown();
    }

    private void handle(Intent intent) {
        ScanParams p = ScanParams.fromIntent(intent);
        if ("ui".equals(p.action)) {
            uiMode = true;
            if (Build.VERSION.SDK_INT >= 23 && !hasCamera()) {
                // API 33+: the reconstruction progress notification needs POST_NOTIFICATIONS to be visible (the
                // foreground service runs either way); asked once, with the camera.
                requestPermissions(Build.VERSION.SDK_INT >= 33
                        ? new String[] {Manifest.permission.CAMERA, Manifest.permission.POST_NOTIFICATIONS}
                        : new String[] {Manifest.permission.CAMERA}, REQ_CAMERA);
            }
            say("ready: hold the phone still at the start, then move slowly around the object");
        } else if ("reconstruct".equals(p.action)) {
            startRecon(p.source != null ? p.source : p.runId, p.camera, p.runId, p.profile, p.accel, p.depth, p.marker);
        } else {
            execute(p, false);
        }
    }

    private boolean hasCamera() {
        return checkPermission(Manifest.permission.CAMERA, Process.myPid(), Process.myUid())
                == PackageManager.PERMISSION_GRANTED;
    }

    private void execute(final ScanParams p, final boolean withPreview) {
        final Context app = getApplicationContext();
        final File dir = filesDir();
        // AN-6: a second headless intent while a scan is running must not clobber `running` — the first scan's
        // completion would clear it for the second, and both scans would fight over the camera. Refuse it.
        if (running != null) {
            say(p.action + " " + p.runId + " refused: a scan is already running");
            try {
                org.json.JSONObject rep = Report.start(p.action, p.runId, appVersionName());
                Report.error(rep, p.action + " refused: a scan is already running");
                Report.write(dir, p.runId, rep);
            } catch (Exception ignored) {
                // the refusal is still logged above; the report is best-effort
            }
            return;
        }
        say(p.action + " " + p.runId + " running");
        final ScanRunner r = new ScanRunner(app, dir);
        discardScan = false;
        if (torchPref) r.setTorch(true);
        if (withPreview) {
            Surface s = previewSurface(p);
            if (s != null) r.withPreview(s);
        }
        running = r;
        final IdlePreview aiming = aim; // the scan opens the camera itself: hand it over first
        aim = null;
        worker.execute(new Runnable() {
            @Override public void run() {
                JSONObject rep;
                try {
                    if (aiming != null) aiming.close();
                    rep = r.run(p);
                } finally {
                    // Clear only by identity (AN-6): a second scan must never be cleared by the first one's finish.
                    if (running == r) running = null;
                }
                runOnUiThread(new Runnable() {
                    @Override public void run() { startAim(); }
                });
                final String json = rep.toString();
                lastReport = json;
                lastReportRun = p.runId;
                say(p.action + " " + p.runId + " " + rep.optString("status") + summary(rep));
                boolean scanned = "scan".equals(p.action) && "ok".equals(rep.optString("status")) && rep.has("mcap");
                if (scanned) {
                    lastScanRun = p.runId;
                    JSONObject ses = rep.optJSONObject("session");
                    lastScanCamera = ses == null ? null : ses.optString("camera_id", null);
                }
                if (scanned && withPreview && !discardScan) { // UI scans reconstruct on the phone straight away
                    final String run = p.runId;
                    runOnUiThread(new Runnable() {
                        @Override public void run() { startRecon(run, lastScanCamera, null, null, null, null, null); }
                    });
                }
                if (web != null) {
                    runOnUiThread(new Runnable() {
                        @Override public void run() {
                            web.evaluateJavascript("window.holoscan_core&&window.holoscan_core.onReport(" + json + ")", null);
                        }
                    });
                }
            }
        });
    }

    private static String summary(JSONObject rep) {
        if (!rep.has("frames")) return "";
        JSONObject cm = rep.optJSONObject("capture_mode");
        String mode = cm == null ? "" : "\n" + ("stereo".equals(cm.optString("mode")) ? "wide + tele stereo" : "one camera")
                + " (camera " + cm.optString("camera_id") + "): " + cm.optString("reason");
        return String.format(Locale.US, "\nframes %d, dropped %d, blurry %d, steady %s", rep.optInt("frames"),
                rep.optInt("dropped_frames"), rep.optInt("blurry_frames"),
                rep.optJSONObject("steady") == null ? "-" : rep.optJSONObject("steady").optBoolean("passed") ? "yes" : "no") + mode;
    }

    /** Preview buffer sized to the YUV stream the scan will pick, so the HAL sees one consistent size pair. */
    private Surface previewSurface(ScanParams p) {
        SurfaceTexture st = previewView.getSurfaceTexture();
        if (st == null) return null;
        try {
            CameraManager cm = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
            String id = p.camera != null ? p.camera : backCamera();
            if (id == null) return null;
            CameraCharacteristics cc = cm.getCameraCharacteristics(id);
            Size s = CameraCapture.nearest(DeviceInfo.yuvSizeArray(cc), p.width, p.height);
            st.setDefaultBufferSize(s.getWidth(), s.getHeight());
            Integer so = cc.get(CameraCharacteristics.SENSOR_ORIENTATION);
            previewBuffer = s;
            previewSensorDeg = so == null ? 90 : so;
            fitPreview();
            return new Surface(st);
        } catch (Exception e) {
            return null; // scan still runs YUV-only
        }
    }

    private Size previewBuffer;
    private int previewSensorDeg = 90;

    /**
     * Shows the camera picture undistorted, filling the view and cropping the overflow (TextureView would stretch
     * the buffer to the view). The camera already rotates TextureView buffers by the sensor orientation for the
     * device's natural orientation; for a rotated display the picture is turned back as in Camera2Basic.
     */
    private void fitPreview() {
        Size b = previewBuffer;
        float vw = previewView.getWidth(), vh = previewView.getHeight();
        if (b == null || vw <= 0 || vh <= 0) return;
        int rot = getWindowManager().getDefaultDisplay().getRotation();
        float cx = vw / 2f, cy = vh / 2f;
        android.graphics.Matrix m = new android.graphics.Matrix();
        if (rot == Surface.ROTATION_90 || rot == Surface.ROTATION_270) {
            android.graphics.RectF view = new android.graphics.RectF(0, 0, vw, vh);
            android.graphics.RectF buf = new android.graphics.RectF(0, 0, b.getHeight(), b.getWidth());
            buf.offset(cx - buf.centerX(), cy - buf.centerY());
            m.setRectToRect(view, buf, android.graphics.Matrix.ScaleToFit.FILL);
            float k = Math.max(vh / b.getHeight(), vw / b.getWidth());
            m.postScale(k, k, cx, cy);
            m.postRotate(90 * (rot - 2), cx, cy);
        } else {
            boolean sideways = previewSensorDeg % 180 != 0; // buffer arrives rotated to portrait
            float content = sideways ? (float) b.getHeight() / b.getWidth() : (float) b.getWidth() / b.getHeight();
            if (vw / vh > content) m.setScale(1f, (vw / content) / vh, cx, cy);
            else m.setScale((vh * content) / vw, 1f, cx, cy);
            if (rot == Surface.ROTATION_180) m.postRotate(180, cx, cy);
        }
        previewView.setTransform(m);
    }

    /** First back-facing camera id (the one a scan without --es camera uses), or null. */
    private String backCamera() {
        try {
            CameraManager cm = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
            for (String c : cm.getCameraIdList()) {
                Integer f = cm.getCameraCharacteristics(c).get(CameraCharacteristics.LENS_FACING);
                if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) return c;
            }
        } catch (Exception ignored) {
            // no camera service: no preview
        }
        return null;
    }

    private final Runnable hudTick = new Runnable() {
        @Override public void run() {
            updateMirror();
            if (web != null) {
                web.evaluateJavascript("window.holoscan_core&&window.holoscan_core.onTelemetry(" + telemetry() + ")", null);
            } else {
                hud.setText(hudText());
            }
            ui.postDelayed(this, HUD_PERIOD_MS);
        }
    };

    /** Shows the recorded frames while a scan runs on a camera that gives no preview stream (FramePairer.thumb). */
    private void updateMirror() {
        ScanRunner r = running;
        CameraCapture cam = r == null ? null : r.live;
        FramePairer fp = cam == null ? null : cam.pairer();
        android.graphics.Bitmap b = fp == null || cam.previewActive() ? null : fp.thumb;
        if (b != null) {
            mirrorView.setImageBitmap(b);
            mirrorView.setVisibility(View.VISIBLE);
        } else if (r == null && mirrorView.getVisibility() != View.GONE) {
            mirrorView.setImageBitmap(null);
            mirrorView.setVisibility(View.GONE);
        }
    }

    /** The JSON the web UI's holoscan_core.onTelemetry() consumes (see assets/scanner_ui.html). */
    private String telemetry() {
        JSONObject t = new JSONObject();
        ScanRunner r = running;
        Report.put(t, "phase", r == null ? "idle" : r.phase);
        Report.put(t, "blur_limit_px", FramePairer.BLUR_PX_LIMIT);
        Report.put(t, "steady_threshold_rad_s", ScanRunner.STEADY_RAD_S);
        if (r != null && r.captureWarning != null) Report.put(t, "capture_warning", r.captureWarning);
        if (r != null) {
            try {
                JSONObject imu = new JSONObject(NativeCapture.imuStats());
                Report.put(t, "gyro_hz", imu.optDouble("gyro_hz"));
                if (!imu.isNull("norm_rad_s")) Report.put(t, "w_rad_s", imu.optDouble("norm_rad_s"));
            } catch (Exception | UnsatisfiedLinkError ignored) {
                // native lib not loaded yet
            }
            CameraCapture cam = r.live;
            FramePairer fp = cam == null ? null : cam.pairer();
            if (fp != null) {
                Report.put(t, "exposure_ms", fp.lastExposureNs * 1e-6);
                Report.put(t, "iso", fp.lastIso);
                if (!Float.isNaN(fp.lastBlurPx)) Report.put(t, "blur_px", (double) fp.lastBlurPx);
                Report.put(t, "blurry_frames", fp.blurryFrames);
                Report.put(t, "preview", cam.previewActive());
            }
            if ("recording".equals(r.phase)) {
                Report.put(t, "recording_ms", r.recordedMs);
                if (r.paused) Report.put(t, "state", "paused");
            }
            Report.put(t, "duration_ms", r.durationMs);
            Report.put(t, "flash", cam != null && cam.flashPeriod() > 0 ? FlashPlan.INTERLEAVE : r.torchOn() ? "torch" : "off");
        } else {
            Report.put(t, "flash", torchPref ? "torch" : "off");
        }
        Report.put(t, "thermal", ReconRunner.thermalName(ReconRunner.thermalStatus(this)));
        Report.put(t, "reconstructing", recon != null);
        return t.toString();
    }

    /** window.Android in the web UI. Calls arrive on a WebView binder thread. */
    private final class Bridge {
        @JavascriptInterface public void startScan(final int durationMs) {
            runOnUiThread(new Runnable() {
                @Override public void run() {
                    if (running != null) return;
                    Intent i = new Intent().putExtra("action", "scan").putExtra("duration_ms", Math.max(1000, durationMs));
                    execute(ScanParams.fromIntent(i), true);
                }
            });
        }

        @JavascriptInterface public void deviceReport() {
            runOnUiThread(new Runnable() {
                @Override public void run() {
                    if (running == null) execute(ScanParams.fromIntent(new Intent().putExtra("action", "probe")), false);
                }
            });
        }

        @JavascriptInterface public void share() {
            runOnUiThread(new Runnable() {
                @Override public void run() { shareLastReport(); }
            });
        }

        /** The page calls this when the WebView is too old for its CSS (Chromium < 49): swap to the native UI. */
        @JavascriptInterface public void nativeUi() {
            runOnUiThread(new Runnable() {
                @Override public void run() {
                    if (web == null) return;
                    FrameLayout frame = (FrameLayout) web.getParent();
                    frame.removeView(web);
                    web.destroy();
                    web = null;
                    buildNativeUi(frame);
                }
            });
        }

        @JavascriptInterface public void pauseScan() {
            ScanRunner r = running;
            if (r != null) r.setPaused(true);
        }

        @JavascriptInterface public void resumeScan() {
            ScanRunner r = running;
            if (r != null) r.setPaused(false);
        }

        /** Ends the current recording and skips its reconstruction (the capture file stays on disk). */
        @JavascriptInterface public void resetScan() {
            ScanRunner r = running;
            if (r == null) return;
            discardScan = true;
            r.stop();
        }

        /**
         * "off" or "torch". The interleaved flash (lit/unlit frames) is an opt-in measurement mode, started with the
         * scan intent's flash=interleave extra only; the UI refuses it.
         */
        @JavascriptInterface public void setFlash(String mode) {
            final boolean on = "torch".equals(mode);
            if (!on && !"off".equals(mode)) {
                toastJs("flash mode '" + mode + "' is not implemented on this build");
                return;
            }
            torchPref = on;
            ScanRunner r = running;
            if (r != null && !r.setTorch(on)) toastJs("this camera has no flash unit");
            if (r == null) {
                runOnUiThread(new Runnable() {
                    @Override public void run() {
                        IdlePreview a = aim;
                        if (a != null && !a.setTorch(on)) toastJs("this camera has no flash unit");
                    }
                });
            }
        }

        @JavascriptInterface public void reconstruct() {
            runOnUiThread(new Runnable() {
                @Override public void run() {
                    if (running != null) { toastJs("finish the scan first"); return; }
                    if (lastScanRun == null) { toastJs("no capture yet: run a scan first"); return; }
                    startRecon(lastScanRun, lastScanCamera, null, null, null, null, null);
                }
            });
        }

        @JavascriptInterface public void cancelRecon() {
            // Single lock (reconRuns) serializes cancelRecon against run start/finish (AN-14): a preempted cancel
            // cannot poison the next run, and a just-finished run cannot linger in cancelledReconRuns.
            synchronized (reconRuns) {
                if (recon != null) {
                    recon.cancel();
                } else if (!reconRuns.isEmpty()) {
                    cancelledReconRuns.add(reconRuns.get(0));
                }
            }
        }

        /** kind: glb, ply, stl, points_step, mcap or report. Opens the share sheet with a read grant for that one file. */
        @JavascriptInterface public void exportFile(final String kind) {
            runOnUiThread(new Runnable() {
                @Override public void run() { shareOutput(kind); }
            });
        }

        /** Size in bytes of an output under the app's files dir (relative path), or -1. */
        @JavascriptInterface public long fileSize(String rel) {
            File f = output(rel);
            return f == null ? -1 : f.length();
        }

        /** Base64 of up to 4 MiB of an output file from offset; "" on error. Lets the viewer load meshes offline. */
        @JavascriptInterface public String readFileChunk(String rel, long offset, int length) {
            File f = output(rel);
            if (f == null || offset < 0 || length <= 0) return "";
            int n = (int) Math.min(Math.min(length, 4 << 20), Math.max(0, f.length() - offset));
            byte[] b = new byte[n];
            try (RandomAccessFile raf = new RandomAccessFile(f, "r")) {
                raf.seek(offset);
                raf.readFully(b);
            } catch (Exception e) {
                return "";
            }
            return Base64.encodeToString(b, Base64.NO_WRAP);
        }

        /** The bundled rig profile for this phone (profiles/<model>-measured.json, else <model>.json), or "". */
        @JavascriptInterface public String rigProfile() {
            return ReconRunner.bundledProfile(ScanActivity.this);
        }

        /** Before a scan: will the default scan be wide | tele stereo? (StereoStatus; no camera is opened.) */
    @JavascriptInterface public String stereoStatus() {
        String id = ScanRunner.stereoCameraId(ScanActivity.this);
        boolean present = false;
        try {
            android.hardware.camera2.CameraManager cm =
                    (android.hardware.camera2.CameraManager) ScanActivity.this.getSystemService(CAMERA_SERVICE);
            present = id != null && cm != null && java.util.Arrays.asList(cm.getCameraIdList()).contains(id);
        } catch (Exception e) {
            present = false;
        }
        return StereoStatus.current(ScanRunner.stereoExpected(ScanActivity.this), id, present,
                android.os.SystemClock.elapsedRealtime()).toString();
    }

    @JavascriptInterface public String lastReport() {
            String r = lastReport;
            return r == null ? "" : r;
        }

        /** Every scan_<run>.mcap in the files dir, newest first, as a JSON array (see ScanLibrary.entry). */
        @JavascriptInterface public String listScans() {
            return ScanLibrary.list(filesDir(), reconSnapshot()).toString();
        }

        /**
         * Makes a scan on disk the current one, for the 3D Model view, exports and Reconstruct. Returns its list
         * entry plus "report" (report_<run>.json) and "recon_done" (recon_<run>/status.json) when present, or "".
         */
        @JavascriptInterface public String selectScan(String run) {
            JSONObject e = selectStoredScan(run);
            return e == null ? "" : e.toString();
        }

        /** The run the exports and Reconstruct act on, or "". */
        @JavascriptInterface public String currentScan() {
            String r = lastScanRun;
            return r == null ? "" : r;
        }

        @JavascriptInterface public String appVersion() {
            try {
                return getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
            } catch (PackageManager.NameNotFoundException e) {
                return "unknown";
            }
        }
    }

    /**
     * Reconstructs scan_<run>.mcap into recon_<run>/ on the recon thread, streaming progress to the web UI. With a
     * headlessRunId (adb: --es action reconstruct --es run_id R --es source_run S [--es profile sm-n950f]) it also
     * writes report_R.json. profile names a bundled rig profile (null = this phone's model).
     */
    private void startRecon(final String run, final String camera, final String headlessRunId, final String profile,
                            final String accel, final String depth, final org.json.JSONObject marker) {
        final File dir = filesDir();
        if (headlessRunId != null) new File(dir, "report_" + headlessRunId + ".json").delete();
        final File mcap = new File(dir, "scan_" + run + ".mcap");
        if (!mcap.isFile()) {
            String err = "no capture " + mcap.getName();
            toastJs(err);
            if (headlessRunId != null) writeReconReport(headlessRunId, run, null, err);
            return;
        }
        // reconExec is single-threaded, so it is the queue: a scan made while another reconstructs waits its turn
        // instead of being dropped. A request for a run that is already waiting or running is not queued twice
        // (AN-15: this holds for headless requests too, not just UI ones).
        final int ahead;
        boolean alreadyQueued = false;
        synchronized (reconRuns) {
            if (reconRuns.contains(run)) {
                alreadyQueued = true;
                ahead = 0;
            } else {
                cancelledReconRuns.remove(run);
                ahead = reconRuns.size();
                reconRuns.add(run);
                // Held while the queue is non-empty, so a locked phone keeps the big cores (see ReconService). Started
                // here, while the activity is in front, because API 31+ refuses foreground-service starts from the
                // background. Inside the lock so a start cannot overtake the stop of the previous queue.
                ReconService.begin(getApplicationContext(), ahead > 0 ? run + ": queued" : run + ": starting");
            }
        }
        if (alreadyQueued) {
            String err = "reconstruction of " + run + " is already queued";
            toastJs(err);
            if (headlessRunId != null) writeReconReport(headlessRunId, run, null, err);
            return;
        }
        if (ahead > 0) {
            say("reconstruction " + run + " queued behind " + ahead);
            toastJs("reconstruction queued: " + ahead + " ahead");
            // progress events only come at stage changes; show the new queue length now
            js("onReconQueued", "{\"run\":" + JSONObject.quote(run) + ",\"queued\":" + ahead + "}");
        }
        final File out = new File(dir, "recon_" + run);
        reconExec.execute(new Runnable() {
            @Override public void run() {
                final ReconRunner rr = new ReconRunner(getApplicationContext(), new ReconRunner.Sink() {
                    @Override public void progress(JSONObject p) {
                        try {
                            p.put("run", run);
                            p.put("queued", reconQueued());
                        } catch (org.json.JSONException ignored) {
                            // progress still goes out without the queue fields
                        }
                        js("onReconProgress", p.toString());
                        String msg = p.optString("message");
                        ReconService.progress(getApplicationContext(), run + ": " + p.optString("stage")
                                + (msg.isEmpty() ? "" : " (" + msg + ")"), p.optDouble("fraction", 0));
                    }
                });
                synchronized (reconRuns) {
                    recon = rr;
                    // A cancel recorded while this run was queued (AN-14) is applied here via Java-only markCancelled()
                    // so it does not touch the global native cancel flag.
                    if (cancelledReconRuns.remove(run)) rr.markCancelled();
                }
                say("reconstructing " + run);
                JSONObject done;
                final int waiting;
                try {
                    done = rr.run(mcap, out, camera, profile, accel, depth, marker);
                } finally {
                    synchronized (reconRuns) {
                        recon = null;
                        NativeCapture.clearReconCancel();
                        reconRuns.remove(run);
                        waiting = reconRuns.size(); // none of these has started yet
                        if (waiting == 0) ReconService.end(getApplicationContext());
                    }
                }
                // exports follow the current scan: a queued run finishing does not take them from another selected scan
                String cur = lastScanRun;
                if ("ok".equals(done.optString("status")) && (cur == null || cur.equals(run))) lastReconDir = out.getName();
                say("reconstruction " + run + " " + done.optString("status") + " " + done.optString("error"));
                if (headlessRunId != null) writeReconReport(headlessRunId, run, done, null);
                try {
                    done.put("run", run);
                    done.put("queued", waiting);
                } catch (org.json.JSONException ignored) {
                    // the UI copes without the queue fields
                }
                js("onReconDone", done.toString());
            }
        });
    }

    /** Reconstructions waiting behind the running one. */
    private int reconQueued() {
        synchronized (reconRuns) {
            return Math.max(0, reconRuns.size() - 1);
        }
    }

    /** Runs waiting for or in reconstruction, in order; the first one is reconstructing. */
    private java.util.List<String> reconSnapshot() {
        synchronized (reconRuns) {
            return new java.util.ArrayList<>(reconRuns);
        }
    }

    /**
     * Makes scan_<run>.mcap on disk the current scan: the 3D Model view, the exports and Reconstruct then act on it,
     * as if it had just been recorded. Reads only. Returns the list entry with "report" and "recon_done" (the
     * status.json object) added when they exist, or null if there is no such capture.
     */
    private JSONObject selectStoredScan(String run) {
        File dir = filesDir();
        JSONObject e = ScanLibrary.entry(dir, run, reconSnapshot());
        if (e == null) return null;
        JSONObject rep = ScanLibrary.report(dir, run);
        JSONObject st = ScanLibrary.reconStatus(dir, run);
        JSONObject rc = e.optJSONObject("recon");
        boolean done = rc != null && "done".equals(rc.optString("state"));
        JSONObject ses = rep == null ? null : rep.optJSONObject("session");
        lastScanRun = run;
        lastScanCamera = ses == null ? null : ses.optString("camera_id", null);
        lastReconDir = done ? "recon_" + run : null;
        if (rep != null) {
            lastReport = rep.toString();
            lastReportRun = run;
            Report.put(e, "report", rep);
        } else {
            lastReportRun = null; // the report export must not share another scan's report
        }
        if (st != null) Report.put(e, "recon_done", st);
        return e;
    }

    private void writeReconReport(String runId, String source, JSONObject done, String error) {
        JSONObject rep = Report.start("reconstruct", runId, appVersionName());
        Report.put(rep, "source_run", source);
        if (done != null) {
            Report.put(rep, "recon", done);
            if (!"ok".equals(done.optString("status"))) Report.error(rep, done.optString("error", "reconstruction failed"));
        }
        if (error != null) Report.error(rep, error);
        try {
            Report.write(filesDir(), runId, rep);
        } catch (java.io.IOException e) {
            android.util.Log.e("HoloScan", "report write failed", e);
        }
        lastReport = rep.toString();
        lastReportRun = runId;
    }

    private String appVersionName() {
        try {
            return getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
        } catch (PackageManager.NameNotFoundException e) {
            return "unknown";
        }
    }

    /** A file under the app's files dir by relative path; null if missing or outside it. */
    private File output(String rel) {
        if (rel == null || rel.isEmpty()) return null;
        File root = filesDir(), f = new File(root, rel);
        try {
            return ExportProvider.relative(root, f) != null && f.isFile() ? f : null;
        } catch (java.io.IOException e) {
            return null;
        }
    }

    private void shareOutput(String kind) {
        String rel;
        String rd = lastReconDir;
        switch (kind == null ? "" : kind) {
            case "glb": rel = rd == null ? null : rd + "/mesh.glb"; break;
            case "ply": rel = rd == null ? null : rd + "/mesh.ply"; break;
            case "stl": rel = rd == null ? null : rd + "/mesh.stl"; break;
            case "points_step": rel = rd == null ? null : rd + "/points.step"; break;
            case "mcap": rel = lastScanRun == null ? null : "scan_" + lastScanRun + ".mcap"; break;
            case "report": rel = lastReportRun == null ? null : "report_" + lastReportRun + ".json"; break;
            default: toastJs("unknown export " + kind); return;
        }
        File f = output(rel);
        if (f == null && rd != null && ("stl".equals(kind) || "points_step".equals(kind))) {
            makeDeferredThenShare(kind, rd, rel);  // reconstructions defer these two (ReconRunner "defer_exports")
            return;
        }
        if (f == null) {
            toastJs("nothing to export yet for " + kind);
            return;
        }
        share(f);
    }

    /**
     * Writes mesh.stl (from mesh.ply) or points.step (from points.ply) of reconstruction dir rd off the UI thread,
     * then opens the share sheet for it. The bytes are those the reconstruction would have written.
     */
    private void makeDeferredThenShare(final String kind, final String rd, final String rel) {
        final String key = rd + "\0" + kind;
        synchronized (deferredExports) {
            // A second tap while the first export is still writing would run the same temp file twice (AN-4a):
            // ignore it; the first tap's share sheet is already coming.
            if (!deferredExports.add(key)) { toastJs("export already in progress"); return; }
        }
        final File dir = new File(filesDir(), rd);
        toastJs("preparing " + ("stl".equals(kind) ? "mesh.stl" : "points.step") + "...");
        new Thread(new Runnable() {
            @Override public void run() {
                final String err;
                try {
                    err = NativeCapture.writeDeferredExport(dir.getAbsolutePath(), "stl".equals(kind) ? "stl" : "step");
                } finally {
                    synchronized (deferredExports) { deferredExports.remove(key); }
                }
                runOnUiThread(new Runnable() {
                    @Override public void run() {
                        File f = output(rel);
                        if (!err.isEmpty() || f == null) toastJs("export failed: " + (err.isEmpty() ? "no file" : err));
                        else share(f);
                    }
                });
            }
        }, "deferred-export").start();
    }

    private void share(File f) {
        try {
            Uri uri = ExportProvider.uriFor(filesDir(), f);
            Intent send = new Intent(Intent.ACTION_SEND).setType(ExportProvider.mimeFor(f.getName()))
                    .putExtra(Intent.EXTRA_STREAM, uri)
                    .putExtra(Intent.EXTRA_SUBJECT, "holoscan_core " + f.getName())
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            send.setClipData(ClipData.newRawUri(f.getName(), uri));
            startActivity(Intent.createChooser(send, "Export " + f.getName()));
        } catch (Exception e) {
            toastJs("export failed: " + e.getMessage());
        }
    }

    /** Calls window.holoscan_core.<fn>(json) on the UI thread; no-op without the web UI. */
    private void js(final String fn, final String json) {
        runOnUiThread(new Runnable() {
            @Override public void run() {
                if (web != null) web.evaluateJavascript("window.holoscan_core&&window.holoscan_core." + fn + "(" + json + ")", null);
            }
        });
    }

    private void toastJs(String msg) {
        say(msg);
        js("toast", JSONObject.quote(msg));
    }

    private String hudText() {
        ScanRunner r = running;
        if (r == null) return "";
        StringBuilder b = new StringBuilder(r.phase);
        if (r.captureWarning != null) b.append("\n").append(r.captureWarning);
        try {
            JSONObject imu = new JSONObject(NativeCapture.imuStats());
            b.append(String.format(Locale.US, "\ngyro %.0f Hz  |w| %.3f rad/s", imu.optDouble("gyro_hz"),
                    imu.optDouble("norm_rad_s", Double.NaN)));
        } catch (Exception | UnsatisfiedLinkError ignored) {
            // native lib not loaded yet
        }
        CameraCapture cam = r.live;
        FramePairer fp = cam == null ? null : cam.pairer();
        if (fp != null) {
            b.append(String.format(Locale.US, "\nexp %.1f ms  ISO %d  blur %.2f px  blurry %d",
                    fp.lastExposureNs * 1e-6, fp.lastIso, fp.lastBlurPx, fp.blurryFrames));
            if ("recording".equals(r.phase) && fp.lastBlurPx > FramePairer.BLUR_PX_LIMIT) b.append("\nSLOW DOWN");
            if ("hold still".equals(r.phase)) b.append("\nHOLD STILL");
            if (!cam.previewActive()) b.append("\n(preview unavailable on this camera: YUV only)");
        }
        return b.toString();
    }

    private File filesDir() {
        File d = getExternalFilesDir(null);
        return d != null ? d : getFilesDir();
    }

    /** Camera preview underneath; the web UI (assets/scanner_ui.html) on top, or the plain native UI without it. */
    private void buildUi() {
        FrameLayout frame = new FrameLayout(this);
        frame.setBackgroundColor(Color.BLACK);
        previewView = new TextureView(this);
        previewView.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            @Override public void onSurfaceTextureAvailable(SurfaceTexture st, int w, int h) { startAim(); }
            @Override public void onSurfaceTextureSizeChanged(SurfaceTexture st, int w, int h) { fitPreview(); }
            @Override public boolean onSurfaceTextureDestroyed(SurfaceTexture st) {
                stopAim();
                return true;
            }
            @Override public void onSurfaceTextureUpdated(SurfaceTexture st) { }
        });
        frame.addView(previewView,new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));
        mirrorView = new android.widget.ImageView(this);
        mirrorView.setScaleType(android.widget.ImageView.ScaleType.FIT_CENTER);
        mirrorView.setVisibility(View.GONE);
        frame.addView(mirrorView, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));
        web = createWebUi();
        if (web != null) {
            frame.addView(web, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT));
            // status only matters for say(); keep a hidden view so the native paths stay simple
            status = new TextView(this);
            hud = status;
            setContentView(frame);
            return;
        }
        buildNativeUi(frame);
        setContentView(frame);
    }

    /** null when the device has no usable System WebView (stripped ROMs, a WebView mid-update). */
    @SuppressLint({"SetJavaScriptEnabled", "AddJavascriptInterface"})
    private WebView createWebUi() {
        try {
            WebView w = new WebView(this);
            w.setBackgroundColor(Color.TRANSPARENT);
            WebSettings s = w.getSettings();
            s.setJavaScriptEnabled(true);
            s.setBlockNetworkLoads(true); // no INTERNET permission anyway; never load remote content
            s.setDomStorageEnabled(true);
            w.setWebViewClient(new WebViewClient() {
                @Override public boolean shouldOverrideUrlLoading(WebView v, String url) {
                    return !url.startsWith("file:///android_asset/");
                }
            });
            w.addJavascriptInterface(new Bridge(), "Android");
            w.loadUrl("file:///android_asset/scanner_ui.html");
            return w;
        } catch (Throwable t) {
            android.util.Log.w("HoloScan", "no WebView, using the native UI", t);
            return null;
        }
    }

    private void buildNativeUi(FrameLayout frame) {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(Gravity.BOTTOM);
        root.setBackgroundColor(0x80000000);
        int pad = (int) (12 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);
        frame.addView(root, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM));
        hud = new TextView(this);
        hud.setTextColor(Color.WHITE);
        hud.setTextSize(14);
        hud.setTypeface(android.graphics.Typeface.MONOSPACE);
        root.addView(hud);
        status = new TextView(this);
        status.setTextSize(16);
        status.setTextColor(Color.WHITE);
        root.addView(status);
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.addView(button("Scan 10 s", new View.OnClickListener() {
            @Override public void onClick(View v) {
                if (running != null) return;
                Intent i = new Intent().putExtra("action", "scan").putExtra("duration_ms", 10000);
                execute(ScanParams.fromIntent(i), true);
            }
        }));
        row.addView(button("Device report", new View.OnClickListener() {
            @Override public void onClick(View v) {
                if (running != null) return;
                execute(ScanParams.fromIntent(new Intent().putExtra("action", "probe")), false);
            }
        }));
        row.addView(button("Share", new View.OnClickListener() {
            @Override public void onClick(View v) { shareLastReport(); }
        }));
        row.addView(button("Scans", new View.OnClickListener() {
            @Override public void onClick(View v) { nativeScanList(); }
        }));
        root.addView(row);
    }

    /** Native-UI Scans list (old WebViews): every capture on disk; picking one offers its exports and Reconstruct. */
    private void nativeScanList() {
        final org.json.JSONArray all = ScanLibrary.list(filesDir(), reconSnapshot());
        if (all.length() == 0) {
            say("no scans on this phone yet");
            return;
        }
        String[] rows = new String[all.length()];
        for (int i = 0; i < rows.length; i++) rows[i] = scanLine(all.optJSONObject(i));
        new android.app.AlertDialog.Builder(this).setTitle("Scans (" + rows.length + ")")
                .setItems(rows, new android.content.DialogInterface.OnClickListener() {
                    @Override public void onClick(android.content.DialogInterface d, int which) {
                        JSONObject e = selectStoredScan(all.optJSONObject(which).optString("run"));
                        if (e != null) nativeScanActions(e);
                    }
                })
                .setNegativeButton("Close", null).show();
    }

    private void nativeScanActions(JSONObject e) {
        final String run = e.optString("run");
        JSONObject rc = e.optJSONObject("recon");
        String state = rc == null ? "none" : rc.optString("state");
        final boolean done = "done".equals(state), canRecon = "none".equals(state) || "failed".equals(state);
        final java.util.List<String> labels = new java.util.ArrayList<>(), kinds = new java.util.ArrayList<>();
        if (done) {
            labels.add("Export 3D model (GLB)"); kinds.add("glb");
            labels.add("Export for printing (STL)"); kinds.add("stl");
            labels.add("Export mesh (PLY)"); kinds.add("ply");
        }
        labels.add("Export raw scan (MCAP)"); kinds.add("mcap");
        if (canRecon) { labels.add("Reconstruct"); kinds.add("reconstruct"); }
        say("current scan " + run + ": " + scanLine(e));
        new android.app.AlertDialog.Builder(this).setTitle("Scan " + run)
                .setItems(labels.toArray(new String[0]), new android.content.DialogInterface.OnClickListener() {
                    @Override public void onClick(android.content.DialogInterface d, int which) {
                        String k = kinds.get(which);
                        if (!"reconstruct".equals(k)) shareOutput(k);
                        else if (running != null) say("finish the scan first");
                        else startRecon(run, lastScanCamera, null, null, null, null, null);
                    }
                })
                .setNegativeButton("Close", null).show();
    }

    /** One line per scan for the native list: date, run, frames, mode, size, reconstruction state. */
    private static String scanLine(JSONObject e) {
        if (e == null) return "?";
        String when = new java.text.SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(new java.util.Date(e.optLong("mtime_ms")));
        JSONObject rc = e.optJSONObject("recon");
        String state = rc == null ? "none" : rc.optString("state");
        if ("done".equals(state)) state = "3D model (" + rc.optString("scale_source", "imu") + " scale)";
        else if ("none".equals(state)) state = "not reconstructed";
        return String.format(Locale.US, "%s  %s\n%s%s, %.1f MB, %s", when, e.optString("run"),
                e.has("frames") ? e.optInt("frames") + " frames, " : "", e.optString("mode", "?"),
                e.optLong("bytes") / 1048576.0, state);
    }

    private Button button(String text, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setOnClickListener(l);
        return b;
    }

    /** Shares the last report as plain text (no file provider needed); a probe report is the device report. */
    private void shareLastReport() {
        String r = lastReport;
        if (r == null) {
            say("run a scan or a device report first");
            return;
        }
        Intent send = new Intent(Intent.ACTION_SEND).setType("text/plain")
                .putExtra(Intent.EXTRA_SUBJECT, "holoscan_core report " + Build.MANUFACTURER + " " + Build.MODEL)
                .putExtra(Intent.EXTRA_TEXT, r);
        startActivity(Intent.createChooser(send, "Share report"));
    }

    /** Uncaught exceptions also land in crash_<ms>.txt next to the reports, pullable with adb. */
    private void installCrashLog() {
        final Thread.UncaughtExceptionHandler prev = Thread.getDefaultUncaughtExceptionHandler();
        final File dir = filesDir();
        Thread.setDefaultUncaughtExceptionHandler(new Thread.UncaughtExceptionHandler() {
            @Override public void uncaughtException(Thread t, Throwable e) {
                try (PrintWriter w = new PrintWriter(new FileOutputStream(new File(dir, "crash_" + System.currentTimeMillis() + ".txt")))) {
                    w.println(Build.MANUFACTURER + " " + Build.MODEL + " sdk " + Build.VERSION.SDK_INT + " thread " + t.getName());
                    e.printStackTrace(w);
                } catch (Exception ignored) {
                    // best effort: never mask the original crash
                }
                if (prev != null) prev.uncaughtException(t, e);
            }
        });
    }

    private void say(final String text) {
        runOnUiThread(new Runnable() {
            @Override public void run() { status.setText(text); }
        });
    }
}
