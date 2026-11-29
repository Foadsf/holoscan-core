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
    private WebView web;
    private volatile ScanRunner running;
    private volatile String lastReport;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        installCrashLog();
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        buildUi();
        if (state == null) handle(getIntent());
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
        ui.post(hudTick);
    }

    @Override
    protected void onPause() {
        super.onPause();
        ui.removeCallbacks(hudTick);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        worker.shutdown(); // a running action finishes (and writes its report) in the background
    }

    private void handle(Intent intent) {
        ScanParams p = ScanParams.fromIntent(intent);
        if ("ui".equals(p.action)) {
            if (Build.VERSION.SDK_INT >= 23 && !hasCamera()) {
                requestPermissions(new String[] {Manifest.permission.CAMERA}, REQ_CAMERA);
            }
            say("ready: hold the phone still at the start, then move slowly around the object");
        } else {
            execute(p, false);
        }
    }

    private boolean hasCamera() {
        return checkPermission(Manifest.permission.CAMERA, Process.myPid(), Process.myUid())
                == PackageManager.PERMISSION_GRANTED;
    }

    private void execute(final ScanParams p, boolean withPreview) {
        say(p.action + " " + p.runId + " running");
        final Context app = getApplicationContext();
        final File dir = filesDir();
        final ScanRunner r = new ScanRunner(app, dir);
        if (withPreview) {
            Surface s = previewSurface(p);
            if (s != null) r.withPreview(s);
        }
        running = r;
        worker.execute(new Runnable() {
            @Override public void run() {
                JSONObject rep = r.run(p);
                running = null;
                final String json = rep.toString();
                lastReport = json;
                say(p.action + " " + p.runId + " " + rep.optString("status") + summary(rep));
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
        return String.format(Locale.US, "\nframes %d, dropped %d, blurry %d, steady %s", rep.optInt("frames"),
                rep.optInt("dropped_frames"), rep.optInt("blurry_frames"),
                rep.optJSONObject("steady") == null ? "-" : rep.optJSONObject("steady").optBoolean("passed") ? "yes" : "no");
    }

    /** Preview buffer sized to the YUV stream the scan will pick, so the HAL sees one consistent size pair. */
    private Surface previewSurface(ScanParams p) {
        SurfaceTexture st = previewView.getSurfaceTexture();
        if (st == null) return null;
        try {
            CameraManager cm = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
            String id = p.camera;
            if (id == null) {
                for (String c : cm.getCameraIdList()) {
                    Integer f = cm.getCameraCharacteristics(c).get(CameraCharacteristics.LENS_FACING);
                    if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) { id = c; break; }
                }
            }
            if (id == null) return null;
            Size s = CameraCapture.nearest(DeviceInfo.yuvSizeArray(cm.getCameraCharacteristics(id)), p.width, p.height);
            st.setDefaultBufferSize(s.getWidth(), s.getHeight());
            return new Surface(st);
        } catch (Exception e) {
            return null; // scan still runs YUV-only
        }
    }

    private final Runnable hudTick = new Runnable() {
        @Override public void run() {
            if (web != null) {
                web.evaluateJavascript("window.holoscan_core&&window.holoscan_core.onTelemetry(" + telemetry() + ")", null);
            } else {
                hud.setText(hudText());
            }
            ui.postDelayed(this, HUD_PERIOD_MS);
        }
    };

    /** The JSON the web UI's holoscan_core.onTelemetry() consumes (see assets/scanner_ui.html). */
    private String telemetry() {
        JSONObject t = new JSONObject();
        ScanRunner r = running;
        Report.put(t, "phase", r == null ? "idle" : r.phase);
        Report.put(t, "blur_limit_px", FramePairer.BLUR_PX_LIMIT);
        Report.put(t, "steady_threshold_rad_s", ScanRunner.STEADY_RAD_S);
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
            if ("recording".equals(r.phase)) Report.put(t, "recording_ms", (System.nanoTime() - r.recordStartNs) / 1_000_000L);
            Report.put(t, "duration_ms", r.durationMs);
        }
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

        @JavascriptInterface public String lastReport() {
            String r = lastReport;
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

    private String hudText() {
        ScanRunner r = running;
        if (r == null) return "";
        StringBuilder b = new StringBuilder(r.phase);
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
        frame.addView(previewView, new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT,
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
        root.addView(row);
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
