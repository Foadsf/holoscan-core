package io.github.foadsf.holoscan;

import android.app.ActivityManager;
import android.content.Context;
import android.os.Build;
import android.os.PowerManager;
import android.os.SystemClock;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

/**
 * On-device reconstruction of one capture (NativeCapture.reconstruct → holoscan_core::run_recon): poses, plane
 * sweep, TSDF mesh and exports into recon_<run>/. Reports progress as the JSON the web UI's onReconProgress()
 * consumes, pauses while the phone is thermally SEVERE or worse (API 29+), and hands the core the device RAM for its
 * processing profile (CAP-22: tier and depth-sweep budget from the total RAM, see holoscan_core::processing_profile).
 */
final class ReconRunner implements NativeCapture.ReconListener {
    /** UI stage ids (assets/scanner_ui.html STAGES); the core's "scale", "stereo" and "marker" steps fold into "viba". */
    static final String[] STAGES = {"load", "gyro", "tracks", "init", "ba", "viba", "depth", "fusion", "mesh", "export"};
    /** Rough share of the wall time per stage (twin captures on a laptop), for one overall progress bar. */
    private static final double[] WEIGHTS = {2, 1, 14, 10, 18, 9, 43, 1, 1, 1};
    private static final long PROGRESS_PERIOD_MS = 250;
    private static final int THERMAL_SEVERE = 3; // PowerManager.THERMAL_STATUS_SEVERE

    interface Sink { void progress(JSONObject p); }

    private final Context ctx;
    private final Sink sink;
    private final long[] startMs = new long[STAGES.length];
    private final long[] doneMs = new long[STAGES.length];
    private final JSONArray warnings = new JSONArray();
    private int current = -1;
    private double fraction;
    private long lastEmit;
    private boolean thermalWarned;
    private volatile boolean cancelled;
    private String message = "";

    ReconRunner(Context ctx, Sink sink) {
        this.ctx = ctx;
        this.sink = sink;
    }

    void cancel() {
        cancelled = true;
        NativeCapture.cancelRecon();
    }

    /** Marks a queued run cancelled before native reconstruct() starts, without touching the global native flag. */
    void markCancelled() {
        cancelled = true;
    }

    /**
     * The bundled profile name for this phone: <model>-measured (intrinsics and lens distortion measured on a unit of
     * this model) when one ships, else <model>. The plain <model> profile stays the twin's rendering model: on scan
     * 123348 the SM-N950F pinhole profile reconstructs the ChArUco board 86.1 deg / 7.5 % anisotropic, the measured
     * one 90.00 deg / 0.9 % (the print), at the same scale.
     */
    static String defaultProfileName(Context ctx) {
        String model = Build.MODEL == null ? "" : Build.MODEL;
        return bundledProfile(ctx, model + "-measured").isEmpty() ? model : model + "-measured";
    }

    /**
     * Adds the bundled <model>-stereo profile's cameras ("2.wide", "2.tele") and extrinsics to a profile, so a wide |
     * tele stereo capture (camera 2 with the android-instruments stereo shim) gets the half-image lenses and the rig
     * while every other camera keeps the profile's own entries. Unchanged when there is no stereo profile.
     */
    String withStereo(String profile, String model) {
        String st = bundledProfile(ctx, model + "-stereo");
        if (st.isEmpty()) return profile;
        try {
            JSONObject p = new JSONObject(profile), s = new JSONObject(st);
            for (String sec : new String[] {"cameras", "extrinsics"}) {
                JSONObject from = s.optJSONObject(sec);
                if (from == null) continue;
                JSONObject to = p.optJSONObject(sec);
                if (to == null) p.put(sec, to = new JSONObject());
                for (java.util.Iterator<String> it = from.keys(); it.hasNext();) {
                    String k = it.next();
                    if (!to.has(k)) to.put(k, from.get(k));
                }
            }
            return p.toString();
        } catch (org.json.JSONException e) {
            warnings.put("stereo profile ignored: " + e);
            return profile;
        }
    }

    /** Bundled rig profile for this phone (see defaultProfileName), or "" if none. */
    static String bundledProfile(Context ctx) {
        return bundledProfile(ctx, defaultProfileName(ctx));
    }

    /** Bundled rig profile assets/<name>.json (name lower-cased, unsafe characters replaced), or "" if none. */
    static String bundledProfile(Context ctx, String model) {
        String name = model.toLowerCase(Locale.US).replaceAll("[^a-z0-9._-]", "_");
        try (InputStream in = ctx.getAssets().open(name + ".json")) {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) b.write(buf, 0, n);
            return new String(b.toByteArray(), StandardCharsets.UTF_8);
        } catch (Exception e) {
            return "";
        }
    }

    /**
     * Runs the reconstruction; returns the onReconDone() payload. Blocks the calling thread. profileName selects a
     * bundled profile (a capture from another phone); null = this phone's model. A named profile that is not
     * bundled fails the run rather than falling back to estimated intrinsics.
     */
    /** Marker scale by default: the printed docs/scale-marker-60mm.svg (DICT_4X4_50 id 0, 60 mm) when it is in view. */
    static final String DEFAULT_MARKER = "{\"marker\":\"4x4_50\",\"marker_size_mm\":60,\"marker_ids\":[0]}";

    JSONObject run(File capture, File outDir, String camera, String profileName, String accel, String depth,
                   JSONObject marker) {
        long t0 = SystemClock.elapsedRealtime();
        JSONObject done = new JSONObject();
        String model = profileName != null ? profileName : defaultProfileName(ctx);
        String profile = bundledProfile(ctx, model);
        if (profileName == null && !profile.isEmpty()) profile = withStereo(profile, Build.MODEL == null ? "" : Build.MODEL);
        if (profile.isEmpty() && profileName == null) {
            warnings.put("no bundled rig profile for " + Build.MODEL + ": intrinsics from the capture metadata or a spec-sheet estimate");
        } else if (!profile.isEmpty()) {
            warnings.put("intrinsics from the bundled " + model + " profile" + (model.toLowerCase(Locale.US).endsWith("-measured")
                    ? " (measured on one unit of this model, not on this phone unless it is that unit)"
                    : " (factory model, not a per-unit calibration)"));
        }
        JSONObject opt = new JSONObject();
        if (camera != null) Report.put(opt, "camera", camera);
        if (accel != null) Report.put(opt, "accel", accel);
        if (depth != null) Report.put(opt, "depth_backend", depth);
        // mesh.stl and points.step repeat mesh.ply and points.ply (131 of 316 MB on an 825-frame scan): they are
        // written when exported (ScanActivity.shareOutput -> NativeCapture.writeDeferredExport)
        Report.put(opt, "defer_exports", true);
        try {
            JSONObject mk = marker != null ? marker : new JSONObject(DEFAULT_MARKER);
            if (mk.has("marker_error")) {
                warnings.put(mk.optString("marker_error"));
                Report.put(opt, "marker", "off");
            } else {
                for (java.util.Iterator<String> it = mk.keys(); it.hasNext();) {
                    String k = it.next();
                    Report.put(opt, k, mk.opt(k));
                }
            }
        } catch (org.json.JSONException e) {
            warnings.put("marker options ignored: " + e);
        }
        ActivityManager.MemoryInfo mi = memInfo();
        if (mi != null) {
            Report.put(opt, "total_mem_mb", mi.totalMem / 1048576.0);
            Report.put(opt, "avail_mem_mb", mi.availMem / 1048576.0);
        }
        String result;
        if (cancelled) {
            // Cancelled before the native call started (AN-14): report it without running the pipeline.
            result = "{\"error\":\"cancelled\",\"cancelled\":true}";
        } else if (profile.isEmpty() && profileName != null) {
            result = "{\"error\":" + JSONObject.quote("no bundled rig profile " + profileName) + ",\"cancelled\":false}";
        } else {
            try {
                result = NativeCapture.reconstruct(capture.getAbsolutePath(), outDir.getAbsolutePath(), profile,
                        opt.toString(), this);
            } catch (Throwable t) {
                result = "{\"error\":" + JSONObject.quote(t.toString()) + ",\"cancelled\":false}";
            }
        }
        double seconds = (SystemClock.elapsedRealtime() - t0) / 1000.0;
        try {
            JSONObject r = new JSONObject(result);
            if (r.has("error")) {
                boolean c = r.optBoolean("cancelled") || cancelled;
                Report.put(done, "status", c ? "cancelled" : "failed");
                Report.put(done, "error", c ? "cancelled" : r.optString("error"));
                markFailed(!c);
            } else {
                Report.put(done, "status", "ok");
                Report.put(done, "mesh_url", "bridge:" + outDir.getName() + "/mesh.glb");
                Report.put(done, "ply_url", "bridge:" + outDir.getName() + "/mesh.ply");
                Report.put(done, "stl_url", "bridge:" + outDir.getName() + "/mesh.stl");
                Report.put(done, "metrics", metrics(r, seconds));
                Report.put(done, "recon", r);
                JSONArray w = r.optJSONArray("warnings");
                for (int i = 0; w != null && i < w.length(); i++) warnings.put(w.optString(i));
                current = STAGES.length;
            }
        } catch (Exception e) {
            Report.put(done, "status", "failed");
            Report.put(done, "error", "bad reconstruction result: " + e);
        }
        Report.put(done, "dir", outDir.getName());
        Report.put(done, "seconds", seconds);
        Report.put(done, "warnings", warnings);
        Report.put(done, "stages", stages());
        writeStatus(outDir, done);
        return done;
    }

    /** recon_<run>/status.json: the outcome on disk for every run, so a failed UI reconstruction is not silent. */
    private static void writeStatus(File outDir, JSONObject done) {
        if (!outDir.isDirectory() && !outDir.mkdirs()) return;
        try (java.io.Writer w = new java.io.OutputStreamWriter(
                new java.io.FileOutputStream(new File(outDir, "status.json")), java.nio.charset.StandardCharsets.UTF_8)) {
            w.write(done.toString(2));
        } catch (Exception e) {
            android.util.Log.w("HoloScan", "status.json not written", e);
        }
    }

    private static JSONObject metrics(JSONObject r, double seconds) {
        JSONObject m = new JSONObject();
        JSONObject d = r.optJSONObject("dense");
        Report.put(m, "frames", r.optInt("frames"));
        Report.put(m, "n_tracks", r.optInt("n_tracks"));
        Report.put(m, "reproj_rms_px", r.optDouble("reproj_rms_px"));
        Report.put(m, "inlier_ratio", r.optDouble("inlier_ratio"));
        Report.put(m, "scale", r.optDouble("scale"));
        Report.put(m, "scale_sigma", r.optDouble("scale_sigma"));
        Report.put(m, "scale_source", r.optString("scale_source", "imu"));
        JSONObject mk = r.optJSONObject("marker_scale");
        if (mk != null && mk.has("factor")) {
            Report.put(m, "marker_factor", mk.optDouble("factor"));
            Report.put(m, "imu_scale_error_pct", mk.optDouble("imu_scale_error_pct"));
        }
        Report.put(m, "t_d_ms", r.optDouble("t_d_s") * 1000.0);
        // rolling-shutter readout the outputs use: fitted by the VI-BA when freed, else the header / profile prior
        if (r.has("readout_ms")) {
            Report.put(m, "readout_ms", r.optDouble("readout_ms"));
            Report.put(m, "readout_sigma_ms", r.optDouble("readout_sigma_ms"));
            Report.put(m, "readout_freed", r.optBoolean("readout_freed"));
        }
        Report.put(m, "path_length_m", r.optDouble("path_length_m"));
        if (d != null) {
            Report.put(m, "vertices", d.optInt("mesh_vertices"));
            Report.put(m, "faces", d.optInt("mesh_faces"));
            Report.put(m, "points", d.optInt("n_points"));
            Report.put(m, "num_depths", d.optInt("num_depths"));
            if (d.has("bbox_m")) Report.put(m, "bbox_m", d.opt("bbox_m"));
        }
        Report.put(m, "seconds", seconds);
        return m;
    }

    private ActivityManager.MemoryInfo memInfo() {
        ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null) return null;
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        return mi;
    }

    private double availMemMb() {
        ActivityManager.MemoryInfo mi = memInfo();
        return mi == null ? 0 : mi.availMem / 1048576.0;
    }

    private int thermal() {
        return thermalStatus(ctx);
    }

    /** The web UI's thermal names (none/light/moderate/severe/critical); emergency and shutdown read as critical. */
    static String thermalName(int t) {
        if (t < 0) return "unknown";
        String[] n = {"none", "light", "moderate", "severe", "critical"};
        return n[Math.min(t, 4)];
    }

    /** PowerManager thermal status (0 none ... 6 shutdown), or -1 below API 29. */
    static int thermalStatus(Context c) {
        if (Build.VERSION.SDK_INT < 29) return -1;
        PowerManager pm = (PowerManager) c.getSystemService(Context.POWER_SERVICE);
        return pm == null ? -1 : pm.getCurrentThermalStatus();
    }

    // ---- NativeCapture.ReconListener (called on the reconstruct() thread; blocking here pauses the pipeline)

    @Override public void onProgress(String stage, double f) {
        int i = indexOf("scale".equals(stage) || "marker".equals(stage) || "stereo".equals(stage) ? "viba" : stage);
        if (i < 0) return;
        long now = SystemClock.elapsedRealtime();
        if (i != current) {
            for (int k = Math.max(current, 0); k < i; k++) {
                if (startMs[k] == 0) startMs[k] = now;
                if (doneMs[k] == 0) doneMs[k] = now;
            }
            if (startMs[i] == 0) startMs[i] = now;
            current = i;
            message = "";
        }
        fraction = "scale".equals(stage) ? 0.5 : f;
        if (f >= 1.0 && doneMs[i] == 0 && i == STAGES.length - 1) doneMs[i] = now;
        thermalGuard();
        if (now - lastEmit >= PROGRESS_PERIOD_MS || f >= 1.0 || f == 0.0) {
            lastEmit = now;
            sink.progress(progressJson());
        }
    }

    @Override public void onLog(String line) {
        message = line;
        android.util.Log.i("HoloScan", "recon: " + line);
    }

    private void thermalGuard() {
        int t = thermal();
        while (t >= THERMAL_SEVERE && !cancelled) {
            if (!thermalWarned) {
                thermalWarned = true;
                warnings.put("paused while the phone was thermally severe (status " + t + ")");
            }
            message = "paused: phone too hot (thermal status " + t + "), resuming when it cools";
            sink.progress(progressJson());
            SystemClock.sleep(2000);
            t = thermal();
        }
    }

    private int indexOf(String s) {
        for (int i = 0; i < STAGES.length; i++) if (STAGES[i].equals(s)) return i;
        return -1;
    }

    private JSONArray stages() {
        JSONArray a = new JSONArray();
        long now = SystemClock.elapsedRealtime();
        for (int i = 0; i < STAGES.length; i++) {
            JSONObject s = new JSONObject();
            Report.put(s, "name", STAGES[i]);
            String st = doneMs[i] != 0 || i < current ? "done" : i == current ? "running" : "pending";
            if (failedStage == i) st = "failed";
            Report.put(s, "status", st);
            if (startMs[i] != 0) Report.put(s, "ms", (doneMs[i] != 0 ? doneMs[i] : now) - startMs[i]);
            a.put(s);
        }
        return a;
    }

    private int failedStage = -1;

    private void markFailed(boolean failed) {
        if (failed && current >= 0 && current < STAGES.length) failedStage = current;
    }

    private JSONObject progressJson() {
        JSONObject p = new JSONObject();
        double total = 0, doneW = 0;
        for (double w : WEIGHTS) total += w;
        for (int i = 0; i < Math.min(Math.max(current, 0), STAGES.length); i++) doneW += WEIGHTS[i];
        if (current >= 0 && current < STAGES.length) doneW += WEIGHTS[current] * Math.min(Math.max(fraction, 0), 1);
        Report.put(p, "stage", current >= 0 && current < STAGES.length ? STAGES[current] : "done");
        Report.put(p, "fraction", doneW / total);
        Report.put(p, "stage_fraction", fraction);
        Report.put(p, "stages", stages());
        int t = thermal();
        Report.put(p, "thermal", thermalName(t));
        Runtime rt = Runtime.getRuntime();
        Report.put(p, "mem_used_mb", (rt.totalMemory() - rt.freeMemory()) / 1048576.0
                + android.os.Debug.getNativeHeapAllocatedSize() / 1048576.0);
        Report.put(p, "mem_avail_mb", availMemMb());
        Report.put(p, "message", message);
        return p;
    }
}
