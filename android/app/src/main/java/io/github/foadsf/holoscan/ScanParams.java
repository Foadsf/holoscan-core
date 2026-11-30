package io.github.foadsf.holoscan;

import android.content.Intent;
import android.os.Bundle;

/** Intent extras of the scan actions (same names as python/holoscan_core/twin_app.py). */
final class ScanParams {
    /** 4 ms: 1 px of blur at about 0.25 rad/s on the Note8's 1280x720 stream (f about 976 px). */
    static final int DEFAULT_EXPOSURE_CAP_US = 4000;
    final String action;
    final String runId;
    final int durationMs;
    final int width;
    final int height;
    final int fps;
    final String camera; // null = first back camera
    final String source; // reconstruct: run id of the scan to rebuild (scan_<source>.mcap); null = run id
    // reconstruct: bundled rig profile to use (profiles/<name>.json, e.g. a capture made on another phone);
    // null = the profile of this phone's model
    final String profile;
    // scan: longest exposure in µs (hand-held blur); 0 keeps whatever AE converges to
    final int exposureCapUs;
    // reconstruct: accelerometer stream, "uncal" = the uncalibrated one (type 35); null = calibrated if recorded
    final String accel;

    ScanParams(String action, String runId, int durationMs, int width, int height, int fps, String camera,
               String source, String profile, int exposureCapUs, String accel) {
        this.action = action;
        this.runId = runId;
        this.durationMs = durationMs;
        this.width = width;
        this.height = height;
        this.fps = fps;
        this.camera = camera;
        this.source = source;
        this.profile = profile;
        this.exposureCapUs = exposureCapUs;
        this.accel = accel;
    }

    static ScanParams fromIntent(Intent intent) {
        Bundle ex = intent == null ? null : intent.getExtras();
        String action = str(ex, "action", "ui");
        String runId = str(ex, "run_id", null);
        if (runId == null || runId.isEmpty()) {
            runId = new java.text.SimpleDateFormat("HHmmss", java.util.Locale.US).format(new java.util.Date());
        }
        return new ScanParams(action, sanitize(runId), clamp(ex, "duration_ms", 1000, 14400000, 6000),
                clamp(ex, "width", 16, 8192, 1280), clamp(ex, "height", 16, 8192, 720),
                clamp(ex, "fps", 1, 240, 30), str(ex, "camera", null),
                sanitizeOrNull(str(ex, "source_run", null)), sanitizeOrNull(str(ex, "profile", null)),
                clamp(ex, "exposure_cap_us", 0, 1000000, DEFAULT_EXPOSURE_CAP_US),
                sanitizeOrNull(str(ex, "accel", null)));
    }

    /** Run ids become file names: keep them to a safe alphabet. */
    static String sanitize(String s) {
        return s.replaceAll("[^A-Za-z0-9._-]", "_");
    }

    private static String sanitizeOrNull(String s) {
        return s == null || s.isEmpty() ? null : sanitize(s);
    }

    private static String str(Bundle b, String key, String def) {
        Object v = b == null ? null : b.get(key);
        return v == null ? def : String.valueOf(v);
    }

    private static int clamp(Bundle b, String key, int lo, int hi, int def) {
        Object v = b == null ? null : b.get(key);
        if (v == null) return def;
        try {
            int n = v instanceof Number ? ((Number) v).intValue() : Integer.parseInt(String.valueOf(v).trim());
            return Math.min(Math.max(n, lo), hi);
        } catch (NumberFormatException e) {
            return def;
        }
    }
}
