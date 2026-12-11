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
    // reconstruct: plane-sweep backend, "cpu" | "vulkan" | "auto" (GPU when it runs here, else CPU); null = auto
    final String depth;
    // reconstruct: marker scale options (extras "marker" off|4x4_50|5x5_100, "marker_size_mm", "marker_ids" "0,3",
    // "marker_apply" true|false) as the native options keys; null = ReconRunner.DEFAULT_MARKER
    final org.json.JSONObject marker;
    // scan: flash "off" | "torch" | "interleave" (FlashPlan); null = the UI's torch choice
    final String flash;
    // scan, interleave: frames per burst, one lit (3-8)
    final int flashPeriod;
    // scan: "linear" = linear contrast curve (photometry); null = the HAL's default tone curve
    final String tonemap;
    // scan: fixed exposure in µs (0 = AE) and ISO (0 = keep the AE brightness), for measurements
    final int exposureUs;
    final int iso;

    ScanParams(String action, String runId, int durationMs, int width, int height, int fps, String camera,
               String source, String profile, int exposureCapUs, String accel,
               String depth, org.json.JSONObject marker, String flash, int flashPeriod, String tonemap,
               int exposureUs, int iso) {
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
        this.depth = depth;
        this.marker = marker;
        this.flash = flash;
        this.flashPeriod = flashPeriod;
        this.tonemap = tonemap;
        this.exposureUs = exposureUs;
        this.iso = iso;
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
                sanitizeOrNull(str(ex, "accel", null)), sanitizeOrNull(str(ex, "depth_backend", null)),
                marker(ex), FlashPlan.mode(str(ex, "flash", null)),
                clamp(ex, "flash_period", FlashPlan.MIN_PERIOD, FlashPlan.MAX_PERIOD, FlashPlan.DEFAULT_PERIOD),
                "linear".equals(str(ex, "tonemap", null)) ? "linear" : null,
                clamp(ex, "exposure_us", 0, 1000000, 0), clamp(ex, "iso", 0, 100000, 0));
    }

    /** Marker extras as native options, or null when none was given. A malformed marker extra (bad size or bad id
     * list) returns {"marker":"off","marker_error":...} instead of null, because ReconRunner treats null as
     * "use DEFAULT_MARKER (60 mm 4x4_50 id 0)" — malformed extras must never silently rescale the scan. */
    static org.json.JSONObject marker(Bundle ex) {
        return parseMarker(sanitizeOrNull(str(ex, "marker", null)), str(ex, "marker_size_mm", null),
                str(ex, "marker_ids", null), str(ex, "marker_apply", null));
    }

    static org.json.JSONObject parseMarker(String dict, String size, String ids, String apply) {
        if (dict == null && size == null && ids == null && apply == null) return null;
        org.json.JSONObject o = new org.json.JSONObject();
        try {
            o.put("marker", dict != null ? dict : "4x4_50");
            double sz = size != null ? Double.parseDouble(size.trim()) : 60.0;
            if (!Double.isFinite(sz) || sz <= 0) throw new NumberFormatException("non-positive marker_size_mm: " + size);
            o.put("marker_size_mm", sz);
            org.json.JSONArray a = new org.json.JSONArray();
            if (ids != null) for (String s : ids.split(",")) if (!s.trim().isEmpty()) a.put(Integer.parseInt(s.trim()));
            o.put("marker_ids", a);
            if (apply != null) o.put("marker_apply", !"false".equalsIgnoreCase(apply.trim()));
        } catch (org.json.JSONException | NumberFormatException e) {
            org.json.JSONObject bad = new org.json.JSONObject();
            Report.put(bad, "marker", "off");
            Report.put(bad, "marker_error", "malformed marker extra (" + e.getMessage() + ")");
            return bad;
        }
        return o;
    }

    /** Run ids become file names: keep them to [A-Za-z0-9._-], starting alphanumeric, no '..', max 64 chars
     * (matches python/holoscan_core/twin_app.py validate_run_id). */
    static String sanitize(String s) {
        String clean = s.replaceAll("[^A-Za-z0-9._-]", "_");
        while (clean.contains("..")) clean = clean.replace("..", "_");
        while (!clean.isEmpty() && !Character.isLetterOrDigit(clean.charAt(0))) clean = clean.substring(1);
        if (clean.isEmpty()) clean = "run";
        return clean.length() > 64 ? clean.substring(0, 64) : clean;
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
