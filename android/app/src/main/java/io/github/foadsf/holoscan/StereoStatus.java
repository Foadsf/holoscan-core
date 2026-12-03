package io.github.foadsf.holoscan;

import org.json.JSONException;
import org.json.JSONObject;

/**
 * Whether the next default scan can be wide | tele stereo, told before the scan starts. The tele half is the metric
 * scale of the reconstruction; without it the scale comes from the IMU alone (scan 114350: "camera 2 gave 0 of 8
 * frames with a wide | tele pair header", scale_source imu). The stereo stream needs android-instruments' camera shim
 * mounted in stereo mode, and a reboot removes the mount, so a scan can fall back to mono without the user noticing
 * until the report. This class answers from cheap facts only (no camera is opened): a bundled stereo profile, the
 * camera id list, and the outcome of the last stereo attempt in this app process.
 */
final class StereoStatus {
    private StereoStatus() {}

    // the last default scan's stereo attempt in this process (a reboot ends the process, and also unmounts the shim)
    private static volatile Boolean lastOk;
    private static volatile String lastReason;
    private static volatile long lastAtMs;

    static void recordProbe(boolean ok, String reason, long nowMs) {
        lastOk = ok;
        lastReason = reason;
        lastAtMs = nowMs;
    }

    /** The current readiness, as status(...) builds it from the recorded probe. */
    static JSONObject current(boolean expected, String cameraId, boolean cameraPresent, long nowMs) {
        Boolean ok = lastOk;
        return status(expected, cameraId, cameraPresent, ok, lastReason, ok == null ? -1 : (nowMs - lastAtMs) / 1000);
    }

    /**
     * expected: a stereo profile ships for this model; cameraPresent: its camera id is listed; lastOk / lastReason /
     * ageS: the last stereo attempt (lastOk null: none yet). "ready" is false when a stereo scan is expected but will
     * not happen; "message" is then what the UI shows before the scan.
     */
    static JSONObject status(boolean expected, String cameraId, boolean cameraPresent, Boolean lastOk, String lastReason,
                             long ageS) {
        JSONObject o = new JSONObject();
        try {
            o.put("expected", expected);
            o.put("camera_id", cameraId == null ? JSONObject.NULL : cameraId);
            o.put("camera_present", cameraPresent);
            if (lastOk != null) {
                JSONObject p = new JSONObject();
                p.put("ok", lastOk.booleanValue());
                p.put("reason", lastReason == null ? "" : lastReason);
                p.put("age_s", ageS);
                o.put("last_probe", p);
            }
            boolean ready = expected && cameraPresent && (lastOk == null || lastOk);
            o.put("ready", ready);
            String msg = "";
            if (expected && !cameraPresent) {
                msg = "Tele off: camera " + cameraId + " is missing (the camera shim is not mounted; a reboot removes it)."
                        + " Scans will be mono, scale from the IMU only.";
            } else if (expected && lastOk != null && !lastOk) {
                msg = "Tele off: the last scan fell back to mono (" + lastReason + "). Scale from the IMU only.";
            }
            o.put("message", msg);
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        return o;
    }

    /** The text the scan HUD keeps showing after a default scan fell back to mono where stereo was expected. */
    static String fallbackWarning(String reason) {
        return "MONO: tele unavailable (" + reason + "). Metric scale from the IMU only, less accurate.";
    }
}
