package io.github.foadsf.holoscan;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

/** The holoscan_core.report/1 JSON, written atomically (temp file, fsync, rename) so a poller never sees half of it. */
final class Report {
    static final String SCHEMA = "holoscan_core.report/1";

    private Report() {}

    static JSONObject start(String action, String runId, String appVersion) {
        JSONObject o = new JSONObject();
        put(o, "schema", SCHEMA);
        put(o, "run_id", runId);
        put(o, "app_version", appVersion);
        put(o, "action", action);
        put(o, "status", "ok");
        put(o, "errors", new JSONArray());
        return o;
    }

    static void put(JSONObject o, String key, Object value) {
        try {
            if (value instanceof Double && (((Double) value).isNaN() || ((Double) value).isInfinite())) {
                value = JSONObject.NULL;
            } else if (value instanceof Float && (((Float) value).isNaN() || ((Float) value).isInfinite())) {
                value = JSONObject.NULL;
            }
            o.put(key, value);
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
    }

    static void error(JSONObject report, String message) {
        put(report, "status", "error");
        report.optJSONArray("errors").put(message);
    }

    /** Writes report_<run>.json into dir; returns the file. */
    static File write(File dir, String runId, JSONObject report) throws IOException {
        File out = new File(dir, "report_" + runId + ".json");
        File tmp = new File(dir, "report_" + runId + ".json.tmp");
        byte[] bytes;
        try {
            bytes = (report.toString(2) + "\n").getBytes(StandardCharsets.UTF_8);
        } catch (JSONException e) {
            throw new IOException(e);
        }
        try (FileOutputStream f = new FileOutputStream(tmp)) {
            f.write(bytes);
            f.getFD().sync();
        }
        if (!tmp.renameTo(out)) {
            throw new IOException("cannot rename " + tmp + " to " + out);
        }
        return out;
    }
}
