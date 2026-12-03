package io.github.foadsf.holoscan;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.regex.Pattern;

/**
 * The scans on disk, for the Scans view: every scan_&lt;run&gt;.mcap in the app's files dir with what its
 * report_&lt;run&gt;.json and recon_&lt;run&gt;/status.json say. Read-only: nothing here writes, moves or deletes a file.
 */
final class ScanLibrary {
    /** Run ids the app writes (ScanParams.sanitize); anything else is not ours or would escape the files dir. */
    private static final Pattern RUN = Pattern.compile("[A-Za-z0-9._-]+");
    /** Reports and status files are a few tens of KiB; a larger one is not ours and is not read. */
    private static final long MAX_JSON_BYTES = 8L << 20;

    private ScanLibrary() {}

    /** The run id in a capture file name ("scan_R.mcap" gives "R"), or null if the name is not a capture. */
    static String runOf(String fileName) {
        if (fileName == null || !fileName.startsWith("scan_") || !fileName.endsWith(".mcap")) return null;
        String run = fileName.substring(5, fileName.length() - 5);
        return validRun(run) ? run : null;
    }

    /** True for a run id the app could have written; rejects path separators and "..". */
    static boolean validRun(String run) {
        return run != null && RUN.matcher(run).matches() && !run.equals(".") && !run.equals("..");
    }

    /**
     * Every capture in dir, newest first (capture file time, then run id). reconRuns lists the runs submitted for
     * reconstruction and not finished, in order; its first entry is the one reconstructing now.
     */
    static JSONArray list(File dir, List<String> reconRuns) {
        File[] files = dir == null ? null : dir.listFiles();
        List<File> caps = new ArrayList<>();
        for (File f : files == null ? new File[0] : files) {
            if (f.isFile() && runOf(f.getName()) != null) caps.add(f);
        }
        Collections.sort(caps, new Comparator<File>() {
            @Override public int compare(File a, File b) {
                int c = Long.compare(b.lastModified(), a.lastModified());
                return c != 0 ? c : b.getName().compareTo(a.getName());
            }
        });
        JSONArray out = new JSONArray();
        for (File f : caps) out.put(entry(dir, runOf(f.getName()), reconRuns));
        return out;
    }

    /** One row of the list, or null if scan_&lt;run&gt;.mcap does not exist. */
    static JSONObject entry(File dir, String run, List<String> reconRuns) {
        if (!validRun(run)) return null;
        File mcap = new File(dir, "scan_" + run + ".mcap");
        if (!mcap.isFile()) return null;
        JSONObject e = new JSONObject();
        Report.put(e, "run", run);
        Report.put(e, "mcap", mcap.getName());
        Report.put(e, "bytes", mcap.length());
        Report.put(e, "mtime_ms", mcap.lastModified());
        JSONObject rep = report(dir, run);
        Report.put(e, "has_report", rep != null);
        if (rep != null) {
            Report.put(e, "status", rep.optString("status", "unknown"));
            if (rep.has("frames")) Report.put(e, "frames", rep.optInt("frames"));
            if (rep.has("recorded_ms")) Report.put(e, "recorded_ms", rep.optLong("recorded_ms"));
            if (rep.has("duration_ms")) Report.put(e, "duration_ms", rep.optLong("duration_ms"));
            JSONObject cm = rep.optJSONObject("capture_mode");
            // reports from before capture_mode (0.4.0) only recorded one camera
            Report.put(e, "mode", cm != null && cm.has("mode") ? cm.optString("mode") : "mono");
            JSONObject ses = rep.optJSONObject("session");
            String cam = cm != null && cm.has("camera_id") ? cm.optString("camera_id")
                    : ses != null && ses.has("camera_id") ? ses.optString("camera_id") : null;
            if (cam != null) Report.put(e, "camera_id", cam);
        }
        Report.put(e, "recon", recon(dir, run, reconRuns));
        return e;
    }

    /** report_&lt;run&gt;.json when it is the scan report of that run, else null. */
    static JSONObject report(File dir, String run) {
        if (!validRun(run)) return null;
        JSONObject r = readJson(new File(dir, "report_" + run + ".json"));
        return r != null && "scan".equals(r.optString("action")) ? r : null;
    }

    /** recon_&lt;run&gt;/status.json as written by ReconRunner, or null. */
    static JSONObject reconStatus(File dir, String run) {
        if (!validRun(run)) return null;
        return readJson(new File(new File(dir, "recon_" + run), "status.json"));
    }

    /**
     * Reconstruction state of a run: state is none, queued, running, done or failed. A recon dir without status.json
     * that is not in reconRuns was interrupted (app killed or crashed mid-run) and counts as failed.
     */
    static JSONObject recon(File dir, String run, List<String> reconRuns) {
        JSONObject r = new JSONObject();
        int pos = reconRuns == null ? -1 : reconRuns.indexOf(run);
        if (pos == 0) {
            Report.put(r, "state", "running");
            return r;
        }
        if (pos > 0) {
            Report.put(r, "state", "queued");
            Report.put(r, "ahead", pos);
            return r;
        }
        File rd = new File(dir, "recon_" + run);
        JSONObject st = reconStatus(dir, run);
        if (st == null) {
            if (rd.isDirectory()) {
                Report.put(r, "state", "failed");
                Report.put(r, "status", "interrupted");
                Report.put(r, "error", "reconstruction did not finish (no status.json): it was stopped, or it is"
                        + " still running from before the app was reopened");
            } else {
                Report.put(r, "state", "none");
            }
            return r;
        }
        String status = st.optString("status", "unknown");
        boolean ok = "ok".equals(status) && new File(rd, "mesh.glb").isFile();
        Report.put(r, "state", ok ? "done" : "failed");
        Report.put(r, "status", "ok".equals(status) && !ok ? "mesh missing" : status);
        if (st.has("error")) Report.put(r, "error", st.optString("error"));
        Report.put(r, "dir", rd.getName());
        JSONObject m = st.optJSONObject("metrics");
        if (ok && m != null) {
            Report.put(r, "scale_source", m.optString("scale_source", "imu"));
            if (m.has("faces")) Report.put(r, "faces", m.optLong("faces"));
            if (m.has("bbox_m")) Report.put(r, "bbox_m", m.optJSONArray("bbox_m"));
        }
        if (st.has("seconds")) Report.put(r, "seconds", st.optDouble("seconds"));
        return r;
    }

    /** A JSON object file, or null if it is missing, too large or not a JSON object. */
    static JSONObject readJson(File f) {
        if (f == null || !f.isFile() || f.length() > MAX_JSON_BYTES) return null;
        try (InputStream in = new FileInputStream(f)) {
            byte[] b = new byte[(int) f.length()];
            int off = 0, n;
            while (off < b.length && (n = in.read(b, off, b.length - off)) > 0) off += n;
            return new JSONObject(new String(b, 0, off, StandardCharsets.UTF_8));
        } catch (IOException | org.json.JSONException e) {
            return null;
        }
    }
}
