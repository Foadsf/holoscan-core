package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;

/** ScanLibrary: which files count as scans, their order, and what report and status.json say about each. */
public class ScanLibraryTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();

    private static File write(File f, String text) throws IOException {
        f.getParentFile().mkdirs();
        try (FileOutputStream o = new FileOutputStream(f)) {
            o.write(text.getBytes(StandardCharsets.UTF_8));
        }
        return f;
    }

    private static File capture(File dir, String run, int bytes, long mtime) throws IOException {
        File f = new File(dir, "scan_" + run + ".mcap");
        try (FileOutputStream o = new FileOutputStream(f)) {
            o.write(new byte[bytes]);
        }
        assertTrue(f.setLastModified(mtime));
        return f;
    }

    @Test
    public void runIdsComeOnlyFromCaptureNames() {
        assertEquals("163247", ScanLibrary.runOf("scan_163247.mcap"));
        assertEquals("desk_163247", ScanLibrary.runOf("scan_desk_163247.mcap"));
        assertNull(ScanLibrary.runOf("scan_.mcap"));
        assertNull(ScanLibrary.runOf("scan_1.mcap.tmp"));
        assertNull(ScanLibrary.runOf("report_1.json"));
        assertNull(ScanLibrary.runOf("scan_a b.mcap"));
        assertFalse(ScanLibrary.validRun(".."));
        assertFalse(ScanLibrary.validRun("../files"));
        assertFalse(ScanLibrary.validRun("a/b"));
        assertFalse(ScanLibrary.validRun(null));
        assertTrue(ScanLibrary.validRun("fx35.b-2"));
    }

    @Test
    public void listsEveryCaptureNewestFirstWithReportAndReconState() throws Exception {
        File dir = tmp.getRoot();
        capture(dir, "100000", 10, 1_000_000L);
        capture(dir, "200000", 20, 3_000_000L);
        capture(dir, "300000", 30, 2_000_000L);
        capture(dir, "400000", 40, 4_000_000L);
        write(new File(dir, "report_200000.json"), "{\"action\":\"scan\",\"status\":\"ok\",\"frames\":854,"
                + "\"recorded_ms\":28450,\"duration_ms\":30000,\"capture_mode\":{\"mode\":\"stereo\",\"camera_id\":\"2\"}}");
        // pre-capture_mode report: one camera, camera id from the session
        write(new File(dir, "report_100000.json"), "{\"action\":\"scan\",\"status\":\"ok\",\"frames\":300,"
                + "\"session\":{\"camera_id\":\"0\"}}");
        write(new File(dir, "recon_200000/status.json"), "{\"status\":\"ok\",\"mesh_url\":\"bridge:recon_200000/mesh.glb\","
                + "\"metrics\":{\"scale_source\":\"marker\",\"faces\":4900000,\"bbox_m\":[0.5,0.4,0.2]},\"seconds\":1500.5}");
        write(new File(dir, "recon_200000/mesh.glb"), "glTF");
        write(new File(dir, "recon_300000/status.json"), "{\"status\":\"failed\",\"error\":\"dense: no keyframe\"}");
        new File(dir, "recon_400000").mkdirs(); // interrupted: no status.json
        // not captures: ignored
        write(new File(dir, "report_999999.json"), "{\"action\":\"scan\"}");
        write(new File(dir, "scan_x.mcap.tmp"), "");
        new File(dir, "scan_dir.mcap").mkdirs();

        JSONArray all = ScanLibrary.list(dir, Collections.<String>emptyList());
        assertEquals(4, all.length());
        assertEquals("400000", all.getJSONObject(0).getString("run"));
        assertEquals("200000", all.getJSONObject(1).getString("run"));
        assertEquals("300000", all.getJSONObject(2).getString("run"));
        assertEquals("100000", all.getJSONObject(3).getString("run"));

        JSONObject done = all.getJSONObject(1);
        assertEquals("scan_200000.mcap", done.getString("mcap"));
        assertEquals(20, done.getLong("bytes"));
        assertEquals(3_000_000L, done.getLong("mtime_ms"));
        assertTrue(done.getBoolean("has_report"));
        assertEquals(854, done.getInt("frames"));
        assertEquals(28450, done.getLong("recorded_ms"));
        assertEquals("stereo", done.getString("mode"));
        assertEquals("2", done.getString("camera_id"));
        JSONObject rc = done.getJSONObject("recon");
        assertEquals("done", rc.getString("state"));
        assertEquals("marker", rc.getString("scale_source"));
        assertEquals(4900000, rc.getLong("faces"));
        assertEquals("recon_200000", rc.getString("dir"));

        JSONObject failed = all.getJSONObject(2).getJSONObject("recon");
        assertEquals("failed", failed.getString("state"));
        assertEquals("dense: no keyframe", failed.getString("error"));
        assertFalse(all.getJSONObject(2).getBoolean("has_report"));

        JSONObject interrupted = all.getJSONObject(0).getJSONObject("recon");
        assertEquals("failed", interrupted.getString("state"));
        assertEquals("interrupted", interrupted.getString("status"));

        JSONObject old = all.getJSONObject(3);
        assertEquals("mono", old.getString("mode"));
        assertEquals("0", old.getString("camera_id"));
        assertEquals("none", old.getJSONObject("recon").getString("state"));
    }

    @Test
    public void okStatusWithoutMeshIsNotDone() throws Exception {
        File dir = tmp.getRoot();
        capture(dir, "1", 1, 1000L);
        write(new File(dir, "recon_1/status.json"), "{\"status\":\"ok\",\"metrics\":{}}");
        JSONObject rc = ScanLibrary.recon(dir, "1", null);
        assertEquals("failed", rc.getString("state"));
        assertEquals("mesh missing", rc.getString("status"));
    }

    @Test
    public void queueOverridesWhatIsOnDisk() throws Exception {
        File dir = tmp.getRoot();
        capture(dir, "a", 1, 1000L);
        capture(dir, "b", 1, 2000L);
        new File(dir, "recon_a").mkdirs(); // running now: no status.json yet, but not interrupted
        JSONObject a = ScanLibrary.recon(dir, "a", Arrays.asList("a", "b"));
        JSONObject b = ScanLibrary.recon(dir, "b", Arrays.asList("a", "b"));
        assertEquals("running", a.getString("state"));
        assertEquals("queued", b.getString("state"));
        assertEquals(1, b.getInt("ahead"));
    }

    @Test
    public void unreadableOrForeignFilesAreIgnored() throws Exception {
        File dir = tmp.getRoot();
        capture(dir, "r", 1, 1000L);
        write(new File(dir, "report_r.json"), "{not json");
        write(new File(dir, "recon_r/status.json"), "[1,2]");
        JSONObject e = ScanLibrary.entry(dir, "r", null);
        assertFalse(e.getBoolean("has_report"));
        assertEquals("failed", e.getJSONObject("recon").getString("state")); // dir exists, status unreadable
        // a reconstruct report under a scan's run id is not that scan's report
        write(new File(dir, "report_r.json"), "{\"action\":\"reconstruct\",\"status\":\"ok\"}");
        assertNull(ScanLibrary.report(dir, "r"));
        assertNull(ScanLibrary.entry(dir, "missing", null));
        assertNull(ScanLibrary.entry(dir, "../r", null));
        assertEquals(0, ScanLibrary.list(new File(dir, "nope"), null).length());
    }

    @Test
    public void listingWritesNothing() throws Exception {
        File dir = tmp.getRoot();
        capture(dir, "w", 5, 1000L);
        write(new File(dir, "report_w.json"), "{\"action\":\"scan\",\"frames\":1}");
        String[] before = dir.list();
        Arrays.sort(before);
        ScanLibrary.list(dir, null);
        ScanLibrary.entry(dir, "w", null);
        String[] after = dir.list();
        Arrays.sort(after);
        assertEquals(Arrays.asList(before), Arrays.asList(after));
        assertFalse(new File(dir, "recon_w").exists());
    }
}
