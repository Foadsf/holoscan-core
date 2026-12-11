package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;
import org.json.JSONObject;
import org.junit.Test;

/** AN-8: concurrent Report.write calls for the same run id must never produce a torn report file. */
public class ReportTest {
    /**
     * A disk-backed directory for the race: on tmpfs fsync is ~25 us, so two
     * writers' file phases never overlap; on disk fsync is tens of ms and the
     * shared .tmp file is genuinely contended.
     */
    private static File diskDir() throws Exception {
        File d = new File("build/report-test-tmp-" + System.nanoTime());
        if (!d.mkdirs()) throw new IllegalStateException("cannot create " + d);
        return d;
    }

    private static void deleteRecursively(File f) {
        if (f.isDirectory()) for (File c : f.listFiles()) deleteRecursively(c);
        f.delete();
    }

    private static JSONObject report(String runId, String marker, int padKb) {
        JSONObject r = Report.start("scan", runId, "test");
        StringBuilder pad = new StringBuilder();
        for (int i = 0; i < padKb * 1024; i++) pad.append(marker.charAt(0));
        Report.put(r, "pad", pad.toString());
        Report.put(r, "marker", marker);
        return r;
    }

    @Test
    public void concurrentWritesNeverTear() throws Exception {
        File dir = diskDir();
        try {
            // Eight writers with different payloads racing on the same run id.
            // On the fixed .tmp name most writers fail outright (the first rename
            // takes the shared tmp away under them: "cannot rename ...tmp") and a
            // writer that opened the tmp before a rename can still write into the
            // published file afterwards, leaving a torn mix. Unique temp names
            // per write fix both.
            AtomicInteger failures = new AtomicInteger(0);
            AtomicInteger torn = new AtomicInteger(0);
            for (int round = 0; round < 20; round++) {
                final JSONObject[] writers = new JSONObject[8];
                for (int i = 0; i < writers.length; i++) {
                    writers[i] = report("r", i % 2 == 0 ? "A" : "B", i % 2 == 0 ? 8 : 4);
                }
                CountDownLatch go = new CountDownLatch(1);
                CountDownLatch done = new CountDownLatch(writers.length);
                for (final JSONObject r : writers) {
                    new Thread(new Runnable() {
                        @Override public void run() {
                            try {
                                go.await();
                                Report.write(dir, "r", r);
                            } catch (Exception e) {
                                failures.incrementAndGet();
                            } finally {
                                done.countDown();
                            }
                        }
                    }).start();
                }
                go.countDown();
                done.await();
                File out = new File(dir, "report_r.json");
                assertTrue("report file must exist after concurrent writes", out.isFile());
                String text = new String(Files.readAllBytes(out.toPath()), StandardCharsets.UTF_8);
                JSONObject read;
                try {
                    read = new JSONObject(text);
                } catch (Exception e) {
                    torn.incrementAndGet();
                    continue;
                }
                String marker = read.optString("marker", "?");
                String pad = read.optString("pad", "");
                boolean consistent = ("A".equals(marker) || "B".equals(marker))
                        && pad.length() > 0 && pad.replace(marker, "").isEmpty();
                if (!consistent) torn.incrementAndGet();
            }
            assertEquals("concurrent writes must not fail (shared .tmp name)", 0, failures.get());
            assertEquals("no torn report observed in 20 concurrent rounds", 0, torn.get());
        } finally {
            deleteRecursively(dir);
        }
    }

    @Test
    public void sequentialWriteRoundTrips() throws Exception {
        File dir = diskDir();
        try {
            JSONObject r = Report.start("scan", "r1", "test");
            Report.put(r, "frames", 12);
            File out = Report.write(dir, "r1", r);
            JSONObject read = new JSONObject(new String(Files.readAllBytes(out.toPath()), StandardCharsets.UTF_8));
            assertEquals(12, read.optInt("frames"));
            assertEquals("r1", read.optString("run_id"));
        } finally {
            deleteRecursively(dir);
        }
    }
}
