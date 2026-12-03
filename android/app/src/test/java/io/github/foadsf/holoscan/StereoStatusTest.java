package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.json.JSONObject;
import org.junit.Test;

/** StereoStatus: the pre-scan answer to "will this scan have the tele (metric scale)?". */
public class StereoStatusTest {
    @Test
    public void readyWhenCameraListedAndNoFailedProbe() throws Exception {
        JSONObject s = StereoStatus.status(true, "2", true, null, null, -1);
        assertTrue(s.getBoolean("ready"));
        assertEquals("", s.getString("message"));
        assertFalse(s.has("last_probe"));
        JSONObject ok = StereoStatus.status(true, "2", true, true, "wide | tele pairs", 12);
        assertTrue(ok.getBoolean("ready"));
        assertEquals(12, ok.getJSONObject("last_probe").getLong("age_s"));
    }

    @Test
    public void missingCameraIsReportedBeforeTheScan() throws Exception {
        JSONObject s = StereoStatus.status(true, "2", false, null, null, -1);
        assertFalse(s.getBoolean("ready"));
        assertTrue(s.getString("message").contains("camera 2 is missing"));
        assertTrue(s.getString("message").contains("IMU"));
    }

    @Test
    public void failedProbeIsReportedBeforeTheNextScan() throws Exception {
        // scan 114350: camera 2 listed but no pair headers
        String why = "camera 2 gave 0 of 8 frames with a wide | tele pair header";
        JSONObject s = StereoStatus.status(true, "2", true, false, why, 30);
        assertFalse(s.getBoolean("ready"));
        assertTrue(s.getString("message").contains(why));
        assertTrue(StereoStatus.fallbackWarning(why).startsWith("MONO"));
    }

    @Test
    public void noStereoProfileMeansNothingToWarnAbout() throws Exception {
        // negative control: a phone without a stereo calibration is never "expected" to be stereo
        JSONObject s = StereoStatus.status(false, null, false, false, "no stereo calibration", 5);
        assertFalse(s.getBoolean("expected"));
        assertEquals("", s.getString("message"));
    }

    @Test
    public void recordedProbeFeedsCurrent() throws Exception {
        StereoStatus.recordProbe(false, "camera 2 did not open: x", 1_000);
        JSONObject s = StereoStatus.current(true, "2", true, 11_000);
        assertFalse(s.getBoolean("ready"));
        assertEquals(10, s.getJSONObject("last_probe").getLong("age_s"));
        StereoStatus.recordProbe(true, "ok", 20_000);
        assertTrue(StereoStatus.current(true, "2", true, 21_000).getBoolean("ready"));
    }
}
