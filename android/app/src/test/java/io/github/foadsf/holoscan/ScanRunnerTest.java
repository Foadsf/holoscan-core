package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Test;

/** AN-10: ScanRunner.checkImu surfaces queue/manager errors and missing gyro/accel cleanly. */
public class ScanRunnerTest {
    @Test
    public void validImuPasses() throws Exception {
        JSONObject rep = Report.start("scan", "r1", "test");
        JSONObject imu = new JSONObject("{\"gyro_type\":16,\"accel_type\":1,\"queue\":true}");
        assertTrue(ScanRunner.checkImu(rep, imu));
        assertEquals(0, rep.getJSONArray("errors").length());
    }

    @Test
    public void errorFieldReportsSensorQueueFailureNotMissingGyro() throws Exception {
        JSONObject rep = Report.start("scan", "r2", "test");
        JSONObject imu = new JSONObject("{\"gyro_type\":0,\"accel_type\":0,\"error\":\"no ASensorManager\"}");
        assertFalse(ScanRunner.checkImu(rep, imu));
        JSONArray errs = rep.getJSONArray("errors");
        assertEquals(1, errs.length());
        assertTrue(errs.getString(0).contains("no ASensorManager"));
    }

    @Test
    public void queueFalseReportsFailure() throws Exception {
        JSONObject rep = Report.start("scan", "r3", "test");
        JSONObject imu = new JSONObject("{\"gyro_type\":16,\"accel_type\":1,\"queue\":false}");
        assertFalse(ScanRunner.checkImu(rep, imu));
        assertTrue(rep.getJSONArray("errors").getString(0).contains("IMU sensor queue failed"));
    }

    @Test
    public void missingGyroOrAccelReportsFailure() throws Exception {
        JSONObject rep1 = Report.start("scan", "r4", "test");
        assertFalse(ScanRunner.checkImu(rep1, new JSONObject("{\"gyro_type\":0,\"accel_type\":1,\"queue\":true}")));
        assertTrue(rep1.getJSONArray("errors").getString(0).contains("no gyroscope"));

        JSONObject rep2 = Report.start("scan", "r5", "test");
        assertFalse(ScanRunner.checkImu(rep2, new JSONObject("{\"gyro_type\":16,\"accel_type\":0,\"queue\":true}")));
        assertTrue(rep2.getJSONArray("errors").getString(0).contains("no accelerometer"));
    }
}
