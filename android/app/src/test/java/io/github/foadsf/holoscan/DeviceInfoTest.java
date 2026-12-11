package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import android.hardware.camera2.CameraCharacteristics;
import android.os.Build;
import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Test;

/** AN-2 (#21): lens_distortion must hold exactly the 5-float LENS_DISTORTION, never the 6-float radial array. */
public class DeviceInfoTest {
    private static CameraCharacteristics chars() {
        CameraCharacteristics c = new CameraCharacteristics();
        c.put(CameraCharacteristics.LENS_FACING, CameraCharacteristics.LENS_FACING_BACK);
        c.put(CameraCharacteristics.SENSOR_ORIENTATION, 90);
        c.put(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE,
                CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME);
        return c;
    }

    @Test
    public void radialSixFloatsAreNotLensDistortion() {
        Build.VERSION.SDK_INT = 36;
        CameraCharacteristics c = chars();
        // API 28+ HAL publishes no LENS_DISTORTION, only the deprecated 6-float radial array.
        c.put(CameraCharacteristics.LENS_RADIAL_DISTORTION, new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f});
        JSONObject o = DeviceInfo.camera(c, false);
        assertTrue("lens_distortion must be null when only the 6-float radial array exists",
                o.isNull("lens_distortion"));
        assertTrue("the radial array is kept under its own diagnostic key",
                o.has("lens_radial_distortion"));
        JSONArray radial = o.optJSONArray("lens_radial_distortion");
        assertEquals(6, radial.length());
    }

    @Test
    public void radialSixFloatsAreNotLensDistortionOnApi25() {
        Build.VERSION.SDK_INT = 25;
        try {
            CameraCharacteristics c = chars();
            c.put(CameraCharacteristics.LENS_RADIAL_DISTORTION, new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f});
            JSONObject o = DeviceInfo.camera(c, false);
            assertTrue("lens_distortion must be null on API 23-27 (radial array is not Brown-Conrady)",
                    o.isNull("lens_distortion"));
        } finally {
            Build.VERSION.SDK_INT = 36;
        }
    }

    @Test
    public void fiveFloatDistortionIsRecorded() {
        Build.VERSION.SDK_INT = 36;
        CameraCharacteristics c = chars();
        c.put(CameraCharacteristics.LENS_DISTORTION, new float[]{0.01f, -0.02f, 0.003f, 0.001f, -0.001f});
        c.put(CameraCharacteristics.LENS_RADIAL_DISTORTION, new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f});
        JSONObject o = DeviceInfo.camera(c, false);
        JSONArray d = o.optJSONArray("lens_distortion");
        assertEquals(5, d.length());
        assertEquals(0.01, d.optDouble(0), 1e-6);
    }

    @Test
    public void malformedDistortionLengthIsRejected() {
        Build.VERSION.SDK_INT = 36;
        CameraCharacteristics c = chars();
        c.put(CameraCharacteristics.LENS_DISTORTION, new float[]{0.01f, -0.02f, 0.003f, 0.001f, -0.001f, 0.5f});
        JSONObject o = DeviceInfo.camera(c, false);
        assertTrue("a 6-float LENS_DISTORTION must not be recorded as the 5-float field",
                o.isNull("lens_distortion"));
    }

    @Test
    public void noDistortionAtAllIsNull() {
        Build.VERSION.SDK_INT = 36;
        JSONObject o = DeviceInfo.camera(chars(), false);
        assertTrue(o.isNull("lens_distortion"));
    }
}
