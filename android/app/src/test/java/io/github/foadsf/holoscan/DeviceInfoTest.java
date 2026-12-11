package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Test;

/** AN-2 / Issue #21: DeviceInfo distortion selection across API levels (21..36). */
public class DeviceInfoTest {
    @Test
    public void api28PlusFiveFloatDistortionIsRecorded() throws Exception {
        float[] d = new float[]{0.01f, -0.02f, 0.003f, 0.001f, -0.001f};
        Object out = DeviceInfo.selectDistortion(28, d);
        assertTrue(out instanceof JSONArray);
        JSONArray a = (JSONArray) out;
        assertEquals(5, a.length());
        assertEquals(0.01, a.getDouble(0), 1e-6);
        assertEquals(-0.001, a.getDouble(4), 1e-6);
    }

    @Test
    public void api23To27NeverWritesRadialDistortionIntoLensDistortion() throws Exception {
        float[] six = new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
        assertSame(JSONObject.NULL, DeviceInfo.selectDistortion(25, new float[]{0.01f, -0.02f, 0.003f, 0.001f, -0.001f}));
        Object rad = DeviceInfo.selectRadialDistortion(25, six);
        assertTrue(rad instanceof JSONArray);
        assertEquals(6, ((JSONArray) rad).length());
    }

    @Test
    public void nonFiveFloatDistortionIsRejectedEvenOnApi28Plus() {
        assertSame(JSONObject.NULL, DeviceInfo.selectDistortion(35, new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}));
        assertSame(JSONObject.NULL, DeviceInfo.selectDistortion(35, new float[]{0.1f, 0.2f, 0.3f, 0.4f}));
        assertSame(JSONObject.NULL, DeviceInfo.selectDistortion(35, null));
    }

    @Test
    public void api21ReturnsNullForBothDistortionFields() {
        float[] d = new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f};
        assertSame(JSONObject.NULL, DeviceInfo.selectDistortion(21, d));
        assertSame(JSONObject.NULL, DeviceInfo.selectRadialDistortion(21, d));
    }
}
