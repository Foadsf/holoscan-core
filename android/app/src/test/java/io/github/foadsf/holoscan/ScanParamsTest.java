package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Test;

/** AN-9 / PY-25: ScanParams.parseMarker and run_id sanitization parity with twin_app.py. */
public class ScanParamsTest {
    @Test
    public void absentMarkerExtrasReturnNullForDefaultMarker() {
        assertNull(ScanParams.parseMarker(null, null, null, null));
    }

    @Test
    public void validMarkerExtrasParseCompletely() throws Exception {
        JSONObject m = ScanParams.parseMarker("5x5_100", "80.5", "0, 3, 7", "true");
        assertNotNull(m);
        assertFalse(m.has("marker_error"));
        assertEquals("5x5_100", m.getString("marker"));
        assertEquals(80.5, m.getDouble("marker_size_mm"), 1e-6);
        JSONArray ids = m.getJSONArray("marker_ids");
        assertEquals(3, ids.length());
        assertEquals(0, ids.getInt(0));
        assertEquals(3, ids.getInt(1));
        assertEquals(7, ids.getInt(2));
        assertTrue(m.getBoolean("marker_apply"));
    }

    @Test
    public void malformedMarkerExtrasDisableMarkerInsteadOfFallingBackToDefault() {
        for (JSONObject m : new JSONObject[]{
                ScanParams.parseMarker("5x5_100", "80x", "0", null),
                ScanParams.parseMarker("4x4_50", "-5", "0", null),
                ScanParams.parseMarker("4x4_50", "NaN", "0", null),
                ScanParams.parseMarker("4x4_50", "60", "0,bad", null),
        }) {
            assertNotNull("malformed marker must not return null (which ReconRunner maps to DEFAULT_MARKER)", m);
            assertEquals("off", m.optString("marker"));
            assertTrue("malformed marker must record marker_error", m.has("marker_error"));
        }
    }

    @Test
    public void sanitizeRunIdMatchesTwinSafeAlphabet() {
        assertEquals("ok-1_X.2", ScanParams.sanitize("ok-1_X.2"));
        assertEquals("x", ScanParams.sanitize("../x"));
        assertEquals("a_b", ScanParams.sanitize("a/b"));
        assertEquals("a_b", ScanParams.sanitize("a..b"));
        assertEquals("hidden", ScanParams.sanitize(".hidden"));
        assertEquals("run", ScanParams.sanitize("..."));
        String longId = new String(new char[100]).replace('\0', 'a');
        assertEquals(64, ScanParams.sanitize(longId).length());
    }
}
