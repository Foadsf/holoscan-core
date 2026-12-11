package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import android.os.Bundle;
import org.json.JSONObject;
import org.junit.Test;

/** AN-9: a malformed marker option must be dropped whole, never silently widened to "any marker". */
public class ScanParamsTest {
    private static Bundle bundle(String... kv) {
        Bundle b = new Bundle();
        for (int i = 0; i + 1 < kv.length; i += 2) b.putString(kv[i], kv[i + 1]);
        return b;
    }

    @Test
    public void malformedMarkerIdsDropTheWholeOption() {
        JSONObject m = ScanParams.marker(bundle("marker", "4x4_50", "marker_size_mm", "60", "marker_ids", "0,abc"));
        assertNull("marker_ids \"0,abc\" must drop the marker option, not widen it to any id", m);
    }

    @Test
    public void nonNumericMarkerIdsDropTheWholeOption() {
        assertNull(ScanParams.marker(bundle("marker_ids", "abc")));
    }

    @Test
    public void malformedMarkerSizeDropsTheWholeOption() {
        JSONObject m = ScanParams.marker(bundle("marker", "4x4_50", "marker_size_mm", "60x", "marker_ids", "0"));
        assertNull("a bad marker_size_mm must drop the marker option, not silently become 60 mm", m);
    }

    @Test
    public void validMarkerIsKept() {
        JSONObject m = ScanParams.marker(bundle("marker", "5x5_100", "marker_size_mm", "80", "marker_ids", "0,3"));
        assertNotNull(m);
        assertEquals("5x5_100", m.optString("marker"));
        assertEquals(80.0, m.optDouble("marker_size_mm"), 1e-9);
        assertEquals(2, m.optJSONArray("marker_ids").length());
        assertEquals(0, m.optJSONArray("marker_ids").optInt(0));
        assertEquals(3, m.optJSONArray("marker_ids").optInt(1));
    }

    @Test
    public void markerWithOnlyDictKeepsDefaults() {
        JSONObject m = ScanParams.marker(bundle("marker", "4x4_50"));
        assertNotNull(m);
        assertEquals(60.0, m.optDouble("marker_size_mm"), 1e-9);
        assertTrue(m.has("marker_ids"));
        assertEquals(0, m.optJSONArray("marker_ids").length());
    }

    @Test
    public void noMarkerExtrasIsNull() {
        assertNull(ScanParams.marker(bundle()));
        assertNull(ScanParams.marker(null));
    }
}
