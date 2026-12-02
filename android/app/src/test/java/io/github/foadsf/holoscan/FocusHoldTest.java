package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/** FocusHold: which evidence counts as a held manual focus, per focus-distance calibration level. */
public class FocusHoldTest {
    // Camera2 values: calibration UNCALIBRATED 0, APPROXIMATE 1, CALIBRATED 2; AF mode OFF 0, AUTO 1;
    // lens state STATIONARY 0, MOVING 1. Literal on purpose, so the test checks the rule against the platform's
    // published numbers rather than against the constants the rule itself uses.
    private static final int OFF = 0, AUTO = 1, STATIONARY = 0, MOVING = 1;

    @Test
    public void ruleFollowsCalibration() {
        assertEquals(FocusHold.RULE_LENS_STATE, FocusHold.rule(0));
        assertEquals(FocusHold.RULE_DISTANCE, FocusHold.rule(1));
        assertEquals(FocusHold.RULE_DISTANCE, FocusHold.rule(2));
        assertEquals(FocusHold.RULE_LENS_STATE, FocusHold.rule(null));
    }

    @Test
    public void uncalibratedIgnoresTheReportedDistance() {
        String r = FocusHold.rule(0);
        // the false negative this rule exists for: the lens is held but the reported value does not echo the request
        assertTrue(FocusHold.held(r, OFF, STATIONARY, 7.3f, 3.6f));
        assertTrue(FocusHold.held(r, OFF, STATIONARY, Float.NaN, 3.6f));
        // negative controls: moving lens, no lens state (no evidence), AF still on
        assertFalse(FocusHold.held(r, OFF, MOVING, 3.6f, 3.6f));
        assertFalse(FocusHold.held(r, OFF, null, 3.6f, 3.6f));
        assertFalse(FocusHold.held(r, AUTO, STATIONARY, 3.6f, 3.6f));
        assertFalse(FocusHold.held(r, null, STATIONARY, 3.6f, 3.6f));
    }

    @Test
    public void calibratedNeedsTheRequestedDistance() {
        String r = FocusHold.rule(2);
        assertTrue(FocusHold.held(r, OFF, STATIONARY, 3.6344f, 3.6344f));
        assertTrue(FocusHold.held(r, OFF, null, 3.64f, 3.6f));           // within 0.05 D, lens state not reported
        assertFalse(FocusHold.held(r, OFF, STATIONARY, 3.7f, 3.6f));      // 0.1 D off: the request did not land
        assertFalse(FocusHold.held(r, OFF, STATIONARY, 7.3f, 3.6f));      // what the uncalibrated rule accepts
        assertFalse(FocusHold.held(r, OFF, STATIONARY, Float.NaN, 3.6f));
        assertFalse(FocusHold.held(r, OFF, MOVING, 3.6f, 3.6f));
        assertFalse(FocusHold.held(r, AUTO, STATIONARY, 3.6f, 3.6f));
    }

    @Test
    public void stereoBridgeNeverReportsAHeldFocus() {
        // flag bits (docs/FORMAT.md): 1 AE locked, 2 focus held, 3 OIS on; literal, as above
        final int ae = 1 << 1, focus = 1 << 2, ois = 1 << 3;
        // the bridge echoes AF off and the requested distance: bit 2 is cleared, the other bits stay
        assertEquals(ae | ois, FocusHold.frameFlags(ae | focus | ois, true));
        assertEquals(0, FocusHold.frameFlags(focus, true));
        assertFalse(FocusHold.reportedHeld(true, true));
        // negative controls: a mono stream keeps what its results showed
        assertEquals(ae | focus | ois, FocusHold.frameFlags(ae | focus | ois, false));
        assertTrue(FocusHold.reportedHeld(true, false));
        assertFalse(FocusHold.reportedHeld(false, false));
    }
}
