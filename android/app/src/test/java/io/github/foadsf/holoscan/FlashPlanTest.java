package io.github.foadsf.holoscan;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;

import org.junit.Test;

/** FlashPlan: the flash extra, the burst pattern, header bit 0 and the per-frame tallies. */
public class FlashPlanTest {
    // Camera2 values, literal on purpose: FLASH_MODE OFF 0, SINGLE 1, TORCH 2; FLASH_STATE READY 2, FIRED 3.
    private static final int MODE_OFF = 0, MODE_TORCH = 2, READY = 2, FIRED = 3;

    @Test
    public void modeAcceptsOnlyKnownValues() {
        assertEquals("interleave", FlashPlan.mode(" Interleave "));
        assertEquals("torch", FlashPlan.mode("torch"));
        assertEquals("off", FlashPlan.mode("off"));
        assertNull(FlashPlan.mode("strobe"));
        assertNull(FlashPlan.mode(null));
    }

    @Test
    public void periodIsClamped() {
        assertEquals(3, FlashPlan.period(0));
        assertEquals(3, FlashPlan.period(2)); // lit + spill + at least one clean frame
        assertEquals(4, FlashPlan.period(4));
        assertEquals(8, FlashPlan.period(99));
    }

    @Test
    public void onlyTheFirstRequestOfABurstIsLit() {
        assertEquals(MODE_TORCH, FlashPlan.requestFlashMode(0));
        assertEquals(MODE_OFF, FlashPlan.requestFlashMode(1));
        assertEquals(MODE_OFF, FlashPlan.requestFlashMode(2));
    }

    @Test
    public void bit0FollowsTheResultNotTheRequest() {
        final int ae = 1 << 1;
        assertEquals(ae | 1, FlashPlan.frameFlags(ae, MODE_TORCH));
        assertEquals(ae, FlashPlan.frameFlags(ae | 1, MODE_OFF));
        assertEquals(ae, FlashPlan.frameFlags(ae | 1, null));
    }

    @Test
    public void tallyCountsMismatchAndStrayFiring() {
        FlashPlan.Tally t = new FlashPlan.Tally();
        t.add(MODE_TORCH, MODE_TORCH, FIRED);   // lit as asked
        t.add(MODE_OFF, MODE_OFF, READY);       // unlit as asked
        t.add(MODE_OFF, MODE_OFF, FIRED);       // HAL says fired on an unlit frame: counted, not hidden
        t.add(MODE_TORCH, MODE_OFF, READY);     // request not applied
        assertEquals(4, t.frames);
        assertEquals(2, t.litRequested);
        assertEquals(1, t.litReported);
        assertEquals(1, t.firedOnLit);
        assertEquals(1, t.firedOnUnlit);
        assertEquals(1, t.mismatch);
    }
}
