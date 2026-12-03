package io.github.foadsf.holoscan;

import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;

/**
 * Flash modes of a scan and the per-frame bookkeeping of the interleaved one. Pure logic (the Camera2 constants are
 * compile-time ints), so it runs in JVM unit tests. The twin mirrors it in python/holoscan_core/twin_app.py
 * (flash_params, flash_lit).
 *
 * "interleave": the scan repeats a burst of `period` requests, the first with FLASH_MODE TORCH and the rest OFF, at a
 * manual exposure (AE off) so the light cannot change the exposure. Lit frames carry header flag bit 0; tracking and
 * the VI-BA use the clean unlit ones (not the frame after a lit one, whose top rows the LED still lights), and a lit
 * frame minus its clean neighbours is the flash-only image.
 */
final class FlashPlan {
    static final String OFF = "off", TORCH = "torch", INTERLEAVE = "interleave";
    /**
     * The SM-N950F switches the LED about 6 ms after a lit frame starts and off at the same point of the next frame
     * (docs/studies/flash.md): the frame after a lit one has lit top rows and is no clean ambient either. A burst
     * therefore holds the lit frame, that spill frame and at least one clean frame.
     */
    static final int MIN_PERIOD = 3, MAX_PERIOD = 8, DEFAULT_PERIOD = 4;

    private FlashPlan() {
    }

    /** The flash extra: "off", "torch" or "interleave"; null or anything else = null (keep the UI's torch choice). */
    static String mode(String extra) {
        if (extra == null) return null;
        String m = extra.trim().toLowerCase(java.util.Locale.US);
        return OFF.equals(m) || TORCH.equals(m) || INTERLEAVE.equals(m) ? m : null;
    }

    /** Frames per burst: one lit, period - 1 unlit. Clamped to [MIN_PERIOD, MAX_PERIOD]. */
    static int period(int requested) {
        return Math.min(Math.max(requested, MIN_PERIOD), MAX_PERIOD);
    }

    /** FLASH_MODE of request k of the burst (k = 0 is the lit one). */
    static int requestFlashMode(int k) {
        return k == 0 ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF;
    }

    /** Header bit 0 "torch": the capture result reports FLASH_MODE TORCH for this frame (what the HAL applied). */
    static int frameFlags(int flags, Integer resultFlashMode) {
        return resultFlashMode != null && resultFlashMode == CaptureResult.FLASH_MODE_TORCH
                ? flags | FrameHeader.FLAG_TORCH : flags & ~FrameHeader.FLAG_TORCH;
    }

    /** Per-frame tallies of an interleaved scan: what was asked, what the HAL reported, and FLASH_STATE. */
    static final class Tally {
        int frames, litRequested, litReported, firedOnLit, firedOnUnlit, mismatch;

        /** One recorded frame: request and result FLASH_MODE, and the result's FLASH_STATE (nulls = not reported). */
        synchronized void add(Integer requestMode, Integer resultMode, Integer state) {
            frames++;
            boolean asked = requestMode != null && requestMode == CaptureRequest.FLASH_MODE_TORCH;
            boolean reported = resultMode != null && resultMode == CaptureResult.FLASH_MODE_TORCH;
            boolean fired = state != null && state == CaptureResult.FLASH_STATE_FIRED;
            if (asked) litRequested++;
            if (reported) litReported++;
            if (asked != reported) mismatch++;
            if (fired && reported) firedOnLit++;
            if (fired && !reported) firedOnUnlit++;
        }
    }
}
