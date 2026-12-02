package io.github.foadsf.holoscan;

import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;

/**
 * When a manual focus request counts as held. Pure logic (the Camera2 constants are compile-time ints), so it runs
 * in JVM unit tests. The twin mirrors it in python/holoscan_core/twin_app.py (focus_hold_rule).
 */
final class FocusHold {
    /** Reported distance must match the request: LENS_FOCUS_DISTANCE is in diopters (APPROXIMATE or CALIBRATED). */
    static final String RULE_DISTANCE = "distance";
    /**
     * Lens not moving with AF off: an UNCALIBRATED focuser (or one that does not say) reports a distance that need
     * not echo the request, so a distance mismatch there is no evidence that the lens moved.
     */
    static final String RULE_LENS_STATE = "lens_state";
    /** Reported focus within this of the requested one counts as held (the rule of the camera-0 calibration). */
    static final float TOL_DIOPTERS = 0.05f;

    private FocusHold() {
    }

    /** The rule for a camera's LENS_INFO_FOCUS_DISTANCE_CALIBRATION (null = not reported). */
    static String rule(Integer calibration) {
        return calibration != null
                && (calibration == CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE
                || calibration == CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED)
                ? RULE_DISTANCE : RULE_LENS_STATE;
    }

    /**
     * One capture result shows the hold: AF mode OFF, and either the requested distance (distance rule, lens not
     * moving or not reported) or a reported lens state that is not MOVING (lens-state rule: without a lens state
     * there is no evidence at all, so it does not count).
     */
    static boolean held(String rule, Integer afMode, Integer lensState, float reported, float requested) {
        if (afMode == null || afMode != CaptureRequest.CONTROL_AF_MODE_OFF) return false;
        boolean moving = lensState != null && lensState == CaptureResult.LENS_STATE_MOVING;
        if (RULE_DISTANCE.equals(rule)) return !moving && Math.abs(reported - requested) <= TOL_DIOPTERS;
        return lensState != null && !moving;
    }

    /**
     * A frame's header flags on a stream whose capture results cannot show focus (the wide | tele stereo bridge
     * echoes the requested AF mode and focus without applying them): bit 2 "focus held" is cleared, other bits kept.
     */
    static int frameFlags(int flags, boolean focusUnverified) {
        return focusUnverified ? flags & ~FrameHeader.FLAG_AF_LOCKED : flags;
    }

    /** Whether controls.focus reports the hold: never on such a stream, else what the capture results showed. */
    static boolean reportedHeld(boolean held, boolean focusUnverified) {
        return held && !focusUnverified;
    }
}
