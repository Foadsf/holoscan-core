package io.github.foadsf.holoscan;

import android.annotation.SuppressLint;
import android.graphics.ImageFormat;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.media.ImageReader;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Range;
import android.util.Size;
import android.view.Surface;

import java.util.Collections;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/** One camera streaming YUV_420_888 into a FramePairer, with AE/AF converged and locked when the device can. */
final class CameraCapture {
    private final CameraManager cm;
    private final String cameraId;
    private final CameraCharacteristics chars;
    private Size size;
    private final Range<Integer> fpsRange;
    private Surface preview;
    private volatile boolean previewActive;
    private final StringBuilder configureLog = new StringBuilder();
    private final HandlerThread thread = new HandlerThread("holoscan-core-camera");
    private Handler handler;
    private ImageReader reader;
    private volatile CameraDevice camera;
    private CameraCaptureSession session;
    private CaptureRequest.Builder builder;
    private final Object requestLock = new Object();
    private FramePairer pairer;
    /** Set by close(): a camera that opens after this point has no owner and is closed at once (AN-7). */
    private volatile boolean closed;
    private volatile String failure;
    private volatile Integer aeState, afState;
    private volatile boolean aeLockSeen;
    private volatile int results;
    boolean aeLocked, afLocked, awbLocked;
    private boolean awbLockAvailable;
    // Exposure cap: hand-held scans blur at the 20 ms indoor AE picks. After AE converges, a longer exposure is
    // replaced by a manual one at the cap with ISO raised by the same factor (up to the sensor's maximum).
    private long exposureCapNs;
    /** "auto_locked", "manual_capped" or "auto_unlocked"; the AE values are what AE converged to before the cap. */
    String exposureMode = "auto_unlocked";
    long aeExposureNs, manualExposureNs;
    int aeIso, manualIso;
    /** Brightness the cap could not recover because ISO hit its maximum (1 = none). */
    double gainShortfall = 1.0;
    String exposureNote;
    /**
     * How focus is held for the scan: "manual" (AF off at the distance AF settled on, confirmed by the capture
     * results), "manual_requested_not_seen", "af_locked" / "af_unlocked" (no manual focus: the AF lock as before),
     * or "fixed" (no focuser).
     */
    String focusMode = "fixed";
    /** Where AF settled before the handoff, and the distance requested with AF off (diopters; NaN = none). */
    float afFocusDiopters = Float.NaN, focusDiopters = Float.NaN;
    boolean focusHeld;
    String focusNote;
    /** FocusHold rule that judged the hold ("distance" or "lens_state"); null when no manual focus was requested. */
    String focusRule;

    CameraCapture(CameraManager cm, String cameraId, int reqW, int reqH, int fps) throws CameraAccessException {
        this.cm = cm;
        this.cameraId = cameraId;
        this.chars = cm.getCameraCharacteristics(cameraId);
        this.size = nearest(DeviceInfo.yuvSizeArray(chars), reqW, reqH);
        this.fpsRange = pickFps(chars, fps);
    }

    Size size() {
        return size;
    }

    Range<Integer> fpsRange() {
        return fpsRange;
    }

    FramePairer pairer() {
        return pairer;
    }

    CameraCharacteristics characteristics() {
        return chars;
    }

    static Size nearest(Size[] sizes, int w, int h) {
        Size best = null;
        long bestScore = Long.MAX_VALUE;
        for (Size s : sizes) {
            long score = Math.abs(s.getWidth() - w) + Math.abs(s.getHeight() - h);
            if (score < bestScore) {
                bestScore = score;
                best = s;
            }
        }
        return best != null ? best : new Size(w, h);
    }

    static Range<Integer> pickFps(CameraCharacteristics c, int fps) {
        Range<Integer>[] all = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
        Range<Integer> best = null;
        if (all != null) {
            for (Range<Integer> r : all) {
                if (best == null || Math.abs(r.getUpper() - fps) < Math.abs(best.getUpper() - fps)
                        || (r.getUpper().equals(best.getUpper()) && r.getUpper() - r.getLower() < best.getUpper() - best.getLower())) {
                    best = r;
                }
            }
        }
        return best;
    }

    /** Optional on-screen preview; call before open(). Dropped automatically if the device cannot stream both. */
    void setPreview(Surface s) {
        preview = s;
    }

    boolean previewActive() {
        return previewActive;
    }

    /** Session attempts in order: requested size with preview, without preview, then smaller YUV sizes. */
    String configureLog() {
        return configureLog.toString();
    }

    /** Opens the camera and starts the (unlocked, auto-exposure) repeating request. Throws on any failure. */
    @SuppressLint("MissingPermission")
    void open() throws Exception {
        try {
            thread.start();
            handler = new Handler(thread.getLooper());
            CountDownLatch opened = new CountDownLatch(1);
            cm.openCamera(cameraId, new CameraDevice.StateCallback() {
                // Synchronized against close() (AN-7, matching IdlePreview): a late onOpened after timeout/close
                // closes the device immediately instead of leaking it.
                @Override public void onOpened(CameraDevice d) {
                    synchronized (CameraCapture.this) {
                        if (closed) { d.close(); return; }
                        camera = d;
                    }
                    opened.countDown();
                }
                @Override public void onDisconnected(CameraDevice d) { failure = "camera disconnected"; d.close(); opened.countDown(); }
                @Override public void onError(CameraDevice d, int e) { failure = "camera error " + e; d.close(); opened.countDown(); }
            }, handler);
            if (!opened.await(10, TimeUnit.SECONDS)) throw new IllegalStateException("camera open timed out");
            if (camera == null) throw new IllegalStateException(failure != null ? failure : "camera not opened");
            // Some HALs (LEGACY/LIMITED, odd vendor stream tables) reject YUV + preview or the requested size:
            // degrade instead of failing the scan, and record every attempt.
            Size[] all = DeviceInfo.yuvSizeArray(chars);
            java.util.List<Size> sizes = new java.util.ArrayList<>();
            sizes.add(size);
            for (Size s : smallerThan(all, size)) if (sizes.size() < 4) sizes.add(s);
            for (Size s : sizes) {
                if (preview != null && s == size && tryConfigure(s, true)) break;
                if (tryConfigure(s, false)) break;
            }
            if (session == null) throw new IllegalStateException("no capture session could be configured: " + configureLog);
            synchronized (requestLock) {
                builder = baseRequest();
                session.setRepeatingRequest(builder.build(), callback, handler);
            }
        } catch (Exception e) {
            // Timeout, open failure, or session configure failure: mark closed and tear down device + HandlerThread.
            close();
            throw e;
        }
    }

    private boolean tryConfigure(Size s, boolean withPreview) throws Exception {
        if (reader != null) reader.close();
        pairer = new FramePairer(chars, s.getWidth(), s.getHeight());
        reader = ImageReader.newInstance(s.getWidth(), s.getHeight(), ImageFormat.YUV_420_888, 8);
        reader.setOnImageAvailableListener(pairer, handler);
        java.util.List<Surface> targets = new java.util.ArrayList<>();
        targets.add(reader.getSurface());
        if (withPreview) targets.add(preview);
        failure = null;
        CountDownLatch configured = new CountDownLatch(1);
        camera.createCaptureSession(targets, new CameraCaptureSession.StateCallback() {
            @Override public void onConfigured(CameraCaptureSession cs) { session = cs; configured.countDown(); }
            @Override public void onConfigureFailed(CameraCaptureSession cs) { failure = "configure failed"; configured.countDown(); }
        }, handler);
        boolean ok = configured.await(10, TimeUnit.SECONDS) && session != null;
        configureLog.append(configureLog.length() == 0 ? "" : "; ").append(s.getWidth()).append('x').append(s.getHeight())
                .append(withPreview ? "+preview" : "").append(ok ? " ok" : " " + (failure != null ? failure : "timeout"));
        if (ok) {
            size = s;
            previewActive = withPreview;
            pairer.mirror = !withPreview; // no preview stream: show the recorded frames instead
        }
        return ok;
    }

    /** YUV sizes strictly smaller in area than ref, largest first. */
    static java.util.List<Size> smallerThan(Size[] all, Size ref) {
        java.util.List<Size> out = new java.util.ArrayList<>();
        long a = (long) ref.getWidth() * ref.getHeight();
        for (Size s : all) if ((long) s.getWidth() * s.getHeight() < a) out.add(s);
        Collections.sort(out, (x, y) -> Long.compare((long) y.getWidth() * y.getHeight(), (long) x.getWidth() * x.getHeight()));
        return out;
    }

    private final CameraCaptureSession.CaptureCallback callback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest req, TotalCaptureResult r) {
            aeState = r.get(CaptureResult.CONTROL_AE_STATE);
            afState = r.get(CaptureResult.CONTROL_AF_STATE);
            aeLockSeen = Boolean.TRUE.equals(r.get(CaptureResult.CONTROL_AE_LOCK));
            results++;
            long[] ring = tsRing;
            Long ts = r.get(CaptureResult.SENSOR_TIMESTAMP);
            if (ring != null && ts != null) {
                synchronized (ring) {
                    ring[tsCount % ring.length] = ts;
                    tsCount++;
                }
            }
            pairer.onResult(r);
        }
    };

    private volatile long[] tsRing;
    private int tsCount;

    /** Starts keeping the last n sensor timestamps (multi-camera sync checks). */
    void recordTimestamps(int n) {
        tsRing = new long[n];
    }

    /** Sensor timestamps kept so far, oldest first. */
    long[] timestamps() {
        long[] ring = tsRing;
        if (ring == null) return new long[0];
        synchronized (ring) {
            int n = Math.min(tsCount, ring.length);
            long[] out = new long[n];
            for (int i = 0; i < n; i++) out[i] = ring[(tsCount - n + i) % ring.length];
            return out;
        }
    }

    int resultCount() {
        return results;
    }

    private CaptureRequest.Builder baseRequest() throws CameraAccessException {
        CaptureRequest.Builder b = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
        b.addTarget(reader.getSurface());
        if (previewActive) b.addTarget(preview);
        b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
        if (fpsRange != null) b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange);
        if (supportsAf()) b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
        setIfSupported(b, CaptureRequest.NOISE_REDUCTION_MODE, CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES,
                CaptureRequest.NOISE_REDUCTION_MODE_OFF);
        setIfSupported(b, CaptureRequest.EDGE_MODE, CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES, CaptureRequest.EDGE_MODE_OFF);
        setIfSupported(b, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
        setIfSupported(b, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        if (Build.VERSION.SDK_INT >= 33) {
            setIfSupported(b, CaptureRequest.STATISTICS_OIS_DATA_MODE, CameraCharacteristics.STATISTICS_INFO_AVAILABLE_OIS_DATA_MODES,
                    CaptureRequest.STATISTICS_OIS_DATA_MODE_ON);
        }
        if (torch && hasFlash() && flashPeriod == 0) b.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_TORCH);
        if (linearTonemap && supportsTonemapCurve()) {
            float[] lin = {0f, 0f, 1f, 1f};
            b.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE);
            b.set(CaptureRequest.TONEMAP_CURVE, new android.hardware.camera2.params.TonemapCurve(lin, lin, lin));
        }
        return b;
    }

    private volatile boolean torch;
    // Flash interleave (FlashPlan): one lit frame in flashPeriod, 0 = off. Set before open().
    private volatile int flashPeriod;
    private boolean linearTonemap;
    // Manual exposure forced by the scan's exposure_us / iso extras (0 = not forced; iso 0 = keep the AE brightness)
    private long forcedExposureNs;
    private int forcedIso;
    /** "interleave" once the lit/unlit burst runs; else "off" (or "torch" via torchOn()). */
    String flashMode = FlashPlan.OFF;
    String flashNote;
    /** What the scan asked for and what the capture results reported after the lock: "linear", "default", ... */
    String tonemapRequested = "default", tonemapReported = "unknown";

    /** Interleaved flash: a burst of `period` requests, the first lit. Needs a flash unit; call before open(). */
    boolean setFlashInterleave(int period) {
        if (!hasFlash()) return false;
        flashPeriod = FlashPlan.period(period);
        return true;
    }

    int flashPeriod() {
        return flashPeriod;
    }

    /** Linear contrast curve (TONEMAP_MODE_CONTRAST_CURVE through (0,0) and (1,1)) where offered; call before open(). */
    void setLinearTonemap(boolean on) {
        linearTonemap = on;
        tonemapRequested = on ? "linear" : "default";
    }

    /** Fixed exposure (µs) and ISO (0 = scale the AE ISO to keep its brightness) after AE converges; 0 µs = AE. */
    void setManualExposure(int us, int iso) {
        forcedExposureNs = Math.max(0, us) * 1000L;
        forcedIso = Math.max(0, iso);
    }

    boolean supportsTonemapCurve() {
        int[] modes = chars.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES);
        if (modes == null) return false;
        for (int m : modes) if (m == CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE) return true;
        return false;
    }

    boolean hasFlash() {
        return Boolean.TRUE.equals(chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE));
    }

    boolean torchOn() {
        return torch && hasFlash();
    }

    /**
     * Continuous torch (AE stays on, so the locked exposure was metered with whatever light was present at lock
     * time). Applied to the running repeating request, or to the next one. False without a flash unit.
     */
    boolean setTorch(boolean on) {
        synchronized (requestLock) {
            if (closed || !hasFlash() || flashPeriod > 0) return false; // closed or interleaved burst owns the flash
            torch = on;
            CaptureRequest.Builder b = builder;
            CameraCaptureSession s = session;
            if (b == null || s == null) return true;
            try {
                b.set(CaptureRequest.FLASH_MODE, on ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF);
                s.setRepeatingRequest(b.build(), callback, handler);
                return true;
            } catch (Exception e) {
                return false;
            }
        }
    }

    private void setIfSupported(CaptureRequest.Builder b, CaptureRequest.Key<Integer> key,
                                    CameraCharacteristics.Key<int[]> avail, int value) {
        int[] modes = chars.get(avail);
        if (modes == null) return;
        for (int m : modes) {
            if (m == value) {
                b.set(key, value);
                return;
            }
        }
    }

    private boolean supportsAf() {
        Float minFocus = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
        int[] modes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
        if (minFocus == null || minFocus <= 0 || modes == null) return false;
        for (int m : modes) if (m == CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE) return true;
        return false;
    }

    /** Longest exposure a scan may use, in µs; 0 keeps the AE exposure. Call before convergeAndLock(). */
    void setExposureCapUs(int us) {
        exposureCapNs = Math.max(0, us) * 1000L;
    }

    boolean supportsManualSensor() {
        int[] caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
        if (caps == null) return false;
        for (int c : caps) if (c == CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) return true;
        return false;
    }

    /**
     * Replaces the converged AE exposure by a manual one at the cap when AE chose a longer one. Same brightness:
     * ISO scales by exposure/cap, clamped to the sensitivity range. Returns true when manual exposure was set.
     */
    private synchronized boolean applyExposureCap() {
        aeExposureNs = pairer.lastExposureNs;
        aeIso = pairer.lastIso;
        if (forcedExposureNs > 0) return forceExposure(forcedExposureNs, forcedIso);
        // interleaved flash: the light must not move the exposure, so AE is switched off at what it converged to
        // (capped as below) rather than locked
        if (flashPeriod > 0 && (exposureCapNs <= 0 || aeExposureNs <= exposureCapNs)) return forceExposure(aeExposureNs, aeIso);
        if (exposureCapNs <= 0) return false;
        if (aeExposureNs <= 0 || aeIso <= 0) {
            exposureNote = "no AE exposure/ISO in the capture results";
            return false;
        }
        if (aeExposureNs <= exposureCapNs) {
            exposureNote = "AE exposure already within the cap";
            return false;
        }
        if (!supportsManualSensor()) {
            exposureNote = "camera lacks MANUAL_SENSOR";
            return false;
        }
        Range<Long> expRange = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        Range<Integer> isoRange = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
        long exp = exposureCapNs;
        if (expRange != null) exp = Math.max(expRange.getLower(), Math.min(expRange.getUpper(), exp));
        double want = aeIso * (double) aeExposureNs / exp;
        int iso = (int) Math.round(want);
        if (isoRange != null) iso = Math.max(isoRange.getLower(), Math.min(isoRange.getUpper(), iso));
        manualExposureNs = exp;
        manualIso = iso;
        gainShortfall = want / iso;
        builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
        builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp);
        builder.set(CaptureRequest.SENSOR_SENSITIVITY, iso);
        if (fpsRange != null) builder.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / fpsRange.getUpper());
        return true;
    }

    /** Manual exposure at exp ns and iso (0 = the AE ISO scaled by AE exposure / exp). False without MANUAL_SENSOR. */
    private synchronized boolean forceExposure(long exp, int iso) {
        if (!supportsManualSensor()) {
            exposureNote = "camera lacks MANUAL_SENSOR: AE stays on";
            return false;
        }
        if (exp <= 0 || (iso <= 0 && (aeExposureNs <= 0 || aeIso <= 0))) {
            exposureNote = "no AE exposure/ISO in the capture results";
            return false;
        }
        Range<Long> expRange = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        Range<Integer> isoRange = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
        if (expRange != null) exp = Math.max(expRange.getLower(), Math.min(expRange.getUpper(), exp));
        double want = iso > 0 ? iso : aeIso * (double) aeExposureNs / exp;
        int is = (int) Math.round(want);
        if (isoRange != null) is = Math.max(isoRange.getLower(), Math.min(isoRange.getUpper(), is));
        manualExposureNs = exp;
        manualIso = is;
        gainShortfall = want / is;
        builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
        builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp);
        builder.set(CaptureRequest.SENSOR_SENSITIVITY, is);
        if (fpsRange != null) builder.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / fpsRange.getUpper());
        return true;
    }

    /**
     * Lets AE/AF converge, then locks what the device allows. Sets aeLocked / afLocked, then holds focus at the
     * AF distance with AF off where the camera has manual focus (see holdFocus).
     */
    void convergeAndLock() throws Exception {
        long t0 = System.nanoTime();
        while (elapsedMs(t0) < 3000 && !(elapsedMs(t0) > 600 && results >= 5 && aeSettled())) Thread.sleep(20);
        boolean manual;
        Boolean lockAvail;
        boolean af;
        synchronized (requestLock) {
            manual = applyExposureCap();
            // the availability key is API 23; below it, try the lock and let the capture result say whether it held
            lockAvail = manual ? Boolean.FALSE
                    : Build.VERSION.SDK_INT >= 23 ? chars.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) : Boolean.TRUE;
            if (Boolean.TRUE.equals(lockAvail)) builder.set(CaptureRequest.CONTROL_AE_LOCK, true);
            // white balance drifting mid-scan corrupts photometric matching and texture: lock it with exposure
            awbLockAvailable = Build.VERSION.SDK_INT >= 23
                    && Boolean.TRUE.equals(chars.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE));
            if (awbLockAvailable) builder.set(CaptureRequest.CONTROL_AWB_LOCK, true);
            af = supportsAf();
            if (af) {
                builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START);
                session.capture(builder.build(), callback, handler);
                builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE);
            }
            session.setRepeatingRequest(builder.build(), callback, handler);
        }
        t0 = System.nanoTime();
        while (elapsedMs(t0) < 2500 && !(elapsedMs(t0) > 200 && (!af || afIsLocked())
                && (!Boolean.TRUE.equals(lockAvail) || aeLockSeen) && (!manual || manualSeen()))) {
            Thread.sleep(20);
        }
        aeLocked = Boolean.TRUE.equals(lockAvail) && aeLockSeen;
        if (manual) {
            String kind = forcedExposureNs > 0 ? "manual_forced" : manualExposureNs < aeExposureNs ? "manual_capped" : "manual_ae";
            exposureMode = manualSeen() ? kind : "manual_requested_not_seen";
            if (!manualSeen()) exposureNote = "HAL still reports " + pairer.lastExposureNs + " ns after 2.5 s";
        } else if (aeLocked) {
            exposureMode = "auto_locked";
        }
        afLocked = af && afIsLocked();
        awbLocked = awbLockAvailable && pairer.awbLockSeen;
        if (af) holdFocus();
        Integer tm = pairer.lastTonemapMode;
        tonemapReported = tm == null ? "unknown" : tm == CaptureResult.TONEMAP_MODE_CONTRAST_CURVE ? "contrast_curve"
                : tm == CaptureResult.TONEMAP_MODE_FAST ? "fast" : tm == CaptureResult.TONEMAP_MODE_HIGH_QUALITY
                ? "high_quality" : "mode_" + tm;
        if (flashPeriod > 0) startFlashBurst(manual);
    }

    /**
     * Replaces the repeating request by a repeating burst of flashPeriod requests, the first with FLASH_MODE TORCH:
     * on a camera with per-frame control the HAL applies each request's flash to its own frame. Everything else in
     * the requests is the locked state. Refused (flash stays off) when the exposure could not be made manual, since
     * an AE that sees the light would change the exposure between lit and unlit frames.
     */
    private void startFlashBurst(boolean manual) throws CameraAccessException {
        synchronized (requestLock) {
            if (!manual || !manualSeen()) {
                flashNote = "interleave refused: no manual exposure (" + exposureNote + ")";
                flashPeriod = 0;
                return;
            }
            java.util.List<CaptureRequest> burst = new java.util.ArrayList<>();
            for (int k = 0; k < flashPeriod; k++) {
                builder.set(CaptureRequest.FLASH_MODE, FlashPlan.requestFlashMode(k));
                burst.add(builder.build());
            }
            builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF);
            session.setRepeatingBurst(burst, callback, handler);
            flashMode = FlashPlan.INTERLEAVE;
            Integer sync = chars.get(CameraCharacteristics.SYNC_MAX_LATENCY);
            if (sync == null || sync != CameraCharacteristics.SYNC_MAX_LATENCY_PER_FRAME_CONTROL) {
                flashNote = "camera lacks per-frame control (sync.maxLatency " + sync + "): bit 0 follows the results";
            }
        }
    }

    /** Manual focus: MANUAL_SENSOR, a focuser (minimum focus distance > 0) and AF mode OFF. */
    boolean supportsManualFocus() {
        Float minFocus = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
        int[] modes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
        if (minFocus == null || minFocus <= 0 || modes == null || !supportsManualSensor()) return false;
        for (int m : modes) if (m == CaptureRequest.CONTROL_AF_MODE_OFF) return true;
        return false;
    }

    /**
     * Hands the lens from AF to a fixed distance: reads where AF settled (LENS_FOCUS_DISTANCE) and requests that
     * distance with AF off, so neither focus nor the focal length that moves with it can change during the scan.
     * Without manual focus the AF lock stays as it was.
     */
    private void holdFocus() throws Exception {
        afFocusDiopters = pairer.lastFocusDiopters;
        focusMode = afLocked ? "af_locked" : "af_unlocked";
        if (!supportsManualFocus()) {
            focusNote = "no manual focus (needs MANUAL_SENSOR, AF mode OFF and a minimum focus distance > 0)";
            return;
        }
        if (!(afFocusDiopters >= 0)) {
            focusNote = "no LENS_FOCUS_DISTANCE in the capture results";
            return;
        }
        if (!afLocked) focusNote = "AF did not report a lock: the lens is held where it was";
        Float min = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
        focusDiopters = Math.min(afFocusDiopters, min);
        focusRule = FocusHold.rule(chars.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION));
        synchronized (requestLock) {
            builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE);
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF);
            builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDiopters);
            session.setRepeatingRequest(builder.build(), callback, handler);
        }
        // held = three consecutive results that pass the FocusHold rule (distance where calibrated, else lens state)
        long t0 = System.nanoTime();
        int since = -1;
        while (elapsedMs(t0) < 1500) {
            if (!focusSeen()) since = -1;
            else if (since < 0) since = results;
            else if (results - since >= 3) break;
            Thread.sleep(20);
        }
        focusHeld = since >= 0 && focusSeen();
        focusMode = focusHeld ? "manual" : "manual_requested_not_seen";
        if (!focusHeld) {
            focusNote = "requested " + focusDiopters + " D with AF off; the HAL reports " + pairer.lastFocusDiopters
                    + " D, AF mode " + pairer.lastAfMode + ", lens state " + pairer.lastLensState + " after 1.5 s ("
                    + focusRule + " rule)";
        }
    }

    private boolean focusSeen() {
        return FocusHold.held(focusRule, pairer.lastAfMode, pairer.lastLensState, pairer.lastFocusDiopters,
                focusDiopters);
    }

    /** The capture results report the manual exposure (within 2 %), so frames from here on use it. */
    private boolean manualSeen() {
        long e = pairer.lastExposureNs;
        return manualExposureNs > 0 && Math.abs(e - manualExposureNs) <= manualExposureNs / 50;
    }

    private boolean aeSettled() {
        Integer s = aeState;
        return s == null || s == CaptureResult.CONTROL_AE_STATE_CONVERGED || s == CaptureResult.CONTROL_AE_STATE_LOCKED;
    }

    private boolean afIsLocked() {
        Integer s = afState;
        return s != null && (s == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
                || s == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED);
    }

    private static long elapsedMs(long t0) {
        return (System.nanoTime() - t0) / 1_000_000L;
    }

    synchronized void close() {
        if (closed) return;
        closed = true;
        if (pairer != null) pairer.setRecording(false);
        synchronized (requestLock) {
            try {
                if (session != null) {
                    session.stopRepeating();
                    session.abortCaptures();
                }
            } catch (CameraAccessException | IllegalStateException ignored) {
                // device already gone: closing below is all that is left to do
            }
            if (session != null) session.close();
            session = null;
        }
        if (camera != null) {
            camera.close();
            camera = null;
        }
        // Quit and join the camera handler BEFORE releasing pairer / closing ImageReader (AN-12)
        // so no queued onImageAvailable callback can run against a closed reader or insert after release().
        if (thread.isAlive()) {
            thread.quitSafely();
            try {
                thread.join(500);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        if (pairer != null) pairer.release();
        if (reader != null) {
            reader.close();
            reader = null;
        }
    }
}
