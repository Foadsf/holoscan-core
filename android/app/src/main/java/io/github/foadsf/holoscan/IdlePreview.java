package io.github.foadsf.holoscan;

import android.annotation.SuppressLint;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.os.Handler;
import android.os.HandlerThread;
import android.view.Surface;

import java.util.Collections;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * Preview-only Camera2 session for aiming while no scan runs. It records nothing. A scan must call
 * {@link #close()} first, which blocks until the camera device is released so that the scan's own
 * CameraCapture can open it. Failures are only remembered in {@link #error()}: aiming is a convenience,
 * and a scan opens the camera independently.
 */
final class IdlePreview {
    private final CameraManager cm;
    private final String cameraId;
    private final Surface surface;
    private final boolean hasFlash, continuousAf;
    private final HandlerThread thread = new HandlerThread("holoscan-core-aim");
    private final Handler handler;
    private final CountDownLatch released = new CountDownLatch(1);
    private CameraDevice camera;
    private CameraCaptureSession session;
    private CaptureRequest.Builder builder;
    private boolean closed, torch;
    private volatile boolean streaming;
    private volatile String error;

    IdlePreview(CameraManager cm, String cameraId, Surface surface, boolean torch) throws Exception {
        this.cm = cm;
        this.cameraId = cameraId;
        this.surface = surface;
        this.torch = torch;
        CameraCharacteristics c = cm.getCameraCharacteristics(cameraId);
        this.hasFlash = Boolean.TRUE.equals(c.get(CameraCharacteristics.FLASH_INFO_AVAILABLE));
        boolean af = false;
        int[] modes = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
        if (modes != null) for (int m : modes) af |= m == CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE;
        this.continuousAf = af;
        thread.start();
        handler = new Handler(thread.getLooper());
    }

    /** Opens the camera asynchronously; returns at once. */
    @SuppressLint("MissingPermission")
    void start() {
        try {
            cm.openCamera(cameraId, new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice d) {
                    synchronized (IdlePreview.this) {
                        camera = d;
                        if (closed) { d.close(); return; }
                    }
                    configure(d);
                }
                @Override public void onDisconnected(CameraDevice d) { fail("camera disconnected"); d.close(); }
                @Override public void onError(CameraDevice d, int e) { fail("camera error " + e); d.close(); }
                @Override public void onClosed(CameraDevice d) { streaming = false; released.countDown(); }
            }, handler);
        } catch (Exception e) {
            fail(String.valueOf(e.getMessage()));
            released.countDown();
        }
    }

    private void configure(CameraDevice d) {
        try {
            d.createCaptureSession(Collections.singletonList(surface), new CameraCaptureSession.StateCallback() {
                @Override public void onConfigured(CameraCaptureSession s) {
                    synchronized (IdlePreview.this) {
                        if (closed) return;
                        session = s;
                        try {
                            builder = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                            builder.addTarget(surface);
                            builder.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
                            if (continuousAf) builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                            applyTorch();
                            s.setRepeatingRequest(builder.build(), null, handler);
                            streaming = true;
                        } catch (Exception e) {
                            fail(String.valueOf(e.getMessage()));
                        }
                    }
                }
                @Override public void onConfigureFailed(CameraCaptureSession s) { fail("preview configure failed"); }
            }, handler);
        } catch (Exception e) {
            fail(String.valueOf(e.getMessage()));
        }
    }

    private void applyTorch() {
        if (hasFlash) builder.set(CaptureRequest.FLASH_MODE, torch ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF);
    }

    /** Same torch the scan will use, so the user aims under the light they will scan with. */
    synchronized boolean setTorch(boolean on) {
        if (!hasFlash) return false;
        torch = on;
        if (session == null || builder == null || closed) return true;
        try {
            applyTorch();
            session.setRepeatingRequest(builder.build(), null, handler);
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    boolean streaming() {
        return streaming;
    }

    String error() {
        return error;
    }

    private void fail(String msg) {
        error = msg;
        streaming = false;
        android.util.Log.w("HoloScan", "aiming preview: " + msg);
    }

    /** Stops streaming and waits (at most 3 s) until the camera device is released. Safe to call twice. */
    void close() {
        CameraDevice d;
        synchronized (this) {
            if (closed) return;
            closed = true;
            streaming = false;
            d = camera;
            try {
                if (session != null) session.close();
            } catch (Exception ignored) {
                // the device is closed below anyway
            }
        }
        if (d != null) d.close(); // otherwise onOpened sees closed and closes it
        try {
            if (!released.await(3, TimeUnit.SECONDS)) android.util.Log.w("HoloScan", "aiming preview: close timed out");
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        thread.quitSafely();
    }
}
