package io.github.foadsf.holoscan;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import android.graphics.Rect;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.os.Handler;
import android.util.Range;
import android.util.Size;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Test;

/**
 * AN-3 (#30 half 2): setTorch must not race convergeAndLock on the unsynchronised builder.
 * AN-7: a late onOpened after the open timeout must not leak the CameraDevice.
 * Both run against the harness Camera2 fakes (see jvm-harness/stubs).
 */
public class CameraCaptureTest {
    /** A fake CameraDevice that records close() and hands out a FakeSession. */
    static final class FakeDevice extends CameraDevice {
        final AtomicBoolean closed = new AtomicBoolean(false);
        final FakeSession session = new FakeSession();
        final CountDownLatch closeLatch = new CountDownLatch(1);
        @Override public String getId() { return "0"; }
        @Override public void close() {
            if (closed.compareAndSet(false, true)) closeLatch.countDown();
        }
        @Override public void createCaptureSession(List<android.view.Surface> outputs,
                                                   CameraCaptureSession.StateCallback callback, Handler handler) {
            callback.onConfigured(session);
        }
    }

    /** A fake session that records the repeating request and can fire capture results at the camera. */
    static final class FakeSession extends CameraCaptureSession {
        volatile CameraCaptureSession.CaptureCallback callback;
        volatile CaptureRequest lastRequest;
        final AtomicInteger repeatingRequests = new AtomicInteger(0);
        @Override public int setRepeatingRequest(CaptureRequest request, CaptureCallback listener, Handler handler) {
            lastRequest = request;
            callback = listener;
            repeatingRequests.incrementAndGet();
            return 0;
        }
        @Override public int setRepeatingBurst(List<CaptureRequest> requests, CaptureCallback listener, Handler handler) {
            callback = listener;
            return 0;
        }
        @Override public int capture(CaptureRequest request, CaptureCallback listener, Handler handler) {
            callback = listener;
            return 0;
        }
        void fireResult(TotalCaptureResult r) {
            CaptureCallback cb = callback;
            if (cb != null) cb.onCaptureCompleted(this, lastRequest, r);
        }
    }

    /** A capture result that looks converged, focused and manually exposed, as a settled HAL would report. */
    static TotalCaptureResult settledResult(long exposureNs, int iso) {
        TotalCaptureResult r = new TotalCaptureResult();
        r.put(CaptureResult.CONTROL_AE_STATE, CaptureResult.CONTROL_AE_STATE_CONVERGED);
        r.put(CaptureResult.CONTROL_AF_STATE, CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED);
        r.put(CaptureResult.CONTROL_AE_LOCK, Boolean.TRUE);
        r.put(CaptureResult.SENSOR_TIMESTAMP, 1000000000L);
        r.put(CaptureResult.SENSOR_EXPOSURE_TIME, exposureNs);
        r.put(CaptureResult.SENSOR_SENSITIVITY, iso);
        r.put(CaptureResult.LENS_FOCUS_DISTANCE, 1.0f);
        r.put(CaptureResult.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF);
        r.put(CaptureResult.LENS_STATE, CaptureResult.LENS_STATE_STATIONARY);
        r.put(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW, 10000000L);
        r.put(CaptureResult.SENSOR_FRAME_DURATION, 33333333L);
        return r;
    }

    static CameraCharacteristics characteristics() {
        CameraCharacteristics c = new CameraCharacteristics();
        c.put(CameraCharacteristics.LENS_FACING, CameraCharacteristics.LENS_FACING_BACK);
        c.put(CameraCharacteristics.SENSOR_ORIENTATION, 90);
        c.put(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE,
                CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME);
        c.put(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE, new Rect(0, 0, 4032, 3024));
        c.put(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE, new Rect(0, 0, 4032, 3024));
        c.put(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE, 0.1f);
        c.put(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES, new int[]{0, 1, 4});
        c.put(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES,
                new int[]{CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR});
        c.put(CameraCharacteristics.FLASH_INFO_AVAILABLE, Boolean.TRUE);
        c.put(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE, Boolean.TRUE);
        c.put(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE, Boolean.TRUE);
        c.put(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE, new Range<>(1000L, 30000000L));
        c.put(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE, new Range<>(50, 3200));
        StreamConfigurationMap map = new StreamConfigurationMap();
        map.setYuvSizes(new Size(1280, 720), new Size(640, 480));
        c.put(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP, map);
        c.put(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES,
                new Range[]{new Range<>(30, 30)});
        return c;
    }

    static CameraManager manager(final FakeDevice device, CameraManager.OpenBehavior open) {
        CameraManager cm = new CameraManager();
        cm.cameraIds = new String[]{"0"};
        cm.characteristics.put("0", characteristics());
        cm.openBehavior = open;
        return cm;
    }

    @Test(timeout = 30000)
    public void lateOnOpenedAfterTimeoutClosesTheDevice() throws Exception {
        final FakeDevice device = new FakeDevice();
        final CountDownLatch openedFired = new CountDownLatch(1);
        CameraManager cm = manager(device, new CameraManager.OpenBehavior() {
            @Override public void open(String cameraId, CameraDevice.StateCallback callback, Handler handler) {
                // The HAL answers 500 ms after the 10 s open timeout.
                final CameraDevice.StateCallback cb = callback;
                new Thread(new Runnable() {
                    @Override public void run() {
                        try { Thread.sleep(10500); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
                        cb.onOpened(device);
                        openedFired.countDown();
                    }
                }).start();
            }
        });
        CameraCapture cam = new CameraCapture(cm, "0", 1280, 720, 30);
        try {
            cam.open();
            fail("open() must time out when the HAL answers late");
        } catch (IllegalStateException e) {
            assertTrue(e.getMessage().contains("timed out"));
        }
        cam.close();
        assertTrue("the late onOpened must still fire in this test", openedFired.await(3, TimeUnit.SECONDS));
        assertTrue("a CameraDevice that opens after the timeout (and after close) must be closed, not leaked",
                device.closeLatch.await(3, TimeUnit.SECONDS));
    }

    @Test(timeout = 30000)
    public void setTorchDoesNotRaceConvergeAndLock() throws Exception {
        final FakeDevice device = new FakeDevice();
        CameraManager cm = manager(device, new CameraManager.OpenBehavior() {
            @Override public void open(String cameraId, CameraDevice.StateCallback callback, Handler handler) {
                callback.onOpened(device);
            }
        });
        final CameraCapture cam = new CameraCapture(cm, "0", 1280, 720, 30);
        cam.setExposureCapUs(4000);
        cam.open();
        // Keep capture results flowing so convergence proceeds (and the manual exposure is "seen").
        final AtomicBoolean firing = new AtomicBoolean(true);
        Thread feeder = new Thread(new Runnable() {
            @Override public void run() {
                int n = 0;
                while (firing.get()) {
                    // First the AE exposure (20 ms), then the manual cap (4 ms) once applied.
                    device.session.fireResult(settledResult(n++ < 12 ? 20000000L : 4000000L, 400));
                    try { Thread.sleep(50); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
                }
            }
        });
        feeder.start();
        CaptureRequest.Builder.resetViolation();
        final AtomicBoolean torching = new AtomicBoolean(true);
        final Throwable[] convergeError = new Throwable[1];
        Thread converger = new Thread(new Runnable() {
            @Override public void run() {
                try { cam.convergeAndLock(); } catch (Throwable t) { convergeError[0] = t; }
            }
        });
        Thread torchHammer = new Thread(new Runnable() {
            @Override public void run() {
                while (torching.get()) {
                    cam.setTorch(true);
                    cam.setTorch(false);
                }
            }
        });
        converger.start();
        torchHammer.start();
        converger.join();
        torching.set(false);
        torchHammer.join();
        firing.set(false);
        feeder.join();
        cam.close();
        if (convergeError[0] != null) fail("convergeAndLock threw: " + convergeError[0]);
        assertFalse("setTorch and convergeAndLock must not mutate the builder concurrently "
                + "(CaptureRequest.Builder is not thread-safe)",
                CaptureRequest.Builder.concurrentViolation.get());
    }
}
