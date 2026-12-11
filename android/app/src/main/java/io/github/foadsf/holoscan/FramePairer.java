package io.github.foadsf.holoscan;

import android.graphics.Rect;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.media.Image;
import android.media.ImageReader;
import android.os.Build;

import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Pairs each YUV image with its capture result by SENSOR_TIMESTAMP (they arrive in either order), builds the
 * FrameV1 header and hands the Y plane and the two chroma planes to the native writer queue (which stores the
 * chroma at one sample per 4 x 4 pixels). Runs on the camera handler thread and never blocks on the writer.
 */
final class FramePairer implements ImageReader.OnImageAvailableListener {
    private static final int MAX_PENDING_IMAGES = 4;
    private static final int MAX_PENDING_RESULTS = 16;

    private final int width, height, timestampSource;
    private final float preW, preH;
    private final boolean hasIntrinsics;
    private final boolean oisCapable;
    private final float fPxEstimate;
    private final Map<Long, Image> images = new LinkedHashMap<>();
    private final Map<Long, TotalCaptureResult> results = new LinkedHashMap<>();
    private volatile boolean recording;
    private volatile int unpairedFrames;
    private volatile int offered;
    /** Camera clock -> CLOCK_BOOTTIME when the source is UNKNOWN: min over frames of (arrival - stamp). */
    private volatile long clockOffsetNs = Long.MAX_VALUE;
    private volatile int clockSamples;
    // live telemetry (camera thread writes, UI thread reads)
    volatile float lastGyroNorm = Float.NaN, lastBlurPx = Float.NaN;
    volatile long lastExposureNs;
    volatile int lastIso;
    volatile int blurryFrames;
    volatile Integer oisMode, nrMode, edgeMode;
    volatile boolean awbLockSeen;
    /** Reported LENS_FOCUS_DISTANCE (diopters, NaN when absent), CONTROL_AF_MODE and LENS_STATE of the last result. */
    volatile float lastFocusDiopters = Float.NaN;
    volatile Integer lastAfMode, lastLensState;
    /** Reported TONEMAP_MODE of the last result (null when absent). */
    volatile Integer lastTonemapMode;
    /** Per-frame flash bookkeeping of the recorded frames (FlashPlan), and their mean luma by row third. */
    final FlashPlan.Tally flash = new FlashPlan.Tally();
    private final double[][] lumaSum = new double[2][3];
    private final int[] lumaCount = new int[2];
    /**
     * Frames whose predicted motion blur exceeds this many pixels count as blurry in the HUD and report. Must equal
     * the host's keyframe threshold (python/holoscan_core/blur.py BLUR_THRESHOLD_PX) so phone and host agree on "blurry".
     */
    static final float BLUR_PX_LIMIT = 1.0f;
    /**
     * On-screen mirror for sessions without a preview stream (the camera-2 stereo bridge configures one stream
     * only): a ~360 px grey copy of the latest frame, turned upright, about 5 per second. Camera thread writes,
     * UI thread reads.
     */
    volatile boolean mirror;
    volatile android.graphics.Bitmap thumb;
    private static final long THUMB_PERIOD_NS = 180_000_000L;
    private long lastThumbNs;
    private final int sensorDeg;

    FramePairer(CameraCharacteristics chars, int width, int height) {
        this.width = width;
        this.height = height;
        Integer so = chars.get(CameraCharacteristics.SENSOR_ORIENTATION);
        sensorDeg = so == null ? 90 : so;
        Integer ts = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
        timestampSource = ts != null && ts == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME ? 1 : 0;
        Rect pre = Build.VERSION.SDK_INT >= 23
                ? chars.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE) : null;
        if (pre == null) pre = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        preW = pre == null ? 0 : pre.width();
        preH = pre == null ? 0 : pre.height();
        hasIntrinsics = Build.VERSION.SDK_INT >= 23 && chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION) != null;
        oisCapable = Build.VERSION.SDK_INT >= 33;
        fPxEstimate = focalPx(chars, width, height);
    }

    /** Spec-sheet focal length in payload pixels (focal mm / sensor mm), for the live blur estimate only. */
    private static float focalPx(CameraCharacteristics c, int width, int height) {
        float[] fl = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
        android.util.SizeF phys = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
        if (fl == null || fl.length == 0 || phys == null || phys.getWidth() <= 0) return 0f;
        float aspectSensor = phys.getWidth() / phys.getHeight(), aspectImg = (float) width / height;
        // the stream is a centre crop of the sensor: the axis that fills the sensor sets the scale
        return aspectImg >= aspectSensor ? fl[0] / phys.getWidth() * width : fl[0] / phys.getHeight() * height;
    }

    /** Clock offset to add to frame stamps to put them on CLOCK_BOOTTIME, or null when not needed/known. */
    Long clockOffsetNs() {
        return timestampSource == 0 && clockSamples > 0 ? clockOffsetNs : null;
    }

    int timestampSource() {
        return timestampSource;
    }

    void setRecording(boolean on) {
        recording = on;
    }

    int unpairedFrames() {
        return unpairedFrames;
    }

    int offered() {
        return offered;
    }

    /** Frames whose luma row 0 is checked for the stereo pair header (the first ones of the session). */
    static final int STEREO_CHECK_FRAMES = 8;
    private volatile int stereoChecked, stereoHeaders;

    /** Frames checked for the stereo pair header so far (at most STEREO_CHECK_FRAMES), and how many carried one. */
    int stereoChecked() {
        return stereoChecked;
    }

    int stereoHeaders() {
        return stereoHeaders;
    }

    /** At least 3 of the checked frames carry a valid wide | tele pair header that fits this stream. */
    boolean stereoStream() {
        return stereoHeaders >= 3 && 2 * stereoHeaders >= stereoChecked;
    }

    /**
     * True once a frame carried the stereo pair header: the stream comes from the wide | tele bridge, whose capture
     * results echo the requested focus and AF mode without applying them, so a held focus cannot be confirmed.
     */
    boolean focusUnverified() {
        return stereoHeaders > 0;
    }

    // android-instruments' stereo shim header (core/src/stereo.cpp decode_stereo_header): "ISTR", version 1, ...,
    // half width / height at bytes 56 / 58, FNV-1a of bytes 0-59 at byte 60; little-endian
    private static final int STEREO_MAGIC = 0x52545349, STEREO_VERSION = 1, STEREO_HEADER_BYTES = 64;

    /** True when the first 64 luma bytes of row 0 hold a valid stereo pair header whose halves fit width x height. */
    static boolean stereoHeader(java.nio.ByteBuffer buf, int pixelStride, int width, int height) {
        if (buf == null || (long) (STEREO_HEADER_BYTES - 1) * pixelStride >= buf.capacity()) return false;
        byte[] b = new byte[STEREO_HEADER_BYTES];
        for (int i = 0; i < b.length; i++) b[i] = buf.get(i * pixelStride);
        int hash = 0x811C9DC5;
        for (int i = 0; i < 60; i++) hash = (hash ^ (b[i] & 0xff)) * 0x01000193;
        int halfW = u16(b, 56), halfH = u16(b, 58);
        return u32(b, 0) == STEREO_MAGIC && u32(b, 4) == STEREO_VERSION && u32(b, 60) == hash
                && halfW > 0 && halfH > 0 && 2 * halfW <= width && halfH <= height;
    }

    private static int u16(byte[] b, int o) {
        return (b[o] & 0xff) | (b[o + 1] & 0xff) << 8;
    }

    private static int u32(byte[] b, int o) {
        return u16(b, o) | u16(b, o + 2) << 16;
    }

    @Override
    public synchronized void onImageAvailable(ImageReader reader) {
        Image img;
        // A callback already queued on this handler can still run after close(): acquireNextImage() on a closed
        // reader throws IllegalStateException on the camera thread, which has no handler for it (AN-12).
        try {
            while ((img = reader.acquireNextImage()) != null) {
            if (stereoChecked < STEREO_CHECK_FRAMES) {
                Image.Plane y = img.getPlanes()[0];
                if (stereoHeader(y.getBuffer(), y.getPixelStride(), width, height)) stereoHeaders++;
                stereoChecked++;
            }
            long ts = img.getTimestamp();
            if (timestampSource == 0) {
                // arrival - stamp = true offset + delivery latency; the minimum is the tightest bound
                long d = NativeCapture.nowNs() - ts;
                if (d < clockOffsetNs) clockOffsetNs = d;
                clockSamples++;
            }
            TotalCaptureResult r = results.remove(ts);
            if (r != null) {
                emit(img, r);
            } else if (!recording) {
                img.close();
            } else {
                images.put(ts, img);
                trimImages();
            }
            }
        } catch (IllegalStateException e) {
            // the reader was closed while this callback was queued: nothing left to drain
        }
    }

    synchronized void onResult(TotalCaptureResult r) {
        Long ts = r.get(CaptureResult.SENSOR_TIMESTAMP);
        telemetry(r, ts);
        if (ts == null || !recording) return;
        Image img = images.remove(ts);
        if (img != null) {
            emit(img, r);
        } else {
            results.put(ts, r);
            while (results.size() > MAX_PENDING_RESULTS) {
                Iterator<Long> it = results.keySet().iterator();
                it.next();
                it.remove();
            }
        }
    }

    synchronized void release() {
        recording = false;
        for (Image i : images.values()) i.close();
        images.clear();
        results.clear();
    }

    /** What the device actually applied (requests are not promises) plus the live blur estimate. */
    private void telemetry(TotalCaptureResult r, Long ts) {
        oisMode = r.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE);
        nrMode = r.get(CaptureResult.NOISE_REDUCTION_MODE);
        edgeMode = r.get(CaptureResult.EDGE_MODE);
        awbLockSeen = Boolean.TRUE.equals(r.get(CaptureResult.CONTROL_AWB_LOCK));
        Long exp = r.get(CaptureResult.SENSOR_EXPOSURE_TIME);
        Integer iso = r.get(CaptureResult.SENSOR_SENSITIVITY);
        lastExposureNs = exp == null ? 0 : exp;
        lastIso = iso == null ? 0 : iso;
        Float fd = r.get(CaptureResult.LENS_FOCUS_DISTANCE);
        lastFocusDiopters = fd == null ? Float.NaN : fd;
        lastAfMode = r.get(CaptureResult.CONTROL_AF_MODE);
        lastLensState = r.get(CaptureResult.LENS_STATE);
        lastTonemapMode = r.get(CaptureResult.TONEMAP_MODE);
        if (ts == null) return;
        long skew = Build.VERSION.SDK_INT >= 23 ? orZero(r.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)) : 0L;
        long t0 = toBoottime(ts);
        float w = NativeCapture.gyroNorm(t0, t0 + lastExposureNs + skew);
        lastGyroNorm = w;
        lastBlurPx = blurPx(w, lastExposureNs);
    }

    private long toBoottime(long ts) {
        Long off = clockOffsetNs();
        return off != null ? ts + off : ts;
    }

    /** Predicted motion blur (px) of a frame: |omega| * f * exposure. NaN without gyro or focal length. */
    private float blurPx(float gyroNorm, long exposureNs) {
        if (Float.isNaN(gyroNorm) || fPxEstimate <= 0 || exposureNs <= 0) return Float.NaN;
        return gyroNorm * fPxEstimate * exposureNs * 1e-9f;
    }

    private void trimImages() {
        while (images.size() > MAX_PENDING_IMAGES) {
            Iterator<Map.Entry<Long, Image>> it = images.entrySet().iterator();
            it.next().getValue().close();
            it.remove();
            unpairedFrames++;
        }
    }

    private void emit(Image img, TotalCaptureResult r) {
        try {
            if (mirror) {
                long now = System.nanoTime();
                if (now - lastThumbNs > THUMB_PERIOD_NS) {
                    lastThumbNs = now;
                    Image.Plane p = img.getPlanes()[0];
                    thumb = thumbnail(p.getBuffer(), p.getRowStride(), p.getPixelStride());
                }
            }
            if (!recording) return;
            Image.Plane[] planes = img.getPlanes();
            Image.Plane y = planes[0];
            // YUV_420_888: planes 1 and 2 are Cb and Cr at half resolution with one shared row and pixel stride
            Image.Plane u = planes.length >= 3 ? planes[1] : null, v = planes.length >= 3 ? planes[2] : null;
            FrameHeader h = header(r, img.getTimestamp());
            h.colourEncoding = colourEncoding(img);
            flash.add(r.getRequest().get(CaptureRequest.FLASH_MODE), r.get(CaptureResult.FLASH_MODE),
                    r.get(CaptureResult.FLASH_STATE));
            lumaBands((h.flags & FrameHeader.FLAG_TORCH) != 0 ? 1 : 0, y.getBuffer(), y.getRowStride(), y.getPixelStride());
            offered++;
            NativeCapture.offerFrame(h.encode(), y.getBuffer(), width, height, y.getRowStride(),
                    y.getPixelStride(), u == null ? null : u.getBuffer(), v == null ? null : v.getBuffer(),
                    u == null ? 0 : u.getRowStride(), u == null ? 0 : u.getPixelStride(), h.tArrivalNs);
        } finally {
            img.close();
        }
    }

    /**
     * YCbCr matrix and range of the image. Camera2 delivers YUV_420_888 as JFIF (BT.601, full range) unless a
     * dataspace says otherwise; Image.getDataSpace() exists from API 33, so older devices record the default.
     */
    private static int colourEncoding(Image img) {
        if (Build.VERSION.SDK_INT < 33) return FrameHeader.ENC_JFIF;
        return encodingOfDataSpace(img.getDataSpace());
    }

    @android.annotation.TargetApi(33)
    private static int encodingOfDataSpace(int ds) {
        if (ds == android.hardware.DataSpace.DATASPACE_UNKNOWN) return FrameHeader.ENC_JFIF;
        boolean limited = android.hardware.DataSpace.getRange(ds) == android.hardware.DataSpace.RANGE_LIMITED;
        if (android.hardware.DataSpace.getStandard(ds) == android.hardware.DataSpace.STANDARD_BT709) {
            return limited ? FrameHeader.ENC_BT709_LIMITED : FrameHeader.ENC_BT709_FULL;
        }
        // BT.601 (625 or 525 lines) and anything else: the BT.601 matrix, which is also JFIF's
        return limited ? FrameHeader.ENC_BT601_LIMITED : FrameHeader.ENC_JFIF;
    }

    /** Adds the mean luma of each row third (every 16th pixel, absolute reads) to the lit (1) or unlit (0) sums. */
    private void lumaBands(int lit, java.nio.ByteBuffer buf, int rowStride, int pixelStride) {
        for (int band = 0; band < 3; band++) {
            long sum = 0;
            int n = 0;
            for (int j = band * height / 3; j < (band + 1) * height / 3; j += 16) {
                for (int i = 0; i < width; i += 16) {
                    sum += buf.get(j * rowStride + i * pixelStride) & 0xff;
                    n++;
                }
            }
            if (n > 0) lumaSum[lit][band] += (double) sum / n;
        }
        lumaCount[lit]++;
    }

    /** Mean luma (0-255) of the recorded lit (1) or unlit (0) frames by row third, top first; null without frames. */
    synchronized double[] meanLumaBands(int lit) {
        if (lumaCount[lit] == 0) return null;
        double[] out = new double[3];
        for (int b = 0; b < 3; b++) out[b] = lumaSum[lit][b] / lumaCount[lit];
        return out;
    }

    /** Every step-th luma pixel (absolute reads, the buffer position is untouched), rotated by the sensor orientation. */
    private android.graphics.Bitmap thumbnail(java.nio.ByteBuffer buf, int rowStride, int pixelStride) {
        int step = Math.max(1, width / 360);
        int tw = width / step, th = height / step;
        boolean swap = sensorDeg % 180 != 0;
        int ow = swap ? th : tw, oh = swap ? tw : th;
        int[] px = new int[ow * oh];
        for (int j = 0; j < th; j++) {
            int row = j * step * rowStride;
            for (int i = 0; i < tw; i++) {
                int v = buf.get(row + i * step * pixelStride) & 0xff;
                int x, yy;
                switch (sensorDeg) {
                    case 90: x = th - 1 - j; yy = i; break;
                    case 180: x = tw - 1 - i; yy = th - 1 - j; break;
                    case 270: x = j; yy = tw - 1 - i; break;
                    default: x = i; yy = j;
                }
                px[yy * ow + x] = 0xff000000 | (v << 16) | (v << 8) | v;
            }
        }
        return android.graphics.Bitmap.createBitmap(px, ow, oh, android.graphics.Bitmap.Config.ARGB_8888);
    }

    private FrameHeader header(TotalCaptureResult r, long imageTs) {
        FrameHeader h = new FrameHeader();
        h.tArrivalNs = NativeCapture.nowNs();
        h.tSensorNs = imageTs;
        h.exposureNs = orZero(r.get(CaptureResult.SENSOR_EXPOSURE_TIME));
        h.frameDurationNs = orZero(r.get(CaptureResult.SENSOR_FRAME_DURATION));
        h.frameNumber = r.getFrameNumber();
        Integer iso = r.get(CaptureResult.SENSOR_SENSITIVITY);
        h.iso = iso == null ? 0 : iso;
        h.focusDistanceDiopters = orZero(r.get(CaptureResult.LENS_FOCUS_DISTANCE));
        h.focalLengthMm = orZero(r.get(CaptureResult.LENS_FOCAL_LENGTH));
        h.width = width;
        h.height = height;
        h.rowStride = width; // payload is stored compact: the native copy drops the plane's row padding
        h.payloadBytes = width * height;
        h.timestampSource = timestampSource;
        if (Build.VERSION.SDK_INT >= 23) {
            h.rollingShutterSkewNs = orZero(r.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW));
            intrinsics(h, r);
        }
        // mean |omega| over the frame's exposure + readout window (spec: every frame carries it; the host gates)
        long t0 = toBoottime(imageTs);
        h.gyroNormRadS = NativeCapture.gyroNorm(t0, t0 + h.exposureNs + h.rollingShutterSkewNs);
        float bp = blurPx(h.gyroNormRadS, h.exposureNs);
        if (!Float.isNaN(bp) && bp > BLUR_PX_LIMIT) blurryFrames++;
        if (oisCapable) ois(h, r);
        // the wide | tele stereo bridge echoes the requested AF mode and focus without applying them, so "focus
        // cannot move" is not known on its frames: bit 2 stays clear (docs/FORMAT.md)
        h.flags = FocusHold.frameFlags(h.flags | flags(r), focusUnverified());
        h.flags = FlashPlan.frameFlags(h.flags, r.get(CaptureResult.FLASH_MODE));
        return h;
    }

    /** LENS_INTRINSIC_CALIBRATION is in pre-correction active-array pixels: rescale to the payload (centre crop). */
    @android.annotation.TargetApi(23) // called under SDK_INT >= 23 only
    private void intrinsics(FrameHeader h, TotalCaptureResult r) {
        float[] k = hasIntrinsics ? r.get(CaptureResult.LENS_INTRINSIC_CALIBRATION) : null;
        if (k == null || k.length < 4 || preW <= 0 || preH <= 0) return;
        float s = Math.max(width / preW, height / preH);
        h.fx = k[0] * s;
        h.fy = k[1] * s;
        h.cx = k[2] * s - (preW * s - width) / 2f;
        h.cy = k[3] * s - (preH * s - height) / 2f;
        h.flags |= FrameHeader.FLAG_INTRINSICS_CALIBRATED;
    }

    /** Mean of the OIS samples of the frame, as the platform reports them (API 33+). */
    @android.annotation.TargetApi(28) // called when oisCapable (SDK_INT >= 33) only
    private static void ois(FrameHeader h, TotalCaptureResult r) {
        android.hardware.camera2.params.OisSample[] s = r.get(CaptureResult.STATISTICS_OIS_SAMPLES);
        if (s == null || s.length == 0) return;
        double x = 0, y = 0;
        for (android.hardware.camera2.params.OisSample o : s) {
            x += o.getXshift();
            y += o.getYshift();
        }
        h.oisShiftXPx = (float) (x / s.length);
        h.oisShiftYPx = (float) (y / s.length);
    }

    private static int flags(TotalCaptureResult r) {
        int f = 0;
        if (Boolean.TRUE.equals(r.get(CaptureResult.CONTROL_AE_LOCK))) f |= FrameHeader.FLAG_AE_LOCKED;
        Integer af = r.get(CaptureResult.CONTROL_AF_STATE);
        if (af != null && (af == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
                || af == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED)) f |= FrameHeader.FLAG_AF_LOCKED;
        // focus held manually (AF off, lens not moving) counts as locked: the bit means "focus cannot move"
        Integer afMode = r.get(CaptureResult.CONTROL_AF_MODE), lens = r.get(CaptureResult.LENS_STATE);
        if (afMode != null && afMode == CaptureResult.CONTROL_AF_MODE_OFF
                && (lens == null || lens == CaptureResult.LENS_STATE_STATIONARY)) f |= FrameHeader.FLAG_AF_LOCKED;
        Integer ois = r.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE);
        if (ois != null && ois == CaptureResult.LENS_OPTICAL_STABILIZATION_MODE_ON) f |= FrameHeader.FLAG_OIS_ON;
        Integer fl = r.get(CaptureResult.FLASH_STATE);
        if (fl != null && fl == CaptureResult.FLASH_STATE_FIRED) f |= FrameHeader.FLAG_FLASH_FIRED;
        return f;
    }

    private static long orZero(Long v) {
        return v == null ? 0L : v;
    }

    private static float orZero(Float v) {
        return v == null ? 0f : v;
    }
}
