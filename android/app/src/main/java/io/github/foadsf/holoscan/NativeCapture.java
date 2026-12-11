package io.github.foadsf.holoscan;

import java.nio.ByteBuffer;

/** JNI facade of the native capture writer (MCAP through the core's C API) and IMU reader. */
final class NativeCapture {
    static {
        System.loadLibrary("holoscan_core_jni");
    }

    private NativeCapture() {}

    /** hsc_abi_version() of the linked core. */
    static native int abiVersion();

    /** SystemClock.elapsedRealtimeNanos() equivalent (CLOCK_BOOTTIME). */
    static native long nowNs();

    static native boolean open(String path, String cameraId, String deviceJson, String sessionJson,
                               long createNs, String runId, int payloadBytes, int frameSlots, int sensorCapacity);

    /**
     * Copies the Y plane into a queue slot and returns at once; false = dropped. Never blocks. With the image's U and
     * V planes (direct buffers of YUV_420_888, or null) the frame also stores colour: Cb, Cr averaged over 4 x 4 luma
     * pixels after the Y plane, and the stored header's payload_bytes / chroma fields are set to match.
     */
    static native boolean offerFrame(byte[] header128, ByteBuffer plane, int width, int height, int rowStride,
                                     int pixelStride, ByteBuffer uPlane, ByteBuffer vPlane, int uvRowStride,
                                     int uvPixelStride, long arrivalNs);

    /** Largest payload of a width x height frame: the Y plane plus Cb, Cr at one sample per 4 x 4 pixels. */
    static int payloadBytes(int width, int height) {
        return width * height + 2 * ((width + 3) / 4) * ((height + 3) / 4);
    }

    /** Starts the NDK sensor thread; returns a JSON description of the chosen sensors. */
    static native String startImu(String packageName);

    static native void stopImu();

    /** Starts the IMU for telemetry only (steady gate, HUD); a later startImu() routes it into the capture. */
    static native String startTelemetry(String packageName);

    /** Mean gyro magnitude (rad/s, bias-corrected) over [t0, t1] on CLOCK_BOOTTIME; NaN without samples. */
    static native float gyroNorm(long t0Ns, long t1Ns);

    /** JSON {"gyro_hz", "norm_rad_s", "samples"} over the last 0.5 s. */
    static native String imuStats();

    /** Drains the queues and closes the file. Returns the stats JSON, or null if finalising failed. */
    static native String close();

    /** Writes a tiny capture to path through the C API: 0 on success, negative on failure. */
    static native long selfTest(String path);

    /** Progress and log lines of {@link #reconstruct}, delivered on the calling thread. */
    interface ReconListener {
        /** Blocking here pauses the pipeline (used by the thermal guard). */
        void onProgress(String stage, double fraction);

        void onLog(String line);
    }

    /**
     * Full on-device reconstruction of an MCAP capture into outDir (trajectory.tum, recon.json, mesh.ply,
     * mesh.glb, points.ply; mesh.stl and points.step unless "defer_exports", see writeDeferredExport). Blocks for the
     * whole run. Returns recon.json, or
     * {"error", "cancelled"}.
     */
    static native String reconstruct(String capturePath, String outDir, String profileJson, String optionsJson,
                                     ReconListener listener);

    /** Asks a running {@link #reconstruct} to stop at its next check. */
    static native void cancelRecon();

    /**
     * Clears a cancel left over from a finished run, so the next run does not abort at once (AN-14). Only
     * called when no reconstruction is running; a cancel for a queued run is kept in ScanActivity instead.
     */
    static native void clearReconCancel();

    /**
     * Writes a deferred export of the reconstruction in dir (reconstruct with "defer_exports"): kind "stl" makes
     * mesh.stl from mesh.ply, "step" makes points.step from points.ply, with the bytes the reconstruction would have
     * written. Blocks (about a second for a 2 M-face mesh). Returns "" on success, else the error.
     */
    static native String writeDeferredExport(String dir, String kind);

    /** CPU vs Vulkan plane sweep + SGM on a synthetic scene of this size; JSON with parity and timings. */
    static native String vkSweepSelftest(int width, int height, int depths);
}
