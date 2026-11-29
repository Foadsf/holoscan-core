package io.github.foadsf.holoscan;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** holoscan_core.FrameV1 header (128 bytes, little-endian, python/holoscan_core/capture.py _HDR). */
final class FrameHeader {
    static final int BYTES = 128;
    static final int FLAG_AE_LOCKED = 1 << 1;
    static final int FLAG_AF_LOCKED = 1 << 2;
    static final int FLAG_OIS_ON = 1 << 3;
    static final int FLAG_FLASH_FIRED = 1 << 4;
    static final int FLAG_INTRINSICS_CALIBRATED = 1 << 5;
    static final int PIX_Y8 = 1;

    long tSensorNs;
    long exposureNs;
    long frameDurationNs;
    long rollingShutterSkewNs;
    long frameNumber;
    int iso;
    float focusDistanceDiopters;
    float focalLengthMm;
    float fx, fy, cx, cy;
    float oisShiftXPx, oisShiftYPx;
    int width, height, rowStride;
    int flags;
    int payloadBytes;
    float gyroNormRadS = Float.NaN;
    int timestampSource;
    long tArrivalNs;

    byte[] encode() {
        ByteBuffer b = ByteBuffer.allocate(BYTES).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(0x46443353).putShort((short) 1).putShort((short) BYTES);
        b.putLong(tSensorNs).putLong(exposureNs).putLong(frameDurationNs).putLong(rollingShutterSkewNs);
        b.putLong(frameNumber).putInt(iso);
        b.putFloat(focusDistanceDiopters).putFloat(focalLengthMm);
        b.putFloat(fx).putFloat(fy).putFloat(cx).putFloat(cy);
        b.putFloat(oisShiftXPx).putFloat(oisShiftYPx);
        b.putShort((short) width).putShort((short) height);
        b.putInt(rowStride).putInt(PIX_Y8).putInt(flags).putInt(payloadBytes);
        b.putFloat(gyroNormRadS).putInt(timestampSource).putLong(tArrivalNs);
        return b.array(); // the last 8 reserved bytes stay zero
    }
}
