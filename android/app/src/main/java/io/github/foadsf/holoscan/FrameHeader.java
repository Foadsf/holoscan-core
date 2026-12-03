package io.github.foadsf.holoscan;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** holoscan_core.FrameV1 header (128 bytes, little-endian, python/holoscan_core/capture.py _HDR). */
final class FrameHeader {
    static final int BYTES = 128;
    /** The capture result reports FLASH_MODE TORCH: the LED was asked to be on for this frame (docs/FORMAT.md). */
    static final int FLAG_TORCH = 1;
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
    /** ColourEncoding of the image's YCbCr (docs/FORMAT.md): 1 = JFIF, the Camera2 default for YUV_420_888. */
    int colourEncoding = ENC_JFIF;
    static final int ENC_JFIF = 1, ENC_BT601_LIMITED = 2, ENC_BT709_LIMITED = 3, ENC_BT709_FULL = 4;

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
        // byte 120 chroma_format and 121 chroma_subsample stay 0 here: the native writer sets them, and
        // payload_bytes, when it stores the chroma planes (NativeCapture.offerFrame)
        b.put(122, (byte) colourEncoding);
        return b.array(); // the last 5 reserved bytes stay zero
    }
}
