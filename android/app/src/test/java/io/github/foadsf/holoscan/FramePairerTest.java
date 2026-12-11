package io.github.foadsf.holoscan;

import android.graphics.Rect;
import android.hardware.camera2.CameraCharacteristics;
import android.media.ImageReader;
import org.junit.Test;

/** AN-12: onImageAvailable must not throw when the reader is closed concurrently. */
public class FramePairerTest {
    private static CameraCharacteristics chars() {
        CameraCharacteristics c = new CameraCharacteristics();
        c.put(CameraCharacteristics.SENSOR_ORIENTATION, 90);
        c.put(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE,
                CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME);
        c.put(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE, new Rect(0, 0, 4032, 3024));
        return c;
    }

    @Test
    public void closedReaderDoesNotThrowFromListener() {
        FramePairer pairer = new FramePairer(chars(), 1280, 720);
        ImageReader reader = ImageReader.newInstance(1280, 720, 0, 8);
        reader.acquireBehavior = new ImageReader.AcquireBehavior() {
            @Override public android.media.Image acquire() {
                throw new IllegalStateException("ImageReader is closed");
            }
        };
        // Must return quietly: this runs on the camera handler thread, which has no handler for it.
        pairer.onImageAvailable(reader);
    }

    @Test
    public void emptyReaderReturnsQuietly() {
        FramePairer pairer = new FramePairer(chars(), 1280, 720);
        ImageReader reader = ImageReader.newInstance(1280, 720, 0, 8);
        pairer.onImageAvailable(reader);
    }
}
