"""Capture contract: Python writer vs the phone's C++ writer (byte parity), official mcap reader, negative controls."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from holoscan_core import native
from holoscan_core.capture import (CHROMA_CBCR8, ENC_JFIF, TYPE_ACCELEROMETER, TYPE_GYROSCOPE_UNCALIBRATED,
                                   CaptureWriter, FrameHeader, SensorEvent, chroma_bytes, load_capture, rgb_to_y_cbcr)
from holoscan_core.mcapio import read_mcap

DEVICE = json.dumps({"model": "test", "sdk_int": 21})
SESSION = json.dumps({"run_id": "r1", "camera_id": "0"})


def _frames(n=3, w=37, h=11):
    """Frame 1 carries chroma (CbCr at 4 x 4 after the Y plane, like the app); 0 and 2 are luma-only, like old scans."""
    rng = np.random.default_rng(1)
    for i in range(n):
        img = rng.integers(0, 256, (h, w), dtype=np.uint8)
        cbcr = rng.integers(0, 256, (-(-h // 4), -(-w // 4), 2), dtype=np.uint8) if i == 1 else None
        nc = 0 if cbcr is None else cbcr.size
        chroma = {} if cbcr is None else {"chroma_format": CHROMA_CBCR8, "chroma_subsample": 4,
                                          "colour_encoding": ENC_JFIF}
        hd = FrameHeader(t_sensor_ns=1_000_000_000 + i * 33_333_333, exposure_ns=8_000_000,
                         frame_duration_ns=33_333_333, rolling_shutter_skew_ns=25_000_000, frame_number=i, iso=100,
                         fx=30.5, fy=30.5, cx=18.0, cy=5.0, width=w, height=h, row_stride=w, payload_bytes=w * h + nc,
                         gyro_norm_rad_s=math.nan if i == 0 else 0.25 * i, timestamp_source=1,
                         t_arrival_ns=1_050_000_000 + i * 33_333_333, **chroma)
        yield hd, img.tobytes() + (b"" if cbcr is None else cbcr.tobytes())


def _events():
    for k in range(5):
        yield SensorEvent(1_000_000_000 + k * 2_500_000, TYPE_GYROSCOPE_UNCALIBRATED, 3,
                          (0.01 * k, -0.02, 0.03, 0.001, 0.0, -0.001))
        yield SensorEvent(1_000_000_000 + k * 5_000_000, TYPE_ACCELEROMETER, 3, (0.1, 9.8, 0.2))
    yield SensorEvent(1_000_000_123, 42, 0, (1.0,))


def write_py(path):
    w = CaptureWriter(path, "holoscan-core-test", DEVICE, SESSION, 123, {"run_id": "r1"})
    for hd, px in _frames():
        w.write_frame("0", hd, px, hd.t_arrival_ns)
    for e in _events():
        w.write_sensor(e, e.t_ns + 7)
    w.close('{"frames":3}', 456)


def write_native(path):
    w = native.NativeCaptureWriter(path, "holoscan-core-test", DEVICE, SESSION, 123, "r1")
    for hd, px in _frames():
        w.write_frame("0", hd.encode(), px, hd.t_arrival_ns)
    for e in _events():
        w.write_sensor(e.encode(), e.t_ns + 7)
    w.close('{"frames":3}', 456)


def test_header_roundtrip():
    hd, _ = next(_frames())
    b = hd.encode()
    assert len(b) == 128 and b[:4] == b"S3DF"
    back = FrameHeader.decode(b)
    assert back.t_sensor_ns == hd.t_sensor_ns and back.width == 37 and math.isnan(back.gyro_norm_rad_s)
    assert back.chroma_format == 0 and b[120:] == bytes(8)  # luma-only header: the old reserved bytes stay zero
    hd1 = list(_frames())[1][0]
    b1 = hd1.encode()
    assert b1[120:123] == bytes([CHROMA_CBCR8, 4, ENC_JFIF]) and b1[123:] == bytes(5)
    back1 = FrameHeader.decode(b1)
    assert (back1.chroma_format, back1.chroma_subsample, back1.colour_encoding) == (CHROMA_CBCR8, 4, ENC_JFIF)
    assert chroma_bytes(37, 11, 4) == 2 * 10 * 3 and chroma_bytes(37, 11, 0) == 0


@pytest.mark.skipif(not native.available(), reason="native library not built")
def test_python_and_native_writers_are_byte_identical(tmp_path):
    a, b = tmp_path / "py.mcap", tmp_path / "cpp.mcap"
    write_py(a)
    write_native(b)
    assert a.read_bytes() == b.read_bytes()


def test_official_reader_validates(tmp_path):
    mcap_reader = pytest.importorskip("mcap.reader")
    p = tmp_path / "py.mcap"
    write_py(p)
    with open(p, "rb") as f:
        r = mcap_reader.make_reader(f, validate_crcs=True)
        summary = r.get_summary()
        topics = sorted({ch.topic for _s, ch, _m in r.iter_messages()})
        attachments = sorted(a.name for a in r.iter_attachments())
        metadata = {m.name: m.metadata for m in r.iter_metadata()}
    assert summary.statistics.message_count == 3 + 11
    assert topics == ["/camera/0/image", "/sensor/accelerometer", "/sensor/gyroscope_uncalibrated",
                      "/sensor/type_42"]
    assert attachments == ["device.json", "session.json", "stats.json"]
    assert metadata == {"holoscan_core": {"run_id": "r1"}}
    stream_reader = pytest.importorskip("mcap.stream_reader")
    with open(p, "rb") as f:  # the stream reader validates the data-section CRC
        records = list(stream_reader.StreamReader(f, validate_crcs=True).records)
    assert type(records[-1]).__name__ == "Footer"


def test_loader(tmp_path):
    p = tmp_path / "py.mcap"
    write_py(p)
    cap = load_capture(p)
    assert cap.data_crc_ok and cap.summary_crc_ok
    assert len(cap.frames) == 3 and cap.frames[1].image.shape == (11, 37)
    ref = list(_frames())
    assert np.array_equal(cap.frames[2].image.tobytes(), ref[2][1])
    assert cap.frames[0].chroma is None and cap.frames[2].chroma is None  # luma-only frames decode as before
    assert cap.frames[1].image.tobytes() == ref[1][1][:37 * 11]
    assert cap.frames[1].chroma.shape == (3, 10, 2) and cap.frames[1].chroma.tobytes() == ref[1][1][37 * 11:]
    g = cap.sensors[TYPE_GYROSCOPE_UNCALIBRATED]
    assert g.shape == (5, 8) and int(g[4, 0]) == 1_010_000_000
    assert cap.device["sdk_int"] == 21 and cap.stats["frames"] == 3


def test_corruption_is_detected(tmp_path):
    """Negative control: one flipped pixel byte must break the data CRC (and the official reader)."""
    p = tmp_path / "py.mcap"
    write_py(p)
    raw = bytearray(p.read_bytes())
    raw[400] ^= 0x01
    p.write_bytes(bytes(raw))
    assert read_mcap(p).data_crc_ok is False
    stream_reader = pytest.importorskip("mcap.stream_reader")
    with open(p, "rb") as f, pytest.raises(stream_reader.CRCValidationError):
        list(stream_reader.StreamReader(f, validate_crcs=True).records)


def test_rgb_to_y_cbcr():
    """JFIF luma equals the twin's grey; flat colours give their exact CbCr; a partial edge block averages inside."""
    rgb = np.zeros((6, 9, 3))
    rgb[...] = (210, 40, 40)
    rgb[:, 8] = (40, 60, 210)  # column 8 is alone in the last (partial) 4-wide block
    y, c = rgb_to_y_cbcr(rgb)
    assert y.shape == (6, 9) and c.shape == (2, 3, 2)
    assert y[0, 0] == round(0.299 * 210 + 0.587 * 40 + 0.114 * 40)
    assert tuple(c[0, 0]) == (round(128 - 0.168736 * 210 - 0.331264 * 40 + 0.5 * 40),
                              round(128 + 0.5 * 210 - 0.418688 * 40 - 0.081312 * 40))
    assert tuple(c[1, 2]) == (round(128 - 0.168736 * 40 - 0.331264 * 60 + 0.5 * 210),
                              round(128 + 0.5 * 40 - 0.418688 * 60 - 0.081312 * 210))
