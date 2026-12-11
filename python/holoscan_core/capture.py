"""The holoscan_core capture contract (docs/FORMAT.md): frame/sensor message layouts, writer and loader.

The writer reproduces core/src/capture.cpp byte for byte (tests/test_parity.py checks this against the
shared library); the loader turns a capture file into numpy arrays for reconstruction.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .mcapio import McapWriter, read_mcap

PROFILE = "holoscan_core"
LEGACY_PROFILE = "scan3d"
SCHEMA_ENCODING = "holoscan-core-c-struct"
MESSAGE_ENCODING = "holoscan-core-le"
FRAME_SCHEMA = "holoscan_core.FrameV1"
SENSOR_SCHEMA = "holoscan_core.SensorEventV1"
FRAME_MAGIC = 0x46443353
FRAME_HEADER_BYTES = 128
SENSOR_EVENT_BYTES = 40
PIX_Y8 = 1
CHROMA_NONE, CHROMA_CBCR8 = 0, 1  # chroma_format: interleaved Cb, Cr after the Y plane
ENC_UNKNOWN, ENC_JFIF, ENC_BT601_LIMITED, ENC_BT709_LIMITED, ENC_BT709_FULL = 0, 1, 2, 3, 4
CHROMA_SUBSAMPLE = 4  # what the app writes: one CbCr sample per 4 x 4 luma pixels
FLAG_TORCH, FLAG_AE_LOCKED, FLAG_AF_LOCKED, FLAG_OIS_ON, FLAG_FLASH_FIRED, FLAG_INTRINSICS_CALIBRATED = (
    1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5)
TS_UNKNOWN, TS_REALTIME = 0, 1

TYPE_ACCELEROMETER, TYPE_GYROSCOPE, TYPE_GYROSCOPE_UNCALIBRATED, TYPE_ACCELEROMETER_UNCALIBRATED = 1, 4, 16, 35

FRAME_SCHEMA_TEXT = (
    "# holoscan_core.FrameV1: little-endian, 128-byte header then payload_bytes of pixels\n"
    "u32 magic=0x46443353 @0; u16 version=1 @4; u16 header_size=128 @6\n"
    "i64 t_sensor_ns @8; i64 exposure_ns @16; i64 frame_duration_ns @24; i64 rolling_shutter_skew_ns @32\n"
    "i64 frame_number @40; i32 iso @48; f32 focus_distance_diopters @52; f32 focal_length_mm @56\n"
    "f32 fx @60; f32 fy @64; f32 cx @68; f32 cy @72; f32 ois_shift_x_px @76; f32 ois_shift_y_px @80\n"
    "u16 width @84; u16 height @86; u32 row_stride @88; u32 pixel_format @92 (1=Y8); u32 flags @96\n"
    "u32 payload_bytes @100; f32 gyro_norm_rad_s @104; u32 timestamp_source @108 (0=unknown,1=realtime)\n"
    "i64 t_arrival_ns @112; u8 chroma_format @120 (0=none,1=CbCr8 interleaved after the Y plane)\n"
    "u8 chroma_subsample @121; u8 colour_encoding @122 (0=unknown,1=JFIF,2=BT.601 limited,3=BT.709 limited,"
    "4=BT.709 full); u8[5] reserved @123\n")
SENSOR_SCHEMA_TEXT = (
    "# holoscan_core.SensorEventV1: little-endian, 40 bytes\n"
    "i64 t_ns @0; i32 type @8 (android.hardware.Sensor TYPE_*); i32 accuracy @12; f32 values[6] @16\n")

_SENSOR_NAMES = {1: "accelerometer", 2: "magnetic_field", 4: "gyroscope", 6: "pressure", 9: "gravity",
                 10: "linear_acceleration", 11: "rotation_vector", 14: "magnetic_field_uncalibrated",
                 15: "game_rotation_vector", 16: "gyroscope_uncalibrated", 35: "accelerometer_uncalibrated"}

# <magic u32><version u16><header_size u16> then the fields at their documented offsets (no padding).
_HDR = struct.Struct("<IHHqqqqqiffffffffHHIIIIfIqBBB5x")
assert _HDR.size == FRAME_HEADER_BYTES
_EVT = struct.Struct("<qii6f")
assert _EVT.size == SENSOR_EVENT_BYTES


def sensor_topic(sensor_type: int) -> str:
    return "/sensor/" + _SENSOR_NAMES.get(sensor_type, f"type_{sensor_type}")


@dataclass
class FrameHeader:
    t_sensor_ns: int = 0
    exposure_ns: int = 0
    frame_duration_ns: int = 0
    rolling_shutter_skew_ns: int = 0
    frame_number: int = 0
    iso: int = 0
    focus_distance_diopters: float = 0.0
    focal_length_mm: float = 0.0
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    ois_shift_x_px: float = 0.0
    ois_shift_y_px: float = 0.0
    width: int = 0
    height: int = 0
    row_stride: int = 0
    pixel_format: int = PIX_Y8
    flags: int = 0
    payload_bytes: int = 0
    gyro_norm_rad_s: float = math.nan
    timestamp_source: int = TS_UNKNOWN
    t_arrival_ns: int = 0
    chroma_format: int = CHROMA_NONE
    chroma_subsample: int = 0
    colour_encoding: int = ENC_UNKNOWN

    def encode(self) -> bytes:
        return _HDR.pack(FRAME_MAGIC, 1, FRAME_HEADER_BYTES, *asdict(self).values())

    @classmethod
    def decode(cls, b: bytes) -> "FrameHeader":
        if len(b) < FRAME_HEADER_BYTES:
            raise ValueError("frame message shorter than its header")
        v = _HDR.unpack_from(b, 0)
        if v[0] != FRAME_MAGIC or v[1] != 1 or v[2] < FRAME_HEADER_BYTES:
            raise ValueError("bad frame header magic/version")
        return cls(*v[3:])


@dataclass
class SensorEvent:
    t_ns: int
    type: int
    accuracy: int = 3
    v: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def encode(self) -> bytes:
        vals = (list(self.v) + [0.0] * 6)[:6]
        return _EVT.pack(self.t_ns, self.type, self.accuracy, *vals)


class CaptureWriter:
    """Python twin of holoscan_core::CaptureWriter (same record order, same bytes)."""

    def __init__(self, path: str | Path, library: str, device_json: str, session_json: str,
                 create_time_ns: int, metadata: dict[str, str]):
        self.mcap = McapWriter(path, PROFILE, library)
        self.frame_schema = self.mcap.add_schema(FRAME_SCHEMA, SCHEMA_ENCODING, FRAME_SCHEMA_TEXT)
        self.sensor_schema = self.mcap.add_schema(SENSOR_SCHEMA, SCHEMA_ENCODING, SENSOR_SCHEMA_TEXT)
        self.mcap.add_attachment("device.json", "application/json", create_time_ns, create_time_ns,
                                 device_json.encode())
        self.mcap.add_attachment("session.json", "application/json", create_time_ns, create_time_ns,
                                 session_json.encode())
        self.mcap.add_metadata("holoscan_core", metadata)
        self.cam_ch: dict[str, int] = {}
        self.sensor_ch: dict[int, int] = {}
        self.frames = 0
        self.sensor_events = 0

    def write_frame(self, camera_id: str, h: FrameHeader, pixels: bytes, publish_time_ns: int) -> None:
        if camera_id not in self.cam_ch:
            self.cam_ch[camera_id] = self.mcap.add_channel(self.frame_schema, f"/camera/{camera_id}/image",
                                                           MESSAGE_ENCODING, {"camera_id": camera_id})
        if len(pixels) != h.payload_bytes:
            raise ValueError("payload size does not match header.payload_bytes")
        self.mcap.write_message(self.cam_ch[camera_id], h.t_sensor_ns, publish_time_ns, h.encode() + pixels)
        self.frames += 1

    def write_sensor(self, e: SensorEvent, publish_time_ns: int) -> None:
        if e.type not in self.sensor_ch:
            self.sensor_ch[e.type] = self.mcap.add_channel(self.sensor_schema, sensor_topic(e.type),
                                                           MESSAGE_ENCODING, {"sensor_type": str(e.type)})
        self.mcap.write_message(self.sensor_ch[e.type], e.t_ns, publish_time_ns, e.encode())
        self.sensor_events += 1

    def close(self, stats_json: str, time_ns: int) -> None:
        self.mcap.add_attachment("stats.json", "application/json", time_ns, time_ns, stats_json.encode())
        self.mcap.close()


def chroma_bytes(width: int, height: int, s: int) -> int:
    """Bytes of the CbCr plane after the Y plane at subsample s (core capture.cpp chroma_bytes)."""
    return 0 if s <= 0 else 2 * (-(-width // s)) * (-(-height // s))


def rgb_to_y_cbcr(rgb: np.ndarray, s: int = CHROMA_SUBSAMPLE) -> tuple[np.ndarray, np.ndarray]:
    """sRGB codes (h, w, 3) -> JFIF luma (h, w) uint8 and CbCr (ceil(h/s), ceil(w/s), 2) uint8, Cb/Cr box-averaged
    over s x s pixels: the payload the app writes (FramePairer / native_capture average the 4:2:0 planes 2 x 2)."""
    c = np.asarray(rgb, dtype=np.float64)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    h, w = y.shape
    ch, cw = -(-h // s), -(-w // s)
    out = np.empty((ch, cw, 2))
    for k, p in enumerate((cb, cr)):
        pad = np.pad(p, ((0, ch * s - h), (0, cw * s - w)), mode="edge")  # edge blocks: mean of the pixels inside
        n = np.pad(np.ones_like(p), ((0, ch * s - h), (0, cw * s - w)))
        sums = (pad * (n > 0)).reshape(ch, s, cw, s).sum(axis=(1, 3))
        out[..., k] = sums / n.reshape(ch, s, cw, s).sum(axis=(1, 3))
    return (np.clip(np.round(y), 0, 255).astype(np.uint8), np.clip(np.round(out), 0, 255).astype(np.uint8))


@dataclass
class Frame:
    camera_id: str
    header: FrameHeader
    image: np.ndarray  # (height, width) uint8
    chroma: np.ndarray | None = None  # (ceil(h/s), ceil(w/s), 2) uint8 Cb, Cr when the frame carries chroma


@dataclass
class Capture:
    path: Path
    library: str
    device: dict
    session: dict
    stats: dict
    metadata: dict[str, dict[str, str]]
    frames: list[Frame]
    sensors: dict[int, np.ndarray] = field(default_factory=dict)  # type -> (N, 8) float64: t_ns, accuracy, v0..v5
    data_crc_ok: bool | None = None
    summary_crc_ok: bool | None = None
    sensor_t_ns: dict[int, np.ndarray] = field(default_factory=dict)  # type -> (N,) int64 exact ns timestamps

    def sensor(self, *types: int) -> tuple[int, np.ndarray] | None:
        """First available sensor stream among types (preference order)."""
        for t in types:
            if t in self.sensors and len(self.sensors[t]):
                return t, self.sensors[t]
        return None

    def sensor_times(self, typ: int) -> np.ndarray:
        """Exact int64 nanosecond timestamps for sensor stream `typ`."""
        if typ in self.sensor_t_ns:
            return self.sensor_t_ns[typ]
        return self.sensors[typ][:, 0].astype(np.int64)


def _json_attachment(f, name: str) -> dict:
    """One JSON attachment, or {} when absent. A malformed attachment (or a non-object) is a ValueError naming it:
    silently substituting {} would hide a corrupt device/session record."""
    raw = f.attachments.get(name)
    if not raw:
        return {}
    try:
        obj = json.loads(raw.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"attachment {name}: not valid JSON ({e})") from e
    if not isinstance(obj, dict):
        raise ValueError(f"attachment {name}: expected a JSON object, got {type(obj).__name__}")
    return obj


def load_capture(path: str | Path, camera_id: str | None = None, load_images: bool = True) -> Capture:
    f = read_mcap(path)
    if f.profile not in (PROFILE, LEGACY_PROFILE):
        raise ValueError(f"not a holoscan_core capture (profile {f.profile!r})")
    # android-3dscan captures (profile "scan3d") have the same binary layout under the old names
    schema_kind = {sid: s[0].replace(LEGACY_PROFILE + ".", PROFILE + ".", 1) for sid, s in f.schemas.items()}
    frames: list[Frame] = []
    events: dict[int, list[tuple]] = {}
    for m in f.messages:
        ch = f.channels.get(m.channel_id)
        if ch is None:
            raise ValueError(f"message references unknown channel id {m.channel_id}")
        sid, _topic, _enc, meta = ch
        kind = schema_kind.get(sid)
        if kind == FRAME_SCHEMA:
            cam = meta.get("camera_id", "0")
            if camera_id is not None and cam != camera_id:
                continue
            h = FrameHeader.decode(m.data)
            if h.width <= 0 or h.height <= 0:
                raise ValueError(f"frame {h.frame_number}: non-positive size {h.width}x{h.height}")
            if h.row_stride < h.width:
                raise ValueError(f"frame {h.frame_number}: row_stride {h.row_stride} < width {h.width}")
            if h.payload_bytes > len(m.data) - FRAME_HEADER_BYTES:
                raise ValueError(f"frame {h.frame_number}: payload_bytes {h.payload_bytes} exceeds the "
                                 f"{len(m.data) - FRAME_HEADER_BYTES}-byte message payload")
            if h.row_stride * h.height > h.payload_bytes:
                raise ValueError(f"frame {h.frame_number}: row_stride {h.row_stride} x height {h.height} "
                                 f"exceeds payload_bytes {h.payload_bytes}")
            img = np.empty((0, 0), np.uint8)
            chroma = None
            if load_images and h.pixel_format == PIX_Y8:
                y_bytes = h.row_stride * h.height
                px = np.frombuffer(m.data, np.uint8, y_bytes, FRAME_HEADER_BYTES)
                img = px.reshape(h.height, h.row_stride)[:, :h.width].copy()
                s = h.chroma_subsample
                nc = chroma_bytes(h.width, h.height, s)
                if h.chroma_format == CHROMA_CBCR8 and nc and y_bytes + nc <= h.payload_bytes:
                    chroma = np.frombuffer(m.data, np.uint8, nc, FRAME_HEADER_BYTES + y_bytes).reshape(
                        -(-h.height // s), -(-h.width // s), 2).copy()
            frames.append(Frame(cam, h, img, chroma))
        elif kind == SENSOR_SCHEMA:
            if len(m.data) < SENSOR_EVENT_BYTES:
                raise ValueError(f"sensor message is {len(m.data)} bytes, shorter than {SENSOR_EVENT_BYTES}")
            t, typ, acc, *v = _EVT.unpack_from(m.data, 0)
            events.setdefault(typ, []).append((t, acc, *v))
    frames.sort(key=lambda fr: fr.header.t_sensor_ns)
    sensors = {}
    sensor_t_ns = {}
    for typ, rows in events.items():
        rows.sort(key=lambda r: r[0])
        ts = np.array([r[0] for r in rows], dtype=np.int64)
        # A zero-length interval is unusable downstream (gyro integration and blur divide by dt): keep the first
        # sample of each distinct nanosecond timestamp.
        keep = np.ones(len(ts), bool)
        keep[1:] = ts[1:] != ts[:-1]
        # Keep exact 64-bit ns timestamps in sensor_t_ns (int64 works identically on Windows, macOS ARM64, and Linux;
        # np.longdouble is only float64 on Windows/ARM64), while keeping sensors[typ] as float64 for scipy/cv2/JSON.
        sensor_t_ns[typ] = ts[keep]
        sensors[typ] = np.array([r for r, k in zip(rows, keep) if k], dtype=np.float64)
    return Capture(Path(path), f.library, _json_attachment(f, "device.json"), _json_attachment(f, "session.json"),
                   _json_attachment(f, "stats.json"), f.metadata, frames, sensors, f.data_crc_ok,
                   f.summary_crc_ok, sensor_t_ns)
