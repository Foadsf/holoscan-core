"""Minimal MCAP writer and reader (https://mcap.dev/spec), byte-identical to core/src/mcap_writer.cpp.

The writer emits an unchunked data section and a summary (Schema, Channel, Statistics,
AttachmentIndex, MetadataIndex, SummaryOffset) with data and summary CRCs. The reader parses
unchunked files written by any compliant writer and validates both CRCs.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator

MAGIC = b"\x89MCAP0\r\n"
OP_HEADER, OP_FOOTER, OP_SCHEMA, OP_CHANNEL, OP_MESSAGE = 0x01, 0x02, 0x03, 0x04, 0x05
OP_CHUNK, OP_ATTACHMENT, OP_ATTACHMENT_INDEX, OP_STATISTICS = 0x06, 0x09, 0x0A, 0x0B
OP_METADATA, OP_METADATA_INDEX, OP_SUMMARY_OFFSET, OP_DATA_END = 0x0C, 0x0D, 0x0E, 0x0F


def _str(s: str | bytes) -> bytes:
    b = s.encode() if isinstance(s, str) else s
    return struct.pack("<I", len(b)) + b


def _map(m: dict[str, str]) -> bytes:
    inner = b"".join(_str(k) + _str(v) for k, v in sorted(m.items(), key=lambda kv: kv[0].encode()))
    return struct.pack("<I", len(inner)) + inner


class McapWriter:
    def __init__(self, path: str | Path, profile: str, library: str):
        self._f: BinaryIO = open(path, "wb")
        self.pos = 0
        self._crc = 0
        self.schemas: list[tuple[int, str, str, bytes]] = []
        self.channels: list[tuple[int, int, str, str, dict[str, str]]] = []
        self.attachments: list[tuple[int, int, int, int, int, str, str]] = []
        self.metadata: list[tuple[int, int, str]] = []
        self.counts: dict[int, int] = {}
        self.seq: dict[int, int] = {}
        self.message_count = 0
        self.t_start = 0
        self.t_end = 0
        self._raw(MAGIC, True)
        self._record(OP_HEADER, _str(profile) + _str(library), True)

    def _raw(self, b: bytes, data: bool) -> None:
        self._f.write(b)
        if data:
            self._crc = zlib.crc32(b, self._crc)
        self.pos += len(b)

    def _record(self, op: int, content: bytes, data: bool) -> None:
        self._raw(struct.pack("<BQ", op, len(content)) + content, data)

    @staticmethod
    def _schema_body(sid: int, name: str, enc: str, data: bytes) -> bytes:
        return struct.pack("<H", sid) + _str(name) + _str(enc) + _str(data)

    @staticmethod
    def _channel_body(cid: int, sid: int, topic: str, enc: str, meta: dict[str, str]) -> bytes:
        return struct.pack("<HH", cid, sid) + _str(topic) + _str(enc) + _map(meta)

    def add_schema(self, name: str, encoding: str, data: bytes | str) -> int:
        d = data.encode() if isinstance(data, str) else data
        sid = len(self.schemas) + 1
        self.schemas.append((sid, name, encoding, d))
        self._record(OP_SCHEMA, self._schema_body(sid, name, encoding, d), True)
        return sid

    def add_channel(self, schema_id: int, topic: str, message_encoding: str, metadata: dict[str, str]) -> int:
        cid = len(self.channels) + 1
        self.channels.append((cid, schema_id, topic, message_encoding, dict(metadata)))
        self.counts[cid] = 0
        self._record(OP_CHANNEL, self._channel_body(cid, schema_id, topic, message_encoding, metadata), True)
        return cid

    def write_message(self, channel_id: int, log_time: int, publish_time: int, data: bytes) -> None:
        if channel_id not in self.counts:
            raise ValueError(f"unknown channel id {channel_id} (use add_channel first)")
        import operator
        times = []
        for name, t in (("log_time", log_time), ("publish_time", publish_time)):
            if isinstance(t, bool):
                raise ValueError(f"{name} {t!r} is outside the int64 ns range")
            try:
                ti = operator.index(t)
            except TypeError as e:
                raise ValueError(f"{name} {t!r} is outside the int64 ns range") from e
            if ti < 0 or ti >= 2 ** 63:
                raise ValueError(f"{name} {t!r} is outside the int64 ns range")
            times.append(ti)
        log_time, publish_time = times
        seq = self.seq.get(channel_id, 0)
        self.seq[channel_id] = seq + 1
        self._record(OP_MESSAGE, struct.pack("<HIQQ", channel_id, seq, log_time, publish_time) + data, True)
        if self.message_count == 0 or log_time < self.t_start:
            self.t_start = log_time
        if self.message_count == 0 or log_time > self.t_end:
            self.t_end = log_time
        self.message_count += 1
        self.counts[channel_id] += 1

    def add_attachment(self, name: str, media_type: str, log_time: int, create_time: int, data: bytes) -> None:
        body = struct.pack("<QQ", log_time, create_time) + _str(name) + _str(media_type)
        body += struct.pack("<Q", len(data)) + data
        body += struct.pack("<I", zlib.crc32(body))
        off = self.pos
        self._record(OP_ATTACHMENT, body, True)
        self.attachments.append((off, self.pos - off, log_time, create_time, len(data), name, media_type))

    def add_metadata(self, name: str, metadata: dict[str, str]) -> None:
        off = self.pos
        self._record(OP_METADATA, _str(name) + _map(metadata), True)
        self.metadata.append((off, self.pos - off, name))

    def close(self) -> None:
        self._record(OP_DATA_END, struct.pack("<I", self._crc), False)
        summary_start = self.pos
        scrc = 0
        groups: list[tuple[int, int, int]] = []

        def rec(op: int, content: bytes) -> None:
            nonlocal scrc
            b = struct.pack("<BQ", op, len(content)) + content
            scrc = zlib.crc32(b, scrc)
            self._raw(b, False)

        def group(op: int, bodies: list[bytes]) -> None:
            if not bodies:
                return
            start = self.pos
            for b in bodies:
                rec(op, b)
            groups.append((op, start, self.pos - start))

        group(OP_SCHEMA, [self._schema_body(*s) for s in self.schemas])
        group(OP_CHANNEL, [self._channel_body(*c) for c in self.channels])
        counts = b"".join(struct.pack("<HQ", k, v) for k, v in sorted(self.counts.items()))
        stats = struct.pack("<QHIIIIQQ", self.message_count, len(self.schemas), len(self.channels),
                            len(self.attachments), len(self.metadata), 0, self.t_start, self.t_end)
        group(OP_STATISTICS, [stats + struct.pack("<I", len(counts)) + counts])
        group(OP_ATTACHMENT_INDEX, [struct.pack("<QQQQQ", o, ln, lt, ct, ds) + _str(n) + _str(mt)
                                    for (o, ln, lt, ct, ds, n, mt) in self.attachments])
        group(OP_METADATA_INDEX, [struct.pack("<QQ", o, ln) + _str(n) for (o, ln, n) in self.metadata])
        summary_offset_start = self.pos
        for op, start, length in groups:
            rec(OP_SUMMARY_OFFSET, struct.pack("<BQQ", op, start, length))
        foot = struct.pack("<BQQQ", OP_FOOTER, 20, summary_start, summary_offset_start)
        scrc = zlib.crc32(foot, scrc)
        self._raw(foot + struct.pack("<I", scrc) + MAGIC, False)
        self._f.close()


@dataclass
class Message:
    channel_id: int
    sequence: int
    log_time: int
    publish_time: int
    data: bytes


@dataclass
class McapFile:
    profile: str = ""
    library: str = ""
    schemas: dict[int, tuple[str, str, bytes]] = field(default_factory=dict)
    channels: dict[int, tuple[int, str, str, dict[str, str]]] = field(default_factory=dict)
    attachments: dict[str, bytes] = field(default_factory=dict)
    metadata: dict[str, dict[str, str]] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    statistics: dict[str, int] = field(default_factory=dict)
    data_crc_ok: bool | None = None
    summary_crc_ok: bool | None = None

    def topic_messages(self, topic: str) -> Iterator[Message]:
        ids = {cid for cid, ch in self.channels.items() if ch[1] == topic}
        return (m for m in self.messages if m.channel_id in ids)


class McapError(ValueError):
    pass


def _need(b: bytes, o: int, n: int, what: str) -> None:
    if o < 0 or n < 0 or o + n > len(b):
        raise McapError(f"{what}: read at {o}+{n} past end of {len(b)}-byte buffer")


def _rd_str(b: bytes, o: int) -> tuple[str, int]:
    _need(b, o, 4, "string length")
    (n,) = struct.unpack_from("<I", b, o)
    _need(b, o + 4, n, "string bytes")
    try:
        return b[o + 4:o + 4 + n].decode(), o + 4 + n
    except UnicodeDecodeError as e:
        raise McapError(f"string bytes are not valid UTF-8: {e}") from e


def _rd_map(b: bytes, o: int) -> tuple[dict[str, str], int]:
    _need(b, o, 4, "map length")
    (n,) = struct.unpack_from("<I", b, o)
    end = o + 4 + n
    _need(b, o + 4, n, "map bytes")
    o += 4
    m = {}
    while o < end:
        k, o = _rd_str(b, o)
        v, o = _rd_str(b, o)
        m[k] = v
    if o != end:
        raise McapError("map entries overrun the map length")
    return m, end


def read_mcap(path: str | Path, messages: bool = True) -> McapFile:
    """Parse an unchunked MCAP file; raises McapError on framing errors. CRCs are checked, not enforced."""
    b = Path(path).read_bytes()
    if len(b) < 2 * len(MAGIC) + 29 or b[:8] != MAGIC or b[-8:] != MAGIC:
        raise McapError("missing MCAP magic")
    out = McapFile()
    foot = len(b) - 8 - 29
    if b[foot] != OP_FOOTER:
        raise McapError("missing footer")
    summary_start, summary_offset_start, summary_crc = struct.unpack_from("<QQI", b, foot + 9)
    if summary_start:
        if summary_start > foot:
            raise McapError(f"summary_start {summary_start} past footer {foot}")
        out.summary_crc_ok = summary_crc == 0 or zlib.crc32(b[summary_start:foot + 25]) == summary_crc
    o = 8
    while o < foot:
        if o + 9 > foot:
            raise McapError(f"truncated record header at {o}")
        op, ln = struct.unpack_from("<BQ", b, o)
        if ln > foot - o - 9:
            raise McapError(f"truncated record at {o}")
        body = b[o + 9:o + 9 + ln]
        if op == OP_HEADER:
            out.profile, p = _rd_str(body, 0)
            out.library, _ = _rd_str(body, p)
        elif op == OP_SCHEMA:
            _need(body, 0, 2, "schema id")
            (sid,) = struct.unpack_from("<H", body, 0)
            name, p = _rd_str(body, 2)
            enc, p = _rd_str(body, p)
            _need(body, p, 4, "schema data length")
            (n,) = struct.unpack_from("<I", body, p)
            _need(body, p + 4, n, "schema data")
            out.schemas[sid] = (name, enc, body[p + 4:p + 4 + n])
        elif op == OP_CHANNEL:
            _need(body, 0, 4, "channel ids")
            cid, sid = struct.unpack_from("<HH", body, 0)
            topic, p = _rd_str(body, 4)
            enc, p = _rd_str(body, p)
            meta, _ = _rd_map(body, p)
            out.channels[cid] = (sid, topic, enc, meta)
        elif op == OP_MESSAGE and messages:
            _need(body, 0, 22, "message header")
            cid, seq, lt, pt = struct.unpack_from("<HIQQ", body, 0)
            out.messages.append(Message(cid, seq, lt, pt, body[22:]))
        elif op == OP_CHUNK:
            raise McapError("chunked MCAP files are not supported by this reader; use the mcap package")
        elif op == OP_ATTACHMENT:
            _need(body, 0, 16, "attachment header")
            _lt, _ct = struct.unpack_from("<QQ", body, 0)
            name, p = _rd_str(body, 16)
            _mt, p = _rd_str(body, p)
            _need(body, p, 8, "attachment data length")
            (n,) = struct.unpack_from("<Q", body, p)
            _need(body, p + 8, n, "attachment data")
            _need(body, p + 8 + n, 4, "attachment CRC")
            data = body[p + 8:p + 8 + n]
            (crc,) = struct.unpack_from("<I", body, p + 8 + n)
            if crc and zlib.crc32(body[:p + 8 + n]) != crc:
                raise McapError(f"attachment {name}: CRC mismatch")
            out.attachments[name] = data
        elif op == OP_METADATA:
            name, p = _rd_str(body, 0)
            out.metadata[name], _ = _rd_map(body, p)
        elif op == OP_DATA_END:
            _need(body, 0, 4, "data-end CRC")
            (dcrc,) = struct.unpack_from("<I", body, 0)
            out.data_crc_ok = dcrc == 0 or zlib.crc32(b[:o]) == dcrc
        elif op == OP_STATISTICS:
            _need(body, 0, struct.calcsize("<QHIIIIQQ"), "statistics")
            v = struct.unpack_from("<QHIIIIQQ", body, 0)
            out.statistics = dict(zip(("message_count", "schema_count", "channel_count", "attachment_count",
                                       "metadata_count", "chunk_count", "message_start_time",
                                       "message_end_time"), v))
        o += 9 + ln
    return out
