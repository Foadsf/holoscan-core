// Capture writer: CRC vector, MCAP framing, data/summary CRCs, record walk, header round trip.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "check.hpp"
#include "holoscan_core/capture.hpp"
#include "holoscan_core/capture_reader.hpp"
#include "holoscan_core/crc32.hpp"

using namespace holoscan_core;

namespace {

template <typename T>
T rd(const std::vector<uint8_t>& b, size_t off) {
    T v;
    std::memcpy(&v, &b[off], sizeof v);
    return v;
}

std::string write_sample(const std::string& dir) {
    const std::string path = dir + "/test_capture.mcap";
    CaptureWriter w;
    CHECK(w.open(path, "holoscan-core-test", "{\"model\":\"test\"}", "{\"cameras\":[]}", 1000, {{"run_id", "t1"}}));
    std::vector<uint8_t> px(16 * 8 + 16);  // Y plane, then 4 x 2 CbCr samples for the frame that carries chroma
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>(i * 7);
    for (int k = 0; k < 3; ++k) {
        FrameHeaderV1 h;
        h.t_sensor_ns = 5000000 + k * 33000000LL;
        h.exposure_ns = 8000000;
        h.width = 16;
        h.height = 8;
        h.row_stride = 16;
        h.payload_bytes = 16 * 8;
        h.fx = 12.5f;
        h.gyro_norm_rad_s = NAN;
        h.frame_number = k;
        if (k == 1) {  // one colour frame between two luma-only ones (old files are all luma-only)
            h.payload_bytes = 16 * 8 + 16;
            h.chroma_format = kChromaCbCr8;
            h.chroma_subsample = 4;
            h.colour_encoding = kEncJfif;
        }
        CHECK(w.write_frame("0", h, px.data(), h.t_sensor_ns + 1000));
        for (int j = 0; j < 4; ++j) {
            SensorEventV1 e;
            e.t_ns = h.t_sensor_ns + j * 2500000LL;
            e.type = (j % 2) ? 16 : 35;
            e.v[0] = 0.1f * j;
            CHECK(w.write_sensor(e, e.t_ns + 500));
        }
    }
    CHECK(w.frames() == 3 && w.sensor_events() == 12);
    CHECK(w.close("{\"frames\":3}", 999999999));
    return path;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    CHECK(crc32_update(0, "123456789", 9) == 0xCBF43926u);
    CHECK(crc32_update(crc32_update(0, "1234", 4), "56789", 5) == 0xCBF43926u);
    {  // the table-sliced and hardware paths against a bit-wise CRC, at every length and offset up to 40 bytes
        std::vector<uint8_t> buf(4096 + 64);
        uint32_t s = 12345u;
        for (auto& v : buf) v = static_cast<uint8_t>((s = s * 1664525u + 1013904223u) >> 24);
        auto bitwise = [](const uint8_t* p, size_t n) {
            uint32_t c = 0xFFFFFFFFu;
            for (size_t i = 0; i < n; ++i) {
                c ^= p[i];
                for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            return c ^ 0xFFFFFFFFu;
        };
        bool same = true;
        for (size_t off = 0; off < 9; ++off)
            for (size_t n = 0; n < 40; ++n) same = same && crc32_update(0, &buf[off], n) == bitwise(&buf[off], n);
        same = same && crc32_update(0, &buf[3], 4096) == bitwise(&buf[3], 4096);
        same = same && crc32_update(crc32_update(0, &buf[0], 1001), &buf[1001], 3000) == bitwise(&buf[0], 4001);
        CHECK(same);
    }

    const std::string path = write_sample(dir);
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (check::has_flag(argc, argv, "--corrupt") && b.size() > 200) b[100] ^= 0x40;  // inside the data section

    const uint8_t magic[8] = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};
    CHECK(b.size() > 64 && std::memcmp(b.data(), magic, 8) == 0 && std::memcmp(&b[b.size() - 8], magic, 8) == 0);
    const size_t foot = b.size() - 8 - 29;  // footer record: opcode + u64 len + 20 bytes
    CHECK(b[foot] == 0x02 && rd<uint64_t>(b, foot + 1) == 20);
    const auto summary_start = rd<uint64_t>(b, foot + 9);
    const auto summary_offset_start = rd<uint64_t>(b, foot + 17);
    CHECK(summary_start < summary_offset_start && summary_offset_start < foot);
    const uint32_t scrc = crc32_update(0, &b[summary_start], foot + 25 - summary_start);
    CHECK(scrc == rd<uint32_t>(b, foot + 25));
    const size_t data_end = summary_start - 13;
    CHECK(b[data_end] == 0x0F);
    CHECK(crc32_update(0, b.data(), data_end) == rd<uint32_t>(b, data_end + 9));

    // Walk the data section and decode every message.
    size_t pos = 8, frames = 0, sensors = 0;
    while (pos < data_end) {
        const uint8_t op = b[pos];
        const auto len = rd<uint64_t>(b, pos + 1);
        if (op == 0x05) {
            const size_t body = pos + 9 + 22;
            const size_t n = len - 22;
            FrameHeaderV1 h;
            SensorEventV1 e;
            if (n >= kFrameHeaderBytes && decode_frame_header(&b[body], n, &h)) {
                CHECK(h.width == 16 && h.payload_bytes == n - kFrameHeaderBytes && std::isnan(h.gyro_norm_rad_s));
                CHECK(rd<uint64_t>(b, pos + 9 + 6) == static_cast<uint64_t>(h.t_sensor_ns));
                const ChromaPlane c = chroma_plane(h, &b[body] + kFrameHeaderBytes);
                CHECK((h.frame_number == 1) == (c.cbcr != nullptr));
                if (c.cbcr) {
                    CHECK(c.w == 4 && c.h == 2 && c.sub == 4 && c.encoding == kEncJfif);
                    CHECK(c.cbcr == &b[body] + kFrameHeaderBytes + 16 * 8 && c.cbcr[0] == static_cast<uint8_t>(128 * 7));
                    FrameHeaderV1 cut = h;  // a payload one byte short of the chroma plane: no chroma, luma still valid
                    cut.payload_bytes -= 1;
                    CHECK(chroma_plane(cut, &b[body] + kFrameHeaderBytes).cbcr == nullptr);
                } else {
                    CHECK(b[body + 120] == 0 && b[body + 121] == 0 && b[body + 122] == 0);  // as before colour
                }
                ++frames;
            } else if (n == kSensorEventBytes && decode_sensor_event(&b[body], n, &e)) {
                CHECK(e.type == 16 || e.type == 35);
                ++sensors;
            }
        }
        pos += 9 + len;
    }
    CHECK(pos == data_end);
    CHECK(frames == 3 && sensors == 12);
    CHECK(chroma_bytes(16, 8, 4) == 16 && chroma_bytes(17, 9, 4) == 2 * 5 * 3 && chroma_bytes(16, 8, 0) == 0);
    CaptureFile cf;  // the reader resolves the chroma plane per frame
    std::string err;
    CHECK(load_capture_file(path, "", &cf, &err) && cf.frames.size() == 3);
    if (cf.frames.size() == 3) {
        CHECK(cf.frames[0].pixels && !cf.frames[0].chroma.cbcr && !cf.frames[2].chroma.cbcr);
        CHECK(cf.frames[1].chroma.cbcr == cf.frames[1].pixels + 16 * 8 && cf.frames[1].chroma.w == 4);
        // the (mapped) bytes can be patched in place after make_writable, without touching the file
        uint8_t* px = cf.bytes.data() + (cf.frames[0].pixels - cf.bytes.data());
        const uint8_t was = px[0];
        CHECK(cf.bytes.make_writable(px, 16));
        px[0] = static_cast<uint8_t>(was ^ 0xFF);
        CHECK(px[0] == static_cast<uint8_t>(was ^ 0xFF));
        CHECK(!cf.bytes.make_writable(cf.bytes.data() + cf.bytes.size() - 1, 2));  // outside the file
        // moving the capture moves the bytes with it: the frames' pointers stay valid
        const uint8_t* base = cf.bytes.data();
        const size_t n = cf.bytes.size();
        CaptureFile moved = std::move(cf);
        CHECK(moved.bytes.data() == base && moved.bytes.size() == n && !cf.bytes.data() && cf.bytes.size() == 0);
        CHECK(moved.frames[0].pixels[0] == static_cast<uint8_t>(was ^ 0xFF));
    }
    CHECK(sensor_topic(16) == "/sensor/gyroscope_uncalibrated" && sensor_topic(77) == "/sensor/type_77");
    return check::finish("test_capture");
}
