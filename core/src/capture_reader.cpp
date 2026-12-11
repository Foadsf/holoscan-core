// holoscan-core: capture file reader (see capture_reader.hpp). Mirrors python/holoscan_core/mcapio.read_mcap and
// capture.load_capture for unchunked files.
// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/capture_reader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>
#include <set>

#include "holoscan_core/crc32.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define HOLOSCAN_CORE_MMAP 1
#endif

namespace holoscan_core {

namespace {

const uint8_t kMagic[8] = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};

template <class T> T rd(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

struct Cursor {
    const uint8_t* p;
    size_t n, o = 0;
    bool ok = true;
    bool need(size_t k) {
        if (o > n || k > n - o) ok = false;  // checked subtraction: o + k may wrap (CO-1)
        return ok;
    }
    template <class T> T get() {
        if (!need(sizeof(T))) return T();
        T v = rd<T>(p + o);
        o += sizeof(T);
        return v;
    }
    std::string str() {
        const uint32_t len = get<uint32_t>();
        if (!need(len)) return std::string();
        std::string s(reinterpret_cast<const char*>(p + o), len);
        o += len;
        return s;
    }
    std::map<std::string, std::string> str_map() {
        const uint32_t len = get<uint32_t>();
        std::map<std::string, std::string> m;
        if (!need(len)) return m;
        const size_t end = o + len;  // safe: need() proved len <= n - o
        while (ok && o < end) {
            std::string k = str();
            std::string v = str();
            m[k] = v;
        }
        return m;
    }
};

std::string replace_legacy(const std::string& s) {
    const std::string legacy = "scan3d.";
    if (s.compare(0, legacy.size(), legacy) == 0) return "holoscan_core." + s.substr(legacy.size());
    return s;
}

}  // namespace

std::vector<std::string> CaptureFile::camera_ids() const {
    std::vector<std::string> ids;
    std::set<std::string> seen;
    for (const auto& f : frames)
        if (seen.insert(f.camera_id).second) ids.push_back(f.camera_id);
    return ids;
}

const std::vector<SensorSample>* CaptureFile::sensor(std::initializer_list<int32_t> types) const {
    for (int32_t t : types) {
        auto it = sensors.find(t);
        if (it != sensors.end() && !it->second.empty()) return &it->second;
    }
    return nullptr;
}

CaptureBytes::~CaptureBytes() { reset(); }

void CaptureBytes::reset() {
#if defined(HOLOSCAN_CORE_MMAP)
    if (mapped_ && p_) munmap(p_, n_);
#endif
    heap_.reset();
    p_ = nullptr;
    n_ = 0;
    mapped_ = false;
}

bool CaptureBytes::open(const std::string& path, std::string* error) {
    reset();
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
#if defined(HOLOSCAN_CORE_MMAP)
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return fail("cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return fail("empty file " + path);
    }
    const size_t n = static_cast<size_t>(st.st_size);
    // read-only, so the mapping does not count against the commit limit; make_writable() opens single pages
    void* m = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m != MAP_FAILED) {
        ::close(fd);  // the mapping keeps the file
        madvise(m, n, MADV_SEQUENTIAL);  // the data CRC reads it front to back (end_sequential after the load)
        p_ = static_cast<uint8_t*>(m);
        n_ = n;
        mapped_ = true;
        return true;
    }
    ::close(fd);
#endif
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open " + path);
    // 64-bit size: long is 32 bits on Windows, and a 60 s 1440x1080 stereo scan is 2.8 GB
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    const int64_t sz = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    const int64_t sz = static_cast<int64_t>(ftello(f));
    fseeko(f, 0, SEEK_SET);
#endif
    if (sz <= 0) {
        std::fclose(f);
        return fail("empty file " + path);
    }
    heap_.reset(new (std::nothrow) uint8_t[static_cast<size_t>(sz)]);  // not zero-filled: fread overwrites it
    if (!heap_) {
        std::fclose(f);
        return fail("out of memory reading " + path);
    }
    const size_t got = std::fread(heap_.get(), 1, static_cast<size_t>(sz), f);
    std::fclose(f);
    if (got != static_cast<size_t>(sz)) {
        heap_.reset();
        return fail("short read " + path);
    }
    p_ = heap_.get();
    n_ = static_cast<size_t>(sz);
    return true;
}

bool CaptureBytes::make_writable(const uint8_t* p, size_t len) {
    if (!p_ || p < p_) return false;
    const size_t off = static_cast<size_t>(p - p_);
    if (off > n_ || len > n_ - off) return false;  // CO-L5: no wrapping add or underflow
#if defined(HOLOSCAN_CORE_MMAP)
    if (mapped_ && len) {
        const uintptr_t pg = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(pg - 1);
        const uintptr_t e = reinterpret_cast<uintptr_t>(p) + len;
        return mprotect(reinterpret_cast<void*>(a), e - a, PROT_READ | PROT_WRITE) == 0;
    }
#endif
    return true;
}

void CaptureBytes::end_sequential() {
#if defined(HOLOSCAN_CORE_MMAP)
    if (mapped_ && p_) madvise(p_, n_, MADV_NORMAL);
#endif
}

bool load_capture_file(const std::string& path, const std::string& camera_id, CaptureFile* out, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
    if (!out->bytes.open(path, error)) return false;
    const uint8_t* b = out->bytes.data();
    const size_t n = out->bytes.size();
    if (n < 16 + 29 || std::memcmp(b, kMagic, 8) != 0 || std::memcmp(b + n - 8, kMagic, 8) != 0)
        return fail("missing MCAP magic");
    const size_t foot = n - 8 - 29;
    if (b[foot] != 0x02) return fail("missing MCAP footer");

    std::map<uint16_t, std::string> schema_kind;
    struct Ch { uint16_t schema; std::map<std::string, std::string> meta; };
    std::map<uint16_t, Ch> channels;
    std::map<std::string, std::string> attachments;
    size_t o = 8;
    while (o < foot) {
        if (o + 9 > foot) return fail("truncated record header");
        const uint8_t op = b[o];
        const uint64_t len = rd<uint64_t>(b + o + 1);
        // CO-1: checked subtraction against foot (must not overrun into footer/trailing magic).
        if (len > foot - o - 9) return fail("truncated record at " + std::to_string(o));
        Cursor c{b + o + 9, static_cast<size_t>(len)};
        if (op == 0x01) {
            out->profile = c.str();
            out->library = c.str();
        } else if (op == 0x03) {
            const uint16_t sid = c.get<uint16_t>();
            schema_kind[sid] = replace_legacy(c.str());
        } else if (op == 0x04) {
            const uint16_t cid = c.get<uint16_t>();
            Ch ch;
            ch.schema = c.get<uint16_t>();
            c.str();
            c.str();
            ch.meta = c.str_map();
            channels[cid] = ch;
        } else if (op == 0x05) {
            const uint16_t cid = c.get<uint16_t>();
            c.o = 22;
            if (len < 22) return fail("short message record");
            const uint8_t* data = b + o + 9 + 22;
            const size_t dn = static_cast<size_t>(len) - 22;
            auto it = channels.find(cid);
            if (it == channels.end()) return fail("message on an unknown channel");
            const std::string& kind = schema_kind[it->second.schema];
            if (kind == kFrameSchemaName) {
                auto mi = it->second.meta.find("camera_id");
                const std::string cam = mi == it->second.meta.end() ? "0" : mi->second;
                if (!camera_id.empty() && cam != camera_id) {
                    o += 9 + len;
                    continue;
                }
                CaptureFrame fr;
                fr.camera_id = cam;
                if (!decode_frame_header(data, dn, &fr.header)) return fail("bad frame header");
                // CO-2/CO-3: validate payload bounds in 64-bit arithmetic (safe on 32-bit Android).
                const uint64_t pay = fr.header.payload_bytes;
                if (dn < kFrameHeaderBytes || pay > static_cast<uint64_t>(dn - kFrameHeaderBytes))
                    return fail("truncated frame payload");
                if (fr.header.pixel_format == kPixY8) {
                    const uint64_t y_bytes = static_cast<uint64_t>(fr.header.row_stride) * fr.header.height;
                    if (y_bytes > pay) return fail("frame row_stride * height exceeds payload_bytes");
                    fr.pixels = data + kFrameHeaderBytes;
                    fr.chroma = chroma_plane(fr.header, fr.pixels);
                }
                out->frames.push_back(fr);
            } else if (kind == kSensorSchemaName) {
                SensorEventV1 e;
                if (!decode_sensor_event(data, dn, &e)) return fail("bad sensor event");
                SensorSample s;
                s.t_ns = e.t_ns;
                s.accuracy = e.accuracy;
                for (int k = 0; k < 6; ++k) s.v[k] = e.v[k];
                out->sensors[e.type].push_back(s);
            }
        } else if (op == 0x06) {
            return fail("chunked MCAP files are not supported");
        } else if (op == 0x09) {
            c.get<uint64_t>();
            c.get<uint64_t>();
            const std::string name = c.str();
            c.str();
            const uint64_t dl = c.get<uint64_t>();
            if (dl > static_cast<uint64_t>(SIZE_MAX) || !c.need(static_cast<size_t>(dl)))
                return fail("truncated attachment");
            attachments[name] = std::string(reinterpret_cast<const char*>(c.p + c.o), static_cast<size_t>(dl));
        } else if (op == 0x0F) {
            const uint32_t dcrc = c.get<uint32_t>();
            out->data_crc_ok = dcrc == 0 ? -1 : (crc32_update(0, b, o) == dcrc ? 1 : 0);
        }
        o += 9 + static_cast<size_t>(len);
    }
    if (out->profile != kCaptureProfile && out->profile != "scan3d")
        return fail("not a holoscan_core capture (profile '" + out->profile + "')");
    std::stable_sort(out->frames.begin(), out->frames.end(), [](const CaptureFrame& a, const CaptureFrame& b2) {
        return a.header.t_sensor_ns < b2.header.t_sensor_ns;
    });
    for (auto& kv : out->sensors)
        std::stable_sort(kv.second.begin(), kv.second.end(),
                         [](const SensorSample& a, const SensorSample& b2) { return a.t_ns < b2.t_ns; });
    out->bytes.end_sequential();
    out->device = Json::parse(attachments["device.json"]);
    out->session = Json::parse(attachments["session.json"]);
    out->stats = Json::parse(attachments["stats.json"]);
    return true;
}

}  // namespace holoscan_core
