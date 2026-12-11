// holoscan-core: minimal, standards-compliant MCAP writer (https://mcap.dev/spec).
//
// Unchunked data section, then a summary section with Schema, Channel, Statistics, AttachmentIndex and
// MetadataIndex records, SummaryOffset records, and a Footer with summary CRC. The data-section CRC
// covers the leading magic and every record before DataEnd, as the reference writers do.
// Not thread-safe: one thread owns a writer.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace holoscan_core {

class McapWriter {
public:
    McapWriter() = default;
    ~McapWriter();
    McapWriter(const McapWriter&) = delete;
    McapWriter& operator=(const McapWriter&) = delete;

    bool open(const std::string& path, const std::string& profile, const std::string& library);
    bool is_open() const { return f_ != nullptr; }

    // Returns the new id (1-based), or 0 on failure.
    uint16_t add_schema(const std::string& name, const std::string& encoding, const std::string& data);
    uint16_t add_channel(uint16_t schema_id, const std::string& topic, const std::string& message_encoding,
                         const std::map<std::string, std::string>& metadata);

    // The message payload is the concatenation of (a, na) and (b, nb); either may be empty.
    bool write_message(uint16_t channel_id, uint64_t log_time, uint64_t publish_time, const void* a, size_t na,
                       const void* b = nullptr, size_t nb = 0);
    bool add_attachment(const std::string& name, const std::string& media_type, uint64_t log_time,
                        uint64_t create_time, const std::string& data);
    bool add_metadata(const std::string& name, const std::map<std::string, std::string>& metadata);

    // Writes DataEnd, the summary section, the footer and the trailing magic, then closes the file.
    bool close();

    uint64_t message_count() const { return message_count_; }
    uint64_t bytes_written() const { return pos_; }
    bool failed() const { return failed_; }

private:
    struct Schema { uint16_t id; std::string name, encoding, data; };
    struct Channel { uint16_t id, schema_id; std::string topic, encoding; std::map<std::string, std::string> meta; };
    struct AttachmentIndex { uint64_t offset, length, log_time, create_time, data_size; std::string name, media_type; };
    struct MetadataIndex { uint64_t offset, length; std::string name; };

    void raw(const void* p, size_t n, bool data_section);
    void record(uint8_t opcode, const std::vector<uint8_t>& content, bool data_section);

    FILE* f_ = nullptr;
    bool failed_ = false;
    uint64_t pos_ = 0;
    uint32_t data_crc_ = 0;
    std::vector<Schema> schemas_;
    std::vector<Channel> channels_;
    std::vector<AttachmentIndex> attachments_;
    std::vector<MetadataIndex> metadata_;
    std::map<uint16_t, uint64_t> channel_counts_;
    std::map<uint16_t, uint32_t> sequence_;
    uint64_t message_count_ = 0;
    uint64_t t_start_ = 0, t_end_ = 0;
};

// Little-endian record-field builder shared by the writer and its tests.
class ByteBuilder {
public:
    std::vector<uint8_t> buf;
    void u8(uint8_t v) { buf.push_back(v); }
    void u16(uint16_t v) { put(&v, 2); }
    void u32(uint32_t v) { put(&v, 4); }
    void u64(uint64_t v) { put(&v, 8); }
    void bytes(const void* p, size_t n) {
        const auto* c = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), c, c + n);
    }
    // Set when a string was too large for its u32 length prefix (CO-22): the
    // writer checks it and fails the record instead of writing a corrupt one.
    bool failed = false;
    void str(const std::string& s) {
        if (static_cast<uint64_t>(s.size()) > UINT32_MAX) {  // CO-22: the length would truncate past 4 GiB
            failed = true;
            u32(0);
            return;
        }
        u32(static_cast<uint32_t>(s.size()));
        bytes(s.data(), s.size());
    }
    void str_map(const std::map<std::string, std::string>& m);

private:
    void put(const void* p, size_t n);  // host must be little-endian (static_assert in the .cpp)
};

}  // namespace holoscan_core
