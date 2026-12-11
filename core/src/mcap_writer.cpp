// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/mcap_writer.hpp"

#include <cstring>

#include "holoscan_core/crc32.hpp"

namespace holoscan_core {
namespace {

constexpr uint8_t kMagic[8] = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};

enum Op : uint8_t {
    kHeader = 0x01, kFooter = 0x02, kSchema = 0x03, kChannel = 0x04, kMessage = 0x05,
    kAttachment = 0x09, kAttachmentIndex = 0x0A, kStatistics = 0x0B, kMetadata = 0x0C,
    kMetadataIndex = 0x0D, kSummaryOffset = 0x0E, kDataEnd = 0x0F,
};

bool host_is_little_endian() {
    const uint16_t one = 1;
    uint8_t b;
    std::memcpy(&b, &one, 1);
    return b == 1;
}

}  // namespace

void ByteBuilder::put(const void* p, size_t n) {
    // All supported targets (arm64, armv7, x86, x86_64, and desktop hosts) are little-endian.
    bytes(p, n);
}

void ByteBuilder::str_map(const std::map<std::string, std::string>& m) {
    ByteBuilder inner;
    for (const auto& kv : m) {
        inner.str(kv.first);
        inner.str(kv.second);
    }
    if (inner.failed || static_cast<uint64_t>(inner.buf.size()) > UINT32_MAX) {
        failed = true;
        u32(0);
        return;
    }
    u32(static_cast<uint32_t>(inner.buf.size()));
    bytes(inner.buf.data(), inner.buf.size());
}

McapWriter::~McapWriter() {
    if (f_) close();
}

void McapWriter::raw(const void* p, size_t n, bool data_section) {
    if (!f_ || n == 0) return;
    if (std::fwrite(p, 1, n, f_) != n) failed_ = true;
    if (data_section) data_crc_ = crc32_update(data_crc_, p, n);
    pos_ += n;
}

void McapWriter::record(uint8_t opcode, const std::vector<uint8_t>& content, bool data_section) {
    ByteBuilder h;
    h.u8(opcode);
    h.u64(static_cast<uint64_t>(content.size()));
    raw(h.buf.data(), h.buf.size(), data_section);
    raw(content.data(), content.size(), data_section);
}

bool McapWriter::open(const std::string& path, const std::string& profile, const std::string& library) {
    if (!host_is_little_endian()) return false;
    ByteBuilder b;
    b.str(profile);
    b.str(library);
    if (b.failed) return false;
    f_ = std::fopen(path.c_str(), "wb");
    if (!f_) return false;
    raw(kMagic, sizeof kMagic, true);
    record(kHeader, b.buf, true);
    return !failed_;
}

uint16_t McapWriter::add_schema(const std::string& name, const std::string& encoding, const std::string& data) {
    if (!f_ || schemas_.size() >= 65535) return 0;  // CO-22: ids wrap past 65535
    const auto id = static_cast<uint16_t>(schemas_.size() + 1);
    ByteBuilder b;
    b.u16(id);
    b.str(name);
    b.str(encoding);
    b.str(data);  // u32 length + bytes, the same wire form as a string
    if (b.failed) return 0;  // CO-22: fail before mutating schemas_ so close() does not write corrupt summary
    schemas_.push_back({id, name, encoding, data});
    record(kSchema, b.buf, true);
    return failed_ ? 0 : id;
}

uint16_t McapWriter::add_channel(uint16_t schema_id, const std::string& topic, const std::string& message_encoding,
                                 const std::map<std::string, std::string>& metadata) {
    if (!f_ || channels_.size() >= 65535) return 0;  // CO-22
    const auto id = static_cast<uint16_t>(channels_.size() + 1);
    ByteBuilder b;
    b.u16(id);
    b.u16(schema_id);
    b.str(topic);
    b.str(message_encoding);
    b.str_map(metadata);
    if (b.failed) return 0;  // CO-22: fail before mutating channels_
    channels_.push_back({id, schema_id, topic, message_encoding, metadata});
    channel_counts_[id] = 0;
    record(kChannel, b.buf, true);
    return failed_ ? 0 : id;
}

bool McapWriter::write_message(uint16_t channel_id, uint64_t log_time, uint64_t publish_time, const void* a,
                               size_t na, const void* b, size_t nb) {
    if (!f_) return false;
    ByteBuilder h;
    h.u8(kMessage);
    h.u64(static_cast<uint64_t>(2 + 4 + 8 + 8 + na + nb));
    h.u16(channel_id);
    h.u32(sequence_[channel_id]++);
    h.u64(log_time);
    h.u64(publish_time);
    raw(h.buf.data(), h.buf.size(), true);
    raw(a, na, true);
    raw(b, nb, true);
    if (message_count_ == 0 || log_time < t_start_) t_start_ = log_time;
    if (message_count_ == 0 || log_time > t_end_) t_end_ = log_time;
    ++message_count_;
    ++channel_counts_[channel_id];
    return !failed_;
}

bool McapWriter::add_attachment(const std::string& name, const std::string& media_type, uint64_t log_time,
                                uint64_t create_time, const std::string& data) {
    if (!f_) return false;
    if (static_cast<uint64_t>(data.size()) > UINT32_MAX) return false;  // CO-22
    ByteBuilder b;
    b.u64(log_time);
    b.u64(create_time);
    b.str(name);
    b.str(media_type);
    if (b.failed) return false;  // CO-22: fail before copying data / computing CRC
    b.u64(static_cast<uint64_t>(data.size()));
    b.bytes(data.data(), data.size());
    b.u32(crc32_update(0, b.buf.data(), b.buf.size()));
    const uint64_t offset = pos_;
    record(kAttachment, b.buf, true);
    attachments_.push_back({offset, pos_ - offset, log_time, create_time, data.size(), name, media_type});
    return !failed_;
}

bool McapWriter::add_metadata(const std::string& name, const std::map<std::string, std::string>& metadata) {
    if (!f_) return false;
    ByteBuilder b;
    b.str(name);
    b.str_map(metadata);
    if (b.failed) return false;  // CO-22
    const uint64_t offset = pos_;
    record(kMetadata, b.buf, true);
    metadata_.push_back({offset, pos_ - offset, name});
    return !failed_;
}

bool McapWriter::close() {
    if (!f_) return false;
    {
        ByteBuilder b;
        b.u32(data_crc_);
        record(kDataEnd, b.buf, false);
    }
    const uint64_t summary_start = pos_;
    uint32_t summary_crc = 0;
    // Records of the summary section go through this lambda so the summary CRC covers them.
    auto summary_record = [&](uint8_t op, const std::vector<uint8_t>& content) {
        ByteBuilder h;
        h.u8(op);
        h.u64(static_cast<uint64_t>(content.size()));
        summary_crc = crc32_update(summary_crc, h.buf.data(), h.buf.size());
        summary_crc = crc32_update(summary_crc, content.data(), content.size());
        record(op, content, false);
    };
    struct Group { uint8_t op; uint64_t start, length; };
    std::vector<Group> groups;
    auto begin_group = [&](uint8_t op) { groups.push_back({op, pos_, 0}); };
    auto end_group = [&]() { groups.back().length = pos_ - groups.back().start; };

    if (!schemas_.empty()) {
        begin_group(kSchema);
        for (const auto& s : schemas_) {
            ByteBuilder b;
            b.u16(s.id);
            b.str(s.name);
            b.str(s.encoding);
            b.str(s.data);
            summary_record(kSchema, b.buf);
        }
        end_group();
    }
    if (!channels_.empty()) {
        begin_group(kChannel);
        for (const auto& c : channels_) {
            ByteBuilder b;
            b.u16(c.id);
            b.u16(c.schema_id);
            b.str(c.topic);
            b.str(c.encoding);
            b.str_map(c.meta);
            summary_record(kChannel, b.buf);
        }
        end_group();
    }
    {
        begin_group(kStatistics);
        ByteBuilder b;
        b.u64(message_count_);
        b.u16(static_cast<uint16_t>(schemas_.size()));
        b.u32(static_cast<uint32_t>(channels_.size()));
        b.u32(static_cast<uint32_t>(attachments_.size()));
        b.u32(static_cast<uint32_t>(metadata_.size()));
        b.u32(0);  // chunk_count: this writer does not chunk
        b.u64(t_start_);
        b.u64(t_end_);
        ByteBuilder counts;
        for (const auto& kv : channel_counts_) {
            counts.u16(kv.first);
            counts.u64(kv.second);
        }
        b.u32(static_cast<uint32_t>(counts.buf.size()));
        b.bytes(counts.buf.data(), counts.buf.size());
        summary_record(kStatistics, b.buf);
        end_group();
    }
    if (!attachments_.empty()) {
        begin_group(kAttachmentIndex);
        for (const auto& a : attachments_) {
            ByteBuilder b;
            b.u64(a.offset);
            b.u64(a.length);
            b.u64(a.log_time);
            b.u64(a.create_time);
            b.u64(a.data_size);
            b.str(a.name);
            b.str(a.media_type);
            summary_record(kAttachmentIndex, b.buf);
        }
        end_group();
    }
    if (!metadata_.empty()) {
        begin_group(kMetadataIndex);
        for (const auto& m : metadata_) {
            ByteBuilder b;
            b.u64(m.offset);
            b.u64(m.length);
            b.str(m.name);
            summary_record(kMetadataIndex, b.buf);
        }
        end_group();
    }
    const uint64_t summary_offset_start = pos_;
    for (const auto& g : groups) {
        ByteBuilder b;
        b.u8(g.op);
        b.u64(g.start);
        b.u64(g.length);
        summary_record(kSummaryOffset, b.buf);
    }
    ByteBuilder foot;
    foot.u8(kFooter);
    foot.u64(8 + 8 + 4);
    foot.u64(summary_start);
    foot.u64(summary_offset_start);
    summary_crc = crc32_update(summary_crc, foot.buf.data(), foot.buf.size());
    foot.u32(summary_crc);
    raw(foot.buf.data(), foot.buf.size(), false);
    raw(kMagic, sizeof kMagic, false);
    // Issue #24: always fclose(f_) even when failed_ is already true (&& would short-circuit and leak the FD).
    const bool closed = std::fclose(f_) == 0;
    f_ = nullptr;
    return !failed_ && closed;
}

}  // namespace holoscan_core
