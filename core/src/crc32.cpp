// SPDX-License-Identifier: Apache-2.0
#include "holoscan_core/crc32.hpp"

#include <array>
#include <cstring>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

namespace holoscan_core {
namespace {

// Slicing-by-8 tables: t[0] is the byte-wise table, t[k][i] the CRC of byte i followed by k zero bytes.
using Tables = std::array<std::array<uint32_t, 256>, 8>;

Tables make_tables() {
    Tables t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i)
        for (int k = 1; k < 8; ++k) t[k][i] = t[0][t[k - 1][i] & 0xFFu] ^ (t[k - 1][i] >> 8);
    return t;
}

// Same CRC (zlib's), eight bytes per step: 4-6x the byte-wise loop.
uint32_t crc32_sliced(uint32_t c, const uint8_t* p, size_t n) {
    static const Tables t = make_tables();
    for (; n >= 8; n -= 8, p += 8) {
        const uint32_t lo = c ^ (p[0] | p[1] << 8 | p[2] << 16 | static_cast<uint32_t>(p[3]) << 24);
        const uint32_t hi = p[4] | p[5] << 8 | p[6] << 16 | static_cast<uint32_t>(p[7]) << 24;
        c = t[7][lo & 0xFF] ^ t[6][(lo >> 8) & 0xFF] ^ t[5][(lo >> 16) & 0xFF] ^ t[4][lo >> 24] ^
            t[3][hi & 0xFF] ^ t[2][(hi >> 8) & 0xFF] ^ t[1][(hi >> 16) & 0xFF] ^ t[0][hi >> 24];
    }
    for (; n; --n, ++p) c = t[0][(c ^ *p) & 0xFFu] ^ (c >> 8);
    return c;
}

#if defined(__aarch64__) && defined(__linux__) && (defined(__clang__) || defined(__GNUC__))
// ARMv8 CRC32 instructions compute this same polynomial (0xEDB88320, reflected): about 1 byte per cycle versus
// 4-5 for the tables. Optional in ARMv8.0, so only taken when the kernel reports them (HWCAP_CRC32).
#define HOLOSCAN_CORE_CRC_HW 1
__attribute__((target("crc"))) uint32_t crc32_arm(uint32_t c, const uint8_t* p, size_t n) {
    for (; n && (reinterpret_cast<uintptr_t>(p) & 7u); --n, ++p) c = __builtin_arm_crc32b(c, *p);
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = __builtin_arm_crc32d(c, v);
    }
    for (; n; --n, ++p) c = __builtin_arm_crc32b(c, *p);
    return c;
}

bool have_arm_crc() {
    static const bool on = (getauxval(AT_HWCAP) & (1u << 7)) != 0;  // HWCAP_CRC32
    return on;
}
#endif

}  // namespace

uint32_t crc32_update(uint32_t crc, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = crc ^ 0xFFFFFFFFu;
#if defined(HOLOSCAN_CORE_CRC_HW)
    if (have_arm_crc()) return crc32_arm(c, p, n) ^ 0xFFFFFFFFu;
#endif
    return crc32_sliced(c, p, n) ^ 0xFFFFFFFFu;
}

}  // namespace holoscan_core
