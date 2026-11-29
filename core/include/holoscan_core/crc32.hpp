// holoscan-core: CRC-32 (IEEE 802.3, zlib-compatible).
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

namespace holoscan_core {

// Continues a running CRC exactly like zlib.crc32(data, crc): crc32_update(0, p, n) == zlib.crc32(p).
uint32_t crc32_update(uint32_t crc, const void* data, size_t n);

}  // namespace holoscan_core
