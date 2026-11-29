// SPDX-License-Identifier: Apache-2.0
#include <cstring>

#include "holoscan_core/dense.hpp"

namespace holoscan_core {

void census5x5(const uint8_t* img, int w, int h, int stride, uint32_t* out) {
    std::memset(out, 0, sizeof(uint32_t) * static_cast<size_t>(w) * static_cast<size_t>(h));
    for (int y = 2; y < h - 2; ++y) {
        for (int x = 2; x < w - 2; ++x) {
            const uint8_t c = img[y * stride + x];
            uint32_t bits = 0;
            int k = 0;
            for (int dy = -2; dy <= 2; ++dy) {
                const uint8_t* row = img + (y + dy) * stride + x;
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (row[dx] < c) bits |= (1u << k);
                    ++k;
                }
            }
            out[y * w + x] = bits;
        }
    }
}

}  // namespace holoscan_core
