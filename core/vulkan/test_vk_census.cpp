// SPDX-License-Identifier: Apache-2.0
// Bit-exact parity of the Vulkan Census 5x5 against holoscan_core::census5x5 over many shapes.
// Exit codes: 0 pass, 1 mismatch or Vulkan failure, 77 no Vulkan device (ctest SKIP_RETURN_CODE).
// --inject-error flips one oracle bit; the run must then report a mismatch (negative control).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "holoscan_core/dense.hpp"
#include "vk_census.hpp"

namespace {

struct Shape { int w, h, stride; };

void fill(std::vector<uint8_t>& img, uint32_t seed, int mode) {
  uint32_t s = seed * 2246822519u + 7u;
  for (size_t i = 0; i < img.size(); ++i) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    uint8_t v = static_cast<uint8_t>(s >> 9);
    if (mode == 1) v = static_cast<uint8_t>(128 + (v & 3));  // many equal neighbours: tests strict '<'
    if (mode == 2) v = (v & 1) ? 255 : 0;                    // extremes
    img[i] = v;
  }
}

// Returns mismatch count (>=0) or -1 on a Vulkan failure.
long run_shape(holoscan_core::VkCensus& vk, const Shape& sh, uint32_t seed, int mode, bool inject) {
  std::vector<uint8_t> img(static_cast<size_t>(sh.stride) * sh.h);
  fill(img, seed, mode);
  const size_t n = static_cast<size_t>(sh.w) * sh.h;
  std::vector<uint32_t> cpu(n), gpu(n, 0xdeadbeefu);
  holoscan_core::census5x5(img.data(), sh.w, sh.h, sh.stride, cpu.data());
  if (inject) cpu[n / 2] ^= 1u;
  std::string err;
  if (!vk.run(img.data(), sh.w, sh.h, sh.stride, gpu.data(), &err)) {
    std::printf("FAIL %dx%d stride %d: %s\n", sh.w, sh.h, sh.stride, err.c_str());
    return -1;
  }
  long bad = 0;
  for (size_t i = 0; i < n; ++i) {
    if (cpu[i] != gpu[i]) {
      if (bad < 3) std::printf("  mismatch at %zu: cpu=%06x gpu=%06x\n", i, cpu[i], gpu[i]);
      ++bad;
    }
  }
  std::printf("%s %dx%d stride %d mode %d: %ld mismatches\n", bad ? "FAIL" : "ok  ", sh.w, sh.h, sh.stride,
              mode, bad);
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  bool inject = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--inject-error") == 0) inject = true;
    if (std::strcmp(argv[i], "--selftest") == 0) {  // prints the JSON the Android app consumes
      std::string json;
      const bool ok = holoscan_core::vk_census_selftest(&json);
      std::printf("%s\n", json.c_str());
      return ok ? 0 : 77;
    }
  }
  std::string err;
  std::unique_ptr<holoscan_core::VkCensus> vk = holoscan_core::VkCensus::create(&err);
  if (!vk) {
    std::printf("SKIP: no usable Vulkan device: %s\n", err.c_str());
    return 77;
  }
  std::printf("device: %s (Vulkan %s)\n", vk->device_name().c_str(), vk->api_version().c_str());
  const Shape shapes[] = {{64, 48, 64}, {64, 48, 80}, {51, 37, 51}, {51, 37, 59}, {17, 13, 17},
                          {5, 5, 5},    {5, 5, 9},    {4, 9, 4},    {9, 4, 12},   {1, 1, 1},
                          {3, 3, 7},    {1, 40, 1},   {40, 1, 41},  {2, 2, 2},    {7, 5, 7},
                          {5, 7, 6},    {33, 33, 33}, {255, 129, 261}, {640, 480, 640}, {321, 241, 333}};
  long total = 0;
  uint32_t seed = 1;
  for (const Shape& sh : shapes) {
    for (int mode = 0; mode < 3; ++mode) {
      long m = run_shape(*vk, sh, seed++, mode, inject && sh.w == 64 && sh.stride == 64 && mode == 0);
      if (m < 0) return 1;
      total += m;
    }
  }
  std::printf("%s: %ld total mismatches\n", total ? "FAIL" : "PASS", total);
  return total ? 1 : 0;
}
