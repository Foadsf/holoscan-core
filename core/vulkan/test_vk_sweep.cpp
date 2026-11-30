// SPDX-License-Identifier: Apache-2.0
// Parity of the Vulkan plane sweep + SGM (VkSweep) against holoscan_core::plane_sweep_sgm on synthetic rolling-
// shutter views of a slanted plane, over several sizes and label counts (odd counts exercise the packed halves).
// Exit codes: 0 pass, 1 parity failure, 77 no Vulkan device (ctest SKIP_RETURN_CODE).
// --inject-error scales the CPU oracle by 3 %; the run must then fail (negative control).
// --selftest prints the JSON the Android app consumes for the default size.
#include <cstdio>
#include <cstring>
#include <string>

#include "vk_sweep.hpp"

int main(int argc, char** argv) {
  bool inject = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--inject-error") == 0) inject = true;
    if (std::strcmp(argv[i], "--selftest") == 0) {
      std::string json;
      const bool ok = holoscan_core::vk_sweep_selftest(&json);
      std::printf("%s\n", json.c_str());
      return ok ? 0 : 1;
    }
  }
  struct Case { int w, h, d; };
  const Case cases[] = {{160, 120, 64}, {157, 113, 63}, {320, 240, 96}, {96, 200, 33}, {640, 480, 128}};
  int failed = 0;
  for (const Case& c : cases) {
    std::string json;
    const bool ok = holoscan_core::vk_sweep_selftest(&json, c.w, c.h, c.d, inject);
    std::printf("%s %dx%dx%d %s\n", ok ? "ok  " : "FAIL", c.w, c.h, c.d, json.c_str());
    if (json.find("\"available\":false") != std::string::npos) {
      std::printf("SKIP: no usable Vulkan device\n");
      return 77;
    }
    failed += !ok;
  }
  std::printf("%s: %d of %zu cases failed\n", failed ? "FAIL" : "PASS", failed, sizeof cases / sizeof cases[0]);
  return failed ? 1 : 0;
}
