// SPDX-License-Identifier: Apache-2.0
// Parity of the Vulkan plane sweep + SGM (VkSweep) against holoscan_core::plane_sweep_sgm on synthetic rolling-
// shutter views of a slanted plane, over several sizes and label counts (odd counts exercise the packed halves). Each
// case also sweeps again with the census codes handed in (RowPoseView::census) and requires the same depth map.
// Exit codes: 0 pass, 1 parity failure, 77 no Vulkan device (ctest SKIP_RETURN_CODE).
// --inject-error scales the CPU oracle by 3 %; the run must then fail (negative control).
// --selftest prints the JSON the Android app consumes for the default size.
// --auto-policy checks the "auto" backend choice (vk_sweep_auto_ok) without a device; with --inject-error it must fail.
#include <cstdio>
#include <cstring>
#include <string>

#include "vk_sweep.hpp"

// vk_sweep_auto_ok (the app's "auto" backend choice) on fixed self-test results; needs no Vulkan device.
// flip_software expects the software device to be accepted, so the run must fail (negative control).
static int auto_policy(bool flip_software) {
  using holoscan_core::VkSweepSelftest;
  struct Case { const char* name; VkSweepSelftest s; bool want; };
  auto mk = [](bool parity, const char* type, double cpu, double gpu) {
    VkSweepSelftest s;
    s.parity = parity;
    s.device_type = type;
    s.cpu_ms = cpu;
    s.gpu_wall_ms = gpu;
    return s;
  };
  const Case cases[] = {
      // API 29 CI emulator: parity passes on SwiftShader at 100 x the CPU's time
      {"swiftshader (cpu type, 100 x slower)", mk(true, "cpu", 71.9, 7331.3), flip_software},
      {"software device that happens to be fast", mk(true, "cpu", 70.0, 20.0), flip_software},
      {"slow device reported as a virtual GPU", mk(true, "virtual", 210.7, 5506.5), false},
      {"slow device of unknown type", mk(true, "other", 45.7, 4695.5), false},
      {"parity failed on a fast GPU", mk(false, "integrated", 75.0, 20.0), false},
      {"no device", VkSweepSelftest{}, false},
      // must still be taken: a real GPU on parity alone (the phone's behaviour before this rule), and a virtual
      // GPU that is not far slower than the CPU
      {"integrated GPU, faster", mk(true, "integrated", 75.0, 20.0), true},
      {"integrated GPU, slower on the small self-test", mk(true, "integrated", 75.0, 1500.0), true},
      {"discrete GPU", mk(true, "discrete", 40.0, 4.0), true},
      {"virtual GPU, 3 x slower on the small self-test", mk(true, "virtual", 75.0, 225.0), true},
  };
  int failed = 0;
  for (const Case& c : cases) {
    std::string why;
    const bool got = holoscan_core::vk_sweep_auto_ok(c.s, &why);
    const bool ok = got == c.want && got == why.empty();
    std::printf("%s auto=%d (%s) %s\n", ok ? "ok  " : "FAIL", got, why.empty() ? "use the GPU" : why.c_str(), c.name);
    failed += !ok;
  }
  std::printf("%s: %d of %zu auto-policy cases failed\n", failed ? "FAIL" : "PASS", failed,
              sizeof cases / sizeof cases[0]);
  return failed ? 1 : 0;
}

int main(int argc, char** argv) {
  bool inject = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--inject-error") == 0) inject = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--auto-policy") == 0) return auto_policy(inject);
    if (std::strcmp(argv[i], "--selftest") == 0) {
      std::string json;
      const bool ok = holoscan_core::vk_sweep_selftest(&json);
      std::printf("%s\n", json.c_str());
      return ok ? 0 : 1;
    }
  }
  struct Case { int w, h, d; };
  const Case cases[] = {{160, 120, 64}, {157, 113, 63}, {320, 240, 96}, {96, 200, 33}, {640, 480, 128}};
  int failed = 0, run = 0;
  for (const Case& c : cases) {
    // all sources, then the narrower source of its own size and focal length alone (a tele view); both also check
    // that handing in the census codes leaves the depth map unchanged
    for (const bool narrow : {false, true}) {
      std::string json;
      const bool ok = holoscan_core::vk_sweep_selftest(&json, c.w, c.h, c.d, inject, nullptr, true, narrow);
      std::printf("%s %dx%dx%d%s %s\n", ok ? "ok  " : "FAIL", c.w, c.h, c.d, narrow ? " narrow-only" : "", json.c_str());
      if (json.find("\"available\":false") != std::string::npos) {
        std::printf("SKIP: no usable Vulkan device\n");
        return 77;
      }
      failed += !ok;
      ++run;
    }
  }
  std::printf("%s: %d of %d cases failed\n", failed ? "FAIL" : "PASS", failed, run);
  return failed ? 1 : 0;
}
