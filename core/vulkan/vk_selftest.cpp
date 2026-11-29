// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <string>
#include <vector>

#include "holoscan_core/dense.hpp"
#include "vk_census.hpp"

namespace holoscan_core {
namespace {

std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += static_cast<char>(c); }
    else if (c < 0x20) { o += ' '; }
    else o += static_cast<char>(c);
  }
  return o + "\"";
}

// Compares GPU and CPU output for one deterministic random image; returns the mismatch count, or
// -1 when the GPU run itself failed.
long check_case(VkCensus& vk, int w, int h, int stride, uint32_t seed, std::string* err) {
  std::vector<uint8_t> img(static_cast<size_t>(stride) * h);
  uint32_t s = seed * 2654435761u + 1u;
  for (auto& b : img) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    b = static_cast<uint8_t>(s >> 11);
  }
  std::vector<uint32_t> cpu(static_cast<size_t>(w) * h), gpu(cpu.size(), 0xdeadbeefu);
  census5x5(img.data(), w, h, stride, cpu.data());
  if (!vk.run(img.data(), w, h, stride, gpu.data(), err)) return -1;
  long bad = 0;
  for (size_t i = 0; i < cpu.size(); ++i) bad += cpu[i] != gpu[i];
  return bad;
}

std::string make_json(bool avail, const std::string& dev, const std::string& api, const char* parity,
                      long mism, const std::string& err) {
  return std::string("{\"available\":") + (avail ? "true" : "false") + ",\"device\":" + json_str(dev) +
         ",\"api_version\":" + json_str(api) + ",\"parity\":\"" + parity +
         "\",\"mismatches\":" + std::to_string(mism) + ",\"error\":" + (err.empty() ? "null" : json_str(err)) + "}";
}

bool selftest_impl(std::string* json_out) {
  std::string err;
  std::unique_ptr<VkCensus> vk = VkCensus::create(&err);
  if (!vk) {
    if (json_out) *json_out = make_json(false, "", "", "skipped", 0, err.empty() ? "Vulkan unavailable" : err);
    return false;
  }
  long total = 0;
  const int cases[2][3] = {{64, 48, 64}, {51, 37, 59}};
  for (int i = 0; i < 2; ++i) {
    long m = check_case(*vk, cases[i][0], cases[i][1], cases[i][2], 100u + i, &err);
    if (m < 0) {
      if (json_out) *json_out = make_json(true, vk->device_name(), vk->api_version(), "fail", total, err);
      return false;
    }
    total += m;
  }
  if (json_out) *json_out = make_json(true, vk->device_name(), vk->api_version(), total ? "fail" : "pass", total, "");
  return total == 0;
}

}  // namespace

bool vk_census_selftest(std::string* json_out) {
  try {
    return selftest_impl(json_out);
  } catch (...) {
    if (json_out) *json_out = make_json(false, "", "", "skipped", 0, "exception in Vulkan self-test");
    return false;
  }
}

}  // namespace holoscan_core
