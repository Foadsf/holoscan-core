// SPDX-License-Identifier: Apache-2.0
// Vulkan 1.0 compute implementation of holoscan_core::census5x5, bit-exact with the CPU oracle.
// The Vulkan loader is opened at run time (dlopen/LoadLibrary); nothing here links libvulkan, so a
// missing or broken driver yields nullptr / "available":false instead of a crash. No exceptions
// cross this API.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace holoscan_core {

class VkCensus {
 public:
  // Returns nullptr when Vulkan or a compute device is unavailable; *err (optional) says why.
  static std::unique_ptr<VkCensus> create(std::string* err);
  ~VkCensus();
  VkCensus(const VkCensus&) = delete;
  VkCensus& operator=(const VkCensus&) = delete;

  // Same contract as census5x5(): out has w*h entries (no padding); pixels within 2 px of the
  // border are 0. w,h >= 1 and stride >= w. Returns false (and sets *err) on any Vulkan failure.
  // Not thread-safe: use one instance per thread.
  bool run(const uint8_t* img, int w, int h, int stride, uint32_t* out, std::string* err);

  std::string device_name() const;
  std::string api_version() const;  // device API version, "major.minor.patch"

 private:
  struct Impl;
  explicit VkCensus(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Runs a deterministic random 64x48 and an odd-size (51x37, stride 59) parity check against
// holoscan_core::census5x5 and writes compact JSON:
// {"available":bool,"device":"...","api_version":"x.y.z","parity":"pass"|"fail"|"skipped",
//  "mismatches":N,"error":null|"..."}. Returns true iff parity passed. Never throws or crashes.
bool vk_census_selftest(std::string* json_out);

}  // namespace holoscan_core
