// SPDX-License-Identifier: Apache-2.0
// Vulkan 1.0 compute plane sweep + SGM: the GPU form of holoscan_core::plane_sweep_sgm (core/src/sgm.cpp).
// Cost volume (rolling-shutter warp + census Hamming), 8-path aggregation and winner-take-all all run on the GPU;
// only the census codes and row poses go up and only the depth map comes back. fp32 on the GPU (mobile GPUs have
// no fp64), so a few labels differ from the CPU where costs tie or a row search lands on the neighbouring row.
// The loader is opened at run time; a missing driver yields nullptr. No exceptions cross this API.
#pragma once

#include <memory>
#include <string>

#include "holoscan_core/dense.hpp"

namespace holoscan_core {

class VkSweep {
 public:
  static std::unique_ptr<VkSweep> create(std::string* err);
  ~VkSweep();
  VkSweep(const VkSweep&) = delete;
  VkSweep& operator=(const VkSweep&) = delete;

  // plane_sweep_sgm() contract. Returns the valid-pixel count, or -1 with *err when this sweep cannot run here
  // (Vulkan failure; volume larger than one storage buffer; num_depths > 256; more than 8 sources; sources whose
  // size or intrinsics differ from the reference). The caller then runs the CPU version. Not thread-safe.
  int run(const RowPoseView& ref, const RowPoseView* sources, int num_sources, const SweepParams& p,
          float* depth_out, std::string* err);

  std::string device_name() const;
  double last_gpu_ms() const;   // submit to fence of the last successful run
  double last_host_ms() const;  // census + pose packing + readback of the last successful run

 private:
  struct Impl;
  explicit VkSweep(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// CPU vs GPU on a synthetic slanted plane seen by three rolling-shutter views. Writes compact JSON:
// {"available":bool,"device":"...","parity":"pass"|"fail"|"skipped","cpu_valid":N,"gpu_valid":N,
//  "agree":f,"cpu_ms":f,"gpu_ms":f,"error":null|"..."}; agree = share of CPU-valid pixels the GPU also keeps
// within 1 % depth. Parity passes at agree >= 0.97 and |gpu_valid - cpu_valid| <= 3 % of cpu_valid.
// inject_error scales the CPU oracle by 1.03 so that parity must fail (negative control).
bool vk_sweep_selftest(std::string* json_out, int width = 160, int height = 120, int num_depths = 64,
                       bool inject_error = false);

}  // namespace holoscan_core
