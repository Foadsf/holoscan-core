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

  // plane_sweep_sgm() contract, including sources whose size and intrinsics differ from the reference (a tele view).
  // Returns the valid-pixel count, or -1 with *err when this sweep cannot run here (Vulkan failure; volume larger
  // than one storage buffer; num_depths > 256; more than 8 sources). The caller then runs the CPU version. Not
  // thread-safe.
  int run(const RowPoseView& ref, const RowPoseView* sources, int num_sources, const SweepParams& p,
          float* depth_out, std::string* err);

  std::string device_name() const;
  // "discrete", "integrated", "virtual", "cpu" (a software rasteriser: SwiftShader, lavapipe) or "other".
  std::string device_type() const;
  double last_gpu_ms() const;   // submit to fence of the last successful run
  double last_host_ms() const;  // census + pose packing + readback of the last successful run

 private:
  struct Impl;
  explicit VkSweep(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// What the "auto" backend choice needs from one self-test run.
struct VkSweepSelftest {
  bool parity = false;
  std::string device_type;  // VkSweep::device_type(); empty without a device
  double cpu_ms = 0, gpu_wall_ms = 0;
};

// "auto" refuses a virtual or unclassified device whose self-test sweep took more than this many times the CPU's.
// SwiftShader measured 26 to 105 x on the CI emulators; a GPU worth using is below 1 x at scan size.
constexpr double kVkSweepAutoMaxSlowdown = 10.0;

// Should "auto" take the GPU sweep? Parity must have passed. Then by device type: an integrated or discrete GPU is
// taken (as before this rule existed: a phone's GPU is not second-guessed by a 160x120 timing); a software
// rasteriser (VK_PHYSICAL_DEVICE_TYPE_CPU: SwiftShader, lavapipe) is refused; a virtual or other device, which may
// be a software rasteriser behind an emulator's pass-through, is refused when the measured sweep was more than
// kVkSweepAutoMaxSlowdown x slower than the CPU. *why (optional) names the reason for a refusal and is empty
// otherwise. Pure: no Vulkan call.
bool vk_sweep_auto_ok(const VkSweepSelftest& s, std::string* why = nullptr);

// CPU vs GPU on a synthetic slanted plane seen by four rolling-shutter views: the reference, two sources like it and
// a narrower source of another size (3/5) and focal length (1.3 x), tele-like. narrow_only sweeps against that source
// alone, so a GPU that ignored a source's own size or intrinsics fails parity. Writes compact JSON:
// {"available":bool,"device":"...","device_type":"...","parity":"pass"|"fail"|"skipped","cpu_valid":N,
//  "gpu_valid":N,"agree":f,"cpu_ms":f,"gpu_ms":f,"gpu_wall_ms":f,"auto":bool,"auto_reason":null|"...",
//  "error":null|"..."}; agree = share of CPU-valid pixels the GPU also keeps within 1 % depth. Parity passes at
// agree >= 0.97 and |gpu_valid - cpu_valid| <= 3 % of cpu_valid, and, with check_census_handover, a second GPU
// sweep with the census codes handed in (RowPoseView::census) returns the same depth map bit for bit; "auto" is
// vk_sweep_auto_ok() of this run.
// inject_error scales the CPU oracle by 1.03 so that parity must fail (negative control). Returns the parity;
// *result (optional) receives what vk_sweep_auto_ok() needs.
bool vk_sweep_selftest(std::string* json_out, int width = 160, int height = 120, int num_depths = 64,
                       bool inject_error = false, VkSweepSelftest* result = nullptr,
                       bool check_census_handover = false, bool narrow_only = false);

}  // namespace holoscan_core
