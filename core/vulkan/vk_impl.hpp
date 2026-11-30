// SPDX-License-Identifier: Apache-2.0
// Private implementation state shared by vk_census.cpp, vk_run.cpp and vk_sweep.cpp.
#pragma once

#include <string>

#include "vk_census.hpp"
#include "vk_dynlib.hpp"
#include "vk_fns.hpp"

namespace holoscan_core {

struct Buf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
};

struct PushConsts {
  int32_t width, height, stride;
};

bool vk_fail(std::string* err, const std::string& msg, VkResult r = VK_SUCCESS);

// Loader, instance, one compute-capable device (discrete > integrated > virtual > other > CPU) and its queue.
struct VkBase {
  VkDynLib lib;
  PFN_vkGetInstanceProcAddr gipa = nullptr;
  VkFns f;
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties memprops{};
  uint32_t qfam = 0;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;

  bool init_device(std::string* err) {
    return load_loader(err) && make_instance(err) && pick_device(err) && make_device(err);
  }
  bool load_loader(std::string* err);
  bool make_instance(std::string* err);
  bool pick_device(std::string* err);
  bool make_device(std::string* err);
  void destroy_device();  // the device and the instance; derived objects must be gone
};

struct VkCensus::Impl : VkBase {
  VkShaderModule shader = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkPipeline pipe = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkCommandPool cpool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;

  ~Impl() { destroy(); }
  // vk_census.cpp: setup and teardown
  bool init(std::string* err);
  bool make_pipeline(std::string* err);
  bool make_pool(std::string* err);
  void destroy();
  // vk_run.cpp: per-call work
  bool make_buf(VkDeviceSize size, Buf* b, std::string* err);
  void free_buf(Buf* b);
  bool upload(const uint8_t* img, int w, int h, int stride, uint64_t in_bytes, const Buf& in, std::string* err);
  void bind_buffers(const Buf& in, const Buf& out);
  bool record(int w, int h, int stride, std::string* err);
  bool submit_wait(std::string* err);
  bool download(const Buf& ob, uint64_t out_bytes, uint32_t* out, std::string* err);
  bool run(const uint8_t* img, int w, int h, int stride, uint32_t* out, std::string* err);
};

}  // namespace holoscan_core
