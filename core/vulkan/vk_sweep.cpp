// SPDX-License-Identifier: Apache-2.0
#include "vk_sweep.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include "sgm_path_spv.h"
#include "sgm_select_spv.h"
#include "sweep_cost_spv.h"
#include "vk_impl.hpp"

namespace holoscan_core {
namespace {

// Mirrors the push_constant block in sweep_common.glsl.
struct SweepPC {
  int32_t w, h, D, D2, ns, dx, dy, min_valid;
  float fx, fy, cx, cy, inv_a, inv_b;
  int32_t p1, p2;
  float uniqueness;
  int32_t tab;  // word offset of the view table in the census buffer
};
static_assert(sizeof(SweepPC) == 18 * 4, "push constant layout");
constexpr int kViewWords = 8;  // sweep_common.glsl kViewWords

struct GBuf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* map = nullptr;
};

enum { kCensus = 0, kPoses, kCostValid, kSum, kDepth, kNumBufs };
constexpr int kMaxSources = 8;  // sweep_cost.comp kMaxSources
constexpr int kMaxDepths = 256;  // sgm_path.comp shared Lp[256]

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

struct VkSweep::Impl : VkBase {
  VkShaderModule sh[3]{};
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkPipeline pipe[3]{};
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkCommandPool cpool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  GBuf b[kNumBufs];
  bool bound = false;
  double gpu_ms = 0, host_ms = 0;

  ~Impl() { destroy(); }

  uint32_t pick_type(uint32_t bits, VkMemoryPropertyFlags need, VkMemoryPropertyFlags prefer) const {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < memprops.memoryTypeCount; ++i) {
      if (!(bits & (1u << i))) continue;
      const VkMemoryPropertyFlags fl = memprops.memoryTypes[i].propertyFlags;
      if ((fl & need) != need) continue;
      if ((fl & prefer) == prefer) return i;
      if (fallback == UINT32_MAX) fallback = i;
    }
    return fallback;
  }

  bool init(std::string* err) {
    if (!init_device(err)) return false;
    const uint32_t* code[3] = {holoscan_core_vk_spv::kSweepCost, holoscan_core_vk_spv::kSgmPath,
                               holoscan_core_vk_spv::kSgmSelect};
    const size_t words[3] = {holoscan_core_vk_spv::kSweepCostWords, holoscan_core_vk_spv::kSgmPathWords,
                             holoscan_core_vk_spv::kSgmSelectWords};
    for (int i = 0; i < 3; ++i) {
      VkShaderModuleCreateInfo si{};
      si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      si.codeSize = words[i] * sizeof(uint32_t);
      si.pCode = code[i];
      VkResult r = f.vkCreateShaderModule(dev, &si, nullptr, &sh[i]);
      if (r != VK_SUCCESS) return vk_fail(err, "vkCreateShaderModule failed", r);
    }
    VkDescriptorSetLayoutBinding bd[kNumBufs]{};
    for (uint32_t i = 0; i < kNumBufs; ++i) {
      bd[i].binding = i;
      bd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bd[i].descriptorCount = 1;
      bd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{};
    li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    li.bindingCount = kNumBufs;
    li.pBindings = bd;
    VkResult r = f.vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl);
    if (r != VK_SUCCESS) return vk_fail(err, "vkCreateDescriptorSetLayout failed", r);
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SweepPC)};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pr;
    r = f.vkCreatePipelineLayout(dev, &pli, nullptr, &pl);
    if (r != VK_SUCCESS) return vk_fail(err, "vkCreatePipelineLayout failed", r);
    for (int i = 0; i < 3; ++i) {
      VkComputePipelineCreateInfo pi{};
      pi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
      pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
      pi.stage.module = sh[i];
      pi.stage.pName = "main";
      pi.layout = pl;
      r = f.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe[i]);
      if (r != VK_SUCCESS) return vk_fail(err, "vkCreateComputePipelines failed", r);
    }
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kNumBufs};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    r = f.vkCreateDescriptorPool(dev, &dpi, nullptr, &pool);
    if (r != VK_SUCCESS) return vk_fail(err, "vkCreateDescriptorPool failed", r);
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    r = f.vkAllocateDescriptorSets(dev, &ai, &set);
    if (r != VK_SUCCESS) return vk_fail(err, "vkAllocateDescriptorSets failed", r);
    VkCommandPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    ci.queueFamilyIndex = qfam;
    r = f.vkCreateCommandPool(dev, &ci, nullptr, &cpool);
    if (r != VK_SUCCESS) return vk_fail(err, "vkCreateCommandPool failed", r);
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = cpool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    r = f.vkAllocateCommandBuffers(dev, &cai, &cmd);
    if (r != VK_SUCCESS) return vk_fail(err, "vkAllocateCommandBuffers failed", r);
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    r = f.vkCreateFence(dev, &fi, nullptr, &fence);
    return r == VK_SUCCESS || vk_fail(err, "vkCreateFence failed", r);
  }

  void free_buf(GBuf* g) {
    if (g->map) f.vkUnmapMemory(dev, g->mem);
    if (g->buf) f.vkDestroyBuffer(dev, g->buf, nullptr);
    if (g->mem) f.vkFreeMemory(dev, g->mem, nullptr);
    *g = GBuf();
  }

  // host: mapped persistently (host-visible + coherent, device-local preferred); else device-local preferred.
  bool ensure(int i, VkDeviceSize size, bool host, std::string* err) {
    GBuf& g = b[i];
    if (g.buf && g.size >= size) return true;
    free_buf(&g);
    bound = false;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = f.vkCreateBuffer(dev, &bi, nullptr, &g.buf);
    if (r != VK_SUCCESS) return vk_fail(err, "vkCreateBuffer failed", r);
    VkMemoryRequirements mr;
    f.vkGetBufferMemoryRequirements(dev, g.buf, &mr);
    const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const uint32_t type = host ? pick_type(mr.memoryTypeBits, hv, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                               : pick_type(mr.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) return vk_fail(err, "no suitable Vulkan memory type");
    VkMemoryAllocateInfo mi{};
    mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mi.allocationSize = mr.size;
    mi.memoryTypeIndex = type;
    r = f.vkAllocateMemory(dev, &mi, nullptr, &g.mem);
    if (r != VK_SUCCESS) return vk_fail(err, "vkAllocateMemory failed (" + std::to_string(size >> 20) + " MB)", r);
    r = f.vkBindBufferMemory(dev, g.buf, g.mem, 0);
    if (r != VK_SUCCESS) return vk_fail(err, "vkBindBufferMemory failed", r);
    if (host) {
      r = f.vkMapMemory(dev, g.mem, 0, VK_WHOLE_SIZE, 0, &g.map);
      if (r != VK_SUCCESS || !g.map) return vk_fail(err, "vkMapMemory failed", r);
    }
    g.size = size;
    return true;
  }

  void bind_all() {
    VkDescriptorBufferInfo bi[kNumBufs];
    VkWriteDescriptorSet wr[kNumBufs]{};
    for (uint32_t i = 0; i < kNumBufs; ++i) {
      bi[i] = {b[i].buf, 0, VK_WHOLE_SIZE};
      wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      wr[i].dstSet = set;
      wr[i].dstBinding = i;
      wr[i].descriptorCount = 1;
      wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      wr[i].pBufferInfo = &bi[i];
    }
    f.vkUpdateDescriptorSets(dev, kNumBufs, wr, 0, nullptr);
    bound = true;
  }

  void barrier(VkPipelineStageFlags src, VkAccessFlags src_access, VkPipelineStageFlags dst,
               VkAccessFlags dst_access) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    f.vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  int run(const RowPoseView& ref, const RowPoseView* src, int ns, const SweepParams& p, float* depth,
          std::string* err) {
    const int w = ref.width, h = ref.height, D = p.num_depths;
    if (ns <= 0 || D < 3 || w < 5 || h < 5) {
      std::memset(depth, 0, sizeof(float) * static_cast<size_t>(w > 0 ? w : 0) * (h > 0 ? h : 0));
      return 0;
    }
    if (ns > kMaxSources) return vk_fail(err, "more than 8 sources"), -1;
    if (D > kMaxDepths) return vk_fail(err, "more than 256 depth labels"), -1;
    // Sources may differ from the reference in size and intrinsics (a tele view): each view gets its own census and
    // pose region, described by the view table that follows the census codes (sweep_common.glsl).
    std::vector<VkDeviceSize> cen_off(ns + 1), pose_off(ns + 1);
    VkDeviceSize cen_words = 0, pose_words = 0;
    for (int v = 0; v <= ns; ++v) {
      const RowPoseView& rv = v == 0 ? ref : src[v - 1];
      if (rv.width < 5 || rv.height < 5) return vk_fail(err, "source view smaller than 5x5"), -1;
      cen_off[v] = cen_words;
      pose_off[v] = pose_words;
      cen_words += static_cast<VkDeviceSize>(rv.width) * rv.height;
      pose_words += static_cast<VkDeviceSize>(rv.height) * 12;
    }
    const VkDeviceSize tab = cen_words;
    if (tab + kViewWords * (ns + 1) > 0x7fffffffu) return vk_fail(err, "views too large"), -1;
    const int D2 = (D + 1) / 2;
    const VkDeviceSize px = static_cast<VkDeviceSize>(w) * h;
    const VkDeviceSize vol = px * D2 * 4, cen = (tab + kViewWords * (ns + 1)) * 4, pos = pose_words * 4;
    if (vol > props.limits.maxStorageBufferRange || cen > props.limits.maxStorageBufferRange)
      return vk_fail(err, "cost volume " + std::to_string(vol >> 20) + " MB exceeds this GPU's storage buffer range"),
             -1;
    const auto t_host = std::chrono::steady_clock::now();
    if (!ensure(kCensus, cen, true, err) || !ensure(kPoses, pos, true, err) || !ensure(kCostValid, vol, false, err) ||
        !ensure(kSum, vol, false, err) || !ensure(kDepth, px * 4, true, err))
      return -1;
    if (!bound) bind_all();
    // census codes, reference first (copied when the views carry them, computed ahead while the previous sweep ran
    // on the GPU, else computed here), then the view table; row poses with centres relative to the reference's
    // middle row (fp32)
    uint32_t* cp = static_cast<uint32_t*>(b[kCensus].map);
    float* pp = static_cast<float*>(b[kPoses].map);
    const double* O = ref.C + 3 * (h / 2);
    for (int v = 0; v <= ns; ++v) {
      const RowPoseView& rv = v == 0 ? ref : src[v - 1];
      const int vw = rv.width, vh = rv.height;
      if (rv.census)
        std::memcpy(cp + cen_off[v], rv.census, static_cast<size_t>(vw) * vh * sizeof(uint32_t));
      else
        census5x5(rv.image, vw, vh, rv.stride, cp + cen_off[v]);
      uint32_t* t = cp + tab + static_cast<VkDeviceSize>(kViewWords) * v;
      const float k4[4] = {static_cast<float>(rv.fx), static_cast<float>(rv.fy), static_cast<float>(rv.cx),
                           static_cast<float>(rv.cy)};
      std::memcpy(t, k4, sizeof k4);
      t[4] = static_cast<uint32_t>(vw);
      t[5] = static_cast<uint32_t>(vh);
      t[6] = static_cast<uint32_t>(cen_off[v]);
      t[7] = static_cast<uint32_t>(pose_off[v]);
      float* base = pp + pose_off[v];
      for (int i = 0; i < vh * 9; ++i) base[i] = static_cast<float>(rv.R[i]);
      for (int r = 0; r < vh; ++r)
        for (int k = 0; k < 3; ++k) base[vh * 9 + r * 3 + k] = static_cast<float>(rv.C[3 * r + k] - O[k]);
    }
    double host_pre = ms_since(t_host);
    SweepPC pc{};
    pc.w = w;
    pc.h = h;
    pc.D = D;
    pc.D2 = D2;
    pc.ns = ns;
    pc.min_valid = p.min_valid_sources;
    pc.fx = static_cast<float>(ref.fx);
    pc.fy = static_cast<float>(ref.fy);
    pc.cx = static_cast<float>(ref.cx);
    pc.cy = static_cast<float>(ref.cy);
    pc.inv_a = static_cast<float>(1.0 / p.depth_max);
    pc.inv_b = static_cast<float>(1.0 / p.depth_min);
    pc.p1 = p.p1;
    pc.p2 = p.p2;
    pc.uniqueness = p.uniqueness;
    pc.tab = static_cast<int32_t>(tab);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult r = f.vkResetCommandBuffer(cmd, 0);
    if (r == VK_SUCCESS) r = f.vkBeginCommandBuffer(cmd, &bi);
    if (r != VK_SUCCESS) return vk_fail(err, "vkBeginCommandBuffer failed", r), -1;
    f.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
    barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT);
    f.vkCmdFillBuffer(cmd, b[kSum].buf, 0, vol, 0u);
    f.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[0]);
    f.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    f.vkCmdDispatch(cmd, static_cast<uint32_t>((w + 15) / 16), static_cast<uint32_t>((h + 15) / 16),
                    static_cast<uint32_t>(D2));
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    const int dirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
    f.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[1]);
    for (const auto& d : dirs) {
      pc.dx = d[0];
      pc.dy = d[1];
      f.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      const int lines = d[1] == 0 ? h : d[0] == 0 ? w : w + h - 1;
      f.vkCmdDispatch(cmd, static_cast<uint32_t>(lines), 1, 1);
      barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    f.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[2]);
    f.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    f.vkCmdDispatch(cmd, static_cast<uint32_t>((w + 15) / 16), static_cast<uint32_t>((h + 15) / 16), 1);
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
    r = f.vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS) return vk_fail(err, "vkEndCommandBuffer failed", r), -1;
    const auto t_gpu = std::chrono::steady_clock::now();
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    r = f.vkQueueSubmit(queue, 1, &si, fence);
    if (r == VK_SUCCESS) r = f.vkWaitForFences(dev, 1, &fence, VK_TRUE, 300ull * 1000000000ull);
    f.vkResetFences(dev, 1, &fence);
    if (r != VK_SUCCESS) return vk_fail(err, "sweep submit/wait failed", r), -1;
    gpu_ms = ms_since(t_gpu);
    const auto t_read = std::chrono::steady_clock::now();
    std::memcpy(depth, b[kDepth].map, static_cast<size_t>(px) * sizeof(float));
    int count = 0;
    for (VkDeviceSize i = 0; i < px; ++i) count += depth[i] > 0.f;
    host_ms = host_pre + ms_since(t_read);
    return count;
  }

  void destroy() {
    if (dev) {
      for (auto& g : b) free_buf(&g);
      if (fence) f.vkDestroyFence(dev, fence, nullptr);
      if (cpool) f.vkDestroyCommandPool(dev, cpool, nullptr);
      if (pool) f.vkDestroyDescriptorPool(dev, pool, nullptr);
      for (auto& q : pipe)
        if (q) f.vkDestroyPipeline(dev, q, nullptr);
      if (pl) f.vkDestroyPipelineLayout(dev, pl, nullptr);
      if (dsl) f.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
      for (auto& m : sh)
        if (m) f.vkDestroyShaderModule(dev, m, nullptr);
    }
    fence = VK_NULL_HANDLE;
    cpool = VK_NULL_HANDLE;
    pool = VK_NULL_HANDLE;
    pl = VK_NULL_HANDLE;
    dsl = VK_NULL_HANDLE;
    for (auto& q : pipe) q = VK_NULL_HANDLE;
    for (auto& m : sh) m = VK_NULL_HANDLE;
    destroy_device();
  }
};

VkSweep::VkSweep(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VkSweep::~VkSweep() = default;

std::unique_ptr<VkSweep> VkSweep::create(std::string* err) {
  try {
    std::unique_ptr<Impl> impl(new Impl());
    if (!impl->init(err)) return nullptr;
    return std::unique_ptr<VkSweep>(new VkSweep(std::move(impl)));
  } catch (...) {
    if (err) *err = "exception while initialising Vulkan";
    return nullptr;
  }
}

int VkSweep::run(const RowPoseView& ref, const RowPoseView* sources, int num_sources, const SweepParams& p,
                 float* depth_out, std::string* err) {
  try {
    return impl_->run(ref, sources, num_sources, p, depth_out, err);
  } catch (...) {
    vk_fail(err, "exception during the Vulkan sweep");
    return -1;
  }
}

std::string VkSweep::device_name() const { return impl_->props.deviceName; }
std::string VkSweep::device_type() const {
  switch (impl_->props.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
  }
}
double VkSweep::last_gpu_ms() const { return impl_->gpu_ms; }
double VkSweep::last_host_ms() const { return impl_->host_ms; }

// ------------------------------------------------------------------------------------------------- self-test
namespace {

double hash2(int i, int j) {
  uint32_t h = static_cast<uint32_t>(i) * 374761393u + static_cast<uint32_t>(j) * 668265263u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return ((h ^ (h >> 16)) & 0xFFFFu) / 65535.0;
}

double vnoise(double x, double y) {
  const double fx = std::floor(x), fy = std::floor(y);
  const int i = static_cast<int>(fx), j = static_cast<int>(fy);
  double u = x - fx, v = y - fy;
  u = u * u * (3 - 2 * u);
  v = v * v * (3 - 2 * v);
  return (1 - v) * ((1 - u) * hash2(i, j) + u * hash2(i + 1, j)) + v * ((1 - u) * hash2(i, j + 1) + u * hash2(i + 1, j + 1));
}

double texture(double X, double Y) {
  return 255.0 * (0.55 * vnoise(X / 0.004, Y / 0.004) + 0.3 * vnoise(X / 0.011 + 7.1, Y / 0.011 + 3.3) +
                  0.15 * vnoise(X / 0.03 + 1.7, Y / 0.03 + 9.2));
}

struct SynthView {
  int w, h;
  double f, cx, cy;
  std::vector<double> R, C;
  std::vector<uint8_t> img;
  RowPoseView rpv() const {
    RowPoseView v;
    v.width = w;
    v.height = h;
    v.fx = v.fy = f;
    v.cx = cx;
    v.cy = cy;
    v.image = img.data();
    v.stride = w;
    v.R = R.data();
    v.C = C.data();
    return v;
  }
};

// Plane z - 0.1 x = 0.5; the camera sits at x = base_x, moves along +x at 0.2 m/s and yaws at 0.3 rad/s during a
// 30 ms readout (as core/tests/test_sweep.cpp). f defaults to 150 px per 160 px of width.
SynthView make_view(int w, int h, double base_x, double t0, double f = 0) {
  SynthView v{w, h, f > 0 ? f : 150.0 * w / 160.0, (w - 1) / 2.0, (h - 1) / 2.0, {}, {}, {}};
  v.R.resize(9 * static_cast<size_t>(h));
  v.C.resize(3 * static_cast<size_t>(h));
  v.img.resize(static_cast<size_t>(w) * h);
  for (int r = 0; r < h; ++r) {
    const double t = t0 + 0.030 * r / (h - 1), a = 0.3 * t, c = std::cos(a), s = std::sin(a);
    const double Rr[9] = {c, 0, s, 0, 1, 0, -s, 0, c};
    std::copy(Rr, Rr + 9, &v.R[9 * r]);
    v.C[3 * r] = base_x + 0.2 * t;
    v.C[3 * r + 1] = 0;
    v.C[3 * r + 2] = 0;
  }
  for (int y = 0; y < h; ++y) {
    const double* R = &v.R[9 * y];
    const double* C = &v.C[3 * y];
    for (int x = 0; x < w; ++x) {
      const double xc = (x - v.cx) / v.f, yc = (y - v.cy) / v.f;
      double d[3];
      for (int i = 0; i < 3; ++i) d[i] = R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2];
      const double t = (0.5 - C[2] + 0.1 * C[0]) / (d[2] - 0.1 * d[0]);
      v.img[static_cast<size_t>(y) * w + x] =
          static_cast<uint8_t>(std::min(255.0, std::max(0.0, texture(C[0] + t * d[0], C[1] + t * d[1]))));
    }
  }
  return v;
}

std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += (c >= 0 && c < 0x20) ? ' ' : c;
  }
  return o + "\"";
}

}  // namespace

bool vk_sweep_auto_ok(const VkSweepSelftest& s, std::string* why) {
  std::string r;
  if (!s.parity) {
    r = "parity self-test did not pass";
  } else if (s.device_type == "cpu") {
    r = "software Vulkan device (CPU type)";
  } else if (s.device_type != "integrated" && s.device_type != "discrete" &&
             s.gpu_wall_ms > kVkSweepAutoMaxSlowdown * s.cpu_ms) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "GPU sweep %.0f x slower than the CPU in the self-test",
                  s.gpu_wall_ms / std::max(s.cpu_ms, 1e-3));
    r = buf;
  }
  if (why) *why = r;
  return r.empty();
}

bool vk_sweep_selftest(std::string* json_out, int width, int height, int num_depths, bool inject_error,
                       VkSweepSelftest* result, bool check_census_handover, bool narrow_only) {
  if (result) *result = VkSweepSelftest{};
  std::string err;
  std::unique_ptr<VkSweep> vk = VkSweep::create(&err);
  if (!vk) {
    if (json_out)
      *json_out = "{\"available\":false,\"device\":null,\"parity\":\"skipped\",\"error\":" + jstr(err) + "}";
    return false;
  }
  const SynthView ref = make_view(width, height, 0.0, 0.0);
  const SynthView a = make_view(width, height, -0.03, -0.1), bv = make_view(width, height, 0.03, 0.1);
  // a narrower view of another size and focal length beside the reference (the tele of a wide | tele rig)
  const int tw = std::max(8, width * 3 / 5), th = std::max(8, height * 3 / 5);
  const SynthView tv = make_view(tw, th, 0.03, 0.05, 1.3 * 150.0 * width / 160.0);
  const RowPoseView all[3] = {a.rpv(), bv.rpv(), tv.rpv()};
  const RowPoseView* srcs = narrow_only ? all + 2 : all;
  const int ns = narrow_only ? 1 : 3;
  SweepParams p;
  p.num_depths = num_depths;
  p.depth_min = 0.3;
  p.depth_max = 1.0;
  std::vector<float> dc(static_cast<size_t>(width) * height), dg(dc.size());
  auto t0 = std::chrono::steady_clock::now();
  const int nc = plane_sweep_sgm(ref.rpv(), srcs, ns, p, dc.data());
  const double cpu_ms = ms_since(t0);
  if (inject_error)
    for (float& z : dc) z *= 1.03f;
  t0 = std::chrono::steady_clock::now();
  const int ng = vk->run(ref.rpv(), srcs, ns, p, dg.data(), &err);
  const double gpu_wall_ms = ms_since(t0), gpu_ms = vk->last_gpu_ms();
  // Optionally, the same sweep with the census codes handed in (RowPoseView::census, as the dense stage does; each
  // view's codes at its own size) must give the same depth map, bit for bit. Off in the app's self-test: on a
  // software rasteriser every GPU sweep is slow, and the app runs this at two sizes.
  bool handover_same = true;
  if (check_census_handover && ng >= 0) {
    RowPoseView rc = ref.rpv(), sc[3];
    std::vector<std::vector<uint32_t>> codes(ns + 1);
    for (int v = 0; v <= ns; ++v) {
      RowPoseView& rv = v == 0 ? rc : (sc[v - 1] = srcs[v - 1]);
      codes[v].resize(static_cast<size_t>(rv.width) * rv.height);
      census5x5(rv.image, rv.width, rv.height, rv.stride, codes[v].data());
      rv.census = codes[v].data();
    }
    std::vector<float> dh(dg.size());
    std::string herr;
    const int nh = vk->run(rc, sc, ns, p, dh.data(), &herr);
    handover_same = nh == ng && std::memcmp(dh.data(), dg.data(), dg.size() * sizeof(float)) == 0;
    if (!handover_same) err = "depth map changed when the census codes were handed in";
  }
  int agree = 0;
  for (size_t i = 0; i < dc.size(); ++i)
    if (dc[i] > 0 && dg[i] > 0 && std::fabs(dg[i] - dc[i]) <= 0.01f * dc[i]) ++agree;
  const double frac = nc > 0 ? static_cast<double>(agree) / nc : 0.0;
  const bool pass = ng >= 0 && nc > 0 && frac >= 0.97 && std::abs(ng - nc) <= 0.03 * nc && handover_same;
  VkSweepSelftest st;
  st.parity = pass;
  st.device_type = vk->device_type();
  st.cpu_ms = cpu_ms;
  st.gpu_wall_ms = gpu_wall_ms;
  std::string why;
  const bool auto_ok = vk_sweep_auto_ok(st, &why);
  if (result) *result = st;
  if (json_out) {
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "{\"available\":true,\"device\":%s,\"device_type\":\"%s\",\"parity\":\"%s\",\"size\":[%d,%d,%d],"
                  "\"cpu_valid\":%d,\"gpu_valid\":%d,\"agree\":%.4f,\"cpu_ms\":%.1f,\"gpu_ms\":%.1f,"
                  "\"gpu_wall_ms\":%.1f,\"auto\":%s,\"auto_reason\":%s,\"error\":%s}",
                  jstr(vk->device_name()).c_str(), st.device_type.c_str(), pass ? "pass" : "fail", width, height,
                  num_depths, nc, ng, frac, cpu_ms, gpu_ms, gpu_wall_ms, auto_ok ? "true" : "false",
                  auto_ok ? "null" : jstr(why).c_str(), ng < 0 || !handover_same ? jstr(err).c_str() : "null");
    *json_out = buf;
  }
  return pass;
}

}  // namespace holoscan_core
