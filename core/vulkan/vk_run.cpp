// SPDX-License-Identifier: Apache-2.0
// Per-call buffer management, dispatch and readback for VkCensus.
#include <cstring>

#include "vk_impl.hpp"

namespace holoscan_core {

bool VkCensus::Impl::make_buf(VkDeviceSize size, Buf* b, std::string* err) {
  VkBufferCreateInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bi.size = size;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkResult r = f.vkCreateBuffer(dev, &bi, nullptr, &b->buf);
  if (r != VK_SUCCESS) return vk_fail(err, "vkCreateBuffer failed", r);
  VkMemoryRequirements mr;
  f.vkGetBufferMemoryRequirements(dev, b->buf, &mr);
  const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  uint32_t type = memprops.memoryTypeCount;
  for (uint32_t i = 0; i < memprops.memoryTypeCount; ++i)
    if ((mr.memoryTypeBits & (1u << i)) && (memprops.memoryTypes[i].propertyFlags & want) == want) { type = i; break; }
  if (type == memprops.memoryTypeCount) return vk_fail(err, "no host-visible coherent memory type");
  VkMemoryAllocateInfo mi{};
  mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mi.allocationSize = mr.size;
  mi.memoryTypeIndex = type;
  r = f.vkAllocateMemory(dev, &mi, nullptr, &b->mem);
  if (r != VK_SUCCESS) return vk_fail(err, "vkAllocateMemory failed", r);
  r = f.vkBindBufferMemory(dev, b->buf, b->mem, 0);
  return r == VK_SUCCESS || vk_fail(err, "vkBindBufferMemory failed", r);
}

void VkCensus::Impl::free_buf(Buf* b) {
  if (b->buf) f.vkDestroyBuffer(dev, b->buf, nullptr);
  if (b->mem) f.vkFreeMemory(dev, b->mem, nullptr);
  *b = Buf();
}

bool VkCensus::Impl::record(int w, int h, int stride, std::string* err) {
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkResult r = f.vkBeginCommandBuffer(cmd, &bi);
  if (r != VK_SUCCESS) return vk_fail(err, "vkBeginCommandBuffer failed", r);
  const PushConsts pc{w, h, stride};
  f.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  f.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
  f.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  f.vkCmdDispatch(cmd, static_cast<uint32_t>((w + 15) / 16), static_cast<uint32_t>((h + 15) / 16), 1);
  r = f.vkEndCommandBuffer(cmd);
  return r == VK_SUCCESS || vk_fail(err, "vkEndCommandBuffer failed", r);
}

bool VkCensus::Impl::submit_wait(std::string* err) {
  VkFenceCreateInfo fi{};
  fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  VkResult r = f.vkCreateFence(dev, &fi, nullptr, &fence);
  if (r != VK_SUCCESS) return vk_fail(err, "vkCreateFence failed", r);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  r = f.vkQueueSubmit(queue, 1, &si, fence);
  if (r == VK_SUCCESS) r = f.vkWaitForFences(dev, 1, &fence, VK_TRUE, 30ull * 1000000000ull);
  f.vkDestroyFence(dev, fence, nullptr);
  return r == VK_SUCCESS || vk_fail(err, "dispatch submit/wait failed", r);
}

bool VkCensus::Impl::upload(const uint8_t* img, int w, int h, int stride, uint64_t in_bytes, const Buf& in,
                            std::string* err) {
  void* p = nullptr;
  VkResult r = f.vkMapMemory(dev, in.mem, 0, VK_WHOLE_SIZE, 0, &p);
  if (r != VK_SUCCESS || !p) return vk_fail(err, "vkMapMemory(input) failed", r);
  std::memset(p, 0, static_cast<size_t>(in_bytes));
  for (int y = 0; y < h; ++y)
    std::memcpy(static_cast<uint8_t*>(p) + static_cast<size_t>(y) * stride,
                img + static_cast<size_t>(y) * stride, static_cast<size_t>(w));
  f.vkUnmapMemory(dev, in.mem);
  return true;
}

void VkCensus::Impl::bind_buffers(const Buf& in, const Buf& out) {
  VkDescriptorBufferInfo bi[2] = {{in.buf, 0, VK_WHOLE_SIZE}, {out.buf, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet wr[2]{};
  for (uint32_t i = 0; i < 2; ++i) {
    wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[i].dstSet = set;
    wr[i].dstBinding = i;
    wr[i].descriptorCount = 1;
    wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[i].pBufferInfo = &bi[i];
  }
  f.vkUpdateDescriptorSets(dev, 2, wr, 0, nullptr);
}

bool VkCensus::Impl::download(const Buf& ob, uint64_t out_bytes, uint32_t* out, std::string* err) {
  void* p = nullptr;
  VkResult r = f.vkMapMemory(dev, ob.mem, 0, VK_WHOLE_SIZE, 0, &p);
  if (r != VK_SUCCESS || !p) return vk_fail(err, "vkMapMemory(output) failed", r);
  std::memcpy(out, p, static_cast<size_t>(out_bytes));
  f.vkUnmapMemory(dev, ob.mem);
  return true;
}

bool VkCensus::Impl::run(const uint8_t* img, int w, int h, int stride, uint32_t* out, std::string* err) {
  if (!img || !out || w < 1 || h < 1 || stride < w) return vk_fail(err, "invalid arguments");
  const uint64_t in_bytes = (static_cast<uint64_t>(h - 1) * stride + w + 3) & ~3ull;
  const uint64_t out_bytes = static_cast<uint64_t>(w) * h * 4;
  const auto& lim = props.limits;
  if (in_bytes > lim.maxStorageBufferRange || out_bytes > lim.maxStorageBufferRange ||
      static_cast<uint32_t>((w + 15) / 16) > lim.maxComputeWorkGroupCount[0] ||
      static_cast<uint32_t>((h + 15) / 16) > lim.maxComputeWorkGroupCount[1])
    return vk_fail(err, "image too large for this device");
  Buf in, ob;
  bool ok = make_buf(in_bytes, &in, err) && make_buf(out_bytes, &ob, err) &&
            upload(img, w, h, stride, in_bytes, in, err);
  if (ok) {
    bind_buffers(in, ob);
    ok = record(w, h, stride, err) && submit_wait(err) && download(ob, out_bytes, out, err);
  }
  free_buf(&in);
  free_buf(&ob);
  return ok;
}

}  // namespace holoscan_core
