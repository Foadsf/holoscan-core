// SPDX-License-Identifier: Apache-2.0
#include "vk_census.hpp"
#include "vk_impl.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#include "census5x5_spv.h"

namespace holoscan_core {
namespace {

std::string ver_str(uint32_t v) {
  return std::to_string(VK_VERSION_MAJOR(v)) + "." + std::to_string(VK_VERSION_MINOR(v)) + "." +
         std::to_string(VK_VERSION_PATCH(v));
}

int type_rank(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 0;
    default: return 1;
  }
}

bool has_ext(const std::vector<VkExtensionProperties>& v, const char* name) {
  for (const auto& e : v)
    if (std::strcmp(e.extensionName, name) == 0) return true;
  return false;
}

}  // namespace


bool vk_fail(std::string* err, const std::string& msg, VkResult r) {
  if (err) *err = r == VK_SUCCESS ? msg : msg + " (VkResult " + std::to_string(static_cast<int>(r)) + ")";
  return false;
}

bool VkCensus::Impl::load_loader(std::string* err) {
  std::string tried;
  if (!lib.open({
#if defined(_WIN32)
          "vulkan-1.dll"
#elif defined(__APPLE__)
          "libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"
#else
          "libvulkan.so.1", "libvulkan.so"
#endif
      },
                &tried))
    return vk_fail(err, "Vulkan loader not found (tried: " + tried + ")");
  gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(lib.sym("vkGetInstanceProcAddr"));
  if (!gipa) return vk_fail(err, "vkGetInstanceProcAddr missing in the Vulkan loader");
  return true;
}

bool VkCensus::Impl::make_instance(std::string* err) {
  auto create = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
  auto enum_ext = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
      gipa(nullptr, "vkEnumerateInstanceExtensionProperties"));
  if (!create) return vk_fail(err, "vkCreateInstance missing");
  std::vector<const char*> exts;
  VkInstanceCreateFlags flags = 0;
  uint32_t n = 0;
  if (enum_ext && enum_ext(nullptr, &n, nullptr) == VK_SUCCESS && n) {
    std::vector<VkExtensionProperties> av(n);
    if (enum_ext(nullptr, &n, av.data()) >= VK_SUCCESS && has_ext(av, "VK_KHR_portability_enumeration")) {
      exts.push_back("VK_KHR_portability_enumeration");  // MoltenVK and other portability drivers
      flags = 0x00000001;                                // ENUMERATE_PORTABILITY_BIT_KHR
    }
  }
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "holoscan_core_vk";
  app.apiVersion = VK_API_VERSION_1_0;
  VkInstanceCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ci.flags = flags;
  ci.pApplicationInfo = &app;
  ci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
  ci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
  VkResult r = create(&ci, nullptr, &inst);
  if (r != VK_SUCCESS || !inst) return vk_fail(err, "vkCreateInstance failed", r);
#define X(name)                                                                      \
  f.name = reinterpret_cast<PFN_##name>(gipa(inst, #name));                          \
  if (!f.name) return vk_fail(err, std::string("missing Vulkan entry point ") + #name);
  HOLOSCAN_CORE_VK_FNS(X)
#undef X
  return true;
}

bool VkCensus::Impl::pick_device(std::string* err) {
  uint32_t n = 0;
  VkResult r = f.vkEnumeratePhysicalDevices(inst, &n, nullptr);
  if (r != VK_SUCCESS || n == 0) return vk_fail(err, "no Vulkan physical devices", r);
  std::vector<VkPhysicalDevice> devs(n);
  r = f.vkEnumeratePhysicalDevices(inst, &n, devs.data());
  if (r < VK_SUCCESS) return vk_fail(err, "vkEnumeratePhysicalDevices failed", r);
  int best = -1;
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t qn = 0;
    f.vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qn);
    f.vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, qs.data());
    uint32_t fam = qn;
    for (uint32_t q = 0; q < qn; ++q)
      if ((qs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) && qs[q].queueCount > 0) { fam = q; break; }
    if (fam == qn) continue;
    VkPhysicalDeviceProperties p;
    f.vkGetPhysicalDeviceProperties(devs[i], &p);
    if (best < 0 || type_rank(p.deviceType) > best) {
      best = type_rank(p.deviceType);
      phys = devs[i];
      props = p;
      qfam = fam;
    }
  }
  if (!phys) return vk_fail(err, "no Vulkan device with a compute queue");
  f.vkGetPhysicalDeviceMemoryProperties(phys, &memprops);
  return true;
}

bool VkCensus::Impl::make_device(std::string* err) {
  uint32_t n = 0;
  f.vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> av(n);
  if (n) f.vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, av.data());
  std::vector<const char*> exts;
  if (has_ext(av, "VK_KHR_portability_subset")) exts.push_back("VK_KHR_portability_subset");
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi{};
  qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qi.queueFamilyIndex = qfam;
  qi.queueCount = 1;
  qi.pQueuePriorities = &prio;
  VkDeviceCreateInfo di{};
  di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  di.queueCreateInfoCount = 1;
  di.pQueueCreateInfos = &qi;
  di.enabledExtensionCount = static_cast<uint32_t>(exts.size());
  di.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
  VkResult r = f.vkCreateDevice(phys, &di, nullptr, &dev);
  if (r != VK_SUCCESS) return vk_fail(err, "vkCreateDevice failed", r);
  f.vkGetDeviceQueue(dev, qfam, 0, &queue);
  return queue != VK_NULL_HANDLE || vk_fail(err, "vkGetDeviceQueue returned null");
}

bool VkCensus::Impl::make_pipeline(std::string* err) {
  VkShaderModuleCreateInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  si.codeSize = holoscan_core_vk_spv::kCensus5x5Words * sizeof(uint32_t);
  si.pCode = holoscan_core_vk_spv::kCensus5x5;
  VkResult r = f.vkCreateShaderModule(dev, &si, nullptr, &shader);
  if (r != VK_SUCCESS) return vk_fail(err, "vkCreateShaderModule failed", r);
  VkDescriptorSetLayoutBinding b[2]{};
  for (uint32_t i = 0; i < 2; ++i) {
    b[i].binding = i;
    b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b[i].descriptorCount = 1;
    b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li{};
  li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  li.bindingCount = 2;
  li.pBindings = b;
  r = f.vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl);
  if (r != VK_SUCCESS) return vk_fail(err, "vkCreateDescriptorSetLayout failed", r);
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConsts)};
  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &dsl;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pr;
  r = f.vkCreatePipelineLayout(dev, &pli, nullptr, &pl);
  if (r != VK_SUCCESS) return vk_fail(err, "vkCreatePipelineLayout failed", r);
  VkComputePipelineCreateInfo pi{};
  pi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pi.stage.module = shader;
  pi.stage.pName = "main";
  pi.layout = pl;
  r = f.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe);
  return r == VK_SUCCESS || vk_fail(err, "vkCreateComputePipelines failed", r);
}

bool VkCensus::Impl::make_pool(std::string* err) {
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
  VkDescriptorPoolCreateInfo dpi{};
  dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpi.maxSets = 1;
  dpi.poolSizeCount = 1;
  dpi.pPoolSizes = &ps;
  VkResult r = f.vkCreateDescriptorPool(dev, &dpi, nullptr, &pool);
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
  return r == VK_SUCCESS || vk_fail(err, "vkAllocateCommandBuffers failed", r);
}

void VkCensus::Impl::destroy() {
  if (dev) {
    // The command buffer is freed with its pool; run() always waits on its fence before returning.
    if (cpool) f.vkDestroyCommandPool(dev, cpool, nullptr);
    if (pool) f.vkDestroyDescriptorPool(dev, pool, nullptr);
    if (pipe) f.vkDestroyPipeline(dev, pipe, nullptr);
    if (pl) f.vkDestroyPipelineLayout(dev, pl, nullptr);
    if (dsl) f.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    if (shader) f.vkDestroyShaderModule(dev, shader, nullptr);
    f.vkDestroyDevice(dev, nullptr);
  }
  if (inst && f.vkDestroyInstance) f.vkDestroyInstance(inst, nullptr);
  cpool = VK_NULL_HANDLE; pool = VK_NULL_HANDLE; pipe = VK_NULL_HANDLE; pl = VK_NULL_HANDLE;
  dsl = VK_NULL_HANDLE; shader = VK_NULL_HANDLE; dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE;
}

bool VkCensus::Impl::init(std::string* err) {
  return load_loader(err) && make_instance(err) && pick_device(err) && make_device(err) &&
         make_pipeline(err) && make_pool(err);
}

VkCensus::VkCensus(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VkCensus::~VkCensus() = default;

std::unique_ptr<VkCensus> VkCensus::create(std::string* err) {
  try {
    std::unique_ptr<Impl> impl(new Impl());
    if (!impl->init(err)) return nullptr;
    return std::unique_ptr<VkCensus>(new VkCensus(std::move(impl)));
  } catch (...) {
    if (err) *err = "exception while initialising Vulkan";
    return nullptr;
  }
}

bool VkCensus::run(const uint8_t* img, int w, int h, int stride, uint32_t* out, std::string* err) {
  try {
    return impl_->run(img, w, h, stride, out, err);
  } catch (...) {
    return vk_fail(err, "exception during Vulkan dispatch");
  }
}

std::string VkCensus::device_name() const { return impl_->props.deviceName; }
std::string VkCensus::api_version() const { return ver_str(impl_->props.apiVersion); }

}  // namespace holoscan_core
