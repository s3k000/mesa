// SPDX-License-Identifier: GPL-2.0-or-later
// Usage: atomic64 shared|buffer. See README.md for the two shader headers.
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "shared.h"
#include "buffer.h"

enum { GROUPS = 4, LANES = 64, N = GROUPS * LANES, CAS = 4094 };
struct output {
   uint64_t words[4096];
   uint64_t lane[N][12];
};

static const uint64_t initial = UINT64_C(0x0123456789abcdef);
static const uint64_t first = UINT64_C(0x56781234fedcabcd);
static const uint64_t canary = UINT64_C(0xeeeeeeeeeeeeeeee);

#define CHECK(condition) do {                                                 \
   if (!(condition)) {                                                        \
      fprintf(stderr, "group %u, line %d: %s\n", group, __LINE__, #condition); \
      return false;                                                           \
   }                                                                          \
} while (0)

/* Validate one shared workgroup or the entire buffer dispatch. No order
 * between invocations, subgroups or workgroups is assumed. */
static bool
check(const struct output *out, bool shared, unsigned group)
{
   const unsigned count = shared ? LANES : N;
   const uint64_t (*lane)[12] = out->lane + group * LANES;
   const uint64_t start[] = {first, ((uint64_t)(group + 1) << 32) | 0xfffffffeu};
   bool seen[2][N * 3] = {0}, replaced[N] = {0};
   unsigned tickets[2] = {0}, owner[N] = {0};
   unsigned winner = 0, last = 0, active = 0, first_min = 0;

   for (unsigned i = 0; i < count; ++i) {
      const uint64_t *p = lane[i];
      if (i % 7 == 0) {
         for (unsigned j = 0; j < 7; ++j)
            CHECK(p[j] == canary);
         continue;
      }
      last = i;
      for (unsigned j = 0; j < 3; ++j) {
         if (j > i % 3) {
            CHECK(p[j] == canary);
            continue;
         }
         unsigned k = (i + group + j) & 1;
         uint64_t ticket = p[j] - start[k];
         CHECK(ticket < 3 * count && !seen[k][ticket]);
         seen[k][ticket] = true;
         ++tickets[k];
      }
      if (p[3] == initial) {
         CHECK(!winner);
         winner = i;
      }
      if (p[5] == 5) {
         ++first_min;
      } else {
         uint64_t previous = -UINT64_C(0x100000000) - p[5];
         CHECK(previous < count && previous % 7 && previous != i);
         /* A value can be observed only if its writer set a new minimum.
          * Only one smaller value can then replace it. */
         uint64_t before = lane[previous][5];
         CHECK(before == 5 || -UINT64_C(0x100000000) - before < previous);
         if (i > previous) {
            CHECK(!replaced[previous]);
            replaced[previous] = true;
         }
      }

      /* The low ten bits identify the actual position in the modification
       * order. Replay the varying 64-bit steps in that order below. */
      unsigned rank = p[6] & 1023;
      CHECK(rank < count && !owner[rank]);
      owner[rank] = i;
      ++active;
   }
   CHECK(winner && first_min == 1);
   for (unsigned k = 0; k < 2; ++k)
      for (unsigned j = 0; j < tickets[k]; ++j)
         CHECK(seen[k][j]);
   uint64_t sum = 0;
   for (unsigned j = 0; j < active; ++j) {
      unsigned i = owner[j];
      CHECK(i);
      if (lane[i][6] != sum) {
         fprintf(stderr, "group %u, invocation %u, rank %u: old value %#" PRIx64
                         ", expected %#" PRIx64 "\n", group, i, j, lane[i][6], sum);
         return false;
      }
      sum += UINT64_C(0xfffffffdf47ffc01) - 1024 * i;
   }

   const uint64_t tag = UINT64_C(0x8000000000000000) | winner;
   const uint64_t final[] = {start[0] + tickets[0], start[1] + tickets[1],
                             tag, -UINT64_C(0x100000000) - last, sum};
   for (unsigned i = 0; i < count; ++i) {
      if (i % 7) {
         CHECK(lane[i][3] == (i == winner ? initial : tag));
         CHECK(lane[i][4] == tag);
      }
      for (unsigned j = 0; j < 5; ++j)
         CHECK(lane[i][7 + j] == (shared ? final[j] : canary));
   }
   if (!shared) {
      const unsigned index[] = {0, 1, CAS, CAS + 1, 2};
      for (unsigned j = 0; j < 5; ++j)
         CHECK(out->words[index[j]] == final[j]);
   }
   printf("%s %u: %u tickets, %u varying old values, one CAS winner, signed minimum OK\n",
          shared ? "workgroup" : "dispatch", group, tickets[0] + tickets[1], active);
   return true;
}

#define VK(call) do {                                          \
   VkResult result = (call);                                   \
   if (result != VK_SUCCESS) {                                 \
      fprintf(stderr, "%s returned %d\n", #call, (int)result); \
      exit(1);                                                 \
   }                                                           \
} while (0)

static int
skip(const char *reason)
{
   fprintf(stderr, "SKIP: %s\n", reason);
   return 77;
}

int
main(int argc, char **argv)
{
   if (argc != 2 || (strcmp(argv[1], "shared") && strcmp(argv[1], "buffer"))) {
      fprintf(stderr, "usage: atomic64 shared|buffer\n");
      return 2;
   }
   const bool shared = !strcmp(argv[1], "shared");
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   VkInstance instance;
   VkResult create = vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   }, NULL, &instance);
   if (create == VK_ERROR_INCOMPATIBLE_DRIVER)
      return skip("no compatible Vulkan driver");
   VK(create);

   uint32_t n = 0;
   VK(vkEnumeratePhysicalDevices(instance, &n, NULL));
   if (!n) {
      vkDestroyInstance(instance, NULL);
      return skip("no physical device");
   }
   VkPhysicalDevice *devices = calloc(n, sizeof(*devices));
   if (!devices)
      return 1;
   VK(vkEnumeratePhysicalDevices(instance, &n, devices));
   VkPhysicalDevice gpu = devices[0];
   free(devices);

   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(gpu, &props);
   printf("%s: %s\n", argv[1], props.deviceName);
   if (props.apiVersion < VK_API_VERSION_1_2) {
      vkDestroyInstance(instance, NULL);
      return skip("Vulkan 1.2 required");
   }
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
   };
   VkPhysicalDeviceFeatures2 caps = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v12,
   };
   vkGetPhysicalDeviceFeatures2(gpu, &caps);
   printf("int64=%u BDA=%u sharedAtomic64=%u bufferAtomic64=%u sharedBytes=%u\n",
          caps.features.shaderInt64, v12.bufferDeviceAddress, v12.shaderSharedInt64Atomics,
          v12.shaderBufferInt64Atomics, props.limits.maxComputeSharedMemorySize);
   if (!caps.features.shaderInt64 || !v12.bufferDeviceAddress ||
       (shared && (!v12.shaderSharedInt64Atomics || props.limits.maxComputeSharedMemorySize < 32768)) ||
       (!shared && !v12.shaderBufferInt64Atomics)) {
      vkDestroyInstance(instance, NULL);
      return skip("required feature or shared memory size unavailable");
   }
   vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
   VkQueueFamilyProperties *queues = calloc(n, sizeof(*queues));
   if (!queues)
      return 1;
   vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, queues);
   uint32_t family = 0;
   while (family < n && !(queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
      ++family;
   free(queues);
   if (family == n) {
      vkDestroyInstance(instance, NULL);
      return skip("no compute queue");
   }

   float priority = 1;
   VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan12Features enable = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .shaderSharedInt64Atomics = shared, .shaderBufferInt64Atomics = !shared,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceFeatures basic = {.shaderInt64 = VK_TRUE};
   VkDevice dev;
   VK(vkCreateDevice(gpu, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &enable, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qinfo,
      .pEnabledFeatures = &basic,
   }, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, family, 0, &queue);

   VkBuffer buffer;
   VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = sizeof(struct output),
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   }, NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
   const uint32_t flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << type)) ||
          (mem.memoryTypes[type].propertyFlags & flags) != flags))
      ++type;
   if (type == mem.memoryTypeCount) {
      vkDestroyBuffer(dev, buffer, NULL);
      vkDestroyDevice(dev, NULL);
      vkDestroyInstance(instance, NULL);
      return skip("no compatible host-visible coherent memory");
   }
   VkMemoryAllocateFlagsInfo alloc_flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkDeviceMemory memory;
   VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &alloc_flags, .allocationSize = req.size, .memoryTypeIndex = type,
   }, NULL, &memory));
   VK(vkBindBufferMemory(dev, buffer, memory, 0));
   void *map;
   VK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &map));
   struct output *out = map;
   memset(out, 0xee, sizeof(*out));
   out->words[0] = first;
   out->words[1] = UINT64_C(0x1fffffffe);
   out->words[2] = 0;
   out->words[CAS] = initial;
   out->words[CAS + 1] = 5;

   VkDeviceAddress addr = vkGetBufferDeviceAddress(dev, &(VkBufferDeviceAddressInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer,
   });
   if (!addr)
      return 1;
   VkDeviceAddress push[] = {addr + offsetof(struct output, lane), addr,
                             addr + 8, addr + 8 * (CAS + 1)};
   VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = shared ? sizeof(push[0]) : sizeof(push),
   };
   VkShaderModule module;
   VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = shared ? sizeof(shared_spv) : sizeof(buffer_spv),
      .pCode = shared ? shared_spv : buffer_spv,
   }, NULL, &module));
   VkPipelineLayout layout;
   VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
   }, NULL, &layout));
   VkPipeline pipeline;
   VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = layout,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .module = module, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main"},
   }, NULL, &pipeline));
   VkCommandPool pool;
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
   }, NULL, &pool));
   VkCommandBuffer cmd;
   VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
   }, &cmd));
   VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }));
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, range.size, push);
   vkCmdDispatch(cmd, GROUPS, 1, 1);
   VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                        0, 1, &barrier, 0, NULL, 0, NULL);
   VK(vkEndCommandBuffer(cmd));
   VkFence fence;
   VK(vkCreateFence(dev, &(VkFenceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   }, NULL, &fence));
   VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
   }, fence));
   VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_C(5000000000)));

   bool ok = true;
   for (unsigned g = 0; g < (shared ? GROUPS : 1); ++g)
      ok &= check(out, shared, g);

   vkDestroyFence(dev, fence, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyPipeline(dev, pipeline, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyShaderModule(dev, module, NULL);
   vkUnmapMemory(dev, memory);
   vkDestroyBuffer(dev, buffer, NULL);
   vkFreeMemory(dev, memory, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   return ok ? 0 : 1;
}
