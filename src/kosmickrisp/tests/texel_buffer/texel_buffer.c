/*
 * Texel buffer views of the largest buffer, longer than Metal's textures are.
 * SPDX-License-Identifier: MIT
 *
 * Each view has to be whole up to its last element, and its size in the
 * shader has to be what can be read.
 */

#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VK(expr)                                                               \
   do {                                                                        \
      VkResult r_ = (expr);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL (line %d): %s -> %d\n", __LINE__, #expr, r_);   \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mem_props;

static VkBuffer
buffer(VkDeviceSize size, VkMemoryPropertyFlags want, void **map,
       VkDeviceAddress *addr)
{
   VkBuffer b;
   const VkBufferCreateInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VK(vkCreateBuffer(dev, &bi, NULL, &b));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, b, &mr);
   uint32_t type = 0;
   while (type < mem_props.memoryTypeCount &&
          (!(mr.memoryTypeBits & (1u << type)) ||
           (mem_props.memoryTypes[type].propertyFlags & want) != want))
      type++;
   const VkMemoryAllocateFlagsInfo fi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &fi,
      .allocationSize = mr.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory mem;
   const VkResult r = vkAllocateMemory(dev, &ai, NULL, &mem);
   if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
      printf("SKIP: no %llu bytes\n", (unsigned long long)size);
      exit(77);
   }
   VK(r);
   VK(vkBindBufferMemory(dev, b, mem, 0));
   if (map)
      VK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, map));
   if (addr) {
      const VkBufferDeviceAddressInfo di = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b};
      *addr = vkGetBufferDeviceAddress(dev, &di);
   }
   return b;
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ii = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK(vkCreateInstance(&ii, NULL, &instance));
   uint32_t one = 1;
   VkPhysicalDevice pdev;
   vkEnumeratePhysicalDevices(instance, &one, &pdev);
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   VkPhysicalDeviceVulkan13Properties p13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p13};
   vkGetPhysicalDeviceProperties2(pdev, &p2);
   printf("limit %u elements, buffers of %llu bytes\n",
          p2.properties.limits.maxTexelBufferElements,
          (unsigned long long)p13.maxBufferSize);

   /* As much as there is, but no more than a little over 4 GiB */
   const uint64_t whole = p13.maxBufferSize < (4ull << 30) + 4096
                             ? p13.maxBufferSize & ~4095ull
                             : (4ull << 30) + 4096;

   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
      .features.robustBufferAccess = VK_TRUE,
   };
   const float priority = 1;
   const VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qi,
   };
   VK(vkCreateDevice(pdev, &di, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   uint32_t *out;
   VkDeviceAddress out_addr;
   buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, (void **)&out, &out_addr);
   VkBuffer big =
      buffer(whole, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, NULL, NULL);

   static uint32_t code[4096];
   FILE *f = fopen("texel_buffer.comp.spv", "rb");
   if (!f)
      return 2;
   const size_t bytes = fread(code, 1, sizeof(code), f);
   fclose(f);
   VkShaderModule module;
   VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes, .pCode = code}, NULL, &module));
   VkDescriptorSetLayout dsl;
   VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding){
         0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, NULL}}, NULL, &dsl));
   VkPipelineLayout layout;
   VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         VK_SHADER_STAGE_COMPUTE_BIT, 0, 8}}, NULL, &layout));
   VkPipeline pipe;
   VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1,
      &(VkComputePipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module,
                   .pName = "main"},
         .layout = layout}, NULL, &pipe));
   VkCommandPool pool;
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

   /* The size of a texel, its components, how many of Metal's texels make it,
    * and their size */
   static const struct {
      const char *name; VkFormat format; uint32_t size, comps, parts, part;
   } formats[] = {
      {"R8", VK_FORMAT_R8_UINT, 1, 1, 1, 1},
      {"R32", VK_FORMAT_R32_UINT, 4, 1, 1, 4},
      {"RGBA32", VK_FORMAT_R32G32B32A32_UINT, 16, 4, 1, 16},
      {"RGB32", VK_FORMAT_R32G32B32_UINT, 12, 3, 3, 4},
      {"RGB8", VK_FORMAT_R8G8B8_UINT, 3, 3, 3, 1},
   };
   int wrong = 0;
   for (unsigned i = 0; i < 5; i++) {
      VkFormatProperties fp;
      vkGetPhysicalDeviceFormatProperties(pdev, formats[i].format, &fp);
      if (!(fp.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT))
         continue;
      const uint32_t size = formats[i].size, part = formats[i].part;
      for (unsigned k = 0; k < 4; k++) {
         /* At the start and one texel on, to near the end and all of it */
         const uint64_t offset = k & 1 ? size : 0;
         const uint64_t elements =
            (whole - offset - (k & 2 ? 0 : 4096)) / size;
         const uint64_t first = offset % 16 / part;
         uint64_t most = UINT32_MAX / part;
         most = most < 1u << 28 ? most : 1u << 28;
         const uint64_t fit = (most - first) / formats[i].parts;
         const uint64_t expect = elements < fit ? elements : fit;

         VkBufferView view;
         const VkResult made = vkCreateBufferView(dev, &(VkBufferViewCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .buffer = big, .format = formats[i].format, .offset = offset,
            .range = elements * size}, NULL, &view);
         if (made != VK_SUCCESS) {
            printf("%s %u: no view, %d\n", formats[i].name, k, made);
            wrong++;
            continue;
         }
         VkDescriptorPool dp;
         VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1, .poolSizeCount = 1,
            .pPoolSizes = &(VkDescriptorPoolSize){
               VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1}}, NULL, &dp));
         VkDescriptorSet ds;
         VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dp, .descriptorSetCount = 1,
            .pSetLayouts = &dsl}, &ds));
         vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            .pTexelBufferView = &view}, 0, NULL);

         memset(out, 0xee, 64);
         VkCommandBuffer cmd;
         VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool, .commandBufferCount = 1}, &cmd));
         VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
         /* All bytes alike around the last element that is to be read */
         const uint64_t last = offset + (expect - 1) * size;
         const uint64_t at = (last & ~3ull) - 64;
         vkCmdFillBuffer(cmd, big, at, whole - at < 128 ? whole - at : 128,
                         0x5a5a5a5au);
         const VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT};
         vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                              NULL, 0, NULL);
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                                 1, &ds, 0, NULL);
         vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8,
                            &out_addr);
         vkCmdDispatch(cmd, 1, 1, 1);
         vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0,
                              NULL);
         VK(vkEndCommandBuffer(cmd));
         VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
            .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
         VK(vkQueueWaitIdle(queue));

         /* std430: the size, then the vectors at 16 and 32 */
         const uint32_t comps = formats[i].comps;
         const uint32_t value = size / comps == 1 ? 0x5a : 0x5a5a5a5a;
         const uint32_t *t = out + 4, *past = out + 8;
         bool ok = out[0] == (uint32_t)expect;
         for (uint32_t c = 0; c < 4; c++) {
            ok &= t[c] == (c < comps ? value : c == 3);
            ok &= past[c] == 0 || (c == 3 && past[c] == 1);
         }
         printf("%-6s %u: %u elements, last %x %x %x %x, past it %x %x %x %x: %s\n",
                formats[i].name, k, out[0], t[0], t[1], t[2], t[3], past[0],
                past[1], past[2], past[3], ok ? "ok" : "WRONG");
         wrong += !ok;
         vkDestroyDescriptorPool(dev, dp, NULL);
         vkDestroyBufferView(dev, view, NULL);
      }
   }
   printf(wrong ? "%d wrong\n" : "PASS\n", wrong);
   return wrong != 0;
}
