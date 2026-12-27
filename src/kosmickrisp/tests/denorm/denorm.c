/*
 * DenormFlushToZero and DenormPreserve for 32-bit floats.
 * SPDX-License-Identifier: MIT
 */

#include <vulkan/vulkan.h>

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

#define ANY 0xffffffffu

static const struct {
   const char *name;
   uint32_t kept; /* what DenormPreserve gives; ANY where rounding decides */
} results[] = {
   {"-a", 0x80000003}, {"abs(b)", 5}, {"-(-a)", 3}, {"a + abs(b)", 8},
   {"a - b", 8}, {"normal * 0.25", 0x00200000}, {"min", 3}, {"max", 3},
   {"clamp", 3}, {"mix", ANY}, {"fma", 3}, {"dot", 6}, {"subgroupAdd", 3},
   {"subgroupMin", 3}, {"subgroupInclusiveMax", 3}, {"length", ANY},
   {"atomicAdd", 3},
};
#define COUNT (sizeof(results) / sizeof(results[0]))

static VkDevice dev;
static VkQueue queue;
static VkDescriptorSetLayout dsl;
static VkPipelineLayout layout;
static VkDescriptorSet ds;
static VkCommandPool pool;

static void
run(const char *file)
{
   static uint32_t code[16384];
   FILE *f = fopen(file, "rb");
   if (!f) {
      fprintf(stderr, "%s is not here\n", file);
      exit(2);
   }
   const size_t bytes = fread(code, 1, sizeof(code), f);
   fclose(f);
   VkShaderModule module;
   VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes, .pCode = code}, NULL, &module));
   VkPipeline pipe;
   VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1,
      &(VkComputePipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module,
                   .pName = "main"},
         .layout = layout}, NULL, &pipe));
   VkCommandBuffer cmd;
   VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1}, &cmd));
   VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                           &ds, 0, NULL);
   vkCmdDispatch(cmd, 1, 1, 1);
   const VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
   VK(vkEndCommandBuffer(cmd));
   VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
      .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
   VK(vkQueueWaitIdle(queue));
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyShaderModule(dev, module, NULL);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   VkInstance instance;
   VK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3}}, NULL, &instance));
   uint32_t one = 1;
   VkPhysicalDevice pdev;
   vkEnumeratePhysicalDevices(instance, &one, &pdev);
   VkPhysicalDeviceVulkan12Properties p12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p12};
   vkGetPhysicalDeviceProperties2(pdev, &p2);
   if (!p12.shaderDenormFlushToZeroFloat32 || !p12.shaderDenormPreserveFloat32) {
      puts("SKIP: no control over 32-bit denormals");
      return 77;
   }

   VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
      .shaderBufferFloat32Atomics = VK_TRUE,
      .shaderBufferFloat32AtomicAdd = VK_TRUE};
   const char *ext = VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME;
   const float priority = 1;
   VK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &af,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
         .pQueuePriorities = &priority},
      .enabledExtensionCount = 1, .ppEnabledExtensionNames = &ext}, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

   VkBuffer buf;
   VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 1024,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}, NULL, &buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, buf, &mr);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (!(mr.memoryTypeBits & (1u << type)) ||
          (mp.memoryTypes[type].propertyFlags & want) != want)
      type++;
   VkDeviceMemory mem;
   VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = type}, NULL, &mem));
   VK(vkBindBufferMemory(dev, buf, mem, 0));
   uint32_t *map;
   VK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&map));

   VkDescriptorSetLayoutBinding b[3];
   for (uint32_t i = 0; i < 3; i++)
      b[i] = (VkDescriptorSetLayoutBinding){
         i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
         NULL};
   VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 3, .pBindings = b}, NULL, &dsl));
   VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl}, NULL, &layout));
   VkDescriptorPool dp;
   VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize){
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}}, NULL, &dp));
   VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl}, &ds));
   for (uint32_t i = 0; i < 3; i++)
      vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
         .dstBinding = i, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &(VkDescriptorBufferInfo){buf, i * 256, 256}}, 0, NULL);

   int wrong = 0;
   for (int flush = 1; flush >= 0; flush--) {
      memset(map, 0, 1024);
      const uint32_t in[4] = {3, 0x80000005u, 1, 0x71800000u};
      memcpy(map, in, sizeof(in));
      run(flush ? "denorm.flush.spv" : "denorm.keep.spv");
      const uint32_t *r = map + 64;
      for (unsigned i = 0; i < COUNT; i++) {
         const int ok = flush ? (r[i] & 0x7fffffffu) == 0
                              : results[i].kept == ANY || r[i] == results[i].kept;
         if (!ok)
            printf("%s: %s is %08x\n", flush ? "flush" : "keep",
                   results[i].name, r[i]);
         wrong += !ok;
      }
      /* Moved, picked and taken from a vector: never changed */
      if (r[COUNT] != 3 || r[COUNT + 1] != 0x80000005u || r[COUNT + 2] != 3) {
         printf("%s: moved bits are %08x %08x %08x\n", flush ? "flush" : "keep",
                r[COUNT], r[COUNT + 1], r[COUNT + 2]);
         wrong++;
      }
   }
   printf(wrong ? "%d wrong\n" : "PASS\n", wrong);
   return wrong != 0;
}
