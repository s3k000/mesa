/*
 * GPU timestamps between dispatches: their order, what they cost, and pools of
 * more than Metal's 4096.
 * SPDX-License-Identifier: MIT
 */

#include <vulkan/vulkan.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define VK(expr)                                                               \
   do {                                                                        \
      VkResult r_ = (expr);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL (line %d): %s -> %d\n", __LINE__, #expr, r_);   \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define DISPATCHES 200u
#define LARGE      10000u

int
main(void)
{
   int wrong = 0;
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
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   const float priority = 1, tick = props.limits.timestampPeriod;
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE};
   VkDevice dev;
   VK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
         .pQueuePriorities = &priority}}, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   VkBuffer buf;
   VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 256,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}, NULL, &buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, buf, &mr);
   uint32_t type = 0;
   while (!(mr.memoryTypeBits & (1u << type)))
      type++;
   VkDeviceMemory mem;
   VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = type}, NULL, &mem));
   VK(vkBindBufferMemory(dev, buf, mem, 0));

   static uint32_t code[4096];
   FILE *f = fopen("timestamps.comp.spv", "rb");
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
         0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
         NULL}}, NULL, &dsl));
   VkPipelineLayout layout;
   VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         VK_SHADER_STAGE_COMPUTE_BIT, 0, 4}}, NULL, &layout));
   VkPipeline pipe;
   VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1,
      &(VkComputePipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module,
                   .pName = "main"},
         .layout = layout}, NULL, &pipe));
   VkDescriptorPool dp;
   VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize){
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}}, NULL, &dp));
   VkDescriptorSet ds;
   VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl}, &ds));
   vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &(VkDescriptorBufferInfo){buf, 0, 256}}, 0, NULL);
   VkCommandPool pool;
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));
   VkQueryPool qp;
   VK(vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = LARGE}, NULL, &qp));

   /* None between the dispatches, those of the pipe's top, and of its end.
    * The first is a warm-up. */
   static const struct {
      const char *name; VkPipelineStageFlags2 stage; uint32_t rounds;
   } runs[] = {
      {"warm-up", VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 64},
      {"none", 0, 64},
      {"top", VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 64},
      {"end", VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 64},
      {"end, 4096 rounds", VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 4096},
   };
   static uint64_t t[LARGE];
   for (unsigned r = 0; r < 5; r++) {
      const uint32_t first = LARGE - DISPATCHES - 2;
      VkCommandBuffer cmd;
      VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool, .commandBufferCount = 1}, &cmd));
      VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      vkCmdResetQueryPool(cmd, qp, 0, LARGE);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                              &ds, 0, NULL);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4,
                         &runs[r].rounds);
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, first);
      for (uint32_t i = 0; i < DISPATCHES; i++) {
         vkCmdDispatch(cmd, 1, 1, 1);
         vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                              &(VkMemoryBarrier){
                                 .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                 .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                 .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT},
                              0, NULL, 0, NULL);
         if (runs[r].stage)
            vkCmdWriteTimestamp2(cmd, runs[r].stage, qp, first + 1 + i);
      }
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp,
                           LARGE - 1);
      VK(vkEndCommandBuffer(cmd));
      VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
         .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
      VK(vkQueueWaitIdle(queue));
      uint32_t back = 0, same = 0;
      if (runs[r].stage) {
         VK(vkGetQueryPoolResults(dev, qp, first, DISPATCHES + 2, sizeof(t), t,
                                  8, VK_QUERY_RESULT_64_BIT));
         for (uint32_t i = 1; i < DISPATCHES + 2; i++) {
            back += t[i] < t[i - 1];
            same += t[i] == t[i - 1];
         }
      } else {
         VK(vkGetQueryPoolResults(dev, qp, first, 1, 8, &t[0], 8,
                                  VK_QUERY_RESULT_64_BIT));
         VK(vkGetQueryPoolResults(dev, qp, LARGE - 1, 1, 8,
                                  &t[DISPATCHES + 1], 8, VK_QUERY_RESULT_64_BIT));
      }
      for (uint32_t i = 1; runs[r].stage && i < DISPATCHES + 2; i++)
         if (t[i] < t[i - 1])
            printf("  at %u: %llx after %llx\n", i, (unsigned long long)t[i],
                   (unsigned long long)t[i - 1]);
      printf("%-17s %7.3f ms, %u go back, %u the same\n", runs[r].name,
             (double)(t[DISPATCHES + (runs[r].stage ? 0 : 1)] - t[0]) * tick *
                1e-6,
             back, same);
      if (t[DISPATCHES + 1] <= t[0] ||
          back || same)
         wrong++;
   }
   printf(wrong ? "%d wrong\n" : "PASS\n", wrong);
   return wrong != 0;
}
