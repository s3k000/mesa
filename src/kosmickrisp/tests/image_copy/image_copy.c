/*
 * Copies between images of other formats, compressed ones among them, and
 * between layers and depth. What went in has to come out.
 * SPDX-License-Identifier: MIT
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

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mem_props;

static VkDeviceMemory
memory(VkMemoryRequirements mr, VkMemoryPropertyFlags want)
{
   uint32_t type = 0;
   while (!(mr.memoryTypeBits & (1u << type)) ||
          (mem_props.memoryTypes[type].propertyFlags & want) != want)
      type++;
   VkDeviceMemory mem;
   VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = type}, NULL, &mem));
   return mem;
}

static VkBuffer
buffer(VkDeviceSize size, uint8_t **map)
{
   VkBuffer b;
   VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &b));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, b, &mr);
   VkDeviceMemory m = memory(mr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK(vkBindBufferMemory(dev, b, m, 0));
   VK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, (void **)map));
   return b;
}

struct img {
   VkFormat format;
   uint32_t block; /* 4 for a compressed format, else 1 */
   bool deep;      /* slices are depth, not layers */
   VkImage image;
};

static bool
image(struct img *i, uint32_t blocks, uint32_t slices)
{
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = i->deep ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
      .format = i->format,
      .extent = {blocks * i->block, blocks * i->block, i->deep ? slices : 1},
      .mipLevels = 1,
      .arrayLayers = i->deep ? 1 : slices,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImageFormatProperties fp;
   if (vkGetPhysicalDeviceImageFormatProperties(pdev, ci.format, ci.imageType,
                                                ci.tiling, ci.usage, 0, &fp))
      return false;
   VK(vkCreateImage(dev, &ci, NULL, &i->image));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, i->image, &mr);
   VK(vkBindImageMemory(dev, i->image, memory(mr, 0), 0));
   return true;
}

static void
barrier(VkCommandBuffer cmd)
{
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                        &(VkMemoryBarrier){
                           .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT |
                                            VK_ACCESS_MEMORY_WRITE_BIT |
                                            VK_ACCESS_HOST_READ_BIT},
                        0, NULL, 0, NULL);
}

static VkImageSubresourceLayers
layers(const struct img *i, uint32_t slices)
{
   return (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0,
                                     i->deep ? 1 : slices};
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
   vkEnumeratePhysicalDevices(instance, &one, &pdev);
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   const float priority = 1;
   VK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
         .pQueuePriorities = &priority}}, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);
   VkCommandPool pool;
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

   static const struct {
      const char *name;
      struct img a, b;
      uint32_t bytes; /* a texel of the one, a block of the other */
   } cases[] = {
      {"RGBA32 layers to BC6H layers", {VK_FORMAT_R32G32B32A32_UINT, 1, 0, 0},
       {VK_FORMAT_BC6H_UFLOAT_BLOCK, 4, 0, 0}, 16},
      {"BC7 layers to RGBA32 layers", {VK_FORMAT_BC7_UNORM_BLOCK, 4, 0, 0},
       {VK_FORMAT_R32G32B32A32_UINT, 1, 0, 0}, 16},
      {"RG32 layers to BC1 layers", {VK_FORMAT_R32G32_UINT, 1, 0, 0},
       {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 4, 0, 0}, 8},
      {"RGBA32 depth to BC7 layers", {VK_FORMAT_R32G32B32A32_UINT, 1, 1, 0},
       {VK_FORMAT_BC7_UNORM_BLOCK, 4, 0, 0}, 16},
      {"RGBA32 layers to BC7 depth", {VK_FORMAT_R32G32B32A32_UINT, 1, 0, 0},
       {VK_FORMAT_BC7_UNORM_BLOCK, 4, 1, 0}, 16},
      {"RGBA32 depth to BC7 depth", {VK_FORMAT_R32G32B32A32_UINT, 1, 1, 0},
       {VK_FORMAT_BC7_UNORM_BLOCK, 4, 1, 0}, 16},
      {"R32 depth to RGBA8 depth", {VK_FORMAT_R32_UINT, 1, 1, 0},
       {VK_FORMAT_R8G8B8A8_UNORM, 1, 1, 0}, 4},
   };
   enum { BLOCKS = 16, SLICES = 6, MOST = BLOCKS * BLOCKS * SLICES * 16 };
   uint8_t *in, *out, *small;
   VkBuffer ib = buffer(MOST, &in), ob = buffer(MOST, &out);
   VkBuffer sb = buffer(4096, &small);
   int wrong = 0;
   for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
      struct img a = cases[c].a, b = cases[c].b;
      if (!image(&a, BLOCKS, SLICES) || !image(&b, BLOCKS, SLICES)) {
         printf("%s: not offered\n", cases[c].name);
         continue;
      }
      /* Small updates before it move the place of the driver's own buffer. */
      for (unsigned shift = 0; shift < 4; shift++) {
         const uint32_t bytes = BLOCKS * BLOCKS * SLICES * cases[c].bytes;
         for (uint32_t i = 0; i < bytes; i++)
            in[i] = (uint8_t)(i * 31u + (i >> 8) * 7u + shift + c);
         memset(out, 0, bytes);
         VkCommandBuffer cmd;
         VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool, .commandBufferCount = 1}, &cmd));
         VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
         VkImageMemoryBarrier to[2];
         for (int i = 0; i < 2; i++)
            to[i] = (VkImageMemoryBarrier){
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
               .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
               .image = i ? b.image : a.image,
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                    VK_REMAINING_ARRAY_LAYERS}};
         vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0,
                              NULL, 2, to);
         for (unsigned i = 0; i < shift; i++)
            vkCmdUpdateBuffer(cmd, sb, i * 16, 4 + 4 * i, in);
         const VkBufferImageCopy up = {
            .imageSubresource = layers(&a, SLICES),
            .imageExtent = {BLOCKS * a.block, BLOCKS * a.block,
                            a.deep ? SLICES : 1}};
         vkCmdCopyBufferToImage(cmd, ib, a.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                &up);
         barrier(cmd);
         const VkImageCopy across = {
            .srcSubresource = layers(&a, SLICES),
            .dstSubresource = layers(&b, SLICES),
            .extent = up.imageExtent};
         vkCmdCopyImage(cmd, a.image, VK_IMAGE_LAYOUT_GENERAL, b.image,
                        VK_IMAGE_LAYOUT_GENERAL, 1, &across);
         barrier(cmd);
         const VkBufferImageCopy down = {
            .imageSubresource = layers(&b, SLICES),
            .imageExtent = {BLOCKS * b.block, BLOCKS * b.block,
                            b.deep ? SLICES : 1}};
         vkCmdCopyImageToBuffer(cmd, b.image, VK_IMAGE_LAYOUT_GENERAL, ob, 1,
                                &down);
         barrier(cmd);
         VK(vkEndCommandBuffer(cmd));
         VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
            .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
         VK(vkQueueWaitIdle(queue));
         uint32_t bad = 0;
         while (bad < bytes && in[bad] == out[bad])
            bad++;
         if (bad < bytes) {
            printf("%s, shift %u: byte %u of %u is %02x, not %02x\n",
                   cases[c].name, shift, bad, bytes, out[bad], in[bad]);
            wrong++;
         }
      }
      printf("%s: done\n", cases[c].name);
   }
   printf(wrong ? "%d wrong\n" : "PASS\n", wrong);
   return wrong != 0;
}
