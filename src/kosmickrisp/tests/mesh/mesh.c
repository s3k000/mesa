// SPDX-License-Identifier: MIT
// Usage: ./run.sh [direct|indirect|count|count-skip|task]
// Each case runs as a separate process in the shader build directory.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define W 256
#define H 256

static int
check(const char *what, VkResult result)
{
   if (result != VK_SUCCESS)
      fprintf(stderr, "%s failed (%d)\n", what, result);
   return result != VK_SUCCESS;
}

static VkShaderModule
module(VkDevice device, const char *name)
{
   FILE *file = fopen(name, "rb");
   if (!file) {
      perror(name);
      return VK_NULL_HANDLE;
   }
   long size;
   if (fseek(file, 0, SEEK_END) || (size = ftell(file)) <= 0 || size % 4 ||
       fseek(file, 0, SEEK_SET)) {
      fclose(file);
      return VK_NULL_HANDLE;
   }
   uint32_t *words = malloc(size);
   VkShaderModule shader = VK_NULL_HANDLE;
   if (words && fread(words, 1, size, file) == (size_t)size) {
      VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = words,
      };
      if (check(name, vkCreateShaderModule(device, &info, NULL, &shader)))
         shader = VK_NULL_HANDLE;
   }
   free(words);
   fclose(file);
   return shader;
}

/* Vulkan 1.3, a graphics queue and the features used by this case.
 * Respect the loader's device selection, including software drivers. */
static int
select_queue(VkPhysicalDevice gpu, int task, int indirect, int count, uint32_t *family)
{
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(gpu, &props);
   if (props.apiVersion < VK_API_VERSION_1_3 || (indirect && props.limits.maxDrawIndirectCount < 2))
      return 0;
   uint32_t n = 0;
   if (check("count extensions", vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, NULL)))
      return -1;
   if (!n)
      return 0;
   VkExtensionProperties *extensions = calloc(n, sizeof(*extensions));
   if (!extensions)
      return -1;
   VkResult result = vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, extensions);
   int present = 0;
   if (result == VK_SUCCESS) {
      for (uint32_t i = 0; i < n; ++i)
         present |= !strcmp(extensions[i].extensionName, VK_EXT_MESH_SHADER_EXTENSION_NAME);
   }
   free(extensions);
   if (check("enumerate extensions", result))
      return -1;
   if (!present)
      return 0;

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
   };
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &mesh,
   };
   VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &v12,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &v13,
   };
   vkGetPhysicalDeviceFeatures2(gpu, &features);
   if (!mesh.meshShader || (task && !mesh.taskShader) ||
       (indirect && !features.features.multiDrawIndirect) || (count && !v12.drawIndirectCount) ||
       !v13.dynamicRendering || !v13.synchronization2)
      return 0;

   vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
   VkQueueFamilyProperties *queues = calloc(n, sizeof(*queues));
   if (!queues)
      return -1;
   vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, queues);
   uint32_t i = 0;
   while (i < n && !(queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      i++;
   free(queues);
   if (i == n)
      return 0;
   printf("Device: %s\n", props.deviceName);
   *family = i;
   return 1;
}

/* Vertices lie on integer coordinates. The two sloping edges have even
 * slopes, so no pixel centre lies on an edge. Use doubled coordinates. */
static int
compare(const uint8_t *pixels, int task, int skip)
{
   unsigned errors = 0;
   for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
         int left = task && x < W / 2;
         int centre = task ? (left ? W / 4 : 3 * W / 4) : W / 2;
         int dx = abs(2 * x + 1 - 2 * centre);
         int inside = !skip && y >= H / 8 && (task ? 4 : 2) * dx < 2 * (7 * H / 8) - (2 * y + 1);
         uint8_t expected[4] = { 0, inside && left ? 255 : 0, inside && !left ? 255 : 0, 255 };
         const uint8_t *actual = pixels + 4 * (y * W + x);
         if (!memcmp(expected, actual, 4))
            continue;
         if (++errors == 1)
            fprintf(stderr, "first difference at %d,%d: BGRA %u,%u,%u,%u, expected %u,%u,%u,%u\n",
                    x, y, actual[0], actual[1], actual[2], actual[3], expected[0], expected[1],
                    expected[2], expected[3]);
      }
   }
   printf("%u of %u pixels differ\n", errors, W * H);
   return errors != 0;
}

int
main(int argc, char **argv)
{
   if (argc != 2)
      return 2;
   const char *mode = argv[1];
   int task_mode = !strcmp(mode, "task");
   int indirect = !task_mode && strcmp(mode, "direct") != 0;
   int count_mode = !strcmp(mode, "count") || !strcmp(mode, "count-skip");
   int skip = !strcmp(mode, "count-skip");
   if (indirect && !count_mode && strcmp(mode, "indirect"))
      return 2;
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "mesh-draw",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VkResult result = vkCreateInstance(&instance_info, NULL, &instance);
   if (result == VK_ERROR_INCOMPATIBLE_DRIVER) {
      puts("SKIP: no compatible Vulkan driver");
      return 77;
   }
   if (check("vkCreateInstance", result))
      return 1;
   uint32_t count = 0;
   if (check("count devices", vkEnumeratePhysicalDevices(instance, &count, NULL)))
      return 1;
   if (!count) {
      vkDestroyInstance(instance, NULL);
      puts("SKIP: no Vulkan device");
      return 77;
   }
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   if (!devices ||
       check("enumerate devices", vkEnumeratePhysicalDevices(instance, &count, devices)))
      return 1;
   VkPhysicalDevice physical = VK_NULL_HANDLE;
   uint32_t family = 0;
   for (uint32_t i = 0; i < count; ++i) {
      int found = select_queue(devices[i], task_mode, indirect, count_mode, &family);
      if (found < 0)
         return 1;
      if (found) {
         physical = devices[i];
         break;
      }
   }
   free(devices);
   if (!physical) {
      vkDestroyInstance(instance, NULL);
      printf("SKIP: no device with the required Vulkan 1.3 mesh features for %s\n", mode);
      return 77;
   }

   float priority = 1.0f;
   VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan13Features features13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
      .synchronization2 = VK_TRUE,
   };
   const char *extension = VK_EXT_MESH_SHADER_EXTENSION_NAME;
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .taskShader = task_mode,
      .meshShader = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features features12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .drawIndirectCount = count_mode,
      .pNext = &mesh,
   };
   VkPhysicalDeviceFeatures enabled = { .multiDrawIndirect = indirect };
   features13.pNext = &features12;
   VkDeviceCreateInfo device_info = {
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features13,
      .pEnabledFeatures = &enabled,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
   };
   VkDevice device;
   if (check("vkCreateDevice", vkCreateDevice(physical, &device_info, NULL, &device)))
      return 1;
   VkQueue queue;
   vkGetDeviceQueue(device, family, 0, &queue);

   /* The image and the buffer it is copied into. */
   VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = { W, H, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImage image;
   if (check("vkCreateImage", vkCreateImage(device, &image_info, NULL, &image)))
      return 1;
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(device, image, &req);
   VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
   };
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(physical, &mem);
   alloc.memoryTypeIndex = __builtin_ctz(req.memoryTypeBits);
   VkDeviceMemory image_memory;
   if (check("vkAllocateMemory for the image",
             vkAllocateMemory(device, &alloc, NULL, &image_memory)) ||
       check("vkBindImageMemory", vkBindImageMemory(device, image, image_memory, 0)))
      return 1;
   VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = image_info.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView view;
   if (check("vkCreateImageView", vkCreateImageView(device, &view_info, NULL, &view)))
      return 1;

   /* Two padded dispatches. Only the second draws, so both the offset and
    * the stride must be respected. The final word is the optional draw count. */
   const VkDeviceSize args_offset = W * H * 4 + 16;
   uint32_t args[] = { 0, 1, 1, 0, 1, 1, 1, 0, skip ? 1u : 2u };
   VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = args_offset + sizeof(args),
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   VkBuffer buffer;
   if (check("vkCreateBuffer", vkCreateBuffer(device, &buffer_info, NULL, &buffer)))
      return 1;
   vkGetBufferMemoryRequirements(device, buffer, &req);
   alloc.allocationSize = req.size;
   VkMemoryPropertyFlags needed =
       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
   for (alloc.memoryTypeIndex = 0; alloc.memoryTypeIndex < mem.memoryTypeCount;
        ++alloc.memoryTypeIndex)
      if ((req.memoryTypeBits & (1u << alloc.memoryTypeIndex)) &&
          (mem.memoryTypes[alloc.memoryTypeIndex].propertyFlags & needed) == needed)
         break;
   if (alloc.memoryTypeIndex == mem.memoryTypeCount)
      return 1;
   VkDeviceMemory buffer_memory;
   if (check("vkAllocateMemory for the buffer",
             vkAllocateMemory(device, &alloc, NULL, &buffer_memory)) ||
       check("vkBindBufferMemory", vkBindBufferMemory(device, buffer, buffer_memory, 0)))
      return 1;

   /* The pipeline. */
   VkShaderModule vert = module(device, task_mode ? "payload.mesh.spv" : "triangle.mesh.spv");
   VkShaderModule frag = module(device, "triangle.frag.spv");
   VkShaderModule task = task_mode ? module(device, "emit.task.spv") : VK_NULL_HANDLE;
   if (!vert || !frag || (task_mode && !task))
      return 1;
   VkPipelineLayoutCreateInfo layout_info = { .sType =
                                                  VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
   VkPipelineLayout layout;
   if (check("vkCreatePipelineLayout", vkCreatePipelineLayout(device, &layout_info, NULL, &layout)))
      return 1;
   VkPipelineShaderStageCreateInfo stages[3] = {
      { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_MESH_BIT_EXT,
        vert, "main", NULL },
      { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
        frag, "main", NULL },
      { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_TASK_BIT_EXT,
        task, "main", NULL },
   };
   VkViewport viewport = { 0, 0, W, H, 0, 1 };
   VkRect2D scissor = { { 0, 0 }, { W, H } };
   VkPipelineViewportStateCreateInfo viewport_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   VkPipelineRasterizationStateCreateInfo raster = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState blend_attachment = { .colorWriteMask = 0xf };
   VkPipelineColorBlendStateCreateInfo blend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend_attachment,
   };
   VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &image_info.format,
   };
   VkGraphicsPipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = task_mode ? 3 : 2,
      .pStages = stages,
      .pViewportState = &viewport_state,
      .pRasterizationState = &raster,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blend,
      .layout = layout,
   };
   VkPipeline pipeline;
   if (check("vkCreateGraphicsPipelines",
             vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, NULL, &pipeline)))
      return 1;

   /* The commands. */
   VkCommandPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                         .queueFamilyIndex = family };
   VkCommandPool pool;
   if (check("vkCreateCommandPool", vkCreateCommandPool(device, &pool_info, NULL, &pool)))
      return 1;
   VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   if (check("vkAllocateCommandBuffers", vkAllocateCommandBuffers(device, &cmd_info, &cmd)))
      return 1;
   VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &begin)))
      return 1;
   if (indirect) {
      /* Produce the dispatch data on the queue, including the draw count. */
      vkCmdUpdateBuffer(cmd, buffer, args_offset, sizeof(args), args);
      VkMemoryBarrier2 ready = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
      };
      VkDependencyInfo sync = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &ready,
      };
      vkCmdPipelineBarrier2(cmd, &sync);
   }
   VkImageMemoryBarrier2 to_attachment = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = image,
      .subresourceRange = view_info.subresourceRange,
   };
   VkDependencyInfo dependency = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_attachment,
   };
   vkCmdPipelineBarrier2(cmd, &dependency);
   VkRenderingAttachmentInfo colour = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = { 0.0f, 0.0f, 0.0f, 1.0f },
   };
   VkRenderingInfo rendering_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = scissor,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &colour,
   };
   vkCmdBeginRendering(cmd, &rendering_info);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   if (count_mode) {
      PFN_vkCmdDrawMeshTasksIndirectCountEXT draw =
          (PFN_vkCmdDrawMeshTasksIndirectCountEXT)vkGetDeviceProcAddr(
              device, "vkCmdDrawMeshTasksIndirectCountEXT");
      if (!draw) {
         fprintf(stderr, "missing mesh entry point for %s\n", mode);
         return 1;
      }
      draw(cmd, buffer, args_offset, buffer, args_offset + 32, 2, 16);
   } else if (indirect) {
      PFN_vkCmdDrawMeshTasksIndirectEXT draw =
          (PFN_vkCmdDrawMeshTasksIndirectEXT)vkGetDeviceProcAddr(device,
                                                                 "vkCmdDrawMeshTasksIndirectEXT");
      if (!draw) {
         fprintf(stderr, "missing mesh entry point for %s\n", mode);
         return 1;
      }
      draw(cmd, buffer, args_offset, 2, 16);
   } else {
      PFN_vkCmdDrawMeshTasksEXT draw =
          (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(device, "vkCmdDrawMeshTasksEXT");
      if (!draw) {
         fprintf(stderr, "missing mesh entry point for %s\n", mode);
         return 1;
      }
      draw(cmd, 1, 1, 1);
   }
   vkCmdEndRendering(cmd);
   VkImageMemoryBarrier2 to_copy = to_attachment;
   to_copy.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   to_copy.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   to_copy.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   to_copy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   to_copy.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   to_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   dependency.pImageMemoryBarriers = &to_copy;
   vkCmdPipelineBarrier2(cmd, &dependency);
   VkBufferImageCopy region = {
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { W, H, 1 },
   };
   vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);
   VkMemoryBarrier2 to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   dependency.imageMemoryBarrierCount = 0;
   dependency.memoryBarrierCount = 1;
   dependency.pMemoryBarriers = &to_host;
   vkCmdPipelineBarrier2(cmd, &dependency);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)))
      return 1;

   VkFenceCreateInfo fence_info = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence;
   if (check("vkCreateFence", vkCreateFence(device, &fence_info, NULL, &fence)))
      return 1;
   VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   if (check("vkQueueSubmit", vkQueueSubmit(queue, 1, &submit, fence)) ||
       check("vkWaitForFences", vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ull)))
      return 1;

   uint8_t *pixels;
   if (check("vkMapMemory",
             vkMapMemory(device, buffer_memory, 0, VK_WHOLE_SIZE, 0, (void **)&pixels)))
      return 1;
   int failed = compare(pixels, task_mode, skip);
   vkUnmapMemory(device, buffer_memory);
   vkDestroyFence(device, fence, NULL);
   vkDestroyCommandPool(device, pool, NULL);
   vkDestroyPipeline(device, pipeline, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   if (task)
      vkDestroyShaderModule(device, task, NULL);
   vkDestroyShaderModule(device, vert, NULL);
   vkDestroyShaderModule(device, frag, NULL);
   vkDestroyImageView(device, view, NULL);
   vkDestroyImage(device, image, NULL);
   vkFreeMemory(device, image_memory, NULL);
   vkDestroyBuffer(device, buffer, NULL);
   vkFreeMemory(device, buffer_memory, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   return failed;
}
