/*
 * Headless VK_KHR_ray_tracing_pipeline regression suite for KosmicKrisp.
 * SPDX-License-Identifier: MIT
 */

#include <vulkan/vulkan.h>

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SKIP_CODE 77
#define TIMEOUT_NS (60ull * 1000ull * 1000ull * 1000ull)

static void
die(const char *msg)
{
   fprintf(stderr, "ERROR: %s\n", msg);
   exit(1);
}

#define CHECK(cond, ...)                                                       \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__);                \
         fprintf(stderr, __VA_ARGS__);                                         \
         fprintf(stderr, "\n");                                                \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define VK_CHECK(expr)                                                         \
   do {                                                                        \
      VkResult _r = (expr);                                                    \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "VK_ERROR (%s:%d): %s -> %d\n", __FILE__, __LINE__,   \
                 #expr, (int)_r);                                              \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static uint64_t
align_up(uint64_t v, uint64_t a)
{
   return a ? ((v + a - 1u) & ~(a - 1u)) : v;
}

static bool
nearf(float a, float b, float eps)
{
   return fabsf(a - b) <= eps;
}

struct buf {
   VkBuffer handle;
   VkDeviceMemory mem;
   void *map;
   VkDeviceAddress addr;
   VkDeviceSize size;
};

struct accel {
   struct buf storage;
   VkAccelerationStructureKHR handle;
   VkDeviceAddress addr;
   VkDeviceSize size;
};

struct ctx {
   VkInstance instance;
   VkPhysicalDevice pdev;
   VkPhysicalDeviceProperties props;
   VkPhysicalDeviceMemoryProperties mem_props;
   VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props;
   VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props;
   VkDevice dev;
   uint32_t gfx_family;
   VkQueue queue;
   VkCommandPool pool;
   uint32_t scratch_align;
   bool has_pipeline_library;
   bool has_maintenance5;
   bool has_rt_maintenance1;

   PFN_vkGetAccelerationStructureBuildSizesKHR get_as_sizes;
   PFN_vkCreateAccelerationStructureKHR create_as;
   PFN_vkDestroyAccelerationStructureKHR destroy_as;
   PFN_vkGetAccelerationStructureDeviceAddressKHR get_as_addr;
   PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_as;
   PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmd_write_as_props;
   PFN_vkCmdCopyAccelerationStructureToMemoryKHR cmd_copy_as_to_mem;
   PFN_vkCmdCopyMemoryToAccelerationStructureKHR cmd_copy_mem_to_as;
   PFN_vkGetDeviceAccelerationStructureCompatibilityKHR get_as_compat;

   PFN_vkCreateRayTracingPipelinesKHR create_rt_pipelines;
   PFN_vkGetRayTracingShaderGroupHandlesKHR get_rt_handles;
   PFN_vkGetRayTracingShaderGroupStackSizeKHR get_rt_stack_size;
   PFN_vkCmdSetRayTracingPipelineStackSizeKHR cmd_set_rt_stack_size;
   PFN_vkCmdTraceRaysKHR cmd_trace_rays;
   PFN_vkCmdTraceRaysIndirectKHR cmd_trace_rays_indirect;
   PFN_vkCmdTraceRaysIndirect2KHR cmd_trace_rays_indirect2; /* optional */
};

static bool
has_ext(const VkExtensionProperties *exts, uint32_t count, const char *name)
{
   for (uint32_t i = 0; i < count; i++) {
      if (strcmp(exts[i].extensionName, name) == 0)
         return true;
   }
   return false;
}

static uint32_t
find_mem_type(const struct ctx *c, uint32_t bits, VkMemoryPropertyFlags req)
{
   for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; i++) {
      if ((bits & (1u << i)) &&
          (c->mem_props.memoryTypes[i].propertyFlags & req) == req)
         return i;
   }
   die("no suitable memory type");
   return 0;
}

static struct buf
buf_create(const struct ctx *c, VkDeviceSize size, VkBufferUsageFlags usage,
           bool host_visible)
{
   struct buf b = {0};
   b.size = size ? size : 16;
   VkBufferCreateInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = b.size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VK_CHECK(vkCreateBuffer(c->dev, &bi, NULL, &b.handle));

   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(c->dev, b.handle, &mr);

   VkMemoryPropertyFlags flags =
      host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                   : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   VkMemoryAllocateFlagsInfo afi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
                  ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
                  : 0,
   };
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = afi.flags ? &afi : NULL,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(c, mr.memoryTypeBits, flags),
   };
   VK_CHECK(vkAllocateMemory(c->dev, &ai, NULL, &b.mem));
   VK_CHECK(vkBindBufferMemory(c->dev, b.handle, b.mem, 0));

   if (host_visible) {
      VK_CHECK(vkMapMemory(c->dev, b.mem, 0, b.size, 0, &b.map));
      memset(b.map, 0, b.size);
   }
   if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
      VkBufferDeviceAddressInfo bdai = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
         .buffer = b.handle,
      };
      b.addr = vkGetBufferDeviceAddress(c->dev, &bdai);
      CHECK(b.addr != 0, "buffer device address is 0");
   }
   return b;
}

static void
buf_destroy(const struct ctx *c, struct buf *b)
{
   if (b->map)
      vkUnmapMemory(c->dev, b->mem);
   if (b->handle)
      vkDestroyBuffer(c->dev, b->handle, NULL);
   if (b->mem)
      vkFreeMemory(c->dev, b->mem, NULL);
   memset(b, 0, sizeof(*b));
}

static VkShaderModule
load_shader(const struct ctx *c, const char *path)
{
   FILE *f = fopen(path, "rb");
   CHECK(f != NULL, "cannot open shader %s", path);
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   CHECK(sz > 0 && (sz % 4) == 0, "bad shader size %ld for %s", sz, path);
   fseek(f, 0, SEEK_SET);
   uint32_t *code = malloc((size_t)sz);
   CHECK(code != NULL, "oom reading shader");
   CHECK(fread(code, 1, (size_t)sz, f) == (size_t)sz, "short read %s", path);
   fclose(f);

   VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = (size_t)sz,
      .pCode = code,
   };
   VkShaderModule mod;
   VK_CHECK(vkCreateShaderModule(c->dev, &ci, NULL, &mod));
   free(code);
   return mod;
}

static VkCommandBuffer
cmd_begin(const struct ctx *c)
{
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = c->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   VK_CHECK(vkAllocateCommandBuffers(c->dev, &ai, &cmd));
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
   return cmd;
}

static void
cmd_mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage,
                VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                VkAccessFlags2 dst_access);

static void
cmd_submit_wait(const struct ctx *c, VkCommandBuffer cmd)
{
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT,
                   VK_ACCESS_2_HOST_READ_BIT);
   VK_CHECK(vkEndCommandBuffer(cmd));
   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   VK_CHECK(vkCreateFence(c->dev, &fci, NULL, &fence));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VK_CHECK(vkQueueSubmit(c->queue, 1, &si, fence));
   VK_CHECK(vkWaitForFences(c->dev, 1, &fence, VK_TRUE, TIMEOUT_NS));
   vkDestroyFence(c->dev, fence, NULL);
   vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
}

static void
cmd_mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage,
                VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                VkAccessFlags2 dst_access)
{
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
}

static void
check_extension_toggle(bool expect_present)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName =
         expect_present ? "kosm-rt-default-on" : "kosm-rt-kill-switch",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance = VK_NULL_HANDLE;
   VK_CHECK(vkCreateInstance(&ici, NULL, &instance));

   uint32_t dev_count = 0;
   VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, NULL));
   if (dev_count == 0) {
      vkDestroyInstance(instance, NULL);
      exit(SKIP_CODE);
   }
   VkPhysicalDevice *devs = calloc(dev_count, sizeof(*devs));
   VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, devs));

   bool checked_any = false;
   for (uint32_t i = 0; i < dev_count; i++) {
      VkPhysicalDeviceDriverProperties dp = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 p2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &dp,
      };
      vkGetPhysicalDeviceProperties2(devs[i], &p2);
      if (dp.driverID != VK_DRIVER_ID_MESA_KOSMICKRISP)
         continue;

      uint32_t ec = 0;
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, NULL);
      VkExtensionProperties *exts = calloc(ec, sizeof(*exts));
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, exts);

      bool has_pos_fetch =
         has_ext(exts, ec, VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
      bool has_rtp =
         has_ext(exts, ec, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
      bool has_plib =
         has_ext(exts, ec, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
      free(exts);

      if (expect_present) {
         /* Default-on applies to Apple10+ RT v2 devices (identified by
          * KHR_ray_tracing_position_fetch being advertised). */
         if (!has_pos_fetch)
            continue;
         CHECK(has_rtp,
               "device %s did not advertise VK_KHR_ray_tracing_pipeline by default",
               p2.properties.deviceName);
         CHECK(has_plib,
               "device %s did not advertise VK_KHR_pipeline_library by default",
               p2.properties.deviceName);
      } else {
         CHECK(!has_rtp,
               "device %s advertised VK_KHR_ray_tracing_pipeline with KK_KOSM_RT_PIPELINE=0",
               p2.properties.deviceName);
         CHECK(!has_plib,
               "device %s advertised VK_KHR_pipeline_library with KK_KOSM_RT_PIPELINE=0",
               p2.properties.deviceName);
      }
      checked_any = true;
   }
   free(devs);
   vkDestroyInstance(instance, NULL);
   if (!checked_any)
      exit(SKIP_CODE);
   if (expect_present)
      puts("default-on verification OK (KHR_ray_tracing_pipeline & KHR_pipeline_library advertised)");
   else
      puts("kill-switch verification OK (KHR_ray_tracing_pipeline & KHR_pipeline_library hidden)");
}

static void
ctx_init(struct ctx *c)
{
   memset(c, 0, sizeof(*c));
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "kosm-rt-pipeline",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VK_CHECK(vkCreateInstance(&ici, NULL, &c->instance));

   uint32_t dev_count = 0;
   VK_CHECK(vkEnumeratePhysicalDevices(c->instance, &dev_count, NULL));
   if (dev_count == 0) {
      fprintf(stderr, "No Vulkan physical devices\n");
      exit(SKIP_CODE);
   }
   VkPhysicalDevice *devs = calloc(dev_count, sizeof(*devs));
   VK_CHECK(vkEnumeratePhysicalDevices(c->instance, &dev_count, devs));

   bool found = false;
   for (uint32_t i = 0; i < dev_count; i++) {
      VkPhysicalDeviceDriverProperties dp = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 dp2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &dp,
      };
      vkGetPhysicalDeviceProperties2(devs[i], &dp2);
      if (dp.driverID != VK_DRIVER_ID_MESA_KOSMICKRISP)
         continue;

      uint32_t ec = 0;
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, NULL);
      VkExtensionProperties *exts = calloc(ec, sizeof(*exts));
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, exts);

      bool ok = has_ext(exts, ec, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                has_ext(exts, ec, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) &&
                has_ext(exts, ec, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
      bool plib = has_ext(exts, ec, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
      bool m5 = has_ext(exts, ec, VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
      bool rm1 = has_ext(exts, ec, VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
      free(exts);
      if (!ok)
         continue;

      VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      };
      VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtpf = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
         .pNext = &asf,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
         .pNext = &rtpf,
      };
      VkPhysicalDeviceVulkan13Features f13 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
         .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 f2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = &f13,
      };
      vkGetPhysicalDeviceFeatures2(devs[i], &f2);
      if (!asf.accelerationStructure || !rtpf.rayTracingPipeline ||
          !rtpf.rayTracingPipelineTraceRaysIndirect ||
          !f12.bufferDeviceAddress || !f13.synchronization2)
         continue;

      c->pdev = devs[i];
      c->has_pipeline_library = plib;
      c->has_maintenance5 = m5;
      c->has_rt_maintenance1 = rm1;
      found = true;
      break;
   }
   free(devs);
   if (!found) {
      fprintf(stderr, "No physical device advertising VK_KHR_ray_tracing_pipeline\n");
      exit(SKIP_CODE);
   }

   c->as_props.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
   c->rt_props.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
   c->rt_props.pNext = &c->as_props;
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &c->rt_props,
   };
   vkGetPhysicalDeviceProperties2(c->pdev, &p2);
   c->props = p2.properties;
   c->scratch_align =
      c->as_props.minAccelerationStructureScratchOffsetAlignment
         ? c->as_props.minAccelerationStructureScratchOffsetAlignment
         : 256u;
   vkGetPhysicalDeviceMemoryProperties(c->pdev, &c->mem_props);

   CHECK(c->rt_props.shaderGroupHandleSize > 0, "shaderGroupHandleSize == 0");
   CHECK(c->rt_props.shaderGroupBaseAlignment >= c->rt_props.shaderGroupHandleSize,
         "bad shaderGroupBaseAlignment");
   CHECK(c->rt_props.maxRayRecursionDepth >= 2,
         "maxRayRecursionDepth %u < 2", c->rt_props.maxRayRecursionDepth);

   printf("Device: %s (handleSize=%u, baseAlign=%u, handleAlign=%u, maxRec=%u, maxStride=%u, plib=%d)\n",
          c->props.deviceName, c->rt_props.shaderGroupHandleSize,
          c->rt_props.shaderGroupBaseAlignment,
          c->rt_props.shaderGroupHandleAlignment,
          c->rt_props.maxRayRecursionDepth,
          c->rt_props.maxShaderGroupStride, c->has_pipeline_library);

   uint32_t qfc = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(c->pdev, &qfc, NULL);
   VkQueueFamilyProperties *qfp = calloc(qfc, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(c->pdev, &qfc, qfp);
   c->gfx_family = UINT32_MAX;
   for (uint32_t i = 0; i < qfc; i++) {
      if ((qfp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
          (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
         c->gfx_family = i;
         break;
      }
   }
   free(qfp);
   CHECK(c->gfx_family != UINT32_MAX, "no graphics+compute queue family");

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = c->gfx_family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };

   const char *exts[8];
   uint32_t ext_count = 0;
   exts[ext_count++] = VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME;
   exts[ext_count++] = VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME;
   exts[ext_count++] = VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
   if (c->has_pipeline_library)
      exts[ext_count++] = VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME;
   if (c->has_maintenance5)
      exts[ext_count++] = VK_KHR_MAINTENANCE_5_EXTENSION_NAME;
   if (c->has_rt_maintenance1)
      exts[ext_count++] = VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME;

   VkPhysicalDeviceMaintenance5FeaturesKHR m5f = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR,
      .maintenance5 = VK_TRUE,
   };
   VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rm1f = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
      .pNext = c->has_maintenance5 ? &m5f : NULL,
      .rayTracingMaintenance1 = VK_TRUE,
      .rayTracingPipelineTraceRaysIndirect2 = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = c->has_rt_maintenance1 ? (void *)&rm1f : rm1f.pNext,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtpf = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
      .pNext = &asf,
      .rayTracingPipeline = VK_TRUE,
      .rayTracingPipelineTraceRaysIndirect = VK_TRUE,
      .rayTraversalPrimitiveCulling = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &rtpf,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ext_count,
      .ppEnabledExtensionNames = exts,
   };
   VK_CHECK(vkCreateDevice(c->pdev, &dci, NULL, &c->dev));
   vkGetDeviceQueue(c->dev, c->gfx_family, 0, &c->queue);

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = c->gfx_family,
   };
   VK_CHECK(vkCreateCommandPool(c->dev, &cpci, NULL, &c->pool));

#define LOAD(field, name)                                                      \
   do {                                                                        \
      c->field = (PFN_##name)vkGetDeviceProcAddr(c->dev, #name);               \
      CHECK(c->field != NULL, "missing " #name);                               \
   } while (0)
   LOAD(get_as_sizes, vkGetAccelerationStructureBuildSizesKHR);
   LOAD(create_as, vkCreateAccelerationStructureKHR);
   LOAD(destroy_as, vkDestroyAccelerationStructureKHR);
   LOAD(get_as_addr, vkGetAccelerationStructureDeviceAddressKHR);
   LOAD(cmd_build_as, vkCmdBuildAccelerationStructuresKHR);
   LOAD(cmd_write_as_props, vkCmdWriteAccelerationStructuresPropertiesKHR);
   LOAD(cmd_copy_as_to_mem, vkCmdCopyAccelerationStructureToMemoryKHR);
   LOAD(cmd_copy_mem_to_as, vkCmdCopyMemoryToAccelerationStructureKHR);
   LOAD(get_as_compat, vkGetDeviceAccelerationStructureCompatibilityKHR);
   LOAD(create_rt_pipelines, vkCreateRayTracingPipelinesKHR);
   LOAD(get_rt_handles, vkGetRayTracingShaderGroupHandlesKHR);
   LOAD(get_rt_stack_size, vkGetRayTracingShaderGroupStackSizeKHR);
   LOAD(cmd_set_rt_stack_size, vkCmdSetRayTracingPipelineStackSizeKHR);
   LOAD(cmd_trace_rays, vkCmdTraceRaysKHR);
   LOAD(cmd_trace_rays_indirect, vkCmdTraceRaysIndirectKHR);
   if (c->has_rt_maintenance1)
      LOAD(cmd_trace_rays_indirect2, vkCmdTraceRaysIndirect2KHR);
#undef LOAD
}

static void
ctx_fini(struct ctx *c)
{
   if (c->dev) {
      vkDeviceWaitIdle(c->dev);
      if (c->pool)
         vkDestroyCommandPool(c->dev, c->pool, NULL);
      vkDestroyDevice(c->dev, NULL);
   }
   if (c->instance)
      vkDestroyInstance(c->instance, NULL);
}

static struct accel
as_build_geoms(const struct ctx *c, VkAccelerationStructureTypeKHR type,
               uint32_t geom_count,
               const VkAccelerationStructureGeometryKHR *geoms,
               const VkAccelerationStructureBuildRangeInfoKHR *ranges)
{
   uint32_t *counts = calloc(geom_count ? geom_count : 1, sizeof(uint32_t));
   for (uint32_t i = 0; i < geom_count; i++)
      counts[i] = ranges[i].primitiveCount;

   VkAccelerationStructureBuildGeometryInfoKHR bgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = geom_count,
      .pGeometries = geom_count ? geoms : NULL,
   };
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   c->get_as_sizes(c->dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                   &bgi, geom_count ? counts : NULL, &sizes);
   free(counts);

   struct accel a = {0};
   a.size = sizes.accelerationStructureSize;
   a.storage = buf_create(c, a.size + 256,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          false);
   VkAccelerationStructureCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = a.storage.handle,
      .offset = 0,
      .size = a.size,
      .type = type,
   };
   VK_CHECK(c->create_as(c->dev, &ci, NULL, &a.handle));
   VkAccelerationStructureDeviceAddressInfoKHR dai = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = a.handle,
   };
   a.addr = c->get_as_addr(c->dev, &dai);

   struct buf scratch =
      buf_create(c, sizes.buildScratchSize + c->scratch_align,
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                 false);
   bgi.dstAccelerationStructure = a.handle;
   bgi.scratchData.deviceAddress = align_up(scratch.addr, c->scratch_align);

   VkCommandBuffer cmd = cmd_begin(c);
   const VkAccelerationStructureBuildRangeInfoKHR *rp =
      geom_count ? ranges : NULL;
   c->cmd_build_as(cmd, 1, &bgi, &rp);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   cmd_submit_wait(c, cmd);
   buf_destroy(c, &scratch);
   return a;
}

static void
as_destroy(const struct ctx *c, struct accel *a)
{
   if (a->handle)
      c->destroy_as(c->dev, a->handle, NULL);
   buf_destroy(c, &a->storage);
   memset(a, 0, sizeof(*a));
}

static VkTransformMatrixKHR
mat_scale_translate(float sx, float sy, float sz, float tx, float ty, float tz)
{
   VkTransformMatrixKHR m = {.matrix = {
      {sx, 0.0f, 0.0f, tx},
      {0.0f, sy, 0.0f, ty},
      {0.0f, 0.0f, sz, tz},
   }};
   return m;
}

static VkAccelerationStructureInstanceKHR
make_inst(VkTransformMatrixKHR xform, uint32_t custom_idx, uint32_t sbt_off,
          VkDeviceAddress blas_addr)
{
   VkAccelerationStructureInstanceKHR inst = {
      .transform = xform,
      .instanceCustomIndex = custom_idx & 0xffffffu,
      .mask = 0xffu,
      .instanceShaderBindingTableRecordOffset = sbt_off & 0xffffffu,
      .flags = 0u,
      .accelerationStructureReference = blas_addr,
   };
   return inst;
}

static struct accel
build_tlas(const struct ctx *c, uint32_t count,
           const VkAccelerationStructureInstanceKHR *insts)
{
   struct buf inst_buf = {0};
   VkDeviceAddress data_addr = 0;
   if (count > 0) {
      inst_buf = buf_create(
         c, count * sizeof(VkAccelerationStructureInstanceKHR),
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         true);
      memcpy(inst_buf.map, insts,
             count * sizeof(VkAccelerationStructureInstanceKHR));
      data_addr = inst_buf.addr;
   }
   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .arrayOfPointers = VK_FALSE,
         .data.deviceAddress = data_addr,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = count};
   struct accel tlas = as_build_geoms(
      c, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, 1, &geom, &range);
   buf_destroy(c, &inst_buf);
   return tlas;
}

static struct accel
build_tri_blas_2geom(const struct ctx *c, const float *v0, uint32_t tri_count0,
                     const float *v1, uint32_t tri_count1,
                     VkGeometryFlagsKHR gflags)
{
   struct buf vb0 = buf_create(
      c, tri_count0 * 9 * sizeof(float),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   memcpy(vb0.map, v0, tri_count0 * 9 * sizeof(float));

   struct buf vb1 = {0};
   uint32_t gcount = 1;
   if (v1 && tri_count1 > 0) {
      vb1 = buf_create(
         c, tri_count1 * 9 * sizeof(float),
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         true);
      memcpy(vb1.map, v1, tri_count1 * 9 * sizeof(float));
      gcount = 2;
   }

   VkAccelerationStructureGeometryKHR geoms[2] = {0};
   VkAccelerationStructureBuildRangeInfoKHR ranges[2] = {0};

   geoms[0] = (VkAccelerationStructureGeometryKHR){
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = gflags,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = vb0.addr,
         .vertexStride = 12,
         .maxVertex = tri_count0 * 3 - 1,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   ranges[0].primitiveCount = tri_count0;

   if (gcount == 2) {
      geoms[1] = (VkAccelerationStructureGeometryKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .flags = gflags,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = vb1.addr,
            .vertexStride = 12,
            .maxVertex = tri_count1 * 3 - 1,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
      };
      ranges[1].primitiveCount = tri_count1;
   }

   struct accel blas = as_build_geoms(
      c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, gcount, geoms, ranges);
   buf_destroy(c, &vb1);
   buf_destroy(c, &vb0);
   return blas;
}

static VkPipelineShaderStageCreateInfo
stage_ci(VkShaderStageFlagBits stage, VkShaderModule mod)
{
   return (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = stage,
      .module = mod,
      .pName = "main",
   };
}

static VkRayTracingShaderGroupCreateInfoKHR
group_general(uint32_t stage_idx)
{
   return (VkRayTracingShaderGroupCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
      .generalShader = stage_idx,
      .closestHitShader = VK_SHADER_UNUSED_KHR,
      .anyHitShader = VK_SHADER_UNUSED_KHR,
      .intersectionShader = VK_SHADER_UNUSED_KHR,
   };
}

static VkRayTracingShaderGroupCreateInfoKHR
group_tri_hit(uint32_t chit, uint32_t ahit)
{
   return (VkRayTracingShaderGroupCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
      .generalShader = VK_SHADER_UNUSED_KHR,
      .closestHitShader = chit,
      .anyHitShader = ahit,
      .intersectionShader = VK_SHADER_UNUSED_KHR,
   };
}

static VkRayTracingShaderGroupCreateInfoKHR
group_proc_hit(uint32_t chit, uint32_t ahit, uint32_t isec)
{
   return (VkRayTracingShaderGroupCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR,
      .generalShader = VK_SHADER_UNUSED_KHR,
      .closestHitShader = chit,
      .anyHitShader = ahit,
      .intersectionShader = isec,
   };
}

static struct buf
sbt_alloc(const struct ctx *c, VkDeviceSize size)
{
   return buf_create(c, size + c->rt_props.shaderGroupBaseAlignment,
                     VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                     true);
}

/* ============================================================================
 * Case 1: raygen-miss (empty TLAS + Miss shader + storage buffer & image)
 * ============================================================================ */
static void
case_raygen_miss(const struct ctx *c)
{
   const uint32_t W = 8, H = 4;
   struct accel tlas = build_tlas(c, 0, NULL);

   struct buf out_buf = buf_create(c, W * H * 4 * sizeof(float),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   /* Storage image RGBA8 + readback buffer */
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {W, H, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img = VK_NULL_HANDLE;
   VK_CHECK(vkCreateImage(c->dev, &ici, NULL, &img));
   VkMemoryRequirements imr;
   vkGetImageMemoryRequirements(c->dev, img, &imr);
   VkMemoryAllocateInfo iai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = imr.size,
      .memoryTypeIndex =
         find_mem_type(c, imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   VkDeviceMemory img_mem = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateMemory(c->dev, &iai, NULL, &img_mem));
   VK_CHECK(vkBindImageMemory(c->dev, img, img_mem, 0));

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView iv = VK_NULL_HANDLE;
   VK_CHECK(vkCreateImageView(c->dev, &ivci, NULL, &iv));

   struct buf img_rb = buf_create(c, W * H * 4,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

   VkDescriptorSetLayoutBinding bindings[3] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 3,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "miss_test.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "miss_test.rmiss.spv");
   VkPipelineShaderStageCreateInfo stages[2] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[2] = {
      group_general(0),
      group_general(1),
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 2,
      .pStages = stages,
      .groupCount = 2,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[2 * 64] = {0};
   CHECK(hsz <= 64, "unexpected handle size");
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 2, 2 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 2);
   uint64_t sbt_off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *sbt_cpu = (uint8_t *)sbt.map + sbt_off;
   memcpy(sbt_cpu + 0, handles + 0, hsz);
   memcpy(sbt_cpu + base_align, handles + hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen_reg = {sbt.addr + sbt_off, base_align,
                                               base_align};
   VkStridedDeviceAddressRegionKHR miss_reg = {
      sbt.addr + sbt_off + base_align, base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty_reg = {0};

   VkDescriptorPoolSize sizes[3] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 3,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkDescriptorImageInfo ii = {VK_NULL_HANDLE, iv, VK_IMAGE_LAYOUT_GENERAL};
   VkWriteDescriptorSet writes[3] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 2,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
       .pImageInfo = &ii},
   };
   vkUpdateDescriptorSets(c->dev, 3, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   VkImageMemoryBarrier2 to_gen = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 1,
                                 .pImageMemoryBarriers = &to_gen,
                              });

   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen_reg, &miss_reg, &empty_reg, &empty_reg, W, H, 1);

   VkImageMemoryBarrier2 to_src = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 1,
                                 .pImageMemoryBarriers = &to_src,
                              });
   VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {W, H, 1},
   };
   vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          img_rb.handle, 1, &region);
   cmd_submit_wait(c, cmd);

   const float *pix = out_buf.map;
   const uint8_t *rgba = img_rb.map;
   for (uint32_t y = 0; y < H; y++) {
      for (uint32_t x = 0; x < W; x++) {
         uint32_t idx = y * W + x;
         float er = (float)x / (float)W;
         float eg = (float)y / (float)H;
         CHECK(nearf(pix[idx * 4 + 0], er, 1e-4f) &&
                  nearf(pix[idx * 4 + 1], eg, 1e-4f) &&
                  nearf(pix[idx * 4 + 2], 0.75f, 1e-4f) &&
                  nearf(pix[idx * 4 + 3], 1.0f, 1e-4f),
               "SSBO pixel (%u,%u): got (%g,%g,%g,%g), exp (%g,%g,0.75,1)", x, y,
               pix[idx * 4 + 0], pix[idx * 4 + 1], pix[idx * 4 + 2],
               pix[idx * 4 + 3], er, eg);
         int ir = (int)lrintf(er * 255.0f);
         int ig = (int)lrintf(eg * 255.0f);
         int ib = (int)lrintf(0.75f * 255.0f);
         CHECK(abs((int)rgba[idx * 4 + 0] - ir) <= 1 &&
                  abs((int)rgba[idx * 4 + 1] - ig) <= 1 &&
                  abs((int)rgba[idx * 4 + 2] - ib) <= 1 &&
                  rgba[idx * 4 + 3] == 255,
               "Image pixel (%u,%u): got (%u,%u,%u,%u), exp (%d,%d,%d,255)", x, y,
               rgba[idx * 4 + 0], rgba[idx * 4 + 1], rgba[idx * 4 + 2],
               rgba[idx * 4 + 3], ir, ig, ib);
      }
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &img_rb);
   vkDestroyImageView(c->dev, iv, NULL);
   vkDestroyImage(c->dev, img, NULL);
   vkFreeMemory(c->dev, img_mem, NULL);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
}

/* ============================================================================
 * Case 2: triangle-hit (barycentrics, IDs, transforms, hitT, hitKind)
 * ============================================================================ */
struct tri_ray_out {
   uint32_t hit;
   uint32_t instance_id;
   uint32_t custom_index;
   uint32_t geom_index;
   uint32_t prim_id;
   uint32_t hit_kind;
   float hit_t;
   float pad0;
   float bary[2];
   float pad1[2];
   float otw_col3[4];
   float wto_col3[4];
   float obj_origin[4];
   float obj_dir[4];
};
_Static_assert(sizeof(struct tri_ray_out) == 112, "tri_ray_out layout");

static void
case_triangle_hit(const struct ctx *c)
{
   /* Geom 0: 2 triangles covering [0,2]x[0,2] at z=0.
    * Geom 1: 1 triangle covering [10,12]x[0,2] at z=0. */
   const float g0_verts[18] = {
      0.0f, 0.0f, 0.0f,  2.0f, 0.0f, 0.0f,  0.0f, 2.0f, 0.0f,
      2.0f, 0.0f, 0.0f,  2.0f, 2.0f, 0.0f,  0.0f, 2.0f, 0.0f,
   };
   const float g1_verts[9] = {
      10.0f, 0.0f, 0.0f,  12.0f, 0.0f, 0.0f,  10.0f, 2.0f, 0.0f,
   };
   struct accel blas = build_tri_blas_2geom(
      c, g0_verts, 2, g1_verts, 1, VK_GEOMETRY_OPAQUE_BIT_KHR);

   VkAccelerationStructureInstanceKHR insts[2] = {
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 11, 0, blas.addr),
      make_inst(mat_scale_translate(2, 1, 1, 30, 5, 2), 22, 0, blas.addr),
   };
   struct accel tlas = build_tlas(c, 2, insts);

   struct buf out_buf = buf_create(c, 4 * sizeof(struct tri_ray_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "tri_hit.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "tri_hit.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "tri_hit.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, VK_SHADER_UNUSED_KHR),
   };
   const VkDynamicState dyn_stack =
      VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
   VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dyn_stack,
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .pDynamicState = &dyn_ci,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct tri_ray_out *r = out_buf.map;
   /* Ray 0: inst 0, custom 11, geom 0, prim 0, t=2.0, bary=(0.25,0.25) */
   CHECK(r[0].hit == 1 && r[0].instance_id == 0 && r[0].custom_index == 11 &&
            r[0].geom_index == 0 && r[0].prim_id == 0 &&
            (r[0].hit_kind == 0xFEu || r[0].hit_kind == 0xFFu) &&
            nearf(r[0].hit_t, 2.0f, 1e-3f) &&
            nearf(r[0].bary[0], 0.25f, 1e-3f) &&
            nearf(r[0].bary[1], 0.25f, 1e-3f),
         "ray0 mismatch: hit=%u inst=%u custom=%u geom=%u prim=%u kind=%#x t=%g bary=(%g,%g)",
         r[0].hit, r[0].instance_id, r[0].custom_index, r[0].geom_index,
         r[0].prim_id, r[0].hit_kind, r[0].hit_t, r[0].bary[0], r[0].bary[1]);

   /* Ray 1: inst 0, custom 11, geom 1, prim 0, t=3.0, bary=(0.2,0.3) */
   CHECK(r[1].hit == 1 && r[1].instance_id == 0 && r[1].custom_index == 11 &&
            r[1].geom_index == 1 && r[1].prim_id == 0 &&
            nearf(r[1].hit_t, 3.0f, 1e-3f) &&
            nearf(r[1].bary[0], 0.2f, 1e-3f) &&
            nearf(r[1].bary[1], 0.3f, 1e-3f),
         "ray1 mismatch: hit=%u geom=%u prim=%u t=%g bary=(%g,%g)",
         r[1].hit, r[1].geom_index, r[1].prim_id, r[1].hit_t, r[1].bary[0],
         r[1].bary[1]);

   /* Ray 2: inst 1, custom 22, geom 0, prim 1, t=4.0, otw=(30,5,2; sx=2), wto=(-15,-5,-2; 0.5) */
   CHECK(r[2].hit == 1 && r[2].instance_id == 1 && r[2].custom_index == 22 &&
            r[2].geom_index == 0 && r[2].prim_id == 1 &&
            nearf(r[2].hit_t, 4.0f, 1e-3f) &&
            nearf(r[2].otw_col3[0], 30.0f, 1e-3f) &&
            nearf(r[2].otw_col3[1], 5.0f, 1e-3f) &&
            nearf(r[2].otw_col3[2], 2.0f, 1e-3f) &&
            nearf(r[2].otw_col3[3], 2.0f, 1e-3f) &&
            nearf(r[2].wto_col3[0], -15.0f, 1e-3f) &&
            nearf(r[2].wto_col3[1], -5.0f, 1e-3f) &&
            nearf(r[2].wto_col3[2], -2.0f, 1e-3f) &&
            nearf(r[2].wto_col3[3], 0.5f, 1e-3f),
         "ray2 mismatch: inst=%u custom=%u prim=%u t=%g otw=(%g,%g,%g,%g) wto=(%g,%g,%g,%g)",
         r[2].instance_id, r[2].custom_index, r[2].prim_id, r[2].hit_t,
         r[2].otw_col3[0], r[2].otw_col3[1], r[2].otw_col3[2], r[2].otw_col3[3],
         r[2].wto_col3[0], r[2].wto_col3[1], r[2].wto_col3[2], r[2].wto_col3[3]);

   /* Ray 3: miss */
   CHECK(r[3].hit == 0xDEAD0002u, "ray3 expected miss, got %#x", r[3].hit);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 3: sbt-records (inline shaderRecordEXT, non-minimal strides/offsets,
 *         multiple raygen/miss/hit groups, sbtRecordOffset & sbtRecordStride,
 *         and VK_KHR_pipeline_library linking)
 * ============================================================================ */
static void
case_sbt_records(const struct ctx *c)
{
   const float g0_verts[9] = {0, 0, 0,  2, 0, 0,  0, 2, 0};
   const float g1_verts[9] = {10, 0, 0, 12, 0, 0, 10, 2, 0};
   struct accel blas =
      build_tri_blas_2geom(c, g0_verts, 1, g1_verts, 1, VK_GEOMETRY_OPAQUE_BIT_KHR);

   VkAccelerationStructureInstanceKHR insts[2] = {
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr),
      make_inst(mat_scale_translate(1, 1, 1, 30, 0, 0), 1, 4, blas.addr),
   };
   struct accel tlas = build_tlas(c, 2, insts);

   struct buf out_buf = buf_create(c, 8 * 4 * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen0 = load_shader(c, "sbt_rec.rgen.spv");
   VkShaderModule m_rgen1 = load_shader(c, "sbt_rec_alt.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "sbt_rec.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "sbt_rec.rchit.spv");

   VkPipeline lib = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   uint8_t lib_handles[2 * 64] = {0};

   if (c->has_pipeline_library) {
      VkPipelineShaderStageCreateInfo lib_stages[2] = {
         stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
         stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
      };
      VkRayTracingShaderGroupCreateInfoKHR lib_groups[2] = {
         group_general(0),
         group_tri_hit(1, VK_SHADER_UNUSED_KHR),
      };
      VkRayTracingPipelineInterfaceCreateInfoKHR lib_iface = {
         .sType =
            VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR,
         .maxPipelineRayPayloadSize = 16,
         .maxPipelineRayHitAttributeSize = 8,
      };
      VkRayTracingPipelineCreateInfoKHR lib_ci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
         .stageCount = 2,
         .pStages = lib_stages,
         .groupCount = 2,
         .pGroups = lib_groups,
         .maxPipelineRayRecursionDepth = 1,
         .pLibraryInterface = &lib_iface,
         .layout = layout,
      };
      VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                      &lib_ci, NULL, &lib));
      VK_CHECK(c->get_rt_handles(c->dev, lib, 0, 2, 2 * hsz, lib_handles));

      VkPipelineShaderStageCreateInfo rg_stages[2] = {
         stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen0),
         stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen1),
      };
      VkRayTracingShaderGroupCreateInfoKHR rg_groups[2] = {
         group_general(0),
         group_general(1),
      };
      VkPipelineLibraryCreateInfoKHR lib_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
         .libraryCount = 1,
         .pLibraries = &lib,
      };
      VkRayTracingPipelineCreateInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = 2,
         .pStages = rg_stages,
         .groupCount = 2,
         .pGroups = rg_groups,
         .maxPipelineRayRecursionDepth = 1,
         .pLibraryInfo = &lib_info,
         .pLibraryInterface = &lib_iface,
         .layout = layout,
      };
      VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                      &pci, NULL, &pipe));
   } else {
      VkPipelineShaderStageCreateInfo stages[4] = {
         stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen0),
         stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen1),
         stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
         stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
      };
      VkRayTracingShaderGroupCreateInfoKHR groups[4] = {
         group_general(0),
         group_general(1),
         group_general(2),
         group_tri_hit(3, VK_SHADER_UNUSED_KHR),
      };
      VkRayTracingPipelineCreateInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = 4,
         .pStages = stages,
         .groupCount = 4,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = 1,
         .layout = layout,
      };
      VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                      &pci, NULL, &pipe));
   }

   /* Group order: 0=rgen0, 1=rgen1, 2=miss, 3=chit */
   uint8_t handles[4 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 4, 4 * hsz, handles));
   if (c->has_pipeline_library) {
      CHECK(memcmp(handles + 2 * hsz, lib_handles, 2 * hsz) == 0,
            "linked pipeline library handles did not match library handles");
      VkDeviceSize lib_miss_stack = c->get_rt_stack_size(
         c->dev, lib, 0, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
      VkDeviceSize lib_chit_stack = c->get_rt_stack_size(
         c->dev, lib, 1, VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR);
      VkDeviceSize pipe_miss_stack = c->get_rt_stack_size(
         c->dev, pipe, 2, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
      VkDeviceSize pipe_chit_stack = c->get_rt_stack_size(
         c->dev, pipe, 3, VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR);
      CHECK(lib_miss_stack > 0 && lib_miss_stack == pipe_miss_stack,
            "library miss stack %" PRIu64 " != linked %" PRIu64,
            (uint64_t)lib_miss_stack, (uint64_t)pipe_miss_stack);
      CHECK(lib_chit_stack > 0 && lib_chit_stack == pipe_chit_stack,
            "library chit stack %" PRIu64 " != linked %" PRIu64,
            (uint64_t)lib_chit_stack, (uint64_t)pipe_chit_stack);
   }

   /* Non-minimal strides: rgen=128, miss=192, hit=256 (all >= baseAlign=64). */
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   const uint32_t rg_stride = (uint32_t)align_up(128, base_align);
   const uint32_t miss_stride = (uint32_t)align_up(192, c->rt_props.shaderGroupHandleAlignment);
   const uint32_t hit_stride = (uint32_t)align_up(256, c->rt_props.shaderGroupHandleAlignment);

   const uint64_t rg_size = 2 * rg_stride;
   const uint64_t miss_off = align_up(rg_size, base_align);
   const uint64_t miss_size = 2 * miss_stride;
   const uint64_t hit_off = align_up(miss_off + miss_size, base_align);
   const uint64_t hit_size = 8 * hit_stride;

   struct buf sbt = sbt_alloc(c, hit_off + hit_size);
   uint64_t base_off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + base_off;

   /* RayGen 0: {rgTag=0xAAA0, outBase=0}; RayGen 1: {rgTag=0xBBB1, outBase=6} */
   uint32_t rec[2];
   memcpy(cpu + 0 * rg_stride, handles + 0 * hsz, hsz);
   rec[0] = 0xAAA0u; rec[1] = 0u;
   memcpy(cpu + 0 * rg_stride + hsz, rec, sizeof(rec));

   memcpy(cpu + 1 * rg_stride, handles + 1 * hsz, hsz);
   rec[0] = 0xBBB1u; rec[1] = 6u;
   memcpy(cpu + 1 * rg_stride + hsz, rec, sizeof(rec));

   /* Miss 0..1 */
   for (uint32_t i = 0; i < 2; i++) {
      memcpy(cpu + miss_off + i * miss_stride, handles + 2 * hsz, hsz);
      rec[0] = 0x900u + i;
      rec[1] = 50u + i * 7u;
      memcpy(cpu + miss_off + i * miss_stride + hsz, rec, sizeof(rec));
   }

   /* Hit 0..7 */
   for (uint32_t i = 0; i < 8; i++) {
      memcpy(cpu + hit_off + i * hit_stride, handles + 3 * hsz, hsz);
      rec[0] = 0x100u + i;
      rec[1] = i * 10u + 1u;
      memcpy(cpu + hit_off + i * hit_stride + hsz, rec, sizeof(rec));
   }

   VkStridedDeviceAddressRegionKHR rg0 = {sbt.addr + base_off, rg_stride,
                                          rg_stride};
   VkStridedDeviceAddressRegionKHR rg1 = {sbt.addr + base_off + rg_stride,
                                          rg_stride, rg_stride};
   VkStridedDeviceAddressRegionKHR miss_reg = {sbt.addr + base_off + miss_off,
                                               miss_stride, miss_size};
   VkStridedDeviceAddressRegionKHR hit_reg = {sbt.addr + base_off + hit_off,
                                              hit_stride, hit_size};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   /* Run two independent traces back-to-back with no user barrier between them
    * (rg0 writes slots 0..5, rg1 writes slots 6..7) to verify internal scratch
    * stack synchronization across concurrent MTL4 compute dispatches. */
   c->cmd_trace_rays(cmd, &rg0, &miss_reg, &hit_reg, &empty, 6, 1, 1);
   c->cmd_trace_rays(cmd, &rg1, &miss_reg, &hit_reg, &empty, 2, 1, 1);
   cmd_submit_wait(c, cmd);

   const uint32_t *r = out_buf.map;
   const uint32_t exp[8][4] = {
      {0xAAA0u, 0x101u, 11u, 1u},      /* inst0, geom0 -> slot 1 */
      {0xAAA0u, 0x103u, 31u, 2u},      /* inst0, geom1 -> slot 3 */
      {0xAAA0u, 0x105u, 51u, 1u},      /* inst1, geom0 -> slot 5 */
      {0xAAA0u, 0x107u, 71u, 2u},      /* inst1, geom1 -> slot 7 */
      {0xAAA0u, 0x900u, 50u, 0x2000u}, /* miss 0 */
      {0xAAA0u, 0x901u, 57u, 0x2000u}, /* miss 1 */
      {0xBBB1u, 0x100u, 1u, 1u},       /* alt rgen: inst0, geom0 -> slot 0 */
      {0xBBB1u, 0x901u, 57u, 0x2000u}, /* alt rgen: miss 1 */
   };
   for (uint32_t i = 0; i < 8; i++) {
      CHECK(r[i * 4 + 0] == exp[i][0] && r[i * 4 + 1] == exp[i][1] &&
               r[i * 4 + 2] == exp[i][2] && r[i * 4 + 3] == exp[i][3],
            "sbt-records[%u]: got (%#x,%#x,%u,%#x), exp (%#x,%#x,%u,%#x)", i,
            r[i * 4 + 0], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3],
            exp[i][0], exp[i][1], exp[i][2], exp[i][3]);
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   if (lib)
      vkDestroyPipeline(c->dev, lib, NULL);
   vkDestroyShaderModule(c->dev, m_rgen0, NULL);
   vkDestroyShaderModule(c->dev, m_rgen1, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 4: anyhit (ignoreIntersectionEXT cutout + terminateRayEXT early stop)
 * ============================================================================ */
struct anyhit_out {
   uint32_t hit;
   uint32_t prim_id;
   uint32_t mode;
   uint32_t ahit_count;
   float hit_t;
   float pad[3];
};
_Static_assert(sizeof(struct anyhit_out) == 32, "anyhit_out layout");

static void
case_anyhit(const struct ctx *c)
{
   /* 3 non-opaque stacked triangles at z = 2, 4, 6 */
   const float verts[27] = {
      0, 0, 2,  4, 0, 2,  0, 4, 2,
      0, 0, 4,  4, 0, 4,  0, 4, 4,
      0, 0, 6,  4, 0, 6,  0, 4, 6,
   };
   struct accel blas = build_tri_blas_2geom(
      c, verts, 3, NULL, 0,
      VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   struct buf out_buf = buf_create(c, 4 * sizeof(struct anyhit_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "anyhit.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "anyhit.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "anyhit.rchit.spv");
   VkShaderModule m_rahit = load_shader(c, "anyhit.rahit.spv");
   VkPipelineShaderStageCreateInfo stages[4] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
      stage_ci(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, m_rahit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, 3),
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 4,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct anyhit_out *r = out_buf.map;
   /* Mode 0: prim 0 ignored -> hits prim 1 at t=4 */
   CHECK(r[0].hit == 1 && r[0].prim_id == 1 && nearf(r[0].hit_t, 4.0f, 1e-3f) &&
            r[0].ahit_count >= 2,
         "anyhit mode0: hit=%u prim=%u t=%g count=%u", r[0].hit, r[0].prim_id,
         r[0].hit_t, r[0].ahit_count);
   /* Mode 1: gl_RayFlagsOpaqueEXT skips AnyHit -> hits prim 0 at t=2, ahit_count=0 */
   CHECK(r[1].hit == 1 && r[1].prim_id == 0 && nearf(r[1].hit_t, 2.0f, 1e-3f) &&
            r[1].ahit_count == 0,
         "anyhit mode1: hit=%u prim=%u t=%g count=%u", r[1].hit, r[1].prim_id,
         r[1].hit_t, r[1].ahit_count);
   /* Mode 2: all 3 triangles ignored -> Miss */
   CHECK(r[2].hit == 0xDEAD0004u && r[2].ahit_count == 3,
         "anyhit mode2: hit=%#x count=%u", r[2].hit, r[2].ahit_count);
   /* Mode 3: terminateRayEXT on first candidate -> hits valid prim with count==1 */
   CHECK(r[3].hit == 1 && r[3].prim_id < 3 && r[3].ahit_count == 1,
         "anyhit mode3: hit=%u prim=%u count=%u", r[3].hit, r[3].prim_id,
         r[3].ahit_count);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyShaderModule(c->dev, m_rahit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 5: procedural-aabb (AABB BLAS + Intersection + reportIntersectionEXT +
 *         hitAttributeEXT + AnyHit ignore + ClosestHit + Miss)
 * ============================================================================ */
struct proc_out {
   uint32_t hit;
   uint32_t prim_id;
   uint32_t hit_kind;
   uint32_t mode;
   float hit_t;
   float pad[3];
   float attr[4];
};
_Static_assert(sizeof(struct proc_out) == 48, "proc_out layout");

static void
case_procedural_aabb(const struct ctx *c)
{
   const VkAabbPositionsKHR boxes[2] = {
      {-1.0f, -1.0f, 2.0f, 1.0f, 1.0f, 4.0f},
      {3.0f, -1.0f, 2.0f, 5.0f, 1.0f, 4.0f},
   };
   struct buf aabb_buf = buf_create(
      c, sizeof(boxes),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   memcpy(aabb_buf.map, boxes, sizeof(boxes));

   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = 0, /* non-opaque so AnyHit executes */
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
         .data.deviceAddress = aabb_buf.addr,
         .stride = sizeof(VkAabbPositionsKHR),
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 2};
   struct accel blas = as_build_geoms(
      c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 1, &geom, &range);
   buf_destroy(c, &aabb_buf);

   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   struct buf out_buf = buf_create(c, 4 * sizeof(struct proc_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "proc_aabb.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "proc_aabb.rmiss.spv");
   VkShaderModule m_rint = load_shader(c, "proc_aabb.rint.spv");
   VkShaderModule m_rahit = load_shader(c, "proc_aabb.rahit.spv");
   VkShaderModule m_rchit = load_shader(c, "proc_aabb.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[5] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_INTERSECTION_BIT_KHR, m_rint),
      stage_ci(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, m_rahit),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_proc_hit(4, 3, 2),
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 5,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct proc_out *r = out_buf.map;
   /* Ray 0: sphere 0 front face: t=2.2, kind=0x42, normal=(0,0,-1), attr.w=0.5 */
   CHECK(r[0].hit == 1 && r[0].prim_id == 0 && r[0].hit_kind == 0x42u &&
            nearf(r[0].hit_t, 2.2f, 1e-3f) &&
            nearf(r[0].attr[2], -1.0f, 1e-3f) &&
            nearf(r[0].attr[3], 0.5f, 1e-3f),
         "proc ray0: hit=%u prim=%u kind=%#x t=%g attr=(%g,%g,%g,%g)",
         r[0].hit, r[0].prim_id, r[0].hit_kind, r[0].hit_t, r[0].attr[0],
         r[0].attr[1], r[0].attr[2], r[0].attr[3]);

   /* Ray 1: AnyHit ignored 0x42 -> Intersection reported back face t=3.8, kind=0x43, normal=(0,0,+1) */
   CHECK(r[1].hit == 1 && r[1].prim_id == 0 && r[1].hit_kind == 0x43u &&
            nearf(r[1].hit_t, 3.8f, 1e-3f) &&
            nearf(r[1].attr[2], 1.0f, 1e-3f) &&
            nearf(r[1].attr[3], 0.5f, 1e-3f),
         "proc ray1: hit=%u prim=%u kind=%#x t=%g attr=(%g,%g,%g,%g)",
         r[1].hit, r[1].prim_id, r[1].hit_kind, r[1].hit_t, r[1].attr[0],
         r[1].attr[1], r[1].attr[2], r[1].attr[3]);

   /* Ray 2: sphere 1 front face: t=2.2, kind=0x55, attr.w=1.5 */
   CHECK(r[2].hit == 1 && r[2].prim_id == 1 && r[2].hit_kind == 0x55u &&
            nearf(r[2].hit_t, 2.2f, 1e-3f) &&
            nearf(r[2].attr[2], -1.0f, 1e-3f) &&
            nearf(r[2].attr[3], 1.5f, 1e-3f),
         "proc ray2: hit=%u prim=%u kind=%#x t=%g attr=(%g,%g,%g,%g)",
         r[2].hit, r[2].prim_id, r[2].hit_kind, r[2].hit_t, r[2].attr[0],
         r[2].attr[1], r[2].attr[2], r[2].attr[3]);

   /* Ray 3: enters AABB 0 corner, misses sphere -> Miss */
   CHECK(r[3].hit == 0xDEAD0005u, "proc ray3 expected miss, got %#x", r[3].hit);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rint, NULL);
   vkDestroyShaderModule(c->dev, m_rahit, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 6: callable (executeCallableEXT + callableDataEXT + inline SBT records +
 *         nested callable + stack size queries & dynamic stack size)
 * ============================================================================ */
static void
case_callable(const struct ctx *c)
{
   struct buf out_buf = buf_create(c, 8 * 4 * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding binding = {
      0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
      NULL};
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &binding,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "callable.rgen.spv");
   VkShaderModule m_add = load_shader(c, "callable_add.rcall.spv");
   VkShaderModule m_mul = load_shader(c, "callable_mul.rcall.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_CALLABLE_BIT_KHR, m_add),
      stage_ci(VK_SHADER_STAGE_CALLABLE_BIT_KHR, m_mul),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_general(2),
   };
   VkDynamicState dyn = VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
   VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dyn,
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .pDynamicState = &dyn_ci,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   /* Exercise stack size query API and dynamic stack size command. */
   VkDeviceSize s_rg = c->get_rt_stack_size(
      c->dev, pipe, 0, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
   VkDeviceSize s_c0 = c->get_rt_stack_size(
      c->dev, pipe, 1, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
   VkDeviceSize s_c1 = c->get_rt_stack_size(
      c->dev, pipe, 2, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
   CHECK(s_rg > 0 && s_c0 > 0 && s_c1 > 0,
         "expected non-zero stack sizes, got (%" PRIu64 ", %" PRIu64 ", %" PRIu64 ")",
         (uint64_t)s_rg, (uint64_t)s_c0, (uint64_t)s_c1);
   uint32_t dyn_stack = (uint32_t)(s_rg + s_c1 + s_c0 + 256);

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   const uint32_t call_stride = (uint32_t)align_up(hsz + 16, c->rt_props.shaderGroupHandleAlignment);
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align + 2 * call_stride);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu, handles + 0 * hsz, hsz);

   /* Callable 0 (add): addend=10, recTag=0x01 */
   uint32_t rec0[2] = {10u, 0x01u};
   memcpy(cpu + base_align + 0 * call_stride, handles + 1 * hsz, hsz);
   memcpy(cpu + base_align + 0 * call_stride + hsz, rec0, sizeof(rec0));

   /* Callable 1 (mul + nested add): factor=3, recTag=0x02 */
   uint32_t rec1[2] = {3u, 0x02u};
   memcpy(cpu + base_align + 1 * call_stride, handles + 2 * hsz, hsz);
   memcpy(cpu + base_align + 1 * call_stride + hsz, rec1, sizeof(rec1));

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR call = {sbt.addr + off + base_align,
                                           call_stride, 2 * call_stride};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes = &pool_size,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = ds,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &bi,
   };
   vkUpdateDescriptorSets(c->dev, 1, &write, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   c->cmd_set_rt_stack_size(cmd, dyn_stack);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &empty, &empty, &call, 8, 1, 1);
   cmd_submit_wait(c, cmd);

   const uint32_t *r = out_buf.map;
   for (uint32_t i = 0; i < 8; i++) {
      uint32_t exp_val = ((i + 1u) + 10u) * 3u;
      uint32_t exp_tag = 0x01u | 0x02u | (0x02u << 16u);
      uint32_t exp_extra = 5u + 10u; /* nested callable 0 */
      uint32_t exp_depth = 3u;       /* add(1) + nested add(1) + mul(1) */
      CHECK(r[i * 4 + 0] == exp_val && r[i * 4 + 1] == exp_tag &&
               r[i * 4 + 2] == exp_extra && r[i * 4 + 3] == exp_depth,
            "callable[%u]: got (%u,%#x,%u,%u), exp (%u,%#x,%u,%u)", i,
            r[i * 4 + 0], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3],
            exp_val, exp_tag, exp_extra, exp_depth);
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_add, NULL);
   vkDestroyShaderModule(c->dev, m_mul, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
}

/* ============================================================================
 * Case 7: recursion (ClosestHit firing secondary traceRayEXT, verifying parent
 *         gl_PrimitiveID, gl_WorldRayOriginEXT, gl_HitTEXT, shaderRecordEXT
 *         survive intact across both nested hit and nested miss)
 * ============================================================================ */
struct rec_out {
   uint32_t depth;
   uint32_t mode;
   uint32_t prim_before;
   uint32_t prim_after;
   uint32_t rec_before;
   uint32_t rec_after;
   uint32_t child_hit;
   uint32_t child_prim;
   float orig_before[4];
   float orig_after[4];
};
_Static_assert(sizeof(struct rec_out) == 64, "rec_out layout");

static void
case_recursion(const struct ctx *c)
{
   /* Prim 0 at z = 2, Prim 1 at z = 5 */
   const float verts[18] = {
      0, 0, 2,  4, 0, 2,  0, 4, 2,
      0, 0, 5,  4, 0, 5,  0, 4, 5,
   };
   struct accel blas =
      build_tri_blas_2geom(c, verts, 2, NULL, 0, VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   struct buf out_buf = buf_create(c, 2 * sizeof(struct rec_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "recursion.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "recursion.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "recursion.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, VK_SHADER_UNUSED_KHR),
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 2,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);
   uint32_t chit_rec[2] = {0x55AA1234u, 0u};
   memcpy(cpu + 2 * base_align + hsz, chit_rec, sizeof(chit_rec));

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 2, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct rec_out *r = out_buf.map;
   /* Ray 0: primary prim 0 -> secondary hit prim 1 -> parent state preserved */
   CHECK(r[0].prim_before == 0 && r[0].prim_after == 0 &&
            r[0].rec_before == 0x55AA1234u && r[0].rec_after == 0x55AA1234u &&
            r[0].child_hit == 1u && r[0].child_prim == 1u &&
            nearf(r[0].orig_before[0], 0.5f, 1e-3f) &&
            nearf(r[0].orig_after[0], 0.5f, 1e-3f) &&
            nearf(r[0].orig_before[3], 2.0f, 1e-3f) &&
            nearf(r[0].orig_after[3], 2.0f, 1e-3f),
         "recursion ray0: prim(%u->%u) rec(%#x->%#x) child(%#x,p=%u) ox(%g->%g) t(%g->%g)",
         r[0].prim_before, r[0].prim_after, r[0].rec_before, r[0].rec_after,
         r[0].child_hit, r[0].child_prim, r[0].orig_before[0],
         r[0].orig_after[0], r[0].orig_before[3], r[0].orig_after[3]);

   /* Ray 1: primary prim 0 -> secondary miss -> parent state preserved */
   CHECK(r[1].prim_before == 0 && r[1].prim_after == 0 &&
            r[1].rec_before == 0x55AA1234u && r[1].rec_after == 0x55AA1234u &&
            r[1].child_hit == 0xDEAD0007u && r[1].child_prim == 0x7777u &&
            nearf(r[1].orig_before[0], 0.75f, 1e-3f) &&
            nearf(r[1].orig_after[0], 0.75f, 1e-3f) &&
            nearf(r[1].orig_before[3], 2.0f, 1e-3f) &&
            nearf(r[1].orig_after[3], 2.0f, 1e-3f),
         "recursion ray1: prim(%u->%u) rec(%#x->%#x) child(%#x,p=%u) ox(%g->%g) t(%g->%g)",
         r[1].prim_before, r[1].prim_after, r[1].rec_before, r[1].rec_after,
         r[1].child_hit, r[1].child_prim, r[1].orig_before[0],
         r[1].orig_after[0], r[1].orig_before[3], r[1].orig_after[3]);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

enum { MAX_SLOTS = 32 };

static void
check_indirect_output(const uint32_t *out)
{
   for (uint32_t z = 0; z < 2; z++) {
      for (uint32_t y = 0; y < 3; y++) {
         for (uint32_t x = 0; x < 4; x++) {
            uint32_t flat = (z * 3 + y) * 4 + x;
            uint32_t exp_pay = ((x & 1u) == 0u) ? 1u : 2u;
            uint32_t exp_w = (4u << 16u) | (3u << 8u) | exp_pay;
            CHECK(out[flat * 4 + 0] == x && out[flat * 4 + 1] == y &&
                     out[flat * 4 + 2] == z && out[flat * 4 + 3] == exp_w,
                  "indirect[%u]: got (%u,%u,%u,%#x), exp (%u,%u,%u,%#x)", flat,
                  out[flat * 4 + 0], out[flat * 4 + 1], out[flat * 4 + 2],
                  out[flat * 4 + 3], x, y, z, exp_w);
         }
      }
   }
   for (uint32_t i = 24 * 4; i < MAX_SLOTS * 4; i++) {
      CHECK(out[i] == 0xCAFEBABEu,
            "indirect overran into sentinel out[%u] = %#x", i, out[i]);
   }
}

/* ============================================================================
 * Case 8: indirect (vkCmdTraceRaysIndirectKHR non-zero 3D dims + zero-dim
 *         no-op for both direct and indirect, and the same launch with
 *         vkCmdTraceRaysIndirect2KHR where the driver has it)
 * ============================================================================ */
static void
case_indirect(const struct ctx *c)
{
   const float verts[9] = {0, 0, 2,  4, 0, 2,  0, 4, 2};
   struct accel blas =
      build_tri_blas_2geom(c, verts, 1, NULL, 0, VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   struct buf out_buf = buf_create(c, MAX_SLOTS * 4 * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   struct buf ind_buf = buf_create(
      c,
      2 * sizeof(VkTraceRaysIndirectCommandKHR) +
         sizeof(VkTraceRaysIndirectCommand2KHR),
      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);

   VkTraceRaysIndirectCommandKHR *cmds = ind_buf.map;
   cmds[0] = (VkTraceRaysIndirectCommandKHR){0, 4, 1};  /* zero-dim no-op */
   cmds[1] = (VkTraceRaysIndirectCommandKHR){4, 3, 2};  /* 24 invocations */

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "indirect.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "indirect.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "indirect.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, VK_SHADER_UNUSED_KHR),
   };
   const VkDynamicState dyn_stack =
      VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
   VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dyn_stack,
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .pDynamicState = &dyn_ci,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   /* Fill sentinel before zero-dim direct & indirect no-ops */
   uint32_t *out = out_buf.map;
   for (uint32_t i = 0; i < MAX_SLOTS * 4; i++)
      out[i] = 0xCAFEBABEu;

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 0, 4, 1);
   c->cmd_trace_rays_indirect(cmd, &rgen, &miss, &hit, &empty, ind_buf.addr);
   cmd_submit_wait(c, cmd);

   for (uint32_t i = 0; i < MAX_SLOTS * 4; i++) {
      CHECK(out[i] == 0xCAFEBABEu,
            "zero-dim trace overwrote out[%u] with %#x", i, out[i]);
   }

   /* Also exercise an extreme dynamic stack size (0xFFFFFFC0) to confirm no
    * 32-bit overflow or divide-by-zero in worker stack budgeting. */
   cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_set_rt_stack_size(cmd, 0xFFFFFFC0u);
   c->cmd_trace_rays_indirect(
      cmd, &rgen, &miss, &hit, &empty,
      ind_buf.addr + sizeof(VkTraceRaysIndirectCommandKHR));
   cmd_submit_wait(c, cmd);

   check_indirect_output(out);

   /* The same launch with the tables read from memory as well */
   if (c->has_rt_maintenance1) {
      VkTraceRaysIndirectCommand2KHR *cmd2 = (void *)&cmds[2];
      *cmd2 = (VkTraceRaysIndirectCommand2KHR){
         .raygenShaderRecordAddress = rgen.deviceAddress,
         .raygenShaderRecordSize = rgen.size,
         .missShaderBindingTableAddress = miss.deviceAddress,
         .missShaderBindingTableSize = miss.size,
         .missShaderBindingTableStride = miss.stride,
         .hitShaderBindingTableAddress = hit.deviceAddress,
         .hitShaderBindingTableSize = hit.size,
         .hitShaderBindingTableStride = hit.stride,
         .width = 4,
         .height = 3,
         .depth = 2,
      };
      for (uint32_t i = 0; i < MAX_SLOTS * 4; i++)
         out[i] = 0xCAFEBABEu;

      cmd = cmd_begin(c);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                              layout, 0, 1, &ds, 0, NULL);
      c->cmd_trace_rays_indirect2(
         cmd, ind_buf.addr + 2 * sizeof(VkTraceRaysIndirectCommandKHR));
      cmd_submit_wait(c, cmd);
      check_indirect_output(out);
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &ind_buf);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 9: shaders-from-lib (pGroups indexing stages imported from pLibraryInfo)
 * ============================================================================ */
static void
case_shaders_from_lib(const struct ctx *c)
{
   if (!c->has_pipeline_library)
      exit(SKIP_CODE);

   const float v0[9] = {
      0.0f, 0.0f, 0.0f,
      2.0f, 0.0f, 0.0f,
      0.0f, 2.0f, 0.0f,
   };
   const float v1[9] = {
      10.0f, 0.0f, 0.0f,
      12.0f, 0.0f, 0.0f,
      10.0f, 2.0f, 0.0f,
   };
   struct accel blas =
      build_tri_blas_2geom(c, v0, 1, v1, 1, VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR insts[2] = {
      make_inst(mat_scale_translate(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f), 11u, 0u,
                blas.addr),
      make_inst(mat_scale_translate(2.0f, 3.0f, 1.0f, 30.0f, 5.0f, 1.0f), 22u,
                0u, blas.addr),
   };
   struct accel tlas = build_tlas(c, 2, insts);

   struct buf out_buf = buf_create(c, 4 * sizeof(struct tri_ray_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "tri_hit.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "tri_hit.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "tri_hit.rchit.spv");

   /* Library exports miss & chit stages with zero groups; linking pipeline
    * defines groups that index those imported stages directly. */
   VkPipelineShaderStageCreateInfo lib_stages[2] = {
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingPipelineInterfaceCreateInfoKHR iface = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR,
      .maxPipelineRayPayloadSize = sizeof(struct tri_ray_out),
      .maxPipelineRayHitAttributeSize = 8,
   };
   VkRayTracingPipelineCreateInfoKHR lib_ci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .stageCount = 2,
      .pStages = lib_stages,
      .groupCount = 0,
      .pGroups = NULL,
      .maxPipelineRayRecursionDepth = 1,
      .pLibraryInterface = &iface,
      .layout = layout,
   };
   VkPipeline lib = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &lib_ci, NULL, &lib));

   VkPipelineShaderStageCreateInfo main_stage =
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen);
   VkPipelineLibraryCreateInfoKHR lib_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 1,
      .pLibraries = &lib,
   };
   /* Stage 0 = local rgen, Stage 1 = lib rmiss, Stage 2 = lib rchit. */
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, VK_SHADER_UNUSED_KHR),
   };
   VkRayTracingPipelineCreateInfoKHR pipe_ci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 1,
      .pStages = &main_stage,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .pLibraryInfo = &lib_info,
      .pLibraryInterface = &iface,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pipe_ci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct tri_ray_out *res = out_buf.map;
   CHECK(res[0].hit == 1u && res[0].instance_id == 0u &&
            res[0].custom_index == 11u && res[0].geom_index == 0u,
         "shaders-from-lib ray 0 bad: hit=%u inst=%u custom=%u geom=%u",
         res[0].hit, res[0].instance_id, res[0].custom_index, res[0].geom_index);
   CHECK(res[1].hit == 1u && res[1].instance_id == 0u &&
            res[1].geom_index == 1u,
         "shaders-from-lib ray 1 bad: hit=%u inst=%u geom=%u",
         res[1].hit, res[1].instance_id, res[1].geom_index);
   CHECK(res[2].hit == 1u && res[2].instance_id == 1u &&
            res[2].custom_index == 22u && res[2].geom_index == 0u,
         "shaders-from-lib ray 2 bad: hit=%u inst=%u custom=%u geom=%u",
         res[2].hit, res[2].instance_id, res[2].custom_index, res[2].geom_index);
   CHECK(res[3].hit == 0xDEAD0002u,
         "shaders-from-lib ray 3 expected miss (0xDEAD0002), got %#x",
         res[3].hit);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyPipeline(c->dev, lib, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 10: as-serialize (size query, header + BLAS bottom addresses,
 *          compatibility check, deserialize after destroying originals, trace)
 * ============================================================================ */
struct as_serial_hdr {
   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t compat_uuid[VK_UUID_SIZE];
   uint64_t serialized_size;
   uint64_t deserialized_size;
   uint64_t handle_count;
};

static void
case_as_serialize(const struct ctx *c)
{
   const float vA[9] = {
      0.0f, 0.0f, 0.0f,
      2.0f, 0.0f, 0.0f,
      0.0f, 2.0f, 0.0f,
   };
   const float vB[9] = {
      10.0f, 0.0f, 0.0f,
      12.0f, 0.0f, 0.0f,
      10.0f, 2.0f, 0.0f,
   };
   struct accel blasA =
      build_tri_blas_2geom(c, vA, 1, NULL, 0, VK_GEOMETRY_OPAQUE_BIT_KHR);
   struct accel blasB =
      build_tri_blas_2geom(c, vB, 1, NULL, 0, VK_GEOMETRY_OPAQUE_BIT_KHR);
   /* 3 instances: [blasA, blasA (duplicate), blasB (distinct)] */
   VkAccelerationStructureInstanceKHR insts[3] = {
      make_inst(mat_scale_translate(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f), 11u, 0u,
                blasA.addr),
      make_inst(mat_scale_translate(2.0f, 3.0f, 1.0f, 30.0f, 5.0f, 1.0f), 22u,
                0u, blasA.addr),
      make_inst(mat_scale_translate(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f), 33u, 0u,
                blasB.addr),
   };
   struct accel tlas = build_tlas(c, 3, insts);

   /* Query serialization sizes for [tlas, blasA, blasB] in a single pool. */
   VkQueryPool qp = VK_NULL_HANDLE;
   VK_CHECK(vkCreateQueryPool(
      c->dev,
      &(VkQueryPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType =
            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
         .queryCount = 3,
      },
      NULL, &qp));

   VkAccelerationStructureKHR q_handles[3] = {
      tlas.handle, blasA.handle, blasB.handle
   };
   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdResetQueryPool(cmd, qp, 0, 3);
   c->cmd_write_as_props(
      cmd, 3, q_handles,
      VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, qp, 0);
   cmd_submit_wait(c, cmd);

   uint64_t q_sizes[3] = {0};
   VK_CHECK(vkGetQueryPoolResults(
      c->dev, qp, 0, 3, sizeof(q_sizes), q_sizes, sizeof(uint64_t),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   vkDestroyQueryPool(c->dev, qp, NULL);

   CHECK(q_sizes[1] >= 128 && q_sizes[2] >= 128,
         "BLAS serialized sizes too small: %" PRIu64 ", %" PRIu64,
         q_sizes[1], q_sizes[2]);
   CHECK(q_sizes[0] > q_sizes[1],
         "TLAS serialized size %" PRIu64 " <= BLAS size %" PRIu64,
         q_sizes[0], q_sizes[1]);

   const VkBufferUsageFlags ser_usage =
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
   struct buf ser_tlas = buf_create(c, q_sizes[0] + 256, ser_usage, true);
   struct buf ser_blasA = buf_create(c, q_sizes[1] + 256, ser_usage, true);
   struct buf ser_blasB = buf_create(c, q_sizes[2] + 256, ser_usage, true);
   uint64_t tlas_off = align_up(ser_tlas.addr, 256) - ser_tlas.addr;
   uint64_t blasA_off = align_up(ser_blasA.addr, 256) - ser_blasA.addr;
   uint64_t blasB_off = align_up(ser_blasB.addr, 256) - ser_blasB.addr;

   cmd = cmd_begin(c);
   c->cmd_copy_as_to_mem(
      cmd,
      &(VkCopyAccelerationStructureToMemoryInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
         .src = tlas.handle,
         .dst.deviceAddress = ser_tlas.addr + tlas_off,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
      });
   c->cmd_copy_as_to_mem(
      cmd,
      &(VkCopyAccelerationStructureToMemoryInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
         .src = blasA.handle,
         .dst.deviceAddress = ser_blasA.addr + blasA_off,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
      });
   c->cmd_copy_as_to_mem(
      cmd,
      &(VkCopyAccelerationStructureToMemoryInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
         .src = blasB.handle,
         .dst.deviceAddress = ser_blasB.addr + blasB_off,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
      });
   cmd_submit_wait(c, cmd);

   /* Verify 56-byte headers, BLAS bottom addresses, and compatibility API. */
   const uint8_t *tlas_bytes = (const uint8_t *)ser_tlas.map + tlas_off;
   const uint8_t *blasA_bytes = (const uint8_t *)ser_blasA.map + blasA_off;
   const uint8_t *blasB_bytes = (const uint8_t *)ser_blasB.map + blasB_off;
   struct as_serial_hdr thdr, ahdr, bhdr;
   memcpy(&thdr, tlas_bytes, sizeof(thdr));
   memcpy(&ahdr, blasA_bytes, sizeof(ahdr));
   memcpy(&bhdr, blasB_bytes, sizeof(bhdr));

   CHECK(thdr.serialized_size == q_sizes[0] && thdr.deserialized_size >= 64 &&
            thdr.handle_count == 3,
         "TLAS header bad: ser=%" PRIu64 " des=%" PRIu64 " handles=%" PRIu64,
         thdr.serialized_size, thdr.deserialized_size, thdr.handle_count);
   CHECK(ahdr.serialized_size == q_sizes[1] && ahdr.deserialized_size >= 64 &&
            ahdr.handle_count == 0,
         "BLAS A header bad: ser=%" PRIu64 " des=%" PRIu64 " handles=%" PRIu64,
         ahdr.serialized_size, ahdr.deserialized_size, ahdr.handle_count);

   uint64_t hdr_handles[3] = {0};
   memcpy(hdr_handles, tlas_bytes + sizeof(thdr), sizeof(hdr_handles));
   CHECK(hdr_handles[0] == blasA.addr && hdr_handles[1] == blasA.addr &&
            hdr_handles[2] == blasB.addr,
         "TLAS bottom addresses mismatch: [%" PRIx64 ",%" PRIx64 ",%" PRIx64
         "] exp [%" PRIx64 ",%" PRIx64 ",%" PRIx64 "]",
         hdr_handles[0], hdr_handles[1], hdr_handles[2],
         (uint64_t)blasA.addr, (uint64_t)blasA.addr, (uint64_t)blasB.addr);

   VkAccelerationStructureCompatibilityKHR compat =
      VK_ACCELERATION_STRUCTURE_COMPATIBILITY_MAX_ENUM_KHR;
   VkAccelerationStructureVersionInfoKHR vi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_VERSION_INFO_KHR,
      .pVersionData = tlas_bytes,
   };
   c->get_as_compat(c->dev, &vi, &compat);
   CHECK(compat == VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR,
         "expected COMPATIBLE for valid TLAS header, got %d", (int)compat);

   uint8_t bad_ver[2 * VK_UUID_SIZE];
   memcpy(bad_ver, tlas_bytes, sizeof(bad_ver));
   bad_ver[0] ^= 0xffu;
   vi.pVersionData = bad_ver;
   c->get_as_compat(c->dev, &vi, &compat);
   CHECK(compat == VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR,
         "expected INCOMPATIBLE for corrupted driverUUID, got %d", (int)compat);

   memcpy(bad_ver, tlas_bytes, sizeof(bad_ver));
   bad_ver[VK_UUID_SIZE] ^= 0xffu;
   c->get_as_compat(c->dev, &vi, &compat);
   CHECK(compat == VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR,
         "expected INCOMPATIBLE for corrupted compatUUID, got %d", (int)compat);

   /* Destroy all original ASes before deserializing! */
   as_destroy(c, &tlas);
   as_destroy(c, &blasA);
   as_destroy(c, &blasB);

   /* Deserialize BLAS A2 & BLAS B2. */
   struct accel blasA2 = {0}, blasB2 = {0};
   blasA2.size = ahdr.deserialized_size;
   blasA2.storage = buf_create(
      c, blasA2.size + 256,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      false);
   VK_CHECK(c->create_as(
      c->dev,
      &(VkAccelerationStructureCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
         .buffer = blasA2.storage.handle,
         .size = blasA2.size,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      },
      NULL, &blasA2.handle));
   blasA2.addr = c->get_as_addr(
      c->dev,
      &(VkAccelerationStructureDeviceAddressInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
         .accelerationStructure = blasA2.handle,
      });

   blasB2.size = bhdr.deserialized_size;
   blasB2.storage = buf_create(
      c, blasB2.size + 256,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      false);
   VK_CHECK(c->create_as(
      c->dev,
      &(VkAccelerationStructureCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
         .buffer = blasB2.storage.handle,
         .size = blasB2.size,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      },
      NULL, &blasB2.handle));
   blasB2.addr = c->get_as_addr(
      c->dev,
      &(VkAccelerationStructureDeviceAddressInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
         .accelerationStructure = blasB2.handle,
      });

   /* Patch serialized TLAS bottom-level handles on CPU, copy to a fresh buffer
    * to exercise CPU-mapped region payload lookup, deserialize, and re-serialize
    * to verify updated bottom handles round-trip. */
   struct buf ser_tlas_copy = buf_create(c, q_sizes[0] + 256, ser_usage, true);
   uint64_t copy_off = align_up(ser_tlas_copy.addr, 256) - ser_tlas_copy.addr;
   uint8_t *copy_bytes = (uint8_t *)ser_tlas_copy.map + copy_off;
   memcpy(copy_bytes, tlas_bytes, (size_t)q_sizes[0]);
   uint64_t new_handles[3] = {blasA2.addr, blasA2.addr, blasB2.addr};
   memcpy(copy_bytes + sizeof(thdr), new_handles, sizeof(new_handles));

   struct accel tlas2 = {0};
   tlas2.size = thdr.deserialized_size;
   tlas2.storage = buf_create(
      c, tlas2.size + 256,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      false);
   VK_CHECK(c->create_as(
      c->dev,
      &(VkAccelerationStructureCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
         .buffer = tlas2.storage.handle,
         .size = tlas2.size,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      },
      NULL, &tlas2.handle));

   struct buf ser_tlas_re = buf_create(c, q_sizes[0] + 256, ser_usage, true);
   uint64_t re_off = align_up(ser_tlas_re.addr, 256) - ser_tlas_re.addr;

   cmd = cmd_begin(c);
   c->cmd_copy_mem_to_as(
      cmd,
      &(VkCopyMemoryToAccelerationStructureInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
         .src.deviceAddress = ser_blasA.addr + blasA_off,
         .dst = blasA2.handle,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
      });
   c->cmd_copy_mem_to_as(
      cmd,
      &(VkCopyMemoryToAccelerationStructureInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
         .src.deviceAddress = ser_blasB.addr + blasB_off,
         .dst = blasB2.handle,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
      });
   c->cmd_copy_mem_to_as(
      cmd,
      &(VkCopyMemoryToAccelerationStructureInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
         .src.deviceAddress = ser_tlas_copy.addr + copy_off,
         .dst = tlas2.handle,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
      });
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   c->cmd_copy_as_to_mem(
      cmd,
      &(VkCopyAccelerationStructureToMemoryInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
         .src = tlas2.handle,
         .dst.deviceAddress = ser_tlas_re.addr + re_off,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
      });
   cmd_submit_wait(c, cmd);

   const uint8_t *re_bytes = (const uint8_t *)ser_tlas_re.map + re_off;
   struct as_serial_hdr re_hdr;
   memcpy(&re_hdr, re_bytes, sizeof(re_hdr));
   CHECK(re_hdr.handle_count == 3,
         "re-serialized TLAS handle_count=%" PRIu64 " != 3",
         re_hdr.handle_count);
   uint64_t re_handles[3] = {0};
   memcpy(re_handles, re_bytes + sizeof(re_hdr), sizeof(re_handles));
   CHECK(re_handles[0] == blasA2.addr && re_handles[1] == blasA2.addr &&
            re_handles[2] == blasB2.addr,
         "re-serialized TLAS bottom handles did not preserve patched addresses");

   /* Also test same-command-buffer Serialize -> Barrier -> Deserialize and
    * trace rays against the deserialized TLAS! */
   struct accel tlas3 = {0};
   tlas3.size = thdr.deserialized_size;
   tlas3.storage = buf_create(
      c, tlas3.size + 256,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      false);
   VK_CHECK(c->create_as(
      c->dev,
      &(VkAccelerationStructureCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
         .buffer = tlas3.storage.handle,
         .size = tlas3.size,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      },
      NULL, &tlas3.handle));

   struct buf ser_same_cb = buf_create(c, q_sizes[0] + 256, ser_usage, false);
   uint64_t same_off = align_up(ser_same_cb.addr, 256) - ser_same_cb.addr;

   struct buf out_buf = buf_create(c, 4 * sizeof(struct tri_ray_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "tri_hit.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "tri_hit.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "tri_hit.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, VK_SHADER_UNUSED_KHR),
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(
      c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
      &(VkRayTracingPipelineCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = 3,
         .pStages = stages,
         .groupCount = 3,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = 1,
         .layout = layout,
      },
      NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));
   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);
   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));
   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas3.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   cmd = cmd_begin(c);
   c->cmd_copy_as_to_mem(
      cmd,
      &(VkCopyAccelerationStructureToMemoryInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
         .src = tlas2.handle,
         .dst.deviceAddress = ser_same_cb.addr + same_off,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
      });
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   c->cmd_copy_mem_to_as(
      cmd,
      &(VkCopyMemoryToAccelerationStructureInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
         .src.deviceAddress = ser_same_cb.addr + same_off,
         .dst = tlas3.handle,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
      });
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct tri_ray_out *res = out_buf.map;
   CHECK(res[0].hit == 1u && res[0].custom_index == 11u,
         "deserialized ray 0 failed: hit=%u custom=%u",
         res[0].hit, res[0].custom_index);
   CHECK(res[1].hit == 1u && res[1].custom_index == 33u,
         "deserialized ray 1 failed: hit=%u custom=%u",
         res[1].hit, res[1].custom_index);
   CHECK(res[2].hit == 1u && res[2].custom_index == 22u,
         "deserialized ray 2 failed: hit=%u custom=%u",
         res[2].hit, res[2].custom_index);
   CHECK(res[3].hit == 0xDEAD0002u,
         "deserialized ray 3 expected miss (0xDEAD0002), got %#x",
         res[3].hit);

   /* Build a brand-new TLAS directly over the deserialized BLASes A2 & B2 and
    * trace rays against it to prove deserialized BLASes are independently valid. */
   VkAccelerationStructureInstanceKHR insts_deser[3] = {
      make_inst(mat_scale_translate(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f), 11u, 0u,
                blasA2.addr),
      make_inst(mat_scale_translate(2.0f, 3.0f, 1.0f, 30.0f, 5.0f, 1.0f), 22u,
                0u, blasA2.addr),
      make_inst(mat_scale_translate(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f), 33u, 0u,
                blasB2.addr),
   };
   struct accel tlas_deser_blas = build_tlas(c, 3, insts_deser);
   memset(out_buf.map, 0, 4 * sizeof(struct tri_ray_out));
   VkWriteDescriptorSetAccelerationStructureKHR as_w2 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas_deser_blas.handle,
   };
   VkWriteDescriptorSet write_tlas2 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &as_w2,
      .dstSet = ds,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
   };
   vkUpdateDescriptorSets(c->dev, 1, &write_tlas2, 0, NULL);

   cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   CHECK(res[0].hit == 1u && res[0].custom_index == 11u,
         "deserialized BLAS ray 0 failed: hit=%u custom=%u",
         res[0].hit, res[0].custom_index);
   CHECK(res[1].hit == 1u && res[1].custom_index == 33u,
         "deserialized BLAS ray 1 failed: hit=%u custom=%u",
         res[1].hit, res[1].custom_index);
   CHECK(res[2].hit == 1u && res[2].custom_index == 22u,
         "deserialized BLAS ray 2 failed: hit=%u custom=%u",
         res[2].hit, res[2].custom_index);
   CHECK(res[3].hit == 0xDEAD0002u,
         "deserialized BLAS ray 3 expected miss (0xDEAD0002), got %#x",
         res[3].hit);

   as_destroy(c, &tlas_deser_blas);
   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   buf_destroy(c, &ser_same_cb);
   buf_destroy(c, &ser_tlas_re);
   buf_destroy(c, &ser_tlas_copy);
   buf_destroy(c, &ser_blasB);
   buf_destroy(c, &ser_blasA);
   buf_destroy(c, &ser_tlas);
   as_destroy(c, &tlas3);
   as_destroy(c, &tlas2);
   as_destroy(c, &blasB2);
   as_destroy(c, &blasA2);
}

/* ============================================================================
 * Case 11: watertightness (closedFan & closedFan2 with NO_DUPLICATE + AnyHit)
 * ============================================================================ */
static void
run_watertight_variant(const struct ctx *c, VkPipeline pipe,
                       VkPipelineLayout layout, VkDescriptorSetLayout dsl,
                       const VkStridedDeviceAddressRegionKHR *rgen,
                       const VkStridedDeviceAddressRegionKHR *miss,
                       const VkStridedDeviceAddressRegionKHR *hit,
                       bool multi_blas)
{
   const uint32_t N = 64u;
   const uint32_t ray_count = N + 1u;
   const double pi2 = 6.283185307179586476925286766559;

   struct buf ray_buf = buf_create(c, ray_count * 4 * sizeof(float),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   struct buf cnt_buf = buf_create(c, ray_count * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   float *rays = ray_buf.map;
   rays[0] = 0.0f;
   rays[1] = 0.0f;
   rays[2] = 0.0f;
   rays[3] = 0.0f;
   for (uint32_t i = 0; i < N; i++) {
      double a = (pi2 * (double)i) / (double)N;
      float vx = (float)cos(a);
      float vy = (float)sin(a);
      rays[(i + 1) * 4 + 0] = 0.5f * vx;
      rays[(i + 1) * 4 + 1] = 0.5f * vy;
      rays[(i + 1) * 4 + 2] = 0.0f;
      rays[(i + 1) * 4 + 3] = 0.0f;
   }

   struct accel *blases = calloc(multi_blas ? N : 1, sizeof(*blases));
   struct accel tlas = {0};

   if (!multi_blas) {
      struct buf vb = buf_create(
         c, N * 9 * sizeof(float),
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         true);
      float *vp = vb.map;
      VkAccelerationStructureGeometryKHR *geoms = calloc(N, sizeof(*geoms));
      VkAccelerationStructureBuildRangeInfoKHR *ranges =
         calloc(N, sizeof(*ranges));
      for (uint32_t i = 0; i < N; i++) {
         double a0 = (pi2 * (double)i) / (double)N;
         double a1 = (pi2 * (double)((i + 1u) % N)) / (double)N;
         float *t = &vp[i * 9];
         t[0] = 0.0f; t[1] = 0.0f; t[2] = -1.0f;
         t[3] = (float)cos(a0); t[4] = (float)sin(a0); t[5] = -1.0f;
         t[6] = (float)cos(a1); t[7] = (float)sin(a1); t[8] = -1.0f;
         geoms[i] = (VkAccelerationStructureGeometryKHR){
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR,
            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .geometry.triangles = {
               .sType =
                  VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
               .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
               .vertexData.deviceAddress = vb.addr + (VkDeviceSize)i * 36u,
               .vertexStride = 12,
               .maxVertex = 2,
               .indexType = VK_INDEX_TYPE_NONE_KHR,
            },
         };
         ranges[i].primitiveCount = 1;
      }
      blases[0] = as_build_geoms(
         c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, N, geoms, ranges);
      free(ranges);
      free(geoms);
      buf_destroy(c, &vb);

      VkAccelerationStructureInstanceKHR inst = make_inst(
         mat_scale_translate(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f), 0u, 0u,
         blases[0].addr);
      tlas = build_tlas(c, 1, &inst);
   } else {
      VkAccelerationStructureInstanceKHR *insts = calloc(N, sizeof(*insts));
      for (uint32_t i = 0; i < N; i++) {
         double a0 = (pi2 * (double)i) / (double)N;
         double a1 = (pi2 * (double)((i + 1u) % N)) / (double)N;
         float tri[9] = {
            0.0f, 0.0f, -1.0f,
            (float)cos(a0), (float)sin(a0), -1.0f,
            (float)cos(a1), (float)sin(a1), -1.0f,
         };
         blases[i] = build_tri_blas_2geom(
            c, tri, 1, NULL, 0,
            VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR);
         insts[i] = make_inst(
            mat_scale_translate(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f), i, 0u,
            blases[i].addr);
      }
      tlas = build_tlas(c, N, insts);
      free(insts);
   }

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi1 = {ray_buf.handle, 0, VK_WHOLE_SIZE};
   VkDescriptorBufferInfo bi2 = {cnt_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[3] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi1},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 2,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi2},
   };
   vkUpdateDescriptorSets(c->dev, 3, writes, 0, NULL);

   VkStridedDeviceAddressRegionKHR empty = {0};
   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, rgen, miss, hit, &empty, ray_count, 1, 1);
   cmd_submit_wait(c, cmd);

   const uint32_t *counts = cnt_buf.map;
   for (uint32_t i = 0; i < ray_count; i++) {
      CHECK(counts[i] == 1u,
            "watertightness (%s) ray %u: count=%u (expected 1)",
            multi_blas ? "closedFan2" : "closedFan", i, counts[i]);
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   as_destroy(c, &tlas);
   for (uint32_t i = 0; i < (multi_blas ? N : 1u); i++)
      as_destroy(c, &blases[i]);
   free(blases);
   buf_destroy(c, &cnt_buf);
   buf_destroy(c, &ray_buf);
}

static void
case_watertightness(const struct ctx *c)
{
   VkDescriptorSetLayoutBinding bindings[3] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
          VK_SHADER_STAGE_MISS_BIT_KHR,
       NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 3,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "watertight.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "watertight.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "watertight.rchit.spv");
   VkShaderModule m_rahit = load_shader(c, "watertight.rahit.spv");
   VkPipelineShaderStageCreateInfo stages[4] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
      stage_ci(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, m_rahit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, 3),
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(
      c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
      &(VkRayTracingPipelineCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = 4,
         .pStages = stages,
         .groupCount = 3,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = 1,
         .layout = layout,
      },
      NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));
   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);
   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};

   run_watertight_variant(c, pipe, layout, dsl, &rgen, &miss, &hit, false);
   run_watertight_variant(c, pipe, layout, dsl, &rgen, &miss, &hit, true);

   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyShaderModule(c->dev, m_rahit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
}

/* ============================================================================
 * Case 13: limits (a stack deeper than usual, a launch that tiles would pad
 *          beyond 2^31, and two surfaces closer than an edge's rounding)
 * ============================================================================ */
struct small_pipe {
   VkDescriptorSetLayout dsl;
   VkPipelineLayout layout;
   VkPipeline pipe;
   VkDescriptorPool dpool;
   VkDescriptorSet ds;
   struct buf sbt, rays, out;
   VkStridedDeviceAddressRegionKHR rgen, miss, hit;
};

/* Raygen, miss and any-hit shaders; the last two may be left out. */
static struct small_pipe
small_pipe_create(const struct ctx *c, const struct accel *tlas,
                  const char *rgen, const char *rmiss, const char *rahit,
                  uint32_t depth)
{
   struct small_pipe p = {0};
   const VkShaderStageFlags all =
      VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
      VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
   const VkDescriptorSetLayoutBinding bindings[3] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, all, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, all, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, all, NULL},
   };
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 3,
         .pBindings = bindings,
      },
      NULL, &p.dsl));
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &p.dsl,
      },
      NULL, &p.layout));

   VkShaderModule modules[3] = {load_shader(c, rgen)};
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, modules[0])};
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {group_general(0)};
   uint32_t count = 1;
   if (rmiss) {
      modules[count] = load_shader(c, rmiss);
      stages[count] = stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, modules[count]);
      groups[count] = group_general(count);
      count++;
   }
   if (rahit) {
      modules[count] = load_shader(c, rahit);
      stages[count] = stage_ci(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, modules[count]);
      groups[count] = group_tri_hit(VK_SHADER_UNUSED_KHR, count);
      count++;
   }
   VK_CHECK(c->create_rt_pipelines(
      c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
      &(VkRayTracingPipelineCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = count,
         .pStages = stages,
         .groupCount = count,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = depth,
         .layout = p.layout,
      },
      NULL, &p.pipe));
   for (uint32_t i = 0; i < count; i++)
      vkDestroyShaderModule(c->dev, modules[i], NULL);

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t step = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, p.pipe, 0, count, count * hsz, handles));
   p.sbt = sbt_alloc(c, step * 3);
   const uint64_t at = align_up(p.sbt.addr, step);
   for (uint32_t i = 0; i < count; i++)
      memcpy((uint8_t *)p.sbt.map + (at - p.sbt.addr) + i * step,
             handles + i * hsz, hsz);
   p.rgen = (VkStridedDeviceAddressRegionKHR){at, step, step};
   if (rmiss)
      p.miss = (VkStridedDeviceAddressRegionKHR){at + step, step, step};
   if (rahit)
      p.hit = (VkStridedDeviceAddressRegionKHR){at + (count - 1) * step, step,
                                                step};

   p.rays = buf_create(c, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   p.out = buf_create(c, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   memset(p.rays.map, 0, 4096);
   memset(p.out.map, 0, 4096);
   const VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
   };
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &p.dpool));
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = p.dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &p.dsl,
      },
      &p.ds));
   const VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas->handle,
   };
   const VkDescriptorBufferInfo infos[2] = {{p.rays.handle, 0, VK_WHOLE_SIZE},
                                            {p.out.handle, 0, VK_WHOLE_SIZE}};
   VkWriteDescriptorSet writes[3];
   for (uint32_t i = 0; i < 3; i++)
      writes[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .pNext = i ? NULL : &as_w,
         .dstSet = p.ds,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = bindings[i].descriptorType,
         .pBufferInfo = i ? &infos[i - 1] : NULL,
      };
   vkUpdateDescriptorSets(c->dev, 3, writes, 0, NULL);
   return p;
}

static const uint32_t *
small_pipe_run(const struct ctx *c, const struct small_pipe *p, uint32_t w,
               uint32_t h, uint32_t d)
{
   const VkStridedDeviceAddressRegionKHR none = {0};
   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, p->pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                           p->layout, 0, 1, &p->ds, 0, NULL);
   c->cmd_trace_rays(cmd, &p->rgen, &p->miss, &p->hit, &none, w, h, d);
   cmd_submit_wait(c, cmd);
   return p->out.map;
}

static void
small_pipe_destroy(const struct ctx *c, struct small_pipe *p)
{
   vkDestroyDescriptorPool(c->dev, p->dpool, NULL);
   vkDestroyPipeline(c->dev, p->pipe, NULL);
   vkDestroyPipelineLayout(c->dev, p->layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
   buf_destroy(c, &p->out);
   buf_destroy(c, &p->rays);
   buf_destroy(c, &p->sbt);
}

/* `only`: "near", "deep" or "narrow", or NULL for all */
static void
case_limits(const struct ctx *c, const char *only)
{
   struct accel empty = build_tlas(c, 0, NULL);
   const uint32_t *out;

   if (!only || !strcmp(only, "near")) {
      /* The same triangle twice, two units in the last place apart. A ray near
       * its edge meets both, whatever the shader does with the first. */
      const float tri[9] = {0, 0, -1, 1, 0, -1, 0, 1, -1};
      struct accel blas = build_tri_blas_2geom(c, tri, 1, NULL, 0, 0);
      const VkAccelerationStructureInstanceKHR insts[2] = {
         make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr),
         make_inst(mat_scale_translate(1, 1, 1, 0, 0, -0x1p-22f), 1, 0, blas.addr),
      };
      struct accel tlas = build_tlas(c, 2, insts);
      struct small_pipe near =
         small_pipe_create(c, &tlas, "watertight.rgen.spv", "watertight.rmiss.spv",
                           "ignore_all.rahit.spv", 1);
      float *ray = near.rays.map;
      ray[0] = 0x1p-18f;
      ray[1] = 0.25f;
      out = small_pipe_run(c, &near, 1, 1, 1);
      CHECK(out[0] == 10002u, "two surfaces: %u, expected 2 any-hits and a miss",
            out[0]);
      small_pipe_destroy(c, &near);
      as_destroy(c, &tlas);
      as_destroy(c, &blas);
   }

   if (c->rt_props.maxRayRecursionDepth >= 31u &&
       (!only || !strcmp(only, "deep"))) {
      struct small_pipe deep = small_pipe_create(
         c, &empty, "limit_deep.rgen.spv", "limit_deep.rmiss.spv", NULL, 31);
      out = small_pipe_run(c, &deep, 100, 1, 1);
      for (uint32_t i = 0; i < 100; i++)
         CHECK(out[i] == 62u, "deep: launch %u got %u, expected 62", i, out[i]);
      small_pipe_destroy(c, &deep);
   }

   if (!only || !strcmp(only, "narrow")) {
      struct small_pipe narrow =
         small_pipe_create(c, &empty, "limit_narrow.rgen.spv", NULL, NULL, 1);
      out = small_pipe_run(c, &narrow, 1, 32768, 8193);
      CHECK(out[0] == 32768u, "narrow: %u launches in the last layer of 32768",
            out[0]);
      small_pipe_destroy(c, &narrow);
   }
   as_destroy(c, &empty);
}

/* ============================================================================
 * Case 14: many (pipelines of hundreds of shaders: right, and made in time)
 * ============================================================================ */
#define MANY_MAX 300u

static uint32_t
many_value(uint32_t id, uint32_t count, bool nested, uint32_t left,
           uint32_t salt)
{
   uint32_t own = id + salt;
   for (uint32_t i = 0; i < 1u + id % 3u; i++)
      own += (id + i) % 64u * 7u; /* what the buffer holds */
   if (nested && left > 0)
      own += 1000u * many_value((id + 1u) % count, count, nested, left - 1u, salt);
   return own;
}

static double
seconds(void)
{
   struct timespec t;
   timespec_get(&t, TIME_UTC);
   return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void
run_many(const struct ctx *c, const struct accel *tlas, uint32_t count,
         bool nested)
{
   /* Its descriptors, buffers and layout, with a pipeline of its own */
   struct small_pipe p = small_pipe_create(c, tlas, "many.rgen.spv", NULL, NULL,
                                           nested ? 4 : 1);
   vkDestroyPipeline(c->dev, p.pipe, NULL);

   static uint32_t constants[MANY_MAX][4];
   static VkSpecializationInfo specs[MANY_MAX];
   static VkPipelineShaderStageCreateInfo stages[MANY_MAX + 1];
   static VkRayTracingShaderGroupCreateInfoKHR groups[MANY_MAX + 1];
   static const VkSpecializationMapEntry entries[4] = {
      {0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
   const uint32_t salt = (uint32_t)(seconds() * 1000.0) & 0xffffffu;
   VkShaderModule rgen = load_shader(c, "many.rgen.spv");
   VkShaderModule rmiss = load_shader(c, "many.rmiss.spv");
   stages[0] = stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, rgen);
   groups[0] = group_general(0);
   for (uint32_t i = 0; i < count; i++) {
      constants[i][0] = i;
      constants[i][1] = count;
      constants[i][2] = nested;
      constants[i][3] = salt;
      specs[i] = (VkSpecializationInfo){4, entries, 16, constants[i]};
      stages[i + 1] = stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, rmiss);
      stages[i + 1].pSpecializationInfo = &specs[i];
      groups[i + 1] = group_general(i + 1);
   }
   const double start = seconds();
   VK_CHECK(c->create_rt_pipelines(
      c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
      &(VkRayTracingPipelineCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = count + 1,
         .pStages = stages,
         .groupCount = count + 1,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = nested ? 4 : 1,
         .layout = p.layout,
      },
      NULL, &p.pipe));
   const double took = seconds() - start;
   vkDestroyShaderModule(c->dev, rgen, NULL);
   vkDestroyShaderModule(c->dev, rmiss, NULL);

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t step = c->rt_props.shaderGroupBaseAlignment;
   static uint8_t handles[(MANY_MAX + 1) * 64];
   VK_CHECK(c->get_rt_handles(c->dev, p.pipe, 0, count + 1, (count + 1) * hsz,
                              handles));
   buf_destroy(c, &p.sbt);
   p.sbt = sbt_alloc(c, step * (count + 1));
   const uint64_t at = align_up(p.sbt.addr, step);
   for (uint32_t i = 0; i <= count; i++)
      memcpy((uint8_t *)p.sbt.map + (at - p.sbt.addr) + i * step,
             handles + i * hsz, hsz);
   p.rgen = (VkStridedDeviceAddressRegionKHR){at, step, step};
   p.miss = (VkStridedDeviceAddressRegionKHR){at + step, step, step * count};
   uint32_t *words = p.rays.map;
   for (uint32_t i = 0; i < 64; i++)
      words[i] = i * 7u;

   const double run = seconds();
   const uint32_t *out = small_pipe_run(c, &p, count, 1, 1);
   const double first = seconds() - run;
   for (uint32_t i = 0; i < count; i++) {
      const uint32_t want = many_value(i, count, nested, 3, salt);
      CHECK(out[i] == want, "many (%u%s): shader %u gave %u, expected %u", count,
            nested ? ", nested" : "", i, out[i], want);
   }
   /* Metal's compiler may do its part only now. */
   printf("%u shaders%s: %.2f s, first run %.2f s\n", count,
          nested ? " that trace on" : "", took, first);
   CHECK(took + first < 20.0, "many: %.1f s for one pipeline", took + first);
   small_pipe_destroy(c, &p);
}

/* Every report of every intersection shader may call every any-hit shader. */
static void
run_many_boxes(const struct ctx *c, const struct accel *tlas)
{
   struct small_pipe p =
      small_pipe_create(c, tlas, "many.rgen.spv", NULL, NULL, 1);
   VkShaderModule m[3] = {load_shader(c, "many.rgen.spv"),
                          load_shader(c, "many_box.rint.spv"),
                          load_shader(c, "many_box.rahit.spv")};
   VkPipelineShaderStageCreateInfo stages[1 + 8 + 20];
   VkRayTracingShaderGroupCreateInfoKHR groups[1 + 20];
   static const VkSpecializationMapEntry entry = {0, 0, 4};
   uint32_t ids[20];
   VkSpecializationInfo specs[20];
   for (uint32_t i = 0; i < 20; i++) {
      ids[i] = i;
      specs[i] = (VkSpecializationInfo){1, &entry, 4, &ids[i]};
   }
   uint32_t n = 0;
   stages[n++] = stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m[0]);
   for (uint32_t i = 0; i < 8; i++) {
      stages[n] = stage_ci(VK_SHADER_STAGE_INTERSECTION_BIT_KHR, m[1]);
      stages[n++].pSpecializationInfo = &specs[i];
   }
   for (uint32_t i = 0; i < 20; i++) {
      stages[n] = stage_ci(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, m[2]);
      stages[n++].pSpecializationInfo = &specs[i];
   }
   groups[0] = group_general(0);
   for (uint32_t i = 0; i < 20; i++)
      groups[i + 1] = group_proc_hit(VK_SHADER_UNUSED_KHR, 9 + i, 1 + i % 8);
   VkPipeline pipe;
   const double start = seconds();
   VK_CHECK(c->create_rt_pipelines(
      c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
      &(VkRayTracingPipelineCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = n,
         .pStages = stages,
         .groupCount = 21,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = 1,
         .layout = p.layout,
      },
      NULL, &pipe));
   const double took = seconds() - start;
   printf("8 intersection, 20 any-hit shaders: %.2f s\n", took);
   CHECK(took < 20.0, "boxes: %.1f s for one pipeline", took);
   vkDestroyPipeline(c->dev, pipe, NULL);
   for (uint32_t i = 0; i < 3; i++)
      vkDestroyShaderModule(c->dev, m[i], NULL);
   small_pipe_destroy(c, &p);
}

/* Makes and drops the same pipeline over and over, for a look at the memory of
 * whoever compiles it; not one of the cases that run.sh runs. */
static void
case_churn(const struct ctx *c, uint32_t rounds)
{
   struct accel empty = build_tlas(c, 0, NULL);
   const double start = seconds();
   for (uint32_t i = 0; i < rounds; i++) {
      struct small_pipe p =
         small_pipe_create(c, &empty, "many.rgen.spv", "many.rmiss.spv",
                           "ignore_all.rahit.spv", 1);
      small_pipe_run(c, &p, 1, 1, 1);
      small_pipe_destroy(c, &p);
   }
   printf("%u pipelines in %.1f s\n", rounds, seconds() - start);
   as_destroy(c, &empty);
}

/* `many N`: only N shaders that trace on, for a look at the compiler's time */
static void
case_many_of(const struct ctx *c, uint32_t count)
{
   struct accel empty = build_tlas(c, 0, NULL);
   run_many(c, &empty, count < MANY_MAX ? count : MANY_MAX, true);
   as_destroy(c, &empty);
}

static void
case_many(const struct ctx *c)
{
   struct accel empty = build_tlas(c, 0, NULL);
   static const uint32_t counts[] = {4, 32, MANY_MAX};
   for (uint32_t i = 0; i < 3; i++) {
      run_many(c, &empty, counts[i], false);
      run_many(c, &empty, counts[i], true);
   }
   run_many_boxes(c, &empty);
   as_destroy(c, &empty);
}

/* ============================================================================
 * Case 12: incoming-flags (gl_IncomingRayFlagsEXT with pipeline SKIP_AABBS /
 *          SKIP_TRIANGLES via flags and maintenance5 flags2 + repeated traces)
 * ============================================================================ */
static uint32_t
expected_incoming_flag(uint32_t n, uint32_t base_ray_flags,
                       bool pipe_skip_tris, bool geom_opaque, uint32_t stage)
{
   const uint32_t SENTINEL = 0x7F000000u;
   bool ray_opaque = (n & 1u) != 0;
   bool ray_no_opaque = (n & 2u) != 0 && !ray_opaque;
   bool ray_term = (n & 4u) != 0;
   bool ray_skip_chit = (n & 8u) != 0;
   bool ray_cull_back = (n & 16u) != 0;
   bool ray_cull_front = (n & 32u) != 0 && !ray_cull_back;
   bool ray_cull_opaque = (n & 64u) != 0 && !ray_opaque && !ray_no_opaque;
   bool ray_cull_no_opaque =
      (n & 128u) != 0 && !ray_opaque && !ray_no_opaque && !ray_cull_opaque;

   /* Per Vulkan spec, pipeline skip flags must NOT appear in IncomingRayFlagsEXT. */
   uint32_t v = base_ray_flags |
                (ray_opaque ? 1u : 0u) | (ray_no_opaque ? 2u : 0u) |
                (ray_term ? 4u : 0u) | (ray_skip_chit ? 8u : 0u) |
                (ray_cull_back ? 16u : 0u) | (ray_cull_front ? 32u : 0u) |
                (ray_cull_opaque ? 64u : 0u) | (ray_cull_no_opaque ? 128u : 0u);

   if (stage == 1u && ray_skip_chit)
      return SENTINEL;
   if (stage == 0u && (ray_opaque || (geom_opaque && !ray_opaque && !ray_no_opaque)))
      return SENTINEL;
   if (geom_opaque ? ray_cull_opaque : ray_cull_no_opaque)
      return SENTINEL;
   if (ray_cull_front)
      return SENTINEL;
   if (pipe_skip_tris || (base_ray_flags & 256u))
      return SENTINEL;
   return v;
}

static void
case_incoming_flags(const struct ctx *c)
{
   const uint32_t W = 16u, H = 16u, N = W * H;
   float verts[256 * 9];
   for (uint32_t n = 0; n < N; n++) {
      uint32_t x = n % W, y = n / W;
      float x0 = (float)x / (float)W;
      float y0 = (float)y / (float)H;
      float x1 = (float)(x + 1u) / (float)W;
      float y1 = (float)(y + 1u) / (float)H;
      float xm = 0.5f * (x0 + x1);
      float ym = 0.5f * (y0 + y1);
      float *v = &verts[n * 9];
      /* Front-facing triangle for ray (0,0,-1) */
      v[0] = x0; v[1] = y0; v[2] = -1.0f;
      v[3] = x1; v[4] = ym; v[5] = -1.0f;
      v[6] = xm; v[7] = y1; v[8] = -1.0f;
   }
   struct accel blas = build_tri_blas_2geom(c, verts, N, NULL, 0, 0u);
   VkAccelerationStructureInstanceKHR inst = make_inst(
      mat_scale_translate(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f), 0u, 0u,
      blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   struct buf out_buf = buf_create(c, (4u + N) * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
          VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
       NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "inc_flags.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "inc_flags.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "inc_flags.rchit.spv");
   VkShaderModule m_rahit = load_shader(c, "inc_flags.rahit.spv");
   VkPipelineShaderStageCreateInfo stages[4] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
      stage_ci(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, m_rahit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, 3),
   };

   /* Test 1: VkPipelineCreateFlags SKIP_AABBS
    * Test 2: VkPipelineCreateFlags2CreateInfoKHR (maintenance5) SKIP_AABBS
    * Test 3: VkPipelineCreateFlags2CreateInfoKHR (maintenance5) SKIP_TRIANGLES */
   const uint32_t pipe_count = c->has_maintenance5 ? 3u : 1u;
   VkPipeline pipes[3] = {0};

   VkRayTracingPipelineCreateInfoKHR pci0 = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .flags = VK_PIPELINE_CREATE_RAY_TRACING_SKIP_AABBS_BIT_KHR,
      .stageCount = 4,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci0, NULL, &pipes[0]));

   if (c->has_maintenance5) {
      VkPipelineCreateFlags2CreateInfoKHR f2_aabb = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
         .flags = VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR,
      };
      VkRayTracingPipelineCreateInfoKHR pci1 = pci0;
      pci1.pNext = &f2_aabb;
      pci1.flags = 0;
      VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                      &pci1, NULL, &pipes[1]));

      VkPipelineCreateFlags2CreateInfoKHR f2_tri = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
         .flags = VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR,
      };
      VkRayTracingPipelineCreateInfoKHR pci2 = pci0;
      pci2.pNext = &f2_tri;
      pci2.flags = 0;
      VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                      &pci2, NULL, &pipes[2]));
   }

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   uint32_t *out = out_buf.map;
   for (uint32_t p = 0; p < pipe_count; p++) {
      const bool pipe_skip_tris = (p == 2u);
      uint8_t handles[3 * 64] = {0};
      VK_CHECK(c->get_rt_handles(c->dev, pipes[p], 0, 3, 3 * hsz, handles));
      memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
      memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
      memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

      const uint32_t base_modes[2] = {0u, 512u};
      for (uint32_t bm = 0; bm < (pipe_skip_tris ? 1u : 2u); bm++) {
         for (uint32_t stage = 0; stage < 2u; stage++) {
            out[0] = base_modes[bm];
            out[1] = stage;
            out[2] = 0u;
            out[3] = 0u;
            for (uint32_t n = 0; n < N; n++)
               out[4u + n] = 0x7F000000u;

            /* Exercise 8 back-to-back dispatches in one command buffer to
             * verify scratch reuse barriers and coherency under load. */
            VkCommandBuffer cmd = cmd_begin(c);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                              pipes[p]);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                    layout, 0, 1, &ds, 0, NULL);
            for (uint32_t rep = 0; rep < 8u; rep++) {
               c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, W, H, 1);
               cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }
            cmd_submit_wait(c, cmd);

            for (uint32_t n = 0; n < N; n++) {
               uint32_t exp = expected_incoming_flag(n, base_modes[bm],
                                                     pipe_skip_tris, false,
                                                     stage);
               CHECK(out[4u + n] == exp,
                     "incoming-flags pipe=%u base=0x%x stage=%u n=%u: got=0x%x exp=0x%x",
                     p, base_modes[bm], stage, n, out[4u + n], exp);
            }
         }
      }
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   for (uint32_t p = 0; p < pipe_count; p++)
      vkDestroyPipeline(c->dev, pipes[p], NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyShaderModule(c->dev, m_rahit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

int
main(int argc, char **argv)
{
   if (argc < 2) {
      fprintf(stderr,
              "Usage: %s <raygen-miss|triangle-hit|sbt-records|anyhit|"
              "procedural-aabb|callable|recursion|indirect|"
              "shaders-from-lib|as-serialize|watertightness|incoming-flags|limits|many|"
              "--check-kill-switch|--check-default-on>\n",
              argv[0]);
      return 2;
   }

   if (strcmp(argv[1], "--check-kill-switch") == 0) {
      check_extension_toggle(false);
      return 0;
   }
   if (strcmp(argv[1], "--check-default-on") == 0) {
      check_extension_toggle(true);
      return 0;
   }

   struct ctx c;
   ctx_init(&c);

   if (strcmp(argv[1], "raygen-miss") == 0)
      case_raygen_miss(&c);
   else if (strcmp(argv[1], "triangle-hit") == 0)
      case_triangle_hit(&c);
   else if (strcmp(argv[1], "sbt-records") == 0)
      case_sbt_records(&c);
   else if (strcmp(argv[1], "anyhit") == 0)
      case_anyhit(&c);
   else if (strcmp(argv[1], "procedural-aabb") == 0)
      case_procedural_aabb(&c);
   else if (strcmp(argv[1], "callable") == 0)
      case_callable(&c);
   else if (strcmp(argv[1], "recursion") == 0)
      case_recursion(&c);
   else if (strcmp(argv[1], "indirect") == 0)
      case_indirect(&c);
   else if (strcmp(argv[1], "shaders-from-lib") == 0)
      case_shaders_from_lib(&c);
   else if (strcmp(argv[1], "as-serialize") == 0)
      case_as_serialize(&c);
   else if (strcmp(argv[1], "watertightness") == 0)
      case_watertightness(&c);
   else if (strcmp(argv[1], "limits") == 0)
      case_limits(&c, argc > 2 ? argv[2] : NULL);
   else if (strcmp(argv[1], "churn") == 0)
      case_churn(&c, argc > 2 ? (uint32_t)atoi(argv[2]) : 1000);
   else if (strcmp(argv[1], "many") == 0 && argc > 2)
      case_many_of(&c, (uint32_t)atoi(argv[2]));
   else if (strcmp(argv[1], "many") == 0)
      case_many(&c);
   else if (strcmp(argv[1], "incoming-flags") == 0)
      case_incoming_flags(&c);
   else {
      fprintf(stderr, "Unknown case: %s\n", argv[1]);
      ctx_fini(&c);
      return 2;
   }

   ctx_fini(&c);
   return 0;
}
