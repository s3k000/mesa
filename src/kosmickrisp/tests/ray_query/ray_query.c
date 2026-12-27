/*
 * Headless RT v2 & Ray Query regression suite for KosmicKrisp / Kosmodrom.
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

#define SKIP_CODE 77
#define TIMEOUT_NS (10ull * 1000ull * 1000ull * 1000ull)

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
   return (v + a - 1) & ~(a - 1);
}

static bool
nearf(float a, float b, float eps)
{
   return fabsf(a - b) <= eps;
}

static uint16_t
f32_to_f16(float f)
{
   uint32_t u;
   memcpy(&u, &f, 4);
   uint32_t sign = (u >> 16) & 0x8000u;
   int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
   uint32_t mant = u & 0x7fffffu;
   if (exp <= 0) {
      if (exp < -10)
         return (uint16_t)sign;
      mant = (mant | 0x800000u) >> (1 - exp);
      return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
   }
   if (exp >= 31)
      return (uint16_t)(sign | 0x7c00u);
   return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

struct ray_in {
   float origin[3];
   float tmin;
   float dir[3];
   float tmax;
   uint32_t flags;
   uint32_t cull_mask;
   uint32_t mode;
   uint32_t skip_geom;
};

struct hit_out {
   uint32_t hit_type;
   float t;
   uint32_t custom_index;
   uint32_t instance_id;
   uint32_t sbt_offset;
   uint32_t geom_index;
   uint32_t prim_index;
   uint32_t front_face;
   float bary[2];
   uint32_t candidate_count;
   uint32_t ray_flags;
   float obj_origin_tmin[4];
   float obj_dir_aabb_opaque[4];
   float otw_col3_wto_col3x[4];
   float wto_col3yz_world_ox_oy[4];
   float world_dir_oz[4];
};

struct pos_hit_out {
   uint32_t hit_type;
   float t;
   uint32_t custom_index;
   uint32_t instance_id;
   uint32_t sbt_offset;
   uint32_t geom_index;
   uint32_t prim_index;
   uint32_t saw_candidate;
   float v0[4];
   float v1[4];
   float v2[4];
   float cand_v0[4];
   float cand_v1[4];
   float cand_v2[4];
};

_Static_assert(sizeof(struct ray_in) == 48, "ray_in layout");
_Static_assert(sizeof(struct hit_out) == 128, "hit_out layout");
_Static_assert(sizeof(struct pos_hit_out) == 128, "pos_hit_out layout");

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
   VkDeviceSize update_scratch;
};

struct ctx {
   VkInstance instance;
   VkPhysicalDevice pdev;
   VkPhysicalDeviceProperties props;
   VkPhysicalDeviceMemoryProperties mem_props;
   VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props;
   VkDevice dev;
   uint32_t gfx_family;
   uint32_t xfer_family;
   bool has_xfer_family;
   VkQueue gfx_queue;
   VkQueue xfer_queue;
   VkCommandPool gfx_pool;
   VkCommandPool xfer_pool;
   bool has_pos_fetch;
   bool has_mesh;
   bool has_vert_stores;
   uint32_t scratch_align;

   PFN_vkGetAccelerationStructureBuildSizesKHR get_as_sizes;
   PFN_vkCreateAccelerationStructureKHR create_as;
   PFN_vkDestroyAccelerationStructureKHR destroy_as;
   PFN_vkGetAccelerationStructureDeviceAddressKHR get_as_addr;
   PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_as;
   PFN_vkCmdCopyAccelerationStructureKHR cmd_copy_as;
   PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmd_write_as_props;
   PFN_vkCmdDrawMeshTasksEXT cmd_draw_mesh;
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

static VkDeviceAddress
aligned_addr(const struct buf *b, uint64_t align)
{
   return align_up(b->addr, align);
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
cmd_begin_pool(const struct ctx *c, VkCommandPool pool)
{
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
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
cmd_submit_wait_queue(const struct ctx *c, VkQueue queue, VkCommandPool pool,
                      VkCommandBuffer cmd)
{
   VK_CHECK(vkEndCommandBuffer(cmd));
   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   VK_CHECK(vkCreateFence(c->dev, &fci, NULL, &fence));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
   VK_CHECK(vkWaitForFences(c->dev, 1, &fence, VK_TRUE, TIMEOUT_NS));
   vkDestroyFence(c->dev, fence, NULL);
   vkFreeCommandBuffers(c->dev, pool, 1, &cmd);
}

static VkCommandBuffer
cmd_begin(const struct ctx *c)
{
   return cmd_begin_pool(c, c->gfx_pool);
}

static void
cmd_submit_wait(const struct ctx *c, VkCommandBuffer cmd)
{
   cmd_submit_wait_queue(c, c->gfx_queue, c->gfx_pool, cmd);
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
ctx_init(struct ctx *c, bool need_pos_fetch, bool need_mesh, bool need_multiq)
{
   memset(c, 0, sizeof(*c));
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "kosm-ray-query",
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
      uint32_t ec = 0;
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, NULL);
      VkExtensionProperties *exts = calloc(ec, sizeof(*exts));
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, exts);

      bool ok = has_ext(exts, ec, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                has_ext(exts, ec, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                has_ext(exts, ec, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
      bool pf =
         has_ext(exts, ec, VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
      bool ms = has_ext(exts, ec, VK_EXT_MESH_SHADER_EXTENSION_NAME);
      free(exts);
      if (!ok)
         continue;
      if (need_pos_fetch && !pf)
         continue;

      VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      };
      VkPhysicalDeviceRayQueryFeaturesKHR rqf = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
         .pNext = &asf,
      };
      VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR pff = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
         .pNext = &rqf,
      };
      VkPhysicalDeviceMeshShaderFeaturesEXT msf = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
         .pNext = &pff,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
         .pNext = ms ? (void *)&msf : (void *)&pff,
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
      if (!asf.accelerationStructure || !rqf.rayQuery ||
          !f12.bufferDeviceAddress || !f12.timelineSemaphore ||
          !f13.synchronization2 || !f13.dynamicRendering)
         continue;
      if (need_pos_fetch && !pff.rayTracingPositionFetch)
         continue;

      c->pdev = devs[i];
      c->has_pos_fetch = pf && pff.rayTracingPositionFetch;
      c->has_mesh = ms && msf.meshShader && msf.taskShader;
      c->has_vert_stores = f2.features.vertexPipelineStoresAndAtomics != 0;
      found = true;
      break;
   }
   free(devs);
   if (!found) {
      fprintf(stderr, "No physical device meeting RT v2 requirements\n");
      exit(SKIP_CODE);
   }

   c->as_props.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &c->as_props,
   };
   vkGetPhysicalDeviceProperties2(c->pdev, &p2);
   c->props = p2.properties;
   c->scratch_align =
      c->as_props.minAccelerationStructureScratchOffsetAlignment
         ? c->as_props.minAccelerationStructureScratchOffsetAlignment
         : 256u;
   vkGetPhysicalDeviceMemoryProperties(c->pdev, &c->mem_props);

   printf("Device: %s (Vulkan %u.%u.%u, maxGeom=%" PRIu64 ", maxInst=%" PRIu64
          ", maxPrim=%" PRIu64 ", scratchAlign=%u, posFetch=%d, mesh=%d)\n",
          c->props.deviceName, VK_API_VERSION_MAJOR(c->props.apiVersion),
          VK_API_VERSION_MINOR(c->props.apiVersion),
          VK_API_VERSION_PATCH(c->props.apiVersion),
          (uint64_t)c->as_props.maxGeometryCount,
          (uint64_t)c->as_props.maxInstanceCount,
          (uint64_t)c->as_props.maxPrimitiveCount, c->scratch_align,
          c->has_pos_fetch, c->has_mesh);

   uint32_t qfc = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(c->pdev, &qfc, NULL);
   VkQueueFamilyProperties *qfp = calloc(qfc, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(c->pdev, &qfc, qfp);

   c->gfx_family = UINT32_MAX;
   c->xfer_family = UINT32_MAX;
   for (uint32_t i = 0; i < qfc; i++) {
      VkQueueFlags fl = qfp[i].queueFlags;
      if (c->gfx_family == UINT32_MAX &&
          (fl & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
             (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
         c->gfx_family = i;
      } else if (c->xfer_family == UINT32_MAX &&
                 (fl & VK_QUEUE_TRANSFER_BIT) &&
                 !(fl & VK_QUEUE_GRAPHICS_BIT)) {
         c->xfer_family = i;
         c->has_xfer_family = true;
      }
   }
   free(qfp);
   CHECK(c->gfx_family != UINT32_MAX, "no graphics+compute queue family");
   if (need_multiq && !c->has_xfer_family) {
      fprintf(stderr, "No separate transfer queue family\n");
      exit(SKIP_CODE);
   }

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qcis[2];
   uint32_t qci_count = 0;
   qcis[qci_count++] = (VkDeviceQueueCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = c->gfx_family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   if (c->has_xfer_family) {
      qcis[qci_count++] = (VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = c->xfer_family,
         .queueCount = 1,
         .pQueuePriorities = &prio,
      };
   }

   const char *enabled_exts[8];
   uint32_t enabled_ext_count = 0;
   enabled_exts[enabled_ext_count++] =
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME;
   enabled_exts[enabled_ext_count++] = VK_KHR_RAY_QUERY_EXTENSION_NAME;
   enabled_exts[enabled_ext_count++] =
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
   if (c->has_pos_fetch)
      enabled_exts[enabled_ext_count++] =
         VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME;
   if (need_mesh && c->has_mesh)
      enabled_exts[enabled_ext_count++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;

   VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR rqf = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &asf,
      .rayQuery = VK_TRUE,
   };
   void *tail = &rqf;
   VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR pff = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
      .pNext = tail,
      .rayTracingPositionFetch = VK_TRUE,
   };
   if (c->has_pos_fetch)
      tail = &pff;
   VkPhysicalDeviceMeshShaderFeaturesEXT msf = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = tail,
      .taskShader = VK_TRUE,
      .meshShader = VK_TRUE,
   };
   if (need_mesh && c->has_mesh)
      tail = &msf;
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = tail,
      .bufferDeviceAddress = VK_TRUE,
      .timelineSemaphore = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
      .features = {
         .vertexPipelineStoresAndAtomics =
            c->has_vert_stores ? VK_TRUE : VK_FALSE,
      },
   };

   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = qci_count,
      .pQueueCreateInfos = qcis,
      .enabledExtensionCount = enabled_ext_count,
      .ppEnabledExtensionNames = enabled_exts,
   };
   VK_CHECK(vkCreateDevice(c->pdev, &dci, NULL, &c->dev));

   vkGetDeviceQueue(c->dev, c->gfx_family, 0, &c->gfx_queue);
   if (c->has_xfer_family)
      vkGetDeviceQueue(c->dev, c->xfer_family, 0, &c->xfer_queue);

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = c->gfx_family,
   };
   VK_CHECK(vkCreateCommandPool(c->dev, &cpci, NULL, &c->gfx_pool));
   if (c->has_xfer_family) {
      cpci.queueFamilyIndex = c->xfer_family;
      VK_CHECK(vkCreateCommandPool(c->dev, &cpci, NULL, &c->xfer_pool));
   }

#define LOAD(field, name)                                                      \
   c->field = (PFN_##name)vkGetDeviceProcAddr(c->dev, #name);                  \
   CHECK(c->field != NULL, "missing " #name)
   LOAD(get_as_sizes, vkGetAccelerationStructureBuildSizesKHR);
   LOAD(create_as, vkCreateAccelerationStructureKHR);
   LOAD(destroy_as, vkDestroyAccelerationStructureKHR);
   LOAD(get_as_addr, vkGetAccelerationStructureDeviceAddressKHR);
   LOAD(cmd_build_as, vkCmdBuildAccelerationStructuresKHR);
   LOAD(cmd_copy_as, vkCmdCopyAccelerationStructureKHR);
   LOAD(cmd_write_as_props, vkCmdWriteAccelerationStructuresPropertiesKHR);
#undef LOAD
   if (need_mesh && c->has_mesh) {
      c->cmd_draw_mesh =
         (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(c->dev,
                                                        "vkCmdDrawMeshTasksEXT");
      CHECK(c->cmd_draw_mesh != NULL, "missing vkCmdDrawMeshTasksEXT");
   }
}

static void
ctx_fini(struct ctx *c)
{
   if (c->dev) {
      vkDeviceWaitIdle(c->dev);
      if (c->xfer_pool)
         vkDestroyCommandPool(c->dev, c->xfer_pool, NULL);
      if (c->gfx_pool)
         vkDestroyCommandPool(c->dev, c->gfx_pool, NULL);
      vkDestroyDevice(c->dev, NULL);
   }
   if (c->instance)
      vkDestroyInstance(c->instance, NULL);
}

static struct accel
as_create(const struct ctx *c, VkAccelerationStructureTypeKHR type,
          VkDeviceSize size)
{
   struct accel a = {0};
   a.size = size;
   a.storage = buf_create(c, size + 256,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          false);
   VkAccelerationStructureCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = a.storage.handle,
      .offset = 0,
      .size = size,
      .type = type,
   };
   VK_CHECK(c->create_as(c->dev, &ci, NULL, &a.handle));
   VkAccelerationStructureDeviceAddressInfoKHR dai = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = a.handle,
   };
   a.addr = c->get_as_addr(c->dev, &dai);
   CHECK(a.addr != 0, "AS device address is 0");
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

static struct accel
as_build_geoms(const struct ctx *c, VkAccelerationStructureTypeKHR type,
               VkBuildAccelerationStructureFlagsKHR flags, uint32_t geom_count,
               const VkAccelerationStructureGeometryKHR *geoms,
               const VkAccelerationStructureBuildRangeInfoKHR *ranges)
{
   uint32_t *counts = calloc(geom_count ? geom_count : 1, sizeof(uint32_t));
   for (uint32_t i = 0; i < geom_count; i++)
      counts[i] = ranges[i].primitiveCount;

   VkAccelerationStructureBuildGeometryInfoKHR bgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = flags,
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
   CHECK(sizes.accelerationStructureSize >= 64,
         "AS size %" PRIu64 " < 64", (uint64_t)sizes.accelerationStructureSize);

   struct accel a = as_create(c, type, sizes.accelerationStructureSize);
   a.update_scratch = sizes.updateScratchSize;

   struct buf scratch =
      buf_create(c, sizes.buildScratchSize + c->scratch_align,
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                 false);
   bgi.dstAccelerationStructure = a.handle;
   bgi.scratchData.deviceAddress = aligned_addr(&scratch, c->scratch_align);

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

static VkTransformMatrixKHR
mat_translate(float tx, float ty, float tz)
{
   VkTransformMatrixKHR m = {.matrix = {
      {1.0f, 0.0f, 0.0f, tx},
      {0.0f, 1.0f, 0.0f, ty},
      {0.0f, 0.0f, 1.0f, tz},
   }};
   return m;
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
make_inst(VkTransformMatrixKHR xform, uint32_t custom_idx, uint32_t mask,
          uint32_t sbt_off, VkGeometryInstanceFlagsKHR flags,
          VkDeviceAddress blas_addr)
{
   VkAccelerationStructureInstanceKHR inst = {
      .transform = xform,
      .instanceCustomIndex = custom_idx & 0xffffffu,
      .mask = mask & 0xffu,
      .instanceShaderBindingTableRecordOffset = sbt_off & 0xffffffu,
      .flags = flags & 0xffu,
      .accelerationStructureReference = blas_addr,
   };
   return inst;
}

static struct accel
build_tlas(const struct ctx *c, VkBuildAccelerationStructureFlagsKHR flags,
           uint32_t count, const VkAccelerationStructureInstanceKHR *insts,
           bool array_of_pointers)
{
   struct buf inst_buf = {0};
   struct buf ptr_buf = {0};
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

      if (array_of_pointers) {
         ptr_buf = buf_create(
            c, count * sizeof(uint64_t),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            true);
         uint64_t *ptrs = ptr_buf.map;
         for (uint32_t i = 0; i < count; i++)
            ptrs[i] =
               inst_buf.addr + i * sizeof(VkAccelerationStructureInstanceKHR);
         data_addr = ptr_buf.addr;
      }
   }

   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .arrayOfPointers = array_of_pointers ? VK_TRUE : VK_FALSE,
         .data.deviceAddress = data_addr,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = count,
   };
   struct accel tlas = as_build_geoms(
      c, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, flags, 1, &geom, &range);
   buf_destroy(c, &ptr_buf);
   buf_destroy(c, &inst_buf);
   return tlas;
}

static struct accel
build_simple_tri_blas(const struct ctx *c,
                      VkBuildAccelerationStructureFlagsKHR flags,
                      const float verts[9], VkGeometryFlagsKHR gflags)
{
   struct buf vb = buf_create(
      c, 9 * sizeof(float),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   memcpy(vb.map, verts, 9 * sizeof(float));

   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = gflags,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = vb.addr,
         .vertexStride = 12,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 1};
   struct accel blas = as_build_geoms(
      c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, flags, 1, &geom,
      &range);
   buf_destroy(c, &vb);
   return blas;
}

/* Compute runner for rq_compute.comp / rq_posfetch.comp */
struct comp_runner {
   VkDescriptorSetLayout dsl;
   VkPipelineLayout layout;
   VkPipeline pipe;
   VkDescriptorPool pool;
   VkDescriptorSet ds;
   bool world_ray; /* it writes struct hit_out, with the ray in it */
};

static struct comp_runner
comp_runner_create(const struct ctx *c, const char *spv_path,
                   VkPipelineCache cache)
{
   struct comp_runner r = {0};
   r.world_ray = strncmp(spv_path, "rq_compute", 10) == 0;
   VkDescriptorSetLayoutBinding bindings[3] = {
      {.binding = 0,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 2,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 3,
      .pBindings = bindings,
   };
   VK_CHECK(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &r.dsl));

   VkPushConstantRange pcr = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = 4,
   };
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &r.dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr,
   };
   VK_CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &r.layout));

   VkShaderModule sm = load_shader(c, spv_path);
   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = sm,
         .pName = "main",
      },
      .layout = r.layout,
   };
   VK_CHECK(vkCreateComputePipelines(c->dev, cache, 1, &cpci, NULL, &r.pipe));
   vkDestroyShaderModule(c->dev, sm, NULL);

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
   };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = sizes,
   };
   VK_CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &r.pool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = r.pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &r.dsl,
   };
   VK_CHECK(vkAllocateDescriptorSets(c->dev, &dsai, &r.ds));
   return r;
}

static void
comp_runner_destroy(const struct ctx *c, struct comp_runner *r)
{
   vkDestroyDescriptorPool(c->dev, r->pool, NULL);
   vkDestroyPipeline(c->dev, r->pipe, NULL);
   vkDestroyPipelineLayout(c->dev, r->layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, r->dsl, NULL);
   memset(r, 0, sizeof(*r));
}

static void
comp_runner_exec(const struct ctx *c, const struct comp_runner *r,
                 VkAccelerationStructureKHR tlas, const struct ray_in *rays,
                 uint32_t count, void *out_host, size_t out_elem_size)
{
   struct buf in_b = buf_create(c, count * sizeof(*rays),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   memcpy(in_b.map, rays, count * sizeof(*rays));
   struct buf out_b = buf_create(c, count * out_elem_size,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkWriteDescriptorSetAccelerationStructureKHR was = {
      .sType =
         VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas,
   };
   VkDescriptorBufferInfo bi_in = {in_b.handle, 0, VK_WHOLE_SIZE};
   VkDescriptorBufferInfo bi_out = {out_b.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[3] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &was,
       .dstSet = r->ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = r->ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi_in},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = r->ds,
       .dstBinding = 2,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi_out},
   };
   vkUpdateDescriptorSets(c->dev, 3, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->layout, 0, 1,
                           &r->ds, 0, NULL);
   vkCmdPushConstants(cmd, r->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &count);
   vkCmdDispatch(cmd, (count + 63u) / 64u, 1, 1);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
   cmd_submit_wait(c, cmd);

   memcpy(out_host, out_b.map, count * out_elem_size);
   for (uint32_t i = 0; r->world_ray && i < count; i++) {
      const struct hit_out *h = (const struct hit_out *)out_b.map + i;
      CHECK(memcmp(h->world_dir_oz, rays[i].dir, 12) == 0 &&
               memcmp(&h->wto_col3yz_world_ox_oy[2], rays[i].origin, 8) == 0 &&
               h->world_dir_oz[3] == rays[i].origin[2],
            "ray %u (hit type %u): origin (%g %g %g) direction (%g %g %g), "
            "not (%g %g %g) (%g %g %g)",
            i, h->hit_type, h->wto_col3yz_world_ox_oy[2],
            h->wto_col3yz_world_ox_oy[3], h->world_dir_oz[3],
            h->world_dir_oz[0], h->world_dir_oz[1], h->world_dir_oz[2],
            rays[i].origin[0], rays[i].origin[1], rays[i].origin[2],
            rays[i].dir[0], rays[i].dir[1], rays[i].dir[2]);
   }
   buf_destroy(c, &out_b);
   buf_destroy(c, &in_b);
}

/* Headless RGBA8 render target helper */
struct rt_img {
   VkImage img;
   VkDeviceMemory mem;
   VkImageView view;
   struct buf readback;
   uint32_t w, h;
};

static struct rt_img
rt_img_create(const struct ctx *c, uint32_t w, uint32_t h)
{
   struct rt_img rt = {.w = w, .h = h};
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {w, h, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VK_CHECK(vkCreateImage(c->dev, &ici, NULL, &rt.img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(c->dev, rt.img, &mr);
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex =
         find_mem_type(c, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   VK_CHECK(vkAllocateMemory(c->dev, &ai, NULL, &rt.mem));
   VK_CHECK(vkBindImageMemory(c->dev, rt.img, rt.mem, 0));

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = rt.img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VK_CHECK(vkCreateImageView(c->dev, &ivci, NULL, &rt.view));
   rt.readback =
      buf_create(c, (VkDeviceSize)w * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 true);
   return rt;
}

static void
rt_img_destroy(const struct ctx *c, struct rt_img *rt)
{
   buf_destroy(c, &rt->readback);
   vkDestroyImageView(c->dev, rt->view, NULL);
   vkDestroyImage(c->dev, rt->img, NULL);
   vkFreeMemory(c->dev, rt->mem, NULL);
   memset(rt, 0, sizeof(*rt));
}

static void
rt_img_transition(VkCommandBuffer cmd, VkImage img, VkImageLayout old_l,
                  VkImageLayout new_l, VkPipelineStageFlags2 src_s,
                  VkAccessFlags2 src_a, VkPipelineStageFlags2 dst_s,
                  VkAccessFlags2 dst_a)
{
   VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_s,
      .srcAccessMask = src_a,
      .dstStageMask = dst_s,
      .dstAccessMask = dst_a,
      .oldLayout = old_l,
      .newLayout = new_l,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
}

static void
rt_img_copy_to_host(VkCommandBuffer cmd, const struct rt_img *rt)
{
   rt_img_transition(cmd, rt->img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT);
   VkBufferImageCopy reg = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {rt->w, rt->h, 1},
   };
   vkCmdCopyImageToBuffer(cmd, rt->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          rt->readback.handle, 1, &reg);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                   VK_ACCESS_2_HOST_READ_BIT);
}

static const uint8_t *
rt_pixel(const struct rt_img *rt, uint32_t x, uint32_t y)
{
   return (const uint8_t *)rt->readback.map + ((size_t)y * rt->w + x) * 4;
}

static VkPipeline
create_gfx_pipe(const struct ctx *c, VkPipelineLayout layout,
                VkPipelineCache cache, uint32_t stage_count,
                const VkPipelineShaderStageCreateInfo *stages)
{
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState cba = {
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cba,
   };
   VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                   VK_DYNAMIC_STATE_SCISSOR};
   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dyn_states,
   };
   VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
   VkPipelineRenderingCreateInfo rci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &fmt,
   };
   bool is_mesh = false;
   for (uint32_t i = 0; i < stage_count; i++) {
      if (stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT)
         is_mesh = true;
   }
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rci,
      .stageCount = stage_count,
      .pStages = stages,
      .pVertexInputState = is_mesh ? NULL : &vi,
      .pInputAssemblyState = is_mesh ? NULL : &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = layout,
   };
   VkPipeline pipe;
   VK_CHECK(vkCreateGraphicsPipelines(c->dev, cache, 1, &gpci, NULL, &pipe));
   return pipe;
}

/* ============================================================================
 * Case 1: compute
 * Multi-geometry BLAS (opaque, non-opaque, transformed, indexed), AABB BLAS,
 * TLAS transforms, arrayOfPointers, rayFlags, cullMask, candidate confirm/skip
 * /terminate, empty BLAS & TLAS, inactive instance.
 * ============================================================================ */
static void
test_compute(void)
{
   struct ctx c;
   ctx_init(&c, false, false, false);
   struct comp_runner runner = comp_runner_create(&c, "rq_compute.comp.spv",
                                                  VK_NULL_HANDLE);

   /* Multi-geometry triangle BLAS:
    * Geom 0 (non-opaque, non-indexed): tri at z = 0.0, x in [-1, 1], y in [-1, 1]
    * Geom 1 (opaque, UINT16 indexed): tri at z = -1.0, x in [-1, 1], y in [-1, 1]
    * Geom 2 (opaque, transformData +2 in X, +0 in Y, -2 in Z): local tri at z = 0 */
   const float v_g0[9] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
   const float v_g1[12] = {99, 99, 99, -1, -1, -1, 1, -1, -1, 0, 1, -1};
   const uint16_t idx_g1[3] = {1, 2, 3};
   const float v_g2[9] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
   VkTransformMatrixKHR xf_g2 = mat_translate(0.0f, 0.0f, -2.0f);

   struct buf vb0 = buf_create(
      &c, sizeof(v_g0),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf vb1 = buf_create(
      &c, sizeof(v_g1),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf ib1 = buf_create(
      &c, sizeof(idx_g1),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf vb2 = buf_create(
      &c, sizeof(v_g2),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf xfb2 = buf_create(
      &c, sizeof(xf_g2),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   memcpy(vb0.map, v_g0, sizeof(v_g0));
   memcpy(vb1.map, v_g1, sizeof(v_g1));
   memcpy(ib1.map, idx_g1, sizeof(idx_g1));
   memcpy(vb2.map, v_g2, sizeof(v_g2));
   memcpy(xfb2.map, &xf_g2, sizeof(xf_g2));

   VkAccelerationStructureGeometryKHR geoms[3] = {
      {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
       .flags = 0, /* non-opaque */
       .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
       .geometry.triangles = {
          .sType =
             VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData.deviceAddress = vb0.addr,
          .vertexStride = 12,
          .maxVertex = 2,
          .indexType = VK_INDEX_TYPE_NONE_KHR,
       }},
      {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
       .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
       .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
       .geometry.triangles = {
          .sType =
             VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData.deviceAddress = vb1.addr,
          .vertexStride = 12,
          .maxVertex = 3,
          .indexType = VK_INDEX_TYPE_UINT16,
          .indexData.deviceAddress = ib1.addr,
       }},
      {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
       .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
       .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
       .geometry.triangles = {
          .sType =
             VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData.deviceAddress = vb2.addr,
          .vertexStride = 12,
          .maxVertex = 2,
          .indexType = VK_INDEX_TYPE_NONE_KHR,
          .transformData.deviceAddress = xfb2.addr,
       }},
   };
   VkAccelerationStructureBuildRangeInfoKHR ranges[3] = {
      {.primitiveCount = 1},
      {.primitiveCount = 1},
      {.primitiveCount = 1},
   };
   struct accel tri_blas = as_build_geoms(
      &c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR, 3, geoms,
      ranges);

   /* Procedural AABB BLAS: box at [-1, -1, -0.5] .. [1, 1, 0.5] */
   VkAabbPositionsKHR box = {-1.0f, -1.0f, -0.5f, 1.0f, 1.0f, 0.5f};
   struct buf aabb_buf = buf_create(
      &c, sizeof(box),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   memcpy(aabb_buf.map, &box, sizeof(box));
   VkAccelerationStructureGeometryKHR aabb_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
         .data.deviceAddress = aabb_buf.addr,
         .stride = sizeof(box),
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR aabb_range = {.primitiveCount = 1};
   struct accel aabb_blas = as_build_geoms(
      &c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 0, 1, &aabb_geom,
      &aabb_range);

   /* Empty BLAS (0 geometries) */
   struct accel empty_blas = as_build_geoms(
      &c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 0, 0, NULL, NULL);

   /* TLAS with 4 instances:
    * 0: tri_blas at x=0, mask=0x01, custom=0x111, sbt=7
    * 1: inactive (addr=0)
    * 2: tri_blas at x=10, mask=0x02, custom=0x222, sbt=13, FORCE_OPAQUE
    * 3: aabb_blas at x=-10, mask=0x04, custom=0x333, sbt=19 */
   VkAccelerationStructureInstanceKHR insts[4] = {
      make_inst(mat_translate(0, 0, 0), 0x111, 0x01, 7, 0, tri_blas.addr),
      make_inst(mat_translate(5, 0, 0), 0xdead, 0xff, 99, 0, 0),
      make_inst(mat_translate(10, 0, 0), 0x222, 0x02, 13,
                VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR, tri_blas.addr),
      make_inst(mat_translate(-10, 0, 0), 0x333, 0x04, 19, 0, aabb_blas.addr),
   };

   for (int use_ptrs = 0; use_ptrs < 2; use_ptrs++) {
      struct accel tlas = build_tlas(&c, 0, 4, insts, use_ptrs != 0);

      struct ray_in rays[9] = {
         /* 0: normal ray at x=0 -> hits non-opaque geom 0 at t=5 (confirmed),
          * candidate_count >= 1 */
         {{0, -0.25f, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
         /* 1: skip geom 0 in candidate loop -> hits opaque geom 1 at t=6 */
         {{0, -0.25f, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 1, 0},
         /* 2: rayFlags CullOpaque -> skips geom 1 & 2, hits non-opaque geom 0 */
         {{0, -0.25f, 5}, 0.01f, {0, 0, -1}, 20.0f, 0x40u /*CullOpaque*/, 0xff, 0,
          0},
         /* 3: rayFlags CullNoOpaque -> skips geom 0, hits opaque geom 1 at t=6 */
         {{0, -0.25f, 5}, 0.01f, {0, 0, -1}, 20.0f, 0x80u /*CullNoOpaque*/, 0xff,
          0, 0},
         /* 4: tmin=6.5 -> misses geom 0 (t=5) and geom 1 (t=6), hits transformed
          * geom 2 at t=7! */
         {{0, -0.25f, 5}, 6.5f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
         /* 5: cullMask=0x02 at x=0 -> misses inst 0 (mask 0x01) */
         {{0, -0.25f, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0x02, 0, 0},
         /* 6: x=10, inst 2 (FORCE_OPAQUE) -> hits geom 0 with candidate_count=0,
          * custom=0x222, instance_id=2, sbt=13, otw[3].x=10, wto[3].x=-10 */
         {{10, -0.25f, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0x02, 0, 0},
         /* 7: x=-10, inst 3 (AABB) -> procedural hit (hit_type=2), t=3.5,
          * custom=0x333, instance_id=3, sbt=19, aabb_opaque=1 */
         {{-10, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0x04, 2, 0},
         /* 8: x=-10 with SkipProcedural (0x200) -> misses AABB */
         {{-10, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0x200u, 0x04, 2, 0},
      };

      struct hit_out out[9] = {0};
      comp_runner_exec(&c, &runner, tlas.handle, rays, 9, out, sizeof(out[0]));

      /* Ray 0 */
      CHECK(out[0].hit_type == 1 && nearf(out[0].t, 5.0f, 1e-3f) &&
               out[0].geom_index == 0 && out[0].custom_index == 0x111 &&
               out[0].instance_id == 0 && out[0].sbt_offset == 7 &&
               out[0].candidate_count >= 1,
            "ptrs=%d ray0: type=%u t=%f g=%u cid=0x%x id=%u sbt=%u cand=%u",
            use_ptrs, out[0].hit_type, out[0].t, out[0].geom_index,
            out[0].custom_index, out[0].instance_id, out[0].sbt_offset,
            out[0].candidate_count);
      /* Ray 1: skipped geom 0 -> geom 1 at t=6 */
      CHECK(out[1].hit_type == 1 && nearf(out[1].t, 6.0f, 1e-3f) &&
               out[1].geom_index == 1,
            "ptrs=%d ray1: type=%u t=%f g=%u", use_ptrs, out[1].hit_type,
            out[1].t, out[1].geom_index);
      /* Ray 2: CullOpaque -> geom 0 at t=5, ray_flags readback == 0x40 */
      CHECK(out[2].hit_type == 1 && out[2].geom_index == 0 &&
               out[2].ray_flags == 0x40u,
            "ptrs=%d ray2: type=%u g=%u flags=0x%x", use_ptrs, out[2].hit_type,
            out[2].geom_index, out[2].ray_flags);
      /* Ray 3: CullNoOpaque -> geom 1 at t=6 */
      CHECK(out[3].hit_type == 1 && out[3].geom_index == 1 &&
               nearf(out[3].t, 6.0f, 1e-3f),
            "ptrs=%d ray3: type=%u g=%u t=%f", use_ptrs, out[3].hit_type,
            out[3].geom_index, out[3].t);
      /* Ray 4: tmin=6.5 -> geom 2 (transformData z=-2) at t=7.0 */
      CHECK(out[4].hit_type == 1 && out[4].geom_index == 2 &&
               nearf(out[4].t, 7.0f, 1e-3f) &&
               nearf(out[4].obj_origin_tmin[3], 6.5f, 1e-4f),
            "ptrs=%d ray4: type=%u g=%u t=%f tmin=%f", use_ptrs,
            out[4].hit_type, out[4].geom_index, out[4].t,
            out[4].obj_origin_tmin[3]);
      /* Ray 5: masked out */
      CHECK(out[5].hit_type == 0, "ptrs=%d ray5 expected miss got %u", use_ptrs,
            out[5].hit_type);
      /* Ray 6: inst 2 FORCE_OPAQUE, transformed at x=10 */
      CHECK(out[6].hit_type == 1 && out[6].custom_index == 0x222 &&
               out[6].instance_id == 2 && out[6].sbt_offset == 13 &&
               out[6].candidate_count == 0 &&
               nearf(out[6].obj_origin_tmin[0], 0.0f, 1e-3f) &&
               nearf(out[6].otw_col3_wto_col3x[0], 10.0f, 1e-3f) &&
               nearf(out[6].otw_col3_wto_col3x[3], -10.0f, 1e-3f),
            "ptrs=%d ray6: type=%u cid=0x%x id=%u sbt=%u cand=%u objX=%f otwX=%f wtoX=%f",
            use_ptrs, out[6].hit_type, out[6].custom_index, out[6].instance_id,
            out[6].sbt_offset, out[6].candidate_count,
            out[6].obj_origin_tmin[0], out[6].otw_col3_wto_col3x[0],
            out[6].otw_col3_wto_col3x[3]);
      /* Ray 7: AABB procedural hit */
      CHECK(out[7].hit_type == 2 && nearf(out[7].t, 3.5f, 1e-3f) &&
               out[7].custom_index == 0x333 && out[7].instance_id == 3 &&
               out[7].sbt_offset == 19 &&
               nearf(out[7].obj_dir_aabb_opaque[3], 1.0f, 1e-3f),
            "ptrs=%d ray7 (AABB): type=%u t=%f cid=0x%x id=%u sbt=%u aabb_op=%f",
            use_ptrs, out[7].hit_type, out[7].t, out[7].custom_index,
            out[7].instance_id, out[7].sbt_offset,
            out[7].obj_dir_aabb_opaque[3]);
      /* Ray 8: SkipProcedural -> miss */
      CHECK(out[8].hit_type == 0, "ptrs=%d ray8 expected miss got %u", use_ptrs,
            out[8].hit_type);

      as_destroy(&c, &tlas);
   }

   /* Empty TLAS (0 instances) & TLAS referencing empty BLAS */
   struct accel empty_tlas = build_tlas(&c, 0, 0, NULL, false);
   struct ray_in eray = {{0, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0};
   struct hit_out eout = {0};
   comp_runner_exec(&c, &runner, empty_tlas.handle, &eray, 1, &eout,
                    sizeof(eout));
   CHECK(eout.hit_type == 0, "empty TLAS expected miss got %u", eout.hit_type);
   as_destroy(&c, &empty_tlas);

   VkAccelerationStructureInstanceKHR ein =
      make_inst(mat_translate(0, 0, 0), 1, 0xff, 1, 0, empty_blas.addr);
   struct accel eblas_tlas = build_tlas(&c, 0, 1, &ein, false);
   comp_runner_exec(&c, &runner, eblas_tlas.handle, &eray, 1, &eout,
                    sizeof(eout));
   CHECK(eout.hit_type == 0, "empty BLAS expected miss got %u", eout.hit_type);
   as_destroy(&c, &eblas_tlas);

   /* GetBuildSizes ignores stride (pass stride=24 for AABBs in GetBuildSizes,
    * then build with stride=8 < 24 in CmdBuild -> verifies scratch reservation). */
   {
      VkAabbPositionsKHR box2 = {-1.0f, -1.0f, -0.5f, 1.0f, 1.0f, 0.5f};
      struct buf ab = buf_create(
         &c, 64,
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         true);
      memcpy(ab.map, &box2, sizeof(box2));
      VkAccelerationStructureGeometryKHR ag = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
         .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
         .geometry.aabbs = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
            .data.deviceAddress = ab.addr,
            .stride = 24, /* nominal in GetBuildSizes */
         },
      };
      uint32_t cnt = 1;
      VkAccelerationStructureBuildGeometryInfoKHR bgi = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         .geometryCount = 1,
         .pGeometries = &ag,
      };
      VkAccelerationStructureBuildSizesInfoKHR sz = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
      };
      c.get_as_sizes(c.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                     &bgi, &cnt, &sz);
      struct accel ablas =
         as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                   sz.accelerationStructureSize);
      struct buf sc = buf_create(&c, sz.buildScratchSize + c.scratch_align,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                 false);
      /* Now build with stride=8 (< 24, valid multiple of 8 in Vulkan!) */
      ag.geometry.aabbs.stride = 8;
      bgi.dstAccelerationStructure = ablas.handle;
      bgi.scratchData.deviceAddress = aligned_addr(&sc, c.scratch_align);
      VkAccelerationStructureBuildRangeInfoKHR ar = {.primitiveCount = 1};
      const VkAccelerationStructureBuildRangeInfoKHR *arp = &ar;
      VkCommandBuffer cmd = cmd_begin(&c);
      c.cmd_build_as(cmd, 1, &bgi, &arp);
      cmd_mem_barrier(cmd,
                      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
      cmd_submit_wait(&c, cmd);
      VkAccelerationStructureInstanceKHR ai =
         make_inst(mat_translate(0, 0, 0), 0x77, 0xff, 5, 0, ablas.addr);
      struct accel atlas = build_tlas(&c, 0, 1, &ai, false);
      struct ray_in aray = {{0, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 2, 0};
      struct hit_out aout = {0};
      comp_runner_exec(&c, &runner, atlas.handle, &aray, 1, &aout,
                       sizeof(aout));
      CHECK(aout.hit_type == 2 && aout.custom_index == 0x77,
            "stride=8 AABB hit failed: type=%u cid=0x%x", aout.hit_type,
            aout.custom_index);
      as_destroy(&c, &atlas);
      as_destroy(&c, &ablas);
      buf_destroy(&c, &sc);
      buf_destroy(&c, &ab);
   }

   /* Padded AABBs (stride=32, 4 quadrants meeting at (0.5, 0.5)) + exact corner
    * axis-aligned ray + zero-length tMin == tMax == 0 ray starting inside AABB. */
   {
      struct padded_aabb {
         VkAabbPositionsKHR box;
         uint32_t pad[2];
      } quads[4] = {
         {{0.0f, 0.0f, -0.5f, 0.5f, 0.5f, 0.5f}, {0xdeadbeefu, 0x11111111u}},
         {{0.5f, 0.5f, -0.5f, 1.0f, 1.0f, 0.5f}, {0xdeadbeefu, 0x22222222u}},
         {{0.0f, 0.5f, -0.5f, 0.5f, 1.0f, 0.5f}, {0xdeadbeefu, 0x33333333u}},
         {{0.5f, 0.0f, -0.5f, 1.0f, 0.5f, 0.5f}, {0xdeadbeefu, 0x44444444u}},
      };
      struct buf qb = buf_create(
         &c, sizeof(quads),
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         true);
      memcpy(qb.map, quads, sizeof(quads));
      VkAccelerationStructureGeometryKHR qg = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
         .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
         .geometry.aabbs = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
            .data.deviceAddress = qb.addr,
            .stride = sizeof(struct padded_aabb), /* 32 */
         },
      };
      VkAccelerationStructureBuildRangeInfoKHR qr = {.primitiveCount = 4};
      struct accel qblas = as_build_geoms(
         &c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 0, 1, &qg, &qr);
      VkAccelerationStructureInstanceKHR qi =
         make_inst(mat_translate(0, 0, 0), 0x88, 0xff, 9, 0, qblas.addr);
      struct accel qtlas = build_tlas(&c, 0, 1, &qi, false);

      struct ray_in qrays[2] = {
         /* 0: exact shared corner (0.5, 0.5) with dir=(0,0,-1) */
         {{0.5f, 0.5f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 2, 0},
         /* 1: zero-length ray (tMin == tMax == 0) starting inside quad 0 */
         {{0.25f, 0.25f, 0.0f}, 0.0f, {0, 0, -1}, 0.0f, 0, 0xff, 4, 0},
      };
      struct hit_out qout[2] = {0};
      comp_runner_exec(&c, &runner, qtlas.handle, qrays, 2, qout,
                       sizeof(qout[0]));
      CHECK(qout[0].hit_type == 2 && qout[0].custom_index == 0x88,
            "padded AABB shared-corner ray missed: type=%u cid=0x%x",
            qout[0].hit_type, qout[0].custom_index);
      CHECK(qout[1].hit_type == 2 && nearf(qout[1].t, 0.0f, 1e-6f) &&
               qout[1].custom_index == 0x88 && qout[1].prim_index == 0,
            "tMin==tMax==0 inside-AABB ray failed: type=%u t=%f cid=0x%x p=%u",
            qout[1].hit_type, qout[1].t, qout[1].custom_index,
            qout[1].prim_index);

      as_destroy(&c, &qtlas);
      as_destroy(&c, &qblas);
      buf_destroy(&c, &qb);
   }

   as_destroy(&c, &empty_blas);
   as_destroy(&c, &aabb_blas);
   as_destroy(&c, &tri_blas);
   buf_destroy(&c, &aabb_buf);
   buf_destroy(&c, &xfb2);
   buf_destroy(&c, &vb2);
   buf_destroy(&c, &ib1);
   buf_destroy(&c, &vb1);
   buf_destroy(&c, &vb0);
   comp_runner_destroy(&c, &runner);
   ctx_fini(&c);
}

/* ============================================================================
 * Case 2: render-stages
 * Vertex, Fragment, Task, and Mesh stage ray queries (KOSM_FEATURE2_RT_RENDER).
 * ============================================================================ */
static void
test_render_stages(void)
{
   struct ctx c;
   ctx_init(&c, true, true, false);
   CHECK(c.has_vert_stores, "vertexPipelineStoresAndAtomics required");

   const float tri[9] = {-1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f,
                         0.0f};
   struct accel blas = build_simple_tri_blas(
      &c, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR, tri,
      VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR insts[2] = {
      make_inst(mat_translate(-2.0f, 0.0f, 0.0f), 0x55, 0xff, 33, 0, blas.addr),
      make_inst(mat_translate(2.0f, 0.0f, 0.0f), 0xaa, 0xff, 77, 0, blas.addr),
   };
   struct accel tlas = build_tlas(&c, 0, 2, insts, false);

   const uint32_t W = 64, H = 64;
   struct rt_img rt = rt_img_create(&c, W, H);
   VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
   VkRect2D sc = {{0, 0}, {W, H}};

   /* Shared descriptor pool */
   VkDescriptorPoolSize dps[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
   };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 4,
      .poolSizeCount = 2,
      .pPoolSizes = dps,
   };
   VkDescriptorPool dpool;
   VK_CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &dpool));

   /* --- 2A. Vertex shader ray query --- */
   {
      VkDescriptorSetLayoutBinding b[2] = {
         {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
          VK_SHADER_STAGE_VERTEX_BIT, NULL},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT,
          NULL},
      };
      VkDescriptorSetLayoutCreateInfo dslci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = b,
      };
      VkDescriptorSetLayout dsl;
      VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &dsl));
      VkPipelineLayoutCreateInfo plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      };
      VkPipelineLayout pl;
      VK_CHECK(vkCreatePipelineLayout(c.dev, &plci, NULL, &pl));

      VkShaderModule vs = load_shader(&c, "rq_vert.vert.spv");
      VkShaderModule fs = load_shader(&c, "rq_vert.frag.spv");
      VkPipelineShaderStageCreateInfo stages[2] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT,
          .module = vs,
          .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
          .module = fs,
          .pName = "main"},
      };
      VkPipeline pipe = create_gfx_pipe(&c, pl, VK_NULL_HANDLE, 2, stages);
      vkDestroyShaderModule(c.dev, vs, NULL);
      vkDestroyShaderModule(c.dev, fs, NULL);

      struct buf vout =
         buf_create(&c, 6 * 16 + 6 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    true);
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      };
      VkDescriptorSet ds;
      VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
      VkWriteDescriptorSetAccelerationStructureKHR was = {
         .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &tlas.handle,
      };
      VkDescriptorBufferInfo bi = {vout.handle, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet ws[2] = {
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .pNext = &was,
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
      vkUpdateDescriptorSets(c.dev, 2, ws, 0, NULL);

      VkCommandBuffer cmd = cmd_begin(&c);
      rt_img_transition(cmd, rt.img, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = sc,
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      vkCmdBeginRendering(cmd, &ri);
      vkCmdSetViewport(cmd, 0, 1, &vp);
      vkCmdSetScissor(cmd, 0, 1, &sc);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                              &ds, 0, NULL);
      vkCmdDraw(cmd, 6, 1, 0, 0);
      vkCmdEndRendering(cmd);
      rt_img_copy_to_host(cmd, &rt);
      cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
      cmd_submit_wait(&c, cmd);

      const uint32_t *info = vout.map;
      const float *pos0 = (const float *)((const uint8_t *)vout.map + 6 * 16);
      for (uint32_t v = 0; v < 6; v++) {
         uint32_t exp_cid = v < 3 ? 0x55u : 0xaau;
         uint32_t exp_sbt = v < 3 ? 33u : 77u;
         CHECK(info[v * 4 + 0] == 1 && info[v * 4 + 1] == exp_cid &&
                  info[v * 4 + 2] == exp_sbt &&
                  nearf(pos0[v * 4 + 0], -1.0f, 1e-3f) &&
                  nearf(pos0[v * 4 + 1], -1.0f, 1e-3f),
               "vert[%u]: hit=%u cid=0x%x sbt=%u pos0=(%f,%f)", v,
               info[v * 4 + 0], info[v * 4 + 1], info[v * 4 + 2],
               pos0[v * 4 + 0], pos0[v * 4 + 1]);
      }
      const uint8_t *pl_px = rt_pixel(&rt, 4, 4);
      const uint8_t *pr_px = rt_pixel(&rt, 60, 4);
      CHECK(pl_px[0] == 255 && pl_px[1] == 0x55 && pl_px[2] == 33,
            "vert left pixel=(%u,%u,%u,%u)", pl_px[0], pl_px[1], pl_px[2],
            pl_px[3]);
      CHECK(pr_px[0] == 255 && pr_px[1] == 0xaa && pr_px[2] == 77,
            "vert right pixel=(%u,%u,%u,%u)", pr_px[0], pr_px[1], pr_px[2],
            pr_px[3]);

      buf_destroy(&c, &vout);
      vkDestroyPipeline(c.dev, pipe, NULL);
      vkDestroyPipelineLayout(c.dev, pl, NULL);
      vkDestroyDescriptorSetLayout(c.dev, dsl, NULL);
      printf("  render-stages: vertex OK\n");
   }

   /* --- 2B. Fragment shader ray query --- */
   {
      VkDescriptorSetLayoutBinding b = {
         0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
         VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
      VkDescriptorSetLayoutCreateInfo dslci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &b,
      };
      VkDescriptorSetLayout dsl;
      VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &dsl));
      VkPipelineLayoutCreateInfo plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      };
      VkPipelineLayout pl;
      VK_CHECK(vkCreatePipelineLayout(c.dev, &plci, NULL, &pl));

      VkShaderModule vs = load_shader(&c, "rq_frag.vert.spv");
      VkShaderModule fs = load_shader(&c, "rq_frag.frag.spv");
      VkPipelineShaderStageCreateInfo stages[2] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT,
          .module = vs,
          .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
          .module = fs,
          .pName = "main"},
      };
      VkPipeline pipe = create_gfx_pipe(&c, pl, VK_NULL_HANDLE, 2, stages);
      vkDestroyShaderModule(c.dev, vs, NULL);
      vkDestroyShaderModule(c.dev, fs, NULL);

      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      };
      VkDescriptorSet ds;
      VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
      VkWriteDescriptorSetAccelerationStructureKHR was = {
         .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &tlas.handle,
      };
      VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .pNext = &was,
         .dstSet = ds,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      };
      vkUpdateDescriptorSets(c.dev, 1, &w, 0, NULL);

      VkCommandBuffer cmd = cmd_begin(&c);
      rt_img_transition(cmd, rt.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = sc,
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      vkCmdBeginRendering(cmd, &ri);
      vkCmdSetViewport(cmd, 0, 1, &vp);
      vkCmdSetScissor(cmd, 0, 1, &sc);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                              &ds, 0, NULL);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);
      rt_img_copy_to_host(cmd, &rt);
      cmd_submit_wait(&c, cmd);

      /* x=16 -> ndc=-0.5 -> orig.x=-2.0 (left inst: cid=0x55, sbt=33, pos=200)
       * x=48 -> ndc=+0.5 -> orig.x=+2.0 (right inst: cid=0xaa, sbt=77, pos=200)
       * x=32 -> ndc=0.0  -> orig.x=0.0  (miss: 0,0,0) */
      const uint8_t *pl_px = rt_pixel(&rt, 16, 32);
      const uint8_t *pr_px = rt_pixel(&rt, 48, 32);
      const uint8_t *pm_px = rt_pixel(&rt, 32, 32);
      CHECK(pl_px[0] == 0x55 && pl_px[1] == 33 && pl_px[2] == 200,
            "frag left=(%u,%u,%u)", pl_px[0], pl_px[1], pl_px[2]);
      CHECK(pr_px[0] == 0xaa && pr_px[1] == 77 && pr_px[2] == 200,
            "frag right=(%u,%u,%u)", pr_px[0], pr_px[1], pr_px[2]);
      CHECK(pm_px[0] == 0 && pm_px[1] == 0 && pm_px[2] == 0,
            "frag center miss=(%u,%u,%u)", pm_px[0], pm_px[1], pm_px[2]);

      vkDestroyPipeline(c.dev, pipe, NULL);
      vkDestroyPipelineLayout(c.dev, pl, NULL);
      vkDestroyDescriptorSetLayout(c.dev, dsl, NULL);
      printf("  render-stages: fragment OK\n");
   }

   /* --- 2C. Task + Mesh and Mesh-only ray queries --- */
   if (c.has_mesh) {
      VkDescriptorSetLayoutBinding b = {
         0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
         VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, NULL};
      VkDescriptorSetLayoutCreateInfo dslci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &b,
      };
      VkDescriptorSetLayout dsl;
      VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &dsl));
      VkPipelineLayoutCreateInfo plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      };
      VkPipelineLayout pl;
      VK_CHECK(vkCreatePipelineLayout(c.dev, &plci, NULL, &pl));

      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      };
      VkDescriptorSet ds;
      VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
      VkWriteDescriptorSetAccelerationStructureKHR was = {
         .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &tlas.handle,
      };
      VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .pNext = &was,
         .dstSet = ds,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      };
      vkUpdateDescriptorSets(c.dev, 1, &w, 0, NULL);

      /* Task + Mesh */
      {
         VkShaderModule ts = load_shader(&c, "rq_task.task.spv");
         VkShaderModule ms = load_shader(&c, "rq_task.mesh.spv");
         VkShaderModule fs = load_shader(&c, "rq_render.frag.spv");
         VkPipelineShaderStageCreateInfo stages[3] = {
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_TASK_BIT_EXT,
             .module = ts,
             .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
             .module = ms,
             .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
             .module = fs,
             .pName = "main"},
         };
         VkPipeline pipe = create_gfx_pipe(&c, pl, VK_NULL_HANDLE, 3, stages);
         vkDestroyShaderModule(c.dev, ts, NULL);
         vkDestroyShaderModule(c.dev, ms, NULL);
         vkDestroyShaderModule(c.dev, fs, NULL);

         VkCommandBuffer cmd = cmd_begin(&c);
         rt_img_transition(cmd, rt.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rt.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = sc,
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         vkCmdBeginRendering(cmd, &ri);
         vkCmdSetViewport(cmd, 0, 1, &vp);
         vkCmdSetScissor(cmd, 0, 1, &sc);
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                                 &ds, 0, NULL);
         c.cmd_draw_mesh(cmd, 1, 1, 1);
         vkCmdEndRendering(cmd);
         rt_img_copy_to_host(cmd, &rt);
         cmd_submit_wait(&c, cmd);

         const uint8_t *pt = rt_pixel(&rt, 4, 4);
         const uint8_t *pm = rt_pixel(&rt, 60, 4);
         CHECK(pt[0] == 0x55 && pt[1] == 33 && pt[2] == 200,
               "task->mesh left pixel=(%u,%u,%u)", pt[0], pt[1], pt[2]);
         CHECK(pm[0] == 0xaa && pm[1] == 77 && pm[2] == 100,
               "task+mesh right pixel=(%u,%u,%u)", pm[0], pm[1], pm[2]);
         vkDestroyPipeline(c.dev, pipe, NULL);
         printf("  render-stages: task+mesh OK\n");
      }

      /* Mesh-only */
      {
         VkShaderModule ms = load_shader(&c, "rq_mesh_only.mesh.spv");
         VkShaderModule fs = load_shader(&c, "rq_render.frag.spv");
         VkPipelineShaderStageCreateInfo stages[2] = {
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
             .module = ms,
             .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
             .module = fs,
             .pName = "main"},
         };
         VkPipeline pipe = create_gfx_pipe(&c, pl, VK_NULL_HANDLE, 2, stages);
         vkDestroyShaderModule(c.dev, ms, NULL);
         vkDestroyShaderModule(c.dev, fs, NULL);

         VkCommandBuffer cmd = cmd_begin(&c);
         rt_img_transition(cmd, rt.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rt.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = sc,
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         vkCmdBeginRendering(cmd, &ri);
         vkCmdSetViewport(cmd, 0, 1, &vp);
         vkCmdSetScissor(cmd, 0, 1, &sc);
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                                 &ds, 0, NULL);
         c.cmd_draw_mesh(cmd, 1, 1, 1);
         vkCmdEndRendering(cmd);
         rt_img_copy_to_host(cmd, &rt);
         cmd_submit_wait(&c, cmd);

         const uint8_t *pm = rt_pixel(&rt, 32, 32);
         CHECK(pm[0] == 0x55 && pm[1] == 33 && pm[2] == 220,
               "mesh-only pixel=(%u,%u,%u)", pm[0], pm[1], pm[2]);
         vkDestroyPipeline(c.dev, pipe, NULL);
         printf("  render-stages: mesh-only OK\n");
      }

      vkDestroyPipelineLayout(c.dev, pl, NULL);
      vkDestroyDescriptorSetLayout(c.dev, dsl, NULL);
   } else {
      printf("  render-stages: mesh shader not enabled (requires Apple10+ or KK_KOSM_MESH=1)\n");
   }

   vkDestroyDescriptorPool(c.dev, dpool, NULL);
   rt_img_destroy(&c, &rt);
   as_destroy(&c, &tlas);
   as_destroy(&c, &blas);
   ctx_fini(&c);
}

/* ============================================================================
 * Case 3: position-fetch
 * Multi-geometry (non-indexed, UINT16+firstVertex, UINT32+primitiveOffset,
 * geometry transformData), multi-instance (object-space check!), candidate and
 * committed position fetch.
 * ============================================================================ */
static void
test_position_fetch(void)
{
   struct ctx c;
   ctx_init(&c, true, false, false);
   struct comp_runner runner = comp_runner_create(&c, "rq_posfetch.comp.spv",
                                                  VK_NULL_HANDLE);

   /* Geom 0: non-indexed, non-opaque (exercises candidate + committed fetch) */
   const float v0[9] = {-1.25f, -0.75f, 0.5f, 1.5f, -0.75f, 0.5f, 0.25f, 1.25f,
                        0.5f};
   /* Geom 1: UINT16 indexed with firstVertex=2 */
   const float v1[15] = {
      100, 100, 100, /* skipped 0 */
      200, 200, 200, /* skipped 1 */
      -2.0f, -1.0f, -1.0f, /* idx 0 + firstVertex 2 */
      0.0f, -1.0f, -1.0f,  /* idx 1 + firstVertex 2 */
      -1.0f, 1.0f, -1.0f,  /* idx 2 + firstVertex 2 */
   };
   const uint16_t idx1[3] = {0, 1, 2};
   /* Geom 2: UINT32 indexed with primitiveOffset=8 (2 dummy uint32s), plus
    * geometry transformData translating by (+3, -1, -2)! */
   const float v2[9] = {-1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f,
                        0.0f};
   const uint32_t idx2[5] = {99, 99, 0, 1, 2};
   VkTransformMatrixKHR xf2 = mat_translate(3.0f, -1.0f, -2.0f);
   /* Geom 3: converted R16G16B16A16_SFLOAT at +2B unaligned address PLUS
    * transformData (+6, +2, -1) -> exercises 2-unpack path (untransformed
    * converted input + transformed position-fetch data, no double-transform!) */
   uint16_t v3_h[12];
   for (int k = 0; k < 3; k++) {
      v3_h[k * 4 + 0] = f32_to_f16(v2[k * 3 + 0]);
      v3_h[k * 4 + 1] = f32_to_f16(v2[k * 3 + 1]);
      v3_h[k * 4 + 2] = f32_to_f16(v2[k * 3 + 2]);
      v3_h[k * 4 + 3] = f32_to_f16(1.0f);
   }
   VkTransformMatrixKHR xf3 = mat_translate(6.0f, 2.0f, -1.0f);

   struct buf b_v0 = buf_create(
      &c, sizeof(v0),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf b_v1 = buf_create(
      &c, sizeof(v1),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf b_i1 = buf_create(
      &c, sizeof(idx1),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf b_v2 = buf_create(
      &c, sizeof(v2),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf b_i2 = buf_create(
      &c, sizeof(idx2),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf b_xf2 = buf_create(
      &c, sizeof(xf2),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf b_v3 = buf_create(
      &c, sizeof(v3_h) + 16,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   struct buf b_xf3 = buf_create(
      &c, sizeof(xf3),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   memcpy(b_v0.map, v0, sizeof(v0));
   memcpy(b_v1.map, v1, sizeof(v1));
   memcpy(b_i1.map, idx1, sizeof(idx1));
   memcpy(b_v2.map, v2, sizeof(v2));
   memcpy(b_i2.map, idx2, sizeof(idx2));
   memcpy(b_xf2.map, &xf2, sizeof(xf2));
   memcpy((uint8_t *)b_v3.map + 2, v3_h, sizeof(v3_h));
   memcpy(b_xf3.map, &xf3, sizeof(xf3));

   VkAccelerationStructureGeometryKHR geoms[4] = {
      {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
       .flags = 0, /* non-opaque for candidate fetch */
       .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
       .geometry.triangles = {
          .sType =
             VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData.deviceAddress = b_v0.addr,
          .vertexStride = 12,
          .maxVertex = 2,
          .indexType = VK_INDEX_TYPE_NONE_KHR,
       }},
      {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
       .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
       .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
       .geometry.triangles = {
          .sType =
             VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData.deviceAddress = b_v1.addr,
          .vertexStride = 12,
          .maxVertex = 4,
          .indexType = VK_INDEX_TYPE_UINT16,
          .indexData.deviceAddress = b_i1.addr,
       }},
      {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
       .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
       .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
       .geometry.triangles = {
          .sType =
             VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
          .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
          .vertexData.deviceAddress = b_v2.addr,
          .vertexStride = 12,
          .maxVertex = 2,
          .indexType = VK_INDEX_TYPE_UINT32,
          .indexData.deviceAddress = b_i2.addr,
          .transformData.deviceAddress = b_xf2.addr,
       }},
      {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
       .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
       .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
       .geometry.triangles = {
          .sType =
             VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
          .vertexFormat = VK_FORMAT_R16G16B16A16_SFLOAT,
          .vertexData.deviceAddress = b_v3.addr + 2,
          .vertexStride = 8,
          .maxVertex = 2,
          .indexType = VK_INDEX_TYPE_NONE_KHR,
          .transformData.deviceAddress = b_xf3.addr,
       }},
   };
   VkAccelerationStructureBuildRangeInfoKHR ranges[4] = {
      {.primitiveCount = 1},
      {.primitiveCount = 1, .firstVertex = 2},
      {.primitiveCount = 1, .primitiveOffset = 8},
      {.primitiveCount = 1},
   };
   struct accel blas = as_build_geoms(
      &c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR, 4, geoms,
      ranges);

   /* Two instances with distinct non-identity transforms. Position fetch MUST
    * return object-space (BLAS-space) positions, NOT instance-transformed! */
   VkAccelerationStructureInstanceKHR insts[2] = {
      make_inst(mat_translate(0, 0, 0), 10, 0xff, 1, 0, blas.addr),
      make_inst(mat_scale_translate(2, 2, 1, 20, 10, 0), 20, 0xff, 2, 0,
                blas.addr),
   };
   struct accel tlas = build_tlas(&c, 0, 2, insts, false);

   struct ray_in rays[5] = {
      /* 0: inst 0, geom 0 (non-opaque: checks both candidate & committed) */
      {{0.25f, 0.0f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      /* 1: inst 0, geom 1 (firstVertex=2, x=-1.0, y=-0.5 -> misses g0, hits g1!) */
      {{-1.5f, -0.5f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      /* 2: inst 1 (scaled 2x + shifted (20,10)), hits geom 0 -> object space v0 */
      {{20.5f, 10.0f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      /* 3: inst 0, geom 2 (transformData (+3,-1,-2)) -> fetched positions MUST
       * include (+3,-1,-2)! */
      {{3.0f, -1.25f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      /* 4: inst 0, geom 3 (converted unaligned f16 + transformData (+6,+2,-1)) */
      {{6.0f, 1.75f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
   };
   struct pos_hit_out out[5] = {0};
   comp_runner_exec(&c, &runner, tlas.handle, rays, 5, out, sizeof(out[0]));

   /* Check Ray 0 (geom 0: candidate & committed exact) */
   CHECK(out[0].hit_type == 1 && out[0].geom_index == 0 &&
            out[0].saw_candidate == 1,
         "pf ray0: type=%u g=%u cand=%u", out[0].hit_type, out[0].geom_index,
         out[0].saw_candidate);
   for (int k = 0; k < 3; k++) {
      CHECK(nearf(out[0].v0[k], v0[k], 1e-4f) &&
               nearf(out[0].v1[k], v0[3 + k], 1e-4f) &&
               nearf(out[0].v2[k], v0[6 + k], 1e-4f),
            "pf ray0 committed mismatch comp %d", k);
      CHECK(nearf(out[0].cand_v0[k], v0[k], 1e-4f) &&
               nearf(out[0].cand_v1[k], v0[3 + k], 1e-4f) &&
               nearf(out[0].cand_v2[k], v0[6 + k], 1e-4f),
            "pf ray0 candidate mismatch comp %d", k);
   }

   /* Check Ray 1 (geom 1: UINT16 + firstVertex=2) */
   CHECK(out[1].hit_type == 1 && out[1].geom_index == 1,
         "pf ray1: type=%u g=%u", out[1].hit_type, out[1].geom_index);
   for (int k = 0; k < 3; k++) {
      CHECK(nearf(out[1].v0[k], v1[6 + k], 1e-4f) &&
               nearf(out[1].v1[k], v1[9 + k], 1e-4f) &&
               nearf(out[1].v2[k], v1[12 + k], 1e-4f),
            "pf ray1 mismatch comp %d: got (%f,%f,%f)", k, out[1].v0[k],
            out[1].v1[k], out[1].v2[k]);
   }

   /* Check Ray 2 (inst 1 scaled+translated -> object-space v0, NOT world!) */
   CHECK(out[2].hit_type == 1 && out[2].custom_index == 20 &&
            out[2].geom_index == 0,
         "pf ray2: type=%u cid=%u g=%u", out[2].hit_type, out[2].custom_index,
         out[2].geom_index);
   for (int k = 0; k < 3; k++) {
      CHECK(nearf(out[2].v0[k], v0[k], 1e-4f) &&
               nearf(out[2].v1[k], v0[3 + k], 1e-4f) &&
               nearf(out[2].v2[k], v0[6 + k], 1e-4f),
            "pf ray2 object-space mismatch comp %d: got (%f,%f,%f)", k,
            out[2].v0[k], out[2].v1[k], out[2].v2[k]);
   }

   /* Check Ray 3 (geom 2 with transformData (+3, -1, -2): Vulkan spec requires
    * geometry-transformed positions!) */
   const float exp_v2[9] = {2.0f, -2.0f, -2.0f, 4.0f, -2.0f, -2.0f, 3.0f, 0.0f,
                            -2.0f};
   CHECK(out[3].hit_type == 1 && out[3].geom_index == 2 &&
            nearf(out[3].t, 7.0f, 1e-3f),
         "pf ray3: type=%u g=%u t=%f", out[3].hit_type, out[3].geom_index,
         out[3].t);
   for (int k = 0; k < 3; k++) {
      CHECK(nearf(out[3].v0[k], exp_v2[k], 1e-4f) &&
               nearf(out[3].v1[k], exp_v2[3 + k], 1e-4f) &&
               nearf(out[3].v2[k], exp_v2[6 + k], 1e-4f),
            "pf ray3 transformData mismatch comp %d: got v0=(%f,%f,%f) exp=(%f,%f,%f)",
            k, out[3].v0[0], out[3].v0[1], out[3].v0[2], exp_v2[0], exp_v2[1],
            exp_v2[2]);
   }

   /* Check Ray 4 (geom 3: converted unaligned f16 + transformData (+6, +2, -1)) */
   const float exp_v3[9] = {5.0f, 1.0f, -1.0f, 7.0f, 1.0f, -1.0f, 6.0f, 3.0f,
                            -1.0f};
   CHECK(out[4].hit_type == 1 && out[4].geom_index == 3 &&
            nearf(out[4].t, 6.0f, 1e-3f),
         "pf ray4 (converted+xform): type=%u g=%u t=%f", out[4].hit_type,
         out[4].geom_index, out[4].t);
   for (int k = 0; k < 3; k++) {
      CHECK(nearf(out[4].v0[k], exp_v3[k], 1e-3f) &&
               nearf(out[4].v1[k], exp_v3[3 + k], 1e-3f) &&
               nearf(out[4].v2[k], exp_v3[6 + k], 1e-3f),
            "pf ray4 converted+xform mismatch comp %d: got v0=(%f,%f,%f) exp=(%f,%f,%f)",
            k, out[4].v0[0], out[4].v0[1], out[4].v0[2], exp_v3[0], exp_v3[1],
            exp_v3[2]);
   }

   as_destroy(&c, &tlas);
   as_destroy(&c, &blas);
   buf_destroy(&c, &b_xf3);
   buf_destroy(&c, &b_v3);
   buf_destroy(&c, &b_xf2);
   buf_destroy(&c, &b_i2);
   buf_destroy(&c, &b_v2);
   buf_destroy(&c, &b_i1);
   buf_destroy(&c, &b_v1);
   buf_destroy(&c, &b_v0);
   comp_runner_destroy(&c, &runner);
   ctx_fini(&c);
}

/* ============================================================================
 * Case 4: sbt-directory
 * Distinct 24-bit instanceCustomIndex + sbtRecordOffset + masks + inactive
 * instance + multiple concurrent TLASes + dynamic rayQueryEXT[2] + create/
 * destroy churn.
 * ============================================================================ */
static void
test_sbt_directory(void)
{
   struct ctx c;
   ctx_init(&c, false, false, false);
   struct comp_runner runner = comp_runner_create(&c, "rq_compute.comp.spv",
                                                  VK_NULL_HANDLE);

   const float tri[9] = {-0.8f, -0.8f, 0.0f, 0.8f, -0.8f, 0.0f, 0.0f, 0.8f,
                         0.0f};
   struct accel blas =
      build_simple_tri_blas(&c, 0, tri, VK_GEOMETRY_OPAQUE_BIT_KHR);

   /* 6 instances including high 24-bit values & an inactive hole at index 2 */
   VkAccelerationStructureInstanceKHR insts[6] = {
      make_inst(mat_translate(-10, 0, 0), 0x000001u, 0xff, 0x000000u, 0,
                blas.addr),
      make_inst(mat_translate(-6, 0, 0), 0xabcdefu, 0xff, 0x123456u, 0,
                blas.addr),
      make_inst(mat_translate(-2, 0, 0), 0x555555u, 0xff, 0x654321u, 0, 0),
      make_inst(mat_translate(2, 0, 0), 0xfedcba, 0x0f, 0xffffffu, 0, blas.addr),
      make_inst(mat_translate(6, 0, 0), 0x000042u, 0xf0, 0x000007u, 0,
                blas.addr),
      make_inst(mat_translate(10, 0, 0), 0xffffffu, 0x81, 0x800001u, 0,
                blas.addr),
   };
   struct accel tlas_a = build_tlas(&c, 0, 6, insts, false);

   /* Build and destroy a temporary TLAS to exercise SBT directory churn */
   VkAccelerationStructureInstanceKHR tmp_i =
      make_inst(mat_translate(0, 0, 0), 0x111111u, 0xff, 0x222222u, 0,
                blas.addr);
   struct accel tlas_tmp = build_tlas(&c, 0, 1, &tmp_i, false);
   as_destroy(&c, &tlas_tmp);

   /* Build second concurrent TLAS with different offsets */
   VkAccelerationStructureInstanceKHR inst_b[2] = {
      make_inst(mat_translate(0, 0, 0), 0x333333u, 0xff, 0x444444u, 0,
                blas.addr),
      make_inst(mat_translate(4, 0, 0), 0x777777u, 0xff, 0x888888u, 0,
                blas.addr),
   };
   struct accel tlas_b = build_tlas(&c, 0, 2, inst_b, false);

   struct ray_in rays[6] = {
      {{-10, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      {{-6, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      {{-2, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      {{2, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0x0f, 0, 0},
      {{6, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xf0, 0, 0},
      {{10, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0x80, 0, 0},
   };
   struct hit_out out[6] = {0};
   comp_runner_exec(&c, &runner, tlas_a.handle, rays, 6, out, sizeof(out[0]));

   const uint32_t exp_hit[6] = {1, 1, 0, 1, 1, 1};
   const uint32_t exp_cid[6] = {0x000001u, 0xabcdefu, 0, 0xfedcba, 0x000042u,
                                0xffffffu};
   const uint32_t exp_sbt[6] = {0x000000u, 0x123456u, 0, 0xffffffu, 0x000007u,
                                0x800001u};
   const uint32_t exp_id[6] = {0, 1, 0, 3, 4, 5};
   for (int i = 0; i < 6; i++) {
      CHECK(out[i].hit_type == exp_hit[i] && out[i].custom_index == exp_cid[i] &&
               out[i].sbt_offset == exp_sbt[i] &&
               out[i].instance_id == exp_id[i],
            "sbt ray[%d]: hit=%u cid=0x%x sbt=0x%x id=%u (exp %u 0x%x 0x%x %u)",
            i, out[i].hit_type, out[i].custom_index, out[i].sbt_offset,
            out[i].instance_id, exp_hit[i], exp_cid[i], exp_sbt[i], exp_id[i]);
   }

   /* Test two concurrent TLASes in one shader with dynamic rayQueryEXT[2] */
   {
      VkAccelerationStructureInstanceKHR one_a =
         make_inst(mat_translate(0, 0, 0), 0x13579bu, 0xff, 0x2468acu, 0,
                   blas.addr);
      struct accel tlas_c = build_tlas(&c, 0, 1, &one_a, false);

      VkDescriptorSetLayoutBinding bs[3] = {
         {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
          VK_SHADER_STAGE_COMPUTE_BIT, NULL},
         {1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
          VK_SHADER_STAGE_COMPUTE_BIT, NULL},
         {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
      };
      VkDescriptorSetLayoutCreateInfo dslci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 3,
         .pBindings = bs,
      };
      VkDescriptorSetLayout dsl;
      VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &dsl));
      VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
      VkPipelineLayoutCreateInfo plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &pcr,
      };
      VkPipelineLayout pl;
      VK_CHECK(vkCreatePipelineLayout(c.dev, &plci, NULL, &pl));
      VkShaderModule sm = load_shader(&c, "rq_array.comp.spv");
      VkComputePipelineCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = sm,
                   .pName = "main"},
         .layout = pl,
      };
      VkPipeline pipe;
      VK_CHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, NULL,
                                        &pipe));
      vkDestroyShaderModule(c.dev, sm, NULL);

      VkDescriptorPoolSize sizes[2] = {
         {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
      };
      VkDescriptorPoolCreateInfo dpci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      };
      VkDescriptorPool dpool;
      VK_CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &dpool));
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      };
      VkDescriptorSet ds;
      VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));

      struct buf ob = buf_create(&c, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 true);
      VkWriteDescriptorSetAccelerationStructureKHR wa0 = {
         .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &tlas_b.handle,
      };
      VkWriteDescriptorSetAccelerationStructureKHR wa1 = {
         .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &tlas_c.handle,
      };
      VkDescriptorBufferInfo bi = {ob.handle, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet ws[3] = {
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .pNext = &wa0,
          .dstSet = ds,
          .dstBinding = 0,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .pNext = &wa1,
          .dstSet = ds,
          .dstBinding = 1,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = ds,
          .dstBinding = 2,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .pBufferInfo = &bi},
      };
      vkUpdateDescriptorSets(c.dev, 3, ws, 0, NULL);

      for (uint32_t order = 0; order < 2; order++) {
         VkCommandBuffer cmd = cmd_begin(&c);
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                                 &ds, 0, NULL);
         vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &order);
         vkCmdDispatch(cmd, 1, 1, 1);
         cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_HOST_BIT,
                         VK_ACCESS_2_HOST_READ_BIT);
         cmd_submit_wait(&c, cmd);

         const uint32_t *res = ob.map;
         CHECK(res[0] == 1 && res[1] == 0x333333u && res[2] == 0x444444u,
               "rq_array order=%u tlas0: (%u, 0x%x, 0x%x)", order, res[0],
               res[1], res[2]);
         CHECK(res[4] == 1 && res[5] == 0x13579bu && res[6] == 0x2468acu,
               "rq_array order=%u tlas1: (%u, 0x%x, 0x%x)", order, res[4],
               res[5], res[6]);
      }

      buf_destroy(&c, &ob);
      vkDestroyDescriptorPool(c.dev, dpool, NULL);
      vkDestroyPipeline(c.dev, pipe, NULL);
      vkDestroyPipelineLayout(c.dev, pl, NULL);
      vkDestroyDescriptorSetLayout(c.dev, dsl, NULL);
      as_destroy(&c, &tlas_c);
   }

   /* Out-of-order recording with GENERIC TLAS: record cmd_trace BEFORE
    * recording cmd_build, then submit cmd_build before cmd_trace. */
   {
      VkAccelerationStructureInstanceKHR gi =
         make_inst(mat_translate(0, 0, 0), 0x999999u, 0xff, 0xabcdefu, 0,
                   blas.addr);
      struct buf gi_b = buf_create(
         &c, sizeof(gi),
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         true);
      memcpy(gi_b.map, &gi, sizeof(gi));
      VkAccelerationStructureGeometryKHR tg = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
         .geometry.instances = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data.deviceAddress = gi_b.addr,
         },
      };
      uint32_t one = 1;
      VkAccelerationStructureBuildGeometryInfoKHR bgi = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
         .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         .geometryCount = 1,
         .pGeometries = &tg,
      };
      VkAccelerationStructureBuildSizesInfoKHR sz = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
      };
      c.get_as_sizes(c.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                     &bgi, &one, &sz);
      struct accel gen_tlas =
         as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR,
                   sz.accelerationStructureSize);
      struct buf sc = buf_create(&c, sz.buildScratchSize + c.scratch_align,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                 false);

      /* Record trace FIRST before gen_tlas has ever been built! */
      struct ray_in r = {{0, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0};
      struct buf rb = buf_create(&c, sizeof(r),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
      memcpy(rb.map, &r, sizeof(r));
      struct buf ob = buf_create(&c, sizeof(struct hit_out),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
      VkWriteDescriptorSetAccelerationStructureKHR was = {
         .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &gen_tlas.handle,
      };
      VkDescriptorBufferInfo bi_r = {rb.handle, 0, VK_WHOLE_SIZE};
      VkDescriptorBufferInfo bi_o = {ob.handle, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet ws[3] = {
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .pNext = &was,
          .dstSet = runner.ds,
          .dstBinding = 0,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = runner.ds,
          .dstBinding = 1,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .pBufferInfo = &bi_r},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = runner.ds,
          .dstBinding = 2,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .pBufferInfo = &bi_o},
      };
      vkUpdateDescriptorSets(c.dev, 3, ws, 0, NULL);

      VkCommandBuffer cmd_trace = cmd_begin(&c);
      vkCmdBindPipeline(cmd_trace, VK_PIPELINE_BIND_POINT_COMPUTE, runner.pipe);
      vkCmdBindDescriptorSets(cmd_trace, VK_PIPELINE_BIND_POINT_COMPUTE,
                              runner.layout, 0, 1, &runner.ds, 0, NULL);
      uint32_t rc = 1;
      vkCmdPushConstants(cmd_trace, runner.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                         0, 4, &rc);
      vkCmdDispatch(cmd_trace, 1, 1, 1);
      cmd_mem_barrier(cmd_trace, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
      VK_CHECK(vkEndCommandBuffer(cmd_trace));

      /* Record build SECOND */
      VkCommandBuffer cmd_build = cmd_begin(&c);
      bgi.dstAccelerationStructure = gen_tlas.handle;
      bgi.scratchData.deviceAddress = aligned_addr(&sc, c.scratch_align);
      VkAccelerationStructureBuildRangeInfoKHR br = {.primitiveCount = 1};
      const VkAccelerationStructureBuildRangeInfoKHR *brp = &br;
      c.cmd_build_as(cmd_build, 1, &bgi, &brp);
      cmd_mem_barrier(cmd_build,
                      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
      VK_CHECK(vkEndCommandBuffer(cmd_build));

      /* Submit [cmd_build, cmd_trace] in execution order */
      VkCommandBuffer cbs[2] = {cmd_build, cmd_trace};
      VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 2,
         .pCommandBuffers = cbs,
      };
      VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      VkFence fence;
      VK_CHECK(vkCreateFence(c.dev, &fci, NULL, &fence));
      VK_CHECK(vkQueueSubmit(c.gfx_queue, 1, &si, fence));
      VK_CHECK(vkWaitForFences(c.dev, 1, &fence, VK_TRUE, TIMEOUT_NS));
      vkDestroyFence(c.dev, fence, NULL);
      vkFreeCommandBuffers(c.dev, c.gfx_pool, 2, cbs);

      const struct hit_out *ho = ob.map;
      CHECK(ho->hit_type == 1 && ho->custom_index == 0x999999u &&
               ho->sbt_offset == 0xabcdefu,
            "out-of-order GENERIC TLAS: type=%u cid=0x%x sbt=0x%x",
            ho->hit_type, ho->custom_index, ho->sbt_offset);

      buf_destroy(&c, &ob);
      buf_destroy(&c, &rb);
      buf_destroy(&c, &sc);
      as_destroy(&c, &gen_tlas);
      buf_destroy(&c, &gi_b);
   }

   /* OpConvertUToAccelerationStructureKHR: trace TLAS via VkDeviceAddress
    * loaded from SSBO (valid tlas_a, valid tlas_b, null 0, and mixed bcsel
    * between descriptor-backed tlas_a and BDA tlas_b). */
   {
      VkDescriptorSetLayoutBinding bs[3] = {
         {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
          VK_SHADER_STAGE_COMPUTE_BIT, NULL},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
         {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
      };
      VkDescriptorSetLayoutCreateInfo dslci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 3,
         .pBindings = bs,
      };
      VkDescriptorSetLayout dsl;
      VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &dsl));
      VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
      VkPipelineLayoutCreateInfo plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &pcr,
      };
      VkPipelineLayout pl;
      VK_CHECK(vkCreatePipelineLayout(c.dev, &plci, NULL, &pl));
      VkShaderModule sm = load_shader(&c, "rq_bda_as.comp.spv");
      VkComputePipelineCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = sm,
                   .pName = "main"},
         .layout = pl,
      };
      VkPipeline pipe;
      VK_CHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, NULL,
                                        &pipe));
      vkDestroyShaderModule(c.dev, sm, NULL);

      VkDescriptorPoolSize sizes[2] = {
         {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
      };
      VkDescriptorPoolCreateInfo dpci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      };
      VkDescriptorPool dpool;
      VK_CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &dpool));
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      };
      VkDescriptorSet ds;
      VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));

      uint64_t addrs[3] = {tlas_a.addr, tlas_b.addr, 0ull};
      struct buf ab =
         buf_create(&c, sizeof(addrs), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
      memcpy(ab.map, addrs, sizeof(addrs));
      struct buf ob =
         buf_create(&c, 5 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

      VkWriteDescriptorSetAccelerationStructureKHR was = {
         .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &tlas_a.handle,
      };
      VkDescriptorBufferInfo bi_a = {ab.handle, 0, VK_WHOLE_SIZE};
      VkDescriptorBufferInfo bi_o = {ob.handle, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet ws[3] = {
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .pNext = &was,
          .dstSet = ds,
          .dstBinding = 0,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = ds,
          .dstBinding = 1,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .pBufferInfo = &bi_a},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = ds,
          .dstBinding = 2,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .pBufferInfo = &bi_o},
      };
      vkUpdateDescriptorSets(c.dev, 3, ws, 0, NULL);

      uint32_t choose_desc = 1;
      VkCommandBuffer cmd = cmd_begin(&c);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                              &ds, 0, NULL);
      vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4,
                         &choose_desc);
      vkCmdDispatch(cmd, 1, 1, 1);
      cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
      cmd_submit_wait(&c, cmd);

      const uint32_t *res = ob.map;
      /* res[0]: BDA tlas_a inst 1 at x=-6 -> cid=0xabcdef, sbt=0x123456, id=1 */
      CHECK(res[0] == 1 && res[1] == 0xabcdefu && res[2] == 0x123456u &&
               res[3] == 1,
            "bda tlas_a: (%u, 0x%x, 0x%x, %u)", res[0], res[1], res[2], res[3]);
      /* res[1]: BDA tlas_b inst 1 at x=4 -> cid=0x777777, sbt=0x888888, id=1 */
      CHECK(res[4] == 1 && res[5] == 0x777777u && res[6] == 0x888888u &&
               res[7] == 1,
            "bda tlas_b: (%u, 0x%x, 0x%x, %u)", res[4], res[5], res[6], res[7]);
      /* res[2]: BDA null address 0 -> clean miss */
      CHECK(res[8] == 0, "bda null expected miss got %u", res[8]);
      /* res[3]: mixed bcsel selecting descriptor tlas_a */
      CHECK(res[12] == 1 && res[13] == 0xabcdefu && res[14] == 0x123456u,
            "bcsel desc: (%u, 0x%x, 0x%x)", res[12], res[13], res[14]);
      /* res[4]: mixed bcsel selecting BDA tlas_b */
      CHECK(res[16] == 1 && res[17] == 0x777777u && res[18] == 0x888888u,
            "bcsel bda: (%u, 0x%x, 0x%x)", res[16], res[17], res[18]);

      buf_destroy(&c, &ob);
      buf_destroy(&c, &ab);
      vkDestroyDescriptorPool(c.dev, dpool, NULL);
      vkDestroyPipeline(c.dev, pipe, NULL);
      vkDestroyPipelineLayout(c.dev, pl, NULL);
      vkDestroyDescriptorSetLayout(c.dev, dsl, NULL);
   }

   as_destroy(&c, &tlas_b);
   as_destroy(&c, &tlas_a);
   as_destroy(&c, &blas);
   comp_runner_destroy(&c, &runner);
   ctx_fini(&c);
}

/* ============================================================================
 * Case 5: copy-compact
 * CLONE_KHR, COMPACT_KHR, COMPACTED_SIZE_KHR (host get + cmd copy),
 * SERIALIZATION_SIZE_KHR, trace cloned & compacted BLAS/TLAS after destroying
 * originals.
 * ============================================================================ */
static void
test_copy_compact(void)
{
   struct ctx c;
   ctx_init(&c, true, false, false);
   struct comp_runner runner = comp_runner_create(&c, "rq_posfetch.comp.spv",
                                                  VK_NULL_HANDLE);

   const float tri[9] = {-1.5f, -1.0f, 0.25f, 1.5f, -1.0f, 0.25f, 0.0f, 1.5f,
                         0.25f};
   struct accel blas = build_simple_tri_blas(
      &c,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR |
         VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR,
      tri, VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_translate(1.0f, 0.0f, 0.0f), 0x4242, 0xff, 0x777, 0,
                blas.addr);
   struct accel tlas = build_tlas(
      &c, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR, 1, &inst,
      false);

   /* Query COMPACTED_SIZE_KHR for BLAS & TLAS */
   VkQueryPoolCreateInfo qpci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      .queryCount = 2,
   };
   VkQueryPool qp_compact;
   VK_CHECK(vkCreateQueryPool(c.dev, &qpci, NULL, &qp_compact));

   qpci.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR;
   qpci.queryCount = 1;
   VkQueryPool qp_serial;
   VK_CHECK(vkCreateQueryPool(c.dev, &qpci, NULL, &qp_serial));

   struct buf qcopy_buf =
      buf_create(&c, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

   VkCommandBuffer cmd = cmd_begin(&c);
   vkCmdResetQueryPool(cmd, qp_compact, 0, 2);
   vkCmdResetQueryPool(cmd, qp_serial, 0, 1);
   VkAccelerationStructureKHR both[2] = {blas.handle, tlas.handle};
   c.cmd_write_as_props(cmd, 2, both,
                        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                        qp_compact, 0);
   c.cmd_write_as_props(
      cmd, 1, &blas.handle,
      VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, qp_serial,
      0);
   vkCmdCopyQueryPoolResults(cmd, qp_compact, 0, 2, qcopy_buf.handle, 0, 16,
                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
                                VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                   VK_ACCESS_2_HOST_READ_BIT);
   cmd_submit_wait(&c, cmd);

   uint64_t compact_sz[2] = {0, 0};
   VK_CHECK(vkGetQueryPoolResults(
      c.dev, qp_compact, 0, 2, sizeof(compact_sz), compact_sz, sizeof(uint64_t),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   uint64_t serial_res[2] = {0xdeadbeefull, 0};
   VK_CHECK(vkGetQueryPoolResults(
      c.dev, qp_serial, 0, 1, sizeof(serial_res), serial_res, 16,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));

   const uint64_t *copied = qcopy_buf.map;
   printf("  copy-compact: BLAS build=%" PRIu64 " compact=%" PRIu64
          ", TLAS build=%" PRIu64 " compact=%" PRIu64 ", serial=%" PRIu64
          " (avail=%" PRIu64 ")\n",
          (uint64_t)blas.size, compact_sz[0], (uint64_t)tlas.size,
          compact_sz[1], serial_res[0], serial_res[1]);
   CHECK(compact_sz[0] >= 64 && compact_sz[0] <= blas.size,
         "bad BLAS compact size %" PRIu64 " (build %" PRIu64 ")", compact_sz[0],
         (uint64_t)blas.size);
   CHECK(compact_sz[1] >= 64 && compact_sz[1] <= tlas.size,
         "bad TLAS compact size %" PRIu64 " (build %" PRIu64 ")", compact_sz[1],
         (uint64_t)tlas.size);
   CHECK(copied[0] == compact_sz[0] && copied[1] == 1 &&
            copied[2] == compact_sz[1] && copied[3] == 1,
         "cmdCopyQueryPoolResults mismatch: (%" PRIu64 ",%" PRIu64
         ") (%" PRIu64 ",%" PRIu64 ")",
         copied[0], copied[1], copied[2], copied[3]);
   CHECK(serial_res[0] >= 128 && serial_res[1] == 1,
         "serialization query expected (>=128, avail=1), got (%" PRIu64
         ", %" PRIu64 ")",
         serial_res[0], serial_res[1]);

   /* CLONE BLAS (into GENERIC type) + COMPACT BLAS (at exact compact_sz[0]) */
   struct accel blas_clone =
      as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR, blas.size);
   struct accel blas_compact =
      as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                compact_sz[0]);
   struct accel tlas_clone =
      as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, tlas.size);
   struct accel tlas_compact =
      as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, compact_sz[1]);

   cmd = cmd_begin(&c);
   VkCopyAccelerationStructureInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
      .src = blas.handle,
      .dst = blas_clone.handle,
      .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
   };
   c.cmd_copy_as(cmd, &ci);
   ci.dst = blas_compact.handle;
   ci.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
   c.cmd_copy_as(cmd, &ci);
   ci.src = tlas.handle;
   ci.dst = tlas_clone.handle;
   ci.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR;
   c.cmd_copy_as(cmd, &ci);
   ci.dst = tlas_compact.handle;
   ci.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
   c.cmd_copy_as(cmd, &ci);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   cmd_submit_wait(&c, cmd);

   /* Build a new TLAS referencing BOTH cloned BLAS and compacted BLAS */
   VkAccelerationStructureInstanceKHR derived_insts[2] = {
      make_inst(mat_translate(-4.0f, 0.0f, 0.0f), 0x101, 0xff, 0x303, 0,
                blas_clone.addr),
      make_inst(mat_translate(4.0f, 0.0f, 0.0f), 0x202, 0xff, 0x404, 0,
                blas_compact.addr),
   };
   struct accel tlas_from_copies =
      build_tlas(&c, 0, 2, derived_insts, false);

   /* Destroy ORIGINAL blas and tlas to verify independent storage / child refs */
   as_destroy(&c, &tlas);
   as_destroy(&c, &blas);

   /* Trace tlas_clone & tlas_compact (should still hit at x=1.0, cid=0x4242, sbt=0x777) */
   struct ray_in ray1 = {{1.0f, 0.0f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff,
                         0, 0};
   struct pos_hit_out ho = {0};
   comp_runner_exec(&c, &runner, tlas_clone.handle, &ray1, 1, &ho, sizeof(ho));
   CHECK(ho.hit_type == 1 && ho.custom_index == 0x4242 &&
            ho.sbt_offset == 0x777 && nearf(ho.v0[0], -1.5f, 1e-4f) &&
            nearf(ho.v2[2], 0.25f, 1e-4f),
         "tlas_clone hit: type=%u cid=0x%x sbt=0x%x v0x=%f v2z=%f", ho.hit_type,
         ho.custom_index, ho.sbt_offset, ho.v0[0], ho.v2[2]);

   memset(&ho, 0, sizeof(ho));
   comp_runner_exec(&c, &runner, tlas_compact.handle, &ray1, 1, &ho, sizeof(ho));
   CHECK(ho.hit_type == 1 && ho.custom_index == 0x4242 &&
            ho.sbt_offset == 0x777 && nearf(ho.v0[0], -1.5f, 1e-4f) &&
            nearf(ho.v2[2], 0.25f, 1e-4f),
         "tlas_compact hit: type=%u cid=0x%x sbt=0x%x v0x=%f v2z=%f",
         ho.hit_type, ho.custom_index, ho.sbt_offset, ho.v0[0], ho.v2[2]);

   /* Trace tlas_from_copies hitting cloned BLAS (-4) and compacted BLAS (+4) */
   struct ray_in rays2[2] = {
      {{-4.0f, 0.0f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      {{4.0f, 0.0f, 5.0f}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
   };
   struct pos_hit_out ho2[2] = {0};
   comp_runner_exec(&c, &runner, tlas_from_copies.handle, rays2, 2, ho2,
                    sizeof(ho2[0]));
   CHECK(ho2[0].hit_type == 1 && ho2[0].custom_index == 0x101 &&
            ho2[0].sbt_offset == 0x303 && nearf(ho2[0].v1[0], 1.5f, 1e-4f),
         "blas_clone hit failed: type=%u cid=0x%x sbt=0x%x", ho2[0].hit_type,
         ho2[0].custom_index, ho2[0].sbt_offset);
   CHECK(ho2[1].hit_type == 1 && ho2[1].custom_index == 0x202 &&
            ho2[1].sbt_offset == 0x404 && nearf(ho2[1].v1[0], 1.5f, 1e-4f),
         "blas_compact hit failed: type=%u cid=0x%x sbt=0x%x", ho2[1].hit_type,
         ho2[1].custom_index, ho2[1].sbt_offset);

   as_destroy(&c, &tlas_from_copies);
   as_destroy(&c, &tlas_compact);
   as_destroy(&c, &tlas_clone);
   as_destroy(&c, &blas_compact);
   as_destroy(&c, &blas_clone);
   buf_destroy(&c, &qcopy_buf);
   vkDestroyQueryPool(c.dev, qp_serial, NULL);
   vkDestroyQueryPool(c.dev, qp_compact, NULL);
   comp_runner_destroy(&c, &runner);
   ctx_fini(&c);
}

/* ============================================================================
 * Case 6: refit
 * ALLOW_UPDATE_BIT_KHR: in-place & out-of-place BLAS refit (R32G32B32_SFLOAT
 * AND sub-4B-aligned R16G16B16A16_SFLOAT with position fetch) + TLAS refit.
 * ============================================================================ */
static void
test_refit(void)
{
   struct ctx c;
   ctx_init(&c, true, false, false);
   struct comp_runner runner = comp_runner_create(&c, "rq_posfetch.comp.spv",
                                                  VK_NULL_HANDLE);

   /* 6A: R32G32B32_SFLOAT BLAS + TLAS refit (in-place + out-of-place) */
   struct buf vb = buf_create(
      &c, 9 * sizeof(float),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   const float v_init[9] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
   const float v_moved[9] = {4, -1, -2, 6, -1, -2, 5, 1, -2};
   memcpy(vb.map, v_init, sizeof(v_init));

   VkAccelerationStructureGeometryKHR g = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = vb.addr,
         .vertexStride = 12,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR rng = {.primitiveCount = 1};
   VkBuildAccelerationStructureFlagsKHR bflags =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR;
   struct accel blas = as_build_geoms(
      &c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, bflags, 1, &g, &rng);
   struct accel blas_dst =
      as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, blas.size);

   struct buf inst_b = buf_create(
      &c, sizeof(VkAccelerationStructureInstanceKHR),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_translate(0, 0, 0), 0x11, 0xff, 0x22, 0, blas.addr);
   memcpy(inst_b.map, &inst, sizeof(inst));
   VkAccelerationStructureGeometryKHR tg = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = inst_b.addr,
      },
   };
   struct accel tlas = as_build_geoms(
      &c, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR, 1, &tg, &rng);

   struct ray_in rays[2] = {
      {{0, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      {{5, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
   };
   struct pos_hit_out out[2] = {0};
   comp_runner_exec(&c, &runner, tlas.handle, rays, 2, out, sizeof(out[0]));
   CHECK(out[0].hit_type == 1 && nearf(out[0].t, 5.0f, 1e-3f) &&
            out[1].hit_type == 0,
         "before refit: r0=(%u,%f) r1=%u", out[0].hit_type, out[0].t,
         out[1].hit_type);

   /* Refit BLAS out-of-place into blas_dst, AND refit TLAS in-place to point to
    * blas_dst with updated custom_index=0x33, sbt=0x44 and shift (+10,0,0)! */
   memcpy(vb.map, v_moved, sizeof(v_moved));
   VkAccelerationStructureInstanceKHR inst2 =
      make_inst(mat_translate(10, 0, 0), 0x33, 0xff, 0x44, 0, blas_dst.addr);
   memcpy(inst_b.map, &inst2, sizeof(inst2));

   VkDeviceSize sc_sz =
      (blas.update_scratch > tlas.update_scratch ? blas.update_scratch
                                                 : tlas.update_scratch) +
      c.scratch_align + 4096;
   struct buf sc = buf_create(&c, sc_sz,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                              false);

   VkCommandBuffer cmd = cmd_begin(&c);
   VkAccelerationStructureBuildGeometryInfoKHR bgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = bflags,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
      .srcAccelerationStructure = blas.handle,
      .dstAccelerationStructure = blas_dst.handle,
      .geometryCount = 1,
      .pGeometries = &g,
      .scratchData.deviceAddress = aligned_addr(&sc, c.scratch_align),
   };
   const VkAccelerationStructureBuildRangeInfoKHR *rp = &rng;
   c.cmd_build_as(cmd, 1, &bgi, &rp);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
   VkAccelerationStructureBuildGeometryInfoKHR tgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
      .srcAccelerationStructure = tlas.handle,
      .dstAccelerationStructure = tlas.handle,
      .geometryCount = 1,
      .pGeometries = &tg,
      .scratchData.deviceAddress = aligned_addr(&sc, c.scratch_align),
   };
   c.cmd_build_as(cmd, 1, &tgi, &rp);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT);
   cmd_submit_wait(&c, cmd);

   /* Ray at x=0 and x=5 miss; ray at x=15 hits moved tri (local x=5 + inst +10)
    * at z=-2 (t=7.0), with updated position fetch v0=(4,-1,-2), cid=0x33, sbt=0x44 */
   struct ray_in rays_after[3] = {
      {{0, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      {{5, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      {{15, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
   };
   struct pos_hit_out out3[3] = {0};
   comp_runner_exec(&c, &runner, tlas.handle, rays_after, 3, out3,
                    sizeof(out3[0]));
   CHECK(out3[0].hit_type == 0 && out3[1].hit_type == 0,
         "old positions should miss: r0=%u r1=%u", out3[0].hit_type,
         out3[1].hit_type);
   CHECK(out3[2].hit_type == 1 && nearf(out3[2].t, 7.0f, 1e-3f) &&
            out3[2].custom_index == 0x33 && out3[2].sbt_offset == 0x44 &&
            nearf(out3[2].v0[0], 4.0f, 1e-4f) &&
            nearf(out3[2].v0[2], -2.0f, 1e-4f),
         "after refit hit: type=%u t=%f cid=0x%x sbt=0x%x v0=(%f,%f,%f)",
         out3[2].hit_type, out3[2].t, out3[2].custom_index, out3[2].sbt_offset,
         out3[2].v0[0], out3[2].v0[1], out3[2].v0[2]);

   /* 6B: In-place refit of sub-4B-aligned R16G16B16A16_SFLOAT (+2B unaligned) */
   struct buf vb16 = buf_create(
      &c, 64,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   uint16_t *p16 = (uint16_t *)((uint8_t *)vb16.map + 2);
   const float h_init[12] = {-1, -1, 0, 1, 1, -1, 0, 1, 0, 1, 0, 1};
   const float h_move[12] = {-1, -1, -3, 1, 1, -1, -3, 1, 0, 1, -3, 1};
   for (int i = 0; i < 12; i++)
      p16[i] = f32_to_f16(h_init[i]);
   VkAccelerationStructureGeometryKHR g16 = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R16G16B16A16_SFLOAT,
         .vertexData.deviceAddress = vb16.addr + 2,
         .vertexStride = 8,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   struct accel blas16 = as_build_geoms(
      &c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, bflags, 1, &g16,
      &rng);
   /* Update blas16 in-place */
   for (int i = 0; i < 12; i++)
      p16[i] = f32_to_f16(h_move[i]);
   cmd = cmd_begin(&c);
   bgi.srcAccelerationStructure = blas16.handle;
   bgi.dstAccelerationStructure = blas16.handle;
   bgi.pGeometries = &g16;
   c.cmd_build_as(cmd, 1, &bgi, &rp);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT);
   cmd_submit_wait(&c, cmd);

   VkAccelerationStructureInstanceKHR i16 =
      make_inst(mat_translate(0, 0, 0), 0x16, 0xff, 0x16, 0, blas16.addr);
   struct accel tlas16 = build_tlas(&c, 0, 1, &i16, false);
   struct pos_hit_out o16 = {0};
   comp_runner_exec(&c, &runner, tlas16.handle, &rays[0], 1, &o16, sizeof(o16));
   CHECK(o16.hit_type == 1 && nearf(o16.t, 8.0f, 1e-2f) &&
            nearf(o16.v0[2], -3.0f, 1e-2f),
         "f16 in-place refit failed: type=%u t=%f v0z=%f", o16.hit_type, o16.t,
         o16.v0[2]);

   as_destroy(&c, &tlas16);
   as_destroy(&c, &blas16);
   buf_destroy(&c, &vb16);
   buf_destroy(&c, &sc);
   as_destroy(&c, &tlas);
   as_destroy(&c, &blas_dst);
   as_destroy(&c, &blas);
   buf_destroy(&c, &inst_b);
   buf_destroy(&c, &vb);
   comp_runner_destroy(&c, &runner);
   ctx_fini(&c);
}

/* ============================================================================
 * Case 7: vertex-formats
 * All 14 RT v2 vertex formats: format feature bits, native & pre-converted
 * (unaligned offset + odd/tight stride), non-indexed + UINT16 + UINT32 indexed,
 * verified via hits AND position fetch.
 * ============================================================================ */
static void
pack_vertex(VkFormat fmt, uint8_t *dst, float x, float y, float z)
{
   switch (fmt) {
   case VK_FORMAT_R8G8_UNORM:
      dst[0] = (uint8_t)lroundf(x * 255.0f);
      dst[1] = (uint8_t)lroundf(y * 255.0f);
      break;
   case VK_FORMAT_R8G8B8A8_UNORM:
      dst[0] = (uint8_t)lroundf(x * 255.0f);
      dst[1] = (uint8_t)lroundf(y * 255.0f);
      dst[2] = (uint8_t)lroundf(z * 255.0f);
      dst[3] = 255;
      break;
   case VK_FORMAT_R8G8_SNORM:
      ((int8_t *)dst)[0] = (x <= -1.0f) ? -128 : (int8_t)lroundf(x * 127.0f);
      ((int8_t *)dst)[1] = (y <= -1.0f) ? -128 : (int8_t)lroundf(y * 127.0f);
      break;
   case VK_FORMAT_R8G8B8A8_SNORM:
      ((int8_t *)dst)[0] = (x <= -1.0f) ? -128 : (int8_t)lroundf(x * 127.0f);
      ((int8_t *)dst)[1] = (y <= -1.0f) ? -128 : (int8_t)lroundf(y * 127.0f);
      ((int8_t *)dst)[2] = (z <= -1.0f) ? -128 : (int8_t)lroundf(z * 127.0f);
      ((int8_t *)dst)[3] = 127;
      break;
   case VK_FORMAT_R16G16_UNORM: {
      uint16_t v[2] = {(uint16_t)lroundf(x * 65535.0f),
                       (uint16_t)lroundf(y * 65535.0f)};
      memcpy(dst, v, 4);
      break;
   }
   case VK_FORMAT_R16G16B16A16_UNORM: {
      uint16_t v[4] = {(uint16_t)lroundf(x * 65535.0f),
                       (uint16_t)lroundf(y * 65535.0f),
                       (uint16_t)lroundf(z * 65535.0f), 65535};
      memcpy(dst, v, 8);
      break;
   }
   case VK_FORMAT_R16G16_SNORM: {
      int16_t v[2] = {(x <= -1.0f) ? (int16_t)-32768
                                   : (int16_t)lroundf(x * 32767.0f),
                      (y <= -1.0f) ? (int16_t)-32768
                                   : (int16_t)lroundf(y * 32767.0f)};
      memcpy(dst, v, 4);
      break;
   }
   case VK_FORMAT_R16G16B16A16_SNORM: {
      int16_t v[4] = {(x <= -1.0f) ? (int16_t)-32768
                                   : (int16_t)lroundf(x * 32767.0f),
                      (y <= -1.0f) ? (int16_t)-32768
                                   : (int16_t)lroundf(y * 32767.0f),
                      (z <= -1.0f) ? (int16_t)-32768
                                   : (int16_t)lroundf(z * 32767.0f),
                      32767};
      memcpy(dst, v, 8);
      break;
   }
   case VK_FORMAT_R16G16_SFLOAT: {
      uint16_t v[2] = {f32_to_f16(x), f32_to_f16(y)};
      memcpy(dst, v, 4);
      break;
   }
   case VK_FORMAT_R16G16B16A16_SFLOAT: {
      uint16_t v[4] = {f32_to_f16(x), f32_to_f16(y), f32_to_f16(z),
                       f32_to_f16(1.0f)};
      memcpy(dst, v, 8);
      break;
   }
   case VK_FORMAT_R32G32_SFLOAT: {
      float v[2] = {x, y};
      memcpy(dst, v, 8);
      break;
   }
   case VK_FORMAT_R32G32B32_SFLOAT: {
      float v[3] = {x, y, z};
      memcpy(dst, v, 12);
      break;
   }
   case VK_FORMAT_R32G32B32A32_SFLOAT: {
      float v[4] = {x, y, z, 1.0f};
      memcpy(dst, v, 16);
      break;
   }
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
      uint32_t r = (uint32_t)lroundf(x * 1023.0f) & 0x3ffu;
      uint32_t g = (uint32_t)lroundf(y * 1023.0f) & 0x3ffu;
      uint32_t b = (uint32_t)lroundf(z * 1023.0f) & 0x3ffu;
      uint32_t w = r | (g << 10) | (b << 20) | (3u << 30);
      memcpy(dst, &w, 4);
      break;
   }
   default:
      die("unexpected vertex format");
   }
}

static void
test_vertex_formats(void)
{
   struct ctx c;
   ctx_init(&c, true, false, false);
   struct comp_runner runner = comp_runner_create(&c, "rq_posfetch.comp.spv",
                                                  VK_NULL_HANDLE);

   struct fmt_case {
      VkFormat fmt;
      const char *name;
      uint32_t size;
      uint32_t comp_align;
      bool has_z;
      bool is_unorm;
   };
   const struct fmt_case cases[14] = {
      {VK_FORMAT_R8G8_UNORM, "R8G8_UNORM", 2, 1, false, true},
      {VK_FORMAT_R8G8B8A8_UNORM, "R8G8B8A8_UNORM", 4, 1, true, true},
      {VK_FORMAT_R8G8_SNORM, "R8G8_SNORM", 2, 1, false, false},
      {VK_FORMAT_R8G8B8A8_SNORM, "R8G8B8A8_SNORM", 4, 1, true, false},
      {VK_FORMAT_R16G16_UNORM, "R16G16_UNORM", 4, 2, false, true},
      {VK_FORMAT_R16G16B16A16_UNORM, "R16G16B16A16_UNORM", 8, 2, true, true},
      {VK_FORMAT_R16G16_SNORM, "R16G16_SNORM", 4, 2, false, false},
      {VK_FORMAT_R16G16B16A16_SNORM, "R16G16B16A16_SNORM", 8, 2, true, false},
      {VK_FORMAT_R16G16_SFLOAT, "R16G16_SFLOAT", 4, 2, false, false},
      {VK_FORMAT_R16G16B16A16_SFLOAT, "R16G16B16A16_SFLOAT", 8, 2, true, false},
      {VK_FORMAT_R32G32_SFLOAT, "R32G32_SFLOAT", 8, 4, false, false},
      {VK_FORMAT_R32G32B32_SFLOAT, "R32G32B32_SFLOAT", 12, 4, true, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT, "R32G32B32A32_SFLOAT", 16, 4, true, false},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, "A2B10G10R10_UNORM", 4, 4, true,
       true},
   };

   for (unsigned i = 0; i < 14; i++) {
      const struct fmt_case *fc = &cases[i];
      VkFormatProperties3 fp3 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
      VkFormatProperties2 fp2 = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
         .pNext = &fp3,
      };
      vkGetPhysicalDeviceFormatProperties2(c.pdev, fc->fmt, &fp2);
      CHECK((fp3.bufferFeatures &
             VK_FORMAT_FEATURE_2_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR) !=
               0,
            "format %s missing AS vertex buffer feature", fc->name);

      /* Coordinates in [0,1] for UNORM; [-1,1] for SNORM/FLOAT (tests -1 clamp!) */
      const float z = fc->has_z ? (fc->is_unorm ? (128.0f / 255.0f) : -0.5f)
                                : 0.0f;
      const float v[3][3] = {
         {fc->is_unorm ? 0.0f : -1.0f, fc->is_unorm ? 0.0f : -1.0f, z},
         {1.0f, fc->is_unorm ? 0.0f : -1.0f, z},
         {fc->is_unorm ? 0.0f : -1.0f, 1.0f, z},
      };
      const float rx = fc->is_unorm ? 0.25f : -0.25f;
      const float ry = fc->is_unorm ? 0.25f : -0.25f;

      /* Test 3 variants per format:
       *   0: non-indexed, native 4B-aligned offset, tight stride = fc->size
       *   1: UINT16 indexed, firstVertex=1, unaligned offset (+comp_align if <4),
       *      stride = fc->size + comp_align (non-4B stride for 1B/2B!)
       *   2: UINT32 indexed, primitiveOffset=4, stride = fc->size + 4 */
      for (int var = 0; var < 3; var++) {
         uint32_t addr_off = (var == 1 && fc->comp_align < 4) ? fc->comp_align : 0;
         uint32_t stride =
            (var == 0) ? fc->size : (var == 1 ? fc->size + fc->comp_align : fc->size + 4);
         uint32_t first_v = (var == 1) ? 1u : 0u;
         VkIndexType itype = (var == 0)
                                ? VK_INDEX_TYPE_NONE_KHR
                                : (var == 1 ? VK_INDEX_TYPE_UINT16
                                            : VK_INDEX_TYPE_UINT32);

         struct buf vb = buf_create(
            &c, 256,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            true);
         for (uint32_t k = 0; k < 3; k++) {
            uint8_t *dst =
               (uint8_t *)vb.map + addr_off + (first_v + k) * stride;
            pack_vertex(fc->fmt, dst, v[k][0], v[k][1], v[k][2]);
         }

         struct buf ib = {0};
         uint32_t prim_off = 0;
         if (var == 1) {
            ib = buf_create(
               &c, 16,
               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
               true);
            uint16_t idx[3] = {0, 1, 2};
            memcpy(ib.map, idx, sizeof(idx));
         } else if (var == 2) {
            ib = buf_create(
               &c, 32,
               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
               true);
            uint32_t idx[4] = {999, 0, 1, 2};
            memcpy(ib.map, idx, sizeof(idx));
            prim_off = 4;
         }

         VkAccelerationStructureGeometryKHR geom = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .geometry.triangles = {
               .sType =
                  VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
               .vertexFormat = fc->fmt,
               .vertexData.deviceAddress = vb.addr + addr_off,
               .vertexStride = stride,
               .maxVertex = first_v + 2,
               .indexType = itype,
               .indexData.deviceAddress = ib.addr,
            },
         };
         VkAccelerationStructureBuildRangeInfoKHR range = {
            .primitiveCount = 1,
            .primitiveOffset = prim_off,
            .firstVertex = first_v,
         };
         struct accel blas = as_build_geoms(
            &c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR, 1, &geom,
            &range);
         VkAccelerationStructureInstanceKHR inst =
            make_inst(mat_translate(0, 0, 0), i, 0xff, var, 0, blas.addr);
         struct accel tlas = build_tlas(&c, 0, 1, &inst, false);

         struct ray_in ray = {{rx, ry, 2.0f}, 0.01f, {0, 0, -1}, 10.0f, 0, 0xff,
                              0, 0};
         struct pos_hit_out out = {0};
         comp_runner_exec(&c, &runner, tlas.handle, &ray, 1, &out, sizeof(out));

         const float eps = 0.01f;
         CHECK(out.hit_type == 1 && nearf(out.t, 2.0f - z, eps) &&
                  nearf(out.v0[0], v[0][0], eps) &&
                  nearf(out.v0[1], v[0][1], eps) &&
                  nearf(out.v0[2], v[0][2], eps) &&
                  nearf(out.v1[0], v[1][0], eps) &&
                  nearf(out.v2[1], v[2][1], eps),
               "format %s var=%d: hit=%u t=%f (exp %f) v0=(%f,%f,%f) exp=(%f,%f,%f)",
               fc->name, var, out.hit_type, out.t, 2.0f - z, out.v0[0],
               out.v0[1], out.v0[2], v[0][0], v[0][1], v[0][2]);

         as_destroy(&c, &tlas);
         as_destroy(&c, &blas);
         buf_destroy(&c, &ib);
         buf_destroy(&c, &vb);
      }
   }
   printf("  vertex-formats: all 14 formats x 3 variants (42 builds) OK\n");

   comp_runner_destroy(&c, &runner);
   ctx_fini(&c);
}

/* ============================================================================
 * Case 8: multi-queue
 * Verify family[0] (gfx/compute/transfer) + family[1] (transfer), timeline
 * semaphore handoff for staging upload -> AS build/trace -> readback, AND
 * direct AS build/copy on family[1] handed off via timeline semaphore to
 * family[0] compute & fragment ray queries.
 * ============================================================================ */
static void
test_multi_queue(void)
{
   struct ctx c;
   ctx_init(&c, true, false, true);
   CHECK(c.has_xfer_family && c.gfx_family == 0 && c.xfer_family == 1,
         "expected family[0]=gfx/compute and family[1]=transfer, got %u/%u",
         c.gfx_family, c.xfer_family);
   CHECK(VK_API_VERSION_MAJOR(c.props.apiVersion) == 1 &&
            VK_API_VERSION_MINOR(c.props.apiVersion) >= 4,
         "expected Vulkan 1.4.x, got %u.%u.%u",
         VK_API_VERSION_MAJOR(c.props.apiVersion),
         VK_API_VERSION_MINOR(c.props.apiVersion),
         VK_API_VERSION_PATCH(c.props.apiVersion));

   struct comp_runner runner = comp_runner_create(&c, "rq_compute.comp.spv",
                                                  VK_NULL_HANDLE);

   VkSemaphoreTypeCreateInfo stci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = 0,
   };
   VkSemaphoreCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &stci,
   };
   VkSemaphore tl_sem;
   VK_CHECK(vkCreateSemaphore(c.dev, &sci, NULL, &tl_sem));

   const float tri[9] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
   struct buf stage_vb =
      buf_create(&c, sizeof(tri), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
   memcpy(stage_vb.map, tri, sizeof(tri));
   struct buf dev_vb = buf_create(
      &c, sizeof(tri),
      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      false);

   /* Prepare BLAS + clone + TLAS on family[1] (transfer queue), signaled via
    * timeline semaphore value 1 -> family[0] waits on value 1 and traces! */
   VkAccelerationStructureGeometryKHR bg = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = dev_vb.addr,
         .vertexStride = 12,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   uint32_t one = 1;
   VkAccelerationStructureBuildGeometryInfoKHR bbgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = &bg,
   };
   VkAccelerationStructureBuildSizesInfoKHR bsz = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   c.get_as_sizes(c.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bbgi,
                  &one, &bsz);

   struct accel blas =
      as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                bsz.accelerationStructureSize);
   struct accel blas_clone =
      as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                bsz.accelerationStructureSize);

   struct buf inst_b = buf_create(
      &c, 2 * sizeof(VkAccelerationStructureInstanceKHR),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   VkAccelerationStructureInstanceKHR insts[2] = {
      make_inst(mat_translate(-2, 0, 0), 0x81, 0xff, 0x18, 0, blas.addr),
      make_inst(mat_translate(2, 0, 0), 0x82, 0xff, 0x28, 0, blas_clone.addr),
   };
   memcpy(inst_b.map, insts, sizeof(insts));

   VkAccelerationStructureGeometryKHR tg = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = inst_b.addr,
      },
   };
   uint32_t two = 2;
   VkAccelerationStructureBuildGeometryInfoKHR tbgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = &tg,
   };
   VkAccelerationStructureBuildSizesInfoKHR tsz = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   c.get_as_sizes(c.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbgi,
                  &two, &tsz);
   struct accel tlas =
      as_create(&c, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                tsz.accelerationStructureSize);

   struct buf sc = buf_create(
      &c,
      align_up(bsz.buildScratchSize, c.scratch_align) +
         align_up(tsz.buildScratchSize, c.scratch_align) + c.scratch_align,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      false);

   /* Command buffer on family[1] (transfer): copy VB, build BLAS, clone BLAS,
    * build TLAS -> signal timeline semaphore value 1! */
   VkCommandBuffer cmd1 = cmd_begin_pool(&c, c.xfer_pool);
   VkBufferCopy bc = {0, 0, sizeof(tri)};
   vkCmdCopyBuffer(cmd1, stage_vb.handle, dev_vb.handle, 1, &bc);
   cmd_mem_barrier(cmd1, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                      VK_ACCESS_2_SHADER_READ_BIT);

   bbgi.dstAccelerationStructure = blas.handle;
   bbgi.scratchData.deviceAddress = aligned_addr(&sc, c.scratch_align);
   VkAccelerationStructureBuildRangeInfoKHR brng = {.primitiveCount = 1};
   const VkAccelerationStructureBuildRangeInfoKHR *brp = &brng;
   c.cmd_build_as(cmd1, 1, &bbgi, &brp);
   cmd_mem_barrier(cmd1,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

   VkCopyAccelerationStructureInfoKHR cci = {
      .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
      .src = blas.handle,
      .dst = blas_clone.handle,
      .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
   };
   c.cmd_copy_as(cmd1, &cci);
   cmd_mem_barrier(cmd1,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

   tbgi.dstAccelerationStructure = tlas.handle;
   tbgi.scratchData.deviceAddress =
      aligned_addr(&sc, c.scratch_align) +
      align_up(bsz.buildScratchSize, c.scratch_align);
   VkAccelerationStructureBuildRangeInfoKHR trng = {.primitiveCount = 2};
   const VkAccelerationStructureBuildRangeInfoKHR *trp = &trng;
   c.cmd_build_as(cmd1, 1, &tbgi, &trp);
   VK_CHECK(vkEndCommandBuffer(cmd1));

   /* Command buffer on family[0] (compute): wait on timeline=1, trace both
    * instances, write to device-local output -> signal timeline=2! */
   struct ray_in rays[2] = {
      {{-2, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
      {{2, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0},
   };
   struct buf ray_b = buf_create(&c, sizeof(rays),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   memcpy(ray_b.map, rays, sizeof(rays));
   struct buf dev_out = buf_create(
      &c, 2 * sizeof(struct hit_out),
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      false);
   struct buf host_out = buf_create(&c, 2 * sizeof(struct hit_out),
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

   VkWriteDescriptorSetAccelerationStructureKHR was = {
      .sType =
         VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi_r = {ray_b.handle, 0, VK_WHOLE_SIZE};
   VkDescriptorBufferInfo bi_o = {dev_out.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet ws[3] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &was,
       .dstSet = runner.ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = runner.ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi_r},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = runner.ds,
       .dstBinding = 2,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi_o},
   };
   vkUpdateDescriptorSets(c.dev, 3, ws, 0, NULL);

   VkCommandBuffer cmd0 = cmd_begin_pool(&c, c.gfx_pool);
   vkCmdBindPipeline(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, runner.pipe);
   vkCmdBindDescriptorSets(cmd0, VK_PIPELINE_BIND_POINT_COMPUTE, runner.layout,
                           0, 1, &runner.ds, 0, NULL);
   uint32_t rc = 2;
   vkCmdPushConstants(cmd0, runner.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4,
                      &rc);
   vkCmdDispatch(cmd0, 1, 1, 1);
   VK_CHECK(vkEndCommandBuffer(cmd0));

   /* Command buffer 2 on family[1] (transfer): wait on timeline=2, copy dev_out
    * -> host_out, signal timeline=3! */
   VkCommandBuffer cmd2 = cmd_begin_pool(&c, c.xfer_pool);
   VkBufferCopy obc = {0, 0, 2 * sizeof(struct hit_out)};
   vkCmdCopyBuffer(cmd2, dev_out.handle, host_out.handle, 1, &obc);
   VK_CHECK(vkEndCommandBuffer(cmd2));

   /* Submit all 3 across the two queues chained via timeline semaphore */
   VkCommandBufferSubmitInfo cbsi1 = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd1,
   };
   VkSemaphoreSubmitInfo sig1 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = tl_sem,
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 sub1 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cbsi1,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig1,
   };
   VK_CHECK(vkQueueSubmit2(c.xfer_queue, 1, &sub1, VK_NULL_HANDLE));

   VkSemaphoreSubmitInfo wait1 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = tl_sem,
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   };
   VkCommandBufferSubmitInfo cbsi0 = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd0,
   };
   VkSemaphoreSubmitInfo sig2 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = tl_sem,
      .value = 2,
      .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   };
   VkSubmitInfo2 sub0 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait1,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cbsi0,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig2,
   };
   VK_CHECK(vkQueueSubmit2(c.gfx_queue, 1, &sub0, VK_NULL_HANDLE));

   VkSemaphoreSubmitInfo wait2 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = tl_sem,
      .value = 2,
      .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
   };
   VkCommandBufferSubmitInfo cbsi2 = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd2,
   };
   VkSemaphoreSubmitInfo sig3 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = tl_sem,
      .value = 3,
      .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
   };
   VkSubmitInfo2 sub2 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cbsi2,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig3,
   };
   VK_CHECK(vkQueueSubmit2(c.xfer_queue, 1, &sub2, VK_NULL_HANDLE));

   uint64_t wait_val = 3;
   VkSemaphoreWaitInfo swi = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1,
      .pSemaphores = &tl_sem,
      .pValues = &wait_val,
   };
   VK_CHECK(vkWaitSemaphores(c.dev, &swi, TIMEOUT_NS));

   const struct hit_out *out = host_out.map;
   CHECK(out[0].hit_type == 1 && out[0].custom_index == 0x81 &&
            out[0].sbt_offset == 0x18 && nearf(out[0].t, 5.0f, 1e-3f),
         "multi-queue ray0: type=%u cid=0x%x sbt=0x%x t=%f", out[0].hit_type,
         out[0].custom_index, out[0].sbt_offset, out[0].t);
   CHECK(out[1].hit_type == 1 && out[1].custom_index == 0x82 &&
            out[1].sbt_offset == 0x28 && nearf(out[1].t, 5.0f, 1e-3f),
         "multi-queue ray1 (cloned on family[1]): type=%u cid=0x%x sbt=0x%x t=%f",
         out[1].hit_type, out[1].custom_index, out[1].sbt_offset, out[1].t);

   vkFreeCommandBuffers(c.dev, c.xfer_pool, 1, &cmd2);
   vkFreeCommandBuffers(c.dev, c.gfx_pool, 1, &cmd0);
   vkFreeCommandBuffers(c.dev, c.xfer_pool, 1, &cmd1);
   vkDestroySemaphore(c.dev, tl_sem, NULL);
   buf_destroy(&c, &host_out);
   buf_destroy(&c, &dev_out);
   buf_destroy(&c, &ray_b);
   buf_destroy(&c, &sc);
   as_destroy(&c, &tlas);
   as_destroy(&c, &blas_clone);
   as_destroy(&c, &blas);
   buf_destroy(&c, &inst_b);
   buf_destroy(&c, &dev_vb);
   buf_destroy(&c, &stage_vb);
   comp_runner_destroy(&c, &runner);
   ctx_fini(&c);
}

/* ============================================================================
 * Case 9: cache-viewport
 * VkPipelineCache serialize/deserialize + UUID validation/invalidation, plus
 * VK_KHR_maintenance1 positive vs negative viewport height flip with fragment
 * ray query.
 * ============================================================================ */
static void
test_cache_viewport(void)
{
   struct ctx c;
   ctx_init(&c, true, false, false);

   const float tri[9] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
   struct accel blas =
      build_simple_tri_blas(&c, 0, tri, VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_translate(0, 0, 0), 0x99, 0xff, 0x55, 0, blas.addr);
   struct accel tlas = build_tlas(&c, 0, 1, &inst, false);

   /* 9A. Pipeline cache serialize / reload / UUID mismatch invalidation */
   VkPipelineCacheCreateInfo pcci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   VkPipelineCache cache1;
   VK_CHECK(vkCreatePipelineCache(c.dev, &pcci, NULL, &cache1));
   struct comp_runner r1 = comp_runner_create(&c, "rq_compute.comp.spv", cache1);

   size_t blob_sz = 0;
   VK_CHECK(vkGetPipelineCacheData(c.dev, cache1, &blob_sz, NULL));
   CHECK(blob_sz >= 32, "pipeline cache blob too small: %zu", blob_sz);
   uint8_t *blob = malloc(blob_sz);
   VK_CHECK(vkGetPipelineCacheData(c.dev, cache1, &blob_sz, blob));

   /* Verify standard Vulkan pipeline cache header (headerSize=32, version=1,
    * vendorID, deviceID, pipelineCacheUUID[16]). */
   VkPipelineCacheHeaderVersionOne hdr;
   memcpy(&hdr, blob, sizeof(hdr));
   CHECK(hdr.headerSize >= sizeof(hdr) &&
            hdr.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
            hdr.vendorID == c.props.vendorID &&
            hdr.deviceID == c.props.deviceID &&
            memcmp(hdr.pipelineCacheUUID, c.props.pipelineCacheUUID,
                   VK_UUID_SIZE) == 0,
         "pipeline cache header mismatch (hdrSz=%u ver=%u)", hdr.headerSize,
         hdr.headerVersion);

   /* Reload valid cache */
   pcci.initialDataSize = blob_sz;
   pcci.pInitialData = blob;
   VkPipelineCache cache2;
   VK_CHECK(vkCreatePipelineCache(c.dev, &pcci, NULL, &cache2));
   struct comp_runner r2 = comp_runner_create(&c, "rq_compute.comp.spv", cache2);

   /* Mutate UUID byte -> driver must reject stale cache cleanly and recompile */
   blob[offsetof(VkPipelineCacheHeaderVersionOne, pipelineCacheUUID)] ^= 0xffu;
   VkPipelineCache cache3;
   VK_CHECK(vkCreatePipelineCache(c.dev, &pcci, NULL, &cache3));
   struct comp_runner r3 = comp_runner_create(&c, "rq_compute.comp.spv", cache3);
   free(blob);

   struct ray_in ray = {{0, 0, 5}, 0.01f, {0, 0, -1}, 20.0f, 0, 0xff, 0, 0};
   struct hit_out h1 = {0}, h2 = {0}, h3 = {0};
   comp_runner_exec(&c, &r1, tlas.handle, &ray, 1, &h1, sizeof(h1));
   comp_runner_exec(&c, &r2, tlas.handle, &ray, 1, &h2, sizeof(h2));
   comp_runner_exec(&c, &r3, tlas.handle, &ray, 1, &h3, sizeof(h3));
   CHECK(h1.hit_type == 1 && h2.hit_type == 1 && h3.hit_type == 1 &&
            h1.sbt_offset == 0x55 && h2.sbt_offset == 0x55 &&
            h3.sbt_offset == 0x55,
         "cache runs mismatch: h1=(%u,0x%x) h2=(%u,0x%x) h3=(%u,0x%x)",
         h1.hit_type, h1.sbt_offset, h2.hit_type, h2.sbt_offset, h3.hit_type,
         h3.sbt_offset);

   comp_runner_destroy(&c, &r3);
   comp_runner_destroy(&c, &r2);
   comp_runner_destroy(&c, &r1);
   vkDestroyPipelineCache(c.dev, cache3, NULL);
   vkDestroyPipelineCache(c.dev, cache2, NULL);
   vkDestroyPipelineCache(c.dev, cache1, NULL);
   printf("  cache-viewport: pipeline cache (%zu B) + UUID invalidation OK\n",
          blob_sz);

   /* 9B. VK_KHR_maintenance1 negative viewport height sanity */
   const uint32_t W = 64, H = 64;
   struct rt_img rt = rt_img_create(&c, W, H);
   VkDescriptorSetLayoutBinding b = {
      0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
      VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &b,
   };
   VkDescriptorSetLayout dsl;
   VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &dsl));
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl;
   VK_CHECK(vkCreatePipelineLayout(c.dev, &plci, NULL, &pl));
   VkShaderModule vs = load_shader(&c, "rq_viewport.vert.spv");
   VkShaderModule fs = load_shader(&c, "rq_viewport.frag.spv");
   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = vs,
       .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = fs,
       .pName = "main"},
   };
   VkPipeline pipe = create_gfx_pipe(&c, pl, VK_NULL_HANDLE, 2, stages);
   vkDestroyShaderModule(c.dev, vs, NULL);
   vkDestroyShaderModule(c.dev, fs, NULL);

   VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1};
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &dps,
   };
   VkDescriptorPool dpool;
   VK_CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &dpool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet ds;
   VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
   VkWriteDescriptorSetAccelerationStructureKHR was = {
      .sType =
         VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &was,
      .dstSet = ds,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
   };
   vkUpdateDescriptorSets(c.dev, 1, &w, 0, NULL);

   VkRect2D sc = {{0, 0}, {W, H}};
   for (int neg = 0; neg < 2; neg++) {
      VkViewport vp = neg ? (VkViewport){0, (float)H, (float)W, -(float)H, 0, 1}
                          : (VkViewport){0, 0, (float)W, (float)H, 0, 1};
      VkCommandBuffer cmd = cmd_begin(&c);
      rt_img_transition(
         cmd, rt.img,
         neg ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = sc,
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      vkCmdBeginRendering(cmd, &ri);
      vkCmdSetViewport(cmd, 0, 1, &vp);
      vkCmdSetScissor(cmd, 0, 1, &sc);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                              &ds, 0, NULL);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);
      rt_img_copy_to_host(cmd, &rt);
      cmd_submit_wait(&c, cmd);

      /* Top-left pixel (4, 4) vs bottom-left pixel (4, 59):
       * Triangle covers NDC (-1,-1), (1,-1), (-1,0) -> upper-left in Vulkan!
       * Positive viewport: (4,4) is RED (255,0,0), (4,59) is BLACK (0,0,0).
       * Negative viewport: flipped -> (4,4) is BLACK, (4,59) is RED! */
      const uint8_t *ptop = rt_pixel(&rt, 4, 4);
      const uint8_t *pbot = rt_pixel(&rt, 4, 59);
      if (!neg) {
         CHECK(ptop[0] == 255 && ptop[2] == 0 && pbot[0] == 0 && pbot[2] == 0,
               "pos viewport: top=(%u,%u,%u) bot=(%u,%u,%u)", ptop[0], ptop[1],
               ptop[2], pbot[0], pbot[1], pbot[2]);
      } else {
         CHECK(ptop[0] == 0 && ptop[2] == 0 && pbot[0] == 255 && pbot[2] == 0,
               "neg viewport: top=(%u,%u,%u) bot=(%u,%u,%u)", ptop[0], ptop[1],
               ptop[2], pbot[0], pbot[1], pbot[2]);
      }
   }
   printf("  cache-viewport: maintenance1 negative viewport height OK\n");

   vkDestroyDescriptorPool(c.dev, dpool, NULL);
   vkDestroyPipeline(c.dev, pipe, NULL);
   vkDestroyPipelineLayout(c.dev, pl, NULL);
   vkDestroyDescriptorSetLayout(c.dev, dsl, NULL);
   rt_img_destroy(&c, &rt);
   as_destroy(&c, &tlas);
   as_destroy(&c, &blas);
   ctx_fini(&c);
}

/* Case 10: a texture sampled at a known place between two ray queries */
static void
test_fixed_texel(void)
{
   struct ctx c;
   ctx_init(&c, false, false, false);

   const float tri[9] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
   struct accel blas = build_simple_tri_blas(&c, 0, tri, VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_translate(0, 0, 0), 0, 0xff, 0, 0, blas.addr);
   struct accel tlas = build_tlas(&c, 0, 1, &inst, false);

   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R16G16B16A16_SFLOAT,
      .extent = {4, 4, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImage img;
   VK_CHECK(vkCreateImage(c.dev, &ici, NULL, &img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(c.dev, img, &mr);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(&c, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   VkDeviceMemory mem;
   VK_CHECK(vkAllocateMemory(c.dev, &mai, NULL, &mem));
   VK_CHECK(vkBindImageMemory(c.dev, img, mem, 0));
   const VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ici.format,
      .subresourceRange = all,
   };
   VkImageView view;
   VK_CHECK(vkCreateImageView(c.dev, &ivci, NULL, &view));
   VkSamplerCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
   VkSampler sampler;
   VK_CHECK(vkCreateSampler(c.dev, &smci, NULL, &sampler));

   VkDescriptorSetLayoutBinding bindings[3] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
       VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       NULL},
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 3,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout dsl;
   VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &dsl));
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout layout;
   VK_CHECK(vkCreatePipelineLayout(c.dev, &plci, NULL, &layout));
   VkShaderModule sm = load_shader(&c, "rq_fixed_texel.comp.spv");
   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm,
                .pName = "main"},
      .layout = layout,
   };
   VkPipeline pipe;
   VK_CHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, NULL,
                                     &pipe));
   vkDestroyShaderModule(c.dev, sm, NULL);

   VkDescriptorPoolSize sizes[3];
   for (uint32_t i = 0; i < 3; i++)
      sizes[i] = (VkDescriptorPoolSize){bindings[i].descriptorType, 1};
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 3,
      .pPoolSizes = sizes,
   };
   VkDescriptorPool pool;
   VK_CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &pool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet ds;
   VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));

   struct buf out = buf_create(&c, 8 * 4,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   memset(out.map, 0xff, 8 * 4);
   VkWriteDescriptorSetAccelerationStructureKHR was = {
      .sType =
         VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorImageInfo ii = {sampler, view, VK_IMAGE_LAYOUT_GENERAL};
   VkDescriptorBufferInfo bi = {out.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[3];
   for (uint32_t i = 0; i < 3; i++)
      writes[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = ds,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = bindings[i].descriptorType,
      };
   writes[0].pNext = &was;
   writes[1].pImageInfo = &ii;
   writes[2].pBufferInfo = &bi;
   vkUpdateDescriptorSets(c.dev, 3, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(&c);
   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = all,
   };
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   });
   vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL,
                        &(VkClearColorValue){.float32 = {0.25f, 0.5f, 1.5f, 1}},
                        1, &all);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                           &ds, 0, NULL);
   vkCmdDispatch(cmd, 1, 1, 1);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
   cmd_submit_wait(&c, cmd);

   /* Four rays hit and find the triangle again from 3 behind it; four miss and
    * give the texel's 1.5 as a half. */
   const uint32_t *got = out.map;
   for (uint32_t i = 0; i < 8; i++) {
      const uint32_t want = i < 4 ? 0x40400000u : 0x3e00u;
      CHECK(got[i] == want, "fixed texel: ray %u gave 0x%x, expected 0x%x", i,
            got[i], want);
   }

   buf_destroy(&c, &out);
   vkDestroyDescriptorPool(c.dev, pool, NULL);
   vkDestroyPipeline(c.dev, pipe, NULL);
   vkDestroyPipelineLayout(c.dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c.dev, dsl, NULL);
   vkDestroySampler(c.dev, sampler, NULL);
   vkDestroyImageView(c.dev, view, NULL);
   vkDestroyImage(c.dev, img, NULL);
   vkFreeMemory(c.dev, mem, NULL);
   as_destroy(&c, &tlas);
   as_destroy(&c, &blas);
   ctx_fini(&c);
}

int
main(int argc, char **argv)
{
   if (argc != 2) {
      fprintf(stderr, "Usage: %s <case>\n", argv[0]);
      return 2;
   }
   const char *m = argv[1];
   if (strcmp(m, "compute") == 0)
      test_compute();
   else if (strcmp(m, "render-stages") == 0)
      test_render_stages();
   else if (strcmp(m, "position-fetch") == 0)
      test_position_fetch();
   else if (strcmp(m, "sbt-directory") == 0)
      test_sbt_directory();
   else if (strcmp(m, "copy-compact") == 0)
      test_copy_compact();
   else if (strcmp(m, "refit") == 0)
      test_refit();
   else if (strcmp(m, "vertex-formats") == 0)
      test_vertex_formats();
   else if (strcmp(m, "multi-queue") == 0)
      test_multi_queue();
   else if (strcmp(m, "cache-viewport") == 0)
      test_cache_viewport();
   else if (strcmp(m, "fixed-texel") == 0)
      test_fixed_texel();
   else {
      fprintf(stderr, "Unknown case: %s\n", m);
      return 2;
   }
   return 0;
}
