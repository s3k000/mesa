/*
 * Acceleration structures whose commands are recorded in another order than
 * they run in, at the same time, or more than once.
 * SPDX-License-Identifier: MIT
 *
 *   as_order CASE    the driver takes the program for vkd3d-proton, which
 *                    places structures by address alone; "plain-" before the
 *                    name of a case leaves that out
 */

#include <vulkan/vulkan.h>

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TIMEOUT_NS (10ull * 1000 * 1000 * 1000)
#define CHECK(cond, ...)                                                       \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL (line %d): ", __LINE__);                        \
         fprintf(stderr, __VA_ARGS__);                                         \
         fprintf(stderr, "\n");                                                \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(expr)                                                               \
   do {                                                                        \
      VkResult r_ = (expr);                                                    \
      CHECK(r_ == VK_SUCCESS, "%s -> %d", #expr, (int)r_);                     \
   } while (0)

struct buf {
   VkBuffer handle;
   VkDeviceMemory mem;
   uint8_t *map;
   VkDeviceAddress addr;
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkPhysicalDeviceMemoryProperties mem_props;
static VkPipelineLayout layout;
static VkPipeline pipeline;
static uint32_t family;
static bool plain;

#define PROCS(X)                                                               \
   X(GetAccelerationStructureBuildSizesKHR)                                    \
   X(CreateAccelerationStructureKHR)                                           \
   X(DestroyAccelerationStructureKHR)                                          \
   X(GetAccelerationStructureDeviceAddressKHR)                                 \
   X(CmdBuildAccelerationStructuresKHR)                                        \
   X(CmdCopyAccelerationStructureKHR)                                          \
   X(CmdCopyAccelerationStructureToMemoryKHR)                                  \
   X(CmdCopyMemoryToAccelerationStructureKHR)                                  \
   X(CmdWriteAccelerationStructuresPropertiesKHR)
#define X(name) static PFN_vk##name p##name;
PROCS(X)
#undef X

static struct buf
buf_new(VkDeviceSize size)
{
   struct buf b = {0};
   const VkBufferCreateInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage =
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VK(vkCreateBuffer(dev, &bi, NULL, &b.handle));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, b.handle, &mr);
   uint32_t type = UINT32_MAX;
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < mem_props.memoryTypeCount && type == UINT32_MAX; i++)
      if ((mr.memoryTypeBits & (1u << i)) &&
          (mem_props.memoryTypes[i].propertyFlags & want) == want)
         type = i;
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
   VK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
   VK(vkBindBufferMemory(dev, b.handle, b.mem, 0));
   VK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, (void **)&b.map));
   memset(b.map, 0, size);
   const VkBufferDeviceAddressInfo di = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = b.handle,
   };
   b.addr = vkGetBufferDeviceAddress(dev, &di);
   return b;
}

static void
buf_free(struct buf *b)
{
   vkDestroyBuffer(dev, b->handle, NULL);
   vkFreeMemory(dev, b->mem, NULL);
}

/* A structure at an address, as vkd3d-proton has them: of either level, over
 * all of its buffer. */
struct as {
   struct buf b;
   VkAccelerationStructureKHR handle;
   VkDeviceAddress addr;
};

static struct as
as_new(VkDeviceSize size)
{
   struct as a = {.b = buf_new(size)};
   const VkAccelerationStructureCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = a.b.handle,
      .size = size,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR,
   };
   VK(pCreateAccelerationStructureKHR(dev, &ci, NULL, &a.handle));
   const VkAccelerationStructureDeviceAddressInfoKHR di = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = a.handle,
   };
   a.addr = pGetAccelerationStructureDeviceAddressKHR(dev, &di);
   return a;
}

static void
as_free(struct as *a)
{
   pDestroyAccelerationStructureKHR(dev, a->handle, NULL);
   buf_free(&a->b);
}

static VkCommandBuffer
cmd_new(VkCommandPool from, VkCommandBufferUsageFlags flags)
{
   VkCommandBuffer cmd;
   const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = from,
      .commandBufferCount = 1,
   };
   VK(vkAllocateCommandBuffers(dev, &ai, &cmd));
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = flags,
   };
   VK(vkBeginCommandBuffer(cmd, &bi));
   return cmd;
}

static void
barrier(VkCommandBuffer cmd)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask =
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
}

static void
end(VkCommandBuffer cmd)
{
   barrier(cmd);
   VK(vkEndCommandBuffer(cmd));
}

static void
submit(uint32_t count, const VkCommandBuffer *cmds)
{
   VkFence fence;
   const VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VK(vkCreateFence(dev, &fi, NULL, &fence));
   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = count,
      .pCommandBuffers = cmds,
   };
   VK(vkQueueSubmit(queue, 1, &si, fence));
   VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, TIMEOUT_NS));
   vkDestroyFence(dev, fence, NULL);
}

static VkCommandBuffer
begin(void)
{
   return cmd_new(pool, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
}

static void
run(VkCommandBuffer cmd)
{
   end(cmd);
   submit(1, &cmd);
}

/* What a build reads. Instances and triangles are a unit wide, at x. */
struct input {
   struct buf data, scratch;
   uint32_t count;
   bool top;
};

static struct input
triangles(uint32_t count, float x)
{
   struct input in = {
      .data = buf_new(count * 36), .scratch = buf_new(4 << 20), .count = count};
   float *v = (float *)in.data.map;
   for (uint32_t i = 0; i < count; i++, v += 9) {
      const float t[9] = {x + i * 4 - 1, -1, 0, x + i * 4 + 1, -1, 0, x + i * 4, 1, 0};
      memcpy(v, t, sizeof(t));
   }
   return in;
}

static void
place(struct input *in, uint32_t i, VkDeviceAddress blas, float x, uint32_t id)
{
   const VkAccelerationStructureInstanceKHR inst = {
      .transform = {{{1, 0, 0, x}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
      .instanceCustomIndex = id,
      .mask = 0xff,
      .instanceShaderBindingTableRecordOffset = id * 10,
      .accelerationStructureReference = blas,
   };
   memcpy(in->data.map + i * sizeof(inst), &inst, sizeof(inst));
}

static struct input
instances(uint32_t count, VkDeviceAddress blas, float x, uint32_t id)
{
   struct input in = {
      .data = buf_new(count * sizeof(VkAccelerationStructureInstanceKHR)),
      .scratch = buf_new(4 << 20), .count = count, .top = true};
   for (uint32_t i = 0; i < count; i++)
      place(&in, i, blas, x + i * 4, id + i);
   return in;
}

static void
input_free(struct input *in)
{
   buf_free(&in->data);
   buf_free(&in->scratch);
}

#define ALL_FLAGS                                                              \
   (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |                     \
    VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)

static void
build(VkCommandBuffer cmd, const struct input *in, const struct as *dst,
      const struct as *update)
{
   VkAccelerationStructureGeometryKHR g = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
   };
   if (in->top) {
      g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
      g.flags = 0;
      g.geometry.instances = (VkAccelerationStructureGeometryInstancesDataKHR){
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = in->data.addr,
      };
   } else {
      g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      g.geometry.triangles = (VkAccelerationStructureGeometryTrianglesDataKHR){
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = in->data.addr,
         .vertexStride = 12,
         .maxVertex = in->count * 3 - 1,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      };
   }
   const VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = in->top ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                      : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = ALL_FLAGS,
      .mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                     : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .srcAccelerationStructure = update ? update->handle : VK_NULL_HANDLE,
      .dstAccelerationStructure = dst->handle,
      .geometryCount = 1,
      .pGeometries = &g,
      .scratchData.deviceAddress = (in->scratch.addr + 255) & ~255ull,
   };
   const VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = in->count};
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
   pCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &ranges);
   barrier(cmd);
}

static void
copy(VkCommandBuffer cmd, const struct as *src, const struct as *dst,
     bool compact)
{
   const VkCopyAccelerationStructureInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
      .src = src->handle,
      .dst = dst->handle,
      .mode = compact ? VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
                      : VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
   };
   pCmdCopyAccelerationStructureKHR(cmd, &ci);
   barrier(cmd);
}

static VkQueryPool
queries(VkQueryType type)
{
   VkQueryPool q;
   const VkQueryPoolCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = type,
      .queryCount = 1,
   };
   VK(vkCreateQueryPool(dev, &ci, NULL, &q));
   return q;
}

static void
ask(VkCommandBuffer cmd, const struct as *a, VkQueryPool q, VkQueryType type)
{
   vkCmdResetQueryPool(cmd, q, 0, 1);
   pCmdWriteAccelerationStructuresPropertiesKHR(cmd, 1, &a->handle, type, q, 0);
}

static uint64_t
answer(VkQueryPool q)
{
   uint64_t v = 0;
   VK(vkGetQueryPoolResults(dev, q, 0, 1, 8, &v, 8,
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   return v;
}

static void
trace(VkCommandBuffer cmd, const struct as *tlas, float x, const struct buf *out,
      uint32_t slot)
{
   const struct { uint64_t tlas, out; float x; uint32_t pad; } push = {
      tlas->addr, out->addr + slot * 16, x, 0};
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                      &push);
   vkCmdDispatch(cmd, 1, 1, 1);
   barrier(cmd);
}

/* id 0: nothing is to be hit there */
static void
expect(const struct buf *out, uint32_t slot, uint32_t id, const char *what)
{
   const uint32_t *r = (const uint32_t *)out->map + slot * 4;
   CHECK(r[0] == (id != 0) && (!id || (r[1] == id && r[2] == id * 10)),
         "%s: hit %u of instance %u, offset %u, expected instance %u", what,
         r[0], r[1], r[2], id);
}

/* A compacted structure updated in place */
static void
case_compact_update(void)
{
   struct buf out = buf_new(256);
   struct as blas = as_new(1 << 20), small = as_new(1 << 20);
   struct as tlas = as_new(1 << 20), tight = as_new(1 << 20);
   struct input tri = triangles(1, 0), at0 = instances(1, small.addr, 0, 5);
   VkQueryPool qb = queries(VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR);
   VkQueryPool qt = queries(VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR);

   VkCommandBuffer cmd = begin();
   build(cmd, &tri, &blas, NULL);
   ask(cmd, &blas, qb, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR);
   run(cmd);
   cmd = begin();
   copy(cmd, &blas, &small, true);
   build(cmd, &at0, &tlas, NULL);
   ask(cmd, &tlas, qt, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR);
   run(cmd);
   printf("compacted: bottom %llu, top %llu bytes\n",
          (unsigned long long)answer(qb), (unsigned long long)answer(qt));
   cmd = begin();
   copy(cmd, &tlas, &tight, true);
   trace(cmd, &tight, 0, &out, 0);
   run(cmd);
   expect(&out, 0, 5, "compacted");

   for (uint32_t i = 1; i <= 3; i++) {
      place(&at0, 0, small.addr, i * 8.0f, 5 + i);
      cmd = begin();
      build(cmd, &tri, &small, &small);
      build(cmd, &at0, &tight, &tight);
      trace(cmd, &tight, i * 8.0f, &out, 0);
      trace(cmd, &tight, 0, &out, 1);
      run(cmd);
      expect(&out, 0, 5 + i, "updated in place");
      expect(&out, 1, 0, "where it was");
   }
   vkDestroyQueryPool(dev, qb, NULL);
   vkDestroyQueryPool(dev, qt, NULL);
   input_free(&tri), input_free(&at0);
   as_free(&blas), as_free(&small), as_free(&tlas), as_free(&tight);
   buf_free(&out);
}

/* Everything that reads a structure recorded before what makes it */
static void
case_reversed(void)
{
   struct buf out = buf_new(256), blob = buf_new(1 << 16), blob2 = buf_new(1 << 16);
   struct as blas = as_new(1 << 20), a = as_new(1 << 20), b = as_new(1 << 20);
   struct as moved = as_new(1 << 20), back = as_new(1 << 20);
   struct input tri = triangles(1, 0), at0 = instances(2, blas.addr, 0, 7);
   struct input at8 = instances(2, blas.addr, 8, 20);
   const VkQueryType types[3] = {
      VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR,
      VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR};
   VkQueryPool q[3];

   enum { BUILD, CLONE, UPDATE, WRITE, MOVE, READ, TRACE, COUNT };
   VkCommandBuffer cmds[COUNT];
   for (int i = COUNT - 1; i >= 0; i--) {
      VkCommandBuffer cmd = cmds[i] = begin();
      switch (i) {
      case BUILD:
         build(cmd, &tri, &blas, NULL);
         build(cmd, &at0, &a, NULL);
         break;
      case CLONE:
         copy(cmd, &a, &b, false);
         for (int k = 0; k < 3; k++) {
            q[k] = queries(types[k]);
            ask(cmd, &a, q[k], types[k]);
         }
         break;
      case UPDATE: build(cmd, &at8, &moved, &a); break;
      case WRITE: {
         const VkCopyAccelerationStructureToMemoryInfoKHR ci = {
            .sType =
               VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
            .src = moved.handle,
            .dst.deviceAddress = blob.addr,
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
         };
         pCmdCopyAccelerationStructureToMemoryKHR(cmd, &ci);
         break;
      }
      case MOVE:
         vkCmdCopyBuffer(cmd, blob.handle, blob2.handle, 1,
                         &(VkBufferCopy){.size = 1 << 16});
         break;
      case READ: {
         const VkCopyMemoryToAccelerationStructureInfoKHR ci = {
            .sType =
               VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
            .src.deviceAddress = blob2.addr,
            .dst = back.handle,
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
         };
         pCmdCopyMemoryToAccelerationStructureKHR(cmd, &ci);
         break;
      }
      case TRACE:
         trace(cmd, &a, 0, &out, 0);
         trace(cmd, &b, 4, &out, 1);
         trace(cmd, &moved, 8, &out, 2);
         trace(cmd, &moved, 0, &out, 3);
         trace(cmd, &back, 12, &out, 4);
         break;
      }
      end(cmd);
   }
   submit(COUNT, cmds);
   expect(&out, 0, 7, "built");
   expect(&out, 1, 8, "cloned");
   expect(&out, 2, 20, "updated from another");
   expect(&out, 3, 0, "where the other was");
   expect(&out, 4, 21, "serialized and back");
   const uint64_t compact = answer(q[0]), handles = answer(q[1]), bytes = answer(q[2]);
   printf("compacted %llu bytes, %llu pointers, serialized %llu\n",
          (unsigned long long)compact, (unsigned long long)handles,
          (unsigned long long)bytes);
   CHECK(compact > 64 && handles == 2 && bytes >= 56 + 16, "properties");

   for (int k = 0; k < 3; k++)
      vkDestroyQueryPool(dev, q[k], NULL);
   input_free(&tri), input_free(&at0), input_free(&at8);
   as_free(&blas), as_free(&a), as_free(&b), as_free(&moved), as_free(&back);
   buf_free(&out), buf_free(&blob), buf_free(&blob2);
}

/* Commands run again after what they read was built anew, larger */
static void
case_again(void)
{
   const VkQueryType type =
      VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR;
   struct buf out = buf_new(256);
   struct as blas = as_new(1 << 20), a = as_new(4 << 20), b = as_new(4 << 20);
   struct input tri = triangles(1, 0);
   VkQueryPool q = queries(type);
   VkCommandBuffer cmd = begin();
   build(cmd, &tri, &blas, NULL);
   run(cmd);

   VkCommandBuffer again = cmd_new(pool, 0);
   copy(again, &a, &b, false);
   ask(again, &b, q, type);
   trace(again, &b, 0, &out, 0);
   end(again);
   for (uint32_t n = 1; n <= 1000; n *= 10) {
      struct input in = instances(n, blas.addr, 0, n);
      cmd = begin();
      build(cmd, &in, &a, NULL);
      run(cmd);
      submit(1, &again);
      expect(&out, 0, n, "copied by the same commands");
      const uint64_t handles = answer(q);
      CHECK(handles == n, "%llu pointers of %u", (unsigned long long)handles, n);
      input_free(&in);
   }
   vkDestroyQueryPool(dev, q, NULL);
   input_free(&tri);
   as_free(&blas), as_free(&a), as_free(&b);
   buf_free(&out);
}

/* Two threads record builds of the two levels at one address */
struct job {
   pthread_t thread;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   const struct input *in;
   const struct as *dst, *copy;
};

static void *
record(void *data)
{
   struct job *j = data;
   j->cmd = cmd_new(j->pool, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
   build(j->cmd, j->in, j->dst, NULL);
   copy(j->cmd, j->dst, j->copy, false);
   end(j->cmd);
   return NULL;
}

static void
case_threads(void)
{
   struct buf out = buf_new(256);
   struct as blas = as_new(1 << 20), shared = as_new(4 << 20);
   struct as low = as_new(4 << 20), high = as_new(4 << 20);
   struct input tri = triangles(1, 0), many = triangles(200, 0);
   struct input top = instances(1, blas.addr, 0, 3);
   struct input over = instances(1, low.addr, 40, 9);
   struct as check = as_new(1 << 20);
   VkCommandBuffer cmd = begin();
   build(cmd, &tri, &blas, NULL);
   run(cmd);
   struct job jobs[2] = {{.in = &many, .dst = &shared, .copy = &low},
                         {.in = &top, .dst = &shared, .copy = &high}};
   for (int k = 0; k < 2; k++) {
      const VkCommandPoolCreateInfo pi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .queueFamilyIndex = family,
      };
      VK(vkCreateCommandPool(dev, &pi, NULL, &jobs[k].pool));
   }
   for (uint32_t i = 0; i < 200; i++) {
      for (int k = 0; k < 2; k++)
         CHECK(!pthread_create(&jobs[k].thread, NULL, record, &jobs[k]), "thread");
      for (int k = 0; k < 2; k++)
         pthread_join(jobs[k].thread, NULL);
      cmd = begin();
      build(cmd, &over, &check, NULL);
      trace(cmd, &high, 0, &out, 0);
      trace(cmd, &check, 44, &out, 1);
      end(cmd);
      submit(3, (VkCommandBuffer[]){jobs[0].cmd, jobs[1].cmd, cmd});
      expect(&out, 0, 3, "the top structure's copy");
      expect(&out, 1, 9, "the bottom structure's copy");
      memset(out.map, 0, 32);
      for (int k = 0; k < 2; k++)
         VK(vkResetCommandPool(dev, jobs[k].pool, 0));
   }
   for (int k = 0; k < 2; k++)
      vkDestroyCommandPool(dev, jobs[k].pool, NULL);
   input_free(&tri), input_free(&many), input_free(&top), input_free(&over);
   as_free(&blas), as_free(&shared), as_free(&low), as_free(&high), as_free(&check);
   buf_free(&out);
}

/* One address used for either level in turn. A structure of the helper's for
 * each would be more than the 65536 a program may have. */
static void
case_alternate(void)
{
   struct buf out = buf_new(256);
   struct as blas = as_new(1 << 20), a = as_new(4 << 20);
   struct input tri = triangles(1, 0), top = instances(1, blas.addr, 0, 3);
   VkCommandBuffer cmd = begin();
   build(cmd, &tri, &blas, NULL);
   run(cmd);
   for (uint32_t i = 0; i < 700; i++) {
      cmd = begin();
      for (uint32_t k = 0; k < 50; k++) {
         build(cmd, &tri, &a, NULL);
         build(cmd, &top, &a, NULL);
      }
      trace(cmd, &a, 0, &out, 0);
      run(cmd);
      expect(&out, 0, 3, "the last of them");
      vkFreeCommandBuffers(dev, pool, 1, &cmd);
   }
   input_free(&tri), input_free(&top);
   as_free(&blas), as_free(&a);
   buf_free(&out);
}

/* maxVertex one too many at the end of a buffer, with others around it */
/* Large enough for memory of its own, which ends where the buffer does */
#define LARGE (8u << 20)

static void
case_max_vertex(void)
{
   struct buf out = buf_new(256), low = buf_new(LARGE), high = {0};
   struct as blas = as_new(1 << 20), tlas = as_new(1 << 20);
   struct buf others[6];
   for (int i = 0; i < 6; i++) {
      others[i] = buf_new(LARGE);
      if (!high.handle || others[i].addr > high.addr)
         high = others[i];
   }
   float *v = (float *)(low.map + LARGE - 36);
   const float t[9] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
   memcpy(v, t, sizeof(t));
   memcpy(low.map, (uint32_t[]){0, 1, 2}, 12);
   struct input top = instances(1, blas.addr, 0, 4);
   const VkAccelerationStructureGeometryKHR g = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = low.addr + LARGE - 36,
         .vertexStride = 12,
         .maxVertex = 3,
         .indexType = VK_INDEX_TYPE_UINT32,
         .indexData.deviceAddress = low.addr,
      },
   };
   const VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .dstAccelerationStructure = blas.handle,
      .geometryCount = 1,
      .pGeometries = &g,
      .scratchData.deviceAddress = (top.scratch.addr + 255) & ~255ull,
   };
   const VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 1};
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
   VkCommandBuffer cmd = begin();
   pCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &ranges);
   barrier(cmd);
   build(cmd, &top, &tlas, NULL);
   trace(cmd, &tlas, 0, &out, 0);
   run(cmd);
   expect(&out, 0, 4, "the triangle at the buffer's end");
   for (int i = 0; i < 6; i++)
      buf_free(&others[i]);
   input_free(&top);
   as_free(&blas), as_free(&tlas);
   buf_free(&out), buf_free(&low);
}

/* The size a program is told is that of what is there, not of the driver's
 * storage, which grows in steps */
static void
case_size(void)
{
   const VkQueryType type = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR;
   struct as blas = as_new(1 << 20), a = as_new(4 << 20), b = as_new(4 << 20);
   struct input tri = triangles(1, 0);
   VkQueryPool qa = queries(type), qb = queries(type);
   VkCommandBuffer cmd = begin();
   build(cmd, &tri, &blas, NULL);
   run(cmd);
   static const uint32_t counts[] = {1000, 1100, 10};
   for (int i = 0; i < 3; i++) {
      struct input in = instances(counts[i], blas.addr, 0, 1);
      VkAccelerationStructureBuildSizesInfoKHR sizes = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
      const VkAccelerationStructureGeometryKHR g = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
         .geometry.instances.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
      const VkAccelerationStructureBuildGeometryInfoKHR info = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
         .flags = ALL_FLAGS,
         .geometryCount = 1,
         .pGeometries = &g};
      pGetAccelerationStructureBuildSizesKHR(
         dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
         &counts[i], &sizes);
      cmd = begin();
      build(cmd, &in, &a, NULL);
      copy(cmd, &a, &b, false);
      ask(cmd, &a, qa, type);
      ask(cmd, &b, qb, type);
      run(cmd);
      const uint64_t built = answer(qa), cloned = answer(qb);
      CHECK(built == sizes.accelerationStructureSize && cloned == built,
            "%u instances: %llu bytes, its clone %llu, expected %llu", counts[i],
            (unsigned long long)built, (unsigned long long)cloned,
            (unsigned long long)sizes.accelerationStructureSize);
      input_free(&in);
   }
   vkDestroyQueryPool(dev, qa, NULL);
   vkDestroyQueryPool(dev, qb, NULL);
   input_free(&tri);
   as_free(&blas), as_free(&a), as_free(&b);
}

static void
setup(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "as_order",
      .pEngineName = plain ? "as_order" : "vkd3d",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   CHECK((r == VK_SUCCESS || r == VK_INCOMPLETE) && count, "no device");
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   uint32_t families = 1;
   VkQueueFamilyProperties qp;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &families, &qp);
   family = 0;

   VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR m1 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
      .rayTracingMaintenance1 = VK_TRUE,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR rq = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &m1,
      .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR as = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &rq,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &as,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
      .features.shaderInt64 = VK_TRUE,
   };
   const float priority = 1;
   const VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const char *exts[] = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                         VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
                         VK_KHR_RAY_QUERY_EXTENSION_NAME,
                         VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME};
   const VkDeviceCreateInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qi,
      .enabledExtensionCount = 4,
      .ppEnabledExtensionNames = exts,
   };
   VK(vkCreateDevice(pdev, &di, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);
#define X(name) p##name = (PFN_vk##name)vkGetDeviceProcAddr(dev, "vk" #name);
   PROCS(X)
#undef X
   const VkCommandPoolCreateInfo pi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VK(vkCreateCommandPool(dev, &pi, NULL, &pool));

   static uint32_t code[16384];
   FILE *f = fopen("as_order.comp.spv", "rb");
   CHECK(f, "as_order.comp.spv is not here");
   const size_t bytes = fread(code, 1, sizeof(code), f);
   fclose(f);
   VkShaderModule module;
   const VkShaderModuleCreateInfo mi = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes,
      .pCode = code,
   };
   VK(vkCreateShaderModule(dev, &mi, NULL, &module));
   const VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 24};
   const VkPipelineLayoutCreateInfo li = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pr,
   };
   VK(vkCreatePipelineLayout(dev, &li, NULL, &layout));
   const VkComputePipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                .pName = "main"},
      .layout = layout,
   };
   VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipeline));
}

int
main(int argc, char **argv)
{
   static const struct { const char *name; void (*run)(void); } cases[] = {
      {"compact-update", case_compact_update}, {"reversed", case_reversed},
      {"again", case_again},                   {"threads", case_threads},
      {"alternate", case_alternate},           {"max-vertex", case_max_vertex},
      {"size", case_size},
   };
   const char *name = argc > 1 ? argv[1] : "";
   setvbuf(stdout, NULL, _IONBF, 0);
   plain = strncmp(name, "plain-", 6) == 0;
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      if (strcmp(cases[i].name, name + (plain ? 6 : 0)))
         continue;
      setup();
      cases[i].run();
      vkDeviceWaitIdle(dev);
      printf("%s PASS\n", name);
      return 0;
   }
   fprintf(stderr, "usage: as_order [plain-]CASE\n");
   return 2;
}
