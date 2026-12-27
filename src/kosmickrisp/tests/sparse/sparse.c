/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Sparse buffers and images against a model of what lies behind each tile:
 * bound, bound again elsewhere, aliased, taken away, in the mip tail, read by
 * every kind of access with its residency code, drawn into. No window.
 *
 * sparse [TEST...]     all without an argument; KK_DRIVER names the driver
 */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static void *symbol(const char *n)
{
   const char *p = getenv("KK_DRIVER");
   HMODULE m = LoadLibraryA(p ? p : "ruxnvk.dll");
   return m ? (void *)GetProcAddress(m, n) : NULL;
}
#else
#include <dlfcn.h>
static void *symbol(const char *n)
{
   const char *p = getenv("KK_DRIVER");
   void *m = p ? dlopen(p, RTLD_NOW | RTLD_LOCAL) : NULL;
   return m ? dlsym(m, n) : NULL;
}
#endif

#include "buffer_comp.h"
#include "feedback_frag.h"
#include "fill_frag.h"
#include "fill_vert.h"
#include "image_float_comp.h"
#include "image_uint_comp.h"

#define TILE 65536u
#define FNS(X) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) \
   X(BindBufferMemory) X(MapMemory) X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) \
   X(GetImageSparseMemoryRequirements) X(GetDeviceImageSparseMemoryRequirements) X(CreateImageView) \
   X(DestroyImageView) X(CreateBufferView) X(DestroyBufferView) X(CreateSampler) X(CreateShaderModule) \
   X(CreateDescriptorSetLayout) X(CreatePipelineLayout) X(CreateComputePipelines) X(CreateGraphicsPipelines) \
   X(CreateDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) \
   X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(ResetCommandPool) X(CmdBindPipeline) \
   X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) X(CmdPipelineBarrier) X(CmdCopyBufferToImage) \
   X(CmdCopyImageToBuffer) X(CmdCopyBuffer) X(CmdFillBuffer) X(CmdBeginRendering) X(CmdEndRendering) X(CmdDraw) \
   X(CmdSetViewport) X(CmdSetScissor) X(GetDeviceQueue) X(QueueSubmit) X(QueueWaitIdle) X(QueueBindSparse) \
   X(CreateSemaphore) X(DeviceWaitIdle) X(DestroyDevice) X(CmdClearColorImage)
#define X(n) static PFN_vk##n n##_;
FNS(X)
#undef X

static VkPhysicalDevice phys;
static VkDevice dev;
static VkQueue queue;
static VkPhysicalDeviceMemoryProperties mem_props;
static PFN_vkGetPhysicalDeviceSparseImageFormatProperties SparseFormat_;
static PFN_vkGetPhysicalDeviceImageFormatProperties ImageFormat_;
static VkSemaphore timeline;
static uint64_t now_at;
static unsigned bad, checks;

#define OK(x)                                                                 \
   do {                                                                       \
      VkResult r_ = (x);                                                      \
      if (r_) {                                                               \
         printf("line %d: %s: %d\n", __LINE__, #x, r_);                       \
         exit(1);                                                             \
      }                                                                       \
   } while (0)
#define CHECK(c, ...)                                                         \
   do {                                                                       \
      checks++;                                                               \
      if (!(c) && bad++ < 20) {                                               \
         printf("  line %d: ", __LINE__);                                     \
         printf(__VA_ARGS__);                                                 \
         puts("");                                                            \
      }                                                                       \
   } while (0)

static uint32_t rnd(void)
{
   static uint32_t s = 7;
   s = s * 1664525u + 1013904223u;
   return s >> 8;
}

/* ---- the small change of Vulkan ---------------------------------------- */

struct buf { VkBuffer b; VkDeviceMemory m; uint32_t *p; };

static uint32_t mem_type(uint32_t bits, bool host)
{
   for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++)
      if (bits >> i & 1 && (!host || mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         return i;
   printf("no memory type in %#x\n", bits);
   exit(1);
}

static VkDeviceMemory memory(uint64_t size, uint32_t bits, bool host)
{
   const VkMemoryAllocateFlagsInfo f = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
   VkDeviceMemory m;
   OK(AllocateMemory_(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &f, size,
                                                   mem_type(bits, host)}, NULL, &m));
   return m;
}

#define BUFFER_USE (VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | \
   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | \
   VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)

static VkBuffer buffer(uint64_t size, VkBufferCreateFlags flags, VkMemoryRequirements *r)
{
   VkBuffer b;
   OK(CreateBuffer_(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .flags = flags,
                                               .size = size, .usage = BUFFER_USE}, NULL, &b));
   GetBufferMemoryRequirements_(dev, b, r);
   return b;
}

static struct buf host_buffer(uint64_t size)
{
   struct buf b;
   VkMemoryRequirements r;
   b.b = buffer(size, 0, &r);
   b.m = memory(r.size, r.memoryTypeBits, true);
   OK(BindBufferMemory_(dev, b.b, b.m, 0));
   OK(MapMemory_(dev, b.m, 0, VK_WHOLE_SIZE, 0, (void **)&b.p));
   return b;
}

static VkCommandPool pool;
static VkCommandBuffer cmd;
static struct buf out, staging;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkDescriptorPool sets;
static VkPipeline p_buffer, p_uint, p_float, p_fill, p_feedback;
static VkSampler nearest, linear;

struct push { uint32_t tiles[2], tile[2], size[2], level, layer, off, write; };

static void begin(void)
{
   OK(ResetCommandPool_(dev, pool, 0));
   OK(BeginCommandBuffer_(cmd, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
}

static void barrier(void)
{
   const VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                              .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
   CmdPipelineBarrier_(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m, 0,
                       NULL, 0, NULL);
}

static void image_to(VkImage i, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to)
{
   const VkImageMemoryBarrier m = {
      VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, .oldLayout = from, .newLayout = to,
      .image = i, .subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
   CmdPipelineBarrier_(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0,
                       NULL, 1, &m);
}

/* Waits for the last binding, and the next binding waits for it. */
static void submit(void)
{
   barrier();
   OK(EndCommandBuffer_(cmd));
   const uint64_t from = now_at, to = ++now_at;
   const VkTimelineSemaphoreSubmitInfo t = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 1, &from, 1, &to};
   const VkPipelineStageFlags all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
   OK(QueueSubmit_(queue, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, &t, 1, &timeline, &all, 1, &cmd, 1,
                                             &timeline}, VK_NULL_HANDLE));
}

static void finish(void)
{
   submit();
   OK(QueueWaitIdle_(queue));
}

static void bind(const VkBindSparseInfo *what)
{
   const uint64_t from = now_at, to = ++now_at;
   const VkTimelineSemaphoreSubmitInfo t = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 1, &from, 1, &to};
   VkBindSparseInfo b = *what;
   b.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
   b.pNext = &t;
   b.waitSemaphoreCount = b.signalSemaphoreCount = 1;
   b.pWaitSemaphores = b.pSignalSemaphores = &timeline;
   OK(QueueBindSparse_(queue, 1, &b, VK_NULL_HANDLE));
}

static void bind_buffer(VkBuffer b, const VkSparseMemoryBind *m, uint32_t n)
{
   bind(&(VkBindSparseInfo){.bufferBindCount = 1, .pBufferBinds = &(VkSparseBufferMemoryBindInfo){b, n, m}});
}

static void bind_opaque(VkImage i, const VkSparseMemoryBind *m, uint32_t n)
{
   bind(&(VkBindSparseInfo){.imageOpaqueBindCount = 1,
                            .pImageOpaqueBinds = &(VkSparseImageOpaqueMemoryBindInfo){i, n, m}});
}

static void bind_image(VkImage i, const VkSparseImageMemoryBind *m, uint32_t n)
{
   bind(&(VkBindSparseInfo){.imageBindCount = 1, .pImageBinds = &(VkSparseImageMemoryBindInfo){i, n, m}});
}

static VkDescriptorSet set(void)
{
   VkDescriptorSet s;
   OK(AllocateDescriptorSets_(dev, &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                                  NULL, sets, 1, &set_layout}, &s));
   const VkDescriptorBufferInfo o = {out.b, 0, VK_WHOLE_SIZE};
   UpdateDescriptorSets_(dev, 1, &(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s, 0, 0, 1,
                                                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &o}, 0, NULL);
   return s;
}

static void dispatch(VkPipeline p, VkDescriptorSet s, const void *push, uint32_t bytes, uint32_t n)
{
   CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
   CmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &s, 0, NULL);
   CmdPushConstants_(cmd, layout, VK_SHADER_STAGE_ALL, 0, bytes, push);
   CmdDispatch_(cmd, (n + 7) / 8, 1, 1);
   barrier();
}

static VkImageView view(VkImage i, VkFormat f, VkImageAspectFlags a, uint32_t level, uint32_t levels)
{
   VkImageView v;
   OK(CreateImageView_(dev, &(VkImageViewCreateInfo){
      VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i, .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY, .format = f,
      .subresourceRange = {a, level, levels, 0, VK_REMAINING_ARRAY_LAYERS}}, NULL, &v));
   return v;
}

static void write_image(VkDescriptorSet s, uint32_t binding, VkImageView v, VkSampler smp)
{
   const VkDescriptorImageInfo i = {smp, v, VK_IMAGE_LAYOUT_GENERAL};
   UpdateDescriptorSets_(dev, 1, &(VkWriteDescriptorSet){
      VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s, binding, 0, 1,
      smp ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &i}, 0, NULL);
}

/* ---- buffers ------------------------------------------------------------ */

#define BT 40u
#define HT 64u

static void test_buffer(void)
{
   VkMemoryRequirements r, pr;
   const VkBufferCreateFlags sparse = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                                      VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   VkBuffer b = buffer(BT * TILE, sparse, &r), placed = buffer(HT * TILE, 0, &pr);
   CHECK(r.alignment == TILE && r.size == BT * TILE, "alignment %llu size %llu", (unsigned long long)r.alignment,
         (unsigned long long)r.size);
   VkDeviceMemory heap = memory(HT * TILE, r.memoryTypeBits & pr.memoryTypeBits, false);
   OK(BindBufferMemory_(dev, placed, heap, 0));
   const uint32_t shifts[3] = {0, 3, 16384 + 64}; /* words before a view */
   VkBufferView views[3];
   VkDescriptorSet sets_of[3];
   for (uint32_t i = 0; i < 3; i++) {
      VkBufferView *v = &views[i];
      VkDescriptorSet s = sets_of[i] = set();
      OK(CreateBufferView_(dev, &(VkBufferViewCreateInfo){
         VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = b, .format = VK_FORMAT_R32_UINT,
         .offset = shifts[i] * 4, .range = VK_WHOLE_SIZE}, NULL, v));
      const VkDescriptorBufferInfo bi = {b, 0, VK_WHOLE_SIZE};
      UpdateDescriptorSets_(dev, 3, (VkWriteDescriptorSet[]){
         {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi},
         {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, NULL, NULL, v},
         {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, NULL, NULL, v}},
         0, NULL);
   }

   int behind[BT];
   uint32_t content[HT];
   memset(behind, -1, sizeof(behind));
   begin();
   for (uint32_t i = 0; i < HT; i++)
      CmdFillBuffer_(cmd, placed, i * TILE, TILE, content[i] = 100 + i);
   submit();
   OK(QueueWaitIdle_(queue));
   for (uint32_t round = 0; round < 60; round++) {
      VkSparseMemoryBind m[5];
      const uint32_t n = 1 + rnd() % 5;
      for (uint32_t i = 0; i < n; i++) {
         const uint32_t at = rnd() % BT, count = 1 + rnd() % (BT - at), from = rnd() % (HT - count + 1);
         const bool gone = rnd() % 3 == 0;
         m[i] = (VkSparseMemoryBind){at * TILE, count * TILE, gone ? VK_NULL_HANDLE : heap, gone ? 0 : from * TILE, 0};
         for (uint32_t k = 0; k < count; k++)
            behind[at + k] = gone ? -1 : (int)(from + k);
      }
      bind_buffer(b, m, n);
      begin();
      const uint32_t word = rnd() % 16384;
      const uint32_t kind = round % 4; /* 0 only reads, 1..3 a write first */
      const uint32_t shift = shifts[round % 3];
      VkDescriptorSet s = sets_of[round % 3];
      if (kind) {
         dispatch(p_buffer, s, (uint32_t[]){BT, word, kind, shift}, 16, BT);
         CmdFillBuffer_(cmd, out.b, 0, VK_WHOLE_SIZE, 0xeeeeeeee);
         barrier();
      }
      dispatch(p_buffer, s, (uint32_t[]){BT, word, 0, shift}, 16, BT);
      for (uint32_t i = 0; i < HT; i++)
         CmdCopyBuffer_(cmd, placed, out.b, 1, &(VkBufferCopy){i * TILE + word * 4, 65536 + i * 4, 4});
      finish();
      uint32_t hits[HT] = {0}, seen[HT];
      memcpy(seen, out.p + 16384, sizeof(seen));
      for (uint32_t i = 0; i < BT; i++) {
         if (behind[i] >= 0 && i * 16384 + word >= shift)
            hits[behind[i]]++;
         const uint32_t *o = out.p + i * 4, want = behind[i] < 0 ? 0 : seen[behind[i]];
         if (i * 16384 + word < shift)
            continue;
         CHECK(o[0] == want && o[1] == want && o[2] == want && o[3] == (behind[i] < 0 ? 4u : 7u),
               "round %u kind %u tile %u (behind %d): storage %u texel %u image %u codes %u, wanted %u", round, kind, i,
               behind[i], o[0], o[1], o[2], o[3], want);
      }
      /* what the placed buffer sees: the sparse one's writes, one of them if two tiles have it */
      for (uint32_t i = 0; i < HT; i++) {
         if (!kind || !hits[i]) {
            CHECK(seen[i] == content[i], "round %u: heap tile %u: %u, not %u", round, i, seen[i], content[i]);
         } else if (kind == 3) {
            /* through two places of one tile without a barrier, some may be lost */
            CHECK(seen[i] > content[i] && seen[i] <= content[i] + hits[i],
                  "round %u: heap tile %u: %u after %u additions to %u", round, i, seen[i], hits[i], content[i]);
         } else {
            bool one = false;
            for (uint32_t k = 0; k < BT; k++)
               one |= behind[k] == (int)i && seen[i] == kind * 1000 + k;
            CHECK(one, "round %u: heap tile %u: %u is no write of this round", round, i, seen[i]);
         }
      }
      begin(); /* whole tiles of one value again */
      for (uint32_t i = 0; i < HT; i++)
         CmdFillBuffer_(cmd, placed, i * TILE, TILE, content[i] = round * 1000 + 100 + i);
      submit();
      OK(QueueWaitIdle_(queue));
   }
   for (uint32_t i = 0; i < 3; i++)
      DestroyBufferView_(dev, views[i], NULL);
   DestroyBuffer_(dev, b, NULL);
   DestroyBuffer_(dev, placed, NULL);
   FreeMemory_(dev, heap, NULL);
}

/* ---- images ------------------------------------------------------------- */

struct img {
   VkImage i;
   VkFormat f;
   VkImageAspectFlags aspect;
   uint32_t w, h, levels, layers;
   VkMemoryRequirements r;
   VkSparseImageMemoryRequirements s;
};

static struct img image(VkFormat f, uint32_t w, uint32_t h, uint32_t levels, uint32_t layers, VkImageUsageFlags use)
{
   struct img m = {.f = f, .w = w, .h = h, .levels = levels, .layers = layers};
   const VkImageCreateInfo ci = {
      VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
               VK_IMAGE_CREATE_SPARSE_ALIASED_BIT,
      .imageType = VK_IMAGE_TYPE_2D, .format = f, .extent = {w, h, 1}, .mipLevels = levels, .arrayLayers = layers,
      .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = use | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
   VkImageFormatProperties fp;
   VkResult can = ImageFormat_(phys, f, VK_IMAGE_TYPE_2D, ci.tiling, ci.usage, ci.flags, &fp);
   CHECK(!can, "format %u: no sparse image: %d", f, can);
   OK(CreateImage_(dev, &ci, NULL, &m.i));
   GetImageMemoryRequirements_(dev, m.i, &m.r);
   uint32_t n = 1;
   GetImageSparseMemoryRequirements_(dev, m.i, &n, &m.s);
   CHECK(n == 1, "%u sparse requirements", n);
   m.aspect = m.s.formatProperties.aspectMask;
   VkSparseImageMemoryRequirements2 q = {VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2};
   n = 1;
   GetDeviceImageSparseMemoryRequirements_(dev, &(VkDeviceImageMemoryRequirements){
      VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = &ci}, &n, &q);
   CHECK(n == 1 && !memcmp(&q.memoryRequirements, &m.s, sizeof(m.s)), "format %u: the device says otherwise", f);
   return m;
}

static uint32_t minify(uint32_t v, uint32_t l) { return v >> l ? v >> l : 1; }

static void test_shapes(void)
{
   static const struct { VkFormat f; uint32_t w, h; } want[] = {
      {VK_FORMAT_R8_UNORM, 256, 256}, {VK_FORMAT_R8G8_UNORM, 256, 128}, {VK_FORMAT_R16_SFLOAT, 256, 128},
      {VK_FORMAT_R8G8B8A8_UNORM, 128, 128}, {VK_FORMAT_R8G8B8A8_SRGB, 128, 128}, {VK_FORMAT_R32_UINT, 128, 128},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 128, 128}, {VK_FORMAT_B10G11R11_UFLOAT_PACK32, 128, 128},
      {VK_FORMAT_R16G16B16A16_SFLOAT, 128, 64}, {VK_FORMAT_R32G32_UINT, 128, 64},
      {VK_FORMAT_R32G32B32A32_SFLOAT, 64, 64}, {VK_FORMAT_D16_UNORM, 256, 128}, {VK_FORMAT_D32_SFLOAT, 128, 128},
      {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 512, 256}, {VK_FORMAT_BC4_UNORM_BLOCK, 512, 256},
      {VK_FORMAT_BC2_UNORM_BLOCK, 256, 256}, {VK_FORMAT_BC3_SRGB_BLOCK, 256, 256}, {VK_FORMAT_BC5_SNORM_BLOCK, 256, 256},
      {VK_FORMAT_BC6H_UFLOAT_BLOCK, 256, 256}, {VK_FORMAT_BC7_UNORM_BLOCK, 256, 256}};
   static const uint32_t sizes[][2] = {{512, 512}, {1024, 256}, {192, 128}, {300, 700}, {64, 1024}, {2048, 2048}, {4, 4}};
   for (uint32_t i = 0; i < sizeof(want) / sizeof(want[0]); i++) {
      const bool depth = want[i].f == VK_FORMAT_D16_UNORM || want[i].f == VK_FORMAT_D32_SFLOAT;
      const VkImageUsageFlags use = VK_IMAGE_USAGE_SAMPLED_BIT |
                                    (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0);
      VkSparseImageFormatProperties p;
      uint32_t n = 1;
      SparseFormat_(phys, want[i].f, VK_IMAGE_TYPE_2D, 1, use, VK_IMAGE_TILING_OPTIMAL, &n, &p);
      CHECK(n == 1 && p.imageGranularity.width == want[i].w && p.imageGranularity.height == want[i].h &&
            p.imageGranularity.depth == 1 && !p.flags, "format %u: %u, %ux%u flags %#x", want[i].f, n,
            p.imageGranularity.width, p.imageGranularity.height, p.flags);
      for (uint32_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++)
         for (uint32_t layers = 1; layers < 4; layers += 2) {
            uint32_t levels = 1, big = sizes[k][0] > sizes[k][1] ? sizes[k][0] : sizes[k][1];
            while (big >>= 1)
               levels++;
            struct img m = image(want[i].f, sizes[k][0], sizes[k][1], levels, layers, use);
            uint64_t tiles = 0;
            for (uint32_t l = 0; l < levels; l++) {
               const uint32_t w = minify(m.w, l), h = minify(m.h, l);
               if (l < m.s.imageMipTailFirstLod)
                  tiles += (uint64_t)((w + want[i].w - 1) / want[i].w) * ((h + want[i].h - 1) / want[i].h);
               else
                  CHECK(w < want[i].w || h < want[i].h, "format %u %ux%u: level %u fills a tile, in the tail",
                        want[i].f, m.w, m.h, l);
            }
            const bool tail = m.s.imageMipTailFirstLod < levels;
            CHECK(tail == !!m.s.imageMipTailSize && m.s.imageMipTailSize % TILE == 0, "tail of %llu bytes",
                  (unsigned long long)m.s.imageMipTailSize);
            tiles += m.s.imageMipTailSize / TILE;
            CHECK(m.r.size == tiles * layers * TILE && m.r.alignment == TILE, "format %u %ux%u: %llu bytes, %llu tiles",
                  want[i].f, m.w, m.h, (unsigned long long)m.r.size, (unsigned long long)tiles * layers);
            DestroyImage_(dev, m.i, NULL);
         }
   }
   VkImageFormatProperties fp;
   CHECK(ImageFormat_(phys, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                      VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_SPARSE_BINDING_BIT, &fp) != 0, "sparse stencil");
   CHECK(ImageFormat_(phys, VK_FORMAT_R8_UNORM, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_OPTIMAL,
                      VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_SPARSE_BINDING_BIT, &fp) != 0, "sparse 3D");
}

#define IT 96u /* tiles of the images' heap */
#define UNKNOWN 0xffffu

/* An image with random tiles of a heap, filled tile by tile through the binding itself. */
static void test_image(VkFormat f, bool integer)
{
   struct img m = image(f, 700, 512, 10, 2, VK_IMAGE_USAGE_SAMPLED_BIT | (integer ? VK_IMAGE_USAGE_STORAGE_BIT : 0));
   const uint32_t tw = m.s.formatProperties.imageGranularity.width, th = m.s.formatProperties.imageGranularity.height;
   const uint32_t first = m.s.imageMipTailFirstLod;
   VkDeviceMemory heap = memory(IT * TILE, m.r.memoryTypeBits, false);
   VkImageView all = view(m.i, f, m.aspect, 0, m.levels), one[10];
   VkDescriptorSet s[10];
   for (uint32_t l = 0; l < m.levels; l++) {
      s[l] = set();
      one[l] = view(m.i, f, m.aspect, l, 1);
      write_image(s[l], 4, all, integer ? nearest : linear);
      if (integer)
         write_image(s[l], 5, one[l], VK_NULL_HANDLE);
   }
   int behind[2][10][32];
   uint32_t content[IT];
   memset(behind, -1, sizeof(behind));
   for (uint32_t i = 0; i < IT; i++)
      content[i] = 0;
   begin();
   image_to(m.i, m.aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   finish();
   for (uint32_t round = 0; round < 24; round++) {
      VkSparseImageMemoryBind b[6];
      uint32_t n = 0;
      bool tail_bound = round >= 4 && round % 6 != 5;
      for (uint32_t k = 0; k < 6; k++) {
         const uint32_t l = rnd() % first, layer = rnd() % 2, w = minify(m.w, l), h = minify(m.h, l);
         const uint32_t tx = (w + tw - 1) / tw, ty = (h + th - 1) / th, x = rnd() % tx, y = rnd() % ty;
         const uint32_t nx = 1 + rnd() % (tx - x), ny = 1 + rnd() % (ty - y), from = rnd() % (IT - 4 - nx * ny);
         const bool gone = rnd() % 3 == 0;
         b[n++] = (VkSparseImageMemoryBind){
            {m.aspect, l, layer}, {(int)(x * tw), (int)(y * th), 0},
            {(x + nx) * tw > w ? w - x * tw : nx * tw, (y + ny) * th > h ? h - y * th : ny * th, 1},
            gone ? VK_NULL_HANDLE : heap, gone ? 0 : from * TILE, 0};
         for (uint32_t j = 0; j < nx * ny; j++)
            behind[layer][l][(y + j / nx) * tx + x + j % nx] = gone ? -1 : (int)(from + j);
      }
      bind_image(m.i, b, n);
      VkSparseMemoryBind t[2];
      for (uint32_t layer = 0; layer < 2; layer++)
         t[layer] = (VkSparseMemoryBind){m.s.imageMipTailOffset + layer * m.s.imageMipTailStride, m.s.imageMipTailSize,
                                         tail_bound ? heap : VK_NULL_HANDLE, tail_bound ? (IT - 2 + layer) * TILE : 0, 0};
      if (m.s.imageMipTailSize == TILE)
         bind_opaque(m.i, t, 2);
      /* one value a tile, written through the image: a tile with two places has the last */
      begin();
      for (uint32_t layer = 0; layer < 2; layer++)
         for (uint32_t l = 0; l < m.levels; l++) {
            const uint32_t w = minify(m.w, l), h = minify(m.h, l), tx = (w + tw - 1) / tw, ty = (h + th - 1) / th;
            for (uint32_t i = 0; i < (l < first ? tx * ty : 1); i++) {
               if (rnd() % 2 && l < first)
                  continue;
               const uint32_t v = 1 + rnd() % 200, x = i % tx * tw, y = i / tx * th;
               const VkBufferImageCopy c = {
                  v * TILE, l < first ? tw : 0, 0, {m.aspect, l, layer, 1}, {(int)x, (int)y, 0},
                  {w - x < tw ? w - x : tw, h - y < th ? h - y : th, 1}};
               CmdCopyBufferToImage_(cmd, staging.b, m.i, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
               barrier();
               /* a tile over the level's edge is only written in part: elsewhere it is no one value */
               const bool whole = w - x >= tw && h - y >= th;
               if (l < first && behind[layer][l][i] >= 0)
                  content[behind[layer][l][i]] = whole || integer ? v : UNKNOWN;
               if (l == first && tail_bound)
                  content[IT - 2 + layer] = v;
            }
         }
      uint32_t at = 0, where[2][10];
      for (uint32_t layer = 0; layer < 2; layer++)
         for (uint32_t l = 0; l <= first && l < m.levels; l++) {
            const uint32_t w = minify(m.w, l), h = minify(m.h, l), tx = (w + tw - 1) / tw, ty = (h + th - 1) / th;
            const struct push p = {{tx, ty}, {tw, th}, {w, h}, l, layer, 3, 0};
            CmdFillBuffer_(cmd, out.b, 0, 4096, 0xeeeeeeee);
            barrier();
            dispatch(integer ? p_uint : p_float, s[l], &p, sizeof(p), tx * ty);
            CmdCopyBuffer_(cmd, out.b, out.b, 1, &(VkBufferCopy){0, 65536 + at * 16, tx * ty * 16});
            barrier();
            where[layer][l] = at;
            at += tx * ty;
         }
      finish();
      for (uint32_t layer = 0; layer < 2; layer++)
         for (uint32_t l = 0; l <= first && l < m.levels; l++) {
            const uint32_t w = minify(m.w, l), h = minify(m.h, l), tx = (w + tw - 1) / tw, ty = (h + th - 1) / th;
            for (uint32_t i = 0; i < tx * ty; i++) {
               const uint32_t *o = out.p + 16384 + (where[layer][l] + i) * 4;
               const int k = l < first ? behind[layer][l][i] : tail_bound ? (int)(IT - 2 + layer) : -1;
               const uint32_t v = k < 0 ? 0 : content[k];
               if (l == first && m.s.imageMipTailSize != TILE)
                  continue;
               if (integer) {
                  const uint32_t want = v * 0x01010101u;
                  CHECK(o[0] == want && o[1] == want && o[2] == want && o[3] == (k < 0 ? 0u : 7u),
                        "round %u layer %u level %u tile %u (behind %d): fetch %#x load %#x gather %#x resident %u, "
                        "wanted %#x", round, layer, l, i, k, o[0], o[1], o[2], o[3], want);
               } else {
                  if (v == UNKNOWN)
                     continue;
                  const bool last = i % tx == tx - 1 || (i % tx + 1) * tw >= w;
                  const int kr = last || l == first ? k : behind[layer][l][i + 1];
                  const uint32_t r = kr < 0 ? 0 : content[kr], mix = r == UNKNOWN ? o[1] : (v + r + 1) / 2;
                  const uint32_t resident = (k < 0 ? 0u : 5u) | (k < 0 || kr < 0 ? 0u : 2u);
                  CHECK(o[0] == v && (o[2] >> 8) == v && (o[2] & 255) == v && o[3] == resident &&
                        abs((int)o[1] - (int)mix) <= 1,
                        "round %u layer %u level %u tile %u (behind %d, right %d): %u edge %u w %u grad %u resident %u, "
                        "wanted %u edge %u resident %u", round, layer, l, i, k, kr, o[0], o[1], o[2] & 255, o[2] >> 8,
                        o[3], v, mix, resident);
               }
            }
         }
   }
   OK(DeviceWaitIdle_(dev));
   for (uint32_t l = 0; l < m.levels; l++)
      DestroyImageView_(dev, one[l], NULL);
   DestroyImageView_(dev, all, NULL);
   FreeMemory_(dev, heap, NULL); /* while it is still bound */
   DestroyImage_(dev, m.i, NULL);
}

static void test_uint(void) { test_image(VK_FORMAT_R32_UINT, true); }
static void test_filter(void) { test_image(VK_FORMAT_R8G8B8A8_UNORM, false); }

/* Two images on the same tiles, mirrored; one is drawn into, only partly bound; writes and atomics in holes. */
static void test_draw(void)
{
   const VkImageUsageFlags use = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   struct img a = image(VK_FORMAT_R32_UINT, 512, 512, 1, 1, use | VK_IMAGE_USAGE_STORAGE_BIT);
   struct img c = image(VK_FORMAT_R32_UINT, 512, 512, 1, 1, use | VK_IMAGE_USAGE_STORAGE_BIT);
   VkDeviceMemory heap = memory(16 * TILE, a.r.memoryTypeBits, false);
   VkImageView va = view(a.i, a.f, a.aspect, 0, 1), vc = view(c.i, c.f, c.aspect, 0, 1);
   struct img d = image(VK_FORMAT_R32_UINT, 512, 512, 1, 1, use);
   VkDeviceMemory own = memory(16 * TILE, d.r.memoryTypeBits, false);
   VkImageView vd = view(d.i, d.f, d.aspect, 0, 1);
   bind_image(d.i, &(VkSparseImageMemoryBind){{d.aspect, 0, 0}, {0, 0, 0}, {512, 512, 1}, own, 0, 0}, 1);
   VkDescriptorSet sa = set(), sc = set();
   write_image(sa, 4, va, nearest);
   write_image(sa, 5, va, VK_NULL_HANDLE);
   write_image(sc, 4, vc, nearest);
   write_image(sc, 5, vc, VK_NULL_HANDLE);
   /* a: all but tiles 5, 6 and 15; c: the heap backwards */
   VkSparseImageMemoryBind b[17];
   b[0] = (VkSparseImageMemoryBind){{a.aspect, 0, 0}, {0, 0, 0}, {512, 512, 1}, heap, 0, 0};
   b[1] = (VkSparseImageMemoryBind){{a.aspect, 0, 0}, {128, 128, 0}, {256, 128, 1}, VK_NULL_HANDLE, 0, 0};
   b[2] = (VkSparseImageMemoryBind){{a.aspect, 0, 0}, {384, 384, 0}, {128, 128, 1}, VK_NULL_HANDLE, 0, 0};
   bind_image(a.i, b, 3);
   for (int i = 0; i < 16; i++)
      b[i] = (VkSparseImageMemoryBind){{c.aspect, 0, 0}, {i % 4 * 128, i / 4 * 128, 0}, {128, 128, 1}, heap,
                                       (uint64_t)(15 - i) * TILE, 0};
   bind_image(c.i, b, 16);
   const struct push p = {{4, 4}, {128, 128}, {512, 512}, 0, 0, 64, 0};
   struct push w = p;
   begin();
   image_to(a.i, a.aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   image_to(c.i, c.aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   CmdClearColorImage_(cmd, c.i, VK_IMAGE_LAYOUT_GENERAL, &(VkClearColorValue){.uint32 = {11, 11, 11, 11}}, 1,
                       &(VkImageSubresourceRange){c.aspect, 0, 1, 0, 1});
   barrier();
   const VkRenderingAttachmentInfo at = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = va,
                                         .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                                         .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
   CmdBeginRendering_(cmd, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {512, 512}},
                                              .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &at});
   CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_fill);
   CmdPushConstants_(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(p), &p);
   CmdSetViewport_(cmd, 0, 1, &(VkViewport){0, 0, 512, 512, 0, 1});
   CmdSetScissor_(cmd, 0, 1, &(VkRect2D){{0, 0}, {512, 256}});
   CmdDraw_(cmd, 3, 1, 0, 0);
   CmdEndRendering_(cmd);
   barrier();
   dispatch(p_uint, sa, &p, sizeof(p), 16);
   CmdCopyBuffer_(cmd, out.b, out.b, 1, &(VkBufferCopy){0, 65536, 256});
   dispatch(p_uint, sc, &p, sizeof(p), 16);
   CmdCopyBuffer_(cmd, out.b, out.b, 1, &(VkBufferCopy){0, 65792, 256});
   w.write = 1;
   dispatch(p_uint, sa, &w, sizeof(w), 16);
   w.write = 2;
   dispatch(p_uint, sa, &w, sizeof(w), 16);
   dispatch(p_uint, sa, &p, sizeof(p), 16);
   CmdCopyBuffer_(cmd, out.b, out.b, 1, &(VkBufferCopy){0, 66048, 256});
   CmdCopyImageToBuffer_(cmd, a.i, VK_IMAGE_LAYOUT_GENERAL, staging.b, 1,
                         &(VkBufferImageCopy){0, 0, 0, {a.aspect, 0, 0, 1}, {0, 0, 0}, {512, 512, 1}});
   VkRenderingAttachmentInfo to = at;
   to.imageView = vd;
   image_to(d.i, d.aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   CmdBeginRendering_(cmd, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {512, 512}},
                                              .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &to});
   CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_feedback);
   CmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &sa, 0, NULL);
   CmdPushConstants_(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(p), &p);
   CmdSetViewport_(cmd, 0, 1, &(VkViewport){0, 0, 512, 512, 0, 1});
   CmdSetScissor_(cmd, 0, 1, &(VkRect2D){{0, 0}, {512, 512}});
   CmdDraw_(cmd, 3, 1, 0, 0);
   CmdEndRendering_(cmd);
   barrier();
   CmdCopyImageToBuffer_(cmd, d.i, VK_IMAGE_LAYOUT_GENERAL, staging.b, 1,
                         &(VkBufferImageCopy){1 << 20, 0, 0, {d.aspect, 0, 0, 1}, {0, 0, 0}, {512, 512, 1}});
   finish();
   for (uint32_t i = 0; i < 16; i++) {
      const bool hole = i == 5 || i == 6 || i == 15, drawn = i < 8;
      const uint32_t *x = out.p + 16384 + i * 4, *y = out.p + 16448 + i * 4, *z = out.p + 16512 + i * 4;
      const uint32_t from = 15 - i;
      const bool from_hole = from == 5 || from == 6 || from == 15;
      const uint32_t want = hole ? 0 : drawn ? 5000 + i : 11;
      CHECK(x[0] == want && x[1] == want && x[3] == (hole ? 0u : 7u), "drawn tile %u: %u %u resident %u, wanted %u", i,
            x[0], x[1], x[3], want);
      const uint32_t other = from < 8 && !from_hole ? 5000 + from : 11;
      CHECK(y[0] == other && y[3] == 7, "tile %u of the other image: %u resident %u, wanted %u", i, y[0], y[3], other);
      const uint32_t after = hole ? 0 : 3001 + i;
      CHECK(z[0] == after && z[1] == after, "written tile %u: %u %u, wanted %u", i, z[0], z[1], after);
      const uint32_t px = staging.p[(i / 4 * 128 + 64) * 512 + i % 4 * 128 + 64], py = staging.p[(i / 4 * 128 + 9) * 512 + i % 4 * 128 + 9];
      const uint32_t q = staging.p[(1 << 18) + (i / 4 * 128 + 9) * 512 + i % 4 * 128 + 9];
      CHECK(q == (want << 8 | (hole ? 4 : 7)), "fragment read of tile %u: %u codes %u, wanted %u", i, q >> 8, q & 7, want);
      CHECK(px == after && py == want, "copied tile %u: %u and %u, wanted %u and %u", i, px, py, after, want);
   }
   DestroyImageView_(dev, va, NULL);
   DestroyImageView_(dev, vc, NULL);
   DestroyImageView_(dev, vd, NULL);
   DestroyImage_(dev, d.i, NULL);
   FreeMemory_(dev, own, NULL);
   DestroyImage_(dev, a.i, NULL);
   DestroyImage_(dev, c.i, NULL);
   FreeMemory_(dev, heap, NULL);
}

/* ---- start -------------------------------------------------------------- */

static VkShaderModule module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   OK(CreateShaderModule_(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size,
                                                           .pCode = code}, NULL, &m));
   return m;
}

static VkPipeline compute(const uint32_t *code, size_t size)
{
   VkPipeline p;
   OK(CreateComputePipelines_(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = layout,
      .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module(code, size), .pName = "main"}}, NULL, &p));
   return p;
}

static void start(void)
{
   PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)symbol("vk_icdGetInstanceProcAddr");
   if (!gipa) {
      puts("KK_DRIVER names no driver");
      exit(1);
   }
   VkInstance in = NULL;
   PFN_vkCreateInstance CreateInstance = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
   const VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
   OK(CreateInstance(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app}, NULL, &in));
#define I(n) PFN_vk##n n = (PFN_vk##n)gipa(in, "vk" #n)
   I(EnumeratePhysicalDevices); I(GetPhysicalDeviceFeatures2); I(CreateDevice); I(GetDeviceProcAddr);
   I(GetPhysicalDeviceMemoryProperties); I(GetPhysicalDeviceProperties);
   SparseFormat_ = (PFN_vkGetPhysicalDeviceSparseImageFormatProperties)gipa(in, "vkGetPhysicalDeviceSparseImageFormatProperties");
   ImageFormat_ = (PFN_vkGetPhysicalDeviceImageFormatProperties)gipa(in, "vkGetPhysicalDeviceImageFormatProperties");
   uint32_t n = 1;
   EnumeratePhysicalDevices(in, &n, &phys);
   if (!n) {
      puts("no device");
      exit(1);
   }
   /* the shaders differ with it, and every D3D12 program has it on */
   VkPhysicalDeviceRobustness2FeaturesEXT rb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
   const bool robust = !getenv("SPARSE_NOT_ROBUST");
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, robust ? &rb : NULL};
   VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
   VkPhysicalDeviceFeatures2 f = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
   GetPhysicalDeviceFeatures2(phys, &f);
   VkPhysicalDeviceProperties p;
   GetPhysicalDeviceProperties(phys, &p);
   printf("%s: sparse binding %d, buffer %d, 2D %d, aliased %d, residency codes %d, minimum level %d; standard 2D %d, strict %d\n",
          p.deviceName, f.features.sparseBinding, f.features.sparseResidencyBuffer, f.features.sparseResidencyImage2D,
          f.features.sparseResidencyAliased, f.features.shaderResourceResidency, f.features.shaderResourceMinLod,
          p.sparseProperties.residencyStandard2DBlockShape, p.sparseProperties.residencyNonResidentStrict);
   if (!f.features.sparseResidencyImage2D || !f.features.shaderResourceResidency) {
      puts("SKIP");
      exit(77);
   }
   GetPhysicalDeviceMemoryProperties(phys, &mem_props);
   const float one = 1;
   OK(CreateDevice(phys, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f, .queueCreateInfoCount = 1,
      .enabledExtensionCount = robust, .ppEnabledExtensionNames = &(const char *){"VK_EXT_robustness2"},
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
                                                      .pQueuePriorities = &one}}, NULL, &dev));
#define X(n) n##_ = (PFN_vk##n)GetDeviceProcAddr(dev, "vk" #n);
   FNS(X)
#undef X
   GetDeviceQueue_(dev, 0, 0, &queue);
   const VkSemaphoreTypeCreateInfo ty = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
   OK(CreateSemaphore_(dev, &(VkSemaphoreCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ty}, NULL, &timeline));
   OK(CreateCommandPool_(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));
   OK(AllocateCommandBuffers_(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL,
                                                                  pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1}, &cmd));
   out = host_buffer(1u << 20);
   staging = host_buffer(256 * TILE); /* tile v is of bytes v */
   for (uint32_t v = 0; v < 256; v++)
      memset((char *)staging.p + v * TILE, (int)v, TILE);

   VkDescriptorSetLayoutBinding b[6];
   static const VkDescriptorType types[6] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
   VkDescriptorPoolSize ps[6];
   for (uint32_t i = 0; i < 6; i++) {
      b[i] = (VkDescriptorSetLayoutBinding){i, types[i], 1, VK_SHADER_STAGE_ALL};
      ps[i] = (VkDescriptorPoolSize){types[i], 64};
   }
   OK(CreateDescriptorSetLayout_(dev, &(VkDescriptorSetLayoutCreateInfo){
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = b}, NULL, &set_layout));
   OK(CreatePipelineLayout_(dev, &(VkPipelineLayoutCreateInfo){
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_ALL, 0, 64}}, NULL, &layout));
   OK(CreateDescriptorPool_(dev, &(VkDescriptorPoolCreateInfo){
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 64, .poolSizeCount = 6, .pPoolSizes = ps}, NULL, &sets));
   VkSamplerCreateInfo sc = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                             .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                             .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = VK_LOD_CLAMP_NONE};
   OK(CreateSampler_(dev, &sc, NULL, &nearest));
   sc.magFilter = sc.minFilter = VK_FILTER_LINEAR;
   OK(CreateSampler_(dev, &sc, NULL, &linear));
   p_buffer = compute(buffer_comp, sizeof(buffer_comp));
   p_uint = compute(image_uint_comp, sizeof(image_uint_comp));
   p_float = compute(image_float_comp, sizeof(image_float_comp));

   const VkFormat cf = VK_FORMAT_R32_UINT;
   const VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1,
                                             .pColorAttachmentFormats = &cf};
   const VkDynamicState ds[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 15};
   VkPipelineShaderStageCreateInfo stages[2] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = module(fill_vert, sizeof(fill_vert)), .pName = "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = module(fill_frag, sizeof(fill_frag)), .pName = "main"}};
   for (VkPipeline *p = &p_fill; p; p = p == &p_fill ? &p_feedback : NULL) {
      if (p == &p_feedback)
         stages[1].module = module(feedback_frag, sizeof(feedback_frag));
   OK(CreateGraphicsPipelines_(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri, .stageCount = 2, .pStages = stages, .layout = layout,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                                                             .viewportCount = 1, .scissorCount = 1},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &blend},
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                                           .dynamicStateCount = 2, .pDynamicStates = ds}}, NULL, p));
   }
}

int main(int argc, char **argv)
{
   static const struct { const char *name; void (*run)(void); } tests[] = {
      {"shapes", test_shapes}, {"buffer", test_buffer}, {"uint", test_uint}, {"filter", test_filter}, {"draw", test_draw}};
   unsigned failed = 0;
   setvbuf(stdout, NULL, _IONBF, 0);
   start();
   for (uint32_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
      bool run = argc < 2;
      for (int k = 1; k < argc; k++)
         run |= !strcmp(argv[k], tests[i].name);
      if (!run)
         continue;
      bad = checks = 0;
      tests[i].run();
      printf("%-7s %s: %u of %u checks failed\n", tests[i].name, bad ? "FAIL" : "PASS", bad, checks);
      failed += bad != 0;
   }
   OK(DeviceWaitIdle_(dev));
   return failed != 0;
}
