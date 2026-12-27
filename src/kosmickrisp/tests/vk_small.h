/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * What the driver's own small tests share: one device of the driver that
 * KK_DRIVER names, one queue, one command buffer, checks. No loader, no window.
 */
#ifndef VK_SMALL_H
#define VK_SMALL_H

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

#define FNS(X) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) \
   X(BindBufferMemory) X(BindImageMemory) X(MapMemory) X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) \
   X(GetImageSparseMemoryRequirements) X(GetDeviceImageSparseMemoryRequirements) X(CreateImageView) \
   X(DestroyImageView) X(CreateBufferView) X(DestroyBufferView) X(CreateSampler) X(CreateShaderModule) \
   X(CreateDescriptorSetLayout) X(CreatePipelineLayout) X(CreateComputePipelines) X(CreateGraphicsPipelines) \
   X(CreateDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) \
   X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(ResetCommandPool) X(CmdBindPipeline) \
   X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) X(CmdPipelineBarrier) X(CmdCopyBufferToImage) \
   X(CmdCopyImageToBuffer) X(CmdCopyBuffer) X(CmdFillBuffer) X(CmdBeginRendering) X(CmdEndRendering) X(CmdDraw) \
   X(CmdSetViewport) X(CmdSetScissor) X(CmdSetDepthTestEnable) X(CmdSetPolygonModeEXT) \
   X(CmdSetDepthClipNegativeOneToOneEXT) X(GetDeviceQueue) X(QueueSubmit) X(QueueWaitIdle) X(QueueBindSparse) \
   X(CreateSemaphore) X(DeviceWaitIdle) X(DestroyDevice) X(CmdClearColorImage)
#define X(n) static PFN_vk##n n##_;
FNS(X)
#undef X

static VkPhysicalDevice phys;
static VkDevice dev;
static VkQueue queue;
static VkPhysicalDeviceMemoryProperties mem_props;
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

__attribute__((unused)) static uint32_t rnd(void)
{
   static uint32_t s;
   if (!s) /* SEED: other random content */
      s = getenv("SEED") && atoi(getenv("SEED")) ? (uint32_t)atoi(getenv("SEED")) : 7;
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

__attribute__((unused)) static struct buf host_buffer(uint64_t size)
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
static struct buf out;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkDescriptorPool sets;
/* ---- the device --------------------------------------------------------- */

static PFN_vkGetInstanceProcAddr gipa;
static VkInstance in;
static VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
static VkPhysicalDeviceProperties properties;

#define I(n) PFN_vk##n n = (PFN_vk##n)gipa(in, "vk" #n)

/* The device's features, with the structures in more, all as it offers them. */
static void open_physical(void *more)
{
   gipa = (PFN_vkGetInstanceProcAddr)symbol("vk_icdGetInstanceProcAddr");
   if (!gipa) {
      puts("KK_DRIVER names no driver");
      exit(1);
   }
   PFN_vkCreateInstance CreateInstance = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
   const VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
   OK(CreateInstance(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app}, NULL, &in));
   I(EnumeratePhysicalDevices); I(GetPhysicalDeviceFeatures2);
   I(GetPhysicalDeviceMemoryProperties); I(GetPhysicalDeviceProperties);
   uint32_t n = 1;
   EnumeratePhysicalDevices(in, &n, &phys);
   if (!n) {
      puts("no device");
      exit(1);
   }
   features.pNext = more;
   GetPhysicalDeviceFeatures2(phys, &features);
   GetPhysicalDeviceProperties(phys, &properties);
   GetPhysicalDeviceMemoryProperties(phys, &mem_props);
}

/* A device with all of them. */
static void open_device(uint32_t count, const char *const *extensions)
{
   I(CreateDevice); I(GetDeviceProcAddr);
   const float one = 1;
   OK(CreateDevice(phys, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features, .queueCreateInfoCount = 1,
      .enabledExtensionCount = count, .ppEnabledExtensionNames = extensions,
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
}

/* ---- commands ----------------------------------------------------------- */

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

static VkShaderModule module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   OK(CreateShaderModule_(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size,
                                                           .pCode = code}, NULL, &m));
   return m;
}

__attribute__((unused)) static VkPipeline compute(const uint32_t *code, size_t size)
{
   VkPipeline p;
   OK(CreateComputePipelines_(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = layout,
      .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module(code, size), .pName = "main"}}, NULL, &p));
   return p;
}

/* ---- tests -------------------------------------------------------------- */

struct test { const char *name; void (*run)(void); };

/* Those named, or all. */
static int run_tests(int argc, char **argv, const struct test *tests, uint32_t count)
{
   unsigned failed = 0;
   for (uint32_t i = 0; i < count; i++) {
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

#endif
