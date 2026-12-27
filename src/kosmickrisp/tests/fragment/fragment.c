/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Fragment shaders that write memory: in the order of the triangles where they
 * ask for it, and once a pixel with several samples. No window.
 *
 * fragment [TEST...]     all without an argument; KK_DRIVER names the driver
 */
#include "../vk_small.h"

#include "list_pixel_frag.h"
#include "list_sample_frag.h"
#include "mask_frag.h"
#include "once_early_frag.h"
#include "once_frag.h"
#include "plain_frag.h"
#include "tri_vert.h"

#define S 64u /* the target's side */
#define N 32u /* triangles of a draw, at most */
#define L 48u /* words of a pixel's list */

static struct buf tris, mask, list;
static VkImage shown; /* what the shaders write */
static VkImageView shown_view;
static VkDescriptorSet s0;

static VkImage target(VkFormat f, uint32_t samples, VkImageUsageFlags use, VkImageView *v)
{
   const bool depth = f == VK_FORMAT_D32_SFLOAT;
   VkImage i;
   OK(CreateImage_(dev, &(VkImageCreateInfo){
      VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f, .extent = {S, S, 1},
      .mipLevels = 1, .arrayLayers = 1, .samples = samples, .usage = use}, NULL, &i));
   VkMemoryRequirements r;
   GetImageMemoryRequirements_(dev, i, &r);
   OK(BindImageMemory_(dev, i, memory(r.size, r.memoryTypeBits, false), 0));
   OK(CreateImageView_(dev, &(VkImageViewCreateInfo){
      VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
      .subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, v));
   return i;
}

static VkResult pipeline(const uint32_t *frag, size_t bytes, uint32_t samples, bool write_depth, VkPipeline *p)
{
   const VkFormat color = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1, .pColorAttachmentFormats = &color, .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT};
   const VkPipelineShaderStageCreateInfo st[2] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = module(tri_vert, sizeof(tri_vert)), .pName = "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = module(frag, bytes), .pName = "main"}};
   return CreateGraphicsPipelines_(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri, .stageCount = 2, .pStages = st, .layout = layout,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1, .pViewports = &(VkViewport){0, 0, S, S, 0, 1},
         .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {S, S}}},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = samples},
      .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = true,
         .depthWriteEnable = write_depth, .depthCompareOp = write_depth ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_LESS},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1,
         .pAttachments = &(VkPipelineColorBlendAttachmentState){.colorWriteMask = 15}}}, NULL, p);
}

struct targets { VkImageView color, resolve, depth; VkImage resolved; };

static struct targets targets_of(uint32_t samples)
{
   struct targets t = {0};
   VkImage c = target(VK_FORMAT_R8G8B8A8_UNORM, samples, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &t.color);
   t.resolved = c;
   if (samples > 1)
      t.resolved = target(VK_FORMAT_R8G8B8A8_UNORM, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &t.resolve);
   target(VK_FORMAT_D32_SFLOAT, samples, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &t.depth);
   return t;
}

static void draw(const struct targets *t, VkPipeline p, uint32_t first, uint32_t count, bool keep_depth)
{
   const VkRenderingAttachmentInfo c = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = t->color,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .resolveMode = t->resolve ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE, .resolveImageView = t->resolve,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL};
   const VkRenderingAttachmentInfo d = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = t->depth,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = keep_depth ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue.depthStencil.depth = 1};
   barrier();
   CmdBeginRendering_(cmd, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {S, S}},
      .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &c, .pDepthAttachment = &d});
   CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
   CmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &s0, 0, NULL);
   CmdDraw_(cmd, 3 * count, 1, 3 * first, 0);
   CmdEndRendering_(cmd);
   barrier();
}

static void clear(void)
{
   image_to(shown, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   CmdFillBuffer_(cmd, mask.b, 0, VK_WHOLE_SIZE, 0);
   CmdFillBuffer_(cmd, list.b, 0, VK_WHOLE_SIZE, 0);
   CmdClearColorImage_(cmd, shown, VK_IMAGE_LAYOUT_GENERAL, &(VkClearColorValue){.uint32 = {0}}, 1,
                       &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
}

static void copy_image(VkImage i, uint64_t offset)
{
   CmdCopyImageToBuffer_(cmd, i, VK_IMAGE_LAYOUT_GENERAL, out.b, 1,
      &(VkBufferImageCopy){offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {S, S, 1}});
}

static void random_triangles(void)
{
   float (*v)[4] = (void *)tris.p;
   for (uint32_t i = 0; i < N * 3; i++)
      for (int k = 0; k < 4; k++)
         v[i][k] = k == 3 ? 1 : k == 2 ? (rnd() % 1000) / 1000.f : (rnd() % 2000) / 1000.f - 1;
   for (uint32_t i = 1; i < N; i++) /* a third share an edge with the one before */
      if (rnd() % 3 == 0)
         memcpy(v[3 * i], v[3 * i - 3], 32);
}

/* One pass says who covers what, the next makes the lists. */
static void order(uint32_t samples, bool by_sample)
{
   VkPipeline cover, p;
   const struct targets t = targets_of(samples);
   OK(pipeline(mask_frag, sizeof(mask_frag), samples, true, &cover));
   OK(by_sample ? pipeline(list_sample_frag, sizeof(list_sample_frag), samples, true, &p)
                : pipeline(list_pixel_frag, sizeof(list_pixel_frag), samples, true, &p));
   unsigned pairs = 0, wrong = 0, apart = 0, apart_wrong = 0, lost = 0, twice = 0, texels = 0;
   for (uint32_t round = 0; round < 10; round++) {
      random_triangles();
      begin();
      clear();
      draw(&t, cover, 0, N, false);
      draw(&t, p, 0, N, false);
      copy_image(shown, 0);
      finish();
      for (uint32_t px = 0; px < S * S; px++) {
         const uint32_t *l = list.p + px * L, *m = mask.p + px * 32;
         int at[N];
         uint32_t hash = 0;
         memset(at, -1, sizeof(at));
         for (uint32_t k = 0; k < l[0] && k < 46; k++) {
            const uint32_t n = l[1 + k] & 31;
            twice += at[n] >= 0;
            at[n] = (int)k;
            hash = hash * 31 + n + 1;
         }
         texels += hash != out.p[px];
         for (uint32_t i = 0; i < N; i++) {
            if (!m[i])
               continue;
            lost += at[i] < 0;
            for (uint32_t j = 0; j < i; j++) {
               if (!m[j] || at[i] < 0 || at[j] < 0)
                  continue;
               if (m[i] & m[j])
                  pairs++, wrong += at[j] > at[i];
               else
                  apart++, apart_wrong += at[j] > at[i];
            }
         }
      }
   }
   printf("  %u samples, %s interlock: %u pairs, %u in the wrong order; %u with no sample in common, %u; %u lost, "
          "%u twice, %u texels unlike the list\n", samples, by_sample ? "sample" : "pixel", pairs, wrong, apart,
          apart_wrong, lost, twice, texels);
   CHECK(pairs > 10000 && !wrong, "order");
   /* where fragments may overlap, two of them may write a list at a time */
   CHECK((!lost || (by_sample && apart)) && !twice, "a triangle's fragment not once in the list");
   CHECK(!texels || apart, "the image");
   CHECK(by_sample || !apart_wrong, "order without a sample in common");
}

static void test_order(void)
{
   order(1, false);
   order(1, true);
   order(4, true);
   VkPipeline p;
   if (getenv("KK_PIXEL_INTERLOCK_MSAA"))
      order(4, false);
   else
      CHECK(pipeline(list_pixel_frag, sizeof(list_pixel_frag), 4, true, &p) != VK_SUCCESS, "pixel interlock and 4 samples taken");
}

static void once(uint32_t samples, bool early, bool behind)
{
   VkPipeline p, plain, first;
   const struct targets t = targets_of(samples);
   OK(early ? pipeline(once_early_frag, sizeof(once_early_frag), samples, false, &p)
            : pipeline(once_frag, sizeof(once_frag), samples, false, &p));
   OK(pipeline(plain_frag, sizeof(plain_frag), samples, false, &plain));
   OK(pipeline(plain_frag, sizeof(plain_frag), samples, true, &first));
   unsigned ran = 0, partly = 0, wrong = 0, times[10] = {0}; /* by how often a covered pixel was written */
   for (uint32_t round = 0; round < 6; round++) {
      random_triangles(); /* 0 hides parts of 1 */
      begin();
      clear();
      draw(&t, first, 0, behind ? 1 : 0, false);
      draw(&t, plain, 1, 1, true);
      copy_image(t.resolved, 65536);
      draw(&t, first, 0, behind ? 1 : 0, false);
      draw(&t, p, 1, 1, true);
      copy_image(t.resolved, 131072);
      copy_image(shown, 0);
      finish();
      for (uint32_t px = 0; px < S * S; px++) {
         const uint32_t covered = out.p[16384 + px] & 0xff, got = out.p[32768 + px] & 0xff;
         ran += covered != 0;
         partly += covered && covered != 255;
         if (covered)
            times[mask.p[px] < 9 ? mask.p[px] : 9]++;
         /* a late test lets a hidden fragment write */
         const bool some = covered || (!early && mask.p[px]);
         wrong += mask.p[px] != some || out.p[px] != 3 * some || covered != got;
      }
   }
   CHECK(ran > 500 && (samples == 1 || partly > 50), "%u samples: only %u pixels, %u in part", samples, ran, partly);
   CHECK(!wrong, "%u samples, %s tests%s: %u of %u pixels not written once (0 to 9 times: %u %u %u %u %u %u %u %u %u %u)",
         samples, early ? "early" : "late", behind ? " behind another" : "", wrong, ran, times[0], times[1], times[2],
         times[3], times[4], times[5], times[6], times[7], times[8], times[9]);
}

static void test_once(void)
{
   for (uint32_t samples = 1; samples <= 8; samples *= 2)
      for (int k = 0; k < 4; k++)
         if (properties.limits.framebufferColorSampleCounts & samples)
            once(samples, k & 1, k & 2);
}

static void start(void)
{
   VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT il = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &il};
   open_physical(&f13);
   printf("%s: interlock of samples %d, of pixels %d\n", properties.deviceName, il.fragmentShaderSampleInterlock,
          il.fragmentShaderPixelInterlock);
   if (!il.fragmentShaderPixelInterlock) {
      puts("SKIP");
      exit(77);
   }
   open_device(1, &(const char *){"VK_EXT_fragment_shader_interlock"});
   out = host_buffer(1u << 20);
   tris = host_buffer(N * 48);
   mask = host_buffer(S * S * 32 * 4);
   list = host_buffer(S * S * L * 4);
   shown = target(VK_FORMAT_R32_UINT, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &shown_view);
   VkDescriptorSetLayoutBinding b[4];
   for (uint32_t i = 0; i < 4; i++)
      b[i] = (VkDescriptorSetLayoutBinding){i, i == 3 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL};
   OK(CreateDescriptorSetLayout_(dev, &(VkDescriptorSetLayoutCreateInfo){
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = b}, NULL, &set_layout));
   OK(CreatePipelineLayout_(dev, &(VkPipelineLayoutCreateInfo){
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout}, NULL, &layout));
   OK(CreateDescriptorPool_(dev, &(VkDescriptorPoolCreateInfo){
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = (VkDescriptorPoolSize[]){
         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}}}, NULL, &sets));
   OK(AllocateDescriptorSets_(dev, &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL,
                                                                  sets, 1, &set_layout}, &s0));
   const VkDescriptorBufferInfo bi[3] = {{tris.b, 0, VK_WHOLE_SIZE}, {mask.b, 0, VK_WHOLE_SIZE}, {list.b, 0, VK_WHOLE_SIZE}};
   const VkDescriptorImageInfo ii = {VK_NULL_HANDLE, shown_view, VK_IMAGE_LAYOUT_GENERAL};
   UpdateDescriptorSets_(dev, 2, (VkWriteDescriptorSet[]){
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s0, 0, 0, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, bi},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s0, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii}}, 0, NULL);
}

int main(int argc, char **argv)
{
   static const struct test tests[] = {{"order", test_order}, {"once", test_once}};
   setvbuf(stdout, NULL, _IONBF, 0);
   start();
   return run_tests(argc, argv, tests, sizeof(tests) / sizeof(tests[0]));
}
