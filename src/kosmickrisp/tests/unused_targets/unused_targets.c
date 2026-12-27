/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_dynamic_rendering_unused_attachments: pipelines that name two colours
 * and a depth in every combination, each in a pass with every combination of
 * them. What the pass does not have is not written and not tested, what the
 * pipeline does not name stays as it was. Beside each such draw is one of the
 * pipeline that names just what there is, in the same pass. No window.
 *
 * unused_targets [TEST...]     all without an argument; KK_DRIVER names the driver
 *
 * Windows: with GONE=1 and LOCALAPPDATA naming a folder of the test's own, "gone"
 * deletes the driver's shader cache between making the pipelines and drawing. Then
 * those draws are left out that need the code again, and all others are not.
 */
#include "../vk_small.h"

#include "half_vert.h"
#include "two_frag.h"

#define S 16u
#define C0 1u
#define C1 2u
#define D  4u

enum kind { PLAIN, PART_MASK, BLEND, DYNAMIC, SAMPLES, GONE };

static struct buf count;
static VkDescriptorSet s0;
static struct { VkImage i; VkImageView v; } t[2][3]; /* one sample and four */
static VkImage plain[2]; /* what the four are resolved to */
static VkImageView plain_view[2];

static const VkFormat formats[3] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_UINT, VK_FORMAT_D32_SFLOAT};

static void target(uint32_t k, uint32_t samples, VkImage *i, VkImageView *v)
{
   const VkImageUsageFlags use = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
      (k == 2 ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
   VkMemoryRequirements r;
   OK(CreateImage_(dev, &(VkImageCreateInfo){
      VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = formats[k], .extent = {S, S, 1},
      .mipLevels = 1, .arrayLayers = 1, .samples = samples, .usage = use}, NULL, i));
   GetImageMemoryRequirements_(dev, *i, &r);
   OK(BindImageMemory_(dev, *i, memory(r.size, r.memoryTypeBits, false), 0));
   OK(CreateImageView_(dev, &(VkImageViewCreateInfo){
      VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = formats[k],
      .subresourceRange = {k == 2 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, v));
}

static VkPipeline pipeline(uint32_t names, enum kind kind)
{
   const VkFormat f[2] = {names & C0 ? formats[0] : VK_FORMAT_UNDEFINED, names & C1 ? formats[1] : VK_FORMAT_UNDEFINED};
   const VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 2,
      .pColorAttachmentFormats = f, .depthAttachmentFormat = names & D ? formats[2] : VK_FORMAT_UNDEFINED};
   const VkPipelineShaderStageCreateInfo st[2] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = module(half_vert, sizeof(half_vert)), .pName = "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = module(two_frag, sizeof(two_frag)), .pName = "main"}};
   const VkPipelineColorBlendAttachmentState cb[2] = {
      {.colorWriteMask = kind == PART_MASK ? VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_B_BIT : 15, .blendEnable = kind == BLEND,
       .srcColorBlendFactor = VK_BLEND_FACTOR_ONE, .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
       .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE},
      {.colorWriteMask = 15}};
   VkPipeline p;
   OK(CreateGraphicsPipelines_(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri, .stageCount = 2, .pStages = st, .layout = layout,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1, .pViewports = &(VkViewport){0, 0, S, S, 0, 1}, .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {S, S}}},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = kind == SAMPLES ? 4 : 1},
      .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = true, .depthWriteEnable = true,
         .depthCompareOp = kind == GONE ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_LESS},
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = kind == DYNAMIC, .pDynamicStates = &(VkDynamicState){VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE}},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 2, .pAttachments = cb}}, NULL, &p));
   return p;
}

static void forget(void)
{
#ifdef _WIN32
   char at[MAX_PATH], file[MAX_PATH + 300];
   snprintf(at, sizeof(at), "%s\\ruxn\\vk-shader-cache", getenv("LOCALAPPDATA"));
   snprintf(file, sizeof(file), "%s\\*.rxvk", at);
   WIN32_FIND_DATAA d;
   unsigned n = 0;
   HANDLE h = FindFirstFileA(file, &d);
   for (BOOL more = h != INVALID_HANDLE_VALUE; more; more = FindNextFileA(h, &d)) {
      snprintf(file, sizeof(file), "%s\\%s", at, d.cFileName);
      n += DeleteFileA(file) != 0;
   }
   FindClose(h);
   CHECK(n >= 8, "only %u files deleted", n);
#endif
}

/* behind: the depth of all there is, in front of what is drawn or behind it */
static void every(enum kind kind, bool behind)
{
   const bool ms = kind == SAMPLES;
   const uint32_t bytes = S * S * 4;
   const float depth = behind ? 0.75f : 0.25f;
   VkPipeline p[8];
   for (uint32_t i = 0; i < 8; i++)
      p[i] = pipeline(i, kind);
   if (kind == GONE && !behind)
      forget();
   memset(count.p, 0, 64 * 8);
   begin();
   for (uint32_t k = 0; k < 2; k++)
      for (uint32_t i = 0; i < 3; i++)
         image_to(t[k][i].i, i == 2 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   for (uint32_t k = 0; k < 2; k++)
      image_to(plain[k], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   for (uint32_t c = 0; c < 64; c++) {
      const uint32_t names = c & 7, there = c >> 3;
      VkRenderingAttachmentInfo a[3];
      for (uint32_t i = 0; i < 3; i++)
         a[i] = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = there >> i & 1 ? t[ms][i].v : VK_NULL_HANDLE, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .resolveMode = ms && i < 2 && there >> i & 1 ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_NONE,
            .resolveImageView = ms && i < 2 && there >> i & 1 ? plain_view[i] : VK_NULL_HANDLE,
            .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL};
      if (ms && there & C0) /* a mean of like values */
         a[0].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      a[0].clearValue.color = (VkClearColorValue){.float32 = {0, 51 / 255.f, 102 / 255.f, 153 / 255.f}};
      a[1].clearValue.color = (VkClearColorValue){.uint32 = {9}};
      a[2].clearValue.depthStencil.depth = depth;
      CmdBeginRendering_(cmd, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {S, S}},
         .layerCount = 1, .colorAttachmentCount = 2, .pColorAttachments = a, .pDepthAttachment = &a[2]});
      CmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &s0, 0, NULL);
      for (uint32_t right = 0; right < 2; right++) {
         CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p[right ? there : names]);
         if (kind == DYNAMIC)
            CmdSetDepthTestEnable_(cmd, true);
         CmdPushConstants_(cmd, layout, VK_SHADER_STAGE_ALL, 0, 8, (uint32_t[]){c, right});
         CmdDraw_(cmd, 4, 1, 0, 0);
      }
      CmdEndRendering_(cmd);
      barrier();
      for (uint32_t i = 0; i < 3; i++)
         if (there >> i & 1 && !(ms && i == 2))
            CmdCopyImageToBuffer_(cmd, ms ? plain[i] : t[0][i].i, VK_IMAGE_LAYOUT_GENERAL, out.b, 1,
               &(VkBufferImageCopy){(c * 3 + i) * bytes, 0, 0,
                                    {i == 2 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {S, S, 1}});
      barrier();
   }
   finish();
   const uint32_t clear0 = 0x99663300, over0 = kind == PART_MASK ? 0x99993333 : kind == BLEND ? 0xffff9933 : 0xcc996633;
   for (uint32_t c = 0; c < 64; c++) {
      const uint32_t names = c & 7, there = c >> 3;
      unsigned wrong[3] = {0};
      uint32_t first[3] = {0};
      for (uint32_t right = 0; right < 2; right++) {
         const uint32_t both = there & (right ? there : names);
         const bool left_out = kind == GONE && !right && (names ^ there) & (C0 | C1);
         const bool drawn = !left_out && (!(both & D) || behind);
         /* With several samples the pixels between the strip's two triangles are of both. */
         CHECK(count.p[c * 2 + right] == (drawn ? S * S / 2 + (ms ? S : 0) : 0), "kind %d, names %u, there %u, half %u: %u drawn", kind, names,
               there, right, count.p[c * 2 + right]);
         const float new_depth = drawn && both & D ? 0.5f : depth;
         uint32_t want[3] = {drawn && both & C0 ? over0 : clear0, drawn && both & C1 ? 7 : 9};
         memcpy(&want[2], &new_depth, 4);
         for (uint32_t px = 0; px < S * S; px++)
            for (uint32_t i = 0; i < 3 && px % S >= S / 2 == right; i++)
               if (there >> i & 1 && !(ms && i == 2) && out.p[(c * 3 + i) * S * S + px] != want[i] && !wrong[i]++)
                  first[i] = out.p[(c * 3 + i) * S * S + px];
      }
      for (uint32_t i = 0; i < 3; i++)
         CHECK(!wrong[i], "kind %d, names %u, there %u: %u texels of %u wrong, first %#x", kind, names, there, wrong[i], i, first[i]);
   }
}

#define TEST(name, kind) static void test_##name(void) { every(kind, false); every(kind, true); }
TEST(plain, PLAIN)
TEST(mask, PART_MASK)
TEST(blend, BLEND)
TEST(dynamic, DYNAMIC)
TEST(samples, SAMPLES)
TEST(gone, GONE)

int main(int argc, char **argv)
{
   static const struct test tests[] = {{"plain", test_plain}, {"mask", test_mask}, {"blend", test_blend}, {"dynamic", test_dynamic},
                                       {"samples", test_samples}, {"gone", test_gone}};
   setvbuf(stdout, NULL, _IONBF, 0);
   VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT un = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT};
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &un};
   open_physical(&f13);
   if (!un.dynamicRenderingUnusedAttachments) {
      puts("SKIP: no unused attachments");
      return 77;
   }
   open_device(1, (const char *[]){"VK_EXT_dynamic_rendering_unused_attachments"});
   out = host_buffer(64 * 3 * S * S * 4);
   count = host_buffer(64 * 8);
   for (uint32_t i = 0; i < 3; i++)
      for (uint32_t k = 0; k < 2; k++)
         target(i, k ? 4 : 1, &t[k][i].i, &t[k][i].v);
   for (uint32_t i = 0; i < 2; i++)
      target(i, 1, &plain[i], &plain_view[i]);
   OK(CreateDescriptorSetLayout_(dev, &(VkDescriptorSetLayoutCreateInfo){
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &(VkDescriptorSetLayoutBinding){
         0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL}}, NULL, &set_layout));
   OK(CreatePipelineLayout_(dev, &(VkPipelineLayoutCreateInfo){
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_ALL, 0, 8}}, NULL, &layout));
   OK(CreateDescriptorPool_(dev, &(VkDescriptorPoolCreateInfo){
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &(VkDescriptorPoolSize){
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}}, NULL, &sets));
   OK(AllocateDescriptorSets_(dev, &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, sets, 1,
                                                                  &set_layout}, &s0));
   UpdateDescriptorSets_(dev, 1, &(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s0, 0, 0, 1,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &(VkDescriptorBufferInfo){count.b, 0, VK_WHOLE_SIZE}}, 0, NULL);
   return run_tests(argc, argv, tests, sizeof(tests) / sizeof(tests[0]) - !getenv("GONE"));
}
