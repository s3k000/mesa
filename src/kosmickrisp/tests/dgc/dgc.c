/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_device_generated_commands: indexed draws that bring their own index
 * buffer and push constant (libkk_dgc_indices), against a model. No window.
 *
 * dgc [few|many|restart|capture|full...]     all without an argument; KK_DRIVER names the driver
 */
#include "../vk_small.h"

#include "at_vert.h"
#include "caught_vert.h"
#include "value_frag.h"

#define S       256u
#define MOST    600u                  /* more than a batch of the driver's */
#define INDICES 4096u                 /* of each draw's part of the index buffer */
#define LONG    16384u                /* indices of a draw of full(): 64 KiB in the heap */
#define LONG_N  2048u                 /* such draws, twice what the heap holds */

struct sequence {
   VkBindIndexBufferIndirectCommandEXT ib;
   uint32_t value;
   VkDrawIndexedIndirectCommand draw;
};

static struct buf stream, indices, number, image;
static VkDeviceAddress stream_at, indices_at, number_at;
static VkImage target;
static VkImageView view;
static VkPipeline points, lines, caught;
static VkIndirectCommandsLayoutEXT commands;
static PFN_vkCmdExecuteGeneratedCommandsEXT CmdExecuteGeneratedCommandsEXT_;
static uint32_t want[S * S];

static struct buf made(uint64_t size, VkDeviceAddress *at)
{
   struct buf b;
   VkMemoryRequirements r;
   I(GetDeviceProcAddr);
   PFN_vkGetBufferDeviceAddress address = (PFN_vkGetBufferDeviceAddress)GetDeviceProcAddr(dev, "vkGetBufferDeviceAddress");
   OK(CreateBuffer_(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
      .usage = BUFFER_USE | VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT}, NULL, &b.b));
   GetBufferMemoryRequirements_(dev, b.b, &r);
   b.m = memory(r.size, r.memoryTypeBits, true);
   OK(BindBufferMemory_(dev, b.b, b.m, 0));
   OK(MapMemory_(dev, b.m, 0, VK_WHOLE_SIZE, 0, (void **)&b.p));
   *at = address(dev, &(VkBufferDeviceAddressInfo){VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b.b});
   return b;
}

static VkPipeline pipeline(VkPrimitiveTopology topology, bool restart, bool capture)
{
   const VkFormat f = VK_FORMAT_R32_UINT;
   const VkPipelineCreateFlags2CreateInfoKHR fl = {VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
      .flags = VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT};
   const VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, &fl,
      .colorAttachmentCount = 1, .pColorAttachmentFormats = &f};
   const VkPipelineShaderStageCreateInfo st[2] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
       
       .module = capture ? module(caught_vert, sizeof(caught_vert)) : module(at_vert, sizeof(at_vert)), .pName = "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = module(value_frag, sizeof(value_frag)), .pName = "main"}};
   VkPipeline p;
   OK(CreateGraphicsPipelines_(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri, .stageCount = 2, .pStages = st, .layout = layout,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = topology, .primitiveRestartEnable = restart},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1, .pViewports = &(VkViewport){0, 0, S, S, 0, 1}, .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {S, S}}},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1, .pAttachments = &(VkPipelineColorBlendAttachmentState){.colorWriteMask = 15}}}, NULL, &p));
   return p;
}

static void start(VkPipeline p)
{
   begin();
   image_to(target, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   CmdBeginRendering_(cmd, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {S, S}},
      .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &(VkRenderingAttachmentInfo){
         VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
   CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
}

/* `most` sequences from `first` on, as many as the number says */
static void execute(VkPipeline p, uint32_t first, uint32_t most)
{
   const VkGeneratedCommandsPipelineInfoEXT pi = {VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT, .pipeline = p};
   CmdExecuteGeneratedCommandsEXT_(cmd, false, &(VkGeneratedCommandsInfoEXT){
      VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT, &pi, .shaderStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .indirectCommandsLayout = commands, .indirectAddress = stream_at + first * sizeof(struct sequence),
      .indirectAddressSize = most * sizeof(struct sequence), .maxSequenceCount = most, .sequenceCountAddress = number_at,
      .maxDrawCount = 1});
}

static void compare(void)
{
   CmdEndRendering_(cmd);
   barrier();
   CmdCopyImageToBuffer_(cmd, target, VK_IMAGE_LAYOUT_GENERAL, image.b, 1, &(VkBufferImageCopy){
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {S, S, 1}});
   finish();
   uint32_t drawn = 0;
   for (uint32_t i = 0; i < S * S; i++) {
      drawn += want[i] != 0;
      CHECK(image.p[i] == want[i], "pixel %u: %u, not %u", i, image.p[i], want[i]);
   }
   CHECK(drawn > 100, "only %u pixels to draw", drawn);
}

/* Draws the first `count` of `most` sequences and compares the pictures. */
static void draw_and_compare(VkPipeline p, uint32_t count, uint32_t most)
{
   *number.p = count;
   start(p);
   execute(p, 0, most);
   compare();
}

static const VkIndexType types[3] = {VK_INDEX_TYPE_UINT8_EXT, VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32};

static void some(uint32_t count, uint32_t most)
{
   struct sequence *s = (void *)stream.p;
   memset(want, 0, sizeof(want));
   for (uint32_t k = 0; k < most; k++) {
      const uint32_t t = rnd() % 3, bytes = 1u << t, has = 16 + rnd() % 200, at = k * INDICES;
      uint8_t *d = (uint8_t *)indices.p + at;
      for (uint32_t i = 0; i < has; i++) {
         /* now and then the largest one, which is a vertex like any other here */
         const uint32_t v = rnd() % 16 ? rnd() % 65536 : 0xffffffff;
         memcpy(d + i * bytes, &v, bytes);
      }
      const bool large = k % 16 == 5; /* no heap has room for it, and those beside it are drawn */
      s[k] = (struct sequence){{indices_at + at, has * bytes, types[t]}, k + 1,
         {large ? 1u << 28 : 1 + rnd() % has, 1, rnd() % 8, 0, 0}};
      for (uint32_t i = 0; k < count && !large && i < s[k].draw.indexCount; i++) {
         const uint32_t el = s[k].draw.firstIndex + i;
         uint32_t v = 0; /* past the end of its buffer an index is 0 */
         if (el < has)
            memcpy(&v, d + el * bytes, bytes);
         if (v < S * S)
            want[v] = k + 1;
      }
   }
   draw_and_compare(points, count, most);
}

static void few(void) { some(3, 4); }

static void many(void)
{
   some(40, 48);
   some(MOST - 7, MOST);
}

/* Lines on every fourth row, with a restart between: one missed is a line across. */
static void restart(void)
{
   for (uint32_t t = 0; t < 3; t++) {
      struct sequence *s = (void *)stream.p;
      const uint32_t bytes = 1u << t, rows = t ? 16 : 1;
      memset(want, 0, sizeof(want));
      for (uint32_t k = 0; k < 4; k++) {
         uint8_t *d = (uint8_t *)indices.p + k * INDICES;
         uint32_t n = 0;
         for (uint32_t r = 0; r < rows; r++) {
            /* 8 bits reach the first row only: two pieces of it */
            const uint32_t row = t ? (k * rows + r) * 4 * S : k * 64;
            const uint32_t v[6] = {row, row + (t ? 200 : 20), 0xffffffff, row + (t ? 210 : 30), row + (t ? 250 : 50), 0xffffffff};
            for (uint32_t i = 0; i < 6; i++, n++)
               memcpy(d + n * bytes, &v[i], bytes);
            for (uint32_t x = v[0]; x < v[1]; x++)
               want[x] = k + 1;
            for (uint32_t x = v[3]; x < v[4]; x++)
               want[x] = k + 1;
         }
         s[k] = (struct sequence){{indices_at + k * INDICES, n * bytes, types[t]}, k + 1, {n, 1, 0, 0, 0}};
      }
      draw_and_compare(lines, 4, 4);
   }
}

/* More indices than the heap holds: over the batches of one call, over many calls in
 * one render pass, and behind a draw that has its vertices in the heap. Each draw is
 * one pixel, its other vertices are outside. */
static void full(void)
{
   struct sequence *s = (void *)stream.p;
   for (uint32_t i = 0; i < LONG; i++)
      indices.p[i] = i ? S * S : 0;
   for (uint32_t way = 0; way < 3; way++) {
      memset(want, 0, sizeof(want));
      for (uint32_t k = 0; k < LONG_N; k++) {
         s[k] = (struct sequence){{indices_at, LONG * 4, VK_INDEX_TYPE_UINT32}, k + 1, {LONG, 1, 0, (int32_t)k, 0}};
         want[k] = k + 1;
      }
      *number.p = LONG_N;
      if (way == 2) { /* its vertex is in the middle of the picture */
         const uint32_t value = 77777;
         start(caught);
         CmdPushConstants_(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &value);
         CmdDraw_(cmd, 1, 1, 0, 0);
         want[S / 2 * S + S / 2] = value;
         CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, points);
      } else {
         start(points);
      }
      for (uint32_t k = 0; k < LONG_N; k += way ? 256 : LONG_N)
         execute(points, k, way ? 256 : LONG_N);
      compare();
   }
}

/* The same draws into a buffer: they are done by kernels, which take their memory
 * from the heap the indices lie in. Small ones, as a gap hides what goes past its end. */
static void capture(void)
{
   I(GetDeviceProcAddr);
   PFN_vkCmdBindTransformFeedbackBuffersEXT bind =
      (PFN_vkCmdBindTransformFeedbackBuffersEXT)GetDeviceProcAddr(dev, "vkCmdBindTransformFeedbackBuffersEXT");
   PFN_vkCmdBeginTransformFeedbackEXT begin_feedback =
      (PFN_vkCmdBeginTransformFeedbackEXT)GetDeviceProcAddr(dev, "vkCmdBeginTransformFeedbackEXT");
   PFN_vkCmdEndTransformFeedbackEXT end_feedback =
      (PFN_vkCmdEndTransformFeedbackEXT)GetDeviceProcAddr(dev, "vkCmdEndTransformFeedbackEXT");
   for (uint32_t round = 0; round < 8; round++) {
      struct sequence *s = (void *)stream.p;
      static uint32_t list[4096];
      uint32_t n = 0;
      const uint32_t draws = 2 + round * 3;
      for (uint32_t k = 0; k < draws; k++) {
         const uint32_t t = rnd() % 3, bytes = 1u << t, has = k % 5 ? 2 + rnd() % 9 : 0;
         uint8_t *d = (uint8_t *)indices.p + k * INDICES;
         s[k] = (struct sequence){{has ? indices_at + k * INDICES : 0, has * bytes, types[t]}, k + 1,
                                  {has ? has : 2, 1, 0, 0, 0}};
         for (uint32_t i = 0; i < s[k].draw.indexCount; i++) {
            const uint32_t v = has ? rnd() % 256 : 0;
            if (has)
               memcpy(d + i * bytes, &v, bytes);
            list[n++] = v;
         }
      }
      *number.p = draws;
      memset(image.p, 0xee, S * S * 4);
      begin();
      image_to(target, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
      CmdBeginRendering_(cmd, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {S, S}},
         .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &(VkRenderingAttachmentInfo){
            VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
      CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, caught);
      const VkDeviceSize zero = 0, all = S * S * 4;
      bind(cmd, 0, 1, &image.b, &zero, &all);
      begin_feedback(cmd, 0, 0, NULL, NULL);
      const VkGeneratedCommandsPipelineInfoEXT pi = {VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT, .pipeline = caught};
      CmdExecuteGeneratedCommandsEXT_(cmd, false, &(VkGeneratedCommandsInfoEXT){
         VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT, &pi, .shaderStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
         .indirectCommandsLayout = commands, .indirectAddress = stream_at, .indirectAddressSize = draws * sizeof(*s),
         .maxSequenceCount = draws, .sequenceCountAddress = number_at, .maxDrawCount = 1});
      end_feedback(cmd, 0, 0, NULL, NULL);
      CmdEndRendering_(cmd);
      finish();
      for (uint32_t i = 0; i <= n; i++) {
         const uint32_t v = i < n ? list[i] : 0xeeeeeeee;
         CHECK(image.p[i] == v, "round %u: vertex %u of %u is %u, not %u", round, i, n, image.p[i], v);
      }
   }
}

int main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT dgc = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT};
   VkPhysicalDeviceTransformFeedbackFeaturesEXT tf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT, &dgc};
   VkPhysicalDeviceMaintenance5FeaturesKHR m5 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, &tf};
   VkPhysicalDeviceIndexTypeUint8FeaturesEXT u8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT, &m5};
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &u8};
   VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
   open_physical(&f12);
   if (!dgc.deviceGeneratedCommands) {
      puts("SKIP: no generated commands");
      return 0;
   }
   static const char *const ext[] = {"VK_EXT_device_generated_commands", "VK_KHR_maintenance5", "VK_EXT_index_type_uint8",
                                    "VK_EXT_transform_feedback"};
   open_device(4, ext);
   I(GetDeviceProcAddr);
   CmdExecuteGeneratedCommandsEXT_ = (PFN_vkCmdExecuteGeneratedCommandsEXT)GetDeviceProcAddr(dev, "vkCmdExecuteGeneratedCommandsEXT");
   PFN_vkCreateIndirectCommandsLayoutEXT CreateLayout =
      (PFN_vkCreateIndirectCommandsLayoutEXT)GetDeviceProcAddr(dev, "vkCreateIndirectCommandsLayoutEXT");
   const VkPushConstantRange range = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4};
   OK(CreatePipelineLayout_(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &range}, NULL, &layout));
   const VkIndirectCommandsIndexBufferTokenEXT ib = {VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT};
   const VkIndirectCommandsPushConstantTokenEXT pc = {range};
   const VkIndirectCommandsLayoutTokenEXT tokens[3] = {
      {VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT, .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT,
       .data.pIndexBuffer = &ib, .offset = offsetof(struct sequence, ib)},
      {VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT, .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT,
       .data.pPushConstant = &pc, .offset = offsetof(struct sequence, value)},
      {VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT, .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT,
       .offset = offsetof(struct sequence, draw)}};
   OK(CreateLayout(dev, &(VkIndirectCommandsLayoutCreateInfoEXT){VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
      .shaderStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, .indirectStride = sizeof(struct sequence),
      .pipelineLayout = layout, .tokenCount = 3, .pTokens = tokens}, NULL, &commands));
   VkDeviceAddress unused;
   stream = made(LONG_N * sizeof(struct sequence), &stream_at);
   indices = made(MOST * INDICES, &indices_at);
   number = made(16, &number_at);
   image = made(S * S * 4, &unused);
   VkMemoryRequirements r;
   OK(CreateImage_(dev, &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32_UINT, .extent = {S, S, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT}, NULL, &target));
   GetImageMemoryRequirements_(dev, target, &r);
   OK(BindImageMemory_(dev, target, memory(r.size, r.memoryTypeBits, false), 0));
   OK(CreateImageView_(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = target,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_UINT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, &view));
   points = pipeline(VK_PRIMITIVE_TOPOLOGY_POINT_LIST, false, false);
   lines = pipeline(VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, true, false);
   caught = pipeline(VK_PRIMITIVE_TOPOLOGY_POINT_LIST, false, true);
   static const struct test tests[] = {{"few", few}, {"many", many}, {"restart", restart}, {"capture", capture},
                                       {"full", full}};
   return run_tests(argc, argv, tests, 5);
}
