/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * VK_EXT_device_generated_commands without a command stream of the GPU's own.
 *
 * A sequence is a draw or dispatch whose push constants, vertex buffers and
 * index buffer come from a buffer. The first two live in the root table, so
 * vkCmdExecuteGeneratedCommandsEXT has a kernel (libkk/kk_dgc.cl) write one
 * root table and one indirect command for each sequence that may run, and
 * records them all here. Those past the count are empty. What that costs goes
 * with maxSequenceCount, not with the count.
 *
 * Preprocessing does nothing: the work is done when the commands execute.
 * Indirect execution sets, count tokens and ray tracing are not there.
 */

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_dgc_layout.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#include "kosmickrisp/libkk/kk_dgc.h"

#include "poly/geometry.h"

#include "util/format/u_format.h"

#include "vk_device_generated_commands.h"
#include "vk_format.h"

/* A batch's root tables fit the 2 MiB pieces kk_pool_alloc_gpu keeps */
#define KK_DGC_BATCH 512u

#define KK_DGC_ROOT_EL(member)                                                 \
   (offsetof(struct kk_root_descriptor_table, member) / sizeof(uint32_t))

static_assert(sizeof(struct kk_root_descriptor_table) % sizeof(uint32_t) == 0,
              "a kernel copies the root table by words");
static_assert(KK_DGC_BATCH * sizeof(struct kk_root_descriptor_table) <=
                 (2u << 20),
              "a batch is one piece of memory");
static_assert(KK_MAX_PUSH_SIZE / sizeof(uint32_t) == LIBKK_DGC_MAX_PUSH,
              "every push constant may come from a place of its own");
static_assert(KK_MAX_ATTRIBS <= LIBKK_DGC_MAX_ATTRIBS &&
                 KK_MAX_VBUFS <= LIBKK_DGC_MAX_VBUFS,
              "vertex input fits");

VK_DEFINE_NONDISP_HANDLE_CASTS(vk_indirect_command_layout, base,
                               VkIndirectCommandsLayoutEXT,
                               VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT)

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateIndirectCommandsLayoutEXT(
   VkDevice device, const VkIndirectCommandsLayoutCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkIndirectCommandsLayoutEXT *pIndirectCommandsLayout)
{
   VK_FROM_HANDLE(kk_device, dev, device);

   struct vk_indirect_command_layout *layout =
      vk_indirect_command_layout_create(&dev->vk, pCreateInfo, pAllocator,
                                        sizeof(*layout));
   if (!layout)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   *pIndirectCommandsLayout = vk_indirect_command_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyIndirectCommandsLayoutEXT(
   VkDevice device, VkIndirectCommandsLayoutEXT indirectCommandsLayout,
   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(vk_indirect_command_layout, layout, indirectCommandsLayout);

   if (layout)
      vk_indirect_command_layout_destroy(&dev->vk, pAllocator, layout);
}

/* The properties name no stage that could use an execution set */
VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateIndirectExecutionSetEXT(
   VkDevice device, UNUSED const VkIndirectExecutionSetCreateInfoEXT *info,
   UNUSED const VkAllocationCallbacks *pAllocator,
   VkIndirectExecutionSetEXT *pIndirectExecutionSet)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   *pIndirectExecutionSet = VK_NULL_HANDLE;
   return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyIndirectExecutionSetEXT(UNUSED VkDevice device,
                                  UNUSED VkIndirectExecutionSetEXT set,
                                  UNUSED const VkAllocationCallbacks *alloc)
{
}

VKAPI_ATTR void VKAPI_CALL
kk_UpdateIndirectExecutionSetPipelineEXT(
   UNUSED VkDevice device, UNUSED VkIndirectExecutionSetEXT set,
   UNUSED uint32_t count,
   UNUSED const VkWriteIndirectExecutionSetPipelineEXT *writes)
{
}

VKAPI_ATTR void VKAPI_CALL
kk_UpdateIndirectExecutionSetShaderEXT(
   UNUSED VkDevice device, UNUSED VkIndirectExecutionSetEXT set,
   UNUSED uint32_t count,
   UNUSED const VkWriteIndirectExecutionSetShaderEXT *writes)
{
}

VKAPI_ATTR void VKAPI_CALL
kk_GetGeneratedCommandsMemoryRequirementsEXT(
   VkDevice device,
   UNUSED const VkGeneratedCommandsMemoryRequirementsInfoEXT *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   /* Nothing is kept there, but some programs do not take a size of 0. The
    * memory backs a buffer, so what a buffer can have will do. */
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = 16,
      .alignment = 16,
      .memoryTypeBits = BITFIELD_MASK(pdev->mem_type_count) &
                        ~(pdev->pageless_types | pdev->sparse_types),
   };
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPreprocessGeneratedCommandsEXT(
   UNUSED VkCommandBuffer commandBuffer,
   UNUSED const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo,
   UNUSED VkCommandBuffer stateCommandBuffer)
{
}

enum kk_dgc_action {
   KK_DGC_DISPATCH,
   KK_DGC_DRAW,
   KK_DGC_DRAW_INDEXED,
   KK_DGC_DRAW_MESH,
};

static uint32_t
kk_dgc_draw_size(enum kk_dgc_action action)
{
   switch (action) {
   case KK_DGC_DISPATCH: return sizeof(VkDispatchIndirectCommand);
   case KK_DGC_DRAW: return sizeof(VkDrawIndirectCommand);
   case KK_DGC_DRAW_INDEXED: return sizeof(VkDrawIndexedIndirectCommand);
   case KK_DGC_DRAW_MESH: return sizeof(VkDrawMeshTasksIndirectCommandEXT);
   }
   UNREACHABLE("a layout has one of these");
}

static void
kk_dgc_add_vertex_buffers(struct kk_cmd_buffer *cmd,
                          const struct vk_indirect_command_layout *layout,
                          struct libkk_dgc_info *info)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   uint32_t src_el[LIBKK_DGC_MAX_VBUFS];
   const uint32_t bindings = kk_dgc_vertex_buffers(layout, src_el);

   u_foreach_bit(b, bindings) {
      info->strides[info->stride_count++] = (struct libkk_dgc_stride){
         .src_el = src_el[b],
         .dst_el = KK_DGC_ROOT_EL(draw.buffer_strides) + b,
      };
   }

   /* As kk_flush_dynamic_state gives the attributes their slots */
   uint32_t slot = 0;
   u_foreach_bit(a, vs->info.vs.attribs_read) {
      const struct vk_vertex_attribute_state *attr = &dyn->vi->attributes[a];
      if ((dyn->vi->attributes_valid & BITFIELD_BIT(a)) &&
          (bindings & BITFIELD_BIT(attr->binding))) {
         info->attribs[info->attrib_count++] = (struct libkk_dgc_attrib){
            .src_el = src_el[attr->binding],
            .offset_B = attr->offset,
            .size_B = util_format_get_blocksize(
               vk_format_to_pipe_format(attr->format)),
            .base_el = KK_DGC_ROOT_EL(draw.attrib_base) + slot * 2,
            .clamp_el = KK_DGC_ROOT_EL(draw.attrib_clamps) + slot,
         };
      }
      slot++;
   }
}

/* Writes the root tables and indirect commands of `count` sequences, visible
 * to whatever reads them next. */
static void
kk_dgc_prepare(struct kk_cmd_buffer *cmd, struct libkk_dgc_info *info,
               const struct vk_indirect_command_layout *layout, uint32_t count,
               uint64_t heap)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_ptr info_ptr = kk_pool_upload(cmd, info, sizeof(*info), 8u);
   if (unlikely(!info_ptr.gpu))
      return;

   mtl_compute_encoder *enc = cs_get_compute(cmd);

   /* A barrier recorded in a render pass does not reach the kernels' stage, so
    * they wait here for what the draws would have waited for. */
   enum mtl_stages before = 0;
   static const enum mtl_stages readers[] = {
      MTL_STAGE_DISPATCH, MTL_STAGE_VERTEX, MTL_STAGE_OBJECTS, MTL_STAGE_MESH};
   for (uint32_t i = 0; i < ARRAY_SIZE(readers); i++)
      before |= cmd->barrier.chained_stages[mtl_stage_to_index(readers[i])];
   before &= kk_enabled_stages(dev);
   if (before) {
      mtl_barrier_after_queue_stages(enc, before, MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      enum mtl_stages used = before & mtl_compute_used_stages(enc);
      if (used)
         mtl_barrier_after_encoder_stages(enc, used, MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   libkk_dgc_sequences(cmd, kk_grid_1d(count), true, info_ptr.gpu);

   if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB)) {
      mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      libkk_dgc_indices(cmd, kk_grid_1d(1024u * count), true,
                        info->stream + layout->index_src_offset_B, info->draws,
                        heap, info->stream_stride_el, info->first_sequence,
                        layout->index_mode_is_dx,
                        cmd->vk.dynamic_graphics_state.ia.primitive_restart_enable);
   }

   mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   mtl_barrier_after_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                            kk_enabled_stages(dev),
                            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

static void
kk_dgc_dispatches(struct kk_cmd_buffer *cmd, const struct libkk_dgc_info *info,
                  uint32_t root_size, uint32_t count)
{
   struct kk_shader *cs = cmd->state.shaders[MESA_SHADER_COMPUTE];
   mtl_compute_encoder *enc = cs_get_compute(cmd);

   /* The kernels left their own pipeline */
   mtl_compute_set_pipeline_state(enc, cs->pipeline.cs);
   for (uint32_t i = 0; i < count; i++) {
      kk_cmd_bind_root_to_argument_table(cmd,
                                         info->roots + (uint64_t)i * root_size);
      mtl_dispatch_threadgroups_with_indirect_buffer(
         enc, info->draws + (uint64_t)i * sizeof(VkDispatchIndirectCommand),
         cs->info.cs.local_size);
   }
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}

static void
kk_dgc_draws(struct kk_cmd_buffer *cmd, const struct libkk_dgc_info *info,
             enum kk_dgc_action action, uint32_t root_size, uint32_t count)
{
   VkCommandBuffer handle = kk_cmd_buffer_to_handle(cmd);
   struct kk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   const uint32_t draw_size = kk_dgc_draw_size(action);

   for (uint32_t i = 0; i < count; i++) {
      const VkDrawIndirect2InfoKHR draw = {
         .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
         .addressRange = {
            .address = info->draws + (uint64_t)i * draw_size,
            .size = draw_size,
            .stride = draw_size,
         },
         .drawCount = 1,
      };

      desc->root_override = info->roots + (uint64_t)i * root_size;
      desc->root.addr = desc->root_override;
      kk_cmd_bind_root_to_argument_table(cmd, desc->root_override);

      if (action == KK_DGC_DRAW)
         kk_CmdDrawIndirect2KHR(handle, &draw);
      else if (action == KK_DGC_DRAW_INDEXED)
         kk_CmdDrawIndexedIndirect2KHR(handle, &draw);
#if KK_REMOTE
      else
         kk_CmdDrawMeshTasksIndirect2EXT(handle, &draw);
#endif
   }
   desc->root_override = 0;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdExecuteGeneratedCommandsEXT(
   VkCommandBuffer commandBuffer, UNUSED VkBool32 isPreprocessed,
   const VkGeneratedCommandsInfoEXT *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_indirect_command_layout, layout,
                  pInfo->indirectCommandsLayout);

   if (pInfo->maxSequenceCount == 0)
      return;

   enum kk_dgc_action action;
   uint32_t draw_offset_B = layout->draw_src_offset_B;
   if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_DISPATCH)) {
      action = KK_DGC_DISPATCH;
      draw_offset_B = layout->dispatch_src_offset_B;
   } else if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_DRAW)) {
      action = KK_DGC_DRAW;
   } else if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_DRAW_INDEXED)) {
      action = KK_DGC_DRAW_INDEXED;
   } else if (KK_REMOTE &&
              (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_DRAW_MESH))) {
      action = KK_DGC_DRAW_MESH;
   } else {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const bool compute = action == KK_DGC_DISPATCH;
   const bool own_indices = action == KK_DGC_DRAW_INDEXED &&
                            (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_IB));
   struct kk_descriptor_state *desc = kk_get_descriptors_state(
      cmd, compute ? VK_PIPELINE_BIND_POINT_COMPUTE
                   : VK_PIPELINE_BIND_POINT_GRAPHICS);

   if (compute) {
      memset(desc->root.cs.base_group, 0, sizeof(desc->root.cs.base_group));
      desc->root_dirty = true;
      kk_flush_compute_state(cmd);
   } else {
      /* A shader may have no root table yet that this one could copy */
      desc->root_dirty = true;
      kk_flush_gfx_state(cmd);
   }
   if (unlikely(!desc->root.addr))
      return;

   /* The kernel must not read past what the flush above uploaded */
   const uint32_t root_size =
      kk_root_bytes(cmd, compute ? VK_PIPELINE_BIND_POINT_COMPUTE
                                 : VK_PIPELINE_BIND_POINT_GRAPHICS);

   struct libkk_dgc_info info = {
      .stream = pInfo->indirectAddress,
      .base_root = desc->root.addr,
      .count = pInfo->sequenceCountAddress,
      .stream_stride_el = layout->stride / 4,
      .root_stride_el = root_size / 4,
      .draw_src_el = draw_offset_B / 4,
      .draw_size_el = kk_dgc_draw_size(action) / 4,
      .sequence_index_dst_el = LIBKK_DGC_NONE,
   };

   /* The kernel applies the condition, so the commands need not again */
   const struct kk_conditional_rendering_state cond = cmd->state.cond_render;
   if (cond.enabled) {
      info.predicate = cond.address;
      info.predicate_inverted = cond.inverted;
      cmd->state.cond_render.enabled = false;
   }

   info.push_count = kk_dgc_push_runs(layout, KK_DGC_ROOT_EL(push), info.push);
   if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_SI))
      info.sequence_index_dst_el =
         KK_DGC_ROOT_EL(push) + layout->si_layout.dst_offset_B / 4;

   if (layout->n_vb_layouts && cmd->state.shaders[MESA_SHADER_VERTEX])
      kk_dgc_add_vertex_buffers(cmd, layout, &info);

   /* The heap's indices are 32 bits wide, and the kernel turned restarts into
    * that width's */
   uint64_t heap = 0;
   uint32_t batch = KK_DGC_BATCH;
   uint32_t *restart_index =
      &cmd->vk.dynamic_graphics_state.ia.primitive_restart_index;
   const uint32_t old_restart_index = *restart_index;
   __typeof__(cmd->state.gfx.index) old_index = cmd->state.gfx.index;
   if (own_indices) {
      /* From the start of the heap, also behind a draw or a call like this one in
       * the same render pass: kk_heap ends the pass and waits for its vertices
       * before it frees what they had. Without that the heap would fill up over
       * the calls, and draws it has no room for are dropped. */
      cmd->uses_heap = false;
      heap = kk_heap(cmd);
      if (unlikely(!heap))
         goto out;
      cmd->state.gfx.index.gpu = kk_heap_indices(cmd);
      cmd->state.gfx.index.bytes_per_index = sizeof(uint32_t);
      *restart_index = UINT32_MAX;

      /* The indices of a batch stay until its last draw, and the heap is free
       * again for the next batch. A draw whose own kernels take memory from it,
       * too, has a batch to itself. */
      if (kk_indexed_draws_use_heap(cmd))
         batch = 1;
      cmd->keeps_heap = true;
   }

   for (uint32_t first = 0; first < pInfo->maxSequenceCount;
        first += batch) {
      const uint32_t count = MIN2(pInfo->maxSequenceCount - first, batch);
      struct kk_ptr roots = kk_pool_alloc_gpu(cmd, count * root_size, 16u);
      struct kk_ptr draws =
         kk_pool_alloc_gpu(cmd, count * kk_dgc_draw_size(action), 16u);
      if (unlikely(!roots.gpu || !draws.gpu))
         break;

      if (own_indices && first) {
         cmd->uses_heap = false;
         heap = kk_heap(cmd);
      }

      info.first_sequence = first;
      info.roots = roots.gpu;
      info.draws = draws.gpu;
      kk_dgc_prepare(cmd, &info, layout, count, heap);

      if (compute)
         kk_dgc_dispatches(cmd, &info, root_size, count);
      else
         kk_dgc_draws(cmd, &info, action, root_size, count);
   }

out:
   cmd->keeps_heap = false;
   cmd->state.gfx.index = old_index;
   *restart_index = old_restart_index;
   cmd->state.cond_render = cond;
   desc->root_dirty = true;
}
