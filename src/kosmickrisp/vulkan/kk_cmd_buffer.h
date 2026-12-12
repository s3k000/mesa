/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_CMD_BUFFER_H
#define KK_CMD_BUFFER_H 1

#include "kk_private.h"

#include "kk_descriptor_set.h"
#include "kk_image.h"
#include "kk_pass_profile.h"
#include "kk_nir_lower_vbo.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kosmickrisp/libkk/kk_query.h"

#include "util/u_dynarray.h"

#include "vk_command_buffer.h"

#include <stdio.h>

struct kk_query_pool;
#if KK_SPARSE_R64
struct kk_cmd_buffer;
void kk_clear_sparse_r64(struct kk_cmd_buffer *cmd, const struct kk_image *image,
                         const VkClearColorValue *value, uint32_t count,
                         const VkImageSubresourceRange *ranges);
#endif

/* Core pipeline statistics are ordered by VkQueryPipelineStatisticFlagBits.
 * The two EXT_mesh_shader counters travel with per-draw data. */
#define KK_STAT_COUNT 11
#define KK_STAT(name) (ffs(VK_QUERY_PIPELINE_STATISTIC_##name##_BIT) - 1)

struct kk_root_descriptor_table {
   uint64_t addr;

   union {
      struct {
         /* Vertex input state */
         uint32_t buffer_strides[KK_MAX_VBUFS];
         uint64_t attrib_base[KK_MAX_ATTRIBS];
         uint32_t attrib_clamps[KK_MAX_ATTRIBS];

         float blend_constant[4];
         float clip_z_coeff;

         float viewport_z_range[KK_MAX_VIEWPORTS * 2];
         bool emulate_depth_clamp;
         bool emulate_viewport_z;
      } draw;
      struct {
         uint32_t base_group[3];
      } cs;
   };

   /* Client push constants */
   uint8_t push[KK_MAX_PUSH_SIZE];

   /* Descriptor set base addresses */
   uint64_t sets[KK_MAX_SETS];

   /* Dynamic buffer bindings */
   struct kk_buffer_address dynamic_buffers[KK_MAX_DYNAMIC_BUFFERS];

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[KK_MAX_SETS];

   /* Device-wide locks for compute buffer atomics, when enabled. */
   uint64_t atomic_locks;
   uint64_t statistics[KK_STAT_COUNT];
};

struct kk_descriptor_state {
   bool root_dirty;
   struct kk_root_descriptor_table root;

   uint32_t set_sizes[KK_MAX_SETS];
   struct kk_descriptor_set *sets[KK_MAX_SETS];

   uint32_t push_dirty;
   struct kk_push_descriptor_set *push[KK_MAX_SETS];
};

#if KK_PVG
#include "kosmickrisp/bridge/pvg/pvg_render.h"

static inline void
kk_pvg_flush_descriptor_uses(struct kk_descriptor_state *desc, void *encoder,
                             uint32_t vs_sets_mask, uint32_t fs_sets_mask)
{
   pvg_encoder_set_bound_tracking(encoder);
   uint32_t used_sets_mask = vs_sets_mask | fs_sets_mask;
   u_foreach_bit(s, used_sets_mask) {
      uint8_t stages = ((vs_sets_mask & BITFIELD_BIT(s)) ? 1u : 0u) |
                       ((fs_sets_mask & BITFIELD_BIT(s)) ? 2u : 0u);
      if (desc->sets[s]) {
         kk_descriptor_set_emit_pvg_uses(desc->sets[s], encoder, stages);
      } else if (desc->push[s]) {
         struct kk_push_descriptor_set *push = desc->push[s];
         if (push->pvg_use_all) {
            pvg_encoder_set_use_all(encoder);
            return;
         }
         if (push->pvg_rw_id_count)
            pvg_encoder_use_rw_resource_ids(encoder, push->pvg_rw_ids,
                                            push->pvg_rw_id_count);
         if (stages & 1u)
            pvg_encoder_use_vs_resource_ids(encoder, push->pvg_ids,
                                            push->pvg_id_count);
         else
            pvg_encoder_use_resource_ids(encoder, push->pvg_ids,
                                         push->pvg_id_count);
      }
   }
}
#endif

struct kk_per_draw_data {
   uint32_t draw_id;
   uint32_t index_size;
   /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
   uint64_t vertex_outputs;

   /* Address of vertex param buffer if geom/tess is used, else 0 */
   uint64_t vertex_params;

   /* Address of tessellation param buffer if tessellation used, else 0 */
   uint64_t tess_params;

   uint64_t base_vertex_addr;
   uint64_t base_instance_addr;

   /* Address of geometry param buffer if a GS is used, else 0 */
   uint64_t geometry_params;

   /* Whether the last vertex of a primitive is its provoking vertex */
   uint32_t provoking_last;

   /* The vertex stream of a GS that is rasterized */
   uint32_t rasterization_stream;

   /* Poly's pre-GS pass is for capture. Application shader statistics
    * are counted separately, so its counter writes go to a sink. */
   uint64_t stat_sink;
   /* Task compute pass and its paired object groups. */
   uint64_t mesh_records;
   uint64_t mesh_grid_addr;
   uint32_t mesh_batch_start;
   uint32_t mesh_spill_size;
   uint64_t mesh_spill;
   uint32_t mesh_view_index;
   uint32_t mesh_tile_base;
   uint64_t task_invocations;
   uint64_t mesh_invocations;
   uint64_t mesh_primitives;
};

struct kk_attachment {
   VkRenderingAttachmentFlagsKHR flags;
   VkFormat vk_format;
   struct kk_image_view *iview;

   VkResolveModeFlagBits resolve_mode;
   struct kk_image_view *resolve_iview;

   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkClearValue clear_value;
};

struct kk_rendering_state {
   VkRenderingFlagBits flags;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   uint32_t samples;

   uint32_t color_att_count;
   struct kk_attachment color_att[KK_MAX_RTS];
   uint8_t color_map[KK_MAX_RTS];
   struct kk_attachment depth_att;
   struct kk_attachment stencil_att;
   struct kk_attachment fsr_att;

   bool ms_bresenham_lines;
   /* Barrier tracking to understand if we need to split render passes. */
   bool write_available;
   bool ds_write_available;
   bool storage_write_available;
   bool sample_locations_enable;
   uint32_t sample_locations_count;
   VkSampleLocationEXT sample_locations[KK_MAX_SAMPLES];
   bool force_attachment_store;
   bool rendering_to_whole_framebuffer;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum kk_dirty {
   KK_DIRTY_VB = BITFIELD_BIT(0),
   KK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
};

struct kk_graphics_state {
   struct kk_rendering_state render;
   struct kk_descriptor_state descriptors;
   struct kk_per_draw_data per_draw_data;
   /* Retained for subsequent task batches in this command buffer. */
   uint64_t mesh_record_buffer;
   uint32_t mesh_record_capacity;
   uint64_t mesh_spill_buffer;
   uint32_t mesh_spill_capacity;

   mtl_depth_stencil_state *depth_stencil_state;
   mtl_render_pass_descriptor *render_pass_descriptor;
   bool is_depth_stencil_dynamic;
   bool is_cull_front_and_back;
   bool need_to_start_render_pass;

   enum kk_dirty dirty;
   uint32_t pipeline_sample_count;

   struct {
      enum mtl_visibility_result_mode mode;

      /* If enabled, index of the current occlusion query in the occlusion heap.
       * There can only be one active at a time (hardware constraint).
       */
      uint32_t index;
#if KK_REMOTE
      /* Queries begun in the render encoder `enc`: under Kosmodrom Metal
       * kept no more than 16384 visibility results of one pass, so the pass
       * is restarted before that. */
      const void *enc;
      uint32_t enc_queries;
      /* The page of the device's table of occlusion queries that is the
       * pass descriptor's visibility buffer: Metal writes a result only
       * below 256 KiB from that buffer's start. */
      const struct kk_bo *page;
#endif
   } occlusion;

   /* Index buffer */
   struct {
      struct kk_addr_range gpu;
      uint8_t bytes_per_index;
      uint64_t null_addr;
   } index;

   /* Vertex buffers */
   struct {
      struct kk_addr_range addr_range[KK_MAX_VBUFS];
   } vb;

   /* Tessellation state */
   struct {
      /* Grid buffer for when the draw is indirect */
      struct kk_ptr indirect_ptr;
      uint64_t out_draws_addr;
      struct kk_tess_info info;
      enum mesa_prim prim;
   } tess;

   /* Rasterization draw of the GS output */
   struct {
      struct kk_addr_range index;
      uint32_t index_count;
      uint32_t instance_count;
   } gs;

   /* Transform feedback */
   struct {
      /* Between vkCmdBeginTransformFeedbackEXT and its end */
      bool active;
      struct kk_addr_range buffers[KK_MAX_XFB_BUFFERS];
      /* While active: a word for each buffer, how many bytes of it are
       * written. The pre-GS kernel of each draw reads and advances them. */
      uint64_t offsets;
      /* Four words of zero, in the place of the offsets while not active,
       * and words nothing reads, for counters no query asks for */
      uint64_t zeros;
      uint64_t sink;
      /* For each vertex stream the reports of the query that is active on
       * it: primitives written, then primitives needed. 0 with none. */
      uint64_t query[KK_MAX_XFB_BUFFERS];
   } xfb;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
};

struct kk_compute_state {
   struct kk_descriptor_state descriptors;
};

struct kk_conditional_rendering_state {
   uint64_t address;
   bool inverted;
   bool enabled;
};

struct kk_encoder;

struct kk_uploader {
   /** List of kk_cmd_bo */
   struct list_head bos;

   /* Current addresses */
   struct kk_bo *bo;
   uint32_t offset;
};

/* A pending resolve of one timestamp counter-heap entry into a query pool BO.
 * Recorded by vkCmdWriteTimestamp2 and flushed on the GPU timeline at cs_end. */
struct kk_ts_resolve {
   mtl_counter_heap *heap;
   uint32_t index;
   uint64_t dst_addr;
};

struct kk_ts_stage_entry {
   mtl_counter_heap *heap;
   enum mtl_render_stages stage;
   uint32_t index;
};

struct kk_cmd_buffer {
   struct vk_command_buffer vk;

   struct {
      mtl_command_allocator *allocator;
      mtl_command_buffer *cmd_buf;
      mtl_render_encoder *render;
      mtl_compute_encoder *compute;
   } metal;
   /* Pending timestamp resolves (struct kk_ts_resolve), flushed at cs_end. */
   struct util_dynarray ts_resolves;
   /* Timestamps already sampled by the current render encoder. (struct
    * kk_ts_stage_entry). */
   struct util_dynarray ts_stage_map;
   /* Deferred writes due to being mid render encoder */
   struct util_dynarray post_render_writes;

   void *drawable;
   mtl_argument_table *argument_table;

   struct {
      struct kk_graphics_state gfx;
      struct kk_compute_state cs;
      struct kk_conditional_rendering_state cond_render;
      struct kk_shader *shaders[MESA_SHADER_MESH_STAGES];
      /* Address of the binding 0 for when compute dispatches modify it.
       * We are trying to be nice to ourselves. */
      uint64_t root_addr;
      /* Only tracks graphics shaders since compute is always bound for now. */
      uint32_t dirty_shaders;
   } state;

   struct kk_uploader uploader;

   /* Scratch pageless GPU-only upload chunk for large per-draw allocations */
   struct kk_bo *gpu_bo;
   uint32_t gpu_offset;

   /* Owned large BOs */
   struct util_dynarray large_bos;

   /* Does the command buffer use the geometry heap? */
   bool uses_heap;
   /* True while inside kk_meta_begin .. kk_meta_end. */
   bool in_meta;
   /* Primary dispatch saves a second copy only for guest-side replay. */
   bool enqueue_for_replay;
   bool simultaneous_use;
   mtl_shared_event *mesh_replay_event;
   uint64_t mesh_replay_value;
   /* Native Metal must re-record on resubmission. Remote streams are reusable. */
   bool submitted;

   /* Linux remote only. Keep the parked encoder outside metal.render
    * until the next compatible Vulkan render pass starts. */
   struct {
      bool enabled;
      const struct vk_image *image;
      mtl_render_encoder *pending;
      bool joined;
      unsigned starts, joins;
   } merge;
   struct kk_pass_profile *profile;
   bool multi_draws;
   uint16_t small_draw_limit;
   uint16_t small_capacity[4];
   uint64_t small_indices[4]; /* per recording, owned by the uploader */
};

VK_DEFINE_HANDLE_CASTS(kk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops kk_cmd_buffer_ops;

static inline struct kk_device *
kk_cmd_buffer_device(struct kk_cmd_buffer *cmd)
{
   return (struct kk_device *)cmd->vk.base.device;
}

static inline struct kk_cmd_pool *
kk_cmd_buffer_pool(struct kk_cmd_buffer *cmd)
{
   return (struct kk_cmd_pool *)cmd->vk.pool;
}

static inline struct kk_descriptor_state *
kk_get_descriptors_state(struct kk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmd->state.cs.descriptors;
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void cs_start_render(struct kk_cmd_buffer *cmd);
void cs_begin_render_pass(struct kk_cmd_buffer *cmd,
                          const struct vk_image *candidate);
mtl_render_encoder *cs_get_render(struct kk_cmd_buffer *cmd);
mtl_compute_encoder *cs_get_compute(struct kk_cmd_buffer *cmd);
void cs_suspend_render(struct kk_cmd_buffer *cmd);
void kk_set_view_mask(mtl_render_encoder *encoder, uint32_t view_mask);
void cs_end(struct kk_cmd_buffer *cmd);

static inline void
kk_break_render_chain(struct kk_cmd_buffer *cmd)
{
   kk_pass_interrupt(cmd->profile, KK_PASS_cut_other);
   if (cmd->merge.pending)
      cs_end(cmd);
   cmd->merge.image = NULL;
}
void kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd,
                                        uint64_t addr);

static void
kk_cmd_buffer_dirty_all_gfx(struct kk_cmd_buffer *cmd)
{
   /* Ensure we flush all graphics state */
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
   cmd->state.dirty_shaders = ~0u;
   cmd->state.gfx.dirty = ~0u;
   cmd->state.gfx.descriptors.root_dirty = true;

   /* We just flushed out the heap use. If we want to use it again, we'll need
    * to queue a free for it again.
    */
   cmd->uses_heap = false;
}

void kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd);

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil);

void kk_meta_resolve_rendering(struct kk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

struct kk_ptr kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size,
                            uint32_t alignment);

struct kk_ptr kk_pool_alloc_gpu(struct kk_cmd_buffer *cmd, uint32_t size,
                                uint32_t alignment);

struct kk_ptr kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data,
                             uint32_t size, uint32_t alignment);

uint64_t kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);

void kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                          struct kk_descriptor_state *desc);

void kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool force_store);

bool kk_attachment_do_renderpass_resolve(const struct kk_attachment *attachment,
                                         bool rendering_to_whole_framebuffer,
                                         VkImageAspectFlags aspect);

enum kk_grid_mode {
   KK_GRID_DIRECT = 0u,
   KK_GRID_INDIRECT,
   /* Thread counts, then threadgroup size, like poly's grids */
   KK_GRID_INDIRECT_LOCAL,
};
struct kk_grid {
   enum kk_grid_mode mode;
   union {
      struct mtl_size size;
      uint64_t addr;
   };
};

static struct kk_grid
kk_grid_3d(uint32_t x, uint32_t y, uint32_t z)
{
   return (struct kk_grid){
      .mode = KK_GRID_DIRECT,
      .size = {x, y, z},
   };
}

static struct kk_grid
kk_grid_2d(uint32_t x, uint32_t y)
{
   return kk_grid_3d(x, y, 1u);
}

static struct kk_grid
kk_grid_1d(uint32_t x)
{
   return kk_grid_3d(x, 1u, 1u);
}

static struct kk_grid
kk_grid_indirect(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT,
      .addr = addr,
   };
}

static struct kk_grid
kk_grid_indirect_local(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT_LOCAL,
      .addr = addr,
   };
}

static bool
kk_grid_is_indirect(struct kk_grid grid)
{
   return grid.mode != KK_GRID_DIRECT;
}

void kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                         bool pre_gfx, enum libkk_program idx, void *data,
                         size_t data_size);

#define MESA_DISPATCH_PRECOMP kk_dispatch_precomp

void kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write);

void kk_cmd_buffer_set_label(struct kk_cmd_buffer *cb, const char *label);

#endif
