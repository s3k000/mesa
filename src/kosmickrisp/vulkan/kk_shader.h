/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_SHADER_H
#define KK_SHADER_H 1

#include "kk_device_memory.h"
#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_format.h"

#include "poly/nir/poly_nir.h"

#include "vk_pipeline_cache.h"

#include "vk_shader.h"

struct kk_cmd_buffer;

struct kk_tess_info {
   uint8_t mode;
   uint8_t spacing;
   bool points;
   bool ccw;
};
static_assert(sizeof(struct kk_tess_info) == 4, "packed");

static struct kk_tess_info
kk_tess_info_merge(struct kk_tess_info a, struct kk_tess_info b)
{
   static_assert(TESS_PRIMITIVE_UNSPECIFIED == 0, "zero state");
   static_assert(TESS_SPACING_UNSPECIFIED == 0, "zero state");

   /* Just merge by OR'ing the raw bits */
   uint32_t x, y;
   memcpy(&x, &a, sizeof(x));
   memcpy(&y, &b, sizeof(y));

   x |= y;

   struct kk_tess_info out;
   memcpy(&out, &x, sizeof(out));
   return out;
}

struct kk_shader_info {
   mesa_shader_stage stage;
   bool uses_per_draw_data;
   bool pair_mesh_grid;
   uint32_t mesh_spill_bytes; /* One mesh workgroup, independent of task fan-out. */
   uint32_t mesh_groups_per_task;
   uint32_t mesh_record_bytes;
   uint32_t task_local_size[3];
   uint32_t mesh_local_size[3]; /* Mesh or task workgroup. */
   uint32_t payload_bytes;

   /* Required for fragment shader cull distance discards. */
   uint8_t num_cull_distances;

   /* Bitmask of descriptor sets accessed by texture/image/texel ops. */
   uint32_t used_tex_sets_mask;

   /* It writes to buffers or images, by itself and not by our lowering */
   bool writes_memory;

   /* Outputs a VS, or a TES followed by a GS, writes for the next stage */
   uint64_t outputs_written;

   union {
      /* Vertex shader is the pipeline, store all relevant data here. */
      struct {
         /* Required to know which extra states does the pipeline contain for
          * serialization. */
         uint32_t additional_stages_bits;

         uint32_t tess_local_thread_size;

         /* Data needed to start render pass and bind pipeline. */
         uint32_t attribs_read;
         uint32_t sample_count;

         /* Data needed for serialization. */
         enum mtl_primitive_topology_class topology;
         enum mtl_pixel_format rt_formats[MAX_DRAW_BUFFERS];
         enum mtl_pixel_format d_format;
         enum mtl_pixel_format s_format;
         uint32_t view_mask;
         VkCompareOp depth_compare_op;
         struct {
            uint8_t depth_fail;
            uint8_t fail;
            uint8_t pass;
            uint8_t compare;
            uint8_t compare_mask;
            uint8_t write_mask;
         } stencil_front, stencil_back;
         uint8_t color_attachment_count;
         /* The bridge of the Linux guest: blending the pipeline does, in
          * Metal's factors and operations, where the shader does not. */
         struct {
            bool enable;
            uint8_t source_rgb, destination_rgb, rgb_operation;
            uint8_t source_alpha, destination_alpha, alpha_operation;
            uint8_t write_mask; /* MTLColorWriteMask, where not the shader's */
         } blend[MAX_DRAW_BUFFERS];
         bool has_ms;
         bool has_ds;
         bool has_depth_write;
         bool has_stencil_test;

         /* The pipeline's GS as poly lowered it, when it has one. With
          * passthrough_gs it is no stage of the application's: the last
          * stage before rasterization captures transform feedback, which
          * the GS machinery does, so the pipeline got a GS that hands the
          * primitives through. */
         bool passthrough_gs;
         /* Triangles come out of it as outlines, cut and with the depth's
          * planes going on beyond the triangle (kk_nir_conservative.c). 2 with
          * several samples a pixel, in a wider viewport. */
         uint8_t conservative;
         struct poly_gs_info gs;
      } vs;

      struct {
         uint64_t tcs_per_vertex_outputs;
         uint32_t tcs_output_stride;
         uint8_t tcs_output_patch_size;
         uint8_t tcs_nr_patch_outputs;

         struct kk_tess_info info;
      } tess;

      struct poly_gs_info gs;

      struct {
         bool uses_flat_varyings;
      } fs;

      struct {
         struct mtl_size local_size;
      } cs;
   };
};

/* Threadgroup size the VS, TES and GS compute passes are compiled for and
 * dispatched with */
#define KK_POLY_WG_SIZE 64u

/* The compute passes a GS with transform feedback has beside its own: the
 * count of what each input primitive emits (only where that is not known
 * when compiling), poly's pre-GS kernel, which turns the counts into where
 * each primitive lands in the buffers, how many fit and the counters, and
 * the capture, which writes the vertices. */
enum kk_xfb_pass {
   KK_XFB_PASS_COUNT,
   KK_XFB_PASS_PRE_GS,
   KK_XFB_PASS_CAPTURE,
   KK_XFB_PASS_NUM,
};

/* Metal handles for binding. */
struct kk_pipeline_handles {
   union {
      struct {
         mtl_render_pipeline_state *render;
         /* VS, TCS, TES and the GS compute pass at most run before the render
          * pipeline. */
         mtl_compute_pipeline_state *pre_render[4];
         /* NULL where the pipeline has no such pass */
         mtl_compute_pipeline_state *xfb[KK_XFB_PASS_NUM];
         mtl_depth_stencil_state *ds_handle;
         uint32_t pre_render_count;
      } gfx;
      mtl_compute_pipeline_state *cs;
   };
};

/* A pass's attachments, or those a pipeline was built for: a bit for each
 * colour in the shader's numbering, and two more. */
#define KK_TARGET_DEPTH   BITFIELD_BIT(MAX_DRAW_BUFFERS)
#define KK_TARGET_STENCIL BITFIELD_BIT(MAX_DRAW_BUFFERS + 1)

/* The Metal pipeline again, for passes with other attachments than it names
 * (VK_EXT_dynamic_rendering_unused_attachments). Never changed once in the
 * shader's list, which only grows. */
struct kk_target_variant {
   struct kk_target_variant *next;
   uint16_t targets;
   enum mtl_pixel_format rt_formats[MAX_DRAW_BUFFERS];
   mtl_render_pipeline_state *render; /* NULL: draws nothing */
   /* The pipeline's own depth and stencil state without what is not there */
   mtl_depth_stencil_state *ds_handle;
};

struct msl_compile_data {
   /* Metal's shading language as text, or with code_size a Metal library
    * that src/air wrote. */
   char *code;
   uint32_t code_size;
   char *entrypoint_name;
   /* A compute pipeline that nobody waits for soon */
   bool later;
};

struct kk_shader {
   struct vk_shader vk;

   struct kk_pipeline_handles pipeline;
   struct kk_shader_info info;
   struct msl_compile_data msl_data[MESA_SHADER_MESH_STAGES];
   /* Compute pass of a GS. Its rasterization VS is in
    * msl_data[MESA_SHADER_GEOMETRY]. */
   struct msl_compile_data gs_main;
   /* Transform feedback passes of a GS, code NULL where there is none. */
   struct msl_compile_data gs_xfb[KK_XFB_PASS_NUM];
   bool msl_dropped;
   bool msl_stored; /* all of it, vk_pipeline_cache_read_stored() has it */
   uint32_t msl_packed[MESA_SHADER_MESH_STAGES]; /* bytes the code has unpacked */
   uint16_t targets; /* KK_TARGET_* and colours the pipeline names */
   struct kk_target_variant *variants;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_shader, vk.base, VkShaderEXT,
                               VK_OBJECT_TYPE_SHADER_EXT);

extern const struct vk_device_shader_ops kk_device_shader_ops;

static inline nir_address_format
kk_buffer_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness)
{
   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED:
      return nir_address_format_64bit_global_32bit_offset;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2:
      return nir_address_format_64bit_bounded_global;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

#if KK_RAY_QUERY
bool kk_nir_lower_rq_addresses(nir_shader *nir);
#endif

bool
kk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool lower_2d_views_of_3d,
                         uint32_t *used_tex_sets_mask_out);

/* KK_WORKAROUND_18 */
bool kk_nir_add_device_barrier_workaround(nir_shader *nir);

bool kk_nir_needs_mesh_grid(nir_shader *task, bool check_grid);
#define KK_MESH_BATCH_BYTES (64u << 20)
/* A flattened object launch still has a 16-bit X dimension. Leave
 * smaller, unsliced grids in their original three dimensions. */
static inline uint32_t
kk_mesh_tile_groups(uint32_t bound, uint32_t group_bytes)
{
   if (!group_bytes || group_bytes > KK_MESH_BATCH_BYTES ||
       bound <= KK_MESH_BATCH_BYTES / group_bytes)
      return 0;
   return MIN2(65535u, KK_MESH_BATCH_BYTES / group_bytes);
}

nir_shader *kk_nir_mesh_prepass(nir_shader *task, nir_shader *mesh,
                                unsigned *record_bytes, unsigned tile_groups);
bool kk_nir_pair_mesh_grid(nir_shader *task, nir_shader *mesh);
void kk_nir_mesh_batches(nir_shader *shader, unsigned stride);
void kk_nir_mesh_queries(nir_shader *shader, bool paired);
struct nir_builder;
void kk_nir_statistics(nir_shader *s);
void kk_nir_count_coarse_fragments(nir_block *body);
void kk_nir_add_stat(struct nir_builder *b, nir_def *addr, nir_def *lo, nir_def *hi);
bool kk_nir_link_mesh_distances(nir_shader *mesh, nir_shader *fs);
uint32_t kk_nir_pack_mesh_outputs(nir_shader *task, nir_shader *mesh, nir_shader *fs,
                                  unsigned *groups_per_task);
struct kk_mesh_assembly;
void kk_nir_assemble_mesh_outputs(nir_shader *mesh, nir_shader *fs,
                                  struct kk_mesh_assembly *a, nir_def *base);
uint32_t kk_nir_spill_mesh_outputs(nir_shader *task, nir_shader *mesh, nir_shader *fs,
                                   bool primitive, bool interpolated, bool basis,
                                   const uint8_t widths[32],
                                   struct kk_mesh_assembly *assembly, unsigned assembly_bytes,
                                   unsigned *groups_per_task);
bool kk_nir_lower_poly(struct nir_shader *nir);
bool kk_nir_lower_null_images(nir_shader *nir);

/* DenormFlushToZero of 32-bit floats, to run before any optimization. */
bool kk_nir_lower_denorm_flush(nir_shader *nir);
bool kk_nir_fence_interlock(nir_shader *nir);
bool kk_nir_write_once_a_pixel(nir_shader *nir, bool reads_coverage);
bool kk_nir_conservative(nir_shader *gs, nir_shader *fs, uint32_t flags, bool dynamic_clip, bool dynamic_lines,
                         bool last_provokes, bool has_depth);

bool kk_nir_lower_textures(nir_shader *nir);

bool kk_nir_lower_vs_multiview(nir_shader *nir, uint32_t view_mask);
void kk_nir_mesh_multiview(nir_shader *nir, uint32_t view_mask);
bool kk_nir_lower_fs_multiview(nir_shader *nir, uint32_t view_mask);

/* Indicates that the sampler should be overridden to clamp to 0 instead of 1 */
#define KK_TEXTURE_FLAG_CLAMP_TO_0 (1 << 0)

bool kk_nir_lower_custom_border(nir_shader *nir);
bool kk_nir_lower_image_view_min_lod(nir_shader *nir);

VkResult kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                               const VkAllocationCallbacks *alloc,
                               struct kk_shader **shader_out);

struct kk_rendering_state;
/* The variant for a pass whose `bound` is not the shader's `targets`. */
const struct kk_target_variant *
kk_shader_target_variant(struct kk_device *dev, struct kk_shader *shader,
                         const struct kk_rendering_state *render);

void kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd,
                                struct kk_shader *shader);

#if KK_RAY_QUERY && KK_AIR
struct spirv_to_nir_options
kk_rt_spirv_options(const struct vk_pipeline_robustness_state *rs);

void kk_rt_lower_stage_descriptors(
   struct kk_device *dev, nir_shader *nir,
   const struct vk_pipeline_robustness_state *rs, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts,
   uint32_t *used_tex_sets_mask_out);

VkResult kk_compile_nir_compute_pso(struct kk_device *dev, nir_shader *nir,
                                    bool ray_query, bool later,
                                    mtl_compute_pipeline_state **pipe_out);
#endif

#endif /* KK_SHADER_H */
