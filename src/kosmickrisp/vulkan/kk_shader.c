/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"
#include "kosmickrisp/libkk/kk_conservative.h"

#if KK_RAY_QUERY
#include "kk_acceleration.h"
#endif
#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#if KK_AIR
#include "kk_air.h"
#include "nir_to_air.h"
#endif
#if KK_METAL
#include "kk_mtl_archive.h"
#endif
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_format.h"
#include "kk_instance.h"
#include "kk_nir_lower_vbo.h"
#include "kk_image_view.h"
#include "kk_physical_device.h"
#include "kk_sampler.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_queue.h"
#endif
#include "kosmickrisp/bridge/ns_process_info.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#include "kosmickrisp/compiler/nir_to_msl.h"
#if KK_PVG
#include "kosmickrisp/bridge/pvg/pvg_waits.h"
#endif

#include "nir_builder.h"
#include "nir_deref.h"
#include "nir_lower_blend.h"

#include "poly/nir/poly_nir.h"

#include "kk_xfb.h"

#include "util/compress.h"

#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"

static const nir_shader_compiler_options *
kk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs)
{
   return &kk_nir_options;
}

static const struct vk_pipeline_robustness_state rs_all_supported = {
   .uniform_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .storage_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

static struct spirv_to_nir_options
kk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     UNUSED mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;
   return (struct spirv_to_nir_options){
      .environment = NIR_SPIRV_VULKAN,
      .ssbo_addr_format = kk_buffer_addr_format(rs->storage_buffers),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .constant_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = kk_buffer_addr_format(rs->uniform_buffers),
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = KK_MIN_SSBO_ALIGNMENT,
      .min_ubo_alignment = KK_MIN_UBO_ALIGNMENT,
   };
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless);

static bool
kk_lower_mesh_inner_indirect_store(nir_builder *b, nir_intrinsic_instr *intr,
                                   UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref || !nir_deref_mode_is(deref, nir_var_shader_out))
      return false;

   nir_deref_path path;
   nir_deref_path_init(&path, deref, NULL);
   if (path.path[0]->deref_type != nir_deref_type_var ||
       !path.path[1] || path.path[1]->deref_type != nir_deref_type_array) {
      nir_deref_path_finish(&path);
      return false;
   }

   unsigned split = 0;
   for (unsigned i = 2; path.path[i]; ++i) {
      if (path.path[i]->deref_type == nir_deref_type_array &&
          !nir_src_is_const(path.path[i]->arr.index)) {
         split = i;
         break;
      }
   }
   if (!split || !glsl_type_is_array(path.path[split - 1]->type)) {
      nir_deref_path_finish(&path);
      return false;
   }
   for (unsigned j = split + 1; path.path[j]; ++j) {
      if (path.path[j]->deref_type != nir_deref_type_struct &&
          path.path[j]->deref_type != nir_deref_type_array) {
         nir_deref_path_finish(&path);
         return false;
      }
   }

   unsigned len = glsl_get_length(path.path[split - 1]->type);
   if (!len) {
      nir_deref_path_finish(&path);
      return false;
   }
   nir_def *idx = path.path[split]->arr.index.ssa;
   nir_def *val = intr->src[1].ssa;
   unsigned wrmask = nir_intrinsic_write_mask(intr);
   enum gl_access_qualifier access = nir_intrinsic_access(intr);

   b->cursor = nir_before_instr(&intr->instr);
   for (unsigned k = 0; k < len; ++k) {
      nir_push_if(b, nir_ieq_imm(b, idx, k));
      nir_deref_instr *cur =
         nir_build_deref_array_imm(b, path.path[split - 1], k);
      for (unsigned j = split + 1; path.path[j]; ++j) {
         nir_deref_instr *d = path.path[j];
         if (d->deref_type == nir_deref_type_struct)
            cur = nir_build_deref_struct(b, cur, d->strct.index);
         else
            cur = nir_build_deref_array(b, cur, d->arr.index.ssa);
      }
      nir_store_deref_with_access(b, cur, val, wrmask, access);
      nir_pop_if(b, NULL);
   }
   nir_instr_remove(&intr->instr);
   nir_deref_path_finish(&path);
   return true;
}

/* Metal counts a mesh thread's position in the grid from the object that
 * launched it, and the driver launches one object per mesh workgroup, or
 * splits and pairs a grid. Vulkan's ID follows from the workgroup's, which
 * the grid passes rewrite to the application's. So this has to run before
 * any of them. */
static bool
kk_lower_mesh_global_id(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global_invocation_id)
      return false;

   const uint16_t *size = b->shader->info.workgroup_size;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *first = nir_imul(b, nir_load_workgroup_id(b),
                             nir_imm_ivec3(b, size[0], size[1], size[2]));
   nir_def *id = nir_iadd(b, first, nir_load_local_invocation_id(b));
   nir_def_replace(&intr->def, nir_u2uN(b, id, intr->def.bit_size));
   return true;
}

static void
kk_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                  UNUSED const struct vk_pipeline_robustness_state *rs)
{
   struct kk_physical_device *pdev =
      container_of(vk_pdev, struct kk_physical_device, vk);
   struct kk_instance *instance = kk_physical_device_instance(pdev);

   NIR_PASS(_, nir, kk_nir_lower_denorm_flush);
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, kk_nir_fence_interlock);

   /* Gather info before preprocess_nir but after some general lowering, so
    * inputs_read and system_values_read are accurately set.
    */
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   /* Lower mesh outputs to indexed per-vertex/per-primitive intrinsics
    * before msl_preprocess_nir so its indirect deref pass does not explode
    * dynamic vertex/primitive output arrays into 256-leaf if-else trees. */
   if (nir->info.stage == MESA_SHADER_MESH) {
      NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
      NIR_PASS(_, nir, nir_lower_returns);
      NIR_PASS(_, nir, nir_inline_functions);
      NIR_PASS(_, nir, nir_opt_deref);
      nir_remove_non_entrypoints(nir);

      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
      NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
      NIR_PASS(_, nir, nir_split_per_member_structs);
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_memcpy);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_deref);

      if (instance->drirc.misc.position_always_invariant)
         NIR_PASS(_, nir, nir_propagate_invariant, true);

      NIR_PASS(_, nir, nir_lower_array_deref_of_vec, nir_var_shader_out, NULL,
               nir_lower_direct_array_deref_of_vec_load |
               nir_lower_indirect_array_deref_of_vec_load |
               nir_lower_direct_array_deref_of_vec_store |
               nir_lower_indirect_array_deref_of_vec_store);
      bool lowered;
      do {
         lowered = false;
         NIR_PASS(lowered, nir, nir_shader_intrinsics_pass,
                  kk_lower_mesh_inner_indirect_store, nir_metadata_none, NULL);
      } while (lowered);
      NIR_PASS(_, nir, nir_lower_io, nir_var_shader_out, type_size_vec4,
               nir_lower_io_lower_64bit_to_32);
   }

   msl_preprocess_nir(nir);

   if (instance->drirc.misc.position_always_invariant)
      NIR_PASS(_, nir, nir_propagate_invariant, true);

   /* Cannot be part of msl_preprocess_nir since clc does not expose
    * has_base_workgroup_id */
   nir_lower_compute_system_values_options csv_options = {
      .has_base_global_invocation_id = 0,
      .has_base_workgroup_id = nir->info.stage == MESA_SHADER_COMPUTE,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);

   if (nir->info.stage == MESA_SHADER_TASK || nir->info.stage == MESA_SHADER_MESH)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_lower_mesh_global_id,
               nir_metadata_control_flow, NULL);
}

enum kk_provoking {
   KK_PROVOKING_FIRST,
   KK_PROVOKING_LAST,
   KK_PROVOKING_DYNAMIC,
};

static enum kk_provoking
kk_provoking_vertex(const struct vk_graphics_pipeline_state *state)
{
   if (!state || !state->rs ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX))
      return KK_PROVOKING_DYNAMIC;
   return state->rs->provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
             ? KK_PROVOKING_LAST
             : KK_PROVOKING_FIRST;
}

static bool
kk_pixel_interlock_msaa(void)
{
   return debug_get_bool_option("KK_PIXEL_INTERLOCK_MSAA", false);
}

/* Whether the pipeline's triangles are drawn wherever they touch a pixel. A
 * wireframe is not. */
static bool
kk_is_conservative(const struct vk_graphics_pipeline_state *state)
{
   return state && state->rs &&
          state->rs->conservative_mode == VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT &&
          (state->rs->polygon_mode == VK_POLYGON_MODE_FILL ||
           BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE));
}

static bool
has_static_depth_stencil_state(const struct vk_graphics_pipeline_state *state)
{
   if (!state->ds)
      return false;

   return !(
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK));
}

enum kk_feature_key {
   KK_FEAT_CUSTOM_BORDER = BITFIELD_BIT(0),
   KK_FEAT_NULL_DESCRIPTOR = BITFIELD_BIT(1),
   KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED = BITFIELD_BIT(2),
   KK_FEAT_2D_VIEW_OF_3D = BITFIELD_BIT(3),
};

static enum kk_feature_key
kk_make_feature_key(const struct vk_features *feats,
                    const struct kk_physical_device *pdev)
{
   enum kk_feature_key key = 0;
   if (KK_SHADER_2D_VIEW_OF_3D && feats->image2DViewOf3D)
      key |= KK_FEAT_2D_VIEW_OF_3D;
   if (feats->customBorderColors)
      key |= KK_FEAT_CUSTOM_BORDER;
   if (feats->nullDescriptor)
      key |= KK_FEAT_NULL_DESCRIPTOR;
   /* Emulated in shader on M5 and below */
   if (feats->minLod && pdev->info.gpu_apple_family < 11)
      key |= KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED;
   return key;
}

/* Adds one value to the key. A copy of a scalar, so no padding byte of a
 * struct and nothing of the stack around it gets in. */
#define KK_HASH(ctx, v)                                                        \
   do {                                                                        \
      __typeof__(v) _kk_hash_v = (v);                                          \
      _mesa_blake3_update((ctx), &_kk_hash_v, sizeof(_kk_hash_v));             \
   } while (0)

/* Everything a graphics pipeline's shaders and its Metal pipeline are made
 * from, value by value.
 *
 * Two reasons it is not a copy of the common state structs:
 * - Those structs have padding, and the common code fills them on the stack
 *   with designated initializers, which need not clear it. A key with those
 *   bytes in it differs from one run of a program to the next, so a shader
 *   on disk is never found again, and two equal pipelines in one run need
 *   not share one.
 * - The vertex shader holds the whole Metal pipeline (attachment formats,
 *   blending, depth and stencil, sample count, topology class), and a
 *   pipeline with no fragment shader gets one made from this state. So all
 *   of it belongs in the key whichever stages the pipeline has, and every
 *   value the Metal pipeline or the lowering reads is here.
 */
static void
kk_hash_graphics_state(struct vk_physical_device *device,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *enabled_features,
                       VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct kk_physical_device *pdev =
      container_of(device, struct kk_physical_device, vk);

   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);
   struct mesa_blake3 *c = &blake3_ctx;

   KK_HASH(c, (uint32_t)stages);

   if (state != NULL) {
      KK_HASH(c, state->ia != NULL);
      if (state->ia)
         KK_HASH(c, (uint32_t)state->ia->primitive_topology);

      KK_HASH(c, state->vi != NULL);
      if (state->vi) {
         const struct vk_vertex_input_state *vi = state->vi;
         KK_HASH(c, vi->bindings_valid);
         KK_HASH(c, vi->attributes_valid);
         u_foreach_bit(b, vi->bindings_valid) {
            KK_HASH(c, vi->bindings[b].stride);
            KK_HASH(c, vi->bindings[b].input_rate);
            KK_HASH(c, vi->bindings[b].divisor);
         }
         u_foreach_bit(a, vi->attributes_valid) {
            KK_HASH(c, vi->attributes[a].binding);
            KK_HASH(c, (uint32_t)vi->attributes[a].format);
            KK_HASH(c, vi->attributes[a].offset);
         }
      }

      KK_HASH(c, state->rp != NULL);
      if (state->rp) {
         const struct vk_render_pass_state *rp = state->rp;
         KK_HASH(c, rp->color_attachment_count);
         for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++)
            KK_HASH(c, (uint32_t)rp->color_attachment_formats[i]);
         KK_HASH(c, (uint32_t)rp->depth_attachment_format);
         KK_HASH(c, (uint32_t)rp->stencil_attachment_format);
      }

      KK_HASH(c, state->cal != NULL);
      if (state->cal) {
         for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++)
            KK_HASH(c, state->cal->color_map[i]);
      }

      KK_HASH(c, state->ial != NULL);
      if (state->ial) {
         for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++)
            KK_HASH(c, state->ial->color_map[i]);
         KK_HASH(c, state->ial->color_attachment_count);
         KK_HASH(c, state->ial->depth_att);
         KK_HASH(c, state->ial->stencil_att);
      }
      KK_HASH(c, (bool)BITSET_TEST(state->dynamic,
                                   MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP));

      const bool static_ds = has_static_depth_stencil_state(state);
      KK_HASH(c, static_ds);
      KK_HASH(c, state->ds != NULL);
      if (state->ds) {
         const struct vk_depth_stencil_state *ds = state->ds;
         KK_HASH(c, ds->depth.test_enable);
         KK_HASH(c, ds->depth.write_enable);
         KK_HASH(c, (uint32_t)ds->depth.compare_op);
         KK_HASH(c, ds->depth.bounds_test.enable);
         KK_HASH(c, ds->stencil.test_enable);
         KK_HASH(c, ds->stencil.write_enable);
         const struct vk_stencil_test_face_state *faces[2] = {
            &ds->stencil.front, &ds->stencil.back};
         for (uint32_t f = 0; f < 2; f++) {
            KK_HASH(c, faces[f]->op.fail);
            KK_HASH(c, faces[f]->op.pass);
            KK_HASH(c, faces[f]->op.depth_fail);
            KK_HASH(c, faces[f]->op.compare);
            KK_HASH(c, faces[f]->compare_mask);
            KK_HASH(c, faces[f]->write_mask);
         }
      }

      KK_HASH(c, state->cb != NULL);
      if (state->cb) {
         const struct vk_color_blend_state *cb = state->cb;
         KK_HASH(c, cb->logic_op_enable);
         KK_HASH(c, cb->logic_op);
         KK_HASH(c, cb->attachment_count);
         KK_HASH(c, cb->color_write_enables);
         for (uint32_t i = 0; i < cb->attachment_count; i++) {
            const struct vk_color_blend_attachment_state *att =
               &cb->attachments[i];
            KK_HASH(c, att->blend_enable);
            KK_HASH(c, att->src_color_blend_factor);
            KK_HASH(c, att->dst_color_blend_factor);
            KK_HASH(c, att->src_alpha_blend_factor);
            KK_HASH(c, att->dst_alpha_blend_factor);
            KK_HASH(c, att->write_mask);
            KK_HASH(c, (uint32_t)att->color_blend_op);
            KK_HASH(c, (uint32_t)att->alpha_blend_op);
            KK_HASH(c, att->src_premultiplied);
            KK_HASH(c, att->dst_premultiplied);
            KK_HASH(c, (uint32_t)att->blend_overlap);
            KK_HASH(c, att->clamp_results);
         }
         for (uint32_t i = 0; i < 4; i++)
            KK_HASH(c, cb->blend_constants[i]);
      }

      KK_HASH(c, state->ms != NULL);
      if (state->ms) {
         const struct vk_multisample_state *ms = state->ms;
         KK_HASH(c, ms->rasterization_samples);
         KK_HASH(c, ms->sample_shading_enable);
         KK_HASH(c, ms->min_sample_shading);
         KK_HASH(c, ms->sample_mask);
         KK_HASH(c, ms->alpha_to_coverage_enable);
         KK_HASH(c, ms->alpha_to_one_enable);
      }

      KK_HASH(c, state->rs != NULL);
      if (state->rs) {
         KK_HASH(c, state->rs->depth_clamp_enable);
         KK_HASH(c, (uint32_t)state->rs->depth_clip_enable);
         KK_HASH(c, (uint32_t)state->rs->conservative_mode);
         if (state->rs->conservative_mode == VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT) {
            KK_HASH(c, (uint32_t)state->rs->polygon_mode);
            KK_HASH(c, (uint32_t)kk_provoking_vertex(state));
            KK_HASH(c, state->vp != NULL && state->vp->depth_clip_negative_one_to_one);
            KK_HASH(c, (bool)BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE));
            KK_HASH(c, (bool)BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE));
         }
      }
      KK_HASH(c, (bool)BITSET_TEST(state->dynamic,
                                   MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE));
      KK_HASH(c, (bool)BITSET_TEST(state->dynamic,
                                   MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE));

      KK_HASH(c, state->mv != NULL);
      if (state->mv)
         KK_HASH(c, state->mv->view_mask);

      /* A mesh shader writes its indices in the provoking vertex's order
       * (kk_lower_mesh_provoking). The other stages leave it to the draw. */
      if (stages & VK_SHADER_STAGE_MESH_BIT_EXT)
         KK_HASH(c, (uint32_t)kk_provoking_vertex(state));
   }

   KK_HASH(c, (uint32_t)kk_make_feature_key(enabled_features, pdev));
   KK_HASH(c, pdev->write_masks);
   KK_HASH(c, kk_pixel_interlock_msaa());

   _mesa_blake3_final(&blake3_ctx, blake3_out);
}

#undef KK_HASH

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state, uint32_t set, uint32_t binding,
                        uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct kk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->array_size - 1);

   const struct kk_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   return sampler && sampler->vk.ycbcr_conversion
             ? &sampler->vk.ycbcr_conversion->state
             : NULL;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static bool
kk_nir_swizzle_fragment_output(nir_builder *b, nir_intrinsic_instr *intrin,
                               void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output &&
       intrin->intrinsic != nir_intrinsic_load_output)
      return false;

   unsigned slot = nir_intrinsic_io_semantics(intrin).location;
   if (slot < FRAG_RESULT_DATA0)
      return false;

   const struct vk_graphics_pipeline_state *state =
      (const struct vk_graphics_pipeline_state *)data;
   VkFormat vk_format =
      state->rp->color_attachment_formats[slot - FRAG_RESULT_DATA0];
   if (vk_format == VK_FORMAT_UNDEFINED)
      return false;

   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const struct kk_va_format *supported_format = kk_get_va_format(format);

   /* Check if we have to apply any swizzle */
   if (!supported_format->is_native) {
      unsigned channel_unswizzle[] = {
         supported_format->unswizzle.red, supported_format->unswizzle.green,
         supported_format->unswizzle.blue, supported_format->unswizzle.alpha};

      if (intrin->intrinsic == nir_intrinsic_store_output) {
         unsigned channel_swizzle[4] = {0u};
         for (uint32_t i = 0u; i < 4; ++i)
            channel_swizzle[channel_unswizzle[i]] = i;

         b->cursor = nir_before_instr(&intrin->instr);
         nir_def *to_replace = intrin->src[0].ssa;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_swizzle,
                                         to_replace->num_components);
         nir_src_rewrite(&intrin->src[0], swizzled);
      } else {
         b->cursor = nir_after_instr(&intrin->instr);
         nir_def *to_replace = &intrin->def;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_unswizzle,
                                         to_replace->num_components);
         nir_def_rewrite_uses_after(to_replace, swizzled);
      }
      return true;
   }

   return false;
}

static bool
kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled)
{
   bool dyn_clamp =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);
   bool dyn_clip =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE);

   /* If rasterization state is null, clamp must be dynamic, and clip must be
    * inverted from clamp if not also dynamic. Thus, they cannot match unless
    * both are dynamic. */
   if (!state->rs)
      return dyn_clamp && dyn_clip;

   /* If clip is static and inverted from clamp, they can never be the same */
   if (!dyn_clip &&
       state->rs->depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP)
      return false;

   /* Need to account for:
    * - Both are dynamic
    * - Both are static and match the desired value
    * - One is dynamic and the other is static and matches the desired value
    */
   bool static_clamp_match = state->rs->depth_clamp_enable == enabled;
   bool static_clip_match =
      vk_rasterization_state_depth_clip_enable(state->rs) == enabled;
   return (dyn_clamp || static_clamp_match) && (dyn_clip || static_clip_match);
}

static void
kk_lower_vs_vbo(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
                const struct vk_pipeline_robustness_state *rs)
{
   assert(!(nir->info.inputs_read & BITFIELD64_MASK(VERT_ATTRIB_GENERIC0)) &&
          "Fixed-function attributes not used in Vulkan");
   NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
   /* the shader_out portion of this is load-bearing even for tess eval */
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   struct kk_attribute attributes[KK_MAX_ATTRIBS] = {};
   uint64_t attribs_read = nir->info.inputs_read >> VERT_ATTRIB_GENERIC0;
   u_foreach_bit(i, state->vi->attributes_valid) {
      const struct vk_vertex_attribute_state *attr = &state->vi->attributes[i];
      assert(state->vi->bindings_valid & BITFIELD_BIT(attr->binding));
      const struct vk_vertex_binding_state *binding =
         &state->vi->bindings[attr->binding];

      /* nir_assign_io_var_locations compacts vertex inputs, eliminating
       * unused inputs. We need to do the same here to match the locations.
       */
      unsigned slot = util_bitcount64(attribs_read & BITFIELD_MASK(i));
      attributes[slot].divisor = binding->divisor;
      attributes[slot].binding = attr->binding;
      attributes[slot].format = vk_format_to_pipe_format(attr->format);
      attributes[slot].buf = attr->binding;
      attributes[slot].instanced =
         binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   }
   bool robustness2 =
      rs->vertex_inputs ==
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
   NIR_PASS(_, nir, kk_nir_lower_vbo, attributes, robustness2);
}

/* Lowering for the stage which ends up as the vertex stage on hardware */
static void
kk_lower_hw_vs(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
               bool is_point)
{
   if (is_point)
      NIR_PASS(_, nir, msl_ensure_vertex_point_size_output);
   else
      nir_shader_intrinsics_pass(nir, msl_nir_vs_remove_point_size_write,
                                 nir_metadata_control_flow, NULL);

   NIR_PASS(_, nir, msl_ensure_vertex_position_output);
   NIR_PASS(_, nir, nir_lower_clip_halfz_dynamic);

   /* In any situation where both clip and clamp can be disabled, we need to
    * add viewport Z transform emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, false))
      NIR_PASS(_, nir, msl_nir_lower_vs_disabled_depth_clamp_clip);

   NIR_PASS(_, nir, msl_nir_vs_io_types);
}

static inline uint8_t
kk_get_logical_color_att_index(const struct vk_graphics_pipeline_state *state,
                               uint8_t i)
{
   return (state->cal) ? state->cal->color_map[i] : i;
}

#if KK_PVG
/* MTLBlendFactor for a VkBlendFactor, or -1 for one the pipeline is not
 * given here: the constant colour and the second source. */
static int
kk_mtl_blend_factor(VkBlendFactor factor)
{
   switch (factor) {
   case VK_BLEND_FACTOR_ZERO: return 0;
   case VK_BLEND_FACTOR_ONE: return 1;
   case VK_BLEND_FACTOR_SRC_COLOR: return 2;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return 3;
   case VK_BLEND_FACTOR_SRC_ALPHA: return 4;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return 5;
   case VK_BLEND_FACTOR_DST_COLOR: return 6;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: return 7;
   case VK_BLEND_FACTOR_DST_ALPHA: return 8;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return 9;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return 10;
   default: return -1;
   }
}

/* MTLBlendOperation for a VkBlendOp, or -1. */
static int
kk_mtl_blend_operation(VkBlendOp op)
{
   switch (op) {
   case VK_BLEND_OP_ADD: return 0;
   case VK_BLEND_OP_SUBTRACT: return 1;
   case VK_BLEND_OP_REVERSE_SUBTRACT: return 2;
   case VK_BLEND_OP_MIN: return 3;
   case VK_BLEND_OP_MAX: return 4;
   default: return -1;
   }
}
#endif

/* Whether the pipeline leaves channels of attachment i unwritten in place of the
 * fragment shader, which would have to read the attachment for it, for every
 * sample: no logic operation, and the format's channels where Metal has them. */
static bool
kk_pipeline_masks(const struct kk_physical_device *pdev,
                  const struct vk_graphics_pipeline_state *state, uint32_t i)
{
   if (!pdev->write_masks || !state->cb || state->cb->logic_op_enable ||
       i >= state->cb->attachment_count || i >= state->rp->color_attachment_count)
      return false;
   const struct vk_color_blend_attachment_state *att = &state->cb->attachments[i];
   const VkFormat format = state->rp->color_attachment_formats[i];
   return att->write_mask != 0xf && format != VK_FORMAT_UNDEFINED &&
          (!att->blend_enable || att->color_blend_op < VK_BLEND_OP_ZERO_EXT) &&
          kk_get_va_format(vk_format_to_pipe_format(format))->is_native;
}

static uint8_t
kk_mtl_write_mask(VkColorComponentFlags mask)
{
   return (mask & VK_COLOR_COMPONENT_R_BIT ? 8 : 0) | (mask & VK_COLOR_COMPONENT_G_BIT ? 4 : 0) |
          (mask & VK_COLOR_COMPONENT_B_BIT ? 2 : 0) | (mask & VK_COLOR_COMPONENT_A_BIT ? 1 : 0);
}

/* Whether the pipeline blends attachment i in place of the fragment shader:
 * on the bridge of the Linux guest, for blending on, all four channels
 * written or the pipeline's mask, no logic operation, and factors and operations Metal's pipeline
 * has. src/air does not read an attachment in a shader yet. */
static bool
kk_pipeline_blends(const struct kk_physical_device *pdev,
                   const struct vk_graphics_pipeline_state *state, uint32_t i,
                   uint8_t mtl[6])
{
#if KK_PVG
   if (!state->cb || state->cb->logic_op_enable ||
       i >= state->cb->attachment_count)
      return false;
   const struct vk_color_blend_attachment_state *att =
      &state->cb->attachments[i];
   if (!att->blend_enable || (att->write_mask != 0xf && !kk_pipeline_masks(pdev, state, i)) ||
       att->color_blend_op >= VK_BLEND_OP_ZERO_EXT)
      return false;
   int v[6] = {
      kk_mtl_blend_factor(att->src_color_blend_factor),
      kk_mtl_blend_factor(att->dst_color_blend_factor),
      kk_mtl_blend_operation(att->color_blend_op),
      kk_mtl_blend_factor(att->src_alpha_blend_factor),
      kk_mtl_blend_factor(att->dst_alpha_blend_factor),
      kk_mtl_blend_operation(att->alpha_blend_op),
   };
   for (unsigned k = 0; k < 6; k++) {
      if (v[k] < 0)
         return false;
      if (mtl)
         mtl[k] = v[k];
   }
   return true;
#else
   return false;
#endif
}

static void
kk_lower_fs_blend(const struct kk_physical_device *pdev, nir_shader *nir,
                  const struct vk_graphics_pipeline_state *state)
{
   nir_lower_blend_options opts = {
      .scalar_blend_const = false,
      .logicop_enable = state->cb->logic_op_enable,
      .logicop_func = vk_logic_op_to_pipe(state->cb->logic_op),
   };

   static_assert(ARRAY_SIZE(opts.rt) == 8, "max RTs out of sync");
   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      opts.rt[i].format = PIPE_FORMAT_NONE;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
         continue;
      }

      nir_lower_blend_rt *rt = &opts.rt[logical_index];

      /* Left to the pipeline: no lowering for this attachment. */
      const struct vk_color_blend_attachment_state *att =
         &state->cb->attachments[i];
      if (kk_pipeline_blends(pdev, state, i, NULL) ||
          (!att->blend_enable && kk_pipeline_masks(pdev, state, i)))
         continue;

      rt->format =
         vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      rt->colormask = att->write_mask;

      if (!att->blend_enable) {
         rt->rgb.src_factor = rt->alpha.src_factor = PIPE_BLENDFACTOR_ONE;
         rt->rgb.dst_factor = rt->alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;
         rt->rgb.func = rt->alpha.func = PIPE_BLEND_ADD;
      } else if (att->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         rt->advanced_blend = true;
         rt->blend_mode = vk_advanced_blend_op_to_pipe(att->color_blend_op);
         rt->src_premultiplied = att->src_premultiplied;
         rt->dst_premultiplied = att->dst_premultiplied;
         rt->overlap = vk_blend_overlap_to_pipe(att->blend_overlap);

         /* Unused by runtime and not supported */
         assert(!att->clamp_results);
      } else {
         rt->rgb.src_factor =
            vk_blend_factor_to_pipe(att->src_color_blend_factor);
         rt->rgb.dst_factor =
            vk_blend_factor_to_pipe(att->dst_color_blend_factor);
         rt->rgb.func = vk_blend_op_to_pipe(att->color_blend_op);

         rt->alpha.src_factor =
            vk_blend_factor_to_pipe(att->src_alpha_blend_factor);
         rt->alpha.dst_factor =
            vk_blend_factor_to_pipe(att->dst_alpha_blend_factor);
         rt->alpha.func = vk_blend_op_to_pipe(att->alpha_blend_op);
      }
   }
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_lower_blend, &opts);
}

static bool
lower_subpass_dim(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
   else
      return false;

   return true;
}

static bool
kk_fs_reads_coverage(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_sample_mask_in)
               return true;
   return false;
}

static void
kk_lower_fs(struct kk_device *dev, nir_shader *nir,
            const struct vk_graphics_pipeline_state *state)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   nir->info.fs.uses_sample_shading |=
      state->ms && state->ms->sample_shading_enable;

   /* Blending in the shader sets it too, which is not the program's wish. */
   const bool per_sample = nir->info.fs.uses_sample_shading;
   const bool reads_coverage = kk_fs_reads_coverage(nir);

   /* Must be lowered before blending */
   if (state->ms) {
      NIR_PASS(_, nir, msl_nir_lower_multisample_alpha,
               state->ms->alpha_to_coverage_enable,
               state->ms->alpha_to_one_enable);
   }

   /* msl_nir_lower_sample_shading needs to go before blending since
    * nir_lower_blend will always set uses_sample_shading to true if there's any
    * output read. I believe we do not need to lower it always, that is why it
    * goes here but need to double check. */
   if (nir->info.fs.uses_sample_shading)
      NIR_PASS(_, nir, msl_nir_lower_sample_shading);

   if (state->cb)
      kk_lower_fs_blend(pdev, nir, state);

   enum pipe_format rts[MAX_DRAW_BUFFERS] = {PIPE_FORMAT_NONE};
   const struct vk_render_pass_state *rp = state->rp;
   for (uint32_t i = 0u; i < rp->color_attachment_count; ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         rts[logical_index] =
            vk_format_to_pipe_format(rp->color_attachment_formats[i]);
      }
   }

   NIR_PASS(_, nir, msl_nir_fs_force_output_signedness, rts);

   if (state->rp->depth_attachment_format == VK_FORMAT_UNDEFINED ||
       nir->info.fs.early_fragment_tests) {
      NIR_PASS(_, nir, msl_nir_fs_remove_depth_write);
   }

   /* In any situation where both clip and clamp can be enabled, we need to
    * add clamp emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, true))
      NIR_PASS(_, nir, msl_nir_lower_fs_combined_depth_clamp_clip);

   /* Input attachments are treated as 2D textures. Fixes sampler dimension */
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_subpass_dim, nir_metadata_all,
            NULL);

   /* Swizzle non-native formats' outputs */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_nir_swizzle_fragment_output,
            nir_metadata_control_flow, (void *)state);

   NIR_PASS(_, nir, msl_nir_fs_io_types);

   if (state->ms && state->ms->rasterization_samples &&
       state->ms->sample_mask != UINT16_MAX) {

      /* KK_WORKAROUND_7 */
      if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(7))) {
         if (!nir->info.fs.early_fragment_tests) {
            nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
            nir_builder b = nir_builder_at(nir_after_impl(entrypoint));

            nir_def *sample_id = nir_load_sample_id(&b);
            nir_def *sample_bit = nir_ishl(&b, nir_imm_int(&b, 1), sample_id);
            nir_def *sample_mask_bit =
               nir_iand(&b, nir_load_sample_mask_in(&b), sample_bit);
            nir_discard_if(&b, nir_ieq_imm(&b, sample_mask_bit, 0u));
         }
      }
      NIR_PASS(_, nir, msl_lower_static_sample_mask, state->ms->sample_mask);
   }
   /* Check https://github.com/KhronosGroup/Vulkan-Portability/issues/54 for
    * explanation on why we need this. */
   else if (nir->info.fs.needs_full_quad_helper_invocations ||
            nir->info.fs.needs_coarse_quad_helper_invocations) {
      struct kk_physical_device *pdev = kk_device_physical(dev);

      /* Metal by default merges triangles which results in incorrect edges, see
       * mentioned issue above. The issue is that if we disable them through
       * writing to the sample mask, then derivatives are broken for multisample
       * rendering in M1 and M2 with macOS 26. This bug is fixed in macOS 27.
       *
       * This is why we are choosing the lesser evil which is incorrect edges
       * for multisampled rendering. Since CTS does not have tests for the edge
       * case with multisample, we get a clean run. This does not mean we are
       * Vulkan conformant with macOS26 for M1 and M2.
       */
      bool ms_bug_present = !ns_is_os_version_at_least(27, 0, 0) &&
                            (pdev->info.gpu_apple_family == 7 ||
                             pdev->info.gpu_apple_family == 8) &&
                            state->ms && state->ms->rasterization_samples > 1;
      if (!ms_bug_present)
         NIR_PASS(_, nir, msl_disable_triangle_merge);
   }

   if (!per_sample && state->ms && state->ms->rasterization_samples > 1)
      NIR_PASS(_, nir, kk_nir_write_once_a_pixel, reads_coverage);

   /* KK_WORKAROUND_5 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(5)))
      NIR_PASS(_, nir, msl_nir_fake_guard_for_discards);
   /* KK_WORKAROUND_4 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(4))) {
      NIR_PASS(_, nir, nir_lower_helper_writes, true);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
   }
}

static bool
kk_fs_reads_ds_input_attachment(const nir_shader *nir, uint32_t depth_att,
                                uint32_t stencil_att, bool indices_known)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_image_deref_depth_input_attachment_load:
            case nir_intrinsic_image_deref_stencil_input_attachment_load:
               return true;
            case nir_intrinsic_image_deref_input_attachment_load: {
               if (!indices_known || !nir_src_is_const(intr->src[3]))
                  return true;
               const uint32_t idx =
                  nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[3]);
               if (idx == depth_att || idx == stencil_att)
                  return true;
               break;
            }
            default:
               break;
            }
         }
      }
   }

   return false;
}

static bool
kk_fs_needs_forced_depth_write(const nir_shader *nir,
                               const struct vk_graphics_pipeline_state *state)
{
   const struct vk_input_attachment_location_state *ial = state->ial;
   if (ial == NULL)
      return false;

   const bool has_depth_ia =
      state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->depth_att != MESA_VK_ATTACHMENT_NO_INDEX;
   const bool has_stencil_ia =
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->stencil_att != MESA_VK_ATTACHMENT_NO_INDEX;

   if (!has_depth_ia && !has_stencil_ia)
      return false;

   if (has_static_depth_stencil_state(state)) {
      const struct vk_depth_stencil_state *ds = state->ds;

      const bool writes_depth =
         has_depth_ia && ds->depth.test_enable && ds->depth.write_enable;
      const bool writes_stencil =
         has_stencil_ia && ds->stencil.test_enable &&
         ds->stencil.write_enable &&
         (ds->stencil.front.write_mask | ds->stencil.back.write_mask);

      if (!writes_depth && !writes_stencil)
         return false;
   }

   const uint32_t depth_att =
      has_depth_ia ? ial->depth_att : NIR_VARIABLE_NO_INDEX;
   const uint32_t stencil_att =
      has_stencil_ia ? ial->stencil_att : NIR_VARIABLE_NO_INDEX;

   const bool indices_known =
      !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);

   return kk_fs_reads_ds_input_attachment(nir, depth_att, stencil_att,
                                          indices_known);
}

#if KK_REMOTE && !defined(_WIN32)
static bool
kk_keep_atomic(const nir_instr *instr, const void *data)
{
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_global_atomic ||
       intr->def.bit_size != 32)
      return true;

   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   return op != nir_atomic_op_fmin && op != nir_atomic_op_fmax;
}
#endif

#if KK_REMOTE && KK_AIR
/* The object stage consumes the last 16 bytes of threadgroup memory for
 * its dispatch grid. Move a single aligned block to unused object data.
 * Atomic accesses stay in threadgroup memory, which may require swapping
 * the last block into an earlier slot.
 */
#define KK_TASK_SHARED_NATIVE (32768u - 16u)

struct task_spill {
   unsigned slot;
   unsigned payload_base;
};

static bool
task_shared_atomic(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      return true;
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
      return nir_intrinsic_access(intr) & ACCESS_ATOMIC;
   default:
      return false;
   }
}

static nir_def *
remap_native_shared(nir_builder *b, nir_def *addr, unsigned slot)
{
   if (slot == KK_TASK_SHARED_NATIVE)
      return addr;

   nir_def *moved = nir_iadd_imm(b, addr, (int)slot - (int)KK_TASK_SHARED_NATIVE);
   return nir_bcsel(b, nir_uge_imm(b, addr, KK_TASK_SHARED_NATIVE), moved, addr);
}

static bool
spill_task_shared(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct task_spill *spill = data;
   if (intr->intrinsic == nir_intrinsic_barrier) {
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (modes & nir_var_mem_shared)
         nir_intrinsic_set_memory_modes(intr, modes | nir_var_mem_task_payload);
      return modes & nir_var_mem_shared;
   }
   const bool store = intr->intrinsic == nir_intrinsic_store_shared;
   if (task_shared_atomic(intr)) {
      if (spill->slot == KK_TASK_SHARED_NATIVE)
         return false;
      b->cursor = nir_before_instr(&intr->instr);
      nir_src *src = &intr->src[store ? 1 : 0];
      nir_def *addr = nir_iadd_imm(b, src->ssa, nir_intrinsic_base(intr));
      nir_intrinsic_set_base(intr, 0);
      nir_src_rewrite(src, remap_native_shared(b, addr, spill->slot));
      if (store || intr->intrinsic == nir_intrinsic_load_shared) {
         const unsigned bits = store ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;
         nir_intrinsic_set_align(intr, bits / 8, 0);
      }
      return true;
   }

   if (!store && intr->intrinsic != nir_intrinsic_load_shared)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   const unsigned bits = store ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;
   const unsigned bytes = bits / 8;
   nir_def *offset = intr->src[store ? 1 : 0].ssa;
   nir_def *values[NIR_MAX_VEC_COMPONENTS];
   /* A vector can straddle the split. Naturally aligned scalars cannot. */
   for (unsigned i = 0; i < intr->num_components; i++) {
      if (store && !(nir_intrinsic_write_mask(intr) & BITFIELD_BIT(i)))
         continue;
      nir_def *addr = nir_iadd_imm(b, offset, nir_intrinsic_base(intr) + i * bytes);
      nir_def *v = store ? nir_channel(b, intr->src[0].ssa, i) : NULL;
      nir_def *a = NULL, *p = NULL;
      nir_def *relative = nir_iadd_imm(b, addr, -(int)spill->slot);
      nir_push_if(b, nir_uge_imm(b, relative, 16));
      addr = remap_native_shared(b, addr, spill->slot);
      if (store)
         nir_store_shared(b, v, addr, .write_mask = 1, .align_mul = bytes,
                          .access = nir_intrinsic_access(intr));
      else
         a = nir_load_shared(b, 1, bits, addr, .align_mul = bytes,
                             .access = nir_intrinsic_access(intr));
      nir_push_else(b, NULL);
      nir_def *tail = nir_iadd_imm(b, relative, spill->payload_base);
      if (store)
         nir_store_task_payload(b, v, tail, .write_mask = 1, .align_mul = bytes,
                                .access = nir_intrinsic_access(intr));
      else
         p = nir_load_task_payload(b, 1, bits, tail, .align_mul = bytes,
                                   .access = nir_intrinsic_access(intr));
      nir_pop_if(b, NULL);
      if (!store)
         values[i] = nir_if_phi(b, a, p);
   }
   if (store)
      nir_instr_remove(&intr->instr);
   else
      nir_def_replace(&intr->def, nir_vec(b, values, intr->num_components));
   return true;
}

/* Metal has no object_data atomics. Exclude every 16-byte slot an atomic
 * operation might touch, including loads and stores marked ACCESS_ATOMIC.
 * The exclusive end is evaluated at 64 bits so an unknown bound rejects
 * the transformation instead of wrapping to a small address.
 */
static bool
find_task_shared_slot(nir_shader *nir, struct hash_table *bounds,
                      struct task_spill *spill)
{
   BITSET_DECLARE(atomic_slots, 32768 / 16) = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool store = intr->intrinsic == nir_intrinsic_store_shared;
            bool memory = store || intr->intrinsic == nir_intrinsic_load_shared;
            bool atomic = task_shared_atomic(intr);
            if (!memory && !atomic)
               continue;
            unsigned bits = store ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;
            if (bits < 8 || (memory && nir_intrinsic_align(intr) < bits / 8))
               return false;
            if (atomic) {
               nir_src src = intr->src[store ? 1 : 0];
               if (nir_src_bit_size(src) != 32 ||
                   (memory && intr->num_components != 1))
                  return false;
               uint64_t base = nir_intrinsic_base(intr);
               uint64_t start = base + (nir_src_is_const(src) ? nir_src_as_uint(src) : 0);
               uint64_t end = base + nir_unsigned_upper_bound(
                  nir, bounds, nir_get_scalar(src.ssa, 0)) + bits / 8;
               if (end > 32768 || start >= end)
                  return false;
               BITSET_SET_RANGE(atomic_slots, start / 16, (end - 1) / 16);
            }
         }
      }
   }
   while (BITSET_TEST(atomic_slots, spill->slot / 16)) {
      if (!spill->slot)
         return false;
      spill->slot -= 16;
   }
   return true;
}

static bool
lower_task_shared_tail(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_TASK ||
       nir->info.shared_size <= KK_TASK_SHARED_NATIVE ||
       nir->info.shared_size > 32768 || nir->info.task_payload_size > 16)
      return false;

   struct task_spill spill = {
      .slot = KK_TASK_SHARED_NATIVE,
      .payload_base = align(nir->info.task_payload_size, 16),
   };
   struct hash_table *bounds = _mesa_pointer_hash_table_create(NULL);
   bool found = find_task_shared_slot(nir, bounds, &spill);
   _mesa_hash_table_destroy(bounds, NULL);
   if (!found)
      return false;
   nir_shader_intrinsics_pass(nir, spill_task_shared, nir_metadata_none, &spill);
   nir->info.task_payload_size = spill.payload_base + 16;
   nir->info.shared_size = KK_TASK_SHARED_NATIVE;
   return true;
}
#endif

enum kk_rate_probe {
   KK_RATE_OFF,
   KK_RATE_FIELD,
   KK_RATE_BUILTIN,
};

#if KK_REMOTE && KK_AIR
/* A mesh shader can request coarse shading even if its fragment shader
 * never reads ShadingRateKHR. Check actual stores, not unused members of
 * the primitive output block. Mesh outputs may already be lowered. */
static bool
kk_mesh_writes_primitive_rate(nir_shader *mesh)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(mesh)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_per_primitive_output &&
             nir_intrinsic_io_semantics(intr).location ==
                VARYING_SLOT_PRIMITIVE_SHADING_RATE)
            return true;
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_variable *var = nir_intrinsic_get_var(intr, 0);
         if (var && var->data.mode == nir_var_shader_out &&
             var->data.per_primitive &&
             var->data.location == VARYING_SLOT_PRIMITIVE_SHADING_RATE)
            return true;
      }
   }
   return false;
}
#endif

static bool
kk_lower_nir(struct kk_device *dev, nir_shader *nir, bool emulated_stage,
             const struct vk_pipeline_robustness_state *rs,
             uint32_t set_layout_count,
             struct vk_descriptor_set_layout *const *set_layouts,
             const struct vk_graphics_pipeline_state *state,
             enum kk_feature_key features, uint32_t *used_tex_sets_mask_out,
             enum kk_rate_probe rate)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (nir->info.io_lowered)
      return rate == KK_RATE_OFF;

   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   /* Massage IO related variables to please Metal */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, kk_nir_lower_vs_multiview, state->mv->view_mask);

      /* kk_nir_lower_vs_multiview may create a temporary array to assign the
       * correct view index. Since we don't handle derefs, we need to get rid of
       * them. */
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, kk_nir_lower_fs_multiview, state->mv->view_mask);

      /* Run before nir_lower_input_attachments() below, which rewrites the
       * subpass loads it looks for. */
      if (kk_fs_needs_forced_depth_write(nir, state))
         NIR_PASS(_, nir, msl_ensure_depth_write);

      msl_nir_lower_input_attachments(nir, state->ial, state->cal);
   }

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion,
            &ycbcr_state);

   /* Common msl texture lowering needs to happen after ycbcr lowering and
    * before descriptor lowering. */
   NIR_PASS(_, nir, msl_lower_textures, pdev->info.gpu_apple_family < 10);

   /* Lower push constants before lower_descriptors */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            kk_buffer_addr_format(rs->storage_buffers));
#if KK_REMOTE && !defined(_WIN32)
   /* SSBOs and physical storage buffers now use global addresses, inside
    * any required bounds check. AIR lacks floating-point atomic min/max.
    * NIR retries a 32-bit compare-exchange and returns the previous value.
    */
   if (dev->vk.enabled_features.shaderBufferFloat32AtomicMinMax)
      NIR_PASS(_, nir, nir_lower_atomics, kk_keep_atomic);
#endif
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            kk_buffer_addr_format(rs->uniform_buffers));

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   if (nir->info.stage == MESA_SHADER_TASK || nir->info.stage == MESA_SHADER_MESH) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_task_payload,
               shared_var_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload,
               nir_address_format_32bit_offset);
#if KK_REMOTE && KK_AIR
      if (nir->info.stage == MESA_SHADER_TASK) {
         /* EmitMeshTasksEXT terminates even inside a loop or conditional.
          * Convert its halts to structured exits before AIR emission. Paths
          * without an emit launch an empty grid.
          */
         const nir_lower_task_shader_options options = {0};
         NIR_PASS(_, nir, nir_lower_task_shader, options);
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      }
#endif
   }

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
      /* QMD::SHARED_MEMORY_SIZE requires an alignment of 256B so it's safe to
       * align everything up to 16B so we can write whole vec4s.
       */
      nir->info.shared_size = align(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size,
               16);

      /* We need to call lower_compute_system_values again because
       * nir_zero_initialize_shared_memory generates load_invocation_id which
       * has to be lowered to load_invocation_index.
       */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   }

#if KK_REMOTE && KK_AIR
   if (nir->info.stage == MESA_SHADER_TASK &&
       nir->info.shared_size > KK_TASK_SHARED_NATIVE) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, lower_task_shared_tail);
   }
#endif

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~nir_var_function_temp);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value,
            NULL);
   nir->info.io_lowered = true;

   /* Required before kk_nir_lower_vbo so load_input intrinsics' parents are
    * load_const, otherwise the pass will complain */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   /* These passes operate on lowered IO. */
#if KK_REMOTE && KK_AIR
   if (rate != KK_RATE_OFF) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);
      nir_block *fragment_body = NULL;
      if (!air_nir_lower_primitive_rate(nir, true, rate == KK_RATE_FIELD, &fragment_body)) {
         fprintf(stderr, "kk: unsupported primitive rate probe in %s\n",
                 _mesa_shader_stage_to_string(nir->info.stage));
         if (KK_DEBUG(NIR))
            nir_print_shader(nir, stderr);
         return false;
      }
      if (fragment_body && pdev->vk.supported_features.pipelineStatisticsQuery)
         kk_nir_count_coarse_fragments(fragment_body);
      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         NIR_PASS(_, nir, msl_disable_triangle_merge);
   }
#endif
   if ((nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_TESS_EVAL) &&
       !emulated_stage) {
      bool is_point =
         nir->info.stage == MESA_SHADER_TESS_EVAL
            ? nir->info.tess.point_mode
            : state->ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      kk_lower_hw_vs(nir, state, is_point);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      kk_lower_fs(dev, nir, state);
   }

   if (features & KK_FEAT_CUSTOM_BORDER)
      NIR_PASS(_, nir, kk_nir_lower_custom_border);

   if (features & KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED)
      NIR_PASS(_, nir, kk_nir_lower_image_view_min_lod);

#if KK_RAY_QUERY
   /* Must run once before kk_nir_lower_descriptors so descriptor-backed
    * acceleration structures are still identifiable as load_vulkan_descriptor. */
   NIR_PASS(_, nir, kk_nir_lower_rq_addresses);
#endif

   /* Descriptor lowering needs to happen after lowering blend since we will
    * generate a nir_intrinsic_load_blend_const_color_rgba which gets lowered by
    * the lower descriptor pass
    */
   NIR_PASS(_, nir, kk_nir_lower_descriptors, rs, set_layout_count,
            set_layouts, features & KK_FEAT_2D_VIEW_OF_3D,
            used_tex_sets_mask_out);

   /* KK_WORKAROUND_16 - must be called after kk_nir_lower_descriptors(), which
    * lowers all image intrinsics to be bindless */
   if (rs->images ==
          VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2 &&
       !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(16)))
      NIR_PASS(_, nir, msl_lower_robustness2_images);

   /* KK_WORKAROUND_18 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(18)))
      NIR_PASS(_, nir, kk_nir_add_device_barrier_workaround);

   NIR_PASS(_, nir, kk_nir_lower_textures);

   if (features & KK_FEAT_NULL_DESCRIPTOR)
      NIR_PASS(_, nir, kk_nir_lower_null_images);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   return true;
}

static const struct vk_shader_ops kk_shader_ops;

static void
kk_msl_free(struct msl_compile_data *data)
{
   ralloc_free((void *)data->entrypoint_name);
   ralloc_free((void *)data->code);
   *data = (struct msl_compile_data){0};
}

static void
kk_shader_free_msl(struct kk_shader *shader)
{
   for (uint32_t i = 0u; i < MESA_SHADER_MESH_STAGES; ++i)
      kk_msl_free(&shader->msl_data[i]);
   kk_msl_free(&shader->gs_main);
   for (uint32_t i = 0u; i < KK_XFB_PASS_NUM; ++i)
      kk_msl_free(&shader->gs_xfb[i]);
}

static mesa_shader_stage kk_raster_stage(const struct kk_shader_info *info);

/* Where the code cannot be read back it is kept packed, if there is what to pack
 * it with. */
static void
kk_msl_pack(struct msl_compile_data *data, uint32_t *unpacked)
{
#ifdef HAVE_COMPRESSION
   const uint32_t bytes = data->code_size;
   if (!bytes)
      return;
   const size_t most = util_compress_max_compressed_len(bytes);
   char *packed = ralloc_size(NULL, most);
   const size_t size = packed ? util_compress_deflate((uint8_t *)data->code, bytes, (uint8_t *)packed, most) : 0;
   char *exact = size && size < bytes ? ralloc_memdup(NULL, packed, size) : NULL;
   ralloc_free(packed);
   if (!exact)
      return;
   ralloc_free(data->code);
   data->code = exact;
   data->code_size = size;
   *unpacked = bytes;
#endif
}

/* All but what kk_shader_target_variant() may need yet, under its lock */
static void
kk_shader_drop_msl(struct kk_device *dev, struct kk_shader *shader)
{
   struct msl_compile_data keep[MESA_SHADER_MESH_STAGES] = {0};
   if (dev->vk.enabled_features.dynamicRenderingUnusedAttachments &&
       (shader->info.stage == MESA_SHADER_VERTEX || shader->info.stage == MESA_SHADER_MESH)) {
      const mesa_shader_stage stages[] = {kk_raster_stage(&shader->info), MESA_SHADER_FRAGMENT,
                                          MESA_SHADER_TASK};
      for (uint32_t i = 0; i < ARRAY_SIZE(stages); i++) {
         keep[stages[i]] = shader->msl_data[stages[i]];
         shader->msl_data[stages[i]] = (struct msl_compile_data){0};
         kk_msl_pack(&keep[stages[i]], &shader->msl_packed[stages[i]]);
      }
   }
   kk_shader_free_msl(shader);
   memcpy(shader->msl_data, keep, sizeof(keep));
}

static void
kk_shader_destroy(struct vk_device *vk_dev, struct kk_shader *shader,
                  const VkAllocationCallbacks *pAllocator)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   struct kk_pipeline_handles *pipe = &shader->pipeline;

   if (shader->info.stage == MESA_SHADER_COMPUTE) {
      mtl_release(pipe->cs);
      pipe->cs = NULL;
   } else if (shader->info.stage == MESA_SHADER_VERTEX ||
              shader->info.stage == MESA_SHADER_MESH) {
      /* Pre-render compute pipelines. */
      for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i) {
         mtl_release(pipe->gfx.pre_render[i]);
         pipe->gfx.pre_render[i] = NULL;
      }
      pipe->gfx.pre_render_count = 0u;
      for (uint32_t i = 0u; i < KK_XFB_PASS_NUM; ++i) {
         if (pipe->gfx.xfb[i])
            mtl_release(pipe->gfx.xfb[i]);
         pipe->gfx.xfb[i] = NULL;
      }

      /* Graphics pipeline. */
      mtl_release(pipe->gfx.render);
      if (pipe->gfx.ds_handle)
         mtl_release(pipe->gfx.ds_handle);
      pipe->gfx.render = NULL;
      pipe->gfx.ds_handle = NULL;
      for (struct kk_target_variant *v = shader->variants, *next; v; v = next) {
         next = v->next;
         if (v->render)
            mtl_release(v->render);
         if (v->ds_handle)
            mtl_release(v->ds_handle);
         free(v);
      }
      shader->variants = NULL;
   }

   kk_shader_free_msl(shader);

   vk_shader_free(&dev->vk, pAllocator, &shader->vk);
}

static bool
gather_vs_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   BITSET_WORD *attribs_read = data;
   BITSET_SET(attribs_read, (io.location - VERT_ATTRIB_GENERIC0));
   return false;
}

static bool
fs_uses_flat_varying(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block_safe(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_input)
                  return true;
            }
         }
      }
   }
   return false;
}

static bool
writes_memory(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_intrinsic_writes_external_memory(
                   nir_instr_as_intrinsic(instr)))
               return true;
         }
      }
   }
   return false;
}

static void
gather_shader_info(struct kk_shader *shader, nir_shader *nir,
                   const struct vk_graphics_pipeline_state *state)
{
   shader->info.stage = nir->info.stage;
   if (nir->info.stage == MESA_SHADER_MESH || nir->info.stage == MESA_SHADER_TASK) {
      for (unsigned i = 0; i < 3; i++)
         shader->info.mesh_local_size[i] = nir->info.workgroup_size[i];
      shader->info.payload_bytes = nir->info.task_payload_size;
      if (nir->info.stage == MESA_SHADER_MESH) {
         enum mesa_prim prim = nir->info.mesh.primitive_type;
         if (prim == MESA_PRIM_POINTS)
            shader->info.vs.topology = MTL_PRIMITIVE_TOPOLOGY_CLASS_POINT;
         else if (prim == MESA_PRIM_LINES)
            shader->info.vs.topology = MTL_PRIMITIVE_TOPOLOGY_CLASS_LINE;
         else
            shader->info.vs.topology = MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE;
      }
   }
   shader->info.uses_per_draw_data = msl_gather_uses_per_draw_data(nir);
   shader->info.num_cull_distances = nir->info.cull_distance_array_size;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_shader_intrinsics_pass(nir, gather_vs_inputs, nir_metadata_all,
                                 &shader->info.vs.attribs_read);
      shader->info.outputs_written = nir->info.outputs_written;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      shader->info.fs.uses_flat_varyings = fs_uses_flat_varying(nir);
   } else if (nir->info.stage == MESA_SHADER_COMPUTE) {
      shader->info.cs.local_size.x = nir->info.workgroup_size[0];
      shader->info.cs.local_size.y = nir->info.workgroup_size[1];
      shader->info.cs.local_size.z = nir->info.workgroup_size[2];
   }
}

/* Metal takes flat inputs from a primitive's first vertex. For Vulkan's last
 * one, write the indices with that vertex in front: (0, 1, 2) becomes
 * (2, 0, 1), which keeps the winding, and (0, 1) becomes (1, 0). */
static void
store_mesh_indices(nir_builder *b, nir_intrinsic_instr *intr, bool last)
{
   const unsigned n =
      mesa_vertices_per_prim(b->shader->info.mesh.primitive_type);
   const unsigned first = nir_intrinsic_component(intr);

   /* Invocations may write a primitive's corners apart from each other, so
    * each is stored alone. */
   u_foreach_bit(i, nir_intrinsic_write_mask(intr)) {
      const unsigned corner = first + i;
      nir_store_per_primitive_output(
         b, nir_channel(b, intr->src[0].ssa, i), intr->src[1].ssa,
         intr->src[2].ssa, .base = nir_intrinsic_base(intr),
         .component = last ? (corner + 1) % n : corner,
         .src_type = nir_intrinsic_src_type(intr),
         .io_semantics = nir_intrinsic_io_semantics(intr));
   }
}

static bool
lower_mesh_provoking(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_per_primitive_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PRIMITIVE_INDICES)
      return false;

   /* Whether the draw wants the last vertex, or NULL if it always does */
   nir_def *last = data;
   const unsigned n =
      mesa_vertices_per_prim(b->shader->info.mesh.primitive_type);
   nir_def *value = intr->src[0].ssa;

   b->cursor = nir_before_instr(&intr->instr);
   if (nir_intrinsic_component(intr) == 0 && value->num_components == n &&
       nir_intrinsic_write_mask(intr) == BITFIELD_MASK(n)) {
      nir_def *corners[3];
      for (unsigned i = 0; i < n; ++i)
         corners[(i + 1) % n] = nir_channel(b, value, i);
      nir_def *rotated = nir_vec(b, corners, n);
      nir_src_rewrite(&intr->src[0],
                      last ? nir_bcsel(b, last, rotated, value) : rotated);
      return true;
   }

   if (last) {
      nir_push_if(b, last);
      store_mesh_indices(b, intr, true);
      nir_push_else(b, NULL);
      store_mesh_indices(b, intr, false);
      nir_pop_if(b, NULL);
   } else {
      store_mesh_indices(b, intr, true);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

/* Run before the mesh linking passes: what they keep of a primitive's
 * vertices has to be in the order the rasterizer sees. */
static void
kk_lower_mesh_provoking(nir_shader *mesh, nir_shader *fs,
                        const struct vk_graphics_pipeline_state *state)
{
   const enum kk_provoking provoking = kk_provoking_vertex(state);
   if (provoking == KK_PROVOKING_FIRST ||
       mesh->info.mesh.primitive_type == MESA_PRIM_POINTS ||
       !fs_uses_flat_varying(fs))
      return;

   nir_def *last = NULL;
   if (provoking == KK_PROVOKING_DYNAMIC) {
      nir_function_impl *impl = nir_shader_get_entrypoint(mesh);
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_def *draw = nir_load_per_draw_ptr_kk(&b, 1, 64);
      nir_def *addr = nir_iadd_imm(
         &b, draw, offsetof(struct kk_per_draw_data, provoking_last));
      last = nir_ine_imm(
         &b, nir_load_global_constant(&b, 1, 32, addr, .align_mul = 4), 0);
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   NIR_PASS(_, mesh, nir_shader_intrinsics_pass, lower_mesh_provoking,
            nir_metadata_none, last);
}

static void
modify_nir_info(nir_shader *nir)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* Vertex attribute fetch is done in shader through argument buffers. */
      nir->info.inputs_read = 0u;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;

      /* These values are part of the declaration and go with IO. We only
       * require the instrunctions to understand interpolation mode. */
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
   }
}

static bool
lower_vertex_id_zero_base(struct nir_builder *b, nir_intrinsic_instr *intrin,
                          void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def_rewrite_uses(&intrin->def, id);

   return true;
}

static bool
kk_nir_lower_vertex_id_zero_base(struct nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_vertex_id_zero_base,
                                              nir_metadata_control_flow, NULL);

   if (progress) {
      BITSET_SET(nir->info.system_values_read,
                 SYSTEM_VALUE_GLOBAL_INVOCATION_ID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   }
   return progress;
}

/* Consumes nir. Returns true on success. */
static bool
kk_compile_msl(struct kk_physical_device *pdev, nir_shader *nir,
               const struct vk_graphics_pipeline_state *state,
               struct msl_compile_data *data, const bool apply_wa19)
{
   NIR_PASS(_, nir, kk_nir_lower_poly);

   /* What the driver's lowering hands the back end, before the back end's
    * own passes. */
   if (KK_DEBUG(NIR)) {
      fprintf(stderr, "kk: NIR handed to the back end:\n");
      nir_print_shader(nir, stderr);
   }

#if KK_AIR
   /* A guest has no Metal compiler: src/air writes the library. */
   const uint32_t mesh_groups =
      MIN2(pdev->vk.properties.maxMeshWorkGroupTotalCount, (1u << 22) - 1);
#if KK_RAY_QUERY
   const bool ray_query =
      kk_has_ray_query(pdev->mtl_dev_handle) &&
      (nir->info.stage == MESA_SHADER_COMPUTE ||
       kk_has_rt_render(pdev->mtl_dev_handle));
#else
   const bool ray_query = false;
#endif
   bool ok = kk_compile_air(nir, data, mesh_groups, ray_query);
   if (!ok) {
      data->code = NULL;
      data->code_size = 0;
      data->entrypoint_name = NULL;
   }
   ralloc_free(nir);
   return ok;
#endif

   msl_optimize_nir(nir);
   modify_nir_info(nir);

   if (KK_DEBUG(NIR)) {
      fprintf(stderr, "kk: NIR after the back end's own passes:\n");
      nir_print_shader(nir, stderr);
   }

   struct nir_to_msl_options translate_options = {
      .mem_ctx = NULL,
      .disabled_workarounds = pdev->settings.disabled_workarounds,
   };

   if (!apply_wa19)
      translate_options.disabled_workarounds |= BITFIELD64_BIT(19);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         /* If the attachment is unused, default to 4 to avoid issues with alpha
          * to coverage with unused attachments. */
         translate_options.rts_component_count[i] = 4;
      }
      for (uint32_t i = 0u; i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         enum pipe_format format =
            vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
         if (format != PIPE_FORMAT_NONE) {
            translate_options.rts_component_count[logical_index] =
               util_format_get_nr_components(format);
         }
      }
   }

   data->code = nir_to_msl(nir, &translate_options);
   if (data->code == NULL) {
      data->code_size = 0;
      data->entrypoint_name = NULL;
      ralloc_free(nir);
      return false;
   }
   const char *entrypoint_name = nir_shader_get_entrypoint(nir)->function->name;

   /* We need to steal so it doesn't get destroyed with the nir. Needs to happen
    * after nir_to_msl since that's where we rename the entrypoint.
    */
   ralloc_steal(NULL, (void *)entrypoint_name);
   data->entrypoint_name = (char *)entrypoint_name;

   if (KK_DEBUG(MSL))
      mesa_logi("%s\n", data->code);

   ralloc_free(nir);
   return true;
}

#if KK_REMOTE && KK_AIR
/* On the M5, Metal 4 indirect mesh draws require an object function.
 * Launch one mesh workgroup per object so both draw entry points use the
 * application's grid without copying or reading indirect arguments on the CPU.
 * Mesh builtins are relative to the object; forward the original grid IDs. */
static bool
lower_mesh_grid_input(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_workgroup_id &&
       intr->intrinsic != nir_intrinsic_load_num_workgroups)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   unsigned offset = intr->intrinsic == nir_intrinsic_load_workgroup_id ? 0 : 16;
   nir_def *value = nir_load_task_payload(b, 3, 32, nir_imm_int(b, offset),
                                           .align_mul = 16);
   nir_def_replace(&intr->def, value);
   return true;
}

static bool
strip_unused_mesh_task_payload(nir_builder *b, nir_intrinsic_instr *intr,
                               UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_task_payload_atomic:
   case nir_intrinsic_task_payload_atomic_swap:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def,
                      nir_undef(b, intr->def.num_components, intr->def.bit_size));
      return true;
   case nir_intrinsic_store_task_payload:
      nir_instr_remove(&intr->instr);
      return true;
   default:
      return false;
   }
}

static bool
kk_build_mesh_dispatch_object(struct kk_shader *mesh, nir_shader *nir)
{
   /* A mesh-only pipeline has no task stage, so any declared taskPayloadEXT
    * variable is undefined. Strip it before emitting dispatch_mesh so its
    * payload size cannot collide with the forwarded grid payload. */
   if (nir->info.task_payload_size) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               strip_unused_mesh_task_payload, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_task_payload,
               NULL);
      nir->info.task_payload_size = 0;
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TASK, nir->options,
                                                  "dispatch_mesh");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   if (nir_shader_intrinsics_pass(nir, lower_mesh_grid_input, nir_metadata_control_flow, NULL)) {
      b.shader->info.task_payload_size = nir->info.task_payload_size = 32;
      nir_store_task_payload(&b, nir_load_workgroup_id(&b), nir_imm_int(&b, 0),
                             .write_mask = 7, .align_mul = 16);
      nir_store_task_payload(&b, nir_load_num_workgroups(&b), nir_imm_int(&b, 16),
                             .write_mask = 7, .align_mul = 16);
   }
   nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 1, 1, 1),
                              .range = b.shader->info.task_payload_size);
   bool ok = kk_compile_air(b.shader, &mesh->msl_data[MESA_SHADER_TASK], 1, false);
   ralloc_free(b.shader);
   if (ok)
      mesh->info.vs.additional_stages_bits |= BITFIELD_BIT(MESA_SHADER_TASK);
   return ok;
}
#endif

static VkResult
kk_compile_shader(struct kk_device *dev, nir_shader *nir,
                  struct kk_shader *prev_stage,
                  const struct vk_pipeline_robustness_state *robustness,
                  const struct vk_graphics_pipeline_state *state,
                  const VkAllocationCallbacks *pAllocator,
                  struct kk_shader **shader_out, bool apply_wa19,
                  const uint8_t *fs_reads)
{
   assert(nir->info.io_lowered && "nir must have lowered io");
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct kk_shader *shader;
   VkResult result = VK_SUCCESS;

   mesa_shader_stage stage = nir->info.stage;
   mesa_shader_stage next_stage = nir->info.next_stage;
   shader = vk_shader_zalloc(&dev->vk, &kk_shader_ops, stage, pAllocator,
                             sizeof(*shader));
   if (shader == NULL) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* The one thing an ordered shader can ask for that Metal does not do
    * (kk_nir_lower_interlock.c): it would run, with the wrong order in a few
    * pixels where triangles meet. */
   if (stage == MESA_SHADER_FRAGMENT && state && state->ms && state->ms->rasterization_samples > 1 &&
       (nir->info.fs.pixel_interlock_ordered || nir->info.fs.pixel_interlock_unordered) &&
       !kk_pixel_interlock_msaa()) {
      mesa_loge("kk: refused: a fragment shader with pixel interlock and %u samples a pixel; Metal orders by "
                "sample. KK_PIXEL_INTERLOCK_MSAA=1 runs it all the same.",
                state->ms->rasterization_samples);
      ralloc_free(nir);
      kk_shader_destroy(&dev->vk, shader, pAllocator);
      return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
   }
#if KK_REMOTE && KK_AIR
   if (stage == MESA_SHADER_MESH && !prev_stage &&
       !kk_build_mesh_dispatch_object(shader, nir)) {
      ralloc_free(nir);
      kk_shader_destroy(&dev->vk, shader, pAllocator);
      return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
   }
#endif
   gather_shader_info(shader, nir, state);

   unsigned num_cull_distances =
      prev_stage ? prev_stage->info.num_cull_distances : 0;
   /* A GS lowers clip and cull distances on its rasterization VS instead; the
    * stage feeding it has none after linking. The stage before a GS that
    * only passes its output on for transform feedback has them, and they go
    * through that GS as they are. */
   bool feeds_passthrough_gs =
      next_stage == MESA_SHADER_GEOMETRY && (nir->xfb_info != NULL || kk_is_conservative(state));
   /* Mesh pipelines link the distance arrays before compiling either stage. */
   if (stage != MESA_SHADER_GEOMETRY && !feeds_passthrough_gs &&
       stage != MESA_SHADER_MESH &&
       !(stage == MESA_SHADER_FRAGMENT && prev_stage &&
         prev_stage->info.stage == MESA_SHADER_MESH))
      msl_nir_lower_clip_cull_distance(nir, num_cull_distances);

   /* When using poly to emulate tessellation or GS, the VS and TCS are turned
    * to compute shaders that will be dispatched before the draw call. The TES
    * becomes a VS, or a compute shader when a GS follows. A GS becomes a
    * compute pass plus a VS that rasterizes its output. */
   if (stage == MESA_SHADER_VERTEX) {
      /* VBO lowering needs to go here otherwise, the linking step removes all
       * inputs since we read vertex attributes from UBOs. */
      kk_lower_vs_vbo(nir, state, robustness);
      if (next_stage != MESA_SHADER_FRAGMENT) {
         /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
          * 32-bit, which we support. Lower vertex outputs to scalar. */
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL,
                  NULL);

         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         NIR_PASS(_, nir, kk_nir_lower_vertex_id_zero_base);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
         NIR_PASS(_, nir, poly_nir_lower_sw_vs);
      } else
         /* Metal's instance_id contains base_instance. When the emulation path
          * is taken, since we launch compute, they correctly get translated.
          * For the non-emulated path we need to subtract base_instance... */
         NIR_PASS(_, nir, msl_nir_lower_instance_id);
   } else if (stage == MESA_SHADER_TESS_CTRL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TCS inputs & outputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar,
               nir_var_shader_in | nir_var_shader_out, NULL, NULL);

      NIR_PASS(_, nir, poly_nir_lower_tcs, false);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      shader->info.tess.tcs_output_patch_size = nir->info.tess.tcs_vertices_out;
      shader->info.tess.tcs_per_vertex_outputs =
         poly_tcs_per_vertex_outputs(nir);
      shader->info.tess.tcs_nr_patch_outputs =
         util_last_bit(nir->info.patch_outputs_written);
      shader->info.tess.tcs_output_stride = poly_tcs_output_stride(nir);
   } else if (stage == MESA_SHADER_TESS_EVAL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TES inputs to scalar, and outputs too
       * when a GS reads them from memory. */
      nir_variable_mode modes = nir_var_shader_in;
      if (next_stage == MESA_SHADER_GEOMETRY)
         modes |= nir_var_shader_out;
      NIR_PASS(_, nir, nir_lower_io_to_scalar, modes, NULL, NULL);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      bool to_hw_vs = next_stage != MESA_SHADER_GEOMETRY;
      /* This destroys info so it needs to happen after the gather */
      NIR_PASS(_, nir, poly_nir_lower_tes, to_hw_vs);
      if (!to_hw_vs) {
         shader->info.outputs_written = nir->info.outputs_written;
         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
      }
   } else if (stage == MESA_SHADER_GEOMETRY) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower GS inputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in, NULL, NULL);

      nir_shader *count = NULL, *rast = NULL, *pre_gs = NULL;
      struct poly_gs_info plain;
      bool xfb = nir->xfb_info != NULL && nir->xfb_info->output_count > 0;
      if (xfb) {
         /* poly writes transform feedback in the shader that rasterizes the
          * GS's output. Here that shader becomes a compute pass (kk_nir_xfb.c)
          * and the one that rasterizes is lowered a second time below, with
          * no transform feedback. Both lowerings come to the same draw: the
          * GS is the same but for what it writes to memory by itself. */

         nir_shader *feedback = nir_shader_clone(NULL, nir);
         nir_shader *capture = NULL;
         kk_nir_strip_side_effects(feedback);
         NIR_PASS(_, feedback, poly_nir_lower_gs, &count, &capture, &pre_gs,
                  &shader->info.gs);
         ralloc_free(feedback);

         NIR_PASS(_, capture, nir_lower_global_vars_to_local);
         kk_nir_gs_rast_to_capture(capture, &shader->info.gs);
         if (!kk_compile_msl(pdev, capture, state,
                             &shader->gs_xfb[KK_XFB_PASS_CAPTURE], apply_wa19))
            result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);

         kk_nir_optimize_pre_gs(pre_gs);
         if (!kk_compile_msl(pdev, pre_gs, state,
                             &shader->gs_xfb[KK_XFB_PASS_PRE_GS], false))
            result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);

         if (count) {
            count->info.stage = MESA_SHADER_COMPUTE;
            memset(&count->info.cs, 0, sizeof(count->info.cs));
            count->xfb_info = NULL;
            if (!kk_compile_msl(pdev, count, state,
                                &shader->gs_xfb[KK_XFB_PASS_COUNT], apply_wa19))
               result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
         }
         count = pre_gs = NULL;

         nir->xfb_info = NULL;
         nir->info.has_transform_feedback_varyings = false;
      }

      /* Only the application GS contributes. The capture clone can
       * execute a separate count pass with the same EmitVertex sites. */
      if (pdev->vk.supported_features.pipelineStatisticsQuery && !nir->info.internal)
         kk_nir_statistics(nir);
      NIR_PASS(_, nir, poly_nir_lower_gs, &count, &rast, &pre_gs,
               xfb ? &plain : &shader->info.gs);
      if (xfb) {
         /* The capture reads the draw the other lowering rasterizes */
         if (plain.shape != shader->info.gs.shape ||
             plain.max_indices != shader->info.gs.max_indices ||
             plain.mode != shader->info.gs.mode) {
            mesa_loge("kk: a GS lowered with and without transform feedback "
                      "came to two different draws");
            result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
         }
         if (fs_reads)
            kk_nir_trim_outputs_to_inputs(rast, fs_reads);
      }

      /* The application GS counts its own complete output primitives. */
      ralloc_free(count);
      ralloc_free(pre_gs);

      nir->info.stage = MESA_SHADER_COMPUTE;
      memset(&nir->info.cs, 0, sizeof(nir->info.cs));
      nir->xfb_info = NULL;
      if (!kk_compile_msl(pdev, nir, state, &shader->gs_main, apply_wa19))
         result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);

      /* From here on, nir is the rasterization VS of the GS */
      nir = rast;

      /* poly selects the rasterized vertex through shader_temp variables,
       * localize them so msl_optimize_nir turns them into SSA */
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      kk_lower_hw_vs(nir, state, shader->info.gs.mode == MESA_PRIM_POINTS);
      msl_nir_lower_clip_cull_distance(nir, 0);
      /* Descriptors were lowered with the GS, this lowers the system values
       * the hardware vertex lowering added */
      NIR_PASS(_, nir, kk_nir_lower_descriptors, robustness, 0, NULL, false, NULL);
   }

   /* KK_WORKAROUND_19 Only the stage that feeds geometry will be dispatched
    * through the buggy Metal entry point. */
   apply_wa19 &= next_stage == MESA_SHADER_GEOMETRY;
   if (!kk_compile_msl(pdev, nir, state, &shader->msl_data[stage], apply_wa19) &&
       result == VK_SUCCESS)
      result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);

   if (result != VK_SUCCESS) {
      kk_shader_destroy(&dev->vk, shader, pAllocator);
      return result;
   }

   *shader_out = shader;

   return result;
}

static const struct vk_pipeline_robustness_state rs_none = {
   .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

VkResult
kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                      const VkAllocationCallbacks *alloc,
                      struct kk_shader **shader_out)
{
   const struct kk_physical_device *pdev = kk_device_physical(dev);

   assert(nir->info.stage == MESA_SHADER_COMPUTE);
   if (nir->options == NULL)
      nir->options = kk_get_nir_options((struct vk_physical_device *)&pdev->vk,
                                        nir->info.stage, &rs_none);

   struct kk_shader *shader = NULL;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   VkResult result =
      kk_compile_shader(dev, nir, NULL, &rs_none, NULL, alloc, &shader, false,
                        NULL);
   if (result != VK_SUCCESS)
      return result;

   *shader_out = shader;

   return VK_SUCCESS;
}

static void
nir_opts(nir_shader *nir, void *data)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);

      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_licm, NULL);

      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &(nir_opt_peephole_select_options){
                  .limit = 8,
                  .expensive_alu_ok = true,
                  .discard_ok = true,
               });

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static nir_shader *
get_empty_nir(struct kk_device *dev, mesa_shader_stage stage,
              const struct vk_graphics_pipeline_state *state,
              enum kk_feature_key features)
{
   nir_shader *nir = nir_shader_create(
      NULL, stage,
      kk_get_nir_options(&kk_device_physical(dev)->vk, stage, NULL));

   nir_function *function = nir_function_create(nir, "main_entrypoint");
   function->is_entrypoint = true;
   nir_function_impl_create(function);

   const struct vk_pipeline_robustness_state no_robustness = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED,
      .null_uniform_buffer_descriptor = false,
      .null_storage_buffer_descriptor = false,
   };
   kk_lower_nir(dev, nir, false, &no_robustness, 0u, NULL, state, features,
                NULL, KK_RATE_OFF);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}

/* A library from what kk_compile_msl made: source text, or a library file. */
static mtl_library *
kk_new_library(struct kk_device *device, const struct msl_compile_data *data)
{
   struct kk_physical_device *pdev = kk_device_physical(device);
   if (data->code == NULL)
      return NULL;
   if (data->code_size)
      return mtl_new_library_with_data(device->mtl_compiler_handle, data->code,
                                       data->code_size);
#if KK_METAL
   if (device->mtl_archive)
      return kk_mtl_archive_new_library(
         device->mtl_archive, data->code, pdev->info.msl_version,
         MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
#endif
   return mtl_new_library(device->mtl_compiler_handle, data->code,
                          pdev->info.msl_version, MTL_MATH_MODE_FAST,
                          MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
}

static VkResult
kk_compile_compute_pipeline(struct kk_device *device,
                            const struct msl_compile_data *data,
                            uint32_t local_size_threads,
                            mtl_compute_pipeline_state **pipe)
{
   if (data->entrypoint_name == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   mtl_library *library = kk_new_library(device, data);
   if (library == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   mtl_function_descriptor *function =
      mtl_new_library_function_descriptor(library, data->entrypoint_name);
   if (function == NULL) {
      mtl_release(library);
      return VK_ERROR_INVALID_SHADER_NV;
   }
#if KK_METAL
   mtl_compute_pipeline_state *pipeline =
      device->mtl_archive
         ? kk_mtl_archive_new_compute_pipeline(device->mtl_archive, function,
                                               local_size_threads)
         : mtl_new_compute_pipeline_state(device->mtl_compiler_handle, function,
                                          local_size_threads);
#else
   mtl_compute_pipeline_state *pipeline =
#if KK_REMOTE
      kosm_new_compute_pipeline_state(device->mtl_compiler_handle, function,
                                      local_size_threads, data->later);
#else
      mtl_new_compute_pipeline_state(device->mtl_compiler_handle, function,
                                     local_size_threads);
#endif
#endif
   mtl_release(function);
   mtl_release(library);

   if (pipeline == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   *pipe = pipeline;

   return VK_SUCCESS;
}

static mtl_depth_stencil_state *
kk_compile_ds_state(struct kk_device *device, struct kk_shader_info *info)
{
   mtl_stencil_descriptor *front = NULL;
   mtl_stencil_descriptor *back = NULL;
   mtl_depth_stencil_descriptor *descriptor =
      mtl_new_depth_stencil_descriptor();
   mtl_depth_stencil_descriptor_set_depth_write_enabled(
      descriptor, info->vs.has_depth_write);
   mtl_depth_stencil_descriptor_set_depth_compare_function(
      descriptor, info->vs.depth_compare_op);

   if (info->vs.has_stencil_test) {
      back = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         back, info->vs.stencil_back.depth_fail);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         back, info->vs.stencil_back.fail);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         back, info->vs.stencil_back.pass);
      mtl_stencil_descriptor_set_stencil_compare_function(
         back, info->vs.stencil_back.compare);
      mtl_stencil_descriptor_set_read_mask(back,
                                           info->vs.stencil_back.compare_mask);
      mtl_stencil_descriptor_set_write_mask(back,
                                            info->vs.stencil_back.write_mask);
      mtl_depth_stencil_descriptor_set_back_face_stencil(descriptor, back);

      front = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         front, info->vs.stencil_front.depth_fail);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         front, info->vs.stencil_front.fail);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         front, info->vs.stencil_front.pass);
      mtl_stencil_descriptor_set_stencil_compare_function(
         front, info->vs.stencil_front.compare);
      mtl_stencil_descriptor_set_read_mask(front,
                                           info->vs.stencil_front.compare_mask);
      mtl_stencil_descriptor_set_write_mask(front,
                                            info->vs.stencil_front.write_mask);
      mtl_depth_stencil_descriptor_set_front_face_stencil(descriptor, front);
   }

   mtl_depth_stencil_state *state =
      mtl_new_depth_stencil_state(device->mtl_handle, descriptor);

   if (front)
      mtl_release(front);
   if (back)
      mtl_release(back);
   mtl_release(descriptor);

   return state;
}

static void
kk_gather_ds_info(const struct vk_depth_stencil_state *ds, bool has_depth,
                  bool has_stencil, struct kk_shader_info *info)
{
   /* Depth */
   if (has_depth && ds->depth.test_enable) {
      info->vs.has_depth_write = ds->depth.write_enable;
      info->vs.depth_compare_op = ds->depth.compare_op;
   } else {
      info->vs.has_depth_write = false;
      info->vs.depth_compare_op = VK_COMPARE_OP_ALWAYS;
   }

   /* Stencil */
   info->vs.has_stencil_test = has_stencil && ds->stencil.test_enable;
   if (info->vs.has_stencil_test) {
      info->vs.stencil_back.depth_fail = ds->stencil.back.op.depth_fail;
      info->vs.stencil_back.fail = ds->stencil.back.op.fail;
      info->vs.stencil_back.pass = ds->stencil.back.op.pass;
      info->vs.stencil_back.compare = ds->stencil.back.op.compare;
      info->vs.stencil_back.compare_mask = ds->stencil.back.compare_mask;
      info->vs.stencil_back.write_mask = ds->stencil.back.write_mask;

      info->vs.stencil_front.depth_fail = ds->stencil.front.op.depth_fail;
      info->vs.stencil_front.fail = ds->stencil.front.op.fail;
      info->vs.stencil_front.pass = ds->stencil.front.op.pass;
      info->vs.stencil_front.compare = ds->stencil.front.op.compare;
      info->vs.stencil_front.compare_mask = ds->stencil.front.compare_mask;
      info->vs.stencil_front.write_mask = ds->stencil.front.write_mask;
   }
}

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil)
{
   struct kk_shader_info info = {};
   kk_gather_ds_info(ds, has_depth, has_stencil, &info);
   return kk_compile_ds_state(device, &info);
}

static void
kk_msl_move(struct msl_compile_data *dst, struct msl_compile_data *src)
{
   *dst = *src;
   *src = (struct msl_compile_data){0};
}

/* Moves all other-stage msl shader data to the pipeline-owning vertex/mesh
 * shader and gathers information for pipeline compilation. */
static void
gather_graphics_pipeline_create_info(
   const struct kk_physical_device *pdev,
   const struct vk_graphics_pipeline_state *state, struct kk_shader **shaders,
   uint32_t shader_count, struct kk_shader *vs)
{
   assert(state && shader_count >= 2 &&
          "state, vertex and fragment shaders are a must");
   struct kk_shader_info *info = &vs->info;

   /* Render pass data */
   const struct vk_render_pass_state *rp = state->rp;
   bool has_depth = rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   bool has_stencil = rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;
   {
      info->vs.color_attachment_count = rp->color_attachment_count;
      for (uint8_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         info->vs.rt_formats[i] = MTL_PIXEL_FORMAT_INVALID;
         info->vs.blend[i].enable = false;
         info->vs.blend[i].write_mask = 0xf;
      }
      for (uint8_t i = 0u; i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         VkFormat format = state->rp->color_attachment_formats[i];
         info->vs.rt_formats[logical_index] =
            format == VK_FORMAT_UNDEFINED
               ? MTL_PIXEL_FORMAT_INVALID
               : vk_format_to_mtl_pixel_format(format);
         uint8_t mtl[6];
         info->vs.blend[logical_index].enable =
            format != VK_FORMAT_UNDEFINED && kk_pipeline_blends(pdev, state, i, mtl);
         if (kk_pipeline_masks(pdev, state, i) &&
             (info->vs.blend[logical_index].enable || !state->cb->attachments[i].blend_enable))
            info->vs.blend[logical_index].write_mask = kk_mtl_write_mask(state->cb->attachments[i].write_mask);
         if (info->vs.blend[logical_index].enable) {
            info->vs.blend[logical_index].source_rgb = mtl[0];
            info->vs.blend[logical_index].destination_rgb = mtl[1];
            info->vs.blend[logical_index].rgb_operation = mtl[2];
            info->vs.blend[logical_index].source_alpha = mtl[3];
            info->vs.blend[logical_index].destination_alpha = mtl[4];
            info->vs.blend[logical_index].alpha_operation = mtl[5];
         }
      }
      info->vs.d_format =
         has_depth ? vk_format_to_mtl_pixel_format(rp->depth_attachment_format)
                   : MTL_PIXEL_FORMAT_INVALID;
      info->vs.s_format =
         has_stencil
            ? vk_format_to_mtl_pixel_format(rp->stencil_attachment_format)
            : MTL_PIXEL_FORMAT_INVALID;

      info->vs.view_mask = state->mv->view_mask;
   }

   info->vs.has_ds = has_static_depth_stencil_state(state);
   if (info->vs.has_ds)
      kk_gather_ds_info(state->ds, has_depth, has_stencil, info);

   info->vs.has_ms = state->ms != NULL;
   info->vs.sample_count = 1u;
   if (info->vs.has_ms) {
      const struct vk_multisample_state *ms = state->ms;
      info->vs.sample_count = ms->rasterization_samples;
   }

   /* Transfer all other stage MSL sources to the pipeline-owning stage;
    * non-owner stages only retain kk_shader_info and never build Metal PSOs. */
   struct kk_shader *gs = NULL;
   for (uint32_t i = 0; i < shader_count; ++i) {
      struct kk_shader *s = shaders[i];
      if (s == vs)
         continue;
      if (s->info.stage == MESA_SHADER_TASK)
         vs->info.payload_bytes = MAX2(vs->info.payload_bytes, s->info.payload_bytes);
      mesa_shader_stage stage = s->info.stage;
      kk_msl_move(&vs->msl_data[stage], &s->msl_data[stage]);

      info->vs.additional_stages_bits |= BITFIELD_BIT(stage);

      if (s->info.stage == MESA_SHADER_TESS_CTRL)
         info->vs.tess_local_thread_size = s->info.tess.tcs_output_patch_size;

      if (s->info.stage == MESA_SHADER_GEOMETRY) {
         kk_msl_move(&vs->gs_main, &s->gs_main);
         for (uint32_t pass = 0u; pass < KK_XFB_PASS_NUM; ++pass) {
            if (s->gs_xfb[pass].entrypoint_name)
               kk_msl_move(&vs->gs_xfb[pass], &s->gs_xfb[pass]);
         }
         info->vs.gs = s->info.gs;
         gs = s;
      }
   }

   /* Mesh pipelines take the topology from the shader, without input assembly. */
   if (info->stage == MESA_SHADER_MESH)
      return;
   uint8_t topology = state->ia->primitive_topology;
   if (info->vs.additional_stages_bits & BITFIELD_BIT(MESA_SHADER_TESS_CTRL)) {
      /* TODO_KOSMICKRISP Hackity hack */
      struct kk_shader *tesc = shaders[1];
      struct kk_shader *tese = shaders[2];

      struct kk_tess_info info =
         kk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (info.points) {
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      } else if (info.mode == TESS_PRIMITIVE_ISOLINES) {
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      } else {
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      }
   }

   if (gs) {
      /* Only the topology class matters here */
      enum mesa_prim prim = u_reduced_prim(gs->info.gs.mode);
      if (prim == MESA_PRIM_POINTS)
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      else if (prim == MESA_PRIM_LINES)
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      else
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   }

   info->vs.topology =
      vk_primitive_topology_to_mtl_primitive_topology_class(topology);
}

static uint16_t
kk_named_targets(const struct kk_shader_info *info)
{
   uint16_t targets = 0;
   for (uint32_t i = 0; i < MAX_DRAW_BUFFERS; i++)
      if (info->vs.rt_formats[i] != MTL_PIXEL_FORMAT_INVALID)
         targets |= BITFIELD_BIT(i);
   if (info->vs.d_format != MTL_PIXEL_FORMAT_INVALID)
      targets |= KK_TARGET_DEPTH;
   if (info->vs.s_format != MTL_PIXEL_FORMAT_INVALID)
      targets |= KK_TARGET_STENCIL;
   return targets;
}

/* The stage whose code rasterizes, next to the fragment shader. */
static mesa_shader_stage
kk_raster_stage(const struct kk_shader_info *info)
{
   const uint32_t between = info->vs.additional_stages_bits & BITFIELD_MASK(MESA_SHADER_FRAGMENT);
   return info->stage != MESA_SHADER_MESH && between ? util_last_bit(between) - 1 : info->stage;
}

/* The pipeline for a pass with these attachments. What it does not name is not
 * written. */
static VkResult
kk_new_raster_pipeline(struct kk_device *device, struct kk_shader *vs,
                       const struct msl_compile_data code[MESA_SHADER_MESH_STAGES], uint16_t targets,
                       const enum mtl_pixel_format rt_formats[MAX_DRAW_BUFFERS],
                       mtl_render_pipeline_state **render)
{
   const mesa_shader_stage vs_stage = kk_raster_stage(&vs->info);
   VkResult result = VK_SUCCESS;
   const struct msl_compile_data *vs_data = &code[vs_stage];
   if (vs_data->entrypoint_name == NULL)
      return VK_ERROR_INVALID_SHADER_NV;
   mtl_library *vertex_library = kk_new_library(device, vs_data);
   if (vertex_library == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   mtl_function_descriptor *vertex_function =
      mtl_new_library_function_descriptor(vertex_library,
                                          vs_data->entrypoint_name);
   if (vertex_function == NULL) {
      result = VK_ERROR_INVALID_SHADER_NV;
      goto destroy_vertex;
   }

   const struct msl_compile_data *fs_data = &code[MESA_SHADER_FRAGMENT];
   if (fs_data->entrypoint_name == NULL) {
      result = VK_ERROR_INVALID_SHADER_NV;
      goto destroy_vertex;
   }
   mtl_library *fragment_library = kk_new_library(device, fs_data);
   if (fragment_library == NULL) {
      result = VK_ERROR_INVALID_SHADER_NV;
      goto destroy_vertex;
   }
   mtl_function_descriptor *fragment_function =
      mtl_new_library_function_descriptor(fragment_library,
                                          fs_data->entrypoint_name);
   if (fragment_function == NULL) {
      result = VK_ERROR_INVALID_SHADER_NV;
      goto destroy_fragment;
   }

   mtl_render_pipeline_descriptor *pipeline_descriptor =
      mtl_new_render_pipeline_descriptor();
   if (pipeline_descriptor == NULL) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto destroy_fragment;
   }
   if (vs_stage != MESA_SHADER_MESH)
      mtl_render_pipeline_descriptor_set_vertex_shader(pipeline_descriptor,
                                                       vertex_function);
   mtl_render_pipeline_descriptor_set_fragment_shader(pipeline_descriptor,
                                                      fragment_function);

   /* Layered rendering in Metal requires setting primitive topology class */
   mtl_render_pipeline_descriptor_set_input_primitive_topology(
      pipeline_descriptor, vs->info.vs.topology);

   /* If color attachments are reordered there might be unused / invalid gaps
    * in the array so need to check them all, not just first
    * color_attachment_count entries.
    */
   for (uint8_t i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      if (!(targets & BITFIELD_BIT(i)))
         continue;
      mtl_render_pipeline_descriptor_set_color_attachment_format(
         pipeline_descriptor, i, rt_formats[i]);
#if KK_REMOTE
      const uint8_t mask = vs->targets & BITFIELD_BIT(i) ? vs->info.vs.blend[i].write_mask : 0;
      if (mask != 0xf)
         kosm_render_pipeline_descriptor_set_write_mask(pipeline_descriptor, i, mask);
#endif
#if KK_PVG
      if (vs->info.vs.blend[i].enable)
         mtl_render_pipeline_descriptor_set_color_attachment_blend(
            pipeline_descriptor, i, vs->info.vs.blend[i].source_rgb,
            vs->info.vs.blend[i].destination_rgb,
            vs->info.vs.blend[i].rgb_operation,
            vs->info.vs.blend[i].source_alpha,
            vs->info.vs.blend[i].destination_alpha,
            vs->info.vs.blend[i].alpha_operation);
#endif
   }

   if (targets & KK_TARGET_DEPTH)
      mtl_render_pipeline_descriptor_set_depth_attachment_format(
         pipeline_descriptor, vs->info.vs.d_format);
   if (targets & KK_TARGET_STENCIL)
      mtl_render_pipeline_descriptor_set_stencil_attachment_format(
         pipeline_descriptor, vs->info.vs.s_format);

   if (vs->info.vs.view_mask && vs_stage != MESA_SHADER_MESH) {
      uint32_t max_amplification = util_bitcount(vs->info.vs.view_mask);
      mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
         pipeline_descriptor, max_amplification);
   }

   if (vs->info.vs.has_ms) {
      mtl_render_pipeline_descriptor_set_raster_sample_count(
         pipeline_descriptor, vs->info.vs.sample_count);
   }

   if (vs_stage == MESA_SHADER_MESH) {
#if KK_REMOTE
      mtl_function_descriptor *object = NULL;
      const struct msl_compile_data *task = &code[MESA_SHADER_TASK];
      mtl_library *object_library =
         task->entrypoint_name ? kk_new_library(device, task) : NULL;
      if (object_library)
         object = mtl_new_library_function_descriptor(object_library, task->entrypoint_name);
      if (object) {
         *render = kosm_new_mesh_pipeline(
            device->mtl_compiler_handle, pipeline_descriptor, object, vertex_function,
            vs->info.payload_bytes);
         mtl_release(object);
      }
      if (object_library)
         mtl_release(object_library);
#else
      result = VK_ERROR_FEATURE_NOT_PRESENT;
#endif
   } else {
#if KK_METAL
      *render =
         device->mtl_archive
            ? kk_mtl_archive_new_render_pipeline(device->mtl_archive,
                                                 pipeline_descriptor)
            : mtl_new_render_pipeline(device->mtl_compiler_handle,
                                      pipeline_descriptor);
#else
      *render = mtl_new_render_pipeline(device->mtl_compiler_handle,
                                                 pipeline_descriptor);
#endif
   }
   if (*render == NULL && result == VK_SUCCESS)
      result = VK_ERROR_INVALID_SHADER_NV;

   mtl_release(pipeline_descriptor);
destroy_fragment:
   if (fragment_function)
      mtl_release(fragment_function);
   mtl_release(fragment_library);
destroy_vertex:
   if (vertex_function)
      mtl_release(vertex_function);
   mtl_release(vertex_library);

   return result;
}

static VkResult
kk_compile_graphics_pipeline(struct kk_device *device, struct kk_shader *vs)
{
   VkResult result = VK_SUCCESS;
   struct kk_pipeline_handles *pipe = &vs->pipeline;
   mesa_shader_stage vs_stage = vs->info.stage;

   /* When tessellation or geometry shaders are present, the pair that will be
    * used for the Metal render pipeline will be the fragment shader and the
    * previous stage. This means that any shader before that needs to be a
    * compute pipeline to be launched before the render pipeline. */
   uint32_t stages_bits = vs->info.vs.additional_stages_bits;
   uint32_t pre_count =
      (vs_stage == MESA_SHADER_MESH || !stages_bits)
         ? 0u
         : (uint32_t)util_bitcount(stages_bits) - 1u;
   if (pre_count > ARRAY_SIZE(pipe->gfx.pre_render))
      return VK_ERROR_INVALID_SHADER_NV;
   pipe->gfx.pre_render_count = 0u;
   for (uint32_t i = 0u; i < pre_count; ++i) {
      uint32_t local_thread_size = vs_stage == MESA_SHADER_TESS_CTRL
                                      ? vs->info.vs.tess_local_thread_size
                                      : KK_POLY_WG_SIZE;
      result = kk_compile_compute_pipeline(device, &vs->msl_data[vs_stage],
                                           local_thread_size,
                                           &pipe->gfx.pre_render[i]);

      if (result != VK_SUCCESS)
         return VK_ERROR_INVALID_SHADER_NV;
      pipe->gfx.pre_render_count = i + 1u;
      vs_stage = u_bit_scan(&stages_bits);
   }

   if (vs_stage == MESA_SHADER_MESH && vs->info.mesh_record_bytes) {
      const uint32_t *local = vs->info.task_local_size;
      const struct msl_compile_data *pre = &vs->msl_data[MESA_SHADER_COMPUTE];
      const uint64_t threads = (uint64_t)local[0] * local[1] * local[2];
      if (!pre->code || !threads || threads > UINT32_MAX)
         return VK_ERROR_INVALID_SHADER_NV;
      result = kk_compile_compute_pipeline(device, pre, (uint32_t)threads,
                                           &pipe->gfx.pre_render[0]);
      if (result != VK_SUCCESS)
         return result;
      pipe->gfx.pre_render_count = 1;
   }

   /* The GS compute pass is the last pre-render pipeline, its rasterization VS
    * pairs with the FS. */
   if (vs->info.vs.additional_stages_bits &
       BITFIELD_BIT(MESA_SHADER_GEOMETRY)) {
      if (pipe->gfx.pre_render_count >= ARRAY_SIZE(pipe->gfx.pre_render))
         return VK_ERROR_INVALID_SHADER_NV;
      result = kk_compile_compute_pipeline(
         device, &vs->gs_main, KK_POLY_WG_SIZE,
         &pipe->gfx.pre_render[pipe->gfx.pre_render_count]);
      if (result != VK_SUCCESS)
         return VK_ERROR_INVALID_SHADER_NV;
      pipe->gfx.pre_render_count++;

      /* poly's pre-GS kernel is one thread */
      for (uint32_t pass = 0u; pass < KK_XFB_PASS_NUM; ++pass) {
         if (vs->gs_xfb[pass].entrypoint_name == NULL)
            continue;
         result = kk_compile_compute_pipeline(
            device, &vs->gs_xfb[pass],
            pass == KK_XFB_PASS_PRE_GS ? 1u : KK_POLY_WG_SIZE,
            &pipe->gfx.xfb[pass]);
         if (result != VK_SUCCESS)
            return VK_ERROR_INVALID_SHADER_NV;
      }
   }

   vs->targets = kk_named_targets(&vs->info);
   if (vs->info.vs.has_ds)
      pipe->gfx.ds_handle = kk_compile_ds_state(device, &vs->info);
   return kk_new_raster_pipeline(device, vs, vs->msl_data, vs->targets, vs->info.vs.rt_formats, &pipe->gfx.render);
}

static VkResult
kk_msl_deserialize(struct blob_reader *blob, struct msl_compile_data *data);

/* The code of the stages kk_new_raster_pipeline() takes, as the shader has it or
 * packed or from the disk. Under the lock of the variants. */
static bool
kk_shader_get_msl(struct kk_device *dev, const struct kk_shader *shader,
                  struct msl_compile_data code[MESA_SHADER_MESH_STAGES])
{
   if (shader->msl_stored) {
      size_t size = 0;
      void *file = vk_pipeline_cache_read_stored(dev->vk.mem_cache, shader->vk.pipeline.cache_key,
                                                 sizeof(shader->vk.pipeline.cache_key), &size);
      if (!file)
         return false;
      /* As kk_shader_serialize() wrote it */
      struct blob_reader blob;
      blob_reader_init(&blob, file, size);
      const void *info = blob_read_bytes(&blob, sizeof(shader->info));
      bool ok = info && !memcmp(info, &shader->info, sizeof(shader->info)) &&
                kk_msl_deserialize(&blob, &code[shader->info.stage]) == VK_SUCCESS;
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits)
         ok = ok && kk_msl_deserialize(&blob, &code[stage]) == VK_SUCCESS;
      free(file);
      return ok;
   }

   for (uint32_t i = 0; i < MESA_SHADER_MESH_STAGES; i++) {
      const struct msl_compile_data *from = &shader->msl_data[i];
      if (!from->code)
         continue;
      code[i].entrypoint_name = ralloc_strdup(NULL, from->entrypoint_name);
      code[i].code_size = from->code_size;
#ifdef HAVE_COMPRESSION
      if (shader->msl_packed[i]) {
         code[i].code_size = shader->msl_packed[i];
         code[i].code = ralloc_size(NULL, code[i].code_size);
         if (!code[i].code || !util_compress_inflate((uint8_t *)from->code, from->code_size,
                                                     (uint8_t *)code[i].code, code[i].code_size))
            return false;
         continue;
      }
#endif
      code[i].code = from->code_size ? ralloc_memdup(NULL, from->code, from->code_size)
                                     : ralloc_strdup(NULL, from->code);
      if (!code[i].code)
         return false;
   }
   return true;
}

const struct kk_target_variant *
kk_shader_target_variant(struct kk_device *dev, struct kk_shader *shader,
                         const struct kk_rendering_state *render)
{
   struct kk_target_variant want = {.targets = render->bound};
   for (uint32_t i = 0; i < ARRAY_SIZE(render->color_att); i++) {
      const uint8_t slot = render->color_map[i];
      if (render->color_att[i].iview && slot < MAX_DRAW_BUFFERS)
         want.rt_formats[slot] = shader->targets & BITFIELD_BIT(slot)
                                    ? shader->info.vs.rt_formats[slot]
                                    : vk_format_to_mtl_pixel_format(render->color_att[i].vk_format);
   }

   struct kk_target_variant *v = p_atomic_read(&shader->variants);
   for (; v; v = v->next)
      if (v->targets == want.targets && !memcmp(v->rt_formats, want.rt_formats, sizeof(v->rt_formats)))
         return v;

   simple_mtx_lock(&dev->variant_lock);
   for (v = shader->variants; v; v = v->next)
      if (v->targets == want.targets && !memcmp(v->rt_formats, want.rt_formats, sizeof(v->rt_formats)))
         goto out;

   v = malloc(sizeof(*v));
   if (!v)
      goto out;
   *v = want;
   /* Metal 4 pipelines know nothing of depth and stencil. */
   if (!((want.targets ^ shader->targets) & BITFIELD_MASK(MAX_DRAW_BUFFERS)))
      v->render = mtl_retain(shader->pipeline.gfx.render);
   else {
      struct msl_compile_data code[MESA_SHADER_MESH_STAGES] = {0};
      const bool have = kk_shader_get_msl(dev, shader, code);
      if (!have || kk_new_raster_pipeline(dev, shader, code, want.targets, want.rt_formats, &v->render) != VK_SUCCESS)
         mesa_loge("kk: draws left out: no pipeline for a pass with attachments %#x, the program's names %#x%s",
                   want.targets, shader->targets, have ? "" : " and its code is gone from the shader cache");
      for (uint32_t i = 0; i < MESA_SHADER_MESH_STAGES; i++)
         kk_msl_free(&code[i]);
   }

   const uint16_t missing = shader->targets & ~want.targets;
   if (shader->info.vs.has_ds && missing & (KK_TARGET_DEPTH | KK_TARGET_STENCIL)) {
      struct kk_shader_info info = shader->info;
      if (missing & KK_TARGET_DEPTH) {
         info.vs.has_depth_write = false;
         info.vs.depth_compare_op = VK_COMPARE_OP_ALWAYS;
      }
      if (missing & KK_TARGET_STENCIL)
         info.vs.has_stencil_test = false;
      v->ds_handle = kk_compile_ds_state(dev, &info);
   }
   v->next = shader->variants;
   p_atomic_set(&shader->variants, v);
out:
   simple_mtx_unlock(&dev->variant_lock);
   return v;
}

static bool
move_primitive_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const unsigned *slot = data;

   /* Metal requires the vertex output and fragment input types to match */
   if (intr->intrinsic == nir_intrinsic_load_primitive_id &&
       b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *id = nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                                   .dest_type = nir_type_uint32,
                                   .io_semantics.location = *slot);
      nir_def_replace(&intr->def, id);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_PRIMITIVE_ID)
      return false;

   sem.location = *slot;
   nir_intrinsic_set_io_semantics(intr, sem);
   nir_intrinsic_set_src_type(intr, nir_type_uint32);
   return true;
}

/* Metal's primitive_id attribute numbers the primitives the GS rasterization
 * pass draws, not the value the GS writes. Pass that value as a flat varying
 * in a slot neither shader uses instead. */
static void
kk_forward_gs_primitive_id(nir_shader *gs, nir_shader *fs)
{
   assert(gs->info.io_lowered && fs->info.io_lowered);

   uint64_t used = gs->info.outputs_written | fs->info.inputs_read;
   unsigned slot = VARYING_SLOT_VAR31;
   while (slot >= VARYING_SLOT_VAR0 && (used & BITFIELD64_BIT(slot)))
      --slot;

   if (!(gs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) ||
       slot < VARYING_SLOT_VAR0)
      return;

   /* Makes progress only if the FS reads the primitive ID */
   if (!nir_shader_intrinsics_pass(fs, move_primitive_id,
                                   nir_metadata_control_flow, &slot))
      return;

   nir_shader_intrinsics_pass(gs, move_primitive_id, nir_metadata_all, &slot);

   BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
   fs->info.inputs_read |= BITFIELD64_BIT(slot);
   gs->info.outputs_written &= ~VARYING_BIT_PRIMITIVE_ID;
   gs->info.outputs_written |= BITFIELD64_BIT(slot);
}

/* A geometry shader at the end of the stages that draws the outlines
 * (kk_nir_conservative.c): the pipeline's own, changed, or one more. */
static VkResult
kk_add_conservative(struct kk_device *dev, const struct vk_graphics_pipeline_state *state,
                    nir_shader **shaders, uint32_t *count, bool xfb, bool *added,
                    uint8_t *conservative)
{
   nir_shader *fs = shaders[*count - 1], *last = shaders[*count - 2];
   const char *not = NULL;
   if (last->info.stage == MESA_SHADER_MESH)
      not = "a mesh shader";
   else if (xfb || last->xfb_info)
      not = "transform feedback";
   if (not) {
      mesa_loge("kk: refused: conservative rasterization with %s", not);
      return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
   }

   nir_shader *gs = last;
   if (last->info.stage == MESA_SHADER_GEOMETRY) {
      if (last->info.gs.output_primitive != MESA_PRIM_TRIANGLE_STRIP)
         return VK_SUCCESS;
   } else {
      enum mesa_prim prim = vk_topology_to_mesa(state->ia->primitive_topology);
      for (uint32_t i = 0; i < *count; i++) {
         const struct shader_info *info = &shaders[i]->info;
         if (info->stage != MESA_SHADER_TESS_CTRL && info->stage != MESA_SHADER_TESS_EVAL)
            continue;
         /* the two stages say it together */
         if (prim == MESA_PRIM_PATCHES)
            prim = MESA_PRIM_TRIANGLES;
         if (info->tess.point_mode)
            prim = MESA_PRIM_POINTS;
         else if (info->tess._primitive_mode == TESS_PRIMITIVE_ISOLINES && prim != MESA_PRIM_POINTS)
            prim = MESA_PRIM_LINES;
      }
      if (u_reduced_prim(prim) != MESA_PRIM_TRIANGLES)
         return VK_SUCCESS;
      const bool numbered = BITSET_TEST(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
      gs = kk_nir_passthrough_gs(last, prim, numbered, &kk_nir_options);
      if (!gs)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      gs->info.internal = true;
      if (numbered)
         kk_forward_gs_primitive_id(gs, fs);
      shaders[(*count)++] = gs; /* behind the application's stages */
      *added = true;
   }
   const bool negative = state->vp && state->vp->depth_clip_negative_one_to_one;
   const bool dynamic = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE) ||
                        BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE) ||
                        BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
   *conservative = state->ms && state->ms->rasterization_samples > 1 ? 2 : 1;
   const uint32_t flags = (vk_rasterization_state_depth_clip_enable(state->rs) ? KK_CONSERVATIVE_CLIP : 0) |
                          (negative ? KK_CONSERVATIVE_NEGATIVE_ONE : 0) |
                          (*conservative == 2 ? KK_CONSERVATIVE_SAMPLES : 0);
   if (!kk_nir_conservative(gs, fs, flags, dynamic, BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE), kk_provoking_vertex(state) == KK_PROVOKING_LAST,
                            state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED)) {
      mesa_loge("kk: refused: conservative rasterization with outputs of a geometry shader named at run time, "
                "or with 28 varyings and more and several samples a pixel");
      return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
   }
   return VK_SUCCESS;
}

static VkResult
kk_compile_shaders_now(struct vk_device *device, uint32_t shader_count,
                   struct vk_shader_compile_info *infos,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_features *enabled_features,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shaders_out)
{
   VkResult result = VK_SUCCESS;
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   enum kk_feature_key features = kk_make_feature_key(enabled_features, pdev);

   /* Vulkan doesn't enforce a fragment shader to build pipelines. We may need
    * to create one. */
   nir_shader *nir_shaders[shader_count + 2u];
   memset(nir_shaders, 0, sizeof(nir_shaders));
   struct kk_shader *shaders[shader_count + 2u];
   memset(shaders, 0, sizeof(shaders));

   /* Lower shaders, notably lowering IO. This is a prerequisite for intershader
    * optimization. */
   const struct vk_pipeline_robustness_state *vertex_robustness = &rs_none;
   uint32_t used_tex_sets[shader_count + 2u];
   memset(used_tex_sets, 0, sizeof(used_tex_sets));
   /* The stage that captures transform feedback where no GS does */
   uint32_t xfb_stage = UINT32_MAX;
   enum kk_rate_probe rate = KK_RATE_OFF;
#if KK_REMOTE && KK_AIR
   /* The built-in path remains experimental. Without the Vulkan feature
    * the explicitly named diagnostic pair uses ordinary IO at location 31. */
   const unsigned first = shader_count == 3 && infos[0].stage == MESA_SHADER_TASK;
   if (shader_count == first + 2 && state && infos[first].stage == MESA_SHADER_MESH &&
       infos[first + 1].stage == MESA_SHADER_FRAGMENT && kk_air_rate_probe()) {
      const char *mesh = nir_shader_get_entrypoint(infos[first].nir)->function->name;
      const char *frag = nir_shader_get_entrypoint(infos[first + 1].nir)->function->name;
      if (kk_mesh_writes_primitive_rate(infos[first].nir))
         rate = KK_RATE_BUILTIN;
      else if (mesh && frag && !strcmp(mesh, "kosm_rate_probe") && !strcmp(mesh, frag))
         rate = KK_RATE_FIELD;
      if (rate != KK_RATE_OFF &&
          (pdev->info.gpu_apple_family < 10 || !state->ms ||
           BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
           BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) ||
           BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
           BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE) ||
           state->ms->rasterization_samples != VK_SAMPLE_COUNT_1_BIT ||
           state->ms->sample_shading_enable || state->ms->alpha_to_coverage_enable ||
           state->ms->alpha_to_one_enable || !(state->ms->sample_mask & 1) ||
           (state->mv && state->mv->view_mask) || !state->rp ||
           !state->rp->color_attachment_count ||
           state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED ||
           state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED)) {
         for (unsigned i = 0; i < shader_count; i++)
            ralloc_free(infos[i].nir);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      }
   }
#endif
   uint32_t writes = 0; /* a bit for each shader with writes_memory */
   for (uint32_t i = 0u; i < shader_count; ++i) {
      const struct vk_shader_compile_info *info = &infos[i];
      nir_shader *nir = info->nir;

      /* Stages before the tessellator or a GS run as compute */
      bool emulated_stage =
         info->next_stage_mask & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                  VK_SHADER_STAGE_GEOMETRY_BIT);

      /* Transform feedback is captured from the last stage before
       * rasterization. The GS machinery does it, so a vertex or tessellation
       * evaluation shader that captures gets a GS after it, made below. */
      bool last_geometry_stage =
         nir->info.stage != MESA_SHADER_FRAGMENT &&
         nir->info.stage != MESA_SHADER_COMPUTE &&
         !(info->next_stage_mask &
           (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
            VK_SHADER_STAGE_GEOMETRY_BIT));
      bool captures = last_geometry_stage && nir->xfb_info != NULL &&
                      nir->xfb_info->output_count > 0;
      if (captures && state != NULL &&
          (nir->info.stage == MESA_SHADER_VERTEX ||
           nir->info.stage == MESA_SHADER_TESS_EVAL)) {
         xfb_stage = i;
         emulated_stage = true;
      }

      msl_preprocess_nir_workarounds(nir, pdev->settings.disabled_workarounds);
      /* Lower component dereferences while the vector type is known.
       * The later vec4 slot layout would count v[i].z as v[i + 2]. */
      bool mesh = nir->info.stage == MESA_SHADER_MESH;
      if (mesh || (nir->info.stage == MESA_SHADER_FRAGMENT && i &&
                   nir_shaders[i - 1]->info.stage == MESA_SHADER_MESH)) {
         NIR_PASS(_, nir, nir_lower_array_deref_of_vec,
                  mesh ? nir_var_shader_out : nir_var_shader_in, NULL,
                  nir_lower_direct_array_deref_of_vec_load |
                  nir_lower_indirect_array_deref_of_vec_load |
                  nir_lower_direct_array_deref_of_vec_store |
                  nir_lower_indirect_array_deref_of_vec_store);
      }
      if (!kk_lower_nir(dev, nir, emulated_stage, info->robustness,
                        info->set_layout_count, info->set_layouts, state, features,
                        &used_tex_sets[i], mesh || nir->info.stage == MESA_SHADER_FRAGMENT
                                              ? rate : KK_RATE_OFF)) {
         for (unsigned j = 0; j < shader_count; j++)
            ralloc_free(infos[j].nir);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      }
      /* Before anything of ours writes */
      if (writes_memory(nir))
         writes |= BITFIELD_BIT(i);
      if (pdev->vk.supported_features.pipelineStatisticsQuery && !nir->info.internal &&
          !(rate != KK_RATE_OFF && nir->info.stage == MESA_SHADER_FRAGMENT) &&
          nir->info.stage != MESA_SHADER_GEOMETRY)
         kk_nir_statistics(nir);

      /* The outputs say themselves where they are captured, so that linking
       * keeps them. */
      if (captures) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_io_add_intrinsic_xfb_info);
      }

      if (nir->info.stage == MESA_SHADER_VERTEX)
         vertex_robustness = info->robustness;

      nir_shaders[i] = nir;
   }

   /* Since we don't support GPL nor shader objects and Metal render pipelines
    * require both vertex and fragment, we may need to provide a pass-through
    * fragment. */
   uint32_t total_shaders = shader_count;
   if (state && infos[shader_count - 1u].stage != MESA_SHADER_FRAGMENT) {
      nir_shaders[shader_count] =
         get_empty_nir(dev, MESA_SHADER_FRAGMENT, state, features);
      total_shaders += 1u;
   }

   /* KK_WORKAROUND_19 */
   bool apply_wa19 = false;

   /* nir_opt_varyings_bulk removes a GS primitive ID output that the FS does
    * not read as an input. The FS is last and a GS right before it. */
   if (total_shaders >= 2u &&
       nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_GEOMETRY) {
      kk_forward_gs_primitive_id(nir_shaders[total_shaders - 2u],
                                 nir_shaders[total_shaders - 1u]);
      apply_wa19 = !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19));
   }

   bool conservative_gs = false;
   uint8_t conservative = 0; /* kk_shader_info has it */
   uint32_t mesh_spill_bytes = 0;
   uint32_t mesh_groups_per_task = 1;
   bool has_task = false, has_mesh = false, has_vertex = false;
   for (uint32_t i = 0; i < total_shaders; ++i) {
      has_task |= nir_shaders[i]->info.stage == MESA_SHADER_TASK;
      has_mesh |= nir_shaders[i]->info.stage == MESA_SHADER_MESH;
      has_vertex |= nir_shaders[i]->info.stage == MESA_SHADER_VERTEX;
   }
   if ((has_task && !has_mesh) || (has_mesh && has_vertex)) {
      for (unsigned i = 0; i < total_shaders; ++i)
         ralloc_free(nir_shaders[i]);
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
      return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
   }
   if (total_shaders >= 2 &&
       nir_shaders[total_shaders - 2]->info.stage == MESA_SHADER_MESH &&
       nir_shaders[total_shaders - 1]->info.stage == MESA_SHADER_FRAGMENT) {
      nir_shader *mesh = nir_shaders[total_shaders - 2];
      nir_shader *fs = nir_shaders[total_shaders - 1];
      nir_shader *task =
         (total_shaders == 3 && nir_shaders[0]->info.stage == MESA_SHADER_TASK)
            ? nir_shaders[0]
            : NULL;
      uint64_t mesh_inv = (uint64_t)mesh->info.workgroup_size[0] *
                          mesh->info.workgroup_size[1] *
                          mesh->info.workgroup_size[2];
      uint64_t task_inv = task ? (uint64_t)task->info.workgroup_size[0] *
                                    task->info.workgroup_size[1] *
                                    task->info.workgroup_size[2]
                               : 1u;
      bool bad_mesh =
         !dev->vk.enabled_features.meshShader ||
         (task && !dev->vk.enabled_features.taskShader) ||
         !mesh_inv || mesh_inv > pdev->vk.properties.maxMeshWorkGroupInvocations ||
         mesh->info.shared_size > 32768u ||
         mesh->info.task_payload_size > pdev->vk.properties.maxTaskPayloadSize ||
         mesh->info.mesh.max_vertices_out > pdev->vk.properties.maxMeshOutputVertices ||
         mesh->info.mesh.max_primitives_out > pdev->vk.properties.maxMeshOutputPrimitives ||
         (task && (!task_inv ||
                   task_inv > pdev->vk.properties.maxTaskWorkGroupInvocations ||
                   task->info.shared_size > 32768u ||
                   task->info.task_payload_size > pdev->vk.properties.maxTaskPayloadSize));
      if (!bad_mesh)
         kk_lower_mesh_provoking(mesh, fs, state);
      if (bad_mesh || !kk_nir_link_mesh_distances(mesh, fs)) {
         for (unsigned i = 0; i < total_shaders; ++i)
            ralloc_free(nir_shaders[i]);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
      }
      uint32_t views = (state && state->mv) ? state->mv->view_mask : 0;
      if (task)
         kk_nir_mesh_multiview(task, views);
      kk_nir_mesh_multiview(mesh, views);
      mesh_spill_bytes = kk_nir_pack_mesh_outputs(task, mesh, fs, &mesh_groups_per_task);
      if (mesh_spill_bytes == UINT32_MAX) {
         for (unsigned i = 0; i < total_shaders; ++i)
            ralloc_free(nir_shaders[i]);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
      }
   }

   bool pair_mesh_grid = false;
   nir_shader *task_prepass = NULL;
   unsigned record_bytes = 0;
#if KK_REMOTE && KK_AIR
   if (total_shaders >= 2 && nir_shaders[0]->info.stage == MESA_SHADER_TASK &&
       nir_shaders[1]->info.stage == MESA_SHADER_MESH) {
      nir_shader *task = nir_shaders[0], *mesh = nir_shaders[1];
      bool full_shared = task->info.shared_size > KK_TASK_SHARED_NATIVE;
      bool large_grid = pdev->vk.properties.maxMeshWorkGroupTotalCount >= (1u << 22) - 1;
      if (full_shared || mesh_spill_bytes || kk_nir_needs_mesh_grid(task, large_grid)) {
         pair_mesh_grid = !full_shared && !mesh_spill_bytes &&
                          kk_nir_pair_mesh_grid(task, mesh);
         if (!pair_mesh_grid) {
            task_prepass = task;
            unsigned tile = kk_mesh_tile_groups(mesh_groups_per_task, mesh_spill_bytes);
            nir_shaders[0] = kk_nir_mesh_prepass(task, mesh, &record_bytes, tile);
         }
      }
   }
#endif

   if (total_shaders >= 2 &&
       nir_shaders[total_shaders - 2]->info.stage == MESA_SHADER_MESH &&
       pdev->vk.supported_features.meshShaderQueries) {
      kk_nir_mesh_queries(nir_shaders[total_shaders - 2], false);
      if (nir_shaders[0]->info.stage == MESA_SHADER_TASK)
         kk_nir_mesh_queries(task_prepass ? task_prepass : nir_shaders[0], pair_mesh_grid);
   }

   /* Mesh position and primitive indices are indexed outputs. Keep their
    * vectors intact. */
   if (nir_shaders[0]->info.stage != MESA_SHADER_MESH &&
       nir_shaders[0]->info.stage != MESA_SHADER_TASK) {
      nir_opt_varyings_bulk(nir_shaders, total_shaders, true, UINT32_MAX,
                            UINT32_MAX, nir_opts, NULL, NULL);
      /* Second pass is required because some dEQP-VK.glsl.matrix.sub.dynamic.*
       * would fail otherwise due to vertex outputting vec4 while fragments
       * reading vec3 when in reality only vec3 is needed. */
      nir_opt_varyings_bulk(nir_shaders, total_shaders, true, UINT32_MAX,
                            UINT32_MAX, nir_opts, NULL, NULL);
   }

   if (kk_is_conservative(state)) {
      result = kk_add_conservative(dev, state, nir_shaders, &total_shaders, xfb_stage != UINT32_MAX,
                                   &conservative_gs, &conservative);
      if (result != VK_SUCCESS) {
         ralloc_free(task_prepass);
         for (uint32_t i = 0u; i < total_shaders; ++i)
            ralloc_free(nir_shaders[i]);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return result;
      }
   }

   /* The stages in the order they are compiled in: the application's, with
    * the fragment shader last. A GS made for transform feedback lies after
    * them in the arrays and is compiled before the fragment shader. */
   uint32_t order[shader_count + 2u];
   uint32_t ordered = 0u;
   for (uint32_t i = 0u; i < total_shaders; ++i) {
      if (nir_shaders[i]->info.stage != MESA_SHADER_FRAGMENT)
         order[ordered++] = i;
   }
   if (conservative_gs)
      apply_wa19 = !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19));
   if (xfb_stage != UINT32_MAX) {
      nir_shader *last = nir_shaders[xfb_stage];
      enum mesa_prim prim =
         vk_topology_to_mesa(state->ia->primitive_topology);
      if (last->info.stage == MESA_SHADER_TESS_EVAL) {
         /* As kk_flush_pipeline merges the two tessellation stages */
         bool points = false;
         unsigned mode = 0;
         for (uint32_t i = 0u; i < shader_count; ++i) {
            if (nir_shaders[i]->info.stage != MESA_SHADER_TESS_CTRL &&
                nir_shaders[i]->info.stage != MESA_SHADER_TESS_EVAL)
               continue;
            points |= nir_shaders[i]->info.tess.point_mode;
            mode |= nir_shaders[i]->info.tess._primitive_mode;
         }
         prim = points ? MESA_PRIM_POINTS
                : mode == TESS_PRIMITIVE_ISOLINES ? MESA_PRIM_LINES
                                                  : MESA_PRIM_TRIANGLES;
      }

      nir_shader *gs = kk_nir_passthrough_gs(last, prim, false, &kk_nir_options);
      if (gs == NULL) {
         ralloc_free(task_prepass);
         for (uint32_t i = 0u; i < total_shaders; ++i)
            ralloc_free(nir_shaders[i]);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      gs->info.internal = true;
      nir_shaders[total_shaders] = gs;
      order[ordered++] = total_shaders++;
      apply_wa19 = !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19));
   }
   for (uint32_t i = 0u; i < total_shaders; ++i) {
      if (nir_shaders[i]->info.stage == MESA_SHADER_FRAGMENT)
         order[ordered++] = i;
   }
   assert(ordered == total_shaders);

   /* What the fragment shader reads of each varying, for a GS that captures
    * transform feedback (kk_nir_trim_outputs_to_inputs) */
   uint8_t fs_reads[NUM_TOTAL_VARYING_SLOTS];
   nir_shader *last_shader = nir_shaders[order[total_shaders - 1u]];
   bool has_fs = last_shader->info.stage == MESA_SHADER_FRAGMENT;
   if (has_fs)
      kk_nir_gather_inputs_read(last_shader, fs_reads);

   for (uint32_t o = 0; o < total_shaders; o++) {
      const uint32_t i = order[o];
      struct kk_shader *prev_stage = o > 0 ? shaders[order[o - 1]] : NULL;
      result =
         kk_compile_shader(dev, nir_shaders[i], prev_stage, vertex_robustness,
                           state, pAllocator, &shaders[i], apply_wa19,
                           has_fs ? fs_reads : NULL);

      if (result != VK_SUCCESS) {
         ralloc_free(task_prepass);
         /* Clean up all the shaders before this point */
         for (uint32_t j = 0; j < o; j++)
            kk_shader_destroy(&dev->vk, shaders[order[j]], pAllocator);

         /* Clean up all the NIR after this point */
         for (uint32_t j = o + 1; j < total_shaders; j++)
            ralloc_free(nir_shaders[order[j]]);

         /* Memset the output array */
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

         return result;
      }

      shaders[i]->info.used_tex_sets_mask = used_tex_sets[i];
      shaders[i]->info.writes_memory = writes & BITFIELD_BIT(i);
      if (shaders[i]->info.stage == MESA_SHADER_MESH) {
         shaders[i]->info.pair_mesh_grid = pair_mesh_grid;
         shaders[i]->info.mesh_spill_bytes = mesh_spill_bytes;
         shaders[i]->info.mesh_groups_per_task = mesh_groups_per_task;
      }
   }

   /* Compile pipeline:
    * 1. Compute pipeline
    * 2. Graphics with all stages (since we don't support GPL nor shader
    * objects for now). This will be addressed later.
    */
   if (shaders[0]->vk.stage == MESA_SHADER_COMPUTE) {
      struct kk_shader *s = shaders[0];
      uint32_t local_size_threads = s->info.cs.local_size.x *
                                    s->info.cs.local_size.y *
                                    s->info.cs.local_size.z;
      result =
         kk_compile_compute_pipeline(dev, &s->msl_data[MESA_SHADER_COMPUTE],
                                     local_size_threads, &s->pipeline.cs);
   } else {
      struct kk_shader *owner = shaders[0];
      if (owner->info.stage == MESA_SHADER_TASK)
         owner = total_shaders >= 2 ? shaders[1] : NULL;
      if (!owner || (owner->info.stage != MESA_SHADER_VERTEX &&
                     owner->info.stage != MESA_SHADER_MESH)) {
         ralloc_free(task_prepass);
         result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
      } else {
         if (task_prepass) {
            /* The mesh pipeline owns the extra library, including cache
             * serialization and destruction like its task and fragment stages. */
            owner->info.mesh_record_bytes = record_bytes;
            for (unsigned j = 0; j < 3; j++)
               owner->info.task_local_size[j] = task_prepass->info.workgroup_size[j];
            owner->info.vs.additional_stages_bits |= BITFIELD_BIT(MESA_SHADER_COMPUTE);
            if (!kk_compile_msl(pdev, task_prepass, NULL,
                                &owner->msl_data[MESA_SHADER_COMPUTE], false))
               result = vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
         }
         if (result == VK_SUCCESS) {
            gather_graphics_pipeline_create_info(pdev, state, shaders, total_shaders, owner);
            owner->info.vs.passthrough_gs = xfb_stage != UINT32_MAX || conservative_gs;
            owner->info.vs.conservative = conservative;
            result = kk_compile_graphics_pipeline(dev, owner);
         }
      }

      /* Free the generated fragment shader and GS */
      for (uint32_t i = shader_count; i < total_shaders; ++i)
         kk_shader_destroy(&dev->vk, shaders[i], pAllocator);
   }

   if (result != VK_SUCCESS) {
      for (uint32_t i = 0; i < shader_count; i++) {
         kk_shader_destroy(&dev->vk, shaders[i], pAllocator);
      }

      /* Memset the output array */
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
   } else {
      memcpy(shaders_out, shaders, shader_count * sizeof(*shaders_out));
   }

   return result;
}

/* A GS and the VS holding its pipeline also carry the GS compute pass. */
static bool
kk_has_gs_main(const struct kk_shader_info *info)
{
   return info->stage == MESA_SHADER_GEOMETRY ||
          (info->stage == MESA_SHADER_VERTEX &&
           (info->vs.additional_stages_bits &
            BITFIELD_BIT(MESA_SHADER_GEOMETRY)));
}

/* And with transform feedback the passes for it. */
static bool
kk_has_gs_xfb(const struct kk_shader_info *info)
{
   if (!kk_has_gs_main(info))
      return false;
   return info->stage == MESA_SHADER_GEOMETRY ? info->gs.xfb : info->vs.gs.xfb;
}

static void
kk_msl_serialize(const struct msl_compile_data *data, struct blob *blob)
{
   uint32_t entrypoint_length =
      data->entrypoint_name ? strlen(data->entrypoint_name) + 1 : 0;
   uint32_t code_length =
      data->code_size ? data->code_size : (data->code ? strlen(data->code) + 1 : 0);
   blob_write_uint32(blob, entrypoint_length);
   blob_write_uint32(blob, code_length);
   blob_write_uint32(blob, data->code_size);
   if (entrypoint_length > 0)
      blob_write_bytes(blob, data->entrypoint_name, entrypoint_length);
   if (code_length > 0)
      blob_write_bytes(blob, data->code, code_length);
}

static bool
kk_shader_serialize(struct vk_device *vk_dev, const struct vk_shader *vk_shader,
                    struct blob *blob)
{
   struct kk_shader *shader = container_of(vk_shader, struct kk_shader, vk);

   if (shader->msl_dropped)
      return false;

   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   kk_msl_serialize(&shader->msl_data[shader->info.stage], blob);
   if (shader->info.stage == MESA_SHADER_VERTEX ||
       shader->info.stage == MESA_SHADER_MESH) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         kk_msl_serialize(&shader->msl_data[stage], blob);
      }
   }
   if (kk_has_gs_main(&shader->info))
      kk_msl_serialize(&shader->gs_main, blob);
   if (kk_has_gs_xfb(&shader->info)) {
      for (uint32_t pass = 0u; pass < KK_XFB_PASS_NUM; ++pass) {
         bool present = shader->gs_xfb[pass].entrypoint_name != NULL;
         blob_write_uint32(blob, present);
         if (present)
            kk_msl_serialize(&shader->gs_xfb[pass], blob);
      }
   }

   if (blob->out_of_memory)
      return false;

   /* Shaders cached only in dev->vk.mem_cache (weak_ref, never exposed to
    * vkGetPipelineCacheData) are serialized exactly once by
    * vk_pipeline_cache_add_object() for disk_cache_put(). Release MSL source
    * buffers immediately so living pipelines do not pin source text in RAM. */
   if (vk_shader->pipeline.cache_obj.weak_owner != NULL &&
       vk_shader->pipeline.cache_obj.weak_owner == vk_dev->mem_cache &&
       !vk_validate_shader_binaries()) {
      struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);
      simple_mtx_lock(&dev->variant_lock);
      kk_shader_drop_msl(dev, shader);
      shader->msl_dropped = true;
      simple_mtx_unlock(&dev->variant_lock);
   }

   return true;
}

/* Nothing of the code need stay in memory. */
static void
kk_shader_stored(struct vk_device *vk_dev, struct vk_shader *vk_shader)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);
   struct kk_shader *shader = container_of(vk_shader, struct kk_shader, vk);

   if (vk_validate_shader_binaries())
      return;
   simple_mtx_lock(&dev->variant_lock);
   kk_shader_free_msl(shader);
   memset(shader->msl_packed, 0, sizeof(shader->msl_packed));
   shader->msl_dropped = shader->msl_stored = true;
   simple_mtx_unlock(&dev->variant_lock);
}

static VkResult
kk_msl_deserialize(struct blob_reader *blob, struct msl_compile_data *data)
{
   const uint32_t entrypoint_length = blob_read_uint32(blob);
   const uint32_t code_length = blob_read_uint32(blob);
   data->code_size = blob_read_uint32(blob);
   if (blob->overrun)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   if (entrypoint_length > 0) {
      data->entrypoint_name = ralloc_array(NULL, char, entrypoint_length);
      if (data->entrypoint_name == NULL)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   } else {
      data->entrypoint_name = NULL;
   }

   if (code_length > 0) {
      data->code = ralloc_array(NULL, char, code_length);
      if (data->code == NULL)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   } else {
      data->code = NULL;
   }

   if (entrypoint_length > 0)
      blob_copy_bytes(blob, (void *)data->entrypoint_name, entrypoint_length);
   if (code_length > 0)
      blob_copy_bytes(blob, (void *)data->code, code_length);

   if (blob->overrun)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   return VK_SUCCESS;
}

static VkResult
kk_deserialize_shader_now(struct vk_device *vk_dev, struct blob_reader *blob,
                      uint32_t binary_version,
                      const VkAllocationCallbacks *pAllocator,
                      struct vk_shader **shader_out)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   struct kk_shader_info info;
   blob_copy_bytes(blob, &info, sizeof(info));
   if (blob->overrun)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct kk_shader *shader = vk_shader_zalloc(
      &dev->vk, &kk_shader_ops, info.stage, pAllocator, sizeof(*shader));
   if (shader == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = kk_msl_deserialize(blob, &shader->msl_data[info.stage]);
   if (result != VK_SUCCESS)
      goto fail;

   shader->info = info;

   if (shader->info.stage == MESA_SHADER_VERTEX ||
       shader->info.stage == MESA_SHADER_MESH) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         result = kk_msl_deserialize(blob, &shader->msl_data[stage]);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   if (kk_has_gs_main(&info)) {
      result = kk_msl_deserialize(blob, &shader->gs_main);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (kk_has_gs_xfb(&info)) {
      for (uint32_t pass = 0u; pass < KK_XFB_PASS_NUM; ++pass) {
         if (!blob_read_uint32(blob))
            continue;
         result = kk_msl_deserialize(blob, &shader->gs_xfb[pass]);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   if (info.stage == MESA_SHADER_COMPUTE) {
      uint32_t local_size_threads = shader->info.cs.local_size.x *
                                    shader->info.cs.local_size.y *
                                    shader->info.cs.local_size.z;
      result = kk_compile_compute_pipeline(
         dev, &shader->msl_data[MESA_SHADER_COMPUTE], local_size_threads,
         &shader->pipeline.cs);
   } else if (info.stage == MESA_SHADER_VERTEX ||
              info.stage == MESA_SHADER_MESH) {
      result = kk_compile_graphics_pipeline(dev, shader);
   }

   if (result != VK_SUCCESS)
      goto fail;

   /* Keep deserialized MSL/AIR payload intact: the shader may be inserted
    * into an application VkPipelineCache or VkShaderEXT where a subsequent
    * vkGetPipelineCacheData() / vkGetShaderBinaryDataEXT() must serialize it
    * (dropping it here causes vkGetPipelineCacheData() to return VK_INCOMPLETE). */
   *shader_out = &shader->vk;

   return VK_SUCCESS;

fail:
   kk_shader_destroy(&dev->vk, shader, pAllocator);
   return vk_error(dev, result);
}

mtl_compute_pipeline_state *
kk_device_xfb_kernel(struct kk_device *dev, enum kk_xfb_kernel kernel)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   simple_mtx_lock(&dev->xfb_kernels.lock);
   if (!dev->xfb_kernels.tried[kernel]) {
      struct msl_compile_data data = {0};
      if (!kk_compile_msl(pdev, kk_nir_xfb_kernel(kernel, &kk_nir_options),
                          NULL, &data, false) ||
          kk_compile_compute_pipeline(dev, &data, 1u,
                                      &dev->xfb_kernels.pipeline[kernel]) !=
             VK_SUCCESS)
         dev->xfb_kernels.pipeline[kernel] = NULL;
      ralloc_free((void *)data.entrypoint_name);
      ralloc_free((void *)data.code);
      dev->xfb_kernels.tried[kernel] = true;
   }
   mtl_compute_pipeline_state *pipeline = dev->xfb_kernels.pipeline[kernel];
   simple_mtx_unlock(&dev->xfb_kernels.lock);
   return pipeline;
}

#if KK_RAY_QUERY && KK_AIR
struct spirv_to_nir_options
kk_rt_spirv_options(const struct vk_pipeline_robustness_state *rs)
{
   return kk_get_spirv_options(NULL, MESA_SHADER_COMPUTE, rs);
}

void
kk_rt_lower_stage_descriptors(
   struct kk_device *dev, nir_shader *nir,
   const struct vk_pipeline_robustness_state *rs, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts,
   uint32_t *used_tex_sets_mask_out)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;

   enum kk_feature_key features =
      kk_make_feature_key(&dev->vk.enabled_features, pdev);

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion,
            &ycbcr_state);

   NIR_PASS(_, nir, msl_lower_textures, pdev->info.gpu_apple_family < 10);

   if (features & KK_FEAT_CUSTOM_BORDER)
      NIR_PASS(_, nir, kk_nir_lower_custom_border);

   if (features & KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED)
      NIR_PASS(_, nir, kk_nir_lower_image_view_min_lod);

   NIR_PASS(_, nir, kk_nir_lower_descriptors, rs, set_layout_count,
            set_layouts, features & KK_FEAT_2D_VIEW_OF_3D,
            used_tex_sets_mask_out);

   if (rs->images ==
          VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2 &&
       !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(16)))
      NIR_PASS(_, nir, msl_lower_robustness2_images);

   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(18)))
      NIR_PASS(_, nir, kk_nir_add_device_barrier_workaround);

   NIR_PASS(_, nir, kk_nir_lower_textures);

   if (features & KK_FEAT_NULL_DESCRIPTOR)
      NIR_PASS(_, nir, kk_nir_lower_null_images);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
}

/* KK_KOSM_RT_DUMP=FOLDER writes the Metal library of each ray tracing pipeline
 * there, to compile it again without the program. */
static void
dump_library(const struct msl_compile_data *data, const char *kind)
{
   static uint32_t count;
   const char *folder = os_get_option("KK_KOSM_RT_DUMP");
   if (!folder || !folder[0])
      return;
   char path[1024];
   snprintf(path, sizeof(path), "%s/%s-%03u.metallib", folder, kind,
            p_atomic_inc_return(&count));
   FILE *f = fopen(path, "wb");
   if (!f || fwrite(data->code, 1, data->code_size, f) != data->code_size)
      mesa_logw("kk: %s was not written", path);
   if (f)
      fclose(f);
}

VkResult
kk_compile_nir_compute_pso(struct kk_device *dev, nir_shader *nir,
                           bool ray_query, bool later,
                           mtl_compute_pipeline_state **pipe_out)
{
   assert(nir->info.stage == MESA_SHADER_COMPUTE);
   const uint32_t local_size_threads =
      MAX2(1u, nir->info.workgroup_size[0]) *
      MAX2(1u, nir->info.workgroup_size[1]) *
      MAX2(1u, nir->info.workgroup_size[2]);

   NIR_PASS(_, nir, kk_nir_lower_poly);
   if (KK_DEBUG(NIR)) {
      fprintf(stderr, "kk: RT NIR handed to AIR:\n");
      nir_print_shader(nir, stderr);
   }

   struct msl_compile_data data = {0};
   bool ok = kk_compile_air(nir, &data, 0u, ray_query);
   ralloc_free(nir);
   if (!ok) {
      kk_msl_free(&data);
      return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
   }

   dump_library(&data, ray_query ? "rt" : "step");
   data.later = later;

   VkResult result = kk_compile_compute_pipeline(dev, &data, local_size_threads,
                                                 pipe_out);
   kk_msl_free(&data);
   return result;
}
#endif

void
kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd, struct kk_shader *shader)
{
   cmd->cs_used = true;
   cmd->state.shaders[MESA_SHADER_COMPUTE] = shader;
}

static void
kk_cmd_bind_graphics_shader(struct kk_cmd_buffer *cmd,
                            const mesa_shader_stage stage,
                            struct kk_shader *shader)
{
   cmd->gfx_used = true;
   cmd->state.shaders[stage] = shader;
   cmd->state.dirty_shaders |= BITFIELD_BIT(stage);

   /* The first graphics stage owns the linked pipeline. */
   if (!shader || (stage != MESA_SHADER_VERTEX && stage != MESA_SHADER_MESH))
      return;

   bool requires_dynamic_depth_stencil = shader->pipeline.gfx.ds_handle == NULL;
   if (cmd->state.gfx.is_depth_stencil_dynamic) {
      /* If we are switching from dynamic to static, we need to clean up
       * temporary state. Otherwise, leave the existing dynamic state
       * untouched.
       */
      if (!requires_dynamic_depth_stencil) {
         mtl_release(cmd->state.gfx.depth_stencil_state);
         cmd->state.gfx.depth_stencil_state = shader->pipeline.gfx.ds_handle;
      }
   } else
      cmd->state.gfx.depth_stencil_state = shader->pipeline.gfx.ds_handle;
   cmd->state.gfx.is_depth_stencil_dynamic = requires_dynamic_depth_stencil;
   cmd->state.gfx.dirty |= KK_DIRTY_VB;

   cmd->state.gfx.pipeline_sample_count = shader->info.vs.sample_count;
}

static void
kk_cmd_bind_shaders(struct vk_command_buffer *cmd_buffer, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct kk_cmd_buffer *cmd =
      container_of(cmd_buffer, struct kk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct kk_shader *shader =
         shaders[i] ? container_of(shaders[i], struct kk_shader, vk) : NULL;

      if (stages[i] == MESA_SHADER_COMPUTE || stages[i] == MESA_SHADER_KERNEL)
         kk_cmd_bind_compute_shader(cmd, shader);
      else
         kk_cmd_bind_graphics_shader(cmd, stages[i], shader);
   }
}

static VkResult
kk_shader_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   return vk_outarray_status(&out);
}

static VkResult
kk_shader_get_executable_statistics(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static VkResult
kk_shader_get_executable_internal_representations(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static void
kk_vk_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                     const VkAllocationCallbacks *pAllocator)
{
   kk_shader_destroy(vk_dev, container_of(vk_shader, struct kk_shader, vk),
                     pAllocator);
}

static const struct vk_shader_ops kk_shader_ops = {
   .destroy = kk_vk_shader_destroy,
   .serialize = kk_shader_serialize,
   .stored = kk_shader_stored,
   .get_executable_properties = kk_shader_get_executable_properties,
   .get_executable_statistics = kk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      kk_shader_get_executable_internal_representations,
};

/* Compiles and pipelines made from the cache, timed for KK_PVG_STATS=path
 * (vk_compile): they run on the thread that asks for them. */
static VkResult
kk_compile_shaders_timed(struct vk_device *device, uint32_t shader_count,
                         struct vk_shader_compile_info *infos,
                         const struct vk_graphics_pipeline_state *state,
                         const struct vk_features *enabled_features,
                         const VkAllocationCallbacks *pAllocator,
                         struct vk_shader **shaders_out)
{
#if KK_PVG
   uint64_t start = pvg_wait_start();
#endif
   VkResult result = kk_compile_shaders_now(device, shader_count, infos, state,
                                            enabled_features, pAllocator,
                                            shaders_out);
#if KK_PVG
   pvg_wait_end(PVG_WAIT_vk_compile, start);
#endif
   return result;
}

static VkResult
kk_deserialize_shader_timed(struct vk_device *vk_dev, struct blob_reader *blob,
                            uint32_t binary_version,
                            const VkAllocationCallbacks *pAllocator,
                            struct vk_shader **shader_out)
{
#if KK_PVG
   uint64_t start = pvg_wait_start();
#endif
   VkResult result = kk_deserialize_shader_now(vk_dev, blob, binary_version,
                                               pAllocator, shader_out);
#if KK_PVG
   pvg_wait_end(PVG_WAIT_vk_compile, start);
#endif
   return result;
}

const struct vk_device_shader_ops kk_device_shader_ops = {
   .get_nir_options = kk_get_nir_options,
   .get_spirv_options = kk_get_spirv_options,
   .preprocess_nir = kk_preprocess_nir,
   .hash_state = kk_hash_graphics_state,
   .compile =
      kk_compile_shaders_timed, /* This will only generate the MSL string we need
                             to use for actual library generation */
   .deserialize = kk_deserialize_shader_timed,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = kk_cmd_bind_shaders,
};
