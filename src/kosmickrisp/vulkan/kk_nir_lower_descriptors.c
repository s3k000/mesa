/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */
#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_descriptor_set.h"
#include "kk_descriptor_set_layout.h"
#include "kk_shader.h"
#if KK_SPARSE_R64
#include "kk_air.h"
#include "kosmickrisp/bridge/remote/kosm_sparse.h"
#endif
#if KK_RAY_QUERY
#include "kosmickrisp/bridge/remote/kosm_records.h"
#endif

#include "kosmickrisp/compiler/nir_to_msl.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"
#include "vk_pipeline.h"

#include "vulkan/vulkan_core.h"

#if KK_REMOTE
#include "kk_tiled.h"
#endif

struct lower_descriptors_ctx {
   const struct kk_descriptor_set_layout *set_layouts[KK_MAX_SETS];
   uint32_t used_tex_sets_mask;

   bool clamp_desc_array_bounds;
   nir_address_format ubo_addr_format;
   nir_address_format ssbo_addr_format;

   bool lower_2d_views_of_3d;
   bool added_control_flow;
};

static const struct kk_descriptor_set_binding_layout *
get_binding_layout(uint32_t set, uint32_t binding,
                   const struct lower_descriptors_ctx *ctx)
{
   assert(set < KK_MAX_SETS);
   assert(ctx->set_layouts[set] != NULL);

   const struct kk_descriptor_set_layout *set_layout = ctx->set_layouts[set];

   assert(binding < set_layout->binding_count);
   return &set_layout->binding[binding];
}

static nir_def *
load_speculatable(nir_builder *b, unsigned num_components, unsigned bit_size,
                  nir_def *addr, unsigned align)
{
   return nir_build_load_global_constant(b, num_components, bit_size, addr,
                                         .align_mul = align,
                                         .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_root(nir_builder *b, unsigned num_components, unsigned bit_size,
          nir_def *offset, unsigned align)
{
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);

   /* We've bound the address of the root descriptor, index in. */
   nir_def *addr = nir_iadd(b, root, nir_u2u64(b, offset));

   return load_speculatable(b, num_components, bit_size, addr, align);
}

static nir_def *
load_per_draw(nir_builder *b, unsigned num_components, unsigned bit_size,
              nir_def *offset, unsigned align)
{
   nir_def *per_draw = nir_load_per_draw_ptr_kk(b, 1, 64);

   /* We've bound the address of the per-draw data, index in. */
   nir_def *addr = nir_iadd(b, per_draw, nir_u2u64(b, offset));

   return load_speculatable(b, num_components, bit_size, addr, align);
}

/* helper macro for computing root descriptor byte offsets */
#define kk_root_descriptor_offset(member)                                      \
   offsetof(struct kk_root_descriptor_table, member)

/* helper macro for computing per-draw data byte offsets */
#define kk_per_draw_offset(member) offsetof(struct kk_per_draw_data, member)

static nir_def *
load_descriptor_set_addr(nir_builder *b, uint32_t set,
                         UNUSED const struct lower_descriptors_ctx *ctx)
{
   uint32_t set_addr_offset =
      kk_root_descriptor_offset(sets) + set * sizeof(uint64_t);

   return load_root(b, 1, 64, nir_imm_int(b, set_addr_offset), 8);
}

static nir_def *
load_dynamic_buffer_start(nir_builder *b, uint32_t set,
                          const struct lower_descriptors_ctx *ctx)
{
   int dynamic_buffer_start_imm = 0;
   for (uint32_t s = 0; s < set; s++) {
      if (ctx->set_layouts[s] == NULL) {
         dynamic_buffer_start_imm = -1;
         break;
      }

      dynamic_buffer_start_imm +=
         ctx->set_layouts[s]->vk.dynamic_descriptor_count;
   }

   if (dynamic_buffer_start_imm >= 0) {
      return nir_imm_int(b, dynamic_buffer_start_imm);
   } else {
      uint32_t root_offset =
         kk_root_descriptor_offset(set_dynamic_buffer_start) + set;

      return nir_u2u32(b, load_root(b, 1, 8, nir_imm_int(b, root_offset), 1));
   }
}

static nir_def *
load_descriptor(nir_builder *b, unsigned num_components, unsigned bit_size,
                uint32_t set, uint32_t binding, nir_def *index,
                unsigned offset_B, const struct lower_descriptors_ctx *ctx)
{
   const struct kk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index =
         nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));

   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      /* Get the index in the root descriptor table dynamic_buffers array. */
      nir_def *dynamic_buffer_start = load_dynamic_buffer_start(b, set, ctx);

      index = nir_iadd(b, index,
                       nir_iadd_imm(b, dynamic_buffer_start,
                                    binding_layout->dynamic_buffer_index));

      nir_def *root_desc_offset = nir_iadd_imm(
         b, nir_imul_imm(b, index, sizeof(struct kk_buffer_address)),
         kk_root_descriptor_offset(dynamic_buffers));

      assert(num_components == 4 && bit_size == 32);
      nir_def *desc = load_root(b, 4, 32, root_desc_offset, 16);

      /* We know a priori that the the .w compnent (offset) is zero */
      return nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
      nir_def *base_addr = nir_iadd_imm(
         b, load_descriptor_set_addr(b, set, ctx), binding_layout->offset);

      assert(binding_layout->stride == 1);
      const uint32_t binding_size = binding_layout->array_size;

      /* Convert it to nir_address_format_64bit_bounded_global */
      assert(num_components == 4 && bit_size == 32);
      return nir_vec4(b, nir_unpack_64_2x32_split_x(b, base_addr),
                      nir_unpack_64_2x32_split_y(b, base_addr),
                      nir_imm_int(b, binding_size), nir_imm_int(b, 0));
   }

   default: {
      assert(binding_layout->stride > 0);
      nir_def *desc_ubo_offset =
         nir_iadd_imm(b, nir_imul_imm(b, index, binding_layout->stride),
                      binding_layout->offset + offset_B);

      unsigned desc_align_mul = (1 << (ffs(binding_layout->stride) - 1));
      desc_align_mul = MIN2(desc_align_mul, 16);
      unsigned desc_align_offset = binding_layout->offset + offset_B;
      desc_align_offset %= desc_align_mul;

      nir_def *desc;
      nir_def *set_addr = load_descriptor_set_addr(b, set, ctx);
      desc = nir_load_global_constant_offset(
         b, num_components, bit_size, set_addr, desc_ubo_offset,
         .align_mul = desc_align_mul, .align_offset = desc_align_offset,
         .access = ACCESS_CAN_SPECULATE);

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         /* We know a priori that the the .w compnent (offset) is zero */
         assert(num_components == 4 && bit_size == 32);
         desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
      }
      return desc;
   }
   }
}

static bool
is_idx_intrin(nir_intrinsic_instr *intrin)
{
   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      intrin = nir_src_as_intrinsic(intrin->src[0]);
      if (intrin == NULL)
         return false;
   }

   return intrin->intrinsic == nir_intrinsic_vulkan_resource_index;
}

static nir_def *
load_descriptor_for_idx_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                               const struct lower_descriptors_ctx *ctx)
{
   nir_def *index = nir_imm_int(b, 0);

   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      index = nir_iadd(b, index, intrin->src[1].ssa);
      intrin = nir_src_as_intrinsic(intrin->src[0]);
   }

   assert(intrin->intrinsic == nir_intrinsic_vulkan_resource_index);
   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   index = nir_iadd(b, index, intrin->src[0].ssa);

   if (nir_intrinsic_desc_type(intrin) == nir_descriptor_type_acceleration_structure)
      return load_descriptor(b, 1, 64, set, binding, index, 0, ctx);
   return load_descriptor(b, 4, 32, set, binding, index, 0, ctx);
}

static bool
try_lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                                 const struct lower_descriptors_ctx *ctx)
{
   ASSERTED const nir_descriptor_type desc_type =
      nir_intrinsic_desc_type(intrin);
   b->cursor = nir_before_instr(&intrin->instr);

   nir_intrinsic_instr *idx_intrin = nir_src_as_intrinsic(intrin->src[0]);
   if (idx_intrin == NULL || !is_idx_intrin(idx_intrin)) {
      assert(desc_type == nir_descriptor_type_storage_buffer);
      return false;
   }

   nir_def *desc = load_descriptor_for_idx_intrin(b, idx_intrin, ctx);

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
_lower_sysval_to_root_table(nir_builder *b, nir_intrinsic_instr *intrin,
                            uint32_t root_table_offset)
{
   b->cursor = nir_instr_remove(&intrin->instr);
   assert((root_table_offset & 3) == 0 && "aligned");

   nir_def *val = load_root(b, intrin->def.num_components, intrin->def.bit_size,
                            nir_imm_int(b, root_table_offset), 4);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_root_table(b, intrin, member)                          \
   _lower_sysval_to_root_table(b, intrin, kk_root_descriptor_offset(member))

static bool
_lower_sysval_to_per_draw(nir_builder *b, nir_intrinsic_instr *intrin,
                          uint32_t per_draw_offset)
{
   b->cursor = nir_instr_remove(&intrin->instr);
   assert((per_draw_offset & 3) == 0 && "aligned");

   nir_def *val =
      load_per_draw(b, intrin->def.num_components, intrin->def.bit_size,
                    nir_imm_int(b, per_draw_offset), 4);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_per_draw(b, intrin, member)                            \
   _lower_sysval_to_per_draw(b, intrin, kk_per_draw_offset(member))

static bool
lower_load_push_constant(nir_builder *b, nir_intrinsic_instr *load,
                         const struct lower_descriptors_ctx *ctx)
{
   const uint32_t push_region_offset = kk_root_descriptor_offset(push);
   const uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   nir_def *offset =
      nir_iadd_imm(b, load->src[0].ssa, push_region_offset + base);

   nir_def *val = load_root(b, load->def.num_components, load->def.bit_size,
                            offset, load->def.bit_size / 8);

   nir_def_rewrite_uses(&load->def, val);

   return true;
}

static void
get_resource_deref_binding(nir_builder *b, nir_deref_instr *deref,
                           uint32_t *set, uint32_t *binding, nir_def **index)
{
   if (deref->deref_type == nir_deref_type_array) {
      *index = deref->arr.index.ssa;
      deref = nir_deref_instr_parent(deref);
   } else {
      *index = nir_imm_int(b, 0);
   }

   assert(deref->deref_type == nir_deref_type_var);
   nir_variable *var = deref->var;

   *set = var->data.descriptor_set;
   *binding = var->data.binding;
}

static nir_def *
load_resource_addr(nir_builder *b, unsigned num_components, unsigned bit_size,
                   nir_deref_instr *deref, unsigned offset_B,
                   struct lower_descriptors_ctx *ctx)
{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   if (set < KK_MAX_SETS)
      ctx->used_tex_sets_mask |= BITFIELD_BIT(set);

   const struct kk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index =
         nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));

   assert(binding_layout->stride > 0);
   nir_def *desc_ubo_offset =
      nir_iadd_imm(b, nir_imul_imm(b, index, binding_layout->stride),
                   binding_layout->offset + offset_B);

   return nir_iadd(b, load_descriptor_set_addr(b, set, ctx),
                   nir_u2u64(b, desc_ubo_offset));
}

static nir_def *
load_resource_deref_desc(nir_builder *b, unsigned num_components,
                         unsigned bit_size, nir_deref_instr *deref,
                         unsigned offset_B,
                         const struct lower_descriptors_ctx *ctx)
{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   return load_descriptor(b, num_components, bit_size, set, binding, index,
                          offset_B, ctx);
}

#if KK_SHADER_2D_VIEW_OF_3D
/* A storage binding can contain both ordinary 2D images and single depth
 * planes. Select the matching typed Metal operation at descriptor use. */
static void
lower_2d_storage_view(nir_builder *b, nir_intrinsic_instr *intr,
                      nir_def *resource_addr, nir_def *handle)
{
   nir_def *slice = load_speculatable(
      b, 1, 32, nir_iadd_imm(b, resource_addr,
                             offsetof(struct kk_storage_image_descriptor,
                                      slice_plus_one)), 4);
   nir_push_if(b, nir_ine_imm(b, slice, 0));
   nir_intrinsic_instr *handle3d = nir_instr_as_intrinsic(
      nir_instr_clone(b->shader, nir_def_instr(handle)));
   nir_intrinsic_set_image_dim(handle3d, GLSL_SAMPLER_DIM_3D);
   nir_builder_instr_insert(b, &handle3d->instr);

   nir_intrinsic_instr *plane =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   nir_intrinsic_set_image_dim(plane, GLSL_SAMPLER_DIM_3D);
   plane->src[0] = nir_src_for_ssa(&handle3d->def);
   if (intr->intrinsic == nir_intrinsic_bindless_image_size) {
      plane->num_components = 3;
      plane->def.num_components = 3;
   } else if (intr->intrinsic != nir_intrinsic_bindless_image_samples &&
              intr->intrinsic != nir_intrinsic_bindless_image_levels) {
      plane->src[1] = nir_src_for_ssa(nir_vector_insert_imm(
         b, intr->src[1].ssa, nir_iadd_imm(b, slice, -1), 2));
   }
   nir_builder_instr_insert(b, &plane->instr);
   bool has_dest = nir_intrinsic_infos[intr->intrinsic].has_dest;
   nir_def *result = NULL;
   if (has_dest)
      result = nir_trim_vector(b, &plane->def, intr->def.num_components);

   nir_push_else(b, NULL);
   nir_intrinsic_instr *ordinary =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   nir_builder_instr_insert(b, &ordinary->instr);
   nir_pop_if(b, NULL);

   if (has_dest)
      nir_def_replace(&intr->def, nir_if_phi(b, result, &ordinary->def));
   else
      nir_instr_remove(&intr->instr);
}
#endif

/* An R64 storage texel buffer may overlap an SSBO. Use the same memory
 * operations and address-based locks for both. Bounds are in whole
 * texels so a negative index or null descriptor cannot reach a lock. */
static nir_def *
emit_r64_access(nir_builder *b, nir_intrinsic_instr *intr, nir_def *desc,
                nir_def *extent, nir_def **residency)
{
   const bool report = intr->intrinsic == nir_intrinsic_image_deref_sparse_load;
   const bool load = report || intr->intrinsic == nir_intrinsic_image_deref_load;
   const bool store = intr->intrinsic == nir_intrinsic_image_deref_store;
   const bool size = intr->intrinsic == nir_intrinsic_image_deref_size;
   nir_def *index, *valid;
   if (extent) {
      nir_def *w = nir_iand_imm(b, extent, 0xffff);
      nir_def *h = nir_iand_imm(b, nir_ushr_imm(b, extent, 16), 0x7fff);
      const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
      bool array = nir_intrinsic_image_array(intr);
      bool layered = array || dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE;
      nir_def *d = nir_imm_int(b, 1);
#if KK_SPARSE_R64
      if (layered) {
         d = load_speculatable(b, 1, 32, nir_iadd_imm(b, desc,
            offsetof(struct kk_storage_image_descriptor, slice_plus_one)), 4);
      }
#endif
      if (size) {
         if (dim == GLSL_SAMPLER_DIM_CUBE)
            d = nir_udiv_imm(b, d, 6);
         nir_def *dims = dim == GLSL_SAMPLER_DIM_1D ? nir_vec2(b, w, d)
                                                    : nir_vec3(b, w, h, d);
         return nir_u2uN(b, nir_trim_vector(b, dims, intr->def.num_components),
                         intr->def.bit_size);
      }
      nir_def *coord = intr->src[1].ssa;
      nir_def *x = nir_channel(b, coord, 0);
      nir_def *y = dim == GLSL_SAMPLER_DIM_1D ? nir_imm_int(b, 0) : nir_channel(b, coord, 1);
      nir_def *z = layered ? nir_channel(b, coord, dim == GLSL_SAMPLER_DIM_1D ? 1 : 2)
                           : nir_imm_int(b, 0);
      valid = nir_iand(b, nir_ult(b, x, w), nir_ult(b, y, h));
      valid = nir_iand(b, valid, nir_ult(b, z, d));
      index = nir_iadd(b, x, nir_imul(b, w, nir_iadd(b, y, nir_imul(b, z, h))));
#if KK_SPARSE_R64
      if (kk_air_sparse_r64_residency()) {
         /* Edge tiles own a whole placement page. The API bounds above
          * prevent reads of the padding outside the logical extent. */
         nir_def *cols = nir_udiv_imm(b, nir_iadd_imm(b, w, KK_R64_TILE_WIDTH - 1),
                                      KK_R64_TILE_WIDTH);
         nir_def *tile_x = nir_udiv_imm(b, x, KK_R64_TILE_WIDTH);
         nir_def *tile_y = nir_udiv_imm(b, y, KK_R64_TILE_HEIGHT);
         nir_def *rows = nir_udiv_imm(b, nir_iadd_imm(b, h, KK_R64_TILE_HEIGHT - 1),
                                      KK_R64_TILE_HEIGHT);
         tile_y = nir_iadd(b, tile_y, nir_imul(b, z, rows));
         nir_def *tile = nir_iadd(b, tile_x, nir_imul(b, tile_y, cols));
         nir_def *row = nir_iadd(b, nir_imul_imm(b, tile, KK_R64_TILE_HEIGHT),
                                 nir_umod_imm(b, y, KK_R64_TILE_HEIGHT));
         nir_def *tiled = nir_iadd(b, nir_imul_imm(b, row, KK_R64_TILE_WIDTH),
                                   nir_umod_imm(b, x, KK_R64_TILE_WIDTH));
         index = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, extent, KK_R64_TILED), 0),
                           tiled, index);
      }
#endif
   } else {
      nir_def *count = nir_build_load_global_constant(
         b, 1, 32, nir_iadd_imm(b, desc, offsetof(struct kk_texel_buffer_descriptor,
                                                  r64_elements)), .align_mul = 4);
      if (size)
         return nir_u2uN(b, count, intr->def.bit_size);
      index = nir_channel(b, intr->src[1].ssa, 0);
      valid = nir_ult(b, index, count);
   }
   nir_def *base = nir_build_load_global_constant(b, 1, 64, desc, .align_mul = 8);
   unsigned access = nir_intrinsic_access(intr) & ~ACCESS_CAN_SPECULATE;
   nir_def *value = NULL;
   nir_def *addr = nir_iadd(b, base, nir_ishl_imm(b, nir_u2u64(b, index), 3));
#if KK_SPARSE_R64
   if (kk_air_sparse_r64_residency()) {
      /* Bound pages may contain zero. Test the mapping, never the data.
       * Dense texel buffers have a null map and use the original bounds. */
      unsigned off = extent ? offsetof(struct kk_storage_image_descriptor, sparse)
                            : offsetof(struct kk_texel_buffer_descriptor, sparse);
      nir_def *table = nir_build_load_global_constant(
         b, 2, 64, nir_iadd_imm(b, desc, off), .align_mul = 8);
      nir_def *map = nir_channel(b, table, 0);
      nir_push_if(b, nir_iand(b, valid, nir_ine_imm(b, map, 0)));
      nir_def *delta = nir_isub(b, addr, nir_channel(b, table, 1));
      nir_def *page = nir_ushr_imm(b, delta, util_logbase2(KOSM_SPARSE_PAGE));
      nir_def *entry = nir_iadd(b, map, nir_ishl_imm(b, page, 2));
      nir_def *bound = nir_ine_imm(b, nir_load_global(b, 1, 32, entry, .align_mul = 4), 0);
      nir_pop_if(b, NULL);
      valid = nir_if_phi(b, bound, valid);
   }
#endif
   nir_push_if(b, valid);
   if (store) {
      nir_build_store_global(b, nir_channel(b, intr->src[3].ssa, 0), addr,
                             .access = access, .align_mul = 8);
   } else if (load) {
      value = nir_load_global(b, 1, 64, addr, .access = access, .align_mul = 8);
      unsigned channels = intr->def.num_components - report;
      if (channels > 1) {
         nir_def *z = nir_imm_int64(b, 0);
         value = nir_trim_vector(b, nir_vec4(b, value, z, z, nir_imm_int64(b, 1)),
                                 channels);
      }
   } else if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      value = nir_global_atomic_swap(b, 64, addr, intr->src[3].ssa,
                                     intr->src[4].ssa, .access = access,
                                     .atomic_op = nir_intrinsic_atomic_op(intr));
   } else {
      value = nir_global_atomic(b, 64, addr, intr->src[3].ssa, .access = access,
                                .atomic_op = nir_intrinsic_atomic_op(intr));
   }
   nir_def *zero = NULL;
   if (value) {
      nir_push_else(b, NULL);
      zero = nir_imm_zero(b, value->num_components, 64);
   }
   nir_pop_if(b, NULL);
   b->shader->info.use_lowered_image_to_global = true;
   if (!value)
      return NULL;
   nir_def *result = nir_if_phi(b, value, zero);
   if (report)
      *residency = nir_b2i64(b, nir_inot(b, valid));
   return result;
}

/* Keep the residency code separate across control flow. AIR supports
 * at most four channels, and copy propagation can fold the final vector
 * directly into the SPIR-V frontend's component extractions. */
static nir_def *
r64_result(nir_builder *b, nir_def *value, nir_def *residency)
{
   if (!residency)
      return value;
   nir_def *components[5];
   for (unsigned i = 0; i < value->num_components; i++)
      components[i] = nir_channel(b, value, i);
   components[value->num_components] = residency;
   return nir_vec(b, components, value->num_components + 1);
}

#if KK_REMOTE
static void lower_image_residency(nir_builder *b, nir_intrinsic_instr *intr, nir_def *resource_addr,
                                  nir_alu_type type, struct lower_descriptors_ctx *ctx);
#endif

static bool
lower_image_intrin(nir_builder *b, nir_intrinsic_instr *intr,
                   struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);

   /* Reads and queries use the texture descriptor; writes and atomics PBE. */
   unsigned offs =
      offsetof(struct kk_storage_image_descriptor, image_gpu_resource_id);

   nir_def *resource_addr = load_resource_addr(b, 1, 64, deref, offs, ctx);

   bool r64 = glsl_get_sampler_result_type(deref->type) == GLSL_TYPE_UINT64 ||
              glsl_get_sampler_result_type(deref->type) == GLSL_TYPE_INT64;
   bool addressable = intr->intrinsic == nir_intrinsic_image_deref_load ||
                      intr->intrinsic == nir_intrinsic_image_deref_store ||
                      intr->intrinsic == nir_intrinsic_image_deref_size ||
                      intr->intrinsic == nir_intrinsic_image_deref_atomic ||
                      intr->intrinsic == nir_intrinsic_image_deref_atomic_swap;
#if KK_SPARSE_R64
   bool report = intr->intrinsic == nir_intrinsic_image_deref_sparse_load &&
                 kk_air_sparse_r64_residency();
   addressable |= report;
#endif
   nir_def *residency = NULL;
   if (r64 && nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF) {
      if (!addressable)
         return false;
      nir_def *value = emit_r64_access(b, intr, resource_addr, NULL, &residency);
      if (value)
         nir_def_replace(&intr->def, r64_result(b, value, residency));
      else
         nir_instr_remove(&intr->instr);
      ctx->added_control_flow |= intr->intrinsic != nir_intrinsic_image_deref_size;
      return true;
   }

   nir_alu_type type;
   if (nir_intrinsic_has_atomic_op(intr)) {
      type = nir_atomic_op_type(nir_intrinsic_atomic_op(intr));
      type |= intr->src[3].ssa->bit_size;
   } else if (nir_intrinsic_has_dest_type(intr)) {
      type = nir_intrinsic_dest_type(intr);
   } else if (nir_intrinsic_has_src_type(intr)) {
      type = nir_intrinsic_src_type(intr);
   } else {
      type = nir_type_uint32;
   }

   /* The texels of the texture before a storage texel buffer's first. */
   nir_def *first_texel = NULL;
   if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF) {
      nir_def *layout = load_speculatable(
         b, 1, 32,
         nir_iadd_imm(b, resource_addr,
                      offsetof(struct kk_texel_buffer_descriptor, layout)),
         4);
      first_texel = nir_ushr_imm(b, layout, KK_TEXEL_BUFFER_FIRST_SHIFT);
   }

   nir_variable *var = nir_deref_instr_get_variable(deref);
#if KK_SPARSE_R64
   /* One shader may receive dense and sparse descriptors in the same
    * array. Construct the texture handle only on the ordinary path. */
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool sparse = r64 && addressable && kk_air_sparse_r64_images() &&
                 (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_2D ||
                  dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE);
   nir_def *raw = NULL;
   if (sparse) {
      nir_def *extent = load_speculatable(
         b, 1, 32, nir_iadd_imm(b, resource_addr,
            offsetof(struct kk_storage_image_descriptor, sparse_extent)), 4);
      nir_push_if(b, nir_ine_imm(b, extent, 0));
      raw = emit_r64_access(b, intr, resource_addr, extent, &residency);
      nir_push_else(b, NULL);
   }
#endif
   nir_def *handle = nir_load_texture_handle_kk(
      b, 1, 64, resource_addr, .dest_type = type,
      .image_dim = nir_intrinsic_image_dim(intr),
      .image_array = nir_intrinsic_image_array(intr),
      .access = nir_intrinsic_access(intr) | var->data.access,
      .flags = msl_convert_access_flag(var->data.access));

#if KK_SPARSE_R64
   if (sparse) {
      nir_intrinsic_instr *dense =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      if (report) {
         dense->intrinsic = nir_intrinsic_image_deref_load;
         dense->def.num_components = --dense->num_components;
      }
      nir_builder_instr_insert(b, &dense->instr);
      nir_rewrite_image_intrinsic(dense, handle, nir_image_intrinsic_type_bindless);
      nir_def *resident = report ? nir_imm_int64(b, 0) : NULL;
      nir_pop_if(b, NULL);
      if (raw) {
         nir_def *value = nir_if_phi(b, raw, &dense->def);
         if (report)
            residency = nir_if_phi(b, residency, resident);
         nir_def_replace(&intr->def, r64_result(b, value, residency));
      } else {
         nir_instr_remove(&intr->instr);
      }
      ctx->added_control_flow = true;
      return true;
   }
#endif
   nir_rewrite_image_intrinsic(intr, handle, nir_image_intrinsic_type_bindless);
   if (first_texel && intr->intrinsic == nir_intrinsic_bindless_image_size) {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *size = nir_isub(
         b, &intr->def, nir_u2uN(b, first_texel, intr->def.bit_size));
      nir_def_rewrite_uses_after(&intr->def, size);
   } else if (first_texel) {
      /* Saturating: an index past the end must not come around to a texel. */
      nir_def *coord = intr->src[1].ssa;
      nir_def *x = nir_uadd_sat(b, nir_u2u32(b, nir_channel(b, coord, 0)),
                                first_texel);
      nir_src_rewrite(&intr->src[1],
                      nir_vector_insert_imm(
                         b, coord, nir_u2uN(b, x, coord->bit_size), 0));
   }
#if KK_REMOTE
   if (intr->intrinsic == nir_intrinsic_bindless_image_sparse_load) {
      lower_image_residency(b, intr, resource_addr, type, ctx);
      return true; /* a sparse image is no 3D one */
   }
#endif
#if KK_SHADER_2D_VIEW_OF_3D
   if (ctx->lower_2d_views_of_3d &&
       nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D &&
       !nir_intrinsic_image_array(intr)) {
      lower_2d_storage_view(b, intr, resource_addr, handle);
      ctx->added_control_flow = true;
   }
#endif

   return true;
}

static bool
try_lower_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                 struct lower_descriptors_ctx *ctx)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_vulkan_descriptor:
      return try_lower_load_vulkan_descriptor(b, intrin, ctx);

   case nir_intrinsic_load_workgroup_size:
      UNREACHABLE("Should have been lowered by nir_lower_cs_intrinsics()");

   case nir_intrinsic_load_base_workgroup_id:
      return lower_sysval_to_root_table(b, intrin, cs.base_group);

   case nir_intrinsic_load_blend_const_color_rgba:
      return lower_sysval_to_root_table(b, intrin, draw.blend_constant);

   case nir_intrinsic_load_clip_z_coeff:
      return lower_sysval_to_root_table(b, intrin, draw.clip_z_coeff);

   case nir_intrinsic_load_is_depth_clamp_emulated_kk: {
      unsigned offset = kk_root_descriptor_offset(draw.emulate_depth_clamp);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 8, nir_imm_int(b, offset), 1);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 1));
      return true;
   }

   case nir_intrinsic_load_is_viewport_z_transform_emulated_kk: {
      unsigned offset = kk_root_descriptor_offset(draw.emulate_viewport_z);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 8, nir_imm_int(b, offset), 1);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 1));
      return true;
   }

   case nir_intrinsic_load_viewport_z_range_kk: {
      unsigned offset = kk_root_descriptor_offset(draw.viewport_z_range);
      assert((offset & 3) == 0 && "aligned");
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *vp_offset =
         nir_imul_imm(b, intrin->src[0].ssa, sizeof(float) * 2u);
      nir_def *root_offset = nir_iadd_imm(b, vp_offset, offset);
      nir_def *val = load_root(b, 2, 32, root_offset, 4);
      nir_def_rewrite_uses(&intrin->def, val);
      return true;
   }

   case nir_intrinsic_load_push_constant:
      return lower_load_push_constant(b, intrin, ctx);

   case nir_intrinsic_load_draw_id:
      return lower_sysval_to_per_draw(b, intrin, draw_id);

#if KK_REMOTE
   /* A code is 0 when all is there (nir_to_air.c, emit_r64_access). */
   case nir_intrinsic_is_sparse_texels_resident:
   case nir_intrinsic_sparse_residency_code_and:
      b->cursor = nir_before_instr(&intrin->instr);
      if (intrin->intrinsic == nir_intrinsic_sparse_residency_code_and) {
         nir_def_replace(&intrin->def, nir_ior(b, intrin->src[0].ssa, intrin->src[1].ssa));
      } else {
         nir_def *resident = nir_ieq_imm(b, intrin->src[0].ssa, 0);
         nir_def_replace(&intrin->def, nir_b2bN(b, resident, intrin->def.bit_size));
      }
      return true;
#endif
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_store_block_agx:
   case nir_intrinsic_image_deref_levels:
      return lower_image_intrin(b, intrin, ctx);

   default:
      return false;
   }
}

#if KK_REMOTE
/* The residency code of texel x of a texel buffer's texture, which the
 * descriptor at desc is of: that of its tile in the texture beside the sparse
 * buffer (kk_tiled.h). Where there is none, there is memory. */
static nir_def *
texel_buffer_residency(nir_builder *b, nir_def *desc, nir_def *x, unsigned bits,
                       struct lower_descriptors_ctx *ctx)
{
   nir_def *addr = nir_iadd_imm(b, desc, offsetof(struct kk_texel_buffer_descriptor, residency_gpu_resource_id));
   nir_def *id = load_speculatable(b, 1, 64, addr, 8);
   nir_push_if(b, nir_ine_imm(b, id, 0));
   nir_def *where = load_speculatable(
      b, 2, 32, nir_iadd_imm(b, desc, offsetof(struct kk_texel_buffer_descriptor, residency_tile)), 8);
   nir_def *at = nir_channel(b, where, 1);
   nir_def *byte = nir_iadd(b, nir_ishl(b, nir_u2u64(b, x), nir_ushr_imm(b, at, 16)),
                            nir_u2u64(b, nir_iand_imm(b, at, 0xffff)));
   nir_def *tile = nir_iadd(b, nir_u2u32(b, nir_ushr_imm(b, byte, 16)), nir_channel(b, where, 0));
   nir_def *row = nir_udiv_imm(b, tile, KK_RESIDENCY_COLS);
   nir_def *p = nir_vec3(b, nir_imul_imm(b, nir_umod_imm(b, tile, KK_RESIDENCY_COLS), KK_RESIDENCY_TEXELS),
                         nir_imul_imm(b, nir_umod_imm(b, row, KK_RESIDENCY_ROWS), KK_RESIDENCY_TEXELS),
                         nir_udiv_imm(b, row, KK_RESIDENCY_ROWS));
   nir_def *handle = nir_load_texture_handle_kk(b, 1, 64, addr, .dest_type = nir_type_uint32,
                                                .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true);
   nir_tex_instr *txf = nir_tex_instr_create(b->shader, 3);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txf->is_array = true;
   txf->is_sparse = true;
   txf->coord_components = 3;
   txf->dest_type = nir_type_uint32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, p);
   txf->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&txf->instr, &txf->def, nir_tex_instr_dest_size(txf), 32);
   nir_builder_instr_insert(b, &txf->instr);
   nir_def *code = nir_u2uN(b, nir_channel(b, &txf->def, 4), bits);
   nir_push_else(b, NULL);
   nir_def *there = nir_imm_intN_t(b, 0, bits);
   nir_pop_if(b, NULL);
   ctx->added_control_flow = true;
   return nir_if_phi(b, code, there);
}

/* def, a sparse read of a texel buffer, becomes value with code behind it. */
static void
replace_sparse(nir_builder *b, nir_def *def, nir_def *value, nir_def *code)
{
   nir_def *c[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < value->num_components; i++)
      c[i] = nir_channel(b, value, i);
   c[value->num_components] = code;
   nir_def_replace(def, nir_vec(b, c, value->num_components + 1));
}
#endif

/* A texel buffer fetch or size. The descriptor says at run time where in the
 * texture the view starts and whether an element is three texels of it (see
 * kk_texel_buffer_descriptor). Such a fetch reads three texels and sets alpha
 * to one, the size is divided by three. Called with tex already lowered to a
 * texture handle.
 */
static void
lower_texel_buffer_layout(nir_builder *b, nir_tex_instr *tex,
                          nir_deref_instr *deref,
                          struct lower_descriptors_ctx *ctx)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF ||
       (tex->op != nir_texop_txf && tex->op != nir_texop_txs))
      return;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *layout = load_resource_deref_desc(
      b, 1, 32, deref, offsetof(struct kk_texel_buffer_descriptor, layout), ctx);
   nir_def *three =
      nir_test_mask(b, layout, KK_TEXEL_BUFFER_THREE_COMPONENT);
   nir_def *first_texel =
      nir_ushr_imm(b, layout, KK_TEXEL_BUFFER_FIRST_SHIFT);

   if (tex->op == nir_texop_txs) {
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *size = nir_isub(b, &tex->def,
                               nir_u2uN(b, first_texel, tex->def.bit_size));
      nir_def *res = nir_bcsel(b, three, nir_udiv_imm(b, size, 3), size);
      nir_def_rewrite_uses_after(&tex->def, res);
      return;
   }

   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   assert(coord_idx >= 0);
   nir_def *coord = tex->src[coord_idx].src.ssa;
   unsigned n = tex->def.num_components, bits = tex->def.bit_size;

#if KK_REMOTE
   if (tex->is_sparse) {
      nir_def *desc = load_resource_addr(b, 1, 64, deref, 0, ctx);
      /* Of a three component element, its first and its last byte's. */
      nir_def *x = nir_uadd_sat(b, nir_bcsel(b, three, nir_imul_imm(b, coord, 3), coord), first_texel);
      nir_def *end = nir_uadd_sat(b, x, nir_bcsel(b, three, nir_imm_int(b, 2), nir_imm_int(b, 0)));
      nir_def *code = nir_ior(b, texel_buffer_residency(b, desc, x, bits, ctx),
                              texel_buffer_residency(b, desc, end, bits, ctx));
      nir_tex_instr *plain = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      plain->is_sparse = false;
      plain->def.num_components = n - 1;
      nir_builder_instr_insert(b, &plain->instr);
      replace_sparse(b, &tex->def, &plain->def, code);
      tex = plain;
      b->cursor = nir_before_instr(&tex->instr);
      n--;
   }
#endif

   ctx->added_control_flow = true;
   nir_push_if(b, three);
   nir_def *comps[4];
   {
      /* An index past the last element stays past it after the multiply and
       * the at most KK_MIN_TEXEL_BUFFER_ALIGNMENT + 2 added to it. */
      nir_def *element = nir_umin_imm(
         b, coord, (UINT32_MAX - KK_MIN_TEXEL_BUFFER_ALIGNMENT) / 3 - 1);
      nir_def *first =
         nir_iadd(b, nir_imul_imm(b, element, 3), first_texel);
      for (unsigned c = 0; c < 3; c++) {
         nir_def *index = nir_iadd_imm(b, first, c);
         nir_tex_instr *part =
            nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
         /* Not yet inserted: its sources are in no use list. */
         part->src[coord_idx].src = nir_src_for_ssa(index);
         nir_builder_instr_insert(b, &part->instr);
         comps[c] = nir_channel(b, &part->def, 0);
      }
      comps[3] = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float
                    ? nir_imm_floatN_t(b, 1.0, bits)
                    : nir_imm_intN_t(b, 1, bits);
   }
   nir_def *rgb = nir_vec(b, comps, n);
   nir_push_else(b, NULL);
   nir_def *index = nir_uadd_sat(b, coord, first_texel);
   nir_tex_instr *whole =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   whole->src[coord_idx].src = nir_src_for_ssa(index);
   nir_builder_instr_insert(b, &whole->instr);
   nir_pop_if(b, NULL);

   nir_def_replace(&tex->def, nir_if_phi(b, rgb, &whole->def));
}

#if KK_REMOTE
/* The residency code of a sparse read, for descriptors whose view Metal gives
 * the wrong one for (kk_image_view.c). levels is the descriptor's word, 0 for
 * all others. Then the same is read once more through the view of all levels,
 * and only the code is taken from it. This ends the branch where that is done
 * and puts own, the read, with second, the other code, in place of def. */
static void
finish_residency(nir_builder *b, nir_def *def, nir_def *own, nir_def *second,
                 struct lower_descriptors_ctx *ctx)
{
   const unsigned last = def->num_components - 1;
   nir_push_else(b, NULL);
   nir_def *first = nir_channel(b, own, last);
   nir_pop_if(b, NULL);
   nir_def *code = nir_if_phi(b, second, first);
   nir_def_replace(def, nir_vector_insert_imm(b, own, code, last));
   ctx->added_control_flow = true;
}

static void
lower_tex_residency(nir_builder *b, nir_tex_instr *tex, nir_deref_instr *deref,
                    unsigned plane_offset_B, struct lower_descriptors_ctx *ctx)
{
   if (!tex->is_sparse || tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *levels = nir_u2u32(b, load_resource_deref_desc(
      b, 1, 16, deref, plane_offset_B + offsetof(struct kk_sampled_image_descriptor, residency_levels), ctx));
   nir_def *addr = load_resource_addr(
      b, 1, 64, deref,
      plane_offset_B + offsetof(struct kk_sampled_image_descriptor, residency_gpu_resource_id), ctx);

   nir_tex_instr *own = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   nir_builder_instr_insert(b, &own->instr);
   nir_push_if(b, nir_ine_imm(b, levels, 0));
   nir_def *first = nir_iand_imm(b, levels, 0xff), *last = nir_ushr_imm(b, levels, 8);
   nir_def *handle =
      tex->is_shadow ? nir_load_depth_texture_kk(b, 1, 64, addr, .image_dim = tex->sampler_dim,
                                                 .image_array = tex->is_array)
                     : nir_load_texture_handle_kk(b, 1, 64, addr, .dest_type = tex->dest_type,
                                                  .image_dim = tex->sampler_dim, .image_array = tex->is_array);
   nir_tex_instr *again = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   const int h = nir_tex_instr_src_index(again, nir_tex_src_texture_handle);
   again->src[h].src = nir_src_for_ssa(handle);
   nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);

   switch (tex->op) {
   case nir_texop_tg4: {
      /* No level can be named. The four texels are those of a bilinear read
       * of that level: read one by one, held to the edge. */
      nir_def *uv = nir_get_tex_src(tex, nir_tex_src_coord);
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D)
         break;
      nir_tex_instr *size_of = nir_tex_instr_create(b->shader, 2);
      size_of->op = nir_texop_txs;
      size_of->sampler_dim = tex->sampler_dim;
      size_of->is_array = tex->is_array;
      size_of->is_shadow = tex->is_shadow;
      size_of->dest_type = nir_type_uint32;
      size_of->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      size_of->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, first);
      nir_def_init(&size_of->instr, &size_of->def, nir_tex_instr_dest_size(size_of), 32);
      nir_builder_instr_insert(b, &size_of->instr);
      nir_def *size = nir_trim_vector(b, &size_of->def, 2);
      nir_def *at = nir_f2i32(b, nir_ffloor(b, nir_fadd_imm(
         b, nir_fmul(b, nir_f2f32(b, nir_trim_vector(b, uv, 2)), nir_u2f32(b, size)), -0.5)));
      nir_def *offset = nir_get_tex_src(tex, nir_tex_src_offset);
      if (offset)
         at = nir_iadd(b, at, nir_i2i32(b, nir_trim_vector(b, offset, 2)));
      nir_def *missing = NULL;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *p = nir_iadd(b, at, nir_imm_ivec2(b, i & 1, i >> 1));
         p = nir_imax_imm(b, nir_imin(b, p, nir_iadd_imm(b, size, -1)), 0);
         if (tex->is_array)
            p = nir_vec3(b, nir_channel(b, p, 0), nir_channel(b, p, 1),
                         nir_f2i32(b, nir_fround_even(b, nir_f2f32(b, nir_channel(b, uv, 2)))));
         nir_tex_instr *one = nir_tex_instr_create(b->shader, 3);
         one->op = nir_texop_txf;
         one->sampler_dim = tex->sampler_dim;
         one->is_array = tex->is_array;
         one->is_sparse = true;
         one->coord_components = p->num_components;
         one->dest_type = tex->dest_type;
         /* a depth texture's handle is of another kind */
         one->is_shadow = tex->is_shadow;
         one->is_new_style_shadow = tex->is_new_style_shadow;
         one->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
         one->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, p);
         one->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, first);
         nir_def_init(&one->instr, &one->def, nir_tex_instr_dest_size(one), tex->def.bit_size);
         nir_builder_instr_insert(b, &one->instr);
         nir_def *code = nir_channel(b, &one->def, one->def.num_components - 1);
         missing = missing ? nir_ior(b, missing, code) : code;
      }
      finish_residency(b, &tex->def, &own->def, missing, ctx);
      return;
   }
   case nir_texop_txf:
      again->src[nir_tex_instr_src_index(again, nir_tex_src_lod)].src =
         nir_src_for_ssa(nir_iadd(b, nir_u2u32(b, lod), first));
      break;
   case nir_texop_txl:
      again->src[nir_tex_instr_src_index(again, nir_tex_src_lod)].src = nir_src_for_ssa(
         nir_fmin(b, nir_fadd(b, nir_fmax_imm(b, nir_f2f32(b, lod), 0.0), nir_u2f32(b, first)),
                  nir_u2f32(b, last)));
      break;
   default: {
      /* The level comes from derivatives, which count from the image's own
       * size: held to the view's first here, but not to its last. */
      const int m = nir_tex_instr_src_index(again, nir_tex_src_min_lod);
      nir_def *least = nir_u2f32(b, first);
      if (m >= 0) {
         least = nir_fadd(b, nir_fmax_imm(b, nir_f2f32(b, tex->src[m].src.ssa), 0.0), least);
         again->src[m].src = nir_src_for_ssa(least);
      } else {
         nir_builder_instr_insert(b, &again->instr);
         nir_tex_instr_add_src(again, nir_tex_src_min_lod, least);
         finish_residency(b, &tex->def, &own->def, nir_channel(b, &again->def, again->def.num_components - 1), ctx);
         return;
      }
      break;
   }
   }
   nir_builder_instr_insert(b, &again->instr);
   finish_residency(b, &tex->def, &own->def, nir_channel(b, &again->def, again->def.num_components - 1), ctx);
}

static void
lower_image_residency(nir_builder *b, nir_intrinsic_instr *intr, nir_def *resource_addr,
                      nir_alu_type type, struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);
   if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF) {
      nir_def *x = nir_u2u32(b, nir_channel(b, intr->src[1].ssa, 0));
      nir_def *code = texel_buffer_residency(b, resource_addr, x, intr->def.bit_size, ctx);
      nir_intrinsic_instr *plain = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      plain->intrinsic = nir_intrinsic_bindless_image_load;
      plain->def.num_components = --plain->num_components;
      nir_builder_instr_insert(b, &plain->instr);
      replace_sparse(b, &intr->def, &plain->def, code);
      return;
   }
   nir_intrinsic_instr *own = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   nir_builder_instr_insert(b, &own->instr);
   nir_def *level = load_speculatable(
      b, 1, 32, nir_iadd_imm(b, resource_addr, offsetof(struct kk_storage_image_descriptor, residency_level)), 4);
   nir_push_if(b, nir_ine_imm(b, level, 0));
   nir_def *handle = nir_load_texture_handle_kk(
      b, 1, 64,
      nir_iadd_imm(b, resource_addr, offsetof(struct kk_storage_image_descriptor, residency_gpu_resource_id)),
      .dest_type = type, .image_dim = nir_intrinsic_image_dim(intr), .image_array = nir_intrinsic_image_array(intr),
      .access = ACCESS_NON_WRITEABLE, .flags = msl_convert_access_flag(ACCESS_NON_WRITEABLE));
   nir_intrinsic_instr *again = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   again->src[0] = nir_src_for_ssa(handle);
   again->src[3] = nir_src_for_ssa(nir_u2uN(b, level, intr->src[3].ssa->bit_size));
   nir_builder_instr_insert(b, &again->instr);
   finish_residency(b, &intr->def, &own->def, nir_channel(b, &again->def, again->def.num_components - 1), ctx);
}
#endif

static nir_def *
fetch_bilinear_texel(nir_builder *b, nir_def *texture, nir_def *coord)
{
   nir_tex_instr *fetch = nir_tex_instr_create(b->shader, 3);
   fetch->op = nir_texop_txf;
   fetch->sampler_dim = GLSL_SAMPLER_DIM_2D;
   fetch->coord_components = 2;
   fetch->dest_type = nir_type_float32;
   fetch->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture);
   fetch->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   fetch->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&fetch->instr, &fetch->def, 4, 32);
   nir_builder_instr_insert(b, &fetch->instr);
   return &fetch->def;
}

/* Preserve the fractional texel weights through the final mix. Restrict
 * the branch to dynamically uniform descriptors so an implicit-LOD native
 * sample in the fallback still sees the entire derivative group.
 */
static void
lower_precise_bilinear(nir_builder *b, nir_tex_instr *tex,
                        nir_deref_instr *image, nir_deref_instr *sampler,
                        struct lower_descriptors_ctx *ctx)
{
   if (b->shader->info.stage != MESA_SHADER_FRAGMENT ||
       tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_array || tex->is_shadow || tex->is_sparse ||
       tex->texture_non_uniform || tex->sampler_non_uniform ||
       tex->backend_flags != 0 || tex->dest_type != nir_type_float32 ||
       tex->def.num_components != 4 || tex->num_srcs != 3)
      return;

   nir_def *uv = nir_get_tex_src(tex, nir_tex_src_coord);
   nir_def *handle = nir_get_tex_src(tex, nir_tex_src_texture_handle);
   if (!uv || !handle || uv->num_components != 2 || uv->bit_size != 32)
      return;

   nir_def *size = load_resource_deref_desc(
      b, 2, 32, image, offsetof(struct kk_sampled_image_descriptor, bilinear_size),
      ctx);
   nir_def *linear = load_resource_deref_desc(
      b, 1, 32, sampler,
      offsetof(struct kk_sampled_image_descriptor, bilinear_sampler), ctx);
   nir_def *use = nir_iand(b, nir_ine_imm(b, nir_channel(b, size, 0), 0),
                           nir_ine_imm(b, linear, 0));

   ctx->added_control_flow = true;
   nir_push_if(b, use);
   /* Clamp before converting to an integer, including for large UVs. */
   nir_def *xy = nir_fadd_imm(b, nir_fmul(b, nir_fsat(b, uv), nir_u2f32(b, size)),
                              -0.5f);
   nir_def *weight = nir_ffract(b, xy);
   nir_def *base = nir_f2i32(b, nir_ffloor(b, xy));
   nir_def *last = nir_iadd_imm(b, size, -1);
   nir_def *p = nir_imax_imm(b, base, 0);
   nir_def *q = nir_imin(b, nir_iadd_imm(b, base, 1), last);
   nir_def *tr = nir_vec2(b, nir_channel(b, q, 0), nir_channel(b, p, 1));
   nir_def *bl = nir_vec2(b, nir_channel(b, p, 0), nir_channel(b, q, 1));
   nir_def *wx = nir_channel(b, weight, 0);
   nir_def *top = nir_flrp(b, fetch_bilinear_texel(b, handle, p),
                           fetch_bilinear_texel(b, handle, tr), wx);
   nir_def *bottom = nir_flrp(b, fetch_bilinear_texel(b, handle, bl),
                              fetch_bilinear_texel(b, handle, q), wx);
   nir_def *result = nir_flrp(b, top, bottom, nir_channel(b, weight, 1));
   b->shader->info.flrp_lowered = false;
   nir_push_else(b, NULL);
   nir_instr *native = nir_instr_clone(b->shader, &tex->instr);
   nir_builder_instr_insert(b, native);
   nir_pop_if(b, NULL);
   nir_def_replace(&tex->def,
                   nir_if_phi(b, result, &nir_instr_as_tex(native)->def));
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex,
          struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&tex->instr);

   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   if (!texture) {
      assert(!sampler);
      return false;
   }

   nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;
   const uint64_t plane_offset_B =
      plane * sizeof(struct kk_sampled_image_descriptor);

   /* LOD bias is passed in the descriptor set, rather than embedded into
    * the sampler descriptor. There's no spot in the hardware descriptor,
    * plus this saves on precious sampler heap spots.
    */
   if (tex->op == nir_texop_lod_bias) {
      unsigned offs =
         offsetof(struct kk_sampled_image_descriptor, sampler_lod_bias_fp16);

      nir_def *bias = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, bias);
      return true;
   }

   if (tex->op == nir_texop_image_min_lod_agx) {
      assert(tex->dest_type == nir_type_float16 ||
             tex->dest_type == nir_type_uint16);

      unsigned offs =
         tex->dest_type == nir_type_float16
            ? offsetof(struct kk_sampled_image_descriptor, image_min_lod_fp16)
            : offsetof(struct kk_sampled_image_descriptor,
                       image_min_lod_uint16);

      nir_def *min = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, min);
      return true;
   }

   if (tex->op == nir_texop_has_custom_border_color_agx) {
      unsigned offs = offsetof(struct kk_sampled_image_descriptor,
                               clamp_0_sampler_index_or_negative);

      nir_def *res = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, nir_ige_imm(b, res, 0));
      return true;
   }

   if (tex->op == nir_texop_custom_border_color_agx) {
      unsigned offs = offsetof(struct kk_sampled_image_descriptor, border);

      nir_def *border = load_resource_deref_desc(
         b, 4, 32, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_alu_type T = nir_alu_type_get_base_type(tex->dest_type);
      border = nir_convert_to_bit_size(b, border, T, tex->def.bit_size);

      nir_def_replace(&tex->def, border);
      return true;
   }

   {
      unsigned offs =
         offsetof(struct kk_sampled_image_descriptor, image_gpu_resource_id);

      nir_def *resource_addr = load_resource_addr(
         b, 1, 64, nir_src_as_deref(nir_src_for_ssa(texture)),
         plane_offset_B + offs, ctx);

      nir_def *handle = NULL;
      if (tex->is_shadow) {
         handle = nir_load_depth_texture_kk(b, 1, 64, resource_addr,
                                            .image_dim = tex->sampler_dim,
                                            .image_array = tex->is_array);
      } else {
         handle = nir_load_texture_handle_kk(
            b, 1, 64, resource_addr, .dest_type = tex->dest_type,
            .image_dim = tex->sampler_dim, .image_array = tex->is_array);
      }
      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
   }

   if (sampler != NULL) {
      unsigned offs =
         offsetof(struct kk_sampled_image_descriptor, sampler_index);

      bool clamp_to_0 = tex->backend_flags & KK_TEXTURE_FLAG_CLAMP_TO_0;
      if (clamp_to_0)
         offs = offsetof(struct kk_sampled_image_descriptor,
                         clamp_0_sampler_index_or_negative);

      nir_def *index = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle,
                            nir_load_sampler_handle_kk(b, index));
   }

   if (tex->op == nir_texop_lod) {
      nir_def *lod_min = nir_f2f32(
         b, load_resource_deref_desc(
               b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
               plane_offset_B + offsetof(struct kk_sampled_image_descriptor,
                                         sampler_lod_min_fp16),
               ctx));
      nir_def *lod_max = nir_f2f32(
         b, load_resource_deref_desc(
               b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
               plane_offset_B + offsetof(struct kk_sampled_image_descriptor,
                                         sampler_lod_max_fp16),
               ctx));

      nir_tex_instr_add_src(tex, nir_tex_src_min_lod, lod_min);
      nir_tex_instr_add_src(tex, nir_tex_src_max_lod_kk, lod_max);
   }

   if (KK_REMOTE && KK_EXPERIMENTAL(PRECISE_BILINEAR) && sampler &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !plane_ssa) {
      lower_precise_bilinear(b, tex, nir_src_as_deref(nir_src_for_ssa(texture)),
                              nir_src_as_deref(nir_src_for_ssa(sampler)), ctx);
   } else {
      lower_texel_buffer_layout(b, tex, nir_src_as_deref(nir_src_for_ssa(texture)),
                               ctx);
   }
#if KK_REMOTE
   lower_tex_residency(b, tex, nir_src_as_deref(nir_src_for_ssa(texture)), plane_offset_B, ctx);
#endif

   return true;
}

static bool
try_lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *_data)
{
   struct lower_descriptors_ctx *ctx = _data;

   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), ctx);
   case nir_instr_type_intrinsic:
      return try_lower_intrin(b, nir_instr_as_intrinsic(instr), ctx);
   default:
      return false;
   }
}

static bool
lower_ssbo_resource_index(nir_builder *b, nir_intrinsic_instr *intrin,
                          const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   nir_def *index = intrin->src[0].ssa;

   const struct kk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   nir_def *binding_addr;
   uint8_t binding_stride;
   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      nir_def *set_addr = load_descriptor_set_addr(b, set, ctx);
      binding_addr = nir_iadd_imm(b, set_addr, binding_layout->offset);
      binding_stride = binding_layout->stride;
      break;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      nir_def *root_desc_addr = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);

      nir_def *dynamic_buffer_start =
         nir_iadd_imm(b, load_dynamic_buffer_start(b, set, ctx),
                      binding_layout->dynamic_buffer_index);

      nir_def *dynamic_binding_offset =
         nir_iadd_imm(b,
                      nir_imul_imm(b, dynamic_buffer_start,
                                   sizeof(struct kk_buffer_address)),
                      kk_root_descriptor_offset(dynamic_buffers));

      binding_addr =
         nir_iadd(b, root_desc_addr, nir_u2u64(b, dynamic_binding_offset));
      binding_stride = sizeof(struct kk_buffer_address);
      break;
   }

   default:
      UNREACHABLE("Not an SSBO descriptor");
   }

   /* Tuck the stride in the top 8 bits of the binding address */
   binding_addr = nir_ior_imm(b, binding_addr, (uint64_t)binding_stride << 56);

   const uint32_t binding_size = binding_layout->array_size * binding_stride;
   nir_def *offset_in_binding = nir_imul_imm(b, index, binding_stride);

   nir_def *addr = nir_vec4(b, nir_unpack_64_2x32_split_x(b, binding_addr),
                            nir_unpack_64_2x32_split_y(b, binding_addr),
                            nir_imm_int(b, binding_size), offset_in_binding);

   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_ssbo_resource_reindex(nir_builder *b, nir_intrinsic_instr *intrin,
                            const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;
   nir_def *index = intrin->src[1].ssa;

   nir_def *addr_high32 = nir_channel(b, addr, 1);
   nir_def *stride = nir_ushr_imm(b, addr_high32, 24);
   nir_def *offset = nir_imul(b, index, stride);

   addr = nir_build_addr_iadd(b, addr, ctx->ssbo_addr_format, nir_var_mem_ssbo,
                              offset);
   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_load_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                           const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;

   nir_def *desc;
   switch (ctx->ssbo_addr_format) {
   case nir_address_format_64bit_global_32bit_offset: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(b, 4, 32, base, offset,
                                             .align_mul = 16, .align_offset = 0,
                                             .access = ACCESS_CAN_SPECULATE);
      break;
   }

   case nir_address_format_64bit_bounded_global: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *size = nir_channel(b, addr, 2);
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_bounded(
         b, 4, 32, base, offset, size, .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE);
      break;
   }

   default:
      UNREACHABLE("Unknown address mode");
   }

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
lower_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      return lower_ssbo_resource_index(b, intr, ctx);
   case nir_intrinsic_vulkan_resource_reindex:
      return lower_ssbo_resource_reindex(b, intr, ctx);
   case nir_intrinsic_load_vulkan_descriptor:
      return lower_load_ssbo_descriptor(b, intr, ctx);
   default:
      return false;
   }
}

#if KK_RAY_QUERY
enum as_src_kind {
   AS_SRC_UNKNOWN = 0,
   AS_SRC_DESCRIPTOR = 1,
   AS_SRC_ADDRESS = 2,
   AS_SRC_MIXED = 3,
};

static enum as_src_kind
classify_as_def(nir_def *def, unsigned depth)
{
   if (depth > 16)
      return AS_SRC_ADDRESS;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor &&
          nir_intrinsic_desc_type(intr) ==
             nir_descriptor_type_acceleration_structure)
         return AS_SRC_DESCRIPTOR;
      return AS_SRC_ADDRESS;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov)
         return classify_as_def(alu->src[0].src.ssa, depth + 1);
      if (alu->op == nir_op_bcsel) {
         return classify_as_def(alu->src[1].src.ssa, depth + 1) |
                classify_as_def(alu->src[2].src.ssa, depth + 1);
      }
      return AS_SRC_ADDRESS;
   }
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      enum as_src_kind kind = AS_SRC_UNKNOWN;
      nir_foreach_phi_src(src, phi) {
         if (src->src.ssa == def)
            continue;
         kind |= classify_as_def(src->src.ssa, depth + 1);
         if (kind == AS_SRC_MIXED)
            break;
      }
      return kind ? kind : AS_SRC_ADDRESS;
   }
   return AS_SRC_ADDRESS;
}

static nir_def *
load_as_resource_id_from_va(nir_builder *b, nir_def *va)
{
   /* OpConvertUToAccelerationStructureKHR supplies the AS VkDeviceAddress;
    * kosm_as_header holds the 64-bit MTLResourceID at offset 8. Guard null. */
   nir_push_if(b, nir_ine_imm(b, va, 0));
   nir_def *addr =
      nir_iadd_imm(b, va, offsetof(struct kosm_as_header, resource_id));
   nir_def *id = nir_load_global(b, 1, 64, addr, .align_mul = 8);
   nir_push_else(b, NULL);
   nir_def *zero = nir_imm_int64(b, 0);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, id, zero);
}

/* Of a structure known by its address, its resource ID and the address of its
 * instances' shader binding table offsets, in one vector. */
static nir_def *
load_as_id_and_sbt_offsets_from_va(nir_builder *b, nir_def *va)
{
   nir_push_if(b, nir_ine_imm(b, va, 0));
   nir_def *id = nir_load_global(
      b, 1, 64,
      nir_iadd_imm(b, va, offsetof(struct kosm_as_header, resource_id)),
      .align_mul = 8);
   nir_def *offsets = nir_load_global(
      b, 1, 64,
      nir_iadd_imm(b, va, offsetof(struct kosm_as_header, sbt_offsets)),
      .align_mul = 8);
   nir_def *both = nir_vec2(b, id, offsets);
   nir_push_else(b, NULL);
   nir_def *none = nir_imm_zero(b, 2, 64);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, both, none);
}

static nir_def *
resolve_as_src(nir_builder *b, nir_def *def, unsigned depth)
{
   enum as_src_kind kind = classify_as_def(def, 0);
   if (kind == AS_SRC_DESCRIPTOR)
      return def;
   if (kind == AS_SRC_ADDRESS || depth > 16)
      return load_as_resource_id_from_va(b, def);

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov) {
         nir_def *s = nir_channel(b, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         return resolve_as_src(b, s, depth + 1);
      }
      if (alu->op == nir_op_bcsel) {
         nir_def *cond = nir_channel(b, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_def *t = nir_channel(b, alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         nir_def *f = nir_channel(b, alu->src[2].src.ssa, alu->src[2].swizzle[0]);
         nir_push_if(b, cond);
         nir_def *rt = resolve_as_src(b, t, depth + 1);
         nir_push_else(b, NULL);
         nir_def *rf = resolve_as_src(b, f, depth + 1);
         nir_pop_if(b, NULL);
         return nir_if_phi(b, rt, rf);
      }
   }
   return load_as_resource_id_from_va(b, def);
}

static bool
lower_rq_initialize_as(nir_builder *b, nir_intrinsic_instr *intrin, void *_data)
{
   (void)_data;
   unsigned as_src;
   if (intrin->intrinsic == nir_intrinsic_rq_initialize)
      as_src = 1;
   else if (intrin->intrinsic == nir_intrinsic_trace_ray ||
            intrin->intrinsic == nir_intrinsic_rt_trace_ray)
      as_src = 0;
   else
      return false;

   /* Resolved before: an ID and a table's address */
   nir_def *as = intrin->src[as_src].ssa;
   if (as->num_components == 2)
      return false;

   const enum as_src_kind kind = classify_as_def(as, 0);
   if (kind == AS_SRC_DESCRIPTOR)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *resolved = as_src == 0 && kind == AS_SRC_ADDRESS
                          ? load_as_id_and_sbt_offsets_from_va(b, as)
                          : resolve_as_src(b, as, 0);
   nir_src_rewrite(&intrin->src[as_src], resolved);
   return true;
}

bool
kk_nir_lower_rq_addresses(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_rq_initialize_as,
                                     nir_metadata_none, NULL);
}
#endif

bool
kk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool lower_2d_views_of_3d,
                         uint32_t *used_tex_sets_mask_out)
{
   struct lower_descriptors_ctx ctx = {
      .lower_2d_views_of_3d = lower_2d_views_of_3d,
      .clamp_desc_array_bounds =
         rs->storage_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED ||
         rs->uniform_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED ||
         rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED,
      .ssbo_addr_format = kk_buffer_addr_format(rs->storage_buffers),
      .ubo_addr_format = kk_buffer_addr_format(rs->uniform_buffers),
   };

   assert(set_layout_count <= KK_MAX_SETS);
   for (uint32_t s = 0; s < set_layout_count; s++) {
      if (set_layouts[s] != NULL)
         ctx.set_layouts[s] = vk_to_kk_descriptor_set_layout(set_layouts[s]);
   }

   /* First lower everything but complex SSBOs, then lower complex SSBOs.
    *
    * TODO: See if we can unify this, not sure if the fast path matters on
    * Apple. This is inherited from NVK.
    */
   bool pass_lower_descriptors = nir_shader_instructions_pass(
      nir, try_lower_descriptors_instr, nir_metadata_control_flow, &ctx);

   bool pass_lower_ssbo = nir_shader_intrinsics_pass(
      nir, lower_ssbo_descriptor, nir_metadata_control_flow, &ctx);

   if (ctx.added_control_flow) {
      nir_foreach_function_impl(impl, nir)
         nir_progress(true, impl, nir_metadata_none);
   }

   if (used_tex_sets_mask_out != NULL)
      *used_tex_sets_mask_out = ctx.used_tex_sets_mask;

   return pass_lower_descriptors || pass_lower_ssbo;
}

static bool
lower_poly(struct nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_vs_outputs_poly:
      return lower_sysval_to_per_draw(b, intrin, vertex_outputs);
   case nir_intrinsic_load_vertex_param_buffer_poly:
      return lower_sysval_to_per_draw(b, intrin, vertex_params);
   case nir_intrinsic_load_tess_param_buffer_poly:
      return lower_sysval_to_per_draw(b, intrin, tess_params);
   case nir_intrinsic_load_geometry_param_buffer_poly:
      return lower_sysval_to_per_draw(b, intrin, geometry_params);
   case nir_intrinsic_load_provoking_last:
      return lower_sysval_to_per_draw(b, intrin, provoking_last);
   case nir_intrinsic_load_rasterization_stream:
      return lower_sysval_to_per_draw(b, intrin, rasterization_stream);
   case nir_intrinsic_load_stat_query_address_poly:
      return lower_sysval_to_per_draw(b, intrin, stat_sink);
   case nir_intrinsic_ro_to_rw_poly:
      /* An address is one, to read from and to write to */
      nir_def_replace(&intrin->def, intrin->src[0].ssa);
      return true;
   case nir_intrinsic_load_index_size_poly:
      return lower_sysval_to_per_draw(b, intrin, index_size);
   case nir_intrinsic_load_first_vertex:
      /* Lower only compute shaders */
      if (*(bool *)data) {
         uint32_t root_table_offset = kk_per_draw_offset(base_vertex_addr);
         b->cursor = nir_instr_remove(&intrin->instr);
         assert((root_table_offset & 3) == 0 && "aligned");

         nir_def *addr = load_per_draw(b, intrin->def.num_components, 64u,
                                       nir_imm_int(b, root_table_offset), 4);

         nir_def *val = nir_load_global(b, 1u, intrin->def.bit_size, addr);

         nir_def_rewrite_uses(&intrin->def, val);
         return true;
      }
      return false;
   case nir_intrinsic_load_base_instance:
      /* Lower only compute shaders */
      if (*(bool *)data) {
         uint32_t root_table_offset = kk_per_draw_offset(base_instance_addr);
         b->cursor = nir_instr_remove(&intrin->instr);
         assert((root_table_offset & 3) == 0 && "aligned");

         nir_def *addr = load_per_draw(b, intrin->def.num_components, 64u,
                                       nir_imm_int(b, root_table_offset), 4);

         nir_def *val = nir_load_global(b, 1u, intrin->def.bit_size, addr);

         nir_def_rewrite_uses(&intrin->def, val);
         return true;
      }
      return false;
   default:
      return false;
   }
}

bool
kk_nir_lower_poly(struct nir_shader *nir)
{
   bool is_compute = nir->info.stage == MESA_SHADER_COMPUTE;
   return nir_shader_intrinsics_pass(nir, lower_poly, nir_metadata_control_flow,
                                     &is_compute);
}

static bool
kk_barrier_is_device_global(mesa_scope scope, nir_variable_mode mode)
{
   if (scope != SCOPE_DEVICE && scope != SCOPE_QUEUE_FAMILY)
      return false;

   return mode & (nir_var_mem_global | nir_var_mem_ssbo);
}

/* Iterates over the shader to find memory barriers that target device or queue
 * families to add a "conditional" extra barrier with a load as conditional to
 * work around the issues in memory_model for M3+. The iteration is done in a
 * reverse order to iterate once since we break and insert new blocks. */
bool
kk_nir_add_device_barrier_workaround(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block_reverse_safe(block, impl) {
         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

            if (intrin->intrinsic != nir_intrinsic_barrier)
               continue;

            mesa_scope scope = nir_intrinsic_memory_scope(intrin);
            nir_variable_mode mode = nir_intrinsic_memory_modes(intrin);
            if (!kk_barrier_is_device_global(scope, mode))
               continue;

            b.cursor = nir_after_instr(instr);

            /* The inserted load before the new barrier must not be constant */
            nir_def *root = nir_load_buffer_ptr_kk(&b, 1, 64, .binding = 0);
            nir_def *addr = nir_iadd_imm(
               &b, root, kk_root_descriptor_offset(dynamic_buffers[0].zero));
            nir_def *zero =
               nir_build_load_global(&b, 1, 32, addr, .align_mul = 4);

            nir_push_if(&b, nir_ine_imm(&b, zero, 0));
            nir_barrier(&b, .execution_scope = SCOPE_NONE,
                        .memory_scope = scope, .memory_modes = mode,
                        .memory_semantics = NIR_MEMORY_ACQ_REL);
            nir_pop_if(&b, NULL);

            impl_progress = true;
         }
      }

      progress |= impl_progress;
      nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}
