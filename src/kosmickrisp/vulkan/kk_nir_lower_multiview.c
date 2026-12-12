/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"
#include "kk_cmd_buffer.h"

#include "nir.h"
#include "nir_builder.h"

static bool
replace_view_index_with_zero(nir_builder *b, nir_intrinsic_instr *instr,
                             void *data)
{
   if (instr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   b->cursor = nir_before_instr(&instr->instr);
   nir_def_replace(&instr->def, nir_imm_int(b, 0u));
   return true;
}

/* View index maps to layer id in Metal */
static bool
replace_view_index_with_layer_id(nir_builder *b, nir_intrinsic_instr *instr,
                                 void *data)
{
   if (instr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   b->cursor = nir_before_instr(&instr->instr);
   nir_def *layer_id = nir_load_layer_id(b);
   nir_def_replace(&instr->def, layer_id);
   return true;
}

static bool
replace_view_id_with_value(nir_builder *b, nir_intrinsic_instr *instr,
                           void *data)
{
   if (instr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   b->cursor = nir_before_instr(&instr->instr);
   nir_def *view_index = (nir_def *)data;
   nir_def_replace(&instr->def, view_index);
   return true;
}

static bool
write_mesh_view(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_set_vertex_and_primitive_count)
      return false;
   /* The view applies to every emitted primitive, even when the mesh
    * shader does not read ViewIndex. Use the first invocation's count. */
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *zero = nir_imm_int(b, 0);
   nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
   nir_variable *index = nir_local_variable_create(b->impl, glsl_uint_type(), "view_prim");
   nir_store_var(b, index, zero, 1);
   nir_push_loop(b);
   nir_def *i = nir_load_var(b, index);
   nir_break_if(b, nir_uge(b, i, intr->src[1].ssa));
   nir_store_per_primitive_output(b, (nir_def *)data, i, zero, .src_type = nir_type_int32,
                                  .io_semantics.location = VARYING_SLOT_LAYER,
                                  .io_semantics.num_slots = 1);
   nir_store_var(b, index, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, NULL);
   nir_pop_if(b, NULL);
   return true;
}

void
kk_nir_mesh_multiview(nir_shader *nir, uint32_t view_mask)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *view;
   if (util_bitcount(view_mask) <= 1) {
      view = nir_imm_int(&b, view_mask ? ffs(view_mask) - 1 : 0);
   } else {
      nir_def *draw = nir_load_per_draw_ptr_kk(&b, 1, 64);
      nir_def *addr = nir_iadd_imm(&b, draw, offsetof(struct kk_per_draw_data, mesh_view_index));
      view = nir_load_global_constant(&b, 1, 32, addr, .align_mul = 4);
   }
   nir_shader_intrinsics_pass(nir, replace_view_id_with_value, nir_metadata_control_flow, view);
   if (view_mask && nir->info.stage == MESA_SHADER_MESH) {
      nir_shader_intrinsics_pass(nir, write_mesh_view, nir_metadata_none, view);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      nir->info.outputs_written |= VARYING_BIT_LAYER;
      nir->info.per_primitive_outputs |= VARYING_BIT_LAYER;
   }
   NIR_PASS(_, nir, nir_opt_dce);
}

bool
kk_nir_lower_vs_multiview(nir_shader *nir, uint32_t view_mask)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX);

   /* Embed view indices and return */
   uint32_t view_count = util_bitcount(view_mask);
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(entrypoint));

   if (view_count == 0u) {
      return nir_shader_intrinsics_pass(nir, replace_view_id_with_value,
                                        nir_metadata_control_flow,
                                        nir_imm_int(&b, 0u));
   }

   /* One view: its index is a constant, and the amplification id is not
    * asked for. A pipeline of at most one view is not amplified, and the id
    * was seen to be of no use there: the read of the array below by it gave
    * 0 for view 3 (Metal's compiler, function memory without lifetime marks
    * around it). */
   if (view_count == 1u) {
      nir_def *view_index = nir_imm_int(&b, util_last_bit(view_mask) - 1u);
      nir_shader_intrinsics_pass(nir, replace_view_id_with_value,
                                 nir_metadata_control_flow, view_index);

      /* With a single view index, Metal's vertex amplification will disregard
       * the render target offset. We need to apply it ourselves in shader */
      nir_variable *layer_id = nir_create_variable_with_location(
         nir, nir_var_shader_out, VARYING_SLOT_LAYER, glsl_uint_type());
      nir_store_deref(&b, nir_build_deref_var(&b, layer_id), view_index,
                      0xFFFFFFFF);
      nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_LAYER);
      return true;
   }

   /* Create array and initialize */
   nir_variable *view_indices = nir_local_variable_create(
      entrypoint, glsl_array_type(glsl_uint_type(), view_count, 0),
      "view_indices");
   nir_deref_instr *view_indices_deref = nir_build_deref_var(&b, view_indices);
   uint32_t count = 0u;
   u_foreach_bit(index, view_mask) {
      nir_store_deref(
         &b, nir_build_deref_array_imm(&b, view_indices_deref, count++),
         nir_imm_int(&b, index), 1);
   }

   /* Access array based on the amplification id */
   nir_def *amplification_id = nir_load_amplification_id_kk(&b);
   nir_def *view_index = nir_load_deref(
      &b, nir_build_deref_array(&b, view_indices_deref, amplification_id));

   bool progress = nir_shader_intrinsics_pass(
      nir, replace_view_id_with_value, nir_metadata_control_flow, view_index);

   if (progress) {
      BITSET_SET(nir->info.system_values_read,
                 SYSTEM_VALUE_AMPLIFICATION_ID_KK);
   }

   return progress;
}

bool
kk_nir_lower_fs_multiview(nir_shader *nir, uint32_t view_mask)
{
   if (view_mask == 0u)
      return nir_shader_intrinsics_pass(nir, replace_view_index_with_zero,
                                        nir_metadata_control_flow, NULL);

   return nir_shader_intrinsics_pass(nir, replace_view_index_with_layer_id,
                                     nir_metadata_control_flow, NULL);
}
