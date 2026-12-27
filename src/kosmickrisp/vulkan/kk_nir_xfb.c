/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

/*
 * Transform feedback's shaders. poly's GS lowering does transform feedback
 * in the shader that rasterizes the GS's output: a vertex shader that writes
 * memory beside its outputs, once for each vertex the hardware shades. Here
 * the capture is a compute pass of its own instead, made of that same shader:
 * what Metal does with a vertex function's writes when the draw is scissored
 * away, as rasterizer discard is done, is nothing to build on, and a compute
 * pass lies in the order of the passes before it, which fill in where each
 * primitive goes.
 */

#include "kk_xfb.h"

#include "kk_shader.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_xfb_info.h"

#include "poly/geometry.h"
#include "poly/nir/poly_nir.h"

static bool
strip_side_effect(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      if (!list_is_empty(&intr->def.uses))
         return false;
      FALLTHROUGH;
   case nir_intrinsic_store_global:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_fence_kk:
      nir_instr_remove(&intr->instr);
      return true;
   default:
      return false;
   }
}

/* What a GS writes to memory by itself is done where its output is
 * rasterized. The passes for transform feedback run the GS again and must
 * not do it a second time. */
void
kk_nir_strip_side_effects(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_shader_intrinsics_pass, strip_side_effect,
               nir_metadata_control_flow, NULL);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);
}

struct capture_state {
   nir_def *vertex_id;
   nir_def *instance_id;
};

static bool
lower_capture(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct capture_state *state = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
      nir_instr_remove(&intr->instr);
      return true;
   case nir_intrinsic_load_vertex_id:
      nir_def_replace(&intr->def, state->vertex_id);
      return true;
   case nir_intrinsic_load_instance_id:
      nir_def_replace(&intr->def, state->instance_id);
      return true;
   default:
      return false;
   }
}

static nir_def *
load_geometry_param_offset(nir_builder *b, uint32_t offset, uint8_t bytes)
{
   nir_def *base = nir_load_geometry_param_buffer_poly(b);
   return nir_load_global_constant(b, 1, bytes * 8,
                                   nir_iadd_imm(b, base, offset));
}

#define load_geometry_param(b, field)                                          \
   load_geometry_param_offset(                                                 \
      b, offsetof(struct poly_geometry_params, field),                         \
      sizeof(((struct poly_geometry_params *)0)->field))

/*
 * Turns the shader that rasterizes a GS's output, which poly made with the
 * writes of transform feedback in it, into the compute pass that does those
 * writes alone. It is dispatched over the rasterization draw: x is the place
 * in the draw's vertices or indices, y the instance. For an indexed draw it
 * reads the vertex's number from the index buffer as the hardware would, and
 * skips a restart.
 *
 * info->shape says which draw that is; with POLY_GS_SHAPE_STATIC_INDEXED the
 * indices are the 16 bits wide ones the driver uploads for Metal, and their
 * address is in the geometry parameters' output_index_buffer too.
 */
void
kk_nir_gs_rast_to_capture(nir_shader *nir, const struct poly_gs_info *info)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b_ = nir_builder_at(nir_after_block(nir_start_block(impl)));
   nir_builder *b = &b_;

   nir_def *id = nir_load_global_invocation_id(b, 32);
   nir_def *x = nir_channel(b, id, 0);
   nir_def *valid = nir_ult(b, x, load_geometry_param(b, draw.index_count));

   struct capture_state state = {
      .vertex_id = x,
      .instance_id = nir_channel(b, id, 1),
   };

   if (poly_gs_indexed(info->shape)) {
      unsigned bits = info->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED ? 32 : 16;
      nir_def *indices = load_geometry_param(b, output_index_buffer);
      /* No read past the buffer where the grid is wider than the draw */
      nir_def *place = nir_bcsel(b, valid, x, nir_imm_int(b, 0));
      nir_def *addr =
         nir_iadd(b, indices, nir_u2u64(b, nir_imul_imm(b, place, bits / 8)));
      nir_def *index = nir_load_global(b, 1, bits, addr);

      valid = nir_iand(b, valid,
                       nir_ine_imm(b, index, BITFIELD64_MASK(bits)));
      state.vertex_id = nir_u2u32(b, index);
   }

   nir_push_if(b, valid);
   b->cursor = nir_cf_reinsert(&body, b->cursor);
   nir_pop_if(b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   nir_shader_intrinsics_pass(nir, lower_capture, nir_metadata_control_flow,
                              &state);

   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.outputs_written = 0;
   nir->xfb_info = NULL;
   if (nir->info.name)
      nir->info.name = ralloc_asprintf(nir, "%s_capture", nir->info.name);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);
}

/* poly's pre-GS kernel comes as its library wrote it, with the arrays of
 * four and the loops over them still in it. */
void
kk_nir_optimize_pre_gs(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static bool
gather_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct poly_passthrough_gs_key *key = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned location = sem.location + nir_src_as_uint(intr->src[1]);
   unsigned components =
      nir_intrinsic_component(intr) + intr->src[0].ssa->num_components;

   key->output_types[location] = nir_intrinsic_src_type(intr);
   key->output_components[location] =
      MAX2(key->output_components[location], components);
   return false;
}

static bool
gather_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   uint8_t *read = data;

   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input &&
       intr->intrinsic != nir_intrinsic_load_input_vertex)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_src *offset = nir_get_io_offset_src(intr);
   unsigned slots = MAX2(sem.num_slots, 1);
   uint8_t mask = BITFIELD_MASK(intr->def.num_components)
                  << nir_intrinsic_component(intr);

   /* An array read with no constant index reads all of it */
   for (unsigned s = 0; s < slots; ++s) {
      if (nir_src_is_const(*offset) && nir_src_as_uint(*offset) != s)
         continue;
      if (sem.location + s < NUM_TOTAL_VARYING_SLOTS)
         read[sem.location + s] |= mask;
   }
   return false;
}

/* For each varying slot the components the fragment shader reads. */
void
kk_nir_gather_inputs_read(nir_shader *fs,
                          uint8_t read[NUM_TOTAL_VARYING_SLOTS])
{
   memset(read, 0, NUM_TOTAL_VARYING_SLOTS);
   nir_shader_intrinsics_pass(fs, gather_input, nir_metadata_all, read);
}

static bool
trim_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint8_t *read = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned location = sem.location + nir_src_as_uint(intr->src[1]);
   if (location < VARYING_SLOT_VAR0 || location >= NUM_TOTAL_VARYING_SLOTS ||
       nir_intrinsic_component(intr) != 0)
      return false;

   unsigned keep = util_last_bit(read[location]);
   nir_def *value = intr->src[0].ssa;
   if (keep >= value->num_components)
      return false;

   if (keep == 0) {
      nir_instr_remove(&intr->instr);
      return true;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0], nir_trim_vector(b, value, keep));
   nir_intrinsic_set_write_mask(intr, BITFIELD_MASK(keep));
   return true;
}

/*
 * The shader that rasterizes a GS's output writes each of the GS's outputs
 * whole. With transform feedback a GS keeps outputs, and components of
 * outputs, that only the capture reads and that linking would otherwise have
 * taken away. They are none of the rasterizing shader's: Metal wants a
 * vertex function's output to be what the fragment function reads of it,
 * component for component. `read` is kk_nir_gather_inputs_read's.
 */
void
kk_nir_trim_outputs_to_inputs(nir_shader *rast,
                              const uint8_t read[NUM_TOTAL_VARYING_SLOTS])
{
   nir_shader_intrinsics_pass(rast, trim_output, nir_metadata_control_flow,
                              (void *)read);
}

/*
 * The GS for a pipeline whose transform feedback is captured from its vertex
 * or tessellation evaluation shader `last`, already linked with what comes
 * after it: every primitive of the topology class `prim` goes through as it
 * came, and the capture is the GS's. Points, lines and triangles are all it
 * is made for: a draw of primitives with adjacency is rewritten to those
 * before it (kk_unroll_adjacency), since one pipeline may draw both.
 * Returns NULL without memory. Conservative rasterization has it made with
 * nothing to capture (kk_nir_conservative.c), and with the primitive's number
 * where the fragment shader asks for that.
 */
nir_shader *
kk_nir_passthrough_gs(nir_shader *last, enum mesa_prim prim, bool primitive_id,
                      const nir_shader_compiler_options *options)
{
   static const nir_xfb_info none = {0};
   const nir_xfb_info *xfb = last->xfb_info ? last->xfb_info : &none;

   nir_shader_gather_info(last, nir_shader_get_entrypoint(last));

   size_t key_size = poly_passthrough_gs_key_size(xfb->output_count);
   struct poly_passthrough_gs_key *key = calloc(1, key_size);
   if (key == NULL)
      return NULL;

   key->prim = u_reduced_prim(prim);
   key->outputs = last->info.outputs_written;
   key->clip_distance_array_size = last->info.clip_distance_array_size;
   key->cull_distance_array_size = last->info.cull_distance_array_size;
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; ++i) {
      key->output_types[i] = nir_type_uint32;
      key->output_components[i] = 0;
   }
   nir_shader_intrinsics_pass(last, gather_output, nir_metadata_all, key);
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; ++i) {
      if (key->output_components[i] == 0)
         key->output_components[i] = 4;
   }

   typed_memcpy(key->xfb_stride, last->info.xfb_stride,
                ARRAY_SIZE(key->xfb_stride));
   memcpy(&key->xfb_info, xfb, nir_xfb_info_size(xfb->output_count));

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, options,
                                                  "passthrough GS");
   if (primitive_id)
      nir_store_output(&b, nir_load_primitive_id(&b), nir_imm_int(&b, 0),
                       .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1},
                       .src_type = nir_type_uint32);
   poly_nir_passthrough_gs(&b, key);
   if (primitive_id)
      b.shader->info.outputs_written |= VARYING_BIT_PRIMITIVE_ID;
   free(key);

   nir_shader *gs = b.shader;
   gs->info.io_lowered = true;
   gs->info.prev_stage = last->info.stage;
   gs->info.next_stage = MESA_SHADER_FRAGMENT;
   last->info.next_stage = MESA_SHADER_GEOMETRY;
   return gs;
}

static nir_def *
load_arg(nir_builder *b, unsigned offset, unsigned bit_size, nir_def *index)
{
   nir_def *addr = nir_iadd_imm(b, nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0),
                                offset);
   if (index)
      addr = nir_iadd(b, addr, nir_u2u64(b, nir_imul_imm(b, index, bit_size / 8)));
   return nir_load_global(b, 1, bit_size, addr);
}

#define load_kernel_arg(b, type, field, index)                                 \
   load_arg(b, offsetof(type, field),                                          \
            sizeof(((type *)0)->field[0]) * 8, index)

static nir_def *
load_param(nir_builder *b, nir_def *params, unsigned offset, unsigned bit_size)
{
   return nir_load_global(b, 1, bit_size, nir_iadd_imm(b, params, offset));
}

#define load_param_field(b, params, field)                                     \
   load_param(b, params, offsetof(struct poly_geometry_params, field),         \
              sizeof(((struct poly_geometry_params *)0)->field) * 8)

static nir_def *
segment_prims(nir_builder *b, nir_def *vertices, nir_def *prefix, nir_def *step)
{
   return nir_udiv(b, nir_usub_sat(b, vertices, prefix), step);
}

/* Count before topology conversion, after predication. Strip starts and
 * incomplete lists must be accounted for separately at every restart. */
static void
build_statistics(nir_builder *b)
{
#define ARG(field, bits) load_arg(b, offsetof(struct kk_stat_args, field), bits, NULL)
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *offset = nir_imul(b, nir_u2u64(b, id), nir_u2u64(b, ARG(stride, 32)));
   nir_def *src = nir_iadd(b, ARG(draws, 64), offset);
   nir_def *draw = nir_load_global(b, 3, 32, src, .align_mul = 4);
   nir_def *n = nir_channel(b, draw, 0), *instances = nir_channel(b, draw, 1);
   nir_def *prefix = ARG(prefix, 32), *step = ARG(step, 32);
   nir_def *bytes = ARG(index_bytes, 32);
   nir_def *z = nir_imm_int(b, 0);
   nir_push_if(b, nir_iand(b, nir_ine_imm(b, bytes, 0), nir_ine_imm(b, instances, 0)));
   nir_def *base = ARG(indices, 64), *limit = ARG(index_count, 64);
   nir_def *first = nir_u2u64(b, nir_channel(b, draw, 2));
   nir_def *restart = ARG(restart, 32);
   nir_variable *i = nir_local_variable_create(b->impl, glsl_uint_type(), "index");
   nir_variable *run = nir_local_variable_create(b->impl, glsl_uint_type(), "run");
   nir_variable *complete = nir_local_variable_create(b->impl, glsl_uint_type(), "complete");
   nir_variable *skipped = nir_local_variable_create(b->impl, glsl_uint_type(), "skipped");
   nir_store_var(b, i, z, 1);
   nir_store_var(b, run, z, 1);
   nir_store_var(b, complete, z, 1);
   nir_store_var(b, skipped, z, 1);
   nir_loop *loop = nir_push_loop(b);
   nir_def *j = nir_load_var(b, i);
   nir_break_if(b, nir_uge(b, j, n));
   nir_def *index = nir_iadd(b, first, nir_u2u64(b, j));
   nir_push_if(b, nir_ult(b, index, limit));
   nir_def *addr = nir_iadd(b, base, nir_imul(b, index, nir_u2u64(b, bytes)));
   nir_push_if(b, nir_ieq_imm(b, bytes, 1));
   nir_def *u8 = nir_u2u32(b, nir_load_global(b, 1, 8, addr, .align_mul = 1));
   nir_push_else(b, NULL);
   nir_push_if(b, nir_ieq_imm(b, bytes, 2));
   nir_def *u16 = nir_u2u32(b, nir_load_global(b, 1, 16, addr, .align_mul = 2));
   nir_push_else(b, NULL);
   nir_def *u32 = nir_load_global(b, 1, 32, addr, .align_mul = 4);
   nir_pop_if(b, NULL);
   nir_def *wide = nir_if_phi(b, u16, u32);
   nir_pop_if(b, NULL);
   nir_def *value = nir_if_phi(b, u8, wide);
   nir_pop_if(b, NULL);
   value = nir_if_phi(b, value, z);
   nir_def *length = nir_load_var(b, run);
   nir_push_if(b, nir_ieq(b, value, restart));
   nir_store_var(b, complete, nir_iadd(b, nir_load_var(b, complete),
                                      segment_prims(b, length, prefix, step)), 1);
   nir_store_var(b, skipped, nir_iadd_imm(b, nir_load_var(b, skipped), 1), 1);
   nir_store_var(b, run, z, 1);
   nir_push_else(b, NULL);
   nir_store_var(b, run, nir_iadd_imm(b, length, 1), 1);
   nir_pop_if(b, NULL);
   nir_store_var(b, i, nir_iadd_imm(b, j, 1), 1);
   nir_pop_loop(b, loop);
   nir_def *v = nir_isub(b, n, nir_load_var(b, skipped));
   nir_def *p = nir_iadd(b, nir_load_var(b, complete),
                         segment_prims(b, nir_load_var(b, run), prefix, step));
   nir_push_else(b, NULL);
   nir_def *plain = segment_prims(b, n, prefix, step);
   nir_pop_if(b, NULL);
   v = nir_if_phi(b, v, n);
   p = nir_if_phi(b, p, plain);
   nir_def *lo = nir_imul(b, p, instances);
   nir_def *hi = nir_umul_high(b, p, instances);
   kk_nir_add_stat(b, ARG(vertices, 64), nir_imul(b, v, instances),
                   nir_umul_high(b, v, instances));
   kk_nir_add_stat(b, ARG(primitives, 64), lo, hi);
   kk_nir_add_stat(b, ARG(patches, 64), lo, hi);
   kk_nir_add_stat(b, ARG(clip_in, 64), lo, hi);
   kk_nir_add_stat(b, ARG(clip_out, 64), lo, hi);
#undef ARG
}

/* Leave the application's indirect command buffer untouched. One thread
 * per command, including entries zeroed by the count predicate. */
static void
build_pair_mesh_grid(nir_builder *b)
{
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *src = load_arg(b, offsetof(struct kk_pair_mesh_args, src), 64, NULL);
   nir_def *dst = load_arg(b, offsetof(struct kk_pair_mesh_args, dst), 64, NULL);
   nir_def *stride = load_arg(b, offsetof(struct kk_pair_mesh_args, stride), 64, NULL);
   src = nir_iadd(b, src, nir_imul(b, nir_u2u64(b, id), stride));
   dst = nir_iadd(b, dst, nir_u2u64(b, nir_imul_imm(b, id, 12)));
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *v = nir_load_global(b, 1, 32, nir_iadd_imm(b, src, 4 * i));
      nir_store_global(b, i ? v : nir_ishl_imm(b, v, 1), nir_iadd_imm(b, dst, 4 * i));
   }
}

/* Produce consecutive compute and object indirect commands for each
 * batch, including zero-sized batches and predicated draws. */
static void
build_mesh_batches(nir_builder *b)
{
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *src = load_arg(b, offsetof(struct kk_mesh_batches_args, src), 64, NULL);
   nir_def *dst = load_arg(b, offsetof(struct kk_mesh_batches_args, dst), 64, NULL);
   nir_def *cap = load_arg(b, offsetof(struct kk_mesh_batches_args, capacity), 32, NULL);
   nir_def *grid = nir_load_global(b, 3, 32, src, .align_mul = 4);
   nir_def *n64 = nir_imul(b, nir_u2u64(b, nir_channel(b, grid, 0)),
                           nir_u2u64(b, nir_channel(b, grid, 1)));
   n64 = nir_imul(b, n64, nir_u2u64(b, nir_channel(b, grid, 2)));
   nir_def *n = nir_u2u32(b, nir_umin(b, n64, nir_imm_int64(b, 1ull << 22)));
   nir_def *streamed = load_arg(b, offsetof(struct kk_mesh_batches_args, streamed), 32, NULL);
   nir_def *one = nir_imm_int(b, 1);

   nir_push_if(b, nir_ine_imm(b, streamed, 0));
   /* Reuse one indirect command pair. The first dispatch publishes the
    * count and resets the cursor even on a replay of this command buffer. */
   nir_def *out = load_arg(b, offsetof(struct kk_mesh_batches_args, batch_start), 64, NULL);
   nir_def *tile_out = load_arg(b, offsetof(struct kk_mesh_batches_args, tile_base), 64, NULL);
   nir_def *tiles = load_arg(b, offsetof(struct kk_mesh_batches_args, tiles), 32, NULL);
   nir_def *tile_groups = load_arg(b, offsetof(struct kk_mesh_batches_args, tile_groups), 32, NULL);
   nir_def *cursor = nir_iadd_imm(b, dst, 36);
   nir_push_if(b, nir_ieq_imm(b, out, 0));
   nir_def *batches = nir_udiv(b, nir_iadd(b, n, nir_iadd_imm(b, cap, -1)), cap);
   nir_def *iters64 = nir_imul(b, nir_u2u64(b, batches), nir_u2u64(b, tiles));
   nir_def *count = nir_u2u32(b, nir_umin(b, iters64, nir_imm_int64(b, 1ull << 22)));
   nir_store_global(b, count, nir_iadd_imm(b, dst, 32), .align_mul = 4);
   nir_store_global(b, nir_imm_int(b, 0), cursor, .align_mul = 4);
   nir_push_else(b, NULL);
   nir_def *index = nir_load_global(b, 1, 32, cursor, .align_mul = 4);
   nir_push_if(b, nir_ine_imm(b, tile_out, 0));
   /* Streamed (batch, tile) iteration: capacity == 1. Execute the task
    * prepass only on tile 0 of active batches so side effects run once. */
   nir_store_global(b, nir_iadd_imm(b, index, 1), cursor, .align_mul = 4);
   nir_def *batch = nir_udiv(b, index, tiles);
   nir_def *tile = nir_umod(b, index, tiles);
   nir_def *active = nir_ult(b, batch, n);
   nir_def *run_task = nir_b2i32(b, nir_iand(b, active, nir_ieq_imm(b, tile, 0)));
   nir_def *run_mesh = nir_b2i32(b, active);
   nir_store_global(b, batch, out, .align_mul = 4);
   nir_store_global(b, nir_imul(b, tile, tile_groups), tile_out, .align_mul = 4);
   nir_store_global(b, nir_vec3(b, run_task, one, one), dst, .align_mul = 16);
   nir_store_global(b, nir_vec3(b, run_mesh, one, one),
                    nir_iadd_imm(b, dst, 16), .align_mul = 16);
   nir_push_else(b, NULL);
   nir_store_global(b, index, out, .align_mul = 4);
   nir_store_global(b, nir_iadd(b, index, cap), cursor, .align_mul = 4);
   nir_def *ms = nir_umin(b, cap, nir_usub_sat(b, n, index));
   nir_store_global(b, nir_vec3(b, ms, one, one), dst, .align_mul = 16);
   nir_store_global(b, nir_vec3(b, nir_ishl_imm(b, ms, 1), one, one),
                    nir_iadd_imm(b, dst, 16), .align_mul = 16);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   nir_push_else(b, NULL);
   nir_def *start = nir_imul(b, id, cap);
   nir_def *mn = nir_umin(b, cap, nir_usub_sat(b, n, start));
   nir_def *out_dst = nir_iadd(b, dst, nir_u2u64(b, nir_imul_imm(b, id, 32)));
   nir_store_global(b, nir_vec3(b, mn, one, one), out_dst, .align_mul = 16);
   nir_store_global(b, nir_vec3(b, nir_ishl_imm(b, mn, 1), one, one),
                    nir_iadd_imm(b, out_dst, 16), .align_mul = 16);
   nir_pop_if(b, NULL);
}

/* One thread for each entry: *dst = max(*src - sub, 0) / div. */
static void
build_copy(nir_builder *b)
{
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *dst = load_kernel_arg(b, struct kk_xfb_copy_args, dst, id);
   nir_def *src = load_kernel_arg(b, struct kk_xfb_copy_args, src, id);
   nir_def *sub = load_kernel_arg(b, struct kk_xfb_copy_args, sub, id);
   nir_def *div = load_kernel_arg(b, struct kk_xfb_copy_args, div, id);

   nir_def *value = nir_load_global(b, 1, 32, src);
   value = nir_udiv(b, nir_usub_sat(b, value, sub), div);
   nir_store_global(b, value, dst);
}

/* One thread. The count buffer holds, for each input primitive, `words`
 * counts; each becomes the sum of itself and those of the primitives before
 * it, which is what poly's shaders read. */
static void
build_prefix_sum(nir_builder *b)
{
   nir_def *params = load_kernel_arg(b, struct kk_xfb_sum_args, params, NULL);
   nir_def *words = load_kernel_arg(b, struct kk_xfb_sum_args, words, NULL);
   nir_def *counts = load_param_field(b, params, count_buffer);
   nir_def *total =
      nir_imul(b, load_param_field(b, params, input_primitives), words);

   nir_variable *i =
      nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_store_var(b, i, words, 0x1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *index = nir_load_var(b, i);
      nir_break_if(b, nir_uge(b, index, total));

      nir_def *addr =
         nir_iadd(b, counts, nir_u2u64(b, nir_imul_imm(b, index, 4)));
      nir_def *before = nir_iadd(
         b, counts,
         nir_u2u64(b, nir_imul_imm(b, nir_isub(b, index, words), 4)));
      nir_store_global(b,
                       nir_iadd(b, nir_load_global(b, 1, 32, addr),
                                nir_load_global(b, 1, 32, before)),
                       addr);
      nir_store_var(b, i, nir_iadd_imm(b, index, 1), 0x1);
   }
   nir_pop_loop(b, loop);
}

/* One thread, after libkk's kernel that sets an indirect GS draw up: the
 * grid of the capture pass, which is the rasterization draw the kernel
 * wrote, and with alloc_counts the count buffer from the heap, which that
 * kernel leaves out. */
static void
build_setup(nir_builder *b)
{
   nir_def *params =
      load_kernel_arg(b, struct kk_xfb_setup_args, params, NULL);
   nir_def *heap = load_kernel_arg(b, struct kk_xfb_setup_args, heap, NULL);
   nir_def *grid = load_kernel_arg(b, struct kk_xfb_setup_args, grid, NULL);
   nir_def *alloc =
      load_kernel_arg(b, struct kk_xfb_setup_args, alloc_counts, NULL);

   nir_def *threads[6] = {
      load_param_field(b, params, draw.index_count),
      load_param_field(b, params, draw.instance_count),
      nir_imm_int(b, 1),
      nir_imm_int(b, KK_POLY_WG_SIZE),
      nir_imm_int(b, 1),
      nir_imm_int(b, 1),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(threads); ++i)
      nir_store_global(b, threads[i], nir_iadd_imm(b, grid, i * 4));

   nir_push_if(b, nir_ine_imm(b, alloc, 0));
   {
      nir_def *size =
         nir_imul(b, load_param_field(b, params, input_primitives),
                  load_param_field(b, params, count_buffer_stride));
      nir_def *bottom_addr =
         nir_iadd_imm(b, heap, offsetof(struct poly_heap, bottom));
      nir_def *offset = nir_iand_imm(
         b, nir_iadd_imm(b, nir_load_global(b, 1, 32, bottom_addr), 15), ~15);
      nir_store_global(b, nir_iadd(b, offset, size), bottom_addr);

      nir_def *base = nir_load_global(
         b, 1, 64, nir_iadd_imm(b, heap, offsetof(struct poly_heap, base)));
      nir_store_global(
         b, nir_iadd(b, base, nir_u2u64(b, offset)),
         nir_iadd_imm(b, params,
                      offsetof(struct poly_geometry_params, count_buffer)));
   }
   nir_pop_if(b, NULL);
}

/* The small kernels transform feedback needs beside poly's. libkk has none
 * of them, and they are written here with the builder so that a build which
 * takes libkk's SPIR-V from an earlier one (-Dkosmickrisp-spirv) has them. */
nir_shader *
kk_nir_xfb_kernel(enum kk_xfb_kernel kernel,
                  const nir_shader_compiler_options *options)
{
   static const char *names[KK_XFB_KERNEL_NUM] = {
      [KK_XFB_KERNEL_COPY] = "xfb copy",
      [KK_KERNEL_PAIR_MESH_GRID] = "pair mesh grid",
      [KK_KERNEL_MESH_BATCHES] = "mesh batches",
      [KK_KERNEL_STATISTICS] = "input assembly statistics",
      [KK_XFB_KERNEL_PREFIX_SUM] = "xfb prefix sum",
      [KK_XFB_KERNEL_SETUP] = "xfb setup",
   };
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                  "%s", names[kernel]);
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   switch (kernel) {
   case KK_KERNEL_STATISTICS:
      build_statistics(&b);
      break;
   case KK_KERNEL_MESH_BATCHES:
      build_mesh_batches(&b);
      break;
   case KK_KERNEL_PAIR_MESH_GRID:
      build_pair_mesh_grid(&b);
      break;
   case KK_XFB_KERNEL_COPY:
      build_copy(&b);
      break;
   case KK_XFB_KERNEL_PREFIX_SUM:
      build_prefix_sum(&b);
      break;
   case KK_XFB_KERNEL_SETUP:
      build_setup(&b);
      break;
   default:
      UNREACHABLE("no such kernel");
   }

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   return b.shader;
}
