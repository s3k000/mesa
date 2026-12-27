/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_conservative_rasterization, overestimation: every triangle a geometry
 * shader gives out is replaced with the outline of the pixels it touches
 * (libkk/kk_conservative.cl). A pipeline without a geometry shader gets one that
 * passes its triangles on. Only pipelines that ask for it are any different.
 *
 * Within what the extension's limits say: triangles without area are culled,
 * points and lines are drawn as ever, a clip distance cuts at the pixels'
 * centres. Refused: mesh shaders and transform feedback.
 *
 * With several samples a pixel all of them are to be covered where the triangle
 * touches the pixel. So more is drawn, as one triangle that a pixel is shaded for
 * once, and the fragment shader leaves out the pixels that are not touched. The
 * GPU cuts triangles at depth 0 and 1 as well, so this one is flat and the
 * fragment shader has the triangle's depth, one for the pixel and without the
 * depth bias. With forced early tests it cannot: then the depth is the triangle's,
 * some pixels are shaded twice, and those left out have changed the depth.
 *
 * Where such a triangle's plane goes behind the eye within a pixel of its edge, w
 * is held still from there on, a little before the edge with several samples: the
 * depth and the varyings are not exact in those pixels.
 */
#include "kk_shader.h"

#include "kk_cmd_buffer.h"

#include "libkk.h"
#include "kosmickrisp/libkk/kk_conservative.h"
#include "nir_builder.h"

#include "util/bitscan.h"
#include "util/u_dynarray.h"

/* How the fragment shader reads each component. */
struct varyings {
   uint8_t read[NUM_TOTAL_VARYING_SLOTS], flat[NUM_TOTAL_VARYING_SLOTS];
   uint8_t straight[NUM_TOTAL_VARYING_SLOTS]; /* without perspective */
};

static bool
gather(UNUSED nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct varyings *v = data;
   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const nir_src *offset = nir_get_io_offset_src(intr);
   const uint8_t mask = BITFIELD_MASK(intr->def.num_components) << nir_intrinsic_component(intr);
   for (unsigned s = 0; s < MAX2(sem.num_slots, 1); s++) {
      if ((nir_src_is_const(*offset) && nir_src_as_uint(*offset) != s) ||
          sem.location + s >= NUM_TOTAL_VARYING_SLOTS)
         continue;
      v->read[sem.location + s] |= mask;
      if (intr->intrinsic == nir_intrinsic_load_input)
         v->flat[sem.location + s] |= mask;
      else if (nir_intrinsic_interp_mode(nir_src_as_intrinsic(intr->src[0])) == INTERP_MODE_NOPERSPECTIVE)
         v->straight[sem.location + s] |= mask;
   }
   return false;
}

struct out {
   nir_variable *now, *kept[3]; /* the vertex being written, the last three */
   nir_alu_type type;
   nir_io_semantics sem;
   uint32_t offset;
};

struct state {
   struct varyings in;
   struct out out[NUM_TOTAL_VARYING_SLOTS][4];
   nir_variable *count;
   uint8_t slot[5]; /* what the fragment shader needs with several samples */
   nir_def *test[5];
   uint32_t flags;
   bool dynamic_clip, dynamic_lines, last_provokes, failed;
   bool flat; /* the depth is the fragment shader's */
};

/* What the outputs of vertices hold is kept in variables. */
static bool
keep_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct state *state = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (!nir_src_is_const(intr->src[1])) {
      state->failed = true;
      return false;
   }
   const uint32_t offset = nir_src_as_uint(intr->src[1]);
   const unsigned slot = sem.location + offset;
   b->cursor = nir_before_instr(&intr->instr);
   for (unsigned i = 0; i < intr->src[0].ssa->num_components && !sem.gs_streams; i++) {
      const unsigned c = nir_intrinsic_component(intr) + i;
      if (slot >= NUM_TOTAL_VARYING_SLOTS || c >= 4 || !(nir_intrinsic_write_mask(intr) >> i & 1) ||
          slot == VARYING_SLOT_PSIZ)
         continue;
      struct out *o = &state->out[slot][c];
      if (!o->now) {
         const struct glsl_type *type = glsl_uintN_t_type(intr->src[0].ssa->bit_size);
         o->now = nir_local_variable_create(b->impl, type, "now");
         for (unsigned k = 0; k < 3; k++)
            o->kept[k] = nir_local_variable_create(b->impl, type, "kept");
         o->type = nir_intrinsic_src_type(intr);
         o->sem = sem;
         o->offset = offset;
      }
      nir_store_var(b, o->now, nir_channel(b, intr->src[0].ssa, i), 1);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

/* first + a (second - first) + b (third - first) */
static nir_def *
along(nir_builder *b, nir_def *v[3], nir_def *at)
{
   const unsigned bits = v[0]->bit_size;
   nir_def *first = nir_f2f32(b, v[0]);
   nir_def *x = nir_ffma(b, nir_channel(b, at, 0), nir_fsub(b, nir_f2f32(b, v[1]), first), first);
   return nir_f2fN(b, nir_ffma(b, nir_channel(b, at, 1), nir_fsub(b, nir_f2f32(b, v[2]), first), x), bits);
}

typedef nir_def *vertices[NUM_TOTAL_VARYING_SLOTS][4][3];

/* The triangle itself, for a wireframe that was asked for at run time. With several
 * samples the viewport is the wide one, and the fragment shader has the depth and
 * finds all pixels touched. */
static void
as_it_is(nir_builder *b, struct state *state, vertices v, nir_def *odd, nir_def *edges, nir_def *wide)
{
   for (unsigned i = 0; i < 3; i++) {
      for (unsigned s = 0; s < NUM_TOTAL_VARYING_SLOTS; s++) {
         for (unsigned c = 0; c < 4; c++) {
            const struct out *o = &state->out[s][c];
            if (!o->now)
               continue;
            const bool flat = s != VARYING_SLOT_POS && (state->in.flat[s] >> c & 1 || s == VARYING_SLOT_VIEWPORT ||
                                                         s == VARYING_SLOT_LAYER);
            nir_def *value = v[s][c][i];
            if (flat)
               value = state->last_provokes ? nir_bcsel(b, odd, v[s][c][1], v[s][c][2]) : v[s][c][0];
            if (s == VARYING_SLOT_POS && edges && c < 2)
               value = nir_fmul(b, value, nir_channel(b, wide, c));
            if (s == VARYING_SLOT_POS && edges && c == 2 && state->flat)
               value = nir_fmul_imm(b, v[s][3][i], 0.5);
            nir_store_output(b, value, nir_imm_int(b, o->offset), .io_semantics = o->sem, .src_type = o->type,
                             .component = c);
         }
      }
      if (edges) {
         nir_def *all[16];
         for (unsigned k = 0; k < 16; k++)
            all[k] = k < 9 || k == 15 ? nir_imm_float(b, 0)
                     : k < 11 ? nir_channel(b, edges, k) : nir_imm_float(b, k < 13 ? -1e30f : 1e30f);
         for (unsigned k = 0; k < 5; k++)
            nir_store_output(b, k < 4 ? nir_vec(b, all + 4 * k, 4) : state->test[4], nir_imm_int(b, 0),
                             .src_type = nir_type_float32,
                             .io_semantics = {.location = state->slot[k], .num_slots = 1});
      }
      nir_emit_vertex(b, 0);
   }
   nir_end_primitive(b, 0);
}

/* The triangle of three kept vertices, in the order given. */
static void
outline(nir_builder *b, struct state *state, nir_def *odd)
{
   vertices v = {0};
   for (unsigned s = 0; s < NUM_TOTAL_VARYING_SLOTS; s++) {
      for (unsigned c = 0; c < 4; c++) {
         const struct out *o = &state->out[s][c];
         if (!o->now)
            continue;
         nir_def *second = nir_load_var(b, o->kept[1]), *third = nir_load_var(b, o->kept[2]);
         v[s][c][0] = nir_load_var(b, o->kept[0]);
         v[s][c][1] = nir_bcsel(b, odd, third, second);
         v[s][c][2] = nir_bcsel(b, odd, second, third);
      }
   }
   nir_def *p[3], *size;
   for (unsigned i = 0; i < 3; i++) {
      nir_def *c[4];
      for (unsigned k = 0; k < 4; k++)
         c[k] = v[VARYING_SLOT_POS][k][i] ? v[VARYING_SLOT_POS][k][i] : nir_imm_float(b, k == 3);
      p[i] = nir_vec(b, c, 4);
   }
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *port = v[VARYING_SLOT_VIEWPORT][0][0];
   if (port && state->last_provokes)
      port = nir_bcsel(b, odd, v[VARYING_SLOT_VIEWPORT][0][1], v[VARYING_SLOT_VIEWPORT][0][2]);
   port = port ? nir_umin_imm(b, nir_u2u32(b, port), KK_MAX_VIEWPORTS - 1) : nir_imm_int(b, 0);
   size = nir_load_global_constant(
      b, 2, 32,
      nir_iadd(b, nir_iadd_imm(b, root, offsetof(struct kk_root_descriptor_table, conservative.viewport_size)),
               nir_u2u64(b, nir_imul_imm(b, port, 8))), .align_mul = 4);
   nir_def *flags = nir_imm_int(b, state->flags);
   nir_def *now = NULL;
   if (state->dynamic_clip || state->dynamic_lines)
      now = nir_load_global_constant(
         b, 1, 32, nir_iadd_imm(b, root, offsetof(struct kk_root_descriptor_table, conservative.flags)),
         .align_mul = 4);
   if (state->dynamic_clip)
      flags = nir_ior_imm(b, nir_iand_imm(b, now, ~KK_CONSERVATIVE_LINES), state->flags & KK_CONSERVATIVE_SAMPLES);
   nir_def *planes = libkk_conservative_planes(b, p[0], p[1], p[2], size);
   nir_def *whole = libkk_conservative_corners(b, p[0], p[1], p[2], size, flags, planes);
   nir_def *line = NULL, *place = NULL, *wide = NULL;
   if (state->flags & KK_CONSERVATIVE_SAMPLES) {
      nir_def *longer = nir_fmax(b, nir_channel(b, size, 0), nir_channel(b, size, 1));
      wide = nir_fdiv(b, size, nir_fmul_imm(b, longer, KK_CONSERVATIVE_WIDE)); /* kk_flush_vp_state() */
      place = nir_load_global_constant(
         b, 4, 32,
         nir_iadd(b, nir_iadd_imm(b, root, offsetof(struct kk_root_descriptor_table, conservative.viewport_place)),
                  nir_u2u64(b, nir_imul_imm(b, port, 16))), .align_mul = 4);
      line = libkk_conservative_line(b, whole, planes);
      state->test[4] = libkk_conservative_depth(b, p[0], p[1], p[2], planes, place, flags, port);
   }

   if (state->dynamic_lines) {
      nir_push_if(b, nir_test_mask(b, now, KK_CONSERVATIVE_LINES));
      as_it_is(b, state, v, odd, line ? libkk_conservative_edges(b, whole, planes, place, nir_imm_float(b, 0), nir_imm_int(b, 0)) : NULL,
               wide);
      nir_push_else(b, NULL);
   }

   nir_variable *part = nir_local_variable_create(b->impl, glsl_uint_type(), "part");
   nir_store_var(b, part, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   nir_def *which = nir_load_var(b, part);
   nir_break_if(b, nir_uge_imm(b, which, 2));
   nir_store_var(b, part, nir_iadd_imm(b, which, 1), 1);
   nir_def *corners, *least;
   if (line) {
      corners = libkk_conservative_cover(b, whole, planes, size, line, which);
      nir_def *edges = libkk_conservative_edges(b, whole, planes, place, line, which);
      for (unsigned k = 0; k < 4; k++)
         state->test[k] = nir_channels(b, edges, 0xf << 4 * k);
      least = nir_bcsel(b, nir_ieq_imm(b, which, 0), nir_imm_float(b, KK_CONSERVATIVE_LEAST_OVER_W_COVER / 2),
                        nir_fneg(b, line));
   } else {
      corners = libkk_conservative_part(b, whole, planes, which);
      least = nir_imm_float(b, KK_CONSERVATIVE_LEAST_OVER_W);
   }
   nir_def *count = nir_u2u32(b, nir_channel(b, corners, KK_CONSERVATIVE_COUNT));

   nir_variable *i = nir_local_variable_create(b->impl, glsl_uint_type(), "corner");
   nir_store_var(b, i, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      nir_def *n = nir_load_var(b, i);
      nir_break_if(b, nir_uge(b, n, count));
      nir_def *at = nir_unpack_64_2x32(b, nir_vector_extract(b, corners, n));
      nir_def *position = libkk_conservative_position(b, p[0], p[1], p[2], size, planes, at, least);
      if (line)
         position = nir_fmul(b, position, nir_vec4(b, nir_channel(b, wide, 0), nir_channel(b, wide, 1),
                                                   nir_imm_float(b, 1), nir_imm_float(b, 1)));
      if (line && state->flat)
         position = nir_vector_insert_imm(b, position, nir_fmul_imm(b, nir_channel(b, position, 3), 0.5), 2);
      nir_def *weight = libkk_conservative_weights(b, p[1], p[2], planes, at, least);
      for (unsigned s = 0; s < NUM_TOTAL_VARYING_SLOTS; s++) {
         for (unsigned c = 0; c < 4; c++) {
            const struct out *o = &state->out[s][c];
            if (!o->now)
               continue;
            nir_def *value;
            const bool clip = s >= VARYING_SLOT_CLIP_DIST0 && s <= VARYING_SLOT_CULL_DIST1;
            const bool real = nir_alu_type_get_base_type(o->type) == nir_type_float;
            if (s == VARYING_SLOT_POS)
               value = nir_channel(b, position, c);
            else if (clip || (real && state->in.read[s] >> c & 1 && !(state->in.flat[s] >> c & 1)))
               value = along(b, v[s][c], nir_channels(b, weight, state->in.straight[s] >> c & 1 ? 0xc : 0x3));
            else if (state->last_provokes)
               value = nir_bcsel(b, odd, v[s][c][1], v[s][c][2]);
            else
               value = v[s][c][0];
            nir_store_output(b, value, nir_imm_int(b, o->offset), .io_semantics = o->sem, .src_type = o->type,
                             .component = c);
         }
      }
      for (unsigned k = 0; k < 5 && line; k++)
         nir_store_output(b, state->test[k], nir_imm_int(b, 0), .src_type = nir_type_float32,
                          .io_semantics = {.location = state->slot[k], .num_slots = 1});
      nir_emit_vertex(b, 0);
      nir_store_var(b, i, nir_iadd_imm(b, n, 1), 1);
   }
   nir_pop_loop(b, NULL);
   nir_end_primitive(b, 0);
   nir_pop_loop(b, NULL);
   if (state->dynamic_lines)
      nir_pop_if(b, NULL);
}

static void
replace_vertex(nir_builder *b, nir_intrinsic_instr *intr, struct state *state)
{
   b->cursor = nir_before_instr(&intr->instr);
   if (nir_intrinsic_stream_id(intr) == 0) {
      if (intr->intrinsic == nir_intrinsic_end_primitive) {
         nir_store_var(b, state->count, nir_imm_int(b, 0), 1);
      } else {
         for (unsigned s = 0; s < NUM_TOTAL_VARYING_SLOTS; s++) {
            for (unsigned c = 0; c < 4; c++) {
               struct out *o = &state->out[s][c];
               if (!o->now)
                  continue;
               nir_store_var(b, o->kept[0], nir_load_var(b, o->kept[1]), 1);
               nir_store_var(b, o->kept[1], nir_load_var(b, o->kept[2]), 1);
               nir_store_var(b, o->kept[2], nir_load_var(b, o->now), 1);
            }
         }
         nir_def *count = nir_iadd_imm(b, nir_load_var(b, state->count), 1);
         nir_store_var(b, state->count, count, 1);
         nir_push_if(b, nir_uge_imm(b, count, 3));
         outline(b, state, nir_i2b(b, nir_iand_imm(b, nir_inot(b, count), 1)));
         nir_pop_if(b, NULL);
      }
   }
   nir_instr_remove(&intr->instr);
}

/* Vectors of 16 are the library's alone. */
static uint8_t
narrow(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return instr->type == nir_instr_type_phi && nir_instr_as_phi((nir_instr *)instr)->def.num_components <= 4 ? 0 : 1;
   const nir_alu_instr *alu = nir_instr_as_alu((nir_instr *)instr);
   bool wide = alu->def.num_components > 4;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      wide |= alu->src[i].src.ssa->num_components > 4;
   return wide ? 1 : 0;
}

/* The library's functions as part of the shader. */
static void
finish_library(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_phis_to_scalar, narrow, NULL);
   NIR_PASS(_, nir, nir_lower_alu_width, narrow, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
}

struct depth {
   nir_def *value, *from; /* and the position it was made from */
};

static bool
replace_depth(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct depth *depth = data;
   if (intr->intrinsic != nir_intrinsic_load_frag_coord || &intr->def == depth->from)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def_rewrite_uses_after(&intr->def, nir_vector_insert_imm(b, &intr->def, depth->value, 2));
   return true;
}

/* Leaves out the pixels that the triangle does not touch, and has the depth. */
static void
test_pixels(nir_shader *fs, const struct state *state, bool write_depth)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *part[5], *c[16];
   for (unsigned i = 0; i < 5; i++) {
      part[i] = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
                               .io_semantics = {.location = state->slot[i], .num_slots = 1});
      fs->info.inputs_read |= BITFIELD64_BIT(state->slot[i]);
   }
   for (unsigned i = 0; i < 16; i++)
      c[i] = nir_channel(&b, part[i / 4], i % 4);
   nir_def *edges = nir_vec(&b, c, 16);
   nir_def *at = nir_load_frag_coord(&b);
   if (state->flat) {
      nir_def *port = nir_channel(&b, part[4], 3);
      port = nir_f2u32(&b, nir_bcsel(&b, nir_flt_imm(&b, port, 0), nir_fsub_imm(&b, -1.0, port), port));
      nir_def *range = nir_load_global_constant(
         &b, 2, 32,
         nir_iadd(&b, nir_iadd_imm(&b, nir_load_buffer_ptr_kk(&b, 1, 64, .binding = 0),
                                   offsetof(struct kk_root_descriptor_table, draw.viewport_z_range)),
                  nir_u2u64(&b, nir_imul_imm(&b, port, 8))), .align_mul = 4);
      nir_def *depth = libkk_conservative_depth_at(&b, edges, part[4], nir_trim_vector(&b, at, 2), range);
      struct depth made = {depth, at};
      nir_shader_intrinsics_pass(fs, replace_depth, nir_metadata_control_flow, &made);
      if (write_depth && !(fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH))) {
         b.cursor = nir_after_impl(impl);
         nir_def *one = nir_channel(&b, range, 0), *other = nir_channel(&b, range, 1);
         nir_store_output(&b, nir_fclamp(&b, depth, nir_fmin(&b, one, other), nir_fmax(&b, one, other)), nir_imm_int(&b, 0), .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DEPTH, .num_slots = 1});
         fs->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
      }
   }
   /* of the pixel, not of the sample it may be shaded at */
   b.cursor = nir_after_def(at);
   nir_def *middle = nir_fadd_imm(&b, nir_ffloor(&b, nir_trim_vector(&b, at, 2)), 0.5);
   nir_def *touches = libkk_conservative_touches(&b, edges, part[4], middle);
   nir_demote_if(&b, nir_inot(&b, nir_i2b(&b, touches)));
   fs->info.fs.uses_discard = true;
   BITSET_SET(fs->info.system_values_read, SYSTEM_VALUE_FRAG_COORD);
   finish_library(fs);
   /* kk_lower_fs() has kept discarded pixels from writing before there were
    * these, and Metal does not. */
   NIR_PASS(_, fs, nir_lower_helper_writes, true);
   NIR_PASS(_, fs, nir_lower_is_helper_invocation);
}

/* gs and fs with their inputs and outputs lowered and linked. False when it
 * cannot be done. */
bool
kk_nir_conservative(nir_shader *gs, nir_shader *fs, uint32_t flags, bool dynamic_clip, bool dynamic_lines,
                    bool last_provokes, bool has_depth)
{
   struct state *state = rzalloc(NULL, struct state);
   state->flags = flags;
   state->dynamic_clip = dynamic_clip;
   state->dynamic_lines = dynamic_lines;
   state->last_provokes = last_provokes;
   state->flat = !has_depth || !fs->info.fs.early_fragment_tests;
   nir_shader_intrinsics_pass(fs, gather, nir_metadata_all, &state->in);

   if (flags & KK_CONSERVATIVE_SAMPLES) {
      /* flat inputs from the end, as kk_forward_gs_primitive_id has its */
      const uint64_t used = gs->info.outputs_written | fs->info.inputs_read;
      unsigned slot = VARYING_SLOT_VAR31, n = 0;
      for (; n < 5 && slot >= VARYING_SLOT_VAR0; slot--)
         if (!(used & BITFIELD64_BIT(slot)))
            state->slot[n++] = slot;
      if (n < 5) {
         ralloc_free(state);
         return false;
      }
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   state->count = nir_local_variable_create(impl, glsl_uint_type(), "vertices");
   nir_store_var(&b, state->count, nir_imm_int(&b, 0), 1);

   NIR_PASS(_, gs, nir_shader_intrinsics_pass, keep_output, nir_metadata_control_flow, state);
   /* those of the shader, not the ones that come in here */
   struct util_dynarray found = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         if (instr->type == nir_instr_type_intrinsic &&
             (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_emit_vertex ||
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_end_primitive))
            util_dynarray_append(&found, nir_instr_as_intrinsic(instr));
   util_dynarray_foreach(&found, nir_intrinsic_instr *, intr)
      replace_vertex(&b, *intr, state);
   util_dynarray_fini(&found);
   nir_progress(true, impl, nir_metadata_none);
   gs->info.gs.vertices_out = MAX2(gs->info.gs.vertices_out, 3) - 2;
   gs->info.gs.vertices_out *= KK_CONSERVATIVE_VERTICES;
   const bool ok = !state->failed;
   if (ok && flags & KK_CONSERVATIVE_SAMPLES)
      test_pixels(fs, state, has_depth);
   ralloc_free(state);
   finish_library(gs);
   nir_shader_gather_info(gs, impl);
   return ok;
}
