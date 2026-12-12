/* SPDX-License-Identifier: MIT */

#include "kk_cmd_buffer.h"
#include "nir_builder.h"

/* Availability is written after the shader finishes. Neither addition
 * needs a 64-bit lock, including the carry into the high word. */
void
kk_nir_add_stat(nir_builder *b, nir_def *addr, nir_def *lo, nir_def *hi)
{
   nir_push_if(b, nir_ine_imm(b, addr, 0));
   nir_def *old = nir_global_atomic(b, 32, addr, lo, .atomic_op = nir_atomic_op_iadd);
   nir_def *carry = nir_b2i32(b, nir_ult(b, nir_iadd(b, old, lo), old));
   hi = hi ? nir_iadd(b, hi, carry) : carry;
   nir_push_if(b, nir_ine_imm(b, hi, 0));
   nir_global_atomic(b, 32, nir_iadd_imm(b, addr, 4), hi, .atomic_op = nir_atomic_op_iadd);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}

static void
increment(nir_builder *b, unsigned stat, nir_def *n)
{
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   unsigned offset = offsetof(struct kk_root_descriptor_table, statistics) + stat * 8;
   nir_def *addr = nir_build_load_global_constant(
      b, 1, 64, nir_iadd_imm(b, root, offset), .align_mul = 8);
   kk_nir_add_stat(b, addr, n, NULL);
}

/* A full-screen draw can have millions of fragments. Count the
 * participating lanes once and let one of them update the report.
 * The helper test must precede both the ballot and the election. */
static void
count_lanes(nir_builder *b, unsigned stat)
{
   nir_def *mask = nir_ballot(b, 1, 32, nir_imm_true(b));
   nir_push_if(b, nir_elect(b, 1));
   increment(b, stat, nir_bit_count(b, mask));
   nir_pop_if(b, NULL);
}

/* Shading-rate lowering broadcasts results from a subset of the
 * covered pixels. Count only the lanes entering the shader body. */
void
kk_nir_count_coarse_fragments(nir_block *body)
{
   nir_builder b = nir_builder_at(nir_before_block(body));
   count_lanes(&b, KK_STAT(FRAGMENT_SHADER_INVOCATIONS));
   nir_progress(true, b.impl, nir_metadata_none);
}

/* Count one output per input at the clipper, including primitives that
 * are subsequently discarded without producing samples. */
static void
clip(nir_builder *b, nir_def *n)
{
   increment(b, KK_STAT(CLIPPING_INVOCATIONS), n);
   increment(b, KK_STAT(CLIPPING_PRIMITIVES), n);
}

static bool
mesh_count(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_set_vertex_and_primitive_count)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
   clip(b, intr->src[1].ssa);
   nir_pop_if(b, NULL);
   return true;
}

/* Insert before poly expands the GS into several programs. A strip
 * contributes one primitive at each vertex from the first complete one. */
static bool
geometry_count(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_emit_vertex &&
       intr->intrinsic != nir_intrinsic_end_primitive)
      return false;
   nir_variable **length = data;
   unsigned stream = nir_intrinsic_stream_id(intr);
   b->cursor = nir_before_instr(&intr->instr);
   if (intr->intrinsic == nir_intrinsic_end_primitive) {
      nir_store_var(b, length[stream], nir_imm_int(b, 0), 1);
      return true;
   }
   nir_def *n = nir_iadd_imm(b, nir_load_var(b, length[stream]), 1);
   nir_store_var(b, length[stream], n, 1);
   nir_push_if(b, nir_uge_imm(b, n, nir_verts_in_output_prim(b->shader)));
   nir_def *one = nir_imm_int(b, 1);
   increment(b, KK_STAT(GEOMETRY_SHADER_PRIMITIVES), one);
   nir_push_if(b, nir_ieq_imm(b, nir_load_rasterization_stream(b), stream));
   clip(b, one);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   return true;
}

void
kk_nir_statistics(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   switch (s->info.stage) {
   case MESA_SHADER_VERTEX:
      count_lanes(&b, KK_STAT(VERTEX_SHADER_INVOCATIONS));
      break;
   case MESA_SHADER_FRAGMENT:
      nir_push_if(&b, nir_inot(&b, nir_is_helper_invocation(&b, 1)));
      count_lanes(&b, KK_STAT(FRAGMENT_SHADER_INVOCATIONS));
      nir_pop_if(&b, NULL);
      break;
   case MESA_SHADER_COMPUTE: {
      unsigned n = 1;
      for (unsigned i = 0; i < 3; i++)
         n *= s->info.workgroup_size[i];
      nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
      increment(&b, KK_STAT(COMPUTE_SHADER_INVOCATIONS), nir_imm_int(&b, n));
      nir_pop_if(&b, NULL);
      break;
   }
   case MESA_SHADER_TESS_EVAL:
      count_lanes(&b, KK_STAT(TESSELLATION_EVALUATION_SHADER_INVOCATIONS));
      break;
   case MESA_SHADER_GEOMETRY: {
      increment(&b, KK_STAT(GEOMETRY_SHADER_INVOCATIONS), nir_imm_int(&b, 1));
      nir_variable *length[4];
      for (unsigned i = 0; i < ARRAY_SIZE(length); ++i) {
         length[i] = nir_local_variable_create(impl, glsl_uint_type(), "strip_length");
         nir_store_var(&b, length[i], nir_imm_int(&b, 0), 1);
      }
      nir_progress(true, impl, nir_metadata_none);
      nir_shader_intrinsics_pass(s, geometry_count, nir_metadata_none, length);
      NIR_PASS(_, s, nir_lower_vars_to_ssa);
      return;
   }
   case MESA_SHADER_MESH:
      nir_shader_intrinsics_pass(s, mesh_count, nir_metadata_none, NULL);
      return;
   default:
      return;
   }
   nir_progress(true, impl, nir_metadata_none);
}
