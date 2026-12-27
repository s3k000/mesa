/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * SPIR-V's DenormFlushToZero for 32-bit floats, on a GPU that keeps
 * denormals. Metal has no switch for it that both keeps and flushes, so a
 * shader that asks has them taken out around its arithmetic: of results, as
 * Vulkan wants, and of operands, as Direct3D does.
 */

#include "kk_private.h"
#include "kk_shader.h"

#include "nir.h"
#include "nir_builder.h"

#include "util/set.h"

struct flush_state {
   /* Values that have no denormals: what was flushed, and whole numbers */
   struct set *clean;
};

static nir_def *
flush_f32(nir_builder *b, nir_def *x)
{
   nir_def *denorm_or_zero = nir_ieq_imm(b, nir_iand_imm(b, x, 0x7f800000), 0);
   return nir_bcsel(b, denorm_or_zero, nir_iand_imm(b, x, 0x80000000), x);
}

/* Whether the operation only moves or picks its values: Vulkan has these keep
 * a denormal in either mode. */
static bool
moves_bits(nir_op op)
{
   return op == nir_op_mov || op == nir_op_bcsel || nir_op_is_vec_or_mov(op);
}

/* Vulkan names OpFNegate and FAbs among those that flush */
static bool
changes_sign(nir_op op)
{
   return op == nir_op_fneg || op == nir_op_fabs;
}

static bool
makes_whole_numbers(nir_op op)
{
   switch (op) {
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_fsign:
   case nir_op_b2f32:
   case nir_op_i2f32:
   case nir_op_u2f32:
      return true;
   default:
      return false;
   }
}

static bool
takes_float(const nir_alu_instr *alu, unsigned src)
{
   return nir_alu_type_get_base_type(nir_op_infos[alu->op].input_types[src]) ==
          nir_type_float;
}

/* Whether all that reads the value flushes it anyway, as arithmetic does with
 * a sign that belongs to its operand. */
static bool
only_feeds_arithmetic(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;

      const nir_alu_instr *user = nir_instr_as_alu(nir_src_use_instr(use));
      const unsigned src = container_of(use, nir_alu_src, src) - user->src;
      if (moves_bits(user->op) || !takes_float(user, src))
         return false;
   }
   return true;
}

static bool
flush_src(nir_builder *b, nir_src *src, struct flush_state *state)
{
   if (src->ssa->bit_size != 32 || _mesa_set_search(state->clean, src->ssa))
      return false;
   nir_def *flushed = flush_f32(b, src->ssa);
   nir_src_rewrite(src, flushed);
   return true;
}

static bool
flush_def(nir_builder *b, nir_def *def, struct flush_state *state)
{
   if (def->bit_size != 32)
      return false;
   b->cursor = nir_after_def(def);
   nir_def *flushed = flush_f32(b, def);
   nir_def_rewrite_uses_after(def, flushed);
   _mesa_set_add(state->clean, flushed);
   return true;
}

static bool
lower_alu(nir_builder *b, nir_alu_instr *alu, struct flush_state *state)
{
   if (moves_bits(alu->op))
      return false;

   const nir_op_info *info = &nir_op_infos[alu->op];
   bool progress = false;

   /* A sign on a clean value leaves it clean, one on an operand is flushed
    * with it. */
   if (changes_sign(alu->op)) {
      if (alu->def.bit_size != 32)
         return false;
      if (_mesa_set_search(state->clean, alu->src[0].src.ssa)) {
         _mesa_set_add(state->clean, &alu->def);
         return false;
      }
      return !only_feeds_arithmetic(&alu->def) &&
             flush_def(b, &alu->def, state);
   }

   b->cursor = nir_before_instr(&alu->instr);
   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (takes_float(alu, i))
         progress |= flush_src(b, &alu->src[i].src, state);
   }

   if (alu->def.bit_size == 32 && makes_whole_numbers(alu->op))
      _mesa_set_add(state->clean, &alu->def);
   else if (nir_alu_type_get_base_type(info->output_type) == nir_type_float)
      progress |= flush_def(b, &alu->def, state);
   return progress;
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                struct flush_state *state)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      if (nir_alu_type_get_base_type(
             nir_op_infos[nir_intrinsic_reduction_op(intr)].output_type) !=
          nir_type_float)
         return false;
      break;
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
      break;
   default:
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   const bool progress = flush_src(b, &intr->src[0], state);
   return flush_def(b, &intr->def, state) || progress;
}

/* What an atomic leaves in memory is a result too, and Metal flushes it as
 * little as any other: a loop of the arithmetic and a compare-exchange. */
static bool
lower_atomic(nir_builder *b, nir_intrinsic_instr *intr,
             struct flush_state *state)
{
   if (intr->intrinsic != nir_intrinsic_deref_atomic || intr->def.bit_size != 32)
      return false;

   nir_op op;
   switch (nir_intrinsic_atomic_op(intr)) {
   case nir_atomic_op_fadd: op = nir_op_fadd; break;
   case nir_atomic_op_fmin: op = nir_op_fmin; break;
   case nir_atomic_op_fmax: op = nir_op_fmax; break;
   default: return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   flush_src(b, &intr->src[1], state);
   nir_def *operand = intr->src[1].ssa;

   nir_variable *seen =
      nir_local_variable_create(b->impl, glsl_uint_type(), "atomic.seen");
   nir_store_var(b, seen,
                 nir_load_deref_with_access(
                    b, deref, access | ACCESS_ATOMIC | ACCESS_COHERENT),
                 0x1);
   nir_push_loop(b);
   {
      nir_def *before = nir_load_var(b, seen);
      nir_def *after =
         flush_f32(b, nir_build_alu2(b, op, flush_f32(b, before), operand));
      nir_def *found = nir_deref_atomic_swap(
         b, 32, &deref->def, before, after, .access = access,
         .atomic_op = nir_atomic_op_cmpxchg);
      nir_store_var(b, seen, found, 0x1);
      nir_break_if(b, nir_ieq(b, found, before));
   }
   nir_pop_loop(b, NULL);
   nir_def_replace(&intr->def, nir_load_var(b, seen));
   return true;
}

static bool
lower_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type == nir_instr_type_alu)
      return lower_alu(b, nir_instr_as_alu(instr), data);
   if (instr->type == nir_instr_type_intrinsic)
      return lower_intrinsic(b, nir_instr_as_intrinsic(instr), data);
   return false;
}

static bool
lower_atomic_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   return lower_atomic(b, intr, data);
}

bool
kk_nir_lower_denorm_flush(nir_shader *nir)
{
   if (!(nir->info.float_controls_execution_mode &
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32))
      return false;

   struct flush_state state = {.clean = _mesa_pointer_set_create(NULL)};
   if (!state.clean)
      return false;
   bool progress = nir_shader_instructions_pass(
      nir, lower_instr, nir_metadata_control_flow, &state);
   progress |= nir_shader_intrinsics_pass(nir, lower_atomic_instr,
                                          nir_metadata_none, &state);
   _mesa_set_destroy(state.clean, NULL);

   /* Done: what later passes make of an operation keeps its flushed result,
    * and need not know, nor make fcanonicalize. */
   nir->info.float_controls_execution_mode &=
      ~FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   return progress;
}
