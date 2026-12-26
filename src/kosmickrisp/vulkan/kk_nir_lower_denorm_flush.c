/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * SPIR-V's DenormFlushToZero for 32-bit floats, on a GPU that keeps
 * denormals. Metal has no switch for it that both keeps and flushes, so a
 * shader that asks has them taken out before and after its arithmetic.
 */

#include "kk_private.h"
#include "kk_shader.h"

#include "nir.h"
#include "nir_builder.h"

static nir_def *
flush_f32(nir_builder *b, nir_def *x)
{
   nir_def *denorm_or_zero = nir_ieq_imm(b, nir_iand_imm(b, x, 0x7f800000), 0);
   return nir_bcsel(b, denorm_or_zero, nir_iand_imm(b, x, 0x80000000), x);
}

/* Whether the operation only moves or picks its values, or changes their
 * sign: these keep a denormal in either mode. */
static bool
moves_bits(nir_op op)
{
   switch (op) {
   case nir_op_mov:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_bcsel:
      return true;
   default:
      return nir_op_is_vec_or_mov(op);
   }
}

static bool
lower_alu(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (moves_bits(alu->op))
      return false;

   const nir_op_info *info = &nir_op_infos[alu->op];
   bool progress = false;

   b->cursor = nir_before_instr(&alu->instr);
   for (unsigned i = 0; i < info->num_inputs; i++) {
      nir_def *src = alu->src[i].src.ssa;
      if (nir_alu_type_get_base_type(info->input_types[i]) != nir_type_float ||
          src->bit_size != 32)
         continue;
      nir_src_rewrite(&alu->src[i].src, flush_f32(b, src));
      progress = true;
   }

   if (nir_alu_type_get_base_type(info->output_type) == nir_type_float &&
       alu->def.bit_size == 32) {
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *flushed = flush_f32(b, &alu->def);
      nir_def_rewrite_uses_after(&alu->def, flushed);
      progress = true;
   }
   return progress;
}

bool
kk_nir_lower_denorm_flush(nir_shader *nir)
{
   if (!(nir->info.float_controls_execution_mode &
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32))
      return false;

   bool progress = nir_shader_alu_pass(nir, lower_alu,
                                       nir_metadata_control_flow, NULL);
   /* Done: passes after this one need not know, nor make fcanonicalize. */
   nir->info.float_controls_execution_mode &=
      ~FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   return progress;
}
