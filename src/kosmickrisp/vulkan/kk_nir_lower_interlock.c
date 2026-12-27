/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_fragment_shader_interlock, and side effects of a fragment shader with
 * several samples a pixel.
 *
 * Metal orders the fragments of a pixel through a resource of a raster order
 * group: the first access to it waits for the earlier triangles' fragments that
 * accessed it. nir_to_air makes begin and end such an access, a volatile read of
 * a buffer nothing writes (kk_air.c, "anchor"). What the critical section itself
 * reads and writes needs no group, only a fence on either side.
 *
 * Measured on Apple10 and Apple11 GPUs, triangles of random depth, order and
 * edges (every pair of fragments of one pixel compared):
 *    1 sample                           0 of 238,905 pairs in the wrong order
 *    2, 4, 8 samples, one in common     0 of 837,936
 *    2, 4, 8 samples, none in common    623 of 8,879, 4 to 8 %
 * The last are free to overlap with sample interlock, not with pixel interlock.
 */
#include "kk_shader.h"

#include "nir_builder.h"

/* Barriers where the critical section begins and ends, for NIR's passes and as
 * the fences. Early, before anything moves a load. */
static bool
add_fence(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic == nir_intrinsic_begin_invocation_interlock)
      b->cursor = nir_after_instr(&intr->instr);
   else if (intr->intrinsic == nir_intrinsic_end_invocation_interlock)
      b->cursor = nir_before_instr(&intr->instr);
   else
      return false;
   nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_ssbo | nir_var_mem_global | nir_var_image);
   return true;
}

bool
kk_nir_fence_interlock(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, add_fence, nir_metadata_control_flow, NULL);
}

/* As nir_lower_helper_writes has them. */
static bool
writes(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_bounded:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      return true;
   default:
      return false;
   }
}

/* So many writes in loops are left out before an invocation takes part in all. */
#define LEFT_OUT_MOST 1024

struct once {
   nir_def *first;
   nir_variable *left_out; /* writes left out in loops so far; NULL without such */
};

static bool
in_loop(const nir_instr *instr)
{
   for (const nir_cf_node *n = instr->block->cf_node.parent; n; n = n->parent)
      if (n->type == nir_cf_node_loop)
         return true;
   return false;
}

/* What an atomic returns to an invocation it is left out of. A swap: that what it
 * compares with was there, so that a loop which tries until it is ends at once.
 * Others 0, a place that is there if it is used as one. */
static nir_def *
left_out_result(nir_builder *b, const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_global_atomic_swap:
      return intr->src[1].ssa;
   case nir_intrinsic_ssbo_atomic_swap:
      return intr->src[2].ssa;
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_bindless_image_atomic_swap:
      return intr->src[3].ssa;
   default:
      return nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
   }
}

static bool
once(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct once *o = data;
   if (!writes(intr))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *part = o->first, *count = NULL;
   if (o->left_out) {
      nir_def *n = nir_load_var(b, o->left_out);
      part = nir_ior(b, part, nir_uge_imm(b, n, LEFT_OUT_MOST));
      if (in_loop(&intr->instr))
         count = n;
   }
   const bool result = nir_intrinsic_infos[intr->intrinsic].has_dest;
   nir_push_if(b, part);
   nir_instr_remove(&intr->instr);
   nir_builder_instr_insert(b, &intr->instr);
   nir_push_else(b, NULL);
   nir_def *none = result ? left_out_result(b, intr) : NULL;
   if (count)
      nir_store_var(b, o->left_out, nir_iadd_imm(b, count, 1), 1);
   nir_pop_if(b, NULL);
   if (!result)
      return true;
   nir_def *phi = nir_if_phi(b, &intr->def, none);
   nir_def_rewrite_uses(&intr->def, phi);
   nir_phi_src *own = nir_phi_get_src_from_block(nir_def_as_phi(phi), intr->instr.block);
   nir_src_rewrite(&own->src, &intr->def);
   return true;
}

/* A loop that waits for memory to change and writes none itself. */
static bool
waits_in_loop(const nir_loop *loop)
{
   bool wrote = false, waits = false;
   nir_foreach_block_in_cf_node(block, (nir_cf_node *)&loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         wrote |= writes(intr);
         waits |= !writes(intr) && nir_intrinsic_has_access(intr) &&
                  (nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE)) &&
                  nir_intrinsic_infos[intr->intrinsic].has_dest;
      }
   }
   return waits && !wrote;
}

static bool
any_loop_waits(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (waits_in_loop(loop) || any_loop_waits(&loop->body))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (any_loop_waits(&nif->then_list) || any_loop_waits(&nif->else_list))
            return true;
      }
   }
   return false;
}

/* Metal runs a fragment function that writes memory once for every covered
 * sample, whatever it reads. Vulkan wants once a pixel without sample shading:
 * the first sample covered is the one that writes. With early tests that is the
 * first to pass them, as Metal does not run it for the others.
 *
 * What an atomic returns is known to that sample only (left_out_result() for the
 * others), so their colours are not right where they depend on it.
 *
 * No loop may run for ever by this, or the GPU hangs. One without a write left out
 * runs as it would without this pass. In one with such writes an invocation counts
 * them, and from LEFT_OUT_MOST on it does all its writes itself, also those behind
 * the loop: who takes a lock in a loop has to give it back. From there on it is an
 * invocation like any other, as Metal would have run it, and ends when the program's
 * own loop does. Left is a loop that waits for memory without a write of its own: it
 * could wait for what was left out before it. With such a loop the shader stays as
 * Metal runs it, once a sample.
 *
 * It does so too if the program reads its coverage and has early tests: the first
 * sample is that of the coverage after the tests, the program's is that before, and
 * Metal has one of the two.
 *
 * Still written twice (M6, a plain Metal program as well): the pixels along the
 * cut where the GPU cuts a triangle that leaves the viewport or the depths from 0
 * to 1. Each part is a triangle of its own there, with some of the samples. */
bool
kk_nir_write_once_a_pixel(nir_shader *nir, bool reads_coverage)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool any = false, loops = false;
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         if (instr->type == nir_instr_type_intrinsic && writes(nir_instr_as_intrinsic(instr))) {
            any = true;
            loops |= in_loop(instr);
         }
   if (!any || any_loop_waits(&impl->body))
      return false;
   if (nir->info.fs.early_fragment_tests) {
      if (reads_coverage && !nir->info.fs.post_depth_coverage)
         return false;
      nir->info.fs.post_depth_coverage = true;
   }
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct once o = {
      .first = nir_ieq(&b, nir_load_sample_id(&b), nir_find_lsb(&b, nir_load_sample_mask_in(&b)))};
   if (loops) {
      o.left_out = nir_local_variable_create(impl, glsl_uint_type(), "left_out");
      nir_store_var(&b, o.left_out, nir_imm_int(&b, 0), 1);
   }
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID);
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
   nir_shader_intrinsics_pass(nir, once, nir_metadata_none, &o);
   if (loops)
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   return true;
}
