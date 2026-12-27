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

static bool
once(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!writes(intr))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_push_if(b, data);
   nir_instr_remove(&intr->instr);
   nir_builder_instr_insert(b, &intr->instr);
   if (!nir_intrinsic_infos[intr->intrinsic].has_dest) {
      nir_pop_if(b, NULL);
      return true;
   }
   nir_push_else(b, NULL);
   nir_def *none = nir_undef(b, intr->def.num_components, intr->def.bit_size);
   nir_pop_if(b, NULL);
   nir_def *phi = nir_if_phi(b, &intr->def, none);
   nir_def_rewrite_uses(&intr->def, phi);
   nir_phi_src *own = nir_phi_get_src_from_block(nir_def_as_phi(phi), intr->instr.block);
   nir_src_rewrite(&own->src, &intr->def);
   return true;
}

/* Metal runs a fragment function that writes memory once for every covered
 * sample, whatever it reads. Vulkan wants once a pixel without sample shading:
 * the first sample covered is the one that writes. With early tests that is the
 * first to pass them, as Metal does not run it for the others.
 *
 * What an atomic returns is known to that sample only; the colours of the
 * others are undefined where they depend on it.
 *
 * Still written twice (M6, a plain Metal program as well): the pixels along the
 * cut where the GPU cuts a triangle that leaves the viewport or the depths from 0
 * to 1. Each part is a triangle of its own there, with some of the samples. */
bool
kk_nir_write_once_a_pixel(nir_shader *nir)
{
   bool any = false;
   nir_foreach_function_impl(impl, nir)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            any |= instr->type == nir_instr_type_intrinsic && writes(nir_instr_as_intrinsic(instr));
   if (!any)
      return false;
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
   if (nir->info.fs.early_fragment_tests)
      nir->info.fs.post_depth_coverage = true;
   nir_def *first = nir_ieq(&b, nir_load_sample_id(&b), nir_find_lsb(&b, nir_load_sample_mask_in(&b)));
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID);
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
   return nir_shader_intrinsics_pass(nir, once, nir_metadata_none, first);
}
