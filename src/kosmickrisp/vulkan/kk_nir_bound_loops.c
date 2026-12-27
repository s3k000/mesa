/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#include "kk_rt_pipeline.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_loop_analyze.h"
#include "util/u_dynarray.h"

/* A loop that is known to run exactly so often, or less than that when it is left
 * early, and has none in it, is counted as a whole in front of it. Where only a
 * limit is known, as in min(count, 1000), the rounds may be none at all.
 *
 * And only a short one, should a loop be left in a way that does not show here:
 * 20 million rounds would be over the bound before the first. */
#define COUNTED_AT_ONCE 1024u

struct found_loop {
   nir_loop *loop;
   uint32_t trips; /* 0: count each */
};

/* Whether each round has to be counted: another loop is in it, or a report of an
 * intersection. That one ends the shader when the ray takes its first hit, which
 * the loop does not show yet. */
static bool
counts_each(nir_loop *loop)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (nir_block_get_following_loop(block))
         return true;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_report_ray_intersection)
            return true;
      }
   }
   return false;
}

/* Counts the rounds of all loops of a function in `steps` and returns from the
 * function when they are more than `max_steps`. The variables are the
 * invocation's: from then on every loop that is entered ends at once, also those
 * of the caller, whatever they wait for.
 *
 * Every round of a loop passes a count or belongs to one made in front of it, so
 * no more than max_steps + COUNTED_AT_ONCE rounds are begun, plus one for each
 * loop that is still open then. */
bool
kk_nir_bound_loops(nir_function_impl *impl, nir_variable *steps,
                   nir_variable *max_steps)
{
   nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all, false);

   struct util_dynarray loops = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, impl) {
      nir_loop *loop = nir_block_get_following_loop(block);
      if (!loop)
         continue;
      const nir_loop_info *info = loop->info;
      const bool known = info && !info->complex_loop &&
                         info->exact_trip_count_known && info->max_trip_count &&
                         info->max_trip_count <= COUNTED_AT_ONCE &&
                         !counts_each(loop);
      struct found_loop found = {loop, known ? info->max_trip_count : 0u};
      util_dynarray_append(&loops, found);
   }

   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach(&loops, struct found_loop, found) {
      b.cursor = found->trips
                    ? nir_before_cf_node(&found->loop->cf_node)
                    : nir_after_phis(nir_loop_first_block(found->loop));
      nir_def *now =
         nir_iadd_imm(&b, nir_load_var(&b, steps), MAX2(found->trips, 1u));
      nir_store_var(&b, steps, now, 0x1);
      nir_push_if(&b, nir_ult(&b, nir_load_var(&b, max_steps), now));
      nir_jump(&b, nir_jump_return);
      nir_pop_if(&b, NULL);
   }

   const bool progress = loops.size != 0;
   util_dynarray_fini(&loops);
   return nir_progress(progress, impl, nir_metadata_none);
}
