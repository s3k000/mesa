/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Launches of pipelines that are split without waiting for the GPU and without
 * the kernel of all shaders: KK_RT_SPLIT_RULE, see kk_rt_split.h.
 */

#include "kk_rt_split_priv.h"

#include "kk_bo.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_rt_table.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_queue.h"
#endif

#include "util/log.h"
#include "util/set.h"
#include "util/u_atomic.h"

/* Whether a launch may name the kernel beside others. Commands wait for all that
 * they name: with the rule only for what is known to be there. Under the lock. */
bool
kk_rt_may_offer(const struct kk_rt_split *split, struct split_try *t)
{
   if (!kk_rt_is_ready(split, t->pso))
      return false;
#if KK_REMOTE
   if (kk_rt_split_mode() != KK_RT_SPLIT_RULE ||
       kosm_device_tells_ready(split->dev->mtl_handle))
      return true;
   if (!t->ran && t->queue)
      t->ran = kosm_queue_has_completed(t->queue, t->commit);
   return t->ran;
#else
   return true;
#endif
}

void
kk_rt_cuts_expect(struct kk_cmd_buffer *cmd)
{
   if (kk_rt_split_mode() != KK_RT_SPLIT_RULE)
      return;
   struct kk_rt_kernels *k = kk_cmd_buffer_device(cmd)->rt.kernels;
   util_dynarray_foreach(&cmd->rt_cuts, struct kk_rt_cut, cut) {
      struct kk_rt_split *split = cut->split;
      cut->guess = kk_rt_tables_guess(cmd, cut->launch);
      if (!cut->guess)
         continue;
      if (!kk_rt_has_raygen(split, cut->guess)) {
         cut->guess = 0; /* a table of another pipeline, or one long gone */
         continue;
      }
      mtx_lock(&k->lock);
      _mesa_set_add(k->launched, (void *)(uintptr_t)cut->guess);
      const uint32_t count = kk_rt_add_launched(split);
      const uint32_t first = split->try_count - count;
      mtx_unlock(&k->lock);
      for (uint32_t i = 0; i < count; i++)
         kk_rt_queue_ahead(split, split->tries[first + i].id);
   }
}

static bool
tally(struct kk_rt_kernels *k, uint32_t *what, bool placed)
{
   if (kk_rt_stats()) {
      mtx_lock(&k->lock);
      ++*what;
      if ((k->placed + k->unknown + k->unready + k->distrusted) % 1024 == 0)
         kk_rt_say_launches(k);
      mtx_unlock(&k->lock);
   }
   return placed;
}

void
kk_rt_say_launches(const struct kk_rt_kernels *k)
{
   mesa_logi("kk: %u launches of split pipelines went on at once. The driver "
             "asked the GPU for %u with an unknown shader, %u whose kernel was "
             "not ready, %u after a wrong guess",
             k->placed, k->unknown, k->unready, k->distrusted);
}

bool
kk_rt_cut_place(struct kk_device *dev, mtl_command_queue *queue,
                struct kk_rt_cut *cut)
{
   struct kk_rt_split *split = cut->split;
   struct kk_rt_kernels *k = dev->rt.kernels;
   p_atomic_set(cut->found, 0u);
   p_atomic_set(cut->expected, 0u);
   cut->placed = 0;
   if (kk_rt_split_mode() != KK_RT_SPLIT_RULE)
      return false;

   mtl_compute_pipeline_state *pso = NULL;
   mtx_lock(&k->lock);
   const bool ask = k->ask[split->cookie % KK_RT_WRONG_SLOTS] ||
                    k->mistakes >= KK_RT_WRONG_MOST;
   if (ask)
      cut->guess = 0;
   for (uint32_t i = 0; cut->guess && i < split->try_count; i++) {
      if (split->tries[i].id == cut->guess)
         pso = split->tries[i].pso;
   }
   mtx_unlock(&k->lock);
   mtl_compute_pipeline_state *whole = kk_rt_ready_whole(split);
   uint32_t expected = cut->guess;
   if (whole) {
      pso = whole;
      expected = 0;
   } else if (!cut->guess) {
      return tally(k, ask ? &k->distrusted : &k->unknown, false);
   } else if (!kk_rt_is_ready(split, pso)) {
#if KK_REMOTE
      /* The GPU cannot be asked before somebody signals, maybe this thread. */
      if (!kosm_queue_is_open(queue) && !kk_rt_split_rule_for_all())
         return tally(k, &k->unready, false);
#endif
      const char *why;
      pso = kk_rt_wait_for_kernel(split, cut->guess,
                                  kk_rt_get_kernel(split, cut->guess, NULL),
                                  &why);
      if (!pso)
         return tally(k, &k->unready, false);
   }
   if (pso == kk_rt_ready_whole(split))
      expected = 0; /* it became ready meanwhile */
   cut->placed = expected;
   p_atomic_set(cut->expected, expected);
#if KK_REMOTE
   kosm_compute_put_pipeline(cut->place, pso);
#endif
   return tally(k, &k->placed, true);
}

void
kk_rt_cuts_committed(struct kk_cmd_buffer *cmd, mtl_command_queue *queue)
{
#if KK_REMOTE
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   if (kk_rt_split_mode() != KK_RT_SPLIT_RULE ||
       kosm_device_tells_ready(dev->mtl_handle))
      return;
   struct kk_rt_kernels *k = dev->rt.kernels;
   mtx_lock(&k->lock);
   util_dynarray_foreach(&cmd->rt_cuts, struct kk_rt_cut, cut) {
      for (uint32_t i = 0; cut->placed && i < cut->split->try_count; i++) {
         struct split_try *t = &cut->split->tries[i];
         if (t->id == cut->placed && !t->queue) {
            t->commit = kosm_queue_last_commit(queue);
            t->queue = queue;
         }
      }
   }
   mtx_unlock(&k->lock);
#endif
}

/* Launches for which the driver had expected another shader. Under the lock. */
void
kk_rt_heed_mistakes(struct kk_rt_kernels *k)
{
   uint32_t *wrong = k->wrong ? k->wrong->cpu : NULL;
   for (uint32_t i = 0; wrong && i < KK_RT_WRONG_SLOTS; i++) {
      if (likely(!p_atomic_read(&wrong[2 * i])))
         continue;
      const uint32_t left_out = p_atomic_xchg(&wrong[2 * i + 1], 0u);
      const uint32_t id = p_atomic_xchg(&wrong[2 * i], 0u);
      if (!k->ask[i] || left_out)
         mesa_logw("kk: a launch of ray tracing pipeline %u was for ray "
                   "generation shader %08x, not for the one that the driver "
                   "expected%s. From now on it asks before each",
                   k->cookies[i], left_out ? left_out : id,
                   left_out ? ", and was left out" : "; it ran all the same");
      if (!k->ask[i] && ++k->mistakes == KK_RT_WRONG_MOST)
         mesa_logw("kk: the driver asks before all ray tracing launches now");
      k->ask[i] = true;
   }
}
