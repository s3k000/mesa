/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "kk_rt_split.h"
#include "kk_rt_split_priv.h"

#include "kk_bo.h"
#include "kk_cmd_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_device.h"
#include "kk_rt_pipeline.h"
#include "kk_rt_table.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_queue.h"
#endif
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/set.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_queue.h"

#include "vk_descriptor_set_layout.h"
#include "vk_pipeline_layout.h"

#include <stdlib.h>
#include <string.h>

DEBUG_GET_ONCE_NUM_OPTION(rt_split, "KK_KOSM_RT_SPLIT", 0)

/* KK_KOSM_RT_WHOLE_EARLY=1: starts the kernel of all shaders when the pipeline
 * is made, and not when its first launch is recorded. An engine may make
 * pipelines that it never launches, and this kernel may take minutes. */
DEBUG_GET_ONCE_BOOL_OPTION(rt_whole_early, "KK_KOSM_RT_WHOLE_EARLY", false)

/* Below so many bytes of serialized NIR one kernel is made in a moment. */
#define KK_RT_SPLIT_MIN_BYTES (256u << 10)
#define KK_RT_SPLIT_THREADS   4u
/* No launch waits longer than this for its turn on the GPU, nor for its own
 * kernel before that is handed over unfinished. Work before it may itself wait
 * for a compiler. */
#ifndef KK_RT_ANSWER_NS
#define KK_RT_ANSWER_NS (60ll * 1000000000ll)
#endif

int
kk_rt_split_mode(void)
{
   const int mode = (int)debug_get_option_rt_split();
   return mode == 5 ? KK_RT_SPLIT_RULE : mode;
}

bool
kk_rt_split_rule_for_all(void)
{
   return debug_get_option_rt_split() == 5;
}

static uint32_t
hash_key(const void *key)
{
   return *(const uint32_t *)key;
}

static bool
equal_keys(const void *a, const void *b)
{
   return !memcmp(a, b, BLAKE3_KEY_LEN);
}

void
kk_rt_split_init(struct kk_device *dev)
{
   dev->rt.kernels = NULL;
   if (kk_rt_split_mode() <= 0 || !dev->vk.enabled_features.rayTracingPipeline)
      return;
#if KK_REMOTE
   if (kk_rt_split_mode() == 1 && !kosm_device_tells_ready(dev->mtl_handle)) {
      mesa_logi("kk: ray tracing pipelines are not split: the helper does not "
                "say when a kernel is ready");
      return;
   }
#else
   return;
#endif
   struct kk_rt_kernels *k = calloc(1, sizeof(*k));
   if (!k)
      return;
   k->by_key = _mesa_hash_table_create(NULL, hash_key, equal_keys);
   k->launched = _mesa_pointer_set_create(NULL);
   if (kk_alloc_bo(dev, &dev->vk.base, KK_RT_SEEN_IDS * sizeof(uint32_t), 256,
                   &k->seen) != VK_SUCCESS)
      k->seen = NULL;
   const bool rule = kk_rt_split_mode() == KK_RT_SPLIT_RULE;
   const uint32_t wrong_bytes = KK_RT_WRONG_SLOTS * 2u * sizeof(uint32_t);
   if (rule && kk_alloc_bo(dev, &dev->vk.base, wrong_bytes, 256, &k->wrong) !=
                  VK_SUCCESS)
      k->wrong = NULL;
   if (!k->by_key || !k->launched || !k->seen || (rule && !k->wrong) ||
       !util_queue_init(&k->queue, "kk_rt", 1024, KK_RT_SPLIT_THREADS,
                        UTIL_QUEUE_INIT_RESIZE_IF_FULL, NULL)) {
      _mesa_hash_table_destroy(k->by_key, NULL);
      _mesa_set_destroy(k->launched, NULL);
      if (k->seen)
         kk_destroy_bo(dev, k->seen);
      if (k->wrong)
         kk_destroy_bo(dev, k->wrong);
      free(k);
      return;
   }
   memset(k->seen->cpu, 0, KK_RT_SEEN_IDS * sizeof(uint32_t));
   if (k->wrong)
      memset(k->wrong->cpu, 0, wrong_bytes);
   mtx_init(&k->lock, mtx_plain);
   cnd_init(&k->built);
   dev->rt.kernels = k;
}

void
kk_rt_split_finish(struct kk_device *dev)
{
   struct kk_rt_kernels *k = dev->rt.kernels;
   if (!k)
      return;
   kk_rt_split_heed(dev); /* the last launches, for the log */
   if (kk_rt_stats() && kk_rt_split_mode() == KK_RT_SPLIT_RULE)
      kk_rt_say_launches(k);
   /* Jobs that a queue still has when it is destroyed are not cleaned up. */
   mtx_lock(&k->lock);
   k->closing = true;
   mtx_unlock(&k->lock);
   util_queue_finish(&k->queue);
   util_queue_destroy(&k->queue);
   hash_table_foreach(k->by_key, e) {
      struct kk_rt_kernel *kernel = e->data;
      if (kernel->pso)
         mtl_release(kernel->pso);
      free(kernel);
   }
   _mesa_hash_table_destroy(k->by_key, NULL);
   _mesa_set_destroy(k->launched, NULL);
   kk_destroy_bo(dev, k->seen);
   if (k->wrong)
      kk_destroy_bo(dev, k->wrong);
   cnd_destroy(&k->built);
   mtx_destroy(&k->lock);
   free(k);
   dev->rt.kernels = NULL;
}

bool
kk_rt_split_wanted(struct kk_device *dev, const struct kk_rt_pipeline *pipeline)
{
   if (!dev->rt.kernels)
      return false;
   uint32_t first = 0, raygens = 0;
   uint64_t bytes = 0;
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      const struct kk_rt_stage *st = &pipeline->stages[i];
      if (!st->known || !st->known->nir)
         return false;
      bytes += st->known->nir_size;
      if (st->stage == MESA_SHADER_RAYGEN && st->shader_id != first) {
         first = first ? first : st->shader_id;
         raygens++;
      }
   }
   if ((kk_rt_split_mode() == 1 ||
        (kk_rt_split_mode() == KK_RT_SPLIT_RULE && !kk_rt_split_rule_for_all())) &&
       (raygens < 2 || bytes < KK_RT_SPLIT_MIN_BYTES))
      return false;
   return raygens && !kk_rt_plans_inline(pipeline);
}

/* What a launch of the ray generation shader can lead to, with everything that
 * those lead to; all of the pipeline for 0. */
static uint32_t
reach_of(const struct kk_rt_split *split, uint32_t raygen)
{
   if (!raygen)
      return ~0u;
   uint32_t reach = 0;
   for (uint32_t before = ~0u; before != reach;) {
      before = reach;
      for (uint32_t i = 0; i < split->stage_count; i++) {
         const struct split_stage *st = &split->stages[i];
         const uint32_t by = st->stage == MESA_SHADER_CLOSEST_HIT
                                ? KK_RT_REACHES_CHIT
                             : st->stage == MESA_SHADER_MISS
                                ? KK_RT_REACHES_TRACE
                             : st->stage == MESA_SHADER_CALLABLE
                                ? KK_RT_REACHES_CALLABLE
                                : 0u;
         if (st->stage == MESA_SHADER_RAYGEN ? st->known->id == raygen
                                             : (reach & by) != 0)
            reach |= st->known->reach;
      }
   }
   return reach;
}

static bool
is_in(const struct split_stage *st, uint32_t raygen, uint32_t reach)
{
   switch (st->stage) {
   case MESA_SHADER_RAYGEN:
      return !raygen || st->known->id == raygen;
   case MESA_SHADER_CLOSEST_HIT:
      return reach & KK_RT_REACHES_CHIT;
   case MESA_SHADER_ANY_HIT:
      return reach & KK_RT_REACHES_ANYHIT;
   case MESA_SHADER_CALLABLE:
      return reach & KK_RT_REACHES_CALLABLE;
   default: /* miss and intersection shaders */
      return reach & KK_RT_REACHES_TRACE;
   }
}

static int
cmp_ids(const void *a, const void *b)
{
   const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
   return x < y ? -1 : x > y;
}

/* By everything that the kernel is made of. The IDs of shaders come from their
 * code (take_shader_ids) and stand for it within a device. */
static bool
kernel_key(const struct kk_rt_split *split, uint32_t raygen,
           uint8_t key[BLAKE3_KEY_LEN])
{
   const uint32_t reach = reach_of(split, raygen);
   uint32_t *ids = malloc(sizeof(uint32_t) * MAX2(split->stage_count, 1u));
   if (!ids)
      return false;
   uint32_t count = 0;
   for (uint32_t i = 0; i < split->stage_count; i++) {
      if (is_in(&split->stages[i], raygen, reach))
         ids[count++] = split->stages[i].known->id;
   }
   qsort(ids, count, sizeof(*ids), cmp_ids);
   uint32_t distinct = 0;
   for (uint32_t i = 0; i < count; i++) {
      if (!distinct || ids[distinct - 1] != ids[i])
         ids[distinct++] = ids[i];
   }

   /* A shader may be in the pipeline before a group uses it, and
    * build_uber_shader leaves out what no group uses. */
   uint32_t uses = 0;
   for (uint32_t g = 0; g < split->group_count; g++) {
      const struct kk_rt_group *grp = &split->groups[g];
      const uint32_t members[] = {grp->general_or_chit, grp->anyhit, grp->isec};
      for (uint32_t m = 0; m < ARRAY_SIZE(members); m++) {
         if (members[m] != VK_SHADER_UNUSED_KHR &&
             is_in(&split->stages[members[m]], raygen, reach))
            uses |= BITFIELD_BIT(split->stages[members[m]].stage);
      }
   }

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   const uint32_t rest[] = {uses, raygen, split->max_recursion_depth, distinct,
                            split->layout ? split->layout->set_count : 0};
   _mesa_blake3_update(&ctx, rest, sizeof(rest));
   const VkPipelineCreateFlags2KHR flags =
      split->flags & (VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR |
                      VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR);
   _mesa_blake3_update(&ctx, &flags, sizeof(flags));
   _mesa_blake3_update(&ctx, ids, distinct * sizeof(*ids));
   for (uint32_t s = 0; split->layout && s < split->layout->set_count; s++) {
      const struct vk_descriptor_set_layout *set = split->layout->set_layouts[s];
      static const blake3_hash none = {0};
      _mesa_blake3_update(&ctx, set ? set->blake3 : none, sizeof(none));
   }
   _mesa_blake3_final(&ctx, key);
   free(ids);
   return true;
}

/* A pipeline of the shaders of one kernel, for kk_rt_build_uber_shader */
static mtl_compute_pipeline_state *
build_kernel(const struct kk_rt_split *split, uint32_t raygen,
             struct kk_rt_kernel_form *form)
{
   struct kk_device *dev = split->dev;
   const uint32_t reach = reach_of(split, raygen);
   struct kk_rt_pipeline part = {
      .group_count = split->group_count,
      .max_recursion_depth = split->max_recursion_depth,
      .pipeline_cookie = split->cookie,
      .only_raygen = raygen,
      .never_inline = !raygen,
   };
   mtl_compute_pipeline_state *pso = NULL;
   uint32_t *now = malloc(sizeof(uint32_t) * MAX2(split->stage_count, 1u));
   part.stages = calloc(MAX2(split->stage_count, 1u), sizeof(*part.stages));
   part.groups = malloc(sizeof(*part.groups) * MAX2(split->group_count, 1u));
   if (!now || !part.stages || !part.groups)
      goto out;

   for (uint32_t i = 0; i < split->stage_count; i++) {
      const struct split_stage *st = &split->stages[i];
      now[i] = VK_SHADER_UNUSED_KHR;
      if (!is_in(st, raygen, reach))
         continue;
      now[i] = part.stage_count;
      struct kk_rt_stage *dst = &part.stages[part.stage_count++];
      struct blob_reader reader;
      blob_reader_init(&reader, st->known->nir, st->known->nir_size);
      dst->nir = nir_deserialize(NULL, &kk_nir_options, &reader);
      dst->stage = st->stage;
      dst->shader_id = st->known->id;
      dst->known = st->known;
      dst->robustness = st->robustness;
      if (!dst->nir || reader.overrun)
         goto out;
   }
   for (uint32_t g = 0; g < split->group_count; g++) {
      struct kk_rt_group *grp = &part.groups[g];
      *grp = split->groups[g];
#define NOW(member)                                                            \
   if (grp->member != VK_SHADER_UNUSED_KHR)                                    \
      grp->member = now[grp->member];
      NOW(general_or_chit)
      NOW(anyhit)
      NOW(isec)
#undef NOW
   }

   /* How deep callable shaders go, only the program knows and says for the whole
    * pipeline. */
   if (raygen && !(reach & KK_RT_REACHES_CALLABLE)) {
      if (kk_rt_measure_stacks(&part) != VK_SUCCESS)
         goto out;
      if (part.default_stack_size <=
          KK_RT_MAX_STACK_STRIDE - KK_RT_WORKER_HEADER_SIZE)
         part.own_stack_size = part.default_stack_size;
   }

   nir_shader *uber = NULL;
   if (kk_rt_build_uber_shader(dev, &part, split->layout, split->flags,
                               &uber) == VK_SUCCESS)
      (void)kk_compile_nir_compute_pso(dev, uber, true, !raygen, &pso);

out:
   for (uint32_t i = 0; part.stages && i < part.stage_count; i++)
      ralloc_free(part.stages[i].nir);
   free(part.stages);
   free(part.groups);
   free(now);
   *form = (struct kk_rt_kernel_form){part.inline_calls, part.own_stack_size};
   return pso;
}

/* The kernel of the ray generation shader, or of all for 0. Makes it, or waits
 * for whoever is at it. */
mtl_compute_pipeline_state *
kk_rt_get_kernel(struct kk_rt_split *split, uint32_t raygen,
                 struct kk_rt_kernel_form *form_out)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   uint8_t key[BLAKE3_KEY_LEN];
   if (!kernel_key(split, raygen, key))
      return NULL;

   mtx_lock(&k->lock);
   struct hash_entry *e = _mesa_hash_table_search(k->by_key, key);
   struct kk_rt_kernel *kernel = e ? e->data : calloc(1, sizeof(*kernel));
   if (!kernel) {
      mtx_unlock(&k->lock);
      return NULL;
   }
   /* The one of all shaders is needed: it is tried again. */
   bool made = false;
   const bool again =
      e && !raygen && kernel->state == KERNEL_DONE && !kernel->pso;
   if (!e || again) {
      if (!e) {
         memcpy(kernel->key, key, sizeof(key));
         _mesa_hash_table_insert(k->by_key, kernel->key, kernel);
      }
      kernel->state = KERNEL_BUILDING;
      made = true;
      k->made++;
      mtx_unlock(&k->lock);

      struct kk_rt_kernel_form form;
      mtl_compute_pipeline_state *pso = build_kernel(split, raygen, &form);
      if (!pso)
         mesa_loge("kk: no kernel for ray generation shader %08x", raygen);

      mtx_lock(&k->lock);
      kernel->pso = pso;
      kernel->form = form;
      kernel->state = KERNEL_DONE;
      cnd_broadcast(&k->built);
   } else {
      k->reused++;
      while (kernel->state != KERNEL_DONE)
         cnd_wait(&k->built, &k->lock);
   }
   mtl_compute_pipeline_state *pso = kernel->pso;
   if (form_out)
      *form_out = kernel->form;
   if (!raygen)
      split->whole = pso;
   mtx_unlock(&k->lock);
#if KK_REMOTE
   /* So that the helper hears of it now, and not with the next submission */
   if (pso && made)
      kosm_device_publish(split->dev->mtl_handle);
#endif
   return pso;
}

/* How far Metal's compiler is. Without word from the helper the tests take each
 * kernel for built, and work that names it waits. */
enum kernel_word
kk_rt_word_of(const struct kk_rt_split *split, mtl_compute_pipeline_state *pso)
{
   if (!pso)
      return WORD_NONE;
#if KK_REMOTE
   if (kosm_device_tells_ready(split->dev->mtl_handle)) {
      switch (kosm_compute_pipeline_state(pso)) {
      case KOSM_PIPELINE_BUILDING: return WORD_NONE;
      case KOSM_PIPELINE_REFUSED: return WORD_REFUSED;
      case KOSM_PIPELINE_BUILT: break;
      }
   }
#endif
   return WORD_READY;
}

bool
kk_rt_is_ready(const struct kk_rt_split *split, mtl_compute_pipeline_state *pso)
{
   return kk_rt_word_of(split, pso) == WORD_READY;
}

struct ahead {
   struct kk_rt_split *split;
   uint32_t raygen; /* or 0 for the kernel of all */
};

/* Makes a kernel, and puts it among the tries. */
static void
build_try(struct kk_rt_split *split, uint32_t raygen)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   struct kk_rt_kernel_form form = {0};
   mtl_compute_pipeline_state *pso = kk_rt_get_kernel(split, raygen, &form);
   mtx_lock(&k->lock);
   for (uint32_t i = 0; raygen && i < split->try_count; i++) {
      if (split->tries[i].id == raygen) {
         split->tries[i].pso = pso;
         split->tries[i].form = form;
      }
   }
   mtx_unlock(&k->lock);
}

static void
build_ahead(void *job, void *gdata, int thread_index)
{
   const struct ahead *ahead = job;
   struct kk_rt_kernels *k = ahead->split->dev->rt.kernels;
   mtx_lock(&k->lock);
   const bool closing = k->closing;
   mtx_unlock(&k->lock);
   if (!closing)
      build_try(ahead->split, ahead->raygen);
}

static void
end_ahead(void *job, void *gdata, int thread_index)
{
   struct ahead *ahead = job;
   kk_rt_split_unref(ahead->split);
   free(ahead);
}

void
kk_rt_queue_ahead(struct kk_rt_split *split, uint32_t raygen)
{
   struct ahead *ahead = malloc(sizeof(*ahead));
   if (!ahead)
      return;
   *ahead = (struct ahead){split, raygen};
   p_atomic_inc(&split->refs);
   util_queue_add_job(&split->dev->rt.kernels->queue, ahead, NULL, build_ahead,
                      end_ahead, 0);
}

/* Takes shaders that the program has launched into the tries. Returns how many
 * are new: the last ones there, whose IDs stay. Under the lock. */
uint32_t
kk_rt_add_launched(struct kk_rt_split *split)
{
   const struct kk_rt_kernels *k = split->dev->rt.kernels;
   if (split->launched_known == k->launched->entries)
      return 0;
   split->launched_known = k->launched->entries;
   uint32_t count = 0;
   for (uint32_t i = 0;
        i < split->stage_count && split->try_count < split->try_most; i++) {
      const uint32_t id = split->stages[i].known->id;
      if (split->stages[i].stage != MESA_SHADER_RAYGEN ||
          !_mesa_set_search(k->launched, (void *)(uintptr_t)id))
         continue;
      bool there = false;
      for (uint32_t t = 0; t < split->try_count; t++)
         there |= split->tries[t].id == id;
      if (there)
         continue;
      split->tries[split->try_count++] = (struct split_try){.id = id};
      count++;
   }
   return count;
}

/* Says once for a pipeline why a launch takes the kernel of all shaders before
 * that was ready: this is what a program may stand still for. */
static void
say_whole(struct kk_rt_split *split, const char *why)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   mtx_lock(&k->lock);
   const bool said = split->whole_said;
   split->whole_said = true;
   mtx_unlock(&k->lock);
   if (!said)
      mesa_logw("kk: ray tracing pipeline %u of %u stages has to wait for its "
                "kernel of all shaders: %s",
                split->cookie, split->stage_count, why);
}

/* Has the kernel of all shaders made in the background, once */
static void
start_whole(struct kk_rt_split *split)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   if (kk_rt_split_mode() != 1)
      return;
   mtx_lock(&k->lock);
   const bool started = split->whole_started;
   split->whole_started = true;
   mtx_unlock(&k->lock);
   if (!started)
      kk_rt_queue_ahead(split, 0);
}

VkResult
kk_rt_split_create(struct kk_device *dev, const struct kk_rt_pipeline *pipeline,
                   struct vk_pipeline_layout *layout,
                   VkPipelineCreateFlags2KHR flags,
                   struct kk_rt_split **split_out)
{
   struct kk_rt_kernels *k = dev->rt.kernels;
   struct kk_rt_split *split = calloc(1, sizeof(*split));
   if (!split)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   *split = (struct kk_rt_split){
      .refs = 1,
      .dev = dev,
      .layout = layout ? vk_pipeline_layout_ref(layout) : NULL,
      .flags = flags,
      .max_recursion_depth = pipeline->max_recursion_depth,
      .cookie = pipeline->pipeline_cookie,
      .stage_count = pipeline->stage_count,
      .group_count = pipeline->group_count,
      .stages = calloc(MAX2(pipeline->stage_count, 1u), sizeof(*split->stages)),
      .groups = calloc(MAX2(pipeline->group_count, 1u), sizeof(*split->groups)),
   };
   /* The driver takes from the tries itself with the rule: all may be there. */
   split->try_most = KK_RT_TRIES;
   if (kk_rt_split_mode() == KK_RT_SPLIT_RULE) {
      split->try_most = 0;
      for (uint32_t i = 0; i < pipeline->stage_count; i++)
         split->try_most += pipeline->stages[i].stage == MESA_SHADER_RAYGEN;
   }
   split->tries = calloc(MAX2(split->try_most, 1u), sizeof(*split->tries));
   if (!split->stages || !split->groups || !split->tries) {
      kk_rt_split_unref(split);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      split->stages[i] = (struct split_stage){
         pipeline->stages[i].known, pipeline->stages[i].stage,
         pipeline->stages[i].robustness};
   }
   memcpy(split->groups, pipeline->groups,
          pipeline->group_count * sizeof(*split->groups));

   const bool all_now = kk_rt_split_mode() == 2;
   mtx_lock(&k->lock);
   k->cookies[split->cookie % KK_RT_WRONG_SLOTS] = split->cookie;
   for (uint32_t i = 0; all_now && i < split->stage_count; i++) {
      if (split->stages[i].stage == MESA_SHADER_RAYGEN)
         _mesa_set_add(k->launched,
                       (void *)(uintptr_t)split->stages[i].known->id);
   }
   const uint32_t count = kk_rt_add_launched(split);
   mtx_unlock(&k->lock);
   for (uint32_t i = 0; i < count; i++) {
      if (all_now)
         build_try(split, split->tries[i].id);
      else
         kk_rt_queue_ahead(split, split->tries[i].id);
   }
   if (all_now)
      build_try(split, 0);
   else if (debug_get_option_rt_whole_early())
      start_whole(split);
   *split_out = split;
   return VK_SUCCESS;
}

void
kk_rt_split_unref(struct kk_rt_split *split)
{
   if (!split || p_atomic_dec_return(&split->refs))
      return;
   if (split->layout)
      vk_pipeline_layout_unref(&split->dev->vk, split->layout);
   free(split->stages);
   free(split->groups);
   free(split->tries);
   free(split);
}

/* The kernel of all shaders if it is ready */
mtl_compute_pipeline_state *
kk_rt_ready_whole(struct kk_rt_split *split)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   mtx_lock(&k->lock);
   mtl_compute_pipeline_state *whole = split->whole;
   mtx_unlock(&k->lock);
   return kk_rt_is_ready(split, whole) ? whole : NULL;
}

bool
kk_rt_split_kernels(struct kk_rt_split *split, bool may_cut,
                    struct kk_rt_kernel_set *set)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   *set = (struct kk_rt_kernel_set){.seen_addr = k->seen->gpu};
   uint32_t n = 0;
   if (k->wrong)
      set->wrong_addr = k->wrong->gpu + split->cookie % KK_RT_WRONG_SLOTS *
                                           2u * sizeof(uint32_t);
   mtx_lock(&k->lock);
   const uint32_t count = kk_rt_add_launched(split), first = split->try_count - count;
   for (uint32_t i = 0; i < split->try_count && n < KK_RT_TRIES; i++) {
      if (!kk_rt_may_offer(split, &split->tries[i]))
         continue;
      set->tries[n] = split->tries[i].id;
      set->forms[n] = split->tries[i].form;
      set->kernels[n++] = split->tries[i].pso;
   }
   mtx_unlock(&k->lock);
   /* The small ones first: they are what this launch may wait for. */
   for (uint32_t i = 0; i < count; i++)
      kk_rt_queue_ahead(split, split->tries[first + i].id);
   start_whole(split);

   set->whole = kk_rt_ready_whole(split);
   if (!set->whole && !may_cut) {
      say_whole(split, "commands that may be pending twice are not cut");
      set->whole = kk_rt_get_kernel(split, 0, NULL);
   }
   return set->whole || may_cut;
}

struct kk_rt_cut *
kk_rt_cut_add(struct kk_cmd_buffer *cmd, struct kk_rt_split *split,
              uint32_t *found, uint32_t *expected,
              mtl_compute_pipeline_state *idle)
{
   struct kk_rt_cut *cut = util_dynarray_grow(&cmd->rt_cuts, struct kk_rt_cut, 1);
   if (!cut)
      return NULL;
   *cut = (struct kk_rt_cut){
      .before = kk_cmd_buffer_cut(cmd), .split = split, .found = found,
      .idle = idle, .expected = expected,
      .launch = kk_rt_tables_last_launch(cmd)};
   if (!cut->before) {
      (void)util_dynarray_pop(&cmd->rt_cuts, struct kk_rt_cut);
      return NULL;
   }
   p_atomic_inc(&split->refs);
   return cut;
}

static bool
is_lost(struct kk_device *dev)
{
   return vk_device_is_lost_no_report(&dev->vk) ||
          mtl_device_is_lost(dev->mtl_handle);
}

/* What the step has found, or 0 when it is not to be waited for. Ends early
 * when the kernel of all shaders is ready. */
static uint32_t
wait_for_answer(struct kk_device *dev, mtl_command_queue *queue,
                const struct kk_rt_cut *cut, const char **why)
{
   *why = "the step before the launch did not run";
#if KK_REMOTE
   /* The thread that would end the wait on the GPU may be this one. */
   if (kosm_queue_is_open(queue)) {
      *why = "the queue waits for a signal that nobody has submitted";
      return p_atomic_read(cut->found);
   }
   const uint64_t commit = kosm_queue_last_commit(queue);
#endif
   const int64_t start = os_time_get_nano();
   for (;;) {
#if KK_REMOTE
      const bool over = kosm_queue_has_completed(queue, commit);
#else
      const bool over = false;
#endif
      const uint32_t id = p_atomic_read(cut->found);
      if (id || over || is_lost(dev) || kk_rt_ready_whole(cut->split))
         return id;
      if (os_time_get_nano() - start > KK_RT_ANSWER_NS) {
         mesa_logw("kk: a ray tracing launch did not come to its turn");
         *why = "the GPU did not come to the launch for too long";
         return 0;
      }
      os_time_sleep(100);
   }
}

/* The shader's own kernel, which Metal may still be at, when that is done. The
 * one of all shaders if that is ready before, or NULL when it is refused. Metal
 * may refuse it, and nothing would run. When that takes too long to tell, the
 * helper gets it as it is, and the commands wait for it there. */
mtl_compute_pipeline_state *
kk_rt_wait_for_kernel(struct kk_rt_split *split, uint32_t id,
                mtl_compute_pipeline_state *pso, const char **why)
{
   struct kk_device *dev = split->dev;
   const int64_t start = os_time_get_nano();
   mtl_compute_pipeline_state *whole = NULL;
   while (pso && kk_rt_word_of(split, pso) == WORD_NONE && !is_lost(dev) &&
          !(whole = kk_rt_ready_whole(split)) &&
          os_time_get_nano() - start < KK_RT_ANSWER_NS)
      os_time_sleep(100);
   const enum kernel_word word = kk_rt_word_of(split, pso);
   if (whole || word == WORD_REFUSED) {
      *why = "Metal refused the shader's own";
      return whole;
   }
   if (pso && word == WORD_NONE && !is_lost(dev)) {
      mesa_logw("kk: Metal's compiler has been at the kernel of ray "
                "generation shader %08x for %u s; should it refuse it, a "
                "launch is left out",
                id, (uint32_t)(KK_RT_ANSWER_NS / 1000000000ll));
   }
   return pso;
}

bool
kk_rt_has_raygen(const struct kk_rt_split *split, uint32_t id)
{
   for (uint32_t i = 0; i < split->stage_count; i++) {
      if (split->stages[i].stage == MESA_SHADER_RAYGEN &&
          split->stages[i].known->id == id)
         return true;
   }
   return false;
}

bool
kk_rt_cut_close(struct kk_device *dev, mtl_command_queue *queue,
                struct kk_rt_cut *cut)
{
   struct kk_rt_split *split = cut->split;
   const char *why;
   const uint32_t id = wait_for_answer(dev, queue, cut, &why);
   mtl_compute_pipeline_state *pso = kk_rt_ready_whole(split);
   if (id == ~0u) {
      pso = cut->idle; /* all commands are empty */
   } else if (id && !pso) {
      const bool ours = kk_rt_has_raygen(split, id);
      why = ours ? "the driver could not make the shader's own"
                 : "the record names a shader of another pipeline";
      if (ours)
         pso = kk_rt_get_kernel(split, id, NULL);
      pso = kk_rt_wait_for_kernel(split, id, pso, &why);
      cut->placed = id;
   }
   if (is_lost(dev))
      return false;
   if (!pso) {
      say_whole(split, why);
      pso = kk_rt_get_kernel(split, 0, NULL);
   }
   if (!pso)
      return false;
#if KK_REMOTE
   kosm_compute_put_pipeline(cut->place, pso);
#endif
   return true;
}

void
kk_rt_cuts_forget(struct kk_cmd_buffer *cmd, bool finish)
{
   util_dynarray_foreach(&cmd->rt_cuts, struct kk_rt_cut, cut) {
#if KK_REMOTE
      kosm_cmdbuf_release_stream(cut->before);
#endif
      kk_cmd_pool_return_cmd_buf(kk_cmd_buffer_pool(cmd), cut->before);
      kk_rt_split_unref(cut->split);
   }
   util_dynarray_clear(&cmd->rt_cuts);
   if (finish)
      util_dynarray_fini(&cmd->rt_cuts);
}

void
kk_rt_split_heed(struct kk_device *dev)
{
   struct kk_rt_kernels *k = dev->rt.kernels;
   if (likely(!k))
      return;
   uint32_t *seen = k->seen->cpu;
   mtx_lock(&k->lock);
   for (uint32_t i = 0; i < KK_RT_SEEN_IDS; i++) {
      const uint32_t id = p_atomic_read(&seen[i]);
      if (id == k->heeded[i])
         continue;
      k->heeded[i] = id;
      _mesa_set_add(k->launched, (void *)(uintptr_t)id);
   }
   kk_rt_heed_mistakes(k);
   mtx_unlock(&k->lock);
}
