/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "kk_rt_split.h"

#include "kk_bo.h"
#include "kk_cmd_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_device.h"
#include "kk_rt_pipeline.h"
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
/* KK_KOSM_RT_PARTS: a launch whose shader has no kernel of its own yet runs in
 * parts (enum kk_rt_part) until that is ready. 0 for never, 1 where the helper
 * says when kernels are ready. For tests, 2: for all split pipelines, and the
 * shaders' own kernels are never made. */
DEBUG_GET_ONCE_NUM_OPTION(rt_parts, "KK_KOSM_RT_PARTS", 0)

/* Closest-hit shaders for one kernel, by the size of their NIR: this much gives
 * some 25,000 instructions, two to three seconds of Metal's compiler. */
#define KK_RT_HITS_BYTES (256u << 10)
/* How many such kernels a pipeline may need. With more it does without. */
#define KK_RT_HITS 16u
/* A shader's own kernel is not made any more when nobody launched it in parts
 * for this long: the program has gone on to another pipeline. */
#define KK_RT_STALE_NS (3ll * 1000000000ll)
/* An end for launches that have none: so often the recorded rounds are run */
#define KK_RT_MAX_PASSES 4096u

/* No launch waits longer than this for its turn on the GPU, nor for its own
 * kernel before that is handed over unfinished. Work before it may itself wait
 * for a compiler. */
#ifndef KK_RT_ANSWER_NS
#define KK_RT_ANSWER_NS (60ll * 1000000000ll)
#endif

int
kk_rt_split_mode(void)
{
   return (int)debug_get_option_rt_split();
}

enum kernel_state {
   KERNEL_NEW,
   KERNEL_BUILDING,
   KERNEL_DONE, /* pso is NULL when it failed */
};

struct kk_rt_kernel {
   uint8_t key[BLAKE3_KEY_LEN];
   enum kernel_state state;
   mtl_compute_pipeline_state *pso;
};

/* Kernels live as long as the device: a program that grows its pipeline makes
 * a new one and may destroy the old one first. */
struct kk_rt_kernels {
   mtx_t lock;
   cnd_t built;
   struct hash_table *by_key;
   struct set *launched; /* ray generation shaders, by their IDs */
   struct kk_bo *seen;   /* KK_RT_SEEN_IDS words, and what was taken from them */
   uint32_t heeded[KK_RT_SEEN_IDS];
   struct util_queue queue;
   /* In parts: the kernels nobody waits for, and those of closest-hit shaders,
    * struct kk_rt_split * with hits_only */
   bool parts;
   struct util_queue slow;
   struct util_dynarray hits;
   bool closing; /* the device goes: what waits in the queue is not made */
   uint32_t made, reused;
};

struct split_stage {
   struct kk_rt_known_shader *known;
   mesa_shader_stage stage;
   struct vk_pipeline_robustness_state robustness;
};

struct kk_rt_split {
   uint32_t refs;
   struct kk_device *dev;
   struct vk_pipeline_layout *layout;
   VkPipelineCreateFlags2KHR flags;
   uint32_t max_recursion_depth, cookie;
   uint32_t stage_count, group_count;
   struct split_stage *stages;
   struct kk_rt_group *groups;
   /* Under the lock of kk_rt_kernels: launched shaders of this pipeline, and
    * their kernels when they are made */
   uint32_t launched_known, try_count;
   uint32_t tries[KK_RT_TRIES];
   mtl_compute_pipeline_state *kernels[KK_RT_TRIES];
   mtl_compute_pipeline_state *whole;
   bool whole_started, whole_said;
   /* Nothing but closest-hit shaders, and `whole` is their one kernel. Many
    * pipelines share it. */
   bool hits_only;
   /* A kernel of parts could not be made. */
   bool bad;
   /* In parts, hit_count is 0 without: the kernels of all its closest-hit
    * shaders, what those read of a hit, and for each of the tries its head,
    * and since when and how often it ran so */
   uint32_t hit_count, hits_read;
   struct kk_rt_split *hits[KK_RT_HITS];
   struct split_try {
      mtl_compute_pipeline_state *head;
      bool head_started, own_started, own_said;
      uint32_t launches;
      int64_t first, last;
   } in_parts[KK_RT_TRIES];
};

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
   if (!k->by_key || !k->launched || !k->seen ||
       !util_queue_init(&k->queue, "kk_rt", 1024, KK_RT_SPLIT_THREADS,
                        UTIL_QUEUE_INIT_RESIZE_IF_FULL, NULL)) {
      _mesa_hash_table_destroy(k->by_key, NULL);
      _mesa_set_destroy(k->launched, NULL);
      if (k->seen)
         kk_destroy_bo(dev, k->seen);
      free(k);
      return;
   }
   memset(k->seen->cpu, 0, KK_RT_SEEN_IDS * sizeof(uint32_t));
   mtx_init(&k->lock, mtx_plain);
   cnd_init(&k->built);
   k->hits = UTIL_DYNARRAY_INIT;
#if KK_REMOTE
   k->parts = debug_get_option_rt_parts() > 1 ||
              (debug_get_option_rt_parts() == 1 &&
               kosm_device_tells_ready(dev->mtl_handle));
#endif
   if (k->parts && !util_queue_init(&k->slow, "kk_rt_slow", 64, 2,
                                    UTIL_QUEUE_INIT_RESIZE_IF_FULL, NULL))
      k->parts = false;
   dev->rt.kernels = k;
}

void
kk_rt_split_finish(struct kk_device *dev)
{
   struct kk_rt_kernels *k = dev->rt.kernels;
   if (!k)
      return;
   /* Jobs that a queue still has when it is destroyed are not cleaned up. */
   mtx_lock(&k->lock);
   k->closing = true;
   mtx_unlock(&k->lock);
   util_queue_finish(&k->queue);
   util_queue_destroy(&k->queue);
   if (k->parts) {
      util_queue_finish(&k->slow);
      util_queue_destroy(&k->slow);
   }
   util_dynarray_foreach(&k->hits, struct kk_rt_split *, hits)
      kk_rt_split_unref(*hits);
   util_dynarray_fini(&k->hits);
   hash_table_foreach(k->by_key, e) {
      struct kk_rt_kernel *kernel = e->data;
      if (kernel->pso)
         mtl_release(kernel->pso);
      free(kernel);
   }
   _mesa_hash_table_destroy(k->by_key, NULL);
   _mesa_set_destroy(k->launched, NULL);
   kk_destroy_bo(dev, k->seen);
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
   if (kk_rt_split_mode() < 2 &&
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
reaches(const struct split_stage *st, uint32_t raygen, uint32_t reach)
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

/* Whether the kernel has the stage */
static bool
is_in(const struct split_stage *st, uint32_t raygen, enum kk_rt_part part,
      uint32_t reach)
{
   return reaches(st, raygen, reach) &&
          !(part == KK_RT_PART_HEAD && st->stage == MESA_SHADER_CLOSEST_HIT);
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
           enum kk_rt_part part, uint8_t key[BLAKE3_KEY_LEN])
{
   const uint32_t reach = reach_of(split, raygen);
   uint32_t *ids = malloc(sizeof(uint32_t) * MAX2(split->stage_count, 1u));
   if (!ids)
      return false;
   uint32_t count = 0;
   for (uint32_t i = 0; i < split->stage_count; i++) {
      if (is_in(&split->stages[i], raygen, part, reach))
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
             is_in(&split->stages[members[m]], raygen, part, reach))
            uses |= BITFIELD_BIT(split->stages[members[m]].stage);
      }
   }

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   const uint32_t rest[] = {uses, raygen, split->max_recursion_depth, distinct,
                            split->layout ? split->layout->set_count : 0,
                            part,
                            part == KK_RT_PART_HEAD ? split->hits_read : 0};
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
             enum kk_rt_part kind, bool later)
{
   struct kk_device *dev = split->dev;
   const uint32_t reach = reach_of(split, raygen);
   struct kk_rt_pipeline part = {
      .group_count = split->group_count,
      .max_recursion_depth = split->max_recursion_depth,
      .pipeline_cookie = split->cookie,
      .only_raygen = raygen,
      .never_inline = true,
      .part = kind,
      .hits_read = kind == KK_RT_PART_HEAD ? split->hits_read : 0,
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
      if (!is_in(st, raygen, kind, reach))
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

   nir_shader *uber = NULL;
   if (kk_rt_build_uber_shader(dev, &part, split->layout, split->flags,
                               &uber) == VK_SUCCESS)
      (void)kk_compile_nir_compute_pso(dev, uber, true, later, &pso);

out:
   for (uint32_t i = 0; part.stages && i < part.stage_count; i++)
      ralloc_free(part.stages[i].nir);
   free(part.stages);
   free(part.groups);
   free(now);
   return pso;
}

/* The kernel of the ray generation shader, or of all for 0, or a part. Makes it,
 * or waits for whoever is at it. later: nobody waits for it soon. */
static mtl_compute_pipeline_state *
get_kernel(struct kk_rt_split *split, uint32_t raygen, enum kk_rt_part part,
           bool later)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   uint8_t key[BLAKE3_KEY_LEN];
   if (!kernel_key(split, raygen, part, key))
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
      e && !raygen && !part && kernel->state == KERNEL_DONE && !kernel->pso;
   if (!e || again) {
      if (!e) {
         memcpy(kernel->key, key, sizeof(key));
         _mesa_hash_table_insert(k->by_key, kernel->key, kernel);
      }
      kernel->state = KERNEL_BUILDING;
      made = true;
      k->made++;
      mtx_unlock(&k->lock);

      mtl_compute_pipeline_state *pso = build_kernel(split, raygen, part, later);
      if (!pso)
         mesa_loge("kk: no kernel for ray generation shader %08x%s", raygen,
                   part ? ", in parts" : "");

      mtx_lock(&k->lock);
      kernel->pso = pso;
      kernel->state = KERNEL_DONE;
      cnd_broadcast(&k->built);
   } else {
      k->reused++;
      while (kernel->state != KERNEL_DONE)
         cnd_wait(&k->built, &k->lock);
   }
   mtl_compute_pipeline_state *pso = kernel->pso;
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
enum kernel_word { WORD_NONE, WORD_READY, WORD_REFUSED };
static enum kernel_word
word_of(const struct kk_rt_split *split, mtl_compute_pipeline_state *pso)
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

static bool
is_ready(const struct kk_rt_split *split, mtl_compute_pipeline_state *pso)
{
   return word_of(split, pso) == WORD_READY;
}

struct ahead {
   struct kk_rt_split *split;
   uint32_t raygen;
   enum kk_rt_part part;
   bool later;
};

/* Makes a kernel, and puts it among the tries. */
static void
build_try(struct kk_rt_split *split, uint32_t raygen, enum kk_rt_part part,
          bool later)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   mtl_compute_pipeline_state *pso = get_kernel(split, raygen, part, later);
   mtx_lock(&k->lock);
   split->bad |= part && !pso;
   for (uint32_t i = 0; raygen && i < split->try_count; i++) {
      if (split->tries[i] != raygen)
         continue;
      if (part == KK_RT_PART_HEAD)
         split->in_parts[i].head = pso;
      else
         split->kernels[i] = pso;
   }
   mtx_unlock(&k->lock);
}

/* Whether the program still launches the shader in parts, from this pipeline */
static bool
still_wanted(struct kk_rt_split *split, uint32_t raygen)
{
   for (uint32_t i = 0; i < split->try_count; i++) {
      struct split_try *t = &split->in_parts[i];
      if (split->tries[i] != raygen)
         continue;
      if (os_time_get_nano() - t->last < KK_RT_STALE_NS)
         return true;
      t->own_started = false;
      return false;
   }
   return true;
}

static void
build_ahead(void *job, void *gdata, int thread_index)
{
   const struct ahead *ahead = job;
   struct kk_rt_kernels *k = ahead->split->dev->rt.kernels;
   mtx_lock(&k->lock);
   const bool wanted = !k->closing && (!ahead->later || !ahead->raygen ||
                                       still_wanted(ahead->split, ahead->raygen));
   mtx_unlock(&k->lock);
   if (wanted)
      build_try(ahead->split, ahead->raygen, ahead->part, ahead->later);
}

static void
end_ahead(void *job, void *gdata, int thread_index)
{
   struct ahead *ahead = job;
   kk_rt_split_unref(ahead->split);
   free(ahead);
}

/* A shader's own kernel for later goes into the slow queue: those that somebody
 * waits for shall find a thread. */
static void
queue_ahead(struct kk_rt_split *split, uint32_t raygen, enum kk_rt_part part,
            bool later)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   struct ahead *ahead = malloc(sizeof(*ahead));
   if (!ahead)
      return;
   *ahead = (struct ahead){split, raygen, part, later};
   p_atomic_inc(&split->refs);
   util_queue_add_job(k->parts && later && raygen ? &k->slow : &k->queue, ahead,
                      NULL, build_ahead, end_ahead, 0);
}

/* Takes shaders that the program has launched into the tries. Returns how many
 * are new and writes them to added. Under the lock. */
static uint32_t
add_launched(struct kk_rt_split *split, uint32_t added[KK_RT_TRIES])
{
   const struct kk_rt_kernels *k = split->dev->rt.kernels;
   if (split->launched_known == k->launched->entries)
      return 0;
   split->launched_known = k->launched->entries;
   uint32_t count = 0;
   for (uint32_t i = 0;
        i < split->stage_count && split->try_count < KK_RT_TRIES; i++) {
      const uint32_t id = split->stages[i].known->id;
      if (split->stages[i].stage != MESA_SHADER_RAYGEN ||
          !_mesa_set_search(k->launched, (void *)(uintptr_t)id))
         continue;
      bool there = false;
      for (uint32_t t = 0; t < split->try_count; t++)
         there |= split->tries[t] == id;
      if (there)
         continue;
      split->tries[split->try_count++] = id;
      added[count++] = id;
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
      queue_ahead(split, 0, KK_RT_PART_NONE, true);
}

static bool
same_layout(const struct vk_pipeline_layout *a, const struct vk_pipeline_layout *b)
{
   if (!a || !b || a->set_count != b->set_count)
      return a == b;
   for (uint32_t s = 0; s < a->set_count; s++) {
      const struct vk_descriptor_set_layout *x = a->set_layouts[s];
      const struct vk_descriptor_set_layout *y = b->set_layouts[s];
      if (!x != !y || (x && memcmp(x->blake3, y->blake3, sizeof(x->blake3))))
         return false;
   }
   return true;
}

/* A kernel of nothing but these closest-hit shaders */
static struct kk_rt_split *
create_hits(const struct kk_rt_split *split, const struct split_stage *stages,
            uint32_t count)
{
   struct kk_rt_split *hits = calloc(1, sizeof(*hits));
   if (!hits)
      return NULL;
   /* Flags and depth mean the traversal, which it does not have. */
   *hits = (struct kk_rt_split){
      .refs = 1,
      .dev = split->dev,
      .layout = split->layout ? vk_pipeline_layout_ref(split->layout) : NULL,
      .max_recursion_depth = 1,
      .cookie = split->cookie,
      .stage_count = count,
      .group_count = count,
      .stages = malloc(count * sizeof(*hits->stages)),
      .groups = calloc(count, sizeof(*hits->groups)),
      .hits_only = true,
   };
   if (!hits->stages || !hits->groups) {
      kk_rt_split_unref(hits);
      return NULL;
   }
   memcpy(hits->stages, stages, count * sizeof(*stages));
   for (uint32_t i = 0; i < count; i++) {
      hits->groups[i] = (struct kk_rt_group){
         .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
         .general_or_chit = i,
         .anyhit = VK_SHADER_UNUSED_KHR,
         .isec = VK_SHADER_UNUSED_KHR,
      };
   }
   return hits;
}

/* Finds the pipeline's kernels of closest-hit shaders, or makes a new one of
 * those that none has yet. old: takes those of other pipelines into account.
 * False when they get too many. Under the lock. */
static bool
cover_hits(struct kk_rt_split *split, const struct split_stage *chits,
           uint32_t count, size_t limit, bool old)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   struct split_stage *left = malloc(count * sizeof(*left));
   if (!left)
      return false;
   memcpy(left, chits, count * sizeof(*left));
   const unsigned before = k->hits.size;
   util_dynarray_foreach(&k->hits, struct kk_rt_split *, it) {
      struct kk_rt_split *hits = *it;
      if (!old || hits->bad || word_of(hits, hits->whole) == WORD_REFUSED ||
          !same_layout(hits->layout, split->layout))
         continue;
      uint32_t kept = 0;
      for (uint32_t i = 0; i < count; i++) {
         bool there = false;
         for (uint32_t h = 0; h < hits->stage_count && !there; h++)
            there = hits->stages[h].known == left[i].known;
         if (!there)
            left[kept++] = left[i];
      }
      if (kept == count)
         continue;
      count = kept;
      if (split->hit_count == KK_RT_HITS)
         goto fail;
      p_atomic_inc(&hits->refs);
      split->hits[split->hit_count++] = hits;
   }
   for (uint32_t from = 0, to; from < count; from = to) {
      size_t bytes = left[from].known->nir_size;
      for (to = from + 1;
           to < count && bytes + left[to].known->nir_size <= limit; to++)
         bytes += left[to].known->nir_size;
      struct kk_rt_split *hits = split->hit_count < KK_RT_HITS
                                    ? create_hits(split, &left[from], to - from)
                                    : NULL;
      if (!hits)
         goto fail;
      p_atomic_inc(&hits->refs);
      util_dynarray_append(&k->hits, hits);
      split->hits[split->hit_count++] = hits;
   }
   free(left);
   return true;

fail:
   free(left);
   /* Nobody has seen the new ones yet. */
   while (k->hits.size > before)
      kk_rt_split_unref(util_dynarray_pop(&k->hits, struct kk_rt_split *));
   while (split->hit_count)
      kk_rt_split_unref(split->hits[--split->hit_count]);
   return false;
}

static int
cmp_stages(const void *a, const void *b)
{
   const struct split_stage *x = a, *y = b;
   return (x->known->id > y->known->id) - (x->known->id < y->known->id);
}

/* Whether and how launches of this pipeline may run in parts. */
static void
plan_parts(struct kk_rt_split *split)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   struct split_stage *chits =
      k->parts ? malloc(MAX2(split->group_count, 1u) * sizeof(*chits)) : NULL;
   if (!chits)
      return;
   uint32_t count = 0, distinct = 0;
   for (uint32_t g = 0; g < split->group_count; g++) {
      const uint32_t i = split->groups[g].general_or_chit;
      if (i != VK_SHADER_UNUSED_KHR &&
          split->stages[i].stage == MESA_SHADER_CLOSEST_HIT)
         chits[count++] = split->stages[i];
   }
   qsort(chits, count, sizeof(*chits), cmp_stages);
   size_t bytes = 0;
   for (uint32_t i = 0; i < count; i++) {
      if (distinct && chits[distinct - 1].known == chits[i].known)
         continue;
      chits[distinct++] = chits[i];
      bytes += chits[i].known->nir_size;
      split->hits_read |= chits[i].known->reach & KK_RT_READS_HIT;
   }
   if (distinct &&
       (debug_get_option_rt_parts() > 1 || bytes > KK_RT_HITS_BYTES)) {
      /* Tests have a kernel for each. */
      const size_t most = debug_get_option_rt_parts() > 1 ? 1 : KK_RT_HITS_BYTES;
      mtx_lock(&k->lock);
      if (!cover_hits(split, chits, distinct, most, true))
         (void)cover_hits(split, chits, distinct,
                          MAX2(KK_RT_HITS_BYTES, bytes / (KK_RT_HITS / 3)),
                          false);
      mtx_unlock(&k->lock);
   }
   free(chits);
}

static struct split_try *
find_try(struct kk_rt_split *split, uint32_t raygen)
{
   for (uint32_t i = 0; i < split->try_count; i++) {
      if (split->tries[i] == raygen)
         return &split->in_parts[i];
   }
   return NULL;
}

/* Has what a launch of the shader needs made in the background, all of it once:
 * its parts, where they help, or its own kernel. */
static void
start_launched(struct kk_rt_split *split, uint32_t raygen)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   if (!split->hit_count ||
       !(reach_of(split, raygen) & KK_RT_REACHES_CHIT)) {
      queue_ahead(split, raygen, KK_RT_PART_NONE, false);
      return;
   }
   struct kk_rt_split *start[KK_RT_HITS];
   uint32_t count = 0;
   mtx_lock(&k->lock);
   struct split_try *t = find_try(split, raygen);
   const bool head = t && !t->head_started;
   if (t)
      t->head_started = true;
   for (uint32_t i = 0; i < split->hit_count; i++) {
      if (!split->hits[i]->whole_started)
         start[count++] = split->hits[i];
      split->hits[i]->whole_started = true;
   }
   mtx_unlock(&k->lock);
   if (head)
      queue_ahead(split, raygen, KK_RT_PART_HEAD, false);
   for (uint32_t i = 0; i < count; i++)
      queue_ahead(start[i], 0, KK_RT_PART_HITS, false);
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
   if (!split->stages || !split->groups) {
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

   plan_parts(split);

   const bool all_now = kk_rt_split_mode() == 2;
   uint32_t added[KK_RT_TRIES];
   mtx_lock(&k->lock);
   for (uint32_t i = 0; all_now && i < split->stage_count; i++) {
      if (split->stages[i].stage == MESA_SHADER_RAYGEN)
         _mesa_set_add(k->launched,
                       (void *)(uintptr_t)split->stages[i].known->id);
   }
   const uint32_t count = add_launched(split, added);
   mtx_unlock(&k->lock);
   for (uint32_t i = 0; i < count; i++) {
      if (all_now)
         build_try(split, added[i], KK_RT_PART_NONE, false);
      else
         start_launched(split, added[i]);
   }
   if (all_now) {
      build_try(split, 0, KK_RT_PART_NONE, true);
      for (uint32_t i = 0; split->hit_count && i < count; i++)
         build_try(split, added[i], KK_RT_PART_HEAD, false);
      for (uint32_t i = 0; i < split->hit_count; i++)
         build_try(split->hits[i], 0, KK_RT_PART_HITS, false);
   } else if (debug_get_option_rt_whole_early()) {
      start_whole(split);
   }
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
   for (uint32_t i = 0; i < split->hit_count; i++)
      kk_rt_split_unref(split->hits[i]);
   free(split->stages);
   free(split->groups);
   free(split);
}

/* The kernel of all shaders if it is ready */
static mtl_compute_pipeline_state *
ready_whole(struct kk_rt_split *split)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   mtx_lock(&k->lock);
   mtl_compute_pipeline_state *whole = split->whole;
   mtx_unlock(&k->lock);
   return is_ready(split, whole) ? whole : NULL;
}

bool
kk_rt_split_kernels(struct kk_rt_split *split, bool may_cut,
                    struct kk_rt_kernel_set *set)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   *set = (struct kk_rt_kernel_set){.seen_addr = k->seen->gpu};
   uint32_t added[KK_RT_TRIES], n = 0;
   mtx_lock(&k->lock);
   const uint32_t count = add_launched(split, added);
   for (uint32_t i = 0; i < split->try_count; i++) {
      if (!is_ready(split, split->kernels[i]))
         continue;
      set->tries[n] = split->tries[i];
      set->kernels[n++] = split->kernels[i];
   }
   mtx_unlock(&k->lock);
   /* The small ones first: they are what this launch may wait for. */
   for (uint32_t i = 0; i < count; i++)
      start_launched(split, added[i]);
   start_whole(split);

   set->whole = ready_whole(split);
   if (!set->whole && !may_cut) {
      say_whole(split, "commands that may be pending twice are not cut");
      set->whole = get_kernel(split, 0, KK_RT_PART_NONE, true);
   }
   return set->whole || may_cut;
}

static void
kk_rt_put_kernel(uint32_t *place, mtl_compute_pipeline_state *pso)
{
#if KK_REMOTE
   kosm_compute_put_pipeline(place, pso);
#endif
}

struct kk_rt_cut *
kk_rt_cut_add(struct kk_cmd_buffer *cmd, struct kk_rt_split *split,
              uint32_t *found, mtl_compute_pipeline_state *idle)
{
   struct kk_rt_cut *cut = util_dynarray_grow(&cmd->rt_cuts, struct kk_rt_cut, 1);
   if (!cut)
      return NULL;
   *cut = (struct kk_rt_cut){
      .before = kk_cmd_buffer_cut(cmd), .split = split, .found = found,
      .idle = idle};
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
      if (id || over || is_lost(dev) || ready_whole(cut->split))
         return id;
      if (os_time_get_nano() - start > KK_RT_ANSWER_NS) {
         mesa_logw("kk: a ray tracing launch did not come to its turn");
         *why = "the GPU did not come to the launch for too long";
         return 0;
      }
      os_time_sleep(100);
   }
}

/* Whether the kernels of a launch in parts are there. Under the lock. */
static bool
parts_ready(const struct kk_rt_split *split, const struct split_try *t)
{
   if (!is_ready(split, t->head))
      return false;
   for (uint32_t i = 0; i < split->hit_count; i++) {
      if (!is_ready(split, split->hits[i]->whole))
         return false;
   }
   return true;
}

/* Whether one of them cannot be had. Under the lock. */
static bool
parts_failed(const struct kk_rt_split *split, const struct split_try *t)
{
   bool failed = split->bad || word_of(split, t->head) == WORD_REFUSED;
   for (uint32_t i = 0; i < split->hit_count; i++)
      failed |= split->hits[i]->bad ||
                word_of(split, split->hits[i]->whole) == WORD_REFUSED;
   return failed;
}

/* Waits for the shader's parts, or for its own kernel, which is made in the
 * background and is better. True for the parts, which are in their places then.
 * False when its own is ready, or there are no parts to be had. */
static bool
wait_for_parts(struct kk_rt_split *split, const struct kk_rt_cut *cut,
               uint32_t raygen)
{
   struct kk_device *dev = split->dev;
   struct kk_rt_kernels *k = dev->rt.kernels;
   if (!cut->parts || !split->hit_count ||
       !(reach_of(split, raygen) & KK_RT_REACHES_CHIT))
      return false;

   uint32_t added[KK_RT_TRIES];
   mtx_lock(&k->lock);
   _mesa_set_add(k->launched, (void *)(uintptr_t)raygen);
   const uint32_t count = add_launched(split, added);
   mtx_unlock(&k->lock);
   for (uint32_t i = 0; i < count; i++)
      start_launched(split, added[i]);

   const int64_t start = os_time_get_nano();
   for (;; os_time_sleep(100)) {
      const int64_t now = os_time_get_nano();
      bool own = false, parts = false, failed = true;
      mtx_lock(&k->lock);
      struct split_try *t = find_try(split, raygen);
      if (t) {
         own = is_ready(split, split->kernels[t - split->in_parts]);
         parts = !own && parts_ready(split, t);
         failed = parts_failed(split, t) || now - start >= KK_RT_ANSWER_NS;
         t->last = now;
      }
      if (parts) {
         const uint32_t turn = cut->hit_count + 1u;
         for (uint32_t i = 0; i < cut->place_count; i++) {
            const uint32_t n = i % turn; /* the head, then the others */
            kk_rt_put_kernel(cut->places[i],
                             n ? split->hits[n - 1u]->whole : t->head);
         }
         if (!t->launches++) {
            t->first = now;
            mesa_logi("kk: ray generation shader %08x of ray tracing pipeline "
                      "%u of %u stages runs in parts, with %u hit kernels, "
                      "until its own kernel is ready",
                      raygen, split->cookie, split->stage_count,
                      split->hit_count);
         }
      }
      /* Without parts the caller makes it itself. */
      const bool start_own =
         parts && !t->own_started && debug_get_option_rt_parts() < 2;
      if (start_own)
         t->own_started = true;
      mtx_unlock(&k->lock);
      if (start_own)
         queue_ahead(split, raygen, KK_RT_PART_NONE, true);
      if (own || parts || failed || is_lost(dev) || ready_whole(split))
         return parts;
   }
}

/* Puts a shader's own kernel among the tries: later launches name it, and none
 * runs in parts any more once it is ready. Says so once. */
static void
keep_own(struct kk_rt_split *split, uint32_t raygen,
         mtl_compute_pipeline_state *pso)
{
   struct kk_rt_kernels *k = split->dev->rt.kernels;
   mtx_lock(&k->lock);
   for (uint32_t i = 0; pso && i < split->try_count; i++) {
      if (split->tries[i] == raygen)
         split->kernels[i] = pso;
   }
   struct split_try *t = find_try(split, raygen);
   if (t && t->launches && !t->own_said) {
      t->own_said = true;
      mesa_logi("kk: ray generation shader %08x of ray tracing pipeline %u of %u "
                "stages has its own kernel now, after %u launches in parts and "
                "%u ms",
                raygen, split->cookie, split->stage_count, t->launches,
                (uint32_t)((os_time_get_nano() - t->first) / 1000000));
   }
   mtx_unlock(&k->lock);
}

/* Whether the GPU is through with what was committed last. False when the
 * device is lost, or it takes a whole minute. */
static bool
wait_until_done(struct kk_device *dev, mtl_command_queue *queue)
{
#if KK_REMOTE
   const uint64_t commit = kosm_queue_last_commit(queue);
   const int64_t start = os_time_get_nano();
   while (!kosm_queue_has_completed(queue, commit)) {
      if (is_lost(dev))
         return false;
      if (os_time_get_nano() - start > KK_RT_ANSWER_NS) {
         mesa_logw("kk: a ray tracing launch in parts does not end");
         return false;
      }
      os_time_sleep(20);
   }
#endif
   return !is_lost(dev);
}

enum kk_rt_closed
kk_rt_cut_close(struct kk_device *dev, mtl_command_queue *queue,
                struct kk_rt_cut *cut)
{
   struct kk_rt_split *split = cut->split;
   const char *why;
   const uint32_t id = wait_for_answer(dev, queue, cut, &why);
   mtl_compute_pipeline_state *pso = ready_whole(split);
   if (id == ~0u) {
      pso = cut->idle; /* all commands are empty */
   } else if (id && !pso) {
      bool ours = false;
      for (uint32_t i = 0; i < split->stage_count && !ours; i++)
         ours = split->stages[i].stage == MESA_SHADER_RAYGEN &&
                split->stages[i].known->id == id;
      why = ours ? "the driver could not make the shader's own"
                 : "the record names a shader of another pipeline";
      if (ours && wait_for_parts(split, cut, id)) {
         /* The step is through, so the launch's size and tables are there. The
          * parts take it over, and here is nothing to run any more. */
         if (!wait_until_done(dev, queue))
            return KK_RT_CLOSED_LOST;
         *cut->again = *cut->params;
         cut->again->again = 1u;
         memset(cut->rounds, 0, (2u + KK_RT_ROUNDS) * sizeof(*cut->rounds));
         cut->rounds[0] = *cut->launch;
         *cut->launch = (VkDispatchIndirectCommand){0u, 1u, 1u};
         cut->passes = 0u;
         kk_rt_put_kernel(cut->place, cut->idle);
         return KK_RT_CLOSED_PARTS;
      }
      if (ours) {
         pso = get_kernel(split, id, KK_RT_PART_NONE, false);
         keep_own(split, id, pso);
      }
      /* Metal may refuse it, and nothing would run. When that takes too long to
       * tell, the helper gets it as it is, and the commands wait for it there. */
      const int64_t start = os_time_get_nano();
      mtl_compute_pipeline_state *whole = NULL;
      while (pso && word_of(split, pso) == WORD_NONE && !is_lost(dev) &&
             !(whole = ready_whole(split)) &&
             os_time_get_nano() - start < KK_RT_ANSWER_NS)
         os_time_sleep(100);
      const enum kernel_word word = word_of(split, pso);
      if (whole || word == WORD_REFUSED) {
         why = "Metal refused the shader's own";
         pso = whole;
      } else if (pso && word == WORD_NONE && !is_lost(dev)) {
         mesa_logw("kk: Metal's compiler has been at the kernel of ray "
                   "generation shader %08x for %u s; should it refuse it, a "
                   "launch is left out",
                   id, (uint32_t)(KK_RT_ANSWER_NS / 1000000000ll));
      }
   }
   if (is_lost(dev))
      return KK_RT_CLOSED_LOST;
   if (!pso) {
      say_whole(split, why);
      pso = get_kernel(split, 0, KK_RT_PART_NONE, true);
   }
   if (!pso)
      return KK_RT_CLOSED_LOST;
   kk_rt_put_kernel(cut->place, pso);
   return KK_RT_CLOSED;
}

enum kk_rt_closed
kk_rt_cut_next(struct kk_device *dev, mtl_command_queue *queue,
               struct kk_rt_cut *cut)
{
   if (!wait_until_done(dev, queue))
      return KK_RT_CLOSED_LOST;
   VkDispatchIndirectCommand *rounds = cut->rounds + 1;
   const VkDispatchIndirectCommand next = rounds[KK_RT_ROUNDS];
   memset(cut->rounds, 0, (2u + KK_RT_ROUNDS) * sizeof(*cut->rounds));
   if (!next.x)
      return KK_RT_CLOSED;
   if (++cut->passes >= KK_RT_MAX_PASSES) {
      mesa_loge("kk: a ray tracing launch in parts was cut off after %u rounds",
                cut->passes * KK_RT_ROUNDS);
      return KK_RT_CLOSED;
   }
   rounds[0] = next;
   return KK_RT_CLOSED_PARTS;
}

uint32_t
kk_rt_split_hit_kernels(const struct kk_rt_split *split)
{
   return split->hit_count;
}

void
kk_rt_cuts_forget(struct kk_cmd_buffer *cmd, bool finish)
{
   util_dynarray_foreach(&cmd->rt_cuts, struct kk_rt_cut, cut) {
#if KK_REMOTE
      kosm_cmdbuf_release_stream(cut->before);
#endif
      kk_cmd_pool_return_cmd_buf(kk_cmd_buffer_pool(cmd), cut->before);
      if (cut->parts) {
#if KK_REMOTE
         kosm_cmdbuf_release_stream(cut->parts);
#endif
         kk_cmd_pool_return_cmd_buf(kk_cmd_buffer_pool(cmd), cut->parts);
      }
      free(cut->places);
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
   mtx_unlock(&k->lock);
}
