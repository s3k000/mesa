/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * kk_rt_split.c on the CPU, with stand-ins for Metal's compiler and the GPU:
 * many threads that want one kernel, kernels made ahead while the pipeline and
 * the device go, kernels that fail, shaders that the GPU has found. For the
 * address and the thread sanitizer.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/os_time.h"
#include <stdio.h>

static nir_shader *test_deserialize(void *ctx, const nir_shader_compiler_options *o, struct blob_reader *r);
#define nir_deserialize test_deserialize
#include "../../vulkan/kk_rt_split.c"

static int bad, checks;
#define CHECK(c) do { p_atomic_inc(&checks); if (!(c)) { p_atomic_inc(&bad); printf("line %d: %s\n", __LINE__, #c); } } while (0)

static uint32_t built, failing, released, pause_us = 2000, logged;
static bool failing_whole;
static uint32_t objects[4096];

static nir_shader *
test_deserialize(void *ctx, const nir_shader_compiler_options *o, struct blob_reader *r)
{
   CHECK(blob_read_uint32(r) == 0x51ade2); /* freed memory has something else */
   return rzalloc(NULL, nir_shader);
}
VkResult
kk_rt_build_uber_shader(struct kk_device *dev, struct kk_rt_pipeline *p, const struct vk_pipeline_layout *l, VkPipelineCreateFlags2KHR f, nir_shader **out)
{
   os_time_sleep(p_atomic_read(&pause_us));
   if (p->only_raygen ? p->only_raygen == p_atomic_read(&failing)
                      : p_atomic_read(&failing_whole))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   *out = rzalloc(NULL, nir_shader);
   return VK_SUCCESS;
}
VkResult
kk_compile_nir_compute_pso(struct kk_device *dev, nir_shader *nir, bool rq, mtl_compute_pipeline_state **out)
{
   const uint32_t n = p_atomic_inc_return(&built);
   objects[n] = n;
   *out = (void *)&objects[n];
   ralloc_free(nir);
   return VK_SUCCESS;
}
void mtl_release(void *o) { CHECK(*(uint32_t *)o); *(uint32_t *)o = 0; p_atomic_inc(&released); }
static struct kk_rt_seen_ids seen;
static struct kk_bo seen_bo = {.cpu = &seen, .gpu = 0x5000};
VkResult kk_alloc_bo(struct kk_device *dev, struct vk_object_base *log_obj, uint64_t size, uint64_t align, struct kk_bo **out) { CHECK(size == sizeof(seen)); *out = &seen_bo; return VK_SUCCESS; }
void kk_destroy_bo(struct kk_device *dev, struct kk_bo *bo) { CHECK(bo == &seen_bo); }
static uint32_t published;
void kosm_device_publish(mtl_device *d) { p_atomic_inc(&published); }
bool kk_rt_plans_inline(const struct kk_rt_pipeline *p) { return false; }
void mesa_log(enum mesa_log_level level, const char *tag, const char *format, ...) { p_atomic_inc(&logged); if (getenv("LOUD")) { va_list a; va_start(a, format); vprintf(format, a); va_end(a); puts(""); } }

enum { RAYGENS = 40, HITS = 6 };
static uint32_t code = 0x51ade2;
static struct vk_pipeline_layout layout = {.ref_cnt = 1};

struct world {
   struct kk_device dev;
   struct kk_rt_known_shader *known[RAYGENS + HITS]; /* on the heap, to be freed */
};

static void
start(struct world *w)
{
   memset(w, 0, sizeof(*w));
   w->dev.vk.enabled_features.rayTracingPipeline = true;
   built = released = failing = 0;
   memset(&seen, 0, sizeof(seen));
   for (uint32_t i = 0; i < RAYGENS + HITS; i++) {
      struct kk_rt_known_shader *s = w->known[i] = calloc(1, sizeof(*s));
      s->id = 100 + i;
      s->nir = malloc(4);
      memcpy(s->nir, &code, 4);
      s->nir_size = 4;
      s->reach = KK_RT_REACHES_TRACE | KK_RT_REACHES_CHIT;
   }
   kk_rt_split_init(&w->dev);
   CHECK(w->dev.rt.kernels);
}

/* As vkDestroyDevice: the kernels go before the shaders */
static void
stop(struct world *w)
{
   kk_rt_split_finish(&w->dev);
   for (uint32_t i = 0; i < RAYGENS + HITS; i++) {
      memset(w->known[i]->nir, 0xdd, 4);
      free(w->known[i]->nir);
      free(w->known[i]);
   }
   CHECK(released == built);
   CHECK(layout.ref_cnt == 1); /* every split is gone, those of jobs too */
}

static struct kk_rt_split *
pipeline(struct world *w, uint32_t hits)
{
   struct kk_rt_stage stages[RAYGENS + HITS] = {0};
   struct kk_rt_group group = {.general_or_chit = 0, .anyhit = VK_SHADER_UNUSED_KHR, .isec = VK_SHADER_UNUSED_KHR};
   struct kk_rt_pipeline p = {.stage_count = RAYGENS + hits, .group_count = 1, .stages = stages, .groups = &group, .max_recursion_depth = 1};
   for (uint32_t i = 0; i < p.stage_count; i++) {
      stages[i].known = w->known[i];
      stages[i].shader_id = w->known[i]->id;
      stages[i].stage = i < RAYGENS ? MESA_SHADER_RAYGEN : MESA_SHADER_CLOSEST_HIT;
   }
   struct kk_rt_split *split = NULL;
   CHECK(kk_rt_split_create(&w->dev, &p, &layout, 0, &split) == VK_SUCCESS);
   return split;
}

/* As a launch does (choose_kernel) */
static void
found(uint32_t id)
{
   p_atomic_set(&seen.ids[id % KK_RT_SEEN_IDS], id);
   p_atomic_set(&seen.is_new, 1u);
}

/* What a launch of the shader runs when it is recorded now */
static uint32_t
runs(struct kk_rt_split *split, uint32_t raygen)
{
   struct kk_rt_kernel_set set;
   CHECK(kk_rt_split_kernels(split, &set) && set.whole && set.seen_addr == 0x5000);
   for (uint32_t i = 0; i < KK_RT_TRIES; i++) {
      CHECK(!set.tries[i] == !set.kernels[i]);
      if (set.tries[i] == raygen)
         return *(uint32_t *)set.kernels[i];
   }
   return *(uint32_t *)set.whole;
}

static uint32_t
whole(struct kk_rt_split *split)
{
   return runs(split, 1); /* no shader has it */
}

/* Three more pipelines that go at once, with their jobs in the queue */
static void
b_split(struct world *w, uint32_t round)
{
   for (uint32_t i = 0; i < 3; i++)
      kk_rt_split_unref(pipeline(w, 2 + (round + i) % 4));
}

static int
record_many(void *data)
{
   struct kk_rt_split **splits = data;
   for (uint32_t i = 0; i < 200; i++) {
      if (i % 20 == 0)
         found(100 + i / 20);
      kk_rt_split_heed(splits[0]->dev);
      runs(splits[i % 2], 100 + i % 12);
   }
   return 0;
}

int
main(void)
{
   setenv("KK_KOSM_RT_SPLIT", "1", 1);
   static struct world w;

   /* Eight threads record launches of two equal pipelines, and the GPU finds
    * ten shaders meanwhile. */
   start(&w);
   struct kk_rt_split *ab[2] = {pipeline(&w, 2), pipeline(&w, 2)};
   thrd_t threads[8];
   for (int i = 0; i < 8; i++)
      thrd_create(&threads[i], record_many, ab);
   for (int i = 0; i < 8; i++)
      thrd_join(threads[i], NULL);
   kk_rt_split_heed(&w.dev);
   whole(ab[0]), whole(ab[1]);
   util_queue_finish(&w.dev.rt.kernels->queue);
   const uint32_t made = p_atomic_read(&built);
   CHECK(made >= 1 + KK_RT_TRIES && made <= 11); /* the one of all is one of them */
   uint32_t small = 0;
   for (uint32_t id = 100; id < 110; id++)
      small += runs(ab[0], id) != whole(ab[0]);
   CHECK(small == KK_RT_TRIES); /* the others run the one of all */
   CHECK(whole(ab[0]) == whole(ab[1]) && p_atomic_read(&published) >= made);

   /* A grown one: made ahead for what was launched before, and no more */
   struct kk_rt_split *c = pipeline(&w, 3);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == made + 1 + KK_RT_TRIES && whole(c) != whole(ab[0]));
   kk_rt_split_unref(ab[0]);
   kk_rt_split_unref(ab[1]);
   kk_rt_split_unref(c);
   stop(&w);

   /* A shader is launched: the one of all runs until its own is made */
   start(&w);
   struct kk_rt_split *a = pipeline(&w, 1);
   CHECK(runs(a, 105) == whole(a) && built == 1);
   found(105);
   CHECK(runs(a, 105) == whole(a) && built == 1); /* not looked at yet */
   kk_rt_split_heed(&w.dev);
   runs(a, 105);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == 2 && runs(a, 105) != whole(a) && runs(a, 106) == whole(a));

   /* A small one that fails: the one of all goes on, and it is not tried again */
   p_atomic_set(&failing, 107);
   found(107);
   kk_rt_split_heed(&w.dev);
   for (int i = 0; i < 3; i++) {
      CHECK(runs(a, 107) == whole(a));
      util_queue_finish(&w.dev.rt.kernels->queue);
   }
   CHECK(built == 2);
   /* An ID of no shader here */
   found(4000);
   kk_rt_split_heed(&w.dev);
   CHECK(runs(a, 4000) == whole(a));
   kk_rt_split_unref(a);
   stop(&w);

   /* The one of all fails: no launch, and it is tried again */
   start(&w);
   p_atomic_set(&failing_whole, true);
   a = pipeline(&w, 1);
   struct kk_rt_kernel_set set;
   CHECK(!kk_rt_split_kernels(a, &set));
   p_atomic_set(&failing_whole, false);
   CHECK(kk_rt_split_kernels(a, &set) && set.whole);
   kk_rt_split_unref(a);
   stop(&w);

   /* The pipeline and the device go while kernels are made ahead: at once, and
    * after some time. More jobs than threads. */
   for (uint32_t round = 0; round < 12; round++) {
      start(&w);
      a = pipeline(&w, 1);
      for (uint32_t i = 0; i < KK_RT_TRIES; i++)
         found(100 + i);
      kk_rt_split_heed(&w.dev);
      p_atomic_set(&pause_us, 1500);
      b_split(&w, round);
      kk_rt_split_unref(a);
      os_time_sleep(round * 700);
      stop(&w);
      CHECK(built <= 2 + 3 * (1 + KK_RT_TRIES));
   }
   printf("%s, %d checks\n", bad ? "FAIL" : "PASS", checks);
   return bad != 0;
}
