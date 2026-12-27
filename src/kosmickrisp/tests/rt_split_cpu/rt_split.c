/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * kk_rt_split.c on the CPU, with stand-ins for Metal's compiler: many threads
 * that want one kernel, kernels made ahead while the pipeline and the device
 * go, a kernel that fails, a launch that was chosen wrong. For the address and
 * the thread sanitizer.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "util/os_time.h"
#include <stdio.h>

static nir_shader *test_deserialize(void *ctx, const nir_shader_compiler_options *o, struct blob_reader *r);
static nir_builder test_simple(mesa_shader_stage stage, const nir_shader_compiler_options *o, const char *name, ...);
#define nir_deserialize test_deserialize
#define nir_builder_init_simple_shader test_simple
#include "../../vulkan/kk_rt_split.c"

static int bad, checks;
#define CHECK(c) do { p_atomic_inc(&checks); if (!(c)) { p_atomic_inc(&bad); printf("line %d: %s\n", __LINE__, #c); } } while (0)

static uint32_t built, failing, released, pause_us = 2000, logged;
static uint32_t objects[4096];

static nir_shader *
test_deserialize(void *ctx, const nir_shader_compiler_options *o, struct blob_reader *r)
{
   CHECK(blob_read_uint32(r) == 0x51ade2); /* freed memory has something else */
   return rzalloc(NULL, nir_shader);
}
static nir_builder
test_simple(mesa_shader_stage stage, const nir_shader_compiler_options *o, const char *name, ...)
{
   return (nir_builder){.shader = rzalloc(NULL, nir_shader)};
}
VkResult
kk_rt_build_uber_shader(struct kk_device *dev, struct kk_rt_pipeline *p, const struct vk_pipeline_layout *l, VkPipelineCreateFlags2KHR f, nir_shader **out)
{
   os_time_sleep(p_atomic_read(&pause_us));
   if (p->only_raygen && p->only_raygen == p_atomic_read(&failing))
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
void mtl_compute_fill_pipeline_place(uint32_t *place, mtl_compute_pipeline_state *p) { p_atomic_set(place, *(uint32_t *)p); }
bool kk_rt_plans_inline(const struct kk_rt_pipeline *p) { return false; }
void mesa_log(enum mesa_log_level level, const char *tag, const char *format, ...) { p_atomic_inc(&logged); if (getenv("LOUD")) { va_list a; va_start(a, format); vprintf(format, a); va_end(a); puts(""); } }

enum { RAYGENS = 40, HITS = 6 };
static uint32_t code = 0x51ade2, report_words[64];
static struct kk_bo report = {.cpu = report_words};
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
   w->dev.rt.tables = (void *)w;
   w->dev.rt.report = &report;
   memset(report_words, 0, sizeof(report_words));
   built = released = failing = 0;
   for (uint32_t i = 0; i < RAYGENS + HITS; i++) {
      struct kk_rt_known_shader *s = w->known[i] = calloc(1, sizeof(*s));
      s->id = 100 + i;
      s->nir = malloc(4);
      memcpy(s->nir, &code, 4);
      s->nir_size = 4;
      s->reach = KK_RT_REACHES_TRACE | KK_RT_REACHES_CHIT;
   }
   kk_rt_split_init(&w->dev);
   CHECK(w->dev.rt.kernels && kk_rt_split_nothing(&w->dev));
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

static uint32_t
bind(struct kk_rt_split *split, uint32_t raygen)
{
   uint32_t place = 0;
   kk_rt_split_bind(split, raygen, &place);
   return p_atomic_read(&place);
}

struct binder {
   struct kk_rt_split *split;
   uint32_t got[8];
};

static int
bind_many(void *data)
{
   struct binder *b = data;
   for (uint32_t i = 0; i < 8; i++)
      b->got[i] = bind(b->split, 100 + i);
   return 0;
}

int
main(void)
{
   setenv("KK_KOSM_RT_SPLIT", "1", 1);
   static struct world w;

   /* Eight threads want the same eight kernels, from two equal pipelines */
   start(&w);
   struct kk_rt_split *a = pipeline(&w, 2), *b = pipeline(&w, 2);
   struct binder binders[8];
   thrd_t threads[8];
   for (int i = 0; i < 8; i++) {
      binders[i].split = i % 2 ? a : b;
      thrd_create(&threads[i], bind_many, &binders[i]);
   }
   for (int i = 0; i < 8; i++)
      thrd_join(threads[i], NULL);
   CHECK(built == 9); /* with the one that does nothing */
   for (int i = 1; i < 8; i++)
      CHECK(!memcmp(binders[i].got, binders[0].got, sizeof(binders[0].got)));

   /* A grown one: those launched before are made ahead, the rest never */
   struct kk_rt_split *c = pipeline(&w, 3);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == 17);
   CHECK(bind(c, 103) != binders[0].got[3] && built == 17);
   /* The whole kernel for what nobody knows, and for another pipeline's shader */
   const uint32_t whole = bind(c, 0);
   CHECK(built == 18 && bind(c, 777) == whole && built == 18);

   /* One that fails does nothing, and is not tried again and again */
   p_atomic_set(&failing, 120);
   const uint32_t nothing = *(uint32_t *)kk_rt_split_nothing(&w.dev);
   CHECK(bind(c, 120) == nothing && bind(c, 120) == nothing && built == 18);

   /* A kernel found another shader's record: whole ones from then on */
   kk_rt_split_heed(&w.dev);
   CHECK(bind(c, 101) != whole);
   report_words[KK_RT_REPORT_WRONG] = 1;
   kk_rt_split_heed(&w.dev);
   CHECK(bind(c, 101) == whole);
   kk_rt_split_unref(a);
   kk_rt_split_unref(b);
   kk_rt_split_unref(c);
   stop(&w);

   /* The pipeline and the device go while kernels are made ahead: at once, and
    * after some time. More jobs than threads. */
   for (uint32_t round = 0; round < 12; round++) {
      start(&w);
      a = pipeline(&w, 1);
      p_atomic_set(&pause_us, 0);
      for (uint32_t i = 0; i < RAYGENS; i++)
         bind(a, 100 + i);
      p_atomic_set(&pause_us, 1500);
      b = pipeline(&w, 2 + round % 4);
      const uint32_t before = p_atomic_read(&built);
      kk_rt_split_unref(b);
      kk_rt_split_unref(a);
      os_time_sleep(round * 700);
      stop(&w);
      CHECK(built < before + RAYGENS); /* what waited is not made */
   }
   printf("%s, %d checks\n", bad ? "FAIL" : "PASS", checks);
   return bad != 0;
}
