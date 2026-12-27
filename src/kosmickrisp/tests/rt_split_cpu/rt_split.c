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
#define KK_RT_ANSWER_NS (300ll * 1000000ll)
#include "../../vulkan/kk_rt_split.c"
#include "../../vulkan/kk_rt_rule.c"

static int bad, checks;
#define CHECK(c) do { p_atomic_inc(&checks); if (!(c)) { p_atomic_inc(&bad); printf("line %d: %s\n", __LINE__, #c); } } while (0)

static uint32_t built, failing, released, pause_us = 2000, logged;
static bool failing_whole;
static _Thread_local bool makes_whole;
static uint32_t whole_number;
static uint32_t objects[4096];

static nir_shader *
test_deserialize(void *ctx, const nir_shader_compiler_options *o, struct blob_reader *r)
{
   CHECK(blob_read_uint32(r) == 0x51ade2); /* freed memory has something else */
   return rzalloc(NULL, nir_shader);
}
/* Shaders that lead to callable ones: how deep, only the program knows. */
static bool
calls(uint32_t id)
{
   return id % 3 == 0;
}
static uint32_t
own_stack(uint32_t raygen)
{
   return raygen && !calls(raygen) ? 256 + raygen % 5 * 16 : 0;
}
VkResult
kk_rt_measure_stacks(struct kk_rt_pipeline *p)
{
   p->default_stack_size = 256 + p->only_raygen % 5 * 16;
   return VK_SUCCESS;
}
VkResult
kk_rt_build_uber_shader(struct kk_device *dev, struct kk_rt_pipeline *p, const struct vk_pipeline_layout *l, VkPipelineCreateFlags2KHR f, nir_shader **out)
{
   makes_whole = !p->only_raygen;
   os_time_sleep(p_atomic_read(&pause_us));
   if (p->only_raygen ? p->only_raygen == p_atomic_read(&failing)
                      : p_atomic_read(&failing_whole))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   /* Only a kernel for one shader goes by its own stack, and may be inlined. */
   CHECK(p->never_inline == !p->only_raygen);
   p->inline_calls = p->only_raygen % 2;
   CHECK(p->own_stack_size == own_stack(p->only_raygen));
   *out = rzalloc(NULL, nir_shader);
   return VK_SUCCESS;
}
VkResult
kk_compile_nir_compute_pso(struct kk_device *dev, nir_shader *nir, bool rq, bool later, mtl_compute_pipeline_state **out)
{
   CHECK(later == makes_whole); /* nobody waits soon for that one alone */
   const uint32_t n = p_atomic_inc_return(&built);
   if (makes_whole)
      p_atomic_set(&whole_number, n);
   objects[n] = n;
   *out = (void *)&objects[n];
   ralloc_free(nir);
   return VK_SUCCESS;
}
void mtl_release(void *o) { CHECK(*(uint32_t *)o); *(uint32_t *)o = 0; p_atomic_inc(&released); }
static uint32_t seen[KK_RT_SEEN_IDS];
static struct kk_bo seen_bo = {.cpu = seen, .gpu = 0x5000};
VkResult kk_alloc_bo(struct kk_device *dev, struct vk_object_base *log_obj, uint64_t size, uint64_t align, struct kk_bo **out) { CHECK(size == sizeof(seen)); *out = &seen_bo; return VK_SUCCESS; }
void kk_destroy_bo(struct kk_device *dev, struct kk_bo *bo) { CHECK(bo == &seen_bo); }
static uint32_t published;
void kosm_device_publish(mtl_device *d) { p_atomic_inc(&published); }
/* The helper: whether it tells, and which kernels it has not finished */
static bool tells;
static uint32_t lost;
static uint32_t unfinished_from = ~0u;
bool kosm_device_tells_ready(mtl_device *d) { return tells; }
static uint32_t refused; /* the number of a kernel that Metal refuses */
static bool refuse_whole;
enum kosm_pipeline_state kosm_compute_pipeline_state(mtl_compute_pipeline_state *p) { const uint32_t n = *(uint32_t *)p; return n >= p_atomic_read(&unfinished_from) ? KOSM_PIPELINE_BUILDING : (n && n == p_atomic_read(&refused)) || (p_atomic_read(&refuse_whole) && n == p_atomic_read(&whole_number)) ? KOSM_PIPELINE_REFUSED : KOSM_PIPELINE_BUILT; }
static uint32_t open_queue, completed;
bool kosm_queue_is_open(mtl_command_queue *q) { return p_atomic_read(&open_queue); }
uint64_t kosm_queue_last_commit(mtl_command_queue *q) { return 1; }
bool kosm_queue_has_completed(mtl_command_queue *q, uint64_t no) { return p_atomic_read(&completed) >= no; }
bool mtl_device_is_lost(mtl_device *d) { return p_atomic_read(&lost); }
void kosm_compute_put_pipeline(uint32_t *place, mtl_compute_pipeline_state *p) { *place = *(uint32_t *)p; }
bool kk_rt_stats(void) { return false; }
/* What the CPU knows of records is for tests/rt_rule_cpu. */
uint32_t kk_rt_tables_last_launch(const struct kk_cmd_buffer *cmd) { return 0; }
uint32_t kk_rt_tables_guess(const struct kk_cmd_buffer *cmd, uint32_t launch) { return 0; }
/* Commands: only that parts come back */
static uint32_t parts;
mtl_command_buffer *kk_cmd_buffer_cut(struct kk_cmd_buffer *cmd) { parts++; return &parts; }
void kosm_cmdbuf_release_stream(mtl_command_buffer *b) {}
void kk_cmd_pool_return_cmd_buf(struct kk_cmd_pool *pool, mtl_command_buffer *b) { CHECK(b == (void *)&parts); parts--; }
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
   memset(seen, 0, sizeof(seen));
   for (uint32_t i = 0; i < RAYGENS + HITS; i++) {
      struct kk_rt_known_shader *s = w->known[i] = calloc(1, sizeof(*s));
      s->id = 100 + i;
      s->nir = malloc(4);
      memcpy(s->nir, &code, 4);
      s->nir_size = 4;
      s->reach = KK_RT_REACHES_TRACE | KK_RT_REACHES_CHIT |
                 (i < RAYGENS && calls(s->id) ? KK_RT_REACHES_CALLABLE : 0);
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
   p_atomic_set(&seen[id % KK_RT_SEEN_IDS], id);
}

/* What a launch of the shader runs when it is recorded now */
static uint32_t
runs(struct kk_rt_split *split, uint32_t raygen)
{
   struct kk_rt_kernel_set set;
   CHECK(kk_rt_split_kernels(split, false, &set) && set.whole && set.seen_addr == 0x5000);
   for (uint32_t i = 0; i < KK_RT_TRIES; i++) {
      CHECK(!set.tries[i] == !set.kernels[i]);
      CHECK(!set.tries[i] || set.forms[i].own_stack_size == own_stack(set.tries[i]));
      CHECK(!set.tries[i] || set.forms[i].inlined == set.tries[i] % 2);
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

struct later {
   uint32_t *word, value;
   uint32_t after_us;
};

static int
write_later(void *data)
{
   const struct later *l = data;
   os_time_sleep(l->after_us);
   p_atomic_set(l->word, l->value);
   return 0;
}

/* Submits a cut whose step answers after a while, or whatever word is written.
 * Returns the kernel that got the place, 0 for none. */
static uint32_t idle_kernel = 9999;
static uint32_t
close_cut(struct kk_rt_split *split, uint32_t *word, uint32_t value)
{
   static struct kk_cmd_buffer cmd;
   uint32_t answer = 0, place = 0, expected = 0;
   struct kk_rt_cut *cut = kk_rt_cut_add(&cmd, split, &answer, &expected, (void *)&idle_kernel);
   CHECK(cut && parts == 1);
   cut->place = &place;
   struct later later = {word ? word : &answer, value, 20000};
   thrd_t t;
   thrd_create(&t, write_later, &later);
   const bool ok = kk_rt_cut_close(split->dev, NULL, cut);
   thrd_join(t, NULL);
   CHECK(ok == (place != 0));
   kk_rt_cuts_forget(&cmd, true);
   CHECK(parts == 0);
   return place;
}

/* As close_cut with an answer, and 60 ms after the start a word changes: while
 * the shader's own kernel is waited for. */
static uint32_t
close_while(struct kk_rt_split *split, uint32_t id, uint32_t *word, uint32_t value)
{
   struct later change = {word, value, 60000};
   thrd_t t;
   thrd_create(&t, write_later, &change);
   const uint32_t kernel = close_cut(split, NULL, id);
   thrd_join(t, NULL);
   return kernel;
}

static int
record_many(void *data)
{
   struct kk_rt_split **splits = data;
   for (uint32_t i = 0; i < 200; i++) {
      if (i % 10 == 0)
         found(100 + i / 10);
      kk_rt_split_heed(splits[0]->dev);
      runs(splits[i % 2], 100 + i % 22);
   }
   return 0;
}

static void
many_threads(void)
{
   static struct world w;
   /* Eight threads record launches of two equal pipelines, and the GPU finds
    * twenty shaders meanwhile. */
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
   CHECK(made >= 1 + KK_RT_TRIES && made <= 21); /* the one of all is one of them */
   uint32_t small = 0;
   for (uint32_t id = 100; id < 120; id++)
      small += runs(ab[0], id) != whole(ab[0]);
   CHECK(small == KK_RT_TRIES); /* the others run the one of all */
   CHECK(whole(ab[0]) == whole(ab[1]) && p_atomic_read(&published) >= made);

   /* A grown one: made ahead for what was launched before, and no more */
   struct kk_rt_split *c = pipeline(&w, 3);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(whole(c) != whole(ab[0]) && built == made + 1 + KK_RT_TRIES);
   kk_rt_split_unref(ab[0]);
   kk_rt_split_unref(ab[1]);
   kk_rt_split_unref(c);
   stop(&w);
}

static void
early_ends(void)
{
   static struct world w;
   /* The pipeline and the device go while kernels are made ahead: at once, and
    * after some time. More jobs than threads. */
   struct kk_rt_split *a;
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
}

/* Launches from several threads while nothing is ready: each gets its shader's
 * own kernel, and the one of all is started once for all of them. */
struct cutter {
   struct kk_rt_split *split;
   uint32_t raygen, got[6];
};

static int
cut_many(void *data)
{
   struct cutter *c = data;
   for (uint32_t i = 0; i < 6; i++) {
      struct kk_rt_kernel_set set;
      CHECK(kk_rt_split_kernels(c->split, true, &set) && !set.whole);
      uint32_t answer = c->raygen, place = 0;
      struct kk_rt_cut cut = {.split = c->split, .found = &answer, .place = &place, .idle = (void *)&idle_kernel};
      CHECK(kk_rt_cut_close(c->split->dev, NULL, &cut));
      c->got[i] = place;
   }
   return 0;
}

static void
cuts_with_threads(void)
{
   static struct world w;
   start(&w);
   p_atomic_set(&pause_us, 1000);
   struct kk_rt_split *a = pipeline(&w, 1);
   /* The one of all never gets ready: whichever number it has is refused */
   p_atomic_set(&refuse_whole, true);
   struct cutter c[8];
   thrd_t t[8];
   for (uint32_t i = 0; i < 8; i++) {
      c[i] = (struct cutter){a, 100 + i / 2};
      thrd_create(&t[i], cut_many, &c[i]);
   }
   for (uint32_t i = 0; i < 8; i++)
      thrd_join(t[i], NULL);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == 5);
   for (uint32_t i = 0; i < 8; i++) {
      for (uint32_t k = 0; k < 6; k++)
         CHECK(c[i].got[k] && c[i].got[k] == c[i & ~1u].got[0] && (i < 2 || c[i].got[k] != c[i - 2].got[0]));
   }
   p_atomic_set(&refuse_whole, false);
   kk_rt_split_unref(a);
   stop(&w);
}

/* The kernel of all shaders is made when the first launch is recorded. */
static void
only_when_launched(void)
{
   static struct world w;
   struct kk_rt_kernel_set set;
   tells = true;
   start(&w);
   struct kk_rt_split *never = pipeline(&w, 1), *a = pipeline(&w, 2);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == 0);
   /* Nothing is there: the commands are cut, and nobody waits */
   p_atomic_set(&pause_us, 50000);
   const int64_t from = os_time_get_nano();
   CHECK(kk_rt_split_kernels(a, true, &set) && !set.whole && !set.tries[0]);
   CHECK(os_time_get_nano() - from < 25 * 1000000ll);
   p_atomic_set(&pause_us, 1000);
   kk_rt_split_kernels(a, true, &set);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == 1 && kk_rt_split_kernels(a, true, &set) && set.whole);
   CHECK(w.dev.rt.kernels->reused == 0); /* asked for once, not at each launch */
   /* A grown one has the launched shader's kernel ahead, and that alone */
   found(102);
   kk_rt_split_heed(&w.dev);
   struct kk_rt_split *b = pipeline(&w, 3);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == 2 && kk_rt_split_kernels(b, true, &set) && !set.whole && set.tries[0] == 102);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == 3 && whole(b) == 3);
   /* One that may not be cut waits for it at its first launch */
   struct kk_rt_split *c = pipeline(&w, 4);
   util_queue_finish(&w.dev.rt.kernels->queue);
   const uint32_t before = built;
   CHECK(kk_rt_split_kernels(c, false, &set) && set.whole && built == before + 1);
   kk_rt_split_unref(never);
   kk_rt_split_unref(a);
   kk_rt_split_unref(b);
   kk_rt_split_unref(c);
   stop(&w);
}

int
main(int argc, char **argv)
{
   setenv("KK_KOSM_RT_SPLIT", "1", 1);
   static struct world w;
   if (argc > 1) {
      only_when_launched();
      many_threads();
      early_ends();
      cuts_with_threads();
      printf("%s, %d checks, kernel of all at the first launch\n",
             bad ? "FAIL" : "PASS", checks);
      return bad != 0;
   }
   setenv("KK_KOSM_RT_WHOLE_EARLY", "1", 1);

   /* An old helper: pipelines are not split */
   kk_rt_split_init(&w.dev);
   w.dev.vk.enabled_features.rayTracingPipeline = true;
   kk_rt_split_init(&w.dev);
   CHECK(!w.dev.rt.kernels);
   tells = true;

   many_threads();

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
   CHECK(!kk_rt_split_kernels(a, false, &set));
   p_atomic_set(&failing_whole, false);
   CHECK(kk_rt_split_kernels(a, false, &set) && set.whole);
   kk_rt_split_unref(a);
   stop(&w);

   /* The kernel of all is made, but Metal's compiler is still at it. What comes
    * after the third kernel is finished again. */
   start(&w);
   unfinished_from = 1;
   a = pipeline(&w, 1);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(built == 1 && kk_rt_split_kernels(a, true, &set) && !set.whole && !set.tries[0]);
   /* The step answers: that shader's own kernel, once Metal has built it */
   refused = 1; /* so the one of all never is ready */
   int64_t from = os_time_get_nano();
   const uint32_t own = close_while(a, 103, &unfinished_from, 100);
   CHECK(os_time_get_nano() - from >= 55 * 1000000ll); /* not before that */
   CHECK(own == 2 && built == 2 && close_cut(a, NULL, 103) == own);
   /* Metal refused the one of all: the commands are cut for good, and tries go on */
   found(103);
   kk_rt_split_heed(&w.dev);
   kk_rt_split_kernels(a, true, &set);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(kk_rt_split_kernels(a, true, &set) && !set.whole && set.tries[0] == 103 && built == 2);
   /* A launch of nothing takes any kernel, and none is made for it */
   CHECK(close_cut(a, NULL, ~0u) == idle_kernel && built == 2);
   refused = 0;
   p_atomic_set(&unfinished_from, 1);
   /* A record of another pipeline: the one of all, which runs nothing */
   CHECK(close_cut(a, NULL, 4000) == 1);
   /* The shader's own kernel fails, in the driver and in Metal */
   p_atomic_set(&unfinished_from, 100);
   refused = 1;
   p_atomic_set(&failing, 104);
   CHECK(close_cut(a, NULL, 104) == 1);
   /* Metal refuses it only after a while. Not even then it is handed over. */
   refused = 3;
   unfinished_from = 1;
   CHECK(close_while(a, 106, &unfinished_from, 100) == 1 && built == 3);
   unfinished_from = 100;
   found(106);
   kk_rt_split_heed(&w.dev);
   runs(a, 106);
   util_queue_finish(&w.dev.rt.kernels->queue);
   CHECK(runs(a, 106) == whole(a) && built == 3); /* a refused one is no try */
   refused = 0;
   /* The one of all is ready before the step has run */
   unfinished_from = 1;
   CHECK(close_cut(a, &unfinished_from, 100) == 1);
   CHECK(kk_rt_split_kernels(a, true, &set) && set.whole && set.tries[0]);
   /* No answer comes: from a part that was left out, behind a wait that this
    * thread may have to end, and in no time at all */
   uint32_t nowhere;
   from = os_time_get_nano();
   unfinished_from = 1;
   CHECK(close_cut(a, &completed, 1) == 1 && os_time_get_nano() - from < KK_RT_ANSWER_NS / 2);
   completed = 0;
   open_queue = 1;
   from = os_time_get_nano();
   CHECK(close_cut(a, &nowhere, 1) == 1 && os_time_get_nano() - from < KK_RT_ANSWER_NS / 2);
   open_queue = 0;
   from = os_time_get_nano();
   CHECK(close_cut(a, &nowhere, 1) == 1 && os_time_get_nano() - from < 2 * KK_RT_ANSWER_NS);
   /* Metal does not come to an end with the shader's own kernel: the helper
    * gets it unfinished */
   const uint32_t made_before = built;
   from = os_time_get_nano();
   CHECK(close_cut(a, NULL, 112) == made_before + 1);
   CHECK(os_time_get_nano() - from >= KK_RT_ANSWER_NS && os_time_get_nano() - from < 2 * KK_RT_ANSWER_NS);
   /* The device is lost, also while Metal builds */
   CHECK(close_cut(a, &lost, 1) == 0);
   p_atomic_set(&lost, 0);
   from = os_time_get_nano();
   CHECK(close_while(a, 110, &lost, 1) == 0 && os_time_get_nano() - from < KK_RT_ANSWER_NS / 2);
   p_atomic_set(&lost, 0);
   p_atomic_set(&unfinished_from, ~0u);
   kk_rt_split_unref(a);
   stop(&w);

   /* Neither kernel can be made. And the one of all is remembered when it was
    * made for a cut. */
   start(&w);
   p_atomic_set(&failing_whole, true);
   a = pipeline(&w, 1);
   util_queue_finish(&w.dev.rt.kernels->queue);
   p_atomic_set(&failing, 105);
   CHECK(close_cut(a, NULL, 105) == 0 && close_cut(a, NULL, 106) != 0);
   p_atomic_set(&failing_whole, false);
   CHECK(close_cut(a, NULL, 105) != 0 && kk_rt_split_kernels(a, true, &set) && set.whole);
   kk_rt_split_unref(a);
   stop(&w);

   early_ends();
   printf("%s, %d checks\n", bad ? "FAIL" : "PASS", checks);
   return bad != 0;
}
