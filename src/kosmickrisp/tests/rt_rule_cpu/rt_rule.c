/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * KK_KOSM_RT_SPLIT=4 on the CPU: kk_rt_table.c, kk_rt_split.c and kk_rt_rule.c
 * with a model of the memory, the GPU, Metal's compiler and the helper. A
 * program writes shader binding tables in many ways and launches from them.
 * Each launch must have the kernel of the shader that its record names when it
 * runs, or be left out and be told, which may only happen when a shader wrote
 * the record. The model also counts how often the driver waits for the GPU.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/os_time.h"
#include <stdio.h>

static nir_shader *test_deserialize(void *ctx, const nir_shader_compiler_options *o, struct blob_reader *r) { return rzalloc(NULL, nir_shader); }
#define nir_deserialize test_deserialize
#include "../../vulkan/kk_rt_table.c"
#define ms split_ms /* nothing of the same name may meet */
#include "../../vulkan/kk_rt_split.c"
#include "../../vulkan/kk_rt_rule.c"

static int bad, checks;
#define CHECK(c) do { p_atomic_inc(&checks); if (!(c) && p_atomic_inc_return(&bad) < 20) printf("line %d: %s\n", __LINE__, #c); } while (0)

/* --- Metal's compiler and the helper --- */
enum { WHOLE = 0xffff, KERNELS = 65536 };
static struct { uint32_t raygen; bool done; int64_t since; } kernels[KERNELS];
static uint32_t built, wholes;
static bool tells;
static int64_t compile_ns = 300000;
static _Thread_local uint32_t makes;
VkResult
kk_rt_build_uber_shader(struct kk_device *dev, struct kk_rt_pipeline *p, const struct vk_pipeline_layout *l, VkPipelineCreateFlags2KHR f, nir_shader **out)
{
   makes = p->only_raygen ? p->only_raygen : WHOLE;
   *out = rzalloc(NULL, nir_shader);
   return VK_SUCCESS;
}
VkResult
kk_compile_nir_compute_pso(struct kk_device *dev, nir_shader *nir, bool rq, bool later, mtl_compute_pipeline_state **out)
{
   const uint32_t n = p_atomic_inc_return(&built);
   assert(n < KERNELS);
   if (makes == WHOLE)
      p_atomic_inc(&wholes);
   kernels[n].raygen = makes;
   kernels[n].since = os_time_get_nano();
   p_atomic_set(&kernels[n].done, false);
   *out = &kernels[n];
   ralloc_free(nir);
   return VK_SUCCESS;
}
VkResult kk_rt_measure_stacks(struct kk_rt_pipeline *p) { p->default_stack_size = 700; return VK_SUCCESS; }
void mtl_release(void *o) {}
static bool compiled(uint32_t n) { return p_atomic_read(&kernels[n].done) || os_time_get_nano() - kernels[n].since > compile_ns; }
enum kosm_pipeline_state kosm_compute_pipeline_state(mtl_compute_pipeline_state *p) { return compiled((uint32_t)((__typeof__(&kernels[0]))p - kernels)) ? KOSM_PIPELINE_BUILT : KOSM_PIPELINE_BUILDING; }
bool kosm_device_tells_ready(mtl_device *d) { return tells; }
void kosm_device_publish(mtl_device *d) {}
bool mtl_device_is_lost(mtl_device *d) { return false; }
void kosm_compute_put_pipeline(uint32_t *place, mtl_compute_pipeline_state *p) { *place = (uint32_t)((__typeof__(&kernels[0]))p - kernels); }

/* --- the rest of the driver --- */
static bool stats;
bool kk_rt_stats(void) { return stats; }
bool kk_rt_stats_gpu(void) { return false; }
bool kk_rt_plans_inline(const struct kk_rt_pipeline *p) { return false; }
VkResult
kk_alloc_bo(struct kk_device *dev, struct vk_object_base *log_obj, uint64_t size, uint64_t align, struct kk_bo **out)
{
   struct kk_bo *bo = calloc(1, sizeof(*bo));
   bo->cpu = calloc(1, size);
   bo->gpu = (uintptr_t)bo->cpu;
   *out = bo;
   return VK_SUCCESS;
}
void kk_destroy_bo(struct kk_device *dev, struct kk_bo *bo) { free(bo->cpu); free(bo); }
static uint8_t dark[1]; /* stands for a buffer that the CPU cannot read */
void *mtl_get_contents(mtl_buffer *b) { return b == (void *)dark ? NULL : (void *)b; }
static uint32_t said_left_out, said_all_the_same, counted[4];
void
mesa_log(enum mesa_log_level level, const char *tag, const char *format, ...)
{
   va_list a;
   va_start(a, format);
   char t[600];
   vsnprintf(t, sizeof(t), format, a);
   va_end(a);
   if (strstr(t, "was left out")) p_atomic_inc(&said_left_out);
   uint32_t n[4];
   if (sscanf(t, "kk: %u launches of split pipelines went on at once. The driver asked the GPU for %u with an unknown shader, %u whose kernel was not ready, %u after", n, n + 1, n + 2, n + 3) == 4) memcpy(counted, n, sizeof(n));
   if (strstr(t, "it ran all the same")) p_atomic_inc(&said_all_the_same);
   if (getenv("LOUD")) puts(t);
}
static uint8_t a_part;
mtl_command_buffer *kk_cmd_buffer_cut(struct kk_cmd_buffer *cmd) { return &a_part; }
void kosm_cmdbuf_release_stream(mtl_command_buffer *b) {}
void kk_cmd_pool_return_cmd_buf(struct kk_cmd_pool *pool, mtl_command_buffer *b) {}

/* --- memory and GPU --- */
#define UP   0x10000000ull /* the program writes there, the GPU, too */
#define GPU  0x20000000ull /* only the GPU */
#define SIZE (1u << 20)
enum op_kind { COPY, FILL, SHADER, LAUNCH };
struct op {
   enum op_kind kind;
   uint64_t src, dst, size;
   uint32_t id; /* SHADER */
   /* LAUNCH: what the step reads and writes, and the kernels in the commands */
   uint32_t tries[KK_RT_TRIES], kernel[KK_RT_TRIES], whole, expected, found, place;
   uint64_t wrong;
   struct kk_rt_split *split;
   bool cut, ran, left_out, by_shader;
   uint32_t named;
};
struct world {
   struct kk_device *dev;
   struct kk_cmd_buffer *cmd;
   uint8_t *up, *gpu, *tainted; /* a byte of tainted for each of gpu: last written by a shader */
   struct kk_buffer ub, gb;
   struct op *ops; uint32_t count;      /* of the command buffer that is recorded */
   struct op **queue; uint32_t queued, run; /* handed over, and done */
   uint64_t commits; struct { uint64_t no; uint32_t upto; } commit[100000];
   bool open;
   uint32_t asked, launches, left_out;
};
static _Thread_local struct world *now;

/* Each world has 4 GB of addresses. */
static uint8_t *at(struct world *w, uint64_t a) { a = (uint32_t)a; return a >= GPU ? w->gpu + (a - GPU) : w->up + (a - UP); }

static void
run_gpu(struct world *w, uint32_t upto)
{
   for (; w->run < upto; w->run++) {
      struct op *o = w->queue[w->run];
      switch (o->kind) {
      case COPY:
         memmove(at(w, o->dst), at(w, o->src), o->size);
         if ((uint32_t)o->dst >= GPU) memset(w->tainted + ((uint32_t)o->dst - GPU), (uint32_t)o->src >= GPU && w->tainted[(uint32_t)o->src - GPU], o->size);
         break;
      case FILL: memset(at(w, o->dst), 0x11, o->size); break;
      case SHADER: {
         const struct kk_rt_group_handle h = {.magic = KK_RT_HANDLE_MAGIC, .general_or_chit_id = o->id};
         memcpy(at(w, o->dst), &h, sizeof(h));
         memset(w->tainted + ((uint32_t)o->dst - GPU), 1, sizeof(h));
         break;
      }
      case LAUNCH: { /* choose_kernel, checked against the driver's by step.c, and the kernel behind it */
         struct kk_rt_group_handle h;
         memcpy(&h, at(w, o->dst), sizeof(h));
         const uint32_t id = h.magic == KK_RT_HANDLE_MAGIC ? h.general_or_chit_id : 0;
         const uint32_t expected = p_atomic_read(&o->expected);
         uint32_t kernel = id ? (o->cut ? ~0u : o->whole) : 0;
         for (uint32_t i = 0; i < KK_RT_TRIES; i++)
            if (id && o->tries[i] == id) { kernel = o->kernel[i]; break; }
         const bool other = id && expected && id != expected;
         if (other && kernel == ~0u) { p_atomic_set((uint32_t *)(uintptr_t)o->wrong + 1, id); kernel = 0; o->left_out = true; }
         if (other) p_atomic_set((uint32_t *)(uintptr_t)o->wrong, id);
         p_atomic_set(&o->found, id ? id : ~0u);
         o->named = kernel;
         o->by_shader = (uint32_t)o->dst >= GPU && w->tainted[(uint32_t)o->dst - GPU];
         o->id = id;
         break;
      }
      }
   }
}

/* The launches behind the steps that have run: the place is filled by now */
static void
check_launches(struct world *w)
{
   for (uint32_t i = 0; i < w->run; i++) {
      struct op *o = w->queue[i];
      if (o->kind != LAUNCH || o->ran) continue;
      o->ran = true;
      w->launches++;
      const uint32_t kernel = o->named == ~0u ? o->place : o->named;
      if (o->cut) { CHECK(o->place); p_atomic_set(&kernels[o->place].done, true); } /* the commands name it, so they waited for it */
      if (o->left_out) { w->left_out++; CHECK(o->by_shader); continue; }
      if (o->id) CHECK(kernels[kernel].raygen == o->id || kernels[kernel].raygen == WHOLE);
      if (o->id && kernels[kernel].raygen != o->id && kernels[kernel].raygen != WHOLE && getenv("LOUD")) printf("record %x kernel for %x\n", o->id, kernels[kernel].raygen);
   }
}

static void
drain(struct world *w)
{
   run_gpu(w, w->queued);
   check_launches(w);
}

bool kosm_queue_is_open(mtl_command_queue *q) { return ((struct world *)q)->open; }
uint64_t kosm_queue_last_commit(mtl_command_queue *q) { return ((struct world *)q)->commits; }
bool
kosm_queue_has_completed(mtl_command_queue *q, uint64_t no)
{
   struct world *w = (struct world *)q;
   if (w != now) return false; /* another thread's: not looked into */
   if (w->open) return false;
   for (uint32_t i = 0; i < w->commits; i++)
      if (w->commit[i].no == no) return w->run >= w->commit[i].upto;
   return true;
}

/* --- the program --- */
static uint32_t code = 7;
static struct vk_pipeline_layout layout = {.ref_cnt = 1};

static struct kk_device *
device(void)
{
   setenv("KK_KOSM_RT_SPLIT", "4", 1);
   struct kk_device *dev = calloc(1, sizeof(*dev));
   dev->vk.enabled_features.rayTracingPipeline = true;
   kk_rt_tables_init(dev);
   kk_rt_split_init(dev);
   CHECK(dev->rt.tables && dev->rt.kernels);
   return dev;
}

static struct world *
world(struct kk_device *dev, uint64_t base)
{
   struct world *w = calloc(1, sizeof(*w));
   w->dev = dev;
   w->cmd = calloc(1, sizeof(*w->cmd));
   w->cmd->vk.base.device = &dev->vk;
   w->up = calloc(1, SIZE), w->gpu = calloc(1, SIZE), w->tainted = calloc(1, SIZE);
   w->ub.vk.device_address = UP + base, w->ub.vk.size = SIZE, w->ub.metal.handle = w->up;
   w->gb.vk.device_address = GPU + base, w->gb.vk.size = SIZE, w->gb.metal.handle = (void *)dark;
   kk_rt_tables_note_buffer(dev, &w->ub);
   kk_rt_tables_note_buffer(dev, &w->gb);
   w->ops = calloc(4096, sizeof(*w->ops));
   w->queue = calloc(400000, sizeof(*w->queue));
   now = w;
   return w;
}

static struct kk_rt_known_shader *
shader(uint32_t id)
{
   struct kk_rt_known_shader *s = calloc(1, sizeof(*s));
   s->id = id, s->nir = &code, s->nir_size = 300 << 10; /* a large pipeline's */
   s->reach = KK_RT_REACHES_TRACE | KK_RT_REACHES_CHIT;
   return s;
}

/* Ray generation shaders first to first + raygens, and hit shaders */
static struct kk_rt_split *
pipeline(struct kk_device *dev, uint32_t first, uint32_t raygens, uint32_t hits)
{
   static struct kk_rt_known_shader *known[4096];
   struct kk_rt_stage *stages = calloc(raygens + hits, sizeof(*stages));
   struct kk_rt_group group = {.general_or_chit = 0, .anyhit = VK_SHADER_UNUSED_KHR, .isec = VK_SHADER_UNUSED_KHR};
   static uint32_t cookie;
   struct kk_rt_pipeline p = {.stage_count = raygens + hits, .group_count = 1, .stages = stages, .groups = &group, .max_recursion_depth = 1, .pipeline_cookie = ++cookie};
   for (uint32_t i = 0; i < p.stage_count; i++) {
      const uint32_t id = i < raygens ? first + i : 2000 + i - raygens;
      if (!known[id]) known[id] = shader(id);
      stages[i].known = known[id], stages[i].shader_id = id;
      stages[i].stage = i < raygens ? MESA_SHADER_RAYGEN : MESA_SHADER_CLOSEST_HIT;
      if (i < raygens) kk_rt_tables_note_raygen(dev, id);
   }
   CHECK(kk_rt_split_wanted(dev, &p) == (raygens > 1));
   struct kk_rt_split *split = NULL;
   CHECK(kk_rt_split_create(dev, &p, &layout, 0, &split) == VK_SUCCESS);
   free(stages);
   return split;
}

static struct op *add(struct world *w, struct op o) { assert(w->count < 4096); w->ops[w->count] = o; return &w->ops[w->count++]; }
static void put(struct world *w, uint64_t a, uint32_t id) { const struct kk_rt_group_handle h = {.magic = KK_RT_HANDLE_MAGIC, .general_or_chit_id = id}; memcpy(at(w, a), &h, sizeof(h)); }
static void copy(struct world *w, uint64_t src, uint64_t dst, uint64_t size) { kk_rt_tables_note_copy(w->cmd, src, dst, size); add(w, (struct op){COPY, src, dst, size}); }
static void fill(struct world *w, uint64_t dst, uint64_t size) { kk_rt_tables_note_copy(w->cmd, 0, dst, size); add(w, (struct op){FILL, 0, dst, size}); }
static void by_shader(struct world *w, uint64_t dst, uint32_t id) { add(w, (struct op){SHADER, 0, dst, 32, id}); }

/* As kk_rt_trace_indirect */
static bool
launch(struct world *w, struct kk_rt_split *split, uint64_t record, bool may_cut)
{
   struct kk_rt_kernel_set set;
   check_launches(w); /* the places of all before are filled */
   if (!kk_rt_split_kernels(split, may_cut, &set)) return false;
   struct kk_rt_pipeline p = {.pipeline_cookie = split->cookie, .stage_count = split->stage_count};
   CHECK(!kk_rt_tables_note_launch(w->cmd, &p, record));
   struct op *o = add(w, (struct op){LAUNCH, 0, record, 32});
   o->split = split, o->wrong = set.wrong_addr;
   CHECK(o->wrong);
   for (uint32_t i = 0; i < KK_RT_TRIES; i++) {
      o->tries[i] = set.tries[i];
      if (!set.kernels[i]) continue;
      kosm_compute_put_pipeline(&o->kernel[i], set.kernels[i]);
      CHECK(tells ? compiled(o->kernel[i]) : p_atomic_read(&kernels[o->kernel[i]].done)); /* nobody waits for one beside the launch's own */
   }
   if (set.whole) {
      kosm_compute_put_pipeline(&o->whole, set.whole);
   } else {
      o->cut = true;
      struct kk_rt_cut *cut = kk_rt_cut_add(w->cmd, split, &o->found, &o->expected, (void *)&kernels[0]);
      cut->place = &o->place;
      cut->idle = (void *)&kernels[KERNELS - 1];
   }
   return true;
}

static void
hand_over(struct world *w, struct op *ops, uint32_t from, uint32_t to)
{
   for (uint32_t i = from; i < to; i++) w->queue[w->queued++] = &ops[i];
   w->commit[w->commits].no = w->commits + 1, w->commit[w->commits].upto = w->queued;
   w->commits++;
}

/* As kk_queue_submit_now and commit_cuts. A part ends behind the step, which is with the launch in one op here: only the place is read later. */
static void
submit(struct world *w)
{
   struct kk_cmd_buffer *cmd = w->cmd;
   struct op *ops = w->ops;
   kk_rt_split_heed(w->dev);
   kk_rt_tables_submit(cmd);
   kk_rt_cuts_expect(cmd);
   uint32_t done = 0, i = 0;
   util_dynarray_foreach(&cmd->rt_cuts, struct kk_rt_cut, cut) {
      while (!(ops[i].kind == LAUNCH && ops[i].cut)) i++;
      const bool placed = kk_rt_cut_place(w->dev, (void *)w, cut);
      i++;
      if (placed) { CHECK(*cut->place); continue; }
      hand_over(w, ops, done, i);
      done = i;
      w->asked++;
      if (!w->open) run_gpu(w, w->queued);
      CHECK(kk_rt_cut_close(w->dev, (void *)w, cut));
      kk_rt_tables_learn(cmd, cut->launch, p_atomic_read(cut->found));
   }
   hand_over(w, ops, done, w->count);
   kk_rt_cuts_committed(cmd, (void *)w);
   cmd->submitted = true;
}

static void
next(struct world *w)
{
   kk_rt_cuts_forget(w->cmd, false);
   kk_rt_tables_forget_cmd(w->cmd, false);
   w->cmd->submitted = false;
   w->ops = calloc(4096, sizeof(*w->ops)); /* the old ones are the GPU's */
   w->count = 0;
}

static void go(struct world *w) { submit(w); next(w); }
static void compiler_rests(struct world *w) { util_queue_finish(&w->dev->rt.kernels->queue); os_time_sleep(compile_ns / 1000 + 200); }

static uint32_t s = 1;
static uint32_t rnd(uint32_t n) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s % n; }

/* Frames of an engine: a table for each, new, copied to a place that changes */
static void
frames(struct world *w, struct kk_rt_split *p, uint32_t first, uint32_t launched, uint32_t n)
{
   for (uint32_t f = 0; f < n; f++) {
      const uint64_t slot = (f % 7) * 0x4000, table = GPU + 0x1000 + slot;
      if (f % 7 == 0) drain(w); /* the program writes its memory again */
      for (uint32_t i = 0; i < 100; i++) put(w, UP + slot + i * 64, first + i % 40);
      copy(w, UP + slot, table, 100 * 64);
      for (uint32_t i = 0; i < launched; i++) launch(w, p, table + i * 64, true);
      go(w);
   }
}

static void
engine(void)
{
   struct kk_device *dev = device();
   struct world *w = world(dev, 0);
   struct kk_rt_split *p = pipeline(dev, 100, 40, 50);
   frames(w, p, 100, 8, 1);
   CHECK(w->asked <= 8);
   compiler_rests(w);
   w->asked = 0;
   frames(w, p, 100, 8, 40);
   CHECK(w->asked == 0);
   /* A place more: the same shaders in a new pipeline, made ahead */
   struct kk_rt_split *q = pipeline(dev, 100, 40, 51);
   compiler_rests(w);
   frames(w, q, 100, 8, 20);
   CHECK(w->asked == 0);
   /* More shaders than a launch can be offered */
   frames(w, q, 100, 30, 1);
   compiler_rests(w);
   w->asked = 0;
   frames(w, q, 100, 30, 20);
   CHECK(w->asked == 0);
   drain(w);
   CHECK(w->launches == 1 * 8 + 40 * 8 + 20 * 8 + 21 * 30 && !w->left_out && wholes == 0);

   /* One table for many frames, and it is written over by something else */
   put(w, UP, 105);
   copy(w, UP, GPU, 64);
   go(w);
   for (uint32_t i = 0; i < 5; i++) launch(w, q, GPU, true), go(w);
   CHECK(w->asked == 0);
   copy(w, GPU, GPU + 0x3000, 64), launch(w, q, GPU + 0x3000, true), go(w); /* moved by the GPU */
   CHECK(w->asked == 0);
   fill(w, GPU + 8, 4);
   launch(w, q, GPU, true), go(w);
   CHECK(w->asked == 1);

   /* A table far into a copy that begins with something else: asked once, and
    * known when the next one comes to the same place */
   drain(w);
   memset(w->up, 0x33, 0x40000);
   put(w, UP + 0x20000, 107);
   w->asked = 0;
   for (uint32_t i = 0; i < 6; i++) copy(w, UP, GPU + 0x40000, 0x30000), launch(w, q, GPU + 0x60000, true), go(w);
   CHECK(w->asked == 1);
   /* The same, copied once: believed after the GPU has said it three times */
   copy(w, UP + 0x100, GPU + 0x80000, 0x30000), go(w);
   w->asked = 0;
   for (uint32_t i = 0; i < 9; i++) launch(w, q, GPU + 0x80000 + 0x1ff00, true), go(w);
   CHECK(w->asked == 3);
   /* The buffer goes, and what came to be there with the next one is not known */
   kk_rt_tables_forget_buffer(dev, &w->gb);
   kk_rt_tables_note_buffer(dev, &w->gb);
   w->asked = 0;
   launch(w, q, GPU + 0x80000 + 0x1ff00, true), go(w);
   CHECK(w->asked == 1);
   /* In the program's own memory, written between recording and submission */
   drain(w);
   put(w, UP + 64, 101);
   w->asked = 0;
   launch(w, q, UP + 64, true);
   put(w, UP + 64, 102);
   go(w);
   CHECK(w->asked == 0);
   drain(w);
   /* The same commands again, with another record */
   copy(w, UP + 64, GPU, 64), launch(w, q, GPU, true);
   submit(w), drain(w);
   put(w, UP + 64, 103);
   for (uint32_t i = 0; i < w->count; i++) w->ops[i].ran = false;
   submit(w), drain(w);
   CHECK(w->ops[1].id == 103 && w->asked == 0);
   next(w);
   CHECK(!w->left_out && wholes == 0 && !said_left_out);
}

/* Everything in any order, but no shader that writes records */
static void
anything(void)
{
   struct kk_device *dev = device();
   struct world *w = world(dev, 0);
   struct kk_rt_split *p[3] = {pipeline(dev, 100, 40, 5), pipeline(dev, 120, 30, 6), pipeline(dev, 100, 60, 7)};
   for (uint32_t round = 0; round < 3000; round++) {
      if (!rnd(6)) {
         drain(w);
         for (uint32_t i = rnd(60); i > 0; i--) {
            const uint64_t a = UP + 32 * rnd(512);
            if (rnd(5)) put(w, a, 100 + rnd(60)); else memset(at(w, a), rnd(256), 32);
         }
      }
      for (uint32_t i = 1 + rnd(12); i > 0; i--) {
         const uint64_t a = 32 * rnd(512), b = 32 * rnd(512), size = rnd(3) ? 32 * (1 + rnd(64)) : 1 + rnd(3000);
         switch (rnd(8)) {
         case 0: case 1: copy(w, UP + a, GPU + b, size); break;
         case 2: copy(w, GPU + a, GPU + b, size); break;
         case 3: if (!rnd(4)) fill(w, GPU + b + rnd(32), 1 + rnd(200)); break;
         default: launch(w, p[rnd(3)], (rnd(5) ? GPU : UP) + a, true);
         }
      }
      go(w);
      if (!rnd(9)) drain(w);
      if (round == 1500) kk_rt_tables_forget_buffer(dev, &w->gb), kk_rt_tables_note_buffer(dev, &w->gb);
   }
   drain(w);
   printf("any order: %u launches, asked %u times, %u left out\n", w->launches, w->asked, w->left_out);
   CHECK(w->launches > 9000 && w->asked < w->launches && !w->left_out);
}

/* The CPU is wrong: a shader puts another record where a copy wrote one */
static void
wrong(void)
{
   struct kk_device *dev = device();
   struct world *w = world(dev, 0);
   struct kk_rt_split *p[8];
   for (uint32_t i = 0; i < 8; i++) p[i] = pipeline(dev, 100, 40, 10 + i);
   compile_ns = 0;
   said_left_out = said_all_the_same = 0;
   uint32_t asked_all = 0;
   const uint32_t whole_before = wholes;
   for (uint32_t i = 0; i < 8; i++) {
      put(w, UP, 101 + i);
      copy(w, UP, GPU, 64), launch(w, p[i], GPU, true), go(w), drain(w);
      compiler_rests(w);
      launch(w, p[i], GPU, true), go(w), drain(w); /* and its kernel has run */
      const uint32_t left = w->left_out, asked = w->asked;
      by_shader(w, GPU, 120 + i);
      launch(w, p[i], GPU, true), go(w);
      launch(w, p[i], GPU, true), go(w); /* handed over before the first has run */
      drain(w);
      if (i < KK_RT_WRONG_MOST) {
         CHECK(w->left_out == left + 2 && w->asked == asked);
      } else {
         CHECK(w->left_out == left && w->asked == asked + 2); /* no pipeline is trusted now */
         asked_all++;
      }
      /* From now on each launch has its kernel, whatever shaders do */
      const uint32_t before = w->asked;
      for (uint32_t k = 0; k < 10; k++) by_shader(w, GPU, 100 + k), launch(w, p[i], GPU, true), go(w);
      drain(w);
      CHECK(w->left_out == left + (i < KK_RT_WRONG_MOST ? 2 : 0) && w->asked == before + 10);
   }
   CHECK(said_left_out >= KK_RT_WRONG_MOST && asked_all == 4 && wholes == whole_before);

   /* Another shader than expected, but one that was offered: it runs, and is told */
   struct kk_device *dev2 = device();
   w = world(dev2, 0);
   struct kk_rt_split *q = pipeline(dev2, 100, 40, 30);
   for (uint32_t i = 0; i < 3; i++) {
      for (uint32_t k = 0; k < 2; k++) put(w, UP + 64 * k, 101 + k);
      copy(w, UP, GPU, 128);
      for (uint32_t k = 0; k < 2; k++) launch(w, q, GPU + 64 * k, true);
      go(w), drain(w), compiler_rests(w);
   }
   by_shader(w, GPU, 102);
   w->asked = 0;
   launch(w, q, GPU, true), go(w), drain(w);
   kk_rt_split_heed(dev2);
   CHECK(!w->left_out && !w->asked && said_all_the_same == 1);
   compile_ns = 300000;
}

/* A queue that waits for a signal nobody has sent: the GPU cannot be asked */
static void
open_queue(void)
{
   struct kk_device *dev = device();
   struct world *w = world(dev, 0);
   struct kk_rt_split *p = pipeline(dev, 100, 40, 40);
   const uint32_t before = wholes;
   compile_ns = 20000000;
   put(w, UP, 101);
   w->open = true;
   launch(w, p, UP, true), go(w); /* known, and its kernel is not made yet */
   CHECK(wholes == before && !w->asked);
   launch(w, p, GPU + 512, true), go(w); /* not known */
   CHECK(wholes == before + 1 && w->asked == 1);
   /* The record names a shader of another pipeline: no kernel of this one is for it */
   (void)pipeline(dev, 200, 40, 42);
   put(w, UP + 64, 205);
   const uint32_t kernels_before = built;
   launch(w, p, UP + 64, true), go(w);
   /* The one of all is there for a helper that does not tell. */
   const uint32_t asked = tells ? 2 : 1;
   CHECK(w->asked == asked && built == kernels_before && wholes == before + 1);
   w->open = false;
   drain(w);
   /* Commands that must not be cut have the one of all shaders */
   struct kk_rt_split *q = pipeline(dev, 100, 40, 41);
   launch(w, q, UP, false), go(w), drain(w);
   CHECK(wholes == before + 2 && w->asked == asked && w->launches == 4);
   compile_ns = 300000;
}

/* Queues that have a thread each: tables of their own, the same shaders */
struct queue_thread { struct kk_device *dev; struct kk_rt_split **p; uint64_t base; };
static int
one_queue(void *data)
{
   const struct queue_thread *t = data;
   struct world *w = world(t->dev, t->base);
   for (uint32_t f = 0; f < 200; f++) {
      const uint64_t a = t->base + UP + (f % 16) * 4096, b = t->base + GPU + (f % 5) * 4096;
      if (f % 16 == 0) drain(w);
      for (uint32_t i = 0; i < 6; i++) put(w, a + 64 * i, 100 + (f / 20 + i) % 40);
      copy(w, a, b, 6 * 64);
      for (uint32_t i = 0; i < 6; i++) launch(w, t->p[f / 50 % 2], b + 64 * i, true);
      go(w);
   }
   drain(w);
   CHECK(w->launches == 1200 && !w->left_out && w->asked < 300);
   kk_rt_tables_forget_buffer(t->dev, &w->ub);
   kk_rt_tables_forget_buffer(t->dev, &w->gb);
   return 0;
}

static void
queues(void)
{
   struct kk_device *dev = device();
   struct kk_rt_split *p[2] = {pipeline(dev, 100, 40, 60), pipeline(dev, 100, 40, 61)};
   struct queue_thread q[4];
   thrd_t t[4];
   for (uint32_t i = 0; i < 4; i++) {
      q[i] = (struct queue_thread){dev, p, (uint64_t)i << 32};
      thrd_create(&t[i], one_queue, &q[i]);
   }
   for (uint32_t i = 0; i < 4; i++) thrd_join(t[i], NULL);
   kk_rt_split_unref(p[0]), kk_rt_split_unref(p[1]);
   kk_rt_split_finish(dev);
   kk_rt_tables_finish(dev);
}

/* What the statistics count */
static void
counts(void)
{
   struct kk_device *dev = device();
   struct world *w = world(dev, 0);
   struct kk_rt_split *p = pipeline(dev, 100, 40, 70);
   stats = true;
   dev->rt.tables->found = calloc(1, sizeof(struct kk_bo)), dev->rt.tables->found->cpu = calloc(1, 4);
   put(w, UP, 101);
   launch(w, p, UP, true), go(w); /* its kernel is not there */
   compiler_rests(w);
   launch(w, p, UP, true), launch(w, p, UP, true), go(w);
   launch(w, p, GPU, true), go(w), drain(w); /* nobody knows */
   put(w, UP + 64, 102);
   copy(w, UP, GPU, 64), launch(w, p, GPU, true), go(w), drain(w);
   by_shader(w, GPU, 110), launch(w, p, GPU, true), go(w), drain(w);
   launch(w, p, UP, true), go(w);
   kk_rt_split_unref(p);
   kk_rt_split_finish(dev);
   CHECK(counted[0] == 4 && counted[1] == 1 && counted[2] == 1 && counted[3] == 1);
   kk_rt_tables_finish(dev);
   stats = false;
}

static void
nothing_followed(void)
{
   /* A program without ray tracing: copies leave no trace */
   struct kk_device *dev = device();
   struct world *w = world(dev, 0);
   kk_rt_tables_note_copy(w->cmd, UP, GPU, 4096);
   CHECK(!w->cmd->rt_copies.size && !dev->rt.tables->pool);
   kk_rt_tables_submit(w->cmd);
   CHECK(dev->rt.tables->followed == 0);
   kk_rt_split_finish(dev);
   kk_rt_tables_finish(dev);
}

int
main(int argc, char **argv)
{
   const char *only = argc > 2 ? argv[2] : "";
#define RUN(f) if (!*only || !strcmp(only, #f)) f()
   tells = argc > 1 && !strcmp(argv[1], "tells");
   RUN(engine);
   RUN(anything);
   RUN(wrong);
   RUN(open_queue);
   RUN(queues);
   RUN(counts);
   RUN(nothing_followed);
   printf("%s, %d checks, a helper that %s\n", bad ? "FAIL" : "PASS", checks, tells ? "tells when a kernel is ready" : "does not tell");
   return bad != 0;
}
