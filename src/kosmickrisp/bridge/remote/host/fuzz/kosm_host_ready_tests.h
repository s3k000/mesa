/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * KOSM_CP_TELL (kosm_host_ready.h): what stands in a pipeline's value slot, and when.
 * Compiles, and gives the GPU nothing to do. Part of kosm_host_fuzz.c.
 */
#define RY_CTX 43u
#define RY_GPA (768ull << 20)

static uint32_t ry_serial = 5000;

static struct kosm_value_slot *
ry_slot(struct kh_ctx *c, uint32_t id)
{
   return (struct kosm_value_slot *)(c->block + c->values_offset) + id;
}

/* a kernel unlike all before: library id, function id + 1; Metal takes only void ones */
static void
ry_kernel(uint32_t id, const char *type)
{
   static uint32_t number;
   number++;
   char text[300];
   snprintf(text, sizeof(text),
            "#include <metal_stdlib>\nusing namespace metal;\nkernel %s one(device uint *o [[buffer(0)]], "
            "uint i [[thread_position_in_grid]]) { o[i] = i * %uu + %uu; }\n", type, number * 7919 + (uint32_t)getpid(), number);
   pipe_submit_msl(RY_CTX, 4096 + (number % 64) * 512, id, id + 1, "one", text);
}

static uint32_t
ry_ask_as(uint32_t id, uint32_t function, uint32_t arg)
{
   const struct kosm_create_compute_pipeline_tell r = {
      .base = {.hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE, KOSM_WORDS(r), arg),
               .id = id, .function = function, .max_threads = 64},
      .serial = ++ry_serial,
   };
   rput(RY_CTX, &r, sizeof(r));
   return r.serial;
}

static uint32_t
ry_ask(uint32_t id, uint32_t function)
{
   return ry_ask_as(id, function, KOSM_CP_TELL);
}

/* What a guest that knows KOSM_CP_LATER sends, to a helper of before it, too. */
static void
ry_later(struct kh_ctx *c)
{
   const bool bit = H->dp->caps.features2 & KOSM_FEATURE2_PIPELINE_LATER;
   for (uint32_t later = 0; later < 2; later++) {
      const uint32_t id = 290 + later;
      ry_kernel(160 + later * 2, "void");
      const uint32_t s = ry_ask_as(id, 161 + later * 2, KOSM_CP_TELL | (later && bit ? KOSM_CP_LATER : 0));
      WAIT("the word of a pipeline for later", ctx_dead(c) || ld32(&ry_slot(c, id)->serial) == s);
      if (ctx_dead(c) || ry_slot(c, id)->value != 1 || ry_slot(c, id)->status)
         fail("ready: a pipeline for later is not built");
   }
   printf("ready: also for later (%s)\n", bit ? "with its bit" : "the helper does not know it");
}

static void
ry_texture(uint32_t id, uint32_t serial)
{
   const struct kosm_create_texture t = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(t), 0), .id = id, .serial = serial,
      .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8, .width = 64, .height = 64, .depth = 1,
      .layers = 1, .levels = 1, .samples = 1, .usage = 5, .memory = {KOSM_REGION_PRIVATE, 0}};
   rput(RY_CTX, &t, sizeof(t));
}

static void
ry_destroy(uint32_t id)
{
   const uint32_t r[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), id};
   rput(RY_CTX, r, sizeof(r));
}

static uint64_t
ry_ended(void)
{
   struct kosm_host_pipeline_stats s;
   kosm_host_pipelines_stats(H->pipelines, &s);
   return s.built + s.refused;
}

/* Asks for a pipeline of a new kernel and waits until its build is under way: it takes `ms`. */
static void
ry_slow(struct kh_ctx *c, uint32_t id, uint32_t kernel, uint32_t ms)
{
   struct kosm_host_pipeline_stats s;
   kosm_host_pipelines_stats(H->pipelines, &s);
   const uint64_t queued = s.queued;
   ry_kernel(kernel, "void");
   kosm_host_pipeline_test_hold_ms = ms;
   ry_ask(id, kernel + 1);
   WAIT("a build", ctx_dead(c) || (kosm_host_pipelines_stats(H->pipelines, &s), s.queued > queued));
}

/* A guest that has two values written into one slot gets one of them or a mix, and harms nobody.
 * For the thread sanitizer. */
static void
ry_one_slot(struct kh_ctx *c)
{
   for (uint32_t i = 0; i < 20; i++) {
      ry_ask(300 + i, 101);
      for (const uint64_t end = now_ns() + 4000000; now_ns() < end;) {
         const struct kosm_query_geometry_sizes r = {
            .hdr = KOSM_HDR(KOSM_OP_QUERY_AS_SIZES, KOSM_WORDS(r), KOSM_AS_TRIANGLES),
            .slot = 300 + i, .serial = ++ry_serial, .count = 1};
         rput(RY_CTX, &r, sizeof(r));
         ctx_read(RY_CTX);
      }
   }
   if (ctx_dead(c))
      fail("ready: refused for a slot used twice");
   puts("ready: one slot for two");
}

/* A record the helper must not take. */
static void
ry_refused(const char *what, uint32_t words, uint32_t arg, uint32_t id, uint32_t serial, uint32_t pad, uint32_t err)
{
   struct kh_ctx *c = ctx_open_at(RY_CTX, RY_GPA, ++ry_serial, 256u << 10);
   ry_kernel(100, "void");
   const struct kosm_create_compute_pipeline_tell r = {
      .base = {.hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE, words, arg), .id = id, .function = 101},
      .serial = serial, .pad = pad};
   rput(RY_CTX, &r, words * 4);
   WAIT("the refusal", ctx_dead(c) || ld(&c->hdr->ring_tail) == hc[RY_CTX].head);
   printf("ready: %s: %s\n", what, ctx_dead(c) ? "refused" : "TAKEN");
   if (!ctx_dead(c))
      fail("ready: a wrong record was taken");
   if (c->hdr->error != err)
      fail("ready: refused with another error");
   ctx_close_at(RY_CTX, ry_serial);
}

/* A function that makes the context be refused, found out only after the pipeline was asked for. */
static void
ry_bad_function(const char *what, const char *name)
{
   const uint32_t open = ++ry_serial;
   struct kh_ctx *c = ctx_open_at(RY_CTX, RY_GPA, open, 256u << 10);
   char text[200];
   snprintf(text, sizeof(text), "#include <metal_stdlib>\nusing namespace metal;\n"
            "vertex float4 vs(uint i [[vertex_id]]) { return float4(i, %u, 0, 1); }\n", open);
   kh_pipe_async_test_hold_ms = 100;
   pipe_submit_msl(RY_CTX, 4096, 100, 101, name, text);
   ry_ask(270, 101);
   WAIT("the refusal", ctx_dead(c));
   WAIT("the end of its jobs", !atomic_load(&c->pending_compiles));
   kh_pipe_async_test_hold_ms = 0;
   usleep(50000);
   const struct kosm_value_slot *s = ry_slot(c, 270);
   if (s->serial || s->value || s->status)
      fail("ready: a refused context got an answer");
   printf("ready: %s: refused, and no answer\n", what);
   ctx_close_at(RY_CTX, open);
}

/* All ways there are for ids to change hands while builds end. */
static void
ry_storm(struct kh_ctx *c, uint32_t rounds)
{
   enum { IDS = 24 };
   uint32_t serial[IDS] = {0};
   bool texture[IDS] = {false};
   uint32_t seed = 1, kinds[3] = {0};
   for (uint32_t n = 0; n < rounds; n++) {
      seed = seed * 1664525u + 1013904223u;
      const uint32_t i = (seed >> 8) % IDS, id = 400 + i;
      if (serial[i]) {
         /* what stands there is this object's or not there yet, never an older one's again */
         if (texture[i]) {
            ctx_read(RY_CTX);
            if (ld32(&ry_slot(c, id)->serial) != serial[i])
               fail("ready: a texture's slot has another's word");
         }
         ry_destroy(id);
      }
      texture[i] = (seed >> 16) & 1;
      if (texture[i]) {
         serial[i] = ++ry_serial;
         ry_texture(id, serial[i]);
      } else {
         const uint32_t k = 500 + (seed >> 20) % 8 * 2;
         serial[i] = ry_ask(id, k + 1);
      }
      kinds[texture[i]]++;
      if (n % 64 == 63) /* new kernels, so that there is something to build */
         for (uint32_t k = 500; k < 516; k += 2) {
            const uint32_t gone[3] = {KOSM_HDR(KOSM_OP_DESTROY, 3, 2), k, k + 1};
            rput(RY_CTX, gone, sizeof(gone));
            ry_kernel(k, "void");
         }
   }
   for (uint32_t i = 0; i < IDS; i++) {
      if (serial[i])
         WAIT("the last words", ctx_dead(c) || ld32(&ry_slot(c, 400 + i)->serial) == serial[i]);
      if (serial[i] && !texture[i] && (ry_slot(c, 400 + i)->value != 1 || ry_slot(c, 400 + i)->status))
         fail("ready: a pipeline of the storm is not built");
   }
   if (ctx_dead(c))
      fail("ready: refused in the storm");
   printf("ready: %u pipelines and %u textures took turns at %u ids\n", kinds[0], kinds[1], IDS);
}

static int
test_ready(void)
{
   start_helper(false);
   if (!(H->dp->caps.features2 & KOSM_FEATURE2_PIPELINE_READY))
      fail("ready: no bit");
   test_rt_caps(); /* the other bits beside it */
   const uint32_t open = ++ry_serial;
   struct kh_ctx *c = ctx_open_at(RY_CTX, RY_GPA, open, 256u << 10);

   /* built, not before a wait would be over; also what is known already */
   for (uint32_t again = 0; again < 2; again++) {
      const uint32_t id = 200 + again;
      if (!again)
         ry_kernel(100, "void");
      const uint32_t s = ry_ask(id, 101);
      WAIT("the word of a pipeline", ctx_dead(c) || ld32(&ry_slot(c, id)->serial) == s);
      struct kh_obj *o = kh_obj_get(c, id, KH_COMPUTE_PIPELINE);
      if (!o || atomic_load(&o->state) != KH_OBJ_READY || !o->pl || !kosm_host_pipeline_ready(o->pl))
         fail("ready: said too early");
      if (ry_slot(c, id)->value != 1 || ry_slot(c, id)->status || !kosm_host_pipeline_get(o->pl))
         fail("ready: a built pipeline is not said to be");
   }
   puts("ready: built, and built again");

   /* refused by Metal: it does not take the library */
   ry_kernel(110, "nothing");
   uint32_t s = ry_ask(210, 111);
   WAIT("the word of a refused pipeline", ctx_dead(c) || ld32(&ry_slot(c, 210)->serial) == s);
   if (ctx_dead(c) || ry_slot(c, 210)->value || ry_slot(c, 210)->status != KOSM_ERR_METAL)
      fail("ready: a refused pipeline is said to be built");
   puts("ready: refused");

   /* the record of old: nothing is written */
   pipe_submit_compute(RY_CTX, 220, 101);
   ctx_read(RY_CTX);
   struct kh_obj *old = kh_obj_get(c, 220, KH_COMPUTE_PIPELINE);
   WAIT("the pipeline of old", atomic_load(&old->state) == KH_OBJ_READY && kosm_host_pipeline_ready(old->pl));
   usleep(50000);
   if (ry_slot(c, 220)->serial || ry_slot(c, 220)->value)
      fail("ready: said unasked");
   puts("ready: nothing without the asking");

   /* destroyed while it is built, and the id is a texture's when the build ends */
   for (uint32_t early = 0; early < 2; early++) {
      const uint32_t id = 230 + early;
      ry_kernel(120 + early * 2, "void");
      kosm_host_pipeline_test_hold_ms = 400;
      /* early: the function is not there yet either, and the pipeline waits for it */
      kh_pipe_async_test_hold_ms = early ? 200 : 0;
      const uint64_t before = ry_ended();
      if (!early)
         ctx_read(RY_CTX);
      ry_ask(id, 121 + early * 2);
      if (!early)
         usleep(100000);
      ry_destroy(id);
      const uint32_t serial = ++ry_serial;
      ry_texture(id, serial);
      WAIT("the texture's word", ctx_dead(c) || ld32(&ry_slot(c, id)->serial) == serial);
      const struct kosm_value_slot texture = *ry_slot(c, id);
      if (ry_ended() != before)
         fail("ready: the build ended too early (test broken)");
      WAIT("the end of the build", ry_ended() > before);
      kosm_host_pipeline_test_hold_ms = 0;
      kh_pipe_async_test_hold_ms = 0;
      usleep(100000);
      if (memcmp(ry_slot(c, id), &texture, sizeof(texture)) || !texture.value || texture.status)
         fail("ready: a late build wrote over a texture's resource id");
   }
   puts("ready: a late build leaves the id's next owner alone");

   ry_later(c);
   ry_one_slot(c);
   for (uint32_t k = 500; k < 516; k += 2)
      ry_kernel(k, "void");
   ry_storm(c, 1500);

   /* the context goes, and the same index comes again, before the build ends */
   const uint64_t before = ry_ended();
   ry_slow(c, 240, 130, 400);
   ctx_close_at(RY_CTX, open);
   const uint32_t open2 = ++ry_serial;
   c = ctx_open_at(RY_CTX, RY_GPA, open2, 256u << 10);
   WAIT("the end of the build", ry_ended() > before);
   kosm_host_pipeline_test_hold_ms = 0;
   usleep(100000);
   if (ry_slot(c, 240)->serial || ry_slot(c, 240)->value)
      fail("ready: said to the next context");
   ctx_close_at(RY_CTX, open2);
   puts("ready: a closed context hears nothing");

   const uint32_t words = KOSM_WORDS(struct kosm_create_compute_pipeline_tell);
   ry_refused("serial 0", words, KOSM_CP_TELL, 250, 0, 0, KOSM_ERR_RANGE);
   ry_refused("something in pad", words, KOSM_CP_TELL, 250, 1, 1, KOSM_ERR_OP);
   ry_refused("the short record", words - 2, KOSM_CP_TELL, 250, 1, 0, KOSM_ERR_OP);
   ry_refused("the long record without the asking", words, 0, 250, 1, 0, KOSM_ERR_OP);
   ry_refused("later without the asking", words - 2, 2, 250, 1, 0, KOSM_ERR_OP);
   ry_refused("the same with the long record", words, 2, 250, 1, 0, KOSM_ERR_OP);
   ry_refused("another arg", words, 4 | KOSM_CP_TELL, 250, 1, 0, KOSM_ERR_OP);
   ry_refused("an id without a slot", words, KOSM_CP_TELL, 1024, 1, 0, KOSM_ERR_ID);

   ry_bad_function("a function that is not there", "nothing");
   ry_bad_function("a function that is no kernel", "vs");

   /* the helper ends while one is built */
   c = ctx_open_at(RY_CTX, RY_GPA, ++ry_serial, 256u << 10);
   ry_slow(c, 260, 140, 300);
   kosm_host_stop(H);
   puts("PASS ready");
   return 0;
}

/* The word of a finished build is on its way, up to the interrupt, when the host stops and a commit
 * never ends: such a context is kept as it is, but nothing of it may use the host any more. */
static _Atomic int ry_in_irq;          /* 1 inside, 2 left */
static _Atomic bool ry_stopped, ry_late;

static void
ry_slow_irq(void *user)
{
   int before = 0;
   if (!atomic_compare_exchange_strong(&ry_in_irq, &before, 1))
      return;
   for (uint32_t i = 0; i < 50 && !atomic_load(&ry_stopped); i++)
      usleep(100000);
   atomic_store(&ry_late, atomic_load(&ry_stopped));
   atomic_store(&ry_in_irq, 2);
}

static int
test_ready_stop(void)
{
   start_helper(false);
   struct kh_ctx *c = ctx_open_at(RY_CTX, RY_GPA, ++ry_serial, 256u << 10);
   ry_slow(c, 280, 150, 200);
   c->q[0].handed++; /* the commit that never ends */
   H->cfg.raise_irq = ry_slow_irq;
   atomic_store((_Atomic uint32_t *)&kb->irq_state, KOSM_IRQ_ARMED);
   atomic_store((_Atomic uint32_t *)&kb->ctx_wait[RY_CTX], KOSM_WAIT_VALUE);
   WAIT("the word's interrupt", atomic_load(&ry_in_irq));
   kosm_host_stop(H);
   atomic_store(&ry_stopped, true);
   while (atomic_load(&ry_in_irq) != 2)
      usleep(1000);
   if (atomic_load(&ry_late))
      fail("ready-stop: the host was gone while a pipeline's word still used it");
   puts("PASS ready-stop");
   return 0;
}
