/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * KOSM_FEATURE2_PROGRESS: what a guest sees while a build takes long. Compiles, and gives the GPU
 * nothing to do. Part of kosm_host_fuzz.c, after kosm_host_ready_tests.h.
 */
#define PR_HOLD 1500u /* ms: a build that takes long, also for a sanitizer */

static _Atomic bool pr_watching;

/* Both numbers only grow, and encoded is never behind consumed. */
static void *
pr_watch(void *arg)
{
   struct kosm_ctx_header *h = arg;
   uint64_t encoded = 0, builds = 0;
   while (atomic_load(&pr_watching)) {
      const uint64_t c = ld(&h->consumed), e = ld(&h->encoded), b = ld(&H->dp->builds_done);
      if (e < c || e < encoded || b < builds)
         fail("progress: a number went back, or encoded is behind consumed");
      encoded = e;
      builds = b;
   }
   return NULL;
}

/* An empty command buffer, or one with a dispatch of each of count pipelines from pl on: it is
 * the dispatch that waits for the build. */
static void
pr_commit(uint32_t no, uint32_t pl, uint32_t count)
{
   uint32_t s[48] = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0)}, n = 2;
   if (count) {
      s[n++] = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0);
      for (uint32_t i = 0; i < count; i++) {
         const struct kosm_s_dispatch d = {.hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0),
                                           .grid = {1, 1, 1}, .local = {1, 1, 1}};
         s[n++] = KOSM_HDR(KOSM_OP_S_COMPUTE_PIPELINE, 1, pl + i);
         memcpy(s + n, &d, sizeof(d));
         n += KOSM_WORDS(d);
      }
      s[n++] = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0);
   }
   s[n++] = KOSM_HDR(KOSM_OP_S_END, 1, 0);
   const uint32_t at = 32768 + no * 256, rec[6] = {KOSM_HDR(KOSM_OP_COMMIT, 6, 0), 0, no, 0, 1, at};
   region_write(RY_CTX, 1, at, s, n * 4);
   rput(RY_CTX, rec, sizeof(rec));
}

/* id: the library, id + 1: its function. Its bytes are written over as soon as they may be. */
static void
pr_library(struct kh_ctx *c, uint32_t id)
{
   static uint32_t number;
   char text[300], over[300];
   snprintf(text, sizeof(text), "#include <metal_stdlib>\nusing namespace metal;\nkernel void one(device uint *o "
            "[[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i * %uu; }\n", ++number * 6007 + (uint32_t)getpid());
   memset(over, '#', sizeof(over));
   pipe_submit_msl(RY_CTX, 4096, id, id + 1, "one", text);
   WAIT("the library's record", ctx_dead(c) || ld(&c->hdr->ring_tail) == hc[RY_CTX].head);
   region_write(RY_CTX, 1, 4096, over, (uint32_t)strlen(text));
}

/* A block that was somebody's before, should a kernel give one: our lines start clean. */
static void
pr_used_block(void)
{
   struct kosm_k_ctx_open o;
   ctx_open_rec(&o, RY_CTX, RY_GPA, ++ry_serial);
   memset(ram + RY_GPA, 0x55, sizeof(struct kosm_ctx_header));
   ((struct kosm_ctx_header *)(ram + RY_GPA))->ring_head = 0; /* the process's */
   all_quiet();
   hc[RY_CTX].head = 0;
   hc[RY_CTX].dirty = false;
   kput_raw(&o, sizeof(o));
   struct kh_ctx *c = H->ctx[RY_CTX];
   if (!c || c->open_serial != ry_serial)
      fail("progress: a context was refused");
   if (c->hdr->ring_tail || c->hdr->consumed || c->hdr->encoded)
      fail("progress: a new context begins with an old one's numbers");
   ctx_close_at(RY_CTX, ry_serial);
}

/* A pipeline counts when Metal is done with it, not when it is asked. 700 ms each. */
static void
pr_pipelines(struct kh_ctx *c)
{
   uint64_t builds = ld(&H->dp->builds_done);
   kosm_host_pipeline_test_hold_ms = 700;
   pr_library(c, 300);
   pipe_submit_compute(RY_CTX, 302, 301);
   ctx_consumed(RY_CTX);
   const struct kh_obj *o = kh_obj_get(c, 302, KH_COMPUTE_PIPELINE);
   if (ctx_dead(c) || !o || !o->pl || ld(&H->dp->builds_done) != builds + 2 || kosm_host_pipeline_ready(o->pl))
      fail("progress: a pipeline counts before it is built");
   WAIT("the pipeline", kosm_host_pipeline_ready(o->pl));
   WAIT("its count", ld(&H->dp->builds_done) >= builds + 3);
   puts("progress: a pipeline counts when Metal has built it");

   /* Four of a function that is there already, which no worker sees, and one commit for all. */
   builds = ld(&H->dp->builds_done);
   for (uint32_t i = 0; i < 4; i++)
      pipe_submit_compute(RY_CTX, 310 + i, 301);
   pr_commit(5, 310, 4);
   uint64_t seen = 0;
   for (uint64_t now; now = ld(&H->dp->builds_done), !ctx_dead(c) && ld(&c->hdr->completed[0]) < 5; usleep(1000))
      if (ld(&c->hdr->encoded) < hc[RY_CTX].head)
         seen = now - builds;
   ctx_consumed(RY_CTX);
   kosm_host_pipeline_test_hold_ms = 0;
   if (ctx_dead(c) || !seen)
      fail("progress: builds end one after the other, and a commit that waits for all looks as if it hung");
   if (ld(&H->dp->builds_done) != builds + 4)
      fail("progress: four pipelines are not four builds");
   printf("progress: a commit waits for four pipelines, %u of them were counted meanwhile\n", (uint32_t)seen);
}

/* Without workers: what the ring thread compiles counts, what it has does not. */
static void
pr_no_workers(void)
{
   struct kh_ctx *c = ctx_open_at(RY_CTX, RY_GPA, ++ry_serial, 256u << 10);
   const char *text = "kernel void one(device uint *o [[buffer(0)]]) { o[0] = 1; }\n";
   const uint64_t builds = ld(&H->dp->builds_done);
   for (uint32_t i = 0; i < 3; i++)
      pipe_submit_msl(RY_CTX, 4096, 100 + 2 * i, 101 + 2 * i, "one", text);
   pipe_submit_compute(RY_CTX, 110, 101);
   ctx_consumed(RY_CTX);
   const struct kh_obj *o = kh_obj_get(c, 110, KH_COMPUTE_PIPELINE);
   if (ctx_dead(c) || !o || !o->pl)
      fail("progress: refused without workers");
   WAIT("the pipeline", kosm_host_pipeline_ready(o->pl));
   WAIT("the counts", ld(&H->dp->builds_done) >= builds + 2);
   if (ld(&H->dp->builds_done) != builds + 2)
      fail("progress: not one library and one pipeline");
   ctx_close_at(RY_CTX, ry_serial);
   kosm_host_stop(H);
   puts("PASS progress without workers");
}

static int
test_progress(bool workers)
{
   setenv("GUESTHOUSE_KOSM_PIPE_ASYNC", workers ? "1" : "0", 1);
   start_helper(false);
   if (!(H->dp->caps.features2 & KOSM_FEATURE2_PROGRESS))
      fail("progress: not offered");
   if (!workers) {
      pr_no_workers();
      return 0;
   }
   pr_used_block();
   struct kh_ctx *c = ctx_open_at(RY_CTX, RY_GPA, ++ry_serial, 256u << 10);
   pthread_t watch;
   atomic_store(&pr_watching, true);
   pthread_create(&watch, NULL, pr_watch, c->hdr);

   /* a build nobody waits for, and commits behind it */
   uint64_t builds = ld(&H->dp->builds_done);
   kh_pipe_async_test_hold_ms = PR_HOLD;
   pr_library(c, 100);
   for (uint32_t no = 1; no <= 3; no++)
      pr_commit(no, 0, 0);
   uint64_t end = hc[RY_CTX].head;
   WAIT("commits past the build", ctx_dead(c) || (ld(&c->hdr->completed[0]) >= 3 && ld(&c->hdr->encoded) == end));
   if (ctx_dead(c) || ld(&H->dp->builds_done) != builds || ld(&c->hdr->consumed) >= end)
      fail("progress: the build did not take long");
   puts("progress: three commits are encoded and done, consumed stands before the build");

   /* a commit that does need it */
   pipe_submit_compute(RY_CTX, 102, 101);
   pr_commit(4, 102, 1);
   WAIT("the records", ctx_dead(c) || ld(&c->hdr->ring_tail) == hc[RY_CTX].head);
   usleep(100000);
   if (ld(&H->dp->builds_done) == builds &&
       (ld(&c->hdr->encoded) >= hc[RY_CTX].head || ld(&c->hdr->completed[0]) >= 4))
      fail("progress: a commit counts as encoded before its pipeline is built");
   WAIT("the commit with the pipeline", ctx_dead(c) || ld(&c->hdr->completed[0]) >= 4);
   ctx_consumed(RY_CTX);
   if (ctx_dead(c) || atomic_load(&H->st.refusals))
      fail("progress: the library was built from bytes written over");
   if (ld(&H->dp->builds_done) != builds + 3 || ld(&c->hdr->encoded) != hc[RY_CTX].head)
      fail("progress: not three builds, or encoded is not at the end");
   puts("progress: a commit that needs the build is not, until it is there; three builds counted");
   kh_pipe_async_test_hold_ms = 0;
   pr_pipelines(c);

   /* what is given up with its context counts, too */
   atomic_store(&pr_watching, false);
   pthread_join(watch, NULL);
   builds = ld(&H->dp->builds_done);
   kh_pipe_async_test_hold_ms = PR_HOLD;
   pr_library(c, 200);
   pipe_submit_compute(RY_CTX, 202, 201);
   const uint32_t wrong = KOSM_HDR(0xfe, 1, 0);
   rput(RY_CTX, &wrong, sizeof(wrong));
   WAIT("the refusal", ctx_dead(c));
   WAIT("the end of its jobs", !atomic_load(&c->pending_compiles));
   kh_pipe_async_test_hold_ms = 0;
   if (ld(&H->dp->builds_done) != builds + 3)
      fail("progress: builds given up are not counted");
   ctx_close_at(RY_CTX, ry_serial);
   if (!sentinel_ok())
      fail("sentinel lost after the progress test");
   kosm_host_stop(H);
   puts("PASS progress");
   return 0;
}
