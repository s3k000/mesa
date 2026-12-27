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

/* An empty command buffer, or one that takes compute pipeline pl. */
static void
pr_commit(uint32_t no, uint32_t pl)
{
   uint32_t s[8] = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0)}, n = 2;
   if (pl) {
      s[n++] = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0);
      s[n++] = KOSM_HDR(KOSM_OP_S_COMPUTE_PIPELINE, 1, pl);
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

static int
test_progress(void)
{
   setenv("GUESTHOUSE_KOSM_PIPE_ASYNC", "1", 1);
   start_helper(false);
   if (!(H->dp->caps.features2 & KOSM_FEATURE2_PROGRESS))
      fail("progress: not offered");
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
      pr_commit(no, 0);
   uint64_t end = hc[RY_CTX].head;
   WAIT("commits past the build", ctx_dead(c) || (ld(&c->hdr->completed[0]) >= 3 && ld(&c->hdr->encoded) == end));
   if (ctx_dead(c) || ld(&H->dp->builds_done) != builds || ld(&c->hdr->consumed) >= end)
      fail("progress: the build did not take long");
   puts("progress: three commits are encoded and done, consumed stands before the build");

   /* a commit that does need it */
   pipe_submit_compute(RY_CTX, 102, 101);
   pr_commit(4, 102);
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

   /* what is given up with its context counts, too */
   atomic_store(&pr_watching, false);
   pthread_join(watch, NULL);
   builds = ld(&H->dp->builds_done);
   pr_library(c, 200);
   const uint32_t wrong = KOSM_HDR(0xfe, 1, 0);
   rput(RY_CTX, &wrong, sizeof(wrong));
   WAIT("the refusal", ctx_dead(c));
   WAIT("the end of its jobs", !atomic_load(&c->pending_compiles));
   kh_pipe_async_test_hold_ms = 0;
   if (ld(&H->dp->builds_done) != builds + 2)
      fail("progress: builds given up are not counted");
   ctx_close_at(RY_CTX, ry_serial);
   if (!sentinel_ok())
      fail("sentinel lost after the progress test");
   kosm_host_stop(H);
   puts("PASS progress");
   return 0;
}
