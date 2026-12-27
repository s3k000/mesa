/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Metal's compiler crashes and takes what else it was building along
 * (kosm_host_pipeline_alone.h). The crashes are made up here. Part of kosm_host_fuzz.c.
 */
#define CT_CTX 42u
#define CT_PER 40u

static uint32_t ct_next = 100;

/* So many kernels unlike all before; the first pipeline's id. They are two ids apart from their library's. */
static uint32_t
ct_submit(uint32_t count)
{
   const uint32_t first = ct_next;
   for (uint32_t i = 0; i < count; i++, ct_next += 3) {
      char text[300];
      snprintf(text, sizeof(text),
               "#include <metal_stdlib>\nusing namespace metal;\nkernel void one(device uint *o [[buffer(0)]], "
               "uint i [[thread_position_in_grid]]) { o[i] = i * %uu + %uu; }\n", ct_next * 7919 + (uint32_t)getpid(), i);
      pipe_submit_msl(CT_CTX, 4096 + i * 512, ct_next, ct_next + 1, "one", text);
      pipe_submit_compute(CT_CTX, ct_next + 2, ct_next + 1);
      if (i % 8 == 7)
         ctx_consumed(CT_CTX);
   }
   ctx_consumed(CT_CTX);
   return first + 2;
}

/* How many of them there are in the end. */
static uint32_t
ct_built(struct kh_ctx *c, uint32_t first, uint32_t count)
{
   uint32_t built = 0;
   for (uint32_t i = 0; i < count; i++) {
      struct kh_obj *o = kh_obj_get(c, first + 3 * i, KH_COMPUTE_PIPELINE);
      if (!o || !o->pl)
         fail("crashes: a pipeline is not there");
      built += kosm_host_pipeline_get(o->pl) != NULL;
   }
   return built;
}

static int
test_crashes(void)
{
   start_helper(true);
   struct kh_ctx *c = ctx_open_at(CT_CTX, 768ull << 20, 421, 256u << 10);
   struct kosm_host_pipeline_stats s;

   /* a few builds are hit: each is done again and there in the end */
   uint64_t again = 0;
   for (uint32_t hit = 1; hit <= CT_PER / 2; hit += 5) {
      atomic_store(&kosm_host_pipeline_test_crashes, hit);
      const uint32_t first = ct_submit(CT_PER), built = ct_built(c, first, CT_PER);
      kosm_host_pipelines_stats(H->pipelines, &s);
      printf("crashes: %u builds hit, %u of %u there, %llu done again\n", hit, built, CT_PER, (unsigned long long)(s.again - again));
      if (built != CT_PER || s.again - again != hit)
         fail("crashes: an innocent pipeline is lost");
      again = s.again;
   }
   kosm_host_pipelines_stats(H->pipelines, &s);
   const uint64_t refused = s.refused;

   /* every build crashes, also alone: they are refused, and after so many there is no second time */
   atomic_store(&kosm_host_pipeline_test_crashes_always, true);
   const uint32_t bad = ct_submit(CT_PER);
   ct_built(c, bad, CT_PER);
   atomic_store(&kosm_host_pipeline_test_crashes_always, false);
   kosm_host_pipelines_stats(H->pipelines, &s);
   printf("crashes: all of %u hit always, %llu refused, %llu done again\n", CT_PER, (unsigned long long)(s.refused - refused),
          (unsigned long long)(s.again - again));
   if (s.refused - refused != CT_PER || s.again - again < 16 || s.again - again > CT_PER)
      fail("crashes: refused or done again in another number");
   const uint32_t after = ct_submit(CT_PER);
   if (ct_built(c, after, CT_PER) != CT_PER || ctx_dead(c))
      fail("crashes: nothing is built after them");
   ctx_close_at(CT_CTX, 421);
   if (!sentinel_ok())
      fail("sentinel lost after the crashes");
   kosm_host_stop(H);
   puts("PASS crashes");
   return 0;
}
