/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * A commit is complete when its work is done, also with a wait behind it that
 * is not over (kh_x_before_wait). Part of kosm_host_fuzz.c, after
 * kosm_host_tiles_tests.h, whose helpers it uses; it needs no tiles.
 */

#define WT_EVENT 11u
#define WT_DEEP  16u

static void
wt_event(uint32_t op, uint32_t arg, uint64_t value)
{
   const uint32_t r[4] = {KOSM_HDR(op, 4, arg), WT_EVENT, (uint32_t)value, (uint32_t)(value >> 32)};
   rput(MD_CTX, r, sizeof(r));
}

static void
wt_fill(uint8_t v)
{
   const struct kosm_s_fill_buffer r = {KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(r), v), {1, TT_OUT}, 65536};
   md_begin();
   md_compute();
   md_put(&r, sizeof(r));
   md_word(KOSM_OP_S_END_ENCODER, 0);
   tt_commit((uint32_t)(tt_no[0] % 64) << 12); /* a stream's place is free when it was encoded */
}

static int
test_waits(void)
{
   start_helper(true);
   md_ctx = ctx_open_at(MD_CTX, MD_GPA, ++tt_serial, MD_BYTES);
   if (!md_stream)
      md_stream = malloc(MD_ARGS);
   tt_no[0] = tt_no[1] = 0;
   tt_queue = 0;
   const struct kosm_create_sync s = {.hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(s), KOSM_SYNC_SHARED_EVENT),
                                      .id = WT_EVENT, .slot = 5};
   rput(MD_CTX, &s, sizeof(s));
   uint64_t over = 0, longest = 0;
   for (uint32_t i = 0; i < 200; i++) {
      wt_fill((uint8_t)i);
      wt_event(KOSM_OP_QUEUE_WAIT, 0, ++over);
      wt_fill((uint8_t)(i + 1));
      const uint64_t no = tt_no[0] - 1, t0 = now_ns();
      while (ld(&md_ctx->hdr->completed[0]) < no && now_ns() - t0 < 1000000000ull)
         ;
      const uint64_t took = now_ns() - t0;
      const bool held = ld(&md_ctx->hdr->completed[0]) < no;
      wt_event(KOSM_OP_EVENT_SET, 0, over);
      tt_wait();
      if (held)
         fail("waits: a commit whose work is done is not complete before the wait behind it is over");
      longest = took > longest ? took : longest;
   }
   /* enough of them for both allocators to be used again */
   for (uint32_t i = 0; i < 800; i++) {
      for (uint32_t k = 0; k < WT_DEEP; k++) {
         wt_fill((uint8_t)k);
         wt_event(KOSM_OP_QUEUE_WAIT, 0, over + k + 1);
      }
      ctx_consumed(MD_CTX);
      wt_event(KOSM_OP_EVENT_SET, 0, over += WT_DEEP);
      tt_wait();
   }
   const struct kh_queue *q = &md_ctx->q[0];
   if (!q->empty_alloc[1] || q->empty_uses > 6000)
      fail("waits: the empty commits' memory was never used again");
   ctx_close_at(MD_CTX, tt_serial);
   /* closed as soon as its last commit is done, with the empty one and a wait behind it */
   for (uint32_t i = 0; i < 20; i++) {
      md_ctx = ctx_open_at(MD_CTX, MD_GPA, ++tt_serial, MD_BYTES);
      tt_no[0] = 0;
      rput(MD_CTX, &s, sizeof(s));
      wt_fill((uint8_t)i);
      wt_event(KOSM_OP_QUEUE_WAIT, 0, 1);
      tt_wait();
      ctx_close_at(MD_CTX, tt_serial);
   }
   if (!sentinel_ok())
      fail("sentinel lost after the waits test");
   kosm_host_stop(H);
   printf("PASS waits: 200 commits complete before the wait behind them, longest %.1f ms\n", longest / 1e6);
   return 0;
}
