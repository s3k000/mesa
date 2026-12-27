/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Two queues that change a texture shaders write and its twin
 * (KOSM_TEXTURE_CODES), in random orders on the GPU, while their heaps are
 * destroyed; and views that outlive their texture. Part of kosm_host_fuzz.c,
 * after kosm_host_tiles_tests.h.
 *
 * Every commit waits for an event of its queue, and the test lets them go one
 * at a time: so it knows in which order the GPU did them. The test holds each
 * heap itself, too. So whatever the helper does wrong, no page points at freed
 * memory, and what nobody else holds any more shows in the count.
 */

#define TO_TEX    200u
#define TO_TWIN   201u
#define TO_EVENT  202u                /* and 203 */
#define TO_PLACED 204u
#define TO_HEAP   210u                /* TO_HEAPS of them */
#define TO_HEAPS  24u
#define TO_TILES  4u                  /* of a heap */
#define TO_OWN    0xeeu               /* what is written through the twin at first */
#define TO_SLICES 2u
#define TO_DEEP   16u                 /* commits that wait, at most */

struct to_tile { uint8_t heap; };     /* 0 nothing, else 1 + its number */

struct to_op {
   uint32_t index, width;             /* in the table below */
   uint8_t heap;
   uint16_t level, slice;
};

static struct {
   struct kh_obj *heap[TO_HEAPS];     /* with a hold of the test's */
   bool named[TO_HEAPS];              /* the guest has not destroyed it */
   struct to_tile ring[4096], gpu[4096];
   struct to_op wait[2][TO_DEEP];     /* commits that were not let go */
   uint32_t waits[2];
   uint64_t let[2];
   uint32_t whole;                    /* tails that were found with all of their tiles */
} to;

static void
to_event(uint32_t op, uint32_t queue, uint64_t value)
{
   const struct kosm_queue_event e = {KOSM_HDR(op, KOSM_WORDS(e), queue), TO_EVENT + queue,
                                      kosm_u64_make(value)};
   const struct kosm_event_set s = {KOSM_HDR(op, KOSM_WORDS(s), 0), TO_EVENT + queue, kosm_u64_make(value)};
   if (op == KOSM_OP_EVENT_SET)
      rput(MD_CTX, &s, sizeof(s));
   else
      rput(MD_CTX, &e, sizeof(e));
}

/* One tile's first texels; a level that is smaller has fewer. */
static void
to_copy(bool out, uint32_t texture, uint32_t slice, uint32_t level, uint32_t x, uint32_t side, uint32_t at)
{
   const uint32_t w = 16384 >> level, h = 128 >> level;
   const struct kosm_s_copy_buffer_texture c = {
      .hdr = KOSM_HDR(out ? KOSM_OP_S_COPY_TEXTURE_BUFFER : KOSM_OP_S_COPY_BUFFER_TEXTURE, KOSM_WORDS(c), 0),
      .buffer = {1, at}, .stride = 512, .texture = texture, .slice = (uint16_t)slice, .level = (uint16_t)level,
      .origin = {x, 0, 0}, .size = {side < w - x ? side : w - x, side < h ? side : h ? h : 1, 1},
   };
   md_put(&c, sizeof(c));
}

/* Until all that the guest destroyed is gone: some at a time, when the ring moves.
 * Only then does the ring's thread leave the counts alone. */
static void
tt_buried(void)
{
   ctx_consumed(MD_CTX); /* before that nothing is buried yet */
   for (uint32_t i = 0; i < 2000 && atomic_load(&md_ctx->has_graves); i++) {
      tt_queue = i % 2;
      tt_map1(TT_BUFFER, 0, 0, 0, 1);
      tt_wait();
   }
   if (atomic_load(&md_ctx->has_graves))
      fail("tiles: what was destroyed stays");
   tt_queue = 0;
   tt_map1(TT_BUFFER, 0, 0, 0, 1); /* and the last ones of that round are let go, too */
   tt_wait();
   ctx_consumed(MD_CTX);
}

static void
to_new_heap(uint32_t i)
{
   tt_heap(TO_HEAP + i, TO_TILES);
   tt_place_buffer(TO_PLACED, TO_HEAP + i, 0, TO_TILES * KOSM_TILE_BYTES);
   const struct kosm_s_fill_buffer r = {KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(r), i + 1),
                                        {KOSM_REF_BUFFER_BIT | TO_PLACED, 0}, TO_TILES * KOSM_TILE_BYTES};
   md_begin();
   md_compute();
   md_put(&r, sizeof(r));
   md_word(KOSM_OP_S_END_ENCODER, 0);
   tt_queue = 0;
   tt_commit(0);
   tt_wait(); /* a stream looks its objects up when it is encoded */
   to.heap[i] = tt_obj(TO_HEAP + i, KH_HEAP);
   to.heap[i]->holds++; /* nothing under way that counts, too */
   to.named[i] = true;
   tt_destroy(TO_PLACED);
   tt_buried();
}

/* Lets the next commit of a queue go and waits until it is done. */
static void
to_let(uint32_t queue)
{
   const struct to_op op = to.wait[queue][0];
   memmove(to.wait[queue], to.wait[queue] + 1, --to.waits[queue] * sizeof(op));
   to_event(KOSM_OP_EVENT_SET, queue, ++to.let[queue]);
   const uint64_t no = tt_no[queue] - to.waits[queue];
   WAIT("a commit that was let go", ctx_dead(md_ctx) || ld(&md_ctx->hdr->completed[queue]) >= no);
   tt_living();
   for (uint32_t i = 0; i < op.width; i++)
      to.gpu[op.index + i].heap = op.heap;
}

static void
to_put(const struct kh_tiles *t, uint32_t queue, struct to_op op)
{
   struct kosm_tile_op ops[2];
   for (uint32_t i = 0; i < 2; i++)
      ops[i] = (struct kosm_tile_op){.resource = i ? TO_TWIN : TO_TEX, .heap = op.heap ? TO_HEAP + op.heap - 1 : 0,
                                     .x = op.index - op.slice * t->per_slice - t->first[op.level],
                                     .width = op.width, .height = 1, .level = op.level, .slice = op.slice};
   to_event(KOSM_OP_QUEUE_WAIT, queue, to.let[queue] + to.waits[queue] + 1);
   tt_queue = queue;
   tt_map(ops, 2);
   to.wait[queue][to.waits[queue]++] = op;
   for (uint32_t i = 0; i < op.width; i++)
      to.ring[op.index + i].heap = op.heap;
}

/* One that the guest can name, or 0. */
static uint8_t
to_any_heap(void)
{
   uint32_t i = tt_random() % TO_HEAPS;
   for (uint32_t k = 0; k < TO_HEAPS && !to.named[i]; k++)
      i = (i + 1) % TO_HEAPS;
   return (uint8_t)(to.named[i] ? i + 1 : 0);
}

/* Somebody else than the test holds the heap. */
static void
to_alive(uint32_t heap, const char *what, uint32_t tile, uint32_t round)
{
   if (to.heap[heap - 1] && to.heap[heap - 1]->holds > 1)
      return;
   fprintf(stderr, "tiles: round %u: %s, tile %u, points at heap %u, which the helper has let go\n", round, what,
           tile, heap);
   exit(1);
}

/* What the GPU has: the texture as the model says, the twin nothing but the
 * context's tile, and that where the texture has something. */
static uint32_t
to_check(const struct kh_tiles *t, uint32_t round, bool settled)
{
   uint32_t other = 0;
   for (uint32_t n = 0; n < t->count; n++)
      if (to.gpu[n].heap)
         to_alive(to.gpu[n].heap, "the texture", n, round);
   md_begin();
   md_compute();
   uint32_t at = TT_OUT;
   for (uint32_t pass = 0; pass < 2; pass++)
      for (uint32_t s = 0; s < TO_SLICES; s++)
         for (uint32_t l = 0; l < 15; l++)
            for (uint32_t x = 0; x < (l < t->tail ? t->width[l] : 1); x++, at += 2048)
               to_copy(true, pass ? TO_TWIN : TO_TEX, s, l, x * 128, 4, at);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   tt_queue = 0;
   tt_commit(0);
   tt_wait();
   const uint8_t *p = (const uint8_t *)kh_region_get(md_ctx, 1)->ptr + TT_OUT;
   for (uint32_t pass = 0; pass < 2; pass++)
      for (uint32_t s = 0; s < TO_SLICES; s++)
         for (uint32_t l = 0; l < 15; l++)
            for (uint32_t x = 0; x < (l < t->tail ? t->width[l] : 1); x++, p += 2048) {
               const bool tail = l >= t->tail;
               const uint32_t n = s * t->per_slice + t->first[tail ? t->tail : l] + x;
               if (!pass) {
                  if (!tail && p[0] != to.gpu[n].heap) {
                     fprintf(stderr, "tiles: round %u: slice %u level %u tile %u reads %u, not %u\n", round, s, l, x,
                             p[0], to.gpu[n].heap);
                     exit(1);
                  }
                  continue;
               }
               if (p[0] && p[0] != TO_OWN)
                  to_alive(p[0], "the twin", n, round);
               bool there = to.gpu[n].heap;
               for (uint32_t i = 0; tail && i < t->width[t->tail]; i++)
                  there &= to.gpu[n + i].heap != 0;
               to.whole += tail && there && l == t->tail;
               if (there == (p[0] != 0))
                  continue;
               if (tail && !settled) {
                  other++;
                  continue;
               }
               fprintf(stderr, "tiles: round %u: the twin of slice %u level %u tile %u says %s\n", round, s, l, x,
                       there ? "hole, and all is there" : "resident, and it is a hole");
               exit(1);
            }
   return other;
}

static void
tt_orders(uint32_t rounds)
{
   uint32_t other = 0, commits = 0;
   memset(&to, 0, sizeof(to));
   tt_open();
   struct kosm_create_texture t = tt_texture_rec(TO_TEX, 0x03), twin;
   t.type = MTL_TEXTURE_TYPE_2D_ARRAY;
   t.layers = TO_SLICES;
   t.width = 16384;
   t.height = 128;
   t.levels = 15;
   twin = t;
   twin.id = twin.serial = TO_TWIN;
   twin.flags |= KOSM_TEXTURE_CODES;
   t.linear_stride = TO_TWIN;
   rput(MD_CTX, &twin, sizeof(twin));
   rput(MD_CTX, &t, sizeof(t));
   for (uint32_t i = 0; i < 2; i++) {
      const struct kosm_create_sync s = {.hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(s), KOSM_SYNC_SHARED_EVENT),
                                         .id = TO_EVENT + i, .slot = 20 + i};
      rput(MD_CTX, &s, sizeof(s));
   }
   const struct kh_tiles *tiles = tt_obj(TO_TEX, KH_TEXTURE)->tiles;
   if (!tiles || tiles->count > sizeof(to.gpu) / sizeof(to.gpu[0]) || tiles->width[tiles->tail] < 2)
      fail("tiles: no texture with a tail of more than one tile");
   const uint32_t tail = tiles->width[tiles->tail];

   /* what a page of the twin reads as when it is there */
   tt_heap(199, 1);
   const struct kosm_tile_op first = {TO_TWIN, 199, 0, 0, 1, .height = 1};
   struct kosm_tile_op none = first;
   none.heap = 0;
   tt_map(&first, 1);
   memset(kh_region_get(md_ctx, 1)->ptr + TT_OUT, TO_OWN, KOSM_TILE_BYTES);
   md_begin();
   md_compute();
   to_copy(false, TO_TWIN, 0, 0, 0, 128, TT_OUT);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   tt_commit(0);
   tt_map(&none, 1);
   tt_destroy(199);
   tt_wait();

   for (uint32_t round = 0; round < rounds; round++) {
      for (uint32_t i = 0; i < TO_HEAPS; i++) {
         struct kh_obj *h = to.heap[i];
         if (h && !to.named[i] && h->holds == 1) {
            kh_obj_release(h); /* the ring is still */
            to.heap[i] = h = NULL;
         }
         if (!h && tt_random() % 3 == 0)
            to_new_heap(i);
      }
      for (uint32_t step = 0; step < 24; step++) {
         const uint32_t queue = tt_random() % 2, what = tt_random() % 8;
         if (what < 3 && to.waits[queue]) {
            to_let(queue);
         } else if (what == 3) {
            const uint32_t i = tt_random() % TO_HEAPS;
            if (to.named[i])
               tt_destroy(TO_HEAP + i);
            to.named[i] = false;
         } else if (to.waits[queue] < TO_DEEP) {
            struct to_op op = {.slice = (uint16_t)(tt_random() % TO_SLICES), .width = 1};
            const bool in_tail = tt_random() % 2;
            op.level = (uint16_t)(in_tail ? tiles->tail : tt_random() % tiles->tail);
            uint32_t x = tt_random() % tiles->width[op.level];
            if (in_tail) /* the queues share the tail, but no tile of it */
               x = x % 2 == queue ? x : (x + 1) % tail;
            else if (x % 4 + 2 <= 4 && x + 2 <= tiles->width[op.level])
               op.width = 1 + tt_random() % 2;
            if (in_tail && x % 2 != queue)
               continue;
            op.index = op.slice * tiles->per_slice + tiles->first[op.level] + x;
            /* a tail is whole now and then only if few of its tiles are taken away */
            op.heap = tt_random() % (in_tail ? 4 * tail : 4) ? to_any_heap() : 0;
            to_put(tiles, queue, op);
            commits++;
         }
      }
      while (to.waits[0] || to.waits[1])
         to_let(to.waits[0] && (!to.waits[1] || tt_random() % 2) ? 0 : 1);
      tt_wait();
      tt_buried();
      other += to_check(tiles, round, false);
      for (uint32_t s = 0; s < TO_SLICES; s++) { /* one more operation on each tail */
         struct to_op op = {.slice = (uint16_t)s, .width = 1, .level = tiles->tail,
                            .index = s * tiles->per_slice + tiles->first[tiles->tail]};
         op.heap = to.ring[op.index].heap ? to_any_heap() : 0;
         to_put(tiles, s % 2, op);
         to_let(s % 2);
      }
      tt_buried();
      to_check(tiles, round, true);
   }
   ctx_close_at(MD_CTX, tt_serial);
   printf("tiles: %u commits of two queues in random orders, %u whole tails of %u tiles, %u levels with the other's order\n",
          commits, to.whole, tail, other);
   if (to.whole < rounds / 4)
      fail("tiles: hardly a tail with all of its tiles, so little was tested");
}

/* ---- views --------------------------------------------------------------- */

static void
tt_view(uint32_t id, uint32_t of)
{
   const struct kosm_create_view v = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_VIEW, KOSM_WORDS(v), 0), .id = id, .serial = id, .texture = of,
      .view_type = VK_IMAGE_VIEW_TYPE_2D, .pixel_format = 70, .samples = 1, .num_levels = 4, .num_layers = 1,
      .swizzle = {0, 1, 2, 3},
   };
   rput(MD_CTX, &v, sizeof(v));
}

/* A view keeps its texture, and that what is behind it. */
static void
tt_views(void)
{
   tt_open();
   tt_heap(150, 16);
   const struct kosm_tile_op op = {TT_TEX_A, 150, 0, 0, 4, .height = 4};
   tt_map(&op, 1);
   tt_view(151, TT_TEX_A);
   tt_view(152, 151);
   struct kh_obj *heap = tt_obj(150, KH_HEAP), *t = tt_obj(TT_TEX_A, KH_TEXTURE), *v = tt_obj(151, KH_TEXTURE);
   if (tt_status(151) || tt_status(152))
      fail("tiles: no view of a tiled texture");
   tt_holds(t, 2, "a texture with a view");
   tt_holds(v, 2, "a view with a view");
   tt_destroy(TT_TEX_A);
   tt_destroy(150);
   tt_destroy(151);
   tt_mac_bytes();
   tt_holds(heap, 16, "the heap behind a view's texture");
   tt_holds(v, 1, "a destroyed view with a view");
   tt_holds(t, 1, "a destroyed texture with a view");
   if (!heap->resident || !t->resident)
      fail("tiles: what is behind a view is not resident");
   heap->holds++; /* the test's, to look at it once more */
   tt_destroy(152);
   tt_mac_bytes();
   tt_holds(heap, 1, "the heap when the last view is gone");
   kh_obj_release(heap);
   /* views of views, as many as a guest likes, all gone at once */
   const uint32_t deep = 100000;
   for (uint32_t i = 0; i < deep; i++) {
      tt_view(153 + i % 2, i ? 153 + (i + 1) % 2 : TT_TEX_B);
      if (i)
         tt_destroy(153 + (i + 1) % 2);
      if (i % 1000 == 999)
         ctx_consumed(MD_CTX);
   }
   tt_buried();
   tt_holds(tt_obj(TT_TEX_B, KH_TEXTURE), 2, "a texture with a chain of views");
   tt_destroy(153 + (deep + 1) % 2);
   tt_buried();
   tt_holds(tt_obj(TT_TEX_B, KH_TEXTURE), 1, "a texture whose chain of views is gone");
   ctx_close_at(MD_CTX, tt_serial);
}

static int
test_tiles(int argc, char **argv)
{
   const char *what = argc ? argv[0] : "";
   start_helper(true);
   if (!(H->dp->caps.features2 & KOSM_FEATURE2_TILES)) {
      puts("SKIP tiles: the helper does not offer them");
      return 0;
   }
   if (!*what || !strcmp(what, "storm"))
      tt_storm(argc > 1 ? (uint32_t)atoi(argv[1]) : 60);
   if (!*what || !strcmp(what, "lives"))
      tt_lives();
   if (!*what || !strcmp(what, "queues"))
      tt_two_queues();
   if (!*what || !strcmp(what, "holds")) {
      tt_parents();
      tt_counts();
      tt_no_memory();
      tt_twin_tail();
      tt_views();
   }
   if (!*what || !strcmp(what, "orders"))
      tt_orders(argc > 1 ? (uint32_t)atoi(argv[1]) : 40);
   if (!*what || !strcmp(what, "refuse"))
      tt_refusals();
   if (!sentinel_ok())
      fail("sentinel lost after the tiles test");
   kosm_host_stop(H);
   puts("PASS tiles");
   return 0;
}
