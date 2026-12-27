/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Tiled resources (KOSM_FEATURE2_TILES, kosm_tiles.h): what the GPU reads
 * through them against a model of what lies behind each tile, the lives of
 * their heaps, two queues, and what the helper refuses. Part of
 * kosm_host_fuzz.c. The stream and context helpers are the multi draw tests'.
 */

#define TT_BUFFER_TILES 24u
#define TT_SIDE         512u          /* RGBA8: 4x4, 2x2 and 1 tiles, then the tail */
#define TT_TEXTURE_TILES 22u           /* as numbered here: the tail is number 21 */
#define TT_HEAP1        100u
#define TT_HEAP2        101u
#define TT_BUFFER       110u
#define TT_TEX_A        111u          /* read, render target */
#define TT_TEX_B        112u          /* read, write */
#define TT_TWIN_B       113u          /* what a shader asks in its place */
#define TT_TWIN_BLOCKS  114u
#define TT_STAGING      (8u << 20)    /* 128 tiles of one byte each */
#define TT_OUT          (24u << 20)

static uint32_t tt_serial = 20000;
static uint32_t tt_queue;
static uint64_t tt_no[2];

static void
tt_heap(uint32_t id, uint32_t tiles)
{
   const struct kosm_create_heap r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(r), 0), .id = id,
      .size = kosm_u64_make((uint64_t)tiles * KOSM_TILE_BYTES), .storage_mode = 2, .kind = KOSM_HEAP_TILES,
   };
   rput(MD_CTX, &r, sizeof(r));
}

static void
tt_buffer(uint32_t id, uint32_t tiles)
{
   const struct kosm_create_buffer r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(r), KOSM_BUFFER_TILED), .id = id, .serial = id,
      .size = kosm_u64_make((uint64_t)tiles * KOSM_TILE_BYTES), .options = 0x20,
   };
   rput(MD_CTX, &r, sizeof(r));
}

static struct kosm_create_texture
tt_texture_rec(uint32_t id, uint32_t usage)
{
   return (struct kosm_create_texture){
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(struct kosm_create_texture), 0),
      .id = id, .serial = id, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = 70 /* RGBA8Unorm */,
      .width = TT_SIDE, .height = TT_SIDE, .depth = 1, .layers = 1, .levels = 4, .samples = 1,
      .usage = usage, .memory = {KOSM_REGION_PRIVATE, 0}, .flags = KOSM_TEXTURE_TILED,
   };
}

static void
tt_destroy(uint32_t id)
{
   const uint32_t r[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), id};
   rput(MD_CTX, r, sizeof(r));
}

static void
tt_map(const struct kosm_tile_op *ops, uint32_t count)
{
   struct {
      struct kosm_commit c;
      struct kosm_tile_op op[KOSM_TILE_OPS_MAX + 1];
   } r;
   const uint32_t words = KOSM_WORDS(struct kosm_commit) + count * KOSM_WORDS(struct kosm_tile_op);
   r.c = (struct kosm_commit){.hdr = KOSM_HDR(KOSM_OP_COMMIT, words, tt_queue | KOSM_COMMIT_TILES << 8),
                              .commit_no = kosm_u64_make(++tt_no[tt_queue])};
   memcpy(r.op, ops, count * sizeof(*ops));
   rput(MD_CTX, &r, words * 4);
}

static void
tt_map1(uint32_t resource, uint32_t heap, uint32_t heap_tile, uint32_t x, uint32_t width)
{
   const struct kosm_tile_op op = {resource, heap, heap_tile, x, width, .height = 1};
   tt_map(&op, 1);
}

/* the stream so far, at offset at of the region */
static void
tt_commit(uint32_t at)
{
   md_word(KOSM_OP_S_END, 0);
   region_write(MD_CTX, 1, at, md_stream, md_at);
   const uint64_t no = ++tt_no[tt_queue];
   const uint32_t rec[6] = {KOSM_HDR(KOSM_OP_COMMIT, 6, tt_queue), 0, (uint32_t)no, 0, 1, at};
   rput(MD_CTX, rec, sizeof(rec));
}

/* Neither refused by the helper nor lost to an error of Metal's. */
static void
tt_living(void)
{
   if (!ctx_dead(md_ctx) && !ld32(&md_ctx->hdr->state))
      return;
   fprintf(stderr, "tiles: state %u, error %u, detail %u\n", md_ctx->hdr->state, md_ctx->hdr->error,
           md_ctx->hdr->error_detail);
   fail("tiles: the context was refused or lost");
}

static void
tt_wait(void)
{
   for (uint32_t q = 0; q < 2 && tt_no[q]; q++)
      WAIT("a tiles commit", ctx_dead(md_ctx) || ld(&md_ctx->hdr->completed[q]) >= tt_no[q]);
   tt_living();
}

static void
tt_copy(struct kosm_ref src, struct kosm_ref dst, uint32_t size)
{
   const struct kosm_s_copy_buffer c = {KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(c), 0), src, dst, size};
   md_put(&c, sizeof(c));
}

/* one tile; level 3 is all of the tail (texture A) or a level with one tile
 * that it does not fill (B: Metal begins the tail later if shaders write) */
static void
tt_copy_texture(bool out, uint32_t texture, uint32_t level, uint32_t x, uint32_t y, uint32_t at)
{
   const uint32_t side = level < 3 ? 128 : 64;
   const struct kosm_s_copy_buffer_texture c = {
      .hdr = KOSM_HDR(out ? KOSM_OP_S_COPY_TEXTURE_BUFFER : KOSM_OP_S_COPY_BUFFER_TEXTURE,
                      KOSM_WORDS(c), 0),
      .buffer = {1, at}, .stride = 128 * 4, .texture = texture, .level = (uint16_t)level,
      .origin = {x * 128, y * 128, 0}, .size = {side, side, 1},
   };
   md_put(&c, sizeof(c));
}

static void
tt_open(void)
{
   static uint8_t block[128 * 4096];
   md_ctx = ctx_open_at(MD_CTX, MD_GPA, ++tt_serial, MD_BYTES);
   md_gpu = kh_region_get(md_ctx, 1)->gpu;
   if (!md_stream)
      md_stream = malloc(MD_ARGS);
   tt_no[0] = tt_no[1] = 0;
   tt_queue = 0;
   tt_heap(TT_HEAP1, 48);
   tt_heap(TT_HEAP2, 16);
   tt_buffer(TT_BUFFER, TT_BUFFER_TILES);
   const struct kosm_create_texture a = tt_texture_rec(TT_TEX_A, 0x05);
   struct kosm_create_texture b = tt_texture_rec(TT_TEX_B, 0x03), twin = b;
   twin.id = twin.serial = TT_TWIN_B;
   twin.flags |= KOSM_TEXTURE_CODES;
   b.linear_stride = TT_TWIN_B;
   rput(MD_CTX, &a, sizeof(a));
   rput(MD_CTX, &twin, sizeof(twin));
   rput(MD_CTX, &b, sizeof(b));
   for (uint32_t v = 0; v < 128; v++) {
      memset(block, (int)v, KOSM_TILE_BYTES);
      region_write(MD_CTX, 1, TT_STAGING + v * KOSM_TILE_BYTES, block, KOSM_TILE_BYTES);
   }
   ctx_consumed(MD_CTX);
   if (ctx_dead(md_ctx))
      fail("tiles: the objects were refused");
}

/* ---- the model -------------------------------------------------------- */

struct tt_behind { uint8_t heap, tile; };       /* heap 0: nothing, else 1 or 2 */
static struct tt_behind tt_model[3][TT_TEXTURE_TILES + 2];
static uint16_t tt_content[3][48];              /* the byte in it; 256 + v: as a tail; 512: unknown */

static uint32_t
tt_random(void)
{
   static uint32_t s;
   if (!s)
      s = getenv("KOSM_FUZZ_SEED") ? (uint32_t)atoi(getenv("KOSM_FUZZ_SEED")) : 1;
   s = s * 1664525u + 1013904223u;
   return s >> 8;
}

/* a texture's tile by its number, level by level */
static struct kosm_tile_op
tt_place(uint32_t n, uint32_t *w, uint32_t *h)
{
   struct kosm_tile_op op = {.width = 1, .height = 1};
   *w = *h = 1;
   if (n < 16)
      *w = *h = 4, op.x = n % 4, op.y = (uint16_t)(n / 4);
   else if (n < 20)
      *w = *h = 2, op.x = (n - 16) % 2, op.y = (uint16_t)((n - 16) / 2), op.level = 1;
   else
      op.level = (uint16_t)(n - 18);
   return op;
}

static uint32_t
tt_random_ops(struct kosm_tile_op *ops)
{
   const uint32_t count = 1 + tt_random() % (tt_random() % 8 ? 4 : KOSM_TILE_OPS_MAX);
   for (uint32_t i = 0; i < count; i++) {
      const uint32_t r = tt_random() % 3;
      uint32_t w = TT_BUFFER_TILES, h = 1, first = tt_random() % (r ? TT_TEXTURE_TILES : TT_BUFFER_TILES);
      struct kosm_tile_op op = {.x = first, .height = 1};
      if (r)
         op = tt_place(first, &w, &h);
      op.resource = TT_BUFFER + r;
      op.width = 1 + tt_random() % (w - op.x);
      op.height = (uint16_t)(1 + tt_random() % (h - op.y));
      const uint32_t n = op.width * op.height, heap = tt_random() % 3;
      const uint32_t size = heap == 2 ? 16 : 48;
      if (heap && n <= size) {
         op.heap = heap == 1 ? TT_HEAP1 : TT_HEAP2;
         op.heap_tile = tt_random() % (size - n + 1);
      }
      for (uint32_t y = 0; y < op.height; y++)
         for (uint32_t x = 0; x < op.width; x++)
            tt_model[r][first + y * w + x] =
               op.heap ? (struct tt_behind){(uint8_t)heap, (uint8_t)(op.heap_tile + y * op.width + x)}
                       : (struct tt_behind){0};
      ops[i] = op;
   }
   return count;
}

#define TT_STEP_OUT (3u * 24u * KOSM_TILE_BYTES)
#define TT_FLIGHT   12u

static void
tt_storm(uint32_t rounds)
{
   uint16_t want[TT_FLIGHT][3][24];
   bool hole[TT_FLIGHT][3][24];
   uint64_t checked = 0, holes = 0;
   tt_open();
   memset(tt_model, 0, sizeof(tt_model));
   memset(tt_content, 0, sizeof(tt_content)); /* new heaps read as zero */
   for (uint32_t round = 0; round < rounds; round++) {
      for (uint32_t f = 0; f < TT_FLIGHT; f++) {
         struct kosm_tile_op ops[KOSM_TILE_OPS_MAX];
         tt_map(ops, tt_random_ops(ops));
         md_begin();
         for (uint32_t k = 0; k < 6; k++) { /* writes, in order */
            const uint32_t r = tt_random() % 3, v = 1 + tt_random() % 127;
            const uint32_t n = tt_random() % (r ? TT_TEXTURE_TILES : TT_BUFFER_TILES);
            const uint32_t from = TT_STAGING + v * KOSM_TILE_BYTES;
            md_compute();
            if (r) {
               uint32_t w, h;
               const struct kosm_tile_op at = tt_place(n, &w, &h);
               tt_copy_texture(false, TT_BUFFER + r, at.level, at.x, at.y, from);
            } else {
               tt_copy((struct kosm_ref){1, from},
                       (struct kosm_ref){KOSM_REF_BUFFER_BIT | TT_BUFFER, n * KOSM_TILE_BYTES}, KOSM_TILE_BYTES);
            }
            md_word(KOSM_OP_S_END_ENCODER, 0);
            const struct tt_behind b = tt_model[r][n];
            if (b.heap)
               tt_content[b.heap][b.tile] = (uint16_t)(r && n == TT_TEXTURE_TILES - 1 ? 256 + v : v);
         }
         md_compute();
         for (uint32_t r = 0; r < 3; r++)
            for (uint32_t n = 0; n < (r ? TT_TEXTURE_TILES : TT_BUFFER_TILES); n++) {
               const uint32_t to = TT_OUT + f * TT_STEP_OUT + (r * 24 + n) * KOSM_TILE_BYTES;
               const bool tail = r && n == TT_TEXTURE_TILES - 1;
               if (r) {
                  uint32_t w, h;
                  const struct kosm_tile_op at = tt_place(n, &w, &h);
                  tt_copy_texture(true, TT_BUFFER + r, at.level, at.x, at.y, to);
               } else {
                  tt_copy((struct kosm_ref){KOSM_REF_BUFFER_BIT | TT_BUFFER, n * KOSM_TILE_BYTES},
                          (struct kosm_ref){1, to}, KOSM_TILE_BYTES);
               }
               const struct tt_behind b = tt_model[r][n];
               const uint16_t c = b.heap ? tt_content[b.heap][b.tile] : 0;
               /* a tail leaves parts of its tile alone: only a tail knows it */
               want[f][r][n] = c < 256 ? c : tail ? c - 256 : 512;
               hole[f][r][n] = !b.heap;
               holes += !b.heap;
            }
         md_word(KOSM_OP_S_END_ENCODER, 0);
         tt_commit(f << 16);
      }
      tt_wait();
      const uint8_t *out = (const uint8_t *)kh_region_get(md_ctx, 1)->ptr + TT_OUT;
      for (uint32_t f = 0; f < TT_FLIGHT; f++)
         for (uint32_t r = 0; r < 3; r++)
            for (uint32_t n = 0; n < (r ? TT_TEXTURE_TILES : TT_BUFFER_TILES); n++) {
               const uint8_t *p = out + f * TT_STEP_OUT + (r * 24 + n) * KOSM_TILE_BYTES;
               const uint16_t v = want[f][r][n];
               if (v == 512)
                  continue;
               const bool tail = r && n == TT_TEXTURE_TILES - 1;
               for (uint32_t i = 0; i < (tail ? 64 * 4 : KOSM_TILE_BYTES); i++)
                  if (p[i] != v) {
                     fprintf(stderr, "tiles: round %u step %u resource %u tile %u byte %u: %u, not %u (%s)\n",
                             round, f, r, n, i, p[i], v, hole[f][r][n] ? "a hole" : "mapped");
                     exit(1);
                  }
               checked++;
            }
   }
   ctx_close_at(MD_CTX, tt_serial);
   printf("tiles: %llu tiles as the model has them, %llu of all were holes\n",
          (unsigned long long)checked, (unsigned long long)holes);
}

/* ---- lives ------------------------------------------------------------- */

static uint8_t
tt_first_byte(uint32_t tile)
{
   md_begin();
   md_compute();
   tt_copy((struct kosm_ref){KOSM_REF_BUFFER_BIT | TT_BUFFER, tile * KOSM_TILE_BYTES},
           (struct kosm_ref){1, TT_OUT}, KOSM_TILE_BYTES);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   tt_commit(0);
   tt_wait();
   const uint8_t *p = (const uint8_t *)kh_region_get(md_ctx, 1)->ptr + TT_OUT;
   for (uint32_t i = 1; i < KOSM_TILE_BYTES; i++)
      if (p[i] != p[0])
         fail("tiles: a tile of two values");
   return p[0];
}

static void
tt_fill(uint32_t tile, uint8_t v)
{
   const struct kosm_s_fill_buffer r = {KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(r), v),
                                        {KOSM_REF_BUFFER_BIT | TT_BUFFER, tile * KOSM_TILE_BYTES}, KOSM_TILE_BYTES};
   md_begin();
   md_compute();
   md_put(&r, sizeof(r));
   md_word(KOSM_OP_S_END_ENCODER, 0);
   tt_commit(0);
   ctx_consumed(MD_CTX); /* the stream's place is used again */
}

static uint64_t
tt_mac_bytes(void)
{
   /* graves are looked at when the ring moves */
   for (uint32_t i = 0; i < 20; i++) {
      tt_first_byte(0);
      struct timespec ts = {0, 2000000};
      nanosleep(&ts, NULL);
   }
   return kh_x_allocated(H->device);
}

static void
tt_lives(void)
{
   tt_open();
   const uint64_t before = tt_mac_bytes(), big = 256ull << 20;
   for (uint32_t i = 0; i < 3; i++) {
      tt_heap(120, 4096);
      tt_map1(TT_BUFFER, 120, 9, 3, 1);
      tt_fill(3, (uint8_t)(40 + i));
      tt_destroy(120); /* with a tile of it still in use */
      const uint32_t got = tt_first_byte(3);
      const uint64_t held = tt_mac_bytes();
      if (got != 40 + i || held < before + big) {
         fprintf(stderr, "tiles: read %u, not %u; %llu bytes, before %llu\n", got, 40 + i,
                 (unsigned long long)held, (unsigned long long)before);
         fail("tiles: a heap went while a tile of it was mapped");
      }
      if (i == 0)
         tt_map1(TT_BUFFER, 0, 0, 3, 1);
      else if (i == 1)
         tt_map1(TT_BUFFER, TT_HEAP1, 0, 2, 4);
      else
         tt_destroy(TT_BUFFER), tt_buffer(TT_BUFFER, TT_BUFFER_TILES);
      const uint64_t after = tt_mac_bytes();
      if (after >= before + big / 2)
         fail("tiles: a heap stayed after its last tile was gone");
   }
   /* the id may be used again at once */
   tt_heap(120, 1);
   tt_map1(TT_BUFFER, 120, 0, 0, 1);
   tt_destroy(120);
   tt_heap(120, 1);
   tt_map1(TT_BUFFER, 120, 0, 0, 1);
   if (tt_first_byte(0) != 0)
      fail("tiles: a new heap with old bytes");
   /* a buffer placed in the heap has the same bytes */
   const struct kosm_create_buffer placed = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(placed), 0), .id = 121, .serial = 121,
      .heap_id = TT_HEAP1, .offset = kosm_u64_make(5 * KOSM_TILE_BYTES), .size = kosm_u64_make(KOSM_TILE_BYTES),
   };
   rput(MD_CTX, &placed, sizeof(placed));
   tt_map1(TT_BUFFER, TT_HEAP1, 5, 7, 1);
   md_begin();
   md_compute();
   tt_copy((struct kosm_ref){1, TT_STAGING + 77 * KOSM_TILE_BYTES}, (struct kosm_ref){KOSM_REF_BUFFER_BIT | 121, 0},
           KOSM_TILE_BYTES);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   tt_commit(0);
   ctx_consumed(MD_CTX);
   if (tt_first_byte(7) != 77)
      fail("tiles: a placed buffer's bytes are not the tile's");
   ctx_consumed(MD_CTX);
   if (md_ctx->tiles_total != TT_BUFFER_TILES + 3 * TT_TEXTURE_TILES)
      fail("tiles: the context's count is off");
   ctx_close_at(MD_CTX, tt_serial);
}

/* A tile changed from two queues with neither waiting for the other: whatever
 * is behind it then, no heap it can be is gone. */
static void
tt_two_queues(void)
{
   tt_open();
   if (md_ctx->queues < 2)
      fail("tiles: one queue only");
   for (uint32_t i = 0; i < 200; i++) {
      tt_heap(130 + i, 4);
      tt_queue = i % 2;
      tt_map1(TT_BUFFER, 130 + i, 0, 0, 4);
      tt_fill(i % 4, (uint8_t)i);
      if (i >= 2)
         tt_destroy(130 + i - 2);
      if (i % 16 == 15)
         tt_wait();
   }
   tt_wait();
   tt_queue = 0;
   tt_first_byte(0);
   struct kh_obj *b = kh_obj_get(md_ctx, TT_BUFFER, KH_BUFFER);
   if (!b || !b->tiles)
      fail("tiles: no table");
   ctx_close_at(MD_CTX, tt_serial);
}

/* ---- what holds what ---------------------------------------------------- */

static struct kh_obj *
tt_obj(uint32_t id, uint32_t kind)
{
   ctx_consumed(MD_CTX);
   struct kh_obj *o = ctx_dead(md_ctx) ? NULL : kh_obj_get(md_ctx, id, kind);
   if (!o) {
      fprintf(stderr, "tiles: no object %u, error %u\n", id, md_ctx->hdr->error);
      exit(1);
   }
   return o;
}

static uint32_t
tt_status(uint32_t id)
{
   ctx_consumed(MD_CTX);
   return ((const struct kosm_value_slot *)(md_ctx->block + md_ctx->values_offset))[id].status;
}

static void
tt_holds(const struct kh_obj *o, uint64_t want, const char *what)
{
   ctx_consumed(MD_CTX);
   if (o->holds != want) {
      fprintf(stderr, "tiles: %s: held %llu times, not %llu\n", what, (unsigned long long)o->holds,
              (unsigned long long)want);
      exit(1);
   }
}

static void
tt_place_buffer(uint32_t id, uint32_t heap, uint64_t offset, uint64_t size)
{
   const struct kosm_create_buffer r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(r), 0), .id = id, .serial = id, .heap_id = heap,
      .offset = kosm_u64_make(offset), .size = kosm_u64_make(size),
   };
   rput(MD_CTX, &r, sizeof(r));
}

static struct kosm_create_texture
tt_over(uint32_t id, uint32_t buffer, bool texels)
{
   struct kosm_create_texture t = tt_texture_rec(id, 0x01);
   t.type = texels ? MTL_TEXTURE_TYPE_TEXTURE_BUFFER : MTL_TEXTURE_TYPE_2D;
   t.flags = KOSM_TEXTURE_LINEAR;
   t.levels = 1;
   t.width = 4096;
   t.height = texels ? 1 : 4;
   t.linear_stride = 16384;
   t.memory = (struct kosm_ref){KOSM_REF_BUFFER_BIT | buffer, 0};
   return t;
}

/* The object of the memory a thing lies in is there as long as the thing. */
static void
tt_parents(void)
{
   tt_open();
   for (uint32_t kind = 0; kind < 2; kind++) { /* a heap of tiles, one for placing */
      struct kosm_create_heap r = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(r), 0), .id = 150, .size = kosm_u64_make(1u << 20),
         .storage_mode = 2, .kind = kind ? 0 : KOSM_HEAP_TILES};
      rput(MD_CTX, &r, sizeof(r));
      struct kh_obj *heap = tt_obj(150, KH_HEAP);
      tt_place_buffer(151, 150, 0, 65536);
      tt_place_buffer(152, 150, 65536, 65536);
      tt_holds(heap, 3, "a heap with two buffers");
      /* every option a buffer may ask for, the cache mode that no heap has too */
      static const uint32_t options[] = {0, 1, 0x20, 0x21, 0x100, 0x101, 0x120, 0x121};
      for (uint32_t i = 0; i < 8; i++) {
         const struct kosm_create_buffer o = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(o), 0), .id = 160 + i, .serial = 160 + i, .heap_id = 150,
            .offset = kosm_u64_make(131072), .size = kosm_u64_make(65536), .options = options[i]};
         rput(MD_CTX, &o, sizeof(o));
         if (!tt_obj(160 + i, KH_BUFFER)->mtl)
            fail("tiles: no buffer in a heap with one of the options");
         tt_destroy(160 + i);
      }
      tt_mac_bytes();
      tt_holds(heap, 3, "a heap with two buffers again");
      tt_destroy(150);
      tt_mac_bytes(); /* graves are looked at */
      tt_holds(heap, 2, "a destroyed heap with two buffers");
      if (!heap->resident || !heap->mtl)
         fail("tiles: a heap in use is not resident");
      tt_destroy(151);
      tt_mac_bytes();
      tt_holds(heap, 1, "a destroyed heap with one buffer");
      tt_destroy(152);
      tt_mac_bytes();
   }
   /* a texel buffer, its buffer, and the heap behind that */
   tt_heap(150, 16);
   tt_buffer(151, 4);
   tt_map1(151, 150, 0, 0, 4);
   const struct kosm_create_texture t = tt_over(152, 151, true);
   rput(MD_CTX, &t, sizeof(t));
   struct kh_obj *heap = tt_obj(150, KH_HEAP), *buffer = tt_obj(151, KH_BUFFER);
   tt_holds(buffer, 2, "a buffer with a texture over it");
   tt_holds(heap, 5, "a heap with four tiles mapped");
   tt_destroy(151);
   tt_destroy(150);
   tt_mac_bytes();
   tt_holds(buffer, 1, "a destroyed buffer with a texture over it");
   tt_holds(heap, 4, "the heap behind it");
   if (!heap->resident || !buffer->resident)
      fail("tiles: what is behind a texel buffer is not resident");
   tt_destroy(152);
   tt_mac_bytes();
   /* an ordinary buffer too, with a texture of either kind */
   tt_place_buffer(151, 0, 0, 65536);
   for (uint32_t i = 0; i < 2; i++) {
      const struct kosm_create_texture l = tt_over(152 + i, 151, i);
      rput(MD_CTX, &l, sizeof(l));
   }
   buffer = tt_obj(151, KH_BUFFER);
   tt_holds(buffer, 3, "a buffer with two textures over it");
   tt_destroy(151);
   tt_mac_bytes();
   tt_holds(buffer, 2, "a destroyed buffer with two textures over it");
   ctx_close_at(MD_CTX, tt_serial); /* the rest goes in any order */
}

/* A guest can take a heap's tiles from two queues for as long as it likes. */
static void
tt_counts(void)
{
   tt_open();
   tt_heap(150, TT_BUFFER_TILES);
   struct kh_obj *heap = tt_obj(150, KH_HEAP), *b = tt_obj(TT_BUFFER, KH_BUFFER);
   for (uint32_t i = 0; i < 2000; i++) {
      tt_queue = i % 2;
      tt_map1(TT_BUFFER, 150, 0, 0, TT_BUFFER_TILES);
      if (i % 200 == 199)
         tt_wait();
   }
   tt_queue = 0;
   tt_mac_bytes();
   tt_holds(heap, 1 + TT_BUFFER_TILES + b->tiles->held_count, "a heap mapped from two queues");
   if (b->tiles->held_count > 1)
      fail("tiles: a heap noted twice");
   /* as if there had been 2^32 of them */
   heap->holds += UINT32_MAX - TT_BUFFER_TILES;
   tt_map1(TT_BUFFER, 150, 0, 0, TT_BUFFER_TILES);
   tt_map1(TT_BUFFER, 0, 0, 0, TT_BUFFER_TILES);
   tt_mac_bytes();
   tt_holds(heap, 1ull + UINT32_MAX - TT_BUFFER_TILES + b->tiles->held_count, "a heap with many holds");
   heap->holds -= UINT32_MAX - TT_BUFFER_TILES;
   tt_destroy(150);
   tt_mac_bytes();
   ctx_close_at(MD_CTX, tt_serial);
}

/* A heap that got no memory: what is placed in it says so, wherever it lies. */
static void
tt_no_memory(void)
{
   tt_open();
   tt_obj(TT_BUFFER, KH_BUFFER);
   kh_x_tile_heap_test_fail = 1;
   tt_heap(150, 16);
   tt_place_buffer(151, 150, 256, 4096);
   tt_place_buffer(152, 150, 65536, 65536);
   tt_obj(152, KH_BUFFER);
   if (tt_status(151) != KOSM_ERR_NO_MEMORY || tt_status(152) != KOSM_ERR_NO_MEMORY)
      fail("tiles: a buffer in a heap without memory");
   tt_destroy(150);
   tt_destroy(151);
   tt_mac_bytes();
   ctx_close_at(MD_CTX, tt_serial);
}

/* The twin of a texture with a tail of many tiles: "resident" for all or none. */
static void
tt_twin_tail(void)
{
   tt_open();
   struct kosm_create_texture t = tt_texture_rec(150, 0x03);
   t.flags |= KOSM_TEXTURE_CODES;
   t.width = 16384;
   t.height = 128;
   t.levels = 15;
   rput(MD_CTX, &t, sizeof(t));
   const struct kh_tiles *tiles = tt_obj(150, KH_TEXTURE)->tiles;
   const uint32_t all = tiles->width[tiles->tail], half = all / 2;
   if (all < 2 || tiles->tail >= tiles->levels)
      fail("tiles: no tail of more than one tile");
   tt_heap(151, all);
   tt_heap(152, all);
   const struct { uint32_t heap, x, width, mapped; } step[] = {
      {151, 0, half, half}, {151, 0, half, half}, {152, half, all - half, all}, {152, 0, 1, all},
      {0, 0, half, all - half}, {0, 0, 1, all - half}, {151, 0, half, all}, {0, all - 1, 1, all - 1}, {0, 0, all, 0}};
   for (uint32_t i = 0; i < sizeof(step) / sizeof(step[0]); i++) {
      const struct kosm_tile_op op = {150, step[i].heap, 0, step[i].x, step[i].width, .height = 1,
                                      .level = tiles->tail};
      tt_map(&op, 1);
      ctx_consumed(MD_CTX);
      if (tiles->tail_mapped[0] != step[i].mapped) {
         fprintf(stderr, "tiles: step %u: %u tiles of the tail, not %u\n", i, tiles->tail_mapped[0], step[i].mapped);
         exit(1);
      }
      struct kh_tiles copy = *tiles;
      uint8_t on[64];
      uint32_t mapped = tiles->tail_mapped[0];
      if (all > sizeof(on))
         fail("tiles: a longer tail than thought");
      memcpy(on, tiles->tail_on, all);
      copy.tail_on = on;
      copy.tail_mapped = &mapped;
      if (kh_twin_tail(&copy, &op, step[i].heap != 0) != (step[i].mapped == all))
         fail("tiles: the same operation on the tail again");
   }
   tt_wait();
   ctx_close_at(MD_CTX, tt_serial);
}

/* ---- refusals ---------------------------------------------------------- */

static void
tt_refused(const char *what, uint32_t want)
{
   ctx_consumed(MD_CTX);
   const uint32_t got = ctx_dead(md_ctx) ? md_ctx->hdr->error : 0;
   if (got != want) {
      fprintf(stderr, "tiles: %s: error %u, wanted %u\n", what, got, want);
      exit(1);
   }
   ctx_close_at(MD_CTX, tt_serial);
   tt_open();
}

#define TT_OP(what, want, ...)                                                \
   do {                                                                       \
      struct kosm_tile_op op = {TT_BUFFER, TT_HEAP1, 0, 0, 1, .height = 1};   \
      __VA_ARGS__;                                                            \
      tt_map(&op, 1);                                                         \
      tt_refused(what, want);                                                 \
   } while (0)

#define TT_TEX(what, want, ...)                                               \
   do {                                                                       \
      struct kosm_create_texture t = tt_texture_rec(140, 0x05);               \
      __VA_ARGS__;                                                            \
      rput(MD_CTX, &t, sizeof(t));                                            \
      tt_refused(what, want);                                                 \
   } while (0)

#define TT_REC(what, want, type, ...)                                         \
   do {                                                                       \
      struct type r = {__VA_ARGS__};                                          \
      rput(MD_CTX, &r, sizeof(r));                                            \
      tt_refused(what, want);                                                 \
   } while (0)

static void
tt_refusals(void)
{
   tt_open();
   TT_OP("nothing wrong", 0, );
   TT_OP("the last tile", 0, op.x = TT_BUFFER_TILES - 1; op.heap_tile = 47);
   TT_OP("no resource", KOSM_ERR_ID, op.resource = 9999);
   TT_OP("a heap as the resource", KOSM_ERR_ID, op.resource = TT_HEAP2);
   TT_OP("no heap", KOSM_ERR_ID, op.heap = 9999);
   TT_OP("a buffer as the heap", KOSM_ERR_ID, op.heap = TT_BUFFER);
   TT_OP("past the buffer", KOSM_ERR_RANGE, op.x = TT_BUFFER_TILES);
   TT_OP("over the buffer's end", KOSM_ERR_RANGE, op.x = TT_BUFFER_TILES - 1; op.width = 2);
   TT_OP("a width that wraps", KOSM_ERR_RANGE, op.x = 2; op.width = UINT32_MAX);
   TT_OP("no width", KOSM_ERR_RANGE, op.width = 0);
   TT_OP("no height", KOSM_ERR_RANGE, op.height = 0);
   TT_OP("a buffer's second row", KOSM_ERR_RANGE, op.y = 1);
   TT_OP("a buffer's slice", KOSM_ERR_RANGE, op.slice = 1);
   TT_OP("a buffer's level", KOSM_ERR_RANGE, op.level = 1);
   TT_OP("past the heap", KOSM_ERR_RANGE, op.heap_tile = 48);
   TT_OP("over the heap's end", KOSM_ERR_RANGE, op.heap_tile = 40; op.width = 9);
   TT_OP("a heap tile that wraps", KOSM_ERR_RANGE, op.heap_tile = UINT32_MAX; op.width = 2);
   TT_OP("a heap tile without a heap", KOSM_ERR_RANGE, op.heap = 0; op.heap_tile = 1);
   TT_OP("a texture's tail", 0, op.resource = TT_TEX_A; op.level = 3);
   TT_OP("a level behind the tail", KOSM_ERR_RANGE, op.resource = TT_TEX_A; op.level = 4);
   TT_OP("a box past the level", KOSM_ERR_RANGE, op.resource = TT_TEX_A; op.level = 1; op.y = 1; op.height = 2);
   TT_OP("a texture's slice", KOSM_ERR_RANGE, op.resource = TT_TEX_A; op.slice = 1);
   {
      struct kosm_tile_op ops[KOSM_TILE_OPS_MAX + 1];
      for (uint32_t i = 0; i <= KOSM_TILE_OPS_MAX; i++)
         ops[i] = (struct kosm_tile_op){TT_BUFFER, TT_HEAP1, 0, 0, 1, .height = 1};
      tt_map(ops, KOSM_TILE_OPS_MAX);
      tt_refused("as many operations as there may be", 0);
      tt_map(ops, KOSM_TILE_OPS_MAX + 1);
      tt_refused("one operation too many", KOSM_ERR_OP);
      tt_map(ops, 0);
      tt_refused("no operation", KOSM_ERR_OP);
      tt_no[0] = 1;
      tt_map(ops, 1);
      tt_refused("a commit number too high", KOSM_ERR_RANGE);
      tt_queue = 1;
      tt_no[1] = 0;
      md_ctx->queues = 1; /* the test contexts have more */
      tt_map(ops, 1);
      tt_refused("a queue that is not there", KOSM_ERR_RANGE);
      ops[1].resource = 9999;
      tt_map(ops, 2);
      tt_refused("a bad operation behind a good one", KOSM_ERR_ID);
   }
   TT_TEX("a tiled texture", 0, );
   TT_TEX("a texture over a tiled buffer that is not one of texels", KOSM_ERR_RANGE, t = tt_over(140, TT_BUFFER, false));
   TT_TEX("a twin's id for one that is not written", KOSM_ERR_RANGE, t.linear_stride = TT_TWIN_B);
   TT_TEX("a twin's twin", KOSM_ERR_RANGE, t.flags |= KOSM_TEXTURE_CODES; t.usage = 3; t.linear_stride = TT_TWIN_B);
   TT_TEX("a 3D one", KOSM_ERR_RANGE, t.type = MTL_TEXTURE_TYPE_3D; t.width = t.height = 64; t.levels = 1);
   TT_TEX("a linear one", KOSM_ERR_RANGE, t.flags |= KOSM_TEXTURE_LINEAR);
   TT_TEX("one with memory", KOSM_ERR_RANGE, t.memory.offset = 4);
   TT_TEX("one with stencil", KOSM_ERR_RANGE, t.pixel_format = 260);
#define TT_BLOCKS t.flags |= KOSM_TEXTURE_BLOCKS, t.pixel_format = 103, t.width = t.height = 512, t.levels = 1, t.usage = 3
   {
      struct kosm_create_texture t = tt_texture_rec(TT_TWIN_BLOCKS, 0x03);
      TT_BLOCKS;
      t.flags = KOSM_TEXTURE_TILED | KOSM_TEXTURE_CODES;
      rput(MD_CTX, &t, sizeof(t));
      t.id = t.serial = 140;
      t.flags = KOSM_TEXTURE_TILED | KOSM_TEXTURE_BLOCKS;
      t.linear_stride = TT_TWIN_BLOCKS;
      rput(MD_CTX, &t, sizeof(t));
      if (!tt_obj(140, KH_TEXTURE)->mtl)
         fail("tiles: no texture of blocks with its twin");
      tt_refused("one of blocks with its twin", 0);
   }
   TT_TEX("one of blocks", 0, TT_BLOCKS);
   TT_TEX("one of blocks that is not tiled", KOSM_ERR_RANGE, TT_BLOCKS; t.flags = KOSM_TEXTURE_BLOCKS);
   TT_TEX("one of blocks with 16 bytes", KOSM_ERR_RANGE, TT_BLOCKS; t.pixel_format = 123);
   TT_TEX("one of blocks that is compressed", KOSM_ERR_RANGE, TT_BLOCKS; t.pixel_format = 130; t.usage = 1);
   TT_TEX("one of blocks with levels", KOSM_ERR_RANGE, TT_BLOCKS; t.levels = 2);
   TT_TEX("one of blocks with a part of a tile", KOSM_ERR_RANGE, TT_BLOCKS; t.width = 576);
   TT_TEX("one of blocks with a part of a tile below", KOSM_ERR_RANGE, TT_BLOCKS; t.height = 544);
   TT_TEX("a cube of blocks", KOSM_ERR_RANGE, TT_BLOCKS; t.type = MTL_TEXTURE_TYPE_CUBE);
   TT_TEX("a twin for codes", 0, t.flags |= KOSM_TEXTURE_CODES; t.usage = 3);
   TT_TEX("a twin of one that is not written", KOSM_ERR_RANGE, t.flags |= KOSM_TEXTURE_CODES; t.usage = 1);
   TT_TEX("a twin of blocks", KOSM_ERR_RANGE, TT_BLOCKS; t.flags |= KOSM_TEXTURE_CODES);
   TT_TEX("a twin that is not tiled", KOSM_ERR_RANGE, t.flags = KOSM_TEXTURE_CODES; t.usage = 3);
   TT_TEX("more tiles than a resource may have", KOSM_ERR_LIMIT, t.type = MTL_TEXTURE_TYPE_2D_ARRAY;
          t.width = t.height = 16384; t.levels = 1; t.layers = 2048);
   TT_REC("a tile heap of half a tile", KOSM_ERR_RANGE, kosm_create_heap,
          .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(struct kosm_create_heap), 0), .id = 140,
          .size = kosm_u64_make(32768), .storage_mode = 2, .kind = KOSM_HEAP_TILES);
   TT_REC("a tile heap larger than a buffer", KOSM_ERR_RANGE, kosm_create_heap,
          .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(struct kosm_create_heap), 0), .id = 140,
          .size = kosm_u64_make(1ull << 60), .storage_mode = 2, .kind = KOSM_HEAP_TILES);
   TT_REC("a shared tile heap", KOSM_ERR_RANGE, kosm_create_heap,
          .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(struct kosm_create_heap), 0), .id = 140,
          .size = kosm_u64_make(65536), .storage_mode = 0, .kind = KOSM_HEAP_TILES);
   TT_REC("a tiled buffer in a heap", KOSM_ERR_RANGE, kosm_create_buffer,
          .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(struct kosm_create_buffer), KOSM_BUFFER_TILED),
          .id = 140, .heap_id = TT_HEAP1, .size = kosm_u64_make(65536), .options = 0x20);
   TT_REC("a tiled buffer of a page", KOSM_ERR_RANGE, kosm_create_buffer,
          .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(struct kosm_create_buffer), KOSM_BUFFER_TILED),
          .id = 140, .size = kosm_u64_make(16384), .options = 0x20);
   /* shaders write only a texture whose twin is there and alike */
   for (uint32_t i = 0; i < 8; i++) {
      struct kosm_create_texture t = tt_texture_rec(143 + i, 0x03);
      t.linear_stride = TT_TWIN_B;
      switch (i) {
      case 1: t.linear_stride = 0; break;
      case 2: t.linear_stride = TT_TEX_A; break; /* no twin */
      case 3: t.linear_stride = 9999; break;
      case 4: t.width = 256; break;
      case 5: t.levels = 3; break;
      case 6: t.pixel_format = 115; break;
      case 7: t.usage = 0x21; t.pixel_format = 53 /* R32Uint */; t.linear_stride = 0; break; /* atomics write too */
      }
      rput(MD_CTX, &t, sizeof(t));
      const struct kh_obj *o = tt_obj(143 + i, KH_TEXTURE);
      if ((o->mtl != NULL) != (i == 0) || (tt_status(143 + i) == 0) != (i == 0)) {
         fprintf(stderr, "tiles: a written texture, way %u: made %d, status %u\n", i, o->mtl != NULL, tt_status(143 + i));
         exit(1);
      }
   }
   tt_destroy(TT_TWIN_B);
   tt_mac_bytes();
   if (!kh_obj_get(md_ctx, 143, KH_TEXTURE)->under->mtl)
      fail("tiles: a twin went before its texture");
   /* a texel buffer over a tiled buffer is one of Metal's */
   struct kosm_create_texture tb = tt_texture_rec(141, 0x03);
   tb.type = MTL_TEXTURE_TYPE_TEXTURE_BUFFER;
   tb.flags = KOSM_TEXTURE_LINEAR;
   tb.height = tb.levels = 1;
   tb.width = 16384;
   tb.linear_stride = 65536;
   tb.memory = (struct kosm_ref){KOSM_REF_BUFFER_BIT | TT_BUFFER, 65536};
   rput(MD_CTX, &tb, sizeof(tb));
   ctx_consumed(MD_CTX);
   if (ctx_dead(md_ctx) || !kh_obj_get(md_ctx, 141, KH_TEXTURE)->mtl)
      fail("tiles: no texel buffer over a tiled buffer");
   /* the query's answer is what the texture has */
   const struct kosm_query_tiled_texture q = {
      KOSM_HDR(KOSM_OP_QUERY_TILED_TEXTURE, KOSM_WORDS(q), 0), .slot = 142, .serial = 5, .width = TT_SIDE,
      .height = TT_SIDE, .layers = 1, .pixel_format = 70, .type = MTL_TEXTURE_TYPE_2D, .levels = 10, .usage = 5};
   rput(MD_CTX, &q, sizeof(q));
   ctx_consumed(MD_CTX);
   const struct kosm_value_slot *s =
      (const struct kosm_value_slot *)(md_ctx->block + md_ctx->values_offset) + 142;
   if (ctx_dead(md_ctx) || s->serial != 5 || s->value != kosm_tiled_pack(3, 7, 7, 1))
      fail("tiles: the query's answer");
   ctx_close_at(MD_CTX, tt_serial);
}
