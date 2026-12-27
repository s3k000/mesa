/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * A made input of tiled resources (kosm_tiles.h): heaps, buffers and textures
 * made, mapped from two queues, used and destroyed in many orders. Part of
 * kosm_host_seeds.h.
 */

#define ST_HEAP     300u              /* 4 of 64 tiles */
#define ST_BUFFER   310u              /* 4 of 32 */
#define ST_PLACED   330u              /* 4: buffers in heaps, texel buffers */
#define ST_VIEW     340u              /* 4: views of the first four textures, and of each other */
#define ST_TEXTURE  320u              /* 6: 2D, array, cube, depth, blocks, the twin of these */

static void
st_heap(struct sb *b, uint32_t i)
{
   const struct kosm_create_heap r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(r), 0), .id = ST_HEAP + i,
      .size = kosm_u64_make(64 * KOSM_TILE_BYTES), .storage_mode = 2, .kind = KOSM_HEAP_TILES};
   SB_RING(b, r);
}

static void
st_buffer(struct sb *b, uint32_t i)
{
   const struct kosm_create_buffer r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(r), KOSM_BUFFER_TILED), .id = ST_BUFFER + i,
      .serial = i + 1, .size = kosm_u64_make(32 * KOSM_TILE_BYTES), .options = 0x20};
   SB_RING(b, r);
}

static struct kosm_create_texture
st_texture_rec(uint32_t i)
{
   static const uint8_t type[6] = {MTL_TEXTURE_TYPE_2D, MTL_TEXTURE_TYPE_2D_ARRAY, MTL_TEXTURE_TYPE_CUBE,
                                   MTL_TEXTURE_TYPE_2D, MTL_TEXTURE_TYPE_2D, MTL_TEXTURE_TYPE_2D};
   static const uint16_t format[6] = {70, 130 /* BC1 */, 115, 252 /* depth */, 103 /* RG32Uint */, 103};
   return (struct kosm_create_texture){
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(struct kosm_create_texture), 0),
      .id = ST_TEXTURE + i, .serial = i + 1, .memory = {KOSM_REGION_PRIVATE, 0}, .type = type[i],
      .pixel_format = format[i], .width = 512, .height = 512, .depth = 1, .layers = i == 1 ? 3 : 1,
      .levels = i >= 4 ? 1 : 10, .samples = 1, .usage = i == 1 ? 1 : i >= 4 ? 3 : 5,
      .linear_stride = i == 4 ? ST_TEXTURE + 5 : 0,
      .flags = KOSM_TEXTURE_TILED | (i == 4 ? KOSM_TEXTURE_BLOCKS : i == 5 ? KOSM_TEXTURE_CODES : 0)};
}

static struct kosm_tile_op
st_op(uint64_t *s)
{
   struct kosm_tile_op op = {.width = 1 + below(s, 4), .height = 1};
   if (below(s, 2)) {
      op.resource = ST_BUFFER + below(s, 4);
      op.x = below(s, 32 - op.width + 1);
   } else {
      const uint32_t i = below(s, 6);
      op.resource = ST_TEXTURE + i;
      op.slice = (uint16_t)(i == 1 ? below(s, 3) : i == 2 ? below(s, 6) : 0);
      if (i == 1) { /* one tile by two */
         op.width = 1;
         op.y = (uint16_t)below(s, 2);
      } else if (i >= 4 || below(s, 4)) {
         op.y = (uint16_t)below(s, 3);
         op.height = (uint16_t)(1 + below(s, 2));
      } else {
         op.width = 1;
         op.level = (uint16_t)(1 + below(s, 3));
      }
   }
   if (below(s, 3)) {
      op.heap = ST_HEAP + below(s, 4);
      op.heap_tile = below(s, 64 - op.width * op.height + 1);
   }
   return op;
}

static void
st_map(struct sb *b, uint64_t *s, uint32_t queue)
{
   uint32_t rec[4 + KOSM_TILE_OPS_MAX * 7];
   const uint32_t count = 1 + below(s, below(s, 6) ? 4 : KOSM_TILE_OPS_MAX), words = 4 + count * 7;
   const uint64_t no = ++b->commits[queue];
   rec[0] = KOSM_HDR(KOSM_OP_COMMIT, words, queue | KOSM_COMMIT_TILES << 8);
   rec[1] = 0;
   rec[2] = (uint32_t)no;
   rec[3] = (uint32_t)(no >> 32);
   for (uint32_t i = 0; i < count; i++) {
      const struct kosm_tile_op op = st_op(s);
      memcpy(rec + 4 + i * 7, &op, sizeof(op));
   }
   sb_event(b, KOSM_DUMP_R, 0, 0, rec, words * 4);
}

static struct sb *
seed_tiles(void)
{
   uint64_t s = 77;
   uint32_t placed = 0, viewed = 0;
   struct sb *b = sb_new();
   const struct kosm_create_texture blocks = st_texture_rec(4), twin = st_texture_rec(5);
   SB_RING(b, twin);
   SB_RING(b, blocks);
   for (uint32_t i = 0; i < 4; i++) {
      const struct kosm_create_texture t = st_texture_rec(i);
      const struct kosm_query_tiled_texture q = {
         KOSM_HDR(KOSM_OP_QUERY_TILED_TEXTURE, KOSM_WORDS(q), 0), .slot = 900 + i, .serial = 1,
         .width = t.width, .height = t.height, .layers = t.layers, .pixel_format = t.pixel_format,
         .type = t.type, .levels = t.levels, .usage = t.usage};
      SB_RING(b, q);
      SB_RING(b, t);
      st_heap(b, i);
      st_buffer(b, i);
   }
   for (uint32_t i = 0; i < 60; i++) {
      const uint32_t queue = below(&s, 2), one = below(&s, 4);
      st_map(b, &s, queue);
      if (below(&s, 2)) {
         /* between buffers 0 and 1, which stay: a stream looks its objects up
          * when it is encoded */
         const struct kosm_s_copy_buffer c = {
            KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(c), 0), {KOSM_REF_BUFFER_BIT | (ST_BUFFER + one % 2), 65536},
            {KOSM_REF_BUFFER_BIT | (ST_BUFFER + 1 - one % 2), 0}, 131072};
         sb_begin(b);
         sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
         SB_PUT(b, c);
         sb_word(b, KOSM_OP_S_END_ENCODER, 0);
         sb_commit(b, queue, 0);
      }
      if (!below(&s, 4)) { /* a buffer in a heap and a texel buffer over a tiled one, which may outlive both */
         const uint32_t d[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), ST_PLACED + one};
         const struct kosm_create_buffer in = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(in), 0), .id = ST_PLACED + one, .serial = i + 100,
            .heap_id = ST_HEAP + one, .offset = kosm_u64_make(65536 * below(&s, 60)), .size = kosm_u64_make(4096 << below(&s, 5))};
         const struct kosm_create_texture over = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(over), 0), .id = ST_PLACED + one, .serial = i + 100,
            .memory = {KOSM_REF_BUFFER_BIT | (ST_BUFFER + 2 + one % 2), 65536}, .type = MTL_TEXTURE_TYPE_TEXTURE_BUFFER,
            .pixel_format = 70, .width = 16384, .height = 1, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
            .usage = 1, .flags = KOSM_TEXTURE_LINEAR, .linear_stride = 65536};
         if (placed >> one & 1)
            SB_RING(b, d);
         placed |= 1u << one;
         if (one < 2)
            SB_RING(b, in);
         else
            SB_RING(b, over);
      }
      if (!below(&s, 3)) { /* a view, or a view of one, which may outlive the texture */
         const uint32_t of = below(&s, 4), chain = viewed >> of & 1 && of != one && below(&s, 2);
         const uint32_t d[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), ST_VIEW + one};
         const struct kosm_create_view v = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_VIEW, KOSM_WORDS(v), 0), .id = ST_VIEW + one, .serial = i + 100,
            .texture = (chain ? ST_VIEW : ST_TEXTURE) + of, .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .pixel_format = st_texture_rec(of).pixel_format, .samples = 1, .num_levels = 1, .num_layers = 1,
            .swizzle = {0, 1, 2, 3}};
         if (viewed >> one & 1)
            SB_RING(b, d);
         viewed |= 1u << one;
         SB_RING(b, v);
      }
      const uint32_t what = below(&s, 8);
      if (what < 3) { /* one goes, mapped or not, and another takes its id */
         const uint32_t d[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1),
                                what == 0 ? ST_HEAP + one : what == 1 ? ST_BUFFER + 2 + one % 2 : ST_TEXTURE + one};
         SB_RING(b, d);
         if (what == 0) {
            st_heap(b, one);
         } else if (what == 1) {
            st_buffer(b, 2 + one % 2);
         } else {
            const struct kosm_create_texture t = st_texture_rec(one);
            SB_RING(b, t);
         }
      }
   }
   return b;
}
