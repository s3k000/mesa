/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Inputs made here instead of dumped from a guest. Part of kosm_host_fuzz.c.
 *
 * GPU addresses and tokens are the helper's and new in every run, so an input
 * holds a mark in their place: two words, the second KFZ_ADDRESS | region (the
 * first is the offset in it) or KFZ_TOKEN | value slot (the first is added to
 * the slot's value). play() puts the real one there as it writes the bytes
 * into the region or the ring. A dump of a guest has no such words.
 */

#define KFZ_MARK      0xffff0000u
#define KFZ_ADDRESS   0xf0a50000u
#define KFZ_TOKEN     0xf0a60000u

/* A copy of bytes with the marks replaced, or p itself when there is none. */
static const uint8_t *
marks_resolve(uint32_t ctx, const uint8_t *p, uint32_t bytes)
{
   static uint32_t *copy;
   static uint32_t room;
   struct kh_ctx *c = ctx_of(ctx);
   const uint32_t words = bytes / 4;
   bool any = false;
   for (uint32_t i = 1; i < words && !any; i++) {
      uint32_t hi;
      memcpy(&hi, p + i * 4, 4);
      any = (hi & KFZ_MARK) == KFZ_ADDRESS || (hi & KFZ_MARK) == KFZ_TOKEN;
   }
   if (!any || ctx_dead(c))
      return p;
   if (bytes > room) {
      room = bytes;
      copy = realloc(copy, room + 4);
      if (!copy)
         fail("out of memory");
   }
   memcpy(copy, p, bytes);
   for (uint32_t i = 1; i < words; i++) {
      const uint32_t at = copy[i] & ~KFZ_MARK;
      uint64_t v = copy[i - 1];
      if ((copy[i] & KFZ_MARK) == KFZ_ADDRESS) {
         const struct kh_region *r = kh_region_get(c, at);
         v += r ? r->gpu : 0;
      } else if ((copy[i] & KFZ_MARK) == KFZ_TOKEN) {
         const struct kosm_value_slot *s = (void *)(c->block + c->values_offset);
         v += at < c->values_count ? s[at].value : 0;
      } else {
         continue;
      }
      copy[i - 1] = (uint32_t)v;
      copy[i] = (uint32_t)(v >> 32);
      i++;
   }
   return (const uint8_t *)copy;
}

static struct kosm_u64
mark_address(uint32_t region, uint32_t offset)
{
   return (struct kosm_u64){offset, KFZ_ADDRESS | region};
}

static struct kosm_u64
mark_token(uint32_t slot, uint32_t add)
{
   return (struct kosm_u64){add, KFZ_TOKEN | slot};
}

#define SB_CTX      50u
#define SB_GPA      (512ull << 20)
#define SB_STREAMS  1u                 /* region of streams, and blobs in its upper half */
#define SB_DATA     2u                 /* region of everything else */
#define SB_BYTES    (8u << 20)         /* of each */
#define SB_CHUNK    65536u

/* An input being made: one context, its regions, the stream being written. */
struct sb {
   struct input in;
   uint64_t commits[2];
   uint32_t next, blob;               /* the next stream's and blob's offset */
   uint32_t at;                       /* bytes of the stream so far */
   uint8_t stream[SB_CHUNK];
};

static void
sb_event(struct sb *b, uint32_t type, uint32_t region, uint64_t where, const void *p, uint32_t bytes)
{
   uint8_t *own = in_own(&b->in, bytes);
   memcpy(own, p, bytes);
   const struct ev e = {type, SB_CTX, region, bytes, where, own};
   in_push(&b->in, &e);
}

static struct sb *
sb_new(void)
{
   struct sb *b = calloc(1, sizeof(*b));
   if (!b)
      fail("out of memory");
   b->in.kring_size = 64u << 10;
   b->blob = SB_BYTES / 2;
   struct kosm_k_ctx_open o;
   ctx_open_rec(&o, SB_CTX, SB_GPA, 1);
   sb_event(b, KOSM_DUMP_K, 0, 0, &o, sizeof(o));
   for (uint32_t i = SB_STREAMS; i <= SB_DATA; i++) {
      struct kosm_k_region_new r;
      region_rec(&r, SB_CTX, i, SB_GPA + (1u << 20) + (i - 1) * (uint64_t)SB_BYTES, SB_BYTES);
      if (i == SB_DATA)
         r.flags = 0;
      sb_event(b, KOSM_DUMP_K, 0, 0, &r, sizeof(r));
   }
   return b;
}

static void
sb_free(struct sb *b)
{
   in_free(&b->in);
   free(b);
}

#define SB_RING(b, ...) sb_event(b, KOSM_DUMP_R, 0, 0, &(__VA_ARGS__), sizeof(__VA_ARGS__))
#define SB_PUT(b, ...)  sb_put(b, &(__VA_ARGS__), sizeof(__VA_ARGS__))

static void
sb_put(struct sb *b, const void *rec, uint32_t bytes)
{
   if (b->at + bytes + 4 > SB_CHUNK)
      fail("a made stream is too long");
   memcpy(b->stream + b->at, rec, bytes);
   b->at += bytes;
}

static void
sb_word(struct sb *b, uint32_t op, uint32_t arg)
{
   const uint32_t w = KOSM_HDR(op, 1, arg);
   sb_put(b, &w, 4);
}

static void
sb_begin(struct sb *b)
{
   const struct kosm_s_begin r = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0), 0};
   b->at = 0;
   SB_PUT(b, r);
}

/* The stream so far as one commit. */
static void
sb_commit(struct sb *b, uint32_t queue, uint32_t flags)
{
   sb_word(b, KOSM_OP_S_END, 0);
   if (b->next + b->at > SB_BYTES / 2)
      fail("a made input has too many streams");
   sb_event(b, KOSM_DUMP_S, SB_STREAMS, b->next, b->stream, b->at);
   const uint64_t no = ++b->commits[queue];
   const uint32_t rec[6] = {KOSM_HDR(KOSM_OP_COMMIT, 6, queue | flags << 8), 0, (uint32_t)no,
                            (uint32_t)(no >> 32), SB_STREAMS, b->next};
   SB_RING(b, rec);
   b->next += (b->at + 255u) & ~255u;
   b->at = 0;
}

/* Bytes of a data region, there before what comes after. */
static void
sb_data(struct sb *b, uint32_t offset, const void *p, uint32_t bytes)
{
   sb_event(b, KOSM_DUMP_B, SB_DATA, offset, p, bytes);
}

static void
sb_texture(struct sb *b, uint32_t id, uint32_t format, uint32_t samples, uint32_t layers,
           uint32_t usage)
{
   const struct kosm_create_texture t = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(t), 0),
      .id = id, .serial = id, .memory = {KOSM_REGION_PRIVATE, 0},
      .type = samples > 1 ? (layers > 1 ? MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE : MTL_TEXTURE_TYPE_2D_MULTISAMPLE)
                          : (layers > 1 ? MTL_TEXTURE_TYPE_2D_ARRAY : MTL_TEXTURE_TYPE_2D),
      .pixel_format = (uint16_t)format, .width = 64, .height = 64, .depth = 1, .layers = layers,
      .levels = 1, .samples = (uint8_t)samples, .usage = usage,
   };
   SB_RING(b, t);
}

/* ------------------------------------------------------------------------
 * The seeds every fuzz run has beside those it is given: mesh draws and ranges,
 * acceleration structures of both versions and tiled resources, on two queues. Not for run
 * --gpu: their builds share scratch and leave barriers out, and the GPU may
 * hang on that. The rt-v2 test "churn" is the one for the GPU.
 * ------------------------------------------------------------------------ */

#define SEEDS_MADE 5u

/* where the data region of each has what */
#define SD_GEOMETRY  0u
#define SD_VERTICES  65536u
#define SD_INSTANCES 131072u
#define SD_ARGUMENTS 196608u
#define SD_RESULTS   262144u
#define SD_SCRATCH   (1u << 20)
#define SD_ROOM      262144u           /* scratch of one build */

/* A kernel's position has three components, as KosmicKrisp's have: Metal's
 * validation layer ends the process on a dispatch of more dimensions than it
 * has, which the helper cannot know of a function. */
static const char *const seed_msl =
   "#include <metal_stdlib>\nusing namespace metal;\n"
   "struct P { float x[4]; };\nstruct V { float4 p [[position]]; };\n"
   "[[object, max_total_threadgroups_per_mesh_grid(8)]] void ob(object_data P &p [[payload]],\n"
   "   mesh_grid_properties g, uint i [[threadgroup_position_in_grid]]) { p.x[0] = i; g.set_threadgroups_per_grid(uint3(1)); }\n"
   "[[mesh]] void ms(mesh<V, void, 3, 1, topology::triangle> m, const object_data P &p [[payload]], uint i [[thread_index_in_threadgroup]]) {\n"
   "   m.set_primitive_count(1); if (i < 3) { m.set_vertex(i, V{float4(i & 1, i >> 1, p.x[0], 1)}); m.set_index(i, i); } }\n"
   "[[mesh]] void mo(mesh<V, void, 3, 1, topology::triangle> m, uint i [[thread_index_in_threadgroup]]) {\n"
   "   m.set_primitive_count(1); if (i < 3) { m.set_vertex(i, V{float4(i & 1, i >> 1, 0, 1)}); m.set_index(i, i); } }\n"
   "vertex V vs(uint i [[vertex_id]]) { return V{float4(i & 1, i >> 1, 0, 1)}; }\n"
   "fragment float4 fs() { return 1; }\n"
   "kernel void cs(device uint *o [[buffer(0)]], uint3 i [[thread_position_in_grid]]) { o[i.x] = i.x; }\n";

static void
sb_functions_of(struct sb *b, const char *msl, uint32_t library, const char *const *names, uint32_t first)
{
   const uint32_t bytes = (uint32_t)strlen(msl);
   sb_event(b, KOSM_DUMP_B, SB_STREAMS, b->blob, msl, bytes);
   const struct kosm_create_library l = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_LIBRARY, KOSM_WORDS(l), KOSM_LIBRARY_MSL), .id = library,
      .blob = {SB_STREAMS, b->blob}, .size = bytes};
   SB_RING(b, l);
   b->blob += (bytes + 255u) & ~255u;
   for (uint32_t i = 0; names[i]; i++) {
      uint32_t rec[16] = {0};
      struct kosm_create_function *f = (void *)rec;
      const uint32_t n = (uint32_t)strlen(names[i]) + 1, words = KOSM_WORDS(*f) + (n + 3) / 4;
      f->hdr = KOSM_HDR(KOSM_OP_CREATE_FUNCTION, words, 0);
      f->id = first + i;
      f->library = library;
      f->name_bytes = n;
      memcpy(f + 1, names[i], n);
      sb_event(b, KOSM_DUMP_R, 0, 0, rec, words * 4);
   }
}

static void
sb_functions(struct sb *b, uint32_t library, const char *const *names, uint32_t first)
{
   sb_functions_of(b, seed_msl, library, names, first);
}

static void
sb_render(struct sb *b, uint32_t texture)
{
   const struct {
      struct kosm_s_render_begin b;
      struct kosm_attachment a;
   } r = {.b = {.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, KOSM_WORDS(r), 1), .width = 64, .height = 64,
                .layers = 1, .samples = 1},
          .a = {.texture = texture, .actions = 1u << KOSM_ATT_STORE_SHIFT}};
   SB_PUT(b, r);
}

static void
sb_mesh_draws(struct sb *b, uint32_t pipeline, uint32_t object)
{
   sb_word(b, KOSM_OP_S_RENDER_PIPELINE, pipeline);
   const struct kosm_s_draw_mesh d = {KOSM_HDR(KOSM_OP_S_DRAW_MESH, KOSM_WORDS(d), 0), {2, 1, 1},
                                      {object, object, object}, {3, 1, 1}};
   const struct kosm_s_draw_mesh_indirect i = {
      KOSM_HDR(KOSM_OP_S_DRAW_MESH_INDIRECT, KOSM_WORDS(i), 0), mark_address(SB_DATA, SD_ARGUMENTS + 16),
      {object, object, object}, {3, 1, 1}};
   SB_PUT(b, d);
   SB_PUT(b, i);
}

static struct sb *
seed_mesh(void)
{
   struct sb *b = sb_new();
   sb_texture(b, 10, KH_SHOW_BGRA8, 1, 1, 5);
   sb_functions(b, 20, (const char *const[]){"ob", "ms", "mo", "fs", "vs", "cs", NULL}, 21);
   for (uint32_t i = 0; i < 2; i++) {
      const struct kosm_create_mesh_pipeline p = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_MESH_PIPELINE, KOSM_WORDS(p), 0), .id = 40 + i,
         .object_fn = i ? 0 : 21, .mesh_fn = i ? 23 : 22, .fragment_fn = 24,
         .payload_bytes = i ? 0 : 16, .raster_samples = 1, .rasterization = 1, .max_amplification = 1,
         .color_format = {KH_SHOW_BGRA8}};
      SB_RING(b, p);
   }
   const struct kosm_create_render_pipeline p = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE, KOSM_WORDS(p), 0), .id = 42, .vertex = 25,
      .fragment = 24, .raster_samples = 1, .rasterization = 1, .max_amplification = 1,
      .color_format = {KH_SHOW_BGRA8}};
   SB_RING(b, p);
   const struct kosm_create_counter_heap h = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_COUNTER_HEAP, KOSM_WORDS(h), 0), .id = 43, .count = 16};
   SB_RING(b, h);
   const uint32_t arguments[8] = {3, 0, 0, 0, 2, 1, 1, 0}; /* a range's count, a grid */
   sb_data(b, SD_ARGUMENTS, arguments, sizeof(arguments));
   for (uint32_t i = 0; i < 6; i++) {
      sb_begin(b);
      sb_render(b, 10);
      sb_mesh_draws(b, 40 + (i & 1), i & 1 ? 0 : 1);
      sb_word(b, KOSM_OP_S_END_ENCODER, 0);
      const struct kosm_s_timestamp ts = {
         .hdr = KOSM_HDR(KOSM_OP_S_CB_TIMESTAMP, KOSM_WORDS(ts), 0), .heap = 43, .index = i};
      SB_PUT(b, ts);
      const struct kosm_s_mesh_range r = {KOSM_HDR(KOSM_OP_S_MESH_RANGE, KOSM_WORDS(r), 0),
                                          mark_address(SB_DATA, SD_ARGUMENTS)};
      SB_PUT(b, r);
      sb_render(b, 10);
      sb_mesh_draws(b, 41, 0);
      sb_word(b, KOSM_OP_S_END_ENCODER, 0);
      sb_word(b, KOSM_OP_S_MESH_NEXT, 0);
      sb_commit(b, 0, 0);
   }
   return b;
}

/* A square of two triangles or a row of boxes; at an index of formats[]. */
static const uint8_t seed_formats[14][2] = {{30, 12}, {7, 2}, {9, 4}, {10, 2}, {12, 4}, {19, 4}, {21, 8},
                                            {22, 4}, {24, 8}, {25, 4}, {27, 8}, {29, 8}, {31, 16}, {41, 4}};

static struct kosm_as_geometry
seed_geometry(uint64_t *s, bool boxes, bool query)
{
   struct kosm_as_geometry g = {.type = boxes ? KOSM_AS_BOXES : KOSM_AS_TRIANGLES,
                                .flags = below(s, 4), .primitives = below(s, 5)};
   if (boxes) {
      g.stride = 24 + 4 * below(s, 4);
   } else {
      const uint8_t *f = seed_formats[below(s, 14)];
      g.vertex_format = f[0];
      g.index_type = (uint16_t)below(s, 3);
      g.stride = f[1] * (1 + below(s, 3));
      g.input_bytes = kosm_u64_make(g.primitives ? 3ull * g.primitives * g.stride : 0);
   }
   if (below(s, 3) == 0) {
      g.data_bytes = 4 * (1 + below(s, 9));
      g.data_stride = g.data_bytes + 4 * below(s, 2);
   }
   if (!boxes && below(s, 3) == 0)
      g.flags |= KOSM_AS_GEOMETRY_TRANSFORM;
   if (query || !g.primitives)
      return g;
   g.input = mark_address(SB_DATA, SD_VERTICES + 4 * below(s, 64));
   if (g.index_type)
      g.indices = mark_address(SB_DATA, SD_VERTICES + 2 * g.index_type * below(s, 64));
   if (g.flags & KOSM_AS_GEOMETRY_TRANSFORM)
      g.transform = mark_address(SB_DATA, SD_VERTICES + 4 * below(s, 64));
   if (g.data_bytes)
      g.data = mark_address(SB_DATA, SD_VERTICES);
   return g;
}

#define SA_FIRST 100u                  /* ids: 100 to 111 bottom, 112 to 119 top */
#define SA_TOP   112u
#define SA_COUNT 20u
#define SA_TOKEN 300u                  /* + id: its token's slot */
#define SA_SIZE  (256u << 10)

/* A build of what lies in the i'th place of the arrays. */
static struct kosm_s_build_as2
seed_build(uint64_t *s, uint32_t id, uint32_t src, uint32_t flags, uint32_t count, uint32_t i)
{
   const bool top = id >= SA_TOP;
   struct kosm_s_build_as2 r = {
      .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS2, KOSM_WORDS(r), src ? KOSM_AS2_UPDATE : KOSM_AS2_BUILD),
      .dst = id, .src = src, .type = top ? KOSM_AS2_TOP : KOSM_AS2_BOTTOM, .flags = flags, .count = count,
      .scratch = mark_address(SB_DATA, SD_SCRATCH + below(s, 16) * SD_ROOM), .scratch_bytes = {SD_ROOM, 0}};
   if (top)
      r.instances = mark_address(SB_DATA, SD_INSTANCES + i * 16 * 72);
   else if (count)
      r.geometries = (struct kosm_ref){SB_DATA, SD_GEOMETRY + i * 8 * 80};
   return r;
}

static void
sb_instances(struct sb *b, uint64_t *s, uint32_t i)
{
   struct kosm_as_instance n[16];
   for (uint32_t k = 0; k < 16; k++) {
      n[k] = (struct kosm_as_instance){.transform = {1, 0, 0, 0, 1, 0, 0, 0, 1, (float)k, 0, 0},
                                       .options = below(s, 16), .mask = 255, .user_id = k};
      n[k].token = below(s, 5) ? mark_token(SA_TOKEN + SA_FIRST + below(s, SA_COUNT), below(s, 8) == 0)
                               : kosm_u64_make(below(s, 2) ? KOSM_AS_INACTIVE : rnd(s));
   }
   sb_data(b, SD_INSTANCES + i * 16 * 72, n, sizeof(n));
}

static struct sb *
seed_rt(uint64_t s)
{
   struct sb *b = sb_new();
   uint32_t vertices[2048];
   for (uint32_t i = 0; i < 2048; i++)
      vertices[i] = (uint32_t)(rnd(&s) & 0x3f0f3f0f);
   sb_data(b, SD_VERTICES, vertices, sizeof(vertices));
   sb_functions(b, 20, (const char *const[]){"cs", NULL}, 21);
   const struct kosm_create_compute_pipeline p = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE, KOSM_WORDS(p), 0), .id = 22, .function = 21,
      .max_threads = 64};
   SB_RING(b, p);
   const struct kosm_create_argument_table t = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(t), 0), 23, 31};
   SB_RING(b, t);
   uint32_t counts[8], serial = 1;
   for (uint32_t i = 0; i < 8; i++) {
      struct kosm_as_geometry g[8], q[8];
      const bool boxes = below(&s, 3) == 0;
      counts[i] = below(&s, 9);
      for (uint32_t k = 0; k < 8; k++) {
         g[k] = seed_geometry(&s, boxes, false);
         q[k] = g[k];
         q[k].input = q[k].indices = q[k].transform = q[k].data = (struct kosm_u64){0, 0};
      }
      sb_data(b, SD_GEOMETRY + i * 8 * 80, g, sizeof(g));
      sb_data(b, SD_GEOMETRY + (8 + i) * 8 * 80, q, sizeof(q));
      const struct kosm_query_as_sizes2 r = {
         .hdr = KOSM_HDR(KOSM_OP_QUERY_AS_SIZES2, KOSM_WORDS(r), 0), .serial = serial++,
         .slot = {900, 901, 902}, .type = i & 1 ? KOSM_AS2_TOP : KOSM_AS2_BOTTOM,
         .flags = below(&s, 4), .count = counts[i],
         .geometries = {i & 1 ? 0 : SB_DATA, i & 1 ? 0 : SD_GEOMETRY + (8 + i) * 8 * 80}};
      SB_RING(b, r);
   }
   for (uint32_t i = 0; i < SA_COUNT; i++) {
      const struct kosm_create_as2 r = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2, KOSM_WORDS(r), 0), .id = SA_FIRST + i, .serial = serial++,
         .token_slot = SA_TOKEN + SA_FIRST + i, .size = {SA_SIZE, 0},
         .type = below(&s, 2) ? KOSM_AS2_GENERIC : SA_FIRST + i >= SA_TOP ? KOSM_AS2_TOP : KOSM_AS2_BOTTOM};
      SB_RING(b, r);
   }
   for (uint32_t i = 0; i < 4; i++)
      sb_instances(b, &s, i);
   uint32_t built[SA_COUNT] = {0};     /* 1 + the array it was built of */
   uint32_t flags[SA_COUNT];
   for (uint32_t i = 0; i < SA_COUNT; i++) {
      flags[i] = below(&s, 32);
      if ((flags[i] & 12) == 12)
         flags[i] &= ~8u;
   }
   for (uint32_t k = 0; k < 14; k++) {
      sb_begin(b);
      sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
      for (uint32_t n = 3 + below(&s, 8); n; n--) {
         const uint32_t i = below(&s, SA_COUNT), id = SA_FIRST + i, from = below(&s, SA_COUNT);
         const bool top = id >= SA_TOP;
         const uint32_t what = below(&s, 8);
         if (what < 4 || !built[i]) {
            const uint32_t a = below(&s, top ? 4 : 8);
            const struct kosm_s_build_as2 r = seed_build(&s, id, 0, flags[i], top ? 1 + a * 4 : counts[a], a);
            SB_PUT(b, r);
            built[i] = 1 + a;
         } else if (what < 5 && (flags[i] & KOSM_AS2_ALLOW_UPDATE)) {
            const uint32_t a = built[i] - 1;
            const struct kosm_s_build_as2 r = seed_build(&s, id, id, flags[i], top ? 1 + a * 4 : counts[a], a);
            SB_PUT(b, r);
         } else if (what < 7 && built[from] && from != i && (SA_FIRST + from >= SA_TOP) == top) {
            const struct kosm_s_copy_as r = {
               KOSM_HDR(KOSM_OP_S_COPY_AS, KOSM_WORDS(r), flags[from] & KOSM_AS2_ALLOW_COMPACTION ? 1 : 0),
               SA_FIRST + from, id};
            SB_PUT(b, r);
            built[i] = built[from];
            flags[i] = flags[from];
         } else if (flags[i] & KOSM_AS2_ALLOW_COMPACTION) {
            const struct kosm_s_write_as_size r = {
               KOSM_HDR(KOSM_OP_S_WRITE_AS_SIZE, KOSM_WORDS(r), 0), id,
               mark_address(SB_DATA, SD_RESULTS + 8 * i)};
            SB_PUT(b, r);
         }
         if (below(&s, 2)) {
            const struct kosm_s_barrier r = {
               KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(r), below(&s, 3)),
               MTL_STAGE_ACCELERATION_STRUCTURE, MTL_STAGE_ACCELERATION_STRUCTURE};
            SB_PUT(b, r);
         }
      }
      sb_word(b, KOSM_OP_S_END_ENCODER, 0);
      sb_commit(b, k & 1, KOSM_COMMIT_AS);
      /* one goes and comes back under its id, with another token */
      const uint32_t i = below(&s, SA_COUNT);
      const uint32_t gone[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), SA_FIRST + i};
      const struct ev w = {KOSM_DUMP_W, SB_CTX, 0, 0, 0, b->in.e[0].p};
      in_push(&b->in, &w);
      SB_RING(b, gone);
      const struct kosm_create_as2 r = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2, KOSM_WORDS(r), 0), .id = SA_FIRST + i, .serial = serial++,
         .token_slot = SA_TOKEN + SA_FIRST + i, .size = {SA_SIZE, 0}, .type = KOSM_AS2_GENERIC};
      SB_RING(b, r);
      built[i] = 0;
      sb_instances(b, &s, k & 3);
   }
   return b;
}

/* The first version: without a GPU its builds end in a refusal, behind every
 * check of theirs. */
static struct sb *
seed_v1(void)
{
   struct sb *b = sb_new();
   for (uint32_t i = 0; i < 3; i++) {
      const struct kosm_query_geometry_sizes q = {
         KOSM_HDR(KOSM_OP_QUERY_AS_SIZES, KOSM_WORDS(q), i), 900, i + 1, 4};
      SB_RING(b, q);
      const struct kosm_create_as_storage r = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_AS, KOSM_WORDS(r), 0), .id = 100 + i, .serial = i + 1,
         .bytes = 65536, .token_slot = 400 + i};
      SB_RING(b, r);
   }
   const struct kosm_create_argument_table t = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(t), 0), 23, 31};
   SB_RING(b, t);
   sb_begin(b);
   sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
   const struct kosm_s_bind_as n = {KOSM_HDR(KOSM_OP_S_BIND_AS, KOSM_WORDS(n), 0), 23, 100};
   sb_word(b, KOSM_OP_S_END_ENCODER, 0);
   for (uint32_t i = 0; i < 3; i++) {
      const struct kosm_s_build_geometry r = {
         .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS, KOSM_WORDS(r), i), .id = 100 + i, .count = 4,
         .input = mark_address(SB_DATA, SD_VERTICES), .scratch = mark_address(SB_DATA, SD_SCRATCH)};
      SB_PUT(b, r);
   }
   sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
   SB_PUT(b, n);
   sb_word(b, KOSM_OP_S_END_ENCODER, 0);
   sb_commit(b, 0, 0);
   return b;
}

#include "kosm_host_tiles_seeds.h"

static struct sb *
seed_made(uint32_t i)
{
   return i == 4 ? seed_tiles() : i == 0 ? seed_mesh() : i == 1 ? seed_v1() : seed_rt(i);
}

/* A record of the mesh, acceleration structure or dispatch kind, near one that
 * would be taken; its words. */
static uint32_t
made_record(uint64_t *s, uint32_t w[32])
{
   const uint32_t id = SA_FIRST + below(s, SA_COUNT);
   memset(w, 0, 32 * 4);
#define MADE(...) do { memcpy(w, &(__VA_ARGS__), sizeof(__VA_ARGS__)); return sizeof(__VA_ARGS__) / 4; } while (0)
   switch (below(s, 14)) {
   case 0:
   case 1: {
      const bool top = id >= SA_TOP;
      const uint32_t a = below(s, top ? 4 : 8);
      const struct kosm_s_build_as2 r = seed_build(s, id, 0, below(s, 8), below(s, top ? 17 : 9), a);
      MADE(r);
   }
   case 2: {
      const struct kosm_s_build_as2 r = seed_build(s, id, below(s, 2) ? id : id ^ 1, below(s, 8),
                                                   below(s, 9), below(s, 4));
      MADE(r);
   }
   case 3: {
      const struct kosm_s_copy_as r = {KOSM_HDR(KOSM_OP_S_COPY_AS, KOSM_WORDS(r), below(s, 2)), id, id ^ 1};
      MADE(r);
   }
   case 4: {
      const struct kosm_s_write_as_size r = {KOSM_HDR(KOSM_OP_S_WRITE_AS_SIZE, KOSM_WORDS(r), 0), id,
                                             mark_address(SB_DATA, SD_RESULTS + 8 * below(s, 64))};
      MADE(r);
   }
   case 5: {
      const struct kosm_s_build_geometry r = {
         .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS, KOSM_WORDS(r), below(s, 3)), .id = 100 + below(s, 3),
         .count = below(s, 9), .input = mark_address(SB_DATA, SD_VERTICES),
         .scratch = mark_address(SB_DATA, SD_SCRATCH)};
      MADE(r);
   }
   case 6: {
      const struct kosm_s_bind_as r = {KOSM_HDR(KOSM_OP_S_BIND_AS, KOSM_WORDS(r), below(s, 31)), 23, id};
      MADE(r);
   }
   case 7: {
      const struct kosm_s_draw_mesh r = {
         KOSM_HDR(KOSM_OP_S_DRAW_MESH, KOSM_WORDS(r), 0), {below(s, 5), 1, 1},
         {below(s, 5), 1 + below(s, 4), 1}, {1 + below(s, 64), 1 + below(s, 20), 1}};
      MADE(r);
   }
   case 8: {
      const struct kosm_s_draw_mesh_indirect r = {
         KOSM_HDR(KOSM_OP_S_DRAW_MESH_INDIRECT, KOSM_WORDS(r), 0),
         mark_address(SB_DATA, SD_ARGUMENTS + 4 * below(s, 8)), {below(s, 5), 1 + below(s, 4), 1},
         {1 + below(s, 64), 1 + below(s, 20), 1}};
      MADE(r);
   }
   case 9: {
      const struct kosm_s_mesh_range r = {KOSM_HDR(KOSM_OP_S_MESH_RANGE, KOSM_WORDS(r), 0),
                                          mark_address(SB_DATA, SD_ARGUMENTS + 4 * below(s, 4))};
      MADE(r);
   }
   case 10: {
      /* here and there past 2^32 threads, or more than a group has */
      const uint32_t most = below(s, 8) ? 65 : UINT32_MAX;
      const struct kosm_s_dispatch r = {
         KOSM_HDR(below(s, 2) ? KOSM_OP_S_DISPATCH : KOSM_OP_S_DISPATCH_GROUPS, KOSM_WORDS(r), 0),
         {below(s, most), below(s, most), below(s, 3)},
         {(uint16_t)(1 + below(s, 40)), (uint16_t)(1 + below(s, 33)), (uint16_t)!!below(s, 16)}, 0};
      MADE(r);
   }
   case 11: case 12: {
      /* in the middle of the data, or about its end */
      const uint32_t at = below(s, 2) ? SD_ARGUMENTS + 4 * below(s, 8) : SB_BYTES - below(s, 32);
      if (below(s, 2)) {
         const struct kosm_s_indirect r = {
            KOSM_HDR(KOSM_OP_S_DISPATCH_THREADS_INDIRECT, KOSM_WORDS(r), 0), mark_address(SB_DATA, at)};
         MADE(r);
      }
      const struct kosm_s_dispatch_indirect r = {
         .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_INDIRECT, KOSM_WORDS(r), 0), .indirect = mark_address(SB_DATA, at),
         .local = {(uint16_t)(1 + below(s, 40)), (uint16_t)(1 + below(s, 33)), 1}};
      MADE(r);
   }
   default:
      w[0] = KOSM_HDR(KOSM_OP_S_MESH_NEXT, 1, 0);
      return 1;
   }
#undef MADE
}
