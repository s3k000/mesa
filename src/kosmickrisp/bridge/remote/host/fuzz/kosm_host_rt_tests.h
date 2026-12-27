/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * RT v2 (KOSM_FEATURE2_RT_V2). Part of kosm_host_fuzz.c. rt-v2 runs each of
 *   gpu      structures built, updated, copied and compacted by guest records
 *            and traced: every ray's hit is checked
 *   barrier  the stages the helper adds to ACCELERATION_STRUCTURE
 *   refused  every rule once, nothing given to the GPU
 *   budget   what a context may hold, and that it gets all of it back
 *   children a scene keeps those it took, and no others: what is given back
 *            when, with clones and compactions made before the build ran
 *   queues   KOSM_COMMIT_AS encoded in ring order over three queues, and
 *            refusals and closes while commits wait for their turn
 *   off      with KK_KOSM_RAY_QUERY=0 there is none of it, nor of version 1
 *   first, corrupt, storm, chaos   kosm_host_rt_hostile_tests.h
 *   churn    [SEED [SECONDS]] builds, updates, copies and destroys at random
 *            on two queues, ordered by an event, under a budget that runs
 *            out, against a model of every hit and of every byte held
 */

#define RT_CTX   52u
#define RT_GPA   (1536ull << 20)
#define RT_DATA  2u                    /* region: not of streams */
#define RT_BYTES (64u << 20)
/* offsets in it */
#define RT_GEOMETRY  0u
#define RT_VERTICES  (4u << 20)
#define RT_INSTANCES (8u << 20)
#define RT_RAYS      (9u << 20)
#define RT_HITS      (10u << 20)
#define RT_SCENE     (11u << 20)
#define RT_SIZES     (12u << 20)
#define RT_SCRATCH   (16u << 20)
#define AS_WAITING_MOST (256ull << 20) /* AS2_WAITING */
#define RT_STAGE_AS  ((uint32_t)MTL_STAGE_ACCELERATION_STRUCTURE)

static struct kh_ctx *rt_ctx;
static uint8_t *rt_ptr;                /* of the data region */
static uint64_t rt_gpu, rt_commits[KOSM_MAX_QUEUES];
static uint64_t rt_event;              /* the last value a signal of RT_EVENT was written for */
static uint8_t rt_stream[1u << 20];
static uint32_t rt_at, rt_next, rt_serial, rt_scratch;

static void
rt_put(const void *rec, uint32_t bytes)
{
   if (rt_at + bytes > sizeof(rt_stream))
      fail("rt-v2: a stream is too long");
   memcpy(rt_stream + rt_at, rec, bytes);
   rt_at += bytes;
}

static void
rt_word(uint32_t op, uint32_t arg)
{
   const uint32_t w = KOSM_HDR(op, 1, arg);
   rt_put(&w, 4);
}

static void
rt_begin(void)
{
   const struct kosm_s_begin b = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0), 0};
   rt_at = 0;
   rt_scratch = RT_SCRATCH;
   rt_put(&b, sizeof(b));
}

static void
rt_barrier(uint32_t kind, uint32_t after, uint32_t before)
{
   const struct kosm_s_barrier b = {KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b), kind), after, before};
   rt_put(&b, sizeof(b));
}

/* A compute encoder behind everything before it. */
static void
rt_compute(void)
{
   rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   rt_barrier(KOSM_BARRIER_QUEUE_STAGES, RT_STAGE_AS | MTL_STAGE_DISPATCH,
              RT_STAGE_AS | MTL_STAGE_DISPATCH);
}

/* Between builds, as a guest orders them: by the one stage. */
static void
rt_order(void)
{
   rt_barrier(KOSM_BARRIER_ENCODER_STAGES, RT_STAGE_AS, RT_STAGE_AS);
}

static void
rt_commit_as(uint32_t queue, uint32_t flags)
{
   rt_word(KOSM_OP_S_END, 0);
   if (rt_next + rt_at > (8u << 20))
      rt_next = 0;                     /* long done */
   region_write(RT_CTX, 1, rt_next, rt_stream, rt_at);
   const uint64_t no = ++rt_commits[queue];
   const uint32_t rec[6] = {KOSM_HDR(KOSM_OP_COMMIT, 6, queue | flags << 8), 0, (uint32_t)no,
                            (uint32_t)(no >> 32), 1, rt_next};
   rput(RT_CTX, rec, sizeof(rec));
   rt_next += (rt_at + 255u) & ~255u;
}

static bool
rt_all_done(void)
{
   for (uint32_t q = 0; q < rt_ctx->queues; q++)
      if (ld(&rt_ctx->hdr->completed[q]) < rt_commits[q])
         return false;
   return true;
}

static void
rt_wait(const char *what)
{
   WAIT(what, ctx_dead(rt_ctx) || rt_all_done());
   if (ctx_dead(rt_ctx) || ld32(&rt_ctx->hdr->state) != KOSM_STATE_OK) {
      fprintf(stderr, "rt-v2: %s: error %u, op 0x%x\n", what, rt_ctx->hdr->error, rt_ctx->hdr->error_op);
      fail("rt-v2: the context was refused or lost");
   }
}

static void
rt_done(const char *what)
{
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, KOSM_COMMIT_AS);
   rt_wait(what);
}

static const struct kosm_value_slot *
rt_value(uint32_t slot)
{
   ctx_read(RT_CTX);
   return (const struct kosm_value_slot *)(rt_ctx->block + rt_ctx->values_offset) + slot;
}

static void
rt_open(uint32_t serial)
{
   rt_ctx = ctx_open_at(RT_CTX, RT_GPA, serial, 8u << 20);
   struct kosm_k_region_new r;
   region_rec(&r, RT_CTX, RT_DATA, RT_GPA + (32ull << 20), RT_BYTES);
   r.flags = 0;
   kput_raw(&r, sizeof(r));
   const struct kosm_region_slot *slot =
      (const struct kosm_region_slot *)(rt_ctx->block + rt_ctx->regions_offset) + RT_DATA;
   WAIT("rt-v2's region", ld32(&slot->serial) == r.serial);
   rt_ptr = kh_region_get(rt_ctx, RT_DATA)->ptr;
   rt_gpu = kh_region_get(rt_ctx, RT_DATA)->gpu;
   memset(rt_commits, 0, sizeof(rt_commits));
   rt_event = 0;
   rt_next = 0;
   rt_scratch = RT_SCRATCH;
}

/* Structure, build and update scratch in *sizes; the slots' status. */
static uint32_t
rt_query(uint32_t type, uint32_t flags, uint32_t count, uint32_t geometries, uint64_t sizes[3])
{
   const struct kosm_query_as_sizes2 q = {
      .hdr = KOSM_HDR(KOSM_OP_QUERY_AS_SIZES2, KOSM_WORDS(q), 0), .serial = ++rt_serial,
      .slot = {900, 901, 902}, .type = type, .flags = flags, .count = count,
      .geometries = {type == KOSM_AS2_BOTTOM && count ? RT_DATA : 0,
                     type == KOSM_AS2_BOTTOM && count ? geometries : 0},
   };
   rput(RT_CTX, &q, sizeof(q));
   const struct kosm_value_slot *v = rt_value(900);
   if (ctx_dead(rt_ctx))
      fail("rt-v2: a query was refused");
   for (uint32_t i = 0; i < 3; i++) {
      if (v[i].serial != q.serial || v[i].status != v[0].status)
         fail("rt-v2: a query's slot was not written");
      sizes[i] = v[i].value;
   }
   return v[0].status;
}

#define RT_TOKEN(id) ((id) + 300u)

/* The status in both slots; *token if it is 0. */
static uint32_t
rt_create(uint32_t id, uint64_t size, uint32_t type)
{
   const struct kosm_create_as2 r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2, KOSM_WORDS(r), 0), .id = id, .serial = ++rt_serial,
      .token_slot = RT_TOKEN(id), .size = kosm_u64_make(size), .type = type,
   };
   rput(RT_CTX, &r, sizeof(r));
   const struct kosm_value_slot *v = rt_value(id), *t = rt_value(RT_TOKEN(id));
   if (ctx_dead(rt_ctx) || v->serial != r.serial || t->serial != r.serial || v->status != t->status ||
       (v->status != 0) != (v->value == 0) || (t->status != 0) != (t->value == 0) ||
       t->value == KOSM_AS_INACTIVE)
      fail("rt-v2: a create was not answered as it should be");
   return v->status;
}

static void
rt_destroy(uint32_t id)
{
   const uint32_t rec[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), id};
   rput(RT_CTX, rec, sizeof(rec));
   ctx_read(RT_CTX);
}

/* The words of a build of geometries without addresses to query it with. */
static void
rt_geometries(uint32_t at, const struct kosm_as_geometry *g, uint32_t count, bool query)
{
   struct kosm_as_geometry *out = (void *)(rt_ptr + at);
   memcpy(out, g, count * sizeof(*g));
   for (uint32_t i = 0; query && i < count; i++)
      out[i].input = out[i].indices = out[i].transform = out[i].data = (struct kosm_u64){0, 0};
}

static struct kosm_s_build_as2
rt_build_record(uint32_t type, uint32_t dst, uint32_t src, uint32_t flags, uint32_t count, uint32_t at,
                uint64_t scratch)
{
   const uint32_t room = (uint32_t)((scratch + 255u) & ~255ull);
   struct kosm_s_build_as2 b = {
      .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS2, KOSM_WORDS(b), src ? KOSM_AS2_UPDATE : KOSM_AS2_BUILD),
      .dst = dst, .src = src, .type = type, .flags = flags, .count = count,
   };
   if (type == KOSM_AS2_TOP)
      b.instances = kosm_u64_make(rt_gpu + at);
   else if (count)
      b.geometries = (struct kosm_ref){RT_DATA, at};
   if (room) {
      b.scratch = kosm_u64_make(rt_gpu + rt_scratch);
      b.scratch_bytes = kosm_u64_make(room);
      rt_scratch += room;
   }
   return b;
}

/* Queries, creates (when id is new) and builds. The geometries or instances lie at at. */
static void
rt_build(uint32_t type, uint32_t dst, uint32_t src, uint32_t flags, uint32_t count, uint32_t at)
{
   uint64_t sizes[3];
   if (type == KOSM_AS2_BOTTOM && count) {
      struct kosm_as_geometry *g = malloc(count * sizeof(*g));
      memcpy(g, rt_ptr + at, count * sizeof(*g));
      rt_geometries(at + (2u << 20), g, count, true);
      free(g);
   }
   if (rt_query(type, flags, count, at + (2u << 20), sizes) || !sizes[0] || !sizes[1])
      fail("rt-v2: no sizes");
   if (!kh_obj_get(rt_ctx, dst, KH_AS2) &&
       rt_create(dst, sizes[0], dst & 1 ? type : KOSM_AS2_GENERIC))
      fail("rt-v2: no structure");
   const struct kosm_s_build_as2 b =
      rt_build_record(type, dst, src, flags, count, at, sizes[src ? 2 : 1]);
   rt_put(&b, sizeof(b));
}

static void
rt_copy(uint32_t src, uint32_t dst, uint32_t mode)
{
   const struct kosm_s_copy_as r = {KOSM_HDR(KOSM_OP_S_COPY_AS, KOSM_WORDS(r), mode), src, dst};
   rt_put(&r, sizeof(r));
}

static void
rt_write_size(uint32_t id, uint32_t at)
{
   const struct kosm_s_write_as_size r = {
      KOSM_HDR(KOSM_OP_S_WRITE_AS_SIZE, KOSM_WORDS(r), 0), id, kosm_u64_make(rt_gpu + at)};
   rt_put(&r, sizeof(r));
}

static void
rt_instance(uint32_t i, float x, uint64_t token)
{
   struct kosm_as_instance *n = (struct kosm_as_instance *)(rt_ptr + RT_INSTANCES) + i;
   *n = (struct kosm_as_instance){
      .transform = {1, 0, 0, 0, 1, 0, 0, 0, 1, x, 0, 0},
      .mask = 0xffffff01u, .user_id = 1000 + i, .token = kosm_u64_make(token)};
}

static uint64_t
rt_token(uint32_t id)
{
   return rt_value(RT_TOKEN(id))->value;
}

struct rt_hit {
   uint32_t type, instance, geometry, primitive, user, data, pad[2];
};

static const char *const rt_msl =
   "#include <metal_stdlib>\n#include <metal_raytracing>\n"
   "using namespace metal; using namespace metal::raytracing;\n"
   "struct scene { instance_acceleration_structure as; };\n"
   "struct hit { uint type, instance, geometry, primitive, user, data, pad[2]; };\n"
   "kernel void trace(constant scene &s [[buffer(0)]], device const packed_float3 *from [[buffer(1)]],\n"
   "                  device hit *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
   "  ray r(float3(from[i]), float3(0, 0, -1), 0, 100);\n"
   "  intersection_params p;\n"
   "  intersection_query<triangle_data, instancing> q(r, s.as, 0xff, p);\n"
   "  while (q.next()) {\n"
   "    if (q.get_candidate_intersection_type() == intersection_type::bounding_box) q.commit_bounding_box_intersection(1.0);\n"
   "    else q.commit_triangle_intersection();\n"
   "  }\n"
   "  hit h = {};\n"
   "  h.type = uint(q.get_committed_intersection_type());\n"
   "  if (q.get_committed_intersection_type() != intersection_type::none) {\n"
   "    h.instance = q.get_committed_instance_id(); h.geometry = q.get_committed_geometry_id();\n"
   "    h.primitive = q.get_committed_primitive_id(); h.user = q.get_committed_user_instance_id();\n"
   "    const device void *d = q.get_committed_primitive_data();\n"
   "    h.data = d ? *(const device uint *)d : 0;\n"
   "  }\n"
   "  out[i] = h;\n"
   "}\n";

/* The rays go down from z 1 at x + 0.25, y + 0.25. The table is set in the
 * encoder there is. */
static void
rt_trace_table(uint32_t top, const float (*at)[2], uint32_t rays)
{
   float *from = (float *)(rt_ptr + RT_RAYS);
   for (uint32_t i = 0; i < rays; i++) {
      from[i * 3] = at[i][0] + 0.25f;
      from[i * 3 + 1] = at[i][1] + 0.25f;
      from[i * 3 + 2] = 1;
   }
   memset(rt_ptr + RT_HITS, 0xff, rays * sizeof(struct rt_hit));
   memcpy(rt_ptr + RT_SCENE, &rt_value(top)->value, 8);
   const struct kosm_s_table t = {KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(t), 0), 30};
   rt_put(&t, sizeof(t));
   const uint32_t where[3] = {RT_SCENE, RT_RAYS, RT_HITS};
   for (uint32_t i = 0; i < 3; i++) {
      const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), i), 30,
                                    kosm_u64_make(rt_gpu + where[i])};
      rt_put(&a, sizeof(a));
   }
}

static void
rt_trace_go(uint32_t rays)
{
   rt_word(KOSM_OP_S_COMPUTE_PIPELINE, 33);
   const struct kosm_s_dispatch d = {KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0), {rays, 1, 1},
                                     {32, 1, 1}, 0};
   rt_put(&d, sizeof(d));
}

static const struct rt_hit *
rt_trace(uint32_t queue, uint32_t top, const float (*at)[2], uint32_t rays)
{
   rt_begin();
   rt_compute();
   rt_trace_table(top, at, rays);
   rt_trace_go(rays);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(queue, 0);             /* a trace is no build */
   rt_wait("a trace");
   return (const struct rt_hit *)(rt_ptr + RT_HITS);
}

static void
rt_expect(const struct rt_hit *h, uint32_t ray, uint32_t type, uint32_t instance, uint32_t geometry,
          uint32_t primitive, const char *what)
{
   if (h[ray].type == type &&
       (!type || (h[ray].instance == instance && h[ray].geometry == geometry &&
                  h[ray].primitive == primitive && h[ray].user == 1000 + instance)))
      return;
   fprintf(stderr, "rt-v2: %s: ray %u hit type %u, instance %u (user %u), geometry %u, primitive %u; "
           "expected %u, %u, %u, %u\n", what, ray, h[ray].type, h[ray].instance, h[ray].user,
           h[ray].geometry, h[ray].primitive, type, instance, geometry, primitive);
   fail("rt-v2: a ray went wrong");
}

/* The triangle (0,0) (1,0) (0,1) in a vertex format. */
static uint32_t
rt_vertices(uint32_t format, uint32_t at, uint32_t stride)
{
   static const uint8_t corner[3][2] = {{0, 0}, {1, 0}, {0, 1}};
   uint32_t size = 0;
   for (uint32_t v = 0; v < 3; v++) {
      uint8_t *p = rt_ptr + at + v * stride;
      for (uint32_t k = 0; k < 2; k++) {
         const uint32_t one = corner[v][k];
         switch (format) {
         case KOSM_AS_FORMAT_RG8_UNORM: case KOSM_AS_FORMAT_RGBA8_UNORM:
            p[k] = one ? 255 : 0; size = format == KOSM_AS_FORMAT_RG8_UNORM ? 2 : 4; break;
         case KOSM_AS_FORMAT_RG8_SNORM: case KOSM_AS_FORMAT_RGBA8_SNORM:
            p[k] = one ? 127 : 0; size = format == KOSM_AS_FORMAT_RG8_SNORM ? 2 : 4; break;
         case KOSM_AS_FORMAT_RG16_UNORM: case KOSM_AS_FORMAT_RGBA16_UNORM:
            ((uint16_t *)p)[k] = one ? 65535 : 0; size = format == KOSM_AS_FORMAT_RG16_UNORM ? 4 : 8; break;
         case KOSM_AS_FORMAT_RG16_SNORM: case KOSM_AS_FORMAT_RGBA16_SNORM:
            ((uint16_t *)p)[k] = one ? 32767 : 0; size = format == KOSM_AS_FORMAT_RG16_SNORM ? 4 : 8; break;
         case KOSM_AS_FORMAT_RG16_FLOAT: case KOSM_AS_FORMAT_RGBA16_FLOAT:
            ((uint16_t *)p)[k] = one ? 0x3c00 : 0; size = format == KOSM_AS_FORMAT_RG16_FLOAT ? 4 : 8; break;
         case KOSM_AS_FORMAT_RGB10A2_UNORM:
            if (!k)
               *(uint32_t *)p = 0;
            *(uint32_t *)p |= one ? 1023u << (10 * k) : 0; size = 4; break;
         default:
            ((float *)p)[k] = (float)one;
            size = format == KOSM_AS_FORMAT_RG32_FLOAT ? 8 : format == KOSM_AS_FORMAT_RGB32_FLOAT ? 12 : 16;
         }
      }
   }
   return size;
}

static struct kosm_as_geometry
rt_triangle(uint32_t at, uint32_t format, uint32_t stride, uint32_t size)
{
   return (struct kosm_as_geometry){
      .type = KOSM_AS_TRIANGLES, .flags = KOSM_AS_GEOMETRY_OPAQUE, .primitives = 1,
      .vertex_format = (uint16_t)format, .stride = stride, .input = kosm_u64_make(rt_gpu + at),
      .input_bytes = kosm_u64_make(2 * stride + size)};
}

static const uint8_t rt_formats[14] = {7, 9, 10, 12, 19, 21, 22, 24, 25, 27, 29, 30, 31, 41};

static uint32_t
rt_error_wait(void)
{
   WAIT("a refusal", ctx_dead(rt_ctx) || (!hc[RT_CTX].dirty) ||
                     ld(&rt_ctx->hdr->consumed) == hc[RT_CTX].head);
   return ctx_dead(rt_ctx) ? rt_ctx->hdr->error : KOSM_ERR_NONE;
}

static uint32_t
rt_live(void)
{
   struct kh_as2_ctx *a = atomic_load(&rt_ctx->as2);
   uint32_t n = 0;
   pthread_mutex_lock(&a->lock);
   for (const struct kh_obj *o = a->live_first; o; o = o->as2->live_next)
      n++;
   pthread_mutex_unlock(&a->lock);
   return n;
}

#define RT_MANY    300000u
#define RT_MANY_AT (40u << 20)

static void
rt_v2_many(void)
{
   struct kosm_as_instance *in = (struct kosm_as_instance *)(rt_ptr + RT_MANY_AT);
   const uint64_t token = rt_token(115);
   for (uint32_t i = 0; i < RT_MANY; i++)
      in[i] = (struct kosm_as_instance){
         .transform = {1, 0, 0, 0, 1, 0, 0, 0, 1, 10.0f * (float)(i % 1000), 100.0f * (float)(i / 1000), 0},
         .mask = 1, .user_id = 1000 + i, .token = kosm_u64_make(i % 7 ? KOSM_AS_INACTIVE : token)};
   uint64_t sizes[3];
   if (rt_query(KOSM_AS2_TOP, 0, RT_MANY, 0, sizes) || rt_create(126, sizes[0], KOSM_AS2_TOP))
      fail("rt-v2: no large scene");
   rt_begin();
   rt_compute();
   uint64_t before = 0;
   for (uint32_t i = 0; i < 16; i++) {
      rt_scratch = RT_SCRATCH;
      /* all but the last from the second instance on: other neighbours */
      rt_build(KOSM_AS2_TOP, 126, 0, 0, RT_MANY - (i < 15), RT_MANY_AT + (i < 15) * 72);
      before += (RT_MANY - (i < 15)) * 72ull;
      rt_order();
   }
   rt_done("sixteen large scenes in a commit");
   const uint64_t held = atomic_load(&rt_ctx->as2)->q[0].bytes;
   if (before < AS_WAITING_MOST || held > AS_WAITING_MOST + (64u << 20))
      fail("rt-v2: the memory of checked instances has no bound (or the test is too small)");
   float at[4][2] = {{0, 0}, {70, 0}, {10, 0}, {10.0f * (299999 % 1000), 100.0f * 299}};
   const struct rt_hit *h = rt_trace(0, 126, at, 4);
   rt_expect(h, 0, 2, 0, 0, 0, "the first of many");
   rt_expect(h, 1, 2, 7, 0, 0, "the eighth of many");
   rt_expect(h, 2, 0, 0, 0, 0, "an inactive one of many");
   rt_expect(h, 3, 299999 % 7 ? 0 : 2, 299999, 0, 0, "the last of many");
   rt_destroy(126);
   printf("rt-v2: %llu MiB of instances checked in one commit with %llu MiB\n",
          (unsigned long long)(before >> 20), (unsigned long long)(held >> 20));
}

/* What rt_trace names. */
static void
rt_tracer(void)
{
   pipe_submit_msl(RT_CTX, 4u << 20, 31, 32, "trace", rt_msl);
   pipe_submit_compute(RT_CTX, 33, 32);
   const struct kosm_create_argument_table tb = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(tb), 0), 30, 31};
   rput(RT_CTX, &tb, sizeof(tb));
}

static void
rt_v2_gpu(void)
{
   if (!(H->dp->caps.features2 & KOSM_FEATURE2_RT_V2))
      fail("rt-v2: not offered");
   rt_open(1);
   rt_tracer();

   /* one of v1, and one of another context: their tokens are worth nothing */
   const struct kosm_create_as_storage v1 = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS, KOSM_WORDS(v1), 0), .id = 90, .serial = 1, .bytes = 4096,
      .token_slot = 91};
   rput(RT_CTX, &v1, sizeof(v1));
   struct kosm_create_as2 other = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2, KOSM_WORDS(other), 0), .id = 5, .serial = 1, .token_slot = 6,
      .size = kosm_u64_make(4096), .type = KOSM_AS2_BOTTOM};
   rput(SENT, &other, sizeof(other));
   ctx_read(SENT);
   const uint64_t others =
      ((const struct kosm_value_slot *)(H->ctx[SENT]->block + H->ctx[SENT]->values_offset))[6].value;
   if (!others)
      fail("rt-v2: no structure in another context");

   /* 100 to 113: a triangle in each format, tight; one commit with all */
   rt_begin();
   rt_compute();
   for (uint32_t i = 0; i < 14; i++) {
      const uint32_t at = RT_VERTICES + i * 256, stride = rt_vertices(rt_formats[i], at, 64);
      rt_vertices(rt_formats[i], at, stride);
      const struct kosm_as_geometry g = rt_triangle(at, rt_formats[i], stride, stride);
      rt_geometries(RT_GEOMETRY + i * 80, &g, 1, false);
      rt_build(KOSM_AS2_BOTTOM, 100 + i, 0, 0, 1, RT_GEOMETRY + i * 80);
   }
   /* 114: five geometries. Two triangles by 2-byte aligned 16-bit indices, 32-bit
    * ones, a transform, none at all, and data of 8 bytes a primitive */
   float *v = (float *)(rt_ptr + RT_VERTICES + 8192);
   for (uint32_t i = 0; i < 4; i++) { /* a square's corners, 2 apart in y */
      v[i * 3] = (float)(i & 1);
      v[i * 3 + 1] = (float)(i >> 1);
      v[i * 3 + 2] = 0;
   }
   uint16_t *i16 = (uint16_t *)(rt_ptr + RT_VERTICES + 8192 + 258);
   const uint16_t square[6] = {3, 1, 2, 0, 1, 2};
   memcpy(i16, square, sizeof(square));
   uint32_t *i32 = (uint32_t *)(rt_ptr + RT_VERTICES + 8192 + 512);
   for (uint32_t i = 0; i < 3; i++)
      i32[i] = square[3 + i];
   const float up[3][12] = {{1, 0, 0, 0, 0, 1, 0, 4, 0, 0, 1, 0}, {1, 0, 0, 0, 0, 1, 0, 8, 0, 0, 1, 0},
                            {1, 0, 0, 0, 0, 1, 0, 12, 0, 0, 1, 0}};
   memcpy(rt_ptr + RT_VERTICES + 8192 + 1024, up, sizeof(up));
   uint32_t *data = (uint32_t *)(rt_ptr + RT_VERTICES + 8192 + 2048);
   data[0] = 0xdada0001;
   data[3] = 0xdada0002; /* 12 apart */
   const uint64_t base = rt_gpu + RT_VERTICES + 8192;
   struct kosm_as_geometry five[5];
   memset(five, 0, sizeof(five));
   for (uint32_t i = 0; i < 5; i++) {
      five[i] = (struct kosm_as_geometry){
         .type = KOSM_AS_TRIANGLES, .flags = i & 1 ? KOSM_AS_GEOMETRY_NO_DUPLICATE : 0,
         .primitives = 1, .vertex_format = KOSM_AS_FORMAT_RGB32_FLOAT, .stride = 12,
         .input = kosm_u64_make(base), .input_bytes = kosm_u64_make(48)};
   }
   five[0].primitives = 2;
   five[0].index_type = KOSM_AS_INDEX_UINT16;
   five[0].indices = kosm_u64_make(base + 258);
   five[1].index_type = KOSM_AS_INDEX_UINT32;
   five[1].indices = kosm_u64_make(base + 512);
   five[2].primitives = 0;
   five[2].input = five[2].input_bytes = (struct kosm_u64){0, 0};
   for (uint32_t i = 1; i < 5; i++)
      if (i != 2) {
         five[i].flags |= KOSM_AS_GEOMETRY_TRANSFORM;
         five[i].transform = kosm_u64_make(base + 1024 + (i > 2 ? i - 2 : 0) * 48);
      }
   five[4].primitives = 2;
   five[4].index_type = KOSM_AS_INDEX_UINT16;
   five[4].indices = kosm_u64_make(base + 258);
   five[4].data_bytes = 8;
   five[4].data_stride = 12;
   five[4].data = kosm_u64_make(base + 2048);
   rt_geometries(RT_GEOMETRY + 4096, five, 5, false);
   rt_build(KOSM_AS2_BOTTOM, 114, 0, KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION, 5,
            RT_GEOMETRY + 4096);
   /* 115: two boxes in 32 byte steps; 116: nothing */
   const float boxes[2][8] = {{0, 0, -1, 1, 1, 0}, {0, 4, -1, 1, 5, 0}};
   memcpy(rt_ptr + RT_VERTICES + 16384, boxes, sizeof(boxes));
   const struct kosm_as_geometry box[2] = {
      {.type = KOSM_AS_BOXES, .primitives = 2, .stride = 32,
       .input = kosm_u64_make(rt_gpu + RT_VERTICES + 16384)},
      {.type = KOSM_AS_BOXES, .stride = 24}}; /* and none */
   rt_geometries(RT_GEOMETRY + 8192, box, 2, false);
   rt_build(KOSM_AS2_BOTTOM, 115, 0, KOSM_AS2_PREFER_FAST_TRACE, 2, RT_GEOMETRY + 8192);
   rt_build(KOSM_AS2_BOTTOM, 116, 0, KOSM_AS2_PREFER_FAST_BUILD | KOSM_AS2_LOW_MEMORY, 0, 0);
   /* 117 is made and never built; 118 will be the scene, 119 a scene of nothing */
   if (rt_create(117, 4096, KOSM_AS2_BOTTOM))
      fail("rt-v2: no structure 117");
   rt_order();
   rt_build(KOSM_AS2_TOP, 119, 0, 0, 0, RT_INSTANCES);
   float rays[40][2];
   uint32_t n = 0;
   for (uint32_t i = 0; i < 17; i++) {
      rt_instance(n, 10.0f * n, rt_token(100 + i));
      n++;
   }
   uint64_t top_token = rt_token(119);
   const uint64_t bad[] = {0, 1, rt_token(100) + (1ull << 20), rt_token(100) ^ (1ull << 63), rt_token(117),
                           rt_value(91)->value, others, top_token, rt_token(100) | 0xfffff};
   const uint32_t first_bad = n, bads = sizeof(bad) / sizeof(bad[0]);
   for (uint32_t i = 0; i < bads; i++) {
      rt_instance(n, 10.0f * n, bad[i]);
      n++;
   }
   const uint32_t both = n, inactive = n + 1, last = n + 2;
   rt_instance(both, 10.0f * both, rt_token(100));
   ((struct kosm_as_instance *)(rt_ptr + RT_INSTANCES))[both].options = 12;
   rt_instance(inactive, 10.0f * inactive, KOSM_AS_INACTIVE);
   rt_instance(last, 10.0f * last, rt_token(111));
   ((struct kosm_as_instance *)(rt_ptr + RT_INSTANCES))[last].options = 0xfffffff0u;
   n = last + 1;
   for (uint32_t i = 0; i < n; i++) {
      rays[i][0] = 10.0f * i;
      rays[i][1] = 0;
   }
   /* more of 114 and 115 */
   static const struct { uint32_t instance; float y; uint32_t type, geometry, primitive; } more[] = {
      {14, 0.4f, 1, 0, 0}, {14, 4, 1, 1, 0}, {14, 8, 1, 3, 0}, {14, 12, 1, 4, 1}, {14, 12.4f, 1, 4, 0},
      {14, 20, 0, 0, 0}, {15, 4, 2, 0, 1}, {15, 2, 0, 0, 0},
   };
   const uint32_t extra = sizeof(more) / sizeof(more[0]);
   for (uint32_t i = 0; i < extra; i++) {
      rays[n + i][0] = 10.0f * more[i].instance + (more[i].y == 0.4f || more[i].y == 12.4f ? 0.6f : 0);
      rays[n + i][1] = more[i].y;
   }
   const uint64_t refusals = ld(&rt_ctx->hdr->refusals);
   rt_order();
   rt_build(KOSM_AS2_TOP, 118, 0, KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION, n, RT_INSTANCES);
   rt_done("every kind of structure");

   const struct rt_hit *h = rt_trace(0, 118, rays, n + extra);
   for (uint32_t i = 0; i < 14; i++)
      rt_expect(h, i, 1, i, 0, 0, "a format");
   rt_expect(h, 14, 1, 14, 0, 1, "16-bit indices at 2 bytes");
   rt_expect(h, 15, 2, 15, 0, 0, "a box");
   rt_expect(h, 16, 0, 0, 0, 0, "the empty structure");
   for (uint32_t i = 0; i < bads; i++)
      rt_expect(h, first_bad + i, 0, 0, 0, 0, "a token that is none");
   rt_expect(h, both, 0, 0, 0, 0, "opaque and not opaque");
   rt_expect(h, inactive, 0, 0, 0, 0, "an inactive instance");
   rt_expect(h, last, 1, last, 0, 0, "the one behind them");
   for (uint32_t i = 0; i < extra; i++)
      rt_expect(h, n + i, more[i].type, more[i].instance, more[i].geometry, more[i].primitive,
                "one of several geometries or boxes");
   if (h[n + 3].data != 0xdada0002 || h[n + 4].data != 0xdada0001)
      fail("rt-v2: a primitive's data");
   h = rt_trace(0, 119, rays, 1);
   rt_expect(h, 0, 0, 0, 0, 0, "a scene of nothing");
   WAIT("the refusal counted", ld(&rt_ctx->hdr->refusals) == refusals + 1);
   puts("rt-v2: 14 formats, five geometries, boxes, nothing, tokens good and bad");

   /* The scene updated in place: other children and neutral ones in their places. */
   const uint32_t scene = KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION;
   rt_begin();
   rt_compute();
   rt_instance(0, 0, KOSM_AS_INACTIVE);
   rt_instance(first_bad, 10.0f * first_bad, rt_token(115));
   rt_build(KOSM_AS2_TOP, 118, 118, scene, n, RT_INSTANCES);
   rt_done("a scene updated");
   h = rt_trace(0, 118, rays, n);
   rt_expect(h, 0, 0, 0, 0, 0, "an instance gone in an update");
   rt_expect(h, first_bad, 2, first_bad, 0, 0, "an instance come in an update");
   rt_expect(h, 1, 1, 1, 0, 0, "an instance that stayed");

   /* 114 moved by an update into a structure of its own, and a clone of it;
    * the scene copied, whose children then are destroyed: both go on. */
   float (*m)[12] = (void *)(rt_ptr + RT_VERTICES + 8192 + 1024);
   m[0][7] = 5;
   const uint64_t five_size = kh_obj_get(rt_ctx, 114, KH_AS2)->size;
   if (rt_create(120, five_size, KOSM_AS2_GENERIC) || rt_create(121, five_size + 5, KOSM_AS2_GENERIC) ||
       rt_create(122, kh_obj_get(rt_ctx, 118, KH_AS2)->size, KOSM_AS2_GENERIC))
      fail("rt-v2: no room for copies");
   rt_begin();
   rt_compute();
   rt_build(KOSM_AS2_BOTTOM, 120, 114, scene, 5, RT_GEOMETRY + 4096);
   rt_order();
   rt_copy(120, 121, KOSM_AS2_CLONE);
   rt_copy(118, 122, KOSM_AS2_CLONE);
   rt_write_size(114, RT_SIZES);
   rt_write_size(121, RT_SIZES + 8);
   rt_write_size(118, RT_SIZES + 16);
   rt_done("an update into another, clones and sizes");
   const uint64_t *sizes = (const uint64_t *)(rt_ptr + RT_SIZES);
   if (!sizes[0] || sizes[0] > five_size || sizes[1] != sizes[0] || !sizes[2])
      fail("rt-v2: a compacted size");
   for (uint32_t i = 0; i < 14; i++)
      rt_destroy(100 + i);
   h = rt_trace(0, 122, rays, n);
   rt_expect(h, 3, 1, 3, 0, 0, "a clone's child after its destroy");
   if (kh_obj_get(rt_ctx, 103, KH_AS2) || rt_live() != 5)
      fail("rt-v2: a destroyed structure is still live");

   /* 121 and 122 compacted; the scene built again of them and stale tokens */
   if (rt_create(123, sizes[1], KOSM_AS2_BOTTOM) || rt_create(124, sizes[2], KOSM_AS2_TOP))
      fail("rt-v2: no room for compacted ones");
   rt_begin();
   rt_compute();
   rt_copy(121, 123, KOSM_AS2_COMPACT);
   rt_copy(118, 124, KOSM_AS2_COMPACT);
   rt_order();
   /* a compacted one updated in place */
   m[0][7] = 6;
   rt_build(KOSM_AS2_BOTTOM, 123, 123, scene, 5, RT_GEOMETRY + 4096);
   rt_done("two compacted");
   h = rt_trace(0, 124, rays, n);
   rt_expect(h, 3, 1, 3, 0, 0, "a compacted scene");
   rt_instance(0, 0, rt_token(123));
   rt_instance(1, 10, rt_token(120));
   rt_begin();
   rt_compute();
   rt_build(KOSM_AS2_TOP, 118, 0, scene, n, RT_INSTANCES);
   rt_done("a scene built again");
   rays[0][1] = 6;
   rays[1][1] = 5;
   h = rt_trace(0, 118, rays, n);
   rt_expect(h, 0, 1, 0, 1, 0, "a compacted structure, updated");
   rt_expect(h, 1, 1, 1, 1, 0, "one updated from another");
   rt_expect(h, 3, 0, 0, 0, 0, "a token of a destroyed structure");
   puts("rt-v2: updates, clones, compaction, children that outlive their destroy");

   /* The other queue builds, this one traces. */
   rays[1][1] = 0;
   rt_instance(1, 10, rt_token(115));
   rt_begin();
   rt_compute();
   rt_build(KOSM_AS2_TOP, 125, 0, 0, n, RT_INSTANCES);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(1, KOSM_COMMIT_AS);
   rt_wait("a build on another queue");
   h = rt_trace(0, 125, rays, 2);
   rt_expect(h, 1, 2, 1, 0, 0, "a scene of another queue");

   /* A build of a scene and its trace in one encoder, by a table set before. */
   rt_instance(1, 10, rt_token(120));
   rays[1][1] = 5;
   rt_begin();
   rt_compute();
   rt_trace_table(125, rays, 2);
   rt_build(KOSM_AS2_TOP, 125, 0, 0, n, RT_INSTANCES);
   rt_barrier(KOSM_BARRIER_ENCODER_STAGES, RT_STAGE_AS, MTL_STAGE_DISPATCH);
   rt_trace_go(2);
   rt_done("a build and a trace in an encoder");
   rt_expect((const struct rt_hit *)(rt_ptr + RT_HITS), 1, 1, 1, 1, 0, "the guest's table after a build");

   /* More than a queue's memory for checked instances in one commit: some
    * of it is used again behind a barrier, and the last scene is whole. */
   rt_v2_many();

   for (uint32_t id = 114; id <= 125; id++)
      rt_destroy(id);
   rt_destroy(90);
   WAIT("every structure released", rt_ctx->as_bytes == 0 && !atomic_load(&rt_ctx->has_graves));
   struct kh_as2_ctx *a = atomic_load(&rt_ctx->as2);
   if (a->slots_taken || a->live_first || a->live_last)
      fail("rt-v2: a slot is not free");
   if (!sentinel_ok())
      fail("rt-v2: the sentinel is lost");
   ctx_close_at(RT_CTX, 1);
   puts("PASS rt-v2 gpu");
}

/* What a barrier with the stage gets on its way to Metal, by each path: a held
 * one put on the next encoder that has the stages, and one in an encoder. */
static void
rt_v2_barrier(void)
{
   const uint32_t A = RT_STAGE_AS, D = MTL_STAGE_DISPATCH, B = MTL_STAGE_BLIT, F = MTL_STAGE_FRAGMENT;
   rt_open(1);
   const struct kosm_create_texture rt = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(rt), 0),
      .id = 10, .serial = 1, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8,
      .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
      .usage = 0x04 /* RenderTarget */, .memory = {KOSM_REGION_PRIVATE, 0},
   };
   rput(RT_CTX, &rt, sizeof(rt));
   const struct kosm_create_sync fence = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(fence), KOSM_SYNC_FENCE), .id = 11};
   rput(RT_CTX, &fence, sizeof(fence));
   ctx_consumed(RT_CTX);
   if (ctx_dead(rt_ctx))
      fail("rt-v2 barrier: no texture or fence");
   barriers_watch(kh_obj_get(rt_ctx, 10, KH_TEXTURE)->mtl);
   rt_begin();
   rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   rt_barrier(KOSM_BARRIER_QUEUE_STAGES, A, A);
   rt_barrier(KOSM_BARRIER_QUEUE_STAGES, F, A);
   rt_barrier(KOSM_BARRIER_QUEUE_STAGES, D, D); /* as it is */
   rt_barrier(KOSM_BARRIER_ENCODER_STAGES, A, D);
   struct kosm_s_fence f = {KOSM_HDR(KOSM_OP_S_FENCE_UPDATE, KOSM_WORDS(f), 0), 11, A};
   rt_put(&f, sizeof(f));
   rt_barrier(KOSM_BARRIER_STAGES, A, A | F);   /* held: to both encoders below */
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   f.hdr = KOSM_HDR(KOSM_OP_S_FENCE_WAIT, KOSM_WORDS(f), 0);
   rt_put(&f, sizeof(f));
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   const struct {
      struct kosm_s_render_begin rb;
      struct kosm_attachment att;
   } r = {.rb = {.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, KOSM_WORDS(r), 1),
                 .width = 16, .height = 16, .layers = 1, .samples = 1},
          .att = {.texture = 10, .actions = 1u << KOSM_ATT_STORE_SHIFT}};
   rt_put(&r, sizeof(r));
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, 0);
   rt_wait("barriers");
   const uint32_t E = A | D | B;
   const uint32_t want[][3] = {{2, E, E}, {2, F, E}, {2, D, D}, {2, E, E}, {1, E, F}};
   const uint32_t n = sizeof(want) / sizeof(want[0]);
   bool ok = atomic_load(&barriers.count) == n;
   for (uint32_t i = 0; ok && i < n; i++)
      ok = barriers.at[i].kind == want[i][0] && barriers.at[i].after == want[i][1] &&
           barriers.at[i].before == want[i][2];
   if (!ok) {
      for (uint32_t i = 0; i < atomic_load(&barriers.count) && i < 8; i++)
         fprintf(stderr, "barrier %u: encoder %u, 0x%x before 0x%x\n", i, barriers.at[i].kind,
                 barriers.at[i].after, barriers.at[i].before);
      fail("rt-v2 barrier: other stages than there should be");
   }
   ctx_close_at(RT_CTX, 1);
   puts("PASS rt-v2 barrier");
}

/* A context with a built bottom structure 100 and scene 102, both to be
 * updated and compacted, 101 never built, 103 of one byte, 104 an empty id (no
 * budget), 105 of v1, 106 of 102's size and no role; and the records a case
 * changes a word of. */
static struct kosm_as_geometry rt_g;
static struct kosm_s_build_as2 rt_bottom, rt_top;
#define RT_SCENE_FLAGS (KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION)

static void
rt_ready(uint32_t serial)
{
   rt_open(serial);
   const uint32_t size = rt_vertices(KOSM_AS_FORMAT_RGB32_FLOAT, RT_VERTICES, 12);
   rt_g = rt_triangle(RT_VERTICES, KOSM_AS_FORMAT_RGB32_FLOAT, 12, size);
   rt_geometries(RT_GEOMETRY, &rt_g, 1, false);
   rt_begin();
   rt_compute();
   rt_build(KOSM_AS2_BOTTOM, 100, 0, RT_SCENE_FLAGS, 1, RT_GEOMETRY);
   rt_order();
   rt_instance(0, 0, rt_token(100));
   rt_build(KOSM_AS2_TOP, 102, 0, RT_SCENE_FLAGS, 1, RT_INSTANCES);
   uint64_t bottom[3], top[3];
   rt_geometries(RT_GEOMETRY + 4096, &rt_g, 1, true);
   if (rt_query(KOSM_AS2_BOTTOM, RT_SCENE_FLAGS, 1, RT_GEOMETRY + 4096, bottom) ||
       rt_query(KOSM_AS2_TOP, RT_SCENE_FLAGS, 1, 0, top) ||
       rt_create(101, bottom[0], KOSM_AS2_BOTTOM) || rt_create(103, 1, KOSM_AS2_GENERIC) ||
       rt_create(106, top[0], KOSM_AS2_GENERIC) ||
       rt_create(104, H->rt.budget_bytes, KOSM_AS2_GENERIC) != KOSM_ERR_LIMIT)
      fail("rt-v2 refused: the structures");
   const struct kosm_create_as_storage v1 = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS, KOSM_WORDS(v1), 0), .id = 105, .serial = 1, .bytes = 4096,
      .token_slot = 91};
   rput(RT_CTX, &v1, sizeof(v1));
   rt_bottom = rt_build_record(KOSM_AS2_BOTTOM, 101, 0, RT_SCENE_FLAGS, 1, RT_GEOMETRY, bottom[1]);
   rt_top = rt_build_record(KOSM_AS2_TOP, 106, 0, RT_SCENE_FLAGS, 1, RT_INSTANCES, top[1]);
   rt_done("the structures of a case");
}

/* The case's record, alone in a stream; what the helper says of it. */
static uint32_t
rt_try(const void *rec, uint32_t bytes)
{
   rt_begin();
   rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   rt_put(rec, bytes);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, KOSM_COMMIT_AS);
   return rt_error_wait();
}

static uint32_t
rt_try_geometry(void)
{
   rt_geometries(RT_GEOMETRY, &rt_g, 1, false);
   return rt_try(&rt_bottom, sizeof(rt_bottom));
}

static uint32_t
rt_try_ring(const void *rec, uint32_t bytes)
{
   rput(RT_CTX, rec, bytes);
   return rt_error_wait();
}

/* Case i: what the helper said in *got, what it should in the return value;
 * *name NULL past the last. Those that should be taken are among them. */
static uint32_t
rt_case(uint32_t i, const char **name, uint32_t *got)
{
   struct kosm_as_geometry *g = &rt_g;
   struct kosm_s_build_as2 *b = &rt_bottom, *t = &rt_top;
   const struct kosm_u64 far = kosm_u64_make(rt_gpu + RT_BYTES);
   struct kosm_query_as_sizes2 q = {
      .hdr = KOSM_HDR(KOSM_OP_QUERY_AS_SIZES2, KOSM_WORDS(q), 0), .serial = 1,
      .slot = {900, 901, 902}, .type = KOSM_AS2_BOTTOM, .count = 1,
      .geometries = {RT_DATA, RT_GEOMETRY + 4096}};
   struct kosm_create_as2 n = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2, KOSM_WORDS(n), 0), .id = 110, .serial = 1, .token_slot = 111,
      .size = kosm_u64_make(4096)};
   struct kosm_s_copy_as c = {KOSM_HDR(KOSM_OP_S_COPY_AS, KOSM_WORDS(c), KOSM_AS2_CLONE), 100, 101};
   struct kosm_s_write_as_size w = {KOSM_HDR(KOSM_OP_S_WRITE_AS_SIZE, KOSM_WORDS(w), 0), 100,
                                    kosm_u64_make(rt_gpu + RT_SIZES)};
   uint32_t at = 0;
   *name = NULL;
#define GEOMETRY(err, ...) if (i == at++) { *name = #__VA_ARGS__; __VA_ARGS__; *got = rt_try_geometry(); return err; }
#define BOTTOM(err, ...) if (i == at++) { *name = "bottom: " #__VA_ARGS__; __VA_ARGS__; *got = rt_try(b, sizeof(*b)); return err; }
#define TOP(err, ...) if (i == at++) { *name = "top: " #__VA_ARGS__; __VA_ARGS__; *got = rt_try(t, sizeof(*t)); return err; }
#define QUERY(err, ...) if (i == at++) { *name = "query: " #__VA_ARGS__; __VA_ARGS__; *got = rt_try_ring(&q, sizeof(q)); return err; }
#define CREATE(err, ...) if (i == at++) { *name = "create: " #__VA_ARGS__; __VA_ARGS__; *got = rt_try_ring(&n, sizeof(n)); return err; }
#define COPY(err, ...) if (i == at++) { *name = "copy: " #__VA_ARGS__; __VA_ARGS__; *got = rt_try(&c, sizeof(c)); return err; }
#define SIZE(err, ...) if (i == at++) { *name = "size: " #__VA_ARGS__; __VA_ARGS__; *got = rt_try(&w, sizeof(w)); return err; }
#define HDR(r, a) (r).hdr = ((r).hdr & 0xffffu) | (uint32_t)(a) << 16
#define UPDATE(r, from) HDR(r, KOSM_AS2_UPDATE), (r).src = (from)
   /* geometries */
   GEOMETRY(0, g->type = KOSM_AS_TRIANGLES)
   GEOMETRY(KOSM_ERR_RANGE, g->type = KOSM_AS_INSTANCES)
   GEOMETRY(KOSM_ERR_RANGE, g->type = 3)
   GEOMETRY(KOSM_ERR_OP, g->type = KOSM_AS_BOXES)
   GEOMETRY(KOSM_ERR_OP, g->flags = 8)
   GEOMETRY(KOSM_ERR_OP, g->pad = 1)
   GEOMETRY(KOSM_ERR_OP, g->pad2.hi = 1)
   GEOMETRY(KOSM_ERR_RANGE, g->vertex_format = 0)
   GEOMETRY(KOSM_ERR_RANGE, g->vertex_format = 28)
   GEOMETRY(KOSM_ERR_RANGE, g->vertex_format = 64 + 30)
   GEOMETRY(KOSM_ERR_RANGE, g->stride = 8)
   GEOMETRY(KOSM_ERR_RANGE, g->stride = 0)
   GEOMETRY(KOSM_ERR_RANGE, g->stride = 14)
   GEOMETRY(KOSM_ERR_RANGE, g->primitives = 2)
   GEOMETRY(KOSM_ERR_OP, g->primitives = 0)
   GEOMETRY(0, g->primitives = 0, g->input.lo = g->input.hi = 0)
   GEOMETRY(0, *g = (struct kosm_as_geometry){.type = KOSM_AS_BOXES, .stride = 24})
   GEOMETRY(KOSM_ERR_RANGE, g->primitives = 1u << 28)
   GEOMETRY(KOSM_ERR_RANGE, g->input_bytes = kosm_u64_make(35))
   GEOMETRY(KOSM_ERR_RANGE, g->input.lo += 2)
   GEOMETRY(KOSM_ERR_REGION, g->input = kosm_u64_make(0))
   GEOMETRY(KOSM_ERR_REGION, g->input = kosm_u64_make(rt_gpu + RT_BYTES - 32))
   GEOMETRY(KOSM_ERR_REGION, g->stride = 32, g->input = kosm_u64_make(rt_gpu + RT_BYTES - 76),
            g->input_bytes = kosm_u64_make(76)) /* non-indexed: Metal needs 3 * stride = 96 */
   GEOMETRY(0, g->index_type = KOSM_AS_INDEX_UINT16, g->indices = kosm_u64_make(rt_gpu + 1026),
            g->stride = 0xfffffffcu, g->input = kosm_u64_make(rt_gpu + RT_BYTES - 12),
            g->input_bytes = kosm_u64_make(12)) /* indexed: exact input_bytes, no stride inflation */
   GEOMETRY(KOSM_ERR_REGION, *g = (struct kosm_as_geometry){
               .type = KOSM_AS_BOXES, .primitives = 1, .stride = 0xfffffffcu,
               .input = kosm_u64_make(rt_gpu + RT_BYTES - 24)})
   GEOMETRY(KOSM_ERR_REGION, *g = (struct kosm_as_geometry){
               .type = KOSM_AS_BOXES, .primitives = 1, .stride = 4096,
               .input = kosm_u64_make(rt_gpu + RT_BYTES - 24)})
   GEOMETRY(KOSM_ERR_REGION, g->input_bytes = kosm_u64_make(UINT64_MAX))
   GEOMETRY(KOSM_ERR_REGION, g->input = kosm_u64_make(UINT64_MAX - 35))
   GEOMETRY(KOSM_ERR_OP, g->indices = kosm_u64_make(rt_gpu + RT_VERTICES))
   GEOMETRY(KOSM_ERR_RANGE, g->index_type = 3, g->indices = kosm_u64_make(rt_gpu + RT_VERTICES))
   GEOMETRY(KOSM_ERR_REGION, g->index_type = KOSM_AS_INDEX_UINT32)
   GEOMETRY(0, g->index_type = KOSM_AS_INDEX_UINT32, g->indices = kosm_u64_make(rt_gpu + 1028))
   GEOMETRY(0, g->index_type = KOSM_AS_INDEX_UINT16, g->indices = kosm_u64_make(rt_gpu + 1026))
   GEOMETRY(KOSM_ERR_RANGE, g->index_type = KOSM_AS_INDEX_UINT16, g->indices = kosm_u64_make(rt_gpu + 1025))
   GEOMETRY(KOSM_ERR_RANGE, g->index_type = KOSM_AS_INDEX_UINT32, g->indices = kosm_u64_make(rt_gpu + 1026))
   GEOMETRY(KOSM_ERR_REGION, g->index_type = KOSM_AS_INDEX_UINT16, g->indices = kosm_u64_make(rt_gpu + RT_BYTES - 4))
   GEOMETRY(KOSM_ERR_OP, g->transform = kosm_u64_make(rt_gpu))
   GEOMETRY(KOSM_ERR_REGION, g->flags |= KOSM_AS_GEOMETRY_TRANSFORM)
   GEOMETRY(KOSM_ERR_RANGE, g->flags |= KOSM_AS_GEOMETRY_TRANSFORM, g->transform = kosm_u64_make(rt_gpu + 2))
   GEOMETRY(0, g->flags |= KOSM_AS_GEOMETRY_TRANSFORM, g->transform = kosm_u64_make(rt_gpu + RT_BYTES - 48))
   GEOMETRY(KOSM_ERR_REGION, g->flags |= KOSM_AS_GEOMETRY_TRANSFORM, g->transform = kosm_u64_make(rt_gpu + RT_BYTES - 44))
   GEOMETRY(KOSM_ERR_OP, g->data = kosm_u64_make(rt_gpu))
   GEOMETRY(KOSM_ERR_OP, g->data_stride = 4)
   GEOMETRY(KOSM_ERR_RANGE, g->data_bytes = 6, g->data_stride = 8, g->data = kosm_u64_make(rt_gpu))
   GEOMETRY(KOSM_ERR_RANGE, g->data_bytes = 8, g->data_stride = 4, g->data = kosm_u64_make(rt_gpu))
   GEOMETRY(KOSM_ERR_RANGE, g->data_bytes = 4100, g->data_stride = 4100, g->data = kosm_u64_make(rt_gpu))
   GEOMETRY(KOSM_ERR_REGION, g->data_bytes = 4, g->data_stride = 4, g->data = far)
   GEOMETRY(0, g->data_bytes = 12, g->data_stride = 0xfffffffcu,
            g->data = kosm_u64_make(rt_gpu + RT_BYTES - 12))
   GEOMETRY(KOSM_ERR_REGION, g->primitives = 2, g->input_bytes = kosm_u64_make(72),
            g->data_bytes = 12, g->data_stride = 0xfffffffcu,
            g->data = kosm_u64_make(rt_gpu + RT_BYTES - 12))
   /* builds */
   BOTTOM(0, b->dst = 101)
   BOTTOM(0, b->dst = 100)
   BOTTOM(KOSM_ERR_OP, HDR(*b, 2))
   BOTTOM(KOSM_ERR_OP, b->pad.lo = 1)
   BOTTOM(KOSM_ERR_OP, b->src = 100)
   BOTTOM(KOSM_ERR_OP, b->flags |= 32)
   BOTTOM(KOSM_ERR_OP, b->instances = kosm_u64_make(rt_gpu))
   BOTTOM(KOSM_ERR_RANGE, b->type = KOSM_AS2_GENERIC)
   BOTTOM(KOSM_ERR_RANGE, b->type = 3)
   BOTTOM(KOSM_ERR_RANGE, b->flags |= KOSM_AS2_PREFER_FAST_TRACE | KOSM_AS2_PREFER_FAST_BUILD)
   BOTTOM(KOSM_ERR_RANGE, b->count = KOSM_AS2_GEOMETRIES_MOST + 1)
   BOTTOM(KOSM_ERR_RANGE, b->geometries.offset = 2)
   BOTTOM(KOSM_ERR_REGION, b->geometries.offset = RT_BYTES - 76)
   BOTTOM(KOSM_ERR_REGION, b->geometries.region = 3)
   BOTTOM(KOSM_ERR_REGION, b->geometries.region = 1u | KOSM_REF_BUFFER_BIT)
   BOTTOM(KOSM_ERR_ID, b->dst = 0)
   BOTTOM(KOSM_ERR_ID, b->dst = 99)
   BOTTOM(KOSM_ERR_ID, b->dst = 104)   /* an empty one */
   BOTTOM(KOSM_ERR_ID, b->dst = 105)   /* v1's */
   BOTTOM(KOSM_ERR_ID, b->dst = 102)   /* a scene */
   BOTTOM(KOSM_ERR_RANGE, b->dst = 103)
   BOTTOM(KOSM_ERR_RANGE, b->scratch_bytes.lo = 128)
   BOTTOM(KOSM_ERR_RANGE, b->scratch.lo += 128)
   BOTTOM(KOSM_ERR_REGION, b->scratch = far)
   BOTTOM(KOSM_ERR_REGION, b->scratch_bytes = kosm_u64_make(RT_BYTES))
   BOTTOM(KOSM_ERR_REGION, b->scratch = kosm_u64_make(UINT64_MAX - 255))
   BOTTOM(KOSM_ERR_REGION, b->scratch_bytes = kosm_u64_make(UINT64_MAX))
   BOTTOM(KOSM_ERR_REGION, b->geometries.offset = UINT32_MAX - 3)
   BOTTOM(KOSM_ERR_RANGE, b->scratch = kosm_u64_make(rt_gpu + RT_VERTICES)) /* over its vertices */
   GEOMETRY(KOSM_ERR_RANGE, g->index_type = KOSM_AS_INDEX_UINT32, g->indices = b->scratch)
   GEOMETRY(KOSM_ERR_RANGE, g->flags |= KOSM_AS_GEOMETRY_TRANSFORM, g->transform = b->scratch)
   GEOMETRY(KOSM_ERR_RANGE, g->data_bytes = 4, g->data_stride = 4, g->data = b->scratch)
   GEOMETRY(0, g->data_bytes = 4, g->data_stride = 4, g->data = kosm_u64_make(kosm_u64_get(b->scratch) - 4))
   BOTTOM(0, UPDATE(*b, 100), b->dst = 100)
   BOTTOM(0, UPDATE(*b, 100))
   BOTTOM(KOSM_ERR_ID, UPDATE(*b, 0))
   BOTTOM(KOSM_ERR_ID, UPDATE(*b, 101)) /* never built */
   BOTTOM(KOSM_ERR_ID, UPDATE(*b, 102))
   BOTTOM(KOSM_ERR_ID, UPDATE(*b, 105))
   BOTTOM(KOSM_ERR_RANGE, UPDATE(*b, 100), b->dst = 103)
   BOTTOM(KOSM_ERR_RANGE, UPDATE(*b, 100), b->flags = KOSM_AS2_ALLOW_UPDATE)
   BOTTOM(KOSM_ERR_RANGE, UPDATE(*b, 100), b->count = 0)
   GEOMETRY(KOSM_ERR_RANGE, UPDATE(*b, 100), g->flags = 0)
   GEOMETRY(0, UPDATE(*b, 100), g->stride = 16, g->input_bytes = kosm_u64_make(44))
   GEOMETRY(KOSM_ERR_RANGE, UPDATE(*b, 100), g->vertex_format = KOSM_AS_FORMAT_RGBA32_FLOAT, g->stride = 16, g->input_bytes = kosm_u64_make(48))
   if (i == at++) {
      *name = "an update of one built without ALLOW_UPDATE";
      b->flags = KOSM_AS2_ALLOW_COMPACTION;
      if (rt_try(b, sizeof(*b)))
         fail("rt-v2 refused: the build before the case");
      UPDATE(*b, 101);
      *got = rt_try(b, sizeof(*b));
      return KOSM_ERR_RANGE;
   }
   if (i == at++) {
      *name = "a million geometries in a commit";
      rt_begin();
      rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
      memset(g, 0, sizeof(*g));
      g->vertex_format = KOSM_AS_FORMAT_RGB32_FLOAT;
      g->stride = 12;
      for (uint32_t k = 0; k < 16384; k++)
         rt_geometries(RT_GEOMETRY + k * 80, g, 1, false);
      if (rt_create(112, 16u << 20, KOSM_AS2_BOTTOM))
         fail("rt-v2 refused: no large structure");
      b->dst = 112;
      b->count = 16384;
      b->flags = 0;
      for (uint32_t k = 0; k < 65; k++) /* 2^20 / 16384 and one */
         rt_put(b, sizeof(*b));
      rt_word(KOSM_OP_S_END_ENCODER, 0);
      rt_commit_as(0, KOSM_COMMIT_AS);
      *got = rt_error_wait();
      return KOSM_ERR_LIMIT;
   }
   TOP(0, t->dst = 106)
   TOP(0, t->count = 0)
   TOP(0, UPDATE(*t, 102))
   TOP(KOSM_ERR_RANGE, UPDATE(*t, 102), t->count = 0)
   TOP(KOSM_ERR_ID, UPDATE(*t, 100))
   TOP(KOSM_ERR_ID, t->dst = 100)
   TOP(KOSM_ERR_OP, t->geometries.region = RT_DATA)
   TOP(KOSM_ERR_RANGE, t->count = KOSM_AS2_INSTANCES_MOST + 1)
   TOP(KOSM_ERR_REGION, t->count = KOSM_AS2_INSTANCES_MOST)
   TOP(KOSM_ERR_RANGE, t->instances.lo += 4)
   TOP(KOSM_ERR_REGION, t->instances = kosm_u64_make(rt_gpu + RT_BYTES - 64))
   TOP(KOSM_ERR_REGION, t->instances = kosm_u64_make(0))
   /* where they stand */
   if (i == at++) {
      *name = "a build in no encoder";
      rt_begin();
      rt_put(b, sizeof(*b));
      rt_commit_as(0, KOSM_COMMIT_AS);
      *got = rt_error_wait();
      return KOSM_ERR_STREAM;
   }
   for (uint32_t k = 0; k < 3; k++)
      if (i == at++) {
         *name = "a commit without KOSM_COMMIT_AS";
         rt_begin();
         rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
         k == 0 ? rt_put(b, sizeof(*b)) : k == 1 ? rt_put(&c, sizeof(c)) : rt_put(&w, sizeof(w));
         rt_word(KOSM_OP_S_END_ENCODER, 0);
         rt_commit_as(0, 0);
         *got = rt_error_wait();
         return KOSM_ERR_STREAM;
      }
   if (i == at++) {
      *name = "a commit flag nobody knows";
      rt_begin();
      rt_commit_as(0, 8);
      *got = rt_error_wait();
      return KOSM_ERR_OP;
   }
   if (i == at++) {
      *name = "v1 binds a scene of v2";
      const struct kosm_create_argument_table tb = {
         KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(tb), 0), 30, 31};
      rput(RT_CTX, &tb, sizeof(tb));
      const struct kosm_s_bind_as v = {KOSM_HDR(KOSM_OP_S_BIND_AS, KOSM_WORDS(v), 0), 30, 102};
      *got = rt_try(&v, sizeof(v));
      return KOSM_ERR_ID;
   }
   if (i == at++) {
      *name = "v1 builds a structure of v2";
      const struct kosm_s_build_geometry v = {
         .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS, KOSM_WORDS(v), KOSM_AS_TRIANGLES), .id = 101, .count = 1,
         .input = kosm_u64_make(rt_gpu + RT_VERTICES), .scratch = kosm_u64_make(rt_gpu + RT_SCRATCH)};
      rt_begin();
      rt_put(&v, sizeof(v));
      rt_commit_as(0, KOSM_COMMIT_AS);
      *got = rt_error_wait();
      return KOSM_ERR_ID;
   }
   /* copies */
   COPY(0, c.dst = 101)
   COPY(0, c.src = 102, c.dst = 106)
   COPY(KOSM_ERR_OP, HDR(c, 2))
   COPY(KOSM_ERR_OP, HDR(c, 3))
   COPY(KOSM_ERR_ID, c.src = 101, c.dst = 100)
   COPY(KOSM_ERR_ID, c.src = 105)
   COPY(KOSM_ERR_ID, c.dst = 105)
   COPY(KOSM_ERR_ID, c.dst = 104)
   COPY(KOSM_ERR_ID, c.dst = 102)
   COPY(KOSM_ERR_RANGE, c.dst = 100)
   COPY(KOSM_ERR_RANGE, HDR(c, KOSM_AS2_COMPACT), c.dst = 100)
   COPY(KOSM_ERR_ID, c.src = UINT32_MAX)
   COPY(KOSM_ERR_ID, c.dst = KOSM_ID_MAX)
   COPY(KOSM_ERR_RANGE, c.dst = 103)
   COPY(0, HDR(c, KOSM_AS2_COMPACT))
   COPY(KOSM_ERR_RANGE, HDR(c, KOSM_AS2_COMPACT), c.dst = 103) /* its size is not known */
   if (i == at++) {
      *name = "a compaction without ALLOW_COMPACTION";
      b->flags = 0;
      if (rt_try(b, sizeof(*b)))
         fail("rt-v2 refused: the build before the case");
      c = (struct kosm_s_copy_as){KOSM_HDR(KOSM_OP_S_COPY_AS, KOSM_WORDS(c), KOSM_AS2_COMPACT), 101, 100};
      *got = rt_try(&c, sizeof(c));
      return KOSM_ERR_RANGE;
   }
   /* sizes */
   SIZE(0, w.id = 100)
   SIZE(0, w.id = 102)
   SIZE(KOSM_ERR_OP, HDR(w, 1))
   SIZE(KOSM_ERR_ID, w.id = 101)
   SIZE(KOSM_ERR_ID, w.id = 105)
   SIZE(KOSM_ERR_RANGE, w.dst.lo += 4)
   SIZE(KOSM_ERR_REGION, w.dst = far)
   SIZE(KOSM_ERR_REGION, w.dst = kosm_u64_make(0))
   SIZE(KOSM_ERR_REGION, w.dst = kosm_u64_make(UINT64_MAX - 7))
   /* queries */
   QUERY(0, q.count = 1)
   QUERY(0, q.count = 0)
   QUERY(0, q.type = KOSM_AS2_TOP, q.geometries = (struct kosm_ref){0, 0}, q.count = KOSM_AS2_INSTANCES_MOST)
   QUERY(KOSM_ERR_OP, HDR(q, 1))
   QUERY(KOSM_ERR_OP, q.flags = 32)
   QUERY(KOSM_ERR_OP, q.type = KOSM_AS2_TOP)
   QUERY(KOSM_ERR_OP, q.geometries.offset = RT_GEOMETRY) /* it has addresses */
   QUERY(KOSM_ERR_RANGE, q.type = 0)
   QUERY(KOSM_ERR_RANGE, q.flags = KOSM_AS2_PREFER_FAST_TRACE | KOSM_AS2_PREFER_FAST_BUILD)
   QUERY(KOSM_ERR_RANGE, q.count = KOSM_AS2_GEOMETRIES_MOST + 1)
   QUERY(KOSM_ERR_RANGE, q.slot[1] = 900)
   QUERY(KOSM_ERR_RANGE, q.slot[2] = 900)
   QUERY(KOSM_ERR_RANGE, q.slot[2] = 901)
   QUERY(KOSM_ERR_RANGE, q.slot[2] = 1024)
   QUERY(KOSM_ERR_REGION, q.geometries.region = 9)
   /* creates */
   CREATE(0, n.type = KOSM_AS2_TOP)
   CREATE(KOSM_ERR_OP, HDR(n, 1))
   CREATE(KOSM_ERR_OP, n.pad = 1)
   CREATE(KOSM_ERR_RANGE, n.type = 3)
   CREATE(KOSM_ERR_RANGE, n.size.lo = 0)
   CREATE(KOSM_ERR_RANGE, n.size.hi = 1u << 20)
   CREATE(KOSM_ERR_RANGE, n.token_slot = 110)
   CREATE(KOSM_ERR_RANGE, n.token_slot = 1024)
   CREATE(KOSM_ERR_RANGE, n.id = 1024)
   CREATE(KOSM_ERR_ID, n.id = 0)
   CREATE(KOSM_ERR_ID, n.id = 100)
#undef GEOMETRY
#undef BOTTOM
#undef TOP
#undef QUERY
#undef CREATE
#undef COPY
#undef SIZE
#undef HDR
#undef UPDATE
   return 0;
}

static void
rt_v2_refused(void)
{
   uint32_t bad = 0, refused = 0, i = 0;
   for (;; i++) {
      rt_ready(i + 1);
      const char *name;
      uint32_t got = 0;
      const uint32_t want = rt_case(i, &name, &got);
      if (name && got != want) {
         fprintf(stderr, "rt-v2 refused: %s: error %u, not %u\n", name, got, want);
         bad++;
      }
      refused += got != 0;
      ctx_close_at(RT_CTX, i + 1);
      if (!name)
         break;
   }
   if (!sentinel_ok())
      fail("rt-v2 refused: the sentinel is lost");
   /* and nothing of it was ever given to the GPU */
   pthread_mutex_lock(&H->gpu_history.lock);
   const size_t ran = H->gpu_history.count;
   pthread_mutex_unlock(&H->gpu_history.lock);
   if (bad || ran)
      fail("rt-v2 refused");
   printf("PASS rt-v2 refused: %u cases, %u refused, nothing on the GPU\n", i, refused);
}

static void
rt_v2_budget(void)
{
   const struct kosm_rt_caps *rt = (const void *)((const uint8_t *)H->dp + KOSM_RT_CAPS_OFFSET);
   if (rt->budget_bytes != 64u << 20 || memcmp(rt, &H->rt, sizeof(*rt)))
      fail("rt-v2 budget: not what the environment says (64 at least)");
   rt_open(1);
   if (rt_create(100, 40u << 20, 0) || rt_create(101, 40u << 20, 0) != KOSM_ERR_LIMIT ||
       rt_create(102, 16u << 20, 0) || rt_create(103, 16u << 20, 0) != KOSM_ERR_LIMIT)
      fail("rt-v2 budget: more or less than it was given");
   if (ld(&rt_ctx->hdr->refusals))
      fail("rt-v2 budget: a full budget is no refusal");
   /* an id without a structure is taken, and destroyed as any other */
   rt_destroy(101);
   rt_destroy(100);
   if (rt_create(101, 40u << 20, 0))
      fail("rt-v2 budget: a destroyed structure still counts");
   rt_destroy(101);
   rt_destroy(102);
   rt_destroy(103);
   /* the largest query: how long it holds the ring thread */
   memset(rt_ptr, 0, KOSM_AS2_GEOMETRIES_MOST * sizeof(struct kosm_as_geometry));
   for (uint32_t i = 0; i < KOSM_AS2_GEOMETRIES_MOST; i++) {
      struct kosm_as_geometry *g = (struct kosm_as_geometry *)rt_ptr + i;
      g->primitives = 1;
      g->vertex_format = KOSM_AS_FORMAT_RGB32_FLOAT;
      g->stride = 12;
   }
   uint64_t sizes[3];
   const uint64_t t0 = now_ns();
   if (rt_query(KOSM_AS2_BOTTOM, 0, KOSM_AS2_GEOMETRIES_MOST, 0, sizes) || sizes[0] < 1u << 20)
      fail("rt-v2 budget: a query of every geometry there may be");
   printf("rt-v2 budget: 65536 geometries queried in %.1f ms\n", (now_ns() - t0) / 1e6);
   /* and so many at once */
   H->rt.max_structures = 3;
   for (uint32_t i = 0; i < 4; i++)
      if (rt_create(110 + i, 576, 0) != (i < 3 ? 0 : KOSM_ERR_LIMIT))
         fail("rt-v2 budget: more structures than it says");
   rt_destroy(111);
   if (rt_create(114, 576, 0))
      fail("rt-v2 budget: a slot not free after a destroy");
   /* another token for the same slot */
   const uint64_t old = rt_token(114);
   rt_destroy(114);
   if (rt_create(114, 576, 0) || rt_token(114) == old)
      fail("rt-v2 budget: a token given twice");
   if (ctx_dead(rt_ctx))
      fail("rt-v2 budget: the context was refused");
   ctx_close_at(RT_CTX, 1);
   if (!sentinel_ok())
      fail("rt-v2 budget: the sentinel is lost");
   puts("PASS rt-v2 budget");
}

#define RT_EVENT 40u                   /* a shared event, mirrored in slot 9 */
#define RT_GATE  10u                   /* an event slot: the kernel's gate */

static void
rt_event_make(void)
{
   const struct kosm_create_sync cs = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(cs), KOSM_SYNC_SHARED_EVENT),
      .id = RT_EVENT, .slot = 9};
   rput(RT_CTX, &cs, sizeof(cs));
}

static void
rt_queue_event(uint32_t op, uint32_t queue, uint64_t value)
{
   const struct kosm_queue_event e = {KOSM_HDR(op, KOSM_WORDS(e), queue), RT_EVENT, kosm_u64_make(value)};
   rput(RT_CTX, &e, sizeof(e));
}

/* What queue to runs next comes after all that queue from has: on the GPU, the
 * signal in the ring before its wait. */
static void
rt_then(uint32_t from, uint32_t to)
{
   if (from == to)
      return;
   rt_queue_event(KOSM_OP_QUEUE_SIGNAL, from, ++rt_event);
   rt_queue_event(KOSM_OP_QUEUE_WAIT, to, rt_event);
}

static void
rt_event_set(uint64_t value)
{
   const struct kosm_event_set e = {KOSM_HDR(KOSM_OP_EVENT_SET, KOSM_WORDS(e), 0), RT_EVENT,
                                    kosm_u64_make(value)};
   rput(RT_CTX, &e, sizeof(e));
}

/* The queue's encode thread stops here until rt_gate_open: in the ring with
 * the next record that is put there. */
static void
rt_gate(uint32_t queue, uint64_t value)
{
   const struct kosm_queue_event e = {KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(e), queue), RT_GATE,
                                      kosm_u64_make(value)};
   rstage(RT_CTX, &e, sizeof(e));
}

static void
rt_gate_open(uint64_t value)
{
   atomic_store((_Atomic uint64_t *)(rt_ctx->block + rt_ctx->events_offset) + RT_GATE, value);
}

/* The set of a scene's children; it is shared with clones. */
static struct kh_as2_set *
rt_children(uint32_t id)
{
   struct kh_as2_ctx *a = atomic_load(&rt_ctx->as2);
   pthread_mutex_lock(&a->lock);
   struct kh_as2_set *set = kh_obj_get(rt_ctx, id, KH_AS2)->as2->children;
   pthread_mutex_unlock(&a->lock);
   return set;
}

/* How many it holds for a scene; not all of the table. */
static uint32_t
rt_kept(uint32_t id)
{
   struct kh_as2_ctx *a = atomic_load(&rt_ctx->as2);
   const struct kh_as2_set *set = rt_children(id);
   pthread_mutex_lock(&a->lock);
   const uint32_t n = !set ? 0 : set->all ? UINT32_MAX : set->count;
   pthread_mutex_unlock(&a->lock);
   return n;
}

/* A bottom structure of so much storage, whose build goes into the stream:
 * the triangle of slot what, at y = 2 * what. */
static void
rt_triangle_at(uint32_t what)
{
   float *v = (float *)(rt_ptr + RT_VERTICES + what * 64);
   const float t[9] = {0, 2.0f * what, 0, 1, 2.0f * what, 0, 0, 2.0f * what + 1, 0};
   memcpy(v, t, sizeof(t));
   const struct kosm_as_geometry g =
      rt_triangle(RT_VERTICES + what * 64, KOSM_AS_FORMAT_RGB32_FLOAT, 12, 12);
   rt_geometries(RT_GEOMETRY + what * 80, &g, 1, false);
}

static void
rt_bottom_of(uint32_t id, uint64_t size, uint32_t what)
{
   rt_triangle_at(what);
   if (size && rt_create(id, size, KOSM_AS2_GENERIC))
      fail("rt-v2: no room for a structure");
   rt_build(KOSM_AS2_BOTTOM, id, 0, KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION, 1,
            RT_GEOMETRY + what * 80);
}

/* A scene of one instance, the i-th of the memory. */
static void
rt_scene_of(uint32_t id, uint32_t src, uint32_t i, uint64_t token)
{
   rt_instance(i, 0, token);
   ((struct kosm_as_instance *)(rt_ptr + RT_INSTANCES))[i].user_id = 1000;
   rt_build(KOSM_AS2_TOP, id, src, KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION, 1,
            RT_INSTANCES + i * 72);
}

static void
rt_hits(uint32_t queue, uint32_t scene, int what, const char *name)
{
   const float at[1][2] = {{0, what < 0 ? 0 : 2.0f * what}};
   rt_expect(rt_trace(queue, scene, at, 1), 0, what >= 0, 0, 0, 0, name);
}

static void
rt_held_is(uint64_t bytes, const char *what)
{
   WAIT(what, rt_ctx->as_bytes == bytes);
}

/* Every byte and slot back, and the context closed. */
static void
rt_empty_close(const char *what)
{
   WAIT(what, rt_ctx->as_bytes == 0 && !atomic_load(&rt_ctx->has_graves));
   struct kh_as2_ctx *a = atomic_load(&rt_ctx->as2);
   for (uint32_t q = 0; q < rt_ctx->queues; q++)
      if (rt_ctx->q[q].taken)
         fail("rt-v2: the record of a build that is done");
   if (a->slots_taken || a->live_first || a->live_last)
      fail("rt-v2: a slot is not free");
   ctx_close_at(RT_CTX, rt_ctx->open_serial);
}

/* 64 MiB of budget, and structures of 24: two and no third. */
#define RT_BIG (24ull << 20)

static void
rt_v2_children(void)
{
   if (H->rt.budget_bytes != 64u << 20)
      fail("rt-v2 children: not the budget of the environment");
   rt_open(1);
   rt_tracer();
   rt_event_make();

   /* A scene of 100 alone, and 100 and 101 destroyed: 101 goes, and only it. */
   rt_begin();
   rt_compute();
   rt_bottom_of(100, RT_BIG, 0);
   rt_bottom_of(101, RT_BIG, 1);
   rt_order();
   rt_scene_of(110, 0, 0, rt_token(100));
   rt_done("a scene of one of two");
   ctx_consumed(RT_CTX);
   const uint64_t big = kh_obj_get(rt_ctx, 100, KH_AS2)->as_bytes;
   const uint64_t top = kh_obj_get(rt_ctx, 110, KH_AS2)->as_bytes;
   if (rt_kept(110) != 1 || rt_children(110)->members[0].obj != kh_obj_get(rt_ctx, 100, KH_AS2))
      fail("rt-v2 children: not the one child of the scene");
   rt_destroy(100);
   rt_destroy(101);
   if (rt_create(102, RT_BIG, 0))
      fail("rt-v2 children: a destroyed structure that no scene has still counts");
   if (rt_create(103, RT_BIG, 0) != KOSM_ERR_LIMIT)
      fail("rt-v2 children: a scene's child does not count");
   rt_destroy(103);
   rt_hits(0, 110, 0, "a scene whose child is destroyed");
   rt_destroy(110);
   rt_held_is(big, "the child gone with its scene");
   if (rt_create(100, RT_BIG, 0))
      fail("rt-v2 children: the child of a destroyed scene still counts");
   rt_destroy(100);
   rt_destroy(102);
   rt_held_is(0, "all of it back");
   puts("rt-v2 children: a scene keeps its own, and nothing else");

   /* The GPU held before the builds: a clone and a compaction are encoded
    * before anyone knows the scene's children, and then all but those two
    * are destroyed. Nothing goes while a build may still take it. */
   rt_queue_event(KOSM_OP_QUEUE_WAIT, 0, 1);
   rt_begin();
   rt_compute();
   rt_bottom_of(100, RT_BIG, 2);
   if (rt_create(120, 576, KOSM_AS2_BOTTOM))    /* a slot nothing is ever built in */
      fail("rt-v2 children: no structure 120");
   rt_bottom_of(101, RT_BIG, 3);
   rt_order();
   rt_scene_of(110, 0, 0, rt_token(100));
   if (rt_create(111, kh_obj_get(rt_ctx, 110, KH_AS2)->size, 0) ||
       rt_create(112, kh_obj_get(rt_ctx, 110, KH_AS2)->size, 0))
      fail("rt-v2 children: no room for copies");
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, KOSM_COMMIT_AS);
   rt_begin();
   rt_compute();
   rt_copy(110, 111, KOSM_AS2_CLONE);
   rt_copy(110, 112, KOSM_AS2_COMPACT);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, KOSM_COMMIT_AS);
   ctx_consumed(RT_CTX);
   if (rt_kept(110) || !rt_children(110) || rt_children(110) != rt_children(111) ||
       rt_children(110) != rt_children(112))
      fail("rt-v2 children: a scene and its copies have not one set, empty as yet");
   /* bits as a shader might leave them there: of a slot never built in, and of
    * all that are none; the check only adds to them */
   pthread_mutex_lock(&rt_ctx->compl_lock);
   struct kh_as2_taken *record = rt_ctx->q[0].taken;
   if (!record || record->next || record->count != 2 || record->slots < 3)
      fail("rt-v2 children: not one build in flight");
   uint32_t known = 0;
   for (uint32_t i = 0; i < record->count; i++)
      known |= 1u << record->table->members[i].slot;
   atomic_fetch_or(&record->bits[0], ~known);
   pthread_mutex_unlock(&rt_ctx->compl_lock);
   const uint64_t held = rt_ctx->as_bytes;
   rt_destroy(100);
   rt_destroy(101);
   rt_destroy(110);
   if (rt_create(103, RT_BIG, 0) != KOSM_ERR_LIMIT || rt_ctx->as_bytes != held)
      fail("rt-v2 children: storage went while a build that may take it was in flight");
   rt_destroy(103);
   rt_event_set(1);
   rt_wait("a scene and its copies");
   ctx_consumed(RT_CTX);
   if (rt_kept(111) != 1)
      fail("rt-v2 children: a clone made before the build ran has other children");
   if (rt_create(102, RT_BIG, 0))
      fail("rt-v2 children: a structure the scene did not take still counts");
   rt_hits(0, 111, 2, "a clone of a scene not yet built");
   rt_hits(1, 112, 2, "a compaction of a scene not yet built");
   /* the clone built again of the other, the compacted one destroyed */
   rt_begin();
   rt_compute();
   rt_bottom_of(102, 0, 4);
   rt_order();
   rt_scene_of(111, 0, 0, rt_token(102));
   rt_done("the clone built again");
   if (rt_kept(111) != 1 || rt_kept(112) != 1)
      fail("rt-v2 children: a scene built again, and what it was cloned with");
   rt_hits(1, 112, 2, "the other clone");
   rt_destroy(112);
   rt_destroy(120);
   rt_destroy(102);
   rt_held_is(big + kh_obj_get(rt_ctx, 111, KH_AS2)->as_bytes, "the first child gone with its last scene");
   rt_hits(0, 111, 4, "the clone built again");
   /* updated in place to no child at all */
   rt_begin();
   rt_compute();
   rt_scene_of(111, 111, 0, KOSM_AS_INACTIVE);
   rt_done("a scene updated to nothing");
   rt_held_is(kh_obj_get(rt_ctx, 111, KH_AS2)->as_bytes, "an update gave its child back");
   rt_hits(0, 111, -1, "a scene of nothing");
   rt_destroy(111);
   rt_held_is(0, "all of it back again");
   puts("rt-v2 children: copies before the build ran, stray bits, a rebuild and an update");

   /* More bitmaps in a commit than one has room for: the last builds share
    * one and keep what any of them took, those before have their own. A
    * structure in a high slot makes the bitmaps large. */
   enum { FAR = 8192, WORDS = FAR / 64 };
   const uint32_t builds = KH_AS2_BITS_MOST / (FAR / 8) + 64;
   rt_begin();
   rt_compute();
   rt_bottom_of(100, RT_BIG, 5);
   struct kh_as2_ctx *a = atomic_load(&rt_ctx->as2);
   uint64_t was[WORDS];
   pthread_mutex_lock(&a->lock);
   memcpy(was, a->slots, sizeof(was));
   memset(a->slots, 0xff, sizeof(was));
   pthread_mutex_unlock(&a->lock);
   if (rt_create(101, RT_BIG, KOSM_AS2_BOTTOM) || (rt_token(101) & 0xfffff) != FAR)
      fail("rt-v2 children: not the slot it should be");
   pthread_mutex_lock(&a->lock);
   memcpy(a->slots, was, sizeof(was));
   pthread_mutex_unlock(&a->lock);
   rt_bottom_of(101, 0, 6);
   rt_order();
   rt_scene_of(110, 0, 0, rt_token(100));
   rt_order();
   rt_scene_of(111, 0, 1, rt_token(101));
   uint64_t sizes[3];
   if (rt_query(KOSM_AS2_TOP, 0, 1, 0, sizes))
      fail("rt-v2 children: no sizes");
   for (uint32_t i = 0; i < builds; i++) {
      rt_order();
      rt_scratch = RT_SCRATCH + (1u << 20);
      const struct kosm_s_build_as2 b =
         rt_build_record(KOSM_AS2_TOP, 111, 0, 0, 1, RT_INSTANCES + 72, sizes[1]);
      rt_put(&b, sizeof(b));
   }
   rt_order();
   rt_scene_of(112, 0, 0, rt_token(100));
   rt_done("more builds than a commit has bitmaps");
   if (rt_kept(110) != 1 || rt_kept(112) != 2 || rt_children(111) != rt_children(112))
      fail("rt-v2 children: not those of builds that share a bitmap");
   rt_destroy(100);
   rt_destroy(101);
   rt_destroy(111);
   rt_hits(0, 110, 5, "a scene with a bitmap of its own");
   rt_hits(0, 112, 5, "a scene that shares one");
   rt_held_is(2 * big + 2 * top, "both children of the last");
   rt_destroy(112);
   rt_held_is(big + top, "the child of the first");
   rt_destroy(110);
   printf("rt-v2 children: %u builds in a commit\n", builds + 3);

   /* A close at its limit: the builds never run, and all goes with the context. */
   rt_queue_event(KOSM_OP_QUEUE_WAIT, 0, 99);
   rt_begin();
   rt_compute();
   rt_bottom_of(100, RT_BIG, 0);
   rt_order();
   rt_scene_of(110, 0, 0, rt_token(100));
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, KOSM_COMMIT_AS);
   ctx_consumed(RT_CTX);
   if (!rt_ctx->q[0].taken)
      fail("rt-v2 children: no build in flight");
   ctx_close_at(RT_CTX, 1);

   rt_open(2);
   if (rt_create(100, 576, 0))
      fail("rt-v2 children: no structure after a close");
   rt_destroy(100);
   rt_empty_close("a context after it");
   if (!sentinel_ok())
      fail("rt-v2 children: the sentinel is lost");
   puts("PASS rt-v2 children");
}

/* Whether a queue's encode thread is through with all handed to it. */
static bool
rt_encoded(uint32_t queue)
{
   pthread_mutex_lock(&rt_ctx->compl_lock);
   const bool done = rt_ctx->encoded_pos[queue] >= rt_ctx->pending_pos[queue];
   pthread_mutex_unlock(&rt_ctx->compl_lock);
   return done;
}

static uint64_t
rt_turns(void)
{
   pthread_mutex_lock(&rt_ctx->as_lock);
   const uint64_t n = rt_ctx->as_encoded;
   pthread_mutex_unlock(&rt_ctx->as_lock);
   return n;
}

static void
rt_nothing(uint32_t queue, uint32_t flags)
{
   rt_begin();
   rt_commit_as(queue, flags);
}

/* Queue 0 stands at a gate before the build all else needs. */
static void
rt_queues_order(void)
{
   rt_open(1);
   rt_tracer();
   rt_event_make();
   ctx_read(RT_CTX);
   rt_begin();
   rt_compute();
   rt_bottom_of(100, 0, 0);
   rt_order();
   rt_scene_of(110, 0, 0, rt_token(100));
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_gate(0, 1);
   rt_commit_as(0, KOSM_COMMIT_AS);
   rt_then(0, 1);
   /* queue 1: an update of what is not built yet by the helper's account,
    * behind a commit that takes no turn and is on its way to a batch */
   if (rt_create(111, kh_obj_get(rt_ctx, 110, KH_AS2)->size, 0))
      fail("rt-v2 queues: no room for a copy");
   rt_begin();
   rt_compute();
   rt_scene_of(110, 110, 1, rt_token(100));
   rt_order();
   rt_copy(110, 111, KOSM_AS2_CLONE);
   rt_write_size(110, RT_SIZES);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(1, KOSM_COMMIT_AS);
   rt_nothing(2, 0);
   rt_nothing(2, KOSM_COMMIT_AS);
   rt_nothing(2, 0);
   ctx_read(RT_CTX);
   WAIT("a commit without a turn, in front of one that waits", ld(&rt_ctx->hdr->completed[2]) >= 1);
   usleep(30000);
   if (rt_turns() || rt_encoded(1) || rt_encoded(2) || ld(&rt_ctx->hdr->completed[2]) != 1 ||
       ctx_dead(rt_ctx))
      fail("rt-v2 queues: a commit was encoded before its turn");
   rt_gate_open(1);
   rt_wait("three queues in ring order");
   if (rt_turns() != 3)
      fail("rt-v2 queues: a turn not given back");
   rt_hits(2, 110, 0, "a scene of two queues");
   rt_hits(0, 111, 0, "its clone");

   /* compacted by a queue that did not build it, the child too, and updated
    * by the third; traced on all, with no wait of the CPU but for sizes */
   const uint64_t *sizes = (const uint64_t *)(rt_ptr + RT_SIZES);
   rt_begin();
   rt_compute();
   rt_write_size(100, RT_SIZES + 8);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(1, KOSM_COMMIT_AS);
   rt_wait("a size");
   if (rt_create(101, sizes[1], 0) || rt_create(112, sizes[0], 0))
      fail("rt-v2 queues: no room for compacted ones");
   rt_begin();
   rt_compute();
   rt_copy(100, 101, KOSM_AS2_COMPACT);
   rt_copy(110, 112, KOSM_AS2_COMPACT);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(2, KOSM_COMMIT_AS);
   rt_then(2, 0);
   rt_begin();
   rt_compute();
   rt_scene_of(112, 112, 2, rt_token(101));
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, KOSM_COMMIT_AS);
   ctx_consumed(RT_CTX);
   rt_destroy(100);
   rt_then(0, 1);
   rt_hits(1, 112, 0, "compacted, updated and traced by three queues");
   rt_hits(2, 111, 0, "a clone after its child's destroy");
   for (uint32_t id = 110; id <= 112; id++)
      rt_destroy(id);
   rt_destroy(101);
   rt_empty_close("three queues' structures");
   puts("rt-v2 queues: encoded in ring order, and nobody else waits");
}

/* Commits on all queues, each of which wants the account the one before it in
 * the ring leaves; the CPU waits for none of them. */
static void
rt_queues_stream(uint32_t serial)
{
   enum { IDS = 60, ROUNDS = 6 };
   uint64_t s = serial;
   rt_open(serial);
   rt_tracer();
   rt_event_make();
   for (uint32_t round = 0; round < ROUNDS; round++) {
      uint32_t queue = below(&s, 3);
      const uint32_t what = round;
      rt_begin();
      rt_compute();
      rt_bottom_of(100, 0, what);
      rt_word(KOSM_OP_S_END_ENCODER, 0);
      rt_commit_as(queue, KOSM_COMMIT_AS);
      for (uint32_t i = 0; i < IDS; i++) {
         const uint32_t next = below(&s, 3);
         rt_then(queue, next);
         queue = next;
         rt_begin();
         rt_compute();
         if (i == 0)
            rt_scene_of(110, 0, 0, rt_token(100));
         else if (rt_create(110 + i, kh_obj_get(rt_ctx, 110, KH_AS2)->size, 0))
            fail("rt-v2 queues: no room for a clone");
         else if (i % 5 == 4)       /* the last one's update into a new one */
            rt_scene_of(110 + i, 110 + i - 1, 0, rt_token(100));
         else
            rt_copy(110 + i - 1, 110 + i, KOSM_AS2_CLONE);
         rt_word(KOSM_OP_S_END_ENCODER, 0);
         rt_commit_as(queue, KOSM_COMMIT_AS);
         if (below(&s, 3) == 0)     /* and some that take no turn */
            rt_nothing(below(&s, 3), 0);
      }
      ctx_consumed(RT_CTX);
      rt_destroy(100);
      rt_wait("a chain over three queues");
      for (uint32_t i = 0; i < IDS; i += 7)
         rt_hits(below(&s, 3), 110 + i, what, "a link of a chain");
      if (rt_kept(110 + IDS - 1) != 1)
         fail("rt-v2 queues: the last link's children");
      for (uint32_t i = 0; i < IDS; i++)
         rt_destroy(110 + i);
   }
   rt_empty_close("the chains' structures");
   printf("rt-v2 queues: %u chains of %u commits\n", ROUNDS, IDS + 1);
}

/* Commits waiting for their turn on every queue but the first, which stands
 * at a gate, when it ends by way. */
enum { RT_CLOSE, RT_BAD_RECORD, RT_BAD_STREAM, RT_HELD, RT_REOPEN, RT_WAYS };

static void
rt_queues_cancel(uint32_t serial, uint32_t way)
{
   static const char *const names[RT_WAYS] = {"a close", "a bad record", "a bad stream",
                                              "a close with builds in flight", "a reopen"};
   rt_open(serial);
   rt_event_make();
   if (way == RT_HELD || way == RT_REOPEN) {
      /* on the GPU, behind a signal the queue at the gate still has to give */
      rt_queue_event(KOSM_OP_QUEUE_WAIT, 1, 1);
      rt_begin();
      rt_compute();
      rt_bottom_of(100, 0, 0);
      rt_order();
      rt_scene_of(110, 0, 0, rt_token(100));
      rt_word(KOSM_OP_S_END_ENCODER, 0);
      rt_commit_as(1, KOSM_COMMIT_AS);
      ctx_consumed(RT_CTX);
      rt_destroy(100);
   }
   const uint64_t before = rt_turns();
   rt_begin();
   if (way == RT_BAD_STREAM)
      rt_word(0xff, 0);
   rt_gate(0, 1);
   rt_commit_as(0, KOSM_COMMIT_AS);
   if (way == RT_HELD || way == RT_REOPEN)
      rt_queue_event(KOSM_OP_QUEUE_SIGNAL, 0, 1);
   for (uint32_t i = 0; i < 24; i++) {
      rt_nothing(1 + i % 2, i % 3 ? KOSM_COMMIT_AS : 0);
      if (i == 20)
         rt_nothing(0, KOSM_COMMIT_AS);
   }
   ctx_read(RT_CTX);
   usleep(1000u * (serial % 4));       /* asleep by then, or not yet */
   if (rt_turns() != before)
      fail("rt-v2 queues: a commit was encoded before its turn");
   if (way == RT_BAD_RECORD) {
      const uint32_t bad = KOSM_HDR(0xff, 1, 0);
      rput(RT_CTX, &bad, sizeof(bad));
   } else if (way == RT_BAD_STREAM) {
      rt_gate_open(1);
   }
   if (way == RT_BAD_RECORD || way == RT_BAD_STREAM) {
      WAIT("a refusal", ctx_dead(rt_ctx));
      WAIT("commits given up on every queue", rt_all_done());
      if (rt_turns() != rt_ctx->as_seq)
         fail("rt-v2 queues: a turn not given back");
   }
   const uint64_t t0 = now_ns();
   if (way == RT_REOPEN) {
      hc[RT_CTX].dirty = false;        /* it stands at its gate: nobody waits for its ring */
      struct kh_ctx *c = ctx_open_at(RT_CTX, RT_GPA + (512ull << 20), serial + 1, 8u << 20);
      if (c->open_serial != serial + 1)
         fail("rt-v2 queues: not opened again");
      ctx_close_at(RT_CTX, serial + 1);
   } else {
      ctx_close_at(RT_CTX, serial);
   }
   if (now_ns() - t0 > 1000000000ull) {
      fprintf(stderr, "rt-v2 queues: %s took %.1f s\n", names[way], (now_ns() - t0) / 1e9);
      fail("rt-v2 queues: a close waited for a turn");
   }
}

static void
rt_v2_queues(void)
{
   enum { TIMES = 12 };
   open_queues = 3;
   rt_queues_order();
   rt_queues_stream(2);
   log_level = KOSM_HOST_LOG_ERROR;
   uint32_t serial = 10;
   for (uint32_t way = 0; way < RT_REOPEN; way++)
      for (uint32_t i = 0; i < TIMES; i++)
         rt_queues_cancel(serial++, way);
   rt_queues_cancel(serial, RT_REOPEN);
   open_queues = 2;
   if (!sentinel_ok())
      fail("rt-v2 queues: the sentinel is lost");
   printf("PASS rt-v2 queues: ended %u times with commits waiting for their turn\n", RT_REOPEN * TIMES + 1);
}

/* Bottom structure b has one triangle at y = 2 * what[b]; a scene has eight
 * instances at x = 10 * i, and hit[i] is the y they were built with, or -1. */
#define CH_BOTTOM 24u                  /* ids 100 to 123 */
#define CH_TOP    6u                   /* ids 130 to 135 */
#define CH_WHATS  16u
#define CH_FLAGS  (KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION)
#define CH_MADE   (1u << 20)           /* bottom structures in a run, at most */

struct churn {
   int what[CH_BOTTOM];                /* -1: there is none */
   uint32_t made[CH_BOTTOM];           /* which of all made it is */
   int hit[CH_TOP][8];
   uint32_t child[CH_TOP][8];          /* made, or 0 */
   bool scene[CH_TOP];
   uint32_t *bytes;                    /* by made */
   uint32_t count;
   uint64_t limits;
};

/* What the context may hold with every commit done: the bottom structures
 * there are, those destroyed that a scene took, once each, and the scenes. */
static uint64_t
churn_bytes(const struct churn *ch)
{
   uint32_t seen[CH_BOTTOM + CH_TOP * 8], n = 0;
   uint64_t bytes = 0;
   for (uint32_t k = 0; k < CH_BOTTOM + CH_TOP * 8; k++) {
      uint32_t m = 0;
      if (k < CH_BOTTOM)
         m = ch->what[k] >= 0 ? ch->made[k] : 0;
      else if (ch->scene[(k - CH_BOTTOM) / 8])
         m = ch->child[(k - CH_BOTTOM) / 8][(k - CH_BOTTOM) % 8];
      for (uint32_t i = 0; m && i < n; i++)
         m = seen[i] == m ? 0 : m;
      if (m) {
         seen[n++] = m;
         bytes += ch->bytes[m];
      }
   }
   for (uint32_t t = 0; t < CH_TOP; t++)
      if (ch->scene[t])
         bytes += kh_obj_get(rt_ctx, 130 + t, KH_AS2)->as_bytes;
   return bytes;
}

/* As a guest does it: once more when its commits are done, then without. */
static bool
churn_create(struct churn *ch, uint32_t b, uint64_t size)
{
   for (uint32_t i = 0; rt_create(100 + b, size, KOSM_AS2_GENERIC); i++) {
      if (rt_value(100 + b)->status != KOSM_ERR_LIMIT)
         fail("rt-v2 churn: a structure refused for something else than the budget");
      rt_destroy(100 + b);
      ch->limits++;
      if (i)
         return false;
      rt_wait("churn");
      ctx_consumed(RT_CTX);
   }
   if (++ch->count == CH_MADE)
      fail("rt-v2 churn: too long a run");
   ch->made[b] = ch->count;
   ch->bytes[ch->count] = (uint32_t)kh_obj_get(rt_ctx, 100 + b, KH_AS2)->as_bytes;
   return true;
}

static void
rt_v2_churn(uint64_t seed, double seconds)
{
   uint64_t s = seed * 0x2545f4914f6cdd1dull;
   rt_open(1);
   rt_tracer();
   rt_event_make();
   for (uint32_t w = 0; w < CH_WHATS; w++)
      rt_triangle_at(w);
   struct churn ch = {.bytes = calloc(CH_MADE, sizeof(uint32_t))};
   if (!ch.bytes)
      fail("out of memory");
   int *const what = ch.what;
   uint64_t token[CH_BOTTOM] = {0}, stale[8] = {0}, traced = 0, ops = 0, hits = 0, counted = 0, commits = 0;
   uint32_t rounds = 0;
   bool sized[CH_BOTTOM] = {false};
   bool small[CH_BOTTOM] = {false};    /* no room for a build, only for updates */
   for (uint32_t b = 0; b < CH_BOTTOM; b++)
      what[b] = -1;
   uint64_t bottom[3];
   struct kosm_as_geometry one;
   memcpy(&one, rt_ptr + RT_GEOMETRY, sizeof(one));
   rt_geometries(RT_GEOMETRY + (1u << 20), &one, 1, true);
   if (rt_query(KOSM_AS2_BOTTOM, CH_FLAGS, 1, RT_GEOMETRY + (1u << 20), bottom))
      fail("rt-v2 churn: no sizes");
   const uint64_t t0 = now_ns();
   for (; (now_ns() - t0) / 1e9 < seconds; rounds++) {
      /* A round: commits on either queue, each behind the one before by an
       * event, and destroys between them. The CPU waits at its end. */
      bool used[CH_BOTTOM] = {false}, touched[CH_TOP] = {false};
      uint32_t queue = below(&s, 2);
      for (uint32_t parts = 1 + below(&s, 4), part = 0; part < parts; part++, commits++) {
         if (part) {
            const uint32_t next = below(&s, 2);
            rt_then(queue, next);
            queue = next;
         }
         rt_begin();
         rt_compute();
         for (uint32_t n = 1 + below(&s, 6); n; n--, ops++) {
            const uint32_t b = below(&s, CH_BOTTOM), t = below(&s, CH_TOP), from = below(&s, CH_BOTTOM);
            switch (below(&s, 6)) {
            case 0:
            case 1:                    /* a new one, or the same built or updated again */
               if (what[b] < 0) {
                  /* up to 8 MiB more than it needs: the budget is to run out */
                  if (!churn_create(&ch, b, bottom[0] + below(&s, 8u << 20)))
                     continue;
                  what[b] = (int)below(&s, CH_WHATS);
                  rt_build(KOSM_AS2_BOTTOM, 100 + b, 0, CH_FLAGS, 1, RT_GEOMETRY + what[b] * 80);
                  token[b] = rt_token(100 + b);
                  small[b] = false;
               } else {
                  rt_build(KOSM_AS2_BOTTOM, 100 + b, small[b] || below(&s, 2) ? 100 + b : 0, CH_FLAGS, 1,
                           RT_GEOMETRY + what[b] * 80);
               }
               sized[b] = false;
               used[b] = true;
               break;
            case 2:                    /* a clone, or compacted once the size is known */
               if (what[from] < 0 || what[b] >= 0 || from == b)
                  continue;
               {
                  const bool compact = sized[from] && !used[from];
                  const uint64_t size = compact ? *(uint64_t *)(rt_ptr + RT_SIZES + from * 8)
                                                : kh_obj_get(rt_ctx, 100 + from, KH_AS2)->size;
                  if (!churn_create(&ch, b, size))
                     continue;
                  small[b] = compact || small[from];
                  rt_copy(100 + from, 100 + b, compact ? KOSM_AS2_COMPACT : KOSM_AS2_CLONE);
               }
               token[b] = rt_token(100 + b);
               what[b] = what[from];
               sized[b] = false;
               used[b] = used[from] = true;
               break;
            case 3:
               if (what[b] < 0)
                  continue;
               rt_write_size(100 + b, RT_SIZES + b * 8);
               sized[b] = used[b] = true;
               break;
            case 4:                    /* a scene, new or updated, of whatever there is */
               if (touched[t])
                  continue;
               for (uint32_t i = 0; i < 8; i++) {
                  const uint32_t c = below(&s, CH_BOTTOM), k = below(&s, 10);
                  const bool good = k < 7 && what[c] >= 0;
                  rt_instance(t * 8 + i, 10.0f * i,
                              good ? token[c] : k == 7 ? KOSM_AS_INACTIVE : stale[below(&s, 8)]);
                  ((struct kosm_as_instance *)(rt_ptr + RT_INSTANCES))[t * 8 + i].user_id = 1000 + i;
                  ch.hit[t][i] = good ? what[c] : -1;
                  ch.child[t][i] = good ? ch.made[c] : 0;
               }
               /* its storage first: small, but the budget may be full of the others */
               if (!ch.scene[t]) {
                  uint64_t sizes[3];
                  if (rt_query(KOSM_AS2_TOP, CH_FLAGS, 8, 0, sizes) ||
                      rt_create(130 + t, sizes[0], KOSM_AS2_TOP)) {
                     rt_destroy(130 + t);
                     ch.limits++;
                     continue;
                  }
               }
               rt_build(KOSM_AS2_TOP, 130 + t, ch.scene[t] && below(&s, 2) ? 130 + t : 0, CH_FLAGS, 8,
                        RT_INSTANCES + t * 8 * 72);
               ch.scene[t] = touched[t] = true;
               break;
            default: {                 /* a scene's clone over another, children too */
               const uint32_t o = below(&s, CH_TOP);
               if (!ch.scene[t] || !ch.scene[o] || o == t)
                  continue;
               rt_copy(130 + o, 130 + t, KOSM_AS2_CLONE);
               memcpy(ch.hit[t], ch.hit[o], sizeof(ch.hit[t]));
               memcpy(ch.child[t], ch.child[o], sizeof(ch.child[t]));
            }
            }
            rt_order();
         }
         rt_word(KOSM_OP_S_END_ENCODER, 0);
         rt_commit_as(queue, KOSM_COMMIT_AS);
         /* Children go when the scenes are encoded: the GPU may still be at it. The
          * records of these commits name used[] ones by id: those wait for them. */
         uint32_t gone = below(&s, 4);
         if (!gone)
            continue;                  /* the next is written with this one not yet encoded */
         ctx_consumed(RT_CTX);
         const bool wait = below(&s, 4) == 0;
         if (wait)
            rt_wait("churn");
         for (; gone; gone--) {
            const uint32_t b = below(&s, CH_BOTTOM);
            if (what[b] < 0 || (used[b] && !wait))
               continue;
            stale[below(&s, 8)] = token[b];
            rt_destroy(100 + b);
            what[b] = -1;
            sized[b] = false;
            used[b] = false;
         }
      }
      rt_wait("churn");
      ctx_consumed(RT_CTX);
      if (below(&s, 4) == 0) {
         rt_held_is(churn_bytes(&ch), "just what the scenes took, and what there is");
         counted++;
      }
      const uint32_t t = below(&s, CH_TOP);
      if (!ch.scene[t])
         continue;
      float at[8 * CH_WHATS][2];
      for (uint32_t i = 0; i < 8 * CH_WHATS; i++) {
         at[i][0] = 10.0f * (i / CH_WHATS);
         at[i][1] = 2.0f * (i % CH_WHATS);
      }
      const struct rt_hit *h = rt_trace(below(&s, 2), 130 + t, at, 8 * CH_WHATS);
      for (uint32_t i = 0; i < 8 * CH_WHATS; i++) {
         const bool is = ch.hit[t][i / CH_WHATS] == (int)(i % CH_WHATS);
         rt_expect(h, i, is, i / CH_WHATS, 0, 0, "churn");
         hits += is;
      }
      traced++;
      if (below(&s, 16) == 0) {
         rt_destroy(130 + t);
         ch.scene[t] = false;
      }
   }
   for (uint32_t b = 0; b < CH_BOTTOM; b++)
      if (what[b] >= 0)
         rt_destroy(100 + b);
   for (uint32_t t = 0; t < CH_TOP; t++)
      if (ch.scene[t])
         rt_destroy(130 + t);
   rt_empty_close("every structure released");
   free(ch.bytes);
   if (!sentinel_ok())
      fail("rt-v2 churn: the sentinel is lost");
   if (seconds >= 1 && (!ch.limits || !counted))
      fail("rt-v2 churn: the budget never ran out, or was never counted");
   printf("PASS rt-v2 churn: seed %llu, %u rounds, %llu commits, %llu records, %llu scenes traced, %llu hits, "
          "%u bottom structures, the budget full %llu times and counted %llu\n",
          (unsigned long long)seed, rounds, (unsigned long long)commits, (unsigned long long)ops,
          (unsigned long long)traced, (unsigned long long)hits, ch.count, (unsigned long long)ch.limits,
          (unsigned long long)counted);
}

/* Nothing of either version is offered, and every record of both refused. */
static void
rt_v2_off(void)
{
   if (H->dp->caps.features & KOSM_FEATURE_RAY_QUERY)
      fail("rt-v2 off: version 1 is offered");
   const uint8_t *line = (const uint8_t *)H->dp + KOSM_RT_CAPS_OFFSET;
   for (uint32_t i = 0; i < sizeof(struct kosm_rt_caps); i++)
      if (line[i] || (H->dp->caps.features2 & RT_FEATURES2))
         fail("rt-v2 off: something is offered");
   const uint8_t words[][2] = {{KOSM_OP_QUERY_AS_SIZES2, KOSM_WORDS(struct kosm_query_as_sizes2)},
                               {KOSM_OP_CREATE_AS2, KOSM_WORDS(struct kosm_create_as2)},
                               {KOSM_OP_S_BUILD_AS2, KOSM_WORDS(struct kosm_s_build_as2)},
                               {KOSM_OP_S_COPY_AS, KOSM_WORDS(struct kosm_s_copy_as)},
                               {KOSM_OP_S_WRITE_AS_SIZE, KOSM_WORDS(struct kosm_s_write_as_size)},
                               {KOSM_OP_QUERY_AS_SIZES, KOSM_WORDS(struct kosm_query_geometry_sizes)},
                               {KOSM_OP_CREATE_AS, KOSM_WORDS(struct kosm_create_as_storage)},
                               {KOSM_OP_S_BIND_AS, KOSM_WORDS(struct kosm_s_bind_as)},
                               {KOSM_OP_S_BUILD_AS, KOSM_WORDS(struct kosm_s_build_geometry)}};
   enum { WORDS = sizeof(words) / sizeof(words[0]) };
   for (uint32_t i = 0; i <= WORDS; i++) {
      rt_open(i + 1);
      const uint8_t op = i < WORDS ? words[i][0] : KOSM_OP_COMMIT;
      const uint32_t bytes = i < WORDS ? words[i][1] * 4u : 0;
      const uint32_t rec[16] = {KOSM_HDR(op, bytes / 4, 0)};
      if (op == KOSM_OP_QUERY_AS_SIZES2 || op == KOSM_OP_CREATE_AS2 || op == KOSM_OP_QUERY_AS_SIZES ||
          op == KOSM_OP_CREATE_AS) {
         rput(RT_CTX, rec, bytes);
      } else {
         rt_begin();
         if (op == KOSM_OP_S_BUILD_AS) /* between encoders */
            rt_put(rec, bytes);
         rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
         if (op != KOSM_OP_S_BUILD_AS)
            rt_put(rec, bytes);
         rt_word(KOSM_OP_S_END_ENCODER, 0);
         rt_commit_as(0, i < WORDS ? 0 : KOSM_COMMIT_AS);
      }
      if (rt_error_wait() != KOSM_ERR_OP || rt_ctx->hdr->error_op != op) {
         fprintf(stderr, "rt-v2 off: op 0x%x: error %u of op 0x%x\n", op, rt_ctx->hdr->error,
                 rt_ctx->hdr->error_op);
         fail("rt-v2 off: a record was taken");
      }
      if (atomic_load(&rt_ctx->as2) || rt_ctx->as_bytes)
         fail("rt-v2 off: the context has a part of it");
      ctx_close_at(RT_CTX, i + 1);
   }
   if (!sentinel_ok())
      fail("rt-v2 off: the sentinel is lost");
   puts("PASS rt-v2 off");
}

#include "kosm_host_rt_hostile_tests.h"

/* Each test in a process of its own, all at once: test NAME for each name. */
static void
children_run(const char *test, const char *const *names, uint32_t count)
{
   pid_t pid[16];
   const char *bad = NULL;
   if (count > sizeof(pid) / sizeof(pid[0]))
      fail("too many children");
   fflush(stdout);
   for (uint32_t i = 0; i < count; i++)
      if (!(pid[i] = fork())) {
         execl(self, self, test, names[i], (char *)NULL);
         _exit(127);
      }
   for (uint32_t i = 0; i < count; i++) {
      int st = 0;
      if (pid[i] < 0 || waitpid(pid[i], &st, 0) != pid[i] || !WIFEXITED(st) || WEXITSTATUS(st)) {
         fprintf(stderr, "%s %s failed\n", test, names[i]);
         bad = names[i];
      }
   }
   if (bad)
      fail(bad);
}

static int
test_rt_v2(int argc, char **argv)
{
   static const char *const names[] = {"gpu", "barrier", "refused", "budget", "off", "churn", "children", "queues",
                                       "first", "corrupt", "storm", "chaos"};
   enum { N = sizeof(names) / sizeof(names[0]) };
   rt_environment(true);
   if (!argc) {
      children_run("rt-v2", names, N);
      puts("PASS rt-v2");
      return 0;
   }
   setenv("GUESTHOUSE_KOSM_IMP_CACHE", "1", 1); /* barriers_watch */
   if (!strcmp(argv[0], "budget") || !strcmp(argv[0], "children") || !strcmp(argv[0], "churn") ||
       !strcmp(argv[0], "storm") || !strcmp(argv[0], "chaos"))
      setenv("GUESTHOUSE_KOSM_AS_BUDGET_MB", "1", 1); /* 64: the least there is */
   if (!strcmp(argv[0], "queues") || !strcmp(argv[0], "storm") || !strcmp(argv[0], "chaos"))
      setenv("GUESTHOUSE_KOSM_COALESCE", "4", 1);
   if (!strcmp(argv[0], "children")) /* it holds more than one commit on the GPU */
      setenv("GUESTHOUSE_KOSM_AHEAD", "128", 1);
   if (!strcmp(argv[0], "off"))
      setenv("KK_KOSM_RAY_QUERY", "0", 1);
   start_helper(strcmp(argv[0], "refused") && strcmp(argv[0], "budget") && strcmp(argv[0], "off") &&
                strcmp(argv[0], "chaos"));
   if (!strcmp(argv[0], "gpu"))
      rt_v2_gpu();
   else if (!strcmp(argv[0], "barrier"))
      rt_v2_barrier();
   else if (!strcmp(argv[0], "refused"))
      rt_v2_refused();
   else if (!strcmp(argv[0], "budget"))
      rt_v2_budget();
   else if (!strcmp(argv[0], "off"))
      rt_v2_off();
   else if (!strcmp(argv[0], "churn"))
      rt_v2_churn(argc > 1 ? strtoull(argv[1], NULL, 0) : 1, argc > 2 ? atof(argv[2]) : 3);
   else if (!strcmp(argv[0], "children"))
      rt_v2_children();
   else if (!strcmp(argv[0], "queues"))
      rt_v2_queues();
   else if (!strcmp(argv[0], "first"))
      rt_v2_first();
   else if (!strcmp(argv[0], "corrupt"))
      rt_v2_corrupt();
   else if (!strcmp(argv[0], "storm") || !strcmp(argv[0], "chaos"))
      rt_v2_storm(argc > 1 ? strtoull(argv[1], NULL, 0) : 1, argc > 2 ? atof(argv[2]) : 4,
                  !strcmp(argv[0], "chaos"));
   else
      fail("rt-v2 gpu|barrier|refused|budget|children|queues|off|churn|first|corrupt|storm|chaos");
   kosm_host_stop(H);
   return 0;
}
