/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * What a helper offers without being asked, what its two kill switches take
 * away, and guests older than what it offers. Part of kosm_host_fuzz.c. policy
 * runs each of
 *   rules    kh_rt_policy() and kh_mesh_policy() for GPUs this Mac has not
 *   default  no variable set: every bit, and RT v2 and a mesh draw on the GPU
 *   opt-in   KK_KOSM_RAY_QUERY=1: the same bits on every GPU that traces rays
 *   no-rt    KK_KOSM_RAY_QUERY=0: no bit, no kosm_rt_caps, every record of
 *            both versions refused, and mesh draws still there
 *   no-mesh  KK_KOSM_MESH=0: no bit, every mesh record refused, and RT v2
 *            still there
 *   old-rt   a guest that knows version 1 only beside one that uses version 2
 *   old      a guest that knows neither, on one queue
 *   old-off  the same with both switches at 0
 */

#define PO_PIXELS   (13u << 20)        /* offset in RT_DATA */

static bool
po_has(id dev, const char *property)
{
   return ((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName(property));
}

/* The bits there are to be with a setting of KK_KOSM_RAY_QUERY, by what Metal
 * says and not by the helper's own function. */
static bool
po_offers_rt(const char *setting)
{
   const id dev = H->device;
   const bool apple10 = ((BOOL (*)(id, SEL, long))objc_msgSend)(dev, sel_registerName("supportsFamily:"),
                                                              1010 /* MTLGPUFamilyApple10 */);
   if (setting)
      return !strcmp(setting, "1") && po_has(dev, "supportsRaytracing");
   return apple10 && po_has(dev, "supportsRaytracing");
}

static void
po_bits(bool rt, bool mesh)
{
   const uint32_t meshes = KOSM_FEATURE_MESH | KOSM_FEATURE_MESH_RANGE;
   const struct kosm_caps *caps = &H->dp->caps;
   if ((caps->features & meshes) != (mesh ? meshes : 0))
      fail("policy: the mesh bits");
   if (!(caps->features & KOSM_FEATURE_RAY_QUERY) != !rt)
      fail("policy: the ray query bit");
   if (rt) {
      test_rt_caps();                  /* features2 and kosm_rt_caps */
      return;
   }
   const uint8_t *line = (const uint8_t *)H->dp + KOSM_RT_CAPS_OFFSET;
   for (uint32_t i = 0; i < sizeof(struct kosm_rt_caps); i++)
      if (line[i])
         fail("policy: kosm_rt_caps without ray tracing");
   if ((caps->features2 & RT_FEATURES2) || H->rt.bytes || H->as2_empty)
      fail("policy: something of ray tracing is left");
}

static void
po_rules(void)
{
   static const struct {
      const char *setting;
      uint32_t family;
      bool supported, on;
   } rt[] = {
      {NULL, 9, true, false}, {NULL, 10, true, true}, {NULL, 11, true, true}, {NULL, 0, true, false},
      {"", 9, true, false}, {"", 10, true, true},
      {"1", 7, true, true}, {"1", 9, true, true}, {"1", 10, true, true},
      {"0", 9, true, false}, {"0", 10, true, false}, {"0", 11, true, false},
      {NULL, 10, false, false}, {"1", 10, false, false}, {"1", 9, false, false},
      {"yes", 9, true, false}, {"yes", 10, true, true}, {"00", 10, true, true},
   };
   for (uint32_t i = 0; i < sizeof(rt) / sizeof(rt[0]); i++)
      if (kh_rt_policy(rt[i].setting, rt[i].family, rt[i].supported) != rt[i].on) {
         fprintf(stderr, "policy: KK_KOSM_RAY_QUERY=%s, Apple%u, %s\n",
                 rt[i].setting ? rt[i].setting : "(unset)", rt[i].family,
                 rt[i].supported ? "traces rays" : "traces none");
         fail("policy rules");
      }
   if (!kh_mesh_policy(NULL) || !kh_mesh_policy("") || !kh_mesh_policy("1") || kh_mesh_policy("0"))
      fail("policy rules: mesh");
   puts("PASS policy rules");
}

static const char *const po_msl =
   "#include <metal_stdlib>\nusing namespace metal;\nstruct V { float4 p [[position]]; };\n"
   "V corner(uint i) { return V{float4(float(i & 1) * 4 - 1, float(i >> 1) * 4 - 1, 0, 1)}; }\n"
   "vertex V vs(uint i [[vertex_id]]) { return corner(i); }\n"
   "[[mesh]] void ms(mesh<V, void, 3, 1, topology::triangle> m, uint i [[thread_index_in_threadgroup]]) {\n"
   "   m.set_primitive_count(1); m.set_vertex(i, corner(i)); m.set_index(i, i); }\n"
   "fragment float4 fs() { return float4(1, 0, 1, 1); }\n"
   "kernel void cs(device uint *to [[buffer(0)]], uint3 i [[thread_position_in_grid]]) { to[i.x] ^= i.x; }\n";

static void
po_function(uint32_t id, const char *name)
{
   uint32_t rec[16] = {0};
   struct kosm_create_function *f = (void *)rec;
   const uint32_t n = (uint32_t)strlen(name) + 1, words = KOSM_WORDS(*f) + (n + 3) / 4;
   *f = (struct kosm_create_function){.hdr = KOSM_HDR(KOSM_OP_CREATE_FUNCTION, words, 0), .id = id,
                                      .library = 51, .name_bytes = n};
   memcpy(f + 1, name, n);
   rput(RT_CTX, rec, words * 4);
}

/* 50 a target, 52 the vertex function, 53 the mesh one, 54 the fragment one,
 * 55 a pipeline of 52, 57 one of a kernel, 58 a table. */
static void
po_objects(void)
{
   const struct kosm_create_texture t = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(t), 0), .id = 50, .serial = 1,
      .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8, .width = 64, .height = 64, .depth = 1,
      .layers = 1, .levels = 1, .samples = 1, .usage = 5, .memory = {KOSM_REGION_PRIVATE, 0}};
   rput(RT_CTX, &t, sizeof(t));
   pipe_submit_msl(RT_CTX, 5u << 20, 51, 52, "vs", po_msl);
   po_function(53, "ms");
   po_function(54, "fs");
   po_function(56, "cs");
   pipe_submit_render(RT_CTX, 55, 52, 54);
   pipe_submit_compute(RT_CTX, 57, 56);
   const struct kosm_create_argument_table tb = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(tb), 0), 58, 4};
   rput(RT_CTX, &tb, sizeof(tb));
}

static void
po_mesh_pipeline(uint32_t id)
{
   const struct kosm_create_mesh_pipeline p = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_MESH_PIPELINE, KOSM_WORDS(p), 0), .id = id, .mesh_fn = 53,
      .fragment_fn = 54, .raster_samples = 1, .rasterization = 1, .max_amplification = 1,
      .color_format = {KH_SHOW_BGRA8}};
   rput(RT_CTX, &p, sizeof(p));
}

static void
po_pass(void)
{
   const struct {
      struct kosm_s_render_begin b;
      struct kosm_attachment a;
      uint32_t clear[4];
   } r = {.b = {.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, KOSM_WORDS(r), 1), .width = 64, .height = 64,
                .layers = 1, .samples = 1},
          .a = {.texture = 50, .actions = KOSM_ATT_CLEAR | 2u << KOSM_ATT_LOAD_SHIFT | 1u << KOSM_ATT_STORE_SHIFT}};
   rt_put(&r, sizeof(r));
}

static void
po_draw(uint32_t op)
{
   if (op == KOSM_OP_S_DRAW) {
      const struct kosm_s_draw d = {KOSM_HDR(op, KOSM_WORDS(d), 3), 0, 3, 1, 0};
      rt_put(&d, sizeof(d));
   } else if (op == KOSM_OP_S_DRAW_MESH) {
      const struct kosm_s_draw_mesh d = {KOSM_HDR(op, KOSM_WORDS(d), 0), {1, 1, 1}, {0, 0, 0}, {3, 1, 1}};
      rt_put(&d, sizeof(d));
   } else {
      const struct kosm_s_draw_mesh_indirect d = {
         KOSM_HDR(op, KOSM_WORDS(d), 0), kosm_u64_make(rt_gpu + PO_PIXELS - 16), {0, 0, 0}, {3, 1, 1}};
      rt_put(&d, sizeof(d));
   }
}

/* The draw covers the target, and a copy of it and a kernel's words over that
 * copy show that it, the barriers and the dispatch ran. */
static void
po_picture(uint32_t pipeline, uint32_t op, const char *what)
{
   uint32_t *pixels = (uint32_t *)(rt_ptr + PO_PIXELS);
   const uint32_t one[3] = {1, 1, 1};
   memset(pixels, 0x55, 64 * 64 * 4);
   memcpy(rt_ptr + PO_PIXELS - 16, one, sizeof(one));
   rt_begin();
   po_pass();
   rt_word(KOSM_OP_S_RENDER_PIPELINE, pipeline);
   po_draw(op);
   /* all there is, as KosmicKrisp writes it: held for the next encoder */
   rt_barrier(KOSM_BARRIER_STAGES, MTL_STAGE_ALL, MTL_STAGE_ALL);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   const struct kosm_s_copy_buffer_texture c = {
      .hdr = KOSM_HDR(KOSM_OP_S_COPY_TEXTURE_BUFFER, KOSM_WORDS(c), 0), .buffer = {RT_DATA, PO_PIXELS},
      .texture = 50, .stride = 256, .image_2d_bytes = 0, .size = {64, 64, 1}};
   rt_put(&c, sizeof(c));
   rt_barrier(KOSM_BARRIER_ENCODER_STAGES, MTL_STAGE_BLIT, MTL_STAGE_DISPATCH);
   const struct kosm_s_table t = {KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(t), 0), 58};
   rt_put(&t, sizeof(t));
   const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 0), 58,
                                 kosm_u64_make(rt_gpu + PO_PIXELS)};
   rt_put(&a, sizeof(a));
   rt_word(KOSM_OP_S_COMPUTE_PIPELINE, 57);
   const struct kosm_s_dispatch d = {KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0), {64 * 64, 1, 1},
                                     {64, 1, 1}, 0};
   rt_put(&d, sizeof(d));
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, 0);
   rt_wait(what);
   for (uint32_t i = 0; i < 64 * 64; i++)
      if (pixels[i] != (0xffff00ffu ^ i)) {
         fprintf(stderr, "policy: %s: pixel %u is 0x%08x\n", what, i, pixels[i] ^ i);
         fail("policy: a picture is not what was drawn");
      }
}

static void
po_mesh_on_gpu(void)
{
   rt_open(20);
   po_objects();
   po_mesh_pipeline(60);
   po_picture(60, KOSM_OP_S_DRAW_MESH, "a mesh draw");
   po_picture(60, KOSM_OP_S_DRAW_MESH_INDIRECT, "an indirect mesh draw");
   if (rt_ctx->hdr->refusals)
      fail("policy: a mesh draw was left out");
   ctx_close_at(RT_CTX, 20);
}

/* Each mesh record in a context of its own, right but for the bit. */
static void
po_mesh_refused(void)
{
   static const char *const names[] = {"pipeline", "draw", "indirect draw", "range", "next"};
   for (uint32_t i = 0; i < 5; i++) {
      rt_open(i + 30);
      po_objects();
      if (!i) {
         po_mesh_pipeline(60);
      } else {
         memset(rt_ptr + PO_PIXELS - 16, 0, 16);
         rt_begin();
         if (i < 3) {
            po_pass();
            rt_word(KOSM_OP_S_RENDER_PIPELINE, 55);
            po_draw(i == 1 ? KOSM_OP_S_DRAW_MESH : KOSM_OP_S_DRAW_MESH_INDIRECT);
            rt_word(KOSM_OP_S_END_ENCODER, 0);
         } else if (i == 3) {
            const struct kosm_s_mesh_range r = {KOSM_HDR(KOSM_OP_S_MESH_RANGE, KOSM_WORDS(r), 0),
                                                kosm_u64_make(rt_gpu + PO_PIXELS - 16)};
            rt_put(&r, sizeof(r));
            rt_word(KOSM_OP_S_MESH_NEXT, 0);
         } else {
            rt_word(KOSM_OP_S_MESH_NEXT, 0);
         }
         rt_commit_as(0, 0);
      }
      const uint32_t err = rt_error_wait();
      const uint32_t ops[] = {KOSM_OP_CREATE_MESH_PIPELINE, KOSM_OP_S_DRAW_MESH, KOSM_OP_S_DRAW_MESH_INDIRECT,
                              KOSM_OP_S_MESH_RANGE, KOSM_OP_S_MESH_NEXT};
      if (err != KOSM_ERR_OP || rt_ctx->hdr->error_op != ops[i] || kh_obj_get(rt_ctx, 60, KH_RENDER_PIPELINE)) {
         fprintf(stderr, "policy: mesh %s: error %u of op 0x%x\n", names[i], err, rt_ctx->hdr->error_op);
         fail("policy: a mesh record was not refused as it should be");
      }
      ctx_close_at(RT_CTX, i + 30);
   }
}

/* Version 1 as its guests write it: a triangle, a scene of it bound by id. */
static const char *const po_v1_msl =
   "#include <metal_stdlib>\n#include <metal_raytracing>\n"
   "using namespace metal; using namespace metal::raytracing;\n"
   "kernel void trace(instance_acceleration_structure as [[buffer(0)]], device uint *out [[buffer(1)]],\n"
   "                  uint3 i [[thread_position_in_grid]]) {\n"
   "  intersection_params p;\n"
   "  intersection_query<triangle_data, instancing> q(ray(float3(0.25 + 4 * i.x, 0.25, 1), float3(0, 0, -1), 0, 9), as, 0xff, p);\n"
   "  while (q.next()) q.commit_triangle_intersection();\n"
   "  out[i.x] = q.get_committed_intersection_type() == intersection_type::none ? 7 : 100 + q.get_committed_instance_id();\n"
   "}\n";

static uint64_t
po_v1_storage(uint32_t id, uint32_t shape, uint32_t count)
{
   const struct kosm_query_geometry_sizes q = {
      KOSM_HDR(KOSM_OP_QUERY_AS_SIZES, KOSM_WORDS(q), shape), 900, ++rt_serial, count};
   rput(RT_CTX, &q, sizeof(q));
   const struct kosm_value_slot *v = rt_value(900);
   if (v->serial != q.serial || v->status || !v->value)
      fail("policy: no sizes of version 1");
   const struct kosm_create_as_storage r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS, KOSM_WORDS(r), 0), .id = id, .serial = ++rt_serial,
      .bytes = (uint32_t)v->value, .token_slot = RT_TOKEN(id)};
   rput(RT_CTX, &r, sizeof(r));
   v = rt_value(RT_TOKEN(id));
   if (v->serial != r.serial || v->status || !v->value)
      fail("policy: no structure of version 1");
   return v->value;
}

static void
po_v1_build(uint32_t id, uint32_t shape, uint32_t count, uint32_t input)
{
   const struct kosm_s_build_geometry b = {
      .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS, KOSM_WORDS(b), shape), .id = id, .count = count, .opaque = 1,
      .input = kosm_u64_make(rt_gpu + input), .scratch = kosm_u64_make(rt_gpu + RT_SCRATCH)};
   rt_put(&b, sizeof(b));
}

static void
po_v1_scene(uint32_t round)
{
   pipe_submit_msl(RT_CTX, 6u << 20, 71, 72, "trace", po_v1_msl);
   pipe_submit_compute(RT_CTX, 73, 72);
   const uint64_t token = po_v1_storage(80, KOSM_AS_TRIANGLES, 1);
   po_v1_storage(81, KOSM_AS_INSTANCES, 3);
   static const float corners[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
   memcpy(rt_ptr + RT_VERTICES, corners, sizeof(corners));
   for (uint32_t i = 0; i < 3; i++) {
      rt_instance(i, 4.0f * i, i == 1 ? KOSM_AS_INACTIVE : token);
      ((struct kosm_as_instance *)(rt_ptr + RT_INSTANCES))[i].mask = 0xff;
   }
   uint32_t *out = (uint32_t *)(rt_ptr + RT_HITS);
   for (uint32_t k = 0; k < round; k++) {
      memset(out, 0, 64);
      rt_begin();
      po_v1_build(80, KOSM_AS_TRIANGLES, 1, RT_VERTICES);
      po_v1_build(81, KOSM_AS_INSTANCES, 3, RT_INSTANCES);
      rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
      rt_barrier(KOSM_BARRIER_QUEUE_STAGES, MTL_STAGE_ALL, MTL_STAGE_DISPATCH);
      const struct kosm_s_table t = {KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(t), 0), 58};
      const struct kosm_s_bind_as b = {KOSM_HDR(KOSM_OP_S_BIND_AS, KOSM_WORDS(b), 0), 58, 81};
      const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 1), 58, kosm_u64_make(rt_gpu + RT_HITS)};
      const struct kosm_s_dispatch d = {KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0), {4, 1, 1}, {4, 1, 1}, 0};
      rt_put(&t, sizeof(t));
      rt_put(&b, sizeof(b));
      rt_put(&a, sizeof(a));
      rt_word(KOSM_OP_S_COMPUTE_PIPELINE, 73);
      rt_put(&d, sizeof(d));
      rt_word(KOSM_OP_S_END_ENCODER, 0);
      rt_commit_as(0, 0);              /* no KOSM_COMMIT_AS: it never heard of it */
      rt_wait("a scene of version 1");
      if (out[0] != 100 || out[1] != 7 || out[2] != 102 || out[3] != 7) {
         fprintf(stderr, "policy: rays of version 1 gave %u %u %u %u\n", out[0], out[1], out[2], out[3]);
         fail("policy: version 1 traced something else");
      }
   }
   rt_destroy(80);
   rt_destroy(81);
}

static void
po_old_rt(void)
{
   /* beside a context that uses version 2, before and after */
   const struct kosm_create_as2 v2 = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2, KOSM_WORDS(v2), 0), .id = 7, .serial = 1, .token_slot = 8,
      .size = kosm_u64_make(4096), .type = KOSM_AS2_BOTTOM};
   rput(SENT, &v2, sizeof(v2));
   ctx_read(SENT);
   rt_open(40);
   po_objects();
   po_v1_scene(8);
   po_picture(55, KOSM_OP_S_DRAW, "a draw after version 1");
   if (atomic_load(&rt_ctx->as2) || !atomic_load(&H->ctx[SENT]->as2))
      fail("policy: a guest of version 1 has something of version 2");
   if (rt_ctx->hdr->refusals)
      fail("policy: something of version 1 was left out");
   ctx_close_at(RT_CTX, 40);
   open_queues = 2;
   rt_v2_gpu();
}

/* One queue, the features of before mesh and ray tracing, and every barrier
 * over MTL_STAGE_ALL. */
static void
po_old(void)
{
   rt_open(1);
   if (rt_ctx->queues != 1)
      fail("policy: more than one queue");
   po_objects();
   for (uint32_t i = 0; i < 8; i++)
      po_picture(55, KOSM_OP_S_DRAW, "a draw of an old guest");
   if (atomic_load(&rt_ctx->as2) || rt_ctx->as_bytes || rt_ctx->hdr->refusals)
      fail("policy: an old guest has something it never asked for");
   ctx_close_at(RT_CTX, 1);
}

static int
test_policy(int argc, char **argv)
{
   static const char *const names[] = {"rules", "default", "opt-in", "no-rt", "no-mesh", "old-rt", "old", "old-off"};
   enum { N = sizeof(names) / sizeof(names[0]) };
   if (!argc) {
      children_run("policy", names, N);
      puts("PASS policy");
      return 0;
   }
   const char *what = argv[0];
   if (!strcmp(what, "rules")) {
      po_rules();
      return 0;
   }
   const bool rt_off = !strcmp(what, "no-rt") || !strcmp(what, "old-off");
   const bool mesh = strcmp(what, "no-mesh") && strcmp(what, "old-off");
   const char *setting = rt_off ? "0" : !strcmp(what, "opt-in") ? "1" : NULL;
   unsetenv("KK_KOSM_RAY_QUERY");
   unsetenv("KK_KOSM_MESH");
   if (setting)
      setenv("KK_KOSM_RAY_QUERY", setting, 1);
   if (!mesh)
      setenv("KK_KOSM_MESH", "0", 1);
   if (!strncmp(what, "old", 3))
      open_queues = 1;
   setenv("GUESTHOUSE_KOSM_IMP_CACHE", "1", 1);
   const uint64_t t0 = now_ns();
   start_helper(true);
   const double ms = (double)(now_ns() - t0) / 1e6;
   const bool rt = po_offers_rt(setting);
   po_bits(rt, mesh);
   if (!strcmp(what, "default") || !strcmp(what, "opt-in")) {
      if (rt)
         rt_v2_gpu();
      po_mesh_on_gpu();
   } else if (!strcmp(what, "no-rt")) {
      rt_v2_off();
      po_mesh_on_gpu();
   } else if (!strcmp(what, "no-mesh")) {
      po_mesh_refused();
      if (rt)
         rt_v2_gpu();
   } else if (!strcmp(what, "old-rt")) {
      if (rt)
         po_old_rt();
   } else if (!strncmp(what, "old", 3)) {
      po_old();
   } else {
      fail("policy rules|default|opt-in|no-rt|no-mesh|old-rt|old|old-off");
   }
   if (!sentinel_ok())
      fail("policy: the sentinel is lost");
   const uint32_t family = H->dp->caps.apple_family;
   kosm_host_stop(H);
   printf("PASS policy %s: Apple%u, ray tracing %s, mesh %s, started in %.0f ms\n", what,
          family, rt ? "on" : "off", mesh ? "on" : "off", ms);
   return 0;
}
