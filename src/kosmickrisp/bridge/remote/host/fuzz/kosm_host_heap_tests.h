/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Buffers and textures placed in a heap: every option of a buffer, and textures of
 * every type, kind of format and sample count at several places. Metal ends the
 * process at some of them. So it is asked first, here, where the end is caught,
 * and what it does not take goes through the helper, which must refuse it. Part of
 * kosm_host_fuzz.c, after kosm_host_multi_tests.h.
 */

#define HT_HEAP   100u
#define HT_BUFFER 110u

static uint32_t ht_serial = 30000;

static sigjmp_buf ht_no;

static void
ht_abort(int sig)
{
   (void)sig;
   siglongjmp(ht_no, 1);
}

/* Whether Metal comes back from it, with an object or without. */
static bool
ht_returns(void *device, void *heap, const struct kosm_create_texture *t, const struct kosm_create_buffer *b)
{
   volatile bool back = false;
   fflush(stderr);
   const int err = dup(2), null = open("/dev/null", O_WRONLY);
   dup2(null, 2); /* a line of Metal's for each no */
   void (*was)(int) = signal(SIGABRT, ht_abort);
   if (!sigsetjmp(ht_no, 1)) {
      void *o = t ? kh_x_texture_heap(heap, t->memory.offset, t)
                  : kh_x_new_buffer(device, heap, kosm_u64_get(b->offset), kosm_u64_get(b->size), b->options);
      if (o)
         mtl_release(o);
      back = true;
   }
   signal(SIGABRT, was);
   dup2(err, 2);
   close(err);
   close(null);
   return back;
}

static struct kh_ctx *
ht_open(uint32_t storage)
{
   struct kh_ctx *c = ctx_open_at(MD_CTX, MD_GPA, ++ht_serial, MD_BYTES);
   const struct kosm_create_heap h = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(h), 0), .id = HT_HEAP,
      .size = kosm_u64_make(4u << 20), .storage_mode = (uint8_t)storage};
   rput(MD_CTX, &h, sizeof(h));
   ctx_consumed(MD_CTX);
   return c;
}

/* The helper does not hand it to Metal: it would be gone. */
static bool
ht_refused(struct kh_ctx **c, uint32_t storage, const void *rec, uint32_t bytes)
{
   rput(MD_CTX, rec, bytes);
   ctx_consumed(MD_CTX);
   if (!ctx_dead(*c))
      return false;
   ctx_close_at(MD_CTX, ht_serial);
   *c = ht_open(storage);
   return true;
}

/* One texture: Metal first, then the helper. */
static void
ht_ask(void *dev, void *heap, struct kh_ctx **c, uint32_t storage, struct kosm_create_texture *t, uint32_t count[3])
{
   static uint32_t id = 200;
   t->id = t->serial = id = id == 900 ? 200 : id + 1;
   count[0]++;
   const bool returns = ht_returns(dev, heap, t, NULL);
   count[1] += !returns;
   const uint32_t gone[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), t->id};
   if (ht_refused(c, storage, t, sizeof(*t)))
      count[2] += returns;
   else
      rput(MD_CTX, gone, sizeof(gone));
}

static void
ht_everything(void)
{
   /* one of each class of kh_format, the rest are like these */
   static const uint16_t formats[] = {10, 25, 53, 55, 70, 80, 90, 103, 115, 125, 130, 150, 152, 170, 180, 204,
                                      240, 250, 252, 253, 255, 260};
   static const uint32_t offsets[] = {0, 16, 256, 4096, 65536, (4u << 20) - 256};
   void *pool = kh_x_pool_push();
   void *dev = mtl_device_create();
   /* of a texel buffer, which alone may be wider than a texture: up to the most the
    * helper takes. In small formats they fit into the heap up to four millions. */
   static const uint32_t widths[] = {4096, 16383, 16384, 16385, 65536, 1u << 20, 4u << 20, 128u << 20, 256u << 20};
   uint32_t count[3] = {0};
   for (uint32_t storage = 0; storage <= 2; storage += 2) {
      void *heap = kh_x_new_heap(dev, 4u << 20, (uint8_t)storage, false);
      struct kh_ctx *c = ht_open(storage);
      for (uint32_t type = 0; type <= MTL_TEXTURE_TYPE_TEXTURE_BUFFER; type++)
         for (uint32_t f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
            for (uint32_t way = 0; way < 2 * 3 * 6; way++) {
               const bool flat = type <= 1 || type == MTL_TEXTURE_TYPE_TEXTURE_BUFFER;
               const uint32_t side = way / 6 % 3 == 2 ? 2048 : 64; /* 64 MiB of 16 bytes a texel */
               struct kosm_create_texture t = {
                  .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(t), 0), .type = (uint8_t)type,
                  .pixel_format = formats[f], .width = side, .height = flat ? 1 : side, .depth = 1, .layers = 1,
                  .levels = way / 6 % 3 == 1 ? 3 : 1, .samples = way / 18 ? 4 : 1, .usage = 5,
                  .memory = {HT_HEAP, offsets[way % 6]}, .flags = KOSM_TEXTURE_HEAP};
               if (!kh_format(t.pixel_format))
                  continue;
               ht_ask(dev, heap, &c, storage, &t, count);
            }
      uint32_t wide[3] = {0};
      for (uint32_t f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
         for (uint32_t way = 0; kh_format(formats[f]) && way < 9 * 2; way++) {
            struct kosm_create_texture t = {
               .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(t), 0), .type = MTL_TEXTURE_TYPE_TEXTURE_BUFFER,
               .pixel_format = formats[f], .width = widths[way / 2], .height = 1, .depth = 1, .layers = 1, .levels = 1,
               .samples = 1, .usage = 1, .memory = {HT_HEAP, way % 2 * 65536}, .flags = KOSM_TEXTURE_HEAP};
            ht_ask(dev, heap, &c, storage, &t, wide);
         }
      printf("heaps: storage mode %u: %u texel buffers of up to 256M elements asked, %u end the process, %u refused that Metal comes back from\n",
             storage, wide[0], wide[1], wide[2]);
      for (uint32_t way = 0; way < 8 * 6; way++) {
         const struct kosm_create_buffer b = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(b), 0), .id = 901 + way, .serial = 1, .heap_id = HT_HEAP,
            .offset = kosm_u64_make(offsets[way / 8]), .size = kosm_u64_make(256), .options = way % 8 >> 2 << 8 | (way % 8 & 2) << 4 | (way % 8 & 1)};
         count[0]++;
         count[1] += !ht_returns(dev, heap, NULL, &b);
         ht_refused(&c, storage, &b, sizeof(b));
      }
      ctx_close_at(MD_CTX, ht_serial);
      mtl_release(heap);
   }
   mtl_release(dev);
   kh_x_pool_drain(&pool);
   printf("heaps: %u asked, %u end the process, none got through; %u refused that Metal comes back from\n", count[0], count[1], count[2]);
   if (count[1] < 100)
      fail("heaps: hardly anything ended it, so little was tested");
}

/* A linear texture over a buffer that has only addresses is refused. */
static void
ht_sparse(void)
{
   if (!(H->dp->caps.features & KOSM_FEATURE_SPARSE_BUFFER_BIND)) {
      puts("heaps: sparse buffers are off, a texture over one not tried");
      return;
   }
   struct kh_ctx *c = ctx_open_at(MD_CTX, MD_GPA, ++ht_serial, MD_BYTES);
   const struct kosm_create_heap h = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(h), 0), .id = HT_HEAP, .size = kosm_u64_make(4u << 20),
      .storage_mode = 2, .kind = KOSM_HEAP_SPARSE_BACKING};
   const struct kosm_create_buffer b = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(b), KOSM_BUFFER_SPARSE), .id = HT_BUFFER, .serial = 1,
      .heap_id = HT_HEAP, .size = kosm_u64_make(1u << 20), .options = 0x20};
   const struct kosm_create_texture t = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(t), 0), .id = HT_BUFFER + 1, .serial = 1,
      .type = MTL_TEXTURE_TYPE_2D, .pixel_format = 70, .width = 64, .height = 64, .depth = 1, .layers = 1, .levels = 1,
      .samples = 1, .usage = 1, .memory = {KOSM_REF_BUFFER_BIT | HT_BUFFER, 0}, .flags = KOSM_TEXTURE_LINEAR,
      .linear_stride = 256};
   rput(MD_CTX, &h, sizeof(h));
   rput(MD_CTX, &b, sizeof(b));
   ctx_consumed(MD_CTX);
   if (ctx_dead(c))
      fail("heaps: no sparse buffer");
   rput(MD_CTX, &t, sizeof(t));
   ctx_consumed(MD_CTX);
   if (!ctx_dead(c))
      fail("heaps: a linear texture over a sparse buffer");
   ctx_close_at(MD_CTX, ht_serial);
}

static int
test_heaps(void)
{
   static const uint32_t options[] = {0, 1, 0x20, 0x21, 0x100, 0x101, 0x120, 0x121};
   setenv("GUESTHOUSE_KOSM_SPARSE_BUFFER_TEST", "1", 1); /* off in the app */
   start_helper(true);
   struct kh_ctx *c = ctx_open_at(MD_CTX, MD_GPA, ++ht_serial, MD_BYTES);
   for (uint32_t storage = 0; storage <= 2; storage += 2) { /* shared and private */
      const struct kosm_create_heap h = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(h), 0), .id = HT_HEAP + storage,
         .size = kosm_u64_make(1u << 20), .storage_mode = (uint8_t)storage};
      rput(MD_CTX, &h, sizeof(h));
      for (uint32_t i = 0; i < 8; i++) {
         const uint32_t id = HT_BUFFER + storage * 8 + i;
         const struct kosm_create_buffer b = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(b), 0), .id = id, .serial = id,
            .heap_id = HT_HEAP + storage, .offset = kosm_u64_make(i * 65536), .size = kosm_u64_make(65536),
            .options = options[i]};
         rput(MD_CTX, &b, sizeof(b));
         ctx_consumed(MD_CTX);
         const struct kh_obj *o = ctx_dead(c) ? NULL : kh_obj_get(c, id, KH_BUFFER);
         if (!o || !o->mtl) {
            fprintf(stderr, "heaps: storage mode %u, options %#x\n", storage, options[i]);
            fail("heaps: no buffer in a heap");
         }
      }
   }
   ctx_close_at(MD_CTX, ht_serial);
   ht_everything();
   ht_sparse();
   if (!sentinel_ok())
      fail("sentinel lost after the heaps test");
   kosm_host_stop(H);
   puts("PASS heaps");
   return 0;
}
