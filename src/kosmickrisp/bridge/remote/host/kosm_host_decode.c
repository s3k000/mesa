/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host: records -> this tree's bridge/ *.m calls (PROTOCOL.md
 * sections 2, 3, 6, 8, 12). The ring thread decodes context ring records
 * (objects, lifetime, queue work) here; each queue's encode thread decodes
 * the streams a COMMIT names.
 *
 * Every record is copied out of guest memory once (the caller for ring
 * records, kh_stream_next() for stream records) and only the copy is
 * checked and used. Checks: op and length; ids in range, present and of the
 * right kind; refs inside a known region of the context; counts against the
 * record's length; enums and sizes against what Metal takes; zero rule for
 * pads and undefined arg bits (1.2). Any failure refuses the context.
 */
#include "kosm_host_priv.h"
#include "kosm_host_pipeline.h"
#include "kosm_host_surface.h"

#include <mach/mach_time.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "kk_image_layout.h"
#include "mtl_argument_table.h"
#include "mtl_bridge.h"
#include "mtl_buffer.h"
#include "mtl_command_buffer.h"
#include "mtl_command_queue.h"
#include "mtl_compiler.h"
#include "mtl_device.h"
#include "mtl_encoder.h"
#include "mtl_render_state.h"
#include "mtl_residency_set.h"
#include "mtl_sampler.h"
#include "mtl_sync.h"
#include "mtl_texture.h"

#define MAX_TEX_DIM   16384u
#define MAX_TEX_DEPTH 2048u
#define MAX_LAYERS    2048u
#define MAX_BLOB      (256u << 20)
/* texel buffers: Vulkan's maxTexelBufferElements in
 * kk_physical_device.c, and the offset alignment it tells */
#define KH_MAX_TEXEL_BUFFER   (16384u * 16384u)
#define KH_TEXEL_BUFFER_ALIGN 16u
#define KH_USAGE_ATOMIC       0x20u /* MTLTextureUsageShaderAtomic */

/* ------------------------------------------------------------------------
 * Tables
 * ------------------------------------------------------------------------ */

struct kh_obj *
kh_obj_get(struct kh_ctx *c, uint32_t id, uint32_t kind)
{
   if (id == 0 || id > KOSM_ID_MAX)
      return NULL;
   _Atomic(struct kh_obj *) *page = c->pages[id >> KH_PAGE_BITS];
   if (!page)
      return NULL;
   struct kh_obj *o =
      atomic_load_explicit(&page[id & ((1u << KH_PAGE_BITS) - 1)],
                           memory_order_acquire);
   if (!o || (kind != KH_NONE && o->kind != kind))
      return NULL;
   return o;
}

/* ring thread only */
static bool
obj_put(struct kh_ctx *c, uint32_t id, struct kh_obj *o)
{
   uint32_t p = id >> KH_PAGE_BITS;
   if (!c->pages[p]) {
      c->pages[p] = calloc(1u << KH_PAGE_BITS, sizeof(*c->pages[p]));
      if (!c->pages[p])
         return false;
   }
   atomic_store_explicit(&c->pages[p][id & ((1u << KH_PAGE_BITS) - 1)], o,
                         memory_order_release);
   return true;
}

struct kh_region *
kh_region_get(struct kh_ctx *c, uint32_t id)
{
   if (id == 0 || id >= c->regions_count)
      return NULL;
   return atomic_load_explicit(&c->regions[id], memory_order_acquire);
}

/* A ref of size bytes inside a GUEST/WINDOW region: the region, or NULL. */
static struct kh_region *
ref_check(struct kh_ctx *c, struct kosm_ref ref, uint64_t size)
{
   struct kh_region *r = kh_region_get(c, ref.region);
   if (!r || !r->buffer)
      return NULL;
   if ((uint64_t)ref.offset > r->size || size > r->size - ref.offset)
      return NULL;
   return r;
}

/* Protocol 1.4: a ref naming either a GUEST/WINDOW region or (when
 * KOSM_REF_BUFFER_BIT is set) a live KH_BUFFER object. */
static bool
buf_ref_check_pages(struct kh_ctx *c, struct kosm_ref ref, uint64_t size,
                    void **buf_out, _Atomic uint8_t **pages)
{
   if (pages)
      *pages = NULL;
   if ((ref.region & KOSM_REF_BUFFER_BIT) && ref.region != KOSM_REGION_PRIVATE) {
      struct kh_obj *b = kh_obj_get(c, ref.region & ~KOSM_REF_BUFFER_BIT, KH_BUFFER);
      if (!b || !b->mtl || (uint64_t)ref.offset > b->size || size > b->size - ref.offset)
         return false;
      *buf_out = b->mtl;
      if (pages)
         *pages = b->sparse_pages;
      return true;
   }
   struct kh_region *r = ref_check(c, ref, size);
   if (!r)
      return false;
   *buf_out = r->buffer;
   return true;
}

static bool
buf_ref_check(struct kh_ctx *c, struct kosm_ref ref, uint64_t size, void **buf_out)
{
   return buf_ref_check_pages(c, ref, size, buf_out, NULL);
}

/* Both offsets and the whole length have already been checked. Split
 * only when a source or destination changes its residency. A dense
 * endpoint imposes no extra boundary. */
static bool
resident_run(const _Atomic uint8_t *pages, uint64_t offset, uint32_t *length)
{
   if (!pages)
      return true;

   uint64_t page = offset / KOSM_SPARSE_PAGE;
   bool mapped = atomic_load_explicit(&pages[page], memory_order_relaxed);
   uint64_t run = KOSM_SPARSE_PAGE - offset % KOSM_SPARSE_PAGE;
   for (++page; run < *length; ++page, run += KOSM_SPARSE_PAGE) {
      if (atomic_load_explicit(&pages[page], memory_order_relaxed) != mapped) {
         *length = (uint32_t)run;
         break;
      }
   }
   return mapped;
}

static bool
buf_range_add(struct kh_ctx *c, struct kh_obj *o)
{
   pthread_mutex_lock(&c->buf_lock);
   if (c->buf_count == c->buf_cap) {
      uint32_t cap = c->buf_cap ? c->buf_cap * 2 : 64;
      struct kh_buf_range *m = realloc(c->bufs, cap * sizeof(*m));
      if (!m) {
         pthread_mutex_unlock(&c->buf_lock);
         return false;
      }
      c->bufs = m;
      c->buf_cap = cap;
   }
   c->bufs[c->buf_count++] = (struct kh_buf_range){o->gpu, o->size, o};
   pthread_mutex_unlock(&c->buf_lock);
   return true;
}

static void
buf_range_remove(struct kh_ctx *c, struct kh_obj *o)
{
   pthread_mutex_lock(&c->buf_lock);
   for (uint32_t i = 0; i < c->buf_count; i++) {
      if (c->bufs[i].obj == o) {
         c->bufs[i] = c->bufs[--c->buf_count];
         break;
      }
   }
   pthread_mutex_unlock(&c->buf_lock);
}

static bool
zero(const void *p, size_t n)
{
   const uint8_t *b = p;
   for (size_t i = 0; i < n; i++)
      if (b[i])
         return false;
   return true;
}

static bool
samples_ok(uint32_t s)
{
   return s == 1 || s == 2 || s == 4 || s == 8;
}

/* What Metal takes, checked before anything reaches it (resolve
 * case restarted the Mac's GPU). */

/* sample counts the device page offers (kh_x_fill_caps) */
static bool
samples_offered(struct kh_ctx *c, uint32_t s)
{
   return s == 1 ||
          (samples_ok(s) && ((c->host->dp->caps.sample_counts >> s) & 1));
}

/* Metal asserts (the helper would abort) on atomic usage with any other
 * format: R32Uint, R32Sint, and RG32Uint for 64-bit atomics */
static bool
atomic_format(uint32_t mtl_format)
{
   return mtl_format == 53 || mtl_format == 54 || mtl_format == 103;
}

static bool
ms_type(uint32_t type)
{
   return type == MTL_TEXTURE_TYPE_2D_MULTISAMPLE ||
          type == MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE;
}

/* 1D, 2D and cube sides: 32768 from Apple10 on (the M5), else 16384 */
static uint32_t
max_dim(struct kh_ctx *c)
{
   return c->host->dp->caps.apple_family >= 10 ? 32768u : MAX_TEX_DIM;
}

static uint32_t
minify(uint32_t v, uint32_t level)
{
   v = level < 32 ? v >> level : 0;
   return v ? v : 1;
}

/* Block-compressed formats: the bytes of a block, 0 for others, and with
 * block_size its width and height. BC: 4x4 blocks of 8 (BC1, BC4) or 16
 * bytes; ETC2 and EAC (protocol 1.9, KOSM_FEATURE_ETC2): 4x4 blocks of 8
 * (RGB8, RGB8A1, R11) or 16 (RGBA8, RG11); ASTC (1.9, KOSM_FEATURE_ASTC):
 * 16 bytes, 4x4 to 12x12, in three runs of fifteen values (sRGB, LDR,
 * HDR), the sixth of each unused. */
static uint32_t
block_size(uint32_t mtl_format, uint32_t *bw, uint32_t *bh)
{
   static const uint8_t astc[15][2] = {
      {4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {0, 0}, {8, 5}, {8, 6},
      {8, 8}, {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12},
   };
   *bw = *bh = 1;
   const struct kh_format *f = kh_format(mtl_format);
   if (!f || f->bytes || f->cls != KH_FMT_FLOAT)
      return 0;
   if (mtl_format >= 130 && mtl_format <= 153) {
      *bw = *bh = 4;
      return mtl_format <= 131 || mtl_format == 140 || mtl_format == 141 ? 8 : 16;
   }
   if (mtl_format >= 170 && mtl_format <= 183) {
      *bw = *bh = 4;
      return mtl_format <= 172 || mtl_format >= 180 ? 8 : 16;
   }
   for (uint32_t first = 186; first <= 222; first += 18) {
      if (mtl_format >= first && mtl_format < first + 15 &&
          astc[mtl_format - first][0]) {
         *bw = astc[mtl_format - first][0];
         *bh = astc[mtl_format - first][1];
         return 16;
      }
   }
   return 0;
}

static uint32_t
block_bytes(uint32_t mtl_format)
{
   uint32_t bw, bh;
   return block_size(mtl_format, &bw, &bh);
}

static uint32_t
round_up(uint32_t v, uint32_t to)
{
   return (v + to - 1) / to * to;
}

static uint32_t
tex_slices(const struct kh_obj *t)
{
   uint32_t n = t->type == MTL_TEXTURE_TYPE_3D ? t->depth : t->layers;
   if (t->type == MTL_TEXTURE_TYPE_CUBE || t->type == MTL_TEXTURE_TYPE_CUBE_ARRAY)
      n *= 6;
   return n;
}

/* A heap of kind KOSM_HEAP_RANGE (1.6): addresses of the helper's own, as
 * many as a memory of the guest's that has no pages there. Nothing lies
 * behind them until a buffer is made over a part (CREATE_BUFFER): Metal
 * then holds that buffer's pages, and no more. Two buffers over the same
 * pages are the same bytes to the GPU, each at its own address. The heap
 * and every buffer over it hold the range; a buffer until Metal lets go of
 * it. */
struct kh_range {
   uint8_t *ptr;
   uint64_t size;
   _Atomic uint32_t refs;
};

static struct kh_range *
kh_range_new(uint64_t size)
{
   struct kh_range *r = calloc(1, sizeof(*r));
   if (!r)
      return NULL;
   void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE,
                  -1, 0);
   if (p == MAP_FAILED) {
      free(r);
      return NULL;
   }
   r->ptr = p;
   r->size = size;
   atomic_init(&r->refs, 1);
   return r;
}

static void
kh_range_unref(void *range)
{
   struct kh_range *r = range;
   if (atomic_fetch_sub(&r->refs, 1) != 1)
      return;
   munmap(r->ptr, r->size);
   free(r);
}

static void
release_as_children(struct kh_as_children *children)
{
   if (children) {
      for (uint32_t i = 0; i < children->count; i++)
         kh_obj_release(children->objects[i]);
      free(children);
   }
}

void
kh_obj_release(struct kh_obj *o)
{
   if (!o)
      return;
   if (o->as) {
      if (atomic_fetch_sub(&o->as->refs, 1) != 1)
         return;
      release_as_children(o->as->children);
      free(o->as);
   }
   if (o->sparse_heap_refs && --o->sparse_heap_refs)
      return;
   if (o->kind == KH_BUFFER && o->gpu && o->ctx)
      buf_range_remove(o->ctx, o);
   if (o->listener_ctx)
      kh_x_unlisten(o->listener_ctx);
   if (o->pl)
      kosm_host_pipeline_release(o->pl);
   if (o->resident && o->ctx) {
      mtl_residency_set_remove_allocation(o->ctx->residency, o->mtl);
      o->ctx->residency_dirty = true;
   }
   if (o->mtl)
      mtl_release(o->mtl);
   if (o->sparse_heap) {
      free(o->sparse_pages);
      kh_obj_release(o->sparse_heap);
   }
   if (o->range)
      kh_range_unref(o->range);
   if (o->surface_region)
      kh_region_release(o->ctx, o->surface_region);
   free(o);
}

void
kh_region_release(struct kh_ctx *c, struct kh_region *r)
{
   if (!r || --r->refs)
      return;
   if (r->surface)
      kosm_host_surface_close(r->surface);
   if (r->over) {
      /* The set holds what was taken out of it until it is committed, and
       * this context may commit nothing more for a long time: committed
       * here (the ring thread, as at a COMMIT), so that the buffer goes
       * and the surface's free can be answered. */
      if (c->residency) {
         mtl_residency_set_remove_allocation(c->residency, r->over);
         mtl_residency_set_commit(c->residency);
         c->residency_dirty = false;
      }
      mtl_release(r->over);
   }
   if (r->buffer) {
      if (c->residency)
         mtl_residency_set_remove_allocation(c->residency, r->buffer);
      c->residency_dirty = true;
      mtl_release(r->buffer);
   }
   if (r->pieces)
      kh_pieces_unmap(r->ptr, r->size);
   else if (r->ptr && c->host->cfg.unmap)
      c->host->cfg.unmap(c->host->cfg.user, c->index, r->id, r->ptr, r->size);
   free(r);
}

/* Bury an object or region until every commit handed so far completed and
 * every queue's encode thread is past what was handed so far. */
static void
bury_grave(struct kh_ctx *c, struct kh_grave *g)
{
   pthread_mutex_lock(&c->compl_lock);
   for (uint32_t q = 0; q < c->queues; q++) {
      g->after[q] = c->q[q].handed;
      g->pos[q] = c->pending_pos[q];
   }
   /* append: region frees are answered in free_seq order. At the kept
    * tail: a walk to the end made a burst of destroys quadratic (40,000
    * views: 31 us a destroy, most of it the walk) */
   if (!c->graves_tail)
      c->graves_tail = &c->graves;
   *c->graves_tail = g;
   c->graves_tail = &g->next;
   pthread_mutex_unlock(&c->compl_lock);
}

void
kh_bury(struct kh_ctx *c, struct kh_obj *o, struct kh_region *r,
        uint32_t free_seq)
{
   struct kh_grave *g = calloc(1, sizeof(*g));
   if (!g) {
      /* cannot defer: leak rather than free under the GPU */
      kh_log(c->host, KOSM_HOST_LOG_ERROR, "ctx %u: out of memory", c->index);
      return;
   }
   g->obj = o;
   g->region = r;
   g->free_seq = free_seq;
   bury_grave(c, g);
}

/* ring thread: release what no commit uses any more */
void
kh_reap(struct kh_ctx *c)
{
   struct kh_grave *ready = NULL, **tail = &ready;
   pthread_mutex_lock(&c->compl_lock);
   struct kh_grave **p = &c->graves;
   bool blocked_free = false;
   while (*p) {
      struct kh_grave *g = *p;
      bool done = true;
      /* every commit handed before it completed, and every queue's encode
       * thread past the work handed before it: a QUEUE_SIGNAL or
       * QUEUE_WAIT names its event by pointer, and commits alone left an
       * event destroyed behind a signal still queued free under it */
      for (uint32_t q = 0; q < c->queues; q++)
         if (c->q[q].done_upto < g->after[q] || c->encoded_pos[q] < g->pos[q])
            done = false;
      /* region frees stay in order behind an earlier one still in use */
      if (g->region && blocked_free)
         done = false;
      if (!done) {
         if (g->region)
            blocked_free = true;
         p = &g->next;
         continue;
      }
      *p = g->next;
      g->next = NULL;
      *tail = g;
      tail = &g->next;
   }
   c->graves_tail = p; /* the next of the last grave kept, or &graves */
   pthread_mutex_unlock(&c->compl_lock);

   bool freed = false;
   const bool released = ready != NULL;
   while (ready) {
      struct kh_grave *g = ready;
      ready = g->next;
      release_as_children(g->as_children);
      kh_obj_release(g->obj);
      if (g->region) {
         kh_region_release(c, g->region);
         if (g->free_seq > c->pending_free_seq)
            c->pending_free_seq = g->free_seq;
         freed = true;
      }
      free(g);
   }
   /* The residency set holds what was taken out of it until it is committed,
    * and a context may hand over no commit for a long time: a texture over a
    * surface would keep the surface's pages from going back to the guest
    * (a surface of the helper's own is answered free only when Metal has
    * let go of everything over it). Committed here, as at a COMMIT. */
   if (released && c->residency_dirty && c->residency) {
      mtl_residency_set_commit(c->residency);
      c->residency_dirty = false;
   }
   if (freed) {
      atomic_store_explicit((_Atomic uint64_t *)&c->kctx->free_done,
                            c->pending_free_seq, memory_order_release);
      kh_maybe_irq(c, KOSM_WAIT_CLOSE);
   }
}

/* ------------------------------------------------------------------------
 * Value slots
 * ------------------------------------------------------------------------ */

static void
value_write(struct kh_ctx *c, uint32_t id, uint32_t serial, uint64_t value,
            uint32_t status)
{
   /* id < values_count was checked by the caller */
   struct kosm_value_slot *s =
      (struct kosm_value_slot *)(c->block + c->values_offset) + id;
   s->value = value;
   s->status = status;
   atomic_store_explicit((_Atomic uint32_t *)&s->serial, serial,
                         memory_order_release);
   kh_values_bumped(c);
}

/* ------------------------------------------------------------------------
 * Regions (kernel ring)
 * ------------------------------------------------------------------------ */

void
kh_region_new(struct kh_ctx *c, const struct kosm_k_region_new *rn)
{
   struct kosm_host *h = c->host;
   uint32_t id = rn->region;
   if (id == 0 || id >= c->regions_count) {
      kh_log(h, KOSM_HOST_LOG_ERROR, "ctx %u: region id %u out of range",
             c->index, id);
      return;
   }
   struct kosm_region_slot *slot =
      (struct kosm_region_slot *)(c->block + c->regions_offset) + id;
   uint32_t status = KOSM_ERR_NONE;
   struct kh_region *r = NULL;

   if (kh_region_get(c, id)) {
      status = KOSM_ERR_REGION; /* still live: the kernel broke its rule */
      goto answer;
   }
   if (rn->pad || rn->size == 0 || rn->size % KOSM_HOST_PAGE ||
       rn->size > h->dp->caps.max_region_size ||
       (rn->kind != KOSM_REGION_GUEST && rn->kind != KOSM_REGION_WINDOW &&
        rn->kind != KOSM_REGION_SURFACE && rn->kind != KOSM_REGION_PAGES) ||
       (rn->flags & ~(KOSM_REGION_WRITE_COMBINED | KOSM_REGION_STREAMS |
                      KOSM_REGION_IMPORTED))) {
      status = KOSM_ERR_RANGE;
      goto answer;
   }
   r = calloc(1, sizeof(*r));
   if (!r) {
      status = KOSM_ERR_NO_MEMORY;
      goto answer;
   }
   r->id = id;
   r->serial = rn->serial;
   r->kind = rn->kind;
   r->flags = rn->flags;
   r->size = rn->size;
   r->refs = 1;
   if (rn->kind == KOSM_REGION_SURFACE) {
      /* the mapper's IOSurface by mapping id (module checks the
       * record against it); no buffer, no GPU address */
      char why[160] = "";
      if (rn->mapping_id & KOSM_SURFACE_OWN) {
         /* one of the helper's own keeping (1.9): a buffer of this region's
          * over the surface's pages, which the region's textures are laid
          * over; the buffer holds the pages until Metal lets go of it */
         r->over = kh_own_region_buffer(h, rn, why, sizeof(why));
         if (r->over)
            r->surface = kosm_host_surface_open_over(rn, r->over, why, sizeof(why));
         if (!r->surface) {
            kh_log(h, KOSM_HOST_LOG_WARN, "ctx %u: surface region %u refused: %s",
                   c->index, id, why);
            status = KOSM_ERR_REGION;
            goto answer;
         }
         mtl_residency_set_add_allocation(c->residency, r->over);
         c->residency_dirty = true;
         atomic_store_explicit(&c->regions[id], r, memory_order_release);
         goto answer;
      }
      if (!h->cfg.retain_surface ||
          !(r->surface = kosm_host_surface_open(rn, h->cfg.retain_surface,
                                               h->cfg.user, why, sizeof(why)))) {
         kh_log(h, KOSM_HOST_LOG_WARN, "ctx %u: surface region %u refused: %s",
                c->index, id, h->cfg.retain_surface ? why : "no mapper");
         status = KOSM_ERR_REGION;
         goto answer;
      }
      atomic_store_explicit(&c->regions[id], r, memory_order_release);
      goto answer;
   }
   if (rn->kind == KOSM_REGION_PAGES) {
      /* pieces of guest RAM, shown here in a row (kosm_host_pieces.c) */
      char why[160] = "";
      r->ptr = kh_pieces_map(h, c->index, id, kosm_u64_get(rn->where),
                             rn->mapping_id, rn->size, why, sizeof(why));
      r->pieces = r->ptr != NULL;
      if (!r->ptr)
         kh_log(h, KOSM_HOST_LOG_WARN, "ctx %u: region %u refused: %s",
                c->index, id, why);
   } else {
      r->ptr = h->cfg.map(h->cfg.user, c->index, id, rn->kind,
                          kosm_u64_get(rn->where), rn->size);
   }
   if (!r->ptr || ((uintptr_t)r->ptr & (KOSM_HOST_PAGE - 1))) {
      status = KOSM_ERR_REGION;
      goto answer;
   }
   r->buffer = kh_x_buffer_nocopy(h->device, r->ptr, r->size,
                                  rn->flags & KOSM_REGION_WRITE_COMBINED);
   if (!r->buffer) {
      status = KOSM_ERR_NO_MEMORY;
      goto answer;
   }
   r->gpu = mtl_buffer_get_gpu_address(r->buffer);
   mtl_residency_set_add_allocation(c->residency, r->buffer);
   c->residency_dirty = true;
   atomic_store_explicit(&c->regions[id], r, memory_order_release);

answer:
   if (status != KOSM_ERR_NONE && r) {
      if (r->surface)
         kosm_host_surface_close(r->surface);
      if (r->over)
         mtl_release(r->over);
      if (r->buffer)
         mtl_release(r->buffer);
      if (r->pieces)
         kh_pieces_unmap(r->ptr, r->size);
      else if (r->ptr && h->cfg.unmap)
         h->cfg.unmap(h->cfg.user, c->index, id, r->ptr, r->size);
      free(r);
      r = NULL;
   }
   slot->gpu_base = r ? r->gpu : 0;
   slot->size = rn->size;
   slot->status = status;
   atomic_store_explicit((_Atomic uint32_t *)&slot->serial, rn->serial,
                         memory_order_release);
   kh_values_bumped(c);
}

void
kh_region_free(struct kh_ctx *c, const struct kosm_k_region_free *rf)
{
   struct kh_region *r = kh_region_get(c, rf->region);
   if (r && r->serial != rf->serial)
      r = NULL;
   if (r)
      atomic_store_explicit(&c->regions[rf->region], NULL,
                            memory_order_release);
   if (rf->free_seq > c->announced_free_seq)
      c->announced_free_seq = rf->free_seq;
   /* answered in order through the graves, even for an unknown region */
   kh_bury(c, NULL, r, rf->free_seq);
}

/* ------------------------------------------------------------------------
 * Context ring records
 * ------------------------------------------------------------------------ */

static uint32_t
new_obj(struct kh_ctx *c, uint32_t id, uint32_t kind, struct kh_obj **out)
{
   if (id == 0 || id > KOSM_ID_MAX) {
      kh_why(c, "id %u is 0 or above %u", id, KOSM_ID_MAX);
      return KOSM_ERR_ID;
   }
   if (kh_obj_get(c, id, KH_NONE)) {
      kh_why(c, "id %u is still live", id);
      return KOSM_ERR_ID; /* the guest must DESTROY first */
   }
   struct kh_obj *o = calloc(1, sizeof(*o));
   if (!o)
      return KOSM_ERR_NO_MEMORY;
   o->kind = kind;
   o->id = id;
   o->ctx = c;
   *out = o;
   return KOSM_ERR_NONE;
}

static uint32_t
publish(struct kh_ctx *c, struct kh_obj *o)
{
   if (!obj_put(c, o->id, o)) {
      kh_obj_release(o);
      return KOSM_ERR_NO_MEMORY;
   }
   return KOSM_ERR_NONE;
}

/* the check that failed, for the refusal or failed-view line */
void
kh_why(struct kh_ctx *c, const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(c->why, sizeof(c->why), fmt, ap);
   va_end(ap);
}

/* a check of create_texture: names itself when it fails */
#define CHECK(cond, err)                                                     \
   do {                                                                      \
      if (cond) {                                                            \
         kh_why(c, "%s", #cond);                                             \
         return (err);                                                       \
      }                                                                      \
   } while (0)

static uint32_t
create_texture(struct kh_ctx *c, const struct kosm_create_texture *t)
{
   struct kosm_host *h = c->host;
   CHECK(t->id >= c->values_count, KOSM_ERR_ID);
   CHECK(t->pad, KOSM_ERR_OP);
   const struct kh_format *f = kh_format(t->pixel_format);
   const uint32_t md = max_dim(c);
   /* a texel buffer view: kk_buffer_view.c makes it linear over
    * the buffer's memory, width = elements up to maxTexelBufferElements,
    * not bound by the 2D size rule */
   const bool tb = t->type == MTL_TEXTURE_TYPE_TEXTURE_BUFFER;
   if (!f) {
      kh_why(c, "pixel format %u has no entry in the helper's table",
             t->pixel_format);
      return KOSM_ERR_RANGE;
   }
   CHECK(t->type > MTL_TEXTURE_TYPE_TEXTURE_BUFFER, KOSM_ERR_RANGE);
   CHECK(t->width == 0, KOSM_ERR_RANGE);
   if (t->width > (tb ? KH_MAX_TEXEL_BUFFER : md)) {
      kh_why(c, "width %u > %u", t->width, tb ? KH_MAX_TEXEL_BUFFER : md);
      return KOSM_ERR_RANGE;
   }
   CHECK(t->height == 0, KOSM_ERR_RANGE);
   if (t->height > md) {
      kh_why(c, "height %u > %u", t->height, md);
      return KOSM_ERR_RANGE;
   }
   CHECK(t->depth == 0 || t->depth > MAX_TEX_DEPTH, KOSM_ERR_RANGE);
   CHECK(t->layers == 0 || t->layers > MAX_LAYERS, KOSM_ERR_RANGE);
   CHECK(t->levels == 0 || t->levels > 16, KOSM_ERR_RANGE);
   if (!samples_offered(c, t->samples)) {
      kh_why(c, "samples %u not in the caps' sample counts 0x%x", t->samples,
             h->dp->caps.sample_counts);
      return KOSM_ERR_RANGE;
   }
   CHECK(t->flags & ~(KOSM_TEXTURE_LINEAR | KOSM_TEXTURE_OPTIMIZED | KOSM_TEXTURE_HEAP), KOSM_ERR_RANGE);
   CHECK((t->flags & KOSM_TEXTURE_LINEAR) && (t->flags & KOSM_TEXTURE_HEAP), KOSM_ERR_RANGE);
   CHECK(t->usage & ~0x37u, KOSM_ERR_RANGE);
   CHECK((t->usage & KH_USAGE_ATOMIC) && !atomic_format(t->pixel_format),
         KOSM_ERR_RANGE);
   {
      /* Metal's texture rules: multisampled only as 2D (array)
       * textures of one level, uncompressed, private; the type's own
       * dimensions; levels down to 1x1 */
      const bool ms = ms_type(t->type);
      const bool is3d = t->type == MTL_TEXTURE_TYPE_3D;
      uint32_t big = t->width > t->height ? t->width : t->height;
      if (is3d && t->depth > big)
         big = t->depth;
      const uint32_t max_levels = 32u - (uint32_t)__builtin_clz(big);
      CHECK((t->samples > 1) != ms, KOSM_ERR_RANGE);
      CHECK(ms && (t->levels != 1 || block_bytes(t->pixel_format) ||
                   (t->memory.region != KOSM_REGION_PRIVATE && !(t->flags & KOSM_TEXTURE_HEAP))), KOSM_ERR_RANGE);
      CHECK((t->type == MTL_TEXTURE_TYPE_1D || t->type == MTL_TEXTURE_TYPE_2D ||
             t->type == MTL_TEXTURE_TYPE_2D_MULTISAMPLE || is3d) &&
            t->layers != 1, KOSM_ERR_RANGE);
      CHECK((t->type == MTL_TEXTURE_TYPE_1D ||
             t->type == MTL_TEXTURE_TYPE_1D_ARRAY) && t->height != 1,
            KOSM_ERR_RANGE);
      CHECK(is3d ? (t->width > MAX_TEX_DEPTH || t->height > MAX_TEX_DEPTH)
                 : t->depth != 1, KOSM_ERR_RANGE);
      CHECK((t->type == MTL_TEXTURE_TYPE_CUBE ||
             t->type == MTL_TEXTURE_TYPE_CUBE_ARRAY) && t->width != t->height,
            KOSM_ERR_RANGE);
      /* Rules Metal asserts on when the texture is made, which would abort
       * the helper and with it the guest (probed on the M5, macOS 27.2):
       * a cube has one slice; 1D textures one level; depth and stencil
       * formats only 2D, cube and their arrays; BC formats not 1D or a
       * texel buffer; a linear texture over guest memory only 2D
       * ("Linear texture: must be of type MTLTextureType2D") or a texel
       * buffer */
      const bool ds = f->cls >= KH_FMT_DEPTH;
      const bool is1d = t->type == MTL_TEXTURE_TYPE_1D ||
                        t->type == MTL_TEXTURE_TYPE_1D_ARRAY;
      CHECK(t->type == MTL_TEXTURE_TYPE_CUBE && t->layers != 1, KOSM_ERR_RANGE);
      CHECK(is1d && t->levels != 1, KOSM_ERR_RANGE);
      CHECK(ds && (is1d || is3d || tb), KOSM_ERR_RANGE);
      CHECK(block_bytes(t->pixel_format) && (is1d || tb), KOSM_ERR_RANGE);
      /* Metal has no 3D texture of ETC2 or EAC */
      CHECK(t->pixel_format >= 170 && t->pixel_format <= 183 && is3d,
            KOSM_ERR_RANGE);
      CHECK((t->flags & KOSM_TEXTURE_LINEAR) && t->type != MTL_TEXTURE_TYPE_2D &&
            !tb, KOSM_ERR_RANGE);
      if (t->levels > max_levels) {
         kh_why(c, "levels %u > %u for the size", t->levels, max_levels);
         return KOSM_ERR_RANGE;
      }
   }

   struct kh_obj *o;
   uint32_t err = new_obj(c, t->id, KH_TEXTURE, &o);
   if (err)
      return err;
   o->width = t->width;
   o->height = t->height;
   o->depth = t->depth;
   o->layers = t->layers;
   o->format = t->pixel_format;
   o->type = t->type;
   o->levels = t->levels;
   o->samples = t->samples;

   const bool want_region = t->memory.region != KOSM_REGION_PRIVATE &&
                            !(t->flags & KOSM_TEXTURE_HEAP) &&
                            !(t->memory.region & KOSM_REF_BUFFER_BIT);
   struct kh_region *sr = want_region ? kh_region_get(c, t->memory.region) : NULL;
   if (want_region && !sr) {
      /* KOSM_ERR_REGION: the ring thread drains the kernel ring once more
       * and decodes the record again (a region announced after this pass's
       * drain); a region freed before the record was read stays unknown
       * (PROTOCOL.md 3: a free never overtakes a record) */
      kh_why(c, "region %u not known", t->memory.region);
      free(o);
      return KOSM_ERR_REGION;
   }
   if (sr && sr->surface) {
      if (t->memory.offset || t->linear_stride ||
          (t->flags & KOSM_TEXTURE_LINEAR)) {
         kh_why(c, "surface texture with offset, stride or LINEAR");
         free(o);
         return KOSM_ERR_RANGE;
      }
      char why[160] = "";
      struct kosm_create_texture rec = *t;
      o->mtl = kosm_host_surface_texture(sr->surface, h->device, &rec, why,
                                        sizeof(why));
      if (!o->mtl) {
         kh_log(h, KOSM_HOST_LOG_WARN, "ctx %u: surface texture %u: %s",
                c->index, t->id, why);
         kh_why(c, "surface texture: %s", why);
         free(o);
         return KOSM_ERR_RANGE;
      }
      sr->refs++;
      o->surface_region = sr;
      o->resident = 1;
      mtl_residency_set_add_allocation(c->residency, o->mtl);
      c->residency_dirty = true;
   } else if (t->flags & KOSM_TEXTURE_HEAP) {
      if (t->linear_stride) {
         kh_why(c, "heap texture with linear_stride");
         free(o);
         return KOSM_ERR_RANGE;
      }
      struct kh_obj *hp = kh_obj_get(c, t->memory.region, KH_HEAP);
      if (!hp || !hp->mtl || hp->sparse_heap_refs) {
         free(o);
         return KOSM_ERR_ID;
      }
      if ((uint64_t)t->memory.offset >= hp->size) {
         free(o);
         return KOSM_ERR_REGION;
      }
      o->mtl = kh_x_texture_heap(hp->mtl, t->memory.offset, t);
   } else if (tb) {
      /* one row of width texels at a 16-byte offset (KosmicKrisp's
       * minTexelBufferOffsetAlignment, KK_MIN_TEXEL_BUFFER_ALIGNMENT, and
       * Metal's minimumTextureBufferAlignmentForPixelFormat on the M5);
       * the stride is the view's byte range (kk_buffer_view.c), at least
       * the row */
      if (t->flags != KOSM_TEXTURE_LINEAR || f->bytes == 0 || t->levels != 1 ||
          t->samples != 1 || t->height != 1 || t->depth != 1 || t->layers != 1 ||
          t->memory.offset % KH_TEXEL_BUFFER_ALIGN ||
          t->linear_stride < (uint64_t)t->width * f->bytes) {
         kh_why(c, "texel buffer: not LINEAR, 1 level, 1 sample, one row, "
                "offset %% %u, stride >= width x %u", KH_TEXEL_BUFFER_ALIGN,
                f->bytes);
         free(o);
         return KOSM_ERR_RANGE;
      }
      if (t->memory.region & KOSM_REF_BUFFER_BIT) {
         struct kh_obj *buf = kh_obj_get(c, t->memory.region & ~KOSM_REF_BUFFER_BIT,
                                         KH_BUFFER);
         if (buf && buf->sparse_heap) {
            free(o);
            return KOSM_ERR_RANGE;
         }
      }
      void *mem_buf = NULL;
      if (!buf_ref_check(c, t->memory, t->linear_stride, &mem_buf)) {
         kh_why(c, "texel buffer: %u bytes at region %u + %u not in a live region",
                t->linear_stride, t->memory.region, t->memory.offset);
         free(o);
         return KOSM_ERR_REGION;
      }
      o->from_region = 1;
      o->mtl = kh_x_texture(h->device, mem_buf, t->memory.offset,
                            t->linear_stride, t);
   } else if (t->memory.region == KOSM_REGION_PRIVATE) {
      if (t->memory.offset || (t->flags & KOSM_TEXTURE_LINEAR) ||
          t->linear_stride) {
         kh_why(c, "private texture with offset, stride or LINEAR");
         free(o);
         return KOSM_ERR_RANGE;
      }
      o->mtl = kh_x_texture(h->device, NULL, 0, 0, t);
      if (o->mtl) {
         o->resident = 1;
         mtl_residency_set_add_allocation(c->residency, o->mtl);
         c->residency_dirty = true;
      }
   } else {
      /* linear over a region: one level, one sample, 2D, uncompressed */
      uint8_t align_log2 = h->dp->caps.linear_align_log2[t->pixel_format];
      if (!(t->flags & KOSM_TEXTURE_LINEAR) || f->bytes == 0 ||
          align_log2 == 0xff || t->levels != 1 || t->samples != 1 ||
          t->depth != 1 || t->type != MTL_TEXTURE_TYPE_2D || t->layers != 1) {
         kh_why(c, "linear texture: not LINEAR, block compressed, no linear "
                "alignment, levels, samples, depth or type");
         free(o);
         return KOSM_ERR_RANGE;
      }
      uint64_t align = 1ull << align_log2;
      uint64_t row = (uint64_t)t->width * f->bytes;
      if (t->linear_stride < row || t->linear_stride % align ||
          t->memory.offset % align) {
         kh_why(c, "linear texture: stride < %llu or stride/offset %% %llu",
                (unsigned long long)row, (unsigned long long)align);
         free(o);
         return KOSM_ERR_RANGE;
      }
      uint64_t bytes = (uint64_t)t->linear_stride * t->height * t->layers;
      void *mem_buf = NULL;
      if (!buf_ref_check(c, t->memory, bytes, &mem_buf)) {
         kh_why(c, "linear texture: %llu bytes at region %u + %u not in a live region",
                (unsigned long long)bytes, t->memory.region, t->memory.offset);
         free(o);
         return KOSM_ERR_REGION;
      }
      o->from_region = 1;
      o->mtl = kh_x_texture(h->device, mem_buf, t->memory.offset,
                            t->linear_stride, t);
   }
   uint64_t value = o->mtl ? mtl_texture_get_gpu_resource_id(o->mtl) : 0;
   uint32_t status = o->mtl ? KOSM_ERR_NONE : KOSM_ERR_NO_MEMORY;
   err = publish(c, o);
   value_write(c, t->id, t->serial, value, err ? err : status);
   return err;
}

/* Metal's texture type for a view (mtl_texture.m, mtl_texture_view_type) */
static uint32_t
view_mtl_type(uint32_t view_type, uint32_t samples)
{
   static const uint8_t t[7] = {
      MTL_TEXTURE_TYPE_1D, MTL_TEXTURE_TYPE_2D, MTL_TEXTURE_TYPE_3D,
      MTL_TEXTURE_TYPE_CUBE, MTL_TEXTURE_TYPE_1D_ARRAY,
      MTL_TEXTURE_TYPE_2D_ARRAY, MTL_TEXTURE_TYPE_CUBE_ARRAY};
   uint32_t m = t[view_type];
   if (samples > 1 && m == MTL_TEXTURE_TYPE_2D)
      m = MTL_TEXTURE_TYPE_2D_MULTISAMPLE;
   if (samples > 1 && m == MTL_TEXTURE_TYPE_2D_ARRAY)
      m = MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE;
   return m;
}

/* The view types Metal makes of a texture's type (newTextureViewWithDescriptor
 * asserts, and so aborts the helper, on any other: probed on the M5) */
static bool
view_type_ok(uint32_t parent, uint32_t view)
{
#define B(x) (1u << MTL_TEXTURE_TYPE_##x)
   uint32_t ok;
   switch (parent) {
   case MTL_TEXTURE_TYPE_1D:
   case MTL_TEXTURE_TYPE_1D_ARRAY: ok = B(1D) | B(1D_ARRAY); break;
   case MTL_TEXTURE_TYPE_2D: ok = B(2D) | B(2D_ARRAY); break;
   case MTL_TEXTURE_TYPE_2D_ARRAY:
   case MTL_TEXTURE_TYPE_CUBE:
   case MTL_TEXTURE_TYPE_CUBE_ARRAY:
      ok = B(2D) | B(2D_ARRAY) | B(CUBE) | B(CUBE_ARRAY);
      break;
   case MTL_TEXTURE_TYPE_2D_MULTISAMPLE:
   case MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE:
      ok = B(2D_MULTISAMPLE) | B(2D_ARRAY_MULTISAMPLE);
      break;
   case MTL_TEXTURE_TYPE_3D: ok = B(3D); break;
   default: ok = 0; break;
   }
   return view < 32 && (ok >> view) & 1;
#undef B
}

/* Why a view cannot be made (KOSM_ERR_RANGE), or 0. *planes: a 2D or
 * 2D-array view of a 3D texture, made as its depth planes. */
static uint32_t
view_check(struct kh_ctx *c, const struct kh_obj *p, const struct kosm_create_view *v, bool *planes)
{
   *planes = false;
   CHECK(!kh_format(v->pixel_format), KOSM_ERR_RANGE);
   CHECK(v->view_type > 6 /* CUBE_ARRAY */, KOSM_ERR_RANGE);
   CHECK(v->samples != p->samples, KOSM_ERR_RANGE);
   CHECK(v->num_levels == 0 || (uint32_t)v->base_level + v->num_levels > p->levels,
         KOSM_ERR_RANGE);
   CHECK(v->num_layers == 0, KOSM_ERR_RANGE);
   CHECK(v->swizzle[0] > 5 || v->swizzle[1] > 5 || v->swizzle[2] > 5 ||
         v->swizzle[3] > 5, KOSM_ERR_RANGE);
   CHECK(!p->mtl, KOSM_ERR_RANGE);
   const uint32_t vt = view_mtl_type(v->view_type, v->samples);
   uint32_t slices;
   if (p->type == MTL_TEXTURE_TYPE_3D &&
       (vt == MTL_TEXTURE_TYPE_2D || vt == MTL_TEXTURE_TYPE_2D_ARRAY)) {
      /* the planes of the level: one level only (Vulkan's rule for 2D
       * views of 3D images), not a view of a view */
      CHECK(p->is_view || p->planes || v->num_levels != 1 ||
            v->pixel_format != p->format, KOSM_ERR_RANGE);
      *planes = true;
      slices = minify(p->depth, v->base_level);
   } else {
      slices = p->type == MTL_TEXTURE_TYPE_3D ? 1u : p->layers *
               ((p->type == MTL_TEXTURE_TYPE_CUBE ||
                 p->type == MTL_TEXTURE_TYPE_CUBE_ARRAY) ? 6u : 1u);
      CHECK(p->planes, KOSM_ERR_RANGE);
      if (!p->is_view && !view_type_ok(p->type, vt)) {
         kh_why(c, "Metal makes no view of type %u of a texture of type %u",
                vt, p->type);
         return KOSM_ERR_RANGE;
      }
   }
   if ((uint32_t)v->base_layer + v->num_layers > slices) {
      kh_why(c, "layers %u+%u > %u slices", v->base_layer, v->num_layers, slices);
      return KOSM_ERR_RANGE;
   }
   /* slices a view type takes */
   switch (vt) {
   case MTL_TEXTURE_TYPE_1D:
   case MTL_TEXTURE_TYPE_2D:
   case MTL_TEXTURE_TYPE_2D_MULTISAMPLE:
   case MTL_TEXTURE_TYPE_3D:
      CHECK(v->num_layers != 1 && !*planes, KOSM_ERR_RANGE);
      break;
   case MTL_TEXTURE_TYPE_CUBE:
   case MTL_TEXTURE_TYPE_CUBE_ARRAY:
      CHECK((vt == MTL_TEXTURE_TYPE_CUBE ? v->num_layers != 6 : v->num_layers % 6) ||
            p->width != p->height, KOSM_ERR_RANGE);
      break;
   default:
      break;
   }
   CHECK(*planes && vt == MTL_TEXTURE_TYPE_2D && v->num_layers != 1, KOSM_ERR_RANGE);
   /* a view's minimum LOD: none but 0 where the GPU has no such views
    * (KosmicKrisp sends one from Apple family 11 on, kk_image_view.c), and
    * a number within the view's levels; Metal's validation asserts on
    * others ("minLOD must be 0.0 because the device does not support
    * TextureViewMinLOD", "minLOD (nan) should be greater than or equal to 0.0") */
   CHECK(v->min_lod_clamp != 0.0f && c->host->dp->caps.apple_family < 11,
         KOSM_ERR_RANGE);
   CHECK(!(v->min_lod_clamp >= 0.0f && v->min_lod_clamp <= (float)v->num_levels),
         KOSM_ERR_RANGE);
   return KOSM_ERR_NONE;
}

/* A view the helper cannot make is a failure of that object alone: its
 * value slot says KOSM_ERR_RANGE (or NO_MEMORY when Metal gave
 * nothing), and the context goes on; only a bad id or record refuses it. */
static uint32_t
create_view(struct kh_ctx *c, const struct kosm_create_view *v)
{
   CHECK(v->id >= c->values_count, KOSM_ERR_ID);
   CHECK(v->pad || (v->flags & ~KOSM_VIEW_SWIZZLE), KOSM_ERR_OP);
   struct kh_obj *p = kh_obj_get(c, v->texture, KH_TEXTURE);
   if (!p) {
      kh_why(c, "parent %u is no live texture", v->texture);
      return KOSM_ERR_ID;
   }

   struct kh_obj *o;
   uint32_t err = new_obj(c, v->id, KH_TEXTURE, &o);
   if (err)
      return err;
   bool planes;
   const uint32_t why = view_check(c, p, v, &planes);
   o->is_view = 1;
   /* the view's level 0 is the parent's base_level (render targets
    * and copies are checked against a level's size) */
   o->width = minify(p->width, v->base_level);
   o->height = minify(p->height, v->base_level);
   o->depth = p->type == MTL_TEXTURE_TYPE_3D ? minify(p->depth, v->base_level)
                                             : p->depth;
   o->layers = v->num_layers;
   o->levels = v->num_levels;
   o->format = v->pixel_format;
   o->samples = v->samples;
   o->type = p->type;
   if (why) {
      /* what the view was and the check that failed; a few lines a
       * context, then one that says the rest are not written */
      if (c->view_lines < 4)
         kh_log(c->host, KOSM_HOST_LOG_WARN,
                "ctx %u: view %u of texture %u (type %u, format %u, %ux%ux%u, "
                "%u layers, %u levels, %u samples) as view type %u, format %u, "
                "%u samples, levels %u+%u, layers %u+%u not made; failed: %s",
                c->index, v->id, v->texture, p->type, p->format, p->width,
                p->height, p->depth, p->layers, p->levels, p->samples,
                v->view_type, v->pixel_format, v->samples, v->base_level,
                v->num_levels, v->base_layer, v->num_layers, c->why);
      else if (c->view_lines == 4)
         kh_log(c->host, KOSM_HOST_LOG_WARN,
                "ctx %u: more views not made, not written", c->index);
      c->view_lines++;
      c->why[0] = 0;
   } else if (planes) {
      /* the 3D texture's planes base_layer.. at base_level, named as the
       * slices of a 2D array (format and swizzle are the texture's: a
       * 2D_ARRAY_COMPATIBLE view is an attachment) */
      o->mtl = mtl_retain(p->mtl);
      o->planes = 1;
      o->level_base = v->base_level;
      o->plane_base = v->base_layer;
      o->type = MTL_TEXTURE_TYPE_2D_ARRAY;
      o->depth = 1;
   } else {
      struct kk_view_layout l;
      memset(&l, 0, sizeof(l));
      l.view_type = (VkImageViewType)v->view_type;
      l.sample_count_sa = v->samples;
      l.format.mtl = v->pixel_format;
      l.base_level = v->base_level;
      l.num_levels = v->num_levels;
      l.base_array_layer = v->base_layer;
      l.array_len = v->num_layers;
      l.swizzle.red = v->swizzle[0];
      l.swizzle.green = v->swizzle[1];
      l.swizzle.blue = v->swizzle[2];
      l.swizzle.alpha = v->swizzle[3];
      l.min_lod_clamp = v->min_lod_clamp;
      o->mtl = mtl_new_texture_view_with(p->mtl, &l, v->flags & KOSM_VIEW_SWIZZLE);
   }
   uint64_t value = o->mtl ? mtl_texture_get_gpu_resource_id(o->mtl) : 0;
   uint32_t status = o->mtl ? KOSM_ERR_NONE : why ? why : KOSM_ERR_NO_MEMORY;
   err = publish(c, o);
   value_write(c, v->id, v->serial, value, err ? err : status);
   return err;
}

static uint32_t
create_sampler(struct kh_ctx *c, const struct kosm_create_sampler *s)
{
   if (s->id >= c->values_count)
      return KOSM_ERR_ID;
   if (s->pad)
      return KOSM_ERR_OP;
   if (s->normalized > 1 || s->address[0] > 5 || s->address[1] > 5 ||
       s->address[2] > 5 || s->border > 2 || s->min_filter > 1 ||
       s->mag_filter > 1 || s->mip_filter > 2 ||
       (s->compare > 7 && s->compare != 0xff) || s->reduction > 2 ||
       !(s->max_anisotropy >= 1 && s->max_anisotropy <= 16) ||
       !isfinite(s->lod_min) || !(s->lod_max >= s->lod_min) ||
       !(s->lod_bias >= -16.0f && s->lod_bias <= 16.0f))
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, s->id, KH_SAMPLER, &o);
   if (err)
      return err;
   mtl_sampler_descriptor *d = mtl_new_sampler_descriptor();
   mtl_sampler_descriptor_set_normalized_coordinates(d, s->normalized);
   mtl_sampler_descriptor_set_address_mode(d, s->address[0], s->address[1],
                                           s->address[2]);
   mtl_sampler_descriptor_set_border_color(d, s->border);
   mtl_sampler_descriptor_set_filters(d, s->min_filter, s->mag_filter,
                                      s->mip_filter);
   /* Vulkan allows minLod < 0 (e.g. -FLT_MAX); Metal requires lodMinClamp >= 0. */
   float lod_min = s->lod_min < 0.0f ? 0.0f : s->lod_min;
   float lod_max = s->lod_max < lod_min ? lod_min : s->lod_max;
   mtl_sampler_descriptor_set_lod_clamp(d, lod_min, lod_max);
   mtl_sampler_descriptor_set_max_anisotropy(d, s->max_anisotropy);
   if (s->compare != 0xff)
      mtl_sampler_descriptor_set_compare_function(d, s->compare);
   mtl_sampler_descriptor_set_lod_bias(d, s->lod_bias);
   mtl_sampler_descriptor_set_reduction_mode(d, s->reduction);
   o->mtl = mtl_new_sampler(c->host->device, d);
   mtl_release(d);
   uint64_t value = o->mtl ? mtl_sampler_get_gpu_resource_id(o->mtl) : 0;
   uint32_t status = o->mtl ? KOSM_ERR_NONE : KOSM_ERR_NO_MEMORY;
   err = publish(c, o);
   value_write(c, s->id, s->serial, value, err ? err : status);
   return err;
}

/* A Metal library file (src/air/air_metallib.c writes it): its header's
 * sections inside the file, the function list's entries and the metadata
 * groups behind it each a row of tagged fields that ends with ENDT exactly
 * at its length, a NAME with its 0, and where a function's parts begin
 * inside their sections. Metal reads these parts lazily, at the first
 * pipeline that names a function, and asserts on one that ends early
 * ("Invalid library file/data (unexpected end of file)"): in the helper,
 * that is every context's end. Checked here, on the helper's copy. */
static uint64_t
le(const uint8_t *p, unsigned n)
{
   uint64_t v = 0;
   for (unsigned i = 0; i < n; i++)
      v |= (uint64_t)p[i] << (8 * i);
   return v;
}

/* the tagged fields in [at, end), ending with ENDT at end; MDSZ's and
 * OFFT's data to *mdsz and *offt when asked, which also asks for a NAME
 * and a TYPE (a function's entry) */
static bool
metallib_fields(const uint8_t *b, uint64_t at, uint64_t end,
                const uint8_t **mdsz, const uint8_t **offt)
{
   bool name = false, type = false;
   while (at + 4 <= end) {
      if (!memcmp(b + at, "ENDT", 4))
         return at + 4 == end && (!offt || (name && type));
      if (end - at < 6)
         return false;
      const uint64_t n = le(b + at + 4, 2);
      if (n > end - at - 6)
         return false;
      const uint8_t *data = b + at + 6;
      if (!memcmp(b + at, "NAME", 4) && (n == 0 || data[n - 1]))
         return false;
      name |= !memcmp(b + at, "NAME", 4);
      type |= !memcmp(b + at, "TYPE", 4);
      /* the function's kind: 0 vertex, 1 fragment, 2 kernel (and 7 mesh, 8
       * object for 1.10); Metal's validation asserts on a kind it does not
       * know when the function's type is asked for */
      if (!memcmp(b + at, "TYPE", 4) &&
          (n != 1 || (data[0] > 2 && data[0] != 7 && data[0] != 8)))
         return false;
      if (mdsz && !memcmp(b + at, "MDSZ", 4) && n == 8)
         *mdsz = data;
      if (offt && !memcmp(b + at, "OFFT", 4) && n == 24)
         *offt = data;
      at += 6 + n;
   }
   return false;
}

/* groups of a u32 length and their fields, back to back, filling a section */
static bool
metallib_groups(const uint8_t *b, uint64_t at, uint64_t size)
{
   const uint64_t end = at + size;
   while (at < end) {
      if (end - at < 8)
         return false;
      const uint64_t n = le(b + at, 4);
      if (n < 4 || n > end - at - 4 || !metallib_fields(b, at + 4, at + 4 + n, NULL, NULL))
         return false;
      at += 4 + n;
   }
   return true;
}

static bool
metallib_ok(struct kh_ctx *c, const uint8_t *b, uint64_t size)
{
   const uint64_t head = 4 + 12 + 8 + 4 * 16;
   if (size < head || memcmp(b, "MTLB", 4)) {
      kh_why(c, "metallib: no MTLB header");
      return false;
   }
   if (le(b + 16, 8) != size) {
      kh_why(c, "metallib: the header says %llu bytes, the blob has %llu",
             (unsigned long long)le(b + 16, 8), (unsigned long long)size);
      return false;
   }
   uint64_t at[4], len[4];
   for (unsigned i = 0; i < 4; i++) {
      at[i] = le(b + 24 + 16 * i, 8);
      len[i] = le(b + 32 + 16 * i, 8);
      if (at[i] < head || at[i] > size || len[i] > size - at[i]) {
         kh_why(c, "metallib: section %u at %llu+%llu of %llu bytes", i,
                (unsigned long long)at[i], (unsigned long long)len[i],
                (unsigned long long)size);
         return false;
      }
   }
   /* the function list: a count, the entries (each with its length word),
    * an end mark; the header's length leaves out the count and the mark */
   const uint64_t count = at[0] + 4 <= size ? le(b + at[0], 4) : 0;
   uint64_t e = at[0] + 4;
   const uint64_t list_end = at[0] + 4 + len[0];
   if (!count || count > 65536 || list_end > size - 4 ||
       memcmp(b + list_end, "ENDT", 4)) {
      kh_why(c, "metallib: a function list of %llu", (unsigned long long)count);
      return false;
   }
   for (uint64_t i = 0; i < count; i++) {
      const uint64_t n = e + 4 <= list_end ? le(b + e, 4) : 0;
      const uint8_t *mdsz = NULL, *offt = NULL;
      if (n < 8 || n > list_end - e ||
          !metallib_fields(b, e + 4, e + n, &mdsz, &offt)) {
         kh_why(c, "metallib: function entry %llu of %llu", (unsigned long long)i,
                (unsigned long long)count);
         return false;
      }
      /* where its parts begin: in the two metadata sections and the code */
      if (offt && (le(offt, 8) > len[1] || le(offt + 8, 8) > len[2] ||
                   le(offt + 16, 8) > len[3] ||
                   (mdsz && le(mdsz, 8) > len[3] - le(offt + 16, 8)))) {
         kh_why(c, "metallib: function entry %llu points out of its sections",
                (unsigned long long)i);
         return false;
      }
      e += n;
   }
   if (e != list_end || !metallib_groups(b, at[1], len[1]) ||
       !metallib_groups(b, at[2], len[2])) {
      kh_why(c, "metallib: the metadata after the function list");
      return false;
   }
   return true;
}

static uint32_t
create_library(struct kh_ctx *c, const struct kosm_create_library *l,
               uint32_t arg)
{
   if (arg > KOSM_LIBRARY_MSL || l->pad)
      return KOSM_ERR_OP;
   if (arg == KOSM_LIBRARY_METALLIB &&
       (l->msl_version || l->math_mode || l->math_fp_functions))
      return KOSM_ERR_OP;
   if (l->size == 0 || l->size > MAX_BLOB)
      return KOSM_ERR_RANGE;
   struct kh_region *r = ref_check(c, l->blob, l->size);
   if (!r)
      return KOSM_ERR_REGION;
   struct kh_obj *o;
   uint32_t err = new_obj(c, l->id, KH_LIBRARY, &o);
   if (err)
      return err;
   /* One copy: Metal never parses bytes the guest may still change. */
   uint8_t *copy = malloc((size_t)l->size + 1);
   if (!copy) {
      free(o);
      return KOSM_ERR_NO_MEMORY;
   }
   memcpy(copy, r->ptr + l->blob.offset, l->size);
   copy[l->size] = 0;
   if (arg == KOSM_LIBRARY_METALLIB && !metallib_ok(c, copy, l->size)) {
      free(copy);
      free(o);
      return KOSM_ERR_RANGE;
   }
   if (arg == KOSM_LIBRARY_METALLIB) {
      struct kosm_create_library rec = *l;
      o->mtl = kosm_host_library_get(c->host->pipelines, &rec, copy);
   } else {
      o->mtl = kh_x_library(c->host->device, arg, copy, l->size);
   }
   free(copy);
   if (!o->mtl)
      atomic_fetch_add(&c->host->st.refusals, 1);
   return publish(c, o);
}

static uint32_t
create_function(struct kh_ctx *c, const uint32_t *rec, uint32_t words)
{
   const struct kosm_create_function *f = (const void *)rec;
   if (words < KOSM_WORDS(*f) + 1)
      return KOSM_ERR_OP;
   uint32_t room = (words - KOSM_WORDS(*f)) * 4;
   if (f->name_bytes < 2 || f->name_bytes > 128 || f->name_bytes > room ||
       (f->name_bytes + 3) / 4 != room / 4)
      return KOSM_ERR_OP;
   const char *name = (const char *)(f + 1);
   if (name[f->name_bytes - 1] != 0 || strlen(name) != f->name_bytes - 1 ||
       !zero(name + f->name_bytes, room - f->name_bytes))
      return KOSM_ERR_OP;
   struct kh_obj *lib = kh_obj_get(c, f->library, KH_LIBRARY);
   if (!lib)
      return KOSM_ERR_ID;
   /* Metal looks the name up only when a pipeline is built, and asserts
    * there ("vertexFunction must not be nil") on a name the library lacks:
    * looked up here. A library Metal refused has no functions to look up;
    * its pipelines fail as before, without a refusal. */
   uint32_t type = 0;
   if (lib->mtl && !(type = kh_x_function_type(lib->mtl, name))) {
      kh_why(c, "library %u has no function \"%s\"", f->library, name);
      return KOSM_ERR_ID;
   }
   struct kh_obj *o;
   uint32_t err = new_obj(c, f->id, KH_FUNCTION, &o);
   if (err)
      return err;
   o->fn_type = type;
   if (lib->mtl)
      o->mtl = mtl_new_library_function_descriptor(lib->mtl, name);
   return publish(c, o);
}

static uint32_t
pipeline_color_check(const uint16_t color_format[KOSM_MAX_COLOR],
                     const struct kosm_blend blend[KOSM_MAX_COLOR],
                     uint32_t write_mask_allowed)
{
   for (uint32_t i = 0; i < KOSM_MAX_COLOR; i++) {
      const struct kosm_blend *b = &blend[i];
      if (color_format[i] && !kh_format(color_format[i]))
         return KOSM_ERR_RANGE;
      if ((!write_mask_allowed && b->pad) || (write_mask_allowed && b->pad > 0xf) ||
          b->enabled > 1 || b->src_rgb > 18 || b->dst_rgb > 18 ||
          b->src_alpha > 18 || b->dst_alpha > 18 || b->op_rgb > 4 ||
          b->op_alpha > 4)
         return (!write_mask_allowed && b->pad) ? KOSM_ERR_OP : KOSM_ERR_RANGE;
   }
   return KOSM_ERR_NONE;
}

static uint32_t
create_render_pipeline(struct kh_ctx *c,
                       const struct kosm_create_render_pipeline *p,
                       uint32_t arg)
{
   if (arg > 1)
      return KOSM_ERR_OP;
   struct kh_obj *vs = p->vertex ? kh_obj_get(c, p->vertex, KH_FUNCTION) : NULL;
   struct kh_obj *fs =
      p->fragment ? kh_obj_get(c, p->fragment, KH_FUNCTION) : NULL;
   if ((p->vertex && !vs) || (p->fragment && !fs) || !vs)
      return KOSM_ERR_ID;
   /* a function of another kind in a stage is no function for Metal, which
    * asserts on it when it builds the pipeline */
   if ((vs->fn_type && vs->fn_type != KH_FN_VERTEX) ||
       (fs && fs->fn_type && fs->fn_type != KH_FN_FRAGMENT)) {
      kh_why(c, "vertex %u is of function type %u, fragment %u of %u (1, 2 wanted)",
             p->vertex, vs->fn_type, p->fragment, fs ? fs->fn_type : 0);
      return KOSM_ERR_ID;
   }
   if (p->topology_class > MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE ||
       (p->raster_samples && !samples_ok(p->raster_samples)) ||
       p->rasterization > 1 || p->max_amplification > 8 ||
       (p->depth_format && !kh_format(p->depth_format)) ||
       (p->stencil_format && !kh_format(p->stencil_format)))
      return KOSM_ERR_RANGE;
   uint32_t err = pipeline_color_check(p->color_format, p->blend, arg == 1);
   if (err)
      return err;
   struct kh_obj *o;
   err = new_obj(c, p->id, KH_RENDER_PIPELINE, &o);
   if (err)
      return err;
   struct kosm_create_render_pipeline rec = *p;
   /* the raster sample count the pipeline is built with (checked
    * against the pass's at its first draw) */
   o->samples = p->raster_samples ? p->raster_samples : 1;
   o->pl = kosm_host_pipeline_render(c->host->pipelines, &rec, vs->mtl,
                                    fs ? fs->mtl : NULL);
   return publish(c, o);
}

static uint32_t
create_mesh_pipeline(struct kh_ctx *c,
                     const struct kosm_create_mesh_pipeline *p,
                     uint32_t arg)
{
   if ((arg & ~0xfu) || !zero(p->pad, sizeof(p->pad)))
      return KOSM_ERR_OP;
   struct kh_obj *of = p->object_fn ? kh_obj_get(c, p->object_fn, KH_FUNCTION) : NULL;
   struct kh_obj *mf = p->mesh_fn ? kh_obj_get(c, p->mesh_fn, KH_FUNCTION) : NULL;
   struct kh_obj *ff = p->fragment_fn ? kh_obj_get(c, p->fragment_fn, KH_FUNCTION) : NULL;
   if ((p->object_fn && !of) || !mf || (p->fragment_fn && !ff))
      return KOSM_ERR_ID;
   if ((of && of->fn_type && of->fn_type != KH_FN_OBJECT) ||
       (mf->fn_type && mf->fn_type != KH_FN_MESH) ||
       (ff && ff->fn_type && ff->fn_type != KH_FN_FRAGMENT)) {
      kh_why(c, "mesh pipeline fn types object %u mesh %u frag %u (8, 7, 2 wanted)",
             of ? of->fn_type : 0, mf->fn_type, ff ? ff->fn_type : 0);
      return KOSM_ERR_ID;
   }
   if ((p->raster_samples && !samples_ok(p->raster_samples)) ||
       p->rasterization > 1 || p->max_amplification > 8 ||
       p->payload_bytes > 16384u)
      return KOSM_ERR_RANGE;
   uint32_t err = pipeline_color_check(p->color_format, p->blend, (arg & 1u) != 0);
   if (err)
      return err;
   struct kh_obj *o;
   err = new_obj(c, p->id, KH_RENDER_PIPELINE, &o);
   if (err)
      return err;
   struct kosm_create_mesh_pipeline rec = *p;
   o->samples = p->raster_samples ? p->raster_samples : 1;
   o->pl = kosm_host_pipeline_mesh(c->host->pipelines, &rec,
                                   of ? of->mtl : NULL, mf->mtl,
                                   ff ? ff->mtl : NULL);
   return publish(c, o);
}

static uint32_t
create_compute_pipeline(struct kh_ctx *c,
                        const struct kosm_create_compute_pipeline *p)
{
   struct kh_obj *fn = kh_obj_get(c, p->function, KH_FUNCTION);
   if (!fn)
      return KOSM_ERR_ID;
   if (fn->fn_type && fn->fn_type != KH_FN_KERNEL) {
      kh_why(c, "function %u is of function type %u, not a kernel (3)",
             p->function, fn->fn_type);
      return KOSM_ERR_ID;
   }
   if (p->max_threads > 1024)
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, p->id, KH_COMPUTE_PIPELINE, &o);
   if (err)
      return err;
   struct kosm_create_compute_pipeline rec = *p;
   o->pl = kosm_host_pipeline_compute(c->host->pipelines, &rec, fn->mtl);
   return publish(c, o);
}

static mtl_stencil_descriptor *
stencil(const struct kosm_stencil_face *f)
{
   mtl_stencil_descriptor *s = mtl_new_stencil_descriptor();
   mtl_stencil_descriptor_set_stencil_failure_operation(s, f->fail);
   mtl_stencil_descriptor_set_depth_failure_operation(s, f->depth_fail);
   mtl_stencil_descriptor_set_depth_stencil_pass_operation(s, f->pass);
   mtl_stencil_descriptor_set_stencil_compare_function(s, f->compare);
   mtl_stencil_descriptor_set_read_mask(s, f->read_mask);
   mtl_stencil_descriptor_set_write_mask(s, f->write_mask);
   return s;
}

static bool
face_ok(const struct kosm_stencil_face *f)
{
   return f->fail <= 7 && f->depth_fail <= 7 && f->pass <= 7 &&
          f->compare <= 7 && !f->pad[0] && !f->pad[1];
}

static uint32_t
create_depth_stencil(struct kh_ctx *c, const struct kosm_create_depth_stencil *d,
                     uint32_t arg)
{
   if (arg & ~3u || d->pad[0] || d->pad[1])
      return KOSM_ERR_OP;
   if (d->depth_compare > 7 || d->depth_write > 1 || !face_ok(&d->front) ||
       !face_ok(&d->back))
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, d->id, KH_DEPTH_STENCIL, &o);
   if (err)
      return err;
   mtl_depth_stencil_descriptor *ds = mtl_new_depth_stencil_descriptor();
   mtl_depth_stencil_descriptor_set_depth_compare_function(ds,
                                                           d->depth_compare);
   mtl_depth_stencil_descriptor_set_depth_write_enabled(ds, d->depth_write);
   if (arg & 1) {
      mtl_stencil_descriptor *s = stencil(&d->front);
      mtl_depth_stencil_descriptor_set_front_face_stencil(ds, s);
      mtl_release(s);
   }
   if (arg & 2) {
      mtl_stencil_descriptor *s = stencil(&d->back);
      mtl_depth_stencil_descriptor_set_back_face_stencil(ds, s);
      mtl_release(s);
   }
   o->mtl = mtl_new_depth_stencil_state(c->host->device, ds);
   mtl_release(ds);
   return publish(c, o);
}

static uint32_t
create_argument_table(struct kh_ctx *c,
                      const struct kosm_create_argument_table *a,
                      uint32_t arg)
{
   if (a->max_buffers == 0 || a->max_buffers > 31 || arg > 128)
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, a->id, KH_ARG_TABLE, &o);
   if (err)
      return err;
   if (arg) {
      o->mtl = kh_x_arg_table(c->host->device, a->max_buffers, arg);
   } else {
      mtl_argument_table_descriptor *d = mtl_new_argument_table_descriptor();
      mtl_set_max_buffer_binding_count(d, a->max_buffers);
      o->mtl = mtl_new_argument_table(c->host->device, d);
      mtl_release(d);
   }
   o->max_buffers = a->max_buffers;
   o->max_textures = arg;
   if (!o->mtl) {
      free(o);
      return KOSM_ERR_NO_MEMORY;
   }
   return publish(c, o);
}

static uint32_t
create_heap(struct kh_ctx *c, const struct kosm_create_heap *hp, uint32_t arg)
{
   const bool sparse = hp->kind == KOSM_HEAP_SPARSE_BACKING;
   if ((sparse && !(c->host->dp->caps.features & KOSM_FEATURE_SPARSE_BUFFER_BIND)) ||
       arg || hp->kind > KOSM_HEAP_SPARSE_BACKING || hp->pad[0] || hp->pad[1])
      return KOSM_ERR_OP;
   uint64_t size = kosm_u64_get(hp->size);
   if (hp->kind == KOSM_HEAP_RANGE) {
      if (size == 0 || size > c->host->dp->caps.max_buffer_length ||
          (size & (KOSM_HOST_PAGE - 1)) || hp->storage_mode != 0)
         return KOSM_ERR_RANGE;
      struct kh_obj *o;
      uint32_t err = new_obj(c, hp->id, KH_HEAP, &o);
      if (err)
         return err;
      /* without addresses the heap still stands: a buffer over it then
       * answers KOSM_ERR_NO_MEMORY in its value */
      o->range = kh_range_new(size);
      o->size = size;
      c->ranges_made++;
      c->range_bytes_made += size;
      return publish(c, o);
   }
   if ((sparse && (hp->storage_mode != 2 || size % KOSM_SPARSE_PAGE)) ||
       size == 0 || size > (1ull << 30) ||
       (hp->storage_mode != 0 && hp->storage_mode != 2))
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, hp->id, KH_HEAP, &o);
   if (err)
      return err;
   o->sparse_heap_refs = sparse ? 1 : 0;
   o->mtl = kh_x_new_heap(c->host->device, size, hp->storage_mode, sparse);
   if (!o->mtl) {
      free(o);
      return KOSM_ERR_NO_MEMORY;
   }
   o->size = size;
   o->resident = 1;
   mtl_residency_set_add_allocation(c->residency, o->mtl);
   c->residency_dirty = true;
   return publish(c, o);
}

static uint32_t
create_as(struct kh_ctx *c, const struct kosm_create_as_storage *r)
{
   if (!r->bytes || r->bytes > c->host->dp->caps.max_buffer_length ||
       r->id >= c->values_count || !r->token_slot ||
       r->token_slot >= c->values_count || r->token_slot == r->id)
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, r->id, KH_ACCELERATION_STRUCTURE, &o);
   if (err)
      return err;
   o->as = calloc(1, sizeof(*o->as));
   if (!o->as) {
      free(o);
      return KOSM_ERR_NO_MEMORY;
   }

   atomic_init(&o->as->refs, 1);

   /* The ring thread issues tokens across all contexts of this device.
    * Reserve the last generation for the inactive-instance sentinel. */
   const uint64_t id_space = (uint64_t)KOSM_ID_MAX + 1;
   if (c->host->as_generation >= UINT64_MAX / id_space - 1) {
      kh_obj_release(o);
      return KOSM_ERR_LIMIT;
   }
   uint64_t token = ++c->host->as_generation * id_space + r->id;
   o->as->token = token;
   o->size = r->bytes;
   o->mtl = kh_x_new_as(c->host->device, r->bytes);
   uint64_t resource = o->mtl ? kh_x_as_id(o->mtl) : 0;
   if (resource) {
      mtl_residency_set_add_allocation(c->residency, o->mtl);
      c->residency_dirty = o->resident = true;
   }
   err = publish(c, o);
   uint32_t status = err ? err : resource ? KOSM_ERR_NONE : KOSM_ERR_NO_MEMORY;
   value_write(c, r->token_slot, r->serial, token, status);
   value_write(c, r->id, r->serial, resource, status);
   return err;
}

static uint32_t
create_buffer(struct kh_ctx *c, const struct kosm_create_buffer *b, uint32_t arg)
{
   const bool sparse = arg == KOSM_BUFFER_SPARSE;
   if (arg && (!sparse || !(c->host->dp->caps.features &
                           KOSM_FEATURE_SPARSE_BUFFER_BIND)))
      return KOSM_ERR_OP;
   if (b->id >= c->values_count)
      return KOSM_ERR_ID;
   uint64_t offset = kosm_u64_get(b->offset);
   uint64_t size = kosm_u64_get(b->size);
   if (size == 0 || size > c->host->dp->caps.max_buffer_length ||
       (b->options & ~0x121u))
      return KOSM_ERR_RANGE;
   struct kh_obj *hp = NULL;
   bool over_range = false;
   if (sparse) {
      hp = kh_obj_get(c, b->heap_id, KH_HEAP);
      if (!hp || !hp->sparse_heap_refs)
         return KOSM_ERR_ID;
      if (offset || b->options != 0x20 || size % KOSM_SPARSE_PAGE)
         return KOSM_ERR_RANGE;
   } else if (b->heap_id) {
      hp = kh_obj_get(c, b->heap_id, KH_HEAP);
      if (!hp || hp->sparse_heap_refs)
         return KOSM_ERR_ID;
      over_range = !hp->mtl;
      if (offset > hp->size || size > hp->size - offset)
         return KOSM_ERR_REGION;
      if (over_range && ((offset | size) & (KOSM_HOST_PAGE - 1)))
         return KOSM_ERR_RANGE;
   } else if (offset) {
      return KOSM_ERR_RANGE;
   }
   struct kh_obj *o;
   uint32_t err = new_obj(c, b->id, KH_BUFFER, &o);
   if (err)
      return err;
   if (sparse) {
      o->sparse_pages = calloc(size / KOSM_SPARSE_PAGE, sizeof(*o->sparse_pages));
      if (o->sparse_pages)
         o->mtl = kh_x_new_sparse_buffer(c->host->device, size);
      hp->sparse_heap_refs++;
      o->sparse_heap = hp;
   } else if (over_range) {
      struct kh_range *r = hp->range;
      if (r) {
         atomic_fetch_add(&r->refs, 1);
         o->mtl = kh_x_buffer_over(c->host->device, r->ptr + offset, size,
                                   kh_range_unref, r);
         if (!o->mtl)
            kh_range_unref(r);
      }
   } else {
      o->mtl = kh_x_new_buffer(c->host->device, hp ? hp->mtl : NULL,
                               offset, size, b->options);
   }
   uint64_t gpu = o->mtl ? mtl_buffer_get_gpu_address(o->mtl) : 0;
   uint32_t status = o->mtl ? KOSM_ERR_NONE : KOSM_ERR_NO_MEMORY;
   if (o->mtl) {
      o->gpu = gpu;
      o->size = size;
      if (!buf_range_add(c, o)) {
         kh_obj_release(o);
         return KOSM_ERR_NO_MEMORY;
      }
      if (!hp || over_range || sparse) {
         c->buffers_made++;
         c->buffer_bytes_made += size;
         if (over_range) {
            c->range_buffers_made++;
            c->range_buffer_bytes_made += size;
         }
         o->resident = 1;
         mtl_residency_set_add_allocation(c->residency, o->mtl);
         c->residency_dirty = true;
      }
   }
   err = publish(c, o);
   value_write(c, b->id, b->serial, gpu, err ? err : status);
   return err;
}

struct kh_event_target {
   struct kh_ctx *ctx;
   uint32_t slot;
};

void
kh_event_reached(void *target, uint64_t value)
{
   struct kh_event_target *t = target;
   struct kh_ctx *c = t->ctx;
   _Atomic uint64_t *slot =
      (_Atomic uint64_t *)(c->block + c->events_offset) + t->slot;
   uint64_t old = atomic_load_explicit(slot, memory_order_relaxed);
   while (old < value &&
          !atomic_compare_exchange_weak_explicit(slot, &old, value,
                                                 memory_order_release,
                                                 memory_order_relaxed))
      ;
   atomic_fetch_add_explicit((_Atomic uint64_t *)&c->kctx->events_seq, 1,
                             memory_order_release);
   kh_maybe_irq(c, KOSM_WAIT_EVENT);
}

static uint32_t
create_sync(struct kh_ctx *c, const struct kosm_create_sync *s, uint32_t arg)
{
   if (arg > KOSM_SYNC_SHARED_EVENT || s->pad)
      return KOSM_ERR_OP;
   if (arg != KOSM_SYNC_SHARED_EVENT && (s->slot || s->initial.lo || s->initial.hi))
      return KOSM_ERR_OP;
   if (arg == KOSM_SYNC_SHARED_EVENT && s->slot >= c->events_count)
      return KOSM_ERR_RANGE;
   static const uint32_t kinds[] = {KH_FENCE, KH_EVENT, KH_SHARED_EVENT};
   struct kh_obj *o;
   uint32_t err = new_obj(c, s->id, kinds[arg], &o);
   if (err)
      return err;
   void *dev = c->host->device;
   if (arg == KOSM_SYNC_FENCE) {
      o->mtl = mtl_new_fence(dev);
   } else if (arg == KOSM_SYNC_EVENT) {
      o->mtl = mtl_new_event(dev);
   } else {
      o->mtl = mtl_new_shared_event(dev);
      o->slot = s->slot;
      if (o->mtl) {
         uint64_t initial = kosm_u64_get(s->initial);
         mtl_shared_event_set_signaled_value(o->mtl, initial);
         struct kh_event_target *t = malloc(sizeof(*t));
         if (t) {
            t->ctx = c;
            t->slot = s->slot;
            o->listener_ctx = kh_x_listen(o->mtl, t);
            if (!o->listener_ctx)
               free(t);
         }
         kh_event_reached(&(struct kh_event_target){c, s->slot}, initial);
      }
   }
   if (!o->mtl) {
      kh_obj_release(o);
      return KOSM_ERR_NO_MEMORY;
   }
   return publish(c, o);
}

static uint32_t
create_counter_heap(struct kh_ctx *c, const struct kosm_create_counter_heap *p,
                    uint32_t arg)
{
   if (arg || p->pad)
      return KOSM_ERR_OP;
   if (p->count == 0 || p->count > 65536u)
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, p->id, KH_COUNTER_HEAP, &o);
   if (err)
      return err;
   o->mtl = kh_x_new_counter_heap(c->host->device, p->count);
   if (!o->mtl) {
      kh_obj_release(o);
      return KOSM_ERR_NO_MEMORY;
   }
   o->width = p->count;
   return publish(c, o);
}

static uint32_t
destroy(struct kh_ctx *c, const uint32_t *rec, uint32_t words, uint32_t arg)
{
   if (arg == 0 || arg > 250 || words != 1 + arg)
      return KOSM_ERR_OP;
   for (uint32_t i = 0; i < arg; i++) {
      uint32_t id = rec[1 + i];
      struct kh_obj *o = kh_obj_get(c, id, KH_NONE);
      if (!o)
         return KOSM_ERR_ID;
      obj_put(c, id, NULL);
      kh_bury(c, o, NULL, 0);
   }
   return KOSM_ERR_NONE;
}

static uint32_t
hand(struct kh_ctx *c, uint32_t queue, struct kh_work *w)
{
   struct kh_queue *q = &c->q[queue];
   if (!kh_queue_start(c, queue)) {
      free(w);
      return KOSM_ERR_NO_MEMORY;
   }
   w->t_handed = mach_absolute_time();
   pthread_mutex_lock(&c->compl_lock);
   if (w->op == KOSM_OP_COMMIT)
      q->handed = w->commit_no;
   c->pending_pos[queue] = w->ring_end;
   pthread_mutex_unlock(&c->compl_lock);
   pthread_mutex_lock(&q->lock);
   if (q->tail)
      q->tail->next = w;
   else
      q->head = w;
   q->tail = w;
   pthread_cond_signal(&q->cond);
   pthread_mutex_unlock(&q->lock);
   return KOSM_ERR_NONE;
}

static uint32_t
commit(struct kh_ctx *c, const uint32_t *rec, uint32_t words, uint32_t arg,
       uint64_t end)
{
   const struct kosm_commit *cm = (const void *)rec;
   uint32_t queue = arg & 0xf, count = ((arg >> 4) & 0xf) + 1;
   uint32_t flags = arg >> 8;
   const bool sparse = flags & KOSM_COMMIT_SPARSE_BUFFER;
   const uint32_t payload_words = sparse ? KOSM_WORDS(struct kosm_sparse_buffer_range)
                                         : 2 * count;
   if (words != KOSM_WORDS(*cm) + payload_words || cm->pad ||
       (flags & ~(KOSM_COMMIT_FEEDBACK | KOSM_COMMIT_SPARSE_BUFFER)))
      return KOSM_ERR_OP;
   if (sparse && (count != 1 ||
                  !(c->host->dp->caps.features & KOSM_FEATURE_SPARSE_BUFFER_BIND)))
      return KOSM_ERR_OP;
   if (queue >= c->queues)
      return KOSM_ERR_RANGE;
   uint64_t no = kosm_u64_get(cm->commit_no);
   if (no != c->q[queue].handed + 1)
      return KOSM_ERR_RANGE;
   struct kh_work *w = calloc(1, sizeof(*w));
   if (!w)
      return KOSM_ERR_NO_MEMORY;
   w->op = KOSM_OP_COMMIT;
   w->count = count;
   w->flags = flags;
   w->commit_no = no;
   w->ring_end = end;
   if (sparse) {
      memcpy(&w->bind, cm + 1, sizeof(w->bind));
      struct kh_obj *b = kh_obj_get(c, w->bind.buffer, KH_BUFFER);
      if (!b || !b->mtl || !b->sparse_heap) {
         free(w);
         return KOSM_ERR_ID;
      }
      uint64_t buffer_end = (uint64_t)w->bind.first_page + w->bind.page_count;
      uint64_t heap_end = (uint64_t)w->bind.heap_page + w->bind.page_count;
      if (!w->bind.page_count || buffer_end > b->size / KOSM_SPARSE_PAGE ||
          (w->bind.heap_page != KOSM_SPARSE_UNMAP &&
           heap_end > b->sparse_heap->size / KOSM_SPARSE_PAGE)) {
         free(w);
         return KOSM_ERR_RANGE;
      }
      w->sparse_buffer = b;
   } else {
      memcpy(w->chunk, cm + 1, count * sizeof(struct kosm_ref));
   }
   if (c->residency_dirty) {
      mtl_residency_set_commit(c->residency);
      c->residency_dirty = false;
   }
   uint32_t err = hand(c, queue, w);
   if (err)
      return err;
   atomic_fetch_add(&c->host->st.commits, 1);
   return KOSM_ERR_NONE;
}

static uint32_t
queue_event(struct kh_ctx *c, const struct kosm_queue_event *e, uint32_t op,
            uint32_t arg, uint64_t end)
{
   if (arg >= c->queues)
      return arg & ~0xfu ? KOSM_ERR_OP : KOSM_ERR_RANGE;
   struct kh_obj *ev = NULL;
   if (op == KOSM_OP_QUEUE_WAIT_GATE) {
      if (e->event >= c->events_count)
         return KOSM_ERR_RANGE;
   } else {
      ev = kh_obj_get(c, e->event, KH_NONE);
      if (!ev || (ev->kind != KH_EVENT && ev->kind != KH_SHARED_EVENT))
         return KOSM_ERR_ID;
   }
   struct kh_work *w = calloc(1, sizeof(*w));
   if (!w)
      return KOSM_ERR_NO_MEMORY;
   w->op = op;
   w->event = ev;
   w->gate_slot = e->event;
   w->value = kosm_u64_get(e->value);
   w->ring_end = end;
   /* an event destroyed later is buried behind this queue's handed commit;
    * the work holds it only until it is encoded, which comes first */
   return hand(c, arg, w);
}

static uint32_t
event_set(struct kh_ctx *c, const struct kosm_event_set *e, uint32_t arg)
{
   if (arg)
      return KOSM_ERR_OP;
   struct kh_obj *ev = kh_obj_get(c, e->event, KH_SHARED_EVENT);
   if (!ev)
      return KOSM_ERR_ID;
   uint64_t v = kosm_u64_get(e->value);
   mtl_shared_event_set_signaled_value(ev->mtl, v);
   struct kh_event_target t = {c, ev->slot};
   kh_event_reached(&t, v);
   return KOSM_ERR_NONE;
}

#define FIXED(type)                                                          \
   do {                                                                      \
      if (words != KOSM_WORDS(type)) {                                        \
         kh_why(c, "%u words, not %u", words, (uint32_t)KOSM_WORDS(type));    \
         return KOSM_ERR_OP;                                                  \
      }                                                                      \
   } while (0)

/* a refused ring record's key fields, for its one line. Texture and
 * view records by name (the parent's too), others as their first words. */
void
kh_describe(struct kh_ctx *c, const uint32_t *rec, uint32_t words, char *out,
            size_t size)
{
   const uint32_t op = kosm_hdr_op(rec[0]);
   if (op == KOSM_OP_CREATE_TEXTURE && words == KOSM_WORDS(struct kosm_create_texture)) {
      const struct kosm_create_texture *t = (const void *)rec;
      snprintf(out, size,
               "CREATE_TEXTURE id %u type %u format %u %ux%ux%u layers %u "
               "levels %u samples %u usage 0x%x flags 0x%x memory %u+%u stride %u",
               t->id, t->type, t->pixel_format, t->width, t->height, t->depth,
               t->layers, t->levels, t->samples, t->usage, t->flags,
               t->memory.region, t->memory.offset, t->linear_stride);
      return;
   }
   if (op == KOSM_OP_CREATE_VIEW && words == KOSM_WORDS(struct kosm_create_view)) {
      const struct kosm_create_view *v = (const void *)rec;
      const struct kh_obj *p = kh_obj_get(c, v->texture, KH_TEXTURE);
      int n = snprintf(out, size,
                       "CREATE_VIEW id %u of %u view type %u format %u samples %u "
                       "levels %u+%u layers %u+%u flags 0x%x",
                       v->id, v->texture, v->view_type, v->pixel_format, v->samples,
                       v->base_level, v->num_levels, v->base_layer, v->num_layers,
                       v->flags);
      if (p && n > 0 && (size_t)n < size)
         snprintf(out + n, size - n,
                  " (parent type %u format %u %ux%ux%u layers %u levels %u samples %u)",
                  p->type, p->format, p->width, p->height, p->depth, p->layers,
                  p->levels, p->samples);
      return;
   }
   int n = snprintf(out, size, "words %u:", words);
   for (uint32_t i = 1; i < words && i < 12 && n > 0 && (size_t)n < size; i++)
      n += snprintf(out + n, size - n, " 0x%x", rec[i]);
   if (words > 12 && n > 0 && (size_t)n < size)
      snprintf(out + n, size - n, " ...");
}

uint32_t
kh_decode_ring(struct kh_ctx *c, const uint32_t *rec, uint32_t words,
               uint64_t pos)
{
   uint32_t op = kosm_hdr_op(rec[0]), arg = kosm_hdr_arg(rec[0]);
   uint64_t end = pos + words * 4ull;
   c->why[0] = 0;
   switch (op) {
   case KOSM_OP_CREATE_TEXTURE:
      FIXED(struct kosm_create_texture);
      if (arg)
         return KOSM_ERR_OP;
      return create_texture(c, (const void *)rec);
   case KOSM_OP_CREATE_VIEW:
      FIXED(struct kosm_create_view);
      if (arg)
         return KOSM_ERR_OP;
      return create_view(c, (const void *)rec);
   case KOSM_OP_CREATE_SAMPLER:
      FIXED(struct kosm_create_sampler);
      if (arg)
         return KOSM_ERR_OP;
      return create_sampler(c, (const void *)rec);
   case KOSM_OP_CREATE_LIBRARY:
      FIXED(struct kosm_create_library);
      return create_library(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_FUNCTION:
      if (arg)
         return KOSM_ERR_OP;
      return create_function(c, rec, words);
   case KOSM_OP_CREATE_RENDER_PIPELINE:
      FIXED(struct kosm_create_render_pipeline);
      return create_render_pipeline(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_MESH_PIPELINE:
      FIXED(struct kosm_create_mesh_pipeline);
      return create_mesh_pipeline(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_COUNTER_HEAP:
      FIXED(struct kosm_create_counter_heap);
      return create_counter_heap(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_COMPUTE_PIPELINE:
      FIXED(struct kosm_create_compute_pipeline);
      if (arg)
         return KOSM_ERR_OP;
      return create_compute_pipeline(c, (const void *)rec);
   case KOSM_OP_CREATE_DEPTH_STENCIL:
      FIXED(struct kosm_create_depth_stencil);
      return create_depth_stencil(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_ARGUMENT_TABLE:
      FIXED(struct kosm_create_argument_table);
      return create_argument_table(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_SYNC:
      FIXED(struct kosm_create_sync);
      return create_sync(c, (const void *)rec, arg);
   case KOSM_OP_QUERY_AS_SIZES: {
      FIXED(struct kosm_query_geometry_sizes);
      const struct kosm_query_geometry_sizes *r = (const void *)rec;
      if (!(c->host->dp->caps.features & KOSM_FEATURE_RAY_QUERY) || arg > KOSM_AS_BOXES)
         return KOSM_ERR_OP;
      if (r->slot >= c->values_count || r->count > KOSM_AS_MAX_COUNT)
         return KOSM_ERR_RANGE;
      uint64_t sizes = kh_x_geometry_sizes(c->host->device, arg, r->count);
      value_write(c, r->slot, r->serial, sizes, sizes ? KOSM_ERR_NONE : KOSM_ERR_RANGE);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_CREATE_AS:
      FIXED(struct kosm_create_as_storage);
      if (arg || !(c->host->dp->caps.features & KOSM_FEATURE_RAY_QUERY))
         return KOSM_ERR_OP;
      return create_as(c, (const void *)rec);
   case KOSM_OP_CREATE_HEAP:
      FIXED(struct kosm_create_heap);
      return create_heap(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_BUFFER:
      FIXED(struct kosm_create_buffer);
      return create_buffer(c, (const void *)rec, arg);
   case KOSM_OP_DESTROY:
      return destroy(c, rec, words, arg);
   case KOSM_OP_COMMIT:
      return commit(c, rec, words, arg, end);
   case KOSM_OP_QUEUE_SIGNAL:
   case KOSM_OP_QUEUE_WAIT:
   case KOSM_OP_QUEUE_WAIT_GATE:
      FIXED(struct kosm_queue_event);
      return queue_event(c, (const void *)rec, op, arg, end);
   case KOSM_OP_EVENT_SET:
      FIXED(struct kosm_event_set);
      return event_set(c, (const void *)rec, arg);
   default:
      /* planned (counter heaps, texture read/write, capture, chunks
       * ready), kernel or stream ops here, 0x80..0xff: refused */
      return KOSM_ERR_OP;
   }
}

/* ------------------------------------------------------------------------
 * Streams (encode threads)
 * ------------------------------------------------------------------------ */

#define MAX_TABLES 8u

struct kh_stream {
   struct kh_ctx *c;
   struct kh_region *r;               /* current chunk's region */
   uint64_t pos;                      /* in it */
   uint32_t chunks;
   struct kh_region *mesh_region;
   uint64_t mesh_pos, mesh_bytes;
   uint32_t mesh_left;
   uint32_t rec[256];                 /* the copy of the current record */
   uint32_t words;
   char why[96];                      /* the check that failed, if it says */
   /* encoder state */
   struct kh_batch *batch;
   void *cmd;
   void *enc;
   uint32_t enc_kind;                 /* 0 none, 1 render, 2 compute */
   uint32_t rt_width, rt_height;
   uint32_t rt_samples;               /* the pass's raster sample count */
   struct kh_obj *render_pipeline, *compute_pipeline;
   bool render_pipeline_set, compute_pipeline_set;
   bool skip_draws;
   uint32_t compute_max_threads;      /* the set pipeline's */
   bool said_threads;
   struct kh_obj *cur_table;
   struct {
      struct kh_obj *table;
      uint64_t last[31];
      uint32_t set;                    /* bit per binding */
   } tables[MAX_TABLES];
   uint32_t tables_used;
   uint64_t index_addr[4], index_len[4];
   uint32_t index_set;
   uint64_t records;
   struct kh_region *vis;             /* the pass's visibility region (1.3) */
   uint32_t vis_region;               /* visibility region/buffer id (1.4) */
   struct kh_region *addr_hit;        /* last region an address fell in */
   /* late barriers */
   struct kh_queue *q;
   uint32_t held_after, held_before;  /* this encoder's held STAGES barrier */
};

/* Late barriers. kk ends every encoder with barrierAfterStages(ALL, ALL); on
 * AGX that producer barrier makes a render pass's endEncoding add a compute
 * encoder of its own (encodeSyncCompute...), one more GPU command a pass.
 * When such a barrier is an encoder's last record, it is held and put on the
 * queue's next encoder as barrierAfterQueueStages with the same stages; the
 * consumer barrier adds no encoder. Same order: every later encoder of the
 * queue waits for this one through the chain. The switch: late_barrier(). */

/* A switch of the helper: an environment variable (else deflt), which a
 * switch file holding a number overrides, read again at most every 250 ms,
 * for an A/B inside one running game: the variable file_env names it, or,
 * when neither variable is set (the app passes no environment to its
 * helper), ~/Library/Application Support/Guesthouse/kosm/<name>. */
struct kh_switch {
   const char *env, *file_env, *name;
   int deflt;
   _Atomic int v;                     /* -1: not read yet */
   _Atomic uint64_t next_ns;
   const char *file;
   char path[1024];
};

static int
switch_value(struct kh_switch *sw)
{
   int now = atomic_load_explicit(&sw->v, memory_order_relaxed);
   if (now < 0) {
      const char *e = getenv(sw->env);
      sw->file = getenv(sw->file_env);
      if (!e && !sw->file && getenv("HOME")) {
         snprintf(sw->path, sizeof(sw->path),
                  "%s/Library/Application Support/Guesthouse/kosm/%s",
                  getenv("HOME"), sw->name);
         sw->file = sw->path;
      }
      now = e ? atoi(e) : sw->deflt;
      if (now < 0)
         now = 0;
      atomic_store(&sw->v, now);
   }
   if (sw->file && *sw->file) {
      uint64_t t = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
      if (t >= atomic_load_explicit(&sw->next_ns, memory_order_relaxed)) {
         atomic_store(&sw->next_ns, t + 250000000ull);
         FILE *f = fopen(sw->file, "r");
         if (f) {
            int x = 0;
            if (fscanf(f, "%d", &x) == 1)
               atomic_store(&sw->v, now = x > 0 ? x : 0);
            fclose(f);
         }
      }
   }
   return now;
}

/* On unless GUESTHOUSE_KOSM_LATE_BARRIER=0; switch file
 * GUESTHOUSE_KOSM_LATE_BARRIER_FILE or kosm/late-barrier (0 or 1). */
static int
late_barrier(void)
{
   static struct kh_switch sw = {"GUESTHOUSE_KOSM_LATE_BARRIER",
                                 "GUESTHOUSE_KOSM_LATE_BARRIER_FILE",
                                 "late-barrier", 1, -1};
   return switch_value(&sw) > 0;
}

static void
held_flush(struct kh_stream *s)
{
   if (s->held_after && s->enc)
      mtl_barrier_after_stages(s->enc, s->held_after, s->held_before);
   s->held_after = s->held_before = 0;
}

/* The late barrier's stages. kk's barrier names every stage Metal has, on
 * both sides. The helper encodes four: a render encoder has vertex and
 * fragment work, a compute encoder dispatches and blits (copies, fills,
 * mipmaps); no pipeline here has tile, object or mesh functions, and
 * nothing maps sparse pages, builds acceleration structures or runs
 * networks. With the switch on, the queue barrier waits for those four
 * stages of the encoders before it and holds back the stages its own
 * encoder has: the same order between all work there is, said with fewer
 * stages. Metal's cost for the barrier follows the stages named.
 *
 * Measured 2026-12-06 in Counter-Strike 2 (one match, the camera fixed,
 * three windows of each in turn): the helper's CPU an image 5.73 -> 4.97 ms
 * (-13 %; 5.63, 5.75, 5.81 against 4.89, 5.07, 4.94), of it Metal's
 * submission threads 2.81 -> 2.14 ms and 16.7 -> 9.4 million instructions
 * an image; 136 -> 141 images a second. On the Mac alone, with the encoders
 * of one second of that game (11567 render passes, 1699 compute encoders)
 * encoded again by a Metal 4 program: kernel CPU an encoder 35.5 to 39.5 us
 * with all stages, 29.4 to 31.3 us with these, 26.5 us with no barrier.
 *
 * Checked 2026-12-06 against all stages, in one boot, this and
 * enc_barriers() off against both on: 2221 dEQP-VK cases (render pass
 * draws, image clearing, multisample and render_to_image pipelines,
 * occlusion queries, synchronization2 barriers and events, compute, copies
 * and blits, fill and update, buffer markers, pipeline barriers) with the
 * same result case by case; a scene against its reference; the game's
 * picture and a desktop on this way (KWin, Xwayland, vkcube) the same.
 *
 * On unless GUESTHOUSE_KOSM_BARRIER_STAGES=0; switch file
 * GUESTHOUSE_KOSM_BARRIER_STAGES_FILE or kosm/barrier-stages (0 or 1). */
#define KH_STAGES_RENDER  ((uint32_t)(MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT |   \
                                      MTL_STAGE_OBJECTS | MTL_STAGE_MESH))
#define KH_STAGES_COMPUTE ((uint32_t)(MTL_STAGE_DISPATCH | MTL_STAGE_BLIT))
/* every stage of a render and of a compute encoder, as Metal's validation
 * names them for an encoder barrier */
#define KH_STAGES_RENDER_ALL                                                 \
   ((uint32_t)(MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT | MTL_STAGE_TILE |       \
               MTL_STAGE_OBJECTS | MTL_STAGE_MESH))
#define KH_STAGES_COMPUTE_ALL                                                \
   ((uint32_t)(MTL_STAGE_DISPATCH | MTL_STAGE_BLIT |                          \
               MTL_STAGE_ACCELERATION_STRUCTURE))

static int
barrier_stages(void)
{
   static struct kh_switch sw = {"GUESTHOUSE_KOSM_BARRIER_STAGES",
                                 "GUESTHOUSE_KOSM_BARRIER_STAGES_FILE",
                                 "barrier-stages", 1, -1};
   return switch_value(&sw) > 0;
}

/* kind: 1 a render encoder, 2 a compute encoder (as s->enc_kind) */
static void
pend_take(struct kh_stream *s, uint32_t kind)
{
   if (s->q && s->q->pend_after && s->enc) {
      uint32_t after = s->q->pend_after, before = s->q->pend_before;
      const bool few = barrier_stages();
      if (few) {
         uint32_t compute = KH_STAGES_COMPUTE;
         if (s->c->host->dp->caps.features & KOSM_FEATURE_RAY_QUERY)
            compute |= MTL_STAGE_ACCELERATION_STRUCTURE;
         after &= KH_STAGES_RENDER | compute;
         before &= kind == 1 ? KH_STAGES_RENDER : compute;
      }
      /* with none of its stages left there is nothing to order */
      if (!few || (after && before))
         mtl_barrier_after_queue_stages(s->enc, after, before);
      s->q->pend_after = s->q->pend_before = 0;
   }
}

/* An indirect argument address (1.3): inside one of the context's regions
 * with room for bytes, 4-byte aligned. 0 or KOSM_ERR_REGION. */
static uint32_t
addr_resolve(struct kh_stream *s, uint64_t addr, uint64_t bytes, void **buffer)
{
   if (addr & 3)
      return KOSM_ERR_RANGE;
   struct kh_region *r = s->addr_hit;
   if (r && addr >= r->gpu && bytes <= r->size && addr - r->gpu <= r->size - bytes) {
      if (buffer)
         *buffer = r->buffer;
      return KOSM_ERR_NONE;
   }
   for (uint32_t i = 0; i < s->c->regions_count; i++) {
      r = kh_region_get(s->c, i);
      if (r && r->buffer && r->gpu && addr >= r->gpu && bytes <= r->size &&
          addr - r->gpu <= r->size - bytes) {
         s->addr_hit = r;
         if (buffer)
            *buffer = r->buffer;
         return KOSM_ERR_NONE;
      }
   }
   pthread_mutex_lock(&s->c->buf_lock);
   for (uint32_t i = 0; i < s->c->buf_count; i++) {
      struct kh_buf_range b = s->c->bufs[i];
      if (addr >= b.gpu && bytes <= b.size && addr - b.gpu <= b.size - bytes) {
         if (buffer) {
            /* The range can outlive its table entry until older commits
             * finish. Resolve the live allocation, including after ID reuse. */
            if (kh_obj_get(s->c, b.obj->id, KH_BUFFER) != b.obj)
               continue;
            *buffer = b.obj->mtl;
         }
         pthread_mutex_unlock(&s->c->buf_lock);
         return KOSM_ERR_NONE;
      }
   }
   pthread_mutex_unlock(&s->c->buf_lock);
   return KOSM_ERR_REGION;
}

static uint32_t
addr_check(struct kh_stream *s, uint64_t addr, uint64_t bytes)
{
   return addr_resolve(s, addr, bytes, NULL);
}

/* Copy the next record into s->rec: header read once, length checked
 * against the region, the bytes copied, the copied header compared. */
static uint32_t
stream_next(struct kh_stream *s)
{
   struct kh_region *r = s->r;
   if (s->pos + 4 > r->size)
      return KOSM_ERR_STREAM;
   uint32_t h0 = *(volatile uint32_t *)(r->ptr + s->pos);
   uint32_t words = kosm_hdr_words(h0);
   if (words == 0 || s->pos + words * 4ull > r->size)
      return KOSM_ERR_STREAM;
   memcpy(s->rec, r->ptr + s->pos, words * 4u);
   if (s->rec[0] != h0)
      return KOSM_ERR_STREAM; /* changed while we read it */
   s->words = words;
   if (s->mesh_left) {
      s->mesh_bytes += words * 4u;
      if (s->mesh_bytes > KOSM_MAX_STREAM_CHUNKS * 65536ull)
         return KOSM_ERR_LIMIT;
   }
   s->pos += words * 4u;
   s->records++;
   return KOSM_ERR_NONE;
}

static uint32_t
stream_at(struct kh_stream *s, struct kosm_ref ref)
{
   struct kh_region *r = kh_region_get(s->c, ref.region);
   if (!r || !(r->flags & KOSM_REGION_STREAMS) || (ref.offset & 3) ||
       ref.offset >= r->size)
      return KOSM_ERR_STREAM;
   if (++s->chunks > KOSM_MAX_STREAM_CHUNKS)
      return KOSM_ERR_STREAM;
   s->r = r;
   s->pos = ref.offset;
   return KOSM_ERR_NONE;
}

static uint64_t *
table_last(struct kh_stream *s, struct kh_obj *t)
{
   for (uint32_t i = 0; i < s->tables_used; i++)
      if (s->tables[i].table == t)
         return s->tables[i].last;
   if (s->tables_used == MAX_TABLES)
      return NULL;
   uint32_t i = s->tables_used++;
   s->tables[i].table = t;
   s->tables[i].set = 0;
   return s->tables[i].last;
}

static uint32_t *
table_set_mask(struct kh_stream *s, struct kh_obj *t)
{
   for (uint32_t i = 0; i < s->tables_used; i++)
      if (s->tables[i].table == t)
         return &s->tables[i].set;
   return NULL;
}

static void
end_encoder(struct kh_stream *s)
{
   if (s->held_after && s->q) {
      s->q->pend_after |= s->held_after;
      s->q->pend_before |= s->held_before;
   }
   s->held_after = s->held_before = 0;
   if (s->enc) {
      mtl_end_encoding(s->enc);
      mtl_release(s->enc);
   }
   s->enc = NULL;
   s->enc_kind = 0;
   s->vis = NULL;
   s->vis_region = 0;
   s->render_pipeline_set = s->compute_pipeline_set = false;
}

static uint32_t
texture_target(struct kh_ctx *c, uint32_t id, uint32_t level, uint32_t slice,
               struct kh_obj **out)
{
   struct kh_obj *t = kh_obj_get(c, id, KH_TEXTURE);
   if (!t || !t->mtl)
      return KOSM_ERR_ID;
   uint32_t slices = t->type == MTL_TEXTURE_TYPE_3D ? t->depth : t->layers;
   if (t->type == MTL_TEXTURE_TYPE_CUBE || t->type == MTL_TEXTURE_TYPE_CUBE_ARRAY)
      slices *= 6;
   if (level >= t->levels || slice >= slices)
      return KOSM_ERR_RANGE;
   *out = t;
   return KOSM_ERR_NONE;
}

/* Where Metal finds a texture object's level and slice: a 3D
 * texture's slice is a depth plane (Metal's slice is 0 there), and a planes
 * view (create_view) names its 3D texture's planes and levels from its base.
 * true when the texture is 3D in Metal; *plane is the depth plane then. */
static bool
tex_plane(const struct kh_obj *t, uint32_t *level, uint32_t *slice,
          uint32_t *plane)
{
   *plane = 0;
   if (t->planes) {
      *level += t->level_base;
      *plane = t->plane_base + *slice;
      *slice = 0;
      return true;
   }
   if (t->type == MTL_TEXTURE_TYPE_3D) {
      *plane = *slice;
      *slice = 0;
      return true;
   }
   return false;
}

/* An attachment (or resolve) texture against the pass: the render
 * area inside its level, the layers inside its slices. */
static uint32_t
att_fits(const struct kh_obj *t, uint32_t level,
         const struct kosm_s_render_begin *b)
{
   if (minify(t->width, level) < b->width || minify(t->height, level) < b->height)
      return KOSM_ERR_RANGE;
   if (b->layers > 1 && b->layers > tex_slices(t))
      return KOSM_ERR_RANGE;
   return KOSM_ERR_NONE;
}

static uint32_t
att_setup(struct kh_stream *s, mtl_render_pass_attachment_descriptor *d,
          const struct kosm_attachment *a, bool depth_stencil,
          const struct kosm_s_render_begin *b, uint32_t *samples)
{
   struct kh_obj *t, *rt;
   uint32_t err = texture_target(s->c, a->texture, a->level, a->slice, &t);
   if (err)
      return err;
   err = att_fits(t, a->level, b);
   if (err)
      return err;
   /* every attachment of a pass has one sample count */
   if (*samples && *samples != t->samples)
      return KOSM_ERR_RANGE;
   *samples = t->samples;
   uint32_t load = (a->actions >> KOSM_ATT_LOAD_SHIFT) & 3;
   uint32_t store = (a->actions >> KOSM_ATT_STORE_SHIFT) & 7;
   if (load > 2 || store > 5 || (a->actions & 0x80))
      return KOSM_ERR_RANGE;
   mtl_render_pass_attachment_descriptor_set_texture(d, t->mtl);
   {
      uint32_t level = a->level, slice = a->slice, plane;
      if (tex_plane(t, &level, &slice, &plane))
         kosm_host_attachment_depth_plane(d, plane, false);
      mtl_render_pass_attachment_descriptor_set_level(d, level);
      mtl_render_pass_attachment_descriptor_set_slice(d, slice);
   }
   mtl_render_pass_attachment_descriptor_set_load_action(d, load);
   mtl_render_pass_attachment_descriptor_set_store_action(d, store);
   if (a->actions & KOSM_ATT_RESOLVE) {
      err = texture_target(s->c, a->resolve_texture, a->resolve_level,
                           a->resolve_slice, &rt);
      if (err)
         return err;
      if (a->resolve_filter > (depth_stencil ? 2u : 0u))
         return KOSM_ERR_RANGE;
      /* a resolve: multisampled into one sample, the same format, the
       * render area and layers inside the resolve level */
      if (t->samples < 2 || rt->samples != 1 || ms_type(rt->type) ||
          rt->format != t->format || att_fits(rt, a->resolve_level, b))
         return KOSM_ERR_RANGE;
      mtl_render_pass_attachment_descriptor_set_resolve_texture(d, rt->mtl);
      uint32_t level = a->resolve_level, slice = a->resolve_slice, plane;
      if (tex_plane(rt, &level, &slice, &plane))
         kosm_host_attachment_depth_plane(d, plane, true);
      mtl_render_pass_attachment_descriptor_set_resolve_level(d, level);
      mtl_render_pass_attachment_descriptor_set_resolve_slice(d, slice);
   } else if (a->resolve_texture || a->resolve_level || a->resolve_slice ||
              a->resolve_filter) {
      return KOSM_ERR_OP;
   }
   return KOSM_ERR_NONE;
}

static uint32_t
render_begin(struct kh_stream *s)
{
   const struct kosm_s_render_begin *b = (const void *)s->rec;
   uint32_t arg = kosm_hdr_arg(s->rec[0]);
   uint32_t color_mask = arg & 0xff;
   bool has_depth = arg & (1u << 8), has_stencil = arg & (1u << 9);
   bool vis = arg & (1u << 10);
   uint32_t positions = arg >> 11;
   if (s->enc || b->pad ||
       (!vis && (b->visibility.region || b->visibility.offset)))
      return s->enc ? KOSM_ERR_STREAM : KOSM_ERR_OP;
   /* KosmicKrisp names its device's occlusion buffer in every pass: the
    * pass's visibility buffer is that whole region, and S_VISIBILITY_MODE
    * (1.3) names each result's place in it. 1.4 also allows KH_BUFFER. */
   struct kh_region *vr = NULL;
   void *vis_buf = NULL;
   if (vis) {
      if (!buf_ref_check(s->c, b->visibility, 8, &vis_buf))
         return KOSM_ERR_REGION;
      if (!(b->visibility.region & KOSM_REF_BUFFER_BIT))
         vr = kh_region_get(s->c, b->visibility.region);
   }
   uint32_t n = (uint32_t)__builtin_popcount(color_mask) + has_depth + has_stencil;
   uint32_t need = KOSM_WORDS(*b) + n * 4;
   if (s->words < need)
      return KOSM_ERR_OP;
   const struct kosm_attachment *att = (const void *)(s->rec + KOSM_WORDS(*b));
   uint32_t clear_words = 0;
   for (uint32_t i = 0; i < n; i++) {
      if (att[i].actions & KOSM_ATT_CLEAR) {
         bool color = i < (uint32_t)__builtin_popcount(color_mask);
         clear_words += color ? 4 : 1;
      }
   }
   need += clear_words + positions * 2;
   if (s->words != need)
      return KOSM_ERR_OP;
   if (b->width == 0 || b->height == 0 || b->layers == 0 ||
       b->layers > MAX_LAYERS || !samples_ok(b->samples) || positions > 16)
      return KOSM_ERR_RANGE;

   if (b->width > max_dim(s->c) || b->height > max_dim(s->c) ||
       !samples_offered(s->c, b->samples))
      return KOSM_ERR_RANGE;
   mtl_render_pass_descriptor *d = mtl_new_render_pass_descriptor();
   const uint32_t *clear = s->rec + KOSM_WORDS(*b) + n * 4;
   uint32_t ai = 0, err = KOSM_ERR_NONE, samples = 0;
   for (uint32_t i = 0; i < KOSM_MAX_COLOR && !err; i++) {
      if (!(color_mask & (1u << i)))
         continue;
      const struct kosm_attachment *a = &att[ai++];
      mtl_render_pass_attachment_descriptor *ad =
         mtl_render_pass_descriptor_get_color_attachment(d, i);
      err = att_setup(s, ad, a, false, b, &samples);
      if (!err && (a->actions & KOSM_ATT_CLEAR)) {
         struct kh_obj *t = kh_obj_get(s->c, a->texture, KH_TEXTURE);
         const struct kh_format *f = kh_format(t->format);
         struct mtl_clear_color cc;
         for (int k = 0; k < 4; k++) {
            uint32_t w = clear[k];
            if (f && f->cls == KH_FMT_UINT)
               cc.channel[k] = (double)w;
            else if (f && f->cls == KH_FMT_SINT)
               cc.channel[k] = (double)(int32_t)w;
            else {
               float fl;
               memcpy(&fl, &w, 4);
               cc.channel[k] = fl;
            }
         }
         clear += 4;
         mtl_render_pass_attachment_descriptor_set_clear_color(ad, cc);
      }
   }
   if (!err && has_depth) {
      const struct kosm_attachment *a = &att[ai++];
      mtl_render_pass_attachment_descriptor *ad =
         mtl_render_pass_descriptor_get_depth_attachment(d);
      err = att_setup(s, ad, a, true, b, &samples);
      if (!err && (a->actions & KOSM_ATT_CLEAR)) {
         float fl;
         memcpy(&fl, clear++, 4);
         if (!(fl >= 0.0f && fl <= 1.0f))
            err = KOSM_ERR_RANGE;
         else
            mtl_render_pass_attachment_descriptor_set_clear_depth(ad, fl);
      }
   }
   if (!err && has_stencil) {
      const struct kosm_attachment *a = &att[ai++];
      mtl_render_pass_attachment_descriptor *ad =
         mtl_render_pass_descriptor_get_stencil_attachment(d);
      err = att_setup(s, ad, a, true, b, &samples);
      if (!err && (a->actions & KOSM_ATT_CLEAR))
         mtl_render_pass_attachment_descriptor_set_clear_stencil(ad, *clear++ & 0xff);
   }
   /* The pass's raster sample count. With attachments it is theirs:
    * KosmicKrisp sets a default raster sample count only for passes
    * without attachments, and Kosmodrom's guest records 1 when none was set. A
    * default of 1 in a pass of 4-sample attachments made every 4-sample
    * pipeline's draw disagree with the pass (Metal's validation layer:
    * "The raster sample count (1) does not match the renderPipelineState's
    * raster sample count (4)"); unchecked, that restarted the Mac's GPU in
    * the CTS's renderpass group. A count other than 1 must be the attachments'. */
   uint32_t raster = b->samples;
   if (!err && samples) {
      if (b->samples != 1 && b->samples != samples)
         err = KOSM_ERR_RANGE;
      raster = samples;
   }
   if (!err) {
      mtl_render_pass_descriptor_set_render_target_width(d, b->width);
      mtl_render_pass_descriptor_set_render_target_height(d, b->height);
      mtl_render_pass_descriptor_set_render_target_array_length(d, b->layers);
      if (vis_buf) {
         mtl_render_pass_descriptor_set_visibility_buffer(d, vis_buf);
         kosm_host_visibility_accumulate(d);
      }
      mtl_render_pass_descriptor_set_default_raster_sample_count(d, raster);
      if (positions) {
         struct mtl_sample_position pos[16];
         memcpy(pos, clear, positions * 8);
         for (uint32_t i = 0; i < positions; i++)
            if (!(pos[i].x >= 0.0f && pos[i].x < 1.0f && pos[i].y >= 0.0f &&
                  pos[i].y < 1.0f))
               err = KOSM_ERR_RANGE;
         if (!err)
            mtl_render_pass_descriptor_set_sample_positions(d, pos, positions);
      }
   }
   if (!err) {
      s->enc = mtl_new_render_command_encoder_with_descriptor(s->cmd, d);
      if (!s->enc)
         err = KOSM_ERR_RANGE;
      pend_take(s, 1);
      s->enc_kind = 1;
      s->vis = vr;
      s->vis_region = vis ? b->visibility.region : 0;
      s->rt_width = b->width;
      s->rt_height = b->height;
      s->rt_samples = raster;
   }
   mtl_release(d);
   return err;
}

/* A dispatch whose group is larger than its pipeline's
 * maxTotalThreadsPerThreadgroup: counted as a refusal (a non-fatal
 * skip), said once a stream. */
static uint32_t
skip_dispatch(struct kh_stream *s, uint64_t local)
{
   atomic_fetch_add(&s->c->host->st.refusals, 1);
   if (!s->said_threads) {
      s->said_threads = true;
      kh_log(s->c->host, KOSM_HOST_LOG_WARN,
             "ctx %u: dispatch of %llu threads a group skipped: the pipeline takes %u",
             s->c->index, (unsigned long long)local, s->compute_max_threads);
   }
   return KOSM_ERR_NONE;
}

static bool
draw_ready(struct kh_stream *s)
{
   if (s->enc_kind != 1 || !s->render_pipeline)
      return false;
   if (!s->render_pipeline_set) {
      void *p = s->render_pipeline->pl ? kosm_host_pipeline_get(s->render_pipeline->pl) : NULL;
      /* a pipeline of another raster sample count than the pass's
       * never reaches the GPU (Metal's validation layer refuses it; the GPU
       * without it may fault) */
      if (!p || s->render_pipeline->samples != s->rt_samples) {
         s->skip_draws = true;
      } else {
         mtl_render_set_pipeline_state(s->enc, p);
         s->skip_draws = false;
      }
      s->render_pipeline_set = true;
   }
   if (s->skip_draws) {
      atomic_fetch_add(&s->c->host->st.refusals, 1);
      s->c->hdr->refusals++;
      return false;
   }
   return true;
}

static bool
compute_ready(struct kh_stream *s, uint64_t local, uint32_t *err_out)
{
   *err_out = KOSM_ERR_NONE;
   if (!s->compute_pipeline) {
      *err_out = KOSM_ERR_STREAM;
      return false;
   }
   if (!s->compute_pipeline_set) {
      void *p = s->compute_pipeline->pl ? kosm_host_pipeline_get(s->compute_pipeline->pl) : NULL;
      if (p)
         mtl_compute_set_pipeline_state(s->enc, p);
      s->compute_pipeline_set = true;
      s->skip_draws = !p;
      s->compute_max_threads =
         p ? kosm_host_pipeline_max_threads(s->compute_pipeline->pl) : 0;
   }
   if (s->skip_draws) {
      atomic_fetch_add(&s->c->host->st.refusals, 1);
      return false;
   }
   if (local && local > s->compute_max_threads) {
      *err_out = skip_dispatch(s, local);
      return false;
   }
   return true;
}

static uint32_t
id_of(struct kh_stream *s, uint32_t *id)
{
   uint32_t arg = kosm_hdr_arg(s->rec[0]);
   if (s->words == 1) {
      *id = arg;
      return arg ? KOSM_ERR_NONE : KOSM_ERR_ID;
   }
   if (s->words == 2 && arg == 0 && s->rec[1] >= 0x10000) {
      *id = s->rec[1];
      return KOSM_ERR_NONE;
   }
   return KOSM_ERR_OP;
}

static uint32_t
stream_record(struct kh_stream *s, bool *end)
{
   const uint32_t *rec = s->rec;
   uint32_t op = kosm_hdr_op(rec[0]), arg = kosm_hdr_arg(rec[0]);
   uint32_t words = s->words;
   struct kh_ctx *c = s->c;

   /* a held barrier stays held only while the encoder's next record ends it */
   if (s->held_after && op != KOSM_OP_S_END_ENCODER)
      held_flush(s);

#define WANT(n)                                                              \
   do {                                                                      \
      if (words != (n))                                                      \
         return KOSM_ERR_OP;                                                  \
   } while (0)
#define RENDER()                                                             \
   do {                                                                      \
      if (s->enc_kind != 1)                                                  \
         return KOSM_ERR_STREAM;                                              \
   } while (0)
#define COMPUTE()                                                            \
   do {                                                                      \
      if (s->enc_kind != 2)                                                  \
         return KOSM_ERR_STREAM;                                              \
   } while (0)

   switch (op) {
   case KOSM_OP_PAD:
      return arg ? KOSM_ERR_OP : (zero(rec + 1, (words - 1) * 4) ? 0 : KOSM_ERR_OP);
   case KOSM_OP_S_END:
      WANT(1);
      if (arg || s->enc || s->mesh_left)
         return KOSM_ERR_STREAM;
      *end = true;
      return KOSM_ERR_NONE;
   case KOSM_OP_S_MESH_RANGE: {
      WANT(KOSM_WORDS(struct kosm_s_mesh_range));
      if (arg || s->enc || s->mesh_left || !s->batch ||
          !(c->host->dp->caps.features & KOSM_FEATURE_MESH_RANGE))
         return KOSM_ERR_STREAM;
      const struct kosm_s_mesh_range *m = (const void *)rec;
      uint64_t addr = kosm_u64_get(m->count);
      s->addr_hit = NULL;
      uint32_t err = addr_check(s, addr, sizeof(uint32_t));
      struct kh_region *r = s->addr_hit;
      if (err || !r || !r->ptr || (r->flags & KOSM_REGION_STREAMS))
         return KOSM_ERR_REGION;
      /* Finish the GPU count producer before reading its single word.
       * No guest-provided jump target and no wait per repeated batch. */
      if (!kh_x_submit_prefix(s->q, s->batch))
         return KOSM_ERR_STREAM;
      uint32_t n;
      memcpy(&n, r->ptr + (addr - r->gpu), sizeof(n));
      if (n > (1u << 22))
         return KOSM_ERR_RANGE;
      s->mesh_left = n ? n : 1;
      s->mesh_region = s->r;
      s->mesh_pos = s->pos;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_MESH_NEXT:
      WANT(1);
      if (arg || s->enc || !s->mesh_left)
         return KOSM_ERR_STREAM;
      if (--s->mesh_left) {
         s->r = s->mesh_region;
         s->pos = s->mesh_pos;
      }
      return KOSM_ERR_NONE;
   case KOSM_OP_S_JUMP: {
      WANT(KOSM_WORDS(struct kosm_s_jump));
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_jump *j = (const void *)rec;
      return stream_at(s, j->next);
   }
   case KOSM_OP_S_RENDER_BEGIN:
      return render_begin(s);
   case KOSM_OP_S_COMPUTE_BEGIN:
      WANT(1);
      if (arg || s->enc)
         return arg ? KOSM_ERR_OP : KOSM_ERR_STREAM;
      s->enc = mtl_new_compute_command_encoder(s->cmd);
      s->enc_kind = 2;
      pend_take(s, 2);
      return s->enc ? KOSM_ERR_NONE : KOSM_ERR_RANGE;
   case KOSM_OP_S_END_ENCODER:
      WANT(1);
      if (arg || !s->enc)
         return arg ? KOSM_ERR_OP : KOSM_ERR_STREAM;
      end_encoder(s);
      return KOSM_ERR_NONE;
   case KOSM_OP_S_BARRIER: {
      WANT(KOSM_WORDS(struct kosm_s_barrier));
      const struct kosm_s_barrier *b = (const void *)rec;
      if (arg > KOSM_BARRIER_QUEUE_STAGES || !s->enc ||
          (b->after & ~(uint32_t)MTL_STAGE_ALL) ||
          (b->before & ~(uint32_t)MTL_STAGE_ALL))
         return !s->enc ? KOSM_ERR_STREAM : KOSM_ERR_RANGE;
      /* Metal takes no barrier without stages, and an encoder barrier only
       * with stages its encoder has (KosmicKrisp writes none other) */
      const uint32_t mine =
         s->enc_kind == 1 ? KH_STAGES_RENDER_ALL : KH_STAGES_COMPUTE_ALL;
      if (!b->after || !b->before ||
          (arg == KOSM_BARRIER_ENCODER_STAGES && ((b->after | b->before) & ~mine))) {
         snprintf(s->why, sizeof(s->why),
                  "barrier %u: stages 0x%x before 0x%x in a %s encoder", arg,
                  b->after, b->before, s->enc_kind == 1 ? "render" : "compute");
         return KOSM_ERR_RANGE;
      }
      if (arg == KOSM_BARRIER_STAGES && late_barrier() && s->q && b->after) {
         s->held_after = b->after;
         s->held_before = b->before;
      } else if (arg == KOSM_BARRIER_STAGES)
         mtl_barrier_after_stages(s->enc, b->after, b->before);
      else if (arg == KOSM_BARRIER_ENCODER_STAGES)
         mtl_barrier_after_encoder_stages(s->enc, b->after, b->before);
      else
         mtl_barrier_after_queue_stages(s->enc, b->after, b->before);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_BUILD_AS: {
      WANT(KOSM_WORDS(struct kosm_s_build_geometry));
      const struct kosm_s_build_geometry *b = (const void *)rec;
      if (!(c->host->dp->caps.features & KOSM_FEATURE_RAY_QUERY) ||
          !s->q || s->q->index || s->enc || arg > KOSM_AS_BOXES)
         return KOSM_ERR_OP;
      if (b->count > KOSM_AS_MAX_COUNT || b->opaque > 1)
         return KOSM_ERR_RANGE;
      struct kh_obj *o = kh_obj_get(c, b->id, KH_ACCELERATION_STRUCTURE);
      bool top = arg == KOSM_AS_INSTANCES;
      enum kh_as_kind kind = top ? KH_AS_TLAS : KH_AS_BLAS;
      if (!o || !o->mtl || (o->as->kind != KH_AS_UNBUILT && o->as->kind != kind))
         return KOSM_ERR_ID;
      uint64_t sizes = kh_x_geometry_sizes(c->host->device, arg, b->count);
      uint64_t input = kosm_u64_get(b->input), scratch = kosm_u64_get(b->scratch);
      uint32_t scratch_bytes = sizes >> 32;
      uint32_t input_bytes = (b->count ? b->count : 1) * kosm_as_stride(arg);
      void *source, *scratch_buffer;
      if (!sizes || (uint32_t)sizes > o->size || (scratch & 255) ||
          (top && (input & 7)) ||
          (input <= scratch ? scratch - input < input_bytes : input - scratch < scratch_bytes))
         return KOSM_ERR_RANGE;
      uint32_t err = addr_resolve(s, input, input_bytes, &source);
      if (!err)
         err = addr_resolve(s, scratch, scratch_bytes, &scratch_buffer);
      if (err)
         return err;
      if (kh_no_gpu)
         return KOSM_ERR_STREAM; /* GPU-produced instance data cannot be verified */
      struct kh_grave *old = o->as->children ? calloc(1, sizeof(*old)) : NULL;
      if (o->as->children && !old)
         return KOSM_ERR_NO_MEMORY;
      struct kh_as_children *children = NULL;
      if (top && b->count) {
         children = calloc(1, sizeof(*children) + b->count * sizeof(children->objects[0]));
         if (!children) {
            free(old);
            return KOSM_ERR_NO_MEMORY;
         }
      }
      err = kh_x_build_geometry(s->q, s->batch, o, arg, b->count, b->opaque,
                                input, source, scratch, scratch_bytes, children);
      if (err) {
         free(children);
         free(old);
         return err;
      }
      /* The in-flight commit protects every lookup through this point.
       * Extend those lifetimes before the commit can complete. */
      if (children) {
         for (uint32_t i = 0; i < children->count; i++)
            atomic_fetch_add(&children->objects[i]->as->refs, 1);
      }
      if (old) {
         old->as_children = o->as->children;
         bury_grave(c, old);
      }
      o->as->children = children;
      o->as->kind = kind;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_BIND_AS: {
      WANT(KOSM_WORDS(struct kosm_s_bind_as));
      COMPUTE();
      if (!(c->host->dp->caps.features & KOSM_FEATURE_RAY_QUERY) ||
          !s->q || s->q->index)
         return KOSM_ERR_OP;
      const struct kosm_s_bind_as *b = (const void *)rec;
      struct kh_obj *o = kh_obj_get(c, b->scene, KH_ACCELERATION_STRUCTURE);
      struct kh_obj *t = kh_obj_get(c, b->table, KH_ARG_TABLE);
      if (!t || !o || o->as->kind != KH_AS_TLAS)
         return KOSM_ERR_ID;
      if (arg >= t->max_buffers)
         return KOSM_ERR_RANGE;
      if (!table_last(s, t))
         return KOSM_ERR_LIMIT;
      *table_set_mask(s, t) &= ~(1u << arg);
      kh_x_bind_as(t->mtl, o->mtl, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_ADDR: {
      WANT(KOSM_WORDS(struct kosm_s_addr));
      const struct kosm_s_addr *a = (const void *)rec;
      struct kh_obj *t = kh_obj_get(c, a->table, KH_ARG_TABLE);
      if (!t)
         return KOSM_ERR_ID;
      if (arg >= t->max_buffers)
         return KOSM_ERR_RANGE;
      uint64_t *last = table_last(s, t);
      if (!last)
         return KOSM_ERR_LIMIT;
      uint64_t addr = kosm_u64_get(a->address);
      last[arg] = addr;
      *table_set_mask(s, t) |= 1u << arg;
      s->cur_table = t;
      /* GPU addresses are not checked (PROTOCOL.md section 9) */
      mtl_set_address(t->mtl, addr, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_ADDR_DELTA: {
      WANT(1);
      uint32_t binding = arg >> 14, step = arg & KOSM_ADDR_DELTA_MAX_STEP;
      struct kh_obj *t = s->cur_table;
      if (!t || binding >= t->max_buffers ||
          !(*table_set_mask(s, t) & (1u << binding)))
         return KOSM_ERR_STREAM;
      uint64_t *last = table_last(s, t);
      last[binding] += 16ull * step;
      mtl_set_address(t->mtl, last[binding], binding);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_RENDER_TABLE:
   case KOSM_OP_S_COMPUTE_TABLE: {
      WANT(KOSM_WORDS(struct kosm_s_table));
      const struct kosm_s_table *t = (const void *)rec;
      struct kh_obj *o = kh_obj_get(c, t->table, KH_ARG_TABLE);
      if (!o)
         return KOSM_ERR_ID;
      if (op == KOSM_OP_S_RENDER_TABLE) {
         RENDER();
         if (arg == 0 || (arg & ~0x1fu))
            return KOSM_ERR_RANGE;
         mtl_render_set_argument_table(s->enc, o->mtl, arg);
      } else {
         COMPUTE();
         if (arg)
            return KOSM_ERR_OP;
         mtl_compute_set_argument_table(s->enc, o->mtl);
      }
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_RENDER_PIPELINE: {
      RENDER();
      uint32_t id, err = id_of(s, &id);
      if (err)
         return err;
      struct kh_obj *p = kh_obj_get(c, id, KH_RENDER_PIPELINE);
      if (!p)
         return KOSM_ERR_ID;
      if (p != s->render_pipeline || !s->render_pipeline_set) {
         s->render_pipeline = p;
         s->render_pipeline_set = false;
      }
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_COMPUTE_PIPELINE: {
      COMPUTE();
      uint32_t id, err = id_of(s, &id);
      if (err)
         return err;
      struct kh_obj *p = kh_obj_get(c, id, KH_COMPUTE_PIPELINE);
      if (!p)
         return KOSM_ERR_ID;
      s->compute_pipeline = p;
      s->compute_pipeline_set = false;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DEPTH_STENCIL: {
      RENDER();
      uint32_t id, err = id_of(s, &id);
      if (err)
         return err;
      struct kh_obj *d = kh_obj_get(c, id, KH_DEPTH_STENCIL);
      if (!d)
         return KOSM_ERR_ID;
      mtl_set_depth_stencil_state(s->enc, d->mtl);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_RASTER:
      WANT(1);
      RENDER();
      if ((arg & 3) > 2 || (arg >> 4))
         return (arg >> 4) ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      mtl_set_cull_mode(s->enc, arg & 3);
      mtl_set_front_face_winding(s->enc, (arg >> 2) & 1);
      mtl_set_depth_clip_mode(s->enc, (arg >> 3) & 1);
      return KOSM_ERR_NONE;
   case KOSM_OP_S_STENCIL_REF:
      RENDER();
      if (words == 1) {
         mtl_set_stencil_references(s->enc, arg & 0xff, arg >> 8);
         return KOSM_ERR_NONE;
      }
      WANT(KOSM_WORDS(struct kosm_s_stencil_ref));
      if (arg)
         return KOSM_ERR_OP;
      mtl_set_stencil_references(s->enc, rec[1], rec[2]);
      return KOSM_ERR_NONE;
   case KOSM_OP_S_DEPTH_BIAS: {
      WANT(KOSM_WORDS(struct kosm_s_depth_bias));
      RENDER();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_depth_bias *b = (const void *)rec;
      mtl_set_depth_bias(s->enc, b->bias, b->slope_scale, b->clamp);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_VIEWPORTS: {
      RENDER();
      if (arg == 0 || arg > KOSM_MAX_VIEWPORTS)
         return KOSM_ERR_RANGE;
      WANT(1 + arg * KOSM_WORDS(struct kosm_viewport));
      const struct kosm_viewport *v = (const void *)(rec + 1);
      struct mtl_viewport vp[KOSM_MAX_VIEWPORTS];
      for (uint32_t i = 0; i < arg; i++) {
         vp[i] = (struct mtl_viewport){v[i].x, v[i].y, v[i].width,
                                       v[i].height, v[i].znear, v[i].zfar};
         /* Vulkan has no viewport of NaN or infinite numbers; Metal's
          * validation asserts on one ("originX must not be NaN") */
         if (!isfinite(v[i].x) || !isfinite(v[i].y) || !isfinite(v[i].width) ||
             !isfinite(v[i].height) || !isfinite(v[i].znear) ||
             !isfinite(v[i].zfar)) {
            snprintf(s->why, sizeof(s->why),
                     "viewport %u: %g %g %g %g depth %g %g", i, v[i].x, v[i].y,
                     v[i].width, v[i].height, v[i].znear, v[i].zfar);
            return KOSM_ERR_RANGE;
         }
      }
      mtl_set_viewports(s->enc, vp, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_SCISSORS: {
      RENDER();
      if (arg == 0 || arg > KOSM_MAX_VIEWPORTS)
         return KOSM_ERR_RANGE;
      WANT(1 + arg * KOSM_WORDS(struct kosm_scissor));
      const struct kosm_scissor *r = (const void *)(rec + 1);
      struct mtl_scissor_rect sr[KOSM_MAX_VIEWPORTS];
      for (uint32_t i = 0; i < arg; i++) {
         /* clamp to the render target: Metal takes nothing outside it */
         uint64_t x = r[i].x < s->rt_width ? r[i].x : s->rt_width;
         uint64_t y = r[i].y < s->rt_height ? r[i].y : s->rt_height;
         uint64_t w = r[i].width, h = r[i].height;
         if (w > s->rt_width - x)
            w = s->rt_width - x;
         if (h > s->rt_height - y)
            h = s->rt_height - y;
         sr[i] = (struct mtl_scissor_rect){x, y, w, h};
      }
      mtl_set_scissor_rects(s->enc, sr, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_AMPLIFICATION: {
      RENDER();
      if (arg > 8)
         return KOSM_ERR_RANGE;
      WANT(1 + arg);
      uint32_t ids[8];
      memcpy(ids, rec + 1, arg * 4);
      mtl_set_vertex_amplification_count(s->enc, ids, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_STORE_ACTION: {
      WANT(1);
      RENDER();
      uint32_t which = arg & 3, index = (arg >> 2) & 7, action = (arg >> 5) & 7;
      if (which > 2 || action > 5 || (arg >> 8) || (which && index))
         return KOSM_ERR_RANGE;
      if (which == 0)
         mtl_render_set_color_store_action(s->enc, action, index);
      else if (which == 1)
         kh_x_depth_store(s->enc, action);
      else
         kh_x_stencil_store(s->enc, action);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW: {
      WANT(KOSM_WORDS(struct kosm_s_draw));
      RENDER();
      if (arg > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP)
         return arg & ~7u ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      const struct kosm_s_draw *d = (const void *)rec;
      if (draw_ready(s))
         mtl_draw_primitives(s->enc, arg, d->vertex_start, d->vertex_count,
                             d->instance_count, d->base_instance);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW_SHORT: {
      WANT(KOSM_WORDS(struct kosm_s_draw_short));
      RENDER();
      if (arg > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP)
         return arg & ~7u ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      const struct kosm_s_draw_short *d = (const void *)rec;
      if (draw_ready(s))
         mtl_draw_primitives(s->enc, arg, d->vertex_start, d->vertex_count, 1, 0);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_INDEX_BASE: {
      WANT(KOSM_WORDS(struct kosm_s_index_base));
      if (arg > 3)
         return KOSM_ERR_RANGE;
      const struct kosm_s_index_base *b = (const void *)rec;
      s->index_addr[arg] = kosm_u64_get(b->address);
      s->index_len[arg] = kosm_u64_get(b->length);
      s->index_set |= 1u << arg;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW_INDEXED: {
      WANT(KOSM_WORDS(struct kosm_s_draw_indexed));
      RENDER();
      if ((arg & 7) > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP || (arg >> 4))
         return KOSM_ERR_RANGE;
      const struct kosm_s_draw_indexed *d = (const void *)rec;
      if (draw_ready(s))
         mtl_draw_indexed_primitives(s->enc, arg & 7, d->index_count,
                                     (arg >> 3) & 1,
                                     kosm_u64_get(d->index_address),
                                     kosm_u64_get(d->index_length),
                                     d->instance_count, d->base_vertex,
                                     d->base_instance);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW_INDEXED_SHORT: {
      WANT(KOSM_WORDS(struct kosm_s_draw_indexed_short));
      RENDER();
      uint32_t slot = (arg >> 4) & 3;
      if ((arg & 7) > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP || (arg >> 6) ||
          !(s->index_set & (1u << slot)))
         return KOSM_ERR_RANGE;
      const struct kosm_s_draw_indexed_short *d = (const void *)rec;
      if (d->first_byte > s->index_len[slot])
         return KOSM_ERR_RANGE;
      if (draw_ready(s))
         mtl_draw_indexed_primitives(s->enc, arg & 7, d->index_count,
                                     (arg >> 3) & 1,
                                     s->index_addr[slot] + d->first_byte,
                                     s->index_len[slot] - d->first_byte, 1,
                                     d->base_vertex, 0);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DISPATCH: {
      WANT(KOSM_WORDS(struct kosm_s_dispatch));
      COMPUTE();
      const struct kosm_s_dispatch *d = (const void *)rec;
      if (arg || d->pad)
         return KOSM_ERR_OP;
      uint64_t local = (uint64_t)d->local[0] * d->local[1] * d->local[2];
      if (!local || local > 1024)
         return KOSM_ERR_RANGE;
      uint32_t err;
      if (!compute_ready(s, local, &err))
         return err;
      mtl_dispatch_threads(s->enc,
                           (struct mtl_size){d->grid[0], d->grid[1], d->grid[2]},
                           (struct mtl_size){d->local[0], d->local[1], d->local[2]});
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_COPY_BUFFER: {
      WANT(KOSM_WORDS(struct kosm_s_copy_buffer));
      COMPUTE();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_copy_buffer *cp = (const void *)rec;
      void *src_buf = NULL, *dst_buf = NULL;
      _Atomic uint8_t *src_pages, *dst_pages;
      if (!buf_ref_check_pages(c, cp->src, cp->size, &src_buf, &src_pages) ||
          !buf_ref_check_pages(c, cp->dst, cp->size, &dst_buf, &dst_pages))
         return KOSM_ERR_REGION;
      uint64_t src = cp->src.offset, dst = cp->dst.offset;
      for (uint32_t left = cp->size; left;) {
         uint32_t n = left;
         if (resident_run(dst_pages, dst, &n)) {
            for (uint32_t at = 0; at < n;) {
               uint32_t len = n - at;
               if (resident_run(src_pages, src + at, &len))
                  mtl_copy_from_buffer_to_buffer(s->enc, src_buf, src + at,
                                                 dst_buf, dst + at, len);
               else
                  kh_x_fill_buffer(s->enc, dst_buf, dst + at, len, 0);
               at += len;
            }
         }
         src += n;
         dst += n;
         left -= n;
      }
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_COPY_BUFFER_TEXTURE:
   case KOSM_OP_S_COPY_TEXTURE_BUFFER: { /* same form, 0x77 final in 1.2 */
      WANT(KOSM_WORDS(struct kosm_s_copy_buffer_texture));
      COMPUTE();
      if (arg & ~3u)
         return KOSM_ERR_OP;
      const struct kosm_s_copy_buffer_texture *cp = (const void *)rec;
      struct kh_obj *t;
      uint32_t err = texture_target(c, cp->texture, cp->level, cp->slice, &t);
      if (err)
         return err;
      /* Metal copies no multisampled texture to or from a buffer */
      if (t->samples != 1 || (t->type == MTL_TEXTURE_TYPE_3D && cp->slice))
         return KOSM_ERR_RANGE;
      uint32_t lw = minify(t->width, cp->level);
      uint32_t lh = minify(t->height, cp->level);
      uint32_t ld = t->type == MTL_TEXTURE_TYPE_3D ? minify(t->depth, cp->level) : 1;
      /* Compressed: origins on blocks, sizes whole blocks that may run
       * past the level's edge to the block's end (Metal: clamp to the edge,
       * done below); rows of the buffer are rows of blocks */
      uint32_t bw, bh;
      const uint32_t bcb = block_size(t->format, &bw, &bh);
      const uint32_t aw = round_up(lw, bw), ah = round_up(lh, bh);
      if (!cp->size[0] || !cp->size[1] || !cp->size[2] ||
          cp->origin[0] > aw || cp->size[0] > aw - cp->origin[0] ||
          cp->origin[1] > ah || cp->size[1] > ah - cp->origin[1] ||
          cp->origin[2] > ld || cp->size[2] > ld - cp->origin[2] ||
          cp->origin[0] % bw || cp->origin[1] % bh ||
          cp->origin[0] >= lw || cp->origin[1] >= lh)
         return KOSM_ERR_RANGE;
      uint32_t size_x = cp->size[0], size_y = cp->size[1];
      if (size_x > lw - cp->origin[0])
         size_x = lw - cp->origin[0];
      if (size_y > lh - cp->origin[1])
         size_y = lh - cp->origin[1];
      const struct kh_format *f = kh_format(t->format);
      uint64_t row_min = bcb ? (uint64_t)((size_x + bw - 1) / bw) * bcb
                       : f && f->bytes ? (uint64_t)size_x * f->bytes : 1;
      uint64_t rows = (size_y + bh - 1) / bh;
      /* image_2d_bytes is 0 for a single 2D image, as Metal wants it
       * (KosmicKrisp writes 0 when the image's depth is 1) */
      uint64_t one = (uint64_t)cp->stride * (rows - 1) + row_min;
      if (cp->stride < row_min ||
          (cp->image_2d_bytes ? (uint64_t)cp->image_2d_bytes < one : cp->size[2] != 1))
         return KOSM_ERR_RANGE;
      /* The last 2D image ends where its last row does, as Vulkan sizes
       * the buffer (and Metal checks it): a copy of a box at the end of a
       * tightly packed buffer has no whole image after its last row. */
      uint64_t bytes = cp->image_2d_bytes
                          ? (uint64_t)cp->image_2d_bytes * (cp->size[2] - 1) + one
                          : one;
      void *buf = NULL;
      if (!buf_ref_check(c, cp->buffer, bytes, &buf))
         return KOSM_ERR_REGION;
      struct mtl_buffer_image_copy d = {
         .image_size = {size_x, size_y, cp->size[2]},
         .image_origin = {cp->origin[0], cp->origin[1], cp->origin[2]},
         .buffer = buf,
         .image = t->mtl,
         .buffer_offset_B = cp->buffer.offset,
         .buffer_stride_B = cp->stride,
         .buffer_2d_image_size_B = cp->image_2d_bytes,
         .image_slice = cp->slice,
         .image_level = cp->level,
         .options = arg,
      };
      if (t->planes) {
         /* one slice of a planes view: a plane of its 3D texture */
         uint32_t level = cp->level, slice = cp->slice, plane;
         tex_plane(t, &level, &slice, &plane);
         d.image_origin.z = plane;
         d.image_slice = slice;
         d.image_level = level;
         if (!d.buffer_2d_image_size_B)
            d.buffer_2d_image_size_B = (uint64_t)cp->stride * rows;
      }
      if (op == KOSM_OP_S_COPY_TEXTURE_BUFFER)
         mtl_copy_from_texture_to_buffer(s->enc, &d);
      else
         mtl_copy_from_buffer_to_texture(s->enc, &d);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW_INDIRECT: { /* 1.3 */
      WANT(KOSM_WORDS(struct kosm_s_indirect));
      RENDER();
      if (arg > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP)
         return arg & ~7u ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      const struct kosm_s_indirect *d = (const void *)rec;
      uint64_t ind = kosm_u64_get(d->indirect);
      uint32_t err = addr_check(s, ind, 16);
      if (err)
         return err;
      if (draw_ready(s))
         mtl_draw_primitives_indirect(s->enc, arg, ind);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW_INDEXED_INDIRECT: { /* 1.3 */
      WANT(KOSM_WORDS(struct kosm_s_draw_indexed_indirect));
      RENDER();
      if ((arg & 7) > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP || (arg >> 4))
         return (arg >> 4) ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      const struct kosm_s_draw_indexed_indirect *d = (const void *)rec;
      uint64_t ind = kosm_u64_get(d->indirect);
      uint32_t err = addr_check(s, ind, 20);
      if (err)
         return err;
      if (draw_ready(s))
         mtl_draw_indexed_primitives_indirect(s->enc, arg & 7, (arg >> 3) & 1,
                                              kosm_u64_get(d->index_address),
                                              kosm_u64_get(d->index_length), ind);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DISPATCH_INDIRECT:          /* 1.3 */
   case KOSM_OP_S_DISPATCH_THREADS_INDIRECT: { /* 1.3 */
      const bool groups = op == KOSM_OP_S_DISPATCH_INDIRECT;
      WANT(groups ? KOSM_WORDS(struct kosm_s_dispatch_indirect)
                  : KOSM_WORDS(struct kosm_s_indirect));
      COMPUTE();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_dispatch_indirect *d = (const void *)rec;
      if (groups) {
         uint64_t local = (uint64_t)d->local[0] * d->local[1] * d->local[2];
         if (d->pad)
            return KOSM_ERR_OP;
         if (!local || local > 1024)
            return KOSM_ERR_RANGE;
      }
      uint64_t ind = kosm_u64_get(d->indirect);
      uint32_t err = addr_check(s, ind, 12);
      if (err)
         return err;
      if (!s->compute_pipeline)
         return KOSM_ERR_STREAM;
      if (!s->compute_pipeline_set) {
         void *p = s->compute_pipeline->pl ? kosm_host_pipeline_get(s->compute_pipeline->pl) : NULL;
         if (p)
            mtl_compute_set_pipeline_state(s->enc, p);
         s->compute_pipeline_set = true;
         s->skip_draws = !p;
         s->compute_max_threads =
            p ? kosm_host_pipeline_max_threads(s->compute_pipeline->pl) : 0;
      }
      if (s->skip_draws) {
         atomic_fetch_add(&c->host->st.refusals, 1);
         return KOSM_ERR_NONE;
      }
      if (groups && (uint64_t)d->local[0] * d->local[1] * d->local[2] >
                       s->compute_max_threads)
         return skip_dispatch(s, (uint64_t)d->local[0] * d->local[1] * d->local[2]);
      if (groups)
         mtl_dispatch_threadgroups_with_indirect_buffer(
            s->enc, ind,
            (struct mtl_size){d->local[0], d->local[1], d->local[2]});
      else
         mtl_dispatch_threads_with_indirect_buffer(s->enc, ind);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_VISIBILITY_MODE: { /* 1.3 */
      WANT(KOSM_WORDS(struct kosm_s_visibility_mode));
      RENDER();
      const struct kosm_s_visibility_mode *v = (const void *)rec;
      if (arg > MTL_VISIBILITY_RESULT_MODE_COUNTING)
         return arg & ~3u ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      if (arg == MTL_VISIBILITY_RESULT_MODE_DISABLED) {
         if (v->result.region || v->result.offset)
            return KOSM_ERR_OP;
         if (s->vis_region)
            mtl_set_visibility_result_mode(s->enc, arg, 0);
         return KOSM_ERR_NONE;
      }
      /* the result in the pass's visibility region/buffer, 8-byte aligned */
      void *unused = NULL;
      if (!s->vis_region || v->result.region != s->vis_region ||
          (v->result.offset & 7) || !buf_ref_check(c, v->result, 8, &unused))
         return KOSM_ERR_REGION;
      mtl_set_visibility_result_mode(s->enc, arg, v->result.offset);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DEPTH_BOUNDS: { /* 1.3 */
      WANT(KOSM_WORDS(struct kosm_s_depth_bounds));
      RENDER();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_depth_bounds *b = (const void *)rec;
      /* Vulkan takes any bounds while the test is off, and
       * KosmicKrisp sends them as set; Metal wants 0 <= min <= max <= 1.
       * Clamp to [0, 1] (a NaN to 0 and 1); min > max lets no sample pass
       * in Vulkan, here the empty range [max, max] is nearest */
      float lo = b->min >= 0.0f ? (b->min <= 1.0f ? b->min : 1.0f) : 0.0f;
      float hi = b->max <= 1.0f ? (b->max >= 0.0f ? b->max : 0.0f) : 1.0f;
      if (lo > hi)
         lo = hi;
      mtl_set_depth_test_bounds(s->enc, lo, hi);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_COPY_TEXTURE: { /* 1.3 */
      WANT(KOSM_WORDS(struct kosm_s_copy_texture));
      COMPUTE();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_copy_texture *cp = (const void *)rec;
      struct kh_obj *st, *dt;
      uint32_t err = texture_target(c, cp->src, cp->src_level, cp->src_slice, &st);
      if (!err)
         err = texture_target(c, cp->dst, cp->dst_level, cp->dst_slice, &dt);
      if (err)
         return err;
      /* one sample (no blits of multisampled textures), formats of one
       * size class (Metal copies bytes), blocks alike on both sides */
      const struct kh_format *sf = kh_format(st->format), *df = kh_format(dt->format);
      uint32_t bw, bh, dbw, dbh;
      const uint32_t sb = block_size(st->format, &bw, &bh);
      const uint32_t db = block_size(dt->format, &dbw, &dbh);
      if (st->samples != 1 || dt->samples != 1 || !sf || !df ||
          sf->bytes != df->bytes || sb != db || bw != dbw || bh != dbh ||
          (!sf->bytes && !sb && st->format != dt->format))
         return KOSM_ERR_RANGE;
      const struct kh_obj *tt[2] = {st, dt};
      const uint32_t *org[2] = {cp->src_origin, cp->dst_origin};
      const uint32_t lvl[2] = {cp->src_level, cp->dst_level};
      for (int i = 0; i < 2; i++) {
         const struct kh_obj *t = tt[i];
         uint32_t lw = minify(t->width, lvl[i]), lh = minify(t->height, lvl[i]);
         uint32_t ld = t->type == MTL_TEXTURE_TYPE_3D ? minify(t->depth, lvl[i]) : 1;
         uint32_t aw = round_up(lw, bw), ah = round_up(lh, bh);
         if (!cp->size[0] || !cp->size[1] || !cp->size[2] ||
             org[i][0] >= lw || cp->size[0] > aw - org[i][0] ||
             org[i][1] >= lh || cp->size[1] > ah - org[i][1] ||
             org[i][2] >= ld || cp->size[2] > ld - org[i][2] ||
             org[i][0] % bw || org[i][1] % bh ||
             (t->type == MTL_TEXTURE_TYPE_3D &&
              (i ? cp->dst_slice : cp->src_slice)))
            return KOSM_ERR_RANGE;
      }
      /* Metal: a compressed region clamps to the source's edge */
      uint32_t sx = cp->size[0], sy = cp->size[1];
      uint32_t slw = minify(st->width, cp->src_level), slh = minify(st->height, cp->src_level);
      if (sx > slw - cp->src_origin[0])
         sx = slw - cp->src_origin[0];
      if (sy > slh - cp->src_origin[1])
         sy = slh - cp->src_origin[1];
      /* planes views: their slice is a plane of the 3D texture */
      uint32_t sl = cp->src_slice, sv = cp->src_level, sz = cp->src_origin[2], pl;
      uint32_t dl = cp->dst_slice, dv = cp->dst_level, dz = cp->dst_origin[2];
      if (st->planes && tex_plane(st, &sv, &sl, &pl))
         sz = pl;
      if (dt->planes && tex_plane(dt, &dv, &dl, &pl))
         dz = pl;
      mtl_copy_from_texture_to_texture(
         s->enc, st->mtl, sl, sv,
         (struct mtl_origin){cp->src_origin[0], cp->src_origin[1], sz},
         (struct mtl_size){sx, sy, cp->size[2]}, dt->mtl, dl, dv,
         (struct mtl_origin){cp->dst_origin[0], cp->dst_origin[1], dz});
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_FENCE_UPDATE:
   case KOSM_OP_S_FENCE_WAIT: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_fence));
      if (arg || !s->enc)
         return !s->enc ? KOSM_ERR_STREAM : KOSM_ERR_OP;
      const struct kosm_s_fence *f = (const void *)rec;
      if (f->stages & ~(uint32_t)MTL_STAGE_ALL)
         return KOSM_ERR_RANGE;
      struct kh_obj *fo = kh_obj_get(c, f->fence, KH_FENCE);
      if (!fo || !fo->mtl)
         return KOSM_ERR_ID;
      if (op == KOSM_OP_S_FENCE_UPDATE)
         mtl_update_fence(s->enc, fo->mtl, f->stages);
      else
         mtl_wait_for_fence(s->enc, fo->mtl, f->stages);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_THREADGROUP_MEMORY: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_tg_mem));
      COMPUTE();
      if (arg >= 32)
         return KOSM_ERR_RANGE;
      const struct kosm_s_tg_mem *tm = (const void *)rec;
      mtl_set_threadgroup_memory_length(s->enc, tm->length, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_TEXTURE: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_texture));
      const struct kosm_s_texture *st = (const void *)rec;
      struct kh_obj *tb = kh_obj_get(c, st->table, KH_ARG_TABLE);
      struct kh_obj *tx = kh_obj_get(c, st->texture, KH_TEXTURE);
      if (!tb || !tx || !tx->mtl)
         return KOSM_ERR_ID;
      if (arg >= tb->max_textures)
         return KOSM_ERR_RANGE;
      kh_x_set_texture(tb->mtl, tx->mtl, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_FILL_BUFFER: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_fill_buffer));
      COMPUTE();
      if (arg > 255)
         return KOSM_ERR_RANGE;
      const struct kosm_s_fill_buffer *fb = (const void *)rec;
      if (!fb->length)
         return KOSM_ERR_RANGE;
      void *dst_buf = NULL;
      _Atomic uint8_t *pages;
      if (!buf_ref_check_pages(c, fb->dst, fb->length, &dst_buf, &pages))
         return KOSM_ERR_REGION;
      uint64_t dst = fb->dst.offset;
      for (uint32_t left = fb->length; left;) {
         uint32_t n = left;
         if (resident_run(pages, dst, &n))
            kh_x_fill_buffer(s->enc, dst_buf, dst, n, (uint8_t)arg);
         dst += n;
         left -= n;
      }
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_GENERATE_MIPMAPS: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_object));
      COMPUTE();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_object *gm = (const void *)rec;
      struct kh_obj *t = kh_obj_get(c, gm->id, KH_TEXTURE);
      if (!t || !t->mtl)
         return KOSM_ERR_ID;
      const struct kh_format *f = kh_format(t->format);
      if (t->levels <= 1 || block_bytes(t->format) || !f || f->cls >= KH_FMT_DEPTH)
         return KOSM_ERR_RANGE;
      kh_x_generate_mipmaps(s->enc, t->mtl);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_BLEND_COLOR: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_blend_color));
      RENDER();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_blend_color *bc = (const void *)rec;
      kh_x_blend_color(s->enc, bc->r, bc->g, bc->b, bc->a);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DISPATCH_GROUPS: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_dispatch));
      COMPUTE();
      const struct kosm_s_dispatch *d = (const void *)rec;
      if (arg || d->pad)
         return KOSM_ERR_OP;
      uint64_t local = (uint64_t)d->local[0] * d->local[1] * d->local[2];
      if (!local || local > 1024)
         return KOSM_ERR_RANGE;
      uint32_t err;
      if (!compute_ready(s, local, &err))
         return err;
      kh_x_dispatch_groups(s->enc, d->grid[0], d->grid[1], d->grid[2],
                           d->local[0], d->local[1], d->local[2]);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_FILL_MODE: { /* 1.4 */
      WANT(1);
      RENDER();
      if (arg > 1)
         return KOSM_ERR_RANGE;
      kh_x_fill_mode(s->enc, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW_MESH: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_draw_mesh));
      RENDER();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_draw_mesh *d = (const void *)rec;
      uint64_t otg = (uint64_t)d->object_tg[0] * d->object_tg[1] * d->object_tg[2];
      uint64_t mtg = (uint64_t)d->mesh_tg[0] * d->mesh_tg[1] * d->mesh_tg[2];
      if (otg > 1024 || !mtg || mtg > 1024)
         return KOSM_ERR_RANGE;
      if (draw_ready(s))
         kh_x_draw_mesh(s->enc, d->grid, d->object_tg, d->mesh_tg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW_MESH_INDIRECT: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_draw_mesh_indirect));
      RENDER();
      if (arg)
         return KOSM_ERR_OP;
      const struct kosm_s_draw_mesh_indirect *d = (const void *)rec;
      uint64_t otg = (uint64_t)d->object_tg[0] * d->object_tg[1] * d->object_tg[2];
      uint64_t mtg = (uint64_t)d->mesh_tg[0] * d->mesh_tg[1] * d->mesh_tg[2];
      if (otg > 1024 || !mtg || mtg > 1024)
         return KOSM_ERR_RANGE;
      uint64_t ind = kosm_u64_get(d->indirect);
      uint32_t err = addr_check(s, ind, 12);
      if (err)
         return err;
      if (draw_ready(s))
         kh_x_draw_mesh_indirect(s->enc, ind, d->object_tg, d->mesh_tg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_RENDER_TIMESTAMP: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_timestamp));
      RENDER();
      if (arg & ~0x11fu)
         return KOSM_ERR_OP;
      uint32_t stages = arg & 0x1fu;
      if (!stages)
         return KOSM_ERR_RANGE;
      const struct kosm_s_timestamp *ts = (const void *)rec;
      struct kh_obj *ch = kh_obj_get(c, ts->heap, KH_COUNTER_HEAP);
      if (!ch || !ch->mtl)
         return KOSM_ERR_ID;
      if (ts->index >= ch->width)
         return KOSM_ERR_RANGE;
      kh_x_render_timestamp(s->enc, (arg >> 8) & 1u, stages, ch->mtl, ts->index);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_COMPUTE_TIMESTAMP: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_timestamp));
      COMPUTE();
      if (arg & ~0x100u)
         return KOSM_ERR_OP;
      const struct kosm_s_timestamp *ts = (const void *)rec;
      struct kh_obj *ch = kh_obj_get(c, ts->heap, KH_COUNTER_HEAP);
      if (!ch || !ch->mtl)
         return KOSM_ERR_ID;
      if (ts->index >= ch->width)
         return KOSM_ERR_RANGE;
      kh_x_compute_timestamp(s->enc, (arg >> 8) & 1u, ch->mtl, ts->index);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_CB_TIMESTAMP: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_timestamp));
      if (arg || s->enc)
         return s->enc ? KOSM_ERR_STREAM : KOSM_ERR_OP;
      const struct kosm_s_timestamp *ts = (const void *)rec;
      struct kh_obj *ch = kh_obj_get(c, ts->heap, KH_COUNTER_HEAP);
      if (!ch || !ch->mtl)
         return KOSM_ERR_ID;
      if (ts->index >= ch->width)
         return KOSM_ERR_RANGE;
      kh_x_cb_timestamp(s->cmd, ch->mtl, ts->index);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_RESOLVE_COUNTERS: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_resolve_counters));
      if (arg || s->enc)
         return s->enc ? KOSM_ERR_STREAM : KOSM_ERR_OP;
      const struct kosm_s_resolve_counters *rc = (const void *)rec;
      struct kh_obj *ch = kh_obj_get(c, rc->heap, KH_COUNTER_HEAP);
      if (!ch || !ch->mtl)
         return KOSM_ERR_ID;
      if (!rc->count || rc->start >= ch->width || rc->count > ch->width - rc->start)
         return KOSM_ERR_RANGE;
      uint64_t dst_addr = kosm_u64_get(rc->dst_address);
      uint64_t dst_len = kosm_u64_get(rc->dst_length);
      uint64_t need = (uint64_t)rc->count * sizeof(uint64_t);
      if ((dst_addr & 7u) || dst_len < need)
         return KOSM_ERR_RANGE;
      uint32_t err = addr_check(s, dst_addr, need);
      if (err)
         return err;
      struct kh_obj *wf = rc->wait_fence ? kh_obj_get(c, rc->wait_fence, KH_FENCE) : NULL;
      struct kh_obj *uf = rc->update_fence ? kh_obj_get(c, rc->update_fence, KH_FENCE) : NULL;
      if ((rc->wait_fence && (!wf || !wf->mtl)) || (rc->update_fence && (!uf || !uf->mtl)))
         return KOSM_ERR_ID;
      kh_x_resolve_counters(s->cmd, ch->mtl, rc->start, rc->count, dst_addr, need,
                            wf ? wf->mtl : NULL, uf ? uf->mtl : NULL);
      return KOSM_ERR_NONE;
   }
   default:
      /* S_BEGIN in the middle, planned stream ops, ring ops, 0x80..0xff */
      return KOSM_ERR_OP;
   }
#undef WANT
#undef RENDER
#undef COMPUTE
}

/* One command buffer: from the first chunk to S_END. 0 or KOSM_ERR_*. */
static uint32_t
encode_stream(struct kh_stream *s, struct kosm_ref first)
{
   uint32_t err = stream_at(s, first);
   if (err)
      return err;
   err = stream_next(s);
   if (err)
      return err;
   if (kosm_hdr_op(s->rec[0]) != KOSM_OP_S_BEGIN ||
       s->words != KOSM_WORDS(struct kosm_s_begin) ||
       kosm_hdr_arg(s->rec[0]) != KOSM_STREAM_DIALECT_KK || s->rec[1])
      return KOSM_ERR_STREAM;
   bool end = false;
   while (!end) {
      err = stream_next(s);
      if (err)
         return err;
      err = stream_record(s, &end);
      if (err)
         return err;
   }
   return KOSM_ERR_NONE;
}

struct kh_feedback {
   struct kh_ctx *ctx;
   uint32_t queue;
   uint32_t flags;
   uint64_t commit_no;
   double prefix_start, prefix_end;
};

static void
feedback(struct mtl_feedback_data *d)
{
   struct kh_feedback *f = d->user_data;
   /* The guest completion spans the whole commit. Only the suffix ran
    * during this Metal submission; prefixes recorded their own feedback. */
   kh_gpu_record(&f->ctx->host->gpu_history, d->gpu_start, d->gpu_end);
   kh_commit_done(f->ctx, f->queue, f->commit_no, f->flags, d->error,
                  f->prefix_start ? f->prefix_start : d->gpu_start,
                  d->gpu_end ? d->gpu_end : f->prefix_end);
   free(f);
}

/* Encoding ahead. A commit was encoded only when the commit eight before
 * it had completed (eight allocators in turn, each reset for its commit),
 * and the encode thread asked for that every 20 us. A program that hands a
 * frame's commits in one burst (23 in the CS2-like load) had most of them
 * wait for the GPU that way, and the naps cost CPU. Now the thread goes on:
 * allocators are shared by commits (allocator_take) and it waits only when
 * kh_ahead() commits are in flight.
 *
 * Measured 2026-12-06 in the CS2-like load, old pace against this in one
 * boot, 13 pairs: the helper's CPU an image 3.52 -> 3.08 ms (-12 %, from
 * -2 to -25 %; the encode thread alone 0.87 -> 0.71 ms), the same images a
 * second (-0.4 %). Counter-Strike 2 itself makes about 4 commits an image
 * and does not meet the old limit: no change there.
 *
 * GUESTHOUSE_KOSM_AHEAD is how many commits a queue may have in flight
 * (default and most KH_AHEAD; 8 is the old pace). Switch file
 * GUESTHOUSE_KOSM_AHEAD_FILE or kosm/ahead. */
/* Set only by the fuzz harness, before kosm_host_start(): commits are
 * encoded as ever but not committed to Metal, and complete at once. */
bool kh_no_gpu;

uint32_t
kh_ahead(void)
{
   static struct kh_switch sw = {"GUESTHOUSE_KOSM_AHEAD",
                                 "GUESTHOUSE_KOSM_AHEAD_FILE", "ahead",
                                 KH_AHEAD, -1};
   int v = switch_value(&sw);
   return v < 1 ? 1 : v > (int)KH_AHEAD ? KH_AHEAD : (uint32_t)v;
}

/* The allocator for the next commit (encode thread): the one in use, reset
 * if all its commits completed (done_upto reached its last), else as it is
 * while it has served fewer than KH_ALLOCATOR_COMMITS; then another that is
 * free, or a new one; with none, the one in use goes on. At the old pace
 * (ahead <= 8) every commit has a reset allocator, as before. Allocators
 * hold their memory: a light queue stays with one, a frame's burst of 23
 * commits takes three, and one not used for 4096 commits is released. */
static uint32_t
allocator_take(struct kh_queue *q, uint64_t no, uint64_t done, uint32_t ahead)
{
   uint32_t a = q->cur_allocator;
   const uint32_t share = ahead <= 8 ? 1 : KH_ALLOCATOR_COMMITS;
   if (q->allocator[a] && q->allocator_commit[a] > done &&
       q->allocator_used[a] >= share) {
      /* the free one used last (its memory is warm), else an empty slot */
      uint32_t best = UINT32_MAX, empty = UINT32_MAX;
      for (uint32_t i = 0; i < KH_ALLOCATORS; i++) {
         if (!q->allocator[i]) {
            if (empty == UINT32_MAX)
               empty = i;
         } else if (q->allocator_commit[i] <= done) {
            if (no - q->allocator_commit[i] > 4096) {
               /* free and long unused (a burst's): its memory goes back */
               mtl_release(q->allocator[i]);
               q->allocator[i] = NULL;
               if (empty == UINT32_MAX)
                  empty = i;
            } else if (best == UINT32_MAX ||
                       q->allocator_commit[i] > q->allocator_commit[best]) {
               best = i;
            }
         }
      }
      if (best != UINT32_MAX)
         a = best;
      else if (empty != UINT32_MAX)
         a = empty;
   }
   if (!q->allocator[a]) {
      q->allocator[a] = mtl_new_command_allocator(q->ctx->host->device);
      q->allocator_commit[a] = 0;
      q->allocator_used[a] = 0;
      if (!q->allocator[a])
         a = q->cur_allocator; /* go on with the one in use, if any */
   }
   if (q->allocator[a] && q->allocator_commit[a] <= done &&
       q->allocator_used[a]) {
      mtl_command_allocator_reset(q->allocator[a]);
      q->allocator_used[a] = 0;
   }
   q->cur_allocator = a;
   return a;
}

void
kh_encode_commit(struct kh_queue *q, struct kh_work *w)
{
   struct kh_ctx *c = q->ctx;
   /* Not more than kh_ahead() commits in flight. This wait is the queue's
    * back pressure (the ring fills behind it) and keeps completions inside
    * KH_WINDOW; a frame's commits do not reach it. */
   const uint32_t ahead = kh_ahead();
   uint64_t done;
   while (w->commit_no - (done = atomic_load_explicit(
                             (_Atomic uint64_t *)&q->done_upto,
                             memory_order_acquire)) > ahead) {
      if (atomic_load(&c->refused) || q->stop) {
         kh_commit_skipped(q, w);
         return;
      }
      struct timespec ts = {0, 20000};
      nanosleep(&ts, NULL);
   }
   if (w->flags & KOSM_COMMIT_SPARSE_BUFFER) {
      /* Linux submits sparse updates and blits on the same Vulkan queue.
       * Record these mappings here, in encode order, not while the ring
       * reads ahead of earlier copies. A failed submission loses the context. */
      for (uint32_t i = 0; i < w->bind.page_count; ++i)
         atomic_store_explicit(&w->sparse_buffer->sparse_pages[w->bind.first_page + i],
                               w->bind.heap_page != KOSM_SPARSE_UNMAP, memory_order_relaxed);
      if (kh_no_gpu)
         kh_commit_done(c, q->index, w->commit_no, w->flags, 0, 0, 0);
      else if (!kh_x_sparse_bind(q, w)) {
         kh_refuse_text(c, KOSM_ERR_NO_MEMORY, w->ring_end, KOSM_OP_COMMIT, "",
                        "sparse buffer mapping submission");
         kh_commit_skipped(q, w);
      }
      return;
   }
   const uint32_t a = allocator_take(q, w->commit_no, done, ahead);
   if (!q->allocator[a]) {
      kh_refuse_text(c, KOSM_ERR_NO_MEMORY, w->ring_end, KOSM_OP_COMMIT, "",
                     "no command allocator");
      kh_commit_skipped(q, w);
      return;
   }
   q->allocator_commit[a] = w->commit_no;
   q->allocator_used[a]++;

   void *pool = kh_x_pool_push();
   uint32_t err = KOSM_ERR_NONE;
   struct kh_batch batch = {.allocator = q->allocator[a]};
   struct kh_stream s;
   for (uint32_t i = 0; i < w->count && !err; i++) {
      if (!q->cmdbuf[i])
         q->cmdbuf[i] = mtl_new_command_buffer(c->host->device);
      memset(&s, 0, sizeof(s));
      s.c = c;
      s.q = q;
      s.cmd = q->cmdbuf[i];
      mtl_begin_command_buffer(s.cmd, q->allocator[a]);
      s.batch = &batch;
      batch.cmds[batch.count++] = s.cmd;
      err = encode_stream(&s, w->chunk[i]);
      if (err)
         end_encoder(&s);
      mtl_end_command_buffer(s.cmd);
      atomic_fetch_add(&c->host->st.stream_records, s.records);
   }
   if (err) {
      /* the stream record's words in the line (this thread's own
       * text: c->what and c->why are the ring thread's) */
      char what[200] = "";
      if (s.words) {
         memcpy(what, "stream record, ", 15);
         kh_describe(c, s.rec, s.words, what + 15, sizeof(what) - 15);
      }
      kh_refuse_text(c, err, w->ring_end, s.words ? kosm_hdr_op(s.rec[0]) : 0,
                     what, s.why);
      kh_x_pool_drain(&pool);
      kh_commit_skipped(q, w); /* any AS prefix has already completed */
      return;
   }
   if (kh_no_gpu) {
      /* the fuzz harness: encoded, never run (fuzz/kosm_host_fuzz.c) */
      kh_x_pool_drain(&pool);
      kh_commit_done(c, q->index, w->commit_no, w->flags, 0, 0, 0);
      return;
   }
   struct kh_feedback *f = malloc(sizeof(*f));
   f->ctx = c;
   f->queue = q->index;
   f->flags = w->flags;
   f->commit_no = w->commit_no;
   f->prefix_start = batch.gpu_start;
   f->prefix_end = batch.gpu_end;
   mtl_commit_options *opt = mtl_new_commit_options();
   mtl_commit_options_add_feedback_handler(opt, feedback, f);
   mtl_command_queue_commit(q->mtl_queue, batch.cmds, batch.count, opt);
   mtl_release(opt);
   kh_x_pool_drain(&pool);
}

void
kh_ctx_release_all(struct kh_ctx *c)
{
   for (uint32_t p = 0; p < KH_PAGES; p++) {
      if (!c->pages[p])
         continue;
      for (uint32_t i = 0; i < (1u << KH_PAGE_BITS); i++)
         kh_obj_release(atomic_load(&c->pages[p][i]));
      free(c->pages[p]);
      c->pages[p] = NULL;
   }
   for (uint32_t r = 0; r < c->regions_count; r++) {
      kh_region_release(c, atomic_load(&c->regions[r]));
      c->regions[r] = NULL;
   }
   c->graves_tail = &c->graves;
   while (c->graves) {
      struct kh_grave *g = c->graves;
      c->graves = g->next;
      release_as_children(g->as_children);
      kh_obj_release(g->obj);
      kh_region_release(c, g->region);
      free(g);
   }
   free(c->bufs);
   c->bufs = NULL;
   c->buf_count = c->buf_cap = 0;
}
