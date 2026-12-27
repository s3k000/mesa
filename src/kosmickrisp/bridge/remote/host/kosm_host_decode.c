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
#include "../../mtl_format.h"
#include "kosm_host_pipeline.h"
#include "kosm_host_surface.h"
#include "kosm_host_vdec.h"

#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <math.h>
#include <os/lock.h>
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

#if !defined(HAVE___BUILTIN_FFSLL) && (defined(__clang__) || defined(__GNUC__))
/* Standalone libkosm_host builds do not link libmesa_util. */
int util_ffs64(int64_t val);
int
util_ffs64(int64_t val)
{
   return __builtin_ffsll(val);
}
#endif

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
   _Atomic(struct kh_obj *) *page =
      atomic_load_explicit(&c->pages[id >> KH_PAGE_BITS], memory_order_acquire);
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
   _Atomic(struct kh_obj *) *page =
      atomic_load_explicit(&c->pages[p], memory_order_relaxed);
   if (!page) {
      page = calloc(1u << KH_PAGE_BITS, sizeof(*page));
      if (!page)
         return false;
      atomic_store_explicit(&c->pages[p], page, memory_order_release);
   }
   atomic_store_explicit(&page[id & ((1u << KH_PAGE_BITS) - 1)], o,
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

static uint64_t
buf_range_end(uint64_t gpu, uint64_t size)
{
   return size <= UINT64_MAX - gpu ? gpu + size : UINT64_MAX;
}

static bool
buf_range_add(struct kh_ctx *c, struct kh_obj *o)
{
   pthread_rwlock_wrlock(&c->buf_lock);
   if (c->buf_count == c->buf_cap) {
      uint32_t cap = c->buf_cap ? c->buf_cap * 2 : 64;
      struct kh_buf_range *m = realloc(c->bufs, cap * sizeof(*m));
      if (!m) {
         pthread_rwlock_unlock(&c->buf_lock);
         return false;
      }
      c->bufs = m;
      c->buf_cap = cap;
   }
   uint32_t lo = 0, hi = c->buf_count;
   while (lo < hi) {
      uint32_t mid = lo + (hi - lo) / 2;
      if (c->bufs[mid].gpu <= o->gpu)
         lo = mid + 1;
      else
         hi = mid;
   }
   if (lo < c->buf_count)
      memmove(&c->bufs[lo + 1], &c->bufs[lo],
              (c->buf_count - lo) * sizeof(*c->bufs));
   uint64_t prev = lo ? c->bufs[lo - 1].max_end : 0;
   uint64_t end = buf_range_end(o->gpu, o->size);
   uint64_t max_end = end > prev ? end : prev;
   c->bufs[lo] = (struct kh_buf_range){o->gpu, o->size, max_end, o};
   c->buf_count++;
   for (uint32_t i = lo + 1; i < c->buf_count && c->bufs[i].max_end < max_end; i++)
      c->bufs[i].max_end = max_end;
   pthread_rwlock_unlock(&c->buf_lock);
   return true;
}

static void
buf_range_remove(struct kh_ctx *c, struct kh_obj *o)
{
   pthread_rwlock_wrlock(&c->buf_lock);
   uint32_t lo = 0, hi = c->buf_count;
   while (lo < hi) {
      uint32_t mid = lo + (hi - lo) / 2;
      if (c->bufs[mid].gpu < o->gpu)
         lo = mid + 1;
      else
         hi = mid;
   }
   for (uint32_t i = lo; i < c->buf_count && c->bufs[i].gpu == o->gpu; i++) {
      if (c->bufs[i].obj == o) {
         c->buf_count--;
         if (i < c->buf_count)
            memmove(&c->bufs[i], &c->bufs[i + 1],
                    (c->buf_count - i) * sizeof(*c->bufs));
         uint64_t max_end = i ? c->bufs[i - 1].max_end : 0;
         for (uint32_t k = i; k < c->buf_count; k++) {
            uint64_t end = buf_range_end(c->bufs[k].gpu, c->bufs[k].size);
            if (end > max_end)
               max_end = end;
            if (c->bufs[k].max_end == max_end)
               break;
            c->bufs[k].max_end = max_end;
         }
         break;
      }
   }
   pthread_rwlock_unlock(&c->buf_lock);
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

/* RT v2 (kosm_host_as2_decode.h) */
static void as2_free(struct kh_obj *o);
static void as2_destroy(struct kh_ctx *c, struct kh_obj *o);
static void as2_grave_release(struct kh_ctx *c, struct kh_as2_grave *g, bool closing);
static void tiles_free(struct kh_obj *o);
static uint32_t tiled_texture_check(struct kh_ctx *c, const struct kosm_create_texture *t);
static uint32_t tiled_texture_new(struct kh_ctx *c, const struct kosm_create_texture *t, struct kh_obj *o);
static uint32_t create_tile_heap(struct kh_ctx *c, const struct kosm_create_heap *r);
static uint32_t create_tiled_buffer(struct kh_ctx *c, const struct kosm_create_buffer *b);
static void as2_taken_end(struct kh_ctx *c);
static void as2_ctx_end(struct kh_ctx *c);
static uint32_t as2_query(struct kh_ctx *c, const struct kosm_query_as_sizes2 *r, uint32_t arg);
static uint32_t as2_create(struct kh_ctx *c, const struct kosm_create_as2 *r, uint32_t arg);

static void
release_as_children(struct kh_as_children *children)
{
   if (children) {
      for (uint32_t i = 0; i < children->count; i++)
         kh_obj_release(children->objects[i]);
      free(children);
   }
}

/* Lets one hold on o go. With the last one o goes, and what is returned has one less. */
static struct kh_obj *
obj_release_one(struct kh_obj *o)
{
   if (atomic_load_explicit(&o->async_refs, memory_order_relaxed) != 0 &&
       atomic_fetch_sub_explicit(&o->async_refs, 1, memory_order_acq_rel) != 1)
      return NULL;
   if (o->as) {
      if (atomic_fetch_sub(&o->as->refs, 1) != 1)
         return NULL;
      release_as_children(o->as->children);
      free(o->as);
   }
   if (o->as2) {
      if (atomic_fetch_sub_explicit(&o->as2->refs, 1, memory_order_acq_rel) != 1)
         return NULL;
      as2_free(o);
   }
   if (o->as_bytes) /* ring thread or closer; other kinds may end elsewhere */
      o->ctx->as_bytes -= o->as_bytes;
   if (o->holds && --o->holds)
      return NULL; /* something else still has it */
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
   if (o->tiles)
      tiles_free(o);
   if (o->sparse_heap) {
      free(o->sparse_pages);
      kh_obj_release(o->sparse_heap);
   }
   if (o->range)
      kh_range_unref(o->range);
   if (o->surface_region)
      kh_region_release(o->ctx, o->surface_region);
   struct kh_obj *under = o->under;
   free(o);
   return under;
}

/* One after the other: a guest can make a view of a view as often as it likes. */
void
kh_obj_release(struct kh_obj *o)
{
   while (o)
      o = obj_release_one(o);
}

/* o lies in or over parent, or is a view of it, which stays, and stays resident, as long as o does:
 * Metal keeps the memory, but not in the context's residency set. The ring thread. */
static void
lies_under(struct kh_obj *o, struct kh_obj *parent)
{
   parent->holds += parent->holds ? 1 : 2; /* the table's, too */
   o->under = parent;
}

/* The buffer a reference names, if it names one. */
static struct kh_obj *
ref_buffer(struct kh_ctx *c, struct kosm_ref ref)
{
   return ref.region != KOSM_REGION_PRIVATE && (ref.region & KOSM_REF_BUFFER_BIT)
             ? kh_obj_get(c, ref.region & ~KOSM_REF_BUFFER_BIT, KH_BUFFER) : NULL;
}

void
kh_region_release(struct kh_ctx *c, struct kh_region *r)
{
   if (!r || atomic_fetch_sub_explicit(&r->refs, 1, memory_order_acq_rel) != 1)
      return;
   if (r->surface)
      kosm_host_surface_close(r->surface);
   if (r->over) {
      /* The set holds what was taken out of it until it is committed, and
       * this context may commit nothing more for a long time: committed
       * here (the ring thread, as at a COMMIT), so that the buffer goes
       * and the surface's free can be answered. */
      if (c && c->residency) {
         mtl_residency_set_remove_allocation(c->residency, r->over);
         mtl_residency_set_commit(c->residency);
         c->residency_dirty = false;
      }
      mtl_release(r->over);
   }
   if (r->buffer) {
      if (c && c->residency) {
         mtl_residency_set_remove_allocation(c->residency, r->buffer);
         c->residency_dirty = true;
      }
      mtl_release(r->buffer);
   }
   if (r->pieces)
      kh_pieces_unmap(r->ptr, r->size);
   else if (r->ptr && r->host && r->host->cfg.unmap)
      r->host->cfg.unmap(r->host->cfg.user, r->ctx_index, r->id, r->ptr, r->size);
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
   if (atomic_load_explicit(&c->is_vk_split, memory_order_acquire) && c->queues > 0)
      g->pos[0] = atomic_load_explicit((_Atomic uint64_t *)&c->hdr->ring_head,
                                       memory_order_acquire);
   /* append: region frees are answered in free_seq order. At the kept
    * tail: a walk to the end made a burst of destroys quadratic (40,000
    * views: 31 us a destroy, most of it the walk) */
   if (!c->graves_tail)
      c->graves_tail = &c->graves;
   *c->graves_tail = g;
   c->graves_tail = &g->next;
   atomic_store_explicit(&c->has_graves, true, memory_order_release);
   atomic_fetch_add_explicit(&c->reap_seq, 1, memory_order_release);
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
   if (r)
      atomic_store_explicit(&r->buried, true, memory_order_seq_cst);
   bury_grave(c, g);
}

/* ring thread: release what no commit uses any more. When max_graves or
 * max_regions is non-zero, stop after that budget and set c->reap_more so
 * the ring thread yields back to K_SHOW / COMMIT between chunks. */
void
kh_reap_budget(struct kh_ctx *c, uint32_t max_graves, uint32_t max_regions)
{
   if (!atomic_load_explicit(&c->has_graves, memory_order_acquire)) {
      c->reap_more = false;
      return;
   }
   struct kh_grave *ready = NULL, **tail = &ready;
   bool more_ready = false;
   uint32_t n_graves = 0, n_regions = 0;
   pthread_mutex_lock(&c->compl_lock);
   const uint64_t seq = atomic_load_explicit(&c->reap_seq, memory_order_relaxed);
   const uint64_t unpin_seq = atomic_load_explicit(&c->host->vk_unpin_seq, memory_order_acquire);
   struct kh_grave **p = &c->graves;
   bool blocked_free = false;
   /* A map freed before publication belongs only to its job. Its grave
    * has no region pointer. Hold this and all later acknowledgements
    * until the job has released its pages, even if a grave allocation
    * failed or the mapper is processing the frees in a different order. */
   uint32_t mapping_free = 0;
   if (*p) {
      for (struct kh_map_job *j = c->maps; j; j = j->next)
         if (j->free_seq && (!mapping_free || j->free_seq < mapping_free))
            mapping_free = j->free_seq;
   }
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
      if (g->region && atomic_load_explicit(&g->region->refs, memory_order_acquire) > 1)
         done = false;
      /* region frees stay in order behind an earlier one still in use */
      const bool region_free = g->region || g->free_seq;
      if (region_free &&
          (blocked_free || (mapping_free && g->free_seq >= mapping_free)))
         done = false;
      if (!done) {
         if (region_free)
            blocked_free = true;
         p = &g->next;
         continue;
      }
      if ((max_graves && n_graves >= max_graves) ||
          (max_regions && g->region && n_regions >= max_regions)) {
         more_ready = true;
         break;
      }
      *p = g->next;
      g->next = NULL;
      *tail = g;
      tail = &g->next;
      n_graves++;
      if (g->region)
         n_regions++;
   }
   if (!*p)
      c->graves_tail = p; /* the next of the last grave kept, or &graves */
   atomic_store_explicit(&c->has_graves, c->graves != NULL, memory_order_release);
   c->reap_more = more_ready;
   if (!more_ready) {
      c->reap_seen = seq;
      c->vk_unpin_seen = unpin_seq;
   }
   pthread_mutex_unlock(&c->compl_lock);

   bool freed = false;
   const bool released = ready != NULL;
   while (ready) {
      struct kh_grave *g = ready;
      ready = g->next;
      release_as_children(g->as_children);
      as2_grave_release(c, g->as2, false);
      if (g->obj_refs > 1)
         g->obj->holds -= g->obj_refs - 1;
      kh_obj_release(g->obj);
      if (g->region)
         kh_region_release(c, g->region);
      if (g->free_seq) {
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
   if (released && (!more_ready || freed) && c->residency_dirty && c->residency) {
      mtl_residency_set_commit(c->residency);
      c->residency_dirty = false;
   }
   if (freed) {
      atomic_store_explicit((_Atomic uint64_t *)&c->kctx->free_done,
                            c->pending_free_seq, memory_order_release);
      kh_maybe_irq(c, KOSM_WAIT_CLOSE);
   }
}

void
kh_reap(struct kh_ctx *c)
{
   kh_reap_budget(c, 0, 0);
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
   atomic_fetch_add_explicit((_Atomic uint64_t *)&c->hdr->values_seq, 1,
                             memory_order_release);
   atomic_fetch_add_explicit((_Atomic uint64_t *)&c->kctx->values_seq, 1,
                             memory_order_release);
   c->values_dirty = true;
}

/* ------------------------------------------------------------------------
 * Regions (kernel ring)
 * ------------------------------------------------------------------------ */

/* Only touches this private region and immutable host/context fields.
 * The kernel keeps a PAGES table and its pages through free_done/closed.
 * kh_pieces_map copies the table once before checking and remapping it. */
static uint32_t
region_map(struct kh_ctx *c, const struct kosm_k_region_new *rn, struct kh_region *r)
{
   struct kosm_host *h = c->host;
   if (rn->kind == KOSM_REGION_PAGES) {
      char why[160] = "";
      r->ptr = kh_pieces_map(h, c->index, r->id, kosm_u64_get(rn->where),
                             rn->mapping_id, rn->size, why, sizeof(why));
      r->pieces = r->ptr != NULL;
      if (!r->ptr)
         kh_log(h, KOSM_HOST_LOG_WARN, "ctx %u: region %u refused: %s",
                c->index, r->id, why);
   } else {
      r->ptr = h->cfg.map(h->cfg.user, c->index, r->id, rn->kind,
                          kosm_u64_get(rn->where), rn->size);
   }
   if (!r->ptr || ((uintptr_t)r->ptr & (KOSM_HOST_PAGE - 1)))
      return KOSM_ERR_REGION;
   if (atomic_load_explicit(&c->is_vk_split, memory_order_acquire)) {
      r->buffer = NULL;
      r->gpu = 0;
      return KOSM_ERR_NONE;
   }
   r->buffer = kh_x_buffer_nocopy(h->device, r->ptr, r->size,
                                  rn->flags & KOSM_REGION_WRITE_COMBINED);
   if (!r->buffer)
      return KOSM_ERR_NO_MEMORY;
   r->gpu = mtl_buffer_get_gpu_address(r->buffer);
   return KOSM_ERR_NONE;
}

/* A region which never entered the table or residency set. */
static void
region_discard(struct kh_ctx *c, struct kh_region *r)
{
   struct kosm_host *h = c->host;
   if (r->surface)
      kosm_host_surface_close(r->surface);
   if (r->over)
      mtl_release(r->over);
   if (r->buffer)
      mtl_release(r->buffer);
   if (r->pieces)
      kh_pieces_unmap(r->ptr, r->size);
   else if (r->ptr && h->cfg.unmap)
      h->cfg.unmap(h->cfg.user, c->index, r->id, r->ptr, r->size);
   free(r);
}

static void
region_publish(struct kh_ctx *c, struct kh_region *r)
{
   if (r->buffer && kh_ensure_residency(c)) {
      mtl_residency_set_add_allocation(c->residency, r->buffer);
      c->residency_dirty = true;
   }
   atomic_store_explicit(&c->regions[r->id], r, memory_order_release);
   uint32_t want = r->id + 1;
   uint32_t cur = atomic_load_explicit(&c->regions_hi, memory_order_relaxed);
   while (want > cur &&
          !atomic_compare_exchange_weak_explicit(&c->regions_hi, &cur, want,
                                                 memory_order_release,
                                                 memory_order_relaxed))
      ;
}

static void
region_answer(struct kh_ctx *c, const struct kosm_k_region_new *rn, uint64_t gpu,
              uint32_t status)
{
   struct kosm_region_slot *slot =
      (struct kosm_region_slot *)(c->block + c->regions_offset) + rn->region;
   slot->gpu_base = gpu;
   slot->size = rn->size;
   slot->status = status;
   atomic_store_explicit((_Atomic uint32_t *)&slot->serial, rn->serial,
                         memory_order_release);
   kh_values_bumped(c);
   if (atomic_load_explicit(&c->is_vk_split, memory_order_acquire))
      kh_vk_ctx_wake(c);
}

#include "kosm_host_map.h"
#include "kosm_host_pipe_async.h"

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
   uint32_t status = KOSM_ERR_NONE;
   struct kh_region *r = NULL;

   struct kh_map_job *prior = c->maps ? map_find(c, id) : NULL;
   if (prior)
      prior->superseded = true; /* never overwrite this newer slot answer */
   if (kh_region_get(c, id) || (prior && !prior->free_seq)) {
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
   r->host = h;
   r->ctx_index = c->index;
   atomic_init(&r->refs, 1);
   if (rn->kind == KOSM_REGION_SURFACE) {
      /* the mapper's IOSurface by mapping id (module checks the
       * record against it); no buffer, no GPU address */
      char why[160] = "";
      if (rn->mapping_id & KOSM_SURFACE_OWN) {
         if (kh_vdec_is_surface(rn->mapping_id)) {
            uint32_t vw = 0, vh = 0, vfourcc = 0;
            void *iosurf = kh_vdec_retain_iosurface(rn->mapping_id, &vw, &vh, &vfourcc);
            if (iosurf)
               r->surface = kosm_host_surface_open_vdec(rn, iosurf, vfourcc, why, sizeof(why));
            if (!r->surface) {
               kh_log(h, KOSM_HOST_LOG_WARN, "ctx %u: vdec surface region %u refused: %s",
                      c->index, id, iosurf ? why : "vdec surface not bound");
               status = KOSM_ERR_REGION;
               goto answer;
            }
            atomic_store_explicit(&c->regions[id], r, memory_order_release);
            goto answer;
         }
         /* one of the helper's own keeping (1.9): either backed directly by a
          * helper-owned IOSurface for zero-copy scanout, or a buffer over the
          * surface's guest pages; r->over holds the kh_own reference until
          * Metal lets go of it */
         void *iosurface = NULL;
         r->over = kh_own_region_open(h, rn, &iosurface, why, sizeof(why));
         if (r->over) {
            if (iosurface) {
               r->surface = kosm_host_surface_open_iosurface(rn, iosurface, why,
                                                             sizeof(why));
               kosm_host_surface_release_cf(iosurface);
            } else {
               r->surface = kosm_host_surface_open_over(rn, r->over, why,
                                                        sizeof(why));
            }
         }
         if (!r->surface) {
            kh_log(h, KOSM_HOST_LOG_WARN, "ctx %u: surface region %u refused: %s",
                   c->index, id, why);
            status = KOSM_ERR_REGION;
            goto answer;
         }
         if (!atomic_load_explicit(&c->is_vk_split, memory_order_acquire)) {
            if (!kh_ensure_residency(c)) {
               status = KOSM_ERR_NO_MEMORY;
               goto answer;
            }
            mtl_residency_set_add_allocation(c->residency, r->over);
            c->residency_dirty = true;
         }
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
   if (h->mapper && rn->size >= KH_MAP_MIN && map_queue(c, rn, r))
      return;
   status = region_map(c, rn, r);
   if (status == KOSM_ERR_NONE)
      region_publish(c, r);

answer:
   if (status != KOSM_ERR_NONE && r) {
      region_discard(c, r);
      r = NULL;
   }
   region_answer(c, rn, r ? r->gpu : 0, status);
}

void
kh_region_free(struct kh_ctx *c, const struct kosm_k_region_free *rf)
{
   struct kh_region *r;
   if (atomic_load_explicit(&c->is_vk_split, memory_order_acquire)) {
      pthread_mutex_lock(&c->compl_lock);
      r = kh_region_get(c, rf->region);
      if (r && r->serial != rf->serial)
         r = NULL;
      if (r)
         atomic_store_explicit(&c->regions[rf->region], NULL,
                               memory_order_release);
      pthread_mutex_unlock(&c->compl_lock);
   } else {
      r = kh_region_get(c, rf->region);
      if (r && r->serial != rf->serial)
         r = NULL;
      if (r)
         atomic_store_explicit(&c->regions[rf->region], NULL,
                               memory_order_release);
   }
   if (!r && c->maps && rf->free_seq) {
      struct kh_map_job *j = map_find(c, rf->region);
      if (j && !j->free_seq && j->rn.serial == rf->serial)
         j->free_seq = rf->free_seq;
   }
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
   if (kind == KH_LIBRARY || kind == KH_FUNCTION ||
       kind == KH_RENDER_PIPELINE || kind == KH_COMPUTE_PIPELINE)
      atomic_init(&o->async_refs, 1);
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

/* Metal's rules for a texture of these fields, whatever its memory. */
static uint32_t
texture_shape_check(struct kh_ctx *c, const struct kosm_create_texture *t)
{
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
             c->host->dp->caps.sample_counts);
      return KOSM_ERR_RANGE;
   }
   CHECK(t->flags & ~(KOSM_TEXTURE_LINEAR | KOSM_TEXTURE_OPTIMIZED | KOSM_TEXTURE_HEAP |
                      KOSM_TEXTURE_TILED | KOSM_TEXTURE_BLOCKS | KOSM_TEXTURE_CODES), KOSM_ERR_RANGE);
   CHECK((t->flags & (KOSM_TEXTURE_BLOCKS | KOSM_TEXTURE_CODES)) && !(t->flags & KOSM_TEXTURE_TILED), KOSM_ERR_RANGE);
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
   return KOSM_ERR_NONE;
}

static uint32_t
create_texture(struct kh_ctx *c, const struct kosm_create_texture *t)
{
   struct kosm_host *h = c->host;
   CHECK(t->id >= c->values_count, KOSM_ERR_ID);
   CHECK(t->pad, KOSM_ERR_OP);
   uint32_t err = texture_shape_check(c, t);
   if (!err && (t->flags & KOSM_TEXTURE_TILED))
      err = tiled_texture_check(c, t);
   if (err)
      return err;
   const struct kh_format *f = kh_format(t->pixel_format);
   const bool tb = t->type == MTL_TEXTURE_TYPE_TEXTURE_BUFFER;

   struct kh_obj *o;
   err = new_obj(c, t->id, KH_TEXTURE, &o);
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
   o->root_tex_id = o->id;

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
      atomic_fetch_add_explicit(&sr->refs, 1, memory_order_relaxed);
      o->surface_region = sr;
      o->resident = 1;
      mtl_residency_set_add_allocation(c->residency, o->mtl);
      c->residency_dirty = true;
   } else if (t->flags & KOSM_TEXTURE_TILED) {
      err = tiled_texture_new(c, t, o);
      if (err) {
         kh_obj_release(o);
         return err;
      }
   } else if (t->flags & KOSM_TEXTURE_HEAP) {
      if (t->linear_stride) {
         kh_why(c, "heap texture with linear_stride");
         free(o);
         return KOSM_ERR_RANGE;
      }
      struct kh_obj *hp = kh_obj_get(c, t->memory.region, KH_HEAP);
      if (!hp || !hp->mtl || hp->sparse_backing || hp->tile_heap) {
         free(o);
         return KOSM_ERR_ID;
      }
      if ((uint64_t)t->memory.offset >= hp->size) {
         free(o);
         return KOSM_ERR_REGION;
      }
      o->mtl = kh_x_texture_heap(hp->mtl, t->memory.offset, t);
      lies_under(o, hp);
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
      struct kh_obj *buf = ref_buffer(c, t->memory);
      if (buf && buf->sparse_heap) {
         free(o);
         return KOSM_ERR_RANGE;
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
      if (buf)
         lies_under(o, buf);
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
      struct kh_obj *buf = ref_buffer(c, t->memory);
      if (buf && (buf->sparse_heap || buf->tiles)) {
         kh_why(c, "linear texture: over a buffer without memory of its own");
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
      if (buf)
         lies_under(o, buf);
   }
   uint64_t value = o->mtl ? mtl_texture_get_gpu_resource_id(o->mtl) : 0;
   o->gpu_resource_id = value;
   o->target = o->mtl && kh_x_is_target(o->mtl);
   uint32_t status = o->mtl ? KOSM_ERR_NONE : KOSM_ERR_NO_MEMORY;
   err = publish(c, o);
   value_write(c, t->id, t->serial, value, err ? err : status);
   return err;
}

static uint32_t
vdec_import_texture(struct kh_ctx *c, const struct kosm_vdec_import *v,
                    uint32_t plane)
{
   if (plane > KOSM_VDEC_PLANE_BGRA || v->flags) {
      kh_why(c, "vdec import: bad plane %u or flags %#x", plane, v->flags);
      return KOSM_ERR_RANGE;
   }
   if (!kh_vdec_is_surface(v->surface_id)) {
      kh_why(c, "vdec import: surface %#x not in vdec range", v->surface_id);
      return KOSM_ERR_REGION;
   }
   struct kh_obj *o;
   uint32_t err = new_obj(c, v->id, KH_TEXTURE, &o);
   if (err)
      return err;

   uint32_t w = 0, h = 0, mtl_fmt = 0;
   o->mtl = kh_vdec_retain_plane_texture(c->host, v->surface_id, plane, &w, &h,
                                         &mtl_fmt);
   if (!o->mtl) {
      kh_why(c, "vdec import: surface %#x plane %u not bound", v->surface_id,
             plane);
      free(o);
      return KOSM_ERR_REGION;
   }
   o->width = w;
   o->height = h;
   o->depth = 1;
   o->layers = 1;
   o->format = (uint16_t)mtl_fmt;
   o->type = MTL_TEXTURE_TYPE_2D;
   o->levels = 1;
   o->samples = 1;
   o->root_tex_id = o->id;
   o->resident = 1;
   mtl_residency_set_add_allocation(c->residency, o->mtl);
   c->residency_dirty = true;

   uint64_t value = mtl_texture_get_gpu_resource_id(o->mtl);
   o->gpu_resource_id = value;
   o->target = kh_x_is_target(o->mtl);
   err = publish(c, o);
   value_write(c, v->id, v->serial, value, err ? err : KOSM_ERR_NONE);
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
   const struct kh_format *pf = kh_format(p->format);
   if (pf && kh_view_class(kh_format(v->pixel_format)) != kh_view_class(pf)) {
      kh_why(c, "Metal makes no view of format %u of a texture of format %u",
             v->pixel_format, p->format);
      return KOSM_ERR_RANGE;
   }
   if (kh_linear_format(v->pixel_format) != kh_linear_format(p->format) &&
       !kh_x_is_format_view(p->mtl)) {
      kh_why(c, "a view of format %u of a texture of format %u made without PixelFormatView",
             v->pixel_format, p->format);
      return KOSM_ERR_RANGE;
   }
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
   /* Not over a surface: that texture holds a region, and frees of regions are
    * answered in order. A view the guest forgot would keep all later ones. */
   if (!p->surface_region)
      lies_under(o, p);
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
   /* num_layers counts a cube's faces one by one */
   o->type = p->type == MTL_TEXTURE_TYPE_CUBE || p->type == MTL_TEXTURE_TYPE_CUBE_ARRAY
                ? MTL_TEXTURE_TYPE_2D_ARRAY : p->type;
   o->root_tex_id = p->root_tex_id ? p->root_tex_id : p->id;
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
   o->gpu_resource_id = value;
   o->target = o->mtl && kh_x_is_target(o->mtl);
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
   /* coordinates in texels: no mipmaps, no anisotropy, and addresses that
    * clamp (0 edge, 4 zero, 5 border) */
   for (uint32_t i = 0; !s->normalized && i < 3; i++)
      if (s->mip_filter || s->max_anisotropy > 1 || (s->address[i] >= 1 && s->address[i] <= 3))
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
 * at its length, a NAME with its 0, and where a function's parts begin: the
 * code inside its section, the metadata at the start of a group. Metal reads
 * these parts lazily, at the first pipeline that names a function, and
 * asserts on one that ends early ("Invalid library file/data (unexpected end
 * of file)"); a function without a VERS crashes it while it refuses the
 * pipeline. In the helper, that is every context's end. Checked here, on the
 * helper's copy.
 *
 * Not checked: what a metadata field says, the versions (Metal refuses a
 * library with one it does not know) and the bitcode, which Metal's compiler
 * reads in a process of its own and answers with an error. */
static uint64_t
le(const uint8_t *p, unsigned n)
{
   uint64_t v = 0;
   for (unsigned i = 0; i < n; i++)
      v |= (uint64_t)p[i] << (8 * i);
   return v;
}

/* the tagged fields in [at, end), ending with ENDT at end; MDSZ's and
 * OFFT's data to *mdsz and *offt when asked, which also asks for a NAME,
 * a TYPE and a VERS (a function's entry) */
static bool
metallib_fields(const uint8_t *b, uint64_t at, uint64_t end,
                const uint8_t **mdsz, const uint8_t **offt)
{
   bool name = false, type = false, vers = false;
   while (at + 4 <= end) {
      if (!memcmp(b + at, "ENDT", 4))
         return at + 4 == end && (!offt || (name && type && vers));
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
      vers |= !memcmp(b + at, "VERS", 4) && n == 8;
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

/* Groups of a u32 length and their fields, back to back, filling a section.
 * Where each starts: a bit for each byte of the section, to be freed; NULL
 * when they are damaged (or no memory). */
static uint8_t *
metallib_groups(const uint8_t *b, uint64_t at, uint64_t size)
{
   uint8_t *starts = calloc(1, size / 8 + 1);
   for (uint64_t i = 0; starts && i < size;) {
      const uint64_t n = size - i < 8 ? 0 : le(b + at + i, 4);
      if (n < 4 || n > size - i - 4 ||
          !metallib_fields(b, at + i + 4, at + i + 4 + n, NULL, NULL)) {
         free(starts);
         return NULL;
      }
      starts[i / 8] |= 1u << (i % 8);
      i += 4 + n;
   }
   return starts;
}

/* a function's metadata: at a group's start, or none in an empty section */
static bool
metallib_group_at(const uint8_t *starts, uint64_t size, uint64_t off)
{
   return size ? off < size && (starts[off / 8] >> (off % 8) & 1) : !off;
}

/* the function list, with the groups' starts of the sections behind it */
static bool
metallib_functions_ok(struct kh_ctx *c, const uint8_t *b, uint64_t size, const uint64_t at[4],
                      const uint64_t len[4], const uint8_t *const starts[2])
{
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
      if (offt && (!metallib_group_at(starts[0], len[1], le(offt, 8)) ||
                   !metallib_group_at(starts[1], len[2], le(offt + 8, 8)) ||
                   le(offt + 16, 8) > len[3] ||
                   (mdsz && le(mdsz, 8) > len[3] - le(offt + 16, 8)))) {
         kh_why(c, "metallib: function entry %llu points out of its sections",
                (unsigned long long)i);
         return false;
      }
      e += n;
   }
   if (e != list_end) {
      kh_why(c, "metallib: the function list's length");
      return false;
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
   uint8_t *starts[2] = {metallib_groups(b, at[1], len[1]), metallib_groups(b, at[2], len[2])};
   bool ok = starts[0] && starts[1];
   if (!ok)
      kh_why(c, "metallib: the metadata after the function list");
   else
      ok = metallib_functions_ok(c, b, size, at, len, (const uint8_t *const *)starts);
   free(starts[0]);
   free(starts[1]);
   return ok;
}

static uint32_t
create_library(struct kh_ctx *c, const struct kosm_create_library *l,
               uint32_t arg, uint64_t pos)
{
   if (arg > KOSM_LIBRARY_MSL || l->pad)
      return KOSM_ERR_OP;
   if (arg == KOSM_LIBRARY_METALLIB &&
       (l->msl_version || l->math_mode || l->math_fp_functions))
      return KOSM_ERR_OP;
   if (arg == KOSM_LIBRARY_MSL &&
       (l->math_mode > MTL_MATH_MODE_FAST ||
        l->math_fp_functions > MTL_MATH_FLOATING_POINT_FUNCTIONS_PRECISE ||
        (l->msl_version != 0 &&
         !(l->msl_version >= 0x10001 && l->msl_version <= 0x10002) &&
         !(l->msl_version >= 0x20000 && l->msl_version <= 0x20004) &&
         !(l->msl_version >= 0x30000 && l->msl_version <= 0x30002) &&
         !(l->msl_version >= 0x40000 && l->msl_version <= 0x40001))))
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
   struct kosm_create_library rec = *l;
   struct kh_pipe_async *pa = c->host->pipe_async;
   if (pa) {
      /* Fast hit stays synchronous on the ring thread. */
      o->mtl = kosm_host_library_lookup(c->host->pipelines, &rec, copy);
      if (o->mtl) {
         free(copy);
         return publish(c, o);
      }
      /* Too much waits for the workers already: this one here, which holds the
       * ring back until they have caught up a little. */
      const bool taken = pipe_blob_take(pa, l->size);
      struct kh_pipe_job *j = taken ? calloc(1, sizeof(*j)) : NULL;
      if (taken && !j)
         pipe_blob_give(pa, l->size);
      if (j) {
         atomic_store_explicit(&o->state, KH_OBJ_PENDING, memory_order_relaxed);
         err = publish(c, o);
         if (err) {
            pipe_blob_give(pa, l->size);
            free(j);
            free(copy);
            return err;
         }
         j->obj = o;
         j->kind = KH_PIPE_JOB_LIBRARY;
         j->ring_pos = pos;
         j->u.lib.rec = rec;
         j->u.lib.copy = copy;
         pipe_obj_retain(o);
         pipe_enqueue(c, KH_PIPE_LANE_LIB, j);
         return KOSM_ERR_NONE;
      }
   }
   o->mtl = kosm_host_library_get(c->host->pipelines, &rec, copy);
   free(copy);
   if (!o->mtl)
      atomic_fetch_add(&c->host->st.refusals, 1);
   return publish(c, o);
}

static uint32_t
create_function(struct kh_ctx *c, const uint32_t *rec, uint32_t words, uint64_t pos)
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
   uint32_t lib_st = atomic_load_explicit(&lib->state, memory_order_acquire);
   if (lib_st == KH_OBJ_FAILED)
      return KOSM_ERR_ID;
   if (lib_st == KH_OBJ_PENDING && c->host->pipe_async) {
      struct kh_obj *o;
      uint32_t err = new_obj(c, f->id, KH_FUNCTION, &o);
      if (err)
         return err;
      struct kh_pipe_job *j = calloc(1, sizeof(*j));
      if (!j) {
         free(o);
         return KOSM_ERR_NO_MEMORY;
      }
      atomic_store_explicit(&o->state, KH_OBJ_PENDING, memory_order_relaxed);
      err = publish(c, o);
      if (err) {
         free(j);
         return err;
      }
      j->obj = o;
      j->kind = KH_PIPE_JOB_FUNCTION;
      j->ring_pos = pos;
      j->u.fn.lib = lib;
      j->u.fn.lib_id = f->library;
      memcpy(j->u.fn.name, name, f->name_bytes);
      pipe_obj_retain(o);
      pipe_obj_retain(lib);
      pipe_enqueue(c, KH_PIPE_LANE_FN, j);
      return KOSM_ERR_NONE;
   }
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

/* Classic pipeline descriptors require the split depth and stencil
 * formats. Exclude texture-only views such as X32_Stencil8. */
static bool
logic_attachments_ok(uint16_t depth, uint16_t stencil)
{
   const struct kh_format *d = kh_format(depth);
   const struct kh_format *s = kh_format(stencil);
   return (!depth || (d && d->cls == KH_FMT_DEPTH)) &&
          (!stencil || (s && s->cls == KH_FMT_STENCIL && s->bytes));
}

/* Metal asserts on a pipeline with a colour format it cannot render to (block
 * compressed, depth, stencil), with blending of integers, and with alpha to
 * coverage from an integer attachment 0, and so ends the helper. A fragment
 * function of another type than its attachment and a sample count the GPU does
 * not have are an error of Metal's, the pipeline's alone. */
static uint32_t
pipeline_color_check(struct kh_ctx *c, const uint16_t color_format[KOSM_MAX_COLOR],
                     const struct kosm_blend blend[KOSM_MAX_COLOR],
                     uint32_t arg)
{
   bool write_mask_allowed = arg & KOSM_PL_WRITE_MASK;
   if (!(arg & KOSM_PL_LOGIC_ENABLE) && (arg & KOSM_PL_LOGIC_MASK))
      return KOSM_ERR_OP;
   for (uint32_t i = 0; i < KOSM_MAX_COLOR; i++) {
      const struct kosm_blend *b = &blend[i];
      const struct kh_format *f = kh_format(color_format[i]);
      if (color_format[i] && !kh_format_renderable(f)) {
         kh_why(c, "colour %u: pixel format %u is no render target", i, color_format[i]);
         return KOSM_ERR_RANGE;
      }
      if ((!write_mask_allowed && b->pad) || (write_mask_allowed && b->pad > 0xf) ||
          (b->enabled && (arg & KOSM_PL_LOGIC_ENABLE)) ||
          b->enabled > 1 || b->src_rgb > 18 || b->dst_rgb > 18 ||
          b->src_alpha > 18 || b->dst_alpha > 18 || b->op_rgb > 4 ||
          b->op_alpha > 4)
         return (!write_mask_allowed && b->pad) ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      if (f && b->enabled && !kh_format_blendable(f)) {
         kh_why(c, "colour %u: pixel format %u does not blend", i, color_format[i]);
         return KOSM_ERR_RANGE;
      }
   }
   if ((arg & KOSM_PL_ALPHA_TO_COVERAGE) && color_format[0] &&
       !kh_format_blendable(kh_format(color_format[0]))) {
      kh_why(c, "alpha to coverage: pixel format %u of colour 0 has no alpha for it",
             color_format[0]);
      return KOSM_ERR_RANGE;
   }
   return KOSM_ERR_NONE;
}

static uint32_t
create_render_pipeline(struct kh_ctx *c,
                       const struct kosm_create_render_pipeline *p,
                       uint32_t arg, uint64_t pos)
{
   const bool multi = arg & KOSM_PL_MULTI_DRAW;
   if (multi && !(c->host->dp->caps.features & KOSM_FEATURE_MULTI_DRAW))
      return KOSM_ERR_OP;
   arg &= ~KOSM_PL_MULTI_DRAW;
   if (arg & KOSM_PL_LOGIC_ENABLE) {
      if (!(c->host->dp->caps.features & KOSM_FEATURE_LOGIC_OP) ||
          (arg & ~(KOSM_PL_WRITE_MASK | KOSM_PL_ALPHA_TO_COVERAGE |
                   KOSM_PL_LOGIC_ENABLE | KOSM_PL_LOGIC_MASK)))
         return KOSM_ERR_OP;
      if (!logic_attachments_ok(p->depth_format, p->stencil_format))
         return KOSM_ERR_RANGE;
   } else if (arg > 1) {
      return KOSM_ERR_OP;
   }
   struct kh_obj *vs = p->vertex ? kh_obj_get(c, p->vertex, KH_FUNCTION) : NULL;
   struct kh_obj *fs =
      p->fragment ? kh_obj_get(c, p->fragment, KH_FUNCTION) : NULL;
   if ((p->vertex && !vs) || (p->fragment && !fs) || !vs)
      return KOSM_ERR_ID;
   uint32_t vs_st = atomic_load_explicit(&vs->state, memory_order_acquire);
   uint32_t fs_st = fs ? atomic_load_explicit(&fs->state, memory_order_acquire) : KH_OBJ_READY;
   if (vs_st == KH_OBJ_FAILED || fs_st == KH_OBJ_FAILED)
      return KOSM_ERR_ID;
   const bool pending = vs_st == KH_OBJ_PENDING || fs_st == KH_OBJ_PENDING;
   /* a function of another kind in a stage is no function for Metal, which
    * asserts on it when it builds the pipeline */
   if (!pending &&
       ((vs->fn_type && vs->fn_type != KH_FN_VERTEX) ||
        (fs && fs->fn_type && fs->fn_type != KH_FN_FRAGMENT))) {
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
   uint32_t err = pipeline_color_check(c, p->color_format, p->blend, arg);
   if (err)
      return err;
   struct kh_obj *o;
   err = new_obj(c, p->id, KH_RENDER_PIPELINE, &o);
   if (err)
      return err;
   struct kosm_create_render_pipeline rec = *p;
   o->multi_draw = multi;
   /* the raster sample count the pipeline is built with (checked
    * against the pass's at its first draw) */
   o->samples = p->raster_samples ? p->raster_samples : 1;
   memcpy(o->color_format, p->color_format, sizeof(o->color_format));
   o->bare = zero(p->color_format, sizeof(p->color_format)) && !p->depth_format && !p->stencil_format;
   if (arg & KOSM_PL_LOGIC_ENABLE) {
      /* built with a classic descriptor (logic_formats) */
      const bool packed = p->depth_format == MTL_PIXEL_FORMAT_Z32_FLOAT &&
                          p->stencil_format == MTL_PIXEL_FORMAT_S8_UINT;
      o->ds_fixed = true;
      o->depth_format = packed ? MTL_PIXEL_FORMAT_Z32_FLOAT_S8X24_UINT : p->depth_format;
      o->stencil_format = packed ? MTL_PIXEL_FORMAT_Z32_FLOAT_S8X24_UINT : p->stencil_format;
   }
   if (pending && c->host->pipe_async) {
      struct kh_pipe_job *j = calloc(1, sizeof(*j));
      if (!j) {
         free(o);
         return KOSM_ERR_NO_MEMORY;
      }
      atomic_store_explicit(&o->state, KH_OBJ_PENDING, memory_order_relaxed);
      err = publish(c, o);
      if (err) {
         free(j);
         return err;
      }
      j->obj = o;
      j->kind = KH_PIPE_JOB_RENDER_PIPELINE;
      j->ring_pos = pos;
      j->u.render.rec = rec;
      j->u.render.vs = vs;
      j->u.render.fs = fs;
      pipe_obj_retain(o);
      pipe_obj_retain(vs);
      pipe_obj_retain(fs);
      pipe_enqueue(c, KH_PIPE_LANE_PSO, j);
      return KOSM_ERR_NONE;
   }
   o->pl = kosm_host_pipeline_render(c->host->pipelines, &rec, vs->mtl,
                                    fs ? fs->mtl : NULL);
   return publish(c, o);
}

static uint32_t
create_mesh_pipeline(struct kh_ctx *c,
                     const struct kosm_create_mesh_pipeline *p,
                     uint32_t arg, uint64_t pos)
{
   if (!(c->host->dp->caps.features & KOSM_FEATURE_MESH) || p->pad ||
       (arg & ~(0xfu | KOSM_PL_LOGIC_ENABLE | KOSM_PL_LOGIC_MASK)))
      return KOSM_ERR_OP;
   if (arg & KOSM_PL_LOGIC_ENABLE) {
      if (!(c->host->dp->caps.features & KOSM_FEATURE_LOGIC_OP))
         return KOSM_ERR_OP;
      if (!logic_attachments_ok(p->logic_depth, p->logic_stencil))
         return KOSM_ERR_RANGE;
   } else if (p->logic_depth || p->logic_stencil)
      return KOSM_ERR_OP;
   struct kh_obj *of = p->object_fn ? kh_obj_get(c, p->object_fn, KH_FUNCTION) : NULL;
   struct kh_obj *mf = p->mesh_fn ? kh_obj_get(c, p->mesh_fn, KH_FUNCTION) : NULL;
   struct kh_obj *ff = p->fragment_fn ? kh_obj_get(c, p->fragment_fn, KH_FUNCTION) : NULL;
   if ((p->object_fn && !of) || !mf || (p->fragment_fn && !ff))
      return KOSM_ERR_ID;
   uint32_t of_st = of ? atomic_load_explicit(&of->state, memory_order_acquire) : KH_OBJ_READY;
   uint32_t mf_st = atomic_load_explicit(&mf->state, memory_order_acquire);
   uint32_t ff_st = ff ? atomic_load_explicit(&ff->state, memory_order_acquire) : KH_OBJ_READY;
   if (of_st == KH_OBJ_FAILED || mf_st == KH_OBJ_FAILED || ff_st == KH_OBJ_FAILED)
      return KOSM_ERR_ID;
   const bool pending =
      of_st == KH_OBJ_PENDING || mf_st == KH_OBJ_PENDING || ff_st == KH_OBJ_PENDING;
   if (!pending &&
       ((of && of->fn_type && of->fn_type != KH_FN_OBJECT) ||
        (mf->fn_type && mf->fn_type != KH_FN_MESH) ||
        (ff && ff->fn_type && ff->fn_type != KH_FN_FRAGMENT))) {
      kh_why(c, "mesh pipeline fn types object %u mesh %u frag %u (8, 7, 2 wanted)",
             of ? of->fn_type : 0, mf->fn_type, ff ? ff->fn_type : 0);
      return KOSM_ERR_ID;
   }
   if ((p->raster_samples && !samples_ok(p->raster_samples)) ||
       p->rasterization > 1 || p->max_amplification > 8 ||
       p->payload_bytes > 16384u)
      return KOSM_ERR_RANGE;
   uint32_t err = pipeline_color_check(c, p->color_format, p->blend, arg);
   if (err)
      return err;
   struct kh_obj *o;
   err = new_obj(c, p->id, KH_RENDER_PIPELINE, &o);
   if (err)
      return err;
   struct kosm_create_mesh_pipeline rec = *p;
   o->samples = p->raster_samples ? p->raster_samples : 1;
   o->mesh = true;
   memcpy(o->color_format, p->color_format, sizeof(o->color_format));
   o->bare = zero(p->color_format, sizeof(p->color_format)) && !p->logic_depth && !p->logic_stencil;
   if (pending && c->host->pipe_async) {
      struct kh_pipe_job *j = calloc(1, sizeof(*j));
      if (!j) {
         free(o);
         return KOSM_ERR_NO_MEMORY;
      }
      atomic_store_explicit(&o->state, KH_OBJ_PENDING, memory_order_relaxed);
      err = publish(c, o);
      if (err) {
         free(j);
         return err;
      }
      j->obj = o;
      j->kind = KH_PIPE_JOB_MESH_PIPELINE;
      j->ring_pos = pos;
      j->u.mesh.rec = rec;
      j->u.mesh.of = of;
      j->u.mesh.mf = mf;
      j->u.mesh.ff = ff;
      pipe_obj_retain(o);
      pipe_obj_retain(of);
      pipe_obj_retain(mf);
      pipe_obj_retain(ff);
      pipe_enqueue(c, KH_PIPE_LANE_PSO, j);
      return KOSM_ERR_NONE;
   }
   o->pl = kosm_host_pipeline_mesh(c->host->pipelines, &rec,
                                   of ? of->mtl : NULL, mf->mtl,
                                   ff ? ff->mtl : NULL);
   return publish(c, o);
}

static uint32_t
create_compute_pipeline(struct kh_ctx *c,
                        const struct kosm_create_compute_pipeline *p,
                        uint64_t pos)
{
   struct kh_obj *fn = kh_obj_get(c, p->function, KH_FUNCTION);
   if (!fn)
      return KOSM_ERR_ID;
   uint32_t fn_st = atomic_load_explicit(&fn->state, memory_order_acquire);
   if (fn_st == KH_OBJ_FAILED)
      return KOSM_ERR_ID;
   const bool pending = fn_st == KH_OBJ_PENDING;
   if (!pending && fn->fn_type && fn->fn_type != KH_FN_KERNEL) {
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
   if (pending && c->host->pipe_async) {
      struct kh_pipe_job *j = calloc(1, sizeof(*j));
      if (!j) {
         free(o);
         return KOSM_ERR_NO_MEMORY;
      }
      atomic_store_explicit(&o->state, KH_OBJ_PENDING, memory_order_relaxed);
      err = publish(c, o);
      if (err) {
         free(j);
         return err;
      }
      j->obj = o;
      j->kind = KH_PIPE_JOB_COMPUTE_PIPELINE;
      j->ring_pos = pos;
      j->u.compute.rec = rec;
      j->u.compute.fn = fn;
      pipe_obj_retain(o);
      pipe_obj_retain(fn);
      pipe_enqueue(c, KH_PIPE_LANE_PSO, j);
      return KOSM_ERR_NONE;
   }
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
   if (!kh_ensure_nothing(c))
      return KOSM_ERR_NO_MEMORY;
   struct kh_obj *o;
   uint32_t err = new_obj(c, a->id, KH_ARG_TABLE, &o);
   if (err)
      return err;
   /* All the buffers a function may name, whatever the guest asked for: Metal
    * takes no table that has fewer than its function names, and more cost
    * nothing (40.8 ns a draw with a new address, with 3 as with 31, M6). */
   if (arg) {
      o->mtl = kh_x_arg_table(c->host->device, 31, arg);
   } else {
      mtl_argument_table_descriptor *d = mtl_new_argument_table_descriptor();
      mtl_set_max_buffer_binding_count(d, 31);
      o->mtl = mtl_new_argument_table(c->host->device, d);
      mtl_release(d);
   }
   o->max_buffers = a->max_buffers;
   o->max_textures = arg;
   if (!o->mtl) {
      free(o);
      return KOSM_ERR_NO_MEMORY;
   }
   kh_x_table_empty(o->mtl, 31, arg, c->nothing_gpu);
   o->arg_imps = kh_imp_arg_table(o->mtl);
   return publish(c, o);
}

static uint32_t
create_heap(struct kh_ctx *c, const struct kosm_create_heap *hp, uint32_t arg)
{
   const bool sparse = hp->kind == KOSM_HEAP_SPARSE_BACKING;
   if ((sparse && !(c->host->dp->caps.features & KOSM_FEATURE_SPARSE_BUFFER_BIND)) ||
       arg || hp->kind > KOSM_HEAP_TILES || hp->pad[0] || hp->pad[1])
      return KOSM_ERR_OP;
   if (hp->kind == KOSM_HEAP_TILES)
      return create_tile_heap(c, hp);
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
      o->range_heap = true;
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
   o->sparse_backing = sparse;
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
   o->gpu_resource_id = resource;
   if (resource) {
      mtl_residency_set_add_allocation(c->residency, o->mtl);
      c->residency_dirty = o->resident = true;
      o->as_bytes = kh_x_as_allocated(o->mtl); /* counts, but is never refused for it */
      c->as_bytes += o->as_bytes;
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
   if (arg == KOSM_BUFFER_TILED)
      return create_tiled_buffer(c, b);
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
      if (!hp || !hp->sparse_backing)
         return KOSM_ERR_ID;
      if (offset || b->options != 0x20 || size % KOSM_SPARSE_PAGE)
         return KOSM_ERR_RANGE;
   } else if (b->heap_id) {
      hp = kh_obj_get(c, b->heap_id, KH_HEAP);
      if (!hp || hp->sparse_backing)
         return KOSM_ERR_ID;
      over_range = hp->range_heap;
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
      void *own[2];
      if (!c->tiles_ready && kh_x_tiles_own(c->host->device, own)) {
         mtl_residency_set_add_allocation(c->residency, own[0]);
         mtl_residency_set_add_allocation(c->residency, own[1]);
         c->tiles_ready = true;
      }
      o->sparse_pages = calloc(size / KOSM_SPARSE_PAGE, sizeof(*o->sparse_pages));
      if (o->sparse_pages)
         o->mtl = kh_x_new_sparse_buffer(c->host->device, size);
      hp->holds += hp->holds ? 1 : 2;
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
   } else if (!hp || hp->mtl) { /* else the heap got no memory, and so has the buffer none */
      o->mtl = kh_x_new_buffer(c->host->device, hp ? hp->mtl : NULL,
                               offset, size, b->options);
   }
   if (hp && !sparse && !over_range) /* one over a range holds that, and is resident itself */
      lies_under(o, hp);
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
   pthread_mutex_lock(&c->compl_lock);
   if (atomic_load_explicit(&c->gone, memory_order_relaxed)) {
      pthread_mutex_unlock(&c->compl_lock);
      return;
   }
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
   pthread_mutex_unlock(&c->compl_lock);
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
   if (p->count == 0 || p->count > 4096u) /* Metal makes none larger */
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
      if (o->kind == KH_AS2)
         as2_destroy(c, o);
      kh_bury(c, o, NULL, 0);
   }
   return KOSM_ERR_NONE;
}

void
kh_staged_flush(struct kh_ctx *c)
{
   if (!c->staged_head)
      return;
   const uint32_t queue = c->staged_queue;
   struct kh_queue *q = &c->q[queue];
   struct kh_work *head = c->staged_head;
   struct kh_work *tail = c->staged_tail;
   c->staged_head = NULL;
   c->staged_tail = NULL;
   c->staged_count = 0;
   c->staged_cmds = 0;
   pthread_mutex_lock(&c->compl_lock);
   q->handed = tail->commit_no;
   c->pending_pos[queue] = tail->ring_end;
   pthread_mutex_unlock(&c->compl_lock);
   pthread_mutex_lock(&q->lock);
   if (q->tail)
      q->tail->next = head;
   else
      q->head = head;
   q->tail = tail;
   pthread_cond_signal(&q->cond);
   pthread_mutex_unlock(&q->lock);
}

static uint32_t
hand(struct kh_ctx *c, uint32_t queue, struct kh_work *w)
{
   if (c->staged_head)
      kh_staged_flush(c);
   struct kh_queue *q = &c->q[queue];
   if (!kh_queue_start(c, queue)) {
      if (w->op == KOSM_OP_QUEUE_WAIT_CTX && w->wait_event)
         mtl_release(w->wait_event);
      kh_work_free(w);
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

#include "kosm_host_tiles_decode.h"

static uint32_t
commit(struct kh_ctx *c, const uint32_t *rec, uint32_t words, uint32_t arg,
       uint64_t end)
{
   const struct kosm_commit *cm = (const void *)rec;
   uint32_t queue = arg & 0xf, count = ((arg >> 4) & 0xf) + 1;
   uint32_t flags = arg >> 8;
   if (flags & KOSM_COMMIT_TILES)
      return commit_tiles(c, rec, words, arg, end);
   const bool sparse = flags & KOSM_COMMIT_SPARSE_BUFFER;
   const uint32_t payload_words = sparse ? KOSM_WORDS(struct kosm_sparse_buffer_range)
                                         : 2 * count;
   if (words != KOSM_WORDS(*cm) + payload_words || cm->pad ||
       (flags & ~(KOSM_COMMIT_FEEDBACK | KOSM_COMMIT_SPARSE_BUFFER | KOSM_COMMIT_AS)))
      return KOSM_ERR_OP;
   if ((flags & KOSM_COMMIT_AS) &&
       (sparse || !(c->host->dp->caps.features2 & KOSM_FEATURE2_RT_V2)))
      return KOSM_ERR_OP;
   if (sparse && (count != 1 ||
                  !(c->host->dp->caps.features & KOSM_FEATURE_SPARSE_BUFFER_BIND)))
      return KOSM_ERR_OP;
   if (queue >= c->queues)
      return KOSM_ERR_RANGE;
   if (sparse || (c->staged_head && c->staged_queue != queue))
      kh_staged_flush(c);
   const uint64_t prev_handed =
      (c->staged_head && c->staged_queue == queue) ? c->staged_tail->commit_no
                                                   : c->q[queue].handed;
   uint64_t no = kosm_u64_get(cm->commit_no);
   if (no != prev_handed + 1)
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
   /* its turn, in ring order. The queues' own numbers go up with it: what is
    * staged is of this queue, or was handed over above */
   if (flags & KOSM_COMMIT_AS)
      w->as_seq = ++c->as_seq;
   const uint32_t max_c = kh_queue_coalesce_target(&c->q[queue], NULL);
   if (!sparse && max_c > 1) {
      if (c->staged_head &&
          (c->staged_count >= max_c || c->staged_cmds + count > KH_COALESCE_MAX_CMDS))
         kh_staged_flush(c);
      if (!kh_queue_start(c, queue)) {
         free(w);
         return KOSM_ERR_NO_MEMORY;
      }
      w->t_handed = mach_absolute_time();
      if (c->staged_tail)
         c->staged_tail->next = w;
      else
         c->staged_head = w;
      c->staged_tail = w;
      c->staged_queue = queue;
      c->staged_count++;
      c->staged_cmds += count;
      if (c->staged_count >= max_c || c->staged_cmds >= KH_COALESCE_MAX_CMDS)
         kh_staged_flush(c);
      atomic_fetch_add(&c->host->st.commits, 1);
      atomic_fetch_add_explicit(&c->commits_made, 1, memory_order_relaxed);
      return KOSM_ERR_NONE;
   }
   uint32_t err = hand(c, queue, w);
   if (err)
      return err;
   atomic_fetch_add(&c->host->st.commits, 1);
   atomic_fetch_add_explicit(&c->commits_made, 1, memory_order_relaxed);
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
queue_wait_ctx(struct kh_ctx *c, const struct kosm_queue_wait_ctx *r,
               uint32_t arg, uint64_t end)
{
   if (r->pad)
      return KOSM_ERR_OP;
   if (arg >= c->queues)
      return arg & ~0xfu ? KOSM_ERR_OP : KOSM_ERR_RANGE;
   if (r->producer_ctx >= KOSM_MAX_CONTEXTS ||
       r->producer_queue >= KOSM_MAX_QUEUES)
      return KOSM_ERR_RANGE;
   const uint64_t commit_no = kosm_u64_get(r->producer_commit_no);
   struct kosm_host *h = c->host;
   struct kh_ctx *prod = h->ctx[r->producer_ctx];
   if (!commit_no || !prod || prod->open_serial != r->producer_open_serial ||
       r->producer_queue >= prod->queues ||
       atomic_load_explicit(&prod->refused, memory_order_acquire))
      return KOSM_ERR_NONE;
   /* Metal queues are already FIFO in commit order: same context & queue needs no wait. */
   if (prod == c && r->producer_queue == arg)
      return KOSM_ERR_NONE;
   void *ev = kh_acquire_wait_event(h, r->producer_ctx, r->producer_queue,
                                    r->producer_open_serial, commit_no, false,
                                    c->index);
   if (!ev)
      return KOSM_ERR_NONE;
   if (atomic_load_explicit(&c->refused, memory_order_acquire)) {
      mtl_release(ev);
      return KOSM_ERR_NONE;
   }
   struct kh_work *w = calloc(1, sizeof(*w));
   if (!w) {
      mtl_release(ev);
      return KOSM_ERR_NO_MEMORY;
   }
   w->op = KOSM_OP_QUEUE_WAIT_CTX;
   w->wait_event = ev;
   w->value = commit_no;
   w->ring_end = end;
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
   if (op == KOSM_OP_VK_INIT)
      return kh_vk_ctx_init(c->host, c, rec, words, pos);
   if (op >= KOSM_OP_VK_INIT && op <= KOSM_OP_VK_WAIT_GATE)
      return KOSM_ERR_OP;
   if (!kh_ensure_residency(c))
      return KOSM_ERR_NO_MEMORY;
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
      return create_library(c, (const void *)rec, arg, pos);
   case KOSM_OP_CREATE_FUNCTION:
      if (arg)
         return KOSM_ERR_OP;
      return create_function(c, rec, words, pos);
   case KOSM_OP_CREATE_RENDER_PIPELINE:
      FIXED(struct kosm_create_render_pipeline);
      return create_render_pipeline(c, (const void *)rec, arg, pos);
   case KOSM_OP_CREATE_MESH_PIPELINE:
      FIXED(struct kosm_create_mesh_pipeline);
      return create_mesh_pipeline(c, (const void *)rec, arg, pos);
   case KOSM_OP_CREATE_COUNTER_HEAP:
      FIXED(struct kosm_create_counter_heap);
      return create_counter_heap(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_COMPUTE_PIPELINE:
      FIXED(struct kosm_create_compute_pipeline);
      if (arg)
         return KOSM_ERR_OP;
      return create_compute_pipeline(c, (const void *)rec, pos);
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
   case KOSM_OP_QUERY_AS_SIZES2:
      FIXED(struct kosm_query_as_sizes2);
      if (!(c->host->dp->caps.features2 & KOSM_FEATURE2_RT_V2))
         return KOSM_ERR_OP;
      return as2_query(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_AS2:
      FIXED(struct kosm_create_as2);
      if (!(c->host->dp->caps.features2 & KOSM_FEATURE2_RT_V2))
         return KOSM_ERR_OP;
      return as2_create(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_HEAP:
      FIXED(struct kosm_create_heap);
      return create_heap(c, (const void *)rec, arg);
   case KOSM_OP_CREATE_BUFFER:
      FIXED(struct kosm_create_buffer);
      return create_buffer(c, (const void *)rec, arg);
   case KOSM_OP_VDEC_IMPORT:
      FIXED(struct kosm_vdec_import);
      return vdec_import_texture(c, (const void *)rec, arg);
   case KOSM_OP_QUERY_TILED_TEXTURE:
      FIXED(struct kosm_query_tiled_texture);
      return query_tiled_texture(c, (const void *)rec, arg);
   case KOSM_OP_DESTROY:
      return destroy(c, rec, words, arg);
   case KOSM_OP_COMMIT:
      return commit(c, rec, words, arg, end);
   case KOSM_OP_QUEUE_SIGNAL:
   case KOSM_OP_QUEUE_WAIT:
   case KOSM_OP_QUEUE_WAIT_GATE:
      FIXED(struct kosm_queue_event);
      return queue_event(c, (const void *)rec, op, arg, end);
   case KOSM_OP_QUEUE_WAIT_CTX:
      FIXED(struct kosm_queue_wait_ctx);
      return queue_wait_ctx(c, (const void *)rec, arg, end);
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

struct kh_table_state {
   struct kh_obj *table;
   uint64_t last[31];
   uint32_t set;                    /* bit per binding */
};

#define KH_RP_DIRTY_RASTER        (1u << 0)
#define KH_RP_DIRTY_DEPTH_STENCIL (1u << 1)
#define KH_RP_DIRTY_STENCIL_REF   (1u << 2)
#define KH_RP_DIRTY_DEPTH_BIAS    (1u << 3)
#define KH_RP_DIRTY_DEPTH_BOUNDS  (1u << 4)
#define KH_RP_DIRTY_BLEND_COLOR   (1u << 5)
#define KH_RP_DIRTY_FILL_MODE     (1u << 6)
#define KH_RP_DIRTY_VIEWPORTS     (1u << 7)
#define KH_RP_DIRTY_SCISSORS      (1u << 8)

/* Replays of a mesh range's body the fuzz harness encodes (kh_no_gpu), of
 * the up to 2^22 a count may ask for: each repeats the same checks. */
#define KH_NO_GPU_REPLAYS 64u

/* On the GPU a range's replays wait for the work so far whenever this many
 * encoders were begun or bytes of records read since the last time. Metal keeps
 * what is encoded until the GPU has run it, about 20 KiB an encoder: a count
 * of 2^22 over a body of one empty encoder would take 80 GiB. */
#define KH_REPLAY_ENCODERS 1024u
#define KH_REPLAY_BYTES    (1u << 20)

struct kh_rp_att_sig {
   void *mtl;
   uint32_t tex_id;
   uint32_t root_tex_id;
   uint16_t format;
   uint8_t samples;
   uint32_t level;
   uint32_t slice;
   uint32_t plane;
   bool is_3d;
   uint8_t init_store;
   uint8_t eff_store;
   bool resolve;
   void *resolve_mtl;
};

/* what an attachment is, as S_STORE_ACTION's arg names it */
enum kh_att_kind { KH_ATT_COLOR, KH_ATT_DEPTH, KH_ATT_STENCIL };

struct kh_rp_sig {
   uint32_t color_mask;
   bool has_depth;
   bool has_stencil;
   bool has_vis;
   struct kosm_ref vis_ref;
   uint16_t width, height, layers;
   uint8_t raster_samples;
   uint8_t positions;
   struct mtl_sample_position pos[16];
   struct kh_rp_att_sig color[KOSM_MAX_COLOR];
   struct kh_rp_att_sig depth;
   struct kh_rp_att_sig stencil;
};

struct kh_stream {
   struct kh_ctx *c;
   struct kh_region *r;               /* current chunk's region */
   uint64_t pos;                      /* in it */
   uint32_t chunks;
   struct kh_region *mesh_region;
   uint64_t mesh_pos, mesh_bytes;
   uint64_t mesh_waited;              /* mesh_bytes when the GPU was last waited for */
   uint32_t mesh_left;
   uint32_t mesh_encoders;            /* begun since then */
   uint32_t rec[256];                 /* the copy of the current record */
   uint32_t words;
   char why[96];                      /* the check that failed, if it says */
   /* encoder state */
   struct kh_batch *batch;
   uint64_t commit_no;
   void *cmd;
   void *enc;
   uint32_t enc_kind;                 /* 0 none, 1 render, 2 compute */
   bool rp_deferred;                  /* render endEncoding deferred for RP merge */
   bool rp_mergeable;                 /* active render pass is hazard-free for merge */
   uint32_t rp_state_dirty;           /* KH_RP_DIRTY_* state modified in active RP */
   struct kh_rp_sig rp_sig;           /* active render pass attachment/area signature */
   uint32_t rt_width, rt_height;
   uint32_t rt_samples;               /* the pass's raster sample count */
   struct kh_obj *render_pipeline, *compute_pipeline;
   bool render_pipeline_set, compute_pipeline_set;
   bool skip_draws;
   uint8_t raster_state;
   bool raster_set;
   uint32_t compute_max_threads;      /* the set pipeline's */
   void *compute_table;               /* the compute encoder's, NULL: none yet */
   uint32_t render_tables;            /* the render encoder's stages that have one */
   struct kh_table_state *cur_table;
   struct kh_table_state tables[MAX_TABLES];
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
   /* cached ObjC IMP tables (sampled once per commit / pass) */
   bool use_imp;
   const struct kh_render_enc_imps *render_imps;
   const struct kh_compute_enc_imps *compute_imps;
};

/* Late barriers. kk ends every encoder with barrierAfterStages(ALL, ALL); on
 * AGX that producer barrier makes a render pass's endEncoding add a compute
 * encoder of its own (encodeSyncCompute...), one more GPU command a pass.
 * When such a barrier is an encoder's last record, it is held and put on the
 * queue's next encoder as barrierAfterQueueStages with the same stages; the
 * consumer barrier adds no encoder. Same order: every later encoder of the
 * queue waits for this one through the chain. The switch: late_barrier(). */

/* A switch of the helper: an environment variable (else deflt), which a
 * switch file holding a number overrides. Only an explicit file_env variable
 * is polled dynamically (every 250 ms, for an A/B inside one running game) so
 * normal runs do zero clock/file syscalls on the hot path. When neither
 * variable is set, GUESTHOUSE_SUPPORT_DIR/kosm/<name> (or
 * ~/Library/Application Support/Guesthouse/kosm/<name>) is checked once at
 * initialization. GUESTHOUSE_KOSM_NO_SWITCH_FILES=1 disables all switch files. */
struct kh_switch {
   const char *env, *file_env, *name;
   int deflt;
   _Atomic int v;                     /* -1: not read yet */
   _Atomic uint64_t next_ns;
   const char *file;
   char path[1024];
};

static bool
switch_files_disabled(void)
{
   const char *disabled = getenv("GUESTHOUSE_KOSM_NO_SWITCH_FILES");
   return disabled && strcmp(disabled, "1") == 0;
}

static bool
switch_read_file(const char *path, int *out)
{
   FILE *f = fopen(path, "r");
   if (!f)
      return false;
   int x = 0;
   bool ok = fscanf(f, "%d", &x) == 1;
   fclose(f);
   if (ok)
      *out = x > 0 ? x : 0;
   return ok;
}

/* Called once per switch, under the initialization lock.
 * Returns a dynamically watched path only when sw->file_env is explicitly set. */
static const char *
switch_file(struct kh_switch *sw, const char *e)
{
   (void)e;
   if (switch_files_disabled())
      return NULL;
   const char *file = getenv(sw->file_env);
   return (file && *file) ? file : NULL;
}

static const char *
switch_fallback_path(struct kh_switch *sw)
{
   const char *support = getenv("GUESTHOUSE_SUPPORT_DIR");
   const char *base = support ? support : getenv("HOME");
   if (!base || !*base)
      return NULL;
   const char *suffix = support ? "" : "/Library/Application Support/Guesthouse";
   int len = snprintf(sw->path, sizeof(sw->path), "%s%s/kosm/%s", base, suffix, sw->name);
   return len >= 0 && (size_t)len < sizeof(sw->path) ? sw->path : NULL;
}

static int
switch_value(struct kh_switch *sw)
{
   int now = atomic_load_explicit(&sw->v, memory_order_acquire);
   if (__builtin_expect(now < 0, 0)) {
      static pthread_mutex_t init_lock = PTHREAD_MUTEX_INITIALIZER;
      pthread_mutex_lock(&init_lock);
      now = atomic_load_explicit(&sw->v, memory_order_relaxed);
      if (now < 0) {
         const char *e = getenv(sw->env);
         const char *file_env = getenv(sw->file_env);
         const char *file = switch_file(sw, e);
         sw->file = file;
         now = e ? atoi(e) : sw->deflt;
         if (now < 0)
            now = 0;
         /* Preserve explicit empty *_FILE suppression (do not fall back to the
          * support folder when the env var is present but empty). */
         if (!file_env && !e && !switch_files_disabled()) {
            const char *fallback = switch_fallback_path(sw);
            if (fallback)
               switch_read_file(fallback, &now);
         }
         atomic_store_explicit(&sw->v, now, memory_order_release);
      }
      pthread_mutex_unlock(&init_lock);
   }
   if (__builtin_expect(sw->file != NULL, 0)) {
      uint64_t t = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
      if (t >= atomic_load_explicit(&sw->next_ns, memory_order_relaxed)) {
         atomic_store_explicit(&sw->next_ns, t + 250000000ull, memory_order_relaxed);
         if (switch_read_file(sw->file, &now))
            atomic_store_explicit(&sw->v, now, memory_order_release);
      }
   }
   return now;
}

/* Off unless GUESTHOUSE_KOSM_CLOSE_INLINE=1; switch file
 * GUESTHOUSE_KOSM_CLOSE_INLINE_FILE or kosm/close-inline (0 or 1), read at
 * most every 250 ms, so both ways can be compared in one boot. */
bool
kh_close_inline(void)
{
   static struct kh_switch sw = {"GUESTHOUSE_KOSM_CLOSE_INLINE",
                                 "GUESTHOUSE_KOSM_CLOSE_INLINE_FILE",
                                 "close-inline", 0, -1};
   return switch_value(&sw) > 0;
}

/* The ring thread's priority (kosm_host_ring.c, raise_follow). 1 (default):
 * timeshare 63 while the thread sleeps most of its 20 ms window, base priority
 * while it works more than half of it; 2: time-constraint RT for comparison;
 * 0: as started (USER_INITIATED QoS). Checks GUESTHOUSE_KOSM_RAISE first,
 * falling back to GUESTHOUSE_KOSM_RING_QOS (and switch files). */
int
kh_ring_qos(void)
{
   static struct kh_switch sw_raise = {"GUESTHOUSE_KOSM_RAISE",
                                       "GUESTHOUSE_KOSM_RAISE_FILE",
                                       "raise", 1, -1};
   static struct kh_switch sw_legacy = {"GUESTHOUSE_KOSM_RING_QOS",
                                        "GUESTHOUSE_KOSM_RING_QOS_FILE",
                                        "ring-qos", 1, -1};
   const char *e_raise = getenv(sw_raise.env);
   const char *f_raise = getenv(sw_raise.file_env);
   if (e_raise || f_raise)
      return switch_value(&sw_raise);
   if (getenv(sw_legacy.env) || getenv(sw_legacy.file_env))
      return switch_value(&sw_legacy);
   return switch_value(&sw_raise);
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

/* Adaptive submit coalescing configuration:
 * Returns 0 for adaptive ("auto", default), or explicit numeric cap 1..16.
 * Checks GUESTHOUSE_KOSM_COALESCE first, falling back to legacy
 * GUESTHOUSE_KOSM_COMMIT_COALESCE (and its switch file). */
int
kh_coalesce_config_mode(void)
{
   static _Atomic int cached = -1;
   int mode = atomic_load_explicit(&cached, memory_order_acquire);
   if (__builtin_expect(mode >= 0, 1))
      return mode;

   const char *e = getenv("GUESTHOUSE_KOSM_COALESCE");
   if (e && *e) {
      if (strcmp(e, "auto") == 0) {
         mode = 0;
      } else {
         int v = atoi(e);
         if (v <= 1)
            mode = 1;
         else if (v > (int)KH_COALESCE_MAX_COMMITS)
            mode = (int)KH_COALESCE_MAX_COMMITS;
         else
            mode = v;
      }
      atomic_store_explicit(&cached, mode, memory_order_release);
      return mode;
   }

   static struct kh_switch sw = {"GUESTHOUSE_KOSM_COMMIT_COALESCE",
                                 "GUESTHOUSE_KOSM_COMMIT_COALESCE_FILE",
                                 "commit-coalesce", 1, -1};
   const char *legacy = getenv(sw.env);
   if (legacy && strcmp(legacy, "auto") == 0) {
      atomic_store_explicit(&cached, 0, memory_order_release);
      return 0;
   }
   int v = switch_value(&sw);
   if (v <= 0)
      mode = 1;
   else if (v == 1)
      mode = 0; /* default: adaptive auto */
   else
      mode = v > (int)KH_COALESCE_MAX_COMMITS ? (int)KH_COALESCE_MAX_COMMITS : v;
   /* Only freeze cache when no live switch file is active. */
   if (!sw.file)
      atomic_store_explicit(&cached, mode, memory_order_release);
   return mode;
}

uint32_t
kh_adaptive_coalesce_target(int config_mode, uint64_t in_flight,
                            bool is_vk_split, bool sem_chained)
{
   if (config_mode > 0)
      return (uint32_t)config_mode;
   if (in_flight == 0)
      return 1u;
   if (in_flight == 1)
      return 2u;
   return (is_vk_split && sem_chained) ? 8u : KH_COALESCE_DEFAULT_COMMITS;
}

uint32_t
kh_queue_coalesce_target(const struct kh_queue *q, bool *adaptive_idle_out)
{
   const int mode = kh_coalesce_config_mode();
   const uint64_t sub = atomic_load_explicit(&q->submitted_seq, memory_order_acquire);
   const uint64_t done = atomic_load_explicit((_Atomic uint64_t *)&q->done_upto,
                                              memory_order_acquire);
   const uint64_t in_flight = sub > done ? sub - done : 0;
   const uint32_t target = kh_adaptive_coalesce_target(mode, in_flight, false, false);
   if (adaptive_idle_out)
      *adaptive_idle_out = (mode == 0 && in_flight == 0);
   return target;
}

/* Upper bound for commit coalescing batch capacity (1..16). */
uint32_t
kh_commit_coalesce_max(void)
{
   int mode = kh_coalesce_config_mode();
   return mode == 0 ? KH_COALESCE_DEFAULT_COMMITS : (uint32_t)mode;
}

/* Conservative driver-side render-pass merging: 1 (default) enables, 0 disables. */
bool
kh_rp_merge_enabled(void)
{
   static struct kh_switch sw = {"GUESTHOUSE_KOSM_RP_MERGE",
                                 "GUESTHOUSE_KOSM_RP_MERGE_FILE",
                                 "rp-merge", 1, -1};
   return switch_value(&sw) > 0;
}

/* Cached ObjC IMP dispatch: 1 (default) enables, 0 falls back to objc_msgSend. */
bool
kh_imp_cache_enabled(void)
{
   static struct kh_switch sw = {"GUESTHOUSE_KOSM_IMP_CACHE",
                                 "GUESTHOUSE_KOSM_IMP_CACHE_FILE",
                                 "imp-cache", 1, -1};
   return switch_value(&sw) > 0;
}

static inline const struct kh_common_enc_imps *
stream_common_imps(const struct kh_stream *s)
{
   if (s->enc_kind == 1)
      return s->render_imps ? &s->render_imps->common : NULL;
   if (s->enc_kind == 2)
      return s->compute_imps ? &s->compute_imps->common : NULL;
   return NULL;
}

static inline bool
stream_obj_wait(struct kh_stream *s, struct kh_obj *o)
{
   uint32_t st = atomic_load_explicit(&o->state, memory_order_acquire);
   if (__builtin_expect(st == KH_OBJ_READY, 1))
      return true;
   if (st == KH_OBJ_FAILED)
      return false;
   if (s->q && s->q->coalesce.commit_count > 0)
      kh_coalesce_flush(s->q, KH_FLUSH_COMPILE_WAIT);
   return kh_obj_wait_slow(s->c, o);
}

static inline void *
stream_pipeline_get(struct kh_stream *s, struct kh_obj *o)
{
   if (!stream_obj_wait(s, o) || !o->pl)
      return NULL;
   if (__builtin_expect(!kosm_host_pipeline_ready(o->pl), 0) &&
       s->q && s->q->coalesce.commit_count > 0)
      kh_coalesce_flush(s->q, KH_FLUSH_COMPILE_WAIT);
   return kosm_host_pipeline_get_unless(o->pl, &s->c->refused);
}

static inline void
imp_barrier_after_stages(const struct kh_stream *s, uint32_t after, uint32_t before)
{
   const struct kh_common_enc_imps *ci = stream_common_imps(s);
   if (__builtin_expect(ci && ci->barrier_after_stages, 1))
      ci->barrier_after_stages(s->enc, ci->sel_barrier_after_stages, after, before,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   else
      mtl_barrier_after_stages(s->enc, after, before,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

static inline void
imp_barrier_after_encoder_stages(const struct kh_stream *s, uint32_t after, uint32_t before)
{
   const struct kh_common_enc_imps *ci = stream_common_imps(s);
   if (__builtin_expect(ci && ci->barrier_after_encoder_stages, 1))
      ci->barrier_after_encoder_stages(s->enc, ci->sel_barrier_after_encoder_stages,
                                       after, before,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   else
      mtl_barrier_after_encoder_stages(s->enc, after, before,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

static inline void
imp_barrier_after_queue_stages(const struct kh_stream *s, uint32_t after, uint32_t before)
{
   const struct kh_common_enc_imps *ci = stream_common_imps(s);
   if (__builtin_expect(ci && ci->barrier_after_queue_stages, 1))
      ci->barrier_after_queue_stages(s->enc, ci->sel_barrier_after_queue_stages,
                                     after, before,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   else
      mtl_barrier_after_queue_stages(s->enc, after, before,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

static inline void
imp_set_address(const struct kh_stream *s, const struct kh_obj *t,
                uint64_t addr, uint32_t binding)
{
   if (__builtin_expect(!addr, 0))
      addr = s->c->nothing_gpu;        /* Metal takes no 0 */
   const struct kh_arg_table_imps *ai = s->use_imp ? t->arg_imps : NULL;
   if (__builtin_expect(ai && ai->set_address, 1))
      ai->set_address(t->mtl, ai->sel_set_address, addr, binding);
   else
      mtl_set_address(t->mtl, addr, binding);
}

static inline void
imp_fill_buffer(const struct kh_stream *s, void *buf, uint64_t offset,
                uint32_t len, uint8_t value)
{
   const struct kh_compute_enc_imps *ci = s->compute_imps;
   if (__builtin_expect(ci && ci->fill_buffer, 1))
      ci->fill_buffer(s->enc, ci->sel_fill_buffer, buf,
                      (struct kh_ns_range){offset, len}, value);
   else
      kh_x_fill_buffer(s->enc, buf, offset, len, value);
}

static void
held_flush(struct kh_stream *s)
{
   if (s->held_after && s->enc)
      imp_barrier_after_stages(s, s->held_after, s->held_before);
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
 * A stage the encoder has not stays pending for the first later encoder that
 * has it: kk names the application's own stages, and a dispatch the
 * fragment stage waits for may be followed by another compute encoder
 * before the render pass that reads its result.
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

/* Whether anything builds acceleration structures. */
static bool
builds_as(const struct kh_stream *s)
{
   const struct kosm_caps *caps = &s->c->host->dp->caps;
   return (caps->features & KOSM_FEATURE_RAY_QUERY) || (caps->features2 & KOSM_FEATURE2_RT_V2);
}

/* The stages of a guest's barrier or fence. A build of RT v2 reads its
 * instances in a dispatch, and a compacted size is copied in a blit: the
 * guest, who need not know, means those too with ACCELERATION_STRUCTURE. */
static uint32_t
as_stages(const struct kh_stream *s, uint32_t stages)
{
   if ((stages & MTL_STAGE_ACCELERATION_STRUCTURE) &&
       (s->c->host->dp->caps.features2 & KOSM_FEATURE2_RT_V2))
      stages |= MTL_STAGE_DISPATCH | MTL_STAGE_BLIT;
   return stages;
}

/* kind: 1 a render encoder, 2 a compute encoder (as s->enc_kind) */
static void
pend_take(struct kh_stream *s, uint32_t kind)
{
   if (s->q && s->q->pend_after && s->enc) {
      uint32_t all = 0, mine = 0, after, before;
      if (barrier_stages()) {
         uint32_t compute = KH_STAGES_COMPUTE;
         if (builds_as(s))
            compute |= MTL_STAGE_ACCELERATION_STRUCTURE;
         all = KH_STAGES_RENDER | compute;
         mine = kind == 1 ? KH_STAGES_RENDER : compute;
      }
      if (kh_pend_split(&s->q->pend_after, &s->q->pend_before, all, mine, &after, &before))
         imp_barrier_after_queue_stages(s, after, before);
   }
}

/* An address inside one of the context's regions or buffers with room for
 * bytes, aligned to align (a power of two): 0, KOSM_ERR_RANGE when it is not
 * aligned, or KOSM_ERR_REGION. */
static uint32_t
addr_resolve_aligned(struct kh_stream *s, uint64_t addr, uint64_t bytes, uint32_t align,
                     void **buffer)
{
   if (addr & (align - 1))
      return KOSM_ERR_RANGE;
   struct kh_region *r = s->addr_hit;
   if (r && addr >= r->gpu && bytes <= r->size && addr - r->gpu <= r->size - bytes) {
      if (buffer)
         *buffer = r->buffer;
      return KOSM_ERR_NONE;
   }
   if (s->q) {
      for (uint32_t i = 0; i < KH_BUF_CACHE; i++) {
         struct kh_buf_hit *h = &s->q->buf_hit[i];
         if (h->size && addr >= h->gpu && bytes <= h->size &&
             addr - h->gpu <= h->size - bytes) {
            struct kh_obj *live = kh_obj_get(s->c, h->id, KH_BUFFER);
            if (live && live->gpu == h->gpu && live->size == h->size) {
               if (buffer)
                  *buffer = live->mtl;
               return KOSM_ERR_NONE;
            }
            h->size = 0;
         }
      }
   }
   uint32_t regions_hi = atomic_load_explicit(&s->c->regions_hi, memory_order_acquire);
   if (regions_hi > s->c->regions_count)
      regions_hi = s->c->regions_count;
   for (uint32_t i = 0; i < regions_hi; i++) {
      r = kh_region_get(s->c, i);
      if (r && r->buffer && r->gpu && addr >= r->gpu && bytes <= r->size &&
          addr - r->gpu <= r->size - bytes) {
         s->addr_hit = r;
         if (buffer)
            *buffer = r->buffer;
         return KOSM_ERR_NONE;
      }
   }
   pthread_rwlock_rdlock(&s->c->buf_lock);
   uint32_t lo = 0, hi = s->c->buf_count;
   while (lo < hi) {
      uint32_t mid = lo + (hi - lo) / 2;
      if (s->c->bufs[mid].gpu <= addr)
         lo = mid + 1;
      else
         hi = mid;
   }
   for (uint32_t i = lo; i > 0; i--) {
      struct kh_buf_range b = s->c->bufs[i - 1];
      if (bytes > b.max_end || addr > b.max_end - bytes)
         break;
      if (addr >= b.gpu && bytes <= b.size && addr - b.gpu <= b.size - bytes) {
         bool live = kh_obj_get(s->c, b.obj->id, KH_BUFFER) == b.obj;
         if (buffer && !live)
            continue;
         if (live && s->q) {
            uint32_t slot = s->q->buf_hit_next++ % KH_BUF_CACHE;
            s->q->buf_hit[slot] = (struct kh_buf_hit){
               .gpu = b.gpu,
               .size = b.size,
               .id = b.obj->id,
            };
         }
         if (buffer)
            *buffer = b.obj->mtl;
         pthread_rwlock_unlock(&s->c->buf_lock);
         return KOSM_ERR_NONE;
      }
   }
   pthread_rwlock_unlock(&s->c->buf_lock);
   return KOSM_ERR_REGION;
}

/* An indirect argument address (1.3), 4-byte aligned. */
static uint32_t
addr_resolve(struct kh_stream *s, uint64_t addr, uint64_t bytes, void **buffer)
{
   return addr_resolve_aligned(s, addr, bytes, 4, buffer);
}

static uint32_t
addr_check(struct kh_stream *s, uint64_t addr, uint64_t bytes)
{
   return addr_resolve(s, addr, bytes, NULL);
}

#include "kosm_host_as2_decode.h"

/* Copy the next record into s->rec: header read once, length checked
 * against the region, the bytes copied, the copied header compared. */
static uint32_t
stream_next(struct kh_stream *s)
{
   struct kh_region *r = s->r;
   if (s->pos + 4 > r->size) {
      snprintf(s->why, sizeof(s->why),
               "stream header past end of region (pos 0x%llx, size 0x%llx)",
               (unsigned long long)s->pos, (unsigned long long)r->size);
      return KOSM_ERR_STREAM;
   }
   uint32_t h0 = *(volatile uint32_t *)(r->ptr + s->pos);
   uint32_t words = kosm_hdr_words(h0);
   if (words == 0) {
      snprintf(s->why, sizeof(s->why),
               "empty stream record header (0x%08x at pos 0x%llx)", h0,
               (unsigned long long)s->pos);
      return KOSM_ERR_STREAM;
   }
   if (s->pos + words * 4ull > r->size) {
      snprintf(s->why, sizeof(s->why),
               "stream record past end of region (%u words at pos 0x%llx, size 0x%llx)",
               words, (unsigned long long)s->pos, (unsigned long long)r->size);
      return KOSM_ERR_STREAM;
   }
   memcpy(s->rec, r->ptr + s->pos, words * 4u);
   if (s->rec[0] != h0) {
      snprintf(s->why, sizeof(s->why),
               "stream header changed during read at pos 0x%llx",
               (unsigned long long)s->pos);
      return KOSM_ERR_STREAM; /* changed while we read it */
   }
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
   if (!r) {
      snprintf(s->why, sizeof(s->why), "stream region %u gone", ref.region);
      return KOSM_ERR_STREAM;
   }
   if (!(r->flags & KOSM_REGION_STREAMS)) {
      snprintf(s->why, sizeof(s->why),
               "region %u is not a stream region (flags 0x%x)", ref.region,
               r->flags);
      return KOSM_ERR_STREAM;
   }
   if ((ref.offset & 3) || ref.offset >= r->size) {
      snprintf(s->why, sizeof(s->why),
               "bad stream offset 0x%x in region %u (size 0x%llx)",
               ref.offset, ref.region, (unsigned long long)r->size);
      return KOSM_ERR_STREAM;
   }
   if (++s->chunks > KOSM_MAX_STREAM_CHUNKS) {
      snprintf(s->why, sizeof(s->why), "stream exceeded %u chunks",
               KOSM_MAX_STREAM_CHUNKS);
      return KOSM_ERR_STREAM;
   }
   s->r = r;
   s->pos = ref.offset;
   return KOSM_ERR_NONE;
}

static struct kh_table_state *
table_state(struct kh_stream *s, struct kh_obj *t)
{
   if (s->cur_table && s->cur_table->table == t)
      return s->cur_table;
   for (uint32_t i = 0; i < s->tables_used; i++)
      if (s->tables[i].table == t)
         return &s->tables[i];
   if (s->tables_used == MAX_TABLES)
      return NULL;
   uint32_t i = s->tables_used++;
   s->tables[i].table = t;
   s->tables[i].set = 0;
   return &s->tables[i];
}

static void commit_part(struct kh_stream *s);

static void
end_encoder(struct kh_stream *s)
{
   if (s->held_after && s->q) {
      s->q->pend_after |= s->held_after;
      s->q->pend_before |= s->held_before;
   }
   s->held_after = s->held_before = 0;
   if (s->enc) {
      if (s->enc_kind == 1 && kh_rp_merge_enabled()) {
         for (uint32_t i = 0; i < KOSM_MAX_COLOR; i++) {
            if ((s->rp_sig.color_mask & (1u << i)) &&
                s->rp_sig.color[i].init_store == MTL_STORE_ACTION_UNKNOWN &&
                s->rp_sig.color[i].eff_store != MTL_STORE_ACTION_UNKNOWN)
               mtl_render_set_color_store_action(s->enc,
                                                 s->rp_sig.color[i].eff_store, i);
         }
         if (s->rp_sig.has_depth &&
             s->rp_sig.depth.init_store == MTL_STORE_ACTION_UNKNOWN &&
             s->rp_sig.depth.eff_store != MTL_STORE_ACTION_UNKNOWN)
            kh_x_depth_store(s->enc, s->rp_sig.depth.eff_store);
         if (s->rp_sig.has_stencil &&
             s->rp_sig.stencil.init_store == MTL_STORE_ACTION_UNKNOWN &&
             s->rp_sig.stencil.eff_store != MTL_STORE_ACTION_UNKNOWN)
            kh_x_stencil_store(s->enc, s->rp_sig.stencil.eff_store);
      }
      const struct kh_common_enc_imps *ci = stream_common_imps(s);
      if (__builtin_expect(ci && ci->end_encoding, 1))
         ci->end_encoding(s->enc, ci->sel_end_encoding);
      else
         mtl_end_encoding(s->enc);
      mtl_release(s->enc);
   }
   s->enc = NULL;
   s->enc_kind = 0;
   s->rp_deferred = false;
   s->rp_mergeable = false;
   s->rp_state_dirty = 0;
   s->render_imps = NULL;
   s->compute_imps = NULL;
   s->vis = NULL;
   s->vis_region = 0;
   s->render_pipeline_set = s->compute_pipeline_set = false;
   s->raster_set = false;
   s->compute_table = NULL;
   s->render_tables = 0;
}

static bool
rp_sig_uses_texture(const struct kh_rp_sig *sig, uint32_t tex_id,
                    uint32_t root_tex_id, void *mtl)
{
   for (uint32_t i = 0; i < KOSM_MAX_COLOR; i++) {
      if (!(sig->color_mask & (1u << i)))
         continue;
      if (sig->color[i].tex_id == tex_id ||
          (root_tex_id && sig->color[i].root_tex_id == root_tex_id) ||
          (mtl && sig->color[i].mtl == mtl))
         return true;
   }
   if (sig->has_depth &&
       (sig->depth.tex_id == tex_id ||
        (root_tex_id && sig->depth.root_tex_id == root_tex_id) ||
        (mtl && sig->depth.mtl == mtl)))
      return true;
   if (sig->has_stencil &&
       (sig->stencil.tex_id == tex_id ||
        (root_tex_id && sig->stencil.root_tex_id == root_tex_id) ||
        (mtl && sig->stencil.mtl == mtl)))
      return true;
   return false;
}

static bool
rp_all_store(const struct kh_rp_sig *sig)
{
   for (uint32_t i = 0; i < KOSM_MAX_COLOR; i++) {
      if (!(sig->color_mask & (1u << i)))
         continue;
      if (sig->color[i].eff_store != MTL_STORE_ACTION_STORE)
         return false;
   }
   if (sig->has_depth && sig->depth.eff_store != MTL_STORE_ACTION_STORE)
      return false;
   if (sig->has_stencil && sig->stencil.eff_store != MTL_STORE_ACTION_STORE)
      return false;
   return true;
}

static bool
rp_att_compatible(const struct kh_rp_att_sig *prev,
                  const struct kh_rp_att_sig *next, uint32_t next_load,
                  bool next_has_resolve)
{
   if (next_has_resolve)
      return false;
   if (prev->mtl != next->mtl || prev->format != next->format ||
       prev->samples != next->samples || prev->level != next->level ||
       prev->slice != next->slice || prev->plane != next->plane ||
       prev->is_3d != next->is_3d)
      return false;
   if (next_load != MTL_LOAD_ACTION_LOAD ||
       prev->eff_store != MTL_STORE_ACTION_STORE)
      return false;
   return prev->init_store == next->init_store &&
          (prev->init_store == MTL_STORE_ACTION_STORE ||
           prev->init_store == MTL_STORE_ACTION_UNKNOWN);
}

/* Peek ahead across a render pass's initial setup records (PAD, default
 * amplification, argument table bindings) to refuse merging if the incoming
 * pass begins with a cross-pass consumer barrier, fence wait, visibility
 * query, timestamp, or binds a current render target as a sampled texture. */
static bool
rp_next_has_hazard(const struct kh_stream *s)
{
   const struct kh_region *r = s->r;
   if (!r || !r->ptr)
      return true;
   uint64_t pos = s->pos;
   for (uint32_t step = 0; step < 8; step++) {
      if (pos + 4 > r->size)
         return false;
      uint32_t h0 = *(const volatile uint32_t *)(r->ptr + pos);
      uint32_t words = kosm_hdr_words(h0);
      if (words == 0 || pos + words * 4ull > r->size)
         return true;
      uint32_t op = kosm_hdr_op(h0);
      uint32_t arg = kosm_hdr_arg(h0);
      if (op == KOSM_OP_S_BARRIER || op == KOSM_OP_S_FENCE_WAIT ||
          op == KOSM_OP_S_FENCE_UPDATE || op == KOSM_OP_S_VISIBILITY_MODE ||
          op == KOSM_OP_S_RENDER_TIMESTAMP || op == KOSM_OP_VDEC_IMPORT)
         return true;
      if (op == KOSM_OP_S_TEXTURE && words == KOSM_WORDS(struct kosm_s_texture)) {
         struct kosm_s_texture st;
         memcpy(&st, r->ptr + pos, sizeof(st));
         struct kh_obj *tx = kh_obj_get(s->c, st.texture, KH_TEXTURE);
         if (tx && rp_sig_uses_texture(&s->rp_sig, tx->id, tx->root_tex_id, tx->mtl))
            return true;
         pos += words * 4ull;
         continue;
      }
      if (op == KOSM_OP_PAD || op == KOSM_OP_S_RENDER_TABLE ||
          op == KOSM_OP_S_ADDR || op == KOSM_OP_S_ADDR_DELTA) {
         pos += words * 4ull;
         continue;
      }
      if (op == KOSM_OP_S_AMPLIFICATION) {
         if (arg != 1 || words != 2)
            return true;
         uint32_t layer0 = 0;
         memcpy(&layer0, r->ptr + pos + 4, 4);
         if (layer0 != 0)
            return true;
         pos += words * 4ull;
         continue;
      }
      break;
   }
   return false;
}

static void
rp_reset_dirty_state(struct kh_stream *s)
{
   const struct kh_render_enc_imps *ri = s->render_imps;
   const uint32_t dirty = s->rp_state_dirty;
   s->render_pipeline = NULL;
   s->render_pipeline_set = false;
   s->skip_draws = false;
   s->raster_set = false;
   s->raster_state = 0;

   if (dirty & KH_RP_DIRTY_RASTER) {
      if (__builtin_expect(ri && ri->set_cull_mode, 1))
         ri->set_cull_mode(s->enc, ri->sel_set_cull_mode, 0);
      else
         mtl_set_cull_mode(s->enc, 0);
      if (__builtin_expect(ri && ri->set_front_winding, 1))
         ri->set_front_winding(s->enc, ri->sel_set_front_winding, 0);
      else
         mtl_set_front_face_winding(s->enc, 0);
      if (__builtin_expect(ri && ri->set_depth_clip, 1))
         ri->set_depth_clip(s->enc, ri->sel_set_depth_clip, 0);
      else
         mtl_set_depth_clip_mode(s->enc, 0);
   }
   if (dirty & KH_RP_DIRTY_DEPTH_STENCIL) {
      if (__builtin_expect(ri && ri->set_depth_stencil, 1))
         ri->set_depth_stencil(s->enc, ri->sel_set_depth_stencil, NULL);
      else
         mtl_set_depth_stencil_state(s->enc, NULL);
   }
   if (dirty & KH_RP_DIRTY_STENCIL_REF) {
      if (__builtin_expect(ri && ri->set_stencil_ref, 1))
         ri->set_stencil_ref(s->enc, ri->sel_set_stencil_ref, 0, 0);
      else
         mtl_set_stencil_references(s->enc, 0, 0);
   }
   if (dirty & KH_RP_DIRTY_DEPTH_BIAS) {
      if (__builtin_expect(ri && ri->set_depth_bias, 1))
         ri->set_depth_bias(s->enc, ri->sel_set_depth_bias, 0.0f, 0.0f, 0.0f);
      else
         mtl_set_depth_bias(s->enc, 0.0f, 0.0f, 0.0f);
   }
   if (dirty & KH_RP_DIRTY_DEPTH_BOUNDS) {
      if (__builtin_expect(ri && ri->set_depth_bounds, 1))
         ri->set_depth_bounds(s->enc, ri->sel_set_depth_bounds, 0.0f, 1.0f);
      else
         mtl_set_depth_test_bounds(s->enc, 0.0f, 1.0f);
   }
   if (dirty & KH_RP_DIRTY_BLEND_COLOR) {
      if (__builtin_expect(ri && ri->set_blend_color, 1))
         ri->set_blend_color(s->enc, ri->sel_set_blend_color, 0.0f, 0.0f, 0.0f, 0.0f);
      else
         kh_x_blend_color(s->enc, 0.0f, 0.0f, 0.0f, 0.0f);
   }
   if (dirty & KH_RP_DIRTY_FILL_MODE) {
      if (__builtin_expect(ri && ri->set_fill_mode, 1))
         ri->set_fill_mode(s->enc, ri->sel_set_fill_mode, 0);
      else
         kh_x_fill_mode(s->enc, 0);
   }
   if (dirty & KH_RP_DIRTY_VIEWPORTS) {
      struct mtl_viewport vp = {0.0, 0.0, (double)s->rt_width,
                                (double)s->rt_height, 0.0, 1.0};
      if (__builtin_expect(ri && ri->set_viewports, 1))
         ri->set_viewports(s->enc, ri->sel_set_viewports, &vp, 1);
      else
         mtl_set_viewports(s->enc, &vp, 1);
   }
   if (dirty & KH_RP_DIRTY_SCISSORS) {
      struct mtl_scissor_rect sr = {0, 0, s->rt_width, s->rt_height};
      if (__builtin_expect(ri && ri->set_scissors, 1))
         ri->set_scissors(s->enc, ri->sel_set_scissors, &sr, 1);
      else
         mtl_set_scissor_rects(s->enc, &sr, 1);
   }
   s->rp_state_dirty = 0;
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
 * area inside its level, the layers from slice on inside its slices (a 3D
 * texture's: the depth planes of the level). */
static uint32_t
att_fits(const struct kh_obj *t, uint32_t level, uint32_t slice,
         const struct kosm_s_render_begin *b)
{
   if (minify(t->width, level) < b->width || minify(t->height, level) < b->height)
      return KOSM_ERR_RANGE;
   const uint32_t slices =
      t->type == MTL_TEXTURE_TYPE_3D ? minify(t->depth, level) : tex_slices(t);
   if (slice >= slices || b->layers > slices - slice)
      return KOSM_ERR_RANGE;
   return KOSM_ERR_NONE;
}

/* The store actions Metal takes of an attachment. It ends the process on
 * others: on an unknown one even without its validation layer. A resolve
 * texture wants an action that resolves and such an action the texture;
 * MTLStoreActionUnknown leaves both to S_STORE_ACTION. Custom sample
 * positions are kept for depth only. */
static bool
att_store_ok(enum kh_att_kind kind, uint32_t store, bool resolve)
{
   switch (store) {
   case MTL_STORE_ACTION_DONT_CARE:
   case MTL_STORE_ACTION_STORE:
      return !resolve;
   case MTL_STORE_ACTION_MULTISAMPLE_RESOLVE:
   case MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE:
      return resolve;
   case MTL_STORE_ACTION_UNKNOWN:
      return true;
   case MTL_STORE_ACTION_CUSTOM_SAMPLE_DEPTH_STORE:
      return kind == KH_ATT_DEPTH && !resolve;
   default:
      return false;
   }
}

/* Whether Metal takes the texture's type as a render attachment or resolve target. */
static bool
att_type_ok(const struct kh_obj *t)
{
   return t->type != MTL_TEXTURE_TYPE_1D &&
          t->type != MTL_TEXTURE_TYPE_1D_ARRAY &&
          t->type != MTL_TEXTURE_TYPE_TEXTURE_BUFFER;
}

/* Whether Metal draws into the texture as this kind of attachment. */
static bool
att_format_ok(enum kh_att_kind kind, const struct kh_obj *t)
{
   const struct kh_format *f = kh_format(t->format);
   if (!f || !t->target || !att_type_ok(t))
      return false;
   switch (kind) {
   case KH_ATT_COLOR:
      return kh_format_renderable(f);
   case KH_ATT_DEPTH:
      return f->cls == KH_FMT_DEPTH || f->cls == KH_FMT_DS;
   case KH_ATT_STENCIL:
      return f->cls == KH_FMT_STENCIL || f->cls == KH_FMT_DS;
   }
   return false;
}

/* One attachment of a pass against what Metal takes, before anything of the
 * pass reaches it: 0 or KOSM_ERR_*. *rt is its resolve texture or NULL. */
static uint32_t
att_check(struct kh_stream *s, const struct kosm_attachment *a, enum kh_att_kind kind,
          const struct kosm_s_render_begin *b, uint32_t *samples,
          struct kh_obj **t_out, struct kh_obj **rt_out)
{
   struct kh_obj *t, *rt = NULL;
   uint32_t err = texture_target(s->c, a->texture, a->level, a->slice, &t);
   if (err)
      return err;
   err = att_fits(t, a->level, a->slice, b);
   if (err)
      return err;
   /* every attachment of a pass has one sample count */
   if (*samples && *samples != t->samples)
      return KOSM_ERR_RANGE;
   *samples = t->samples;
   const uint32_t load = (a->actions >> KOSM_ATT_LOAD_SHIFT) & 3;
   const uint32_t store = (a->actions >> KOSM_ATT_STORE_SHIFT) & 7;
   const bool resolve = a->actions & KOSM_ATT_RESOLVE;
   if (load > MTL_LOAD_ACTION_CLEAR || (a->actions & 0x80) || !att_format_ok(kind, t))
      return KOSM_ERR_RANGE;
   if (!att_store_ok(kind, store, resolve)) {
      snprintf(s->why, sizeof(s->why), "%s attachment: store action %u %s a resolve texture",
               kind == KH_ATT_COLOR ? "colour" : kind == KH_ATT_DEPTH ? "depth" : "stencil",
               store, resolve ? "with" : "without");
      return KOSM_ERR_RANGE;
   }
   if (resolve) {
      err = texture_target(s->c, a->resolve_texture, a->resolve_level,
                           a->resolve_slice, &rt);
      if (err)
         return err;
      /* Sample0, Min, Max; Sample0, DepthResolvedSample */
      if (a->resolve_filter > (kind == KH_ATT_DEPTH ? 2u : kind == KH_ATT_STENCIL ? 1u : 0u))
         return KOSM_ERR_RANGE;
      /* a resolve: multisampled into one sample, the same format, the
       * render area and layers inside the resolve level; none of integers.
       * Resolve destinations do not require MTLTextureUsageRenderTarget. */
      if (t->samples < 2 || rt->samples != 1 || ms_type(rt->type) ||
          rt->format != t->format || !att_type_ok(rt) ||
          (kind == KH_ATT_COLOR && kh_format(t->format)->cls != KH_FMT_FLOAT) ||
          att_fits(rt, a->resolve_level, a->resolve_slice, b))
         return KOSM_ERR_RANGE;
   } else if (a->resolve_texture || a->resolve_level || a->resolve_slice ||
              a->resolve_filter) {
      return KOSM_ERR_OP;
   }
   *t_out = t;
   *rt_out = rt;
   return KOSM_ERR_NONE;
}

static uint32_t
att_setup(struct kh_stream *s, mtl_render_pass_attachment_descriptor *d,
          const struct kosm_attachment *a, enum kh_att_kind kind,
          const struct kosm_s_render_begin *b, uint32_t *samples)
{
   struct kh_obj *t, *rt;
   uint32_t err = att_check(s, a, kind, b, samples, &t, &rt);
   if (err)
      return err;
   mtl_render_pass_attachment_descriptor_set_texture(d, t->mtl);
   {
      uint32_t level = a->level, slice = a->slice, plane;
      if (tex_plane(t, &level, &slice, &plane))
         kosm_host_attachment_depth_plane(d, plane, false);
      mtl_render_pass_attachment_descriptor_set_level(d, level);
      mtl_render_pass_attachment_descriptor_set_slice(d, slice);
   }
   mtl_render_pass_attachment_descriptor_set_load_action(
      d, (a->actions >> KOSM_ATT_LOAD_SHIFT) & 3);
   mtl_render_pass_attachment_descriptor_set_store_action(
      d, (a->actions >> KOSM_ATT_STORE_SHIFT) & 7);
   if (rt) {
      mtl_render_pass_attachment_descriptor_set_resolve_texture(d, rt->mtl);
      uint32_t level = a->resolve_level, slice = a->resolve_slice, plane;
      if (tex_plane(rt, &level, &slice, &plane))
         kosm_host_attachment_depth_plane(d, plane, true);
      mtl_render_pass_attachment_descriptor_set_resolve_level(d, level);
      mtl_render_pass_attachment_descriptor_set_resolve_slice(d, slice);
   }
   return KOSM_ERR_NONE;
}

static uint32_t
att_validate_sig(struct kh_stream *s, const struct kosm_attachment *a,
                 enum kh_att_kind kind, const struct kosm_s_render_begin *b,
                 uint32_t *samples, struct kh_rp_att_sig *sig_out,
                 uint32_t *load_out, bool *resolve_out)
{
   struct kh_obj *t, *rt;
   uint32_t err = att_check(s, a, kind, b, samples, &t, &rt);
   if (err)
      return err;
   const uint32_t store = (a->actions >> KOSM_ATT_STORE_SHIFT) & 7;
   uint32_t level = a->level, slice = a->slice, plane = 0;
   bool is_3d = tex_plane(t, &level, &slice, &plane);
   *sig_out = (struct kh_rp_att_sig){
      .mtl = t->mtl,
      .tex_id = t->id,
      .root_tex_id = t->root_tex_id ? t->root_tex_id : t->id,
      .format = t->format,
      .samples = t->samples,
      .level = level,
      .slice = slice,
      .plane = plane,
      .is_3d = is_3d,
      .init_store = (uint8_t)store,
      .eff_store = (uint8_t)store,
      .resolve = rt != NULL,
      .resolve_mtl = rt ? rt->mtl : NULL,
   };
   *load_out = (a->actions >> KOSM_ATT_LOAD_SHIFT) & 3;
   *resolve_out = rt != NULL;
   return KOSM_ERR_NONE;
}

/* Metal's rules for the attachments of a pass together: no two colour
 * attachments the same place; a texture of depth and stencil is both
 * attachments or one, at one level and slice, and so is what it resolves
 * into; and of two store actions known now, a MultisampleResolve goes only
 * with itself or DontCare (S_STORE_ACTION may mix them). */
static uint32_t
pass_check(struct kh_stream *s, const struct kh_rp_sig *sig,
           const struct kosm_attachment *depth, const struct kosm_attachment *stencil)
{
   for (uint32_t i = 0; i < KOSM_MAX_COLOR; i++)
      for (uint32_t j = 0; j < i; j++)
         if ((sig->color_mask >> i) & (sig->color_mask >> j) & 1 &&
             sig->color[i].mtl == sig->color[j].mtl &&
             sig->color[i].level == sig->color[j].level &&
             sig->color[i].slice == sig->color[j].slice &&
             sig->color[i].plane == sig->color[j].plane) {
            snprintf(s->why, sizeof(s->why), "colour attachments %u and %u are one place", j, i);
            return KOSM_ERR_RANGE;
         }
   if (!depth || !stencil)
      return KOSM_ERR_NONE;
   const struct kh_format *zf = kh_format(sig->depth.format), *sf = kh_format(sig->stencil.format);
   if (zf->cls == KH_FMT_DS || sf->cls == KH_FMT_DS) {
      if (sig->depth.mtl != sig->stencil.mtl || sig->depth.level != sig->stencil.level ||
          sig->depth.slice != sig->stencil.slice) {
         snprintf(s->why, sizeof(s->why), "depth and stencil of two textures or places");
         return KOSM_ERR_RANGE;
      }
      if (sig->depth.resolve && sig->stencil.resolve &&
          (sig->depth.resolve_mtl != sig->stencil.resolve_mtl ||
           depth->resolve_level != stencil->resolve_level ||
           depth->resolve_slice != stencil->resolve_slice)) {
         snprintf(s->why, sizeof(s->why), "depth and stencil resolved into two places");
         return KOSM_ERR_RANGE;
      }
   }
   const uint32_t z = sig->depth.init_store, st = sig->stencil.init_store;
   const uint32_t keeps = 1u << MTL_STORE_ACTION_STORE |
                          1u << MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE |
                          1u << MTL_STORE_ACTION_CUSTOM_SAMPLE_DEPTH_STORE;
   if ((z == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE && ((keeps >> st) & 1)) ||
       (st == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE && ((keeps >> z) & 1))) {
      snprintf(s->why, sizeof(s->why), "depth store action %u with stencil's %u", z, st);
      return KOSM_ERR_RANGE;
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
   if ((s->enc && !s->rp_deferred) || b->pad ||
       (!vis && (b->visibility.region || b->visibility.offset))) {
      if (s->rp_deferred)
         end_encoder(s);
      return (s->enc && !s->rp_deferred) ? KOSM_ERR_STREAM : KOSM_ERR_OP;
   }
   /* KosmicKrisp names its device's occlusion buffer in every pass: the
    * pass's visibility buffer is that whole region, and S_VISIBILITY_MODE
    * (1.3) names each result's place in it. 1.4 also allows KH_BUFFER. */
   struct kh_region *vr = NULL;
   void *vis_buf = NULL;
   if (vis) {
      if (!buf_ref_check(s->c, b->visibility, 8, &vis_buf)) {
         if (s->rp_deferred)
            end_encoder(s);
         return KOSM_ERR_REGION;
      }
      if (!(b->visibility.region & KOSM_REF_BUFFER_BIT))
         vr = kh_region_get(s->c, b->visibility.region);
   }
   uint32_t n = (uint32_t)__builtin_popcount(color_mask) + has_depth + has_stencil;
   uint32_t need = KOSM_WORDS(*b) + n * 4;
   if (s->words < need) {
      if (s->rp_deferred)
         end_encoder(s);
      return KOSM_ERR_OP;
   }
   const struct kosm_attachment *att = (const void *)(s->rec + KOSM_WORDS(*b));
   uint32_t clear_words = 0;
   for (uint32_t i = 0; i < n; i++) {
      if (att[i].actions & KOSM_ATT_CLEAR) {
         bool color = i < (uint32_t)__builtin_popcount(color_mask);
         clear_words += color ? 4 : 1;
      }
   }
   need += clear_words + positions * 2;
   if (s->words != need) {
      if (s->rp_deferred)
         end_encoder(s);
      return KOSM_ERR_OP;
   }
   if (b->width == 0 || b->height == 0 || b->layers == 0 ||
       b->layers > MAX_LAYERS || !samples_ok(b->samples) || positions > 16) {
      if (s->rp_deferred)
         end_encoder(s);
      return KOSM_ERR_RANGE;
   }
   if (b->width > max_dim(s->c) || b->height > max_dim(s->c) ||
       !samples_offered(s->c, b->samples)) {
      if (s->rp_deferred)
         end_encoder(s);
      return KOSM_ERR_RANGE;
   }

   /* Validate all attachments, clear values and sample positions into a clean
    * signature before deciding whether to merge into a deferred encoder. */
   struct kh_rp_sig next_sig;
   memset(&next_sig, 0, sizeof(next_sig));
   next_sig.color_mask = color_mask;
   next_sig.has_depth = has_depth;
   next_sig.has_stencil = has_stencil;
   next_sig.has_vis = vis;
   next_sig.vis_ref = b->visibility;
   next_sig.width = b->width;
   next_sig.height = b->height;
   next_sig.layers = b->layers;
   next_sig.positions = (uint8_t)positions;

   uint32_t color_load[KOSM_MAX_COLOR] = {0}, depth_load = 0, stencil_load = 0;
   bool color_res[KOSM_MAX_COLOR] = {0}, depth_res = false, stencil_res = false;
   bool any_resolve = false, any_bad_store = false;
   uint32_t ai = 0, err = KOSM_ERR_NONE, samples = 0;
   const uint32_t *clear_check = s->rec + KOSM_WORDS(*b) + n * 4;
   for (uint32_t i = 0; i < KOSM_MAX_COLOR && !err; i++) {
      if (!(color_mask & (1u << i)))
         continue;
      const struct kosm_attachment *a = &att[ai++];
      err = att_validate_sig(s, a, KH_ATT_COLOR, b, &samples, &next_sig.color[i],
                             &color_load[i], &color_res[i]);
      any_resolve |= color_res[i];
      if (next_sig.color[i].init_store != MTL_STORE_ACTION_STORE &&
          next_sig.color[i].init_store != MTL_STORE_ACTION_UNKNOWN)
         any_bad_store = true;
      if (!err && (a->actions & KOSM_ATT_CLEAR))
         clear_check += 4;
   }
   if (!err && has_depth) {
      const struct kosm_attachment *a = &att[ai++];
      err = att_validate_sig(s, a, KH_ATT_DEPTH, b, &samples, &next_sig.depth,
                             &depth_load, &depth_res);
      any_resolve |= depth_res;
      if (next_sig.depth.init_store != MTL_STORE_ACTION_STORE &&
          next_sig.depth.init_store != MTL_STORE_ACTION_UNKNOWN)
         any_bad_store = true;
      if (!err && (a->actions & KOSM_ATT_CLEAR)) {
         float fl;
         memcpy(&fl, clear_check++, 4);
         if (!(fl >= 0.0f && fl <= 1.0f))
            err = KOSM_ERR_RANGE;
      }
   }
   if (!err && has_stencil) {
      const struct kosm_attachment *a = &att[ai++];
      err = att_validate_sig(s, a, KH_ATT_STENCIL, b, &samples, &next_sig.stencil,
                             &stencil_load, &stencil_res);
      any_resolve |= stencil_res;
      if (next_sig.stencil.init_store != MTL_STORE_ACTION_STORE &&
          next_sig.stencil.init_store != MTL_STORE_ACTION_UNKNOWN)
         any_bad_store = true;
      if (!err && (a->actions & KOSM_ATT_CLEAR))
         clear_check++;
   }
   if (!err) {
      const uint32_t colors = (uint32_t)__builtin_popcount(color_mask);
      err = pass_check(s, &next_sig, has_depth ? &att[colors] : NULL,
                       has_stencil ? &att[colors + has_depth] : NULL);
   }
   uint32_t raster = b->samples;
   if (!err && samples) {
      if (b->samples != 1 && b->samples != samples)
         err = KOSM_ERR_RANGE;
      raster = samples;
   }
   next_sig.raster_samples = (uint8_t)raster;
   if (!err && positions) {
      memcpy(next_sig.pos, clear_check, positions * 8);
      for (uint32_t i = 0; i < positions; i++)
         if (!(next_sig.pos[i].x >= 0.0f && next_sig.pos[i].x < 1.0f &&
               next_sig.pos[i].y >= 0.0f && next_sig.pos[i].y < 1.0f))
            err = KOSM_ERR_RANGE;
   }
   if (err) {
      if (s->rp_deferred)
         end_encoder(s);
      return err;
   }

   /* Conservative render-pass merge check when the previous encoder is deferred. */
   if (s->rp_deferred) {
      bool can_merge =
         s->enc && s->enc_kind == 1 &&
         next_sig.color_mask == s->rp_sig.color_mask &&
         next_sig.has_depth == s->rp_sig.has_depth &&
         next_sig.has_stencil == s->rp_sig.has_stencil &&
         next_sig.has_vis == s->rp_sig.has_vis &&
         (!next_sig.has_vis ||
          (next_sig.vis_ref.region == s->rp_sig.vis_ref.region &&
           next_sig.vis_ref.offset == s->rp_sig.vis_ref.offset)) &&
         next_sig.width == s->rp_sig.width &&
         next_sig.height == s->rp_sig.height &&
         next_sig.layers == s->rp_sig.layers &&
         next_sig.raster_samples == s->rp_sig.raster_samples &&
         next_sig.positions == s->rp_sig.positions &&
         (next_sig.positions == 0 ||
          memcmp(next_sig.pos, s->rp_sig.pos,
                 next_sig.positions * sizeof(next_sig.pos[0])) == 0);
      for (uint32_t i = 0; i < KOSM_MAX_COLOR && can_merge; i++) {
         if (!(next_sig.color_mask & (1u << i)))
            continue;
         can_merge = rp_att_compatible(&s->rp_sig.color[i], &next_sig.color[i],
                                       color_load[i], color_res[i]);
      }
      if (can_merge && next_sig.has_depth)
         can_merge = rp_att_compatible(&s->rp_sig.depth, &next_sig.depth,
                                       depth_load, depth_res);
      if (can_merge && next_sig.has_stencil)
         can_merge = rp_att_compatible(&s->rp_sig.stencil, &next_sig.stencil,
                                       stencil_load, stencil_res);
      if (can_merge && rp_next_has_hazard(s))
         can_merge = false;
      if (can_merge) {
         s->rp_deferred = false;
         s->rp_mergeable = !any_resolve && !any_bad_store;
         rp_reset_dirty_state(s);
         atomic_fetch_add_explicit(&s->c->host->st.rp_total, 1, memory_order_relaxed);
         atomic_fetch_add_explicit(&s->c->host->st.rp_merged, 1, memory_order_relaxed);
         atomic_fetch_add_explicit(&s->c->render_passes_made, 1, memory_order_relaxed);
         return KOSM_ERR_NONE;
      }
      end_encoder(s);
   }

   commit_part(s);
   mtl_render_pass_descriptor *d = NULL;
   if (s->q) {
      if (!s->q->rp_desc)
         s->q->rp_desc = mtl_new_render_pass_descriptor();
      d = s->q->rp_desc;
   } else {
      d = mtl_new_render_pass_descriptor();
   }
   if (!d)
      return KOSM_ERR_NO_MEMORY;
   uint32_t touched_color = 0;
   bool touched_depth = false, touched_stencil = false;
   bool touched_vis = false, touched_positions = false;
   const uint32_t *clear = s->rec + KOSM_WORDS(*b) + n * 4;
   ai = 0;
   samples = 0;
   for (uint32_t i = 0; i < KOSM_MAX_COLOR && !err; i++) {
      if (!(color_mask & (1u << i)))
         continue;
      const struct kosm_attachment *a = &att[ai++];
      mtl_render_pass_attachment_descriptor *ad =
         mtl_render_pass_descriptor_get_color_attachment(d, i);
      touched_color |= 1u << i;
      err = att_setup(s, ad, a, KH_ATT_COLOR, b, &samples);
      if (!err && (a->actions & KOSM_ATT_CLEAR)) {
         const struct kh_format *f = kh_format(next_sig.color[i].format);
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
      touched_depth = true;
      err = att_setup(s, ad, a, KH_ATT_DEPTH, b, &samples);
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
      touched_stencil = true;
      err = att_setup(s, ad, a, KH_ATT_STENCIL, b, &samples);
      if (!err && (a->actions & KOSM_ATT_CLEAR))
         mtl_render_pass_attachment_descriptor_set_clear_stencil(ad, *clear++ & 0xff);
   }
   if (!err) {
      mtl_render_pass_descriptor_set_render_target_width(d, b->width);
      mtl_render_pass_descriptor_set_render_target_height(d, b->height);
      mtl_render_pass_descriptor_set_render_target_array_length(d, b->layers);
      if (vis_buf) {
         touched_vis = true;
         mtl_render_pass_descriptor_set_visibility_buffer(d, vis_buf);
         kosm_host_visibility_accumulate(d);
      }
      mtl_render_pass_descriptor_set_default_raster_sample_count(d, raster);
      if (positions) {
         touched_positions = true;
         mtl_render_pass_descriptor_set_sample_positions(d, next_sig.pos, positions);
      }
   }
   if (!err) {
      s->enc = mtl_new_render_command_encoder_with_descriptor(s->cmd, d);
      if (!s->enc) {
         err = KOSM_ERR_RANGE;
      } else {
         s->enc_kind = 1;
         atomic_fetch_add_explicit(&s->c->render_passes_made, 1, memory_order_relaxed);
         if (s->batch)
            s->batch->encoders++;
         s->mesh_encoders++;
         s->rp_deferred = false;
         s->rp_mergeable = !any_resolve && !any_bad_store;
         s->rp_state_dirty = 0;
         s->rp_sig = next_sig;
         s->render_imps = s->use_imp ? kh_imp_render_enc(s->enc) : NULL;
         pend_take(s, 1);
         s->vis = vr;
         s->vis_region = vis ? b->visibility.region : 0;
         s->rt_width = b->width;
         s->rt_height = b->height;
         s->rt_samples = raster;
         atomic_fetch_add_explicit(&s->c->host->st.rp_total, 1, memory_order_relaxed);
      }
   }
   if (s->q)
      kh_x_rp_desc_reset(d, touched_color, touched_depth, touched_stencil,
                         touched_vis, touched_positions);
   else
      mtl_release(d);
   return err;
}

/* A draw or dispatch left out: the helper's count, and the one the guest sees,
 * which the encode threads of all the context's queues write. */
static void
count_skipped(struct kh_stream *s)
{
   atomic_fetch_add(&s->c->host->st.refusals, 1);
   atomic_fetch_add((_Atomic uint64_t *)&s->c->hdr->refusals, 1);
}

/* A dispatch whose group is larger than its pipeline's
 * maxTotalThreadsPerThreadgroup: counted as a refusal (a non-fatal skip),
 * and said the 1st, 2nd, 4th, 8th ... time in the context. */
static uint32_t
skip_dispatch(struct kh_stream *s, uint64_t local)
{
   count_skipped(s);
   const uint32_t n = atomic_fetch_add_explicit(&s->c->large_groups, 1, memory_order_relaxed) + 1;
   if (!(n & (n - 1)))
      kh_log(s->c->host, KOSM_HOST_LOG_WARN,
             "ctx %u: dispatch of %llu threads a group skipped: the pipeline takes %u (%u such dispatches)",
             s->c->index, (unsigned long long)local, s->compute_max_threads, n);
   return KOSM_ERR_NONE;
}

/* The pass's attachments against the formats the pipeline was built for, as
 * Metal holds them against each other when the pipeline is set: a colour of the
 * very format in every slot that has one, sRGB or not, and none in the others.
 * Metal 4's own pipelines know nothing of depth and stencil, and a pass may
 * have either beside them; the classic ones want them alike too, but for the
 * mesh ones. Its validation layer ends the process on a mismatch. A Vulkan
 * guest that offers dynamicRenderingUnusedAttachments makes a pipeline for each
 * kind of pass, so none means one but for draws_nothing(). */
static uint32_t
pass_fits(struct kh_stream *s, const struct kh_obj *p)
{
   const struct kh_rp_sig *sig = &s->rp_sig;
   for (uint32_t i = 0; i < KOSM_MAX_COLOR; i++) {
      const uint32_t has = (sig->color_mask >> i) & 1 ? sig->color[i].format : 0;
      if (has != p->color_format[i]) {
         snprintf(s->why, sizeof(s->why), "pipeline %u: colour %u of format %u, the pass has %u",
                  p->id, i, p->color_format[i], has);
         return KOSM_ERR_STREAM;
      }
   }
   if (p->ds_fixed) {
      const uint32_t depth = sig->has_depth ? sig->depth.format : 0;
      const uint32_t stencil = sig->has_stencil ? sig->stencil.format : 0;
      if (depth != p->depth_format || stencil != p->stencil_format) {
         snprintf(s->why, sizeof(s->why), "pipeline %u: depth %u, stencil %u, the pass has %u, %u",
                  p->id, p->depth_format, p->stencil_format, depth, stencil);
         return KOSM_ERR_STREAM;
      }
   }
   return KOSM_ERR_NONE;
}

/* A pipeline that names no attachment at all in a pass that has colours: what a
 * Vulkan driver is left with when rasterizerDiscardEnable is static, whose
 * formats and samples Vulkan says to ignore, and valid there. It was asked to
 * rasterize and its vertex function returns a position, so Metal does not
 * build it without; Metal's validation layer refuses it in the pass. */
static bool
draws_nothing(const struct kh_stream *s, const struct kh_obj *p)
{
   return p->bare && s->rp_sig.color_mask;
}

#define DRAW_STAGES      ((uint32_t)(MTL_RENDER_STAGE_VERTEX | MTL_RENDER_STAGE_FRAGMENT))
#define DRAW_MESH_STAGES \
   ((uint32_t)(MTL_RENDER_STAGE_OBJECT | MTL_RENDER_STAGE_MESH | MTL_RENDER_STAGE_FRAGMENT))

/* Whether the draw is to be made; one that is not is counted, unless *err
 * says that it refuses the context. */
static bool
draw_ready(struct kh_stream *s, uint32_t *err)
{
   if (s->enc_kind != 1 || !s->render_pipeline)
      return false;
   if (!s->render_pipeline_set) {
      void *p = stream_pipeline_get(s, s->render_pipeline);
      /* one that does not rasterize (discard) goes with any attachments, and
       * any samples */
      const bool rasterizes = p && kosm_host_pipeline_rasterizes(s->render_pipeline->pl);
      const bool nothing = rasterizes && draws_nothing(s, s->render_pipeline);
      if (rasterizes && !nothing) {
         *err = pass_fits(s, s->render_pipeline);
         if (*err)
            return false;
      }
      /* a pipeline of another raster sample count than the pass's
       * never reaches the GPU (Metal's validation layer refuses it; the GPU
       * without it may fault) */
      if (!p || nothing || (rasterizes && s->render_pipeline->samples != s->rt_samples)) {
         s->skip_draws = true;
      } else {
         const struct kh_render_enc_imps *ri = s->render_imps;
         if (__builtin_expect(ri && ri->set_pipeline, 1))
            ri->set_pipeline(s->enc, ri->sel_set_pipeline, p);
         else
            mtl_render_set_pipeline_state(s->enc, p);
         s->skip_draws = false;
      }
      s->render_pipeline_set = true;
   }
   /* nor does a mesh draw without a mesh pipeline, or another draw with one:
    * Metal's encoder reads a state the pipeline does not have and crashes */
   const uint32_t op = kosm_hdr_op(s->rec[0]);
   const bool mesh = op == KOSM_OP_S_DRAW_MESH || op == KOSM_OP_S_DRAW_MESH_INDIRECT;
   if (s->skip_draws || s->render_pipeline->mesh != mesh) {
      count_skipped(s);
      return false;
   }
   const uint32_t stages = mesh ? DRAW_MESH_STAGES : DRAW_STAGES;
   if (__builtin_expect(stages & ~s->render_tables, 0)) {
      mtl_render_set_argument_table(s->enc, s->c->no_table, stages & ~s->render_tables);
      s->render_tables |= stages;
   }
   return true;
}

/* A mesh draw with groups its pipeline does not take is left out like a
 * dispatch (skip_dispatch). */
static bool
mesh_ready(struct kh_stream *s, uint64_t object_threads, uint64_t mesh_threads, uint32_t *err)
{
   if (!draw_ready(s, err))
      return false;
   if (kosm_host_pipeline_mesh_groups(s->render_pipeline->pl, object_threads, mesh_threads))
      return true;
   count_skipped(s);
   return false;
}

/* The threads of an object or mesh group, more than GROUP_MOST where a side
 * alone is: the product of three words may wrap round to a small one. */
#define GROUP_MOST 1024u
static uint64_t
group_threads(const uint32_t side[3])
{
   if (side[0] > GROUP_MOST || side[1] > GROUP_MOST || side[2] > GROUP_MOST)
      return UINT64_MAX;
   return (uint64_t)side[0] * side[1] * side[2];
}

/* A thread's position has 32 bits a dimension, in whole groups. */
static bool
grid_fits(const struct kosm_s_dispatch *d, bool groups)
{
   for (uint32_t i = 0; i < 3; i++) {
      const uint64_t n = groups ? d->grid[i] : ((uint64_t)d->grid[i] + d->local[i] - 1) / d->local[i];
      if (n * d->local[i] > UINT32_MAX)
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
      void *p = stream_pipeline_get(s, s->compute_pipeline);
      if (p) {
         const struct kh_compute_enc_imps *ci = s->compute_imps;
         if (__builtin_expect(ci && ci->set_pipeline, 1))
            ci->set_pipeline(s->enc, ci->sel_set_pipeline, p);
         else
            mtl_compute_set_pipeline_state(s->enc, p);
      }
      s->compute_pipeline_set = true;
      s->skip_draws = !p;
      s->compute_max_threads =
         p ? kosm_host_pipeline_max_threads(s->compute_pipeline->pl) : 0;
   }
   if (s->skip_draws) {
      count_skipped(s);
      return false;
   }
   if (local && local > s->compute_max_threads) {
      *err_out = skip_dispatch(s, local);
      return false;
   }
   if (__builtin_expect(!s->compute_table, 0)) {
      s->compute_table = s->c->no_table;
      mtl_compute_set_argument_table(s->enc, s->compute_table);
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
   uint32_t draw_err = KOSM_ERR_NONE;

   /* a held barrier stays held only while the encoder's next record ends it */
   if (s->held_after && op != KOSM_OP_S_END_ENCODER)
      held_flush(s);

   /* Flush a deferred render encoder before any op that cannot safely precede
    * a merged back-to-back render pass (compute, blit, barrier, vdec import,
    * end, errors). KOSM_OP_VDEC_IMPORT is always a hard pass boundary. */
   if (s->rp_deferred &&
       op != KOSM_OP_S_RENDER_BEGIN && op != KOSM_OP_PAD &&
       op != KOSM_OP_S_JUMP && op != KOSM_OP_S_INDEX_BASE &&
       op != KOSM_OP_S_ADDR && op != KOSM_OP_S_ADDR_DELTA &&
       op != KOSM_OP_S_TEXTURE)
      end_encoder(s);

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
      if (!(c->host->dp->caps.features & KOSM_FEATURE_MESH_RANGE))
         return KOSM_ERR_OP;
      if (arg || s->enc || s->mesh_left || !s->batch)
         return KOSM_ERR_STREAM;
      const struct kosm_s_mesh_range *m = (const void *)rec;
      uint64_t addr = kosm_u64_get(m->count);
      s->addr_hit = NULL;
      uint32_t err = addr_check(s, addr, sizeof(uint32_t));
      struct kh_region *r = s->addr_hit;
      if (err || !r || !r->ptr || (r->flags & KOSM_REGION_STREAMS))
         return KOSM_ERR_REGION;
      /* Finish the GPU count producer before reading its single word.
       * No guest-provided jump target and no wait per repeated batch.
       * Without a GPU (the fuzz harness) nothing may be submitted: the
       * count is the word the input left there. */
      if (!kh_no_gpu && !kh_x_submit_prefix(s->q, s->batch, false))
         return KOSM_ERR_STREAM;
      s->mesh_encoders = 0;
      s->mesh_waited = s->mesh_bytes;
      uint32_t n;
      memcpy(&n, r->ptr + (addr - r->gpu), sizeof(n));
      if (n > (1u << 22))
         return KOSM_ERR_RANGE;
      if (kh_no_gpu && n > KH_NO_GPU_REPLAYS)
         n = KH_NO_GPU_REPLAYS;
      s->mesh_left = n ? n : 1;
      s->mesh_region = s->r;
      s->mesh_pos = s->pos;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_MESH_NEXT:
      WANT(1);
      if (!(c->host->dp->caps.features & KOSM_FEATURE_MESH_RANGE))
         return KOSM_ERR_OP;
      if (arg || s->enc || !s->mesh_left)
         return KOSM_ERR_STREAM;
      if (--s->mesh_left) {
         s->r = s->mesh_region;
         s->pos = s->mesh_pos;
         if (!kh_no_gpu && (s->mesh_encoders >= KH_REPLAY_ENCODERS ||
                            s->mesh_bytes - s->mesh_waited >= KH_REPLAY_BYTES)) {
            /* a close need not sit through the rest */
            if (atomic_load_explicit(&c->refused, memory_order_acquire))
               return KOSM_ERR_STREAM;
            void *pool = kh_x_pool_push();
            const bool ok = kh_x_submit_prefix(s->q, s->batch, true);
            kh_x_pool_drain(&pool);
            if (!ok)
               return KOSM_ERR_STREAM;
            s->mesh_encoders = 0;
            s->mesh_waited = s->mesh_bytes;
         }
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
      commit_part(s);
      s->enc = mtl_new_compute_command_encoder(s->cmd);
      if (!s->enc)
         return KOSM_ERR_RANGE;
      s->enc_kind = 2;
      if (s->batch)
         s->batch->encoders++;
      s->mesh_encoders++;
      s->compute_imps = s->use_imp ? kh_imp_compute_enc(s->enc) : NULL;
      pend_take(s, 2);
      return KOSM_ERR_NONE;
   case KOSM_OP_S_END_ENCODER:
      WANT(1);
      if (arg || !s->enc)
         return arg ? KOSM_ERR_OP : KOSM_ERR_STREAM;
      if (s->enc_kind == 1 && kh_rp_merge_enabled() && s->rp_mergeable &&
          !s->held_after && rp_all_store(&s->rp_sig)) {
         s->rp_deferred = true;
         return KOSM_ERR_NONE;
      }
      end_encoder(s);
      return KOSM_ERR_NONE;
   case KOSM_OP_S_BARRIER: {
      WANT(KOSM_WORDS(struct kosm_s_barrier));
      const struct kosm_s_barrier *b = (const void *)rec;
      if (arg > KOSM_BARRIER_QUEUE_STAGES || !s->enc ||
          (b->after & ~(uint32_t)MTL_STAGE_ALL) ||
          (b->before & ~(uint32_t)MTL_STAGE_ALL))
         return !s->enc ? KOSM_ERR_STREAM : KOSM_ERR_RANGE;
      if (s->enc_kind == 1)
         s->rp_mergeable = false;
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
      const uint32_t after = as_stages(s, b->after), before = as_stages(s, b->before);
      if (arg == KOSM_BARRIER_STAGES && late_barrier() && s->q) {
         s->held_after = after;
         s->held_before = before;
      } else if (arg == KOSM_BARRIER_STAGES)
         imp_barrier_after_stages(s, after, before);
      else if (arg == KOSM_BARRIER_ENCODER_STAGES)
         imp_barrier_after_encoder_stages(s, after, before);
      else
         imp_barrier_after_queue_stages(s, after, before);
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
   case KOSM_OP_S_BUILD_AS2:
      WANT(KOSM_WORDS(struct kosm_s_build_as2));
      return as2_build(s, (const void *)rec, arg);
   case KOSM_OP_S_COPY_AS:
      WANT(KOSM_WORDS(struct kosm_s_copy_as));
      return as2_copy(s, (const void *)rec, arg);
   case KOSM_OP_S_WRITE_AS_SIZE:
      WANT(KOSM_WORDS(struct kosm_s_write_as_size));
      return as2_write_size(s, (const void *)rec, arg);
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
      struct kh_table_state *ts = table_state(s, t);
      if (!ts)
         return KOSM_ERR_LIMIT;
      ts->set &= ~(1u << arg);
      {
         const struct kh_arg_table_imps *ai = s->use_imp ? t->arg_imps : NULL;
         if (__builtin_expect(ai && ai->set_resource && o->gpu_resource_id, 1))
            ai->set_resource(t->mtl, ai->sel_set_resource,
                             (struct kh_mtl_resource_id){o->gpu_resource_id}, arg);
         else
            kh_x_bind_as(t->mtl, o->mtl, arg);
      }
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
      struct kh_table_state *ts = table_state(s, t);
      if (!ts)
         return KOSM_ERR_LIMIT;
      uint64_t addr = kosm_u64_get(a->address);
      ts->last[arg] = addr;
      ts->set |= 1u << arg;
      s->cur_table = ts;
      /* GPU addresses are not checked (PROTOCOL.md section 9) */
      imp_set_address(s, t, addr, arg);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_ADDR_DELTA: {
      WANT(1);
      uint32_t binding = arg >> 14, step = arg & KOSM_ADDR_DELTA_MAX_STEP;
      struct kh_table_state *ts = s->cur_table;
      if (!ts || binding >= ts->table->max_buffers || !(ts->set & (1u << binding)))
         return KOSM_ERR_STREAM;
      ts->last[binding] += 16ull * step;
      imp_set_address(s, ts->table, ts->last[binding], binding);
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
         const struct kh_render_enc_imps *ri = s->render_imps;
         if (__builtin_expect(ri && ri->set_arg_table, 1))
            ri->set_arg_table(s->enc, ri->sel_set_arg_table, o->mtl, arg);
         else
            mtl_render_set_argument_table(s->enc, o->mtl, arg);
         s->render_tables |= arg;
      } else {
         COMPUTE();
         if (arg)
            return KOSM_ERR_OP;
         const struct kh_compute_enc_imps *ci = s->compute_imps;
         if (__builtin_expect(ci && ci->set_arg_table, 1))
            ci->set_arg_table(s->enc, ci->sel_set_arg_table, o->mtl);
         else
            mtl_compute_set_argument_table(s->enc, o->mtl);
         s->compute_table = o->mtl;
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
      (void)stream_obj_wait(s, p);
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
      (void)stream_obj_wait(s, p);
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
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (__builtin_expect(ri && ri->set_depth_stencil, 1))
         ri->set_depth_stencil(s->enc, ri->sel_set_depth_stencil, d->mtl);
      else
         mtl_set_depth_stencil_state(s->enc, d->mtl);
      s->rp_state_dirty |= KH_RP_DIRTY_DEPTH_STENCIL;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_RASTER: {
      WANT(1);
      RENDER();
      if ((arg & 3) > 2 || (arg >> 4))
         return (arg >> 4) ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      s->rp_state_dirty |= KH_RP_DIRTY_RASTER;
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (!s->raster_set) {
         if (__builtin_expect(ri && ri->set_cull_mode, 1))
            ri->set_cull_mode(s->enc, ri->sel_set_cull_mode, arg & 3);
         else
            mtl_set_cull_mode(s->enc, arg & 3);
         if (__builtin_expect(ri && ri->set_front_winding, 1))
            ri->set_front_winding(s->enc, ri->sel_set_front_winding, (arg >> 2) & 1);
         else
            mtl_set_front_face_winding(s->enc, (arg >> 2) & 1);
         if (__builtin_expect(ri && ri->set_depth_clip, 1))
            ri->set_depth_clip(s->enc, ri->sel_set_depth_clip, (arg >> 3) & 1);
         else
            mtl_set_depth_clip_mode(s->enc, (arg >> 3) & 1);
         s->raster_state = (uint8_t)arg;
         s->raster_set = true;
      } else if (arg != s->raster_state) {
         uint8_t prev = s->raster_state;
         if ((arg & 3) != (prev & 3)) {
            if (__builtin_expect(ri && ri->set_cull_mode, 1))
               ri->set_cull_mode(s->enc, ri->sel_set_cull_mode, arg & 3);
            else
               mtl_set_cull_mode(s->enc, arg & 3);
         }
         if (((arg >> 2) & 1) != ((prev >> 2) & 1)) {
            if (__builtin_expect(ri && ri->set_front_winding, 1))
               ri->set_front_winding(s->enc, ri->sel_set_front_winding, (arg >> 2) & 1);
            else
               mtl_set_front_face_winding(s->enc, (arg >> 2) & 1);
         }
         if (((arg >> 3) & 1) != ((prev >> 3) & 1)) {
            if (__builtin_expect(ri && ri->set_depth_clip, 1))
               ri->set_depth_clip(s->enc, ri->sel_set_depth_clip, (arg >> 3) & 1);
            else
               mtl_set_depth_clip_mode(s->enc, (arg >> 3) & 1);
         }
         s->raster_state = (uint8_t)arg;
      }
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_STENCIL_REF: {
      RENDER();
      s->rp_state_dirty |= KH_RP_DIRTY_STENCIL_REF;
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (words == 1) {
         if (__builtin_expect(ri && ri->set_stencil_ref, 1))
            ri->set_stencil_ref(s->enc, ri->sel_set_stencil_ref, arg & 0xff, arg >> 8);
         else
            mtl_set_stencil_references(s->enc, arg & 0xff, arg >> 8);
         return KOSM_ERR_NONE;
      }
      WANT(KOSM_WORDS(struct kosm_s_stencil_ref));
      if (arg)
         return KOSM_ERR_OP;
      if (__builtin_expect(ri && ri->set_stencil_ref, 1))
         ri->set_stencil_ref(s->enc, ri->sel_set_stencil_ref, rec[1], rec[2]);
      else
         mtl_set_stencil_references(s->enc, rec[1], rec[2]);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DEPTH_BIAS: {
      WANT(KOSM_WORDS(struct kosm_s_depth_bias));
      RENDER();
      if (arg)
         return KOSM_ERR_OP;
      s->rp_state_dirty |= KH_RP_DIRTY_DEPTH_BIAS;
      const struct kosm_s_depth_bias *b = (const void *)rec;
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (__builtin_expect(ri && ri->set_depth_bias, 1))
         ri->set_depth_bias(s->enc, ri->sel_set_depth_bias,
                            b->bias, b->slope_scale, b->clamp);
      else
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
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (__builtin_expect(ri && ri->set_viewports, 1))
         ri->set_viewports(s->enc, ri->sel_set_viewports, vp, arg);
      else
         mtl_set_viewports(s->enc, vp, arg);
      s->rp_state_dirty |= KH_RP_DIRTY_VIEWPORTS;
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
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (__builtin_expect(ri && ri->set_scissors, 1))
         ri->set_scissors(s->enc, ri->sel_set_scissors, sr, arg);
      else
         mtl_set_scissor_rects(s->enc, sr, arg);
      s->rp_state_dirty |= KH_RP_DIRTY_SCISSORS;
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
      if (arg != 1 || ids[0] != 0)
         s->rp_mergeable = false;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_STORE_ACTION: {
      WANT(1);
      RENDER();
      uint32_t which = arg & 3, index = (arg >> 2) & 7, action = (arg >> 5) & 7;
      if (which > 2 || action > 5 || (arg >> 8) || (which && index))
         return KOSM_ERR_RANGE;
      /* Metal takes one for an attachment the pass has, begun with
       * MTLStoreActionUnknown, and only a known action */
      struct kh_rp_att_sig *sig =
         which == KH_ATT_COLOR ? ((s->rp_sig.color_mask >> index) & 1 ? &s->rp_sig.color[index] : NULL)
         : which == KH_ATT_DEPTH ? (s->rp_sig.has_depth ? &s->rp_sig.depth : NULL)
                                 : (s->rp_sig.has_stencil ? &s->rp_sig.stencil : NULL);
      if (!sig || action == MTL_STORE_ACTION_UNKNOWN ||
          !att_store_ok((enum kh_att_kind)which, action, sig->resolve) ||
          (sig->init_store != MTL_STORE_ACTION_UNKNOWN && sig->init_store != action)) {
         snprintf(s->why, sizeof(s->why), "store action %u for %s attachment %u", action,
                  sig ? "the" : "no", which ? 7 + which : index);
         return KOSM_ERR_RANGE;
      }
      /* with merged passes end_encoder sets it */
      if (sig->init_store == MTL_STORE_ACTION_UNKNOWN && !kh_rp_merge_enabled()) {
         if (which == KH_ATT_COLOR)
            mtl_render_set_color_store_action(s->enc, action, index);
         else if (which == KH_ATT_DEPTH)
            kh_x_depth_store(s->enc, action);
         else
            kh_x_stencil_store(s->enc, action);
      }
      sig->eff_store = (uint8_t)action;
      if (action != MTL_STORE_ACTION_STORE)
         s->rp_mergeable = false;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW: {
      WANT(KOSM_WORDS(struct kosm_s_draw));
      RENDER();
      if (arg > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP)
         return arg & ~7u ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      const struct kosm_s_draw *d = (const void *)rec;
      if (draw_ready(s, &draw_err) && d->instance_count) { /* Metal takes no draw of none */
         const struct kh_render_enc_imps *ri = s->render_imps;
         if (__builtin_expect(ri && ri->draw_primitives, 1))
            ri->draw_primitives(s->enc, ri->sel_draw_primitives, arg,
                                d->vertex_start, d->vertex_count,
                                d->instance_count, d->base_instance);
         else
            mtl_draw_primitives(s->enc, arg, d->vertex_start, d->vertex_count,
                                d->instance_count, d->base_instance);
      }
      return draw_err;
   }
   case KOSM_OP_S_DRAW_SHORT: {
      WANT(KOSM_WORDS(struct kosm_s_draw_short));
      RENDER();
      if (arg > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP)
         return arg & ~7u ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      const struct kosm_s_draw_short *d = (const void *)rec;
      if (draw_ready(s, &draw_err)) {
         const struct kh_render_enc_imps *ri = s->render_imps;
         if (__builtin_expect(ri && ri->draw_primitives, 1))
            ri->draw_primitives(s->enc, ri->sel_draw_primitives, arg,
                                d->vertex_start, d->vertex_count, 1, 0);
         else
            mtl_draw_primitives(s->enc, arg, d->vertex_start, d->vertex_count, 1, 0);
      }
      return draw_err;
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
      if (draw_ready(s, &draw_err) && d->instance_count) {
         const struct kh_render_enc_imps *ri = s->render_imps;
         if (__builtin_expect(ri && ri->draw_indexed, 1))
            ri->draw_indexed(s->enc, ri->sel_draw_indexed, arg & 7,
                             d->index_count, (arg >> 3) & 1,
                             kosm_u64_get(d->index_address),
                             kosm_u64_get(d->index_length),
                             d->instance_count, (int64_t)d->base_vertex,
                             d->base_instance);
         else
            mtl_draw_indexed_primitives(s->enc, arg & 7, d->index_count,
                                        (arg >> 3) & 1,
                                        kosm_u64_get(d->index_address),
                                        kosm_u64_get(d->index_length),
                                        d->instance_count, d->base_vertex,
                                        d->base_instance);
      }
      return draw_err;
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
      if (draw_ready(s, &draw_err)) {
         const struct kh_render_enc_imps *ri = s->render_imps;
         if (__builtin_expect(ri && ri->draw_indexed, 1))
            ri->draw_indexed(s->enc, ri->sel_draw_indexed, arg & 7,
                             d->index_count, (arg >> 3) & 1,
                             s->index_addr[slot] + d->first_byte,
                             s->index_len[slot] - d->first_byte, 1,
                             (int64_t)d->base_vertex, 0);
         else
            mtl_draw_indexed_primitives(s->enc, arg & 7, d->index_count,
                                        (arg >> 3) & 1,
                                        s->index_addr[slot] + d->first_byte,
                                        s->index_len[slot] - d->first_byte, 1,
                                        d->base_vertex, 0);
      }
      return draw_err;
   }
   case KOSM_OP_S_DISPATCH: {
      WANT(KOSM_WORDS(struct kosm_s_dispatch));
      COMPUTE();
      const struct kosm_s_dispatch *d = (const void *)rec;
      if (arg || d->pad)
         return KOSM_ERR_OP;
      uint64_t local = (uint64_t)d->local[0] * d->local[1] * d->local[2];
      if (!local || local > 1024 || !grid_fits(d, false))
         return KOSM_ERR_RANGE;
      uint32_t err;
      if (!compute_ready(s, local, &err))
         return err;
      if (!d->grid[0] || !d->grid[1] || !d->grid[2])
         return KOSM_ERR_NONE;         /* nothing to do, and Metal takes none of it */
      const struct mtl_size grid = {d->grid[0], d->grid[1], d->grid[2]};
      const struct mtl_size lsz = {d->local[0], d->local[1], d->local[2]};
      const struct kh_compute_enc_imps *ci = s->compute_imps;
      if (__builtin_expect(ci && ci->dispatch_threads, 1))
         ci->dispatch_threads(s->enc, ci->sel_dispatch_threads, grid, lsz);
      else
         mtl_dispatch_threads(s->enc, grid, lsz);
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
      const struct kh_compute_enc_imps *ci = s->compute_imps;
      uint64_t src = cp->src.offset, dst = cp->dst.offset;
      for (uint32_t left = cp->size; left;) {
         uint32_t n = left;
         if (resident_run(dst_pages, dst, &n)) {
            for (uint32_t at = 0; at < n;) {
               uint32_t len = n - at;
               if (resident_run(src_pages, src + at, &len)) {
                  if (__builtin_expect(ci && ci->copy_buffer, 1))
                     ci->copy_buffer(s->enc, ci->sel_copy_buffer, src_buf,
                                     src + at, dst_buf, dst + at, len);
                  else
                     mtl_copy_from_buffer_to_buffer(s->enc, src_buf, src + at,
                                                    dst_buf, dst + at, len);
               } else {
                  imp_fill_buffer(s, dst_buf, dst + at, len, 0);
               }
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
      /* Whole texels or blocks a row, and from one on; the depth or the stencil of a texture
       * that has them (arg, MTLBlitOption), never both */
      const uint32_t unit = bcb ? bcb : f && f->bytes ? f->bytes : arg & 2 ? 1 : 4;
      if (cp->stride % unit || cp->buffer.offset % unit || arg == 3 || (arg && (!f || f->cls < KH_FMT_DEPTH)))
         return KOSM_ERR_RANGE;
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
      if (draw_ready(s, &draw_err)) {
         const struct kh_render_enc_imps *ri = s->render_imps;
         if (__builtin_expect(ri && ri->draw_indirect, 1))
            ri->draw_indirect(s->enc, ri->sel_draw_indirect, arg, ind);
         else
            mtl_draw_primitives_indirect(s->enc, arg, ind);
      }
      return draw_err;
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
      if (draw_ready(s, &draw_err)) {
         const struct kh_render_enc_imps *ri = s->render_imps;
         if (__builtin_expect(ri && ri->draw_indexed_indirect, 1))
            ri->draw_indexed_indirect(s->enc, ri->sel_draw_indexed_indirect,
                                      arg & 7, (arg >> 3) & 1,
                                      kosm_u64_get(d->index_address),
                                      kosm_u64_get(d->index_length), ind);
         else
            mtl_draw_indexed_primitives_indirect(s->enc, arg & 7, (arg >> 3) & 1,
                                                 kosm_u64_get(d->index_address),
                                                 kosm_u64_get(d->index_length), ind);
      }
      return draw_err;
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
      /* Groups: a grid. Threads: a grid and the group's size, which only the
       * GPU sees; it runs nothing for a size of 0 or above the pipeline's. */
      uint32_t err = addr_check(s, ind, groups ? 12 : 24);
      if (err)
         return err;
      if (!compute_ready(s, groups ? (uint64_t)d->local[0] * d->local[1] * d->local[2] : 0, &err))
         return err;
      const struct kh_compute_enc_imps *ci = s->compute_imps;
      if (groups) {
         const struct mtl_size lsz = {d->local[0], d->local[1], d->local[2]};
         if (__builtin_expect(ci && ci->dispatch_groups_indirect, 1))
            ci->dispatch_groups_indirect(s->enc, ci->sel_dispatch_groups_indirect,
                                         ind, lsz);
         else
            mtl_dispatch_threadgroups_with_indirect_buffer(s->enc, ind, lsz);
      } else {
         mtl_dispatch_threads_with_indirect_buffer(s->enc, ind);
      }
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_VISIBILITY_MODE: { /* 1.3 */
      WANT(KOSM_WORDS(struct kosm_s_visibility_mode));
      RENDER();
      s->rp_mergeable = false;
      const struct kosm_s_visibility_mode *v = (const void *)rec;
      if (arg > MTL_VISIBILITY_RESULT_MODE_COUNTING)
         return arg & ~3u ? KOSM_ERR_OP : KOSM_ERR_RANGE;
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (arg == MTL_VISIBILITY_RESULT_MODE_DISABLED) {
         if (v->result.region || v->result.offset)
            return KOSM_ERR_OP;
         if (s->vis_region) {
            if (__builtin_expect(ri && ri->set_visibility_mode, 1))
               ri->set_visibility_mode(s->enc, ri->sel_set_visibility_mode, arg, 0);
            else
               mtl_set_visibility_result_mode(s->enc, arg, 0);
         }
         return KOSM_ERR_NONE;
      }
      /* the result in the pass's visibility region/buffer, 8-byte aligned */
      void *unused = NULL;
      if (!s->vis_region || v->result.region != s->vis_region ||
          (v->result.offset & 7) || !buf_ref_check(c, v->result, 8, &unused))
         return KOSM_ERR_REGION;
      if (__builtin_expect(ri && ri->set_visibility_mode, 1))
         ri->set_visibility_mode(s->enc, ri->sel_set_visibility_mode,
                                 arg, v->result.offset);
      else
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
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (__builtin_expect(ri && ri->set_depth_bounds, 1))
         ri->set_depth_bounds(s->enc, ri->sel_set_depth_bounds, lo, hi);
      else
         mtl_set_depth_test_bounds(s->enc, lo, hi);
      s->rp_state_dirty |= KH_RP_DIRTY_DEPTH_BOUNDS;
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
      if (s->enc_kind == 1)
         s->rp_mergeable = false;
      const struct kosm_s_fence *f = (const void *)rec;
      if (f->stages & ~(uint32_t)MTL_STAGE_ALL)
         return KOSM_ERR_RANGE;
      struct kh_obj *fo = kh_obj_get(c, f->fence, KH_FENCE);
      if (!fo || !fo->mtl)
         return KOSM_ERR_ID;
      /* Metal takes the encoder's own stages only, and at least one: of
       * others all the encoder has */
      const uint32_t mine =
         s->enc_kind == 1 ? KH_STAGES_RENDER_ALL : KH_STAGES_COMPUTE_ALL;
      const uint32_t own = as_stages(s, f->stages) & mine;
      const uint32_t stages = own ? own : mine;
      const struct kh_common_enc_imps *ci = stream_common_imps(s);
      if (op == KOSM_OP_S_FENCE_UPDATE) {
         if (__builtin_expect(ci && ci->update_fence, 1))
            ci->update_fence(s->enc, ci->sel_update_fence, fo->mtl, stages);
         else
            mtl_update_fence(s->enc, fo->mtl, stages);
      } else {
         if (__builtin_expect(ci && ci->wait_for_fence, 1))
            ci->wait_for_fence(s->enc, ci->sel_wait_for_fence, fo->mtl, stages);
         else
            mtl_wait_for_fence(s->enc, fo->mtl, stages);
      }
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_THREADGROUP_MEMORY: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_tg_mem));
      COMPUTE();
      const struct kosm_s_tg_mem *tm = (const void *)rec;
      if (arg >= 31 || (tm->length & 15) || tm->length > c->host->dp->caps.max_threadgroup_memory)
         return KOSM_ERR_RANGE;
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
      if (s->enc_kind == 1 &&
          rp_sig_uses_texture(&s->rp_sig, tx->id, tx->root_tex_id, tx->mtl)) {
         if (s->rp_deferred)
            end_encoder(s);
         else
            s->rp_mergeable = false;
      }
      const struct kh_arg_table_imps *ai = s->use_imp ? tb->arg_imps : NULL;
      if (__builtin_expect(ai && ai->set_texture && tx->gpu_resource_id, 1))
         ai->set_texture(tb->mtl, ai->sel_set_texture,
                         (struct kh_mtl_resource_id){tx->gpu_resource_id}, arg);
      else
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
            imp_fill_buffer(s, dst_buf, dst, n, (uint8_t)arg);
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
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (__builtin_expect(ri && ri->set_blend_color, 1))
         ri->set_blend_color(s->enc, ri->sel_set_blend_color,
                             bc->r, bc->g, bc->b, bc->a);
      else
         kh_x_blend_color(s->enc, bc->r, bc->g, bc->b, bc->a);
      s->rp_state_dirty |= KH_RP_DIRTY_BLEND_COLOR;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DISPATCH_GROUPS: { /* 1.4 */
      WANT(KOSM_WORDS(struct kosm_s_dispatch));
      COMPUTE();
      const struct kosm_s_dispatch *d = (const void *)rec;
      if (arg || d->pad)
         return KOSM_ERR_OP;
      uint64_t local = (uint64_t)d->local[0] * d->local[1] * d->local[2];
      if (!local || local > 1024 || !grid_fits(d, true))
         return KOSM_ERR_RANGE;
      uint32_t err;
      if (!compute_ready(s, local, &err))
         return err;
      if (!d->grid[0] || !d->grid[1] || !d->grid[2])
         return KOSM_ERR_NONE;         /* nothing to do, and Metal takes none of it */
      const struct kh_compute_enc_imps *ci = s->compute_imps;
      if (__builtin_expect(ci && ci->dispatch_groups, 1))
         ci->dispatch_groups(s->enc, ci->sel_dispatch_groups,
                             (struct mtl_size){d->grid[0], d->grid[1], d->grid[2]},
                             (struct mtl_size){d->local[0], d->local[1], d->local[2]});
      else
         kh_x_dispatch_groups(s->enc, d->grid[0], d->grid[1], d->grid[2],
                              d->local[0], d->local[1], d->local[2]);
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_FILL_MODE: { /* 1.4 */
      WANT(1);
      RENDER();
      if (arg > 1)
         return KOSM_ERR_RANGE;
      const struct kh_render_enc_imps *ri = s->render_imps;
      if (__builtin_expect(ri && ri->set_fill_mode, 1))
         ri->set_fill_mode(s->enc, ri->sel_set_fill_mode, arg);
      else
         kh_x_fill_mode(s->enc, arg);
      s->rp_state_dirty |= KH_RP_DIRTY_FILL_MODE;
      return KOSM_ERR_NONE;
   }
   case KOSM_OP_S_DRAW_MESH: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_draw_mesh));
      if (arg || !(c->host->dp->caps.features & KOSM_FEATURE_MESH))
         return KOSM_ERR_OP;
      RENDER();
      const struct kosm_s_draw_mesh *d = (const void *)rec;
      uint64_t otg = group_threads(d->object_tg);
      uint64_t mtg = group_threads(d->mesh_tg);
      if (otg > GROUP_MOST || !mtg || mtg > GROUP_MOST)
         return KOSM_ERR_RANGE;
      if (mesh_ready(s, otg, mtg, &draw_err) &&
          d->grid[0] && d->grid[1] && d->grid[2])
         kh_x_draw_mesh(s->enc, d->grid, d->object_tg, d->mesh_tg);
      return draw_err;
   }
   case KOSM_OP_S_DRAW_MESH_INDIRECT: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_draw_mesh_indirect));
      if (arg || !(c->host->dp->caps.features & KOSM_FEATURE_MESH))
         return KOSM_ERR_OP;
      RENDER();
      const struct kosm_s_draw_mesh_indirect *d = (const void *)rec;
      uint64_t otg = group_threads(d->object_tg);
      uint64_t mtg = group_threads(d->mesh_tg);
      if (otg > GROUP_MOST || !mtg || mtg > GROUP_MOST)
         return KOSM_ERR_RANGE;
      uint64_t ind = kosm_u64_get(d->indirect);
      uint32_t err = addr_check(s, ind, 12);
      if (err)
         return err;
      if (mesh_ready(s, otg, mtg, &draw_err))
         kh_x_draw_mesh_indirect(s->enc, ind, d->object_tg, d->mesh_tg);
      return draw_err;
   }
   case KOSM_OP_S_MULTI_PREPARE: {
      WANT(KOSM_WORDS(struct kosm_s_multi_prepare));
      COMPUTE();
      if (!(c->host->dp->caps.features & KOSM_FEATURE_MULTI_DRAW) || !s->q)
         return KOSM_ERR_OP;
      const struct kosm_s_multi_prepare *m = (const void *)rec;
      const bool indexed = m->flags & KOSM_MULTI_INDEXED;
      const uint64_t count = kosm_u64_get(m->count);
      const uint64_t index = kosm_u64_get(m->index_address);
      const uint64_t index_bytes = kosm_u64_get(m->index_length);
      if (m->pad || (m->flags & ~(KOSM_MULTI_INDEXED | 0xfu)) ||
          (!indexed && ((m->flags & 8u) || index || index_bytes)) || (!count && m->first))
         return KOSM_ERR_OP;
      const uint32_t size = indexed ? 20 : 16;
      if (arg >= KOSM_MULTI_SLOTS || (m->flags & 7u) > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP ||
          !m->max_count || m->max_count > KOSM_MULTI_COUNT_MOST || (m->stride & 3) ||
          m->stride < size || m->stride > KOSM_MULTI_STRIDE_MOST ||
          (index & ((m->flags & 8u) ? 3u : 1u)) || index_bytes > UINT32_MAX * 4ull)
         return KOSM_ERR_RANGE;
      uint32_t err = addr_check(s, kosm_u64_get(m->args),
                                (uint64_t)m->stride * (m->max_count - 1) + size);
      if (!err && count)
         err = addr_check(s, count, 4);
      /* the kernel holds the indices to index_length, so that must be ours */
      if (!err && indexed)
         err = addr_check(s, index & ~3ull, index_bytes + (index & 3u));
      if (err)
         return err;
      err = kh_multi_prepare(s->q, s->commit_no, s->enc, s->compute_table, arg, m);
      s->compute_pipeline = NULL;
      s->compute_pipeline_set = false;
      return err;
   }
   case KOSM_OP_S_MULTI_DRAW: {
      WANT(1);
      RENDER();
      if (!(c->host->dp->caps.features & KOSM_FEATURE_MULTI_DRAW) || !s->q)
         return KOSM_ERR_OP;
      if (arg >= KOSM_MULTI_SLOTS)
         return KOSM_ERR_RANGE;
      if (!s->render_pipeline || !s->render_pipeline->multi_draw)
         return KOSM_ERR_STREAM;
      bool drawn = false;
      const bool draw = draw_ready(s, &draw_err);
      if (draw_err)
         return draw_err;
      /* the GPU faults on a pipeline built without */
      const bool whole = draw && kosm_host_pipeline_multi(s->render_pipeline->pl);
      const uint32_t err =
         kh_multi_draw(s->q, s->commit_no, s->enc, arg, draw, whole, &drawn);
      if (!err && !drawn)
         atomic_fetch_add(&c->host->st.refusals, 1);
      return err;
   }
   case KOSM_OP_S_RENDER_TIMESTAMP: { /* 1.10 */
      WANT(KOSM_WORDS(struct kosm_s_timestamp));
      RENDER();
      s->rp_mergeable = false;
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

/* An allocator for the next commit or the next part of one (encode thread),
 * reset: the first nobody has (its memory is warm), or a new one. Never one
 * the GPU still has work from (struct kh_allocator). There is always room:
 * kh_ahead() bounds the commits, which have one each at the end, and
 * KH_PART_ALLOCATORS the parts before. Allocators hold their memory; those
 * only a burst needed are at the end of the row and go when they were not
 * taken for KH_ALLOCATOR_IDLE takes. NULL: Metal gives none. */
static struct kh_allocator *
allocator_take(struct kh_queue *q)
{
   const uint64_t take = ++q->allocator_takes;
   struct kh_allocator *a = q->alloc_count ? &q->alloc[q->alloc_count - 1] : NULL;
   if (a && !atomic_load_explicit(&a->taken, memory_order_acquire) &&
       take - a->last > KH_ALLOCATOR_IDLE) {
      mtl_release(a->mtl);
      a->mtl = NULL;
      q->alloc_count--;
   }
   uint32_t i = 0;
   while (i < q->alloc_count &&
          atomic_load_explicit(&q->alloc[i].taken, memory_order_acquire))
      i++;
   if (i == KH_ALLOCATORS)
      return NULL;
   a = &q->alloc[i];
   if (i == q->alloc_count) {
      a->mtl = mtl_new_command_allocator(q->ctx->host->device);
      if (!a->mtl)
         return NULL;
      a->used = false;
      q->alloc_count++;
   }
   if (a->used)
      mtl_command_allocator_reset(a->mtl);
   a->used = true;
   a->last = take;
   a->parts = NULL;
   atomic_store_explicit(&a->taken, true, memory_order_relaxed);
   return a;
}

/* What was encoded with it has completed, or never went to Metal. */
static void
allocator_give(struct kh_allocator *a)
{
   atomic_store_explicit(&a->taken, false, memory_order_release);
}

/* ------------------------------------------------------------------------
 * Commits in parts
 *
 * A game's frame can be one command buffer of more than a hundred encoders.
 * Metal gets such a commit in parts, each submitted at an encoder's end
 * once split_encoders() encoders are in it, for two reasons. The GPU
 * starts on the first while the rest is still encoded. And a long command
 * buffer runs out of something in the GPU's queue: on an M6 Counter-Strike
 * 2's command buffer of 122 encoders stood still for 0.45 to 0.7 ms before
 * its 82nd, whichever pass that was, in every image.
 *
 * The parts are command buffers of one queue in the same order, so the
 * encoders' barriers hold across them. For the guest there is still one
 * commit: it completes when its last part and all before have, with the
 * first one's start and an error of any. A commit refused on the way
 * completes when the parts submitted by then have (parts_drop).
 * ------------------------------------------------------------------------ */
struct kh_parts {
   dispatch_group_t early;            /* the parts submitted before the last */
   os_unfair_lock lock;
   uint32_t left;                     /* parts not completed, the last one too */
   double start, end;
   uint32_t error;
   /* what the last part's feedback says of the batch it ends */
   struct kh_ctx *ctx;
   uint32_t queue, count;
   uint64_t first_no;
   uint32_t flags[KH_COALESCE_MAX_COMMITS];
   double starts[KH_COALESCE_MAX_COMMITS], ends[KH_COALESCE_MAX_COMMITS];
};

/* GUESTHOUSE_KOSM_SPLIT_ENCODERS: encoders to a part, 0 for whole commits;
 * switch file GUESTHOUSE_KOSM_SPLIT_ENCODERS_FILE or kosm/split-encoders. */
static uint32_t
split_encoders(void)
{
   static struct kh_switch sw = {"GUESTHOUSE_KOSM_SPLIT_ENCODERS",
                                 "GUESTHOUSE_KOSM_SPLIT_ENCODERS_FILE",
                                 "split-encoders", KH_SPLIT_ENCODERS, -1};
   int v = switch_value(&sw);
   return v < 0 ? 0 : (uint32_t)v;
}

static void
parts_free(struct kh_parts *p)
{
   dispatch_release(p->early);
   free(p);
}

bool
kh_parts_wait(struct kh_queue *q)
{
   while (q->parts &&
          dispatch_group_wait(q->parts->early, dispatch_time(DISPATCH_TIME_NOW, 20000000)))
      if (atomic_load(&q->ctx->refused))
         return false;
   return true;
}

/* One part is done. The one that ends last completes the batch. */
static void
parts_done(struct kh_parts *p, uint32_t error, double start, double end)
{
   os_unfair_lock_lock(&p->lock);
   if (start > 0 && (!p->start || start < p->start))
      p->start = start;
   if (end > p->end)
      p->end = end;
   if (!p->error)
      p->error = error;
   const bool last = --p->left == 0;
   os_unfair_lock_unlock(&p->lock);
   if (!last)
      return;
   if (p->start > 0)
      p->starts[0] = p->start;
   for (uint32_t i = 0; i < p->count; i++)
      if (p->ends[i] < p->end)
         p->ends[i] = p->end;
   kh_commit_complete_batch(p->ctx, p->queue, p->first_no, p->count, p->flags,
                            p->starts, p->ends, p->error, 0, 0); /* each part recorded its time */
   parts_free(p);
}

/* A batch that will not run to its end, its first commit submitted in part:
 * the last part, which never comes, counts as done with an error, and the
 * batch completes when the parts that were submitted have. Its objects and
 * allocator stay until then, and later commits complete behind it. Nobody
 * waits here: the parts may stand behind an event that is never signalled,
 * and a close joins this thread. */
static void
parts_drop(struct kh_queue *q, struct kh_parts *p, uint64_t first_no, uint32_t count,
           const uint32_t *flags)
{
   p->count = count;
   p->first_no = first_no;
   memcpy(p->flags, flags, count * sizeof(flags[0]));
   parts_done(p, MTL_COMMAND_QUEUE_ERROR_NOT_PERMITTED, 0, 0);
}

/* The commit being encoded is given up, whether parts of it run or not. */
static void
commit_drop(struct kh_queue *q, const struct kh_work *w)
{
   struct kh_parts *p = q->parts;
   if (!p) {
      kh_commit_skipped(q, w);
      return;
   }
   q->parts = NULL;
   kh_commit_passed(q, w->commit_no);
   parts_drop(q, p, w->commit_no, 1, &w->flags);
}

static void
part_feedback(struct mtl_feedback_data *d)
{
   struct kh_allocator *a = d->user_data;
   struct kh_parts *p = a->parts;
   dispatch_group_t early = p->early;
   dispatch_retain(early);
   /* the host may have gone while this part waited */
   kh_commit_gpu_time(p->ctx, d->gpu_start, d->gpu_end);
   atomic_fetch_add_explicit(&p->ctx->parts_done, 1, memory_order_relaxed);
   /* given back before it counts as back: commit_part relies on one being free */
   allocator_give(a);
   atomic_fetch_sub_explicit(&p->ctx->q[p->queue].parts_out, 1, memory_order_release);
   parts_done(p, d->error, d->gpu_start, d->gpu_end);
   dispatch_group_leave(early);
   dispatch_release(early);
}

/* Between two encoders: submits what the commit has so far, if enough. The
 * commit goes on with another allocator; with KH_PART_ALLOCATORS parts in
 * flight it goes on as it is, and tries again after the next encoder. */
static void
commit_part(struct kh_stream *s)
{
   struct kh_queue *q = s->q;
   struct kh_batch *b = s->batch;
   if (!q || !b || kh_no_gpu)
      return;
   const uint32_t most = split_encoders();
   if (!most || b->encoders < most ||
       atomic_load_explicit(&s->c->refused, memory_order_acquire) ||
       atomic_load_explicit(&q->parts_out, memory_order_acquire) >= KH_PART_ALLOCATORS)
      return;
   struct kh_allocator *next = allocator_take(q);
   if (!next)
      return;
   mtl_commit_options *opt = mtl_new_commit_options();
   if (!opt) {
      allocator_give(next);
      return;
   }
   struct kh_parts *p = q->parts;
   if (!p) {
      p = calloc(1, sizeof(*p));
      dispatch_group_t early = p ? dispatch_group_create() : NULL;
      if (!early) {
         free(p);
         mtl_release(opt);
         allocator_give(next);
         return;
      }
      p->early = early;
      p->lock = OS_UNFAIR_LOCK_INIT;
      p->left = 1;
      p->ctx = s->c;
      p->queue = q->index;
      q->parts = p;
   }
   /* commits before this one go first, so it will be the first of its batch,
    * the only one whose parts are looked at */
   if (q->coalesce.commit_count > 0)
      kh_coalesce_flush(q, KH_FLUSH_PART);
   os_unfair_lock_lock(&p->lock);
   p->left++;
   os_unfair_lock_unlock(&p->lock);
   dispatch_group_enter(p->early);
   atomic_fetch_add_explicit(&q->parts_out, 1, memory_order_relaxed);
   q->cur_alloc->parts = p;
   mtl_commit_options_add_feedback_handler(opt, part_feedback, q->cur_alloc);
   mtl_end_command_buffer(s->cmd);
   mtl_command_queue_commit(q->mtl_queue, b->cmds, b->count, opt);
   mtl_release(opt);
   /* a committed command buffer may begin again at once, its allocator only
    * once this part has completed */
   q->cur_alloc = next;
   b->allocator = next->mtl;
   mtl_begin_command_buffer(s->cmd, b->allocator);
   b->cmds[0] = s->cmd;
   b->count = 1;
   b->encoders = 0;
   atomic_fetch_add_explicit(&s->c->host->st.parts, 1, memory_order_relaxed);
}

static void
feedback(struct mtl_feedback_data *d)
{
   struct kh_feedback *f0 = d->user_data;
   struct kh_ctx *ctx = f0->ctx;
   const uint32_t queue = f0->queue;
   uint32_t count = f0->batch_count ? f0->batch_count : 1u;
   if (count > KH_COALESCE_MAX_COMMITS)
      count = KH_COALESCE_MAX_COMMITS;
   const uint64_t first_no = f0->commit_no;
   struct kh_queue *q = &ctx->q[queue];

   /* Copy all per-commit metadata onto the stack BEFORE advancing done_upto,
    * so the encode thread cannot recycle q->fb[] slots while we read them. */
   uint32_t flags[KH_COALESCE_MAX_COMMITS];
   double starts[KH_COALESCE_MAX_COMMITS], ends[KH_COALESCE_MAX_COMMITS];
   for (uint32_t i = 0; i < count; i++) {
      struct kh_feedback *fi = &q->fb[(first_no + i) % KH_WINDOW];
      flags[i] = fi->flags;
      starts[i] = fi->prefix_start ? fi->prefix_start : d->gpu_start;
      ends[i] = d->gpu_end ? d->gpu_end : fi->prefix_end;
      allocator_give(fi->allocator);
   }
   struct kh_parts *p = f0->parts;
   if (p) {
      p->count = count;
      p->first_no = first_no;
      memcpy(p->flags, flags, count * sizeof(flags[0]));
      memcpy(p->starts, starts, count * sizeof(starts[0]));
      memcpy(p->ends, ends, count * sizeof(ends[0]));
      kh_commit_gpu_time(ctx, d->gpu_start, d->gpu_end);
      parts_done(p, d->error, starts[0], d->gpu_end);
      return;
   }
   /* The guest completion spans the whole commit. Only the suffix ran
    * during this Metal submission; prefixes recorded their own feedback. */
   kh_commit_complete_batch(ctx, queue, first_no, count, flags, starts, ends,
                            d->error, d->gpu_start, d->gpu_end);
}

/* Encoding ahead. A commit was encoded only when the commit eight before
 * it had completed (eight allocators in turn, each reset for its commit),
 * and the encode thread asked for that every 20 us. A program that hands a
 * frame's commits in one burst (23 in the CS2-like load) had most of them
 * wait for the GPU that way, and the naps cost CPU. Now the thread goes on:
 * every commit has an allocator of its own (allocator_take) and it waits only
 * when kh_ahead() commits are in flight.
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

static inline void
atomic_max_u64(_Atomic uint64_t *dst, uint64_t v)
{
   uint64_t cur = atomic_load_explicit(dst, memory_order_relaxed);
   while (v > cur &&
          !atomic_compare_exchange_weak_explicit(dst, &cur, v,
                                                 memory_order_relaxed,
                                                 memory_order_relaxed))
      ;
}

void
kh_coalesce_skip_all(struct kh_queue *q)
{
   const uint32_t n = q->coalesce.commit_count;
   if (!n)
      return;
   struct kh_ctx *c = q->ctx;
   const uint64_t first_no = q->coalesce.commits[0].commit_no;
   const uint64_t last_no = q->coalesce.commits[n - 1].commit_no;
   const uint64_t last_ring_end = q->coalesce.commits[n - 1].ring_end;
   uint32_t flags[KH_COALESCE_MAX_COMMITS];
   double zeros[KH_COALESCE_MAX_COMMITS] = {0};
   for (uint32_t i = 0; i < n; i++)
      flags[i] = q->coalesce.commits[i].flags;
   struct kh_parts *parts = q->coalesce.commits[0].parts;

   q->coalesce.commit_count = 0;
   q->coalesce.cmd_count = 0;
   q->coalesce.stream_records = 0;
   if (!q->coalesce.encoding)
      q->coalesce.cb_cursor = 0;
   if (last_no > atomic_load_explicit(&q->submitted_seq, memory_order_relaxed))
      atomic_store_explicit(&q->submitted_seq, last_no, memory_order_release);

   if (q->show_event && last_no > q->show_signaled) {
      if (!kh_no_gpu && q->mtl_queue &&
          !atomic_load_explicit(&c->refused, memory_order_acquire)) {
         mtl_signal_event(q->mtl_queue, q->show_event, last_no);
      } else {
         kh_x_signal_event_cpu(q->show_event, last_no);
         if (last_no > q->show_cpu_signaled)
            q->show_cpu_signaled = last_no;
      }
      q->show_signaled = last_no;
   }
   if (parts)
      parts_drop(q, parts, first_no, n, flags);
   else
      kh_commit_complete_batch(c, q->index, first_no, n, flags, zeros, zeros,
                               MTL_COMMAND_QUEUE_ERROR_NOT_PERMITTED, 0, 0);
   kh_mark_encoded(c, q, last_ring_end);
}

void
kh_coalesce_flush(struct kh_queue *q, enum kh_flush_reason reason)
{
   const uint32_t n = q->coalesce.commit_count;
   if (!n)
      return;
   struct kh_ctx *c = q->ctx;
   const uint32_t cmd_count = q->coalesce.cmd_count;
   const uint64_t first_no = q->coalesce.commits[0].commit_no;
   const uint64_t last_no = q->coalesce.commits[n - 1].commit_no;
   const uint64_t last_ring_end = q->coalesce.commits[n - 1].ring_end;

   atomic_fetch_add_explicit(&c->host->st.coalesce_commits, n, memory_order_relaxed);
   atomic_fetch_add_explicit(&c->host->st.coalesce_submits, 1, memory_order_relaxed);
   atomic_max_u64(&c->host->st.coalesce_max_batch, n);
   atomic_max_u64(&c->host->st.coalesce_max_cmds, cmd_count);
   if (reason < KH_FLUSH_COUNT)
      atomic_fetch_add_explicit(&c->host->st.coalesce_flush[reason], 1,
                                memory_order_relaxed);
   if (reason == KH_FLUSH_ADAPTIVE_IDLE)
      atomic_fetch_add_explicit(&c->host->st.adaptive_flush_idle, 1,
                                memory_order_relaxed);
   if (n > 1) {
      atomic_fetch_add_explicit(&c->host->st.adaptive_coalesced_batches, 1,
                                memory_order_relaxed);
      atomic_max_u64(&c->host->st.adaptive_max_batch, n);
   }
   if (last_no > atomic_load_explicit(&q->submitted_seq, memory_order_relaxed))
      atomic_store_explicit(&q->submitted_seq, last_no, memory_order_release);

   if (kh_no_gpu) {
      uint32_t flags[KH_COALESCE_MAX_COMMITS];
      double zeros[KH_COALESCE_MAX_COMMITS] = {0};
      for (uint32_t i = 0; i < n; i++) {
         flags[i] = q->coalesce.commits[i].flags;
         allocator_give(q->coalesce.commits[i].allocator);
      }
      q->coalesce.commit_count = 0;
      q->coalesce.cmd_count = 0;
      q->coalesce.stream_records = 0;
      if (!q->coalesce.encoding)
         q->coalesce.cb_cursor = 0;
      if (q->show_event) {
         kh_x_signal_event_cpu(q->show_event, last_no);
         q->show_signaled = last_no;
         if (last_no > q->show_cpu_signaled)
            q->show_cpu_signaled = last_no;
      }
      kh_commit_complete_batch(c, q->index, first_no, n, flags, zeros, zeros,
                               0, 0, 0);
      kh_mark_encoded(c, q, last_ring_end);
      return;
   }

   void *pool = kh_x_pool_push();
   for (uint32_t i = 0; i < n; i++) {
      struct kh_feedback *fi = &q->fb[(first_no + i) % KH_WINDOW];
      fi->ctx = c;
      fi->queue = q->index;
      fi->flags = q->coalesce.commits[i].flags;
      fi->batch_count = (i == 0) ? n : 0;
      fi->parts = q->coalesce.commits[i].parts;
      fi->allocator = q->coalesce.commits[i].allocator;
      fi->commit_no = first_no + i;
      fi->prefix_start = q->coalesce.commits[i].prefix_start;
      fi->prefix_end = q->coalesce.commits[i].prefix_end;
   }
   struct kh_feedback *f0 = &q->fb[first_no % KH_WINDOW];
   mtl_commit_options *opt = mtl_new_commit_options();
   mtl_commit_options_add_feedback_handler(opt, feedback, f0);
   mtl_command_queue_commit(q->mtl_queue, q->coalesce.cmds, cmd_count, opt);
   if (q->show_event) {
      mtl_signal_event(q->mtl_queue, q->show_event, last_no);
      q->show_signaled = last_no;
   }
   mtl_release(opt);
   kh_x_pool_drain(&pool);

   q->coalesce.commit_count = 0;
   q->coalesce.cmd_count = 0;
   q->coalesce.stream_records = 0;
   if (!q->coalesce.encoding)
      q->coalesce.cb_cursor = 0;
   if (last_no > atomic_load_explicit(&q->submitted_seq, memory_order_relaxed))
      atomic_store_explicit(&q->submitted_seq, last_no, memory_order_release);
   kh_mark_encoded(c, q, last_ring_end);
}

void
kh_encode_commit_coalesced(struct kh_queue *q, struct kh_work *w)
{
   struct kh_ctx *c = q->ctx;
   const uint32_t ahead = kh_ahead();
   uint64_t done = atomic_load_explicit((_Atomic uint64_t *)&q->done_upto,
                                        memory_order_acquire);
   if (w->commit_no - done > ahead) {
      /* Flush buffered commits before waiting on done_upto to avoid self-deadlock. */
      if (q->coalesce.commit_count > 0)
         kh_coalesce_flush(q, KH_FLUSH_AHEAD);
      done = atomic_load_explicit((_Atomic uint64_t *)&q->done_upto,
                                  memory_order_acquire);
      if (w->commit_no - done > ahead) {
         pthread_mutex_lock(&c->compl_lock);
         q->done_waiting = true;
         while (w->commit_no - (done = atomic_load_explicit(
                                   (_Atomic uint64_t *)&q->done_upto,
                                   memory_order_relaxed)) > ahead) {
            if (atomic_load(&c->refused) || q->stop) {
               q->done_waiting = false;
               pthread_mutex_unlock(&c->compl_lock);
               kh_commit_skipped(q, w);
               kh_mark_encoded(c, q, w->ring_end);
               return;
            }
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 20000000; /* 20 ms: wake for close/stop if commits stall */
            if (ts.tv_nsec >= 1000000000) {
               ts.tv_sec += 1;
               ts.tv_nsec -= 1000000000;
            }
            pthread_cond_timedwait(&q->done_cond, &c->compl_lock, &ts);
         }
         q->done_waiting = false;
         pthread_mutex_unlock(&c->compl_lock);
      }
   }
   if (atomic_load(&c->refused) || atomic_load(&q->stop)) {
      if (q->coalesce.commit_count > 0)
         kh_coalesce_skip_all(q);
      kh_commit_skipped(q, w);
      kh_mark_encoded(c, q, w->ring_end);
      return;
   }
   if (w->as_seq && !kh_as_turn(q, w->as_seq)) {
      if (q->coalesce.commit_count > 0)
         kh_coalesce_skip_all(q);
      kh_commit_skipped(q, w);
      kh_mark_encoded(c, q, w->ring_end);
      return;
   }

   if (q->multi)
      kh_multi_idle(q, w->commit_no);
   kh_as2_idle(q, w->commit_no);
   q->cur_alloc = allocator_take(q);
   if (!q->cur_alloc) {
      if (q->coalesce.commit_count > 0) {
         if (!atomic_load_explicit(&c->refused, memory_order_acquire))
            kh_coalesce_flush(q, KH_FLUSH_ERROR);
         else
            kh_coalesce_skip_all(q);
      }
      kh_refuse_text(c, KOSM_ERR_NO_MEMORY, w->ring_end, KOSM_OP_COMMIT, "",
                     "no command allocator");
      kh_commit_skipped(q, w);
      kh_mark_encoded(c, q, w->ring_end);
      return;
   }
   if (q->coalesce.commit_count == 0)
      q->coalesce.cb_cursor = 0;
   const uint32_t base = q->coalesce.cb_cursor;
   q->coalesce.cb_cursor = base + w->count;
   q->coalesce.encoding = true;

   const bool use_imp = kh_imp_cache_enabled();
   void *pool = kh_x_pool_push();
   uint32_t err = KOSM_ERR_NONE;
   uint64_t commit_records = 0;
   const uint64_t enc_t0 = kh_now_ns();
   struct kh_batch batch = {.allocator = q->cur_alloc->mtl, .as = w->flags & KOSM_COMMIT_AS};
   if (batch.as)
      as2_commit(q, true);
   struct kh_stream s;
   for (uint32_t i = 0; i < w->count && !err; i++) {
      const uint32_t slot = base + i;
      if (!q->cmdbuf[slot]) {
         q->cmdbuf[slot] = mtl_new_command_buffer(c->host->device);
         q->cmdbuf_imps[slot] = kh_imp_cmdbuf(q->cmdbuf[slot]);
      }
      if (!q->cmdbuf[slot]) {
         err = KOSM_ERR_NO_MEMORY;
         break;
      }
      memset(&s, 0, sizeof(s));
      s.c = c;
      s.q = q;
      s.cmd = q->cmdbuf[slot];
      s.use_imp = use_imp;
      const struct kh_cmdbuf_imps *cbi = use_imp ? q->cmdbuf_imps[slot] : NULL;
      if (__builtin_expect(cbi && cbi->begin, 1))
         cbi->begin(s.cmd, cbi->sel_begin, batch.allocator);
      else
         mtl_begin_command_buffer(s.cmd, batch.allocator);
      s.batch = &batch;
      s.commit_no = w->commit_no;
      batch.cmds[batch.count++] = s.cmd;
      err = encode_stream(&s, w->chunk[i]);
      if (err)
         end_encoder(&s);
      if (__builtin_expect(cbi && cbi->end, 1))
         cbi->end(s.cmd, cbi->sel_end);
      else
         mtl_end_command_buffer(s.cmd);
      commit_records += s.records;
      atomic_fetch_add(&c->host->st.stream_records, s.records);
   }
   if (batch.as) {
      as2_commit(q, false);
      kh_as_turn_over(c, w->as_seq);   /* whether it is submitted, waits or is refused now */
   }
   atomic_fetch_add_explicit(&c->encode_ns_total, kh_now_ns() - enc_t0,
                             memory_order_relaxed);
   q->coalesce.encoding = false;
   kh_x_pool_drain(&pool);

   if (err) {
      if (q->coalesce.commit_count > 0) {
         if (!atomic_load_explicit(&c->refused, memory_order_acquire))
            kh_coalesce_flush(q, KH_FLUSH_ERROR);
         else
            kh_coalesce_skip_all(q);
      } else {
         q->coalesce.cb_cursor = 0;
      }
      char what[200] = "";
      if (s.words) {
         memcpy(what, "stream record, ", 15);
         kh_describe(c, s.rec, s.words, what + 15, sizeof(what) - 15);
      }
      kh_refuse_text(c, err, w->ring_end, s.words ? kosm_hdr_op(s.rec[0]) : 0,
                     what, s.why);
      commit_drop(q, w);
      kh_mark_encoded(c, q, w->ring_end);
      return;
   }
   if (atomic_load_explicit(&c->refused, memory_order_acquire)) {
      if (q->coalesce.commit_count > 0)
         kh_coalesce_skip_all(q);
      else
         q->coalesce.cb_cursor = 0;
      commit_drop(q, w);
      kh_mark_encoded(c, q, w->ring_end);
      return;
   }

   for (uint32_t i = 0; i < batch.count; i++)
      q->coalesce.cmds[q->coalesce.cmd_count++] = batch.cmds[i];
   struct kh_coalesce_entry *e = &q->coalesce.commits[q->coalesce.commit_count++];
   e->commit_no = w->commit_no;
   e->ring_end = w->ring_end;
   e->flags = w->flags;
   e->allocator = q->cur_alloc;
   e->parts = q->parts;
   q->parts = NULL;
   e->prefix_start = batch.gpu_start;
   e->prefix_end = batch.gpu_end;
   q->coalesce.stream_records += commit_records;
}

void
kh_encode_commit(struct kh_queue *q, struct kh_work *w)
{
   struct kh_ctx *c = q->ctx;
   /* Not more than kh_ahead() commits in flight. This wait is the queue's
    * back pressure (the ring fills behind it) and keeps completions inside
    * KH_WINDOW; a frame's commits do not reach it. */
   const uint32_t ahead = kh_ahead();
   uint64_t done = atomic_load_explicit((_Atomic uint64_t *)&q->done_upto,
                                        memory_order_acquire);
   if (w->commit_no - done > ahead) {
      pthread_mutex_lock(&c->compl_lock);
      q->done_waiting = true;
      while (w->commit_no - (done = atomic_load_explicit(
                                (_Atomic uint64_t *)&q->done_upto,
                                memory_order_relaxed)) > ahead) {
         if (atomic_load(&c->refused) || q->stop) {
            q->done_waiting = false;
            pthread_mutex_unlock(&c->compl_lock);
            kh_commit_skipped(q, w);
            return;
         }
         struct timespec ts;
         clock_gettime(CLOCK_REALTIME, &ts);
         ts.tv_nsec += 20000000; /* 20 ms: wake for close/stop if commits stall */
         if (ts.tv_nsec >= 1000000000) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000;
         }
         pthread_cond_timedwait(&q->done_cond, &c->compl_lock, &ts);
      }
      q->done_waiting = false;
      pthread_mutex_unlock(&c->compl_lock);
   }
   if (atomic_load(&c->refused) || atomic_load(&q->stop)) {
      kh_commit_skipped(q, w);
      return;
   }
   if (w->as_seq && !kh_as_turn(q, w->as_seq)) {
      kh_commit_skipped(q, w);
      return;
   }
   if (w->flags & KH_COMMIT_BINDS) {
      /* Linux submits sparse updates and blits on the same Vulkan queue.
       * Record these mappings here, in encode order, not while the ring
       * reads ahead of earlier copies. A failed submission loses the context. */
      const bool tiles = w->flags & KOSM_COMMIT_TILES;
      for (uint32_t i = 0; !tiles && i < w->bind.page_count; ++i)
         atomic_store_explicit(&w->sparse_buffer->sparse_pages[w->bind.first_page + i],
                               w->bind.heap_page != KOSM_SPARSE_UNMAP, memory_order_relaxed);
      if (kh_no_gpu) {
         if (w->commit_no > atomic_load_explicit(&q->submitted_seq, memory_order_relaxed))
            atomic_store_explicit(&q->submitted_seq, w->commit_no, memory_order_release);
         if (q->show_event) {
            kh_x_signal_event_cpu(q->show_event, w->commit_no);
            q->show_signaled = w->commit_no;
            if (w->commit_no > q->show_cpu_signaled)
               q->show_cpu_signaled = w->commit_no;
         }
         kh_commit_done(c, q->index, w->commit_no, w->flags, 0, 0, 0);
      } else if (!(tiles ? kh_x_tiles_commit(q, w) : kh_x_sparse_bind(q, w))) {
         kh_refuse_text(c, KOSM_ERR_NO_MEMORY, w->ring_end, KOSM_OP_COMMIT, "",
                        "mapping submission");
         kh_commit_skipped(q, w);
      } else {
         if (w->commit_no > atomic_load_explicit(&q->submitted_seq, memory_order_relaxed))
            atomic_store_explicit(&q->submitted_seq, w->commit_no, memory_order_release);
      }
      return;
   }
   if (q->multi)
      kh_multi_idle(q, w->commit_no);
   kh_as2_idle(q, w->commit_no);
   q->cur_alloc = allocator_take(q);
   if (!q->cur_alloc) {
      kh_refuse_text(c, KOSM_ERR_NO_MEMORY, w->ring_end, KOSM_OP_COMMIT, "",
                     "no command allocator");
      kh_commit_skipped(q, w);
      return;
   }
   const bool use_imp = kh_imp_cache_enabled();
   void *pool = kh_x_pool_push();
   uint32_t err = KOSM_ERR_NONE;
   const uint64_t enc_t0 = kh_now_ns();
   struct kh_batch batch = {.allocator = q->cur_alloc->mtl, .as = w->flags & KOSM_COMMIT_AS};
   if (batch.as)
      as2_commit(q, true);
   struct kh_stream s;
   for (uint32_t i = 0; i < w->count && !err; i++) {
      if (!q->cmdbuf[i]) {
         q->cmdbuf[i] = mtl_new_command_buffer(c->host->device);
         q->cmdbuf_imps[i] = kh_imp_cmdbuf(q->cmdbuf[i]);
      }
      memset(&s, 0, sizeof(s));
      s.c = c;
      s.q = q;
      s.cmd = q->cmdbuf[i];
      s.use_imp = use_imp;
      const struct kh_cmdbuf_imps *cbi = use_imp ? q->cmdbuf_imps[i] : NULL;
      if (__builtin_expect(cbi && cbi->begin, 1))
         cbi->begin(s.cmd, cbi->sel_begin, batch.allocator);
      else
         mtl_begin_command_buffer(s.cmd, batch.allocator);
      s.batch = &batch;
      s.commit_no = w->commit_no;
      batch.cmds[batch.count++] = s.cmd;
      err = encode_stream(&s, w->chunk[i]);
      if (err)
         end_encoder(&s);
      if (__builtin_expect(cbi && cbi->end, 1))
         cbi->end(s.cmd, cbi->sel_end);
      else
         mtl_end_command_buffer(s.cmd);
      atomic_fetch_add(&c->host->st.stream_records, s.records);
   }
   if (batch.as) {
      as2_commit(q, false);
      kh_as_turn_over(c, w->as_seq);   /* whether it is submitted, waits or is refused now */
   }
   atomic_fetch_add_explicit(&c->encode_ns_total, kh_now_ns() - enc_t0,
                             memory_order_relaxed);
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
   if (atomic_load_explicit(&c->refused, memory_order_acquire)) {
      kh_x_pool_drain(&pool);
      kh_commit_skipped(q, w);
      return;
   }
   if (kh_no_gpu) {
      /* the fuzz harness: encoded, never run (fuzz/kosm_host_fuzz.c) */
      if (w->commit_no > atomic_load_explicit(&q->submitted_seq, memory_order_relaxed))
         atomic_store_explicit(&q->submitted_seq, w->commit_no, memory_order_release);
      if (q->show_event) {
         kh_x_signal_event_cpu(q->show_event, w->commit_no);
         q->show_signaled = w->commit_no;
         if (w->commit_no > q->show_cpu_signaled)
            q->show_cpu_signaled = w->commit_no;
      }
      kh_x_pool_drain(&pool);
      allocator_give(q->cur_alloc);
      kh_commit_done(c, q->index, w->commit_no, w->flags, 0, 0, 0);
      return;
   }
   if (w->commit_no > atomic_load_explicit(&q->submitted_seq, memory_order_relaxed))
      atomic_store_explicit(&q->submitted_seq, w->commit_no, memory_order_release);
   struct kh_feedback *f = &q->fb[w->commit_no % KH_WINDOW];
   f->ctx = c;
   f->queue = q->index;
   f->flags = w->flags;
   f->batch_count = 1u;
   f->allocator = q->cur_alloc;
   f->commit_no = w->commit_no;
   f->prefix_start = batch.gpu_start;
   f->prefix_end = batch.gpu_end;
   mtl_commit_options *opt = mtl_new_commit_options();
   mtl_commit_options_add_feedback_handler(opt, feedback, f);
   mtl_command_queue_commit(q->mtl_queue, batch.cmds, batch.count, opt);
   if (q->show_event) {
      mtl_signal_event(q->mtl_queue, q->show_event, w->commit_no);
      q->show_signaled = w->commit_no;
   }
   mtl_release(opt);
   kh_x_pool_drain(&pool);
}

void
kh_ctx_release_all(struct kh_ctx *c)
{
   kh_vk_ctx_destroy(c);
   as2_taken_end(c);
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
      as2_grave_release(c, g->as2, true);
      if (g->obj_refs > 1)
         g->obj->holds -= g->obj_refs - 1;
      kh_obj_release(g->obj);
      kh_region_release(c, g->region);
      free(g);
   }
   as2_ctx_end(c);
   for (uint32_t i = 0; i < c->queues; i++) {
      if (c->q[i].rp_desc) {
         mtl_release(c->q[i].rp_desc);
         c->q[i].rp_desc = NULL;
      }
      mtl_release(c->q[i].empty_cb);
      mtl_release(c->q[i].empty_alloc[0]);
      mtl_release(c->q[i].empty_alloc[1]);
      mtl_release(c->q[i].empty_opts[0]);
      mtl_release(c->q[i].empty_opts[1]);
      c->q[i].empty_cb = c->q[i].empty_alloc[0] = c->q[i].empty_alloc[1] = NULL;
      c->q[i].empty_opts[0] = c->q[i].empty_opts[1] = NULL;
   }
   free(c->bufs);
   c->bufs = NULL;
   c->buf_count = c->buf_cap = 0;
}

#include "kosm_host_vk.c"
