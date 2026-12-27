/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: the kernel calls (kosm_drm.h), and the loopback that
 * stands in for kernel and helper (KOSM_LOOPBACK=DIR, kosm_guest_kernel.h).
 */
#include "kosm_guest_kernel.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "drm-uapi/drm.h"
#include "kosm_drm.h"

#define LOAD_ACQ(p)      __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define STORE_REL(p, v)  __atomic_store_n((p), (v), __ATOMIC_RELEASE)

static int
kosm_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret == -1 ? -errno : 0;
}

static uint64_t
now_ns(void)
{
   struct timespec t;
   clock_gettime(CLOCK_MONOTONIC, &t);
   return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void
nap_ns(long ns)
{
   struct timespec t = {0, ns};
   nanosleep(&t, NULL);
}

/* Takes the layout from header line 0, as the kernel wrote it (1.2). */
static int
take_layout(struct kosm_kernel *k)
{
   const struct kosm_ctx_header *h = k->header;
   if (h->magic != KOSM_MAGIC || (h->version >> 16) != KOSM_VERSION_MAJOR)
      return -EPROTO;
   const uint64_t size = k->block_size;
   if (h->queues == 0 || h->queues > KOSM_MAX_QUEUES ||
       (h->ring_size & (h->ring_size - 1)) || h->ring_size < 4096 ||
       (h->compl_count & (h->compl_count - 1)) ||
       (uint64_t)h->ring_offset + h->ring_size > size ||
       (uint64_t)h->compl_offset + (uint64_t)h->compl_count * 32 > size ||
       (uint64_t)h->values_offset + (uint64_t)h->values_count * 16 > size ||
       (uint64_t)h->events_offset + (uint64_t)h->events_count * 8 > size ||
       (uint64_t)h->regions_offset + (uint64_t)h->regions_count * 32 > size)
      return -EPROTO;
   k->version = h->version;
   k->ctx_index = h->ctx_index;
   k->queues = h->queues;
   k->ring_size = h->ring_size;
   k->compl_count = h->compl_count;
   k->values_count = h->values_count;
   k->events_count = h->events_count;
   k->regions_count = h->regions_count;
   k->ring = k->block + h->ring_offset;
   k->compl = (struct kosm_completion *)(k->block + h->compl_offset);
   k->values = (struct kosm_value_slot *)(k->block + h->values_offset);
   k->events = (uint64_t *)(k->block + h->events_offset);
   k->regions = (struct kosm_region_slot *)(k->block + h->regions_offset);
   return 0;
}

/* ------------------------------------------------------------------------
 * The loopback: kernel and helper in this process
 * ------------------------------------------------------------------------ */

#define LB_REGIONS  4096u
#define LB_RING     (64u * 1024u)
#define LB_COMPL    1024u
#define LB_EVENTS   4096u
#define LB_KRING    (64u * 1024u)

struct lb_region {
   uint8_t *cpu;
   uint64_t size;
   uint32_t serial, flags;
   bool live;
};

struct kosm_loopback {
   char dir[512];
   FILE *ring_bin, *kring_bin, *text, *commits;
   pthread_t thread;
   bool thread_on;
   volatile int stop;
   pthread_mutex_t lock;
   pthread_cond_t bell;
   /* the kernel ring: bytes, kernel-written under lock, helper-read */
   uint8_t kring[LB_KRING];
   uint64_t khead, ktail;
   uint32_t next_region, region_serial, free_seq;
   struct lb_region regions[LB_REGIONS];
   struct kosm_device_page *page;
   struct kosm_kernel *k;
   uint64_t gpa_next;
   /* the helper's side */
   uint8_t *kinds;          /* object kind by id, 0 none */
   uint64_t tail;           /* ring bytes read */
   uint64_t completed[KOSM_MAX_QUEUES];
   uint64_t compl_head, values_seq, events_seq;
   uint32_t streams;
   bool refused;
   /* counts since the last COMMIT, for commits.tsv */
   uint64_t ring_records, ring_bytes, creates, destroys;
   uint64_t doorbells, sleeps;
   uint64_t total_ring_records, total_ring_bytes, total_stream_bytes,
      total_stream_records, total_commits;
};

enum lb_kind {
   LB_TEXTURE = 1, /* textures and views */
   LB_SAMPLER,
   LB_LIBRARY,
   LB_FUNCTION,
   LB_RENDER_PIPELINE,
   LB_COMPUTE_PIPELINE,
   LB_DEPTH_STENCIL,
   LB_TABLE,
   LB_FENCE,
   LB_EVENT,
   LB_SHARED_EVENT,
};

static const char *
op_name(uint32_t op)
{
   switch (op) {
#define N(x) case KOSM_OP_##x: return #x
   N(PAD); N(CREATE_TEXTURE); N(CREATE_VIEW); N(CREATE_SAMPLER);
   N(CREATE_LIBRARY); N(CREATE_FUNCTION); N(CREATE_RENDER_PIPELINE);
   N(CREATE_COMPUTE_PIPELINE); N(CREATE_DEPTH_STENCIL);
   N(CREATE_ARGUMENT_TABLE); N(CREATE_SYNC); N(DESTROY); N(COMMIT);
   N(QUEUE_SIGNAL); N(QUEUE_WAIT); N(EVENT_SET); N(QUEUE_WAIT_GATE);
   N(K_CTX_OPEN); N(K_CTX_CLOSE); N(K_REGION_NEW); N(K_REGION_FREE);
   N(S_BEGIN); N(S_END); N(S_JUMP); N(S_RENDER_BEGIN); N(S_COMPUTE_BEGIN);
   N(S_END_ENCODER); N(S_BARRIER); N(S_ADDR); N(S_ADDR_DELTA);
   N(S_RENDER_TABLE); N(S_COMPUTE_TABLE); N(S_RENDER_PIPELINE);
   N(S_DEPTH_STENCIL); N(S_RASTER); N(S_STENCIL_REF); N(S_DEPTH_BIAS);
   N(S_VIEWPORTS); N(S_SCISSORS); N(S_AMPLIFICATION); N(S_STORE_ACTION);
   N(S_DRAW); N(S_DRAW_SHORT); N(S_DRAW_INDEXED); N(S_DRAW_INDEXED_SHORT);
   N(S_INDEX_BASE); N(S_COMPUTE_PIPELINE); N(S_DISPATCH); N(S_COPY_BUFFER);
   N(S_COPY_BUFFER_TEXTURE); N(S_COPY_TEXTURE_BUFFER);
   N(QUERY_AS_SIZES); N(CREATE_AS); N(S_BUILD_AS); N(S_BIND_AS);
   N(QUERY_AS_SIZES2); N(CREATE_AS2); N(S_BUILD_AS2); N(S_COPY_AS);
   N(S_WRITE_AS_SIZE);
#undef N
   default: return "?";
   }
}

static bool
lb_refuse(struct kosm_loopback *lb, uint32_t err, uint64_t pos, uint32_t op,
          const char *why)
{
   struct kosm_ctx_header *h = lb->k->header;
   h->error = err;
   h->error_pos = pos;
   h->error_op = op;
   STORE_REL(&h->state, KOSM_STATE_REFUSED);
   lb->refused = true;
   fprintf(stderr, "kosm loopback: refused at %llu, op 0x%02x %s: %s\n",
           (unsigned long long)pos, op, op_name(op), why);
   if (lb->text)
      fprintf(lb->text, "REFUSED pos=%llu op=0x%02x %s: %s\n",
              (unsigned long long)pos, op, op_name(op), why);
   return false;
}

#define CHECK(cond, err, why)                                                  \
   do {                                                                        \
      if (!(cond))                                                             \
         return lb_refuse(lb, err, pos, op, why);                              \
   } while (0)

static bool
all_zero(const void *p, size_t n)
{
   const uint8_t *b = p;
   for (size_t i = 0; i < n; i++)
      if (b[i])
         return false;
   return true;
}

/* A region and a range of it, as the helper checks a kosm_ref. */
static uint8_t *
lb_ref(struct kosm_loopback *lb, struct kosm_ref ref, uint64_t size,
       uint32_t need_flags)
{
   if (ref.region == 0 || ref.region >= LB_REGIONS)
      return NULL;
   struct lb_region *r = &lb->regions[ref.region];
   if (!r->live || (uint64_t)ref.offset + size > r->size ||
       (r->flags & need_flags) != need_flags)
      return NULL;
   return r->cpu + ref.offset;
}

static bool
lb_kind_is(struct kosm_loopback *lb, uint32_t id, uint8_t kind)
{
   return id && id <= KOSM_ID_MAX && lb->kinds[id] == kind;
}

static void
lb_bump_values(struct kosm_loopback *lb)
{
   lb->values_seq++;
   STORE_REL(&lb->k->header->values_seq, lb->values_seq);
}

static void
lb_value(struct kosm_loopback *lb, uint32_t id, uint32_t serial)
{
   struct kosm_value_slot *slot = &lb->k->values[id];
   slot->value = 0x5ee0000000000000ull | ((uint64_t)serial << 20) | id;
   slot->status = 0;
   STORE_REL(&slot->serial, serial);
   lb_bump_values(lb);
}

/* --- kernel ring --------------------------------------------------------- */

static void
lb_kring_put(struct kosm_loopback *lb, const void *rec, uint32_t bytes)
{
   /* under lb->lock */
   uint32_t at = (uint32_t)(lb->khead & (LB_KRING - 1));
   if (at + bytes > LB_KRING) {
      uint32_t pad = KOSM_HDR(KOSM_OP_PAD, 0, 0);
      memcpy(lb->kring + at, &pad, 4);
      lb->khead += LB_KRING - at;
      at = 0;
   }
   memcpy(lb->kring + at, rec, bytes);
   STORE_REL(&lb->khead, lb->khead + bytes);
}

static void
lb_kring_drain(struct kosm_loopback *lb)
{
   pthread_mutex_lock(&lb->lock);
   uint64_t head = lb->khead;
   while (lb->ktail < head) {
      uint32_t at = (uint32_t)(lb->ktail & (LB_KRING - 1));
      uint32_t h;
      memcpy(&h, lb->kring + at, 4);
      if (kosm_hdr_op(h) == KOSM_OP_PAD && kosm_hdr_words(h) == 0) {
         lb->ktail += LB_KRING - at;
         continue;
      }
      uint32_t bytes = kosm_hdr_words(h) * 4;
      uint8_t rec[128];
      memcpy(rec, lb->kring + at, bytes);
      fwrite(rec, 1, bytes, lb->kring_bin);
      switch (kosm_hdr_op(h)) {
      case KOSM_OP_K_REGION_NEW: {
         const struct kosm_k_region_new *r = (const void *)rec;
         struct kosm_region_slot *slot = &lb->k->regions[r->region];
         slot->gpu_base = 0x0000001000000000ull + kosm_u64_get(r->where);
         slot->size = r->size;
         slot->status = 0;
         STORE_REL(&slot->serial, r->serial);
         lb_bump_values(lb);
         fprintf(lb->text, "K_REGION_NEW region=%u serial=%u size=%u flags=%u\n",
                 r->region, r->serial, r->size, r->flags);
         break;
      }
      case KOSM_OP_K_REGION_FREE: {
         const struct kosm_k_region_free *r = (const void *)rec;
         fprintf(lb->text, "K_REGION_FREE region=%u serial=%u free_seq=%u\n",
                 r->region, r->serial, r->free_seq);
         break;
      }
      case KOSM_OP_K_CTX_OPEN: {
         const struct kosm_k_ctx_open *o = (const void *)rec;
         fprintf(lb->text,
                 "K_CTX_OPEN ctx=%u version=0x%x size=%u queues=%u ring=%u+%u "
                 "compl=%u+%u values=%u+%u events=%u+%u regions=%u+%u\n",
                 kosm_hdr_arg(h), o->version, o->size, o->queues, o->ring_offset,
                 o->ring_size, o->compl_offset, o->compl_count,
                 o->values_offset, o->values_count, o->events_offset,
                 o->events_count, o->regions_offset, o->regions_count);
         break;
      }
      case KOSM_OP_K_CTX_CLOSE:
         fprintf(lb->text, "K_CTX_CLOSE\n");
         break;
      default:
         fprintf(lb->text, "K_? 0x%x\n", h);
         break;
      }
      lb->ktail += bytes;
   }
   pthread_mutex_unlock(&lb->lock);
}

/* --- streams ------------------------------------------------------------- */

struct lb_stream_state {
   bool render, compute;
   bool table;
   uint32_t records, bytes, draws;
};

static bool
lb_stream_record(struct kosm_loopback *lb, const uint32_t *r, uint32_t words,
                 struct lb_stream_state *st, uint64_t pos)
{
   const uint32_t h = r[0], op = kosm_hdr_op(h), arg = kosm_hdr_arg(h);
   const uint32_t bytes = words * 4;
#define SIZE(n) CHECK(bytes == (n), KOSM_ERR_OP, "length")
#define ARG0() CHECK(arg == 0, KOSM_ERR_OP, "arg bits not zero")
   switch (op) {
   case KOSM_OP_S_END_ENCODER:
      SIZE(4); ARG0();
      CHECK(st->render || st->compute, KOSM_ERR_OP, "no encoder to end");
      st->render = st->compute = false;
      break;
   case KOSM_OP_S_RENDER_BEGIN: {
      CHECK(!st->render && !st->compute, KOSM_ERR_OP, "encoder open");
      CHECK(bytes >= sizeof(struct kosm_s_render_begin), KOSM_ERR_OP, "length");
      const struct kosm_s_render_begin *b = (const void *)r;
      unsigned colors = __builtin_popcount(arg & 0xff);
      unsigned atts = colors + !!(arg & 0x100) + !!(arg & 0x200);
      unsigned npos = (arg >> 11) & 0x1f;
      CHECK(b->pad == 0, KOSM_ERR_OP, "pad");
      uint32_t need = sizeof(*b) + atts * sizeof(struct kosm_attachment);
      CHECK(bytes >= need, KOSM_ERR_OP, "length (attachments)");
      const struct kosm_attachment *a =
         (const void *)((const uint8_t *)r + sizeof(*b));
      for (unsigned i = 0; i < atts; i++) {
         CHECK(lb_kind_is(lb, a[i].texture, LB_TEXTURE), KOSM_ERR_ID,
               "attachment texture");
         CHECK(!a[i].resolve_texture ||
                  lb_kind_is(lb, a[i].resolve_texture, LB_TEXTURE),
               KOSM_ERR_ID, "resolve texture");
         CHECK(!(a[i].actions & 0x80), KOSM_ERR_OP, "undefined action bit");
         if (a[i].actions & KOSM_ATT_CLEAR)
            need += i < colors ? 16 : 4;
      }
      need += npos * 8;
      SIZE(need);
      if (!(arg & 0x400))
         CHECK(b->visibility.region == 0 && b->visibility.offset == 0,
               KOSM_ERR_OP, "visibility not zero");
      st->render = true;
      break;
   }
   case KOSM_OP_S_COMPUTE_BEGIN:
      SIZE(4); ARG0();
      CHECK(!st->render && !st->compute, KOSM_ERR_OP, "encoder open");
      st->compute = true;
      break;
   case KOSM_OP_S_BARRIER:
      SIZE(12);
      CHECK(arg <= 2, KOSM_ERR_OP, "barrier kind");
      CHECK(st->render || st->compute, KOSM_ERR_OP, "barrier outside encoder");
      break;
   case KOSM_OP_S_ADDR:
      SIZE(16);
      CHECK(arg < 31, KOSM_ERR_RANGE, "binding");
      CHECK(lb_kind_is(lb, r[1], LB_TABLE), KOSM_ERR_ID, "table");
      st->table = true;
      break;
   case KOSM_OP_S_ADDR_DELTA:
      SIZE(4);
      CHECK(st->table, KOSM_ERR_OP, "no current table");
      break;
   case KOSM_OP_S_RENDER_TABLE:
      SIZE(8);
      CHECK(st->render, KOSM_ERR_OP, "not in a render encoder");
      CHECK(arg && arg <= 0x1f, KOSM_ERR_RANGE, "stages");
      CHECK(lb_kind_is(lb, r[1], LB_TABLE), KOSM_ERR_ID, "table");
      break;
   case KOSM_OP_S_COMPUTE_TABLE:
      SIZE(8); ARG0();
      CHECK(st->compute, KOSM_ERR_OP, "not in a compute encoder");
      CHECK(lb_kind_is(lb, r[1], LB_TABLE), KOSM_ERR_ID, "table");
      break;
   case KOSM_OP_S_RENDER_PIPELINE:
   case KOSM_OP_S_DEPTH_STENCIL:
   case KOSM_OP_S_COMPUTE_PIPELINE: {
      uint32_t id = arg;
      if (bytes == 8) {
         ARG0();
         id = r[1];
         CHECK(id >= 0x10000, KOSM_ERR_OP, "long form of a short id");
      } else {
         SIZE(4);
      }
      uint8_t kind = op == KOSM_OP_S_RENDER_PIPELINE ? LB_RENDER_PIPELINE
                     : op == KOSM_OP_S_DEPTH_STENCIL ? LB_DEPTH_STENCIL
                                                    : LB_COMPUTE_PIPELINE;
      CHECK(lb_kind_is(lb, id, kind), KOSM_ERR_ID, "object");
      CHECK(op == KOSM_OP_S_COMPUTE_PIPELINE ? st->compute : st->render,
            KOSM_ERR_OP, "wrong encoder");
      break;
   }
   case KOSM_OP_S_RASTER:
      SIZE(4);
      CHECK(arg <= 0xf && (arg & 3) != 3, KOSM_ERR_RANGE, "raster");
      CHECK(st->render, KOSM_ERR_OP, "not in a render encoder");
      break;
   case KOSM_OP_S_STENCIL_REF:
      if (bytes == 12)
         ARG0();
      else
         SIZE(4);
      break;
   case KOSM_OP_S_DEPTH_BIAS:
      SIZE(16); ARG0();
      break;
   case KOSM_OP_S_VIEWPORTS:
      CHECK(arg >= 1 && arg <= 16, KOSM_ERR_RANGE, "count");
      SIZE(4 + 24 * arg);
      break;
   case KOSM_OP_S_SCISSORS:
      CHECK(arg >= 1 && arg <= 16, KOSM_ERR_RANGE, "count");
      SIZE(4 + 16 * arg);
      break;
   case KOSM_OP_S_AMPLIFICATION:
      CHECK(arg <= 8, KOSM_ERR_RANGE, "count");
      SIZE(4 + 4 * arg);
      break;
   case KOSM_OP_S_STORE_ACTION:
      SIZE(4);
      CHECK(arg <= 0xff && (arg & 3) != 3 && (arg >> 5) <= 5, KOSM_ERR_RANGE,
            "store action");
      break;
   case KOSM_OP_S_DRAW:
   case KOSM_OP_S_DRAW_SHORT:
      SIZE(op == KOSM_OP_S_DRAW ? 20 : 12);
      CHECK(arg <= 4, KOSM_ERR_RANGE, "primitive");
      CHECK(st->render, KOSM_ERR_OP, "draw outside a render encoder");
      st->draws++;
      break;
   case KOSM_OP_S_DRAW_INDEXED:
   case KOSM_OP_S_DRAW_INDEXED_SHORT:
      SIZE(op == KOSM_OP_S_DRAW_INDEXED ? 36 : 16);
      CHECK((arg & 7) <= 4 && arg <= 0x3f, KOSM_ERR_RANGE, "primitive");
      if (op == KOSM_OP_S_DRAW_INDEXED)
         CHECK((arg >> 4) == 0, KOSM_ERR_OP, "slot bits in a long draw");
      CHECK(st->render, KOSM_ERR_OP, "draw outside a render encoder");
      st->draws++;
      break;
   case KOSM_OP_S_INDEX_BASE:
      SIZE(20);
      CHECK(arg <= 3, KOSM_ERR_RANGE, "slot");
      break;
   case KOSM_OP_S_DISPATCH: {
      SIZE(24); ARG0();
      const struct kosm_s_dispatch *d = (const void *)r;
      CHECK(d->pad == 0, KOSM_ERR_OP, "pad");
      CHECK(st->compute, KOSM_ERR_OP, "dispatch outside a compute encoder");
      break;
   }
   case KOSM_OP_S_COPY_BUFFER: {
      SIZE(24); ARG0();
      const struct kosm_s_copy_buffer *c = (const void *)r;
      CHECK(lb_ref(lb, c->src, c->size, 0) && lb_ref(lb, c->dst, c->size, 0),
            KOSM_ERR_REGION, "copy range");
      CHECK(st->compute, KOSM_ERR_OP, "copy outside a compute encoder");
      break;
   }
   case KOSM_OP_S_MULTI_PREPARE: {
      SIZE(sizeof(struct kosm_s_multi_prepare));
      CHECK(st->compute, KOSM_ERR_OP, "multi prepare outside a compute encoder");
      CHECK(arg < KOSM_MULTI_SLOTS, KOSM_ERR_RANGE, "multi draw slot");
      const struct kosm_s_multi_prepare *m = (const void *)r;
      const bool indexed = m->flags & KOSM_MULTI_INDEXED;
      const uint64_t count = kosm_u64_get(m->count);
      const uint64_t index = kosm_u64_get(m->index_address);
      const uint64_t index_bytes = kosm_u64_get(m->index_length);
      const uint32_t size = indexed ? 20u : 16u;
      CHECK(!m->pad && !(m->flags & ~(KOSM_MULTI_INDEXED | 0xfu)) &&
               (!indexed ? (!(m->flags & 8u) && !index && !index_bytes) : true) &&
               !(!count && m->first),
            KOSM_ERR_OP, "multi prepare flags");
      CHECK((m->flags & 7u) <= 4u && m->max_count &&
               m->max_count <= KOSM_MULTI_COUNT_MOST && !(m->stride & 3u) &&
               m->stride >= size && m->stride <= KOSM_MULTI_STRIDE_MOST &&
               !(index & ((m->flags & 8u) ? 3u : 1u)) &&
               index_bytes <= UINT32_MAX * 4ull,
            KOSM_ERR_RANGE, "multi prepare range");
      break;
   }
   case KOSM_OP_S_MULTI_DRAW:
      SIZE(4);
      CHECK(st->render, KOSM_ERR_STREAM, "multi draw outside a render encoder");
      CHECK(arg < KOSM_MULTI_SLOTS, KOSM_ERR_RANGE, "multi draw slot");
      break;
   case KOSM_OP_S_COPY_BUFFER_TEXTURE:
   case KOSM_OP_S_COPY_TEXTURE_BUFFER: {
      SIZE(52);
      CHECK(arg <= 3, KOSM_ERR_RANGE, "blit options");
      const struct kosm_s_copy_buffer_texture *c = (const void *)r;
      CHECK(lb_ref(lb, c->buffer, 1, 0), KOSM_ERR_REGION, "buffer");
      CHECK(lb_kind_is(lb, c->texture, LB_TEXTURE), KOSM_ERR_ID, "texture");
      CHECK(st->compute, KOSM_ERR_OP, "copy outside a compute encoder");
      break;
   }
   default:
      return lb_refuse(lb, KOSM_ERR_OP, pos, op, "unknown stream op");
   }
#undef SIZE
#undef ARG0
   return true;
}

/* Walks one command buffer's stream from its first chunk, checks it and
 * writes its bytes to stream-N.bin. */
static bool
lb_stream(struct kosm_loopback *lb, struct kosm_ref first, uint64_t pos,
          struct lb_stream_state *st)
{
   uint32_t op = KOSM_OP_COMMIT;
   char name[600];
   snprintf(name, sizeof(name), "%s/stream-%06u.bin", lb->dir, lb->streams++);
   FILE *out = fopen(name, "wb");
   struct kosm_ref at = first;
   unsigned chunks = 1;
   bool begun = false;
   for (;;) {
      const uint32_t *p = (const uint32_t *)lb_ref(lb, at, 4, KOSM_REGION_STREAMS);
      if (!p) {
         if (out)
            fclose(out);
         return lb_refuse(lb, KOSM_ERR_STREAM, pos, op, "stream place");
      }
      uint32_t h = p[0], words = kosm_hdr_words(h);
      op = kosm_hdr_op(h);
      uint32_t rec[256];
      if (words == 0 || !lb_ref(lb, at, words * 4, KOSM_REGION_STREAMS)) {
         if (out)
            fclose(out);
         return lb_refuse(lb, KOSM_ERR_STREAM, pos, op, "record length");
      }
      memcpy(rec, p, words * 4); /* the helper's own copy */
      if (out)
         fwrite(rec, 4, words, out);
      st->records++;
      st->bytes += words * 4;
      if (!begun) {
         if (op != KOSM_OP_S_BEGIN || words != 2 || kosm_hdr_arg(h) != 0 ||
             rec[1] != 0) {
            if (out)
               fclose(out);
            return lb_refuse(lb, KOSM_ERR_STREAM, pos, op,
                             "no S_BEGIN of dialect 0 first");
         }
         begun = true;
         at.offset += 8;
         continue;
      }
      if (op == KOSM_OP_S_END) {
         if (out)
            fclose(out);
         if (words != 1 || kosm_hdr_arg(h))
            return lb_refuse(lb, KOSM_ERR_OP, pos, op, "S_END");
         if (st->render || st->compute)
            return lb_refuse(lb, KOSM_ERR_STREAM, pos, op, "encoder left open");
         return true;
      }
      if (op == KOSM_OP_S_JUMP) {
         const struct kosm_s_jump *j = (const void *)rec;
         if (words != 3 || kosm_hdr_arg(h) || ++chunks > KOSM_MAX_STREAM_CHUNKS) {
            if (out)
               fclose(out);
            return lb_refuse(lb, KOSM_ERR_STREAM, pos, op, "jump");
         }
         at = j->next;
         continue;
      }
      if (!lb_stream_record(lb, rec, words, st, pos)) {
         if (out)
            fclose(out);
         return false;
      }
      at.offset += words * 4;
   }
}

/* --- context ring -------------------------------------------------------- */

static double
thread_cpu_ms(void)
{
   struct timespec t;
   clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
   return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static bool
lb_create(struct kosm_loopback *lb, uint32_t id, uint8_t kind, bool value,
          uint64_t pos, uint32_t op)
{
   CHECK(id && id <= KOSM_ID_MAX, KOSM_ERR_ID, "id range");
   CHECK(!value || id < lb->k->values_count, KOSM_ERR_ID, "value id range");
   CHECK(lb->kinds[id] == 0, KOSM_ERR_ID, "id in use");
   lb->kinds[id] = kind;
   lb->creates++;
   return true;
}

static bool
lb_ring_record(struct kosm_loopback *lb, const uint32_t *r, uint32_t words,
               uint64_t pos)
{
   struct kosm_kernel *k = lb->k;
   const uint32_t h = r[0], op = kosm_hdr_op(h), arg = kosm_hdr_arg(h);
   const uint32_t bytes = words * 4;
#define SIZE(type) CHECK(bytes == sizeof(type), KOSM_ERR_OP, "length")
#define ARG0() CHECK(arg == 0, KOSM_ERR_OP, "arg bits not zero")
   switch (op) {
   case KOSM_OP_CREATE_TEXTURE: {
      SIZE(struct kosm_create_texture); ARG0();
      const struct kosm_create_texture *c = (const void *)r;
      CHECK(c->pad == 0 && !(c->flags & ~3u), KOSM_ERR_OP, "pad or flags");
      if (c->memory.region != KOSM_REGION_PRIVATE)
         CHECK(lb_ref(lb, c->memory, 1, 0), KOSM_ERR_REGION, "memory");
      else
         CHECK(c->memory.offset == 0 && !(c->flags & KOSM_TEXTURE_LINEAR),
               KOSM_ERR_RANGE, "private texture");
      CHECK(c->width && c->height && c->depth && c->layers && c->levels &&
               c->samples && c->type <= 9,
            KOSM_ERR_RANGE, "size");
      if (!lb_create(lb, c->id, LB_TEXTURE, true, pos, op))
         return false;
      lb_value(lb, c->id, c->serial);
      break;
   }
   case KOSM_OP_CREATE_VIEW: {
      SIZE(struct kosm_create_view); ARG0();
      const struct kosm_create_view *c = (const void *)r;
      CHECK(c->pad == 0 && !(c->flags & ~1u), KOSM_ERR_OP, "pad or flags");
      CHECK(lb_kind_is(lb, c->texture, LB_TEXTURE), KOSM_ERR_ID, "parent");
      if (!lb_create(lb, c->id, LB_TEXTURE, true, pos, op))
         return false;
      lb_value(lb, c->id, c->serial);
      break;
   }
   case KOSM_OP_CREATE_SAMPLER: {
      SIZE(struct kosm_create_sampler); ARG0();
      const struct kosm_create_sampler *c = (const void *)r;
      CHECK(c->pad == 0, KOSM_ERR_OP, "pad");
      if (!lb_create(lb, c->id, LB_SAMPLER, true, pos, op))
         return false;
      lb_value(lb, c->id, c->serial);
      break;
   }
   case KOSM_OP_CREATE_LIBRARY: {
      SIZE(struct kosm_create_library);
      CHECK(arg <= KOSM_LIBRARY_MSL, KOSM_ERR_OP, "library kind");
      const struct kosm_create_library *c = (const void *)r;
      CHECK(c->pad == 0, KOSM_ERR_OP, "pad");
      CHECK(c->size && lb_ref(lb, c->blob, c->size, 0), KOSM_ERR_REGION, "blob");
      if (!lb_create(lb, c->id, LB_LIBRARY, false, pos, op))
         return false;
      /* the library's bytes too, for a replay */
      char name[600];
      snprintf(name, sizeof(name), "%s/library-%u.%s", lb->dir, c->id,
               arg == KOSM_LIBRARY_MSL ? "metal" : "metallib");
      FILE *f = fopen(name, "wb");
      if (f) {
         fwrite(lb_ref(lb, c->blob, c->size, 0), 1, c->size, f);
         fclose(f);
      }
      break;
   }
   case KOSM_OP_CREATE_FUNCTION: {
      ARG0();
      const struct kosm_create_function *c = (const void *)r;
      CHECK(bytes >= sizeof(*c) && c->name_bytes >= 2 && c->name_bytes <= 128 &&
               bytes == sizeof(*c) + ((c->name_bytes + 3) & ~3u),
            KOSM_ERR_OP, "length");
      const char *name = (const char *)(c + 1);
      CHECK(name[c->name_bytes - 1] == 0 &&
               all_zero(name + c->name_bytes,
                        bytes - sizeof(*c) - c->name_bytes),
            KOSM_ERR_OP, "name end or pad");
      CHECK(lb_kind_is(lb, c->library, LB_LIBRARY), KOSM_ERR_ID, "library");
      if (!lb_create(lb, c->id, LB_FUNCTION, false, pos, op))
         return false;
      break;
   }
   case KOSM_OP_CREATE_RENDER_PIPELINE: {
      SIZE(struct kosm_create_render_pipeline);
      CHECK((arg & ~(KOSM_PL_MULTI_DRAW | KOSM_PL_WRITE_MASK)) == 0, KOSM_ERR_OP, "arg");
      const struct kosm_create_render_pipeline *c = (const void *)r;
      CHECK(!c->vertex || lb_kind_is(lb, c->vertex, LB_FUNCTION), KOSM_ERR_ID,
            "vertex");
      CHECK(!c->fragment || lb_kind_is(lb, c->fragment, LB_FUNCTION),
            KOSM_ERR_ID, "fragment");
      for (unsigned i = 0; i < KOSM_MAX_COLOR; i++)
         CHECK(c->blend[i].pad <= (arg & KOSM_PL_WRITE_MASK ? 0xf : 0), KOSM_ERR_OP, "write mask");
      if (!lb_create(lb, c->id, LB_RENDER_PIPELINE, false, pos, op))
         return false;
      break;
   }
   case KOSM_OP_CREATE_COMPUTE_PIPELINE: {
      SIZE(struct kosm_create_compute_pipeline); ARG0();
      const struct kosm_create_compute_pipeline *c = (const void *)r;
      CHECK(lb_kind_is(lb, c->function, LB_FUNCTION), KOSM_ERR_ID, "function");
      if (!lb_create(lb, c->id, LB_COMPUTE_PIPELINE, false, pos, op))
         return false;
      break;
   }
   case KOSM_OP_CREATE_DEPTH_STENCIL: {
      SIZE(struct kosm_create_depth_stencil);
      CHECK(arg <= 3, KOSM_ERR_OP, "arg");
      const struct kosm_create_depth_stencil *c = (const void *)r;
      CHECK(all_zero(c->pad, 2) && all_zero(c->front.pad, 2) &&
               all_zero(c->back.pad, 2),
            KOSM_ERR_OP, "pad");
      if (!(arg & 1))
         CHECK(all_zero(&c->front, sizeof(c->front)), KOSM_ERR_OP, "front unset");
      if (!(arg & 2))
         CHECK(all_zero(&c->back, sizeof(c->back)), KOSM_ERR_OP, "back unset");
      if (!lb_create(lb, c->id, LB_DEPTH_STENCIL, false, pos, op))
         return false;
      break;
   }
   case KOSM_OP_CREATE_ARGUMENT_TABLE: {
      SIZE(struct kosm_create_argument_table); ARG0();
      const struct kosm_create_argument_table *c = (const void *)r;
      CHECK(c->max_buffers && c->max_buffers <= 31, KOSM_ERR_RANGE, "bindings");
      if (!lb_create(lb, c->id, LB_TABLE, false, pos, op))
         return false;
      break;
   }
   case KOSM_OP_CREATE_SYNC: {
      SIZE(struct kosm_create_sync);
      CHECK(arg <= KOSM_SYNC_SHARED_EVENT, KOSM_ERR_OP, "sync kind");
      const struct kosm_create_sync *c = (const void *)r;
      CHECK(c->pad == 0, KOSM_ERR_OP, "pad");
      if (arg == KOSM_SYNC_SHARED_EVENT) {
         CHECK(c->slot < k->events_count, KOSM_ERR_RANGE, "event slot");
      } else {
         CHECK(c->slot == 0 && kosm_u64_get(c->initial) == 0, KOSM_ERR_OP,
               "slot or value for a fence or event");
      }
      if (!lb_create(lb, c->id,
                     arg == KOSM_SYNC_FENCE  ? LB_FENCE
                     : arg == KOSM_SYNC_EVENT ? LB_EVENT
                                             : LB_SHARED_EVENT,
                     false, pos, op))
         return false;
      if (arg == KOSM_SYNC_SHARED_EVENT) {
         uint64_t v = kosm_u64_get(c->initial);
         if (v > k->events[c->slot])
            STORE_REL(&k->events[c->slot], v);
      }
      break;
   }
   case KOSM_OP_DESTROY:
      CHECK(arg >= 1 && arg <= 250 && words == 1 + arg, KOSM_ERR_OP, "count");
      for (uint32_t i = 1; i <= arg; i++) {
         CHECK(r[i] && r[i] <= KOSM_ID_MAX && lb->kinds[r[i]], KOSM_ERR_ID,
               "destroy of an unknown id");
         lb->kinds[r[i]] = 0;
         lb->destroys++;
      }
      break;
   case KOSM_OP_COMMIT: {
      const uint32_t queue = arg & 0xf, count = ((arg >> 4) & 0xf) + 1,
                     flags = arg >> 8;
      CHECK(words == 4 + 2 * count, KOSM_ERR_OP, "length");
      CHECK(queue < k->queues, KOSM_ERR_RANGE, "queue");
      CHECK(!(flags & ~(KOSM_COMMIT_FEEDBACK | KOSM_COMMIT_AS)), KOSM_ERR_OP,
            "flags");
      const struct kosm_commit *c = (const void *)r;
      CHECK(c->pad == 0, KOSM_ERR_OP, "pad");
      uint64_t no = kosm_u64_get(c->commit_no);
      CHECK(no == lb->completed[queue] + 1, KOSM_ERR_RANGE, "commit number");
      const struct kosm_ref *first = (const void *)(c + 1);
      struct lb_stream_state st = {0};
      uint32_t first_stream = lb->streams;
      for (uint32_t i = 0; i < count; i++) {
         st.render = st.compute = st.table = false;
         if (!lb_stream(lb, first[i], pos, &st))
            return false;
      }
      lb->completed[queue] = no;
      lb->total_commits++;
      lb->total_stream_bytes += st.bytes;
      lb->total_stream_records += st.records;
      /* commits.tsv: one line a commit */
      fprintf(lb->commits,
              "%llu\t%u\t%u\t%u\t%u\t%u\t%u\t%llu\t%llu\t%llu\t%llu\t%.3f\n",
              (unsigned long long)no, queue, count, first_stream, st.records,
              st.bytes, st.draws, (unsigned long long)lb->ring_records + 1,
              (unsigned long long)lb->ring_bytes + bytes,
              (unsigned long long)lb->creates,
              (unsigned long long)lb->destroys, thread_cpu_ms());
      lb->ring_records = lb->ring_bytes = lb->creates = lb->destroys = 0;
      fprintf(lb->text, "COMMIT q=%u no=%llu cbs=%u streams=%u.. records=%u "
                        "bytes=%u draws=%u%s\n",
              queue, (unsigned long long)no, count, first_stream, st.records,
              st.bytes, st.draws, flags ? " feedback" : "");
      /* done at once: completed, then the record, as PROTOCOL.md 5 says */
      STORE_REL(&k->header->completed[queue], no);
      if (flags & KOSM_COMMIT_FEEDBACK) {
         struct kosm_completion *cr =
            &k->compl[lb->compl_head & (k->compl_count - 1)];
         uint64_t t = now_ns();
         cr->commit_no = no;
         cr->queue = queue;
         cr->error = 0;
         cr->gpu_start_ns = t;
         cr->gpu_end_ns = t + 1000;
         STORE_REL(&k->header->compl_head, ++lb->compl_head);
      }
      return true; /* counted above */
   }
   case KOSM_OP_QUEUE_SIGNAL:
   case KOSM_OP_QUEUE_WAIT: {
      SIZE(struct kosm_queue_event);
      CHECK(arg < k->queues, KOSM_ERR_RANGE, "queue");
      const struct kosm_queue_event *e = (const void *)r;
      CHECK(lb_kind_is(lb, e->event, LB_EVENT) ||
               lb_kind_is(lb, e->event, LB_SHARED_EVENT),
            KOSM_ERR_ID, "event");
      break;
   }
   case KOSM_OP_QUEUE_WAIT_GATE: {
      SIZE(struct kosm_queue_event);
      CHECK(arg < k->queues, KOSM_ERR_RANGE, "queue");
      const struct kosm_queue_event *e = (const void *)r;
      CHECK(e->event < k->events_count, KOSM_ERR_RANGE, "gate slot");
      break;
   }
   case KOSM_OP_QUEUE_WAIT_CTX: {
      SIZE(struct kosm_queue_wait_ctx);
      CHECK(arg < k->queues, KOSM_ERR_RANGE, "queue");
      const struct kosm_queue_wait_ctx *w = (const void *)r;
      CHECK(w->pad == 0, KOSM_ERR_OP, "pad");
      CHECK(w->producer_ctx < KOSM_MAX_CONTEXTS &&
               w->producer_queue < KOSM_MAX_QUEUES,
            KOSM_ERR_RANGE, "producer");
      break;
   }
   case KOSM_OP_EVENT_SET: {
      SIZE(struct kosm_event_set); ARG0();
      const struct kosm_event_set *e = (const void *)r;
      CHECK(lb_kind_is(lb, e->event, LB_SHARED_EVENT), KOSM_ERR_ID, "event");
      break;
   }
   default:
      return lb_refuse(lb, KOSM_ERR_OP, pos, op, "unknown ring op");
   }
#undef SIZE
#undef ARG0
   lb->ring_records++;
   lb->ring_bytes += bytes;
   return true;
}

/* The slots that a shared event mirrors: the loopback keeps the creates'
 * slot by id and sets it at QUEUE_SIGNAL and EVENT_SET, which it treats as
 * done at once (its commits are). */
static void
lb_event_effects(struct kosm_loopback *lb, const uint32_t *r, uint32_t *slots)
{
   const uint32_t op = kosm_hdr_op(r[0]);
   struct kosm_kernel *k = lb->k;
   if (op == KOSM_OP_CREATE_SYNC && kosm_hdr_arg(r[0]) == KOSM_SYNC_SHARED_EVENT) {
      const struct kosm_create_sync *c = (const void *)r;
      slots[c->id] = c->slot + 1;
   } else if (op == KOSM_OP_QUEUE_SIGNAL || op == KOSM_OP_EVENT_SET) {
      const struct kosm_queue_event *e = (const void *)r;
      uint32_t slot = slots[e->event];
      if (slot) {
         uint64_t v = kosm_u64_get(e->value);
         if (v > k->events[slot - 1])
            STORE_REL(&k->events[slot - 1], v);
         lb->events_seq++;
      }
   }
}

static bool
lb_pass(struct kosm_loopback *lb, uint32_t *slots)
{
   struct kosm_kernel *k = lb->k;
   struct kosm_ctx_header *h = k->header;
   uint64_t head = LOAD_ACQ(&h->ring_head);
   lb_kring_drain(lb);
   if (lb->refused || head == lb->tail)
      return false;
   if (head < lb->tail || head - lb->tail > k->ring_size) {
      lb_refuse(lb, KOSM_ERR_RING, lb->tail, 0, "head behind tail or past room");
      return false;
   }
   while (lb->tail < head && !lb->refused) {
      uint32_t at = (uint32_t)(lb->tail & (k->ring_size - 1));
      uint32_t hdr;
      memcpy(&hdr, k->ring + at, 4);
      uint32_t words = kosm_hdr_words(hdr);
      if (kosm_hdr_op(hdr) == KOSM_OP_PAD && words == 0) {
         if (kosm_hdr_arg(hdr)) {
            lb_refuse(lb, KOSM_ERR_OP, lb->tail, 0, "pad arg");
            break;
         }
         lb->tail += k->ring_size - at;
         continue;
      }
      if (words == 0 || at + words * 4 > k->ring_size ||
          lb->tail + words * 4 > head) {
         lb_refuse(lb, KOSM_ERR_RING, lb->tail, kosm_hdr_op(hdr),
                   "record past the end");
         break;
      }
      uint32_t rec[256];
      memcpy(rec, k->ring + at, words * 4); /* the helper's own copy */
      fwrite(rec, 4, words, lb->ring_bin);
      lb->total_ring_records++;
      lb->total_ring_bytes += words * 4;
      if (kosm_hdr_op(hdr) == KOSM_OP_PAD) {
         /* padding with a length: skipped, zero rule */
         if (kosm_hdr_arg(hdr) || !all_zero(rec + 1, (words - 1) * 4))
            lb_refuse(lb, KOSM_ERR_OP, lb->tail, 0, "pad not zero");
      } else if (lb_ring_record(lb, rec, words, lb->tail)) {
         if (kosm_hdr_op(hdr) != KOSM_OP_COMMIT)
            fprintf(lb->text, "%s words=%u arg=%u id=%u\n",
                    op_name(kosm_hdr_op(hdr)), words, kosm_hdr_arg(hdr),
                    words > 1 ? rec[1] : 0);
         lb_event_effects(lb, rec, slots);
      }
      lb->tail += words * 4;
      STORE_REL(&h->ring_tail, lb->tail);
      STORE_REL(&h->consumed, lb->tail);
   }
   fflush(lb->text);
   fflush(lb->commits);
   return true;
}

static void *
lb_thread(void *data)
{
   struct kosm_loopback *lb = data;
   struct kosm_kernel *k = lb->k;
   uint32_t *slots = calloc(KOSM_ID_MAX + 1, sizeof(uint32_t));
   uint64_t idle_since = now_ns();
   while (!lb->stop) {
      if (lb_pass(lb, slots)) {
         idle_since = now_ns();
         continue;
      }
      if (now_ns() - idle_since < 200000) { /* spin 200 us */
         nap_ns(10000);
         continue;
      }
      /* sleep: the doorbell rule of PROTOCOL.md 5 */
      pthread_mutex_lock(&lb->lock);
      STORE_REL(&lb->page->helper_sleeping, 1);
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      if (LOAD_ACQ(&k->header->ring_head) == lb->tail && lb->khead == lb->ktail &&
          !lb->stop) {
         lb->sleeps++;
         struct timespec t;
         clock_gettime(CLOCK_REALTIME, &t);
         t.tv_nsec += 50 * 1000 * 1000;
         if (t.tv_nsec >= 1000000000) {
            t.tv_sec++;
            t.tv_nsec -= 1000000000;
         }
         pthread_cond_timedwait(&lb->bell, &lb->lock, &t);
      }
      STORE_REL(&lb->page->helper_sleeping, 0);
      pthread_mutex_unlock(&lb->lock);
      idle_since = now_ns();
   }
   lb_pass(lb, slots);
   free(slots);
   return NULL;
}

static void
lb_fill_page(struct kosm_device_page *p)
{
   p->version = KOSM_VERSION;
   p->helper_epoch = 1;
   struct kosm_caps *c = &p->caps;
   snprintf(c->name, sizeof(c->name), "Apple M2 (kosm loopback)");
   snprintf(c->architecture, sizeof(c->architecture), "applegpu_g14g");
   c->registry_id = 0x6b6b72u;
   c->max_buffer_length = 4096ull << 20;
   c->recommended_working_set = 8192ull << 20;
   c->timestamp_frequency = 1000000000ull;
   c->apple_family = 8;
   c->max_threads_per_group[0] = c->max_threads_per_group[1] =
      c->max_threads_per_group[2] = 1024;
   c->max_threadgroup_memory = 32768;
   c->max_argument_sampler_count = 1024;
   c->sample_counts = (1u << 1) | (1u << 2) | (1u << 4);
   c->features = KOSM_FEATURE_BC | KOSM_FEATURE_FLOAT32_FILTERING |
                 KOSM_FEATURE_BC_3D | KOSM_FEATURE_PRIVATE_TEXTURES |
                 KOSM_FEATURE_METALLIB | KOSM_FEATURE_MSL |
                 KOSM_FEATURE_MULTI_DRAW;
   c->sparse_tile_bytes = 0;
   c->buffer_align = 256;
   c->region_align = KOSM_HOST_PAGE;
   c->max_region_size = 4u * 1024 * 1024 * 1024 - KOSM_HOST_PAGE;
   c->os_version = (26u << 16) | (2u << 8);
   memset(c->linear_align_log2, 4, sizeof(c->linear_align_log2));
   p->clock_seq = 2;
   p->counter_frequency = 1000000000ull;
   STORE_REL(&p->helper_state, KOSM_HELPER_READY);
   STORE_REL(&p->magic, KOSM_MAGIC);
}

static int
loopback_open(struct kosm_kernel *k, const char *dir)
{
   struct kosm_loopback *lb = calloc(1, sizeof(*lb));
   if (!lb)
      return -ENOMEM;
   snprintf(lb->dir, sizeof(lb->dir), "%s", dir);
   mkdir(dir, 0755);
   char name[600];
#define OPEN(f, n)                                                             \
   snprintf(name, sizeof(name), "%s/" n, dir);                                 \
   lb->f = fopen(name, "wb");
   OPEN(ring_bin, "ring.bin");
   OPEN(kring_bin, "kring.bin");
   OPEN(text, "records.txt");
   OPEN(commits, "commits.tsv");
#undef OPEN
   if (!lb->ring_bin || !lb->kring_bin || !lb->text || !lb->commits) {
      fprintf(stderr, "kosm loopback: cannot write into %s\n", dir);
      return -EIO;
   }
   fprintf(lb->commits, "commit_no\tqueue\tcbs\tfirst_stream\tstream_records\t"
                        "stream_bytes\tdraws\tring_records\tring_bytes\t"
                        "creates\tdestroys\thelper_cpu_ms\n");
   pthread_mutex_init(&lb->lock, NULL);
   pthread_cond_init(&lb->bell, NULL);
   lb->kinds = calloc(KOSM_ID_MAX + 1, 1);
   lb->page = aligned_alloc(KOSM_HOST_PAGE, KOSM_HOST_PAGE);
   if (!lb->kinds || !lb->page)
      return -ENOMEM;
   memset(lb->page, 0, KOSM_HOST_PAGE);
   lb->k = k;
   lb->gpa_next = 0x80000000ull;
   lb->next_region = 1;

   /* the kernel's part of BYPASS_OPEN: the block and its line 0 */
   const uint32_t ring_off = KOSM_HOST_PAGE;
   const uint32_t compl_off = ring_off + LB_RING;
   const uint32_t values_off = compl_off + LB_COMPL * 32;
   const uint32_t events_off = values_off + KOSM_VALUES_DEFAULT * 16;
   const uint32_t regions_off = events_off + LB_EVENTS * 8;
   const uint32_t size =
      (regions_off + LB_REGIONS * 32 + KOSM_HOST_PAGE - 1) & ~(KOSM_HOST_PAGE - 1);
   uint8_t *block = aligned_alloc(KOSM_HOST_PAGE, size);
   if (!block)
      return -ENOMEM;
   memset(block, 0, size);
   struct kosm_ctx_header *h = (void *)block;
   h->magic = KOSM_MAGIC;
   h->version = KOSM_VERSION;
   h->ctx_index = 0;
   h->queues = 1;
   h->ring_offset = ring_off;
   h->ring_size = LB_RING;
   h->compl_offset = compl_off;
   h->compl_count = LB_COMPL;
   h->values_offset = values_off;
   h->values_count = KOSM_VALUES_DEFAULT;
   h->events_offset = events_off;
   h->events_count = LB_EVENTS;
   h->regions_offset = regions_off;
   h->regions_count = LB_REGIONS;
   h->block_size = size;

   k->fd = -1;
   k->block = block;
   k->header = h;
   k->block_size = size;
   k->page = lb->page;
   k->loop = lb;
   int ret = take_layout(k);
   if (ret)
      return ret;

   struct kosm_k_ctx_open o = {
      .hdr = KOSM_HDR(KOSM_OP_K_CTX_OPEN, KOSM_WORDS(struct kosm_k_ctx_open), 0),
      .version = KOSM_VERSION,
      .gpa = kosm_u64_make(0x40000000ull),
      .size = size,
      .pid = (uint32_t)getpid(),
      .open_serial = 1,
      .queues = h->queues,
      .ring_offset = ring_off, .ring_size = LB_RING,
      .compl_offset = compl_off, .compl_count = LB_COMPL,
      .values_offset = values_off, .values_count = KOSM_VALUES_DEFAULT,
      .events_offset = events_off, .events_count = LB_EVENTS,
      .regions_offset = regions_off, .regions_count = LB_REGIONS,
      .kind = KOSM_REGION_GUEST,
   };
   pthread_mutex_lock(&lb->lock);
   lb_kring_put(lb, &o, sizeof(o));
   pthread_mutex_unlock(&lb->lock);

   /* the helper's start: caps and magic */
   lb_fill_page(lb->page);
   if (pthread_create(&lb->thread, NULL, lb_thread, lb) == 0)
      lb->thread_on = true;
   fprintf(stderr, "kosm: loopback into %s (no kernel, no helper)\n", dir);
   return 0;
}

static void
loopback_close(struct kosm_kernel *k)
{
   struct kosm_loopback *lb = k->loop;
   lb->stop = 1;
   pthread_mutex_lock(&lb->lock);
   pthread_cond_broadcast(&lb->bell);
   struct kosm_k_ctx_close c = {
      .hdr = KOSM_HDR(KOSM_OP_K_CTX_CLOSE, KOSM_WORDS(struct kosm_k_ctx_close), 0),
      .open_serial = 1,
   };
   lb_kring_put(lb, &c, sizeof(c));
   pthread_mutex_unlock(&lb->lock);
   if (lb->thread_on)
      pthread_join(lb->thread, NULL);
   lb_kring_drain(lb);
   fprintf(lb->text,
           "END commits=%llu ring_records=%llu ring_bytes=%llu "
           "stream_records=%llu stream_bytes=%llu streams=%u doorbells=%llu "
           "sleeps=%llu refused=%d\n",
           (unsigned long long)lb->total_commits,
           (unsigned long long)lb->total_ring_records,
           (unsigned long long)lb->total_ring_bytes,
           (unsigned long long)lb->total_stream_records,
           (unsigned long long)lb->total_stream_bytes, lb->streams,
           (unsigned long long)lb->doorbells, (unsigned long long)lb->sleeps,
           lb->refused);
   fclose(lb->ring_bin);
   fclose(lb->kring_bin);
   fclose(lb->text);
   fclose(lb->commits);
   /* the memory stays: the process ends soon after, and a late reader of
    * the block must not fault */
}

/* ------------------------------------------------------------------------
 * The interface
 * ------------------------------------------------------------------------ */

static int
open_node(void)
{
   const char *path = getenv("KK_PVG_DEVICE");
   if (path)
      return open(path, O_RDWR | O_CLOEXEC);
   for (int minor = 128; minor < 192; minor++) {
      char name[64];
      snprintf(name, sizeof(name), "/dev/dri/renderD%d", minor);
      int fd = open(name, O_RDWR | O_CLOEXEC);
      if (fd < 0)
         continue;
      char driver[16] = {0};
      struct drm_version version = {.name = driver,
                                    .name_len = sizeof(driver) - 1};
      if (kosm_ioctl(fd, DRM_IOCTL_VERSION, &version) == 0 &&
          strcmp(driver, "pvg") == 0)
         return fd;
      close(fd);
   }
   return -1;
}

int
kosm_kernel_open(struct kosm_kernel *k)
{
   memset(k, 0, sizeof(*k));
   const char *dir = getenv("KOSM_LOOPBACK");
   if (dir && dir[0])
      return loopback_open(k, dir);

   k->fd = open_node();
   if (k->fd < 0)
      return -ENODEV;
   /* Queues: one a VkDevice on this context (a process may make several
    * devices at once); the helper starts a queue's thread at its first
    * work. KOSM_QUEUES: 1..16, default 16. */
   const char *qs = getenv("KOSM_QUEUES");
   unsigned queues = qs && qs[0] ? (unsigned)atoi(qs) : KOSM_MAX_QUEUES;
   if (queues < 1 || queues > KOSM_MAX_QUEUES)
      queues = KOSM_MAX_QUEUES;
   /* Value slots: every texture, view, sampler, pipeline and
    * depth-stencil state takes one while it lives, and a game makes more
    * views than 65536. 262144 (4 MiB of the context block); the kernel takes
    * up to 1M. KOSM_VALUES: another count; a kernel that refuses it (or has
    * no contiguous room) gets the default. */
   const char *vs = getenv("KOSM_VALUES");
   unsigned values = vs && vs[0] ? (unsigned)strtoul(vs, NULL, 0) : 262144u;
   if (values > KOSM_ID_MAX + 1u)
      values = KOSM_ID_MAX + 1u;
   /* Event slots: every Vulkan fence and semaphore takes one while it
    * lives, and the kernel's default (4096, the last 64 its own) let a
    * program have only 4032 alive at once. 65536 (512 KiB of the context
    * block); the kernel takes up to 1M. KOSM_EVENTS: another count. */
   const char *es = getenv("KOSM_EVENTS");
   unsigned events = es && es[0] ? (unsigned)strtoul(es, NULL, 0) : 65536u;
   if (events > (1u << 20))
      events = 1u << 20;
   if (events && events <= KOSM_GATE_SLOTS)
      events = 0;
   struct drm_pvg_bypass_open o = {
      .version = KOSM_VERSION, .queues = queues, .values_count = values,
      .events_count = events};
   int ret = kosm_ioctl(k->fd, DRM_IOCTL_PVG_BYPASS_OPEN, &o);
   if (ret && ((values && values != KOSM_VALUES_DEFAULT) || events)) {
      fprintf(stderr, "kosm: BYPASS_OPEN with %u value and %u event slots: %s; "
                      "again with the defaults\n", values, events,
              strerror(-ret));
      o = (struct drm_pvg_bypass_open){.version = KOSM_VERSION,
                                       .queues = queues};
      ret = kosm_ioctl(k->fd, DRM_IOCTL_PVG_BYPASS_OPEN, &o);
   }
   if (ret)
      goto fail;
   if (o.device_size < sizeof(struct kosm_device_page)) {
      ret = -EPROTO;
      goto fail;
   }
   void *dp = mmap(NULL, o.device_size, PROT_READ, MAP_SHARED, k->fd,
                   o.device_offset);
   void *block = mmap(NULL, o.block_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                      k->fd, o.block_offset);
   /* the doorbell is one page of the guest's own size (kosm_drm.h): the
    * kernel refuses any other length */
   void *bell = mmap(NULL, (size_t)sysconf(_SC_PAGESIZE), PROT_WRITE,
                     MAP_SHARED, k->fd, o.doorbell_offset);
   if (dp == MAP_FAILED || block == MAP_FAILED || bell == MAP_FAILED) {
      ret = -errno;
      goto fail;
   }
   k->page = dp;
   k->block = block;
   k->block_size = o.block_size;
   k->header = block;
   k->doorbell = bell;
   if (LOAD_ACQ(&k->page->magic) != KOSM_MAGIC ||
       (k->page->version >> 16) != KOSM_VERSION_MAJOR) {
      ret = -EPROTO;
      goto fail;
   }
   if ((k->page->caps.features2 & KOSM_FEATURE2_RT_V2) &&
       o.device_size < KOSM_RT_CAPS_OFFSET + sizeof(struct kosm_rt_caps)) {
      ret = -EPROTO;
      goto fail;
   }
   ret = take_layout(k);
   if (ret)
      goto fail;
   return 0;
fail:
   close(k->fd);
   k->fd = -1;
   return ret;
}

void
kosm_kernel_close(struct kosm_kernel *k)
{
   if (k->loop) {
      loopback_close(k);
      return;
   }
   if (k->fd >= 0)
      close(k->fd); /* closes the context, and the mappings stay valid */
}

int
kosm_kernel_region(struct kosm_kernel *k, uint64_t size, uint32_t flags,
                  uint32_t *region, uint32_t *serial, void **cpu)
{
   size = (size + KOSM_HOST_PAGE - 1) & ~(uint64_t)(KOSM_HOST_PAGE - 1);
   if (k->loop) {
      struct kosm_loopback *lb = k->loop;
      void *p = mmap(NULL, size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED)
         return -ENOMEM;
      pthread_mutex_lock(&lb->lock);
      uint32_t id = 0;
      for (uint32_t i = 0; i < LB_REGIONS - 1 && !id; i++) {
         uint32_t c = 1 + (lb->next_region - 1 + i) % (LB_REGIONS - 1);
         if (!lb->regions[c].live)
            id = c;
      }
      if (!id) {
         pthread_mutex_unlock(&lb->lock);
         munmap(p, size);
         return -ENOSPC;
      }
      lb->next_region = id + 1;
      struct lb_region *r = &lb->regions[id];
      r->cpu = p;
      r->size = size;
      r->serial = ++lb->region_serial;
      r->flags = flags;
      r->live = true;
      struct kosm_k_region_new n = {
         .hdr = KOSM_HDR(KOSM_OP_K_REGION_NEW, KOSM_WORDS(struct kosm_k_region_new),
                        0),
         .region = id,
         .serial = r->serial,
         .kind = KOSM_REGION_GUEST,
         .flags = flags,
         .size = (uint32_t)size,
         .where = kosm_u64_make(lb->gpa_next),
      };
      lb->gpa_next += size;
      lb_kring_put(lb, &n, sizeof(n));
      pthread_cond_broadcast(&lb->bell);
      pthread_mutex_unlock(&lb->lock);
      *region = id;
      *serial = r->serial;
      *cpu = p;
      return 0;
   }
   struct drm_pvg_bypass_region r = {
      .size = size, .kind = KOSM_REGION_GUEST, .flags = flags};
   int ret = kosm_ioctl(k->fd, DRM_IOCTL_PVG_BYPASS_REGION, &r);
   if (ret)
      return ret;
   void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, k->fd,
                  r.mmap_offset);
   if (p == MAP_FAILED) {
      ret = -errno;
      struct drm_pvg_bypass_region_free f = {.region = r.region,
                                             .serial = r.serial};
      kosm_ioctl(k->fd, DRM_IOCTL_PVG_BYPASS_REGION_FREE, &f);
      return ret;
   }
   *region = r.region;
   *serial = r.serial;
   *cpu = p;
   return 0;
}

void
kosm_kernel_region_free(struct kosm_kernel *k, uint32_t region, uint32_t serial,
                       void *cpu, uint64_t size)
{
   size = (size + KOSM_HOST_PAGE - 1) & ~(uint64_t)(KOSM_HOST_PAGE - 1);
   if (k->loop) {
      struct kosm_loopback *lb = k->loop;
      pthread_mutex_lock(&lb->lock);
      struct kosm_k_region_free f = {
         .hdr = KOSM_HDR(KOSM_OP_K_REGION_FREE,
                        KOSM_WORDS(struct kosm_k_region_free), 0),
         .region = region,
         .serial = serial,
         .free_seq = ++lb->free_seq,
      };
      lb_kring_put(lb, &f, sizeof(f));
      if (region < LB_REGIONS)
         lb->regions[region].live = false;
      pthread_mutex_unlock(&lb->lock);
      /* The loopback's helper reads no region outside a pass under its
       * own order; the pages stay mapped until the process ends, as the
       * kernel keeps them until free_done. */
      return;
   }
   if (cpu && size)
      munmap(cpu, size);
   struct drm_pvg_bypass_region_free f = {.region = region, .serial = serial};
   kosm_ioctl(k->fd, DRM_IOCTL_PVG_BYPASS_REGION_FREE, &f);
}

static bool
loop_done(struct kosm_kernel *k, uint32_t what, uint32_t index, uint64_t value)
{
   const struct kosm_ctx_header *h = k->header;
   switch (what) {
   case KOSM_WAIT_QUEUE:
      return LOAD_ACQ(&h->completed[index]) >= value;
   case KOSM_WAIT_EVENT:
      return LOAD_ACQ(&k->events[index]) >= value;
   case KOSM_WAIT_COMPL:
      return LOAD_ACQ(&h->compl_head) > value;
   case KOSM_WAIT_VALUE:
      return LOAD_ACQ(&h->values_seq) > value;
   case KOSM_WAIT_CONSUMED:
      return LOAD_ACQ(&h->consumed) >= value;
   default:
      return true;
   }
}

int
kosm_kernel_wait(struct kosm_kernel *k, uint32_t what, uint32_t index,
                uint64_t value, int64_t timeout_ns)
{
   if (k->loop) {
      uint64_t end = now_ns() + (uint64_t)(timeout_ns < 0 ? 0 : timeout_ns);
      for (;;) {
         uint32_t state = LOAD_ACQ(&k->header->state);
         if (state != KOSM_STATE_OK)
            return state == KOSM_STATE_HELPER_GONE ? -ENODEV : -EIO;
         if (loop_done(k, what, index, value))
            return 0;
         if (now_ns() >= end)
            return -ETIME;
         nap_ns(20000);
      }
   }
   struct drm_pvg_bypass_wait w = {
      .what = what, .index = index, .value = value, .timeout_ns = timeout_ns};
   return kosm_ioctl(k->fd, DRM_IOCTL_PVG_BYPASS_WAIT, &w);
}

int
kosm_kernel_fence(struct kosm_kernel *k, uint32_t queue, uint64_t commit_no)
{
   if (k->loop)
      return -EOPNOTSUPP; /* no sync_file without a kernel */
   struct drm_pvg_bypass_fence f = {.queue = queue, .commit_no = commit_no};
   int ret = kosm_ioctl(k->fd, DRM_IOCTL_PVG_BYPASS_FENCE, &f);
   return ret ? ret : f.fd;
}

int
kosm_kernel_gate(struct kosm_kernel *k, int fd, uint32_t *event, uint64_t *value)
{
   if (k->loop)
      return -EOPNOTSUPP;
   struct drm_pvg_bypass_gate g = {.fd = fd};
   int ret = kosm_ioctl(k->fd, DRM_IOCTL_PVG_BYPASS_GATE, &g);
   if (ret == 0) {
      *event = g.event;
      *value = g.value;
   }
   return ret;
}

int
kosm_kernel_fence_info(struct kosm_kernel *k, int fd, uint32_t *flags_out,
                       uint32_t *ctx_index, uint32_t *queue,
                       uint32_t *open_serial, uint64_t *commit_no)
{
   if (k->loop)
      return -EOPNOTSUPP;
   if (__atomic_load_n(&k->fence_info_unavail, __ATOMIC_RELAXED))
      return -EOPNOTSUPP;
   struct drm_pvg_kosm_fence_info info = {.fd = fd};
   int ret = kosm_ioctl(k->fd, DRM_IOCTL_PVG_KOSM_FENCE_INFO, &info);
   if (ret == -EOPNOTSUPP || ret == -ENOTTY) {
      __atomic_store_n(&k->fence_info_unavail, 1, __ATOMIC_RELAXED);
      return ret;
   }
   if (ret == 0) {
      *flags_out = info.flags;
      *ctx_index = info.ctx_index;
      *queue = info.queue;
      *open_serial = info.open_serial;
      *commit_no = info.commit_no;
   }
   return ret;
}

void
kosm_kernel_ring_doorbell(struct kosm_kernel *k)
{
   if (k->loop) {
      struct kosm_loopback *lb = k->loop;
      pthread_mutex_lock(&lb->lock);
      lb->doorbells++;
      pthread_cond_broadcast(&lb->bell);
      pthread_mutex_unlock(&lb->lock);
      return;
   }
   if (k->doorbell)
      *k->doorbell = 1;
}
