/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * usage: kosm_host_fuzz run [--gpu] FILE.kdmp...      play dumps, one after another
 *        kosm_host_fuzz gpu-busy                      GPU interval accounting and load-to-idle
 *        kosm_host_fuzz irq-armed                     control-plane IRQ coalescing and Dekker race
 *        kosm_host_fuzz ray-query                     AS snapshot and reference regressions
 *        kosm_host_fuzz rt-v2 [gpu|barrier|refused|budget|children|queues|off|first|corrupt|
 *                              churn [SEED [SECONDS]]|storm [SEED [SECONDS]]|chaos [SEED [SECONDS]]]
 *                                                     RT v2: structures built and traced, stages of
 *                                                     barriers, what is refused, the memory budget,
 *                                                     what a scene keeps, several queues, instances
 *                                                     of nonsense, contexts ended in the middle of it
 *                                                     (all without an argument)
 *        kosm_host_fuzz rt-pipeline [trace|queues|indirect|refused|teardown|blobs|
 *                                    storm [SEED [SECONDS]]|save DIR]
 *                                                     what a ray tracing pipeline made one kernel asks
 *                                                     for: traces behind builds, by sizes the GPU wrote,
 *                                                     on two queues, bad sizes, what is destroyed under
 *                                                     them, large libraries (all but the last without an
 *                                                     argument); with DIR its inputs of regress/
 *        kosm_host_fuzz policy [rules|default|opt-in|no-rt|no-mesh|old-rt|old|old-off]
 *                                                     what is offered unasked, KK_KOSM_RAY_QUERY=0
 *                                                     and KK_KOSM_MESH=0, and older guests
 *                                                     (all without an argument)
 *        kosm_host_fuzz coalesce                      multi-commit coalescing and flush boundaries
 *        kosm_host_fuzz multi [look|refuse|cost [MAX] [LIVE] [PASSES]]
 *                                                     multi draws against single ones, refusals
 *                                                     (both without an argument), and their cost
 *        kosm_host_fuzz parts [order|barrier|refused|closes|late|behind|behind-short|hang|slow|long|
 *                              multi|multi-late|multi-long|late-metal]
 *                                                     long commits submitted in parts (all but
 *                                                     the last without an argument)
 *        kosm_host_fuzz view-formats                  the view check against Metal, every pair of formats
 *        kosm_host_fuzz quit SEED SECONDS             contexts closed while long commits are encoded
 *        kosm_host_fuzz cost [ENCODERS]               the encode thread's CPU a commit, allocator memory
 *        kosm_host_fuzz imp-cache                     cached ObjC IMP dispatch, proxy guard, toggle
 *        kosm_host_fuzz attachments [DIR]             render pass attachments Metal does not take;
 *                                                     with DIR the inputs of regress/ made from them
 *        kosm_host_fuzz draw-formats [DIR]            pipelines against the attachments of their pass;
 *                                                     with DIR its inputs of regress/, as below
 *        kosm_host_fuzz unbound [DIR]                 draws and dispatches with bindings left out
 *        kosm_host_fuzz mesh-range [COUNT]            a body replayed so often, and the memory it takes
 *        kosm_host_fuzz pipeline-quit                      a wait for a slow build ends at a refusal
 *        kosm_host_fuzz pipeline-formats              colour formats of pipelines against Metal's word
 *        kosm_host_fuzz pipe-async                    async library/function/pipeline pool stress
 *        kosm_host_fuzz heaps                         buffers in a heap with every option
 *        kosm_host_fuzz waits                         a commit is complete before a later wait is over
 *        kosm_host_fuzz crashes                       pipelines beside one that crashes Metal's compiler
 *        kosm_host_fuzz ready                         the word that a pipeline's build has ended, also
 *                                                     when its id is another object's by then (no GPU work)
 *        kosm_host_fuzz ready-stop                    the same when the host stops meanwhile
 *        kosm_host_fuzz closex [side|timeout|stop|reopen|late|twice|overlap|callbacks]
 *        kosm_host_fuzz close [nested|reopen|busy|lives|switches]  closes in a nested drain, a reopen,
 *                                                     a close with commits running, short lives
 *                                                     beside a stats reader, and switch file isolation
 *                                                     (all without an argument)
 *        kosm_host_fuzz split DUMP.kdmp OUTDIR         one seed a context's life
 *        kosm_host_fuzz seeds OUTDIR                  the seeds it makes itself (kosm_host_seeds.h)
 *        kosm_host_fuzz fuzz --seed N --seconds S --out DIR [SEED.kdmp|DIR...]
 *        kosm_host_fuzz one --seed N --iter I --out FILE [SEED.kdmp|DIR...]  (the input of a finding;
 *                                                     a directory gives every *.kdmp in it)
 *        kosm_host_fuzz min IN.kdmp OUT.kdmp          the smallest input that still fails alike
 *
 * libkosm_host's decode path fed from files instead of a guest: the helper's
 * own code (kosm_host_start() and its ring thread, encode threads, decode)
 * with a real Metal device, the harness in the places of QEMU and the guest:
 *
 *  - guest RAM: one anonymous range of 5 GiB, guest physical address = offset
 *    in it (the map callback; GUEST regions and blocks, and the pieces of
 *    PAGES ones, as guest_ram.rs gives them); the guest's kernel: it writes
 *    the kernel ring of a kernel block of its own; the guest's processes: it
 *    writes their context rings, and the stream chunks and blobs a dump holds
 *    into their regions (through the helper's own mapping of the region);
 *    the gate slots a QUEUE_WAIT_GATE names are set at once;
 *  - the display: show answers at once (and takes the texture of a surface of
 *    the helper's own as the app would), display does nothing, no mapper;
 *  - commits are encoded but not committed (kh_no_gpu) unless --gpu: no
 *    damaged stream reaches the Mac's GPU.
 *
 * A dump comes from a helper with GUESTHOUSE_KOSM_DUMP set (kosm_host_dump.h).
 * After each input every context it opened is closed, and a context the
 * harness keeps open beside them all along (index 255, the sentinel) must
 * still commit: the helper and every other context carry on.
 *
 * fuzz runs a child (this program, "child") that plays inputs made from the
 * seeds by mutate() with the given seed, iteration by iteration; a crash,
 * sanitizer report, Metal assertion, a wait of more than 10 s (a hang) or a
 * sentinel that does not answer ends the child: the parent keeps the input
 * (find-I.kdmp) and the child's log of it (find-I.log), and starts the next
 * child at the iteration after. `one` remakes an iteration's input.
 *
 * Built by build.sh (address sanitizer), not by Mesa's meson.
 */
#include "../kosm_host_priv.h"
#include "../kosm_host_dump.h"
#include "../kosm_host_pipeline.h"

#include <dirent.h>
#include <errno.h>
#include <mach-o/dyld.h>
#include <fcntl.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <poll.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "mtl_bridge.h"
#include "kk_image_layout.h"

#define RAM_SIZE      (5ull << 30)
#define RAM_INPUTS    (4ull << 30)       /* inputs' guest memory; above it the sentinel */
#define SENT          255u               /* the sentinel's context index */
#define SENT_GPA      RAM_INPUTS
#define WAIT_NS       10000000000ull     /* a wait longer than this is a hang */
#define CHILD_INPUTS  400u               /* a child plays this many, then a new one */

/* ------------------------------------------------------------------------
 * Inputs
 * ------------------------------------------------------------------------ */

struct ev {
   uint32_t type, ctx, region, bytes;
   uint64_t where;
   uint8_t *p;
};

struct input {
   struct ev *e;
   uint32_t n, cap;
   uint32_t kring_size;
   uint8_t **owned;                     /* payloads this input made */
   uint32_t nowned, capowned;
};

static void
fail(const char *what)
{
   fprintf(stderr, "kosm_host_fuzz: %s\n", what);
   exit(2);
}

static void
in_push(struct input *in, const struct ev *e)
{
   if (in->n == in->cap) {
      in->cap = in->cap ? in->cap * 2 : 1024;
      in->e = realloc(in->e, in->cap * sizeof(*in->e));
      if (!in->e)
         fail("out of memory");
   }
   in->e[in->n++] = *e;
}

static uint8_t *
in_own(struct input *in, uint32_t bytes)
{
   if (in->nowned == in->capowned) {
      in->capowned = in->capowned ? in->capowned * 2 : 16;
      in->owned = realloc(in->owned, in->capowned * sizeof(*in->owned));
   }
   uint8_t *p = calloc(1, bytes + 4);
   if (!p || !in->owned)
      fail("out of memory");
   in->owned[in->nowned++] = p;
   return p;
}

static void
in_free(struct input *in)
{
   for (uint32_t i = 0; i < in->nowned; i++)
      free(in->owned[i]);
   free(in->owned);
   free(in->e);
   memset(in, 0, sizeof(*in));
}

/* The whole file stays in memory: events point into it. Files alone: a
 * directory opens as well, a pipe would hold the open. */
static bool
load(const char *path, struct input *in)
{
   memset(in, 0, sizeof(*in));
   int fd = open(path, O_RDONLY | O_NONBLOCK);
   struct stat st;
   if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) ||
       st.st_size < (off_t)sizeof(struct kosm_dump_file)) {
      if (fd >= 0)
         close(fd);
      return false;
   }
   uint8_t *b = malloc(st.st_size);
   if (!b || read(fd, b, st.st_size) != st.st_size) {
      close(fd);
      free(b);
      return false;
   }
   close(fd);
   struct kosm_dump_file f;
   memcpy(&f, b, sizeof(f));
   if (f.magic != KOSM_DUMP_MAGIC || f.version != KOSM_DUMP_VERSION) {
      free(b);
      return false;
   }
   in->kring_size = f.kring_size;
   uint64_t o = sizeof(f);
   while (o + sizeof(struct kosm_dump_event) <= (uint64_t)st.st_size) {
      struct kosm_dump_event d;
      memcpy(&d, b + o, sizeof(d));
      o += sizeof(d);
      if (d.bytes > st.st_size - o)
         break;
      struct ev e = {d.type, d.ctx, d.region, d.bytes, d.where, b + o};
      in_push(in, &e);
      o += (d.bytes + 3u) & ~3u;
   }
   /* the file's bytes are freed with the program */
   return true;
}

static bool
save(const char *path, const struct input *in, uint32_t from, uint32_t to)
{
   FILE *f = fopen(path, "wb");
   if (!f)
      return false;
   struct kosm_dump_file h = {KOSM_DUMP_MAGIC, KOSM_DUMP_VERSION, KOSM_VERSION,
                              in->kring_size};
   fwrite(&h, sizeof(h), 1, f);
   static const uint8_t zeros[4];
   for (uint32_t i = from; i < to && i < in->n; i++) {
      const struct ev *e = &in->e[i];
      struct kosm_dump_event d = {e->type, e->ctx, e->region, e->bytes, e->where};
      fwrite(&d, sizeof(d), 1, f);
      fwrite(e->p, 1, e->bytes, f);
      fwrite(zeros, 1, (4 - (e->bytes & 3)) & 3, f);
   }
   return fclose(f) == 0;
}

/* ------------------------------------------------------------------------
 * The stand-ins: guest RAM, kernel block, callbacks
 * ------------------------------------------------------------------------ */

static uint8_t *ram;
static struct kosm_host *H;
static struct kosm_kernel_block *kb;
static uint8_t *kring;
static uint32_t kring_size;
static uint64_t khead;
static int progress_fd = -1;            /* child: lines to the parent */
static const char *waiting_for = "";
static uint64_t show_seq, surface_free_seq;

struct hctx {
   uint64_t head;                       /* bytes the harness wrote to the ring */
   bool dirty;                          /* written since the last wait */
};
static struct hctx hc[KOSM_MAX_CONTEXTS];

#include "kosm_host_fuzz_callbacks.h"

static uint64_t
now_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}

static void
hang(void)
{
   fprintf(stderr, "FUZZ HANG: waited 10 s for %s\n", waiting_for);
   fflush(stderr);
   if (progress_fd >= 0) {
      dprintf(progress_fd, "H\n");
      for (;;)
         pause(); /* the parent takes the stacks, then kills */
   }
   abort();
}

/* Waits until cond holds; kicks the helper now and then as a doorbell. */
#define WAIT(what, cond)                                                     \
   do {                                                                      \
      waiting_for = (what);                                                  \
      uint64_t t0_ = 0;                                                      \
      for (uint32_t n_ = 0; !(cond); n_++) {                                 \
         if (n_ < 64)                                                        \
            continue;                                                        \
         if (!t0_)                                                           \
            t0_ = now_ns();                                                  \
         if (now_ns() - t0_ > WAIT_NS)                                       \
            hang();                                                          \
         if (n_ % 32 == 0)                                                   \
            kosm_host_kick(H);                                               \
         struct timespec ts_ = {0, 20000};                                   \
         nanosleep(&ts_, NULL);                                              \
      }                                                                      \
   } while (0)

static uint64_t
ld(const uint64_t *p)
{
   return atomic_load_explicit((_Atomic uint64_t *)p, memory_order_acquire);
}

static uint32_t
ld32(const uint32_t *p)
{
   return atomic_load_explicit((_Atomic uint32_t *)p, memory_order_acquire);
}

/* ------------------------------------------------------------------------
 * The kernel ring and the context rings
 * ------------------------------------------------------------------------ */

static void
kput_raw(const void *rec, uint32_t len)
{
   uint32_t idx = (uint32_t)(khead & (kring_size - 1));
   if (len > kring_size - idx) {
      WAIT("kernel ring room", khead - ld(&kb->kring_tail) + (kring_size - idx) <= kring_size);
      *(uint32_t *)(kring + idx) = 0; /* PAD to the end */
      khead += kring_size - idx;
      idx = 0;
   }
   WAIT("kernel ring room", khead - ld(&kb->kring_tail) + len <= kring_size);
   memcpy(kring + idx, rec, len);
   khead += len;
   atomic_store_explicit((_Atomic uint64_t *)&kb->kring_head, khead,
                         memory_order_release);
   kosm_host_kick(H);
   WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
}

/* Ray tracing as a helper has it without a word: from Apple10 on. An older GPU
 * is asked for it, that its tests run there too. always: whatever the
 * environment says. */
static void
rt_environment(bool always)
{
   if (always)
      unsetenv("KK_KOSM_RAY_QUERY");
   id dev = (id)mtl_device_create();
   if (!dev)
      fail("no Metal device");
   if (!((BOOL (*)(id, SEL, long))objc_msgSend)(dev, sel_registerName("supportsFamily:"), 1010))
      setenv("KK_KOSM_RAY_QUERY", "1", 0);
   mtl_release(dev);
}

static struct kh_ctx *
ctx_of(uint32_t i)
{
   return i < KOSM_MAX_CONTEXTS ? H->ctx[i] : NULL;
}

static bool
ctx_dead(struct kh_ctx *c)
{
   return !c || (atomic_load(&c->refused) && ld32(&c->hdr->state) == KOSM_STATE_REFUSED);
}

/* every record written so far decoded (ring_tail), or the context refused */
static void
ctx_read(uint32_t i)
{
   struct kh_ctx *c = ctx_of(i);
   if (!c || !hc[i].dirty)
      return;
   WAIT("ring_tail", ctx_dead(c) || ld(&c->hdr->ring_tail) == hc[i].head);
}

/* and its streams encoded (consumed) */
static void
ctx_consumed(uint32_t i)
{
   struct kh_ctx *c = ctx_of(i);
   if (!c || !hc[i].dirty)
      return;
   WAIT("consumed", ctx_dead(c) || ld(&c->hdr->consumed) == hc[i].head);
   hc[i].dirty = false;
}

static void
all_quiet(void)
{
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++)
      ctx_consumed(i);
}

/* A ring record as the process writes it: PAD to the end when it does not
 * fit, wait for room, publish the head. */
static void
rput(uint32_t i, const void *rec, uint32_t len)
{
   struct kh_ctx *c = ctx_of(i);
   if (ctx_dead(c) || len > c->ring_size)
      return;
   uint8_t *ring = c->block + c->ring_offset;
   const uint32_t rs = c->ring_size;
   uint64_t head = hc[i].head;
   uint32_t idx = (uint32_t)(head & (rs - 1));
   if (len > rs - idx) {
      WAIT("ring room", ctx_dead(c) || head - ld(&c->hdr->ring_tail) + (rs - idx) <= rs);
      if (ctx_dead(c))
         return;
      *(uint32_t *)(ring + idx) = 0;
      head += rs - idx;
      idx = 0;
   }
   WAIT("ring room", ctx_dead(c) || head - ld(&c->hdr->ring_tail) + len <= rs);
   if (ctx_dead(c))
      return;
   memcpy(ring + idx, rec, len);
   head += len;
   hc[i].head = head;
   hc[i].dirty = true;
   atomic_store_explicit((_Atomic uint64_t *)&c->hdr->ring_head, head,
                         memory_order_release);
   kosm_host_kick(H);
   /* the kernel's gate, set at once: no encode thread waits on it for good */
   const uint32_t *w = rec;
   if (len >= 16 && kosm_hdr_op(w[0]) == KOSM_OP_QUEUE_WAIT_GATE &&
       w[1] < c->events_count) {
      _Atomic uint64_t *slot = (_Atomic uint64_t *)(c->block + c->events_offset) + w[1];
      const uint64_t v = (uint64_t)w[2] | (uint64_t)w[3] << 32;
      uint64_t old = atomic_load(slot);
      while (old < v && !atomic_compare_exchange_weak(slot, &old, v))
         ;
   }
}

/* bytes into a context's region, through the helper's mapping of it */
static void
region_write(uint32_t i, uint32_t region, uint64_t offset, const void *p,
             uint32_t bytes)
{
   struct kh_ctx *c = ctx_of(i);
   if (ctx_dead(c))
      return;
   struct kh_region *r = kh_region_get(c, region);
   if (!r || !r->ptr || offset > r->size || bytes > r->size - offset)
      return;
   memcpy(r->ptr + offset, p, bytes);
}

static uint32_t surfaces[64], nsurfaces;

/* Where the process's line (ring_head) of the block of a K_CTX_OPEN lies in
 * guest RAM, or NULL. */
static uint8_t *
block_line(const struct kosm_k_ctx_open *o)
{
   uint64_t gpa = kosm_u64_get(o->gpa);
   if (o->kind == KOSM_REGION_PAGES) {
      struct kosm_region_piece first;
      if (gpa > RAM_INPUTS - sizeof(first))
         return NULL;
      memcpy(&first, ram + gpa, sizeof(first));
      gpa = kosm_u64_get(first.gpa);
   }
   if (gpa > RAM_INPUTS - sizeof(struct kosm_ctx_header))
      return NULL;
   return ram + gpa + offsetof(struct kosm_ctx_header, ring_head);
}

static void
kput(const struct ev *e)
{
   if (e->bytes < 4 || e->bytes > 1020 || (e->bytes & 3))
      return;
   uint32_t rec[256];
   memcpy(rec, e->p, e->bytes);
   const uint32_t op = kosm_hdr_op(rec[0]), arg = kosm_hdr_arg(rec[0]);
   /* the kernel's own numbers are the kernel's: its header and lengths, the
    * sentinel's index, and the seqs it counts from 1 since the helper
    * started, are kept right */
   if (kosm_hdr_words(rec[0]) * 4 != e->bytes)
      return;
   if (op >= KOSM_OP_K_CTX_OPEN && op <= KOSM_OP_K_REGION_FREE && arg == SENT)
      return;
   if (op == KOSM_OP_K_SHOW &&
       (e->bytes == sizeof(struct kosm_k_show) ||
        e->bytes == sizeof(struct kosm_k_show_wait))) {
      struct kosm_k_show *s = (void *)rec;
      s->seq.lo = (uint32_t)++show_seq;
      s->seq.hi = (uint32_t)(show_seq >> 32);
   }
   if (op == KOSM_OP_K_SURFACE_FREE && e->bytes == sizeof(struct kosm_k_surface_free)) {
      struct kosm_k_surface_free *s = (void *)rec;
      s->free_seq.lo = (uint32_t)++surface_free_seq;
      s->free_seq.hi = (uint32_t)(surface_free_seq >> 32);
      for (uint32_t k = 0; k < nsurfaces; k++)
         if (surfaces[k] == s->surface)
            surfaces[k] = surfaces[--nsurfaces];
   }
   if (op == KOSM_OP_K_SURFACE_NEW && e->bytes == sizeof(struct kosm_k_surface_new) &&
       nsurfaces < 64)
      surfaces[nsurfaces++] = ((struct kosm_k_surface_new *)rec)->surface;
   /* a region is freed only after the records that name it were read */
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++)
      ctx_read(i);
   if (op == KOSM_OP_K_CTX_OPEN && arg < KOSM_MAX_CONTEXTS) {
      all_quiet();
      hc[arg].head = 0;
      hc[arg].dirty = false;
      if (e->bytes == sizeof(struct kosm_k_ctx_open)) {
         open_ctx = arg;
         open_line = block_line((const void *)rec);
      }
   }
   kput_raw(rec, e->bytes);
   open_line = NULL; /* the record was read: the helper maps no more for it */
}

/* ------------------------------------------------------------------------
 * The sentinel: a context of its own, open all along
 * ------------------------------------------------------------------------ */

static uint64_t sent_commits;

static void
sentinel_open(void)
{
   struct kosm_k_ctx_open o = {0};
   o.hdr = KOSM_OP_K_CTX_OPEN | KOSM_WORDS(o) << 8 | SENT << 16;
   o.version = KOSM_VERSION;
   o.gpa.lo = (uint32_t)SENT_GPA;
   o.gpa.hi = (uint32_t)(SENT_GPA >> 32);
   o.size = 1u << 20;
   o.pid = 1;
   o.open_serial = 1;
   o.queues = 1;
   o.ring_offset = 64u << 10;
   o.ring_size = 64u << 10;
   o.compl_offset = 128u << 10;
   o.compl_count = 64;
   o.values_offset = 192u << 10;
   o.values_count = 1024;
   o.events_offset = 448u << 10;
   o.events_count = 64;
   o.regions_offset = 512u << 10;
   o.regions_count = 16;
   o.kind = KOSM_REGION_GUEST;
   kput_raw(&o, sizeof(o));
   if (!H->ctx[SENT])
      fail("the sentinel's context was refused");
   struct kosm_k_region_new r = {0};
   r.hdr = KOSM_OP_K_REGION_NEW | KOSM_WORDS(r) << 8 | SENT << 16;
   r.region = 1;
   r.serial = 1;
   r.kind = KOSM_REGION_GUEST;
   r.flags = KOSM_REGION_STREAMS;
   r.size = 64u << 10;
   r.where.lo = (uint32_t)(SENT_GPA + (1u << 20));
   r.where.hi = (uint32_t)((SENT_GPA + (1u << 20)) >> 32);
   kput_raw(&r, sizeof(r));
   uint32_t stream[3] = {KOSM_OP_S_BEGIN | 2u << 8, 0, KOSM_OP_S_END | 1u << 8};
   region_write(SENT, 1, 0, stream, sizeof(stream));
   if (!kh_region_get(H->ctx[SENT], 1))
      fail("the sentinel's region was refused");
}

/* One empty command buffer through the sentinel: false if it is refused or
 * does not complete. */
static bool
sentinel_ok(void)
{
   struct kh_ctx *c = H->ctx[SENT];
   if (ctx_dead(c))
      return false;
   sent_commits++;
   uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, (uint32_t)sent_commits,
                      (uint32_t)(sent_commits >> 32), 1, 0};
   rput(SENT, rec, sizeof(rec));
   waiting_for = "the sentinel's commit";
   WAIT("the sentinel's commit",
        ctx_dead(c) || ld(&c->hdr->completed[0]) >= sent_commits);
   ctx_consumed(SENT);
   return !ctx_dead(c) && ld32(&c->hdr->state) == KOSM_STATE_OK;
}

static uint64_t
rnd(uint64_t *s)
{
   uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
   z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
   z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
   return z ^ (z >> 31);
}

static uint32_t
below(uint64_t *s, uint32_t n)
{
   return n ? (uint32_t)(rnd(s) % n) : 0;
}

static void ctx_open_rec(struct kosm_k_ctx_open *o, uint32_t index, uint64_t gpa, uint32_t serial);
static void region_rec(struct kosm_k_region_new *r, uint32_t index, uint32_t id, uint64_t gpa,
                       uint32_t bytes);
#include "kosm_host_seeds.h"

/* ------------------------------------------------------------------------
 * Playing an input
 * ------------------------------------------------------------------------ */

static _Atomic uint64_t fuzz_ctx_unmaps[KOSM_MAX_CONTEXTS];

static void
unmap_cb(void *user, uint32_t ctx, uint32_t region, void *ptr, uint64_t size)
{
   (void)user;
   (void)ptr;
   (void)size;
   if (region == 0 && ctx < KOSM_MAX_CONTEXTS)
      atomic_fetch_add_explicit(&fuzz_ctx_unmaps[ctx], 1, memory_order_release);
}

static void
start_helper(bool gpu)
{
   ram = mmap(NULL, RAM_SIZE, PROT_READ | PROT_WRITE,
              MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
   if (ram == MAP_FAILED)
      fail("no room for guest RAM");
   const uint64_t kb_size = 1u << 20;
   void *dp = NULL, *k = NULL;
   if (posix_memalign(&dp, KOSM_HOST_PAGE, KOSM_HOST_PAGE) ||
       posix_memalign(&k, KOSM_HOST_PAGE, kb_size))
      fail("out of memory");
   memset(dp, 0, KOSM_HOST_PAGE);
   memset(k, 0, kb_size);
   kb = k;
   kring_size = 64u << 10;
   kb->kring_offset = (uint32_t)(kb_size - kring_size);
   kb->kring_size = kring_size;
   kring = (uint8_t *)kb + kb->kring_offset;

   /* the switches from the environment, never a file of the user's */
   if (setenv("GUESTHOUSE_KOSM_NO_SWITCH_FILES", "1", 1))
      fail("cannot disable the helper's switch files");
   setenv("GUESTHOUSE_KOSM_LATE_BARRIER", "1", 0);
   setenv("GUESTHOUSE_KOSM_BARRIER_STAGES", "1", 0);
   setenv("GUESTHOUSE_KOSM_AHEAD", "128", 0);
   setenv("GUESTHOUSE_KOSM_CLOSE_INLINE", "0", 0);
   unsetenv("GUESTHOUSE_KOSM_DUMP");
   kh_no_gpu = !gpu;

   struct kosm_host_config cfg = {0};
   cfg.struct_size = sizeof(cfg);
   cfg.abi = KOSM_HOST_ABI;
   cfg.device_page = dp;
   cfg.kernel_block = kb;
   cfg.kernel_block_size = kb_size;
   cfg.doorbell_fd = -1;
   cfg.helper_epoch = 1;
   cfg.map = map_cb;
   cfg.unmap = unmap_cb;
   cfg.raise_irq = irq_cb;
   cfg.log = log_cb;
   cfg.log_level = log_level;
   cfg.archive_path = "";
   cfg.show = show_cb;
   cfg.display = display_cb;
   H = kosm_host_start(&cfg);
   if (!H)
      fail("kosm_host_start failed");
   sentinel_open();
   if (!sentinel_ok())
      fail("the sentinel does not commit");
}

struct outcome {
   uint32_t contexts, refused, records;
   bool sentinel;
};

static struct outcome
play(const struct input *in, uint32_t from, uint32_t to)
{
   struct outcome out = {0};
   uint64_t refused0 = atomic_load(&H->st.refused);
   for (uint32_t k = from; k < to && k < in->n; k++) {
      const struct ev *e = &in->e[k];
      switch (e->type) {
      case KOSM_DUMP_G:
         if (e->where < RAM_INPUTS && e->bytes <= RAM_INPUTS - e->where)
            memcpy(ram + e->where, e->p, e->bytes);
         break;
      case KOSM_DUMP_K:
         if (e->bytes >= 4 && kosm_hdr_op(*(uint32_t *)e->p) == KOSM_OP_K_CTX_OPEN)
            out.contexts++;
         kput(e);
         break;
      case KOSM_DUMP_S:
      case KOSM_DUMP_B:
         /* the guest writes a chunk again only after consumed passed it, and
          * into a region only once its slot says it is there */
         ctx_consumed(e->ctx);
         WAIT("regions mapped", ctx_dead(ctx_of(e->ctx)) ||
                                !*(struct kh_map_job *volatile *)&ctx_of(e->ctx)->maps);
         region_write(e->ctx, e->region, e->where, marks_resolve(e->ctx, e->p, e->bytes),
                      e->bytes);
         break;
      case KOSM_DUMP_W:
         ctx_consumed(e->ctx);
         break;
      case KOSM_DUMP_R:
         if (e->bytes >= 4 && e->bytes <= 1020 && !(e->bytes & 3) &&
             e->ctx < KOSM_MAX_CONTEXTS && e->ctx != SENT) {
            rput(e->ctx, e->p, e->bytes);
            out.records++;
            /* a few records a batch, as the guest publishes */
            if (out.records % 16 == 0)
               ctx_read(e->ctx);
         }
         break;
      }
   }
   /* the end: every context the input opened is closed, its surfaces freed */
   all_quiet();
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++) {
      if (i == SENT || !H->ctx[i])
         continue;
      struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | i << 16,
                                    H->ctx[i]->open_serial};
      kput_raw(&cl, sizeof(cl));
      WAIT("closed", !H->ctx[i] && ld32(&kb->ctx[i].closed) == cl.open_serial);
   }
   while (nsurfaces) {
      struct kosm_k_surface_free f = {KOSM_OP_K_SURFACE_FREE | 4u << 8,
                                      surfaces[--nsurfaces]};
      f.free_seq.lo = (uint32_t)++surface_free_seq;
      f.free_seq.hi = (uint32_t)(surface_free_seq >> 32);
      kput_raw(&f, sizeof(f));
   }
   out.refused = (uint32_t)(atomic_load(&H->st.refused) - refused0);
   out.sentinel = sentinel_ok();
   /* the inputs' guest memory as new: nothing of one input in the next */
   if (mmap(ram, RAM_INPUTS, PROT_READ | PROT_WRITE,
            MAP_ANON | MAP_PRIVATE | MAP_NORESERVE | MAP_FIXED, -1, 0) != ram)
      fail("guest RAM not renewed");
   return out;
}

/* ------------------------------------------------------------------------
 * The mutator: knows records, streams and the dump's events
 * ------------------------------------------------------------------------ */

static const uint32_t interesting[] = {
   0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256, 1023,
   1024, 2048, 4095, 4096, 16383, 16384, 16385, 65535, 65536, 65537,
   (1u << 20) - 1, 1u << 20, (1u << 20) + 1, 0x7fffffffu, 0x80000000u,
   0xfffffff0u, 0xfffffffeu, 0xffffffffu,
};

struct pool {
   uint32_t live[4096], nlive;          /* ids made */
   uint32_t dead[4096], ndead;          /* ids destroyed */
};

static void
pool_scan(struct pool *pl, const struct input *in, uint32_t to)
{
   memset(pl, 0, sizeof(*pl));
   for (uint32_t k = 0; k < to && k < in->n; k++) {
      const struct ev *e = &in->e[k];
      if (e->type != KOSM_DUMP_R || e->bytes < 8)
         continue;
      const uint32_t *w = (const uint32_t *)e->p;
      const uint32_t op = kosm_hdr_op(w[0]);
      if (((op >= KOSM_OP_CREATE_TEXTURE && op <= KOSM_OP_CREATE_COUNTER_HEAP) ||
           op == KOSM_OP_CREATE_AS || op == KOSM_OP_CREATE_AS2 || op == KOSM_OP_CREATE_HEAP ||
           op == KOSM_OP_CREATE_BUFFER || op == KOSM_OP_CREATE_MESH_PIPELINE) &&
          pl->nlive < 4096)
         pl->live[pl->nlive++] = w[1];
      if (op == KOSM_OP_DESTROY)
         for (uint32_t i = 1; i < e->bytes / 4 && pl->ndead < 4096; i++)
            pl->dead[pl->ndead++] = w[i];
   }
}

static uint32_t
word_value(uint64_t *s, const struct pool *pl, uint32_t old)
{
   switch (below(s, 8)) {
   case 0:
   case 1:
      return interesting[below(s, sizeof(interesting) / 4)];
   case 2:
      return old + 1;
   case 3:
      return old - 1;
   case 4:
      return pl->nlive ? pl->live[below(s, pl->nlive)] : old ^ 1;
   case 5:
      return pl->ndead ? pl->dead[below(s, pl->ndead)] : 0xfffff;
   case 6:
      return old ^ (1u << below(s, 32));
   default:
      return (uint32_t)rnd(s);
   }
}

/* a copy of event k's payload, room for extra more bytes */
static uint8_t *
own_payload(struct input *in, uint32_t k, uint32_t extra)
{
   struct ev *e = &in->e[k];
   uint8_t *p = in_own(in, e->bytes + extra);
   memcpy(p, e->p, e->bytes);
   e->p = p;
   return p;
}

static const uint8_t stream_ops[] = {
   0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x50, 0x51, 0x52,
   0x53, 0x58, 0x59, 0x5a, 0x5b, 0x5c, 0x5d, 0x5e, 0x5f, 0x60, 0x61, 0x62,
   0x68, 0x69, 0x6a, 0x6b, 0x6c, 0x6d, 0x6e, 0x70, 0x71, 0x72, 0x73, 0x74,
   0x75, 0x76, 0x77, 0x78, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x8e, 0x8f,
   /* timestamps, mesh draws and ranges, acceleration structures */
   0x49, 0x64, 0x79, 0x89, 0x8a, 0x8b, 0x8c, 0x8d, 0x7a, 0x7b, 0x7c, 0x7d, 0x7e,
};
/* beside 0x00 to 0x1f */
static const uint8_t ring_ops[] = {0x80, 0x81, 0x88, 0x97, 0x0c, 0x0d, 0x0e, 0x0f};

/* One record at p (words of it): a field, its header, or bits. */
static void
mutate_record(uint64_t *s, const struct pool *pl, uint32_t *w, uint32_t words,
              bool stream)
{
   switch (below(s, 10)) {
   case 0: { /* arg */
      static const uint16_t args[] = {0, 1, 2, 3, 4, 15, 16, 17, 250, 251, 255,
                                      256, 0x7fff, 0x8000, 0xffff};
      uint32_t a = below(s, 2) ? args[below(s, sizeof(args) / 2)]
                               : (uint32_t)below(s, 65536);
      w[0] = (w[0] & 0xffffu) | a << 16;
      break;
   }
   case 1: /* op */
      w[0] = (w[0] & ~0xffu) |
             (stream ? stream_ops[below(s, sizeof(stream_ops))]
                     : below(s, 4) ? below(s, 0x20) : ring_ops[below(s, sizeof(ring_ops))]);
      break;
   case 2: { /* length word against the bytes */
      static const int d[] = {-2, -1, 1, 2, 8};
      int nw = below(s, 4) ? (int)words + d[below(s, 5)] : (int)below(s, 256);
      if (nw < 0)
         nw = 0;
      if (nw > 255)
         nw = 255;
      w[0] = (w[0] & ~0xff00u) | (uint32_t)nw << 8;
      break;
   }
   case 3:
   case 4: /* bits */
      for (uint32_t n = 1 + below(s, 4); n; n--)
         w[below(s, words)] ^= 1u << below(s, 32);
      break;
   default: /* a field */
      if (words > 1) {
         uint32_t i = 1 + below(s, words - 1);
         w[i] = word_value(s, pl, w[i]);
      } else {
         w[0] ^= 1u << (16 + below(s, 16));
      }
   }
}

/* the records of a stream chunk: their word offsets */
static uint32_t
chunk_records(const uint8_t *p, uint32_t bytes, uint32_t *at, uint32_t most)
{
   uint32_t n = 0, o = 0;
   while (o + 4 <= bytes && n < most) {
      uint32_t h;
      memcpy(&h, p + o, 4);
      uint32_t words = kosm_hdr_words(h);
      if (!words || o + words * 4 > bytes)
         break;
      at[n++] = o;
      o += words * 4;
   }
   return n;
}

static void
mutate_chunk(uint64_t *s, const struct pool *pl, struct input *in, uint32_t k)
{
   struct ev *e = &in->e[k];
   static uint32_t at[16384];
   const uint32_t n = chunk_records(e->p, e->bytes, at, 16384);
   if (!n)
      return;
   const uint32_t j = below(s, n);
   const uint32_t o = at[j];
   uint32_t h;
   memcpy(&h, e->p + o, 4);
   const uint32_t words = kosm_hdr_words(h);
   switch (below(s, 15)) {
   case 12:
   case 13:
   case 14: { /* a mesh or acceleration structure record more, or in its place */
      uint32_t made[32];
      const uint32_t n2 = made_record(s, made);
      const bool more = n2 != words || below(s, 2);
      uint8_t *p = own_payload(in, k, n2 * 4);
      if (more) {
         memmove(p + o + n2 * 4, p + o, e->bytes - o);
         e->bytes += n2 * 4;
      }
      memcpy(p + o, made, n2 * 4);
      if (below(s, 3) == 0)
         mutate_record(s, pl, (uint32_t *)(p + o), n2, true);
      break;
   }
   case 0: /* cut: the rest of the chunk is whatever the region held */
      e->bytes = o + 4 * below(s, words + 1);
      break;
   case 1: { /* a record out */
      uint8_t *p = own_payload(in, k, 0);
      memmove(p + o, p + o + words * 4, e->bytes - o - words * 4);
      e->bytes -= words * 4;
      break;
   }
   case 2: { /* a record twice */
      uint8_t *p = own_payload(in, k, words * 4);
      memmove(p + o + words * 4, p + o, e->bytes - o);
      e->bytes += words * 4;
      break;
   }
   case 3: { /* a jump: to the chunk's start, out of the region, nowhere */
      if (words < 3)
         break;
      uint32_t *w = (uint32_t *)(own_payload(in, k, 0) + o);
      w[0] = KOSM_OP_S_JUMP | 3u << 8;
      w[1] = below(s, 2) ? e->region : word_value(s, pl, e->region);
      w[2] = below(s, 2) ? (uint32_t)e->where : word_value(s, pl, (uint32_t)e->where);
      break;
   }
   case 4: { /* an early end */
      uint32_t *w = (uint32_t *)(own_payload(in, k, 0) + o);
      w[0] = (below(s, 2) ? KOSM_OP_S_END : KOSM_OP_S_END_ENCODER) | 1u << 8;
      for (uint32_t i = 1; i < words; i++)
         w[i] = 0;
      if (words > 1)
         w[1] = KOSM_OP_PAD | (words - 1) << 8;
      break;
   }
   case 5: { /* two records change places */
      const uint32_t j2 = below(s, n);
      uint32_t h2;
      memcpy(&h2, e->p + at[j2], 4);
      if (j2 == j || kosm_hdr_words(h2) != words)
         break;
      uint8_t *p = own_payload(in, k, 0);
      uint32_t tmp[256];
      memcpy(tmp, p + o, words * 4);
      memcpy(p + o, p + at[j2], words * 4);
      memcpy(p + at[j2], tmp, words * 4);
      break;
   }
   default:
      mutate_record(s, pl, (uint32_t *)(own_payload(in, k, 0) + o), words, true);
   }
}

/* The input of iteration iter: a seed's events up to a point, mutated there,
 * and a few hundred events after it. */
static void
mutate(struct input *out, const struct input *seeds, uint32_t nseeds,
       uint64_t seed, uint64_t iter)
{
   uint64_t s = seed * 0x2545f4914f6cdd1dull ^ (iter + 1) * 0x9e3779b97f4a7c15ull;
   rnd(&s);
   /* the made ones are the last: a third of the inputs, or all there are */
   const bool made = nseeds == SEEDS_MADE || below(&s, 3) == 0;
   const struct input *in = made ? &seeds[nseeds - 1 - below(&s, SEEDS_MADE)]
                                 : &seeds[below(&s, nseeds - SEEDS_MADE)];
   memset(out, 0, sizeof(*out));
   out->kring_size = in->kring_size;
   if (!in->n)
      return;
   /* the point: mostly a ring record or a chunk */
   uint32_t p = below(&s, in->n);
   const uint32_t want = below(&s, 100);
   const uint32_t type = made ? (want < 25 ? KOSM_DUMP_R : want < 70 ? KOSM_DUMP_S
                                 : want < 73 ? KOSM_DUMP_K : KOSM_DUMP_B)
                       : want < 50 ? KOSM_DUMP_R : want < 90 ? KOSM_DUMP_S
                       : want < 97 ? KOSM_DUMP_K : KOSM_DUMP_B;
   for (uint32_t t = 0; t < in->n && in->e[p].type != type; t++)
      p = (p + 1) % in->n;
   const uint32_t tail = 20 + below(&s, 400);
   uint32_t end = p + tail < in->n ? p + tail : in->n;
   for (uint32_t k = 0; k < end; k++)
      in_push(out, &in->e[k]);
   struct pool *pl = malloc(sizeof(*pl));
   pool_scan(pl, in, end);

   for (uint32_t m = 1 + below(&s, 3); m; m--) {
      if (p >= out->n)
         break;
      struct ev *e = &out->e[p];
      const uint32_t how = below(&s, 100);
      if (how < 8 && out->n > p + 1) { /* out of order: with one of the next */
         uint32_t q = p + 1 + below(&s, out->n - p - 1 < 30 ? out->n - p - 1 : 30);
         struct ev t = out->e[p];
         out->e[p] = out->e[q];
         out->e[q] = t;
      } else if (how < 12) { /* this event left out */
         memmove(&out->e[p], &out->e[p + 1], (out->n - p - 1) * sizeof(*e));
         out->n--;
      } else if (how < 16) { /* twice */
         struct ev t = *e;
         in_push(out, &t);
         memmove(&out->e[p + 1], &out->e[p], (out->n - p - 1) * sizeof(*e));
      } else if (how < 19) { /* the end comes here */
         out->n = p + 1;
      } else if (e->type == KOSM_DUMP_S) {
         mutate_chunk(&s, pl, out, p);
      } else if (e->type == KOSM_DUMP_R && e->bytes >= 4) {
         const uint32_t words = e->bytes / 4;
         const uint32_t how2 = below(&s, 10);
         if (how2 == 0 && words > 1) { /* shorter, header to match */
            e->bytes -= 4 * (1 + below(&s, words - 1));
            uint32_t *w = (uint32_t *)own_payload(out, p, 0);
            w[0] = (w[0] & ~0xff00u) | (e->bytes / 4) << 8;
         } else if (how2 == 1 && words < 250) { /* longer, header to match */
            const uint32_t add = 1 + below(&s, 4);
            uint32_t *w = (uint32_t *)own_payload(out, p, add * 4);
            for (uint32_t i = 0; i < add; i++)
               w[words + i] = word_value(&s, pl, 0);
            e->bytes += add * 4;
            w[0] = (w[0] & ~0xff00u) | (e->bytes / 4) << 8;
         } else {
            mutate_record(&s, pl, (uint32_t *)own_payload(out, p, 0), words, false);
         }
      } else if (e->type == KOSM_DUMP_K && e->bytes > 4) {
         uint32_t *w = (uint32_t *)own_payload(out, p, 0);
         uint32_t i = 1 + below(&s, e->bytes / 4 - 1);
         w[i] = word_value(&s, pl, w[i]);
      } else if (e->type == KOSM_DUMP_B && e->bytes) {
         uint8_t *b = own_payload(out, p, 0);
         if (below(&s, 4) == 0) {
            e->bytes = below(&s, e->bytes);
         } else if (made && e->bytes >= 4) { /* words: geometries, instances, counts */
            uint32_t *w = (uint32_t *)b;
            for (uint32_t n = 1 + below(&s, 3); n; n--) {
               const uint32_t i = below(&s, e->bytes / 4);
               w[i] = word_value(&s, pl, w[i]);
            }
         } else
            for (uint32_t n = 1 + below(&s, 16); n; n--)
               b[below(&s, e->bytes)] ^= 1u << below(&s, 8);
      }
      /* the next mutation near this one */
      p += below(&s, 4);
   }
   free(pl);
}

/* ------------------------------------------------------------------------
 * Commands
 * ------------------------------------------------------------------------ */

static int
cmd_run(int argc, char **argv)
{
   bool gpu = false;
   int i = 0;
   if (i < argc && !strcmp(argv[i], "--gpu")) {
      gpu = true;
      i++;
   }
   rt_environment(false);
   start_helper(gpu);
   int bad = 0;
   for (; i < argc; i++) {
      struct input in;
      if (!load(argv[i], &in)) {
         fprintf(stderr, "%s: not a dump\n", argv[i]);
         bad = 1;
         continue;
      }
      uint64_t t0 = now_ns();
      struct outcome o = play(&in, 0, in.n);
      printf("%s: %u events, %u ring records, %u contexts, %u refused, "
             "sentinel %s, %.2f s\n", argv[i], in.n, o.records, o.contexts,
             o.refused, o.sentinel ? "ok" : "LOST", (now_ns() - t0) / 1e9);
      fflush(stdout);
      if (!o.sentinel)
         bad = 1;
   }
   kosm_host_stop(H);
   return bad;
}

/* the seeds: each context's life in a file of its own (its kernel records,
 * the G events before them, its ring records and memory, a W before each
 * DESTROY and K_REGION_FREE); the display's
 * kernel records (shows, surfaces, cursor) go with every seed's life they
 * fall into */
static int
cmd_split(int argc, char **argv)
{
   if (argc != 2)
      fail("split DUMP OUTDIR");
   struct input in;
   if (!load(argv[0], &in))
      fail("not a dump");
   mkdir(argv[1], 0755);
   int64_t open_at[KOSM_MAX_CONTEXTS];
   uint32_t lives = 0;
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++)
      open_at[i] = -1;
   for (uint32_t k = 0; k < in.n; k++) {
      const struct ev *e = &in.e[k];
      if (e->type != KOSM_DUMP_K || e->bytes < 4)
         continue;
      const uint32_t h = *(const uint32_t *)e->p;
      const uint32_t op = kosm_hdr_op(h), arg = kosm_hdr_arg(h);
      if (op == KOSM_OP_K_CTX_OPEN && arg < KOSM_MAX_CONTEXTS) {
         open_at[arg] = k;
         /* its G events lie just before it */
         while (open_at[arg] > 0 && in.e[open_at[arg] - 1].type == KOSM_DUMP_G)
            open_at[arg]--;
      }
      if (op != KOSM_OP_K_CTX_CLOSE || arg >= KOSM_MAX_CONTEXTS || open_at[arg] < 0)
         continue;
      /* the life [open_at, k] of context arg */
      struct input life = {0};
      life.kring_size = in.kring_size;
      uint32_t records = 0;
      for (uint32_t j = (uint32_t)open_at[arg]; j <= k; j++) {
         const struct ev *x = &in.e[j];
         bool mine = false;
         if (x->type == KOSM_DUMP_K && x->bytes >= 4) {
            const uint32_t xh = *(const uint32_t *)x->p;
            const uint32_t xop = kosm_hdr_op(xh);
            mine = xop > KOSM_OP_K_REGION_FREE || kosm_hdr_arg(xh) == arg;
         } else if (x->type == KOSM_DUMP_G) {
            /* with the kernel record after it */
            uint32_t y = j;
            while (y <= k && in.e[y].type == KOSM_DUMP_G)
               y++;
            if (y <= k && in.e[y].bytes >= 4) {
               const uint32_t yh = *(const uint32_t *)in.e[y].p;
               mine = kosm_hdr_op(yh) > KOSM_OP_K_REGION_FREE || kosm_hdr_arg(yh) == arg;
            }
         } else {
            mine = x->ctx == arg;
            records += mine && x->type == KOSM_DUMP_R;
         }
         /* the guest destroys and frees what its completed work used */
         if (mine && (x->type == KOSM_DUMP_R || x->type == KOSM_DUMP_K) &&
             x->bytes >= 4 &&
             kosm_hdr_op(*(const uint32_t *)x->p) ==
                (x->type == KOSM_DUMP_R ? KOSM_OP_DESTROY : KOSM_OP_K_REGION_FREE)) {
            struct ev w = {KOSM_DUMP_W, arg, 0, 0, 0, x->p};
            in_push(&life, &w);
         }
         if (mine)
            in_push(&life, x);
      }
      if (records) {
         char path[1024];
         snprintf(path, sizeof(path), "%s/ctx%u-%u.kdmp", argv[1], arg, lives++);
         save(path, &life, 0, life.n);
         printf("%s: %u events, %u ring records\n", path, life.n, records);
      }
      in_free(&life);
      open_at[arg] = -1;
   }
   return 0;
}

static void
seed_fail(const char *path, const char *why)
{
   fprintf(stderr, "kosm_host_fuzz: %s: %s\n", path, why);
   exit(2);
}

static int
is_dump(const struct dirent *d)
{
   const size_t n = strlen(d->d_name);
   return d->d_name[0] != '.' && n > 5 && !strcmp(d->d_name + n - 5, ".kdmp");
}

static int
by_name(const struct dirent **a, const struct dirent **b)
{
   return strcmp((*a)->d_name, (*b)->d_name); /* bytes, whatever the locale */
}

/* The dumps the arguments name, a directory for all *.kdmp in it by name, and
 * those made here. An iteration's input depends on every seed and their
 * order: what cannot be loaded ends the program, in the parent as in a child. */
static void
load_seeds(int argc, char **argv, struct input **seeds, uint32_t *nseeds)
{
   size_t room = (size_t)argc + SEEDS_MADE;
   *seeds = calloc(room, sizeof(**seeds));
   *nseeds = 0;
   if (!*seeds)
      fail("out of memory");
   for (int i = 0; i < argc; i++) {
      struct stat st;
      if (stat(argv[i], &st))
         seed_fail(argv[i], strerror(errno));
      if (!S_ISDIR(st.st_mode)) {
         if (!load(argv[i], &(*seeds)[*nseeds]))
            seed_fail(argv[i], "not a dump");
         (*nseeds)++;
         continue;
      }
      struct dirent **names = NULL;
      const int n = scandir(argv[i], &names, is_dump, by_name);
      if (n < 0)
         seed_fail(argv[i], strerror(errno));
      if (!n)
         seed_fail(argv[i], "no *.kdmp in this directory");
      room += (size_t)n;
      *seeds = realloc(*seeds, room * sizeof(**seeds));
      if (!*seeds)
         fail("out of memory");
      for (int k = 0; k < n; k++) {
         char path[2048];
         if (snprintf(path, sizeof(path), "%s/%s", argv[i], names[k]->d_name) >= (int)sizeof(path))
            seed_fail(argv[i], "a path too long");
         if (!load(path, &(*seeds)[*nseeds]))
            seed_fail(path, "not a dump");
         (*nseeds)++;
         free(names[k]);
      }
      free(names);
   }
   for (uint32_t i = 0; i < SEEDS_MADE; i++) {
      struct sb *b = seed_made(i);     /* the same in every process */
      (*seeds)[(*nseeds)++] = b->in;   /* its bytes go with the program */
      free(b);
   }
}

/* the child: iterations from..from+count, a line to the parent before and
 * after each */
static int
cmd_child(int argc, char **argv)
{
   if (argc < 3)
      fail("child SEED FROM COUNT SEEDS...");
   const uint64_t seed = strtoull(argv[0], NULL, 0);
   const uint64_t from = strtoull(argv[1], NULL, 0);
   const uint64_t count = strtoull(argv[2], NULL, 0);
   struct input *seeds;
   uint32_t nseeds;
   load_seeds(argc - 3, argv + 3, &seeds, &nseeds);
   progress_fd = 3;
   rt_environment(false);
   start_helper(false);
   for (uint64_t i = from; i < from + count; i++) {
      struct input in;
      mutate(&in, seeds, nseeds, seed, i);
      fprintf(stderr, "INPUT %llu\n", (unsigned long long)i);
      dprintf(progress_fd, "B %llu\n", (unsigned long long)i);
      struct outcome o = play(&in, 0, in.n);
      if (!o.sentinel) {
         fprintf(stderr, "FUZZ SENTINEL: the sentinel context does not commit\n");
         dprintf(progress_fd, "S %llu\n", (unsigned long long)i);
         fflush(stderr);
         _exit(3);
      }
      dprintf(progress_fd, "E %llu %u\n", (unsigned long long)i, o.refused);
      in_free(&in);
   }
   kosm_host_stop(H);
   return 0;
}

/* The seeds made here as files, to look at or to play. */
static int
cmd_seeds(const char *dir)
{
   static const char *const names[SEEDS_MADE] = {"mesh", "as-v1", "as-v2-a", "as-v2-b"};
   struct input *seeds;
   uint32_t n;
   load_seeds(0, NULL, &seeds, &n);
   mkdir(dir, 0755);
   for (uint32_t i = 0; i < n; i++) {
      char path[1024];
      snprintf(path, sizeof(path), "%s/%s.kdmp", dir, names[i]);
      if (!save(path, &seeds[i], 0, seeds[i].n))
         fail("cannot write there");
   }
   return 0;
}

static int
cmd_one(int argc, char **argv)
{
   uint64_t seed = 1, iter = 0;
   const char *out = NULL;
   int i = 0;
   for (; i + 1 < argc && argv[i][0] == '-'; i += 2) {
      if (!strcmp(argv[i], "--seed"))
         seed = strtoull(argv[i + 1], NULL, 0);
      else if (!strcmp(argv[i], "--iter"))
         iter = strtoull(argv[i + 1], NULL, 0);
      else if (!strcmp(argv[i], "--out"))
         out = argv[i + 1];
   }
   if (!out)
      fail("one --seed N --iter I --out FILE SEEDS...");
   struct input *seeds, in;
   uint32_t nseeds;
   load_seeds(argc - i, argv + i, &seeds, &nseeds);
   mutate(&in, seeds, nseeds, seed, iter);
   return save(out, &in, 0, in.n) ? 0 : 1;
}

static char self[1024];

/* the parent: children one after another until the time is up */
static int
cmd_fuzz(int argc, char **argv)
{
   uint64_t seed = 1, seconds = 60;
   const char *out = NULL;
   int i = 0;
   for (; i + 1 < argc && argv[i][0] == '-'; i += 2) {
      if (!strcmp(argv[i], "--seed"))
         seed = strtoull(argv[i + 1], NULL, 0);
      else if (!strcmp(argv[i], "--seconds"))
         seconds = strtoull(argv[i + 1], NULL, 0);
      else if (!strcmp(argv[i], "--out"))
         out = argv[i + 1];
   }
   if (!out)
      fail("fuzz --seed N --seconds S --out DIR [SEEDS...]");
   mkdir(out, 0755);
   struct input *seeds;
   uint32_t nseeds;
   load_seeds(argc - i, argv + i, &seeds, &nseeds);
   printf("%u seeds loaded, %u made here\n", nseeds - SEEDS_MADE, SEEDS_MADE);
   fflush(stdout);
   char path[2048];
   snprintf(path, sizeof(path), "%s/findings.txt", out);
   FILE *findings = fopen(path, "a");
   const uint64_t t_end = now_ns() + seconds * 1000000000ull;
   uint64_t next = 0, ran = 0, refused = 0, found = 0;
   uint32_t gen = 0;

   while (now_ns() < t_end) {
      int pfd[2];
      if (pipe(pfd))
         fail("pipe");
      snprintf(path, sizeof(path), "%s/child-%u.log", out, gen);
      int logfd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
      char a_seed[32], a_from[32], a_count[32];
      snprintf(a_seed, sizeof(a_seed), "%llu", (unsigned long long)seed);
      snprintf(a_from, sizeof(a_from), "%llu", (unsigned long long)next);
      snprintf(a_count, sizeof(a_count), "%u", CHILD_INPUTS);
      pid_t pid = fork();
      if (pid == 0) {
         dup2(logfd, 2);
         dup2(logfd, 1);
         dup2(pfd[1], 3);
         char **av = calloc(argc - i + 6, sizeof(char *));
         int n = 0;
         av[n++] = self;
         av[n++] = "child";
         av[n++] = a_seed;
         av[n++] = a_from;
         av[n++] = a_count;
         for (int k = i; k < argc; k++)
            av[n++] = argv[k];
         execv(self, av);
         _exit(127);
      }
      close(pfd[1]);
      close(logfd);
      FILE *pr = fdopen(pfd[0], "r");
      int64_t cur = -1;
      bool hung = false, over = false;
      char line[256];
      for (;;) {
         struct pollfd p = {pfd[0], POLLIN, 0};
         int r = poll(&p, 1, 30000);
         if (r == 0) {
            hung = true;
            break;
         }
         if (!fgets(line, sizeof(line), pr))
            break;
         unsigned long long it = 0;
         unsigned nref = 0;
         if (line[0] == 'B' && sscanf(line + 2, "%llu", &it) == 1)
            cur = (int64_t)it;
         else if (line[0] == 'E' && sscanf(line + 2, "%llu %u", &it, &nref) >= 1) {
            ran++;
            refused += nref;
            next = it + 1;
            cur = -1;
         } else if (line[0] == 'H') {
            hung = true;
            break;
         }
         if (now_ns() >= t_end) {
            over = true;               /* cut off in an input: no finding */
            break;
         }
      }
      if (hung && cur >= 0) {
         snprintf(path, sizeof(path), "/usr/bin/sample %d 2 -file %s/find-%lld.stacks > /dev/null 2>&1",
                  pid, out, (long long)cur);
         (void)!system(path);
      }
      kill(pid, SIGKILL);
      int status = 0;
      waitpid(pid, &status, 0);
      fclose(pr);
      if (cur >= 0 && !over) {
         /* the child died, hung or lost the sentinel inside iteration cur */
         found++;
         snprintf(path, sizeof(path), "%s/find-%lld.kdmp", out, (long long)cur);
         struct input in;
         mutate(&in, seeds, nseeds, seed, (uint64_t)cur);
         save(path, &in, 0, in.n);
         in_free(&in);
         /* its part of the child's log */
         char logp[2048], cut[2048];
         snprintf(logp, sizeof(logp), "%s/child-%u.log", out, gen);
         snprintf(cut, sizeof(cut),
                  "sed -n '/^INPUT %lld$/,$p' %s > %s/find-%lld.log", (long long)cur,
                  logp, out, (long long)cur);
         (void)!system(cut);
         fprintf(findings, "%lld %s status %d%s\n", (long long)cur,
                 hung ? "hang" : "died", status, WIFSIGNALED(status) ? " (signal)" : "");
         fflush(findings);
         next = (uint64_t)cur + 1;
         gen++;
      } else if (next == 0 && !over) {
         fail("the first child ran nothing (see child-0.log)");
      } else {
         /* the child ended its iterations: its log goes */
         char logp[2048];
         snprintf(logp, sizeof(logp), "%s/child-%u.log", out, gen);
         unlink(logp);
      }
   }
   printf("seed %llu: %llu inputs played to the end, %llu findings, %llu contexts refused; next iteration %llu\n",
          (unsigned long long)seed, (unsigned long long)ran, (unsigned long long)found,
          (unsigned long long)refused, (unsigned long long)next);
   fclose(findings);
   return 0;
}

/* Does the input fail, and how: the first line of a sanitizer report and
 * its first frame in the helper, a hang, a lost sentinel; "" if not. */
static void
failure_of(const char *file, char *sig, size_t len)
{
   char cmd[4096];
   snprintf(cmd, sizeof(cmd),
            "'%s' run '%s' > '%s.log' 2>&1; echo $? >> '%s.log'", self, file, file, file);
   (void)!system(cmd);
   snprintf(cmd, sizeof(cmd), "%s.log", file);
   FILE *f = fopen(cmd, "r");
   sig[0] = 0;
   if (!f)
      return;
   char line[2048], kind[256] = "", frame[512] = "";
   while (fgets(line, sizeof(line), f)) {
      char *x;
      if (!kind[0] && (x = strstr(line, "ERROR: AddressSanitizer: ")))
         snprintf(kind, sizeof(kind), "%.*s", (int)strcspn(x + 25, " \n"), x + 25);
      else if (!kind[0] && strstr(line, "FUZZ HANG"))
         snprintf(kind, sizeof(kind), "hang");
      else if (!kind[0] && strstr(line, "sentinel LOST"))
         snprintf(kind, sizeof(kind), "sentinel");
      else if (!kind[0] && strstr(line, "failed assertion"))
         snprintf(kind, sizeof(kind), "metal-assertion");
      if (kind[0] && !frame[0] && strstr(line, " in ") && strstr(line, "kosm_host_") &&
          !strstr(line, "kosm_host_fuzz"))
         snprintf(frame, sizeof(frame), "%.*s", (int)strcspn(strstr(line, " in ") + 4, " \n"),
                  strstr(line, " in ") + 4);
   }
   fclose(f);
   if (kind[0])
      snprintf(sig, len, "%s %s", kind, frame);
}

/* Leaves events out while it fails alike: halves, quarters, ... one by one. */
static int
cmd_min(int argc, char **argv)
{
   if (argc != 2)
      fail("min IN OUT");
   struct input in;
   if (!load(argv[0], &in))
      fail("not a dump");
   char want[1024], got[1024], tmp[1100];
   snprintf(tmp, sizeof(tmp), "%s.try", argv[1]);
   save(tmp, &in, 0, in.n);
   failure_of(tmp, want, sizeof(want));
   if (!want[0])
      fail("the input does not fail");
   printf("fails as: %s (%u events)\n", want, in.n);
   for (uint32_t chunk = in.n / 2; chunk >= 1; chunk /= 2) {
      for (uint32_t at = 0; at < in.n;) {
         uint32_t cut = in.n - at < chunk ? in.n - at : chunk;
         struct input t = in;
         t.e = malloc(in.n * sizeof(*t.e));
         memcpy(t.e, in.e, at * sizeof(*t.e));
         memcpy(t.e + at, in.e + at + cut, (in.n - at - cut) * sizeof(*t.e));
         t.n = in.n - cut;
         save(tmp, &t, 0, t.n);
         failure_of(tmp, got, sizeof(got));
         if (!strcmp(got, want)) {
            free(in.e);
            in.e = t.e;
            in.n = t.n;
            printf("  %u events\n", in.n);
            fflush(stdout);
         } else {
            free(t.e);
            at += cut;
         }
      }
      if (chunk == 1)
         break;
   }
   save(argv[1], &in, 0, in.n);
   unlink(tmp);
   printf("%s: %u events, fails as: %s\n", argv[1], in.n, want);
   return 0;
}

/* Binary fractions make both the expected union and window edges exact. */
static void
test_gpu_history(void)
{
   struct kh_gpu_history history = {.lock = PTHREAD_MUTEX_INITIALIZER};
   double now = 11.0 + 0.1;
   kh_gpu_record(&history, 0, 0);
   kh_gpu_record(&history, 10.25, NAN);
   if (kh_gpu_percent(&history, now) >= 0)
      fail("GPU usage before valid feedback");

   /* Clip both ends of [10, 11], merge duplicates and overlaps, and
    * preserve the idle gap [10.5, 10.75] between submissions. */
   kh_gpu_record(&history, 10.75, 12.0);
   kh_gpu_record(&history, 9.0, 10.25);
   kh_gpu_record(&history, 10.125, 10.5);
   kh_gpu_record(&history, 10.125, 10.5);
   if (kh_gpu_percent(&history, now) != 75.0)
      fail("GPU interval union");
   for (size_t i = 0; i < KH_GPU_HISTORY; i++)
      kh_gpu_record(&history, 10.125, 10.5);
   if (kh_gpu_percent(&history, now) >= 0 || kh_gpu_percent(&history, 14.0) != 0)
      fail("overwritten GPU history or recovery");
   pthread_mutex_destroy(&history.lock);
}

/* A real guest stream through the ring, encode thread and Metal feedback.
 * Stop submitting to check that the ring still publishes idle samples. */
static int
test_gpu_busy(void)
{
   test_gpu_history();
   start_helper(true);
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_fill_buffer fill;
      uint32_t end_encoder, end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .fill = {
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), 42),
         .dst = {1, 4096}, .length = 32768,
      },
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(SENT, 1, 0, &stream, sizeof(stream));
   uint64_t deadline = now_ns() + WAIT_NS;
   uint64_t sample;
   double busy = -1;
   do {
      if (!sentinel_ok() || now_ns() >= deadline)
         fail("no GPU usage under load");
      sample = ld(&H->dp->gpu_busy_sample);
      if ((sample >> 32) == KOSM_GPU_BUSY_TAG &&
          (uint16_t)sample > 0 && (uint16_t)sample <= 10000)
         busy = kosm_host_gpu_busy_percent(H);
   } while (!(busy > 0 && busy <= 100));

   uint64_t idle;
   WAIT("idle GPU sample", ((idle = ld(&H->dp->gpu_busy_sample)) >> 32) == KOSM_GPU_BUSY_TAG &&
                           (uint16_t)(idle >> 16) != (uint16_t)(sample >> 16) &&
                           (uint16_t)idle == 0 && kosm_host_gpu_busy_percent(H) == 0);
   kosm_host_stop(H);
   printf("PASS GPU usage: device page %.2f%%, host %.2f%%, both idle at 0%%\n",
          (uint16_t)sample / 100.0, busy);
   return 0;
}

/* Known inputs on a local Metal device. Exercise invalid tokens directly
 * at the snapshot boundary, before any AS build can consume a result. */
static uint64_t
test_as_storage(struct kh_ctx *c, uint32_t id, uint32_t shape, uint32_t serial)
{
   uint64_t sizes = kh_x_geometry_sizes(H->device, shape, shape == KOSM_AS_INSTANCES ? 3 : 1);
   if (!sizes || (sizes >> 32) > 32768)
      fail("unexpected AS sizes for test");
   struct kosm_create_as_storage r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS, KOSM_WORDS(r), 0),
      .id = id, .bytes = (uint32_t)sizes, .serial = serial, .token_slot = 31,
   };
   rput(SENT, &r, sizeof(r));
   ctx_read(SENT);
   struct kosm_value_slot *v = (void *)(c->block + c->values_offset);
   if (ctx_dead(c) || ld32(&v[31].serial) != serial || v[31].status || !v[31].value)
      fail("no AS token");
   return v[31].value;
}

/* The bits of features2 that speak of ray tracing. */
#define RT_FEATURES2 (KOSM_FEATURE2_RT_V2 | KOSM_FEATURE2_RT_RENDER)

/* They and what goes with them, against the device's own word. */
static void
test_rt_caps(void)
{
   const id dev = H->device;
   const bool render = ((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsRaytracingFromRender"));
   const uint64_t work = H->dp->caps.recommended_working_set;
   const struct kosm_rt_caps *rt = (const void *)((const uint8_t *)H->dp + KOSM_RT_CAPS_OFFSET);
   if ((H->dp->caps.features2 & RT_FEATURES2) != (KOSM_FEATURE2_RT_V2 | (render ? KOSM_FEATURE2_RT_RENDER : 0)))
      fail("features2 is not RT_V2 and, where Metal has it, RT_RENDER");
   if (rt->bytes != sizeof(*rt) || rt->flags || rt->max_geometries != KOSM_AS2_GEOMETRIES_MOST ||
       rt->max_instances != KOSM_AS2_INSTANCES_MOST || rt->max_primitives != KOSM_AS2_PRIMITIVES_MOST ||
       rt->max_structures != KOSM_AS2_STRUCTURES_MOST ||
       rt->max_primitive_data != KOSM_AS2_PRIMITIVE_DATA_MOST ||
       rt->scratch_align != KOSM_AS2_SCRATCH_ALIGN || !rt->max_as_bytes ||
       rt->vertex_formats != 0x200eb681680ull /* the 14 of PROTOCOL.md */ ||
       (!getenv("GUESTHOUSE_KOSM_AS_BUDGET_MB") && rt->budget_bytes != work / 2) ||
       rt->budget_bytes > work)
      fail("kosm_rt_caps");
   for (uint32_t i = 0; i < sizeof(rt->pad) / sizeof(rt->pad[0]); i++)
      if (rt->pad[i])
         fail("kosm_rt_caps' pad");
}

static int
test_ray_query(void)
{
   rt_environment(true);
   start_helper(true);
   struct kh_ctx *c = H->ctx[SENT];
   if (!(H->dp->caps.features & KOSM_FEATURE_RAY_QUERY))
      fail("ray tracing unavailable");
   const uint32_t short_query[] = {KOSM_HDR(KOSM_OP_QUERY_AS_SIZES, 3, 0), 30, 1};
   if (kh_decode_ring(c, short_query, 3, 0) != KOSM_ERR_OP)
      fail("unexpected ray-query record layout");
   test_rt_caps();
   struct kh_region *r = kh_region_get(c, 1);
   uint64_t triangle = test_as_storage(c, 1, KOSM_AS_TRIANGLES, 1);
   uint64_t box = test_as_storage(c, 2, KOSM_AS_BOXES, 2);
   uint64_t scene = test_as_storage(c, 3, KOSM_AS_INSTANCES, 3);
   uint64_t unbuilt = test_as_storage(c, 4, KOSM_AS_TRIANGLES, 4);
   struct test_instance {
      float transform[12];
      uint32_t options, mask, offset, user;
      uint64_t token;
   } *instances = (void *)(r->ptr + 8192);
   _Static_assert(sizeof(*instances) == 72, "test descriptor stride");
   instances[0].transform[0] = instances[0].transform[4] = instances[0].transform[8] = 1;
   instances[0].mask = 255;
   instances[0].token = triangle;
   instances[1] = instances[2] = instances[0];
   instances[1].token = box;

   struct {
      struct kosm_s_begin begin;
      struct kosm_s_build_geometry build[3];
      uint32_t end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   const uint32_t shapes[] = {KOSM_AS_TRIANGLES, KOSM_AS_BOXES, KOSM_AS_INSTANCES};
   for (unsigned i = 0; i < 3; i++) {
      stream.build[i] = (struct kosm_s_build_geometry){
         .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS, KOSM_WORDS(stream.build[i]), shapes[i]),
         .id = i + 1, .count = 1,
         .input = kosm_u64_make(r->gpu + (i == 2 ? 8192 : 4096)),
         .scratch = kosm_u64_make(r->gpu + 32768),
      };
   }
   stream.build[2].count = 3;
   region_write(SENT, 1, 0, (void *)&stream, sizeof(stream));
   if (!sentinel_ok())
      fail("building triangle, box and TLAS");
   struct kh_as_children *pinned = kh_obj_get(c, 3, KH_ACCELERATION_STRUCTURE)->as->children;
   if (!pinned || pinned->count != 3 || pinned->objects[0] != pinned->objects[2] ||
       pinned->objects[1]->as->token != box ||
       atomic_load(&pinned->objects[0]->as->refs) != 3)
      fail("TLAS did not retain all children");

   const uint32_t drop[] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), 1};
   rput(SENT, drop, sizeof(drop));
   ctx_read(SENT);
   uint64_t replacement = test_as_storage(c, 1, KOSM_AS_TRIANGLES, 5);
   if (replacement == triangle || pinned->objects[0]->as->token != triangle)
      fail("AS token or retained allocation reused");

   /* Rebuild a scene with only inactive Vulkan instances. */
   for (unsigned i = 0; i < 3; i++)
      instances[i].token = KOSM_AS_INACTIVE;
   struct {
      struct kosm_s_begin begin;
      struct kosm_s_build_geometry build;
      uint32_t end;
   } one = {stream.begin, stream.build[2], stream.end};
   region_write(SENT, 1, 0, (void *)&one, sizeof(one));
   if (!sentinel_ok())
      fail("building an inactive TLAS");

   for (unsigned i = 0; i < 3; i++) {
      one.build = stream.build[i];
      one.build.count = 0;
      region_write(SENT, 1, 0, (void *)&one, sizeof(one));
      if (!sentinel_ok())
         fail("zero-count geometry build");
   }

   /* The new allocation at the same slot must itself be a valid built BLAS
    * when testing the stale generation. */
   one.build = stream.build[0];
   region_write(SENT, 1, 0, (void *)&one, sizeof(one));
   if (!sentinel_ok())
      fail("building replacement BLAS");

   void *pool = kh_x_pool_push();
   struct kh_batch batch = {.count = 1, .allocator = mtl_new_command_allocator(H->device)};
   batch.cmds[0] = mtl_new_command_buffer(H->device);
   mtl_begin_command_buffer(batch.cmds[0], batch.allocator);
   const uint64_t tokens[] = {box, triangle, unbuilt, scene, 0, box ^ (UINT64_C(1) << 60)};
   void *producer = NULL;
   for (unsigned i = 0; i < sizeof(tokens) / sizeof(tokens[0]); i++) {
      instances[0].token = replacement;
      instances[1] = instances[2] = instances[0];
      instances[1].token = tokens[i];
      instances[2].token = KOSM_AS_INACTIVE;
      if (i == 0) {
         /* A preceding Metal buffer in the same commit produces the
          * instance records. They do not exist at CPU encode time. */
         memcpy(r->ptr + 16384, instances, 3 * sizeof(*instances));
         memset(instances, 0, 3 * sizeof(*instances));
         producer = batch.cmds[0];
         void *enc = mtl_new_compute_command_encoder(producer);
         mtl_copy_from_buffer_to_buffer(enc, r->buffer, 16384, r->buffer, 8192,
                                       3 * sizeof(*instances));
         mtl_end_encoding(enc);
         mtl_release(enc);
         mtl_end_command_buffer(producer);
         batch.cmds[batch.count++] = mtl_new_command_buffer(H->device);
         mtl_begin_command_buffer(batch.cmds[1], batch.allocator);
      }
      void *staging = mtl_new_residency_set(H->device);
      struct kh_as_children *children = calloc(1, sizeof(*children) + 3 * sizeof(children->objects[0]));
      if (!children)
         fail("allocating test child list");
      uint32_t count = 3;
      void *snapshot = NULL;
      /* Each synchronous snapshot is a separate Metal submission. Its GPU
       * interval exists even when token validation later refuses the build. */
      pthread_mutex_lock(&H->gpu_history.lock);
      size_t previous = H->gpu_history.count;
      pthread_mutex_unlock(&H->gpu_history.lock);
      uint32_t err = kh_x_snapshot_instances(&c->q[0], &batch, r->buffer, 8192,
                                             &count, staging, children, &snapshot);
      pthread_mutex_lock(&H->gpu_history.lock);
      bool recorded = H->gpu_history.count == previous + 1;
      pthread_mutex_unlock(&H->gpu_history.lock);
      if (!recorded)
         fail("missing GPU interval for AS snapshot");
      if (i == 0) {
         if (err || !snapshot || count != 3 || children->count != 2)
            fail("valid multi-BLAS snapshot");
         /* Change the original after validation, before consuming the copy. */
         memset(instances, 0xff, 3 * sizeof(*instances));
         const struct test_instance *copy = mtl_get_contents(snapshot);
         if (copy[0].token != kh_x_as_id(kh_obj_get(c, 1, KH_ACCELERATION_STRUCTURE)->mtl) ||
             copy[1].token != kh_x_as_id(kh_obj_get(c, 2, KH_ACCELERATION_STRUCTURE)->mtl) ||
             copy[0].mask != 255 || copy[2].mask != 0 || !copy[2].token)
            fail("snapshot changed with guest input");
         memset(instances, 0, 3 * sizeof(*instances));
      } else if (err != KOSM_ERR_ID || snapshot) {
         fail("invalid instance token accepted");
      }
      free(children);
      mtl_release(staging);
   }
   mtl_end_command_buffer(batch.cmds[0]);
   mtl_release(batch.cmds[0]);
   mtl_release(producer);
   mtl_release(batch.allocator);
   kh_x_pool_drain(&pool);
   kosm_host_stop(H);
   puts("PASS ray-query snapshot, allocation generation, BLAS types and token validation");
   return 0;
}

#include "kosm_host_close_tests.h"
#include "kosm_host_attachment_tests.h"
#include "kosm_host_draw_tests.h"
#include "kosm_host_mesh_tests.h"

/* map-life free|close|stop, one per process. Observe the usual mapping
 * callback without delaying it. At piece 2 the first remap has finished,
 * at the last piece the final remap and Metal buffer creation still follow. */
static struct {
   _Atomic uint64_t second;
   uint32_t pieces, count, closed;
   uint64_t last, tail, freed;
   bool stop;
} life;

static void *
life_map(void *user, uint32_t ctx, uint32_t region, uint32_t kind, uint64_t where,
         uint64_t size)
{
   void *p = map_cb(user, ctx, region, kind, where, size);
   if (region == 2 && size == KOSM_HOST_PAGE) {
      if (++life.pieces == 2)
         atomic_store(&life.second, now_ns());
      if (life.pieces == life.count) {
         life.tail = ld(&kb->kring_tail);
         life.stop = atomic_load(&H->stop);
         life.freed = ld(&kb->ctx[ctx].free_done);
         life.closed = ld32(&kb->ctx[ctx].closed);
         life.last = now_ns();
      }
   }
   return p;
}

static int
test_map_life(const char *action, struct kh_ctx *c, struct kosm_k_region_new r,
              struct kosm_region_slot *slot)
{
   const bool stop = !strcmp(action, "stop"), close = !strcmp(action, "close");
   if (!H->mapper || (!stop && !close && strcmp(action, "free")))
      fail("async mapper required for map-life free|close|stop");
   const uint32_t index = c->index, serial = c->open_serial;
   struct kosm_device_page *dp = H->dp;
   struct kosm_kernel_ctx *k = &kb->ctx[index];
   life.count = r.mapping_id;
   H->cfg.map = life_map; /* setup drained, before publishing the only large region */
   r.flags = 0;
   kput_raw(&r, sizeof(r));
   WAIT("first page remapped", atomic_load(&life.second));
   const uint64_t begin = atomic_load(&life.second), request = now_ns();
   if (stop) {
      kosm_host_stop(H);
   } else {
      struct kosm_k_region_free f =
         {KOSM_HDR(KOSM_OP_K_REGION_FREE, 4, index), 2, r.serial, 1};
      kput_raw(&f, sizeof(f));
      if (close) {
         ctx_close_at(index, serial);
      } else {
         /* A later free of an idle, already mapped region must wait too. */
         f.region = f.serial = 1;
         f.free_seq = 2;
         kput_raw(&f, sizeof(f));
         WAIT("both frees", ld(&k->free_done) == 2);
         if (ld32(&slot->serial) != r.serial || slot->status != KOSM_ERR_REGION ||
             slot->gpu_base || kh_region_get(c, 2) || kh_region_get(c, 1) || ctx_dead(c))
            fail("freed mapping published or context lost");
      }
   }
   const uint64_t end = now_ns(), target = khead, freed = ld(&k->free_done);
   const uint32_t closed = ld32(&k->closed);
   if (!stop) {
      if (!close)
         ctx_close_at(index, serial);
      if (!sentinel_ok() || atomic_load(&H->st.refused))
         fail("context refused or sentinel failed");
      kosm_host_stop(H);
   }
   /* Mapper joined. Only the harness's pages and observations remain. */
   printf("%s from piece 2: request_ns=%llu last_piece_ns=%llu end_ns=%llu "
          "pieces=%u tail=%llu/%llu stop=%u free_done=%llu->%llu closed=%u->%u\n",
          action, request - begin, life.last - begin, end - begin, life.pieces,
          life.tail, target, life.stop, life.freed, freed, life.closed, closed);
   if (life.pieces != life.count || life.tail != target || life.stop != stop ||
       life.last < request || life.last > end)
      fail("no overlap witnessed");
   if (life.freed || life.closed || freed != (stop ? 0 : close ? 1 : 2) ||
       closed != (close ? serial : 0) || dp->helper_state != KOSM_HELPER_GONE ||
       atomic_load(&kept_lines))
      fail("early or missing acknowledgement, or incomplete shutdown");
   return 0;
}

/* map-show: time a display acknowledgement queued directly behind a 64 MiB
 * mapping, then wait for both. The display callback acknowledges immediately.
 * The first pair warms up the device. Run with GUESTHOUSE_KOSM_MAP_ASYNC=0
 * and =1 in separate processes with the same build. */
static int
test_map(const char *action)
{
   const uint32_t index = 50, bytes = 64u << 20;
   const uint64_t table = 1100ull << 20, pool = 1536ull << 20;
   const uint32_t count = bytes / KOSM_HOST_PAGE;
   if (action)
      log_level = KOSM_HOST_LOG_INFO;
   start_helper(true);
   const char *opt = getenv("GUESTHOUSE_KOSM_MAP_ASYNC");
   const bool want_async = !(opt && !strcmp(opt, "0"));
   if ((H->mapper != NULL) != want_async)
      fail("unexpected mapping mode");
   struct kh_ctx *c = ctx_open_at(index, 1ull << 30, 710, 64u << 10);
   struct kosm_region_slot *slot =
      (struct kosm_region_slot *)(c->block + c->regions_offset) + 2;
   struct kosm_region_piece *pieces = (void *)(ram + table);
   for (uint32_t i = 0; i < count; i++) {
      uint64_t gpa = pool + (count - 1 - i) * 2ull * KOSM_HOST_PAGE;
      pieces[i] = (struct kosm_region_piece){{(uint32_t)gpa, 0}, 1, 0};
      memset(ram + gpa, 0x5a, KOSM_HOST_PAGE);
   }
   if (!action)
      puts("mode,trial,show_ns,both_ns");
   for (uint32_t n = 0; n <= 8; n++) {
      struct kosm_k_region_new r;
      region_rec(&r, index, 2, table, bytes);
      r.kind = KOSM_REGION_PAGES;
      r.mapping_id = count;
      r.serial = 100 + n;
      if (action)
         return test_map_life(action, c, r, slot);
      struct kosm_k_show sh = {KOSM_HDR(KOSM_OP_K_SHOW, 8, 0), 7, 64, 64, 256, 80,
                               {(uint32_t)++show_seq, 0}};
      const uint64_t begin = now_ns();
      kpub(&r, sizeof(r));
      kpub(&sh, sizeof(sh));
      kosm_host_kick(H);
      WAIT("display acknowledgement", ld(&kb->shown_seq) == show_seq);
      const uint64_t shown = now_ns();
      WAIT("mapping answer", ld32(&slot->serial) == r.serial);
      const uint64_t both = now_ns();
      if (slot->status != KOSM_ERR_NONE || ld(&kb->show_refused) || !sentinel_ok())
         fail("map-show did not complete successfully");
      printf("%s,%u,%llu,%llu\n", H->mapper ? "async" : "inline", n,
             (unsigned long long)(shown - begin), (unsigned long long)(both - begin));
      struct kosm_k_region_free f =
         {KOSM_HDR(KOSM_OP_K_REGION_FREE, 4, index), 2, r.serial, n + 1};
      kput_raw(&f, sizeof(f));
      WAIT("map-show free", ld(&kb->ctx[index].free_done) == n + 1);
   }
   ctx_close_at(index, 710);
   kosm_host_stop(H);
   return 0;
}

static void
write_fill_stream(uint32_t ctx_idx, uint8_t byte_val)
{
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_fill_buffer fill;
      uint32_t end_encoder, end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .fill = {
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), byte_val),
         .dst = {1, 4096}, .length = 4096,
      },
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(ctx_idx, 1, 0, &stream, sizeof(stream));
}

static void
send_commit(uint32_t ctx_idx, uint32_t queue, uint64_t commit_no, bool kick)
{
   uint32_t rec[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, queue), 0,
      (uint32_t)commit_no, (uint32_t)(commit_no >> 32), 1, 0,
   };
   if (kick)
      rput(ctx_idx, rec, sizeof(rec));
   else
      rpub(ctx_idx, rec, sizeof(rec));
}

static void
send_wait_ctx(uint32_t ctx_idx, uint32_t queue, uint32_t prod_ctx,
              uint32_t prod_queue, uint32_t prod_serial, uint64_t commit_no,
              uint32_t pad, bool kick)
{
   struct kosm_queue_wait_ctx w = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_CTX, KOSM_WORDS(w), queue),
      .producer_ctx = prod_ctx,
      .producer_queue = prod_queue,
      .producer_open_serial = prod_serial,
      .producer_commit_no = kosm_u64_make(commit_no),
      .pad = pad,
   };
   if (kick)
      rput(ctx_idx, &w, sizeof(w));
   else
      rpub(ctx_idx, &w, sizeof(w));
}

static int
test_queue_wait_ctx(void)
{
   start_helper(true);
   if (!(H->dp->caps.features & KOSM_FEATURE_QUEUE_WAIT_CTX))
      fail("KOSM_FEATURE_QUEUE_WAIT_CTX not advertised");

   const uint32_t P = 10, C = 11, P2 = 12, BAD = 13;
   const uint32_t PS = 100, CS = 200, P2S = 300, BADS = 400;
   struct kh_ctx *cp = ctx_open_at(P, 64ull << 20, PS, 64u << 10);
   struct kh_ctx *cc = ctx_open_at(C, 128ull << 20, CS, 64u << 10);
   /* a queue starts at its first work, with the event its waiters need */
   if (cp->q[0].thread_started || cp->q[0].mtl_queue || cp->q[0].show_event)
      fail("a queue without work was started");
   write_fill_stream(P, 0xaa);
   write_fill_stream(C, 0xbb);

   /* 1. Real cross-context GPU wait: hold P q0 behind shared event 1, then
    *    make C q0 wait on P q0 commit 1 and prove C blocks until P signals. */
   struct kosm_create_sync cs = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(cs), KOSM_SYNC_SHARED_EVENT),
      .id = 1, .slot = 0, .pad = 0, .initial = kosm_u64_make(0),
   };
   struct kosm_queue_event qw = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT, KOSM_WORDS(qw), 0),
      .event = 1, .value = kosm_u64_make(1),
   };
   rput(P, &cs, sizeof(cs));
   rput(P, &qw, sizeof(qw));
   send_commit(P, 0, 1, true);
   ctx_read(P);
   WAIT("P handed commit 1", cp->q[0].handed == 1);
   if (!cp->q[0].show_event)
      fail("show_event not initialized on started queue");
   if (ld(&cp->hdr->completed[0]) != 0)
      fail("P commit 1 completed before event set");

   send_wait_ctx(C, 0, P, 0, PS, 1, 0, true);
   send_commit(C, 0, 1, true);
   ctx_read(C);
   WAIT("C handed commit 1", cc->q[0].handed == 1);
   usleep(20000);
   if (ld(&cc->hdr->completed[0]) != 0)
      fail("C commit 1 ran ahead of blocked P commit 1");

   struct kosm_event_set es = {
      .hdr = KOSM_HDR(KOSM_OP_EVENT_SET, KOSM_WORDS(es), 0),
      .event = 1, .value = kosm_u64_make(1),
   };
   rput(P, &es, sizeof(es));
   WAIT("P commit 1 done", ld(&cp->hdr->completed[0]) >= 1);
   WAIT("C commit 1 done", ld(&cc->hdr->completed[0]) >= 1);
   if (ctx_dead(cp) || ctx_dead(cc))
      fail("P or C died on valid cross-ctx wait");

   /* 2. Producer commit published in ring right before consumer wait (bounded
    *    producer drain path without waiting for P first). */
   send_commit(P, 0, 2, false);
   send_wait_ctx(C, 0, P, 0, PS, 2, 0, false);
   send_commit(C, 0, 2, false);
   kosm_host_kick(H);
   WAIT("P commit 2 done", ld(&cp->hdr->completed[0]) >= 2);
   WAIT("C commit 2 done", ld(&cc->hdr->completed[0]) >= 2);

   /* 3. Already-completed commit: clean no-op. */
   send_wait_ctx(C, 0, P, 0, PS, 1, 0, true);
   send_commit(C, 0, 3, true);
   WAIT("C commit 3 done (already completed)", ld(&cc->hdr->completed[0]) >= 3);

   /* 4. Unarrived commit: logged & skipped safely (never stalls/refuses). */
   send_wait_ctx(C, 0, P, 0, PS, 999, 0, true);
   send_commit(C, 0, 4, true);
   WAIT("C commit 4 done (unarrived skipped)", ld(&cc->hdr->completed[0]) >= 4);

   /* 5. Wrong open_serial: clean no-op. */
   send_wait_ctx(C, 0, P, 0, PS + 77, 999, 0, true);
   send_commit(C, 0, 5, true);
   WAIT("C commit 5 done (wrong serial)", ld(&cc->hdr->completed[0]) >= 5);

   /* 6. Self-same queue skip (even for future commit_no). */
   send_wait_ctx(C, 0, C, 0, CS, 999, 0, true);
   send_commit(C, 0, 6, true);
   WAIT("C commit 6 done (self-queue skip)", ld(&cc->hdr->completed[0]) >= 6);

   /* 7. Same context, different queue (C q1 waiting on C q0). */
   cs.id = 2;
   cs.slot = 1;
   qw.event = 2;
   rput(C, &cs, sizeof(cs));
   rput(C, &qw, sizeof(qw));
   send_commit(C, 0, 7, true);
   ctx_read(C);
   send_wait_ctx(C, 1, C, 0, CS, 7, 0, true);
   send_commit(C, 1, 1, true);
   ctx_read(C);
   usleep(20000);
   if (ld(&cc->hdr->completed[1]) != 0)
      fail("C q1 ran ahead of blocked C q0");
   es.event = 2;
   rput(C, &es, sizeof(es));
   WAIT("C q0 commit 7 done", ld(&cc->hdr->completed[0]) >= 7);
   WAIT("C q1 commit 1 done", ld(&cc->hdr->completed[1]) >= 1);

   /* 8. Refused producer unblocked via CPU signal without closing producer. */
   struct kh_ctx *cp2 = ctx_open_at(P2, 192ull << 20, P2S, 64u << 10);
   write_fill_stream(P2, 0xcc);
   cs.id = 1;
   cs.slot = 0;
   qw.event = 1;
   rput(P2, &cs, sizeof(cs));
   rput(P2, &qw, sizeof(qw));
   send_commit(P2, 0, 1, true);
   ctx_consumed(P2); /* wait until P2 encode thread has submitted commit 1 */

   send_wait_ctx(C, 0, P2, 0, P2S, 1, 0, true);
   send_commit(C, 0, 8, true);
   ctx_read(C);
   usleep(20000);
   if (ld(&cc->hdr->completed[0]) >= 8)
      fail("C commit 8 ran ahead of blocked P2 commit 1");

   /* Refuse P2 with an invalid op; P2's encode thread must CPU-signal show_event. */
   uint32_t bad_op = KOSM_HDR(0xfe, 1, 0);
   rput(P2, &bad_op, sizeof(bad_op));
   WAIT("P2 refused", ld32(&cp2->hdr->state) == KOSM_STATE_REFUSED);
   WAIT("C commit 8 unblocked on P2 refusal", ld(&cc->hdr->completed[0]) >= 8);

   /* Wait on already-refused producer: clean no-op. */
   send_wait_ctx(C, 0, P2, 0, P2S, 1, 0, true);
   send_commit(C, 0, 9, true);
   WAIT("C commit 9 done (refused producer)", ld(&cc->hdr->completed[0]) >= 9);

   /* 9. Closed producer: clean no-op. */
   ctx_close_at(P, PS);
   send_wait_ctx(C, 0, P, 0, PS, 1, 0, true);
   send_commit(C, 0, 10, true);
   WAIT("C commit 10 done (closed producer)", ld(&cc->hdr->completed[0]) >= 10);
   if (ctx_dead(cc))
      fail("consumer C unexpectedly refused");

   /* 10. Nonzero pad refuses consumer context (zero rule). */
   struct kh_ctx *cbad = ctx_open_at(BAD, 256ull << 20, BADS, 64u << 10);
   send_wait_ctx(BAD, 0, C, 0, CS, 10, 1, true);
   WAIT("BAD refused on pad != 0", ld32(&cbad->hdr->state) == KOSM_STATE_REFUSED);
   if (cbad->hdr->error != KOSM_ERR_OP)
      fail("expected KOSM_ERR_OP for nonzero pad");

   /* Unblock P2's Metal queue event before close so close finishes fast. */
   struct kh_obj *ev = kh_obj_get(cp2, 1, KH_SHARED_EVENT);
   if (ev && ev->mtl)
      kh_x_signal_event_cpu(ev->mtl, 1);
   ctx_close_at(P2, P2S);
   ctx_close_at(C, CS);
   ctx_close_at(BAD, BADS);
   if (!sentinel_ok())
      fail("sentinel lost after queue-wait-ctx test");
   kosm_host_stop(H);
   puts("PASS queue-wait-ctx: cross-ctx GPU wait, drain, completed, unarrived, serial, self-queue, refusal unblock, closed, pad");
   return 0;
}

static void
pipe_submit_msl(uint32_t ctx_idx, uint32_t region_off, uint32_t lib_id,
                uint32_t fn_id, const char *fn_name, const char *msl)
{
   uint32_t len = (uint32_t)strlen(msl);
   region_write(ctx_idx, 1, region_off, msl, len);
   struct kosm_create_library lib = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_LIBRARY, KOSM_WORDS(struct kosm_create_library),
                      KOSM_LIBRARY_MSL),
      .id = lib_id,
      .blob = {1, region_off},
      .size = len,
   };
   rput(ctx_idx, &lib, sizeof(lib));

   uint32_t name_bytes = (uint32_t)strlen(fn_name) + 1;
   uint32_t name_words = (name_bytes + 3) / 4;
   uint32_t fn_buf[64] = {0};
   struct kosm_create_function *fn = (void *)fn_buf;
   fn->hdr = KOSM_HDR(KOSM_OP_CREATE_FUNCTION,
                      KOSM_WORDS(struct kosm_create_function) + name_words, 0);
   fn->id = fn_id;
   fn->library = lib_id;
   fn->name_bytes = name_bytes;
   memcpy(fn + 1, fn_name, name_bytes);
   rput(ctx_idx, fn_buf, (KOSM_WORDS(struct kosm_create_function) + name_words) * 4);
}

static void
pipe_submit_compute(uint32_t ctx_idx, uint32_t pl_id, uint32_t fn_id)
{
   struct kosm_create_compute_pipeline cp = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE,
                      KOSM_WORDS(struct kosm_create_compute_pipeline), 0),
      .id = pl_id,
      .function = fn_id,
      .max_threads = 64,
   };
   rput(ctx_idx, &cp, sizeof(cp));
}

static void
pipe_submit_render(uint32_t ctx_idx, uint32_t pl_id, uint32_t vs_id, uint32_t fs_id)
{
   struct kosm_create_render_pipeline rp = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE,
                      KOSM_WORDS(struct kosm_create_render_pipeline), 0),
      .id = pl_id,
      .vertex = vs_id,
      .fragment = fs_id,
      .topology_class = MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE,
      .raster_samples = 1,
      .rasterization = 1,
      .max_amplification = 1,
      .color_format = {KH_SHOW_BGRA8},
   };
   rput(ctx_idx, &rp, sizeof(rp));
}

static int
test_pipe_async(void)
{
   setenv("GUESTHOUSE_KOSM_PIPE_ASYNC", "1", 1);
   start_helper(true);
   if (!H->pipe_async)
      fail("pipe-async worker pool did not start");

   /* Verify kosm_host_set_clock updates the device page seqlock live. */
   const uint32_t seq0 = ld32(&H->dp->clock_seq);
   kosm_host_set_clock(H, 0x123456789abcLL);
   const uint32_t seq1 = ld32(&H->dp->clock_seq);
   if (seq1 <= seq0 || (seq1 & 1u) || H->dp->counter_offset != 0x123456789abcLL)
      fail("kosm_host_set_clock did not update clock seqlock");

   /* 1. Async CREATE_LIBRARY -> CREATE_FUNCTION -> CREATE_PIPELINE -> S_PIPELINE
    *    with concurrent K_SHOW not stalled behind library compilation. */
   const uint32_t X = 40;
   struct kh_ctx *cx = ctx_open_at(X, 512ull << 20, 401, 64u << 10);

   /* Private 16x16 BGRA8 render target on X (id=10). */
   struct kosm_create_texture rt = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(struct kosm_create_texture), 0),
      .id = 10, .serial = 1, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8,
      .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
      .usage = 0x04 /* RenderTarget */, .memory = {KOSM_REGION_PRIVATE, 0},
   };
   rput(X, &rt, sizeof(rt));
   ctx_read(X);
   if (ctx_dead(cx))
      fail("render target creation refused");

   const char *vs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "vertex float4 vs_main(uint vid [[vertex_id]]) { /* tag 1 */ return float4(0,0,0,1); }\n";
   const char *fs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "fragment float4 fs_main() { /* tag 2 */ return float4(1,0,0,1); }\n";
   const char *cs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void cs_main(uint tid [[thread_position_in_grid]]) { /* tag 3 */ (void)tid; }\n";

   kh_pipe_async_test_hold_ms = 120;
   pipe_submit_msl(X, 8192, 1, 2, "vs_main", vs_src);
   pipe_submit_msl(X, 12288, 3, 4, "fs_main", fs_src);
   pipe_submit_render(X, 5, 2, 4);
   pipe_submit_msl(X, 16384, 6, 7, "cs_main", cs_src);
   pipe_submit_compute(X, 8, 7);

   /* K_SHOW queued right behind the 3 slow library compiles must not stall. */
   struct kosm_k_show sh = {KOSM_HDR(KOSM_OP_K_SHOW, 8, 0), 7, 64, 64, 256, 80,
                            {(uint32_t)++show_seq, 0}};
   const uint64_t show_t0 = now_ns();
   kpub(&sh, sizeof(sh));
   kosm_host_kick(H);
   WAIT("K_SHOW during async compile", ld(&kb->shown_seq) == show_seq);
   const double show_ms = (now_ns() - show_t0) / 1e6;
   if (show_ms > 80.0)
      fail("K_SHOW stalled behind async library compilation");
   if (!sentinel_ok())
      fail("sentinel stalled during async compilation");

   /* Commit using both async pipelines: encode thread waits cleanly until ready. */
   struct {
      struct kosm_s_begin begin;
      uint32_t c_begin;
      uint32_t c_pipe;
      struct kosm_s_dispatch disp;
      uint32_t c_end;
      struct kosm_s_render_begin r_begin;
      struct kosm_attachment att;
      uint32_t r_pipe;
      struct kosm_s_draw_short draw;
      uint32_t r_end;
      uint32_t end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .c_begin = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .c_pipe = KOSM_HDR(KOSM_OP_S_COMPUTE_PIPELINE, 1, 8),
      .disp = {
         .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(struct kosm_s_dispatch), 0),
         .grid = {1, 1, 1}, .local = {1, 1, 1},
      },
      .c_end = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .r_begin = {
         .hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN,
                         KOSM_WORDS(struct kosm_s_render_begin) + KOSM_WORDS(struct kosm_attachment),
                         1u /* color 0 */),
         .width = 16, .height = 16, .layers = 1, .samples = 1,
      },
      .att = {
         .texture = 10,
         .actions = (0u << KOSM_ATT_LOAD_SHIFT) | (1u << KOSM_ATT_STORE_SHIFT),
      },
      .r_pipe = KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 5),
      .draw = {
         .hdr = KOSM_HDR(KOSM_OP_S_DRAW_SHORT, KOSM_WORDS(struct kosm_s_draw_short),
                         MTL_PRIMITIVE_TYPE_TRIANGLE),
         .vertex_start = 0, .vertex_count = 3,
      },
      .r_end = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(X, 1, 0, &stream, sizeof(stream));
   uint32_t cm[6] = {KOSM_OP_COMMIT | 6u << 8, 0, 1, 0, 1, 0};
   rput(X, cm, sizeof(cm));
   WAIT("async pipeline commit", ctx_dead(cx) || ld(&cx->hdr->completed[0]) >= 1);
   ctx_consumed(X);
   if (ctx_dead(cx) || atomic_load(&H->st.refusals) != 0)
      fail("async pipeline commit refused or skipped draws");

   /* 1b. Void vertex shader with rasterization=1 (LAB-121): host retries with
    *     rasterizationEnabled=NO so the draw runs and writes the output buffer. */
   struct kh_region *xr1 = kh_region_get(cx, 1);
   if (!xr1 || !xr1->ptr || !xr1->gpu)
      fail("missing region 1 on void-VS context");
   const uint32_t void_out_off = 32768;
   memset(xr1->ptr + void_out_off, 0, 16);
   struct kosm_create_argument_table vat = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(vat), 1),
      .id = 12, .max_buffers = 2,
   };
   rput(X, &vat, sizeof(vat));
   const char *void_vs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "vertex void vs_void(device uint *out [[buffer(0)]], uint vid [[vertex_id]]) {\n"
      "   out[vid] = 0x12345678u + vid;\n"
      "}\n";
   kh_pipe_async_test_hold_ms = 0;
   pipe_submit_msl(X, 24576, 30, 31, "vs_void", void_vs_src);
   pipe_submit_render(X, 32, 31, 0);
   struct {
      struct kosm_s_begin begin;
      struct kosm_s_render_begin r_begin;
      struct kosm_attachment att;
      uint32_t r_pipe;
      struct kosm_s_addr addr;
      struct kosm_s_table tbl;
      struct kosm_s_draw_short draw;
      uint32_t r_end;
      uint32_t end;
   } vstream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .r_begin = {
         .hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN,
                         KOSM_WORDS(struct kosm_s_render_begin) + KOSM_WORDS(struct kosm_attachment),
                         1u /* color 0 */),
         .width = 16, .height = 16, .layers = 1, .samples = 1,
      },
      .att = {
         .texture = 10,
         .actions = (0u << KOSM_ATT_LOAD_SHIFT) | (1u << KOSM_ATT_STORE_SHIFT),
      },
      .r_pipe = KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 32),
      .addr = {
         .hdr = KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(struct kosm_s_addr), 0),
         .table = 12,
         .address = kosm_u64_make(xr1->gpu + void_out_off),
      },
      .tbl = {
         .hdr = KOSM_HDR(KOSM_OP_S_RENDER_TABLE, KOSM_WORDS(struct kosm_s_table),
                         MTL_RENDER_STAGE_VERTEX),
         .table = 12,
      },
      .draw = {
         .hdr = KOSM_HDR(KOSM_OP_S_DRAW_SHORT, KOSM_WORDS(struct kosm_s_draw_short),
                         MTL_PRIMITIVE_TYPE_TRIANGLE),
         .vertex_start = 0, .vertex_count = 3,
      },
      .r_end = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   const uint32_t void_stream_off = 28672;
   region_write(X, 1, void_stream_off, &vstream, sizeof(vstream));
   uint32_t vcm[6] = {KOSM_OP_COMMIT | 6u << 8, 0, 2, 0, 1, void_stream_off};
   rput(X, vcm, sizeof(vcm));
   WAIT("void VS commit", ctx_dead(cx) || ld(&cx->hdr->completed[0]) >= 2);
   ctx_consumed(X);
   uint32_t got[3];
   memcpy(got, xr1->ptr + void_out_off, sizeof(got));
   if (ctx_dead(cx) || atomic_load(&H->st.refusals) != 0 ||
       got[0] != 0x12345678u || got[1] != 0x12345679u || got[2] != 0x1234567au)
      fail("void VS buffer write failed or refused (LAB-121)");
   /* Also verify pipeline refusal count stayed 0 (no silent fallback refusal). */
   struct kosm_host_pipeline_stats pstats;
   kosm_host_pipelines_stats(H->pipelines, &pstats);
   if (pstats.refused != 0)
      fail("void VS left pipeline refusal count non-zero");

   /* 2. Early DESTROY while library/function/pipeline are still pending. */
   const char *cs_early =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void cs_main(uint tid [[thread_position_in_grid]]) { /* early destroy 4 */ (void)tid; }\n";
   kh_pipe_async_test_hold_ms = 80;
   pipe_submit_msl(X, 20480, 20, 21, "cs_main", cs_early);
   pipe_submit_compute(X, 22, 21);
   uint32_t drop[4] = {KOSM_HDR(KOSM_OP_DESTROY, 4, 3), 20, 21, 22};
   rput(X, drop, sizeof(drop));
   ctx_read(X);
   ctx_consumed(X);
   if (ctx_dead(cx) || !sentinel_ok())
      fail("early destroy of pending pipeline objects failed");
   ctx_close_at(X, 401);

   /* 3. Async refusal on missing function name while library is pending. */
   const uint32_t Y = 41;
   struct kh_ctx *cy = ctx_open_at(Y, 640ull << 20, 411, 64u << 10);
   const char *cs_bad =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void cs_main(uint tid [[thread_position_in_grid]]) { /* bad fn 5 */ (void)tid; }\n";
   kh_pipe_async_test_hold_ms = 30;
   pipe_submit_msl(Y, 8192, 1, 2, "missing_entrypoint", cs_bad);
   pipe_submit_compute(Y, 3, 2);
   ctx_consumed(Y);
   if (!ctx_dead(cy) || cy->hdr->error != KOSM_ERR_ID ||
       cy->hdr->error_op != KOSM_OP_CREATE_FUNCTION)
      fail("async bad function name did not refuse context cleanly");
   ctx_close_at(Y, 411);

   /* 4. ctx_close while compiles and an encode-thread wait are pending. */
   const uint32_t Z = 42;
   ctx_open_at(Z, 768ull << 20, 421, 64u << 10);
   kh_pipe_async_test_hold_ms = 150;
   for (uint32_t i = 0; i < 4; i++) {
      char src[256];
      snprintf(src, sizeof(src),
               "#include <metal_stdlib>\nusing namespace metal;\n"
               "kernel void cs_main(uint tid [[thread_position_in_grid]]) { /* close %u */ (void)tid; }\n",
               i);
      pipe_submit_msl(Z, 8192 + i * 1024, 10 + i * 3, 11 + i * 3, "cs_main", src);
      pipe_submit_compute(Z, 12 + i * 3, 11 + i * 3);
   }
   struct {
      struct kosm_s_begin begin;
      uint32_t c_begin, c_pipe;
      struct kosm_s_dispatch disp;
      uint32_t c_end, end;
   } cstream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .c_begin = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .c_pipe = KOSM_HDR(KOSM_OP_S_COMPUTE_PIPELINE, 1, 12),
      .disp = {
         .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(struct kosm_s_dispatch), 0),
         .grid = {1, 1, 1}, .local = {1, 1, 1},
      },
      .c_end = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(Z, 1, 0, &cstream, sizeof(cstream));
   uint32_t zcm[6] = {KOSM_OP_COMMIT | 6u << 8, 0, 1, 0, 1, 0};
   rput(Z, zcm, sizeof(zcm));
   ctx_read(Z);
   ctx_close_at(Z, 421);
   if (!sentinel_ok())
      fail("sentinel failed after ctx_close with pending compiles");

   /* 5. kosm_host_stop while compiles and an encode-thread wait are pending. */
   const uint32_t W = 43;
   ctx_open_at(W, 896ull << 20, 431, 64u << 10);
   kh_pipe_async_test_hold_ms = 200;
   for (uint32_t i = 0; i < 4; i++) {
      char src[256];
      snprintf(src, sizeof(src),
               "#include <metal_stdlib>\nusing namespace metal;\n"
               "kernel void cs_main(uint tid [[thread_position_in_grid]]) { /* stop %u */ (void)tid; }\n",
               i);
      pipe_submit_msl(W, 8192 + i * 1024, 10 + i * 3, 11 + i * 3, "cs_main", src);
      pipe_submit_compute(W, 12 + i * 3, 11 + i * 3);
   }
   region_write(W, 1, 0, &cstream, sizeof(cstream));
   rput(W, zcm, sizeof(zcm));
   ctx_read(W);
   kosm_host_stop(H);
   kh_pipe_async_test_hold_ms = 0;

   printf("PASS pipe-async: K_SHOW %.2f ms during 120 ms compiles, end-to-end render+compute, "
          "early destroy, async refusal, close-while-pending, stop-while-pending, set_clock\n",
          show_ms);
   return 0;
}

static struct {
   pthread_mutex_t lock;
   pthread_cond_t cond;
   bool pending;
   _Atomic uint64_t next_seq;
   uint64_t target;
   bool missed;
   uint64_t isr_runs;
} irq_stress;

static void
irq_stress_hook(void)
{
   pthread_mutex_lock(&irq_stress.lock);
   irq_stress.pending = true;
   pthread_cond_signal(&irq_stress.cond);
   pthread_mutex_unlock(&irq_stress.lock);
}

static void *
irq_stress_producer(void *arg)
{
   uint32_t count = *(uint32_t *)arg;
   for (uint32_t i = 0; i < count; i++) {
      uint64_t seq = atomic_fetch_add_explicit(&irq_stress.next_seq, 1,
                                               memory_order_relaxed) + 1;
      kosm_host_shown(H, seq, 1);
      if ((i & 63u) == 0)
         sched_yield();
   }
   return NULL;
}

static void *
irq_stress_guest(void *arg)
{
   (void)arg;
   uint64_t seen = 0;
   while (seen < irq_stress.target) {
      pthread_mutex_lock(&irq_stress.lock);
      while (!irq_stress.pending) {
         struct timespec ts;
         clock_gettime(CLOCK_REALTIME, &ts);
         ts.tv_sec += 2;
         if (pthread_cond_timedwait(&irq_stress.cond, &irq_stress.lock, &ts) ==
             ETIMEDOUT) {
            irq_stress.missed = true;
            pthread_mutex_unlock(&irq_stress.lock);
            return NULL;
         }
      }
      irq_stress.pending = false;
      pthread_mutex_unlock(&irq_stress.lock);

      /* Mirror pvg_kosm_irq(): arm + full barrier BEFORE reading host state. */
      atomic_store_explicit((_Atomic uint32_t *)&kb->irq_state, KOSM_IRQ_ARMED,
                            memory_order_relaxed);
      atomic_thread_fence(memory_order_seq_cst);
      seen = atomic_load_explicit((_Atomic uint64_t *)&kb->shown_seq,
                                  memory_order_acquire);
      irq_stress.isr_runs++;
   }
   return NULL;
}

static int
test_irq_armed(void)
{
   start_helper(true);
   if (!(H->dp->caps.features & KOSM_FEATURE_IRQ_ARMED))
      fail("KOSM_FEATURE_IRQ_ARMED not advertised");

   /* 1. Legacy mode (irq_state == 0): every event fires raise_irq unconditionally. */
   atomic_store_explicit((_Atomic uint32_t *)&kb->irq_state, KOSM_IRQ_LEGACY,
                         memory_order_seq_cst);
   uint64_t cb0 = atomic_load(&irq_cb_count);
   uint64_t st0 = atomic_load(&H->st.irqs);
   uint64_t coal0 = atomic_load(&H->st.irqs_coalesced);
   uint64_t seq = atomic_load_explicit((_Atomic uint64_t *)&kb->shown_seq,
                                       memory_order_acquire);
   for (int i = 0; i < 10; i++)
      kosm_host_shown(H, ++seq, 1);
   if (atomic_load(&irq_cb_count) - cb0 != 10 ||
       atomic_load(&H->st.irqs) - st0 != 10 ||
       atomic_load(&H->st.irqs_coalesced) != coal0 ||
       atomic_load_explicit((_Atomic uint32_t *)&kb->irq_state,
                            memory_order_acquire) != KOSM_IRQ_LEGACY)
      fail("legacy irq_state=0 did not fire unconditionally");

   /* 2. Armed mode (1 -> 2): fires once, coalesces subsequent events until re-armed. */
   atomic_store_explicit((_Atomic uint32_t *)&kb->irq_state, KOSM_IRQ_ARMED,
                         memory_order_relaxed);
   atomic_thread_fence(memory_order_seq_cst);
   cb0 = atomic_load(&irq_cb_count);
   st0 = atomic_load(&H->st.irqs);
   coal0 = atomic_load(&H->st.irqs_coalesced);
   atomic_store_explicit((_Atomic uint32_t *)&kb->ctx_wait[SENT],
                         KOSM_WAIT_QUEUE, memory_order_release);
   for (int i = 0; i < 15; i++)
      kosm_host_shown(H, ++seq, 1);
   for (int i = 0; i < 5; i++)
      kh_maybe_irq(H->ctx[SENT], KOSM_WAIT_QUEUE);
   atomic_store_explicit((_Atomic uint32_t *)&kb->ctx_wait[SENT], 0,
                         memory_order_release);
   if (atomic_load(&irq_cb_count) - cb0 != 1 ||
       atomic_load(&H->st.irqs) - st0 != 1 ||
       atomic_load(&H->st.irqs_coalesced) - coal0 != 19 ||
       atomic_load_explicit((_Atomic uint32_t *)&kb->irq_state,
                            memory_order_acquire) != KOSM_IRQ_FIRED)
      fail("armed irq_state 1->2 coalescing mismatch");

   /* Re-arming allows the next IRQ to fire once again. */
   atomic_store_explicit((_Atomic uint32_t *)&kb->irq_state, KOSM_IRQ_ARMED,
                         memory_order_relaxed);
   atomic_thread_fence(memory_order_seq_cst);
   kosm_host_shown(H, ++seq, 1);
   if (atomic_load(&irq_cb_count) - cb0 != 2 ||
       atomic_load_explicit((_Atomic uint32_t *)&kb->irq_state,
                            memory_order_acquire) != KOSM_IRQ_FIRED)
      fail("re-armed irq_state did not fire");

   /* 3. Dekker race stress test: 2 concurrent host producers vs guest ISR loop. */
   memset(&irq_stress, 0, sizeof(irq_stress));
   pthread_mutex_init(&irq_stress.lock, NULL);
   pthread_cond_init(&irq_stress.cond, NULL);
   uint32_t per_producer = 10000;
   atomic_store(&irq_stress.next_seq, seq);
   irq_stress.target = seq + 2ull * per_producer;
   irq_hook = irq_stress_hook;
   atomic_store_explicit((_Atomic uint32_t *)&kb->irq_state, KOSM_IRQ_ARMED,
                         memory_order_relaxed);
   atomic_thread_fence(memory_order_seq_cst);
   coal0 = atomic_load(&H->st.irqs_coalesced);
   st0 = atomic_load(&H->st.irqs);

   pthread_t guest = 0, p1 = 0, p2 = 0;
   if (pthread_create(&guest, NULL, irq_stress_guest, NULL) ||
       pthread_create(&p1, NULL, irq_stress_producer, &per_producer) ||
       pthread_create(&p2, NULL, irq_stress_producer, &per_producer))
      fail("pthread_create failed in irq-armed stress test");
   pthread_join(p1, NULL);
   pthread_join(p2, NULL);
   pthread_join(guest, NULL);
   irq_hook = NULL;
   pthread_cond_destroy(&irq_stress.cond);
   pthread_mutex_destroy(&irq_stress.lock);

   uint64_t fired = atomic_load(&H->st.irqs) - st0;
   uint64_t coalesced = atomic_load(&H->st.irqs_coalesced) - coal0;
   if (irq_stress.missed)
      fail("Dekker race stress test missed a wakeup");
   if (fired + coalesced != 2ull * per_producer || coalesced == 0)
      fail("Dekker race stress test counts inconsistent");
   /* Restore legacy before sentinel/stop so normal teardown runs cleanly. */
   atomic_store_explicit((_Atomic uint32_t *)&kb->irq_state, KOSM_IRQ_LEGACY,
                         memory_order_seq_cst);
   if (!sentinel_ok())
      fail("sentinel failed after irq-armed test");
   kosm_host_stop(H);
   printf("PASS irq-armed: events=%u fired=%llu coalesced=%llu isr_runs=%llu\n",
          2u * per_producer, (unsigned long long)fired,
          (unsigned long long)coalesced, (unsigned long long)irq_stress.isr_runs);
   return 0;
}

/* ------------------------------------------------------------------------
 * Multi-commit coalescing tests (coalesce)
 * ------------------------------------------------------------------------ */

static void
rstage(uint32_t i, const void *rec, uint32_t len)
{
   struct kh_ctx *c = H->ctx[i];
   uint8_t *ring = c->block + c->ring_offset;
   const uint32_t rs = c->ring_size;
   uint32_t idx = (uint32_t)(hc[i].head & (rs - 1));
   if (len > rs - idx) {
      *(uint32_t *)(ring + idx) = 0;
      hc[i].head += rs - idx;
      idx = 0;
   }
   memcpy(ring + idx, rec, len);
   hc[i].head += len;
   hc[i].dirty = true;
}

static void
rflush_head(uint32_t i)
{
   struct kh_ctx *c = H->ctx[i];
   atomic_store_explicit((_Atomic uint64_t *)&c->hdr->ring_head, hc[i].head,
                         memory_order_release);
   kosm_host_kick(H);
}

static void
write_fill_stream_at(uint32_t ctx_idx, uint32_t stream_off, uint32_t dst_off,
                     uint32_t dst_len, uint8_t byte_val)
{
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_fill_buffer fill;
      uint32_t end_encoder, end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .fill = {
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), byte_val),
         .dst = {1, dst_off}, .length = dst_len,
      },
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(ctx_idx, 1, stream_off, &stream, sizeof(stream));
}

#include "kosm_host_multi_tests.h"
#include "kosm_host_crash_tests.h"
#include "kosm_host_ready_tests.h"
#include "kosm_host_progress_tests.h"
#include "kosm_host_parts_tests.h"
#include "kosm_host_alloc_tests.h"
#include "kosm_host_rt_tests.h"
#include "kosm_host_rt_pipeline_tests.h"
#include "kosm_host_policy_tests.h"
#include "kosm_host_heap_tests.h"
#include "kosm_host_wait_tests.h"

/* How many commits go in one submit follows the commits in flight
 * (kh_adaptive_coalesce_target): on an idle queue the first goes alone, and
 * what the next ones join depends on the GPU's pace. So that a burst's
 * batches are known, two commits are held in flight behind an event, and the
 * encode thread waits at a gate until the whole burst was handed to it. Not
 * with a GUESTHOUSE_KOSM_AHEAD too small for the held ones and a burst. */
struct coalesce_hold {
   struct kh_ctx *c;
   void *event;                         /* NULL: nothing is held */
   uint32_t gate;
};

static struct coalesce_hold
coalesce_hold(uint32_t ctx, uint64_t *commit_no)
{
   static uint32_t holds;
   struct coalesce_hold h = {.c = H->ctx[ctx], .gate = 32u + holds};
   if (kh_ahead() < 8)
      return h;
   const uint32_t id = 100u + holds, slot = 8u + holds;
   holds++;
   struct kosm_create_sync cs = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(cs), KOSM_SYNC_SHARED_EVENT),
      .id = id, .slot = slot, .pad = 0, .initial = kosm_u64_make(0),
   };
   rput(ctx, &cs, sizeof(cs));
   ctx_read(ctx);
   struct kh_obj *ev = kh_obj_get(h.c, id, KH_SHARED_EVENT);
   if (!ev || !ev->mtl)
      fail("coalesce: no event to hold commits with");
   h.event = ev->mtl;
   write_fill_stream_at(ctx, 12288u, 16384u, 256u, 0x11);
   struct kosm_queue_event wait = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT, KOSM_WORDS(wait), 0),
      .event = id, .value = kosm_u64_make(1),
   };
   rstage(ctx, &wait, sizeof(wait));
   parts_commit(ctx, ++*commit_no, 12288u);
   parts_commit(ctx, ++*commit_no, 12288u);
   rflush_head(ctx);
   WAIT("coalesce held commits submitted",
        atomic_load(&h.c->q[0].submitted_seq) >= *commit_no);
   struct kosm_queue_event gate = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0),
      .event = h.gate, .value = kosm_u64_make(1),
   };
   rstage(ctx, &gate, sizeof(gate));
   return h;
}

/* The burst up to commit last is encoded and submitted, the held commits
 * still in flight. */
static void
coalesce_encode(const struct coalesce_hold *h, uint64_t last)
{
   if (h->event) {
      WAIT("coalesce burst handed", h->c->q[0].handed >= last);
      atomic_store((_Atomic uint64_t *)(h->c->block + h->c->events_offset) + h->gate, 1);
   }
   WAIT("coalesce burst submitted", atomic_load(&h->c->q[0].submitted_seq) >= last);
}

static void
coalesce_release(const struct coalesce_hold *h)
{
   if (h->event)
      kh_x_signal_event_cpu(h->event, 1);
}

static int
test_coalesce(void)
{
   start_helper(true);
   const uint32_t max_c = kh_commit_coalesce_max();
   const uint32_t ahead = kh_ahead();
   const uint32_t C = 60, E = 61, CL = 62;
   struct kh_ctx *cc = ctx_open_at(C, 64ull << 20, 601, 256u << 10);
   struct kh_region *r1 = kh_region_get(cc, 1);
   if (!r1 || !r1->ptr)
      fail("coalesce: missing region 1");
   memset(r1->ptr + 65536, 0, 65536);

   /* 1. Back-to-back 16-commit burst with KOSM_COMMIT_FEEDBACK on every commit. */
   const uint64_t c0 = atomic_load(&H->st.coalesce_commits);
   const uint64_t s0 = atomic_load(&H->st.coalesce_submits);
   const uint64_t dis0 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_DISABLED]);
   const uint64_t ah0 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_AHEAD]);
   uint64_t commit_no = 0;
   for (uint32_t i = 0; i < 16; i++) {
      uint32_t soff = i * 64u;
      uint32_t doff = 65536u + i * 256u;
      write_fill_stream_at(C, soff, doff, 256u, (uint8_t)(0x10u + i));
      commit_no++;
      uint32_t rec[6] = {
         KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0,
         (uint32_t)commit_no, (uint32_t)(commit_no >> 32), 1, soff,
      };
      rstage(C, rec, sizeof(rec));
   }
   rflush_head(C);
   WAIT("coalesce burst 16 completed", ld(&cc->hdr->completed[0]) >= 16);
   WAIT("coalesce burst 16 feedback", ld(&cc->hdr->compl_head) >= 16);
   ctx_consumed(C);
   if (ctx_dead(cc))
      fail("coalesce: burst 16 context died");

   struct kosm_completion *compls = (void *)(cc->block + cc->compl_offset);
   for (uint32_t i = 0; i < 16; i++) {
      struct kosm_completion *cp = &compls[i & (cc->compl_count - 1)];
      if (cp->commit_no != i + 1 || cp->queue != 0 || cp->error != 0)
         fail("coalesce: completion record out of order or error");
      for (uint32_t b = 0; b < 256; b++) {
         if (r1->ptr[65536u + i * 256u + b] != (uint8_t)(0x10u + i))
            fail("coalesce: burst 16 output byte mismatch");
      }
   }
   const uint64_t burst_commits = atomic_load(&H->st.coalesce_commits) - c0;
   const uint64_t burst_submits = atomic_load(&H->st.coalesce_submits) - s0;
   const uint64_t max_batch = atomic_load(&H->st.coalesce_max_batch);
   if (burst_commits < 16)
      fail("coalesce: burst_commits < 16");
   if (max_c == 1) {
      if (burst_submits != burst_commits || max_batch != 1 ||
          atomic_load(&H->st.coalesce_flush[KH_FLUSH_DISABLED]) - dis0 < 16)
         fail("coalesce: COALESCE=0 did not force 1 commit per submit");
   } else if (ahead > (kh_coalesce_config_mode() ? 1u : 2u)) {
      /* adaptive: two pair up only behind a third in flight */
      if (burst_submits >= burst_commits || max_batch < 2 || max_batch > max_c)
         fail("coalesce: expected batching on 16-commit burst");
   } else {
      if (atomic_load(&H->st.coalesce_flush[KH_FLUSH_AHEAD]) - ah0 == 0 && burst_submits == 0)
         fail("coalesce: ahead=1 burst did not submit");
   }

   /* 2. >32 CB command-buffer cap split: 3 commits x 16 CBs = 48 CBs total. */
   struct coalesce_hold hold2 = coalesce_hold(C, &commit_no);
   const uint64_t mcb0 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_MAX_CMDS]);
   const uint64_t mcs0 = atomic_load(&H->st.coalesce_submits);
   for (uint32_t cb = 0; cb < 48; cb++)
      write_fill_stream_at(C, 4096u + cb * 64u, 73728u + cb * 64u, 64u, (uint8_t)(0x80u + cb));
   for (uint32_t ci = 0; ci < 3; ci++) {
      uint32_t rec[4 + 32] = {0};
      commit_no++;
      rec[0] = KOSM_HDR(KOSM_OP_COMMIT, 4 + 32,
                        (KOSM_COMMIT_FEEDBACK << 8) | (15u << 4) | 0u);
      rec[2] = (uint32_t)commit_no;
      rec[3] = (uint32_t)(commit_no >> 32);
      for (uint32_t k = 0; k < 16; k++) {
         rec[4 + 2 * k] = 1;
         rec[4 + 2 * k + 1] = 4096u + (ci * 16u + k) * 64u;
      }
      rstage(C, rec, sizeof(rec));
   }
   rflush_head(C);
   coalesce_encode(&hold2, commit_no);
   const uint64_t mcb = atomic_load(&H->st.coalesce_flush[KH_FLUSH_MAX_CMDS]) - mcb0;
   const uint64_t mcs = atomic_load(&H->st.coalesce_submits) - mcs0;
   coalesce_release(&hold2);
   WAIT("coalesce 48-CB split completed", ld(&cc->hdr->completed[0]) >= commit_no);
   ctx_consumed(C);
   if (ctx_dead(cc))
      fail("coalesce: 48-CB split context died");
   for (uint32_t cb = 0; cb < 48; cb++) {
      for (uint32_t b = 0; b < 64; b++) {
         if (r1->ptr[73728u + cb * 64u + b] != (uint8_t)(0x80u + cb))
            fail("coalesce: 48-CB output byte mismatch");
      }
   }
   if (atomic_load(&H->st.coalesce_max_cmds) > KH_COALESCE_MAX_CMDS)
      fail("coalesce: max_cmds exceeded KH_COALESCE_MAX_CMDS");
   if (max_c >= 3 && hold2.event &&
       (mcb != 1 || mcs != 2 ||
        atomic_load(&H->st.coalesce_max_cmds) != KH_COALESCE_MAX_CMDS))
      fail("coalesce: expected KH_FLUSH_MAX_CMDS split on 3x16 CB burst");

   /* 3. Interleaved QUEUE_SIGNAL / QUEUE_WAIT: must flush before event ops. */
   struct kosm_create_sync cs = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(cs), KOSM_SYNC_SHARED_EVENT),
      .id = 1, .slot = 0, .pad = 0, .initial = kosm_u64_make(0),
   };
   rput(C, &cs, sizeof(cs));
   ctx_read(C);
   write_fill_stream_at(C, 0, 81920u, 256u, 0x33);
   write_fill_stream_at(C, 64, 82176u, 256u, 0x44);
   write_fill_stream_at(C, 128, 82432u, 256u, 0x55);
   struct coalesce_hold hold3 = coalesce_hold(C, &commit_no);
   uint64_t c_sig1 = ++commit_no;
   uint32_t rec_s1[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0,
      (uint32_t)c_sig1, (uint32_t)(c_sig1 >> 32), 1, 0,
   };
   uint64_t c_sig2 = ++commit_no;
   uint32_t rec_s2[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0,
      (uint32_t)c_sig2, (uint32_t)(c_sig2 >> 32), 1, 64,
   };
   struct kosm_queue_event qsig = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_SIGNAL, KOSM_WORDS(qsig), 0),
      .event = 1, .value = kosm_u64_make(1),
   };
   struct kosm_queue_event qwait = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT, KOSM_WORDS(qwait), 0),
      .event = 1, .value = kosm_u64_make(2),
   };
   uint64_t c_after = ++commit_no;
   uint32_t rec_s3[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0,
      (uint32_t)c_after, (uint32_t)(c_after >> 32), 1, 128,
   };
   memset(r1->ptr + 81920u, 0, 768u);
   const uint64_t evf0 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_EVENT_OP]);
   const uint64_t evs0 = atomic_load(&H->st.coalesce_submits);
   rstage(C, rec_s1, sizeof(rec_s1));
   rstage(C, rec_s2, sizeof(rec_s2));
   rstage(C, &qsig, sizeof(qsig));
   rstage(C, &qwait, sizeof(qwait));
   rstage(C, rec_s3, sizeof(rec_s3));
   rflush_head(C);

   coalesce_encode(&hold3, c_after);
   const uint64_t evf = atomic_load(&H->st.coalesce_flush[KH_FLUSH_EVENT_OP]) - evf0;
   const uint64_t evs = atomic_load(&H->st.coalesce_submits) - evs0;
   coalesce_release(&hold3);
   uint64_t *ev_slots = (void *)(cc->block + cc->events_offset);
   WAIT("coalesce QUEUE_SIGNAL reached 1", ld(&ev_slots[0]) >= 1);
   if (r1->ptr[81920u] != 0x33 || r1->ptr[82176u] != 0x44)
      fail("coalesce: pre-signal commits did not execute before QUEUE_SIGNAL");
   if (r1->ptr[82432u] != 0x00 || ld(&cc->hdr->completed[0]) >= c_after)
      fail("coalesce: commit after QUEUE_WAIT ran ahead of event");
   if (max_c >= 3 && hold3.event && (evf != 1 || evs != 2))
      fail("coalesce: expected KH_FLUSH_EVENT_OP before QUEUE_SIGNAL");
   struct kosm_event_set es = {
      .hdr = KOSM_HDR(KOSM_OP_EVENT_SET, KOSM_WORDS(es), 0),
      .event = 1, .value = kosm_u64_make(2),
   };
   rput(C, &es, sizeof(es));
   WAIT("coalesce post-wait commit completed", ld(&cc->hdr->completed[0]) >= c_after);
   ctx_consumed(C);
   if (r1->ptr[81920u] != 0x33 || r1->ptr[82176u] != 0x44 || r1->ptr[82432u] != 0x55)
      fail("coalesce: interleaved signal/wait data mismatch");

   /* 4. SHOW_WAIT early flush: register show_wait_max on commit N while N+1..N+3 queued. */
   struct coalesce_hold hold4 = coalesce_hold(C, &commit_no);
   const uint64_t swf0 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_SHOW_WAIT]);
   const uint64_t sws0 = atomic_load(&H->st.coalesce_submits);
   const uint64_t wait_target = commit_no + 2;
   atomic_store_explicit(&cc->q[0].show_wait_max, wait_target, memory_order_release);
   for (uint32_t i = 0; i < 4; i++) {
      commit_no++;
      uint32_t rec[6] = {
         KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0,
         (uint32_t)commit_no, (uint32_t)(commit_no >> 32), 1, 0,
      };
      rstage(C, rec, sizeof(rec));
   }
   rflush_head(C);
   coalesce_encode(&hold4, commit_no);
   const uint64_t swf = atomic_load(&H->st.coalesce_flush[KH_FLUSH_SHOW_WAIT]) - swf0;
   const uint64_t sws = atomic_load(&H->st.coalesce_submits) - sws0;
   coalesce_release(&hold4);
   WAIT("coalesce SHOW_WAIT burst completed", ld(&cc->hdr->completed[0]) >= commit_no);
   ctx_consumed(C);
   if (max_c >= 3 && hold4.event && (swf != 1 || sws != 2))
      fail("coalesce: expected KH_FLUSH_SHOW_WAIT early flush");
   ctx_close_at(C, 601);

   /* 5. Mid-batch stream error: a valid commit (0x5a) pending when the next
    * one's stream has an invalid op. */
   struct kh_ctx *ce = ctx_open_at(E, 128ull << 20, 611, 64u << 10);
   struct kh_region *er1 = kh_region_get(ce, 1);
   memset(er1->ptr + 4096, 0, 4096);
   write_fill_stream_at(E, 0, 4096, 4096, 0x5a);
   uint32_t bad_stream[3] = {
      KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0), 0, KOSM_HDR(0xfe, 1, 0),
   };
   region_write(E, 1, 256, bad_stream, sizeof(bad_stream));
   uint64_t e_no = 0;
   struct coalesce_hold hold5 = coalesce_hold(E, &e_no);
   const uint64_t erf0 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_ERROR]);
   const uint64_t e_good = ++e_no, e_bad = ++e_no;
   parts_commit(E, e_good, 0);
   parts_commit(E, e_bad, 256);
   rflush_head(E);
   coalesce_encode(&hold5, e_bad);
   WAIT("mid-batch error refused", ld32(&ce->hdr->state) == KOSM_STATE_REFUSED);
   const uint64_t erf = atomic_load(&H->st.coalesce_flush[KH_FLUSH_ERROR]) - erf0;
   coalesce_release(&hold5);
   WAIT("mid-batch error both completed", ld(&ce->hdr->completed[0]) >= e_bad);
   WAIT("mid-batch error feedback written", ld(&ce->hdr->compl_head) >= e_bad);
   if (max_c >= 2 && hold5.event && erf != 1)
      fail("coalesce: expected KH_FLUSH_ERROR of the pending valid commit");
   struct kosm_completion *ec = (void *)(ce->block + ce->compl_offset);
   if (ec[e_good - 1].commit_no != e_good || ec[e_good - 1].error != 0)
      fail("coalesce: mid-batch error corrupted the prior valid commit");
   if (ec[e_bad - 1].commit_no != e_bad || ec[e_bad - 1].error == 0)
      fail("coalesce: mid-batch error did not mark the bad commit with error");
   for (uint32_t b = 0; b < 4096; b++) {
      if (er1->ptr[4096 + b] != 0x5a)
         fail("coalesce: the prior valid commit did not execute on GPU before error");
   }
   ctx_close_at(E, 611);

   /* 6. K_CTX_CLOSE mid-batch with queued burst behind a blocked event. */
   struct kh_ctx *ccl = ctx_open_at(CL, 192ull << 20, 621, 64u << 10);
   write_fill_stream_at(CL, 0, 4096, 256, 0x77);
   cs.id = 1;
   cs.slot = 0;
   rput(CL, &cs, sizeof(cs));
   struct kosm_queue_event hold = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT, KOSM_WORDS(hold), 0),
      .event = 1, .value = kosm_u64_make(1),
   };
   rput(CL, &hold, sizeof(hold));
   for (uint32_t i = 1; i <= 8; i++) {
      uint32_t rec[6] = {
         KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0, i, 0, 1, 0,
      };
      rstage(CL, rec, sizeof(rec));
   }
   rflush_head(CL);
   WAIT("close-mid-batch handed 8", ccl->q[0].handed >= 8);
   struct kh_obj *cev = kh_obj_get(ccl, 1, KH_SHARED_EVENT);
   if (cev && cev->mtl)
      kh_x_signal_event_cpu(cev->mtl, 1);
   ctx_close_at(CL, 621);

   if (!sentinel_ok())
      fail("coalesce: sentinel lost");

   const uint64_t tot_c = atomic_load(&H->st.coalesce_commits);
   const uint64_t tot_s = atomic_load(&H->st.coalesce_submits);
   const uint64_t tot_mb = atomic_load(&H->st.coalesce_max_batch);
   const uint64_t tot_mc = atomic_load(&H->st.coalesce_max_cmds);
   kosm_host_stop(H);
   printf("PASS coalesce (max_c=%u ahead=%u): commits=%llu submits=%llu avg=%.2f "
          "max_batch=%llu max_cmds=%llu\n",
          max_c, ahead, (unsigned long long)tot_c, (unsigned long long)tot_s,
          tot_s ? (double)tot_c / (double)tot_s : 0.0,
          (unsigned long long)tot_mb, (unsigned long long)tot_mc);
   return 0;
}

/* ------------------------------------------------------------------------
 * Cached ObjC IMP dispatch tests (imp-cache)
 * ------------------------------------------------------------------------ */

static uint64_t proxy_addr_seen;
static uint64_t proxy_idx_seen;
static uint64_t proxy_tex_seen;
static uint64_t proxy_tex_idx_seen;
static id proxy_forward_target;

static void
proxy_set_address(id self, SEL _cmd, uint64_t addr, uint64_t idx)
{
   (void)self;
   (void)_cmd;
   proxy_addr_seen = addr;
   proxy_idx_seen = idx;
}

static void
target_set_texture(id self, SEL _cmd, struct kh_mtl_resource_id tex, uint64_t idx)
{
   (void)self;
   (void)_cmd;
   proxy_tex_seen = tex._impl;
   proxy_tex_idx_seen = idx;
}

static id
proxy_forwarding_target(id self, SEL _cmd, SEL aSelector)
{
   (void)self;
   (void)_cmd;
   if (aSelector == sel_registerName("setTexture:atIndex:"))
      return proxy_forward_target;
   return nil;
}

static uint32_t
emit_imp_test_stream(uint8_t *dst, uint32_t tex_rt, uint32_t tex_samp,
                     uint32_t arg_tbl, uint32_t rpipe, uint32_t cpipe,
                     uint32_t dss, uint32_t fence_id,
                     uint64_t r1_gpu, uint32_t out_pix_off,
                     uint32_t out_comp_off, uint32_t out_copy_off,
                     uint32_t out_fill_off, uint32_t vis_off,
                     uint32_t idx_off, uint32_t draw_ind_off,
                     uint32_t draw_idx_ind_off, uint32_t disp_ind_off,
                     uint32_t ubo_off)
{
   uint32_t *w = (uint32_t *)dst;
   uint32_t n = 0;
#define EMIT(rec)                                                            \
   do {                                                                      \
      memcpy(w + n, &(rec), sizeof(rec));                                    \
      n += (uint32_t)(sizeof(rec) / 4);                                      \
   } while (0)
#define EMIT_U32(val)                                                        \
   do {                                                                      \
      w[n++] = (val);                                                        \
   } while (0)

   struct kosm_s_begin beg = {
      .hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(beg), 0),
   };
   EMIT(beg);

   /* 1. Compute pass: fill, copy, arg table addr/delta/texture, dispatches, barriers, fence */
   EMIT_U32(KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0));
   struct kosm_s_fill_buffer fb = {
      .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(fb), 0xab),
      .dst = {1, out_fill_off}, .length = 256,
   };
   EMIT(fb);
   struct kosm_s_barrier b_enc = {
      .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b_enc), KOSM_BARRIER_ENCODER_STAGES),
      .after = MTL_STAGE_BLIT, .before = MTL_STAGE_BLIT,
   };
   EMIT(b_enc);
   struct kosm_s_copy_buffer cp = {
      .hdr = KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(cp), 0),
      .src = {1, out_fill_off}, .dst = {1, out_copy_off}, .size = 256,
   };
   EMIT(cp);
   struct kosm_s_addr sa = {
      .hdr = KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(sa), 0),
      .table = arg_tbl, .address = kosm_u64_make(r1_gpu + out_comp_off),
   };
   EMIT(sa);
   struct kosm_s_addr sa1 = {
      .hdr = KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(sa1), 1),
      .table = arg_tbl, .address = kosm_u64_make(r1_gpu + ubo_off),
   };
   EMIT(sa1);
   /* delta +16 bytes on binding 1, then restore binding 1 */
   EMIT_U32(KOSM_HDR(KOSM_OP_S_ADDR_DELTA, 1, (1u << 14) | 1u));
   EMIT(sa1);
   struct kosm_s_texture stx = {
      .hdr = KOSM_HDR(KOSM_OP_S_TEXTURE, KOSM_WORDS(stx), 0),
      .table = arg_tbl, .texture = tex_samp,
   };
   EMIT(stx);
   struct kosm_s_table ctbl = {
      .hdr = KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(ctbl), 0),
      .table = arg_tbl,
   };
   EMIT(ctbl);
   EMIT_U32(KOSM_HDR(KOSM_OP_S_COMPUTE_PIPELINE, 1, cpipe));
   struct kosm_s_dispatch d_thr = {
      .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d_thr), 0),
      .grid = {16, 1, 1}, .local = {16, 1, 1},
   };
   EMIT(d_thr);
   struct kosm_s_barrier b_disp = {
      .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b_disp), KOSM_BARRIER_ENCODER_STAGES),
      .after = MTL_STAGE_DISPATCH, .before = MTL_STAGE_DISPATCH,
   };
   EMIT(b_disp);
   struct kosm_s_dispatch d_grp = {
      .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_GROUPS, KOSM_WORDS(d_grp), 0),
      .grid = {1, 1, 1}, .local = {16, 1, 1},
   };
   EMIT(d_grp);
   EMIT(b_disp);
   struct kosm_s_dispatch_indirect d_ind = {
      .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_INDIRECT, KOSM_WORDS(d_ind), 0),
      .indirect = kosm_u64_make(r1_gpu + disp_ind_off),
      .local = {16, 1, 1},
   };
   EMIT(d_ind);
   struct kosm_s_fence fu = {
      .hdr = KOSM_HDR(KOSM_OP_S_FENCE_UPDATE, KOSM_WORDS(fu), 0),
      .fence = fence_id, .stages = MTL_STAGE_DISPATCH | MTL_STAGE_BLIT,
   };
   EMIT(fu);
   struct kosm_s_barrier b_st = {
      .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b_st), KOSM_BARRIER_STAGES),
      .after = MTL_STAGE_DISPATCH | MTL_STAGE_BLIT,
      .before = MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT,
   };
   EMIT(b_st);
   EMIT_U32(KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));

   /* 2. Render pass: all cached render state setters + direct/indexed/indirect draws */
   struct {
      struct kosm_s_render_begin rb;
      struct kosm_attachment att;
      float clear[4];
   } rbeg = {
      .rb = {
         .hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN,
                         KOSM_WORDS(struct kosm_s_render_begin) +
                            KOSM_WORDS(struct kosm_attachment) + 4,
                         1u | (1u << 10) /* color 0 + visibility */),
         .width = 16, .height = 16, .layers = 1, .samples = 1,
         .visibility = {1, vis_off},
      },
      .att = {
         .texture = tex_rt,
         .actions = (2u << KOSM_ATT_LOAD_SHIFT) | (1u << KOSM_ATT_STORE_SHIFT) |
                    KOSM_ATT_CLEAR,
      },
      .clear = {0.0f, 0.0f, 0.0f, 1.0f},
   };
   EMIT(rbeg);
   struct kosm_s_fence fw = {
      .hdr = KOSM_HDR(KOSM_OP_S_FENCE_WAIT, KOSM_WORDS(fw), 0),
      .fence = fence_id, .stages = MTL_STAGE_VERTEX,
   };
   EMIT(fw);
   struct kosm_s_barrier b_q = {
      .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b_q), KOSM_BARRIER_QUEUE_STAGES),
      .after = MTL_STAGE_DISPATCH, .before = MTL_STAGE_VERTEX,
   };
   EMIT(b_q);
   EMIT_U32(KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, rpipe));
   struct kosm_s_table rtbl = {
      .hdr = KOSM_HDR(KOSM_OP_S_RENDER_TABLE, KOSM_WORDS(rtbl),
                      MTL_RENDER_STAGE_VERTEX | MTL_RENDER_STAGE_FRAGMENT),
      .table = arg_tbl,
   };
   EMIT(rtbl);
   EMIT_U32(KOSM_HDR(KOSM_OP_S_DEPTH_STENCIL, 1, dss));
   /* First set raster, then delta-change cull+winding+clip */
   EMIT_U32(KOSM_HDR(KOSM_OP_S_RASTER, 1, 1u | (1u << 2) | (1u << 3)));
   EMIT_U32(KOSM_HDR(KOSM_OP_S_RASTER, 1, 0u));
   EMIT_U32(KOSM_HDR(KOSM_OP_S_STENCIL_REF, 1, 0x0505u));
   struct kosm_s_depth_bias db = {
      .hdr = KOSM_HDR(KOSM_OP_S_DEPTH_BIAS, KOSM_WORDS(db), 0),
      .bias = 0.0f, .slope_scale = 0.0f, .clamp = 0.0f,
   };
   EMIT(db);
   struct kosm_s_blend_color bc = {
      .hdr = KOSM_HDR(KOSM_OP_S_BLEND_COLOR, KOSM_WORDS(bc), 0),
      .r = 0.25f, .g = 0.5f, .b = 0.75f, .a = 1.0f,
   };
   EMIT(bc);
   struct kosm_s_depth_bounds dbo = {
      .hdr = KOSM_HDR(KOSM_OP_S_DEPTH_BOUNDS, KOSM_WORDS(dbo), 0),
      .min = 0.0f, .max = 1.0f,
   };
   EMIT(dbo);
   EMIT_U32(KOSM_HDR(KOSM_OP_S_FILL_MODE, 1, 0));
   struct {
      uint32_t hdr;
      struct kosm_viewport vp;
   } svp = {
      .hdr = KOSM_HDR(KOSM_OP_S_VIEWPORTS, 1 + KOSM_WORDS(struct kosm_viewport), 1),
      .vp = {0.0, 0.0, 16.0, 16.0, 0.0, 1.0},
   };
   EMIT(svp);
   struct {
      uint32_t hdr;
      struct kosm_scissor sc;
   } ssc = {
      .hdr = KOSM_HDR(KOSM_OP_S_SCISSORS, 1 + KOSM_WORDS(struct kosm_scissor), 1),
      .sc = {0, 0, 16, 16},
   };
   EMIT(ssc);
   struct kosm_s_visibility_mode vm_on = {
      .hdr = KOSM_HDR(KOSM_OP_S_VISIBILITY_MODE, KOSM_WORDS(vm_on),
                      MTL_VISIBILITY_RESULT_MODE_COUNTING),
      .result = {1, vis_off},
   };
   EMIT(vm_on);
   struct kosm_s_draw dr = {
      .hdr = KOSM_HDR(KOSM_OP_S_DRAW, KOSM_WORDS(dr), MTL_PRIMITIVE_TYPE_TRIANGLE),
      .vertex_start = 0, .vertex_count = 3, .instance_count = 1, .base_instance = 0,
   };
   EMIT(dr);
   struct kosm_s_draw_short drs = {
      .hdr = KOSM_HDR(KOSM_OP_S_DRAW_SHORT, KOSM_WORDS(drs), MTL_PRIMITIVE_TYPE_TRIANGLE),
      .vertex_start = 0, .vertex_count = 3,
   };
   EMIT(drs);
   struct kosm_s_index_base ib = {
      .hdr = KOSM_HDR(KOSM_OP_S_INDEX_BASE, KOSM_WORDS(ib), 0),
      .address = kosm_u64_make(r1_gpu + idx_off), .length = kosm_u64_make(16),
   };
   EMIT(ib);
   struct kosm_s_draw_indexed dri = {
      .hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDEXED, KOSM_WORDS(dri),
                      MTL_PRIMITIVE_TYPE_TRIANGLE | (MTL_INDEX_TYPE_UINT16 << 3)),
      .index_count = 3, .instance_count = 1, .base_vertex = 0, .base_instance = 0,
      .index_address = kosm_u64_make(r1_gpu + idx_off), .index_length = kosm_u64_make(16),
   };
   EMIT(dri);
   struct kosm_s_draw_indexed_short dris = {
      .hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDEXED_SHORT, KOSM_WORDS(dris),
                      MTL_PRIMITIVE_TYPE_TRIANGLE | (MTL_INDEX_TYPE_UINT16 << 3)),
      .index_count = 3, .first_byte = 0, .base_vertex = 0,
   };
   EMIT(dris);
   struct kosm_s_indirect d_in = {
      .hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDIRECT, KOSM_WORDS(d_in), MTL_PRIMITIVE_TYPE_TRIANGLE),
      .indirect = kosm_u64_make(r1_gpu + draw_ind_off),
   };
   EMIT(d_in);
   struct kosm_s_draw_indexed_indirect di_in = {
      .hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDEXED_INDIRECT, KOSM_WORDS(di_in),
                      MTL_PRIMITIVE_TYPE_TRIANGLE | (MTL_INDEX_TYPE_UINT16 << 3)),
      .index_address = kosm_u64_make(r1_gpu + idx_off), .index_length = kosm_u64_make(16),
      .indirect = kosm_u64_make(r1_gpu + draw_idx_ind_off),
   };
   EMIT(di_in);
   struct kosm_s_visibility_mode vm_off = {
      .hdr = KOSM_HDR(KOSM_OP_S_VISIBILITY_MODE, KOSM_WORDS(vm_off),
                      MTL_VISIBILITY_RESULT_MODE_DISABLED),
      .result = {0, 0},
   };
   EMIT(vm_off);
   EMIT_U32(KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));

   /* 3. Copy rendered 16x16 BGRA8 texture into region 1 for pixel comparison */
   EMIT_U32(KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0));
   /* Metal 4 orders no encoders by itself: the copy waits for the pass by a
    * consumer barrier, as KosmicKrisp writes it */
   struct kosm_s_barrier b_rt = {
      .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b_rt), KOSM_BARRIER_QUEUE_STAGES),
      .after = MTL_STAGE_FRAGMENT, .before = MTL_STAGE_BLIT,
   };
   EMIT(b_rt);
   struct kosm_s_copy_buffer_texture ctb = {
      .hdr = KOSM_HDR(KOSM_OP_S_COPY_TEXTURE_BUFFER, KOSM_WORDS(ctb), 0),
      .buffer = {1, out_pix_off}, .texture = tex_rt,
      .stride = 16 * 4, .image_2d_bytes = 0, .level = 0, .slice = 0,
      .origin = {0, 0, 0}, .size = {16, 16, 1},
   };
   EMIT(ctb);
   EMIT_U32(KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
   EMIT_U32(KOSM_HDR(KOSM_OP_S_END, 1, 0));
#undef EMIT
#undef EMIT_U32
   return n * 4u;
}

static int
test_imp_cache(void)
{
   char sw_path[128];
   snprintf(sw_path, sizeof(sw_path), "/tmp/kfz-imp-sw-%d", (int)getpid());
   write_switch_file(sw_path, "0");
   unsetenv("GUESTHOUSE_KOSM_NO_SWITCH_FILES");
   setenv("GUESTHOUSE_KOSM_IMP_CACHE", "0", 1);
   setenv("GUESTHOUSE_KOSM_IMP_CACHE_FILE", sw_path, 1);
   /* Initialize switch before start_helper() sets GUESTHOUSE_KOSM_NO_SWITCH_FILES=1. */
   if (kh_imp_cache_enabled())
      fail("imp-cache: expected initially disabled via switch file");

   start_helper(true);

   /* Nil-receiver guard */
   if (kh_imp_arg_table(NULL) || kh_imp_render_enc(NULL) ||
       kh_imp_compute_enc(NULL) || kh_imp_cmdbuf(NULL))
      fail("imp-cache: NULL receiver did not return NULL");

   const uint32_t I = 65;
   struct kh_ctx *ci = ctx_open_at(I, 64ull << 20, 651, 256u << 10);
   struct kh_region *r1 = kh_region_get(ci, 1);
   if (!r1 || !r1->ptr || !r1->gpu)
      fail("imp-cache: missing region 1");
   memset(r1->ptr, 0, 256u << 10);

   /* Objects: 10=RT texture, 11=sampled texture, 12=arg table, 13=DSS, 14=fence,
    * 1/2=VS, 3/4=FS, 5=render pipeline, 6/7=CS, 8=compute pipeline. */
   struct kosm_create_texture rt = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(rt), 0),
      .id = 10, .serial = 1, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8,
      .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
      .usage = 0x05 /* ShaderRead | RenderTarget */, .memory = {KOSM_REGION_PRIVATE, 0},
   };
   rput(I, &rt, sizeof(rt));
   struct kosm_create_texture st = rt;
   st.id = 11;
   st.serial = 2;
   st.usage = 0x01; /* ShaderRead */
   rput(I, &st, sizeof(st));

   struct kosm_create_argument_table at = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(at), 4 /* max_textures */),
      .id = 12, .max_buffers = 4,
   };
   rput(I, &at, sizeof(at));

   struct kosm_create_depth_stencil ds = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_DEPTH_STENCIL, KOSM_WORDS(ds), 0),
      .id = 13, .depth_compare = 7 /* Always */, .depth_write = 0,
   };
   rput(I, &ds, sizeof(ds));

   struct kosm_create_sync fn = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(fn), KOSM_SYNC_FENCE),
      .id = 14,
   };
   rput(I, &fn, sizeof(fn));

   const char *vs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "vertex float4 vs_main(uint vid [[vertex_id]]) {\n"
      "   const float2 p[3] = {float2(-1,-1), float2(3,-1), float2(-1,3)};\n"
      "   return float4(p[vid % 3], 0.0, 1.0);\n"
      "}\n";
   const char *fs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "fragment float4 fs_main(constant uint *u [[buffer(1)]]) {\n"
      "   uint v = u[0];\n"
      "   return float4(float((v >> 0) & 255) / 255.0, float((v >> 8) & 255) / 255.0,\n"
      "                 float((v >> 16) & 255) / 255.0, 1.0);\n"
      "}\n";
   const char *cs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void cs_main(device uint *out [[buffer(0)]], constant uint *u [[buffer(1)]],\n"
      "                    uint tid [[thread_position_in_grid]]) {\n"
      "   if (tid < 16) out[tid] += u[0] + tid;\n"
      "}\n";
   pipe_submit_msl(I, 4096, 1, 2, "vs_main", vs_src);
   pipe_submit_msl(I, 8192, 3, 4, "fs_main", fs_src);
   pipe_submit_render(I, 5, 2, 4);
   pipe_submit_msl(I, 12288, 6, 7, "cs_main", cs_src);
   pipe_submit_compute(I, 8, 7);
   ctx_consumed(I);
   if (ctx_dead(ci))
      fail("imp-cache: object creation refused");

   /* Shared input data in region 1 */
   const uint32_t ubo_off = 16384;
   const uint32_t idx_off = 16512;
   const uint32_t draw_ind_off = 16640;
   const uint32_t draw_idx_ind_off = 16768;
   const uint32_t disp_ind_off = 16896;
   uint32_t ubo_val = 0x004080c0u;
   memcpy(r1->ptr + ubo_off, &ubo_val, 4);
   uint16_t indices[4] = {0, 1, 2, 0};
   memcpy(r1->ptr + idx_off, indices, sizeof(indices));
   uint32_t draw_ind[4] = {3, 1, 0, 0};
   memcpy(r1->ptr + draw_ind_off, draw_ind, sizeof(draw_ind));
   uint32_t draw_idx_ind[5] = {3, 1, 0, 0, 0};
   memcpy(r1->ptr + draw_idx_ind_off, draw_idx_ind, sizeof(draw_idx_ind));
   uint32_t disp_ind[3] = {1, 1, 1};
   memcpy(r1->ptr + disp_ind_off, disp_ind, sizeof(disp_ind));

   /* Pass A: IMP_CACHE=0 (legacy objc_msgSend) -> outputs at 64 KiB.. */
   const uint32_t s0_off = 32768;
   emit_imp_test_stream(r1->ptr + s0_off, 10, 11, 12, 5, 8, 13, 14, r1->gpu,
                        65536, 73728, 74240, 74752, 75264,
                        idx_off, draw_ind_off, draw_idx_ind_off, disp_ind_off, ubo_off);
   uint32_t cm1[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0, 1, 0, 1, s0_off,
   };
   rput(I, cm1, sizeof(cm1));
   WAIT("imp-cache pass A (disabled)", ld(&ci->hdr->completed[0]) >= 1);
   ctx_consumed(I);
   if (ctx_dead(ci) || atomic_load(&H->st.refusals) != 0)
      fail("imp-cache: pass A failed");

   /* Dynamic switch file toggle 0 -> 1 */
   write_switch_file(sw_path, "1");
   usleep(270000);
   if (!kh_imp_cache_enabled())
      fail("imp-cache: dynamic switch file 0 -> 1 did not take effect");

   /* Pass B: IMP_CACHE=1 (cached IMPs) -> outputs at 96 KiB.. */
   const uint32_t s1_off = 40960;
   emit_imp_test_stream(r1->ptr + s1_off, 10, 11, 12, 5, 8, 13, 14, r1->gpu,
                        98304, 106496, 107008, 107520, 108032,
                        idx_off, draw_ind_off, draw_idx_ind_off, disp_ind_off, ubo_off);
   uint32_t cm2[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0, 2, 0, 1, s1_off,
   };
   rput(I, cm2, sizeof(cm2));
   WAIT("imp-cache pass B (enabled)", ld(&ci->hdr->completed[0]) >= 2);
   ctx_consumed(I);
   if (ctx_dead(ci) || atomic_load(&H->st.refusals) != 0)
      fail("imp-cache: pass B failed");

   /* Verify bit-identical outputs (pixels, compute, copy, fill, visibility). */
   if (memcmp(r1->ptr + 65536, r1->ptr + 98304, 16 * 16 * 4) != 0)
      fail("imp-cache: rendered pixels differ between IMP_CACHE=0 and 1");
   if (memcmp(r1->ptr + 73728, r1->ptr + 106496, 64) != 0)
      fail("imp-cache: compute output differs between IMP_CACHE=0 and 1");
   if (memcmp(r1->ptr + 74240, r1->ptr + 107008, 256) != 0)
      fail("imp-cache: copy buffer differs between IMP_CACHE=0 and 1");
   if (memcmp(r1->ptr + 74752, r1->ptr + 107520, 256) != 0)
      fail("imp-cache: fill buffer differs between IMP_CACHE=0 and 1");
   if (memcmp(r1->ptr + 75264, r1->ptr + 108032, 8) != 0)
      fail("imp-cache: visibility result differs between IMP_CACHE=0 and 1");
   /* Sanity check that rendering and compute actually produced non-zero results. */
   uint32_t px0 = 0, c0_val = 0;
   memcpy(&px0, r1->ptr + 98304, 4);
   memcpy(&c0_val, r1->ptr + 106496, 4);
   if (px0 == 0 || c0_val != 3u * ubo_val || r1->ptr[107008] != 0xab)
      fail("imp-cache: unexpected rendered/compute/copy output values");

   uint32_t c_arg = 0, c_render = 0, c_compute = 0, c_cb = 0;
   kh_imp_class_counts(&c_arg, &c_render, &c_compute, &c_cb);
   if (c_arg < 1 || c_render < 1 || c_compute < 1 || c_cb < 1)
      fail("imp-cache: expected >= 1 cached class per Metal interface");

   /* Dynamic switch file toggle 1 -> 0 -> 1 */
   write_switch_file(sw_path, "0");
   usleep(270000);
   if (kh_imp_cache_enabled())
      fail("imp-cache: dynamic switch file 1 -> 0 did not take effect");
   uint32_t cm3[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0, 3, 0, 1, s0_off,
   };
   rput(I, cm3, sizeof(cm3));
   WAIT("imp-cache pass C (toggled off)", ld(&ci->hdr->completed[0]) >= 3);

   write_switch_file(sw_path, "1");
   usleep(270000);
   if (!kh_imp_cache_enabled())
      fail("imp-cache: dynamic switch file 0 -> 1 (second) did not take effect");
   uint32_t cm4[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0, 4, 0, 1, s1_off,
   };
   rput(I, cm4, sizeof(cm4));
   WAIT("imp-cache pass D (toggled on)", ld(&ci->hdr->completed[0]) >= 4);
   ctx_consumed(I);

   /* 2. Synthetic ObjC proxy class switching & _objc_msgForward guard. */
   Class ns_obj = objc_getClass("NSObject");
   Class tgt_cls = objc_allocateClassPair(ns_obj, "KosmTestArgTableTarget", 0);
   class_addMethod(tgt_cls, sel_registerName("setTexture:atIndex:"),
                   (IMP)target_set_texture, "v@:{?=Q}Q");
   objc_registerClassPair(tgt_cls);

   Class prx_cls = objc_allocateClassPair(ns_obj, "KosmTestArgTableProxy", 0);
   class_addMethod(prx_cls, sel_registerName("setAddress:atIndex:"),
                   (IMP)proxy_set_address, "v@:QQ");
   class_addMethod(prx_cls, sel_registerName("setTexture:atIndex:"),
                   _objc_msgForward, "v@:{?=Q}Q");
   class_addMethod(prx_cls, sel_registerName("forwardingTargetForSelector:"),
                   (IMP)proxy_forwarding_target, "@@::");
   objc_registerClassPair(prx_cls);

   id (*alloc_fn)(Class, SEL) = (id (*)(Class, SEL))objc_msgSend;
   id (*init_fn)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
   void (*rel_fn)(id, SEL) = (void (*)(id, SEL))objc_msgSend;
   proxy_forward_target = init_fn(alloc_fn(tgt_cls, sel_registerName("alloc")),
                                  sel_registerName("init"));
   id proxy = init_fn(alloc_fn(prx_cls, sel_registerName("alloc")),
                      sel_registerName("init"));

   const struct kh_arg_table_imps *pi = kh_imp_arg_table((void *)proxy);
   uint32_t c_arg2 = 0;
   kh_imp_class_counts(&c_arg2, NULL, NULL, NULL);
   if (!pi || pi->cls != (void *)prx_cls || c_arg2 != c_arg + 1)
      fail("imp-cache: proxy did not populate distinct second class slot");
   if (!pi->set_address)
      fail("imp-cache: direct proxy selector setAddress:atIndex: was not cached");
   if (pi->set_texture != NULL)
      fail("imp-cache: forwarded selector _objc_msgForward was not rejected");
   if (pi->set_resource != NULL)
      fail("imp-cache: unimplemented selector was not NULL");

   proxy_addr_seen = proxy_idx_seen = proxy_tex_seen = proxy_tex_idx_seen = 0;
   pi->set_address((void *)proxy, pi->sel_set_address, 0xdeadbeef00ull, 3);
   if (proxy_addr_seen != 0xdeadbeef00ull || proxy_idx_seen != 3)
      fail("imp-cache: direct cached IMP invocation on proxy failed");

   /* Forwarded selector falls back cleanly via objc_msgSend. */
   void (*send_tex)(id, SEL, struct kh_mtl_resource_id, uint64_t) =
      (void (*)(id, SEL, struct kh_mtl_resource_id, uint64_t))objc_msgSend;
   send_tex(proxy, sel_registerName("setTexture:atIndex:"),
            (struct kh_mtl_resource_id){0x123456789abcdef0ull}, 2);
   if (proxy_tex_seen != 0x123456789abcdef0ull || proxy_tex_idx_seen != 2)
      fail("imp-cache: forwarded fallback via objc_msgSend failed");

   rel_fn(proxy, sel_registerName("release"));
   rel_fn(proxy_forward_target, sel_registerName("release"));
   proxy_forward_target = nil;

   ctx_close_at(I, 651);
   if (!sentinel_ok())
      fail("imp-cache: sentinel lost");
   kosm_host_stop(H);
   unlink(sw_path);

   printf("PASS imp-cache: bit-identical render+compute+blit (0 vs 1), dynamic toggle 0->1->0->1, "
          "proxy class-switch + _objc_msgForward guard, classes(arg=%u render=%u compute=%u cb=%u)\n",
          c_arg2, c_render, c_compute, c_cb);
   return 0;
}

#include "kosm_host_format_tests.h"
/* kh_view_class against Metal: a view of every format of a texture of every
 * format, where Metal's assertion (a SIGABRT) is its no. Of a 2D, a 2D array
 * and a 3D texture. */
static sigjmp_buf view_no;

static void
view_abort(int sig)
{
   (void)sig;
   siglongjmp(view_no, 1);
}

static int
test_view_formats(void)
{
   id (*send)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
   void (*set)(id, SEL, uint64_t) = (void (*)(id, SEL, uint64_t))objc_msgSend;
   id (*make)(id, SEL, id) = (id (*)(id, SEL, id))objc_msgSend;
   static const uint32_t types[][2] = {{MTL_TEXTURE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D},
                                       {MTL_TEXTURE_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_ARRAY},
                                       {MTL_TEXTURE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D}};
   void *pool = kh_x_pool_push();
   id dev = (id)mtl_device_create();
   if (!dev)
      fail("view-formats: no device");
   void (*was)(int) = signal(SIGABRT, view_abort);
   const int err = dup(2), null = open("/dev/null", O_WRONLY);
   dup2(null, 2); /* a line of Metal's for each no */
   volatile uint32_t yes = 0, no = 0, wrong = 0;
   for (volatile uint32_t u = 0; u < 2; u++)    /* made for views in other formats, or not */
   for (volatile uint32_t t = 0; t < 3; t++)
      for (volatile uint32_t i = 0; i < KOSM_PIXEL_FORMATS; i++) {
         const struct kh_format *f = kh_format(i);
         if (!f)
            continue;
         id d = send(send((id)objc_getClass("MTLTextureDescriptor"), sel_registerName("new")),
                     sel_registerName("autorelease"));
         set(d, sel_registerName("setTextureType:"), types[t][0]);
         set(d, sel_registerName("setPixelFormat:"), i);
         set(d, sel_registerName("setWidth:"), 64);
         set(d, sel_registerName("setHeight:"), 64);
         set(d, sel_registerName("setStorageMode:"), 2 /* private */);
         set(d, sel_registerName("setUsage:"), u ? 0x1 : 0x11 /* read, format view */);
         void *volatile parent = NULL;
         if (!sigsetjmp(view_no, 1))
            parent = (void *)make(dev, sel_registerName("newTextureWithDescriptor:"), d);
         if (!parent)
            continue; /* no such texture (a 3D depth texture) */
         for (volatile uint32_t j = 0; j < KOSM_PIXEL_FORMATS; j++) {
            const struct kh_format *g = kh_format(j);
            if (!g)
               continue;
            struct kk_view_layout l = {.view_type = (VkImageViewType)types[t][1],
                                       .sample_count_sa = 1, .num_levels = 1, .array_len = 1};
            l.format.mtl = j;
            volatile bool takes = false;
            if (!sigsetjmp(view_no, 1)) {
               void *v = mtl_new_texture_view_with(parent, &l, false);
               takes = v != NULL;
               if (v)
                  mtl_release(v);
            }
            takes ? yes++ : no++;
            if (takes != (kh_view_class(f) == kh_view_class(g) &&
                          (!u || kh_linear_format(i) == kh_linear_format(j)))) {
               wrong++;
               printf("view-formats: type %u, usage %u, format %u as %u: Metal %s\n", types[t][0], u, i, j,
                      takes ? "makes it" : "does not");
            }
         }
         mtl_release(parent);
      }
   dup2(err, 2);
   close(err);
   close(null);
   signal(SIGABRT, was);
   kh_x_pool_drain(&pool);
   printf("view-formats: %u views Metal makes, %u it does not, %u where the check differs\n",
          yes, no, wrong);
   if (wrong || !yes || !no)
      fail("view-formats");
   puts("PASS view-formats");
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc < 2)
      fail("run|split|fuzz|child|one|min ... (see the file's head)");
   uint32_t n = sizeof(self);
   if (_NSGetExecutablePath(self, &n))
      fail("no path to self");
   const char *lv = getenv("KOSM_FUZZ_LOG");
   if (lv)
      log_level = atoi(lv);
   if (!strcmp(argv[1], "map-show"))
      return test_map(NULL);
   if (!strcmp(argv[1], "map-life") && argc == 3)
      return test_map(argv[2]);
   if (!strcmp(argv[1], "gpu-busy"))
      return test_gpu_busy();
   if (!strcmp(argv[1], "irq-armed"))
      return test_irq_armed();
   if (!strcmp(argv[1], "ray-query"))
      return test_ray_query();
   if (!strcmp(argv[1], "rt-v2"))
      return test_rt_v2(argc - 2, argv + 2);
   if (!strcmp(argv[1], "rt-pipeline"))
      return test_rt_pipeline(argc - 2, argv + 2);
   if (!strcmp(argv[1], "policy"))
      return test_policy(argc - 2, argv + 2);
   if (!strcmp(argv[1], "coalesce"))
      return test_coalesce();
   if (!strcmp(argv[1], "multi"))
      return test_multi(argc - 2, argv + 2);
   if (!strcmp(argv[1], "parts"))
      return test_parts(argc - 2, argv + 2);
   if (!strcmp(argv[1], "view-formats"))
      return test_view_formats();
   if (!strcmp(argv[1], "quit") && argc == 4) {
      start_helper(true);
      return alloc_quit((uint32_t)atoi(argv[2]), atof(argv[3]));
   }
   if (!strcmp(argv[1], "cost")) {
      start_helper(true);
      return alloc_cost(argc > 2 ? (uint32_t)atoi(argv[2]) : 120);
   }
   if (!strcmp(argv[1], "imp-cache"))
      return test_imp_cache();
   if (!strcmp(argv[1], "queue-wait-ctx"))
      return test_queue_wait_ctx();
   if (!strcmp(argv[1], "mesh-range"))
      return test_mesh_range(argc > 2 ? (uint32_t)atoi(argv[2]) : 100000);
   if (!strcmp(argv[1], "attachments"))
      return test_attachments(argc > 2 ? argv[2] : NULL);
   if (!strcmp(argv[1], "draw-formats"))
      return test_draw_formats(argc > 2 ? argv[2] : NULL);
   if (!strcmp(argv[1], "unbound"))
      return test_unbound(argc > 2 ? argv[2] : NULL);
   if (!strcmp(argv[1], "pipeline-quit"))
      return test_pipeline_quit();
   if (!strcmp(argv[1], "pipeline-formats"))
      return test_pipeline_formats();
   if (!strcmp(argv[1], "ready"))
      return test_ready();
   if (!strcmp(argv[1], "ready-stop"))
      return test_ready_stop();
   if (!strcmp(argv[1], "progress"))
      return test_progress(argc < 3 || strcmp(argv[2], "no-workers"));
   if (!strcmp(argv[1], "crashes"))
      return test_crashes();
   if (!strcmp(argv[1], "pipe-async"))
      return test_pipe_async();
   if (!strcmp(argv[1], "heaps"))
      return test_heaps();
   if (!strcmp(argv[1], "waits"))
      return test_waits();
   if (!strcmp(argv[1], "closex"))
      return test_closex(argc - 2, argv + 2);
   if (!strcmp(argv[1], "close"))
      return test_close(argc - 2, argv + 2);
   if (!strcmp(argv[1], "run"))
      return cmd_run(argc - 2, argv + 2);
   if (!strcmp(argv[1], "split"))
      return cmd_split(argc - 2, argv + 2);
   if (!strcmp(argv[1], "fuzz"))
      return cmd_fuzz(argc - 2, argv + 2);
   if (!strcmp(argv[1], "seeds") && argc == 3)
      return cmd_seeds(argv[2]);
   if (!strcmp(argv[1], "child"))
      return cmd_child(argc - 2, argv + 2);
   if (!strcmp(argv[1], "one"))
      return cmd_one(argc - 2, argv + 2);
   if (!strcmp(argv[1], "min"))
      return cmd_min(argc - 2, argv + 2);
   fail("unknown command");
}
