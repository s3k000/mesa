/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * For tests on a Mac without a guest: the kernel seam of the guest's half
 * (kosm_guest_kernel.h) with the real helper's half in the same process.
 * KOSM_HOST names libkosm_host.dylib, which is loaded with symbols of its own
 * (both halves have a function mtl_...). This file is QEMU and the guest's
 * kernel to both: "guest physical" addresses are the process's own.
 *
 * Built in place of kosm_guest_kernel.c with -Dkosmickrisp-bridge=kosm on
 * macOS. There is no window system, no dma-buf and no sync_file. One process
 * is one guest, so nothing here says how two of them get along.
 */
#include "../../kosm_guest_kernel.h"
#include "../../kosm_guest_wsi.h"
#include "../kosm_host.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define LOAD_ACQ(p) __atomic_load_n(p, __ATOMIC_ACQUIRE)

#define KB_SIZE    (1u << 20)
#define KRING_SIZE (64u << 10)
#define REGIONS    4096u

static struct {
   pthread_mutex_t lock;
   pthread_cond_t moved;
   void *lib;
   struct kosm_host *host;
   void (*kick)(struct kosm_host *);
   struct kosm_device_page *page;
   struct kosm_kernel_block *kb;
   uint8_t *kring;
   uint64_t khead;
   uint32_t contexts, serials;
} M = {.lock = PTHREAD_MUTEX_INITIALIZER, .moved = PTHREAD_COND_INITIALIZER};

struct region {
   void *cpu;
   uint64_t size;
   uint32_t free_seq; /* given up with this number, else 0 */
};

struct kosm_loopback { /* a context of ours */
   uint32_t index, serial;
   uint32_t region_serial, free_seq;
   struct region region[REGIONS];
};

static void *
pages(uint64_t size)
{
   void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
   return p == MAP_FAILED ? NULL : p;
}

static void *
map_cb(void *user, uint32_t ctx, uint32_t region, uint32_t kind, uint64_t where, uint64_t size)
{
   return kind == KOSM_REGION_GUEST ? (void *)(uintptr_t)where : NULL;
}

static void
irq_cb(void *user)
{
   pthread_mutex_lock(&M.lock);
   pthread_cond_broadcast(&M.moved);
   pthread_mutex_unlock(&M.lock);
}

static void
log_cb(void *user, int level, const char *line)
{
   fprintf(stderr, "helper[%d]: %s\n", level, line);
}

/* lock held */
static int
start(void)
{
   if (M.host)
      return 0;
   const char *path = getenv("KOSM_HOST");
   M.lib = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST) : NULL;
   if (!M.lib) {
      fprintf(stderr, "kosm in process: KOSM_HOST: %s\n", path ? dlerror() : "not set");
      return -ENODEV;
   }
   struct kosm_host *(*go)(const struct kosm_host_config *) = dlsym(M.lib, "kosm_host_start");
   M.kick = dlsym(M.lib, "kosm_host_kick");
   M.page = pages(KOSM_HOST_PAGE);
   M.kb = pages(KB_SIZE);
   if (!go || !M.kick || !M.page || !M.kb)
      return -ENODEV;
   setenv("GUESTHOUSE_KOSM_NO_SWITCH_FILES", "1", 0);
   M.kb->kring_offset = KB_SIZE - KRING_SIZE;
   M.kb->kring_size = KRING_SIZE;
   M.kring = (uint8_t *)M.kb + M.kb->kring_offset;
   const char *level = getenv("KOSM_HOST_LOG");
   const struct kosm_host_config cfg = {
      .struct_size = sizeof(cfg), .abi = KOSM_HOST_ABI,
      .device_page = M.page, .kernel_block = M.kb, .kernel_block_size = KB_SIZE,
      .doorbell_fd = -1, .helper_epoch = 1,
      .map = map_cb, .raise_irq = irq_cb, .log = log_cb,
      .log_level = level ? atoi(level) : KOSM_HOST_LOG_WARN, .archive_path = "",
   };
   M.host = go(&cfg);
   return M.host ? 0 : -ENODEV;
}

static void
nap(void)
{
   nanosleep(&(struct timespec){0, 20000}, NULL);
}

/* lock held: a record for the helper's kernel ring, taken when this returns */
static void
tell(const void *rec, uint32_t len)
{
   uint32_t at = (uint32_t)(M.khead & (KRING_SIZE - 1));
   if (len > KRING_SIZE - at) { /* the ring is always empty here */
      *(uint32_t *)(M.kring + at) = 0;
      M.khead += KRING_SIZE - at;
      at = 0;
   }
   memcpy(M.kring + at, rec, len);
   M.khead += len;
   __atomic_store_n(&M.kb->kring_head, M.khead, __ATOMIC_RELEASE);
   M.kick(M.host);
   while (LOAD_ACQ(&M.kb->kring_tail) != M.khead) {
      pthread_mutex_unlock(&M.lock); /* irq_cb wants it */
      nap();
      pthread_mutex_lock(&M.lock);
   }
}

int
kosm_kernel_open(struct kosm_kernel *k)
{
   memset(k, 0, sizeof(*k));
   k->fd = -1;
   struct kosm_loopback *c = calloc(1, sizeof(*c));
   const uint32_t values = 262144, events = 65536, ring = 4u << 20;
   const uint64_t ring_at = 64u << 10, compl_at = ring_at + ring, values_at = compl_at + (64u << 10),
                  events_at = values_at + values * sizeof(struct kosm_value_slot),
                  regions_at = events_at + events * 8ull,
                  size = (regions_at + REGIONS * sizeof(struct kosm_region_slot) + KOSM_HOST_PAGE - 1) &
                         ~(uint64_t)(KOSM_HOST_PAGE - 1);
   uint8_t *block = pages(size);
   if (!c || !block) {
      free(c);
      return -ENOMEM;
   }
   pthread_mutex_lock(&M.lock);
   int err = start();
   if (!err && M.contexts >= KOSM_MAX_CONTEXTS)
      err = -EBUSY;
   if (err) {
      pthread_mutex_unlock(&M.lock);
      munmap(block, size);
      free(c);
      return err;
   }
   c->index = M.contexts++;
   c->serial = ++M.serials;
   struct kosm_ctx_header *h = (void *)block;
   h->magic = KOSM_MAGIC;
   h->version = KOSM_VERSION;
   h->ctx_index = c->index;
   h->queues = KOSM_MAX_QUEUES;
   h->ring_offset = (uint32_t)ring_at;
   h->ring_size = ring;
   h->compl_offset = (uint32_t)compl_at;
   h->compl_count = 1024;
   h->values_offset = (uint32_t)values_at;
   h->values_count = values;
   h->events_offset = (uint32_t)events_at;
   h->events_count = events;
   h->regions_offset = (uint32_t)regions_at;
   h->regions_count = REGIONS;
   h->block_size = (uint32_t)size;
   const struct kosm_k_ctx_open o = {
      .hdr = KOSM_HDR(KOSM_OP_K_CTX_OPEN, KOSM_WORDS(o), c->index), .version = KOSM_VERSION,
      .gpa = kosm_u64_make((uintptr_t)block), .size = (uint32_t)size, .pid = 1, .open_serial = c->serial,
      .queues = h->queues, .ring_offset = h->ring_offset, .ring_size = h->ring_size,
      .compl_offset = h->compl_offset, .compl_count = h->compl_count,
      .values_offset = h->values_offset, .values_count = h->values_count,
      .events_offset = h->events_offset, .events_count = h->events_count,
      .regions_offset = h->regions_offset, .regions_count = h->regions_count, .kind = KOSM_REGION_GUEST,
   };
   tell(&o, sizeof(o));
   pthread_mutex_unlock(&M.lock);

   k->loop = c;
   k->page = M.page;
   k->header = h;
   k->block = block;
   k->block_size = h->block_size;
   k->ctx_index = c->index;
   k->version = KOSM_VERSION;
   k->queues = h->queues;
   k->ring_size = h->ring_size;
   k->compl_count = h->compl_count;
   k->values_count = h->values_count;
   k->events_count = h->events_count;
   k->regions_count = h->regions_count;
   k->ring = block + h->ring_offset;
   k->compl = (void *)(block + h->compl_offset);
   k->values = (void *)(block + h->values_offset);
   k->events = (void *)(block + h->events_offset);
   k->regions = (void *)(block + h->regions_offset);
   return 0;
}

void
kosm_kernel_close(struct kosm_kernel *k)
{
   struct kosm_loopback *c = k->loop;
   if (!c)
      return;
   const struct kosm_k_ctx_close r = {KOSM_HDR(KOSM_OP_K_CTX_CLOSE, KOSM_WORDS(r), c->index), c->serial};
   pthread_mutex_lock(&M.lock);
   tell(&r, sizeof(r));
   pthread_mutex_unlock(&M.lock);
   while (LOAD_ACQ(&M.kb->ctx[c->index].closed) != c->serial)
      nap();
   for (uint32_t i = 0; i < REGIONS; i++)
      if (c->region[i].cpu)
         munmap(c->region[i].cpu, c->region[i].size);
   munmap(k->block, k->block_size);
   free(c);
   k->loop = NULL; /* the index is not used again */
}

/* lock held */
static void
reap(struct kosm_loopback *c)
{
   const uint64_t done = LOAD_ACQ(&M.kb->ctx[c->index].free_done);
   for (uint32_t i = 0; i < REGIONS; i++) {
      struct region *r = &c->region[i];
      if (r->free_seq && r->free_seq <= done) {
         munmap(r->cpu, r->size);
         *r = (struct region){0};
      }
   }
}

int
kosm_kernel_region(struct kosm_kernel *k, uint64_t size, uint32_t flags, uint32_t *region,
                   uint32_t *serial, void **cpu)
{
   struct kosm_loopback *c = k->loop;
   size = (size + KOSM_HOST_PAGE - 1) & ~(uint64_t)(KOSM_HOST_PAGE - 1);
   void *p = pages(size);
   if (!p)
      return -ENOMEM;
   pthread_mutex_lock(&M.lock);
   reap(c);
   uint32_t id = 1;
   while (id < REGIONS && c->region[id].cpu)
      id++;
   if (id == REGIONS) {
      pthread_mutex_unlock(&M.lock);
      munmap(p, size);
      return -ENOSPC;
   }
   c->region[id] = (struct region){p, size, 0};
   const struct kosm_k_region_new r = {
      .hdr = KOSM_HDR(KOSM_OP_K_REGION_NEW, KOSM_WORDS(r), c->index), .region = id,
      .serial = ++c->region_serial, .kind = KOSM_REGION_GUEST, .flags = flags, .size = (uint32_t)size,
      .where = kosm_u64_make((uintptr_t)p),
   };
   tell(&r, sizeof(r));
   pthread_mutex_unlock(&M.lock);
   *region = id;
   *serial = r.serial;
   *cpu = p;
   return 0;
}

void
kosm_kernel_region_free(struct kosm_kernel *k, uint32_t region, uint32_t serial, void *cpu,
                        uint64_t size)
{
   struct kosm_loopback *c = k->loop;
   pthread_mutex_lock(&M.lock);
   const struct kosm_k_region_free r = {
      .hdr = KOSM_HDR(KOSM_OP_K_REGION_FREE, KOSM_WORDS(r), c->index), .region = region,
      .serial = serial, .free_seq = ++c->free_seq,
   };
   c->region[region].free_seq = r.free_seq;
   tell(&r, sizeof(r));
   reap(c);
   pthread_mutex_unlock(&M.lock);
}

static bool
reached(const struct kosm_kernel *k, uint32_t what, uint32_t index, uint64_t value)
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
kosm_kernel_wait(struct kosm_kernel *k, uint32_t what, uint32_t index, uint64_t value,
                 int64_t timeout_ns)
{
   const uint64_t end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + (uint64_t)(timeout_ns < 0 ? 0 : timeout_ns);
   for (;;) {
      const uint32_t state = LOAD_ACQ(&k->header->state);
      if (state != KOSM_STATE_OK)
         return state == KOSM_STATE_HELPER_GONE ? -ENODEV : -EIO;
      if (reached(k, what, index, value))
         return 0;
      if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= end)
         return -ETIME;
      nap();
   }
}

int kosm_kernel_fence(struct kosm_kernel *k, uint32_t queue, uint64_t no) { return -EOPNOTSUPP; }
int kosm_kernel_gate(struct kosm_kernel *k, int fd, uint32_t *event, uint64_t *value) { return -EOPNOTSUPP; }

int
kosm_kernel_fence_info(struct kosm_kernel *k, int fd, uint32_t *flags_out, uint32_t *ctx_index,
                       uint32_t *queue, uint32_t *open_serial, uint64_t *commit_no)
{
   return -EOPNOTSUPP;
}

void
kosm_kernel_ring_doorbell(struct kosm_kernel *k)
{
   M.kick(M.host);
}

/* ---- no window system -------------------------------------------------- */

int kosm_wsi_surface_new(struct kosm_kernel *k, uint32_t width, uint32_t height,
                         struct kosm_wsi_surface *out) { return -ENODEV; }
int kosm_wsi_surface_import_handle(struct kosm_kernel *k, uint32_t handle, struct kosm_wsi_surface *out,
                                   bool *is_surface) { return -ENODEV; }
int kosm_wsi_memory_import_handle(struct kosm_kernel *k, uint32_t handle,
                                  struct kosm_wsi_surface *out) { return -ENODEV; }
bool kosm_wsi_takes_memory(struct kosm_kernel *k) { return false; }
int kosm_wsi_surface_import(struct kosm_kernel *k, int fd, struct kosm_wsi_surface *out,
                            bool *is_surface) { return -ENODEV; }
void *kosm_wsi_surface_map(struct kosm_kernel *k, struct kosm_wsi_surface *s) { return NULL; }
int kosm_wsi_surface_export(struct kosm_kernel *k, const struct kosm_wsi_surface *s) { return -ENODEV; }
void kosm_wsi_surface_free(struct kosm_kernel *k, struct kosm_wsi_surface *s) {}
int kosm_wsi_last_fence(struct kosm_kernel *k, uint32_t queue, uint64_t commit_no) { return -1; }
bool kosm_wsi_gate_acquire(struct kosm_kernel *k, int fd, uint32_t *slot, uint64_t *value) { return false; }
bool kosm_wsi_wait_acquire(struct kosm_kernel *k, int fd, struct kosm_wsi_wait *out) { return false; }
bool kosm_wsi_fence_in(struct kosm_kernel *k, struct kosm_wsi_gates *gates, int fd) { return false; }
uint32_t kosm_wsi_waits_take(struct kosm_wsi_gates *gates, struct kosm_wsi_wait *out,
                             uint32_t room) { return 0; }
uint32_t kosm_wsi_gates_take(struct kosm_wsi_gates *gates, uint32_t queue, struct kosm_queue_event *out,
                             uint32_t room) { return 0; }
