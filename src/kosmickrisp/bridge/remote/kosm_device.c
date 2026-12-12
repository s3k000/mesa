/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: the device, its context ring, ids, waits, completions,
 * regions and the caps the helper wrote into the device page.
 */
#include "kosm_guest.h"

#include "c11/threads.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#else
#include "util/os_time.h"
#endif

#include "kosmickrisp/bridge/ns_process_info.h"
#include "util/u_math.h"

bool kosm_debug;

/* The caps of the first device, for ns_is_os_version_at_least, which is
 * asked of no device. */
static const struct kosm_caps *kosm_first_caps;

void *
kosm_object_new(size_t size, enum kosm_type type,
               void (*destroy)(struct kosm_object *object))
{
   struct kosm_object *object = calloc(1, size);
   if (object == NULL)
      return NULL;
   object->type = type;
   object->refs = 1;
   object->destroy = destroy;
   return object;
}

void *
mtl_retain(void *handle)
{
   struct kosm_object *object = handle;
   if (object != NULL)
      __atomic_add_fetch(&object->refs, 1, __ATOMIC_RELAXED);
   return handle;
}

void
mtl_release(void *handle)
{
   struct kosm_object *object = handle;
   if (object != NULL &&
       __atomic_sub_fetch(&object->refs, 1, __ATOMIC_ACQ_REL) == 0) {
      if (object->destroy)
         object->destroy(object);
      free(object);
   }
}

mtl_texture *
mtl_drawable_get_texture(void *drawable_ptr)
{
   /* No CAMetalLayer in a guest: WSI goes through surface regions. */
   return NULL;
}

bool
ns_is_os_version_at_least(uint32_t major, uint32_t minor, uint32_t patch)
{
   const struct kosm_caps *caps = kosm_first_caps;
   if (!caps)
      return false;
   return caps->os_version >= ((major << 16) | (minor << 8) | patch);
}

/* --- ids ----------------------------------------------------------------- */

uint32_t
kosm_new_id(struct kosm_device *dev, bool value)
{
   uint32_t id = 0;
   pthread_mutex_lock(&dev->id_lock);
   struct util_dynarray *free_ids =
      value ? &dev->free_value_ids : &dev->free_ids;
   if (util_dynarray_num_elements(free_ids, uint32_t)) {
      id = util_dynarray_pop(free_ids, uint32_t);
   } else if (value) {
      if (dev->next_value_id < dev->k.values_count)
         id = dev->next_value_id++;
   } else if (dev->next_id <= KOSM_ID_MAX) {
      id = dev->next_id++;
   }
   pthread_mutex_unlock(&dev->id_lock);
   if (!id)
      fprintf(stderr, "kosm: no %s id left\n", value ? "value" : "object");
   return id;
}

uint32_t
kosm_next_serial(struct kosm_device *dev)
{
   return __atomic_add_fetch(&dev->serial, 1, __ATOMIC_RELAXED);
}

/* --- the context ring ---------------------------------------------------- */

bool
kosm_device_ok(struct kosm_device *dev)
{
   bool ok = LOAD_ACQ(&dev->k.header->state) == KOSM_STATE_OK &&
             LOAD_ACQ(&dev->k.page->helper_state) == KOSM_HELPER_READY;
   if (!ok && !__atomic_exchange_n(&dev->lost_said, true, __ATOMIC_RELAXED)) {
      const struct kosm_ctx_header *h = dev->k.header;
      fprintf(stderr,
              "kosm: the context is lost: state %u, error %u at %llu (op "
              "0x%02x, detail %u), helper state %u\n",
              h->state, h->error, (unsigned long long)h->error_pos, h->error_op,
              h->error_detail, dev->k.page->helper_state);
   }
   return ok;
}

void
kosm_publish_locked(struct kosm_device *dev)
{
   if (dev->unpublished == 0)
      return;
   dev->unpublished = 0;
   STORE_REL(&dev->k.header->ring_head, dev->head);
   FULL_BARRIER();
   if (LOAD_ACQ(&dev->k.page->helper_sleeping))
      kosm_kernel_ring_doorbell(&dev->k);
}

void
kosm_publish(struct kosm_device *dev)
{
   pthread_mutex_lock(&dev->ring_lock);
   kosm_publish_locked(dev);
   pthread_mutex_unlock(&dev->ring_lock);
}

static bool
kosm_cond(struct kosm_device *dev, uint32_t what, uint32_t index, uint64_t value)
{
   const struct kosm_ctx_header *h = dev->k.header;
   switch (what) {
   case KOSM_WAIT_QUEUE:
      return LOAD_ACQ(&h->completed[index]) >= value;
   case KOSM_WAIT_EVENT:
      return LOAD_ACQ(&dev->k.events[index]) >= value;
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

static uint64_t
kosm_now(void)
{
#ifdef _WIN32
   return (uint64_t)os_time_get_nano();
#else
   struct timespec t;
   clock_gettime(CLOCK_MONOTONIC, &t);
   return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
#endif
}

static void
kosm_sleep_ns(int64_t ns)
{
#ifdef _WIN32
   os_time_sleep(ns > 1000 ? ns / 1000 : 1);
#else
   struct timespec t = {0, (long)ns};
   nanosleep(&t, NULL);
#endif
}

/* Every wait W1-W6 of PROTOCOL.md 4: publish, spin a while, then sleep in
 * the kernel; any change of the context's or the helper's state ends it.
 * timeout_ns < 0: no end. Returns 0, -ETIME or -EIO. */
int
kosm_wait(struct kosm_device *dev, uint32_t what, uint32_t index, uint64_t value,
         int64_t timeout_ns)
{
   kosm_publish(dev);
   /* KOSM_WAIT_SPIN_US (0): spin that long before the kernel. Measured:
    * 30 us saved no interrupt in the cube or the CS2-like load (the GPU
    * takes longer) and cost guest CPU, so the default is the short spin.
    * KOSM_VALUE_SPIN_US (100) for a value (W1, W2: an object's resource id,
    * a region slot): the ring thread answers a create in ~10 us, while the
    * kernel's sleep and the interrupt that ends it cost ~85 us. A sampled
    * view made and written into a descriptor at once took 92-98 us, with
    * this spin 9-12 us. */
   static int64_t spin_ns = -1, value_spin_ns = -1;
   if (spin_ns < 0) {
      const char *e = getenv("KOSM_WAIT_SPIN_US");
      const char *v = getenv("KOSM_VALUE_SPIN_US");
      value_spin_ns = (v ? atoll(v) : 100) * 1000;
      spin_ns = (e ? atoll(e) : 0) * 1000;
   }
   const uint64_t spin_end =
      kosm_now() + (uint64_t)(what == KOSM_WAIT_VALUE ? value_spin_ns : spin_ns);
   for (unsigned i = 0;; i++) {
      if (kosm_cond(dev, what, index, value))
         return 0;
      if (!kosm_device_ok(dev))
         return -EIO;
      if ((i & 15) == 15 && kosm_now() >= spin_end)
         break;
#if defined(__aarch64__)
      __asm__ volatile("yield");
#elif defined(__x86_64__) && !defined(__arm64ec__) && !defined(_M_ARM64EC)
      __builtin_ia32_pause();
#endif
   }
   const uint64_t end = timeout_ns < 0 ? UINT64_MAX : kosm_now() + timeout_ns;
   bool kernel_knows = true;
   for (;;) {
      if (kosm_cond(dev, what, index, value))
         return 0;
      if (!kosm_device_ok(dev))
         return -EIO;
      uint64_t now = kosm_now();
      if (now >= end)
         return -ETIME;
      uint64_t slice = MIN2(end - now, 100000000ull);
      if (kernel_knows) {
         int ret = kosm_kernel_wait(&dev->k, what, index, value, (int64_t)slice);
         if (ret == -EINVAL) {
            kernel_knows = false;
         } else if (ret == -EIO || ret == -ENODEV) {
            kosm_device_ok(dev);
            return -EIO;
         }
      } else {
         kosm_sleep_ns(20000);
      }
   }
}

static void
flush_destroys_locked(struct kosm_device *dev);

/* Room for a record of `bytes` at the head, under ring_lock: a record never
 * wraps (PAD to the end), and a full ring waits for the helper (W6). */
void *
kosm_ring_reserve(struct kosm_device *dev, uint32_t bytes)
{
   struct kosm_kernel *k = &dev->k;
   const uint32_t size = k->ring_size;
   if (dev->lost || bytes > sizeof(dev->scratch))
      return dev->scratch;
   for (;;) {
      uint32_t at = (uint32_t)(dev->head & (size - 1));
      uint32_t need = bytes + (at + bytes > size ? size - at : 0);
      uint64_t tail = LOAD_ACQ(&k->header->ring_tail);
      if (dev->head + need - tail <= size) {
         if (at + bytes > size) {
            uint32_t pad = KOSM_HDR(KOSM_OP_PAD, 0, 0);
            memcpy(k->ring + at, &pad, 4);
            dev->head += size - at;
            at = 0;
         }
         return k->ring + at;
      }
      /* W6: the helper is a whole ring behind */
      kosm_publish_locked(dev);
      pthread_mutex_unlock(&dev->ring_lock);
      int ret = kosm_wait(dev, KOSM_WAIT_CONSUMED, 0,
                         dev->head + need - size, 1000000000ll);
      pthread_mutex_lock(&dev->ring_lock);
      if (ret == -EIO) {
         /* the context is lost and nobody reads the ring: records go to a
          * scratch place from now on */
         dev->lost = true;
         return dev->scratch;
      }
   }
}

/* After the bytes of a reserved record are written. */
void
kosm_ring_commit(struct kosm_device *dev, bool publish)
{
   if (dev->lost)
      return;
   /* the length is in the record's header */
   uint32_t at = (uint32_t)(dev->head & (dev->k.ring_size - 1));
   uint32_t h;
   memcpy(&h, dev->k.ring + at, 4);
   dev->head += kosm_hdr_words(h) * 4;
   if (++dev->unpublished >= 16 || publish)
      kosm_publish_locked(dev);
}

/* Returns the ring position right after the record. */
uint64_t
kosm_ring_write(struct kosm_device *dev, const void *rec, uint32_t bytes,
               bool publish)
{
   pthread_mutex_lock(&dev->ring_lock);
   flush_destroys_locked(dev);
   void *p = kosm_ring_reserve(dev, bytes);
   memcpy(p, rec, bytes);
   kosm_ring_commit(dev, publish);
   const uint64_t end = dev->head;
   pthread_mutex_unlock(&dev->ring_lock);
   return end;
}

/* PROTOCOL.md 3: a region's free never overtakes a record written before it
 * that names the region. The helper drains the kernel ring, where the free
 * goes, before it decodes the context rings; a free that came first would
 * leave the record a region it does not know (KWin's screen and cursor
 * surfaces, 2026-12-03). pos is the ring position after the last such record
 * (0: none). That record went out published (texture_new), so this waits
 * one pass of the helper at most, and mostly not at all. A lost context or a
 * gone helper reads nothing more: then the free goes out at once, and after
 * 5 s anyway (said on stderr). */
void
kosm_ring_read_wait(struct kosm_device *dev, uint64_t pos)
{
   const struct kosm_ctx_header *h = dev->k.header;
   if (!pos || LOAD_ACQ(&h->ring_tail) >= pos)
      return;
   kosm_publish(dev);
   const uint64_t end = kosm_now() + 5000000000ull;
   for (unsigned i = 0;; i++) {
      if (LOAD_ACQ(&h->ring_tail) >= pos || !kosm_device_ok(dev))
         return;
      if (i < 256) {
#if defined(__aarch64__) || defined(__arm64ec__) || defined(_M_ARM64EC)
         __asm__ volatile("yield");
#elif defined(__x86_64__)
         __builtin_ia32_pause();
#endif
         continue;
      }
      if (kosm_now() >= end) {
         fprintf(stderr, "kosm: the helper read the ring only to %llu of %llu "
                 "in 5 s; a region is freed anyway\n",
                 (unsigned long long)LOAD_ACQ(&h->ring_tail),
                 (unsigned long long)pos);
         return;
      }
      kosm_sleep_ns(20000);
   }
}

/* DESTROY records for the ids due one, up to 250 a record; the ids are free
 * again right after (PROTOCOL.md 3). */
static void
flush_destroys_locked(struct kosm_device *dev)
{
   unsigned n = util_dynarray_num_elements(&dev->destroys, uint32_t);
   if (n == 0)
      return;
   uint32_t *ids = util_dynarray_begin(&dev->destroys);
   for (unsigned i = 0; i < n; i += 250) {
      unsigned c = MIN2(n - i, 250);
      uint32_t *p = kosm_ring_reserve(dev, 4 + 4 * c);
      p[0] = KOSM_HDR(KOSM_OP_DESTROY, 1 + c, c);
      memcpy(p + 1, ids + i, 4 * c);
      kosm_ring_commit(dev, false);
   }
   pthread_mutex_lock(&dev->id_lock);
   for (unsigned i = 0; i < n; i++) {
      if (ids[i] < dev->k.values_count)
         util_dynarray_append(&dev->free_value_ids, ids[i]);
      else
         util_dynarray_append(&dev->free_ids, ids[i]);
   }
   pthread_mutex_unlock(&dev->id_lock);
   util_dynarray_clear(&dev->destroys);
}

static void
due_destroy(struct kosm_device *dev, const uint32_t *ids, unsigned n)
{
   if (n == 0)
      return;
   pthread_mutex_lock(&dev->ring_lock);
   util_dynarray_append_array(&dev->destroys, uint32_t, ids, n);
   if (util_dynarray_num_elements(&dev->destroys, uint32_t) >= 250)
      flush_destroys_locked(dev);
   pthread_mutex_unlock(&dev->ring_lock);
}

/* An object of the helper's that the guest let go of (PROTOCOL.md 3). */
void
kosm_hobj_release(struct kosm_device *dev, struct kosm_hobj *h)
{
   if (!h->id)
      return;
   if (h->last_rec) {
      pthread_mutex_lock(&dev->life_lock);
      struct kosm_rec *rec = _mesa_hash_table_u64_search(dev->recs, h->last_rec);
      if (rec) {
         util_dynarray_append(&rec->deferred, h->id);
         pthread_mutex_unlock(&dev->life_lock);
         return;
      }
      pthread_mutex_unlock(&dev->life_lock);
   }
   due_destroy(dev, &h->id, 1);
}

/* A recording completed, or was dropped without a commit: what it held
 * back may go. */
void
kosm_rec_done(struct kosm_device *dev, struct kosm_rec *rec)
{
   pthread_mutex_lock(&dev->life_lock);
   _mesa_hash_table_u64_remove(dev->recs, rec->no);
   pthread_mutex_unlock(&dev->life_lock);
   due_destroy(dev, util_dynarray_begin(&rec->deferred),
               util_dynarray_num_elements(&rec->deferred, uint32_t));
   util_dynarray_fini(&rec->deferred);
   free(rec);
}

/* --- completions --------------------------------------------------------- */

static void
pending_free(struct kosm_device *dev, struct kosm_pending *p,
             enum mtl_command_queue_error error)
{
   /* a command buffer that could not be recorded whole ran as an empty
    * stream (mtl_command_queue_commit): the device is lost for Vulkan */
   if (!error && p->failed)
      error = MTL_COMMAND_QUEUE_ERROR_INTERNAL;
   /* timestamps: the commit's GPU end time, before anyone is told it
    * is done; never less than the one before, so they rise */
   if (util_dynarray_num_elements(&p->stamps, uint64_t *)) {
      if (!error && !(p->have_record && p->record.error)) {
         uint64_t t = p->have_record ? p->record.gpu_end_ns : 0;
         uint64_t last = LOAD_ACQ(&dev->last_stamp);
         do {
            if (t <= last)
               t = last + 1;
         } while (!__atomic_compare_exchange_n(&dev->last_stamp, &last, t,
                                               false, __ATOMIC_ACQ_REL,
                                               __ATOMIC_ACQUIRE));
         util_dynarray_foreach(&p->stamps, uint64_t *, at)
            STORE_REL(*at, t);
      }
      util_dynarray_fini(&p->stamps);
   }
   util_dynarray_foreach(&p->callbacks, struct kosm_feedback, f) {
      struct mtl_feedback_data data = {
         .user_data = f->data,
         .error_message = p->failed ? "kosm could not record a command buffer whole; it was not run"
                          : error ? "the kosm context is lost" : "",
         .gpu_start = p->have_record ? p->record.gpu_start_ns / 1e9 : 0.0,
         .gpu_end = p->have_record ? p->record.gpu_end_ns / 1e9 : 0.0,
         .error = error ? error
                        : (p->have_record
                              ? (enum mtl_command_queue_error)p->record.error
                              : MTL_COMMAND_QUEUE_ERROR_NONE),
      };
      f->callback(&data);
   }
   util_dynarray_foreach(&p->recs, struct kosm_rec *, rec)
      kosm_rec_complete(dev, *rec);
   util_dynarray_fini(&p->callbacks);
   util_dynarray_fini(&p->recs);
   free(p);
}

/* Takes what the helper finished: completion records, completed[] per
 * queue; runs the feedback, lets go of what the commits held. */
void
kosm_device_poll(struct kosm_device *dev)
{
   struct kosm_ctx_header *h = dev->k.header;
   struct util_dynarray done;
   util_dynarray_init(&done, NULL);
   const bool ok = kosm_device_ok(dev);

   pthread_mutex_lock(&dev->queue_lock);
   uint64_t head = LOAD_ACQ(&h->compl_head);
   if (head - dev->compl_tail > dev->k.compl_count)
      head = dev->compl_tail; /* nonsense from the helper: ignore */
   for (; dev->compl_tail < head; dev->compl_tail++) {
      const struct kosm_completion *c =
         &dev->k.compl[dev->compl_tail & (dev->k.compl_count - 1)];
      if (c->queue >= KOSM_MAX_QUEUES || !dev->queues[c->queue])
         continue;
      struct kosm_queue *q = dev->queues[c->queue];
      unsigned n = util_dynarray_num_elements(&q->pending, struct kosm_pending *);
      for (unsigned i = q->pending_head; i < n; i++) {
         struct kosm_pending *p =
            *util_dynarray_element(&q->pending, struct kosm_pending *, i);
         if (p->commit_no == c->commit_no) {
            p->record = *c;
            p->have_record = true;
            break;
         }
      }
   }
   STORE_REL(&h->compl_tail, dev->compl_tail);
   for (unsigned qi = 0; qi < KOSM_MAX_QUEUES; qi++) {
      struct kosm_queue *q = dev->queues[qi];
      if (!q)
         continue;
      uint64_t completed = LOAD_ACQ(&h->completed[qi]);
      unsigned n = util_dynarray_num_elements(&q->pending, struct kosm_pending *);
      while (q->pending_head < n) {
         struct kosm_pending *p = *util_dynarray_element(
            &q->pending, struct kosm_pending *, q->pending_head);
         if (ok && (p->commit_no > completed || (p->feedback && !p->have_record)))
            break;
         if (p->feedback)
            dev->feedback_in_flight--;
         util_dynarray_append(&done, p);
         q->pending_head++;
      }
      if (q->pending_head == n) {
         util_dynarray_clear(&q->pending);
         q->pending_head = 0;
      }
   }
   pthread_cond_broadcast(&dev->queue_cond);
   pthread_mutex_unlock(&dev->queue_lock);

   util_dynarray_foreach(&done, struct kosm_pending *, p)
      pending_free(dev, *p, ok ? MTL_COMMAND_QUEUE_ERROR_NONE
                               : MTL_COMMAND_QUEUE_ERROR_INTERNAL);
   util_dynarray_fini(&done);

   pthread_mutex_lock(&dev->mem_lock);
   kosm_chunks_reclaim_locked(dev);
   pthread_mutex_unlock(&dev->mem_lock);
}

/* The drain thread: sleeps until the newest commit is done and runs the
 * feedback in time (PROTOCOL.md 5). */
static void *
drain_thread(void *data)
{
   struct kosm_device *dev = data;
   for (;;) {
      pthread_mutex_lock(&dev->queue_lock);
      struct kosm_pending *oldest = NULL;
      while (!dev->drain_stop) {
         for (unsigned qi = 0; qi < KOSM_MAX_QUEUES && !oldest; qi++) {
            struct kosm_queue *q = dev->queues[qi];
            if (q && q->pending_head < util_dynarray_num_elements(
                                          &q->pending, struct kosm_pending *))
               oldest = *util_dynarray_element(&q->pending, struct kosm_pending *,
                                               q->pending_head);
         }
         if (oldest)
            break;
         pthread_cond_wait(&dev->queue_cond, &dev->queue_lock);
      }
      if (dev->drain_stop) {
         pthread_mutex_unlock(&dev->queue_lock);
         return NULL;
      }
      /* wait for the queue's newest commit, not its oldest: the helper
       * completes a queue in order, so one wake (one interrupt) takes all
       * of them; their feedback only lets go of command buffers */
      const uint32_t queue = oldest->queue;
      struct kosm_queue *oq = dev->queues[queue];
      const struct kosm_pending *newest = *util_dynarray_element(
         &oq->pending, struct kosm_pending *,
         util_dynarray_num_elements(&oq->pending, struct kosm_pending *) - 1);
      const uint64_t no = newest->commit_no;
      const bool feedback = newest->feedback;
      const uint64_t tail = dev->compl_tail;
      pthread_mutex_unlock(&dev->queue_lock);

      /* KOSM_DRAIN_NAP_US (500; 0: the kernel): nap and look instead of
       * sleeping in the kernel, so the helper raises no interrupt for this
       * thread (a QUEUE waiter gets one at every completion of the queue:
       * 24 an image in the CS2-like load, 1 with the naps; QEMU -0.9 ms) */
      static int64_t drain_nap_ns = -1;
      if (drain_nap_ns < 0) {
         const char *e = getenv("KOSM_DRAIN_NAP_US");
         drain_nap_ns = (e ? atoll(e) : 500) * 1000;
      }
      int ret;
      if (drain_nap_ns > 0) {
         kosm_publish(dev);
         const uint64_t end = kosm_now() + 100000000ull;
         ret = -ETIME;
         for (;;) {
            if (kosm_cond(dev, KOSM_WAIT_QUEUE, queue, no)) {
               ret = 0;
               break;
            }
            if (!kosm_device_ok(dev)) {
               ret = -EIO;
               break;
            }
            if (kosm_now() >= end)
               break;
            kosm_sleep_ns(drain_nap_ns);
         }
      } else {
         ret = kosm_wait(dev, KOSM_WAIT_QUEUE, queue, no, 100000000ll);
      }
      if (ret == 0 && feedback)
         ret = kosm_wait(dev, KOSM_WAIT_COMPL, 0, tail, 10000000ll);
      kosm_device_poll(dev);
      if (ret == -EIO) {
         /* lost: poll handed every commit its error; wait for more */
         kosm_sleep_ns(10000000);
      }
   }
}

#ifdef _WIN32
static int
drain_thread_win(void *data)
{
   drain_thread(data);
   return 0;
}
#endif

void
kosm_drain_start(struct kosm_device *dev)
{
   /* under queue_lock */
   if (dev->drain_on)
      return;
#ifdef _WIN32
   if (thrd_create(&dev->drain, drain_thread_win, dev) == thrd_success)
      dev->drain_on = true;
#else
   if (pthread_create(&dev->drain, NULL, drain_thread, dev) == 0)
      dev->drain_on = true;
#endif
}

/* --- regions and values (W1, W2) ----------------------------------------- */

struct kosm_region *
kosm_region_new(struct kosm_device *dev, uint64_t size, uint32_t flags)
{
   size_t region_bytes = (flags & KOSM_REGION_STREAMS)
                            ? sizeof(struct kosm_stream_region)
                            : sizeof(struct kosm_region);
   struct kosm_region *r = calloc(1, region_bytes);
   if (!r)
      return NULL;
   void *cpu;
   int ret = kosm_kernel_region(&dev->k, size, flags, &r->id, &r->serial, &cpu);
   if (ret) {
      fprintf(stderr, "kosm: no region of %llu bytes: %s\n",
              (unsigned long long)size, strerror(-ret));
      free(r);
      return NULL;
   }
   r->size = align64(size, KOSM_HOST_PAGE);
   r->cpu = cpu;
   r->flags = flags;
   if (r->id < dev->k.regions_count)
      dev->regions[r->id] = r;
   kosm_log("region %u: %llu bytes, flags %u\n", r->id,
           (unsigned long long)r->size, flags);
   return r;
}

void
kosm_region_free(struct kosm_device *dev, struct kosm_region *r)
{
   if (r->id < dev->k.regions_count)
      dev->regions[r->id] = NULL;
   kosm_kernel_region_free(&dev->k, r->id, r->serial, r->cpu, r->size);
   free(r);
}

/* W1: the region's GPU base, once the helper wrote its slot. */
uint64_t
kosm_region_gpu(struct kosm_device *dev, struct kosm_region *r)
{
   uint64_t gpu = LOAD_ACQ(&r->gpu);
   if (gpu)
      return gpu;
   struct kosm_region_slot *slot = &dev->k.regions[r->id];
   for (;;) {
      uint64_t seq = LOAD_ACQ(&dev->k.header->values_seq);
      if (LOAD_ACQ(&slot->serial) == r->serial) {
         if (slot->status) {
            fprintf(stderr, "kosm: region %u refused by the helper: %u\n",
                    r->id, slot->status);
            return 0;
         }
         gpu = slot->gpu_base;
         STORE_REL(&r->gpu, gpu);
         return gpu;
      }
      if (kosm_wait(dev, KOSM_WAIT_VALUE, 0, seq, 1000000000ll) == -EIO)
         return 0;
   }
}

/* W2: an object's value (resource id), once the helper made it. */
uint64_t
kosm_value_wait(struct kosm_device *dev, uint32_t id, uint32_t serial)
{
   if (!id || id >= dev->k.values_count)
      return 0;
   struct kosm_value_slot *slot = &dev->k.values[id];
   for (;;) {
      uint64_t seq = LOAD_ACQ(&dev->k.header->values_seq);
      if (LOAD_ACQ(&slot->serial) == serial) {
         if (slot->status) {
            fprintf(stderr, "kosm: object %u refused by the helper: %u\n", id,
                    slot->status);
            return 0;
         }
         return slot->value;
      }
      if (kosm_wait(dev, KOSM_WAIT_VALUE, 0, seq, 1000000000ll) == -EIO)
         return 0;
   }
}

/* Bytes a record names by kosm_ref (library code), under ring_lock: the
 * region they lie in comes back once consumed passes the ring's head of
 * the moment the region is full. */
#define KOSM_BLOB_REGION (4u * 1024u * 1024u)
bool
kosm_blob(struct kosm_device *dev, const void *data, size_t size,
         struct kosm_ref *ref)
{
   const uint64_t need = align64(size, 16);
   pthread_mutex_lock(&dev->mem_lock);
   kosm_chunks_reclaim_locked(dev);
   if (need > KOSM_BLOB_REGION / 2) {
      struct kosm_region *own = kosm_region_new(dev, need, 0);
      if (!own) {
         pthread_mutex_unlock(&dev->mem_lock);
         return false;
      }
      memcpy(own->cpu, data, size);
      struct kosm_returning r = {
         .pos = dev->head + dev->k.ring_size + 1024, .blob = own};
      /* given back after its record was read: the record follows at once */
      util_dynarray_append(&dev->returning_blobs, r);
      *ref = (struct kosm_ref){own->id, 0};
      pthread_mutex_unlock(&dev->mem_lock);
      return true;
   }
   if (!dev->blob || dev->blob_used + need > dev->blob->size) {
      if (dev->blob) {
         struct kosm_returning r = {.pos = dev->head, .blob = dev->blob};
         util_dynarray_append(&dev->returning_blobs, r);
         dev->blob = NULL;
      }
      /* a blob region given back and read past already? */
      uint64_t consumed = kosm_device_consumed(dev);
      unsigned n = util_dynarray_num_elements(&dev->returning_blobs,
                                              struct kosm_returning);
      for (unsigned i = 0; i < n; i++) {
         struct kosm_returning *r =
            util_dynarray_element(&dev->returning_blobs, struct kosm_returning, i);
         if (r->blob->size == KOSM_BLOB_REGION && consumed >= r->pos) {
            dev->blob = r->blob;
            *r = *(struct kosm_returning *)util_dynarray_top_ptr(
               &dev->returning_blobs, struct kosm_returning);
            (void)util_dynarray_pop(&dev->returning_blobs, struct kosm_returning);
            break;
         }
      }
      if (!dev->blob)
         dev->blob = kosm_region_new(dev, KOSM_BLOB_REGION, 0);
      dev->blob_used = 0;
      if (!dev->blob) {
         pthread_mutex_unlock(&dev->mem_lock);
         return false;
      }
   }
   memcpy(dev->blob->cpu + dev->blob_used, data, size);
   *ref = (struct kosm_ref){dev->blob->id, (uint32_t)dev->blob_used};
   dev->blob_used += need;
   pthread_mutex_unlock(&dev->mem_lock);
   return true;
}

/* --- the device ---------------------------------------------------------- */

void kosm_device_destroy_queues(struct kosm_device *dev);

static void
device_destroy(struct kosm_object *object)
{
   struct kosm_device *dev = (struct kosm_device *)object;
   kosm_publish(dev);
   if (dev->drain_on) {
      pthread_mutex_lock(&dev->queue_lock);
      dev->drain_stop = true;
      pthread_cond_broadcast(&dev->queue_cond);
      pthread_mutex_unlock(&dev->queue_lock);
      pthread_join(dev->drain, NULL);
   }
   kosm_device_poll(dev);
   if (dev->sparse_heap) {
      util_vma_heap_finish(&dev->sparse_pages);
      mtl_release(dev->sparse_heap);
      kosm_publish(dev);
   }
   kosm_kernel_close(&dev->k);
   /* The rest is the process's until it ends: a feedback callback that
    * still runs must not find freed memory. */
}

static void
kosm_init_debug(void)
{
   kosm_debug = getenv("KOSM_DEBUG") != NULL;
}

mtl_device *
mtl_device_create(void)
{
   static once_flag debug_once = ONCE_FLAG_INIT;
   call_once(&debug_once, kosm_init_debug);
   struct kosm_device *dev =
      kosm_object_new(sizeof(*dev), KOSM_T_DEVICE, device_destroy);
   if (!dev) {
      errno = ENOMEM;
      return NULL;
   }
   int ret = kosm_kernel_open(&dev->k);
   if (ret) {
      if (ret != -ENODEV)
         fprintf(stderr, "kosm: no device: %s\n", strerror(-ret));
      free(dev);
      errno = -ret;
      return NULL;
   }
   dev->caps = &dev->k.page->caps;
   dev->v13 = (dev->k.page->version >> 16) == KOSM_VERSION_MAJOR &&
              (dev->k.page->version & 0xffff) >= 3;
   dev->v14 = (dev->k.page->version >> 16) == KOSM_VERSION_MAJOR &&
              (dev->k.page->version & 0xffff) >= 4;
   dev->v16 = (dev->k.page->version >> 16) == KOSM_VERSION_MAJOR &&
              (dev->k.page->version & 0xffff) >= 6;
   if (!kosm_first_caps)
      kosm_first_caps = dev->caps;
   pthread_mutex_init(&dev->ring_lock, NULL);
   pthread_mutex_init(&dev->id_lock, NULL);
   pthread_mutex_init(&dev->life_lock, NULL);
   pthread_mutex_init(&dev->mem_lock, NULL);
   pthread_mutex_init(&dev->priv_lock, NULL);
   pthread_mutex_init(&dev->queue_lock, NULL);
   pthread_mutex_init(&dev->ds_lock, NULL);
   pthread_cond_init(&dev->queue_cond, NULL);
   util_dynarray_init(&dev->destroys, NULL);
   util_dynarray_init(&dev->free_value_ids, NULL);
   util_dynarray_init(&dev->free_ids, NULL);
   util_dynarray_init(&dev->arenas, NULL);
   util_dynarray_init(&dev->pchunks, NULL);
   /* pages where the helper has them (1.6), else one buffer a memory;
    * KOSM_PRIVATE_BUFFERS=heap, own or pages says otherwise */
   const char *pbufs = getenv("KOSM_PRIVATE_BUFFERS");
   dev->private_mode = dev->v16 ? KOSM_PRIVATE_PAGES : KOSM_PRIVATE_HEAP;
   if (pbufs && strcmp(pbufs, "heap") == 0)
      dev->private_mode = KOSM_PRIVATE_HEAP;
   else if (pbufs && strcmp(pbufs, "own") == 0)
      dev->private_mode = KOSM_PRIVATE_OWN;
   list_inithead(&dev->partial_streams);
   list_inithead(&dev->idle_streams);
   util_dynarray_init(&dev->returning_chunks, NULL);
   util_dynarray_init(&dev->returning_blobs, NULL);
   util_dynarray_init(&dev->surface_heaps, NULL);
   util_dynarray_init(&dev->free_event_slots, NULL);
   dev->recs = _mesa_hash_table_u64_create(NULL);
   dev->next_value_id = 1;
   dev->next_id = MAX2(dev->k.values_count, 1);
   dev->next_rec = 1;
   dev->regions = calloc(dev->k.regions_count, sizeof(*dev->regions));
   dev->head = LOAD_ACQ(&dev->k.header->ring_head);
   kosm_log("device: context %u, version 0x%x, ring %u, values %u, regions %u\n",
           dev->k.ctx_index, dev->k.version, dev->k.ring_size,
           dev->k.values_count, dev->k.regions_count);
   return dev;
}

bool
mtl_device_is_lost(mtl_device *device)
{
   return !kosm_device_ok(device);
}

bool
mtl_device_get_fault(mtl_device *device, struct mtl_device_fault *fault)
{
   const struct kosm_device *dev = device;
   const struct kosm_ctx_header *h = dev->k.header;
   const uint32_t helper_state = LOAD_ACQ(&dev->k.page->helper_state);
   const uint32_t state = LOAD_ACQ(&h->state);
   if (state == KOSM_STATE_OK && helper_state == KOSM_HELPER_READY)
      return false;

   *fault = (struct mtl_device_fault) {
      .context = dev->k.ctx_index,
      .state = state,
      .helper_state = helper_state,
   };

   /* The writers publish the error fields before the context state. */
   if (state == KOSM_STATE_REFUSED || state == KOSM_STATE_LOST) {
      fault->error = __atomic_load_n(&h->error, __ATOMIC_RELAXED);
      if (state == KOSM_STATE_REFUSED) {
         fault->error_pos = __atomic_load_n(&h->error_pos, __ATOMIC_RELAXED);
         fault->error_op = __atomic_load_n(&h->error_op, __ATOMIC_RELAXED);
      } else if (fault->error == KOSM_ERR_METAL) {
         fault->error_detail = __atomic_load_n(&h->error_detail, __ATOMIC_RELAXED);
      }
   }
   return true;
}

void
mtl_start_gpu_capture(mtl_device *mtl_dev_handle, const char *directory)
{
   kosm_unsupported("GPU capture (CAPTURE, planned)");
}

void
mtl_stop_gpu_capture(void)
{
   kosm_unsupported("GPU capture (CAPTURE, planned)");
}

/* --- caps ---------------------------------------------------------------- */

#define CAPS(dev) (((struct kosm_device *)(dev))->caps)

void
mtl_device_get_name(mtl_device *dev, char buffer[256])
{
   snprintf(buffer, 256, "%.*s", (int)sizeof(CAPS(dev)->name), CAPS(dev)->name);
}

void
mtl_device_get_architecture_name(mtl_device *dev, char buffer[256])
{
   snprintf(buffer, 256, "%.*s", (int)sizeof(CAPS(dev)->architecture),
            CAPS(dev)->architecture);
}

uint32_t
mtl_device_get_gpu_apple_family(mtl_device *dev)
{
   return CAPS(dev)->apple_family;
}

uint64_t
mtl_device_get_registry_id(mtl_device *dev)
{
   return CAPS(dev)->registry_id;
}

bool
mtl_device_supports_sample_count(mtl_device *dev, uint32_t sample_count)
{
   return sample_count < 32 && (CAPS(dev)->sample_counts >> sample_count) & 1;
}

struct mtl_size
mtl_device_max_threads_per_threadgroup(mtl_device *dev)
{
   const uint32_t *t = CAPS(dev)->max_threads_per_group;
   return (struct mtl_size){t[0], t[1], t[2]};
}

uint32_t
mtl_device_max_threadgroup_memory_length(mtl_device *dev)
{
   return CAPS(dev)->max_threadgroup_memory;
}

uint64_t
mtl_device_max_buffer_length(mtl_device *dev)
{
   /* one buffer is at most one region */
   return MIN2(CAPS(dev)->max_buffer_length, CAPS(dev)->max_region_size);
}

uint64_t
mtl_device_recommended_max_working_set_size(mtl_device *dev)
{
   return CAPS(dev)->recommended_working_set;
}

uint64_t
mtl_device_sysmem_heap_size(mtl_device *dev)
{
#ifdef _WIN32
   uint64_t pool = ((struct kosm_device *)dev)->k.pool_bytes;
   if (pool > 0)
      return MIN2(CAPS(dev)->recommended_working_set, pool);
#endif
   return CAPS(dev)->recommended_working_set;
}

uint64_t
mtl_device_current_allocated_size(mtl_device *dev)
{
   /* V: all contexts together, a number that may be a frame old */
   return LOAD_ACQ(&((struct kosm_device *)dev)->k.page->allocated_bytes);
}

uint32_t
mtl_device_max_argument_buffer_sampler_count(mtl_device *dev)
{
   return CAPS(dev)->max_argument_sampler_count;
}

bool
mtl_device_supports_bc_texture_compression(mtl_device *dev)
{
   return CAPS(dev)->features & KOSM_FEATURE_BC;
}

bool
mtl_device_supports_32_bit_float_filtering(mtl_device *dev)
{
   return CAPS(dev)->features & KOSM_FEATURE_FLOAT32_FILTERING;
}

bool
mtl_device_has_pageless_heaps(mtl_device *dev)
{
   /* Optimal textures are the helper's alone: the private memory type is
    * always on (PROTOCOL.md 6). */
   return true;
}

bool
mtl_device_has_private_buffers(mtl_device *dev)
{
   return ((struct kosm_device *)dev)->v14;
}

bool
mtl_device_surface_takes_rgba8(mtl_device *dev)
{
#ifdef _WIN32
   return false;
#else
   return CAPS(dev)->features & KOSM_FEATURE_SURFACE_RGBA8;
#endif
}

bool
mtl_device_supports_etc2_texture_compression(mtl_device *dev)
{
   return CAPS(dev)->features & KOSM_FEATURE_ETC2;
}

bool
mtl_device_supports_astc_texture_compression(mtl_device *dev)
{
   return CAPS(dev)->features & KOSM_FEATURE_ASTC;
}

bool
mtl_device_takes_linear_texture(mtl_device *dev, enum mtl_pixel_format format)
{
   return (uint32_t)format < KOSM_PIXEL_FORMATS &&
          CAPS(dev)->linear_align_log2[format] != 0xff;
}

bool
mtl_device_takes_depth_bounds(mtl_device *dev)
{
   return ((struct kosm_device *)dev)->v13;
}

uint64_t
mtl_device_pageless_allocated_size(mtl_device *dev)
{
   return __atomic_load_n(&((struct kosm_device *)dev)->private_bytes,
                          __ATOMIC_RELAXED);
}

uint64_t
mtl_device_paged_allocated_size(mtl_device *dev)
{
   return __atomic_load_n(&((struct kosm_device *)dev)->paged_bytes,
                          __ATOMIC_RELAXED);
}

int
mtl_device_get_drm_fd(mtl_device *dev)
{
   return ((struct kosm_device *)dev)->k.fd;
}

#ifdef _WIN32
bool
mtl_device_get_luid(mtl_device *device, uint8_t luid[8])
{
   struct kosm_device *dev = device;
   return dev ? kosm_kernel_get_luid(&dev->k, luid) : false;
}

int
mtl_device_query_my_surfaces(mtl_device *device, void *entries,
                             uint32_t max_entries, uint32_t *total_out)
{
   struct kosm_device *dev = device;
   if (!dev)
      return -EINVAL;
   return kosm_kernel_query_my_surfaces(&dev->k, entries, max_entries,
                                        total_out);
}
#endif

bool
kosm_device_supports_mesh(mtl_device *dev)
{
   return (CAPS(dev)->features & KOSM_FEATURE_MESH) != 0;
}

bool
kosm_device_supports_mesh_range(mtl_device *dev)
{
   return (CAPS(dev)->features & KOSM_FEATURE_MESH_RANGE) != 0;
}

uint64_t
mtl_device_timestamp_frequency(mtl_device *dev)
{
   return CAPS(dev)->timestamp_frequency;
}

/* V (1.1): the guest's counter and the device page's clock line. */
uint64_t
mtl_device_get_gpu_timestamp(mtl_device *device)
{
   struct kosm_device *dev = device;
   const struct kosm_device_page *p = dev->k.page;
#if defined(__aarch64__)
   for (;;) {
      uint32_t seq = LOAD_ACQ(&p->clock_seq);
      if (seq & 1)
         continue;
      uint64_t host = p->host_counter, gpu = p->gpu_ts,
               freq = p->counter_frequency;
      int64_t offset = p->counter_offset;
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (LOAD_ACQ(&p->clock_seq) != seq)
         continue;
      uint64_t c;
      __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(c));
      if (!freq)
         return gpu;
      int64_t ticks = (int64_t)(c + offset - host);
      return gpu + (int64_t)((__int128)ticks * dev->caps->timestamp_frequency /
                             (int64_t)freq);
   }
#else
   kosm_unsupported("GPU timestamps outside aarch64");
   return p->gpu_ts;
#endif
}

/* Timestamps the PVG way: nothing on the Mac. A resolve names where a
 * value goes, and the guest writes the commit's GPU end time there when its
 * completion comes (kosm_command.c, mtl_command_resolve_counter_heap). */
mtl_counter_heap *
mtl_new_timestamp_counter_heap(mtl_device *dev, uint32_t count)
{
   return kosm_object_new(sizeof(struct kosm_object), KOSM_T_COUNTER_HEAP, NULL);
}
