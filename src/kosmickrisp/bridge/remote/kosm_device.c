/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: the device, its context ring, ids, waits, completions,
 * regions and the caps the helper wrote into the device page.
 */
#include "kosm_guest.h"
#include "kosm_queue.h"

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

bool
kosm_reset_pool_enabled(void)
{
   static int cached = -1;
   int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
   if (v < 0) {
      const char *e = getenv("KK_CMD_RESET_POOL");
      v = !(e && (strcmp(e, "0") == 0 || strcmp(e, "false") == 0 ||
                  strcmp(e, "no") == 0 || strcmp(e, "n") == 0));
      __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
   }
   return v != 0;
}

void
mtl_release(void *handle)
{
   struct kosm_object *object = handle;
   if (object != NULL &&
       __atomic_sub_fetch(&object->refs, 1, __ATOMIC_ACQ_REL) == 0) {
      bool pooled = (object->type & KOSM_OBJ_POOLED) != 0;
      if (object->destroy)
         object->destroy(object);
      if (!pooled)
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

void
kosm_release_value_id(struct kosm_device *dev, uint32_t id)
{
   if (!id)
      return;
   pthread_mutex_lock(&dev->id_lock);
   if (id < dev->k.values_count)
      util_dynarray_append(&dev->free_value_ids, id);
   else
      util_dynarray_append(&dev->free_ids, id);
   pthread_mutex_unlock(&dev->id_lock);
}

/* --- the context ring ---------------------------------------------------- */

bool
kosm_device_ok(struct kosm_device *dev)
{
   if (LOAD_ACQ(&dev->lost) || !dev->k.header || !dev->k.page)
      return false;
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
   if (LOAD_ACQ(&dev->lost) || !dev->k.header || !dev->k.page)
      return;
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

/* Room for a record of `bytes` at the head, under ring_lock: a record never
 * wraps (PAD to the end), and a full ring waits for the helper (W6). */
void *
kosm_ring_reserve(struct kosm_device *dev, uint32_t bytes)
{
   struct kosm_kernel *k = &dev->k;
   const uint32_t size = k->ring_size;
   if (LOAD_ACQ(&dev->lost) || !k->header || !k->ring ||
       bytes > sizeof(dev->scratch))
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
      const uint64_t wait_pos = dev->head + need - size;
      pthread_mutex_unlock(&dev->ring_lock);
      int ret = kosm_wait(dev, KOSM_WAIT_CONSUMED, 0, wait_pos, 1000000000ll);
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
   kosm_flush_destroys_locked(dev);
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
void
kosm_flush_destroys_locked(struct kosm_device *dev)
{
   unsigned n = util_dynarray_num_elements(&dev->destroys, uint32_t);
   if (n == 0)
      return;
   /* Detach into a private batch before reserving ring space: kosm_ring_reserve
    * may release ring_lock on a full ring, allowing another thread to append or
    * flush dev->destroys concurrently. */
   struct util_dynarray batch = dev->destroys;
   dev->destroys = UTIL_DYNARRAY_INIT;
   uint32_t *ids = util_dynarray_begin(&batch);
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
   util_dynarray_fini(&batch);
}

static void
due_destroy(struct kosm_device *dev, const uint32_t *ids, unsigned n)
{
   if (n == 0)
      return;
   pthread_mutex_lock(&dev->ring_lock);
   util_dynarray_append_array(&dev->destroys, uint32_t, ids, n);
   if (util_dynarray_num_elements(&dev->destroys, uint32_t) >= 250)
      kosm_flush_destroys_locked(dev);
   pthread_mutex_unlock(&dev->ring_lock);
}

/* An object of the helper's that the guest let go of (PROTOCOL.md 3). */
void
kosm_hobj_release(struct kosm_device *dev, struct kosm_hobj *h)
{
   if (!h->id)
      return;
   due_destroy(dev, &h->id, 1);
}

static void
as_destroy(struct kosm_object *object)
{
   struct kosm_named *n = (struct kosm_named *)object;
   kosm_hobj_release(n->dev, &n->h);
}

struct kosm_named *
kosm_as_new(struct kosm_device *dev, uint32_t id)
{
   struct kosm_named *n =
      kosm_object_new(sizeof(*n), KOSM_T_ACCELERATION_STRUCTURE, as_destroy);
   if (!n)
      return NULL;
   n->dev = dev;
   n->h.id = id;
   return n;
}

/* Release all objects retained by a recording. Must be called with NO locks
 * held so object destroy callbacks cannot invert lock order. */
void
kosm_rec_release_retained(struct kosm_rec *rec)
{
   util_dynarray_foreach(&rec->retained, void *, obj)
      mtl_release(*obj);
   if (rec->retained.capacity > KOSM_REC_RETAINED_MAX_CAP) {
      util_dynarray_fini(&rec->retained);
      util_dynarray_init(&rec->retained, NULL);
   } else {
      util_dynarray_clear(&rec->retained);
   }
}

/* A recording completed, or was dropped without a commit: what it held
 * back may go. Called with no locks held so object destroy callbacks cannot
 * invert lock order. */
void
kosm_rec_done(struct kosm_device *dev, struct kosm_rec *rec)
{
   kosm_rec_release_retained(rec);
   if (dev && kosm_reset_pool_enabled()) {
      pthread_mutex_lock(&dev->life_lock);
      if (util_dynarray_num_elements(&dev->free_recs, struct kosm_rec *) <
          KOSM_FREE_REC_MAX) {
         rec->no = 0;
         rec->in_flight = 0;
         rec->closed = false;
         util_dynarray_append(&dev->free_recs, rec);
         pthread_mutex_unlock(&dev->life_lock);
         return;
      }
      pthread_mutex_unlock(&dev->life_lock);
   }
   util_dynarray_fini(&rec->retained);
   free(rec);
}

/* --- completions --------------------------------------------------------- */

static inline uint64_t
kosm_mul_div_u64(uint64_t a, uint64_t b, uint64_t c, bool round_up)
{
#ifdef __SIZEOF_INT128__
   unsigned __int128 num = (unsigned __int128)a * b + (round_up ? c - 1 : 0);
   return (uint64_t)(num / c);
#else
   uint64_t q = a / c;
   uint64_t r = a % c;
   uint64_t rem = r * b + (round_up ? c - 1 : 0);
   return q * b + rem / c;
#endif
}

static inline void
pending_dynarray_reset(struct util_dynarray *a)
{
   if (a->capacity > KOSM_PENDING_DYNARRAY_CAP) {
      util_dynarray_fini(a);
      util_dynarray_init(a, NULL);
   } else {
      util_dynarray_clear(a);
   }
}

/* The helper leaves out draws and dispatches whose pipeline Metal refused and
 * goes on. No call of Vulkan tells the program, so the log does: at the first,
 * then each time there are twice as many. */
static void
say_refusals(struct kosm_device *dev)
{
   const uint64_t count = LOAD_ACQ(&dev->k.header->refusals);
   uint64_t said = LOAD_ACQ(&dev->refusals_said);
   if (likely(count == 0 || count < said) ||
       !__atomic_compare_exchange_n(&dev->refusals_said, &said, count * 2, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
      return;
   fprintf(stderr,
           "kosm: %llu draws or dispatches left out so far, most likely because "
           "Metal refused a pipeline; host.out on the Mac says why\n",
           (unsigned long long)count);
}

static void
pending_free(struct kosm_device *dev, struct kosm_pending *p,
             enum mtl_command_queue_error error)
{
   if (dev->k.header)
      say_refusals(dev);

   /* a command buffer that could not be recorded whole ran as an empty
    * stream (mtl_command_queue_commit): the device is lost for Vulkan */
   if (!error && p->failed)
      error = MTL_COMMAND_QUEUE_ERROR_INTERNAL;
   /* timestamps: the commit's GPU end time, before anyone is told it
    * is done; never less than the one before, so they rise */
   if (util_dynarray_num_elements(&p->stamps, uint64_t *)) {
      if (!error && !(p->have_record && p->record.error)) {
         uint64_t t = p->have_record ? p->record.gpu_end_ns : 0;
         const uint64_t ts_freq = dev->caps->timestamp_frequency;
         if (t && ts_freq && ts_freq != 1000000000ull)
            t = kosm_mul_div_u64(t, ts_freq, 1000000000ull, false);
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
   if (kosm_reset_pool_enabled()) {
      pending_dynarray_reset(&p->stamps);
      pending_dynarray_reset(&p->callbacks);
      pending_dynarray_reset(&p->recs);
      pthread_mutex_lock(&dev->queue_lock);
      if (util_dynarray_num_elements(&dev->free_pending,
                                     struct kosm_pending *) <
          KOSM_FREE_PENDING_MAX) {
         util_dynarray_append(&dev->free_pending, p);
         pthread_mutex_unlock(&dev->queue_lock);
         return;
      }
      pthread_mutex_unlock(&dev->queue_lock);
   }
   util_dynarray_fini(&p->stamps);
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
   bool progress = !ok;

   pthread_mutex_lock(&dev->queue_lock);
   uint64_t head = LOAD_ACQ(&h->compl_head);
   if (head - dev->compl_tail > dev->k.compl_count)
      head = dev->compl_tail; /* nonsense from the helper: ignore */
   if (dev->compl_tail < head) {
      progress = true;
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
   }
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
         progress = true;
      }
      if (q->pending_head == n) {
         util_dynarray_clear(&q->pending);
         q->pending_head = 0;
      }
   }
   if (progress)
      pthread_cond_broadcast(&dev->queue_cond);
   pthread_mutex_unlock(&dev->queue_lock);

   util_dynarray_foreach(&done, struct kosm_pending *, p)
      pending_free(dev, *p, ok ? MTL_COMMAND_QUEUE_ERROR_NONE
                               : MTL_COMMAND_QUEUE_ERROR_INTERNAL);
   util_dynarray_fini(&done);

   if (LOAD_ACQ(&dev->reclaim_pending)) {
      pthread_mutex_lock(&dev->mem_lock);
      kosm_chunks_reclaim_locked(dev);
      pthread_mutex_unlock(&dev->mem_lock);
   }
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

/* W2: an object's value (resource id or query result), returning status
 * without logging so RT v2 callers can handle non-fatal statuses and valid 0
 * values (such as update_scratch == 0). */
uint64_t
kosm_value_wait_status(struct kosm_device *dev, uint32_t id, uint32_t serial,
                       uint32_t *status_out)
{
   if (status_out)
      *status_out = KOSM_ERR_ID;
   if (!id || id >= dev->k.values_count)
      return 0;
   struct kosm_value_slot *slot = &dev->k.values[id];
   for (;;) {
      uint64_t seq = LOAD_ACQ(&dev->k.header->values_seq);
      if (LOAD_ACQ(&slot->serial) == serial) {
         const uint32_t status = slot->status;
         if (status_out)
            *status_out = status;
         if (status)
            return 0;
         return slot->value;
      }
      if (kosm_wait(dev, KOSM_WAIT_VALUE, 0, seq, 1000000000ll) == -EIO) {
         if (status_out)
            *status_out = KOSM_ERR_METAL;
         return 0;
      }
   }
}

/* W2: an object's value (resource id), once the helper made it. */
uint64_t
kosm_value_wait(struct kosm_device *dev, uint32_t id, uint32_t serial)
{
   uint32_t status = 0;
   uint64_t value = kosm_value_wait_status(dev, id, serial, &status);
   if (status && kosm_device_ok(dev))
      fprintf(stderr, "kosm: object %u refused by the helper: %u\n", id, status);
   return value;
}

const struct kosm_rt_caps *
kosm_device_rt_caps(struct kosm_device *dev)
{
   if (!dev || !(dev->caps->features2 & KOSM_FEATURE2_RT_V2))
      return NULL;
   const struct kosm_rt_caps *rt =
      (const struct kosm_rt_caps *)((const uint8_t *)dev->k.page +
                                    KOSM_RT_CAPS_OFFSET);
   if (rt->bytes < offsetof(struct kosm_rt_caps, pad))
      return NULL;
   return rt;
}

bool
kosm_device_has_rt_v2(struct kosm_device *dev)
{
   return kosm_device_rt_caps(dev) != NULL;
}

bool
kosm_device_has_rt_render(struct kosm_device *dev)
{
   return dev && (dev->caps->features2 & KOSM_FEATURE2_RT_RENDER) != 0 &&
          (kosm_device_has_rt_v2(dev) ||
           (dev->caps->features & KOSM_FEATURE_RAY_QUERY) != 0);
}

void
kosm_device_wait_idle(struct kosm_device *dev)
{
   if (!dev || !kosm_device_ok(dev))
      return;

   pthread_mutex_lock(&dev->ring_lock);
   kosm_flush_destroys_locked(dev);
   kosm_publish_locked(dev);
   pthread_mutex_unlock(&dev->ring_lock);

   uint64_t target[KOSM_MAX_QUEUES];
   pthread_mutex_lock(&dev->queue_lock);
   memcpy(target, dev->last_commit_no, sizeof(target));
   pthread_mutex_unlock(&dev->queue_lock);

   for (uint32_t qi = 0; qi < KOSM_MAX_QUEUES; qi++) {
      if (!target[qi])
         continue;
      if (kosm_wait(dev, KOSM_WAIT_QUEUE, qi, target[qi], 10000000000ll) ==
          -EIO)
         return;
   }

   /* Poll completions so closed recordings drop their retained host objects
    * into dev->destroys before we flush and retry an allocation. */
   for (unsigned tries = 0; tries < 50; tries++) {
      kosm_device_poll(dev);
      if (!kosm_device_ok(dev))
         return;
      bool need_compl = false;
      uint64_t tail = 0;
      pthread_mutex_lock(&dev->queue_lock);
      tail = dev->compl_tail;
      for (uint32_t qi = 0; qi < KOSM_MAX_QUEUES && !need_compl; qi++) {
         struct kosm_queue *q = dev->queues[qi];
         if (!q || !target[qi])
            continue;
         unsigned n =
            util_dynarray_num_elements(&q->pending, struct kosm_pending *);
         if (q->pending_head < n) {
            struct kosm_pending *p = *util_dynarray_element(
               &q->pending, struct kosm_pending *, q->pending_head);
            if (p->commit_no <= target[qi])
               need_compl = true;
         }
      }
      pthread_mutex_unlock(&dev->queue_lock);
      if (!need_compl)
         break;
      if (kosm_wait(dev, KOSM_WAIT_COMPL, 0, tail, 20000000ll) == -EIO)
         return;
   }

   pthread_mutex_lock(&dev->ring_lock);
   kosm_flush_destroys_locked(dev);
   kosm_publish_locked(dev);
   const uint64_t pos = dev->head;
   pthread_mutex_unlock(&dev->ring_lock);

   kosm_wait(dev, KOSM_WAIT_CONSUMED, 0, pos, 5000000000ll);
}

bool
kosm_query_as_sizes2(struct kosm_device *dev, uint32_t type, uint32_t flags,
                     uint32_t count, const struct kosm_as_geometry *geoms,
                     uint64_t *as_size_out, uint64_t *build_scratch_out,
                     uint64_t *update_scratch_out, uint32_t *status_out)
{
   if (status_out)
      *status_out = KOSM_ERR_OP;
   if (!dev || !kosm_device_has_rt_v2(dev))
      return false;

   struct kosm_ref geo_ref = {0, 0};
   struct kosm_region *blob_reg = NULL;
   if (type == KOSM_AS2_BOTTOM && count > 0) {
      if (!geoms || !kosm_blob_prepare(dev, geoms,
                                       (size_t)count * sizeof(*geoms),
                                       &geo_ref, &blob_reg)) {
         if (status_out)
            *status_out = KOSM_ERR_NO_MEMORY;
         return false;
      }
   }

   uint32_t slot[3] = {
      kosm_new_id(dev, true),
      kosm_new_id(dev, true),
      kosm_new_id(dev, true),
   };
   if (!slot[0] || !slot[1] || !slot[2]) {
      for (unsigned i = 0; i < 3; i++)
         kosm_release_value_id(dev, slot[i]);
      if (blob_reg)
         kosm_blob_written(dev, blob_reg, 0);
      if (status_out)
         *status_out = KOSM_ERR_NO_MEMORY;
      return false;
   }

   const uint32_t serial = kosm_next_serial(dev);
   struct kosm_query_as_sizes2 rec = {
      .hdr = KOSM_HDR(KOSM_OP_QUERY_AS_SIZES2,
                      KOSM_WORDS(struct kosm_query_as_sizes2), 0),
      .serial = serial,
      .slot = { slot[0], slot[1], slot[2] },
      .type = type,
      .flags = flags,
      .count = count,
      .geometries = geo_ref,
   };
   const uint64_t end = kosm_ring_write(dev, &rec, sizeof(rec), true);
   if (blob_reg)
      kosm_blob_written(dev, blob_reg, end);

   uint32_t st[3] = {0, 0, 0};
   const uint64_t v0 = kosm_value_wait_status(dev, slot[0], serial, &st[0]);
   const uint64_t v1 = kosm_value_wait_status(dev, slot[1], serial, &st[1]);
   const uint64_t v2 = kosm_value_wait_status(dev, slot[2], serial, &st[2]);
   for (unsigned i = 0; i < 3; i++)
      kosm_release_value_id(dev, slot[i]);

   const uint32_t err = st[0] ? st[0] : (st[1] ? st[1] : st[2]);
   if (status_out)
      *status_out = err;
   if (err)
      return false;
   if (as_size_out)
      *as_size_out = v0;
   if (build_scratch_out)
      *build_scratch_out = v1;
   if (update_scratch_out)
      *update_scratch_out = v2;
   return true;
}

struct kosm_named *
kosm_create_as2(struct kosm_device *dev, uint32_t type, uint64_t size,
                uint64_t *resource_id_out, uint64_t *token_out,
                uint32_t *status_out)
{
   if (status_out)
      *status_out = KOSM_ERR_OP;
   if (!dev || !kosm_device_has_rt_v2(dev))
      return NULL;

   for (unsigned attempt = 0; attempt < 2; attempt++) {
      uint32_t id = kosm_new_id(dev, true);
      uint32_t token_slot = kosm_new_id(dev, true);
      if (!id || !token_slot) {
         kosm_release_value_id(dev, id);
         kosm_release_value_id(dev, token_slot);
         if (status_out)
            *status_out = KOSM_ERR_NO_MEMORY;
         return NULL;
      }

      const uint32_t serial = kosm_next_serial(dev);
      struct kosm_create_as2 rec = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2,
                         KOSM_WORDS(struct kosm_create_as2), 0),
         .id = id,
         .serial = serial,
         .token_slot = token_slot,
         .size = kosm_u64_make(size),
         .type = type,
         .pad = 0,
      };
      kosm_ring_write(dev, &rec, sizeof(rec), true);

      uint32_t st_id = 0, st_tok = 0;
      const uint64_t res_id =
         kosm_value_wait_status(dev, id, serial, &st_id);
      const uint64_t token =
         kosm_value_wait_status(dev, token_slot, serial, &st_tok);
      kosm_release_value_id(dev, token_slot);

      const uint32_t err = st_id ? st_id : st_tok;
      if (status_out)
         *status_out = err;
      if (!err) {
         struct kosm_named *as = kosm_as_new(dev, id);
         if (!as) {
            struct kosm_hobj h = { .id = id };
            kosm_hobj_release(dev, &h);
            if (status_out)
               *status_out = KOSM_ERR_NO_MEMORY;
            return NULL;
         }
         if (resource_id_out)
            *resource_id_out = res_id;
         if (token_out)
            *token_out = token;
         return as;
      }

      /* PROTOCOL.md: a failed CREATE_AS2 still occupies `id` on the host with
       * an empty object that must be freed via DESTROY before retrying. */
      if (kosm_device_ok(dev)) {
         struct kosm_hobj h = { .id = id };
         kosm_hobj_release(dev, &h);
      } else {
         kosm_release_value_id(dev, id);
         return NULL;
      }

      if (attempt == 0 &&
          (err == KOSM_ERR_LIMIT || err == KOSM_ERR_NO_MEMORY)) {
         kosm_device_wait_idle(dev);
         continue;
      }
      return NULL;
   }
   return NULL;
}

/* Bytes a record names by kosm_ref (library code): allocated and copied
 * without ring_lock (and copied without mem_lock). blob_writers keeps the
 * region pinned until every writer has written its ring record and called
 * kosm_blob_written() with the record's end position, so the region is never
 * retired or freed before the helper has read every record that names it. */
bool
kosm_blob_prepare(struct kosm_device *dev, const void *data, size_t size,
                  struct kosm_ref *ref, struct kosm_region **region_out)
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
      own->blob_writers = 1;
      own->blob_retired = true;
      own->blob_pos = 0;
      pthread_mutex_unlock(&dev->mem_lock);
      memcpy(own->cpu, data, size);
      *ref = (struct kosm_ref){own->id, 0};
      *region_out = own;
      return true;
   }
   if (!dev->blob || dev->blob_used + need > dev->blob->size) {
      if (dev->blob) {
         dev->blob->blob_retired = true;
         if (dev->blob->blob_writers == 0) {
            struct kosm_returning r = {
               .pos = dev->blob->blob_pos,
               .blob = dev->blob,
            };
            util_dynarray_append(&dev->returning_blobs, r);
            STORE_REL(&dev->reclaim_pending, true);
         }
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
      dev->blob->blob_writers = 0;
      dev->blob->blob_retired = false;
      dev->blob->blob_pos = 0;
   }
   struct kosm_region *region = dev->blob;
   const uint64_t offset = dev->blob_used;
   dev->blob_used += need;
   region->blob_writers++;
   pthread_mutex_unlock(&dev->mem_lock);
   memcpy(region->cpu + offset, data, size);
   *ref = (struct kosm_ref){region->id, (uint32_t)offset};
   *region_out = region;
   return true;
}

void
kosm_blob_written(struct kosm_device *dev, struct kosm_region *region,
                  uint64_t ring_end)
{
   pthread_mutex_lock(&dev->mem_lock);
   if (ring_end > region->blob_pos)
      region->blob_pos = ring_end;
   assert(region->blob_writers > 0);
   if (--region->blob_writers == 0 && region->blob_retired) {
      struct kosm_returning r = {.pos = region->blob_pos, .blob = region};
      util_dynarray_append(&dev->returning_blobs, r);
      STORE_REL(&dev->reclaim_pending, true);
   }
   pthread_mutex_unlock(&dev->mem_lock);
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
   pthread_mutex_lock(&dev->life_lock);
   util_dynarray_foreach(&dev->free_recs, struct kosm_rec *, rec) {
      util_dynarray_fini(&(*rec)->retained);
      free(*rec);
   }
   util_dynarray_fini(&dev->free_recs);
   pthread_mutex_unlock(&dev->life_lock);
   pthread_mutex_lock(&dev->queue_lock);
   util_dynarray_foreach(&dev->free_pending, struct kosm_pending *, p) {
      util_dynarray_fini(&(*p)->stamps);
      util_dynarray_fini(&(*p)->callbacks);
      util_dynarray_fini(&(*p)->recs);
      free(*p);
   }
   util_dynarray_fini(&dev->free_pending);
   pthread_mutex_unlock(&dev->queue_lock);
   if (dev->sparse_heap) {
      util_vma_heap_finish(&dev->sparse_pages);
      mtl_release(dev->sparse_heap);
      kosm_publish(dev);
   }
   pthread_mutex_lock(&dev->ring_lock);
   STORE_REL(&dev->lost, true);
   kosm_kernel_close(&dev->k);
   pthread_mutex_unlock(&dev->ring_lock);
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
#if (defined(__linux__) && defined(__aarch64__)) || defined(_WIN64)
   const char *hw_ts = getenv("KOSM_HW_TIMESTAMPS");
   dev->hw_timestamps = (dev->caps->features & KOSM_FEATURE_TIMESTAMPS) != 0 &&
                        !(hw_ts && strcmp(hw_ts, "0") == 0);
#else
   dev->hw_timestamps = false;
#endif
   if (!kosm_first_caps)
      kosm_first_caps = dev->caps;
   pthread_mutex_init(&dev->ring_lock, NULL);
   pthread_mutex_init(&dev->id_lock, NULL);
   pthread_mutex_init(&dev->life_lock, NULL);
   pthread_mutex_init(&dev->mem_lock, NULL);
   pthread_mutex_init(&dev->priv_lock, NULL);
   pthread_cond_init(&dev->priv_cond, NULL);
   pthread_mutex_init(&dev->queue_lock, NULL);
   pthread_mutex_init(&dev->ds_lock, NULL);
   pthread_cond_init(&dev->queue_cond, NULL);
   util_dynarray_init(&dev->destroys, NULL);
   util_dynarray_init(&dev->free_value_ids, NULL);
   util_dynarray_init(&dev->free_ids, NULL);
   util_dynarray_init(&dev->free_recs, NULL);
   util_dynarray_init(&dev->free_pending, NULL);
   util_dynarray_init(&dev->arenas, NULL);
#ifdef __linux__
   const char *compact = getenv("KOSM_COMPACT_ARENAS");
   dev->compact_arenas = compact && strcmp(compact, "1") == 0;
#endif
   util_dynarray_init(&dev->pchunks, NULL);
   /* pages where the helper has them (1.6), else one buffer a memory;
    * KOSM_PRIVATE_BUFFERS=heap, own or pages says otherwise */
   const char *pbufs = getenv("KOSM_PRIVATE_BUFFERS");
   dev->private_mode = dev->v16 ? KOSM_PRIVATE_PAGES : KOSM_PRIVATE_HEAP;
   if (pbufs && strcmp(pbufs, "heap") == 0)
      dev->private_mode = KOSM_PRIVATE_HEAP;
   else if (pbufs && strcmp(pbufs, "own") == 0)
      dev->private_mode = KOSM_PRIVATE_OWN;
   const char *rslabs = getenv("KOSM_RANGE_SLABS");
   dev->range_slabs = !(rslabs && strcmp(rslabs, "0") == 0);
   list_inithead(&dev->partial_streams);
   list_inithead(&dev->idle_streams);
   util_dynarray_init(&dev->returning_chunks, NULL);
   util_dynarray_init(&dev->returning_blobs, NULL);
   util_dynarray_init(&dev->surface_heaps, NULL);
   dev->bo_memory = kosm_wsi_takes_memory(&dev->k);
   util_dynarray_init(&dev->free_event_slots, NULL);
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
mtl_device_hostmem_bytes(mtl_device *dev)
{
   struct kosm_device *kdev = dev;
   if (!(kdev->caps->features & KOSM_FEATURE_HOSTMEM_BAR))
      return 0;
   return LOAD_ACQ(&kdev->k.page->hostmem_bytes);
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
mtl_device_takes_dma_buf_memory(mtl_device *dev)
{
   return ((struct kosm_device *)dev)->bo_memory;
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

void
mtl_device_win_surfsync_acquire(mtl_device *device, uint64_t surface_token)
{
   struct kosm_device *dev = device;
   if (!dev || !surface_token)
      return;
   uint32_t rctx = 0, rqueue = 0, rser = 0;
   uint64_t rcno = 0;
   if (!kosm_wsi_win_surfsync_acquire(&dev->k, surface_token, &rctx, &rqueue,
                                      &rser, &rcno))
      return;
   pthread_mutex_lock(&dev->ring_lock);
   pthread_mutex_lock(&dev->queue_lock);
   for (uint32_t i = 0; i < KOSM_MAX_QUEUES; i++) {
      if (dev->queues[i])
         kosm_wsi_wait_ctx_add(&dev->queues[i]->gates, rctx, rqueue, rser, rcno);
   }
   pthread_mutex_unlock(&dev->queue_lock);
   pthread_mutex_unlock(&dev->ring_lock);
}

void
mtl_device_win_surfsync_present(mtl_device *device, uint64_t surface_token)
{
   struct kosm_device *dev = device;
   if (!dev || !surface_token)
      return;
   pthread_mutex_lock(&dev->queue_lock);
   uint32_t q = dev->last_queue;
   uint64_t cno = q < KOSM_MAX_QUEUES ? dev->last_commit_no[q] : 0;
   pthread_mutex_unlock(&dev->queue_lock);
   if (cno)
      kosm_wsi_win_surfsync_present(&dev->k, surface_token, q, cno);
}
#endif

bool
kosm_device_supports_mesh(mtl_device *dev)
{
   return (CAPS(dev)->features & KOSM_FEATURE_MESH) != 0;
}

/* KOSM_PL_WRITE_MASK came with protocol 1.10. */
bool
kosm_device_supports_write_masks(mtl_device *device)
{
   const uint32_t version = ((struct kosm_device *)device)->k.page->version;
   return version >> 16 == KOSM_VERSION_MAJOR && (version & 0xffff) >= 10;
}

bool
kosm_device_supports_mesh_range(mtl_device *dev)
{
   return (CAPS(dev)->features & KOSM_FEATURE_MESH_RANGE) != 0;
}

bool
kosm_device_supports_multi_draw(mtl_device *dev)
{
   static int enabled = -1;
   int v = __atomic_load_n(&enabled, __ATOMIC_RELAXED);
   if (v < 0) {
      const char *e = getenv("KK_KOSM_MULTI_INDIRECT");
      v = !(e && e[0] == '0' && e[1] == '\0');
      __atomic_store_n(&enabled, v, __ATOMIC_RELAXED);
   }
   return v && (CAPS(dev)->features & KOSM_FEATURE_MULTI_DRAW) != 0;
}

uint64_t
mtl_device_timestamp_frequency(mtl_device *dev)
{
   return CAPS(dev)->timestamp_frequency;
}

/* V (1.1): the guest's counter and the device page's clock line.
 * Returns nanoseconds (matching bridge/mtl_device.m): kk_get_timestamp() scales
 * the result by mtl_device_timestamp_frequency() / 1e9 into raw GPU ticks. */
uint64_t
mtl_device_get_gpu_timestamp(mtl_device *device)
{
   struct kosm_device *dev = device;
   const struct kosm_device_page *p = dev->k.page;
   const uint64_t ts_freq = dev->caps->timestamp_frequency;
   uint64_t ts;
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
      if (!freq) {
         ts = gpu;
      } else {
         int64_t ticks = (int64_t)(c + offset - host);
         ts = gpu + (int64_t)((__int128)ticks * ts_freq / (int64_t)freq);
      }
      break;
   }
#else
   kosm_unsupported("GPU timestamps outside aarch64");
   ts = p->gpu_ts;
#endif
   if (ts_freq && ts_freq != 1000000000ull)
      return kosm_mul_div_u64(ts, 1000000000ull, ts_freq,
                              ts_freq < 1000000000ull);
   return ts;
}

bool
kosm_device_has_timestamps(mtl_device *device)
{
   return ((const struct kosm_device *)device)->hw_timestamps;
}

static void
counter_heap_destroy(struct kosm_object *object)
{
   struct kosm_counter_heap *ch = (struct kosm_counter_heap *)object;
   kosm_hobj_release(ch->dev, &ch->h);
}

/* Protocol 1.10 MTL4CounterHeap when the host advertises KOSM_FEATURE_TIMESTAMPS
 * (and KOSM_HW_TIMESTAMPS != 0 and count fits within the host's 65536 limit).
 * Otherwise falls back to a guest-only object whose resolves stamp the commit's
 * GPU end time on completion (kosm_command.c). */
mtl_counter_heap *
mtl_new_timestamp_counter_heap(mtl_device *device, uint32_t count)
{
   struct kosm_device *dev = device;
   struct kosm_counter_heap *ch =
      kosm_object_new(sizeof(*ch), KOSM_T_COUNTER_HEAP, counter_heap_destroy);
   if (!ch)
      return NULL;
   ch->dev = dev;
   ch->count = count;
   if (dev->hw_timestamps && count > 0 && count <= 65536u) {
      uint32_t id = kosm_new_id(dev, false);
      if (!id) {
         mtl_release(ch);
         return NULL;
      }
      ch->h.id = id;
      struct kosm_create_counter_heap r = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_COUNTER_HEAP,
                         KOSM_WORDS(struct kosm_create_counter_heap), 0),
         .id = id,
         .count = count,
         .pad = 0,
      };
      kosm_ring_write(dev, &r, sizeof(r), false);
   }
   return ch;
}
