/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host: the ring thread (PROTOCOL.md section 5), the encode threads'
 * loop, completion and the dylib's C interface (kosm_host.h).
 *
 * One pass of the ring thread: read every context's ring_head (acquire),
 * drain the kernel ring, decode each context up to the head it read, reap
 * what completed commits freed. With nothing new it spins, naps, then sets
 * helper_sleeping, re-reads every head and sleeps in poll() on the doorbell.
 */
#include "kosm_host_priv.h"
#include "kosm_host_dump.h"
#include "kosm_host_pipeline.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_act.h>
#include <poll.h>
#include <pthread/qos.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <sys/uio.h>
#include <unistd.h>

#include "mtl_bridge.h"
#include "mtl_command_queue.h"
#include "mtl_device.h"
#include "mtl_residency_set.h"
#include "mtl_sync.h"
#include "kosm_host_close.h"

#define CTX_MAX_BLOCK   (64u << 20)
#define PASS_RECORDS    512u        /* records a context per pass: fairness */

static mach_timebase_info_data_t timebase;

uint64_t
kh_now_ns(void)
{
   return mach_absolute_time() * timebase.numer / timebase.denom;
}

void
kh_log(struct kosm_host *h, int level, const char *fmt, ...)
{
   if (level > h->cfg.log_level)
      return;
   char line[512];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(line, sizeof(line), fmt, ap);
   va_end(ap);
   if (h->cfg.log)
      h->cfg.log(h->cfg.user, level, line);
   else
      fprintf(stderr, "kosm_host: %s\n", line);
}

static uint64_t
thread_cpu_ns(mach_port_t t)
{
   thread_basic_info_data_t info;
   mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;
   if (!t || thread_info(t, THREAD_BASIC_INFO, (thread_info_t)&info, &n))
      return 0;
   return (uint64_t)(info.user_time.seconds + info.system_time.seconds) *
             1000000000ull +
          (uint64_t)(info.user_time.microseconds +
                     info.system_time.microseconds) * 1000ull;
}

const char *
kh_qos_name(qos_class_t q)
{
   switch (q) {
   case QOS_CLASS_USER_INTERACTIVE: return "user-interactive";
   case QOS_CLASS_USER_INITIATED:   return "user-initiated";
   case QOS_CLASS_DEFAULT:          return "default";
   case QOS_CLASS_UTILITY:          return "utility";
   case QOS_CLASS_BACKGROUND:       return "background";
   case QOS_CLASS_UNSPECIFIED:      return "unspecified";
   default:                         return "unknown";
   }
}

uint32_t
kh_host_pcores(void)
{
   static _Atomic uint32_t cached;
   uint32_t n = atomic_load_explicit(&cached, memory_order_relaxed);
   if (n)
      return n;
   int total = 0;
   int nlevels = 0;
   size_t len = sizeof(nlevels);
   if (sysctlbyname("hw.nperflevels", &nlevels, &len, NULL, 0) == 0 && nlevels > 0) {
      if (nlevels > 4)
         nlevels = 4;
      for (int i = 0; i < nlevels; i++) {
         char key[40], name[32] = "";
         size_t nlen = sizeof(name) - 1;
         snprintf(key, sizeof(key), "hw.perflevel%d.name", i);
         if (sysctlbyname(key, name, &nlen, NULL, 0) == 0 &&
             strcmp(name, "Efficiency") == 0)
            continue;
         int cnt = 0;
         size_t clen = sizeof(cnt);
         snprintf(key, sizeof(key), "hw.perflevel%d.physicalcpu", i);
         if (sysctlbyname(key, &cnt, &clen, NULL, 0) == 0 && cnt > 0)
            total += cnt;
      }
   }
   if (total <= 0) {
      len = sizeof(total);
      if (sysctlbyname("hw.perflevel0.physicalcpu", &total, &len, NULL, 0) != 0 || total <= 0) {
         total = 0;
         len = sizeof(total);
         if (sysctlbyname("hw.ncpu", &total, &len, NULL, 0) != 0 || total <= 0)
            total = 1;
      }
   }
   n = (uint32_t)total;
   atomic_store_explicit(&cached, n, memory_order_relaxed);
   return n;
}

/* GUESTHOUSE_KOSM_BG_QOS: the class of the threads that map, close and
 * compile beside the ring. A program often waits for a pipeline within the
 * same image. On hosts with 8+ performance cores default to user-initiated so
 * compiles run on P-cores rather than stalling draws on E-cores; smaller Macs
 * default to utility to leave P-cores for guest vCPUs. */
static qos_class_t
bg_qos_parse(const char **name_out, bool *unknown_out)
{
   const char *v = getenv("GUESTHOUSE_KOSM_BG_QOS");
   if (unknown_out)
      *unknown_out = false;
   if (!v || !*v) {
      if (kh_host_pcores() >= 8) {
         if (name_out)
            *name_out = "user-initiated";
         return QOS_CLASS_USER_INITIATED;
      }
      if (name_out)
         *name_out = "utility";
      return QOS_CLASS_UTILITY;
   }
   if (strcmp(v, "utility") == 0) {
      if (name_out)
         *name_out = "utility";
      return QOS_CLASS_UTILITY;
   }
   if (strcmp(v, "background") == 0) {
      if (name_out)
         *name_out = "background";
      return QOS_CLASS_BACKGROUND;
   }
   if (strcmp(v, "default") == 0) {
      if (name_out)
         *name_out = "default";
      return QOS_CLASS_DEFAULT;
   }
   if (strcmp(v, "initiated") == 0) {
      if (name_out)
         *name_out = "user-initiated";
      return QOS_CLASS_USER_INITIATED;
   }
   if (strcmp(v, "inherit") == 0) {
      if (name_out)
         *name_out = "inherit";
      return QOS_CLASS_UNSPECIFIED;
   }
   if (unknown_out)
      *unknown_out = true;
   if (kh_host_pcores() >= 8) {
      if (name_out)
         *name_out = "user-initiated";
      return QOS_CLASS_USER_INITIATED;
   }
   if (name_out)
      *name_out = "utility";
   return QOS_CLASS_UTILITY;
}

qos_class_t
kh_bg_qos(const char **name_out)
{
   return bg_qos_parse(name_out, NULL);
}

qos_class_t
kh_apply_thread_qos(struct kosm_host *h, const char *who, qos_class_t wanted,
                    int *rc_out)
{
   int rc = 0;
   if (wanted != QOS_CLASS_UNSPECIFIED)
      rc = pthread_set_qos_class_self_np(wanted, 0);
   if (rc_out)
      *rc_out = rc;
   qos_class_t eff = QOS_CLASS_UNSPECIFIED;
   int rel = 0;
   pthread_get_qos_class_np(pthread_self(), &eff, &rel);
   if (rc != 0) {
      if (h)
         kh_log(h, KOSM_HOST_LOG_WARN,
                "%s: pthread_set_qos_class_self_np(%s) failed: %s (effective %s)",
                who, kh_qos_name(wanted), strerror(rc), kh_qos_name(eff));
   } else if (h) {
      kh_log(h, KOSM_HOST_LOG_INFO, "%s: qos=%s (effective %s)", who,
             wanted == QOS_CLASS_UNSPECIFIED ? "inherit" : kh_qos_name(wanted),
             kh_qos_name(eff));
   }
   return eff;
}

bool
kh_pipe_boost_enter(struct kosm_host *h)
{
   pthread_t self = pthread_self();
   pthread_mutex_lock(&h->pipe_boost.lock);
   if (!h->pipe_boost.active) {
      pthread_mutex_unlock(&h->pipe_boost.lock);
      return false;
   }
   for (uint32_t i = 0; i < h->pipe_boost.nthreads; i++) {
      if (pthread_equal(self, h->pipe_boost.threads[i])) {
         pthread_mutex_unlock(&h->pipe_boost.lock);
         return false;
      }
   }
   if (h->pipe_boost.waiters++ == 0) {
      for (uint32_t i = 0; i < h->pipe_boost.nthreads; i++) {
         h->pipe_boost.ov[i] = pthread_override_qos_class_start_np(
            h->pipe_boost.threads[i], QOS_CLASS_USER_INITIATED, 0);
      }
      atomic_fetch_add_explicit(&h->pipe_boost.boosts, 1, memory_order_relaxed);
   }
   pthread_mutex_unlock(&h->pipe_boost.lock);
   return true;
}

void
kh_pipe_boost_leave(struct kosm_host *h)
{
   pthread_mutex_lock(&h->pipe_boost.lock);
   if (h->pipe_boost.waiters > 0 && --h->pipe_boost.waiters == 0) {
      for (uint32_t i = 0; i < KH_PIPE_MAX_WORKERS; i++) {
         if (h->pipe_boost.ov[i]) {
            pthread_override_qos_class_end_np(h->pipe_boost.ov[i]);
            h->pipe_boost.ov[i] = NULL;
         }
      }
   }
   pthread_mutex_unlock(&h->pipe_boost.lock);
}


/* ------------------------------------------------------------------------
 * The record dump (kosm_host_dump.h): off unless GUESTHOUSE_KOSM_DUMP is
 * set. Written by the ring thread (and a cursor's glyph, also there).
 * ------------------------------------------------------------------------ */

static struct {
   int fd;                            /* -1: off */
   uint64_t bytes, most;
   pthread_mutex_t lock;
} dump = {-1, 0, 0, PTHREAD_MUTEX_INITIALIZER};

bool
kh_dump_on(void)
{
   return dump.fd >= 0;
}

static void
dump_open(const struct kosm_host *h)
{
   const char *prefix = getenv("GUESTHOUSE_KOSM_DUMP");
   if (!prefix || !*prefix || dump.fd >= 0)
      return;
   char path[1024];
   snprintf(path, sizeof(path), "%s.%d.kdmp", prefix, (int)getpid());
   const char *mb = getenv("GUESTHOUSE_KOSM_DUMP_MB");
   dump.most = (uint64_t)(mb && atoi(mb) > 0 ? atoi(mb) : 512) << 20;
   int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
   if (fd < 0) {
      kh_log((struct kosm_host *)h, KOSM_HOST_LOG_ERROR, "dump: cannot open %s", path);
      return;
   }
   struct kosm_dump_file f = {KOSM_DUMP_MAGIC, KOSM_DUMP_VERSION, KOSM_VERSION,
                              h->kring_size};
   if (write(fd, &f, sizeof(f)) != sizeof(f)) {
      close(fd);
      return;
   }
   dump.bytes = sizeof(f);
   dump.fd = fd;
   kh_log((struct kosm_host *)h, KOSM_HOST_LOG_WARN,
          "dump: every record goes to %s (at most %llu MB)", path,
          (unsigned long long)(dump.most >> 20));
}

void
kh_dump(uint32_t type, uint32_t ctx, uint32_t region, uint64_t where,
        const void *bytes, uint32_t len)
{
   if (dump.fd < 0)
      return;
   static const uint8_t zeros[4];
   struct kosm_dump_event e = {type, ctx, region, len, where};
   struct iovec v[3] = {{&e, sizeof(e)}, {(void *)bytes, len},
                        {(void *)zeros, (4 - (len & 3)) & 3}};
   const uint64_t n = sizeof(e) + len + v[2].iov_len;
   pthread_mutex_lock(&dump.lock);
   if (dump.fd >= 0 && dump.bytes + n > dump.most) {
      close(dump.fd);
      dump.fd = -1;
   }
   if (dump.fd >= 0 && writev(dump.fd, v, 3) == (ssize_t)n)
      dump.bytes += n;
   pthread_mutex_unlock(&dump.lock);
}

/* The chunks of a stream from its first record to S_END, each as far as its
 * records go; what cannot be walked ends the walk (the decode says why). */
static void
dump_stream(struct kh_ctx *c, struct kosm_ref ref)
{
   for (uint32_t chunk = 0; chunk < KOSM_MAX_STREAM_CHUNKS; chunk++) {
      struct kh_region *r = kh_region_get(c, ref.region);
      if (!r || !r->ptr || (ref.offset & 3) || ref.offset >= r->size)
         return;
      const uint64_t start = ref.offset;
      uint64_t pos = start;
      bool next = false, end = false;
      while (!next && !end && pos + 4 <= r->size) {
         uint32_t hdr = *(volatile uint32_t *)(r->ptr + pos);
         uint32_t words = kosm_hdr_words(hdr), op = kosm_hdr_op(hdr);
         if (!words || pos + words * 4ull > r->size)
            break;
         if (op == KOSM_OP_S_JUMP && words == KOSM_WORDS(struct kosm_s_jump)) {
            memcpy(&ref, r->ptr + pos + 4, sizeof(ref));
            next = true;
         }
         end = op == KOSM_OP_S_END;
         pos += words * 4ull;
      }
      if (pos > start)
         kh_dump(KOSM_DUMP_S, c->index, r->id, start, r->ptr + start,
                 (uint32_t)(pos - start));
      if (!next)
         return;
   }
}

/* What a context ring record made the helper read from the guest's regions,
 * then the record (ring thread, after the decode). */
static void
dump_ring_record(struct kh_ctx *c, const uint32_t *rec, uint32_t words)
{
   const uint32_t op = kosm_hdr_op(rec[0]);
   if (op == KOSM_OP_COMMIT && words >= KOSM_WORDS(struct kosm_commit)) {
      const struct kosm_ref *refs =
         (const struct kosm_ref *)(rec + KOSM_WORDS(struct kosm_commit));
      for (uint32_t i = 0; i < (words - KOSM_WORDS(struct kosm_commit)) / 2; i++)
         dump_stream(c, refs[i]);
   } else if (op == KOSM_OP_CREATE_LIBRARY &&
              words == KOSM_WORDS(struct kosm_create_library)) {
      const struct kosm_create_library *l = (const void *)rec;
      struct kh_region *r = kh_region_get(c, l->blob.region);
      if (r && r->ptr && l->blob.offset <= r->size &&
          l->size <= r->size - l->blob.offset && l->size <= (256u << 20))
         kh_dump(KOSM_DUMP_B, c->index, r->id, l->blob.offset,
                 r->ptr + l->blob.offset, l->size);
   }
   kh_dump(KOSM_DUMP_R, c->index, 0, 0, rec, words * 4);
}

/* Raise MSI vector 2 after the caller has already issued a seq_cst Dekker fence. */
static void
kh_raise_irq_fenced(struct kosm_host *h)
{
   _Atomic uint32_t *state = (_Atomic uint32_t *)&h->kb->irq_state;
   uint32_t cur = atomic_load_explicit(state, memory_order_acquire);
   if (cur == KOSM_IRQ_FIRED) {
      atomic_fetch_add_explicit(&h->st.irqs_coalesced, 1, memory_order_relaxed);
      return;
   }
   if (cur == KOSM_IRQ_ARMED) {
      uint32_t expected = KOSM_IRQ_ARMED;
      if (!atomic_compare_exchange_strong_explicit(
             state, &expected, KOSM_IRQ_FIRED,
             memory_order_acq_rel, memory_order_acquire)) {
         if (expected == KOSM_IRQ_FIRED) {
            atomic_fetch_add_explicit(&h->st.irqs_coalesced, 1,
                                      memory_order_relaxed);
            return;
         }
      }
   }
   atomic_fetch_add_explicit(&h->st.irqs, 1, memory_order_relaxed);
   if (h->cfg.raise_irq)
      h->cfg.raise_irq(h->cfg.user);
}

/* Raise MSI vector 2, coalescing when the guest opts into KOSM_FEATURE_IRQ_ARMED. */
void
kh_raise_irq(struct kosm_host *h)
{
   /* Dekker fence: order preceding release stores (completed[], events_seq,
    * values_seq, consumed, shown_seq, modes_seq, free_done, closed, state)
    * before inspecting or consuming the guest's armed state. */
   atomic_thread_fence(memory_order_seq_cst);
   kh_raise_irq_fenced(h);
}

/* Raise vector 2 if the kernel says someone waits for one of bits. */
void
kh_maybe_irq_index(struct kosm_host *h, uint32_t index, uint32_t bits)
{
   atomic_thread_fence(memory_order_seq_cst);
   uint32_t w = atomic_load_explicit(
      (_Atomic uint32_t *)&h->kb->ctx_wait[index], memory_order_acquire);
   if (w & bits)
      kh_raise_irq_fenced(h);
}

void
kh_maybe_irq(struct kh_ctx *c, uint32_t bits)
{
   kh_maybe_irq_index(c->host, c->index, bits);
}

void
kh_values_bumped(struct kh_ctx *c)
{
   atomic_fetch_add_explicit((_Atomic uint64_t *)&c->hdr->values_seq, 1,
                             memory_order_release);
   atomic_fetch_add_explicit((_Atomic uint64_t *)&c->kctx->values_seq, 1,
                             memory_order_release);
   kh_maybe_irq(c, KOSM_WAIT_VALUE);
}

void
kh_refuse(struct kh_ctx *c, uint32_t err, uint64_t pos, uint32_t op)
{
   kh_refuse_text(c, err, pos, op, c->what, c->why);
}

void
kh_refuse_text(struct kh_ctx *c, uint32_t err, uint64_t pos, uint32_t op,
               const char *what, const char *why)
{
   bool was = atomic_exchange(&c->refused, true);
   if (was)
      return;
   kh_as_turn_wake(c);
   pthread_mutex_lock(&c->compl_lock);
   if (atomic_load_explicit(&c->gone, memory_order_relaxed)) {
      pthread_mutex_unlock(&c->compl_lock);
      return;
   }
   c->hdr->error = err;
   c->hdr->error_pos = pos;
   c->hdr->error_op = op;
   atomic_store_explicit((_Atomic uint32_t *)&c->hdr->state,
                         KOSM_STATE_REFUSED, memory_order_release);
   atomic_store_explicit((_Atomic uint32_t *)&c->kctx->state,
                         KOSM_STATE_REFUSED, memory_order_release);
   for (uint32_t i = 0; i < c->queues; i++)
      if (c->q[i].done_waiting)
         pthread_cond_signal(&c->q[i].done_cond);
   pthread_mutex_unlock(&c->compl_lock);
   kh_ctx_compile_wake(c);
   kh_vk_ctx_wake(c);
   /* Wake started encode threads (and unblock any unstarted queue's show_event)
    * so display waits on unsubmitted commits never stall after refusal. */
   for (uint32_t i = 0; i < c->queues; i++) {
      struct kh_queue *q = &c->q[i];
      pthread_mutex_lock(&q->lock);
      if (q->thread_started) {
         pthread_cond_signal(&q->cond);
      } else if (q->show_event) {
         uint64_t target = atomic_load_explicit(&q->show_wait_max,
                                                memory_order_acquire);
         uint64_t handed = atomic_load_explicit(&q->handed, memory_order_acquire);
         if (handed > target)
            target = handed;
         if (target > q->show_cpu_signaled) {
            kh_x_signal_event_cpu(q->show_event, target);
            q->show_cpu_signaled = target;
            if (target > q->show_signaled)
               q->show_signaled = target;
         }
      }
      pthread_mutex_unlock(&q->lock);
   }
   atomic_fetch_add(&c->host->st.refused, 1);
   /* what was refused and the check that failed, when the ring
    * thread knows them (kh_refuse_rec, kh_why) */
   kh_log(c->host, KOSM_HOST_LOG_WARN,
          "ctx %u (pid %u): refused, error %u at ring position %llu, op 0x%02x%s%s%s%s",
          c->index, c->pid, err, (unsigned long long)pos, op,
          what[0] ? ": " : "", what, why[0] ? "; failed: " : "", why);
   kh_maybe_irq(c, ~0u);
}

void
kh_refuse_rec(struct kh_ctx *c, uint32_t err, uint64_t pos, const uint32_t *rec,
              uint32_t words)
{
   if (!atomic_load(&c->refused))
      kh_describe(c, rec, words, c->what, sizeof(c->what));
   kh_refuse(c, err, pos, kosm_hdr_op(rec[0]));
}

/* ------------------------------------------------------------------------
 * Completion (Metal's feedback thread)
 * ------------------------------------------------------------------------ */

/* true when consumed moved: the caller, out of the lock, wakes a W6 waiter
 * (kh_maybe_irq KOSM_WAIT_CONSUMED; without it a full ring slept to the end
 * of its 100 ms slice) */
bool
kh_update_consumed_locked(struct kh_ctx *c)
{
   /* compl_lock held: the ring position up to which records and their
    * streams are decoded: our tail, or the oldest queue or async compile still behind. */
   if (atomic_load_explicit(&c->gone, memory_order_relaxed))
      return false;
   uint64_t consumed = c->decoded_tail;
   for (uint32_t q = 0; q < c->queues; q++)
      if (c->encoded_pos[q] < c->pending_pos[q] &&
          c->encoded_pos[q] < consumed)
         consumed = c->encoded_pos[q];
   /* First, so that a guest that reads consumed and then encoded never finds
    * it behind. A commit that needs an unfinished build is not encoded yet. */
   if (consumed > atomic_load_explicit((_Atomic uint64_t *)&c->hdr->encoded,
                                       memory_order_relaxed))
      atomic_store_explicit((_Atomic uint64_t *)&c->hdr->encoded, consumed,
                            memory_order_release);
   if (c->pipe_jobs_head) {
      uint64_t pos = kh_pipe_job_pos(c->pipe_jobs_head);
      if (pos < consumed)
         consumed = pos;
   }
   uint64_t old = atomic_load_explicit((_Atomic uint64_t *)&c->hdr->consumed,
                                       memory_order_relaxed);
   if (consumed > old) {
      atomic_store_explicit((_Atomic uint64_t *)&c->hdr->consumed, consumed,
                            memory_order_release);
      atomic_store_explicit((_Atomic uint64_t *)&c->kctx->consumed, consumed,
                            memory_order_release);
      return true;
   }
   return false;
}

/* A completion's GPU interval for the helper's busy history. The host may
 * be freed while a completion is still to come (a commit past the close's
 * limit, then kosm_host_stop): gone is set under compl_lock before anything
 * of the host goes, and c itself is alive here, since this commit is not yet
 * counted done. Hold callbacks while recording outside compl_lock so
 * gpu_history.lock never nests under compl_lock. */
void
kh_commit_gpu_time(struct kh_ctx *c, double start, double end)
{
   if (!(isfinite(start) && isfinite(end) && start > 0 && end > start))
      return;
   atomic_fetch_add_explicit(&c->callbacks, 1, memory_order_relaxed);
   pthread_mutex_lock(&c->compl_lock);
   const bool gone = atomic_load_explicit(&c->gone, memory_order_relaxed);
   pthread_mutex_unlock(&c->compl_lock);
   if (!gone)
      kh_gpu_record(&c->host->gpu_history, start, end);
   atomic_fetch_sub_explicit(&c->callbacks, 1, memory_order_release);
}

void
kh_mark_encoded(struct kh_ctx *c, struct kh_queue *q, uint64_t ring_end)
{
   pthread_mutex_lock(&c->compl_lock);
   c->encoded_pos[q->index] = ring_end;
   atomic_fetch_add_explicit(&c->reap_seq, 1, memory_order_release);
   const bool moved = kh_update_consumed_locked(c);
   pthread_mutex_unlock(&c->compl_lock);
   if (moved)
      kh_maybe_irq(c, KOSM_WAIT_CONSUMED);
}

static void
done_put(struct kh_queue *q, uint64_t commit_no, uint32_t flags, uint32_t error,
         double start, double end)
{
   uint32_t i = commit_no % KH_WINDOW;
   q->done[i] = 1;
   q->done_flags[i] = (uint8_t)flags;
   q->done_error[i] = error;
   q->done_start[i] = (uint64_t)(start * 1e9);
   q->done_end[i] = (uint64_t)(end * 1e9);
}

/* kh_ahead() keeps commits that run inside the window. Those a refused
 * context's encode thread skips come all at once, however many were handed,
 * while one before them may still run or wait: they queue up here. */
static void
late_put(struct kh_queue *q, uint64_t commit_no, uint32_t flags, uint32_t error)
{
   struct kh_late_done *l = malloc(sizeof(*l));
   if (!l)
      return; /* the close ends at its limit then */
   *l = (struct kh_late_done){.commit_no = commit_no, .flags = flags, .error = error};
   if (q->late)
      q->late_tail->next = l;
   else
      q->late = l;
   q->late_tail = l;
}

static void
late_take(struct kh_queue *q)
{
   struct kh_late_done *l;
   while ((l = q->late) && l->commit_no - q->done_upto <= KH_WINDOW) {
      done_put(q, l->commit_no, l->flags, l->error, 0, 0);
      q->late = l->next;
      free(l);
   }
}

void
kh_commit_complete_batch(struct kh_ctx *c, uint32_t queue, uint64_t first_no,
                         uint32_t count, const uint32_t *flags,
                         const double *starts, const double *ends,
                         uint32_t error, double gpu_start, double gpu_end)
{
   struct kh_queue *q = &c->q[queue];
   uint64_t completed_n = 0;
   bool advanced = false;
   /* before done_upto can move: a closer that saw every commit done waits
    * for callbacks to reach 0 before it frees c */
   atomic_fetch_add_explicit(&c->callbacks, 1, memory_order_relaxed);
   pthread_mutex_lock(&c->compl_lock);
   if (__builtin_expect(q->taken != NULL, 0) &&
       !atomic_load_explicit(&c->gone, memory_order_relaxed)) {
      /* before these commits count as completed: until then their graves
       * hold all that the builds could take, from then on the children do.
       * Once gone, the records are the closer's, and callbacks holds it up
       * for one that got them before. */
      struct kh_as2_taken *taken = kh_as2_taken_out(q, first_no, count);
      if (taken) {
         pthread_mutex_unlock(&c->compl_lock);
         kh_as2_children(c, taken, error && !kh_no_gpu);
         pthread_mutex_lock(&c->compl_lock);
      }
   }
   const bool gone = atomic_load_explicit(&c->gone, memory_order_relaxed);
   for (uint32_t m = 0; m < count; m++) {
      const uint64_t commit_no = first_no + m;
      if (commit_no <= q->done_upto)
         continue;
      if (commit_no - q->done_upto <= KH_WINDOW)
         done_put(q, commit_no, flags[m], error, starts[m], ends[m]);
      else
         late_put(q, commit_no, flags[m], error);
   }
   /* in order: the helper holds back a later one until earlier ones */
   for (;;) {
      if (__builtin_expect(q->late != NULL, 0))
         late_take(q);
      uint64_t next = q->done_upto + 1;
      uint32_t i = next % KH_WINDOW;
      if (!q->done[i])
         break;
      q->done[i] = 0;
      advanced = true;
      if (gone) {
         /* closed: the block and the kernel's lines are no longer this
          * context's; only the count moves */
         atomic_store_explicit((_Atomic uint64_t *)&q->done_upto, next,
                               memory_order_release);
         continue;
      }
      if (q->done_flags[i] & KOSM_COMMIT_FEEDBACK) {
         uint64_t head = c->hdr->compl_head;
         struct kosm_completion *r = (struct kosm_completion *)
            (c->block + c->compl_offset) + (head & (c->compl_count - 1));
         r->commit_no = next;
         r->queue = queue;
         r->error = q->done_error[i];
         r->gpu_start_ns = q->done_start[i];
         r->gpu_end_ns = q->done_end[i];
         atomic_store_explicit((_Atomic uint64_t *)&c->hdr->compl_head,
                               head + 1, memory_order_release);
      }
      if (q->done_error[i] && !atomic_load(&c->refused)) {
         c->hdr->error = KOSM_ERR_METAL;
         c->hdr->error_detail = q->done_error[i];
         atomic_store_explicit((_Atomic uint32_t *)&c->hdr->state,
                               KOSM_STATE_LOST, memory_order_release);
         atomic_store_explicit((_Atomic uint32_t *)&c->kctx->state,
                               KOSM_STATE_LOST, memory_order_release);
      }
      atomic_store_explicit((_Atomic uint64_t *)&q->done_upto, next,
                            memory_order_release);
      completed_n++;
   }
   if (advanced) {
      atomic_fetch_add_explicit(&c->reap_seq, 1, memory_order_release);
      if (q->done_waiting)
         pthread_cond_signal(&q->done_cond);
   }
   if (completed_n) {
      atomic_store_explicit((_Atomic uint64_t *)&c->hdr->completed[queue],
                            q->done_upto, memory_order_release);
      atomic_store_explicit((_Atomic uint64_t *)&c->kctx->completed[queue],
                            q->done_upto, memory_order_release);
   }
   const bool multi_late = q->multi_late && q->done_upto >= q->handed;
   if (multi_late)
      q->multi_late = false;
   pthread_mutex_unlock(&c->compl_lock);
   if (multi_late) {
      void *pool = kh_x_pool_push();
      kh_multi_release(q, NULL);
      kh_x_pool_drain(&pool);
   }
   if (!gone) {
      kh_gpu_record(&c->host->gpu_history, gpu_start, gpu_end);
      if (completed_n) {
         atomic_fetch_add(&c->host->st.completed, completed_n);
         kh_maybe_irq(c, KOSM_WAIT_QUEUE | KOSM_WAIT_COMPL);
      }
      /* Wake a sleeping ring thread immediately when a grave may now be
       * reapable, avoiding waiting for poll()'s timeout to advance free_done. */
      if (advanced &&
          atomic_load_explicit(&c->has_graves, memory_order_acquire) &&
          atomic_load_explicit((_Atomic uint32_t *)&c->host->dp->helper_sleeping,
                               memory_order_acquire)) {
         char b = 1;
         (void)write(c->host->kick_pipe[1], &b, 1);
      }
   }
   /* the last look at c */
   atomic_fetch_sub_explicit(&c->callbacks, 1, memory_order_release);
}

void
kh_commit_complete(struct kh_ctx *c, uint32_t queue, uint64_t commit_no,
                   uint32_t flags, uint32_t error, double start, double end,
                   double gpu_start, double gpu_end)
{
   kh_commit_complete_batch(c, queue, commit_no, 1u, &flags, &start, &end,
                            error, gpu_start, gpu_end);
}

void
kh_commit_done(struct kh_ctx *c, uint32_t queue, uint64_t commit_no,
               uint32_t flags, uint32_t error, double start, double end)
{
   kh_commit_complete(c, queue, commit_no, flags, error, start, end, 0, 0);
}

/* ------------------------------------------------------------------------
 * Turns: commits with KOSM_COMMIT_AS encoded in ring order over all queues
 *
 * A queue has its own in order, and nothing is skipped but in a refused or
 * closing context, where nobody waits any more. So one number says it all.
 * Who waits is not in the way of those before it: they may wait for their
 * queue's earlier commits, and those, by the guest's rule (PROTOCOL.md, "Any
 * queue"), only for what is before them in the ring. Of this queue that is
 * what it has encoded, so nothing of it may stay behind in the coalesced
 * batch while its thread sleeps here.
 * ------------------------------------------------------------------------ */
bool
kh_as_turn(struct kh_queue *q, uint64_t as_seq)
{
   struct kh_ctx *c = q->ctx;
   bool ok;
   pthread_mutex_lock(&c->as_lock);
   for (;;) {
      ok = !atomic_load(&c->refused) && !atomic_load(&q->stop);
      if (!ok || c->as_encoded + 1 >= as_seq)
         break;
      if (q->coalesce.commit_count > 0) {
         pthread_mutex_unlock(&c->as_lock);
         kh_coalesce_flush(q, KH_FLUSH_AS_TURN);
         pthread_mutex_lock(&c->as_lock);
         continue;
      }
      pthread_cond_wait(&c->as_cond, &c->as_lock);
   }
   pthread_mutex_unlock(&c->as_lock);
   return ok;
}

void
kh_as_turn_over(struct kh_ctx *c, uint64_t as_seq)
{
   if (!as_seq)
      return;
   pthread_mutex_lock(&c->as_lock);
   if (as_seq > c->as_encoded) {
      c->as_encoded = as_seq;
      pthread_cond_broadcast(&c->as_cond);
   }
   pthread_mutex_unlock(&c->as_lock);
}

void
kh_as_turn_wake(struct kh_ctx *c)
{
   pthread_mutex_lock(&c->as_lock);
   pthread_cond_broadcast(&c->as_cond);
   pthread_mutex_unlock(&c->as_lock);
}

/* Nothing more of the commit will reach Metal: the display and other queues
 * that wait for it go on. */
void
kh_commit_passed(struct kh_queue *q, uint64_t commit_no)
{
   uint64_t cur_sub = atomic_load_explicit(&q->submitted_seq, memory_order_relaxed);
   if (commit_no > cur_sub)
      atomic_store_explicit(&q->submitted_seq, commit_no, memory_order_release);
   if (q->show_event && commit_no > q->show_signaled) {
      if (!kh_no_gpu && q->mtl_queue &&
          !atomic_load_explicit(&q->ctx->refused, memory_order_acquire)) {
         mtl_signal_event(q->mtl_queue, q->show_event, commit_no);
      } else {
         kh_x_signal_event_cpu(q->show_event, commit_no);
         if (commit_no > q->show_cpu_signaled)
            q->show_cpu_signaled = commit_no;
      }
      q->show_signaled = commit_no;
   }
}

/* A handed commit that never reaches Metal (its context was refused, or
 * its streams were): completed at once with an error, in order behind the
 * commits Metal still runs. Without it done_upto stays below handed for
 * good: no grave is reaped (free_done never moves, the kernel keeps every
 * region freed after the refusal) and a close waits its 2 s limit. */
void
kh_commit_skipped(struct kh_queue *q, const struct kh_work *w)
{
   kh_as_turn_over(q->ctx, w->as_seq);
   kh_commit_passed(q, w->commit_no);
   kh_commit_done(q->ctx, q->index, w->commit_no, w->flags,
                  MTL_COMMAND_QUEUE_ERROR_NOT_PERMITTED, 0, 0);
}

/* ------------------------------------------------------------------------
 * Encode threads
 * ------------------------------------------------------------------------ */

static void *
encode_main(void *arg)
{
   struct kh_queue *q = arg;
   struct kh_ctx *c = q->ctx;
   q->thread_port = mach_thread_self();
   pthread_setname_np("kosm-encode");
   bool first = !atomic_exchange_explicit(&c->host->encode_qos_logged, true,
                                          memory_order_relaxed);
   int qos_rc = 0;
   qos_class_t eff = kh_apply_thread_qos(first ? c->host : NULL, "kosm-encode",
                                         QOS_CLASS_USER_INITIATED, &qos_rc);
   if (!first && qos_rc != 0)
      kh_log(c->host, KOSM_HOST_LOG_WARN,
             "kosm-encode: pthread_set_qos_class_self_np(user-initiated) failed: %s (effective %s)",
             strerror(qos_rc), kh_qos_name(eff));
   for (;;) {
      pthread_mutex_lock(&q->lock);
      /* Never sleep while holding uncommitted commits. */
      if (!q->head && q->coalesce.commit_count > 0) {
         const bool drop = atomic_load_explicit(&c->refused, memory_order_acquire) || q->stop;
         pthread_mutex_unlock(&q->lock);
         if (drop)
            kh_coalesce_skip_all(q);
         else
            kh_coalesce_flush(q, KH_FLUSH_EMPTY);
         continue;
      }
      while (!q->head && !q->stop &&
             !(q->show_event &&
               atomic_load_explicit(&c->refused, memory_order_acquire) &&
               atomic_load_explicit(&q->show_wait_max, memory_order_acquire) >
                  q->show_cpu_signaled))
         pthread_cond_wait(&q->cond, &q->lock);
      struct kh_work *w = q->head;
      if (w && q->coalesce.commit_count > 0) {
         const bool is_normal_commit =
            w->op == KOSM_OP_COMMIT && !(w->flags & KOSM_COMMIT_SPARSE_BUFFER);
         const bool drop = atomic_load_explicit(&c->refused, memory_order_acquire) || q->stop;
         if (!is_normal_commit || drop ||
             q->coalesce.cb_cursor + w->count > KH_COALESCE_MAX_CMDS) {
            /* Leave w on q->head; flush or skip the pending batch first. */
            pthread_mutex_unlock(&q->lock);
            if (drop)
               kh_coalesce_skip_all(q);
            else
               kh_coalesce_flush(q, !is_normal_commit
                                       ? (w->op == KOSM_OP_COMMIT ? KH_FLUSH_SPARSE
                                                                  : KH_FLUSH_EVENT_OP)
                                       : KH_FLUSH_MAX_CMDS);
            continue;
         }
      }
      if (w) {
         q->head = w->next;
         if (!q->head)
            q->tail = NULL;
      }
      const bool stop = q->stop;
      pthread_mutex_unlock(&q->lock);

      if (!w) {
         if (q->coalesce.commit_count > 0)
            kh_coalesce_skip_all(q);
         if (q->show_event &&
             atomic_load_explicit(&c->refused, memory_order_acquire)) {
            uint64_t wait_max = atomic_load_explicit(&q->show_wait_max,
                                                     memory_order_acquire);
            if (wait_max > q->show_cpu_signaled) {
               /* Refused queues may have an unsatisfied QUEUE_WAIT ahead on
                * q->mtl_queue, so unblock show_event directly from the CPU. */
               kh_x_signal_event_cpu(q->show_event, wait_max);
               q->show_cpu_signaled = wait_max;
               if (wait_max > q->show_signaled)
                  q->show_signaled = wait_max;
            }
         }
         if (stop)
            break;
         continue;
      }

      if (atomic_load(&c->refused)) {
         if (q->coalesce.commit_count > 0)
            kh_coalesce_skip_all(q);
         /* a refused context's handed work is not run, but its
          * commits complete (graves, close) and its signals are given
          * (no queue or listener waits for them for good) */
         if (w->op == KOSM_OP_COMMIT) {
            kh_commit_skipped(q, w);
         } else if (w->op == KOSM_OP_QUEUE_SIGNAL) {
            mtl_signal_event(q->mtl_queue, w->event->mtl, w->value);
            if (w->event->listener_ctx)
               kh_x_notify(w->event->listener_ctx, w->event->mtl, w->value);
         } else if (w->op == KOSM_OP_QUEUE_WAIT_CTX && w->wait_event) {
            mtl_release(w->wait_event);
            w->wait_event = NULL;
         }
         kh_mark_encoded(c, q, w->ring_end);
         free(w);
         continue;
      }

      if (w->op == KOSM_OP_COMMIT && !(w->flags & KOSM_COMMIT_SPARSE_BUFFER)) {
         kh_encode_commit_coalesced(q, w);
         free(w);
         if (q->coalesce.commit_count > 0) {
            bool adaptive_idle = false;
            const uint32_t target = kh_queue_coalesce_target(q, &adaptive_idle);
            const uint64_t first_no = q->coalesce.commits[0].commit_no;
            const uint64_t last_no =
               q->coalesce.commits[q->coalesce.commit_count - 1].commit_no;
            const uint64_t wait_max =
               atomic_load_explicit(&q->show_wait_max, memory_order_acquire);
            if (adaptive_idle)
               kh_coalesce_flush(q, KH_FLUSH_ADAPTIVE_IDLE);
            else if (target <= 1)
               kh_coalesce_flush(q, KH_FLUSH_DISABLED);
            else if (q->coalesce.commit_count >= target)
               kh_coalesce_flush(q, KH_FLUSH_MAX_COMMITS);
            else if (q->coalesce.stream_records >= KH_COALESCE_MAX_RECORDS)
               kh_coalesce_flush(q, KH_FLUSH_MAX_RECORDS);
            else if (wait_max >= first_no && wait_max <= last_no)
               kh_coalesce_flush(q, KH_FLUSH_SHOW_WAIT);
         }
         continue;
      }

      /* Non-coalesceable work: q->coalesce is empty here. */
      switch (w->op) {
      case KOSM_OP_COMMIT:
         kh_encode_commit(q, w);
         break;
      case KOSM_OP_QUEUE_SIGNAL:
         mtl_signal_event(q->mtl_queue, w->event->mtl, w->value);
         if (w->event->listener_ctx)
            kh_x_notify(w->event->listener_ctx, w->event->mtl, w->value);
         break;
      case KOSM_OP_QUEUE_WAIT:
         kh_x_before_wait(q);
         mtl_wait_for_event(q->mtl_queue, w->event->mtl, w->value);
         q->pending_event_wait = true;
         break;
      case KOSM_OP_QUEUE_WAIT_CTX:
         if (w->wait_event) {
            kh_x_before_wait(q);
            mtl_wait_for_event(q->mtl_queue, w->wait_event, w->value);
            q->pending_event_wait = true;
            mtl_release(w->wait_event);
            w->wait_event = NULL;
         }
         break;
      case KOSM_OP_QUEUE_WAIT_GATE: {
         /* hold this queue's later commits until the kernel's slot is
          * set; the slot index was checked against events_count */
         _Atomic uint64_t *slot =
            (_Atomic uint64_t *)(c->block + c->events_offset) + w->gate_slot;
         while (atomic_load_explicit(slot, memory_order_acquire) < w->value &&
                !q->stop && !atomic_load(&c->refused)) {
            struct timespec ts = {0, 50000};
            nanosleep(&ts, NULL);
         }
         break;
      }
      }
      kh_mark_encoded(c, q, w->ring_end);
      free(w);
   }
   if (q->coalesce.commit_count > 0)
      kh_coalesce_skip_all(q);
   atomic_fetch_add(&c->host->encode_cpu_retired, thread_cpu_ns(q->thread_port));
   mach_port_deallocate(mach_task_self(), q->thread_port);
   q->thread_port = 0;
   return NULL;
}

/* ------------------------------------------------------------------------
 * Contexts (kernel ring)
 * ------------------------------------------------------------------------ */

struct area { uint64_t off, len; };

static bool
layout_ok(const struct kosm_k_ctx_open *o)
{
   if (o->size < sizeof(struct kosm_ctx_header) || o->size > CTX_MAX_BLOCK ||
       o->size % KOSM_HOST_PAGE)
      return false;
   if (o->queues == 0 || o->queues > KOSM_MAX_QUEUES)
      return false;
   if (o->ring_size < 4096 || (o->ring_size & (o->ring_size - 1)) ||
       o->ring_offset % 8)
      return false;
   if (o->compl_count == 0 || (o->compl_count & (o->compl_count - 1)) ||
       o->compl_offset % 8)
      return false;
   if (o->values_count > KOSM_ID_MAX + 1 || o->values_offset % 8 ||
       o->events_offset % 8 || o->regions_offset % 8 ||
       o->regions_count < 2 || o->regions_count > 65536)
      return false;
   struct area a[6] = {
      {0, sizeof(struct kosm_ctx_header)},
      {o->ring_offset, o->ring_size},
      {o->compl_offset, (uint64_t)o->compl_count * sizeof(struct kosm_completion)},
      {o->values_offset, (uint64_t)o->values_count * sizeof(struct kosm_value_slot)},
      {o->events_offset, (uint64_t)o->events_count * 8},
      {o->regions_offset, (uint64_t)o->regions_count * sizeof(struct kosm_region_slot)},
   };
   for (int i = 0; i < 6; i++) {
      if (a[i].off > o->size || a[i].len > o->size - a[i].off)
         return false;
      for (int j = 0; j < i; j++)
         if (a[i].len && a[j].len && a[i].off < a[j].off + a[j].len &&
             a[j].off < a[i].off + a[i].len)
            return false;
   }
   return true;
}

/* Lazily create the context's Metal residency set (standard Kosmodrom contexts). */
bool
kh_ensure_residency(struct kh_ctx *c)
{
   if (c->residency)
      return true;
   c->residency = mtl_new_residency_set(c->host->device);
   return c->residency != NULL;
}

/* What stands in for the argument tables and addresses a guest leaves out
 * (ring thread, before an encode thread or a table needs it). Committed here:
 * a queue may start after its commit saw to the residency set. */
bool
kh_ensure_nothing(struct kh_ctx *c)
{
   if (c->no_table)
      return true;
   if (!kh_ensure_residency(c))
      return false;
   c->no_table = kh_x_no_table(c->host->device, &c->nothing, &c->nothing_gpu);
   if (!c->no_table)
      return false;
   mtl_residency_set_add_allocation(c->residency, c->nothing);
   mtl_residency_set_commit(c->residency);
   return true;
}

/* A queue's Metal queue and encode thread, at its first work (ring thread). */
bool
kh_queue_start(struct kh_ctx *c, uint32_t index)
{
   struct kh_queue *q = &c->q[index];
   if (q->thread_started)
      return true;
   if (!kh_ensure_nothing(c))
      return false;
   if (!q->mtl_queue) {
      q->mtl_queue = mtl_new_command_queue(c->host->device);
      if (!q->mtl_queue)
         return false;
      mtl_command_queue_add_residency_set(q->mtl_queue, c->residency);
   }
   if (!q->show_event) {
      void *ev = mtl_new_shared_event(c->host->device);
      pthread_mutex_lock(&q->lock);
      if (!q->show_event)
         q->show_event = ev;
      else if (ev)
         mtl_release(ev);
      pthread_mutex_unlock(&q->lock);
   }
   pthread_attr_t attr;
   pthread_attr_init(&attr);
   pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
   int rc = pthread_create(&q->thread, &attr, encode_main, q);
   pthread_attr_destroy(&attr);
   if (rc != 0)
      return false;
   pthread_mutex_lock(&q->lock);
   q->thread_started = true;
   if (atomic_load_explicit(&c->refused, memory_order_acquire))
      pthread_cond_signal(&q->cond);
   pthread_mutex_unlock(&q->lock);
   return true;
}

static void
ctx_open(struct kosm_host *h, const struct kosm_k_ctx_open *o, uint32_t index)
{
   if (index >= KOSM_MAX_CONTEXTS) {
      kh_log(h, KOSM_HOST_LOG_ERROR, "K_CTX_OPEN: index %u", index);
      return;
   }
   ctx_reopen(h, index, o->open_serial);
   struct kosm_kernel_ctx *kctx = &h->kb->ctx[index];
   /* a block in pieces (1.5): pad is the number of pieces in its table */
   const bool pieces = o->kind == KOSM_REGION_PAGES;
   if ((o->pad && !pieces) ||
       (o->kind != KOSM_REGION_GUEST && o->kind != KOSM_REGION_WINDOW && !pieces) ||
       (o->version >> 16) != KOSM_VERSION_MAJOR || !layout_ok(o)) {
      kh_log(h, KOSM_HOST_LOG_ERROR, "K_CTX_OPEN %u: bad layout", index);
      kctx->state = KOSM_STATE_REFUSED;
      return;
   }
   struct kh_ctx *c = calloc(1, sizeof(*c));
   if (!c)
      return;
   c->host = h;
   c->index = index;
   c->open_serial = o->open_serial;
   c->pid = o->pid;
   c->queues = o->queues;
   c->block_size = o->size;
   c->ring_offset = o->ring_offset;
   c->ring_size = o->ring_size;
   c->compl_offset = o->compl_offset;
   c->compl_count = o->compl_count;
   c->values_offset = o->values_offset;
   c->values_count = o->values_count;
   c->events_offset = o->events_offset;
   c->events_count = o->events_count;
   c->regions_offset = o->regions_offset;
   c->regions_count = o->regions_count;
   c->kctx = kctx;
   pthread_mutex_init(&c->compl_lock, NULL);
   pthread_rwlock_init(&c->buf_lock, NULL);
   pthread_mutex_init(&c->compile_lock, NULL);
   pthread_cond_init(&c->compile_cond, NULL);
   pthread_mutex_init(&c->as_lock, NULL);
   pthread_cond_init(&c->as_cond, NULL);
   if (pieces) {
      char why[160] = "";
      c->block = kh_pieces_map(h, index, 0, kosm_u64_get(o->gpa), o->pad,
                               o->size, why, sizeof(why));
      c->block_pieces = c->block != NULL;
      if (!c->block)
         kh_log(h, KOSM_HOST_LOG_ERROR, "K_CTX_OPEN %u: %s", index, why);
   } else {
      c->block = h->cfg.map(h->cfg.user, index, 0, o->kind,
                            kosm_u64_get(o->gpa), o->size);
   }
   c->regions = calloc(c->regions_count, sizeof(*c->regions));
   if (!c->block || !c->regions) {
      kh_log(h, KOSM_HOST_LOG_ERROR, "K_CTX_OPEN %u: cannot map or allocate", index);
      kctx->state = KOSM_STATE_REFUSED;
      if (c->block_pieces)
         kh_pieces_unmap(c->block, o->size);
      else if (c->block && h->cfg.unmap)
         h->cfg.unmap(h->cfg.user, index, 0, c->block, o->size);
      pthread_cond_destroy(&c->compile_cond);
      pthread_mutex_destroy(&c->compile_lock);
      pthread_cond_destroy(&c->as_cond);
      pthread_mutex_destroy(&c->as_lock);
      pthread_rwlock_destroy(&c->buf_lock);
      pthread_mutex_destroy(&c->compl_lock);
      free(c->regions);
      free(c);
      return;
   }
   c->hdr = (struct kosm_ctx_header *)c->block;
   /* our lines start clean; the process's lines are not ours */
   c->hdr->ring_tail = 0;
   c->hdr->consumed = 0;
   c->hdr->encoded = 0;
   c->hdr->error = 0;
   c->hdr->error_pos = 0;
   c->hdr->error_op = 0;
   c->hdr->error_detail = 0;
   c->hdr->refusals = 0;
   c->hdr->compl_head = 0;
   memset(c->hdr->completed, 0, sizeof(c->hdr->completed));
   memset((void *)kctx, 0, sizeof(*kctx));
   c->hdr->state = KOSM_STATE_OK;

   /* Queues and residency start lazily on first standard Kosmodrom work so
    * Split-ICD contexts do not allocate an unused Metal queue or encode thread. */
   for (uint32_t i = 0; i < c->queues; i++) {
      struct kh_queue *q = &c->q[i];
      q->ctx = c;
      q->index = i;
      pthread_mutex_init(&q->lock, NULL);
      pthread_cond_init(&q->cond, NULL);
      pthread_cond_init(&q->done_cond, NULL);
   }
   c->hdr->allocated_bytes = h->mem_last;
   pthread_mutex_lock(&h->ctx_lock);
   h->ctx[index] = c;
   pthread_mutex_unlock(&h->ctx_lock);
   h->open[h->nopen++] = index;
   kh_log(h, KOSM_HOST_LOG_INFO,
          "ctx %u open: pid %u, %u queues, ring %u B, %u values, %u regions",
          index, c->pid, c->queues, c->ring_size, c->values_count,
          c->regions_count);
}

/* The answer to a K_SHOW: shown_seq only grows, show_refused counts the
 * records nothing was shown for, and vector 2 says that the words moved. */
__attribute__((visibility("default"))) void
kosm_host_shown(struct kosm_host *h, uint64_t seq, int shown)
{
   if (!h)
      return;
   _Atomic uint64_t *word = (_Atomic uint64_t *)&h->kb->shown_seq;
   if (!shown)
      atomic_fetch_add_explicit((_Atomic uint64_t *)&h->kb->show_refused, 1,
                                memory_order_release);
   uint64_t old = atomic_load_explicit(word, memory_order_relaxed);
   while (old < seq &&
          !atomic_compare_exchange_weak_explicit(word, &old, seq,
                                                 memory_order_release,
                                                 memory_order_relaxed))
      ;
   kh_raise_irq(h);
}

static bool ctx_decode(struct kosm_host *h, struct kh_ctx *c);

static bool
ctx_decode_one(struct kosm_host *h, struct kh_ctx *c)
{
   c->decoding = true;
   h->decode_depth++;
   const bool progress = ctx_decode(h, c);
   h->decode_depth--;
   c->decoding = false;
   drain_deferred(h);
   return progress;
}

/* Ring thread: retain a producer queue's per-commit MTLSharedEvent for a
 * GPU wait (K_SHOW with KOSM_SHOW_WAIT_COMMIT or KOSM_OP_QUEUE_WAIT_CTX).
 * Drains the producer's ring in a bounded loop if commit_no has not yet been
 * handed, and never returns an event for an unarrived, refused, closed, or
 * already-completed commit. */
void *
kh_acquire_wait_event(struct kosm_host *h, uint32_t prod_ctx,
                      uint32_t prod_queue, uint32_t prod_serial,
                      uint64_t commit_no, bool is_show, uint64_t seq_or_ctx)
{
   struct kh_ctx *prod = h->ctx[prod_ctx];
   if (!commit_no || !prod || prod->open_serial != prod_serial ||
       prod_queue >= prod->queues ||
       atomic_load_explicit(&prod->refused, memory_order_acquire))
      return NULL;
   struct kh_queue *prod_q = &prod->q[prod_queue];
   const bool prod_vk = atomic_load_explicit(&prod->is_vk_split, memory_order_acquire);
   if (prod_vk) {
      if (prod->maps)
         kh_maps_finish(prod, true);
      if (commit_no > atomic_load_explicit(&prod_q->handed, memory_order_acquire)) {
         kh_vk_ctx_wake(prod);
         kh_vk_wait_handed(prod, prod_queue, commit_no, 50u);
      }
   } else if (commit_no > atomic_load_explicit(&prod_q->handed, memory_order_acquire) &&
              !prod->decoding && h->decode_depth < 4) {
      /* kring_drain() or a consumer context ring may run before the producer
       * context ring, so a wait carrying a just-submitted commit can arrive
       * while the commit is still in the producer's ring. Drain prod's ring
       * first so handed reflects every commit the guest published, then
       * strictly require commit_no <= prod_q->handed so an unarrived commit
       * can never stall the waiter. */
      for (int tries = 0;
           tries < 16 &&
           commit_no > atomic_load_explicit(&prod_q->handed, memory_order_acquire);
           tries++) {
         if (atomic_load_explicit(&prod->refused, memory_order_acquire))
            break;
         prod->head_seen = atomic_load_explicit(
            (_Atomic uint64_t *)&prod->hdr->ring_head, memory_order_acquire);
         if (prod->head_seen <= prod->tail)
            break;
         const uint64_t before = prod->tail;
         const bool progress = ctx_decode_one(h, prod);
         if (h->ctx[prod_ctx] != prod) {
            prod = NULL;
            break;
         }
         if (!progress || (prod->tail == before && prod->maps))
            break;
      }
   }
   if (!prod || h->ctx[prod_ctx] != prod ||
       atomic_load_explicit(&prod->refused, memory_order_acquire))
      return NULL;
   const uint64_t done = atomic_load_explicit(
      (_Atomic uint64_t *)&prod_q->done_upto, memory_order_acquire);
   if (done >= commit_no)
      return NULL;
   const uint64_t handed = atomic_load_explicit(&prod_q->handed, memory_order_acquire);
   if (commit_no > handed) {
      if (is_show) {
         if (h->show_complaints++ < 8)
            kh_log(h, KOSM_HOST_LOG_WARN,
                   "K_SHOW %llu: wait commit %llu not handed (handed %llu) on ctx %u q %u",
                   (unsigned long long)seq_or_ctx,
                   (unsigned long long)commit_no,
                   (unsigned long long)handed, prod_ctx, prod_queue);
      } else if (h->ctx_wait_complaints++ < 8) {
         kh_log(h, KOSM_HOST_LOG_WARN,
                "ctx %llu: QUEUE_WAIT_CTX commit %llu not handed (handed %llu) on prod ctx %u q %u",
                (unsigned long long)seq_or_ctx,
                (unsigned long long)commit_no,
                (unsigned long long)handed, prod_ctx, prod_queue);
      }
      return NULL;
   }
   pthread_mutex_lock(&prod_q->lock);
   void *ev = prod_q->show_event;
   if (!ev) {
      pthread_mutex_unlock(&prod_q->lock);
      return NULL;
   }
   uint64_t prev_max = atomic_load_explicit(&prod_q->show_wait_max,
                                            memory_order_relaxed);
   while (commit_no > prev_max &&
          !atomic_compare_exchange_weak_explicit(&prod_q->show_wait_max,
                                                 &prev_max, commit_no,
                                                 memory_order_seq_cst,
                                                 memory_order_relaxed))
      ;
   void *ret = NULL;
   if (!atomic_load_explicit(&prod->refused, memory_order_seq_cst) &&
       atomic_load_explicit((_Atomic uint64_t *)&prod_q->done_upto,
                            memory_order_acquire) < commit_no)
      ret = mtl_retain(ev);
   pthread_mutex_unlock(&prod_q->lock);
   return ret;
}

/* K_SHOW: the record's own words are checked here, the surface behind the
 * mapping id by the callee, which holds the mapper. A record that is not
 * handed on is answered here, so the guest's flip never waits for nothing. */
static void
show(struct kosm_host *h, const struct kosm_k_show *rec, uint32_t arg,
     const struct kosm_k_show_wait *wait_rec)
{
   const uint32_t mapping_id = rec->mapping_id;
   const uint32_t width = rec->width, height = rec->height;
   const uint32_t pitch = rec->pitch, format = rec->format;
   const uint64_t seq = kosm_u64_get(rec->seq);
   const uint32_t transfer = arg & ~KOSM_SHOW_WAIT_COMMIT;

   /* An old seq would be an answer nobody waits for: not shown, not told. */
   if (seq <= h->show_seq) {
      kh_log(h, KOSM_HOST_LOG_WARN, "K_SHOW: seq %llu after %llu",
             (unsigned long long)seq, (unsigned long long)h->show_seq);
      return;
   }
   h->show_seq = seq;
   /* Owned surfaces already passed NEW's format-specific size and alignment
    * checks. Require the exact stored description. Mapper surfaces keep the
    * original BGRA8 record checks; the callee checks the mapper's layout. */
   bool fits;
   if (mapping_id & KOSM_SURFACE_OWN)
      fits = kh_own_shows(h, mapping_id, width, height, pitch, format);
   else
      fits = mapping_id && width && height && width <= 16384 && height <= 16384 &&
             pitch / 4 >= width && pitch <= 4 * 16384 + 64 && format == KH_SHOW_BGRA8;
   if (transfer && !(transfer == KOSM_SHOW_PQ &&
                     (h->dp->caps.features &
                      (KOSM_FEATURE_SURFACE_HDR10 | KOSM_FEATURE_SURFACE_HDR10_V2)) &&
                     (format == KH_SHOW_RGB10 || format == KH_SHOW_BGR10)))
      fits = false;
   if (wait_rec &&
       (!(h->dp->caps.features & KOSM_FEATURE_SHOW_WAIT) ||
        wait_rec->pad != 0 ||
        wait_rec->wait_ctx >= KOSM_MAX_CONTEXTS ||
        wait_rec->wait_queue >= KOSM_MAX_QUEUES))
      fits = false;
   if ((!h->cfg.show && !h->cfg.show_wait) || !fits) {
      if (h->show_complaints++ < 8)
         kh_log(h, KOSM_HOST_LOG_WARN,
                "K_SHOW %llu: surface %u, %ux%u pitch %u format %u is not shown",
                (unsigned long long)seq, mapping_id, width, height, pitch, format);
      kosm_host_shown(h, seq, 0);
      return;
   }
   void *wait_event = NULL;
   uint64_t wait_value = 0;
   if (wait_rec && h->cfg.show_wait) {
      const uint64_t commit_no = kosm_u64_get(wait_rec->wait_commit_no);
      wait_event = kh_acquire_wait_event(h, wait_rec->wait_ctx,
                                         wait_rec->wait_queue,
                                         wait_rec->wait_open_serial, commit_no,
                                         true, seq);
      if (wait_event)
         wait_value = commit_no;
   }
   kh_own_note_show_size(h, width, height);
   const uint32_t out_format = format | (transfer ? KOSM_HOST_SHOW_PQ : 0);
   if (h->cfg.show_wait)
      h->cfg.show_wait(h->cfg.user, mapping_id, width, height, pitch,
                       out_format, seq, wait_event, wait_value);
   else
      h->cfg.show(h->cfg.user, mapping_id, width, height, pitch,
                  out_format, seq);
}

/* The mode list (1.8): the seq is odd while the list is written, so a guest
 * that reads meanwhile reads again. */
__attribute__((visibility("default"))) void
kosm_host_modes(struct kosm_host *h, const uint64_t *modes, uint32_t count)
{
   if (!h || !modes)
      return;
   if (count > KOSM_MODES_MOST)
      count = KOSM_MODES_MOST;
   kh_own_note_modes(h, modes, count);
   _Atomic uint32_t *seq = (_Atomic uint32_t *)&h->kb->modes_seq;
   uint32_t at = atomic_load_explicit(seq, memory_order_relaxed) | 1u;
   atomic_store_explicit(seq, at, memory_order_release);
   for (uint32_t i = 0; i < KOSM_MODES_MOST; i++)
      atomic_store_explicit((_Atomic uint64_t *)&h->kb->modes[i],
                            i < count ? modes[i] : 0, memory_order_relaxed);
   atomic_store_explicit((_Atomic uint32_t *)&h->kb->modes_count, count,
                         memory_order_relaxed);
   atomic_store_explicit(seq, at + 1, memory_order_release);
   kh_raise_irq(h);
}

/* K_DISPLAY, K_CURSOR, K_UNSHOW (1.8): the record's own words are checked
 * here; a record that fails is dropped, as none of them has an answer. */
static void
display(struct kosm_host *h, uint32_t op, const uint32_t *rec, uint32_t words)
{
   struct kosm_host_display_event ev = {0};
   uint8_t *glyph = NULL;

   if (!h->cfg.display)
      return;
   switch (op) {
   case KOSM_OP_K_DISPLAY: {
      const struct kosm_k_display *d = (const void *)rec;
      if (words != KOSM_WORDS(*d) || d->take > 1)
         return;
      ev.kind = KOSM_HOST_DISPLAY_TAKE;
      ev.flags = d->take;
      break;
   }
   case KOSM_OP_K_CURSOR: {
      const struct kosm_k_cursor *c = (const void *)rec;
      if (words != KOSM_WORDS(*c) ||
          (c->flags & ~(KOSM_CURSOR_SHOWN | KOSM_CURSOR_GLYPH)))
         return;
      ev.kind = KOSM_HOST_DISPLAY_CURSOR;
      ev.flags = c->flags;
      ev.x = c->x;
      ev.y = c->y;
      if (c->flags & KOSM_CURSOR_GLYPH) {
         const uint64_t gpa = kosm_u64_get(c->glyph);
         const uint8_t *from = NULL;
         size_t bytes = 0;
         if (c->width && c->height && c->width <= KOSM_CURSOR_MOST_SIDE &&
             c->height <= KOSM_CURSOR_MOST_SIDE && c->hot_x < c->width &&
             c->hot_y < c->height && !(gpa & (KOSM_HOST_PAGE - 1))) {
            bytes = (size_t)c->width * c->height * 4;
            from = h->cfg.map(h->cfg.user, 0, 0, KOSM_REGION_GUEST, gpa,
                              (bytes + KOSM_HOST_PAGE - 1) &
                                 ~(uint64_t)(KOSM_HOST_PAGE - 1));
         }
         /* The guest may write the memory meanwhile: a copy, never a pointer. */
         if (from)
            glyph = malloc(bytes);
         if (!glyph) {
            if (h->show_complaints++ < 8)
               kh_log(h, KOSM_HOST_LOG_WARN,
                      "K_CURSOR: a glyph of %ux%u at %#llx is not taken",
                      c->width, c->height, (unsigned long long)gpa);
            return;
         }
         memcpy(glyph, from, bytes);
         kh_dump(KOSM_DUMP_G, 0, 0, gpa, glyph, (uint32_t)bytes);
         ev.width = c->width;
         ev.height = c->height;
         ev.hot_x = c->hot_x;
         ev.hot_y = c->hot_y;
         ev.glyph = glyph;
      }
      break;
   }
   case KOSM_OP_K_UNSHOW: {
      const struct kosm_k_unshow *u = (const void *)rec;
      if (words != KOSM_WORDS(*u) || !u->mapping_id)
         return;
      ev.kind = KOSM_HOST_DISPLAY_UNSHOW;
      ev.mapping_id = u->mapping_id;
      break;
   }
   default:
      return;
   }
   h->cfg.display(h->cfg.user, &ev);
   free(glyph);
}

/* Drain the kernel ring. The kernel is trusted for its numbers, but its
 * ring is still checked: a broken record ends the drain, never the helper. */
static bool
kring_drain(struct kosm_host *h)
{
   uint64_t head = atomic_load_explicit((_Atomic uint64_t *)&h->kb->kring_head,
                                        memory_order_acquire);
   if (head == h->ktail)
      return false;
   if (head - h->ktail > h->kring_size) {
      kh_log(h, KOSM_HOST_LOG_ERROR, "kernel ring: head %llu tail %llu",
             (unsigned long long)head, (unsigned long long)h->ktail);
      h->ktail = head;
      goto out;
   }
   while (h->ktail < head) {
      uint32_t idx = (uint32_t)(h->ktail & (h->kring_size - 1));
      uint32_t hdr = *(volatile uint32_t *)(h->kring + idx);
      uint32_t op = kosm_hdr_op(hdr), words = kosm_hdr_words(hdr);
      uint32_t arg = kosm_hdr_arg(hdr);
      if (op == KOSM_OP_PAD && words == 0) {
         h->ktail += h->kring_size - idx;
         continue;
      }
      uint32_t len = words * 4;
      if (words == 0 || len > h->kring_size - idx || len > head - h->ktail) {
         kh_log(h, KOSM_HOST_LOG_ERROR, "kernel ring: bad record 0x%08x", hdr);
         h->ktail = head;
         break;
      }
      uint32_t rec[64] = {0};
      memcpy(rec, h->kring + idx, len < sizeof(rec) ? len : sizeof(rec));
      h->ktail += len;
      atomic_fetch_add(&h->st.kernel_records, 1);
      if (rec[0] != hdr)
         continue;
      switch (op) {
      case KOSM_OP_K_CTX_OPEN:
         if (words == KOSM_WORDS(struct kosm_k_ctx_open))
            ctx_open(h, (const void *)rec, arg);
         break;
      case KOSM_OP_K_CTX_CLOSE: {
         const struct kosm_k_ctx_close *cl = (const void *)rec;
         if (words == KOSM_WORDS(*cl) && arg < KOSM_MAX_CONTEXTS)
            ctx_close_record(h, arg, cl->open_serial);
         break;
      }
      case KOSM_OP_K_REGION_NEW:
         if (words == KOSM_WORDS(struct kosm_k_region_new) &&
             arg < KOSM_MAX_CONTEXTS && h->ctx[arg] &&
             !atomic_load(&h->ctx[arg]->refused))
            kh_region_new(h->ctx[arg], (const void *)rec);
         break;
      case KOSM_OP_K_REGION_FREE:
         if (words == KOSM_WORDS(struct kosm_k_region_free) &&
             arg < KOSM_MAX_CONTEXTS && h->ctx[arg])
            kh_region_free(h->ctx[arg], (const void *)rec);
         break;
      case KOSM_OP_K_SHOW:
         if (!(arg & KOSM_SHOW_WAIT_COMMIT)) {
            if (words == KOSM_WORDS(struct kosm_k_show))
               show(h, (const void *)rec, arg, NULL);
         } else if (words == KOSM_WORDS(struct kosm_k_show_wait)) {
            show(h, (const void *)rec, arg, (const void *)rec);
         }
         break;
      case KOSM_OP_K_DISPLAY:
      case KOSM_OP_K_CURSOR:
      case KOSM_OP_K_UNSHOW:
         if (arg == 0)
            display(h, op, rec, words);
         break;
      case KOSM_OP_K_SURFACE_NEW:
         if (words == KOSM_WORDS(struct kosm_k_surface_new) && arg == 0)
            kh_own_new(h, (const void *)rec);
         break;
      case KOSM_OP_K_SURFACE_FREE:
         if (words == KOSM_WORDS(struct kosm_k_surface_free) && arg == 0)
            kh_own_free(h, (const void *)rec);
         break;
      default:
         kh_log(h, KOSM_HOST_LOG_WARN, "kernel ring: op 0x%02x", op);
      }
      if (kh_dump_on())
         kh_dump(KOSM_DUMP_K, 0, 0, 0, rec, len < sizeof(rec) ? len : sizeof(rec));
   }
out:
   atomic_store_explicit((_Atomic uint64_t *)&h->kb->kring_tail, h->ktail,
                         memory_order_release);
   return true;
}

/* Decode one context up to the head read in this pass. */
static bool
ctx_decode(struct kosm_host *h, struct kh_ctx *c)
{
   /* Split-ICD contexts run all Vulkan decoding on their dedicated kvk-decode
    * thread; kosm-ring only finishes async region maps and wakes kvk-decode. */
   if (atomic_load_explicit(&c->is_vk_split, memory_order_acquire)) {
      if (c->maps) {
         bool progress = kh_maps_finish(c, true);
         if (progress)
            kh_vk_ctx_wake(c);
         return progress;
      }
      if (atomic_load(&c->refused))
         return false;
      /* While kvk-decode is awake (vk_sleeping == 0), it polls ring_head
       * directly without needing kosm-ring to spin or signal decode_cond. */
      if (!atomic_load_explicit((_Atomic uint32_t *)&c->hdr->vk_sleeping,
                                memory_order_acquire))
         return false;
      uint64_t head = atomic_load_explicit(
         (_Atomic uint64_t *)&c->hdr->ring_head, memory_order_acquire);
      uint64_t tail = atomic_load_explicit(
         (_Atomic uint64_t *)&c->hdr->ring_tail, memory_order_acquire);
      if (head != tail) {
         c->vk_woken_head = head;
         kh_vk_ctx_wake(c);
         return true;
      }
      return false;
   }
   /* A COMMIT can name a new region inside a stream, beyond the ring
    * decoder's view. Publish first and sample a fresh head next pass. */
   if (c->maps)
      return kh_maps_finish(c, true);
   if (atomic_load(&c->refused))
      return false;
   uint64_t head = c->head_seen;
   if (head == c->tail)
      return false;
   if (head < c->tail || head - c->tail > c->ring_size) {
      kh_refuse_text(c, KOSM_ERR_RING, c->tail, 0, "", "head behind the tail or a ring ahead");
      return false;
   }
   uint8_t *ring = c->block + c->ring_offset;
   uint32_t n = 0;
   uint32_t rec[256];
   c->pass_extra = 0;
   while (c->tail < head && n + c->pass_extra < PASS_RECORDS) {
      uint32_t idx = (uint32_t)(c->tail & (c->ring_size - 1));
      uint32_t hdr = *(volatile uint32_t *)(ring + idx);
      uint32_t op = kosm_hdr_op(hdr), words = kosm_hdr_words(hdr);
      if (op == KOSM_OP_PAD && words == 0) {
         if (kosm_hdr_arg(hdr)) {
            if (c->staged_head)
               kh_staged_flush(c);
            c->values_dirty = false;
            kh_refuse_text(c, KOSM_ERR_OP, c->tail, op, "", "PAD of length 0 with an arg");
            return true;
         }
         c->tail += c->ring_size - idx;
         continue;
      }
      uint32_t len = words * 4;
      if (words == 0 || len > c->ring_size - idx || len > head - c->tail) {
         if (c->staged_head)
            kh_staged_flush(c);
         c->values_dirty = false;
         kh_refuse_text(c, KOSM_ERR_RING, c->tail, op, "", "record length or header broken");
         return true;
      }
      memcpy(rec, ring + idx, len);
      if (rec[0] != hdr) {
         if (c->staged_head)
            kh_staged_flush(c);
         c->values_dirty = false;
         kh_refuse_text(c, KOSM_ERR_RING, c->tail, op, "", "record length or header broken");
         return true;
      }
      if (c->staged_head && op != KOSM_OP_COMMIT)
         kh_staged_flush(c);
      uint32_t err = KOSM_ERR_NONE;
      if (op == KOSM_OP_PAD) {
         for (uint32_t i = 1; i < words; i++)
            if (rec[i])
               err = KOSM_ERR_OP;
         if (kosm_hdr_arg(hdr))
            err = KOSM_ERR_OP;
      } else {
         /* Flush pending value IRQs before synchronous library creation so a
          * waiting guest thread is not stalled behind MSL/metallib compilation. */
         if (op == KOSM_OP_CREATE_LIBRARY && c->values_dirty) {
            c->values_dirty = false;
            kh_maybe_irq(c, KOSM_WAIT_VALUE);
         }
         err = kh_decode_ring(c, rec, words, c->tail);
         if (err == KOSM_ERR_REGION) {
            if (c->staged_head)
               kh_staged_flush(c);
            if (c->values_dirty) {
               c->values_dirty = false;
               kh_maybe_irq(c, KOSM_WAIT_VALUE);
            }
            /* a region the kernel announced after this pass's drain */
            kring_drain(h);
            /* that drain may have brought this context's close (or a
             * reopen of its index): then it is decoded no further */
            if (atomic_load(&c->refused))
               return true;
            if (c->maps)
               break; /* retry this record at the same tail after publication */
            err = kh_decode_ring(c, rec, words, c->tail);
         }
      }
      if (kh_dump_on())
         dump_ring_record(c, rec, words);
      if (!err && atomic_load_explicit(&c->refused, memory_order_acquire)) {
         if (c->staged_head)
            kh_staged_flush(c);
         c->values_dirty = false;
         return true;
      }
      if (err) {
         if (c->staged_head)
            kh_staged_flush(c);
         c->values_dirty = false;
         kh_refuse_rec(c, err, c->tail, rec, words);
         return true;
      }
      /* KOSM_OP_VK_INIT handed ring ownership to kvk-decode and published tail. */
      if (atomic_load_explicit(&c->is_vk_split, memory_order_acquire)) {
         atomic_fetch_add(&h->st.records, n + 1u);
         return true;
      }
      c->tail += len;
      n++;
   }
   if (c->staged_head)
      kh_staged_flush(c);
   atomic_fetch_add(&h->st.records, n);
   atomic_store_explicit((_Atomic uint64_t *)&c->hdr->ring_tail, c->tail,
                         memory_order_release);
   pthread_mutex_lock(&c->compl_lock);
   c->decoded_tail = c->tail;
   const bool moved = kh_update_consumed_locked(c);
   pthread_mutex_unlock(&c->compl_lock);
   uint32_t irq_bits = moved ? KOSM_WAIT_CONSUMED : 0;
   if (c->values_dirty) {
      c->values_dirty = false;
      irq_bits |= KOSM_WAIT_VALUE;
   }
   if (irq_bits)
      kh_maybe_irq(c, irq_bits);
   return true;
}

static bool
heads_new(struct kosm_host *h)
{
   bool any = false;
   for (uint32_t k = 0; k < h->nopen; k++) {
      struct kh_ctx *c = h->ctx[h->open[k]];
      if (c && atomic_load_explicit(&c->is_vk_split, memory_order_acquire)) {
         if (c->maps) {
            any |= atomic_load_explicit(&c->maps->done, memory_order_acquire);
            continue;
         }
         if (atomic_load(&c->refused))
            continue;
         if (!atomic_load_explicit((_Atomic uint32_t *)&c->hdr->vk_sleeping,
                                   memory_order_acquire))
            continue;
         uint64_t head = atomic_load_explicit(
            (_Atomic uint64_t *)&c->hdr->ring_head, memory_order_acquire);
         uint64_t tail = atomic_load_explicit(
            (_Atomic uint64_t *)&c->hdr->ring_tail, memory_order_acquire);
         c->head_seen = head;
         if (head != tail)
            any = true;
         continue;
      }
      if (c && c->maps) {
         /* Its unread records are not runnable yet. Recheck completion
          * before sleeping as well as waking on the mapper's kick. */
         any |= atomic_load_explicit(&c->maps->done, memory_order_acquire);
         continue;
      }
      if (!c || atomic_load(&c->refused))
         continue;
      uint64_t head = atomic_load_explicit(
         (_Atomic uint64_t *)&c->hdr->ring_head, memory_order_acquire);
      c->head_seen = head;
      if (head != c->tail)
         any = true;
   }
   uint64_t kh = atomic_load_explicit((_Atomic uint64_t *)&h->kb->kring_head,
                                      memory_order_acquire);
   return any || kh != h->ktail;
}

static void
device_figures(struct kosm_host *h, uint64_t now)
{
   if (now < h->next_mem_ns)
      return;
   h->next_mem_ns = now + 100000000ull;
   if (now >= h->next_gpu_ns) {
      h->next_gpu_ns = now + 1000000000ull;
      double percent = kh_gpu_percent(&h->gpu_history, (double)now / 1e9);
      uint16_t value = percent < 0 ? KOSM_GPU_BUSY_UNAVAILABLE : (uint16_t)lround(percent * 100);
      uint64_t sample = ((uint64_t)KOSM_GPU_BUSY_TAG << 32) |
                        ((uint64_t)++h->gpu_sample_seq << 16) | value;
      atomic_store_explicit((_Atomic uint64_t *)&h->dp->gpu_busy_sample,
                            sample, memory_order_release);
   }
   uint64_t a = kh_x_allocated(h->device);
   if (a == h->mem_last)
      return;
   h->mem_last = a;
   atomic_store_explicit((_Atomic uint64_t *)&h->dp->allocated_bytes, a,
                         memory_order_relaxed);
   for (uint32_t k = 0; k < h->nopen; k++)
      h->ctx[h->open[k]]->hdr->allocated_bytes = a;
}

static inline bool
kh_needs_reap(const struct kh_ctx *c)
{
   if (!atomic_load_explicit(&c->has_graves, memory_order_acquire))
      return false;
   if (c->reap_more)
      return true;
   if (atomic_load_explicit(&c->reap_seq, memory_order_acquire) != c->reap_seen)
      return true;
   return atomic_load_explicit(&c->is_vk_split, memory_order_acquire) &&
          atomic_load_explicit(&c->host->vk_unpin_seq, memory_order_acquire) != c->vk_unpin_seen;
}

static bool
any_needs_reap(const struct kosm_host *h, bool *has_any_graves)
{
   bool any = false;
   bool graves = false;
   const uint64_t unpin_seq = atomic_load_explicit(&h->vk_unpin_seq, memory_order_acquire);
   for (uint32_t k = 0; k < h->nopen; k++) {
      struct kh_ctx *c = h->ctx[h->open[k]];
      if (!c)
         continue;
      if (atomic_load_explicit(&c->has_graves, memory_order_acquire)) {
         graves = true;
         if (c->reap_more ||
             atomic_load_explicit(&c->reap_seq, memory_order_acquire) != c->reap_seen ||
             (atomic_load_explicit(&c->is_vk_split, memory_order_acquire) &&
              unpin_seq != c->vk_unpin_seen))
            any = true;
      }
   }
   if (has_any_graves)
      *has_any_graves = graves;
   return any;
}

static void
reap_open(struct kosm_host *h, void **pool, uint32_t max_graves, uint32_t max_regions)
{
   for (uint32_t k = 0; k < h->nopen; k++) {
      struct kh_ctx *c = h->ctx[h->open[k]];
      if (c && kh_needs_reap(c)) {
         if (!*pool)
            *pool = kh_x_pool_push();
         kh_reap_budget(c, max_graves, max_regions);
      }
   }
}

/* The ring thread's priority by kh_ring_qos() (w13/raise).
 *
 * The helper's process runs at priority 31 outside launchd, below QEMU's
 * vCPU threads (37 to 61): on a busy Mac the ring thread's short sleeps and
 * doorbell wakes came back milliseconds late, delaying every flip behind
 * them. A QoS class alone does not raise a process clamped to 31.
 *
 * 1 (default): raised timeshare priority (THREAD_PRECEDENCE_POLICY, 63,
 * above QEMU vCPUs and app threads, below system real-time threads), bounded
 * by sleep budget over RAISE_WINDOW_NS (200 ms): less than 10% asleep over a
 * full 200 ms window drops to the task's base priority (31) so a sustained
 * guest flood cannot starve host cores without thrashing during high-FPS
 * gameplay; 25% or more asleep restores priority 63.
 * 2: time-constraint RT policy (unbounded, for lane A/B comparison).
 * 0: untouched (keeps QOS_CLASS_USER_INITIATED).
 *
 * Only the ring thread itself changes its policy. */
#define RAISE_WINDOW_NS 200000000ull
#define RAISE_TOP       63

static int
thread_priority(int *current)
{
   thread_extended_info_data_t x = {0};
   mach_msg_type_number_t n = THREAD_EXTENDED_INFO_COUNT;
   thread_info(pthread_mach_thread_np(pthread_self()), THREAD_EXTENDED_INFO,
               (thread_info_t)&x, &n);
   if (current)
      *current = x.pth_curpri;
   return x.pth_priority;
}

static int
raise_set(int importance)
{
   const mach_port_t me = pthread_mach_thread_np(pthread_self());
   thread_extended_policy_data_t e = {.timeshare = 1};
   int r = thread_policy_set(me, THREAD_EXTENDED_POLICY, (thread_policy_t)&e,
                             THREAD_EXTENDED_POLICY_COUNT);
   thread_precedence_policy_data_t p = {.importance = importance};
   return r | thread_policy_set(me, THREAD_PRECEDENCE_POLICY, (thread_policy_t)&p,
                                THREAD_PRECEDENCE_POLICY_COUNT);
}

static int
raise_rt(void)
{
   const double per_ns = (double)timebase.denom / timebase.numer;
   thread_time_constraint_policy_data_t p = {
      .period = 0,
      .computation = (uint32_t)(1e6 * per_ns),
      .constraint = (uint32_t)(4e6 * per_ns),
      .preemptible = 1,
   };
   return thread_policy_set(pthread_mach_thread_np(pthread_self()),
                            THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&p,
                            THREAD_TIME_CONSTRAINT_POLICY_COUNT);
}

/* Learn the task's base priority at importance 0 (typically 31). */
static void
raise_learn(struct kh_raise *k)
{
   if (k->task_pri >= 0)
      return;
   raise_set(0);
   k->task_pri = thread_priority(NULL);
   k->touched = true;
}

static const char *const raise_names[] = {"as started", "raised", "lowered", "real time"};

static void
raise_apply(struct kosm_host *h, struct kh_raise *k, int state, uint64_t now,
            const char *why)
{
   int rc = 0;
   if (state != KH_RAISE_OFF || k->touched) {
      raise_learn(k);
      if (state == KH_RAISE_UP)
         rc = raise_set(RAISE_TOP - k->task_pri);
      else if (state == KH_RAISE_RT)
         rc = raise_rt();
      else if (state == KH_RAISE_DOWN)
         rc = raise_set(0);
      else
         rc = raise_set(k->started_pri - k->task_pri);
   }
   k->state = state;
   atomic_store_explicit(&k->published, state, memory_order_release);
   if (state == KH_RAISE_UP)
      k->raises++;
   else if (state == KH_RAISE_DOWN)
      k->lowers++;
   /* Log at each change of state, at most once a second. */
   k->changes++;
   if (now - k->logged_ns < 1000000000ull && k->logged_ns)
      return;
   int cur = 0, base = thread_priority(&cur);
   kh_log(h, KOSM_HOST_LOG_INFO,
          "ring thread: raise %d, %s%s, priority now %d (current %d, started %d, "
          "rc %d, %llu changes)",
          k->mode, raise_names[state], why, base, cur, k->started_pri, rc,
          (unsigned long long)k->changes);
   k->logged_ns = now;
}

static void
raise_init(struct kh_raise *k)
{
   memset(k, 0, sizeof(*k));
   k->task_pri = -1;
   k->mode = -1;
   k->started_pri = thread_priority(NULL);
}

static void
raise_follow(struct kosm_host *h, struct kh_raise *k, uint64_t now)
{
   const int mode = kh_ring_qos();
   if (mode != k->mode) {
      k->mode = mode;
      k->win_begin = now;
      k->win_slept = 0;
      raise_apply(h, k, mode == 1 ? KH_RAISE_UP : mode >= 2 ? KH_RAISE_RT : KH_RAISE_OFF,
                  now, "");
      return;
   }
   if (mode != 1 || now - k->win_begin < RAISE_WINDOW_NS)
      return;
   const uint64_t span = now - k->win_begin, slept = k->win_slept;
   k->win_begin = now;
   k->win_slept = 0;
   char why[64];
   if (k->state == KH_RAISE_UP && slept * 10 < span) {
      snprintf(why, sizeof(why), " (%.1f of %.1f ms asleep)", slept / 1e6, span / 1e6);
      raise_apply(h, k, KH_RAISE_DOWN, now, why);
   } else if (k->state == KH_RAISE_DOWN && slept * 4 >= span) {
      snprintf(why, sizeof(why), " (%.1f of %.1f ms asleep)", slept / 1e6, span / 1e6);
      raise_apply(h, k, KH_RAISE_UP, now, why);
   }
}

static void *
ring_main(void *arg)
{
   struct kosm_host *h = arg;
   h->ring_port = mach_thread_self();
   pthread_setname_np("kosm-ring");
   if (kh_ring_qos() == 0)
      kh_apply_thread_qos(h, "kosm-ring", QOS_CLASS_USER_INITIATED, NULL);
   struct kh_raise *rz = &h->raise;
   raise_init(rz);
   uint32_t spin_ns = (h->cfg.spin_us ? h->cfg.spin_us : 20) * 1000u;
   uint32_t nap_ns = (h->cfg.nap_us ? h->cfg.nap_us : 50) * 1000u;
   uint32_t naps_max = h->cfg.naps ? h->cfg.naps : (h->cfg.doorbell_fd >= 0 ? 0u : 2u);
   uint64_t idle_since = kh_now_ns();
   uint32_t naps = 0;
   bool woke_idle = false; /* a poll timeout: one pass, then back to sleep */
   int doorbell = h->cfg.doorbell_fd;

   while (!atomic_load(&h->stop)) {
      const uint64_t pass_begin = kh_now_ns();
      raise_follow(h, rz, pass_begin);
      atomic_store_explicit(
         &h->st.passes,
         atomic_load_explicit(&h->st.passes, memory_order_relaxed) + 1,
         memory_order_relaxed);
      bool work = false;
      void *pool = NULL;
      if (heads_new(h)) {
         pool = kh_x_pool_push();
         work = kring_drain(h);
         /* a copy: a close in a pass (kring_drain) changes the list */
         uint32_t open[KOSM_MAX_CONTEXTS], nopen = h->nopen;
         memcpy(open, h->open, nopen * sizeof(open[0]));
         for (uint32_t k = 0; k < nopen; k++) {
            struct kh_ctx *c = h->ctx[open[k]];
            if (!c)
               continue;
            work |= ctx_decode_one(h, c);
         }
      }
      if (work || woke_idle)
         reap_open(h, &pool, 16, 2);
      uint64_t now = kh_now_ns();
      /* A doorbell can wake an idle ring without publishing any work. Keep
       * the device-page sample current even if poll never times out. */
      if (now >= h->next_mem_ns) {
         if (!pool)
            pool = kh_x_pool_push();
         device_figures(h, now);
      }
      if (pool)
         kh_x_pool_drain(&pool);

      if (work) {
         idle_since = now;
         naps = 0;
         woke_idle = false;
         continue;
      }
      if (!woke_idle) {
         if (now - idle_since < spin_ns)
            continue;
         if (naps < naps_max) {
            naps++;
            struct timespec ts = {0, nap_ns};
            const uint64_t nap = kh_now_ns();
            nanosleep(&ts, NULL);
            const uint64_t end = kh_now_ns();
            rz->win_slept += end - nap;
            continue;
         }
      }
      /* Reap any graves whose commits completed during the idle spin/naps
       * before parking on poll(). Bound each pass so incoming flips/commits
       * are serviced at the top of the loop if a large burst is draining. */
      reap_open(h, &pool, 32, 4);
      if (pool)
         kh_x_pool_drain(&pool);

      /* sleep: say so, then look once more (no wake is lost) */
      atomic_store_explicit((_Atomic uint32_t *)&h->dp->helper_sleeping, 1,
                            memory_order_relaxed);
      atomic_thread_fence(memory_order_seq_cst);
      woke_idle = false;
      bool has_graves = false;
      if (!heads_new(h) && !any_needs_reap(h, &has_graves)) {
         struct pollfd p[2] = {{h->kick_pipe[0], POLLIN, 0},
                               {doorbell, POLLIN, 0}};
         atomic_fetch_add(&h->st.sleeps, 1);
         const uint64_t sleep = kh_now_ns();
         int r = poll(p, doorbell >= 0 ? 2 : 1, has_graves ? 5 : 50);
         const uint64_t end = kh_now_ns();
         rz->win_slept += end - sleep;
         char buf[64];
         if (r > 0 && doorbell >= 0 &&
             (p[1].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
            atomic_fetch_add(&h->st.doorbells, 1);
            ssize_t got = 0;
            while ((got = read(doorbell, buf, sizeof(buf))) > 0)
               ;
            /* A doorbell that hung up reads as ready forever and would keep
             * the thread from sleeping; the timeout and kick still wake it. */
            if ((p[1].revents & (POLLHUP | POLLERR | POLLNVAL)) || got == 0) {
               kh_log(h, KOSM_HOST_LOG_WARN,
                      "ring thread: the doorbell hung up (revents %#x): not polled any more",
                      p[1].revents);
               doorbell = -1;
            }
         }
         if (r > 0 && (p[0].revents & POLLIN))
            while (read(h->kick_pipe[0], buf, sizeof(buf)) > 0)
               ;
         /* the timeout is only for reaping and the memory figure */
         woke_idle = r == 0;
      }
      atomic_store_explicit((_Atomic uint32_t *)&h->dp->helper_sleeping, 0,
                            memory_order_relaxed);
      idle_since = kh_now_ns();
      naps = 0;
   }
   return NULL;
}

/* ------------------------------------------------------------------------
 * The interface (kosm_host.h)
 * ------------------------------------------------------------------------ */

__attribute__((visibility("default"))) uint32_t
kosm_host_abi(void)
{
   return KOSM_HOST_ABI;
}

__attribute__((visibility("default"))) struct kosm_host *
kosm_host_start(const struct kosm_host_config *config)
{
   /* A caller built before a field was added says so by struct_size. */
   if (!config || config->struct_size < KOSM_HOST_CONFIG_SIZE_2 ||
       config->abi != KOSM_HOST_ABI || !config->device_page ||
       !config->kernel_block || !config->map ||
       config->kernel_block_size < sizeof(struct kosm_kernel_block))
      return NULL;
   mach_timebase_info(&timebase);
   struct kosm_host *h = calloc(1, sizeof(*h));
   if (!h)
      return NULL;
   memcpy(&h->cfg, config,
          config->struct_size < sizeof(h->cfg) ? config->struct_size : sizeof(h->cfg));
   if (config->struct_size < offsetof(struct kosm_host_config, owned_scanout_flags) +
                             sizeof(h->cfg.owned_scanout_flags))
      h->cfg.owned_scanout_flags = 0;
   if (config->struct_size < offsetof(struct kosm_host_config, show_wait) +
                             sizeof(h->cfg.show_wait))
      h->cfg.show_wait = NULL;
   if (config->struct_size < offsetof(struct kosm_host_config, hostmem_bytes) +
                             sizeof(h->cfg.hostmem_bytes))
      h->cfg.hostmem_bytes = 0;
   h->dp = config->device_page;
   h->kb = config->kernel_block;
   pthread_mutex_init(&h->irq_lock, NULL);
   pthread_mutex_init(&h->ctx_lock, NULL);
   pthread_mutex_init(&h->clock_lock, NULL);

   /* the kernel ring as the kernel set it up at probe */
   uint32_t ko = h->kb->kring_offset, ks = h->kb->kring_size;
   if (ko < sizeof(struct kosm_kernel_block) || ks < 4096 || (ks & (ks - 1)) ||
       ko > config->kernel_block_size || ks > config->kernel_block_size - ko) {
      kh_log(h, KOSM_HOST_LOG_ERROR, "kernel block: ring %u+%u of %llu", ko, ks,
             (unsigned long long)config->kernel_block_size);
      free(h);
      return NULL;
   }
   h->kring = (uint8_t *)h->kb + ko;
   h->kring_size = ks;
   dump_open(h);
   h->ktail = atomic_load((_Atomic uint64_t *)&h->kb->kring_head);
   h->kb->kring_tail = h->ktail;
   /* A guest that set up again counts its shows from 1 again. */
   h->kb->shown_seq = 0;
   h->kb->show_refused = 0;
   /* And has no mode list from here yet. */
   h->kb->modes_seq = 0;
   h->kb->modes_count = 0;

   void *pool = kh_x_pool_push();
   h->device = mtl_device_create();
   if (!h->device) {
      kh_log(h, KOSM_HOST_LOG_ERROR, "no Metal 4 device");
      kh_x_pool_drain(&pool);
      free(h);
      return NULL;
   }
   h->pipelines = kosm_host_pipelines_create(h->device, config->archive_path);
   if (h->pipelines)
      kosm_host_pipelines_count(h->pipelines, (_Atomic uint64_t *)&h->dp->builds_done);
   if (!h->pipelines) {
      kh_log(h, KOSM_HOST_LOG_ERROR, "no pipeline module");
      mtl_release(h->device);
      kh_x_pool_drain(&pool);
      free(h);
      return NULL;
   }
   if (pipe(h->kick_pipe) == 0) {
      fcntl(h->kick_pipe[0], F_SETFL, O_NONBLOCK);
      fcntl(h->kick_pipe[1], F_SETFL, O_NONBLOCK);
   } else {
      h->kick_pipe[0] = h->kick_pipe[1] = -1;
   }
   if (config->doorbell_fd >= 0)
      fcntl(config->doorbell_fd, F_SETFL,
            fcntl(config->doorbell_fd, F_GETFL) | O_NONBLOCK);

   /* the device page: caps, clock, then version and magic last */
   struct kosm_device_page *dp = h->dp;
   memset(dp, 0, sizeof(*dp));
   kh_x_fill_caps(h->device, &dp->caps);
   dp->caps.features |= KOSM_FEATURE_IRQ_ARMED;
   if (kosm_host_logic_supported())
      dp->caps.features |= KOSM_FEATURE_LOGIC_OP;
   const bool has_show = h->cfg.show || h->cfg.show_wait;
   if (has_show)
      dp->caps.features |= KOSM_FEATURE_DISPLAY;
   if (has_show && h->cfg.display)
      dp->caps.features |= KOSM_FEATURE_DISPLAY_ALL;
   /* RT v2: its caps before magic, on lines of their own */
   struct kosm_rt_caps *rt = (struct kosm_rt_caps *)((uint8_t *)dp + KOSM_RT_CAPS_OFFSET);
   kh_x_as2_start(h);
   *rt = h->rt;
   if (h->rt.bytes)
      dp->caps.features2 |= KOSM_FEATURE2_RT_V2;
   dp->caps.features2 |= KOSM_FEATURE2_PIPELINE_READY | KOSM_FEATURE2_PIPELINE_LATER |
                         KOSM_FEATURE2_PROGRESS;
   if (h->cfg.show_wait)
      dp->caps.features |= KOSM_FEATURE_SHOW_WAIT;
   if (h->cfg.hostmem_bytes > 0) {
      dp->caps.features |= KOSM_FEATURE_HOSTMEM_BAR;
      dp->hostmem_bytes = h->cfg.hostmem_bytes;
   }
   dp->caps.features |= KOSM_FEATURE_QUEUE_WAIT_CTX;
   /* Surfaces of the helper's own keeping, where the kernel's block has the
    * line their frees are answered in. */
   if (kh_own_init(h, config->kernel_block_size)) {
      dp->caps.features |= KOSM_FEATURE_SURFACES;
      if (has_show && !h->cfg.retain_surface &&
          (h->cfg.owned_scanout_flags & KOSM_HOST_OWNED_SCANOUT_LINEAR_FP16)) {
         h->own_fp16_align = kh_x_owned_align(h->device, KH_SHOW_FP16, dp->caps.linear_align_log2[KH_SHOW_FP16]);
         if (h->own_fp16_align)
            dp->caps.features |= KOSM_FEATURE_SURFACE_FP16;
         if (h->own_fp16_align &&
             (h->cfg.owned_scanout_flags &
              (KOSM_HOST_OWNED_SCANOUT_HDR10 | KOSM_HOST_OWNED_SCANOUT_HDR10_V2)) &&
             kh_x_owned_align(h->device, KH_SHOW_RGB10, dp->caps.linear_align_log2[KH_SHOW_RGB10]) &&
             kh_x_owned_align(h->device, KH_SHOW_BGR10, dp->caps.linear_align_log2[KH_SHOW_BGR10])) {
            dp->caps.features |= KOSM_FEATURE_SURFACE_HDR10_V2;
            if (h->cfg.owned_scanout_flags & KOSM_HOST_OWNED_SCANOUT_HDR10)
               dp->caps.features |= KOSM_FEATURE_SURFACE_HDR10;
         }
      }
   }
   if (kh_vk_host_init(h))
      dp->caps.features |= KOSM_FEATURE_VK_SPLIT;
   dp->caps.features |= KOSM_FEATURE_VDEC_IOSURFACE;
   kh_x_clock(h->device, dp, config->counter_offset);
   dp->allocated_bytes = h->mem_last = kh_x_allocated(h->device);
   dp->helper_epoch = config->helper_epoch;
   dp->version = KOSM_VERSION;
   dp->helper_state = KOSM_HELPER_READY;
   atomic_store_explicit((_Atomic uint32_t *)&dp->magic, KOSM_MAGIC,
                         memory_order_release);
   kh_x_pool_drain(&pool);

   bool unknown_bg_qos = false;
   (void)bg_qos_parse(NULL, &unknown_bg_qos);
   if (unknown_bg_qos)
      kh_log(h, KOSM_HOST_LOG_WARN,
             "unknown GUESTHOUSE_KOSM_BG_QOS=\"%s\", falling back to utility",
             getenv("GUESTHOUSE_KOSM_BG_QOS"));

   pthread_mutex_init(&h->gpu_history.lock, NULL);
   pthread_mutex_init(&h->pipe_boost.lock, NULL);
   closer_start(h);
   kh_mapper_start(h);
   kh_pipe_async_start(h);
   pthread_attr_t ring_attr;
   pthread_attr_init(&ring_attr);
   if (kh_ring_qos() == 0)
      pthread_attr_set_qos_class_np(&ring_attr, QOS_CLASS_USER_INITIATED, 0);
   int ring_rc = pthread_create(&h->ring_thread, &ring_attr, ring_main, h);
   pthread_attr_destroy(&ring_attr);
   if (ring_rc != 0) {
      kh_pipe_async_stop(h);
      kh_mapper_stop(h);
      closer_stop(h);
      pthread_mutex_destroy(&h->pipe_boost.lock);
      pthread_mutex_destroy(&h->gpu_history.lock);
      pthread_mutex_destroy(&h->clock_lock);
      kh_log(h, KOSM_HOST_LOG_ERROR, "no ring thread");
      kh_vk_host_fini(h);
      kosm_host_pipelines_destroy(h->pipelines);
      if (h->as2_empty)
         mtl_release(h->as2_empty);
      mtl_release(h->device);
      free(h);
      return NULL;
   }
   kh_log(h, KOSM_HOST_LOG_INFO, "started: %s, protocol %u.%u",
          dp->caps.name, KOSM_VERSION_MAJOR, KOSM_VERSION_MINOR);
   return h;
}

__attribute__((visibility("default"))) void
kosm_host_set_clock(struct kosm_host *h, int64_t counter_offset)
{
   if (!h || !h->device || !h->dp)
      return;
   pthread_mutex_lock(&h->clock_lock);
   h->cfg.counter_offset = counter_offset;
   kh_x_clock(h->device, h->dp, counter_offset);
   pthread_mutex_unlock(&h->clock_lock);
}

__attribute__((visibility("default"))) void
kosm_host_kick(struct kosm_host *h)
{
   if (h && h->kick_pipe[1] >= 0) {
      char b = 1;
      (void)!write(h->kick_pipe[1], &b, 1);
   }
}

__attribute__((visibility("default"))) void
kosm_host_stop(struct kosm_host *h)
{
   if (!h)
      return;
   atomic_store(&h->stop, true);
   kosm_host_kick(h);
   kosm_host_pipelines_stopping(h->pipelines); /* contexts may take seconds to close */
   pthread_join(h->ring_thread, NULL);
   kh_pipe_async_stop(h);
   kh_mapper_stop(h);
   /* all at once, so that they wait side by side and one limit holds for all */
   struct kh_ctx *open[KOSM_MAX_CONTEXTS];
   uint32_t n = 0;
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++)
      if (h->ctx[i]) {
         open[n] = h->ctx[i];
         ctx_detach(h, open[n++]);
      }
   for (uint32_t i = 0; i < n; i++)
      ctx_let_go(h, open[i]);
   closer_stop(h);
   h->dp->helper_state = KOSM_HELPER_GONE;
   kh_own_stop(h);
   kh_vk_host_fini(h);
   kosm_host_pipelines_destroy(h->pipelines);
   if (h->as2_empty)
      mtl_release(h->as2_empty); /* a context whose work goes on has its own reference */
   mtl_release(h->device);
   if (h->ring_port)
      mach_port_deallocate(mach_task_self(), h->ring_port);
   if (h->kick_pipe[0] >= 0) {
      close(h->kick_pipe[0]);
      close(h->kick_pipe[1]);
   }
   kh_log(h, KOSM_HOST_LOG_INFO, "stopped: irqs=%llu coalesced=%llu",
          (unsigned long long)atomic_load_explicit(&h->st.irqs, memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.irqs_coalesced,
                                                   memory_order_relaxed));
   const uint64_t cc = atomic_load_explicit(&h->st.coalesce_commits, memory_order_relaxed);
   const uint64_t cs = atomic_load_explicit(&h->st.coalesce_submits, memory_order_relaxed);
   kh_log(h, KOSM_HOST_LOG_INFO,
          "commit_coalesce: commits=%llu submits=%llu avg=%.2f max_batch=%llu max_cmds=%llu "
          "adaptive(idle=%llu batches=%llu max=%llu) "
          "flushes(empty=%llu max_c=%llu max_cb=%llu max_rec=%llu event=%llu sparse=%llu "
          "show=%llu ahead=%llu prefix=%llu compile=%llu err=%llu dis=%llu idle=%llu part=%llu as_turn=%llu) parts=%llu",
          (unsigned long long)cc, (unsigned long long)cs,
          cs ? (double)cc / (double)cs : 0.0,
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_max_batch, memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_max_cmds, memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.adaptive_flush_idle, memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.adaptive_coalesced_batches, memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.adaptive_max_batch, memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_EMPTY], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_MAX_COMMITS], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_MAX_CMDS], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_MAX_RECORDS], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_EVENT_OP], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_SPARSE], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_SHOW_WAIT], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_AHEAD], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_PREFIX], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_COMPILE_WAIT], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_ERROR], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_DISABLED], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_ADAPTIVE_IDLE], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_PART], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.coalesce_flush[KH_FLUSH_AS_TURN], memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.parts, memory_order_relaxed));
   kh_log(h, KOSM_HOST_LOG_INFO,
          "rp_merge: enabled=%d rp_total=%llu rp_merged=%llu",
          kh_rp_merge_enabled() ? 1 : 0,
          (unsigned long long)atomic_load_explicit(&h->st.rp_total, memory_order_relaxed),
          (unsigned long long)atomic_load_explicit(&h->st.rp_merged, memory_order_relaxed));
   uint32_t ic_arg = 0, ic_render = 0, ic_compute = 0, ic_cb = 0;
   kh_imp_class_counts(&ic_arg, &ic_render, &ic_compute, &ic_cb);
   kh_log(h, KOSM_HOST_LOG_INFO,
          "imp_cache: enabled=%d classes(arg=%u render=%u compute=%u cb=%u)",
          kh_imp_cache_enabled() ? 1 : 0, ic_arg, ic_render, ic_compute, ic_cb);
   pthread_mutex_destroy(&h->pipe_boost.lock);
   pthread_mutex_destroy(&h->gpu_history.lock);
   pthread_mutex_destroy(&h->clock_lock);
   pthread_mutex_destroy(&h->ctx_lock);
   free(h);
}

__attribute__((visibility("default"))) double
kosm_host_gpu_busy_percent(struct kosm_host *h)
{
   return h ? kh_gpu_percent(&h->gpu_history, (double)kh_now_ns() / 1e9) : -1;
}

__attribute__((visibility("default"))) void
kosm_host_refine_stats(struct kosm_host *h, struct kosm_host_refine_stats *out)
{
   memset(out, 0, sizeof(*out));
   if (!h)
      return;
   out->adaptive_flush_idle =
      atomic_load_explicit(&h->st.adaptive_flush_idle, memory_order_relaxed);
   out->adaptive_coalesced_batches =
      atomic_load_explicit(&h->st.adaptive_coalesced_batches, memory_order_relaxed);
   out->adaptive_max_batch =
      atomic_load_explicit(&h->st.adaptive_max_batch, memory_order_relaxed);
   out->rp_total = atomic_load_explicit(&h->st.rp_total, memory_order_relaxed);
   out->rp_merged = atomic_load_explicit(&h->st.rp_merged, memory_order_relaxed);
}

__attribute__((visibility("default"))) void
kosm_host_stats(struct kosm_host *h, struct kosm_host_stats *out)
{
   memset(out, 0, sizeof(*out));
   if (!h)
      return;
   out->passes = h->st.passes;
   out->sleeps = h->st.sleeps;
   out->doorbells = h->st.doorbells;
   out->records = h->st.records;
   out->kernel_records = h->st.kernel_records;
   out->stream_records = h->st.stream_records;
   out->commits = h->st.commits;
   out->completed = h->st.completed;
   out->irqs = h->st.irqs;
   out->refused = h->st.refused;
   out->refusals = h->st.refusals;
   out->ring_cpu_ns = thread_cpu_ns(h->ring_port);
   /* any thread: under ctx_lock a context in the table is not freed (the
    * ring thread takes it out under the lock before anyone frees it); one
    * that is closing counts no more, its threads' CPU once they end */
   pthread_mutex_lock(&h->ctx_lock);
   uint64_t enc = h->encode_cpu_retired;
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++) {
      struct kh_ctx *c = h->ctx[i];
      if (!c)
         continue;
      out->contexts++;
      for (uint32_t q = 0; q < c->queues; q++)
         enc += thread_cpu_ns(c->q[q].thread_port);
   }
   /* between a context's detach and the end of its threads their CPU is
    * in neither sum: report no less than before, so a reader's difference
    * never goes back (the threads' CPU comes back in once they end) */
   if (enc < h->encode_cpu_reported)
      enc = h->encode_cpu_reported;
   h->encode_cpu_reported = enc;
   pthread_mutex_unlock(&h->ctx_lock);
   out->encode_cpu_ns = enc;
}
