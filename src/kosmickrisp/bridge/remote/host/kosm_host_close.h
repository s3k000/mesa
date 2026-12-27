/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */
#pragma once

/* ------------------------------------------------------------------------
 * Close. At K_CTX_CLOSE the ring thread refuses the context and takes it out
 * of its tables (ctx_detach); one closer thread waits for its commits, joins
 * its encode threads, releases its objects and writes closed last
 * (ctx_finish), so a long close does not delay a flip on another context.
 * GUESTHOUSE_KOSM_CLOSE_INLINE=1: the ring thread runs ctx_finish itself.
 * ------------------------------------------------------------------------ */

/* A close waits this long after its last completion (ctx_close_due). */
#define CLOSE_LIMIT_NS 2000000000ull
/* While the host stops, a close waits no longer than this in all, however
 * steadily its commits complete. Guesthouse kills the process some 6 s after
 * it asked for the stop: 4 s give work that runs twice the time of a queue
 * that stands still and leave 2 s for the rest of kosm_host_stop. A host that
 * goes on has no such limit: the guest waits for "closed" before it uses the
 * memory again, and other closes do not wait for this one. */
#define CLOSE_STOP_LIMIT_NS 4000000000ull
/* Hard bound on waiting for stuck async compiles or callbacks so one context
 * never blocks closer_main() indefinitely for other closing contexts. */
#define CLOSE_STUCK_LIMIT_NS 5000000000ull

static uint64_t
ctx_outstanding(struct kh_ctx *c)
{
   uint64_t n = 0;
   for (uint32_t i = 0; i < c->queues; i++) {
      uint64_t done = atomic_load_explicit((_Atomic uint64_t *)&c->q[i].done_upto,
                                           memory_order_acquire);
      if (done < c->q[i].handed)
         n += c->q[i].handed - done;
   }
   return n;
}

/* Ring thread: nothing decodes it any more, nothing finds it by index. */
static void
ctx_detach(struct kosm_host *h, struct kh_ctx *c)
{
   atomic_store(&c->refused, true);
   pthread_mutex_lock(&c->compl_lock);
   for (uint32_t i = 0; i < c->queues; i++)
      if (c->q[i].done_waiting)
         pthread_cond_signal(&c->q[i].done_cond);
   pthread_mutex_unlock(&c->compl_lock);
   kh_as_turn_wake(c);
   kh_ctx_compile_wake(c);
   for (uint32_t i = 0; i < c->queues; i++) {
      struct kh_queue *q = &c->q[i];
      pthread_mutex_lock(&q->lock);
      if (q->thread_started)
         pthread_cond_signal(&q->cond);
      pthread_mutex_unlock(&q->lock);
   }
   pthread_mutex_lock(&h->ctx_lock);
   h->ctx[c->index] = NULL;
   pthread_mutex_unlock(&h->ctx_lock);
   for (uint32_t k = 0; k < h->nopen; k++)
      if (h->open[k] == c->index) {
         h->open[k] = h->open[--h->nopen];
         break;
      }
   c->close_begin = kh_now_ns();
   c->close_left = ctx_outstanding(c);
   c->close_parts = atomic_load_explicit(&c->parts_done, memory_order_relaxed);
   c->close_deadline = c->close_begin + CLOSE_LIMIT_NS;
}

/* Whether a closing context's wait for its commits is over: all done, or
 * CLOSE_LIMIT_NS without a completion, of a commit or of a part of one. The
 * limit counts from the last completion seen, not from the close, so work
 * that runs finishes clean (its regions go back to the guest only once the
 * GPU let go of them) and only a queue that stands still ends at the limit.
 * A host that stops waits CLOSE_STOP_LIMIT_NS from the close at most, and at
 * either limit it leaves the work all it uses (close_keep): one command buffer
 * that runs for long looks like a queue that stands still. */
static bool
ctx_close_due(struct kh_ctx *c, uint64_t now)
{
   /* Detach sets refused, so the mapper skips queued jobs. The last job's
    * release covers every earlier one, even across a reopen of this index.
    * A GPU timeout must never release guest pages under a running map. */
   if (c->maps_tail && !atomic_load_explicit(&c->maps_tail->done, memory_order_acquire))
      return false;
   if (atomic_load_explicit(&c->pending_compiles, memory_order_acquire) &&
       now - c->close_begin < CLOSE_STUCK_LIMIT_NS)
      return false;
   const uint64_t left = ctx_outstanding(c);
   if (!left)
      return true;
   const uint64_t parts = atomic_load_explicit(&c->parts_done, memory_order_relaxed);
   if (left < c->close_left || parts != c->close_parts) {
      c->close_left = left;
      c->close_parts = parts;
      c->close_deadline = now + CLOSE_LIMIT_NS;
   }
   /* kosm_host_vk.c's work runs in a library that the stop unloads: it keeps
    * nothing and has no limit in all */
   const bool stop = atomic_load(&c->host->stop) && !c->vk;
   if (now < c->close_deadline && !(stop && now - c->close_begin >= CLOSE_STOP_LIMIT_NS))
      return false;
   c->close_keep = stop;
   return true;
}

/* Exclude writers before reusing a kernel slot or releasing its block. */
static void
ctx_mark_gone(struct kh_ctx *c)
{
   pthread_mutex_lock(&c->compl_lock);
   atomic_store(&c->gone, true);
   pthread_mutex_unlock(&c->compl_lock);
}

/* A stopping host cannot wait for the GPU's work any longer, nor end it. All
 * that this work may use stays as it is, for good: buffers and textures, the
 * guest's memory under them (its pages belong to Metal's buffers too, also
 * after the caller unmapped them), pipelines, residency set, queue, the
 * commands of multi draws. Only what would call back into the host is taken
 * off. */
static void
ctx_keep_all(struct kosm_host *h, struct kh_ctx *c)
{
   for (uint32_t p = 0; p < KH_PAGES; p++)
      for (uint32_t i = 0; c->pages[p] && i < (1u << KH_PAGE_BITS); i++) {
         struct kh_obj *o = atomic_load(&c->pages[p][i]);
         if (o && o->listener_ctx) {
            kh_x_unlisten(o->listener_ctx);
            o->listener_ctx = NULL;
         }
         if (o && o->tell) /* a grave's was cut at its DESTROY */
            kh_tell_cut(o->tell);
      }
   for (struct kh_grave *g = c->graves; g; g = g->next)
      if (g->obj && g->obj->listener_ctx) {
         kh_x_unlisten(g->obj->listener_ctx);
         g->obj->listener_ctx = NULL;
      }
   pthread_mutex_lock(&h->ctx_lock);
   if (h->closing[c->index] == c)
      h->closing[c->index] = NULL;
   pthread_mutex_unlock(&h->ctx_lock);
   kh_log(h, KOSM_HOST_LOG_WARN,
          "ctx %u (pid %u): the host stops with %llu commits still running %.1f s after "
          "its close; all of its memory is kept for their completions",
          c->index, c->pid, (unsigned long long)ctx_outstanding(c),
          (kh_now_ns() - c->close_begin) / 1e9);
}

/* The rest of a close, once its commits are done or their time is up (the
 * closer thread, or the ring thread with the switch). The context is no
 * longer in any table: only Metal's completions still reach it. */
static void
ctx_finish(struct kosm_host *h, struct kh_ctx *c)
{
   void *pool = kh_x_pool_push();
   const bool keep = c->close_keep;
   if (c->maps)
      kh_maps_finish(c, false);
   for (uint32_t i = 0; i < c->queues; i++) {
      struct kh_queue *q = &c->q[i];
      pthread_mutex_lock(&q->lock);
      q->stop = true;
      pthread_cond_signal(&q->cond);
      pthread_mutex_unlock(&q->lock);
   }
   kh_as_turn_wake(c);
   for (uint32_t i = 0; i < c->queues; i++) {
      struct kh_queue *q = &c->q[i];
      if (q->thread_started)
         pthread_join(q->thread, NULL);
      while (q->head) {
         struct kh_work *w = q->head;
         q->head = w->next;
         if (w->op == KOSM_OP_QUEUE_WAIT_CTX && w->wait_event)
            mtl_release(w->wait_event);
         free(w);
      }
      if (!keep && q->multi) {
         /* at the limit it stays for the commits still out */
         pthread_mutex_lock(&c->compl_lock);
         q->multi_late = q->done_upto < q->handed;
         const bool late = q->multi_late;
         pthread_mutex_unlock(&c->compl_lock);
         if (!late)
            kh_multi_release(q, q->mtl_queue);
      }
      for (uint32_t a = 0; !keep && a < q->alloc_count; a++)
         mtl_release(q->alloc[a].mtl);
      for (uint32_t b = 0; !keep && b < KH_COALESCE_MAX_CMDS; b++)
         if (q->cmdbuf[b])
            mtl_release(q->cmdbuf[b]);
      if (!keep && q->mtl_queue) {
         struct kh_as2_ctx *as2 = atomic_load(&c->as2);
         if (as2)
            kh_x_as2_detach(as2, q);
         mtl_command_queue_remove_residency_set(q->mtl_queue, c->residency);
         mtl_release(q->mtl_queue);
      }
      if (q->show_event) {
         uint64_t target = q->handed;
         uint64_t wait_max = atomic_load_explicit(&q->show_wait_max,
                                                  memory_order_acquire);
         if (wait_max > target)
            target = wait_max;
         if (target > 0)
            kh_x_signal_event_cpu(q->show_event, target);
         if (!keep)
            mtl_release(q->show_event);
         q->show_event = NULL;
      }
   }
   /* Even on timeout a callback that published a completion can still be
    * using the host outside compl_lock. Later callbacks only touch c. */
   ctx_mark_gone(c);
   const uint64_t wait_deadline = kh_now_ns() + CLOSE_STUCK_LIMIT_NS;
   while (atomic_load_explicit(&c->callbacks, memory_order_acquire)) {
      if (kh_now_ns() >= wait_deadline) {
         kh_log(h, KOSM_HOST_LOG_WARN,
                "ctx %u (pid %u): %u callbacks still running %.1f s after close; "
                "proceeding without waiting",
                c->index, c->pid,
                atomic_load_explicit(&c->callbacks, memory_order_acquire),
                (kh_now_ns() - c->close_begin) / 1e9);
         break;
      }
      struct timespec ts = {0, 10000};
      nanosleep(&ts, NULL);
   }
   while (atomic_load_explicit(&c->pending_compiles, memory_order_acquire)) {
      if (kh_now_ns() >= wait_deadline) {
         kh_log(h, KOSM_HOST_LOG_WARN,
                "ctx %u (pid %u): %u async compiles still running %.1f s after close; "
                "proceeding without waiting",
                c->index, c->pid,
                atomic_load_explicit(&c->pending_compiles, memory_order_acquire),
                (kh_now_ns() - c->close_begin) / 1e9);
         break;
      }
      struct timespec ts = {0, 10000};
      nanosleep(&ts, NULL);
   }
   /* The commits before the callbacks: a completion that comes only now
    * enters callbacks before it counts its commit, so with every commit
    * counted, no callback left means that none still looks at c. */
   if (keep) {
      ctx_keep_all(h, c);
      kh_x_pool_drain(&pool);
      return;
   }
   const bool commits_done = ctx_outstanding(c) == 0;
   const bool cbs_done = atomic_load_explicit(&c->callbacks, memory_order_acquire) == 0;
   const bool compiles_done = atomic_load_explicit(&c->pending_compiles, memory_order_acquire) == 0;
   const bool done = commits_done && cbs_done && compiles_done;
   kh_ctx_release_all(c);
   mtl_release(c->residency);
   if (c->no_table) {
      mtl_release(c->no_table);
      mtl_release(c->nothing);
   }
   if (compiles_done) {
      pthread_cond_destroy(&c->compile_cond);
      pthread_mutex_destroy(&c->compile_lock);
   }
   pthread_rwlock_destroy(&c->buf_lock);
   pthread_cond_destroy(&c->as_cond); /* the encode threads are joined */
   pthread_mutex_destroy(&c->as_lock);
   free(c->regions);
   c->regions = NULL;
   if (c->block_pieces)
      kh_pieces_unmap(c->block, c->block_size);
   else if (h->cfg.unmap)
      h->cfg.unmap(h->cfg.user, c->index, 0, c->block, c->block_size);
   /* A reopen can give the same kernel lines to a later generation while
    * we wait. Only their owner may answer or clear the pending close. */
   pthread_mutex_lock(&h->ctx_lock);
   const bool answer = h->closing[c->index] == c && !atomic_load(&h->stop);
   if (h->closing[c->index] == c)
      h->closing[c->index] = NULL;
   if (answer) {
      /* Every grave is gone. Answer the last region free before closed. */
      if (c->announced_free_seq > c->pending_free_seq)
         atomic_store_explicit((_Atomic uint64_t *)&c->kctx->free_done,
                               c->announced_free_seq, memory_order_release);
      atomic_store_explicit((_Atomic uint32_t *)&c->kctx->closed,
                            c->open_serial, memory_order_release);
   }
   pthread_mutex_unlock(&h->ctx_lock);
   if (answer)
      kh_maybe_irq(c, KOSM_WAIT_CLOSE);
   if (atomic_load_explicit(&c->is_vk_split, memory_order_relaxed)) {
      kh_log(h, KOSM_HOST_LOG_INFO,
             "ctx %u closed (pid %u; commits: %llu; "
             "buffers of its own made: %u, %llu bytes; "
             "of them over ranges: %u, %llu bytes; ranges: %u, %llu bytes)",
             c->index, c->pid,
             (unsigned long long)atomic_load_explicit(&c->commits_made, memory_order_relaxed),
             c->buffers_made,
             (unsigned long long)c->buffer_bytes_made, c->range_buffers_made,
             (unsigned long long)c->range_buffer_bytes_made, c->ranges_made,
             (unsigned long long)c->range_bytes_made);
   } else {
      kh_log(h, KOSM_HOST_LOG_INFO,
             "ctx %u closed (pid %u; commits: %llu, render passes: %llu, encode (incl. waits): %llu us; "
             "buffers of its own made: %u, %llu bytes; "
             "of them over ranges: %u, %llu bytes; ranges: %u, %llu bytes)",
             c->index, c->pid,
             (unsigned long long)atomic_load_explicit(&c->commits_made, memory_order_relaxed),
             (unsigned long long)atomic_load_explicit(&c->render_passes_made, memory_order_relaxed),
             (unsigned long long)(atomic_load_explicit(&c->encode_ns_total, memory_order_relaxed) / 1000u),
             c->buffers_made,
             (unsigned long long)c->buffer_bytes_made, c->range_buffers_made,
             (unsigned long long)c->range_buffer_bytes_made, c->ranges_made,
             (unsigned long long)c->range_bytes_made);
   }
   if (done)
      free(c);
   else
      kh_log(h, KOSM_HOST_LOG_WARN,
             "ctx %u (pid %u): commits still running %.1f s after its close; "
             "its %zu bytes are kept for their completions",
             c->index, c->pid, (kh_now_ns() - c->close_begin) / 1e9, sizeof(*c));
   kh_x_pool_drain(&pool);
}

/* The closer thread: the contexts handed to it wait side by side (a close
 * whose commits run long holds no other), each finished when its commits
 * are done or its time is up. Its limit: ctx_finish joins a context's
 * encode threads one context at a time, so an encode thread that does not
 * end holds every later close. The waits an encode thread can sit in end
 * on refused (the gate, the back pressure, a pipeline build:
 * kosm_host_pipeline_get_unless, the drain of guest event waits before a
 * prefix, the wait for the parts of its commit) except kh_x_submit_prefix's
 * wait for its own prefix, which no guest wait precedes any more and which
 * therefore ends with the GPU's work or with Metal's own timeout for a GPU
 * that hangs. */
static void *
closer_main(void *arg)
{
   struct kosm_host *h = arg;
   pthread_setname_np("kosm-close");
   kh_apply_thread_qos(h, "kosm-close", kh_bg_qos(NULL), NULL);
   struct kh_ctx *list = NULL, **end = &list;
   for (;;) {
      pthread_mutex_lock(&h->closer.lock);
      while (!h->closer.head && !list && !h->closer.stop)
         pthread_cond_wait(&h->closer.cond, &h->closer.lock);
      if (h->closer.head) {
         *end = h->closer.head;
         end = h->closer.tail;
         h->closer.head = NULL;
         h->closer.tail = &h->closer.head;
      }
      const bool stop = h->closer.stop;
      pthread_mutex_unlock(&h->closer.lock);
      if (!list) {
         if (stop)
            break;
         continue;
      }
      const uint64_t now = kh_now_ns();
      for (struct kh_ctx **p = &list; *p;) {
         struct kh_ctx *c = *p;
         if (!ctx_close_due(c, now)) {
            p = &c->close_next;
            continue;
         }
         *p = c->close_next;
         if (end == &c->close_next)
            end = p;
         ctx_finish(h, c);
      }
      if (list) {
         struct timespec ts = {0, 100000};
         nanosleep(&ts, NULL);
      }
   }
   return NULL;
}

static void
closer_start(struct kosm_host *h)
{
   pthread_mutex_init(&h->closer.lock, NULL);
   pthread_cond_init(&h->closer.cond, NULL);
   h->closer.tail = &h->closer.head;
   pthread_attr_t attr;
   pthread_attr_init(&attr);
   const qos_class_t qos = kh_bg_qos(NULL);
   if (qos != QOS_CLASS_UNSPECIFIED)
      pthread_attr_set_qos_class_np(&attr, qos, 0);
   h->closer.started = pthread_create(&h->closer.thread, &attr, closer_main, h) == 0;
   pthread_attr_destroy(&attr);
}

static void
closer_stop(struct kosm_host *h)
{
   if (h->closer.started) {
      pthread_mutex_lock(&h->closer.lock);
      h->closer.stop = true;
      pthread_cond_signal(&h->closer.cond);
      pthread_mutex_unlock(&h->closer.lock);
      pthread_join(h->closer.thread, NULL);
      h->closer.started = false;
   }
   pthread_mutex_destroy(&h->closer.lock);
   pthread_cond_destroy(&h->closer.cond);
}

/* A detached context to its finish: to the closer, or (switch, or no closer
 * thread) finished here, waiting for its commits as before. */
static void
ctx_let_go(struct kosm_host *h, struct kh_ctx *c)
{
   if (h->closer.started && !kh_close_inline()) {
      c->close_next = NULL;
      pthread_mutex_lock(&h->closer.lock);
      *h->closer.tail = c;
      h->closer.tail = &c->close_next;
      pthread_cond_signal(&h->closer.cond);
      pthread_mutex_unlock(&h->closer.lock);
      return;
   }
   while (!ctx_close_due(c, kh_now_ns())) {
      struct timespec ts = {0, 100000};
      nanosleep(&ts, NULL);
   }
   ctx_finish(h, c);
}

/* Ring thread: a context the kernel ring took away (close or reopen) while
 * that very context is being decoded (a nested drain for a region not yet
 * known, or a nested producer drain) is handed on once its ctx_decode is out;
 * any other at once. */
static void
ctx_hand_on(struct kosm_host *h, struct kh_ctx *c)
{
   if (c->decoding) {
      c->close_next = h->deferred;
      h->deferred = c;
      kh_log(h, KOSM_HOST_LOG_INFO,
             "ctx %u: closed while its ring was decoded; handed on after it",
             c->index);
      return;
   }
   ctx_let_go(h, c);
}

static void
drain_deferred(struct kosm_host *h)
{
   struct kh_ctx **p = &h->deferred;
   while (*p) {
      struct kh_ctx *d = *p;
      if (d->decoding) {
         p = &d->close_next;
         continue;
      }
      *p = d->close_next;
      d->close_next = NULL;
      ctx_let_go(h, d);
   }
}

/* Ring thread. A reopen can replace a live context or one already closing.
 * ctx_lock pins the closing context until we revoke its kernel lines. */
static void
ctx_reopen(struct kosm_host *h, uint32_t index, uint32_t serial)
{
   h->open_serial[index] = serial;
   struct kh_ctx *old = h->ctx[index];
   if (old) {
      ctx_detach(h, old);
      ctx_mark_gone(old);
      ctx_hand_on(h, old);
   } else {
      pthread_mutex_lock(&h->ctx_lock);
      if (h->closing[index]) {
         ctx_mark_gone(h->closing[index]);
         h->closing[index] = NULL;
      }
      pthread_mutex_unlock(&h->ctx_lock);
   }
}

/* K_CTX_CLOSE (ring thread) */
static void
ctx_close_record(struct kosm_host *h, uint32_t index, uint32_t serial)
{
   if (h->open_serial[index] != serial)
      return;
   struct kh_ctx *c = h->ctx[index];
   if (!c) {
      /* A failed open still needs an answer. A duplicate close must wait
       * for the original one to finish. */
      bool answered = false;
      pthread_mutex_lock(&h->ctx_lock);
      if (!h->closing[index]) {
         atomic_store_explicit((_Atomic uint32_t *)&h->kb->ctx[index].closed,
                               serial, memory_order_release);
         answered = true;
      }
      pthread_mutex_unlock(&h->ctx_lock);
      if (answered)
         kh_maybe_irq_index(h, index, KOSM_WAIT_CLOSE);
      return;
   }
   ctx_detach(h, c);
   pthread_mutex_lock(&h->ctx_lock);
   h->closing[index] = c;
   pthread_mutex_unlock(&h->ctx_lock);
   ctx_hand_on(h, c);
}
