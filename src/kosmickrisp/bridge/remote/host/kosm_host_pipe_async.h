/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */
#pragma once

/* Included by kosm_host_decode.c. Offloads library compilation cache misses
 * and dependent function/pipeline creation off the ring thread onto a fixed
 * three-stage worker pool (strict DAG: Lane 0 lib [2 threads] -> Lane 1 fn
 * [1 thread] -> Lane 2 pso [1 thread]). No lane ever waits on its own lane
 * or a downstream lane, so pool saturation cannot deadlock.
 *
 * Enabled by default; set GUESTHOUSE_KOSM_PIPE_ASYNC=0 to run synchronously. */
#include <pthread/qos.h>
#include <time.h>

enum kh_pipe_lane_id {
   KH_PIPE_LANE_LIB = 0,
   KH_PIPE_LANE_FN = 1,
   KH_PIPE_LANE_PSO = 2,
   KH_PIPE_LANES = 3,
};

enum kh_pipe_job_kind {
   KH_PIPE_JOB_LIBRARY = 0,
   KH_PIPE_JOB_FUNCTION,
   KH_PIPE_JOB_RENDER_PIPELINE,
   KH_PIPE_JOB_MESH_PIPELINE,
   KH_PIPE_JOB_COMPUTE_PIPELINE,
};

struct kh_pipe_job {
   struct kh_pipe_job *queued;
   struct kh_pipe_job *ctx_prev, *ctx_next;
   struct kh_ctx *ctx;
   struct kh_obj *obj;
   enum kh_pipe_job_kind kind;
   uint64_t ring_pos;
   union {
      struct {
         struct kosm_create_library rec;
         uint8_t *copy;
      } lib;
      struct {
         struct kh_obj *lib;
         uint32_t lib_id;
         char name[129];
      } fn;
      struct {
         struct kosm_create_render_pipeline rec;
         struct kh_obj *vs, *fs;
      } render;
      struct {
         struct kosm_create_mesh_pipeline rec;
         struct kh_obj *of, *mf, *ff;
      } mesh;
      struct {
         struct kosm_create_compute_pipeline rec;
         struct kh_obj *fn;
      } compute;
   } u;
};

struct kh_pipe_lane {
   struct kosm_host *host;
   const char *name;
   pthread_t threads[KH_PIPE_LANE_MAX_THREADS];
   uint32_t nthreads;
   pthread_mutex_t lock;
   pthread_cond_t cond;
   struct kh_pipe_job *head, *tail;
   bool stop;
   bool lock_init, cond_init;
};

struct kh_pipe_async {
   struct kh_pipe_lane lanes[KH_PIPE_LANES];
   _Atomic uint64_t lib_jobs, fn_jobs, pso_jobs;
   _Atomic uint64_t lib_bytes;        /* of the copies LIB jobs hold */
};

static bool
pipe_blob_take(struct kh_pipe_async *pa, uint64_t bytes)
{
   const uint64_t before = atomic_fetch_add(&pa->lib_bytes, bytes);
   if (!before || before + bytes <= KH_PIPE_BLOBS_MOST)
      return true;
   atomic_fetch_sub(&pa->lib_bytes, bytes);
   return false;
}

static void
pipe_blob_give(struct kh_pipe_async *pa, uint64_t bytes)
{
   atomic_fetch_sub(&pa->lib_bytes, bytes);
}

uint64_t
kh_pipe_blob_bytes(struct kosm_host *h, uint64_t *jobs)
{
   *jobs = atomic_load(&h->pipe_async->lib_jobs);
   return atomic_load(&h->pipe_async->lib_bytes);
}

/* Set only by the fuzz harness to hold async library compiles deterministically. */
_Atomic uint32_t kh_pipe_async_test_hold_ms;

static inline void
pipe_obj_retain(struct kh_obj *o)
{
   if (o)
      atomic_fetch_add_explicit(&o->async_refs, 1, memory_order_relaxed);
}

uint64_t
kh_pipe_job_pos(const struct kh_pipe_job *j)
{
   return j->ring_pos;
}

void
kh_ctx_compile_wake(struct kh_ctx *c)
{
   pthread_mutex_lock(&c->compile_lock);
   pthread_cond_broadcast(&c->compile_cond);
   pthread_mutex_unlock(&c->compile_lock);
}

/* Move the queued job for target to the head of lane l so a blocked draw
 * does not wait behind a long FIFO burst. Collects any still-pending upstream
 * dependency object pointers (used only as opaque keys in upstream lanes). */
static void
pipe_lane_promote(struct kh_pipe_lane *l, const void *target,
                  const void *deps_out[3], uint32_t *ndeps_out)
{
   uint32_t nd = 0;
   pthread_mutex_lock(&l->lock);
   struct kh_pipe_job *prev = NULL, *j = l->head;
   while (j && j->obj != target) {
      prev = j;
      j = j->queued;
   }
   if (j) {
      if (prev) {
         prev->queued = j->queued;
         if (l->tail == j)
            l->tail = prev;
         j->queued = l->head;
         l->head = j;
      }
      if (deps_out) {
         struct kh_obj *cand[3] = {NULL, NULL, NULL};
         switch (j->kind) {
         case KH_PIPE_JOB_FUNCTION:
            cand[0] = j->u.fn.lib;
            break;
         case KH_PIPE_JOB_RENDER_PIPELINE:
            cand[0] = j->u.render.vs;
            cand[1] = j->u.render.fs;
            break;
         case KH_PIPE_JOB_MESH_PIPELINE:
            cand[0] = j->u.mesh.of;
            cand[1] = j->u.mesh.mf;
            cand[2] = j->u.mesh.ff;
            break;
         case KH_PIPE_JOB_COMPUTE_PIPELINE:
            cand[0] = j->u.compute.fn;
            break;
         case KH_PIPE_JOB_LIBRARY:
            break;
         }
         for (uint32_t i = 0; i < 3; i++) {
            if (cand[i] &&
                atomic_load_explicit(&cand[i]->state, memory_order_acquire) == KH_OBJ_PENDING)
               deps_out[nd++] = cand[i];
         }
      }
   }
   pthread_mutex_unlock(&l->lock);
   if (ndeps_out)
      *ndeps_out = nd;
}

static void
pipe_promote(struct kh_pipe_async *pa, const struct kh_obj *o)
{
   if (!pa || !o)
      return;
   const void *fns[3] = {NULL, NULL, NULL};
   uint32_t nfns = 0;
   const void *libs[3] = {NULL, NULL, NULL};
   uint32_t nlibs = 0;
   switch (o->kind) {
   case KH_RENDER_PIPELINE:
   case KH_COMPUTE_PIPELINE:
      pipe_lane_promote(&pa->lanes[KH_PIPE_LANE_PSO], o, fns, &nfns);
      for (uint32_t i = 0; i < nfns; i++) {
         const void *fn_libs[3] = {NULL, NULL, NULL};
         uint32_t nl = 0;
         pipe_lane_promote(&pa->lanes[KH_PIPE_LANE_FN], fns[i], fn_libs, &nl);
         for (uint32_t k = 0; k < nl && nlibs < 3; k++)
            libs[nlibs++] = fn_libs[k];
      }
      for (uint32_t i = 0; i < nlibs; i++)
         pipe_lane_promote(&pa->lanes[KH_PIPE_LANE_LIB], libs[i], NULL, NULL);
      break;
   case KH_FUNCTION:
      pipe_lane_promote(&pa->lanes[KH_PIPE_LANE_FN], o, libs, &nlibs);
      for (uint32_t i = 0; i < nlibs; i++)
         pipe_lane_promote(&pa->lanes[KH_PIPE_LANE_LIB], libs[i], NULL, NULL);
      break;
   case KH_LIBRARY:
      pipe_lane_promote(&pa->lanes[KH_PIPE_LANE_LIB], o, NULL, NULL);
      break;
   default:
      break;
   }
}

bool
kh_obj_wait_slow(struct kh_ctx *c, struct kh_obj *o)
{
   const bool want_boost = (qos_class_self() >= QOS_CLASS_USER_INITIATED);
   const bool boosted = want_boost && kh_pipe_boost_enter(c->host);
   if (c->host->pipe_async)
      pipe_promote(c->host->pipe_async, o);
   uint32_t st;
   pthread_mutex_lock(&c->compile_lock);
   while ((st = atomic_load_explicit(&o->state, memory_order_acquire)) == KH_OBJ_PENDING &&
          !atomic_load_explicit(&c->refused, memory_order_acquire) &&
          !atomic_load_explicit(&c->host->stop, memory_order_acquire))
      pthread_cond_wait(&c->compile_cond, &c->compile_lock);
   pthread_mutex_unlock(&c->compile_lock);
   if (boosted)
      kh_pipe_boost_leave(c->host);
   return st == KH_OBJ_READY;
}

static void
pipe_finish_obj(struct kh_ctx *c, struct kh_obj *o, uint32_t state)
{
   pthread_mutex_lock(&c->compile_lock);
   atomic_store_explicit(&o->state, state, memory_order_release);
   pthread_cond_broadcast(&c->compile_cond);
   pthread_mutex_unlock(&c->compile_lock);
}

static void
pipe_job_unlink_consume(struct kh_ctx *c, struct kh_pipe_job *j)
{
   /* Whatever came of it: the workers get on. A pipeline that Metal was asked
    * for counts when Metal is done with it (kosm_host_pipelines_count). */
   if (!j->obj->pl)
      build_done(c->host);
   pthread_mutex_lock(&c->compl_lock);
   if (j->ctx_prev)
      j->ctx_prev->ctx_next = j->ctx_next;
   else
      c->pipe_jobs_head = j->ctx_next;
   if (j->ctx_next)
      j->ctx_next->ctx_prev = j->ctx_prev;
   else
      c->pipe_jobs_tail = j->ctx_prev;
   const bool moved = kh_update_consumed_locked(c);
   const bool gone = atomic_load_explicit(&c->gone, memory_order_relaxed);
   pthread_mutex_unlock(&c->compl_lock);
   if (moved && !gone)
      kh_maybe_irq(c, KOSM_WAIT_CONSUMED);
}

static void
pipe_run_job(struct kosm_host *h, struct kh_pipe_job *j)
{
   struct kh_ctx *c = j->ctx;
   struct kh_obj *o = j->obj;
   const bool cancelled =
      atomic_load_explicit(&c->refused, memory_order_acquire) ||
      atomic_load_explicit(&h->stop, memory_order_acquire);

   switch (j->kind) {
   case KH_PIPE_JOB_LIBRARY:
      if (cancelled) {
         pipe_finish_obj(c, o, KH_OBJ_FAILED);
         break;
      }
      if (kh_pipe_async_test_hold_ms) {
         uint32_t left = kh_pipe_async_test_hold_ms;
         while (left &&
                !atomic_load_explicit(&c->refused, memory_order_acquire) &&
                !atomic_load_explicit(&h->stop, memory_order_acquire)) {
            uint32_t step = left < 10 ? left : 10;
            struct timespec ts = {0, (long)step * 1000000L};
            nanosleep(&ts, NULL);
            left -= step;
         }
         if (atomic_load_explicit(&c->refused, memory_order_acquire) ||
             atomic_load_explicit(&h->stop, memory_order_acquire)) {
            pipe_finish_obj(c, o, KH_OBJ_FAILED);
            break;
         }
      }
      {
         void *pool = kh_x_pool_push();
         o->mtl = kosm_host_library_get(h->pipelines, &j->u.lib.rec, j->u.lib.copy);
         kh_x_pool_drain(&pool);
         if (!o->mtl)
            atomic_fetch_add(&h->st.refusals, 1);
         atomic_fetch_add_explicit(&h->pipe_async->lib_jobs, 1, memory_order_relaxed);
         pipe_finish_obj(c, o, KH_OBJ_READY);
      }
      break;

   case KH_PIPE_JOB_FUNCTION:
      if (cancelled || !kh_obj_wait(c, j->u.fn.lib) ||
          atomic_load_explicit(&c->refused, memory_order_acquire) ||
          atomic_load_explicit(&h->stop, memory_order_acquire)) {
         pipe_finish_obj(c, o, KH_OBJ_FAILED);
         break;
      }
      if (j->u.fn.lib->mtl) {
         void *pool = kh_x_pool_push();
         uint32_t type = kh_x_function_type(j->u.fn.lib->mtl, j->u.fn.name);
         if (!type) {
            kh_x_pool_drain(&pool);
            char why[160];
            snprintf(why, sizeof(why), "library %u has no function \"%s\"",
                     j->u.fn.lib_id, j->u.fn.name);
            kh_refuse_text(c, KOSM_ERR_ID, j->ring_pos, KOSM_OP_CREATE_FUNCTION,
                           "", why);
            pipe_finish_obj(c, o, KH_OBJ_FAILED);
            break;
         }
         o->fn_type = type;
         o->mtl = mtl_new_library_function_descriptor(j->u.fn.lib->mtl, j->u.fn.name);
         kh_x_pool_drain(&pool);
      }
      atomic_fetch_add_explicit(&h->pipe_async->fn_jobs, 1, memory_order_relaxed);
      pipe_finish_obj(c, o, KH_OBJ_READY);
      break;

   case KH_PIPE_JOB_RENDER_PIPELINE: {
      struct kh_obj *vs = j->u.render.vs, *fs = j->u.render.fs;
      if (cancelled || !kh_obj_wait(c, vs) || (fs && !kh_obj_wait(c, fs)) ||
          atomic_load_explicit(&c->refused, memory_order_acquire) ||
          atomic_load_explicit(&h->stop, memory_order_acquire)) {
         pipe_finish_obj(c, o, KH_OBJ_FAILED);
         break;
      }
      if ((vs->fn_type && vs->fn_type != KH_FN_VERTEX) ||
          (fs && fs->fn_type && fs->fn_type != KH_FN_FRAGMENT)) {
         char why[160];
         snprintf(why, sizeof(why),
                  "vertex %u is of function type %u, fragment %u of %u (1, 2 wanted)",
                  j->u.render.rec.vertex, vs->fn_type,
                  j->u.render.rec.fragment, fs ? fs->fn_type : 0);
         kh_refuse_text(c, KOSM_ERR_ID, j->ring_pos, KOSM_OP_CREATE_RENDER_PIPELINE,
                        "", why);
         pipe_finish_obj(c, o, KH_OBJ_FAILED);
         break;
      }
      void *pool = kh_x_pool_push();
      o->pl = kosm_host_pipeline_render(h->pipelines, &j->u.render.rec, vs->mtl,
                                        fs ? fs->mtl : NULL);
      kh_x_pool_drain(&pool);
      atomic_fetch_add_explicit(&h->pipe_async->pso_jobs, 1, memory_order_relaxed);
      pipe_finish_obj(c, o, KH_OBJ_READY);
      break;
   }

   case KH_PIPE_JOB_MESH_PIPELINE: {
      struct kh_obj *of = j->u.mesh.of, *mf = j->u.mesh.mf, *ff = j->u.mesh.ff;
      if (cancelled || (of && !kh_obj_wait(c, of)) || !kh_obj_wait(c, mf) ||
          (ff && !kh_obj_wait(c, ff)) ||
          atomic_load_explicit(&c->refused, memory_order_acquire) ||
          atomic_load_explicit(&h->stop, memory_order_acquire)) {
         pipe_finish_obj(c, o, KH_OBJ_FAILED);
         break;
      }
      if ((of && of->fn_type && of->fn_type != KH_FN_OBJECT) ||
          (mf->fn_type && mf->fn_type != KH_FN_MESH) ||
          (ff && ff->fn_type && ff->fn_type != KH_FN_FRAGMENT)) {
         char why[160];
         snprintf(why, sizeof(why),
                  "mesh pipeline fn types object %u mesh %u frag %u (8, 7, 2 wanted)",
                  of ? of->fn_type : 0, mf->fn_type, ff ? ff->fn_type : 0);
         kh_refuse_text(c, KOSM_ERR_ID, j->ring_pos, KOSM_OP_CREATE_MESH_PIPELINE,
                        "", why);
         pipe_finish_obj(c, o, KH_OBJ_FAILED);
         break;
      }
      void *pool = kh_x_pool_push();
      o->pl = kosm_host_pipeline_mesh(h->pipelines, &j->u.mesh.rec,
                                      of ? of->mtl : NULL, mf->mtl,
                                      ff ? ff->mtl : NULL);
      kh_x_pool_drain(&pool);
      atomic_fetch_add_explicit(&h->pipe_async->pso_jobs, 1, memory_order_relaxed);
      pipe_finish_obj(c, o, KH_OBJ_READY);
      break;
   }

   case KH_PIPE_JOB_COMPUTE_PIPELINE: {
      struct kh_obj *fn = j->u.compute.fn;
      if (cancelled || !kh_obj_wait(c, fn) ||
          atomic_load_explicit(&c->refused, memory_order_acquire) ||
          atomic_load_explicit(&h->stop, memory_order_acquire)) {
         pipe_finish_obj(c, o, KH_OBJ_FAILED);
         break;
      }
      if (fn->fn_type && fn->fn_type != KH_FN_KERNEL) {
         char why[160];
         snprintf(why, sizeof(why), "function %u is of function type %u, not a kernel (3)",
                  j->u.compute.rec.function, fn->fn_type);
         kh_refuse_text(c, KOSM_ERR_ID, j->ring_pos, KOSM_OP_CREATE_COMPUTE_PIPELINE,
                        "", why);
         pipe_finish_obj(c, o, KH_OBJ_FAILED);
         break;
      }
      void *pool = kh_x_pool_push();
      o->pl = kosm_host_pipeline_compute(h->pipelines, &j->u.compute.rec, fn->mtl);
      kh_x_pool_drain(&pool);
      atomic_fetch_add_explicit(&h->pipe_async->pso_jobs, 1, memory_order_relaxed);
      pipe_finish_obj(c, o, KH_OBJ_READY);
      tell_when_ended(o); /* a job that FAILED has a context that ended, which gets no answer */
      break;
   }
   }

   pipe_job_unlink_consume(c, j);

   void *pool = kh_x_pool_push();
   kh_obj_release(o);
   switch (j->kind) {
   case KH_PIPE_JOB_LIBRARY:
      free(j->u.lib.copy);
      pipe_blob_give(h->pipe_async, j->u.lib.rec.size);
      break;
   case KH_PIPE_JOB_FUNCTION:
      kh_obj_release(j->u.fn.lib);
      break;
   case KH_PIPE_JOB_RENDER_PIPELINE:
      kh_obj_release(j->u.render.vs);
      kh_obj_release(j->u.render.fs);
      break;
   case KH_PIPE_JOB_MESH_PIPELINE:
      kh_obj_release(j->u.mesh.of);
      kh_obj_release(j->u.mesh.mf);
      kh_obj_release(j->u.mesh.ff);
      break;
   case KH_PIPE_JOB_COMPUTE_PIPELINE:
      kh_obj_release(j->u.compute.fn);
      break;
   }
   kh_x_pool_drain(&pool);
   free(j);

   /* Last access to c: a detached context may be freed once this reaches 0. */
   atomic_fetch_sub_explicit(&c->pending_compiles, 1, memory_order_acq_rel);
}

static void *
pipe_lane_main(void *arg)
{
   struct kh_pipe_lane *l = arg;
   struct kosm_host *h = l->host;
   pthread_setname_np(l->name);
   kh_apply_thread_qos(h, l->name, kh_bg_qos(NULL), NULL);
   for (;;) {
      pthread_mutex_lock(&l->lock);
      while (!l->head && !l->stop)
         pthread_cond_wait(&l->cond, &l->lock);
      struct kh_pipe_job *j = l->head;
      if (!j) {
         pthread_mutex_unlock(&l->lock);
         return NULL;
      }
      l->head = j->queued;
      if (!l->head)
         l->tail = NULL;
      pthread_mutex_unlock(&l->lock);

      pipe_run_job(h, j);
   }
}

static bool
pipe_lane_start(struct kosm_host *h, struct kh_pipe_lane *l, const char *name,
                uint32_t count)
{
   l->host = h;
   l->name = name;
   if (pthread_mutex_init(&l->lock, NULL) != 0)
      return false;
   l->lock_init = true;
   if (pthread_cond_init(&l->cond, NULL) != 0)
      return false;
   l->cond_init = true;

   pthread_attr_t attr;
   pthread_attr_init(&attr);
   const qos_class_t qos = kh_bg_qos(NULL);
   if (qos != QOS_CLASS_UNSPECIFIED)
      pthread_attr_set_qos_class_np(&attr, qos, 0);
   for (uint32_t i = 0; i < count; i++) {
      if (pthread_create(&l->threads[i], &attr, pipe_lane_main, l) != 0) {
         pthread_attr_destroy(&attr);
         return false;
      }
      l->nthreads++;
   }
   pthread_attr_destroy(&attr);
   return true;
}

static void
pipe_lane_stop(struct kh_pipe_lane *l)
{
   if (l->nthreads) {
      pthread_mutex_lock(&l->lock);
      l->stop = true;
      pthread_cond_broadcast(&l->cond);
      pthread_mutex_unlock(&l->lock);
      for (uint32_t i = 0; i < l->nthreads; i++)
         pthread_join(l->threads[i], NULL);
      l->nthreads = 0;
   }
   if (l->cond_init) {
      pthread_cond_destroy(&l->cond);
      l->cond_init = false;
   }
   if (l->lock_init) {
      pthread_mutex_destroy(&l->lock);
      l->lock_init = false;
   }
}

void
kh_pipe_async_start(struct kosm_host *h)
{
   const char *opt = getenv("GUESTHOUSE_KOSM_PIPE_ASYNC");
   if (opt && strcmp(opt, "0") == 0)
      return;
   struct kh_pipe_async *pa = calloc(1, sizeof(*pa));
   if (!pa)
      goto fail;
   h->pipe_async = pa;
   const uint32_t pcores = kh_host_pcores();
   const uint32_t n_lib = pcores >= 16 ? 8u : (pcores >= 8 ? 4u : 2u);
   const uint32_t n_fn = pcores >= 16 ? 4u : (pcores >= 8 ? 2u : 1u);
   const uint32_t n_pso = pcores >= 16 ? 8u : (pcores >= 8 ? 4u : 1u);
   if (!pipe_lane_start(h, &pa->lanes[KH_PIPE_LANE_LIB], "kosm-pipe-lib", n_lib) ||
       !pipe_lane_start(h, &pa->lanes[KH_PIPE_LANE_FN], "kosm-pipe-fn", n_fn) ||
       !pipe_lane_start(h, &pa->lanes[KH_PIPE_LANE_PSO], "kosm-pipe-pso", n_pso)) {
      kh_pipe_async_stop(h);
      goto fail;
   }
   pthread_mutex_lock(&h->pipe_boost.lock);
   uint32_t nt = 0;
   for (uint32_t i = 0; i < KH_PIPE_LANES; i++) {
      for (uint32_t j = 0; j < pa->lanes[i].nthreads && nt < KH_PIPE_MAX_WORKERS; j++)
         h->pipe_boost.threads[nt++] = pa->lanes[i].threads[j];
   }
   h->pipe_boost.nthreads = nt;
   h->pipe_boost.active = true;
   pthread_mutex_unlock(&h->pipe_boost.lock);
   const char *qname = NULL;
   (void)kh_bg_qos(&qname);
   kh_log(h, KOSM_HOST_LOG_INFO,
          "compiling libraries and pipelines asynchronously (%u workers: %u lib, %u fn, %u pso, qos=%s)",
          nt, n_lib, n_fn, n_pso, qname);
   return;
fail:
   kh_log(h, KOSM_HOST_LOG_WARN,
          "no async pipeline workers, compiling libraries inline");
}

/* Stop in topological DAG order (lib -> fn -> pso) after ring_thread exited
 * and before closer_stop(), so no downstream lane can wait on a stopped lane. */
void
kh_pipe_async_stop(struct kosm_host *h)
{
   struct kh_pipe_async *pa = h->pipe_async;
   if (!pa)
      return;
   pthread_mutex_lock(&h->pipe_boost.lock);
   h->pipe_boost.active = false;
   for (uint32_t i = 0; i < h->pipe_boost.nthreads; i++) {
      if (h->pipe_boost.ov[i]) {
         pthread_override_qos_class_end_np(h->pipe_boost.ov[i]);
         h->pipe_boost.ov[i] = NULL;
      }
   }
   h->pipe_boost.nthreads = 0;
   pthread_mutex_unlock(&h->pipe_boost.lock);
   for (uint32_t i = 0; i < KH_PIPE_LANES; i++)
      pipe_lane_stop(&pa->lanes[i]);
   kh_log(h, KOSM_HOST_LOG_INFO,
          "async pipeline pool: %llu libraries, %llu functions, %llu pipelines, boosts=%llu",
          (unsigned long long)atomic_load(&pa->lib_jobs),
          (unsigned long long)atomic_load(&pa->fn_jobs),
          (unsigned long long)atomic_load(&pa->pso_jobs),
          (unsigned long long)atomic_load(&h->pipe_boost.boosts));
   free(pa);
   h->pipe_async = NULL;
}

static void
pipe_enqueue(struct kh_ctx *c, enum kh_pipe_lane_id lane_id, struct kh_pipe_job *j)
{
   struct kh_pipe_lane *l = &c->host->pipe_async->lanes[lane_id];
   j->ctx = c;
   atomic_fetch_add_explicit(&c->pending_compiles, 1, memory_order_relaxed);
   pthread_mutex_lock(&c->compl_lock);
   j->ctx_prev = c->pipe_jobs_tail;
   j->ctx_next = NULL;
   if (c->pipe_jobs_tail)
      c->pipe_jobs_tail->ctx_next = j;
   else
      c->pipe_jobs_head = j;
   c->pipe_jobs_tail = j;
   pthread_mutex_unlock(&c->compl_lock);

   pthread_mutex_lock(&l->lock);
   j->queued = NULL;
   if (l->tail)
      l->tail->queued = j;
   else
      l->head = j;
   l->tail = j;
   pthread_cond_signal(&l->cond);
   pthread_mutex_unlock(&l->lock);
}
