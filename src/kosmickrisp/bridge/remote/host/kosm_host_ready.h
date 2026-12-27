/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * KOSM_CP_TELL (PROTOCOL.md section 8): the helper writes the value slot at a compute
 * pipeline's id when its build has ended. Included by kosm_host_decode.c.
 *
 * The guest may destroy the pipeline before that and use the id again, for a texture
 * for one, whose resource id lies in the same slot. The context may be gone, too, or
 * the whole helper. So the ring thread's DESTROY and the write have an order: a
 * kh_tell has a lock of its own and names the context only until the object leaves
 * the table. Each of the object and the build that has not ended holds a reference.
 */
struct kh_tell {
   pthread_mutex_t lock;
   _Atomic uint32_t refs;
   struct kh_ctx *c;                  /* under lock; NULL: nobody wants to know any more */
   uint32_t id, serial;
};

static struct kh_tell *
tell_new(struct kh_ctx *c, uint32_t id, uint32_t serial)
{
   struct kh_tell *t = calloc(1, sizeof(*t));
   if (!t)
      return NULL;
   pthread_mutex_init(&t->lock, NULL);
   atomic_init(&t->refs, 1);
   t->c = c;
   t->id = id;
   t->serial = serial;
   return t;
}

static void
tell_unref(struct kh_tell *t)
{
   if (atomic_fetch_sub_explicit(&t->refs, 1, memory_order_acq_rel) != 1)
      return;
   pthread_mutex_destroy(&t->lock);
   free(t);
}

/* From now on nothing is written: the id is free, or the context goes. Waits for a word that is
 * on its way, up to its interrupt: after this neither the context nor the host is used. */
void
kh_tell_cut(struct kh_tell *t)
{
   pthread_mutex_lock(&t->lock);
   t->c = NULL;
   pthread_mutex_unlock(&t->lock);
}

/* The build has ended. Any thread; takes the build's reference. */
static void
tell_ended(void *user, bool built)
{
   struct kh_tell *t = user;
   pthread_mutex_lock(&t->lock);
   struct kh_ctx *c = t->c;
   if (c) {
      pthread_mutex_lock(&c->compl_lock);
      const bool gone = atomic_load_explicit(&c->gone, memory_order_relaxed);
      if (!gone) {
         struct kosm_value_slot *s = (struct kosm_value_slot *)(c->block + c->values_offset) + t->id;
         atomic_store_explicit((_Atomic uint64_t *)&s->value, built, memory_order_relaxed);
         atomic_store_explicit((_Atomic uint32_t *)&s->status, built ? KOSM_ERR_NONE : KOSM_ERR_METAL,
                               memory_order_relaxed);
         atomic_store_explicit((_Atomic uint32_t *)&s->serial, t->serial, memory_order_release);
         atomic_fetch_add_explicit((_Atomic uint64_t *)&c->hdr->values_seq, 1, memory_order_release);
         atomic_fetch_add_explicit((_Atomic uint64_t *)&c->kctx->values_seq, 1, memory_order_release);
      }
      pthread_mutex_unlock(&c->compl_lock);
      if (!gone)
         kh_maybe_irq(c, KOSM_WAIT_VALUE);
   }
   pthread_mutex_unlock(&t->lock);
   tell_unref(t);
}

/* The caller holds o, which has its pipeline and is READY. */
static void
tell_when_ended(struct kh_obj *o)
{
   if (!o->tell)
      return;
   atomic_fetch_add_explicit(&o->tell->refs, 1, memory_order_relaxed);
   kosm_host_pipeline_when_ended(o->pl, tell_ended, o->tell);
}
