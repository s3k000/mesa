/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * What a queue of kosm_command.c knows of its waits (kosm_queue_is_open), with
 * stand-ins for the device: a wait is open while nobody is sure to signal it,
 * one that is over is let go of, and events in used slots begin anew.
 */
#include "../../bridge/remote/kosm_command.c"

#include "kosm_queue.h"

static uint32_t ids;
void *kosm_object_new(size_t size, enum kosm_type type, void (*destroy)(struct kosm_object *)) { struct kosm_object *o = calloc(1, size); o->refs = 1; o->type = type; o->destroy = destroy; return o; }
void *mtl_retain(void *obj) { if (obj) __atomic_add_fetch(&((struct kosm_object *)obj)->refs, 1, __ATOMIC_RELAXED); return obj; }
void mtl_release(void *obj) { struct kosm_object *o = obj; if (o && __atomic_sub_fetch(&o->refs, 1, __ATOMIC_ACQ_REL) == 0) { if (o->destroy) o->destroy(o); free(o); } }
uint32_t kosm_new_id(struct kosm_device *dev, bool value) { return ++ids; }
void kosm_hobj_release(struct kosm_device *dev, struct kosm_hobj *h) {}
void kosm_device_poll(struct kosm_device *dev) {}
uint64_t kosm_ring_write(struct kosm_device *dev, const void *data, uint32_t bytes, bool publish) { return dev->head += bytes; }

static int bad, checks;
#define CHECK(c) do { checks++; if (!(c)) { bad++; printf("line %d: %s\n", __LINE__, #c); } } while (0)
#define HELD(q) util_dynarray_num_elements(&((struct kosm_queue *)(q))->open_waits, struct kosm_open_wait)

static struct kosm_device *
device(uint32_t slots)
{
   struct kosm_device *dev = calloc(1, sizeof(*dev));
   pthread_mutex_init(&dev->id_lock, NULL);
   pthread_mutex_init(&dev->queue_lock, NULL);
   util_dynarray_init(&dev->free_event_slots, NULL);
   dev->k.queues = 4;
   dev->k.events_count = KOSM_GUEST_GATE_SLOTS + slots;
   dev->k.events = calloc(dev->k.events_count, sizeof(*dev->k.events));
   dev->k.header = calloc(1, sizeof(*dev->k.header));
   return dev;
}
/* The helper has come to the value */
static void reach(struct kosm_device *dev, void *e, uint64_t v) { const struct kosm_sync *s = e; dev->k.events[s->slot] = s->base + v; }

int
main(void)
{
   struct kosm_device *dev = device(16);
   void *q = mtl_new_command_queue(dev), *other = mtl_new_command_queue(dev);
   void *e = mtl_new_shared_event(dev), *f = mtl_new_shared_event(dev);

   /* Nobody has said that it will come, then this thread does */
   CHECK(!kosm_queue_is_open(q));
   mtl_wait_for_event(q, e, 1);
   CHECK(kosm_queue_is_open(q) && HELD(q) == 1);
   mtl_shared_event_set_signaled_value(e, 1);
   CHECK(!kosm_queue_is_open(q) && HELD(q) == 0);
   /* Submitted before the wait, or after it, on another queue */
   mtl_signal_event(other, e, 2);
   mtl_wait_for_event(q, e, 2);
   CHECK(!kosm_queue_is_open(q));
   mtl_wait_for_event(q, e, 3);
   CHECK(kosm_queue_is_open(q));
   mtl_signal_event(other, e, 3);
   CHECK(!kosm_queue_is_open(q));
   /* The signal stands behind a wait of the same kind */
   mtl_wait_for_event(other, f, 1);
   mtl_signal_event(other, e, 4);
   mtl_wait_for_event(q, e, 4);
   CHECK(kosm_queue_is_open(q) && kosm_queue_is_open(other));
   mtl_shared_event_set_signaled_value(f, 1);
   CHECK(!kosm_queue_is_open(other) && kosm_queue_is_open(q)); /* careful: until it is there */
   reach(dev, e, 4);
   CHECK(!kosm_queue_is_open(q));

   /* A queue that only waits, and whose waits nobody asks about: it lets go of
    * those that are over with the next one, also when that is not open */
   struct kosm_device *few = device(4);
   void *w = mtl_new_command_queue(few), *v[4];
   for (int i = 0; i < 3; i++) {
      v[i] = mtl_new_shared_event(few);
      mtl_wait_for_event(w, v[i], 1);
   }
   CHECK(HELD(w) == 3);
   for (int i = 0; i < 3; i++) {
      mtl_shared_event_set_signaled_value(v[i], 1);
      mtl_release(v[i]);
   }
   v[3] = mtl_new_shared_event(few);
   CHECK(v[3] && !mtl_new_shared_event(few)); /* the slots are held */
   mtl_shared_event_set_signaled_value(v[3], 1);
   mtl_wait_for_event(w, v[3], 1);
   CHECK(HELD(w) == 0);
   void *again = mtl_new_shared_event(few);
   CHECK(again);

   /* That one is in a slot that another event had: its first value is there */
   CHECK(((struct kosm_sync *)again)->base > 0);
   mtl_wait_for_event(w, again, 0);
   CHECK(HELD(w) == 0 && !kosm_queue_is_open(w));
   mtl_wait_for_event(w, again, 1);
   CHECK(kosm_queue_is_open(w));
   /* A queue that goes lets go, too */
   mtl_release(w);
   CHECK(((struct kosm_sync *)again)->n.base.refs == 1);
   printf("%s, %d checks\n", bad ? "FAIL" : "PASS", checks);
   return bad != 0;
}
