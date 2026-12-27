/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Metal's compiler works at the priority of whoever asked. A build is asked for at
 * GUESTHOUSE_KOSM_BG_QOS, and most programs wait for it a moment later: then it is
 * with the compiler already, and an asynchronous request cannot be raised any more,
 * not even by [MTL4CompilerTask waitUntilCompleted] (macOS 27.3, priority 20 of the
 * compiler's thread). A synchronous one can, by a QoS override of the thread that
 * stands in it (priority 31; a request made at user-initiated has 37).
 *
 * So a large kernel that nobody waits for yet, and that takes from half a second to
 * minutes, gets a thread of its own, which whoever waits for the kernel raises. One
 * that is waited for before it starts is asked for at user-initiated and needs no
 * thread, like all others. Where GUESTHOUSE_KOSM_BG_QOS is user-initiated already, as on
 * Macs with 8 fast cores and more, there is nothing to raise and none gets a thread.
 *
 * macOS gives a process 64 threads for its queues, and with all of them in the compiler
 * nothing else would get on. So only large_most large kernels are built that way at
 * once. The rest are held here, where a waiter can still start them, and hold no slot of
 * the queue either. Included by kosm_host_pipeline.m.
 */

/* The bytes of a large library, 0 for others. */
static uint64_t
library_large(MTL4FunctionDescriptor *f)
{
   if (![f isKindOfClass:[MTL4LibraryFunctionDescriptor class]])
      return 0;
   return [objc_getAssociatedObject(((MTL4LibraryFunctionDescriptor *)f).library, &large_tag) unsignedLongLongValue];
}

/* With large_lock held. The builder leaves the compiler only under that lock, so its
 * thread is there. */
static void
lend(struct kosm_host_pipeline *pl)
{
   pl->raised = pthread_override_qos_class_start_np(pl->builder, QOS_CLASS_USER_INITIATED, 0);
   if (pl->raised)
      atomic_fetch_add(&pl->owner->st.raised, 1);
}

static void
take_back(struct kosm_host_pipeline *pl)
{
   if (pl->raised)
      pthread_override_qos_class_end_np(pl->raised);
   pl->raised = NULL;
}

/* A program waits for this pipeline, until wait_over(). */
static void
wait_begins(struct kosm_host_pipeline *pl)
{
   struct kosm_host_pipelines *p = pl->owner;
   dispatch_block_t go = nil;
   os_unfair_lock_lock(&p->large_lock);
   if (!pl->waiters++ && pl->building)
      lend(pl);
   if (pl->held) {
      go = pl->held;
      pl->held = nil;
      [p->large_held removeObject:[NSValue valueWithPointer:pl]];
   }
   os_unfair_lock_unlock(&p->large_lock);
   if (go)
      dispatch_async(p->urgent, go);
}

/* The last who waited takes the priority back: its context may be gone, the build goes on. */
static void
wait_over(struct kosm_host_pipeline *pl)
{
   struct kosm_host_pipelines *p = pl->owner;
   os_unfair_lock_lock(&p->large_lock);
   if (!--pl->waiters)
      take_back(pl);
   os_unfair_lock_unlock(&p->large_lock);
}

/* Runs `go`, which builds a large kernel, now or when there is a place for it. */
static void
large_start(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl, dispatch_block_t go)
{
   if (pl->slot)
      dispatch_semaphore_signal(p->slots);
   pl->slot = false;
   os_unfair_lock_lock(&p->large_lock);
   const bool place = !pl->waiters && p->large_in < p->large_most;
   const bool now = place || pl->waiters;
   if (place) {
      p->large_in++;
      pl->placed = true;
   } else if (!now) {
      pl->held = go;
      [p->large_held addObject:[NSValue valueWithPointer:pl]];
   }
   os_unfair_lock_unlock(&p->large_lock);
   if (now)
      go();
}

/* The build of pl has ended: its place goes to the next, which keeps p. */
static void
large_ended(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl)
{
   if (!pl->placed)
      return;
   pl->placed = false;
   dispatch_block_t go = nil;
   os_unfair_lock_lock(&p->large_lock);
   if (p->large_held.count) {
      struct kosm_host_pipeline *next = p->large_held.firstObject.pointerValue;
      [p->large_held removeObjectAtIndex:0];
      go = next->held;
      next->held = nil;
      next->placed = true;
   } else {
      p->large_in--;
   }
   os_unfair_lock_unlock(&p->large_lock);
   if (go)
      dispatch_async(p->urgent, go);
}

static void pipeline_ended(struct kosm_host_pipeline *pl, id object, NSError *err, const char *what,
                           MTL4PipelineDescriptor *d);

/* A large kernel's build on a thread that can be raised. False: it is to be built like any
 * other, at user-initiated. Somebody waits already, or did when it was started and has left
 * since: then it has no place, and must not take a thread. */
static bool
build_large(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl, MTL4ComputePipelineDescriptor *d)
{
   os_unfair_lock_lock(&p->large_lock);
   const bool thread = pl->placed && !pl->waiters;
   os_unfair_lock_unlock(&p->large_lock);
   if (!thread)
      return false;
   dispatch_async(p->large, ^{
      @autoreleasepool {
         os_unfair_lock_lock(&p->large_lock);
         pl->builder = pthread_self();
         pl->building = true;
         if (pl->waiters)
            lend(pl);
         os_unfair_lock_unlock(&p->large_lock);
         if (kosm_host_pipeline_test_large_ms)
            usleep(kosm_host_pipeline_test_large_ms * 1000u);
         NSError *e = nil;
         id<MTLComputePipelineState> s = [p->compiler newComputePipelineStateWithDescriptor:d
                                                                        compilerTaskOptions:copy_options(p)
                                                                                      error:&e];
         os_unfair_lock_lock(&p->large_lock);
         pl->building = false;
         take_back(pl);
         os_unfair_lock_unlock(&p->large_lock);
         if (!compiled(p, pl, s != nil, e, false))
            pipeline_ended(pl, s, e, "compute", d);
      }
   });
   return true;
}
