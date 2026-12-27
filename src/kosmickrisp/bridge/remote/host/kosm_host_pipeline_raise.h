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
 * So a large kernel, which takes from half a second to minutes, gets a thread of its
 * own, which whoever waits for the kernel raises. The others stay asynchronous.
 * Included by kosm_host_pipeline.m.
 */

static bool
library_large(MTL4FunctionDescriptor *f)
{
   return [f isKindOfClass:[MTL4LibraryFunctionDescriptor class]] &&
          objc_getAssociatedObject(((MTL4LibraryFunctionDescriptor *)f).library, &large_tag);
}

/* With raise_lock held. The builder leaves the compiler only under that lock, so its
 * thread is there. */
static void
lend(struct kosm_host_pipeline *pl)
{
   pl->raised = pthread_override_qos_class_start_np(pl->builder, QOS_CLASS_USER_INITIATED, 0);
   if (pl->raised)
      atomic_fetch_add(&pl->owner->st.raised, 1);
}

/* A program waits for this pipeline. */
static void
raise_build(struct kosm_host_pipeline *pl)
{
   os_unfair_lock_lock(&pl->raise_lock);
   if (!pl->wanted && pl->building)
      lend(pl);
   pl->wanted = true;
   os_unfair_lock_unlock(&pl->raise_lock);
}

static void pipeline_ended(struct kosm_host_pipeline *pl, id object, NSError *err, const char *what,
                           MTL4PipelineDescriptor *d);

/* What compile() runs for a large kernel. */
static void
build_large(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl, MTL4ComputePipelineDescriptor *d)
{
   os_unfair_lock_lock(&pl->raise_lock);
   dispatch_queue_t queue = pl->wanted ? p->urgent : p->large;
   os_unfair_lock_unlock(&pl->raise_lock);
   dispatch_async(queue, ^{
      @autoreleasepool {
         os_unfair_lock_lock(&pl->raise_lock);
         pl->builder = pthread_self();
         pl->building = true;
         if (pl->wanted && qos_class_self() < QOS_CLASS_USER_INITIATED)
            lend(pl);
         os_unfair_lock_unlock(&pl->raise_lock);
         NSError *e = nil;
         id<MTLComputePipelineState> s = [p->compiler newComputePipelineStateWithDescriptor:d
                                                                        compilerTaskOptions:copy_options(p)
                                                                                      error:&e];
         os_unfair_lock_lock(&pl->raise_lock);
         pl->building = false;
         if (pl->raised)
            pthread_override_qos_class_end_np(pl->raised);
         pl->raised = NULL;
         os_unfair_lock_unlock(&pl->raise_lock);
         if (!compiled(p, pl, s != nil, e, false))
            pipeline_ended(pl, s, e, "compute", d);
      }
   });
}
