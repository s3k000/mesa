/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Metal's compiler is a process of its own. Some shaders crash it, and then every
 * build that was in it ends with the same error, "interrupted connection", also
 * those of other programs of the guest. So such a build is not refused at once: it
 * is done again when nothing else is in the compiler, and what fails then is
 * refused. Meanwhile new builds wait. Included by kosm_host_pipeline.m.
 *
 * Metal remembers such an end for as long as the process lives: the same functions
 * are refused at once, also a second later, by another compiler and from a library
 * made anew (macOS 27.3). With another name for them it builds. A specialized
 * function without any constant is that (again_as()).
 *
 * A guest could send one shader after the other that crashes it. So the builds
 * that fail alone too are counted: from AGAIN_MOST on there is no second try, for a
 * minute each.
 */
#define AGAIN_MOST   16u
#define AGAIN_FORGET (60 * NSEC_PER_SEC)

/* Tests: so many builds with others beside them end as if the compiler had crashed,
 * or all do, also those alone. */
_Atomic uint32_t kosm_host_pipeline_test_crashes;
_Atomic bool kosm_host_pipeline_test_crashes_always;

static bool
compiler_crashed(NSError *e)
{
   return [e.localizedDescription containsString:@"interrupted connection"] ||
          [e.localizedDescription containsString:@"XPC_ERROR_CONNECTION_INTERRUPTED"];
}

/* The same function, but to Metal one it has not seen. */
static MTL4FunctionDescriptor *
again_as(struct kosm_host_pipeline *pl, MTL4FunctionDescriptor *f)
{
   static _Atomic uint64_t number;
   if (!pl->alone || ![f isKindOfClass:[MTL4LibraryFunctionDescriptor class]])
      return f;
   MTL4SpecializedFunctionDescriptor *s = [MTL4SpecializedFunctionDescriptor new];
   s.functionDescriptor = f;
   s.specializedName = [NSString stringWithFormat:@"%@_again_%llu", ((MTL4LibraryFunctionDescriptor *)f).name,
                                                  (unsigned long long)atomic_fetch_add(&number, 1)];
   s.constantValues = [MTLFunctionConstantValues new];
   pl->renamed = true;
   return s;
}

/* What may start now, taken out under the lock and to be started without it. */
static NSArray<dispatch_block_t> *
gate_next(struct compiler_gate *g)
{
   NSArray<dispatch_block_t> *next = nil;
   if (g->alone || (g->again.count && g->in))
      return nil;
   if (g->again.count) {
      next = @[ g->again.firstObject ];
      [g->again removeObjectAtIndex:0];
      g->alone = true;
   } else if (g->held.count) {
      next = [g->held copy];
      [g->held removeAllObjects];
   }
   g->in += (uint32_t)next.count;
   return next;
}

/* Runs `build`, which hands one build to the compiler; its handler calls compiled(). */
static void
compile(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl, dispatch_block_t build)
{
   struct compiler_gate *g = &p->gate;
   pl->build = build;
   os_unfair_lock_lock(&g->lock);
   const bool wait = g->alone || g->again.count;
   if (wait)
      [g->held addObject:build];
   else
      g->in++;
   os_unfair_lock_unlock(&g->lock);
   if (!wait)
      build();
}

/* The same pipeline another way, when compiled() was told that there is one. */
static void
compile_other(struct kosm_host_pipeline *pl, dispatch_block_t build)
{
   pl->build = build;
   build();
}

/* The build of pl came out of the compiler, with e or without. True: it will be done
 * again, and that is all for now. False: it is as it is, and if the caller has
 * another way to build it (`other`), it does that next, in the place of this one. */
static bool
compiled(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl, bool built, NSError *e, bool other)
{
   struct compiler_gate *g = &p->gate;
   uint32_t test = pl->alone ? 0 : atomic_load(&kosm_host_pipeline_test_crashes);
   while (test && !atomic_compare_exchange_weak(&kosm_host_pipeline_test_crashes, &test, test - 1))
      ;
   if (atomic_load(&kosm_host_pipeline_test_crashes_always))
      test = 1;
   const bool crashed = test || (!built && compiler_crashed(e));
   bool again = false;

   os_unfair_lock_lock(&g->lock);
   if (crashed) {
      for (; g->bad && now_ns() - g->bad_ns >= AGAIN_FORGET; g->bad--)
         g->bad_ns += AGAIN_FORGET;
      if (pl->alone) {
         if (!g->bad++)
            g->bad_ns = now_ns();
      } else {
         again = g->bad < AGAIN_MOST;
      }
   }
   if (again || !other) {
      g->in--;
      if (pl->alone)
         g->alone = pl->alone = false;
      if (again) {
         pl->alone = true;
         [g->again addObject:pl->build];
      }
   }
   NSArray<dispatch_block_t> *next = gate_next(g);
   os_unfair_lock_unlock(&g->lock);

   pl->test_lost = test && !again;
   if (again) {
      atomic_fetch_add(&p->st.again, 1);
      fprintf(stderr, "kosm: Metal's compiler crashed while it had a pipeline, which is built again alone\n");
   }
   for (dispatch_block_t b in next)
      dispatch_async(p->urgent, b);
   return again;
}
