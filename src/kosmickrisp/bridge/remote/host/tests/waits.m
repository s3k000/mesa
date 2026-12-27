/* SPDX-License-Identifier: MIT
 * Usage: waits DIR  (compiles only; Metal 4, no guest, no Xcode; README.md)
 *
 * Who waits for a large kernel raises the thread that builds it, once, and only then. The
 * store's work waits as long as somebody waits, and its queue has room for large kernels.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "kosm_host_pipeline.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <unistd.h>

extern _Atomic uint32_t kosm_host_pipeline_test_crashes;
extern _Atomic uint32_t kosm_host_pipeline_test_hold_ms;
extern _Atomic uint32_t kosm_host_pipeline_test_large_ms;

static struct kosm_host_pipelines *P;
static int bad;

/* A kernel that takes some tenths of a second, unlike all before. A library counts as large by the
 * bytes the guest sent, so that spaces make it one. */
static struct kosm_host_pipeline *
ask(bool large, unsigned length)
{
   static unsigned number;
   NSMutableString *s = [NSMutableString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void k(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { uint x = i, y = %uu;\n",
      arc4random()];
   for (unsigned i = 0; i < length; i++)
      [s appendFormat:@"if (x & %uu) { x = x * %uu + b[y & 63]; } else { y = (y ^ x) + %uu; b[y & 63] = x; }\n",
                      1u << (i % 32), arc4random() | 1, arc4random()];
   [s appendString:@"b[i] = x + y; }\n"];
   if (large)
      [s appendString:[@"" stringByPaddingToLength:300 << 10 withString:@" " startingAtIndex:0]];
   NSData *text = [s dataUsingEncoding:NSUTF8StringEncoding];
   struct kosm_create_library rec = {
      .hdr = (uint32_t)KOSM_LIBRARY_MSL << 16, .id = ++number, .size = (uint32_t)text.length,
   };
   id lib = (__bridge_transfer id)kosm_host_library_get(P, &rec, text.bytes);
   if (!lib)
      exit(1);
   MTL4LibraryFunctionDescriptor *fn = [MTL4LibraryFunctionDescriptor new];
   fn.library = lib;
   fn.name = @"k";
   struct kosm_create_compute_pipeline cp = {0};
   return kosm_host_pipeline_compute(P, &cp, (__bridge void *)fn);
}

/* A wait whose context closes after 60 ms. */
static void
leaves(struct kosm_host_pipeline *pl)
{
   __block _Atomic bool quit = false;
   dispatch_group_t g = dispatch_group_create();
   dispatch_group_async(g, dispatch_queue_create("leaves", NULL), ^{ kosm_host_pipeline_get_unless(pl, &quit); });
   usleep(60000);
   quit = true;
   dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
}

static void *
waiter(void *arg)
{
   @autoreleasepool {
      NSArray *a = (__bridge_transfer NSArray *)arg;
      kosm_host_pipeline_get([a[0] pointerValue]);
      dispatch_group_leave(a[1]);
   }
   return NULL;
}

static void
check(const char *what, bool built, uint64_t raised)
{
   static uint64_t before;
   struct kosm_host_pipeline_stats st;
   kosm_host_pipelines_stats(P, &st);
   const bool ok = built && st.raised - before == raised;
   printf("%s: %s, built %d, %llu raised of %llu\n", ok ? "PASS" : "FAIL", what, built,
          (unsigned long long)(st.raised - before), (unsigned long long)raised);
   before = st.raised;
   bad += !ok;
}

/* Where builds have the high priority anyway, there is nothing to raise. */
static bool
high(id<MTLDevice> device)
{
   setenv("GUESTHOUSE_KOSM_BG_QOS", "initiated", 1);
   P = kosm_host_pipelines_create((__bridge void *)device, "");
   setenv("GUESTHOUSE_KOSM_BG_QOS", "utility", 1);
   struct kosm_host_pipeline *pl = ask(true, 800);
   usleep(50000);
   const bool built = kosm_host_pipeline_get(pl) != NULL;
   struct kosm_host_pipeline_stats st;
   kosm_host_pipelines_stats(P, &st);
   kosm_host_pipeline_release(pl);
   kosm_host_pipelines_destroy(P);
   printf("%s: high from the start, %llu raised of 0\n", built && !st.raised ? "PASS" : "FAIL",
          (unsigned long long)st.raised);
   return built && !st.raised;
}

/* So many large kernels at once, asked for and waited for, that a thread for each would be all
 * that macOS gives a process for its queues (64). Others must get on meanwhile. */
static bool
crowd(id<MTLDevice> device)
{
   enum { MANY = 40 };
   P = kosm_host_pipelines_create((__bridge void *)device, "");
   struct kosm_host_pipeline *pl[2 * MANY];
   dispatch_group_t g = dispatch_group_create();
   kosm_host_pipeline_test_large_ms = 1500;
   for (unsigned i = 0; i < 2 * MANY; i++)
      pl[i] = ask(true, 2);
   for (unsigned i = MANY; i < 2 * MANY; i++) {
      struct kosm_host_pipeline *one = pl[i];
      pthread_t t;
      dispatch_group_enter(g);
      pthread_create(&t, NULL, waiter, (__bridge_retained void *)@[ [NSValue valueWithPointer:one], g ]);
      pthread_detach(t);
   }
   usleep(200000);
   dispatch_semaphore_t ran = dispatch_semaphore_create(0);
   dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ dispatch_semaphore_signal(ran); });
   const bool queues = !dispatch_semaphore_wait(ran, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC));
   kosm_host_pipeline_test_large_ms = 0;
   dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
   bool built = true;
   for (unsigned i = 0; i < 2 * MANY; i++) {
      built = kosm_host_pipeline_get(pl[i]) && built;
      kosm_host_pipeline_release(pl[i]);
   }
   kosm_host_pipelines_destroy(P);
   printf("%s: %u large ones at once, %s\n", queues && built ? "PASS" : "FAIL", 2 * MANY,
          !built ? "not all are built" : queues ? "and the queues go on" : "and no thread is left for others");
   return queues && built;
}

/* A program waits for a kernel that takes long, and meanwhile four small ones and two large ones
 * are built. The store takes none before the wait is over, and then all but three small ones. */
static bool
store(id<MTLDevice> device, const char *dir)
{
   setenv("GUESTHOUSE_KOSM_ARCHIVE_QUEUE_MAX", "1", 1);
   P = kosm_host_pipelines_create((__bridge void *)device,
                                  [@(dir) stringByAppendingPathComponent:@"waits.mtl4archive"].UTF8String);
   struct kosm_host_pipeline_stats st;
   kosm_host_pipeline_test_hold_ms = 4000;
   struct kosm_host_pipeline *slow = ask(true, 20);
   dispatch_group_t g = dispatch_group_create();
   dispatch_group_async(g, dispatch_queue_create("waiter", NULL), ^{ kosm_host_pipeline_get(slow); });
   usleep(300000);
   kosm_host_pipeline_test_hold_ms = 0;
   for (unsigned i = 0; i < 6; i++) {
      struct kosm_host_pipeline *pl = ask(i >= 4, 20);
      kosm_host_pipeline_get(pl); /* ahead of the queue, which the slow one may hold up */
      kosm_host_pipeline_release(pl);
   }
   usleep(100000);
   kosm_host_pipelines_stats(P, &st);
   const bool early = kosm_host_pipeline_ready(slow);
   const uint64_t before = st.archived;
   dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
   kosm_host_pipeline_release(slow);
   kosm_host_pipelines_save(P);
   kosm_host_pipelines_stats(P, &st);
   kosm_host_pipelines_destroy(P);
   const bool ok = !early && !before && st.archived == 4;
   printf("%s: %llu in the store while a program waited%s, %llu of 4 after it\n", ok ? "PASS" : "FAIL",
          (unsigned long long)before, early ? " (it was too short)" : "", (unsigned long long)st.archived);
   return ok;
}

int
main(int argc, char **argv)
{
   if (argc != 2)
      return 2;
   @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device || ![device supportsFamily:MTLGPUFamilyMetal4])
         return 77;
      setenv("GUESTHOUSE_KOSM_BG_QOS", "utility", 1);
      P = kosm_host_pipelines_create((__bridge void *)device, "");
      if (!P)
         return 1;

      struct kosm_host_pipeline *pl = ask(true, 800);
      while (!kosm_host_pipeline_ready(pl))
         usleep(1000);
      check("large, nobody waits", kosm_host_pipeline_get(pl) != NULL, 0);
      kosm_host_pipeline_release(pl);

      pl = ask(false, 800);
      usleep(50000);
      check("small, one waits", kosm_host_pipeline_get(pl) != NULL, 0);
      kosm_host_pipeline_release(pl);

      pl = ask(true, 800);
      usleep(50000);
      check("large, one waits", kosm_host_pipeline_get(pl) != NULL, 1);
      kosm_host_pipeline_release(pl);

      /* several at once, one of which gives up: its context closes */
      pl = ask(true, 800);
      usleep(50000);
      __block _Atomic int built = 0;
      __block _Atomic bool quit = false;
      dispatch_group_t g = dispatch_group_create();
      struct kosm_host_pipeline *one = pl;
      for (unsigned i = 0; i < 4; i++) {
         kosm_host_pipeline_retain(one);
         dispatch_group_async(g, dispatch_queue_create("waiter", NULL), ^{
            if (kosm_host_pipeline_get_unless(one, i ? NULL : &quit))
               built++;
            kosm_host_pipeline_release(one);
         });
      }
      usleep(20000);
      quit = true;
      dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
      check("large, four wait and one leaves", built >= 3 && kosm_host_pipeline_get(pl) != NULL, 1);
      kosm_host_pipeline_release(pl);

      /* one who leaves takes the priority back, and the next gives it again */
      kosm_host_pipeline_test_large_ms = 400;
      pl = ask(true, 20);
      usleep(50000);
      leaves(pl);
      leaves(pl);
      check("large, two come and leave, one waits", kosm_host_pipeline_get(pl) != NULL, 3);
      kosm_host_pipeline_test_large_ms = 0;
      kosm_host_pipeline_release(pl);

      /* the compiler "crashes": built again alone, for a waiter that is there already */
      atomic_store(&kosm_host_pipeline_test_crashes, 1);
      pl = ask(true, 800);
      usleep(50000);
      check("large, done again", kosm_host_pipeline_get(pl) != NULL, 1);
      kosm_host_pipeline_release(pl);

      /* waits that come at any moment of the way to the compiler and out of it */
      bool all = true;
      for (unsigned i = 0; i < 16; i++) {
         @autoreleasepool {
            pl = ask(true, 800);
            usleep(i * i * 1000);
            all = kosm_host_pipeline_get(pl) && all;
            kosm_host_pipeline_release(pl);
         }
      }
      struct kosm_host_pipeline_stats st;
      kosm_host_pipelines_stats(P, &st);
      printf("%s: waits at any moment\n", all && !st.refused ? "PASS" : "FAIL");
      kosm_host_pipelines_destroy(P);
      return !high(device) || !crowd(device) || !store(device, argv[1]) || bad || !all || st.refused;
   }
}
