/* SPDX-License-Identifier: MIT
 * Usage: waits DIR [raise|crowd|store|end|queue]  (compiles only; Metal 4, no guest, no Xcode; README.md)
 *
 * Who waits for a large kernel raises the thread that builds it, once, and only then. The store
 * gets on while somebody waits, and its queue has room for large kernels.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "kosm_host_pipeline.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

extern _Atomic uint32_t kosm_host_pipeline_test_crashes;
extern _Atomic uint32_t kosm_host_pipeline_test_hold_ms;
extern _Atomic uint32_t kosm_host_pipeline_test_large_ms, kosm_host_pipeline_test_archive_ms;
extern _Atomic uint32_t kosm_host_pipeline_save_ms;
extern _Atomic uint64_t kosm_host_pipeline_archive_bytes;

static struct kosm_host_pipelines *P;
static int bad;
static NSMutableArray *asked; /* the functions of all pipelines, for one who wants to ask again */

/* A kernel that takes some tenths of a second, unlike all before. A library counts as large by the
 * bytes the guest sent, so that spaces make it one. */
static struct kosm_host_pipeline *
ask_as(bool large, unsigned length, uint32_t arg)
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
   [asked addObject:fn];
   struct kosm_create_compute_pipeline cp = {.hdr = arg << 16};
   return kosm_host_pipeline_compute(P, &cp, (__bridge void *)fn);
}

static struct kosm_host_pipeline *
ask(bool large, unsigned length)
{
   return ask_as(large, length, 0);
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

/* A guest that is told waits itself. So its large kernels have the high priority from the start,
 * unless they are for later: those are raised like the others. */
static bool
told(id<MTLDevice> device)
{
   P = kosm_host_pipelines_create((__bridge void *)device, "");
   const struct { bool large; uint32_t arg, soon, raised; const char *what; } t[] = {
      {true, KOSM_CP_TELL, 1, 0, "large"},
      {true, KOSM_CP_TELL | KOSM_CP_LATER, 1, 1, "large, for later"},
      {false, KOSM_CP_TELL, 1, 1, "small"},
      {true, 0, 1, 2, "large, unasked"},
   };
   bool all = true;
   for (unsigned i = 0; i < 4; i++) {
      struct kosm_host_pipeline *pl = ask_as(t[i].large, 800, t[i].arg);
      usleep(50000);
      const bool built = kosm_host_pipeline_get(pl) != NULL;
      struct kosm_host_pipeline_stats st;
      kosm_host_pipelines_stats(P, &st);
      const bool ok = built && st.soon == t[i].soon && st.raised == t[i].raised;
      printf("%s: told of, %s: %llu high from the start, %llu raised so far\n", ok ? "PASS" : "FAIL", t[i].what,
             (unsigned long long)st.soon, (unsigned long long)st.raised);
      all = all && ok;
      kosm_host_pipeline_release(pl);
   }
   kosm_host_pipelines_destroy(P);
   return all;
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

static struct kosm_host_pipelines *
with_store(id<MTLDevice> device, const char *dir, NSString *name)
{
   return kosm_host_pipelines_create((__bridge void *)device,
                                     [@(dir) stringByAppendingPathComponent:name].UTF8String);
}

/* A program waits for a kernel that takes long. What is built meanwhile gets into the store and
 * onto the disk, though the burst has not ended. */
static bool
burst(id<MTLDevice> device, const char *dir)
{
   P = with_store(device, dir, @"burst.mtl4archive");
   kosm_host_pipeline_save_ms = 100;
   kosm_host_pipeline_test_hold_ms = 4000;
   struct kosm_host_pipeline *slow = ask(true, 20);
   dispatch_group_t g = dispatch_group_create();
   dispatch_group_async(g, dispatch_queue_create("waiter", NULL), ^{ kosm_host_pipeline_get(slow); });
   usleep(300000);
   kosm_host_pipeline_test_hold_ms = 0;
   for (unsigned i = 0; i < 4; i++) {
      struct kosm_host_pipeline *pl = ask(i == 3, 20);
      kosm_host_pipeline_get(pl); /* ahead of the queue, which the slow one may hold up */
      kosm_host_pipeline_release(pl);
      usleep(100000);
   }
   struct kosm_host_pipeline_stats st;
   kosm_host_pipelines_stats(P, &st);
   const bool early = kosm_host_pipeline_ready(slow);
   dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
   kosm_host_pipeline_release(slow);
   kosm_host_pipelines_destroy(P);
   kosm_host_pipeline_save_ms = 30000;
   const bool ok = !early && st.archived >= 3 && st.saves;
   printf("%s: %llu of 4 in the store and %llu saves while a program waited%s\n", ok ? "PASS" : "FAIL",
          (unsigned long long)st.archived, (unsigned long long)st.saves, early ? " (it was too short)" : "");
   return ok;
}

/* The archiver is slow. Of what comes while it has its first pipeline, its queue takes no more
 * small ones, but large ones, up to so many bytes. */
static bool
queue(id<MTLDevice> device, const char *dir, NSString *name, uint64_t bytes, unsigned large, unsigned want)
{
   setenv("GUESTHOUSE_KOSM_ARCHIVE_QUEUE_MAX", "1", 1);
   P = with_store(device, dir, name);
   const uint64_t usual = kosm_host_pipeline_archive_bytes;
   kosm_host_pipeline_archive_bytes = bytes ? bytes : usual;
   kosm_host_pipeline_test_archive_ms = 1500;
   for (unsigned i = 0; i < 4 + large; i++) {
      struct kosm_host_pipeline *pl = ask(i >= 4, 20);
      kosm_host_pipeline_get(pl);
      kosm_host_pipeline_release(pl);
   }
   kosm_host_pipeline_test_archive_ms = 0;
   kosm_host_pipelines_save(P);
   struct kosm_host_pipeline_stats st;
   kosm_host_pipelines_stats(P, &st);
   kosm_host_pipelines_destroy(P);
   kosm_host_pipeline_archive_bytes = usual;
   const bool ok = st.archived == want;
   printf("%s: a slow archiver took %llu of 4 small and %u large ones, %u wanted\n", ok ? "PASS" : "FAIL",
          (unsigned long long)st.archived, large, want);
   return ok;
}

/* Seventy large kernels are waited for while the compiler is kept for one that crashed, and all
 * who waited leave before it is free. Then nobody waits for them, and they have no places. */
static bool
left(id<MTLDevice> device)
{
   enum { MANY = 70 };
   P = kosm_host_pipelines_create((__bridge void *)device, "");
   struct kosm_host_pipeline_stats st;
   atomic_store(&kosm_host_pipeline_test_crashes, 1);
   kosm_host_pipeline_test_large_ms = 1500;
   struct kosm_host_pipeline *first = ask(true, 2), *pl[MANY];
   do {
      usleep(10000);
      kosm_host_pipelines_stats(P, &st);
   } while (!st.again);
   for (unsigned i = 0; i < MANY; i++)
      pl[i] = ask(true, 2);
   __block _Atomic bool quit = false;
   dispatch_group_t g = dispatch_group_create();
   for (unsigned i = 0; i < MANY; i++) {
      struct kosm_host_pipeline *one = pl[i];
      dispatch_group_enter(g);
      NSThread *t = [[NSThread alloc] initWithBlock:^{
         kosm_host_pipeline_get_unless(one, &quit);
         dispatch_group_leave(g);
      }];
      [t start];
   }
   usleep(200000);
   quit = true;
   dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
   const bool kept = !kosm_host_pipeline_ready(first);
   while (!kosm_host_pipeline_ready(first))
      usleep(10000);
   usleep(200000);
   dispatch_semaphore_t ran = dispatch_semaphore_create(0);
   dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ dispatch_semaphore_signal(ran); });
   const bool queues = !dispatch_semaphore_wait(ran, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC));
   kosm_host_pipeline_test_large_ms = 0;
   bool built = kosm_host_pipeline_get(first) != NULL;
   kosm_host_pipeline_release(first);
   for (unsigned i = 0; i < MANY; i++) {
      built = kosm_host_pipeline_get(pl[i]) && built;
      kosm_host_pipeline_release(pl[i]);
   }
   kosm_host_pipelines_destroy(P);
   const bool ok = kept && queues && built;
   printf("%s: %u large ones nobody waits for any more, %s\n", ok ? "PASS" : "FAIL", MANY,
          !kept ? "but the compiler was free too early" : !built ? "not all are built" :
          queues ? "and the queues go on" : "and no thread is left for others");
   return ok;
}

/* The queue has begun with a large kernel, but the compiler has not got it yet, when somebody
 * comes to wait for it: it is to go there at the high priority, as nothing raises it later. */
static bool
between(id<MTLDevice> device)
{
   P = kosm_host_pipelines_create((__bridge void *)device, "");
   kosm_host_pipeline_test_hold_ms = 400;
   struct kosm_host_pipeline *pl = ask(true, 20);
   usleep(150000);
   const bool built = kosm_host_pipeline_get(pl) != NULL;
   kosm_host_pipeline_test_hold_ms = 0;
   struct kosm_host_pipeline_stats st;
   kosm_host_pipelines_stats(P, &st);
   kosm_host_pipeline_release(pl);
   kosm_host_pipelines_destroy(P);
   const bool ok = built && st.hurried + st.raised == 1;
   printf("%s: large, waited for on its way to the compiler: %llu hurried, %llu raised, 1 of both wanted\n",
          ok ? "PASS" : "FAIL", (unsigned long long)st.hurried, (unsigned long long)st.raised);
   return ok;
}

static NSUInteger
files(const char *dir, NSString *name)
{
   NSUInteger n = 0;
   for (NSString *f in [[NSFileManager defaultManager] enumeratorAtPath:[@(dir) stringByAppendingPathComponent:name]])
      n += [f.pathExtension isEqual:@"mtl4archive"];
   return n;
}

/* One pipeline is ready, and nothing more happens but a build that takes long. */
static bool
quiet(id<MTLDevice> device, const char *dir)
{
   P = with_store(device, dir, @"quiet.mtl4archive");
   kosm_host_pipeline_save_ms = 300;
   kosm_host_pipeline_test_hold_ms = 3000;
   struct kosm_host_pipeline *slow = ask(true, 20);
   usleep(100000);
   kosm_host_pipeline_test_hold_ms = 0;
   struct kosm_host_pipeline *pl = ask(false, 20);
   kosm_host_pipeline_get(pl);
   kosm_host_pipeline_release(pl);
   usleep(1500000);
   const bool early = kosm_host_pipeline_ready(slow);
   const NSUInteger n = files(dir, @"quiet");
   kosm_host_pipeline_release(slow);
   kosm_host_pipelines_destroy(P);
   kosm_host_pipeline_save_ms = 30000;
   const bool ok = !early && n == 1;
   printf("%s: %lu saves of 1 while only a long build goes on%s\n", ok ? "PASS" : "FAIL", (unsigned long)n,
          early ? " (it was too short)" : "");
   return ok;
}

/* The helper ends while a build takes long, and the archiver has much to do still. What it has goes
 * onto the disk at once, as the helper may be killed, and in the end nothing is missing. */
static bool
ending(id<MTLDevice> device, const char *dir)
{
   enum { MANY = 8 };
   P = with_store(device, dir, @"ending.mtl4archive");
   kosm_host_pipeline_test_hold_ms = 5000;
   struct kosm_host_pipeline *slow = ask(true, 20);
   usleep(100000);
   kosm_host_pipeline_test_hold_ms = 0;
   kosm_host_pipeline_test_archive_ms = 200;
   asked = [NSMutableArray array];
   for (unsigned i = 0; i < MANY; i++) {
      struct kosm_host_pipeline *pl = ask(false, 20);
      kosm_host_pipeline_get(pl);
      kosm_host_pipeline_release(pl);
   }
   NSArray *fns = asked;
   asked = nil;
   kosm_host_pipeline_release(slow);
   dispatch_semaphore_t ended = dispatch_semaphore_create(0);
   struct kosm_host_pipelines *p = P;
   [NSThread detachNewThreadWithBlock:^{
      kosm_host_pipelines_destroy(p);
      dispatch_semaphore_signal(ended);
   }];
   const bool early = !dispatch_semaphore_wait(ended, dispatch_time(DISPATCH_TIME_NOW, 1200 * NSEC_PER_MSEC));
   const NSUInteger n = files(dir, @"ending");
   if (!early)
      dispatch_semaphore_wait(ended, DISPATCH_TIME_FOREVER);
   kosm_host_pipeline_test_archive_ms = 0;
   P = with_store(device, dir, @"ending.mtl4archive");
   for (id fn in fns) {
      struct kosm_create_compute_pipeline cp = {0};
      struct kosm_host_pipeline *pl = kosm_host_pipeline_compute(P, &cp, (__bridge void *)fn);
      kosm_host_pipeline_get(pl);
      kosm_host_pipeline_release(pl);
   }
   kosm_host_pipelines_save(P);
   struct kosm_host_pipeline_stats st;
   kosm_host_pipelines_stats(P, &st);
   kosm_host_pipelines_destroy(P);
   const bool ok = !early && n && st.archive_hits == MANY;
   printf("%s: %lu saves within 1.2 s of the end, %llu of %u found again after it%s\n", ok ? "PASS" : "FAIL",
          (unsigned long)n, (unsigned long long)st.archive_hits, MANY, early ? " (it was too short)" : "");
   return ok;
}

/* Until the archiver, which runs at background on a Mac that may be busy, has had so many
 * pipelines and tried so many saves; at most 8 s. */
static struct kosm_host_pipeline_stats
archiver_at(uint64_t archived, uint64_t tries)
{
   struct kosm_host_pipeline_stats st;
   for (unsigned i = 0; i < 800; i++) {
      kosm_host_pipelines_stats(P, &st);
      if (st.archived >= archived && st.saves + st.saves_failed >= tries)
         break;
      usleep(10000);
   }
   return st;
}

/* The store cannot be written for a while. That is tried once, as the archiver has nothing any
 * more after it, and what comes later is saved again. */
static bool
refused(id<MTLDevice> device, const char *dir)
{
   P = with_store(device, dir, @"refused.mtl4archive");
   kosm_host_pipeline_save_ms = 100;
   kosm_host_pipeline_test_hold_ms = 12000; /* a build under way, so that only the timer saves */
   struct kosm_host_pipeline *slow = ask(true, 20);
   usleep(100000);
   kosm_host_pipeline_test_hold_ms = 0;
   NSString *root = [@(dir) stringByAppendingPathComponent:@"refused"];
   NSFileManager *fm = [NSFileManager defaultManager];
   NSString *store = [root stringByAppendingPathComponent:[fm contentsOfDirectoryAtPath:root error:nil].firstObject];
   struct kosm_host_pipeline_stats st[2];
   for (unsigned i = 0; i < 2; i++) {
      chmod(store.fileSystemRepresentation, i ? 0700 : 0500);
      struct kosm_host_pipeline *pl = ask(false, 20);
      kosm_host_pipeline_get(pl);
      kosm_host_pipeline_release(pl);
      archiver_at(i + 1, i + 1);
      usleep(600000); /* for a try too many */
      kosm_host_pipelines_stats(P, &st[i]);
   }
   const bool early = kosm_host_pipeline_ready(slow);
   kosm_host_pipeline_release(slow);
   kosm_host_pipelines_destroy(P);
   kosm_host_pipeline_save_ms = 30000;
   const bool ok = !early && !st[0].saves && st[0].saves_failed == 1 && st[1].saves == 1 && st[1].saves_failed == 1;
   printf("%s: a store that cannot be written: %llu tries of 1 failed, then %llu saves of 1%s\n", ok ? "PASS" : "FAIL",
          (unsigned long long)st[0].saves_failed, (unsigned long long)st[1].saves, early ? " (it was too short)" : "");
   return ok;
}

/* The helper is told to end when there is nothing to save. A pipeline is ready after that, and a
 * long build goes on: it is saved before that, too. */
static bool
after_all(id<MTLDevice> device, const char *dir)
{
   P = with_store(device, dir, @"after.mtl4archive");
   kosm_host_pipeline_test_hold_ms = 6000;
   struct kosm_host_pipeline *slow = ask(true, 20);
   usleep(100000);
   kosm_host_pipeline_test_hold_ms = 0;
   kosm_host_pipelines_stopping(P);
   usleep(100000);
   struct kosm_host_pipeline *pl = ask(false, 20);
   kosm_host_pipeline_get(pl);
   kosm_host_pipeline_release(pl);
   archiver_at(1, 0);
   kosm_host_pipeline_release(slow);
   dispatch_semaphore_t ended = dispatch_semaphore_create(0);
   struct kosm_host_pipelines *p = P;
   [NSThread detachNewThreadWithBlock:^{
      kosm_host_pipelines_destroy(p);
      dispatch_semaphore_signal(ended);
   }];
   const bool early = !dispatch_semaphore_wait(ended, dispatch_time(DISPATCH_TIME_NOW, 1000 * NSEC_PER_MSEC));
   const NSUInteger n = files(dir, @"after");
   if (!early)
      dispatch_semaphore_wait(ended, DISPATCH_TIME_FOREVER);
   const bool ok = !early && n == 1;
   printf("%s: %lu saves of 1 for a pipeline that was ready after the end began%s\n", ok ? "PASS" : "FAIL",
          (unsigned long)n, early ? " (it was too short)" : "");
   return ok;
}

/* Who waits for a large kernel raises it. */
static bool
raises(id<MTLDevice> device)
{
   P = kosm_host_pipelines_create((__bridge void *)device, "");
   if (!P)
      return false;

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
   return !bad && all && !st.refused;
}

int
main(int argc, char **argv)
{
   if (argc != 2 && argc != 3)
      return 2;
   @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device || ![device supportsFamily:MTLGPUFamilyMetal4])
         return 77;
      setenv("GUESTHOUSE_KOSM_BG_QOS", "utility", 1);
      const char *dir = argv[1], *part = argc == 3 ? argv[2] : NULL;
      bool ok = true;
      if (!part || !strcmp(part, "raise"))
         for (unsigned i = 0; i < 4; i++)
            ok = (bool (*[])(id<MTLDevice>)){raises, high, told, between}[i](device) && ok;
      if (!part || !strcmp(part, "crowd"))
         for (unsigned i = 0; i < 2; i++)
            ok = (bool (*[])(id<MTLDevice>)){crowd, left}[i](device) && ok;
      if (!part || !strcmp(part, "store"))
         for (unsigned i = 0; i < 2; i++)
            ok = (bool (*[])(id<MTLDevice>, const char *)){burst, quiet}[i](device, dir) && ok;
      if (!part || !strcmp(part, "end"))
         for (unsigned i = 0; i < 3; i++)
            ok = (bool (*[])(id<MTLDevice>, const char *)){ending, after_all, refused}[i](device, dir) && ok;
      if (!part || !strcmp(part, "queue")) { /* last: it changes the queue's length */
         ok = queue(device, dir, @"queue.mtl4archive", 0, 2, 3) && ok;
         ok = queue(device, dir, @"bytes.mtl4archive", 700 << 10, 3, 3) && ok;
      }
      return !ok;
   }
}
