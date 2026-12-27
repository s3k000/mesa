/* SPDX-License-Identifier: MIT
 * Usage: waits  (compiles only; Metal 4, no guest, no Xcode; README.md)
 *
 * Who waits for a large kernel raises the thread that builds it, once, and only then.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "kosm_host_pipeline.h"
#include <stdatomic.h>
#include <stdio.h>
#include <unistd.h>

extern _Atomic uint32_t kosm_host_pipeline_test_crashes;

static struct kosm_host_pipelines *P;
static int bad;

/* A kernel that takes some tenths of a second, unlike all before. A library counts as large by the
 * bytes the guest sent, so that spaces make it one. */
static struct kosm_host_pipeline *
ask(bool large)
{
   static unsigned number;
   NSMutableString *s = [NSMutableString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void k(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { uint x = i, y = %uu;\n",
      arc4random()];
   for (unsigned i = 0; i < 1500; i++)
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

int
main(void)
{
   @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device || ![device supportsFamily:MTLGPUFamilyMetal4])
         return 77;
      setenv("GUESTHOUSE_KOSM_BG_QOS", "utility", 1);
      P = kosm_host_pipelines_create((__bridge void *)device, "");
      if (!P)
         return 1;

      struct kosm_host_pipeline *pl = ask(true);
      while (!kosm_host_pipeline_ready(pl))
         usleep(1000);
      check("large, nobody waits", kosm_host_pipeline_get(pl) != NULL, 0);
      kosm_host_pipeline_release(pl);

      pl = ask(false);
      usleep(50000);
      check("small, one waits", kosm_host_pipeline_get(pl) != NULL, 0);
      kosm_host_pipeline_release(pl);

      pl = ask(true);
      usleep(50000);
      check("large, one waits", kosm_host_pipeline_get(pl) != NULL, 1);
      kosm_host_pipeline_release(pl);

      /* several at once, one of which gives up: its context closes */
      pl = ask(true);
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

      /* the compiler "crashes": built again alone, for a waiter that is there already */
      atomic_store(&kosm_host_pipeline_test_crashes, 1);
      pl = ask(true);
      usleep(50000);
      check("large, done again", kosm_host_pipeline_get(pl) != NULL, 1);
      kosm_host_pipeline_release(pl);

      /* waits that come at any moment of the way to the compiler and out of it */
      bool all = true;
      for (unsigned i = 0; i < 24; i++) {
         @autoreleasepool {
            pl = ask(true);
            usleep(i * i * 700);
            all = kosm_host_pipeline_get(pl) && all;
            kosm_host_pipeline_release(pl);
         }
      }
      struct kosm_host_pipeline_stats st;
      kosm_host_pipelines_stats(P, &st);
      printf("%s: waits at any moment\n", all && !st.refused ? "PASS" : "FAIL");
      kosm_host_pipelines_destroy(P);
      return bad || !all || st.refused;
   }
}
