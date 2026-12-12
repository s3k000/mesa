/* SPDX-License-Identifier: MIT
 * Usage: archive STORE KERNEL [--reader] (driven by archive.py).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "kosm_host_pipeline.h"
#include <stdio.h>
#include <string.h>

static bool
render(struct kosm_host_pipelines *pipelines, id<MTLDevice> device)
{
   NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
      "vertex float4 vs(uint x [[vertex_id]]) { return float4(x,0,0,1); }"
      "fragment float4 fs() { return float4(1,0,0,1); }";
   NSError *error = nil;
   id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
   if (!lib) {
      fprintf(stderr, "render: %s\n", error.localizedDescription.UTF8String);
      return false;
   }
   MTL4LibraryFunctionDescriptor *vs = [MTL4LibraryFunctionDescriptor new];
   MTL4LibraryFunctionDescriptor *fs = [MTL4LibraryFunctionDescriptor new];
   vs.library = fs.library = lib;
   vs.name = @"vs";
   fs.name = @"fs";
   struct kosm_create_render_pipeline rec = {
      .id = 3, .vertex = 1, .fragment = 2,
      .topology_class = MTLPrimitiveTopologyClassTriangle,
      .raster_samples = 1, .rasterization = 1,
      .color_format = {MTLPixelFormatRGBA8Unorm},
   };
   struct kosm_host_pipeline *pl =
      kosm_host_pipeline_render(pipelines, &rec, (__bridge void *)vs, (__bridge void *)fs);
   bool ok = kosm_host_pipeline_get(pl) != NULL;
   kosm_host_pipeline_release(pl);
   return ok;
}

static bool
build(struct kosm_host_pipelines *pipelines, id<MTLDevice> device, const char *tag)
{
   /* Each process needs its own kernel, even when the name is stripped. */
   unsigned k = 0;
   for (const char *c = tag; *c; c++)
      k = k * 131 + (unsigned char)*c;
   NSString *source = [NSString stringWithFormat:
      @"#include <metal_stdlib>\nkernel void k(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]])"
       " { b[i] = i * %uu + %uu; }\n", k | 1, k];
   NSError *error = nil;
   id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
   if (!lib) {
      fprintf(stderr, "%s: %s\n", tag, error.localizedDescription.UTF8String);
      return false;
   }
   MTL4LibraryFunctionDescriptor *fn = [MTL4LibraryFunctionDescriptor new];
   fn.library = lib;
   fn.name = @"k";
   struct kosm_create_compute_pipeline rec = {0};
   struct kosm_host_pipeline *pl = kosm_host_pipeline_compute(pipelines, &rec, (__bridge void *)fn);
   if (!pl)
      return false;
   bool ok = kosm_host_pipeline_get(pl) != NULL;
   kosm_host_pipeline_release(pl);
   return ok;
}

int
main(int argc, char **argv)
{
   @autoreleasepool {
      if (argc != 3 && !(argc == 4 && !strcmp(argv[3], "--reader")))
         return 2;
      if (@available(macOS 26.0, *)) {
         id<MTLDevice> device = MTLCreateSystemDefaultDevice();
         if (!device || ![device supportsFamily:MTLGPUFamilyMetal4])
            return 77;
         struct kosm_host_pipelines *p = kosm_host_pipelines_create((__bridge void *)device, argv[1]);
         if (!p)
            return 1;

         /* Compiling a known hit waits for the asynchronous store open.
          * Halt on stdin until the other process has evicted a generation. */
         bool ok = true;
         if (argc == 4) {
            ok = build(p, device, "seed0");
            if (ok) {
               puts("ready");
               fflush(stdout);
               ok = getchar() == 'g';
            }
         }
         if (ok)
            ok = !strcmp(argv[2], "render") ? render(p, device) : build(p, device, argv[2]);
         kosm_host_pipelines_save(p);
         struct kosm_host_pipeline_stats st;
         kosm_host_pipelines_stats(p, &st);
         kosm_host_pipelines_destroy(p);
         printf("%llu %llu\n", (unsigned long long)st.archive_hits, (unsigned long long)st.archived);
         return ok && !st.refused ? 0 : 1;
      }
      return 77;
   }
}
