/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host: the Metal calls the helper needs that this tree's upstream
 * bridge/ *.m files do not have (PROTOCOL.md section 12): a buffer over
 * guest memory without a copy, textures from a record (private, or linear
 * over a region's buffer) without KosmicKrisp's image layout, MSL libraries
 * from a helper copy, depth and stencil store actions, shared-event
 * listeners, the caps and the clock. Built without ARC, as the .m files.
 */
#include "kosm_host_priv.h"

#include <mach/mach_time.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

/* ------------------------------------------------------------------------
 * Formats the helper takes. Anything else is refused (KOSM_ERR_RANGE).
 * ------------------------------------------------------------------------ */

#define F(fmt, b, c) {(uint16_t)MTLPixelFormat##fmt, b, KH_FMT_##c}
static const struct kh_format formats[] = {
   F(A8Unorm, 1, FLOAT), F(R8Unorm, 1, FLOAT), F(R8Unorm_sRGB, 1, FLOAT),
   F(R8Snorm, 1, FLOAT), F(R8Uint, 1, UINT), F(R8Sint, 1, SINT),
   F(R16Unorm, 2, FLOAT), F(R16Snorm, 2, FLOAT), F(R16Uint, 2, UINT),
   F(R16Sint, 2, SINT), F(R16Float, 2, FLOAT), F(RG8Unorm, 2, FLOAT),
   F(RG8Unorm_sRGB, 2, FLOAT), F(RG8Snorm, 2, FLOAT), F(RG8Uint, 2, UINT),
   F(RG8Sint, 2, SINT), F(B5G6R5Unorm, 2, FLOAT), F(A1BGR5Unorm, 2, FLOAT),
   F(ABGR4Unorm, 2, FLOAT), F(BGR5A1Unorm, 2, FLOAT),
   F(R32Uint, 4, UINT), F(R32Sint, 4, SINT), F(R32Float, 4, FLOAT),
   F(RG16Unorm, 4, FLOAT), F(RG16Snorm, 4, FLOAT), F(RG16Uint, 4, UINT),
   F(RG16Sint, 4, SINT), F(RG16Float, 4, FLOAT), F(RGBA8Unorm, 4, FLOAT),
   F(RGBA8Unorm_sRGB, 4, FLOAT), F(RGBA8Snorm, 4, FLOAT),
   F(RGBA8Uint, 4, UINT), F(RGBA8Sint, 4, SINT), F(BGRA8Unorm, 4, FLOAT),
   F(BGRA8Unorm_sRGB, 4, FLOAT), F(RGB10A2Unorm, 4, FLOAT),
   F(RGB10A2Uint, 4, UINT), F(RG11B10Float, 4, FLOAT),
   F(RGB9E5Float, 4, FLOAT), F(BGR10A2Unorm, 4, FLOAT),
   F(RG32Uint, 8, UINT), F(RG32Sint, 8, SINT), F(RG32Float, 8, FLOAT),
   F(RGBA16Unorm, 8, FLOAT), F(RGBA16Snorm, 8, FLOAT),
   F(RGBA16Uint, 8, UINT), F(RGBA16Sint, 8, SINT), F(RGBA16Float, 8, FLOAT),
   F(RGBA32Uint, 16, UINT), F(RGBA32Sint, 16, SINT),
   F(RGBA32Float, 16, FLOAT),
   F(BC1_RGBA, 0, FLOAT), F(BC1_RGBA_sRGB, 0, FLOAT), F(BC2_RGBA, 0, FLOAT),
   F(BC2_RGBA_sRGB, 0, FLOAT), F(BC3_RGBA, 0, FLOAT),
   F(BC3_RGBA_sRGB, 0, FLOAT), F(BC4_RUnorm, 0, FLOAT),
   F(BC4_RSnorm, 0, FLOAT), F(BC5_RGUnorm, 0, FLOAT),
   F(BC5_RGSnorm, 0, FLOAT), F(BC6H_RGBFloat, 0, FLOAT),
   F(BC6H_RGBUfloat, 0, FLOAT), F(BC7_RGBAUnorm, 0, FLOAT),
   F(BC7_RGBAUnorm_sRGB, 0, FLOAT),
   F(EAC_R11Unorm, 0, FLOAT), F(EAC_R11Snorm, 0, FLOAT),
   F(EAC_RG11Unorm, 0, FLOAT), F(EAC_RG11Snorm, 0, FLOAT),
   F(EAC_RGBA8, 0, FLOAT), F(EAC_RGBA8_sRGB, 0, FLOAT),
   F(ETC2_RGB8, 0, FLOAT), F(ETC2_RGB8_sRGB, 0, FLOAT),
   F(ETC2_RGB8A1, 0, FLOAT), F(ETC2_RGB8A1_sRGB, 0, FLOAT),
#define ASTC(n) F(ASTC_##n##_sRGB, 0, FLOAT), F(ASTC_##n##_LDR, 0, FLOAT), \
                F(ASTC_##n##_HDR, 0, FLOAT)
   ASTC(4x4), ASTC(5x4), ASTC(5x5), ASTC(6x5), ASTC(6x6), ASTC(8x5),
   ASTC(8x6), ASTC(8x8), ASTC(10x5), ASTC(10x6), ASTC(10x8), ASTC(10x10),
   ASTC(12x10), ASTC(12x12),
#undef ASTC
   F(Depth16Unorm, 2, DEPTH), F(Depth32Float, 4, DEPTH),
   F(Stencil8, 1, STENCIL), F(Depth32Float_Stencil8, 0, DS),
   F(X32_Stencil8, 0, STENCIL),
};
#undef F

static const struct kh_format *by_format[KOSM_PIXEL_FORMATS];

static void
formats_init(void)
{
   static dispatch_once_t once;
   dispatch_once(&once, ^{
      for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
         if (formats[i].mtl < KOSM_PIXEL_FORMATS)
            by_format[formats[i].mtl] = &formats[i];
   });
}

const struct kh_format *
kh_format(uint32_t mtl_format)
{
   formats_init();
   return mtl_format < KOSM_PIXEL_FORMATS ? by_format[mtl_format] : NULL;
}

/* ------------------------------------------------------------------------
 * Caps and clock
 * ------------------------------------------------------------------------ */

/* MTLGPUFamilyApple1 is 1; 0 for a GPU of no Apple family */
static uint32_t
apple_family(id<MTLDevice> dev)
{
   uint32_t family = 0;
   for (uint32_t f = MTLGPUFamilyApple1; f <= MTLGPUFamilyApple1 + 20; f++)
      if ([dev supportsFamily:(MTLGPUFamily)f])
         family = f - MTLGPUFamilyApple1 + 1;
   return family;
}

bool
kh_x_rt_offered(void *device)
{
   id<MTLDevice> dev = (id<MTLDevice>)device;
   return kh_rt_policy(getenv("KK_KOSM_RAY_QUERY"), apple_family(dev), dev.supportsRaytracing);
}

void
kh_x_fill_caps(void *device, struct kosm_caps *caps)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      formats_init();
      strncpy(caps->name, dev.name.UTF8String ?: "", sizeof(caps->name) - 1);
      NSString *arch = dev.architecture.name;
      strncpy(caps->architecture, arch.UTF8String ?: "",
              sizeof(caps->architecture) - 1);
      caps->registry_id = dev.registryID;
      caps->max_buffer_length = dev.maxBufferLength;
      caps->recommended_working_set = dev.recommendedMaxWorkingSetSize;
      uint64_t qtf = [dev queryTimestampFrequency];
      if (!qtf) {
         mach_timebase_info_data_t tb;
         mach_timebase_info(&tb);
         qtf = 1000000000ull * tb.denom / tb.numer;
      }
      caps->timestamp_frequency = qtf;
      caps->apple_family = apple_family(dev);
      MTLSize t = dev.maxThreadsPerThreadgroup;
      caps->max_threads_per_group[0] = (uint32_t)t.width;
      caps->max_threads_per_group[1] = (uint32_t)t.height;
      caps->max_threads_per_group[2] = (uint32_t)t.depth;
      caps->max_threadgroup_memory = (uint32_t)dev.maxThreadgroupMemoryLength;
      caps->max_argument_sampler_count =
         (uint32_t)dev.maxArgumentBufferSamplerCount;
      /* Sample counts Metal takes for every format Kosmodrom's Vulkan offers
       * multisampled (the M5 takes 1, 2, 4 and 8 for each, checked with
       * the validation layer). The 56 GPU restarts once seen in 4-sample
       * passes came from the pass's raster sample count (fixed in
       * render_begin); after it the renderpass group ran with 2 and 4
       * samples without a restart and as PVG, and the multisample group's
       * 8-sample cases ran without one too. So 2, 4 and 8 are offered;
       * GUESTHOUSE_KOSM_MSAA=0 offers one only, GUESTHOUSE_KOSM_SAMPLES8=0
       * up to 4. */
      const char *ms = getenv("GUESTHOUSE_KOSM_MSAA");
      const char *s8 = getenv("GUESTHOUSE_KOSM_SAMPLES8");
      const uint32_t top = ms && ms[0] == '0' ? 1 : s8 && s8[0] == '0' ? 4 : 8;
      caps->sample_counts = 0;
      for (uint32_t s = 1; s <= top; s *= 2)
         if ([dev supportsTextureSampleCount:s])
            caps->sample_counts |= 1u << s;
      caps->features = KOSM_FEATURE_PRIVATE_TEXTURES | KOSM_FEATURE_METALLIB |
                       KOSM_FEATURE_MSL | KOSM_FEATURE_SURFACE_RGBA8 |
                       KOSM_FEATURE_SURFACE_TEXTURE_WIDTH |
                       KOSM_FEATURE_TIMESTAMPS;
      if (kh_mesh_policy(getenv("KK_KOSM_MESH")))
         caps->features |= KOSM_FEATURE_MESH | KOSM_FEATURE_MESH_RANGE;
      if (kh_x_multi_supported(dev))
         caps->features |= KOSM_FEATURE_MULTI_DRAW;
      if (kh_x_rt_offered(dev)) {
         caps->features |= KOSM_FEATURE_RAY_QUERY;
         /* for either version's structures: it stays without RT_V2 */
         if (dev.supportsRaytracingFromRender)
            caps->features2 |= KOSM_FEATURE2_RT_RENDER;
      }
      if (dev.supportsBCTextureCompression)
         caps->features |= KOSM_FEATURE_BC | KOSM_FEATURE_BC_3D;
      if (dev.supports32BitFloatFiltering)
         caps->features |= KOSM_FEATURE_FLOAT32_FILTERING;
      /* ETC2, EAC and ASTC (LDR and HDR) are Apple GPU formats; every
       * Apple silicon Mac's GPU is Apple7 or later */
      if ([dev supportsFamily:MTLGPUFamilyApple2])
         caps->features |= KOSM_FEATURE_ETC2;
      if ([dev supportsFamily:MTLGPUFamilyApple6])
         caps->features |= KOSM_FEATURE_ASTC;
      /* Allow the local bridge experiment separately from published Vulkan
       * features; older runtimes and ordinary helper launches keep this off. */
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260400
      const char *sparse = getenv("GUESTHOUSE_KOSM_SPARSE_BUFFER_TEST");
      if (@available(macOS 26.4, *)) {
         if (sparse && strcmp(sparse, "1") == 0 && dev.supportsPlacementSparse &&
             [dev sparseTileSizeInBytesForSparsePageSize:MTLSparsePageSize16] == KOSM_SPARSE_PAGE)
            caps->features |= KOSM_FEATURE_SPARSE_BUFFER_BIND;
      }
#endif
      caps->sparse_tile_bytes = 0;
      if (kh_x_tiles_supported(dev)) {
         caps->features2 |= KOSM_FEATURE2_TILES;
         caps->sparse_tile_bytes = KOSM_TILE_BYTES;
      }
      caps->buffer_align = 256;
      caps->region_align = KOSM_HOST_PAGE;
      caps->max_region_size = 0xffffffffu - KOSM_HOST_PAGE + 1;
      NSOperatingSystemVersion v = NSProcessInfo.processInfo.operatingSystemVersion;
      caps->os_version = (uint32_t)(v.majorVersion << 16 | v.minorVersion << 8 |
                                    v.patchVersion);
      memset(caps->linear_align_log2, 0xff, sizeof(caps->linear_align_log2));
      for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++) {
         const struct kh_format *f = &formats[i];
         if (!f->bytes || f->cls >= KH_FMT_DEPTH)
            continue;
         NSUInteger a = [dev minimumLinearTextureAlignmentForPixelFormat:
                                (MTLPixelFormat)f->mtl];
         if (a && !(a & (a - 1)))
            caps->linear_align_log2[f->mtl] = (uint8_t)__builtin_ctzll(a);
      }
   }
}

/* An owned surface is a shared buffer used as a linear render target by
 * the guest and sampled by the exporter. Probe both uses before offering it. */
uint32_t
kh_x_owned_align(void *device, uint32_t format, uint8_t align_log2)
{
   if (align_log2 > 17) /* maximum wire row is 16384 eight-byte pixels */
      return 0;
   uint32_t align = 1u << align_log2;
   NSUInteger pitch = MAX(align, 8u);
   id<MTLBuffer> buffer = [(id<MTLDevice>)device newBufferWithLength:pitch
                                                           options:MTLResourceStorageModeShared];
   id<MTLTexture> texture = nil;
   @try {
      MTLTextureDescriptor *d =
         [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)format
                                                            width:1 height:1 mipmapped:NO];
      d.storageMode = MTLStorageModeShared;
      d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      texture = [buffer newTextureWithDescriptor:d offset:0 bytesPerRow:pitch];
   } @catch (id thrown) {
      texture = nil;
   }
   uint32_t result = texture ? align : 0;
   [texture release];
   [buffer release];
   return result;
}

void
kh_x_clock(void *device, struct kosm_device_page *dp, int64_t counter_offset)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTLTimestamp cpu = 0, gpu = 0;
      [dev sampleTimestamps:&cpu gpuTimestamp:&gpu];
      mach_timebase_info_data_t tb;
      mach_timebase_info(&tb);
      uint64_t ts_freq = dp->caps.timestamp_frequency;
      _Atomic uint32_t *seq = (_Atomic uint32_t *)&dp->clock_seq;
      uint32_t odd = atomic_load_explicit(seq, memory_order_relaxed) | 1u;
      atomic_store_explicit(seq, odd, memory_order_relaxed);
      atomic_thread_fence(memory_order_release);
      atomic_store_explicit((_Atomic uint64_t *)&dp->host_counter,
                            mach_absolute_time(), memory_order_relaxed);
      atomic_store_explicit(
         (_Atomic uint64_t *)&dp->gpu_ts,
         ts_freq ? (uint64_t)((__uint128_t)gpu * ts_freq / 1000000000ull) : gpu,
         memory_order_relaxed);
      atomic_store_explicit((_Atomic int64_t *)&dp->counter_offset,
                            counter_offset, memory_order_relaxed);
      atomic_store_explicit((_Atomic uint64_t *)&dp->counter_frequency,
                            1000000000ull * tb.denom / tb.numer,
                            memory_order_relaxed);
      atomic_store_explicit(seq, odd + 1u, memory_order_release);
   }
}

uint64_t
kh_x_allocated(void *device)
{
   return ((id<MTLDevice>)device).currentAllocatedSize;
}

/* ------------------------------------------------------------------------
 * Memory and textures
 * ------------------------------------------------------------------------ */

void *
kh_x_buffer_nocopy(void *device, void *ptr, uint64_t size, bool wc)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTLResourceOptions o = MTLResourceStorageModeShared |
                             MTLResourceHazardTrackingModeUntracked |
                             (wc ? MTLResourceCPUCacheModeWriteCombined
                                 : MTLResourceCPUCacheModeDefaultCache);
      return [dev newBufferWithBytesNoCopy:ptr
                                    length:size
                                   options:o
                               deallocator:nil];
   }
}

void *
kh_x_buffer_over(void *device, void *ptr, uint64_t size,
                 void (*gone)(void *user), void *user)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTLResourceOptions o = MTLResourceStorageModeShared |
                             MTLResourceHazardTrackingModeUntracked;
      return [dev newBufferWithBytesNoCopy:ptr
                                    length:size
                                   options:o
                               deallocator:^(void *p, NSUInteger length) {
                                  (void)p;
                                  (void)length;
                                  gone(user);
                               }];
   }
}

void *
kh_x_texture(void *device, void *buffer, uint64_t offset, uint32_t stride,
             const struct kosm_create_texture *t)
{
   @autoreleasepool {
      MTLTextureDescriptor *d = [[MTLTextureDescriptor new] autorelease];
      d.textureType = (MTLTextureType)t->type;
      d.pixelFormat = (MTLPixelFormat)t->pixel_format;
      d.width = t->width;
      d.height = t->height;
      d.depth = t->depth;
      d.arrayLength = t->layers;
      d.mipmapLevelCount = t->levels;
      d.sampleCount = t->samples;
      d.usage = (MTLTextureUsage)t->usage;
      d.allowGPUOptimizedContents = (t->flags & KOSM_TEXTURE_OPTIMIZED) != 0;
      d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      if (!buffer) {
         d.storageMode = MTLStorageModePrivate;
         return [(id<MTLDevice>)device newTextureWithDescriptor:d];
      }
      id<MTLBuffer> b = (id<MTLBuffer>)buffer;
      d.resourceOptions = b.resourceOptions;
      /* A tiled buffer: nil without it. The ones with pages of 16 KiB do not get here. */
      if (b.sparseBufferTier != MTLBufferSparseTierNone)
         d.placementSparsePageSize = MTLSparsePageSize64;
      return [b newTextureWithDescriptor:d offset:offset bytesPerRow:stride];
   }
}

void *
kh_x_library(void *device, uint32_t kind, const void *bytes, uint64_t size)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      NSError *err = nil;
      id<MTLLibrary> lib = nil;
      if (kind == KOSM_LIBRARY_MSL) {
         /* bytes is a NUL-terminated helper copy */
         NSString *src = [NSString stringWithUTF8String:bytes];
         if (src)
            lib = [dev newLibraryWithSource:src options:nil error:&err];
      } else {
         dispatch_data_t data =
            dispatch_data_create(bytes, size, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
         lib = [dev newLibraryWithData:data error:&err];
         dispatch_release(data);
      }
      if (!lib && err)
         NSLog(@"kosm_host: library refused: %@", err.localizedDescription);
      return lib;
   }
}

/* A library's function by name: its MTLFunctionType (1 vertex, 2 fragment,
 * 3 kernel, ...), or 0 when the library has no function of that name. */
uint32_t
kh_x_function_type(void *library, const char *name)
{
   @autoreleasepool {
      NSString *n = [NSString stringWithCString:name encoding:NSASCIIStringEncoding];
      if (!n)
         return 0;
      id<MTLFunction> f = [(id<MTLLibrary>)library newFunctionWithName:n];
      const uint32_t type = f ? (uint32_t)f.functionType : 0;
      [f release];
      return type;
   }
}

bool
kh_x_is_target(void *texture)
{
   return ((id<MTLTexture>)texture).usage & MTLTextureUsageRenderTarget;
}

bool
kh_x_is_format_view(void *texture)
{
   return ((id<MTLTexture>)texture).usage & MTLTextureUsagePixelFormatView;
}

/* The fork's depth and stencil store actions (upstream .m lack them). */
void
kh_x_depth_store(void *encoder, uint32_t action)
{
   id e = (id)encoder;
   if (!e)
      return;
   static dispatch_once_t once;
   static bool supported;
   dispatch_once(&once, ^{
      supported = [e respondsToSelector:@selector(setDepthStoreAction:)];
   });
   if (supported)
      [e setDepthStoreAction:(MTLStoreAction)action];
}

void
kh_x_stencil_store(void *encoder, uint32_t action)
{
   id e = (id)encoder;
   if (!e)
      return;
   static dispatch_once_t once;
   static bool supported;
   dispatch_once(&once, ^{
      supported = [e respondsToSelector:@selector(setStencilStoreAction:)];
   });
   if (supported)
      [e setStencilStoreAction:(MTLStoreAction)action];
}

/* Reset every touched slot and field of a reused MTL4RenderPassDescriptor so
 * no state or strong texture/buffer reference carries into the next pass. */
void
kh_x_rp_desc_reset(void *descriptor, uint32_t color_mask, bool has_depth,
                   bool has_stencil, bool has_vis, bool has_positions)
{
   MTL4RenderPassDescriptor *desc = (MTL4RenderPassDescriptor *)descriptor;
   for (uint32_t mask = color_mask; mask; mask &= mask - 1) {
      uint32_t i = (uint32_t)__builtin_ctz(mask);
      MTLRenderPassColorAttachmentDescriptor *ca = desc.colorAttachments[i];
      ca.texture = nil;
      ca.level = 0;
      ca.slice = 0;
      ca.depthPlane = 0;
      ca.resolveTexture = nil;
      ca.resolveLevel = 0;
      ca.resolveSlice = 0;
      ca.resolveDepthPlane = 0;
      ca.loadAction = MTLLoadActionDontCare;
      ca.storeAction = MTLStoreActionStore;
      ca.clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
   }
   if (has_depth) {
      MTLRenderPassDepthAttachmentDescriptor *da = desc.depthAttachment;
      da.texture = nil;
      da.level = 0;
      da.slice = 0;
      da.depthPlane = 0;
      da.resolveTexture = nil;
      da.resolveLevel = 0;
      da.resolveSlice = 0;
      da.resolveDepthPlane = 0;
      da.loadAction = MTLLoadActionClear;
      da.storeAction = MTLStoreActionDontCare;
      da.clearDepth = 1.0;
      da.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
   }
   if (has_stencil) {
      MTLRenderPassStencilAttachmentDescriptor *sa = desc.stencilAttachment;
      sa.texture = nil;
      sa.level = 0;
      sa.slice = 0;
      sa.depthPlane = 0;
      sa.resolveTexture = nil;
      sa.resolveLevel = 0;
      sa.resolveSlice = 0;
      sa.resolveDepthPlane = 0;
      sa.loadAction = MTLLoadActionClear;
      sa.storeAction = MTLStoreActionDontCare;
      sa.clearStencil = 0;
      sa.stencilResolveFilter = MTLMultisampleStencilResolveFilterSample0;
   }
   desc.renderTargetWidth = 0;
   desc.renderTargetHeight = 0;
   desc.renderTargetArrayLength = 0;
   desc.defaultRasterSampleCount = 0;
   if (has_vis) {
      desc.visibilityResultBuffer = nil;
      desc.visibilityResultType = MTLVisibilityResultTypeReset;
   }
   if (has_positions) {
      /* MTL4RenderPassDescriptor ignores setSamplePositions:NULL count:0;
       * a non-NULL pointer with count 0 resets programmed positions to 0. */
      MTLSamplePosition dummy = {0.0f, 0.0f};
      [desc setSamplePositions:&dummy count:0];
   }
}

/* ------------------------------------------------------------------------
 * Shared events: Metal's own notification mirrors values into the slot
 * ------------------------------------------------------------------------ */

/* The target (kh_event_target, malloc'd by the decoder) is shared by the
 * listener and every pending block: a box counts them and frees the target
 * with the last. Blocks run on one serial queue, so unlisten marks the box
 * dead on that queue: once it returns, no block reaches the context again
 * (a context close frees the block's pages right after). */
struct kh_target_box {
   _Atomic uint32_t refs;
   bool dead;                 /* touched on the events queue only */
   void *target;
};

struct kh_listener {
   MTLSharedEventListener *listener;
   struct kh_target_box *box;
};

static dispatch_queue_t
kh_events_queue(void)
{
   static dispatch_queue_t q;
   static dispatch_once_t once;
   dispatch_once(&once, ^{
      dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
         DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
      q = dispatch_queue_create("kosm-events", attr);
   });
   return q;
}

static void
kh_box_unref(struct kh_target_box *b)
{
   if (atomic_fetch_sub_explicit(&b->refs, 1, memory_order_acq_rel) == 1) {
      free(b->target);
      free(b);
   }
}

void *
kh_x_listen(void *shared_event, void *target)
{
   (void)shared_event;
   struct kh_listener *l = calloc(1, sizeof(*l));
   struct kh_target_box *b = calloc(1, sizeof(*b));
   if (!l || !b) {
      free(l);
      free(b);
      return NULL;
   }
   atomic_init(&b->refs, 1);
   b->target = target;
   l->box = b;
   l->listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:kh_events_queue()];
   return l;
}

void
kh_x_notify(void *listener, void *shared_event, uint64_t value)
{
   struct kh_listener *l = listener;
   struct kh_target_box *b = l->box;
   atomic_fetch_add_explicit(&b->refs, 1, memory_order_relaxed);
   [(id<MTLSharedEvent>)shared_event
      notifyListener:l->listener
             atValue:value
               block:^(id<MTLSharedEvent> ev, uint64_t v) {
                  if (!b->dead)
                     kh_event_reached(b->target, v);
                  kh_box_unref(b);
               }];
}

void
kh_x_unlisten(void *listener)
{
   struct kh_listener *l = listener;
   struct kh_target_box *b = l->box;
   dispatch_sync(kh_events_queue(), ^{
      b->dead = true;
   });
   [l->listener release];
   kh_box_unref(b);
   free(l);
}

void
kh_x_signal_event_cpu(void *shared_event, uint64_t value)
{
   @autoreleasepool {
      id<MTLSharedEvent> ev = (id<MTLSharedEvent>)shared_event;
      if (ev && ev.signaledValue < value)
         ev.signaledValue = value;
   }
}

void *
kh_x_pool_push(void)
{
   return [NSAutoreleasePool new];
}

void
kh_x_pool_drain(void **pool)
{
   [(NSAutoreleasePool *)*pool drain];
   *pool = NULL;
}

/* ------------------------------------------------------------------------
 * Protocol 1.4 Metal helpers
 * ------------------------------------------------------------------------ */

void *
kh_x_new_heap(void *device, uint64_t size, uint8_t storage_mode, bool sparse)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTLHeapDescriptor *d = [[MTLHeapDescriptor new] autorelease];
      d.type = MTLHeapTypePlacement;
      d.storageMode = (MTLStorageMode)storage_mode;
      d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      if (sparse)
         d.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize16;
      d.size = size;
      return [dev newHeapWithDescriptor:d];
   }
}

void *
kh_x_new_sparse_buffer(void *device, uint64_t size)
{
   id<MTLDevice> dev = (id<MTLDevice>)device;
   id<MTLBuffer> buffer = [dev newBufferWithLength:size
                                         options:MTLResourceStorageModePrivate
                         placementSparsePageSize:MTLSparsePageSize16];
   if (buffer.sparseBufferTier != MTLBufferSparseTier1) {
      [buffer release];
      return NULL;
   }
   return buffer;
}

void *
kh_x_new_buffer(void *device, void *heap, uint64_t offset, uint64_t size,
                uint32_t options)
{
   @autoreleasepool {
      if (heap) {
         id<MTLHeap> h = (id<MTLHeap>)heap;
         /* The cache mode is the heap's, whatever the guest asks for: Metal ends the
          * process at a buffer that has another one. */
         MTLResourceOptions o = (h.resourceOptions & ~(MTLResourceOptions)MTLResourceHazardTrackingModeMask) |
                                MTLResourceHazardTrackingModeUntracked;
         return [h newBufferWithLength:size options:o offset:offset];
      }
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTLResourceOptions o = MTLResourceStorageModePrivate |
                             MTLResourceHazardTrackingModeUntracked |
                             (options & MTLResourceCPUCacheModeWriteCombined);
      return [dev newBufferWithLength:size options:o];
   }
}

void *
kh_x_texture_heap(void *heap, uint64_t offset,
                  const struct kosm_create_texture *t)
{
   @autoreleasepool {
      id<MTLHeap> h = (id<MTLHeap>)heap;
      MTLTextureDescriptor *d = [[MTLTextureDescriptor new] autorelease];
      d.textureType = (MTLTextureType)t->type;
      d.pixelFormat = (MTLPixelFormat)t->pixel_format;
      d.width = t->width;
      d.height = t->height;
      d.depth = t->depth;
      d.arrayLength = t->layers;
      d.mipmapLevelCount = t->levels;
      d.sampleCount = t->samples;
      d.usage = (MTLTextureUsage)t->usage;
      d.allowGPUOptimizedContents = (t->flags & KOSM_TEXTURE_OPTIMIZED) != 0;
      d.resourceOptions = h.resourceOptions;
      d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      return [h newTextureWithDescriptor:d offset:offset];
   }
}

void *
kh_x_arg_table(void *device, uint32_t max_buffers, uint32_t max_textures)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTL4ArgumentTableDescriptor *d = [[MTL4ArgumentTableDescriptor new] autorelease];
      d.maxBufferBindCount = max_buffers;
      if (max_textures)
         d.maxTextureBindCount = max_textures;
      return [dev newArgumentTableWithDescriptor:d error:NULL];
   }
}

void
kh_x_table_empty(void *table, uint32_t buffers, uint32_t textures, uint64_t gpu)
{
   id<MTL4ArgumentTable> t = (id<MTL4ArgumentTable>)table;
   for (uint32_t i = 0; i < buffers; i++)
      [t setAddress:gpu atIndex:i];
   for (uint32_t i = 0; i < textures; i++)
      [t setTexture:(MTLResourceID){0} atIndex:i];
}

/* Metal takes no draw or dispatch whose function names a binding that was
 * never set, an address 0 or a stage without a table: its validation layer ends
 * the process there. */
void *
kh_x_no_table(void *device, void **buffer, uint64_t *gpu)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTL4ArgumentTableDescriptor *d = [[MTL4ArgumentTableDescriptor new] autorelease];
      d.maxBufferBindCount = 31;
      d.maxTextureBindCount = 128;
      d.maxSamplerStateBindCount = 16;
      id<MTL4ArgumentTable> t = [dev newArgumentTableWithDescriptor:d error:NULL];
      id<MTLBuffer> b = [dev newBufferWithLength:KOSM_HOST_PAGE
                                         options:MTLResourceStorageModeShared |
                                                 MTLResourceHazardTrackingModeUntracked];
      if (!t || !b) {
         [t release];
         [b release];
         return NULL;
      }
      kh_x_table_empty(t, 31, 128, b.gpuAddress);
      for (uint32_t i = 0; i < 16; i++)
         [t setSamplerState:(MTLResourceID){0} atIndex:i];
      *buffer = b;
      *gpu = b.gpuAddress;
      return t;
   }
}

void
kh_x_set_texture(void *table, void *texture, uint32_t binding)
{
   id<MTL4ArgumentTable> t = (id<MTL4ArgumentTable>)table;
   id<MTLTexture> tex = (id<MTLTexture>)texture;
   [t setTexture:tex.gpuResourceID atIndex:binding];
}

void
kh_x_fill_buffer(void *encoder, void *buffer, uint64_t offset,
                 uint32_t length, uint8_t value)
{
   [(id<MTL4ComputeCommandEncoder>)encoder
      fillBuffer:(id<MTLBuffer>)buffer
           range:NSMakeRange((NSUInteger)offset, (NSUInteger)length)
           value:value];
}

void
kh_x_generate_mipmaps(void *encoder, void *texture)
{
   [(id<MTL4ComputeCommandEncoder>)encoder
      generateMipmapsForTexture:(id<MTLTexture>)texture];
}

void
kh_x_blend_color(void *encoder, float r, float g, float b, float a)
{
   [(id<MTL4RenderCommandEncoder>)encoder setBlendColorRed:r green:g blue:b alpha:a];
}

void
kh_x_dispatch_groups(void *encoder, uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t lx, uint32_t ly, uint32_t lz)
{
   [(id<MTL4ComputeCommandEncoder>)encoder
      dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
     threadsPerThreadgroup:MTLSizeMake(lx, ly, lz)];
}

void
kh_x_fill_mode(void *encoder, uint32_t mode)
{
   [(id<MTL4RenderCommandEncoder>)encoder
      setTriangleFillMode:(MTLTriangleFillMode)mode];
}

/* ------------------------------------------------------------------------
 * Protocol 1.10 Metal helpers
 * ------------------------------------------------------------------------ */

void *
kh_x_new_counter_heap(void *device, uint32_t count)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTL4CounterHeapDescriptor *d = [[MTL4CounterHeapDescriptor new] autorelease];
      d.type = MTL4CounterHeapTypeTimestamp;
      d.count = count;
      NSError *err = nil;
      id<MTL4CounterHeap> ch = [dev newCounterHeapWithDescriptor:d error:&err];
      if (!ch && err)
         NSLog(@"kosm_host: counter heap refused: %@", err.localizedDescription);
      return ch;
   }
}

void
kh_x_render_timestamp(void *encoder, uint32_t granularity, uint32_t stages,
                      void *heap, uint32_t index)
{
   [(id<MTL4RenderCommandEncoder>)encoder
      writeTimestampWithGranularity:(MTL4TimestampGranularity)(granularity ? 1 : 0)
                         afterStage:(MTLRenderStages)stages
                           intoHeap:(id<MTL4CounterHeap>)heap
                            atIndex:index];
}

void
kh_x_compute_timestamp(void *encoder, uint32_t granularity,
                       void *heap, uint32_t index)
{
   [(id<MTL4ComputeCommandEncoder>)encoder
      writeTimestampWithGranularity:(MTL4TimestampGranularity)(granularity ? 1 : 0)
                           intoHeap:(id<MTL4CounterHeap>)heap
                            atIndex:index];
}

void
kh_x_cb_timestamp(void *cmdbuf, void *heap, uint32_t index)
{
   [(id<MTL4CommandBuffer>)cmdbuf
      writeTimestampIntoHeap:(id<MTL4CounterHeap>)heap
                     atIndex:index];
}

void
kh_x_resolve_counters(void *cmdbuf, void *heap, uint32_t start, uint32_t count,
                      uint64_t dst_addr, uint64_t dst_len,
                      void *wait_fence, void *update_fence)
{
   [(id<MTL4CommandBuffer>)cmdbuf
      resolveCounterHeap:(id<MTL4CounterHeap>)heap
               withRange:NSMakeRange(start, count)
              intoBuffer:MTL4BufferRangeMake(dst_addr, dst_len)
               waitFence:(id<MTLFence>)wait_fence
             updateFence:(id<MTLFence>)update_fence];
}

void
kh_x_draw_mesh(void *encoder, const uint32_t grid[3],
               const uint32_t object_tg[3], const uint32_t mesh_tg[3])
{
   [(id<MTL4RenderCommandEncoder>)encoder
         drawMeshThreadgroups:MTLSizeMake(grid[0], grid[1], grid[2])
      threadsPerObjectThreadgroup:MTLSizeMake(object_tg[0], object_tg[1], object_tg[2])
        threadsPerMeshThreadgroup:MTLSizeMake(mesh_tg[0], mesh_tg[1], mesh_tg[2])];
}

void
kh_x_draw_mesh_indirect(void *encoder, uint64_t indirect_addr,
                        const uint32_t object_tg[3], const uint32_t mesh_tg[3])
{
   [(id<MTL4RenderCommandEncoder>)encoder
      drawMeshThreadgroupsWithIndirectBuffer:indirect_addr
                 threadsPerObjectThreadgroup:MTLSizeMake(object_tg[0], object_tg[1], object_tg[2])
                   threadsPerMeshThreadgroup:MTLSizeMake(mesh_tg[0], mesh_tg[1], mesh_tg[2])];
}

/* Query storage and scratch with the same geometry layout used at build. */
static MTL4AccelerationStructureDescriptor *
as_descriptor(uint32_t shape, uint32_t count, bool opaque, MTLGPUAddress input)
{
   /* Metal requires a nonempty buffer range even for a zero-count build. */
   uint32_t slots = count ? count : 1;
   if (shape == KOSM_AS_INSTANCES) {
      MTL4InstanceAccelerationStructureDescriptor *d =
         [[[MTL4InstanceAccelerationStructureDescriptor alloc] init] autorelease];
      d.instanceCount = count;
      d.instanceDescriptorBuffer = (MTL4BufferRange){
         input, slots * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor)};
      return d;
   }
   MTL4PrimitiveAccelerationStructureDescriptor *d =
      [[[MTL4PrimitiveAccelerationStructureDescriptor alloc] init] autorelease];
   if (shape == KOSM_AS_BOXES) {
      MTL4AccelerationStructureBoundingBoxGeometryDescriptor *g =
         [[[MTL4AccelerationStructureBoundingBoxGeometryDescriptor alloc] init] autorelease];
      g.boundingBoxCount = count;
      g.boundingBoxStride = 24;
      g.boundingBoxBuffer = (MTL4BufferRange){input, slots * 24ull};
      g.opaque = opaque;
      d.geometryDescriptors = @[g];
   } else {
      MTL4AccelerationStructureTriangleGeometryDescriptor *g =
         [[[MTL4AccelerationStructureTriangleGeometryDescriptor alloc] init] autorelease];
      g.triangleCount = count;
      g.vertexFormat = MTLAttributeFormatFloat3;
      g.vertexStride = 12;
      g.vertexBuffer = (MTL4BufferRange){input, slots * 36ull};
      g.opaque = opaque;
      d.geometryDescriptors = @[g];
   }
   return d;
}

uint64_t
kh_x_geometry_sizes(void *device, uint32_t shape, uint32_t count)
{
   @autoreleasepool {
      MTLAccelerationStructureSizes s = [(id<MTLDevice>)device
         accelerationStructureSizesWithDescriptor:as_descriptor(shape, count, false, 0)];
      if (!s.accelerationStructureSize || s.accelerationStructureSize > UINT32_MAX ||
          !s.buildScratchBufferSize || s.buildScratchBufferSize > UINT32_MAX)
         return 0;
      return ((uint64_t)s.buildScratchBufferSize << 32) | s.accelerationStructureSize;
   }
}

void *
kh_x_new_as(void *device, uint64_t bytes)
{
   return [(id<MTLDevice>)device newAccelerationStructureWithSize:bytes];
}

void
kh_x_bind_as(void *table, void *scene, uint32_t binding)
{
   [(id<MTL4ArgumentTable>)table setResource:[(id<MTLAccelerationStructure>)scene gpuResourceID]
                                     atBufferIndex:binding];
}

_Static_assert(sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) == 72 &&
               offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, accelerationStructureID) == 64,
               "libkk instance descriptor layout");

uint64_t
kh_x_as_id(void *as)
{
   return [(id<MTLAccelerationStructure>)as gpuResourceID]._impl;
}

/* Finish every command preceding the snapshot (including earlier command
 * buffers in this COMMIT). Keep the KOSM completion for the final suffix. */
/* A guest semaphore may never be signalled. Drain the queue's earlier GPU
 * waits on guest events before a synchronous prefix, looking at refused
 * every 20 ms, so a closing context's encode thread is not held by a wait
 * nobody ends while none of the prefix is in flight. */
static uint32_t
drain_guest_waits(struct kh_queue *q)
{
   if (!q->pending_event_wait)
      return KOSM_ERR_NONE;
   @autoreleasepool {
      id<MTL4CommandQueue> queue = q->mtl_queue;
      id<MTLSharedEvent> ready = [[queue.device newSharedEvent] autorelease];
      if (!ready)
         return KOSM_ERR_NO_MEMORY;
      [queue signalEvent:ready value:1];
      while (![ready waitUntilSignaledValue:1 timeoutMS:20]) {
         if (atomic_load(&q->ctx->refused))
            return KOSM_ERR_STREAM;
      }
   }
   q->pending_event_wait = false;
   return KOSM_ERR_NONE;
}

/* Before the queue waits for an event of the guest's: Metal does the work before the
 * wait at once, but keeps its feedback back until the wait is over, for every commit
 * that is not empty (macOS 27.3, an M6: 192 of 192, a fill is enough). The guest
 * may be about to wait for that very commit and end the wait afterwards. It would
 * stand still until Metal gives up, and the context would be lost. With an empty
 * commit in between the feedback comes at once (400 of 400). */
#define EMPTY_USES 4096u /* some 140 bytes each */

void
kh_x_before_wait(struct kh_queue *q)
{
   const uint64_t last = atomic_load_explicit(&q->submitted_seq, memory_order_relaxed);
   const uint64_t done = atomic_load_explicit((_Atomic uint64_t *)&q->done_upto, memory_order_acquire);
   if (kh_no_gpu || last == q->empty_seq || done >= last)
      return;
   @autoreleasepool {
      id<MTL4CommandQueue> queue = q->mtl_queue;
      const uint32_t other = !q->empty_turn;
      if (q->empty_uses >= EMPTY_USES && done > q->empty_last[other]) {
         /* a later commit is complete, so all that the other one made is, too */
         [(id<MTL4CommandAllocator>)q->empty_alloc[other] reset];
         q->empty_turn = other;
         q->empty_uses = 0;
      }
      if (!q->empty_cb)
         q->empty_cb = [queue.device newCommandBuffer];
      id<MTL4CommandBuffer> cb = q->empty_cb;
      if (cb && !q->empty_alloc[q->empty_turn]) {
         /* The context can be closed when its own commits are done, and this one
          * comes after the last of them. So its feedback keeps what it needs. */
         id<MTL4CommandAllocator> alloc = [queue.device newCommandAllocator];
         MTL4CommitOptions *opts = [MTL4CommitOptions new];
         [opts addFeedbackHandler:^(id<MTL4CommitFeedback> result) {
            (void)result; (void)alloc; (void)cb;
         }];
         q->empty_alloc[q->empty_turn] = alloc;
         q->empty_opts[q->empty_turn] = opts;
      }
      if (!cb || !q->empty_alloc[q->empty_turn] || !q->empty_opts[q->empty_turn])
         return;
      [cb beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)q->empty_alloc[q->empty_turn]];
      [cb endCommandBuffer];
      [queue commit:&cb count:1 options:(MTL4CommitOptions *)q->empty_opts[q->empty_turn]];
      q->empty_last[q->empty_turn] = last;
      q->empty_uses++;
      q->empty_seq = last;
   }
}

bool
kh_x_submit_prefix(struct kh_queue *q, struct kh_batch *batch, bool reset)
{
   /* Previously coalesced commits on this queue must submit before this
    * commit's synchronous prefix runs on q->mtl_queue. */
   if (q->coalesce.commit_count > 0)
      kh_coalesce_flush(q, KH_FLUSH_PREFIX);
   /* its own wait below then waits for this prefix's GPU work alone */
   if (drain_guest_waits(q))
      return false;
   if (!kh_parts_wait(q))
      return false;
   id<MTL4CommandQueue> queue = q->mtl_queue;
   MTL4CommitOptions *opts = [[MTL4CommitOptions new] autorelease];
   dispatch_semaphore_t done = dispatch_semaphore_create(0);
   if (!opts || !done) {
      if (done)
         dispatch_release(done);
      return false;
   }
   __block bool ok = false;
   [opts addFeedbackHandler:^(id<MTL4CommitFeedback> result) {
      ok = result.error == nil;
      kh_gpu_record(&q->ctx->host->gpu_history, result.GPUStartTime, result.GPUEndTime);
      if (!batch->gpu_start)
         batch->gpu_start = result.GPUStartTime;
      batch->gpu_end = result.GPUEndTime;
      dispatch_semaphore_signal(done);
   }];
   id<MTL4CommandBuffer> cb = batch->cmds[batch->count - 1];
   [cb endCommandBuffer];
   [queue commit:(id<MTL4CommandBuffer> *)batch->cmds count:batch->count options:opts];
   dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
   dispatch_release(done);
   if (reset && ok)
      [(id<MTL4CommandAllocator>)batch->allocator reset];
   [cb beginCommandBufferWithAllocator:batch->allocator];
   batch->cmds[0] = cb;
   batch->count = 1;
   batch->encoders = 0;
   return ok;
}

/* The Metal descriptor is assembled in helper-owned memory. Resolve every
 * active token through this context's live table, then substitute the real
 * Metal ID. Record the exact objects the TLAS will retain on success. */
static uint32_t
resolve_instances(struct kh_ctx *c, MTLIndirectAccelerationStructureInstanceDescriptor *instances,
                  uint32_t *count, struct kh_as_children *children)
{
   MTLResourceID fallback = {0};
   for (uint32_t i = 0; i < *count; i++) {
      MTLIndirectAccelerationStructureInstanceDescriptor *inst = &instances[i];
      uint64_t token = inst->accelerationStructureID._impl;
      if (token == KOSM_AS_INACTIVE) {
         *inst = (MTLIndirectAccelerationStructureInstanceDescriptor){0};
         continue;
      }
      struct kh_obj *child = kh_obj_get(c, token & KOSM_ID_MAX, KH_ACCELERATION_STRUCTURE);
      if (!child || !child->mtl || child->as->token != token ||
          child->as->kind != KH_AS_BLAS)
         return KOSM_ERR_ID;
      if (inst->options & ~15u || (inst->options & 12u) == 12u)
         return KOSM_ERR_RANGE;
      children->objects[children->count++] = child;
      fallback = [(id<MTLAccelerationStructure>)child->mtl gpuResourceID];
      inst->accelerationStructureID = fallback;
   }
   /* A Vulkan null reference is inactive. Preserve the instance index of
    * every active descriptor and give masked entries a valid Metal ID. */
   if (!fallback._impl)
      *count = 0;
   else
      for (uint32_t i = 0; i < *count; i++)
         if (!instances[i].accelerationStructureID._impl)
            instances[i].accelerationStructureID = fallback;
   return KOSM_ERR_NONE;
}

/* Staging owns the returned buffer. Only this helper's copy is patched
 * and subsequently supplied to Metal, even for CPU-visible source buffers. */
uint32_t
kh_x_snapshot_instances(struct kh_queue *q, struct kh_batch *batch, void *instance_buffer,
                        uint64_t offset, uint32_t *count, void *staging_set,
                        struct kh_as_children *children, void **snapshot)
{
   @autoreleasepool {
      id<MTL4CommandQueue> queue = q->mtl_queue;
      id<MTL4CommandBuffer> cb = batch->cmds[batch->count - 1];
      id<MTLResidencySet> staging = staging_set;
      NSUInteger bytes = (*count ? *count : 1) * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
      id<MTLBuffer> copy = [[queue.device newBufferWithLength:bytes
                              options:MTLResourceStorageModeShared] autorelease];
      if (!copy)
         return KOSM_ERR_NO_MEMORY;
      [staging addAllocation:copy];
      [staging commit];
      if (!*count) {
         *snapshot = copy;
         return KOSM_ERR_NONE;
      }
      [cb useResidencySet:staging];
      id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (!enc)
         return KOSM_ERR_NO_MEMORY;
      [enc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit
                 visibilityOptions:MTL4VisibilityOptionResourceAlias];
      [enc copyFromBuffer:instance_buffer sourceOffset:offset
                 toBuffer:copy destinationOffset:0 size:bytes];
      [enc endEncoding];
      if (!kh_x_submit_prefix(q, batch, false))
         return KOSM_ERR_STREAM;
      uint32_t err = resolve_instances(q->ctx, copy.contents, count, children);
      if (!err)
         *snapshot = copy;
      return err;
   }
}

uint32_t
kh_x_build_geometry(struct kh_queue *q, struct kh_batch *batch, struct kh_obj *as,
                    uint32_t shape, uint32_t count, bool opaque, uint64_t input,
                    void *instance_buffer, uint64_t scratch, uint32_t scratch_bytes,
                    struct kh_as_children *children)
{
   @autoreleasepool {
      if (q->coalesce.commit_count > 0)
         kh_coalesce_flush(q, KH_FLUSH_PREFIX);
      id<MTL4CommandQueue> queue = q->mtl_queue;
      id<MTL4CommandBuffer> cb = batch->cmds[batch->count - 1];
      uint32_t drained = drain_guest_waits(q);
      if (drained)
         return drained;
      id<MTLResidencySet> staging = nil;
      if (shape == KOSM_AS_INSTANCES) {
         id<MTLBuffer> source = instance_buffer;
         MTLResidencySetDescriptor *desc = [[[MTLResidencySetDescriptor alloc] init] autorelease];
         staging = [[queue.device newResidencySetWithDescriptor:desc error:NULL] autorelease];
         if (!staging)
            return KOSM_ERR_NO_MEMORY;
         void *copy = NULL;
         uint32_t err = kh_x_snapshot_instances(q, batch, source, input - source.gpuAddress,
                                                &count, staging, children, &copy);
         if (err)
            return err;
         [cb useResidencySet:staging];
         input = [(id<MTLBuffer>)copy gpuAddress];
      }

      id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (!enc)
         return KOSM_ERR_NO_MEMORY;
      [enc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAccelerationStructure
                 visibilityOptions:MTL4VisibilityOptionResourceAlias];
      [enc buildAccelerationStructure:as->mtl
         descriptor:as_descriptor(shape, count, opaque, input)
         scratchBuffer:(MTL4BufferRange){scratch, scratch_bytes}];
      [enc endEncoding];
      if (!kh_x_submit_prefix(q, batch, false))
         return KOSM_ERR_STREAM;
      return KOSM_ERR_NONE;
   }
}

/* ------------------------------------------------------------------------
 * Cached ObjC IMP dispatch tables (kosm_host_imp.h)
 *
 * Lock-free append-only per-class tables, resolved once at object/encoder
 * creation. Entries are immutable once published via atomic release store on
 * count. Forwarded selectors (_objc_msgForward) resolve to NULL so call sites
 * fall back cleanly to objc_msgSend.
 * ------------------------------------------------------------------------ */

_Static_assert(sizeof(NSUInteger) == sizeof(uint64_t), "NSUInteger ABI");
_Static_assert(sizeof(NSInteger) == sizeof(int64_t), "NSInteger ABI");
_Static_assert(sizeof(MTLGPUAddress) == sizeof(uint64_t), "MTLGPUAddress ABI");
_Static_assert(sizeof(SEL) == sizeof(void *), "SEL ABI");
_Static_assert(sizeof(Class) == sizeof(void *), "Class ABI");
_Static_assert(sizeof(IMP) == sizeof(void *), "IMP ABI");
_Static_assert(sizeof(MTLPrimitiveType) == sizeof(uint64_t), "MTLPrimitiveType ABI");
_Static_assert(sizeof(MTLIndexType) == sizeof(uint64_t), "MTLIndexType ABI");
_Static_assert(sizeof(MTLRenderStages) == sizeof(uint64_t), "MTLRenderStages ABI");
_Static_assert(sizeof(MTLStages) == sizeof(uint64_t), "MTLStages ABI");
_Static_assert(sizeof(MTL4VisibilityOptions) == sizeof(uint64_t), "MTL4VisibilityOptions ABI");
_Static_assert(sizeof(MTLCullMode) == sizeof(uint64_t), "MTLCullMode ABI");
_Static_assert(sizeof(MTLWinding) == sizeof(uint64_t), "MTLWinding ABI");
_Static_assert(sizeof(MTLDepthClipMode) == sizeof(uint64_t), "MTLDepthClipMode ABI");
_Static_assert(sizeof(MTLTriangleFillMode) == sizeof(uint64_t), "MTLTriangleFillMode ABI");
_Static_assert(sizeof(MTLVisibilityResultMode) == sizeof(uint64_t), "MTLVisibilityResultMode ABI");
_Static_assert(sizeof(MTLStoreAction) == sizeof(uint64_t), "MTLStoreAction ABI");
_Static_assert(sizeof(MTLBlitOption) == sizeof(uint64_t), "MTLBlitOption ABI");
_Static_assert(sizeof(struct kh_mtl_resource_id) == sizeof(MTLResourceID) &&
               _Alignof(struct kh_mtl_resource_id) == _Alignof(MTLResourceID),
               "MTLResourceID ABI");
_Static_assert(sizeof(struct kh_ns_range) == sizeof(NSRange) &&
               offsetof(struct kh_ns_range, location) == offsetof(NSRange, location) &&
               offsetof(struct kh_ns_range, length) == offsetof(NSRange, length),
               "NSRange ABI");
_Static_assert(sizeof(struct mtl_size) == sizeof(MTLSize) &&
               offsetof(struct mtl_size, x) == offsetof(MTLSize, width) &&
               offsetof(struct mtl_size, y) == offsetof(MTLSize, height) &&
               offsetof(struct mtl_size, z) == offsetof(MTLSize, depth),
               "MTLSize ABI");
_Static_assert(sizeof(struct mtl_viewport) == sizeof(MTLViewport), "MTLViewport ABI");
_Static_assert(sizeof(struct mtl_scissor_rect) == sizeof(MTLScissorRect), "MTLScissorRect ABI");

static inline void *
kh_resolve_imp(Class cls, SEL sel)
{
   Method m = class_getInstanceMethod(cls, sel);
   if (!m)
      return NULL;
   IMP imp = method_getImplementation(m);
   if (!imp || imp == _objc_msgForward)
      return NULL;
   return (void *)imp;
}

#define KH_IMP_FILL(dst_sel, dst_fn, cls, sel_expr)                          \
   do {                                                                      \
      SEL _s = (sel_expr);                                                   \
      (dst_sel) = (void *)_s;                                                \
      (dst_fn) = kh_resolve_imp((cls), _s);                                  \
   } while (0)

static void
kh_fill_common_enc_imps(struct kh_common_enc_imps *c, Class cls)
{
   KH_IMP_FILL(c->sel_end_encoding, c->end_encoding, cls, @selector(endEncoding));
   KH_IMP_FILL(c->sel_barrier_after_queue_stages, c->barrier_after_queue_stages, cls,
               @selector(barrierAfterQueueStages:beforeStages:visibilityOptions:));
   KH_IMP_FILL(c->sel_barrier_after_stages, c->barrier_after_stages, cls,
               @selector(barrierAfterStages:beforeQueueStages:visibilityOptions:));
   KH_IMP_FILL(c->sel_barrier_after_encoder_stages, c->barrier_after_encoder_stages, cls,
               @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:));
   KH_IMP_FILL(c->sel_update_fence, c->update_fence, cls,
               @selector(updateFence:afterEncoderStages:));
   KH_IMP_FILL(c->sel_wait_for_fence, c->wait_for_fence, cls,
               @selector(waitForFence:beforeEncoderStages:));
}

static struct {
   os_unfair_lock lock;
   _Atomic uint32_t count;
   struct kh_arg_table_imps entries[KH_IMP_MAX_CLASSES];
} kh_imp_arg_cache = {OS_UNFAIR_LOCK_INIT};

static struct {
   os_unfair_lock lock;
   _Atomic uint32_t count;
   struct kh_render_enc_imps entries[KH_IMP_MAX_CLASSES];
} kh_imp_render_cache = {OS_UNFAIR_LOCK_INIT};

static struct {
   os_unfair_lock lock;
   _Atomic uint32_t count;
   struct kh_compute_enc_imps entries[KH_IMP_MAX_CLASSES];
} kh_imp_compute_cache = {OS_UNFAIR_LOCK_INIT};

static struct {
   os_unfair_lock lock;
   _Atomic uint32_t count;
   struct kh_cmdbuf_imps entries[KH_IMP_MAX_CLASSES];
} kh_imp_cmdbuf_cache = {OS_UNFAIR_LOCK_INIT};

const struct kh_arg_table_imps *
kh_imp_arg_table(void *table)
{
   if (__builtin_expect(!table, 0))
      return NULL;
   Class cls = object_getClass((id)table);
   uint32_t n = atomic_load_explicit(&kh_imp_arg_cache.count, memory_order_acquire);
   if (__builtin_expect(n > 0 && kh_imp_arg_cache.entries[0].cls == (void *)cls, 1))
      return &kh_imp_arg_cache.entries[0];
   for (uint32_t i = 1; i < n; i++)
      if (kh_imp_arg_cache.entries[i].cls == (void *)cls)
         return &kh_imp_arg_cache.entries[i];

   os_unfair_lock_lock(&kh_imp_arg_cache.lock);
   n = atomic_load_explicit(&kh_imp_arg_cache.count, memory_order_relaxed);
   for (uint32_t i = 0; i < n; i++) {
      if (kh_imp_arg_cache.entries[i].cls == (void *)cls) {
         os_unfair_lock_unlock(&kh_imp_arg_cache.lock);
         return &kh_imp_arg_cache.entries[i];
      }
   }
   if (n >= KH_IMP_MAX_CLASSES) {
      os_unfair_lock_unlock(&kh_imp_arg_cache.lock);
      return NULL;
   }
   struct kh_arg_table_imps *e = &kh_imp_arg_cache.entries[n];
   memset(e, 0, sizeof(*e));
   e->cls = (void *)cls;
   KH_IMP_FILL(e->sel_set_address, e->set_address, cls, @selector(setAddress:atIndex:));
   KH_IMP_FILL(e->sel_set_texture, e->set_texture, cls, @selector(setTexture:atIndex:));
   KH_IMP_FILL(e->sel_set_resource, e->set_resource, cls, @selector(setResource:atBufferIndex:));
   atomic_store_explicit(&kh_imp_arg_cache.count, n + 1, memory_order_release);
   os_unfair_lock_unlock(&kh_imp_arg_cache.lock);
   return e;
}

const struct kh_render_enc_imps *
kh_imp_render_enc(void *enc)
{
   if (__builtin_expect(!enc, 0))
      return NULL;
   Class cls = object_getClass((id)enc);
   uint32_t n = atomic_load_explicit(&kh_imp_render_cache.count, memory_order_acquire);
   if (__builtin_expect(n > 0 && kh_imp_render_cache.entries[0].cls == (void *)cls, 1))
      return &kh_imp_render_cache.entries[0];
   for (uint32_t i = 1; i < n; i++)
      if (kh_imp_render_cache.entries[i].cls == (void *)cls)
         return &kh_imp_render_cache.entries[i];

   os_unfair_lock_lock(&kh_imp_render_cache.lock);
   n = atomic_load_explicit(&kh_imp_render_cache.count, memory_order_relaxed);
   for (uint32_t i = 0; i < n; i++) {
      if (kh_imp_render_cache.entries[i].cls == (void *)cls) {
         os_unfair_lock_unlock(&kh_imp_render_cache.lock);
         return &kh_imp_render_cache.entries[i];
      }
   }
   if (n >= KH_IMP_MAX_CLASSES) {
      os_unfair_lock_unlock(&kh_imp_render_cache.lock);
      return NULL;
   }
   struct kh_render_enc_imps *e = &kh_imp_render_cache.entries[n];
   memset(e, 0, sizeof(*e));
   e->cls = (void *)cls;
   kh_fill_common_enc_imps(&e->common, cls);
   KH_IMP_FILL(e->sel_draw_indexed, e->draw_indexed, cls,
               @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:instanceCount:baseVertex:baseInstance:));
   KH_IMP_FILL(e->sel_draw_primitives, e->draw_primitives, cls,
               @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:));
   KH_IMP_FILL(e->sel_set_arg_table, e->set_arg_table, cls,
               @selector(setArgumentTable:atStages:));
   KH_IMP_FILL(e->sel_set_pipeline, e->set_pipeline, cls,
               @selector(setRenderPipelineState:));
   KH_IMP_FILL(e->sel_set_depth_stencil, e->set_depth_stencil, cls,
               @selector(setDepthStencilState:));
   KH_IMP_FILL(e->sel_set_viewports, e->set_viewports, cls,
               @selector(setViewports:count:));
   KH_IMP_FILL(e->sel_set_scissors, e->set_scissors, cls,
               @selector(setScissorRects:count:));
   KH_IMP_FILL(e->sel_set_cull_mode, e->set_cull_mode, cls,
               @selector(setCullMode:));
   KH_IMP_FILL(e->sel_set_front_winding, e->set_front_winding, cls,
               @selector(setFrontFacingWinding:));
   KH_IMP_FILL(e->sel_set_depth_clip, e->set_depth_clip, cls,
               @selector(setDepthClipMode:));
   KH_IMP_FILL(e->sel_set_stencil_ref, e->set_stencil_ref, cls,
               @selector(setStencilFrontReferenceValue:backReferenceValue:));
   KH_IMP_FILL(e->sel_set_depth_bias, e->set_depth_bias, cls,
               @selector(setDepthBias:slopeScale:clamp:));
   KH_IMP_FILL(e->sel_draw_indexed_indirect, e->draw_indexed_indirect, cls,
               @selector(drawIndexedPrimitives:indexType:indexBuffer:indexBufferLength:indirectBuffer:));
   KH_IMP_FILL(e->sel_draw_indirect, e->draw_indirect, cls,
               @selector(drawPrimitives:indirectBuffer:));
   KH_IMP_FILL(e->sel_set_blend_color, e->set_blend_color, cls,
               @selector(setBlendColorRed:green:blue:alpha:));
   KH_IMP_FILL(e->sel_set_visibility_mode, e->set_visibility_mode, cls,
               @selector(setVisibilityResultMode:offset:));
   KH_IMP_FILL(e->sel_set_depth_bounds, e->set_depth_bounds, cls,
               @selector(setDepthTestMinBound:maxBound:));
   KH_IMP_FILL(e->sel_set_fill_mode, e->set_fill_mode, cls,
               @selector(setTriangleFillMode:));
   atomic_store_explicit(&kh_imp_render_cache.count, n + 1, memory_order_release);
   os_unfair_lock_unlock(&kh_imp_render_cache.lock);
   return e;
}

const struct kh_compute_enc_imps *
kh_imp_compute_enc(void *enc)
{
   if (__builtin_expect(!enc, 0))
      return NULL;
   Class cls = object_getClass((id)enc);
   uint32_t n = atomic_load_explicit(&kh_imp_compute_cache.count, memory_order_acquire);
   if (__builtin_expect(n > 0 && kh_imp_compute_cache.entries[0].cls == (void *)cls, 1))
      return &kh_imp_compute_cache.entries[0];
   for (uint32_t i = 1; i < n; i++)
      if (kh_imp_compute_cache.entries[i].cls == (void *)cls)
         return &kh_imp_compute_cache.entries[i];

   os_unfair_lock_lock(&kh_imp_compute_cache.lock);
   n = atomic_load_explicit(&kh_imp_compute_cache.count, memory_order_relaxed);
   for (uint32_t i = 0; i < n; i++) {
      if (kh_imp_compute_cache.entries[i].cls == (void *)cls) {
         os_unfair_lock_unlock(&kh_imp_compute_cache.lock);
         return &kh_imp_compute_cache.entries[i];
      }
   }
   if (n >= KH_IMP_MAX_CLASSES) {
      os_unfair_lock_unlock(&kh_imp_compute_cache.lock);
      return NULL;
   }
   struct kh_compute_enc_imps *e = &kh_imp_compute_cache.entries[n];
   memset(e, 0, sizeof(*e));
   e->cls = (void *)cls;
   kh_fill_common_enc_imps(&e->common, cls);
   KH_IMP_FILL(e->sel_set_pipeline, e->set_pipeline, cls,
               @selector(setComputePipelineState:));
   KH_IMP_FILL(e->sel_set_arg_table, e->set_arg_table, cls,
               @selector(setArgumentTable:));
   KH_IMP_FILL(e->sel_dispatch_threads, e->dispatch_threads, cls,
               @selector(dispatchThreads:threadsPerThreadgroup:));
   KH_IMP_FILL(e->sel_dispatch_groups, e->dispatch_groups, cls,
               @selector(dispatchThreadgroups:threadsPerThreadgroup:));
   KH_IMP_FILL(e->sel_dispatch_groups_indirect, e->dispatch_groups_indirect, cls,
               @selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:));
   KH_IMP_FILL(e->sel_copy_buffer, e->copy_buffer, cls,
               @selector(copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:));
   KH_IMP_FILL(e->sel_fill_buffer, e->fill_buffer, cls,
               @selector(fillBuffer:range:value:));
   atomic_store_explicit(&kh_imp_compute_cache.count, n + 1, memory_order_release);
   os_unfair_lock_unlock(&kh_imp_compute_cache.lock);
   return e;
}

const struct kh_cmdbuf_imps *
kh_imp_cmdbuf(void *cb)
{
   if (__builtin_expect(!cb, 0))
      return NULL;
   Class cls = object_getClass((id)cb);
   uint32_t n = atomic_load_explicit(&kh_imp_cmdbuf_cache.count, memory_order_acquire);
   if (__builtin_expect(n > 0 && kh_imp_cmdbuf_cache.entries[0].cls == (void *)cls, 1))
      return &kh_imp_cmdbuf_cache.entries[0];
   for (uint32_t i = 1; i < n; i++)
      if (kh_imp_cmdbuf_cache.entries[i].cls == (void *)cls)
         return &kh_imp_cmdbuf_cache.entries[i];

   os_unfair_lock_lock(&kh_imp_cmdbuf_cache.lock);
   n = atomic_load_explicit(&kh_imp_cmdbuf_cache.count, memory_order_relaxed);
   for (uint32_t i = 0; i < n; i++) {
      if (kh_imp_cmdbuf_cache.entries[i].cls == (void *)cls) {
         os_unfair_lock_unlock(&kh_imp_cmdbuf_cache.lock);
         return &kh_imp_cmdbuf_cache.entries[i];
      }
   }
   if (n >= KH_IMP_MAX_CLASSES) {
      os_unfair_lock_unlock(&kh_imp_cmdbuf_cache.lock);
      return NULL;
   }
   struct kh_cmdbuf_imps *e = &kh_imp_cmdbuf_cache.entries[n];
   memset(e, 0, sizeof(*e));
   e->cls = (void *)cls;
   KH_IMP_FILL(e->sel_begin, e->begin, cls, @selector(beginCommandBufferWithAllocator:));
   KH_IMP_FILL(e->sel_end, e->end, cls, @selector(endCommandBuffer));
   atomic_store_explicit(&kh_imp_cmdbuf_cache.count, n + 1, memory_order_release);
   os_unfair_lock_unlock(&kh_imp_cmdbuf_cache.lock);
   return e;
}

void
kh_imp_class_counts(uint32_t *arg, uint32_t *render, uint32_t *compute,
                    uint32_t *cb)
{
   if (arg)
      *arg = atomic_load_explicit(&kh_imp_arg_cache.count, memory_order_acquire);
   if (render)
      *render = atomic_load_explicit(&kh_imp_render_cache.count, memory_order_acquire);
   if (compute)
      *compute = atomic_load_explicit(&kh_imp_compute_cache.count, memory_order_acquire);
   if (cb)
      *cb = atomic_load_explicit(&kh_imp_cmdbuf_cache.count, memory_order_acquire);
}

#undef KH_IMP_FILL

#include "kosm_host_multi.h"
#include "kosm_host_as2.h"
#include "kosm_host_tiles.h"
