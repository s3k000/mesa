/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Tiled resources: Metal's half (placement sparse). Part of kosm_host_extra.m.
 */

#define KH_TILE MTLSparsePageSize64

/* Whether the GPU has tiles of 64 KiB in the shapes every API that names
 * "standard" tiles means (Direct3D 12's and Vulkan's for 2D textures of one
 * sample), which the guest offers them as. */
bool
kh_x_tiles_supported(void *device)
{
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260400
   const char *off = getenv("GUESTHOUSE_KOSM_TILES");
   if (off && off[0] == '0')
      return false;
   if (@available(macOS 26.4, *)) {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      if (!dev.supportsPlacementSparse ||
          [dev sparseTileSizeInBytesForSparsePageSize:KH_TILE] != KOSM_TILE_BYTES)
         return false;
      static const struct { MTLPixelFormat format; uint16_t width, height; } want[] = {
         {MTLPixelFormatR8Unorm, 256, 256},      {MTLPixelFormatRG8Unorm, 256, 128},
         {MTLPixelFormatRGBA8Unorm, 128, 128},   {MTLPixelFormatRGBA16Float, 128, 64},
         {MTLPixelFormatRGBA32Float, 64, 64},    {MTLPixelFormatBC1_RGBA, 512, 256},
         {MTLPixelFormatBC7_RGBAUnorm, 256, 256}, {MTLPixelFormatDepth16Unorm, 256, 128},
         {MTLPixelFormatDepth32Float, 128, 128},
      };
      for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); i++) {
         const MTLSize s = [dev sparseTileSizeWithTextureType:MTLTextureType2DArray
                                                  pixelFormat:want[i].format
                                                  sampleCount:1
                                               sparsePageSize:KH_TILE];
         if (s.width != want[i].width || s.height != want[i].height || s.depth != 1)
            return false;
      }
      return true;
   }
#endif
   return false;
}

/* Tests: so many heaps get no memory. */
uint32_t kh_x_tile_heap_test_fail;

void *
kh_x_new_tile_heap(void *device, uint64_t size)
{
   if (kh_x_tile_heap_test_fail) {
      kh_x_tile_heap_test_fail--;
      return NULL;
   }
   @autoreleasepool {
      MTLHeapDescriptor *d = [[MTLHeapDescriptor new] autorelease];
      d.type = MTLHeapTypePlacement;
      d.storageMode = MTLStorageModePrivate;
      d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      d.maxCompatiblePlacementSparsePageSize = KH_TILE;
      d.size = size;
      return [(id<MTLDevice>)device newHeapWithDescriptor:d];
   }
}

void *
kh_x_new_tiled_buffer(void *device, uint64_t size)
{
   @autoreleasepool {
      id<MTLBuffer> b = [(id<MTLDevice>)device
              newBufferWithLength:size
                          options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked
          placementSparsePageSize:KH_TILE];
      if (b.sparseBufferTier == MTLBufferSparseTierNone) {
         [b release];
         return NULL;
      }
      return b;
   }
}

/* The texture, and what kosm_tiled_pack() says of it. The usage always has
 * PixelFormatView: without it Metal compresses a render target, and keeps a
 * part of the compressed data beside the tiles. Such a tile read through
 * another texture, or mapped to another place, is garbage (every pixel, M6). */
static id<MTLTexture>
new_tiled(id<MTLDevice> dev, const struct kosm_create_texture *t, MTLTextureUsage usage, MTLSparsePageSize page)
{
   MTLTextureDescriptor *d = [[MTLTextureDescriptor new] autorelease];
   d.textureType = (MTLTextureType)t->type;
   d.pixelFormat = (MTLPixelFormat)t->pixel_format;
   d.width = t->width;
   d.height = t->height;
   d.arrayLength = t->layers;
   d.mipmapLevelCount = t->levels;
   d.usage = usage | MTLTextureUsagePixelFormatView;
   d.storageMode = MTLStorageModePrivate;
   d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
   d.placementSparsePageSize = page;
   id<MTLTexture> tex = [dev newTextureWithDescriptor:d];
   if (tex.sparseTextureTier == MTLTextureSparseTierNone) {
      [tex release];
      return nil;
   }
   return tex;
}

void *
kh_x_new_tiled_texture(void *device, const struct kosm_create_texture *t, uint64_t *layout)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      const MTLSize tile = [dev sparseTileSizeWithTextureType:(MTLTextureType)t->type
                                                  pixelFormat:(MTLPixelFormat)t->pixel_format
                                                  sampleCount:1
                                               sparsePageSize:KH_TILE];
      if (!tile.width || !tile.height || tile.depth != 1 || (tile.width & (tile.width - 1)) ||
          (tile.height & (tile.height - 1)))
         return NULL;
      const uint8_t quarters = t->flags & (KOSM_TEXTURE_BLOCKS | KOSM_TEXTURE_CODES);
      if (quarters) {
         const MTLSize page = [dev sparseTileSizeWithTextureType:(MTLTextureType)t->type
                                                     pixelFormat:(MTLPixelFormat)t->pixel_format
                                                     sampleCount:1
                                                  sparsePageSize:MTLSparsePageSize16];
         if (page.width * 2 != tile.width || page.height * 2 != tile.height || page.depth != 1)
            return NULL;
      }
      /* the layout is that of the texture with the flag left out */
      id<MTLTexture> tex = new_tiled(dev, t, (MTLTextureUsage)t->usage, KH_TILE);
      if (!tex)
         return NULL;
      const NSUInteger first = MIN(tex.firstMipmapInTail, (NSUInteger)t->levels);
      const NSUInteger tail = first < t->levels
                                 ? (tex.tailSizeInBytes + KOSM_TILE_BYTES - 1) / KOSM_TILE_BYTES : 0;
      bool ok = first == t->levels || (tail && tail <= KOSM_MAX_RESOURCE_TILES);
      if (quarters) {
         [tex release];
         tex = !ok ? nil : new_tiled(dev, t, t->flags & KOSM_TEXTURE_CODES ? MTLTextureUsageShaderRead
                                                                          : (MTLTextureUsage)t->usage,
                                     MTLSparsePageSize16);
         ok = tex && MIN(tex.firstMipmapInTail, (NSUInteger)t->levels) >= first;
      }
      if (!ok) {
         [tex release];
         return NULL;
      }
      *layout = kosm_tiled_pack((uint32_t)first, (uint32_t)__builtin_ctzll(tile.width),
                                (uint32_t)__builtin_ctzll(tile.height), (uint32_t)tail);
      return tex;
   }
}

/* macOS 27.3 on an M6: taking tiles away does not reach the GPU's address
 * cache. It goes on reading and writing the old page, for as long as the GPU
 * stays awake, also behind barriers, events and a wait on the CPU. A tile
 * given to a resident resource, any one and from any queue, clears it (300 of
 * 300 reads stale without, and with one that is not resident; 0 of 300
 * with). A tile the guest gave to a hole after the unmap was not enough;
 * giving again where a tile is already always was. So a tile of the helper's
 * own is given again after each unmap. It is made once for the process, holds
 * 64 KiB, and is in the residency set of every context that has tiled resources. */
static const MTL4UpdateSparseBufferMappingOperation tiles_own_op = {
   .mode = MTLSparseTextureMappingModeMap, .bufferRange = {0, 1}, .heapOffset = 0,
};

/* Given once and waited for, so that the first time after an unmap is again, too. */
static void
tiles_own_first(id<MTLDevice> dev, id<MTLBuffer> buffer, id<MTLHeap> heap)
{
   id<MTL4CommandQueue> queue = [[dev newMTL4CommandQueue] autorelease];
   id<MTLSharedEvent> event = [[dev newSharedEvent] autorelease];
   [queue updateBufferMappings:buffer heap:heap operations:&tiles_own_op count:1];
   [queue signalEvent:event value:1];
   if (queue && event && ![event waitUntilSignaledValue:1 timeoutMS:2000])
      NSLog(@"kosm_host: the helper's own tile is not mapped yet");
}

bool
kh_x_tiles_own(void *device, void *own[2])
{
   static id<MTLBuffer> buffer;
   static id<MTLHeap> heap;
   static dispatch_once_t once;
   dispatch_once(&once, ^{
      heap = kh_x_new_tile_heap(device, KOSM_TILE_BYTES);
      buffer = kh_x_new_tiled_buffer(device, KOSM_TILE_BYTES);
      if (heap && buffer)
         tiles_own_first(device, buffer, heap);
   });
   own[0] = buffer;
   own[1] = heap;
   return buffer && heap;
}

static void
tiles_forget(id<MTL4CommandQueue> queue)
{
   void *own[2];
   if (!kh_x_tiles_own(queue.device, own))
      return;
   [queue updateBufferMappings:(id<MTLBuffer>)own[0] heap:(id<MTLHeap>)own[1] operations:&tiles_own_op count:1];
}

/* Queue-level updates, each between two event dependencies: without an event
 * Metal keeps no order between one call and the next (a tile taken from one
 * texture and given to a buffer ended up with neither). The block does step n
 * and says whether there are more. A command buffer behind them gives them an
 * ordinary completion number. Everything is
 * prepared before the first operation is submitted. The Metal objects the
 * completion block names stay alive until feedback. */
static bool
tiles_submit(struct kh_queue *q, const struct kh_work *w, bool (^update)(id<MTL4CommandQueue>, uint32_t n))
{
   id<MTL4CommandQueue> queue = q->mtl_queue;
   id<MTLDevice> dev = queue.device;
   id<MTLEvent> event = [[dev newEvent] autorelease];
   id<MTL4CommandAllocator> alloc = [[dev newCommandAllocator] autorelease];
   id<MTL4CommandBuffer> cb = [[dev newCommandBuffer] autorelease];
   MTL4CommitOptions *opts = [[MTL4CommitOptions new] autorelease];
   if (!event || !alloc || !cb || !opts)
      return false;
   [cb beginCommandBufferWithAllocator:alloc];
   id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
   if (!enc) {
      [cb endCommandBuffer];
      return false;
   }
   /* All that comes after on this queue sees what lies behind the tiles now, also
    * where the guest has no barrier of its own: Vulkan asks for none. */
   const MTLStages here = MTLStageBlit | MTLStageDispatch | MTLStageAccelerationStructure;
   [enc barrierAfterQueueStages:MTLStageResourceState beforeStages:here
              visibilityOptions:MTL4VisibilityOptionResourceAlias];
   [enc barrierAfterStages:here beforeQueueStages:MTLStageAll
         visibilityOptions:MTL4VisibilityOptionResourceAlias];
   [enc endEncoding];
   [cb endCommandBuffer];

   struct kh_ctx *ctx = q->ctx;
   uint32_t index = q->index, flags = w->flags;
   uint64_t no = w->commit_no;
   [opts addFeedbackHandler:^(id<MTL4CommitFeedback> result) {
      (void)cb; (void)alloc; (void)event;
      kh_commit_gpu_time(ctx, result.GPUStartTime, result.GPUEndTime);
      kh_commit_done(ctx, index, no, flags, (uint32_t)result.error.code,
                     result.GPUStartTime, result.GPUEndTime);
   }];

   uint64_t passed = 0;
   bool more = true;
   for (uint32_t n = 0; more; n++) {
      [queue signalEvent:event value:++passed];
      [queue waitForEvent:event value:passed];
      more = update(queue, n);
   }
   [queue signalEvent:event value:++passed];
   [queue waitForEvent:event value:passed];
   [queue commit:&cb count:1 options:opts];
   if (q->show_event) {
      [queue signalEvent:(id<MTLEvent>)q->show_event value:w->commit_no];
      q->show_signaled = w->commit_no;
   }
   return true;
}

/* Textures with pages of 16 KiB, a quarter of a tile. */

struct quarters {
   id<MTL4CommandQueue> queue;
   id<MTLTexture> texture;
   id<MTLHeap> heap; /* or nil to take away */
   MTL4UpdateSparseTextureMappingOperation u[64];
   uint32_t n;
};

static void
quarters_flush(struct quarters *w)
{
   if (w->n)
      [w->queue updateTextureMappings:w->texture heap:w->heap operations:w->u count:w->n];
   w->n = 0;
}

/* Boxes that do not meet, so between them there is no order to keep. */
static void
quarters_add(struct quarters *w, const struct kosm_tile_op *op, NSUInteger level, NSUInteger x, NSUInteger y,
             NSUInteger width, NSUInteger height, NSUInteger offset)
{
   w->u[w->n++] = (MTL4UpdateSparseTextureMappingOperation){
      .mode = w->heap ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap,
      .textureRegion = MTLRegionMake3D(x, y, 0, width, height, 1),
      .textureLevel = level, .textureSlice = op->slice, .heapOffset = w->heap ? offset : 0,
   };
   if (w->n == sizeof(w->u) / sizeof(w->u[0]))
      quarters_flush(w);
}

/* A tile of 64 KiB of a texture with 8 bytes a texel that shaders write is two
 * squares side by side, and one of blocks of 8 bytes two halves over each other:
 * the quarters in the middle are the other way round (M6: 324 sizes tried, those of
 * whole tiles right in every block in this order and wrong in half of them in
 * Metal's own). So each tile is mapped as two columns of two. */
static void
blocks_update(struct quarters *w, const struct kosm_tile_op *op)
{
   for (uint32_t i = 0; i < (uint32_t)op->width * op->height; i++) {
      const NSUInteger x = op->x + i % op->width, y = op->y + i / op->width;
      const NSUInteger offset = ((NSUInteger)op->heap_tile + i) * 4;
      quarters_add(w, op, 0, x * 2, y * 2, 1, 2, offset);
      quarters_add(w, op, 0, x * 2 + 1, y * 2, 1, 2, offset + 2);
   }
}

/* The twin of a texture that shaders write (KOSM_TEXTURE_CODES): what is behind its
 * pages does not matter as long as something is. So it is the context's own tile
 * behind all of them, and no order of two queues leaves a page in a heap the guest
 * has destroyed. With pages of 16 KiB its mip tail never begins before the other's
 * (72,000 sizes tried). Whatever it has from there on goes together (kh_twin_tail()
 * says when). */
static void
codes_update(struct quarters *w, const struct kosm_tile_op *op, uint32_t tail)
{
   id<MTLTexture> t = w->texture;
   const MTLSize page = [t.device sparseTileSizeWithTextureType:t.textureType pixelFormat:t.pixelFormat
                                                    sampleCount:1 sparsePageSize:MTLSparsePageSize16];
   if (op->level < tail) {
      const NSUInteger across = (MAX(t.width >> op->level, 1) + page.width - 1) / page.width;
      const NSUInteger down = (MAX(t.height >> op->level, 1) + page.height - 1) / page.height;
      for (uint32_t i = 0; i < (uint32_t)op->width * op->height; i++) {
         const NSUInteger x = (op->x + i % op->width) * 2, y = (op->y + i / op->width) * 2;
         quarters_add(w, op, op->level, x, y, MIN(across - x, 2), MIN(down - y, 2), 0);
      }
      return;
   }
   const NSUInteger own = MIN(t.firstMipmapInTail, t.mipmapLevelCount);
   for (NSUInteger l = tail; l < own; l++) {
      const NSUInteger across = (MAX(t.width >> l, 1) + page.width - 1) / page.width;
      const NSUInteger down = (MAX(t.height >> l, 1) + page.height - 1) / page.height;
      for (NSUInteger i = 0; i < across * down; i++)
         quarters_add(w, op, l, i % across, i / across, 1, 1, 0);
   }
   if (own < t.mipmapLevelCount)
      for (NSUInteger i = 0; i < (t.tailSizeInBytes + 16383) / 16384; i++)
         quarters_add(w, op, own, i, 0, 1, 1, 0);
}

bool
kh_x_tiles_commit(struct kh_queue *q, const struct kh_work *w)
{
   @autoreleasepool {
      const struct kh_tile_batch *b = w->tiles;
      __block bool taken = false;
      return tiles_submit(q, w, ^bool(id<MTL4CommandQueue> queue, uint32_t n) {
         if (n == b->count) { /* only after an unmap */
            tiles_forget(queue);
            return false;
         }
         const struct kosm_tile_op *op = &b->ops[n].op;
         const bool map = b->ops[n].heap != NULL;
         const MTLSparseTextureMappingMode mode = map ? MTLSparseTextureMappingModeMap
                                                      : MTLSparseTextureMappingModeUnmap;
         id<MTLHeap> heap = (id<MTLHeap>)b->ops[n].heap;
         if (b->ops[n].resource->kind == KH_BUFFER) {
            const MTL4UpdateSparseBufferMappingOperation u = {
               .mode = mode, .bufferRange = NSMakeRange(op->x, op->width), .heapOffset = op->heap_tile,
            };
            [queue updateBufferMappings:(id<MTLBuffer>)b->ops[n].resource->mtl
                                   heap:heap operations:&u count:1];
         } else if (b->ops[n].flags & (KOSM_TEXTURE_BLOCKS | KOSM_TEXTURE_CODES)) {
            struct quarters w = {.queue = queue, .texture = (id<MTLTexture>)b->ops[n].resource->mtl, .heap = heap};
            if (b->ops[n].flags & KOSM_TEXTURE_BLOCKS)
               blocks_update(&w, op);
            else
               codes_update(&w, op, b->ops[n].tail);
            quarters_flush(&w);
         } else {
            const MTL4UpdateSparseTextureMappingOperation u = {
               .mode = mode,
               .textureRegion = MTLRegionMake3D(op->x, op->y, 0, op->width, op->height, 1),
               .textureLevel = op->level, .textureSlice = op->slice, .heapOffset = op->heap_tile,
            };
            [queue updateTextureMappings:(id<MTLTexture>)b->ops[n].resource->mtl
                                    heap:heap operations:&u count:1];
         }
         taken |= !map;
         return n + 1 < b->count || taken;
      });
   }
}

/* The experimental sparse buffers' (KOSM_COMMIT_SPARSE_BUFFER). */
bool
kh_x_sparse_bind(struct kh_queue *q, const struct kh_work *w)
{
   @autoreleasepool {
      const bool map = w->bind.heap_page != KOSM_SPARSE_UNMAP;
      return tiles_submit(q, w, ^bool(id<MTL4CommandQueue> queue, uint32_t n) {
         if (n) {
            tiles_forget(queue);
            return false;
         }
         const MTL4UpdateSparseBufferMappingOperation op = {
            .mode = map ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap,
            .bufferRange = NSMakeRange(w->bind.first_page, w->bind.page_count),
            .heapOffset = map ? w->bind.heap_page : 0,
         };
         [queue updateBufferMappings:(id<MTLBuffer>)w->sparse_buffer->mtl
                                heap:map ? (id<MTLHeap>)w->sparse_buffer->sparse_heap->mtl : nil
                          operations:&op count:1];
         return !map;
      });
   }
}
