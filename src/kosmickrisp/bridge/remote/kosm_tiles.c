/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: tiled resources (PROTOCOL.md, "Tiled resources").
 */
#include "kosm_guest.h"
#include "kosm_tiles_guest.h"

#include <stdlib.h>
#include <string.h>

#include "kk_image_layout.h"
#include "util/u_math.h"

bool
kosm_tiles_supported(mtl_device *device)
{
   const struct kosm_device *dev = device;
#if defined(_WIN32) && !defined(_WIN64)
   return false; /* no room for the addresses */
#else
   const char *off = getenv("KK_KOSM_TILES");
   return (dev->caps->features2 & KOSM_FEATURE2_TILES) &&
          dev->caps->sparse_tile_bytes == KOSM_TILE_BYTES &&
          dev->private_mode == KOSM_PRIVATE_PAGES && !(off && !strcmp(off, "0"));
#endif
}

void
kosm_tiles_enable(mtl_device *device)
{
   struct kosm_device *dev = device;
   __atomic_store_n(&dev->tiled_heaps, true, __ATOMIC_RELEASE);
}

bool
kosm_tiled_layout_query(mtl_device *device, const struct kk_image_layout *layout,
                        struct kosm_tiled_layout *out)
{
   struct kosm_device *dev = device;
   struct kosm_hobj slot = {.id = kosm_new_id(dev, true)};
   if (!slot.id)
      return false;
   const struct kosm_query_tiled_texture r = {
      .hdr = KOSM_HDR(KOSM_OP_QUERY_TILED_TEXTURE, KOSM_WORDS(r), 0),
      .slot = slot.id,
      .serial = kosm_next_serial(dev),
      .width = layout->width_px,
      .height = layout->height_px,
      .layers = layout->layers,
      .pixel_format = (uint16_t)layout->format.mtl,
      .type = (uint8_t)layout->type,
      .levels = layout->levels,
      .usage = layout->usage,
   };
   kosm_ring_write(dev, &r, sizeof(r), true);
   uint32_t status;
   const uint64_t v = kosm_value_wait_status(dev, slot.id, r.serial, &status);
   kosm_release_value_id(dev, slot.id);
   if (!v)
      return false;
   *out = (struct kosm_tiled_layout){
      .tile_width = kosm_tiled_width(v),
      .tile_height = kosm_tiled_height(v),
      .tail_level = kosm_tiled_tail_level(v),
      .tail_tiles = kosm_tiled_tail_tiles(v),
   };
   return true;
}

/* The heap tiles come from, made if a buffer has not made it yet, and beside the
 * memory's own if that has buffers in it and is not of tiles. */
static uint32_t
heap_tiles(struct kosm_heap *heap)
{
   struct kosm_device *dev = heap->dev;
   if (heap->region || heap->size < KOSM_TILE_BYTES)
      return 0; /* memory with pages of the guest's */
   pthread_mutex_lock(&dev->priv_lock);
   uint32_t id = 0;
   if (heap->range.id ? heap->tiles : kosm_heap_range(heap, true))
      id = heap->range.id;
   else if (heap->range.id && (heap->apart.id || kosm_heap_tiles_apart(heap)))
      id = heap->apart.id;
   pthread_mutex_unlock(&dev->priv_lock);
   return id;
}

bool
kosm_tiles_flush(struct kosm_tiles_batch *batch)
{
   struct kosm_queue *q = batch->queue;
   struct kosm_device *dev = q->dev;
   if (!batch->count)
      return kosm_device_ok(dev);
   struct {
      struct kosm_commit commit;
      struct kosm_tile_op ops[KOSM_TILE_OPS_MAX];
   } rec;
   const uint32_t body = batch->count * sizeof(rec.ops[0]);
   const uint32_t bytes = sizeof(rec.commit) + body;
   rec.commit = (struct kosm_commit){
      .hdr = KOSM_HDR(KOSM_OP_COMMIT, bytes / 4, q->index | KOSM_COMMIT_TILES << 8)};
   memcpy(rec.ops, batch->ops, body);
   batch->count = 0;
   kosm_queue_commit_record(q, &rec.commit, bytes);
   return kosm_device_ok(dev);
}

bool
kosm_tiles_map(struct kosm_tiles_batch *batch, const struct kosm_tiles_box *box,
               mtl_heap *heap, uint64_t heap_offset)
{
   struct kosm_heap *from = heap;
   const struct kosm_buffer *b = box->buffer;
   const struct kosm_texture *t = box->texture;
   uint32_t id = 0;
   if (from) {
      const uint64_t end = heap_offset + (uint64_t)box->width * box->height * KOSM_TILE_BYTES;
      id = heap_tiles(from);
      if (!id || heap_offset % KOSM_TILE_BYTES ||
          end > kosm_heap_tile_bytes(from))
         return false;
   }
   if (batch->count == KOSM_TILE_OPS_MAX && !kosm_tiles_flush(batch))
      return false;
   batch->ops[batch->count++] = (struct kosm_tile_op){
      .resource = b ? b->sparse.id : t->h.id,
      .heap = id,
      .heap_tile = id ? (uint32_t)(heap_offset / KOSM_TILE_BYTES) : 0,
      .x = box->x,
      .width = box->width,
      .y = (uint16_t)box->y,
      .height = (uint16_t)box->height,
      .slice = (uint16_t)box->slice,
      .level = (uint16_t)box->level,
   };
   return true;
}
