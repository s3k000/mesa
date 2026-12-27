/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: tiled resources (kosm_tiles.h) for the driver above
 * the seam. Memory here is a heap of mtl_new_heap_pageless(), any such heap:
 * a program binds tiles from the memory it already has.
 */
#ifndef KOSM_TILES_GUEST_H
#define KOSM_TILES_GUEST_H

#include <stdbool.h>
#include <stdint.h>

#include "../mtl_types.h"
#include "kosm_tiles.h"

struct kk_image_layout;

bool kosm_tiles_supported(mtl_device *device);

/* From now on private memory of a tile and more is made so that its tiles can be
 * mapped, and buffers bound to it share the bytes with tiled ones: where a buffer
 * takes nearly all of it, and everywhere from the first tiled resource on. Such memory
 * is there whole. All other stays as it is, with bytes only where a buffer lies; tiles
 * taken from it later are apart from those. */
void kosm_tiles_enable(mtl_device *device);

/* What a texture of this layout would be as a tiled one. */
struct kosm_tiled_layout {
   uint32_t tile_width, tile_height; /* texels */
   uint32_t tail_level;              /* the first level in the tail, or levels */
   uint32_t tail_tiles;              /* of one layer */
};
bool kosm_tiled_layout_query(mtl_device *device, const struct kk_image_layout *layout,
                             struct kosm_tiled_layout *out);

/* Both with nothing behind them. */
mtl_buffer *kosm_tiled_buffer(mtl_device *device, uint64_t size);
uint64_t kosm_tiled_buffer_most(mtl_device *device); /* the largest */
/* One that shaders may write needs its twin for the residency codes, made before. */
bool kosm_tiled_texture_needs_codes(const struct kk_image_layout *layout);
mtl_texture *kosm_tiled_texture_codes(mtl_device *device, const struct kk_image_layout *layout);
mtl_texture *kosm_tiled_texture(mtl_device *device, const struct kk_image_layout *layout, mtl_texture *codes);
/* One of the blocks of a compressed one, KOSM_TEXTURE_BLOCKS where that is needed. */
mtl_texture *kosm_tiled_texture_of_blocks(mtl_device *device, const struct kk_image_layout *layout,
                                          mtl_texture *codes);

/* Tiles to change, gathered and sent as commits of the queue, in order. One
 * of buffer and texture; no heap takes away. Coordinates are in tiles; in a
 * buffer and in a texture's tail only x. */
struct kosm_tiles_batch {
   mtl_command_queue *queue;
   uint32_t count;
   struct kosm_tile_op ops[KOSM_TILE_OPS_MAX];
};
struct kosm_tiles_box {
   mtl_buffer *buffer;
   mtl_texture *texture;
   uint32_t level, slice, x, y, width, height;
};
bool kosm_tiles_map(struct kosm_tiles_batch *batch, const struct kosm_tiles_box *box,
                    mtl_heap *heap, uint64_t heap_offset);
/* What is left in the batch. False when the device is lost. */
bool kosm_tiles_flush(struct kosm_tiles_batch *batch);

#endif
