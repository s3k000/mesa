/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, the tiled resource records (PROTOCOL.md, "Tiled resources"):
 * buffers and textures whose memory is given and taken in tiles of 64 KiB.
 * All of it only with KOSM_FEATURE2_TILES. Beside kosm_records.h.
 */
#ifndef KOSM_TILES_H
#define KOSM_TILES_H

#include "kosm_records.h"

#define KOSM_TILE_BYTES 65536u
#define KOSM_MAX_RESOURCE_TILES (1u << 22) /* 256 GiB of addresses */
#define KOSM_MAX_CONTEXT_TILES  (1u << 24)

/* CREATE_HEAP kind: a private placement heap whose tiles can be mapped, and
 * in which CREATE_BUFFER places buffers as in kind KOSM_HEAP_PLACEMENT. Its
 * size is whole tiles, at most max_buffer_length. */
#define KOSM_HEAP_TILES 3u

/* CREATE_BUFFER arg: whole tiles of addresses with nothing behind them.
 * heap_id and offset 0, options 0x20. A texel buffer may lie over it. */
#define KOSM_BUFFER_TILED 2u

/* CREATE_TEXTURE flag: a texture with nothing behind it. 2D, 2D array, cube
 * or cube array, one sample; memory is KOSM_REGION_PRIVATE and 0. */
#define KOSM_TEXTURE_TILED (1u << 3)

/* Beside it: the bytes of each tile are in the order that a compressed texture
 * with blocks of 8 bytes has its blocks in, so that the two show the same with
 * the same tiles. 2D or 2D array, one level, a colour format of 8 bytes that is
 * not compressed, whole tiles (128 by 64 texels). For blocks of 16 bytes any
 * texture of such a format has that order. */
#define KOSM_TEXTURE_BLOCKS (1u << 4)

/* Beside KOSM_TEXTURE_TILED and with write usage: a twin of the texture these fields
 * would make without this flag, with the same tiles and levels. Its texels mean
 * nothing and no one writes them, but a shader's read of it has the right residency
 * code when every operation on the first is done to it too. A guest's shaders must
 * not ask a tiled texture with write usage itself: Metal has wrong codes for it, and
 * the GPU may look for them where there is no memory (M6, macOS 27.3), a page fault
 * that ends the context. Reads that do not ask are not affected.
 *
 * The helper cannot see what a shader asks. So a tiled texture with write usage names
 * its twin, made before, in linear_stride (0 for all others). Without a twin of the
 * same type, format, size and levels there is no texture: its value has a status. The
 * twin stays as long as the texture does.
 *
 * The levels of the twin from the mip tail on say "resident" when all tiles of the
 * slice's tail are mapped. */
#define KOSM_TEXTURE_CODES (1u << 5)

/* COMMIT flag: no streams, but 1 to KOSM_TILE_OPS_MAX struct kosm_tile_op
 * behind the header, done in their order at the commit's place in its queue.
 * The count nibble is 0. */
#define KOSM_COMMIT_TILES (1u << 3)
#define KOSM_TILE_OPS_MAX 32u

/* A box of a resource's tiles gets the heap's tiles from heap_tile on, in
 * the order x, then y; heap 0 takes away what is behind it. In a texture's
 * mip tail (level = its first level, of any slice) x counts the tail's tiles
 * and y is 0, height 1. In a buffer x counts tiles; the rest is 0, height 1. */
struct kosm_tile_op {
   uint32_t resource;         /* KH_BUFFER or KH_TEXTURE, no view */
   uint32_t heap;             /* a heap of kind KOSM_HEAP_TILES, or 0 */
   uint32_t heap_tile;        /* 0 with heap 0 */
   uint32_t x, width;
   uint16_t y, height;
   uint16_t slice, level;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_tile_op) == 28, "tile op");

/* KOSM_OP_QUERY_TILED_TEXTURE, arg 0: what a texture with these fields would
 * be as a tiled one. The answer comes in the value slot, 0 with a status if
 * Metal has no such texture. The slot is the guest's as an id's is. */
struct kosm_query_tiled_texture {
   uint32_t hdr;
   uint32_t slot;
   uint32_t serial;
   uint32_t width, height, layers;
   uint16_t pixel_format;
   uint8_t type;
   uint8_t levels;
   uint32_t usage;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_query_tiled_texture) == 32, "query tiled texture");

/* The answer: the first level in the mip tail (levels, if there is none),
 * the tile's size in texels as powers of two, and the tiles of one slice's
 * tail. */
static inline uint64_t
kosm_tiled_pack(uint32_t tail_level, uint32_t w_log2, uint32_t h_log2, uint32_t tail_tiles)
{
   return tail_level | w_log2 << 8 | h_log2 << 16 | 1u << 24 | (uint64_t)tail_tiles << 32;
}
static inline uint32_t kosm_tiled_tail_level(uint64_t v) { return v & 0xffu; }
static inline uint32_t kosm_tiled_width(uint64_t v) { return 1u << (v >> 8 & 0x1fu); }
static inline uint32_t kosm_tiled_height(uint64_t v) { return 1u << (v >> 16 & 0x1fu); }
static inline uint32_t kosm_tiled_tail_tiles(uint64_t v) { return (uint32_t)(v >> 32); }

#endif
