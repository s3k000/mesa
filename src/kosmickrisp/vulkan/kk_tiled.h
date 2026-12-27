/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Sparse buffers and 2D images on Kosmodrom's tiled resources
 * (bridge/remote/kosm_tiles_guest.h): tiles of 64 KiB, bound from ordinary
 * device-local memory. The older experiment beside it (KK_SPARSE_R64,
 * pdev->sparse_types) has pages of 16 KiB from a heap of its own.
 */
#ifndef KK_TILED_H
#define KK_TILED_H 1

#include "kk_private.h"

#include "vulkan/vulkan_core.h"

#include "kosmickrisp/bridge/mtl_types.h"

struct kk_device;
struct kk_image;
struct kk_physical_device;
struct kk_queue;
struct vk_features;
struct vk_properties;
struct vk_queue_submit;

#define KK_TILE_B 65536u

/* All of an image's tiles have a number: layer by layer, in it level by level,
 * in a level row by row, then the layer's mip tail. That number times
 * KK_TILE_B is what Vulkan calls the resource's offset. */
struct kk_image_tiles {
   uint32_t tile_w, tile_h;           /* texels */
   uint32_t tail_level, tail_tiles;   /* of a layer; tail_level is levels if none */
   uint32_t layer_tiles;
   uint32_t first[17], w[17], h[17];
   /* With the same tiles bound as the image's texture: of a compressed image that
    * may have views in formats of its blocks' size, a texture of the blocks. And if
    * shaders may write the image, or the blocks, a twin that shaders ask for the
    * residency codes (kosm_tiles.h, KOSM_TEXTURE_CODES). */
   mtl_texture *blocks, *codes;
};

/* Fills in features and limits when the helper has tiles. */
bool kk_tiled_offer(struct kk_physical_device *pdev, struct vk_features *features,
                    struct vk_properties *properties);

bool kk_tiled_image_supported(const struct kk_physical_device *pdev, VkFormat format,
                              VkImageType type, VkImageTiling tiling,
                              VkSampleCountFlagBits samples, VkImageUsageFlags2KHR usage,
                              VkImageCreateFlags2KHR flags);
/* {0} for a format without tiles */
VkSparseImageFormatProperties kk_tiled_format_properties(VkFormat format);

/* The image's numbers, asked of the helper; its texture, with nothing bound. */
VkResult kk_tiled_image_init(struct kk_device *dev, struct kk_image *image);
VkResult kk_tiled_image_create(struct kk_device *dev, struct kk_image *image);
uint64_t kk_tiled_image_size(const struct kk_image *image);
VkSparseImageMemoryRequirements kk_tiled_image_requirements(const struct kk_image *image);

/* Metal tells the residency code of a texture's read, not of a buffer's. So a
 * sparse buffer that may have texel views has a texture beside it that nothing
 * reads or writes the texels of, and every binding of the buffer binds the same
 * memory to the texture's tiles: tile n of the buffer is the one at n %
 * KK_RESIDENCY_COLS, n / KK_RESIDENCY_COLS % KK_RESIDENCY_ROWS of the layer
 * n / (KK_RESIDENCY_COLS * KK_RESIDENCY_ROWS). */
#define KK_RESIDENCY_TEXELS 64u /* a tile's side with 16 bytes a texel */
#define KK_RESIDENCY_COLS   256u
#define KK_RESIDENCY_ROWS   256u
struct kk_buffer;
VkResult kk_tiled_buffer_residency_create(struct kk_device *dev, struct kk_buffer *buffer);

VkResult kk_tiled_queue_bind(struct kk_queue *queue, const struct vk_queue_submit *submit,
                             bool *bound);

#endif
