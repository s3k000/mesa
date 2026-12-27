/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#include "kk_tiled.h"

#include "kk_buffer.h"
#include "kk_device.h"
#include "kk_device_memory.h"
#include "kk_format.h"
#include "kk_image.h"
#include "kk_physical_device.h"
#include "kk_queue.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/remote/kosm_tiles_guest.h"
#include "vk_format.h"

static_assert(KK_TILE_B == KOSM_TILE_BYTES, "one tile");

bool
kk_tiled_offer(struct kk_physical_device *pdev, struct vk_features *features,
               struct vk_properties *properties)
{
   if (!kosm_tiles_supported(pdev->mtl_dev_handle))
      return false;
   features->sparseBinding = true;
   features->sparseResidencyBuffer = true;
   features->sparseResidencyImage2D = true;
   features->sparseResidencyAliased = true;
   features->shaderResourceResidency = KK_AIR; /* nir_to_msl.c has no residency codes */
   properties->sparseAddressSpaceSize = (uint64_t)KOSM_MAX_CONTEXT_TILES * KK_TILE_B;
   /* The helper offers tiles only in these shapes (kh_x_tiles_supported). */
   properties->sparseResidencyStandard2DBlockShape = true;
   /* Metal: reads of nothing give 0 and writes are dropped, but only when the
    * caches are flushed, which every barrier does. Until then the same address
    * reads what was written there. Vulkan has that for one invocation without
    * volatile, Direct3D 12 at tier 2 for any. What is not covered by Vulkan's
    * words: a volatile load, or another invocation of the same dispatch. */
   properties->sparseResidencyNonResidentStrict = true;
   return true;
}

/* The standard block shapes for 2D images of one sample. */
VkSparseImageFormatProperties
kk_tiled_format_properties(VkFormat format)
{
   static const uint16_t shape[5][2] = {{256, 256}, {256, 128}, {128, 128}, {128, 64}, {64, 64}};
   const VkImageAspectFlags aspects = vk_format_aspects(format);
   const unsigned bytes = vk_format_get_blocksize(format);
   if ((aspects != VK_IMAGE_ASPECT_COLOR_BIT && aspects != VK_IMAGE_ASPECT_DEPTH_BIT) ||
       !util_is_power_of_two_nonzero(bytes) || bytes > 16 ||
       (vk_format_is_compressed(format) && !vk_format_is_block_compressed(format)))
      return (VkSparseImageFormatProperties){0};
   const uint16_t *s = shape[util_logbase2(bytes)];
   return (VkSparseImageFormatProperties){
      .aspectMask = aspects,
      .imageGranularity = {s[0] * vk_format_get_blockwidth(format),
                           s[1] * vk_format_get_blockheight(format), 1},
   };
}

bool
kk_tiled_image_supported(const struct kk_physical_device *pdev, VkFormat format,
                         VkImageType type, VkImageTiling tiling, VkSampleCountFlagBits samples,
                         VkImageUsageFlags2KHR usage, VkImageCreateFlags2KHR flags)
{
   if (!pdev->tiled || type != VK_IMAGE_TYPE_2D || tiling != VK_IMAGE_TILING_OPTIMAL ||
       samples != VK_SAMPLE_COUNT_1_BIT || kk_format_is_r64_integer(format) ||
       (flags & (VK_IMAGE_CREATE_DISJOINT_BIT | VK_IMAGE_CREATE_PROTECTED_BIT)) ||
       ((flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) &&
        !vk_format_is_block_compressed(format)) ||
       (usage & (VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)))
      return false;
   if (!kk_tiled_format_properties(format).aspectMask)
      return false;
   const struct kk_va_format *va = kk_get_va_format(vk_format_to_pipe_format(format));
   return va && va->mtl_pixel_format;
}

VkResult
kk_tiled_image_init(struct kk_device *dev, struct kk_image *image)
{
   struct kk_image_layout *layout = &image->planes[0].layout;
   struct kosm_tiled_layout is;
   if (image->vk.create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) /* the views write */
      layout->usage &= ~(MTL_TEXTURE_USAGE_SHADER_WRITE | MTL_TEXTURE_USAGE_SHADER_ATOMIC);
   if (image->plane_count != 1 || layout->linear ||
       !kosm_tiled_layout_query(dev->mtl_handle, layout, &is))
      return vk_errorf(dev, VK_ERROR_FORMAT_NOT_SUPPORTED, "no tiled texture of this form");

   struct kk_image_tiles *t =
      vk_zalloc(&dev->vk.alloc, sizeof(*t), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!t)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   image->tiles = t;
   t->tile_w = is.tile_width;
   t->tile_h = is.tile_height;
   t->tail_level = MIN2(is.tail_level, image->vk.mip_levels);
   t->tail_tiles = t->tail_level < image->vk.mip_levels ? is.tail_tiles : 0;
   for (uint32_t l = 0; l < t->tail_level; l++) {
      t->first[l] = t->layer_tiles;
      t->w[l] = DIV_ROUND_UP(u_minify(image->vk.extent.width, l), t->tile_w);
      t->h[l] = DIV_ROUND_UP(u_minify(image->vk.extent.height, l), t->tile_h);
      t->layer_tiles += t->w[l] * t->h[l];
   }
   if (t->tail_tiles) {
      t->first[t->tail_level] = t->layer_tiles;
      t->w[t->tail_level] = t->tail_tiles;
      t->h[t->tail_level] = 1;
      t->layer_tiles += t->tail_tiles;
   }
   return VK_SUCCESS;
}

/* The twin of the texture with this layout, before that. */
static VkResult
create_codes(struct kk_device *dev, struct kk_image *image, const struct kk_image_layout *layout)
{
   if (!kosm_tiled_texture_needs_codes(layout))
      return VK_SUCCESS;
   image->tiles->codes = kosm_tiled_texture_codes(dev->mtl_handle, layout);
   return image->tiles->codes ? VK_SUCCESS : vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

/* Metal has no view of a compressed texture in another kind of format, but a
 * tiled texture of the blocks can have the same tiles (kosm_tiles.h,
 * KOSM_TEXTURE_BLOCKS). Both have the bytes of a tile in the same order as long as
 * every tile is full: 324 sizes tried on an M6 for blocks of 8 and of 16 bytes.
 * With a tile that sticks out over the edge, or in a mip tail, the order is
 * another one, so those are refused. */
static VkResult
create_blocks(struct kk_device *dev, struct kk_image *image)
{
   struct kk_image_tiles *t = image->tiles;
   if (image->vk.extent.width % t->tile_w || image->vk.extent.height % t->tile_h ||
       image->vk.mip_levels != 1)
      return vk_errorf(dev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "views of the blocks of a sparse image with a tile that is not full");
   struct kk_image_layout layout = image->planes[0].layout;
   layout.width_px /= vk_format_get_blockwidth(image->vk.format);
   layout.height_px /= vk_format_get_blockheight(image->vk.format);
   layout.format.pipe = vk_format_get_blocksize(image->vk.format) == 8 ? PIPE_FORMAT_R32G32_UINT
                                                                       : PIPE_FORMAT_R32G32B32A32_UINT;
   layout.format.mtl = kk_get_va_format(layout.format.pipe)->mtl_pixel_format;
   layout.usage |= MTL_TEXTURE_USAGE_SHADER_READ | MTL_TEXTURE_USAGE_SHADER_WRITE |
                   MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW;
   const VkResult result = create_codes(dev, image, &layout);
   if (result != VK_SUCCESS)
      return result;
   t->blocks = kosm_tiled_texture_of_blocks(dev->mtl_handle, &layout, t->codes);
   return t->blocks ? VK_SUCCESS : vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

VkResult
kk_tiled_image_create(struct kk_device *dev, struct kk_image *image)
{
   struct kk_image_plane *plane = &image->planes[0];
   const bool blocks = image->vk.create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
   VkResult result = blocks ? VK_SUCCESS : create_codes(dev, image, &plane->layout);
   if (result != VK_SUCCESS)
      return result;
   plane->mtl_handle = kosm_tiled_texture(dev->mtl_handle, &plane->layout, image->tiles->codes);
   if (!plane->mtl_handle)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   if (image->vk.base.object_name)
      mtl_resource_set_label(plane->mtl_handle, image->vk.base.object_name);
   return blocks ? create_blocks(dev, image) : VK_SUCCESS;
}

uint64_t
kk_tiled_image_size(const struct kk_image *image)
{
   return (uint64_t)image->tiles->layer_tiles * image->vk.array_layers * KK_TILE_B;
}

VkSparseImageMemoryRequirements
kk_tiled_image_requirements(const struct kk_image *image)
{
   const struct kk_image_tiles *t = image->tiles;
   VkSparseImageMemoryRequirements r = {
      .formatProperties = kk_tiled_format_properties(image->vk.format),
      .imageMipTailFirstLod = t->tail_level,
   };
   if (t->tail_tiles) {
      r.imageMipTailSize = (uint64_t)t->tail_tiles * KK_TILE_B;
      r.imageMipTailOffset = (uint64_t)t->first[t->tail_level] * KK_TILE_B;
      r.imageMipTailStride = (uint64_t)t->layer_tiles * KK_TILE_B;
   }
   return r;
}

VkResult
kk_tiled_buffer_residency_create(struct kk_device *dev, struct kk_buffer *buffer)
{
   if (!(buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT) ||
       !(buffer->vk.usage & (VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT |
                             VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT)))
      return VK_SUCCESS;
   const uint64_t tiles = DIV_ROUND_UP(buffer->vk.size, KK_TILE_B);
   const uint32_t layer = KK_RESIDENCY_COLS * KK_RESIDENCY_ROWS;
   const enum pipe_format format = PIPE_FORMAT_R32G32B32A32_UINT;
   const struct kk_image_layout layout = {
      .width_px = (uint32_t)MIN2(tiles, KK_RESIDENCY_COLS) * KK_RESIDENCY_TEXELS,
      .height_px = (uint32_t)MIN2(DIV_ROUND_UP(tiles, KK_RESIDENCY_COLS), KK_RESIDENCY_ROWS) *
                   KK_RESIDENCY_TEXELS,
      .depth_px = 1,
      .layers = (uint32_t)DIV_ROUND_UP(tiles, layer),
      .type = MTL_TEXTURE_TYPE_2D_ARRAY,
      .sample_count_sa = 1,
      .levels = 1,
      .usage = MTL_TEXTURE_USAGE_SHADER_READ,
      .format = {.pipe = format, .mtl = kk_get_va_format(format)->mtl_pixel_format},
      .swizzle = {PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W},
   };
   buffer->residency = kosm_tiled_texture(dev->mtl_handle, &layout, NULL);
   if (!buffer->residency)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   buffer->residency_gpu_resource_id = mtl_texture_get_gpu_resource_id(buffer->residency);
   return VK_SUCCESS;
}

/* ---- vkQueueBindSparse -------------------------------------------------- */

struct bind {
   struct kk_queue *queue;
   struct kosm_tiles_batch batch;
};

/* Width by height tiles from box on get memory from offset on. */
static VkResult
bind_box(struct bind *b, const struct kosm_tiles_box *box, VkDeviceMemory memory, uint64_t offset)
{
   VK_FROM_HANDLE(kk_device_memory, mem, memory);
   const uint64_t bytes = (uint64_t)box->width * box->height * KK_TILE_B;
   mtl_heap *heap = NULL;
   if (mem) {
      if (!mem->bo || !mem->bo->mtl_handle || offset % KK_TILE_B ||
          offset > align64(mem->vk.size, KK_TILE_B) ||
          bytes > align64(mem->vk.size, KK_TILE_B) - offset)
         return vk_queue_set_lost(&b->queue->vk, "sparse binding outside its memory");
      heap = mem->bo->mtl_handle;
   }
   if (!kosm_tiles_map(&b->batch, box, heap, offset))
      return vk_queue_set_lost(&b->queue->vk, heap ? "sparse binding of memory of another type"
                                                   : "sparse binding");
   return VK_SUCCESS;
}

/* The same tiles of an image, and of the textures of its blocks. */
static VkResult
bind_image_tiles(struct bind *b, const struct kk_image *image, struct kosm_tiles_box box,
                 VkDeviceMemory memory, uint64_t offset)
{
   box.texture = image->planes[0].mtl_handle;
   VkResult result = bind_box(b, &box, memory, offset);
   mtl_texture *more[2] = {image->tiles->blocks, image->tiles->codes};
   for (uint32_t i = 0; i < 2 && result == VK_SUCCESS; i++) {
      box.texture = more[i];
      if (box.texture)
         result = bind_box(b, &box, memory, offset);
   }
   return result;
}

/* Tiles by their number, from any to any: whole rows as one box. */
static VkResult
bind_numbers(struct bind *b, const struct kk_image *image, uint64_t n, uint64_t count,
             VkDeviceMemory memory, uint64_t offset)
{
   const struct kk_image_tiles *t = image->tiles;
   const uint32_t levels = t->tail_level + (t->tail_tiles ? 1 : 0);
   while (count) {
      const uint32_t layer = (uint32_t)(n / t->layer_tiles), in = (uint32_t)(n % t->layer_tiles);
      uint32_t l = levels - 1;
      while (t->first[l] > in)
         l--;
      const uint32_t at = in - t->first[l], x = at % t->w[l], y = at / t->w[l];
      struct kosm_tiles_box box = {
         .level = l, .slice = layer, .x = x, .y = y,
         .width = (uint32_t)MIN2(count, t->w[l] - x), .height = 1};
      if (x == 0 && count >= t->w[l])
         box.height = (uint32_t)MIN2(count / t->w[l], t->h[l] - y);
      const VkResult result = bind_image_tiles(b, image, box, memory, offset);
      if (result != VK_SUCCESS)
         return result;
      const uint32_t done = box.width * box.height;
      n += done;
      count -= done;
      offset += memory ? (uint64_t)done * KK_TILE_B : 0;
   }
   return VK_SUCCESS;
}

/* The same for the texture beside a buffer (kk_tiled.h). */
static VkResult
bind_residency(struct bind *b, const struct kk_buffer *buffer, uint64_t n, uint64_t count,
               VkDeviceMemory memory, uint64_t offset)
{
   while (buffer->residency && count) {
      const uint32_t layer = KK_RESIDENCY_COLS * KK_RESIDENCY_ROWS;
      const uint32_t in = (uint32_t)(n % layer);
      struct kosm_tiles_box box = {
         .texture = buffer->residency, .slice = (uint32_t)(n / layer),
         .x = in % KK_RESIDENCY_COLS, .y = in / KK_RESIDENCY_COLS, .height = 1};
      box.width = (uint32_t)MIN2(count, KK_RESIDENCY_COLS - box.x);
      if (box.width == KK_RESIDENCY_COLS)
         box.height = (uint32_t)MIN2(count / KK_RESIDENCY_COLS, KK_RESIDENCY_ROWS - box.y);
      const VkResult result = bind_box(b, &box, memory, offset);
      if (result != VK_SUCCESS)
         return result;
      const uint32_t done = box.width * box.height;
      n += done;
      count -= done;
      offset += memory ? (uint64_t)done * KK_TILE_B : 0;
   }
   return VK_SUCCESS;
}

/* A VkSparseMemoryBind's tiles; the last may be cut off by the resource's end. */
static bool
opaque_range(const VkSparseMemoryBind *b, uint64_t size, uint64_t *first, uint64_t *count)
{
   const uint64_t room = align64(size, KK_TILE_B);
   if (b->flags || !b->size || b->resourceOffset % KK_TILE_B || b->resourceOffset >= room ||
       b->size > room - b->resourceOffset)
      return false;
   *first = b->resourceOffset / KK_TILE_B;
   *count = DIV_ROUND_UP(b->size, KK_TILE_B);
   return true;
}

static VkResult
bind_image_box(struct bind *b, const struct kk_image *image, const VkSparseImageMemoryBind *i)
{
   const struct kk_image_tiles *t = image->tiles;
   const uint32_t l = i->subresource.mipLevel, layer = i->subresource.arrayLayer;
   if (l >= t->tail_level || layer >= image->vk.array_layers || i->flags || i->offset.x < 0 ||
       i->offset.y < 0 || i->offset.z || i->extent.depth != 1 || !i->extent.width ||
       !i->extent.height || i->offset.x % t->tile_w || i->offset.y % t->tile_h)
      return vk_queue_set_lost(&b->queue->vk, "invalid sparse image binding");
   const struct kosm_tiles_box box = {
      .level = l, .slice = layer,
      .x = i->offset.x / t->tile_w, .y = i->offset.y / t->tile_h,
      .width = DIV_ROUND_UP(i->extent.width, t->tile_w),
      .height = DIV_ROUND_UP(i->extent.height, t->tile_h)};
   if (box.x >= t->w[l] || box.width > t->w[l] - box.x || box.y >= t->h[l] ||
       box.height > t->h[l] - box.y)
      return vk_queue_set_lost(&b->queue->vk, "sparse binding outside its image");
   return bind_image_tiles(b, image, box, i->memory, i->memoryOffset);
}

VkResult
kk_tiled_queue_bind(struct kk_queue *queue, const struct vk_queue_submit *submit, bool *bound)
{
   struct bind b = {.queue = queue, .batch = {.queue = queue->mtl_handle}};
   VkResult result = VK_SUCCESS;
   uint64_t first, count;

   for (uint32_t i = 0; i < submit->buffer_bind_count; i++) {
      const VkSparseBufferMemoryBindInfo *info = &submit->buffer_binds[i];
      VK_FROM_HANDLE(kk_buffer, buffer, info->buffer);
      if (!(buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT))
         return vk_queue_set_lost(&queue->vk, "a buffer that is not sparse");
      for (uint32_t j = 0; j < info->bindCount && result == VK_SUCCESS; j++) {
         const VkSparseMemoryBind *m = &info->pBinds[j];
         if (!opaque_range(m, buffer->vk.size, &first, &count))
            return vk_queue_set_lost(&queue->vk, "invalid sparse buffer range");
         const struct kosm_tiles_box box = {.buffer = buffer->metal.handle, .x = (uint32_t)first,
                                            .width = (uint32_t)count, .height = 1};
         result = bind_box(&b, &box, m->memory, m->memoryOffset);
         if (result == VK_SUCCESS)
            result = bind_residency(&b, buffer, first, count, m->memory, m->memoryOffset);
         *bound = true;
      }
   }
   for (uint32_t i = 0; i < submit->image_opaque_bind_count; i++) {
      const VkSparseImageOpaqueMemoryBindInfo *info = &submit->image_opaque_binds[i];
      VK_FROM_HANDLE(kk_image, image, info->image);
      for (uint32_t j = 0; j < info->bindCount && result == VK_SUCCESS; j++) {
         const VkSparseMemoryBind *m = &info->pBinds[j];
         if (!image->tiles || !opaque_range(m, kk_tiled_image_size(image), &first, &count))
            return vk_queue_set_lost(&queue->vk, "invalid sparse image range");
         result = bind_numbers(&b, image, first, count, m->memory, m->memoryOffset);
         *bound = true;
      }
   }
   for (uint32_t i = 0; i < submit->image_bind_count; i++) {
      const VkSparseImageMemoryBindInfo *info = &submit->image_binds[i];
      VK_FROM_HANDLE(kk_image, image, info->image);
      for (uint32_t j = 0; j < info->bindCount && result == VK_SUCCESS; j++) {
         if (!image->tiles)
            return vk_queue_set_lost(&queue->vk, "an image that is not sparse");
         result = bind_image_box(&b, image, &info->pBinds[j]);
         *bound = true;
      }
   }
   if (result == VK_SUCCESS && !kosm_tiles_flush(&b.batch))
      result = vk_queue_set_lost(&queue->vk, "sparse binding");
   return result;
}
