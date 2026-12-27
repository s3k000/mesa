/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_buffer.h"

#if KK_RAY_QUERY
#include "kk_acceleration.h"
#endif
#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_rt_table.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "util/format/u_format.h"
#include "vk_format.h"

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                  const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(kk_buffer, dst, pCopyBufferInfo->dstBuffer);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; i++) {
      const VkBufferCopy2 *region = &pCopyBufferInfo->pRegions[i];
      mtl_copy_from_buffer_to_buffer(
         encoder, src->metal.handle,
         kk_buffer_mtl_offset(src, region->srcOffset), dst->metal.handle,
         kk_buffer_mtl_offset(dst, region->dstOffset), region->size);
#if KK_RAY_QUERY
      if (src->vk.device_address && dst->vk.device_address && region->size) {
         kk_as_track_buffer_copy(cmd, src->vk.device_address + region->srcOffset,
                                 dst->vk.device_address + region->dstOffset,
                                 region->size);
#if KK_AIR
         kk_rt_tables_note_copy(cmd, src->vk.device_address + region->srcOffset,
                                dst->vk.device_address + region->dstOffset,
                                region->size);
#endif
      }
#endif
   }
}

/* A copy, not the dispatch of the common code: programs that follow it with a
 * barrier of the copy stage alone, as vkd3d-proton does, read it in time. */
VKAPI_ATTR void VKAPI_CALL
kk_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                   VkDeviceSize dstOffset, VkDeviceSize dataSize,
                   const void *pData)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, dst, dstBuffer);

   struct kk_ptr data = kk_pool_upload(cmd, pData, dataSize, 16u);
   if (unlikely(!data.gpu))
      return;

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);
   mtl_copy_from_buffer_to_buffer(cs_get_compute(cmd), data.buffer, data.offset,
                                  dst->metal.handle,
                                  kk_buffer_mtl_offset(dst, dstOffset),
                                  dataSize);
#if KK_RAY_QUERY && KK_AIR
   if (dst->vk.device_address)
      kk_rt_tables_note_copy(cmd, 0, dst->vk.device_address + dstOffset,
                             dataSize);
#endif
}

struct kk_buffer_image_copy_info {
   struct mtl_buffer_image_copy mtl_data;
   size_t buffer_slice_size_B;
};

static struct kk_buffer_image_copy_info
vk_buffer_image_copy_to_mtl_buffer_image_copy(
   const VkBufferImageCopy2 *region, const struct kk_image_plane *plane)
{
   struct kk_buffer_image_copy_info copy;
   enum pipe_format p_format = plane->layout.format.pipe;
   if (region->imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      copy.mtl_data.options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
      p_format = util_format_get_depth_only(p_format);
   } else if (region->imageSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      copy.mtl_data.options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
      p_format = PIPE_FORMAT_S8_UINT;
   } else
      copy.mtl_data.options = MTL_BLIT_OPTION_NONE;

   const uint32_t buffer_width = region->bufferRowLength
                                    ? region->bufferRowLength
                                    : region->imageExtent.width;
   const uint32_t buffer_height = region->bufferImageHeight
                                     ? region->bufferImageHeight
                                     : region->imageExtent.height;

   const uint32_t buffer_stride_B =
      util_format_get_stride(p_format, buffer_width);
   const uint32_t buffer_size_2d_B =
      util_format_get_2d_size(p_format, buffer_stride_B, buffer_height);

   /* Metal requires this value to be 0 for 2D images, otherwise the number of
    * bytes between each 2D image of a 3D texture */
   copy.mtl_data.buffer_2d_image_size_B =
      plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   copy.mtl_data.buffer_stride_B = buffer_stride_B;
   copy.mtl_data.image_size = vk_extent_3d_to_mtl_size(&region->imageExtent);
   copy.mtl_data.image_origin =
      vk_offset_3d_to_mtl_origin(&region->imageOffset);
   copy.mtl_data.image_level = region->imageSubresource.mipLevel;
   copy.buffer_slice_size_B = buffer_size_2d_B;

   return copy;
}

#if KK_SPARSE_R64
/* Translate a rectangular blit to contiguous buffer runs. The sparse VA
 * is stable even if the application binds the pages after recording. */
static void
copy_sparse_r64(mtl_compute_encoder *encoder, const struct kk_image *image,
                const VkBufferImageCopy2 *region, mtl_buffer *buffer,
                uint64_t offset, bool upload, bool repeat_row)
{
   const VkImageSubresourceLayers *sub = &region->imageSubresource;
   const VkExtent3D e = vk_image_mip_level_extent(&image->vk, sub->mipLevel);
   const bool tiled = sub->mipLevel < image->sparse_tail_lod;
   const unsigned pitch = DIV_ROUND_UP(e.width, KK_R64_TILE_WIDTH);
   const unsigned slices = MAX2(vk_image_subresource_layer_count(&image->vk, sub),
                                region->imageExtent.depth);
   const struct vk_image_buffer_layout layout =
      vk_image_buffer_copy_layout(&image->vk, region);
   for (unsigned s = 0; s < slices; ++s) {
      uint64_t base = kk_sparse_r64_offset(image, sub->mipLevel,
                                          sub->baseArrayLayer + region->imageOffset.z + s);
      for (unsigned r = 0; r < region->imageExtent.height; ++r) {
         unsigned y = region->imageOffset.y + r;
         uint64_t row = repeat_row ? offset :
            offset + s * layout.image_stride_B + r * (uint64_t)layout.row_stride_B;
         for (unsigned i = 0; i < region->imageExtent.width;) {
            unsigned x = region->imageOffset.x + i;
            unsigned n = region->imageExtent.width - i;
            uint64_t index = y * e.width + x;
            if (tiled) {
               unsigned tile = (y / KK_R64_TILE_HEIGHT) * pitch + x / KK_R64_TILE_WIDTH;
               unsigned line = tile * KK_R64_TILE_HEIGHT + y % KK_R64_TILE_HEIGHT;
               index = line * KK_R64_TILE_WIDTH + x % KK_R64_TILE_WIDTH;
               n = MIN2(n, KK_R64_TILE_WIDTH - x % KK_R64_TILE_WIDTH);
            }
            uint64_t addr = base + index * 8;
            if (upload)
               mtl_copy_from_buffer_to_buffer(encoder, buffer, row + i * 8,
                                              image->sparse_buffer, addr, n * 8);
            else
               mtl_copy_from_buffer_to_buffer(encoder, image->sparse_buffer, addr,
                                              buffer, row + i * 8, n * 8);
            i += n;
         }
      }
   }
}

void
kk_clear_sparse_r64(struct kk_cmd_buffer *cmd, const struct kk_image *image,
                    const VkClearColorValue *value, uint32_t count,
                    const VkImageSubresourceRange *ranges)
{
   struct kk_ptr row = kk_pool_alloc(cmd, image->vk.extent.width * 8, 8);
   if (!row.cpu)
      return;
   for (unsigned i = 0; i < image->vk.extent.width; ++i)
      memcpy((uint8_t *)row.cpu + i * 8, value->uint32, 8);
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (unsigned r = 0; r < count; ++r) {
      unsigned levels = vk_image_subresource_level_count(&image->vk, &ranges[r]);
      for (unsigned l = 0; l < levels; ++l) {
         unsigned level = ranges[r].baseMipLevel + l;
         VkBufferImageCopy2 region = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level,
                                 ranges[r].baseArrayLayer, ranges[r].layerCount},
            .imageExtent = vk_image_mip_level_extent(&image->vk, level),
         };
         copy_sparse_r64(encoder, image, &region, row.buffer, row.offset, true, true);
      }
   }
}
#endif

static void
copy_buffer_image(mtl_compute_encoder *encoder, struct kk_image *image,
                  const VkBufferImageCopy2 *region, mtl_buffer *buffer,
                  uint64_t offset, bool upload)
{
#if KK_SPARSE_R64
   if (image->sparse_buffer) {
      copy_sparse_r64(encoder, image, region, buffer, offset, upload, false);
      return;
   }
#endif
   const uint8_t plane_index = kk_image_memory_aspects_to_plane(
      image, region->imageSubresource.aspectMask);
   struct kk_image_plane *plane = &image->planes[plane_index];
   struct kk_buffer_image_copy_info info =
      vk_buffer_image_copy_to_mtl_buffer_image_copy(region, plane);
   info.mtl_data.buffer = buffer;
   info.mtl_data.image = plane->mtl_handle;
   kk_foreach_slice(slice, image, imageSubresource)
   {
      info.mtl_data.image_slice = slice;
      info.mtl_data.buffer_offset_B = offset;
      if (upload)
         mtl_copy_from_buffer_to_texture(encoder, &info.mtl_data);
      else
         mtl_copy_from_texture_to_buffer(encoder, &info.mtl_data);
      offset += info.buffer_slice_size_B;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferToImageInfo2 *info)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, buffer, info->srcBuffer);
   VK_FROM_HANDLE(kk_image, image, info->dstImage);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (unsigned r = 0; r < info->regionCount; r++) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      copy_buffer_image(encoder, image, region, buffer->metal.handle,
                        kk_buffer_mtl_offset(buffer, region->bufferOffset), true);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyImageToBufferInfo2 *info)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_image, image, info->srcImage);
   VK_FROM_HANDLE(kk_buffer, buffer, info->dstBuffer);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (unsigned r = 0; r < info->regionCount; r++) {
      const VkBufferImageCopy2 *region = &info->pRegions[r];
      copy_buffer_image(encoder, image, region, buffer->metal.handle,
                        kk_buffer_mtl_offset(buffer, region->bufferOffset), false);
#if KK_RAY_QUERY && KK_AIR
      if (buffer->vk.device_address) {
         const struct vk_image_buffer_layout layout =
            vk_image_buffer_copy_layout(&image->vk, region);
         const uint32_t slices =
            MAX2(region->imageExtent.depth,
                 vk_image_subresource_layer_count(&image->vk,
                                                  &region->imageSubresource));
         kk_rt_tables_note_copy(
            cmd, 0, buffer->vk.device_address + region->bufferOffset,
            layout.image_stride_B * slices);
      }
#endif
   }
}

#if KK_SPARSE_R64
/* A dense peer can use another size-compatible format. Count source
 * blocks in the packed intermediate buffer, then expand to dst texels. */
static void
copy_sparse_image(struct kk_cmd_buffer *cmd, struct kk_image *src,
                  struct kk_image *dst, const VkImageCopy2 *region)
{
   VkBufferImageCopy2 read = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageOffset = region->srcOffset,
      .imageSubresource = region->srcSubresource,
      .imageExtent = vk_image_sanitize_extent(&src->vk, region->extent),
   };
   struct vk_image_buffer_layout layout = vk_image_buffer_copy_layout(&src->vk, &read);
   uint32_t slices = MAX2(read.imageExtent.depth,
                          vk_image_subresource_layer_count(&src->vk, &read.imageSubresource));
   struct kk_ptr buf = kk_pool_alloc(cmd, layout.image_stride_B * slices, 8);
   if (!buf.gpu)
      return;

   uint32_t cols = layout.row_stride_B / layout.element_size_B;
   uint32_t rows = layout.image_stride_B / layout.row_stride_B;
   VkFormat fmt = vk_format_get_aspect_format(dst->vk.format, region->dstSubresource.aspectMask);
   VkExtent3D e = vk_image_mip_level_extent(&dst->vk, region->dstSubresource.mipLevel);
   VkBufferImageCopy2 write = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageOffset = region->dstOffset,
      .imageSubresource = region->dstSubresource,
      .imageExtent = {
         MIN2(cols * vk_format_get_blockwidth(fmt), e.width - region->dstOffset.x),
         MIN2(rows * vk_format_get_blockheight(fmt), e.height - region->dstOffset.y),
         dst->vk.image_type == VK_IMAGE_TYPE_3D ? slices : 1,
      },
   };
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   copy_buffer_image(encoder, src, &read, buf.buffer, buf.offset, false);
   mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_BLIT, MTL_STAGE_BLIT,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   copy_buffer_image(encoder, dst, &write, buf.buffer, buf.offset, true);
}
#endif

/* Slices to copy: layers, or the depth of a 3D image. Either side may be the
 * one or the other. */
static uint32_t
copy_slice_count(const struct kk_image *src, const struct kk_image *dst,
                 const VkImageCopy2 *region)
{
   return MAX3(vk_image_subresource_layer_count(&src->vk,
                                                &region->srcSubresource),
               vk_image_subresource_layer_count(&dst->vk,
                                                &region->dstSubresource),
               region->extent.depth);
}

/* Metal wants the offset in the buffer to be a multiple of the texel or block,
 * the largest of which are 16 bytes. */
#define KK_COPY_ALIGN_B 16u

static size_t
copy_buffer_size(enum pipe_format src_format, uint32_t slices,
                 const VkImageCopy2 *region)
{
   const uint32_t stride_B =
      util_format_get_stride(src_format, region->extent.width);
   return align64((uint64_t)util_format_get_2d_size(src_format, stride_B,
                                                    region->extent.height) *
                     slices,
                  KK_COPY_ALIGN_B);
}

/* Copies images by doing a texture->buffer->texture transfer. Returns the new
 * buffer offset for subsequent copies. */
static size_t
copy_through_buffer(struct kk_cmd_buffer *cmd, struct kk_image *src,
                    uint32_t src_index, struct kk_image *dst,
                    uint32_t dst_index, mtl_buffer *buffer,
                    size_t buffer_offset, const VkImageCopy2 *region)
{
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];

   /* Handle depth/stencil for copies to/from compatible color formats */
   enum pipe_format src_format = src_plane->layout.format.pipe;
   enum mtl_blit_options src_options = MTL_BLIT_OPTION_NONE;
   if (region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      src_format = util_format_get_depth_only(src_format);
      src_options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
   } else if (region->srcSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      src_format = PIPE_FORMAT_S8_UINT;
      src_options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
   }

   enum pipe_format dst_format = dst_plane->layout.format.pipe;
   enum mtl_blit_options dst_options = MTL_BLIT_OPTION_NONE;
   if (region->dstSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      dst_format = util_format_get_depth_only(dst_format);
      dst_options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
   } else if (region->dstSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      dst_format = PIPE_FORMAT_S8_UINT;
      dst_options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
   }

   bool is_src_compressed = util_format_is_compressed(src_format);
   bool is_dst_compressed = util_format_is_compressed(dst_format);

   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   const uint32_t buffer_stride_B =
      util_format_get_stride(src_format, region->extent.width);
   const uint32_t buffer_size_2d_B = util_format_get_2d_size(
      src_format, buffer_stride_B, region->extent.height);

   struct kk_buffer_image_copy_info info;

   /* Metal requires buffer_2d_image_size_B to be 0 for 2D images, otherwise
    * the number of bytes between each 2D image of a 3D texture */
   info.mtl_data.buffer_stride_B = buffer_stride_B;
   info.mtl_data.buffer = buffer;
   info.buffer_slice_size_B = buffer_size_2d_B;

   struct mtl_size src_size = vk_extent_3d_to_mtl_size(&region->extent);
   struct mtl_size dst_size = vk_extent_3d_to_mtl_size(&region->extent);
   /* Need to adjust size to block dimensions */
   if (is_src_compressed) {
      dst_size.x = util_format_get_nblocksx(src_format, dst_size.x);
      dst_size.y = util_format_get_nblocksy(src_format, dst_size.y);
      dst_size.z = util_format_get_nblocksz(src_format, dst_size.z);
   }
   if (is_dst_compressed) {
      dst_size.x *= util_format_get_blockwidth(dst_format);
      dst_size.y *= util_format_get_blockheight(dst_format);
      dst_size.z *= util_format_get_blockdepth(dst_format);
   }

   /* After adjusting for compression, sanitize destination extents for 1D/2D */
   if (dst_plane->layout.height_px == 1)
      dst_size.y = 1;

   /* A slice at a time, whatever it is of in either image */
   src_size.z = dst_size.z = 1;
   const bool src_3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   const uint32_t slices = copy_slice_count(src, dst, region);
   size_t offset_B = buffer_offset;

   /* Texture->Buffer->Texture */
   /* TODO_KOSMICKRISP: Split into texture to buffer then buffers to texture to
    * reduce dependencies. */
   for (uint32_t i = 0; i < slices; ++i) {
      info.mtl_data.image = src_plane->mtl_handle;
      info.mtl_data.image_size = src_size;
      info.mtl_data.image_origin =
         vk_offset_3d_to_mtl_origin(&region->srcOffset);
      info.mtl_data.image_origin.z += src_3d ? i : 0;
      info.mtl_data.image_slice =
         src_3d ? 0 : region->srcSubresource.baseArrayLayer + i;
      info.mtl_data.image_level = region->srcSubresource.mipLevel;
      info.mtl_data.buffer_2d_image_size_B =
         src_plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
      info.mtl_data.buffer_offset_B = offset_B;
      info.mtl_data.options = src_options;
      mtl_copy_from_texture_to_buffer(encoder, &info.mtl_data);

      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_BLIT, MTL_STAGE_BLIT,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      info.mtl_data.image = dst_plane->mtl_handle;
      info.mtl_data.image_size = dst_size;
      info.mtl_data.image_origin =
         vk_offset_3d_to_mtl_origin(&region->dstOffset);
      info.mtl_data.image_origin.z += dst_3d ? i : 0;
      info.mtl_data.image_slice =
         dst_3d ? 0 : region->dstSubresource.baseArrayLayer + i;
      info.mtl_data.image_level = region->dstSubresource.mipLevel;
      info.mtl_data.buffer_2d_image_size_B =
         dst_plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
      info.mtl_data.options = dst_options;
      mtl_copy_from_buffer_to_texture(encoder, &info.mtl_data);

      offset_B += buffer_size_2d_B;
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   return buffer_offset +
          copy_buffer_size(src_plane->layout.format.pipe, slices, region);
}

static bool
can_do_image_to_image_copy(struct kk_image *src, uint32_t src_index,
                           struct kk_image *dst, uint32_t dst_index)
{
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];
   enum pipe_format src_format = src_plane->layout.format.pipe;
   enum pipe_format dst_format = dst_plane->layout.format.pipe;

   /* Metal validation fails for image-to-image copies if the dimension is
    * relevant to the image type and not a multiple of the block dimension.
    * Since 1D textures are emulated as 2D, this causes problems with
    * compressed 1D textures.
    *
    * However, Metal documentation also states:
    *
    *    If the block extends outside the bounds of the texture, clamp
    *    sourceSize to the edge of the texture.
    *
    * So this may be a bug in the validation layer. Routing to the buffer copy
    * path avoids it.
    */
   if (src->vk.image_type == VK_IMAGE_TYPE_1D &&
       util_format_is_compressed(src_format))
      return false;

   return src_format == dst_format && src_plane->layout.sample_count_sa ==
                                         dst_plane->layout.sample_count_sa;
}

/* Copies images through Metal's texture->texture copy mechanism */
static void
copy_image(struct kk_cmd_buffer *cmd, struct kk_image *src, uint32_t src_index,
           struct kk_image *dst, uint32_t dst_index, const VkImageCopy2 *region)
{
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];

   /* From the Vulkan 1.3.217 spec:
    *
    *    "When copying between compressed and uncompressed formats the
    *    extent members represent the texel dimensions of the source image
    *    and not the destination."
    */
   const VkExtent3D extent_px =
      vk_image_sanitize_extent(&src->vk, region->extent);

   size_t src_slice = region->srcSubresource.baseArrayLayer;
   size_t src_level = region->srcSubresource.mipLevel;
   struct mtl_origin src_origin =
      vk_offset_3d_to_mtl_origin(&region->srcOffset);
   struct mtl_size size = {.x = extent_px.width,
                           .y = extent_px.height,
                           .z = extent_px.depth};
   size_t dst_slice = region->dstSubresource.baseArrayLayer;
   size_t dst_level = region->dstSubresource.mipLevel;
   struct mtl_origin dst_origin =
      vk_offset_3d_to_mtl_origin(&region->dstOffset);

   /* When copying 3D to 2D layered or vice-versa, we need to change the 3D
    * size to 2D and iterate on the layer count of the 2D image (which is the
    * same as the depth of the 3D) and adjust origin and slice accordingly */
   uint32_t layer_count =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t dst_layer_count =
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
   size_t *src_increase = &src_slice;
   size_t *dst_increase = &dst_slice;

   if (layer_count < dst_layer_count) { /* 3D to 2D layered */
      layer_count = dst_layer_count;
      src_increase = &src_origin.z;
      size.z = 1u;
   } else if (dst_layer_count < layer_count) { /* 2D layered to 3D */
      dst_increase = &dst_origin.z;
      size.z = 1u;
   }
   for (uint32_t l = 0; l < layer_count;
        ++l, ++(*src_increase), ++(*dst_increase)) {
      mtl_copy_from_texture_to_texture(
         encoder, src_plane->mtl_handle, src_slice, src_level, src_origin, size,
         dst_plane->mtl_handle, dst_slice, dst_level, dst_origin);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_image, src, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(kk_image, dst, pCopyImageInfo->dstImage);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

#if KK_SPARSE_R64
   if (src->sparse_buffer || dst->sparse_buffer) {
      for (unsigned i = 0; i < pCopyImageInfo->regionCount; ++i)
         copy_sparse_image(cmd, src, dst, &pCopyImageInfo->pRegions[i]);
      return;
   }
#endif
   size_t buffer_size = 0u;

   /* Copy as much as we can through Metal's image to image copy that only
    * supports same format and sample count while getting the required buffer
    * size for image->buffer->image copy. */
   for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
      const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
      uint8_t src_index =
         kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
      uint8_t dst_index =
         kk_image_aspects_to_plane(dst, region->dstSubresource.aspectMask);

      if (can_do_image_to_image_copy(src, src_index, dst, dst_index))
         copy_image(cmd, src, src_index, dst, dst_index, region);
      else {
         buffer_size +=
            copy_buffer_size(src->planes[src_index].layout.format.pipe,
                             copy_slice_count(src, dst, region), region);
      }
   }

   /* Copy source image to buffer then to the destination image for those
    * regions that image to image was not possible. */
   if (buffer_size) {
      struct kk_ptr buf = kk_pool_alloc(cmd, buffer_size, KK_COPY_ALIGN_B);
      if (unlikely(!buf.gpu))
         return;

      size_t buffer_offset = buf.offset;
      for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
         const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
         uint8_t src_index =
            kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
         uint8_t dst_index =
            kk_image_aspects_to_plane(dst, region->dstSubresource.aspectMask);
         if (!can_do_image_to_image_copy(src, src_index, dst, dst_index))
            buffer_offset =
               copy_through_buffer(cmd, src, src_index, dst, dst_index,
                                   buf.buffer, buffer_offset, region);
      }
   }
}
