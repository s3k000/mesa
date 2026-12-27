/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_image_view.h"

#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_image.h"
#include "kk_physical_device.h"
#if KK_REMOTE
#include "kk_tiled.h"
#endif

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_format.h"

#include "vk_format.h"

static enum pipe_swizzle
vk_swizzle_to_pipe(VkComponentSwizzle swizzle)
{
   switch (swizzle) {
   case VK_COMPONENT_SWIZZLE_R:
      return PIPE_SWIZZLE_X;
   case VK_COMPONENT_SWIZZLE_G:
      return PIPE_SWIZZLE_Y;
   case VK_COMPONENT_SWIZZLE_B:
      return PIPE_SWIZZLE_Z;
   case VK_COMPONENT_SWIZZLE_A:
      return PIPE_SWIZZLE_W;
   case VK_COMPONENT_SWIZZLE_ONE:
      return PIPE_SWIZZLE_1;
   case VK_COMPONENT_SWIZZLE_ZERO:
      return PIPE_SWIZZLE_0;
   default:
      UNREACHABLE("Invalid component swizzle");
   }
}

static enum VkImageViewType
remove_1d_view_types(enum VkImageViewType type)
{
   if (type == VK_IMAGE_VIEW_TYPE_1D)
      return VK_IMAGE_VIEW_TYPE_2D;
   if (type == VK_IMAGE_VIEW_TYPE_1D_ARRAY)
      return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
   return type;
}

/* No shader may ever ask a tiled texture for residency codes that shaders write:
 * the GPU can fault. So there is no view of one without that of its twin. The
 * handles are there before the helper has made anything; the IDs are its answer. */
static bool
codes_there(struct kk_image_view *view, uint8_t plane)
{
   mtl_texture *of[2] = {view->planes[plane].mtl_handle_sampled_codes,
                         view->planes[plane].mtl_handle_storage_codes};
   uint64_t *id[2] = {&view->planes[plane].sampled_codes_id, &view->planes[plane].storage_codes_id};
   const VkImageUsageFlags usage[2] = {VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT};
   for (uint32_t i = 0; i < 2; i++) {
      if (!view->has_codes || !(view->vk.usage & usage[i]))
         continue;
      *id[i] = of[i] ? mtl_texture_get_gpu_resource_id(of[i]) : 0;
      if (!*id[i])
         return false;
   }
   return true;
}

VkResult
kk_image_view_init(struct kk_device *dev, struct kk_image_view *view,
                   const VkImageViewCreateInfo *pCreateInfo)
{
   VK_FROM_HANDLE(kk_image, image, pCreateInfo->image);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (kk_format_is_r64_integer(pCreateInfo->format) &&
       image->vk.format != pCreateInfo->format)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   memset(view, 0, sizeof(*view));

   vk_image_view_init(&dev->vk, &view->vk, pCreateInfo);

#if KK_SPARSE_R64
   if (image->sparse_buffer) {
      view->plane_count = 1;
      unsigned slice = view->vk.base_array_layer + view->vk.storage.z_slice_offset;
      view->planes[0].storage_gpu_resource_id = image->planes[0].addr +
         kk_sparse_r64_offset(image, view->vk.base_mip_level, slice);
      return VK_SUCCESS;
   }
#endif

   if (image->wsi_opaque_alpha &&
       (pCreateInfo->flags & VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA))
      view->vk.swizzle.a = VK_COMPONENT_SWIZZLE_ONE;

   /* First, figure out which image planes we need.
    * For depth/stencil, we only have plane so simply assert
    * and then map directly betweeen the image and view plane
    */
   if (image->vk.aspects &
       (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
      assert(image->plane_count == 1);
      assert(kk_image_aspects_to_plane(image, view->vk.aspects) == 0);
      view->plane_count = 1;
      view->planes[0].image_plane = 0;
   } else {
      /* For other formats, retrieve the plane count from the aspect mask
       * and then walk through the aspect mask to map each image plane
       * to its corresponding view plane
       */
      assert(util_bitcount(view->vk.aspects) ==
             vk_format_get_plane_count(view->vk.format));
      view->plane_count = 0;
      u_foreach_bit(aspect_bit, view->vk.aspects) {
         uint8_t image_plane =
            kk_image_aspects_to_plane(image, 1u << aspect_bit);
         view->planes[view->plane_count++].image_plane = image_plane;
      }
   }
   /* Finally, fill in each view plane separately */
   for (unsigned view_plane = 0; view_plane < view->plane_count; view_plane++) {
      const uint8_t image_plane = view->planes[view_plane].image_plane;
      struct kk_image_plane *plane = &image->planes[image_plane];

      const struct vk_format_ycbcr_info *ycbcr_info =
         vk_format_get_ycbcr_info(view->vk.format);
      assert(ycbcr_info || view_plane == 0);
      VkFormat plane_format =
         ycbcr_info ? ycbcr_info->planes[view_plane].format : view->vk.format;
      enum pipe_format p_format = vk_format_to_pipe_format(plane_format);
      if (view->vk.aspects == VK_IMAGE_ASPECT_DEPTH_BIT)
         p_format = vk_format_to_pipe_format(image->vk.format);
      else if (view->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT)
         p_format = util_format_stencil_only(
            vk_format_to_pipe_format(image->vk.format));

      view->planes[view_plane].format = p_format;
      const struct kk_va_format *supported_format = kk_get_va_format(p_format);
      assert(supported_format);

      struct kk_view_layout view_layout = {
         .view_type = remove_1d_view_types(view->vk.view_type),
         .sample_count_sa = plane->layout.sample_count_sa,
         .format = {.pipe = p_format,
                    .mtl = supported_format->mtl_pixel_format},
         .base_level = view->vk.base_mip_level,
         .num_levels = view->vk.level_count,
         .base_array_layer = view->vk.base_array_layer,
         .array_len = view->vk.layer_count,
         /* Metal only allows non-zero for supported GPUs */
         .min_lod_clamp =
            pdev->info.gpu_apple_family >= 11 ? view->vk.min_lod : 0.0f,
      };
      uint8_t view_swizzle[4] = {vk_swizzle_to_pipe(view->vk.swizzle.r),
                                 vk_swizzle_to_pipe(view->vk.swizzle.g),
                                 vk_swizzle_to_pipe(view->vk.swizzle.b),
                                 vk_swizzle_to_pipe(view->vk.swizzle.a)};
      util_format_compose_swizzles(supported_format->unswizzle.channels,
                                   view_swizzle, view_layout.swizzle.channels);

      /* When sampling a depth/stencil texture Metal returns (d, d, d, 1), but
       * Vulkan requires (d, 0, 0, 1). This means, we need to convert G and B to
       * 0 */
      if (util_format_is_depth_or_stencil(p_format)) {
         if (view_layout.swizzle.red == PIPE_SWIZZLE_Y ||
             view_layout.swizzle.red == PIPE_SWIZZLE_Z)
            view_layout.swizzle.red = PIPE_SWIZZLE_0;
         if (view_layout.swizzle.green == PIPE_SWIZZLE_Y ||
             view_layout.swizzle.green == PIPE_SWIZZLE_Z)
            view_layout.swizzle.green = PIPE_SWIZZLE_0;
         if (view_layout.swizzle.blue == PIPE_SWIZZLE_Y ||
             view_layout.swizzle.blue == PIPE_SWIZZLE_Z)
            view_layout.swizzle.blue = PIPE_SWIZZLE_0;
         if (view_layout.swizzle.alpha == PIPE_SWIZZLE_Y ||
             view_layout.swizzle.alpha == PIPE_SWIZZLE_Z)
            view_layout.swizzle.alpha = PIPE_SWIZZLE_0;
      }

      mtl_texture *mtl_handle = image->planes[image_plane].mtl_handle;

      /* Block texel view requires subresource aliasing. We do it here to avoid
       * having to create a texture for every possible subresource up-front */
      const bool block_view = util_format_is_compressed(plane->layout.format.pipe) &&
                              !util_format_is_compressed(view_layout.format.pipe);
#if KK_REMOTE
      if (block_view && image->tiles)
         mtl_handle = image->tiles->blocks; /* kk_tiled.c */
#endif
      if (block_view && !image->tiles) {
         uint64_t subres_offset_B =
            kk_get_layer_level_B(&plane->layout, view_layout.base_array_layer,
                                 view_layout.base_level);

         /* Construct layout for the reinterpreted image */
         struct kk_image_layout subres_layout = plane->layout;
         subres_layout.width_px = view->vk.extent.width;
         subres_layout.height_px = view->vk.extent.height;
         subres_layout.depth_px = view->vk.extent.depth;
         subres_layout.layers = view->vk.layer_count;
         subres_layout.levels = view->vk.level_count;
         subres_layout.format.pipe = view_layout.format.pipe;
         subres_layout.format.mtl = view_layout.format.mtl;

         if (image->vk.image_type == VK_IMAGE_TYPE_3D &&
             view->vk.view_type != VK_IMAGE_VIEW_TYPE_3D) {
            subres_layout.type = MTL_TEXTURE_TYPE_2D_ARRAY;
            subres_layout.depth_px = 1u;
         }

         mtl_handle = kk_image_plane_create_texture(plane, &subres_layout,
                                                    subres_offset_B);
         view->planes[view_plane].mtl_handle_subres = mtl_handle;

         /* Adjust for new base texture pointing to subresource */
         view_layout.base_level = 0u;
         view_layout.num_levels = subres_layout.levels;
         view_layout.base_array_layer = 0u;
         view_layout.array_len = subres_layout.layers;
      } else if (!KK_PVG && image->vk.image_type == VK_IMAGE_TYPE_3D &&
                 view->vk.view_type != VK_IMAGE_VIEW_TYPE_3D) {
         /* With the pvg bridge there is no second texture: the 3D one. */
         mtl_handle = image->planes[image_plane].mtl_handle_array;
      }

      /* The same view of the twin with the residency codes (kk_tiled.h): of the
       * image itself, or of a compressed one's blocks. */
      mtl_texture *codes = NULL;
#if KK_REMOTE
      if (image->tiles && block_view == util_format_is_compressed(plane->layout.format.pipe))
         codes = image->tiles->codes;
      view->has_codes = codes != NULL;
#endif

      if (view->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT) {
         if (codes)
            view->planes[view_plane].mtl_handle_sampled_codes =
               mtl_new_texture_view_with(codes, &view_layout, true);
         view->planes[view_plane].mtl_handle_sampled =
            mtl_new_texture_view_with(mtl_handle, &view_layout, true);
#if !KK_PVG
         view->planes[view_plane].sampled_gpu_resource_id =
            mtl_texture_get_gpu_resource_id(
               view->planes[view_plane].mtl_handle_sampled);
#endif
      }

      if (view->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) {
         /* For storage images, we can't have any cubes */
         if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
             view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
            view_layout.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;

         if (codes)
            view->planes[view_plane].mtl_handle_storage_codes =
               mtl_new_texture_view_with(codes, &view_layout, true);

         struct kk_view_layout storage_layout = view_layout;
         if (kk_image_view_is_2d_slice(view)) {
            /* A native 3D view selects the mip and format and aliases the parent.
             * Storage image instructions supply the depth coordinate. Keep the
             * original layer range for render attachments. */
            storage_layout.view_type = VK_IMAGE_VIEW_TYPE_3D;
            storage_layout.base_array_layer = 0;
            storage_layout.array_len = 1;
         }

         view->planes[view_plane].mtl_handle_storage =
            mtl_new_texture_view_with(mtl_handle, &storage_layout, true);
#if !KK_PVG
         view->planes[view_plane].storage_gpu_resource_id =
            mtl_texture_get_gpu_resource_id(
               view->planes[view_plane].mtl_handle_storage);
#endif
      }

      if (view->vk.usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
         bool requires_type_change =
            view_layout.view_type != VK_IMAGE_VIEW_TYPE_3D &&
            view_layout.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY;
         bool requires_format_change = view->vk.format != image->vk.format;

         /* Required so sampling from input attachments actually return (d, 0,
          * 0, 1) for d/s attachments and render targets cannot have swizzle
          * according to Metal...
          */
         if (view->vk.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) {
            VkImageViewType original_type = view_layout.view_type;
            bool requires_subresource =
               view_layout.base_array_layer != 0 || view_layout.base_level != 0;
            if (requires_type_change || requires_format_change ||
                requires_subresource) {
               view_layout.view_type = requires_type_change
                                          ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                          : original_type;
               view->planes[view_plane].mtl_handle_input =
                  mtl_new_texture_view_with(mtl_handle, &view_layout, true);
            } else
               view->planes[view_plane].mtl_handle_input =
                  mtl_retain(mtl_handle);
#if !KK_PVG
            view->planes[view_plane].input_gpu_resource_id =
               mtl_texture_get_gpu_resource_id(
                  view->planes[view_plane].mtl_handle_input);
#endif
            view_layout.view_type = original_type;
         }

         /* Handle mutable formats */
         if (view->vk.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            view->planes[view_plane].render_is_view = requires_format_change;
            if (requires_format_change) {
               view->planes[view_plane].mtl_handle_render =
                  mtl_new_texture_view_with(mtl_handle, &view_layout, false);
            } else /* Subresource indices will be set in attachment descriptor */
               view->planes[view_plane].mtl_handle_render =
                  mtl_retain(mtl_handle);
         }
      }
   }

#if KK_PVG || KK_METAL
   /* Refuse views with missing required native handles rather than returning
    * VK_SUCCESS with a null texture / zero gpu_resource_id. */
   const VkImageUsageFlags attachment =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   for (uint8_t plane = 0; plane < view->plane_count; plane++) {
      if (((view->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
           !view->planes[plane].mtl_handle_sampled) ||
          ((view->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
           !view->planes[plane].mtl_handle_storage) ||
          ((view->vk.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) &&
           !view->planes[plane].mtl_handle_input) ||
          ((view->vk.usage & attachment) &&
           !view->planes[plane].mtl_handle_render) ||
          !codes_there(view, plane)) {
         mesa_loge("kk_image_view_init: nil Metal view handle (fmt=%u usage=0x%x img_fmt=%u img_usage=0x%x)",
                   (unsigned)view->vk.format, (unsigned)view->vk.usage,
                   (unsigned)image->vk.format, (unsigned)image->vk.usage);
         kk_image_view_finish(dev, view);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
   }
#endif

   return VK_SUCCESS;
}

void
kk_image_view_finish(struct kk_device *dev, struct kk_image_view *view)
{
   for (uint8_t plane = 0; plane < view->plane_count; plane++) {
      if (view->planes[plane].mtl_handle_sampled)
         mtl_release(view->planes[plane].mtl_handle_sampled);

      if (view->planes[plane].mtl_handle_storage)
         mtl_release(view->planes[plane].mtl_handle_storage);

      if (view->planes[plane].mtl_handle_sampled_codes)
         mtl_release(view->planes[plane].mtl_handle_sampled_codes);

      if (view->planes[plane].mtl_handle_storage_codes)
         mtl_release(view->planes[plane].mtl_handle_storage_codes);

      if (view->planes[plane].mtl_handle_input)
         mtl_release(view->planes[plane].mtl_handle_input);

      if (view->planes[plane].mtl_handle_render)
         mtl_release(view->planes[plane].mtl_handle_render);

      if (view->planes[plane].mtl_handle_subres)
         mtl_release(view->planes[plane].mtl_handle_subres);
   }

   vk_image_view_finish(&view->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateImageView(VkDevice _device, const VkImageViewCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator, VkImageView *pView)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   struct kk_image_view *view;
   VkResult result;

   view = vk_alloc2(&dev->vk.alloc, pAllocator, sizeof(*view), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = kk_image_view_init(dev, view, pCreateInfo);
   if (result != VK_SUCCESS) {
      vk_free2(&dev->vk.alloc, pAllocator, view);
      return result;
   }

   *pView = kk_image_view_to_handle(view);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyImageView(VkDevice _device, VkImageView imageView,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   VK_FROM_HANDLE(kk_image_view, view, imageView);

   if (!view)
      return;

   kk_image_view_finish(dev, view);
   vk_free2(&dev->vk.alloc, pAllocator, view);
}

void
kk_image_view_set_label(struct kk_image_view *iview, const char *label)
{
   for (uint8_t i = 0; i < iview->plane_count; i++) {
      if (iview->planes[i].mtl_handle_sampled)
         mtl_resource_set_label(iview->planes[i].mtl_handle_sampled, label);
      if (iview->planes[i].mtl_handle_storage)
         mtl_resource_set_label(iview->planes[i].mtl_handle_storage, label);
      if (iview->planes[i].mtl_handle_subres)
         mtl_resource_set_label(iview->planes[i].mtl_handle_subres, label);
      /* mtl_handle_render and mtl_handle_input might be the VkImage's handle */
   }
}
