/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_IMAGE_VIEW_H
#define KK_IMAGE_VIEW_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "util/format/u_formats.h"

#include "vk_image.h"

struct kk_device;

struct kk_image_view {
   struct vk_image_view vk;

   uint8_t plane_count;
   bool has_codes; /* the image has a twin: every view of it needs one too */
   struct {
      uint8_t image_plane;

      enum pipe_format format;

      mtl_texture *mtl_handle_sampled;
      mtl_texture
         *mtl_handle_storage; // TODO_KOSMICKRISP We can probably get rid of
                              // this once we lower 2D cubes and 3D to 2D array?

      /* Cached handle so we don't have to retrieve it from the image when we
       * render */
      mtl_texture *mtl_handle_render;
      bool render_is_view;

      /* Input attachment handle. Required since input attachments needs to be
       * arrays, and sampled may not be */
      mtl_texture *mtl_handle_input;

      /* Used if view has to create its own alias of a specific subresource */
      mtl_texture *mtl_handle_subres;

      /* The sampled and the storage view of the image's twin that has the
       * residency codes, if it has one (kk_tiled.h) */
      mtl_texture *mtl_handle_sampled_codes;
      mtl_texture *mtl_handle_storage_codes;
      uint64_t sampled_codes_id, storage_codes_id;

      uint64_t sampled_gpu_resource_id;
      uint64_t storage_gpu_resource_id;
      uint64_t input_gpu_resource_id;
   } planes[3];
};

static inline bool
kk_image_view_is_2d_slice(const struct kk_image_view *view)
{
   return KK_SHADER_2D_VIEW_OF_3D &&
          (view->vk.image->create_flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) &&
          view->vk.image->image_type == VK_IMAGE_TYPE_3D &&
          view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D;
}

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_image_view, vk.base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

VkResult kk_image_view_init(struct kk_device *dev, struct kk_image_view *view,
                            const VkImageViewCreateInfo *pCreateInfo);

void kk_image_view_finish(struct kk_device *dev, struct kk_image_view *view);

void kk_image_view_set_label(struct kk_image_view *iview, const char *label);

#endif /* KK_IMAGE_VIEW_H */
