/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_IMAGE_H
#define KK_IMAGE_H 1

#include "kk_private.h"

#include "kk_device_memory.h"
#include "kk_image_layout.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_image.h"

struct kk_device_memory;
struct kk_physical_device;
struct kk_queue;

VkFormatFeatureFlags2
kk_get_image_format_features(struct kk_physical_device *pdevice,
                             VkFormat format, VkImageTiling tiling,
                             uint64_t drm_format_mod);

/* The bridge of the Linux guest: the bytes from row to row of a surface for
 * an image this wide. */
uint32_t kk_surface_pitch(uint32_t width);

/* The bridge of the Linux guest: the features of the LINEAR modifier, which
 * is a surface of the kernel driver. */
VkFormatFeatureFlags2
kk_get_linear_modifier_features(struct kk_physical_device *pdev,
                                VkFormat vk_format);

uint32_t kk_image_max_dimension(const struct kk_physical_device *pdev,
                                VkImageType image_type);

struct kk_image_plane {
   struct kk_image_layout layout;
   struct kk_device_memory *mem;
   uint64_t mem_offset_B;
   // TODO_KOSMICKRISP Only have one handle since we will only create 2D arrays
   // anyway
   /* Metal handle with original handle type */
   mtl_texture *mtl_handle;
   /* Metal handle with 2D array type for 3D images */
   mtl_texture *mtl_handle_array;
   uint64_t addr;
};

struct kk_image {
   struct vk_image vk;

   /** True if the planes are bound separately
    * * This is set based on VK_IMAGE_CREATE_DISJOINT_BIT
    */
   bool disjoint;

   /* Forces alpha value to be one when creating views. Needed for WSI */
   bool wsi_opaque_alpha;

   /* A swapchain image the display shows from its own memory, as Mesa's
    * window system asks with wsi_image_create_info::scanout. With the bridge
    * for the Linux guest its memory is a surface of the kernel driver, whose
    * row pitch is set when that memory is made. */
   bool scanout;
   uint32_t scanout_pitch_B;
   /* A plane of a video frame, at this place in its memory and with these rows
    * (kk_is_dma_buf_plane_format): a dma-buf that came in, or ordinary memory.
    * Else 0. */
   bool dma_buf_plane;
   uint32_t dma_buf_pitch_B;
   uint64_t dma_buf_offset_B;
   /* An image of Mesa's window system (wsi_image_create_info): its memory
    * has pages, whatever else it is. */
   bool wsi;
#if KK_REMOTE && DETECT_OS_LINUX
   /* Lazily allocated for a swapchain image with the monitor visible. */
   VkCommandPool overlay_pool;
   VkCommandBuffer overlay_cmd;
   struct kk_bo *overlay_upload;
#endif
#if KK_SPARSE_R64
   /* Opaque sparse bindings have a stable VA but no Metal texture. */
   mtl_buffer *sparse_buffer;
   uint64_t sparse_size;
   /* Mips before the tail are tiled. Each level contains all its slices. */
   uint32_t sparse_tail_lod;
#endif

   struct kk_image_tiles *tiles; /* a sparse image of kk_tiled.h */

   /* Before internal transfer support adds SAMPLED to vk.usage. */
   bool color_transfer_only;
   bool app_sampled, app_storage;

   uint8_t plane_count;
   struct kk_image_plane planes[3];
};

#if KK_SPARSE_R64
uint64_t kk_sparse_r64_offset(const struct kk_image *image, unsigned level,
                              unsigned slice);
#endif

#define kk_foreach_slice(ndx, image, subresource_member)                       \
   for (uint32_t ndx = region->subresource_member.baseArrayLayer;              \
        ndx < (region->subresource_member.baseArrayLayer +                     \
               vk_image_subresource_layer_count(&image->vk,                    \
                                                &region->subresource_member)); \
        ++ndx)

static inline mtl_resource *
kk_image_to_mtl_resource(const struct kk_image *image, int plane)
{
   if (image != NULL) {
      assert(plane < ARRAY_SIZE(image->planes));
      return (mtl_resource *)image->planes[plane].mtl_handle;
   }
   return NULL;
}

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

static inline uint64_t
kk_image_plane_base_address(const struct kk_image_plane *plane)
{
   return plane->addr;
}

static inline uint64_t
kk_image_base_address(const struct kk_image *image, uint8_t plane)
{
   return kk_image_plane_base_address(&image->planes[plane]);
}

static inline uint8_t
kk_image_aspects_to_plane(ASSERTED const struct kk_image *image,
                          VkImageAspectFlags aspectMask)
{
   /* Memory planes are only allowed for memory operations */
   assert(!(aspectMask & (VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT |
                          VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT |
                          VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT |
                          VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT)));

   /* Verify that the aspects are actually in the image */
   assert(!(aspectMask & ~image->vk.aspects));

   /* Must only be one aspect unless it's depth/stencil */
   assert(aspectMask ==
             (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) ||
          util_bitcount(aspectMask) == 1);

   switch (aspectMask) {
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
      return 1;
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
      return 2;
   default:
      return 0;
   }
}

static inline uint8_t
kk_image_memory_aspects_to_plane(ASSERTED const struct kk_image *image,
                                 VkImageAspectFlags aspectMask)
{
   if (aspectMask & (VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT |
                     VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT |
                     VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT |
                     VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT)) {
      /* We don't support DRM format modifiers on anything but single-plane
       * color at the moment.
       */
      assert(aspectMask == VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT);
      return 0;
   } else {
      return kk_image_aspects_to_plane(image, aspectMask);
   }
}

mtl_texture *kk_image_plane_create_texture(struct kk_image_plane *plane,
                                           struct kk_image_layout *layout,
                                           uint64_t offset_B);

void kk_image_set_label(struct kk_image *image, const char *label);

#endif
