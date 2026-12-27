/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_image.h"

#include "kk_bo.h"
#include "kk_device.h"
#include "kk_device_memory.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_physical_device.h"
#if KK_REMOTE
#include "kk_tiled.h"
#endif

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_SPARSE_R64
#include "kk_air.h"
#include "kosmickrisp/bridge/remote/kosm_sparse.h"
#endif
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_enum_defines.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "wsi_common_private.h"

extern uint32_t kk_host_take_next_linear_image_pitch(void);

static const VkExternalMemoryProperties kk_mtlbuffer_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT,
};

static bool
vk_format_is_bc(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      return true;
   default:
      return false;
   }
}

static bool
format_is_32bit_float(enum pipe_format p_format)
{
   const struct util_format_description *desc =
      util_format_description(p_format);
   int c = util_format_get_first_non_void_channel(p_format);

   return c >= 0 && desc->channel[c].type == UTIL_FORMAT_TYPE_FLOAT &&
          desc->channel[c].size == 32;
}

#if KK_PVG
/* DRM_FORMAT_MOD_LINEAR, from drm_fourcc.h. */
#define KK_DRM_FORMAT_MOD_LINEAR 0ull

/* The handle types an image of a surface's form goes out as, so that it is
 * a surface. On Kosmodrom an opaque fd is one too: memory there is a region
 * or a surface, and only a surface has a file descriptor. An image made for
 * an opaque fd that was not a surface had memory that could not go out
 * (vkGetMemoryFdKHR said VK_ERROR_TOO_MANY_OBJECTS). */
#if KK_REMOTE
#define KK_SURFACE_HANDLE_TYPES                                                \
   (VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |                           \
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
#else
#define KK_SURFACE_HANDLE_TYPES VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
#endif

/* The formats of a surface: BGRA8, read as it lies or as sRGB. The bytes are
 * the same, so whoever takes the surface in reads it as unorm whatever the
 * one who drew it called it. X11's swapchain offers both whatever the driver
 * says, and a game that took sRGB (Counter-Strike 2) got no swapchain: the
 * common code found no modifier for it and said out of host memory.
 *
 * Where the bridge says so, RGBA8 too: the same surface with a texture whose
 * bytes lie as R, G, B, A, which is DRM_FORMAT_ABGR8888 to whoever maps the
 * dma-buf or takes it in. Chromium makes its canvases' and tiles' buffers of
 * that format through GBM and had none: gbm_bo_create gave an image that
 * could not go out as a dma-buf. A swapchain stays BGRA8 (kk_wsi.c). */
static bool
kk_is_surface_format(struct kk_physical_device *pdev, VkFormat format)
{
   if (format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB)
      return true;
   if (format != VK_FORMAT_R8G8B8A8_UNORM && format != VK_FORMAT_R8G8B8A8_SRGB)
      return false;
   bool rgba8 = mtl_device_surface_takes_rgba8(kk_lock_mtl_device(pdev));
   kk_unlock_mtl_device(pdev);
   return rgba8;
}

/* What the bridge of the Linux guest makes a surface of the kernel driver:
 * one plane, level, layer and sample of BGRA8 (or RGBA8, see above) in 2D,
 * four bytes a pixel from one row to the next. A surface's texture is of kind 11. It is
 * the one picture the display and other files take, so it is what an
 * exported image and the LINEAR modifier are. */
static bool
kk_is_surface_form(struct kk_physical_device *pdev, VkFormat format,
                   VkImageType type, uint32_t levels, uint32_t layers,
                   VkSampleCountFlagBits samples, VkImageCreateFlags flags)
{
   return kk_is_surface_format(pdev, format) && type == VK_IMAGE_TYPE_2D &&
          levels == 1 && layers == 1 && samples == VK_SAMPLE_COUNT_1_BIT &&
          !(flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                     VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                     VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
                     VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                     VK_IMAGE_CREATE_DISJOINT_BIT));
}

/* What else comes in as a dma-buf of the LINEAR modifier: one plane of a video
 * frame, or a whole frame in a format of one plane each, anywhere in a buffer
 * of the kernel driver. The frame's writer laid the planes out (the VA-API
 * driver puts Y before UV in one buffer), so the image says offset and pitch,
 * and its texture is a linear one over the buffer's pages. An image made here
 * from a list of modifiers lies in ordinary memory in the same way, with rows
 * this driver chooses; that memory has no buffer that could go out. */
static bool
kk_is_dma_buf_plane_format(struct kk_physical_device *pdev, VkFormat format)
{
#if KK_REMOTE && DETECT_OS_LINUX
   if (format != VK_FORMAT_R8_UNORM && format != VK_FORMAT_R8G8_UNORM &&
       format != VK_FORMAT_R16_UNORM && format != VK_FORMAT_R16G16_UNORM)
      return false;
   bool takes = mtl_device_takes_dma_buf_memory(kk_lock_mtl_device(pdev));
   kk_unlock_mtl_device(pdev);
   return takes;
#else
   return false;
#endif
}

static bool
kk_is_dma_buf_plane_form(struct kk_physical_device *pdev, VkFormat format,
                         VkImageType type, VkImageTiling tiling,
                         uint32_t levels, uint32_t layers,
                         VkSampleCountFlagBits samples,
                         VkImageCreateFlags flags)
{
   return tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
          type == VK_IMAGE_TYPE_2D && levels == 1 && layers == 1 &&
          samples == VK_SAMPLE_COUNT_1_BIT &&
          !(flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                     VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                     VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
                     VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                     VK_IMAGE_CREATE_DISJOINT_BIT)) &&
          kk_is_dma_buf_plane_format(pdev, format);
}

/* The rows of a surface the bridge makes for an image this wide: the surface
 * is made as wide as the next multiple of four pixels, since Metal takes an
 * IOSurface's texture only with rows a multiple of 16 bytes apart (the
 * helper: "Invalid row byte alignment (3e8) vs (10)" for 250 pixels). */
uint32_t
kk_surface_pitch(uint32_t width)
{
   return align(width, 4) * 4;
}

/* A surface's texture is made with ShaderRead and RenderTarget only, in
 * its own format; Zink asks for a mutable format with every image it
 * shares, and a view of another format over a surface is refused by the
 * bridge when it is made. Zink
 * asks for an input attachment and a feedback loop with every render
 * target; both are reads as a texture. */
/* Kosmodrom's helper makes a surface's texture with the usage it is asked
 * for, so there a surface is a storage image too where its format is one
 * (not sRGB). The window systems say a swapchain image may be a storage
 * image whatever the driver says; mpv (libplacebo) asks for it then, and
 * got no swapchain: no modifier for that usage, out of host memory. */
#if KK_REMOTE
#define KK_SURFACE_USAGE_STORAGE VK_IMAGE_USAGE_STORAGE_BIT
#define KK_SURFACE_FEATURES_STORAGE                                           \
   (VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |                                    \
    VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |                      \
    VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT)
#else
#define KK_SURFACE_USAGE_STORAGE    0
#define KK_SURFACE_FEATURES_STORAGE 0
#endif

#define KK_SURFACE_USAGE                                                      \
   (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |         \
    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |                                      \
    VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT |                          \
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |        \
    KK_SURFACE_USAGE_STORAGE)

#define KK_SURFACE_FEATURES                                                   \
   (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |                                    \
    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |                      \
    VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |                                 \
    VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |                           \
    VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |                                     \
    VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |  \
    VK_FORMAT_FEATURE_2_BLIT_DST_BIT | KK_SURFACE_FEATURES_STORAGE)
#endif

/* Experimental R64 supports storage views, no external memory,
 * reinterpretation, multisampling, or sampling through a sampler. */
static bool
kk_r64_image_supported(const struct kk_physical_device *pdev, VkImageType type,
                       VkImageTiling tiling, VkImageUsageFlags2KHR usage,
                       VkImageCreateFlags2KHR flags)
{
   const VkImageUsageFlags2KHR allowed = VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
#if KK_SPARSE_R64
   if (flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) {
      if (!pdev->sparse_types || !kk_air_sparse_r64_images())
         return false;
      flags &= ~(VkImageCreateFlags2KHR)VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      if (flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) {
         if (!pdev->vk.supported_features.sparseImageInt64Atomics ||
             type == VK_IMAGE_TYPE_1D)
            return false;
         flags &= ~(VkImageCreateFlags2KHR)VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
      }
   }
#endif
   return pdev->vk.supported_extensions.EXT_shader_image_atomic_int64 &&
          (type == VK_IMAGE_TYPE_1D || type == VK_IMAGE_TYPE_2D ||
           type == VK_IMAGE_TYPE_3D) &&
          tiling == VK_IMAGE_TILING_OPTIMAL &&
          !(usage & ~allowed) &&
          (!flags || (type == VK_IMAGE_TYPE_2D &&
                      flags == VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT));
}

static VkFormatFeatureFlags2
kk_get_image_plane_format_features(struct kk_physical_device *pdev,
                                   VkFormat vk_format, VkImageTiling tiling,
                                   uint64_t drm_format_mod)
{
   VkFormatFeatureFlags2 features = 0;

   if (kk_format_is_r64_integer(vk_format)) {
      if (!kk_r64_image_supported(pdev, VK_IMAGE_TYPE_2D, tiling, 0, 0))
         return 0;
      return VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
             VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
   }

#if KK_PVG && !KK_REMOTE
   /* A linear texture is a texture over a buffer, which the pvg bridge does
    * not make yet. Programs then take the staging path. */
   if (tiling == VK_IMAGE_TILING_LINEAR)
      return 0;
   /* Nor does the pvg bridge write non-BC compressed textures. Mesa's state
    * tracker then decompresses on the CPU. */
   if (vk_format_is_compressed(vk_format) && !vk_format_is_bc(vk_format))
      return 0;
#endif

   if (!pdev->info.supports_bc_texture_compression &&
       vk_format_is_bc(vk_format))
      return 0;

   /* Metal does not support linear tiling for compressed formats */
   if (tiling == VK_IMAGE_TILING_LINEAR && vk_format_is_compressed(vk_format))
      return 0;

   enum pipe_format p_format = vk_format_to_pipe_format(vk_format);
   if (p_format == PIPE_FORMAT_NONE)
      return 0;

   /* ETC2, EAC and ASTC: a Kosmodrom helper takes them only when it says
    * so (kk_device_info) */
   if ((util_format_is_etc(p_format) &&
        !pdev->info.supports_etc2_texture_compression) ||
       (util_format_description(p_format)->layout == UTIL_FORMAT_LAYOUT_ASTC &&
        !pdev->info.supports_astc_texture_compression))
      return 0;

   /* You can't tile a non-power-of-two */
   if (!util_is_power_of_two_nonzero(util_format_get_blocksize(p_format)))
      return 0;

   const struct kk_va_format *va_format = kk_get_va_format(p_format);
   if (va_format == NULL)
      return 0;

   /* Some formats require a minimum GPU family, or may be texel buffer only */
   if (pdev->info.gpu_apple_family < va_format->gpu_family ||
       va_format->image_feats == 0)
      return 0;

#if KK_REMOTE
   /* Kosmodrom's helper makes a linear texture over guest memory only of a
    * format Metal gives a linear alignment for (caps.linear_align_log2):
    * colour formats, not depth or stencil. */
   if (tiling == VK_IMAGE_TILING_LINEAR) {
      bool linear = mtl_device_takes_linear_texture(kk_lock_mtl_device(pdev),
                                                    va_format->mtl_pixel_format);
      kk_unlock_mtl_device(pdev);
      if (!linear)
         return 0;
   }
#endif

   // Textures can at least be sampled
   features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
   features |= VK_FORMAT_FEATURE_2_BLIT_SRC_BIT;

   /* Not all GPUs support linear filtering of 32bit float formats (A chips) */
   if (va_format->filter && (pdev->info.supports_32_bit_float_filtering ||
                             !format_is_32bit_float(p_format))) {
      features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      if (pdev->vk.supported_extensions.EXT_sampler_filter_minmax)
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
   }

   /* TODO: VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT */
   if (vk_format_has_depth(vk_format)) {
      features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
   }

   /* We disable A8 format due to lower blend pass issues.
    *
    * On Kosmodrom a linear image is a 2D texture the helper makes over guest
    * memory (or a surface, when it goes out as a dma-buf), and Metal renders
    * into a linear 2D texture. Zink makes a GBM buffer of GBM_BO_USE_LINEAR a
    * linear image with colour attachment usage and got none (EINVAL). */
   if (va_format->color &&
       (tiling != VK_IMAGE_TILING_LINEAR || KK_REMOTE || KK_METAL) &&
       vk_format != VK_FORMAT_A8_UNORM) {
      features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
      features |= VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      // TODO_KOSMICKRISP Support snorm formats once the following spec issue is
      // resolved: https://gitlab.khronos.org/vulkan/vulkan/-/issues/4293
      if (!vk_format_is_snorm(vk_format))
         features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT;
   }

   if (vk_format_is_depth_or_stencil(vk_format)) {
      if (tiling == VK_IMAGE_TILING_LINEAR)
         return 0;

      features |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   }

   if (va_format->write) {
      features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
      features |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
      features |= VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   }

   if (va_format->atomic)
      features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;

   if (features != 0) {
      features |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;
      features |= VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

      /* Metal does not allow CPU access to combined depth-stencil */
      if (!util_format_is_depth_and_stencil(p_format) &&
          pdev->vk.supported_extensions.EXT_host_image_copy)
         features |= VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;
   }

   return features;
}

VkFormatFeatureFlags2
kk_get_image_format_features(struct kk_physical_device *pdev,
                             VkFormat vk_format, VkImageTiling tiling,
                             uint64_t drm_format_mod)
{
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(vk_format);
   if (ycbcr_info == NULL) {
      return kk_get_image_plane_format_features(pdev, vk_format, tiling,
                                                drm_format_mod);
   }

   /* For multi-plane, we get the feature flags of each plane separately,
    * then take their intersection as the overall format feature flags
    */
   VkFormatFeatureFlags2 features = ~0ull;
   bool cosited_chroma = false;
   for (uint8_t plane = 0; plane < ycbcr_info->n_planes; plane++) {
      const struct vk_format_ycbcr_plane *plane_info =
         &ycbcr_info->planes[plane];
      features &= kk_get_image_plane_format_features(pdev, plane_info->format,
                                                     tiling, drm_format_mod);
      if (plane_info->denominator_scales[0] > 1 ||
          plane_info->denominator_scales[1] > 1)
         cosited_chroma = true;
   }
   if (features == 0)
      return 0;

   /* Uh... We really should be able to sample from YCbCr */
   assert(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);
   assert(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT);

   /* These aren't allowed for YCbCr formats */
   features &=
      ~(VK_FORMAT_FEATURE_2_BLIT_SRC_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
        VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT);

   /* This is supported on all YCbCr formats */
   features |=
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT;

   if (ycbcr_info->n_planes > 1) {
      /* DISJOINT_BIT implies that each plane has its own separate binding,
       * while SEPARATE_RECONSTRUCTION_FILTER_BIT implies that luma and chroma
       * each have their own, separate filters, so these two bits make sense
       * for multi-planar formats only.
       *
       * For MIDPOINT_CHROMA_SAMPLES_BIT, NVIDIA HW on single-plane interleaved
       * YCbCr defaults to COSITED_EVEN, which is inaccurate and fails tests.
       * This can be fixed with a NIR tweak but for now, we only enable this bit
       * for multi-plane formats. See Issue #9525 on the mesa/main tracker.
       */
      features |=
         VK_FORMAT_FEATURE_DISJOINT_BIT |
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT |
         VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT;
   }

   if (cosited_chroma)
      features |= VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT;

   return features;
}

#if KK_PVG
/* The features of the one modifier, LINEAR, for a format: BGRA8, unorm or
 * sRGB, has it as a surface, and what a video frame's planes are as linear
 * textures. */
VkFormatFeatureFlags2
kk_get_linear_modifier_features(struct kk_physical_device *pdev,
                                VkFormat vk_format)
{
   if (kk_is_dma_buf_plane_format(pdev, vk_format))
      return kk_get_image_plane_format_features(pdev, vk_format,
                                                VK_IMAGE_TILING_LINEAR, 0) &
             KK_SURFACE_FEATURES;
   if (!kk_is_surface_format(pdev, vk_format))
      return 0;
   return kk_get_image_plane_format_features(pdev, vk_format,
                                             VK_IMAGE_TILING_OPTIMAL, 0) &
          KK_SURFACE_FEATURES;
}
#endif

static VkFormatFeatureFlags2
vk_image_usage_to_format_features(VkImageUsageFlagBits2KHR usage_flag)
{
   assert(util_bitcount64(usage_flag) == 1);
   switch (usage_flag) {
   case VK_IMAGE_USAGE_TRANSFER_SRC_BIT:
      return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_BLIT_SRC_BIT;
   case VK_IMAGE_USAGE_TRANSFER_DST_BIT:
      return VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_BLIT_DST_BIT;
   case VK_IMAGE_USAGE_SAMPLED_BIT:
      return VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
   case VK_IMAGE_USAGE_STORAGE_BIT:
      return VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
   case VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT:
      return VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
   case VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT:
      return VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   case VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT:
      return VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
             VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   case VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR:
      return VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
   default:
      return 0;
   }
}

uint32_t
kk_image_max_dimension(const struct kk_physical_device *pdev,
                       VkImageType image_type)
{
   /* Base values taken from Apple7
    * https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf */
   switch (image_type) {
   case VK_IMAGE_TYPE_1D:
   case VK_IMAGE_TYPE_2D:
      /* Apple10 and later raise the 1D/2D/cube limit to 32768. */
      return pdev->info.gpu_apple_family >= 10 ? 32768 : 16384;
   case VK_IMAGE_TYPE_3D:
      return 2048;
   default:
      UNREACHABLE("Invalid image type");
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);

   const VkImageUsageFlags2KHR all_usage =
      vk_image_format_info_2_usage(pImageFormatInfo) |
      vk_image_format_info_2_stencil_usage(pImageFormatInfo);

   const VkPhysicalDeviceExternalImageFormatInfo *external_info =
      vk_find_struct_const(pImageFormatInfo->pNext,
                           PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);

   /* Initialize to zero in case we return VK_ERROR_FORMAT_NOT_SUPPORTED */
   memset(&pImageFormatProperties->imageFormatProperties, 0,
          sizeof(pImageFormatProperties->imageFormatProperties));

   const bool r64 = kk_format_is_r64_integer(pImageFormatInfo->format);
   bool tiled = false;
   if (r64 && (!kk_r64_image_supported(pdev, pImageFormatInfo->type,
                                       pImageFormatInfo->tiling, all_usage,
                                       vk_image_format_info_2_flags(pImageFormatInfo)) ||
               (external_info && external_info->handleType)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* Only storage images admitted by the R64 check above. */
   if (vk_image_format_info_2_flags(pImageFormatInfo) &
       (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
        VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) {
#if KK_REMOTE
      tiled = kk_tiled_image_supported(
         pdev, pImageFormatInfo->format, pImageFormatInfo->type, pImageFormatInfo->tiling,
         VK_SAMPLE_COUNT_1_BIT, all_usage, vk_image_format_info_2_flags(pImageFormatInfo));
      if (tiled && external_info && external_info->handleType)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
#endif
#if KK_SPARSE_R64
      if (!tiled) {
      if (!r64)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      const bool d3 = pImageFormatInfo->type == VK_IMAGE_TYPE_3D;
      const uint32_t dim = d3 ? 2048 : 16384;
      pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties){
         .maxExtent = {dim, pImageFormatInfo->type == VK_IMAGE_TYPE_1D ? 1 : dim,
                       d3 ? dim : 1},
         .maxMipLevels = util_logbase2(dim) + 1,
         .maxArrayLayers = d3 ? 1 : 2048,
         .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
         .maxResourceSize = KOSM_SPARSE_HEAP_BYTES,
      };
      return VK_SUCCESS;
      }
#else
      if (!tiled)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
#endif
   }

#if KK_PVG
   /* The one modifier is LINEAR, and an image of it is a surface or a plane
    * of a video frame. */
   const bool dma_buf_plane = kk_is_dma_buf_plane_form(
      pdev, pImageFormatInfo->format, pImageFormatInfo->type,
      pImageFormatInfo->tiling, 1, 1, VK_SAMPLE_COUNT_1_BIT,
      pImageFormatInfo->flags);
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *mod_info =
         vk_find_struct_const(
            pImageFormatInfo->pNext,
            PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT);
      if (mod_info == NULL ||
          mod_info->drmFormatModifier != KK_DRM_FORMAT_MOD_LINEAR ||
          (!dma_buf_plane &&
           !kk_is_surface_form(pdev, pImageFormatInfo->format,
                               pImageFormatInfo->type, 1, 1,
                               VK_SAMPLE_COUNT_1_BIT,
                               pImageFormatInfo->flags)) ||
          (all_usage & ~(VkImageUsageFlags2KHR)KK_SURFACE_USAGE))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   /* A view of a compressed image in an uncompressed format is a second
    * texture laid over the image's memory (kk_image_view.c). A guest's
    * texture has its content on the host, each in memory of its own, so the
    * two would not be one picture. */
   if (vk_format_is_compressed(pImageFormatInfo->format) && !tiled &&
       (pImageFormatInfo->flags &
        VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
#endif

   /* Metal does not support depth/stencil textures that are not 2D (we make 1D
    * textures 2D) */
   if (vk_format_is_depth_or_stencil(pImageFormatInfo->format) &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_3D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const enum pipe_format p_format =
      vk_format_to_pipe_format(pImageFormatInfo->format);

   /* Metal does not support EAC/ETC formats for 3D textures. */
   if (util_format_is_etc(p_format) &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_3D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(pImageFormatInfo->format);

   /* For the purposes of these checks, we don't care about all the extra
    * YCbCr features and we just want the accumulation of features available
    * to all planes of the given format.
    */
   VkFormatFeatureFlags2 features;
   if (ycbcr_info == NULL) {
      features = kk_get_image_plane_format_features(
         pdev, pImageFormatInfo->format, pImageFormatInfo->tiling, 0u);
   } else {
      features = ~0ull;
      assert(ycbcr_info->n_planes > 0);
      for (uint8_t plane = 0; plane < ycbcr_info->n_planes; plane++) {
         const VkFormat plane_format = ycbcr_info->planes[plane].format;
         features &= kk_get_image_plane_format_features(
            pdev, plane_format, pImageFormatInfo->tiling, 0u);
      }
   }

   if (features == 0)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_3D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* TODO_KOSMICKRISP Linear images cannot be used as color attachments as long
    * as input attachments are changed to arrays. Vulkan specifies that any
    * image format supporting the color attachment feature also supports being
    * used as an input attachment, and Metal disallows arrays for linear
    * textures.
    */
#if KK_REMOTE || KK_METAL
   /* On Kosmodrom and native Metal a linear 2D image may be a colour
    * attachment, and an input attachment too: one layer, 2D texture. */
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR &&
       ((all_usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        ((all_usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) &&
         pImageFormatInfo->type != VK_IMAGE_TYPE_2D)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
#else
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR &&
       (all_usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
#endif

   if (ycbcr_info && pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
       pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const uint32_t max_dim =
      kk_image_max_dimension(pdev, pImageFormatInfo->type);
   assert(util_is_power_of_two_nonzero(max_dim));
   uint32_t maxMipLevels = util_logbase2(max_dim) + 1;
   VkExtent3D maxExtent;
   uint32_t maxArraySize;
   switch (pImageFormatInfo->type) {
   case VK_IMAGE_TYPE_1D:
      maxExtent = (VkExtent3D){max_dim, 1, 1};
      maxArraySize = 2048u;
      break;
   case VK_IMAGE_TYPE_2D:
      maxExtent = (VkExtent3D){max_dim, max_dim, 1};
      maxArraySize = 2048u;
      break;
   case VK_IMAGE_TYPE_3D:
      maxExtent = (VkExtent3D){max_dim, max_dim, max_dim};
      maxArraySize = 1u;
      break;
   default:
      UNREACHABLE("Invalid image type");
   }
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR)
      maxArraySize = 1;
   if (tiled && (pImageFormatInfo->flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT))
      maxMipLevels = 1; /* kk_tiled_image_init() */

   if (ycbcr_info != NULL || pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR)
      maxMipLevels = 1;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      maxArraySize = 1;
      maxMipLevels = 1;
   }

   VkSampleCountFlags sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_OPTIMAL &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_2D && ycbcr_info == NULL &&
       (features & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                    VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       !(pImageFormatInfo->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       !(all_usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
      sampleCounts = pdev->info.supported_sample_counts;
   }

   /* From the Vulkan 1.2.199 spec:
    *
    *    "VK_IMAGE_CREATE_EXTENDED_USAGE_BIT specifies that the image can be
    *    created with usage flags that are not supported for the format the
    *    image is created with but are supported for at least one format a
    *    VkImageView created from the image can have."
    *
    * If VK_IMAGE_CREATE_EXTENDED_USAGE_BIT is set, views can be created with
    * different usage than the image so we can't always filter on usage.
    * There is one exception to this below for storage.
    */
   VkImageUsageFlags2KHR view_usage = all_usage;
   if (pImageFormatInfo->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
      view_usage = 0;

   u_foreach_bit64(b, view_usage) {
      VkFormatFeatureFlags2 usage_features =
         vk_image_usage_to_format_features(1ull << b);
      if (usage_features && !(features & usage_features))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   const VkExternalMemoryProperties *ext_mem_props = NULL;
   if (external_info != NULL && external_info->handleType != 0) {
      /* We only support heaps since that's the backing for all our memory and
       * simplifies implementation */
      switch (external_info->handleType) {
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
         ext_mem_props = &kk_mtlheap_mem_props;
         break;
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT:
         if (pImageFormatInfo->tiling != VK_IMAGE_TILING_LINEAR ||
             pImageFormatInfo->type != VK_IMAGE_TYPE_2D) {
            return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                             "MTLBuffer import image must be linear 2D");
         }
         ext_mem_props = &kk_mtlbuffer_mem_props;
         break;
#if KK_PVG
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
         if (dma_buf_plane && external_info->handleType ==
                                 VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
            ext_mem_props = &kk_dma_buf_plane_mem_props;
            break;
         }
         /* What another file takes is a surface: BGRA8 in 2D. An image
          * of another format would go out as memory laid out for the GPU,
          * and a client that picked one (es2gears took a 10-bit config)
          * got no dma-buf. */
         if (!kk_is_surface_form(pdev, pImageFormatInfo->format,
                                 pImageFormatInfo->type, 1, 1,
                                 VK_SAMPLE_COUNT_1_BIT,
                                 pImageFormatInfo->flags))
            return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                             "a dma-buf is a surface: BGRA8 in 2D");
#if KK_REMOTE
         /* On Kosmodrom only a surface goes out (a region has no dma-buf),
          * and an image is a surface only with memory of its own. */
         ext_mem_props = &kk_surface_mem_props;
#else
         ext_mem_props = &kk_dma_buf_mem_props;
#endif
         break;
#endif
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT:
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT: {
         if (pImageFormatInfo->tiling != VK_IMAGE_TILING_LINEAR) {
            return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                             "host memory import image must be linear");
         }
         ext_mem_props = &kk_host_mem_props;
         break;
      }
      default:
         /* From the Vulkan 1.3.256 spec:
          *
          *    "If handleType is not compatible with the [parameters] in
          *    VkPhysicalDeviceImageFormatInfo2, then
          *    vkGetPhysicalDeviceImageFormatProperties2 returns
          *    VK_ERROR_FORMAT_NOT_SUPPORTED."
          */
         return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                          "unsupported VkExternalMemoryHandleTypeFlagBits: %s ",
                          vk_ExternalMemoryHandleTypeFlagBits_to_str(
                             external_info->handleType));
      }
   }

   const unsigned plane_count =
      vk_format_get_plane_count(pImageFormatInfo->format);

   /* From the Vulkan 1.3.259 spec, VkImageCreateInfo:
    *
    *    VUID-VkImageCreateInfo-imageCreateFormatFeatures-02260
    *
    *    "If format is a multi-planar format, and if imageCreateFormatFeatures
    *    (as defined in Image Creation Limits) does not contain
    *    VK_FORMAT_FEATURE_DISJOINT_BIT, then flags must not contain
    *    VK_IMAGE_CREATE_DISJOINT_BIT"
    *
    * This is satisfied trivially because we support DISJOINT on all
    * multi-plane formats.  Also,
    *
    *    VUID-VkImageCreateInfo-format-01577
    *
    *    "If format is not a multi-planar format, and flags does not include
    *    VK_IMAGE_CREATE_ALIAS_BIT, flags must not contain
    *    VK_IMAGE_CREATE_DISJOINT_BIT"
    */
   if (plane_count == 1 &&
       !(pImageFormatInfo->flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
       (pImageFormatInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

#if KK_PVG && !KK_SHADER_2D_VIEW_OF_3D
   /* A 2D view of a 3D image for a shader would be a second texture on the
    * same memory (kk_image_plane_bind), and with the pvg bridge two textures
    * over the same pages are two contents. 2D_ARRAY_COMPATIBLE stays: such
    * views are then only attachments, which name a depth plane of the 3D
    * texture. */
   if (pImageFormatInfo->type == VK_IMAGE_TYPE_3D &&
       (pImageFormatInfo->flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
#endif

   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = maxExtent,
      .maxMipLevels = maxMipLevels,
      .maxArrayLayers = maxArraySize,
      .sampleCounts = r64 || tiled ? VK_SAMPLE_COUNT_1_BIT : sampleCounts,
      .maxResourceSize = UINT32_MAX, /* TODO */
   };

   vk_foreach_struct(sType, s, pImageFormatProperties->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES: {
         VkExternalImageFormatProperties *p = s;
         /* From the Vulkan 1.3.256 spec:
          *
          *    "If handleType is 0, vkGetPhysicalDeviceImageFormatProperties2
          *    will behave as if VkPhysicalDeviceExternalImageFormatInfo was
          *    not present, and VkExternalImageFormatProperties will be
          *    ignored."
          *
          * This is true if and only if ext_mem_props == NULL
          */
         if (ext_mem_props != NULL)
            p->externalMemoryProperties = *ext_mem_props;
         break;
      }
      case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES: {
         VkSamplerYcbcrConversionImageFormatProperties *ycbcr_props = s;
         ycbcr_props->combinedImageSamplerDescriptorCount = plane_count;
         break;
      }
      case VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT: {
         VkHostImageCopyDevicePerformanceQueryEXT *host_props = s;
         /* Optimal device access and identical memory layout if optimization
          * is the same both with and without host transfer usage */
         bool with_host_transfer = kk_image_layout_can_optimize(
            pdev, all_usage, pImageFormatInfo->tiling, pImageFormatInfo->flags,
            p_format);
         bool without_host_transfer = kk_image_layout_can_optimize(
            pdev, all_usage & ~VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
            pImageFormatInfo->tiling, pImageFormatInfo->flags, p_format);
         host_props->optimalDeviceAccess =
            with_host_transfer == without_host_transfer;
         host_props->identicalMemoryLayout = host_props->optimalDeviceAccess;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }

   return VK_SUCCESS;
}

#if KK_SPARSE_R64
static_assert(KK_R64_TILE_WIDTH * KK_R64_TILE_HEIGHT * 8 == KOSM_SPARSE_PAGE,
              "one R64 tile per placement page");

static const VkSparseImageFormatProperties r64_properties = {
   .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
   .imageGranularity = {KK_R64_TILE_WIDTH, KK_R64_TILE_HEIGHT, 1},
   .flags = VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT |
            VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT,
};

static bool
r64_tiled(VkExtent3D e)
{
   return e.width >= KK_R64_TILE_WIDTH && e.height >= KK_R64_TILE_HEIGHT;
}

static uint64_t
r64_slice_size(VkExtent3D e, bool tiled)
{
   if (tiled)
      return (uint64_t)DIV_ROUND_UP(e.width, KK_R64_TILE_WIDTH) *
             DIV_ROUND_UP(e.height, KK_R64_TILE_HEIGHT) * KOSM_SPARSE_PAGE;
   return (uint64_t)e.width * e.height * 8;
}

/* Level starts are page aligned. A linear level packs its array layers
 * and depth slices together, including in the shared opaque mip tail. */
uint64_t
kk_sparse_r64_offset(const struct kk_image *image, unsigned level, unsigned slice)
{
   uint64_t offset = 0;
   for (unsigned l = 0; l < level; ++l) {
      VkExtent3D e = vk_image_mip_level_extent(&image->vk, l);
      uint64_t stride = r64_slice_size(e, l < image->sparse_tail_lod);
      offset += align64(stride * e.depth * image->vk.array_layers, KOSM_SPARSE_PAGE);
   }
   if (slice) {
      VkExtent3D e = vk_image_mip_level_extent(&image->vk, level);
      offset += slice * r64_slice_size(e, level < image->sparse_tail_lod);
   }
   return offset;
}
#endif

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount, VkSparseImageFormatProperties2 *pProperties)
{
   VK_OUTARRAY_MAKE_TYPED(VkSparseImageFormatProperties2, out, pProperties, pPropertyCount);
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
#if KK_REMOTE
   if (kk_tiled_image_supported(pdev, pFormatInfo->format, pFormatInfo->type, pFormatInfo->tiling,
                                pFormatInfo->samples, pFormatInfo->usage, 0)) {
      vk_outarray_append_typed(VkSparseImageFormatProperties2, &out, props) {
         props->properties = kk_tiled_format_properties(pFormatInfo->format);
      }
   }
#endif
#if KK_SPARSE_R64
   if (kk_format_is_r64_integer(pFormatInfo->format) &&
       pFormatInfo->samples == VK_SAMPLE_COUNT_1_BIT &&
       kk_r64_image_supported(pdev, pFormatInfo->type, pFormatInfo->tiling, pFormatInfo->usage,
                               VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
      vk_outarray_append_typed(VkSparseImageFormatProperties2, &out, props) {
         props->properties = r64_properties;
      }
   }
#endif
}

static VkResult
kk_image_init(struct kk_device *dev, struct kk_image *image,
              const VkImageCreateInfo *pCreateInfo,
              uint32_t linear_pitch_override)
{
   vk_image_init(&dev->vk, &image->vk, pCreateInfo);

   if (kk_format_is_r64_integer(pCreateInfo->format) &&
       (!kk_r64_image_supported(kk_device_physical(dev), pCreateInfo->imageType,
                                pCreateInfo->tiling, image->vk.usage,
                                image->vk.create_flags) ||
        pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT ||
        image->vk.external_handle_types)) {
      vk_image_finish(&image->vk);
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

#if KK_REMOTE
   const bool tiled =
      (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
      kk_tiled_image_supported(kk_device_physical(dev), pCreateInfo->format, pCreateInfo->imageType,
                               pCreateInfo->tiling, pCreateInfo->samples, image->vk.usage,
                               image->vk.create_flags);
   if (tiled ? image->vk.external_handle_types != 0
             : !KK_SPARSE_R64 && (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) {
      vk_image_finish(&image->vk);
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }
#endif
#if KK_SPARSE_R64
   if (!tiled && (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) {
      VkExtent3D e = image->vk.extent;
      const bool d3 = image->vk.image_type == VK_IMAGE_TYPE_3D;
      const unsigned dim = d3 ? 2048 : 16384;
      if (!kk_format_is_r64_integer(image->vk.format) ||
          !e.width || e.width > dim || !e.height || e.height > dim ||
          !e.depth || e.depth > (d3 ? dim : 1) ||
          (image->vk.image_type == VK_IMAGE_TYPE_1D && e.height != 1) ||
          !image->vk.array_layers || image->vk.array_layers > (d3 ? 1 : 2048) ||
          !image->vk.mip_levels ||
          image->vk.mip_levels > util_logbase2(MAX3(e.width, e.height, e.depth)) + 1) {
         vk_image_finish(&image->vk);
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
      image->plane_count = 1;
      if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) {
         while (image->sparse_tail_lod < image->vk.mip_levels &&
                r64_tiled(vk_image_mip_level_extent(&image->vk, image->sparse_tail_lod)))
            image->sparse_tail_lod++;
      }
      image->sparse_size = kk_sparse_r64_offset(image, image->vk.mip_levels, 0);
      if (image->sparse_size > KOSM_SPARSE_HEAP_BYTES) {
         vk_image_finish(&image->vk);
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
      return VK_SUCCESS;
   }
#endif

   const struct wsi_image_create_info *wsi_info =
      vk_find_struct_const(pCreateInfo->pNext, WSI_IMAGE_CREATE_INFO_MESA);
   image->scanout = wsi_info && wsi_info->scanout;
   image->wsi = wsi_info != NULL;
   image->app_sampled = image->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT;
   image->app_storage = image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT;
   image->color_transfer_only =
      image->vk.usage == (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

#if KK_PVG && !defined(_WIN32) && !DETECT_OS_APPLE
   /* An image of the LINEAR modifier, or one that goes out as a dma-buf,
    * has a surface as its memory when it has a surface's form. */
   bool surface_form = kk_is_surface_form(
      kk_device_physical(dev), pCreateInfo->format, pCreateInfo->imageType,
      pCreateInfo->mipLevels, pCreateInfo->arrayLayers, pCreateInfo->samples,
      pCreateInfo->flags);
   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
      const VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_explicit =
         vk_find_struct_const(
            pCreateInfo->pNext,
            IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
      bool linear = false;
      if (mod_list) {
         for (uint32_t i = 0; i < mod_list->drmFormatModifierCount; i++)
            linear |= mod_list->pDrmFormatModifiers[i] ==
                      KK_DRM_FORMAT_MOD_LINEAR;
      }
      if (kk_is_dma_buf_plane_form(
             kk_device_physical(dev), pCreateInfo->format,
             pCreateInfo->imageType, pCreateInfo->tiling,
             pCreateInfo->mipLevels, pCreateInfo->arrayLayers,
             pCreateInfo->samples, pCreateInfo->flags)) {
         const uint32_t width_B =
            pCreateInfo->extent.width * vk_format_get_blocksize(pCreateInfo->format);
         /* What Metal wants of a linear texture's rows and start. */
         const uint64_t align_B =
            mtl_minimum_linear_texture_alignment_for_pixel_format(
               dev->mtl_handle,
               vk_format_to_mtl_pixel_format(pCreateInfo->format));
         /* With a list the layout is ours: from the start, rows as close as
          * Metal takes them. */
         const VkSubresourceLayout own = {
            .rowPitch = align64(width_B, align_B),
         };
         const VkSubresourceLayout *plane = linear ? &own : NULL;
         if (mod_explicit && mod_explicit->drmFormatModifierPlaneCount == 1 &&
             mod_explicit->drmFormatModifier == KK_DRM_FORMAT_MOD_LINEAR)
            plane = &mod_explicit->pPlaneLayouts[0];
         if (!plane || plane->rowPitch < width_B ||
             plane->rowPitch > UINT32_MAX || plane->rowPitch % align_B ||
             plane->offset > UINT32_MAX || plane->offset % align_B) {
            vk_image_finish(&image->vk);
            return vk_errorf(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                             "a plane of a video frame is LINEAR, its start "
                             "and rows a multiple of %u bytes",
                             (unsigned)align_B);
         }
         image->dma_buf_plane = true;
         image->dma_buf_offset_B = plane->offset;
         image->dma_buf_pitch_B = plane->rowPitch;
         linear = surface_form = true;
      } else if (mod_explicit) {
         linear =
            mod_explicit->drmFormatModifier == KK_DRM_FORMAT_MOD_LINEAR &&
            mod_explicit->drmFormatModifierPlaneCount == 1 &&
            mod_explicit->pPlaneLayouts[0].offset == 0 &&
            mod_explicit->pPlaneLayouts[0].rowPitch ==
               (VkDeviceSize)kk_surface_pitch(pCreateInfo->extent.width);
      }
      if (!linear || !surface_form)
         return vk_errorf(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                          "the one modifier is LINEAR, a surface of BGRA8 "
                          "with four bytes a pixel");
      image->vk.drm_format_mod = KK_DRM_FORMAT_MOD_LINEAR;
      image->scanout = !image->dma_buf_plane;
   } else if (surface_form && (image->vk.external_handle_types &
                               KK_SURFACE_HANDLE_TYPES)) {
      image->scanout = true;
   }
#endif

   if ((image->vk.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       image->vk.samples > 1) {
      image->vk.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
      image->vk.stencil_usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
   }

   if (image->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
      image->vk.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
   if (image->vk.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) {
      if (util_format_is_depth_or_stencil(
             vk_format_to_pipe_format(image->vk.format))) {
         image->vk.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
         image->vk.stencil_usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
      } else {
         image->vk.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      }
   }

   image->plane_count = vk_format_get_plane_count(pCreateInfo->format);
   image->disjoint = image->plane_count > 1 &&
                     (pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(pCreateInfo->format);
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      VkFormat format =
         ycbcr_info ? ycbcr_info->planes[plane].format : pCreateInfo->format;
      enum pipe_format p_format = vk_format_to_pipe_format(format);
      if (kk_get_va_format(p_format) == NULL) {
         vk_image_finish(&image->vk);
         return vk_errorf(dev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                          "Unsupported image format %d", format);
      }
      const uint8_t width_scale =
         ycbcr_info ? ycbcr_info->planes[plane].denominator_scales[0] : 1;
      const uint8_t height_scale =
         ycbcr_info ? ycbcr_info->planes[plane].denominator_scales[1] : 1;
      kk_image_layout_init(dev, &image->vk, p_format,
                           width_scale, height_scale,
                           &image->planes[plane].layout);
   }

#if KK_METAL
   if (linear_pitch_override > 0 && image->plane_count == 1 &&
       image->vk.image_type == VK_IMAGE_TYPE_2D &&
       image->planes[0].layout.linear) {
      struct kk_image_layout *layout = &image->planes[0].layout;
      if (linear_pitch_override >= layout->linear_stride_B &&
          (layout->align_B == 0 ||
           (linear_pitch_override % layout->align_B) == 0)) {
         layout->linear_stride_B = linear_pitch_override;
         layout->layer_stride_B =
            (uint64_t)layout->linear_stride_B * layout->height_px;
         layout->size_B = layout->layer_stride_B;
         layout->level_offsets_B[0] = 0;
         layout->level_offsets_B[1] = layout->layer_stride_B;
      } else {
         mesa_loge("kk_image_init: rejected linear_pitch_override=%u (min_stride=%u align=%llu fmt=%u %ux%u)",
                   linear_pitch_override, layout->linear_stride_B,
                   (unsigned long long)layout->align_B,
                   (unsigned)image->vk.format, image->vk.extent.width,
                   image->vk.extent.height);
      }
   }
#else
   (void)linear_pitch_override;
#endif

#if KK_PVG
   if (image->scanout) {
      /* A surface's texture is not a texture over a buffer, whatever the
       * tiling says, and its rows are four bytes a pixel apart, as the
       * kernel driver makes them. */
      struct kk_image_layout *layout = &image->planes[0].layout;
      layout->linear = false;
      layout->linear_stride_B = kk_surface_pitch(image->vk.extent.width);
      layout->layer_stride_B =
         (uint64_t)layout->linear_stride_B * image->vk.extent.height;
      layout->size_B = layout->layer_stride_B;
      image->scanout_pitch_B = layout->linear_stride_B;
   }
   if (image->dma_buf_plane) {
      struct kk_image_layout *layout = &image->planes[0].layout;
      layout->linear = true;
      layout->linear_stride_B = image->dma_buf_pitch_B;
      layout->layer_stride_B =
         (uint64_t)image->dma_buf_pitch_B * image->vk.extent.height;
      layout->size_B = layout->layer_stride_B;
      layout->level_offsets_B[0] = 0;
      layout->level_offsets_B[1] = layout->layer_stride_B;
   }
#endif

#if KK_REMOTE
   if (tiled) {
      const VkResult result = kk_tiled_image_init(dev, image);
      if (result != VK_SUCCESS) {
         vk_image_finish(&image->vk);
         return result;
      }
   }
#endif

   return VK_SUCCESS;
}

static void
kk_image_plane_size_align_B(struct kk_device *dev, const struct kk_image *image,
                            const struct kk_image_plane *plane,
                            uint64_t *size_B_out, uint64_t *align_B_out)
{
   *size_B_out = plane->layout.size_B;
   *align_B_out = plane->layout.align_B;
}

static void
kk_image_plane_finish(struct kk_device *dev, struct kk_image_plane *plane,
                      VkImageCreateFlags create_flags,
                      const VkAllocationCallbacks *pAllocator)
{
   if (plane->mtl_handle != NULL)
      mtl_release(plane->mtl_handle);
   if (plane->mtl_handle_array != NULL)
      mtl_release(plane->mtl_handle_array);
}

static void
kk_image_finish(struct kk_device *dev, struct kk_image *image,
                const VkAllocationCallbacks *pAllocator)
{
#if KK_SPARSE_R64
   if (image->sparse_buffer)
      mtl_release(image->sparse_buffer);
#endif
   if (image->tiles && image->tiles->blocks)
      mtl_release(image->tiles->blocks);
   if (image->tiles && image->tiles->codes)
      mtl_release(image->tiles->codes);
   vk_free(&dev->vk.alloc, image->tiles);
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      kk_image_plane_finish(dev, &image->planes[plane], image->vk.create_flags,
                            pAllocator);
   }

   vk_image_finish(&image->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   struct kk_image *image;
   VkResult result;
   uint32_t linear_pitch_override = kk_host_take_next_linear_image_pitch();

   if (wsi_common_is_swapchain_image(pCreateInfo))
      return wsi_common_create_swapchain_image(&pdev->wsi_device, pCreateInfo,
                                               pImage);

   image = vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*image), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!image)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = kk_image_init(dev, image, pCreateInfo, linear_pitch_override);
   if (result != VK_SUCCESS) {
      vk_free2(&dev->vk.alloc, pAllocator, image);
      return result;
   }

#if KK_REMOTE
   if (image->tiles) {
      result = kk_tiled_image_create(dev, image);
      if (result != VK_SUCCESS) {
         kk_image_finish(dev, image, pAllocator);
         vk_free2(&dev->vk.alloc, pAllocator, image);
         return result;
      }
   }
#endif
#if KK_SPARSE_R64
   if (image->sparse_size) {
      image->sparse_buffer = kosm_sparse_buffer(dev->mtl_handle, image->sparse_size,
                                                kk_air_sparse_r64_residency());
      if (!image->sparse_buffer) {
         kk_image_finish(dev, image, pAllocator);
         vk_free2(&dev->vk.alloc, pAllocator, image);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      image->planes[0].addr = mtl_buffer_get_gpu_address(image->sparse_buffer);
   }
#endif
   *pImage = kk_image_to_handle(image);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyImage(VkDevice device, VkImage _image,
                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_image, image, _image);

   if (!image)
      return;

#if KK_REMOTE && DETECT_OS_LINUX
   if (image->overlay_pool)
      kk_DestroyCommandPool(device, image->overlay_pool, NULL);
   if (image->overlay_upload)
      kk_destroy_bo(dev, image->overlay_upload);
#endif
   kk_image_finish(dev, image, pAllocator);
   vk_free2(&dev->vk.alloc, pAllocator, image);
}

static void
kk_image_plane_add_req(struct kk_device *dev, const struct kk_image *image,
                       const struct kk_image_plane *plane, uint64_t *size_B,
                       uint32_t *align_B)
{
   assert(util_is_power_of_two_or_zero64(*align_B));
   uint64_t plane_size_B, plane_align_B;
   kk_image_plane_size_align_B(dev, image, plane, &plane_size_B,
                               &plane_align_B);

   *align_B = MAX2(*align_B, plane_align_B);
   *size_B = align64(*size_B, plane_align_B);
   *size_B += plane_size_B;
}

static void
kk_get_image_memory_requirements(struct kk_device *dev, struct kk_image *image,
                                 VkImageAspectFlags aspects,
                                 VkMemoryRequirements2 *pMemoryRequirements)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   uint32_t memory_types = BITFIELD_MASK(pdev->mem_type_count) & ~pdev->sparse_types;

   /* Remove non host visible heaps from the types for host image copy in case
    * of potential issues. This should be removed when we get ReBAR.
    */
   if (image->vk.usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT) {
      for (uint32_t i = 0; i < pdev->mem_type_count; i++) {
         if (!(pdev->mem_types[i].propertyFlags &
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            memory_types &= ~BITFIELD_BIT(i);
      }
   }

   // TODO hope for the best?

#if KK_PVG
   /* Memory without pages (kk_get_texture_heap_size): an
    * image whose every plane is a texture of the host's own content takes
    * it, and no other; what has to have pages never does: an image that
    * leaves the device or came into it, a window system's, a surface, one
    * over a buffer. */
   if (pdev->pageless_types) {
      bool texture = image->vk.tiling == VK_IMAGE_TILING_OPTIMAL &&
                     image->vk.external_handle_types == 0 &&
                     !image->scanout && !image->wsi &&
                     !(image->vk.usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT);
      for (unsigned plane = 0; plane < image->plane_count; plane++)
         texture &= !image->planes[plane].layout.linear;
      if (texture)
         memory_types = pdev->pageless_types;
      else
         memory_types &= ~pdev->pageless_types;
   }
#endif

   uint64_t size_B = 0;
   uint32_t align_B = 0;
#if KK_REMOTE
   if (image->tiles) {
      size_B = kk_tiled_image_size(image);
      align_B = KK_TILE_B;
   } else
#endif
#if KK_SPARSE_R64
   if (image->sparse_size) {
      memory_types = pdev->sparse_types;
      size_B = image->sparse_size;
      align_B = KOSM_SPARSE_PAGE;
   } else
#endif
   if (image->disjoint) {
      uint8_t plane = kk_image_memory_aspects_to_plane(image, aspects);
      kk_image_plane_add_req(dev, image, &image->planes[plane], &size_B,
                             &align_B);
   } else {
      for (unsigned plane = 0; plane < image->plane_count; plane++) {
         kk_image_plane_add_req(dev, image, &image->planes[plane], &size_B,
                                &align_B);
      }
   }

   size_B += image->dma_buf_offset_B;

   pMemoryRequirements->memoryRequirements.memoryTypeBits = memory_types;
   pMemoryRequirements->memoryRequirements.alignment = align_B;
   pMemoryRequirements->memoryRequirements.size = size_B;

   vk_foreach_struct(sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *dedicated = ext;
         /* A surface is memory of its own. */
         dedicated->prefersDedicatedAllocation =
            image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ||
            (KK_PVG && image->scanout);
         dedicated->requiresDedicatedAllocation =
            dedicated->prefersDedicatedAllocation;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_GetImageMemoryRequirements2(VkDevice device,
                               const VkImageMemoryRequirementsInfo2 *pInfo,
                               VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_image, image, pInfo->image);

   const VkImagePlaneMemoryRequirementsInfo *plane_info =
      vk_find_struct_const(pInfo->pNext, IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO);
   const VkImageAspectFlags aspects =
      image->disjoint ? plane_info->planeAspect : image->vk.aspects;

   kk_get_image_memory_requirements(dev, image, aspects, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceImageMemoryRequirements(VkDevice device,
                                    const VkDeviceImageMemoryRequirements *pInfo,
                                    VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   ASSERTED VkResult result;
   struct kk_image image = {0};

   result = kk_image_init(dev, &image, pInfo->pCreateInfo, 0);
   assert(result == VK_SUCCESS);

   const VkImageAspectFlags aspects =
      image.disjoint ? pInfo->planeAspect : image.vk.aspects;

   kk_get_image_memory_requirements(dev, &image, aspects, pMemoryRequirements);

   kk_image_finish(dev, &image, NULL);
}

static void
sparse_requirements(const struct kk_image *image, uint32_t *count,
                    VkSparseImageMemoryRequirements2 *requirements)
{
   VK_OUTARRAY_MAKE_TYPED(VkSparseImageMemoryRequirements2, out, requirements, count);
#if KK_REMOTE
   if (image->tiles && (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
      vk_outarray_append_typed(VkSparseImageMemoryRequirements2, &out, req) {
         req->memoryRequirements = kk_tiled_image_requirements(image);
      }
   }
#endif
#if KK_SPARSE_R64
   if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) {
      const uint64_t tail = kk_sparse_r64_offset(image, image->sparse_tail_lod, 0);
      vk_outarray_append_typed(VkSparseImageMemoryRequirements2, &out, req) {
         req->memoryRequirements = (VkSparseImageMemoryRequirements){
            .formatProperties = r64_properties,
            .imageMipTailFirstLod = image->sparse_tail_lod,
            .imageMipTailOffset = tail,
            .imageMipTailSize = image->sparse_size - tail,
         };
      }
   }
#endif
}

VKAPI_ATTR void VKAPI_CALL
kk_GetImageSparseMemoryRequirements2(
   VkDevice device, const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   VK_FROM_HANDLE(kk_image, image, pInfo->image);
   sparse_requirements(image,
                       pSparseMemoryRequirementCount, pSparseMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceImageSparseMemoryRequirements(
   VkDevice device, const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
#if KK_REMOTE
   VK_FROM_HANDLE(kk_device, dev, device);
   const VkImageCreateInfo *ci = pInfo->pCreateInfo;
   VkImageCreateFlags2KHR flags = vk_image_create_flags(ci);
   if ((flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) &&
       (kk_device_physical(dev)->tiled ||
        (kk_format_is_r64_integer(ci->format) &&
         kk_r64_image_supported(kk_device_physical(dev), ci->imageType, ci->tiling,
                                vk_image_usage_flags(ci), flags)))) {
      /* Apply the same extent, mip and external-memory checks as creation.
       * Initialization alone does not reserve a sparse virtual address. */
      struct kk_image image = {0};
      if (kk_image_init(dev, &image, ci, 0) == VK_SUCCESS) {
         sparse_requirements(&image, pSparseMemoryRequirementCount,
                             pSparseMemoryRequirements);
         kk_image_finish(dev, &image, NULL);
         return;
      }
   }
#endif
   *pSparseMemoryRequirementCount = 0;
}

static void
kk_get_image_subresource_layout(struct kk_device *dev, struct kk_image *image,
                                const VkImageSubresource2KHR *pSubresource,
                                VkSubresourceLayout2KHR *pLayout)
{
   const VkImageSubresource *isr = &pSubresource->imageSubresource;

   const uint8_t p = kk_image_memory_aspects_to_plane(image, isr->aspectMask);
   const struct kk_image_plane *plane = &image->planes[p];

   uint64_t offset_B = image->dma_buf_offset_B;
   if (!image->disjoint) {
      uint32_t align_B = 0;
      for (unsigned i = 0; i < p; i++) {
         kk_image_plane_add_req(dev, image, &image->planes[i], &offset_B,
                                &align_B);
      }
   }

   pLayout->subresourceLayout = (VkSubresourceLayout){
      .offset = offset_B,
      .size = plane->layout.size_B,
      .rowPitch = plane->layout.linear_stride_B,
      .arrayPitch = plane->layout.layer_stride_B,
      .depthPitch = 1u,
   };

   /* The window system hands the display this pitch with the memory. */
   if (image->scanout && image->scanout_pitch_B)
      pLayout->subresourceLayout.rowPitch = image->scanout_pitch_B;

   VkSubresourceHostMemcpySize *memcpy_size =
      vk_find_struct(pLayout, SUBRESOURCE_HOST_MEMCPY_SIZE_EXT);
   if (memcpy_size) {
      memcpy_size->size = pLayout->subresourceLayout.size;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_GetImageSubresourceLayout2KHR(VkDevice device, VkImage _image,
                                 const VkImageSubresource2KHR *pSubresource,
                                 VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_image, image, _image);

   kk_get_image_subresource_layout(dev, image, pSubresource, pLayout);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceImageSubresourceLayoutKHR(
   VkDevice device, const VkDeviceImageSubresourceInfoKHR *pInfo,
   VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   ASSERTED VkResult result;
   struct kk_image image = {0};

   result = kk_image_init(dev, &image, pInfo->pCreateInfo, 0);
   assert(result == VK_SUCCESS);

   kk_get_image_subresource_layout(dev, &image, pInfo->pSubresource, pLayout);

   kk_image_finish(dev, &image, NULL);
}

mtl_texture *
kk_image_plane_create_texture(struct kk_image_plane *plane,
                              struct kk_image_layout *layout, uint64_t offset_B)
{
   uint64_t mem_offset_B = plane->mem_offset_B + offset_B;

   /* Linear textures in Metal need to be allocated through a buffer... */
   if (plane->layout.linear)
      return mtl_new_texture_with_descriptor_linear(plane->mem->bo->map, layout,
                                                    mem_offset_B);

   return mtl_new_texture_with_descriptor(plane->mem->bo->mtl_handle, layout,
                                          mem_offset_B);
}

static VkResult
kk_image_plane_bind(struct kk_device *dev, struct kk_image *image,
                    struct kk_image_plane *plane, struct kk_device_memory *mem,
                    uint64_t *offset_B)
{
   uint64_t plane_size_B, plane_align_B;
   kk_image_plane_size_align_B(dev, image, plane, &plane_size_B,
                               &plane_align_B);
   *offset_B = align64(*offset_B, plane_align_B);

   assert(plane->layout.linear || mem->bo->mtl_handle);

   plane->mem = mem;
   plane->mem_offset_B = *offset_B;
   plane->mtl_handle = kk_image_plane_create_texture(plane, &plane->layout, 0u);
   if (plane->mtl_handle == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   if (image->vk.base.object_name)
      mtl_resource_set_label(plane->mtl_handle, image->vk.base.object_name);

   plane->addr = mem->bo->gpu + *offset_B;

   /* Create auxiliary 2D array texture for 3D images so we can use 2D views of
    * it. Not with the pvg bridge: a texture's content is the host's, so a
    * second texture over the memory would be a second content. There a 2D
    * view of a 3D image is the 3D texture, and an attachment of it names
    * the depth plane (bridge/pvg/mtl_encoder.c). */
   if (!KK_PVG && plane->layout.type == MTL_TEXTURE_TYPE_3D &&
       (image->vk.create_flags &
        (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
         VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT))) {
      struct kk_image_layout array_layout = plane->layout;
      array_layout.type = MTL_TEXTURE_TYPE_2D_ARRAY;
      array_layout.layers = array_layout.layers * array_layout.depth_px;
      array_layout.depth_px = 1u;
      plane->mtl_handle_array = mtl_new_texture_with_descriptor(
         mem->bo->mtl_handle, &array_layout, *offset_B);
      if (plane->mtl_handle_array == NULL)
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      if (image->vk.base.object_name)
         mtl_resource_set_label(plane->mtl_handle_array,
                                image->vk.base.object_name);
   }

   *offset_B += plane_size_B;

   return VK_SUCCESS;
}

static VkResult
kk_bind_image_memory(struct kk_device *dev, const VkBindImageMemoryInfo *info)
{
   VK_FROM_HANDLE(kk_device_memory, mem, info->memory);
   VK_FROM_HANDLE(kk_image, image, info->image);
   VkResult result;

   /* Ignore this struct on Android, we cannot access swapchain structures
    * there. */
#ifdef KK_USE_WSI_PLATFORM
   const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
      vk_find_struct_const(info->pNext, BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

   if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(wsi_swapchain, swapchain, swapchain_info->swapchain);
      VkImage _wsi_image =
         swapchain->get_wsi_image(swapchain, swapchain_info->imageIndex)->image;
      VK_FROM_HANDLE(kk_image, wsi_img, _wsi_image);

      assert(image->plane_count == 1);
      assert(wsi_img->plane_count == 1);

      struct kk_image_plane *plane = &image->planes[0];
      struct kk_image_plane *swapchain_plane = &wsi_img->planes[0];

      /* Copy swapchain plane data retaining relevant resources. */
      plane->layout = swapchain_plane->layout;
      plane->mtl_handle = mtl_retain(swapchain_plane->mtl_handle);
      plane->mtl_handle_array =
         swapchain_plane->mtl_handle_array
            ? mtl_retain(swapchain_plane->mtl_handle_array)
            : NULL;
      plane->addr = swapchain_plane->addr;

      return VK_SUCCESS;
   }
#endif

   uint64_t offset_B = info->memoryOffset + image->dma_buf_offset_B;
   if (image->dma_buf_plane &&
       (!mem->bo || offset_B > mem->bo->size_B ||
        image->planes[0].layout.size_B > mem->bo->size_B - offset_B))
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "a plane that ends past its memory");
   if (image->disjoint) {
      const VkBindImagePlaneMemoryInfo *plane_info =
         vk_find_struct_const(info->pNext, BIND_IMAGE_PLANE_MEMORY_INFO);
      const uint8_t plane =
         kk_image_memory_aspects_to_plane(image, plane_info->planeAspect);
      result =
         kk_image_plane_bind(dev, image, &image->planes[plane], mem, &offset_B);
      if (result != VK_SUCCESS)
         return result;
   } else {
      for (unsigned plane = 0; plane < image->plane_count; plane++) {
         result = kk_image_plane_bind(dev, image, &image->planes[plane], mem,
                                      &offset_B);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_BindImageMemory2(VkDevice device, uint32_t bindInfoCount,
                    const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VkResult first_error_or_success = VK_SUCCESS;

   for (uint32_t i = 0; i < bindInfoCount; ++i) {
      VkResult result = kk_bind_image_memory(dev, &pBindInfos[i]);

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status != NULL && status->pResult != NULL)
         *status->pResult = result;

      if (first_error_or_success == VK_SUCCESS)
         first_error_or_success = result;
   }

   return first_error_or_success;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetImageOpaqueCaptureDescriptorDataEXT(
   VkDevice _device, const VkImageCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   return VK_SUCCESS;
}

struct kk_host_copy_info {
   struct mtl_texture_memory_copy mtl_data;
   size_t buffer_slice_size_B;
};

static struct kk_host_copy_info
vk_image_to_memory_copy_to_mtl_texture_memory_copy(
   const VkImageToMemoryCopy *region, const struct kk_image_plane *plane)
{
   struct kk_host_copy_info copy;
   enum pipe_format p_format = plane->layout.format.pipe;
   if (region->imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT)
      p_format = util_format_get_depth_only(p_format);
   else if (region->imageSubresource.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT)
      p_format = PIPE_FORMAT_S8_UINT;

   const uint32_t buffer_width = region->memoryRowLength
                                    ? region->memoryRowLength
                                    : region->imageExtent.width;
   const uint32_t buffer_height = region->memoryImageHeight
                                     ? region->memoryImageHeight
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
   copy.buffer_slice_size_B = buffer_size_2d_B * region->imageExtent.depth;

   return copy;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CopyImageToMemory(UNUSED VkDevice device,
                     const VkCopyImageToMemoryInfo *pCopyImageToMemoryInfo)
{
   VK_FROM_HANDLE(kk_image, image, pCopyImageToMemoryInfo->srcImage);

   for (unsigned r = 0; r < pCopyImageToMemoryInfo->regionCount; r++) {
      const VkImageToMemoryCopy *region = &pCopyImageToMemoryInfo->pRegions[r];

      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];

      struct kk_host_copy_info info =
         vk_image_to_memory_copy_to_mtl_texture_memory_copy(region, plane);

      uint8_t *host_ptr = region->pHostPointer;
      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         mtl_texture_get_bytes(plane->mtl_handle, host_ptr, &info.mtl_data);
         host_ptr += info.buffer_slice_size_B;
      }
   }

   return VK_SUCCESS;
}

static struct kk_host_copy_info
vk_memory_to_image_copy_to_mtl_texture_memory_copy(
   const VkMemoryToImageCopy *region, const struct kk_image_plane *plane)
{
   /* Prevent code duplication by mapping between structures */
   const VkImageToMemoryCopy mapped = {
      .memoryRowLength = region->memoryRowLength,
      .memoryImageHeight = region->memoryImageHeight,
      .imageSubresource = region->imageSubresource,
      .imageOffset = region->imageOffset,
      .imageExtent = region->imageExtent,
   };
   return vk_image_to_memory_copy_to_mtl_texture_memory_copy(&mapped, plane);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CopyMemoryToImage(UNUSED VkDevice device,
                     const VkCopyMemoryToImageInfo *pCopyMemoryToImageInfo)
{
   VK_FROM_HANDLE(kk_image, image, pCopyMemoryToImageInfo->dstImage);

   for (int r = 0; r < pCopyMemoryToImageInfo->regionCount; r++) {
      const VkMemoryToImageCopy *region = &pCopyMemoryToImageInfo->pRegions[r];

      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];

      struct kk_host_copy_info info =
         vk_memory_to_image_copy_to_mtl_texture_memory_copy(region, plane);

      const uint8_t *host_ptr = region->pHostPointer;
      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         mtl_texture_replace_region(plane->mtl_handle, host_ptr,
                                    &info.mtl_data);
         host_ptr += info.buffer_slice_size_B;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CopyImageToImage(VkDevice device,
                    const VkCopyImageToImageInfo *pCopyImageToImageInfo)
{
   VK_FROM_HANDLE(kk_image, src, pCopyImageToImageInfo->srcImage);

   /* Determine the buffer size required to satisfy all copies */
   uint64_t buffer_size = 0;
   for (uint32_t i = 0u; i < pCopyImageToImageInfo->regionCount; i++) {
      const VkImageCopy2 *region = &pCopyImageToImageInfo->pRegions[i];

      uint8_t src_index =
         kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
      struct kk_image_plane *src_plane = &src->planes[src_index];

      buffer_size = MAX2(buffer_size, src_plane->layout.size_B);
   }

   /* Metal does not provide a direct image-to-image host copy, so we implement
    * host image-to-image copy using CopyImageToMemory and CopyMemoryToImage */
   uint8_t *temp = ralloc_size(NULL, buffer_size);
   if (!temp)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0u; i < pCopyImageToImageInfo->regionCount; ++i) {
      const VkImageCopy2 *region = &pCopyImageToImageInfo->pRegions[i];

      VkImageToMemoryCopy src_copy = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
         .pNext = NULL,
         .pHostPointer = temp,
         .memoryRowLength = 0,
         .memoryImageHeight = 0,
         .imageSubresource = region->srcSubresource,
         .imageOffset = region->srcOffset,
         .imageExtent = region->extent,
      };
      VkCopyImageToMemoryInfo src_copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
         .pNext = NULL,
         .flags = pCopyImageToImageInfo->flags,
         .srcImage = pCopyImageToImageInfo->srcImage,
         .srcImageLayout = pCopyImageToImageInfo->srcImageLayout,
         .regionCount = 1,
         .pRegions = &src_copy,
      };
      result = kk_CopyImageToMemory(device, &src_copy_info);
      if (result != VK_SUCCESS)
         break;

      VkMemoryToImageCopy dst_copy = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
         .pNext = NULL,
         .pHostPointer = temp,
         .memoryRowLength = 0,
         .memoryImageHeight = 0,
         .imageSubresource = region->dstSubresource,
         .imageOffset = region->dstOffset,
         .imageExtent = region->extent,
      };
      VkCopyMemoryToImageInfo dst_copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
         .pNext = NULL,
         .flags = pCopyImageToImageInfo->flags,
         .dstImage = pCopyImageToImageInfo->dstImage,
         .dstImageLayout = pCopyImageToImageInfo->dstImageLayout,
         .regionCount = 1,
         .pRegions = &dst_copy,
      };
      result = kk_CopyMemoryToImage(device, &dst_copy_info);
      if (result != VK_SUCCESS)
         break;
   }

   ralloc_free(temp);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_TransitionImageLayoutEXT(
   UNUSED VkDevice device, UNUSED uint32_t transitionCount,
   UNUSED const VkHostImageLayoutTransitionInfoEXT *transitions)
{
   /* We don't do anything with layouts so this should be a no-op */
   return VK_SUCCESS;
}

void
kk_image_set_label(struct kk_image *image, const char *label)
{
   for (uint8_t i = 0; i < image->plane_count; i++) {
      if (image->planes[i].mtl_handle)
         mtl_resource_set_label(image->planes[i].mtl_handle, label);
      if (image->planes[i].mtl_handle_array)
         mtl_resource_set_label(image->planes[i].mtl_handle_array, label);
   }
}
