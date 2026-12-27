/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_buffer_view.h"

#include "kk_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_image_layout.h"
#include "kk_nir_lower_vbo.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_format.h"

#include "vk_format.h"

/* The format of one component of a three component texel buffer format, or
 * PIPE_FORMAT_NONE. A view can be held in it, three texels an element.
 */
static enum pipe_format
kk_texel_buffer_component_format(enum pipe_format p_format)
{
   switch (p_format) {
   case PIPE_FORMAT_R8G8B8_UNORM:
      return PIPE_FORMAT_R8_UNORM;
   case PIPE_FORMAT_R8G8B8_SNORM:
      return PIPE_FORMAT_R8_SNORM;
   case PIPE_FORMAT_R8G8B8_UINT:
      return PIPE_FORMAT_R8_UINT;
   case PIPE_FORMAT_R8G8B8_SINT:
      return PIPE_FORMAT_R8_SINT;
   case PIPE_FORMAT_R16G16B16_UNORM:
      return PIPE_FORMAT_R16_UNORM;
   case PIPE_FORMAT_R16G16B16_SNORM:
      return PIPE_FORMAT_R16_SNORM;
   case PIPE_FORMAT_R16G16B16_UINT:
      return PIPE_FORMAT_R16_UINT;
   case PIPE_FORMAT_R16G16B16_SINT:
      return PIPE_FORMAT_R16_SINT;
   case PIPE_FORMAT_R16G16B16_FLOAT:
      return PIPE_FORMAT_R16_FLOAT;
   case PIPE_FORMAT_R32G32B32_FLOAT:
      return PIPE_FORMAT_R32_FLOAT;
   case PIPE_FORMAT_R32G32B32_UINT:
      return PIPE_FORMAT_R32_UINT;
   case PIPE_FORMAT_R32G32B32_SINT:
      return PIPE_FORMAT_R32_SINT;
   default:
      return PIPE_FORMAT_NONE;
   }
}

/* The format of one component if a view of p_format has to be held in it at any
 * offset, or PIPE_FORMAT_NONE: on a GPU without the three component texel
 * buffer formats, and with Kosmodrom, whose helper has none in its table and
 * gives up the context that names one.
 */
static enum pipe_format
kk_held_as_component_format(const struct kk_physical_device *pdev,
                            enum pipe_format p_format)
{
   const struct kk_va_format *format = kk_get_va_format(p_format);
   if (!format ||
       (!KK_REMOTE && pdev->info.gpu_apple_family >= format->gpu_family))
      return PIPE_FORMAT_NONE;

   return kk_texel_buffer_component_format(p_format);
}

VkFormatFeatureFlags2
kk_get_buffer_format_features(struct kk_physical_device *pdev,
                              VkFormat vk_format)
{
   VkFormatFeatureFlags2 features = 0;
   enum pipe_format p_format = vk_format_to_pipe_format(vk_format);

   if (p_format == PIPE_FORMAT_NONE)
      return 0;

   if (kk_format_is_r64_integer(vk_format) &&
       pdev->vk.supported_extensions.EXT_shader_image_atomic_int64)
      return VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
             VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;

   const struct kk_va_format *format = kk_get_va_format(p_format);
   /* Texel buffers: kk_physical_device.h's switch for the pvg bridge. */
   if (KK_PVG_TEXEL_BUFFERS && format &&
       pdev->info.gpu_apple_family >= format->gpu_family) {
      if (format->texel_buffer.read)
         features |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;

      if (format->texel_buffer.write) {
         features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT;
         features |= VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
         features |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
      }

      /* Only these formats allow atomics for texel buffers */
      if (vk_format == VK_FORMAT_R32_UINT || vk_format == VK_FORMAT_R32_SINT)
         features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
   }

   /* RGB32 for reading only, three R32 texels an element (GL's
    * ARB_texture_buffer_object_rgb32 and OES_texture_buffer ask for it).
    */
   if (KK_PVG_TEXEL_BUFFERS && util_format_get_blocksize(p_format) == 12 &&
       kk_held_as_component_format(pdev, p_format) != PIPE_FORMAT_NONE)
      features |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;

   if (kk_vbo_supports_format(p_format))
      features |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;

   return features;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateBufferView(VkDevice _device, const VkBufferViewCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkBufferView *pBufferView)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   struct kk_buffer_view *view =
      vk_buffer_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* R64 uses the buffer's real GPU address, including for atomic
    * operations shared with a storage buffer descriptor. */
   if (kk_format_is_r64_integer(view->vk.format) &&
       pdev->vk.supported_extensions.EXT_shader_image_atomic_int64) {
      view->mtl_texel_buffer_handle = NULL;
      view->texture_offset_B = view->vk.offset;
      view->texel_log2_B = 3;
      *pBufferView = kk_buffer_view_to_handle(view);
      return VK_SUCCESS;
   }
   if (!pdev->tiled && (view->vk.buffer->create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)) {
      vk_buffer_view_destroy(&dev->vk, pAllocator, &view->vk);
      return vk_error(dev, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }

   struct kk_buffer *buffer =
      container_of(view->vk.buffer, struct kk_buffer, vk);

   /* Metal takes a texel buffer at KK_MIN_TEXEL_BUFFER_ALIGNMENT only, Vulkan
    * programs may place one at any texel. The texture starts at the aligned
    * offset below, the shader adds the texels in between. */
   uint64_t mtl_offset_B = kk_buffer_mtl_offset(buffer, view->vk.offset);
   const uint32_t skip_B = mtl_offset_B % KK_MIN_TEXEL_BUFFER_ALIGNMENT;
   mtl_offset_B -= skip_B;

   enum pipe_format p_format = vk_format_to_pipe_format(view->vk.format);
   enum pipe_format component = kk_held_as_component_format(pdev, p_format);
   /* The aligned offset need not be a multiple of three components away. */
   if (skip_B)
      component = kk_texel_buffer_component_format(p_format);
   if (component != PIPE_FORMAT_NONE) {
      p_format = component;
      view->three_component = true;
   }
   assert(skip_B % util_format_get_blocksize(p_format) == 0);
   view->first_texel = skip_B / util_format_get_blocksize(p_format);
   /* D3D12 has no limit for the elements of a view, and the helper gives up a
    * context that asks for more than Metal takes, or for rows whose bytes 32
    * bits do not count. Whole elements are left out: the shader takes the size
    * from the width. */
   const uint32_t texel_B = util_format_get_blocksize(p_format);
   const uint32_t texels = view->three_component ? 3u : 1u;
   const uint32_t max_width_px =
      MIN2(KK_MAX_TEXEL_BUFFER_WIDTH, UINT32_MAX / texel_B);
   const uint64_t elements =
      MIN2(view->vk.elements, (max_width_px - view->first_texel) / texels);
   const uint32_t width_px = view->first_texel + (uint32_t)elements * texels;
   const struct kk_va_format *supported_format = kk_get_va_format(p_format);

   /* If we reached here, we support reading at least */
   enum mtl_texture_usage usage = MTL_TEXTURE_USAGE_SHADER_READ;
   if (supported_format->texel_buffer.write)
      usage |= MTL_TEXTURE_USAGE_SHADER_WRITE;

   /* Only these formats allow atomics for texel buffers */
   if (view->vk.format == VK_FORMAT_R32_UINT ||
       view->vk.format == VK_FORMAT_R32_SINT)
      usage |= MTL_TEXTURE_USAGE_SHADER_ATOMIC;

   struct kk_image_layout layout = {
      .width_px = width_px,
      .height_px = 1u,
      .depth_px = 1u,
      .layers = 1u,
      .type = MTL_TEXTURE_TYPE_TEXTURE_BUFFER,
      .sample_count_sa = 1u,
      .levels = 1u,
      .linear = true,
      .optimized_layout = false,
      .usage = usage,
      .format = {.pipe = p_format, .mtl = supported_format->mtl_pixel_format},
      .swizzle =
         {
            .red = supported_format->unswizzle.red,
            .green = supported_format->unswizzle.green,
            .blue = supported_format->unswizzle.blue,
            .alpha = supported_format->unswizzle.alpha,
         },
      .linear_stride_B = width_px * texel_B,
   };
   view->texture_offset_B = mtl_offset_B;
   view->texel_log2_B = util_logbase2(util_format_get_blocksize(p_format));
   view->mtl_texel_buffer_handle = mtl_new_texture_with_descriptor_linear(
      buffer->metal.handle, &layout, mtl_offset_B);
   if (!view->mtl_texel_buffer_handle) {
      vk_buffer_view_destroy(&dev->vk, pAllocator, &view->vk);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
#if !KK_PVG
   view->texel_buffer_gpu_id =
      mtl_texture_get_gpu_resource_id(view->mtl_texel_buffer_handle);
#endif

   *pBufferView = kk_buffer_view_to_handle(view);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyBufferView(VkDevice _device, VkBufferView bufferView,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   VK_FROM_HANDLE(kk_buffer_view, view, bufferView);

   if (!view)
      return;

   if (view->mtl_texel_buffer_handle)
      mtl_release(view->mtl_texel_buffer_handle);
   vk_buffer_view_destroy(&dev->vk, pAllocator, &view->vk);
}

void
kk_buffer_view_set_label(struct kk_buffer_view *bview, const char *label)
{
   if (bview->mtl_texel_buffer_handle)
      mtl_resource_set_label(bview->mtl_texel_buffer_handle, label);
}
