/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_DESCRIPTOR_TYPES
#define KK_DESCRIPTOR_TYPES 1

#include "kk_private.h"

/* TODO_KOSMICKRISP Reduce size to 32 bytes by moving border to a heap. */
struct kk_sampled_image_descriptor {
   uint64_t image_gpu_resource_id;
   uint16_t sampler_index;

   /* Negative if there is no border color, else the clamp=0 sampler index used
    * for custom border color emulation.
    */
   int16_t clamp_0_sampler_index_or_negative;

   uint16_t sampler_lod_bias_fp16;
   uint16_t sampler_lod_min_fp16;
   uint16_t sampler_lod_max_fp16;

   uint16_t image_min_lod_fp16;
   uint16_t image_min_lod_uint16;

   /* Of a view that Metal gives wrong residency codes for (kk_image_view.c):
    * its first level, and above in 8 bits its last, both in the image. Else 0. */
   uint16_t residency_levels;
   uint32_t border[4];
   /* Zero for unsupported views and samplers. These can be bound separately. */
   uint32_t bilinear_size[2];
   uint32_t bilinear_sampler;
   uint32_t pad_to_64_bits;
   uint64_t residency_gpu_resource_id; /* the same view with every level */
};

static_assert(sizeof(struct kk_sampled_image_descriptor) == 64,
              "kk_sampled_image_descriptor has no holes");

/* Only the residency profile appends this to the 16-byte descriptor.
 * The view address may start partway through a placement page. */
struct kk_sparse_descriptor {
   uint64_t page_map;
   uint64_t resource_base;
};

struct kk_storage_image_descriptor {
   uint64_t image_gpu_resource_id;
#if KK_SHADER_2D_VIEW_OF_3D
   /* Zero for ordinary images, z + 1 for a 2D slice of a 3D mip.
    * For sparse R64 images this is the number of slices in the view. */
   uint32_t slice_plus_one;
   /* Nonzero for a sparse R64 VA in place of a texture ID. */
   uint32_t sparse_extent;
#endif
#if KK_REMOTE
   /* As in the sampled image's: the view's level, or 0, and the texture. */
   uint64_t residency_gpu_resource_id;
   uint32_t residency_level;
   uint32_t pad_to_32[KK_SHADER_2D_VIEW_OF_3D ? 1 : 3];
#if KK_SPARSE_R64
   struct kk_sparse_descriptor sparse;
   uint64_t pad_to_64[2];
#endif
#endif
};

static_assert(sizeof(struct kk_storage_image_descriptor) ==
                 (KK_SPARSE_R64 ? 64 : KK_REMOTE ? 32 : KK_SHADER_2D_VIEW_OF_3D ? 16 : 8),
              "kk_storage_image_descriptor has no holes");

#define KK_TEXEL_BUFFER_THREE_COMPONENT 0x1u
#define KK_TEXEL_BUFFER_FIRST_SHIFT     8u

/* Uniform and storage texel buffers. The texture comes first, as in the
 * image descriptors.
 */
struct kk_texel_buffer_descriptor {
   union {
      uint64_t image_gpu_resource_id;
      uint64_t r64_address;
   };

   /* KK_TEXEL_BUFFER_THREE_COMPONENT for a three component view held in the
    * format of one component, three texels an element: RGB32 on a GPU without
    * the 96-bit texel buffer formats (before Apple 11), and any such format at
    * an offset Metal does not take. From KK_TEXEL_BUFFER_FIRST_SHIFT up, the
    * texels of the texture that lie before the view, whose offset Metal needs
    * more aligned than Vulkan's users have it. See kk_nir_lower_descriptors.c.
    */
   uint32_t layout;
   uint32_t r64_elements;
#if KK_REMOTE
   /* Of a sparse buffer: the texture whose tiles are mapped as the buffer's
    * are (kk_tiled.h), else 0, and where in the buffer this texture starts:
    * the tile, the byte in it, and from bit 16 the texel's size, log2. */
   uint64_t residency_gpu_resource_id;
   uint32_t residency_tile;
   uint32_t residency_at;
#if KK_SPARSE_R64
   struct kk_sparse_descriptor sparse;
   uint64_t pad_to_64[2];
#endif
#endif
};

static_assert(sizeof(struct kk_texel_buffer_descriptor) == (KK_SPARSE_R64 ? 64 : KK_REMOTE ? 32 : 16),
              "kk_texel_buffer_descriptor has no holes");

/* This has to match nir_address_format_64bit_bounded_global */
struct kk_buffer_address {
   uint64_t base_addr;
   uint32_t size;
   uint32_t zero; /* Must be zero! */
};

static_assert(sizeof(struct kk_buffer_address) == 16,
              "kk_buffer_address has no holes");

#endif /* KK_DESCRIPTOR_TYPES */
