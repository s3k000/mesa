/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_PRIVATE_H
#define KK_PRIVATE_H 1

#include "kosmickrisp/bridge/mtl_types.h"

#include "util/detect_os.h"
#include "vk_log.h"
#include "vk_util.h"

#include <assert.h>

#if KK_REMOTE && DETECT_OS_LINUX && KK_AIR
#define KK_SPARSE_R64 1
#else
#define KK_SPARSE_R64 0
#endif
#define KK_R64_TILE_WIDTH 64u
#define KK_R64_TILE_HEIGHT 32u
#define KK_R64_TILED BITFIELD_BIT(31)

#if KK_REMOTE && DETECT_OS_LINUX
#define KK_SHADER_2D_VIEW_OF_3D 1
#else
#define KK_SHADER_2D_VIEW_OF_3D 0
#endif

#define KK_MAX_SETS                      32
#define KK_MAX_PUSH_SIZE                 256
#define KK_MAX_DYNAMIC_BUFFERS           64
#define KK_MAX_RTS                       8
#define KK_MAX_SAMPLES                   8
#define KK_MIN_SSBO_ALIGNMENT            16
#define KK_MIN_TEXEL_BUFFER_ALIGNMENT    16
#define KK_MIN_UBO_ALIGNMENT             64
#define KK_MAX_VIEWPORTS                 16
#define KK_MAX_XFB_BUFFERS               4
#define KK_MAX_DESCRIPTOR_SIZE           64
#define KK_MAX_PUSH_DESCRIPTORS          32
#define KK_MAX_DESCRIPTOR_SET_SIZE       (1u << 30)
#define KK_MAX_INLINE_UNIFORM_BLOCK_SIZE (1u << 16)
#define KK_MAX_DESCRIPTORS               (1 << 20)
#define KK_PUSH_DESCRIPTOR_SET_SIZE                                            \
   (KK_MAX_PUSH_DESCRIPTORS * KK_MAX_DESCRIPTOR_SIZE)
#define KK_SSBO_BOUNDS_CHECK_ALIGNMENT 4
#define KK_MAX_MULTIVIEW_VIEW_COUNT    32
#define KK_TEXTURE_BUFFER_WIDTH        (1u << 14)
#define KK_MAX_TEXEL_BUFFER_WIDTH      (1u << 28)
#define KK_MAX_OCCLUSION_QUERIES       (262144)
/* The device's table of occlusion queries is pages of this many results.
 * With the guest's bridges the host writes a pass's visibility results only
 * below 256 KiB from the start of the heap the pass names, Metal's bound on
 * a visibility offset: there a page is 32768 results and a heap of its own,
 * and a pass is cut where its queries go on in another page. Elsewhere the
 * table is one page, as it was. */
#if KK_PVG
#define KK_OCCLUSION_PAGE_QUERIES      (32768)
#else
#define KK_OCCLUSION_PAGE_QUERIES      KK_MAX_OCCLUSION_QUERIES
#endif
#define KK_MAX_OCCLUSION_PAGES                                                 \
   (KK_MAX_OCCLUSION_QUERIES / KK_OCCLUSION_PAGE_QUERIES)
#define KK_MIN_SAMPLE_LOCATION         (0.0f)
#define KK_MAX_SAMPLE_LOCATION         (0.9375f)

/* Max size of a bound cbuf */
#define KK_MAX_CBUF_SIZE (1u << 16)

/* Metal related macros */
#define KK_MTL_RESOURCE_OPTIONS                                                \
   MTL_RESOURCE_STORAGE_MODE_SHARED |                                          \
      MTL_RESOURCE_CPU_CACHE_MODE_DEFAULT_CACHE |                              \
      MTL_RESOURCE_TRACKING_MODE_UNTRACKED

struct kk_addr_range {
   uint64_t addr;
   uint64_t range;
};

#endif
