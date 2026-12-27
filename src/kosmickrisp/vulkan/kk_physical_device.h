/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_PHYSICAL_DEVICE_H
#define KK_PHYSICAL_DEVICE_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "util/simple_mtx.h"
#include "vk_physical_device.h"
#include "vk_sync.h"
#include "vk_sync_binary.h"

#include "wsi_common.h"

#include <sys/types.h>

struct kk_instance;
struct kk_physical_device;

struct kk_queue_family {
   VkQueueFlags queue_flags;
   uint32_t queue_count;
};

struct kk_memory_heap {
   uint64_t size;
   VkMemoryHeapFlags flags;
   uint64_t (*budget)(struct kk_physical_device *pdev);
   uint64_t (*used)(struct kk_physical_device *pdev);
};

struct kk_device_info {
   uint32_t max_workgroup_count[3];
   uint32_t max_workgroup_invocations;
   uint32_t max_compute_shared_memory_size;
   uint32_t gpu_apple_family;
   enum mtl_language_version msl_version;
   uint64_t max_buffer_size;
   uint32_t max_sampler_count;
   uint32_t rendering_tile_width;
   uint32_t rendering_tile_height;
   VkSampleCountFlags supported_sample_counts;
   bool supports_bc_texture_compression;
   bool supports_32_bit_float_filtering;
   /* The bridge carries a depth bounds test: always on the Mac, on the
    * bridges of the Linux guest when the helper takes the command. */
   bool bridge_depth_bounds;
   /* ETC2 and EAC, ASTC (LDR and HDR): Metal's on the Mac, a Kosmodrom
    * helper's when it says so, never the pvg bridge's. */
   bool supports_etc2_texture_compression;
   bool supports_astc_texture_compression;
};

struct kk_env_settings {
   bool experimental_enabled;
   bool gpu_capture_enabled;
   bool gpu_capture_immediately;
   const char *gpu_capture_dir;
   uint64_t disabled_workarounds;
};

struct kk_physical_device {
   struct vk_physical_device vk;
   mtl_device *mtl_dev_handle;
#if KK_REMOTE
   /* Protects the handle and its reference during context replacement. */
   simple_mtx_t mtl_lock;
#endif
   struct kk_device_info info;
   struct kk_env_settings settings;

   struct wsi_device wsi_device;
   /* The card node of the device the display is on, for VK_KHR_display, or
    * -1. Only the bridge for the Linux guest opens one. */
   int master_fd;

   uint8_t device_uuid[VK_UUID_SIZE];

   // TODO: add mapable VRAM heap if possible
   struct kk_memory_heap mem_heaps[3];
   VkMemoryType mem_types[3];
   uint8_t mem_heap_count;
   uint8_t mem_type_count;

   /* The memory types without pages, for textures alone, as a mask: none
    * unless the bridge has heaps without pages (kk_physical_device.c,
    * kk_get_texture_heap_size). */
   uint32_t pageless_types;
   uint32_t sparse_types; /* device-local placement heap */
   bool write_masks;      /* the bridge's pipelines have them */
   bool tiled;            /* sparse resources of kk_tiled.h, from pageless_types */
   /* A buffer may take those types too, and then has pages of its own
    * (kk_buffer.c): so unless KK_PVG_TEXTURE_HEAP_BUFFERS=0. */
   bool pageless_buffers;
   uint64_t texture_heap_B;

   /* The Linux guest's heap (kk_physical_device.c, kk_guest_heap): its size,
    * whether the size and the budget follow the guest's memory (which
    * KK_PVG_HEAP_MB takes back). */
   uint64_t guest_heap_B;
   bool guest_heap_by_rule;

   // Emulated binary sync type
   struct vk_sync_binary_type sync_binary_type;
   const struct vk_sync_type *sync_types[4];

   struct kk_queue_family queue_families[3];
   uint8_t queue_family_count;
};

static inline mtl_device *
kk_lock_mtl_device(struct kk_physical_device *pdev)
{
#if KK_REMOTE
   simple_mtx_lock(&pdev->mtl_lock);
#endif
   return pdev->mtl_dev_handle;
}

static inline void
kk_unlock_mtl_device(struct kk_physical_device *pdev)
{
#if KK_REMOTE
   simple_mtx_unlock(&pdev->mtl_lock);
#endif
}

static inline uint32_t
kk_min_cbuf_alignment()
{
   /* Size of vec4 */
   return 16;
}

VK_DEFINE_HANDLE_CASTS(kk_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

static inline struct kk_instance *
kk_physical_device_instance(struct kk_physical_device *pdev)
{
   return (struct kk_instance *)pdev->vk.instance;
}

VkResult kk_enumerate_physical_devices(struct vk_instance *_instance);
void kk_physical_device_destroy(struct vk_physical_device *vk_device);

/* What the pvg bridge writes on the wire, and so what the driver offers on
 * it: one switch for each thing the bridge leaves out, all in this place. A
 * track that writes one turns its switch to 1 here. Off, the feature, the
 * extension or the formats are not offered, where kk_physical_device.c and
 * kk_buffer_view.c read these. Host image copy, compressed and multi-plane
 * formats are off on pvg by track Z's change, and depth bias, depth clamp
 * and several viewports are written by track X's. */
#if KK_PVG
/* Texel buffers: a texture over a buffer, operation 9 (kernel driver
 * 67b69a0 and later), and Metal's texture_buffer in src/air. */
#define KK_PVG_TEXEL_BUFFERS 1
/* More than one viewport and scissor: render 131 and 118, track X's. */
#define KK_PVG_VIEWPORTS 1
/* A sampler's bias on the level of detail and its reduction mode: the pvg
 * wire has neither, Kosmodrom's CREATE_SAMPLER carries both (protocol 1.0,
 * bridge/remote/kosm_records.h). */
#define KK_PVG_SAMPLER_LOD_BIAS KK_REMOTE
#define KK_PVG_SAMPLER_REDUCTION KK_REMOTE
/* Depth bounds: no command of the pvg wire; Kosmodrom's S_DEPTH_BOUNDS
 * (1.3), offered only when the helper takes it (info.bridge_depth_bounds). */
#define KK_PVG_DEPTH_BOUNDS KK_REMOTE
/* Reads of attachments in a shader (VK_KHR_dynamic_rendering_local_read):
 * Kosmodrom compiles a colour attachment read as Metal's [[color(n)]] (src/air
 * load_output) and other reads as 2D array texture reads; on pvg they were
 * never shown to compile and draw. Zink's framebuffer fetch rides on it. */
#define KK_PVG_LOCAL_READ KK_REMOTE
#else
#define KK_PVG_TEXEL_BUFFERS 1
#define KK_PVG_VIEWPORTS 1
#define KK_PVG_SAMPLER_LOD_BIAS 1
#define KK_PVG_SAMPLER_REDUCTION 1
#define KK_PVG_DEPTH_BOUNDS 1
#define KK_PVG_LOCAL_READ 1
#endif

static inline bool
kk_gpu_supports_depth_bounds(const struct kk_device_info *info)
{
   return info->gpu_apple_family >= 10 && info->bridge_depth_bounds;
}

#if defined(VK_USE_PLATFORM_WAYLAND_KHR) ||                                    \
   defined(VK_USE_PLATFORM_XCB_KHR) || defined(VK_USE_PLATFORM_XLIB_KHR) ||    \
   defined(VK_USE_PLATFORM_DISPLAY_KHR) || defined(VK_USE_PLATFORM_METAL_EXT) || \
   defined(VK_USE_PLATFORM_WIN32_KHR)
#define KK_USE_WSI_PLATFORM
#endif

#endif // KK_PHYSICAL_DEVICE_H
