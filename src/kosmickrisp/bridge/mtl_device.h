/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef MTL_DEVICE_H
#define MTL_DEVICE_H 1

#include "mtl_format.h"
#include "mtl_types.h"

#include <stdbool.h>
#include <stdint.h>

/* TODO_KOSMICKRISP Remove */
struct kk_image_layout;

/* Kosmodrom sets errno on failure (ENODEV while the helper is restarting). */
mtl_device *mtl_device_create(void);
/* Override the MTLDevice returned by mtl_device_create() on native macOS
 * (retains dev; NULL clears the override). */
void mtl_device_set_override(mtl_device *dev);
/* Whether the device can never work again (Kosmodrom: its context was lost,
 * or the Mac's helper that served it died); a new mtl_device_create may. */
bool mtl_device_is_lost(mtl_device *dev);

/* Device operations */
void mtl_start_gpu_capture(mtl_device *mtl_dev_handle, const char *directory);
void mtl_stop_gpu_capture(void);

/* Device feature query */
void mtl_device_get_name(mtl_device *dev, char buffer[256]);
void mtl_device_get_architecture_name(mtl_device *dev, char buffer[256]);
/* Returns 0 if no Apple family is supported */
uint32_t mtl_device_get_gpu_apple_family(mtl_device *dev);
uint64_t mtl_device_get_registry_id(mtl_device *dev);
bool mtl_device_supports_sample_count(mtl_device *dev, uint32_t sample_count);
struct mtl_size mtl_device_max_threads_per_threadgroup(mtl_device *dev);
uint32_t mtl_device_max_threadgroup_memory_length(mtl_device *dev);
uint64_t mtl_device_max_buffer_length(mtl_device *dev);
uint64_t mtl_device_recommended_max_working_set_size(mtl_device *dev);
uint64_t mtl_device_sysmem_heap_size(mtl_device *dev);
uint64_t mtl_device_hostmem_bytes(mtl_device *dev);
uint64_t mtl_device_current_allocated_size(mtl_device *dev);
uint32_t mtl_device_max_argument_buffer_sampler_count(mtl_device *dev);
bool mtl_device_supports_bc_texture_compression(mtl_device *dev);
bool mtl_device_supports_32_bit_float_filtering(mtl_device *dev);
/* The adapter's LUID on Windows; false elsewhere. */
bool mtl_device_get_luid(mtl_device *dev, uint8_t luid[8]);

/* Fault metadata from the Kosmodrom context and device pages. */
struct mtl_device_fault {
   uint32_t context;
   uint32_t state;
   uint32_t helper_state;
   uint32_t error;
   uint64_t error_pos;
   uint32_t error_op;
   uint32_t error_detail;
};
bool mtl_device_get_fault(mtl_device *dev, struct mtl_device_fault *fault);

/* Live surface tokens created by the calling process on Windows; -ENOSYS elsewhere. */
int mtl_device_query_my_surfaces(mtl_device *dev, void *entries,
                                 uint32_t max_entries, uint32_t *total_out);
#ifdef _WIN32
/* Cross-process Local\RuxnSurfSync2 swapchain hooks for Windows Vulkan WSI. */
void mtl_device_win_surfsync_acquire(mtl_device *dev, uint64_t surface_token);
void mtl_device_win_surfsync_present(mtl_device *dev, uint64_t surface_token);
#endif
/* The render node the bridge of the Linux guest draws through, which the
 * device keeps; -1 where there is none. Only that bridge has it. */
int mtl_device_get_drm_fd(mtl_device *dev);
/* A sync_file of the last submit, which the caller owns, or -1 when none
 * was queued. Only the bridge of the Linux guest. */
int mtl_device_get_last_fence(mtl_device *dev);
/* The next submit waits in the kernel for the sync_file fd, which stays the
 * caller's; false where the kernel driver cannot, and the caller waits.
 * Only the bridge of the Linux guest. */
bool mtl_device_add_fence_in(mtl_device *dev, int fd);
/* Whether mtl_new_heap_pageless makes heaps, and the bytes of those there
 * are. Only the bridges of the Linux guest: Kosmodrom's has them, PVG's not. */
bool mtl_device_has_pageless_heaps(mtl_device *dev);
/* Whether a surface (mtl_new_heap_surface, mtl_new_heap_from_dma_buf) takes a
 * texture of RGBA8 as well as BGRA8, its bytes then in the order R, G, B, A.
 * Only the bridges of the Linux guest: Kosmodrom's when its helper says so,
 * PVG's not. */
bool mtl_device_surface_takes_rgba8(mtl_device *dev);

/* Whether mtl_new_heap_from_dma_buf_memory is there. Only the bridge of the
 * Linux guest over Kosmodrom, with a kernel driver that has it. */
bool mtl_device_takes_dma_buf_memory(mtl_device *dev);
uint64_t mtl_device_pageless_allocated_size(mtl_device *dev);
/* The bytes of this process's heaps that have pages (mtl_new_heap,
 * mtl_new_heap_alone). Only Kosmodrom's bridge, where
 * mtl_device_current_allocated_size is the Mac's figure for every process
 * together and so says nothing of one. */
uint64_t mtl_device_paged_allocated_size(mtl_device *dev);
/* Whether mtl_set_depth_test_bounds reaches the GPU. Only Kosmodrom's bridge:
 * when its helper takes S_DEPTH_BOUNDS (protocol 1.3). */
bool mtl_device_takes_depth_bounds(mtl_device *dev);
/* Whether textures of ETC2 and EAC, and of ASTC (LDR and HDR) formats can be
 * made. Only Kosmodrom's bridge: when its helper says so (KOSM_FEATURE_ETC2,
 * KOSM_FEATURE_ASTC). */
bool mtl_device_supports_etc2_texture_compression(mtl_device *dev);
bool mtl_device_supports_astc_texture_compression(mtl_device *dev);
/* Whether a linear texture (over a buffer) of the format can be made. Only
 * Kosmodrom's bridge: where its helper gives a linear alignment for the
 * format (caps.linear_align_log2). */
bool mtl_device_takes_linear_texture(mtl_device *dev,
                                     enum mtl_pixel_format format);

/* Timestamp query */
uint64_t mtl_device_get_gpu_timestamp(mtl_device *dev);
/* Frequency of the GPU timestamp counter in ticks per second. */
bool kosm_device_supports_mesh(mtl_device *dev);
bool kosm_device_supports_write_masks(mtl_device *dev);
bool kosm_device_supports_mesh_range(mtl_device *dev);
bool kosm_device_supports_multi_draw(mtl_device *dev);
uint64_t mtl_device_timestamp_frequency(mtl_device *dev);
/* Counter heap holding `count` GPU timestamp entries. Retained; release with
 * mtl_release. */
mtl_counter_heap *mtl_new_timestamp_counter_heap(mtl_device *dev,
                                                 uint32_t count);

/* Resource queries */
void mtl_heap_buffer_size_and_align_with_length(mtl_device *device,
                                                uint64_t *size_B,
                                                uint64_t *align_B);
uint64_t mtl_minimum_linear_texture_alignment_for_pixel_format(
   mtl_device *device, enum mtl_pixel_format format);
void mtl_heap_texture_size_and_align_with_descriptor(
   mtl_device *device, struct kk_image_layout *layout, uint64_t *size_B,
   uint64_t *align_B);

uint32_t mtl_sparse_tile_size_in_bytes(mtl_device *device);
struct mtl_size mtl_sparse_tile_size(mtl_device *device,
                                     struct kk_image_layout *layout);
struct mtl_size mtl_sparse_tile_count(mtl_device *device,
                                      struct kk_image_layout *layout,
                                      struct mtl_size tile_size);

/* Resource creation */
mtl_buffer *mtl_new_buffer_with_bytes_no_copy(mtl_device *device, void *ptr,
                                              uint64_t size_B);
mtl_buffer *mtl_new_buffer_with_bytes_no_copy_dealloc(
   mtl_device *device, void *ptr, uint64_t size_B,
   void (*dealloc)(void *user), void *user);
mtl_command_allocator *mtl_new_command_allocator(mtl_device *device);
mtl_command_buffer *mtl_new_command_buffer(mtl_device *device);
bool mtl_device_has_private_buffers(mtl_device *device);

#endif /* MTL_DEVICE_H */
