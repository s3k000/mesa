/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_DEVICE_H
#define KK_DEVICE_H 1

#include "kk_private.h"

#include "kk_gpu_time.h"
#include "kk_query_table.h"
#include "kk_queue.h"
#include "kk_xfb.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kosmickrisp/clc/kk_precompiled_shader.h"
#include "libkk_shaders.h"

#include "util/list.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

#include "vk_device.h"
#include "vk_meta.h"
#include "vk_queue.h"

struct kk_bo;
struct kk_mtl_archive;
struct kk_physical_device;
struct vk_pipeline_cache;

struct kk_residency_set {
   simple_mtx_t mutex;
   mtl_residency_set *handle;
};

struct mtl_sampler_packed {
   enum mtl_sampler_address_mode mode_u;
   enum mtl_sampler_address_mode mode_v;
   enum mtl_sampler_address_mode mode_w;
   enum mtl_sampler_border_color border_color;

   enum mtl_sampler_min_mag_filter min_filter;
   enum mtl_sampler_min_mag_filter mag_filter;
   enum mtl_sampler_mip_filter mip_filter;
   enum mtl_sampler_reduction_mode reduction_mode;

   enum mtl_compare_function compare_func;
   float lod_bias;
   float min_lod;
   float max_lod;
   uint32_t max_anisotropy;
   bool normalized_coordinates;
};

struct kk_rc_sampler {
   struct mtl_sampler_packed key;

   mtl_sampler *handle;

   /* Reference count for this hardware sampler, protected by the heap mutex */
   uint16_t refcount;

   /* Index of this hardware sampler in the hardware sampler heap */
   uint16_t index;
};

struct kk_sampler_heap {
   simple_mtx_t lock;

   struct kk_query_table table;

   /* Map of mtl_sampler_packed to kk_rc_sampler */
   struct hash_table *ht;
};

struct kk_precompiled_cache {
   struct kk_precompiled_shader shaders[LIBKK_NUM_PROGRAMS];
   /* Whether a kernel's pipeline was made, or tried; under the lock. */
   bool tried[LIBKK_NUM_PROGRAMS];
   simple_mtx_t lock;
};

struct kk_device {
   struct vk_device vk;

   mtl_device *mtl_handle;
   mtl_compiler *mtl_compiler_handle;
#if KK_METAL
   struct kk_mtl_archive *mtl_archive;
#endif

   /* kk_gpu_time.h */
   struct {
      simple_mtx_t lock;
      struct kk_gpu_time_block *blocks, *free; /* all of them; those not in use */
      mtl_counter_heap *heaps[KK_GPU_TIME_HEAPS];
      struct kk_bo *bo;
   } gpu_time;

   /* Dispatch table exposed to the user. Required since we need to record all
    * commands due to Metal limitations */
   struct vk_device_dispatch_table exposed_dispatch_table;

   struct kk_sampler_heap samplers;
   struct kk_query_table occlusion_queries;

   /* Track all heaps the user allocated so we can set them all as resident when
    * recording as required by Metal. */
   struct kk_residency_set residency_set;

   /* Pages for buffers bound to memory without pages (kk_buffer.c). */
   struct {
      simple_mtx_t mutex;
      struct list_head chunks; /* struct kk_buffer_chunk */
   } buffer_pages;

   /* Cached 2 MiB pageless scratch BOs across all command pools (atomic). */
   uint32_t cached_gpu_bos;

   struct kk_precompiled_cache precompiled_cache;

   struct vk_meta_device meta;

   /* Geomtry heap */
   struct kk_bo *heap;
   util_once_flag heap_init_once;

   /* Shared across all queues and dispatches, including BDA-only shaders. */
   struct kk_bo *atomic_locks;

   /* Transform feedback's kernels, each made on its first use; under the
    * lock. */
   struct {
      simple_mtx_t lock;
      mtl_compute_pipeline_state *pipeline[KK_XFB_KERNEL_NUM];
      bool tried[KK_XFB_KERNEL_NUM];
   } xfb_kernels;

   simple_mtx_t variant_lock; /* additions to every kk_shader::variants */

#if KK_RAY_QUERY && KK_AIR
   /* Lazy-compiled 1-thread prep kernel for vkCmdTraceRaysIndirectKHR and
    * the IDs of RT pipeline stages, which come from their code, and pipeline
    * cookies, which count up. */
   struct {
      simple_mtx_t lock;
      mtl_compute_pipeline_state *indirect_prep;
      bool indirect_prep_tried;
      struct hash_table_u64 *shader_ids; /* given out, under lock */
      struct kk_bo *report;   /* kk_rt_dispatch_params::report_addr, or NULL */
      struct kk_rt_tables *tables; /* kk_rt_table.h, NULL without it */
      struct kk_rt_kernels *kernels; /* kk_rt_split.h, NULL without it */
      struct hash_table *shaders; /* struct kk_rt_known_shader, under lock */
      uint32_t next_pipeline_cookie;
   } rt;
#endif

#if KK_PVG && defined(_WIN32)
   void *d3d11_device;
   simple_mtx_t d3d11_lock;
#endif

   bool gpu_capture_active;

   /* Kosmodrom writes this once, with kk_device_fault_lock held. */
   VkDeviceFaultVendorInfoEXT fault;
};

VK_DEFINE_HANDLE_CASTS(kk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline struct kk_physical_device *
kk_device_physical(const struct kk_device *dev)
{
   return (struct kk_physical_device *)dev->vk.physical;
}

VkResult kk_device_init_meta(struct kk_device *dev);
#if KK_REMOTE
VkResult _kk_device_set_lost(struct kk_device *dev, const char *file, int line,
                             const char *fmt, ...) PRINTFLIKE(4, 5);
#define kk_device_set_lost(dev, ...) \
   _kk_device_set_lost(dev, __FILE__, __LINE__, __VA_ARGS__)
#else
#define kk_device_set_lost(dev, ...) vk_device_set_lost(&(dev)->vk, __VA_ARGS__)
#endif

void kk_device_finish_meta(struct kk_device *dev);
VkResult kk_device_init_lib(struct kk_device *dev);
mtl_compute_pipeline_state *kk_device_lib_pipeline(struct kk_device *dev,
                                                   enum libkk_program idx);
void kk_device_finish_lib(struct kk_device *dev);
#if KK_REMOTE
/* Kosmodrom's helper keeps a context's memory resident itself; all
 * mtl_residency_set_* calls are no-ops, so skip the mutex churn. */
static inline void
kk_device_add_heap_to_residency_set(struct kk_device *dev, mtl_heap *heap)
{
}
static inline void
kk_device_remove_heap_from_residency_set(struct kk_device *dev, mtl_heap *heap)
{
}
static inline void
kk_device_add_buffer_to_residency_set(struct kk_device *dev, mtl_buffer *buffer)
{
}
static inline void
kk_device_remove_buffer_from_residency_set(struct kk_device *dev,
                                          mtl_buffer *buffer)
{
}
static inline void
kk_device_make_resources_resident(struct kk_device *dev)
{
}
#else
void kk_device_add_heap_to_residency_set(struct kk_device *dev, mtl_heap *heap);
void kk_device_remove_heap_from_residency_set(struct kk_device *dev,
                                              mtl_heap *heap);
void kk_device_add_buffer_to_residency_set(struct kk_device *dev,
                                           mtl_buffer *buffer);
void kk_device_remove_buffer_from_residency_set(struct kk_device *dev,
                                                mtl_buffer *buffer);
void kk_device_make_resources_resident(struct kk_device *dev);
#endif

enum mtl_stages kk_enabled_stages(struct kk_device *dev);

/* Required to create a sampler */
mtl_sampler *kk_sampler_create(struct kk_device *dev,
                               const struct mtl_sampler_packed *packed);
VkResult kk_sampler_heap_add(struct kk_device *dev,
                             struct mtl_sampler_packed desc,
                             struct kk_rc_sampler **out);
void kk_sampler_heap_remove(struct kk_device *dev, struct kk_rc_sampler *rc);

#endif // KK_DEVICE_H
