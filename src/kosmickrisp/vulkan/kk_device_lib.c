/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_device.h"
#if KK_METAL
#include "kk_mtl_archive.h"
#endif
#include "kk_physical_device.h"
#include "kk_shader.h"

#include "kosmickrisp/clc/kk_precompiled_shader.h"

#include "libkk_shaders.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "nir/nir.h"
#include "nir/nir_builder.h"

#include <stdlib.h>
#include <string.h>

/* One kernel's pipeline. Returns NULL where there is none: a kernel that
 * src/air could not take, or a library or pipeline that was not made. */
static mtl_compute_pipeline_state *
build_precompiled_shader(struct kk_device *dev, uint32_t i)
{
   UNUSED struct kk_physical_device *pdev = kk_device_physical(dev);
   const uint32_t *bin = libkk_AppleSilicon[i];
   const struct kk_precompiled_info *info = (void *)bin;

#if KK_AIR
   /* kk_clc --air wrote a Metal library: after the workgroup size, two
    * bytes of padding, its size as a u32, and its bytes. */
   uint32_t size;
   memcpy(&size, (const uint8_t *)bin + sizeof(*info) + 2, sizeof(size));
   if (size == 0)
      return NULL;
   mtl_library *library = mtl_new_library_with_data(
      dev->mtl_compiler_handle, (const uint8_t *)bin + sizeof(*info) + 6, size);
#else
   const char *msl = (const char *)bin + sizeof(*info);

#if KK_METAL
   mtl_library *library =
      dev->mtl_archive
         ? kk_mtl_archive_new_library(dev->mtl_archive, msl,
                                      pdev->info.msl_version,
                                      MTL_MATH_MODE_FAST,
                                      MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST)
         : mtl_new_library(dev->mtl_compiler_handle, msl,
                           pdev->info.msl_version, MTL_MATH_MODE_FAST,
                           MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
#else
   mtl_library *library = mtl_new_library(
      dev->mtl_compiler_handle, msl, pdev->info.msl_version,
      MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
#endif
#endif
   if (library == NULL)
      return NULL;

   /* TODO_KOSMICKRISP Do not hardcode the entrypoint */
   mtl_function_descriptor *function =
      mtl_new_library_function_descriptor(library, "main_entrypoint");
   uint32_t local_size_threads = info->workgroup_size[0] *
                                 info->workgroup_size[1] *
                                 info->workgroup_size[2];
#if KK_METAL
   mtl_compute_pipeline_state *pipeline =
      dev->mtl_archive
         ? kk_mtl_archive_new_compute_pipeline(dev->mtl_archive, function,
                                               local_size_threads)
         : mtl_new_compute_pipeline_state(dev->mtl_compiler_handle, function,
                                          local_size_threads);
#else
   mtl_compute_pipeline_state *pipeline = mtl_new_compute_pipeline_state(
      dev->mtl_compiler_handle, function, local_size_threads);
#endif
   mtl_release(function);
   mtl_release(library);
   return pipeline;
}

static void
finish_precompiled_shaders(struct kk_device *dev)
{
   for (uint32_t i = 0; i < LIBKK_NUM_PROGRAMS; ++i) {
      if (dev->precompiled_cache.shaders[i].pipeline)
         mtl_release(dev->precompiled_cache.shaders[i].pipeline);
      dev->precompiled_cache.shaders[i].pipeline = NULL;
   }
}

VkResult
kk_device_init_lib(struct kk_device *dev)
{
   struct kk_precompiled_cache *cache = &dev->precompiled_cache;

   simple_mtx_init(&cache->lock, mtx_plain);
   simple_mtx_init(&dev->xfb_kernels.lock, mtx_plain);
   simple_mtx_init(&dev->variant_lock, mtx_plain);
   for (uint32_t i = 0; i < LIBKK_NUM_PROGRAMS; ++i) {
      memcpy(&cache->shaders[i].info, libkk_AppleSilicon[i],
             sizeof(cache->shaders[i].info));
      cache->shaders[i].pipeline = NULL;
      cache->tried[i] = false;
   }

#if !KK_AIR
   const char *lazy_env = getenv("KK_LAZY_LIB");
   bool lazy = lazy_env ? (strcmp(lazy_env, "0") != 0) : (bool)KK_METAL;
   if (!lazy) {
      /* Metal makes them all when the device is made unless lazy init is used. */
      for (uint32_t i = 0; i < LIBKK_NUM_PROGRAMS; ++i) {
         cache->shaders[i].pipeline = build_precompiled_shader(dev, i);
         cache->tried[i] = true;
         if (!cache->shaders[i].pipeline) {
            finish_precompiled_shaders(dev);
            simple_mtx_destroy(&cache->lock);
            simple_mtx_destroy(&dev->xfb_kernels.lock);
            simple_mtx_destroy(&dev->variant_lock);
            return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
         }
      }
   }
#endif
   return VK_SUCCESS;
}

/*
 * A kernel's pipeline, made on its first use with the bridge pvg: each takes
 * three of the task's object numbers (the library's memory, the function and
 * the pipeline), and a device that never draws indirectly, queries or
 * tessellates should take none.
 */
mtl_compute_pipeline_state *
kk_device_lib_pipeline(struct kk_device *dev, enum libkk_program idx)
{
   struct kk_precompiled_cache *cache = &dev->precompiled_cache;

   simple_mtx_lock(&cache->lock);
   if (!cache->tried[idx]) {
      cache->shaders[idx].pipeline = build_precompiled_shader(dev, idx);
      cache->tried[idx] = true;
   }
   mtl_compute_pipeline_state *pipeline = cache->shaders[idx].pipeline;
   simple_mtx_unlock(&cache->lock);
   return pipeline;
}

void
kk_device_finish_lib(struct kk_device *dev)
{
   finish_precompiled_shaders(dev);
   simple_mtx_destroy(&dev->precompiled_cache.lock);

   for (uint32_t i = 0; i < KK_XFB_KERNEL_NUM; ++i) {
      if (dev->xfb_kernels.pipeline[i])
         mtl_release(dev->xfb_kernels.pipeline[i]);
      dev->xfb_kernels.pipeline[i] = NULL;
   }
   simple_mtx_destroy(&dev->xfb_kernels.lock);
   simple_mtx_destroy(&dev->variant_lock);
}
