/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_device.h"

#if KK_RAY_QUERY
#include "kk_acceleration.h"
#endif
#if KK_RAY_QUERY && KK_AIR
#include "kk_rt_pipeline.h"
#endif
#if KK_AIR
#include "kk_air.h"
#endif
#if KK_METAL
#include "kk_mtl_archive.h"
#endif
#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_buffer_view.h"
#include "kk_cmd_buffer.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_image_view.h"
#include "kk_instance.h"
#include "kk_physical_device.h"
#include "kk_shader.h"
#include "kk_wsi.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_device.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_tiles_guest.h"
#endif
#include "kosmickrisp/bridge/ns_process_info.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_protocol.h"
#endif
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "kk_dispatch_cmd.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"

#if KK_REMOTE
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#endif

#include "vulkan/wsi/wsi_common.h"
#include "vk_pipeline_cache.h"

#include "util/os_time.h"
#include "util/u_debug.h"

#include <errno.h>
#include <time.h>

struct kk_mtl_compiler {
   mtl_compiler *handle;
   uint32_t refcount;
};

static struct hash_table compilers_ht;
static simple_mtx_t compilers_ht_lock;
static once_flag compilers_ht_once = ONCE_FLAG_INIT;

static void
kk_init_compiler_table()
{
   _mesa_pointer_hash_table_init(&compilers_ht, NULL);
   simple_mtx_init(&compilers_ht_lock, mtx_plain);
}

static mtl_compiler *
kk_acquire_compiler(struct kk_device *dev)
{
   /* KK_WORKAROUND_11 */
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (pdev->settings.disabled_workarounds & BITFIELD64_BIT(11)) {
      return mtl_new_compiler(dev->mtl_handle);
   }

   call_once(&compilers_ht_once, kk_init_compiler_table);
   simple_mtx_lock(&compilers_ht_lock);

   struct hash_entry *ent =
      _mesa_hash_table_search(&compilers_ht, dev->mtl_handle);

   struct kk_mtl_compiler *compiler;
   if (ent == NULL) {
      compiler = ralloc(NULL, struct kk_mtl_compiler);
      if (compiler == NULL) {
         simple_mtx_unlock(&compilers_ht_lock);
         return NULL;
      }

      compiler->handle = mtl_new_compiler(dev->mtl_handle);
      if (compiler->handle == NULL) {
         ralloc_free(compiler);
         simple_mtx_unlock(&compilers_ht_lock);
         return NULL;
      }

      compiler->refcount = 1;
      _mesa_hash_table_insert(&compilers_ht, dev->mtl_handle, compiler);
   } else {
      compiler = ent->data;
      compiler->refcount++;
   }

   simple_mtx_unlock(&compilers_ht_lock);
   return compiler->handle;
}

static void
kk_release_compiler(struct kk_device *dev)
{
   /* KK_WORKAROUND_11 */
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (pdev->settings.disabled_workarounds & BITFIELD64_BIT(11)) {
      mtl_release(dev->mtl_compiler_handle);
      return;
   }

   simple_mtx_lock(&compilers_ht_lock);

   struct hash_entry *ent =
      _mesa_hash_table_search(&compilers_ht, dev->mtl_handle);
   if (ent != NULL) {
      struct kk_mtl_compiler *compiler = ent->data;
      --compiler->refcount;

      if (compiler->refcount == 0) {
         _mesa_hash_table_remove(&compilers_ht, ent);
         mtl_release(compiler->handle);
         ralloc_free(compiler);
      }
   }

   simple_mtx_unlock(&compilers_ht_lock);
}

/* The bridge's device a new VkDevice works on. With Kosmodrom it is a
 * context of the guest kernel's, and one that was lost (the Mac's helper
 * died and another took its place, or Metal lost the context) never works
 * again: the physical device takes a new context for this and every later
 * VkDevice, so a program that makes a new device after VK_ERROR_DEVICE_LOST
 * gets one that works. Devices made before keep the old context until they
 * are destroyed (each holds a reference). */
static VkResult
kk_take_mtl_device(struct kk_physical_device *pdev, mtl_device **out)
{
#if KK_REMOTE
   /* Allow a restarting helper six attempts, 100 ms apart. Other callers
    * can take a recovered context while this one sleeps. */
   for (unsigned attempt = 0; attempt < 6; attempt++) {
      if (attempt)
         os_time_sleep(100000);

      mtl_device *old = kk_lock_mtl_device(pdev);
      if (!mtl_device_is_lost(old)) {
         *out = mtl_retain(old);
         kk_unlock_mtl_device(pdev);
         return VK_SUCCESS;
      }

      mtl_device *fresh = mtl_device_create();
      int err = fresh ? ENODEV : errno;
      if (fresh && !mtl_device_is_lost(fresh)) {
         pdev->mtl_dev_handle = fresh;
         *out = mtl_retain(fresh);
         kk_unlock_mtl_device(pdev);
         mtl_release(old);
         mesa_logw("kk: the device's context was lost; a new one for the "
                   "devices made from now on");
         return VK_SUCCESS;
      }
      kk_unlock_mtl_device(pdev);
      mtl_release(fresh);
      switch (err) {
      case ENODEV:
         break;
      case ENOMEM:
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      case EMFILE: /* The kernel has no free context slot. */
         return VK_ERROR_TOO_MANY_OBJECTS;
      default:
         return VK_ERROR_INITIALIZATION_FAILED;
      }
   }
   return VK_ERROR_DEVICE_LOST;
#else
   *out = pdev->mtl_dev_handle;
   return VK_SUCCESS;
#endif
}

static void
kk_put_mtl_device(struct kk_device *dev)
{
#if KK_REMOTE
   mtl_release(dev->mtl_handle);
#endif
}

DERIVE_HASH_TABLE(mtl_sampler_packed);

static VkResult
kk_init_sampler_heap(struct kk_device *dev, struct kk_sampler_heap *h)
{
   h->ht = mtl_sampler_packed_table_create(NULL);
   if (!h->ht)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   /* We optimistically size the table to fit the maximum number of samplers we
    * advertise. If this exceeds the hardware sampler limit, it is handled by
    * additional checks in `kk_sampler_heap_add_locked` */
   VkResult result =
      kk_query_table_init(dev, &h->table, MSL_MAX_SAMPLERS, 1, false);

   if (result != VK_SUCCESS) {
      ralloc_free(h->ht);
      return result;
   }

   simple_mtx_init(&h->lock, mtx_plain);
   return VK_SUCCESS;
}

static void
kk_destroy_sampler_heap(struct kk_device *dev, struct kk_sampler_heap *h)
{
   struct hash_entry *entry = _mesa_hash_table_next_entry(h->ht, NULL);
   while (entry) {
      struct kk_rc_sampler *sampler = (struct kk_rc_sampler *)entry->data;
      mtl_release(sampler->handle);
      entry = _mesa_hash_table_next_entry(h->ht, entry);
   }
   kk_query_table_finish(dev, &h->table);
   ralloc_free(h->ht);
   simple_mtx_destroy(&h->lock);
}

static VkResult
kk_sampler_heap_add_locked(struct kk_device *dev, struct kk_sampler_heap *h,
                           struct mtl_sampler_packed desc,
                           struct kk_rc_sampler **out)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct hash_entry *ent = _mesa_hash_table_search(h->ht, &desc);
   if (ent != NULL) {
      *out = ent->data;

      assert((*out)->refcount != 0);
      (*out)->refcount++;

      return VK_SUCCESS;
   }

   /* Constrain to device max sampler count */
   if (h->ht->entries >= pdev->info.max_sampler_count)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   struct kk_rc_sampler *rc = ralloc(h->ht, struct kk_rc_sampler);
   if (!rc)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   mtl_sampler *handle = kk_sampler_create(dev, &desc);
   if (!handle) {
      /* The PVG bridge makes none when the task has no object number left
       * or the sampler could not be placed. */
      ralloc_free(rc);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   uint64_t gpu_id = mtl_sampler_get_gpu_resource_id(handle);

   uint32_t index;
   VkResult result = kk_query_table_add(dev, &h->table, gpu_id, &index);
   if (result != VK_SUCCESS) {
      mtl_release(handle);
      ralloc_free(rc);
      return result;
   }

   *rc = (struct kk_rc_sampler){
      .key = desc,
      .handle = handle,
      .refcount = 1,
      .index = index,
   };

   _mesa_hash_table_insert(h->ht, &rc->key, rc);
   *out = rc;

   return VK_SUCCESS;
}

VkResult
kk_sampler_heap_add(struct kk_device *dev, struct mtl_sampler_packed desc,
                    struct kk_rc_sampler **out)
{
   struct kk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   VkResult result = kk_sampler_heap_add_locked(dev, h, desc, out);
   simple_mtx_unlock(&h->lock);

   return result;
}

static void
kk_sampler_heap_remove_locked(struct kk_device *dev, struct kk_sampler_heap *h,
                              struct kk_rc_sampler *rc)
{
   assert(rc->refcount != 0);
   rc->refcount--;

   if (rc->refcount == 0) {
      mtl_release(rc->handle);
      kk_query_table_remove(dev, &h->table, rc->index);
      _mesa_hash_table_remove_key(h->ht, &rc->key);
      ralloc_free(rc);
   }
}

void
kk_sampler_heap_remove(struct kk_device *dev, struct kk_rc_sampler *rc)
{
   struct kk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   kk_sampler_heap_remove_locked(dev, h, rc);
   simple_mtx_unlock(&h->lock);
}

static VkResult
kk_get_timestamp(struct vk_device *device, uint64_t *timestamp)
{
   struct kk_device *dev = container_of(device, struct kk_device, vk);

   uint64_t gpu_ns = mtl_device_get_gpu_timestamp(dev->mtl_handle);
   uint64_t frequency = mtl_device_timestamp_frequency(dev->mtl_handle);

#ifdef __SIZEOF_INT128__
   *timestamp =
      (uint64_t)(((unsigned __int128)gpu_ns * frequency) / 1000000000ull);
#else
   *timestamp = (gpu_ns / 1000000000ull) * frequency +
                ((gpu_ns % 1000000000ull) * frequency) / 1000000000ull;
#endif
   return VK_SUCCESS;
}

#if KK_REMOTE
static simple_mtx_t kk_device_fault_lock = SIMPLE_MTX_INITIALIZER;

static void
kk_record_device_fault(struct kk_device *dev, const struct mtl_device_fault *ctx,
                       const char *fallback)
{
   simple_mtx_lock(&kk_device_fault_lock);
   VkDeviceFaultVendorInfoEXT *fault = &dev->fault;
   char *desc = fault->description;
   if (desc[0])
      goto unlock;

   struct mtl_device_fault snapshot;
   if (!ctx && mtl_device_get_fault(dev->mtl_handle, &snapshot))
      ctx = &snapshot;

   if (!ctx) {
      snprintf(desc, VK_MAX_DESCRIPTION_SIZE, "%s", fallback);
      goto unlock;
   }

   fault->vendorFaultCode = ctx->error;
   if (ctx->state == KOSM_STATE_HELPER_GONE ||
       ctx->state == KOSM_STATE_OK) {
      snprintf(desc, VK_MAX_DESCRIPTION_SIZE,
               "Kosmodrom context %u: graphics helper unavailable (context state %u, helper state %u)",
               ctx->context, ctx->state, ctx->helper_state);
   } else if (ctx->state == KOSM_STATE_REFUSED && ctx->error) {
      fault->vendorFaultData = ctx->error_pos;
      snprintf(desc, VK_MAX_DESCRIPTION_SIZE,
               "Kosmodrom context %u: record refused (error %u, ring position %" PRIu64 ", opcode 0x%02x)",
               ctx->context, ctx->error, ctx->error_pos, ctx->error_op);
   } else if (ctx->state == KOSM_STATE_LOST && ctx->error == KOSM_ERR_METAL) {
      fault->vendorFaultData = ctx->error_detail;
      snprintf(desc, VK_MAX_DESCRIPTION_SIZE,
               "Kosmodrom context %u: Metal command buffer error %u",
               ctx->context, ctx->error_detail);
   } else if (ctx->state == KOSM_STATE_LOST && ctx->error == KOSM_ERR_TIMEOUT) {
      snprintf(desc, VK_MAX_DESCRIPTION_SIZE,
               "Kosmodrom context %u: exported fence timed out", ctx->context);
   } else {
      snprintf(desc, VK_MAX_DESCRIPTION_SIZE,
               "Kosmodrom context %u lost (state %u, error %u)",
               ctx->context, ctx->state, ctx->error);
   }

unlock:
   simple_mtx_unlock(&kk_device_fault_lock);
}

VkResult
_kk_device_set_lost(struct kk_device *dev, const char *file, int line,
                    const char *fmt, ...)
{
   char description[VK_MAX_DESCRIPTION_SIZE];
   va_list args;
   va_start(args, fmt);
   vsnprintf(description, sizeof(description), fmt, args);
   va_end(args);

   kk_record_device_fault(dev, NULL, description);
   return _vk_device_set_lost(&dev->vk, file, line, "%s", description);
}

static VkResult
kk_device_check_status(struct vk_device *device)
{
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   struct mtl_device_fault fault;
   if (!mtl_device_get_fault(dev->mtl_handle, &fault))
      return VK_SUCCESS;

   kk_record_device_fault(dev, &fault, NULL);
   return vk_device_set_lost(device, "%s", dev->fault.description);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetDeviceFaultInfoEXT(VkDevice device, VkDeviceFaultCountsEXT *pFaultCounts,
                         VkDeviceFaultInfoEXT *pFaultInfo)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   kk_record_device_fault(dev, NULL, "Kosmodrom device lost");

   const uint32_t available = dev->fault.vendorFaultCode != KOSM_ERR_NONE;
   pFaultCounts->addressInfoCount = 0;
   pFaultCounts->vendorBinarySize = 0;
   if (!pFaultInfo) {
      pFaultCounts->vendorInfoCount = available;
      return VK_SUCCESS;
   }

   const uint32_t capacity = pFaultCounts->vendorInfoCount;
   pFaultCounts->vendorInfoCount = 0;
   memcpy(pFaultInfo->description, dev->fault.description,
          sizeof(pFaultInfo->description));

   if (available && capacity && pFaultInfo->pVendorInfos) {
      pFaultInfo->pVendorInfos[0] = dev->fault;
      pFaultCounts->vendorInfoCount = 1;
   }

   return capacity < available ? VK_INCOMPLETE : VK_SUCCESS;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateDevice(VkPhysicalDevice physicalDevice,
                const VkDeviceCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   struct kk_device *dev;

   dev = vk_zalloc2(&pdev->vk.instance->alloc, pAllocator, sizeof(*dev), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Fill the dispatch table we will expose to the users */
   dev->exposed_dispatch_table = kk_device_cmd_trampolines;
   vk_device_dispatch_table_from_entrypoints(&dev->exposed_dispatch_table,
                                             &kk_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dev->exposed_dispatch_table,
                                             &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(
      &dev->exposed_dispatch_table, &vk_common_device_entrypoints, false);

   struct vk_device_dispatch_table dispatch_table;
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &kk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &vk_common_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &wsi_device_entrypoints, false);

   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table, pCreateInfo,
                           pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   dev->vk.shader_ops = &kk_device_shader_ops;
#if KK_GPU_TIME
   simple_mtx_init(&dev->gpu_time.lock, mtx_plain);
#endif
   result = kk_take_mtl_device(pdev, &dev->mtl_handle);
   if (result != VK_SUCCESS) {
      result = vk_error(pdev, result);
      goto fail_vk_device;
   }
#if KK_PVG && defined(_WIN32)
   simple_mtx_init(&dev->d3d11_lock, mtx_plain);
#endif
#if KK_REMOTE
   if (pdev->tiled && dev->vk.enabled_features.sparseBinding)
      kosm_tiles_enable(dev->mtl_handle);
#endif
   dev->vk.command_buffer_ops = &kk_cmd_buffer_ops;
   dev->vk.command_dispatch_table = &dev->vk.dispatch_table;
   dev->vk.get_timestamp = kk_get_timestamp;

   /* Create a new Metal pipeline compiler for the device */
   dev->mtl_compiler_handle = kk_acquire_compiler(dev);
   if (dev->mtl_compiler_handle == NULL) {
      result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_init;
   }
#if KK_METAL
   dev->mtl_archive = kk_mtl_archive_open(dev->mtl_handle);
#endif

#if !KK_REMOTE
   /* We need to initialize the device residency set before any bo is created. */
   simple_mtx_init(&dev->residency_set.mutex, mtx_plain);
   dev->residency_set.handle = mtl_new_residency_set(dev->mtl_handle);
   if (dev->residency_set.handle == NULL) {
      result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_residency_mutex;
   }
#endif
   kk_device_init_buffer_pages(dev);

   result = kk_device_init_queues(dev, pCreateInfo);
   if (result != VK_SUCCESS)
      goto fail_queue;

   /* The cache of a pipeline made with none, the driver's own (meta's)
    * among them: it holds no shader by itself, but through it they reach
    * the physical device's cache on disk. */
   struct vk_pipeline_cache_create_info cache_info = {
      .weak_ref = true,
   };
   dev->vk.mem_cache = vk_pipeline_cache_create(&dev->vk, &cache_info, NULL);
   if (dev->vk.mem_cache == NULL) {
      result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_queue;
   }

#if KK_REMOTE
   dev->vk.mem_cache->lookup_linked_shaders_first =
      debug_get_bool_option("KK_KOSM_REUSE_LINKED", false);
#endif

   result = kk_device_init_meta(dev);
   if (result != VK_SUCCESS)
      goto fail_mem_cache;

   result = kk_query_table_init(dev, &dev->occlusion_queries,
                                KK_OCCLUSION_PAGE_QUERIES,
                                KK_MAX_OCCLUSION_PAGES, KK_PVG);
   if (result != VK_SUCCESS)
      goto fail_meta;

   result = kk_init_sampler_heap(dev, &dev->samplers);
   if (result != VK_SUCCESS)
      goto fail_query_table;

#if KK_AIR
   uint32_t lock_bytes = kk_air_atomic64_lock_bytes();
   if (lock_bytes) {
      result = kk_alloc_bo(dev, &dev->vk.base, lock_bytes, 256,
                           &dev->atomic_locks);
      if (result != VK_SUCCESS)
         goto fail_sampler_heap;
      memset(dev->atomic_locks->cpu, 0, lock_bytes);
   }
#endif
   result = kk_device_init_lib(dev);
   if (result != VK_SUCCESS) {
      if (dev->atomic_locks)
         kk_destroy_bo(dev, dev->atomic_locks);
      goto fail_sampler_heap;
   }

#if KK_RAY_QUERY && KK_AIR
   kk_rt_device_init(dev);
#endif

   if (pdev->settings.gpu_capture_immediately) {
      mtl_start_gpu_capture(dev->mtl_handle, pdev->settings.gpu_capture_dir);
      dev->gpu_capture_active = true;
   }

#if KK_REMOTE
   dev->vk.check_status = kk_device_check_status;
#endif
   *pDevice = kk_device_to_handle(dev);

   return VK_SUCCESS;

fail_sampler_heap:
   kk_destroy_sampler_heap(dev, &dev->samplers);
fail_query_table:
   kk_query_table_finish(dev, &dev->occlusion_queries);
fail_meta:
   kk_device_finish_meta(dev);
fail_mem_cache:
   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
fail_queue:
   kk_device_finish_queues(dev);
   kk_device_finish_buffer_pages(dev);
#if !KK_REMOTE
   mtl_release(dev->residency_set.handle);
fail_residency_mutex:
   simple_mtx_destroy(&dev->residency_set.mutex);
#endif
#if KK_METAL
   kk_mtl_archive_close(dev->mtl_archive);
   dev->mtl_archive = NULL;
#endif
   kk_release_compiler(dev);
fail_init:
#if KK_REMOTE
   if (mtl_device_is_lost(dev->mtl_handle))
      result = VK_ERROR_DEVICE_LOST;
#endif
#if KK_PVG && defined(_WIN32)
   simple_mtx_destroy(&dev->d3d11_lock);
#endif
   kk_put_mtl_device(dev);
fail_vk_device:
   vk_device_finish(&dev->vk);
fail_alloc:
   vk_free(&dev->vk.alloc, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, _device);

   if (!dev)
      return;

   /* End capture before we start releasing resources. Otherwise, Metal capture
    * may run into issues. */
   if (dev->gpu_capture_active) {
      mtl_stop_gpu_capture();
   }

   /* Meta first since it may destroy Vulkan objects */
   kk_device_finish_meta(dev);
#if KK_RAY_QUERY && KK_AIR
   kk_rt_device_finish(dev);
#endif
   kk_device_finish_lib(dev);
   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
   kk_query_table_finish(dev, &dev->occlusion_queries);
   kk_destroy_sampler_heap(dev, &dev->samplers);

   if (dev->atomic_locks)
      kk_destroy_bo(dev, dev->atomic_locks);

   /* Geometry heap */
   if (dev->heap)
      kk_destroy_bo(dev, dev->heap);

   kk_device_finish_queues(dev);
#if KK_GPU_TIME
   kk_gpu_time_device_finish(dev);
   simple_mtx_destroy(&dev->gpu_time.lock);
#endif

#if KK_RAY_QUERY
   kk_as_device_finish(dev);
#endif

   kk_device_finish_buffer_pages(dev);

#if !KK_REMOTE
   /* Release the residency set last once all BOs are released. */
   mtl_release(dev->residency_set.handle);
   simple_mtx_destroy(&dev->residency_set.mutex);
#endif

#if KK_METAL
   kk_mtl_archive_close(dev->mtl_archive);
   dev->mtl_archive = NULL;
#endif
   kk_release_compiler(dev);
   kk_put_mtl_device(dev);

#if KK_PVG && defined(_WIN32)
   kk_wsi_device_finish(dev);
   simple_mtx_destroy(&dev->d3d11_lock);
#endif

   vk_device_finish(&dev->vk);

   vk_free(&dev->vk.alloc, dev);
}

/* We need to implement this ourselves so we give the fake ones for vk_common_*
 * to work when executing actual commands */
static PFN_vkVoidFunction
kk_device_get_proc_addr(const struct kk_device *device, const char *name)
{
   if (device == NULL || name == NULL)
      return NULL;

   struct vk_instance *instance = device->vk.physical->instance;
   return vk_device_dispatch_table_get_if_supported(
      &device->exposed_dispatch_table, name, instance->app_info.api_version,
      &instance->enabled_extensions, &device->vk.enabled_extensions);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
kk_GetDeviceProcAddr(VkDevice _device, const char *pName)
{
   VK_FROM_HANDLE(kk_device, device, _device);
   return kk_device_get_proc_addr(device, pName);
}

#if !KK_REMOTE
void
kk_device_add_heap_to_residency_set(struct kk_device *dev, mtl_heap *heap)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_add_allocation(dev->residency_set.handle, heap);
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_remove_heap_from_residency_set(struct kk_device *dev, mtl_heap *heap)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_remove_allocation(dev->residency_set.handle, heap);
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_add_buffer_to_residency_set(struct kk_device *dev, mtl_buffer *buffer)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_add_allocation(dev->residency_set.handle, buffer);
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_remove_buffer_from_residency_set(struct kk_device *dev,
                                           mtl_buffer *buffer)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_remove_allocation(dev->residency_set.handle, buffer);
   simple_mtx_unlock(&dev->residency_set.mutex);
}

void
kk_device_make_resources_resident(struct kk_device *dev)
{
   simple_mtx_lock(&dev->residency_set.mutex);
   mtl_residency_set_commit(dev->residency_set.handle);
   mtl_residency_set_request_residency(dev->residency_set.handle);
   simple_mtx_unlock(&dev->residency_set.mutex);
}
#endif

enum mtl_stages
kk_enabled_stages(struct kk_device *dev)
{
   enum mtl_stages stages =
      MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT | MTL_STAGE_DISPATCH |
      MTL_STAGE_BLIT;

   /* Mesh-only pipelines synthesize a trivial object shader, so OBJECTS must
    * be enabled whenever mesh shaders are enabled. */
   if (dev->vk.enabled_features.meshShader ||
       dev->vk.enabled_features.taskShader)
      stages |= MTL_STAGE_OBJECTS | MTL_STAGE_MESH;

   if (dev->vk.enabled_features.accelerationStructure ||
       dev->vk.enabled_features.rayQuery ||
       dev->vk.enabled_features.rayTracingPipeline)
      stages |= MTL_STAGE_ACCELERATION_STRUCTURE;

   return stages;
}

/* VK_EXT_debug_utils */
VKAPI_ATTR VkResult VKAPI_CALL
kk_SetDebugUtilsObjectNameEXT(VkDevice device,
                              const VkDebugUtilsObjectNameInfoEXT *pNameInfo)
{
   VkResult result = vk_common_SetDebugUtilsObjectNameEXT(device, pNameInfo);
   if (result != VK_SUCCESS)
      return result;

   if (pNameInfo->pObjectName == NULL)
      return result;

#define CASE(obj_type, kk_type, vk_type)                                       \
   case VK_OBJECT_TYPE_##obj_type: {                                           \
      VK_FROM_HANDLE(kk_type, obj, (vk_type)pNameInfo->objectHandle);          \
      kk_type##_set_label(obj, pNameInfo->pObjectName);                        \
      break;                                                                   \
   }

   switch (pNameInfo->objectType) {
      CASE(COMMAND_BUFFER, kk_cmd_buffer, VkCommandBuffer);
      CASE(COMMAND_POOL, kk_cmd_pool, VkCommandPool);
      CASE(DEVICE_MEMORY, kk_device_memory, VkDeviceMemory);
      CASE(BUFFER, kk_buffer, VkBuffer);
      CASE(BUFFER_VIEW, kk_buffer_view, VkBufferView);
      CASE(IMAGE, kk_image, VkImage);
      CASE(IMAGE_VIEW, kk_image_view, VkImageView);
      CASE(DESCRIPTOR_POOL, kk_descriptor_pool, VkDescriptorPool);
      /* TODO: it would be nice to label pipelines and shaders, but we don't
       * have easy access to the relevant vulkan runtime objects inside
       * kk_compile_shaders(), where the Metal objects are set up.
       */
   default:
      break;
   }
#undef CASE

   return VK_SUCCESS;
}
