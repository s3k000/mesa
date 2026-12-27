/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_buffer.h"

#include "kk_bo.h"
#include "kk_acceleration.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE && !defined(_WIN32)
#include "kosmickrisp/bridge/remote/kosm_sparse.h"
#endif

#if KK_REMOTE
#include "kk_rt_table.h"
#include "kk_tiled.h"
#include "kosmickrisp/bridge/remote/kosm_tiles_guest.h"
#endif

#include "util/list.h"
#include "util/u_memory.h"
#include "util/vma.h"

static uint64_t
kk_get_buffer_alignment(const struct kk_device *dev, uint64_t size,
                        VkBufferUsageFlags2KHR usage_flags,
                        VkBufferCreateFlags create_flags)
{
#if KK_REMOTE
   if (kk_device_physical(dev)->tiled && (create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT))
      return KK_TILE_B;
#endif
#if KK_REMOTE && !defined(_WIN32)
   if (create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)
      return KOSM_SPARSE_PAGE;
#endif
   uint64_t alignment;
   mtl_heap_buffer_size_and_align_with_length(dev->mtl_handle, &size,
                                              &alignment);

   /** TODO_KOSMICKRISP Metal requires that texel buffers be aligned to the
    * format they'll use. Since we won't be able to know the format until the
    * view is created, we should align to the worst case scenario. For this, we
    * need to request all supported format alignments and take the largest one.
    */
   return alignment;
}

/*
 * Pages for a buffer bound to memory without pages (the first memory type
 * on Kosmodrom, and on the PVG bridge with KK_PVG_TEXTURE_PAGES=1;
 * kk_physical_device.c). Such memory is a size: its textures' content is the
 * host's, and it has nothing a buffer could be a range of. A program that
 * makes its pools of the first device-local type puts buffers there beside
 * its textures, in one block or in blocks of their own. Giving the whole
 * block pages at its first buffer would give them back to every texture in
 * a block that holds both, so the pages are the buffer's instead: where in
 * the memory it was bound says nothing, and what the memory's textures are
 * spared stays spared however the program mixes the two.
 *
 * A small buffer is a range of a chunk that such buffers share, at the
 * alignment a buffer is told, so that a thousand buffers of sixteen bytes
 * do not take a page each; a larger one has a bo of its own. What is lost:
 * two buffers bound over the same range of such memory do not see each
 * other's bytes. The memory cannot be mapped, so no program reads it past
 * a buffer either.
 */
#define KK_BUFFER_CHUNK_B      (1ull << 20)
#define KK_BUFFER_CHUNK_MOST_B (256ull << 10)

struct kk_buffer_chunk {
   struct list_head link;
   struct kk_bo *bo;
   /* From KK_BUFFER_CHUNK_B on: util_vma_heap has no address 0. */
   struct util_vma_heap free;
   uint32_t buffers;
};

void
kk_device_init_buffer_pages(struct kk_device *dev)
{
   simple_mtx_init(&dev->buffer_pages.mutex, mtx_plain);
   list_inithead(&dev->buffer_pages.chunks);
}

static void
kk_buffer_chunk_destroy(struct kk_device *dev, struct kk_buffer_chunk *chunk)
{
   util_vma_heap_finish(&chunk->free);
   kk_destroy_bo(dev, chunk->bo);
   FREE(chunk);
}

void
kk_device_finish_buffer_pages(struct kk_device *dev)
{
   list_for_each_entry_safe(struct kk_buffer_chunk, chunk,
                            &dev->buffer_pages.chunks, link) {
      list_del(&chunk->link);
      kk_buffer_chunk_destroy(dev, chunk);
   }
   simple_mtx_destroy(&dev->buffer_pages.mutex);
}

static VkResult
kk_buffer_take_pages(struct kk_device *dev, struct kk_buffer *buffer)
{
   const uint64_t align_B = kk_get_buffer_alignment(
      dev, buffer->vk.size, buffer->vk.usage, buffer->vk.create_flags);
   const uint64_t size_B = align64(MAX2(buffer->vk.size, 1), align_B);
   VkResult result;

   if (size_B > KK_BUFFER_CHUNK_MOST_B) {
      result = kk_alloc_bo(dev, &buffer->vk.base, size_B, align_B,
                           &buffer->pages.bo);
      if (result != VK_SUCCESS)
         return result;
      buffer->metal.handle = mtl_new_buffer_with_length(
         buffer->pages.bo->mtl_handle, buffer->vk.size, 0u);
      if (buffer->metal.handle == NULL) {
         kk_destroy_bo(dev, buffer->pages.bo);
         buffer->pages.bo = NULL;
         return vk_error(buffer, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      return VK_SUCCESS;
   }

   struct kk_buffer_chunk *chunk = NULL;
   uint64_t at = 0;
   simple_mtx_lock(&dev->buffer_pages.mutex);
   list_for_each_entry(struct kk_buffer_chunk, c, &dev->buffer_pages.chunks,
                       link) {
      at = util_vma_heap_alloc(&c->free, size_B, align_B);
      if (at) {
         chunk = c;
         break;
      }
   }
   if (chunk == NULL) {
      chunk = CALLOC_STRUCT(kk_buffer_chunk);
      result = chunk ? kk_alloc_bo(dev, &buffer->vk.base, KK_BUFFER_CHUNK_B,
                                   align_B, &chunk->bo)
                     : vk_error(buffer, VK_ERROR_OUT_OF_HOST_MEMORY);
      if (result != VK_SUCCESS) {
         simple_mtx_unlock(&dev->buffer_pages.mutex);
         FREE(chunk);
         return result;
      }
      util_vma_heap_init(&chunk->free, KK_BUFFER_CHUNK_B, KK_BUFFER_CHUNK_B);
      /* At the head: the newest chunk is the one with room. */
      list_add(&chunk->link, &dev->buffer_pages.chunks);
      at = util_vma_heap_alloc(&chunk->free, size_B, align_B);
      assert(at);
   }
   chunk->buffers++;
   simple_mtx_unlock(&dev->buffer_pages.mutex);

   buffer->pages.chunk = chunk;
   buffer->pages.at = at;
   buffer->pages.size_B = size_B;
   buffer->metal.handle = mtl_new_buffer_with_length(
      chunk->bo->mtl_handle, buffer->vk.size, at - KK_BUFFER_CHUNK_B);
   if (buffer->metal.handle == NULL)
      return vk_error(buffer, VK_ERROR_OUT_OF_HOST_MEMORY);
   return VK_SUCCESS;
}

/* After the buffer's own handle is let go. */
static void
kk_buffer_give_pages(struct kk_device *dev, struct kk_buffer *buffer)
{
   if (buffer->pages.bo) {
      kk_destroy_bo(dev, buffer->pages.bo);
      buffer->pages.bo = NULL;
   }

   struct kk_buffer_chunk *chunk = buffer->pages.chunk;
   if (chunk == NULL)
      return;
   buffer->pages.chunk = NULL;

   simple_mtx_lock(&dev->buffer_pages.mutex);
   util_vma_heap_free(&chunk->free, buffer->pages.at, buffer->pages.size_B);
   /* The last chunk stays, empty or not, until the device ends: a program
    * that makes and destroys one buffer at a time makes no chunk each
    * time. */
   const bool empty = --chunk->buffers == 0 &&
                      !list_is_singular(&dev->buffer_pages.chunks);
   if (empty)
      list_del(&chunk->link);
   simple_mtx_unlock(&dev->buffer_pages.mutex);
   if (empty)
      kk_buffer_chunk_destroy(dev, chunk);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateBuffer(VkDevice device, const VkBufferCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   struct kk_buffer *buffer;

   if (pCreateInfo->size > pdev->info.max_buffer_size)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   buffer =
      vk_buffer_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

#if KK_REMOTE
   if (pdev->tiled && (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)) {
      /* For texel views a tile more, which stays empty: Metal rounds a view's offset
       * and its size up to 16 KiB each before it compares them with the end. */
      const bool texels = buffer->vk.usage & (VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT |
                                              VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT);
      const uint64_t extra = texels ? KK_TILE_B : 0, most = kosm_tiled_buffer_most(dev->mtl_handle);
      buffer->metal.handle = buffer->vk.size <= most - extra
         ? kosm_tiled_buffer(dev->mtl_handle, align64(buffer->vk.size, KK_TILE_B) + extra) : NULL;
      if (!buffer->metal.handle) {
         vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      buffer->vk.device_address = mtl_buffer_get_gpu_address(buffer->metal.handle);
      const VkResult result = kk_tiled_buffer_residency_create(dev, buffer);
      if (result != VK_SUCCESS) {
         mtl_release(buffer->metal.handle);
         vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
         return result;
      }
   }
#endif
#if KK_REMOTE && !defined(_WIN32)
   if (!pdev->tiled && (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)) {
      /* Metal tier 1 cannot make a texture view over this VA. */
      if (!pdev->sparse_types || (buffer->vk.usage & VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT) ||
          ((buffer->vk.usage & VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT) &&
           !pdev->vk.supported_features.sparseImageInt64Atomics)) {
         vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
         return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
      }
      buffer->metal.handle = kosm_sparse_buffer(
         dev->mtl_handle, buffer->vk.size,
         (buffer->vk.usage & VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT) != 0);
      if (!buffer->metal.handle) {
         vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      buffer->vk.device_address = mtl_buffer_get_gpu_address(buffer->metal.handle);
   }
#endif
   *pBuffer = kk_buffer_to_handle(buffer);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyBuffer(VkDevice device, VkBuffer _buffer,
                 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_buffer, buffer, _buffer);

   if (!buffer)
      return;

#if KK_RAY_QUERY
   kk_as_forget_input(dev, buffer);
#if KK_AIR
   kk_rt_tables_forget_buffer(dev, buffer);
#endif
#endif
#if KK_REMOTE
   if (buffer->residency)
      mtl_release(buffer->residency);
#endif
   if (buffer->metal.handle)
      mtl_release(buffer->metal.handle);
   kk_buffer_give_pages(dev, buffer);

   vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceBufferMemoryRequirements(
   VkDevice device, const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   const uint64_t alignment = kk_get_buffer_alignment(
      dev, pInfo->pCreateInfo->size, pInfo->pCreateInfo->usage,
      pInfo->pCreateInfo->flags);

   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = align64(pInfo->pCreateInfo->size, alignment),
      .alignment = alignment,
      /* Memory without pages too: Protocol 1.4 uses host-private buffers;
       * Protocol 1.3 gives them pages of their own (kk_buffer_take_pages). */
      .memoryTypeBits =
         BITFIELD_MASK(pdev->mem_type_count) & ~pdev->sparse_types &
         ~(((pdev->pageless_buffers && !dev->atomic_locks) ||
            mtl_device_has_private_buffers(dev->mtl_handle))
              ? 0
              : pdev->pageless_types),
   };

   if (pdev->sparse_types &&
       (pInfo->pCreateInfo->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT))
      pMemoryRequirements->memoryRequirements.memoryTypeBits = pdev->sparse_types;
   if (pdev->tiled && (pInfo->pCreateInfo->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT))
      pMemoryRequirements->memoryRequirements.memoryTypeBits = pdev->pageless_types;

   vk_foreach_struct(sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *dedicated = ext;
         dedicated->prefersDedicatedAllocation = false;
         dedicated->requiresDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pExternalBufferInfo,
   VkExternalBufferProperties *pExternalBufferProperties)
{
   /* The Vulkan 1.3.256 spec says:
    *
    *    VUID-VkPhysicalDeviceExternalBufferInfo-handleType-parameter
    *
    *    "handleType must be a valid VkExternalMemoryHandleTypeFlagBits value"
    *
    * This differs from VkPhysicalDeviceExternalImageFormatInfo, which
    * surprisingly permits handleType == 0.
    */
   assert(pExternalBufferInfo->handleType != 0);

   /* Sparse binding uses context-private placement memory. */
   if (pExternalBufferInfo->flags)
      goto unsupported;

   switch (pExternalBufferInfo->handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
      pExternalBufferProperties->externalMemoryProperties =
         kk_mtlheap_mem_props;
      return;
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT:
      pExternalBufferProperties->externalMemoryProperties = kk_host_mem_props;
      return;
#if KK_PVG && !KK_REMOTE
   /* A buffer object of the kernel driver goes out as a dma-buf. Kosmodrom's
    * memory is a region, which has none (only a surface has, and a buffer
    * is not laid over one): vkGetMemoryFdKHR failed there with
    * VK_ERROR_TOO_MANY_OBJECTS for what this said could go out. */
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
      pExternalBufferProperties->externalMemoryProperties = kk_dma_buf_mem_props;
      return;
#endif
   default:
      goto unsupported;
   }

unsupported:
   /* From the Vulkan 1.3.256 spec:
    *
    *    compatibleHandleTypes must include at least handleType.
    */
   pExternalBufferProperties->externalMemoryProperties =
      (VkExternalMemoryProperties){
         .compatibleHandleTypes = pExternalBufferInfo->handleType,
      };
}

static VkResult
kk_bind_buffer_memory(struct kk_device *dev, const VkBindBufferMemoryInfo *info)
{
   // Do the actual memory binding
   VK_FROM_HANDLE(kk_device_memory, mem, info->memory);
   VK_FROM_HANDLE(kk_buffer, buffer, info->buffer);

   /* Two Metal buffers covering the same host pages can have different GPU
    * addresses. On M5 even a shared atomic lock and device fences do not
    * make simultaneous updates through those mappings mutually visible.
    * Give every view of this allocation a single GPU base. The memory's
    * full-length handle gets its backing only on first use. */
   const bool canonical = dev->atomic_locks && mem->bo->pageless;
   if (canonical) {
      if (!mtl_device_has_private_buffers(dev->mtl_handle) ||
          !mtl_buffer_get_gpu_address(mem->bo->map))
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      buffer->metal.handle = mem->bo->map;
      buffer->metal.offset = info->memoryOffset;
      mtl_retain(buffer->metal.handle);
   } else if (mem->bo->pageless && kk_device_physical(dev)->pageless_buffers &&
              !mtl_device_has_private_buffers(dev->mtl_handle)) {
      VkResult result = kk_buffer_take_pages(dev, buffer);
      if (result != VK_SUCCESS)
         return result;
      buffer->metal.offset = 0u;
   } else if (mem->bo->mtl_handle) {
      buffer->metal.handle = mtl_new_buffer_with_length(
         mem->bo->mtl_handle, buffer->vk.size, info->memoryOffset);
      buffer->metal.offset = 0u;
   } else {
      /* If the memory is not heap backed, for example if we imported a host
       * pointer, use the mapped buffer directly and retain a reference */
      buffer->metal.handle = mem->bo->map;
      buffer->metal.offset = info->memoryOffset;
      mtl_retain(buffer->metal.handle);
   }

   if (!buffer->metal.handle)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (!canonical && buffer->vk.base.object_name)
      mtl_resource_set_label(buffer->metal.handle, buffer->vk.base.object_name);

   uint64_t gpu_addr = mtl_buffer_get_gpu_address(buffer->metal.handle);
   if (!gpu_addr) {
      mtl_release(buffer->metal.handle);
      buffer->metal.handle = NULL;
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   buffer->vk.device_address = gpu_addr + buffer->metal.offset;
#if KK_RAY_QUERY
   kk_as_note_input(dev, buffer);
#if KK_AIR
   kk_rt_tables_note_buffer(dev, buffer);
#endif
#endif
#if !KK_REMOTE
   /* We need Metal to give us a CPU mapping so it correctly captures the
    * data in the GPU debugger... */
   mtl_get_contents(buffer->metal.handle);
#endif

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_BindBufferMemory2(VkDevice device, uint32_t bindInfoCount,
                     const VkBindBufferMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VkResult first_error_or_success = VK_SUCCESS;

   for (uint32_t i = 0; i < bindInfoCount; ++i) {
      VkResult result = kk_bind_buffer_memory(dev, &pBindInfos[i]);

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status != NULL && status->pResult != NULL)
         *status->pResult = result;

      if (first_error_or_success == VK_SUCCESS)
         first_error_or_success = result;
   }

   return first_error_or_success;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
kk_GetBufferDeviceAddress(UNUSED VkDevice device,
                          const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(kk_buffer, buffer, pInfo->buffer);

   return vk_buffer_address(&buffer->vk, 0);
}

VKAPI_ATTR uint64_t VKAPI_CALL
kk_GetBufferOpaqueCaptureAddress(UNUSED VkDevice device,
                                 const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(kk_buffer, buffer, pInfo->buffer);

   return vk_buffer_address(&buffer->vk, 0);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetBufferOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkBufferCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   return VK_SUCCESS;
}

void
kk_buffer_set_label(struct kk_buffer *buf, const char *label)
{
   if (buf->metal.handle)
      mtl_resource_set_label(buf->metal.handle, label);
}
