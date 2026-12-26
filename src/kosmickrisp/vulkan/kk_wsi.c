/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_wsi.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_device_memory.h"
#include "kk_dispatch_trampolines.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_instance.h"
#include "wsi_common.h"
#if KK_PVG && !defined(_WIN32) && !DETECT_OS_APPLE
#include "wsi_common_drm.h"
#endif

#include "kosmickrisp/bridge/mtl_bridge.h"

#if KK_PVG && defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#define COBJMACROS
#include <windows.h>
#include <initguid.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include "kosmickrisp/bridge/pvg/pvg_platform.h"
#include "kosmickrisp/bridge/pvg/pvg_waits.h"
#endif
#if KK_REMOTE
#include "util/u_atomic.h"
#endif

static PFN_vkVoidFunction
kk_instance_get_proc_addr_unchecked(const struct vk_instance *instance,
                                    const char *name)
{
   PFN_vkVoidFunction func;

   if (instance == NULL || name == NULL)
      return NULL;

   func = vk_instance_dispatch_table_get(&instance->dispatch_table, name);
   if (func != NULL)
      return func;

   func = vk_physical_device_dispatch_table_get(&kk_physical_device_trampolines,
                                                name);
   if (func != NULL)
      return func;

   func = vk_device_dispatch_table_get(&kk_device_trampolines, name);
   if (func != NULL)
      return func;

   return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
kk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   return kk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

static VkResult
kk_bind_drawable_to_vkimage(VkImage vk_image, void *drawable)
{
   VK_FROM_HANDLE(kk_image, image, vk_image);
   mtl_texture *texture = mtl_drawable_get_texture(drawable);

   /* This should only be called for swapchain binding. */
   assert(image->plane_count == 1);
   struct kk_image_plane *plane = &image->planes[0];
   if (plane->mtl_handle)
      mtl_release(plane->mtl_handle);
   if (plane->mtl_handle_array)
      mtl_release(plane->mtl_handle_array);
   plane->mtl_handle = mtl_retain(texture);
   plane->mtl_handle_array = NULL;
   plane->addr = mtl_texture_get_gpu_resource_id(texture);

   return VK_SUCCESS;
}

static void
kk_wsi_cmd_blit_image(VkCommandBuffer vk_cmd, const VkBlitImageInfo2 *blit_info,
                      bool opaque_alpha)
{
   VK_FROM_HANDLE(kk_image, src, blit_info->srcImage);

   /* The blit samples the source through a view the meta path creates for
    * itself, and that view is where the alpha gets dropped. The value is a
    * property of the swapchain, so it never changes for a given image. */
   src->wsi_opaque_alpha = opaque_alpha;

   kk_CmdBlitImage2(vk_cmd, blit_info);
}

static void
kk_encode_drawable_present(VkCommandBuffer vk_cmd, void *drawable)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, vk_cmd);
   mtl_retain(drawable);
   cmd->drawable = drawable;
}

static struct kk_queue *
kk_wsi_queue(struct kk_device *dev)
{
   /* The application may request only the transfer family, or list it
    * before the graphics family. */
   struct kk_queue *first = NULL;
   vk_foreach_queue(vk, &dev->vk) {
      struct kk_queue *queue = container_of(vk, struct kk_queue, vk);
      if (vk->queue_family_index == 0)
         return queue;
      if (!first)
         first = queue;
   }
   return first;
}

static void *
kk_get_mtl4_command_queue(VkDevice device)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_queue *queue = kk_wsi_queue(dev);
   return queue ? queue->mtl_handle : NULL;
}

static struct vk_queue *
kk_get_blit_queue(VkDevice device)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_queue *queue = kk_wsi_queue(dev);
   return queue ? &queue->vk : NULL;
}

#if KK_PVG
static PFN_vkGetPhysicalDeviceFormatProperties kk_wsi_format_properties_next;

/* What the window system may make a swapchain image of: a surface, which is
 * BGRA8, unorm or sRGB. Wayland's lists every format the compositor takes that
 * can be rendered to, and vkcube took the first, RGBA16F, which the bridge
 * cannot give the compositor. */
static VKAPI_ATTR void VKAPI_CALL
kk_wsi_format_properties(VkPhysicalDevice physicalDevice, VkFormat format,
                         VkFormatProperties *props)
{
   kk_wsi_format_properties_next(physicalDevice, format, props);
   if (format != VK_FORMAT_B8G8R8A8_UNORM && format != VK_FORMAT_B8G8R8A8_SRGB)
      props->optimalTilingFeatures &= ~VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
}
#endif

#if KK_PVG && !defined(_WIN32) && !DETECT_OS_APPLE
/* Whether a DRM file of the window system's is the device the bridge draws
 * through. The common code's own answer compares the file's PCI address with
 * VK_EXT_pci_bus_info's, which this driver has not, so with zeros, and X11's
 * swapchain, which asks this of the server's DRI3 device, took every window
 * for one of another GPU: each frame copied into a buffer whose rows are
 * padded to 256 bytes, and a dma-buf of padded rows is no surface, so the
 * server could not take it in. */
static bool
kk_wsi_can_present_on_device(VkPhysicalDevice physicalDevice, int fd)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   int ours = mtl_device_get_drm_fd(kk_lock_mtl_device(pdev));
   bool equal = ours >= 0 && wsi_common_drm_devices_equal(fd, ours);
   kk_unlock_mtl_device(pdev);
   return equal;
}
#endif

#if KK_PVG && defined(_WIN32)
typedef HRESULT(WINAPI *PFN_CREATE_DXGI_FACTORY1)(REFIID, void **);
typedef HRESULT(WINAPI *PFN_D3D11_CREATE_DEVICE)(
   IDXGIAdapter *, D3D_DRIVER_TYPE, HMODULE, UINT, const D3D_FEATURE_LEVEL *,
   UINT, UINT, ID3D11Device **, D3D_FEATURE_LEVEL *, ID3D11DeviceContext **);

/* The window system's waits go into the bridge's (pvg_waits.h), whose
 * wsi_* places are in the order of enum wsi_win32_wait. */
static uint64_t
kk_wsi_wait_start(void)
{
   return pvg_wait_start();
}

static void
kk_wsi_wait_end(unsigned site, uint64_t start)
{
   STATIC_ASSERT(PVG_WAIT_wsi_present_depth - PVG_WAIT_wsi_acquire ==
                 WSI_WIN32_WAIT_PRESENT_DEPTH);
   pvg_wait_end(PVG_WAIT_wsi_acquire + site, start);
}

static void
kk_wsi_wait_value(unsigned site, uint64_t value)
{
   pvg_wait_value(PVG_WAIT_wsi_acquire + site, value);
}

static void *
kk_wsi_get_d3d11_device(VkDevice _device)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   simple_mtx_lock(&dev->d3d11_lock);
   if (dev->d3d11_device) {
      void *existing = dev->d3d11_device;
      simple_mtx_unlock(&dev->d3d11_lock);
      return existing;
   }

   uint8_t luid_bytes[8] = {0};
   if (!mtl_device_get_luid(dev->mtl_handle, luid_bytes)) {
      simple_mtx_unlock(&dev->d3d11_lock);
      return NULL;
   }
   LUID target_luid;
   memcpy(&target_luid, luid_bytes, sizeof(target_luid));

   HMODULE dxgi_mod = wsi_win32_load_system_library("dxgi.dll");
   HMODULE d3d11_mod = wsi_win32_load_system_library("d3d11.dll");
   PFN_CREATE_DXGI_FACTORY1 create_factory =
      dxgi_mod ? (PFN_CREATE_DXGI_FACTORY1)(void *)GetProcAddress(
                    dxgi_mod, "CreateDXGIFactory1")
               : NULL;
   PFN_D3D11_CREATE_DEVICE create_d3d11 =
      d3d11_mod ? (PFN_D3D11_CREATE_DEVICE)(void *)GetProcAddress(
                     d3d11_mod, "D3D11CreateDevice")
                : NULL;
   if (!create_factory || !create_d3d11) {
      simple_mtx_unlock(&dev->d3d11_lock);
      return NULL;
   }

   IDXGIFactory1 *factory = NULL;
   if (FAILED(create_factory(&IID_IDXGIFactory1, (void **)&factory)) ||
       !factory) {
      simple_mtx_unlock(&dev->d3d11_lock);
      return NULL;
   }

   IDXGIAdapter1 *chosen = NULL;
   IDXGIAdapter1 *adapter = NULL;
   for (UINT i = 0; IDXGIFactory1_EnumAdapters1(factory, i, &adapter) !=
                    DXGI_ERROR_NOT_FOUND;
        i++) {
      DXGI_ADAPTER_DESC1 desc;
      if (SUCCEEDED(IDXGIAdapter1_GetDesc1(adapter, &desc)) &&
          memcmp(&desc.AdapterLuid, &target_luid, sizeof(LUID)) == 0) {
         chosen = adapter;
         break;
      }
      IDXGIAdapter1_Release(adapter);
      adapter = NULL;
   }
   IDXGIFactory1_Release(factory);

   if (!chosen) {
      simple_mtx_unlock(&dev->d3d11_lock);
      return NULL;
   }

   D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0};
   D3D_FEATURE_LEVEL actual_fl = D3D_FEATURE_LEVEL_11_0;
   ID3D11Device *d3d11_dev = NULL;
   ID3D11DeviceContext *ctx = NULL;
   HRESULT hr = create_d3d11((IDXGIAdapter *)chosen, D3D_DRIVER_TYPE_UNKNOWN,
                             NULL, D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 1,
                             D3D11_SDK_VERSION, &d3d11_dev, &actual_fl, &ctx);
   IDXGIAdapter1_Release(chosen);
   if (ctx)
      ID3D11DeviceContext_Release(ctx);
   if (FAILED(hr) || !d3d11_dev) {
      simple_mtx_unlock(&dev->d3d11_lock);
      return NULL;
   }

   dev->d3d11_device = d3d11_dev;
   simple_mtx_unlock(&dev->d3d11_lock);
   return d3d11_dev;
}

static bool
token_in_list(uint64_t token, const struct pvg_my_surface_entry *list,
              int count)
{
   for (int i = 0; i < count; i++) {
      if (list[i].surface_token == token)
         return true;
   }
   return false;
}

static VkResult
kk_wsi_create_d3d11_swapchain_tokens(VkDevice _device, void *factory_ptr,
                                     void *d3d11_ptr, const void *desc1_ptr,
                                     void **swapchain3_out,
                                     uint32_t image_count, uint64_t *tokens_out)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   IDXGIFactory2 *factory = (IDXGIFactory2 *)factory_ptr;
   const DXGI_SWAP_CHAIN_DESC1 *desc = (const DXGI_SWAP_CHAIN_DESC1 *)desc1_ptr;

   *swapchain3_out = NULL;
   simple_mtx_lock(&dev->d3d11_lock);

   struct pvg_my_surface_entry before[64];
   struct pvg_my_surface_entry after[64];
   int n_before = mtl_device_query_my_surfaces(dev->mtl_handle, before, 64,
                                               NULL);
   if (n_before < 0) {
      simple_mtx_unlock(&dev->d3d11_lock);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   IDXGISwapChain1 *sc1 = NULL;
   HRESULT hr = IDXGIFactory2_CreateSwapChainForComposition(
      factory, (IUnknown *)d3d11_ptr, desc, NULL, &sc1);
   if (FAILED(hr) || !sc1) {
      simple_mtx_unlock(&dev->d3d11_lock);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   IDXGISwapChain3 *sc3 = NULL;
   hr = IDXGISwapChain1_QueryInterface(sc1, &IID_IDXGISwapChain3, (void **)&sc3);
   IDXGISwapChain1_Release(sc1);
   if (FAILED(hr) || !sc3) {
      simple_mtx_unlock(&dev->d3d11_lock);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   int n_after = mtl_device_query_my_surfaces(dev->mtl_handle, after, 64, NULL);
   uint32_t found = 0;
   for (int i = 0; i < n_after && found < image_count; i++) {
      if (!token_in_list(after[i].surface_token, before, n_before) &&
          after[i].width == desc->Width && after[i].height == desc->Height) {
         tokens_out[found++] = after[i].surface_token;
      }
   }
   simple_mtx_unlock(&dev->d3d11_lock);

   if (found != image_count) {
      IDXGISwapChain3_Release(sc3);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   *swapchain3_out = sc3;
   return VK_SUCCESS;
}

static VkResult
kk_wsi_create_image_memory_from_token(VkDevice _device, uint64_t surface_token,
                                      VkImage vk_image,
                                      const VkAllocationCallbacks *alloc,
                                      VkDeviceMemory *memory_out)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   VK_FROM_HANDLE(kk_image, image, vk_image);
   return kk_device_memory_import_surface_token(dev, surface_token, image,
                                                alloc, memory_out);
}

static void
kk_wsi_acquire_surface(VkDevice _device, uint64_t surface_token)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   mtl_device_win_surfsync_acquire(dev->mtl_handle, surface_token);
}

static void
kk_wsi_present_surface(VkDevice _device, uint64_t surface_token)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   mtl_device_win_surfsync_present(dev->mtl_handle, surface_token);
}
#endif

void
kk_wsi_device_finish(struct kk_device *dev)
{
#if KK_PVG && defined(_WIN32)
   if (dev->d3d11_device) {
      ID3D11Device_Release((ID3D11Device *)dev->d3d11_device);
      dev->d3d11_device = NULL;
   }
#else
   (void)dev;
#endif
}

VkResult
kk_init_wsi(struct kk_physical_device *pdev)
{
   struct wsi_device_options wsi_options = {.sw_device = false};
   struct wsi_device *wsi = &pdev->wsi_device;
   VkResult result =
      wsi_device_init(wsi, kk_physical_device_to_handle(pdev), kk_wsi_proc_addr,
                      &pdev->vk.instance->alloc,
#if DETECT_OS_APPLE || defined(_WIN32)
                      0u,   // Not relevant for metal or win32 wsi
#else
                      /* The card node, or -1: 0 would be read as a DRM file
                       * and VK_KHR_display's calls fail on it. */
                      pdev->master_fd,
#endif
                      NULL, // Not relevant for metal
                      &wsi_options);
   if (result != VK_SUCCESS)
      return result;

#if KK_PVG
   kk_wsi_format_properties_next = wsi->GetPhysicalDeviceFormatProperties;
   wsi->GetPhysicalDeviceFormatProperties = kk_wsi_format_properties;
   wsi->force_bgra8_unorm_first = true;
#if !defined(_WIN32) && !DETECT_OS_APPLE
   /* Swapchain images of the LINEAR modifier, which are surfaces, and which
    * a compositor takes in as LINEAR; with no modifier they went out as
    * DRM_FORMAT_MOD_INVALID, which Zink in weston takes in as linear tiling,
    * which there is none of. */
   wsi->supports_modifiers = true;
   wsi->can_present_on_device = kk_wsi_can_present_on_device;
#elif defined(_WIN32)
   wsi->win32.get_d3d11_device = kk_wsi_get_d3d11_device;
   wsi->win32.create_d3d11_swapchain_tokens =
      kk_wsi_create_d3d11_swapchain_tokens;
   wsi->win32.create_image_memory_from_token =
      kk_wsi_create_image_memory_from_token;
   wsi->win32.acquire_surface = kk_wsi_acquire_surface;
   wsi->win32.present_surface = kk_wsi_present_surface;
   wsi->win32.wait_start = kk_wsi_wait_start;
   wsi->win32.wait_end = kk_wsi_wait_end;
   wsi->win32.wait_value = kk_wsi_wait_value;
#endif
#endif
#if KK_REMOTE
   /* Whether a dma-buf takes and gives sync_files: the common code finds
    * out once by exporting 4 KiB of memory that belongs to no image. Under
    * Kosmodrom only a surface is a dma-buf (bridge/remote/kosm_wsi.c), so that
    * export failed, the answer was no, and a swapchain image's dma-buf got
    * no fence at present and gave none at acquire: Xwayland and KWin, which
    * read the surface on the PVG path, did not wait for the helper's Metal
    * queue, and showed CS2's frame half drawn (its FSR input over the last
    * frame, about one picture in five). Swapchain images are surfaces, pvg
    * BOs whose reservation takes sync_files like any dma-buf's, and the
    * semaphore exported as SYNC_FD is the commit's BYPASS_FENCE: the answer
    * is yes. The value is the common code's own cache of it (result - 1). */
   p_atomic_set(&wsi->cached_sync_file_import_export_result,
                (uint32_t)VK_SUCCESS - 1);
#endif

   /* With the bridge of the Linux guest, a semaphore exported as SYNC_FD
    * is a sync_file of the kernel driver (kk_sync_file_type), so Mesa's
    * window system moves fences through the dma-buf. The kernel driver
    * also puts each queued submit's fence on the surfaces it writes. */

   wsi->metal.bind_drawable_to_vkimage = kk_bind_drawable_to_vkimage;
   wsi->metal.encode_drawable_present = kk_encode_drawable_present;
   wsi->metal.cmd_blit_image = kk_wsi_cmd_blit_image;
   wsi->metal.get_mtl4_command_queue = kk_get_mtl4_command_queue;
   wsi->get_blit_queue = kk_get_blit_queue;

   pdev->vk.wsi_device = wsi;

   return result;
}

void
kk_finish_wsi(struct kk_physical_device *pdev)
{
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &pdev->vk.instance->alloc);
}

#if KK_PVG
/* The guest's monitor (Guesthouse's Kosmodrom window, its Monitor page) reads
 * how fast a program draws from a small record this driver keeps for it:
 * kosm_monitor_feed.h. Each present puts the time into the record's ring,
 * and KOSM_MONITOR=0 in the program's environment leaves the record out. */
#define KOSM_FEED_WRITER
#include "kosm_monitor_feed.h"
#if KK_REMOTE && DETECT_OS_LINUX
#include "kosm_monitor_overlay.h"
#include "kk_bo.h"
#endif
#include "wsi_common_private.h"
#include "wsi_common_entrypoints.h"
#include "c11/threads.h"
#include "git_sha1.h"

static struct kosm_feed *kk_monitor_feed;
static once_flag kk_monitor_once = ONCE_FLAG_INIT;

static void
kk_monitor_open(void)
{
   kk_monitor_feed = kosm_feed_open(KOSM_FEED_API_VULKAN,
                                    "kosmickrisp " PACKAGE_VERSION,
                                    "Vulkan 1.4" MESA_GIT_SHA1);
}

#if KK_REMOTE && DETECT_OS_LINUX
/* Keep the staging bytes and command buffer with the swapchain image. WSI
 * has waited its previous submission before calling us, even for mailbox
 * presents. No queue idle or second consumption of binary waits is needed. */
static VkCommandBuffer
kk_record_overlay(struct kk_image *image, const struct kosm_overlay_picture *pic)
{
   struct kk_device *dev = container_of(image->vk.base.device, struct kk_device, vk);
   VkDevice device = kk_device_to_handle(dev);
   if (!image->overlay_pool) {
      const VkCommandPoolCreateInfo pool = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = kk_wsi_queue(dev)->vk.queue_family_index,
      };
      if (kk_CreateCommandPool(device, &pool, NULL, &image->overlay_pool) != VK_SUCCESS)
         return VK_NULL_HANDLE;
   }
   if (!image->overlay_cmd) {
      const VkCommandBufferAllocateInfo alloc = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = image->overlay_pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      if (dev->vk.dispatch_table.AllocateCommandBuffers(device, &alloc,
                                                        &image->overlay_cmd) != VK_SUCCESS)
         return VK_NULL_HANDLE;
   }

   const size_t bytes = (size_t)pic->stride * pic->height;
   if (!image->overlay_upload || image->overlay_upload->size_B < bytes) {
      struct kk_bo *bo;
      if (kk_alloc_bo(dev, &image->vk.base, bytes, 256, &bo) != VK_SUCCESS)
         return VK_NULL_HANDLE;
      if (image->overlay_upload)
         kk_destroy_bo(dev, image->overlay_upload);
      image->overlay_upload = bo;
   }
   if (!image->overlay_upload->cpu)
      return VK_NULL_HANDLE;
   memcpy(image->overlay_upload->cpu, pic->pixels, bytes);

   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (kk_BeginCommandBuffer(image->overlay_cmd, &begin) != VK_SUCCESS)
      return VK_NULL_HANDLE;
   struct mtl_buffer_image_copy copy = {
      .image_size = {pic->width, pic->height, 1},
      .image_origin = {pic->x, pic->y, 0},
      .buffer = image->overlay_upload->map,
      .image = image->planes[0].mtl_handle,
      .buffer_stride_B = pic->stride,
   };
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, image->overlay_cmd);
   mtl_copy_from_buffer_to_texture(cs_get_compute(cmd), &copy);
   return kk_EndCommandBuffer(image->overlay_cmd) == VK_SUCCESS ?
          image->overlay_cmd : VK_NULL_HANDLE;
}

static VkCommandBuffer
kk_monitor_overlay(VkImage handle)
{
   VK_FROM_HANDLE(kk_image, image, handle);
   if (!image || !image->planes[0].mtl_handle ||
       (image->vk.format != VK_FORMAT_B8G8R8A8_UNORM &&
        image->vk.format != VK_FORMAT_B8G8R8A8_SRGB) ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT || image->vk.array_layers != 1)
      return VK_NULL_HANDLE;

   struct kosm_overlay_picture *pic =
      kosm_overlay_read(kk_monitor_feed, image->vk.extent.width, image->vk.extent.height);
   if (!pic)
      return VK_NULL_HANDLE;
   VkCommandBuffer cmd = kk_record_overlay(image, pic);
   kosm_overlay_free(pic);
   return cmd;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
kk_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pPresentInfo)
{
   call_once(&kk_monitor_once, kk_monitor_open);
   VkResult result;
#if KK_REMOTE && DETECT_OS_LINUX
   if (unlikely(kosm_overlay_active(kk_monitor_feed))) {
      VK_FROM_HANDLE(vk_queue, q, queue);
      /* The overlay command buffer is cached per image and submitted on
       * the presenting queue. Never reuse it across queue families. */
      struct kk_device *dev = container_of(q->base.device, struct kk_device, vk);
      result = wsi_common_queue_present_with_overlay(
         q->base.device->physical->wsi_device, q, pPresentInfo,
         q == &kk_wsi_queue(dev)->vk ? kk_monitor_overlay : NULL);
   } else
#endif
      result = wsi_QueuePresentKHR(queue, pPresentInfo);

   /* A picture that was not taken is none; out of date and suboptimal ones were shown. */
   if (pPresentInfo->swapchainCount && result != VK_ERROR_DEVICE_LOST &&
       result != VK_ERROR_SURFACE_LOST_KHR) {
      VK_FROM_HANDLE(wsi_swapchain, chain, pPresentInfo->pSwapchains[0]);
      const VkExtent3D *size = &chain->image_info.create.extent;

      kosm_feed_shown(kk_monitor_feed, size->width, size->height,
                      (uint32_t)chain->present_mode + 1);
   }
   return result;
}
#endif
