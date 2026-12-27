/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_instance.h"

#include "kk_debug.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"

#include "kk_dispatch_trampolines.h"

#include "vulkan/wsi/wsi_common.h"

#include "util/build_id.h"
#include "util/driconf.h"
#include "util/mesa-blake3.h"
#include "util/u_debug.h"

#ifdef _WIN32
#include <windows.h>
#endif

VKAPI_ATTR VkResult VKAPI_CALL
kk_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   uint32_t version_override = vk_get_version_override();
   *pApiVersion = version_override ? version_override
                                   : VK_MAKE_VERSION(1, 3, VK_HEADER_VERSION);

   return VK_SUCCESS;
}

static const struct vk_instance_extension_table instance_extensions = {
#ifdef KK_USE_WSI_PLATFORM
   .KHR_get_surface_capabilities2 = true,
   .KHR_surface = true,
   .KHR_surface_maintenance1 = true,
   .KHR_surface_protected_capabilities = true,
   .EXT_surface_maintenance1 = true,
   .EXT_swapchain_colorspace = true,
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_XRANDR_EXT
   .EXT_acquire_xlib_display = true,
#endif
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .KHR_display = true,
   .KHR_get_display_properties2 = true,
   .EXT_direct_mode_display = true,
   .EXT_display_surface_counter = true,
   .EXT_acquire_drm_display = true,
#endif
#ifdef VK_USE_PLATFORM_WIN32_KHR
   .KHR_win32_surface = true,
#endif
#ifdef VK_USE_PLATFORM_METAL_EXT
   .EXT_metal_surface = true,
#endif
#if !defined(VK_USE_PLATFORM_METAL_EXT) && !defined(VK_USE_PLATFORM_WIN32_KHR)
   .EXT_headless_surface = true,
#endif
   .KHR_device_group_creation = true,
   .KHR_external_fence_capabilities = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_get_physical_device_properties2 = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
};

VKAPI_ATTR VkResult VKAPI_CALL
kk_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                        uint32_t *pPropertyCount,
                                        VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(
      &instance_extensions, pPropertyCount, pProperties);
}

static void
kk_init_dri_options(struct kk_instance *instance)
{
   kk_parse_dri_options(
      &instance->drirc,
      &(driConfigFileParseParams){
         .driverName = "kk",
         .applicationName = instance->vk.app_info.app_name,
         .applicationVersion = instance->vk.app_info.app_version,
         .engineName = instance->vk.app_info.engine_name,
         .engineVersion = instance->vk.app_info.engine_version,
      });
}

#ifdef _WIN32
/* The linker's time stamp and the size of the library this is in */
static uint64_t
kk_module_link_id(void)
{
   HMODULE module = NULL;
   if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR)(uintptr_t)&kk_module_link_id, &module))
      return 0;
   const IMAGE_DOS_HEADER *dos = (const IMAGE_DOS_HEADER *)module;
   const IMAGE_NT_HEADERS *nt =
      (const IMAGE_NT_HEADERS *)((const uint8_t *)module + dos->e_lfanew);
   return (uint64_t)nt->FileHeader.TimeDateStamp << 32 |
          nt->OptionalHeader.SizeOfImage;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkInstance *pInstance)
{
   struct kk_instance *instance;
   VkResult result;

   if (pAllocator == NULL)
      pAllocator = vk_default_allocator();

   instance = vk_alloc(pAllocator, sizeof(*instance), 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(&dispatch_table,
                                               &kk_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_instance_entrypoints, false);

   result = vk_instance_init(&instance->vk, &instance_extensions,
                             &dispatch_table, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   kk_init_dri_options(instance);

   instance->vk.physical_devices.enumerate = kk_enumerate_physical_devices;
   instance->vk.physical_devices.destroy = kk_physical_device_destroy;

#ifndef _WIN32
   const struct build_id_note *note =
      build_id_find_nhdr_for_addr(kk_CreateInstance);
   if (!note) {
      result = vk_errorf(NULL, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to find build-id");
      goto fail_init;
   }

   /* Mach-O's UUID is 16 bytes. On Linux the build id is a SHA-1 of 20 bytes,
    * and its first 16 do, as in Mesa's other drivers. */
   unsigned build_id_len = build_id_length(note);
   if (build_id_len < VK_UUID_SIZE) {
      result = vk_errorf(
         NULL, VK_ERROR_INITIALIZATION_FAILED,
         "build-id is shorter than VK_UUID_SIZE (16 bytes)");
      goto fail_init;
   }

   static_assert(sizeof(instance->driver_build_sha) == VK_UUID_SIZE,
                 "UUID size mismatch");
   memcpy(instance->driver_build_sha, build_id_data(note), VK_UUID_SIZE);
#else
   static_assert(sizeof(instance->driver_build_sha) == VK_UUID_SIZE,
                 "UUID size mismatch");
   blake3_hasher ctx;
   _mesa_blake3_init(&ctx);
   static const char build_tag[] =
      "kk-pvg-win-" PACKAGE_VERSION "-" __DATE__ "-" __TIME__;
   _mesa_blake3_update(&ctx, build_tag, sizeof(build_tag));
   /* That is when this file was compiled. A library linked from other objects
    * that are newer must not take the shaders the last one left on disk. */
   const uint64_t link_id = kk_module_link_id();
   _mesa_blake3_update(&ctx, &link_id, sizeof(link_id));
   unsigned char sha[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&ctx, sha);
   memcpy(instance->driver_build_sha, sha, VK_UUID_SIZE);
#endif

   kk_process_debug_variable();

   *pInstance = kk_instance_to_handle(instance);
   return VK_SUCCESS;

#ifndef _WIN32
fail_init:
   vk_instance_finish(&instance->vk);
#endif
fail_alloc:
   vk_free(pAllocator, instance);

   return result;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyInstance(VkInstance _instance,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_instance, instance, _instance);

   if (!instance)
      return;

   driDestroyOptionCache(&instance->drirc.options);
   driDestroyOptionInfo(&instance->drirc.available_options);

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

/* We need this to return our own trampoline functions */
static PFN_vkVoidFunction
kk_instance_get_proc_addr(const struct vk_instance *instance,
                          const struct vk_instance_entrypoint_table *entrypoints,
                          const char *name)
{
   PFN_vkVoidFunction func;

   /* The Vulkan 1.0 spec for vkGetInstanceProcAddr has a table of exactly
    * when we have to return valid function pointers, NULL, or it's left
    * undefined.  See the table for exact details.
    */
   if (name == NULL)
      return NULL;

#if defined(_MSC_VER) || defined(_M_ARM64EC)
#define LOOKUP_VK_ENTRYPOINT(entrypoint)                                       \
   if (strcmp(name, "vk" #entrypoint) == 0) {                                  \
      PFN_vkVoidFunction ep = (PFN_vkVoidFunction)entrypoints->entrypoint;     \
      return (ep && ep != (PFN_vkVoidFunction)vk_entrypoint_stub) ? ep : NULL; \
   }
#else
#define LOOKUP_VK_ENTRYPOINT(entrypoint)                                       \
   if (strcmp(name, "vk" #entrypoint) == 0)                                    \
   return (PFN_vkVoidFunction)entrypoints->entrypoint
#endif

   LOOKUP_VK_ENTRYPOINT(EnumerateInstanceExtensionProperties);
   LOOKUP_VK_ENTRYPOINT(EnumerateInstanceLayerProperties);
   LOOKUP_VK_ENTRYPOINT(EnumerateInstanceVersion);
   LOOKUP_VK_ENTRYPOINT(CreateInstance);

   /* GetInstanceProcAddr() can also be called with a NULL instance.
    * See https://gitlab.khronos.org/vulkan/vulkan/issues/2057
    */
   LOOKUP_VK_ENTRYPOINT(GetInstanceProcAddr);

#undef LOOKUP_VK_ENTRYPOINT

   /* Beginning with ICD interface v7, the following functions can also be
    * retrieved via vk_icdGetInstanceProcAddr.
    */

   if (strcmp(name, "vk_icdNegotiateLoaderICDInterfaceVersion") == 0)
      return (PFN_vkVoidFunction)vk_icdNegotiateLoaderICDInterfaceVersion;
   if (strcmp(name, "vk_icdGetPhysicalDeviceProcAddr") == 0)
      return (PFN_vkVoidFunction)vk_icdGetPhysicalDeviceProcAddr;
#ifdef _WIN32
   if (strcmp(name, "vk_icdEnumerateAdapterPhysicalDevices") == 0)
      return (PFN_vkVoidFunction)vk_icdEnumerateAdapterPhysicalDevices;
#endif

   if (instance == NULL)
      return NULL;

   func = vk_instance_dispatch_table_get_if_supported(
      &instance->dispatch_table, name, instance->app_info.api_version,
      &instance->enabled_extensions);
   if (func != NULL)
      return func;

   func = vk_physical_device_dispatch_table_get_if_supported(
      &kk_physical_device_trampolines, name, instance->app_info.api_version,
      &instance->enabled_extensions);
   if (func != NULL)
      return func;

   func = vk_device_dispatch_table_get_if_supported(
      &kk_device_trampolines, name, instance->app_info.api_version,
      &instance->enabled_extensions, NULL);
   if (func != NULL)
      return func;

   return NULL;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
kk_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(kk_instance, instance, _instance);
   return kk_instance_get_proc_addr(&instance->vk, &kk_instance_entrypoints,
                                    pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return kk_GetInstanceProcAddr(instance, pName);
}
