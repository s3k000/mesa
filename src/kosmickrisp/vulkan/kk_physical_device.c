/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_physical_device.h"
#if KK_RAY_QUERY
#include "kk_acceleration.h"
#include "kk_cmd_buffer.h"
#endif
#if KK_RAY_QUERY && KK_AIR
#include "kk_rt_pipeline.h"
#endif

#if KK_AIR
#include "kk_air.h"
#include "kk_bo.h"
#endif
#include "kk_debug.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_instance.h"
#include "kk_nir_lower_vbo.h"
#include "kk_sync.h"
#include "kk_tiled.h"
#include "kk_wsi.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_guest.h"
#endif
#if KK_REMOTE && !defined(_WIN32)
#include "kosmickrisp/bridge/remote/kosm_sparse.h"
#endif
#include "kosmickrisp/bridge/ns_process_info.h"
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "util/disk_cache.h"
#include "util/mesa-blake3.h"
#include "git_sha1.h"

#include "vulkan/wsi/wsi_common.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_drm_syncobj.h"
#include "vk_shader_module.h"

#if KK_PVG && !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#if DETECT_OS_LINUX
#include <sys/sysmacros.h>
#endif
#include <unistd.h>
#include <xf86drm.h>
#endif

/* The bridges for the Linux guest (bridge/pvg, and Kosmodrom's
 * bridge/remote): every byte of memory with pages is a page of the guest's
 * own memory, see kk_guest_heap. */
#if KK_PVG && !defined(_WIN32)
#define KK_GUEST_HEAP 1
#else
#define KK_GUEST_HEAP 0
#endif

#if KK_GUEST_HEAP
#include <stdlib.h>
#include "kk_guest_heap.h"
#include "util/os_misc.h"
#endif

static uint32_t
kk_get_vk_version(const struct kk_physical_device *pdev,
                  const struct vk_features *features)
{
   /* Version override takes priority */
   const uint32_t version_override = vk_get_version_override();
   if (version_override)
      return version_override;

   /* Vulkan 1.4 requires local reads and, for a graphics device without
    * host image copy, another family capable of transfers. */
   if (features->dynamicRenderingLocalRead &&
       (features->hostImageCopy ||
        (pdev->queue_family_count > 1 &&
         (pdev->queue_families[1].queue_flags & VK_QUEUE_TRANSFER_BIT))))
      return VK_MAKE_VERSION(1, 4, VK_HEADER_VERSION);

   return VK_MAKE_VERSION(1, 3, VK_HEADER_VERSION);
}

static bool
kk_rt_pipeline_enabled(const struct kk_physical_device *pdev)
{
#if KK_RAY_QUERY && KK_AIR
   return pdev->info.gpu_apple_family >= 10 &&
          kk_has_rt_v2(pdev->mtl_dev_handle) &&
          debug_get_bool_option("KK_KOSM_RT_PIPELINE", true);
#else
   return false;
#endif
}

static void
kk_get_device_extensions(const struct kk_instance *instance,
                         const struct kk_physical_device *pdev,
                         struct vk_device_extension_table *ext)
{
#if KK_RAY_QUERY
   const bool ray_query = kk_has_ray_query(pdev->mtl_dev_handle);
   const bool rt_v2 = kk_has_rt_v2(pdev->mtl_dev_handle);
#endif
#if KK_RAY_QUERY && KK_AIR
   const bool rt_pipeline = kk_rt_pipeline_enabled(pdev);
#endif
   *ext = (struct vk_device_extension_table){
      /* Vulkan 1.1 */
      .KHR_16bit_storage = true,
      .KHR_bind_memory2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_external_fence = true,
      .KHR_external_memory = true,
#if KK_PVG && !defined(_WIN32)
      /* Swapchain images go to the display as dma-bufs. */
      .KHR_external_memory_fd = true,
      .EXT_external_memory_dma_buf = true,
      /* Zink finds the device of a DRM file by its numbers, and offers
       * dma-bufs only with the foreign queue family; barriers here do not
       * look at queue families. */
      .EXT_physical_device_drm = true,
      .EXT_queue_family_foreign = true,
      /* One modifier, LINEAR, which is a surface of the kernel driver. */
      .EXT_image_drm_format_modifier = true,
#endif
      .KHR_external_semaphore = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_multiview = true,
      .KHR_relaxed_block_layout = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_shader_draw_parameters = true,
      .KHR_storage_buffer_storage_class = true,
      .KHR_variable_pointers = true,

      /* Vulkan 1.2 */
      .KHR_8bit_storage = true,
      .KHR_buffer_device_address = true, /* Required in Vulkan 1.3 */
      .KHR_create_renderpass2 = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_draw_indirect_count = true,
      .KHR_driver_properties = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_separate_depth_stencil_layouts = true,
#if KK_AIR && KK_REMOTE
      /* Experimental, restricted to Apple10 or newer and explicit opt-in. */
      .KHR_shader_atomic_int64 =
         pdev->info.gpu_apple_family >= 10 && kk_air_atomic64_lock_bytes() != 0,
      .EXT_shader_image_atomic_int64 =
         pdev->info.gpu_apple_family >= 10 && kk_air_r64_images(),
#endif
      .KHR_shader_float_controls = true,
      .KHR_shader_float16_int8 = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_spirv_1_4 = true,
      .KHR_timeline_semaphore = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_vulkan_memory_model = true, /* Required in Vulkan 1.3 */
      .EXT_buffer_device_address = true,
      .EXT_descriptor_indexing = true,
      .EXT_host_query_reset = true,
      .EXT_sampler_filter_minmax =
         KK_PVG_SAMPLER_REDUCTION && pdev->info.gpu_apple_family >= 10,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      /* A viewport index needs several viewports: kk_physical_device.h. */
      .EXT_shader_viewport_index_layer = KK_PVG_VIEWPORTS,

      /* Vulkan 1.3 */
      .KHR_copy_commands2 = true,
      .KHR_dynamic_rendering = true,
      .KHR_format_feature_flags2 = true,
      .KHR_maintenance4 = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_synchronization2 = true,
      .KHR_zero_initialize_workgroup_memory = true,
      .EXT_4444_formats = true,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_image_robustness = true,
      .EXT_inline_uniform_block = true,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_pipeline_creation_feedback = true,
      .EXT_private_data = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_stencil_export = true,
      .EXT_subgroup_size_control = true,
      .EXT_texel_buffer_alignment = true,
      /* The pvg bridge writes no compressed texture, a Kosmodrom helper ASTC
       * when it says so. */
      .EXT_texture_compression_astc_hdr =
         pdev->info.supports_astc_texture_compression,
      /* Seen with Kosmodrom only. */
      .EXT_transform_feedback = KK_REMOTE || KK_METAL,
#if KK_REMOTE
      .EXT_mesh_shader =
         debug_get_bool_option("KK_KOSM_MESH",
                               pdev->info.gpu_apple_family >= 10) &&
         kosm_device_supports_mesh(pdev->mtl_dev_handle),
#endif
      .EXT_tooling_info = true,
      /* Nor one of several planes. Kosmodrom makes each plane a texture
       * of its own, as for the other multi-plane formats. */
      .EXT_ycbcr_2plane_444_formats = !KK_PVG || KK_REMOTE,

      /* Vulkan 1.4 */
      .KHR_dynamic_rendering_local_read = KK_PVG_LOCAL_READ,
      .KHR_global_priority = true,
      .KHR_line_rasterization = true,
      .KHR_index_type_uint8 = true,
      .KHR_load_store_op_none = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = true,
      .KHR_map_memory2 = true,
      .KHR_push_descriptor = true,
      .KHR_shader_expect_assume = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_vertex_attribute_divisor = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      /* The pvg bridge does not write a texture from the host. */
      .EXT_host_image_copy = !KK_PVG,
      .EXT_index_type_uint8 = true,
      .EXT_line_rasterization = true,
      .EXT_pipeline_robustness = true,
      .EXT_vertex_attribute_divisor = true,

      /* Optional extensions */
      .KHR_calibrated_timestamps = true,
      .KHR_deferred_host_operations = true,
#if KK_RAY_QUERY
      .KHR_acceleration_structure = ray_query,
      .KHR_ray_query = ray_query,
      .KHR_ray_tracing_position_fetch = rt_v2,
#endif
#if KK_RAY_QUERY && KK_AIR
      .KHR_pipeline_library = rt_pipeline,
      .KHR_ray_tracing_maintenance1 = rt_v2,
      .KHR_ray_tracing_pipeline = rt_pipeline,
#endif
      .KHR_maintenance7 = true,
      .KHR_maintenance8 = true,
      .KHR_maintenance9 = true,
      .KHR_maintenance10 = true,
#ifdef KK_USE_WSI_PLATFORM
      .KHR_present_id = true,
      .KHR_present_id2 = true,
      .KHR_present_wait = true,
      .KHR_present_wait2 = true,
#endif
      .KHR_robustness2 = true,
      .KHR_shader_fma = true,
      .KHR_shader_maximal_reconvergence = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .KHR_shader_subgroup_uniform_control_flow = true,
      .KHR_shader_untyped_pointers = true,
#ifdef KK_USE_WSI_PLATFORM
      .KHR_swapchain = true,
      .KHR_swapchain_maintenance1 = true,
      .KHR_swapchain_mutable_format = true,
#endif
      .KHR_unified_image_layouts = true,
      .KHR_workgroup_memory_explicit_layout = true,

      .EXT_attachment_feedback_loop_layout = true,
      .EXT_attachment_feedback_loop_dynamic_state = true,
      .EXT_blend_operation_advanced = true,
      /* Custom borders are the shader's (kk_nir_lower_custom_border.c) and
       * need two samplers of the bridge's, so Kosmodrom has them at any
       * helper; upstream and the pvg bridge only behind the flag. */
      .EXT_border_color_swizzle =
         KK_REMOTE || KK_METAL || KK_EXPERIMENTAL(CUSTOM_BORDER),
      .EXT_calibrated_timestamps = true,
      .EXT_conditional_rendering = true,
      .EXT_custom_border_color =
         KK_REMOTE || KK_METAL || KK_EXPERIMENTAL(CUSTOM_BORDER),
      .EXT_custom_resolve = true,
      .EXT_debug_marker = true,
      .EXT_conservative_rasterization = KK_REMOTE && KK_AIR,
      .EXT_depth_clip_control = true,
      .EXT_depth_clip_enable = true,
      .EXT_device_fault = KK_REMOTE,
#if KK_REMOTE
      .EXT_device_generated_commands =
         debug_get_bool_option("KK_KOSM_DGC", true),
#endif
      .EXT_dynamic_rendering_unused_attachments = KK_REMOTE,
      .EXT_extended_dynamic_state3 = true,
      .EXT_external_memory_metal = true,
      .EXT_fragment_shader_interlock = KK_AIR,
      /* Neither bridge of the guest can make a buffer over a program's own
       * pages (mtl_new_buffer_with_bytes_no_copy): the import failed with
       * VK_ERROR_INVALID_EXTERNAL_HANDLE. */
      .EXT_external_memory_host = !KK_PVG,
      .EXT_hdr_metadata = true,
      .EXT_image_2d_view_of_3d = !KK_PVG || KK_SHADER_2D_VIEW_OF_3D,
      .EXT_image_view_min_lod = pdev->info.gpu_apple_family >= 11 ||
                                KK_EXPERIMENTAL(IMAGE_VIEW_MIN_LOD),
      .EXT_load_store_op_none = true,
      /* Placing a mapping is done with Mach's calls, kk_bo.c. */
      .EXT_map_memory_placed = DETECT_OS_APPLE,
      .EXT_memory_budget = true,
      .EXT_multi_draw = true,
      .EXT_mutable_descriptor_type = true,
      .EXT_nested_command_buffer = true,
#if KK_RAY_QUERY && KK_AIR
      .EXT_pipeline_library_group_handles = rt_pipeline,
#endif
      .EXT_post_depth_coverage = true,
      .EXT_primitive_restart_index = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_provoking_vertex = true,
      .EXT_robustness2 = true,
      /* The pvg bridge writes no sample positions: no field of render 26
       * or command of the wire is known for them. Kosmodrom's
       * S_RENDER_BEGIN carries them. */
      .EXT_sample_locations = !KK_PVG || KK_REMOTE,
      .EXT_shader_atomic_float = true,
#if KK_REMOTE && !defined(_WIN32)
      .EXT_shader_atomic_float2 = true,
#endif
      .EXT_shader_replicated_composites = true,
      .EXT_shader_subgroup_ballot = true,
      .EXT_shader_subgroup_vote = true,
#ifdef KK_USE_WSI_PLATFORM
      .EXT_swapchain_maintenance1 = true,
#endif
      .EXT_vertex_attribute_robustness = true,

      .GOOGLE_decorate_string = true,
      .GOOGLE_hlsl_functionality1 = true,
      .GOOGLE_user_type = true,
      .KHR_external_fence_fd = true,
      .KHR_external_semaphore_fd = true,

      .AMD_shader_image_load_store_lod = true,
      .AMD_buffer_marker = true,
   };
}

static bool
kk_pipeline_statistics(const struct kk_device_info *info)
{
#if KK_REMOTE && KK_AIR && !defined(_WIN32)
   return info->gpu_apple_family >= 10 &&
          debug_get_bool_option("KK_KOSM_STATS", false);
#else
   return false;
#endif
}

static void
kk_get_device_features(
   const struct kk_device_info *info, const struct kk_instance *instance,
   const struct vk_device_extension_table *supported_extensions,
   struct vk_features *features)
{
   *features = (struct vk_features){
      .taskShader = supported_extensions->EXT_mesh_shader && info->gpu_apple_family >= 9,
      .meshShader = supported_extensions->EXT_mesh_shader,
      .meshShaderQueries = supported_extensions->EXT_mesh_shader &&
                           info->gpu_apple_family >= 10,
      .multiviewMeshShader = supported_extensions->EXT_mesh_shader &&
                             info->gpu_apple_family >= 10,
      /* Vulkan 1.0 */
      .accelerationStructure = supported_extensions->KHR_acceleration_structure,
      .descriptorBindingAccelerationStructureUpdateAfterBind =
         supported_extensions->KHR_acceleration_structure,
      .rayQuery = supported_extensions->KHR_ray_query,
      .rayTracingPositionFetch =
         supported_extensions->KHR_ray_tracing_position_fetch,
      .rayTracingMaintenance1 =
         supported_extensions->KHR_ray_tracing_maintenance1,
      .rayTracingPipelineTraceRaysIndirect2 =
         supported_extensions->KHR_ray_tracing_maintenance1 &&
         supported_extensions->KHR_ray_tracing_pipeline,
      .rayTracingPipeline = supported_extensions->KHR_ray_tracing_pipeline,
      .rayTracingPipelineShaderGroupHandleCaptureReplay = false,
      .rayTracingPipelineShaderGroupHandleCaptureReplayMixed = false,
      .rayTracingPipelineTraceRaysIndirect =
         supported_extensions->KHR_ray_tracing_pipeline,
      .rayTraversalPrimitiveCulling =
         supported_extensions->KHR_ray_tracing_pipeline,
      .alphaToOne = true,
      .depthBiasClamp = true,
      .depthBounds = KK_PVG_DEPTH_BOUNDS &&
                     (kk_gpu_supports_depth_bounds(info) ||
                      instance->drirc.misc.fake_depth_bounds),
      .depthClamp = true,
      .drawIndirectFirstInstance = true,
      .dualSrcBlend = true,
      .fillModeNonSolid = true,
      .fragmentStoresAndAtomics = true,
      .fullDrawIndexUint32 = true,
      .geometryShader = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .inheritedQueries = true,
      .largePoints = true,
      .logicOp = true,
      .multiViewport = KK_PVG_VIEWPORTS,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = kk_pipeline_statistics(info),
      .robustBufferAccess = true,
      .samplerAnisotropy = true,
      .sampleRateShading = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .shaderImageGatherExtended = true,
      .shaderInt16 = true,
      .shaderInt64 = true,
      .shaderSharedInt64Atomics = supported_extensions->KHR_shader_atomic_int64,
      .shaderBufferInt64Atomics = supported_extensions->KHR_shader_atomic_int64,
      .shaderImageInt64Atomics = supported_extensions->EXT_shader_image_atomic_int64,
      .shaderResourceMinLod = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderTessellationAndGeometryPointSize = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .tessellationShader = true,
      .textureCompressionASTC_LDR = info->supports_astc_texture_compression,
      .textureCompressionBC = info->supports_bc_texture_compression,
      .textureCompressionETC2 = info->supports_etc2_texture_compression,
      .vertexPipelineStoresAndAtomics = true,

      /* Vulkan 1.1 */
      .multiview = true,
      .samplerYcbcrConversion = true,
      .shaderDrawParameters = true,
      .storageBuffer16BitAccess = true,
      .storageInputOutput16 = true,
      .storagePushConstant16 = true,
      .uniformAndStorageBuffer16BitAccess = true,
      .variablePointers = true,
      .variablePointersStorageBuffer = true,

      /* Vulkan 1.2 */
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,
      .descriptorBindingPartiallyBound = true,
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageBufferUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = true,
      .descriptorBindingUniformBufferUpdateAfterBind = true,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = true,
      .descriptorBindingUpdateUnusedWhilePending = true,
      .descriptorBindingVariableDescriptorCount = true,
      .descriptorIndexing = true,
      .drawIndirectCount = true,
      .hostQueryReset = true,
      .imagelessFramebuffer = true,
      .multiDrawIndirect = true,
      .runtimeDescriptorArray = true,
      .samplerFilterMinmax = supported_extensions->EXT_sampler_filter_minmax,
      .samplerMirrorClampToEdge = true,
      .scalarBlockLayout = true,
      .separateDepthStencilLayouts = true,
      .shaderFloat16 = true,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderInputAttachmentArrayNonUniformIndexing = true,
      .shaderInt8 = true,
      .shaderOutputLayer = true,
      .shaderOutputViewportIndex = KK_PVG_VIEWPORTS,
      .shaderSampledImageArrayNonUniformIndexing = true,
      .shaderStorageBufferArrayNonUniformIndexing = true,
      .shaderStorageImageArrayNonUniformIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayNonUniformIndexing = true,
      .shaderSubgroupExtendedTypes = true,
      .shaderUniformBufferArrayNonUniformIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayNonUniformIndexing = true,
      .storageBuffer8BitAccess = true,
      .storagePushConstant8 = true,
      .subgroupBroadcastDynamicId = true,
      .timelineSemaphore = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .uniformBufferStandardLayout = true,

      /* Vulkan 1.3 */
      .bufferDeviceAddress = true,
      .computeFullSubgroups = true,
      .dynamicRendering = true,
      .extendedDynamicState = true,
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = false,
      .extendedDynamicState2PatchControlPoints = true,
      .inlineUniformBlock = true,
      .maintenance4 = true,
      .pipelineCreationCacheControl = true,
      .privateData = true,
      .robustImageAccess = true,
      .shaderDemoteToHelperInvocation = true,
      .shaderIntegerDotProduct = true,
      .shaderTerminateInvocation = true,
      .shaderZeroInitializeWorkgroupMemory = true,
      .subgroupSizeControl = true,
      .synchronization2 = true,
      .texelBufferAlignment = true,
      .textureCompressionASTC_HDR = info->supports_astc_texture_compression,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,

      /* Vulkan 1.4 */
      .bresenhamLines = true,
      .dynamicRenderingLocalRead = KK_PVG_LOCAL_READ,
      .globalPriorityQuery = true,
      .hostImageCopy = !KK_PVG,
      .indexTypeUint8 = true,
      .maintenance5 = true,
      .maintenance6 = true,
      .pipelineRobustness = true,
      .pushDescriptor = true,
      .shaderFloatControls2 = true,
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,

      /* VK_EXT_mutable_descriptor_type */
      .mutableDescriptorType = true,

      /* VK_KHR_maintenance7 */
      .maintenance7 = true,

      /* VK_KHR_maintenance8 */
      .maintenance8 = true,

      /* VK_KHR_maintenance9 */
      .maintenance9 = true,

      /* VK_KHR_maintenance10 */
      .maintenance10 = true,

#ifdef KK_USE_WSI_PLATFORM
      /* VK_KHR_present_id */
      .presentId = true,

      /* VK_KHR_present_id2 */
      .presentId2 = true,

      /* VK_KHR_present_wait */
      .presentWait = true,

      /* VK_KHR_present_wait2 */
      .presentWait2 = true,
#endif

      /* VK_KHR_robustness2 */
      .robustBufferAccess2 = true,
      .robustImageAccess2 = true,
      .nullDescriptor = true,

      /* VK_KHR_shader_expect_assume */
      .shaderExpectAssume = true,

      /* VK_KHR_shader_fma */
      .shaderFmaFloat16 = true,
      .shaderFmaFloat32 = true,
      .shaderFmaFloat64 = false,

      /* VK_KHR_shader_maximal_reconvergence */
      .shaderMaximalReconvergence = true,

      /* VK_KHR_shader_relaxed_extended_instruction */
      .shaderRelaxedExtendedInstruction = true,

      /* VK_KHR_shader_untyped_pointers */
      .shaderUntypedPointers = true,

#ifdef KK_USE_WSI_PLATFORM
      /* VK_KHR_swapchain_maintenance1 */
      .swapchainMaintenance1 = true,
#endif

      /* VK_KHR_unified_image_layouts */
      .unifiedImageLayouts = true,
      .unifiedImageLayoutsVideo = false,

      /* VK_KHR_workgroup_memory_explicit_layout */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = true,
      .workgroupMemoryExplicitLayout16BitAccess = true,

      /* EXT_4444_formats */
      .formatA4R4G4B4 = true,
      .formatA4B4G4R4 = true,

      /* VK_EXT_attachment_feedback_loop_layout */
      .attachmentFeedbackLoopLayout = true,

      /* VK_EXT_attachment_feedback_loop_dynamic_state */
      .attachmentFeedbackLoopDynamicState = true,

      /* VK_EXT_blend_operation_advanced */
      .advancedBlendCoherentOperations = true,

      /* VK_EXT_border_color_swizzle */
      .borderColorSwizzle = supported_extensions->EXT_border_color_swizzle,
      .borderColorSwizzleFromImage = false,

      /* VK_EXT_conditional_rendering */
      .conditionalRendering = true,
      .inheritedConditionalRendering = true,

      /* VK_EXT_custom_border_color */
      .customBorderColors = supported_extensions->EXT_custom_border_color,
      .customBorderColorWithoutFormat =
         supported_extensions->EXT_custom_border_color,

      /* VK_EXT_custom_resolve */
      .customResolve = true,

      /* VK_EXT_depth_clip_control */
      .depthClipControl = true,

      /* VK_EXT_depth_clip_enable */
      .depthClipEnable = true,

      /* VK_EXT_device_generated_commands */
      .deviceGeneratedCommands =
         supported_extensions->EXT_device_generated_commands,
      .dynamicGeneratedPipelineLayout =
         supported_extensions->EXT_device_generated_commands,

      /* VK_EXT_fragment_shader_interlock: pixel interlock is exact with one
       * sample a pixel; with more, pipelines are refused unless
       * KK_PIXEL_INTERLOCK_MSAA=1 (kk_nir_lower_interlock.c). */
      .fragmentShaderSampleInterlock = KK_AIR,
      .fragmentShaderPixelInterlock = KK_AIR,

      /* VK_EXT_device_fault */
      .deviceFaultEXT = supported_extensions->EXT_device_fault,

      /* VK_EXT_dynamic_rendering_unused_attachments */
      .dynamicRenderingUnusedAttachments = supported_extensions->EXT_dynamic_rendering_unused_attachments,

      /* VK_EXT_extended_dynamic_state3 */
      .extendedDynamicState3DepthClampEnable = true,
      .extendedDynamicState3DepthClipEnable = true,
      .extendedDynamicState3DepthClipNegativeOneToOne = true,
      .extendedDynamicState3LineRasterizationMode = true,
      .extendedDynamicState3PolygonMode = true,
      .extendedDynamicState3ProvokingVertexMode = true,
      .extendedDynamicState3SampleLocationsEnable = !KK_PVG || KK_REMOTE,
      .extendedDynamicState3TessellationDomainOrigin = true,

      /* EXT_image_2d_view_of_3d */
      .image2DViewOf3D = supported_extensions->EXT_image_2d_view_of_3d,
      .sampler2DViewOf3D = !KK_PVG,

      /* VK_EXT_image_view_min_lod */
      .minLod = supported_extensions->EXT_image_view_min_lod,

      /* VK_EXT_map_memory_placed */
      .memoryMapPlaced = DETECT_OS_APPLE,
      .memoryMapRangePlaced = false,
      .memoryUnmapReserve = DETECT_OS_APPLE,

      /* VK_EXT_multi_draw */
      .multiDraw = true,

      /* VK_EXT_nested_command_buffer */
      .nestedCommandBuffer = true,
      .nestedCommandBufferRendering = true,
      .nestedCommandBufferSimultaneousUse = true,

      /* VK_EXT_pipeline_library_group_handles */
      .pipelineLibraryGroupHandles =
         supported_extensions->EXT_pipeline_library_group_handles,

      /* VK_EXT_primitive_restart_index */
      .primitiveRestartIndex = true,

      /* VK_EXT_primitive_topology_list_restart */
      .primitiveTopologyListRestart = true,
      .primitiveTopologyPatchListRestart = false,

      /* VK_EXT_provoking_vertex */
      .provokingVertexLast = true,

      /* VK_EXT_transform_feedback */
      .transformFeedback = supported_extensions->EXT_transform_feedback,
      .geometryStreams = supported_extensions->EXT_transform_feedback,

      /* VK_EXT_shader_replicated_composites */
      .shaderReplicatedComposites = true,

      /* VK_KHR_shader_subgroup_uniform_control_flow */
      .shaderSubgroupUniformControlFlow = true,

      /* VK_EXT_shader_atomic_float */
      .shaderBufferFloat32Atomics = true,
      .shaderBufferFloat32AtomicAdd = true,
      .shaderSharedFloat32Atomics = true,
      .shaderSharedFloat32AtomicAdd =
         info->msl_version >= MTL_LANGUAGE_VERSION_4_1,

      /* VK_EXT_shader_atomic_float2 */
      .shaderBufferFloat32AtomicMinMax =
         supported_extensions->EXT_shader_atomic_float2,

      /* VK_EXT_vertex_attribute_robustness */
      .vertexAttributeRobustness = true,

      /* EXT_ycbcr_2plane_444_formats */
      .ycbcr2plane444Formats = true,
   };
}

static void
kk_get_device_properties(
   const struct kk_physical_device *pdev, const struct kk_instance *instance,
   const struct vk_device_extension_table *supported_extensions,
   struct vk_properties *properties)
{
   VkSampleCountFlags sample_counts = pdev->info.supported_sample_counts;

   /* The compute task pass handles non-replayable grids and full shared
    * arrays on Apple10. Keep the smaller profile for older bridges. */
   const bool large_mesh =
      supported_extensions->EXT_mesh_shader && pdev->info.gpu_apple_family >= 10 &&
      pdev->info.max_compute_shared_memory_size >= 32768 &&
      MIN3(pdev->info.max_workgroup_count[0], pdev->info.max_workgroup_count[1],
           pdev->info.max_workgroup_count[2]) >= 128;
   const uint32_t mesh_threads = large_mesh ? 128 : 32;
   const uint32_t mesh_output = large_mesh ? 32768 : 256 * (16 + 16 + 3);

   /* Seen on an M6: its arithmetic keeps 16- and 32-bit denormals. Earlier
    * GPUs flush the 32-bit ones or were not tried. A shader that wants them
    * flushed has that done by kk_nir_lower_denorm_flush. */
   const bool keeps_denorms = pdev->info.gpu_apple_family >= 11;

   uint64_t os_page_size = 4096;
   os_get_page_size(&os_page_size);

   // Queries the frequency of the GPU timestamp in ticks per second.
   uint64_t timestamp_frequency =
      mtl_device_timestamp_frequency(pdev->mtl_dev_handle);
   float timestamp_period =
      timestamp_frequency ? (1000000000.0f / (float)timestamp_frequency) : 1.0f;

   /* M1 and M2 are restricted to 1024 unique samplers, so there we advertise
    * the minimum allowed by spec. Otherwise, we advertise the maximum that fit
    * in our sampler table. */
   uint32_t max_samplers = pdev->info.max_sampler_count >= MSL_MAX_SAMPLERS
                              ? MSL_MAX_SAMPLERS
                              : 4000;

   *properties = (struct vk_properties){
      .driverVersion = vk_get_driver_version(),
      .vendorID = instance->drirc.debug.force_vk_vendor != 0
                     ? instance->drirc.debug.force_vk_vendor
                     : 0x106b,
      .deviceID = 100,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,

      /* Vulkan 1.0 limits */
      /* Values taken from Apple7
         https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf */
      .maxImageDimension1D = kk_image_max_dimension(pdev, VK_IMAGE_TYPE_1D),
      .maxImageDimension2D = kk_image_max_dimension(pdev, VK_IMAGE_TYPE_2D),
      .maxImageDimension3D = kk_image_max_dimension(pdev, VK_IMAGE_TYPE_3D),
      .maxImageDimensionCube = kk_image_max_dimension(pdev, VK_IMAGE_TYPE_2D),
      .maxImageArrayLayers = 2048,
      /* One limit for all formats: an element may take three of Metal's
       * texels, after those before a view's first (kk_CreateBufferView). */
      .maxTexelBufferElements =
         (KK_MAX_TEXEL_BUFFER_WIDTH - (KK_MIN_TEXEL_BUFFER_ALIGNMENT - 1)) / 3,
      .maxUniformBufferRange = 65536,
      .maxStorageBufferRange = UINT32_MAX,
      .maxPushConstantsSize = KK_MAX_PUSH_SIZE,
      .maxMemoryAllocationCount = 4096,
      .maxSamplerAllocationCount = max_samplers,
      .bufferImageGranularity = 16,
      .sparseAddressSpaceSize = 0,
      .maxBoundDescriptorSets = KK_MAX_SETS,
      .maxPerStageDescriptorSamplers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUniformBuffers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorStorageBuffers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorSampledImages = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorStorageImages = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorInputAttachments = KK_MAX_DESCRIPTORS,
      .maxPerStageResources = UINT32_MAX,
      .maxDescriptorSetSamplers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUniformBuffers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUniformBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetStorageBuffers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetStorageBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetSampledImages = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetStorageImages = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetInputAttachments = KK_MAX_DESCRIPTORS,
      .maxVertexInputAttributes = KK_MAX_ATTRIBS,
      .maxVertexInputBindings = KK_MAX_VBUFS,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 128,
      .maxTessellationGenerationLevel = 64,
      .maxTessellationPatchSize = 32,
      .maxTessellationControlPerVertexInputComponents = 128,
      .maxTessellationControlPerVertexOutputComponents = 128,
      .maxTessellationControlPerPatchOutputComponents = 120,
      .maxTessellationControlTotalOutputComponents = 4216,
      .maxTessellationEvaluationInputComponents = 128,
      .maxTessellationEvaluationOutputComponents = 128,
      .maxGeometryShaderInvocations = 32,
      .maxGeometryInputComponents = 128,
      .maxGeometryOutputComponents = 128,
      .maxGeometryOutputVertices = 1024,
      .maxGeometryTotalOutputComponents = 1024,
      .maxFragmentInputComponents = 128,
      .maxFragmentOutputAttachments = KK_MAX_RTS,
      .maxFragmentDualSrcAttachments = 1,
      .maxFragmentCombinedOutputResources = KK_MAX_DESCRIPTORS,
      .maxComputeSharedMemorySize = pdev->info.max_compute_shared_memory_size,
      .maxMeshWorkGroupTotalCount = large_mesh ? (1u << 22) : 65535,
      .maxMeshWorkGroupCount = {65535, 65535, 65535},
      .maxTaskWorkGroupTotalCount = large_mesh ? (1u << 22) : 65535,
      .maxTaskWorkGroupCount = {65535, 65535, 65535},
      .maxTaskWorkGroupInvocations = mesh_threads,
      .maxTaskWorkGroupSize = {mesh_threads, mesh_threads, mesh_threads},
      .maxPreferredTaskWorkGroupInvocations = 32,
      .maxTaskPayloadSize = 16384,
      .maxTaskSharedMemorySize = large_mesh ? 32768 : 0,
      .maxTaskPayloadAndSharedMemorySize = large_mesh ? 32768 : 16384,
      .maxMeshWorkGroupInvocations = mesh_threads,
      .maxMeshWorkGroupSize = {mesh_threads, mesh_threads, mesh_threads},
      .maxMeshSharedMemorySize = large_mesh ? 28672 : 0,
      .maxMeshPayloadAndSharedMemorySize = large_mesh ? 28672 : 0,
      .maxMeshOutputVertices = 256,
      .maxMeshOutputPrimitives = 256,
      /* The experimental mesh linker moves excess components into
       * GPU records when the native 124-scalar budget is exhausted. */
      .maxMeshOutputComponents = large_mesh ? 128 : 8,
      .maxMeshOutputLayers = large_mesh ? 8 : 1,
      .maxMeshMultiviewViewCount = large_mesh ? 8 : 0,
      .maxMeshOutputMemorySize = mesh_output,
      .maxMeshPayloadAndOutputMemorySize = large_mesh ? 48128 : 16384 + mesh_output,
      .maxPreferredMeshWorkGroupInvocations = 32,
      .meshOutputPerVertexGranularity = 1,
      .meshOutputPerPrimitiveGranularity = 1,
      .maxComputeWorkGroupCount = {0x7fffffff, 65535, 65535},
      .maxComputeWorkGroupInvocations = pdev->info.max_workgroup_invocations,
      .maxComputeWorkGroupSize = {pdev->info.max_workgroup_count[0],
                                  pdev->info.max_workgroup_count[1],
                                  pdev->info.max_workgroup_count[2]},
      .subPixelPrecisionBits = 8,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 8,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = UINT16_MAX,
      .maxSamplerLodBias = KK_PVG_SAMPLER_LOD_BIAS ? 15 : 0,
      .maxSamplerAnisotropy = 16,
      .maxViewports = KK_PVG_VIEWPORTS ? KK_MAX_VIEWPORTS : 1,
      .maxViewportDimensions = {32768, 32768},
      .viewportBoundsRange = {-65536, 65536},
      .viewportSubPixelBits = 8,
      .minMemoryMapAlignment = os_page_size,
      .minTexelBufferOffsetAlignment = KK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .minUniformBufferOffsetAlignment = KK_MIN_UBO_ALIGNMENT,
      .minStorageBufferOffsetAlignment = KK_MIN_SSBO_ALIGNMENT,
      .minTexelOffset = -8,
      .maxTexelOffset = 7,
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7,
      .minInterpolationOffset = -0.5,
      .maxInterpolationOffset = 0.4375,
      .subPixelInterpolationOffsetBits = 4,
      .maxFramebufferHeight = 16384,
      .maxFramebufferWidth = 16384,
      .maxFramebufferLayers = 2048,
      .framebufferColorSampleCounts = sample_counts,
      .framebufferDepthSampleCounts = sample_counts,
#if KK_PVG && !KK_REMOTE
      /* A pass with no attachment has one sample: render 26 has no field
       * known for its default sample count. Kosmodrom's S_RENDER_BEGIN
       * carries it (samples). */
      .framebufferNoAttachmentsSampleCounts = VK_SAMPLE_COUNT_1_BIT,
#else
      .framebufferNoAttachmentsSampleCounts = sample_counts,
#endif
      .framebufferStencilSampleCounts = sample_counts,
      .maxColorAttachments = KK_MAX_RTS,
      .sampledImageColorSampleCounts = sample_counts,
      .sampledImageIntegerSampleCounts = sample_counts,
      .sampledImageDepthSampleCounts = sample_counts,
      .sampledImageStencilSampleCounts = sample_counts,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxSampleMaskWords = 1,
      /* On the pvg bridge the guest writes them, as fine as submits are:
       * bridge/pvg/mtl_command_queue.c. */
      .timestampComputeAndGraphics = true,
      .timestampPeriod = timestamp_period,
      .minAccelerationStructureScratchOffsetAlignment = 256,
      .maxGeometryCount = 1,
      .maxPrimitiveCount = 65535,
      .maxInstanceCount = 65535,
      .maxPerStageDescriptorAccelerationStructures = 16,
      .maxDescriptorSetAccelerationStructures = 16,
      .maxClipDistances = 8,
      .maxCullDistances = 8,
      .maxCombinedClipAndCullDistances = 8,
      .discreteQueuePriorities = 2,
      .pointSizeRange = {1.0f, 511.0f},
      .lineWidthRange = {1.0f, 1.0f},
      .pointSizeGranularity = 0.0625f,
      .lineWidthGranularity = 0.0f,
      .strictLines = false,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = 1,
      .optimalBufferCopyRowPitchAlignment = 1,
      .nonCoherentAtomSize = 64,

      /* Vulkan 1.0 sparse properties */
      .sparseResidencyNonResidentStrict = false,
      .sparseResidencyAlignedMipSize = false,
      .sparseResidencyStandard2DBlockShape = false,
      .sparseResidencyStandard2DMultisampleBlockShape = false,
      .sparseResidencyStandard3DBlockShape = false,

      /* Vulkan 1.1 properties */
      .subgroupSize = 32,
      .subgroupSupportedStages =
         VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
         (supported_extensions->KHR_ray_tracing_pipeline
             ? (VK_SHADER_STAGE_RAYGEN_BIT_KHR |
                VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
                VK_SHADER_STAGE_MISS_BIT_KHR |
                VK_SHADER_STAGE_INTERSECTION_BIT_KHR |
                VK_SHADER_STAGE_CALLABLE_BIT_KHR)
             : 0),
      .subgroupSupportedOperations =
         VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
         VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
         VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT |
         VK_SUBGROUP_FEATURE_ROTATE_BIT |
         VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .subgroupQuadOperationsInAllStages = true,
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY,
      .maxMultiviewViewCount = KK_MAX_MULTIVIEW_VIEW_COUNT,
      .maxMultiviewInstanceIndex = UINT32_MAX,
      .maxPerSetDescriptors = UINT32_MAX,
      .maxMemoryAllocationSize = pdev->info.max_buffer_size,

      /* Vulkan 1.2 properties */
      .supportedDepthResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT |
         VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT |
         VK_RESOLVE_MODE_CUSTOM_BIT_EXT,
      .supportedStencilResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT |
         VK_RESOLVE_MODE_MAX_BIT | VK_RESOLVE_MODE_CUSTOM_BIT_EXT,
      .independentResolveNone = true,
      .independentResolve = true,
      .driverID = VK_DRIVER_ID_MESA_KOSMICKRISP,
#if KK_AIR
      /* The guest's driver over Apple's paravirtualized graphics device has
       * not been run through the conformance tests. */
      .conformanceVersion = (VkConformanceVersion){0, 0, 0, 0},
#else
      .conformanceVersion = (VkConformanceVersion){1, 4, 6, 2},
#endif
      .denormBehaviorIndependence =
         keeps_denorms ? VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL
                       : VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE,
      .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE,
      .shaderSignedZeroInfNanPreserveFloat16 = true,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderSignedZeroInfNanPreserveFloat64 = false,
      .shaderDenormPreserveFloat16 = keeps_denorms,
      .shaderDenormPreserveFloat32 = keeps_denorms,
      .shaderDenormPreserveFloat64 = false,
      .shaderDenormFlushToZeroFloat16 = false,
      .shaderDenormFlushToZeroFloat32 = keeps_denorms,
      .shaderDenormFlushToZeroFloat64 = false,
      .shaderRoundingModeRTEFloat16 = true,
      .shaderRoundingModeRTEFloat32 = true,
      .shaderRoundingModeRTEFloat64 = false,
      .shaderRoundingModeRTZFloat16 = false,
      .shaderRoundingModeRTZFloat32 = false,
      .shaderRoundingModeRTZFloat64 = false,
      .maxUpdateAfterBindDescriptorsInAllPools = UINT32_MAX,
      .shaderUniformBufferArrayNonUniformIndexingNative = true,
      .shaderSampledImageArrayNonUniformIndexingNative = true,
      .shaderStorageBufferArrayNonUniformIndexingNative = true,
      .shaderStorageImageArrayNonUniformIndexingNative = true,
      .shaderInputAttachmentArrayNonUniformIndexingNative = true,
      .robustBufferAccessUpdateAfterBind = true,
      .quadDivergentImplicitLod = false,
      .maxPerStageDescriptorUpdateAfterBindSamplers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = KK_MAX_DESCRIPTORS,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments =
         KK_MAX_DESCRIPTORS,
      .maxPerStageUpdateAfterBindResources = UINT32_MAX,
      .maxDescriptorSetUpdateAfterBindSamplers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindSampledImages = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindStorageImages = KK_MAX_DESCRIPTORS,
      .maxDescriptorSetUpdateAfterBindInputAttachments = KK_MAX_DESCRIPTORS,
      .filterMinmaxSingleComponentFormats =
         supported_extensions->EXT_sampler_filter_minmax,
      .filterMinmaxImageComponentMapping =
         supported_extensions->EXT_sampler_filter_minmax,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .framebufferIntegerColorSampleCounts = sample_counts,

      /* Vulkan 1.3 properties */
      .minSubgroupSize = 32,
      .maxSubgroupSize = 32,
      .maxComputeWorkgroupSubgroups = pdev->info.max_workgroup_invocations / 32,
      .requiredSubgroupSizeStages = 0,
      .maxInlineUniformBlockSize = KK_MAX_INLINE_UNIFORM_BLOCK_SIZE,
      .maxPerStageDescriptorInlineUniformBlocks = 32,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 32,
      .maxDescriptorSetInlineUniformBlocks = 6 * 32,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 6 * 32,
      .maxInlineUniformTotalSize = 1 << 16,
      .integerDotProduct4x8BitPackedUnsignedAccelerated = false,
      .integerDotProduct4x8BitPackedSignedAccelerated = false,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = false,
      .storageTexelBufferOffsetAlignmentBytes = KK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = KK_MIN_TEXEL_BUFFER_ALIGNMENT,
      .uniformTexelBufferOffsetSingleTexelAlignment = true,
      .maxBufferSize = pdev->info.max_buffer_size,

      /* VK_KHR_push_descriptor */
      .maxPushDescriptors = KK_MAX_PUSH_DESCRIPTORS,

      /* VK_EXT_blend_operation_advanced */
      .advancedBlendMaxColorAttachments = KK_MAX_RTS,
      .advancedBlendIndependentBlend = true,
      .advancedBlendNonPremultipliedSrcColor = true,
      .advancedBlendNonPremultipliedDstColor = true,
      .advancedBlendCorrelatedOverlap = true,
      .advancedBlendAllOperations = true,

      /* VK_EXT_custom_border_color */
      .maxCustomBorderColorSamplers = max_samplers,

      /* VK_EXT_device_generated_commands. No execution sets: no stage binds
       * one, and their limits are 0. */
      .maxIndirectPipelineCount = 0,
      .maxIndirectShaderObjectCount = 0,
      .maxIndirectSequenceCount = 1u << 20,
      .maxIndirectCommandsTokenCount = 128,
      .maxIndirectCommandsTokenOffset = 2047,
      .maxIndirectCommandsIndirectStride = 2048,
      .supportedIndirectCommandsInputModes =
         VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT |
         VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT,
      .supportedIndirectCommandsShaderStages =
         VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT |
         (supported_extensions->EXT_mesh_shader
             ? VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT
             : 0),
      .supportedIndirectCommandsShaderStagesPipelineBinding = 0,
      .supportedIndirectCommandsShaderStagesShaderBinding = 0,
      .deviceGeneratedCommandsTransformFeedback = true,
      .deviceGeneratedCommandsMultiDrawIndirectCount = false,

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = false,

      /* VK_EXT_external_memory_host */
      .minImportedHostPointerAlignment = os_page_size,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibraryFastLinking = true,
      .graphicsPipelineLibraryIndependentInterpolationDecoration = true,

      /* VK_KHR_line_rasterization */
      .lineSubPixelPrecisionBits = 8,

      /* VK_KHR_maintenance5 */
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = false,
      .depthStencilSwizzleOneSupport = true,
      .polygonModePointSize = false,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,
      .nonStrictWideLinesUseParallelogram = false,

      /* VK_KHR_maintenance6 */
      .blockTexelViewCompatibleMultipleLayers = false,
      .maxCombinedImageSamplerDescriptorCount = 3,
      .fragmentShadingRateClampCombinerInputs = false, /* TODO */

      /* VK_KHR_maintenance7 */
      .robustFragmentShadingRateAttachmentAccess = false,
      .separateDepthStencilAttachmentAccess = true,
      .maxDescriptorSetTotalUniformBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetTotalStorageBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetTotalBuffersDynamic = KK_MAX_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS / 2,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic =
         KK_MAX_DYNAMIC_BUFFERS,

      /* VK_KHR_maintenance9 */
      .image2DViewOf3DSparse = false,
      .defaultVertexAttributeValue =
         VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ONE_KHR,

      /* VK_KHR_maintenance10 */
      .rgba4OpaqueBlackSwizzled = false,
      .resolveSrgbFormatAppliesTransferFunction = true,
      .resolveSrgbFormatSupportsTransferFunctionControl = true,

      /* VK_EXT_legacy_vertex_attributes */
      .nativeUnalignedPerformance = true,

      /* VK_EXT_map_memory_placed */
      .minPlacedMemoryMapAlignment = os_page_size,

      /* VK_EXT_multi_draw */
      .maxMultiDrawCount = UINT32_MAX,

      /* VK_EXT_nested_command_buffer */
      .maxCommandBufferNestingLevel = UINT32_MAX,

      /* VK_EXT_pipeline_robustness */
      .defaultRobustnessStorageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessUniformBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessVertexInputs =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessImages =
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,

      /* VK_EXT_physical_device_drm gets populated later */

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = true,

      /* VK_KHR_robustness2 */
      .robustStorageBufferAccessSizeAlignment = KK_SSBO_BOUNDS_CHECK_ALIGNMENT,
      .robustUniformBufferAccessSizeAlignment = KK_MIN_UBO_ALIGNMENT,

      /* VK_EXT_conservative_rasterization */
      .primitiveOverestimationSize = 1.0f / 64.0f, /* kk_conservative.cl */
      .maxExtraPrimitiveOverestimationSize = 0.0f,
      .extraPrimitiveOverestimationSizeGranularity = 0.0f,
      .primitiveUnderestimation = false,
      .conservativePointAndLineRasterization = false,
      .degenerateTrianglesRasterized = false,
      .degenerateLinesRasterized = false,
      .fullyCoveredFragmentShaderInputVariable = false,
      .conservativeRasterizationPostDepthCoverage = false,

      /* VK_EXT_sample_locations */
      /* Metal does not support sample positions for single sample */
      .sampleLocationSampleCounts = sample_counts & ~VK_SAMPLE_COUNT_1_BIT,
      .maxSampleLocationGridSize = (VkExtent2D){1, 1},
      .sampleLocationCoordinateRange[0] = KK_MIN_SAMPLE_LOCATION,
      .sampleLocationCoordinateRange[1] = KK_MAX_SAMPLE_LOCATION,
      .sampleLocationSubPixelBits = 4,
      .variableSampleLocations = true,

      /* VK_EXT_shader_object */
      .shaderBinaryVersion = 0,

      /* VK_EXT_transform_feedback */
      .maxTransformFeedbackStreams = 4,
      .maxTransformFeedbackBuffers = 4,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = 2048,
      .maxTransformFeedbackBufferDataSize = 512,
      .maxTransformFeedbackBufferDataStride = 2048,
      .transformFeedbackQueries = true,
      .transformFeedbackStreamsLinesTriangles = false,
      .transformFeedbackRasterizationStreamSelect = true,
      .transformFeedbackDraw = true,

      /* VK_KHR_vertex_attribute_divisor */
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,

      /* VK_KHR_fragment_shader_barycentric */
      .triStripVertexOrderIndependentOfProvokingVertex = false,

#if KK_RAY_QUERY && KK_AIR
      /* VK_KHR_ray_tracing_pipeline */
      .shaderGroupHandleSize = KK_RT_HANDLE_SIZE,
      .maxRayRecursionDepth = KK_RT_MAX_RECURSION_DEPTH,
      .maxShaderGroupStride = KK_RT_MAX_SHADER_GROUP_STRIDE,
      .shaderGroupBaseAlignment = KK_RT_HANDLE_BASE_ALIGN,
      .shaderGroupHandleCaptureReplaySize = 0,
      .maxRayDispatchInvocationCount = (1u << 30),
      .shaderGroupHandleAlignment = KK_RT_HANDLE_ALIGN,
      .maxRayHitAttributeSize = KK_RT_MAX_HIT_ATTRIB_SIZE,
#endif
   };

   char gpu_name[256u];
   mtl_device_get_name(pdev->mtl_dev_handle, gpu_name);
   snprintf(properties->deviceName, sizeof(properties->deviceName), "%s",
            gpu_name);

   /* Not sure if there are layout specific things, so for now just reporting
    * all layouts from extensions.
    */
   static const VkImageLayout supported_layouts[] = {
      VK_IMAGE_LAYOUT_GENERAL, /* this one is required by spec */
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_IMAGE_LAYOUT_PREINITIALIZED,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT,
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
   };

   properties->pCopySrcLayouts = (VkImageLayout *)supported_layouts;
   properties->copySrcLayoutCount = ARRAY_SIZE(supported_layouts);
   properties->pCopyDstLayouts = (VkImageLayout *)supported_layouts;
   properties->copyDstLayoutCount = ARRAY_SIZE(supported_layouts);

   STATIC_ASSERT(sizeof(instance->driver_build_sha) >= VK_UUID_SIZE);
   memcpy(properties->optimalTilingLayoutUUID, instance->driver_build_sha,
          VK_UUID_SIZE);

   /* We're a UMR so we can always map every kind of memory */
   properties->identicalMemoryTypeRequirements = true;

   /* VK_EXT_shader_module_identifier */
   STATIC_ASSERT(sizeof(vk_shaderModuleIdentifierAlgorithmUUID) ==
                 sizeof(properties->shaderModuleIdentifierAlgorithmUUID));
   memcpy(properties->shaderModuleIdentifierAlgorithmUUID,
          vk_shaderModuleIdentifierAlgorithmUUID,
          sizeof(properties->shaderModuleIdentifierAlgorithmUUID));

   const struct {
      uint64_t registry_id;
      uint64_t pad;
   } dev_uuid = {
      .registry_id = mtl_device_get_registry_id(pdev->mtl_dev_handle),
   };
   STATIC_ASSERT(sizeof(dev_uuid) == VK_UUID_SIZE);
   memcpy(properties->deviceUUID, &dev_uuid, VK_UUID_SIZE);
   STATIC_ASSERT(sizeof(instance->driver_build_sha) >= VK_UUID_SIZE);
   memcpy(properties->driverUUID, instance->driver_build_sha, VK_UUID_SIZE);

#if KK_RAY_QUERY
   kk_as_get_properties(pdev->mtl_dev_handle, properties);
#endif

   snprintf(properties->driverName, VK_MAX_DRIVER_NAME_SIZE, "KosmicKrisp");
   snprintf(properties->driverInfo, VK_MAX_DRIVER_INFO_SIZE,
            "Mesa " PACKAGE_VERSION MESA_GIT_SHA1);
}

static void
kk_physical_device_init_pipeline_cache(struct kk_physical_device *pdev)
{
   struct kk_instance *instance = kk_physical_device_instance(pdev);

   blake3_hasher blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

   _mesa_blake3_update(&blake3_ctx, instance->driver_build_sha,
                       sizeof(instance->driver_build_sha));

   _mesa_blake3_update(&blake3_ctx,
                       &instance->drirc.misc.position_always_invariant,
                       sizeof(instance->drirc.misc.position_always_invariant));

   /* Older shaders ask a tiled image itself for residency codes, which can fault
    * the GPU: never one of those, whatever the build says of itself. */
   static const char residency[] = "residency-of-what-is-only-read-v2";
   _mesa_blake3_update(&blake3_ctx, residency, sizeof(residency));

#if KK_AIR
   /* KK_AIR_CONSTANTS=0 writes other code for the same shader, and has to
    * get it from a cache that was filled without the switch too. */
   const uint8_t air_constants = kk_air_constants_as_array();
   _mesa_blake3_update(&blake3_ctx, &air_constants, sizeof(air_constants));
   const uint32_t lock_bytes = kk_air_atomic64_lock_bytes();
   if (lock_bytes) {
      _mesa_blake3_update(&blake3_ctx, &lock_bytes, sizeof(lock_bytes));
      const char tag[] = "atomic64-local-fifo-xy-v1";
      _mesa_blake3_update(&blake3_ctx, tag, sizeof(tag));
   }
   if (kk_air_r64_images()) {
      const uint32_t image_formats[] = {VK_FORMAT_R64_UINT, VK_FORMAT_R64_SINT};
      _mesa_blake3_update(&blake3_ctx, image_formats, sizeof(image_formats));
      if (kk_air_sparse_r64_images())
         _mesa_blake3_update(&blake3_ctx, "sparse-r64-slices", sizeof("sparse-r64-slices"));
      if (kk_air_sparse_r64_residency())
         _mesa_blake3_update(&blake3_ctx, "tiled-r64-map-v1", sizeof("tiled-r64-map-v1"));
   }
   if (kk_air_rate_probe()) {
      const char tag[] = "primitive-rate-probe-4";
      _mesa_blake3_update(&blake3_ctx, tag, sizeof(tag));
   }
#endif

   /* What else a shader's code depends on that no shader's key holds. It
    * did not matter while a cache lived as long as the process; a cache on
    * disk outlives the environment and the Mac it was filled on. */
   const uint64_t compiler_flags[] = {
      pdev->info.gpu_apple_family,
      pdev->settings.disabled_workarounds,
      (KK_DEBUG(FORCE_ROBUSTNESS) ? BITFIELD64_BIT(0) : 0) |
         (KK_REMOTE && KK_EXPERIMENTAL(PRECISE_BILINEAR) ? BITFIELD64_BIT(1) : 0) |
         (kk_pipeline_statistics(&pdev->info) ? BITFIELD64_BIT(2) : 0),
#if KK_RAY_QUERY
      (pdev->vk.supported_extensions.KHR_ray_query ? BITFIELD64_BIT(0) : 0) |
         (kk_has_rt_v2(pdev->mtl_dev_handle) ? BITFIELD64_BIT(1) : 0) |
         (kk_has_rt_render(pdev->mtl_dev_handle) ? BITFIELD64_BIT(2) : 0) |
         (pdev->vk.supported_extensions.KHR_ray_tracing_position_fetch
             ? BITFIELD64_BIT(3)
             : 0) |
         (pdev->vk.supported_extensions.KHR_ray_tracing_pipeline
             ? BITFIELD64_BIT(4)
             : 0) |
         ((uint64_t)KK_QUERY_SBT_OFFSET << 16),
#endif
   };
   _mesa_blake3_update(&blake3_ctx, compiler_flags, sizeof(compiler_flags));

   unsigned char blake3[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&blake3_ctx, blake3);

   STATIC_ASSERT(BLAKE3_KEY_LEN >= VK_UUID_SIZE);
   memcpy(pdev->vk.properties.pipelineCacheUUID, blake3, VK_UUID_SIZE);
   memcpy(pdev->vk.properties.shaderBinaryUUID, blake3, VK_UUID_SIZE);

#ifdef ENABLE_SHADER_CACHE
   /* Shaders kept on disk, as nvk_physical_device.c keeps them: the common
    * pipeline cache puts what kk_shader.c serializes there and looks there
    * for what it does not hold. The driver's build id is in the key, and
    * with it the compiler's, which is linked in. MESA_SHADER_CACHE_DISABLE=1
    * is the switch: disk_cache_create() then makes none.
    *
    * A shader found there is not compiled, so MESA_KK_DEBUG=nir or msl would
    * have nothing to print for it: with either there is no cache. */
   if (KK_DEBUG(NIR) || KK_DEBUG(MSL))
      return;

   char driver_id[BLAKE3_HEX_LEN];
   _mesa_blake3_format(driver_id, blake3);

   pdev->vk.disk_cache = disk_cache_create("kosmickrisp", driver_id, 0);
#endif
}

static void
kk_physical_device_free_disk_cache(struct kk_physical_device *pdev)
{
#ifdef ENABLE_SHADER_CACHE
   if (pdev->vk.disk_cache) {
      disk_cache_destroy(pdev->vk.disk_cache);
      pdev->vk.disk_cache = NULL;
   }
#else
   assert(pdev->vk.disk_cache == NULL);
#endif
}

#if KK_GUEST_HEAP
/* What a Linux guest's program is told of the heap.
 *
 * The device's limit is the task (the recommended working set), but every
 * byte of a buffer object is a page of the guest's own memory, which the
 * kernel driver holds from the object's making to its end: the host maps it
 * by its address, so it is neither swapped nor given back under pressure,
 * and a texture's bytes are held a second time by the host. A game told of
 * a 4 GiB heap in a guest of 8 GiB filled it and was killed by the guest's
 * kernel, its own memory having nowhere left to go.
 *
 * So the heap is a quarter of the guest's memory, never less than 256 MiB
 * and never more than the task: a game's own memory is as a rule larger
 * than what it gives the GPU, a desktop and a launcher run beside it, and
 * what is left has to hold the swap too, which on a guest is mostly
 * compressed memory. The budget is half of what this device holds and what
 * the guest could give now, taken together, under the heap. Taking the half
 * of the sum, and not of what is free, keeps the budget where it was while
 * the program fills it (each byte it takes is one less free), and lets it
 * fall when the guest's memory goes elsewhere. The refusal near the task's
 * end (KK_WORKAROUND_20) stays on the task: what is told is not a wall.
 *
 * KK_PVG_HEAP_MB=N says the heap's size by hand, in MiB, and the budget is
 * then Mesa's own under it (nine tenths of what is free); KK_PVG_HEAP_MB=0
 * is the whole task, as it was before there was a rule.
 *
 * Kosmodrom's bridge has the same rule since a game filled a guest there
 * too. Its memory with pages is regions, pages of the guest's memory that
 * the kernel driver holds as long as the region lives, and its task is the
 * Mac's working set, of which the guest itself is a part: told as the heap,
 * it was more than the guest has (11.84 GiB to a guest of 10). What this
 * process holds of the heap is there the bytes of its own regions' heaps
 * (mtl_device_paged_allocated_size): the bridge's figure of what is
 * allocated is the Mac's, of every process together.
 *
 * A host may offer a window of its own memory for regions
 * (KOSM_FEATURE_HOSTMEM_BAR). It raises the heap where it is larger than the
 * guest's rule gives, and never lowers it: told as the whole heap, a window
 * of 2 GiB left a game in a guest of 16 with half of what it had been told
 * before, also where the kernel driver does not know the window. The budget
 * does not count on the window: the kernel driver may not use it, and does
 * not say how much of it other processes hold. Nor is the budget more than
 * the Mac has room for. The arithmetic is in kk_guest_heap.h. */
static void
kk_guest_heap(struct kk_physical_device *pdev)
{
   const uint64_t task_B =
      mtl_device_recommended_max_working_set_size(pdev->mtl_dev_handle);
   const uint64_t hostmem_B =
      mtl_device_hostmem_bytes(pdev->mtl_dev_handle);
   uint64_t heap_B = task_B, total_B;
   bool by_rule = false;

   const char *by_hand = getenv("KK_PVG_HEAP_MB");
   if (by_hand && *by_hand) {
      const uint64_t mib = strtoull(by_hand, NULL, 10);
      if (mib)
         heap_B = MIN2(mib << 20, task_B);
   } else if (os_get_total_physical_memory(&total_B)) {
      heap_B = kk_guest_heap_size(total_B, hostmem_B, task_B);
      by_rule = true;
   }

   pdev->guest_heap_B = heap_B;
   pdev->guest_heap_by_rule = by_rule;
}
#endif

static uint64_t
kk_get_sysmem_heap_size(struct kk_physical_device *pdev)
{
#if KK_GUEST_HEAP
   if (pdev->guest_heap_B == 0)
      kk_guest_heap(pdev);
   return pdev->guest_heap_B;
#else
   return mtl_device_sysmem_heap_size(pdev->mtl_dev_handle);
#endif
}

static uint64_t
kk_get_sysmem_heap_used(struct kk_physical_device *pdev)
{
   /* From the Vulkan 1.3.278 spec:
    *
    *    "heapUsage is an array of VK_MAX_MEMORY_HEAPS VkDeviceSize
    *    values in which memory usages are returned, with one element
    *    for each memory heap. A heap’s usage is an estimate of how
    *    much memory the process is currently using in that heap."
    *
    * From Metal documentation for currentAllocatedSize:
    *
    *     The total amount of memory, in bytes, the GPU device is using for all
    *     of its resources.
    *
    * We can trivially report estimated heap usage using Metal's reported
    * allocated size
    */
#if KK_GUEST_HEAP && KK_REMOTE
   /* Kosmodrom: the figure below is the Mac's, of all processes and with
    * their private memory in it. This process's own, see kk_guest_heap. */
   return mtl_device_paged_allocated_size(pdev->mtl_dev_handle);
#endif
   uint64_t used = mtl_device_current_allocated_size(pdev->mtl_dev_handle);
#if KK_PVG
   if (mtl_device_has_pageless_heaps(pdev->mtl_dev_handle)) {
      uint64_t pageless = mtl_device_pageless_allocated_size(pdev->mtl_dev_handle);
      used = used > pageless ? used - pageless : 0;
   }
#endif
   return used;
}

static uint64_t
kk_get_sysmem_heap_budget(struct kk_physical_device *pdev)
{
   uint64_t heap_size = kk_get_sysmem_heap_size(pdev);
   uint64_t used = kk_get_sysmem_heap_used(pdev);

#if KK_GUEST_HEAP
   /* The guest's rule, see kk_guest_heap. */
   uint64_t free_B;
   if (pdev->guest_heap_by_rule && os_get_available_system_memory(&free_B)) {
      const uint64_t limit =
         (mtl_device_recommended_max_working_set_size(pdev->mtl_dev_handle) /
          100) * 95;
      const uint64_t held = kk_device_memory_held(pdev->mtl_dev_handle);
      return kk_guest_heap_budget(heap_size, used, free_B,
                                  held < limit ? limit - held : 0);
   }
#endif

   /* Budget is calculated using the default Mesa logic, based on available
    * system memory. Available memory is reduced to 90% to avoid thrashing. */
   const float available_percent = 0.9f;
   return vk_physical_device_heap_budget_from_system(
      &pdev->vk, available_percent, heap_size, used);
}

#if KK_PVG
/*
 * Where the bridge has heaps without pages (mtl_device_has_pageless_heaps:
 * Kosmodrom's bridge/remote always, bridge/pvg with KK_PVG_TEXTURE_PAGES=1
 * on Linux): a second heap, of memory
 * without pages, and a memory type of it that no program can map. A
 * texture's content is the host's (mtl_new_heap_pageless), so guest pages
 * under it would be held for nothing, and a game's textures would weigh on
 * the guest and on the Mac at once. An image in optimal tiling that neither leaves the
 * device nor is a window system's takes this type and no other; every other
 * image takes the other type and never this one
 * (kk_get_image_memory_requirements).
 *
 * A buffer may take either type. A program that looks for "video memory"
 * finds this type, the first that is device-local, and makes its pools of
 * it for all it has, buffers too (Counter-Strike 2 does, and ended with "out
 * of video and system memory" while a buffer could not take the type). A
 * buffer bound to such memory gets pages of its own, apart from the memory
 * it was bound to (kk_buffer.c, kk_buffer_take_pages), so the textures
 * beside it in the same memory still have none. KK_PVG_TEXTURE_HEAP_BUFFERS=0
 * takes that back: buffers then never take this type.
 *
 * What it is told as: the textures of this heap weigh on the Mac alone,
 * whose memory a guest cannot see. All a guest knows of the Mac is its own
 * size, a part of the Mac's. So this heap is told as large as the heap of
 * guest pages (kk_get_sysmem_heap_size): a program that keeps to what it is told then has no more textures on the
 * host than it could have before there was such memory, and the Mac no more
 * to carry. KK_PVG_TEXTURE_HEAP_MB=N says it by hand, in MiB. Where
 * memory of it is refused is in kk_alloc_bo_pageless.
 *
 * With Kosmodrom a guest does know one thing more of the Mac: the task is
 * the Mac's working set, what Metal says that Mac should hold. This heap's
 * memory is the Mac's alone, textures and buffers the helper places, and
 * the guest's own memory lies in the same Mac. So the heap is told as what
 * the working set has beyond the guest's whole memory, and never less than
 * the heap of guest pages, which is what the PVG bridge tells: 2.4 GiB to a
 * guest of 10 GiB on a Mac whose working set is 11.84 GiB, 4.1 GiB to one
 * of 8. A window of the host's memory (kk_guest_heap) is the Mac's too and
 * comes off as the guest's memory does. Before, the heap was told as the
 * working set itself, 11.84 GiB to either, and a game laid its textures out
 * for that. KK_PVG_HEAP_MB=0 tells both heaps as the working set again.
 *
 * The budget is the heap, as long as the Mac has room for it: no more than
 * what this process holds and what kk_alloc_bo_pageless would still give.
 * A budget is the whole a process may hold, what it holds already included
 * (VK_EXT_memory_budget); it was told as what is left, so it fell as a
 * program filled the heap and met the usage at half of it.
 */
static uint64_t
kk_get_texture_heap_size(struct kk_physical_device *pdev)
{
   if (pdev->texture_heap_B == 0) {
      const uint64_t task_B =
         mtl_device_recommended_max_working_set_size(pdev->mtl_dev_handle);
      const char *by_hand = getenv("KK_PVG_TEXTURE_HEAP_MB");
      const uint64_t mib = by_hand ? strtoull(by_hand, NULL, 10) : 0;
#ifdef _WIN32
#ifndef _WIN64
      const uint64_t win_cap = 2048ull << 20;
#else
      const uint64_t win_cap = 4096ull << 20;
#endif
      pdev->texture_heap_B =
         mib ? MIN2(mib << 20, task_B) : MIN2(task_B, win_cap);
#else
      uint64_t heap_B = kk_get_sysmem_heap_size(pdev);
#if KK_REMOTE
      uint64_t total_B;
      if (pdev->guest_heap_by_rule && os_get_total_physical_memory(&total_B))
         heap_B = kk_guest_texture_heap_size(
            heap_B, total_B, mtl_device_hostmem_bytes(pdev->mtl_dev_handle),
            task_B);
#endif
      pdev->texture_heap_B = mib ? MIN2(mib << 20, task_B) : heap_B;
#endif
   }
   return pdev->texture_heap_B;
}

static uint64_t
kk_get_texture_heap_used(struct kk_physical_device *pdev)
{
   return mtl_device_pageless_allocated_size(pdev->mtl_dev_handle);
}

static uint64_t
kk_get_texture_heap_budget(struct kk_physical_device *pdev)
{
   const uint64_t size = kk_get_texture_heap_size(pdev);
   const uint64_t used = kk_get_texture_heap_used(pdev);
   const uint64_t limit =
      (mtl_device_recommended_max_working_set_size(pdev->mtl_dev_handle) /
       100) * 95;
   const uint64_t held = kk_device_memory_held(pdev->mtl_dev_handle);
   const uint64_t room = held < limit ? limit - held : 0;
   /* A budget is never zero. */
   return MAX2(MIN2(size, used + room), 1ull << 20);
}
#endif

static void
get_metal_limits(struct kk_physical_device *pdev)
{
   struct mtl_size workgroup_size =
      mtl_device_max_threads_per_threadgroup(pdev->mtl_dev_handle);
   pdev->info.max_workgroup_count[0] = workgroup_size.x;
   pdev->info.max_workgroup_count[1] = workgroup_size.y;
   pdev->info.max_workgroup_count[2] = workgroup_size.z;
   pdev->info.max_workgroup_invocations =
      MAX3(workgroup_size.x, workgroup_size.y, workgroup_size.z);

   pdev->info.max_compute_shared_memory_size =
      mtl_device_max_threadgroup_memory_length(pdev->mtl_dev_handle);
   pdev->info.max_buffer_size =
      mtl_device_max_buffer_length(pdev->mtl_dev_handle);
   pdev->info.max_sampler_count =
      mtl_device_max_argument_buffer_sampler_count(pdev->mtl_dev_handle);
   pdev->info.supports_bc_texture_compression =
      mtl_device_supports_bc_texture_compression(pdev->mtl_dev_handle);
   pdev->info.supports_32_bit_float_filtering =
      mtl_device_supports_32_bit_float_filtering(pdev->mtl_dev_handle);
   pdev->info.gpu_apple_family =
      mtl_device_get_gpu_apple_family(pdev->mtl_dev_handle);
#if KK_REMOTE
   pdev->info.bridge_depth_bounds =
      mtl_device_takes_depth_bounds(pdev->mtl_dev_handle);
   pdev->info.supports_etc2_texture_compression =
      mtl_device_supports_etc2_texture_compression(pdev->mtl_dev_handle);
   pdev->info.supports_astc_texture_compression =
      mtl_device_supports_astc_texture_compression(pdev->mtl_dev_handle);
#else
   pdev->info.bridge_depth_bounds = !KK_PVG;
   pdev->info.supports_etc2_texture_compression = !KK_PVG;
   pdev->info.supports_astc_texture_compression = !KK_PVG;
#endif

   /* Determine the supported MSL version based on the OS. The version used to
    * compile determines what features are available. */
   if (ns_is_os_version_at_least(27, 0, 0))
      pdev->info.msl_version = MTL_LANGUAGE_VERSION_4_1;
   else
      pdev->info.msl_version = MTL_LANGUAGE_VERSION_4_0;

   /* See Metal Feature Set Tables. Note that for certain MSAA sample counts the
    * tile size will actually be restricted to a width and/or height of 16, but
    * we typically don't know the actual sample count when querying granularity
    * or checking render area alignment. Use 32x32 always as a best effort
    * optimal rendering area, which will also ensure proper alignment for 16
    * wide/tall tiles chosen by Metal. */
   pdev->info.rendering_tile_width = 32;
   pdev->info.rendering_tile_height = 32;

   pdev->info.supported_sample_counts = VK_SAMPLE_COUNT_1_BIT;
   for (uint32_t sample_count = VK_SAMPLE_COUNT_2_BIT;
        sample_count <= VK_SAMPLE_COUNT_8_BIT; sample_count <<= 1) {
      if (mtl_device_supports_sample_count(pdev->mtl_dev_handle, sample_count))
         pdev->info.supported_sample_counts |= sample_count;
   }
   assert(pdev->info.supported_sample_counts <= (KK_MAX_SAMPLES << 1) - 1);
}

static void
kk_parse_environment_options(struct kk_physical_device *pdev)
{
   struct kk_env_settings *settings = &pdev->settings;

   settings->gpu_capture_enabled =
      debug_get_bool_option("MESA_KK_GPU_CAPTURE", false);

   if (settings->gpu_capture_enabled) {
      settings->gpu_capture_dir =
         debug_get_option("MESA_KK_GPU_CAPTURE_DIRECTORY", NULL);

      settings->gpu_capture_immediately =
         debug_get_bool_option("MESA_KK_GPU_CAPTURE_IMMEDIATELY", false);
   }

   const char *list = debug_get_option("MESA_KK_DISABLE_WORKAROUNDS", "");
   const char *all_workarounds = "all";
   const size_t all_len = strlen(all_workarounds);
   for (unsigned n; n = strcspn(list, ","), *list; list += MAX2(1, n)) {
      if (n == all_len && !strncmp(list, all_workarounds, n)) {
         settings->disabled_workarounds = UINT64_MAX;
         return;
      }

      int index = atoi(list);
      settings->disabled_workarounds |= BITFIELD64_BIT(index);
   }

   /* No longer needed workarounds (to be deleted in code eventually) */
   settings->disabled_workarounds |= BITFIELD64_BIT(17);

   /* Workarounds resolved on macOS 27 */
   if (ns_is_os_version_at_least(27, 0, 0)) {
      /* 1-6 */
      settings->disabled_workarounds |= BITFIELD64_MASK(7);

      settings->disabled_workarounds |= BITFIELD64_BIT(8);
      settings->disabled_workarounds |= BITFIELD64_BIT(11);
      settings->disabled_workarounds |= BITFIELD64_BIT(12);
      settings->disabled_workarounds |= BITFIELD64_BIT(18);
      settings->disabled_workarounds |= BITFIELD64_BIT(20);
   }
   /* Keep the compiler loop guard for M5 and later (reconvergence). */
   if (pdev->info.gpu_apple_family >= 10) {
      settings->disabled_workarounds &= ~BITFIELD64_BIT(2);
   }
   /* Only M5 clamps out-of-range texture read LODs. On M6 (Apple11,
    * macOS 27.3.1), compute and fragment reads returned zero for 2D,
    * 2D array, 3D and cube textures with constant and variable LODs. */
   if (pdev->info.gpu_apple_family != 10) {
      settings->disabled_workarounds |= BITFIELD64_BIT(16);
   }
   /* M3+ only workarounds */
   if (pdev->info.gpu_apple_family < 9) {
      settings->disabled_workarounds |= BITFIELD64_BIT(18);
   }
   if (pdev->info.gpu_apple_family >= 9) {
      settings->disabled_workarounds |= BITFIELD64_BIT(10);
      settings->disabled_workarounds |= BITFIELD64_BIT(19);
   }

   /* Workarounds forced on whatever the GPU or the OS, to test a path this
    * Mac does not take (e.g. 19, M1/M2 only, on an M5). */
   list = debug_get_option("MESA_KK_FORCE_WORKAROUNDS", "");
   for (unsigned n; n = strcspn(list, ","), *list; list += MAX2(1, n)) {
      int index = atoi(list);
      if (index >= 0 && index < 64)
         settings->disabled_workarounds &= ~BITFIELD64_BIT(index);
   }
}

#if KK_PVG && defined(VK_USE_PLATFORM_DISPLAY_KHR)
/* The card node whose driver is pvg: the display's file. The bridge draws
 * through the render node; the window system shows through this one. */
static int
kk_open_pvg_card(void)
{
   const char *path = getenv("KK_PVG_CARD");
   if (path)
      return open(path, O_RDWR | O_CLOEXEC);

   for (int minor = 0; minor < 16; minor++) {
      char name[64];
      snprintf(name, sizeof(name), "/dev/dri/card%d", minor);
      int fd = open(name, O_RDWR | O_CLOEXEC);
      if (fd < 0)
         continue;
      drmVersionPtr version = drmGetVersion(fd);
      bool pvg = version && version->name && strcmp(version->name, "pvg") == 0;
      drmFreeVersion(version);
      if (pvg)
         return fd;
      close(fd);
   }
   return -1;
}
#endif

#if KK_PVG && !defined(_WIN32)
/* VK_EXT_physical_device_drm: the numbers of the render node the bridge
 * draws through, and of the card node of the same device. */
static void
kk_get_drm_properties(struct kk_physical_device *pdev,
                      struct vk_properties *properties)
{
   int fd = mtl_device_get_drm_fd(pdev->mtl_dev_handle);
   struct stat st;
   if (fd < 0 || fstat(fd, &st) != 0 || !S_ISCHR(st.st_mode))
      return;
   properties->drmHasRender = true;
   properties->drmRenderMajor = major(st.st_rdev);
   properties->drmRenderMinor = minor(st.st_rdev);

   drmDevicePtr device = NULL;
   if (drmGetDevice2(fd, 0, &device) != 0)
      return;
   if ((device->available_nodes & (1 << DRM_NODE_PRIMARY)) &&
       stat(device->nodes[DRM_NODE_PRIMARY], &st) == 0 && S_ISCHR(st.st_mode)) {
      properties->drmHasPrimary = true;
      properties->drmPrimaryMajor = major(st.st_rdev);
      properties->drmPrimaryMinor = minor(st.st_rdev);
   }
   drmFreeDevice(&device);
}
#endif

#if KK_REMOTE && !defined(_WIN32)
static uint64_t
kk_sparse_budget(struct kk_physical_device *pdev)
{
   return KOSM_SPARSE_HEAP_BYTES;
}

static uint64_t
kk_sparse_used(struct kk_physical_device *pdev)
{
   return kosm_sparse_used(pdev->mtl_dev_handle);
}
#endif

VkResult
kk_enumerate_physical_devices(struct vk_instance *_instance)
{
   struct kk_instance *instance = (struct kk_instance *)_instance;
   VkResult result;

   struct kk_physical_device *pdev =
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);

   if (pdev == NULL) {
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pdev->master_fd = -1;
   pdev->mtl_dev_handle = mtl_device_create();
   if (!pdev->mtl_dev_handle) {
      result = VK_SUCCESS;
      goto fail_alloc;
   }
#if KK_REMOTE
   simple_mtx_init(&pdev->mtl_lock, mtx_plain);
#endif
   get_metal_limits(pdev);
   kk_parse_environment_options(pdev);

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &kk_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);

   struct vk_device_extension_table supported_extensions;
   kk_get_device_extensions(instance, pdev, &supported_extensions);

   struct vk_features supported_features;
   kk_get_device_features(&pdev->info, instance, &supported_extensions,
                          &supported_features);

   struct vk_properties properties;
   kk_get_device_properties(pdev, instance, &supported_extensions, &properties);

#if KK_REMOTE
#if !defined(_WIN32)
   const bool pages = kosm_sparse_supported(pdev->mtl_dev_handle);
#else
   const bool pages = false;
#endif
   /* Its memory is that without pages. */
   pdev->tiled = !pages && mtl_device_has_pageless_heaps(pdev->mtl_dev_handle) &&
                 kk_tiled_offer(pdev, &supported_features, &properties);
   /* A pass may have what the pipeline does not name, and that stays. */
   pdev->write_masks = kosm_device_supports_write_masks(pdev->mtl_dev_handle);
   if (!pdev->write_masks) {
      supported_extensions.EXT_dynamic_rendering_unused_attachments = false;
      supported_features.dynamicRenderingUnusedAttachments = false;
   }
#endif
#if KK_REMOTE && !defined(_WIN32)
   if (pages) {
      supported_features.sparseBinding = true;
      supported_features.sparseResidencyBuffer = true;
#if KK_SPARSE_R64
      if (supported_features.shaderImageInt64Atomics && kk_air_sparse_r64_residency()) {
         supported_features.sparseResidencyImage2D = true;
         supported_features.sparseResidencyImage3D = true;
         supported_features.sparseImageInt64Atomics = true;
      }
#endif
      properties.sparseAddressSpaceSize = pdev->info.max_buffer_size;
   }
#endif

   pdev->queue_families[pdev->queue_family_count++] = (struct kk_queue_family){
      .queue_flags =
         VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT |
         (supported_features.sparseBinding ? VK_QUEUE_SPARSE_BINDING_BIT : 0),
      .queue_count = 1,
   };
#if KK_REMOTE
   const struct kosm_device *kosm = (const struct kosm_device *)pdev->mtl_dev_handle;
   if (kosm->k.queues >= 2) {
      pdev->queue_families[pdev->queue_family_count++] = (struct kk_queue_family){
         .queue_flags = VK_QUEUE_TRANSFER_BIT,
         .queue_count = 1,
      };
   }
#endif
   assert(pdev->queue_family_count <= ARRAY_SIZE(pdev->queue_families));

   properties.apiVersion = kk_get_vk_version(pdev, &supported_features);
   properties.drmHasRender = false;
#if KK_PVG && !defined(_WIN32)
   kk_get_drm_properties(pdev, &properties);
#elif KK_PVG && defined(_WIN32)
   uint8_t luid[VK_LUID_SIZE] = {0};
   if (mtl_device_get_luid(pdev->mtl_dev_handle, luid)) {
      memcpy(properties.deviceLUID, luid, VK_LUID_SIZE);
      properties.deviceLUIDValid = true;
      properties.deviceNodeMask = 1;
   }
#endif

   result = vk_physical_device_init(&pdev->vk, &instance->vk,
                                    &supported_extensions, &supported_features,
                                    &properties, &dispatch_table);
   if (result != VK_SUCCESS)
      goto fail_mtl_dev;

   kk_physical_device_init_pipeline_cache(pdev);

   uint64_t sysmem_size_B = kk_get_sysmem_heap_size(pdev);
   if (sysmem_size_B == 0) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to query total system memory");
      goto fail_disk_cache;
   }

   uint32_t sysmem_heap_idx = pdev->mem_heap_count++;
   pdev->mem_heaps[sysmem_heap_idx] = (struct kk_memory_heap){
      .size = sysmem_size_B,
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      .budget = kk_get_sysmem_heap_budget,
      .used = kk_get_sysmem_heap_used,
   };

#if KK_PVG
   /* Memory without pages, see kk_get_texture_heap_size. Its type comes
    * first: a type whose properties are a part of another's has the lower
    * index (Vulkan's order of memory types). */
   if (mtl_device_has_pageless_heaps(pdev->mtl_dev_handle)) {
      uint32_t texture_heap_idx = pdev->mem_heap_count++;
      pdev->mem_heaps[texture_heap_idx] = (struct kk_memory_heap){
         .size = kk_get_texture_heap_size(pdev),
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
         .budget = kk_get_texture_heap_budget,
         .used = kk_get_texture_heap_used,
      };
      pdev->pageless_types = BITFIELD_BIT(pdev->mem_type_count);
      const char *buffers = getenv("KK_PVG_TEXTURE_HEAP_BUFFERS");
      pdev->pageless_buffers = !(buffers && strcmp(buffers, "0") == 0);
      pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
         .heapIndex = texture_heap_idx,
      };
   }
#endif

#if KK_REMOTE && !defined(_WIN32)
   if (supported_features.sparseBinding && !pdev->tiled) {
      uint32_t idx = pdev->mem_heap_count++;
      pdev->mem_heaps[idx] = (struct kk_memory_heap){
         .size = KOSM_SPARSE_HEAP_BYTES,
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
         .budget = kk_sparse_budget,
         .used = kk_sparse_used,
      };
      pdev->sparse_types = BITFIELD_BIT(pdev->mem_type_count);
      pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, .heapIndex = idx,
      };
   }
#endif

   VkMemoryPropertyFlags sys_flags =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
#if defined(_WIN32) && !defined(_WIN64)
   if (pdev->pageless_types)
      sys_flags &= ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
#endif
   pdev->mem_types[pdev->mem_type_count++] = (VkMemoryType){
      .propertyFlags = sys_flags,
      .heapIndex = sysmem_heap_idx,
   };

   assert(pdev->mem_heap_count <= ARRAY_SIZE(pdev->mem_heaps));
   assert(pdev->mem_type_count <= ARRAY_SIZE(pdev->mem_types));

   pdev->sync_binary_type = vk_sync_binary_get_type(&kk_sync_type);
#if KK_PVG && !defined(_WIN32)
   /* The emulated binary payloads wait on the CPU and say they export a
    * sync file, as -1, and take none in. A payload shared as SYNC_FD is a
    * sync_file of the kernel driver instead, of the type after them. */
   pdev->sync_binary_type.sync.import_sync_file = NULL;
   pdev->sync_binary_type.sync.export_sync_file = NULL;
#endif
   unsigned st_idx = 0;
   pdev->sync_types[st_idx++] = &kk_sync_type;
   pdev->sync_types[st_idx++] = &pdev->sync_binary_type.sync;
#if KK_PVG && !defined(_WIN32)
   pdev->sync_types[st_idx++] = &kk_sync_file_type;
#endif
   pdev->sync_types[st_idx++] = NULL;
   assert(st_idx <= ARRAY_SIZE(pdev->sync_types));
   pdev->vk.supported_sync_types = pdev->sync_types;

#if KK_PVG && defined(VK_USE_PLATFORM_DISPLAY_KHR)
   if (instance->vk.enabled_extensions.KHR_display)
      pdev->master_fd = kk_open_pvg_card();
#endif

   result = kk_init_wsi(pdev);
   if (result != VK_SUCCESS)
      goto fail_disk_cache;

   list_add(&pdev->vk.link, &instance->vk.physical_devices.list);

   return VK_SUCCESS;

fail_disk_cache:
#ifndef _WIN32
   if (pdev->master_fd >= 0)
      close(pdev->master_fd);
#endif
   vk_physical_device_finish(&pdev->vk);
fail_mtl_dev:
#if KK_REMOTE
   simple_mtx_destroy(&pdev->mtl_lock);
#endif
   mtl_release(pdev->mtl_dev_handle);
fail_alloc:
   vk_free(&instance->vk.alloc, pdev);
   return result;
}

void
kk_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct kk_physical_device *pdev =
      container_of(vk_pdev, struct kk_physical_device, vk);

   kk_finish_wsi(pdev);
#ifndef _WIN32
   if (pdev->master_fd >= 0)
      close(pdev->master_fd);
#endif
   kk_physical_device_free_disk_cache(pdev);
   vk_physical_device_finish(&pdev->vk);
#if KK_REMOTE
   simple_mtx_destroy(&pdev->mtl_lock);
#endif
   mtl_release(pdev->mtl_dev_handle);
   vk_free(&pdev->vk.instance->alloc, pdev);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceProperties2(VkPhysicalDevice physicalDevice,
                                VkPhysicalDeviceProperties2 *pProperties)
{
   vk_common_GetPhysicalDeviceProperties2(physicalDevice, pProperties);

   /* Properly populate layered API properties */
   VkPhysicalDeviceLayeredApiPropertiesListKHR *layered_props_list =
      vk_find_struct(pProperties->pNext,
                     PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR);
   if (!layered_props_list)
      return;

   layered_props_list->layeredApiCount = 1;
   if (!layered_props_list->pLayeredApis)
      return;

   VkPhysicalDeviceLayeredApiPropertiesKHR *layered_props =
      &layered_props_list->pLayeredApis[0];
   layered_props->vendorID = pProperties->properties.vendorID;
   layered_props->deviceID = pProperties->properties.deviceID;
   layered_props->layeredAPI = VK_PHYSICAL_DEVICE_LAYERED_API_METAL_KHR;
   strncpy(layered_props->deviceName, pProperties->properties.deviceName,
           VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);

   pMemoryProperties->memoryProperties.memoryHeapCount = pdev->mem_heap_count;
   for (int i = 0; i < pdev->mem_heap_count; i++) {
      pMemoryProperties->memoryProperties.memoryHeaps[i] = (VkMemoryHeap){
         .size = pdev->mem_heaps[i].size,
         .flags = pdev->mem_heaps[i].flags,
      };
   }

   pMemoryProperties->memoryProperties.memoryTypeCount = pdev->mem_type_count;
   for (int i = 0; i < pdev->mem_type_count; i++) {
      pMemoryProperties->memoryProperties.memoryTypes[i] = pdev->mem_types[i];
   }

   vk_foreach_struct(sType, ext, pMemoryProperties->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: {
         VkPhysicalDeviceMemoryBudgetPropertiesEXT *p = ext;

         kk_lock_mtl_device(pdev);
         for (unsigned i = 0; i < pdev->mem_heap_count; i++) {
            const struct kk_memory_heap *heap = &pdev->mem_heaps[i];
            p->heapBudget[i] = heap->budget ? heap->budget(pdev) : 0;
            p->heapUsage[i] = heap->used ? heap->used(pdev) : 0;
         }
         kk_unlock_mtl_device(pdev);

         /* From the Vulkan 1.3.278 spec:
          *
          *    "The heapBudget and heapUsage values must be zero for array
          *    elements greater than or equal to
          *    VkPhysicalDeviceMemoryProperties::memoryHeapCount. The
          *    heapBudget value must be non-zero for array elements less than
          *    VkPhysicalDeviceMemoryProperties::memoryHeapCount."
          */
         for (unsigned i = pdev->mem_heap_count; i < VK_MAX_MEMORY_HEAPS; i++) {
            p->heapBudget[i] = 0u;
            p->heapUsage[i] = 0u;
         }
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out, pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   for (uint8_t i = 0; i < pdev->queue_family_count; i++) {
      const struct kk_queue_family *queue_family = &pdev->queue_families[i];

      vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p)
      {
         p->queueFamilyProperties.queueFlags = queue_family->queue_flags;
         p->queueFamilyProperties.queueCount = queue_family->queue_count;
         /* The pvg bridge's are the guest's clock in nanoseconds. */
         p->queueFamilyProperties.timestampValidBits = 64;
         p->queueFamilyProperties.minImageTransferGranularity =
            (VkExtent3D){1, 1, 1};

         vk_foreach_struct(sType, ext, p->pNext) {
            switch (sType) {
            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
               VkQueueFamilyGlobalPriorityProperties *pSub = ext;
               pSub->priorityCount = 1;
               pSub->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
               break;
            }

            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR: {
               VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR *pSub =
                  ext;
               pSub->optimalImageTransferGranularity =
                  p->queueFamilyProperties.minImageTransferGranularity;
               break;
            }

            default:
               vk_debug_ignored_stype(sType);
               break;
            }
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceMultisamplePropertiesEXT(
   VkPhysicalDevice physicalDevice, VkSampleCountFlagBits samples,
   VkMultisamplePropertiesEXT *pMultisampleProperties)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);

   if (samples & pdev->vk.properties.sampleLocationSampleCounts) {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){1, 1};
   } else {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){0, 0};
   }
}
