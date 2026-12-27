/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "kk_rt_pipeline.h"

#include "kk_bo.h"
#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_rt_split.h"
#include "kk_rt_table.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_queue.h"
#endif
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

#include "vk_alloc.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"

#include <string.h>

void
kk_rt_device_init(struct kk_device *dev)
{
   simple_mtx_init(&dev->rt.lock, mtx_plain);
   dev->rt.indirect_prep = NULL;
   dev->rt.indirect_prep_tried = false;
   dev->rt.shader_ids = NULL;
   dev->rt.report = NULL;
   kk_rt_tables_init(dev);
   kk_rt_split_init(dev);
   dev->rt.shaders = NULL;
   dev->rt.next_pipeline_cookie = 0u;
}

void
kk_rt_device_finish(struct kk_device *dev)
{
   kk_rt_split_finish(dev);
   if (dev->rt.indirect_prep) {
      mtl_release(dev->rt.indirect_prep);
      dev->rt.indirect_prep = NULL;
   }
   dev->rt.indirect_prep_tried = false;
   _mesa_hash_table_destroy(dev->rt.shaders, NULL); /* and its contents */
   if (dev->rt.shader_ids)
      _mesa_hash_table_u64_destroy(dev->rt.shader_ids);
   if (dev->rt.report) {
      kk_rt_report_bound(dev);
      kk_destroy_bo(dev, dev->rt.report);
      dev->rt.report = NULL;
   }
   kk_rt_tables_finish(dev);
   simple_mtx_destroy(&dev->rt.lock);
}

static uint32_t
known_shader_hash(const void *key)
{
   return *(const uint32_t *)key;
}

static bool
known_shader_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(((struct kk_rt_known_shader *)0)->key)) == 0;
}

/* The word that a launch sets when it reaches its bound, made with the first
 * pipeline on the stack. Without memory there is none, and no report. */
void
kk_rt_make_report(struct kk_device *dev)
{
   simple_mtx_lock(&dev->rt.lock);
   struct kk_bo *bo = NULL;
   if (!dev->rt.report &&
       kk_alloc_bo(dev, &dev->vk.base, 256, 256, &bo) == VK_SUCCESS) {
      memset(bo->cpu, 0, 256);
      p_atomic_set(&dev->rt.report, bo);
   }
   simple_mtx_unlock(&dev->rt.lock);
}

/* Another thread may just be making it. */
static uint64_t
report_address(struct kk_device *dev)
{
   const struct kk_bo *bo = p_atomic_read(&dev->rt.report);
   return bo ? bo->gpu : 0;
}

void
kk_rt_report_bound(struct kk_device *dev)
{
   struct kk_bo *bo = p_atomic_read(&dev->rt.report);
   if (likely(!bo))
      return;
   uint32_t *words = bo->cpu;
   if (p_atomic_read(&words[KK_RT_REPORT_BOUND]) == 0 ||
       p_atomic_read(&words[KK_RT_REPORT_LOGGED]) != 0)
      return;
   if (p_atomic_cmpxchg(&words[KK_RT_REPORT_LOGGED], 0u, 1u) == 0u)
      mesa_loge("kk: a ray tracing launch was cut off: an invocation took %u "
                "steps (shaders and traces) and did not end",
                kk_rt_max_steps());
}

/* A range that is free is found at the first look, but for one in thousands. */
#define KK_RT_SHADER_ID_LOOKS 4096u

/* Gives out `count` IDs in a row and returns the first, or 0 without memory or
 * when none are free. They come from the shader's key and not from a counter:
 * IDs are constants in the pipelines' code, and an engine that makes its
 * shaders in many threads makes them in another order each time. The host's
 * store of compiled pipelines would never know a pipeline again. That is still
 * so for two shaders that want the same ID, where the first one gets it. */
static uint32_t
take_shader_ids(struct kk_device *dev, uint32_t start, uint32_t count)
{
   simple_mtx_assert_locked(&dev->rt.lock);
   if (!count || count > KK_RT_SHADER_ID_END / 2)
      return 0;
   if (!dev->rt.shader_ids)
      dev->rt.shader_ids = _mesa_hash_table_u64_create(NULL);
   struct hash_table_u64 *ids = dev->rt.shader_ids;
   if (!ids)
      return 0;

   const uint32_t places =
      KK_RT_SHADER_ID_END - KK_RT_SHADER_ID_FIRST - count + 1u;
   for (uint32_t look = 0; look < KK_RT_SHADER_ID_LOOKS;
        look++, start = start * 0x9e3779b1u + 1u) {
      const uint32_t first = KK_RT_SHADER_ID_FIRST + start % places;
      uint32_t i = 0;
      while (i < count && !_mesa_hash_table_u64_search(ids, first + i))
         i++;
      if (i < count)
         continue;
      for (i = 0; i < count; i++) {
         _mesa_hash_table_u64_insert(ids, first + i, ids);
         /* It does not say when it has no memory. */
         if (!_mesa_hash_table_u64_search(ids, first + i))
            break;
      }
      if (i == count)
         return first;
      while (i-- > 0)
         _mesa_hash_table_u64_remove(ids, first + i);
      return 0;
   }
   return 0;
}

/* Finds the shader by what it does, or gives it an ID. */
static struct kk_rt_known_shader *
kk_rt_know_shader(struct kk_device *dev, const nir_shader *nir,
                  const struct vk_pipeline_robustness_state *rs)
{
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true);
   const size_t nir_size = blob.size;
   /* Its descriptors are lowered by these later. */
   const uint32_t robustness[] = {
      rs->storage_buffers, rs->uniform_buffers, rs->vertex_inputs, rs->images,
      rs->null_storage_buffer_descriptor, rs->null_uniform_buffer_descriptor};
   blob_write_bytes(&blob, robustness, sizeof(robustness));
   uint8_t key[32];
   const bool whole = !blob.out_of_memory;
   if (whole)
      _mesa_blake3_compute(blob.data, blob.size, key);
   /* The shader alone, without what was written behind it */
   void *own = NULL;
   if (whole && dev->rt.kernels) {
      own = malloc(nir_size);
      if (own)
         memcpy(own, blob.data, nir_size);
   }
   blob_finish(&blob);
   if (!whole)
      return NULL;

   struct kk_rt_known_shader *known = NULL;
   simple_mtx_lock(&dev->rt.lock);
   if (!dev->rt.shaders)
      dev->rt.shaders = _mesa_hash_table_create(NULL, known_shader_hash,
                                                known_shader_equal);
   if (dev->rt.shaders) {
      struct hash_entry *e = _mesa_hash_table_search(dev->rt.shaders, key);
      if (e) {
         known = e->data;
      } else if ((known = rzalloc(dev->rt.shaders, struct kk_rt_known_shader))) {
         uint32_t words[2];
         memcpy(known->key, key, sizeof(key));
         memcpy(words, key, sizeof(words));
         known->id = take_shader_ids(dev, words[1], 1);
         if (known->id) {
            _mesa_hash_table_insert(dev->rt.shaders, known->key, known);
         } else {
            ralloc_free(known);
            known = NULL;
         }
      }
   }
   if (known && own && !known->nir) {
      known->reach = kk_rt_reach(nir);
      known->nir_size = nir_size;
      known->nir = ralloc_memdup(known, own, nir_size);
   }
   simple_mtx_unlock(&dev->rt.lock);
   free(own);
   return known;
}

uint32_t
kk_rt_resume_ids(struct kk_device *dev, struct kk_rt_known_shader *known,
                 uint32_t count)
{
   simple_mtx_lock(&dev->rt.lock);
   if (known->resume_count != count) {
      uint32_t words[3];
      memcpy(words, known->key, sizeof(words));
      known->first_resume_id = take_shader_ids(dev, words[2] + count, count);
      known->resume_count = known->first_resume_id ? count : 0;
   }
   const uint32_t first = known->first_resume_id;
   simple_mtx_unlock(&dev->rt.lock);
   return first;
}

static mtl_compute_pipeline_state *
kk_rt_get_indirect_prep_pso(struct kk_device *dev)
{
   simple_mtx_lock(&dev->rt.lock);
   if (!dev->rt.indirect_prep_tried) {
      nir_shader *nir = kk_rt_build_indirect_prep_nir(dev->rt.kernels != NULL);
      if (nir) {
         if (kk_compile_nir_compute_pso(dev, nir, false, false,
                                        &dev->rt.indirect_prep) != VK_SUCCESS)
            dev->rt.indirect_prep = NULL;
      }
      dev->rt.indirect_prep_tried = true;
   }
   mtl_compute_pipeline_state *pso = dev->rt.indirect_prep;
   simple_mtx_unlock(&dev->rt.lock);
   return pso;
}

static void
kk_rt_pipeline_destroy(struct vk_device *vk_dev,
                       struct vk_pipeline *vk_pipeline,
                       const VkAllocationCallbacks *pAllocator)
{
   struct kk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct kk_rt_pipeline, vk);

   kk_rt_split_unref(pipeline->split);
   pipeline->split = NULL;
   if (pipeline->uber_pso) {
      mtl_release(pipeline->uber_pso);
      pipeline->uber_pso = NULL;
   }

   if (pipeline->stages) {
      for (uint32_t i = 0; i < pipeline->stage_count; i++) {
         if (pipeline->stages[i].nir) {
            ralloc_free(pipeline->stages[i].nir);
            pipeline->stages[i].nir = NULL;
         }
      }
      vk_free2(&vk_dev->alloc, pAllocator, pipeline->stages);
      pipeline->stages = NULL;
   }

   if (pipeline->groups) {
      vk_free2(&vk_dev->alloc, pAllocator, pipeline->groups);
      pipeline->groups = NULL;
   }

   vk_pipeline_free(vk_dev, pAllocator, &pipeline->vk);
}

static void
kk_rt_pipeline_cmd_bind(struct vk_command_buffer *vk_cmd,
                        struct vk_pipeline *vk_pipeline)
{
   struct kk_cmd_buffer *cmd = container_of(vk_cmd, struct kk_cmd_buffer, vk);
   struct kk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct kk_rt_pipeline, vk);

   cmd->rt_used = true;
   cmd->state.rt.pipeline = pipeline;
   if (!pipeline->dynamic_stack_size)
      cmd->state.rt.stack_size_set = false;
}

static VkResult
kk_rt_pipeline_get_executable_properties(
   struct vk_device *device, struct vk_pipeline *pipeline,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   (void)device;
   (void)pipeline;
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);
   return vk_outarray_status(&out);
}

static VkResult
kk_rt_pipeline_get_executable_statistics(
   struct vk_device *device, struct vk_pipeline *pipeline,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   (void)device;
   (void)pipeline;
   (void)executable_index;
   (void)statistic_count;
   (void)statistics;
   return VK_SUCCESS;
}

static VkResult
kk_rt_pipeline_get_internal_representations(
   struct vk_device *device, struct vk_pipeline *pipeline,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   (void)device;
   (void)pipeline;
   (void)executable_index;
   (void)internal_representation_count;
   (void)internal_representations;
   return VK_SUCCESS;
}

static const struct vk_pipeline_ops kk_rt_pipeline_ops = {
   .destroy = kk_rt_pipeline_destroy,
   .cmd_bind = kk_rt_pipeline_cmd_bind,
   .get_executable_properties = kk_rt_pipeline_get_executable_properties,
   .get_executable_statistics = kk_rt_pipeline_get_executable_statistics,
   .get_internal_representations = kk_rt_pipeline_get_internal_representations,
};

static VkResult
kk_rt_init_stages(struct kk_device *dev, struct kk_rt_pipeline *pipeline,
                  const VkRayTracingPipelineCreateInfoKHR *create_info,
                  VkPipelineCreateFlags2KHR flags)
{
   uint32_t idx = 0;

   for (uint32_t i = 0; i < create_info->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *sinfo = &create_info->pStages[i];
      struct kk_rt_stage *dst = &pipeline->stages[idx++];

      vk_pipeline_robustness_state_fill(&dev->vk.robustness_state,
                                        &dst->robustness, create_info->pNext,
                                        sinfo->pNext);
      if (KK_DEBUG(FORCE_ROBUSTNESS)) {
         dst->robustness.storage_buffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
         dst->robustness.uniform_buffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
         dst->robustness.vertex_inputs =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
         dst->robustness.images =
            VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2;
      }
      struct spirv_to_nir_options spirv_opts =
         kk_rt_spirv_options(&dst->robustness);

      nir_shader *nir = NULL;
      VkResult result = vk_pipeline_shader_stage_to_nir(
         &dev->vk, flags, sinfo, &spirv_opts, &kk_nir_options, NULL, &nir);
      if (result != VK_SUCCESS)
         return result;

      kk_rt_preprocess_stage(dev, nir, &dst->robustness, &dst->stack_size);

      dst->nir = nir;
      dst->stage = nir->info.stage;
      dst->known = kk_rt_know_shader(dev, nir, &dst->robustness);
      if (!dst->known)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      dst->shader_id = dst->known->id;
      if (dst->stage == MESA_SHADER_RAYGEN)
         kk_rt_tables_note_raygen(dev, dst->shader_id);

      if (pipeline->is_library &&
          dst->stage != MESA_SHADER_ANY_HIT &&
          dst->stage != MESA_SHADER_INTERSECTION) {
         dst->stack_size = kk_rt_measure_recursive_stage_stack(nir);
      }
   }

   if (create_info->pLibraryInfo) {
      for (uint32_t li = 0; li < create_info->pLibraryInfo->libraryCount; li++) {
         VK_FROM_HANDLE(kk_rt_pipeline, lib,
                        create_info->pLibraryInfo->pLibraries[li]);
         for (uint32_t si = 0; si < lib->stage_count; si++) {
            const struct kk_rt_stage *src = &lib->stages[si];
            struct kk_rt_stage *dst = &pipeline->stages[idx++];

            dst->stage = src->stage;
            dst->shader_id = src->shader_id;
            dst->known = src->known;
            dst->stack_size = src->stack_size;
            dst->robustness = src->robustness;
            if (src->nir) {
               dst->nir = nir_shader_clone(NULL, src->nir);
               if (!dst->nir)
                  return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            }
         }
      }
   }

   return VK_SUCCESS;
}

static VkResult
kk_rt_init_groups(struct kk_device *dev, struct kk_rt_pipeline *pipeline,
                  const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   uint32_t idx = 0;

   for (uint32_t i = 0; i < create_info->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *ginfo =
         &create_info->pGroups[i];
      struct kk_rt_group *dst = &pipeline->groups[idx++];

      dst->type = ginfo->type;
      dst->general_or_chit = VK_SHADER_UNUSED_KHR;
      dst->anyhit = VK_SHADER_UNUSED_KHR;
      dst->isec = VK_SHADER_UNUSED_KHR;

      uint32_t main_id = 0u;
      uint32_t ahit_id = 0u;
      uint32_t isec_id = 0u;

      switch (ginfo->type) {
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR:
         if (ginfo->generalShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->generalShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->general_or_chit = ginfo->generalShader;
            main_id = pipeline->stages[dst->general_or_chit].shader_id;
         }
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR:
         if (ginfo->closestHitShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->closestHitShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->general_or_chit = ginfo->closestHitShader;
            main_id = pipeline->stages[dst->general_or_chit].shader_id;
         }
         if (ginfo->anyHitShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->anyHitShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->anyhit = ginfo->anyHitShader;
            ahit_id = pipeline->stages[dst->anyhit].shader_id;
         }
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR:
         if (ginfo->closestHitShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->closestHitShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->general_or_chit = ginfo->closestHitShader;
            main_id = pipeline->stages[dst->general_or_chit].shader_id;
         }
         if (ginfo->anyHitShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->anyHitShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->anyhit = ginfo->anyHitShader;
            ahit_id = pipeline->stages[dst->anyhit].shader_id;
         }
         if (ginfo->intersectionShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->intersectionShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->isec = ginfo->intersectionShader;
            isec_id = pipeline->stages[dst->isec].shader_id;
         }
         break;
      default:
         return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
      }

      dst->handle = (struct kk_rt_group_handle){
         .magic = KK_RT_HANDLE_MAGIC,
         .general_or_chit_id = main_id,
         .anyhit_id = ahit_id,
         .isec_id = isec_id,
         .group_type = (uint32_t)ginfo->type,
         .pipeline_cookie = pipeline->pipeline_cookie,
         .pad = {0u, 0u},
      };
   }

   if (create_info->pLibraryInfo) {
      uint32_t stage_base = create_info->stageCount;
      for (uint32_t li = 0; li < create_info->pLibraryInfo->libraryCount; li++) {
         VK_FROM_HANDLE(kk_rt_pipeline, lib,
                        create_info->pLibraryInfo->pLibraries[li]);
         for (uint32_t gi = 0; gi < lib->group_count; gi++) {
            const struct kk_rt_group *src = &lib->groups[gi];
            struct kk_rt_group *dst = &pipeline->groups[idx++];

            dst->type = src->type;
            dst->general_or_chit =
               (src->general_or_chit != VK_SHADER_UNUSED_KHR)
                  ? (stage_base + src->general_or_chit)
                  : VK_SHADER_UNUSED_KHR;
            dst->anyhit = (src->anyhit != VK_SHADER_UNUSED_KHR)
                             ? (stage_base + src->anyhit)
                             : VK_SHADER_UNUSED_KHR;
            dst->isec = (src->isec != VK_SHADER_UNUSED_KHR)
                           ? (stage_base + src->isec)
                           : VK_SHADER_UNUSED_KHR;
            /* Preserve handle shader IDs from the library so handles queried
             * from either the library or the linked pipeline match. */
            dst->handle = src->handle;
         }
         stage_base += lib->stage_count;
      }
   }

   return VK_SUCCESS;
}

static VkResult
kk_create_rt_pipeline_one(struct kk_device *dev,
                          const VkRayTracingPipelineCreateInfoKHR *create_info,
                          const VkAllocationCallbacks *pAllocator,
                          VkPipeline *out_pipeline)
{
   const VkPipelineCreateFlags2KHR flags =
      vk_rt_pipeline_create_flags(create_info);
   const bool is_library =
      (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;

   if (!is_library &&
       (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)) {
      *out_pipeline = VK_NULL_HANDLE;
      return VK_PIPELINE_COMPILE_REQUIRED;
   }

   const int64_t began = os_time_get_nano();
   struct kk_rt_pipeline *pipeline = vk_pipeline_zalloc(
      &dev->vk, &kk_rt_pipeline_ops, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
      flags, pAllocator, sizeof(*pipeline));
   if (!pipeline)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pipeline->is_library = is_library;
   pipeline->pipeline_cookie =
      p_atomic_inc_return(&dev->rt.next_pipeline_cookie);
   pipeline->max_recursion_depth =
      MIN2(create_info->maxPipelineRayRecursionDepth, KK_RT_MAX_RECURSION_DEPTH);

   if (create_info->pDynamicState) {
      for (uint32_t i = 0; i < create_info->pDynamicState->dynamicStateCount; i++) {
         if (create_info->pDynamicState->pDynamicStates[i] ==
             VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR) {
            pipeline->dynamic_stack_size = true;
            break;
         }
      }
   }

   uint32_t total_stages = create_info->stageCount;
   uint32_t total_groups = create_info->groupCount;
   if (create_info->pLibraryInfo) {
      for (uint32_t i = 0; i < create_info->pLibraryInfo->libraryCount; i++) {
         VK_FROM_HANDLE(kk_rt_pipeline, lib,
                        create_info->pLibraryInfo->pLibraries[i]);
         if (lib->stage_count > UINT32_MAX - total_stages ||
             lib->group_count > UINT32_MAX - total_groups) {
            kk_rt_pipeline_destroy(&dev->vk, &pipeline->vk, pAllocator);
            *out_pipeline = VK_NULL_HANDLE;
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         total_stages += lib->stage_count;
         total_groups += lib->group_count;
      }
   }

   if ((size_t)total_stages > SIZE_MAX / sizeof(*pipeline->stages) ||
       (size_t)total_groups > SIZE_MAX / sizeof(*pipeline->groups)) {
      kk_rt_pipeline_destroy(&dev->vk, &pipeline->vk, pAllocator);
      *out_pipeline = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pipeline->stage_count = total_stages;
   pipeline->group_count = total_groups;

   VkResult result = VK_SUCCESS;
   if (total_stages > 0) {
      pipeline->stages = vk_zalloc2(&dev->vk.alloc, pAllocator,
                                    (size_t)total_stages * sizeof(*pipeline->stages),
                                    8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline->stages) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }
   }

   if (total_groups > 0) {
      pipeline->groups = vk_zalloc2(&dev->vk.alloc, pAllocator,
                                    (size_t)total_groups * sizeof(*pipeline->groups),
                                    8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline->groups) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }
   }

   result = kk_rt_init_stages(dev, pipeline, create_info, flags);
   if (result != VK_SUCCESS)
      goto fail;

   result = kk_rt_init_groups(dev, pipeline, create_info);
   if (result != VK_SUCCESS)
      goto fail;

   if (!is_library) {
      VK_FROM_HANDLE(vk_pipeline_layout, layout, create_info->layout);
      if (kk_rt_split_wanted(dev, pipeline)) {
         result = kk_rt_measure_stacks(pipeline);
         kk_rt_make_report(dev);
         pipeline->used_tex_sets_mask = ~0u;
         if (result == VK_SUCCESS)
            result = kk_rt_split_create(dev, pipeline, layout, flags,
                                        &pipeline->split);
         if (result != VK_SUCCESS) {
            result = vk_error(dev, result);
            goto fail;
         }
         goto made;
      }
      nir_shader *uber = NULL;
      result = kk_rt_build_uber_shader(dev, pipeline, layout, flags, &uber);
      if (result != VK_SUCCESS)
         goto fail;

      if (!pipeline->inline_calls)
         kk_rt_make_report(dev);
      result = kk_compile_nir_compute_pso(dev, uber, true, false,
                                          &pipeline->uber_pso);
      if (result != VK_SUCCESS)
         goto fail;

made:
      /* Executable pipelines no longer need stage NIRs after PSO creation. */
      for (uint32_t i = 0; i < pipeline->stage_count; i++) {
         if (pipeline->stages[i].nir) {
            ralloc_free(pipeline->stages[i].nir);
            pipeline->stages[i].nir = NULL;
         }
      }
   }

   kk_rt_tables_note_pipeline(dev, pipeline, began);
   *out_pipeline = kk_rt_pipeline_to_handle(pipeline);
   return VK_SUCCESS;

fail:
   kk_rt_pipeline_destroy(&dev->vk, &pipeline->vk, pAllocator);
   *out_pipeline = VK_NULL_HANDLE;
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateRayTracingPipelinesKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   VkPipelineCache pipelineCache, uint32_t createInfoCount,
   const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
   const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   (void)deferredOperation;
   (void)pipelineCache;

   VkResult result = VK_SUCCESS;
   uint32_t i = 0;
   for (; i < createInfoCount; i++) {
      VkPipelineCreateFlags2KHR flags =
         vk_rt_pipeline_create_flags(&pCreateInfos[i]);
      VkResult r = kk_create_rt_pipeline_one(dev, &pCreateInfos[i], pAllocator,
                                             &pPipelines[i]);
      if (r != VK_SUCCESS) {
         pPipelines[i] = VK_NULL_HANDLE;
         if (result == VK_SUCCESS || r != VK_PIPELINE_COMPILE_REQUIRED)
            result = r;
         if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            i++;
            break;
         }
      }
   }

   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   if (result == VK_SUCCESS && deferredOperation != VK_NULL_HANDLE)
      return VK_OPERATION_NOT_DEFERRED_KHR;

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetRayTracingShaderGroupHandlesKHR(VkDevice _device, VkPipeline _pipeline,
                                      uint32_t firstGroup, uint32_t groupCount,
                                      size_t dataSize, void *pData)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   VK_FROM_HANDLE(kk_rt_pipeline, pipeline, _pipeline);

   if (firstGroup > pipeline->group_count ||
       groupCount > pipeline->group_count - firstGroup)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   if (groupCount > dataSize / KK_RT_HANDLE_SIZE)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   uint8_t *dst = pData;
   for (uint32_t i = 0; i < groupCount; i++) {
      memcpy(dst + (size_t)i * KK_RT_HANDLE_SIZE,
             &pipeline->groups[firstGroup + i].handle, KK_RT_HANDLE_SIZE);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
   VkDevice _device, VkPipeline _pipeline, uint32_t firstGroup,
   uint32_t groupCount, size_t dataSize, void *pData)
{
   (void)_device;
   (void)_pipeline;
   (void)firstGroup;
   (void)groupCount;
   if (pData && dataSize > 0)
      memset(pData, 0, dataSize);
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
kk_GetRayTracingShaderGroupStackSizeKHR(VkDevice _device, VkPipeline _pipeline,
                                        uint32_t group,
                                        VkShaderGroupShaderKHR groupShader)
{
   (void)_device;
   VK_FROM_HANDLE(kk_rt_pipeline, pipeline, _pipeline);

   if (group >= pipeline->group_count)
      return 0;

   const struct kk_rt_group *g = &pipeline->groups[group];
   uint32_t stage_idx = VK_SHADER_UNUSED_KHR;

   switch (groupShader) {
   case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
      if (g->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR)
         stage_idx = g->general_or_chit;
      break;
   case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
      if (g->type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR)
         stage_idx = g->general_or_chit;
      break;
   case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
      stage_idx = g->anyhit;
      break;
   case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
      stage_idx = g->isec;
      break;
   default:
      return 0;
   }

   if (stage_idx == VK_SHADER_UNUSED_KHR || stage_idx >= pipeline->stage_count)
      return 0;

   return pipeline->stages[stage_idx].stack_size;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer commandBuffer,
                                        uint32_t pipelineStackSize)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->rt_used = true;
   cmd->state.rt.stack_size = pipelineStackSize;
   cmd->state.rt.stack_size_set = true;
}

/* ------------------------------------------------------------------------
 * TraceRays Direct & Indirect Execution
 * ------------------------------------------------------------------------ */

static struct kk_rt_sbt_region
kk_rt_copy_sbt_region(const VkStridedDeviceAddressRegionKHR *src)
{
   if (!src || src->deviceAddress == 0 || src->size == 0)
      return (struct kk_rt_sbt_region){0};
   return (struct kk_rt_sbt_region){
      .addr = src->deviceAddress,
      .stride = src->stride,
      .size = src->size,
      .pad = 0,
   };
}

static bool
kk_rt_compute_worker_budget(struct kk_cmd_buffer *cmd,
                            const struct kk_rt_pipeline *pipeline,
                            uint32_t *stack_stride_out,
                            uint32_t *max_workers_out)
{
   uint64_t call_stack = pipeline->default_stack_size;
   if (cmd->state.rt.stack_size_set)
      call_stack = MAX2((uint64_t)cmd->state.rt.stack_size,
                        (uint64_t)pipeline->min_stack_size);

   call_stack = MAX2(call_stack, 256ull);

   const uint64_t stride64 =
      align64(KK_RT_WORKER_HEADER_SIZE + call_stack, 16ull);
   /* A program may ask for far more than its shaders can use. Only what the
    * pipeline itself says it needs has to fit. */
   const uint64_t need = MIN2(call_stack, (uint64_t)pipeline->default_stack_size);
   if (!pipeline->inline_calls &&
       KK_RT_WORKER_HEADER_SIZE + need > KK_RT_MAX_STACK_STRIDE) {
      mesa_loge("kk: a ray tracing stack of %" PRIu64 " bytes, more than %u",
                need, KK_RT_MAX_STACK_STRIDE);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   const uint32_t stack_stride =
      (uint32_t)MIN2(stride64, KK_RT_MAX_STACK_STRIDE);

   uint32_t cap_workers = KK_RT_MAX_SCRATCH_BYTES / stack_stride;
   cap_workers &= ~(KK_RT_LOCAL_SIZE - 1u);
   if (cap_workers < KK_RT_LOCAL_SIZE)
      cap_workers = KK_RT_LOCAL_SIZE;

   *stack_stride_out = stack_stride;
   *max_workers_out = MIN2(cap_workers, KK_RT_MAX_WORKERS);
   return true;
}

static uint64_t
kk_rt_ensure_scratch(struct kk_cmd_buffer *cmd, uint32_t needed_bytes)
{
   if (cmd->state.rt.scratch_gpu && cmd->state.rt.scratch_capacity >= needed_bytes) {
      cs_get_compute(cmd);
      kk_cmd_barrier(cmd, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
      return cmd->state.rt.scratch_gpu;
   }

   struct kk_ptr ptr = kk_pool_alloc_gpu(cmd, needed_bytes, 256u);
   if (unlikely(!ptr.gpu))
      return 0;

   cmd->state.rt.scratch_gpu = ptr.gpu;
   cmd->state.rt.scratch_capacity = needed_bytes;
   return ptr.gpu;
}

static bool
kk_rt_flush_state(struct kk_cmd_buffer *cmd, struct kk_rt_pipeline *pipeline,
                  uint64_t params_gpu, mtl_compute_encoder *encoder)
{
   struct kk_descriptor_state *desc = &cmd->state.rt.descriptors;

   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);

#if KK_PVG_TRACKING
   kk_pvg_flush_descriptor_uses(desc, encoder, 0u, pipeline->used_tex_sets_mask);
#endif

   desc->root.cs.rt_params = params_gpu;
   desc->root_dirty = true;

   uint64_t root_gpu =
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
   if (unlikely(!root_gpu))
      return false;

   kk_cmd_bind_root_to_argument_table(cmd, root_gpu);
   if (!pipeline->split) /* else the caller sets several */
      mtl_compute_set_pipeline_state(encoder, pipeline->uber_pso);
   return true;
}

static void kk_rt_trace_indirect(struct kk_cmd_buffer *cmd,
                                 const struct kk_rt_sbt_region tables[4],
                                 uint64_t tables_addr, uint64_t dims_addr);

VKAPI_ATTR void VKAPI_CALL
kk_CmdTraceRaysKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   uint32_t width, uint32_t height, uint32_t depth)
{
   if (width == 0 || height == 0 || depth == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_rt_pipeline *pipeline = cmd->state.rt.pipeline;
   if (unlikely(!pipeline || (!pipeline->uber_pso && !pipeline->split)))
      return;

   if (pipeline->split) {
      const uint32_t dims[3] = {width, height, depth};
      struct kk_ptr dims_ptr = kk_pool_upload(cmd, dims, sizeof(dims), 16u);
      if (unlikely(!dims_ptr.gpu))
         return;
      const struct kk_rt_sbt_region tables[4] = {
         kk_rt_copy_sbt_region(pRaygenShaderBindingTable),
         kk_rt_copy_sbt_region(pMissShaderBindingTable),
         kk_rt_copy_sbt_region(pHitShaderBindingTable),
         kk_rt_copy_sbt_region(pCallableShaderBindingTable),
      };
      kk_rt_trace_indirect(cmd, tables, 0, dims_ptr.gpu);
      return;
   }

   cmd->rt_used = true;

   uint32_t stack_stride = 0;
   uint32_t max_workers = 0;
   if (!kk_rt_compute_worker_budget(cmd, pipeline, &stack_stride, &max_workers))
      return;

   /* Overflow-safe total invocation count clamped to max_workers. */
   const uint64_t wh = (uint64_t)width * (uint64_t)height;
   uint32_t active_workers = max_workers;
   if (wh <= UINT64_MAX / (uint64_t)depth) {
      const uint64_t total = wh * (uint64_t)depth;
      if (total < (uint64_t)max_workers)
         active_workers = (uint32_t)total;
   }
   if (pipeline->inline_calls)
      active_workers = kk_rt_launch_slots(width, height, depth);
   const uint32_t groups_x = DIV_ROUND_UP(active_workers, KK_RT_LOCAL_SIZE);
   const uint32_t dispatched_workers = groups_x * KK_RT_LOCAL_SIZE;

   uint64_t stack_base = 0;
   if (!pipeline->inline_calls) {
#if KK_REMOTE
      if (!kk_cmd_ensure_mesh_replay_event(cmd))
         return;
#endif
      stack_base = kk_rt_ensure_scratch(cmd, dispatched_workers * stack_stride);
      if (unlikely(!stack_base))
         return;
   }

   struct kk_rt_dispatch_params params = {
      .raygen = kk_rt_copy_sbt_region(pRaygenShaderBindingTable),
      .miss = kk_rt_copy_sbt_region(pMissShaderBindingTable),
      .hit = kk_rt_copy_sbt_region(pHitShaderBindingTable),
      .callable = kk_rt_copy_sbt_region(pCallableShaderBindingTable),
      .stack_base = stack_base,
      .stack_stride = stack_stride,
      .max_workers = dispatched_workers,
      .launch_width = width,
      .launch_height = height,
      .launch_depth = depth,
      .max_recursion_depth = pipeline->max_recursion_depth,
      .indirect_dims_addr = 0,
      .max_steps = kk_rt_max_steps(),
      .report_addr = report_address(dev),
      .found_addr = kk_rt_tables_note_launch(
         cmd, pipeline,
         pRaygenShaderBindingTable ? pRaygenShaderBindingTable->deviceAddress
                                   : 0),
   };
   struct kk_ptr params_ptr = kk_pool_upload(cmd, &params, sizeof(params), 16u);
   if (unlikely(!params_ptr.gpu))
      return;

   const struct mtl_size local_size = {KK_RT_LOCAL_SIZE, 1u, 1u};
   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   if (cmd->state.cond_render.enabled) {
      VkDispatchIndirectCommand indirect = {groups_x, 1u, 1u};
      struct kk_ptr patched =
         kk_pool_upload(cmd, &indirect, sizeof(indirect), 16u);
      if (unlikely(!patched.gpu))
         return;

      struct kk_grid one = kk_grid_1d(1u);
      if (cmd->state.cond_render.inverted) {
         libkk_predicate_indirect_eq_zero(cmd, one, false, patched.gpu,
                                          patched.gpu,
                                          cmd->state.cond_render.address, 3u, 3u);
      } else {
         libkk_predicate_indirect_neq_zero(cmd, one, false, patched.gpu,
                                           patched.gpu,
                                           cmd->state.cond_render.address, 3u, 3u);
      }
      encoder = cs_get_compute(cmd);
      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      if (!kk_rt_flush_state(cmd, pipeline, params_ptr.gpu, encoder))
         return;
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, patched.gpu,
                                                     local_size);
   } else {
      if (!kk_rt_flush_state(cmd, pipeline, params_ptr.gpu, encoder))
         return;
      const struct mtl_size grid_size = {dispatched_workers, 1u, 1u};
      mtl_dispatch_threads(encoder, grid_size, local_size);
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}

#if KK_REMOTE
/* Records the launch in parts, for kk_rt_cut_close to use or not: the head, and
 * then rounds of all hit kernels and the head, each empty when nobody waits. */
static bool
kk_rt_record_parts(struct kk_cmd_buffer *cmd, struct kk_rt_pipeline *pipeline,
                   struct kk_rt_cut *cut, const struct kk_ptr *params,
                   const struct kk_ptr *launch, const struct kk_ptr *rounds)
{
   const uint32_t hits = kk_rt_split_hit_kernels(pipeline->split);
   const struct mtl_size local_size = {KK_RT_LOCAL_SIZE, 1u, 1u};
   struct kk_ptr again =
      kk_pool_alloc(cmd, sizeof(struct kk_rt_dispatch_params), 16u);
   uint32_t **places =
      malloc((1u + KK_RT_ROUNDS * (hits + 1u)) * sizeof(*places));
   if (!again.gpu || !places) {
      free(places);
      return false;
   }
   cut->places = places;
   cut->hit_count = hits;
   cut->params = params->cpu;
   cut->again = again.cpu;
   cut->launch = launch->cpu;
   cut->rounds = rounds->cpu;

   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   if (!kk_rt_flush_state(cmd, pipeline, params->gpu, encoder))
      return false;
   places[cut->place_count++] = kosm_compute_leave_pipeline(encoder);
   mtl_dispatch_threadgroups_with_indirect_buffer(encoder, rounds->gpu,
                                                  local_size);
   if (!kk_rt_flush_state(cmd, pipeline, again.gpu, encoder))
      return false;
   for (uint32_t r = 0; r < KK_RT_ROUNDS; r++) {
      const uint64_t command =
         rounds->gpu + (1u + r) * sizeof(VkDispatchIndirectCommand);
      for (uint32_t n = 0; n <= hits; n++) {
         /* Also between two hit kernels: each of them reads what every thread
          * that waits has left, to see whether it has the shader, and begins a
          * frame on its stack. The one that has it writes both. */
         mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         places[cut->place_count++] = kosm_compute_leave_pipeline(encoder);
         mtl_dispatch_threadgroups_with_indirect_buffer(encoder, command,
                                                        local_size);
      }
   }
   cut->parts = kk_cmd_buffer_cut(cmd);
   return cut->parts != NULL;
}
#endif

/* The launch size is at dims_addr. The shader binding tables come from
 * tables, or from a VkTraceRaysIndirectCommand2KHR at tables_addr. */
static void
kk_rt_trace_indirect(struct kk_cmd_buffer *cmd,
                     const struct kk_rt_sbt_region tables[4],
                     uint64_t tables_addr, uint64_t dims_addr)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_rt_pipeline *pipeline = cmd->state.rt.pipeline;
   if (unlikely(!pipeline || (!pipeline->uber_pso && !pipeline->split)))
      return;

   mtl_compute_pipeline_state *prep_pso = kk_rt_get_indirect_prep_pso(dev);
   if (unlikely(!prep_pso)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* The kernels of a pipeline that is split, tries first */
   struct kk_rt_kernel_set set = {0};
   if (pipeline->split &&
       !kk_rt_split_kernels(pipeline->split, !cmd->simultaneous_use, &set)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   cmd->rt_used = true;
#if KK_REMOTE
   /* The size and the tables are put into the commands' own memory. */
   if (!kk_cmd_ensure_mesh_replay_event(cmd))
      return;
#endif

   uint32_t stack_stride = 0;
   uint32_t max_workers = 0;
   if (!kk_rt_compute_worker_budget(cmd, pipeline, &stack_stride, &max_workers))
      return;

   /* The kernel of all shaders is not there yet: the commands are cut behind
    * the step, which says whose kernel the launch needs. */
   const bool open = pipeline->split && !set.whole;
   bool in_parts = false;
   uint64_t stack_base = 0;
   if (pipeline->inline_calls) {
      max_workers = 1u << 31;
   } else {
      /* What the threads of a launch in parts leave is behind their stacks. */
      in_parts = open && kk_rt_split_hit_kernels(pipeline->split) > 0u;
      stack_base = kk_rt_ensure_scratch(
         cmd, max_workers * (stack_stride + (in_parts ? KK_RT_SAVED_SIZE : 0u)));
      if (unlikely(!stack_base))
         return;
   }
   const uint32_t max_groups = max_workers / KK_RT_LOCAL_SIZE;

   struct kk_ptr rounds = {0};
   if (in_parts) {
      rounds = kk_pool_alloc(
         cmd, (2u + KK_RT_ROUNDS) * sizeof(VkDispatchIndirectCommand), 16u);
      if (unlikely(!rounds.gpu))
         return;
   }

   /* The first is for the kernel of all shaders. */
   struct kk_ptr dispatch_out = kk_pool_alloc(
      cmd, (1u + KK_RT_TRIES) * sizeof(VkDispatchIndirectCommand), 16u);
   if (unlikely(!dispatch_out.gpu))
      return;

   struct kk_rt_dispatch_params params = {
      .raygen = tables ? tables[0] : (struct kk_rt_sbt_region){0},
      .miss = tables ? tables[1] : (struct kk_rt_sbt_region){0},
      .hit = tables ? tables[2] : (struct kk_rt_sbt_region){0},
      .callable = tables ? tables[3] : (struct kk_rt_sbt_region){0},
      .stack_base = stack_base,
      .stack_stride = stack_stride,
      .max_workers = max_workers,
      .launch_width = 0,
      .launch_height = 0,
      .launch_depth = 0,
      .max_recursion_depth = pipeline->max_recursion_depth,
      .indirect_dims_addr = dims_addr,
      .max_steps = kk_rt_max_steps(),
      .report_addr = report_address(dev),
      .found_addr = kk_rt_tables_note_launch(cmd, pipeline,
                                             tables ? tables[0].addr : 0),
      .saved_base =
         in_parts ? stack_base + (uint64_t)max_workers * stack_stride : 0u,
      .rounds_addr =
         in_parts ? rounds.gpu + sizeof(VkDispatchIndirectCommand) : 0u,
   };
   struct kk_ptr params_ptr = kk_pool_upload(cmd, &params, sizeof(params), 16u);
   if (unlikely(!params_ptr.gpu))
      return;

   struct kk_rt_indirect_prep_args prep_args = {
      .indirect_dims_addr = dims_addr,
      .dispatch_out_addr = dispatch_out.gpu,
      .cond_addr = cmd->state.cond_render.address,
      .max_groups = max_groups,
      .local_size = KK_RT_LOCAL_SIZE,
      .cond_enabled = cmd->state.cond_render.enabled ? 1u : 0u,
      .cond_inverted = cmd->state.cond_render.inverted ? 1u : 0u,
      .tables_addr = tables_addr,
      .params_out_addr = tables_addr ? params_ptr.gpu : 0u,
      .thread_per_slot = pipeline->inline_calls ? 1u : 0u,
      .record_addr =
         tables && tables[0].size >= KK_RT_HANDLE_SIZE ? tables[0].addr : 0u,
      .seen_addr = set.seen_addr,
   };
   typed_memcpy(prep_args.tries, set.tries, KK_RT_TRIES);
   struct kk_ptr found = {0};
   if (open) {
      found = kk_pool_alloc(cmd, sizeof(uint32_t), 16u);
      if (unlikely(!found.gpu))
         return;
      prep_args.found_addr = found.gpu;
   }
   struct kk_ptr prep_ptr =
      kk_pool_upload(cmd, &prep_args, sizeof(prep_args), 16u);
   if (unlikely(!prep_ptr.gpu))
      return;

   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   /* 1-thread prep kernel computes clamped indirect threadgroups. */
   const struct mtl_size one = {1u, 1u, 1u};
#if KK_PVG_TRACKING
   pvg_encoder_set_bound_tracking(encoder);
#endif
   kk_cmd_bind_root_to_argument_table(cmd, prep_ptr.gpu);
   mtl_compute_set_pipeline_state(encoder, prep_pso);
   mtl_dispatch_threads(encoder, one, one);
   struct kk_rt_cut *cut = NULL;
   if (open) {
      cut = kk_rt_cut_add(cmd, pipeline->split, found.cpu, prep_pso);
      if (!cut) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
#if KK_REMOTE
      if (in_parts && !kk_rt_record_parts(cmd, pipeline, cut, &params_ptr,
                                          &dispatch_out, &rounds)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
#endif
      encoder = cs_get_compute(cmd);
   } else {
      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   if (!kk_rt_flush_state(cmd, pipeline, params_ptr.gpu, encoder))
      return;

   const struct mtl_size local_size = {KK_RT_LOCAL_SIZE, 1u, 1u};
   /* One of these at most is not empty, so they may share the stack. */
   for (uint32_t i = 0; i < KK_RT_TRIES; i++) {
      if (!set.kernels[i])
         continue;
      mtl_compute_set_pipeline_state(encoder, set.kernels[i]);
      mtl_dispatch_threadgroups_with_indirect_buffer(
         encoder,
         dispatch_out.gpu + (1u + i) * sizeof(VkDispatchIndirectCommand),
         local_size);
   }
#if KK_REMOTE
   if (cut)
      cut->place = kosm_compute_leave_pipeline(encoder);
#endif
   if (set.whole)
      mtl_compute_set_pipeline_state(encoder, set.whole);
   mtl_dispatch_threadgroups_with_indirect_buffer(encoder, dispatch_out.gpu,
                                                  local_size);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdTraceRaysIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (indirectDeviceAddress == 0)
      return;

   const struct kk_rt_sbt_region tables[4] = {
      kk_rt_copy_sbt_region(pRaygenShaderBindingTable),
      kk_rt_copy_sbt_region(pMissShaderBindingTable),
      kk_rt_copy_sbt_region(pHitShaderBindingTable),
      kk_rt_copy_sbt_region(pCallableShaderBindingTable),
   };
   kk_rt_trace_indirect(cmd, tables, 0u, indirectDeviceAddress);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdTraceRaysIndirect2KHR(VkCommandBuffer commandBuffer,
                            VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (indirectDeviceAddress == 0)
      return;

   kk_rt_trace_indirect(
      cmd, NULL, indirectDeviceAddress,
      indirectDeviceAddress + offsetof(VkTraceRaysIndirectCommand2KHR, width));
}
