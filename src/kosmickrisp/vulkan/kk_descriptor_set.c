/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_descriptor_set.h"

#if KK_RAY_QUERY
#include "kk_acceleration.h"
#endif
#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_buffer_view.h"
#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#if KK_REMOTE
#include "kk_tiled.h"
#endif
#include "kk_image_view.h"
#include "kk_image.h"
#if KK_SPARSE_R64
#include "kosmickrisp/bridge/remote/kosm_sparse.h"
#endif
#include "kk_physical_device.h"
#include "kk_sampler.h"

#include "kosmickrisp/bridge/mtl_texture.h"
#if KK_PVG_TRACKING
#include "kosmickrisp/bridge/pvg/pvg_private.h"
#include "kosmickrisp/bridge/pvg/pvg_render.h"
#endif

#include "util/format/u_format.h"
#include "util/half_float.h"
#include "util/u_atomic.h"

static inline uint32_t
align_u32(uint32_t v, uint32_t a)
{
   assert(a != 0 && a == (a & -a));
   return (v + a - 1) & ~(a - 1);
}

static inline void *
desc_ubo_data(struct kk_descriptor_set *set, uint32_t binding, uint32_t elem,
              uint32_t *size_out)
{
   const struct kk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];

   uint32_t offset = binding_layout->offset + elem * binding_layout->stride;
   assert(offset < set->size);

   if (size_out != NULL)
      *size_out = set->size - offset;

   return (char *)set->mapped_ptr + offset;
}

static void
write_desc(struct kk_descriptor_set *set, uint32_t binding, uint32_t elem,
           const void *desc_data, size_t desc_size)
{
   ASSERTED uint32_t dst_size;
   void *dst = desc_ubo_data(set, binding, elem, &dst_size);
   assert(desc_size <= dst_size);
   memcpy(dst, desc_data, desc_size);
}

#if KK_RAY_QUERY
static void
write_accels(struct kk_descriptor_set *set, const VkWriteDescriptorSet *write)
{
   const VkWriteDescriptorSetAccelerationStructureKHR *as =
      vk_find_struct_const(write->pNext, WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
   for (uint32_t j = 0; j < write->descriptorCount; j++) {
      uint64_t id = (as && as->pAccelerationStructures &&
                     j < as->accelerationStructureCount)
                       ? kk_as_resource_id(as->pAccelerationStructures[j])
                       : 0;
      write_desc(set, write->dstBinding, write->dstArrayElement + j, &id, sizeof(id));
   }
}
#endif

#if KK_PVG
static inline uint64_t
pvg_get_or_place_tex_id(uint64_t *cached, mtl_texture *tex)
{
   uint64_t id = p_atomic_read(cached);
   if (unlikely(!id && tex)) {
      id = mtl_texture_get_gpu_resource_id(tex);
      if (id)
         p_atomic_set(cached, id);
   }
   return id;
}
#endif

#if KK_PVG_TRACKING
#define PVG_SLOT_WRITABLE 0x80000000u
#define PVG_SLOT_ID_MASK  0x7fffffffu

static void
pvg_push_add_id(struct kk_push_descriptor_set *push_set, uint32_t id,
                bool writable)
{
   if (!id || push_set->pvg_use_all)
      return;
   if (writable) {
      for (uint32_t i = 0; i < push_set->pvg_rw_id_count; i++) {
         if (push_set->pvg_rw_ids[i] == id)
            return;
      }
      if (push_set->pvg_rw_id_count < KK_PUSH_MAX_PVG_IDS) {
         push_set->pvg_rw_ids[push_set->pvg_rw_id_count++] = id;
      } else {
         push_set->pvg_use_all = true;
      }
      return;
   }
   for (uint32_t i = 0; i < push_set->pvg_id_count; i++) {
      if (push_set->pvg_ids[i] == id)
         return;
   }
   if (push_set->pvg_id_count < KK_PUSH_MAX_PVG_IDS) {
      push_set->pvg_ids[push_set->pvg_id_count++] = id;
   } else {
      push_set->pvg_use_all = true;
   }
}

static uint32_t
pvg_binding_slots_per_elem(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return 3;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return 1;
   default:
      return 0;
   }
}

static uint32_t
pvg_set_binding_slot_offset(const struct kk_descriptor_set_layout *layout,
                            uint32_t binding, uint32_t *per_elem_out)
{
   uint32_t offset = 0;
   for (uint32_t b = 0; b < binding; b++) {
      uint32_t per_elem = pvg_binding_slots_per_elem(layout->binding[b].type);
      offset += layout->binding[b].array_size * per_elem;
   }
   *per_elem_out = pvg_binding_slots_per_elem(layout->binding[binding].type);
   return offset;
}

static void
pvg_set_record_ids(struct kk_descriptor_set *set,
                   struct kk_push_descriptor_set *push_set, uint32_t binding,
                   uint32_t elem, const uint32_t *ids, uint32_t count,
                   bool writable)
{
   if (push_set) {
      for (uint32_t i = 0; i < count; i++)
         pvg_push_add_id(push_set, ids[i], writable);
      return;
   }
   uint32_t per_elem = 0;
   uint32_t base = pvg_set_binding_slot_offset(set->layout, binding, &per_elem);
   if (per_elem == 0)
      return;
   simple_mtx_lock(&set->pvg_lock);
   if (set->pvg_use_all || set->pvg_tex_slots == NULL) {
      simple_mtx_unlock(&set->pvg_lock);
      return;
   }
   uint32_t idx = base + elem * per_elem;
   if (idx + per_elem <= set->pvg_tex_slot_count) {
      bool changed = false;
      for (uint32_t i = 0; i < per_elem; i++) {
         uint32_t raw = i < count ? (ids[i] & PVG_SLOT_ID_MASK) : 0;
         uint32_t v = raw ? (raw | (writable ? PVG_SLOT_WRITABLE : 0u)) : 0u;
         if (set->pvg_tex_slots[idx + i] != v) {
            set->pvg_tex_slots[idx + i] = v;
            set->pvg_tex_dirty = true;
            changed = true;
         }
         if (v && idx + i + 1 > set->pvg_tex_max_used)
            set->pvg_tex_max_used = idx + i + 1;
      }
      if (changed)
         set->pvg_gen++;
   }
   simple_mtx_unlock(&set->pvg_lock);
}

static void
kk_descriptor_set_refresh_pvg_ids_locked(struct kk_descriptor_set *set)
{
   if (!set->pvg_tex_dirty)
      return;
   util_dynarray_clear(&set->pvg_unique_ids);
   util_dynarray_clear(&set->pvg_rw_unique_ids);
   uint32_t max_id = 0;
   for (uint32_t i = 0; i < set->pvg_tex_max_used; i++) {
      uint32_t id = set->pvg_tex_slots[i] & PVG_SLOT_ID_MASK;
      if (id > max_id)
         max_id = id;
   }
   if (max_id == 0) {
      set->pvg_tex_dirty = false;
      return;
   }
   uint64_t stack_bits[512];
   uint32_t words = (max_id / 64u) + 1u;
   uint64_t *bits = stack_bits;
   if (words <= ARRAY_SIZE(stack_bits)) {
      memset(stack_bits, 0, words * sizeof(uint64_t));
   } else {
      bits = calloc(words, sizeof(uint64_t));
      if (!bits) {
         set->pvg_use_all = true;
         set->pvg_tex_dirty = false;
         return;
      }
   }
   for (uint32_t i = 0; i < set->pvg_tex_max_used; i++) {
      uint32_t raw = set->pvg_tex_slots[i];
      if (!(raw & PVG_SLOT_WRITABLE))
         continue;
      uint32_t id = raw & PVG_SLOT_ID_MASK;
      if (!id)
         continue;
      uint64_t bit = 1ull << (id & 63u);
      if (!(bits[id >> 6] & bit)) {
         bits[id >> 6] |= bit;
         util_dynarray_append(&set->pvg_rw_unique_ids, id);
      }
   }
   for (uint32_t i = 0; i < set->pvg_tex_max_used; i++) {
      uint32_t raw = set->pvg_tex_slots[i];
      if (raw & PVG_SLOT_WRITABLE)
         continue;
      uint32_t id = raw & PVG_SLOT_ID_MASK;
      if (!id)
         continue;
      uint64_t bit = 1ull << (id & 63u);
      if (!(bits[id >> 6] & bit)) {
         bits[id >> 6] |= bit;
         util_dynarray_append(&set->pvg_unique_ids, id);
      }
   }
   if (bits != stack_bits)
      free(bits);
   set->pvg_tex_dirty = false;
}

void
kk_descriptor_set_emit_pvg_uses(struct kk_descriptor_set *set, void *encoder,
                                uint8_t stages)
{
   simple_mtx_lock(&set->pvg_lock);
   if (set->pvg_use_all) {
      simple_mtx_unlock(&set->pvg_lock);
      pvg_encoder_set_use_all(encoder);
      return;
   }
   if (pvg_encoder_has_cached_set(encoder, set, set->pvg_gen, stages)) {
      simple_mtx_unlock(&set->pvg_lock);
      return;
   }
   kk_descriptor_set_refresh_pvg_ids_locked(set);
   if (set->pvg_use_all) {
      simple_mtx_unlock(&set->pvg_lock);
      pvg_encoder_set_use_all(encoder);
      return;
   }
   uint32_t rw_count =
      util_dynarray_num_elements(&set->pvg_rw_unique_ids, uint32_t);
   if (rw_count > 0)
      pvg_encoder_use_rw_resource_ids(
         encoder, util_dynarray_begin(&set->pvg_rw_unique_ids), rw_count);
   uint32_t count = util_dynarray_num_elements(&set->pvg_unique_ids, uint32_t);
   if (count > 0) {
      if (stages & 1u)
         pvg_encoder_use_vs_resource_ids(
            encoder, util_dynarray_begin(&set->pvg_unique_ids), count);
      else
         pvg_encoder_use_resource_ids(
            encoder, util_dynarray_begin(&set->pvg_unique_ids), count);
   }
   pvg_encoder_cache_set(encoder, set, set->pvg_gen, stages);
   simple_mtx_unlock(&set->pvg_lock);
}

static void
pvg_batch_collect_tex(mtl_texture **batch, uint32_t *batch_n,
                      const uint64_t *cached, mtl_texture *tex)
{
   if (tex && p_atomic_read(cached) == 0) {
      batch[(*batch_n)++] = tex;
      if (*batch_n == 240u) {
         pvg_place_textures_batch(batch, *batch_n);
         *batch_n = 0;
      }
   }
}

static void
pvg_preplace_descriptor_writes(uint32_t count,
                               const VkWriteDescriptorSet *writes)
{
   mtl_texture *batch[240];
   uint32_t batch_n = 0;
   for (uint32_t w = 0; w < count; w++) {
      const VkWriteDescriptorSet *write = &writes[w];
      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
         bool is_input =
            write->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            const VkDescriptorImageInfo *info = &write->pImageInfo[j];
            if (!info || info->imageView == VK_NULL_HANDLE)
               continue;
            VK_FROM_HANDLE(kk_image_view, view, info->imageView);
            for (uint8_t p = 0; p < view->plane_count; p++) {
               if (is_input)
                  pvg_batch_collect_tex(batch, &batch_n,
                                        &view->planes[p].input_gpu_resource_id,
                                        view->planes[p].mtl_handle_input);
               else
                  pvg_batch_collect_tex(
                     batch, &batch_n, &view->planes[p].sampled_gpu_resource_id,
                     view->planes[p].mtl_handle_sampled);
            }
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            const VkDescriptorImageInfo *info = &write->pImageInfo[j];
            if (!info || info->imageView == VK_NULL_HANDLE)
               continue;
            VK_FROM_HANDLE(kk_image_view, view, info->imageView);
            pvg_batch_collect_tex(batch, &batch_n,
                                  &view->planes[0].storage_gpu_resource_id,
                                  view->planes[0].mtl_handle_storage);
         }
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            if (write->pTexelBufferView[j] == VK_NULL_HANDLE)
               continue;
            VK_FROM_HANDLE(kk_buffer_view, view, write->pTexelBufferView[j]);
            pvg_batch_collect_tex(batch, &batch_n, &view->texel_buffer_gpu_id,
                                  view->mtl_texel_buffer_handle);
         }
         break;
      default:
         break;
      }
   }
   if (batch_n > 0)
      pvg_place_textures_batch(batch, batch_n);
}

static void
pvg_preplace_template(const struct vk_descriptor_update_template *template,
                      const void *data)
{
   mtl_texture *batch[240];
   uint32_t batch_n = 0;
   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
         bool is_input = entry->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               data + entry->offset + j * entry->stride;
            if (!info || info->imageView == VK_NULL_HANDLE)
               continue;
            VK_FROM_HANDLE(kk_image_view, view, info->imageView);
            for (uint8_t p = 0; p < view->plane_count; p++) {
               if (is_input)
                  pvg_batch_collect_tex(batch, &batch_n,
                                        &view->planes[p].input_gpu_resource_id,
                                        view->planes[p].mtl_handle_input);
               else
                  pvg_batch_collect_tex(
                     batch, &batch_n, &view->planes[p].sampled_gpu_resource_id,
                     view->planes[p].mtl_handle_sampled);
            }
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               data + entry->offset + j * entry->stride;
            if (!info || info->imageView == VK_NULL_HANDLE)
               continue;
            VK_FROM_HANDLE(kk_image_view, view, info->imageView);
            pvg_batch_collect_tex(batch, &batch_n,
                                  &view->planes[0].storage_gpu_resource_id,
                                  view->planes[0].mtl_handle_storage);
         }
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkBufferView *bview =
               data + entry->offset + j * entry->stride;
            if (*bview == VK_NULL_HANDLE)
               continue;
            VK_FROM_HANDLE(kk_buffer_view, view, *bview);
            pvg_batch_collect_tex(batch, &batch_n, &view->texel_buffer_gpu_id,
                                  view->mtl_texel_buffer_handle);
         }
         break;
      default:
         break;
      }
   }
   if (batch_n > 0)
      pvg_place_textures_batch(batch, batch_n);
}
#endif

static void
get_sampled_image_view_desc(VkDescriptorType descriptor_type,
                            const VkDescriptorImageInfo *const info, void *dst,
                            size_t dst_size, bool is_input_attachment)
{
   struct kk_sampled_image_descriptor desc[3] = {};
   uint8_t plane_count = 1;

   if (descriptor_type != VK_DESCRIPTOR_TYPE_SAMPLER && info &&
       info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_image_view, view, info->imageView);

      plane_count = view->plane_count;
      if (KK_REMOTE && KK_EXPERIMENTAL(PRECISE_BILINEAR) &&
          !is_input_attachment && plane_count == 1 &&
          view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D &&
          view->vk.image->image_type == VK_IMAGE_TYPE_2D &&
          view->vk.image->samples == VK_SAMPLE_COUNT_1_BIT &&
          view->vk.level_count == 1 &&
          view->vk.min_lod <= view->vk.base_mip_level &&
          (view->vk.format == VK_FORMAT_R8G8B8A8_UNORM ||
           view->vk.format == VK_FORMAT_B8G8R8A8_UNORM)) {
         desc[0].bilinear_size[0] = view->vk.extent.width;
         desc[0].bilinear_size[1] = view->vk.extent.height;
      }
      for (uint8_t plane = 0; plane < plane_count; plane++) {
         if (is_input_attachment) {
#if KK_PVG
            uint64_t gpu_id = pvg_get_or_place_tex_id(
               &view->planes[plane].input_gpu_resource_id,
               view->planes[plane].mtl_handle_input);
            assert(gpu_id);
            desc[plane].image_gpu_resource_id = gpu_id;
#else
            assert(view->planes[plane].input_gpu_resource_id);
            desc[plane].image_gpu_resource_id =
               view->planes[plane].input_gpu_resource_id;
#endif
         } else {
#if KK_PVG
            uint64_t gpu_id = pvg_get_or_place_tex_id(
               &view->planes[plane].sampled_gpu_resource_id,
               view->planes[plane].mtl_handle_sampled);
            assert(gpu_id);
            desc[plane].image_gpu_resource_id = gpu_id;
#else
            assert(view->planes[plane].sampled_gpu_resource_id);
            desc[plane].image_gpu_resource_id =
               view->planes[plane].sampled_gpu_resource_id;
#endif
         }

#if KK_REMOTE
         if (container_of(view->vk.image, struct kk_image, vk)->tiles && !is_input_attachment)
            desc[plane].residency_gpu_resource_id = view->has_codes
               ? view->planes[plane].sampled_codes_id : desc[plane].image_gpu_resource_id;
#endif

         float min_lod = MAX2(view->vk.min_lod - view->vk.base_mip_level, 0.0);
         desc[plane].image_min_lod_fp16 = _mesa_float_to_half(min_lod);
         desc[plane].image_min_lod_uint16 = min_lod;
      }
   }

   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      VK_FROM_HANDLE(kk_sampler, sampler, info->sampler);

      if (KK_REMOTE && KK_EXPERIMENTAL(PRECISE_BILINEAR) &&
          !sampler->vk.flags && !sampler->vk.ycbcr_conversion &&
          !sampler->has_border) {
         const struct mtl_sampler_packed *s = &sampler->planes[0].hw->key;
         desc[0].bilinear_sampler =
            s->normalized_coordinates && s->max_anisotropy == 1 &&
            s->mode_u == MTL_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE &&
            s->mode_v == MTL_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE &&
            s->min_filter == MTL_SAMPLER_MIN_MAG_FILTER_LINEAR &&
            s->mag_filter == MTL_SAMPLER_MIN_MAG_FILTER_LINEAR &&
            s->reduction_mode == MTL_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE &&
            s->compare_func == MTL_COMPARE_FUNCTION_ALWAYS;
      }

      if (sampler->has_border)
         assert(plane_count == 1);
      else
         plane_count = MAX2(plane_count, sampler->plane_count);

      for (uint8_t plane = 0; plane < plane_count; plane++) {
         /* We need to replicate the last sampler plane out to all image
          * planes due to sampler table entry limitations. See
          * nvk_CreateSampler in nvk_sampler.c for more details.
          */
         uint8_t sampler_plane = MIN2(plane, sampler->plane_count - 1u);
         assert(sampler->planes[sampler_plane].hw->handle);
         desc[plane].sampler_index = sampler->planes[sampler_plane].hw->index;
         desc[plane].sampler_lod_bias_fp16 = sampler->lod_bias_fp16;
         desc[plane].sampler_lod_min_fp16 = sampler->lod_min_fp16;
         desc[plane].sampler_lod_max_fp16 = sampler->lod_max_fp16;
         desc[plane].clamp_0_sampler_index_or_negative = -1;
      }

      if (sampler->has_border) {
         assert(sampler->plane_count == 2);
         desc[0].clamp_0_sampler_index_or_negative =
            sampler->planes[1].hw->index;

         assert(desc[0].clamp_0_sampler_index_or_negative >= 0 &&
                "we have a border colour");

         static_assert(sizeof(desc[0].border) == sizeof(sampler->custom_border),
                       "fixed format");

         memcpy(desc[0].border, sampler->custom_border.uint32,
                sizeof(sampler->custom_border));
      }
   }

   assert(sizeof(desc[0]) * plane_count <= dst_size);
   memcpy(dst, desc, sizeof(desc[0]) * plane_count);
}

static void
write_sampled_image_view_desc(struct kk_descriptor_set *set,
                              UNUSED struct kk_push_descriptor_set *push_set,
                              const VkDescriptorImageInfo *const _info,
                              uint32_t binding, uint32_t elem,
                              VkDescriptorType descriptor_type)
{
   VkDescriptorImageInfo info = *_info;

   struct kk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      if (binding_layout->immutable_samplers != NULL) {
         info.sampler =
            kk_sampler_to_handle(binding_layout->immutable_samplers[elem]);
      }
   }

   uint32_t dst_size;
   void *dst = desc_ubo_data(set, binding, elem, &dst_size);
   get_sampled_image_view_desc(
      descriptor_type, &info, dst, dst_size,
      descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);

#if KK_PVG_TRACKING
   uint32_t ids[3] = {0, 0, 0};
   uint32_t id_count = 0;
   if (descriptor_type != VK_DESCRIPTOR_TYPE_SAMPLER &&
       info.imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_image_view, view, info.imageView);
      bool is_input = descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
      id_count = view->plane_count;
      for (uint8_t plane = 0; plane < view->plane_count; plane++) {
         mtl_texture *tex = is_input ? view->planes[plane].mtl_handle_input
                                     : view->planes[plane].mtl_handle_sampled;
         ids[plane] = pvg_texture_resource_id(tex, NULL);
      }
   }
   pvg_set_record_ids(set, push_set, binding, elem, ids, id_count, false);
#endif
}

static void
get_storage_image_view_desc(
   struct kk_descriptor_set_binding_layout *binding_layout,
   const VkDescriptorImageInfo *const info, void *dst, size_t dst_size)
{
   struct kk_storage_image_descriptor desc = {};

   if (info && info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_image_view, view, info->imageView);

#if KK_SHADER_2D_VIEW_OF_3D
      if (kk_image_view_is_2d_slice(view))
         desc.slice_plus_one = view->vk.storage.z_slice_offset + 1;
#if KK_SPARSE_R64
      const struct kk_image *image = container_of(view->vk.image, struct kk_image, vk);
      /* A sparse image on tiled resources has no buffer behind it. */
      if (image->sparse_buffer) {
         VkExtent3D e = view->vk.extent;
         desc.slice_plus_one = view->vk.image->image_type == VK_IMAGE_TYPE_3D
            ? view->vk.storage.z_slice_count : view->vk.layer_count;
         desc.sparse_extent = e.width | (e.height << 16);
         desc.sparse.page_map = kosm_sparse_page_map(image->sparse_buffer);
         desc.sparse.resource_base = image->planes[0].addr;
         if (view->vk.base_mip_level < image->sparse_tail_lod)
            desc.sparse_extent |= KK_R64_TILED;
      }
#endif
#endif

      /* Storage images are always single plane */
      assert(view->plane_count == 1);
      uint8_t plane = 0;

#if KK_PVG
      uint64_t gpu_id = pvg_get_or_place_tex_id(
         &view->planes[plane].storage_gpu_resource_id,
         view->planes[plane].mtl_handle_storage);
      assert(gpu_id);
      desc.image_gpu_resource_id = gpu_id;
#else
      assert(view->planes[plane].storage_gpu_resource_id);
      desc.image_gpu_resource_id = view->planes[plane].storage_gpu_resource_id;
#endif
#if KK_REMOTE
      if (container_of(view->vk.image, struct kk_image, vk)->tiles)
         desc.residency_gpu_resource_id =
            view->has_codes ? view->planes[plane].storage_codes_id : desc.image_gpu_resource_id;
#endif
   }

   uint32_t size = kk_storage_image_desc_size();
   assert(size <= dst_size);
   memcpy(dst, &desc, size);
}

static void
write_storage_image_view_desc(struct kk_descriptor_set *set,
                              UNUSED struct kk_push_descriptor_set *push_set,
                              const VkDescriptorImageInfo *const info,
                              uint32_t binding, uint32_t elem)
{
   uint32_t dst_size;
   void *dst = desc_ubo_data(set, binding, elem, &dst_size);
   struct kk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   get_storage_image_view_desc(binding_layout, info, dst, dst_size);

#if KK_PVG_TRACKING
   uint32_t id = 0;
   if (info && info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_image_view, view, info->imageView);
      id = pvg_texture_resource_id(view->planes[0].mtl_handle_storage, NULL);
   }
   pvg_set_record_ids(set, push_set, binding, elem, &id, id ? 1u : 0u, true);
#endif
}

static void
write_buffer_desc(struct kk_descriptor_set *set,
                  const VkDescriptorBufferInfo *const info, uint32_t binding,
                  uint32_t elem)
{
   VK_FROM_HANDLE(kk_buffer, buffer, info->buffer);

   const struct kk_addr_range addr_range =
      kk_buffer_addr_range(buffer, info->offset, info->range);
   assert(addr_range.range <= UINT32_MAX);

   const struct kk_buffer_address desc = {
      .base_addr = addr_range.addr,
      .size = addr_range.range,
   };
   write_desc(set, binding, elem, &desc, sizeof(desc));
}

static void
write_dynamic_buffer_desc(struct kk_descriptor_set *set,
                          const VkDescriptorBufferInfo *const info,
                          uint32_t binding, uint32_t elem)
{
   VK_FROM_HANDLE(kk_buffer, buffer, info->buffer);
   const struct kk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];

   const struct kk_addr_range addr_range =
      kk_buffer_addr_range(buffer, info->offset, info->range);
   assert(addr_range.range <= UINT32_MAX);

   struct kk_buffer_address *desc =
      &set->dynamic_buffers[binding_layout->dynamic_buffer_index + elem];
   *desc = (struct kk_buffer_address){
      .base_addr = addr_range.addr,
      .size = addr_range.range,
   };
}

#if KK_REMOTE
/* Where the residency codes of a sparse buffer's view are (kk_tiled.h) */
static void
texel_buffer_residency(struct kk_texel_buffer_descriptor *desc, const struct kk_buffer_view *view)
{
   const struct kk_buffer *buffer = container_of(view->vk.buffer, struct kk_buffer, vk);
   if (!buffer->residency_gpu_resource_id)
      return;
   desc->residency_gpu_resource_id = buffer->residency_gpu_resource_id;
   desc->residency_tile = (uint32_t)(view->texture_offset_B / KK_TILE_B);
   desc->residency_at = (uint32_t)(view->texture_offset_B % KK_TILE_B) | (uint32_t)view->texel_log2_B << 16;
}
#endif

static void
write_buffer_view_desc(struct kk_descriptor_set *set,
                       UNUSED struct kk_push_descriptor_set *push_set,
                       const VkBufferView bufferView, uint32_t binding,
                       uint32_t elem)
{
   struct kk_texel_buffer_descriptor desc = {};
#if KK_PVG_TRACKING
   uint32_t id = 0;
#endif
   if (bufferView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_buffer_view, view, bufferView);

      if (kk_format_is_r64_integer(view->vk.format) &&
          !view->mtl_texel_buffer_handle) {
         desc.r64_address = vk_buffer_address(view->vk.buffer, view->vk.offset);
         desc.r64_elements = view->vk.elements;
#if KK_SPARSE_R64
         if (view->vk.buffer->create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) {
            const struct kk_buffer *buf = container_of(view->vk.buffer, struct kk_buffer, vk);
            desc.sparse.page_map = kosm_sparse_page_map(buf->metal.handle);
            desc.sparse.resource_base = buf->vk.device_address;
         }
#endif
#if KK_REMOTE
         texel_buffer_residency(&desc, view);
#endif
      } else {
         assert(view->mtl_texel_buffer_handle);
         desc.layout =
            (view->three_component ? KK_TEXEL_BUFFER_THREE_COMPONENT : 0u) |
            ((uint32_t)view->first_texel << KK_TEXEL_BUFFER_FIRST_SHIFT);
#if KK_REMOTE
         texel_buffer_residency(&desc, view);
#endif
#if KK_PVG
         uint64_t gpu_id = pvg_get_or_place_tex_id(&view->texel_buffer_gpu_id,
                                                   view->mtl_texel_buffer_handle);
         assert(gpu_id);
         desc.image_gpu_resource_id = gpu_id;
#if KK_PVG_TRACKING
         id = pvg_texture_resource_id(view->mtl_texel_buffer_handle, NULL);
#endif
#else
         assert(view->texel_buffer_gpu_id);
         desc.image_gpu_resource_id = view->texel_buffer_gpu_id;
#endif
      }
   }
   write_desc(set, binding, elem, &desc, kk_texel_buffer_desc_size());
#if KK_PVG_TRACKING
   bool writable =
      (push_set ? push_set->layout : set->layout)->binding[binding].type ==
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   pvg_set_record_ids(set, push_set, binding, elem, &id, id ? 1u : 0u,
                      writable);
#endif
}

static void
write_inline_uniform_data(struct kk_descriptor_set *set,
                          const VkWriteDescriptorSetInlineUniformBlock *info,
                          uint32_t binding, uint32_t offset)
{
   assert(set->layout->binding[binding].stride == 1);
   write_desc(set, binding, offset, info->pData, info->dataSize);
}

VKAPI_ATTR void VKAPI_CALL
kk_UpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                        const VkWriteDescriptorSet *pDescriptorWrites,
                        uint32_t descriptorCopyCount,
                        const VkCopyDescriptorSet *pDescriptorCopies)
{
#if KK_PVG_TRACKING
   pvg_preplace_descriptor_writes(descriptorWriteCount, pDescriptorWrites);
#endif
   for (uint32_t w = 0; w < descriptorWriteCount; w++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[w];
      VK_FROM_HANDLE(kk_descriptor_set, set, write->dstSet);

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampled_image_view_desc(
               set, NULL, write->pImageInfo + j, write->dstBinding,
               write->dstArrayElement + j, write->descriptorType);
         }
         break;

#if KK_RAY_QUERY
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         write_accels(set, write);
         break;
#endif
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_storage_image_view_desc(set, NULL, write->pImageInfo + j,
                                          write->dstBinding,
                                          write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer_view_desc(set, NULL, write->pTexelBufferView[j],
                                   write->dstBinding,
                                   write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer_desc(set, write->pBufferInfo + j, write->dstBinding,
                              write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_dynamic_buffer_desc(set, write->pBufferInfo + j,
                                      write->dstBinding,
                                      write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
         const VkWriteDescriptorSetInlineUniformBlock *write_inline =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         assert(write_inline->dataSize == write->descriptorCount);
         write_inline_uniform_data(set, write_inline, write->dstBinding,
                                   write->dstArrayElement);
         break;
      }

      default:
         break;
      }
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(kk_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(kk_descriptor_set, dst, copy->dstSet);

      const struct kk_descriptor_set_binding_layout *src_binding_layout =
         &src->layout->binding[copy->srcBinding];
      const struct kk_descriptor_set_binding_layout *dst_binding_layout =
         &dst->layout->binding[copy->dstBinding];

      if (dst_binding_layout->stride > 0 && src_binding_layout->stride > 0) {
         for (uint32_t j = 0; j < copy->descriptorCount; j++) {
            ASSERTED uint32_t dst_max_size, src_max_size;
            void *dst_map = desc_ubo_data(
               dst, copy->dstBinding, copy->dstArrayElement + j, &dst_max_size);
            const void *src_map = desc_ubo_data(
               src, copy->srcBinding, copy->srcArrayElement + j, &src_max_size);
            const uint32_t copy_size =
               MIN2(dst_binding_layout->stride, src_binding_layout->stride);
            assert(copy_size <= dst_max_size && copy_size <= src_max_size);
            memcpy(dst_map, src_map, copy_size);
         }
      }

      switch (src_binding_layout->type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
         const uint32_t dst_dyn_start =
            dst_binding_layout->dynamic_buffer_index + copy->dstArrayElement;
         const uint32_t src_dyn_start =
            src_binding_layout->dynamic_buffer_index + copy->srcArrayElement;
         typed_memcpy(&dst->dynamic_buffers[dst_dyn_start],
                      &src->dynamic_buffers[src_dyn_start],
                      copy->descriptorCount);
         break;
      }
      default:
         break;
      }

#if KK_PVG_TRACKING
      struct kk_descriptor_set *first =
         (uintptr_t)src < (uintptr_t)dst ? src : dst;
      struct kk_descriptor_set *second = first == src ? dst : src;
      simple_mtx_lock(&first->pvg_lock);
      if (second != first)
         simple_mtx_lock(&second->pvg_lock);
      if (!dst->pvg_use_all && dst->pvg_tex_slots) {
         if (src->pvg_use_all) {
            dst->pvg_use_all = true;
         } else if (src->pvg_tex_slots) {
            uint32_t src_per = 0, dst_per = 0;
            uint32_t src_base = pvg_set_binding_slot_offset(
               src->layout, copy->srcBinding, &src_per);
            uint32_t dst_base = pvg_set_binding_slot_offset(
               dst->layout, copy->dstBinding, &dst_per);
            if (dst_per > 0 && src_per == dst_per) {
               uint32_t s_off = src_base + copy->srcArrayElement * src_per;
               uint32_t d_off = dst_base + copy->dstArrayElement * dst_per;
               uint32_t n = copy->descriptorCount * dst_per;
               if (s_off + n <= src->pvg_tex_slot_count &&
                   d_off + n <= dst->pvg_tex_slot_count) {
                  memcpy(&dst->pvg_tex_slots[d_off],
                         &src->pvg_tex_slots[s_off], n * sizeof(uint32_t));
                  dst->pvg_tex_max_used =
                     MAX2(dst->pvg_tex_max_used, d_off + n);
                  dst->pvg_tex_dirty = true;
                  dst->pvg_gen++;
               }
            } else if (dst_per > 0) {
               dst->pvg_use_all = true;
            }
         }
      }
      if (second != first)
         simple_mtx_unlock(&second->pvg_lock);
      simple_mtx_unlock(&first->pvg_lock);
#endif
   }
}

void
kk_push_descriptor_set_update(struct kk_push_descriptor_set *push_set,
                              uint32_t write_count,
                              const VkWriteDescriptorSet *writes)
{
   struct kk_descriptor_set_layout *layout = push_set->layout;
   assert(layout->non_variable_descriptor_buffer_size < sizeof(push_set->data));
   struct kk_descriptor_set set = {
      .layout = push_set->layout,
      .size = sizeof(push_set->data),
      .mapped_ptr = push_set->data,
   };

#if KK_PVG_TRACKING
   pvg_preplace_descriptor_writes(write_count, writes);
#endif

   for (uint32_t w = 0; w < write_count; w++) {
      const VkWriteDescriptorSet *write = &writes[w];
      assert(write->dstSet == VK_NULL_HANDLE);

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampled_image_view_desc(
               &set, push_set, write->pImageInfo + j, write->dstBinding,
               write->dstArrayElement + j, write->descriptorType);
         }
         break;

#if KK_RAY_QUERY
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         write_accels(&set, write);
         break;
#endif
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_storage_image_view_desc(&set, push_set, write->pImageInfo + j,
                                          write->dstBinding,
                                          write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer_view_desc(&set, push_set, write->pTexelBufferView[j],
                                   write->dstBinding,
                                   write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer_desc(&set, write->pBufferInfo + j, write->dstBinding,
                              write->dstArrayElement + j);
         }
         break;

      default:
         break;
      }
   }
}

static void kk_descriptor_pool_free(struct kk_descriptor_pool *pool,
                                    uint64_t addr, uint64_t size);

void
kk_descriptor_pool_set_label(struct kk_descriptor_pool *pool, const char *label)
{
   if (pool->bo)
      kk_bo_set_label(pool->bo, label);
}

static inline void
kk_desc_set_object_base_finish(struct kk_descriptor_set *set)
{
   if (unlikely(set->base.object_name != NULL ||
                set->base.private_data.root != 0))
      vk_object_base_finish(&set->base);
}

static inline void
kk_descriptor_set_pvg_fini(UNUSED struct kk_descriptor_set *set)
{
#if KK_PVG_TRACKING
   free(set->pvg_tex_slots);
   util_dynarray_fini(&set->pvg_unique_ids);
   util_dynarray_fini(&set->pvg_rw_unique_ids);
   simple_mtx_destroy(&set->pvg_lock);
#endif
}

static inline void
kk_descriptor_set_pvg_init(UNUSED struct kk_descriptor_set *set,
                           UNUSED struct kk_descriptor_set_layout *layout,
                           UNUSED uint32_t variable_count)
{
#if KK_PVG_TRACKING
#define KK_PVG_MAX_TRACKED_SLOTS 262144u
   simple_mtx_init(&set->pvg_lock, mtx_plain);
   {
      uint64_t total_slots = 0;
      for (uint32_t b = 0; b < layout->binding_count; b++) {
         uint32_t per_elem = pvg_binding_slots_per_elem(layout->binding[b].type);
         if (per_elem == 0)
            continue;
         uint32_t count = layout->binding[b].array_size;
         if (layout->binding[b].flags &
             VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
            count = variable_count;
         total_slots += (uint64_t)count * per_elem;
         if (total_slots > KK_PVG_MAX_TRACKED_SLOTS) {
            set->pvg_use_all = true;
            break;
         }
      }
      if (!set->pvg_use_all && total_slots > 0) {
         set->pvg_tex_slots = calloc((size_t)total_slots, sizeof(uint32_t));
         if (set->pvg_tex_slots)
            set->pvg_tex_slot_count = (uint32_t)total_slots;
         else
            set->pvg_use_all = true;
      }
   }
   util_dynarray_init(&set->pvg_unique_ids, NULL);
   util_dynarray_init(&set->pvg_rw_unique_ids, NULL);
#endif
}

static inline uint8_t *
kk_desc_set_slab_data(struct kk_desc_set_slab *slab)
{
   return (uint8_t *)slab + align_u32((uint32_t)sizeof(*slab), 8u);
}

static struct kk_descriptor_set *
kk_desc_set_slab_alloc(struct kk_device *dev, struct kk_descriptor_pool *pool,
                       uint32_t mem_size)
{
   const uint32_t aligned = align_u32(mem_size, 8u);
   if (unlikely(aligned > KK_DESC_SET_SLAB_SIZE))
      return NULL;

   struct kk_desc_set_slab *slab = pool->cur_slab;
   while (slab != NULL) {
      if (slab->used <= slab->capacity && aligned <= slab->capacity - slab->used) {
         void *ptr = kk_desc_set_slab_data(slab) + slab->used;
         slab->used += aligned;
         pool->cur_slab = slab;
         return (struct kk_descriptor_set *)ptr;
      }
      if (slab->link.next == &pool->set_slabs)
         break;
      slab = list_entry(slab->link.next, struct kk_desc_set_slab, link);
   }

   const uint32_t hdr_size = align_u32((uint32_t)sizeof(*slab), 8u);
   slab = vk_alloc(&dev->vk.alloc, hdr_size + KK_DESC_SET_SLAB_SIZE, 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (unlikely(slab == NULL))
      return NULL;

   slab->capacity = KK_DESC_SET_SLAB_SIZE;
   slab->used = aligned;
   list_addtail(&slab->link, &pool->set_slabs);
   pool->cur_slab = slab;
   pool->slab_bytes += slab->capacity;
   return (struct kk_descriptor_set *)kk_desc_set_slab_data(slab);
}

static void
kk_desc_set_slab_rewind(struct kk_descriptor_pool *pool,
                        struct kk_desc_set_slab *saved_slab,
                        uint32_t saved_used)
{
   if (list_is_empty(&pool->set_slabs)) {
      pool->cur_slab = NULL;
      return;
   }
   if (saved_slab == NULL) {
      list_for_each_entry(struct kk_desc_set_slab, slab, &pool->set_slabs, link)
         slab->used = 0u;
      pool->cur_slab =
         list_first_entry(&pool->set_slabs, struct kk_desc_set_slab, link);
      return;
   }
   saved_slab->used = saved_used;
   struct list_head *pos = saved_slab->link.next;
   while (pos != &pool->set_slabs) {
      struct kk_desc_set_slab *slab =
         list_entry(pos, struct kk_desc_set_slab, link);
      slab->used = 0u;
      pos = pos->next;
   }
   pool->cur_slab = saved_slab;
}

static void
kk_desc_set_slabs_reset(struct kk_device *dev, struct kk_descriptor_pool *pool)
{
   if (list_is_empty(&pool->set_slabs)) {
      pool->cur_slab = NULL;
      return;
   }

   const uint64_t scaled = (uint64_t)pool->max_sets * 128u;
   const uint64_t cap = MAX2(256u * 1024u, MIN2(4u * 1024u * 1024u, scaled));
   uint64_t kept_bytes = 0;
   struct kk_desc_set_slab *first = NULL;

   list_for_each_entry_safe(struct kk_desc_set_slab, slab, &pool->set_slabs,
                            link) {
      if (first == NULL || kept_bytes + slab->capacity <= cap) {
         slab->used = 0u;
         kept_bytes += slab->capacity;
         if (first == NULL)
            first = slab;
      } else {
         list_del(&slab->link);
         pool->slab_bytes -= slab->capacity;
         vk_free(&dev->vk.alloc, slab);
      }
   }
   pool->cur_slab = first;
}

static void
kk_desc_set_slabs_destroy(struct kk_device *dev,
                          struct kk_descriptor_pool *pool)
{
   list_for_each_entry_safe(struct kk_desc_set_slab, slab, &pool->set_slabs,
                            link) {
      list_del(&slab->link);
      vk_free(&dev->vk.alloc, slab);
   }
   pool->cur_slab = NULL;
   pool->slab_bytes = 0;
}

static void
kk_desc_set_freelist_destroy(struct kk_device *dev,
                             struct kk_descriptor_pool *pool)
{
   list_for_each_entry_safe(struct kk_descriptor_set, set, &pool->free_set_objs,
                            link) {
      list_del(&set->link);
      vk_free(&dev->vk.alloc, set);
   }
   pool->free_set_obj_count = 0u;
}

static struct kk_descriptor_set *
kk_descriptor_set_alloc_obj(struct kk_device *dev,
                            struct kk_descriptor_pool *pool,
                            struct kk_descriptor_set_layout *layout,
                            uint32_t mem_size, uint8_t *alloc_kind_out)
{
   struct kk_descriptor_set *set = NULL;

   if (!pool->can_free && kk_cmd_reset_pool_enabled()) {
      set = kk_desc_set_slab_alloc(dev, pool, mem_size);
      if (likely(set != NULL)) {
         memset(set, 0, mem_size);
         vk_object_base_init(&dev->vk, &set->base,
                             VK_OBJECT_TYPE_DESCRIPTOR_SET);
         *alloc_kind_out = KK_DESC_SET_ALLOC_SLAB;
         return set;
      }
   } else if (pool->can_free && layout->vk.dynamic_descriptor_count == 0 &&
              kk_cmd_reset_pool_enabled()) {
      if (!list_is_empty(&pool->free_set_objs)) {
         set = list_first_entry(&pool->free_set_objs,
                                struct kk_descriptor_set, link);
         list_del(&set->link);
         pool->free_set_obj_count--;
         memset(set, 0, mem_size);
         vk_object_base_init(&dev->vk, &set->base,
                             VK_OBJECT_TYPE_DESCRIPTOR_SET);
         *alloc_kind_out = KK_DESC_SET_ALLOC_FREELIST;
         return set;
      }
      set = vk_object_zalloc(&dev->vk, NULL, mem_size,
                             VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (set != NULL)
         *alloc_kind_out = KK_DESC_SET_ALLOC_FREELIST;
      return set;
   }

   set = vk_object_zalloc(&dev->vk, NULL, mem_size,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
   if (set != NULL)
      *alloc_kind_out = KK_DESC_SET_ALLOC_HEAP;
   return set;
}

static void
kk_descriptor_set_free_obj(struct kk_device *dev,
                           struct kk_descriptor_pool *pool,
                           struct kk_descriptor_set *set, bool recycle)
{
   kk_desc_set_object_base_finish(set);

   if (set->alloc_kind == KK_DESC_SET_ALLOC_SLAB)
      return;

   if (recycle && set->alloc_kind == KK_DESC_SET_ALLOC_FREELIST &&
       kk_cmd_reset_pool_enabled() &&
       pool->free_set_obj_count < KK_DESC_SET_FREE_MAX) {
      list_add(&set->link, &pool->free_set_objs);
      pool->free_set_obj_count++;
      return;
   }

   vk_free(&dev->vk.alloc, set);
}

static void
kk_descriptor_set_init_immutable_samplers(
   struct kk_descriptor_set *set, struct kk_descriptor_set_layout *layout,
   uint32_t variable_count)
{
   if (likely(!layout->has_immutable_samplers))
      return;

   for (uint32_t b = 0; b < layout->binding_count; b++) {
      if (layout->binding[b].type != VK_DESCRIPTOR_TYPE_SAMPLER &&
          layout->binding[b].type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
         continue;

      if (layout->binding[b].immutable_samplers == NULL)
         continue;

      uint32_t array_size = layout->binding[b].array_size;
      if (layout->binding[b].flags &
          VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
         array_size = variable_count;

      const VkDescriptorImageInfo empty = {};
      for (uint32_t j = 0; j < array_size; j++) {
         write_sampled_image_view_desc(set, NULL, &empty, b, j,
                                       layout->binding[b].type);
      }
   }
}

static void
kk_descriptor_set_destroy(struct kk_device *dev,
                          struct kk_descriptor_pool *pool,
                          struct kk_descriptor_set *set)
{
   list_del(&set->link);
   if (set->size > 0 && !pool->use_bump)
      kk_descriptor_pool_free(pool, set->addr, set->size);
   kk_descriptor_set_pvg_fini(set);
   vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);
   kk_descriptor_set_free_obj(dev, pool, set, true);
}

static void
kk_descriptor_pool_release_sets(struct kk_device *dev,
                                struct kk_descriptor_pool *pool, bool recycle)
{
   struct kk_descriptor_set_layout *run_layout = NULL;
   uint32_t run_count = 0;

   list_for_each_entry_safe(struct kk_descriptor_set, set, &pool->sets, link) {
      struct kk_descriptor_set_layout *layout = set->layout;
      list_del(&set->link);
      kk_descriptor_set_pvg_fini(set);
      kk_descriptor_set_free_obj(dev, pool, set, recycle);

      if (layout == run_layout) {
         run_count++;
      } else {
         if (run_layout != NULL) {
            if (p_atomic_add_return(&run_layout->vk.ref_cnt,
                                    (uint32_t)(0u - run_count)) == 0)
               run_layout->vk.destroy(&dev->vk, &run_layout->vk);
         }
         run_layout = layout;
         run_count = 1;
      }
   }

   if (run_layout != NULL) {
      if (p_atomic_add_return(&run_layout->vk.ref_cnt,
                              (uint32_t)(0u - run_count)) == 0)
         run_layout->vk.destroy(&dev->vk, &run_layout->vk);
   }

   list_inithead(&pool->sets);
}

static void
kk_destroy_descriptor_pool(struct kk_device *dev,
                           const VkAllocationCallbacks *pAllocator,
                           struct kk_descriptor_pool *pool)
{
   kk_descriptor_pool_release_sets(dev, pool, false);
   kk_desc_set_freelist_destroy(dev, pool);
   kk_desc_set_slabs_destroy(dev, pool);

   if (!pool->use_bump)
      util_vma_heap_finish(&pool->heap);

   if (pool->bo != NULL)
      kk_destroy_bo(dev, pool->bo);

   vk_object_free(&dev->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateDescriptorPool(VkDevice _device,
                        const VkDescriptorPoolCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   struct kk_descriptor_pool *pool;
   VkResult result = VK_SUCCESS;

   pool = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool),
                           VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);
   list_inithead(&pool->set_slabs);
   list_inithead(&pool->free_set_objs);
   list_inithead(&pool->heap.holes);

   pool->can_free =
      (pCreateInfo->flags & VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT) !=
      0;
   pool->use_bump = !pool->can_free && kk_cmd_reset_pool_enabled();
   pool->max_sets = pCreateInfo->maxSets;
   pool->bump_offset = 0;

   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);

   uint32_t max_align = 0;
   for (unsigned i = 0; i < pCreateInfo->poolSizeCount; ++i) {
      const VkMutableDescriptorTypeListEXT *type_list = NULL;
      if (pCreateInfo->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          mutable_info && i < mutable_info->mutableDescriptorTypeListCount)
         type_list = &mutable_info->pMutableDescriptorTypeLists[i];

      uint32_t stride, alignment;
      kk_descriptor_stride_align_for_type(pCreateInfo->pPoolSizes[i].type,
                                          type_list, &stride, &alignment);
      max_align = MAX2(max_align, alignment);
   }

   uint64_t mem_size = 0;
   for (unsigned i = 0; i < pCreateInfo->poolSizeCount; ++i) {
      const VkMutableDescriptorTypeListEXT *type_list = NULL;
      if (pCreateInfo->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          mutable_info && i < mutable_info->mutableDescriptorTypeListCount)
         type_list = &mutable_info->pMutableDescriptorTypeLists[i];

      uint32_t stride, alignment;
      kk_descriptor_stride_align_for_type(pCreateInfo->pPoolSizes[i].type,
                                          type_list, &stride, &alignment);
      mem_size +=
         MAX2(stride, max_align) * pCreateInfo->pPoolSizes[i].descriptorCount;
   }

   /* Individual descriptor sets are aligned to the min UBO alignment to
    * ensure that we don't end up with unaligned data access in any shaders.
    * This means that each descriptor buffer allocated may burn up to 16B of
    * extra space to get the right alignment.  (Technically, it's at most 28B
    * because we're always going to start at least 4B aligned but we're being
    * conservative here.)  Allocate enough extra space that we can chop it
    * into maxSets pieces and align each one of them to 32B.
    */
   mem_size += kk_min_cbuf_alignment() * pCreateInfo->maxSets;

   if (mem_size) {
      result = kk_alloc_bo(dev, &dev->vk.base, mem_size, 0u, &pool->bo);
      if (result != VK_SUCCESS) {
         kk_destroy_descriptor_pool(dev, pAllocator, pool);
         return result;
      }

      /* The BO may be larger thanks to GPU page alignment.  We may as well
       * make that extra space available to the client.
       */
      assert(pool->bo->size_B >= mem_size);
      if (!pool->use_bump)
         util_vma_heap_init(&pool->heap, pool->bo->gpu, pool->bo->size_B);
   } else if (!pool->use_bump) {
      util_vma_heap_init(&pool->heap, 0, 0);
   }

   *pDescriptorPool = kk_descriptor_pool_to_handle(pool);
   return result;
}

static VkResult
kk_descriptor_pool_alloc(struct kk_descriptor_pool *pool, uint64_t size,
                         uint64_t alignment, uint64_t *addr_out, void **map_out)
{
   assert(size > 0);
   assert(size % alignment == 0);

   if (pool->use_bump) {
      if (pool->bo == NULL)
         return VK_ERROR_OUT_OF_POOL_MEMORY;
      const uint64_t offset = align64(pool->bump_offset, alignment);
      if (offset > pool->bo->size_B || size > pool->bo->size_B - offset)
         return VK_ERROR_OUT_OF_POOL_MEMORY;
      pool->bump_offset = offset + size;
      *addr_out = pool->bo->gpu + offset;
      *map_out = (char *)pool->bo->cpu + offset;
      return VK_SUCCESS;
   }

   if (size > pool->heap.free_size)
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   uint64_t addr = util_vma_heap_alloc(&pool->heap, size, alignment);
   if (addr == 0)
      return VK_ERROR_FRAGMENTED_POOL;

   assert(addr >= pool->bo->gpu);
   assert(addr + size <= pool->bo->gpu + pool->bo->size_B);
   uint64_t offset = addr - pool->bo->gpu;

   *addr_out = addr;
   *map_out = pool->bo->cpu + offset;

   return VK_SUCCESS;
}

static void
kk_descriptor_pool_free(struct kk_descriptor_pool *pool, uint64_t addr,
                        uint64_t size)
{
   assert(!pool->use_bump);
   assert(size > 0);
   assert(addr >= pool->bo->gpu);
   assert(addr + size <= pool->bo->gpu + pool->bo->size_B);
   util_vma_heap_free(&pool->heap, addr, size);
}

static VkResult
kk_descriptor_set_create(struct kk_device *dev, struct kk_descriptor_pool *pool,
                         struct kk_descriptor_set_layout *layout,
                         uint32_t variable_count,
                         struct kk_descriptor_set **out_set)
{
   struct kk_descriptor_set *set;
   VkResult result = VK_SUCCESS;
   uint8_t alloc_kind = KK_DESC_SET_ALLOC_HEAP;

   uint32_t mem_size =
      sizeof(struct kk_descriptor_set) +
      layout->vk.dynamic_descriptor_count * sizeof(struct kk_buffer_address);
   set = kk_descriptor_set_alloc_obj(dev, pool, layout, mem_size, &alloc_kind);
   if (!set)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   set->alloc_kind = alloc_kind;
   set->size = layout->non_variable_descriptor_buffer_size;

   if (layout->binding_count > 0 &&
       (layout->binding[layout->binding_count - 1].flags &
        VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)) {
      uint32_t stride = layout->binding[layout->binding_count - 1].stride;
      set->size += stride * variable_count;
   }

   uint32_t alignment = kk_min_cbuf_alignment();
   set->size = align64(set->size, alignment);

   if (set->size > 0) {
      result = kk_descriptor_pool_alloc(pool, set->size, alignment, &set->addr,
                                        &set->mapped_ptr);
      if (result != VK_SUCCESS) {
         kk_descriptor_set_free_obj(dev, pool, set, true);
         return result;
      }
   }

   vk_descriptor_set_layout_ref(&layout->vk);
   set->layout = layout;

   kk_descriptor_set_pvg_init(set, layout, variable_count);
   kk_descriptor_set_init_immutable_samplers(set, layout, variable_count);

   list_addtail(&set->link, &pool->sets);
   *out_set = set;

   return result;
}

static VkResult
kk_allocate_descriptor_sets_bulk(struct kk_device *dev,
                                 struct kk_descriptor_pool *pool,
                                 struct kk_descriptor_set_layout *layout,
                                 uint32_t count,
                                 VkDescriptorSet *pDescriptorSets,
                                 bool *fragmented_out)
{
   *fragmented_out = false;

   const uint32_t alignment = kk_min_cbuf_alignment();
   const uint32_t set_size =
      align64(layout->non_variable_descriptor_buffer_size, alignment);
   const uint32_t mem_size =
      sizeof(struct kk_descriptor_set) +
      layout->vk.dynamic_descriptor_count * sizeof(struct kk_buffer_address);

   const uint64_t saved_bump = pool->bump_offset;
   struct kk_desc_set_slab *const saved_slab = pool->cur_slab;
   const uint32_t saved_slab_used = saved_slab ? saved_slab->used : 0u;

   uint64_t base_addr = 0;
   void *base_map = NULL;
   const uint64_t total_size = (uint64_t)count * set_size;
   if (set_size > 0) {
      VkResult result = kk_descriptor_pool_alloc(pool, total_size, alignment,
                                                 &base_addr, &base_map);
      if (result == VK_ERROR_FRAGMENTED_POOL) {
         *fragmented_out = true;
         return result;
      }
      if (result != VK_SUCCESS) {
         for (uint32_t k = 0; k < count; k++)
            pDescriptorSets[k] = VK_NULL_HANDLE;
         return result;
      }
   }

   /* Single atomic reference increment for the entire homogeneous batch. */
   p_atomic_add(&layout->vk.ref_cnt, count);

   uint32_t i = 0;
   for (; i < count; i++) {
      uint8_t alloc_kind = KK_DESC_SET_ALLOC_HEAP;
      struct kk_descriptor_set *set =
         kk_descriptor_set_alloc_obj(dev, pool, layout, mem_size, &alloc_kind);
      if (unlikely(set == NULL))
         goto fail_oom;

      set->alloc_kind = alloc_kind;
      set->size = set_size;
      if (set_size > 0) {
         set->addr = base_addr + (uint64_t)i * set_size;
         set->mapped_ptr = (char *)base_map + (uint64_t)i * set_size;
      }
      set->layout = layout;

      kk_descriptor_set_pvg_init(set, layout, 0u);
      kk_descriptor_set_init_immutable_samplers(set, layout, 0u);

      list_addtail(&set->link, &pool->sets);
      pDescriptorSets[i] = kk_descriptor_set_to_handle(set);
   }

   return VK_SUCCESS;

fail_oom:
   for (uint32_t k = 0; k < i; k++) {
      VK_FROM_HANDLE(kk_descriptor_set, set, pDescriptorSets[k]);
      list_del(&set->link);
      kk_descriptor_set_pvg_fini(set);
      kk_descriptor_set_free_obj(dev, pool, set, true);
   }
   if (set_size > 0) {
      if (pool->use_bump)
         pool->bump_offset = saved_bump;
      else
         kk_descriptor_pool_free(pool, base_addr, total_size);
   }
   if (!pool->can_free)
      kk_desc_set_slab_rewind(pool, saved_slab, saved_slab_used);
   if (p_atomic_add_return(&layout->vk.ref_cnt, (uint32_t)(0u - count)) == 0)
      layout->vk.destroy(&dev->vk, &layout->vk);
   for (uint32_t k = 0; k < count; k++)
      pDescriptorSets[k] = VK_NULL_HANDLE;
   return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_AllocateDescriptorSets(VkDevice device,
                          const VkDescriptorSetAllocateInfo *pAllocateInfo,
                          VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_descriptor_pool, pool, pAllocateInfo->descriptorPool);

   const uint32_t count = pAllocateInfo->descriptorSetCount;
   if (count == 0)
      return VK_SUCCESS;

   const VkDescriptorSetVariableDescriptorCountAllocateInfo *var_desc_count =
      vk_find_struct_const(
         pAllocateInfo->pNext,
         DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);

   const bool has_var_counts =
      var_desc_count && var_desc_count->descriptorSetCount > 0;

   if (kk_cmd_reset_pool_enabled() && count > 1 && !has_var_counts) {
      bool homogeneous = true;
      VkDescriptorSetLayout first = pAllocateInfo->pSetLayouts[0];
      for (uint32_t k = 1; k < count; k++) {
         if (pAllocateInfo->pSetLayouts[k] != first) {
            homogeneous = false;
            break;
         }
      }
      if (homogeneous) {
         VK_FROM_HANDLE(kk_descriptor_set_layout, layout, first);
         bool fragmented = false;
         VkResult bulk_res = kk_allocate_descriptor_sets_bulk(
            dev, pool, layout, count, pDescriptorSets, &fragmented);
         if (!fragmented)
            return bulk_res;
      }
   }

   const uint64_t saved_bump = pool->bump_offset;
   struct kk_desc_set_slab *const saved_slab = pool->cur_slab;
   const uint32_t saved_slab_used = saved_slab ? saved_slab->used : 0u;

   VkResult result = VK_SUCCESS;
   uint32_t i;
   struct kk_descriptor_set *set = NULL;

   /* allocate a set of buffers for each shader to contain descriptors */
   for (i = 0; i < count; i++) {
      VK_FROM_HANDLE(kk_descriptor_set_layout, layout,
                     pAllocateInfo->pSetLayouts[i]);
      /* If descriptorSetCount is zero or this structure is not included in
       * the pNext chain, then the variable lengths are considered to be zero.
       */
      const uint32_t variable_count =
         has_var_counts ? var_desc_count->pDescriptorCounts[i] : 0;

      result =
         kk_descriptor_set_create(dev, pool, layout, variable_count, &set);
      if (result != VK_SUCCESS)
         break;

      pDescriptorSets[i] = kk_descriptor_set_to_handle(set);
   }

   if (result != VK_SUCCESS) {
      kk_FreeDescriptorSets(device, pAllocateInfo->descriptorPool, i,
                            pDescriptorSets);
      if (pool->use_bump)
         pool->bump_offset = saved_bump;
      if (!pool->can_free)
         kk_desc_set_slab_rewind(pool, saved_slab, saved_slab_used);
      for (i = 0; i < count; i++) {
         pDescriptorSets[i] = VK_NULL_HANDLE;
      }
   }
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_FreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool,
                      uint32_t descriptorSetCount,
                      const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_descriptor_pool, pool, descriptorPool);

   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(kk_descriptor_set, set, pDescriptorSets[i]);

      if (set)
         kk_descriptor_set_destroy(dev, pool, set);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyDescriptorPool(VkDevice device, VkDescriptorPool _pool,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_descriptor_pool, pool, _pool);

   if (!_pool)
      return;

   kk_destroy_descriptor_pool(dev, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_ResetDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                       VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_descriptor_pool, pool, descriptorPool);

   /* Every set goes: the pool's backing memory starts empty again rather than
    * freeing each set's range individually. */
   kk_descriptor_pool_release_sets(dev, pool, true);
   kk_desc_set_slabs_reset(dev, pool);

   if (pool->use_bump) {
      pool->bump_offset = 0;
   } else {
      util_vma_heap_finish(&pool->heap);
      if (pool->bo != NULL)
         util_vma_heap_init(&pool->heap, pool->bo->gpu, pool->bo->size_B);
      else
         util_vma_heap_init(&pool->heap, 0, 0);
   }

   return VK_SUCCESS;
}

static void
kk_descriptor_set_write_template(
   struct kk_descriptor_set *set, UNUSED struct kk_push_descriptor_set *push_set,
   const struct vk_descriptor_update_template *template, const void *data)
{
   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];

      switch (entry->type) {
#if KK_RAY_QUERY
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            VkAccelerationStructureKHR handle;
            memcpy(&handle, data + entry->offset + j * entry->stride, sizeof(handle));
            uint64_t id = kk_as_resource_id(handle);
            write_desc(set, entry->binding, entry->array_element + j, &id, sizeof(id));
         }
         break;
#endif
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               data + entry->offset + j * entry->stride;

            write_sampled_image_view_desc(set, push_set, info, entry->binding,
                                          entry->array_element + j,
                                          entry->type);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               data + entry->offset + j * entry->stride;

            write_storage_image_view_desc(set, push_set, info, entry->binding,
                                          entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkBufferView *bview =
               data + entry->offset + j * entry->stride;

            write_buffer_view_desc(set, push_set, *bview, entry->binding,
                                   entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               data + entry->offset + j * entry->stride;

            write_buffer_desc(set, info, entry->binding,
                              entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               data + entry->offset + j * entry->stride;

            write_dynamic_buffer_desc(set, info, entry->binding,
                                      entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         write_desc(set, entry->binding, entry->array_element,
                    data + entry->offset, entry->array_count);
         break;

      default:
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_UpdateDescriptorSetWithTemplate(
   VkDevice device, VkDescriptorSet descriptorSet,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate, const void *pData)
{
   VK_FROM_HANDLE(kk_descriptor_set, set, descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  descriptorUpdateTemplate);

#if KK_PVG_TRACKING
   pvg_preplace_template(template, pData);
#endif
   kk_descriptor_set_write_template(set, NULL, template, pData);
}

void
kk_push_descriptor_set_update_template(
   struct kk_push_descriptor_set *push_set,
   struct kk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template, const void *data)
{
   struct kk_descriptor_set tmp_set = {
      .layout = layout,
      .size = sizeof(push_set->data),
      .mapped_ptr = push_set->data,
   };
#if KK_PVG_TRACKING
   pvg_preplace_template(template, data);
#endif
   kk_descriptor_set_write_template(&tmp_set, push_set, template, data);
}
