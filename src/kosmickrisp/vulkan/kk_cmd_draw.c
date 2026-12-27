/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_entrypoints.h"

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_format.h"
#include "kk_image_view.h"
#include "kk_instance.h"
#include "kk_physical_device.h"
#include "kk_query_pool.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "kosmickrisp/libkk/kk_conservative.h"
#include "kosmickrisp/libkk/kk_tessellator.h"

#include "poly/geometry.h"
#include "poly/prim.h"
#include "poly/tessellator.h"

#include "util/stack_array.h"

#include "vulkan/runtime/vk_render_pass.h"
#include "vulkan/util/vk_format.h"

static void
kk_cmd_buffer_dirty_render_pass(struct kk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* These depend on color attachment count */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_WRITE_MASKS);

   /* These depend on the depth/stencil format */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE);

   /* This may depend on render targets for ESO */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
}

static void
kk_attachment_init(struct kk_attachment *att,
                   const VkRenderingAttachmentInfo *info)
{
   if (info == NULL || info->imageView == VK_NULL_HANDLE) {
      *att = (struct kk_attachment){
         .iview = NULL,
      };
      return;
   }

   VK_FROM_HANDLE(kk_image_view, iview, info->imageView);
   *att = (struct kk_attachment){
      .flags = vk_get_rendering_attachment_flags(info),
      .vk_format = iview->vk.format,
      .iview = iview,
   };

   if (info->resolveMode != VK_RESOLVE_MODE_NONE) {
      VK_FROM_HANDLE(kk_image_view, res_iview, info->resolveImageView);
      att->resolve_mode = info->resolveMode;
      att->resolve_iview = res_iview;
   }

   att->store_op = info->storeOp;
   att->load_op = info->loadOp;
   att->clear_value = info->clearValue;
}

VKAPI_ATTR void VKAPI_CALL
kk_GetRenderingAreaGranularityKHR(
   VkDevice device, const VkRenderingAreaInfoKHR *pRenderingAreaInfo,
   VkExtent2D *pGranularity)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   *pGranularity = (VkExtent2D){
      .width = pdev->info.rendering_tile_width,
      .height = pdev->info.rendering_tile_height,
   };
}

static void
kk_merge_render_iview(VkExtent2D *extent, struct kk_image_view *iview)
{
   if (iview) {
      /* TODO: is this right for ycbcr? */
      unsigned level = iview->vk.base_mip_level;
      unsigned width = u_minify(iview->vk.image->extent.width, level);
      unsigned height = u_minify(iview->vk.image->extent.height, level);

      extent->width = MAX2(extent->width, width);
      extent->height = MAX2(extent->height, height);
   }
}

static void
kk_clear_common_attachment_description(
   mtl_render_pass_attachment_descriptor *descriptor)
{
   mtl_render_pass_attachment_descriptor_set_texture(descriptor, NULL);
   mtl_render_pass_attachment_descriptor_set_load_action(
      descriptor, MTL_LOAD_ACTION_DONT_CARE);
   mtl_render_pass_attachment_descriptor_set_store_action(
      descriptor, MTL_STORE_ACTION_UNKNOWN);
   mtl_render_pass_attachment_descriptor_set_resolve_texture(descriptor, NULL);
}

static void
kk_fill_common_attachment_description(
   mtl_render_pass_attachment_descriptor *descriptor,
   const struct kk_attachment *info, bool force_attachment_load,
   bool attach_resolve_texture)
{
   const struct kk_image_view *iview = info->iview;
   assert(iview->plane_count ==
          1); /* TODO_KOSMICKRISP Handle multiplanar images? */
   mtl_render_pass_attachment_descriptor_set_texture(
      descriptor, iview->planes[0].mtl_handle_render);
   /* If a view is being used e.g. for format change, it already points to the
    * required slice and level */
   if (!iview->planes[0].render_is_view) {
      mtl_render_pass_attachment_descriptor_set_level(descriptor,
                                                      iview->vk.base_mip_level);
      mtl_render_pass_attachment_descriptor_set_slice(
         descriptor, iview->vk.base_array_layer);
   }

   /* STORE_OP_NONE behaves like DONT_CARE if there are writes
    * (CLEAR or DONT_CARE are writes).
    * If there are no writes, we need to preserve the contents. */
   force_attachment_load |= (info->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                             info->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                            info->store_op == VK_ATTACHMENT_STORE_OP_NONE;

   enum mtl_load_action load_action =
      force_attachment_load
         ? MTL_LOAD_ACTION_LOAD
         : vk_attachment_load_op_to_mtl_load_action(info->load_op);

   mtl_render_pass_attachment_descriptor_set_load_action(descriptor,
                                                         load_action);
   mtl_render_pass_attachment_descriptor_set_store_action(
      descriptor, MTL_STORE_ACTION_UNKNOWN);

   if (attach_resolve_texture) {
      mtl_render_pass_attachment_descriptor_set_resolve_texture(
         descriptor, info->resolve_iview->planes[0].mtl_handle_render);

      if (!info->resolve_iview->planes[0].render_is_view) {
         mtl_render_pass_attachment_descriptor_set_resolve_level(
            descriptor, info->resolve_iview->vk.base_mip_level);
         mtl_render_pass_attachment_descriptor_set_resolve_slice(
            descriptor, info->resolve_iview->vk.base_array_layer);
      }
   }
}

static struct mtl_clear_color
vk_clear_color_value_to_mtl_clear_color(union VkClearColorValue color,
                                        enum pipe_format format)
{
   struct mtl_clear_color value;
   if (util_format_is_pure_sint(format)) {
      value.red = color.int32[0];
      value.green = color.int32[1];
      value.blue = color.int32[2];
      value.alpha = color.int32[3];
   } else if (util_format_is_pure_uint(format)) {
      value.red = color.uint32[0];
      value.green = color.uint32[1];
      value.blue = color.uint32[2];
      value.alpha = color.uint32[3];
   } else {
      value.red = color.float32[0];
      value.green = color.float32[1];
      value.blue = color.float32[2];
      value.alpha = color.float32[3];
   }

   /* Apply swizzle to color since Metal does not allow swizzle for renderable
    * textures, but we need to support that for formats like
    * VK_FORMAT_B4G4R4A4_UNORM_PACK16 */
   const struct kk_va_format *supported_format = kk_get_va_format(format);
   struct mtl_clear_color swizzled_color;
   for (uint32_t i = 0u; i < 4; ++i)
      swizzled_color.channel[supported_format->unswizzle.channels[i]] =
         value.channel[i];

   return swizzled_color;
}

static void
kk_set_color_attachments(mtl_render_pass_descriptor *pass_descriptor,
                         struct kk_rendering_state *render,
                         const struct vk_dynamic_graphics_state *dyn,
                         bool force_attachment_load,
                         bool rendering_to_whole_framebuffer)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(render->color_att); i++) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor, i);
      kk_clear_common_attachment_description(attachment_descriptor);
   }
   render->bound = (render->depth_att.iview ? KK_TARGET_DEPTH : 0) |
                   (render->stencil_att.iview ? KK_TARGET_STENCIL : 0);
   for (uint32_t i = 0; i < ARRAY_SIZE(render->color_att); i++) {
      struct kk_attachment *color_att = &render->color_att[i];
      const struct kk_image_view *iview = color_att->iview;
      uint8_t logical_index = dyn->cal.color_map[i];
      render->color_map[i] = logical_index;

      if (!iview || logical_index == MESA_VK_ATTACHMENT_UNUSED) {
         continue;
      }
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor,
                                                         logical_index);

      render->bound |= BITFIELD_BIT(logical_index);

      assert(iview->plane_count ==
             1); /* TODO_KOSMICKRISP Handle multiplanar images? */
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = MAX2(render->samples, image->vk.samples);

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         &render->color_att[i], rendering_to_whole_framebuffer,
         VK_IMAGE_ASPECT_COLOR_BIT);

      kk_fill_common_attachment_description(attachment_descriptor, color_att,
                                            force_attachment_load,
                                            renderpass_resolve);

      struct mtl_clear_color clear_color =
         vk_clear_color_value_to_mtl_clear_color(color_att->clear_value.color,
                                                 iview->planes[0].format);
      mtl_render_pass_attachment_descriptor_set_clear_color(
         attachment_descriptor, clear_color);
   }
}

/* Restrict the experiment to simple legacy passes. Image usage rules out
 * sampling, storage and input attachments. Match the VkImage itself, never
 * just its memory or the address of a transient framebuffer. */
static enum kk_pass_boundary
merge_shape(const struct kk_cmd_buffer *cmd)
{
   const struct vk_render_pass *pass = cmd->vk.render_pass;
   const struct kk_rendering_state *r = &cmd->state.gfx.render;
   if (r->depth_att.iview || r->stencil_att.iview)
      return KK_PASS_cut_depth;
   if (r->color_att_count != 1 || r->samples != 1 ||
       r->view_mask || r->layer_count != 1)
      return KK_PASS_cut_multi;
   if (!pass || pass->subpass_count != 1 || pass->attachment_count != 1 ||
       cmd->in_meta)
      return KK_PASS_cut_scope;
   if (cmd->vk.labels.size ||
       cmd->state.gfx.occlusion.mode != MTL_VISIBILITY_RESULT_MODE_DISABLED ||
       (r->flags & ~VK_RENDERING_LOCAL_READ_CONCURRENT_ACCESS_CONTROL_BIT_KHR) ||
       !r->rendering_to_whole_framebuffer || r->sample_locations_enable ||
       r->fsr_att.iview || r->color_map[0] != 0)
      return KK_PASS_cut_state;

   const struct kk_attachment *a = &r->color_att[0];
   if (!a->iview || a->flags || a->resolve_mode || a->resolve_iview ||
       a->store_op != VK_ATTACHMENT_STORE_OP_STORE ||
       (a->load_op != VK_ATTACHMENT_LOAD_OP_CLEAR &&
        a->load_op != VK_ATTACHMENT_LOAD_OP_LOAD) ||
       a->iview->vk.view_type != VK_IMAGE_VIEW_TYPE_2D ||
       a->iview->planes[0].render_is_view)
      return KK_PASS_cut_state;

   const struct vk_image *image = a->iview->vk.image;
   const struct kk_image *target = container_of(image, struct kk_image, vk);
   if (!target->color_transfer_only || target->wsi || target->scanout ||
       image->create_flags || image->external_handle_types)
      return KK_PASS_cut_usage;
   if (image->format != VK_FORMAT_R8G8B8A8_UNORM ||
       image->image_type != VK_IMAGE_TYPE_2D || image->array_layers != 1 ||
       image->mip_levels != 1 || image->tiling != VK_IMAGE_TILING_OPTIMAL)
      return KK_PASS_cut_format;

   const struct vk_render_pass_attachment *att = &pass->attachments[0];
   const struct vk_subpass *subpass = &pass->subpasses[0];
   if (subpass->attachment_count != 1 || subpass->color_count != 1 ||
       subpass->color_attachments[0].layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
       att->final_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
       (att->initial_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
        !(a->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          att->initial_layout == VK_IMAGE_LAYOUT_UNDEFINED)))
      return KK_PASS_cut_layout;

   const VkPipelineStageFlags2 stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkAccessFlags2 access = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_2_TRANSFER_READ_BIT;
   for (unsigned i = 0; i < pass->dependency_count; i++) {
      const struct vk_subpass_dependency *dep = &pass->dependencies[i];
      if (dep->flags || dep->src_subpass == dep->dst_subpass ||
          ((dep->src_stage_mask | dep->dst_stage_mask) & ~stages) ||
          ((dep->src_access_mask | dep->dst_access_mask) & ~access))
         return KK_PASS_cut_deps;
   }
   return KK_PASS_possible;
}

/* Snapshot observations separately from the real encoder. A passive run
 * must never park an encoder, skip a barrier, or keep a VkImage alive. */
static void
profile_section(struct kk_cmd_buffer *cmd, enum kk_pass_boundary shape)
{
   const struct kk_rendering_state *r = &cmd->state.gfx.render;
   struct kk_pass_profile *p = cmd->profile;
   struct kk_pass_counts *c = &p->counts;
   const struct kk_attachment *a = &r->color_att[0];
   const struct vk_image *image = r->color_att_count == 1 && a->iview
                                     ? a->iview->vk.image : NULL;

   if (c->sections) {
      enum kk_pass_boundary reason = p->interruption;
      /* Target and LOAD are independent of intervening work. Count one
       * primary rejection, plus the same-image STORE/LOAD opportunity. */
      if (p->image && image) {
         if (p->image != image)
            reason = KK_PASS_cut_target;
         else if (!p->store || a->load_op != VK_ATTACHMENT_LOAD_OP_LOAD)
            reason = KK_PASS_cut_load;
         else
            c->same_load++;
      }
      /* A runtime transition cannot match a missing sole color target.
       * Report the structural limitation in that case, not a barrier. */
      if (!p->image || !image)
         reason = !p->image ? p->shape : shape;
      else if (reason == KK_PASS_possible)
         reason = p->shape != KK_PASS_possible ? p->shape : shape;
      c->boundary[reason]++;
   }

   c->sections++;
   if (cmd->in_meta)
      c->meta++;
   else if (cmd->vk.render_pass)
      c->legacy++;
   else
      c->dynamic++;
   c->eligible += shape == KK_PASS_possible;
   c->depth += r->depth_att.iview || r->stencil_att.iview;
   c->multi += r->color_att_count != 1 || r->samples != 1 ||
               r->view_mask || r->layer_count != 1;
   bool sampled = false, storage = false, swap = false;
   for (unsigned i = 0; i < r->color_att_count; ++i) {
      const struct kk_image_view *view = r->color_att[i].iview;
      if (!view)
         continue;
      const struct kk_image *target = container_of(view->vk.image, struct kk_image, vk);
      sampled |= target->app_sampled;
      storage |= target->app_storage;
      swap |= target->wsi || target->scanout;
   }
   c->sampled += sampled;
   c->storage += storage;
   c->swap += swap;
   p->image = image;
   p->store = image && a->store_op == VK_ATTACHMENT_STORE_OP_STORE;
   p->shape = shape;
   p->interruption = KK_PASS_possible;
   p->between = false;
   p->watching = false;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   struct kk_rendering_state *render = &cmd->state.gfx.render;

   memset(render, 0, sizeof(*render));

   render->flags = pRenderingInfo->flags;
   render->area = pRenderingInfo->renderArea;
   render->view_mask = pRenderingInfo->viewMask;
   render->layer_count = pRenderingInfo->layerCount;
   render->samples = 0;
   render->color_att_count = pRenderingInfo->colorAttachmentCount;

   const uint32_t layer_count = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;

   VkExtent2D framebuffer_extent = {.width = 0u, .height = 0u};
   bool does_any_attachment_clear = false;
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      kk_attachment_init(&render->color_att[i],
                         &pRenderingInfo->pColorAttachments[i]);
      kk_merge_render_iview(&framebuffer_extent, render->color_att[i].iview);
      does_any_attachment_clear |=
         (pRenderingInfo->pColorAttachments[i].loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR);
   }
   if (pRenderingInfo->pDepthAttachment)
      does_any_attachment_clear |= (pRenderingInfo->pDepthAttachment->loadOp ==
                                    VK_ATTACHMENT_LOAD_OP_CLEAR);
   if (pRenderingInfo->pStencilAttachment)
      does_any_attachment_clear |=
         (pRenderingInfo->pStencilAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR);

   kk_attachment_init(&render->depth_att, pRenderingInfo->pDepthAttachment);
   kk_attachment_init(&render->stencil_att, pRenderingInfo->pStencilAttachment);
   kk_merge_render_iview(&framebuffer_extent,
                         render->depth_att.iview ?: render->stencil_att.iview);

   const VkRenderingFragmentShadingRateAttachmentInfoKHR *fsr_att_info =
      vk_find_struct_const(pRenderingInfo->pNext,
                           RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR);
   if (fsr_att_info != NULL && fsr_att_info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_image_view, iview, fsr_att_info->imageView);
      render->fsr_att = (struct kk_attachment){
         .vk_format = iview->vk.format,
         .iview = iview,
         .store_op = VK_ATTACHMENT_STORE_OP_NONE,
      };
   }

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);

   kk_cmd_buffer_dirty_render_pass(cmd);
   cmd->gfx_used = true;
#if KK_REMOTE
   mtl_render_pass_descriptor *pass_descriptor;
   if (kk_cmd_reset_pool_enabled()) {
      if (cmd->cached_rpd == NULL)
         cmd->cached_rpd = mtl_new_render_pass_descriptor();
      pass_descriptor = cmd->cached_rpd;
   } else {
      pass_descriptor = mtl_new_render_pass_descriptor();
   }
#else
   mtl_render_pass_descriptor *pass_descriptor =
      mtl_new_render_pass_descriptor();
#endif

   /* Framebufferless rendering, need to set pass_descriptors
    * renderTargetWidth/Height to non-0 values and defaultRasterSampleCount.
    * However, since the sample count will only be known at first pipeline bind,
    * we need to delay the start of the pass until then since Metal will ignore
    * bound pipeline's sample count. */
   bool no_framebuffer =
      framebuffer_extent.width == 0u && framebuffer_extent.height == 0u;
   if (no_framebuffer) {
      framebuffer_extent.width = render->area.extent.width;
      framebuffer_extent.height = render->area.extent.height;
      mtl_render_pass_descriptor_set_render_target_width(
         pass_descriptor, framebuffer_extent.width);
      mtl_render_pass_descriptor_set_render_target_height(
         pass_descriptor, framebuffer_extent.height);
      /* Applications may set maximal extents for attachment-less rendering, for
       * example DXVK. This can cause device loss from exceeding memory limits.
       * We can get around this by ignoring the layer count, without any known
       * impact on the resulting fragment invocations and side effects. */
      mtl_render_pass_descriptor_set_render_target_array_length(pass_descriptor,
                                                                0u);

      mtl_render_pass_descriptor_set_default_raster_sample_count(
         pass_descriptor, 1u);
   } else {
      mtl_render_pass_descriptor_set_render_target_width(
         pass_descriptor, render->area.extent.width + render->area.offset.x);
      mtl_render_pass_descriptor_set_render_target_height(
         pass_descriptor, render->area.extent.height + render->area.offset.y);

      /* Render targets are always arrays */
      mtl_render_pass_descriptor_set_render_target_array_length(
         pass_descriptor, layer_count ? layer_count : 1u);
   }

   /* Check if we are rendering to the whole framebuffer. Required to understand
    * if we need to load to avoid clearing all attachment when loading.
    */
   bool is_whole_framebuffer =
      framebuffer_extent.width == render->area.extent.width &&
      framebuffer_extent.height == render->area.extent.height &&
      render->area.offset.x == 0u && render->area.offset.y == 0u &&
      (render->view_mask == 0u ||
       render->view_mask == BITFIELD64_MASK(render->layer_count));

   render->rendering_to_whole_framebuffer = is_whole_framebuffer;

   if (!is_whole_framebuffer) {
      /* Vulkan allows overlapping render passes with the same images as long
       * as their render areas don't overlap.
       * Metal does not.
       * The render pass can also overlap with other work if that's outside
       * the render area so we need a barrier for all stages unfortunately. */
      cmd->barrier.pending.after |= MTL_STAGE_ALL;
      cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
   }

   /* renderTargetWidth/Height doesn't seem to guarantee
    * that the attachments won't get touched outside the area
    * so just checking for offset = 0 doesn't cut it. */
   bool force_attachment_load =
      !is_whole_framebuffer || (render->flags & VK_RENDERING_RESUMING_BIT);

   render->force_attachment_store =
      !is_whole_framebuffer || (render->flags & VK_RENDERING_SUSPENDING_BIT);

   kk_set_color_attachments(pass_descriptor, render, dyn, force_attachment_load,
                            is_whole_framebuffer);

   if (render->depth_att.iview) {
      const struct kk_image_view *iview = render->depth_att.iview;
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = image->vk.samples;

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         &render->depth_att, is_whole_framebuffer, VK_IMAGE_ASPECT_DEPTH_BIT);

      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_depth_attachment(pass_descriptor);
      kk_fill_common_attachment_description(
         attachment_descriptor, &render->depth_att, force_attachment_load,
         renderpass_resolve);

      /* clearValue.depthStencil.depth could have invalid values such as NaN
       * which will trigger a Metal validation error. Ensure we only use this
       * value if the attachment is actually cleared. */
      if (pRenderingInfo->pDepthAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR)
         mtl_render_pass_attachment_descriptor_set_clear_depth(
            attachment_descriptor,
            pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth);

      if (renderpass_resolve)
         mtl_render_pass_attachment_descriptor_set_depth_resolve_filter(
            attachment_descriptor, vk_resolve_mode_to_mtl_depth_resolve_filter(
                                      render->depth_att.resolve_mode));
   }
   if (render->stencil_att.iview) {
      const struct kk_image_view *iview = render->stencil_att.iview;
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = image->vk.samples;

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         &render->stencil_att, is_whole_framebuffer,
         VK_IMAGE_ASPECT_STENCIL_BIT);

      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_stencil_attachment(pass_descriptor);
      kk_fill_common_attachment_description(
         attachment_descriptor, &render->stencil_att, force_attachment_load,
         renderpass_resolve);
      mtl_render_pass_attachment_descriptor_set_clear_stencil(
         attachment_descriptor,
         pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil);

      if (renderpass_resolve)
         mtl_render_pass_attachment_descriptor_set_stencil_resolve_filter(
            attachment_descriptor,
            vk_resolve_mode_to_mtl_stencil_resolve_filter(
               render->stencil_att.resolve_mode));
   }

   /* Set global visibility buffer */
   mtl_render_pass_descriptor_set_visibility_buffer(
      pass_descriptor, dev->occlusion_queries.bo->map);
#if KK_REMOTE
   cmd->state.gfx.occlusion.page = dev->occlusion_queries.bo;
#endif

   // TODO_KOSMICKRISP Fragment shading rate support goes here if Metal supports
   // it

   /* Rendering with no attachments requires pushing the start of the render
    * pass to first pipeline binding to know sample count. */
   cmd->state.gfx.render_pass_descriptor = pass_descriptor;
   const struct vk_image *candidate = NULL;
   if (cmd->merge.enabled || cmd->profile) {
      enum kk_pass_boundary shape = merge_shape(cmd);
      if (cmd->profile)
         profile_section(cmd, shape);
      if (cmd->merge.enabled && shape == KK_PASS_possible)
         candidate = render->color_att[0].iview->vk.image;
   }
   if (!no_framebuffer)
      cs_begin_render_pass(cmd, candidate);
   else
      kk_break_render_chain(cmd);
   if (cmd->profile)
      cmd->profile->watching = true;

   /* Store descriptor in case we need to restart the pass at pipeline barrier,
    * but force loads */
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      const struct kk_image_view *iview = render->color_att[i].iview;
      if (!iview)
         continue;
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor, i);
      mtl_render_pass_attachment_descriptor_set_load_action(
         attachment_descriptor, MTL_LOAD_ACTION_LOAD);
   }
   if (render->depth_att.iview) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_depth_attachment(pass_descriptor);
      mtl_render_pass_attachment_descriptor_set_load_action(
         attachment_descriptor, MTL_LOAD_ACTION_LOAD);
   }
   if (render->stencil_att.iview) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_stencil_attachment(pass_descriptor);
      mtl_render_pass_attachment_descriptor_set_load_action(
         attachment_descriptor, MTL_LOAD_ACTION_LOAD);
   }
   cmd->state.gfx.need_to_start_render_pass = no_framebuffer;

   kk_cmd_buffer_dirty_all_gfx(cmd);

   if (render->flags & VK_RENDERING_RESUMING_BIT)
      return;

   /* Clear attachments if we forced a load and there's a clear */
   if (!force_attachment_load || !does_any_attachment_clear)
      return;

   uint32_t clear_count = 0;
   VkClearAttachment clear_att[KK_MAX_RTS + 1];
   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *att_info =
         &pRenderingInfo->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE ||
          att_info->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;

      clear_att[clear_count++] = (VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = i,
         .clearValue = att_info->clearValue,
      };
   }

   clear_att[clear_count] = (VkClearAttachment){
      .aspectMask = 0,
   };
   if (pRenderingInfo->pDepthAttachment != NULL &&
       pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE &&
       pRenderingInfo->pDepthAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT;
      clear_att[clear_count].clearValue.depthStencil.depth =
         pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth;
   }
   if (pRenderingInfo->pStencilAttachment != NULL &&
       pRenderingInfo->pStencilAttachment->imageView != VK_NULL_HANDLE &&
       pRenderingInfo->pStencilAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
      clear_att[clear_count].clearValue.depthStencil.stencil =
         pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil;
   }
   if (clear_att[clear_count].aspectMask != 0)
      clear_count++;

   if (clear_count > 0) {
      const VkClearRect clear_rect = {
         .rect = render->area,
         .baseArrayLayer = 0,
         .layerCount = render->view_mask ? 1 : render->layer_count,
      };
      /* Render-pass LOAD_OP_CLEAR is unconditional even inside
       * VK_EXT_conditional_rendering, whereas explicit vkCmdClearAttachments
       * is predicated. */
      struct kk_conditional_rendering_state saved_cond = cmd->state.cond_render;
      cmd->state.cond_render.enabled = false;
      kk_CmdClearAttachments(kk_cmd_buffer_to_handle(cmd), clear_count,
                             clear_att, 1, &clear_rect);
      cmd->state.cond_render = saved_cond;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndRendering2KHR(VkCommandBuffer commandBuffer,
                       UNUSED const VkRenderingEndInfoKHR *pRenderingEndInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   bool need_meta_resolve = false;

   /* Translate render state back to VK for meta */
   VkRenderingAttachmentInfo vk_color_att[KK_MAX_RTS];
   VkRenderingAttachmentFlagsInfoKHR vk_color_att_flags[KK_MAX_RTS];
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      bool attachment_meta_resolve =
         render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE &&
         !kk_attachment_do_renderpass_resolve(
            &render->color_att[i], render->rendering_to_whole_framebuffer,
            VK_IMAGE_ASPECT_COLOR_BIT);
      need_meta_resolve |= attachment_meta_resolve;

      vk_color_att_flags[i] = (VkRenderingAttachmentFlagsInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = render->color_att[i].flags,
      };
      vk_color_att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = &vk_color_att_flags[i],
         .imageView = kk_image_view_to_handle(render->color_att[i].iview),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .resolveMode = attachment_meta_resolve
                           ? render->color_att[i].resolve_mode
                           : VK_RESOLVE_MODE_NONE,
         .resolveImageView =
            attachment_meta_resolve
               ? kk_image_view_to_handle(render->color_att[i].resolve_iview)
               : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
   }

   bool depth_meta_resolve =
      render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
      !kk_attachment_do_renderpass_resolve(
         &render->depth_att, render->rendering_to_whole_framebuffer,
         VK_IMAGE_ASPECT_DEPTH_BIT);
   need_meta_resolve |= depth_meta_resolve;

   const VkRenderingAttachmentFlagsInfoKHR vk_depth_att_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->depth_att.flags,
   };
   const VkRenderingAttachmentInfo vk_depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_depth_att_flags,
      .imageView = kk_image_view_to_handle(render->depth_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = depth_meta_resolve ? render->depth_att.resolve_mode
                                        : VK_RESOLVE_MODE_NONE,
      .resolveImageView =
         depth_meta_resolve
            ? kk_image_view_to_handle(render->depth_att.resolve_iview)
            : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };

   bool stencil_meta_resolve =
      render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
      !kk_attachment_do_renderpass_resolve(
         &render->stencil_att, render->rendering_to_whole_framebuffer,
         VK_IMAGE_ASPECT_STENCIL_BIT);
   need_meta_resolve |= stencil_meta_resolve;

   const VkRenderingAttachmentFlagsInfoKHR vk_stencil_att_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->stencil_att.flags,
   };
   const VkRenderingAttachmentInfo vk_stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_stencil_att_flags,
      .imageView = kk_image_view_to_handle(render->stencil_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = stencil_meta_resolve ? render->stencil_att.resolve_mode
                                          : VK_RESOLVE_MODE_NONE,
      .resolveImageView =
         stencil_meta_resolve
            ? kk_image_view_to_handle(render->stencil_att.resolve_iview)
            : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };

   const VkRenderingInfo vk_render = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = vk_color_att,
      .pDepthAttachment = &vk_depth_att,
      .pStencilAttachment = &vk_stencil_att,
   };

   bool can_park = (cmd->merge.image || cmd->profile) && cmd->metal.render &&
                   !need_meta_resolve && !cmd->post_render_writes.size &&
                   !cmd->ts_resolves.size && !cmd->ts_stage_map.size &&
                   !render->storage_write_available &&
                   !render->ds_write_available &&
                   !render->force_attachment_store &&
                   !(render->flags & VK_RENDERING_SUSPENDING_BIT);
   if (cmd->profile) {
      if (!can_park && cmd->profile->shape == KK_PASS_possible)
         kk_pass_interrupt(cmd->profile, KK_PASS_cut_state);
      cmd->profile->watching = false;
   }
   if (cmd->merge.image && can_park) {
      /* Only STORE on color 0 is eligible. Emit it once at the real end. */
      cmd->merge.pending = cmd->metal.render;
      cmd->metal.render = NULL;
   } else {
      kk_apply_attachment_store_ops(cmd, false);

      if (render->flags & VK_RENDERING_SUSPENDING_BIT) {
         /* We assume suspending render passes are at the end of the command buffer
          * so avoid adding pending stages which would force us to create a compute
          * encoder. Hopefully we'll be able to properly support suspend+resume at
          * some point which will make this barrier obsolete. */
         mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_FRAGMENT,
                                  MTL_STAGE_FRAGMENT,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      /* Clean up previous encoder */
      cs_end(cmd);
   }
   if (cmd->profile) {
      cmd->profile->watching = true;
      cmd->profile->between = true;
   }
#if KK_REMOTE
   if (cmd->state.gfx.render_pass_descriptor == cmd->cached_rpd &&
       cmd->cached_rpd != NULL) {
      kosm_render_pass_descriptor_reset(cmd->cached_rpd);
   } else {
      mtl_release(cmd->state.gfx.render_pass_descriptor);
   }
#else
   mtl_release(cmd->state.gfx.render_pass_descriptor);
#endif
   cmd->state.gfx.render_pass_descriptor = NULL;

   if (render->flags &
       (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT))
      need_meta_resolve = false;

   if (need_meta_resolve ||
       (render->flags & VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT)) {
      cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
      cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
   }

   bool rendering_to_whole_framebuffer = render->rendering_to_whole_framebuffer;
   memset(render, 0, sizeof(*render));

   if (need_meta_resolve) {
      kk_meta_resolve_rendering(cmd, &vk_render);
   }

   if (!rendering_to_whole_framebuffer) {
      /* The render pass could overlap with other work as long as the render
       * area doesn't overlap with read/writes from that work.
       * We need a barrier in Metal. */
      cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
      cmd->barrier.pending.before |= MTL_STAGE_ALL;
   }

   struct kk_instance *instance = kk_physical_device_instance(
      (struct kk_physical_device *)dev->vk.physical);
   if (instance->drirc.misc.sync_render_passes) {
      cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
      cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginCustomResolveEXT(
   VkCommandBuffer commandBuffer,
   UNUSED const VkBeginCustomResolveInfoEXT *pBeginCustomResolveInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_rendering_state *render = &cmd->state.gfx.render;

   VkRenderingAttachmentInfo color_atts[KK_MAX_RTS];
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      color_atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      };

      if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_CUSTOM_BIT_EXT)
         continue;

      struct kk_image_view *iview = render->color_att[i].resolve_iview;

      color_atts[i].imageView = kk_image_view_to_handle(iview);
      color_atts[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingAttachmentInfo depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
   };
   if (render->depth_att.resolve_mode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT) {
      struct kk_image_view *iview = render->depth_att.resolve_iview;

      depth_att.imageView = kk_image_view_to_handle(iview);
      depth_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingAttachmentInfo stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
   };
   if (render->stencil_att.resolve_mode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT) {
      struct kk_image_view *iview = render->stencil_att.resolve_iview;

      stencil_att.imageView = kk_image_view_to_handle(iview);
      stencil_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingInfo rendering_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = VK_RENDERING_LOCAL_READ_CONCURRENT_ACCESS_CONTROL_BIT_KHR,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = color_atts,
      .pDepthAttachment = &depth_att,
      .pStencilAttachment = &stencil_att,
   };

   const VkRenderingEndInfoKHR end_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };

   kk_CmdEndRendering2KHR(commandBuffer, &end_info);
   kk_CmdBeginRendering(commandBuffer, &rendering_info);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindIndexBuffer3KHR(VkCommandBuffer commandBuffer,
                          const VkBindIndexBuffer3InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->gfx_used = true;
   cmd->state.gfx.index.gpu.addr = pInfo->addressRange.address;
   cmd->state.gfx.index.gpu.range = pInfo->addressRange.size;
   cmd->state.gfx.index.bytes_per_index =
      vk_index_type_to_bytes(pInfo->indexType);
   vk_cmd_set_index_buffer_type(&cmd->vk, pInfo->indexType);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindVertexBuffers3KHR(VkCommandBuffer commandBuffer,
                            uint32_t firstBinding, uint32_t bindingCount,
                            const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->gfx_used = true;
   vk_cmd_set_vertex_binding_strides2(&cmd->vk, firstBinding, bindingCount,
                                      pBindingInfos);

   for (uint32_t i = 0; i < bindingCount; i++) {
      const VkStridedDeviceAddressRangeKHR range =
         pBindingInfos[i].addressRange;
      struct kk_addr_range *vb_range =
         &cmd->state.gfx.vb.addr_range[firstBinding + i];
      vb_range->addr = range.address;
      vb_range->range = range.size;
      cmd->state.gfx.dirty |= KK_DIRTY_VB;
   }
}

static void
kk_flush_vp_state(struct kk_cmd_buffer *cmd, double bias_x, double bias_y, bool wide)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* We always need at least 1 viewport for the hardware. With rasterizer
    * discard the app may not supply any, but we can just program garbage.
    */
   unsigned count = MAX2(dyn->vp.scissor_count, 1);

   /* Need to clamp scissor rectangles to render area, otherwise Metal doesn't
    * like it */
   struct mtl_scissor_rect rects[KK_MAX_VIEWPORTS] = {0};
   VkOffset2D origin = cmd->state.gfx.render.area.offset;
   VkOffset2D end = {.x = origin.x + cmd->state.gfx.render.area.extent.width,
                     .y = origin.y + cmd->state.gfx.render.area.extent.height};
   for (uint32_t i = 0; i < dyn->vp.scissor_count; i++) {
      const VkRect2D *rect = &dyn->vp.scissors[i];

      size_t x0 = CLAMP(rect->offset.x, origin.x, end.x);
      size_t x1 = CLAMP(rect->offset.x + rect->extent.width, origin.x, end.x);
      size_t y0 = CLAMP(rect->offset.y, origin.y, end.y);
      size_t y1 = CLAMP(rect->offset.y + rect->extent.height, origin.y, end.y);
      if (wide && i < dyn->vp.viewport_count) {
         /* No more than the viewport the application has. */
         const VkViewport *vp = &dyn->vp.viewports[i];
         const float bottom = vp->y + vp->height;
         x0 = CLAMP(floorf(vp->x), (float)x0, (float)x1);
         x1 = CLAMP(ceilf(vp->x + vp->width), (float)x0, (float)x1);
         y0 = CLAMP(floorf(MIN2(vp->y, bottom)), (float)y0, (float)y1);
         y1 = CLAMP(ceilf(MAX2(vp->y, bottom)), (float)y0, (float)y1);
      }
      size_t minx = MIN2(x0, x1);
      size_t miny = MIN2(y0, y1);
      size_t maxx = MAX2(x0, x1);
      size_t maxy = MAX2(y0, y1);
      rects[i].x = minx;
      rects[i].y = miny;
      rects[i].width = maxx - minx;
      rects[i].height = maxy - miny;
   }

   mtl_render_encoder *encoder = cs_get_render(cmd);
   mtl_set_scissor_rects(encoder, rects, count);

   count = MAX2(dyn->vp.viewport_count, 1);

   struct mtl_viewport viewports[KK_MAX_VIEWPORTS] = {0};

   /* NDC in Metal is pointing downwards. Vulkan is pointing upwards. Account
    * for that here */
   for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      viewports[i].originX = vp->x + bias_x;
      viewports[i].originY = vp->y + vp->height + bias_y;
      viewports[i].width = vp->width;
      viewports[i].height = -vp->height;
      if (wide) { /* kk_conservative.h */
         const double side = KK_CONSERVATIVE_WIDE * MAX2(vp->width, fabsf(vp->height));
         viewports[i].originX = vp->x + (vp->width - side) * 0.5;
         viewports[i].width = side;
         viewports[i].height = vp->height < 0 ? side : -side;
         viewports[i].originY = vp->y + (vp->height - viewports[i].height) * 0.5;
      }

      if (dyn->rs.depth_clamp_enable ||
          vk_rasterization_state_depth_clip_enable(&dyn->rs)) {
         viewports[i].znear = vp->minDepth;
         viewports[i].zfar = vp->maxDepth;
      } else {
         /* When clamp and clip are disabled, we set the viewport Z range to
          * [0, 1] to disable hardware clamping. The viewport transform will be
          * applied in shader */
         viewports[i].znear = 0.f;
         viewports[i].zfar = 1.f;
      }
   }

   mtl_set_viewports(encoder, viewports, count);
}

static inline uint32_t
kk_calculate_vbo_clamp(uint64_t vbuf, uint64_t sink, enum pipe_format format,
                       uint32_t size_B, uint32_t stride_B, uint32_t offset_B,
                       uint64_t *vbuf_out)
{
   unsigned elsize_B = util_format_get_blocksize(format);
   unsigned subtracted_B = offset_B + elsize_B;

   /* If at least one index is valid, determine the max. Otherwise, direct reads
    * to zero.
    */
   if (size_B >= subtracted_B) {
      *vbuf_out = vbuf + offset_B;

      /* If stride is zero, do not clamp, everything is valid. */
      if (stride_B)
         return ((size_B - subtracted_B) / stride_B);
      else
         return UINT32_MAX;
   } else {
      *vbuf_out = sink;
      return 0;
   }
}

/* The GS a draw goes through: the one that is bound, or the one the pipeline
 * was given to capture transform feedback from its last stage. NULL with
 * neither. */
static const struct poly_gs_info *
kk_gs_info(const struct kk_cmd_buffer *cmd)
{
   const struct kk_shader *gs = cmd->state.shaders[MESA_SHADER_GEOMETRY];
   if (gs)
      return &gs->info.gs;

   const struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   return vs && vs->info.vs.passthrough_gs ? &vs->info.vs.gs : NULL;
}

/* Use the last geometry-producing stage, or the input assembly topology. */
static enum mesa_prim
kk_rast_prim(struct kk_cmd_buffer *cmd)
{
   const struct poly_gs_info *gs = kk_gs_info(cmd);
   if (gs)
      return gs->mode;

   const struct kk_shader *mesh = cmd->state.shaders[MESA_SHADER_MESH];
   if (mesh) {
      if (mesh->info.vs.topology == MTL_PRIMITIVE_TOPOLOGY_CLASS_POINT)
         return MESA_PRIM_POINTS;
      if (mesh->info.vs.topology == MTL_PRIMITIVE_TOPOLOGY_CLASS_LINE)
         return MESA_PRIM_LINES;
      return MESA_PRIM_TRIANGLES;
   }
   return vk_topology_to_mesa(
      cmd->vk.dynamic_graphics_state.ia.primitive_topology);
}

static void
set_empty_scissor(mtl_render_encoder *enc)
{
   struct mtl_scissor_rect rect = {.x = 0u, .y = 0u, .width = 0u, .height = 0u};
   mtl_set_scissor_rects(enc, &rect, 1);
}

#define IS_DIRTY(bit) BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_##bit)
#define IS_SHADER_DIRTY(bit)                                                   \
   (cmd->state.dirty_shaders & BITFIELD_BIT(MESA_SHADER_##bit))

static bool
kk_rast_prim_dirty(struct kk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   return IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) || IS_SHADER_DIRTY(VERTEX) ||
          IS_SHADER_DIRTY(GEOMETRY) || IS_SHADER_DIRTY(MESH);
}

static bool
kk_flush_sample_locations(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_rendering_state *render = &gfx->render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   bool needs_update = false;

   /* Determine if the user-provided custom sample locations have changed */
   if (IS_DIRTY(MS_SAMPLE_LOCATIONS_ENABLE) || IS_DIRTY(MS_SAMPLE_LOCATIONS)) {
      needs_update |=
         render->sample_locations_enable != dyn->ms.sample_locations_enable;
      render->sample_locations_enable = dyn->ms.sample_locations_enable;

      if (render->sample_locations_enable) {
         struct vk_sample_locations_state *sample_locations =
            dyn->ms.sample_locations;

         uint32_t count = sample_locations->per_pixel *
                          sample_locations->grid_size.width *
                          sample_locations->grid_size.height;
         needs_update |= render->sample_locations_count != count;
         needs_update |= memcmp(render->sample_locations,
                                dyn->ms.sample_locations->locations,
                                count * sizeof(VkSampleLocationEXT)) != 0;

         render->sample_locations_count = count;
         typed_memcpy(render->sample_locations,
                      dyn->ms.sample_locations->locations, count);
      }
   }

   /* Determine if we have switched to or from multisampled bresenham lines */
   if (kk_rast_prim_dirty(cmd) || IS_DIRTY(RS_LINE_MODE) ||
       IS_DIRTY(MS_RASTERIZATION_SAMPLES)) {
      bool was_ms_bresenham_lines = render->ms_bresenham_lines;
      render->ms_bresenham_lines =
         u_reduced_prim(kk_rast_prim(cmd)) == MESA_PRIM_LINES &&
         dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM &&
         render->samples > 1;

      needs_update |= was_ms_bresenham_lines != render->ms_bresenham_lines;
   }

   if (needs_update) {
      if (render->sample_locations_enable) {
         /* Prioritize user-provided sample locations */
         struct mtl_sample_position sample_positions[KK_MAX_SAMPLES];
         for (uint32_t i = 0; i < KK_MAX_SAMPLES; i++) {
            VkSampleLocationEXT sl = render->sample_locations[i];
            sample_positions[i] = (struct mtl_sample_position){
               /* Metal asserts if values are out of range. Vulkan spec says
                * values are clamped, and dynamic state CTS tests hit this */
               .x = CLAMP(sl.x, KK_MIN_SAMPLE_LOCATION, KK_MAX_SAMPLE_LOCATION),
               .y = CLAMP(sl.y, KK_MIN_SAMPLE_LOCATION, KK_MAX_SAMPLE_LOCATION),
            };
         }

         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, sample_positions,
            render->sample_locations_count);
      } else if (render->ms_bresenham_lines) {
         /* For default sample locations with bresenham lines, set all to center
          * to provide correct rasterization */
         static const struct mtl_sample_position center = {0.5f, 0.5f};
         static const struct mtl_sample_position center_all[KK_MAX_SAMPLES] = {
            center, center, center, center, center, center, center, center};
         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, center_all, gfx->render.samples);
      } else {
         /* If custom sample locations are not needed, reset them */
         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, NULL, 0);
      }
   }

   return needs_update;
}

static void
kk_flush_render_pass(struct kk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   bool needs_restart = kk_flush_sample_locations(cmd);
   bool color_attachment_map_changed = false;

   if (IS_DIRTY(COLOR_ATTACHMENT_MAP)) {
      if (memcmp(render->color_map, dyn->cal.color_map,
                 render->color_att_count * sizeof(render->color_map[0])) != 0) {
         assert(cmd->state.gfx.render_pass_descriptor);

         /* Apply the store ops before the new color map is stored. */
         kk_apply_attachment_store_ops(cmd, true);

         kk_set_color_attachments(
            cmd->state.gfx.render_pass_descriptor, render, dyn, true,
            cmd->state.gfx.render.rendering_to_whole_framebuffer);
         needs_restart = true;
         color_attachment_map_changed = true;
      }
   }
   /* If render pass state changes and the pass is currently active, end the
    * current encoder and prepare to restart it */
   bool active_render = cmd->metal.render != NULL;
   if (needs_restart && active_render) {
      if (cmd->profile)
         cmd->profile->counts.split_state++;
      if (!color_attachment_map_changed) {
         /* Sample locations changed and color attachment map didn't. */
         kk_apply_attachment_store_ops(cmd, true);
      }

      mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_FRAGMENT,
                               MTL_STAGE_FRAGMENT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      cs_end(cmd);
      kk_cmd_buffer_dirty_all_gfx(cmd);
      cmd->state.gfx.need_to_start_render_pass = true;
   }
}

static void
kk_flush_pipeline(struct kk_cmd_buffer *cmd)
{
   struct kk_device *device = kk_cmd_buffer_device(cmd);
   mtl_render_encoder *enc = cs_get_render(cmd);
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   const bool unused_ok = device->vk.enabled_features.dynamicRenderingUnusedAttachments;

   /* Depth/stencil state may be dynamic, handle it as part of the pipeline. */
   if (cmd->state.gfx.is_depth_stencil_dynamic &&
       (IS_DIRTY(DS_DEPTH_TEST_ENABLE) | IS_DIRTY(DS_DEPTH_WRITE_ENABLE) |
        IS_DIRTY(DS_DEPTH_COMPARE_OP) | IS_DIRTY(DS_STENCIL_TEST_ENABLE) |
        IS_DIRTY(DS_STENCIL_OP) | IS_DIRTY(DS_STENCIL_COMPARE_MASK) |
        IS_DIRTY(DS_STENCIL_WRITE_MASK))) {
      kk_cmd_release_dynamic_ds_state(cmd);

      const uint16_t there = unused_ok ? gfx->render.bound : ~0;
      bool has_depth = dyn->rp.attachments & MESA_VK_RP_ATTACHMENT_DEPTH_BIT && there & KK_TARGET_DEPTH;
      bool has_stencil =
         dyn->rp.attachments & MESA_VK_RP_ATTACHMENT_STENCIL_BIT && there & KK_TARGET_STENCIL;
      gfx->depth_stencil_state = kk_compile_depth_stencil_state(
         device, &dyn->ds, has_depth, has_stencil);
      mtl_set_depth_stencil_state(enc, gfx->depth_stencil_state);
   }

   if (IS_SHADER_DIRTY(VERTEX) || IS_SHADER_DIRTY(MESH)) {
      struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_MESH];
      if (!vs)
         vs = cmd->state.shaders[MESA_SHADER_VERTEX];
      mtl_render_pipeline_state *render = vs->pipeline.gfx.render;
      mtl_depth_stencil_state *ds = gfx->depth_stencil_state;
      if (vs->targets != gfx->render.bound && unused_ok) {
         const struct kk_target_variant *v = kk_shader_target_variant(device, vs, &gfx->render);
         render = v ? v->render : NULL;
         if (v && v->ds_handle)
            ds = v->ds_handle;
      }
      gfx->no_pipeline = !render;
      if (render)
         mtl_render_set_pipeline_state(enc, render);
      if (ds)
         mtl_set_depth_stencil_state(enc, ds);
   }

   /* Merge tess info before GS construction since that depends on
    * gfx->tess.prim
    */
   if ((IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL)) &&
       cmd->state.shaders[MESA_SHADER_TESS_CTRL]) {
      struct kk_shader *tesc = cmd->state.shaders[MESA_SHADER_TESS_CTRL];
      struct kk_shader *tese = cmd->state.shaders[MESA_SHADER_TESS_EVAL];

      gfx->tess.info =
         kk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (gfx->tess.info.points) {
         gfx->tess.prim = MESA_PRIM_POINTS;
      } else if (gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES) {
         gfx->tess.prim = MESA_PRIM_LINES;
      } else {
         gfx->tess.prim = MESA_PRIM_TRIANGLES;
      }
   }
}

static void
kk_init_heap(const void *data)
{
   struct kk_cmd_buffer *cmd = (struct kk_cmd_buffer *)data;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   size_t size = 128 * 1024 * 1024;
#if defined(_WIN32) && !defined(_WIN64)
   /* Keep 32-bit process VA footprint bounded. */
   size = 16 * 1024 * 1024;
#elif KK_AIR
   /* The guest's kernel driver makes buffer objects of at most 64 MiB. */
   size = 64 * 1024 * 1024;
#endif
   if (kk_alloc_bo(dev, &dev->vk.base, size, 0, &dev->heap) != VK_SUCCESS) {
      dev->heap = NULL;
      return;
   }

   struct poly_heap *map = (struct poly_heap *)dev->heap->cpu;

   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   *map = (struct poly_heap){
      .base = dev->heap->gpu + sizeof(struct poly_heap),
      .size = size - sizeof(struct poly_heap),
   };
}

static uint64_t
heap_room(const struct kk_device *dev)
{
   return dev->heap->size_B - 2u * sizeof(struct poly_heap);
}

uint64_t
kk_heap(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   util_call_once_data(&dev->heap_init_once, kk_init_heap, cmd);
   if (unlikely(dev->heap == NULL)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return 0;
   }

#if KK_REMOTE
   if (cmd->prep) {
      /* It is free unless a draw of the open encoder needs it, also one whose
       * work was done between the encoders. The block before the encoder waits
       * for all that came before, and all waits for its end. */
      if (!cmd->heap_live) {
         libkk_write_u32(cmd, kk_grid_1d(1), true,
                         dev->heap->gpu + offsetof(struct poly_heap, bottom),
                         0u);
         kosm_prep_fence(cmd->prep);
         cmd->heap_live = true;
      }
      return dev->heap->gpu;
   }
#endif

   /* We need to free all allocations after each command buffer execution */
   if (!cmd->uses_heap) {
      /* Wait for the stages that use the heap in other command buffers. */
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);
      mtl_barrier_after_queue_stages(enc, MTL_STAGE_DISPATCH | MTL_STAGE_VERTEX,
                                     MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
      if (used_stages & MTL_STAGE_DISPATCH)
         mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      uint64_t addr = dev->heap->gpu;

      /* Zeroing the allocated index frees everything. Force compute encoder
       * since this path is only taken by tessellation, GS and unroll, which
       * already force a compute encoder break */
      libkk_write_u32(cmd, kk_grid_1d(1), true,
                      addr + offsetof(struct poly_heap, bottom), 0u);

      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      /* Ensure heap is set to 0 before we allocate anything. */
      mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                               MTL_STAGE_DISPATCH | MTL_STAGE_VERTEX,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      cmd->uses_heap = true;
      cmd->heap_live = true;
      const uint64_t size = heap_room(dev);
      cmd->heap_left = size - MIN2(cmd->heap_need, size);
   }

   return dev->heap->gpu;
}

/* GPU-generated indices are allocated from the heap, past its header */
struct kk_addr_range
kk_heap_indices(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   uint64_t heap = kk_heap(cmd);
   if (unlikely(heap == 0))
      return (struct kk_addr_range){0};

   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   return (struct kk_addr_range){
      .addr = heap + sizeof(struct poly_heap),
      .range = dev->heap->size_B - sizeof(struct poly_heap),
   };
}

enum kk_predicate_op : uint16_t {
   /* value > draw_id */
   KK_PREDICATE_GT_DRAW_ID,
   /* value == 0 */
   KK_PREDICATE_EQ_ZERO,
   /* value != 0 */
   KK_PREDICATE_NEQ_ZERO,
};

struct kk_draw_command {
   enum mesa_prim prim;
   /* Mask of stages that need per-draw data uploaded */
   uint32_t upload_mask;
   struct kk_addr_range index_buffer;
   uint32_t restart_index;
   uint8_t index_buffer_el_size_B;
   bool indirect;
   bool indexed;
   bool restart;
   bool flatshade_first;
   bool prefix_indices;
   uint8_t pad_[2];
   uint32_t predicate_count;
   enum kk_predicate_op predicate_op[2];
   uint32_t draw_count;
   uint64_t predicate_addr[2];

   union {
      struct {
         uint64_t addr;
         uint32_t stride;
      } indirect_command;
      /* Direct commands borrow the caller's array until kk_draw_with_ids
       * returns. Conversion uploads the array before reusing this union. */
      const VkDrawIndirectCommand *draws;
      const VkDrawIndexedIndirectCommand *indexed_draws;
   };
};
static_assert(sizeof(struct kk_draw_command) == 80u, "Packed struct");

struct kk_draw_data {
   /* For non-indirect, 0 is vertex/index count, 1 instance count and 2 first
    * instance */
   struct kk_grid grid;
   struct {
      struct kk_addr_range gpu;
      uint32_t el_size_B;
   } index;
   uint32_t vertex_offset;
   enum mtl_primitive_type primitive_type;
};

static uint64_t
kk_upload_vertex_params(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_data *data)
{
   /* Threadgroup size of indirect-local dispatches */
   const uint32_t wg_size[3] = {KK_POLY_WG_SIZE, 1, 1};

   struct poly_vertex_params params;
   poly_vertex_params_init(&params, 0, wg_size);

   /* XXX: We should deduplicate this logic */
   bool indirect = kk_grid_is_indirect(data->grid);

   if (!indirect)
      poly_vertex_params_set_draw(&params, data->grid.size.x,
                                  data->grid.size.y);

   if (data->index.el_size_B) {
      params.index_buffer = data->index.gpu.addr;
      params.index_buffer_range_el =
         data->index.gpu.range / data->index.el_size_B;
   }

   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   params.outputs = vs->info.outputs_written;

   if (!indirect) {
      uint32_t verts = data->grid.size.x, instances = data->grid.size.y;
      unsigned vb_size =
         poly_tcs_in_size(verts * instances, vs->info.outputs_written);

      /* Allocate if there are any outputs, or use the null sink to trap
       * reads if there aren't. Those reads are undefined but should not
       * fault. Affects:
       *
       *    dEQP-VK.pipeline.monolithic.no_position.explicit_declarations.basic.single_view.v0_g1
       */
      if (vb_size)
         params.output_buffer = kk_pool_alloc_gpu(cmd, vb_size, 4).gpu;
      else
         params.output_buffer = 0u;
   }

   cmd->state.gfx.per_draw_data.vertex_outputs = params.outputs;

   return kk_pool_upload(cmd, &params, sizeof(params), 8).gpu;
}

static void
kk_upload_tess_params(struct kk_cmd_buffer *cmd, struct poly_tess_params *out,
                      const struct kk_draw_data *draw)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *tcs = cmd->state.shaders[MESA_SHADER_TESS_CTRL];

   enum poly_tess_partitioning partitioning =
      gfx->tess.info.spacing == TESS_SPACING_EQUAL
         ? POLY_TESS_PARTITIONING_INTEGER
      : gfx->tess.info.spacing == TESS_SPACING_FRACTIONAL_ODD
         ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
         : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;

   struct poly_tess_params args = {
      .heap = kk_heap(cmd),
      .tcs_stride_el = tcs->info.tess.tcs_output_stride / 4,
      .statistic = 0u,
      .input_patch_size = dyn->ts.patch_control_points,
      .output_patch_size = tcs->info.tess.tcs_output_patch_size,
      .tcs_patch_constants = tcs->info.tess.tcs_nr_patch_outputs,
      .tcs_per_vertex_outputs = tcs->info.tess.tcs_per_vertex_outputs,
      .partitioning = partitioning,
      .points_mode = gfx->tess.info.points,
      .isolines = gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES,
   };

   if (!args.points_mode && gfx->tess.info.mode != TESS_PRIMITIVE_ISOLINES) {
      args.ccw = gfx->tess.info.ccw;
      args.ccw ^=
         dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
   }

   uint32_t draw_stride_el = 5;
   size_t draw_stride_B = draw_stride_el * sizeof(uint32_t);

   /* heap is allocated by kk_heap */
   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   args.patch_coord_buffer = dev->heap->gpu + sizeof(struct poly_heap);

   if (!kk_grid_is_indirect(draw->grid)) {
      unsigned in_patches = draw->grid.size.x / args.input_patch_size;
      unsigned unrolled_patches = in_patches * draw->grid.size.y;

      uint32_t alloc = 0;
      uint32_t tcs_out_offs = alloc;
      alloc += unrolled_patches * args.tcs_stride_el * sizeof(uint32_t);

      uint32_t patch_coord_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      uint32_t count_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      struct kk_ptr ptr = kk_pool_alloc_gpu(cmd, alloc, 4);
      struct kk_ptr draw_ptr = kk_pool_alloc(cmd, draw_stride_B, 4);
      if (unlikely(!ptr.gpu || !draw_ptr.gpu)) {
         memset(out, 0, sizeof(*out));
         return;
      }
      gfx->tess.out_draws_addr = draw_ptr.gpu;
      uint64_t addr = ptr.gpu;
      args.tcs_buffer = addr + tcs_out_offs;
      args.patches_per_instance = in_patches;
      args.coord_allocs = addr + patch_coord_offs;
      args.nr_patches = unrolled_patches;
      args.out_draws = draw_ptr.gpu;
      args.counts = addr + count_offs;
   } else {
      /* Allocate 3x indirect global+local grids for VS/TCS/tess */
      uint32_t grid_stride = sizeof(uint32_t) * 3;
      gfx->tess.indirect_ptr = kk_pool_alloc(cmd, grid_stride * 3, 4);

      struct kk_ptr ptr = kk_pool_alloc(cmd, draw_stride_B, 4);
      gfx->tess.out_draws_addr = ptr.gpu;
      args.out_draws = ptr.gpu;
   }

   memcpy(out, &args, sizeof(args));
}

/* Whether the draw goes through a GS made to capture transform feedback
 * from the pipeline's last stage, and no GS of the application's. */
static bool
kk_gs_is_passthrough(const struct kk_cmd_buffer *cmd)
{
   return !cmd->state.shaders[MESA_SHADER_GEOMETRY] && kk_gs_info(cmd) != NULL;
}

static enum mesa_prim
kk_gs_in_prim(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.shaders[MESA_SHADER_TESS_EVAL])
      return cmd->state.gfx.tess.prim;

   enum mesa_prim prim = vk_topology_to_mesa(
      cmd->vk.dynamic_graphics_state.ia.primitive_topology);

   /* kk_draw rewrote the draw to the lines or triangles themselves */
   if (kk_gs_is_passthrough(cmd) && mesa_prim_has_adjacency(prim))
      return u_reduced_prim(prim);

   return prim;
}

/* The words transform feedback's passes need where no buffer or query is:
 * zeros to read as offsets, and a place for counters nothing asks for. */
static void
kk_xfb_scratch(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   if (gfx->xfb.zeros)
      return;

   struct kk_ptr scratch =
      kk_pool_alloc(cmd, (KK_MAX_XFB_BUFFERS + 2u) * sizeof(uint32_t), 8u);
   if (scratch.cpu)
      memset(scratch.cpu, 0, (KK_MAX_XFB_BUFFERS + 2u) * sizeof(uint32_t));
   gfx->xfb.zeros = scratch.gpu;
   gfx->xfb.sink = scratch.gpu + KK_MAX_XFB_BUFFERS * sizeof(uint32_t);
}

/* Dispatches one of the kernels of kk_nir_xfb.c over `threads` threads, the
 * way kk_dispatch_precomp does libkk's. */
static void
kk_dispatch_xfb_kernel(struct kk_cmd_buffer *cmd, enum kk_xfb_kernel kernel,
                       uint32_t threads, const void *args, size_t args_size)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   mtl_compute_pipeline_state *pipeline = kk_device_xfb_kernel(dev, kernel);
   if (unlikely(pipeline == NULL)) {
      mesa_loge("kk: transform feedback's kernel %u has no pipeline", kernel);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct kk_ptr data = kk_pool_upload(cmd, args, args_size, 8u);
   if (unlikely(!data.gpu))
      return;

   mtl_compute_encoder *enc = cs_get_compute(cmd);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
#if KK_PVG_TRACKING
   pvg_encoder_set_bound_tracking(enc);
#endif

   mtl_set_address(cmd->argument_table, data.gpu, 0u);
   mtl_compute_set_pipeline_state(enc, pipeline);
   mtl_dispatch_threads(enc, (struct mtl_size){threads, 1u, 1u},
                        (struct mtl_size){1u, 1u, 1u});
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   /* Rebind the existing root. */
   mtl_set_address(cmd->argument_table, cmd->state.root_addr, 0u);
}

static uint64_t
kk_upload_geometry_params(struct kk_cmd_buffer *cmd,
                          const struct kk_draw_data *draw, bool restart)
{
   /* The tessellator output always feeds the GS indirectly */
   bool indirect = kk_grid_is_indirect(draw->grid) ||
                   cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   const struct poly_gs_info *gs = kk_gs_info(cmd);
   enum poly_gs_shape shape = gs->shape;
   uint32_t max_indices = gs->max_indices;

   enum mesa_prim mode = kk_gs_in_prim(cmd);
   if (restart)
      mode = u_decomposed_prim(mode);

   const uint32_t wg_size[3] = {KK_POLY_WG_SIZE, 1, 1};

   struct poly_geometry_params params;
   poly_geometry_params_init(&params, mode, wg_size);

   if (gs->xfb) {
      /* What the pre-GS kernel and the capture read and write. Without
       * vkCmdBeginTransformFeedbackEXT the buffers have no room, so nothing
       * is written and only the primitives needed are counted. */
      kk_xfb_scratch(cmd);
      for (uint32_t i = 0u; i < KK_MAX_XFB_BUFFERS; ++i) {
         bool bound = gfx->xfb.active && gfx->xfb.buffers[i].range != 0u;
         params.xfb_base_original[i] = bound ? gfx->xfb.buffers[i].addr : 0u;
         params.xfb_size[i] = bound ? gfx->xfb.buffers[i].range : 0u;
         params.xfb_offs_ptrs[i] =
            (bound ? gfx->xfb.offsets : gfx->xfb.zeros) + i * sizeof(uint32_t);

         uint64_t query = gfx->xfb.query[i];
         params.xfb_prims_generated_counter[i] = query ? query : gfx->xfb.sink;
         params.prims_generated_counter[i] =
            query ? query + sizeof(uint64_t) : gfx->xfb.sink;
         params.xfb_overflow[i] = gfx->xfb.sink;
      }
      params.xfb_any_overflow = gfx->xfb.sink;

      /* Counts that are not summed are added up in one place */
      params.count_buffer_stride = gs->count_words * sizeof(uint32_t);
      if (!gs->prefix_sum && params.count_buffer_stride) {
         struct kk_ptr counts = kk_pool_alloc(cmd, 16u, 4u);
         if (counts.cpu)
            memset(counts.cpu, 0, 16u);
         params.count_buffer = counts.gpu;
      }
   }

   if (indirect) {
      /* The indirect setup kernel writes the draw and allocates from the
       * heap, including the index buffer */
      if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED)
         gfx->gs.index = kk_heap_indices(cmd);
   } else {
      poly_geometry_params_set_draw(&params, mode, shape, max_indices,
                                    draw->grid.size.x, draw->grid.size.y);

      gfx->gs.index_count = params.draw.index_count;
      gfx->gs.instance_count = params.draw.instance_count;

      if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         uint32_t size_B = gfx->gs.index_count * sizeof(uint32_t);
         params.output_index_buffer = kk_pool_alloc_gpu(cmd, size_B, 4).gpu;
         gfx->gs.index.addr = params.output_index_buffer;
         gfx->gs.index.range = size_B;
      }

      uint32_t counts_B = params.input_primitives * params.count_buffer_stride;
      if (gs->xfb && gs->prefix_sum && counts_B)
         params.count_buffer = kk_pool_alloc_gpu(cmd, counts_B, 4).gpu;
   }

   if (shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      /* Metal has no 8-bit indices and restarts 16-bit ones at 0xFFFF */
      uint16_t indices[ARRAY_SIZE(gs->topology)];
      for (uint32_t i = 0u; i < max_indices; ++i) {
         uint8_t index = gs->topology[i];
         indices[i] = index == UINT8_MAX ? UINT16_MAX : index;
      }

      uint32_t size_B = max_indices * sizeof(uint16_t);
      gfx->gs.index.addr = kk_pool_upload(cmd, indices, size_B, 4).gpu;
      gfx->gs.index.range = size_B;
      /* The capture of transform feedback reads them there */
      params.output_index_buffer = gfx->gs.index.addr;
   }

   return kk_pool_upload(cmd, &params, sizeof(params), 8).gpu;
}

static void
kk_flush_dynamic_state(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   mtl_render_encoder *enc = cs_get_render(cmd);

   if (cmd->state.shaders[MESA_SHADER_VERTEX] && IS_DIRTY(VI_BINDING_STRIDES)) {
      u_foreach_bit(ndx, dyn->vi->bindings_valid) {
         desc->root.draw.buffer_strides[ndx] = dyn->vi_binding_strides[ndx];
      }
      desc->root_dirty = true;
   }

   if (IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE)) {
      if (dyn->rs.rasterizer_discard_enable) {
         set_empty_scissor(enc);
      } else {
         /* Enforce setting the correct scissors */
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
      }
   }

   if (IS_DIRTY(RS_CULL_MODE) || kk_rast_prim_dirty(cmd)) {
      /* Only disable rendering if primitive type is culled. */
      gfx->is_cull_front_and_back =
         dyn->rs.cull_mode == VK_CULL_MODE_FRONT_AND_BACK &&
         u_reduced_prim(kk_rast_prim(cmd)) == MESA_PRIM_TRIANGLES;
      if (gfx->is_cull_front_and_back) {
         set_empty_scissor(enc);
      } else {
         mtl_set_cull_mode(enc,
                           vk_front_face_to_mtl_cull_mode(dyn->rs.cull_mode));
         /* A topology transition can also change the line bias. */
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
      }
   }

   const struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   const uint8_t conservative = vs ? vs->info.vs.conservative : 0;

   /* We enable raster discard by setting scissor to size (0, 0) */
   if (!(dyn->rs.rasterizer_discard_enable || gfx->is_cull_front_and_back) &&
       (IS_DIRTY(VP_VIEWPORT_COUNT) || IS_DIRTY(VP_VIEWPORTS) ||
        IS_DIRTY(VP_SCISSOR_COUNT) || IS_DIRTY(VP_SCISSORS) ||
        IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE) ||
        IS_DIRTY(RS_LINE_MODE) || IS_DIRTY(MS_RASTERIZATION_SAMPLES) ||
        IS_DIRTY(MS_SAMPLE_LOCATIONS_ENABLE) || conservative != gfx->conservative)) {
      double bias_x = 0.0, bias_y = 0.0;
#if KK_REMOTE
      /* At diamond boundaries Metal can give the shared pixel to the
       * wrong segment. Approximate Vulkan's (-epsilon, -epsilon^2) endpoint
       * perturbation on the subpixel grid. The Y term rounds to zero.
       * Moving the origin applies the same tie-break to both endpoints.
       *
       * It also takes the last pixel from a line drawn to the right that
       * ends on that pixel's edge, as one across the framebuffer does.
       * With no bias Metal takes it from a line drawn down instead. Any
       * shift of the origin costs one of the four directions its last
       * pixel. Default lines need not follow the diamond rule, so a mesh
       * shader's move down, which leaves that to lines drawn up. */
      if (gfx->render.samples == 1 && dyn->ms.rasterization_samples == 1 &&
          !dyn->ms.sample_locations_enable &&
          (dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_DEFAULT ||
           dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM) &&
          u_reduced_prim(kk_rast_prim(cmd)) == MESA_PRIM_LINES) {
         const double subpixel =
            1.0 / (1u << pdev->vk.properties.subPixelPrecisionBits);
         if (dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_DEFAULT &&
             cmd->state.shaders[MESA_SHADER_MESH])
            bias_y = subpixel;
         else
            bias_x = -subpixel;
      }
#endif
      kk_flush_vp_state(cmd, bias_x, bias_y, conservative == 2);
   }

   if (IS_DIRTY(VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE)) {
      desc->root.draw.clip_z_coeff =
         dyn->vp.depth_clip_negative_one_to_one ? 0.5f : 0.0f;
      desc->root_dirty = true;
   }

   if (IS_DIRTY(RS_FRONT_FACE) || IS_DIRTY(TS_DOMAIN_ORIGIN) ||
       IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL)) {
      bool front_face_ccw = dyn->rs.front_face != VK_FRONT_FACE_CLOCKWISE;
      if (cmd->state.shaders[MESA_SHADER_TESS_EVAL]) {
         front_face_ccw ^= gfx->tess.info.ccw;
         front_face_ccw ^=
            dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
      }
      mtl_set_front_face_winding(enc, front_face_ccw
                                         ? MTL_WINDING_COUNTER_CLOCKWISE
                                         : MTL_WINDING_CLOCKWISE);
   }

   if (IS_DIRTY(RS_DEPTH_BIAS_FACTORS) || IS_DIRTY(RS_DEPTH_BIAS_ENABLE)) {
      if (dyn->rs.depth_bias.enable)
         mtl_set_depth_bias(enc, dyn->rs.depth_bias.constant_factor,
                            dyn->rs.depth_bias.slope_factor,
                            dyn->rs.depth_bias.clamp);
      else
         mtl_set_depth_bias(enc, 0.0f, 0.0f, 0.0f);
   }

   if (IS_DIRTY(RS_POLYGON_MODE)) {
      /* Metal supports solid Fill and wireframe Lines (no polygon-point fill mode). */
      mtl_set_triangle_fill_mode(enc,
                                 dyn->rs.polygon_mode == VK_POLYGON_MODE_LINE
                                    ? MTL_TRIANGLE_FILL_MODE_LINES
                                    : MTL_TRIANGLE_FILL_MODE_FILL);
   }

   if (IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE) ||
       IS_DIRTY(VP_VIEWPORT_COUNT) || IS_DIRTY(VP_VIEWPORTS) ||
       conservative != gfx->conservative ||
       (conservative && (IS_DIRTY(VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) || IS_DIRTY(RS_POLYGON_MODE)))) {
      /* Mapping of Vulkan clamp/clip combinations to Metal:
       * - Clamp Off, Clip Off:
       *     Use Metal's clamp mode with the viewport depth range set to [0, 1],
       *     effectively disabling both clip and clamp. Emulate the viewport Z
       *     transform in the vertex shader.
       * - Clamp Off, Clip On:
       *     Exact match to Metal's clip mode.
       * - Clamp On, Clip Off:
       *     Exact match to Metal's clamp mode.
       * - Clamp On, Clip On:
       *     Use Metal's clip mode, and emulate clamp in the fragment shader.
       */
      bool clamp = dyn->rs.depth_clamp_enable;
      bool clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);

      /* Clipped already with conservative rasterization, and what goes on past
       * the triangle's edge must not be. */
      gfx->conservative = conservative;
      if (conservative) {
         for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
            const VkViewport *vp = &dyn->vp.viewports[i];
            desc->root.conservative.viewport_size[i][0] = fabsf(vp->width);
            desc->root.conservative.viewport_size[i][1] = fabsf(vp->height);
            desc->root.conservative.viewport_place[i][0] = vp->x + vp->width * 0.5f;
            desc->root.conservative.viewport_place[i][1] = vp->y + vp->height * 0.5f;
            desc->root.conservative.viewport_place[i][2] = vp->height < 0 ? -1 : 1;
         }
         desc->root.conservative.flags =
            (clip ? KK_CONSERVATIVE_CLIP : 0) |
            (dyn->vp.depth_clip_negative_one_to_one ? KK_CONSERVATIVE_NEGATIVE_ONE : 0) |
            (dyn->rs.polygon_mode != VK_POLYGON_MODE_FILL ? KK_CONSERVATIVE_LINES : 0);
         /* a wireframe is not clipped yet but for its depth, if the fragment shader has that */
         if (dyn->rs.polygon_mode == VK_POLYGON_MODE_FILL || conservative == 2) {
            clamp |= clip;
            clip = false;
         }
      }

      enum mtl_depth_clip_mode mode =
         clip ? MTL_DEPTH_CLIP_MODE_CLIP : MTL_DEPTH_CLIP_MODE_CLAMP;
      mtl_set_depth_clip_mode(enc, mode);

      desc->root.draw.emulate_depth_clamp = clamp && clip;
      desc->root.draw.emulate_viewport_z = !clamp && !clip;
      if (desc->root.draw.emulate_depth_clamp ||
          desc->root.draw.emulate_viewport_z) {
         /* Ensure viewport depth ranges are up to date now, since we are
          * dirtying root anyway. */
         for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
            const VkViewport *vp = &dyn->vp.viewports[i];

            /* These are mutually exclusive. Clamp expects the actual minimum
             * and maximum values, viewport transform supports inverted depth */
            if (desc->root.draw.emulate_depth_clamp) {
               desc->root.draw.viewport_z_range[i * 2] =
                  MIN2(vp->minDepth, vp->maxDepth);
               desc->root.draw.viewport_z_range[i * 2 + 1] =
                  MAX2(vp->minDepth, vp->maxDepth);
            } else {
               desc->root.draw.viewport_z_range[i * 2] = vp->minDepth;
               desc->root.draw.viewport_z_range[i * 2 + 1] = vp->maxDepth;
            }
         }
      }
      if (conservative == 2) { /* the fragment shader has the depth */
         for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
            desc->root.draw.viewport_z_range[i * 2] = dyn->vp.viewports[i].minDepth;
            desc->root.draw.viewport_z_range[i * 2 + 1] = dyn->vp.viewports[i].maxDepth;
         }
      }
      desc->root_dirty = true;
   }

   if ((IS_DIRTY(DS_DEPTH_BOUNDS_TEST_ENABLE) ||
        IS_DIRTY(DS_DEPTH_BOUNDS_TEST_BOUNDS)) &&
       kk_gpu_supports_depth_bounds(&pdev->info)) {
      /* Metal does not expose a separate flag for enabling the depth bounds
       * test. Instead, it treats [0, 1] as disabled. */
      bool bounds_enable = dyn->ds.depth.bounds_test.enable;
      float bounds_min = bounds_enable ? dyn->ds.depth.bounds_test.min : 0.0f;
      float bounds_max = bounds_enable ? dyn->ds.depth.bounds_test.max : 1.0f;
      mtl_set_depth_test_bounds(enc, bounds_min, bounds_max);
   }

   if (IS_DIRTY(DS_STENCIL_REFERENCE))
      mtl_set_stencil_references(
         enc, cmd->vk.dynamic_graphics_state.ds.stencil.front.reference,
         cmd->vk.dynamic_graphics_state.ds.stencil.back.reference);

   if (IS_DIRTY(CB_BLEND_CONSTANTS)) {
      static_assert(sizeof(desc->root.draw.blend_constant) ==
                       sizeof(dyn->cb.blend_constants),
                    "common size");

      memcpy(desc->root.draw.blend_constant, dyn->cb.blend_constants,
             sizeof(dyn->cb.blend_constants));
      desc->root_dirty = true;
   }

   if (cmd->state.shaders[MESA_SHADER_VERTEX] &&
       (IS_DIRTY(VI) || IS_DIRTY(VI_BINDINGS_VALID) ||
        IS_DIRTY(VI_BINDING_STRIDES) || gfx->dirty & KK_DIRTY_VB)) {
      struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
      unsigned slot = 0;
      u_foreach_bit(i, vs->info.vs.attribs_read) {
         if (dyn->vi->attributes_valid & BITFIELD_BIT(i)) {
            struct vk_vertex_attribute_state attr = dyn->vi->attributes[i];
            struct kk_addr_range vb = gfx->vb.addr_range[attr.binding];

            desc->root.draw.attrib_clamps[slot] = kk_calculate_vbo_clamp(
               vb.addr, 0, vk_format_to_pipe_format(attr.format), vb.range,
               dyn->vi_binding_strides[attr.binding], attr.offset,
               &desc->root.draw.attrib_base[slot]);
            desc->root.draw.buffer_strides[attr.binding] =
               dyn->vi_binding_strides[attr.binding];
         }
         slot++;
      }
      desc->root_dirty = true;
   }

   if (kk_root_needs_upload(cmd, desc))
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

   if (desc->root.addr) {
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);
   }

   if (gfx->dirty & KK_DIRTY_OCCLUSION) {
      const struct kk_query_table *table = &dev->occlusion_queries;
#if KK_PVG && !KK_REMOTE
      /* The query's page of the table, which may not be the pass's own. */
      mtl_set_visibility_result_buffer(
         enc, kk_query_table_page(table, gfx->occlusion.index)->map);
#endif
      mtl_set_visibility_result_mode(
         enc, gfx->occlusion.mode,
         kk_query_table_place(table, gfx->occlusion.index) * sizeof(uint64_t));
   }
}

#if KK_PVG_TRACKING
static inline uint32_t
kk_gfx_pre_frag_used_tex_sets_mask(const struct kk_cmd_buffer *cmd)
{
   uint32_t mask = 0;
   for (uint32_t st = MESA_SHADER_VERTEX; st <= MESA_SHADER_GEOMETRY; st++) {
      if (cmd->state.shaders[st])
         mask |= cmd->state.shaders[st]->info.used_tex_sets_mask;
   }
   if (cmd->state.shaders[MESA_SHADER_TASK])
      mask |= cmd->state.shaders[MESA_SHADER_TASK]->info.used_tex_sets_mask;
   if (cmd->state.shaders[MESA_SHADER_MESH])
      mask |= cmd->state.shaders[MESA_SHADER_MESH]->info.used_tex_sets_mask;
   if (cmd->in_meta)
      mask &= 1u;
   return mask;
}

static inline uint32_t
kk_gfx_frag_used_tex_sets_mask(const struct kk_cmd_buffer *cmd)
{
   uint32_t mask = cmd->state.shaders[MESA_SHADER_FRAGMENT]
                      ? cmd->state.shaders[MESA_SHADER_FRAGMENT]
                           ->info.used_tex_sets_mask
                      : 0u;
   if (cmd->in_meta)
      mask &= 1u;
   return mask;
}
#endif

#if KK_REMOTE
#define KK_REMOTE_PASS_QUERIES 16000

/* Metal under Kosmodrom kept only the first 16384 visibility results of a
 * pass in the default visibility result type (a pass of 32768 queries read
 * 0 from the 16385th on; passes of 4096 at the same places were right). The
 * helper accumulates now, and the pass is still ended here before its
 * 16000th query (its stores forced, as at a barrier split) and starts again
 * at the next encoder use. Counted per flush of a query, which may count one
 * twice: the pass ends early, never late.
 *
 * And Metal writes a visibility result only below 256 KiB from the start of
 * the pass's visibility buffer, which the helper makes of the whole region
 * the pass names: a result further in read 0, with no error. So the pass's
 * visibility buffer is the page of the table the query lies in, a region of
 * its own, and the pass is ended in the same way where its queries go on in
 * another page. */
static void
kk_flush_occlusion_count(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   if (!(gfx->dirty & KK_DIRTY_OCCLUSION) ||
       gfx->occlusion.mode == MTL_VISIBILITY_RESULT_MODE_DISABLED ||
       !gfx->render_pass_descriptor)
      return;

   const struct kk_bo *page = kk_query_table_page(
      &kk_cmd_buffer_device(cmd)->occlusion_queries, gfx->occlusion.index);
   bool cut = false;
   if (page != gfx->occlusion.page) {
      mtl_render_pass_descriptor_set_visibility_buffer(
         gfx->render_pass_descriptor, page->map);
      gfx->occlusion.page = page;
      cut = cmd->metal.render != NULL;
   }

   if (cmd->metal.render) {
      if (cmd->metal.render != gfx->occlusion.enc) {
         gfx->occlusion.enc = cmd->metal.render;
         gfx->occlusion.enc_queries = 0;
      }
      if (++gfx->occlusion.enc_queries > KK_REMOTE_PASS_QUERIES)
         cut = true;
   }
   if (!cut)
      return;

   if (cmd->profile)
      cmd->profile->counts.split_query++;
   kk_apply_attachment_store_ops(cmd, true);
   cs_end(cmd);
   kk_cmd_buffer_dirty_all_gfx(cmd);
   gfx->need_to_start_render_pass = true;
   gfx->occlusion.enc = NULL;
   gfx->occlusion.enc_queries = 0;
}
#endif

void
kk_flush_gfx_state(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_descriptor_state *desc = &gfx->descriptors;

#if KK_REMOTE
   kk_flush_occlusion_count(cmd);
#endif
   kk_flush_render_pass(cmd);
   kk_flush_pipeline(cmd);

   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);

#if KK_PVG_TRACKING
   kk_pvg_flush_descriptor_uses(desc, cmd->metal.render,
                                kk_gfx_pre_frag_used_tex_sets_mask(cmd),
                                kk_gfx_frag_used_tex_sets_mask(cmd));
#endif

   kk_flush_dynamic_state(cmd);

   cmd->state.dirty_shaders = 0u;
   cmd->state.gfx.dirty = 0u;
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
}
#undef IS_SHADER_DIRTY
#undef IS_DIRTY

/* Returns true if the draw was successfully converted. */
static bool
kk_convert_to_indirect_draw(struct kk_cmd_buffer *cmd,
                            struct kk_draw_command *data)
{
   if (data->indirect)
      return true;

   uint32_t draw_stride = data->indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                        : sizeof(VkDrawIndirectCommand);
   const void *draws = data->indexed ? (const void *)data->indexed_draws
                                     : (const void *)data->draws;
   struct kk_ptr indirect_draw =
      kk_pool_upload(cmd, draws, data->draw_count * draw_stride, 4u);

   if (unlikely(!indirect_draw.gpu))
      return false;

   data->indirect_command.addr = indirect_draw.gpu;
   data->indirect_command.stride = draw_stride;
   data->indirect = true;

   return true;
}

/* Returns true if the call succeeds. */
static bool
kk_predicate_draws(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   assert(data->predicate_count);

   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   assert((data->indirect_command.stride % sizeof(uint32_t)) == 0 &&
          "stride is not aligned");

   uint32_t out_stride = data->indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                       : sizeof(VkDrawIndirectCommand);
   struct kk_ptr patched =
      kk_pool_alloc(cmd, out_stride * data->draw_count, 4u);
   if (unlikely(!patched.gpu))
      return false;

   uint64_t in_addr = data->indirect_command.addr;
   uint32_t out_stride_el = out_stride / sizeof(uint32_t);
   uint32_t in_stride_el = data->indirect_command.stride / sizeof(uint32_t);

   /* TODO_KOSMICKRISP: This can be accomplished more efficiently using device
    * generated commands, constructing an indirect command buffer on the GPU
    * which only contains the commands to run if the condition is true. For the
    * time being, we apply predicates by zeroing out disabled indirect data */
   struct kk_grid grid = kk_grid_1d(data->draw_count);
   for (uint32_t i = 0; i < data->predicate_count; i++) {
      uint64_t addr = data->predicate_addr[i];
      switch (data->predicate_op[i]) {
      case KK_PREDICATE_GT_DRAW_ID:
         libkk_predicate_indirect_gt_draw_id(cmd, grid, true, patched.gpu,
                                             in_addr, addr, out_stride_el,
                                             in_stride_el);
         break;
      case KK_PREDICATE_EQ_ZERO:
         libkk_predicate_indirect_eq_zero(cmd, grid, true, patched.gpu, in_addr,
                                          addr, out_stride_el, in_stride_el);
         break;
      case KK_PREDICATE_NEQ_ZERO:
         libkk_predicate_indirect_neq_zero(cmd, grid, true, patched.gpu,
                                           in_addr, addr, out_stride_el,
                                           in_stride_el);
         break;
      default:
         UNREACHABLE("Unsupported indirect draw predicate");
      }

      if (i == 0) {
         /* Further predicates will operate on previous patched data */
         in_addr = patched.gpu;
         in_stride_el = out_stride_el;
      }

      /* Make the indirect commands visible for future compute work.
       * There will be a future barrier that makes it visible for the vertex
       * stage. A predicate Kosmodrom ran before the pass (kk_dispatch_precomp)
       * opened no compute encoder. */
      if (cmd->metal.compute)
         mtl_barrier_after_encoder_stages(cmd->metal.compute,
                                          MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   data->indirect_command.addr = patched.gpu;
   data->indirect_command.stride = out_stride;
   data->predicate_count = 0;

   return true;
}

/* Points the draw at the 32-bit heap indices an unroll kernel wrote */
static void
kk_set_unrolled_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                     enum mesa_prim prim, uint64_t out_draws)
{
   data->prim = prim;
   data->index_buffer = kk_heap_indices(cmd);
   data->restart_index = UINT32_MAX;
   data->index_buffer_el_size_B = 4u;
   data->indirect = true;
   data->indexed = true;
   data->restart = false;
   data->flatshade_first = true;
   data->indirect_command.addr = out_draws;
   data->indirect_command.stride = sizeof(VkDrawIndexedIndirectCommand);
}

/* Unrolling will always be done through indirect rendering, so if this is
 * called from non-indirect calls, we will fake it. */
static bool
kk_unroll_geometry(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   assert((data->indirect_command.stride % sizeof(uint32_t)) == 0 &&
          "stride is not aligned");

   struct kk_ptr out_draws = kk_pool_alloc(
      cmd, data->draw_count * sizeof(VkDrawIndexedIndirectCommand), 4u);
   if (unlikely(!out_draws.gpu))
      return false;

   struct libkk_unroll_geometry_args info = {
      .index_buffer = data->index_buffer.addr,
      .heap = kk_heap(cmd),
      .in_draw = data->indirect_command.addr,
      .out_draw = out_draws.gpu,
      .in_draw_stride_el = data->indirect_command.stride / sizeof(uint32_t),
      /* Handle primitive restart disable by forcing index to UINT32_MAX */
      .restart_index = !data->restart ? UINT32_MAX : data->restart_index,
      .index_buffer_size_el =
         data->indexed ? data->index_buffer.range / data->index_buffer_el_size_B
                       : 0u,
      .in_el_size_B = data->index_buffer_el_size_B,
      .out_el_size_B = 4u,
      .flatshade_first = data->flatshade_first,
      .mode = data->prim,
   };

   libkk_unroll_geometry_struct(cmd, kk_grid_1d(1024 * data->draw_count), true,
                                info);

   kk_set_unrolled_draw(cmd, data, u_decomposed_prim(data->prim),
                        out_draws.gpu);

   /* Intra-encoder barrier in case there's more pre-draw compute work after
    * this. */
   mtl_barrier_after_encoder_stages(cs_get_compute(cmd), MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   return true;
}

/* Metal has no adjacency topologies, so draws without a GS draw the lines or
 * triangles they rasterize instead. */
static bool
kk_unroll_adjacency(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   struct kk_ptr out_draws = kk_pool_alloc(
      cmd, data->draw_count * sizeof(VkDrawIndexedIndirectCommand), 4u);
   if (unlikely(!out_draws.gpu))
      return false;

   struct libkk_unroll_adjacency_args info = {
      .index_buffer = data->index_buffer.addr,
      .heap = kk_heap(cmd),
      .in_draw = data->indirect_command.addr,
      .out_draw = out_draws.gpu,
      .in_draw_stride_el = data->indirect_command.stride / sizeof(uint32_t),
      .index_buffer_size_el =
         data->indexed ? data->index_buffer.range / data->index_buffer_el_size_B
                       : 0u,
      .in_el_size_B = data->index_buffer_el_size_B,
      .flatshade_first = data->flatshade_first,
      .mode = data->prim,
   };

   libkk_unroll_adjacency_struct(cmd, kk_grid_1d(1024 * data->draw_count), true,
                                 info);

   kk_set_unrolled_draw(cmd, data, u_reduced_prim(data->prim), out_draws.gpu);

   /* Intra-encoder barrier in case there's more pre-draw compute work after
    * this. */
   mtl_barrier_after_encoder_stages(cs_get_compute(cmd), MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   return true;
}

static enum mtl_primitive_type
mesa_prim_to_mtl_primitive_type(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return MTL_PRIMITIVE_TYPE_POINT;
   case MESA_PRIM_LINES:
      return MTL_PRIMITIVE_TYPE_LINE;
   case MESA_PRIM_LINE_STRIP:
      return MTL_PRIMITIVE_TYPE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return MTL_PRIMITIVE_TYPE_TRIANGLE;
   case MESA_PRIM_TRIANGLE_STRIP:
      return MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP;
   default:
      UNREACHABLE("Unsupported primitive type");
   }
}

static uint32_t
build_per_draw_upload_mask(struct kk_cmd_buffer *cmd)
{
   uint32_t mask = 0;
   struct kk_shader *mesh = cmd->state.shaders[MESA_SHADER_MESH];
   struct kk_shader *task = cmd->state.shaders[MESA_SHADER_TASK];
   if (task && task->info.uses_per_draw_data)
      mask |= BITFIELD_BIT(MESA_SHADER_TASK);
   if (mesh && mesh->info.uses_per_draw_data)
      mask |= BITFIELD_BIT(MESA_SHADER_MESH);

   struct kk_shader *vertex = cmd->state.shaders[MESA_SHADER_VERTEX];
   if (vertex && vertex->info.uses_per_draw_data) {
      mask |= BITFIELD_BIT(MESA_SHADER_VERTEX);
   }

   /* Tessellation will always require per draw data to be submitted. */
   struct kk_shader *tese = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   if (tese) {
      mask |= BITFIELD_BIT(MESA_SHADER_TESS_EVAL);
   }

   /* So does a GS */
   if (kk_gs_info(cmd)) {
      mask |= BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   }

   struct kk_shader *fragment = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   if (fragment && fragment->info.uses_per_draw_data) {
      mask |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   }

   return mask;
}

static struct kk_addr_range
kk_sanitize_index_range(struct kk_cmd_buffer *cmd, struct kk_addr_range range)
{
   /* Metal does not support an index buffer address or size of 0. Cache a pool
    * allocation of the maximum index size, filled with 0, and use it to handle
    * these cases. Robustness will handle over-reads.
    *
    * Note that we only need to do this at draw dispatch as our other draw logic
    * for unrolling, tessellation, etc. will properly handle these cases. */
   if (range.addr == 0u || range.range == 0u) {
      struct kk_graphics_state *gfx = &cmd->state.gfx;

      if (!gfx->index.null_addr) {
         struct kk_ptr null_alloc =
            kk_pool_alloc(cmd, sizeof(uint32_t), sizeof(uint32_t));
         if (unlikely(!null_alloc.cpu || !null_alloc.gpu))
            return (struct kk_addr_range){0};
         *(uint32_t *)null_alloc.cpu = 0u;

         gfx->index.null_addr = null_alloc.gpu;
      }

      range.addr = gfx->index.null_addr;
      range.range = sizeof(uint32_t);
   }

   /* KK_WORKAROUND_12: macOS 26 requires addr + range to be 4 byte aligned due
    * to a known bug where Metal drops the last index if addr + range is not 4
    * byte aligned. The extra bytes will not be read. The issue is not present
    * in macOS 27.
    */
   struct kk_physical_device *pdev =
      kk_device_physical(kk_cmd_buffer_device(cmd));
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(12)))
      range.range = align64(range.addr + range.range, 4u) - range.addr;

   return range;
}

static void
kk_dispatch_draw(struct kk_cmd_buffer *cmd, struct kk_draw_data data)
{
   mtl_render_encoder *enc = cs_get_render(cmd);
   cmd->gpu_time.draws++;

   if (kk_grid_is_indirect(data.grid)) {
      if (data.index.el_size_B) {
         struct kk_addr_range index_range =
            kk_sanitize_index_range(cmd, data.index.gpu);
         mtl_draw_indexed_primitives_indirect(
            enc, data.primitive_type,
            index_size_in_bytes_to_mtl_index_type(data.index.el_size_B),
            index_range.addr, index_range.range, data.grid.addr);
      } else {
         mtl_draw_primitives_indirect(enc, data.primitive_type, data.grid.addr);
      }
   } else {
      if (data.index.el_size_B) {
         struct kk_addr_range index_range =
            kk_sanitize_index_range(cmd, data.index.gpu);
         mtl_draw_indexed_primitives(
            enc, data.primitive_type, data.grid.size.x,
            index_size_in_bytes_to_mtl_index_type(data.index.el_size_B),
            index_range.addr, index_range.range, data.grid.size.y,
            data.vertex_offset, data.grid.size.z);
      } else {
         /* Avoid Metal validation error. Empty draws from tessellation will
          * have values set to 0. */
         if (data.grid.size.x != 0 && data.grid.size.y != 0)
            mtl_draw_primitives(enc, data.primitive_type, data.vertex_offset,
                                data.grid.size.x, data.grid.size.y,
                                data.grid.size.z);
      }
   }
}

static bool
requires_unroll_index_promotion(const struct kk_draw_command *data)
{
   if (!data->indexed)
      return false;

   /* uint8_t indices must be promoted since they are not natively supported. */
   if (data->index_buffer_el_size_B == sizeof(uint8_t))
      return true;

   /* For primitive types that support primitive restart, if restart is disabled
    * and the index size is less than uint32_t, we need to make sure to perform
    * unrolling as it automatically promotes the type to uint32_t, preventing
    * valid indices from being treated as restarts. For uint32_t indices with
    * restart disabled, we realistically will never have enough vertices for the
    * restart index to be valid anyway. */
   switch (data->prim) {
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return (!data->restart &&
              data->index_buffer_el_size_B < sizeof(uint32_t));
   default:
      return false;
   }
}

static bool
requires_unroll_robustness(struct kk_cmd_buffer *cmd,
                           const struct kk_draw_command *data)
{
   /* No need for robustness if the draw does not use an index buffer */
   if (!data->indexed)
      return false;

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   /* KK_WORKAROUND_12, KK_WORKAROUND_13 */
   bool workaround_12 =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(12));
   bool workaround_13 =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(13));

   /* Do nothing if both workarounds are disabled */
   if (!workaround_12 && !workaround_13)
      return false;

   /* KK_WORKAROUND_12: Need to handle null descriptor case here as we can't
    * rely on hardware robustness */
   if (workaround_12 &&
       (data->index_buffer.addr == 0u || data->index_buffer.range == 0u))
      return true;

   /* No need to handle robustness if not enabled
    * TODO_KOSMICKRISP: Narrow pipeline robustness to vertex input only */
   if (!dev->vk.enabled_features.robustBufferAccess2 &&
       !dev->vk.enabled_features.pipelineRobustness)
      return false;

   /* Only need to handle case where index buffer is not aligned to 4 bytes.
    * KK_WORKAROUND_12: Need to handle all alignments. */
   if (!workaround_12 && (data->index_buffer.addr & 3u) == 0u &&
       (data->index_buffer.range & 3u) == 0u)
      return false;

   /* We can't tell if the draw over-reads up-front with indirect draws, so we
    * always have to handle it */
   if (data->indirect)
      return true;

   /* For direct draws, we can check now if any over-read the index buffer */
   for (uint32_t i = 0; i < data->draw_count; i++) {
      const VkDrawIndexedIndirectCommand *draw = &data->indexed_draws[i];
      if ((draw->firstIndex + draw->indexCount) * data->index_buffer_el_size_B >
          data->index_buffer.range)
         return true;
   }

   return false;
}

static bool
requires_unroll_restart(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_command *data)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (!data->restart || !data->indexed)
      return false;

   /* The adjacency rewrite reads restart-free input */
   if (mesa_prim_has_adjacency(data->prim))
      return true;

   switch (data->prim) {
   case MESA_PRIM_POINTS:
   case MESA_PRIM_LINES:
   case MESA_PRIM_TRIANGLES:
      /* Unroll list restart only if the user requests it, to avoid associated
       * cost otherwise. Some applications unintentionally leave the primitive
       * restart flag enabled while using list primitives without any restarts,
       * and in these cases we can avoid the cost of unroll, even though they
       * are technically against spec. */
      return dev->vk.enabled_features.primitiveTopologyListRestart;
   default:
      break;
   }

   /* For topologies that natively support restart, unroll if unusual primitive
    * restart index is set by user */
   uint32_t default_idx = BITFIELD_RANGE(0, data->index_buffer_el_size_B * 8);
   return data->restart_index != default_idx;
}

static bool
requires_unroll_flatshade(struct kk_cmd_buffer *cmd,
                          struct kk_draw_command *data)
{
   struct kk_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   /* If the last vertex is provoking and the fragment shader uses flat inputs,
    * we need to unroll to correct the vertex order */
   return !data->flatshade_first && fs && fs->info.fs.uses_flat_varyings;
}

enum kk_unroll_reason {
   KK_UNROLL_NONE,
   KK_UNROLL_FAN,
   KK_UNROLL_PROMOTE,
   KK_UNROLL_ROBUST,
   KK_UNROLL_RESTART,
   KK_UNROLL_FLAT,
};

static enum kk_unroll_reason
unroll_reason(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   /* No need to unroll for tessellation. Robustness is handled by tessellator,
    * restart is not supported for patch lists, and flat-shading does not have a
    * well-defined vertex used when tessellating. A GS reads any index size and
    * topology through poly's bounds-checked input assembly, and
    * kk_draw_without_restart unrolls restart before it runs. */
   bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   bool geom = kk_gs_info(cmd) != NULL;
   if (tess || geom)
      return KK_UNROLL_NONE;
   if (data->prim == MESA_PRIM_TRIANGLE_FAN)
      return KK_UNROLL_FAN;
   if (requires_unroll_index_promotion(data))
      return KK_UNROLL_PROMOTE;
   if (requires_unroll_robustness(cmd, data))
      return KK_UNROLL_ROBUST;
   if (requires_unroll_restart(cmd, data))
      return KK_UNROLL_RESTART;
   if (requires_unroll_flatshade(cmd, data))
      return KK_UNROLL_FLAT;
   return KK_UNROLL_NONE;
}

/* Whether kernels run before an indirect draw with the bound state and indices,
 * and take memory from the heap for it. */
bool
kk_indexed_draws_use_heap(struct kk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indirect = true,
      .indexed = true,
      .restart = dyn->ia.primitive_restart_enable,
      .restart_index = dyn->ia.primitive_restart_index,
      .flatshade_first =
         dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
      .draw_count = 1,
   };
   return cmd->state.shaders[MESA_SHADER_TESS_EVAL] || kk_gs_info(cmd) ||
          mesa_prim_has_adjacency(data.prim) ||
          unroll_reason(cmd, &data) != KK_UNROLL_NONE;
}

/* A prefix of the same index table works for every shorter draw of
 * these topologies. Validate the entire batch before changing any state. */
static unsigned
direct_triangle_vertices(const struct kk_draw_command *data,
                         enum kk_unroll_reason reason, unsigned limit)
{
   if (data->indexed || data->indirect)
      return 0;
   if (reason != KK_UNROLL_FAN &&
       !(reason == KK_UNROLL_FLAT && (data->prim == MESA_PRIM_TRIANGLES ||
                                     data->prim == MESA_PRIM_TRIANGLE_STRIP)))
      return 0;
   unsigned longest = 0;
   for (unsigned i = 0; i < data->draw_count; ++i) {
      const VkDrawIndirectCommand *d = &data->draws[i];
      if (d->vertexCount < 3 || d->vertexCount > limit ||
          d->firstVertex > INT32_MAX ||
          (data->restart && data->restart_index < d->vertexCount))
         return 0;
      longest = MAX2(longest, d->vertexCount);
   }
   return longest;
}

static unsigned
small_draw_slot(const struct kk_draw_command *data)
{
   if (data->prim == MESA_PRIM_TRIANGLE_FAN)
      return data->flatshade_first ? 0 : 1;
   return data->prim == MESA_PRIM_TRIANGLES ? 2 : 3;
}

static bool
small_draw_indices(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                   unsigned longest)
{
   const enum mesa_prim mode = data->prim;
   const bool first = data->flatshade_first;
   const unsigned slot = small_draw_slot(data);
   /* Grow lazily. Previously recorded draws retain their upload until reset. */
   unsigned capacity = MAX2(cmd->small_capacity[slot], 16u);
   while (capacity < longest)
      capacity *= 2;
   const unsigned max_prims = u_decomposed_prims_for_vertices(mode, capacity);
   /* Only local indices (0..255) go in the table. firstVertex remains
    * the separate signed base, and 0xffff can never be a restart. */
   const unsigned size = cmd->auto_draws ? sizeof(uint16_t) : sizeof(uint32_t);
   const unsigned bytes = 3 * max_prims * size;
   if (capacity > cmd->small_capacity[slot]) {
      /* kk_sanitize_index_range may round the end up for workaround 12. */
      struct kk_ptr ptr = kk_pool_alloc(cmd, align(bytes, 4), 16);
      if (unlikely(!ptr.cpu || !ptr.gpu)) {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      for (unsigned i = 0; i < max_prims; ++i) {
         for (unsigned v = 0; v < 3; ++v) {
            unsigned out = poly_output_vertex_id_for_topology(mode, first, true, v);
            unsigned index =
               poly_vertex_id_for_topology(mode, first, i, v, max_prims);
            if (cmd->auto_draws)
               ((uint16_t *)ptr.cpu)[3 * i + out] = index;
            else
               ((uint32_t *)ptr.cpu)[3 * i + out] = index;
         }
      }
      if (bytes & 2)
         ((uint16_t *)ptr.cpu)[3 * max_prims] = 0;
      cmd->small_capacity[slot] = capacity;
      cmd->small_indices[slot] = ptr.gpu;
      if (cmd->profile)
         cmd->profile->counts.table_bytes += bytes;
   }

   /* Keep the original VkDrawIndirectCommand stride and draw IDs. Convert
    * counts in build_draw_data instead of widening the command array. */
   data->prefix_indices = true;
   data->index_buffer = (struct kk_addr_range){
      .addr = cmd->small_indices[slot],
      .range = bytes,
   };
   data->index_buffer_el_size_B = size;
   return true;
}

/* Why a draw ended the render pass. That happens before its first compute work,
 * while data is still as the program gave it. */
static void
profile_draw_cut(struct kk_cmd_buffer *cmd, const struct kk_draw_command *data,
                 enum kk_unroll_reason reason, uint64_t cuts)
{
   const bool indexed = data->indexed;
   const bool direct = !indexed && !data->indirect;
   const bool multi = direct && data->draw_count > 1;
   const bool u8 = data->index_buffer_el_size_B == sizeof(uint8_t);
   const bool line = direct && (data->prim == MESA_PRIM_LINES ||
                                data->prim == MESA_PRIM_LINE_STRIP);
   const unsigned n =
      multi ? 0 : direct_triangle_vertices(data, reason, UINT32_MAX);
   const bool small = n && n <= 16;
   const bool strip4 = n == 4 && data->prim == MESA_PRIM_TRIANGLE_STRIP;
   struct kk_pass_counts *c = &cmd->profile->counts;
   switch (reason) {
   case KK_UNROLL_FAN:
      c->fan += cuts;
      if (direct)
         c->fan_direct += cuts;
      if (multi)
         c->fan_multi += cuts;
      else if (small)
         c->fan_small += cuts;
      else if (n > 256)
         c->fan_over += cuts;
      else if (n > 128)
         c->fan_256 += cuts;
      else if (n > 64)
         c->fan_128 += cuts;
      else if (n > 32)
         c->fan_64 += cuts;
      else if (n > 16)
         c->fan_32 += cuts;
      break;
   case KK_UNROLL_PROMOTE:
      c->promote += cuts;
      if (u8)
         c->promote_u8 += cuts;
      else
         c->promote_u16 += cuts;
      break;
   case KK_UNROLL_ROBUST:
      c->robust += cuts;
      if (data->index_buffer.addr == 0u || data->index_buffer.range == 0u)
         c->robust_null += cuts;
      else if (data->indirect)
         c->robust_indirect += cuts;
      else
         c->robust_over += cuts;
      break;
   case KK_UNROLL_RESTART: c->restart += cuts; break;
   case KK_UNROLL_FLAT:
      c->flat += cuts;
      if (multi)
         c->flat_multi += cuts;
      else if (small)
         c->flat_small += cuts;
      else if (indexed)
         c->flat_indexed += cuts;
      else if (line)
         c->flat_line += cuts;
      else if (n > 256)
         c->flat_over += cuts;
      else if (n > 128)
         c->flat_256 += cuts;
      else if (n > 64)
         c->flat_128 += cuts;
      else if (n > 32)
         c->flat_64 += cuts;
      else if (n > 16)
         c->flat_32 += cuts;
      if (strip4)
         c->flat_strip4 += cuts;
      break;
   case KK_UNROLL_NONE:
      if (cmd->state.shaders[MESA_SHADER_TESS_EVAL])
         c->tess += cuts;
      else if (kk_gs_info(cmd))
         c->gs_prerast += cuts;
      else
         c->adjacency += cuts;
      break;
   }
}

static bool
unroll_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
            enum kk_unroll_reason reason)
{
   const bool direct = !data->indexed && !data->indirect;
   if (!cmd->small_draw_limit || !direct ||
       (data->draw_count > 1 && !cmd->multi_draws))
      return kk_unroll_geometry(cmd, data);

   const unsigned longest =
      direct_triangle_vertices(data, reason, cmd->small_draw_limit);
   if (!longest)
      return kk_unroll_geometry(cmd, data);

   bool ok = small_draw_indices(cmd, data, longest);
   if (ok && cmd->profile)
      cmd->profile->counts.fast_draws += data->draw_count;
   return ok;
}

static uint64_t
upload_base_vertex(struct kk_cmd_buffer *cmd, const struct kk_draw_data *data)
{
   if (kk_grid_is_indirect(data->grid)) {
      uint64_t first_vertex_offset =
         data->index.el_size_B
            ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
            : offsetof(VkDrawIndirectCommand, firstVertex);
      return data->grid.addr + first_vertex_offset;
   } else {
      return kk_pool_upload(cmd, &data->vertex_offset,
                            sizeof(data->vertex_offset), 4u)
         .gpu;
   }
}

static uint64_t
upload_base_instance(struct kk_cmd_buffer *cmd, const struct kk_draw_data *data)
{
   if (kk_grid_is_indirect(data->grid)) {
      uint64_t base_instance_offset =
         data->index.el_size_B
            ? offsetof(VkDrawIndexedIndirectCommand, firstInstance)
            : offsetof(VkDrawIndirectCommand, firstInstance);
      return data->grid.addr + base_instance_offset;
   } else {
      return kk_pool_upload(cmd, &data->grid.size.z, sizeof(data->grid.size.z),
                            4u)
         .gpu;
   }
}

/* Prepares emulation data for stages like tessellation. It also upload system
 * values not present in Metal such as drawID. gs_restart is set when a GS draw
 * unrolls primitive restart. */
static uint64_t
kk_upload_per_draw_data(struct kk_cmd_buffer *cmd, uint32_t upload_mask,
                        uint32_t draw_id, const struct kk_draw_data *draw,
                        bool gs_restart)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   gfx->per_draw_data.draw_id = draw_id;
   /* Read by a GS, and by a mesh shader where the mode is dynamic */
   gfx->per_draw_data.provoking_last =
      dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;

   /* Prepare emulation data for tessellation and GS. */
   bool tess = upload_mask & BITFIELD_BIT(MESA_SHADER_TESS_EVAL);
   bool geom = upload_mask & BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   if (tess || geom) {
      gfx->per_draw_data.index_size = draw->index.el_size_B;
      gfx->per_draw_data.base_vertex_addr = upload_base_vertex(cmd, draw);
      gfx->per_draw_data.base_instance_addr = upload_base_instance(cmd, draw);
      gfx->per_draw_data.vertex_params = kk_upload_vertex_params(cmd, draw);
   }

   if (tess) {
      struct kk_ptr tess_args =
         kk_pool_alloc(cmd, sizeof(struct poly_tess_params), 4);
      gfx->per_draw_data.tess_params = tess_args.gpu;
      if (tess_args.cpu) {
         kk_upload_tess_params(cmd, tess_args.cpu, draw);
      }
   }

   if (geom) {
      gfx->per_draw_data.geometry_params =
         kk_upload_geometry_params(cmd, draw, gs_restart);

      gfx->per_draw_data.rasterization_stream = dyn->rs.rasterization_stream;
      gfx->per_draw_data.stat_sink = gfx->xfb.sink;
   }

   struct kk_ptr shader_data_gpu =
      kk_pool_upload(cmd, &gfx->per_draw_data, sizeof(gfx->per_draw_data), 8u);
   if (unlikely(!shader_data_gpu.gpu))
      return 0;

   mtl_set_address(cmd->argument_table, shader_data_gpu.gpu, 2u);
   return shader_data_gpu.gpu;
}

static void
kk_dispatch_compute(mtl_compute_encoder *enc, struct kk_grid grid,
                    struct mtl_size local_size)
{
   if (grid.mode == KK_GRID_DIRECT)
      mtl_dispatch_threads(enc, grid.size, local_size);
   else if (grid.mode == KK_GRID_INDIRECT_LOCAL)
      mtl_dispatch_threads_with_indirect_buffer(enc, grid.addr);
   else
      mtl_dispatch_threadgroups_with_indirect_buffer(enc, grid.addr,
                                                     local_size);
}

static struct kk_draw_data
kk_launch_tess(struct kk_cmd_buffer *cmd, struct kk_draw_data draw)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_grid grid_vs, grid_tcs, grid_tess;

   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   struct kk_shader *tcs = cmd->state.shaders[MESA_SHADER_TESS_CTRL];

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t input_patch_size = dyn->ts.patch_control_points;
   uint64_t state = gfx->per_draw_data.tess_params;
   struct kk_tess_info info = gfx->tess.info;

   mtl_compute_encoder *enc = cs_get_compute(cmd);

   /* Setup grids */
   if (kk_grid_is_indirect(draw.grid)) {
      struct libkk_tess_setup_indirect_args args = {
         .p = state,
         .grids = gfx->tess.indirect_ptr.gpu,
         .indirect = draw.grid.addr,
         .vp = gfx->per_draw_data.vertex_params,
         .vertex_outputs = vs->info.outputs_written,
         .tcs_statistic = 0,
      };

      if (draw.index.el_size_B) {
         args.in_index_buffer = draw.index.gpu.addr;
         args.in_index_size_B = draw.index.el_size_B;
         args.in_index_buffer_range_el =
            draw.index.gpu.range / args.in_index_size_B;
      }

      libkk_tess_setup_indirect_struct(cmd, kk_grid_1d(1), true, args);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      uint32_t grid_stride = sizeof(uint32_t) * 3;
      grid_vs = kk_grid_indirect(gfx->tess.indirect_ptr.gpu + 0u * grid_stride);
      grid_tcs =
         kk_grid_indirect(gfx->tess.indirect_ptr.gpu + 1u * grid_stride);
      grid_tess =
         kk_grid_indirect(gfx->tess.indirect_ptr.gpu + 2u * grid_stride);
   } else {
      uint32_t patches = draw.grid.size.x / input_patch_size;
      grid_vs = grid_tcs = kk_grid_2d(draw.grid.size.x, draw.grid.size.y);

      grid_tcs.size.x = patches * tcs->info.tess.tcs_output_patch_size;
      grid_tess = kk_grid_1d(patches * draw.grid.size.y);
   }

   /* First launch the VS and TCS */
#if KK_PVG_TRACKING
   kk_pvg_flush_descriptor_uses(&gfx->descriptors, enc, 0u,
                                kk_gfx_pre_frag_used_tex_sets_mask(cmd));
#endif
   {
      mtl_compute_pipeline_state *pipeline = vs->pipeline.gfx.pre_render[0];
      struct mtl_size local_size = {KK_POLY_WG_SIZE, 1, 1};
      mtl_compute_set_pipeline_state(enc, pipeline);
      kk_dispatch_compute(enc, grid_vs, local_size);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }
   {
      mtl_compute_pipeline_state *pipeline = vs->pipeline.gfx.pre_render[1];
      struct mtl_size local_size = {tcs->info.tess.tcs_output_patch_size, 1, 1};
      /* Avoid Metal validation error by trying to launch empty compute. Return
       * empty data. We set restart to true to avoid unroll. */
      if (grid_tcs.mode == KK_GRID_DIRECT && grid_tcs.size.x == 0u)
         return (struct kk_draw_data){.grid = kk_grid_1d(0u)};

      mtl_compute_set_pipeline_state(enc, pipeline);
      kk_dispatch_compute(enc, grid_tcs, local_size);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   /* First generate counts, then prefix sum them, and then tessellate. */
   libkk_tessellate(cmd, grid_tess, true, info.mode, POLY_TESS_MODE_COUNT,
                    state);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   libkk_prefix_sum_tess(cmd, kk_grid_1d(1024u), true, state);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   libkk_tessellate(cmd, grid_tess, true, info.mode, POLY_TESS_MODE_WITH_COUNTS,
                    state);

   draw.grid = kk_grid_indirect(gfx->tess.out_draws_addr);

   draw.index.gpu = kk_heap_indices(cmd);
   draw.index.el_size_B = 4u;
   draw.primitive_type = mesa_prim_to_mtl_primitive_type(gfx->tess.prim);
   return draw;
}

/* A GS assembles its input in software, which cannot follow restarts, so the
 * draw is unrolled to lists first. */
static struct kk_draw_data
kk_draw_without_restart(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_command *data,
                        struct kk_draw_data draw)
{
   assert(kk_grid_is_indirect(draw.grid));

   struct kk_ptr out_draw =
      kk_pool_alloc(cmd, sizeof(VkDrawIndexedIndirectCommand), 4u);

   struct libkk_unroll_restart_args args = {
      .index_buffer = draw.index.gpu.addr,
      .heap = kk_heap(cmd),
      .in_draw = draw.grid.addr,
      .out_draw = out_draw.gpu,
      .restart_index = data->restart_index,
      .index_buffer_size_el = draw.index.gpu.range / draw.index.el_size_B,
      .index_size_B = draw.index.el_size_B,
      .flatshade_first = data->flatshade_first,
      .mode = data->prim,
   };
   libkk_unroll_restart_struct(cmd, kk_grid_1d(1024u), true, args);

   draw.grid = kk_grid_indirect(out_draw.gpu);
   draw.index.gpu = kk_heap_indices(cmd);
   return draw;
}

/* Runs the stage feeding the GS and the GS compute pass, returning the draw
 * that rasterizes its output. */
static struct kk_draw_data
kk_launch_gs_prerast(struct kk_cmd_buffer *cmd,
                     const struct kk_draw_command *data,
                     struct kk_draw_data draw, bool restart)
{
   struct kk_physical_device *pdev =
      kk_device_physical(kk_cmd_buffer_device(cmd));
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   struct kk_shader *tes = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   const struct poly_gs_info *gs = kk_gs_info(cmd);
   uint64_t vertex_params = gfx->per_draw_data.vertex_params;
   uint64_t geometry_params = gfx->per_draw_data.geometry_params;
   enum poly_gs_shape shape = gs->shape;
   struct kk_grid grid_vs, grid_gs, grid_capture;

   /* The passes of transform feedback: the counts and where the primitives
    * go whenever something reads them, the capture between
    * vkCmdBeginTransformFeedbackEXT and its end. */
   bool capture = gs->xfb && gfx->xfb.active;
   bool xfb_counts = capture;
   for (uint32_t i = 0u; gs->xfb && i < KK_MAX_XFB_BUFFERS; ++i)
      xfb_counts |= gfx->xfb.query[i] != 0u;

   enum mesa_prim mode = kk_gs_in_prim(cmd);

   mtl_compute_encoder *enc = cs_get_compute(cmd);

   if (restart) {
      draw = kk_draw_without_restart(cmd, data, draw);
      mode = u_decomposed_prim(mode);

      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   if (kk_grid_is_indirect(draw.grid)) {
      struct libkk_gs_setup_indirect_args args = {
         .index_buffer = draw.index.gpu.addr,
         .draw = draw.grid.addr,
         .vp = vertex_params,
         .p = geometry_params,
         .heap = kk_heap(cmd),
         .vs_outputs = (tes ? tes : vs)->info.outputs_written,
         .prim = mode,
         .max_indices = gs->max_indices,
         .shape = shape,
      };

      if (draw.index.el_size_B) {
         args.index_size_B = draw.index.el_size_B;
         args.index_buffer_range_el =
            draw.index.gpu.range / draw.index.el_size_B;
      }

      libkk_gs_setup_indirect_struct(cmd, kk_grid_1d(1u), true, args);

      grid_vs = kk_grid_indirect_local(
         vertex_params + offsetof(struct poly_vertex_params, grid));
      grid_gs = kk_grid_indirect_local(
         geometry_params + offsetof(struct poly_geometry_params, grid));

      if (xfb_counts) {
         /* What that kernel leaves out: the buffer of the counts, and the
          * grid of the capture, which is the rasterization draw it wrote */
         struct kk_ptr grid = kk_pool_alloc(cmd, 6u * sizeof(uint32_t), 4u);
         struct kk_xfb_setup_args setup = {
            .params[0] = geometry_params,
            .heap[0] = args.heap,
            .grid[0] = grid.gpu,
            .alloc_counts[0] = gs->prefix_sum,
         };
         kk_dispatch_xfb_kernel(cmd, KK_XFB_KERNEL_SETUP, 1u, &setup,
                                sizeof(setup));
         grid_capture = kk_grid_indirect_local(grid.gpu);
      }
   } else {
      grid_vs = grid_gs = kk_grid_2d(draw.grid.size.x, draw.grid.size.y);
      grid_gs.size.x = u_decomposed_prims_for_vertices(mode, draw.grid.size.x);

      /* Avoid Metal validation errors from empty dispatches and draws */
      if (grid_gs.size.x == 0u)
         return (struct kk_draw_data){.grid = kk_grid_1d(0u)};

      grid_capture = kk_grid_2d(gfx->gs.index_count, gfx->gs.instance_count);
      if (gfx->gs.index_count == 0u || gfx->gs.instance_count == 0u)
         capture = false;
   }

   /* The stage feeding the GS and its compute pass are the last two pre-render
    * pipelines */
   uint32_t pre_render_count = vs->pipeline.gfx.pre_render_count;
   struct mtl_size local_size = {KK_POLY_WG_SIZE, 1, 1};

#if KK_PVG_TRACKING
   kk_pvg_flush_descriptor_uses(&gfx->descriptors, enc, 0u,
                                kk_gfx_pre_frag_used_tex_sets_mask(cmd));
#endif

   /* KK_WORKAROUND_19 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19)))
      mtl_set_threadgroup_memory_length(enc, 16u, 0u);

   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   mtl_compute_set_pipeline_state(
      enc, vs->pipeline.gfx.pre_render[pre_render_count - 2u]);
   kk_dispatch_compute(enc, grid_vs, local_size);

   if (xfb_counts) {
      /* What each input primitive emits, where that is not known from the
       * shader alone, summed over the primitives before it for the capture
       * to know where its own go */
      if (gs->count_words) {
         mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         mtl_compute_set_pipeline_state(
            enc, vs->pipeline.gfx.xfb[KK_XFB_PASS_COUNT]);
         kk_dispatch_compute(enc, grid_gs, local_size);
      }

      if (gs->prefix_sum) {
         struct kk_xfb_sum_args sum = {
            .params[0] = geometry_params,
            .words[0] = gs->count_words,
         };
         kk_dispatch_xfb_kernel(cmd, KK_XFB_KERNEL_PREFIX_SUM, 1u, &sum,
                                sizeof(sum));
      }

      /* How many primitives fit, where the buffers go on, the counters */
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      mtl_compute_set_pipeline_state(enc,
                                     vs->pipeline.gfx.xfb[KK_XFB_PASS_PRE_GS]);
      mtl_dispatch_threads(enc, (struct mtl_size){1u, 1u, 1u},
                           (struct mtl_size){1u, 1u, 1u});
   }

   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   mtl_compute_set_pipeline_state(
      enc, vs->pipeline.gfx.pre_render[pre_render_count - 1u]);
   kk_dispatch_compute(enc, grid_gs, local_size);

   if (capture) {
      /* After the GS's own pass, which writes the indices it reads */
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      mtl_compute_set_pipeline_state(
         enc, vs->pipeline.gfx.xfb[KK_XFB_PASS_CAPTURE]);
      kk_dispatch_compute(enc, grid_capture, local_size);
   }

   struct kk_draw_data rast = {
      .primitive_type = mesa_prim_to_mtl_primitive_type(gs->mode),
   };

   if (poly_gs_indexed(shape)) {
      rast.index.gpu = gfx->gs.index;
      rast.index.el_size_B = shape == POLY_GS_SHAPE_DYNAMIC_INDEXED
                                ? sizeof(uint32_t)
                                : sizeof(uint16_t);
   }

   if (kk_grid_is_indirect(draw.grid)) {
      rast.grid = kk_grid_indirect(geometry_params +
                                   offsetof(struct poly_geometry_params, draw));
   } else {
      rast.grid = kk_grid_3d(gfx->gs.index_count, gfx->gs.instance_count, 0u);
   }

   return rast;
}

/* Get modifiable per draw data. */
static struct kk_draw_data
build_draw_data(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                uint32_t draw_id)
{
   /* Emulated stages rasterize a primitive of their own */
   bool emulated =
      cmd->state.shaders[MESA_SHADER_TESS_EVAL] || kk_gs_info(cmd) != NULL;
   enum mesa_prim prim = data->prefix_indices ? MESA_PRIM_TRIANGLES : data->prim;
   struct kk_draw_data draw = {
      .index.gpu = data->index_buffer,
      .index.el_size_B = data->index_buffer_el_size_B,
      .primitive_type = emulated ? 0u : mesa_prim_to_mtl_primitive_type(prim),
   };

   if (data->indirect) {
      uint64_t addr =
         data->indirect_command.addr + draw_id * data->indirect_command.stride;
      draw.grid = kk_grid_indirect(addr);
   } else if (data->indexed) {
      VkDrawIndexedIndirectCommand draw_cmd = data->indexed_draws[draw_id];
      draw.grid = kk_grid_3d(draw_cmd.indexCount, draw_cmd.instanceCount,
                             draw_cmd.firstInstance);
      draw.vertex_offset = draw_cmd.vertexOffset;

      uint64_t index_offset =
         draw_cmd.firstIndex * data->index_buffer_el_size_B;
      draw.index.gpu.addr += index_offset;
      draw.index.gpu.range = index_offset < draw.index.gpu.range
                                ? draw.index.gpu.range - index_offset
                                : 0u;
   } else {
      VkDrawIndirectCommand draw_cmd = data->draws[draw_id];
      unsigned count = draw_cmd.vertexCount;
      if (data->prefix_indices)
         count = 3 * u_decomposed_prims_for_vertices(data->prim, count);
      draw.grid = kk_grid_3d(count, draw_cmd.instanceCount, draw_cmd.firstInstance);
      draw.vertex_offset = draw_cmd.firstVertex;
   }

   return draw;
}

/* One input record per draw. Tessellation replaces the clipper input
 * with its generated indirect draw. An application GS counts its own
 * outputs, including partial strips and EndPrimitive. */
static void
kk_count_draw(struct kk_cmd_buffer *cmd, const struct kk_draw_command *data,
              uint64_t tess_output)
{
   const struct kk_graphics_state *gfx = &cmd->state.gfx;
   const uint64_t *stats = gfx->descriptors.root.statistics;
   if (cmd->in_meta || !data->draw_count)
      return;
   bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL] != NULL;
   bool clip = !cmd->state.shaders[MESA_SHADER_GEOMETRY] && (!tess || tess_output);
   struct kk_stat_args a = {
      .vertices = tess_output ? 0 : stats[KK_STAT(INPUT_ASSEMBLY_VERTICES)],
      .primitives = tess_output ? 0 : stats[KK_STAT(INPUT_ASSEMBLY_PRIMITIVES)],
      .patches = tess && !tess_output ? stats[KK_STAT(TESSELLATION_CONTROL_SHADER_PATCHES)] : 0,
      .clip_in = clip ? stats[KK_STAT(CLIPPING_INVOCATIONS)] : 0,
      .clip_out = clip ? stats[KK_STAT(CLIPPING_PRIMITIVES)] : 0,
      .step = 1,
   };
   if (!(a.vertices || a.primitives || a.patches || a.clip_in || a.clip_out))
      return;

   switch (tess_output ? gfx->tess.prim : data->prim) {
   case MESA_PRIM_POINTS: break;
   case MESA_PRIM_LINES: a.step = 2; break;
   case MESA_PRIM_LINE_STRIP: a.prefix = 1; break;
   case MESA_PRIM_TRIANGLES: a.step = 3; break;
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN: a.prefix = 2; break;
   case MESA_PRIM_LINES_ADJACENCY: a.step = 4; break;
   case MESA_PRIM_LINE_STRIP_ADJACENCY: a.prefix = 3; break;
   case MESA_PRIM_TRIANGLES_ADJACENCY: a.step = 6; break;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      a.prefix = 4;
      a.step = 2;
      break;
   case MESA_PRIM_PATCHES:
      a.step = cmd->vk.dynamic_graphics_state.ts.patch_control_points;
      break;
   default: UNREACHABLE("unexpected Vulkan primitive topology");
   }
   if (tess_output) {
      a.draws = tess_output;
   } else if (data->indirect) {
      a.draws = data->indirect_command.addr;
      a.stride = data->indirect_command.stride;
   } else {
      a.stride = data->indexed ? sizeof(VkDrawIndexedIndirectCommand) :
                                 sizeof(VkDrawIndirectCommand);
      a.draws = kk_pool_upload(cmd, data->draws, a.stride * data->draw_count, 4).gpu;
      if (!a.draws)
         return;
   }
   if (!tess_output && data->indexed && data->restart) {
      a.index_bytes = data->index_buffer_el_size_B;
      a.indices = data->index_buffer.addr;
      a.index_count = data->index_buffer.range / a.index_bytes;
      a.restart = data->restart_index;
   }
   kk_dispatch_xfb_kernel(cmd, KK_KERNEL_STATISTICS, tess_output ? 1 : data->draw_count,
                          &a, sizeof(a));
}

#if KK_REMOTE
static bool
kk_has_active_stats(struct kk_cmd_buffer *cmd)
{
   const uint64_t *stats = cmd->state.gfx.descriptors.root.statistics;
   return !cmd->in_meta &&
          (stats[KK_STAT(INPUT_ASSEMBLY_VERTICES)] ||
           stats[KK_STAT(INPUT_ASSEMBLY_PRIMITIVES)] ||
           stats[KK_STAT(TESSELLATION_CONTROL_SHADER_PATCHES)] ||
           stats[KK_STAT(CLIPPING_INVOCATIONS)] ||
           stats[KK_STAT(CLIPPING_PRIMITIVES)]);
}

static bool
kk_try_kosm_multi_indirect(struct kk_cmd_buffer *cmd,
                           struct kk_draw_command *data)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   if (!kosm_device_supports_multi_draw(dev->mtl_handle))
      return false;
   if (!data->indirect || data->draw_count < 32u ||
       data->indirect_command.stride > 4096u ||
       (data->indirect_command.stride & 3u) ||
       data->indirect_command.stride < (data->indexed ? 20u : 16u))
      return false;
   if (cmd->state.cond_render.enabled || data->upload_mask ||
       kk_has_active_stats(cmd))
      return false;
   if (data->predicate_count > 1u ||
       (data->predicate_count == 1u &&
        data->predicate_op[0] != KK_PREDICATE_GT_DRAW_ID))
      return false;
   if (cmd->state.shaders[MESA_SHADER_TESS_EVAL] || kk_gs_info(cmd) ||
       mesa_prim_has_adjacency(data->prim) ||
       unroll_reason(cmd, data) != KK_UNROLL_NONE)
      return false;
   if (data->indexed && data->index_buffer_el_size_B != 2u &&
       data->index_buffer_el_size_B != 4u)
      return false;

   enum mtl_primitive_type prim = mesa_prim_to_mtl_primitive_type(data->prim);
   if (prim > MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP)
      return false;

   struct kk_addr_range index_range = {0};
   enum mtl_index_type idx_type = MTL_INDEX_TYPE_UINT16;
   if (data->indexed) {
      index_range = kk_sanitize_index_range(cmd, data->index_buffer);
      idx_type =
         index_size_in_bytes_to_mtl_index_type(data->index_buffer_el_size_B);
   }

   mtl_render_encoder *enc = cs_get_render(cmd);
   if (!enc)
      return false;
   const uint64_t count_addr =
      data->predicate_count == 1u ? data->predicate_addr[0] : 0u;
   if (!kosm_multi_draw_indirect(enc, prim, data->indexed, idx_type,
                                 index_range.addr, index_range.range,
                                 data->indirect_command.addr, count_addr,
                                 data->indirect_command.stride,
                                 data->draw_count)) {
      if (!kosm_multi_draw_needs_split(enc, data->draw_count))
         return false;
      if (cmd->profile)
         cmd->profile->counts.long_multi++;
      cs_suspend_render(cmd);
      kk_flush_gfx_state(cmd);
      enc = cs_get_render(cmd);
      if (!enc ||
          !kosm_multi_draw_indirect(enc, prim, data->indexed, idx_type,
                                    index_range.addr, index_range.range,
                                    data->indirect_command.addr, count_addr,
                                    data->indirect_command.stride,
                                    data->draw_count))
         return false;
   }

   if (cmd->state.shaders[MESA_SHADER_FRAGMENT])
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_FRAGMENT);
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_VERTEX);
   return true;
}
#endif

#if KK_REMOTE
/* What one draw needs at most: 6 dispatches for tessellation and 4 for a GS. And
 * once for all of a call: the indices, adjacency, the start of the heap. */
#define KK_PREP_DRAW 10u
#define KK_PREP_CALL 4u

/* What a patch takes from the heap at most: the points and indices of a quad at
 * a level of 64 (maxTessellationGenerationLevel), and what aligning them costs. */
#define KK_PREP_PATCH_B                                                        \
   (65u * 65u * sizeof(struct poly_tess_point) + 64u * 64u * 6u * 4u + 64u)

/* What these draws take from the heap at most, or KK_HEAP_UNKNOWN when only the
 * GPU knows. */
static uint64_t
heap_need(const struct kk_cmd_buffer *cmd, const struct kk_draw_command *data,
          bool unroll)
{
   const bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   const bool geom = kk_gs_info(cmd) != NULL;
   const bool adjacency = mesa_prim_has_adjacency(data->prim) && !geom && !tess;
   const bool restart = geom && !tess && data->restart && data->indexed;
   /* Alone, a GS has its memory from the pool. */
   if (geom && !tess && !restart && !unroll && !data->indirect)
      return 0;
   if (data->indirect || geom)
      return KK_HEAP_UNKNOWN;
   uint64_t need = 0;
   for (uint32_t i = 0; i < data->draw_count; i++) {
      const uint64_t vertices = data->indexed ? data->indexed_draws[i].indexCount
                                              : data->draws[i].vertexCount;
      const uint64_t instances = data->indexed
                                    ? data->indexed_draws[i].instanceCount
                                    : data->draws[i].instanceCount;
      if (tess) {
         const uint32_t size =
            cmd->vk.dynamic_graphics_state.ts.patch_control_points;
         need += vertices / MAX2(size, 1u) * instances * KK_PREP_PATCH_B + 32u;
      }
      /* No topology makes more than a triangle of a vertex. */
      need += (unroll + adjacency) * (vertices * 3u * sizeof(uint32_t) + 32u);
   }
   return need;
}

/* Whether the compute work of these draws goes before the open render encoder,
 * which then is not ended for it. It may when nothing in the encoder so far can
 * matter for it: without a barrier the program cannot count on that
 * (kk_close_prep). `counted`: a predicate of theirs went there already. */
static bool
prep_begin(struct kk_cmd_buffer *cmd, const struct kk_draw_command *data,
           bool unroll, bool counted)
{
   cmd->heap_need = heap_need(cmd, data, unroll);
   if (!cmd->pass_prep || !cmd->metal.render)
      return false;

   const struct kk_physical_device *pdev =
      kk_device_physical(kk_cmd_buffer_device(cmd));
   const struct kk_graphics_state *gfx = &cmd->state.gfx;
   const struct poly_gs_info *gs = kk_gs_info(cmd);
   bool writes = false, counts = cmd->state.cond_render.enabled || (gs && gs->xfb);
   for (enum mesa_shader_stage s = MESA_SHADER_VERTEX; s <= MESA_SHADER_GEOMETRY; s++)
      writes |= cmd->state.shaders[s] && cmd->state.shaders[s]->info.writes_memory;
   for (uint32_t i = 0; i < ARRAY_SIZE(gfx->xfb.query); i++)
      counts |= gfx->xfb.query[i] != 0u;
   for (uint32_t i = 0; i < KK_STAT_COUNT; i++)
      counts |= gfx->descriptors.root.statistics[i] != 0u;

   uint64_t *kept = NULL;
   struct kk_pass_counts *c = cmd->profile ? &cmd->profile->counts : NULL;
   if (gfx->render.prep_closed) {
      kept = c ? &c->kept_barrier : NULL;
   } else if (counts) {
      kept = c ? &c->kept_query : NULL;
   } else if (writes) {
      /* The order of such writes is nobody's to count on, either, but programs
       * do. */
      kept = c ? &c->kept_writes : NULL;
   } else if (cmd->heap_need && cmd->heap_live &&
              cmd->heap_need > cmd->heap_left) {
      /* Behind a cut a draw has the heap for itself. */
      kept = c ? &c->kept_heap : NULL;
   } else {
      const uint64_t most = (uint64_t)data->draw_count * KK_PREP_DRAW + KK_PREP_CALL;
      /* KK_WORKAROUND_19 sets memory at the encoder. */
      if (!cmd->in_meta && !cmd->merge.enabled && !cmd->keeps_heap &&
          (pdev->settings.disabled_workarounds & BITFIELD64_BIT(19)))
         cmd->prep =
            kosm_prep_begin(cmd->metal.render, cmd->argument_table,
                            MIN2(most, UINT32_MAX), counted);
      kept = c ? cmd->prep ? &c->prep_draws : &c->kept_other : NULL;
      if (cmd->prep && cmd->heap_need) {
         if (!cmd->heap_live) {
            /* kk_heap empties it. */
            util_call_once_data(&kk_cmd_buffer_device(cmd)->heap_init_once,
                                kk_init_heap, cmd);
            const struct kk_device *dev = kk_cmd_buffer_device(cmd);
            cmd->heap_left = dev->heap ? heap_room(dev) : 0u;
         }
         cmd->heap_left -= MIN2(cmd->heap_need, cmd->heap_left);
      }
   }
   if (kept)
      *kept += data->draw_count;
   return cmd->prep != NULL;
}
#endif

static void
kk_draw_with_ids(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                 const uint32_t *draw_ids)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   kk_flush_gfx_state(cmd);
   if (unlikely(cmd->state.gfx.no_pipeline))
      return;

   data->restart = dyn->ia.primitive_restart_enable;
   data->restart_index = dyn->ia.primitive_restart_index;
   data->flatshade_first =
      dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;

#if KK_REMOTE
   if (kk_try_kosm_multi_indirect(cmd, data))
      return;
#endif

   /* Convert to indirect and process predicates. Skip draw if we fail. */
   bool draw_was_predicated = data->predicate_count > 0;
   uint64_t cuts = cmd->profile ? cmd->profile->counts.split_compute : 0;
   if (data->predicate_count > 0 && !kk_predicate_draws(cmd, data))
      return;
   if (cmd->profile)
      cmd->profile->counts.predicate +=
         cmd->profile->counts.split_compute - cuts;
   /* Any predicate that ran here ended the render encoder. One still open
    * means Kosmodrom ran them all before the pass, in a block that makes
    * their output visible to it: no barrier and no cut for them below. */
   const bool counted = draw_was_predicated && cmd->metal.render;
   if (counted)
      draw_was_predicated = false;

   kk_count_draw(cmd, data, 0);

   bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   bool geom = kk_gs_info(cmd) != NULL;
   bool fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   enum kk_unroll_reason reason = unroll_reason(cmd, data);
   bool draw_requires_unroll = reason != KK_UNROLL_NONE;
   bool needs_compute = draw_requires_unroll ||
                        mesa_prim_has_adjacency(data->prim) || tess || geom;
#if KK_REMOTE
   if (needs_compute && prep_begin(cmd, data, draw_requires_unroll, counted))
      needs_compute = false; /* not between the draws of the pass */
#endif
   if (needs_compute) {
      /* Do a barrier here because the vertex shader is now executed as a
       * compute shader or relies on work that comes from a compute shader.
       * We want to avoid emitting MTL_STAGE_DISPATCH for regular
       * VK_PIPELINE_STAGE_VERTEX_SHADER and
       * VK_PIPELINE_STAGE_VERTEX_ATTRIBUTE_BIT barriers. Make sure any changes
       * to the vertex/index buffers are visible to compute shaders. We can use
       * the emulated dependency chains here. */

      /* Make sure we have interrupted the render pass. */
      cuts = cmd->profile ? cmd->profile->counts.split_compute : 0;
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);
      if (cmd->profile)
         profile_draw_cut(cmd, data, reason,
                          cmd->profile->counts.split_compute - cuts);

      enum mtl_stages stages =
         MTL_STAGE_VERTEX |
         cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_VERTEX)];
      mtl_barrier_after_queue_stages(enc, stages, MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
      if (stages & used_stages) {
         /* Compute or copy was in the chained stages, and we had compute/copy
          * work in the encoder. */
         mtl_barrier_after_encoder_stages(enc, stages & used_stages,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
   }

   /* Unroll geometry. Skip draw if we fail. */
   if (draw_requires_unroll && !unroll_draw(cmd, data, reason))
      return;

   /* A GS reads primitives with adjacency itself. The one made to capture
    * transform feedback does not, like a draw with none: the pipeline may
    * draw with and without adjacency, by dynamic state. */
   bool adjacency = (!geom || kk_gs_is_passthrough(cmd)) && !tess &&
                    mesa_prim_has_adjacency(data->prim);
   if (adjacency && geom && requires_unroll_restart(cmd, data) &&
       !unroll_draw(cmd, data, KK_UNROLL_RESTART))
      return;

   if (adjacency && !kk_unroll_adjacency(cmd, data))
      return;

   if (draw_requires_unroll || mesa_prim_has_adjacency(data->prim) ||
       draw_was_predicated) {
      /* Make the unrolled geometry or the indirect command visible to the
       * vertex stage. Do this even when TESS/GS is active because that might
       * execute as a Metal VS. */
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);
      mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                               MTL_STAGE_VERTEX | MTL_STAGE_DISPATCH,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      /* There might be more compute work because of tess or geometry shaders. */
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   /* Patch lists do not restart, so only a GS fed by the input assembly needs
    * its restarts unrolled. The unroll kernel reads an indirect draw. */
   bool gs_restart = geom && !tess && data->restart && data->indexed;
   if (gs_restart && !kk_convert_to_indirect_draw(cmd, data))
      return;

   if (fs)
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_FRAGMENT);

   /* Only clear VERTEX chain stages after unroll and emulated stage barrier.
    * So we can use the chained stages there. */
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_VERTEX);

#if KK_REMOTE
   const uint32_t layer = cmd->prep ? kosm_prep_layer(cmd->prep) : 0u;
#endif
   for (uint32_t i = 0; i < data->draw_count; i++) {
      struct kk_draw_data draw_data = build_draw_data(cmd, data, i);

#if KK_REMOTE
      if (cmd->prep)
         kosm_prep_next_draw(cmd->prep, layer);
#endif
      if (data->upload_mask)
         kk_upload_per_draw_data(cmd, data->upload_mask,
                                 draw_ids ? draw_ids[i] : i, &draw_data,
                                 gs_restart);

      if (tess) {
         struct kk_pass_profile *p = cmd->profile;
         uint64_t before = p ? p->counts.split_compute : 0;
         draw_data = kk_launch_tess(cmd, draw_data);
         if (p)
            p->counts.tess += p->counts.split_compute - before;
         if (kk_grid_is_indirect(draw_data.grid))
            kk_count_draw(cmd, data, draw_data.grid.addr);
      }
      /* The GS reads what the tessellator wrote. */
      if (tess && geom)
         mtl_barrier_after_encoder_stages(cs_get_compute(cmd),
                                          MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      if (geom) {
         struct kk_pass_profile *p = cmd->profile;
         uint64_t before = p ? p->counts.split_compute : 0;
         draw_data = kk_launch_gs_prerast(cmd, data, draw_data, gs_restart);
         if (p)
            p->counts.gs_prerast += p->counts.split_compute - before;
      }

      if (tess || geom) {
         mtl_compute_encoder *enc = cs_get_compute(cmd);
         mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                                  kk_enabled_stages(dev),
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      /* TODO_KOSMICKRISP Remove this once unroll, tess and any compute does not
       * split render pass */
      if (cmd->state.gfx.need_to_start_render_pass)
         kk_flush_gfx_state(cmd);

      kk_dispatch_draw(cmd, draw_data);
   }
}

static void
kk_draw_ids(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
            const uint32_t *draw_ids)
{
   kk_draw_with_ids(cmd, data, draw_ids);
   cmd->prep = NULL;
   cmd->heap_need = KK_HEAP_UNKNOWN;
}

static void
kk_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   kk_draw_ids(cmd, data, NULL);
}

/* Metal skips empty draws, but DrawIndex includes them. Allocate a remap
 * only when a live draw follows a hole in the application's array. */
static bool
map_multi_draw_id(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                  uint32_t **ids, uint32_t count, uint32_t id)
{
   if (id == data->draw_count || !data->upload_mask)
      return true;
   if (!*ids) {
      *ids = malloc(sizeof(**ids) * count);
      if (unlikely(!*ids)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return false;
      }
      for (unsigned j = 0; j < data->draw_count; ++j)
         (*ids)[j] = j;
   }
   (*ids)[data->draw_count] = id;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
           uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   /* Metal validation dislikes empty calls */
   if (instanceCount == 0 || vertexCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = 1,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .draws = &(VkDrawIndirectCommand){
         .vertexCount = vertexCount,
         .instanceCount = instanceCount,
         .firstVertex = firstVertex,
         .firstInstance = firstInstance,
      }};

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount, uint32_t firstInstance,
                   uint32_t stride)
{
   /* Metal validation dislikes empty calls */
   if (drawCount == 0 || instanceCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   STACK_ARRAY(VkDrawIndirectCommand, draws, drawCount);
   if (unlikely(!draws)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   struct kk_draw_command data = {
      .draws = draws,
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .predicate_addr[0] = cmd->state.cond_render.address,
   };

   uint32_t *draw_ids = NULL;
   for (uint32_t i = 0; i < drawCount; ++i) {
      /* Metal validation dislikes empty calls */
      if (pVertexInfo->vertexCount > 0) {
         if (!map_multi_draw_id(cmd, &data, &draw_ids, drawCount, i)) {
            STACK_ARRAY_FINISH(draws);
            return;
         }

         draws[data.draw_count] = (VkDrawIndirectCommand){
            .vertexCount = pVertexInfo->vertexCount,
            .instanceCount = instanceCount,
            .firstVertex = pVertexInfo->firstVertex,
            .firstInstance = firstInstance,
         };
         data.draw_count += 1u;
      }

      pVertexInfo = ((void *)pVertexInfo) + stride;
   }

   if (data.draw_count > 0)
      kk_draw_ids(cmd, &data, draw_ids);

   free(draw_ids);
   STACK_ARRAY_FINISH(draws);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                  uint32_t instanceCount, uint32_t firstIndex,
                  int32_t vertexOffset, uint32_t firstInstance)
{
   /* Metal validation dislikes empty calls */
   if (instanceCount == 0 || indexCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = 1,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indexed_draws = &(VkDrawIndexedIndirectCommand){
         .indexCount = indexCount,
         .instanceCount = instanceCount,
         .firstIndex = firstIndex,
         .vertexOffset = vertexOffset,
         .firstInstance = firstInstance,
      },
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount, uint32_t firstInstance,
                          uint32_t stride, const int32_t *pVertexOffset)
{
   /* Metal validation dislikes empty calls */
   if (drawCount == 0 || instanceCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   STACK_ARRAY(VkDrawIndexedIndirectCommand, draws, drawCount);
   if (unlikely(!draws)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   struct kk_draw_command data = {
      .indexed_draws = draws,
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .predicate_addr[0] = cmd->state.cond_render.address,
   };

   uint32_t *draw_ids = NULL;
   for (uint32_t i = 0; i < drawCount; ++i) {
      /* Metal validation dislikes empty calls */
      if (pIndexInfo->indexCount > 0) {
         if (!map_multi_draw_id(cmd, &data, &draw_ids, drawCount, i)) {
            STACK_ARRAY_FINISH(draws);
            return;
         }

         draws[data.draw_count] = (VkDrawIndexedIndirectCommand){
            .indexCount = pIndexInfo->indexCount,
            .instanceCount = instanceCount,
            .firstIndex = pIndexInfo->firstIndex,
            .vertexOffset = pVertexOffset != NULL ? *pVertexOffset
                                                  : pIndexInfo->vertexOffset,
            .firstInstance = firstInstance,
         };
         data.draw_count += 1u;
      }

      pIndexInfo = ((void *)pIndexInfo) + stride;
   }

   if (data.draw_count > 0)
      kk_draw_ids(cmd, &data, draw_ids);

   free(draw_ids);
   STACK_ARRAY_FINISH(draws);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirect2KHR(VkCommandBuffer commandBuffer,
                       const VkDrawIndirect2InfoKHR *pInfo)
{
   if (pInfo->drawCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .indirect = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->drawCount,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexedIndirect2KHR(VkCommandBuffer commandBuffer,
                              const VkDrawIndirect2InfoKHR *pInfo)
{
   if (pInfo->drawCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indirect = true,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->drawCount,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirectCount2KHR(VkCommandBuffer commandBuffer,
                            const VkDrawIndirectCount2InfoKHR *pInfo)
{
   if (pInfo->maxDrawCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .indirect = true,
      .predicate_count = cmd->state.cond_render.enabled ? 2u : 1u,
      .predicate_op[0] = KK_PREDICATE_GT_DRAW_ID,
      .predicate_op[1] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->maxDrawCount,
      .predicate_addr[0] = pInfo->countAddressRange.address,
      .predicate_addr[1] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexedIndirectCount2KHR(VkCommandBuffer commandBuffer,
                                   const VkDrawIndirectCount2InfoKHR *pInfo)
{
   if (pInfo->maxDrawCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indirect = true,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 2u : 1u,
      .predicate_op[0] = KK_PREDICATE_GT_DRAW_ID,
      .predicate_op[1] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->maxDrawCount,
      .predicate_addr[0] = pInfo->countAddressRange.address,
      .predicate_addr[1] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindTransformFeedbackBuffers2EXT(
   VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t bindingCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   for (uint32_t i = 0u; i < bindingCount; ++i) {
      const VkDeviceAddressRangeKHR range = pBindingInfos[i].addressRange;
      assert(firstBinding + i < KK_MAX_XFB_BUFFERS);
      gfx->xfb.buffers[firstBinding + i] = (struct kk_addr_range){
         .addr = range.address,
         /* poly's sizes are 32 bits wide */
         .range = MIN2(range.size, (uint64_t)UINT32_MAX),
      };
   }
}

/*
 * Transform feedback begins and ends. While it is active the draws' pre-GS
 * kernels keep, for each buffer, how many bytes of it are written, in words
 * of the command buffer's own. A counter buffer of the application's is where
 * such a word comes from at the begin (a resume) and goes to at the end (a
 * pause), copied by a kernel, which like every kernel of a draw here runs
 * between render passes of Metal's.
 */
static void
kk_xfb_counters(struct kk_cmd_buffer *cmd, bool begin, uint32_t first,
                uint32_t count,
                const VkBindTransformFeedbackBuffer2InfoEXT *infos)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_xfb_copy_args args = {0};
   uint32_t copies = 0u;

   for (uint32_t i = 0u; infos != NULL && i < count; ++i) {
      uint64_t counter = infos[i].addressRange.address;
      uint64_t offset = gfx->xfb.offsets + (first + i) * sizeof(uint32_t);
      if (counter == 0u || first + i >= KK_MAX_XFB_BUFFERS)
         continue;

      args.dst[copies] = begin ? offset : counter;
      args.src[copies] = begin ? counter : offset;
      args.div[copies] = 1u;
      ++copies;
   }

   if (copies)
      kk_dispatch_xfb_kernel(cmd, KK_XFB_KERNEL_COPY, copies, &args,
                             sizeof(args));
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginTransformFeedback2EXT(
   VkCommandBuffer commandBuffer, uint32_t firstCounterRange,
   uint32_t counterRangeCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfos)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   /* Every buffer starts at 0 unless a counter says where it goes on */
   struct kk_ptr offsets =
      kk_pool_alloc(cmd, KK_MAX_XFB_BUFFERS * sizeof(uint32_t), 4u);
   if (unlikely(!offsets.gpu))
      return;
   memset(offsets.cpu, 0, KK_MAX_XFB_BUFFERS * sizeof(uint32_t));

   gfx->xfb.offsets = offsets.gpu;
   gfx->xfb.active = true;
   kk_xfb_counters(cmd, true, firstCounterRange, counterRangeCount,
                   pCounterInfos);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndTransformFeedback2EXT(
   VkCommandBuffer commandBuffer, uint32_t firstCounterRange,
   uint32_t counterRangeCount,
   const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfos)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   if (!gfx->xfb.active)
      return;

   kk_xfb_counters(cmd, false, firstCounterRange, counterRangeCount,
                   pCounterInfos);
   gfx->xfb.active = false;
   gfx->xfb.offsets = 0u;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirectByteCount2EXT(
   VkCommandBuffer commandBuffer, uint32_t instanceCount,
   uint32_t firstInstance,
   const VkBindTransformFeedbackBuffer2InfoEXT *pCounterInfo,
   uint32_t counterOffset, uint32_t vertexStride)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (instanceCount == 0u || vertexStride == 0u)
      return;

   /* An indirect draw whose vertex count a kernel fills in: the bytes the
    * counter tells, less counterOffset, in vertices. */
   const VkDrawIndirectCommand draw = {
      .instanceCount = instanceCount,
      .firstInstance = firstInstance,
   };
   struct kk_ptr indirect = kk_pool_upload(cmd, &draw, sizeof(draw), 4u);
   if (unlikely(!indirect.gpu))
      return;

   const struct kk_xfb_copy_args args = {
      .dst[0] = indirect.gpu + offsetof(VkDrawIndirectCommand, vertexCount),
      .src[0] = pCounterInfo->addressRange.address,
      .sub[0] = counterOffset,
      .div[0] = vertexStride,
   };
   kk_dispatch_xfb_kernel(cmd, KK_XFB_KERNEL_COPY, 1u, &args, sizeof(args));

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .indirect = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = 1u,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indirect_command.addr = indirect.gpu,
      .indirect_command.stride = sizeof(VkDrawIndirectCommand),
   };

   kk_draw(cmd, &data);
}

#if KK_REMOTE
bool
kk_cmd_ensure_mesh_replay_event(struct kk_cmd_buffer *cmd)
{
   if (!cmd->simultaneous_use || cmd->mesh_replay_event)
      return true;
   cmd->mesh_replay_event =
      mtl_new_shared_event(kk_cmd_buffer_device(cmd)->mtl_handle);
   if (!cmd->mesh_replay_event) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   return true;
}

static void
kk_mesh_flush_chained_to_compute(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   enum mtl_stages chained =
      (cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_OBJECTS)] |
       cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_MESH)]) &
      enabled_stages;
   if (!chained)
      return;

   mtl_compute_encoder *enc = cs_get_compute(cmd);
   mtl_barrier_after_queue_stages(enc, chained, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   enum mtl_stages used_stages = mtl_compute_used_stages(enc);
   if (chained & used_stages) {
      mtl_barrier_after_encoder_stages(enc, chained & used_stages,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }
}

static void
kk_mesh_clear_stage_chains(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.shaders[MESA_SHADER_FRAGMENT])
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_FRAGMENT);
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_MESH);
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_OBJECTS);
}

/* Keep a fixed scratch ceiling even for a full 16 KiB payload and a
 * device-generated draw count. Explicit stage barriers order compute
 * producers before render readers and render readers before subsequent
 * batch/tile/draw scratch reuse. */
static void
kk_draw_mesh_records(struct kk_cmd_buffer *cmd, const struct kk_shader *mesh,
                     const uint32_t grid[3], uint64_t address, uint64_t stride,
                     uint32_t count)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   const uint64_t max_buf_size =
      kk_device_physical(dev)->vk.properties.maxBufferSize;
   const enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   const unsigned bytes = mesh->info.mesh_record_bytes;
   const uint32_t *local = mesh->info.task_local_size;
   const struct mtl_size tg = {local[0], local[1], local[2]};
   const uint32_t one[] = {1, 1, 1};
   const uint64_t total64 =
      grid ? (uint64_t)grid[0] * grid[1] * grid[2] : (1ull << 22);
   if (!total64)
      return;
   if (total64 > (1ull << 22)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   const uint32_t total = (uint32_t)total64;
   const uint32_t batch_cap = (uint32_t)MIN2(KK_MESH_BATCH_BYTES, max_buf_size);
   uint32_t capacity = bytes ? MIN2(total, batch_cap / bytes) : total;
   const unsigned group_bytes = mesh->info.mesh_spill_bytes;
   const unsigned bound = mesh->info.mesh_groups_per_task;
   const unsigned tile_groups = kk_mesh_tile_groups(bound, group_bytes);
   const unsigned tiles = tile_groups ? DIV_ROUND_UP(bound, tile_groups) : 1;
   const unsigned spill = (tile_groups ? tile_groups : bound) * group_bytes;
   const bool paired = bytes && tiles == 1;
   if (tile_groups)
      capacity = 1;
   else if (spill)
      capacity = MIN2(capacity, batch_cap / spill);
   /* Keep flattened object launches within Metal's 16-bit X dimension. */
   capacity = MIN2(capacity, paired ? (65535u / 2u) : 65535u);
   if (!capacity) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   uint32_t batches = DIV_ROUND_UP(total, capacity);
   const bool stream =
      (uint64_t)batches * tiles > 4096 ||
      (batches > 1 && (uint64_t)count * batches * tiles > 4096);
   if (stream && !kosm_device_supports_mesh_range(dev->mtl_handle)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   /* Stream both batches and tiles in a single body when unrolling tiles
    * would bloat the stream. Keep small tile counts unrolled so batch counts
    * up to 2^22 still fit inside S_MESH_RANGE's 2^22 iteration limit. */
   const bool stream_tiles =
      stream && tiles > 64 && (!grid || (uint64_t)total * tiles <= (1ull << 22));
   const uint32_t body_tiles = stream_tiles ? 1u : tiles;

   struct kk_graphics_state *gfx = &cmd->state.gfx;
   if (spill) {
      const uint64_t spill_needed = (uint64_t)capacity * spill;
      if (spill_needed > max_buf_size) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      if (spill_needed > gfx->mesh_spill_capacity) {
         uint32_t size = (uint32_t)spill_needed;
         if (size <= (64u << 20))
            size = (uint32_t)MIN2((uint64_t)util_next_power_of_two(size), max_buf_size);
         struct kk_ptr p = kk_pool_alloc_gpu(cmd, size, 16);
         if (!p.gpu)
            return;
         gfx->mesh_spill_buffer = p.gpu;
         gfx->mesh_spill_capacity = size;
      }
      gfx->per_draw_data.mesh_spill = gfx->mesh_spill_buffer;
      gfx->per_draw_data.mesh_spill_size = (uint32_t)spill_needed;
   } else {
      gfx->per_draw_data.mesh_spill = 0u;
      gfx->per_draw_data.mesh_spill_size = 0u;
   }
   if (bytes) {
      const uint64_t rec_needed = (uint64_t)capacity * bytes;
      if (rec_needed > max_buf_size) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      if (rec_needed > gfx->mesh_record_capacity) {
         uint32_t size = (uint32_t)rec_needed;
         if (size <= (64u << 20))
            size = (uint32_t)MIN2((uint64_t)util_next_power_of_two(size), max_buf_size);
         struct kk_ptr records = kk_pool_alloc_gpu(cmd, size, 16);
         if (!records.gpu)
            return;
         gfx->mesh_record_buffer = records.gpu;
         gfx->mesh_record_capacity = size;
      }
   }
   struct kk_ptr commands = {0};
   if (grid) {
      address = kk_pool_upload(cmd, grid, 3 * sizeof(uint32_t), 4).gpu;
      if (!address)
         return;
      if (stream)
         grid = NULL;
   }
   if (!grid) {
      commands = stream ? kk_pool_alloc(cmd, 48, 16) :
                          kk_pool_alloc_gpu(cmd, batches * 32, 16);
      if (!commands.gpu)
         return;
   }

   struct kk_descriptor_state *desc = &gfx->descriptors;
   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);
   if (kk_root_needs_upload(cmd, desc))
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   if (desc->root.addr)
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);

   kk_mesh_flush_chained_to_compute(cmd);

   const enum mtl_stages render_stages =
      (MTL_STAGE_OBJECTS | MTL_STAGE_MESH | MTL_STAGE_FRAGMENT) & enabled_stages;
   const enum mtl_stages reuse_before =
      (MTL_STAGE_DISPATCH | MTL_STAGE_OBJECTS | MTL_STAGE_MESH |
       MTL_STAGE_FRAGMENT) & enabled_stages;

   for (uint32_t i = 0; i < count; ++i) {
      uint64_t src = address + (uint64_t)i * stride;
      struct kk_mesh_batches_args args = {
         .src = src,
         .dst = commands.gpu,
         .capacity = capacity,
         .streamed = stream,
         .tiles = stream_tiles ? tiles : 1u,
         .tile_groups = tile_groups,
      };
      if (!grid) {
         if (stream) {
            /* Consume attachment clears exactly once, outside the range. */
            if (i == 0 && gfx->need_to_start_render_pass)
               cs_get_render(cmd);
            batches = 1;
         }
         kk_dispatch_xfb_kernel(cmd, KK_KERNEL_MESH_BATCHES, batches, &args, sizeof(args));
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         if (stream) {
            if (cmd->metal.compute) {
               mtl_barrier_after_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                        enabled_stages,
                                        MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
            }
            cs_end(cmd);
            kosm_mesh_range(cmd->metal.cmd_buf, commands.gpu + 32);
         }
      }
      for (uint32_t j = 0; j < batches; ++j) {
         uint32_t first = j * capacity;
         uint32_t groups = MIN2(total - first, capacity);
         uint64_t indirect = commands.gpu + j * 32;
         /* A task that produces more than one tile keeps its record alive
          * across renders. Only the first tile executes application task code. */
         for (uint32_t t = 0; t < body_tiles; ++t) {
            cs_suspend_render(cmd);
            gfx->per_draw_data.mesh_records = gfx->mesh_record_buffer;
            gfx->per_draw_data.mesh_grid_addr = src;
            gfx->per_draw_data.mesh_batch_start = first;
            gfx->per_draw_data.mesh_tile_base = t * tile_groups;
            uint64_t params =
               kk_upload_per_draw_data(cmd, BITFIELD_BIT(MESA_SHADER_TASK), i, NULL, false);
            if (!params)
               return;
            if (stream && !t) {
               args.batch_start = params + offsetof(struct kk_per_draw_data, mesh_batch_start);
               args.tile_base = stream_tiles
                  ? params + offsetof(struct kk_per_draw_data, mesh_tile_base)
                  : 0u;
               kk_dispatch_xfb_kernel(cmd, KK_KERNEL_MESH_BATCHES, 1, &args, sizeof(args));
            }
            if (bytes && !t) {
               mtl_compute_encoder *enc = cs_get_compute(cmd);
               mtl_compute_set_pipeline_state(enc, mesh->pipeline.gfx.pre_render[0]);
               if (grid)
                  mtl_dispatch_threads(enc, (struct mtl_size){groups * tg.x, tg.y, tg.z}, tg);
               else
                  mtl_dispatch_threadgroups_with_indirect_buffer(enc, indirect, tg);
               kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
            }
            if (cmd->metal.compute) {
               /* Make batch indirect commands, per-draw batch/tile state, task
                * records, and task SSBO/atomic writes visible to object/mesh
                * and subsequent stages. */
               mtl_barrier_after_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                        enabled_stages,
                                        MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
            }

            kk_flush_gfx_state(cmd);
            if (unlikely(gfx->no_pipeline))
               return;
            mtl_render_encoder *render = cs_get_render(cmd);
            if (gfx->render.view_mask)
               kk_set_view_mask(render, 0);
            mtl_render_set_argument_table(render, cmd->argument_table,
                                          MTL_RENDER_STAGE_MESH | MTL_RENDER_STAGE_OBJECT);
            if (grid)
               kosm_draw_mesh(render, (uint32_t[]){paired ? 2 * groups : groups, 1, 1}, one,
                              mesh->info.mesh_local_size);
            else
               kosm_draw_mesh_indirect(render,
                                       indirect + ((paired || stream_tiles) ? 16 : 0),
                                       one, mesh->info.mesh_local_size);
            /* Order object/mesh/fragment readers of mesh_records and mesh_spill
             * before the next tile, batch, streamed replay, or draw reuses them. */
            mtl_barrier_after_stages(render, render_stages, reuse_before,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
      }
      if (stream) {
         cs_suspend_render(cmd);
         cs_end(cmd);
         kosm_mesh_next(cmd->metal.cmd_buf);
      }
   }

   kk_mesh_clear_stage_chains(cmd);
}

static void
kk_draw_mesh_view(struct kk_cmd_buffer *cmd, const uint32_t grid[3], uint64_t address,
                  uint64_t stride, uint32_t count)
{
   if (!count || !cmd->state.shaders[MESA_SHADER_MESH])
      return;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   const struct kk_conditional_rendering_state *cond = &cmd->state.cond_render;
   if ((!grid || cond->enabled) && pdev->info.gpu_apple_family < 9) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (cond->enabled) {
      /* Apply the predicate on the GPU before splitting a grid or
       * launching any task side effects. Keep the original draw IDs. */
      const unsigned size = sizeof(VkDrawMeshTasksIndirectCommandEXT);
      if (count > UINT32_MAX / size ||
          (!grid && (stride / 4 > UINT32_MAX || (count > 1 && (stride & 3u))))) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      if (!kk_cmd_ensure_mesh_replay_event(cmd))
         return;
      if (grid) {
         address = kk_pool_upload(cmd, grid, size, 4).gpu;
         if (!address)
            return;
         stride = size;
         grid = NULL;
      }
      struct kk_ptr patched = kk_pool_alloc(cmd, count * size, 4);
      if (!patched.gpu)
         return;
      kk_mesh_flush_chained_to_compute(cmd);
      if (cond->inverted) {
         libkk_predicate_indirect_eq_zero(cmd, kk_grid_1d(count), true, patched.gpu,
                                          address, cond->address, size / 4, stride / 4);
      } else {
         libkk_predicate_indirect_neq_zero(cmd, kk_grid_1d(count), true, patched.gpu,
                                           address, cond->address, size / 4, stride / 4);
      }
      if (cmd->metal.compute) {
         mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         mtl_barrier_after_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                  kk_enabled_stages(dev),
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
      address = patched.gpu;
      stride = size;
   }
   const struct kk_shader *task = cmd->state.shaders[MESA_SHADER_TASK];
   const uint32_t one[3] = {1, 1, 1};
   const uint32_t *object_tg = task ? task->info.mesh_local_size : one;
   const struct kk_shader_info *mesh = &cmd->state.shaders[MESA_SHADER_MESH]->info;
   const uint32_t *mesh_tg = mesh->mesh_local_size;
   /* Replays of the same remote stream use the same scratch addresses.
    * Order streams with writable private records or patched indirect commands
    * on the single queue. */
   if ((mesh->mesh_record_bytes || mesh->mesh_spill_bytes ||
        (!grid && mesh->pair_mesh_grid)) &&
       !kk_cmd_ensure_mesh_replay_event(cmd))
      return;
   if (mesh->mesh_record_bytes || mesh->mesh_spill_bytes) {
      kk_draw_mesh_records(cmd, cmd->state.shaders[MESA_SHADER_MESH],
                           grid, address, stride, count);
      return;
   }
   /* Reset paired-grid X-tiling fields so untiled and indirect draws see 0. */
   cmd->state.gfx.per_draw_data.mesh_batch_start = 0;
   cmd->state.gfx.per_draw_data.mesh_tile_base = 0;
   uint32_t paired[3];
   bool tile_paired_x = false;
   if (mesh->pair_mesh_grid) {
      if (grid) {
         if (grid[0] > 32767u) {
            tile_paired_x = true;
         } else {
            paired[0] = 2u * grid[0];
            paired[1] = grid[1];
            paired[2] = grid[2];
            grid = paired;
         }
      } else {
         unsigned size = sizeof(VkDrawMeshTasksIndirectCommandEXT);
         if (count > UINT32_MAX / size) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         struct kk_ptr tmp = kk_pool_alloc(cmd, count * size, 4);
         if (unlikely(!tmp.gpu))
            return;
         kk_mesh_flush_chained_to_compute(cmd);
         const struct kk_pair_mesh_args args = {
            .src = address, .dst = tmp.gpu, .stride = stride,
         };
         kk_dispatch_xfb_kernel(cmd, KK_KERNEL_PAIR_MESH_GRID, count, &args, sizeof(args));
         if (cmd->metal.compute) {
            mtl_barrier_after_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                     kk_enabled_stages(dev),
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
         address = tmp.gpu;
         stride = size;
      }
   }
   kk_flush_gfx_state(cmd);
   if (unlikely(cmd->state.gfx.no_pipeline))
      return;
   mtl_render_encoder *enc = cs_get_render(cmd);
   if (cmd->state.gfx.render.view_mask)
      kk_set_view_mask(enc, 0);
   mtl_render_set_argument_table(enc, cmd->argument_table,
                                 MTL_RENDER_STAGE_MESH | MTL_RENDER_STAGE_OBJECT);
   uint32_t upload = build_per_draw_upload_mask(cmd);
   if (tile_paired_x) {
      /* Paired object groups double X; tile X in chunks of 32767 logical
       * groups (<= 65534 Metal object groups) to fit Metal's 16-bit X limit. */
      cmd->state.gfx.per_draw_data.mesh_tile_base = grid[0];
      for (uint32_t x_base = 0; x_base < grid[0]; x_base += 32767u) {
         const uint32_t chunk = MIN2(grid[0] - x_base, 32767u);
         const uint32_t tile_grid[3] = {2u * chunk, grid[1], grid[2]};
         cmd->state.gfx.per_draw_data.mesh_batch_start = x_base;
         if (upload)
            kk_upload_per_draw_data(cmd, upload, 0, NULL, false);
         kosm_draw_mesh(enc, tile_grid, object_tg, mesh_tg);
      }
      cmd->state.gfx.per_draw_data.mesh_batch_start = 0;
      cmd->state.gfx.per_draw_data.mesh_tile_base = 0;
   } else {
      for (uint32_t i = 0; i < count; ++i) {
         if (upload)
            kk_upload_per_draw_data(cmd, upload, i, NULL, false);
         if (grid)
            kosm_draw_mesh(enc, grid, object_tg, mesh_tg);
         else
            kosm_draw_mesh_indirect(enc, address + (uint64_t)i * stride, object_tg, mesh_tg);
      }
   }
   kk_mesh_clear_stage_chains(cmd);
}

static void
kk_draw_mesh(struct kk_cmd_buffer *cmd, const uint32_t grid[3], uint64_t address,
             uint64_t stride, uint32_t count)
{
   const uint32_t mask = cmd->state.gfx.render.view_mask;
   if (!mask) {
      kk_draw_mesh_view(cmd, grid, address, stride, count);
      return;
   }
   /* Mesh pipelines select their layer explicitly. Restore vertex
    * amplification for subsequent non-mesh pipelines in this encoder. */
   u_foreach_bit(view, mask) {
      cmd->state.gfx.per_draw_data.mesh_view_index = view;
      kk_draw_mesh_view(cmd, grid, address, stride, count);
   }
   if (cmd->metal.render)
      kk_set_view_mask(cmd->metal.render, mask);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMeshTasksEXT(VkCommandBuffer commandBuffer, uint32_t x, uint32_t y,
                       uint32_t z)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   if (x && y && z)
      kk_draw_mesh(cmd, (uint32_t[]){x, y, z}, 0, 0, 1);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMeshTasksIndirect2EXT(VkCommandBuffer commandBuffer,
                                const VkDrawIndirect2InfoKHR *info)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   if (!info->drawCount)
      return;
   if (info->drawCount > 1 && (info->addressRange.stride & 3u)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   kk_draw_mesh(cmd, NULL, info->addressRange.address, info->addressRange.stride,
                info->drawCount);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMeshTasksIndirectCount2EXT(VkCommandBuffer commandBuffer,
                                     const VkDrawIndirectCount2InfoKHR *info)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   if (!info->maxDrawCount)
      return;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (pdev->info.gpu_apple_family < 9) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   const unsigned size = sizeof(VkDrawMeshTasksIndirectCommandEXT);
   if (info->maxDrawCount > UINT32_MAX / size ||
       info->addressRange.stride / 4 > UINT32_MAX ||
       (info->maxDrawCount > 1 && (info->addressRange.stride & 3u))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   if (!kk_cmd_ensure_mesh_replay_event(cmd))
      return;
   struct kk_ptr patched = kk_pool_alloc(cmd, info->maxDrawCount * size, 4);
   if (!patched.gpu)
      return;
   libkk_predicate_indirect_gt_draw_id(cmd, kk_grid_1d(info->maxDrawCount), true,
                                       patched.gpu, info->addressRange.address,
                                       info->countAddressRange.address, size / 4,
                                       (uint32_t)(info->addressRange.stride / 4));
   if (cmd->metal.compute) {
      mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      mtl_barrier_after_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                               kk_enabled_stages(dev),
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }
   kk_draw_mesh(cmd, NULL, patched.gpu, size, info->maxDrawCount);
}
#endif
