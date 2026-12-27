/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: libraries, functions, pipelines and the descriptors that
 * fold into their records; render pass and depth-stencil descriptors
 * (PROTOCOL.md 2, 8).
 */
#include "kosm_guest.h"
#include "kosm_queue.h"

#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan_core.h>

#include "kosmickrisp/bridge/mtl_format.h"
#include "util/u_math.h"
#define XXH_INLINE_ALL
#include "util/xxhash.h"

static void
named_destroy(struct kosm_object *object)
{
   struct kosm_named *n = (struct kosm_named *)object;
   kosm_hobj_release(n->dev, &n->h);
}

static struct kosm_named *
named_new(struct kosm_device *dev, enum kosm_type type, size_t size)
{
   /* Pipelines and depth-stencil states are named in streams at each
    * change: their ids come from the low range, where the short forms
    * (id in arg, below 0x10000) reach them; the value slot at the id goes
    * unused. */
   const bool low = type == KOSM_T_PIPELINE || type == KOSM_T_DEPTH_STENCIL;
   uint32_t id = kosm_new_id(dev, low);
   if (!id)
      return NULL;
   struct kosm_named *n = kosm_object_new(size, type, named_destroy);
   if (!n)
      return NULL;
   n->dev = dev;
   n->h.id = id;
   return n;
}

/* --- compiler and libraries ---------------------------------------------- */

mtl_compiler *
mtl_new_compiler(mtl_device *device)
{
   /* the helper's compiler is one a context, made at CTX_OPEN */
   struct kosm_named *c =
      kosm_object_new(sizeof(*c), KOSM_T_COMPILER, NULL);
   if (c)
      c->dev = device;
   return c;
}

static mtl_library *
library_new(struct kosm_device *dev, uint32_t kind, const void *data,
            size_t size, uint32_t msl_version, uint8_t math_mode,
            uint8_t math_fp)
{
   if (size == 0 || size > UINT32_MAX)
      return NULL;
   /* Prepare and copy the blob before allocating an object ID or locking
    * ring_lock, so blob preparation failure leaks no object ID. */
   struct kosm_ref blob_ref;
   struct kosm_region *blob_region = NULL;
   if (!kosm_blob_prepare(dev, data, size, &blob_ref, &blob_region))
      return NULL;
   struct kosm_named *lib = named_new(dev, KOSM_T_LIBRARY, sizeof(*lib));
   if (!lib) {
      kosm_blob_written(dev, blob_region, 0);
      return NULL;
   }
   const uint64_t hash = XXH64(data, size, 0);
   struct kosm_create_library r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_LIBRARY,
                     KOSM_WORDS(struct kosm_create_library), kind),
      .id = lib->h.id,
      .blob = blob_ref,
      .size = (uint32_t)size,
      .msl_version = msl_version,
      .math_mode = math_mode,
      .math_fp_functions = math_fp,
      .hash_lo = (uint32_t)hash,
      .hash_hi = (uint32_t)(hash >> 32),
   };
   const uint64_t end = kosm_ring_write(dev, &r, sizeof(r), false);
   kosm_blob_written(dev, blob_region, end);
   return lib;
}

mtl_library *
mtl_new_library_with_data(mtl_compiler *compiler, const void *data,
                          size_t size)
{
   struct kosm_named *c = compiler;
   if (!c || !data)
      return NULL;
   return library_new(c->dev, KOSM_LIBRARY_METALLIB, data, size, 0, 0, 0);
}

mtl_library *
mtl_new_library(mtl_compiler *compiler, const char *src,
                enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns)
{
   struct kosm_named *c = compiler;
   if (!c || !src)
      return NULL;
   return library_new(c->dev, KOSM_LIBRARY_MSL, src, strlen(src) + 1,
                      msl_version, (uint8_t)math_mode, (uint8_t)math_fp_fns);
}

mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library,
                                    const char *entry_point)
{
   struct kosm_named *lib = library;
   if (!lib || !entry_point)
      return NULL;
   const size_t name_bytes = strlen(entry_point) + 1;
   if (name_bytes > 128) {
      fprintf(stderr, "kosm: an entry point name longer than 127: %s\n",
              entry_point);
      return NULL;
   }
   struct kosm_named *f = named_new(lib->dev, KOSM_T_FUNCTION, sizeof(*f));
   if (!f)
      return NULL;
   uint32_t words[4 + 32] = {0};
   struct kosm_create_function *r = (void *)words;
   const uint32_t n = 4 + (uint32_t)DIV_ROUND_UP(name_bytes, 4);
   r->hdr = KOSM_HDR(KOSM_OP_CREATE_FUNCTION, n, 0);
   r->id = f->h.id;
   r->library = lib->h.id;
   r->name_bytes = (uint32_t)name_bytes;
   memcpy(words + 4, entry_point, name_bytes);
   kosm_ring_write(lib->dev, words, n * 4, false);
   return f;
}

mtl_compute_pipeline_state *
mtl_new_compute_pipeline_state(mtl_compiler *compiler,
                               mtl_function_descriptor *function,
                               uint64_t max_total_threads_per_threadgroup)
{
   return kosm_new_compute_pipeline_state(
      compiler, function, max_total_threads_per_threadgroup, false);
}

mtl_compute_pipeline_state *
kosm_new_compute_pipeline_state(mtl_compiler *compiler,
                                mtl_function_descriptor *function,
                                uint64_t max_total_threads_per_threadgroup,
                                bool later)
{
   struct kosm_named *c = compiler, *fn = function;
   if (!c || !fn || !fn->h.id)
      return NULL;
   struct kosm_named *p = named_new(c->dev, KOSM_T_PIPELINE, sizeof(*p));
   if (!p)
      return NULL;
   later &= (c->dev->caps->features2 & KOSM_FEATURE2_PIPELINE_LATER) != 0;
   if (c->dev->caps->features2 & KOSM_FEATURE2_PIPELINE_READY) {
      do
         p->serial = kosm_next_serial(c->dev);
      while (!p->serial);
      const struct kosm_create_compute_pipeline_tell t = {
         .base = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE,
                            KOSM_WORDS(struct kosm_create_compute_pipeline_tell),
                            KOSM_CP_TELL | (later ? KOSM_CP_LATER : 0)),
            .id = p->h.id,
            .function = fn->h.id,
            .max_threads = (uint32_t)MIN2(max_total_threads_per_threadgroup,
                                          UINT32_MAX),
         },
         .serial = p->serial,
      };
      kosm_ring_write(c->dev, &t, sizeof(t), false);
      return p;
   }
   struct kosm_create_compute_pipeline r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE,
                     KOSM_WORDS(struct kosm_create_compute_pipeline), 0),
      .id = p->h.id,
      .function = fn->h.id,
      .max_threads = (uint32_t)MIN2(max_total_threads_per_threadgroup,
                                    UINT32_MAX),
   };
   kosm_ring_write(c->dev, &r, sizeof(r), false);
   return p;
}

bool
kosm_device_tells_ready(mtl_device *device)
{
   const struct kosm_device *dev = device;
   return (dev->caps->features2 & KOSM_FEATURE2_PIPELINE_READY) != 0;
}

enum kosm_pipeline_state
kosm_compute_pipeline_state(mtl_compute_pipeline_state *state_handle)
{
   const struct kosm_named *p = state_handle;
   const struct kosm_value_slot *slot = &p->dev->k.values[p->h.id];
   if (!p->serial || LOAD_ACQ(&slot->serial) != p->serial)
      return KOSM_PIPELINE_BUILDING;
   return slot->status ? KOSM_PIPELINE_REFUSED : KOSM_PIPELINE_BUILT;
}

/* --- render pipelines ---------------------------------------------------- */

mtl_render_pipeline_descriptor *
mtl_new_render_pipeline_descriptor(void)
{
   struct kosm_render_pipeline_descriptor *d = kosm_object_new(
      sizeof(*d), KOSM_T_RENDER_PIPELINE_DESCRIPTOR, NULL);
   if (d) {
      d->rec.raster_samples = 1;
      d->rec.rasterization = 1;
      d->rec.max_amplification = 1;
   }
   return d;
}

#define RP(d) (&((struct kosm_render_pipeline_descriptor *)(d))->rec)

void
mtl_render_pipeline_descriptor_set_vertex_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader)
{
   RP(descriptor)->vertex = shader ? ((struct kosm_named *)shader)->h.id : 0;
}

void
mtl_render_pipeline_descriptor_set_fragment_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader)
{
   RP(descriptor)->fragment = shader ? ((struct kosm_named *)shader)->h.id : 0;
}

void
mtl_render_pipeline_descriptor_set_input_primitive_topology(
   mtl_render_pipeline_descriptor *descriptor,
   enum mtl_primitive_topology_class topology_class)
{
   RP(descriptor)->topology_class = topology_class;
}

void
mtl_render_pipeline_descriptor_set_color_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index,
   enum mtl_pixel_format format)
{
   if (index < KOSM_MAX_COLOR)
      RP(descriptor)->color_format[index] = (uint16_t)format;
}

void
mtl_render_pipeline_descriptor_set_color_attachment_blend(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index,
   uint32_t source_rgb, uint32_t destination_rgb, uint32_t rgb_operation,
   uint32_t source_alpha, uint32_t destination_alpha, uint32_t alpha_operation)
{
   if (index >= KOSM_MAX_COLOR)
      return;
   RP(descriptor)->blend[index] = (struct kosm_blend){
      .enabled = 1,
      .src_rgb = (uint8_t)source_rgb,
      .dst_rgb = (uint8_t)destination_rgb,
      .op_rgb = (uint8_t)rgb_operation,
      .src_alpha = (uint8_t)source_alpha,
      .dst_alpha = (uint8_t)destination_alpha,
      .op_alpha = (uint8_t)alpha_operation,
   };
}

void
kosm_render_pipeline_descriptor_set_write_mask(mtl_render_pipeline_descriptor *descriptor,
                                               uint8_t index, uint8_t mask)
{
   if (index < KOSM_MAX_COLOR)
      ((struct kosm_render_pipeline_descriptor *)descriptor)->unwritten[index] = ~mask & 0xf;
}

/* The record's flag for write masks, and the masks: of all colours or none. */
static uint32_t
write_masks(const struct kosm_render_pipeline_descriptor *d, struct kosm_blend blend[KOSM_MAX_COLOR])
{
   static const uint8_t none[KOSM_MAX_COLOR];
   if (!memcmp(d->unwritten, none, sizeof(none)))
      return 0;
   for (unsigned i = 0; i < KOSM_MAX_COLOR; i++)
      blend[i].pad = ~d->unwritten[i] & 0xf;
   return KOSM_PL_WRITE_MASK;
}

void
mtl_render_pipeline_descriptor_set_depth_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, enum mtl_pixel_format format)
{
   RP(descriptor)->depth_format = (uint16_t)format;
}

void
mtl_render_pipeline_descriptor_set_stencil_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, enum mtl_pixel_format format)
{
   RP(descriptor)->stencil_format = (uint16_t)format;
}

void
mtl_render_pipeline_descriptor_set_raster_sample_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t sample_count)
{
   RP(descriptor)->raster_samples = (uint8_t)sample_count;
}

void
mtl_render_pipeline_descriptor_set_rasterization_enabled(
   mtl_render_pipeline_descriptor *descriptor, bool enabled)
{
   RP(descriptor)->rasterization = enabled;
}

void
mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t count)
{
   RP(descriptor)->max_amplification = (uint8_t)count;
}

mtl_render_pipeline_state *
mtl_new_render_pipeline(mtl_compiler *compiler,
                        mtl_render_pass_descriptor *descriptor)
{
   struct kosm_named *c = compiler;
   if (!c || !descriptor)
      return NULL;
   struct kosm_named *p = named_new(c->dev, KOSM_T_PIPELINE, sizeof(*p));
   if (!p)
      return NULL;
   struct kosm_create_render_pipeline r = *RP(descriptor);
   const bool multi =
      kosm_device_supports_multi_draw(c->dev) && r.max_amplification <= 1;
   r.hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE,
                   KOSM_WORDS(struct kosm_create_render_pipeline),
                   (multi ? KOSM_PL_MULTI_DRAW : 0) | write_masks(descriptor, r.blend));
   r.id = p->h.id;
   p->multi_draw = multi;
   kosm_ring_write(c->dev, &r, sizeof(r), false);
   return p;
}

mtl_render_pipeline_state *
kosm_new_mesh_pipeline(mtl_compiler *compiler,
                       mtl_render_pipeline_descriptor *desc,
                       mtl_function_descriptor *object,
                       mtl_function_descriptor *mesh, uint32_t payload_bytes)
{
   struct kosm_named *c = compiler;
   struct kosm_named *obj = object;
   struct kosm_named *msh = mesh;
   if (!c || !desc || !msh || !msh->h.id || (obj && !obj->h.id) ||
       !kosm_device_supports_mesh(c->dev))
      return NULL;
   if (payload_bytes > 16384u)
      return NULL;
   const struct kosm_create_render_pipeline *state = RP(desc);
   if (state->rasterization > 1u || state->max_amplification > 8u)
      return NULL;
   struct kosm_named *pipeline =
      named_new(c->dev, KOSM_T_PIPELINE, sizeof(*pipeline));
   if (!pipeline)
      return NULL;
   struct kosm_create_mesh_pipeline r = {
      .id = pipeline->h.id,
      .object_fn = obj ? obj->h.id : 0,
      .payload_bytes = (uint16_t)payload_bytes,
      .mesh_fn = msh->h.id,
      .fragment_fn = state->fragment,
      .raster_samples = state->raster_samples,
      .rasterization = state->rasterization,
      .max_amplification = state->max_amplification,
   };
   memcpy(r.color_format, state->color_format, sizeof(r.color_format));
   memcpy(r.blend, state->blend, sizeof(r.blend));
   r.hdr = KOSM_HDR(KOSM_OP_CREATE_MESH_PIPELINE, KOSM_WORDS(struct kosm_create_mesh_pipeline),
                    write_masks(desc, r.blend));
   kosm_ring_write(c->dev, &r, sizeof(r), false);
   return pipeline;
}

/* --- render pass descriptors: folded into S_RENDER_BEGIN ----------------- */

static void
pass_destroy(struct kosm_object *object)
{
   struct kosm_render_pass_descriptor *d =
      (struct kosm_render_pass_descriptor *)object;
   for (unsigned i = 0; i < KOSM_ATTS; i++) {
      mtl_release(d->att[i].texture);
      mtl_release(d->att[i].resolve);
   }
   mtl_release(d->visibility);
}

mtl_render_pass_descriptor *
mtl_new_render_pass_descriptor(void)
{
   struct kosm_render_pass_descriptor *d = kosm_object_new(
      sizeof(*d), KOSM_T_RENDER_PASS_DESCRIPTOR, pass_destroy);
   if (d) {
      d->layers = 1;
      d->samples = 1;
      for (unsigned i = 0; i < KOSM_ATTS; i++)
         d->att[i].store = MTL_STORE_ACTION_STORE;
   }
   return d;
}

void
kosm_render_pass_descriptor_reset(mtl_render_pass_descriptor *descriptor)
{
   struct kosm_render_pass_descriptor *d = descriptor;
   if (!d)
      return;
   for (unsigned i = 0; i < KOSM_ATTS; i++) {
      mtl_release(d->att[i].texture);
      mtl_release(d->att[i].resolve);
   }
   mtl_release(d->visibility);
   memset(d->att, 0, sizeof(d->att));
   d->width = 0;
   d->height = 0;
   d->layers = 1;
   d->samples = 1;
   d->positions = 0;
   d->visibility = NULL;
   for (unsigned i = 0; i < KOSM_ATTS; i++)
      d->att[i].store = MTL_STORE_ACTION_STORE;
}

mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_color_attachment(
   mtl_render_pass_descriptor *descriptor, uint32_t index)
{
   struct kosm_render_pass_descriptor *d = descriptor;
   return index < KOSM_MAX_COLOR ? &d->att[index] : NULL;
}

mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_depth_attachment(
   mtl_render_pass_descriptor *descriptor)
{
   return &((struct kosm_render_pass_descriptor *)descriptor)->att[KOSM_ATT_DEPTH];
}

mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_stencil_attachment(
   mtl_render_pass_descriptor *descriptor)
{
   return &((struct kosm_render_pass_descriptor *)descriptor)
              ->att[KOSM_ATT_STENCIL];
}

#define ATT(d) ((struct kosm_pass_attachment *)(d))

void
mtl_render_pass_attachment_descriptor_set_texture(
   mtl_render_pass_attachment_descriptor *descriptor, mtl_texture *texture)
{
   mtl_retain(texture);
   mtl_release(ATT(descriptor)->texture);
   ATT(descriptor)->texture = texture;
}

void
mtl_render_pass_attachment_descriptor_set_level(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t level)
{
   ATT(descriptor)->level = level;
}

void
mtl_render_pass_attachment_descriptor_set_slice(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t slice)
{
   ATT(descriptor)->slice = slice;
}

void
mtl_render_pass_attachment_descriptor_set_load_action(
   mtl_render_pass_attachment_descriptor *descriptor,
   enum mtl_load_action action)
{
   ATT(descriptor)->load = action;
}

void
mtl_render_pass_attachment_descriptor_set_store_action(
   mtl_render_pass_attachment_descriptor *descriptor,
   enum mtl_store_action action)
{
   ATT(descriptor)->store = action;
}

void
mtl_render_pass_attachment_descriptor_set_clear_color(
   mtl_render_pass_attachment_descriptor *descriptor,
   struct mtl_clear_color clear_color)
{
   /* VkClearColorValue's 4 x 32 bits: KosmicKrisp hands floats and
    * integers as doubles; the encoder writes them raw by the texture's
    * format (integer clears went out as float bits) */
   for (unsigned i = 0; i < 4; i++) {
      float f = (float)clear_color.channel[i];
      memcpy(&ATT(descriptor)->clear[i], &f, 4);
      ATT(descriptor)->clear_d[i] = clear_color.channel[i];
   }
   ATT(descriptor)->clear_set = true;
   ATT(descriptor)->clear_color = true;
}

void
mtl_render_pass_attachment_descriptor_set_clear_depth(
   mtl_render_pass_attachment_descriptor *descriptor, double depth)
{
   float f = (float)depth;
   memcpy(&ATT(descriptor)->clear[0], &f, 4);
   ATT(descriptor)->clear_set = true;
}

void
mtl_render_pass_attachment_descriptor_set_clear_stencil(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t stencil)
{
   ATT(descriptor)->clear[0] = stencil;
   ATT(descriptor)->clear_set = true;
}

void
mtl_render_pass_attachment_descriptor_set_depth_resolve_filter(
   mtl_render_pass_attachment_descriptor *descriptor,
   enum mtl_depth_resolve_filter filter)
{
   ATT(descriptor)->resolve_filter = filter;
}

void
mtl_render_pass_attachment_descriptor_set_stencil_resolve_filter(
   mtl_render_pass_attachment_descriptor *descriptor,
   enum mtl_stencil_resolve_filter filter)
{
   ATT(descriptor)->resolve_filter = filter;
}

void
mtl_render_pass_attachment_descriptor_set_resolve_texture(
   mtl_render_pass_attachment_descriptor *descriptor,
   mtl_texture *resolve_texture)
{
   mtl_retain(resolve_texture);
   mtl_release(ATT(descriptor)->resolve);
   ATT(descriptor)->resolve = resolve_texture;
}

void
mtl_render_pass_attachment_descriptor_set_resolve_level(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t resolve_level)
{
   ATT(descriptor)->resolve_level = resolve_level;
}

void
mtl_render_pass_attachment_descriptor_set_resolve_slice(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t resolve_slice)
{
   ATT(descriptor)->resolve_slice = resolve_slice;
}

void
mtl_render_pass_attachment_descriptor_set_resolve_depth_plane(
   mtl_render_pass_attachment_descriptor *descriptor,
   uint32_t resolve_depth_plane)
{
   if (resolve_depth_plane)
      kosm_unsupported("a resolve depth plane");
}

void
mtl_render_pass_descriptor_set_render_target_array_length(
   mtl_render_pass_descriptor *descriptor, uint32_t length)
{
   ((struct kosm_render_pass_descriptor *)descriptor)->layers = length;
}

void
mtl_render_pass_descriptor_set_render_target_width(
   mtl_render_pass_descriptor *descriptor, uint32_t width)
{
   ((struct kosm_render_pass_descriptor *)descriptor)->width = width;
}

void
mtl_render_pass_descriptor_set_render_target_height(
   mtl_render_pass_descriptor *descriptor, uint32_t height)
{
   ((struct kosm_render_pass_descriptor *)descriptor)->height = height;
}

void
mtl_render_pass_descriptor_set_default_raster_sample_count(
   mtl_render_pass_descriptor *descriptor, uint32_t sample_count)
{
   ((struct kosm_render_pass_descriptor *)descriptor)->samples = sample_count;
}

void
mtl_render_pass_descriptor_set_sample_positions(
   mtl_render_pass_descriptor *descriptor,
   const struct mtl_sample_position *positions, uint32_t count)
{
   struct kosm_render_pass_descriptor *d = descriptor;
   d->positions = MIN2(count, 31);
   for (uint32_t i = 0; i < d->positions; i++) {
      d->position[i][0] = positions[i].x;
      d->position[i][1] = positions[i].y;
   }
}

void
mtl_render_pass_descriptor_set_visibility_buffer(
   mtl_render_pass_descriptor *descriptor, mtl_buffer *visibility_buffer)
{
   struct kosm_render_pass_descriptor *d = descriptor;
   mtl_retain(visibility_buffer);
   mtl_release(d->visibility);
   d->visibility = visibility_buffer;
}

/* --- depth-stencil: a device-wide cache of states (PROTOCOL.md 2) -------- */

mtl_stencil_descriptor *
mtl_new_stencil_descriptor(void)
{
   struct kosm_stencil_descriptor *d =
      kosm_object_new(sizeof(*d), KOSM_T_STENCIL_DESCRIPTOR, NULL);
   if (d) {
      d->face.compare = 7; /* VK_COMPARE_OP_ALWAYS, Metal's default */
      d->face.read_mask = d->face.write_mask = 0xff;
   }
   return d;
}

#define SF(d) (&((struct kosm_stencil_descriptor *)(d))->face)

void
mtl_stencil_descriptor_set_stencil_failure_operation(
   mtl_stencil_descriptor *descriptor, enum VkStencilOp op)
{
   SF(descriptor)->fail = (uint8_t)op;
}

void
mtl_stencil_descriptor_set_depth_failure_operation(
   mtl_stencil_descriptor *descriptor, enum VkStencilOp op)
{
   SF(descriptor)->depth_fail = (uint8_t)op;
}

void
mtl_stencil_descriptor_set_depth_stencil_pass_operation(
   mtl_stencil_descriptor *descriptor, enum VkStencilOp op)
{
   SF(descriptor)->pass = (uint8_t)op;
}

void
mtl_stencil_descriptor_set_stencil_compare_function(
   mtl_stencil_descriptor *descriptor, enum VkCompareOp op)
{
   SF(descriptor)->compare = (uint8_t)op;
}

void
mtl_stencil_descriptor_set_read_mask(mtl_stencil_descriptor *descriptor,
                                     uint32_t mask)
{
   SF(descriptor)->read_mask = (uint8_t)mask;
}

void
mtl_stencil_descriptor_set_write_mask(mtl_stencil_descriptor *descriptor,
                                      uint32_t mask)
{
   SF(descriptor)->write_mask = (uint8_t)mask;
}

mtl_depth_stencil_descriptor *
mtl_new_depth_stencil_descriptor(void)
{
   struct kosm_depth_stencil_descriptor *d =
      kosm_object_new(sizeof(*d), KOSM_T_DEPTH_STENCIL_DESCRIPTOR, NULL);
   if (d)
      d->rec.depth_compare = 7; /* ALWAYS, Metal's default */
   return d;
}

#define DSD(d) ((struct kosm_depth_stencil_descriptor *)(d))

void
mtl_depth_stencil_descriptor_set_depth_compare_function(
   mtl_depth_stencil_descriptor *descriptor, enum VkCompareOp op)
{
   DSD(descriptor)->rec.depth_compare = (uint8_t)op;
}

void
mtl_depth_stencil_descriptor_set_depth_write_enabled(
   mtl_depth_stencil_descriptor *descriptor, bool enable_write)
{
   DSD(descriptor)->rec.depth_write = enable_write;
}

void
mtl_depth_stencil_descriptor_set_back_face_stencil(
   mtl_depth_stencil_descriptor *descriptor,
   mtl_stencil_descriptor *stencil_descriptor)
{
   if (stencil_descriptor) {
      DSD(descriptor)->rec.back = *SF(stencil_descriptor);
      DSD(descriptor)->faces |= 2;
   } else {
      memset(&DSD(descriptor)->rec.back, 0, sizeof(struct kosm_stencil_face));
      DSD(descriptor)->faces &= ~2u;
   }
}

void
mtl_depth_stencil_descriptor_set_front_face_stencil(
   mtl_depth_stencil_descriptor *descriptor,
   mtl_stencil_descriptor *stencil_descriptor)
{
   if (stencil_descriptor) {
      DSD(descriptor)->rec.front = *SF(stencil_descriptor);
      DSD(descriptor)->faces |= 1;
   } else {
      memset(&DSD(descriptor)->rec.front, 0, sizeof(struct kosm_stencil_face));
      DSD(descriptor)->faces &= ~1u;
   }
}

/* The cache's key: the record with id 0 and the faces in hdr. */
static uint32_t
ds_hash(const void *key)
{
   return (uint32_t)XXH64(key, sizeof(struct kosm_create_depth_stencil), 0);
}

static bool
ds_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct kosm_create_depth_stencil)) == 0;
}

mtl_depth_stencil_state *
mtl_new_depth_stencil_state(mtl_device *device,
                            mtl_depth_stencil_descriptor *descriptor)
{
   struct kosm_device *dev = device;
   struct kosm_create_depth_stencil key = DSD(descriptor)->rec;
   key.hdr = KOSM_HDR(KOSM_OP_CREATE_DEPTH_STENCIL,
                     KOSM_WORDS(struct kosm_create_depth_stencil),
                     DSD(descriptor)->faces);
   key.id = 0;
   memset(key.pad, 0, sizeof(key.pad));
   memset(key.front.pad, 0, sizeof(key.front.pad));
   memset(key.back.pad, 0, sizeof(key.back.pad));

   pthread_mutex_lock(&dev->ds_lock);
   if (!dev->ds_cache)
      dev->ds_cache = _mesa_hash_table_create(NULL, ds_hash, ds_equal);
   struct hash_entry *e = _mesa_hash_table_search(dev->ds_cache, &key);
   if (e) {
      void *state = mtl_retain(e->data);
      pthread_mutex_unlock(&dev->ds_lock);
      return state;
   }
   struct kosm_named *s = named_new(dev, KOSM_T_DEPTH_STENCIL, sizeof(*s));
   struct kosm_create_depth_stencil *stored = malloc(sizeof(*stored));
   if (!s || !stored) {
      pthread_mutex_unlock(&dev->ds_lock);
      free(s);
      free(stored);
      return NULL;
   }
   *stored = key;
   /* the cache keeps a reference: a cached state is never destroyed */
   _mesa_hash_table_insert(dev->ds_cache, stored, mtl_retain(s));
   /* written before another thread can take the state from the cache */
   key.id = s->h.id;
   kosm_ring_write(dev, &key, sizeof(key), false);
   pthread_mutex_unlock(&dev->ds_lock);
   return s;
}
