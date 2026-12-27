/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef MTL_COMPILER_H
#define MTL_COMPILER_H 1

#include "mtl_types.h"

#include <inttypes.h>
#include <stdbool.h>

/* Bridge enums */
enum mtl_pixel_format;

/* Compiler */
mtl_compiler *mtl_new_compiler(mtl_device *device);

/* Library */
mtl_library *
mtl_new_library(mtl_compiler *compiler, const char *src,
                enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns);
/* A library from a Metal library file's bytes, as src/air writes one. */
mtl_library *mtl_new_library_with_data(mtl_compiler *compiler,
                                       const void *data, size_t size);
mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library,
                                    const char *entry_point);

/* Compute pipeline */
mtl_compute_pipeline_state *
mtl_new_compute_pipeline_state(mtl_compiler *compiler,
                               mtl_function_descriptor *function,
                               uint64_t max_total_threads_per_threadgroup);

/* Render pipeline descriptor */
mtl_render_pipeline_descriptor *mtl_new_render_pipeline_descriptor(void);

void mtl_render_pipeline_descriptor_set_vertex_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader);

void mtl_render_pipeline_descriptor_set_fragment_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader);

void mtl_render_pipeline_descriptor_set_input_primitive_topology(
   mtl_render_pipeline_descriptor *descriptor,
   enum mtl_primitive_topology_class topology_class);

void mtl_render_pipeline_descriptor_set_color_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index,
   enum mtl_pixel_format format);
/* Blending done by the pipeline, with Metal's MTLBlendFactor and
 * MTLBlendOperation values, for an attachment whose write mask is all four
 * channels. Only the bridge of the Linux guest; KosmicKrisp elsewhere blends
 * in the fragment shader. */
void mtl_render_pipeline_descriptor_set_color_attachment_blend(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index,
   uint32_t source_rgb, uint32_t destination_rgb, uint32_t rgb_operation,
   uint32_t source_alpha, uint32_t destination_alpha,
   uint32_t alpha_operation);

/* The formats of the pass's depth and stencil attachments. Metal 4's
 * descriptor has none; the wire's has them. */
void mtl_render_pipeline_descriptor_set_depth_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, enum mtl_pixel_format format);
void mtl_render_pipeline_descriptor_set_stencil_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, enum mtl_pixel_format format);

void mtl_render_pipeline_descriptor_set_raster_sample_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t sample_count);

void mtl_render_pipeline_descriptor_set_rasterization_enabled(
   mtl_render_pipeline_descriptor *descriptor, bool enabled);

void mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t count);

/* Kosmodrom protocol 1.10, mesh pipeline with an optional object function. */
/* MTLColorWriteMask of a colour, all without it; for
 * kosm_device_supports_write_masks(). */
void
kosm_render_pipeline_descriptor_set_write_mask(mtl_render_pipeline_descriptor *descriptor,
                                               uint8_t index, uint8_t mask);

mtl_render_pipeline_state *
kosm_new_mesh_pipeline(mtl_compiler *compiler,
                       mtl_render_pipeline_descriptor *desc,
                       mtl_function_descriptor *object,
                       mtl_function_descriptor *mesh, uint32_t payload_bytes);

/* Render pipeline */
mtl_render_pipeline_state *
mtl_new_render_pipeline(mtl_compiler *compiler,
                        mtl_render_pass_descriptor *descriptor);

#endif /* MTL_COMPILER_H */
