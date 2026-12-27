/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef MTL_ENCODER_H
#define MTL_ENCODER_H 1

#include "mtl_types.h"

#include <stdbool.h>
#include <stdint.h>

/* Common encoder utils */
void mtl_end_encoding(void *encoder);
void mtl_barrier_after_stages(void *encoder, enum mtl_stages after_stages,
                              enum mtl_stages before_queue_stages,
                              enum mtl_visibility_options visibility);
void mtl_barrier_after_encoder_stages(void *encoder,
                                      enum mtl_stages after_stages,
                                      enum mtl_stages before_stages,
                                      enum mtl_visibility_options visibility);

void mtl_barrier_after_queue_stages(void *encoder,
                                    enum mtl_stages after_queue_stages,
                                    enum mtl_stages before_stages,
                                    enum mtl_visibility_options visibility);

void mtl_update_fence(void *encoder, mtl_fence *fence,
                      enum mtl_stages after_stages);

void mtl_wait_for_fence(void *encoder, mtl_fence *fence,
                        enum mtl_stages before_stages);

void mtl_encoder_set_label(void *encoder, const char *label);

void mtl_encoder_insert_debug_signpost(void *encoder, const char *label);

void mtl_encoder_push_debug_group(void *encoder, const char *label);

void mtl_encoder_pop_debug_group(void *encoder);

/* MTLComputeEncoder */
mtl_compute_encoder *
mtl_new_compute_command_encoder(mtl_command_buffer *cmd_buffer);

void mtl_copy_from_buffer_to_buffer(mtl_compute_encoder *encoder,
                                    mtl_buffer *src_buf, size_t src_offset,
                                    mtl_buffer *dst_buf, size_t dst_offset,
                                    size_t size);

void mtl_copy_from_buffer_to_texture(mtl_compute_encoder *encoder,
                                     struct mtl_buffer_image_copy *data);

void mtl_copy_from_texture_to_buffer(mtl_compute_encoder *encoder,
                                     struct mtl_buffer_image_copy *data);

void mtl_copy_from_texture_to_texture(
   mtl_compute_encoder *encoder, mtl_texture *src_tex_handle, size_t src_slice,
   size_t src_level, struct mtl_origin src_origin, struct mtl_size src_size,
   mtl_texture *dst_tex_handle, size_t dst_slice, size_t dst_level,
   struct mtl_origin dst_origin);

void mtl_compute_set_pipeline_state(mtl_compute_encoder *encoder,
                                    mtl_compute_pipeline_state *state_handle);

void mtl_compute_set_argument_table(mtl_compute_encoder *encoder,
                                    mtl_argument_table *table);

void mtl_set_threadgroup_memory_length(mtl_compute_encoder *encoder,
                                       uint32_t length, uint32_t index);

void mtl_dispatch_threads(mtl_compute_encoder *encoder,
                          struct mtl_size grid_size,
                          struct mtl_size local_size);

void mtl_dispatch_threadgroups_with_indirect_buffer(
   mtl_compute_encoder *encoder, uint64_t addr, struct mtl_size local_size);

void mtl_dispatch_threads_with_indirect_buffer(mtl_compute_encoder *encoder,
                                               uint64_t addr);

enum mtl_stages mtl_compute_used_stages(mtl_compute_encoder *encoder);

/* MTLRenderEncoder */
mtl_render_encoder *mtl_new_render_command_encoder_with_descriptor(
   mtl_command_buffer *command_buffer, mtl_render_pass_descriptor *descriptor);

void mtl_set_viewports(mtl_render_encoder *encoder,
                       struct mtl_viewport *viewports, uint32_t count);

void mtl_set_scissor_rects(mtl_render_encoder *encoder,
                           struct mtl_scissor_rect *scissor_rects,
                           uint32_t count);

void mtl_render_set_pipeline_state(mtl_render_encoder *encoder,
                                   mtl_render_pipeline_state *pipeline);

void mtl_set_depth_stencil_state(mtl_render_encoder *encoder,
                                 mtl_depth_stencil_state *state);

void mtl_set_stencil_references(mtl_render_encoder *encoder, uint32_t front,
                                uint32_t back);

void mtl_set_front_face_winding(mtl_render_encoder *encoder,
                                enum mtl_winding winding);

void mtl_set_cull_mode(mtl_render_encoder *encoder, enum mtl_cull_mode mode);

void mtl_set_triangle_fill_mode(mtl_render_encoder *encoder,
                                enum mtl_triangle_fill_mode mode);

void mtl_set_visibility_result_mode(mtl_render_encoder *encoder,
                                    enum mtl_visibility_result_mode mode,
                                    size_t offset);
/* The buffer the visibility modes set from now on write into, in place of
 * the pass's visibility buffer: a page of the device's table of occlusion
 * queries, which lives as long as the device. A pass is cut where its
 * queries go on in another. Only the PVG bridge. */
void mtl_set_visibility_result_buffer(mtl_render_encoder *encoder,
                                      mtl_buffer *buffer);

void mtl_set_depth_bias(mtl_render_encoder *encoder, float depth_bias,
                        float slope_scale, float clamp);

void mtl_set_depth_clip_mode(mtl_render_encoder *encoder,
                             enum mtl_depth_clip_mode mode);

void mtl_set_depth_test_bounds(mtl_render_encoder *encoder, float min,
                               float max);

void mtl_set_vertex_amplification_count(mtl_render_encoder *encoder,
                                        uint32_t *layer_ids, uint32_t id_count);

void mtl_render_set_argument_table(mtl_render_encoder *encoder,
                                   mtl_argument_table *table,
                                   enum mtl_render_stages stages);

/* Kosmodrom: a compute dispatch that runs before the render encoder that is
 * open, which goes on. `root` is binding 0 of `table` for the dispatch. The
 * block it runs in waits for all that came before and makes its writes
 * visible to all that follows.
 * False when it cannot: the caller ends the render encoder as before. */
bool kosm_hoist_dispatch(mtl_render_encoder *encoder, mtl_argument_table *table,
                         uint64_t root, mtl_compute_pipeline_state *pipeline,
                         struct mtl_size grid, struct mtl_size local);

/* A compute encoder whose work runs before the open render encoder, which stays
 * open. For the work that a draw needs before its vertices, when nothing in the
 * pass before the draw may write what it reads. It takes pipelines, dispatches and
 * barriers, and has the addresses that the table has at each dispatch.
 *
 * The draws of a pass share the block it runs in. A barrier between dispatches
 * begins the next layer, and the first layers of all draws run together, then the
 * second ones. `after_count`: a dispatch of kosm_hoist_dispatch for this draw
 * goes first. NULL when it cannot be, or with no room for `most` dispatches. */
mtl_compute_encoder *kosm_prep_begin(mtl_render_encoder *encoder,
                                     mtl_argument_table *table, uint32_t most,
                                     bool after_count);
/* Binding 0 for the next dispatches in place of the table's, 0 for that again */
void kosm_prep_root(mtl_compute_encoder *prep, uint64_t root);
/* The next draw goes on from this layer, or behind the last fence. */
uint32_t kosm_prep_layer(mtl_compute_encoder *prep);
void kosm_prep_next_draw(mtl_compute_encoder *prep, uint32_t layer);
/* All later work of the pass comes behind what this draw has written so far. */
void kosm_prep_fence(mtl_compute_encoder *prep);
bool kosm_multi_draw_indirect(mtl_render_encoder *encoder,
                              enum mtl_primitive_type primitive_type,
                              bool indexed, enum mtl_index_type index_type,
                              uint64_t index_addr, uint64_t index_bytes,
                              uint64_t args_addr, uint64_t count_addr,
                              uint32_t stride, uint32_t max_count);
bool kosm_multi_draw_needs_split(mtl_render_encoder *encoder,
                                 uint32_t max_count);
void kosm_mesh_range(mtl_command_buffer *cmd, uint64_t count);
void kosm_mesh_next(mtl_command_buffer *cmd);
void kosm_draw_mesh(mtl_render_encoder *encoder, const uint32_t grid[3],
                    const uint32_t object_tg[3], const uint32_t mesh_tg[3]);
void kosm_draw_mesh_indirect(mtl_render_encoder *encoder, uint64_t address,
                             const uint32_t object_tg[3], const uint32_t mesh_tg[3]);
void mtl_draw_primitives(mtl_render_encoder *encoder,
                         enum mtl_primitive_type primitve_type,
                         uint32_t vertexStart, uint32_t vertexCount,
                         uint32_t instanceCount, uint32_t baseInstance);

void mtl_draw_indexed_primitives(
   mtl_render_encoder *encoder, enum mtl_primitive_type primitve_type,
   uint32_t index_count, enum mtl_index_type index_type, uint64_t index_addr,
   uint64_t index_buffer_length, uint32_t instance_count, int32_t base_vertex,
   uint32_t base_instance);

void mtl_draw_primitives_indirect(mtl_render_encoder *encoder,
                                  enum mtl_primitive_type primitve_type,
                                  uint64_t addr);

void mtl_draw_indexed_primitives_indirect(mtl_render_encoder *encoder,
                                          enum mtl_primitive_type primitve_type,
                                          enum mtl_index_type index_type,
                                          uint64_t index_addr,
                                          uint64_t index_buffer_length,
                                          uint64_t addr);

/* A precise time is that of the end of all work before it in the encoder,
 * which it waits for. Others cost next to nothing and may be out of order. */
void mtl_compute_write_timestamp(mtl_compute_encoder *encoder,
                                 mtl_counter_heap *heap, uint32_t index,
                                 bool precise);

void mtl_render_write_timestamp(mtl_render_encoder *encoder,
                                enum mtl_render_stages stage,
                                mtl_counter_heap *heap, uint32_t index);

void mtl_render_set_color_store_action(mtl_render_encoder *encoder,
                                       enum mtl_store_action action,
                                       uint32_t index);

void mtl_render_set_depth_store_action(mtl_render_encoder *encoder,
                                       enum mtl_store_action action);

void mtl_render_set_stencil_store_action(mtl_render_encoder *encoder,
                                         enum mtl_store_action action);

#endif /* MTL_ENCODER_H */
