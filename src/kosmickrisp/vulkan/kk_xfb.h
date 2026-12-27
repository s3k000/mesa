/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_XFB_H
#define KK_XFB_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "compiler/shader_enums.h"

struct kk_device;
struct nir_shader;
struct nir_shader_compiler_options;
struct poly_gs_info;

/* Kernels built in the driver (kk_nir_xfb.c), each dispatched with its
 * arguments at the argument table's slot 0, as libkk's are. */
enum kk_xfb_kernel {
   KK_XFB_KERNEL_COPY,
   KK_XFB_KERNEL_PREFIX_SUM,
   KK_XFB_KERNEL_SETUP,
   KK_KERNEL_PAIR_MESH_GRID,
   KK_KERNEL_MESH_BATCHES,
   KK_KERNEL_STATISTICS,
   KK_XFB_KERNEL_NUM,
};

/* One thread for each entry: *dst = max(*src - sub, 0) / div, 32 bits. The
 * counters copied between the application's counter buffers and the
 * driver's, and the vertex count of vkCmdDrawIndirectByteCountEXT. */
struct kk_xfb_copy_args {
   uint64_t dst[4];
   uint64_t src[4];
   uint32_t sub[4];
   uint32_t div[4];
};

struct kk_mesh_batches_args {
   uint64_t dst, src;
   uint32_t capacity;
   uint32_t streamed;
   uint64_t batch_start;
   uint64_t tile_base;
   uint32_t tiles;
   uint32_t tile_groups;
};

struct kk_pair_mesh_args {
   uint64_t dst, src, stride;
};

struct kk_stat_args {
   uint64_t draws, indices, index_count;
   uint64_t vertices, primitives, patches, clip_in, clip_out;
   uint32_t stride, prefix, step, index_bytes, restart;
};

struct kk_xfb_sum_args {
   /* struct poly_geometry_params */
   uint64_t params[1];
   uint32_t words[1];
};

struct kk_xfb_setup_args {
   /* struct poly_geometry_params */
   uint64_t params[1];
   /* struct poly_heap */
   uint64_t heap[1];
   /* Six words: the threads of the capture pass and its threadgroup */
   uint64_t grid[1];
   uint32_t alloc_counts[1];
};

void kk_nir_strip_side_effects(struct nir_shader *nir);
void kk_nir_gather_inputs_read(struct nir_shader *fs,
                               uint8_t read[NUM_TOTAL_VARYING_SLOTS]);
void kk_nir_trim_outputs_to_inputs(
   struct nir_shader *rast, const uint8_t read[NUM_TOTAL_VARYING_SLOTS]);
void kk_nir_gs_rast_to_capture(struct nir_shader *nir,
                               const struct poly_gs_info *info);
void kk_nir_optimize_pre_gs(struct nir_shader *nir);
struct nir_shader *
kk_nir_passthrough_gs(struct nir_shader *last, enum mesa_prim prim, bool primitive_id,
                      const struct nir_shader_compiler_options *options);
struct nir_shader *
kk_nir_xfb_kernel(enum kk_xfb_kernel kernel,
                  const struct nir_shader_compiler_options *options);

/* The kernel's pipeline, made on its first use; NULL if it can't be. */
mtl_compute_pipeline_state *kk_device_xfb_kernel(struct kk_device *dev,
                                                 enum kk_xfb_kernel kernel);

#endif /* KK_XFB_H */
