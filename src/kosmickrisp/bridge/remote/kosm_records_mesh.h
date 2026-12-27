/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom records from protocol 1.10 on: mesh pipelines and draws, counter heaps,
 * logic operations, multi draws, video import and the first version of acceleration
 * structures. The second version is in kosm_records.h, out of which this was split, and
 * which includes this file, so that every wire header stays under 1,000 lines.
 */

#ifndef KOSM_RECORDS_MESH_H
#define KOSM_RECORDS_MESH_H 1

#include "kosm_records.h"

/* ------------------------------------------------------------------------
 * Protocol 1.10 additions: mesh/object render pipelines & draws, counter heaps
 * and hardware GPU timestamps.
 * ------------------------------------------------------------------------ */

/* arg = buffer binding; scene must be a built TLAS. */
struct kosm_s_bind_as {
   uint32_t hdr, table, scene;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_bind_as) == 12, "bind as");

/* QUERY and BUILD arg = shape. CREATE arg = 0. The value in token_slot
 * identifies this allocation in prepared instances, even across ID reuse.
 * The object ID slot holds its Metal resource ID for shader descriptors. */
#define KOSM_AS_TRIANGLES 0u
#define KOSM_AS_INSTANCES 1u
#define KOSM_AS_BOXES 2u
#define KOSM_AS_MAX_COUNT 65535u
#define KOSM_AS_INACTIVE UINT64_MAX
struct kosm_query_geometry_sizes {
   uint32_t hdr, slot, serial, count;
};
struct kosm_create_as_storage {
   uint32_t hdr, id, serial, bytes, token_slot;
};
struct kosm_s_build_geometry {
   uint32_t hdr, id, count, opaque;
   struct kosm_u64 input, scratch;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_query_geometry_sizes) == 16, "query geometry sizes");
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_as_storage) == 20, "AS storage");
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_build_geometry) == 32, "build geometry");

static inline uint32_t
kosm_as_stride(uint32_t shape)
{
   return shape == KOSM_AS_INSTANCES ? 72 : shape == KOSM_AS_BOXES ? 24 : 36;
}

/* KOSM_OP_CREATE_COUNTER_HEAP (0x0b), arg = 0 (MTL4CounterHeapTypeTimestamp) */
struct kosm_create_counter_heap {
   uint32_t hdr;
   uint32_t id;
   uint32_t count;            /* entries (1..65536) */
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_counter_heap) == 16, "create counter heap");

/* KOSM_OP_S_RENDER_TIMESTAMP (0x64): arg bits 0..4 MTLRenderStages, bit 8 granularity.
 * KOSM_OP_S_COMPUTE_TIMESTAMP (0x79): arg bit 8 granularity (0 relaxed, 1 precise).
 * KOSM_OP_S_CB_TIMESTAMP (0x8b): arg 0. */
struct kosm_s_timestamp {
   uint32_t hdr;
   uint32_t heap;             /* KH_COUNTER_HEAP id */
   uint32_t index;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_timestamp) == 12, "s timestamp");

/* KOSM_OP_S_RESOLVE_COUNTERS (0x49): command-buffer level (s->enc == NULL), arg 0 */
struct kosm_s_resolve_counters {
   uint32_t hdr;
   uint32_t heap;             /* KH_COUNTER_HEAP id */
   uint32_t start;
   uint32_t count;
   struct kosm_u64 dst_address;
   struct kosm_u64 dst_length;
   uint32_t wait_fence;       /* KH_FENCE id, 0 none */
   uint32_t update_fence;     /* KH_FENCE id, 0 none */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_resolve_counters) == 40, "s resolve counters");

/* KOSM_OP_CREATE_MESH_PIPELINE (0x88): built asynchronously like render pipelines.
 * arg bit 0: use blend[i].pad & 0xf as write_mask; bit 1: object_tg_mult;
 * bit 2: mesh_tg_mult; bit 3: alpha_to_coverage.
 * Bits 4..8 use the common KOSM_PL_LOGIC_* encoding above. */
struct kosm_create_mesh_pipeline {
   uint32_t hdr;
   uint32_t id;
   uint32_t object_fn;        /* KH_FUNCTION id (Object), 0 none */
   uint32_t mesh_fn;          /* KH_FUNCTION id (Mesh) */
   uint32_t fragment_fn;      /* KH_FUNCTION id (Fragment), 0 none */
   uint16_t payload_bytes;
   uint8_t raster_samples;
   uint8_t rasterization;     /* 0 off */
   uint8_t max_amplification;
   uint8_t logic_depth, logic_stencil; /* split Metal formats, zero without logic */
   uint8_t pad;
   uint16_t color_format[KOSM_MAX_COLOR];
   struct kosm_blend blend[KOSM_MAX_COLOR];
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_mesh_pipeline) == 108, "cmp");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_mesh_pipeline, logic_depth) == 25, "cmp logic_depth");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_mesh_pipeline, logic_stencil) == 26, "cmp logic_stencil");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_mesh_pipeline, pad) == 27, "cmp pad");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_mesh_pipeline, color_format) == 28, "cmp color_format");

/* KOSM_OP_S_DRAW_MESH (0x89), arg 0 */
struct kosm_s_draw_mesh {
   uint32_t hdr;
   uint32_t grid[3];
   uint32_t object_tg[3];
   uint32_t mesh_tg[3];
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_draw_mesh) == 40, "s draw mesh");

/* KOSM_OP_S_DRAW_MESH_INDIRECT (0x8a), arg 0 */
struct kosm_s_draw_mesh_indirect {
   uint32_t hdr;
   struct kosm_u64 indirect;  /* GPU address of MTLDispatchThreadgroupsIndirectArguments */
   uint32_t object_tg[3];
   uint32_t mesh_tg[3];
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_draw_mesh_indirect) == 36, "s draw mesh indirect");

/* A GPU-produced uint32_t in mapped storage. A range cannot nest and
 * includes one potentially empty indirect mesh batch even for count 0. */
struct kosm_s_mesh_range {
   uint32_t hdr;
   struct kosm_u64 count;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_mesh_range) == 12, "s mesh range");

/* KOSM_OP_S_MULTI_PREPARE (0x8e, KOSM_FEATURE_MULTI_DRAW), in a compute
 * encoder, arg = slot, below KOSM_MULTI_SLOTS. The GPU reads the arguments of
 * max_count draws of one kind and builds them for one S_MULTI_DRAW with that
 * slot, in a later render encoder of the same commit. Command i's arguments
 * are at args + i * stride, laid out as for S_DRAW_INDIRECT or
 * S_DRAW_INDEXED_INDIRECT. With a count address only the first
 * *count - first commands draw, at most max_count; first is what came before
 * args in the application's list when it was cut into several records. An
 * indexed draw reads no index past index_length. The encoder's pipeline is
 * unset after.
 * The arguments and the count are read in the encoder's dispatch stage: the
 * guest orders the record behind what writes them, as it would a dispatch.
 * A slot prepared again before its draw has only the new draws. */
#define KOSM_MULTI_SLOTS       1024u
#define KOSM_MULTI_COUNT_MOST  (1u << 18) /* max_count of one record */
#define KOSM_MULTI_COMMIT_MOST (1u << 20) /* max_count summed over a commit's
                                             slots waiting for their draw */
#define KOSM_MULTI_STRIDE_MOST 4096u
/* flags: KOSM_DRAW_ARG(primitive, index type, 0) and */
#define KOSM_MULTI_INDEXED     (1u << 4)
struct kosm_s_multi_prepare {
   uint32_t hdr;
   uint32_t flags;
   struct kosm_u64 args;
   struct kosm_u64 count;         /* 0: max_count commands */
   uint32_t stride;               /* bytes, a multiple of 4 */
   uint32_t max_count;
   uint32_t first;                /* 0 without a count address */
   uint32_t pad;
   struct kosm_u64 index_address; /* 0 without KOSM_MULTI_INDEXED, as the length */
   struct kosm_u64 index_length;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_multi_prepare) == 56, "s multi prepare");

/* KOSM_OP_S_MULTI_DRAW (0x8f), header alone, arg = slot: the prepared draws in
 * order, with the encoder's pipeline (KOSM_PL_MULTI_DRAW), tables and state.
 * The slot is empty afterwards. */

/* KOSM_OP_VDEC_IMPORT (0x97): arg = plane (KOSM_VDEC_PLANE_Y / UV / BGRA).
 * Imports a zero-copy decoded video IOSurface plane bound in the helper as a
 * read-only KH_TEXTURE object and writes its Metal resource ID into values[id]. */
struct kosm_vdec_import {
   uint32_t hdr;
   uint32_t id;               /* KH_TEXTURE object id */
   uint32_t serial;           /* value slot serial */
   uint32_t surface_id;       /* KOSM_SURFACE_OWN | (KOSM_VDEC_SURFACE_BASE + slot) */
   uint32_t flags;            /* reserved, must be 0 */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_vdec_import) == 20, "vdec import");

#endif /* KOSM_RECORDS_MESH_H */
