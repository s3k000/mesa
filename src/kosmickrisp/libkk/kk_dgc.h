/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_DGC_H
#define KK_DGC_H

#include "compiler/libcl/libcl.h"

/* One push constant word costs at least a token, and there are 64 of them */
#define LIBKK_DGC_MAX_PUSH    64
#define LIBKK_DGC_MAX_ATTRIBS 32
#define LIBKK_DGC_MAX_VBUFS   32
#define LIBKK_DGC_NONE        0xffffffffu

struct libkk_dgc_push {
   uint32_t src_el;
   uint32_t dst_el;
   uint32_t count_el;
};

/* A vertex attribute whose buffer comes from the stream */
struct libkk_dgc_attrib {
   uint32_t src_el;
   uint32_t offset_B;
   uint32_t size_B;
   uint32_t base_el;
   uint32_t clamp_el;
};

struct libkk_dgc_stride {
   uint32_t src_el;
   uint32_t dst_el;
};

/* What each sequence of vkCmdExecuteGeneratedCommandsEXT changes. "src" counts
 * words of the application's stream, "dst" words of the root table. */
struct libkk_dgc_info {
   DEVICE(uint32_t) stream;
   DEVICE(uint32_t) base_root;
   DEVICE(uint32_t) roots;
   DEVICE(uint32_t) draws;
   DEVICE(uint32_t) count;     /* 0: every sequence runs */
   DEVICE(uint32_t) predicate; /* 0: no conditional rendering */

   uint32_t predicate_inverted;
   uint32_t first_sequence;
   uint32_t stream_stride_el;
   uint32_t root_stride_el;
   uint32_t draw_src_el;
   uint32_t draw_size_el;
   uint32_t sequence_index_dst_el;

   uint32_t push_count;
   uint32_t attrib_count;
   uint32_t stride_count;

   struct libkk_dgc_push push[LIBKK_DGC_MAX_PUSH];
   struct libkk_dgc_attrib attribs[LIBKK_DGC_MAX_ATTRIBS];
   struct libkk_dgc_stride strides[LIBKK_DGC_MAX_VBUFS];
};

#endif /* KK_DGC_H */
