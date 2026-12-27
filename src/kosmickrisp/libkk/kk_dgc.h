/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_DGC_H
#define KK_DGC_H

#include "compiler/libcl/libcl.h"

/* Push constants have 64 words, each written once (kk_dgc_layout.h) */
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

#ifdef __OPENCL_VERSION__
/* Takes size_B bytes from the heap, 16 byte aligned: the offset, or
 * LIBKK_DGC_NONE if they do not fit. heap->bottom moves only by what is given
 * out. If a request added first and took back later, many at once that are too
 * large would carry it past 2^32, into memory that is in use, and keep small
 * ones out. A try fails only when another one was served, and a batch has 512
 * of them; the bound is there so that it ends whatever happens. */
static inline uint
libkk_dgc_heap_take(global struct poly_heap *heap, uint size_B)
{
   volatile global uint *bottom = (volatile global uint *)&heap->bottom;
   uint old = *bottom;
   for (uint tries = 0; tries < 4096; ++tries) {
      if (old >= heap->size)
         return LIBKK_DGC_NONE;
      uint offs = (old + 15) & ~15u;
      if (offs >= heap->size || size_B > heap->size - offs)
         return LIBKK_DGC_NONE;
      uint seen = atomic_cmpxchg(bottom, old, offs + size_B);
      if (seen == old)
         return offs;
      old = seen;
   }
   return LIBKK_DGC_NONE;
}
#endif

#endif /* KK_DGC_H */
