/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl_vk.h"

#include "poly/geometry.h"

#include "kk_dgc.h"

/*
 * Device generated commands. Metal takes no root table from the GPU's own
 * command stream here, so the CPU records every sequence that may run and
 * this kernel writes what each reads: its root table, a copy of the bound one
 * with the stream's values in it, and its indirect command, empty for a
 * sequence that does not run.
 */
KERNEL(32)
libkk_dgc_sequences(constant struct libkk_dgc_info *info)
{
   uint i = cl_global_id.x;
   uint sequence = info->first_sequence + i;
   global uint32_t *draw = info->draws + (ulong)i * info->draw_size_el;

   bool enabled = !info->count || sequence < *info->count;
   if (info->predicate)
      enabled &= (*info->predicate != 0) != (info->predicate_inverted != 0);

   if (!enabled) {
      for (uint w = 0; w < info->draw_size_el; ++w)
         draw[w] = 0;
   }

   /* An empty command may still reach a kernel that reads the root table */
   global uint32_t *root = info->roots + (ulong)i * info->root_stride_el;
   for (uint w = 0; w < info->root_stride_el; ++w)
      root[w] = info->base_root[w];

   /* The application need not have written the stream past the count */
   if (!enabled)
      return;

   global const uint32_t *stream =
      info->stream + (ulong)sequence * info->stream_stride_el;

   for (uint w = 0; w < info->draw_size_el; ++w)
      draw[w] = stream[info->draw_src_el + w];

   for (uint p = 0; p < info->push_count; ++p) {
      constant struct libkk_dgc_push *push = &info->push[p];
      for (uint w = 0; w < push->count_el; ++w)
         root[push->dst_el + w] = stream[push->src_el + w];
   }

   if (info->sequence_index_dst_el != LIBKK_DGC_NONE)
      root[info->sequence_index_dst_el] = sequence;

   /* VkBindVertexBufferIndirectCommandEXT: address, size, stride. The clamp
    * is kk_calculate_vbo_clamp's. */
   for (uint a = 0; a < info->attrib_count; ++a) {
      constant struct libkk_dgc_attrib *attrib = &info->attribs[a];
      global const uint32_t *vb = stream + attrib->src_el;
      ulong base = upsample(vb[1], vb[0]);
      uint last_B = attrib->offset_B + attrib->size_B;
      uint clamp_el = 0;

      if (base && vb[2] >= last_B) {
         base += attrib->offset_B;
         clamp_el = vb[3] ? (vb[2] - last_B) / vb[3] : 0xffffffffu;
      } else {
         base = 0;
      }

      root[attrib->base_el] = (uint)base;
      root[attrib->base_el + 1] = (uint)(base >> 32);
      root[attrib->clamp_el] = clamp_el;
   }

   for (uint s = 0; s < info->stride_count; ++s)
      root[info->strides[s].dst_el] = stream[info->strides[s].src_el + 3];
}

/*
 * Metal wants the address of an index buffer from the CPU. For a sequence
 * that brings its own the indices are copied to the heap, 32 bits wide, and
 * the draw is pointed at them. Its topology stays, and so do its restarts if
 * it has them. Without, the largest index of 8 or 16 bits is a vertex.
 */
KERNEL(1024)
libkk_dgc_indices(global const uint32_t *stream, global uint32_t *draws,
                  global struct poly_heap *heap, uint32_t stream_stride_el,
                  uint32_t first_sequence, uint32_t dxgi_formats,
                  uint32_t restarts)
{
   uint i = cl_group_id.x;
   uint tid = cl_local_id.x;
   global uint32_t *draw = draws + (ulong)i * 5;
   uint count = draw[0];

   /* A sequence that does not run has no index buffer to look at either */
   if (count == 0 || draw[1] == 0)
      return;

   /* VkBindIndexBufferIndirectCommandEXT: address, size, type */
   global const uint32_t *ib =
      stream + (ulong)(first_sequence + i) * stream_stride_el;
   ulong indices = upsample(ib[1], ib[0]);
   uint first = draw[2];

   /* DXGI_FORMAT_R32_UINT is 42, R16_UINT 57. VkIndexType has UINT16 0,
    * UINT32 1, UINT8 1000265000. */
   uint size_B = dxgi_formats ? (ib[3] == 42 ? 4 : 2)
                              : (ib[3] == 1 ? 4 : (ib[3] == 0 ? 2 : 1));
   uint range_el = indices ? ib[2] / size_B : 0;
   uint restart = size_B == 4 ? 0xffffffffu : (size_B == 2 ? 0xffffu : 0xffu);

   local uint out_offs;
   if (tid == 0) {
      /* A draw the heap has no room for is dropped and gives its place back */
      out_offs = LIBKK_DGC_NONE;
      if (count < heap->size / 4) {
         uint alloc_B = count * 4 + 16;
         uint offs = atomic_fetch_add((volatile atomic_uint *)&heap->bottom,
                                      alloc_B);
         if (offs < heap->size && alloc_B < heap->size - offs)
            out_offs = align(offs, 16);
         else
            atomic_fetch_sub((volatile atomic_uint *)&heap->bottom, alloc_B);
      }
   }
   barrier(CLK_LOCAL_MEM_FENCE);

   uint offs = out_offs;
   if (offs == LIBKK_DGC_NONE) {
      if (tid == 0)
         draw[0] = 0;
      return;
   }

   /* Past the end of the buffer an index is 0 */
   global uint32_t *out = (global uint32_t *)(heap->base + offs);
   for (uint k = tid; k < count; k += 1024) {
      ulong el = (ulong)first + k;
      uint index = 0;
      if (el < range_el) {
         if (size_B == 4)
            index = ((global const uint32_t *)indices)[el];
         else if (size_B == 2)
            index = ((global const uint16_t *)indices)[el];
         else
            index = ((global const uint8_t *)indices)[el];
         if (restarts && index == restart)
            index = 0xffffffffu;
      }
      out[k] = index;
   }

   if (tid == 0)
      draw[2] = offs / 4;
}
