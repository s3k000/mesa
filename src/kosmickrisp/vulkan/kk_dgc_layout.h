/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * What a layout of device generated commands writes to the root table. A
 * layout may have more tokens than the table has places: these go by the
 * places, so that the kernel's lists hold any layout.
 */
#ifndef KK_DGC_LAYOUT_H
#define KK_DGC_LAYOUT_H

#include "kosmickrisp/libkk/kk_dgc.h"

#include "util/bitscan.h"
#include "util/macros.h"

#include "vk_device_generated_commands.h"

/* Push constants as runs of words, each word once: the last of the layout's
 * list has it. push_el is where they start in the root table. */
static inline uint32_t
kk_dgc_push_runs(const struct vk_indirect_command_layout *layout,
                 uint32_t push_el, struct libkk_dgc_push *runs)
{
   uint32_t from[LIBKK_DGC_MAX_PUSH];
   memset(from, 0xff, sizeof(from));
   for (uint32_t i = 0; i < layout->n_pc_layouts; i++) {
      const struct vk_indirect_command_push_constant_layout *pc =
         &layout->pc_layouts[i];
      for (uint32_t w = 0; w < pc->size_B / 4; w++) {
         const uint32_t to = pc->dst_offset_B / 4 + w;
         if (to < LIBKK_DGC_MAX_PUSH)
            from[to] = pc->src_offset_B / 4 + w;
      }
   }

   uint32_t count = 0;
   for (uint32_t w = 0; w < LIBKK_DGC_MAX_PUSH; w++) {
      if (from[w] == LIBKK_DGC_NONE)
         continue;
      struct libkk_dgc_push *last = count ? &runs[count - 1] : NULL;
      if (last && last->dst_el + last->count_el == push_el + w &&
          last->src_el + last->count_el == from[w])
         last->count_el++;
      else
         runs[count++] = (struct libkk_dgc_push){
            .src_el = from[w], .dst_el = push_el + w, .count_el = 1};
   }
   return count;
}

/* The word of each vertex buffer's token in the stream, by binding. Returns
 * the bindings that have one, the last where there are two. */
static inline uint32_t
kk_dgc_vertex_buffers(const struct vk_indirect_command_layout *layout,
                      uint32_t src_el[LIBKK_DGC_MAX_VBUFS])
{
   uint32_t bindings = 0;
   for (uint32_t i = 0; i < layout->n_vb_layouts; i++) {
      const struct vk_indirect_command_vertex_layout *vb = &layout->vb_layouts[i];
      if (vb->binding >= LIBKK_DGC_MAX_VBUFS)
         continue;
      src_el[vb->binding] = vb->src_offset_B / 4;
      bindings |= BITFIELD_BIT(vb->binding);
   }
   return bindings;
}

#endif /* KK_DGC_LAYOUT_H */
