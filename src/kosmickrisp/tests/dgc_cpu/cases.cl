/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * libkk/kk_dgc.cl as run.c calls it: a workgroup's invocations one after the
 * other. The first does what the others wait for at the barrier. All read the
 * draw before that, so each finds it as it was.
 */
/* What a workgroup shares is one variable here too */
#define local static global
#include "../../libkk/kk_dgc.cl"
#undef local

uint group, thread, part;

#define OL __attribute__((overloadable))
uint OL atomic_cmpxchg(volatile global uint *p, uint old, uint new)
{
   return __sync_val_compare_and_swap((volatile __private uint *)(ulong)p, old, new);
}
void OL barrier(cl_mem_fence_flags f) { }
ulong OL __attribute__((const)) upsample(uint hi, uint lo) { return (ulong)hi << 32 | lo; }

void indices(global const uint *stream, global uint *draws, global void *heap, uint stride_el, uint dxgi,
             uint restarts, uint draw)
{
   uint before[5], after[5];
   global uint *d = draws + draw * 5;
   group = draw;
   for (uint w = 0; w < 5; w++)
      before[w] = d[w];
   for (part = 0; part < 1024; part++) {
      libkk_dgc_indices(stream, draws, heap, stride_el, 0, dxgi, restarts);
      for (uint w = 0; w < 5; w++) {
         if (part == 0)
            after[w] = d[w];
         d[w] = before[w];
      }
   }
   for (uint w = 0; w < 5; w++)
      d[w] = after[w];
}

uint take(global void *heap, uint bytes) { return libkk_dgc_heap_take(heap, bytes); }
