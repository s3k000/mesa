/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * The threads that kk_rt_trace_indirect gives to the kernels of a split
 * pipeline: whatever a kernel needs for its own stack, all of them fit into the
 * launch's memory, and it never gets fewer than the kernel of all shaders.
 */
#include "../../vulkan/kk_rt_pipeline.h"

#include <stdio.h>

int
main(void)
{
   unsigned long tried = 0, bad = 0;
   for (uint32_t megs = 1; megs <= 256; megs *= 2) {
      for (uint64_t stride = 320; stride <= KK_RT_MAX_STACK_STRIDE;
           stride += 16 + stride / 256 * 16) {
         const uint32_t all = kk_rt_max_workers(stride, megs << 20);
         const uint64_t bytes = (uint64_t)all * stride;
         bad += bytes > MAX2((uint64_t)megs << 20, 64 * stride) ||
                bytes > UINT32_MAX || all % KK_RT_LOCAL_SIZE;
         for (uint32_t size = 256; kk_rt_own_stride(size) <= stride;
              size += 16 + size / 128 * 16) {
            const uint32_t own = kk_rt_own_stride(size);
            const uint32_t runs = kk_rt_max_workers(own, all * (uint32_t)stride);
            /* By sums of its own: 64 bytes and the stack for each worker */
            const uint64_t groups = kk_rt_try_groups(size, stride, all);
            bad += groups * 64 * (64 + (size + 15) / 16 * 16) > bytes ||
                   groups * 64 != runs;
            bad += (uint64_t)runs * own > bytes || runs < all ||
                   runs % KK_RT_LOCAL_SIZE;
            tried++;
         }
         /* A program that says less than the shaders could need: no worker gets
          * more than that. The same for one that goes by it anyway. */
         for (uint64_t size = stride; size < stride * 9; size += stride)
            bad += kk_rt_try_groups(size, stride, all) * 64ull * stride > bytes ||
                   kk_rt_try_groups(size, stride, all) * 64 != all;
         bad += kk_rt_try_groups(0, stride, all) * 64 != all;
      }
   }
   const uint32_t whole = kk_rt_max_workers(2016, 32u << 20);
   printf("%lu kernels, %lu wrong; 32 MiB with 1952 bytes for the largest: %u "
          "workers, with 624 of its own %u\n%s\n",
          tried, bad, whole, kk_rt_max_workers(kk_rt_own_stride(624), whole * 2016),
          bad ? "FAIL" : "PASS");
   return bad != 0;
}
