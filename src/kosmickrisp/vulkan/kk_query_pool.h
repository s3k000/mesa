/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_QUERY_POOL_H
#define KK_QUERY_POOL_H 1

#include "kk_private.h"

#include "vulkan/runtime/vk_query_pool.h"

/* Metal makes no larger counter heap */
#define KK_TS_HEAP_QUERIES 4096u

struct kk_ts_state {
   /* Metal 4 counter heap backing VK_QUERY_TYPE_TIMESTAMP pools. Timestamps are
    * sampled into this heap and later resolved into `bo` (see kk_query_pool.c).
    * NULL for non-timestamp pools. */
   mtl_counter_heap **heaps; /* of KK_TS_HEAP_QUERIES each, or less */
   uint32_t heap_count;
};

struct kk_oq_state {
   unsigned queries;
};

struct kk_query_pool {
   struct vk_query_pool vk;

   struct kk_bo *bo;

   uint32_t index_start;
   /* An occlusion pool's queries' addresses in the device's table, 64 bits
    * each, for the kernels that reset and copy: the table may be several
    * buffers. */
   uint32_t addr_start;
   uint32_t query_start;
   uint32_t query_stride;

   union {
      struct kk_ts_state ts;
      struct kk_oq_state oq;
   };
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

uint32_t *kk_pool_index_ptr(const struct kk_query_pool *pool);

#endif /* KK_QUERY_POOL_H */
