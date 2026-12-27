/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_QUEUE_H
#define KK_QUEUE_H 1

#include "kk_private.h"

#include "kk_cmd_pool.h"
#include "kk_pass_profile.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_queue.h"

#include "c11/threads.h"

struct kk_queue {
   struct vk_queue vk;
   struct mtl_command_queue *mtl_handle;
#if KK_REMOTE
   mtl_commit_options *commit_options;
#endif

   /* Resources for command buffer re-recording. These are required for
    * SIMULTANEOUS_USE command buffers where the same command buffer can be
    * submitted multiple times at the same time. Metal's command buffers are a
    * one time use, so the queue will own the re-recorded ones. */
   struct kk_cmd_pool *cmd_pool;
   struct util_dynarray free_cmd_buffers;
   uint32_t commits_in_flight;
   mtx_t mutex;
   cnd_t cond;
#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
   struct {
      uint32_t id;
      uint64_t seq, last_ms;
      uint64_t submits, buffers, reused, chains;
      struct kk_pass_counts counts;
      struct kk_buffer_trace *trace;
   } profile;
   /* kk_gpu_time.h */
   struct kk_gpu_time_queue {
      uint32_t id;
      struct kk_gpu_time_block *oldest, *newest, *uncommitted;
      bool gap; /* what is submitted next does not follow the last block */
      uint32_t copying; /* so many of the oldest are copied to memory, by */
      uint64_t copy;    /* this commit */
      uint64_t latest, latest_fragment; /* ticks: what is read is done */
      uint64_t all, idle, answer, frames, stamps, missing, again;
      uint64_t buffers, left_out;
      uint64_t printed_ms;
      struct hash_table *sums;
   } gpu_time;
#endif
};

static inline struct kk_device *
kk_queue_device(struct kk_queue *queue)
{
   return (struct kk_device *)queue->vk.base.device;
}

VkResult kk_device_init_queues(struct kk_device *dev,
                               const VkDeviceCreateInfo *info);
void kk_device_finish_queues(struct kk_device *dev);

#endif
