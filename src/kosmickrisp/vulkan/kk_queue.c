/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_queue.h"
#include "kk_acceleration.h"
#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_physical_device.h"
#include "kk_rt_pipeline.h"
#include "kk_rt_split.h"
#include "kk_rt_table.h"
#if KK_REMOTE
#include "kk_tiled.h"
#endif
#include "kk_sync.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_queue.h"
#ifndef _WIN32
#include "kosmickrisp/bridge/remote/kosm_sparse.h"
#endif
#endif
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#if KK_PVG
#include "kosmickrisp/bridge/pvg/pvg_waits.h"
#endif

#include "vk_cmd_queue.h"

#include "util/os_time.h"
#include "util/u_atomic.h"
#include <inttypes.h>

#ifndef _WIN32
#include <unistd.h>
#endif
#ifdef _WIN32
#include <process.h>
#endif

#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
/* Where the profile's lines go: a program with windows has no stderr on
 * Windows, so KK_KOSM_PASS_FILE names a file to append them to. */
static FILE *profile_file;

static void
kk_profile_open(void)
{
   const char *path = getenv("KK_KOSM_PASS_FILE");
   profile_file = path && path[0] ? fopen(path, "a") : NULL;
   if (!profile_file)
      profile_file = stderr;
}

FILE *
kk_profile_out(void)
{
   static once_flag once = ONCE_FLAG_INIT;
   call_once(&once, kk_profile_open);
   return profile_file;
}

#include "util/u_debug.h"
DEBUG_GET_ONCE_BOOL_OPTION(kosm_pass_buffers, "KK_KOSM_PASS_BUFFERS", false)

/* Preserve submission order for short single-queue captures. Defer I/O
 * until queue teardown and bound the allocation even for long sessions. */
struct kk_buffer_sample {
   uint64_t ns, window, sections, swap, render, split_compute, gs_prerast, fast_draws;
};

struct kk_buffer_trace {
   unsigned used;
   struct kk_buffer_sample samples[8192];
};

static void
pass_buffers_finish(struct kk_queue *queue)
{
   struct kk_buffer_trace *trace = queue->profile.trace;
   if (!trace)
      return;
   for (unsigned i = 0; i < trace->used; ++i) {
      const struct kk_buffer_sample *s = &trace->samples[i];
      fprintf(kk_profile_out(),
              "kosm-buffer-v1 pid=%d q=%u n=%u ns=%" PRIu64 " window=%" PRIu64
              " sections=%" PRIu64 " swap=%" PRIu64 " render=%" PRIu64
              " split_compute=%" PRIu64 " gs_prerast=%" PRIu64 " fast_draws=%" PRIu64 "\n",
              (int)getpid(), queue->profile.id, i + 1, s->ns, s->window,
              s->sections, s->swap, s->render, s->split_compute, s->gs_prerast, s->fast_draws);
   }
   free(trace);
}

/* The Vulkan runtime serializes driver_submit on each queue. Keep immutable
 * counts on the recording and charge them to each submission, including a
 * repeated occurrence in one batch. Never walk command buffers after signal. */
static void
pass_profile_add(struct kk_queue *queue, struct kk_pass_profile *p)
{
   struct kk_buffer_trace *trace = queue->profile.trace;
   if (trace && trace->used < ARRAY_SIZE(trace->samples)) {
      const struct kk_pass_counts *c = &p->counts;
      trace->samples[trace->used++] = (struct kk_buffer_sample){
         os_time_get_nano(), queue->profile.seq + 1, c->sections, c->swap,
         c->render, c->split_compute, c->gs_prerast, c->fast_draws,
      };
   }
   queue->profile.buffers++;
   queue->profile.reused += p_atomic_inc_return(&p->submissions) != 1;
   queue->profile.chains += p->counts.sections != 0;
   struct kk_pass_counts *totals = &queue->profile.counts;
#define KK_ADD(name) totals->name += p->counts.name;
   KK_PASS_COUNTERS(KK_ADD)
#undef KK_ADD
   for (unsigned i = 0; i < KK_PASS_REASON_COUNT; i++)
      totals->boundary[i] += p->counts.boundary[i];
}

static void
pass_profile_emit(struct kk_queue *queue, bool end)
{
   const uint64_t now = os_time_get_nano() / 1000000;
   if (!end && now - queue->profile.last_ms < 500)
      return;

   /* One bounded line, including an explicit end marker for a clean stop.
    * Counters are deltas. A missing window is visible in the sequence. */
   const struct kk_pass_counts *c = &queue->profile.counts;
#define KK_PRINT(name) " " #name "=%" PRIu64
#define KK_VALUE(name) , c->name
#define KK_CUT(name) , c->boundary[KK_PASS_##name]
   fprintf(kk_profile_out(),
           "kosm-pass-v1 pid=%d q=%u seq=%" PRIu64 " ms=%" PRIu64
           " end=%d merge=%d submits=%" PRIu64 " buffers=%" PRIu64
           " reused=%" PRIu64 " chains=%" PRIu64
           KK_PASS_COUNTERS(KK_PRINT) KK_PASS_BOUNDARIES(KK_PRINT) "\n",
           (int)getpid(), queue->profile.id, ++queue->profile.seq, now,
           end, kk_pass_merge_enabled(), queue->profile.submits,
           queue->profile.buffers, queue->profile.reused, queue->profile.chains
           KK_PASS_COUNTERS(KK_VALUE) KK_PASS_BOUNDARIES(KK_CUT));
#undef KK_PRINT
#undef KK_VALUE
#undef KK_CUT
   kk_split_report(kk_profile_out());
   fflush(kk_profile_out());
   queue->profile.last_ms = now;
   queue->profile.submits = queue->profile.buffers = 0;
   queue->profile.reused = queue->profile.chains = 0;
   queue->profile.counts = (struct kk_pass_counts){0};
}
#endif

struct kk_commit_data {
   struct kk_queue *queue;
   struct kk_cmd_buffer *cmd;
};

static void
kk_queue_wait_for_commits(struct kk_queue *queue)
{
#if KK_PVG
   uint64_t start = pvg_wait_start();
#endif
   mtx_lock(&queue->mutex);
   while (queue->commits_in_flight > 0u)
      cnd_wait(&queue->cond, &queue->mutex);
   mtx_unlock(&queue->mutex);
#if KK_PVG
   pvg_wait_end(PVG_WAIT_vk_queue_idle, start);
#endif
}

static void
kk_queue_release_cmd_buffer_locked(struct kk_queue *queue,
                                   struct kk_cmd_buffer *cmd)
{
   kk_cmd_buffer_ops.reset(&cmd->vk, 0u);
   util_dynarray_append(&queue->free_cmd_buffers, &cmd->vk);
}

static void
check_device_lost(struct kk_device *dev, struct mtl_feedback_data *data)
{
   if (data->error != MTL_COMMAND_QUEUE_ERROR_NONE) {
#if KK_REMOTE
      kk_device_set_lost(dev, "Kosmodrom command queue error %u: %s",
                         (unsigned)data->error, data->error_message);
#else
      kk_device_set_lost(
         dev, "Command queue error: %s, with message \"%s\"",
         mtl_command_queue_error_to_string(data->error), data->error_message);
#endif
   }
}

static void
commit_callback(struct mtl_feedback_data *data)
{
   check_device_lost((struct kk_device *)data->user_data, data);
}

static void
rerecord_commit_callback(struct mtl_feedback_data *data)
{
   struct kk_commit_data *commit = (struct kk_commit_data *)data->user_data;
   struct kk_queue *queue = commit->queue;
   struct kk_device *dev = kk_queue_device(queue);

   check_device_lost(dev, data);

   /* Completion callbacks are called from multiple threads, so we need to
    * ensure the access to queue resources is safe. */
   mtx_lock(&queue->mutex);

   kk_queue_release_cmd_buffer_locked(queue, commit->cmd);

   assert(queue->commits_in_flight > 0u);
   if (--queue->commits_in_flight == 0u) {
      kk_ResetCommandPool(kk_device_to_handle(dev),
                          kk_cmd_pool_to_handle(queue->cmd_pool), 0u);
      cnd_broadcast(&queue->cond);
   }

   mtx_unlock(&queue->mutex);

   vk_free(&dev->vk.alloc, commit);
}

static bool
kk_cmd_buffer_has_work(struct kk_cmd_buffer *cmd)
{
   return cmd->metal.cmd_buf;
}

static void
kk_queue_commit_batch(struct kk_queue *queue, mtl_command_buffer **cmds,
                      uint32_t count, mtl_feedback_handler_callback callback,
                      void *user_data)
{
   if (count == 0u)
      return;

#if KK_REMOTE
   if (queue->commit_options && kk_cmd_reset_pool_enabled()) {
      kosm_commit_options_clear(queue->commit_options);
      mtl_commit_options_add_feedback_handler(queue->commit_options, callback,
                                              user_data);
      mtl_command_queue_commit(queue->mtl_handle, cmds, count,
                               queue->commit_options);
      return;
   }
#endif

   mtl_commit_options *options = mtl_new_commit_options();
   mtl_commit_options_add_feedback_handler(options, callback, user_data);

   mtl_command_queue_commit(queue->mtl_handle, cmds, count, options);
   mtl_release(options);
}

static void
kk_queue_commit(struct kk_queue *queue, struct kk_cmd_buffer *cmd,
                mtl_feedback_handler_callback callback, void *user_data)
{
   assert(kk_cmd_buffer_has_work(cmd));
   kk_queue_commit_batch(queue, &cmd->metal.cmd_buf, 1u, callback, user_data);
}

static VkResult
rerecord_and_commit_cmd_buffer(struct kk_queue *queue,
                               struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_queue_device(queue);
   struct vk_command_buffer *vk_cmd = NULL;
   struct kk_cmd_buffer *rerecord;
   VkResult result = VK_SUCCESS;

   /* Completion callbacks are called from multiple threads, so we need to
    * ensure the access to queue resources is safe. */
   mtx_lock(&queue->mutex);

   if (util_dynarray_num_elements(&queue->free_cmd_buffers,
                                  struct vk_command_buffer *) > 0u) {
      vk_cmd = util_dynarray_pop(&queue->free_cmd_buffers,
                                 struct vk_command_buffer *);
   } else {
      result = kk_cmd_buffer_ops.create(
         &queue->cmd_pool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY, &vk_cmd);
      if (result != VK_SUCCESS)
         goto unlock;
   }

   rerecord = container_of(vk_cmd, struct kk_cmd_buffer, vk);
   VkCommandBuffer rerecord_handle = kk_cmd_buffer_to_handle(rerecord);
   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   result = kk_BeginCommandBuffer(rerecord_handle, &begin_info);
   if (result != VK_SUCCESS)
      goto release;

   vk_cmd_queue_execute(&cmd->vk.cmd_queue, rerecord_handle,
                        &dev->vk.dispatch_table);

   result = kk_EndCommandBuffer(rerecord_handle);
   if (result != VK_SUCCESS)
      goto release;

   if (!kk_cmd_buffer_has_work(rerecord))
      goto release;

   struct kk_commit_data *commit = vk_alloc(&dev->vk.alloc, sizeof(*commit), 8,
                                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (commit == NULL) {
      result = vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto release;
   }
   commit->queue = queue;
   commit->cmd = rerecord;

   /* Need to ensure the new buffers allocated at record are resident. */
   kk_device_make_resources_resident(dev);

   queue->commits_in_flight++;
   kk_queue_commit(queue, rerecord, rerecord_commit_callback, commit);

   mtx_unlock(&queue->mutex);
   return VK_SUCCESS;

release:
   kk_queue_release_cmd_buffer_locked(queue, rerecord);
unlock:
   mtx_unlock(&queue->mutex);
   return result;
}

static VkResult kk_queue_submit_now(struct vk_queue *vk_queue,
                                    struct vk_queue_submit *submit);

/* vkQueueSubmit's whole time, for KK_PVG_STATS=path (vk_queue_submit). */
static VkResult
kk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
#if KK_PVG
   uint64_t start = pvg_wait_start();
#endif
   VkResult result = kk_queue_submit_now(vk_queue, submit);
#if KK_PVG
   pvg_wait_end(PVG_WAIT_vk_queue_submit, start);
#endif
   return result;
}

#if KK_REMOTE && !defined(_WIN32)
static VkResult
bind_sparse_pages(struct kk_queue *queue, mtl_buffer *buffer, uint64_t size,
                  unsigned count, const VkSparseMemoryBind *binds)
{
   const uint64_t limit = align64(size, KOSM_SPARSE_PAGE);
   for (unsigned j = 0; j < count; ++j) {
      const VkSparseMemoryBind *b = &binds[j];
      VK_FROM_HANDLE(kk_device_memory, mem, b->memory);
      if (!buffer || b->flags || !b->size || b->resourceOffset % KOSM_SPARSE_PAGE ||
          b->resourceOffset >= limit || b->size > limit - b->resourceOffset ||
          (b->size % KOSM_SPARSE_PAGE && b->resourceOffset + b->size != size))
         return vk_queue_set_lost(&queue->vk, "invalid sparse resource range");
      uint32_t heap_page = KOSM_SPARSE_UNMAP;
      if (mem) {
         if (!mem->sparse_token || b->memoryOffset % KOSM_SPARSE_PAGE ||
             b->memoryOffset >= mem->vk.size || b->size > mem->vk.size - b->memoryOffset)
            return vk_queue_set_lost(&queue->vk, "invalid sparse backing range");
         heap_page = (mem->sparse_token - KOSM_SPARSE_PAGE + b->memoryOffset) /
                     KOSM_SPARSE_PAGE;
      }
      if (!kosm_sparse_bind(queue->mtl_handle, buffer,
                            b->resourceOffset / KOSM_SPARSE_PAGE,
                            DIV_ROUND_UP(b->size, KOSM_SPARSE_PAGE), heap_page))
         return vk_queue_set_lost(&queue->vk, "sparse page commit failed");
   }
   return VK_SUCCESS;
}
#endif

#if KK_SPARSE_R64
static VkResult
bind_sparse_tiles(struct kk_queue *queue, const VkSparseImageMemoryBindInfo *info)
{
   VK_FROM_HANDLE(kk_image, image, info->image);
   for (unsigned j = 0; j < info->bindCount; ++j) {
      const VkSparseImageMemoryBind *b = &info->pBinds[j];
      unsigned level = b->subresource.mipLevel;
      unsigned layer = b->subresource.arrayLayer;
      if (level >= image->sparse_tail_lod || layer >= image->vk.array_layers ||
          b->flags || b->subresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
         return vk_queue_set_lost(&queue->vk, "invalid sparse image subresource");

      VkExtent3D e = vk_image_mip_level_extent(&image->vk, level);
      unsigned x = b->offset.x, y = b->offset.y, z = b->offset.z;
      unsigned w = b->extent.width, h = b->extent.height, d = b->extent.depth;
      if (x >= e.width || y >= e.height || z >= e.depth || !w || !h || !d ||
          w > e.width - x || h > e.height - y || d > e.depth - z ||
          x % KK_R64_TILE_WIDTH || y % KK_R64_TILE_HEIGHT ||
          (w % KK_R64_TILE_WIDTH && x + w != e.width) ||
          (h % KK_R64_TILE_HEIGHT && y + h != e.height))
         return vk_queue_set_lost(&queue->vk, "invalid sparse image tile range");
      uint64_t row_bytes = DIV_ROUND_UP(w, KK_R64_TILE_WIDTH) * KOSM_SPARSE_PAGE;
      unsigned rows = DIV_ROUND_UP(h, KK_R64_TILE_HEIGHT);
      VK_FROM_HANDLE(kk_device_memory, mem, b->memory);
      if (mem && (b->memoryOffset >= mem->vk.size ||
                  d * rows * row_bytes > mem->vk.size - b->memoryOffset))
         return vk_queue_set_lost(&queue->vk, "invalid sparse image backing range");

      /* The binding packs pages consecutively across the box. The virtual
       * stride uses the entire mip, including padding on the right edge. */
      unsigned pitch = DIV_ROUND_UP(e.width, KK_R64_TILE_WIDTH);
      for (unsigned s = 0; s < d; ++s) {
         uint64_t base = kk_sparse_r64_offset(image, level, layer + z + s);
         for (unsigned r = 0; r < rows; ++r) {
            unsigned page = (y / KK_R64_TILE_HEIGHT + r) * pitch + x / KK_R64_TILE_WIDTH;
            VkSparseMemoryBind row = {
               .resourceOffset = base + (uint64_t)page * KOSM_SPARSE_PAGE,
               .size = row_bytes,
               .memory = b->memory,
               .memoryOffset = mem ? b->memoryOffset + (s * rows + r) * row_bytes : 0,
            };
            VkResult result = bind_sparse_pages(queue, image->sparse_buffer,
                                                image->sparse_size, 1, &row);
            if (result != VK_SUCCESS)
               return result;
         }
      }
   }
   return VK_SUCCESS;
}
#endif

/* Commits what a command buffer has before its last cut (kk_rt_split.h). Where
 * the driver does not know which kernel comes next, the part before has to say
 * so first. */
static VkResult
commit_cuts(struct kk_queue *queue, struct kk_cmd_buffer *cmd)
{
#if KK_REMOTE && KK_RAY_QUERY && KK_AIR
   struct kk_device *dev = kk_queue_device(queue);
   mtl_command_buffer *parts[64];
   uint32_t count = 0;
   kk_rt_cuts_expect(cmd);
   util_dynarray_foreach(&cmd->rt_cuts, struct kk_rt_cut, cut) {
      const bool placed = kk_rt_cut_place(dev, queue->mtl_handle, cut);
      if (unlikely(cut->shader))
         *cut->shader = cut->guess;
      parts[count++] = cut->before;
      if (placed && count < ARRAY_SIZE(parts))
         continue;
      kk_queue_commit_batch(queue, parts, count, commit_callback, dev);
      count = 0;
      if (placed)
         continue;
      /* The helper has to hear of it before anyone waits. */
      kosm_queue_submit_end(queue->mtl_handle);
      const bool ok = kk_rt_cut_close(dev, queue->mtl_handle, cut);
      kosm_queue_submit_begin(queue->mtl_handle);
      if (!ok)
         return vk_queue_set_lost(&queue->vk,
                                  "no kernel for a ray tracing launch");
      kk_rt_tables_learn(cmd, cut->launch, p_atomic_read(cut->found));
      if (unlikely(cut->shader))
         *cut->shader = p_atomic_read(cut->found);
   }
   kk_queue_commit_batch(queue, parts, count, commit_callback, dev);
#endif
   return VK_SUCCESS;
}

static VkResult
kk_queue_submit_now(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct kk_queue *queue = container_of(vk_queue, struct kk_queue, vk);
   struct kk_device *dev = kk_queue_device(queue);

   if (vk_queue_is_lost(&queue->vk))
      return VK_ERROR_DEVICE_LOST;

   VkResult result = VK_SUCCESS;
   UNUSED bool had_timeline_wait = false;
   UNUSED bool emitted_commit = false;
#if KK_REMOTE
   kosm_queue_submit_begin(queue->mtl_handle);
#endif

   for (struct vk_sync_wait *wait = submit->waits,
                            *end = submit->waits + submit->wait_count;
        wait != end; ++wait) {
#if KK_PVG && !defined(_WIN32)
      /* A sync_file, such as one of a dma-buf's fences: the next submit
       * waits for it in the kernel, or the submit is sent when it is
       * signalled. A submit with no command buffers waits here, as its
       * semaphores take the last submit's fence. */
      if (wait->sync->type == &kk_sync_file_type) {
         struct kk_sync_file *file =
            container_of(wait->sync, struct kk_sync_file, base);
         if (file->fd >= 0 && submit->command_buffer_count &&
#if KK_REMOTE
             kosm_queue_add_fence_in(queue->mtl_handle, file->fd)
#else
             mtl_device_add_fence_in(dev->mtl_handle, file->fd)
#endif
         )
            continue;
         result = vk_sync_wait(&dev->vk, wait->sync, 0, 0,
                               OS_TIMEOUT_INFINITE);
         if (result != VK_SUCCESS) {
            result = vk_queue_set_lost(&queue->vk, "a sync_file wait failed");
            goto out;
         }
         continue;
      }
#endif
      struct kk_sync_timeline *sync =
         container_of(wait->sync, struct kk_sync_timeline, base);
#if KK_REMOTE
      if (!kosm_queue_wait_covered(queue->mtl_handle, sync->mtl_handle,
                                   wait->wait_value))
         had_timeline_wait = true;
#else
      had_timeline_wait = true;
#endif
      mtl_wait_for_event(queue->mtl_handle, sync->mtl_handle, wait->wait_value);
   }

   /* Ensure any changes to residency are propagated before we submit any
    * work. All resources should have been allocated before submission.
    * Otherwise, users are playing with fire. */
   kk_device_make_resources_resident(dev);

#if KK_REMOTE
   const bool tiled = kk_device_physical(dev)->tiled;
   if (tiled) {
      result = kk_tiled_queue_bind(queue, submit, &emitted_commit);
      if (result != VK_SUCCESS)
         goto out;
   }
#endif
#if KK_REMOTE && !defined(_WIN32)
   if (!tiled) {
#if !KK_SPARSE_R64
   if (submit->image_bind_count || submit->image_opaque_bind_count) {
      result = vk_queue_set_lost(vk_queue, "unsupported sparse image bind");
      goto out;
   }
#endif

   /* The runtime already split VkBindSparseInfo batches and translated their
    * semaphore and fence payloads. Queue the mappings between those events. */
   for (uint32_t i = 0; i < submit->buffer_bind_count; i++) {
      const VkSparseBufferMemoryBindInfo *info = &submit->buffer_binds[i];
      VK_FROM_HANDLE(kk_buffer, buf, info->buffer);
      if (!(buf->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)) {
         result = vk_queue_set_lost(vk_queue, "non-sparse buffer");
         goto out;
      }
      result = bind_sparse_pages(queue, buf->metal.handle, buf->vk.size,
                                 info->bindCount, info->pBinds);
      if (result != VK_SUCCESS)
         goto out;
      if (info->bindCount)
         emitted_commit = true;
   }
#if KK_SPARSE_R64
   for (uint32_t i = 0; i < submit->image_bind_count; i++) {
      result = bind_sparse_tiles(queue, &submit->image_binds[i]);
      if (result != VK_SUCCESS)
         goto out;
      emitted_commit = true;
   }
   for (uint32_t i = 0; i < submit->image_opaque_bind_count; i++) {
      const VkSparseImageOpaqueMemoryBindInfo *info = &submit->image_opaque_binds[i];
      VK_FROM_HANDLE(kk_image, image, info->image);
      result = bind_sparse_pages(queue, image->sparse_buffer, image->sparse_size,
                                 info->bindCount, info->pBinds);
      if (result != VK_SUCCESS)
         goto out;
      if (info->bindCount)
         emitted_commit = true;
   }
#endif
   }
#endif

   mtl_command_buffer *batch[128];
   uint32_t batch_count = 0u;

   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      struct kk_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i], struct kk_cmd_buffer, vk);

      /* Metal's command buffers are one time use, re-record multiple
       * submissions. Kosmodrom's helper encodes a committed stream again
       * (bridge/remote/PROTOCOL.md 2): there it is committed as it is. */
      const bool rerecord = cmd_buffer->submitted && !KK_REMOTE;
#if KK_RAY_QUERY && KK_AIR
      /* What launches before this one had to say. Not from the callbacks of
       * commits: those may still run when the device is gone. */
      if (cmd_buffer->rt_used) {
         kk_rt_report_bound(dev);
         kk_rt_split_heed(dev);
         kk_rt_tables_report(dev);
      }
      kk_rt_tables_submit(cmd_buffer);
#endif
#if KK_RAY_QUERY
      if (kk_cmd_buffer_has_work(cmd_buffer) && kk_as_cmd_has_ops(cmd_buffer)) {
         /* Its earlier submission may be in this very batch. */
         if (cmd_buffer->submitted && batch_count > 0u) {
            kk_queue_commit_batch(queue, batch, batch_count, commit_callback,
                                  dev);
            batch_count = 0u;
            emitted_commit = true;
         }
         result = kk_as_submit(cmd_buffer);
         if (result != VK_SUCCESS)
            goto out;
         kk_device_make_resources_resident(dev);
      }
#endif
#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
      if (cmd_buffer->profile && kk_cmd_buffer_has_work(cmd_buffer))
         pass_profile_add(queue, cmd_buffer->profile);
      if (kk_cmd_buffer_has_work(cmd_buffer))
         kk_gpu_time_submit(queue, cmd_buffer);
#endif

      const bool has_cuts = cmd_buffer->rt_cuts.size > 0u;
      if (cmd_buffer->drawable || rerecord || cmd_buffer->mesh_replay_event ||
          has_cuts) {
         if (batch_count > 0u) {
            kk_queue_commit_batch(queue, batch, batch_count, commit_callback,
                                  dev);
            batch_count = 0u;
            emitted_commit = true;
         }

         if (cmd_buffer->drawable) {
            mtl_command_queue_wait_for_drawable(queue->mtl_handle,
                                                cmd_buffer->drawable);
         }

         if (cmd_buffer->mesh_replay_event && cmd_buffer->mesh_replay_value)
            mtl_wait_for_event(queue->mtl_handle, cmd_buffer->mesh_replay_event,
                               cmd_buffer->mesh_replay_value);

         if (has_cuts) {
            result = commit_cuts(queue, cmd_buffer);
            if (result != VK_SUCCESS)
               goto out;
            emitted_commit = true;
         }

         if (rerecord) {
#if KK_PVG
            uint64_t rerecording = pvg_wait_start();
#endif
            result = rerecord_and_commit_cmd_buffer(queue, cmd_buffer);
#if KK_PVG
            pvg_wait_end(PVG_WAIT_vk_rerecord, rerecording);
#endif
            if (result != VK_SUCCESS)
               goto out;
            emitted_commit = true;
         } else if (kk_cmd_buffer_has_work(cmd_buffer)) {
            kk_queue_commit(queue, cmd_buffer, commit_callback, dev);
            emitted_commit = true;
         }
#if KK_RAY_QUERY && KK_AIR
         if (has_cuts)
            kk_rt_cuts_committed(cmd_buffer, queue->mtl_handle);
#endif

         cmd_buffer->submitted = true;

         if (cmd_buffer->mesh_replay_event)
            mtl_signal_event(queue->mtl_handle, cmd_buffer->mesh_replay_event,
                             ++cmd_buffer->mesh_replay_value);

         if (cmd_buffer->drawable) {
            mtl_command_queue_signal_drawable(queue->mtl_handle,
                                              cmd_buffer->drawable);
            mtl_release(cmd_buffer->drawable);
            cmd_buffer->drawable = NULL;
         }
         continue;
      }

      if (kk_cmd_buffer_has_work(cmd_buffer)) {
         batch[batch_count++] = cmd_buffer->metal.cmd_buf;
         if (batch_count == ARRAY_SIZE(batch)) {
            kk_queue_commit_batch(queue, batch, batch_count, commit_callback,
                                  dev);
            batch_count = 0u;
            emitted_commit = true;
         }
      }

      cmd_buffer->submitted = true;
   }

   if (batch_count > 0u) {
      kk_queue_commit_batch(queue, batch, batch_count, commit_callback, dev);
      emitted_commit = true;
   }

#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
   kk_gpu_time_collect(queue);
   if (queue->profile.id) {
      queue->profile.submits++;
      pass_profile_emit(queue, false);
   }
#endif

   for (uint32_t i = 0u; i < submit->signal_count; ++i) {
      struct vk_sync_signal *signal = &submit->signals[i];
#if KK_PVG && !defined(_WIN32)
      /* A sync_file: the fence of the last submit, which is done after all
       * before it, or signalled when none is queued. */
      if (signal->sync->type == &kk_sync_file_type) {
         struct kk_sync_file *file =
            container_of(signal->sync, struct kk_sync_file, base);
#if KK_REMOTE
         /* Wait-only submission with an exportable sync_file fence: emit an
          * ordered empty-stream commit so last_commit_no covers the preceding
          * QUEUE_WAIT instead of returning an earlier commit or signalled. */
         if (had_timeline_wait && !emitted_commit) {
            mtl_command_buffer *empty = mtl_new_command_buffer(dev->mtl_handle);
            if (!empty) {
               result = vk_queue_set_lost(&queue->vk,
                                          "failed to allocate fence commit");
               goto out;
            }
            mtl_begin_command_buffer(empty, NULL);
            mtl_end_command_buffer(empty);
            mtl_command_queue_commit(queue->mtl_handle, &empty, 1, NULL);
            mtl_release(empty);
            emitted_commit = true;
         }
         int fd = kosm_queue_get_last_fence(queue->mtl_handle);
         if (fd < -1) {
            result = vk_queue_set_lost(&queue->vk,
                                       "failed to export sync_file fence");
            goto out;
         }
#else
         int fd = mtl_device_get_last_fence(dev->mtl_handle);
#endif
         if (file->fd >= 0)
            close(file->fd);
         file->fd = fd;
         file->signalled = fd < 0;
         continue;
      }
#endif
      struct kk_sync_timeline *sync =
         container_of(signal->sync, struct kk_sync_timeline, base);
      mtl_signal_event(queue->mtl_handle, sync->mtl_handle,
                       signal->signal_value);
   }

out:
#if KK_REMOTE
   kosm_queue_submit_end(queue->mtl_handle);
#endif
   return result;
}

static VkResult
kk_queue_init(struct kk_device *dev, struct kk_queue *queue,
              const VkDeviceQueueCreateInfo *pCreateInfo,
              uint32_t index_in_family)
{
   const VkDeviceQueueGlobalPriorityCreateInfo *priority_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
   const VkQueueGlobalPriority global_priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   /* From the Vulkan 1.3.295 spec:
    *
    *    "If the globalPriorityQuery feature is enabled and the requested
    *    global priority is not reported via
    *    VkQueueFamilyGlobalPriorityPropertiesKHR, the driver implementation
    *    must fail the queue creation. In this scenario,
    *    VK_ERROR_INITIALIZATION_FAILED is returned."
    */
   if (dev->vk.enabled_features.globalPriorityQuery &&
       global_priority != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM)
      return VK_ERROR_INITIALIZATION_FAILED;

   if (global_priority > VK_QUEUE_GLOBAL_PRIORITY_MEDIUM)
      return VK_ERROR_NOT_PERMITTED;

   VkResult result;

   result = vk_queue_init(&queue->vk, &dev->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS) {
      /* vk_queue_init links the queue before creating the submit thread
       * and its synchronization primitives. It only unwinds the latter. */
      list_del(&queue->vk.link);
      simple_mtx_destroy(&queue->vk.lock);
      vk_object_base_finish(&queue->vk.base);
      return result;
   }

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = pCreateInfo->queueFamilyIndex,
   };
   VkCommandPool pool_handle;
   result = kk_CreateCommandPool(kk_device_to_handle(dev), &pool_info, NULL,
                                 &pool_handle);
   if (result != VK_SUCCESS) {
      vk_queue_finish(&queue->vk);
      return result;
   }
   queue->cmd_pool = kk_cmd_pool_from_handle(pool_handle);

   queue->free_cmd_buffers = UTIL_DYNARRAY_INIT;
   queue->commits_in_flight = 0u;
   mtx_init(&queue->mutex, mtx_plain);
   cnd_init(&queue->cond);

   queue->mtl_handle = mtl_new_command_queue(dev->mtl_handle);
   if (!queue->mtl_handle) {
      cnd_destroy(&queue->cond);
      mtx_destroy(&queue->mutex);
      util_dynarray_fini(&queue->free_cmd_buffers);
      kk_DestroyCommandPool(kk_device_to_handle(dev), pool_handle, NULL);
      vk_queue_finish(&queue->vk);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
#if !KK_REMOTE
   mtl_command_queue_add_residency_set(queue->mtl_handle,
                                       dev->residency_set.handle);
#else
   queue->commit_options = mtl_new_commit_options();
#endif

#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
   memset(&queue->profile, 0, sizeof(queue->profile));
   if (kk_pass_profile_enabled()) {
      static uint32_t next_id;
      queue->profile.id = p_atomic_inc_return(&next_id);
      if (debug_get_option_kosm_pass_buffers())
         queue->profile.trace = calloc(1, sizeof(struct kk_buffer_trace));
      queue->profile.last_ms = os_time_get_nano() / 1000000;
   }
#endif
   queue->vk.driver_submit = kk_queue_submit;

   return VK_SUCCESS;
}

static void
kk_queue_finish(struct kk_device *dev, struct kk_queue *queue)
{
   /* There may be in-flight command buffers, wait for them to finish. */
   kk_queue_wait_for_commits(queue);
#if KK_GPU_TIME
   kk_gpu_time_queue_finish(queue);
#endif

#if !KK_REMOTE
   mtl_command_queue_remove_residency_set(queue->mtl_handle,
                                          dev->residency_set.handle);
#else
   mtl_release(queue->commit_options);
   queue->commit_options = NULL;
#endif
   mtl_release(queue->mtl_handle);

   kk_DestroyCommandPool(kk_device_to_handle(dev),
                         kk_cmd_pool_to_handle(queue->cmd_pool), NULL);
   util_dynarray_fini(&queue->free_cmd_buffers);
   cnd_destroy(&queue->cond);
   mtx_destroy(&queue->mutex);

   vk_queue_finish(&queue->vk);
#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
   if (queue->profile.id && (queue->profile.seq || queue->profile.submits))
      pass_profile_emit(queue, true);
   pass_buffers_finish(queue);
#endif
}

VkResult
kk_device_init_queues(struct kk_device *dev, const VkDeviceCreateInfo *info)
{
   for (uint32_t i = 0; i < info->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *family = &info->pQueueCreateInfos[i];
      for (uint32_t j = 0; j < family->queueCount; j++) {
         struct kk_queue *queue = vk_zalloc(&dev->vk.alloc, sizeof(*queue), 8,
                                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
         if (!queue)
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

         VkResult result = kk_queue_init(dev, queue, family, j);
         if (result != VK_SUCCESS) {
            vk_free(&dev->vk.alloc, queue);
            return result;
         }
      }
   }
   return VK_SUCCESS;
}

void
kk_device_finish_queues(struct kk_device *dev)
{
   /* vk_queue_init links each queue, including on partial device creation.
    * kk_queue_init unwinds the failed queue itself. */
   vk_foreach_queue_safe(vk, &dev->vk) {
      struct kk_queue *queue = container_of(vk, struct kk_queue, vk);
      kk_queue_finish(dev, queue);
      vk_free(&dev->vk.alloc, queue);
   }
}
