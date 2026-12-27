/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#include "kk_gpu_time.h"

#if KK_GPU_TIME
#include "kk_bo.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_queue.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/remote/kosm_queue.h"

#include "util/hash_table.h"
#include "util/os_time.h"
#include "util/u_debug.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "vk_enum_to_str.h"

DEBUG_GET_ONCE_NUM_OPTION(kosm_gpu_time, "KK_KOSM_GPU_TIME", 0)
DEBUG_GET_ONCE_NUM_OPTION(kosm_gpu_time_heaps, "KK_KOSM_GPU_TIME_HEAPS",
                          KK_GPU_TIME_HEAPS)

#define STAMPS     32u /* of a block. Most command buffers need few. */
#define HEAP_STAMPS 4096u /* Metal makes no larger heap. */
#define NO_STAMP   UINT16_MAX
#define NAME_LEN   80u
#define PRINT_MS   2000

struct entry {
   uint16_t stamp;    /* when all work up to here is done */
   uint16_t fragment; /* a render pass: when its fragment stage is, or NO_STAMP */
   uint32_t draws;
   bool start;        /* where a command buffer begins, no work, or */
   bool answer;       /* the next one behind a cut: the driver had to ask */
   bool rays;
   const uint32_t *shader; /* gets the ray generation shader's ID, or NULL */
   char name[NAME_LEN];
};

/* Some time stamps of one recording, and what they are for */
struct kk_gpu_time_block {
   struct kk_gpu_time_block *next;  /* of the recording, or of the free ones */
   struct kk_gpu_time_block *later; /* in the order of the queue */
   mtl_counter_heap *heap; /* shared, this block has STAMPS from base on */
   uint32_t base;
   uint64_t *times; /* where they are copied to, BLOCK_BYTES, and its address */
   uint64_t addr;
   unsigned refs; /* the recording, and a queue that has not read it yet */
   bool queued;   /* like refs under the device's lock */
   bool gap;
   uint64_t commit;
   uint32_t used, count, shaders;
   struct entry entries[STAMPS];
};
/* In memory: the stamps, and behind them the words for entry::shader */
#define STAMP_BYTES (STAMPS * sizeof(uint64_t))
#define BLOCK_BYTES (STAMP_BYTES + STAMPS * sizeof(uint32_t))

struct sum {
   uint64_t ticks, by_fragment, times, draws;
   char name[NAME_LEN];
};

bool
kk_gpu_time_enabled(void)
{
   return debug_get_option_kosm_gpu_time() > 0;
}

static bool
gpu_time_now(void)
{
   const int64_t mode = debug_get_option_kosm_gpu_time();
   return mode > 1 ? os_time_get_nano() / (mode * 1000000000ll) % 2 != 0
                   : mode == 1;
}

/* All heaps are made here and none later: Metal has few for a process, and the
 * device is lost when it refuses one. Without memory nothing is measured. */
void
kk_gpu_time_device_init(struct kk_device *dev)
{
   simple_mtx_init(&dev->gpu_time.lock, mtx_plain);
   if (likely(!kk_gpu_time_enabled()) ||
       !kosm_device_has_timestamps(dev->mtl_handle))
      return;
   const uint32_t heaps =
      CLAMP(debug_get_option_kosm_gpu_time_heaps(), 1, KK_GPU_TIME_HEAPS);
   const uint32_t count = heaps * (HEAP_STAMPS / STAMPS);
   struct kk_gpu_time_block *blocks = calloc(count, sizeof(*blocks));
   if (!blocks || kk_alloc_bo(dev, &dev->vk.base, count * BLOCK_BYTES, 8u,
                              &dev->gpu_time.bo) != VK_SUCCESS) {
      free(blocks);
      return;
   }
   dev->gpu_time.blocks = blocks;
   for (uint32_t h = 0; h < heaps; h++) {
      mtl_counter_heap *heap =
         mtl_new_timestamp_counter_heap(dev->mtl_handle, HEAP_STAMPS);
      if (!heap)
         break;
      dev->gpu_time.heaps[h] = heap;
      for (uint32_t i = 0; i < HEAP_STAMPS / STAMPS; i++, blocks++) {
         const uint64_t at = (blocks - dev->gpu_time.blocks) * BLOCK_BYTES;
         blocks->heap = heap;
         blocks->base = i * STAMPS;
         blocks->times = (uint64_t *)((char *)dev->gpu_time.bo->cpu + at);
         blocks->addr = dev->gpu_time.bo->gpu + at;
         blocks->next = dev->gpu_time.free;
         dev->gpu_time.free = blocks;
      }
   }
}

/* NULL when all are in use */
static struct kk_gpu_time_block *
new_block(struct kk_device *dev)
{
   simple_mtx_lock(&dev->gpu_time.lock);
   struct kk_gpu_time_block *b = dev->gpu_time.free;
   if (b)
      dev->gpu_time.free = b->next;
   simple_mtx_unlock(&dev->gpu_time.lock);
   if (!b)
      return NULL;
   b->next = b->later = NULL;
   b->refs = 1;
   b->queued = b->gap = false;
   b->used = b->count = b->shaders = 0;
   return b;
}

/* queue: it is done with the block, not the recording. */
static void
unref_block(struct kk_device *dev, struct kk_gpu_time_block *b, bool queue)
{
   simple_mtx_lock(&dev->gpu_time.lock);
   if (queue)
      b->queued = false;
   if (--b->refs == 0) {
      b->next = dev->gpu_time.free;
      dev->gpu_time.free = b;
   }
   simple_mtx_unlock(&dev->gpu_time.lock);
}

/* An entry with room for this many stamps behind it, or NULL. When the blocks are
 * used up, the whole recording is left out. */
static struct entry *
new_entry(struct kk_cmd_buffer *cmd, unsigned stamps)
{
   struct kk_gpu_time_cmd *t = &cmd->gpu_time;
   if (!t->last)
      return NULL;
   if (t->last->used + stamps > STAMPS) {
      struct kk_gpu_time_block *b = new_block(kk_cmd_buffer_device(cmd));
      if (!b) {
         t->last = NULL;
         t->left_out = true;
         return NULL;
      }
      t->last->next = b;
      t->last = b;
   }
   struct entry *e = &t->last->entries[t->last->count++];
   *e = (struct entry){.stamp = NO_STAMP, .fragment = NO_STAMP};
   return e;
}

void
kk_gpu_time_begin(struct kk_cmd_buffer *cmd, bool first)
{
   if (first) {
      cmd->gpu_time = (struct kk_gpu_time_cmd){0};
      if (likely(!kk_cmd_buffer_device(cmd)->gpu_time.blocks) || !gpu_time_now())
         return;
      if (cmd->profile)
         cmd->profile->counts.gpu_buffers = 1;
      /* One that runs twice at a time would write its stamps twice. */
      if (!cmd->simultaneous_use)
         cmd->gpu_time.first = cmd->gpu_time.last =
            new_block(kk_cmd_buffer_device(cmd));
      cmd->gpu_time.left_out = !cmd->gpu_time.first;
   }
   struct entry *e = new_entry(cmd, 1);
   if (!e)
      return;
   struct kk_gpu_time_block *b = cmd->gpu_time.last;
   e->start = true;
   e->answer = !first;
   e->stamp = b->used++;
   kosm_command_write_timestamp(cmd->metal.cmd_buf, b->heap, b->base + e->stamp);
}

/* The entry for work in the open compute encoder, with its stamp */
static struct entry *
work_entry(struct kk_cmd_buffer *cmd)
{
   if (likely(!cmd->gpu_time.last) || !cmd->metal.compute)
      return NULL;
   struct entry *e = new_entry(cmd, 1);
   if (!e)
      return NULL;
   struct kk_gpu_time_block *b = cmd->gpu_time.last;
   e->stamp = b->used++;
   /* A precise one waits for all work of the encoder before it. */
   mtl_compute_write_timestamp(cmd->metal.compute, b->heap, b->base + e->stamp, true);
   return e;
}

void
kk_gpu_time_work(struct kk_cmd_buffer *cmd, const char *format, ...)
{
   struct entry *e = work_entry(cmd);
   if (likely(!e))
      return;
   va_list args;
   va_start(args, format);
   vsnprintf(e->name, sizeof(e->name), format, args);
   va_end(args);
}

void
kk_gpu_time_rays(struct kk_cmd_buffer *cmd, const uint32_t *shader,
                 const uint32_t *size, uint32_t stages, bool parts)
{
   struct entry *e = work_entry(cmd);
   if (likely(!e))
      return;
   char dims[40] = "indirect";
   if (size)
      snprintf(dims, sizeof(dims), "%ux%ux%u", size[0], size[1], size[2]);
   snprintf(e->name, sizeof(e->name), "%s, pipeline of %u stages%s", dims, stages,
            parts ? ", in parts" : "");
   e->rays = true;
   e->shader = shader;
}

uint32_t *
kk_gpu_time_shader(struct kk_cmd_buffer *cmd, uint64_t *addr)
{
   struct kk_gpu_time_block *b = cmd->gpu_time.last;
   if (likely(!b) || b->shaders == STAMPS)
      return NULL;
   const uint32_t at = STAMP_BYTES + b->shaders++ * sizeof(uint32_t);
   uint32_t *word = (uint32_t *)((char *)b->times + at);
   *word = 0;
   *addr = b->addr + at;
   return word;
}

static const char *
format_name(const struct kk_attachment *att)
{
   return att->iview ? vk_Format_to_str(att->vk_format) + strlen("VK_FORMAT_")
                     : "none";
}

void
kk_gpu_time_before_end(struct kk_cmd_buffer *cmd, bool render)
{
   if (likely(!cmd->gpu_time.last))
      return;
   if (render) {
      /* What runs before the pass has its place in front of it. */
      struct entry *before = new_entry(cmd, 1);
      struct kk_gpu_time_block *b = cmd->gpu_time.last;
      if (!before)
         return;
      if (kosm_hoist_write_timestamp(cmd->metal.render, b->heap,
                                     b->base + b->used)) {
         before->stamp = b->used++;
         snprintf(before->name, sizeof(before->name),
                  "compute for the draws of a pass, before it");
      } else {
         b->count--;
      }
   }
   struct entry *e = new_entry(cmd, 2);
   if (!e)
      return;
   struct kk_gpu_time_block *b = cmd->gpu_time.last;
   if (!render) {
      snprintf(e->name, sizeof(e->name), "other compute, copies");
      return;
   }
   const struct kk_rendering_state *r = &cmd->state.gfx.render;
   unsigned colors = 0;
   const struct kk_attachment *first = NULL;
   for (uint32_t i = 0; i < r->color_att_count; i++) {
      if (!r->color_att[i].iview)
         continue;
      if (!colors++)
         first = &r->color_att[i];
   }
   snprintf(e->name, sizeof(e->name), "pass %ux%ux%u, %u colour%s%s, depth %s%s",
            r->area.extent.width, r->area.extent.height,
            r->view_mask ? util_bitcount(r->view_mask) : MAX2(r->layer_count, 1),
            colors, colors == 1 ? " " : colors ? "s, first " : "s",
            colors ? format_name(first) : "", format_name(&r->depth_att),
            cmd->in_meta ? ", driver's own" : "");
   e->draws = cmd->gpu_time.draws;
   cmd->gpu_time.draws = 0;
   e->fragment = b->used++;
   mtl_render_write_timestamp(cmd->metal.render, MTL_RENDER_STAGE_FRAGMENT,
                              b->heap, b->base + e->fragment);
}

/* The entry is the last one: nothing comes between. */
void
kk_gpu_time_after_end(struct kk_cmd_buffer *cmd, bool render)
{
   struct kk_gpu_time_block *b = cmd->gpu_time.last;
   if (likely(!b) || !b->count)
      return;
   struct entry *e = &b->entries[b->count - 1];
   if (e->stamp != NO_STAMP || b->used >= STAMPS)
      return;
   e->stamp = b->used++;
   kosm_command_write_timestamp(cmd->metal.cmd_buf, b->heap, b->base + e->stamp);
}

void
kk_gpu_time_release(struct kk_device *dev, struct kk_cmd_buffer *cmd)
{
   struct kk_gpu_time_block *b = cmd->gpu_time.first;
   while (b) {
      /* Of a free block, next is the next free one. */
      struct kk_gpu_time_block *next = b->next;
      unref_block(dev, b, false);
      b = next;
   }
   cmd->gpu_time = (struct kk_gpu_time_cmd){0};
}

void
kk_gpu_time_submit(struct kk_queue *queue, struct kk_cmd_buffer *cmd)
{
   struct kk_gpu_time_queue *q = &queue->gpu_time;
   struct kk_device *dev = kk_queue_device(queue);
   if (cmd->profile && (cmd->gpu_time.first || cmd->gpu_time.left_out)) {
      q->frames += cmd->profile->counts.swap;
      q->buffers++;
   }
   if (!cmd->gpu_time.first || cmd->gpu_time.left_out) {
      q->gap = true; /* its work would count for the next one */
      q->left_out += cmd->gpu_time.left_out;
      return;
   }
   simple_mtx_lock(&dev->gpu_time.lock);
   for (struct kk_gpu_time_block *b = cmd->gpu_time.first; b; b = b->next) {
      if (b->queued) {
         /* Submitted again before the times of the last run were read */
         q->again++;
         q->gap = true;
         continue;
      }
      b->refs++;
      b->queued = true;
      b->gap = q->gap;
      b->commit = UINT64_MAX;
      b->later = NULL;
      q->gap = false;
      if (q->newest)
         q->newest->later = b;
      else
         q->oldest = b;
      q->newest = b;
      if (!q->uncommitted)
         q->uncommitted = b;
   }
   simple_mtx_unlock(&dev->gpu_time.lock);
}

static void
add(struct kk_gpu_time_queue *q, const struct entry *e, uint64_t ticks,
    uint64_t by_fragment)
{
   char name[NAME_LEN];
   if (e->rays)
      snprintf(name, sizeof(name), "rays %08x, %.60s",
               e->shader ? p_atomic_read(e->shader) : 0u, e->name);
   else
      memcpy(name, e->name, sizeof(name));
   if (!q->sums)
      q->sums = _mesa_hash_table_create(NULL, _mesa_hash_string,
                                        _mesa_key_string_equal);
   if (!q->sums)
      return;
   struct hash_entry *h = _mesa_hash_table_search(q->sums, name);
   struct sum *s = h ? h->data : calloc(1, sizeof(*s));
   if (!s)
      return;
   if (!h) {
      memcpy(s->name, name, sizeof(s->name));
      _mesa_hash_table_insert(q->sums, s->name, s);
   }
   s->ticks += ticks;
   s->by_fragment += by_fragment;
   s->times++;
   s->draws += e->draws;
}

/* How much later than all before it this is done */
static uint64_t
later_by(uint64_t *latest, uint64_t at)
{
   const uint64_t by = at > *latest ? at - *latest : 0;
   *latest = MAX2(*latest, at);
   return by;
}

static void
read_block(struct kk_gpu_time_queue *q, const struct kk_gpu_time_block *b)
{
   const uint64_t *times = b->times;
   const uint64_t before = b->gap ? 0 : q->latest;
   for (uint32_t i = 0; i < b->count; i++) {
      const struct entry *e = &b->entries[i];
      const uint64_t at = e->stamp == NO_STAMP ? 0 : times[e->stamp];
      const uint64_t fragment =
         e->fragment == NO_STAMP ? at : times[e->fragment];
      /* Commands that were recorded in case of need and never submitted have
       * none, or one from an earlier use of the heap. */
      if (!at || at == UINT64_MAX || at < before) {
         q->missing++;
         continue;
      }
      if (!q->latest || (b->gap && !i)) {
         q->latest = q->latest_fragment = at;
         continue;
      }
      const uint64_t ticks = later_by(&q->latest, at);
      const uint64_t by_fragment = later_by(
         &q->latest_fragment, fragment && fragment != UINT64_MAX ? fragment : at);
      q->all += ticks;
      q->stamps++;
      if (e->start)
         *(e->answer ? &q->answer : &q->idle) += ticks;
      else
         add(q, e, ticks, by_fragment);
   }
}

static void
print_sums(struct kk_queue *queue, uint64_t now)
{
   struct kk_gpu_time_queue *q = &queue->gpu_time;
   FILE *out = kk_profile_out();
   const double us =
      1e6 / MAX2(mtl_device_timestamp_frequency(kk_queue_device(queue)->mtl_handle), 1);
   if (q->stamps || q->missing || q->left_out)
      fprintf(out,
              "kosm-gpu-v1 q=%u ms=%" PRIu64 " frames=%" PRIu64
              " all_us=%.0f idle_us=%.0f answer_us=%.0f stamps=%" PRIu64
              " missing=%" PRIu64 " again=%" PRIu64 " buffers=%" PRIu64
              " left_out=%" PRIu64 "\n",
              q->id, now, q->frames, q->all * us, q->idle * us, q->answer * us,
              q->stamps, q->missing, q->again, q->buffers, q->left_out);
   if (q->sums) {
      hash_table_foreach(q->sums, h) {
         const struct sum *s = h->data;
         fprintf(out,
                 "kosm-gpu-row-v1 q=%u us=%.0f fragment_us=%.0f times=%" PRIu64
                 " draws=%" PRIu64 " name=%s\n",
                 q->id, s->ticks * us, s->by_fragment * us,
                 s->times, s->draws, s->name);
         free(h->data);
      }
      _mesa_hash_table_clear(q->sums, NULL);
   }
   fflush(out);
   q->all = q->idle = q->answer = q->frames = 0;
   q->stamps = q->missing = q->again = q->buffers = q->left_out = 0;
   q->printed_ms = now;
}

/* The time stamps are copied to memory by commands of their own, when the ones
 * that wrote them are done: so nothing in the program's has to wait for that. */
void
kk_gpu_time_collect(struct kk_queue *queue)
{
   struct kk_gpu_time_queue *q = &queue->gpu_time;
   if (likely(!q->oldest && !q->sums && !q->left_out))
      return;
   struct kk_device *dev = kk_queue_device(queue);
   const uint64_t now = os_time_get_nano() / 1000000;
   if (!q->id) {
      static uint32_t ids;
      q->id = p_atomic_inc_return(&ids);
      q->printed_ms = now;
   }
   for (struct kk_gpu_time_block *b = q->uncommitted; b; b = b->later)
      b->commit = kosm_queue_last_commit(queue->mtl_handle);
   q->uncommitted = NULL;

   if (q->copying && kosm_queue_has_completed(queue->mtl_handle, q->copy)) {
      /* All before the first is free again: a launch's ID may be in the block
       * before its stamp's. */
      const struct kk_gpu_time_block *read = q->oldest;
      for (uint32_t i = 0; i < q->copying; i++, read = read->later)
         read_block(q, read);
      for (; q->copying; q->copying--) {
         struct kk_gpu_time_block *b = q->oldest;
         q->oldest = b->later;
         if (!q->oldest)
            q->newest = NULL;
         unref_block(dev, b, true);
      }
   }
   if (!q->copying && q->oldest &&
       kosm_queue_has_completed(queue->mtl_handle, q->oldest->commit)) {
      mtl_command_buffer *copy = mtl_new_command_buffer(dev->mtl_handle);
      if (copy) {
         kk_device_make_resources_resident(dev);
         mtl_begin_command_buffer(copy, NULL);
         for (struct kk_gpu_time_block *b = q->oldest;
              b && kosm_queue_has_completed(queue->mtl_handle, b->commit);
              b = b->later) {
            memset(b->times, 0, STAMP_BYTES);
            mtl_command_resolve_counter_heap(copy, b->heap, b->base, b->used,
                                             b->addr);
            q->copying++;
         }
         mtl_end_command_buffer(copy);
         mtl_command_queue_commit(queue->mtl_handle, &copy, 1, NULL);
         mtl_release(copy);
         q->copy = kosm_queue_last_commit(queue->mtl_handle);
      }
   }
   if (now - q->printed_ms >= PRINT_MS)
      print_sums(queue, now);
}

void
kk_gpu_time_queue_finish(struct kk_queue *queue)
{
   struct kk_gpu_time_queue *q = &queue->gpu_time;
   /* The queue is done with all work. What is left takes two rounds at most: the
    * copy that is under way, and one of the rest. */
   for (unsigned ms = 0; q->oldest && ms < 1000 &&
                         !mtl_device_is_lost(kk_queue_device(queue)->mtl_handle);
        ms++) {
      kk_gpu_time_collect(queue);
      if (q->oldest)
         os_time_sleep(1000);
   }
   if (q->sums || q->left_out)
      print_sums(queue, os_time_get_nano() / 1000000);
   _mesa_hash_table_destroy(q->sums, NULL);
   while (q->oldest) {
      struct kk_gpu_time_block *b = q->oldest;
      q->oldest = b->later;
      unref_block(kk_queue_device(queue), b, true);
   }
   *q = (struct kk_gpu_time_queue){0};
}

void
kk_gpu_time_device_finish(struct kk_device *dev)
{
   for (uint32_t h = 0; h < KK_GPU_TIME_HEAPS && dev->gpu_time.heaps[h]; h++)
      mtl_release(dev->gpu_time.heaps[h]);
   if (dev->gpu_time.bo)
      kk_destroy_bo(dev, dev->gpu_time.bo);
   free(dev->gpu_time.blocks);
   simple_mtx_destroy(&dev->gpu_time.lock);
}
#endif
