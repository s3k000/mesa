/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "kk_rt_table.h"

#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_rt_pipeline.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "util/hash_table.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/rb_tree.h"
#include "util/set.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include <stdlib.h>

/* What was found of a record */
enum kk_rt_look {
   LOOK_NO_BUFFER,   /* no buffer has the address */
   LOOK_NO_MEMORY,   /* a buffer that the CPU cannot read */
   LOOK_NO_HANDLE,   /* readable, and no group of ours in it */
   LOOK_HANDLE,      /* id is what stands there */
};

struct kk_rt_seen {
   enum kk_rt_look look;
   uint32_t id;
};

struct kk_rt_copy {
   uint64_t src, dst, size;
};

struct kk_rt_record {
   uint64_t address;
   uint32_t id;
};

struct kk_rt_launch {
   uint64_t record;
   uint32_t slot, serial;
   uint32_t pipeline, stages;
   uint32_t copies; /* of the command buffer, before the launch */
   struct kk_rt_seen recorded, submitted, copied;
};

#define KK_RT_LAUNCH_SLOTS 4096u
/* Copies are looked through for records up to this size. */
#define KK_RT_TABLE_MAX_BYTES (8u << 20)

struct kk_rt_tables {
   simple_mtx_t lock;
   struct rb_tree buffers; /* struct kk_buffer.rt_table */
   uint64_t largest;
   struct kk_bo *found; /* a word for each slot: the ID, ~0 for none */
   uint32_t next;
   struct kk_rt_launch pending[KK_RT_LAUNCH_SLOTS]; /* serial 0: none */
   uint32_t first; /* the oldest serial that may be pending */
   struct set *shaders;             /* launched, by their IDs */
   struct set *raygens;             /* of all pipelines, by their IDs */
   struct hash_table_u64 *records;  /* IDs by the address a copy wrote them to */
   struct util_dynarray gone;       /* uint64_t, for follow_copy */
   uint32_t launches, by_record, by_submit, by_copy, by_none;
   struct hash_table_u64 *pipelines; /* struct kk_rt_noted, by their cookies */
   uint32_t new_parts; /* since the last pipeline, and when the first came */
   int64_t first_part;
   struct kk_rt_noted *last; /* the last one launched for the first time */
};

struct kk_rt_noted {
   uint32_t cookie, stages;
   int64_t made;
   uint32_t launches; /* recorded */
};

void
kk_rt_tables_init(struct kk_device *dev)
{
   dev->rt.tables = NULL;
   if (!kk_rt_stats() || !dev->vk.enabled_features.rayTracingPipeline)
      return;
   struct kk_rt_tables *t = calloc(1, sizeof(*t));
   if (!t)
      return;
   t->gone = UTIL_DYNARRAY_INIT;
   t->shaders = _mesa_pointer_set_create(NULL);
   t->raygens = _mesa_pointer_set_create(NULL);
   t->records = _mesa_hash_table_u64_create(NULL);
   t->pipelines = _mesa_hash_table_u64_create(NULL);
   if (!t->shaders || !t->raygens || !t->records || !t->pipelines || kk_alloc_bo(dev, &dev->vk.base,
                                  KK_RT_LAUNCH_SLOTS * sizeof(uint32_t), 256,
                                  &t->found) != VK_SUCCESS) {
      _mesa_set_destroy(t->shaders, NULL);
      _mesa_set_destroy(t->raygens, NULL);
      if (t->records)
         _mesa_hash_table_u64_destroy(t->records);
      if (t->pipelines)
         _mesa_hash_table_u64_destroy(t->pipelines);
      free(t);
      return;
   }
   memset(t->found->cpu, 0, KK_RT_LAUNCH_SLOTS * sizeof(uint32_t));
   simple_mtx_init(&t->lock, mtx_plain);
   rb_tree_init(&t->buffers);
   t->next = t->first = 1;
   dev->rt.tables = t;
}

static void
print_totals(const struct kk_rt_tables *t)
{
   mesa_logi("kk: %u ray tracing launches of %u ray generation shaders: the "
             "record was there when recorded %u, when submitted %u, in the "
             "source of a copy %u, in none of them %u",
             t->launches, t->shaders->entries, t->by_record, t->by_submit,
             t->by_copy, t->by_none);
}

/* Those that were launched, or all */
static void
print_pipelines(const struct kk_rt_tables *t, bool all)
{
   hash_table_u64_foreach(t->pipelines, e) {
      const struct kk_rt_noted *noted = e.data;
      if (all || noted->launches)
         mesa_logi("kk: ray tracing pipeline %u of %u stages had %u launches",
                   noted->cookie, noted->stages, noted->launches);
   }
}

void
kk_rt_tables_finish(struct kk_device *dev)
{
   struct kk_rt_tables *t = dev->rt.tables;
   if (!t)
      return;
   kk_rt_tables_report(dev);
   if (t->launches)
      print_totals(t);
   print_pipelines(t, true);
   hash_table_u64_foreach(t->pipelines, e)
      free(e.data);
   _mesa_hash_table_u64_destroy(t->pipelines);
   dev->rt.tables = NULL;
   kk_destroy_bo(dev, t->found);
   _mesa_set_destroy(t->shaders, NULL);
   _mesa_set_destroy(t->raygens, NULL);
   _mesa_hash_table_u64_destroy(t->records);
   util_dynarray_fini(&t->gone);
   simple_mtx_destroy(&t->lock);
   free(t);
}

/* rb_tree puts what compares as less after the node: turned round, so that the
 * tree is in the order of the addresses. */
static int
cmp_address(const struct rb_node *node, const void *key)
{
   const uint64_t at =
      rb_node_data(struct kk_buffer, node, rt_table)->vk.device_address;
   const uint64_t address = *(const uint64_t *)key;
   return at < address ? 1 : at > address ? -1 : 0;
}

static int
cmp_buffer(const struct rb_node *a, const struct rb_node *b)
{
   return cmp_address(
      a, &rb_node_data(struct kk_buffer, b, rt_table)->vk.device_address);
}

void
kk_rt_tables_note_buffer(struct kk_device *dev, struct kk_buffer *buffer)
{
   struct kk_rt_tables *t = dev->rt.tables;
   if (!t || buffer->is_rt_table || !buffer->vk.device_address)
      return;
   simple_mtx_lock(&t->lock);
   rb_tree_insert(&t->buffers, &buffer->rt_table, cmp_buffer);
   buffer->is_rt_table = true;
   t->largest = MAX2(t->largest, buffer->vk.size);
   simple_mtx_unlock(&t->lock);
}

void
kk_rt_tables_forget_buffer(struct kk_device *dev, struct kk_buffer *buffer)
{
   struct kk_rt_tables *t = dev->rt.tables;
   if (!t || !buffer->is_rt_table)
      return;
   simple_mtx_lock(&t->lock);
   rb_tree_remove(&t->buffers, &buffer->rt_table);
   buffer->is_rt_table = false;
   simple_mtx_unlock(&t->lock);
}

/* The bytes at an address and how many there are, or NULL. Under the lock, which
 * keeps the buffer there. */
static const uint8_t *
bytes_at(struct kk_rt_tables *t, uint64_t address, uint64_t *left,
         enum kk_rt_look *why)
{
   struct rb_node *node = NULL;
   for (struct rb_node *x = t->buffers.root; x;) {
      if (cmp_address(x, &address) >= 0) {
         node = x;
         x = x->right;
      } else {
         x = x->left;
      }
   }
   /* Buffers may lie over each other: down to where none reaches it. */
   for (; node; node = rb_node_prev(node)) {
      const struct kk_buffer *buffer =
         rb_node_data(struct kk_buffer, node, rt_table);
      const uint64_t skipped = address - buffer->vk.device_address;
      if (skipped >= t->largest)
         break;
      if (skipped > buffer->vk.size ||
          buffer->vk.size - skipped < sizeof(struct kk_rt_group_handle))
         continue;
      const uint8_t *cpu =
         buffer->metal.handle ? mtl_get_contents(buffer->metal.handle) : NULL;
      if (cpu) {
         *left = buffer->vk.size - skipped;
         return cpu + kk_buffer_mtl_offset(buffer, skipped);
      }
      if (why)
         *why = LOOK_NO_MEMORY;
   }
   return NULL;
}

static struct kk_rt_seen
look_at(struct kk_rt_tables *t, uint64_t address)
{
   struct kk_rt_seen seen = {LOOK_NO_BUFFER, 0};
   uint64_t left = 0;
   const uint8_t *cpu = bytes_at(t, address, &left, &seen.look);
   if (cpu) {
      struct kk_rt_group_handle handle;
      memcpy(&handle, cpu, sizeof(handle));
      const bool ours = handle.magic == KK_RT_HANDLE_MAGIC;
      seen.look = ours ? LOOK_HANDLE : LOOK_NO_HANDLE;
      seen.id = ours ? handle.general_or_chit_id : 0;
   }
   return seen;
}

void
kk_rt_tables_note_copy(struct kk_cmd_buffer *cmd, uint64_t src, uint64_t dst,
                       uint64_t size)
{
   if (!kk_cmd_buffer_device(cmd)->rt.tables ||
       size < sizeof(struct kk_rt_group_handle))
      return;
   const struct kk_rt_copy copy = {src, dst, size};
   util_dynarray_append(&cmd->rt_copies, copy);
}

static uint32_t
ms(int64_t ns)
{
   return ns > 0 ? (uint32_t)(ns / 1000000) : 0;
}

void
kk_rt_tables_note_pipeline(struct kk_device *dev,
                           const struct kk_rt_pipeline *pipeline, int64_t began)
{
   struct kk_rt_tables *t = dev->rt.tables;
   if (!t)
      return;
   const int64_t now = os_time_get_nano();
   simple_mtx_lock(&t->lock);
   if (pipeline->is_library) {
      if (!t->new_parts++)
         t->first_part = began;
      simple_mtx_unlock(&t->lock);
      return;
   }
   struct kk_rt_noted *noted = calloc(1, sizeof(*noted));
   if (noted) {
      *noted = (struct kk_rt_noted){pipeline->pipeline_cookie,
                                    pipeline->stage_count, now, 0};
      _mesa_hash_table_u64_insert(t->pipelines, noted->cookie, noted);
   }
   mesa_logi("kk: ray tracing pipeline %u of %u stages made in %u ms, %u new "
             "parts since the last one, the first %u ms before it",
             pipeline->pipeline_cookie, pipeline->stage_count, ms(now - began),
             t->new_parts, t->new_parts ? ms(began - t->first_part) : 0);
   t->new_parts = 0;
   simple_mtx_unlock(&t->lock);
}

uint64_t
kk_rt_tables_note_launch(struct kk_cmd_buffer *cmd,
                         const struct kk_rt_pipeline *pipeline, uint64_t record)
{
   struct kk_rt_tables *t = kk_cmd_buffer_device(cmd)->rt.tables;
   if (!t)
      return 0;
   struct kk_rt_launch launch = {
      .record = record,
      .pipeline = pipeline->pipeline_cookie,
      .stages = pipeline->stage_count,
      .copies = util_dynarray_num_elements(&cmd->rt_copies, struct kk_rt_copy),
   };
   simple_mtx_lock(&t->lock);
   struct kk_rt_noted *noted =
      _mesa_hash_table_u64_search(t->pipelines, pipeline->pipeline_cookie);
   if (noted && !noted->launches++) {
      mesa_logi("kk: ray tracing pipeline %u of %u stages: first launch "
                "recorded %u ms after it was made. Until now pipeline %u had "
                "%u launches",
                noted->cookie, noted->stages,
                ms(os_time_get_nano() - noted->made),
                t->last ? t->last->cookie : 0, t->last ? t->last->launches : 0);
      t->last = noted;
   }
   launch.serial = t->next++;
   launch.recorded = look_at(t, record);
   simple_mtx_unlock(&t->lock);
   launch.slot = launch.serial % KK_RT_LAUNCH_SLOTS;
   util_dynarray_append(&cmd->rt_launches, launch);
   return kk_rt_stats_gpu() ? t->found->gpu + launch.slot * sizeof(uint32_t)
                            : 0;
}

/* What a copy brings to where it writes: the records of ray generation shaders
 * there are remembered by their address, for tables in memory that the CPU
 * cannot read and that a program writes once and launches for many frames. */
static void
follow_copy(struct kk_rt_tables *t, const struct kk_rt_copy *copy)
{
   /* Out of the way first, as the two may overlap */
   struct util_dynarray moved = UTIL_DYNARRAY_INIT;
   hash_table_u64_foreach(t->records, e) {
      if (e.key >= copy->src && e.key - copy->src < copy->size) {
         const struct kk_rt_record r = {copy->dst + (e.key - copy->src),
                                        (uint32_t)(uintptr_t)e.data};
         util_dynarray_append(&moved, r);
      }
   }
   util_dynarray_clear(&t->gone);
   hash_table_u64_foreach(t->records, e) {
      if (e.key + sizeof(struct kk_rt_group_handle) > copy->dst &&
          e.key < copy->dst + copy->size)
         util_dynarray_append(&t->gone, e.key);
   }
   util_dynarray_foreach(&t->gone, uint64_t, key)
      _mesa_hash_table_u64_remove(t->records, *key);

   uint64_t left = 0;
   const uint8_t *cpu = bytes_at(t, copy->src, &left, NULL);
   if (cpu && copy->size > KK_RT_TABLE_MAX_BYTES) {
      /* No table, but something else in the place of one */
   } else if (cpu && t->raygens->entries) {
      left = MIN2(left, copy->size);
      /* Records lie at multiples of the handle's size in the GPU's memory */
      for (uint64_t at = align64(copy->dst, KK_RT_HANDLE_ALIGN) - copy->dst;
           at + sizeof(struct kk_rt_group_handle) <= left;
           at += KK_RT_HANDLE_ALIGN) {
         struct kk_rt_group_handle handle;
         memcpy(&handle, cpu + at, sizeof(handle));
         if (handle.magic == KK_RT_HANDLE_MAGIC &&
             _mesa_set_search(t->raygens, (void *)(uintptr_t)
                                             handle.general_or_chit_id))
            _mesa_hash_table_u64_insert(
               t->records, copy->dst + at,
               (void *)(uintptr_t)handle.general_or_chit_id);
      }
   } else {
      util_dynarray_foreach(&moved, struct kk_rt_record, r) {
         if (r->address + sizeof(struct kk_rt_group_handle) <=
             copy->dst + copy->size)
            _mesa_hash_table_u64_insert(t->records, r->address,
                                        (void *)(uintptr_t)r->id);
      }
   }
   util_dynarray_fini(&moved);
}

static const char *
say(const struct kk_rt_seen *seen, uint32_t id)
{
   switch (seen->look) {
   case LOOK_NO_BUFFER:
      return "no buffer";
   case LOOK_NO_MEMORY:
      return "memory the CPU cannot read";
   case LOOK_NO_HANDLE:
      return "not there yet";
   default:
      /* "right" is a word of the GPU's. */
      return seen->id != id ? "another shader"
             : kk_rt_stats_gpu() ? "right" : "there";
   }
}

/* A launch and its shader: what the GPU found, or without that what the CPU
 * knows, 0 for nothing. Under the lock. */
static void
count_launch(struct kk_rt_tables *t, const struct kk_rt_launch *launch,
             uint32_t id)
{
   /* A game may be ended before the end */
   if (++t->launches % 1024 == 0)
      print_pipelines(t, false);
   const bool recorded =
      launch->recorded.look == LOOK_HANDLE && launch->recorded.id == id;
   const bool submitted =
      launch->submitted.look == LOOK_HANDLE && launch->submitted.id == id;
   const bool copied =
      launch->copied.look == LOOK_HANDLE && launch->copied.id == id;
   t->by_record += recorded;
   t->by_submit += submitted;
   t->by_copy += copied;
   t->by_none += !recorded && !submitted && !copied;
   bool known = !id; /* only the GPU knows then */
   if (id)
      _mesa_set_search_or_add(t->shaders, (void *)(uintptr_t)id, &known);
   if (!known) {
      mesa_logi("kk: ray generation shader %08x launched for the first "
                "time, number %u, pipeline %u of %u stages. Its record "
                "when recorded: %s, when submitted: %s, from the copies up "
                "to it: %s",
                id, t->shaders->entries, launch->pipeline, launch->stages,
                say(&launch->recorded, id), say(&launch->submitted, id),
                say(&launch->copied, id));
   }
   if (!known || t->launches % 4096 == 0)
      print_totals(t);
}

/* Before the command buffer is handed over: what the copies read is there now,
 * what they write is not. */
void
kk_rt_tables_submit(struct kk_cmd_buffer *cmd)
{
   struct kk_rt_tables *t = kk_cmd_buffer_device(cmd)->rt.tables;
   if (!t)
      return;
   const struct kk_rt_copy *copies = util_dynarray_begin(&cmd->rt_copies);
   const uint32_t count =
      util_dynarray_num_elements(&cmd->rt_copies, struct kk_rt_copy);
   uint32_t done = 0;
   simple_mtx_lock(&t->lock);
   util_dynarray_foreach(&cmd->rt_launches, struct kk_rt_launch, launch) {
      while (done < launch->copies)
         follow_copy(t, &copies[done++]);
      if (cmd->submitted)
         continue;
      launch->submitted = look_at(t, launch->record);
      void *id = _mesa_hash_table_u64_search(t->records, launch->record);
      launch->copied = (struct kk_rt_seen){id ? LOOK_HANDLE : LOOK_NO_HANDLE,
                                           (uint32_t)(uintptr_t)id};
      if (kk_rt_stats_gpu()) {
         p_atomic_set((uint32_t *)t->found->cpu + launch->slot, 0u);
         t->pending[launch->slot] = *launch;
      } else {
         /* What a copy brought is newer than what stands there now. */
         count_launch(t, launch,
                      id ? launch->copied.id : launch->submitted.id);
      }
   }
   while (done < count)
      follow_copy(t, &copies[done++]);
   simple_mtx_unlock(&t->lock);
}

void
kk_rt_tables_note_raygen(struct kk_device *dev, uint32_t id)
{
   struct kk_rt_tables *t = dev->rt.tables;
   if (!t)
      return;
   simple_mtx_lock(&t->lock);
   _mesa_set_add(t->raygens, (void *)(uintptr_t)id);
   simple_mtx_unlock(&t->lock);
}

void
kk_rt_tables_forget_cmd(struct kk_cmd_buffer *cmd, bool finish)
{
   util_dynarray_clear(&cmd->rt_copies);
   util_dynarray_clear(&cmd->rt_launches);
   if (finish) {
      util_dynarray_fini(&cmd->rt_copies);
      util_dynarray_fini(&cmd->rt_launches);
   }
}

void
kk_rt_tables_report(struct kk_device *dev)
{
   struct kk_rt_tables *t = dev->rt.tables;
   if (likely(!t) || !kk_rt_stats_gpu())
      return;
   simple_mtx_lock(&t->lock);
   if (t->next - t->first > KK_RT_LAUNCH_SLOTS)
      t->first = t->next - KK_RT_LAUNCH_SLOTS;
   bool all_before = true;
   for (uint32_t serial = t->first; serial != t->next; serial++) {
      struct kk_rt_launch *launch = &t->pending[serial % KK_RT_LAUNCH_SLOTS];
      const uint32_t id =
         launch->serial == serial
            ? p_atomic_read((uint32_t *)t->found->cpu + launch->slot)
            : 0;
      if (!id) {
         all_before = false;
         continue;
      }
      if (all_before)
         t->first = serial + 1;
      launch->serial = 0;
      count_launch(t, launch, id);
   }
   simple_mtx_unlock(&t->lock);
}
