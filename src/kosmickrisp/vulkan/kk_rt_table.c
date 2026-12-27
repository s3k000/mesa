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
#include "kk_rt_split.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "util/hash_table.h"
#include "util/list.h"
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
   uint64_t src, dst, size; /* src 0: something else was written there */
};

/* A place in memory where a record is, or where a launch once read one */
struct kk_rt_record {
   struct rb_node node;   /* in kk_rt_tables.records, where `used` */
   struct list_head age;  /* in kk_rt_tables.ages, the oldest first */
   uint64_t address;
   uint32_t id;  /* the ray generation shader's, or 0 when it is not known */
   uint8_t sure; /* how often the GPU found it, or RECORD_COPIED */
   bool used, launched;
};
#define RECORD_COPIED 0xffu
/* What only the GPU has said is believed when it said so this often in a row:
 * nobody saw how the record came there. */
#define RECORD_SURE 3u
#define KK_RT_RECORDS 16384u

struct kk_rt_launch {
   uint64_t record;
   uint32_t slot, serial;
   uint32_t pipeline, stages;
   uint32_t copies; /* of the command buffer, before the launch */
   struct kk_rt_seen recorded, submitted, copied;
   uint32_t guess;    /* the shader's ID when submitted, or 0 */
   uint32_t followed; /* kk_rt_tables.followed behind the command buffer */
};

#define KK_RT_LAUNCH_SLOTS 4096u
/* Most copies bring no table. One that does has a handle of ours near its start,
 * and is looked through as long as there are ray generation shaders in it. */
#define KK_RT_TABLE_HEAD_BYTES 512u
#define KK_RT_TABLE_GAP_BYTES  (64u << 10)
#define KK_RT_TABLE_MAX_BYTES  (8u << 20)
/* Buffers that lie over each other, looked at for an address */
#define KK_RT_TABLE_BUFFERS 256u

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
   struct rb_tree records;
   struct list_head ages;
   struct kk_rt_record *pool; /* made with the first ray generation shader */
   bool active;               /* there is one: before, nothing is followed */
   uint32_t followed;         /* copies, and what else was written */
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

static void
free_tables(struct kk_device *dev, struct kk_rt_tables *t)
{
   if (t->found)
      kk_destroy_bo(dev, t->found);
   _mesa_set_destroy(t->shaders, NULL);
   _mesa_set_destroy(t->raygens, NULL);
   if (t->pipelines)
      _mesa_hash_table_u64_destroy(t->pipelines);
   free(t->pool);
   free(t);
}

void
kk_rt_tables_init(struct kk_device *dev)
{
   dev->rt.tables = NULL;
   if ((!kk_rt_stats() && kk_rt_split_mode() != KK_RT_SPLIT_RULE) ||
       !dev->vk.enabled_features.rayTracingPipeline)
      return;
   struct kk_rt_tables *t = calloc(1, sizeof(*t));
   if (!t)
      return;
   t->shaders = _mesa_pointer_set_create(NULL);
   t->raygens = _mesa_pointer_set_create(NULL);
   t->pipelines = _mesa_hash_table_u64_create(NULL);
   if (!t->shaders || !t->raygens || !t->pipelines ||
       (kk_rt_stats() &&
        kk_alloc_bo(dev, &dev->vk.base, KK_RT_LAUNCH_SLOTS * sizeof(uint32_t),
                    256, &t->found) != VK_SUCCESS)) {
      t->found = NULL;
      free_tables(dev, t);
      return;
   }
   if (t->found)
      memset(t->found->cpu, 0, KK_RT_LAUNCH_SLOTS * sizeof(uint32_t));
   simple_mtx_init(&t->lock, mtx_plain);
   rb_tree_init(&t->buffers);
   rb_tree_init(&t->records);
   list_inithead(&t->ages);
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
   dev->rt.tables = NULL;
   simple_mtx_destroy(&t->lock);
   free_tables(dev, t);
}

/* Records, in the order of their addresses, turned round as cmp_address */
static int
cmp_record(const struct rb_node *node, const void *key)
{
   const uint64_t at = rb_node_data(struct kk_rt_record, node, node)->address;
   const uint64_t address = *(const uint64_t *)key;
   return at < address ? 1 : at > address ? -1 : 0;
}

static int
cmp_records(const struct rb_node *a, const struct rb_node *b)
{
   return cmp_record(a, &rb_node_data(struct kk_rt_record, b, node)->address);
}

static struct kk_rt_record *
find_record(struct kk_rt_tables *t, uint64_t address)
{
   struct rb_node *n = rb_tree_search(&t->records, &address, cmp_record);
   return n ? rb_node_data(struct kk_rt_record, n, node) : NULL;
}

/* The first one at the address or behind it */
static struct kk_rt_record *
record_from(struct kk_rt_tables *t, uint64_t address)
{
   struct rb_node *found = NULL;
   for (struct rb_node *x = t->records.root; x;) {
      if (rb_node_data(struct kk_rt_record, x, node)->address >= address) {
         found = x;
         x = x->left;
      } else {
         x = x->right;
      }
   }
   return found ? rb_node_data(struct kk_rt_record, found, node) : NULL;
}

static struct kk_rt_record *
next_record(struct kk_rt_record *r)
{
   struct rb_node *n = rb_node_next(&r->node);
   return n ? rb_node_data(struct kk_rt_record, n, node) : NULL;
}

static void
drop_record(struct kk_rt_tables *t, struct kk_rt_record *r)
{
   rb_tree_remove(&t->records, &r->node);
   r->used = false;
   list_move_to(&r->age, &t->ages);
}

/* The one at the address, or in place of the oldest. NULL when nothing is
 * followed. */
static struct kk_rt_record *
make_record(struct kk_rt_tables *t, uint64_t address)
{
   if (!t->pool)
      return NULL;
   struct kk_rt_record *r = find_record(t, address);
   if (!r) {
      r = list_first_entry(&t->ages, struct kk_rt_record, age);
      if (r->used)
         rb_tree_remove(&t->records, &r->node);
      r->address = address;
      r->id = 0;
      r->sure = 0;
      r->launched = false;
      r->used = true;
      rb_tree_insert(&t->records, &r->node, cmp_records);
   }
   list_del(&r->age);
   list_addtail(&r->age, &t->ages);
   return r;
}

/* Something is written over the memory, or it is given back. Where launches read
 * records is worth knowing for what comes there next. */
static void
forget_records(struct kk_rt_tables *t, uint64_t address, uint64_t size,
               bool for_good)
{
   const uint64_t before = sizeof(struct kk_rt_group_handle) - 1u;
   struct kk_rt_record *next;
   for (struct kk_rt_record *r =
           record_from(t, address > before ? address - before : 0);
        r && (r->address < address || r->address - address < size); r = next) {
      next = next_record(r);
      if (r->launched && !for_good) {
         r->id = 0;
         r->sure = 0;
      } else {
         drop_record(t, r);
      }
   }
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
   if (t->active)
      forget_records(t, buffer->vk.device_address, buffer->vk.size, true);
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
   uint32_t looks = KK_RT_TABLE_BUFFERS;
   for (; node && looks; node = rb_node_prev(node), looks--) {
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
   const struct kk_rt_tables *t = kk_cmd_buffer_device(cmd)->rt.tables;
   if (likely(!t) || !p_atomic_read(&t->active) || !size)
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
   if (!t || !kk_rt_stats())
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
   if (!kk_rt_stats()) {
      util_dynarray_append(&cmd->rt_launches, launch);
      return 0;
   }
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

/* Memory may hold anything, and the set takes no 0. Under the lock. */
static bool
is_raygen(const struct kk_rt_tables *t, uint32_t id)
{
   return id && _mesa_set_search(t->raygens, (void *)(uintptr_t)id);
}

static uint32_t
raygen_at(const struct kk_rt_tables *t, const uint8_t *cpu, bool *ours)
{
   struct kk_rt_group_handle handle;
   memcpy(&handle, cpu, offsetof(struct kk_rt_group_handle, anyhit_id));
   if (handle.magic != KK_RT_HANDLE_MAGIC)
      return 0;
   *ours = true;
   const uint32_t id = handle.general_or_chit_id;
   return is_raygen(t, id) ? id : 0;
}

static void
put_copied(struct kk_rt_tables *t, uint64_t address, uint32_t id)
{
   struct kk_rt_record *r = make_record(t, address);
   if (r) {
      r->id = id;
      r->sure = id ? RECORD_COPIED : 0;
   }
}

/* Takes the records out of `left` bytes that go to dst. */
static void
read_table(struct kk_rt_tables *t, const uint8_t *cpu, uint64_t dst,
           uint64_t left)
{
   const uint32_t handle = sizeof(struct kk_rt_group_handle);
   bool ours = false;
   /* Where launches read before, however far into the copy that is */
   for (struct kk_rt_record *r = record_from(t, dst);
        r && r->address - dst < left; r = next_record(r)) {
      const uint64_t at = r->address - dst;
      if (r->launched && left - at >= handle) {
         r->id = raygen_at(t, cpu + at, &ours);
         r->sure = r->id ? RECORD_COPIED : 0;
      }
   }
   ours = false;
   left = MIN2(left, KK_RT_TABLE_MAX_BYTES);
   /* Records lie at multiples of the handle's size in the GPU's memory */
   uint64_t at = align64(dst, KK_RT_HANDLE_ALIGN) - dst;
   uint64_t end = at + KK_RT_TABLE_HEAD_BYTES;
   for (; at + handle <= left && at < end; at += KK_RT_HANDLE_ALIGN) {
      const bool before = ours;
      const uint32_t id = raygen_at(t, cpu + at, &ours);
      if (id)
         put_copied(t, dst + at, id);
      if (id || ours != before)
         end = at + KK_RT_TABLE_GAP_BYTES;
   }
}

/* What a copy brings to where it writes: the records of ray generation shaders
 * there are remembered by their address, for tables in memory that the CPU
 * cannot read and that a program writes once and launches for many frames. */
static void
follow_copy(struct kk_rt_tables *t, const struct kk_rt_copy *copy)
{
   t->followed++;
   if (!copy->src) {
      forget_records(t, copy->dst, copy->size, false);
      return;
   }
   /* Out of the way first, as the two may overlap */
   struct moved {
      uint64_t address;
      uint32_t id;
      uint8_t sure;
   };
   struct util_dynarray moved = UTIL_DYNARRAY_INIT;
   for (const struct kk_rt_record *r = record_from(t, copy->src);
        r && r->address - copy->src < copy->size;
        r = next_record((struct kk_rt_record *)r)) {
      const uint64_t at = r->address - copy->src;
      if (r->id && copy->size - at >= sizeof(struct kk_rt_group_handle)) {
         const struct moved m = {copy->dst + at, r->id, r->sure};
         util_dynarray_append(&moved, m);
      }
   }
   forget_records(t, copy->dst, copy->size, false);

   uint64_t left = 0;
   const uint8_t *cpu = bytes_at(t, copy->src, &left, NULL);
   if (cpu)
      read_table(t, cpu, copy->dst, MIN2(left, copy->size));
   util_dynarray_foreach(&moved, struct moved, m) {
      if (cpu) {
         /* A copy into that memory may not have run yet, or the program has
          * written there since: known only when both say the same. */
         struct kk_rt_record *r = find_record(t, m->address);
         if (r && r->id != m->id)
            put_copied(t, m->address, 0);
      } else {
         struct kk_rt_record *r = make_record(t, m->address);
         if (r) {
            r->id = m->id;
            r->sure = m->sure;
         }
      }
   }
   util_dynarray_fini(&moved);
}

/* The ray generation shader that stands at the address when all has run that was
 * submitted until now, or 0 when that is not certain enough. Under the lock. */
static uint32_t
guess_at(struct kk_rt_tables *t, uint64_t address, const struct kk_rt_seen *seen)
{
   if (!address)
      return 0;
   struct kk_rt_record *r = find_record(t, address);
   uint32_t id = r && (r->sure == RECORD_COPIED || r->sure >= RECORD_SURE)
                    ? r->id : 0;
   if (seen->look == LOOK_HANDLE) {
      /* The program may have written it before or after the copy. */
      if (r && r->id && r->id != seen->id)
         return 0;
      id = seen->id;
   } else {
      r = make_record(t, address);
      if (r)
         r->launched = true;
   }
   return is_raygen(t, id) ? id : 0;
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
   if (likely(!t) || (!cmd->rt_copies.size && !cmd->rt_launches.size))
      return;
   const struct kk_rt_copy *copies = util_dynarray_begin(&cmd->rt_copies);
   const uint32_t count =
      util_dynarray_num_elements(&cmd->rt_copies, struct kk_rt_copy);
   uint32_t done = 0;
   simple_mtx_lock(&t->lock);
   util_dynarray_foreach(&cmd->rt_launches, struct kk_rt_launch, launch) {
      while (done < launch->copies)
         follow_copy(t, &copies[done++]);
      launch->submitted = look_at(t, launch->record);
      const struct kk_rt_record *r = find_record(t, launch->record);
      const uint32_t id = r && r->sure == RECORD_COPIED ? r->id : 0;
      launch->copied =
         (struct kk_rt_seen){id ? LOOK_HANDLE : LOOK_NO_HANDLE, id};
      launch->guess = guess_at(t, launch->record, &launch->submitted);
      if (cmd->submitted || !kk_rt_stats())
         continue;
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
   util_dynarray_foreach(&cmd->rt_launches, struct kk_rt_launch, launch)
      launch->followed = t->followed;
   simple_mtx_unlock(&t->lock);
}

uint32_t
kk_rt_tables_last_launch(const struct kk_cmd_buffer *cmd)
{
   return util_dynarray_num_elements(&cmd->rt_launches, struct kk_rt_launch) - 1u;
}

uint32_t
kk_rt_tables_guess(const struct kk_cmd_buffer *cmd, uint32_t launch)
{
   if (launch >= util_dynarray_num_elements(&cmd->rt_launches,
                                            struct kk_rt_launch))
      return 0;
   return util_dynarray_element(&cmd->rt_launches, struct kk_rt_launch, launch)
      ->guess;
}

void
kk_rt_tables_learn(struct kk_cmd_buffer *cmd, uint32_t launch, uint32_t id)
{
   struct kk_rt_tables *t = kk_cmd_buffer_device(cmd)->rt.tables;
   if (!t || launch >= util_dynarray_num_elements(&cmd->rt_launches,
                                                  struct kk_rt_launch))
      return;
   const struct kk_rt_launch *l =
      util_dynarray_element(&cmd->rt_launches, struct kk_rt_launch, launch);
   const struct kk_rt_copy *copies = util_dynarray_begin(&cmd->rt_copies);
   const uint32_t count =
      util_dynarray_num_elements(&cmd->rt_copies, struct kk_rt_copy);
   /* What was written since is not what the GPU found. */
   for (uint32_t i = l->copies; i < count; i++) {
      if (l->record + sizeof(struct kk_rt_group_handle) > copies[i].dst &&
          l->record < copies[i].dst + copies[i].size)
         return;
   }
   simple_mtx_lock(&t->lock);
   struct kk_rt_record *r = find_record(t, l->record);
   if (r && l->followed == t->followed &&
       (r->sure != RECORD_COPIED || r->id != id) && is_raygen(t, id)) {
      r->sure = r->id == id ? MIN2(r->sure + 1u, RECORD_SURE) : 1u;
      r->id = id;
   }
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
   if (!t->pool &&
       (t->pool = calloc(KK_RT_RECORDS, sizeof(*t->pool)))) {
      for (uint32_t i = 0; i < KK_RT_RECORDS; i++)
         list_addtail(&t->pool[i].age, &t->ages);
      p_atomic_set(&t->active, true);
   }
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
