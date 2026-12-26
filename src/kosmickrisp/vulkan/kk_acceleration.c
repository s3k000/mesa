/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#include "kk_acceleration.h"

#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_query_pool.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/remote/kosm_guest.h"
#include "kosmickrisp/bridge/remote/kosm_records.h"

#include "util/list.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/rand_xor.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_acceleration_structure.h"
#include "vk_physical_device.h"

#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------
 * Device-wide SBT instance offset directory & TOP size query cache
 *
 * Stored internally keyed by `struct kk_device *` so no fields are needed
 * in `kk_device.h`. Every published directory snapshot and per-TLAS offsets
 * buffer is wrapped in a `kosm_object` retained on command buffer recordings
 * until all commits referencing them complete.
 * ------------------------------------------------------------------------ */

struct kk_as_sbt_dir_hdr {
   uint32_t count;
   uint32_t reserved;
};

struct kk_as_sbt_dir_entry {
   uint64_t resource_id;
   uint64_t offsets_address;
};

static_assert(sizeof(struct kk_as_sbt_dir_hdr) == 8, "SBT dir header layout");
static_assert(sizeof(struct kk_as_sbt_dir_entry) == 16, "SBT dir entry layout");

struct kk_as_dev_state;

struct kk_as_bo_ref {
   struct kosm_object base;
   struct kk_as_dev_state *state;
   struct kk_bo *bo;
   struct list_head link;
};

struct kk_as_sbt_dir {
   struct kosm_object base;
   struct kk_as_dev_state *state;
   struct kk_bo *bo;
   struct kk_as_bo_ref **refs;
   uint32_t ref_count;
   struct list_head link;
};

struct kk_as_sbt_entry_rec {
   uint64_t resource_id;
   struct kk_as_bo_ref *bo_ref;
};

#define KK_AS_TOP_CACHE_SIZE     16u
#define KK_AS_MAX_SNAPSHOTS      512u
#define KK_AS_MAX_SNAPSHOT_BYTES (256ull << 20)
#define KK_AS_VA_MAP_CAP         512u

#define KK_AS_SERIAL_MAGIC       0x4b4b4153u /* "KKAS" */
#define KK_AS_SERIAL_VERSION     1u

struct kk_as_serial_header {
   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t accel_struct_compat[VK_UUID_SIZE];
   uint64_t serialized_size;
   uint64_t deserialized_size;
   uint64_t instance_count;
};
static_assert(sizeof(struct kk_as_serial_header) == 56,
              "Vulkan AS serialization header must be 56 bytes");

struct kk_as_serial_payload {
   uint32_t magic;
   uint32_t version;
   uint64_t snapshot_id;
   uint64_t deserialized_size;
   uint32_t role;
   uint32_t instance_count;
   uint64_t checksum;
   uint64_t reserved[3];
};
static_assert(sizeof(struct kk_as_serial_payload) == 64,
              "kk_as_serial_payload must be 64 bytes");

struct kk_as_snapshot {
   int refs;
   uint64_t id;
   struct kosm_named *host;
   struct kk_as_bo_ref *sbt_bo;
   uint32_t sbt_copy_elems;
   uint64_t size;
   uint64_t accounted_bytes;
   uint32_t role;
   uint32_t build_flags;
   uint64_t update_scratch_bytes;
   uint32_t geom_count;
   uint32_t instance_count;
   uint32_t *converted_geoms;
   uint32_t converted_words;
   struct list_head link;
};

struct kk_as_top_cache_entry {
   bool valid;
   uint32_t flags;
   uint32_t count;
   uint64_t as_size;
   uint64_t build_scratch;
   uint64_t update_scratch;
};

struct kk_as_dev_state {
   struct kk_device *dev;
   struct kk_as_dev_state *next;
   int refs;

   pthread_mutex_t lock;
   bool finished;
   uint64_t generation;

   struct kk_as_sbt_entry_rec *entries;
   uint32_t entry_count;
   uint32_t entry_cap;

   struct kk_as_sbt_dir *current;
   uint64_t current_gpu;

   struct list_head active_bo_refs;
   struct list_head active_dirs;
   struct util_dynarray dead_bos; /* struct kk_bo * */

   uint64_t next_snapshot_id;
   uint8_t compat_uuid[VK_UUID_SIZE];
   struct list_head snapshots; /* struct kk_as_snapshot, oldest first */
   uint32_t snapshot_count;
   uint64_t snapshot_bytes;
   struct kk_as_serial_pending va_map[KK_AS_VA_MAP_CAP];
   uint32_t va_map_head;
   uint32_t va_map_count;

   struct kk_as_top_cache_entry top_cache[KK_AS_TOP_CACHE_SIZE];
   uint32_t top_cache_next;

   /* Compacted sizes for the driver itself, one a query (kk_as.size_slot) */
   struct kk_as_bo_ref *sizes_bo;
   uint32_t sizes_used;

   struct rb_tree inputs; /* struct kk_buffer.as_input, under lock */
   uint64_t max_input_bytes; /* of all there ever were */
   struct util_dynarray sizes_free; /* uint32_t */
};

#define KK_AS_SIZE_SLOTS 65536u

struct kk_as {
   struct vk_acceleration_structure vk;
   simple_mtx_t lock;
   struct kosm_named *host;
   uint64_t resource, token;
   bool v2;
   bool built;
   uint32_t role; /* KOSM_AS2_GENERIC / BOTTOM / TOP */
   uint32_t build_flags;
   uint64_t update_scratch_bytes;
   uint32_t geom_count;
   uint32_t *converted_geoms;
   uint32_t converted_words;
   struct kk_as_bo_ref *sbt_bo;
   uint32_t sbt_cap;
   uint32_t sbt_count;
   struct kk_as_bo_ref *blas_addrs_bo;
   uint32_t blas_addrs_cap;

   /* The helper's storage gets the size and the role of what is built or
    * copied into the structure, when that is recorded: see kk_as_is_placed.
    * Else it is made with the structure, of the structure's size. */
   bool placed;
   uint64_t host_bytes;
   uint32_t host_role;
   /* Storage this structure has outgrown. Commands may still run on it. */
   struct util_dynarray outgrown; /* struct kk_as_outgrown */
   /* Where the GPU writes the compacted size of the present contents, for a
    * copy recorded once the program has read it: a kk_as_dev_state size slot
    * plus one, or 0. */
   uint32_t size_slot;
   struct util_dynarray size_slots; /* uint32_t, all it ever had */
};

struct kk_as_outgrown {
   struct kosm_named *host;
   uint64_t resource;
};

static inline uint64_t
kk_as_serial_payload_offset(uint64_t handles)
{
   return align64(sizeof(struct kk_as_serial_header) + handles * sizeof(uint64_t),
                  16ull);
}

static inline uint64_t
kk_as_serialized_size_for(uint64_t handles)
{
   return kk_as_serial_payload_offset(handles) +
          sizeof(struct kk_as_serial_payload);
}

static inline uint64_t
kk_as_serial_checksum(uint64_t snap_id, uint64_t des_size, uint32_t role,
                      uint32_t instance_count)
{
   uint64_t h = snap_id ^ 0x9e3779b97f4a7c15ull;
   h ^= des_size * 0xbf58476d1ce4e5b9ull;
   h ^= (((uint64_t)role << 32) | (uint64_t)instance_count) *
        0x94d049bb133111ebull;
   h ^= h >> 30;
   h *= 0xbf58476d1ce4e5b9ull;
   h ^= h >> 27;
   h *= 0x94d049bb133111ebull;
   return h ^ (h >> 31);
}

static void
kk_as_init_compat_uuid(struct kk_device *dev, struct kk_as_dev_state *st)
{
   static uint64_t device_nonce_seq = 0;
   struct kk_physical_device *pdev = kk_device_physical(dev);
   static const char tag[] = "kosmickrisp-rt-v2-as-compat-v2";
   const uint32_t family = (uint32_t)pdev->info.gpu_apple_family;
   uint64_t rng[2] = {0, 0};
   s_rand_xorshift128plus(rng, true);
   const uint64_t seq = __atomic_add_fetch(&device_nonce_seq, 1, __ATOMIC_RELAXED);
   const uint64_t now = (uint64_t)os_time_get_nano();
   const uintptr_t ptr = (uintptr_t)st;

   struct mesa_blake3 ctx;
   blake3_hash digest;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, tag, sizeof(tag));
   _mesa_blake3_update(&ctx, &family, sizeof(family));
   _mesa_blake3_update(&ctx, pdev->vk.properties.deviceUUID, VK_UUID_SIZE);
   _mesa_blake3_update(&ctx, rng, sizeof(rng));
   _mesa_blake3_update(&ctx, &seq, sizeof(seq));
   _mesa_blake3_update(&ctx, &now, sizeof(now));
   _mesa_blake3_update(&ctx, &ptr, sizeof(ptr));
   _mesa_blake3_final(&ctx, digest);
   memcpy(st->compat_uuid, digest, VK_UUID_SIZE);
}

static void
kk_as_serial_uuids(struct kk_device *dev, const struct kk_as_dev_state *st,
                   uint8_t driver_uuid[VK_UUID_SIZE],
                   uint8_t compat_uuid[VK_UUID_SIZE])
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   memcpy(driver_uuid, pdev->vk.properties.driverUUID, VK_UUID_SIZE);
   memcpy(compat_uuid, st->compat_uuid, VK_UUID_SIZE);
}

static struct kk_as_snapshot *
kk_as_snapshot_ref(struct kk_as_snapshot *snap)
{
   if (snap)
      __atomic_add_fetch(&snap->refs, 1, __ATOMIC_RELAXED);
   return snap;
}

/* Must NOT be called while holding st->lock (mtl_release on sbt_bo takes it). */
static void
kk_as_snapshot_unref(struct kk_as_snapshot *snap)
{
   if (!snap || __atomic_sub_fetch(&snap->refs, 1, __ATOMIC_ACQ_REL) != 0)
      return;
   if (snap->sbt_bo)
      mtl_release(snap->sbt_bo);
   if (snap->host)
      mtl_release(snap->host);
   free(snap->converted_geoms);
   free(snap);
}

static simple_mtx_t kk_as_table_lock = SIMPLE_MTX_INITIALIZER;
static struct kk_as_dev_state *kk_as_states;

static void
kk_as_dev_state_ref(struct kk_as_dev_state *st)
{
   __atomic_add_fetch(&st->refs, 1, __ATOMIC_RELAXED);
}

static void
kk_as_dev_state_unref(struct kk_as_dev_state *st)
{
   if (__atomic_sub_fetch(&st->refs, 1, __ATOMIC_ACQ_REL) == 0) {
      util_dynarray_fini(&st->dead_bos);
      util_dynarray_fini(&st->sizes_free);
      free(st->entries);
      pthread_mutex_destroy(&st->lock);
      free(st);
   }
}

static void
kk_as_bo_ref_destroy(struct kosm_object *object)
{
   struct kk_as_bo_ref *ref = (struct kk_as_bo_ref *)object;
   struct kk_as_dev_state *st = ref->state;
   pthread_mutex_lock(&st->lock);
   if (ref->bo) {
      list_del(&ref->link);
      util_dynarray_append(&st->dead_bos, ref->bo);
      ref->bo = NULL;
   }
   pthread_mutex_unlock(&st->lock);
   kk_as_dev_state_unref(st);
}

static void
kk_as_sbt_dir_destroy(struct kosm_object *object)
{
   struct kk_as_sbt_dir *dir = (struct kk_as_sbt_dir *)object;
   struct kk_as_dev_state *st = dir->state;
   for (uint32_t i = 0; i < dir->ref_count; i++)
      mtl_release(dir->refs[i]);
   free(dir->refs);
   pthread_mutex_lock(&st->lock);
   if (dir->bo) {
      list_del(&dir->link);
      util_dynarray_append(&st->dead_bos, dir->bo);
      dir->bo = NULL;
   }
   pthread_mutex_unlock(&st->lock);
   kk_as_dev_state_unref(st);
}

static void
kk_as_drain_dead_bos(struct kk_as_dev_state *st)
{
   struct util_dynarray batch = UTIL_DYNARRAY_INIT;
   pthread_mutex_lock(&st->lock);
   if (!st->finished && util_dynarray_num_elements(&st->dead_bos, struct kk_bo *)) {
      batch = st->dead_bos;
      st->dead_bos = UTIL_DYNARRAY_INIT;
   }
   pthread_mutex_unlock(&st->lock);

   util_dynarray_foreach(&batch, struct kk_bo *, bo)
      kk_destroy_bo(st->dev, *bo);
   util_dynarray_fini(&batch);
}

static struct kk_as_bo_ref *
kk_as_bo_ref_new(struct kk_as_dev_state *st, uint64_t bytes, uint64_t align_B)
{
   struct kk_bo *bo = NULL;
   if (kk_alloc_bo(st->dev, &st->dev->vk.base, bytes, align_B, &bo) != VK_SUCCESS)
      return NULL;
   memset(bo->cpu, 0, bytes);

   struct kk_as_bo_ref *ref =
      kosm_object_new(sizeof(*ref), KOSM_T_AS_EXTERNAL, kk_as_bo_ref_destroy);
   if (!ref) {
      kk_destroy_bo(st->dev, bo);
      return NULL;
   }
   kk_as_dev_state_ref(st);
   ref->state = st;
   ref->bo = bo;
   pthread_mutex_lock(&st->lock);
   if (st->finished) {
      ref->bo = NULL;
      pthread_mutex_unlock(&st->lock);
      kk_destroy_bo(st->dev, bo);
      mtl_release(ref);
      return NULL;
   }
   list_addtail(&ref->link, &st->active_bo_refs);
   pthread_mutex_unlock(&st->lock);
   return ref;
}

static bool
kk_as_sbt_dir_publish(struct kk_as_dev_state *st)
{
   kk_as_drain_dead_bos(st);

   for (;;) {
      pthread_mutex_lock(&st->lock);
      if (st->finished) {
         pthread_mutex_unlock(&st->lock);
         return false;
      }
      const uint64_t gen = st->generation;
      const uint32_t count = st->entry_count;
      struct kk_as_sbt_entry_rec *snap = NULL;
      if (count) {
         snap = malloc((size_t)count * sizeof(*snap));
         if (!snap) {
            pthread_mutex_unlock(&st->lock);
            return false;
         }
         for (uint32_t i = 0; i < count; i++) {
            snap[i].resource_id = st->entries[i].resource_id;
            snap[i].bo_ref = mtl_retain(st->entries[i].bo_ref);
         }
      }
      pthread_mutex_unlock(&st->lock);

      const uint64_t bytes = sizeof(struct kk_as_sbt_dir_hdr) +
                             (uint64_t)count * sizeof(struct kk_as_sbt_dir_entry);
      struct kk_bo *bo = NULL;
      if (kk_alloc_bo(st->dev, &st->dev->vk.base, bytes, 8, &bo) != VK_SUCCESS) {
         for (uint32_t i = 0; i < count; i++)
            mtl_release(snap[i].bo_ref);
         free(snap);
         return false;
      }

      struct kk_as_sbt_dir_hdr *hdr = bo->cpu;
      hdr->count = count;
      hdr->reserved = 0;
      struct kk_as_sbt_dir_entry *out = (struct kk_as_sbt_dir_entry *)(hdr + 1);
      struct kk_as_bo_ref **refs =
         count ? malloc((size_t)count * sizeof(*refs)) : NULL;
      if (count && !refs) {
         kk_destroy_bo(st->dev, bo);
         for (uint32_t i = 0; i < count; i++)
            mtl_release(snap[i].bo_ref);
         free(snap);
         return false;
      }
      for (uint32_t i = 0; i < count; i++) {
         out[i].resource_id = snap[i].resource_id;
         out[i].offsets_address = snap[i].bo_ref->bo->gpu;
         refs[i] = snap[i].bo_ref;
      }
      free(snap);

      struct kk_as_sbt_dir *dir =
         kosm_object_new(sizeof(*dir), KOSM_T_AS_EXTERNAL, kk_as_sbt_dir_destroy);
      if (!dir) {
         for (uint32_t i = 0; i < count; i++)
            mtl_release(refs[i]);
         free(refs);
         kk_destroy_bo(st->dev, bo);
         return false;
      }
      kk_as_dev_state_ref(st);
      dir->state = st;
      dir->bo = bo;
      dir->refs = refs;
      dir->ref_count = count;

      pthread_mutex_lock(&st->lock);
      if (st->finished) {
         dir->bo = NULL;
         pthread_mutex_unlock(&st->lock);
         kk_destroy_bo(st->dev, bo);
         mtl_release(dir);
         return false;
      }
      if (st->generation != gen) {
         list_addtail(&dir->link, &st->active_dirs);
         pthread_mutex_unlock(&st->lock);
         mtl_release(dir);
         continue;
      }
      list_addtail(&dir->link, &st->active_dirs);
      struct kk_as_sbt_dir *old = st->current;
      st->current = dir;
      __atomic_store_n(&st->current_gpu, dir->bo->gpu, __ATOMIC_RELEASE);
      pthread_mutex_unlock(&st->lock);

      if (old)
         mtl_release(old);
      return true;
   }
}

static struct kk_as_dev_state *
kk_as_get_dev_state(struct kk_device *dev, bool create)
{
   if (!dev)
      return NULL;

   simple_mtx_lock(&kk_as_table_lock);
   struct kk_as_dev_state *st = kk_as_states;
   while (st && st->dev != dev)
      st = st->next;
   if (st) {
      kk_as_dev_state_ref(st);
      simple_mtx_unlock(&kk_as_table_lock);
      if (create && !__atomic_load_n(&st->current_gpu, __ATOMIC_ACQUIRE))
         kk_as_sbt_dir_publish(st);
      return st;
   }
   if (!create) {
      simple_mtx_unlock(&kk_as_table_lock);
      return NULL;
   }

   st = calloc(1, sizeof(*st));
   if (!st) {
      simple_mtx_unlock(&kk_as_table_lock);
      return NULL;
   }
   st->dev = dev;
   st->refs = 2; /* 1 for table, 1 for caller */
   kk_as_init_compat_uuid(dev, st);
   pthread_mutex_init(&st->lock, NULL);
   list_inithead(&st->active_bo_refs);
   list_inithead(&st->active_dirs);
   list_inithead(&st->snapshots);
   util_dynarray_init(&st->dead_bos, NULL);
   util_dynarray_init(&st->sizes_free, NULL);
   rb_tree_init(&st->inputs);
   st->next = kk_as_states;
   kk_as_states = st;
   simple_mtx_unlock(&kk_as_table_lock);

   /* Publish the initial empty directory so root.query_sbt is always valid. */
   if (!kk_as_sbt_dir_publish(st)) {
      kk_as_dev_state_unref(st);
      return NULL;
   }
   return st;
}

static uint32_t
sbt_lower_bound(const struct kk_as_sbt_entry_rec *entries, uint32_t count,
                uint64_t resource_id)
{
   uint32_t lo = 0, hi = count;
   while (lo < hi) {
      uint32_t mid = lo + (hi - lo) / 2;
      if (entries[mid].resource_id < resource_id)
         lo = mid + 1;
      else
         hi = mid;
   }
   return lo;
}

static bool
kk_as_sbt_upsert(struct kk_device *dev, uint64_t resource_id,
                 struct kk_as_bo_ref *bo_ref)
{
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st)
      return false;

   struct kk_as_bo_ref *old_ref = NULL;
   pthread_mutex_lock(&st->lock);
   if (st->finished) {
      pthread_mutex_unlock(&st->lock);
      kk_as_dev_state_unref(st);
      return false;
   }
   uint32_t idx = sbt_lower_bound(st->entries, st->entry_count, resource_id);
   if (idx < st->entry_count && st->entries[idx].resource_id == resource_id) {
      old_ref = st->entries[idx].bo_ref;
      st->entries[idx].bo_ref = mtl_retain(bo_ref);
   } else {
      if (st->entry_count == st->entry_cap) {
         uint32_t new_cap = MAX2(st->entry_cap * 2u, 16u);
         struct kk_as_sbt_entry_rec *n =
            realloc(st->entries, (size_t)new_cap * sizeof(*n));
         if (!n) {
            pthread_mutex_unlock(&st->lock);
            kk_as_dev_state_unref(st);
            return false;
         }
         st->entries = n;
         st->entry_cap = new_cap;
      }
      if (idx < st->entry_count) {
         memmove(&st->entries[idx + 1], &st->entries[idx],
                 (size_t)(st->entry_count - idx) * sizeof(*st->entries));
      }
      st->entries[idx].resource_id = resource_id;
      st->entries[idx].bo_ref = mtl_retain(bo_ref);
      st->entry_count++;
   }
   st->generation++;
   pthread_mutex_unlock(&st->lock);

   if (old_ref)
      mtl_release(old_ref);

   bool ok = kk_as_sbt_dir_publish(st);
   if (!ok && !old_ref) {
      struct kk_as_bo_ref *stale = NULL;
      pthread_mutex_lock(&st->lock);
      if (!st->finished) {
         uint32_t ridx =
            sbt_lower_bound(st->entries, st->entry_count, resource_id);
         if (ridx < st->entry_count &&
             st->entries[ridx].resource_id == resource_id &&
             st->entries[ridx].bo_ref == bo_ref) {
            stale = st->entries[ridx].bo_ref;
            if (ridx + 1 < st->entry_count) {
               memmove(&st->entries[ridx], &st->entries[ridx + 1],
                       (size_t)(st->entry_count - ridx - 1) *
                          sizeof(*st->entries));
            }
            st->entry_count--;
            st->generation++;
         }
      }
      pthread_mutex_unlock(&st->lock);
      if (stale)
         mtl_release(stale);
   }
   kk_as_dev_state_unref(st);
   return ok;
}

static void
kk_as_sbt_remove(struct kk_device *dev, uint64_t resource_id)
{
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, false);
   if (!st)
      return;

   struct kk_as_bo_ref *old_ref = NULL;
   bool removed = false;
   pthread_mutex_lock(&st->lock);
   if (!st->finished) {
      uint32_t idx = sbt_lower_bound(st->entries, st->entry_count, resource_id);
      if (idx < st->entry_count && st->entries[idx].resource_id == resource_id) {
         old_ref = st->entries[idx].bo_ref;
         if (idx + 1 < st->entry_count) {
            memmove(&st->entries[idx], &st->entries[idx + 1],
                    (size_t)(st->entry_count - idx - 1) * sizeof(*st->entries));
         }
         st->entry_count--;
         st->generation++;
         removed = true;
      }
   }
   pthread_mutex_unlock(&st->lock);

   if (old_ref)
      mtl_release(old_ref);
   if (removed)
      kk_as_sbt_dir_publish(st);
   kk_as_dev_state_unref(st);
}

static bool
kk_as_ensure_sbt_bo_locked(struct kk_device *dev, struct kk_as *as,
                           uint32_t min_count)
{
   uint32_t need = MAX2(min_count, 1u);
   if (as->sbt_bo && as->sbt_cap >= need)
      return true;

   uint32_t new_cap = MAX2(util_next_power_of_two(need), 256u);
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st)
      return false;

   kk_as_drain_dead_bos(st);
   struct kk_as_bo_ref *new_ref =
      kk_as_bo_ref_new(st, (uint64_t)new_cap * sizeof(uint32_t), 4);
   kk_as_dev_state_unref(st);
   if (!new_ref)
      return false;

   if (!kk_as_sbt_upsert(dev, as->resource, new_ref)) {
      mtl_release(new_ref);
      return false;
   }

   if (as->sbt_bo)
      mtl_release(as->sbt_bo);
   as->sbt_bo = new_ref;
   as->sbt_cap = new_cap;
   return true;
}

static bool
kk_as_ensure_blas_addrs_bo_locked(struct kk_device *dev, struct kk_as *as,
                                  uint32_t min_count)
{
   uint32_t need = MAX2(min_count, 1u);
   if (as->blas_addrs_bo && as->blas_addrs_cap >= need)
      return true;

   uint32_t new_cap = MAX2(util_next_power_of_two(need), 64u);
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st)
      return false;

   kk_as_drain_dead_bos(st);
   struct kk_as_bo_ref *new_ref =
      kk_as_bo_ref_new(st, (uint64_t)new_cap * sizeof(uint64_t), 8);
   kk_as_dev_state_unref(st);
   if (!new_ref)
      return false;

   if (as->blas_addrs_bo)
      mtl_release(as->blas_addrs_bo);
   as->blas_addrs_bo = new_ref;
   as->blas_addrs_cap = new_cap;
   return true;
}

static void
kk_as_va_map_record_locked(struct kk_as_dev_state *st, uint64_t dst_va,
                           uint64_t snapshot_id)
{
   st->va_map[st->va_map_head] = (struct kk_as_serial_pending){
      .dst_va = dst_va,
      .snapshot_id = snapshot_id,
   };
   st->va_map_head = (st->va_map_head + 1u) % KK_AS_VA_MAP_CAP;
   if (st->va_map_count < KK_AS_VA_MAP_CAP)
      st->va_map_count++;
}

static bool
kk_as_snapshot_register(struct kk_as_dev_state *st, struct kk_as_snapshot *snap,
                        uint64_t dst_va, VkResult *err_out)
{
   pthread_mutex_lock(&st->lock);
   if (st->finished) {
      pthread_mutex_unlock(&st->lock);
      if (err_out)
         *err_out = VK_ERROR_OUT_OF_HOST_MEMORY;
      return false;
   }

   /* Hard budget enforcement: never silently evict live serialized blobs. */
   if (st->snapshot_count >= KK_AS_MAX_SNAPSHOTS ||
       snap->accounted_bytes > KK_AS_MAX_SNAPSHOT_BYTES ||
       st->snapshot_bytes > KK_AS_MAX_SNAPSHOT_BYTES - snap->accounted_bytes) {
      pthread_mutex_unlock(&st->lock);
      if (err_out)
         *err_out = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return false;
   }

   snap->id = ++st->next_snapshot_id;
   if (snap->id == 0)
      snap->id = ++st->next_snapshot_id;

   kk_as_snapshot_ref(snap);
   list_addtail(&snap->link, &st->snapshots);
   st->snapshot_count++;
   st->snapshot_bytes += snap->accounted_bytes;

   kk_as_va_map_record_locked(st, dst_va, snap->id);
   pthread_mutex_unlock(&st->lock);
   return true;
}

static struct kk_as_snapshot *
kk_as_snapshot_find(struct kk_as_dev_state *st, uint64_t snapshot_id)
{
   if (!snapshot_id)
      return NULL;

   struct kk_as_snapshot *found = NULL;
   pthread_mutex_lock(&st->lock);
   if (!st->finished) {
      list_for_each_entry(struct kk_as_snapshot, s, &st->snapshots, link) {
         if (s->id == snapshot_id) {
            found = kk_as_snapshot_ref(s);
            break;
         }
      }
   }
   pthread_mutex_unlock(&st->lock);
   return found;
}

static uint64_t
kk_as_va_map_lookup(struct kk_as_dev_state *st, uint64_t va)
{
   uint64_t id = 0;
   pthread_mutex_lock(&st->lock);
   if (!st->finished && st->va_map_count > 0) {
      for (uint32_t i = 0; i < st->va_map_count; i++) {
         uint32_t idx =
            (st->va_map_head + KK_AS_VA_MAP_CAP - 1u - i) % KK_AS_VA_MAP_CAP;
         if (st->va_map[idx].dst_va == va) {
            id = st->va_map[idx].snapshot_id;
            break;
         }
      }
   }
   pthread_mutex_unlock(&st->lock);
   return id;
}

static bool
kk_as_read_serial_payload_from_regions(struct kk_device *dev,
                                       const struct kk_as_dev_state *st,
                                       uint64_t src_va,
                                       struct kk_as_serial_payload *payload_out)
{
   struct kosm_device *bridge = dev->mtl_handle;
   uint8_t exp_driver[VK_UUID_SIZE];
   uint8_t exp_compat[VK_UUID_SIZE];
   kk_as_serial_uuids(dev, st, exp_driver, exp_compat);

   bool valid = false;
   pthread_mutex_lock(&bridge->mem_lock);
   for (uint32_t id = 1; id < bridge->k.regions_count; id++) {
      struct kosm_region *r = bridge->regions[id];
      if (!r || !r->cpu)
         continue;
      const uint64_t gpu = LOAD_ACQ(&r->gpu);
      if (!gpu || src_va < gpu)
         continue;
      const uint64_t off = src_va - gpu;
      if (off > r->size || r->size - off < sizeof(struct kk_as_serial_header))
         continue;

      const uint8_t *base = r->cpu + off;
      struct kk_as_serial_header hdr;
      memcpy(&hdr, base, sizeof(hdr));
      if (memcmp(hdr.driver_uuid, exp_driver, VK_UUID_SIZE) != 0 ||
          memcmp(hdr.accel_struct_compat, exp_compat, VK_UUID_SIZE) != 0)
         break;

      const uint64_t max_handles =
         (r->size - off - sizeof(struct kk_as_serial_header)) / sizeof(uint64_t);
      if (hdr.instance_count > max_handles)
         break;

      const uint64_t payload_off =
         kk_as_serial_payload_offset(hdr.instance_count);
      const uint64_t total_need =
         payload_off + sizeof(struct kk_as_serial_payload);
      if (hdr.serialized_size < total_need || r->size - off < total_need)
         break;

      struct kk_as_serial_payload payload;
      memcpy(&payload, base + payload_off, sizeof(payload));
      if (payload.magic != KK_AS_SERIAL_MAGIC ||
          payload.version != KK_AS_SERIAL_VERSION ||
          payload.snapshot_id == 0 ||
          payload.deserialized_size != hdr.deserialized_size ||
          (uint64_t)payload.instance_count != hdr.instance_count)
         break;

      const uint64_t exp_cksum = kk_as_serial_checksum(
         payload.snapshot_id, payload.deserialized_size, payload.role,
         payload.instance_count);
      if (payload.checksum != exp_cksum)
         break;

      *payload_out = payload;
      valid = true;
      break;
   }
   pthread_mutex_unlock(&bridge->mem_lock);
   return valid;
}

void
kk_as_track_buffer_copy(struct kk_cmd_buffer *cmd, uint64_t src_va,
                        uint64_t dst_va, uint64_t size)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, false);
   if (!st)
      return;

   uint64_t src_snap = 0;
   bool found_src = false;

   /* Check same-CB pending serializations first. */
   const uint32_t pend_count = util_dynarray_num_elements(
      &cmd->as_serial_pending, struct kk_as_serial_pending);
   if (pend_count > 0) {
      const struct kk_as_serial_pending *pends =
         util_dynarray_begin(&cmd->as_serial_pending);
      for (uint32_t i = pend_count; i > 0; i--) {
         if (pends[i - 1].dst_va == src_va) {
            src_snap = pends[i - 1].snapshot_id;
            found_src = true;
            break;
         }
      }
   }

   if (!found_src) {
      struct kk_as_serial_payload payload = {0};
      const bool cpu_ok =
         kk_as_read_serial_payload_from_regions(dev, st, src_va, &payload);
      const uint64_t va_id = kk_as_va_map_lookup(st, src_va);
      if (cpu_ok && payload.snapshot_id >= va_id)
         src_snap = payload.snapshot_id;
      else if (va_id)
         src_snap = va_id;
   }

   /* If dst_va previously held a pending serialized blob and is now
    * overwritten by a non-AS copy, record a tombstone (0) so Tier 1 does not
    * return the stale snapshot. If src_va holds a serialized blob, propagate
    * its snapshot_id to dst_va for same-CB CopyBuffer -> Deserialize. */
   bool dst_had_entry = false;
   if (pend_count > 0) {
      const struct kk_as_serial_pending *pends =
         util_dynarray_begin(&cmd->as_serial_pending);
      for (uint32_t i = pend_count; i > 0; i--) {
         if (pends[i - 1].dst_va >= dst_va &&
             pends[i - 1].dst_va - dst_va < size) {
            dst_had_entry = true;
            break;
         }
      }
   }

   if (src_snap != 0) {
      struct kk_as_serial_pending *slot = util_dynarray_grow(
         &cmd->as_serial_pending, struct kk_as_serial_pending, 1);
      if (slot) {
         slot->dst_va = dst_va;
         slot->snapshot_id = src_snap;
      }
      pthread_mutex_lock(&st->lock);
      if (!st->finished)
         kk_as_va_map_record_locked(st, dst_va, src_snap);
      pthread_mutex_unlock(&st->lock);
   } else if (dst_had_entry) {
      struct kk_as_serial_pending *slot = util_dynarray_grow(
         &cmd->as_serial_pending, struct kk_as_serial_pending, 1);
      if (slot) {
         slot->dst_va = dst_va;
         slot->snapshot_id = 0;
      }
   }

   kk_as_dev_state_unref(st);
}

static inline void
kk_as_lock_pair(struct kk_as *a, struct kk_as *b)
{
   if (a == b) {
      simple_mtx_lock(&a->lock);
   } else if ((uintptr_t)a < (uintptr_t)b) {
      simple_mtx_lock(&a->lock);
      simple_mtx_lock(&b->lock);
   } else {
      simple_mtx_lock(&b->lock);
      simple_mtx_lock(&a->lock);
   }
}

static inline void
kk_as_unlock_pair(struct kk_as *a, struct kk_as *b)
{
   if (a == b) {
      simple_mtx_unlock(&a->lock);
   } else if ((uintptr_t)a < (uintptr_t)b) {
      simple_mtx_unlock(&b->lock);
      simple_mtx_unlock(&a->lock);
   } else {
      simple_mtx_unlock(&a->lock);
      simple_mtx_unlock(&b->lock);
   }
}

void
kk_as_device_finish(struct kk_device *dev)
{
   if (!dev)
      return;

   simple_mtx_lock(&kk_as_table_lock);
   struct kk_as_dev_state **pp = &kk_as_states;
   struct kk_as_dev_state *st = NULL;
   while (*pp) {
      if ((*pp)->dev == dev) {
         st = *pp;
         *pp = st->next;
         st->next = NULL;
         break;
      }
      pp = &(*pp)->next;
   }
   simple_mtx_unlock(&kk_as_table_lock);

   if (!st)
      return;

   if (dev->mtl_handle)
      kosm_device_poll(dev->mtl_handle);

   /* Drop current directory, live entries, and serialized snapshots outside
    * st->lock so their destroy callbacks can queue dead BOs cleanly. */
   struct list_head drop_snaps;
   list_inithead(&drop_snaps);
   pthread_mutex_lock(&st->lock);
   struct kk_as_sbt_dir *cur = st->current;
   st->current = NULL;
   __atomic_store_n(&st->current_gpu, 0, __ATOMIC_RELEASE);
   struct kk_as_sbt_entry_rec *entries = st->entries;
   uint32_t count = st->entry_count;
   st->entries = NULL;
   st->entry_count = 0;
   st->entry_cap = 0;
   list_splicetail(&st->snapshots, &drop_snaps);
   list_inithead(&st->snapshots);
   st->snapshot_count = 0;
   st->snapshot_bytes = 0;
   st->va_map_count = 0;
   struct kk_as_bo_ref *sizes_bo = st->sizes_bo;
   st->sizes_bo = NULL;
   pthread_mutex_unlock(&st->lock);

   if (sizes_bo)
      mtl_release(sizes_bo);
   if (cur)
      mtl_release(cur);
   for (uint32_t i = 0; i < count; i++)
      mtl_release(entries[i].bo_ref);
   free(entries);
   list_for_each_entry_safe(struct kk_as_snapshot, snap, &drop_snaps, link) {
      list_del(&snap->link);
      kk_as_snapshot_unref(snap);
   }

   /* Harvest every dead BO and any BO still pinned by leaked objects before
    * kk_device is torn down. */
   struct util_dynarray to_free = UTIL_DYNARRAY_INIT;
   pthread_mutex_lock(&st->lock);
   st->finished = true;
   to_free = st->dead_bos;
   st->dead_bos = UTIL_DYNARRAY_INIT;
   list_for_each_entry_safe(struct kk_as_sbt_dir, dir, &st->active_dirs, link) {
      if (dir->bo) {
         util_dynarray_append(&to_free, dir->bo);
         dir->bo = NULL;
      }
      list_del(&dir->link);
   }
   list_for_each_entry_safe(struct kk_as_bo_ref, ref, &st->active_bo_refs,
                            link) {
      if (ref->bo) {
         util_dynarray_append(&to_free, ref->bo);
         ref->bo = NULL;
      }
      list_del(&ref->link);
   }
   pthread_mutex_unlock(&st->lock);

   util_dynarray_foreach(&to_free, struct kk_bo *, bo)
      kk_destroy_bo(dev, *bo);
   util_dynarray_fini(&to_free);

   kk_as_dev_state_unref(st);
}

uint64_t
kk_as_query_sbt_addr(struct kk_device *dev)
{
   if (!dev || !(dev->vk.enabled_features.rayQuery ||
                 dev->vk.enabled_features.accelerationStructure))
      return 0;

   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st)
      return 0;
   uint64_t gpu = __atomic_load_n(&st->current_gpu, __ATOMIC_ACQUIRE);
   kk_as_dev_state_unref(st);
   return gpu;
}

uint64_t
kk_as_cmd_use_sbt_dir(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   if (!dev || !(dev->vk.enabled_features.rayQuery ||
                 dev->vk.enabled_features.accelerationStructure))
      return 0;

   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st)
      return 0;

   pthread_mutex_lock(&st->lock);
   struct kk_as_sbt_dir *dir = st->current ? mtl_retain(st->current) : NULL;
   uint64_t gpu = (dir && dir->bo) ? dir->bo->gpu : 0;
   pthread_mutex_unlock(&st->lock);

   if (dir) {
      if (cmd->metal.cmd_buf)
         kosm_cmdbuf_retain(cmd->metal.cmd_buf, dir);
      mtl_release(dir);
   }
   kk_as_dev_state_unref(st);
   return gpu;
}

/* ------------------------------------------------------------------------
 * Capability & format helpers
 * ------------------------------------------------------------------------ */

enum kk_rq_env_mode {
   KK_RQ_ENV_DEFAULT = 0,
   KK_RQ_ENV_OFF,
   KK_RQ_ENV_ON,
};

static enum kk_rq_env_mode
ray_query_env_mode(void)
{
   const char *env = os_get_option("KK_KOSM_RAY_QUERY");
   if (!env || !*env)
      return KK_RQ_ENV_DEFAULT;
   if (!debug_parse_bool_option(env, true))
      return KK_RQ_ENV_OFF;
   if (debug_parse_bool_option(env, false))
      return KK_RQ_ENV_ON;
   return KK_RQ_ENV_DEFAULT;
}

static bool
ray_query_default_enabled(mtl_device *device)
{
   return mtl_device_get_gpu_apple_family(device) >= 10 &&
          kosm_device_has_rt_v2(device);
}

bool
kk_has_rt_v2(mtl_device *device)
{
   if (!device)
      return false;
   switch (ray_query_env_mode()) {
   case KK_RQ_ENV_OFF:
      return false;
   case KK_RQ_ENV_ON:
      return kosm_device_has_rt_v2(device);
   case KK_RQ_ENV_DEFAULT:
      return ray_query_default_enabled(device);
   }
   return false;
}

bool
kk_has_ray_query(mtl_device *device)
{
   struct kosm_device *dev = device;
   if (!dev)
      return false;
   switch (ray_query_env_mode()) {
   case KK_RQ_ENV_OFF:
      return false;
   case KK_RQ_ENV_ON:
      return kosm_device_has_rt_v2(dev) ||
             (dev->caps->features & KOSM_FEATURE_RAY_QUERY) != 0;
   case KK_RQ_ENV_DEFAULT:
      return ray_query_default_enabled(device);
   }
   return false;
}

bool
kk_has_rt_render(mtl_device *device)
{
   if (!device)
      return false;
   switch (ray_query_env_mode()) {
   case KK_RQ_ENV_OFF:
      return false;
   case KK_RQ_ENV_ON:
      return kosm_device_has_rt_render(device);
   case KK_RQ_ENV_DEFAULT:
      return ray_query_default_enabled(device) &&
             kosm_device_has_rt_render(device);
   }
   return false;
}

void
kk_as_get_properties(mtl_device *device, struct vk_properties *properties)
{
   const struct kosm_rt_caps *rt =
      kk_has_rt_v2(device) ? kosm_device_rt_caps(device) : NULL;
   if (rt) {
      /* Vulkan requires >= 2^24-1 geometries/instances and >= 2^29-1
       * primitives; queries exceeding rt_caps answer with sizes exceeding
       * device memory (PROTOCOL.md). */
      properties->maxGeometryCount =
         MAX2((uint64_t)rt->max_geometries, (1ull << 24) - 1);
      properties->maxInstanceCount =
         MAX2((uint64_t)rt->max_instances, (1ull << 24) - 1);
      properties->maxPrimitiveCount =
         MAX2((uint64_t)rt->max_primitives, (1ull << 29) - 1);
      properties->maxPerStageDescriptorAccelerationStructures =
         KK_MAX_DESCRIPTORS;
      properties->maxPerStageDescriptorUpdateAfterBindAccelerationStructures =
         KK_MAX_DESCRIPTORS;
      properties->maxDescriptorSetAccelerationStructures = KK_MAX_DESCRIPTORS;
      properties->maxDescriptorSetUpdateAfterBindAccelerationStructures =
         KK_MAX_DESCRIPTORS;
      properties->minAccelerationStructureScratchOffsetAlignment =
         rt->scratch_align ? rt->scratch_align : KOSM_AS2_SCRATCH_ALIGN;
   } else {
      properties->maxGeometryCount = 1;
      properties->maxInstanceCount = KOSM_AS_MAX_COUNT;
      properties->maxPrimitiveCount = KOSM_AS_MAX_COUNT;
      properties->maxPerStageDescriptorAccelerationStructures = 16;
      properties->maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 16;
      properties->maxDescriptorSetAccelerationStructures = 16;
      properties->maxDescriptorSetUpdateAfterBindAccelerationStructures = 16;
      properties->minAccelerationStructureScratchOffsetAlignment = 256;
   }
}

struct kk_as_format_info {
   VkFormat vk_format;
   enum kosm_as_format kosm_format;
   uint32_t size;
   uint32_t comp_align;
};

static const struct kk_as_format_info kk_as_formats[] = {
   { VK_FORMAT_R8G8_UNORM,               KOSM_AS_FORMAT_RG8_UNORM,      2, 1 },
   { VK_FORMAT_R8G8B8A8_UNORM,           KOSM_AS_FORMAT_RGBA8_UNORM,    4, 1 },
   { VK_FORMAT_R8G8_SNORM,               KOSM_AS_FORMAT_RG8_SNORM,      2, 1 },
   { VK_FORMAT_R8G8B8A8_SNORM,           KOSM_AS_FORMAT_RGBA8_SNORM,    4, 1 },
   { VK_FORMAT_R16G16_UNORM,             KOSM_AS_FORMAT_RG16_UNORM,     4, 2 },
   { VK_FORMAT_R16G16B16A16_UNORM,       KOSM_AS_FORMAT_RGBA16_UNORM,   8, 2 },
   { VK_FORMAT_R16G16_SNORM,             KOSM_AS_FORMAT_RG16_SNORM,     4, 2 },
   { VK_FORMAT_R16G16B16A16_SNORM,       KOSM_AS_FORMAT_RGBA16_SNORM,   8, 2 },
   { VK_FORMAT_R16G16_SFLOAT,            KOSM_AS_FORMAT_RG16_FLOAT,     4, 2 },
   { VK_FORMAT_R16G16B16A16_SFLOAT,      KOSM_AS_FORMAT_RGBA16_FLOAT,   8, 2 },
   { VK_FORMAT_R32G32_SFLOAT,            KOSM_AS_FORMAT_RG32_FLOAT,     8, 4 },
   { VK_FORMAT_R32G32B32_SFLOAT,         KOSM_AS_FORMAT_RGB32_FLOAT,   12, 4 },
   { VK_FORMAT_R32G32B32A32_SFLOAT,      KOSM_AS_FORMAT_RGBA32_FLOAT,  16, 4 },
   { VK_FORMAT_A2B10G10R10_UNORM_PACK32, KOSM_AS_FORMAT_RGB10A2_UNORM,  4, 4 },
};

static const struct kk_as_format_info *
kk_as_find_format(VkFormat format, uint64_t vertex_formats_mask)
{
   for (unsigned i = 0; i < ARRAY_SIZE(kk_as_formats); i++) {
      if (kk_as_formats[i].vk_format == format) {
         const uint32_t bit = (uint32_t)kk_as_formats[i].kosm_format;
         if (bit < 64u && ((vertex_formats_mask >> bit) & 1ull))
            return &kk_as_formats[i];
         return NULL;
      }
   }
   return NULL;
}

bool
kk_as_vertex_format_supported(mtl_device *device, VkFormat format)
{
   if (!kk_has_ray_query(device))
      return false;
   if (kk_has_rt_v2(device)) {
      const struct kosm_rt_caps *rt = kosm_device_rt_caps(device);
      return rt && kk_as_find_format(format, rt->vertex_formats) != NULL;
   }
   return format == VK_FORMAT_R32G32B32_SFLOAT;
}

static struct kk_as *
get_as(VkAccelerationStructureKHR handle)
{
   return (struct kk_as *)vk_acceleration_structure_from_handle(handle);
}

static bool
kk_as_ensure_host_locked(struct kk_device *dev, struct kk_as *as, uint32_t role,
                         uint64_t bytes);

uint64_t
kk_as_resource_id(VkAccelerationStructureKHR handle)
{
   if (!handle)
      return 0;

   /* A descriptor keeps the ID, so the storage has to stay what it is now. */
   struct kk_as *as = get_as(handle);
   simple_mtx_lock(&as->lock);
   if (as->placed && !as->host)
      kk_as_ensure_host_locked(
         container_of(as->vk.base.device, struct kk_device, vk), as,
         KOSM_AS2_GENERIC, as->vk.size);
   uint64_t resource = as->resource;
   simple_mtx_unlock(&as->lock);
   return resource;
}

/* ------------------------------------------------------------------------
 * RT v2 translation helpers
 * ------------------------------------------------------------------------ */

static inline const VkAccelerationStructureGeometryKHR *
kk_as_get_geom(const VkAccelerationStructureBuildGeometryInfoKHR *info,
               uint32_t i)
{
   return info->pGeometries ? &info->pGeometries[i] : info->ppGeometries[i];
}

static uint32_t
kk_as_build_flags(VkBuildAccelerationStructureFlagsKHR vk_flags)
{
   uint32_t flags = 0;
   if (vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
      flags |= KOSM_AS2_ALLOW_UPDATE;
   if (vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)
      flags |= KOSM_AS2_ALLOW_COMPACTION;
   if (vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
      flags |= KOSM_AS2_PREFER_FAST_TRACE;
   else if (vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR)
      flags |= KOSM_AS2_PREFER_FAST_BUILD;
   if (vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR)
      flags |= KOSM_AS2_LOW_MEMORY;
   return flags;
}

static uint32_t
kk_as_geom_flags(VkGeometryFlagsKHR vk_flags)
{
   uint32_t flags = 0;
   if (vk_flags & VK_GEOMETRY_OPAQUE_BIT_KHR)
      flags |= KOSM_AS_GEOMETRY_OPAQUE;
   if (vk_flags & VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR)
      flags |= KOSM_AS_GEOMETRY_NO_DUPLICATE;
   return flags;
}

static bool
kk_as_index_type(VkIndexType vk_index, uint16_t *out, uint32_t *bytes_out)
{
   switch (vk_index) {
   case VK_INDEX_TYPE_NONE_KHR:
      *out = KOSM_AS_INDEX_NONE;
      *bytes_out = 0;
      return true;
   case VK_INDEX_TYPE_UINT16:
      *out = KOSM_AS_INDEX_UINT16;
      *bytes_out = 2;
      return true;
   case VK_INDEX_TYPE_UINT32:
      *out = KOSM_AS_INDEX_UINT32;
      *bytes_out = 4;
      return true;
   default:
      return false;
   }
}

static uint64_t
kk_as_over_limit_size(const struct kosm_rt_caps *rt)
{
   uint64_t base = MAX2(rt->max_as_bytes, rt->budget_bytes);
   if (base > UINT64_MAX - (1ull << 30))
      return UINT64_MAX;
   return align64(base + (1ull << 30), 256);
}

static bool
kk_as_query_top_sizes(struct kk_device *dev, struct kosm_device *bridge,
                      uint32_t flags, uint32_t count, uint64_t *as_size_out,
                      uint64_t *build_scratch_out, uint64_t *update_scratch_out)
{
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (st) {
      pthread_mutex_lock(&st->lock);
      for (unsigned i = 0; i < KK_AS_TOP_CACHE_SIZE; i++) {
         const struct kk_as_top_cache_entry *e = &st->top_cache[i];
         if (e->valid && e->flags == flags && e->count == count) {
            *as_size_out = e->as_size;
            *build_scratch_out = e->build_scratch;
            *update_scratch_out = e->update_scratch;
            pthread_mutex_unlock(&st->lock);
            kk_as_dev_state_unref(st);
            return true;
         }
      }
      pthread_mutex_unlock(&st->lock);
   }

   uint32_t status = 0;
   uint64_t as_sz = 0, build_sc = 0, update_sc = 0;
   bool ok = kosm_query_as_sizes2(bridge, KOSM_AS2_TOP, flags, count, NULL,
                                  &as_sz, &build_sc, &update_sc, &status);
   if (ok) {
      *as_size_out = as_sz;
      *build_scratch_out = build_sc;
      *update_scratch_out = update_sc;
      if (st) {
         pthread_mutex_lock(&st->lock);
         uint32_t slot = st->top_cache_next++ % KK_AS_TOP_CACHE_SIZE;
         st->top_cache[slot] = (struct kk_as_top_cache_entry){
            .valid = true,
            .flags = flags,
            .count = count,
            .as_size = as_sz,
            .build_scratch = build_sc,
            .update_scratch = update_sc,
         };
         pthread_mutex_unlock(&st->lock);
      }
   }
   if (st)
      kk_as_dev_state_unref(st);
   return ok;
}

static bool
kk_as_set_converted_geoms(struct kk_as *as, const uint32_t *bits,
                          uint32_t words)
{
   free(as->converted_geoms);
   as->converted_geoms = NULL;
   as->converted_words = 0;
   if (!bits || !words)
      return true;
   as->converted_geoms = malloc((size_t)words * sizeof(uint32_t));
   if (!as->converted_geoms)
      return false;
   memcpy(as->converted_geoms, bits, (size_t)words * sizeof(uint32_t));
   as->converted_words = words;
   return true;
}

static void
kk_as_begin_compute_barriers(struct kk_cmd_buffer *cmd,
                             mtl_compute_encoder *enc,
                             enum mtl_stages before_stages)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   before_stages &= enabled_stages;

   enum mtl_stages chained_as =
      cmd->barrier.chained_stages[mtl_stage_to_index(
         MTL_STAGE_ACCELERATION_STRUCTURE)] &
      enabled_stages;
   if (chained_as) {
      mtl_barrier_after_queue_stages(enc, chained_as, before_stages,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      enum mtl_stages used_stages = mtl_compute_used_stages(enc);
      if (chained_as & used_stages) {
         mtl_barrier_after_encoder_stages(enc, chained_as & used_stages,
                                          before_stages,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
   }

   enum mtl_stages used = mtl_compute_used_stages(enc);
   enum mtl_stages prior =
      used & (MTL_STAGE_DISPATCH | MTL_STAGE_BLIT |
              MTL_STAGE_ACCELERATION_STRUCTURE) &
      enabled_stages;
   if (prior) {
      mtl_barrier_after_encoder_stages(enc, prior, before_stages,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }
}

/* ------------------------------------------------------------------------
 * Create / Destroy / DeviceAddress
 * ------------------------------------------------------------------------ */

static bool
kk_is_vkd3d(const struct kk_device *dev)
{
   const char *engine = dev->vk.physical->instance->app_info.engine_name;
   return engine && strcmp(engine, "vkd3d") == 0;
}

/* rb_tree puts what compares as less after the node: turned round, so that the
 * tree is in the order of the addresses. */
static int
cmp_input_address(const struct rb_node *node, const void *key)
{
   const struct kk_buffer *buffer =
      rb_node_data(struct kk_buffer, node, as_input);
   const uint64_t address = *(const uint64_t *)key;
   return buffer->vk.device_address < address   ? 1
          : buffer->vk.device_address > address ? -1
                                                : 0;
}

static int
cmp_input(const struct rb_node *a, const struct rb_node *b)
{
   return cmp_input_address(
      a, &rb_node_data(struct kk_buffer, b, as_input)->vk.device_address);
}

void
kk_as_note_input(struct kk_device *dev, struct kk_buffer *buffer)
{
   /* vkd3d-proton gives this usage to all it has, and counts its vertices. */
   if (!(buffer->vk.usage &
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR) ||
       !dev->vk.enabled_features.accelerationStructure || kk_is_vkd3d(dev) ||
       buffer->is_as_input)
      return;
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st)
      return;
   pthread_mutex_lock(&st->lock);
   rb_tree_insert(&st->inputs, &buffer->as_input, cmp_input);
   st->max_input_bytes = MAX2(st->max_input_bytes, buffer->vk.size);
   buffer->is_as_input = true;
   pthread_mutex_unlock(&st->lock);
   kk_as_dev_state_unref(st);
}

void
kk_as_forget_input(struct kk_device *dev, struct kk_buffer *buffer)
{
   if (!buffer->is_as_input)
      return;
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, false);
   if (!st)
      return;
   pthread_mutex_lock(&st->lock);
   rb_tree_remove(&st->inputs, &buffer->as_input);
   buffer->is_as_input = false;
   pthread_mutex_unlock(&st->lock);
   kk_as_dev_state_unref(st);
}

/* Many programs give maxVertex as the number of their vertices, which is one
 * more than the last one's index. Other drivers never look past the indices,
 * the helper refuses a range that leaves the buffer and gives up the context.
 * So take that one vertex off where no buffer has it. Buffers may overlap: one
 * that has it all settles the matter whatever else ends inside the range.
 */
static uint64_t
kk_as_trim_vertices(struct kk_device *dev, uint64_t address, uint64_t bytes,
                    uint64_t stride)
{
   if (kk_is_vkd3d(dev) || bytes <= stride)
      return bytes;
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, false);
   if (!st)
      return bytes;

   bool all = false, all_but_one = false;
   pthread_mutex_lock(&st->lock);
   /* The last buffer that starts at or before the address, then down to where
    * even the largest would end before it. */
   struct rb_node *node = NULL;
   for (struct rb_node *x = st->inputs.root; x;) {
      if (cmp_input_address(x, &address) >= 0) {
         node = x;
         x = x->right;
      } else {
         x = x->left;
      }
   }
   for (; node && !all; node = rb_node_prev(node)) {
      const struct kk_buffer *buffer =
         rb_node_data(struct kk_buffer, node, as_input);
      const uint64_t skipped = address - buffer->vk.device_address;
      if (skipped >= st->max_input_bytes)
         break;
      if (skipped >= buffer->vk.size)
         continue;
      const uint64_t left = buffer->vk.size - skipped;
      all = left >= bytes;
      all_but_one |= left >= bytes - stride;
   }
   pthread_mutex_unlock(&st->lock);
   kk_as_dev_state_unref(st);
   return !all && all_but_one ? bytes - stride : bytes;
}

/* D3D12 names an acceleration structure by its address alone. vkd3d-proton
 * makes a generic structure there over all the rest of the buffer and keeps
 * it for whatever the program builds at that address later, of either level.
 * Storage of that size for each would be many times the memory of the Mac,
 * and a copy to a higher address would have too little room.
 */
static bool
kk_as_is_placed(struct kk_device *dev,
                const VkAccelerationStructureCreateInfoKHR *info)
{
   return info->type == VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR &&
          kk_is_vkd3d(dev);
}

/* Storage of at least `bytes` for contents of `role`. What the structure had
 * stays until the structure goes, with its place in the directory.
 */
static bool
kk_as_ensure_host_locked(struct kk_device *dev, struct kk_as *as, uint32_t role,
                         uint64_t bytes)
{
   struct kosm_device *bridge = dev->mtl_handle;
   const struct kosm_rt_caps *rt = kosm_device_rt_caps(bridge);

   bytes = MAX2(bytes, (uint64_t)sizeof(struct kosm_as_header));
   if (as->host && as->host_bytes >= bytes &&
       (as->host_role == role || as->host_role == KOSM_AS2_GENERIC)) {
      as->host_role = role;
      return true;
   }
   if (!as->placed || bytes > rt->max_as_bytes)
      return false;

   /* Something rebuilt with a little more each time grows in steps. */
   if (as->host && as->host_role == role)
      bytes = MIN3(MAX2(bytes, as->host_bytes + as->host_bytes / 2),
                   MAX2(bytes, as->vk.size), rt->max_as_bytes);

   uint64_t resource = 0, token = 0;
   uint32_t status = 0;
   struct kosm_named *host =
      kosm_create_as2(bridge, role, bytes, &resource, &token, &status);
   if (!host || !resource || !token) {
      mtl_release(host);
      return false;
   }

   if (as->host) {
      struct kk_as_outgrown old = {.host = as->host, .resource = as->resource};
      util_dynarray_append(&as->outgrown, old);
   }
   as->host = host;
   as->resource = resource;
   as->token = token;
   as->host_bytes = bytes;
   as->host_role = role;
   return !as->sbt_bo || kk_as_sbt_upsert(dev, resource, as->sbt_bo);
}

/* A place for the compacted size, or 0 when there is none left. A slot is not
 * used again before its structure goes: an earlier write may still come. */
static uint64_t
kk_as_new_size_slot_locked(struct kk_device *dev, struct kk_as *as)
{
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st)
      return 0;

   as->size_slot = 0;
   if (!p_atomic_read(&st->sizes_bo)) {
      struct kk_as_bo_ref *ref =
         kk_as_bo_ref_new(st, KK_AS_SIZE_SLOTS * sizeof(uint64_t), 8);
      if (ref && p_atomic_cmpxchg(&st->sizes_bo, NULL, ref) != NULL)
         mtl_release(ref);
   }

   uint64_t addr = 0;
   pthread_mutex_lock(&st->lock);
   if (!st->finished && st->sizes_bo && st->sizes_bo->bo) {
      uint32_t slot = UINT32_MAX;
      if (util_dynarray_num_elements(&st->sizes_free, uint32_t))
         slot = util_dynarray_pop(&st->sizes_free, uint32_t);
      else if (st->sizes_used < KK_AS_SIZE_SLOTS)
         slot = st->sizes_used++;
      if (slot != UINT32_MAX) {
         p_atomic_set(&((uint64_t *)st->sizes_bo->bo->cpu)[slot], 0);
         util_dynarray_append(&as->size_slots, slot);
         as->size_slot = slot + 1;
         addr = st->sizes_bo->bo->gpu + slot * sizeof(uint64_t);
      }
   }
   pthread_mutex_unlock(&st->lock);
   kk_as_dev_state_unref(st);
   return addr;
}

/* The compacted size of the present contents if the GPU has written it. */
static uint64_t
kk_as_known_compact_size_locked(struct kk_device *dev, const struct kk_as *as)
{
   if (!as->size_slot)
      return 0;
   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, false);
   if (!st)
      return 0;
   pthread_mutex_lock(&st->lock);
   uint64_t size = 0;
   if (!st->finished && st->sizes_bo && st->sizes_bo->bo)
      size = p_atomic_read(
         &((uint64_t *)st->sizes_bo->bo->cpu)[as->size_slot - 1]);
   pthread_mutex_unlock(&st->lock);
   kk_as_dev_state_unref(st);
   return size;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateAccelerationStructureKHR(VkDevice device,
                                  const VkAccelerationStructureCreateInfoKHR *info,
                                  const VkAllocationCallbacks *allocator,
                                  VkAccelerationStructureKHR *out)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(vk_buffer, buffer, info->buffer);
   if (!dev->vk.enabled_features.accelerationStructure || info->deviceAddress ||
       info->createFlags)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   if (!info->size)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct kosm_device *bridge = dev->mtl_handle;
   const bool use_v2 = kk_has_rt_v2(bridge);
   uint32_t role = KOSM_AS2_GENERIC;
   switch (info->type) {
   case VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR:
      role = KOSM_AS2_BOTTOM;
      break;
   case VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR:
      role = KOSM_AS2_TOP;
      break;
   case VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR:
      role = KOSM_AS2_GENERIC;
      break;
   default:
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   if (use_v2) {
      const struct kosm_rt_caps *rt = kosm_device_rt_caps(bridge);
      if (!rt || info->size > rt->max_as_bytes)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   } else if (info->size > UINT32_MAX) {
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   struct kk_as *as = vk_object_zalloc(
      &dev->vk, allocator, sizeof(*as),
      VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
   if (!as)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   simple_mtx_init(&as->lock, mtx_plain);
   as->vk.buffer = buffer;
   as->vk.offset = info->offset;
   as->vk.size = info->size;
   as->v2 = use_v2;
   as->role = role;
   util_dynarray_init(&as->outgrown, NULL);
   util_dynarray_init(&as->size_slots, NULL);
   as->placed = use_v2 && kk_as_is_placed(dev, info);
   if (as->placed) {
      *out = vk_acceleration_structure_to_handle(&as->vk);
      return VK_SUCCESS;
   }
   as->host_bytes = info->size;
   as->host_role = role;

   if (use_v2) {
      uint32_t status = 0;
      as->host = kosm_create_as2(bridge, role, info->size, &as->resource,
                                 &as->token, &status);
      if (!as->host || !as->resource || !as->token) {
         mtl_release(as->host);
         simple_mtx_destroy(&as->lock);
         vk_object_free(&dev->vk, allocator, as);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
   } else {
      uint32_t slot = kosm_new_id(bridge, true);
      uint32_t as_id = slot ? kosm_new_id(bridge, true) : 0;
      as->host = as_id ? kosm_as_new(bridge, as_id) : NULL;
      if (!as->host && as_id)
         kosm_release_value_id(bridge, as_id);
      if (as->host) {
         struct kosm_create_as_storage r = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_AS, KOSM_WORDS(r), 0),
            .id = as->host->h.id,
            .serial = kosm_next_serial(bridge),
            .bytes = (uint32_t)info->size,
            .token_slot = slot,
         };
         kosm_ring_write(bridge, &r, sizeof(r), true);
         as->resource = kosm_value_wait(bridge, r.id, r.serial);
         as->token = kosm_value_wait(bridge, slot, r.serial);
      }
      if (slot)
         kosm_release_value_id(bridge, slot);
      if (!as->resource || !as->token) {
         mtl_release(as->host);
         simple_mtx_destroy(&as->lock);
         vk_object_free(&dev->vk, allocator, as);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
   }

   /* Pre-register explicit TLASes and generic ASes in the SBT directory, sized
    * conservatively from the AS byte budget so traces recorded before a build
    * or copy keep a valid SBT table without reallocating it. */
   if (role == KOSM_AS2_TOP || role == KOSM_AS2_GENERIC) {
      const struct kosm_rt_caps *rt =
         use_v2 ? kosm_device_rt_caps(bridge) : NULL;
      uint64_t cap_limit =
         role == KOSM_AS2_TOP && rt && rt->max_instances
            ? (uint64_t)rt->max_instances
            : 65536u;
      uint32_t init_cap =
         MAX2((uint32_t)MIN2(info->size / 64u, cap_limit), 256u);
      simple_mtx_lock(&as->lock);
      bool sbt_ok = kk_as_ensure_sbt_bo_locked(dev, as, init_cap);
      simple_mtx_unlock(&as->lock);
      if (!sbt_ok) {
         mtl_release(as->host);
         simple_mtx_destroy(&as->lock);
         vk_object_free(&dev->vk, allocator, as);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
   }

   *out = vk_acceleration_structure_to_handle(&as->vk);
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
kk_GetAccelerationStructureDeviceAddressKHR(
   VkDevice device, const VkAccelerationStructureDeviceAddressInfoKHR *info)
{
   return vk_acceleration_structure_get_va(
      &get_as(info->accelerationStructure)->vk);
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyAccelerationStructureKHR(VkDevice device,
                                   VkAccelerationStructureKHR handle,
                                   const VkAllocationCallbacks *allocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   if (!handle)
      return;
   struct kk_as *as = get_as(handle);
   if (as->sbt_bo) {
      kk_as_sbt_remove(dev, as->resource);
      mtl_release(as->sbt_bo);
      as->sbt_bo = NULL;
   }
   if (as->blas_addrs_bo) {
      mtl_release(as->blas_addrs_bo);
      as->blas_addrs_bo = NULL;
   }
   util_dynarray_foreach(&as->outgrown, struct kk_as_outgrown, old) {
      kk_as_sbt_remove(dev, old->resource);
      mtl_release(old->host);
   }
   util_dynarray_fini(&as->outgrown);
   if (util_dynarray_num_elements(&as->size_slots, uint32_t)) {
      struct kk_as_dev_state *st = kk_as_get_dev_state(dev, false);
      if (st) {
         pthread_mutex_lock(&st->lock);
         util_dynarray_append_dynarray(&st->sizes_free, &as->size_slots);
         pthread_mutex_unlock(&st->lock);
         kk_as_dev_state_unref(st);
      }
   }
   util_dynarray_fini(&as->size_slots);
   free(as->converted_geoms);
   mtl_release(as->host);
   simple_mtx_destroy(&as->lock);
   vk_object_free(&dev->vk, allocator, as);
}

/* ------------------------------------------------------------------------
 * Legacy RT v1 helpers (fallback when KOSM_FEATURE2_RT_V2 is absent)
 * ------------------------------------------------------------------------ */

static const VkAccelerationStructureGeometryKHR *
v1_geometry(const VkAccelerationStructureBuildGeometryInfoKHR *info,
            uint32_t *shape)
{
   if (info->geometryCount != 1)
      return NULL;
   const VkAccelerationStructureGeometryKHR *g =
      info->pGeometries ? info->pGeometries : info->ppGeometries[0];
   switch (g->geometryType) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      if (g->geometry.triangles.vertexFormat != VK_FORMAT_R32G32B32_SFLOAT ||
          (g->geometry.triangles.indexType != VK_INDEX_TYPE_NONE_KHR &&
           g->geometry.triangles.indexType != VK_INDEX_TYPE_UINT16 &&
           g->geometry.triangles.indexType != VK_INDEX_TYPE_UINT32))
         return NULL;
      *shape = KOSM_AS_TRIANGLES;
      break;
   case VK_GEOMETRY_TYPE_INSTANCES_KHR:
      *shape = KOSM_AS_INSTANCES;
      break;
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      *shape = KOSM_AS_BOXES;
      break;
   default:
      return NULL;
   }
   return g;
}

static uint32_t
v1_input_bytes(uint32_t count, uint32_t shape)
{
   return align(MAX2(1u, count) * kosm_as_stride(shape), 256);
}

/* ------------------------------------------------------------------------
 * vkGetAccelerationStructureBuildSizesKHR
 * ------------------------------------------------------------------------ */

static void
set_over_limit_sizes(VkAccelerationStructureBuildSizesInfoKHR *sizes,
                     const struct kosm_rt_caps *rt, bool allow_update)
{
   const uint64_t huge = kk_as_over_limit_size(rt);
   sizes->accelerationStructureSize = huge;
   sizes->buildScratchSize = huge;
   sizes->updateScratchSize = allow_update ? huge : 0;
}

VKAPI_ATTR void VKAPI_CALL
kk_GetAccelerationStructureBuildSizesKHR(
   VkDevice device, VkAccelerationStructureBuildTypeKHR type,
   const VkAccelerationStructureBuildGeometryInfoKHR *info,
   const uint32_t *counts, VkAccelerationStructureBuildSizesInfoKHR *sizes)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kosm_device *bridge = dev->mtl_handle;
   sizes->accelerationStructureSize = 0;
   sizes->buildScratchSize = 0;
   sizes->updateScratchSize = 0;

   if (!dev->vk.enabled_features.accelerationStructure ||
       type == VK_ACCELERATION_STRUCTURE_BUILD_TYPE_HOST_KHR)
      return;

   if (!kk_has_rt_v2(bridge)) {
      uint32_t shape;
      if (!v1_geometry(info, &shape) || counts[0] > KOSM_AS_MAX_COUNT)
         return;
      uint32_t slot = kosm_new_id(bridge, true);
      if (!slot)
         return;
      struct kosm_query_geometry_sizes r = {
         KOSM_HDR(KOSM_OP_QUERY_AS_SIZES,
                  KOSM_WORDS(struct kosm_query_geometry_sizes), shape),
         slot,
         kosm_next_serial(bridge),
         counts[0],
      };
      kosm_ring_write(bridge, &r, sizeof(r), true);
      uint64_t answer = kosm_value_wait(bridge, slot, r.serial);
      kosm_release_value_id(bridge, slot);
      if (answer) {
         sizes->accelerationStructureSize = (uint32_t)answer;
         sizes->buildScratchSize = v1_input_bytes(counts[0], shape) + (answer >> 32);
      }
      return;
   }

   const struct kosm_rt_caps *rt = kosm_device_rt_caps(bridge);
   const uint32_t build_flags = kk_as_build_flags(info->flags);
   const bool allow_update = (build_flags & KOSM_AS2_ALLOW_UPDATE) != 0;
   const bool allow_data_access =
      (info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) != 0;
   const uint32_t scratch_align =
      rt->scratch_align ? rt->scratch_align : KOSM_AS2_SCRATCH_ALIGN;

   if (info->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
      if (info->geometryCount > 1) {
         set_over_limit_sizes(sizes, rt, allow_update);
         return;
      }
      uint32_t inst_count = 0;
      if (info->geometryCount == 1) {
         const VkAccelerationStructureGeometryKHR *vg = kk_as_get_geom(info, 0);
         if (vg->geometryType != VK_GEOMETRY_TYPE_INSTANCES_KHR) {
            set_over_limit_sizes(sizes, rt, allow_update);
            return;
         }
         inst_count = counts ? counts[0] : 0;
      }
      if (inst_count > rt->max_instances) {
         set_over_limit_sizes(sizes, rt, allow_update);
         return;
      }

      uint64_t as_sz = 0, build_sc = 0, update_sc = 0;
      if (!kk_as_query_top_sizes(dev, bridge, build_flags, inst_count, &as_sz,
                                 &build_sc, &update_sc)) {
         set_over_limit_sizes(sizes, rt, allow_update);
         return;
      }
      const uint64_t prep_bytes =
         inst_count
            ? align64((uint64_t)inst_count * sizeof(struct kosm_as_instance), 16)
            : 0;
      sizes->accelerationStructureSize =
         MAX2(as_sz, (uint64_t)sizeof(struct kosm_as_header));
      sizes->buildScratchSize =
         MAX2(align64(build_sc, 16) + prep_bytes, (uint64_t)scratch_align);
      sizes->updateScratchSize =
         allow_update
            ? MAX2(align64(update_sc, 16) + prep_bytes, (uint64_t)scratch_align)
            : 0;
      return;
   }

   if (info->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) {
      set_over_limit_sizes(sizes, rt, allow_update);
      return;
   }

   const uint32_t geom_count = info->geometryCount;
   if (geom_count > rt->max_geometries) {
      set_over_limit_sizes(sizes, rt, allow_update);
      return;
   }

   struct kosm_as_geometry stack_primary[32];
   struct kosm_as_geometry stack_alt[32];
   struct kosm_as_geometry *primary = stack_primary;
   struct kosm_as_geometry *alt = stack_alt;
   if (geom_count > ARRAY_SIZE(stack_primary)) {
      primary = calloc(geom_count, sizeof(*primary));
      alt = calloc(geom_count, sizeof(*alt));
      if (!primary || !alt) {
         free(primary);
         free(alt);
         set_over_limit_sizes(sizes, rt, allow_update);
         return;
      }
   } else if (geom_count > 0) {
      memset(primary, 0, geom_count * sizeof(*primary));
      memset(alt, 0, geom_count * sizeof(*alt));
   }

   uint64_t total_prims = 0;
   uint64_t prep_bytes = 0;
   bool has_alt = false;
   bool valid = true;
   uint32_t common_type = UINT32_MAX;

   for (uint32_t i = 0; i < geom_count; i++) {
      const VkAccelerationStructureGeometryKHR *vg = kk_as_get_geom(info, i);
      const uint32_t prims = counts ? counts[i] : 0;
      total_prims += prims;
      if (total_prims > rt->max_primitives) {
         valid = false;
         break;
      }

      uint32_t gflags = kk_as_geom_flags(vg->flags);
      if (vg->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
         if (common_type != UINT32_MAX && common_type != KOSM_AS_TRIANGLES) {
            valid = false;
            break;
         }
         common_type = KOSM_AS_TRIANGLES;

         const VkAccelerationStructureGeometryTrianglesDataKHR *tri =
            &vg->geometry.triangles;
         const struct kk_as_format_info *fmt =
            kk_as_find_format(tri->vertexFormat, rt->vertex_formats);
         uint16_t idx_type = 0;
         uint32_t idx_bytes = 0;
         if (!fmt || !kk_as_index_type(tri->indexType, &idx_type, &idx_bytes)) {
            valid = false;
            break;
         }
         if (tri->transformData.deviceAddress != 0)
            gflags |= KOSM_AS_GEOMETRY_TRANSFORM;

         const uint32_t data_bytes = (allow_data_access && prims > 0) ? 36u : 0u;
         const bool has_transform = (gflags & KOSM_AS_GEOMETRY_TRANSFORM) != 0;
         const bool bad_stride = (tri->vertexStride < fmt->size) ||
                                 ((tri->vertexStride % fmt->comp_align) != 0) ||
                                 (tri->vertexStride > UINT32_MAX);
         /* With ALLOW_UPDATE on sub-4B-aligned formats, we always convert so
          * build and update share identical as2_shape even if addresses are
          * 2B/1B-aligned at update time. Vulkan ignores vertexStride during
          * vkGetAccelerationStructureBuildSizesKHR, so always reserve unpack
          * scratch and query the converted RGB32_FLOAT form when it differs
          * from the native descriptor. */
         const bool always_conv = prims > 0 && allow_update && fmt->comp_align < 4;
         const bool diff_alt =
            prims > 0 && !always_conv &&
            (fmt->kosm_format != KOSM_AS_FORMAT_RGB32_FLOAT ||
             idx_type != KOSM_AS_INDEX_NONE);

         struct kosm_as_geometry *g = &primary[i];
         g->type = KOSM_AS_TRIANGLES;
         g->flags = gflags;
         g->primitives = prims;
         g->data_bytes = data_bytes;
         g->data_stride = data_bytes;
         if (always_conv) {
            g->vertex_format = KOSM_AS_FORMAT_RGB32_FLOAT;
            g->index_type = KOSM_AS_INDEX_NONE;
            g->stride = 12u;
            alt[i] = *g;
         } else {
            g->vertex_format = (uint16_t)fmt->kosm_format;
            g->index_type = idx_type;
            g->stride = bad_stride ? align(fmt->size, fmt->comp_align)
                                   : (uint32_t)tri->vertexStride;
            alt[i] = *g;
            if (diff_alt) {
               has_alt = true;
               alt[i].vertex_format = KOSM_AS_FORMAT_RGB32_FLOAT;
               alt[i].index_type = KOSM_AS_INDEX_NONE;
               alt[i].stride = 12u;
            }
         }
         if (prims > 0) {
            /* Reserve one 36B/prim buffer for unpack/data, plus a second when
             * both conversion and transformed position-fetch data are needed. */
            const uint64_t one_buf = align64(36ull * prims, 16);
            prep_bytes += (allow_data_access && has_transform) ? 2 * one_buf
                                                               : one_buf;
         }
      } else if (vg->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) {
         if (common_type != UINT32_MAX && common_type != KOSM_AS_BOXES) {
            valid = false;
            break;
         }
         common_type = KOSM_AS_BOXES;

         /* Always unpack non-empty AABBs into tightly packed 24B scratch
          * (matching CmdBuild, which also applies 1-ULP conservative outward
          * expansion for exact face/edge/corner ray watertightness). */
         struct kosm_as_geometry *g = &primary[i];
         g->type = KOSM_AS_BOXES;
         g->flags = gflags;
         g->primitives = prims;
         g->stride = 24u;
         alt[i] = *g;
         if (prims > 0)
            prep_bytes += align64(24ull * prims, 16);
      } else {
         valid = false;
         break;
      }
   }

   uint64_t as_sz = 0, build_sc = 0, update_sc = 0;
   uint32_t status = 0;
   if (valid) {
      valid = kosm_query_as_sizes2(bridge, KOSM_AS2_BOTTOM, build_flags,
                                   geom_count, geom_count ? primary : NULL,
                                   &as_sz, &build_sc, &update_sc, &status);
   }
   if (valid && has_alt) {
      uint64_t as_sz2 = 0, build_sc2 = 0, update_sc2 = 0;
      uint32_t status2 = 0;
      valid = kosm_query_as_sizes2(bridge, KOSM_AS2_BOTTOM, build_flags,
                                   geom_count, alt, &as_sz2, &build_sc2,
                                   &update_sc2, &status2);
      if (valid) {
         as_sz = MAX2(as_sz, as_sz2);
         build_sc = MAX2(build_sc, build_sc2);
         update_sc = MAX2(update_sc, update_sc2);
      }
   }

   if (primary != stack_primary) {
      free(primary);
      free(alt);
   }

   if (!valid) {
      set_over_limit_sizes(sizes, rt, allow_update);
      return;
   }

   sizes->accelerationStructureSize =
      MAX2(as_sz, (uint64_t)sizeof(struct kosm_as_header));
   sizes->buildScratchSize =
      MAX2(align64(build_sc, 16) + prep_bytes, (uint64_t)scratch_align);
   sizes->updateScratchSize =
      allow_update
         ? MAX2(align64(update_sc, 16) + prep_bytes, (uint64_t)scratch_align)
         : 0;
}

/* ------------------------------------------------------------------------
 * vkCmdBuildAccelerationStructuresKHR
 * ------------------------------------------------------------------------ */

struct kk_as_unpack_job {
   bool is_aabb;
   uint64_t dst_addr;
   uint64_t src_addr;
   uint64_t idx_addr;
   uint32_t idx_bytes;
   uint32_t format;
   uint64_t stride;
   uint32_t first_vertex;
   uint64_t matrix_addr;
   uint32_t count;
};

struct kk_as_build_plan {
   struct kk_as *dst;
   struct kk_as *src;
   bool update;
   uint32_t type;
   uint32_t build_flags;
   uint32_t as_count; /* geom_count for BOTTOM, instance_count for TOP */
   uint64_t metal_scratch_addr;
   uint64_t metal_scratch_bytes;
   uint64_t update_scratch_bytes;
   /* TOP only */
   uint64_t inst_scratch_addr;
   uint64_t inst_input_addr;
   uint64_t sbt_gpu;
   uint64_t blas_addrs_gpu;
   bool inst_pointers;
   /* BOTTOM only */
   struct kosm_as_geometry *geoms;
   uint32_t *conv_bits;
   uint32_t conv_words;
   struct util_dynarray unpacks; /* struct kk_as_unpack_job */
};

static void
kk_as_build_plan_fini(struct kk_as_build_plan *plan)
{
   free(plan->geoms);
   free(plan->conv_bits);
   util_dynarray_fini(&plan->unpacks);
}

static void
kk_cmd_build_as_v1(struct kk_cmd_buffer *cmd, uint32_t count,
                   const VkAccelerationStructureBuildGeometryInfoKHR *infos,
                   const VkAccelerationStructureBuildRangeInfoKHR *const *ranges)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   for (uint32_t i = 0; i < count; i++) {
      const VkAccelerationStructureBuildGeometryInfoKHR *info = &infos[i];
      const VkAccelerationStructureBuildRangeInfoKHR *range = ranges[i];
      uint32_t shape;
      const VkAccelerationStructureGeometryKHR *g = v1_geometry(info, &shape);
      if (!g || !range || range->primitiveCount > KOSM_AS_MAX_COUNT ||
          info->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      uint32_t n = range->primitiveCount;
      struct kk_as *as = get_as(info->dstAccelerationStructure);
      uint64_t header = vk_acceleration_structure_get_va(&as->vk);
      uint64_t scratch = info->scratchData.deviceAddress;
      struct kk_grid grid = kk_grid_1d(MAX2(n, 1u));
      enum mtl_stages enabled_stages = kk_enabled_stages(dev);
      mtl_compute_encoder *enc = cs_get_compute(cmd);
      kk_as_begin_compute_barriers(cmd, enc, MTL_STAGE_DISPATCH);
      libkk_as_write_header(
         cmd, kk_grid_1d(1u), false, header, as->token, as->resource,
         as->vk.size,
         shape == KOSM_AS_INSTANCES ? KOSM_AS2_TOP : KOSM_AS2_BOTTOM,
         KOSM_AS_HEADER_VERSION, 0ull);
      if (shape == KOSM_AS_INSTANCES) {
         simple_mtx_lock(&as->lock);
         bool sbt_ok = kk_as_ensure_sbt_bo_locked(dev, as, n);
         uint64_t sbt_gpu = 0;
         if (sbt_ok) {
            kosm_cmdbuf_retain(cmd->metal.cmd_buf, as->sbt_bo);
            sbt_gpu = as->sbt_bo->bo->gpu;
            as->sbt_count = n;
         }
         simple_mtx_unlock(&as->lock);
         if (!sbt_ok) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         const VkAccelerationStructureGeometryInstancesDataKHR *in =
            &g->geometry.instances;
         libkk_as_instances(cmd, grid, false, scratch,
                            in->data.deviceAddress + range->primitiveOffset,
                            in->arrayOfPointers, n, 0ull, 0ull, sbt_gpu, 0ull);
      } else {
         uint64_t input, stride, indices = 0, matrix = 0;
         uint32_t index_bytes = 0;
         if (shape == KOSM_AS_BOXES) {
            input = g->geometry.aabbs.data.deviceAddress + range->primitiveOffset;
            stride = g->geometry.aabbs.stride;
         } else {
            const VkAccelerationStructureGeometryTrianglesDataKHR *t =
               &g->geometry.triangles;
            input = t->vertexData.deviceAddress;
            stride = t->vertexStride;
            if (t->indexType == VK_INDEX_TYPE_NONE_KHR)
               input += range->primitiveOffset;
            else {
               indices = t->indexData.deviceAddress + range->primitiveOffset;
               index_bytes = t->indexType == VK_INDEX_TYPE_UINT16 ? 2 : 4;
            }
            if (t->transformData.deviceAddress)
               matrix = t->transformData.deviceAddress + range->transformOffset;
         }
         libkk_as_geometry(cmd, grid, false, scratch, input, indices,
                           index_bytes, stride, range->firstVertex, matrix,
                           shape == KOSM_AS_BOXES, n, header, as->token);
      }
      if (cmd->metal.compute) {
         mtl_barrier_after_stages(
            cmd->metal.compute, MTL_STAGE_DISPATCH,
            (MTL_STAGE_ACCELERATION_STRUCTURE | MTL_STAGE_DISPATCH) &
               enabled_stages,
            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
      cs_end(cmd);
      kosm_build_geometry(cmd->metal.cmd_buf, as->host, shape, n,
                          (g->flags & VK_GEOMETRY_OPAQUE_BIT_KHR) != 0, scratch,
                          scratch + v1_input_bytes(n, shape));
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_ACCELERATION_STRUCTURE);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBuildAccelerationStructuresKHR(
   VkCommandBuffer commandBuffer, uint32_t count,
   const VkAccelerationStructureBuildGeometryInfoKHR *infos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ranges)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kosm_device *bridge = dev->mtl_handle;

   if (!count)
      return;

   if (!kk_has_rt_v2(bridge)) {
      kk_cmd_build_as_v1(cmd, count, infos, ranges);
      return;
   }

   const struct kosm_rt_caps *rt = kosm_device_rt_caps(bridge);
   struct kk_as_build_plan stack_plans[8];
   struct kk_as_build_plan *plans = stack_plans;
   if (count > ARRAY_SIZE(stack_plans)) {
      plans = calloc(count, sizeof(*plans));
      if (!plans) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   } else {
      memset(plans, 0, count * sizeof(*plans));
   }

   VkResult err = VK_SUCCESS;
   uint32_t built_plans = 0;

   for (uint32_t i = 0; i < count; i++) {
      const VkAccelerationStructureBuildGeometryInfoKHR *info = &infos[i];
      const VkAccelerationStructureBuildRangeInfoKHR *range = ranges[i];
      struct kk_as_build_plan *plan = &plans[i];
      util_dynarray_init(&plan->unpacks, NULL);
      built_plans = i + 1;

      if (info->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR &&
          info->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
         err = VK_ERROR_FEATURE_NOT_PRESENT;
         break;
      }
      const bool update =
         info->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
      struct kk_as *dst = get_as(info->dstAccelerationStructure);
      struct kk_as *src =
         update ? get_as(info->srcAccelerationStructure) : NULL;
      if (!dst || !dst->v2 || (update && (!src || !src->v2))) {
         err = VK_ERROR_FEATURE_NOT_PRESENT;
         break;
      }

      uint32_t type = 0;
      if (info->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
         type = KOSM_AS2_TOP;
      else if (info->type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
         type = KOSM_AS2_BOTTOM;
      else {
         err = VK_ERROR_FEATURE_NOT_PRESENT;
         break;
      }
      simple_mtx_lock(&dst->lock);
      uint32_t dst_role = dst->role;
      simple_mtx_unlock(&dst->lock);
      uint32_t src_role = KOSM_AS2_GENERIC;
      if (update) {
         simple_mtx_lock(&src->lock);
         src_role = src->role;
         simple_mtx_unlock(&src->lock);
      }
      if ((!dst->placed && dst_role != KOSM_AS2_GENERIC && dst_role != type) ||
          (update && src_role != KOSM_AS2_GENERIC && src_role != type)) {
         err = VK_ERROR_FEATURE_NOT_PRESENT;
         break;
      }

      const uint32_t build_flags = kk_as_build_flags(info->flags);
      const bool allow_update = (build_flags & KOSM_AS2_ALLOW_UPDATE) != 0;
      const bool allow_data_access =
         (info->flags &
          VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) != 0;

      plan->dst = dst;
      plan->src = src;
      plan->update = update;
      plan->type = type;
      plan->build_flags = build_flags;

      if (type == KOSM_AS2_TOP) {
         if (info->geometryCount > 1) {
            err = VK_ERROR_FEATURE_NOT_PRESENT;
            break;
         }
         uint32_t n = 0;
         if (info->geometryCount == 1) {
            const VkAccelerationStructureGeometryKHR *vg =
               kk_as_get_geom(info, 0);
            if (!range || vg->geometryType != VK_GEOMETRY_TYPE_INSTANCES_KHR) {
               err = VK_ERROR_FEATURE_NOT_PRESENT;
               break;
            }
            n = range[0].primitiveCount;
            plan->inst_input_addr =
               vg->geometry.instances.data.deviceAddress +
               range[0].primitiveOffset;
            plan->inst_pointers = vg->geometry.instances.arrayOfPointers != 0;
         }
         if (n > rt->max_instances) {
            err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            break;
         }

         uint64_t as_sz = 0, build_sc = 0, update_sc = 0;
         if (!kk_as_query_top_sizes(dev, bridge, build_flags, n, &as_sz,
                                    &build_sc, &update_sc)) {
            err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            break;
         }
         if (update)
            as_sz = MAX2(as_sz, src->host_bytes);
         simple_mtx_lock(&dst->lock);
         bool sbt_ok =
            (!dst->placed || kk_as_ensure_host_locked(dev, dst, type, as_sz)) &&
            kk_as_ensure_sbt_bo_locked(dev, dst, n);
         bool addrs_ok =
            sbt_ok && kk_as_ensure_blas_addrs_bo_locked(dev, dst, n);
         if (addrs_ok) {
            kosm_cmdbuf_retain(cmd->metal.cmd_buf, dst->sbt_bo);
            kosm_cmdbuf_retain(cmd->metal.cmd_buf, dst->blas_addrs_bo);
            plan->sbt_gpu = dst->sbt_bo->bo->gpu;
            plan->blas_addrs_gpu = dst->blas_addrs_bo->bo->gpu;
         }
         simple_mtx_unlock(&dst->lock);
         if (!addrs_ok) {
            err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            break;
         }

         const uint64_t metal_sc = update ? update_sc : build_sc;
         plan->as_count = n;
         plan->metal_scratch_addr =
            metal_sc ? info->scratchData.deviceAddress : 0;
         plan->metal_scratch_bytes = metal_sc;
         plan->update_scratch_bytes = update_sc;
         const uint64_t prep_cursor =
            metal_sc ? align64(info->scratchData.deviceAddress + metal_sc, 16)
                     : info->scratchData.deviceAddress;
         plan->inst_scratch_addr = n ? prep_cursor : 0;
         continue;
      }

      /* BOTTOM build/update */
      const uint32_t geom_count = info->geometryCount;
      if (geom_count > rt->max_geometries || (geom_count > 0 && !range)) {
         err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         break;
      }
      plan->as_count = geom_count;
      if (geom_count > 0) {
         plan->geoms = calloc(geom_count, sizeof(*plan->geoms));
         plan->conv_words = (geom_count + 31u) / 32u;
         plan->conv_bits = calloc(plan->conv_words, sizeof(uint32_t));
         if (!plan->geoms || !plan->conv_bits) {
            err = VK_ERROR_OUT_OF_HOST_MEMORY;
            break;
         }
      }

      uint32_t *src_conv_snap = NULL;
      uint32_t src_conv_words = 0;
      bool src_reuse_update = false;
      uint64_t src_update_sc = 0;
      if (update) {
         simple_mtx_lock(&src->lock);
         if (src->converted_geoms && src->converted_words) {
            src_conv_snap =
               malloc((size_t)src->converted_words * sizeof(uint32_t));
            if (src_conv_snap) {
               memcpy(src_conv_snap, src->converted_geoms,
                      (size_t)src->converted_words * sizeof(uint32_t));
               src_conv_words = src->converted_words;
            }
         }
         if (src->built && src->role == KOSM_AS2_BOTTOM &&
             src->geom_count == geom_count && src->build_flags == build_flags) {
            src_reuse_update = true;
            src_update_sc = src->update_scratch_bytes;
         }
         simple_mtx_unlock(&src->lock);
      }

      uint64_t total_prims = 0;
      uint32_t common_type = UINT32_MAX;
      for (uint32_t g_idx = 0; g_idx < geom_count; g_idx++) {
         const VkAccelerationStructureGeometryKHR *vg =
            kk_as_get_geom(info, g_idx);
         const VkAccelerationStructureBuildRangeInfoKHR *gr = &range[g_idx];
         const uint32_t prims = gr->primitiveCount;
         total_prims += prims;
         if (total_prims > rt->max_primitives) {
            err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            break;
         }
         uint32_t gflags = kk_as_geom_flags(vg->flags);
         struct kosm_as_geometry *g = &plan->geoms[g_idx];

         if (vg->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
            if (common_type != UINT32_MAX && common_type != KOSM_AS_TRIANGLES) {
               err = VK_ERROR_FEATURE_NOT_PRESENT;
               break;
            }
            common_type = KOSM_AS_TRIANGLES;

            const VkAccelerationStructureGeometryTrianglesDataKHR *tri =
               &vg->geometry.triangles;
            const struct kk_as_format_info *fmt =
               kk_as_find_format(tri->vertexFormat, rt->vertex_formats);
            uint16_t idx_type = 0;
            uint32_t idx_bytes = 0;
            if (!fmt ||
                !kk_as_index_type(tri->indexType, &idx_type, &idx_bytes)) {
               err = VK_ERROR_FEATURE_NOT_PRESENT;
               break;
            }
            if (tri->transformData.deviceAddress != 0)
               gflags |= KOSM_AS_GEOMETRY_TRANSFORM;

            const uint64_t vert_base =
               tri->vertexData.deviceAddress +
               (idx_type == KOSM_AS_INDEX_NONE ? gr->primitiveOffset : 0) +
               (uint64_t)gr->firstVertex * tri->vertexStride;
            const bool bad_stride =
               (tri->vertexStride < fmt->size) ||
               ((tri->vertexStride % fmt->comp_align) != 0) ||
               (tri->vertexStride > UINT32_MAX);
            const bool bad_addr = (vert_base & 3u) != 0;
            const bool src_was_conv =
               src_conv_snap && (g_idx >> 5) < src_conv_words &&
               (src_conv_snap[g_idx >> 5] & (1u << (g_idx & 31u))) != 0;
            const bool force_conv =
               (allow_update && fmt->comp_align < 4) ||
               (update && src_was_conv);
            const bool convert =
               prims > 0 && (bad_stride || bad_addr || force_conv);
            if (convert)
               plan->conv_bits[g_idx >> 5] |= 1u << (g_idx & 31u);

            g->type = KOSM_AS_TRIANGLES;
            g->flags = gflags;
            g->primitives = prims;
            g->vertex_format =
               convert ? KOSM_AS_FORMAT_RGB32_FLOAT : (uint16_t)fmt->kosm_format;
            g->index_type = convert ? KOSM_AS_INDEX_NONE : idx_type;
            g->stride = convert ? 12u
                                : (bad_stride ? align(fmt->size, fmt->comp_align)
                                              : (uint32_t)tri->vertexStride);
            g->data_bytes = (allow_data_access && prims > 0) ? 36u : 0u;
            g->data_stride = g->data_bytes;
         } else if (vg->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) {
            if (common_type != UINT32_MAX && common_type != KOSM_AS_BOXES) {
               err = VK_ERROR_FEATURE_NOT_PRESENT;
               break;
            }
            common_type = KOSM_AS_BOXES;

            /* Always unpack non-empty AABBs to tight 24B scratch with 1-ULP
             * conservative expansion so build/update shapes match and Metal's
             * slab test handles rays lying on exact AABB faces/edges/corners. */
            const bool convert = prims > 0;
            if (convert)
               plan->conv_bits[g_idx >> 5] |= 1u << (g_idx & 31u);

            g->type = KOSM_AS_BOXES;
            g->flags = gflags;
            g->primitives = prims;
            g->stride = 24u;
         } else {
            err = VK_ERROR_FEATURE_NOT_PRESENT;
            break;
         }
      }
      free(src_conv_snap);
      if (err != VK_SUCCESS)
         break;

      /* Query exact Metal scratch size (reuse cached update scratch on refits). */
      uint64_t metal_sc = 0, update_sc = 0, as_sz = 0;
      if (src_reuse_update) {
         metal_sc = src_update_sc;
         update_sc = src_update_sc;
      } else {
         uint64_t build_sc = 0;
         uint32_t status = 0;
         if (!kosm_query_as_sizes2(bridge, KOSM_AS2_BOTTOM, build_flags,
                                   geom_count, geom_count ? plan->geoms : NULL,
                                   &as_sz, &build_sc, &update_sc, &status)) {
            err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            break;
         }
         metal_sc = update ? update_sc : build_sc;
      }
      if (dst->placed) {
         if (update)
            as_sz = MAX2(as_sz, src->host_bytes);
         simple_mtx_lock(&dst->lock);
         const bool host_ok = kk_as_ensure_host_locked(dev, dst, type, as_sz);
         simple_mtx_unlock(&dst->lock);
         if (!host_ok) {
            err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            break;
         }
      }

      plan->metal_scratch_addr = metal_sc ? info->scratchData.deviceAddress : 0;
      plan->metal_scratch_bytes = metal_sc;
      plan->update_scratch_bytes = update_sc;

      uint64_t prep_cursor =
         metal_sc ? align64(info->scratchData.deviceAddress + metal_sc, 16)
                  : info->scratchData.deviceAddress;

      /* Second pass: assign GPU addresses and schedule Phase 1 unpack jobs. */
      for (uint32_t g_idx = 0; g_idx < geom_count; g_idx++) {
         struct kosm_as_geometry *g = &plan->geoms[g_idx];
         const uint32_t prims = g->primitives;
         if (!prims)
            continue;
         const VkAccelerationStructureGeometryKHR *vg =
            kk_as_get_geom(info, g_idx);
         const VkAccelerationStructureBuildRangeInfoKHR *gr = &range[g_idx];
         const bool convert =
            (plan->conv_bits[g_idx >> 5] & (1u << (g_idx & 31u))) != 0;

         if (g->type == KOSM_AS_TRIANGLES) {
            const VkAccelerationStructureGeometryTrianglesDataKHR *tri =
               &vg->geometry.triangles;
            const struct kk_as_format_info *fmt =
               kk_as_find_format(tri->vertexFormat, rt->vertex_formats);
            uint16_t idx_type = 0;
            uint32_t idx_bytes = 0;
            kk_as_index_type(tri->indexType, &idx_type, &idx_bytes);

            const uint64_t transform_addr =
               (g->flags & KOSM_AS_GEOMETRY_TRANSFORM)
                  ? (tri->transformData.deviceAddress + gr->transformOffset)
                  : 0;
            const uint64_t src_vert_addr =
               tri->vertexData.deviceAddress +
               (idx_type == KOSM_AS_INDEX_NONE ? gr->primitiveOffset : 0);
            const uint64_t idx_addr =
               idx_type != KOSM_AS_INDEX_NONE
                  ? tri->indexData.deviceAddress + gr->primitiveOffset
                  : 0;

            uint64_t conv_addr = 0;
            uint64_t data_addr = 0;
            if (convert) {
               conv_addr = prep_cursor;
               prep_cursor += align64(36ull * prims, 16);
               struct kk_as_unpack_job job = {
                  .is_aabb = false,
                  .dst_addr = conv_addr,
                  .src_addr = src_vert_addr,
                  .idx_addr = idx_addr,
                  .idx_bytes = idx_bytes,
                  .format = (uint32_t)fmt->kosm_format,
                  .stride = tri->vertexStride,
                  .first_vertex = gr->firstVertex,
                  .matrix_addr = 0,
                  .count = prims,
               };
               util_dynarray_append(&plan->unpacks, job);
               if (g->data_bytes) {
                  if (transform_addr) {
                     data_addr = prep_cursor;
                     prep_cursor += align64(36ull * prims, 16);
                     job.dst_addr = data_addr;
                     job.matrix_addr = transform_addr;
                     util_dynarray_append(&plan->unpacks, job);
                  } else {
                     data_addr = conv_addr;
                  }
               }
            } else if (g->data_bytes) {
               data_addr = prep_cursor;
               prep_cursor += align64(36ull * prims, 16);
               struct kk_as_unpack_job job = {
                  .is_aabb = false,
                  .dst_addr = data_addr,
                  .src_addr = src_vert_addr,
                  .idx_addr = idx_addr,
                  .idx_bytes = idx_bytes,
                  .format = (uint32_t)fmt->kosm_format,
                  .stride = tri->vertexStride,
                  .first_vertex = gr->firstVertex,
                  .matrix_addr = transform_addr,
                  .count = prims,
               };
               util_dynarray_append(&plan->unpacks, job);
            }

            if (convert) {
               g->input = kosm_u64_make(conv_addr);
               g->input_bytes = kosm_u64_make(36ull * prims);
               g->indices = kosm_u64_make(0);
            } else {
               const uint64_t vert_base =
                  src_vert_addr + (uint64_t)gr->firstVertex * g->stride;
               g->input = kosm_u64_make(vert_base);
               if (idx_type == KOSM_AS_INDEX_NONE) {
                  g->input_bytes = kosm_u64_make(
                     (3ull * prims - 1) * g->stride + fmt->size);
                  g->indices = kosm_u64_make(0);
               } else {
                  const uint64_t rem_verts =
                     tri->maxVertex >= gr->firstVertex
                        ? (uint64_t)(tri->maxVertex - gr->firstVertex) + 1
                        : 1;
                  g->input_bytes = kosm_u64_make(kk_as_trim_vertices(
                     dev, vert_base, (rem_verts - 1) * g->stride + fmt->size,
                     g->stride));
                  g->indices = kosm_u64_make(idx_addr);
               }
            }
            if (transform_addr)
               g->transform = kosm_u64_make(transform_addr);
            if (g->data_bytes)
               g->data = kosm_u64_make(data_addr);
         } else {
            const VkAccelerationStructureGeometryAabbsDataKHR *aabbs =
               &vg->geometry.aabbs;
            const uint64_t box_base =
               aabbs->data.deviceAddress + gr->primitiveOffset;
            if (convert) {
               const uint64_t unpack_addr = prep_cursor;
               prep_cursor += align64(24ull * prims, 16);
               struct kk_as_unpack_job job = {
                  .is_aabb = true,
                  .dst_addr = unpack_addr,
                  .src_addr = box_base,
                  .stride = aabbs->stride,
                  .count = prims,
               };
               util_dynarray_append(&plan->unpacks, job);
               g->input = kosm_u64_make(unpack_addr);
            } else {
               g->input = kosm_u64_make(box_base);
            }
         }
      }
   }

   if (err != VK_SUCCESS) {
      for (uint32_t i = 0; i < built_plans; i++)
         kk_as_build_plan_fini(&plans[i]);
      if (plans != stack_plans)
         free(plans);
      vk_command_buffer_set_error(&cmd->vk, err);
      return;
   }

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   mtl_compute_encoder *enc = cs_get_compute(cmd);
   kk_as_begin_compute_barriers(cmd, enc, MTL_STAGE_DISPATCH);

   /* Phase 1: write 64-byte kosm_as_headers, prepare TLAS instances + SBT
    * offsets, and unpack converted geometries / position-fetch primitive_data. */
   for (uint32_t i = 0; i < count; i++) {
      struct kk_as_build_plan *plan = &plans[i];
      struct kk_as *dst = plan->dst;
      const uint64_t header_va = vk_acceleration_structure_get_va(&dst->vk);
      libkk_as_write_header(cmd, kk_grid_1d(1u), false, header_va, dst->token,
                            dst->resource, dst->host_bytes, plan->type,
                            KOSM_AS_HEADER_VERSION, plan->sbt_gpu);
      if (plan->type == KOSM_AS2_TOP && plan->as_count > 0) {
         libkk_as_instances(cmd, kk_grid_1d(plan->as_count), false,
                            plan->inst_scratch_addr, plan->inst_input_addr,
                            plan->inst_pointers ? 1u : 0u, plan->as_count, 0ull,
                            0ull, plan->sbt_gpu, plan->blas_addrs_gpu);
      } else if (plan->type == KOSM_AS2_BOTTOM) {
         util_dynarray_foreach(&plan->unpacks, struct kk_as_unpack_job, job) {
            if (job->is_aabb) {
               libkk_as_unpack_aabbs(cmd, kk_grid_1d(job->count), false,
                                     job->dst_addr, job->src_addr, job->stride,
                                     job->count);
            } else {
               libkk_as_unpack_triangles(
                  cmd, kk_grid_1d(job->count), false, job->dst_addr,
                  job->src_addr, job->idx_addr, job->idx_bytes, job->format,
                  job->stride, job->first_vertex, job->matrix_addr,
                  job->count);
            }
         }
      }
   }

   /* Order Phase 1 prep dispatches before Phase 2 AS builds (including the
    * host's TOP instance-resolution kernel in MTL_STAGE_DISPATCH). */
   enc = cs_get_compute(cmd);
   mtl_barrier_after_encoder_stages(
      enc, MTL_STAGE_DISPATCH,
      (MTL_STAGE_ACCELERATION_STRUCTURE | MTL_STAGE_DISPATCH) & enabled_stages,
      MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   /* Phase 2: record all S_BUILD_AS2 operations into the same compute encoder
    * so independent builds execute side-by-side. */
   for (uint32_t i = 0; i < count; i++) {
      struct kk_as_build_plan *plan = &plans[i];
      struct kk_as *dst = plan->dst;
      kosm_s_build_as2(enc, dst->host, plan->update ? plan->src->host : NULL,
                       plan->update, plan->type, plan->build_flags,
                       plan->as_count, plan->geoms, plan->inst_scratch_addr,
                       plan->metal_scratch_addr, plan->metal_scratch_bytes);
      struct kk_as_bo_ref *drop_sbt = NULL;
      struct kk_as_bo_ref *drop_addrs = NULL;
      simple_mtx_lock(&dst->lock);
      dst->built = true;
      dst->role = plan->type;
      dst->size_slot = 0;
      dst->build_flags = plan->build_flags;
      dst->update_scratch_bytes = plan->update_scratch_bytes;
      if (plan->type == KOSM_AS2_BOTTOM) {
         if (dst->sbt_bo) {
            drop_sbt = dst->sbt_bo;
            dst->sbt_bo = NULL;
            dst->sbt_cap = 0;
            dst->sbt_count = 0;
         }
         if (dst->blas_addrs_bo) {
            drop_addrs = dst->blas_addrs_bo;
            dst->blas_addrs_bo = NULL;
            dst->blas_addrs_cap = 0;
         }
         dst->geom_count = plan->as_count;
         if (plan->build_flags & KOSM_AS2_ALLOW_UPDATE)
            kk_as_set_converted_geoms(dst, plan->conv_bits, plan->conv_words);
         else
            kk_as_set_converted_geoms(dst, NULL, 0);
      } else {
         dst->geom_count = 0;
         dst->sbt_count = plan->as_count;
      }
      simple_mtx_unlock(&dst->lock);
      if (drop_sbt) {
         kk_as_sbt_remove(dev, dst->resource);
         mtl_release(drop_sbt);
      }
      if (drop_addrs)
         mtl_release(drop_addrs);
      kk_as_build_plan_fini(plan);
   }

   if (plans != stack_plans)
      free(plans);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_ACCELERATION_STRUCTURE);
}

/* ------------------------------------------------------------------------
 * Copy, compaction & properties queries
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kosm_device *bridge = dev->mtl_handle;

   if (!kk_has_rt_v2(bridge)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (pInfo->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR &&
       pInfo->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct kk_as *src = get_as(pInfo->src);
   struct kk_as *dst = get_as(pInfo->dst);
   if (!src || !dst || src == dst || !src->v2 || !dst->v2) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   kk_as_lock_pair(src, dst);
   const uint32_t role =
      src->role != KOSM_AS2_GENERIC ? src->role : dst->role;
   if (!src->host) {
      /* Nothing was ever built there. */
      kk_as_unlock_pair(src, dst);
      return;
   }
   if (dst->placed) {
      uint64_t bytes = src->host_bytes;
      if (pInfo->mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR) {
         const uint64_t compact = kk_as_known_compact_size_locked(dev, src);
         bytes = compact ? MIN2(compact, bytes) : bytes;
      }
      if (!kk_as_ensure_host_locked(dev, dst, role, bytes)) {
         kk_as_unlock_pair(src, dst);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
   }
   struct kk_as_bo_ref *src_sbt = NULL;
   struct kk_as_bo_ref *dst_sbt = NULL;
   uint32_t copy_elems = 0;
   struct kk_as_bo_ref *src_addrs = NULL;
   struct kk_as_bo_ref *dst_addrs = NULL;
   uint32_t addrs_copy_elems = 0;
   if (role != KOSM_AS2_BOTTOM && src->sbt_bo) {
      copy_elems = MAX2(src->sbt_cap, MAX2(src->sbt_count, 1u));
      if (!kk_as_ensure_sbt_bo_locked(dev, dst, copy_elems)) {
         kk_as_unlock_pair(src, dst);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      src_sbt = mtl_retain(src->sbt_bo);
      dst_sbt = mtl_retain(dst->sbt_bo);
      kosm_cmdbuf_retain(cmd->metal.cmd_buf, src_sbt);
      kosm_cmdbuf_retain(cmd->metal.cmd_buf, dst_sbt);
   }
   if (role != KOSM_AS2_BOTTOM && src->blas_addrs_bo && src->sbt_count > 0) {
      addrs_copy_elems = src->sbt_count;
      if (!kk_as_ensure_blas_addrs_bo_locked(dev, dst, addrs_copy_elems)) {
         kk_as_unlock_pair(src, dst);
         if (src_sbt)
            mtl_release(src_sbt);
         if (dst_sbt)
            mtl_release(dst_sbt);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      src_addrs = mtl_retain(src->blas_addrs_bo);
      dst_addrs = mtl_retain(dst->blas_addrs_bo);
      kosm_cmdbuf_retain(cmd->metal.cmd_buf, src_addrs);
      kosm_cmdbuf_retain(cmd->metal.cmd_buf, dst_addrs);
   }
   struct kk_as_bo_ref *drop_sbt = NULL;
   struct kk_as_bo_ref *drop_addrs = NULL;
   dst->built = src->built;
   dst->role = role;
   dst->size_slot = 0;
   if (role == KOSM_AS2_BOTTOM) {
      if (dst->sbt_bo) {
         drop_sbt = dst->sbt_bo;
         dst->sbt_bo = NULL;
         dst->sbt_cap = 0;
         dst->sbt_count = 0;
      }
      if (dst->blas_addrs_bo) {
         drop_addrs = dst->blas_addrs_bo;
         dst->blas_addrs_bo = NULL;
         dst->blas_addrs_cap = 0;
      }
   }
   dst->build_flags = src->build_flags;
   dst->update_scratch_bytes = src->update_scratch_bytes;
   dst->geom_count = src->geom_count;
   dst->sbt_count = src->sbt_count;
   kk_as_set_converted_geoms(dst, src->converted_geoms, src->converted_words);
   kk_as_unlock_pair(src, dst);

   if (drop_sbt) {
      kk_as_sbt_remove(dev, dst->resource);
      mtl_release(drop_sbt);
   }
   if (drop_addrs)
      mtl_release(drop_addrs);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   mtl_compute_encoder *enc = cs_get_compute(cmd);
   kk_as_begin_compute_barriers(
      cmd, enc,
      (MTL_STAGE_ACCELERATION_STRUCTURE | MTL_STAGE_DISPATCH | MTL_STAGE_BLIT) &
         enabled_stages);

   const uint64_t dst_va = vk_acceleration_structure_get_va(&dst->vk);
   libkk_as_write_header(cmd, kk_grid_1d(1u), false, dst_va, dst->token,
                         dst->resource, dst->host_bytes, role,
                         KOSM_AS_HEADER_VERSION, dst_sbt ? dst_sbt->bo->gpu : 0);

   enc = cs_get_compute(cmd);
   if (src_sbt && dst_sbt && copy_elems > 0) {
      mtl_copy_from_buffer_to_buffer(
         enc, src_sbt->bo->map, 0, dst_sbt->bo->map, 0,
         (size_t)copy_elems * sizeof(uint32_t));
   }
   if (src_addrs && dst_addrs && addrs_copy_elems > 0) {
      mtl_copy_from_buffer_to_buffer(
         enc, src_addrs->bo->map, 0, dst_addrs->bo->map, 0,
         (size_t)addrs_copy_elems * sizeof(uint64_t));
   }
   if (src_sbt)
      mtl_release(src_sbt);
   if (dst_sbt)
      mtl_release(dst_sbt);
   if (src_addrs)
      mtl_release(src_addrs);
   if (dst_addrs)
      mtl_release(dst_addrs);

   const uint32_t copy_mode =
      pInfo->mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
         ? KOSM_AS2_COMPACT
         : KOSM_AS2_CLONE;
   kosm_s_copy_as(enc, copy_mode, src->host, dst->host);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_ACCELERATION_STRUCTURE);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kosm_device *bridge = dev->mtl_handle;

   if (!kk_has_rt_v2(bridge) || !pInfo ||
       pInfo->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR ||
       pInfo->dst.deviceAddress == 0) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct kk_as *src = get_as(pInfo->src);
   if (!src || !src->v2) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   simple_mtx_lock(&src->lock);
   const bool built = src->built;
   const uint32_t role = src->role;
   const uint32_t build_flags = src->build_flags;
   const uint64_t update_sc = src->update_scratch_bytes;
   const uint32_t geom_count = src->geom_count;
   const uint32_t handles = (role == KOSM_AS2_TOP) ? src->sbt_count : 0u;
   const uint32_t sbt_copy_elems =
      (role == KOSM_AS2_TOP && src->sbt_bo)
         ? MAX2(src->sbt_cap, MAX2(src->sbt_count, 1u))
         : 0u;
   struct kk_as_bo_ref *src_sbt =
      (sbt_copy_elems > 0 && src->sbt_bo) ? mtl_retain(src->sbt_bo) : NULL;
   struct kk_as_bo_ref *src_addrs =
      (handles > 0 && src->blas_addrs_bo) ? mtl_retain(src->blas_addrs_bo)
                                          : NULL;
   uint32_t *conv_copy = NULL;
   uint32_t conv_words = 0;
   bool conv_oom = false;
   if (src->converted_geoms && src->converted_words) {
      conv_copy = malloc((size_t)src->converted_words * sizeof(uint32_t));
      if (!conv_copy) {
         conv_oom = true;
      } else {
         memcpy(conv_copy, src->converted_geoms,
                (size_t)src->converted_words * sizeof(uint32_t));
         conv_words = src->converted_words;
      }
   }
   simple_mtx_unlock(&src->lock);

   if (conv_oom) {
      if (src_sbt)
         mtl_release(src_sbt);
      if (src_addrs)
         mtl_release(src_addrs);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   if (!built || (role != KOSM_AS2_BOTTOM && role != KOSM_AS2_TOP)) {
      if (src_sbt)
         mtl_release(src_sbt);
      if (src_addrs)
         mtl_release(src_addrs);
      free(conv_copy);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st) {
      if (src_sbt)
         mtl_release(src_sbt);
      if (src_addrs)
         mtl_release(src_addrs);
      free(conv_copy);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   const uint64_t snap_size =
      MAX2(src->host_bytes, (uint64_t)sizeof(struct kosm_as_header));
   uint64_t snap_res = 0, snap_tok = 0;
   uint32_t status = 0;
   struct kosm_named *snap_host =
      kosm_create_as2(bridge, role, snap_size, &snap_res, &snap_tok, &status);
   if (!snap_host) {
      if (src_sbt)
         mtl_release(src_sbt);
      if (src_addrs)
         mtl_release(src_addrs);
      free(conv_copy);
      kk_as_dev_state_unref(st);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   struct kk_as_bo_ref *snap_sbt = NULL;
   if (src_sbt && sbt_copy_elems > 0) {
      kk_as_drain_dead_bos(st);
      snap_sbt = kk_as_bo_ref_new(
         st, (uint64_t)sbt_copy_elems * sizeof(uint32_t), 4);
      if (!snap_sbt) {
         mtl_release(snap_host);
         mtl_release(src_sbt);
         if (src_addrs)
            mtl_release(src_addrs);
         free(conv_copy);
         kk_as_dev_state_unref(st);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
   }

   struct kk_as_snapshot *snap = calloc(1, sizeof(*snap));
   if (!snap) {
      if (snap_sbt)
         mtl_release(snap_sbt);
      mtl_release(snap_host);
      if (src_sbt)
         mtl_release(src_sbt);
      if (src_addrs)
         mtl_release(src_addrs);
      free(conv_copy);
      kk_as_dev_state_unref(st);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   snap->refs = 1;
   snap->host = snap_host;
   snap->sbt_bo = snap_sbt;
   snap->sbt_copy_elems = sbt_copy_elems;
   snap->size = snap_size;
   snap->accounted_bytes = snap_size +
                           (uint64_t)sbt_copy_elems * sizeof(uint32_t) +
                           (uint64_t)conv_words * sizeof(uint32_t);
   snap->role = role;
   snap->build_flags = build_flags;
   snap->update_scratch_bytes = update_sc;
   snap->geom_count = geom_count;
   snap->instance_count = handles;
   snap->converted_geoms = conv_copy;
   snap->converted_words = conv_words;

   /* Reserve the pending entry before registering so allocation failure leaves
    * device state untouched (important under 32-bit / WoW64 pressure). */
   struct kk_as_serial_pending *pend_slot = util_dynarray_grow(
      &cmd->as_serial_pending, struct kk_as_serial_pending, 1);
   if (!pend_slot) {
      kk_as_snapshot_unref(snap);
      if (src_sbt)
         mtl_release(src_sbt);
      if (src_addrs)
         mtl_release(src_addrs);
      kk_as_dev_state_unref(st);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   const uint64_t dst_va = pInfo->dst.deviceAddress;
   VkResult reg_err = VK_ERROR_OUT_OF_HOST_MEMORY;
   if (!kk_as_snapshot_register(st, snap, dst_va, &reg_err)) {
      (void)util_dynarray_pop(&cmd->as_serial_pending,
                              struct kk_as_serial_pending);
      kk_as_snapshot_unref(snap);
      if (src_sbt)
         mtl_release(src_sbt);
      if (src_addrs)
         mtl_release(src_addrs);
      kk_as_dev_state_unref(st);
      vk_command_buffer_set_error(&cmd->vk, reg_err);
      return;
   }

   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t compat_uuid[VK_UUID_SIZE];
   kk_as_serial_uuids(dev, st, driver_uuid, compat_uuid);
   kk_as_dev_state_unref(st);

   pend_slot->dst_va = dst_va;
   pend_slot->snapshot_id = snap->id;

   if (src_sbt)
      kosm_cmdbuf_retain(cmd->metal.cmd_buf, src_sbt);
   if (snap->sbt_bo)
      kosm_cmdbuf_retain(cmd->metal.cmd_buf, snap->sbt_bo);
   if (src_addrs)
      kosm_cmdbuf_retain(cmd->metal.cmd_buf, src_addrs);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   enum mtl_stages as_all =
      (MTL_STAGE_ACCELERATION_STRUCTURE | MTL_STAGE_DISPATCH | MTL_STAGE_BLIT) &
      enabled_stages;
   mtl_compute_encoder *enc = cs_get_compute(cmd);
   kk_as_begin_compute_barriers(cmd, enc, as_all);

   if (src_sbt && snap->sbt_bo && sbt_copy_elems > 0) {
      mtl_copy_from_buffer_to_buffer(
         enc, src_sbt->bo->map, 0, snap->sbt_bo->bo->map, 0,
         (size_t)sbt_copy_elems * sizeof(uint32_t));
   }

   kosm_s_copy_as(enc, KOSM_AS2_CLONE, src->host, snap->host);

   uint64_t uuid0 = 0, uuid1 = 0, uuid2 = 0, uuid3 = 0;
   memcpy(&uuid0, driver_uuid + 0, 8);
   memcpy(&uuid1, driver_uuid + 8, 8);
   memcpy(&uuid2, compat_uuid + 0, 8);
   memcpy(&uuid3, compat_uuid + 8, 8);

   const uint64_t serialized_size = kk_as_serialized_size_for(handles);
   const uint64_t checksum =
      kk_as_serial_checksum(snap->id, snap_size, role, handles);
   const uint64_t blas_addrs_gpu = src_addrs ? src_addrs->bo->gpu : 0ull;

   libkk_as_serialize(cmd, kk_grid_1d(MAX2(handles, 1u)), false, dst_va,
                      blas_addrs_gpu, uuid0, uuid1, uuid2, uuid3,
                      serialized_size, snap_size, snap->id, checksum, role,
                      handles, KK_AS_SERIAL_MAGIC, KK_AS_SERIAL_VERSION);

   enc = cs_get_compute(cmd);
   mtl_barrier_after_encoder_stages(enc, as_all, as_all,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_ACCELERATION_STRUCTURE);

   if (src_sbt)
      mtl_release(src_sbt);
   if (src_addrs)
      mtl_release(src_addrs);
   kk_as_snapshot_unref(snap);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyMemoryToAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kosm_device *bridge = dev->mtl_handle;

   if (!kk_has_rt_v2(bridge) || !pInfo ||
       pInfo->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR ||
       pInfo->src.deviceAddress == 0) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct kk_as *dst = get_as(pInfo->dst);
   if (!dst || !dst->v2) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, false);
   if (!st) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const uint64_t src_va = pInfo->src.deviceAddress;
   uint64_t snapshot_id = 0;
   struct kk_as_serial_payload cpu_payload = {0};
   bool have_cpu_payload = false;

   /* Tier 1: same-command-buffer pending Serialize/Copy -> Barrier -> Deserialize. */
   const uint32_t pend_count = util_dynarray_num_elements(
      &cmd->as_serial_pending, struct kk_as_serial_pending);
   if (pend_count > 0) {
      const struct kk_as_serial_pending *pends =
         util_dynarray_begin(&cmd->as_serial_pending);
      for (uint32_t i = pend_count; i > 0; i--) {
         if (pends[i - 1].dst_va == src_va) {
            snapshot_id = pends[i - 1].snapshot_id;
            break;
         }
      }
   }

   /* Tier 2 & 3: CPU-mapped guest region vs device-wide VA map; pick the newer
    * monotonic snapshot_id when both match so pipelined overwrites win over
    * older executed bytes while host-copied buffers resolve from CPU bytes. */
   if (!snapshot_id) {
      const bool cpu_ok =
         kk_as_read_serial_payload_from_regions(dev, st, src_va, &cpu_payload);
      const uint64_t va_id = kk_as_va_map_lookup(st, src_va);
      if (cpu_ok && cpu_payload.snapshot_id >= va_id) {
         snapshot_id = cpu_payload.snapshot_id;
         have_cpu_payload = true;
      } else if (va_id) {
         snapshot_id = va_id;
      }
   }

   struct kk_as_snapshot *snap = kk_as_snapshot_find(st, snapshot_id);
   kk_as_dev_state_unref(st);
   if (!snap) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (have_cpu_payload &&
       (snap->role != cpu_payload.role ||
        snap->size != cpu_payload.deserialized_size ||
        snap->instance_count != cpu_payload.instance_count)) {
      kk_as_snapshot_unref(snap);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* Pre-allocate converted_geoms copy outside dst->lock so OOM never leaves
    * dst with partial metadata. */
   uint32_t *new_conv = NULL;
   if (snap->converted_geoms && snap->converted_words) {
      new_conv = malloc((size_t)snap->converted_words * sizeof(uint32_t));
      if (!new_conv) {
         kk_as_snapshot_unref(snap);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      memcpy(new_conv, snap->converted_geoms,
             (size_t)snap->converted_words * sizeof(uint32_t));
   }

   struct kk_as_bo_ref *dst_sbt = NULL;
   struct kk_as_bo_ref *dst_addrs = NULL;
   struct kk_as_bo_ref *drop_sbt = NULL;
   struct kk_as_bo_ref *drop_addrs = NULL;
   VkResult err = VK_SUCCESS;

   simple_mtx_lock(&dst->lock);
   if (dst->placed) {
      if (!kk_as_ensure_host_locked(dev, dst, snap->role, snap->size))
         err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   } else if (dst->vk.size < snap->size ||
              (dst->role != KOSM_AS2_GENERIC && dst->role != snap->role)) {
      err = VK_ERROR_FEATURE_NOT_PRESENT;
   }
   if (err == VK_SUCCESS) {
      if (snap->role == KOSM_AS2_TOP) {
         const uint32_t need_sbt =
            MAX2(snap->sbt_copy_elems, MAX2(snap->instance_count, 1u));
         if (!kk_as_ensure_sbt_bo_locked(dev, dst, need_sbt) ||
             !kk_as_ensure_blas_addrs_bo_locked(dev, dst,
                                                MAX2(snap->instance_count, 1u))) {
            err = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         } else {
            dst_sbt = mtl_retain(dst->sbt_bo);
            dst_addrs = mtl_retain(dst->blas_addrs_bo);
            kosm_cmdbuf_retain(cmd->metal.cmd_buf, dst_sbt);
            kosm_cmdbuf_retain(cmd->metal.cmd_buf, dst_addrs);
         }
      } else {
         if (dst->sbt_bo) {
            drop_sbt = dst->sbt_bo;
            dst->sbt_bo = NULL;
            dst->sbt_cap = 0;
            dst->sbt_count = 0;
         }
         if (dst->blas_addrs_bo) {
            drop_addrs = dst->blas_addrs_bo;
            dst->blas_addrs_bo = NULL;
            dst->blas_addrs_cap = 0;
         }
      }
      if (err == VK_SUCCESS) {
         dst->built = true;
         dst->role = snap->role;
         dst->size_slot = 0;
         dst->build_flags = snap->build_flags;
         dst->update_scratch_bytes = snap->update_scratch_bytes;
         dst->geom_count = snap->geom_count;
         dst->sbt_count = snap->instance_count;
         free(dst->converted_geoms);
         dst->converted_geoms = new_conv;
         dst->converted_words = new_conv ? snap->converted_words : 0;
         new_conv = NULL;
      }
   }
   simple_mtx_unlock(&dst->lock);
   free(new_conv);

   if (drop_sbt) {
      kk_as_sbt_remove(dev, dst->resource);
      mtl_release(drop_sbt);
   }
   if (drop_addrs)
      mtl_release(drop_addrs);

   if (err != VK_SUCCESS) {
      if (dst_sbt)
         mtl_release(dst_sbt);
      if (dst_addrs)
         mtl_release(dst_addrs);
      kk_as_snapshot_unref(snap);
      vk_command_buffer_set_error(&cmd->vk, err);
      return;
   }

   if (snap->sbt_bo)
      kosm_cmdbuf_retain(cmd->metal.cmd_buf, snap->sbt_bo);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   enum mtl_stages as_all =
      (MTL_STAGE_ACCELERATION_STRUCTURE | MTL_STAGE_DISPATCH | MTL_STAGE_BLIT) &
      enabled_stages;
   mtl_compute_encoder *enc = cs_get_compute(cmd);
   kk_as_begin_compute_barriers(cmd, enc, as_all);

   const uint64_t dst_va = vk_acceleration_structure_get_va(&dst->vk);
   libkk_as_write_header(cmd, kk_grid_1d(1u), false, dst_va, dst->token,
                         dst->resource, dst->host_bytes, snap->role,
                         KOSM_AS_HEADER_VERSION, dst_sbt ? dst_sbt->bo->gpu : 0);

   if (snap->role == KOSM_AS2_TOP && dst_addrs && snap->instance_count > 0) {
      /* Copy BLAS addresses from serialized header (+56) so host-patched
       * bottom-level handles round-trip on subsequent re-serialization. */
      libkk_as_copy_u64(cmd, kk_grid_1d(snap->instance_count), false,
                        dst_addrs->bo->gpu,
                        src_va + sizeof(struct kk_as_serial_header),
                        snap->instance_count);
   }

   enc = cs_get_compute(cmd);
   if (snap->sbt_bo && dst_sbt && snap->sbt_copy_elems > 0) {
      mtl_copy_from_buffer_to_buffer(
         enc, snap->sbt_bo->bo->map, 0, dst_sbt->bo->map, 0,
         (size_t)snap->sbt_copy_elems * sizeof(uint32_t));
   }

   kosm_s_copy_as(enc, KOSM_AS2_CLONE, snap->host, dst->host);

   mtl_barrier_after_encoder_stages(enc, as_all, as_all,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_ACCELERATION_STRUCTURE);

   if (dst_sbt)
      mtl_release(dst_sbt);
   if (dst_addrs)
      mtl_release(dst_addrs);
   kk_as_snapshot_unref(snap);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceAccelerationStructureCompatibilityKHR(
   VkDevice device, const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   if (!pCompatibility)
      return;
   *pCompatibility = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;

   if (!dev || !kk_has_rt_v2(dev->mtl_handle) || !pVersionInfo ||
       !pVersionInfo->pVersionData)
      return;

   struct kk_as_dev_state *st = kk_as_get_dev_state(dev, true);
   if (!st)
      return;

   uint8_t exp_driver[VK_UUID_SIZE];
   uint8_t exp_compat[VK_UUID_SIZE];
   kk_as_serial_uuids(dev, st, exp_driver, exp_compat);
   kk_as_dev_state_unref(st);

   const uint8_t *ver = pVersionInfo->pVersionData;
   if (memcmp(ver, exp_driver, VK_UUID_SIZE) == 0 &&
       memcmp(ver + VK_UUID_SIZE, exp_compat, VK_UUID_SIZE) == 0) {
      *pCompatibility = VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdWriteAccelerationStructuresPropertiesKHR(
   VkCommandBuffer commandBuffer, uint32_t accelerationStructureCount,
   const VkAccelerationStructureKHR *pAccelerationStructures,
   VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kosm_device *bridge = dev->mtl_handle;

   if (!accelerationStructureCount)
      return;

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   mtl_compute_encoder *enc = cs_get_compute(cmd);
   kk_as_begin_compute_barriers(
      cmd, enc,
      (MTL_STAGE_ACCELERATION_STRUCTURE | MTL_STAGE_BLIT | MTL_STAGE_DISPATCH) &
         enabled_stages);

   const uint64_t reports_base = pool->bo->gpu + pool->query_start;
   const uint64_t avail_base = pool->bo->gpu;

   if (queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR) {
      if (!kk_has_rt_v2(bridge)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      for (uint32_t i = 0; i < accelerationStructureCount; i++) {
         struct kk_as *as = get_as(pAccelerationStructures[i]);
         if (!as || !as->v2) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         const uint64_t report_addr =
            reports_base + (uint64_t)(firstQuery + i) * pool->query_stride;
         /* Never built: the kernel below writes the least size. */
         if (!as->host)
            continue;
         kosm_s_write_as_size(enc, as->host, report_addr);

         simple_mtx_lock(&as->lock);
         const uint64_t slot_addr = kk_as_new_size_slot_locked(dev, as);
         simple_mtx_unlock(&as->lock);
         if (slot_addr)
            kosm_s_write_as_size(enc, as->host, slot_addr);
      }

      /* Order S_WRITE_AS_SIZE (AS + BLIT copy) before the finalize dispatch
       * that enforces the 64-byte header floor and marks queries available. */
      mtl_barrier_after_encoder_stages(
         enc, (MTL_STAGE_ACCELERATION_STRUCTURE | MTL_STAGE_BLIT) & enabled_stages,
         MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      libkk_as_finish_query(cmd, kk_grid_1d(accelerationStructureCount), false,
                            reports_base, avail_base, firstQuery,
                            accelerationStructureCount,
                            sizeof(struct kosm_as_header), 0u);
   } else if (queryType ==
                 VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR ||
              queryType ==
                 VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR ||
              queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR) {
      if (!kk_has_rt_v2(bridge)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      if (accelerationStructureCount > UINT32_MAX / sizeof(uint64_t) ||
          (size_t)accelerationStructureCount > SIZE_MAX / sizeof(uint64_t)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }

      uint64_t stack_sizes[16];
      uint64_t *sizes = stack_sizes;
      if (accelerationStructureCount > ARRAY_SIZE(stack_sizes)) {
         sizes = malloc((size_t)accelerationStructureCount * sizeof(uint64_t));
         if (!sizes) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
      }

      for (uint32_t i = 0; i < accelerationStructureCount; i++) {
         struct kk_as *as = get_as(pAccelerationStructures[i]);
         if (!as || !as->v2) {
            if (sizes != stack_sizes)
               free(sizes);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         simple_mtx_lock(&as->lock);
         const uint32_t handles =
            (as->role == KOSM_AS2_TOP) ? as->sbt_count : 0u;
         simple_mtx_unlock(&as->lock);
         if (queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR)
            sizes[i] = as->host_bytes;
         else if (queryType ==
                  VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR)
            sizes[i] = kk_as_serialized_size_for(handles);
         else
            sizes[i] = handles;
      }

      struct kk_ptr sizes_ptr = kk_pool_upload(
         cmd, sizes, (uint32_t)((size_t)accelerationStructureCount * sizeof(uint64_t)), 8u);
      if (sizes != stack_sizes)
         free(sizes);
      if (unlikely(!sizes_ptr.gpu))
         return;

      libkk_as_write_query_sizes(cmd, kk_grid_1d(accelerationStructureCount),
                                 false, reports_base, avail_base, sizes_ptr.gpu,
                                 firstQuery, accelerationStructureCount);
   } else {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   enc = cs_get_compute(cmd);
   mtl_barrier_after_encoder_stages(
      enc, MTL_STAGE_DISPATCH,
      (MTL_STAGE_DISPATCH | MTL_STAGE_BLIT) & enabled_stages,
      MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH, enabled_stages,
                            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_ACCELERATION_STRUCTURE);
}
