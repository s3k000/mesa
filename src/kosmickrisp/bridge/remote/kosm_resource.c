/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: memory (heaps in arena regions, buffers as region +
 * offset), textures, views, samplers and residency (PROTOCOL.md 6).
 */
#include "kosm_guest.h"
#include "kosm_sparse.h"
#include "kosm_tiles_guest.h"

#include <errno.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/ioctl.h>

#include "drm-uapi/drm.h"
#endif

#include "kk_image_layout.h"
#include "util/format/u_format.h"
#include "util/u_math.h"

#if defined(_WIN32) && !defined(_WIN64)
#define KOSM_ARENA_BYTES (4ull * 1024 * 1024)
#else
#define KOSM_ARENA_BYTES (64ull * 1024 * 1024)
#endif
#define KOSM_ARENA_BASE (1ull << 32) /* vma offsets: 0 means none */

/* --- heaps --------------------------------------------------------------- */

static void
heap_destroy(struct kosm_object *object)
{
   struct kosm_heap *heap = (struct kosm_heap *)object;
   struct kosm_device *dev = heap->dev;
   if (!heap->region) {
      if (heap->priv_buf.id)
         kosm_hobj_release(dev, &heap->priv_buf);
      if (heap->range_slabs) {
         for (uint32_t i = 0; i < heap->range_slab_count; i++) {
            struct kosm_pchunk *slab = heap->range_slabs[i].chunk;
            if (slab) {
               kosm_hobj_release(dev, &slab->buf);
               free(slab);
            }
         }
         free(heap->range_slabs);
      }
      if (heap->range.id)
         kosm_hobj_release(dev, &heap->range);
      if (heap->apart.id)
         kosm_hobj_release(dev, &heap->apart);
      __atomic_sub_fetch(&dev->private_bytes, heap->size, __ATOMIC_RELAXED);
      return;
   }
   /* a surface or a region of its own goes back to the kernel: not before
    * the helper read the records that name it (PROTOCOL.md 3) */
   if (heap->is_surface || heap->is_bo_memory || !heap->arena)
      kosm_ring_read_wait(dev, __atomic_load_n(&heap->named_pos,
                                               __ATOMIC_ACQUIRE));
   pthread_mutex_lock(&dev->mem_lock);
   if (heap->is_surface || heap->is_bo_memory) {
      util_dynarray_delete_unordered(&dev->surface_heaps, struct kosm_heap *,
                                     heap);
      /* Keep mem_lock across GEM handle close so a concurrent PRIME import
       * cannot race on the non-refcounted DRM handle. */
      kosm_wsi_surface_free(&dev->k, &heap->surface);
      pthread_mutex_unlock(&dev->mem_lock);
      return;
   }
   struct kosm_arena *empty_arena = NULL;
   if (heap->arena) {
      struct kosm_arena *a = heap->arena;
      uint64_t pos = __atomic_load_n(&heap->named_pos, __ATOMIC_ACQUIRE);
      if (pos > a->named_pos)
         a->named_pos = pos;
      util_vma_heap_free(&a->vma, KOSM_ARENA_BASE + heap->offset, heap->size);
      a->used -= heap->size;
      if (a->used == 0 &&
          util_dynarray_num_elements(&dev->arenas, struct kosm_arena *) > 1) {
         util_dynarray_delete_unordered(&dev->arenas, struct kosm_arena *, a);
         if (a->region.id < dev->k.regions_count)
            dev->regions[a->region.id] = NULL;
         empty_arena = a;
      }
   } else {
      kosm_region_free(dev, heap->region);
   }
   pthread_mutex_unlock(&dev->mem_lock);
   if (empty_arena) {
      kosm_ring_read_wait(dev, empty_arena->named_pos);
      kosm_kernel_region_free(&dev->k, empty_arena->region.id,
                              empty_arena->region.serial,
                              empty_arena->region.cpu,
                              empty_arena->region.size);
      kosm_log("arena returned id=%u serial=%u bytes=%llu\n",
               empty_arena->region.id, empty_arena->region.serial,
               (unsigned long long)empty_arena->region.size);
      util_vma_heap_finish(&empty_arena->vma);
      free(empty_arena);
   }
   __atomic_sub_fetch(&dev->paged_bytes, heap->size, __ATOMIC_RELAXED);
}

static struct kosm_arena *
arena_new(struct kosm_device *dev, uint64_t first_bytes)
{
   struct kosm_arena *a = calloc(1, sizeof(*a));
   if (!a)
      return NULL;
   uint64_t bytes = KOSM_ARENA_BYTES;
#ifdef __linux__
   if (dev->compact_arenas) {
      unsigned count = util_dynarray_num_elements(&dev->arenas, struct kosm_arena *);
      if (count < 2)
         bytes /= 2;
      /* Keep a full 32 MiB available after the small device table. The
       * triggering heap is already page aligned. Cap the extra backing. */
      if (!count && first_bytes <= 64 * 1024)
         bytes += first_bytes;
   }
#else
   (void)first_bytes;
#endif
   struct kosm_region *r = kosm_region_new(dev, bytes, 0);
   if (!r) {
      free(a);
      return NULL;
   }
   a->region = *r;
   if (r->id < dev->k.regions_count)
      dev->regions[r->id] = &a->region;
   free(r);
   util_vma_heap_init(&a->vma, KOSM_ARENA_BASE, a->region.size);
   util_dynarray_append(&dev->arenas, a);
   kosm_log("arena allocated id=%u serial=%u bytes=%llu\n",
            a->region.id, a->region.serial, (unsigned long long)a->region.size);
   return a;
}

static struct kosm_heap *
heap_new(struct kosm_device *dev, uint64_t size)
{
   struct kosm_heap *heap =
      kosm_object_new(sizeof(*heap), KOSM_T_HEAP, heap_destroy);
   if (heap) {
      heap->dev = dev;
      heap->size = align64(MAX2(size, 1), KOSM_HOST_PAGE);
   }
   return heap;
}

static mtl_heap *
heap_alone(struct kosm_device *dev, uint64_t size)
{
   struct kosm_heap *heap = heap_new(dev, size);
   if (!heap)
      return NULL;
   pthread_mutex_lock(&dev->mem_lock);
   heap->region = kosm_region_new(dev, heap->size, 0);
   pthread_mutex_unlock(&dev->mem_lock);
   if (!heap->region) {
      free(heap);
      return NULL;
   }
   __atomic_add_fetch(&dev->paged_bytes, heap->size, __ATOMIC_RELAXED);
   return heap;
}

mtl_heap *
mtl_new_heap(mtl_device *device, uint64_t size,
             enum mtl_resource_options resource_options)
{
   struct kosm_device *dev = device;
#if defined(_WIN32) && !defined(_WIN64)
   if (size >= KOSM_ARENA_BYTES / 2)
      return heap_alone(dev, size);
#else
   if (size > KOSM_ARENA_BYTES / 2)
      return heap_alone(dev, size);
#endif
   struct kosm_heap *heap = heap_new(dev, size);
   if (!heap)
      return NULL;
   pthread_mutex_lock(&dev->mem_lock);
   uint64_t at = 0;
   struct kosm_arena *arena = NULL;
   util_dynarray_foreach(&dev->arenas, struct kosm_arena *, a) {
      at = util_vma_heap_alloc(&(*a)->vma, heap->size, KOSM_HOST_PAGE);
      if (at) {
         arena = *a;
         break;
      }
   }
   if (!arena) {
      arena = arena_new(dev, heap->size);
      if (arena)
         at = util_vma_heap_alloc(&arena->vma, heap->size, KOSM_HOST_PAGE);
   }
   if (!arena || !at) {
      pthread_mutex_unlock(&dev->mem_lock);
      free(heap);
      return NULL;
   }
   arena->used += heap->size;
   heap->arena = arena;
   heap->region = &arena->region;
   heap->offset = at - KOSM_ARENA_BASE;
#if !(defined(_WIN32) && !defined(_WIN64))
   /* A spare can stay pinned after a burst. Compact clients grow on
    * demand and may wait for the new region's GPU address (W1). */
#ifdef __linux__
   if (!dev->compact_arenas)
#endif
   {
      bool spare = true;
      util_dynarray_foreach(&dev->arenas, struct kosm_arena *, a)
         spare &= (*a)->used * 4 > (*a)->region.size * 3;
      if (spare)
         arena_new(dev, 0);
   }
#endif
   pthread_mutex_unlock(&dev->mem_lock);
   __atomic_add_fetch(&dev->paged_bytes, heap->size, __ATOMIC_RELAXED);
   return heap;
}

/* A region of its own: a buffer in it lies at the region's start, and a
 * pass's visibility results are counted from there (PROTOCOL.md, 1.3). */
mtl_heap *
mtl_new_heap_alone(mtl_device *device, uint64_t size)
{
   return heap_alone(device, size);
}

mtl_heap *
mtl_new_heap_pageless(mtl_device *device, uint64_t size)
{
   struct kosm_device *dev = device;
   struct kosm_heap *heap = heap_new(dev, size);
   if (heap)
      __atomic_add_fetch(&dev->private_bytes, heap->size, __ATOMIC_RELAXED);
   return heap;
}

/* A surface (swapchain image) or an imported surface: a region of kind
 * SURFACE that kosm_wsi.c makes, or one of kind GUEST over an imported
 * buffer's pages. */
static struct kosm_heap *
surface_heap_locked(struct kosm_device *dev,
                    const struct kosm_wsi_surface *surface)
{
   struct kosm_heap *heap = heap_new(dev, surface->size);
   if (!heap)
      return NULL;
   heap->is_surface = !surface->memory;
   heap->is_bo_memory = surface->memory;
   heap->surface = *surface;
   heap->surface_region = (struct kosm_region){
      .id = surface->region,
      .serial = surface->serial,
      .size = surface->size,
      .cpu = surface->cpu,
   };
   heap->region = &heap->surface_region;
   heap->size = surface->size;
   util_dynarray_append(&dev->surface_heaps, heap);
   return heap;
}

static struct kosm_heap *
surface_heap(struct kosm_device *dev, const struct kosm_wsi_surface *surface)
{
   pthread_mutex_lock(&dev->mem_lock);
   struct kosm_heap *heap = surface_heap_locked(dev, surface);
   pthread_mutex_unlock(&dev->mem_lock);
   return heap;
}

static void *
kosm_try_retain(void *object)
{
   struct kosm_object *o = object;
   int refs = __atomic_load_n(&o->refs, __ATOMIC_RELAXED);
   while (refs > 0) {
      if (__atomic_compare_exchange_n(&o->refs, &refs, refs + 1, false,
                                      __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
         return o;
   }
   return NULL;
}

mtl_heap *
mtl_new_heap_surface(mtl_device *device, uint32_t width, uint32_t height,
                     uint32_t *pitch_B)
{
   struct kosm_device *dev = device;
   struct kosm_wsi_surface surface;
   int ret = kosm_wsi_surface_new(&dev->k, width, height, &surface);
   if (ret) {
      if (ret == -ENODEV)
         kosm_unsupported("surfaces without the DRM node (loopback)");
      return NULL;
   }
   struct kosm_heap *heap = surface_heap(dev, &surface);
   if (!heap) {
      kosm_wsi_surface_free(&dev->k, &surface);
      return NULL;
   }
   *pitch_B = surface.pitch;
   return heap;
}

#ifndef _WIN32
static struct kosm_heap *
heap_from_dma_buf(struct kosm_device *dev, int fd, bool memory)
{
   if (dev->k.fd < 0) {
      kosm_unsupported("dma-buf import without the DRM node (loopback)");
      return NULL;
   }
   /* Serialize PRIME handle acquisition, surface_heaps lookup/registration and
    * final GEM handle close under mem_lock (DRM GEM handles are not refcounted).
    * If a matching heap is mid-destruction (refs == 0), wait and retry until
    * heap_destroy finishes removing it and closing the old handle. */
   for (;;) {
      pthread_mutex_lock(&dev->mem_lock);
      struct drm_prime_handle prime = {.fd = fd};
      int prime_ret;
      do {
         prime_ret = ioctl(dev->k.fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime);
      } while (prime_ret == -1 && (errno == EINTR || errno == EAGAIN));
      if (prime_ret != 0) {
         pthread_mutex_unlock(&dev->mem_lock);
         return NULL;
      }

      struct kosm_heap *own = NULL;
      bool dying = false;
      util_dynarray_foreach(&dev->surface_heaps, struct kosm_heap *, h) {
         if ((*h)->surface.handle == prime.handle) {
            own = kosm_try_retain(*h);
            if (!own)
               dying = true;
            break;
         }
      }
      if (dying) {
         pthread_mutex_unlock(&dev->mem_lock);
         struct timespec ts = {0, 10000};
         nanosleep(&ts, NULL);
         continue;
      }
      if (own) {
         pthread_mutex_unlock(&dev->mem_lock);
         if (own->is_bo_memory != memory) {
            kosm_unsupported("a dma-buf as a surface and as memory at once");
            mtl_release(own);
            return NULL;
         }
         return own;
      }
      struct kosm_wsi_surface s;
      bool is_surface = false;
      int ret = memory ? kosm_wsi_memory_import_handle(&dev->k, prime.handle, &s)
                       : kosm_wsi_surface_import_handle(&dev->k, prime.handle,
                                                        &s, &is_surface);
      if (ret) {
         pthread_mutex_unlock(&dev->mem_lock);
         if (ret == -ENOTSUP)
            kosm_unsupported("an imported dma-buf that is no surface");
         return NULL;
      }
      struct kosm_heap *heap = surface_heap_locked(dev, &s);
      if (!heap) {
         kosm_wsi_surface_free(&dev->k, &s);
         pthread_mutex_unlock(&dev->mem_lock);
         return NULL;
      }
      pthread_mutex_unlock(&dev->mem_lock);
      return heap;
   }
}
#endif

mtl_heap *
mtl_new_heap_from_dma_buf(mtl_device *device, int fd, bool *surface,
                          uint32_t *width, uint32_t *height)
{
   *surface = false;
#ifdef _WIN32
   (void)device;
   (void)fd;
   (void)width;
   (void)height;
   return NULL;
#else
   struct kosm_heap *heap = heap_from_dma_buf(device, fd, false);
   if (heap) {
      *surface = true;
      *width = heap->surface.width;
      *height = heap->surface.height;
   }
   return heap;
#endif
}

mtl_heap *
mtl_new_heap_from_dma_buf_memory(mtl_device *device, int fd)
{
#ifdef _WIN32
   (void)device;
   (void)fd;
   return NULL;
#else
   return heap_from_dma_buf(device, fd, true);
#endif
}

#ifdef _WIN32
mtl_heap *
mtl_new_heap_from_surface_token(mtl_device *device, uint64_t token,
                                uint32_t *width, uint32_t *height,
                                uint32_t *pitch_B)
{
   struct kosm_device *dev = device;
   struct kosm_wsi_surface s;
   int ret = kosm_wsi_surface_import_token(&dev->k, token, &s);
   if (ret)
      return NULL;
   struct kosm_heap *heap = surface_heap(dev, &s);
   if (!heap) {
      kosm_wsi_surface_free(&dev->k, &s);
      return NULL;
   }
   if (width)
      *width = s.width;
   if (height)
      *height = s.height;
   if (pitch_B)
      *pitch_B = s.pitch;
   return heap;
}
#endif

uint64_t
mtl_heap_get_size(mtl_heap *heap)
{
   return ((struct kosm_heap *)heap)->size;
}

int
mtl_heap_export_dma_buf(mtl_heap *heap_handle)
{
   struct kosm_heap *heap = heap_handle;
   if (heap->is_surface || heap->is_bo_memory) {
      int fd = kosm_wsi_surface_export(&heap->dev->k, &heap->surface);
      return fd < 0 ? -1 : fd;
   }
   kosm_unsupported("dma-buf export of a region that is no surface");
   return -1;
}

void
mtl_heap_set_label(mtl_heap *heap, const char *label)
{
}

void
mtl_resource_set_label(mtl_resource *resource, const char *label)
{
}

/* --- buffers ------------------------------------------------------------- */

/* Buffers bound to private memory. A heap of private memory is a size
 * alone; the textures in it are the helper's. A buffer bound to it needs
 * bytes and a GPU address, which the helper gives without guest pages
 * (CREATE_BUFFER), in one of three ways (dev->private_mode):
 *
 * KOSM_PRIVATE_HEAP, the default before 1.6: one private buffer as large as
 * the whole heap, made at the heap's first buffer. It costs the Mac the
 * heap's size once any byte of it is written (Metal backs a private buffer
 * whole), next to the heap's textures, which lie elsewhere: a game that
 * makes its pools of this memory, for textures and buffers alike, then
 * weighs twice.
 *
 * KOSM_PRIVATE_PAGES, the default from 1.6: the heap is a range of the
 * helper's addresses with nothing behind it (a heap of kind
 * KOSM_HEAP_RANGE), and each bound buffer a helper buffer over the pages it
 * covers. A buffer costs its own pages, and all that Vulkan promises of a
 * memory holds as with one buffer a heap: the bytes are the memory's.
 *
 * KOSM_PRIVATE_OWN (KOSM_PRIVATE_BUFFERS=own): each bound buffer gets bytes
 * of its own size apart from the memory, one up to KOSM_PCHUNK_SMALL a
 * range of a chunk of KOSM_PCHUNK_BYTES that such buffers share, a larger
 * one a helper buffer to itself. As light as pages and on a 1.4 helper,
 * but it breaks aliasing: two buffers bound over the same range of such
 * memory do not share their bytes, which Vulkan promises
 * (dEQP-VK.memory.binding.aliasing.suballocated.buffer_* and its
 * maintenance6 twins fail with it). */
#define KOSM_PCHUNK_BYTES (4ull * 1024 * 1024)
#define KOSM_PCHUNK_SMALL (KOSM_PCHUNK_BYTES / 4)
#define KOSM_PCHUNK_BASE  (1ull << 32) /* vma offsets: 0 means none */
#define KOSM_PBUF_ALIGN   256u
#define KOSM_RANGE_SLAB   (2ull * 1024 * 1024)

/* Wait for the new VA. A regular buffer (kind 0) can be private or placed in
 * a heap or range. A sparse buffer names its placement heap and starts
 * unmapped, and so does a tiled one, which names none. */
static bool
private_buffer_new(struct kosm_device *dev, uint32_t heap_id, uint64_t offset,
                   uint64_t size, uint32_t kind, struct kosm_hobj *out,
                   uint64_t *gpu_out)
{
   uint32_t id = kosm_new_id(dev, true);
   if (!id)
      return false;
   uint32_t serial = kosm_next_serial(dev);
   struct kosm_create_buffer r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER,
                      KOSM_WORDS(struct kosm_create_buffer), kind),
      .id = id,
      .serial = serial,
      .heap_id = heap_id,
      .offset = kosm_u64_make(offset),
      .size = kosm_u64_make(size),
      .options = heap_id && !kind ? 0 : 0x20u,
   };
   kosm_ring_write(dev, &r, sizeof(r), true);
   uint64_t gpu = kosm_value_wait(dev, id, serial);
   if (!gpu) {
      struct kosm_hobj tmp = {.id = id};
      kosm_hobj_release(dev, &tmp);
      return false;
   }
   out->id = id;
   *gpu_out = gpu;
   return true;
}

static struct kosm_pchunk *
pchunk_new(struct kosm_device *dev, uint64_t size, bool shared)
{
   struct kosm_pchunk *c = calloc(1, sizeof(*c));
   if (!c)
      return NULL;
   if (!private_buffer_new(dev, 0, 0, size, 0, &c->buf, &c->gpu)) {
      free(c);
      return NULL;
   }
   c->size = size;
   c->shared = shared;
   if (shared)
      util_vma_heap_init(&c->vma, KOSM_PCHUNK_BASE, size);
   return c;
}

/* The helper's heap for this memory, priv_lock held: a range of addresses with
 * bytes only where a buffer is, or a Metal heap whose tiles can be mapped too
 * (kosm_tiles.h). The record is published with the next one that waits. */
static uint32_t
new_heap(struct kosm_heap *heap, bool tiles)
{
   struct kosm_device *dev = heap->dev;
   const uint32_t id = kosm_new_id(dev, false);
   if (!id)
      return 0;
   const struct kosm_create_heap r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(struct kosm_create_heap), 0),
      .id = id,
      .size = kosm_u64_make(tiles ? kosm_heap_tile_bytes(heap) : align64(heap->size, KOSM_HOST_PAGE)),
      .storage_mode = tiles ? 2 : 0,
      .kind = tiles ? KOSM_HEAP_TILES : KOSM_HEAP_RANGE,
   };
   kosm_ring_write(dev, &r, sizeof(r), false);
   return id;
}

bool
kosm_heap_range(struct kosm_heap *heap, bool tiles)
{
   heap->range.id = new_heap(heap, tiles);
   heap->tiles = tiles && heap->range.id;
   return heap->range.id != 0;
}

bool
kosm_heap_tiles_apart(struct kosm_heap *heap)
{
   heap->apart.id = new_heap(heap, true);
   return heap->apart.id != 0;
}

/* The helper takes no heap of more than max_buffer_length, so the last tile of
 * memory that is nearly as large can be missing. */
uint64_t
kosm_heap_tile_bytes(const struct kosm_heap *heap)
{
   const uint64_t most = heap->dev->caps->max_buffer_length & ~(uint64_t)(KOSM_TILE_BYTES - 1);
   return MIN2(align64(heap->size, KOSM_TILE_BYTES), most);
}

/* Whether memory that gets its first buffer now is made of tiles (kosm_tiles_enable). */
static bool
place_in_tiles(struct kosm_device *dev, const struct kosm_heap *heap, uint64_t bytes)
{
   const uint64_t all = align64(heap->size, KOSM_HOST_PAGE);
   return LOAD_ACQ(&dev->tiled_heaps) && heap->size >= KOSM_TILE_BYTES &&
          align64(heap->size, KOSM_TILE_BYTES) == kosm_heap_tile_bytes(heap) &&
          (LOAD_ACQ(&dev->tiled_resources) || all - bytes <= all / 8);
}

/* KOSM_PRIVATE_PAGES: the buffer's bytes are the memory's own, at the
 * buffer's offset in it. The memory is a range of the helper's addresses
 * (a heap of kind KOSM_HEAP_RANGE, made at the memory's first such buffer)
 * with nothing behind it. Buffers wholly within a 2 MiB aligned slab share
 * one on-demand helper buffer for that slab (eliminating per-VkBuffer W2
 * round-trips when KOSM_RANGE_SLABS is not 0); buffers crossing a slab
 * boundary or larger than 2 MiB get an exact [lo, hi) helper buffer over the
 * same range. Because both cover pages of the same KOSM_HEAP_RANGE mapping,
 * Vulkan aliasing holds identically and untouched 2 MiB slabs cost nothing.
 *
 * Called with priv_lock held; releases priv_lock across private_buffer_new()
 * so concurrent threads binding different buffers do not serialize on the
 * host round-trip, and re-acquires priv_lock before returning. */
static bool
buffer_place_pages(struct kosm_device *dev, struct kosm_buffer *b)
{
   struct kosm_heap *heap = b->heap;
   const uint64_t range_size = align64(heap->size, KOSM_HOST_PAGE);
   const uint64_t lo = b->offset & ~(uint64_t)(KOSM_HOST_PAGE - 1);
   const uint64_t hi = align64(b->offset + MAX2(b->length, 1), KOSM_HOST_PAGE);
   const uint64_t slab_idx = lo / KOSM_RANGE_SLAB;
   const uint64_t slab_lo = slab_idx * KOSM_RANGE_SLAB;
   const uint64_t slab_hi = MIN2(slab_lo + KOSM_RANGE_SLAB, range_size);
   bool use_slab = dev->range_slabs &&
                   slab_idx == (hi - 1) / KOSM_RANGE_SLAB &&
                   hi <= slab_hi;

   if (use_slab) {
      if (!heap->range_slabs) {
         uint64_t count = (range_size - 1) / KOSM_RANGE_SLAB + 1;
         if (count > UINT32_MAX) {
            use_slab = false;
         } else {
            heap->range_slabs = calloc((size_t)count, sizeof(*heap->range_slabs));
            if (!heap->range_slabs)
               use_slab = false;
            else
               heap->range_slab_count = (uint32_t)count;
         }
      }
      if (use_slab) {
         struct kosm_range_slab *slot = &heap->range_slabs[slab_idx];
         if (slot->chunk) {
            b->priv_size = slot->chunk->size;
            b->priv_offset = b->offset - slab_lo;
            STORE_REL(&b->priv, slot->chunk);
            return true;
         }
      }
   }

   if (!heap->range.id &&
       !kosm_heap_range(heap, place_in_tiles(dev, heap, hi - lo)))
      return false;
   const uint32_t range_id = heap->range.id;

   if (use_slab) {
      struct kosm_range_slab *slot = &heap->range_slabs[slab_idx];
      b->priv_creating = true;
      while (!slot->chunk && slot->creating)
         pthread_cond_wait(&dev->priv_cond, &dev->priv_lock);
      if (!slot->chunk) {
         slot->creating = true;
         pthread_mutex_unlock(&dev->priv_lock);

         struct kosm_pchunk *chunk = calloc(1, sizeof(*chunk));
         const uint64_t slab_len = slab_hi - slab_lo;
         bool ok = chunk && private_buffer_new(dev, range_id, slab_lo, slab_len,
                                               0, &chunk->buf, &chunk->gpu);

         pthread_mutex_lock(&dev->priv_lock);
         if (ok) {
            chunk->size = slab_len;
            chunk->slab = true;
            slot->chunk = chunk;
         } else {
            free(chunk);
         }
         slot->creating = false;
      }
      bool ok = slot->chunk != NULL;
      if (ok) {
         b->priv_size = slot->chunk->size;
         b->priv_offset = b->offset - slab_lo;
         STORE_REL(&b->priv, slot->chunk);
      }
      b->priv_creating = false;
      pthread_cond_broadcast(&dev->priv_cond);
      return ok;
   }

   b->priv_creating = true;
   pthread_mutex_unlock(&dev->priv_lock);

   struct kosm_pchunk *chunk = calloc(1, sizeof(*chunk));
   bool ok = chunk && private_buffer_new(dev, range_id, lo, hi - lo, 0,
                                         &chunk->buf, &chunk->gpu);

   pthread_mutex_lock(&dev->priv_lock);
   if (ok) {
      chunk->size = chunk->used = b->priv_size = hi - lo;
      b->priv_offset = b->offset - lo;
      STORE_REL(&b->priv, chunk);
   } else {
      free(chunk);
   }
   b->priv_creating = false;
   pthread_cond_broadcast(&dev->priv_cond);
   return ok;
}

/* priv_lock held. */
static bool
buffer_place(struct kosm_device *dev, struct kosm_buffer *b)
{
   const uint64_t size = align64(MAX2(b->length, 1), KOSM_PBUF_ALIGN);
   struct kosm_pchunk *chunk = NULL;
   uint64_t at = 0;
   if (size > KOSM_PCHUNK_SMALL) {
      chunk = pchunk_new(dev, align64(size, KOSM_HOST_PAGE), false);
      if (!chunk)
         return false;
   } else {
      util_dynarray_foreach(&dev->pchunks, struct kosm_pchunk *, c) {
         at = util_vma_heap_alloc(&(*c)->vma, size, KOSM_PBUF_ALIGN);
         if (at) {
            chunk = *c;
            break;
         }
      }
      if (!chunk) {
         chunk = pchunk_new(dev, KOSM_PCHUNK_BYTES, true);
         if (!chunk)
            return false;
         at = util_vma_heap_alloc(&chunk->vma, size, KOSM_PBUF_ALIGN);
         util_dynarray_append(&dev->pchunks, chunk);
      }
      at -= KOSM_PCHUNK_BASE;
   }
   chunk->used += size;
   b->priv_offset = at;
   b->priv_size = size;
   STORE_REL(&b->priv, chunk);
   return true;
}

static void
buffer_destroy(struct kosm_object *object)
{
   struct kosm_buffer *b = (struct kosm_buffer *)object;
   mtl_release(b->page_map);
   if (b->sparse.id)
      kosm_hobj_release(b->heap->dev, &b->sparse);
   struct kosm_pchunk *chunk = b->priv;
   if (chunk && !chunk->slab) {
      struct kosm_device *dev = b->heap->dev;
      pthread_mutex_lock(&dev->priv_lock);
      chunk->used -= b->priv_size;
      if (chunk->shared)
         util_vma_heap_free(&chunk->vma, KOSM_PCHUNK_BASE + b->priv_offset,
                            b->priv_size);
      /* an empty chunk goes, but for one that is kept for the next buffer */
      const bool gone =
         chunk->used == 0 &&
         (!chunk->shared ||
          util_dynarray_num_elements(&dev->pchunks, struct kosm_pchunk *) > 1);
      if (gone && chunk->shared) {
         util_dynarray_delete_unordered(&dev->pchunks, struct kosm_pchunk *,
                                        chunk);
         util_vma_heap_finish(&chunk->vma);
      }
      pthread_mutex_unlock(&dev->priv_lock);
      if (gone) {
         kosm_hobj_release(dev, &chunk->buf);
         free(chunk);
      }
   }
   mtl_release(b->heap);
}

mtl_buffer *
mtl_new_buffer_with_length(mtl_heap *heap_handle, uint64_t size_B,
                           uint64_t offset_B)
{
   struct kosm_heap *heap = heap_handle;
   if (offset_B + size_B > heap->size)
      return NULL;
   struct kosm_buffer *b =
      kosm_object_new(sizeof(*b), KOSM_T_BUFFER, buffer_destroy);
   if (!b)
      return NULL;
   b->heap = mtl_retain(heap);
   b->offset = heap->offset + offset_B;
   b->length = size_B;
   return b;
}

mtl_buffer *
mtl_new_buffer_with_bytes_no_copy(mtl_device *device, void *ptr,
                                  uint64_t size_B)
{
   kosm_unsupported("buffers over process memory (external_memory_host)");
   return NULL;
}

uint64_t
mtl_buffer_get_length(mtl_buffer *buffer)
{
   return ((struct kosm_buffer *)buffer)->length;
}

/* One buffer as large as the heap, for all that is bound to it (the
 * default). */
static bool
heap_ensure_private_buffer(struct kosm_heap *heap)
{
   if (LOAD_ACQ(&heap->priv_gpu))
      return true;
   struct kosm_device *dev = heap->dev;
   pthread_mutex_lock(&dev->priv_lock);
   if (!LOAD_ACQ(&heap->priv_gpu)) {
      uint64_t gpu = 0;
      if (!private_buffer_new(dev, 0, 0, heap->size, 0, &heap->priv_buf, &gpu)) {
         pthread_mutex_unlock(&dev->priv_lock);
         return false;
      }
      STORE_REL(&heap->priv_gpu, gpu);
   }
   pthread_mutex_unlock(&dev->priv_lock);
   return true;
}

/* Where a buffer bound to private memory has its bytes: the helper's
 * buffer to name in records, the offset in it and the GPU address. Made at
 * the first call. False where the helper has no such buffers (before 1.4). */
bool
kosm_buffer_private(struct kosm_buffer *b, struct kosm_hobj **named,
                    uint64_t *offset, uint64_t *gpu)
{
   struct kosm_heap *heap = b->heap;
   struct kosm_device *dev = heap->dev;
   if (b->sparse.id) {
      if (named)
         *named = &b->sparse;
      if (offset)
         *offset = 0;
      if (gpu)
         *gpu = b->sparse_gpu;
      return true;
   }
   if (!dev->v14)
      return false;
   if (dev->private_mode == KOSM_PRIVATE_HEAP) {
      if (!heap_ensure_private_buffer(heap))
         return false;
      if (named)
         *named = &heap->priv_buf;
      if (offset)
         *offset = b->offset;
      if (gpu)
         *gpu = heap->priv_gpu + b->offset;
      return true;
   }
   struct kosm_pchunk *chunk = LOAD_ACQ(&b->priv);
   if (!chunk) {
      pthread_mutex_lock(&dev->priv_lock);
      while (!b->priv && b->priv_creating)
         pthread_cond_wait(&dev->priv_cond, &dev->priv_lock);
      if (!b->priv && !(dev->private_mode == KOSM_PRIVATE_PAGES
                           ? buffer_place_pages(dev, b)
                           : buffer_place(dev, b))) {
         pthread_mutex_unlock(&dev->priv_lock);
         return false;
      }
      chunk = b->priv;
      pthread_mutex_unlock(&dev->priv_lock);
   }
   if (named)
      *named = &chunk->buf;
   if (offset)
      *offset = b->priv_offset;
   if (gpu)
      *gpu = chunk->gpu + b->priv_offset;
   return true;
}

uint64_t
mtl_buffer_get_gpu_address(mtl_buffer *buffer)
{
   struct kosm_buffer *b = buffer;
   if (!b->heap->region) {
      uint64_t gpu;
      return kosm_buffer_private(b, NULL, NULL, &gpu) ? gpu : 0;
   }
   uint64_t base = kosm_region_gpu(b->heap->dev, b->heap->region);
   return base ? base + b->offset : 0;
}

void *
mtl_get_contents(mtl_buffer *buffer)
{
   struct kosm_buffer *b = buffer;
   struct kosm_heap *heap = b->heap;
   if (!heap->region)
      return NULL;
   uint8_t *cpu = LOAD_ACQ(&heap->region->cpu);
   if (!cpu && (heap->is_surface || heap->is_bo_memory)) {
      struct kosm_device *dev = heap->dev;
      pthread_mutex_lock(&dev->mem_lock);
      if (!heap->surface.cpu) {
         void *mapped = kosm_wsi_surface_map(&dev->k, &heap->surface);
         STORE_REL(&heap->surface_region.cpu, mapped);
      }
      cpu = heap->surface_region.cpu;
      pthread_mutex_unlock(&dev->mem_lock);
   }
   return cpu ? cpu + b->offset : NULL;
}

bool
kosm_sparse_supported(mtl_device *device)
{
   struct kosm_device *dev = device;
   const char *test = getenv("KOSM_SPARSE_BUFFER_TEST");
   return (dev->caps->features & KOSM_FEATURE_SPARSE_BUFFER_BIND) &&
          test && !strcmp(test, "1");
}

static void
sparse_heap_destroy(struct kosm_object *object)
{
   struct kosm_heap *h = (struct kosm_heap *)object;
   kosm_hobj_release(h->dev, &h->range);
}

/* priv_lock held. The heap id and allocator live until context teardown. */
static bool
sparse_heap_init(struct kosm_device *dev)
{
   if (dev->sparse_heap)
      return true;
   if (!(dev->caps->features & KOSM_FEATURE_SPARSE_BUFFER_BIND))
      return false;
   struct kosm_heap *h = kosm_object_new(sizeof(*h), KOSM_T_HEAP, sparse_heap_destroy);
   if (!h)
      return false;
   h->dev = dev;
   h->size = KOSM_SPARSE_HEAP_BYTES;
   h->range.id = kosm_new_id(dev, false);
   if (!h->range.id) {
      mtl_release(h);
      return false;
   }
   const struct kosm_create_heap rec = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(rec), 0),
      .id = h->range.id,
      .size = kosm_u64_make(h->size),
      .storage_mode = 2,
      .kind = KOSM_HEAP_SPARSE_BACKING,
   };
   uint64_t pos = kosm_ring_write(dev, &rec, sizeof(rec), true);
   kosm_ring_read_wait(dev, pos);
   if (!kosm_device_ok(dev) || LOAD_ACQ(&dev->k.header->ring_tail) < pos) {
      mtl_release(h);
      return false;
   }
   util_vma_heap_init(&dev->sparse_pages, KOSM_SPARSE_PAGE, h->size);
   dev->sparse_heap = h;
   return true;
}

uint64_t
kosm_sparse_alloc(mtl_device *device, uint64_t size)
{
   struct kosm_device *dev = device;
   if (!size || size > KOSM_SPARSE_HEAP_BYTES)
      return 0;
   size = align64(size, KOSM_SPARSE_PAGE);
   pthread_mutex_lock(&dev->priv_lock);
   uint64_t token = sparse_heap_init(dev) ?
      util_vma_heap_alloc(&dev->sparse_pages, size, KOSM_SPARSE_PAGE) : 0;
   if (token)
      dev->sparse_used += size;
   pthread_mutex_unlock(&dev->priv_lock);
   return token;
}

void
kosm_sparse_free(mtl_device *device, uint64_t token, uint64_t size)
{
   struct kosm_device *dev = device;
   size = align64(size, KOSM_SPARSE_PAGE);
   pthread_mutex_lock(&dev->priv_lock);
   util_vma_heap_free(&dev->sparse_pages, token, size);
   dev->sparse_used -= size;
   pthread_mutex_unlock(&dev->priv_lock);
}

uint64_t
kosm_sparse_used(mtl_device *device)
{
   struct kosm_device *dev = device;
   pthread_mutex_lock(&dev->priv_lock);
   uint64_t used = dev->sparse_used;
   pthread_mutex_unlock(&dev->priv_lock);
   return used;
}

uint64_t
kosm_sparse_page_map(mtl_buffer *buffer)
{
   struct kosm_buffer *b = buffer;
   return b->page_map ? mtl_buffer_get_gpu_address(b->page_map) : 0;
}

mtl_buffer *
kosm_sparse_buffer(mtl_device *device, uint64_t size, bool track_pages)
{
   struct kosm_device *dev = device;
   pthread_mutex_lock(&dev->priv_lock);
   struct kosm_heap *heap = sparse_heap_init(dev) ? dev->sparse_heap : NULL;
   pthread_mutex_unlock(&dev->priv_lock);
   if (!heap)
      return NULL;
   struct kosm_buffer *b = kosm_object_new(sizeof(*b), KOSM_T_BUFFER, buffer_destroy);
   if (!b)
      return NULL;
   b->heap = mtl_retain(heap);
   b->length = size;
   if (track_pages) {
      uint64_t bytes = DIV_ROUND_UP(size, KOSM_SPARSE_PAGE) * sizeof(uint32_t);
      mtl_heap *table = mtl_new_heap(device, bytes, 0);
      if (table) {
         b->page_map = mtl_new_buffer_with_length(table, bytes, 0);
         mtl_release(table);
      }
      if (!kosm_sparse_page_map(b)) {
         mtl_release(b);
         return NULL;
      }
      memset(mtl_get_contents(b->page_map), 0, bytes);
   }
   if (!private_buffer_new(dev, heap->range.id, 0, align64(size, KOSM_SPARSE_PAGE),
                           KOSM_BUFFER_SPARSE, &b->sparse, &b->sparse_gpu)) {
      mtl_release(b);
      return NULL;
   }
   return b;
}

/* What stands for the memory of a tiled resource, which has none of its own. */
static struct kosm_heap *
no_memory(struct kosm_device *dev)
{
   struct kosm_heap *heap = heap_new(dev, 0);
   if (heap)
      heap->size = 0; /* heap_destroy takes it off the device's bytes */
   return heap;
}

uint64_t
kosm_tiled_buffer_most(mtl_device *device)
{
   return ((struct kosm_device *)device)->caps->max_buffer_length & ~(uint64_t)(KOSM_TILE_BYTES - 1);
}

mtl_buffer *
kosm_tiled_buffer(mtl_device *device, uint64_t size)
{
   struct kosm_device *dev = device;
   STORE_REL(&dev->tiled_resources, true);
   struct kosm_buffer *b = kosm_object_new(sizeof(*b), KOSM_T_BUFFER, buffer_destroy);
   if (!b)
      return NULL;
   b->heap = no_memory(dev); /* what reads its kind finds private memory */
   b->length = size;
   if (!b->heap ||
       !private_buffer_new(dev, 0, 0, align64(size, KOSM_TILE_BYTES), KOSM_BUFFER_TILED,
                           &b->sparse, &b->sparse_gpu)) {
      if (b->heap)
         mtl_release(b);
      return NULL;
   }
   return b;
}

/* --- textures ------------------------------------------------------------ */

static void
texture_destroy(struct kosm_object *object)
{
   struct kosm_texture *t = (struct kosm_texture *)object;
   kosm_hobj_release(t->dev, &t->h);
   mtl_release(t->memory);
}

/* The CREATE_TEXTURE record of a layout; published lazily by kosm_value_wait(),
 * kosm_ring_read_wait(), or the next commit/ring threshold. */
static struct kosm_texture *
texture_new(struct kosm_device *dev, struct kosm_object *memory,
            struct kosm_heap *named, const struct kk_image_layout *layout,
            struct kosm_ref ref, uint8_t flags, uint32_t stride)
{
   uint32_t id = kosm_new_id(dev, true);
   if (!id)
      return NULL;
   struct kosm_texture *t =
      kosm_object_new(sizeof(*t), KOSM_T_TEXTURE, texture_destroy);
   if (!t)
      return NULL;
   t->dev = dev;
   t->h.id = id;
   t->serial = kosm_next_serial(dev);
   t->samples = (uint8_t)layout->sample_count_sa;
   t->fmt_class = util_format_is_pure_uint(layout->format.pipe)   ? 1
                  : util_format_is_pure_sint(layout->format.pipe) ? 2
                                                                  : 0;
   t->memory = mtl_retain(memory);
   struct kosm_create_texture r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE,
                     KOSM_WORDS(struct kosm_create_texture), 0),
      .id = id,
      .serial = t->serial,
      .memory = ref,
      .width = layout->width_px,
      .height = layout->height_px,
      .depth = layout->depth_px,
      .layers = layout->layers,
      .pixel_format = (uint16_t)layout->format.mtl,
      .type = (uint8_t)layout->type,
      .samples = layout->sample_count_sa,
      .levels = layout->levels,
      .flags = flags | (layout->optimized_layout ? KOSM_TEXTURE_OPTIMIZED : 0),
      .usage = layout->usage,
      /* a tiled one: its twin's ID (kosm_tiles.h) */
      .linear_stride = (flags & (KOSM_TEXTURE_LINEAR | KOSM_TEXTURE_TILED)) ? stride : 0,
   };
   const uint64_t end = kosm_ring_write(dev, &r, sizeof(r), false);
   if (named) {
      /* the heap's region is freed after the helper read this (heap_destroy) */
      uint64_t pos = __atomic_load_n(&named->named_pos, __ATOMIC_RELAXED);
      while (pos < end &&
             !__atomic_compare_exchange_n(&named->named_pos, &pos, end, true,
                                          __ATOMIC_RELEASE, __ATOMIC_RELAXED))
         ;
   }
   return t;
}

mtl_texture *
mtl_new_texture_with_descriptor_linear(mtl_buffer *buffer,
                                       const struct kk_image_layout *layout,
                                       uint64_t offset)
{
   struct kosm_buffer *b = buffer;
   /* A 2D array of one layer is made a 2D texture, as for an optimal image
    * with pages below: KosmicKrisp makes a 2D image that may be an input
    * attachment a 2D array (kk_image_layout.c), and a linear image may be one
    * (kk_GetPhysicalDeviceImageFormatProperties2). */
   struct kk_image_layout one = *layout;
   if (one.type == MTL_TEXTURE_TYPE_2D_ARRAY && one.layers == 1)
      one.type = MTL_TEXTURE_TYPE_2D;
   layout = &one;
   /* The helper refuses a linear texture over guest memory that is neither
    * 2D nor a texel buffer (Metal asserts on it, PROTOCOL.md 6); the bind
    * fails here instead. */
   if (layout->type != MTL_TEXTURE_TYPE_2D &&
       layout->type != MTL_TEXTURE_TYPE_TEXTURE_BUFFER) {
      kosm_unsupported("a linear texture that is not 2D");
      return NULL;
   }
   if (!b->heap->region) {
      struct kosm_hobj *named;
      uint64_t at;
      if (!kosm_buffer_private(b, &named, &at, NULL)) {
         kosm_unsupported("a linear texture over private memory");
         return NULL;
      }
      struct kosm_ref ref = {KOSM_REF_BUFFER_BIT | named->id,
                             (uint32_t)(at + offset)};
      return texture_new(b->heap->dev, &b->base, NULL, layout, ref,
                         KOSM_TEXTURE_LINEAR, layout->linear_stride_B);
   }
   struct kosm_ref ref = {b->heap->region->id, (uint32_t)(b->offset + offset)};
   return texture_new(b->heap->dev, &b->base, b->heap, layout, ref,
                      KOSM_TEXTURE_LINEAR, layout->linear_stride_B);
}

static mtl_texture *
tiled_texture(mtl_device *device, const struct kk_image_layout *layout, uint8_t flags, mtl_texture *codes)
{
   struct kosm_device *dev = device;
   struct kosm_heap *none = no_memory(dev);
   if (!none)
      return NULL;
   STORE_REL(&dev->tiled_resources, true);
   const struct kosm_ref ref = {KOSM_REGION_PRIVATE, 0};
   struct kk_image_layout plain = *layout;
   plain.optimized_layout = false;
   struct kosm_texture *t = texture_new(dev, &none->base, NULL, &plain, ref, KOSM_TEXTURE_TILED | flags,
                                        codes ? ((struct kosm_texture *)codes)->h.id : 0);
   mtl_release(none);
   if (t && !mtl_texture_get_gpu_resource_id(t)) {
      mtl_release(t);
      return NULL;
   }
   return t;
}

bool
kosm_tiled_texture_needs_codes(const struct kk_image_layout *layout)
{
   return layout->usage & (MTL_TEXTURE_USAGE_SHADER_WRITE | MTL_TEXTURE_USAGE_SHADER_ATOMIC);
}

mtl_texture *
kosm_tiled_texture(mtl_device *device, const struct kk_image_layout *layout, mtl_texture *codes)
{
   return tiled_texture(device, layout, 0, codes);
}

mtl_texture *
kosm_tiled_texture_of_blocks(mtl_device *device, const struct kk_image_layout *layout, mtl_texture *codes)
{
   const bool eight = util_format_get_blocksize(layout->format.pipe) == 8;
   return tiled_texture(device, layout, eight ? KOSM_TEXTURE_BLOCKS : 0, codes);
}

mtl_texture *
kosm_tiled_texture_codes(mtl_device *device, const struct kk_image_layout *layout)
{
   return tiled_texture(device, layout, KOSM_TEXTURE_CODES, NULL);
}

/* Whether a surface's texture is made as wide as its image
 * (KOSM_FEATURE_SURFACE_TEXTURE_WIDTH). Not on Windows, where it is not
 * tried: there the texture stays the whole surface. */
static bool
kosm_surface_texture_as_wide_as_image(const struct kosm_device *dev)
{
#ifdef _WIN32
   return false;
#else
   return dev->caps->features & KOSM_FEATURE_SURFACE_TEXTURE_WIDTH;
#endif
}

mtl_texture *
mtl_new_texture_with_descriptor(mtl_heap *heap_handle,
                                const struct kk_image_layout *layout,
                                uint64_t offset)
{
   struct kosm_heap *heap = heap_handle;
   struct kosm_device *dev = heap->dev;
   if (!heap->region) {
      /* optimal: the helper places it in memory of its own */
      struct kosm_ref ref = {KOSM_REGION_PRIVATE, 0};
      return texture_new(dev, &heap->base, NULL, layout, ref, 0, 0);
   }
   struct kosm_ref ref = {heap->region->id, (uint32_t)(heap->offset + offset)};
   if (heap->is_surface) {
      /* The surface's own texture, at the surface's first texel
       * (PROTOCOL.md 7). A surface can be wider than the image in it: the
       * kernel rounds its rows to 16 bytes, DXGI/WM widen the pitch. Where
       * the helper says that it takes a texture narrower than its surface,
       * the texture is as wide as the image: a shader's coordinates count in
       * the texture's width, and over the whole of a wider surface a sample
       * of the image reads up to three pixels right of its place. A window
       * system that copies by sampling moves the picture left with every
       * copy. Elsewhere the texture covers the full IOSurface, as a helper
       * without the bit may take no other. */
      struct kk_image_layout surf_layout = *layout;
      if (!kosm_surface_texture_as_wide_as_image(dev) ||
          layout->width_px > heap->surface.width)
         surf_layout.width_px = heap->surface.width;
      surf_layout.height_px = heap->surface.height;
      ref.offset = 0;
      return texture_new(dev, &heap->base, heap, &surf_layout, ref, 0, 0);
   }
   if (layout->linear)
      return texture_new(dev, &heap->base, heap, layout, ref,
                         KOSM_TEXTURE_LINEAR, layout->linear_stride_B);
   /* An optimal image in memory with pages (exported, host transfer):
    * linear over the region where Metal can place it (PROTOCOL.md 6). Only
    * 2D: Metal asserts on a linear 2D array, so the helper refuses one and
    * the context would be lost; here the bind fails instead.
    * A 2D array of one layer is made a 2D texture: KosmicKrisp makes a 2D
    * image that may be an input attachment a 2D array (kk_image_layout.c),
    * as Chromium's shared images are, and Metal makes 2D-array views of a
    * linear 2D texture, which is all such an image is read through. */
   struct kk_image_layout one = *layout;
   if (one.type == MTL_TEXTURE_TYPE_2D_ARRAY && one.layers == 1)
      one.type = MTL_TEXTURE_TYPE_2D;
   const enum pipe_format pf = one.format.pipe;
   const uint32_t format = one.format.mtl;
   const uint8_t align_log2 =
      format < KOSM_PIXEL_FORMATS ? dev->caps->linear_align_log2[format] : 0xff;
   if (one.type != MTL_TEXTURE_TYPE_2D || one.layers != 1 || one.levels != 1 ||
       one.sample_count_sa != 1 || util_format_is_compressed(pf) ||
       util_format_is_depth_or_stencil(pf) || align_log2 == 0xff) {
      kosm_unsupported("an optimal image that needs pages in this form");
      return NULL;
   }
   uint32_t stride =
      align(one.width_px * util_format_get_blocksize(pf), 1u << align_log2);
   return texture_new(dev, &heap->base, heap, &one, ref, KOSM_TEXTURE_LINEAR,
                      stride);
}

mtl_texture *
mtl_new_texture_view_with(mtl_texture *texture,
                          const struct kk_view_layout *layout, bool swizzle)
{
   struct kosm_texture *parent = texture;
   struct kosm_device *dev = parent->dev;
   uint32_t id = kosm_new_id(dev, true);
   if (!id)
      return NULL;
   struct kosm_texture *t =
      kosm_object_new(sizeof(*t), KOSM_T_TEXTURE, texture_destroy);
   if (!t)
      return NULL;
   t->dev = dev;
   t->h.id = id;
   t->serial = kosm_next_serial(dev);
   t->samples = (uint8_t)layout->sample_count_sa;
   t->fmt_class = util_format_is_pure_uint(layout->format.pipe)   ? 1
                  : util_format_is_pure_sint(layout->format.pipe) ? 2
                                                                  : 0;
   t->memory = mtl_retain(&parent->base);
   struct kosm_create_view r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_VIEW, KOSM_WORDS(struct kosm_create_view), 0),
      .id = id,
      .serial = t->serial,
      .texture = parent->h.id,
      .view_type = layout->view_type,
      .pixel_format = (uint16_t)layout->format.mtl,
      .samples = layout->sample_count_sa,
      .flags = swizzle ? KOSM_VIEW_SWIZZLE : 0,
      .base_level = layout->base_level,
      .num_levels = layout->num_levels,
      .base_layer = layout->base_array_layer,
      .num_layers = layout->array_len,
      .swizzle = {layout->swizzle.channels[0], layout->swizzle.channels[1],
                  layout->swizzle.channels[2], layout->swizzle.channels[3]},
      .min_lod_clamp = layout->min_lod_clamp,
   };
   if (!swizzle)
      memset(r.swizzle, 0, sizeof(r.swizzle));
   /* views are read late (at the first descriptor write), so the record
    * need not be published now */
   kosm_ring_write(dev, &r, sizeof(r), false);
   return t;
}

uint64_t
mtl_texture_get_gpu_resource_id(mtl_texture *texture)
{
   struct kosm_texture *t = texture;
   if (!t->resource_id)
      t->resource_id = kosm_value_wait(t->dev, t->h.id, t->serial);
   return t->resource_id;
}

uint32_t
mtl_texture_first_mipmap_in_tail(mtl_texture *texture)
{
   return 0; /* sparse only */
}

void
mtl_texture_get_bytes(mtl_texture *texture, void *host_ptr,
                      struct mtl_texture_memory_copy *data)
{
   kosm_unsupported("host image copy from a texture (TEXTURE_READ, planned)");
}

void
mtl_texture_replace_region(mtl_texture *texture, const void *host_ptr,
                           struct mtl_texture_memory_copy *data)
{
   kosm_unsupported("host image copy to a texture (TEXTURE_WRITE, planned)");
}

/* --- sizes --------------------------------------------------------------- */

void
mtl_heap_buffer_size_and_align_with_length(mtl_device *device,
                                           uint64_t *size_B, uint64_t *align_B)
{
   struct kosm_device *dev = device;
   const uint32_t a = MAX2(dev->caps->buffer_align, 16);
   *size_B = align64(*size_B, a);
   *align_B = a;
}

uint64_t
mtl_minimum_linear_texture_alignment_for_pixel_format(
   mtl_device *device, enum mtl_pixel_format format)
{
   struct kosm_device *dev = device;
   uint8_t log2 = (uint32_t)format < KOSM_PIXEL_FORMATS
                     ? dev->caps->linear_align_log2[format]
                     : 0xff;
   return log2 == 0xff ? 256 : 1ull << log2;
}

static uint64_t
level_bytes(const struct kk_image_layout *layout, uint32_t level)
{
   const enum pipe_format pf = layout->format.pipe;
   uint32_t w = u_minify(layout->width_px, level);
   uint32_t h = u_minify(layout->height_px, level);
   uint32_t d = layout->type == MTL_TEXTURE_TYPE_3D
                   ? u_minify(layout->depth_px, level)
                   : 1;
   return (uint64_t)util_format_get_nblocksx(pf, w) *
          util_format_get_nblocksy(pf, h) * d *
          util_format_get_blocksize(pf) * MAX2(layout->sample_count_sa, 1);
}

/* A model only: private textures are placed by the helper with Metal's
 * true size; the guest counts this much (PROTOCOL.md 6). */
void
mtl_heap_texture_size_and_align_with_descriptor(mtl_device *device,
                                                struct kk_image_layout *layout,
                                                uint64_t *size_B,
                                                uint64_t *align_B)
{
   uint64_t layer = 0;
   for (uint32_t l = 0; l < MAX2(layout->levels, 1); l++)
      layer += align64(level_bytes(layout, l), 256);
   uint64_t bytes = align64(layer, KOSM_HOST_PAGE) * MAX2(layout->layers, 1);
   /* depth and stencil together: a plane each */
   if (util_format_is_depth_and_stencil(layout->format.pipe))
      bytes += align64(bytes / 4, KOSM_HOST_PAGE);
   if (size_B)
      *size_B = MAX2(bytes, KOSM_HOST_PAGE);
   if (align_B)
      *align_B = KOSM_HOST_PAGE;
}

uint32_t
mtl_sparse_tile_size_in_bytes(mtl_device *device)
{
   return ((struct kosm_device *)device)->caps->sparse_tile_bytes;
}

struct mtl_size
mtl_sparse_tile_size(mtl_device *device, struct kk_image_layout *layout)
{
   return (struct mtl_size){0, 0, 0}; /* no sparse textures yet */
}

struct mtl_size
mtl_sparse_tile_count(mtl_device *device, struct kk_image_layout *layout,
                      struct mtl_size tile_size)
{
   return (struct mtl_size){0, 0, 0};
}

/* --- samplers ------------------------------------------------------------ */

mtl_sampler_descriptor *
mtl_new_sampler_descriptor(void)
{
   struct kosm_sampler_descriptor *d = kosm_object_new(
      sizeof(*d), KOSM_T_SAMPLER_DESCRIPTOR, NULL);
   if (!d)
      return NULL;
   d->rec.normalized = 1;
   d->rec.compare = 0xff;
   d->rec.max_anisotropy = 1;
   d->rec.lod_max = FLT_MAX;
   return d;
}

#define SD(d) (&((struct kosm_sampler_descriptor *)(d))->rec)

void
mtl_sampler_descriptor_set_normalized_coordinates(
   mtl_sampler_descriptor *descriptor, bool normalized_coordinates)
{
   SD(descriptor)->normalized = normalized_coordinates;
}

void
mtl_sampler_descriptor_set_address_mode(
   mtl_sampler_descriptor *descriptor,
   enum mtl_sampler_address_mode address_mode_u,
   enum mtl_sampler_address_mode address_mode_v,
   enum mtl_sampler_address_mode address_mode_w)
{
   SD(descriptor)->address[0] = address_mode_u;
   SD(descriptor)->address[1] = address_mode_v;
   SD(descriptor)->address[2] = address_mode_w;
}

void
mtl_sampler_descriptor_set_border_color(mtl_sampler_descriptor *descriptor,
                                        enum mtl_sampler_border_color color)
{
   SD(descriptor)->border = color;
}

void
mtl_sampler_descriptor_set_filters(mtl_sampler_descriptor *descriptor,
                                   enum mtl_sampler_min_mag_filter min_filter,
                                   enum mtl_sampler_min_mag_filter mag_filter,
                                   enum mtl_sampler_mip_filter mip_filter)
{
   SD(descriptor)->min_filter = min_filter;
   SD(descriptor)->mag_filter = mag_filter;
   SD(descriptor)->mip_filter = mip_filter;
}

void
mtl_sampler_descriptor_set_lod_clamp(mtl_sampler_descriptor *descriptor,
                                     float min, float max)
{
   float lod_min = min < 0.0f ? 0.0f : min;
   SD(descriptor)->lod_min = lod_min;
   SD(descriptor)->lod_max = max < lod_min ? lod_min : max;
}

void
mtl_sampler_descriptor_set_max_anisotropy(mtl_sampler_descriptor *descriptor,
                                          uint64_t max)
{
   SD(descriptor)->max_anisotropy = (uint8_t)CLAMP(max, 1, 16);
}

void
mtl_sampler_descriptor_set_compare_function(mtl_sampler_descriptor *descriptor,
                                            enum mtl_compare_function function)
{
   SD(descriptor)->compare = function;
}

void
mtl_sampler_descriptor_set_lod_bias(mtl_sampler_descriptor *descriptor,
                                    float lod_bias)
{
   SD(descriptor)->lod_bias = lod_bias;
}

void
mtl_sampler_descriptor_set_reduction_mode(mtl_sampler_descriptor *descriptor,
                                          enum mtl_sampler_reduction_mode mode)
{
   SD(descriptor)->reduction = mode;
}

static void
sampler_destroy(struct kosm_object *object)
{
   struct kosm_sampler *s = (struct kosm_sampler *)object;
   kosm_hobj_release(s->dev, &s->h);
}

mtl_sampler *
mtl_new_sampler(mtl_device *device, mtl_sampler_descriptor *descriptor)
{
   struct kosm_device *dev = device;
   uint32_t id = kosm_new_id(dev, true);
   if (!id)
      return NULL;
   struct kosm_sampler *s =
      kosm_object_new(sizeof(*s), KOSM_T_SAMPLER, sampler_destroy);
   if (!s)
      return NULL;
   s->dev = dev;
   s->h.id = id;
   s->serial = kosm_next_serial(dev);
   struct kosm_create_sampler r = *SD(descriptor);
   r.hdr = KOSM_HDR(KOSM_OP_CREATE_SAMPLER, KOSM_WORDS(struct kosm_create_sampler),
                   0);
   r.id = id;
   r.serial = s->serial;
   r.pad = 0;
   /* W2 right after the create (kk_device.c): published now */
   kosm_ring_write(dev, &r, sizeof(r), true);
   return s;
}

uint64_t
mtl_sampler_get_gpu_resource_id(mtl_sampler *sampler)
{
   struct kosm_sampler *s = sampler;
   if (!s->resource_id)
      s->resource_id = kosm_value_wait(s->dev, s->h.id, s->serial);
   return s->resource_id;
}

/* --- residency: the helper keeps a context's memory resident itself ------ */

mtl_residency_set *
mtl_new_residency_set(mtl_device *device)
{
   return kosm_object_new(sizeof(struct kosm_object), KOSM_T_RESIDENCY_SET, NULL);
}

void
mtl_residency_set_add_allocation(mtl_residency_set *residency_set,
                                 mtl_allocation *allocation)
{
}

void
mtl_residency_set_remove_allocation(mtl_residency_set *residency_set,
                                    mtl_allocation *allocation)
{
}

void
mtl_residency_set_commit(mtl_residency_set *residency_set)
{
}

void
mtl_residency_set_request_residency(mtl_residency_set *residency_set)
{
}

void
mtl_residency_set_end_residency(mtl_residency_set *residency_set)
{
}
