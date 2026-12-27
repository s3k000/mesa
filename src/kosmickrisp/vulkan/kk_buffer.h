/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_BUFFER_H
#define KK_BUFFER_H 1

#include "kk_device_memory.h"
#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "util/rb_tree.h"

#include "vk_buffer.h"

struct kk_bo;
struct kk_buffer_chunk;
struct kk_device;

struct kk_buffer {
   struct vk_buffer vk;

   /* By its address among the inputs of acceleration structure builds, see
    * kk_as_note_input */
   struct rb_node as_input;
   bool is_as_input;
   /* By its address, for kk_rt_table.c */
   struct rb_node rt_table;
   bool is_rt_table;

   struct {
      mtl_buffer *handle;
      /* Offset within handle's base address. Don't use this directly, route all
       * offset calculations through kk_buffer_mtl_offset */
      uint64_t offset;
   } metal;

   /* Of a sparse buffer: the texture that tells what is bound (kk_tiled.h). */
   mtl_texture *residency;
   uint64_t residency_gpu_resource_id;

   /* The pages of a buffer bound to memory without pages
    * (kk_buffer_take_pages): a range of a chunk that small buffers share,
    * or a bo of the buffer's own. Neither for any other buffer. */
   struct {
      struct kk_buffer_chunk *chunk;
      uint64_t at, size_B;
      struct kk_bo *bo;
   } pages;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)

static inline struct kk_addr_range
kk_buffer_addr_range(const struct kk_buffer *buffer, uint64_t offset,
                     uint64_t range)
{
   if (buffer == NULL)
      return (struct kk_addr_range){.range = 0};

   return (struct kk_addr_range){
      .addr = vk_buffer_address(&buffer->vk, offset),
      .range = vk_buffer_range(&buffer->vk, offset, range),
   };
}

static inline uint64_t
kk_buffer_mtl_offset(const struct kk_buffer *buffer, uint64_t offset)
{
   return buffer->metal.offset + offset;
}

static inline mtl_resource *
kk_buffer_to_mtl_resource(const struct kk_buffer *buffer)
{
   if (buffer != NULL) {
      return (mtl_resource *)buffer->metal.handle;
   }
   return NULL;
}

void kk_buffer_set_label(struct kk_buffer *buf, const char *label);

/* The chunks of pages that buffers bound to memory without pages share. */
void kk_device_init_buffer_pages(struct kk_device *dev);
void kk_device_finish_buffer_pages(struct kk_device *dev);

#endif // KK_BUFFER_H
