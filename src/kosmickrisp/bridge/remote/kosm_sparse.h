/* SPDX-License-Identifier: MIT */
#ifndef KOSM_SPARSE_H
#define KOSM_SPARSE_H

#include "kosm_protocol.h"
#include "../mtl_types.h"
#include <stdbool.h>

/* Bit 13 associates each VA with one placement heap. Suballocate the same
 * heap for all sparse VkDeviceMemory objects in this context. */
#define KOSM_SPARSE_HEAP_BYTES (64ull << 20)

bool kosm_sparse_supported(mtl_device *device);
uint64_t kosm_sparse_alloc(mtl_device *device, uint64_t size);
void kosm_sparse_free(mtl_device *device, uint64_t token, uint64_t size);
uint64_t kosm_sparse_used(mtl_device *device);
mtl_buffer *kosm_sparse_buffer(mtl_device *device, uint64_t size, bool track_pages);
uint64_t kosm_sparse_page_map(mtl_buffer *buffer);
bool kosm_sparse_bind(mtl_command_queue *queue, mtl_buffer *buffer,
                      uint32_t first_page, uint32_t page_count, uint32_t heap_page);

#endif
