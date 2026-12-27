/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: queue submit batching and queue-scoped WSI fences.
 */
#ifndef KOSM_QUEUE_H
#define KOSM_QUEUE_H 1

#include "../mtl_types.h"
#include <stdbool.h>

/* Lets the helper see the records written so far. */
void kosm_device_publish(mtl_device *device);
void kosm_queue_submit_begin(mtl_command_queue *queue);
void kosm_queue_submit_end(mtl_command_queue *queue);
bool kosm_queue_wait_covered(mtl_command_queue *queue, mtl_shared_event *event,
                             uint64_t value);
int kosm_queue_get_last_fence(mtl_command_queue *queue);
bool kosm_queue_add_fence_in(mtl_command_queue *queue, int fd);

#endif /* KOSM_QUEUE_H */
