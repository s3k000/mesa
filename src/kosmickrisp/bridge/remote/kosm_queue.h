/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: queue submit batching and queue-scoped WSI fences.
 */
#ifndef KOSM_QUEUE_H
#define KOSM_QUEUE_H 1

#include <stdbool.h>
#include <stdint.h>

#include "../mtl_types.h"

/* Whether the helper says when a compute pipeline is built, and whether this one
 * is, or was refused: work that names it does not wait for Metal's compiler. */
bool kosm_device_tells_ready(mtl_device *device);
bool kosm_compute_pipeline_is_ready(mtl_compute_pipeline_state *state_handle);

/* Leaves a place in the recorded commands for a compute pipeline that is known
 * only before they are committed, and puts it there. NULL when the recording
 * has failed. */
uint32_t *kosm_compute_leave_pipeline(mtl_compute_encoder *encoder);
void kosm_compute_put_pipeline(uint32_t *place,
                               mtl_compute_pipeline_state *state_handle);

/* Lets the helper see the records written so far. */
void kosm_device_publish(mtl_device *device);
void kosm_queue_submit_begin(mtl_command_queue *queue);
void kosm_queue_submit_end(mtl_command_queue *queue);
bool kosm_queue_wait_covered(mtl_command_queue *queue, mtl_shared_event *event,
                             uint64_t value);
int kosm_queue_get_last_fence(mtl_command_queue *queue);
bool kosm_queue_add_fence_in(mtl_command_queue *queue, int fd);

#endif /* KOSM_QUEUE_H */
