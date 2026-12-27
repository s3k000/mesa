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

/* Whether the helper says when a compute pipeline is built, and how far this
 * one is: once it is built, work that names it does not wait for Metal's
 * compiler, and work that names a refused one is left out. */
enum kosm_pipeline_state {
   KOSM_PIPELINE_BUILDING,
   KOSM_PIPELINE_BUILT,
   KOSM_PIPELINE_REFUSED,
};
bool kosm_device_tells_ready(mtl_device *device);
enum kosm_pipeline_state
kosm_compute_pipeline_state(mtl_compute_pipeline_state *state_handle);

/* As mtl_new_compute_pipeline_state. later: nobody waits for it soon. */
mtl_compute_pipeline_state *
kosm_new_compute_pipeline_state(mtl_compiler *compiler,
                                mtl_function_descriptor *function,
                                uint64_t max_total_threads_per_threadgroup,
                                bool later);

/* Whether the queue waits for a signal that nobody has submitted yet, or that
 * itself waits for one. The thread that submits to the queue may be the one to
 * send it later. For that thread. */
bool kosm_queue_is_open(mtl_command_queue *queue);
/* The number of the queue's last commit, and whether the GPU is done with one */
uint64_t kosm_queue_last_commit(mtl_command_queue *queue);
bool kosm_queue_has_completed(mtl_command_queue *queue, uint64_t commit_no);

/* Leaves a place in the recorded commands for a compute pipeline that is known
 * only before they are committed, and puts it there. NULL when the recording
 * has failed. */
uint32_t *kosm_compute_leave_pipeline(mtl_compute_encoder *encoder);
void kosm_compute_put_pipeline(uint32_t *place,
                               mtl_compute_pipeline_state *state_handle);

/* The time when all work before it in the command buffer is done, between two
 * encoders. Only with kosm_device_has_timestamps. */
void kosm_command_write_timestamp(mtl_command_buffer *command_buffer,
                                  mtl_counter_heap *heap, uint32_t index);
/* The time when the dispatches that run before the open render encoder are done.
 * Just before it ends. False when there are none. */
bool kosm_hoist_write_timestamp(mtl_render_encoder *encoder,
                                mtl_counter_heap *heap, uint32_t index);
/* Whether time stamps are the GPU's, and not the end of their commit */
bool kosm_device_has_timestamps(mtl_device *device);

/* Lets the helper see the records written so far. */
void kosm_device_publish(mtl_device *device);
void kosm_queue_submit_begin(mtl_command_queue *queue);
void kosm_queue_submit_end(mtl_command_queue *queue);
bool kosm_queue_wait_covered(mtl_command_queue *queue, mtl_shared_event *event,
                             uint64_t value);
int kosm_queue_get_last_fence(mtl_command_queue *queue);
bool kosm_queue_add_fence_in(mtl_command_queue *queue, int fd);

#endif /* KOSM_QUEUE_H */
