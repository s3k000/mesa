/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * KK_KOSM_GPU_TIME: what the GPU's time goes to, by pass and by dispatch.
 *
 * The GPU writes down when it is done with each render pass, each dispatch of the
 * program, each launch of rays and each build of acceleration structures. What
 * runs side by side has no time of its own. So each step gets the time by which
 * the queue is done later because of it, and all steps and the time without work
 * together are the whole time.
 *
 * 1: always. N > 1: N seconds with and N without, as the time stamps cost some.
 * Goes to where the pass profile goes (KK_KOSM_PASS_FILE), and has that one on, as
 * it counts the frames. tools/frame_time.py makes a table of it.
 */
#ifndef KK_GPU_TIME_H
#define KK_GPU_TIME_H

#include "util/macros.h"

#include <stdbool.h>
#include <stdint.h>

#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
#define KK_GPU_TIME 1
#else
#define KK_GPU_TIME 0
#endif

struct kk_cmd_buffer;
struct kk_device;
struct kk_gpu_time_block;
struct kk_queue;

/* KK_KOSM_GPU_TIME_HEAPS: fewer of them. A recording for which there is no room is
 * left out and counted. */
#define KK_GPU_TIME_HEAPS 4

/* Of a recording */
struct kk_gpu_time_cmd {
   struct kk_gpu_time_block *first, *last;
   uint32_t draws;
   bool left_out; /* not measured, though it was to be */
};

#if KK_GPU_TIME
bool kk_gpu_time_enabled(void);
/* When a Metal command buffer begins, the first of a recording or a later one */
void kk_gpu_time_begin(struct kk_cmd_buffer *cmd, bool first);
/* Behind work in the open compute encoder, with a name for its kind */
void kk_gpu_time_work(struct kk_cmd_buffer *cmd, const char *format, ...)
   PRINTFLIKE(2, 3);
/* A word for the ID of a launch's ray generation shader, which the GPU or the
 * driver writes, or NULL, and the launch itself. size: NULL when only the GPU
 * knows it. */
uint32_t *kk_gpu_time_shader(struct kk_cmd_buffer *cmd, uint64_t *addr);
void kk_gpu_time_rays(struct kk_cmd_buffer *cmd, const uint32_t *shader,
                      const uint32_t *size, uint32_t stages, bool parts);
/* Around the end of an encoder */
void kk_gpu_time_before_end(struct kk_cmd_buffer *cmd, bool render);
void kk_gpu_time_after_end(struct kk_cmd_buffer *cmd, bool render);
void kk_gpu_time_release(struct kk_device *dev, struct kk_cmd_buffer *cmd);

/* By the thread that submits: each command buffer in its order, and what is there
 * by now, when all of the submission is committed. */
void kk_gpu_time_submit(struct kk_queue *queue, struct kk_cmd_buffer *cmd);
void kk_gpu_time_collect(struct kk_queue *queue);
void kk_gpu_time_queue_finish(struct kk_queue *queue);
void kk_gpu_time_device_init(struct kk_device *dev);
void kk_gpu_time_device_finish(struct kk_device *dev);
#else
static inline void
kk_gpu_time_begin(struct kk_cmd_buffer *cmd, bool first)
{
}
static inline void PRINTFLIKE(2, 3)
kk_gpu_time_work(struct kk_cmd_buffer *cmd, const char *format, ...)
{
}
static inline uint32_t *
kk_gpu_time_shader(struct kk_cmd_buffer *cmd, uint64_t *addr)
{
   return NULL;
}
static inline void
kk_gpu_time_rays(struct kk_cmd_buffer *cmd, const uint32_t *shader,
                 const uint32_t *size, uint32_t stages, bool parts)
{
}
static inline void
kk_gpu_time_before_end(struct kk_cmd_buffer *cmd, bool render)
{
}
static inline void
kk_gpu_time_after_end(struct kk_cmd_buffer *cmd, bool render)
{
}
static inline void
kk_gpu_time_release(struct kk_device *dev, struct kk_cmd_buffer *cmd)
{
}
#endif

#endif
