/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * What the CPU can know of a launch's ray generation shader. The program names
 * it by a record in a buffer, which may be written until the launch runs. The
 * driver looks at the record when the launch is submitted, and follows the
 * copies that make it, also those of earlier work. It cannot see what shaders
 * write. So this is a guess, and the GPU has the last word (kk_rt_split.h).
 *
 * That is for KK_KOSM_RT_SPLIT=4 and for the statistics, KK_KOSM_RT_STATS=1:
 * each shader that is launched for the first time gets a line in the log. With
 * KK_KOSM_RT_STATS_GPU=1 beside it the kernels write down what they found, and
 * the lines say whether the CPU was right. That changes every kernel, so the
 * host's store of compiled ones serves such runs only for others like them.
 *
 * Until a program has made its first ray generation shader, only the buffers'
 * addresses are kept.
 */

#ifndef KK_RT_TABLE_H
#define KK_RT_TABLE_H 1

#include "kk_private.h"

#include <stdint.h>

struct kk_buffer;
struct kk_cmd_buffer;
struct kk_device;
struct kk_rt_pipeline;

#if KK_RAY_QUERY && KK_AIR
void kk_rt_tables_init(struct kk_device *dev);
void kk_rt_tables_finish(struct kk_device *dev);

/* A buffer that has an address now, or loses it */
void kk_rt_tables_note_buffer(struct kk_device *dev, struct kk_buffer *buffer);
void kk_rt_tables_forget_buffer(struct kk_device *dev, struct kk_buffer *buffer);

/* A pipeline, or a part of later ones, that has been made since `began` (in ns).
 * Says when each pipeline was made and when its first launch is recorded: an
 * engine may hand over the parts long before, and never launch a pipeline. */
void kk_rt_tables_note_pipeline(struct kk_device *dev,
                                const struct kk_rt_pipeline *pipeline,
                                int64_t began);
/* The ID of a ray generation shader in some pipeline */
void kk_rt_tables_note_raygen(struct kk_device *dev, uint32_t id);
/* src 0: a command writes something else there */
void kk_rt_tables_note_copy(struct kk_cmd_buffer *cmd, uint64_t src, uint64_t dst,
                            uint64_t size);
/* Returns where the kernel writes the ID it found, or 0. */
uint64_t kk_rt_tables_note_launch(struct kk_cmd_buffer *cmd,
                                  const struct kk_rt_pipeline *pipeline,
                                  uint64_t record);
void kk_rt_tables_submit(struct kk_cmd_buffer *cmd);
/* The number, for the two below, of the launch that was noted last */
uint32_t kk_rt_tables_last_launch(const struct kk_cmd_buffer *cmd);
/* After kk_rt_tables_submit: the ID of the launch's shader, or 0 */
uint32_t kk_rt_tables_guess(const struct kk_cmd_buffer *cmd, uint32_t launch);
/* What the GPU found for it, before anything else is submitted on the queue */
void kk_rt_tables_learn(struct kk_cmd_buffer *cmd, uint32_t launch, uint32_t id);
void kk_rt_tables_forget_cmd(struct kk_cmd_buffer *cmd, bool finish);
/* When ray tracing work is submitted, and when the device goes */
void kk_rt_tables_report(struct kk_device *dev);
#endif

#endif /* KK_RT_TABLE_H */
