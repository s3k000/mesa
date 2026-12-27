/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * A pipeline with a stack as several Metal kernels: one for each ray generation
 * shader with only the shaders that its rays can reach. Engines put all of
 * theirs into one pipeline, a hundred and more, and launch a few. A kernel is
 * made when its shader is launched for the first time, and ahead of that in a
 * new pipeline for the shaders that the program has launched before. Kernels
 * are found again by their code, also from another pipeline.
 *
 * Which shader a launch runs stands in the program's memory. The CPU chooses
 * the kernel when the launch is submitted, by what it knows of that memory
 * (kk_rt_table.h), the kernel looks again. What the CPU cannot know runs with
 * a kernel of all shaders, as without this.
 */

#ifndef KK_RT_SPLIT_H
#define KK_RT_SPLIT_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

struct kk_device;
struct kk_rt_known_shader;
struct kk_rt_pipeline;
struct kk_rt_split;
struct nir_shader;
struct vk_pipeline_layout;

#if KK_RAY_QUERY && KK_AIR
/* KK_KOSM_RT_SPLIT: 0 for never, 1 for large pipelines, 2 for tests: for all
 * with a stack, and all kernels at once */
int kk_rt_split_mode(void);

void kk_rt_split_init(struct kk_device *dev);
/* Before the shaders of kk_rt_know_shader go: kernels may still be made */
void kk_rt_split_finish(struct kk_device *dev);

/* Whether the pipeline, which has its shaders and groups, shall be split */
bool kk_rt_split_wanted(struct kk_device *dev,
                        const struct kk_rt_pipeline *pipeline);
VkResult kk_rt_split_create(struct kk_device *dev,
                            const struct kk_rt_pipeline *pipeline,
                            struct vk_pipeline_layout *layout,
                            VkPipelineCreateFlags2KHR flags,
                            struct kk_rt_split **split_out);
void kk_rt_split_unref(struct kk_rt_split *split);

/* A kernel that does nothing. The helper refuses commands without a pipeline, so
 * it stands in each place until the choice, and where a kernel failed. */
mtl_compute_pipeline_state *kk_rt_split_nothing(struct kk_device *dev);

/* Puts the kernel for a launch where the commands have left a place for it.
 * raygen is the ID of its ray generation shader, 0 when nobody knows it. */
void kk_rt_split_bind(struct kk_rt_split *split, uint32_t raygen,
                      uint32_t *place);
/* When ray tracing work is submitted: whether a kernel found another shader's
 * record */
void kk_rt_split_heed(struct kk_device *dev);
#endif

#endif /* KK_RT_SPLIT_H */
