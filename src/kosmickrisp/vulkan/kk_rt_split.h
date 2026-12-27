/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * A pipeline with a stack as several Metal kernels: one with all its shaders,
 * and one for each ray generation shader that the program launches, with only
 * the shaders that its rays can reach. Engines put all of theirs into one
 * pipeline, a hundred and more, and launch a few.
 *
 * Which shader a launch runs stands in memory that the program, or the GPU for
 * it, may write until the launch runs. So the GPU chooses: the step before the
 * launch (choose_kernel) looks at the record and gives the launch to the kernel
 * of that shader, if there is one among the tries, and else to the one of all.
 * It also writes down what it found, and kernels are made for that in the
 * background. They are found again by their code, also from another pipeline.
 */

#ifndef KK_RT_SPLIT_H
#define KK_RT_SPLIT_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kk_rt_pipeline.h"

struct kk_rt_split;
struct nir_shader;
struct vk_pipeline_layout;

#if KK_RAY_QUERY && KK_AIR
/* KK_KOSM_RT_SPLIT: 0 for never, 1 for large pipelines, 2 for tests: for all
 * with a stack, and the first KK_RT_TRIES kernels at once */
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

struct kk_rt_kernel_set {
   uint32_t tries[KK_RT_TRIES]; /* IDs of ray generation shaders, 0 for none */
   mtl_compute_pipeline_state *kernels[KK_RT_TRIES]; /* theirs, or NULL */
   mtl_compute_pipeline_state *whole;
   uint64_t seen_addr;
};
/* The kernels for a launch that is recorded now. Waits for the one of all
 * shaders. False without that one. */
bool kk_rt_split_kernels(struct kk_rt_split *split, struct kk_rt_kernel_set *set);
/* When ray tracing work is submitted: takes over what launches found */
void kk_rt_split_heed(struct kk_device *dev);
#endif

#endif /* KK_RT_SPLIT_H */
