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
 *
 * Metal's compiler may need minutes for the kernel of all shaders, and work that
 * names an unfinished kernel waits for it. Until it is there the commands are
 * cut before each launch: the driver waits for what the step finds and puts the
 * kernel of that shader in the place of the one of all. This needs a helper that
 * says when a kernel is ready. With another one no pipeline is split.
 */

#ifndef KK_RT_SPLIT_H
#define KK_RT_SPLIT_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kk_rt_pipeline.h"

struct kk_cmd_buffer;
struct kk_rt_split;
struct nir_shader;
struct vk_pipeline_layout;

#if KK_RAY_QUERY && KK_AIR
/* KK_KOSM_RT_SPLIT: 0 for never, 1 for large pipelines. For tests and all
 * pipelines with a stack: 2 makes the first KK_RT_TRIES kernels and the one of
 * all at once, 3 never makes the one of all and cuts before every launch. */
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

/* What a launch has to know of a kernel for one shader */
struct kk_rt_kernel_form {
   bool inlined;
   uint32_t own_stack_size; /* of kk_rt_pipeline */
};
struct kk_rt_kernel_set {
   uint32_t tries[KK_RT_TRIES]; /* IDs of ray generation shaders, 0 for none */
   mtl_compute_pipeline_state *kernels[KK_RT_TRIES]; /* theirs, or NULL */
   struct kk_rt_kernel_form forms[KK_RT_TRIES];
   mtl_compute_pipeline_state *whole; /* NULL while it is not ready */
   uint64_t seen_addr;
};
/* The kernels for a launch that is recorded now, those that are ready. Waits
 * for the one of all shaders unless the commands may be cut. False when that one
 * is needed and cannot be made. */
bool kk_rt_split_kernels(struct kk_rt_split *split, bool may_cut,
                         struct kk_rt_kernel_set *set);

/* A place where a command buffer is cut before a launch */
struct kk_rt_cut {
   mtl_command_buffer *before; /* the part that ends here */
   struct kk_rt_split *split;
   uint32_t *found; /* what the step writes at its end: 0 until then */
   uint32_t *place; /* in the next part, for the kernel */
   mtl_compute_pipeline_state *idle; /* any kernel, for a launch of nothing */
};
/* Cuts the command buffer. NULL without memory. */
struct kk_rt_cut *kk_rt_cut_add(struct kk_cmd_buffer *cmd,
                                struct kk_rt_split *split, uint32_t *found,
                                mtl_compute_pipeline_state *idle);
/* With the part before it committed as the queue's last commit: puts the kernel
 * in its place. Waits until the step has said which one, or the kernel of all
 * shaders is ready. Without an answer it takes the latter, and the helper waits
 * for it. False when the device is lost or there is no kernel to be had. */
bool kk_rt_cut_close(struct kk_device *dev, mtl_command_queue *queue,
                     const struct kk_rt_cut *cut);
void kk_rt_cuts_forget(struct kk_cmd_buffer *cmd, bool finish);
/* When ray tracing work is submitted: takes over what launches found */
void kk_rt_split_heed(struct kk_device *dev);
#endif

#endif /* KK_RT_SPLIT_H */
