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
 *
 * KK_RT_SPLIT_RULE does without the kernel of all shaders. The commands are cut
 * before each launch, but the driver only waits there when it does not know the
 * launch's shader (kk_rt_table.h) or has no finished kernel for it. Else it puts
 * that kernel in its place at once, and the step gives it the launch only if the
 * record names that shader. If it names another one that is not among the tries
 * either, the launch is left out: the step says so, and from then on the driver
 * waits before each launch of that pipeline. The kernel of all shaders is made
 * only when a small one cannot be, or for commands that must not be cut.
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
 * all at once, 3 never makes the one of all and cuts before every launch.
 * 4, for large pipelines: the rule above, also with a helper that does not say
 * when a kernel is ready. Work that names one waits for it there.
 * 5, for tests: 4 for all pipelines with a stack, and where the driver knows the
 * shader it waits for its kernel and does not ask, so that each such launch goes
 * the new way. kk_rt_split_mode says 4 then. */
#define KK_RT_SPLIT_RULE 4
int kk_rt_split_mode(void);
bool kk_rt_split_rule_for_all(void);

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
   uint64_t wrong_addr; /* for the step, or 0 */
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
   uint32_t *expected; /* for the step: whose kernel is in the place, 0 for any */
   uint32_t launch;    /* its number in kk_rt_table.h */
   uint32_t guess;     /* the shader's ID, or 0 to ask the GPU */
   uint32_t placed;    /* whose kernel is there, for kk_rt_cuts_committed */
   uint32_t *shader;   /* kk_gpu_time_shader's, or NULL */
};
/* Cuts the command buffer. NULL without memory. */
struct kk_rt_cut *kk_rt_cut_add(struct kk_cmd_buffer *cmd,
                                struct kk_rt_split *split, uint32_t *found,
                                uint32_t *expected,
                                mtl_compute_pipeline_state *idle);
/* Before the first part is committed: has the kernels made that the launches
 * will need, all at once. */
void kk_rt_cuts_expect(struct kk_cmd_buffer *cmd);
/* Before the part in front of it is committed. True when the kernel is in its
 * place and nobody has to wait, else kk_rt_cut_close has to follow. */
bool kk_rt_cut_place(struct kk_device *dev, mtl_command_queue *queue,
                     struct kk_rt_cut *cut);
/* With the part before it committed as the queue's last commit: puts the kernel
 * in its place. Waits until the step has said which one, or the kernel of all
 * shaders is ready. Without an answer it takes the latter, and the helper waits
 * for it. False when the device is lost or there is no kernel to be had. */
bool kk_rt_cut_close(struct kk_device *dev, mtl_command_queue *queue,
                     struct kk_rt_cut *cut);
/* When all parts are */
void kk_rt_cuts_committed(struct kk_cmd_buffer *cmd, mtl_command_queue *queue);
void kk_rt_cuts_forget(struct kk_cmd_buffer *cmd, bool finish);
/* When ray tracing work is submitted: takes over what launches found */
void kk_rt_split_heed(struct kk_device *dev);
#endif

#endif /* KK_RT_SPLIT_H */
