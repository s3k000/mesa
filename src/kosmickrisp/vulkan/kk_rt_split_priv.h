/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * What kk_rt_split.c and kk_rt_rule.c share.
 */

#ifndef KK_RT_SPLIT_PRIV_H
#define KK_RT_SPLIT_PRIV_H 1

#include "kk_rt_split.h"

#include "util/mesa-blake3.h"
#include "util/u_queue.h"

#include "c11/threads.h"

struct hash_table;
struct set;

/* KK_RT_SPLIT_RULE: pipelines by the low bits of their cookies, and after so many
 * mistakes the driver asks the GPU before every launch. */
#define KK_RT_WRONG_SLOTS 256u
#define KK_RT_WRONG_MOST  4u

enum kernel_state {
   KERNEL_NEW,
   KERNEL_BUILDING,
   KERNEL_DONE, /* pso is NULL when it failed */
};

struct kk_rt_kernel {
   uint8_t key[BLAKE3_KEY_LEN];
   enum kernel_state state;
   mtl_compute_pipeline_state *pso;
   struct kk_rt_kernel_form form;
};

/* Kernels live as long as the device: a program that grows its pipeline makes
 * a new one and may destroy the old one first. */
struct kk_rt_kernels {
   mtx_t lock;
   cnd_t built;
   struct hash_table *by_key;
   struct set *launched; /* ray generation shaders, by their IDs */
   struct kk_bo *seen;   /* KK_RT_SEEN_IDS words, and what was taken from them */
   uint32_t heeded[KK_RT_SEEN_IDS];
   /* Two words for each slot: what a record named when the driver had expected
    * another shader, and the same when the launch was left out */
   struct kk_bo *wrong;
   bool ask[KK_RT_WRONG_SLOTS];
   uint32_t cookies[KK_RT_WRONG_SLOTS]; /* the last pipeline there, for the log */
   uint32_t mistakes;
   /* With KK_KOSM_RT_STATS=1: launches for which nobody waited, and why the
    * driver did for the others */
   uint32_t placed, unknown, unready, distrusted;
   struct util_queue queue;
   bool closing; /* the device goes: what waits in the queue is not made */
   uint32_t made, reused;
};

struct split_stage {
   struct kk_rt_known_shader *known;
   mesa_shader_stage stage;
   struct vk_pipeline_robustness_state robustness;
};

/* A launched shader of the pipeline, and its kernel when that is made */
struct split_try {
   uint32_t id;
   mtl_compute_pipeline_state *pso;
   struct kk_rt_kernel_form form;
   /* For a helper that does not say when a kernel is ready: the commit behind
    * the first launch with it. When that is over, so is Metal's compiler. */
   mtl_command_queue *queue;
   uint64_t commit;
   bool ran;
};

struct kk_rt_split {
   uint32_t refs;
   struct kk_device *dev;
   struct vk_pipeline_layout *layout;
   VkPipelineCreateFlags2KHR flags;
   uint32_t max_recursion_depth, cookie;
   uint32_t stage_count, group_count;
   struct split_stage *stages;
   struct kk_rt_group *groups;
   /* Under the lock of kk_rt_kernels. The first KK_RT_TRIES that are ready are
    * offered to a launch. */
   uint32_t launched_known, try_count, try_most;
   struct split_try *tries;
   mtl_compute_pipeline_state *whole;
   bool whole_started, whole_said;
};

enum kernel_word { WORD_NONE, WORD_READY, WORD_REFUSED };
enum kernel_word kk_rt_word_of(const struct kk_rt_split *split,
                               mtl_compute_pipeline_state *pso);
bool kk_rt_is_ready(const struct kk_rt_split *split,
                    mtl_compute_pipeline_state *pso);

/* The kernel of the ray generation shader, or of all for 0. Makes it, or waits
 * for whoever is at it. */
mtl_compute_pipeline_state *
kk_rt_get_kernel(struct kk_rt_split *split, uint32_t raygen,
                 struct kk_rt_kernel_form *form_out);
/* The kernel of all shaders if it is ready */
mtl_compute_pipeline_state *kk_rt_ready_whole(struct kk_rt_split *split);
/* The shader's own kernel, which Metal may still be at, when that is done. The
 * one of all shaders if that is ready before, or NULL when it is refused. */
mtl_compute_pipeline_state *
kk_rt_wait_for_kernel(struct kk_rt_split *split, uint32_t id,
                      mtl_compute_pipeline_state *pso, const char **why);

/* Under the lock: takes launched shaders into the tries, returns how many */
uint32_t kk_rt_add_launched(struct kk_rt_split *split);
void kk_rt_queue_ahead(struct kk_rt_split *split, uint32_t raygen);
bool kk_rt_has_raygen(const struct kk_rt_split *split, uint32_t id);

/* kk_rt_rule.c, both under the lock */
bool kk_rt_may_offer(const struct kk_rt_split *split, struct split_try *t);
void kk_rt_heed_mistakes(struct kk_rt_kernels *k);
/* For KK_KOSM_RT_STATS=1 */
void kk_rt_say_launches(const struct kk_rt_kernels *k);

#endif /* KK_RT_SPLIT_PRIV_H */
