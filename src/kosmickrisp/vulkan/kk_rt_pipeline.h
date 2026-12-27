/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_RT_PIPELINE_H
#define KK_RT_PIPELINE_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_pipeline.h"

#include <stdbool.h>
#include <stdint.h>

struct kk_cmd_buffer;
struct kk_rt_pipeline;
struct kk_rt_split;
struct kk_device;
struct nir_shader;
struct vk_pipeline_layout;

#define KK_RT_HANDLE_SIZE               32u
#define KK_RT_HANDLE_ALIGN              32u
#define KK_RT_HANDLE_BASE_ALIGN         64u
#define KK_RT_MAX_SHADER_GROUP_STRIDE   4096u
/* What D3D12 promises its programs. The stack is the driver's own memory, a
 * pipeline takes what its declared depth needs, and a trace beyond the depth
 * or the stack is left out. */
#define KK_RT_MAX_RECURSION_DEPTH       31u
#define KK_RT_MAX_HIT_ATTRIB_SIZE       32u
#define KK_RT_HANDLE_MAGIC              0x4b4b5254u /* "KKRT" */

#define KK_RT_LOCAL_SIZE                64u
#define KK_RT_MAX_WORKERS               65536u
/* The stacks of all workers together. Fewer workers run when each needs a lot,
 * and only what a single threadgroup takes may go beyond it, up to a stride
 * that makes 256 MiB. A launch whose stack is larger still is refused. */
#define KK_RT_MAX_SCRATCH_BYTES         (32u << 20)
#define KK_RT_MAX_STACK_STRIDE          (4u << 20)

/* The workers that have room in so many bytes, at least one threadgroup */
static inline uint32_t
kk_rt_max_workers(uint32_t stack_stride, uint32_t bytes)
{
   const uint32_t room = (bytes / stack_stride) & ~(KK_RT_LOCAL_SIZE - 1u);
   return CLAMP(room, KK_RT_LOCAL_SIZE, KK_RT_MAX_WORKERS);
}

/* Per-worker header at offset 0 of each worker's stack slice:
 *   [0..31]  candidate hit attributes (written by Intersection, read by AnyHit)
 *   [32..63] committed procedural hit attributes (copied to CHIT frame on hit)
 */
#define KK_RT_WORKER_CAND_ATTRIB_OFF    0u
#define KK_RT_WORKER_COMM_ATTRIB_OFF    32u
#define KK_RT_WORKER_HEADER_SIZE        64u

/* Per-frame header at offset 0 of each recursive shader's stack frame:
 *   [0..31]  stage hit attributes (populated for ClosestHit)
 *   [32..35] return_shader_id
 *   [36..39] caller_stack_ptr
 *   [40..43] payload_abs_offset
 *   [44..47] caller_recursion_depth
 */
#define KK_RT_FRAME_HIT_ATTRIB_OFF      0u
#define KK_RT_FRAME_RETURN_ID_OFF       32u
#define KK_RT_FRAME_CALLER_SP_OFF       36u
#define KK_RT_FRAME_PAYLOAD_OFF         40u
#define KK_RT_FRAME_CALLER_DEPTH_OFF    44u
#define KK_RT_FRAME_HEADER_SIZE         48u

/* Reserved shader IDs in the Uber-Compute switch-dispatch loop.
 * Dynamic stage & resume shader IDs start at KK_RT_SHADER_ID_FIRST. */
#define KK_RT_SHADER_ID_NONE            0u
#define KK_RT_SHADER_ID_TRAVERSAL       1u
#define KK_RT_SHADER_ID_FIRST           2u
/* From here on they have a meaning again: a return, and "none". */
#define KK_RT_SHADER_ID_END             0xfffffff0u

/* Fixed-width 32-byte shader group handle, identical across Linux/Windows
 * (LP64/LLP64/i686) and GPU. Contains no raw pointers. */
struct kk_rt_group_handle {
   uint32_t magic;
   uint32_t general_or_chit_id;
   uint32_t anyhit_id;
   uint32_t isec_id;
   uint32_t group_type;
   uint32_t pipeline_cookie;
   uint32_t pad[2];
};
static_assert(sizeof(struct kk_rt_group_handle) == KK_RT_HANDLE_SIZE,
              "kk_rt_group_handle must be 32 bytes");

struct kk_rt_sbt_region {
   uint64_t addr;
   uint64_t stride;
   uint64_t size;
   uint64_t pad;
};
static_assert(sizeof(struct kk_rt_sbt_region) == 32,
              "kk_rt_sbt_region must be 32 bytes");

struct kk_rt_dispatch_params {
   struct kk_rt_sbt_region raygen;    /* 0 */
   struct kk_rt_sbt_region miss;      /* 32 */
   struct kk_rt_sbt_region hit;       /* 64 */
   struct kk_rt_sbt_region callable;  /* 96 */

   uint64_t stack_base;               /* 128 */
   uint32_t stack_stride;             /* 136 */
   uint32_t max_workers;              /* 140 */

   uint32_t launch_width;             /* 144 */
   uint32_t launch_height;            /* 148 */
   uint32_t launch_depth;             /* 152 */
   uint32_t max_recursion_depth;      /* 156 */

   uint64_t indirect_dims_addr;       /* 160 */
   uint32_t max_steps;                /* 168, KK_RT_MAX_STEPS */
   uint32_t pad;                      /* 172 */
   uint64_t report_addr;              /* 176, gets 1 when max_steps is reached */
   uint64_t found_addr;               /* 184, gets the shader's ID, or ~0; or 0 */
};
static_assert(sizeof(struct kk_rt_dispatch_params) == 192,
              "kk_rt_dispatch_params must be 192 bytes");

/* How many steps one invocation of a launch on the stack may take: a shader, a
 * part of one behind a call, or a traversal with all its any-hit and
 * intersection shaders. A trace with a hit or miss shader is three.
 *
 * Vulkan and D3D12 name no such limit. But work that never ends takes the whole
 * machine down, so it has to be somewhere beyond what can be of use. An
 * invocation's rays run one behind the other: 5.6 million of them, at a third
 * of a microsecond each, are the two seconds after which Windows ends a
 * program's work on real hardware. An invocation that reaches the bound ends
 * where it is, and so does its thread, with what it had left of the launch.
 *
 * The rounds of all loops of a launch's shaders are counted apart from that and
 * have the same bound (kk_nir_bound_loops), as a loop need not trace. An inlined
 * kernel has no steps, only those. The traversal's own loop ends with the ray's
 * candidates. */
#define KK_RT_MAX_STEPS (1u << 24)

/* What a shader may lead to */
#define KK_RT_REACHES_TRACE    (1u << 0) /* a traversal, and miss shaders */
#define KK_RT_REACHES_CHIT     (1u << 1)
#define KK_RT_REACHES_ANYHIT   (1u << 2)
#define KK_RT_REACHES_CALLABLE (1u << 3)
uint32_t kk_rt_reach(const struct nir_shader *nir);
/* Whether kk_rt_build_uber_shader would first try to inline */
bool kk_rt_plans_inline(const struct kk_rt_pipeline *pipeline);
/* The sizes of the stacks, which that sets too */
VkResult kk_rt_measure_stacks(struct kk_rt_pipeline *pipeline);

/* KK_KOSM_RT_STATS=1 */
bool kk_rt_stats(void);
/* And KK_KOSM_RT_STATS_GPU=1, which changes the kernels */
bool kk_rt_stats_gpu(void);
/* KK_RT_MAX_STEPS or less */
uint32_t kk_rt_max_steps(void);
struct nir_function_impl;
struct nir_variable;
bool kk_nir_bound_loops(struct nir_function_impl *impl, struct nir_variable *steps,
                        struct nir_variable *max_steps);

/* How many kernels for one ray generation shader a launch may choose from. Only
 * those that are there cost it something. */
#define KK_RT_TRIES 16u

/* Where launches write what they found: an ID has its place by its low bits. */
#define KK_RT_SEEN_IDS 256u

struct kk_rt_indirect_prep_args {
   uint64_t indirect_dims_addr;
   uint64_t dispatch_out_addr;
   uint64_t cond_addr;
   uint32_t max_groups;
   uint32_t local_size;
   uint32_t cond_enabled;
   uint32_t cond_inverted;
   /* The dispatch's kk_rt_dispatch_params, for the tables of a
    * VkTraceRaysIndirectCommand2KHR at tables_addr; else both zero. */
   uint64_t tables_addr;
   uint64_t params_out_addr;
   /* Of an inlined pipeline: max_groups is no limit of the stack's then */
   uint32_t thread_per_slot;
   uint32_t pad;
   /* For pipelines that are split (kk_rt_split.h). dispatch_out_addr gets
    * 1 + KK_RT_TRIES commands then: when the ray generation shader's record
    * names tries[i], the one at 1 + i has the launch, else the first. The
    * others are empty, and all of them when there is nothing to run.
    * try_groups[i] is the most threadgroups that have room for that kernel's
    * stack, or 0 for an inlined one, with a thread for each slot. */
   uint64_t record_addr; /* or 0, when it is in the command at tables_addr */
   uint64_t seen_addr;   /* KK_RT_SEEN_IDS words */
   uint32_t tries[KK_RT_TRIES];
   uint32_t try_groups[KK_RT_TRIES];
   uint64_t found_addr; /* or 0: gets the ID, or ~0 when nothing runs */
   /* The shader that the first command's kernel is for, or 0 for all. When the
    * record names another one, the first word at wrong_addr gets its ID, and the
    * second, too, if it is not among the tries: that launch is left out. The
    * driver writes this when it submits the commands. */
   uint64_t wrong_addr; /* or 0 */
   uint32_t expected;
   uint32_t pad2;
};
static_assert(sizeof(struct kk_rt_indirect_prep_args) ==
                 104 + 8 * KK_RT_TRIES,
              "kk_rt_indirect_prep_args layout");

/* IDs of a shader and of the parts it is split into where it calls others.
 * They are in the code of every pipeline with that shader. The same ones for
 * the same shader give a program that makes a pipeline again the same code,
 * which Metal has compiled already, in this run or an earlier one. */
struct kk_rt_known_shader {
   uint8_t key[32];
   /* Its NIR, serialized, where pipelines are split (kk_rt_split.h) */
   void *nir;
   size_t nir_size;
   uint32_t reach; /* KK_RT_REACHES_* */
   uint32_t id;
   uint32_t resume_count, first_resume_id;
   uint32_t stack_size; /* 0: not measured yet */
};

struct kk_rt_stage {
   struct nir_shader *nir;
   mesa_shader_stage stage;
   uint32_t shader_id;
   struct kk_rt_known_shader *known;
   uint32_t stack_size;
   struct vk_pipeline_robustness_state robustness;
};

struct kk_rt_group {
   VkRayTracingShaderGroupTypeKHR type;
   uint32_t general_or_chit;
   uint32_t anyhit;
   uint32_t isec;
   struct kk_rt_group_handle handle;
};

struct kk_rt_pipeline {
   struct vk_pipeline vk;

   bool is_library;
   bool dynamic_stack_size;
   /* No stack in memory, and a thread for each slot of the launch's grid */
   bool inline_calls;
   uint32_t pipeline_cookie;
   uint32_t max_recursion_depth;
   uint32_t default_stack_size;
   uint32_t min_stack_size;
   /* Kernels for one ray generation shader each (kk_rt_split.h), or NULL.
    * There is no uber_pso then. */
   struct kk_rt_split *split;
   /* For kk_rt_build_uber_shader: the ray generation shader that the kernel is
    * for, or 0 for all. The step before the launch gives it no others. */
   uint32_t only_raygen;
   bool never_inline;
   /* With only_raygen: the stack that the shaders of this kernel need, not those
    * of the whole pipeline, or 0 to go by the launch's stack_stride. The launch
    * has only as many threads as have room (kk_rt_own_stride). */
   uint32_t own_stack_size;
   uint32_t used_tex_sets_mask;

   uint32_t stage_count;
   struct kk_rt_stage *stages;

   uint32_t group_count;
   struct kk_rt_group *groups;

   mtl_compute_pipeline_state *uber_pso;
};

static inline uint32_t
kk_rt_own_stride(uint32_t own_stack_size)
{
   return align(KK_RT_WORKER_HEADER_SIZE + own_stack_size, 16u);
}

/* How many threadgroups of a kernel have room in the stack memory of a launch,
 * which is max_workers times stack_stride. The program may have said that its
 * launch needs less than the kernel's shaders could, so that is never more than
 * stack_stride for each worker, in the kernel as here. */
static inline uint32_t
kk_rt_try_groups(uint32_t own_stack_size, uint32_t stack_stride,
                 uint32_t max_workers)
{
   const uint32_t own =
      own_stack_size ? MIN2(kk_rt_own_stride(own_stack_size), stack_stride)
                     : stack_stride;
   return kk_rt_max_workers(own, max_workers * stack_stride) / KK_RT_LOCAL_SIZE;
}

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_rt_pipeline, vk.base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

#if KK_RAY_QUERY && KK_AIR
void kk_rt_device_init(struct kk_device *dev);
void kk_rt_device_finish(struct kk_device *dev);
/* The words at report_addr: a launch reached its bound, that is logged */
#define KK_RT_REPORT_BOUND  0u
#define KK_RT_REPORT_LOGGED 1u
/* Makes them, with the first pipeline */
void kk_rt_make_report(struct kk_device *dev);

/* Logs once when a launch has reached its bound. For the program's threads: when
 * ray tracing work is submitted, and when the device goes. */
void kk_rt_report_bound(struct kk_device *dev);
/* The ID of the first of `count` parts of a shader, 0 without memory. */
uint32_t kk_rt_resume_ids(struct kk_device *dev, struct kk_rt_known_shader *known,
                          uint32_t count);

/* Internal NIR lowering helpers (kk_nir_lower_rt.c) */
void kk_rt_preprocess_stage(struct kk_device *dev, struct nir_shader *nir,
                            const struct vk_pipeline_robustness_state *rs,
                            uint32_t *est_stack_size_out);

uint32_t kk_rt_measure_recursive_stage_stack(const struct nir_shader *nir);

VkResult kk_rt_build_uber_shader(struct kk_device *dev,
                                 struct kk_rt_pipeline *pipeline,
                                 const struct vk_pipeline_layout *layout,
                                 VkPipelineCreateFlags2KHR create_flags,
                                 struct nir_shader **uber_out);

/* The slots of a launch's grid of tiles, launch_grid in kk_nir_lower_rt.c */
uint32_t kk_rt_launch_slots(uint32_t width, uint32_t height, uint32_t depth);

/* choose: for devices that split pipelines */
struct nir_shader *kk_rt_build_indirect_prep_nir(bool choose);
#else
static inline void
kk_rt_device_init(struct kk_device *dev)
{
   (void)dev;
}
static inline void
kk_rt_device_finish(struct kk_device *dev)
{
   (void)dev;
}
static inline void
kk_rt_report_bound(struct kk_device *dev)
{
   (void)dev;
}
#endif

#endif /* KK_RT_PIPELINE_H */
