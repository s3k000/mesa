/* SPDX-License-Identifier: MIT */
#ifndef KK_PASS_PROFILE_H
#define KK_PASS_PROFILE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

/* Shared between recording, submit aggregation and the wire. */
#define KK_PASS_COUNTERS(X)                                                    \
   X(sections) X(legacy) X(dynamic) X(meta) X(render) X(compute) X(joined)     \
   X(eligible) X(depth) X(multi) X(sampled) X(storage) X(swap) X(same_load)    \
   X(split_compute) X(split_barrier) X(split_state) X(split_query)             \
   X(fan) X(fan_direct) X(promote) X(robust) X(restart) X(flat)                \
   X(fan_small) X(flat_small) X(flat_strip4)                                   \
   X(fan_multi) X(flat_multi) X(promote_u8) X(promote_u16)                     \
   X(fan_32) X(fan_64) X(fan_128) X(fan_256) X(fan_over)                       \
   X(flat_32) X(flat_64) X(flat_128) X(flat_256) X(flat_over)                  \
   X(tess) X(gs_prerast)                                                       \
   X(flat_line) X(flat_indexed) X(fast_draws) X(table_bytes)                   \
   X(robust_null) X(robust_indirect) X(robust_over) X(adjacency) X(predicate)  \
   X(long_multi) X(split_texels) X(gpu_buffers) X(rays_launched)               \
   X(rays_skipped)                                                             \
   X(prep_buffers) X(prep_draws) X(kept_barrier) X(kept_query) X(kept_writes)  \
   X(kept_heap) X(kept_other)

#define KK_PASS_BOUNDARIES(X)                                                  \
   X(possible) X(cut_barrier) X(cut_compute) X(cut_other) X(cut_target)        \
   X(cut_load) X(cut_scope) X(cut_depth) X(cut_multi) X(cut_usage)             \
   X(cut_format) X(cut_layout) X(cut_deps) X(cut_state)

enum kk_pass_boundary {
#define KK_REASON(name) KK_PASS_##name,
   KK_PASS_BOUNDARIES(KK_REASON)
#undef KK_REASON
   KK_PASS_REASON_COUNT
};

struct kk_pass_counts {
#define KK_FIELD(name) uint64_t name;
   KK_PASS_COUNTERS(KK_FIELD)
#undef KK_FIELD
   uint64_t boundary[KK_PASS_REASON_COUNT];
};

/* Appended to a primary allocation only when the profiler is enabled.
 * No object references or per-draw records are retained by a queue. */
struct kk_pass_profile {
   struct kk_pass_counts counts;
   const struct vk_image *image;
   enum kk_pass_boundary shape, interruption;
   bool store, watching, between;
   uint32_t submissions; /* A simultaneous-use buffer can reach two queues. */
};

static inline void
kk_pass_interrupt(struct kk_pass_profile *p, enum kk_pass_boundary reason)
{
   if (p && p->watching && p->interruption == KK_PASS_possible)
      p->interruption = reason;
}

bool kk_pass_profile_enabled(void);
/* stderr, or what KK_KOSM_PASS_FILE names */
FILE *kk_profile_out(void);
bool kk_pass_merge_enabled(void);

#endif
