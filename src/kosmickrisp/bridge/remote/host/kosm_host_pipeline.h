/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom helper: libraries, pipelines, the pipeline archive (PROTOCOL.md section 8).
 *
 * One kosm_host_pipelines per helper (per Metal device), shared by every
 * context. Threads:
 *  - pipeline workers (or the ring thread with GUESTHOUSE_KOSM_PIPE_ASYNC=0)
 *    call kosm_host_library_get() and kosm_host_pipeline_render() / _compute().
 *    Libraries are made from bytes (no compile for AIR). Pipelines are queued
 *    at GUESTHOUSE_KOSM_BG_QOS (utility by default), at most
 *    KOSM_PIPELINE_IN_FLIGHT of them in Metal's compiler at once, and the
 *    handle is usable at once;
 *  - an encode thread calls kosm_host_pipeline_get() at the first draw or
 *    dispatch that names the pipeline; only that thread waits, only for that
 *    one pipeline, and a build still in the queue then starts at once at
 *    QoS user-initiated. A large kernel already in the compiler is raised;
 *  - the archive is opened once in kosm_host_pipelines_create() and saved in
 *    the background (and at destroy).
 *
 * Object ids stay the ring's: its table maps a guest id to the handle returned here
 * and releases it once the commits read before the id's DESTROY completed.
 */
#ifndef KOSM_HOST_PIPELINE_H
#define KOSM_HOST_PIPELINE_H 1

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../kosm_protocol.h"
#include "../../mtl_types.h"

#ifdef __cplusplus
extern "C" {
#endif

struct kosm_host_pipelines;
struct kosm_host_pipeline;

bool kosm_host_logic_supported(void);

/* Archive path: archive_path if not NULL, else $GUESTHOUSE_KOSM_ARCHIVE, else
 * ~/Library/Caches/<main bundle id, or "com.ruxn.guesthouse.pvg-host">/
 * kosm-pipelines.mtl4archive. An empty string turns the archive off. The
 * archives lie in a store, the folder named after the path without its
 * extension (PROTOCOL.md section 8): checked and opened in the background,
 * builds wait for it. Least recently used files go first above 2 GiB
 * (GUESTHOUSE_KOSM_ARCHIVE_MB) or 1024 files (GUESTHOUSE_KOSM_ARCHIVE_FILES,
 * 0 for bytes only), above the bytes the large ones first and above the files
 * the small ones. NULL if Metal refuses a compiler. */
struct kosm_host_pipelines *
kosm_host_pipelines_create(mtl_device *device, const char *archive_path);

/* Counts every pipeline Metal is done with, built or refused, in *builds. Called before the first
 * build; *builds must last until kosm_host_pipelines_destroy() returns. */
void kosm_host_pipelines_count(struct kosm_host_pipelines *p, _Atomic uint64_t *builds);

/* The helper is about to end: what is ready for the archive gets onto the disk
 * now, in the background. Any thread, any number of times, but not beside or
 * after kosm_host_pipelines_destroy(), which does it once more. */
void kosm_host_pipelines_stopping(struct kosm_host_pipelines *p);

/* Waits for queued builds, saves the archive, frees everything. Handles still
 * held stay valid until released. */
void kosm_host_pipelines_destroy(struct kosm_host_pipelines *p);

/* Library from a CREATE_LIBRARY record and its bytes (read here, in place;
 * the caller may let the guest reuse them when this returns). Kept by a hash
 * of the bytes the helper computes itself (the record's hash is not trusted
 * across processes) for every context. Returns a retained mtl_library
 * (mtl_release() it) or NULL when Metal refuses it (logged, counted). */
mtl_library *
kosm_host_library_get(struct kosm_host_pipelines *p,
                     const struct kosm_create_library *rec,
                     const void *bytes);

/* Cache-only lookup for a library (never compiles). Returns a retained
 * mtl_library on hit, or NULL on miss. */
mtl_library *
kosm_host_library_lookup(struct kosm_host_pipelines *p,
                         const struct kosm_create_library *rec,
                         const void *bytes);

/* Pipelines. vertex/fragment/function are function descriptors from
 * mtl_new_library_function_descriptor() (NULL: none); the module retains what
 * it needs. Never NULL (a refused build is a handle whose get() is NULL). The
 * returned handle holds one reference. */
struct kosm_host_pipeline *
kosm_host_pipeline_render(struct kosm_host_pipelines *p,
                         const struct kosm_create_render_pipeline *rec,
                         mtl_function_descriptor *vertex,
                         mtl_function_descriptor *fragment);

struct kosm_host_pipeline *
kosm_host_pipeline_mesh(struct kosm_host_pipelines *p,
                       const struct kosm_create_mesh_pipeline *rec,
                       mtl_function_descriptor *object_fn,
                       mtl_function_descriptor *mesh_fn,
                       mtl_function_descriptor *fragment_fn);

struct kosm_host_pipeline *
kosm_host_pipeline_compute(struct kosm_host_pipelines *p,
                          const struct kosm_create_compute_pipeline *rec,
                          mtl_function_descriptor *function);

/* The Metal object (id<MTLRenderPipelineState> or
 * id<MTLComputePipelineState>), not retained for the caller: valid while the
 * handle is. Waits until the build ended if it has not; NULL if Metal refused
 * it (logged once; the decoder skips the draw and counts a refusal). Lock-free
 * once built. */
void *kosm_host_pipeline_get(struct kosm_host_pipeline *pl);

/* The same, but a wait for the build ends with NULL once *quit is set
 * (looked at every 20 ms): an encode thread of a closing context must not
 * hold the closer for a compile of 10 s and more. */
void *kosm_host_pipeline_get_unless(struct kosm_host_pipeline *pl, _Atomic bool *quit);

/* A built compute pipeline's maxTotalThreadsPerThreadgroup (0 if none);
 * call after kosm_host_pipeline_get() returned it. */
uint32_t kosm_host_pipeline_max_threads(const struct kosm_host_pipeline *pl);

/* Whether a built render pipeline may stand under an indirect command buffer:
 * asked for with KOSM_PL_MULTI_DRAW and taken by Metal. */
bool kosm_host_pipeline_multi(const struct kosm_host_pipeline *pl);

/* Whether a built render pipeline rasterizes: not every one that was asked to
 * does (build_render), and one that does not has no use for attachments. */
bool kosm_host_pipeline_rasterizes(const struct kosm_host_pipeline *pl);

/* Whether a mesh pipeline takes groups of so many threads. Metal holds them
 * against the pipeline for classic descriptors (logic operations) alone. */
bool kosm_host_pipeline_mesh_groups(const struct kosm_host_pipeline *pl, uint64_t object_threads,
                                    uint64_t mesh_threads);

/* MTLRenderPassAttachmentDescriptor.depthPlane (resolve: resolveDepthPlane),
 * which the bridge's .m files do not set; here because the helper's other
 * Objective-C file is built without ARC. */
void kosm_host_attachment_depth_plane(void *descriptor, uint32_t plane,
                                     bool resolve);

/* MTL4RenderPassDescriptor.visibilityResultType = accumulate: under
 * the default (reset) Metal keeps about 16383 visibility results for the
 * passes of a command buffer in a row and every result past them reads 0,
 * and a later pass on the same buffer zeroes its result at offset 0. The
 * guest zeroes each query when it resets it (vkCmdResetQueryPool, host
 * reset), so adding to it is right; offsets stay below 256 KiB (a page of
 * 32768 queries). */
void kosm_host_visibility_accumulate(void *descriptor);

/* Calls ended(user, built) once, on some thread, when a wait for the build
 * would be over: at once if it ended already. Also after
 * kosm_host_pipelines_destroy(). */
void kosm_host_pipeline_when_ended(struct kosm_host_pipeline *pl,
                                   void (*ended)(void *user, bool built), void *user);

/* true once the build ended (built or refused); never waits. */
bool kosm_host_pipeline_ready(const struct kosm_host_pipeline *pl);

void kosm_host_pipeline_retain(struct kosm_host_pipeline *pl);
void kosm_host_pipeline_release(struct kosm_host_pipeline *pl);

struct kosm_host_pipeline_stats {
   uint64_t libraries;          /* made */
   uint64_t library_hits;       /* served from the cache */
   uint64_t library_refused;
   uint64_t queued;             /* pipelines handed to the queue */
   uint64_t built;
   uint64_t refused;
   uint64_t waits;              /* get() calls that had to wait */
   uint64_t hurried;            /* of them, builds the waiter started or sent on at
                                   user-initiated QoS ahead of the queue */
   uint64_t wait_ns;            /* their summed wait */
   uint64_t wait_max_ns;
   uint64_t archive_open_ns;    /* checking and opening the store */
   uint64_t archive_bytes;      /* at open, then after each save */
   uint64_t saves;
   uint64_t saves_failed;       /* what was in them is not in the store */
   uint64_t build_ns;           /* builds, from handed to Metal to ended, summed */
   uint64_t build_max_ns;
   uint64_t archive_hits;       /* built pipelines an opened archive had */
   uint64_t archived;           /* built pipelines none had: into this process's */
   uint64_t again;              /* builds done a second time, after a crash of the compiler */
   uint64_t soon;               /* large builds asked for at user-initiated: KOSM_CP_TELL without _LATER */
   uint64_t raised;             /* large builds already with the compiler that a waiter raised */
};
/* Set only by the harness (kosm_host_pipeline_alone.h). */
extern _Atomic uint32_t kosm_host_pipeline_test_hold_ms;
extern _Atomic uint32_t kosm_host_pipeline_test_crashes;
extern _Atomic bool kosm_host_pipeline_test_crashes_always;

void kosm_host_pipelines_stats(struct kosm_host_pipelines *p,
                              struct kosm_host_pipeline_stats *out);

/* Saves the archive now if pipelines were built since the last save; returns
 * when written. The module also saves by itself, in the background, a few
 * seconds after the last build of a burst. */
void kosm_host_pipelines_save(struct kosm_host_pipelines *p);

#ifdef __cplusplus
}
#endif

#endif /* KOSM_HOST_PIPELINE_H */
