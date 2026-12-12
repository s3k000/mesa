/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host, inside: what kosm_host_ring.c (threads, rings, completion),
 * kosm_host_decode.c (records -> bridge/ *.m calls) and kosm_host_extra.m
 * (Metal calls this tree's .m files lack) share. Not an interface.
 *
 * Trust: everything in the device page's caps and every helper-written
 * line is ours; everything a process can write (its context block, its
 * regions, its streams) is read once into the helper's own memory and
 * checked there before any use. Pointers, indices and lengths never come
 * from guest memory unchecked.
 */
#ifndef KOSM_HOST_PRIV_H
#define KOSM_HOST_PRIV_H 1

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "kosm_host.h"
#include "kosm_host_gpu_busy.h"
#include "../kosm_protocol.h"
#include "../../mtl_types.h"

struct kosm_host_pipelines;
struct kosm_host_pipeline;

/* Object kinds in a context's id table. */
enum kh_kind {
   KH_NONE = 0,
   KH_TEXTURE,      /* textures and views (views have parent != 0) */
   KH_SAMPLER,
   KH_LIBRARY,
   KH_FUNCTION,
   KH_RENDER_PIPELINE,
   KH_COMPUTE_PIPELINE,
   KH_DEPTH_STENCIL,
   KH_ARG_TABLE,
   KH_FENCE,
   KH_EVENT,
   KH_SHARED_EVENT,
   KH_HEAP,
   KH_BUFFER,
   KH_COUNTER_HEAP,
   KH_ACCELERATION_STRUCTURE,
};

/* Only queue zero builds AS objects. A TLAS retains each referenced BLAS and
 * thus its allocation in the context residency set on every queue. */
enum kh_as_kind { KH_AS_UNBUILT, KH_AS_BLAS, KH_AS_TLAS };

struct kh_as_children {
   uint32_t count;
   struct kh_obj *objects[];
};

struct kh_as {
   _Atomic uint64_t refs;
   uint64_t token;
   enum kh_as_kind kind;
   struct kh_as_children *children;
};

/* Metal buffers pending in one KOSM commit. An AS build can submit a
 * prefix and restart the last buffer with the same allocator. */
struct kh_batch {
   void *cmds[16];
   uint32_t count;
   void *allocator;
   double gpu_start, gpu_end;         /* completed prefixes of this commit */
};

/* One object; immutable once published in the table (atomic pointer), freed
 * only after every commit read before its DESTROY completed. */
struct kh_obj {
   uint32_t kind;
   uint32_t id;
   void *mtl;                         /* retained Metal object, or NULL */
   struct kosm_host_pipeline *pl;      /* pipelines */
   uint32_t fn_type;                  /* functions: KH_FN_*, 0 with no library */
   /* textures */
   uint32_t width, height, depth, layers;
   uint16_t format;
   uint8_t type, levels, samples, is_view, from_region, resident;
   /* a 2D or 2D-array view of a 3D texture: Metal makes no such
    * view, so mtl is the 3D texture itself and the view's slice s is its
    * depth plane plane_base + s at level level_base + level (as on the PVG
    * path, bridge/pvg/mtl_heap.c) */
   uint8_t planes, level_base;
   uint32_t plane_base;
   /* argument tables */
   uint32_t max_buffers;
   uint32_t max_textures;
   /* heaps and buffers */
   uint64_t gpu, size;
   uint32_t sparse_heap_refs;         /* sparse backing only: table + buffers */
   struct kh_obj *sparse_heap;        /* sparse buffer's permanent backing heap */
   _Atomic uint8_t *sparse_pages;      /* allocation owned by this sparse buffer */
   struct kh_range *range;            /* a heap of kind KOSM_HEAP_RANGE */
   /* shared events */
   uint32_t slot;
   void *listener_ctx;
   struct kh_as *as;
   /* textures over a SURFACE region hold it */
   struct kh_region *surface_region;
   struct kh_ctx *ctx;
};

/* One region; immutable once published, freed like objects. */
struct kh_region {
   uint32_t id, serial, kind, flags;
   uint64_t size;
   uint8_t *ptr;                      /* host mapping (GUEST/WINDOW/PAGES) */
   bool pieces;                       /* PAGES: ptr is the helper's own range */
   void *buffer;                      /* id<MTLBuffer> over ptr */
   uint64_t gpu;
   struct kosm_host_surface *surface;  /* SURFACE regions (module) */
   void *over;                        /* SURFACE over one of the helper's own
                                         keeping: this region's id<MTLBuffer>
                                         over the surface's pages, for its
                                         textures only (never `buffer`: a ref
                                         into a surface is no place for data) */
   uint32_t refs;                     /* the table's + one a texture on it */
};

/* Something released after commits complete. */
struct kh_grave {
   struct kh_grave *next;
   uint64_t after[KOSM_MAX_QUEUES];    /* handed commit_no per queue at death */
   uint64_t pos[KOSM_MAX_QUEUES];      /* and the ring_end of the queue's last
                                         handed work (a queue signal or wait
                                         holds its event until encoded) */
   struct kh_obj *obj;
   struct kh_region *region;
   struct kh_as_children *as_children;                 /* displaced by a completed TLAS rebuild */
   uint32_t free_seq;                 /* region frees: answered in order */
};

#define KH_PAGE_BITS 12u
#define KH_PAGES ((KOSM_ID_MAX + 1u) >> KH_PAGE_BITS)  /* 256 */

/* Work an encode thread does, in ring order. */
struct kh_work {
   struct kh_work *next;
   uint32_t op;                       /* KOSM_OP_COMMIT / QUEUE_* */
   uint32_t count;
   uint32_t flags;
   uint32_t gate_slot;
   uint64_t commit_no;
   uint64_t ring_end;                 /* ring position after the record */
   uint64_t value;
   uint64_t t_handed;                 /* mach time the ring thread handed it */
   union {
      struct kh_obj *event;
      struct kh_obj *sparse_buffer;
   };
   union {
      struct kosm_ref chunk[16];
      struct kosm_sparse_buffer_range bind;
   };
};

/* Command allocators, a queue. An allocator is reset only when every commit
 * encoded with it has completed. The encode thread does not wait for that:
 * it goes on with the allocator in use for up to KH_ALLOCATOR_COMMITS
 * commits, then takes another that is free, or makes one (kh_encode_commit).
 * It waits only when KH_AHEAD commits are in flight (kh_ahead()). */
#define KH_ALLOCATORS 16u
#define KH_ALLOCATOR_COMMITS 8u
#define KH_SHOW_BGRA8 80u             /* MTLPixelFormatBGRA8Unorm */
#define KH_SHOW_RGB10 90u
#define KH_SHOW_BGR10 94u
#define KH_SHOW_FP16 115u             /* MTLPixelFormatRGBA16Float */
#define KH_AHEAD 128u                 /* commits in flight a queue, at most */
#define KH_WINDOW 256u                /* completions held out of order, > AHEAD */

struct kh_ctx;

struct kh_queue {
   struct kh_ctx *ctx;
   uint32_t index;
   void *mtl_queue;
   pthread_t thread;
   mach_port_t thread_port;
   bool thread_started;
   pthread_mutex_t lock;
   pthread_cond_t cond;
   struct kh_work *head, *tail;
   bool stop;
   /* ring thread only */
   uint64_t handed;                   /* last commit_no handed */
   /* encode thread only */
   void *allocator[KH_ALLOCATORS];
   uint64_t allocator_commit[KH_ALLOCATORS]; /* the last commit encoded with it */
   uint32_t allocator_used[KH_ALLOCATORS];   /* commits since its reset */
   uint32_t cur_allocator;
   void *cmdbuf[16];
   bool pending_event_wait;           /* queue wait preceding a synchronous AS build */
   /* late barriers: an encoder's last barrierAfterStages, moved to the
    * next encoder of this queue as barrierAfterQueueStages */
   uint32_t pend_after, pend_before;
   /* completion (Metal's feedback thread, under ctx->compl_lock) */
   uint64_t done_upto;
   uint8_t done[KH_WINDOW];
   uint8_t done_flags[KH_WINDOW];
   uint32_t done_error[KH_WINDOW];
   uint64_t done_start[KH_WINDOW], done_end[KH_WINDOW];
};

struct kh_buf_range {
   uint64_t gpu;
   uint64_t size;
   struct kh_obj *obj;
};

struct kh_ctx {
   struct kosm_host *host;
   uint32_t index;
   uint32_t open_serial;
   uint32_t pid;
   uint32_t queues;
   uint8_t *block;                    /* host mapping of the context block */
   bool block_pieces;                 /* the block is in pieces: block is the
                                         helper's own range (kosm_host_pieces.c) */
   uint32_t buffers_made;             /* CREATE_BUFFER outside a heap, so far */
   uint64_t buffer_bytes_made;        /* and their bytes (for the close's log) */
   uint32_t ranges_made;              /* heaps of kind KOSM_HEAP_RANGE, so far */
   uint64_t range_bytes_made;         /* their sizes */
   uint32_t range_buffers_made;       /* buffers_made's part over such heaps */
   uint64_t range_buffer_bytes_made;
   uint64_t block_size;
   /* layout from K_CTX_OPEN, checked */
   uint32_t ring_offset, ring_size;
   uint32_t compl_offset, compl_count;
   uint32_t values_offset, values_count;
   uint32_t events_offset, events_count;
   uint32_t regions_offset, regions_count;
   struct kosm_ctx_header *hdr;
   struct kosm_kernel_ctx *kctx;

   _Atomic(_Atomic(struct kh_obj *) *) pages[KH_PAGES];
   _Atomic(struct kh_region *) *regions; /* regions_count entries */
   uint32_t pending_free_seq;         /* highest free_seq answered */
   uint32_t announced_free_seq;       /* highest free_seq K_REGION_FREE named */

   uint64_t head_seen;                /* ring_head read in this pass */
   uint64_t tail;                     /* our read position */
   _Atomic bool refused;
   bool closing;
   bool residency_dirty;
   void *residency;
   struct kh_queue q[KOSM_MAX_QUEUES];

   pthread_mutex_t compl_lock;        /* completions, consumed, graves */
   struct kh_grave *graves;
   struct kh_grave **graves_tail;     /* the last grave's next (NULL: &graves) */
   pthread_mutex_t buf_lock;          /* live KH_BUFFER gpu ranges (addr_check) */
   struct kh_buf_range *bufs;
   uint32_t buf_count, buf_cap;
   uint64_t encoded_pos[KOSM_MAX_QUEUES]; /* ring_end of last encoded work */
   uint64_t pending_pos[KOSM_MAX_QUEUES]; /* ring_end of last handed work */

   /* what a refusal or a failed view line says (ring thread) */
   char what[256];                    /* the record's key fields */
   char why[160];                     /* the check that failed */
   uint32_t view_lines;               /* failed-view lines written */
};

struct kosm_host {
   struct kosm_host_config cfg;
   struct kh_gpu_history gpu_history;
   struct kosm_device_page *dp;
   struct kosm_kernel_block *kb;
   uint8_t *kring;
   uint32_t kring_size;
   uint64_t ktail;
   void *device;
   struct kosm_host_pipelines *pipelines;
   pthread_t ring_thread;
   mach_port_t ring_port;
   _Atomic bool stop;
   int kick_pipe[2];
   struct kh_ctx *ctx[KOSM_MAX_CONTEXTS];
   uint32_t open[KOSM_MAX_CONTEXTS];      /* ring thread: indices of ctx[] set */
   uint32_t nopen;
   uint64_t as_generation;            /* ring thread: latest issued AS generation */
   pthread_mutex_t irq_lock;
   uint64_t next_mem_ns, next_gpu_ns;
   uint16_t gpu_sample_seq;
   uint64_t mem_last;                    /* allocated_bytes last written */
   struct {
      _Atomic uint64_t passes, sleeps, doorbells, records, kernel_records,
         stream_records, commits, completed, irqs, refused, refusals;
   } st;
   uint64_t show_seq;                    /* ring thread: the last K_SHOW's seq */
   /* surfaces of the helper's own keeping (kosm_host_own.c); own is NULL
    * where the kernel block has no line for their frees */
   struct kosm_kernel_surfaces *ks;
   pthread_mutex_t own_lock;             /* own[], the display's textures, counts */
   struct kh_own **own;                  /* by id, KOSM_SURFACES_MOST entries */
   struct kh_own *own_all;               /* every one not yet gone (own_end_lock) */
   uint8_t *own_done;                    /* frees done out of order (own_end_lock) */
   uint64_t own_free_done;               /* as written to the block (own_end_lock) */
   uint64_t own_free_seq;                /* ring thread: the last K_SURFACE_FREE's */
   uint32_t own_fp16_align;              /* verified Metal row alignment, zero when disabled */
   uint32_t own_live;
   uint64_t own_made;
   uint32_t show_complaints;             /* ring thread: refusals logged */
   _Atomic uint64_t encode_cpu_retired;  /* CPU of encode threads that ended */
};

/* kosm_host_ring.c */
void kh_log(struct kosm_host *h, int level, const char *fmt, ...)
   __attribute__((format(printf, 3, 4)));
void kh_refuse(struct kh_ctx *c, uint32_t err, uint64_t pos, uint32_t op);
/* the same with the record's fields and the failed check given */
void kh_refuse_text(struct kh_ctx *c, uint32_t err, uint64_t pos, uint32_t op,
                    const char *what, const char *why);
/* the ring thread's refusal of a ring record: says its key fields too */
void kh_refuse_rec(struct kh_ctx *c, uint32_t err, uint64_t pos,
                   const uint32_t *rec, uint32_t words);
/* a handed commit that is not run (refused context): completed at once,
 * so the queue's done_upto reaches what was handed and graves go */
void kh_commit_skipped(struct kh_queue *q, const struct kh_work *w);
void kh_values_bumped(struct kh_ctx *c);
uint64_t kh_now_ns(void);
void kh_maybe_irq(struct kh_ctx *c, uint32_t bits);
bool kh_queue_start(struct kh_ctx *c, uint32_t index);

/* the record dump (kosm_host_dump.h), kosm_host_ring.c */
bool kh_dump_on(void);
void kh_dump(uint32_t type, uint32_t ctx, uint32_t region, uint64_t where,
             const void *bytes, uint32_t len);

/* kosm_host_decode.c */
struct kh_obj *kh_obj_get(struct kh_ctx *c, uint32_t id, uint32_t kind);
struct kh_region *kh_region_get(struct kh_ctx *c, uint32_t id);
/* a context ring record (already copied, words checked): 0 or KOSM_ERR_* */
uint32_t kh_decode_ring(struct kh_ctx *c, const uint32_t *rec, uint32_t words,
                        uint64_t pos);
void kh_region_new(struct kh_ctx *c, const struct kosm_k_region_new *r);
void kh_region_free(struct kh_ctx *c, const struct kosm_k_region_free *r);
void kh_obj_release(struct kh_obj *o);
void kh_region_release(struct kh_ctx *c, struct kh_region *r);
void kh_ctx_release_all(struct kh_ctx *c);
/* the fuzz harness's: encode commits, never commit them (default false) */
extern bool kh_no_gpu;
/* an encode thread's commit */
void kh_encode_commit(struct kh_queue *q, struct kh_work *w);
/* how many commits a queue's encode thread may be ahead of Metal's
 * completions (1..KH_AHEAD) */
uint32_t kh_ahead(void);
void kh_bury(struct kh_ctx *c, struct kh_obj *o, struct kh_region *r,
             uint32_t free_seq);
void kh_reap(struct kh_ctx *c);
/* the check that failed (c->why), and a ring record's key fields */
void kh_why(struct kh_ctx *c, const char *fmt, ...)
   __attribute__((format(printf, 2, 3)));
void kh_describe(struct kh_ctx *c, const uint32_t *rec, uint32_t words,
                 char *out, size_t size);

/* kosm_host_extra.m: Metal calls this tree's .m files do not have */
struct kh_format {
   uint16_t mtl;
   uint8_t bytes;     /* bytes a pixel; 0: block compressed (no linear) */
   uint8_t cls;       /* KH_FMT_* */
};
#define KH_FMT_FLOAT   0u
#define KH_FMT_UINT    1u
#define KH_FMT_SINT    2u
#define KH_FMT_DEPTH   3u
#define KH_FMT_STENCIL 4u
#define KH_FMT_DS      5u
const struct kh_format *kh_format(uint32_t mtl_format);
void kh_x_fill_caps(void *device, struct kosm_caps *caps);
uint32_t kh_x_owned_align(void *device, uint32_t format, uint8_t align_log2);
void kh_x_clock(void *device, struct kosm_device_page *dp, int64_t counter_offset);
void *kh_x_buffer_nocopy(void *device, void *ptr, uint64_t size, bool wc);

/* kosm_host_own.c: surfaces of the helper's own keeping (1.9) */
struct kh_own;
bool kh_own_init(struct kosm_host *h, uint64_t kernel_block_size);
void kh_own_stop(struct kosm_host *h);
void kh_own_new(struct kosm_host *h, const struct kosm_k_surface_new *rec);
void kh_own_free(struct kosm_host *h, const struct kosm_k_surface_free *rec);
/* a buffer (+1) over the surface a SURFACE region's record names with
 * KOSM_SURFACE_OWN, after the record was held against the surface; NULL with
 * a reason */
void *kh_own_region_buffer(struct kosm_host *h,
                           const struct kosm_k_region_new *rec, char *why,
                           size_t why_len);
/* whether a K_SHOW's words are those of a live surface of the helper's own */
bool kh_own_shows(struct kosm_host *h, uint32_t mapping_id, uint32_t width,
                  uint32_t height, uint32_t pitch, uint32_t format);
void kh_own_counts(struct kosm_host *h, uint32_t *live, uint64_t *made,
                   uint64_t *freed, uint64_t *answered);

/* kosm_host_pieces.c: a PAGES region's pieces as one range, or NULL with a
 * reason; and the range given back. */
uint8_t *kh_pieces_map(struct kosm_host *h, uint32_t ctx, uint32_t region,
                       uint64_t table_gpa, uint32_t count, uint64_t size,
                       char *why, size_t why_len);
void kh_pieces_unmap(uint8_t *ptr, uint64_t size);
void *kh_x_texture(void *device, void *buffer, uint64_t offset, uint32_t stride,
                   const struct kosm_create_texture *t);
void *kh_x_library(void *device, uint32_t kind, const void *bytes, uint64_t size);
uint32_t kh_x_function_type(void *library, const char *name);
#define KH_FN_VERTEX   1u  /* MTLFunctionType */
#define KH_FN_FRAGMENT 2u
#define KH_FN_KERNEL   3u
#define KH_FN_MESH     7u
#define KH_FN_OBJECT   8u
void kh_x_depth_store(void *encoder, uint32_t action);
void kh_x_stencil_store(void *encoder, uint32_t action);
void *kh_x_listen(void *shared_event, void *ctx_slot_target);
void kh_x_notify(void *listener, void *shared_event, uint64_t value);
void kh_x_unlisten(void *listener);
uint64_t kh_x_allocated(void *device);
void kh_x_pool_drain(void **pool);
void *kh_x_pool_push(void);
/* the slot a shared event mirrors into: called on the listener's queue */
void kh_event_reached(void *target, uint64_t value);

/* A buffer over the helper's own pages (1.6); gone(user) runs when Metal
 * has let go of it. */
void *kh_x_buffer_over(void *device, void *ptr, uint64_t size,
                       void (*gone)(void *user), void *user);

/* Protocol 1.4 Metal helpers */
void *kh_x_new_heap(void *device, uint64_t size, uint8_t storage_mode, bool sparse);
void *kh_x_new_sparse_buffer(void *device, uint64_t size);
bool kh_x_sparse_bind(struct kh_queue *q, const struct kh_work *w);
void kh_commit_done(struct kh_ctx *c, uint32_t queue, uint64_t commit_no,
                    uint32_t flags, uint32_t error, double start, double end);
void *kh_x_new_buffer(void *device, void *heap, uint64_t offset, uint64_t size,
                      uint32_t options);
void *kh_x_texture_heap(void *heap, uint64_t offset,
                        const struct kosm_create_texture *t);
void *kh_x_arg_table(void *device, uint32_t max_buffers, uint32_t max_textures);
void kh_x_set_texture(void *table, void *texture, uint32_t binding);
void kh_x_fill_buffer(void *encoder, void *buffer, uint64_t offset,
                      uint32_t length, uint8_t value);
void kh_x_generate_mipmaps(void *encoder, void *texture);
void kh_x_blend_color(void *encoder, float r, float g, float b, float a);
void kh_x_dispatch_groups(void *encoder, uint32_t gx, uint32_t gy, uint32_t gz,
                          uint32_t lx, uint32_t ly, uint32_t lz);
void kh_x_fill_mode(void *encoder, uint32_t mode);

uint64_t kh_x_geometry_sizes(void *device, uint32_t shape, uint32_t count);
uint64_t kh_x_as_id(void *as);
bool kh_x_submit_prefix(struct kh_queue *q, struct kh_batch *batch);
uint32_t kh_x_snapshot_instances(struct kh_queue *q, struct kh_batch *batch, void *source,
                                 uint64_t offset, uint32_t *count, void *staging,
                                 struct kh_as_children *children, void **snapshot);
uint32_t kh_x_build_geometry(struct kh_queue *q, struct kh_batch *batch,
                             struct kh_obj *as, uint32_t shape, uint32_t count,
                             bool opaque, uint64_t input, void *instance_buffer,
                             uint64_t scratch, uint32_t scratch_bytes,
                             struct kh_as_children *children);
void *kh_x_new_as(void *device, uint32_t bytes);
void kh_x_bind_as(void *table, void *scene, uint32_t binding);

/* Protocol 1.10 Metal helpers */
void *kh_x_new_counter_heap(void *device, uint32_t count);
void kh_x_render_timestamp(void *encoder, uint32_t granularity, uint32_t stages,
                           void *heap, uint32_t index);
void kh_x_compute_timestamp(void *encoder, uint32_t granularity,
                            void *heap, uint32_t index);
void kh_x_cb_timestamp(void *cmdbuf, void *heap, uint32_t index);
void kh_x_resolve_counters(void *cmdbuf, void *heap, uint32_t start, uint32_t count,
                           uint64_t dst_addr, uint64_t dst_len,
                           void *wait_fence, void *update_fence);
void kh_x_draw_mesh(void *encoder, const uint32_t grid[3],
                    const uint32_t object_tg[3], const uint32_t mesh_tg[3]);
void kh_x_draw_mesh_indirect(void *encoder, uint64_t indirect_addr,
                             const uint32_t object_tg[3], const uint32_t mesh_tg[3]);

#endif /* KOSM_HOST_PRIV_H */
