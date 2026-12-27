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
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "kosm_host.h"
#include "kosm_host_gpu_busy.h"
#include "kosm_host_vk.h"
#include "kosm_host_imp.h"
#include "../kosm_protocol.h"
#include "../kosm_tiles.h"
#include "../../mtl_types.h"

struct kosm_host_pipelines;
struct kosm_host_pipeline;
struct kh_pipe_async;
struct kh_pipe_job;

enum kh_obj_state {
   KH_OBJ_READY = 0,
   KH_OBJ_PENDING = 1,
   KH_OBJ_FAILED = 2,
};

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
   KH_AS2,                            /* CREATE_AS2; never one of the kind above */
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
 * prefix and restart the last buffer with the same allocator, since it waits
 * for the prefix first. */
/* RT v2 (KOSM_FEATURE2_RT_V2, PROTOCOL.md): kosm_host_as2_decode.h has the
 * rules, kosm_host_as2.h the Metal calls. */

/* 64 bytes of a context's own shared memory, zeroed: a compacted size Metal
 * writes, or what a check kernel is told and counts (struct kh_as2_check). */
struct kh_as2_cell {
   struct kh_as2_cells *page;         /* NULL: none */
   uint32_t index;
};
#define KH_AS2_CELL 64u

struct kh_as2_check {
   uint32_t count, slots;             /* instances; entries in the table */
   uint32_t empty[2];                 /* the empty structure's resource ID */
   uint32_t bad;                      /* the GPU: instances made neutral that were not inactive */
};

/* What an update compares: a digest of every geometry's words, so that a
 * structure of 65,536 geometries takes no more of the helper than one of one. */
struct kh_as2_shape {
   uint32_t flags, count;
   uint8_t geometries[32];
};

/* Bottom structures, a reference to each. Either a table's: every structure
 * that was ever in it, only added to. Or a top structure's children, shared
 * with its clones: empty until the build's commit completes, then those the
 * build took (struct kh_as2_taken). */
struct kh_as2_set {
   _Atomic uint32_t refs;
   uint32_t count, room;              /* as2->lock */
   struct kh_as2_member {
      struct kh_obj *obj;
      uint32_t slot;                  /* its entry in the table */
   } *members;
   struct kh_as2_set *all;            /* children: when the GPU's word is not to be had, the table's */
};

/* A build of a top structure whose commit has not completed: which of the
 * table's structures it took is known to the GPU's bitmap alone. The commit's
 * completion makes children of it before the commit counts as completed, so
 * that no moment is between the pin of the commit in flight and the child's.
 * No references: the build's grave has the table's set, the structure (or
 * the grave of what it was) the children, and both graves wait for this
 * commit. A close that waits no longer drops these first. */
struct kh_as2_taken {
   struct kh_as2_taken *next;
   uint64_t commit_no;
   struct kh_as2_set *children;
   struct kh_as2_set *table;
   uint32_t count;                    /* of the table's members, those there were at the build */
   uint32_t slots;                    /* bits */
   _Atomic uint32_t *bits;            /* by slot; the helper's memory, but a guest's shader may write it */
};

struct kh_as2 {
   _Atomic uint32_t refs;             /* the id's until its grave is reaped, and the sets' */
   uint64_t token;
   uint32_t slot;                     /* token's low bits: the entry in the table */
   /* what the encode threads made of it so far (as2->lock) */
   uint32_t role;                     /* KOSM_AS2_*, GENERIC until the first build or copy */
   bool built, destroyed;
   struct kh_as2_shape shape;         /* of the last build */
   struct kh_as2_set *children;       /* a top structure's */
   struct kh_as2_cell size;           /* its present contents compacted, 0 until the GPU wrote it */
   /* the live bottom structures in the order they became so */
   struct kh_obj *live_prev, *live_next;
   uint64_t live_no;                  /* 0: not among them */
};

/* Memory of the helper's own a queue's builds use, again and again. */
struct kh_as2_page {
   struct kh_as2_page *next;
   void *buffer;
   uint8_t *ptr;
   uint64_t gpu, size;
   uint64_t last;                     /* the last commit that used it */
   _Atomic bool table;                /* the queue's present table lies in it */
   bool bits;                         /* child bitmaps of commit last: for nothing else in it */
};

/* A table as the check kernel reads it: {token, resource ID} by slot, 0 where
 * there is none. Written by the CPU alone. Structures that come to life are
 * added to it (their slots are empty in it), and a structure withdrawn makes
 * the queue's next commit begin a new one: so one commit has one. */
struct kh_as2_table {
   struct kh_as2_page *page;          /* NULL: none */
   uint32_t slots;                    /* entries */
   uint64_t live_no;                  /* the last structure in it */
   struct kh_as2_set *set;
   bool stale;                        /* has one withdrawn since */
};

/* Bytes of child bitmaps in one commit, before its further builds share one:
 * what a completion reads has a bound, however many builds a guest writes. */
#define KH_AS2_BITS_MOST (1ull << 20)

/* Where the child bitmaps of the commit being encoded go (encode thread). */
struct kh_as2_bits {
   uint64_t commit_no;                /* 0: none yet */
   struct kh_as2_page *page;          /* of that commit, so it is there */
   uint64_t used;                     /* bytes of the page */
   uint64_t total;                    /* of the commit's */
   struct kh_as2_taken *shared;       /* with the one at used: of all builds from now on, or NULL */
};

struct kh_as2_queue {
   bool attached;                     /* as2->residency is on the Metal queue */
   bool encoding;                     /* a commit with KOSM_COMMIT_AS (as2->lock) */
   struct kh_as2_table table;         /* as2->lock */
   struct kh_as2_page *pages;         /* encode thread */
   struct kh_as2_bits bits;
   uint64_t bytes;                    /* of them */
   uint64_t used;                     /* the last commit that took one */
   void *arguments, *no_arguments;    /* id<MTL4ArgumentTable> */
};

/* A context's, from its first CREATE_AS2 on. The lock is held for no wait. */
struct kh_as2_ctx {
   pthread_mutex_t lock;
   void *residency;                   /* the helper's memory for builds, the empty structure */
   void *empty;                       /* retained */
   uint64_t slots[KOSM_AS2_STRUCTURES_MOST / 64]; /* ring thread: taken, until the storage goes */
   uint32_t slots_taken;
   struct kh_obj *live_first, *live_last;
   uint64_t live_no;                  /* counts them */
   struct kh_as2_cells *cells;
   uint32_t bad_builds;               /* ring thread: with instances the check refused */
   struct kh_as2_queue q[KOSM_MAX_QUEUES];
};

/* What a build or copy put in the place of, the cell of a build's check and
 * the set of the table it was checked against: let go of like an object the
 * guest destroyed. */
struct kh_as2_grave {
   struct kh_as2_set *set, *table;
   struct kh_as2_cell size, check;
};

struct kh_batch {
   void *cmds[16];
   uint32_t count;
   void *allocator;
   double gpu_start, gpu_end;         /* completed prefixes of this commit */
   uint32_t encoders;                 /* begun since the last part was submitted */
   uint32_t geometries;               /* of RT v2 builds in this commit */
   bool as;                           /* KOSM_COMMIT_AS */
};

/* One object; immutable once published in the table (atomic pointer), freed
 * only after every commit read before its DESTROY completed. */
struct kh_obj {
   uint32_t kind;
   uint32_t id;
   _Atomic uint32_t state;            /* enum kh_obj_state: 0 (READY) by default */
   _Atomic uint32_t async_refs;       /* 0 for sync objects; >= 1 for library/fn/pipeline */
   void *mtl;                         /* retained Metal object, or NULL */
   struct kosm_host_pipeline *pl;      /* pipelines */
   uint32_t fn_type;                  /* functions: KH_FN_*, 0 with no library */
   /* textures */
   uint32_t width, height, depth, layers;
   uint16_t format;
   uint8_t type, levels, samples, is_view, from_region, resident;
   bool multi_draw;                   /* a pipeline S_MULTI_DRAW may use, whole or one by one */
   bool mesh;                         /* a pipeline of CREATE_MESH_PIPELINE */
   /* a render pipeline's attachment formats, which a pass must have (pass_fits) */
   bool bare;                         /* a render pipeline that names no attachment */
   bool ds_fixed;                     /* depth and stencil too: Metal's classic vertex pipelines */
   uint16_t color_format[KOSM_MAX_COLOR];
   uint16_t depth_format, stencil_format;
   bool target;                       /* a texture Metal draws into */
   /* a 2D or 2D-array view of a 3D texture: Metal makes no such
    * view, so mtl is the 3D texture itself and the view's slice s is its
    * depth plane plane_base + s at level level_base + level (as on the PVG
    * path, bridge/pvg/mtl_heap.c) */
   uint8_t planes, level_base;
   uint32_t plane_base;
   uint32_t root_tex_id;              /* underlying parent texture id (views & textures) */
   uint64_t gpu_resource_id;          /* cached MTLResourceID._impl (textures, views, AS) */
   /* argument tables */
   uint32_t max_buffers;
   uint32_t max_textures;
   const struct kh_arg_table_imps *arg_imps;
   /* heaps and buffers */
   uint64_t gpu, size;
   /* So many hold it, the table among them: 0 for an object only the table has.
    * What lies in it holds it (`under`), a tile that is mapped, a sparse buffer. A
    * guest can add to it as often as it has commits, so it has 64 bits. */
   uint64_t holds;
   struct kh_obj *under;              /* held: the heap this is placed in, the buffer
                                         this texture lies over, the texture this is a
                                         view of, or a tiled texture's twin */
   bool sparse_backing;               /* a heap of kind KOSM_HEAP_SPARSE_BACKING */
   struct kh_obj *sparse_heap;        /* sparse buffer's permanent backing heap */
   _Atomic uint8_t *sparse_pages;      /* allocation owned by this sparse buffer */
   struct kh_tiles *tiles;            /* a tiled buffer or texture: what is behind it */
   bool tile_heap;                    /* a heap of kind KOSM_HEAP_TILES */
   bool range_heap;                   /* a heap of kind KOSM_HEAP_RANGE */
   struct kh_range *range;            /* a heap of kind KOSM_HEAP_RANGE */
   /* shared events */
   uint32_t slot;
   void *listener_ctx;
   struct kh_as *as;
   struct kh_as2 *as2;
   uint64_t as_bytes;                 /* of the context's budget, v1's too */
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
   struct kosm_host *host;            /* for async unpin after context close */
   uint32_t ctx_index;
   _Atomic uint32_t refs;             /* the table's + texture/vk pins */
   _Atomic bool buried;               /* true once queued in ctx->graves */
};

/* Something released after commits complete. */
struct kh_grave {
   struct kh_grave *next;
   uint64_t after[KOSM_MAX_QUEUES];    /* handed commit_no per queue at death */
   uint64_t pos[KOSM_MAX_QUEUES];      /* and the ring_end of the queue's last
                                         handed work (a queue signal or wait
                                         holds its event until encoded) */
   struct kh_obj *obj;
   uint64_t obj_refs;                  /* a tile heap: so many tiles left it; else 0 */
   struct kh_region *region;
   struct kh_as_children *as_children;                 /* displaced by a completed TLAS rebuild */
   struct kh_as2_grave *as2;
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
   uint64_t as_seq;                   /* KOSM_COMMIT_AS: its number in ring order over all queues; or 0 */
   uint64_t ring_end;                 /* ring position after the record */
   uint64_t value;
   uint64_t t_handed;                 /* mach time the ring thread handed it */
   union {
      struct kh_obj *event;
      struct kh_obj *sparse_buffer;
      void *wait_event;               /* retained id<MTLSharedEvent> for KOSM_OP_QUEUE_WAIT_CTX */
   };
   union {
      struct kosm_ref chunk[16];
      struct kosm_sparse_buffer_range bind;
      struct kh_tile_batch *tiles;     /* KOSM_COMMIT_TILES, the work's own */
   };
};

/* What lies behind a tiled resource (kosm_host_tiles_decode.h). */
struct kh_tile {
   struct kh_obj *heap;               /* with one of its holds, or NULL */
   uint64_t last;                     /* queue << 60 | commit_no of its last change */
};

struct kh_tiles {
   uint32_t count, mapped;
   uint32_t slices, per_slice;        /* a buffer is one slice of one level */
   uint32_t levels;                   /* that can be named: the tail counts as one */
   uint32_t first[17], width[17], height[17];
   uint8_t flags;                     /* of a texture */
   uint8_t tail;                      /* its first level in the mip tail, which `levels` ends with */
   struct kh_tile *tile;
   struct kh_obj **held;              /* each with one of its holds */
   uint32_t held_count, held_cap;
   /* a twin for the codes (KOSM_TEXTURE_CODES): which tiles of each slice's mip
    * tail are mapped, a byte each, and how many */
   uint8_t *tail_on;
   uint32_t *tail_mapped;
};

/* Which part of a mip tail a tile of it is behind is Metal's own affair, and the
 * twin's has other pages. So the twin's tail says "resident" when all tiles of the
 * slice's tail are mapped. True: they are, with this operation. Said for each
 * operation in the order of the ring, and each one brings Metal's tail to that state,
 * also when it was there already: another queue's may have come in between. */
static inline bool
kh_twin_tail(struct kh_tiles *t, const struct kosm_tile_op *op, bool map)
{
   if (!t->tail_on || op->level != t->tail)
      return map;
   uint8_t *on = t->tail_on + (uint64_t)op->slice * t->width[t->tail];
   uint32_t *mapped = &t->tail_mapped[op->slice];
   for (uint32_t x = op->x; x < op->x + op->width; x++) {
      *mapped += map - on[x];
      on[x] = map;
   }
   return *mapped == t->width[t->tail];
}

/* What a KOSM_COMMIT_TILES asks for, checked. The objects outlive the commit. */
struct kh_tile_batch {
   uint32_t count;
   struct {
      const struct kh_obj *resource;
      void *heap; /* Metal's, or NULL to take away; for a twin kh_ctx::twin_tile */
      struct kosm_tile_op op;
      uint8_t flags, tail; /* a texture's, as in struct kh_tiles */
   } ops[KOSM_TILE_OPS_MAX];
};

/* Commits that are not made of streams. */
#define KH_COMMIT_BINDS (KOSM_COMMIT_SPARSE_BUFFER | KOSM_COMMIT_TILES)

static inline void
kh_work_free(struct kh_work *w)
{
   if (w->op == KOSM_OP_COMMIT && (w->flags & KOSM_COMMIT_TILES))
      free(w->tiles);
   free(w);
}

#define KH_SHOW_BGRA8 80u             /* MTLPixelFormatBGRA8Unorm */
#define KH_SHOW_RGB10 90u
#define KH_SHOW_BGR10 94u
#define KH_SHOW_FP16 115u             /* MTLPixelFormatRGBA16Float */
#define KH_SPLIT_ENCODERS 32           /* encoders to a part of a commit (split_encoders()) */
#define KH_AHEAD 128u                 /* commits in flight a queue, at most */
#define KH_WINDOW 256u                /* completions held out of order, > AHEAD */
#define KH_PART_ALLOCATORS 32u        /* early parts in flight a queue, at most */
#define KH_ALLOCATORS (KH_AHEAD + KH_PART_ALLOCATORS)
#define KH_ALLOCATOR_IDLE 4096u       /* takes after which an unused one goes */
#define KH_BUF_CACHE 32u              /* encode-thread KH_BUFFER address cache */
#define KH_PIPE_LANE_MAX_THREADS 8u   /* max workers per async compile lane */
#define KH_PIPE_MAX_WORKERS (KH_PIPE_LANE_MAX_THREADS * 3u)
#define KH_COALESCE_DEFAULT_COMMITS 4u
#define KH_COALESCE_MAX_COMMITS 16u
#define KH_COALESCE_MAX_CMDS 32u
#define KH_COALESCE_MAX_RECORDS 8192u

enum kh_flush_reason {
   KH_FLUSH_EMPTY = 0,
   KH_FLUSH_MAX_COMMITS,
   KH_FLUSH_MAX_CMDS,
   KH_FLUSH_MAX_RECORDS,
   KH_FLUSH_EVENT_OP,
   KH_FLUSH_SPARSE,
   KH_FLUSH_SHOW_WAIT,
   KH_FLUSH_AHEAD,
   KH_FLUSH_PREFIX,
   KH_FLUSH_COMPILE_WAIT,
   KH_FLUSH_ERROR,
   KH_FLUSH_DISABLED,
   KH_FLUSH_ADAPTIVE_IDLE,
   KH_FLUSH_PART,
   KH_FLUSH_AS_TURN,
   KH_FLUSH_COUNT,
};

struct kh_buf_hit {
   uint64_t gpu;
   uint64_t size;
   uint32_t id;
};

struct kh_ctx;

struct kh_multi;                      /* kosm_host_multi.h */
struct kh_parts;

/* A command allocator, for one commit or one early part of one at a time:
 * nothing is encoded with it while the GPU still has something from it.
 * Metal allows that, but with an allocator encoded with while an earlier
 * submission from it completes, the process at times ended on an assertion of
 * Metal's when the allocator was released. */
struct kh_allocator {
   void *mtl;
   struct kh_parts *parts;            /* of the early part encoded with it */
   _Atomic bool taken;                /* by the encode thread, until Metal's feedback */
   bool used;                         /* encoded with since its reset */
   uint64_t last;                     /* q->allocator_takes when last taken */
};

struct kh_feedback {
   struct kh_ctx *ctx;
   struct kh_allocator *allocator;
   struct kh_parts *parts;            /* of the batch's first commit, or NULL */
   uint32_t queue;
   uint32_t flags;
   uint32_t batch_count;              /* > 0 on batch head slot (1..KH_COALESCE_MAX_COMMITS) */
   uint64_t commit_no;
   double prefix_start, prefix_end;
};

struct kh_coalesce_entry {
   struct kh_allocator *allocator;
   struct kh_parts *parts;            /* the batch's first commit's only, or NULL */
   uint64_t commit_no;
   uint64_t ring_end;
   uint32_t flags;
   double prefix_start, prefix_end;
};

struct kh_coalesce {
   void *cmds[KH_COALESCE_MAX_CMDS];
   uint32_t cmd_count;
   uint32_t cb_cursor;                /* next disjoint q->cmdbuf[] slot */
   bool encoding;                     /* true inside kh_encode_commit_coalesced */
   struct kh_coalesce_entry commits[KH_COALESCE_MAX_COMMITS];
   uint32_t commit_count;
   uint64_t stream_records;
};

/* Splits a pending barrier at an encoder that has the stages mine, of all the
 * stages any encoder has. *before keeps those that wait here, *later gets
 * those only a later encoder has, which must still wait for *after. */
static inline void
kh_barrier_split(uint32_t *after, uint32_t *before, uint32_t *later,
                 uint32_t all, uint32_t mine)
{
   *after &= all;
   *later = *after ? *before & all & ~mine : 0;
   *before &= mine;
}

/* What an encoder that has the stages mine takes of its queue's pending
 * barrier, at its begin; the rest stays pending. all: every stage there is,
 * or 0 to give the first encoder the whole barrier as it was written. False
 * when there is nothing to order here. */
static inline bool
kh_pend_split(uint32_t *pend_after, uint32_t *pend_before, uint32_t all, uint32_t mine,
              uint32_t *after, uint32_t *before)
{
   uint32_t later = 0;
   *after = *pend_after;
   *before = *pend_before;
   if (all)
      kh_barrier_split(after, before, &later, all, mine);
   *pend_after = later ? *after : 0;
   *pend_before = later;
   return *after && *before;
}

struct kh_queue {
   struct kh_ctx *ctx;
   uint32_t index;
   void *mtl_queue;
   void *show_event;                  /* id<MTLSharedEvent> signaled per commit (SHOW_WAIT / QUEUE_WAIT_CTX) */
   _Atomic uint64_t show_wait_max;    /* highest commit_no handed to show_wait / queue_wait_ctx */
   uint64_t show_signaled;            /* encode thread: highest value signaled on show_event */
   uint64_t show_cpu_signaled;        /* highest value CPU-signaled on show_event */
   pthread_t thread;
   _Atomic mach_port_t thread_port;
   bool thread_started;
   pthread_mutex_t lock;
   pthread_cond_t cond;
   struct kh_work *head, *tail;
   _Atomic bool stop;
   /* ring thread (or kvk-decode for Split-ICD contexts) */
   _Atomic uint64_t handed;           /* last commit_no handed */
   /* encode thread -> ring thread adaptive coalescing visibility */
   _Atomic uint64_t submitted_seq;    /* highest commit_no submitted to Metal */
   /* encode thread only */
   struct kh_allocator alloc[KH_ALLOCATORS]; /* the first alloc_count are there */
   uint32_t alloc_count;
   uint64_t allocator_takes;
   struct kh_allocator *cur_alloc;    /* the one being encoded with */
   _Atomic uint32_t parts_out;        /* early parts in flight */
   void *cmdbuf[KH_COALESCE_MAX_CMDS];
   const struct kh_cmdbuf_imps *cmdbuf_imps[KH_COALESCE_MAX_CMDS];
   struct kh_coalesce coalesce;
   struct kh_parts *parts;            /* of the commit being encoded, from its first one on */
   void *rp_desc;                     /* reusable MTL4RenderPassDescriptor */
   struct kh_buf_hit buf_hit[KH_BUF_CACHE];
   uint32_t buf_hit_next;
   struct kh_multi *multi;            /* from the first S_MULTI_PREPARE on */
   bool multi_late;                   /* the last completion frees it (under ctx->compl_lock) */
   bool pending_event_wait;           /* queue wait preceding a synchronous AS build */
   /* kh_x_before_wait(): an empty command buffer, and what it is made with, by turns */
   void *empty_cb, *empty_alloc[2], *empty_opts[2];
   uint64_t empty_last[2];            /* the queue's last commit before its last use */
   uint32_t empty_uses, empty_turn;
   uint64_t empty_seq;                /* the last commit that has one behind it */
   /* late barriers: an encoder's last barrierAfterStages, moved to the next
    * encoders of this queue that have its stages as barrierAfterQueueStages */
   uint32_t pend_after, pend_before;
   /* completion (Metal's feedback thread, under ctx->compl_lock) */
   pthread_cond_t done_cond;          /* signaled under ctx->compl_lock when done_upto moves or refused */
   bool done_waiting;                 /* encode thread waiting on done_cond (under ctx->compl_lock) */
   uint64_t done_upto;
   uint8_t done[KH_WINDOW];
   uint8_t done_flags[KH_WINDOW];
   uint32_t done_error[KH_WINDOW];
   uint64_t done_start[KH_WINDOW], done_end[KH_WINDOW];
   struct kh_late_done *late, *late_tail; /* skipped commits past the window, in order */
   struct kh_feedback fb[KH_WINDOW];  /* fixed per-in-flight feedback slots (commit_no % KH_WINDOW) */
   struct kh_as2_taken *taken, **taken_tail; /* RT v2 builds of commits not completed (ctx->compl_lock) */
};

/* A commit given up more than KH_WINDOW past the queue's last completed one. */
struct kh_late_done {
   struct kh_late_done *next;
   uint64_t commit_no;
   uint32_t flags, error;
};

struct kh_buf_range {
   uint64_t gpu;
   uint64_t size;
   uint64_t max_end;                  /* max(gpu + size) over bufs[0..i] */
   struct kh_obj *obj;
};

/* Private until done. The worker takes jobs in FIFO order under its lock
 * (queued), the ring keeps a separate FIFO per context (next). Only the
 * ring touches free_seq and superseded. No guest ring pointers survive
 * the drain that queued this copy of K_REGION_NEW. */
struct kh_map_job {
   struct kh_map_job *queued, *next;
   struct kh_ctx *ctx;
   struct kosm_k_region_new rn;
   struct kh_region *region;
   uint32_t free_seq;
   bool superseded;
   uint32_t status;
   _Atomic bool done;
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
   uint32_t tiles_total;              /* of its live tiled resources */
   bool tiles_ready;                  /* kh_x_tiles_own() is in the residency set */
   void *twin_tile;                   /* a heap of one tile, behind all twins (KOSM_TEXTURE_CODES) */
   uint64_t range_buffer_bytes_made;
   /* kh_ensure_nothing(): from the first queue or argument table on */
   void *no_table, *nothing;
   uint64_t nothing_gpu;
   uint64_t as_bytes;                 /* ring thread, then closer: of structures not released */
   _Atomic(struct kh_as2_ctx *) as2;
   /* Commits with KOSM_COMMIT_AS are encoded in ring order, over all queues:
    * the helper's account of the structures moves on as they are encoded.
    * An encode thread waits for its turn, never for the GPU, and gives it back
    * once the commit is encoded or given up (kh_as_turn, kh_as_turn_over). */
   uint64_t as_seq;                   /* ring thread: the last number given */
   pthread_mutex_t as_lock;           /* a leaf */
   pthread_cond_t as_cond;
   uint64_t as_encoded;               /* as_lock: all up to it are encoded or given up */
   _Atomic uint64_t commits_made;
   _Atomic uint64_t render_passes_made;
   _Atomic uint64_t encode_ns_total;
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
   _Atomic uint32_t regions_hi;          /* highest published buffer region id + 1 */
   uint32_t pending_free_seq;         /* highest free_seq answered */
   uint32_t announced_free_seq;       /* highest free_seq K_REGION_FREE named */
   struct kh_map_job *maps, *maps_tail; /* ring thread until detach, then closer */

   uint64_t head_seen;                /* ring_head read in this pass */
   uint64_t tail;                     /* ring thread: our read position */
   uint64_t decoded_tail;             /* compl_lock: tail published to hdr->ring_tail */
   _Atomic bool refused;
   bool decoding;                     /* ring thread: currently inside ctx_decode */
   uint32_t pass_extra;               /* ring thread: what this pass's records cost beyond
                                         their number, so that other contexts get their turn */
   bool residency_dirty;
   bool values_dirty;                 /* ring thread: value_write() pending KOSM_WAIT_VALUE IRQ */
   /* ring thread only: consecutive KOSM_OP_COMMIT staging for one queue */
   struct kh_work *staged_head, *staged_tail;
   uint32_t staged_queue, staged_count, staged_cmds;
   /* Close (kosm_host_close.h). After detach the closer thread owns the
    * context, but a reopen may still mark it gone under compl_lock while
    * holding ctx_lock. Metal's completions still come until the
    * commits are done. gone: from here on no completion, encode thread or
    * event listener writes the block or the kernel's lines (set under
    * compl_lock before the block goes, and at a reopen, whose new context
    * has the same kernel lines). callbacks: kh_commit_done calls inside, so
    * the closer frees nothing a completion still reads. */
   _Atomic bool gone;
   _Atomic uint32_t callbacks;
   uint64_t close_begin;              /* when the ring thread let go of it */
   uint64_t close_deadline;           /* the wait for its commits ends here */
   uint64_t close_left;               /* commits outstanding at the last look */
   uint64_t close_parts;              /* and parts_done */
   bool close_keep;                   /* the host stops while its commits run */
   _Atomic uint64_t parts_done;       /* early parts of commits that ended */
   struct kh_ctx *close_next;         /* the closer's list, or the ring thread's deferred one */
   void *residency;
   struct kh_queue q[KOSM_MAX_QUEUES];

   pthread_mutex_t compl_lock;        /* completions, consumed, graves, pipe_jobs */
   _Atomic bool has_graves;           /* true while graves != NULL (updated under compl_lock) */
   _Atomic uint64_t reap_seq;         /* bumped under compl_lock on bury / done_upto / encoded_pos */
   uint64_t reap_seen;                /* ring thread: reap_seq at last kh_reap() scan */
   bool reap_more;                    /* ring thread: budget hit with ready graves left */
   struct kh_grave *graves;
   struct kh_grave **graves_tail;     /* the last grave's next (NULL: &graves) */
   pthread_mutex_t compile_lock;      /* async library/function/pipeline waiters */
   pthread_cond_t compile_cond;
   _Atomic uint32_t pending_compiles; /* in-flight async compile jobs for this ctx */
   _Atomic uint32_t large_groups;     /* dispatches skipped for their group's size */
   struct kh_pipe_job *pipe_jobs_head, *pipe_jobs_tail; /* under compl_lock, ordered by ring_pos */
   pthread_rwlock_t buf_lock;         /* live KH_BUFFER gpu ranges (addr_check) */
   struct kh_buf_range *bufs;
   uint32_t buf_count, buf_cap;
   uint64_t encoded_pos[KOSM_MAX_QUEUES]; /* ring_end of last encoded work */
   uint64_t pending_pos[KOSM_MAX_QUEUES]; /* ring_end of last handed work */

   /* what a refusal or a failed view line says (ring thread) */
   char what[256];                    /* the record's key fields */
   char why[160];                     /* the check that failed */
   uint32_t view_lines;               /* failed-view lines written */

   /* Split-ICD Vulkan executor (kosm_host_vk.c) */
   _Atomic bool is_vk_split;
   uint64_t vk_woken_head;
   uint64_t vk_unpin_seen;
   struct kh_vk_ctx *vk;
};

/* The ring thread's priority (kosm_host_ring.c, raise_follow); ring thread
 * only except published, which tests read. */
enum { KH_RAISE_OFF, KH_RAISE_UP, KH_RAISE_DOWN, KH_RAISE_RT };
struct kh_raise {
   int mode;                           /* the switch's value applied */
   int state;                          /* KH_RAISE_* */
   _Atomic int published;              /* state, for other threads */
   int started_pri, task_pri;          /* as started; at importance 0 */
   bool touched;                       /* a policy was set: the class is gone */
   uint64_t win_begin, win_slept;      /* the window, and its time asleep */
   uint64_t logged_ns, changes, raises, lowers;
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
   struct kh_raise raise;
   _Atomic bool stop;
   int kick_pipe[2];
   struct kh_ctx *ctx[KOSM_MAX_CONTEXTS]; /* written by the ring thread under
                                            ctx_lock; read elsewhere under it */
   uint32_t open[KOSM_MAX_CONTEXTS];      /* ring thread: indices of ctx[] set */
   uint32_t open_serial[KOSM_MAX_CONTEXTS]; /* last open, even if refused (ring thread) */
   struct kh_ctx *closing[KOSM_MAX_CONTEXTS]; /* owns this index's close answer (ctx_lock) */
   uint32_t nopen;
   pthread_mutex_t ctx_lock;
   uint32_t decode_depth;                /* ring thread: active ctx_decode nesting depth */
   struct kh_ctx *deferred;              /* ring thread: closed in a nested drain of
                                            a context being decoded, handed on after it */
   struct {                              /* the closer thread (kosm_host_close.h) */
      pthread_t thread;
      bool started, stop;
      pthread_mutex_t lock;
      pthread_cond_t cond;
      struct kh_ctx *head, **tail;        /* handed, not yet taken */
   } closer;
   struct kh_mapper *mapper;          /* NULL unless explicitly enabled */
   struct kh_pipe_async *pipe_async;  /* async library/function/pipeline worker pool */
   struct kh_vk_host *vk;             /* native macOS KosmicKrisp Split-ICD host */
   _Atomic uint64_t vk_unpin_seq;     /* bumped whenever a VK region pin drops */
   struct {
      pthread_mutex_t lock;
      bool active;
      uint32_t waiters;
      uint32_t nthreads;
      pthread_t threads[KH_PIPE_MAX_WORKERS];
      pthread_override_t ov[KH_PIPE_MAX_WORKERS];
      _Atomic uint64_t boosts;
   } pipe_boost;
   _Atomic bool encode_qos_logged;
   pthread_mutex_t clock_lock;        /* serializes kosm_host_set_clock updates */
   uint64_t as_generation;            /* ring thread: latest issued AS generation, v1's and v2's:
                                         no token of one is ever the other's */
   struct kosm_rt_caps rt;            /* as in the device page; bytes 0 without RT v2 */
   void *as2_empty;                   /* a bottom structure without primitives */
   pthread_mutex_t irq_lock;
   uint64_t next_mem_ns, next_gpu_ns;
   uint16_t gpu_sample_seq;
   uint64_t mem_last;                    /* allocated_bytes last written */
   struct {
      _Atomic uint64_t passes, sleeps, doorbells, records, kernel_records,
         stream_records, commits, completed, irqs, irqs_coalesced, refused,
         refusals;
      _Atomic uint64_t coalesce_commits, coalesce_submits,
         coalesce_max_batch, coalesce_max_cmds;
      _Atomic uint64_t coalesce_flush[KH_FLUSH_COUNT];
      _Atomic uint64_t parts;         /* submitted before their commit's last */
      _Atomic uint64_t adaptive_flush_idle, adaptive_coalesced_batches,
         adaptive_max_batch;
      _Atomic uint64_t rp_total, rp_merged;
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
   bool own_zero_copy;                   /* zero-copy IOSurface backing enabled */
   kosm_host_surface_alloc_fn own_surface_alloc;
   void *own_surface_alloc_user;
   uint32_t own_mode_w[KOSM_MODES_MOST];
   uint32_t own_mode_h[KOSM_MODES_MOST];
   uint32_t own_mode_count;
   uint32_t own_last_show_w;
   uint32_t own_last_show_h;
   uint32_t show_complaints;             /* ring thread: refusals logged */
   uint32_t ctx_wait_complaints;         /* ring thread: unarrived QUEUE_WAIT_CTX logged */
   _Atomic uint64_t encode_cpu_retired;  /* CPU of encode threads that ended */
   uint64_t encode_cpu_reported;         /* kosm_host_stats' last (ctx_lock) */
};

/* kosm_host_ring.c */
void kh_log(struct kosm_host *h, int level, const char *fmt, ...)
   __attribute__((format(printf, 3, 4)));
uint32_t kh_host_pcores(void);
qos_class_t kh_bg_qos(const char **name_out);
const char *kh_qos_name(qos_class_t q);
qos_class_t kh_apply_thread_qos(struct kosm_host *h, const char *who,
                                qos_class_t wanted, int *rc_out);
bool kh_pipe_boost_enter(struct kosm_host *h);
void kh_pipe_boost_leave(struct kosm_host *h);
void kh_refuse(struct kh_ctx *c, uint32_t err, uint64_t pos, uint32_t op);
/* the same with the record's fields and the failed check given */
void kh_refuse_text(struct kh_ctx *c, uint32_t err, uint64_t pos, uint32_t op,
                    const char *what, const char *why);
/* the ring thread's refusal of a ring record: says its key fields too */
void kh_refuse_rec(struct kh_ctx *c, uint32_t err, uint64_t pos,
                   const uint32_t *rec, uint32_t words);
/* a handed commit that is not run (refused context): completed at once,
 * so the queue's done_upto reaches what was handed and graves go */
void kh_commit_passed(struct kh_queue *q, uint64_t commit_no);
void kh_commit_skipped(struct kh_queue *q, const struct kh_work *w);
void kh_mark_encoded(struct kh_ctx *c, struct kh_queue *q, uint64_t ring_end);
void kh_values_bumped(struct kh_ctx *c);
/* the turn of a commit with KOSM_COMMIT_AS; false when the context is refused
 * or closes. Submits what the queue has coalesced before it sleeps. */
bool kh_as_turn(struct kh_queue *q, uint64_t as_seq);
/* it is encoded, or never will be: once more does no harm, 0 is nothing */
void kh_as_turn_over(struct kh_ctx *c, uint64_t as_seq);
/* after refused or stop: who waits for a turn looks again */
void kh_as_turn_wake(struct kh_ctx *c);
uint64_t kh_now_ns(void);
void kh_raise_irq(struct kosm_host *h);
void kh_maybe_irq_index(struct kosm_host *h, uint32_t index, uint32_t bits);
void kh_maybe_irq(struct kh_ctx *c, uint32_t bits);
bool kh_ensure_residency(struct kh_ctx *c);
bool kh_ensure_nothing(struct kh_ctx *c);
bool kh_queue_start(struct kh_ctx *c, uint32_t index);
void *kh_acquire_wait_event(struct kosm_host *h, uint32_t prod_ctx,
                            uint32_t prod_queue, uint32_t prod_serial,
                            uint64_t commit_no, bool is_show,
                            uint64_t seq_or_ctx);
bool kh_update_consumed_locked(struct kh_ctx *c);

/* the record dump (kosm_host_dump.h), kosm_host_ring.c */
bool kh_dump_on(void);
void kh_dump(uint32_t type, uint32_t ctx, uint32_t region, uint64_t where,
             const void *bytes, uint32_t len);

/* kosm_host_decode.c */
/* GUESTHOUSE_KOSM_CLOSE_INLINE=1 (or its switch file): the ring thread
 * closes a context itself, as before the closer thread */
bool kh_close_inline(void);
/* GUESTHOUSE_KOSM_RAISE (or GUESTHOUSE_KOSM_RING_QOS): 1 default bounded
 * timeshare 63, 2 RT, 0 off. */
int kh_ring_qos(void);
struct kh_obj *kh_obj_get(struct kh_ctx *c, uint32_t id, uint32_t kind);
struct kh_region *kh_region_get(struct kh_ctx *c, uint32_t id);
/* a context ring record (already copied, words checked): 0 or KOSM_ERR_* */
uint32_t kh_decode_ring(struct kh_ctx *c, const uint32_t *rec, uint32_t words,
                        uint64_t pos);
void kh_region_new(struct kh_ctx *c, const struct kosm_k_region_new *r);
void kh_region_free(struct kh_ctx *c, const struct kosm_k_region_free *r);
void kh_mapper_start(struct kosm_host *h);
void kh_mapper_stop(struct kosm_host *h);
bool kh_maps_finish(struct kh_ctx *c, bool publish);
void kh_pipe_async_start(struct kosm_host *h);
void kh_pipe_async_stop(struct kosm_host *h);
void kh_ctx_compile_wake(struct kh_ctx *c);
uint64_t kh_pipe_job_pos(const struct kh_pipe_job *j);
bool kh_obj_wait_slow(struct kh_ctx *c, struct kh_obj *o);
extern uint32_t kh_pipe_async_test_hold_ms;
/* The bytes of libraries that wait for the pipeline workers, each a copy of up
 * to 256 MiB: at most this many over all contexts, and always one library. A
 * guest writes the few words of a CREATE_LIBRARY far faster than Metal takes
 * what they name. */
#define KH_PIPE_BLOBS_MOST (512ull << 20)
/* How many bytes that is now, and the libraries the workers made (fuzz harness). */
uint64_t kh_pipe_blob_bytes(struct kosm_host *h, uint64_t *jobs);

static inline bool
kh_obj_wait(struct kh_ctx *c, struct kh_obj *o)
{
   uint32_t st = atomic_load_explicit(&o->state, memory_order_acquire);
   if (__builtin_expect(st == KH_OBJ_READY, 1))
      return true;
   if (st == KH_OBJ_FAILED)
      return false;
   return kh_obj_wait_slow(c, o);
}
void kh_obj_release(struct kh_obj *o);
void kh_region_release(struct kh_ctx *c, struct kh_region *r);
void kh_ctx_release_all(struct kh_ctx *c);
/* the fuzz harness's: encode commits, never commit them (default false) */
extern bool kh_no_gpu;
/* an encode thread's commit */
void kh_encode_commit(struct kh_queue *q, struct kh_work *w);
void kh_encode_commit_coalesced(struct kh_queue *q, struct kh_work *w);
void kh_coalesce_flush(struct kh_queue *q, enum kh_flush_reason reason);
void kh_coalesce_skip_all(struct kh_queue *q);
void kh_staged_flush(struct kh_ctx *c);
int kh_coalesce_config_mode(void);
uint32_t kh_adaptive_coalesce_target(int config_mode, uint64_t in_flight,
                                     bool is_vk_split, bool sem_chained);
uint32_t kh_queue_coalesce_target(const struct kh_queue *q,
                                  bool *adaptive_idle_out);
uint32_t kh_commit_coalesce_max(void);
bool kh_rp_merge_enabled(void);
bool kh_imp_cache_enabled(void);
/* how many commits a queue's encode thread may be ahead of Metal's
 * completions (1..KH_AHEAD) */
uint32_t kh_ahead(void);
void kh_bury(struct kh_ctx *c, struct kh_obj *o, struct kh_region *r,
             uint32_t free_seq);
void kh_reap_budget(struct kh_ctx *c, uint32_t max_graves, uint32_t max_regions);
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
/* What Metal does with a format in a colour attachment. The same on every GPU
 * with Metal 4 (family Apple7 on): Apple's Metal feature set tables give each
 * uncompressed colour format as a target, multisampled too, and each that is
 * not of integers blending. "pipeline-formats" of the fuzz harness asks the
 * Mac's Metal. */
static inline bool
kh_format_renderable(const struct kh_format *f)
{
   return f && f->bytes && f->cls <= KH_FMT_SINT;
}
static inline bool
kh_format_blendable(const struct kh_format *f)
{
   return kh_format_renderable(f) && f->cls == KH_FMT_FLOAT;
}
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
 * a reason. When zero-copy IOSurface backing is active for the surface,
 * *iosurface_out receives a retained IOSurfaceRef (+1) and the returned buffer
 * wraps the IOSurface's base address with own_unref lifetime. */
void *kh_own_region_open(struct kosm_host *h,
                         const struct kosm_k_region_new *rec,
                         void **iosurface_out, char *why, size_t why_len);
void *kh_own_region_buffer(struct kosm_host *h,
                           const struct kosm_k_region_new *rec, char *why,
                           size_t why_len);
void kh_own_note_modes(struct kosm_host *h, const uint64_t *modes,
                       uint32_t count);
void kh_own_note_show_size(struct kosm_host *h, uint32_t width,
                           uint32_t height);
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
bool kh_x_is_target(void *texture); /* MTLTextureUsageRenderTarget */
bool kh_x_is_format_view(void *texture); /* made with MTLTextureUsagePixelFormatView */
/* A table for stages the guest gave none, and what an empty binding of any
 * table leads to: memory of the context's own, zero at first; *buffer is the
 * caller's to release. */
void *kh_x_no_table(void *device, void **buffer, uint64_t *gpu);
/* Every binding of a new table to that. */
void kh_x_table_empty(void *table, uint32_t buffers, uint32_t textures, uint64_t gpu);
uint32_t kh_x_function_type(void *library, const char *name);
#define KH_FN_VERTEX   1u  /* MTLFunctionType */
#define KH_FN_FRAGMENT 2u
#define KH_FN_KERNEL   3u
#define KH_FN_MESH     7u
#define KH_FN_OBJECT   8u
void kh_x_depth_store(void *encoder, uint32_t action);
void kh_x_stencil_store(void *encoder, uint32_t action);
void kh_x_rp_desc_reset(void *descriptor, uint32_t color_mask, bool has_depth,
                        bool has_stencil, bool has_vis, bool has_positions);
void *kh_x_listen(void *shared_event, void *ctx_slot_target);
void kh_x_notify(void *listener, void *shared_event, uint64_t value);
void kh_x_unlisten(void *listener);
void kh_x_signal_event_cpu(void *shared_event, uint64_t value);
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
/* tiled resources (kosm_host_tiles.h) */
bool kh_x_tiles_supported(void *device);
void *kh_x_new_tile_heap(void *device, uint64_t size);
extern uint32_t kh_x_tile_heap_test_fail; /* tests: so many get no memory */
void *kh_x_new_tiled_buffer(void *device, uint64_t size);
/* With KOSM_TEXTURE_BLOCKS and KOSM_TEXTURE_CODES its Metal pages are quarters of a tile. */
void *kh_x_new_tiled_texture(void *device, const struct kosm_create_texture *t, uint64_t *layout);
bool kh_x_tiles_own(void *device, void *own[2]);
bool kh_x_tiles_commit(struct kh_queue *q, const struct kh_work *w);
void kh_x_before_wait(struct kh_queue *q);
void kh_commit_gpu_time(struct kh_ctx *c, double start, double end);
void kh_commit_done(struct kh_ctx *c, uint32_t queue, uint64_t commit_no,
                    uint32_t flags, uint32_t error, double start, double end);
void kh_commit_complete(struct kh_ctx *c, uint32_t queue, uint64_t commit_no,
                        uint32_t flags, uint32_t error, double start, double end,
                        double gpu_start, double gpu_end);
void kh_commit_complete_batch(struct kh_ctx *c, uint32_t queue, uint64_t first_no,
                              uint32_t count, const uint32_t *flags,
                              const double *starts, const double *ends,
                              uint32_t error, double gpu_start, double gpu_end);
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
/* Submits the commit's work so far and waits for it. reset: all of it was
 * encoded with batch->allocator or completed before, whose memory is used again. */
bool kh_x_submit_prefix(struct kh_queue *q, struct kh_batch *batch, bool reset);
/* Waits for the submitted parts of the commit being encoded; false when the
 * context was refused meanwhile. */
bool kh_parts_wait(struct kh_queue *q);

/* Formats Metal makes views of each other between: one value for each class.
 * Metal asserts, and so ends the helper, on a view of another class. Read off
 * Metal for every pair of the formats the helper takes ("view-formats" of the
 * fuzz harness does it again); the same with and without
 * MTLTextureUsagePixelFormatView. */
static inline uint32_t
kh_view_class(const struct kh_format *f)
{
   const uint32_t mtl = f->mtl;
   if (f->cls == KH_FMT_DEPTH || f->cls == KH_FMT_STENCIL || f->cls == KH_FMT_DS)
      return 0x1000u | (mtl == 261u ? 260u : mtl); /* X32_Stencil8 of Depth32Float_Stencil8 */
   if (f->bytes)
      return f->bytes;                /* as many bytes a pixel */
   if (mtl >= 186u)                   /* ASTC: sRGB, LDR and HDR of a block size */
      return 0x2000u | (mtl - 186u) % 18u;
   if (mtl >= 170u && mtl <= 177u)    /* EAC R11, RG11: unorm and snorm, two apart */
      return 0x3000u | ((mtl - 170u) & ~3u);
   return 0x4000u | (mtl & ~1u);      /* BC, ETC2: a format and its other one */
}

/* A format without its sRGB encoding: views from one to the other need no
 * usage flag, but for ETC2_RGB8A1 (182, 183), whose do ("view-formats"). */
static inline uint32_t
kh_linear_format(uint32_t mtl)
{
   switch (mtl) {
   case 11: case 31: case 71: case 81: case 131: case 133: case 135: case 153:
   case 161: case 163: case 165: case 167: case 179: case 181: case 553: case 555:
      return mtl - 1;
   default:
      return mtl >= 186 && mtl <= 200 ? mtl + 18 : mtl; /* ASTC */
   }
}
uint32_t kh_x_snapshot_instances(struct kh_queue *q, struct kh_batch *batch, void *source,
                                 uint64_t offset, uint32_t *count, void *staging,
                                 struct kh_as_children *children, void **snapshot);
uint32_t kh_x_build_geometry(struct kh_queue *q, struct kh_batch *batch,
                             struct kh_obj *as, uint32_t shape, uint32_t count,
                             bool opaque, uint64_t input, void *instance_buffer,
                             uint64_t scratch, uint32_t scratch_bytes,
                             struct kh_as_children *children);
void *kh_x_new_as(void *device, uint64_t bytes);
uint64_t kh_x_as_allocated(void *as); /* allocatedSize */

/* Whether ray tracing is offered: RAY_QUERY, RT_RENDER, RT_V2 and
 * kosm_rt_caps all go by this one answer. setting: KK_KOSM_RAY_QUERY in the
 * helper's environment. "0" turns it off, "1" on wherever Metal has it; without
 * either (or with anything else) it is on from Apple10 on. */
static inline bool
kh_rt_policy(const char *setting, uint32_t apple_family, bool supported)
{
   if (setting && !strcmp(setting, "0"))
      return false;
   return supported && (apple_family >= 10 || (setting && !strcmp(setting, "1")));
}

/* Whether mesh pipelines, draws and ranges are offered. setting: KK_KOSM_MESH
 * in the helper's environment; only "0" turns them off. */
static inline bool
kh_mesh_policy(const char *setting)
{
   return !setting || strcmp(setting, "0");
}

/* kh_rt_policy() of this device and the environment. */
bool kh_x_rt_offered(void *device);
void kh_x_bind_as(void *table, void *scene, uint32_t binding);

/* RT v2, kosm_host_as2.h. The records' values are checked before. */
/* Exact byte spans handed to Metal for a checked geometry with primitives > 0.
 * Counts are below 2^28 and strides below 2^32, so no product passes 64 bits. */
static inline uint64_t
kh_as2_box_bytes(const struct kosm_as_geometry *g)
{
   return (uint64_t)g->primitives * g->stride;
}

static inline uint64_t
kh_as2_vertex_bytes(const struct kosm_as_geometry *g)
{
   if (g->index_type == KOSM_AS_INDEX_NONE)
      return 3ull * g->primitives * g->stride;
   return kosm_u64_get(g->input_bytes);
}

static inline uint64_t
kh_as2_data_bytes(const struct kosm_as_geometry *g)
{
   return g->primitives && g->data_bytes
             ? (uint64_t)(g->primitives - 1) * g->data_stride + g->data_bytes
             : 0;
}

/* Fills h->rt and h->as2_empty, or leaves both when Metal has no ray tracing or
 * the helper is not to offer it. */
void kh_x_as2_start(struct kosm_host *h);
/* autoreleased; instances: the address of checked ones */
void *kh_x_as2_descriptor(uint32_t type, uint32_t flags, uint32_t count,
                          const struct kosm_as_geometry *geometries, uint64_t instances);
/* structure, build and update scratch; false: Metal has none */
bool kh_x_as2_sizes(void *device, void *descriptor, uint64_t sizes[3]);
void kh_x_as2_build(void *encoder, void *descriptor, void *dst, void *refit_from,
                    uint64_t scratch, uint64_t scratch_bytes);
void kh_x_as2_copy(void *encoder, void *src, void *dst, bool compact);
struct kh_as2_ctx *kh_x_as2_ctx_new(struct kosm_host *h);
void kh_x_as2_ctx_free(struct kh_as2_ctx *a);
/* a queue's part of it goes, before its Metal queue */
void kh_x_as2_detach(struct kh_as2_ctx *a, struct kh_queue *q);
bool kh_x_as2_attach(struct kh_as2_ctx *a, struct kh_queue *q);
/* as2->lock held */
bool kh_x_as2_cell_new(struct kosm_host *h, struct kh_as2_ctx *a, struct kh_as2_cell *cell);
void kh_x_as2_cell_free(struct kh_as2_ctx *a, struct kh_as2_cell *cell);
void *kh_x_as2_cell_ptr(const struct kh_as2_cell *cell);
/* takes the lock itself */
struct kh_as2_page *kh_x_as2_page_new(struct kh_as2_ctx *a, struct kh_queue *q, uint64_t bytes);
void kh_x_as2_page_free(struct kh_as2_ctx *a, struct kh_as2_page *page);
/* Reads each of count instances once, writes them checked to out and sets the
 * bits of the slots it took. again: the GPU may still use out. */
void kh_x_as2_check(struct kh_as2_queue *aq, void *encoder, const struct kh_as2_cell *cell,
                    uint32_t count, uint64_t instances, uint64_t out, uint64_t table, uint64_t taken,
                    bool again, void *guest_arguments);
void kh_x_as2_size(void *encoder, void *as, const struct kh_as2_cell *cell, void *dst,
                   uint64_t dst_offset);
/* kosm_host_as2_decode.h: a page of the queue's may go when unused for long */
void kh_as2_idle(struct kh_queue *q, uint64_t commit_no);
/* The completion of commits first_no.. (compl_lock held): their builds, and
 * once out of the lock and before the commits count as completed, what the
 * GPU says those took. failed: it may not have got to say it. */
struct kh_as2_taken *kh_as2_taken_out(struct kh_queue *q, uint64_t first_no, uint32_t count);
void kh_as2_children(struct kh_ctx *c, struct kh_as2_taken *list, bool failed);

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

/* Multi draws (kosm_host_multi.h), encode thread. table: the compute
 * encoder's, set again after. The records' values are checked before. */
bool kh_x_multi_supported(void *device);
uint32_t kh_multi_prepare(struct kh_queue *q, uint64_t commit_no, void *encoder, void *table,
                          uint32_t slot, const struct kosm_s_multi_prepare *r);
uint32_t kh_multi_draw(struct kh_queue *q, uint64_t commit_no, void *encoder, uint32_t slot,
                       bool draw, bool whole, bool *drawn);
void kh_multi_idle(struct kh_queue *q, uint64_t commit_no);
/* mtl_queue: NULL when the close let go of the queue before */
void kh_multi_release(struct kh_queue *q, void *mtl_queue);
/* room in the queue's indirect command buffers (tests) */
uint64_t kh_multi_commands(const struct kh_multi *m);

#endif /* KOSM_HOST_PRIV_H */
