/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: KosmicKrisp's seam (bridge/mtl_*.h) carried to the Mac
 * helper by the records of kosm_protocol.h (PROTOCOL.md beside it). The
 * objects this file declares are the guest's: most seam objects are guest
 * only, the rest carry an id the helper knows them by.
 */
#ifndef KOSM_GUEST_H
#define KOSM_GUEST_H 1

#ifdef _WIN32
#include "c11/threads.h"
typedef mtx_t pthread_mutex_t;
typedef cnd_t pthread_cond_t;
typedef thrd_t pthread_t;
static inline int pthread_mutex_init(pthread_mutex_t *m, const void *a)
{ (void)a; return mtx_init(m, mtx_plain) == thrd_success ? 0 : -1; }
static inline int pthread_mutex_destroy(pthread_mutex_t *m)
{ mtx_destroy(m); return 0; }
static inline int pthread_mutex_lock(pthread_mutex_t *m)
{ return mtx_lock(m) == thrd_success ? 0 : -1; }
static inline int pthread_mutex_unlock(pthread_mutex_t *m)
{ return mtx_unlock(m) == thrd_success ? 0 : -1; }
static inline int pthread_cond_init(pthread_cond_t *c, const void *a)
{ (void)a; return cnd_init(c) == thrd_success ? 0 : -1; }
static inline int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m)
{ return cnd_wait(c, m) == thrd_success ? 0 : -1; }
static inline int pthread_cond_broadcast(pthread_cond_t *c)
{ return cnd_broadcast(c) == thrd_success ? 0 : -1; }
static inline int pthread_join(pthread_t t, void **r)
{ (void)r; return thrd_join(t, NULL) == thrd_success ? 0 : -1; }
#else
#include <pthread.h>
#endif
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_format.h"

#include "util/hash_table.h"
#include "util/list.h"
#include "util/u_dynarray.h"
#include "util/vma.h"

#include "kosm_guest_kernel.h"
#include "kosm_guest_wsi.h"
#include "kosm_protocol.h"

#ifdef _WIN32
#include <errno.h>
#ifndef ETIME
#define ETIME ETIMEDOUT
#endif
#ifndef EPROTO
#define EPROTO EIO
#endif
#endif

/* The last event slots of a context are the kernel's, for BYPASS_GATE
 * (PROTOCOL.md 7, Mesa 406df9e2): the guest library never hands them out. */
#define KOSM_GUEST_GATE_SLOTS KOSM_GATE_SLOTS

#define LOAD_ACQ(p)     __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define STORE_REL(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define FULL_BARRIER()  __atomic_thread_fence(__ATOMIC_SEQ_CST)

enum kosm_type {
   KOSM_T_DEVICE = 1,
   KOSM_T_HEAP,
   KOSM_T_BUFFER,
   KOSM_T_TEXTURE,
   KOSM_T_SAMPLER_DESCRIPTOR,
   KOSM_T_SAMPLER,
   KOSM_T_COMPILER,
   KOSM_T_LIBRARY,
   KOSM_T_FUNCTION,
   KOSM_T_RENDER_PIPELINE_DESCRIPTOR,
   KOSM_T_PIPELINE,
   KOSM_T_RENDER_PASS_DESCRIPTOR,
   KOSM_T_STENCIL_DESCRIPTOR,
   KOSM_T_DEPTH_STENCIL_DESCRIPTOR,
   KOSM_T_DEPTH_STENCIL,
   KOSM_T_QUEUE,
   KOSM_T_COMMAND_ALLOCATOR,
   KOSM_T_COMMAND_BUFFER,
   KOSM_T_ENCODER,
   KOSM_T_ARGUMENT_TABLE_DESCRIPTOR,
   KOSM_T_ARGUMENT_TABLE,
   KOSM_T_RESIDENCY_SET,
   KOSM_T_COMMIT_OPTIONS,
   KOSM_T_SYNC,
   KOSM_T_COUNTER_HEAP,
   KOSM_T_ACCELERATION_STRUCTURE,
   KOSM_T_AS_GEO_REGION,
   KOSM_T_AS_EXTERNAL,
};

#define KOSM_OBJ_POOLED    (1u << 31)
#define KOSM_OBJ_TYPE_MASK 0x7fffffffu

/* Every handle the bridge hands out starts with this. */
struct kosm_object {
   uint32_t type;
   int refs;
   void (*destroy)(struct kosm_object *object);
};

void *kosm_object_new(size_t size, enum kosm_type type,
                     void (*destroy)(struct kosm_object *object));
bool kosm_reset_pool_enabled(void);

/* A function of the seam that Kosmodrom does not carry yet says so once, on
 * stderr, and the caller gets an error or a null object. */
#define kosm_unsupported(what)                                                  \
   do {                                                                        \
      static bool said_;                                                       \
      if (!said_) {                                                            \
         said_ = true;                                                         \
         fprintf(stderr, "kosm: %s is not carried by kosm yet (%s)\n", what,     \
                 __func__);                                                    \
      }                                                                        \
   } while (0)

extern bool kosm_debug;
#define kosm_log(...)                                                           \
   do {                                                                        \
      if (kosm_debug)                                                           \
         fprintf(stderr, "kosm: " __VA_ARGS__);                                 \
   } while (0)

struct kosm_device;
struct kosm_cmdbuf;

/* What the helper makes and names by id. Objects referenced by a command
 * buffer stream are retained in struct kosm_rec.retained until the recording
 * is dropped and every commit of it has completed. */
struct kosm_hobj {
   uint32_t id;
};

/* A region of guest memory the kernel made and the helper sees. */
struct kosm_region {
   uint32_t id, serial;
   uint32_t flags;
   uint64_t size;
   uint8_t *cpu;
   uint64_t gpu; /* 0 until the helper's slot was read */
   /* Blob regions (kosm_blob_prepare / kosm_blob_written), under mem_lock */
   uint32_t blob_writers;
   bool blob_retired;
   uint64_t blob_pos;
};

/* An arena: one region that small heaps are placed in. */
struct kosm_arena {
   struct kosm_region region;
   struct util_vma_heap vma;
   uint64_t used;
   uint64_t named_pos;
};

struct kosm_pchunk;

struct kosm_range_slab {
   struct kosm_pchunk *chunk;
   bool creating;
};

struct kosm_heap {
   struct kosm_object base;
   struct kosm_device *dev;
   struct kosm_region *region; /* NULL: private (pageless) */
   struct kosm_arena *arena;   /* NULL: a region of its own, or private */
   uint64_t offset, size;     /* in the region */
   bool is_surface;           /* a surface region (kosm_wsi.c) */
   bool is_bo_memory;         /* an imported buffer's pages (kosm_wsi.c) */
   uint64_t named_pos;        /* ring position after the last record that
                                 names its region; its free waits for it
                                 (PROTOCOL.md 3) */
   struct kosm_wsi_surface surface;
   struct kosm_region surface_region;
   struct kosm_hobj priv_buf; /* lazy Protocol 1.4 standalone private buffer */
   uint64_t priv_gpu;
   struct kosm_hobj apart;    /* a heap of tiles beside a range, for tiled resources alone */
   struct kosm_hobj range;    /* lazy 1.6 heap of kind KOSM_HEAP_RANGE: the
                                 helper's addresses for this memory, or of kind
                                 KOSM_HEAP_TILES */
   bool tiles;                /* range is of that kind */
   struct kosm_range_slab *range_slabs; /* lazy 2 MiB slabs under priv_lock */
   uint32_t range_slab_count;
};

/* A buffer of the helper's own (protocol 1.4, no guest pages) that buffers
 * bound to private memory lie in: small ones share a chunk, a large one has
 * one to itself. With KOSM_PRIVATE_PAGES it is either a 2 MiB slab shared
 * across buffers in the same range (slab == true, owned by the heap) or a
 * helper buffer over the exact pages of a crossing or larger buffer. */
struct kosm_pchunk {
   struct kosm_hobj buf;
   uint64_t gpu;
   uint64_t size;
   uint64_t used;
   bool shared;
   bool slab;
   struct util_vma_heap vma; /* shared chunks */
};

enum {
   KOSM_PRIVATE_HEAP,  /* one private buffer as large as the memory */
   KOSM_PRIVATE_OWN,   /* bytes of the buffer's own size, apart from the memory */
   KOSM_PRIVATE_PAGES, /* the memory's own pages under the buffer (1.6) */
};

struct kosm_buffer {
   struct kosm_object base;
   struct kosm_heap *heap; /* retained */
   uint64_t offset;       /* in the heap's region */
   uint64_t length;
   /* Bound to private memory: where its bytes lie on the Mac, made at the
    * first need of an address (kosm_buffer_private). Not used with
    * KOSM_PRIVATE_HEAP. */
   struct kosm_hobj sparse; /* the sparse VA itself */
   uint64_t sparse_gpu;
   struct kosm_buffer *page_map; /* optional, one uint32_t per sparse page */
   struct kosm_pchunk *priv;
   uint64_t priv_offset, priv_size;
   bool priv_creating; /* under dev->priv_lock */
};

struct kosm_texture {
   struct kosm_object base;
   struct kosm_device *dev;
   struct kosm_hobj h;
   uint32_t serial;
   uint64_t resource_id; /* 0 until read from the value slot */
   uint8_t samples;      /* no copies of multisampled textures */
   uint8_t fmt_class;    /* 0 float, 1 uint, 2 sint: how a clear
                            colour is written (PROTOCOL.md 2: raw) */
   struct kosm_object *memory; /* the heap or buffer it lies in, retained;
                                 or the parent texture of a view */
};

struct kosm_sampler {
   struct kosm_object base;
   struct kosm_device *dev;
   struct kosm_hobj h;
   uint32_t serial;
   uint64_t resource_id;
};

struct kosm_sampler_descriptor {
   struct kosm_object base;
   struct kosm_create_sampler rec;
};

/* libraries, functions, pipelines, argument tables, depth-stencil states,
 * fences, events and shared events: an id and nothing else on this side,
 * except what the kind adds. */
struct kosm_named {
   struct kosm_object base;
   struct kosm_device *dev;
   struct kosm_hobj h;
   bool multi_draw;
   uint32_t serial; /* of a compute pipeline that the helper tells of, or 0 */
};

struct kosm_counter_heap {
   struct kosm_object base;
   struct kosm_device *dev;
   struct kosm_hobj h; /* id == 0: CPU fallback (no host counter heap) */
   uint32_t count;     /* entries in the heap */
};

struct kosm_render_pipeline_descriptor {
   struct kosm_object base;
   struct kosm_create_render_pipeline rec;
   uint8_t unwritten[KOSM_MAX_COLOR]; /* channels, in MTLColorWriteMask's bits */
};

#define KOSM_ATT_DEPTH  KOSM_MAX_COLOR
#define KOSM_ATT_STENCIL (KOSM_MAX_COLOR + 1)
#define KOSM_ATTS       (KOSM_MAX_COLOR + 2)

struct kosm_pass_attachment {
   struct kosm_texture *texture, *resolve;
   uint32_t level, slice, resolve_level, resolve_slice;
   uint8_t load, store, resolve_filter;
   bool clear_set;
   bool clear_color;    /* clear_d holds KosmicKrisp's colour */
   uint32_t clear[4];
   double clear_d[4];
};

struct kosm_render_pass_descriptor {
   struct kosm_object base;
   struct kosm_pass_attachment att[KOSM_ATTS];
   uint32_t width, height, layers, samples;
   uint32_t positions;
   float position[32][2];
   struct kosm_buffer *visibility;
};

struct kosm_stencil_descriptor {
   struct kosm_object base;
   struct kosm_stencil_face face;
};

struct kosm_depth_stencil_descriptor {
   struct kosm_object base;
   struct kosm_create_depth_stencil rec;
   uint32_t faces; /* bit 0 front, bit 1 back */
};

struct kosm_argument_table_descriptor {
   struct kosm_object base;
   uint32_t max_buffers;
};

#define KOSM_TABLE_BINDINGS 31

struct kosm_table {
   struct kosm_named n;
   uint32_t max_buffers;
   uint32_t set_mask;
   uint64_t addr[KOSM_TABLE_BINDINGS];
   /* What the stream of recording `rec` of command buffer `cb` was told;
    * cb holds a reference to the table while it is set. */
   struct kosm_cmdbuf *cb;
   uint64_t rec;
   uint32_t sent_mask;
   uint64_t sent[KOSM_TABLE_BINDINGS];
};

struct kosm_feedback {
   mtl_feedback_handler_callback callback;
   void *data;
};

struct kosm_commit_options {
   struct kosm_object base;
   struct util_dynarray feedback; /* struct kosm_feedback */
};

struct kosm_sync {
   struct kosm_named n;
   uint32_t kind; /* KOSM_SYNC_* */
   uint32_t slot; /* SHARED_EVENT */
   /* SHARED_EVENT, in the slot's terms (the event's own value plus base):
    * what the slot's last event reached, the last value set here, and the
    * highest value this event was ever set or signalled to. */
   uint64_t base;
   uint64_t last_set;
   uint64_t high;
   /* As high, without signals behind a wait that nobody had answered: they may
    * never come */
   uint64_t sure;
   /* Under dev->queue_lock: last queue that queued a GPU signal on this event
    * (index + 1, 0 = none), the slot value signalled, and that queue's commit
    * number covering it (0 if preceded by an uncovered external wait). */
   uint32_t signal_queue;
   uint64_t signal_val;
   uint64_t signal_commit;
};

struct kosm_open_wait {
   struct kosm_sync *sync; /* a reference */
   uint64_t slot_value;
};

/* An event slot whose event is gone, and the highest value that event was
 * ever asked to reach: the next event in the slot starts there. */
struct kosm_free_event_slot {
   uint32_t slot;
   uint64_t high;
};

/* The backing region is first so kosm_region_free() frees both. */
struct kosm_stream_region {
   struct kosm_region base;
   struct list_head link;
   unsigned free_mask;
   int64_t idle_since_ns;
};

/* A chunk of a stream. */
struct kosm_chunk {
   struct kosm_stream_region *region;
   uint32_t offset;
};

#define KOSM_CHUNK_BYTES  (64u * 1024u)
#define KOSM_STREAM_REGION (2u * 1024u * 1024u)
#define KOSM_BLOB_REGION   (4u * 1024u * 1024u)

/* One recording of a command buffer: from its begin until it is closed
 * (the command buffer begins again, is given back or destroyed) and every
 * commit of it (a stream may be committed again) has completed. Under the
 * device's life_lock. */
struct kosm_rec {
   uint64_t no;
   uint32_t in_flight;
   bool closed;
   struct util_dynarray retained; /* void * guest objects kept until rec done */
};

struct kosm_encoder {
   struct kosm_object base;
   struct kosm_cmdbuf *cb;
   bool render;
   bool prep; /* not in the stream yet: kosm_prep_begin */
};

#define KOSM_FREE_REC_MAX          32u
#define KOSM_REC_RETAINED_MAX_CAP  (16u * 1024u)
#define KOSM_FREE_PENDING_MAX      32u
#define KOSM_PENDING_DYNARRAY_CAP  4096u

struct kosm_cmdbuf {
   struct kosm_object base;
   struct kosm_device *dev;
   struct kosm_rec *rec;     /* the open recording, or NULL */
   uint64_t rec_no;
   struct {
      void *obj;
      uint32_t gen;
   } retained_ht[64];
   uint32_t retained_gen;
   struct kosm_encoder enc_slot[2];
   bool ended, committed, failed;
   struct util_dynarray tables; /* struct kosm_table *, retained */
   /* the stream */
   struct util_dynarray chunks; /* struct kosm_chunk */
   struct kosm_ref first;
   uint8_t *at, *end;           /* in the current chunk */
   struct kosm_chunk cur;
   uint64_t last_commit_pos;    /* ring position after the last COMMIT
                                   that named its chunks */
   uint32_t records, bytes;
   /* encoder state, dropped while the same */
   struct kosm_encoder *encoder;
   uint32_t compute_used_stages;
   bool encoder_has_ts;         /* encoder wrote a hardware GPU timestamp */
   uint32_t table;              /* stream's current table id */
   uint32_t render_tables[5];   /* bound table id per render stage (bits 0..4) */
   uint32_t compute_table;      /* bound compute table id */
   uint32_t pipeline, depth_stencil;
   bool pipeline_multi_draw;
   uint32_t raster, raster_sent; /* KOSM_RASTER_ARG; sent: +1 */
   uint32_t stencil_front, stencil_back;
   bool stencil_sent, bias_sent, depth_bounds_sent;
   uint8_t fill_mode;
   uint8_t amp_count;           /* vertex amplification: layers, and each */
   uint32_t amp_ids[8];         /* one's render target array index offset */
   float bias[3];
   float depth_bounds[2];
   uint8_t viewport_count, scissor_count;
   struct kosm_viewport viewports[KOSM_MAX_VIEWPORTS];
   struct kosm_scissor scissors[KOSM_MAX_VIEWPORTS];
   uint8_t vis_mode;
   struct kosm_ref vis_result;
   uint64_t index_addr[4], index_len[4];
   uint32_t index_next;
   /* occlusion (1.3): the pass's visibility buffer, and the one the
    * device's query page names (mtl_set_visibility_result_buffer) */
   struct kosm_buffer *pass_visibility, *visibility;
   /* timestamps: where each resolved one goes, uint64_t * into a
    * region's mapping; the guest writes the commit's end time there */
   struct util_dynarray stamps;
   /* Dispatches to run before the open render encoder
    * (kosm_hoist_dispatch): they are written after the encoder ends, and
    * the jump that stands before its S_RENDER_BEGIN is turned to them. */
   struct util_dynarray hoists; /* struct kosm_hoist */
   uint32_t *hoist_jump;        /* that jump, or NULL: nothing can be hoisted */
   struct kosm_ref hoist_back;  /* the record after it */
   uint32_t hoist_table;        /* the stream's table at the jump, and */
   uint64_t hoist_addr[3];      /* what its bindings 0 to 2 were told there */
   uint32_t hoist_addr_sent;    /* a bit for each that was */
   uint32_t hoist_stamp_heap;   /* a time stamp behind the block, or 0 */
   uint32_t hoist_stamp;
   /* The encoder of kosm_prep_begin, and where it writes: the layer of the
    * block, the first layer open to new draws, the pipeline, and what binding 0
    * is instead of the table's, or 0. */
   struct kosm_encoder prep;
   uint32_t prep_layer, prep_first;
   struct kosm_named *prep_pipeline;
   struct kosm_table *prep_table;
   uint64_t prep_root;
   uint32_t extra_jumps;        /* jumps that do not end a chunk */
   uint32_t multi_slots;        /* S_MULTI_PREPARE slots used in this render encoder */
   uint32_t multi_waiting;      /* summed max_count across prepared slots in this render encoder */
   bool mesh_body;              /* between S_MESH_RANGE and S_MESH_NEXT */
   bool has_as;                 /* stream carries RT v2 AS records (KOSM_COMMIT_AS) */
   struct util_dynarray data_chunks; /* struct kosm_chunk: AS2 geometry arrays */
   struct kosm_chunk geo_cur;
   uint32_t geo_used;
   bool geo_has_cur;
};

struct kosm_hoist {
   bool is_multi;
   bool is_prep;                /* by kosm_prep_begin's encoder */
   uint16_t op;                 /* which of the three dispatch records */
   uint32_t layer;
   uint32_t table, pipeline;
   uint64_t root;               /* the table's binding 0 for this dispatch */
   uint64_t draw;               /* is_prep: its binding 2 */
   uint64_t indirect;
   uint32_t grid[3];
   uint16_t local[3];
   struct kosm_s_multi_prepare multi;
};

/* A commit waiting for the helper. */
struct kosm_pending {
   uint64_t commit_no;
   uint32_t queue;
   bool feedback, have_record;
   bool failed;                     /* a command buffer of it could not be
                                       recorded whole: not run */
   struct kosm_completion record;
   struct util_dynarray callbacks; /* struct kosm_feedback */
   struct util_dynarray recs;      /* struct kosm_rec * */
   struct util_dynarray stamps;    /* uint64_t *: its command buffers'
                                      timestamps, written when done */
};

struct kosm_queue {
   struct kosm_object base;
   struct kosm_device *dev;
   uint32_t index;
   uint64_t commit_no;              /* last given out */
   uint32_t batch_depth;            /* >0 inside kk_queue_submit_now */
   bool wake_drain;                 /* deferred drain_thread wakeup */
   /* What the queue waits for and nobody was sure to signal then: struct
    * kosm_open_wait, for the thread that submits */
   struct util_dynarray open_waits;
   bool uncovered_wait;             /* under dev->queue_lock: wait since last commit */
   struct kosm_wsi_gates gates;      /* under the device's ring_lock */
   struct util_dynarray pending;    /* struct kosm_pending *, in order */
   uint32_t pending_head;
};

struct kosm_device {
   struct kosm_object base;
   struct kosm_kernel k;
   const struct kosm_caps *caps;

   /* the context ring: producers behind ring_lock */
   pthread_mutex_t ring_lock;
   uint64_t head;              /* bytes written, published or not */
   uint32_t unpublished;
   struct util_dynarray destroys; /* ids due a DESTROY, under ring_lock */

   /* ids: under id_lock */
   pthread_mutex_t id_lock;
   uint32_t next_value_id, next_id;
   struct util_dynarray free_value_ids, free_ids;
   uint32_t serial;

   /* recordings and their objects: under life_lock */
   pthread_mutex_t life_lock;
   uint64_t next_rec;
   struct util_dynarray free_recs; /* struct kosm_rec * */

   /* memory: under mem_lock */
   pthread_mutex_t mem_lock;
   struct kosm_region **regions; /* by id */
   struct util_dynarray arenas;  /* struct kosm_arena * */
#ifdef __linux__
   bool compact_arenas;
#endif
   struct list_head partial_streams;      /* regions with available chunks */
   struct list_head idle_streams;         /* wholly free, newest first */
   struct util_dynarray returning_chunks; /* struct kosm_returning */
   struct kosm_region *blob;              /* blobs: libraries' bytes */
   uint64_t blob_used;
   struct util_dynarray returning_blobs;  /* struct kosm_returning */
   bool reclaim_pending;                  /* atomic: returning chunks/blobs or idle streams */
   uint64_t private_bytes;
   uint64_t paged_bytes; /* heaps in regions: pages of the guest's memory */
   uint32_t next_event_slot;
   struct util_dynarray free_event_slots; /* struct kosm_free_event_slot,
                                             under id_lock */
   struct util_dynarray surface_heaps; /* struct kosm_heap *, not retained */
   bool bo_memory; /* an imported buffer's pages can be a region */
   /* Buffers bound to private memory (kosm_resource.c): a heap's priv_buf
    * and range, a buffer's priv, the chunks. A lock of its own, taken before
    * ring_lock and never under it or under mem_lock. */
   pthread_mutex_t priv_lock;
   pthread_cond_t priv_cond;
   struct util_dynarray pchunks; /* struct kosm_pchunk *, the shared ones */
   bool tiled_heaps; /* kosm_tiles_enable(), atomic */
   bool tiled_resources; /* there is or was one, atomic */
   struct kosm_heap *sparse_heap;
   struct util_vma_heap sparse_pages; /* a nonzero token is byte offset + one page */
   uint64_t sparse_used;
   uint8_t private_mode; /* KOSM_PRIVATE_*: where a buffer bound to private
                            memory has its bytes (kosm_resource.c) */
   bool range_slabs;     /* 2 MiB on-demand slabs in KOSM_PRIVATE_PAGES */

   /* queues and completions: under queue_lock */
   pthread_mutex_t queue_lock;
   pthread_cond_t queue_cond;
   struct kosm_queue *queues[KOSM_MAX_QUEUES];
   struct util_dynarray free_pending; /* struct kosm_pending * */
   uint32_t feedback_in_flight;
   uint64_t compl_tail;
   uint64_t last_commit_no[KOSM_MAX_QUEUES];
   uint32_t last_queue;
   pthread_t drain;
   bool drain_on, drain_stop;

   /* the device-wide depth-stencil cache */
   pthread_mutex_t ds_lock;
   struct hash_table *ds_cache;

   uint64_t last_stamp; /* the last timestamp written, atomic */
   bool lost_said;
   uint64_t refusals_said; /* say it again from this many on, atomic */
   bool v13; /* the helper takes protocol 1.3's records */
   bool v14; /* the helper takes protocol 1.4's records */
   bool v16; /* and 1.6's heaps of kind KOSM_HEAP_RANGE */
   bool hw_timestamps; /* protocol 1.10 MTL4CounterHeap GPU timestamps */
   bool lost; /* ring writes go to scratch */
   uint32_t scratch[256];
};

struct kosm_returning {
   uint64_t pos; /* reusable when consumed reaches it */
   struct kosm_chunk chunk;
   struct kosm_region *blob;
};

/* kosm_device.c */
uint32_t kosm_new_id(struct kosm_device *dev, bool value);
uint32_t kosm_next_serial(struct kosm_device *dev);
void *kosm_ring_reserve(struct kosm_device *dev, uint32_t bytes);
void kosm_ring_commit(struct kosm_device *dev, bool publish);
uint64_t kosm_ring_write(struct kosm_device *dev, const void *rec,
                        uint32_t bytes, bool publish);
void kosm_ring_read_wait(struct kosm_device *dev, uint64_t pos);
void kosm_flush_destroys_locked(struct kosm_device *dev);
void kosm_publish_locked(struct kosm_device *dev);
void kosm_publish(struct kosm_device *dev);
bool kosm_device_ok(struct kosm_device *dev);
int kosm_wait(struct kosm_device *dev, uint32_t what, uint32_t index,
             uint64_t value, int64_t timeout_ns);
void kosm_hobj_release(struct kosm_device *dev, struct kosm_hobj *h);
bool kosm_heap_range(struct kosm_heap *heap, bool tiles);
bool kosm_heap_tiles_apart(struct kosm_heap *heap);
uint64_t kosm_heap_tile_bytes(const struct kosm_heap *heap);
/* A COMMIT of the queue that is no stream: numbered and written here. */
void kosm_queue_commit_record(struct kosm_queue *q, struct kosm_commit *rec, uint32_t bytes);
struct kosm_named *kosm_as_new(struct kosm_device *dev, uint32_t id);
void kosm_rec_release_retained(struct kosm_rec *rec);
void kosm_rec_done(struct kosm_device *dev, struct kosm_rec *rec);
void kosm_rec_complete(struct kosm_device *dev, struct kosm_rec *rec);
void kosm_device_poll(struct kosm_device *dev);
void kosm_drain_start(struct kosm_device *dev);
uint64_t kosm_region_gpu(struct kosm_device *dev, struct kosm_region *region);
struct kosm_region *kosm_region_new(struct kosm_device *dev, uint64_t size,
                                  uint32_t flags);
void kosm_region_free(struct kosm_device *dev, struct kosm_region *region);
uint64_t kosm_value_wait(struct kosm_device *dev, uint32_t id, uint32_t serial);
uint64_t kosm_value_wait_status(struct kosm_device *dev, uint32_t id,
                                uint32_t serial, uint32_t *status_out);
void kosm_release_value_id(struct kosm_device *dev, uint32_t id);
const struct kosm_rt_caps *kosm_device_rt_caps(struct kosm_device *dev);
bool kosm_device_has_rt_v2(struct kosm_device *dev);
bool kosm_device_has_rt_render(struct kosm_device *dev);
void kosm_device_wait_idle(struct kosm_device *dev);
bool kosm_query_as_sizes2(struct kosm_device *dev, uint32_t type,
                          uint32_t flags, uint32_t count,
                          const struct kosm_as_geometry *geoms,
                          uint64_t *as_size_out, uint64_t *build_scratch_out,
                          uint64_t *update_scratch_out, uint32_t *status_out);
struct kosm_named *kosm_create_as2(struct kosm_device *dev, uint32_t type,
                                   uint64_t size, uint64_t *resource_id_out,
                                   uint64_t *token_out, uint32_t *status_out);
bool kosm_blob_prepare(struct kosm_device *dev, const void *data, size_t size,
                       struct kosm_ref *ref, struct kosm_region **region_out);
void kosm_blob_written(struct kosm_device *dev, struct kosm_region *region,
                       uint64_t ring_end);

/* kosm_command.c */
void kosm_build_geometry(mtl_command_buffer *cmd, struct kosm_named *as,
                         uint32_t shape, uint32_t count, bool opaque,
                         uint64_t input, uint64_t scratch);
uint32_t *kosm_s_build_as2(mtl_compute_encoder *encoder, struct kosm_named *dst,
                      struct kosm_named *src, bool update, uint32_t type,
                      uint32_t flags, uint32_t count,
                      const struct kosm_as_geometry *geoms, uint64_t instances,
                      uint64_t scratch, uint64_t scratch_bytes);
uint32_t *kosm_s_copy_as(mtl_compute_encoder *encoder, uint32_t mode,
                    struct kosm_named *src, struct kosm_named *dst);
uint32_t *kosm_s_write_as_size(mtl_compute_encoder *encoder, struct kosm_named *as,
                          uint64_t dst_addr);
void kosm_cmdbuf_retain(mtl_command_buffer *cmd, void *obj);
/* `to` keeps all that `from` keeps, too. */
void kosm_cmdbuf_share(mtl_command_buffer *from, mtl_command_buffer *to);
bool kosm_chunk_get(struct kosm_device *dev, struct kosm_chunk *chunk);
void kosm_chunks_reclaim_locked(struct kosm_device *dev);

/* kosm_resource.c */
bool kosm_buffer_private(struct kosm_buffer *b, struct kosm_hobj **named,
                         uint64_t *offset, uint64_t *gpu);

static inline uint64_t
kosm_device_consumed(struct kosm_device *dev)
{
   return LOAD_ACQ(&dev->k.header->consumed);
}

#endif /* KOSM_GUEST_H */
