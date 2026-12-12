/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: command buffers as streams of records in chunks, their
 * encoders, argument tables, queues and commits, events (PROTOCOL.md 2, 5).
 */
#include "kosm_guest.h"
#include "kosm_sparse.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#include "util/bitscan.h"
#include "util/os_time.h"
#include "util/u_math.h"

/* --- chunks -------------------------------------------------------------- */

static_assert(KOSM_STREAM_REGION == 32 * KOSM_CHUNK_BYTES,
              "one free-mask bit per stream chunk");

/* Only return a submitted chunk after the helper has consumed its stream. */
static void
chunk_put_locked(struct kosm_device *dev, struct kosm_chunk chunk)
{
   struct kosm_stream_region *r = chunk.region;
   unsigned bit = 1u << (chunk.offset / KOSM_CHUNK_BYTES);
   assert(!(r->free_mask & bit));
   if (!r->free_mask)
      list_add(&r->link, &dev->partial_streams);
   r->free_mask |= bit;
   if (r->free_mask == UINT32_MAX) {
      list_del(&r->link);
      r->idle_since_ns = os_time_get_nano();
      list_add(&r->link, &dev->idle_streams);
   }
}

/* Keep one warm region. A pool reset between frames can briefly return
 * many more, so let an empty region see a second of disuse before freeing
 * it on a subsequent poll. Release at most one region per pass under
 * mem_lock, even after a large drop in demand. */
static void
trim_idle_streams_locked(struct kosm_device *dev)
{
   struct list_head *idle = &dev->idle_streams;
   if (list_is_empty(idle) || list_is_singular(idle))
      return;

   struct kosm_stream_region *r =
      list_last_entry(idle, struct kosm_stream_region, link);
   if (os_time_get_nano() - r->idle_since_ns >= 1000000000) {
      list_del(&r->link);
      kosm_region_free(dev, &r->base);
   }
}

void
kosm_chunks_reclaim_locked(struct kosm_device *dev)
{
   const uint64_t consumed = kosm_device_consumed(dev);
   unsigned n =
      util_dynarray_num_elements(&dev->returning_chunks, struct kosm_returning);
   unsigned kept = 0;
   struct kosm_returning *r = util_dynarray_begin(&dev->returning_chunks);
   for (unsigned i = 0; i < n; i++) {
      if (consumed >= r[i].pos)
         chunk_put_locked(dev, r[i].chunk);
      else
         r[kept++] = r[i];
   }
   dev->returning_chunks.size = kept * sizeof(struct kosm_returning);
   trim_idle_streams_locked(dev);

   /* blobs in a region of their own go back to the kernel */
   n = util_dynarray_num_elements(&dev->returning_blobs, struct kosm_returning);
   kept = 0;
   r = util_dynarray_begin(&dev->returning_blobs);
   for (unsigned i = 0; i < n; i++) {
      if (r[i].blob->size != 4u * 1024u * 1024u && consumed >= r[i].pos)
         kosm_region_free(dev, r[i].blob);
      else
         r[kept++] = r[i];
   }
   dev->returning_blobs.size = kept * sizeof(struct kosm_returning);
}

bool
kosm_chunk_get(struct kosm_device *dev, struct kosm_chunk *chunk)
{
   pthread_mutex_lock(&dev->mem_lock);
   if (list_is_empty(&dev->partial_streams) && list_is_empty(&dev->idle_streams))
      kosm_chunks_reclaim_locked(dev);

   struct kosm_stream_region *r;
   if (!list_is_empty(&dev->partial_streams)) {
      r = list_first_entry(&dev->partial_streams, struct kosm_stream_region, link);
   } else {
      if (!list_is_empty(&dev->idle_streams)) {
         r = list_first_entry(&dev->idle_streams, struct kosm_stream_region, link);
         list_del(&r->link);
      } else {
         r = (struct kosm_stream_region *)
            kosm_region_new(dev, KOSM_STREAM_REGION, KOSM_REGION_STREAMS);
         if (!r) {
            pthread_mutex_unlock(&dev->mem_lock);
            return false;
         }
         r->free_mask = UINT32_MAX;
      }
      list_add(&r->link, &dev->partial_streams);
   }
   chunk->region = r;
   chunk->offset = u_bit_scan(&r->free_mask) * KOSM_CHUNK_BYTES;
   if (!r->free_mask)
      list_del(&r->link);
   pthread_mutex_unlock(&dev->mem_lock);
   return true;
}

/* --- recordings ---------------------------------------------------------- */

static void
rec_close(struct kosm_device *dev, struct kosm_rec *rec)
{
   pthread_mutex_lock(&dev->life_lock);
   rec->closed = true;
   bool done = rec->in_flight == 0;
   pthread_mutex_unlock(&dev->life_lock);
   if (done)
      kosm_rec_done(dev, rec);
}

void
kosm_rec_complete(struct kosm_device *dev, struct kosm_rec *rec)
{
   pthread_mutex_lock(&dev->life_lock);
   bool done = --rec->in_flight == 0 && rec->closed;
   pthread_mutex_unlock(&dev->life_lock);
   if (done)
      kosm_rec_done(dev, rec);
}

/* The stream's chunks go back once the helper read past the last commit
 * that named them, or at once if none did. */
static void
stream_drop(struct kosm_cmdbuf *cb)
{
   struct kosm_device *dev = cb->dev;
   unsigned n = util_dynarray_num_elements(&cb->chunks, struct kosm_chunk);
   if (n) {
      pthread_mutex_lock(&dev->mem_lock);
      util_dynarray_foreach(&cb->chunks, struct kosm_chunk, c) {
         if (cb->committed) {
            struct kosm_returning r = {.pos = cb->last_commit_pos, .chunk = *c};
            util_dynarray_append(&dev->returning_chunks, r);
         } else {
            chunk_put_locked(dev, *c);
         }
      }
      pthread_mutex_unlock(&dev->mem_lock);
      util_dynarray_clear(&cb->chunks);
   }
   util_dynarray_foreach(&cb->tables, struct kosm_table *, t) {
      if ((*t)->cb == cb) {
         (*t)->cb = NULL;
         (*t)->rec = 0;
      }
      mtl_release(*t);
   }
   util_dynarray_clear(&cb->tables);
   if (cb->rec) {
      rec_close(dev, cb->rec);
      cb->rec = NULL;
   }
   cb->committed = false;
   cb->at = cb->end = NULL;
}

/* --- the stream writer --------------------------------------------------- */

/* Room for a record of `bytes` in the command buffer's stream: a chunk
 * keeps room for its S_JUMP. */
static uint32_t *
s_reserve(struct kosm_cmdbuf *cb, uint32_t bytes)
{
   static uint32_t scratch[256];
   if (cb->failed || !cb->at)
      return scratch;
   if (cb->at + bytes + sizeof(struct kosm_s_jump) > cb->end) {
      struct kosm_chunk next;
      if (util_dynarray_num_elements(&cb->chunks, struct kosm_chunk) >=
             KOSM_MAX_STREAM_CHUNKS ||
          !kosm_chunk_get(cb->dev, &next)) {
         fprintf(stderr, "kosm: a command buffer's stream has no more room\n");
         cb->failed = true;
         return scratch;
      }
      struct kosm_s_jump j = {
         .hdr = KOSM_HDR(KOSM_OP_S_JUMP, KOSM_WORDS(struct kosm_s_jump), 0),
         .next = {next.region->base.id, next.offset},
      };
      memcpy(cb->at, &j, sizeof(j));
      cb->bytes += sizeof(j);
      cb->records++;
      util_dynarray_append(&cb->chunks, next);
      cb->cur = next;
      cb->at = next.region->base.cpu + next.offset;
      cb->end = cb->at + KOSM_CHUNK_BYTES;
   }
   uint32_t *p = (uint32_t *)cb->at;
   cb->at += bytes;
   cb->bytes += bytes;
   cb->records++;
   return p;
}

static inline void
s_word(struct kosm_cmdbuf *cb, uint32_t op, uint32_t arg)
{
   *s_reserve(cb, 4) = KOSM_HDR(op, 1, arg);
}

static inline void
s_names(struct kosm_cmdbuf *cb, struct kosm_hobj *h)
{
   h->last_rec = cb->rec_no;
}

/* One-word form with the id in arg below 0x10000, else two words. */
static void
s_object(struct kosm_cmdbuf *cb, uint32_t op, uint32_t id)
{
   if (id < 0x10000) {
      s_word(cb, op, id);
   } else {
      uint32_t *p = s_reserve(cb, 8);
      p[0] = KOSM_HDR(op, 2, 0);
      p[1] = id;
   }
}

#define CB_OF(encoder) (((struct kosm_encoder *)(encoder))->cb)

/* --- command allocators and command buffers ------------------------------ */

mtl_command_allocator *
mtl_new_command_allocator(mtl_device *device)
{
   /* the helper recycles its own allocators per commit */
   return kosm_object_new(sizeof(struct kosm_object), KOSM_T_COMMAND_ALLOCATOR,
                         NULL);
}

void
mtl_command_allocator_reset(mtl_command_allocator *allocator)
{
}

static void
cmdbuf_destroy(struct kosm_object *object)
{
   struct kosm_cmdbuf *cb = (struct kosm_cmdbuf *)object;
   stream_drop(cb);
   util_dynarray_fini(&cb->chunks);
   util_dynarray_fini(&cb->tables);
   util_dynarray_fini(&cb->stamps);
}

mtl_command_buffer *
mtl_new_command_buffer(mtl_device *device)
{
   struct kosm_cmdbuf *cb =
      kosm_object_new(sizeof(*cb), KOSM_T_COMMAND_BUFFER, cmdbuf_destroy);
   if (!cb)
      return NULL;
   cb->dev = device;
   util_dynarray_init(&cb->chunks, NULL);
   util_dynarray_init(&cb->tables, NULL);
   util_dynarray_init(&cb->stamps, NULL);
   return cb;
}

void
mtl_begin_command_buffer(mtl_command_buffer *command_buffer,
                         mtl_command_allocator *allocator)
{
   struct kosm_cmdbuf *cb = command_buffer;
   struct kosm_device *dev = cb->dev;
   stream_drop(cb);
   cb->failed = cb->ended = false;
   cb->records = cb->bytes = 0;
   cb->table = 0;
   util_dynarray_clear(&cb->stamps);

   struct kosm_rec *rec = calloc(1, sizeof(*rec));
   if (!rec) {
      cb->failed = true;
      return;
   }
   util_dynarray_init(&rec->deferred, NULL);
   pthread_mutex_lock(&dev->life_lock);
   rec->no = dev->next_rec++;
   _mesa_hash_table_u64_insert(dev->recs, rec->no, rec);
   pthread_mutex_unlock(&dev->life_lock);
   cb->rec = rec;
   cb->rec_no = rec->no;

   if (!kosm_chunk_get(dev, &cb->cur)) {
      cb->failed = true;
      return;
   }
   util_dynarray_append(&cb->chunks, cb->cur);
   cb->first = (struct kosm_ref){cb->cur.region->base.id, cb->cur.offset};
   cb->at = cb->cur.region->base.cpu + cb->cur.offset;
   cb->end = cb->at + KOSM_CHUNK_BYTES;
   uint32_t *p = s_reserve(cb, sizeof(struct kosm_s_begin));
   p[0] = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin),
                  KOSM_STREAM_DIALECT_KK);
   p[1] = 0;
}

void
mtl_end_command_buffer(mtl_command_buffer *command_buffer)
{
   struct kosm_cmdbuf *cb = command_buffer;
   s_word(cb, KOSM_OP_S_END, 0);
   cb->ended = true;
}

void
mtl_command_resolve_counter_heap(mtl_command_buffer *command_buffer,
                                 mtl_counter_heap *heap, uint32_t first_index,
                                 uint32_t count, uint64_t dst_addr)
{
   /* The PVG way: no record. Each of `count` 64-bit values at dst_addr
    * on gets the commit's GPU end time, written by the guest when the
    * commit's completion comes (kosm_device.c, pending_free). So every
    * timestamp of one commit has the same time. */
   struct kosm_cmdbuf *cb = command_buffer;
   struct kosm_device *dev = cb->dev;
   pthread_mutex_lock(&dev->mem_lock);
   for (uint32_t i = 0; i < count; i++) {
      const uint64_t a = dst_addr + 8 * i;
      uint64_t *cpu = NULL;
      for (uint32_t id = 1; id < dev->k.regions_count && !cpu; id++) {
         struct kosm_region *r = dev->regions[id];
         if (!r)
            continue;
         const uint64_t gpu = LOAD_ACQ(&r->gpu);
         if (gpu && a >= gpu && a + 8 <= gpu + r->size)
            cpu = (uint64_t *)(r->cpu + (a - gpu));
      }
      if (!cpu) {
         pthread_mutex_unlock(&dev->mem_lock);
         kosm_unsupported("a timestamp whose address lies in no region");
         cb->failed = true;
         return;
      }
      util_dynarray_append(&cb->stamps, cpu);
   }
   pthread_mutex_unlock(&dev->mem_lock);
}

void
mtl_command_buffer_set_label(mtl_command_buffer *cb, const char *label)
{
}

void
mtl_command_buffer_push_debug_group(mtl_command_buffer *command_buffer,
                                    const char *label)
{
}

void
mtl_command_buffer_pop_debug_group(mtl_command_buffer *command_buffer)
{
}

/* --- argument tables ----------------------------------------------------- */

mtl_argument_table_descriptor *
mtl_new_argument_table_descriptor(void)
{
   return kosm_object_new(sizeof(struct kosm_argument_table_descriptor),
                         KOSM_T_ARGUMENT_TABLE_DESCRIPTOR, NULL);
}

void
mtl_set_max_buffer_binding_count(mtl_argument_table_descriptor *descriptor,
                                 uint32_t count)
{
   ((struct kosm_argument_table_descriptor *)descriptor)->max_buffers = count;
}

static void
table_destroy(struct kosm_object *object)
{
   struct kosm_table *t = (struct kosm_table *)object;
   kosm_hobj_release(t->n.dev, &t->n.h);
}

mtl_argument_table *
mtl_new_argument_table(mtl_device *device,
                       mtl_argument_table_descriptor *descriptor)
{
   struct kosm_device *dev = device;
   const uint32_t max =
      ((struct kosm_argument_table_descriptor *)descriptor)->max_buffers;
   if (max == 0 || max > KOSM_TABLE_BINDINGS)
      return NULL;
   uint32_t id = kosm_new_id(dev, false);
   if (!id)
      return NULL;
   struct kosm_table *t =
      kosm_object_new(sizeof(*t), KOSM_T_ARGUMENT_TABLE, table_destroy);
   if (!t)
      return NULL;
   t->n.dev = dev;
   t->n.h.id = id;
   t->max_buffers = max;
   struct kosm_create_argument_table r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE,
                     KOSM_WORDS(struct kosm_create_argument_table), 0),
      .id = id,
      .max_buffers = max,
   };
   kosm_ring_write(dev, &r, sizeof(r), false);
   return t;
}

static void
s_addr(struct kosm_cmdbuf *cb, struct kosm_table *t, uint32_t binding)
{
   const uint64_t addr = t->addr[binding];
   const uint32_t bit = 1u << binding;
   if (cb->table == t->n.h.id && (t->sent_mask & bit) && binding < 4 &&
       addr > t->sent[binding] && !((addr - t->sent[binding]) & 15) &&
       (addr - t->sent[binding]) / 16 <= KOSM_ADDR_DELTA_MAX_STEP) {
      s_word(cb, KOSM_OP_S_ADDR_DELTA,
             KOSM_ADDR_DELTA_ARG(binding, (addr - t->sent[binding]) / 16));
   } else {
      struct kosm_s_addr *r = (void *)s_reserve(cb, sizeof(*r));
      r->hdr = KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(struct kosm_s_addr), binding);
      r->table = t->n.h.id;
      r->address = kosm_u64_make(addr);
      cb->table = t->n.h.id;
   }
   t->sent[binding] = addr;
   t->sent_mask |= bit;
}

/* A table bound in a stream: what the stream was not told of it yet goes
 * first (a binding set outside a stream, PROTOCOL.md 2). */
static void
table_bind(struct kosm_cmdbuf *cb, struct kosm_table *t)
{
   s_names(cb, &t->n.h);
   if (t->rec != cb->rec_no || t->cb != cb) {
      t->rec = cb->rec_no;
      t->cb = cb;
      t->sent_mask = 0;
      util_dynarray_append(&cb->tables, (struct kosm_table *)mtl_retain(t));
   }
   uint32_t todo = t->set_mask;
   while (todo) {
      const uint32_t b = u_bit_scan(&todo);
      if (!(t->sent_mask & (1u << b)) || t->sent[b] != t->addr[b])
         s_addr(cb, t, b);
   }
}

void
mtl_set_address(mtl_argument_table *table, uint64_t address, uint32_t binding)
{
   struct kosm_table *t = table;
   if (binding >= t->max_buffers)
      return;
   t->addr[binding] = address;
   t->set_mask |= 1u << binding;
   struct kosm_cmdbuf *cb = t->cb;
   if (cb && t->rec == cb->rec_no && cb->rec && !cb->ended &&
       !((t->sent_mask >> binding & 1) && t->sent[binding] == address))
      s_addr(cb, t, binding);
   /* otherwise kept, and sent where the table is bound next */
}

/* --- encoders ------------------------------------------------------------ */

static void
encoder_destroy(struct kosm_object *object)
{
   struct kosm_encoder *e = (struct kosm_encoder *)object;
   if (e->cb->encoder == e)
      e->cb->encoder = NULL;
   mtl_release(e->cb);
}

static struct kosm_encoder *
encoder_new(struct kosm_cmdbuf *cb, bool render)
{
   struct kosm_encoder *e =
      kosm_object_new(sizeof(*e), KOSM_T_ENCODER, encoder_destroy);
   if (!e)
      return NULL;
   e->cb = mtl_retain(cb);
   e->render = render;
   cb->encoder = e;
   /* a new encoder starts with no state */
   cb->pipeline = cb->depth_stencil = 0;
   cb->raster = KOSM_RASTER_ARG(MTL_CULL_MODE_NONE, MTL_WINDING_CLOCKWISE,
                               MTL_DEPTH_CLIP_MODE_CLIP);
   cb->raster_sent = cb->raster + 1; /* Metal's defaults: nothing to send */
   cb->stencil_sent = true; /* Metal's default references: 0 and 0 */
   cb->stencil_front = cb->stencil_back = 0;
   cb->bias_sent = false;
   cb->fill_mode = 0;
   cb->amp_count = 1; /* Metal's default: one layer, offset 0 */
   cb->amp_ids[0] = 0;
   memset(cb->index_len, 0, sizeof(cb->index_len));
   return e;
}

void
mtl_end_encoding(void *encoder)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   s_word(cb, KOSM_OP_S_END_ENCODER, 0);
   if (cb->encoder == encoder)
      cb->encoder = NULL;
}

static void
s_barrier(void *encoder, uint32_t kind, enum mtl_stages after,
          enum mtl_stages before)
{
   struct kosm_s_barrier *r = (void *)s_reserve(CB_OF(encoder), sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(struct kosm_s_barrier), kind);
   r->after = after;
   r->before = before;
}

void
mtl_barrier_after_stages(void *encoder, enum mtl_stages after_stages,
                         enum mtl_stages before_queue_stages)
{
   s_barrier(encoder, KOSM_BARRIER_STAGES, after_stages, before_queue_stages);
}

void
mtl_barrier_after_encoder_stages(void *encoder, enum mtl_stages after_stages,
                                 enum mtl_stages before_queue_stages)
{
   s_barrier(encoder, KOSM_BARRIER_ENCODER_STAGES, after_stages,
             before_queue_stages);
}

void
mtl_barrier_after_queue_stages(void *encoder,
                               enum mtl_stages after_queue_stages,
                               enum mtl_stages before_stages)
{
   s_barrier(encoder, KOSM_BARRIER_QUEUE_STAGES, after_queue_stages,
             before_stages);
}

void
mtl_update_fence(void *encoder, mtl_fence *fence, enum mtl_stages after_stages)
{
   kosm_unsupported("encoder fences (S_FENCE_UPDATE, planned)");
}

void
mtl_wait_for_fence(void *encoder, mtl_fence *fence,
                   enum mtl_stages before_stages)
{
   kosm_unsupported("encoder fences (S_FENCE_WAIT, planned)");
}

void mtl_encoder_set_label(void *encoder, const char *label) {}
void mtl_encoder_insert_debug_signpost(void *encoder, const char *label) {}
void mtl_encoder_push_debug_group(void *encoder, const char *label) {}
void mtl_encoder_pop_debug_group(void *encoder) {}

/* --- compute encoders and copies ----------------------------------------- */

mtl_compute_encoder *
mtl_new_compute_command_encoder(mtl_command_buffer *cmd_buffer)
{
   struct kosm_cmdbuf *cb = cmd_buffer;
   s_word(cb, KOSM_OP_S_COMPUTE_BEGIN, 0);
   return encoder_new(cb, false);
}

void
kosm_build_geometry(mtl_command_buffer *cmd, struct kosm_hobj *as,
                    uint32_t shape, uint32_t count, bool opaque,
                    uint64_t input, uint64_t scratch)
{
   struct kosm_cmdbuf *cb = cmd;
   struct kosm_s_build_geometry *r = (void *)s_reserve(cb, sizeof(*r));
   *r = (struct kosm_s_build_geometry){
      KOSM_HDR(KOSM_OP_S_BUILD_AS, KOSM_WORDS(struct kosm_s_build_geometry),
               shape),
      as->id, count, opaque, kosm_u64_make(input), kosm_u64_make(scratch),
   };
   s_names(cb, as);
}

static struct kosm_ref
buffer_ref(struct kosm_cmdbuf *cb, struct kosm_buffer *b, uint64_t offset,
           bool *ok)
{
   if (!b->heap->region) {
      struct kosm_hobj *named;
      uint64_t at;
      if (!kosm_buffer_private(b, &named, &at, NULL)) {
         kosm_unsupported("a copy from or to private memory");
         *ok = false;
         return (struct kosm_ref){0, 0};
      }
      s_names(cb, named);
      return (struct kosm_ref){KOSM_REF_BUFFER_BIT | named->id,
                             (uint32_t)(at + offset)};
   }
   return (struct kosm_ref){b->heap->region->id, (uint32_t)(b->offset + offset)};
}

void
mtl_copy_from_buffer_to_buffer(mtl_compute_encoder *encoder,
                               mtl_buffer *src_buf, size_t src_offset,
                               mtl_buffer *dst_buf, size_t dst_offset,
                               size_t size)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   for (uint64_t done = 0; done < size;) {
      const uint64_t part = MIN2(size - done, 0x80000000ull);
      bool ok = true;
      struct kosm_s_copy_buffer *r = (void *)s_reserve(cb, sizeof(*r));
      r->hdr = KOSM_HDR(KOSM_OP_S_COPY_BUFFER,
                       KOSM_WORDS(struct kosm_s_copy_buffer), 0);
      r->src = buffer_ref(cb, src_buf, src_offset + done, &ok);
      r->dst = buffer_ref(cb, dst_buf, dst_offset + done, &ok);
      r->size = (uint32_t)part;
      if (!ok)
         cb->failed = true;
      done += part;
   }
}

static void
s_copy_buffer_texture(struct kosm_cmdbuf *cb, uint32_t op,
                      const struct mtl_buffer_image_copy *data)
{
   struct kosm_texture *t = data->image;
   bool ok = true;
   if (t->samples > 1) {
      /* Metal copies no multisampled texture to or from a buffer */
      kosm_unsupported("buffer copies of multisampled textures");
      cb->failed = true;
      return;
   }
   struct kosm_s_copy_buffer_texture *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(op, KOSM_WORDS(struct kosm_s_copy_buffer_texture),
                    data->options & 3);
   r->buffer = buffer_ref(cb, data->buffer, data->buffer_offset_B, &ok);
   r->stride = (uint32_t)data->buffer_stride_B;
   r->image_2d_bytes = (uint32_t)data->buffer_2d_image_size_B;
   r->texture = t->h.id;
   r->slice = (uint16_t)data->image_slice;
   r->level = (uint16_t)data->image_level;
   r->origin[0] = (uint32_t)data->image_origin.x;
   r->origin[1] = (uint32_t)data->image_origin.y;
   r->origin[2] = (uint32_t)data->image_origin.z;
   r->size[0] = (uint32_t)data->image_size.x;
   r->size[1] = (uint32_t)data->image_size.y;
   r->size[2] = (uint32_t)data->image_size.z;
   s_names(cb, &t->h);
   if (!ok)
      cb->failed = true;
}

void
mtl_copy_from_buffer_to_texture(mtl_compute_encoder *encoder,
                                struct mtl_buffer_image_copy *data)
{
   s_copy_buffer_texture(CB_OF(encoder), KOSM_OP_S_COPY_BUFFER_TEXTURE, data);
}

void
mtl_copy_from_texture_to_buffer(mtl_compute_encoder *encoder,
                                struct mtl_buffer_image_copy *data)
{
   /* planned in 1.2, its form is S_COPY_BUFFER_TEXTURE's (kosm_protocol.h) */
   s_copy_buffer_texture(CB_OF(encoder), KOSM_OP_S_COPY_TEXTURE_BUFFER, data);
}

void
mtl_copy_from_texture_to_texture(
   mtl_compute_encoder *encoder, mtl_texture *src_tex_handle, size_t src_slice,
   size_t src_level, struct mtl_origin src_origin, struct mtl_size src_size,
   mtl_texture *dst_tex_handle, size_t dst_slice, size_t dst_level,
   struct mtl_origin dst_origin)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   struct kosm_texture *src = src_tex_handle, *dst = dst_tex_handle;
   if (!cb->dev->v13) {
      kosm_unsupported("texture to texture copies (S_COPY_TEXTURE, 1.3)");
      cb->failed = true;
      return;
   }
   /* Metal's blits take no multisampled texture here (PROTOCOL.md 1.3):
    * the command buffer is not run rather than the copy left out */
   if (src->samples > 1 || dst->samples > 1) {
      kosm_unsupported("copies of multisampled textures");
      cb->failed = true;
      return;
   }
   struct kosm_s_copy_texture *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_COPY_TEXTURE,
                    KOSM_WORDS(struct kosm_s_copy_texture), 0);
   r->src = src->h.id;
   r->dst = dst->h.id;
   r->src_slice = (uint16_t)src_slice;
   r->src_level = (uint16_t)src_level;
   r->dst_slice = (uint16_t)dst_slice;
   r->dst_level = (uint16_t)dst_level;
   r->src_origin[0] = (uint32_t)src_origin.x;
   r->src_origin[1] = (uint32_t)src_origin.y;
   r->src_origin[2] = (uint32_t)src_origin.z;
   r->size[0] = (uint32_t)src_size.x;
   r->size[1] = (uint32_t)src_size.y;
   r->size[2] = (uint32_t)src_size.z;
   r->dst_origin[0] = (uint32_t)dst_origin.x;
   r->dst_origin[1] = (uint32_t)dst_origin.y;
   r->dst_origin[2] = (uint32_t)dst_origin.z;
   s_names(cb, &src->h);
   s_names(cb, &dst->h);
}

void
mtl_compute_set_pipeline_state(mtl_compute_encoder *encoder,
                               mtl_compute_pipeline_state *state_handle)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   struct kosm_named *p = state_handle;
   if (!p || cb->pipeline == p->h.id)
      return;
   s_object(cb, KOSM_OP_S_COMPUTE_PIPELINE, p->h.id);
   s_names(cb, &p->h);
   cb->pipeline = p->h.id;
}

void
mtl_compute_set_argument_table(mtl_compute_encoder *encoder,
                               mtl_argument_table *table)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   struct kosm_table *t = table;
   table_bind(cb, t);
   struct kosm_s_table *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(struct kosm_s_table), 0);
   r->table = t->n.h.id;
}

void
mtl_set_threadgroup_memory_length(mtl_compute_encoder *encoder,
                                  uint32_t length, uint32_t index)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   if (!cb->dev->v14 || index >= 32) {
      kosm_unsupported("threadgroup memory (S_THREADGROUP_MEMORY, 1.4)");
      cb->failed = true;
      return;
   }
   struct kosm_s_tg_mem *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_THREADGROUP_MEMORY,
                    KOSM_WORDS(struct kosm_s_tg_mem), index);
   r->length = length;
}

void
mtl_dispatch_threads(mtl_compute_encoder *encoder, struct mtl_size grid_size,
                     struct mtl_size local_size)
{
   struct kosm_s_dispatch *r =
      (void *)s_reserve(CB_OF(encoder), sizeof(struct kosm_s_dispatch));
   r->hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(struct kosm_s_dispatch), 0);
   r->grid[0] = (uint32_t)grid_size.x;
   r->grid[1] = (uint32_t)grid_size.y;
   r->grid[2] = (uint32_t)grid_size.z;
   r->local[0] = (uint16_t)local_size.x;
   r->local[1] = (uint16_t)local_size.y;
   r->local[2] = (uint16_t)local_size.z;
   r->pad = 0;
}

void
mtl_dispatch_threadgroups_with_indirect_buffer(mtl_compute_encoder *encoder,
                                               uint64_t addr,
                                               struct mtl_size local_size)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   if (!cb->dev->v13) {
      kosm_unsupported("indirect dispatches (S_DISPATCH_INDIRECT, 1.3)");
      cb->failed = true;
      return;
   }
   struct kosm_s_dispatch_indirect *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_INDIRECT,
                    KOSM_WORDS(struct kosm_s_dispatch_indirect), 0);
   r->indirect = kosm_u64_make(addr);
   r->local[0] = (uint16_t)local_size.x;
   r->local[1] = (uint16_t)local_size.y;
   r->local[2] = (uint16_t)local_size.z;
   r->pad = 0;
}

void
mtl_dispatch_threads_with_indirect_buffer(mtl_compute_encoder *encoder,
                                          uint64_t addr)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   if (!cb->dev->v13) {
      kosm_unsupported("indirect dispatches (S_DISPATCH_THREADS_INDIRECT, 1.3)");
      cb->failed = true;
      return;
   }
   struct kosm_s_indirect *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_THREADS_INDIRECT,
                    KOSM_WORDS(struct kosm_s_indirect), 0);
   r->indirect = kosm_u64_make(addr);
}

void
mtl_compute_write_timestamp(mtl_compute_encoder *encoder,
                            mtl_counter_heap *heap, uint32_t index)
{
   /* nothing on the Mac: the resolve writes the commit's end time */
}

/* --- render encoders ----------------------------------------------------- */

mtl_render_encoder *
mtl_new_render_command_encoder_with_descriptor(
   mtl_command_buffer *command_buffer, mtl_render_pass_descriptor *descriptor)
{
   struct kosm_cmdbuf *cb = command_buffer;
   struct kosm_render_pass_descriptor *d = descriptor;
   uint32_t mask = 0, atts = 0, clears = 0;
   for (unsigned i = 0; i < KOSM_ATTS; i++) {
      const struct kosm_pass_attachment *a = &d->att[i];
      if (!a->texture)
         continue;
      mask |= i < KOSM_MAX_COLOR ? 1u << i : (i == KOSM_ATT_DEPTH ? 0x100 : 0x200);
      atts++;
      if (a->load == MTL_LOAD_ACTION_CLEAR)
         clears += i < KOSM_MAX_COLOR ? 16 : 4;
   }
   const uint32_t positions = MIN2(d->positions, 31);
   const bool visibility = d->visibility && d->visibility->heap->region;
   const uint32_t bytes = sizeof(struct kosm_s_render_begin) +
                          atts * sizeof(struct kosm_attachment) + clears +
                          positions * 8;
   const uint32_t arg = mask | (visibility ? 0x400 : 0) | positions << 11;
   uint8_t *p = (uint8_t *)s_reserve(cb, bytes);
   struct kosm_s_render_begin *b = (void *)p;
   *b = (struct kosm_s_render_begin){
      .hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, bytes / 4, arg),
      .width = (uint16_t)MIN2(d->width, 0xffff),
      .height = (uint16_t)MIN2(d->height, 0xffff),
      .layers = (uint16_t)MAX2(d->layers, 1),
      .samples = (uint8_t)MAX2(d->samples, 1),
   };
   if (visibility)
      b->visibility = (struct kosm_ref){d->visibility->heap->region->id,
                                       (uint32_t)d->visibility->offset};
   struct kosm_attachment *out = (void *)(p + sizeof(*b));
   uint32_t *clear = (void *)(out + atts);
   unsigned o = 0;
   for (unsigned i = 0; i < KOSM_ATTS; i++) {
      const struct kosm_pass_attachment *a = &d->att[i];
      if (!a->texture)
         continue;
      const bool clears_it = a->load == MTL_LOAD_ACTION_CLEAR;
      out[o++] = (struct kosm_attachment){
         .texture = a->texture->h.id,
         .resolve_texture = a->resolve ? a->resolve->h.id : 0,
         .slice = (uint16_t)a->slice,
         .resolve_slice = (uint16_t)a->resolve_slice,
         .level = (uint8_t)a->level,
         .resolve_level = (uint8_t)a->resolve_level,
         .actions = (uint8_t)((a->load << KOSM_ATT_LOAD_SHIFT) |
                              (a->store << KOSM_ATT_STORE_SHIFT) |
                              (clears_it ? KOSM_ATT_CLEAR : 0) |
                              (a->resolve ? KOSM_ATT_RESOLVE : 0)),
         .resolve_filter = a->resolve_filter,
      };
      s_names(cb, &a->texture->h);
      if (a->resolve)
         s_names(cb, &a->resolve->h);
   }
   for (unsigned i = 0; i < KOSM_ATTS; i++) {
      const struct kosm_pass_attachment *a = &d->att[i];
      if (!a->texture || a->load != MTL_LOAD_ACTION_CLEAR)
         continue;
      const unsigned words = i < KOSM_MAX_COLOR ? 4 : 1;
      memcpy(clear, a->clear, words * 4);
      if (i < KOSM_MAX_COLOR && a->clear_color && a->texture->fmt_class) {
         /* raw integers, as VkClearColorValue holds them */
         for (unsigned k = 0; k < 4; k++)
            clear[k] = a->texture->fmt_class == 1
                          ? (uint32_t)a->clear_d[k]
                          : (uint32_t)(int32_t)a->clear_d[k];
      }
      clear += words;
   }
   memcpy(clear, d->position, positions * 8);
   cb->pass_visibility = visibility ? d->visibility : NULL;
   cb->visibility = NULL;
   return encoder_new(cb, true);
}

void
mtl_set_viewports(mtl_render_encoder *encoder, struct mtl_viewport *viewports,
                  uint32_t count)
{
   count = MIN2(count, KOSM_MAX_VIEWPORTS);
   if (!count)
      return;
   uint32_t *p = s_reserve(CB_OF(encoder), 4 + 24 * count);
   p[0] = KOSM_HDR(KOSM_OP_S_VIEWPORTS, 1 + 6 * count, count);
   struct kosm_viewport *v = (void *)(p + 1);
   for (uint32_t i = 0; i < count; i++)
      v[i] = (struct kosm_viewport){
         (float)viewports[i].originX, (float)viewports[i].originY,
         (float)viewports[i].width,   (float)viewports[i].height,
         (float)viewports[i].znear,   (float)viewports[i].zfar,
      };
}

void
mtl_set_scissor_rects(mtl_render_encoder *encoder,
                      struct mtl_scissor_rect *scissor_rects, uint32_t count)
{
   count = MIN2(count, KOSM_MAX_VIEWPORTS);
   if (!count)
      return;
   uint32_t *p = s_reserve(CB_OF(encoder), 4 + 16 * count);
   p[0] = KOSM_HDR(KOSM_OP_S_SCISSORS, 1 + 4 * count, count);
   struct kosm_scissor *s = (void *)(p + 1);
   for (uint32_t i = 0; i < count; i++)
      s[i] = (struct kosm_scissor){
         (uint32_t)scissor_rects[i].x, (uint32_t)scissor_rects[i].y,
         (uint32_t)scissor_rects[i].width, (uint32_t)scissor_rects[i].height,
      };
}

void
mtl_render_set_pipeline_state(mtl_render_encoder *encoder,
                              mtl_render_pipeline_state *pipeline)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   struct kosm_named *p = pipeline;
   if (!p || cb->pipeline == p->h.id)
      return;
   s_object(cb, KOSM_OP_S_RENDER_PIPELINE, p->h.id);
   s_names(cb, &p->h);
   cb->pipeline = p->h.id;
}

void
mtl_set_depth_stencil_state(mtl_render_encoder *encoder,
                            mtl_depth_stencil_state *state)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   struct kosm_named *s = state;
   if (!s || cb->depth_stencil == s->h.id)
      return;
   s_object(cb, KOSM_OP_S_DEPTH_STENCIL, s->h.id);
   s_names(cb, &s->h);
   cb->depth_stencil = s->h.id;
}

void
mtl_set_stencil_references(mtl_render_encoder *encoder, uint32_t front,
                           uint32_t back)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   if (cb->stencil_sent && cb->stencil_front == front &&
       cb->stencil_back == back)
      return;
   cb->stencil_sent = true;
   cb->stencil_front = front;
   cb->stencil_back = back;
   if (front < 256 && back < 256) {
      s_word(cb, KOSM_OP_S_STENCIL_REF, front | back << 8);
   } else {
      struct kosm_s_stencil_ref *r = (void *)s_reserve(cb, sizeof(*r));
      r->hdr = KOSM_HDR(KOSM_OP_S_STENCIL_REF,
                       KOSM_WORDS(struct kosm_s_stencil_ref), 0);
      r->front = front;
      r->back = back;
   }
}

/* The raster word goes out before the next draw, when it changed. */
static inline void
raster_flush(struct kosm_cmdbuf *cb)
{
   if (cb->raster_sent != cb->raster + 1) {
      s_word(cb, KOSM_OP_S_RASTER, cb->raster);
      cb->raster_sent = cb->raster + 1;
   }
}

void
mtl_set_front_face_winding(mtl_render_encoder *encoder,
                           enum mtl_winding winding)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   cb->raster = (cb->raster & ~4u) | ((uint32_t)winding & 1) << 2;
}

void
mtl_set_cull_mode(mtl_render_encoder *encoder, enum mtl_cull_mode mode)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   cb->raster = (cb->raster & ~3u) | ((uint32_t)mode & 3);
}

void
mtl_set_triangle_fill_mode(mtl_render_encoder *encoder,
                           enum mtl_triangle_fill_mode mode)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   uint8_t m = mode ? 1u : 0u;
   if (cb->fill_mode == m)
      return;
   cb->fill_mode = m;
   s_word(cb, KOSM_OP_S_FILL_MODE, m);
}

void
mtl_set_depth_clip_mode(mtl_render_encoder *encoder,
                        enum mtl_depth_clip_mode mode)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   cb->raster = (cb->raster & ~8u) | ((uint32_t)mode & 1) << 3;
}

void
mtl_set_visibility_result_mode(mtl_render_encoder *encoder,
                               enum mtl_visibility_result_mode mode,
                               size_t offset)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   struct kosm_buffer *b = cb->visibility ? cb->visibility : cb->pass_visibility;
   if (!cb->dev->v13) {
      if (mode != MTL_VISIBILITY_RESULT_MODE_DISABLED)
         kosm_unsupported("occlusion queries (S_VISIBILITY_MODE, 1.3)");
      return;
   }
   struct kosm_s_visibility_mode *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_VISIBILITY_MODE,
                    KOSM_WORDS(struct kosm_s_visibility_mode), mode & 3);
   r->result = (struct kosm_ref){0, 0};
   if (mode == MTL_VISIBILITY_RESULT_MODE_DISABLED)
      return;
   /* the result's place: in the pass's visibility region (PROTOCOL.md 1.3;
    * a query page in another region would need the pass cut, not done) */
   if (!b || !b->heap->region || !cb->pass_visibility ||
       b->heap->region != cb->pass_visibility->heap->region) {
      kosm_unsupported("an occlusion query outside the pass's visibility region");
      cb->failed = true;
      return;
   }
   r->result = (struct kosm_ref){b->heap->region->id,
                                (uint32_t)(b->offset + offset)};
}

void
mtl_set_depth_bias(mtl_render_encoder *encoder, float depth_bias,
                   float slope_scale, float clamp)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   const float v[3] = {depth_bias, slope_scale, clamp};
   if (cb->bias_sent && !memcmp(cb->bias, v, sizeof(v)))
      return;
   if (!cb->bias_sent && depth_bias == 0 && slope_scale == 0 && clamp == 0) {
      cb->bias_sent = true;
      memcpy(cb->bias, v, sizeof(v));
      return; /* Metal's default */
   }
   cb->bias_sent = true;
   memcpy(cb->bias, v, sizeof(v));
   struct kosm_s_depth_bias *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_DEPTH_BIAS, KOSM_WORDS(struct kosm_s_depth_bias), 0);
   r->bias = depth_bias;
   r->slope_scale = slope_scale;
   r->clamp = clamp;
}

void
mtl_set_depth_test_bounds(mtl_render_encoder *encoder, float min, float max)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   if (!cb->dev->v13) {
      kosm_unsupported("depth bounds (S_DEPTH_BOUNDS, 1.3)");
      return;
   }
   struct kosm_s_depth_bounds *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_DEPTH_BOUNDS, KOSM_WORDS(struct kosm_s_depth_bounds),
                    0);
   r->min = min;
   r->max = max;
}

void
mtl_set_vertex_amplification_count(mtl_render_encoder *encoder,
                                   uint32_t *layer_ids, uint32_t id_count)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   id_count = MIN2(id_count, 8);
   /* Dropped while it is what the encoder has: a new one has one layer, 0.
    * Not "one layer 0 is the default": a clear in the middle of a pass of
    * several views sets that, and must get it. */
   if (id_count == cb->amp_count &&
       !memcmp(layer_ids, cb->amp_ids, 4 * id_count))
      return;
   cb->amp_count = (uint8_t)id_count;
   memcpy(cb->amp_ids, layer_ids, 4 * id_count);
   uint32_t *p = s_reserve(cb, 4 + 4 * id_count);
   p[0] = KOSM_HDR(KOSM_OP_S_AMPLIFICATION, 1 + id_count, id_count);
   memcpy(p + 1, layer_ids, 4 * id_count);
}

void
mtl_render_set_argument_table(mtl_render_encoder *encoder,
                              mtl_argument_table *table,
                              enum mtl_render_stages stages)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   struct kosm_table *t = table;
   table_bind(cb, t);
   struct kosm_s_table *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_RENDER_TABLE, KOSM_WORDS(struct kosm_s_table),
                    stages & 0x1f);
   r->table = t->n.h.id;
}

void
kosm_mesh_range(mtl_command_buffer *cmd, uint64_t count)
{
   struct kosm_cmdbuf *cb = cmd;
   struct kosm_s_mesh_range *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_MESH_RANGE, KOSM_WORDS(struct kosm_s_mesh_range), 0);
   r->count = kosm_u64_make(count);
   /* Replaying the body starts with the bindings left by its last
    * iteration. Seed each binding with an absolute address before
    * allowing deltas or suppressing redundant table updates again. */
   util_dynarray_foreach(&cb->tables, struct kosm_table *, t) {
      if ((*t)->cb == cb && (*t)->rec == cb->rec_no)
         (*t)->sent_mask = 0;
   }
}

void
kosm_mesh_next(mtl_command_buffer *cmd)
{
   struct kosm_cmdbuf *cb = cmd;
   *s_reserve(cb, sizeof(uint32_t)) = KOSM_HDR(KOSM_OP_S_MESH_NEXT, 1, 0);
}

void
kosm_draw_mesh(mtl_render_encoder *encoder, const uint32_t grid[3],
               const uint32_t object_tg[3], const uint32_t mesh_tg[3])
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   raster_flush(cb);
   struct kosm_s_draw_mesh *r = (void *)s_reserve(cb, sizeof(*r));
   *r = (struct kosm_s_draw_mesh){
      .hdr =
         KOSM_HDR(KOSM_OP_S_DRAW_MESH, KOSM_WORDS(struct kosm_s_draw_mesh), 0),
   };
   memcpy(r->grid, grid, sizeof(r->grid));
   memcpy(r->object_tg, object_tg, sizeof(r->object_tg));
   memcpy(r->mesh_tg, mesh_tg, sizeof(r->mesh_tg));
}

void
kosm_draw_mesh_indirect(mtl_render_encoder *encoder, uint64_t address,
                        const uint32_t object_tg[3], const uint32_t mesh_tg[3])
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   raster_flush(cb);
   struct kosm_s_draw_mesh_indirect *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_DRAW_MESH_INDIRECT,
                     KOSM_WORDS(struct kosm_s_draw_mesh_indirect), 0);
   r->indirect = kosm_u64_make(address);
   memcpy(r->object_tg, object_tg, sizeof(r->object_tg));
   memcpy(r->mesh_tg, mesh_tg, sizeof(r->mesh_tg));
}

void
mtl_draw_primitives(mtl_render_encoder *encoder,
                    enum mtl_primitive_type primitve_type,
                    uint32_t vertexStart, uint32_t vertexCount,
                    uint32_t instanceCount, uint32_t baseInstance)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   raster_flush(cb);
   if (instanceCount == 1 && baseInstance == 0) {
      struct kosm_s_draw_short *r = (void *)s_reserve(cb, sizeof(*r));
      r->hdr = KOSM_HDR(KOSM_OP_S_DRAW_SHORT, KOSM_WORDS(struct kosm_s_draw_short),
                       KOSM_DRAW_ARG(primitve_type, 0, 0));
      r->vertex_start = vertexStart;
      r->vertex_count = vertexCount;
   } else {
      struct kosm_s_draw *r = (void *)s_reserve(cb, sizeof(*r));
      r->hdr = KOSM_HDR(KOSM_OP_S_DRAW, KOSM_WORDS(struct kosm_s_draw),
                       KOSM_DRAW_ARG(primitve_type, 0, 0));
      r->vertex_start = vertexStart;
      r->vertex_count = vertexCount;
      r->instance_count = instanceCount;
      r->base_instance = baseInstance;
   }
}

void
mtl_draw_indexed_primitives(mtl_render_encoder *encoder,
                            enum mtl_primitive_type primitve_type,
                            uint32_t index_count,
                            enum mtl_index_type index_type,
                            uint64_t index_addr, uint64_t index_buffer_length,
                            uint32_t instance_count, int32_t base_vertex,
                            uint32_t base_instance)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   raster_flush(cb);
   if (instance_count != 1 || base_instance != 0) {
      struct kosm_s_draw_indexed *r = (void *)s_reserve(cb, sizeof(*r));
      r->hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDEXED,
                       KOSM_WORDS(struct kosm_s_draw_indexed),
                       KOSM_DRAW_ARG(primitve_type, index_type, 0));
      r->index_count = index_count;
      r->instance_count = instance_count;
      r->base_vertex = base_vertex;
      r->base_instance = base_instance;
      r->index_address = kosm_u64_make(index_addr);
      r->index_length = kosm_u64_make(index_buffer_length);
      return;
   }
   /* the short form: a base slot whose range ends where this one does */
   const uint64_t end = index_addr + index_buffer_length;
   unsigned slot = 4;
   for (unsigned s = 0; s < 4; s++) {
      if (cb->index_len[s] && index_addr >= cb->index_addr[s] &&
          cb->index_addr[s] + cb->index_len[s] == end &&
          index_addr - cb->index_addr[s] <= UINT32_MAX) {
         slot = s;
         break;
      }
   }
   if (slot == 4) {
      slot = cb->index_next++ & 3;
      cb->index_addr[slot] = index_addr;
      cb->index_len[slot] = index_buffer_length;
      struct kosm_s_index_base *b = (void *)s_reserve(cb, sizeof(*b));
      b->hdr = KOSM_HDR(KOSM_OP_S_INDEX_BASE, KOSM_WORDS(struct kosm_s_index_base),
                       slot);
      b->address = kosm_u64_make(index_addr);
      b->length = kosm_u64_make(index_buffer_length);
   }
   struct kosm_s_draw_indexed_short *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDEXED_SHORT,
                    KOSM_WORDS(struct kosm_s_draw_indexed_short),
                    KOSM_DRAW_ARG(primitve_type, index_type, slot));
   r->index_count = index_count;
   r->first_byte = (uint32_t)(index_addr - cb->index_addr[slot]);
   r->base_vertex = base_vertex;
}

void
mtl_draw_primitives_indirect(mtl_render_encoder *encoder,
                             enum mtl_primitive_type primitve_type,
                             uint64_t addr)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   if (!cb->dev->v13) {
      kosm_unsupported("indirect draws (S_DRAW_INDIRECT, 1.3)");
      cb->failed = true;
      return;
   }
   raster_flush(cb);
   struct kosm_s_indirect *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDIRECT, KOSM_WORDS(struct kosm_s_indirect),
                    KOSM_DRAW_ARG(primitve_type, 0, 0));
   r->indirect = kosm_u64_make(addr);
}

void
mtl_draw_indexed_primitives_indirect(mtl_render_encoder *encoder,
                                     enum mtl_primitive_type primitve_type,
                                     enum mtl_index_type index_type,
                                     uint64_t index_addr,
                                     uint64_t index_buffer_length,
                                     uint64_t addr)
{
   struct kosm_cmdbuf *cb = CB_OF(encoder);
   if (!cb->dev->v13) {
      kosm_unsupported("indirect draws (S_DRAW_INDEXED_INDIRECT, 1.3)");
      cb->failed = true;
      return;
   }
   raster_flush(cb);
   struct kosm_s_draw_indexed_indirect *r = (void *)s_reserve(cb, sizeof(*r));
   r->hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDEXED_INDIRECT,
                    KOSM_WORDS(struct kosm_s_draw_indexed_indirect),
                    KOSM_DRAW_ARG(primitve_type, index_type, 0));
   r->index_address = kosm_u64_make(index_addr);
   r->index_length = kosm_u64_make(index_buffer_length);
   r->indirect = kosm_u64_make(addr);
}

void
mtl_render_write_timestamp(mtl_render_encoder *encoder,
                           enum mtl_render_stages stage,
                           mtl_counter_heap *heap, uint32_t index)
{
   /* nothing on the Mac: the resolve writes the commit's end time */
}

void
mtl_render_set_color_store_action(mtl_render_encoder *encoder,
                                  enum mtl_store_action action, uint32_t index)
{
   s_word(CB_OF(encoder), KOSM_OP_S_STORE_ACTION,
          KOSM_STORE_ARG(0, index & 7, action));
}

void
mtl_render_set_depth_store_action(mtl_render_encoder *encoder,
                                  enum mtl_store_action action)
{
   s_word(CB_OF(encoder), KOSM_OP_S_STORE_ACTION, KOSM_STORE_ARG(1, 0, action));
}

void
mtl_render_set_stencil_store_action(mtl_render_encoder *encoder,
                                    enum mtl_store_action action)
{
   s_word(CB_OF(encoder), KOSM_OP_S_STORE_ACTION, KOSM_STORE_ARG(2, 0, action));
}

/* --- queues and commits -------------------------------------------------- */

static void
queue_destroy(struct kosm_object *object)
{
   struct kosm_queue *q = (struct kosm_queue *)object;
   struct kosm_device *dev = q->dev;
   kosm_device_poll(dev);
   pthread_mutex_lock(&dev->queue_lock);
   dev->queues[q->index] = NULL;
   pthread_mutex_unlock(&dev->queue_lock);
   util_dynarray_fini(&q->pending);
}

mtl_command_queue *
mtl_new_command_queue(mtl_device *device)
{
   struct kosm_device *dev = device;
   struct kosm_queue *q =
      kosm_object_new(sizeof(*q), KOSM_T_QUEUE, queue_destroy);
   if (!q)
      return NULL;
   q->dev = dev;
   util_dynarray_init(&q->pending, NULL);
   pthread_mutex_lock(&dev->queue_lock);
   uint32_t i = 0;
   while (i < dev->k.queues && dev->queues[i])
      i++;
   if (i == dev->k.queues) {
      pthread_mutex_unlock(&dev->queue_lock);
      fprintf(stderr, "kosm: the context has %u queues, all in use\n",
              dev->k.queues);
      free(q);
      return NULL;
   }
   q->index = i;
   q->commit_no = LOAD_ACQ(&dev->k.header->completed[i]);
   dev->queues[i] = q;
   pthread_mutex_unlock(&dev->queue_lock);
   return q;
}

void
mtl_command_queue_add_residency_set(mtl_command_queue *cmd_queue,
                                    mtl_residency_set *set)
{
}

void
mtl_command_queue_remove_residency_set(mtl_command_queue *cmd_queue,
                                       mtl_residency_set *set)
{
}

static void
commit_options_destroy(struct kosm_object *object)
{
   util_dynarray_fini(&((struct kosm_commit_options *)object)->feedback);
}

mtl_commit_options *
mtl_new_commit_options(void)
{
   struct kosm_commit_options *o = kosm_object_new(
      sizeof(*o), KOSM_T_COMMIT_OPTIONS, commit_options_destroy);
   if (o)
      util_dynarray_init(&o->feedback, NULL);
   return o;
}

void
mtl_commit_options_add_feedback_handler(mtl_commit_options *options,
                                        mtl_feedback_handler_callback callback,
                                        void *data)
{
   struct kosm_commit_options *o = options;
   struct kosm_feedback f = {callback, data};
   util_dynarray_append(&o->feedback, f);
}

/* A shared event's value as its slot has it. An event that took a slot
 * another event had (sync_new) counts from that one's highest value on. */
static uint64_t
sync_slot_value(const struct kosm_sync *s, uint64_t value)
{
   return value > UINT64_MAX - s->base ? UINT64_MAX : s->base + value;
}

static void
sync_reaches(struct kosm_sync *s, uint64_t slot_value)
{
   uint64_t prev = __atomic_load_n(&s->high, __ATOMIC_RELAXED);
   while (slot_value > prev &&
          !__atomic_compare_exchange_n(&s->high, &prev, slot_value, false,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      ;
}

static void
queue_event(struct kosm_queue *q, uint32_t op, struct kosm_sync *s,
            uint64_t value)
{
   value = sync_slot_value(s, value);
   if (op == KOSM_OP_QUEUE_SIGNAL)
      sync_reaches(s, value);
   struct kosm_queue_event r = {
      .hdr = KOSM_HDR(op, KOSM_WORDS(struct kosm_queue_event), q->index),
      .event = s->n.h.id,
      .value = kosm_u64_make(value),
   };
   kosm_ring_write(q->dev, &r, sizeof(r), true);
}

void
mtl_signal_event(mtl_command_queue *queue, mtl_event *event, uint64_t value)
{
   queue_event(queue, KOSM_OP_QUEUE_SIGNAL, event, value);
}

void
mtl_wait_for_event(mtl_command_queue *queue, mtl_event *event, uint64_t value)
{
   queue_event(queue, KOSM_OP_QUEUE_WAIT, event, value);
}

/* A command buffer that could not be recorded whole is never handed to the
 * helper as it is (its stream stopped where recording failed and the
 * helper read on into the chunk's stale bytes, a GPU restart on the Mac).
 * Its first chunk becomes an empty stream, so the commit still numbers in
 * order and signals; the commit's feedback says the device is lost. */
static bool
stream_neuter(struct kosm_cmdbuf *cb)
{
   if (!cb->failed && cb->ended && cb->at)
      return false;
   if (!util_dynarray_num_elements(&cb->chunks, struct kosm_chunk)) {
      struct kosm_chunk c;
      if (kosm_chunk_get(cb->dev, &c)) {
         util_dynarray_append(&cb->chunks, c);
         cb->first = (struct kosm_ref){c.region->base.id, c.offset};
      }
   }
   if (util_dynarray_num_elements(&cb->chunks, struct kosm_chunk)) {
      const struct kosm_chunk *c = util_dynarray_begin(&cb->chunks);
      uint32_t *p = (uint32_t *)(c->region->base.cpu + c->offset);
      p[0] = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin),
                     KOSM_STREAM_DIALECT_KK);
      p[1] = 0;
      p[2] = KOSM_HDR(KOSM_OP_S_END, 1, 0);
      cb->first = (struct kosm_ref){c->region->base.id, c->offset};
   }
   cb->failed = true;
   cb->at = cb->end = NULL; /* nothing more goes into it */
   fprintf(stderr, "kosm: a command buffer that could not be recorded whole "
                   "is not run; the device is lost\n");
   return true;
}

void
mtl_command_queue_commit(mtl_command_queue *queue,
                         mtl_command_buffer **command_buffers, uint32_t count,
                         mtl_commit_options *options)
{
   struct kosm_queue *q = queue;
   struct kosm_device *dev = q->dev;
   struct kosm_commit_options *o = options;
   const bool feedback =
      o && util_dynarray_num_elements(&o->feedback, struct kosm_feedback);

   kosm_device_poll(dev);
   bool any_failed = false;
   for (uint32_t first = 0; first < count; first += 16) {
      const uint32_t n = MIN2(count - first, 16);
      struct kosm_cmdbuf **cbs = (struct kosm_cmdbuf **)command_buffers + first;
      bool failed = false;
      for (uint32_t i = 0; i < n; i++)
         failed |= stream_neuter(cbs[i]);
      any_failed |= failed;
      const bool last = first + n == count;
      /* a part with timestamps wants its completion record: the end time
       * */
      bool stamped = false;
      for (uint32_t i = 0; i < n; i++)
         stamped |= util_dynarray_num_elements(&cbs[i]->stamps, uint64_t *) != 0;
      const bool want = (feedback && last) || stamped;
      /* W6: at most compl_count commits with feedback in flight */
      if (want) {
         for (;;) {
            pthread_mutex_lock(&dev->queue_lock);
            bool room = dev->feedback_in_flight < dev->k.compl_count;
            uint64_t tail = dev->compl_tail;
            pthread_mutex_unlock(&dev->queue_lock);
            if (room)
               break;
            if (kosm_wait(dev, KOSM_WAIT_COMPL, 0, tail, 1000000000ll) == -EIO)
               break;
            kosm_device_poll(dev);
         }
      }

      struct kosm_pending *p = calloc(1, sizeof(*p));
      if (!p)
         return;
      p->queue = q->index;
      p->feedback = want;
      /* only the last part calls back: it carries every part's failure */
      p->failed = failed || (any_failed && last);
      util_dynarray_init(&p->callbacks, NULL);
      util_dynarray_init(&p->recs, NULL);
      util_dynarray_init(&p->stamps, NULL);
      if (feedback && last)
         util_dynarray_append_dynarray(&p->callbacks, &o->feedback);
      for (uint32_t i = 0; stamped && i < n; i++)
         util_dynarray_append_dynarray(&p->stamps, &cbs[i]->stamps);

      uint32_t words[4 + 2 * 16];
      struct kosm_commit *c = (void *)words;
      struct kosm_ref *refs = (void *)(c + 1);
      for (uint32_t i = 0; i < n; i++) {
         refs[i] = cbs[i]->first;
         if (cbs[i]->rec) {
            pthread_mutex_lock(&dev->life_lock);
            cbs[i]->rec->in_flight++;
            pthread_mutex_unlock(&dev->life_lock);
            util_dynarray_append(&p->recs, cbs[i]->rec);
         }
      }

      pthread_mutex_lock(&dev->ring_lock);
      /* gates (acquire fences) before the commit they hold */
      struct kosm_queue_event gates[KOSM_WSI_MAX_GATES];
      uint32_t ngates =
         kosm_wsi_gates_take(&q->gates, q->index, gates, KOSM_WSI_MAX_GATES);
      for (uint32_t i = 0; i < ngates; i++) {
         void *g = kosm_ring_reserve(dev, sizeof(gates[i]));
         memcpy(g, &gates[i], sizeof(gates[i]));
         kosm_ring_commit(dev, false);
      }
      p->commit_no = ++q->commit_no;
      c->hdr = KOSM_HDR(KOSM_OP_COMMIT, 4 + 2 * n,
                       q->index | (n - 1) << 4 |
                          (p->feedback ? KOSM_COMMIT_FEEDBACK : 0) << 8);
      c->pad = 0;
      c->commit_no = kosm_u64_make(p->commit_no);
      pthread_mutex_lock(&dev->queue_lock);
      util_dynarray_append(&q->pending, p);
      if (p->feedback)
         dev->feedback_in_flight++;
      dev->last_commit_no[q->index] = p->commit_no;
      kosm_drain_start(dev);
      pthread_cond_broadcast(&dev->queue_cond);
      pthread_mutex_unlock(&dev->queue_lock);
      void *r = kosm_ring_reserve(dev, 16 + 8 * n);
      memcpy(r, words, 16 + 8 * n);
      kosm_ring_commit(dev, true);
      const uint64_t pos = dev->head;
      pthread_mutex_unlock(&dev->ring_lock);
      for (uint32_t i = 0; i < n; i++) {
         cbs[i]->committed = true;
         cbs[i]->last_commit_pos = pos;
      }
   }
}

/* A CPU store at submit time would race earlier dispatches, including
 * those ordered before an unbind by a semaphore wait. Publish the page
 * state on the mapping queue, before its signal events. */
static bool
sparse_publish_pages(struct kosm_queue *q, struct kosm_buffer *table,
                     uint32_t first, uint32_t count, bool mapped)
{
   struct kosm_cmdbuf *cb = mtl_new_command_buffer(q->dev);
   if (!cb)
      return false;
   mtl_begin_command_buffer(cb, NULL);
   mtl_compute_encoder *enc = mtl_new_compute_command_encoder(cb);
   if (!enc) {
      mtl_release(cb);
      return false;
   }
   mtl_barrier_after_queue_stages(enc, MTL_STAGE_ALL, MTL_STAGE_BLIT);
   bool ok = true;
   struct kosm_s_fill_buffer *fill = (void *)s_reserve(cb, sizeof(*fill));
   *fill = (struct kosm_s_fill_buffer){
      .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer),
                      mapped ? 0xff : 0),
      .dst = buffer_ref(cb, table, (uint64_t)first * sizeof(uint32_t), &ok),
      .length = count * sizeof(uint32_t),
   };
   mtl_barrier_after_stages(enc, MTL_STAGE_BLIT, MTL_STAGE_ALL);
   mtl_end_encoding(enc);
   mtl_release(enc);
   mtl_end_command_buffer(cb);
   if (ok && !cb->failed) {
      mtl_command_buffer *cmd = cb;
      mtl_command_queue_commit(q, &cmd, 1, NULL);
   }
   ok = ok && cb->committed && !cb->failed;
   mtl_release(cb);
   return ok;
}

bool
kosm_sparse_bind(mtl_command_queue *queue, mtl_buffer *buffer,
                 uint32_t first_page, uint32_t page_count, uint32_t heap_page)
{
   struct kosm_queue *q = queue;
   struct kosm_device *dev = q->dev;
   struct kosm_buffer *b = buffer;
   if (!kosm_device_ok(dev))
      return false;

   struct {
      struct kosm_commit commit;
      struct kosm_sparse_buffer_range range;
   } rec = {
      .commit.hdr = KOSM_HDR(KOSM_OP_COMMIT, KOSM_WORDS(rec),
                             q->index | (KOSM_COMMIT_SPARSE_BUFFER << 8)),
      .range = { .buffer = b->sparse.id, .first_page = first_page,
                 .page_count = page_count, .heap_page = heap_page },
   };

   pthread_mutex_lock(&dev->ring_lock);
   rec.commit.commit_no = kosm_u64_make(++q->commit_no);
   memcpy(kosm_ring_reserve(dev, sizeof(rec)), &rec, sizeof(rec));
   kosm_ring_commit(dev, true);
   pthread_mutex_lock(&dev->queue_lock);
   dev->last_commit_no[q->index] = q->commit_no;
   pthread_mutex_unlock(&dev->queue_lock);
   pthread_mutex_unlock(&dev->ring_lock);
   if (b->page_map && !sparse_publish_pages(q, b->page_map, first_page, page_count,
                                             heap_page != KOSM_SPARSE_UNMAP))
      return false;
   return kosm_device_ok(dev);
}

void
mtl_command_queue_wait_for_drawable(mtl_command_queue *queue, void *drawable)
{
   kosm_unsupported("CAMetalLayer drawables");
}

void
mtl_command_queue_signal_drawable(mtl_command_queue *queue, void *drawable)
{
   kosm_unsupported("CAMetalLayer drawables");
}

/* --- fences in and out (kosm_wsi.c) --------------------------------------- */

int
mtl_device_get_last_fence(mtl_device *device)
{
   struct kosm_device *dev = device;
   pthread_mutex_lock(&dev->queue_lock);
   uint64_t no = dev->last_commit_no[0];
   pthread_mutex_unlock(&dev->queue_lock);
   kosm_publish(dev);
   return kosm_wsi_last_fence(&dev->k, 0, no);
}

bool
mtl_device_add_fence_in(mtl_device *device, int fd)
{
   struct kosm_device *dev = device;
   struct kosm_queue *q = dev->queues[0];
   if (!q)
      return false;
   pthread_mutex_lock(&dev->ring_lock);
   bool ok = kosm_wsi_fence_in(&dev->k, &q->gates, fd);
   pthread_mutex_unlock(&dev->ring_lock);
   return ok;
}

/* --- sync objects -------------------------------------------------------- */

/* Event slots beyond which a slot is not used again: an event that was
 * taken that far (a timeline's values are the program's) leaves no room
 * above it. */
#define KOSM_EVENT_SLOT_HIGH_MAX (1ull << 62)

static void
sync_destroy(struct kosm_object *object)
{
   struct kosm_sync *s = (struct kosm_sync *)object;
   struct kosm_device *dev = s->n.dev;
   kosm_hobj_release(dev, &s->n.h);
   if (s->kind == KOSM_SYNC_SHARED_EVENT) {
      /* No record names the event from here on. Those written before may
       * still raise the slot, but to nothing above `high`. */
      struct kosm_free_event_slot f = {
         .slot = s->slot,
         .high = MAX2(__atomic_load_n(&s->high, __ATOMIC_RELAXED),
                      __atomic_load_n(&s->last_set, __ATOMIC_RELAXED)),
      };
      if (f.high < KOSM_EVENT_SLOT_HIGH_MAX) {
         pthread_mutex_lock(&dev->id_lock);
         util_dynarray_append(&dev->free_event_slots, f);
         pthread_mutex_unlock(&dev->id_lock);
      }
   }
}

static struct kosm_sync *
sync_new(struct kosm_device *dev, uint32_t kind)
{
   uint32_t slot = 0;
   uint64_t base = 0;
   if (kind == KOSM_SYNC_SHARED_EVENT) {
      /* A slot no event had yet, while there is one. Then the slot of an
       * event that is gone: the helper only ever raises a slot (max), so
       * the old event's value stays in it, and the new event counts from
       * the highest value the old one was ever asked to reach (`base`,
       * added to every value that goes out and taken from every value
       * read). A program that makes a fence or a semaphore an image would
       * otherwise have none after 4032 of them (every Vulkan sync object
       * is a shared event). */
      const uint32_t ours = dev->k.events_count > KOSM_GUEST_GATE_SLOTS
                               ? dev->k.events_count - KOSM_GUEST_GATE_SLOTS
                               : 0;
      bool have = false;
      pthread_mutex_lock(&dev->id_lock);
      if (dev->next_event_slot < ours) {
         slot = dev->next_event_slot++;
         have = true;
      } else if (util_dynarray_num_elements(&dev->free_event_slots,
                                            struct kosm_free_event_slot)) {
         struct kosm_free_event_slot f = util_dynarray_pop(
            &dev->free_event_slots, struct kosm_free_event_slot);
         slot = f.slot;
         base = f.high;
         have = true;
      }
      pthread_mutex_unlock(&dev->id_lock);
      if (!have) {
         fprintf(stderr, "kosm: no event slot left (%u)\n", ours);
         return NULL;
      }
   }
   uint32_t id = kosm_new_id(dev, false);
   if (!id)
      return NULL;
   struct kosm_sync *s = kosm_object_new(sizeof(*s), KOSM_T_SYNC, sync_destroy);
   if (!s)
      return NULL;
   s->n.dev = dev;
   s->n.h.id = id;
   s->kind = kind;
   s->slot = slot;
   s->base = base;
   s->last_set = base;
   s->high = base;
   struct kosm_create_sync r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(struct kosm_create_sync),
                     kind),
      .id = id,
      .slot = slot,
   };
   kosm_ring_write(dev, &r, sizeof(r), false);
   return s;
}

mtl_fence *
mtl_new_fence(mtl_device *device)
{
   return sync_new(device, KOSM_SYNC_FENCE);
}

mtl_event *
mtl_new_event(mtl_device *device)
{
   return sync_new(device, KOSM_SYNC_EVENT);
}

mtl_shared_event *
mtl_new_shared_event(mtl_device *device)
{
   return sync_new(device, KOSM_SYNC_SHARED_EVENT);
}

uint64_t
mtl_shared_event_get_signaled_value(mtl_shared_event *event_handle)
{
   struct kosm_sync *s = event_handle;
   uint64_t v = LOAD_ACQ(&s->n.dev->k.events[s->slot]);
   uint64_t own = __atomic_load_n(&s->last_set, __ATOMIC_RELAXED);
   v = MAX2(v, own);
   return v > s->base ? v - s->base : 0;
}

void
mtl_shared_event_set_signaled_value(mtl_shared_event *event_handle,
                                    uint64_t value)
{
   struct kosm_sync *s = event_handle;
   value = sync_slot_value(s, value);
   sync_reaches(s, value);
   uint64_t prev = __atomic_load_n(&s->last_set, __ATOMIC_RELAXED);
   while (value > prev &&
          !__atomic_compare_exchange_n(&s->last_set, &prev, value, false,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      ;
   struct kosm_event_set r = {
      .hdr = KOSM_HDR(KOSM_OP_EVENT_SET, KOSM_WORDS(struct kosm_event_set), 0),
      .event = s->n.h.id,
      .value = kosm_u64_make(value),
   };
   kosm_ring_write(s->n.dev, &r, sizeof(r), true);
}

int
mtl_shared_event_wait_until_signaled_value(mtl_shared_event *event_handle,
                                           uint64_t value, uint64_t timeout_ms)
{
   struct kosm_sync *s = event_handle;
   struct kosm_device *dev = s->n.dev;
   if (mtl_shared_event_get_signaled_value(s) >= value)
      return 1;
   int64_t timeout = timeout_ms >= (uint64_t)INT64_MAX / 1000000
                        ? -1
                        : (int64_t)(timeout_ms * 1000000);
   int ret = kosm_wait(dev, KOSM_WAIT_EVENT, s->slot,
                       sync_slot_value(s, value), timeout);
   kosm_device_poll(dev);
   return ret == 0;
}
