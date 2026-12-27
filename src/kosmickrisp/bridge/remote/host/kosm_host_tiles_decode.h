/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Tiled resources (kosm_tiles.h; PROTOCOL.md, "Tiled resources"): the
 * records' checks, and what lies behind each tile. Part of kosm_host_decode.c.
 *
 * The table is the ring thread's. It is brought up to date when a commit is
 * read, not when it runs: on one queue commits run in the order they were
 * read, and nothing is let go before the commit that replaces it is complete.
 * Two queues have no such order. A tile that is changed from another queue
 * while its last change is still under way may end with either heap behind it,
 * so the heap that was there stays until the resource dies (held).
 *
 * A twin (KOSM_TEXTURE_CODES) has none of this: no heap of the guest's is ever
 * behind it, but the context's twin_tile.
 */

#ifndef DIV_ROUND_UP
#define DIV_ROUND_UP(a, b) (((a) + (b) - 1) / (b))
#endif
#ifndef MIN2
#define MIN2(a, b) ((a) < (b) ? (a) : (b))
#endif

static bool
tiles_offered(const struct kh_ctx *c)
{
   return c->host->dp->caps.features2 & KOSM_FEATURE2_TILES;
}

static void
tile_heap_drop(struct kh_obj *heap, uint64_t refs)
{
   heap->holds -= refs - 1;
   kh_obj_release(heap);
}

/* The resource's last commit is complete. */
static void
tiles_free(struct kh_obj *o)
{
   struct kh_tiles *t = o->tiles;
   o->tiles = NULL;
   for (uint32_t i = 0; t->mapped; i++) {
      struct kh_obj *heap = t->tile[i].heap;
      if (!heap)
         continue;
      uint32_t n = 1;
      while (n < t->mapped && t->tile[i + 1].heap == heap)
         i++, n++;
      t->mapped -= n;
      tile_heap_drop(heap, n);
   }
   for (uint32_t i = 0; i < t->held_count; i++)
      tile_heap_drop(t->held[i], 1);
   if (o->ctx)
      o->ctx->tiles_total -= t->count;
   free(t->tail_on);
   free(t->tail_mapped);
   free(t->held);
   free(t->tile);
   free(t);
}

/* t's levels are filled in; per_slice and count follow. */
static uint32_t
tiles_attach(struct kh_ctx *c, struct kh_obj *o, const struct kh_tiles *layout)
{
   uint64_t n = 0;
   if (!c->tiles_ready) {
      void *own[2];
      if (!kh_x_tiles_own(c->host->device, own))
         return KOSM_ERR_NO_MEMORY; /* without it nothing could be taken back */
      mtl_residency_set_add_allocation(c->residency, own[0]);
      mtl_residency_set_add_allocation(c->residency, own[1]);
      c->residency_dirty = c->tiles_ready = true;
   }
   const bool twin = layout->flags & KOSM_TEXTURE_CODES;
   if (twin && !c->twin_tile) {
      c->twin_tile = kh_x_new_tile_heap(c->host->device, KOSM_TILE_BYTES);
      if (!c->twin_tile)
         return KOSM_ERR_NO_MEMORY;
      mtl_residency_set_add_allocation(c->residency, c->twin_tile);
      c->residency_dirty = true;
   }
   struct kh_tiles *t = malloc(sizeof(*t));
   if (!t)
      return KOSM_ERR_NO_MEMORY;
   *t = *layout;
   for (uint32_t l = 0; l < t->levels; l++) {
      t->first[l] = (uint32_t)n;
      n += (uint64_t)t->width[l] * t->height[l];
   }
   t->per_slice = (uint32_t)n;
   n *= t->slices; /* a slice has less than 2^31 tiles, and there are 2048 */
   if (!n || n > KOSM_MAX_RESOURCE_TILES || n > KOSM_MAX_CONTEXT_TILES - c->tiles_total) {
      kh_why(c, "%llu tiles, %u in the context", (unsigned long long)n, c->tiles_total);
      free(t);
      return KOSM_ERR_LIMIT;
   }
   t->count = (uint32_t)n;
   const bool tail = twin && t->tail < t->levels;
   if (!twin)
      t->tile = calloc(n, sizeof(*t->tile));
   if (tail) {
      t->tail_on = calloc((uint64_t)t->slices * t->width[t->tail], 1);
      t->tail_mapped = calloc(t->slices, sizeof(*t->tail_mapped));
   }
   if ((!twin && !t->tile) || (tail && (!t->tail_on || !t->tail_mapped))) {
      free(t->tail_on);
      free(t->tail_mapped);
      free(t->tile);
      free(t);
      return KOSM_ERR_NO_MEMORY;
   }
   c->tiles_total += t->count;
   o->tiles = t;
   return KOSM_ERR_NONE;
}

static void
tiled_resident(struct kh_ctx *c, struct kh_obj *o)
{
   o->resident = 1;
   mtl_residency_set_add_allocation(c->residency, o->mtl);
   c->residency_dirty = true;
}

static uint32_t
create_tile_heap(struct kh_ctx *c, const struct kosm_create_heap *r)
{
   const uint64_t size = kosm_u64_get(r->size);
   if (!tiles_offered(c))
      return KOSM_ERR_OP;
   if (r->storage_mode != 2 || !size || size % KOSM_TILE_BYTES ||
       size > c->host->dp->caps.max_buffer_length)
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, r->id, KH_HEAP, &o);
   if (err)
      return err;
   o->size = size;
   o->tile_heap = true;
   o->holds = 1;
   /* without memory it still stands, empty: a buffer placed in it answers
    * so in its value, and a mapping is refused */
   o->mtl = kh_x_new_tile_heap(c->host->device, size);
   if (o->mtl)
      tiled_resident(c, o);
   return publish(c, o);
}

static uint32_t
create_tiled_buffer(struct kh_ctx *c, const struct kosm_create_buffer *b)
{
   const uint64_t size = kosm_u64_get(b->size);
   if (!tiles_offered(c))
      return KOSM_ERR_OP;
   if (b->id >= c->values_count)
      return KOSM_ERR_ID;
   if (b->heap_id || kosm_u64_get(b->offset) || b->options != 0x20 || !size ||
       size % KOSM_TILE_BYTES || size > c->host->dp->caps.max_buffer_length)
      return KOSM_ERR_RANGE;
   struct kh_obj *o;
   uint32_t err = new_obj(c, b->id, KH_BUFFER, &o);
   if (err)
      return err;
   const struct kh_tiles layout = {
      .slices = 1, .levels = 1,
      .width = {(uint32_t)MIN2(size / KOSM_TILE_BYTES, UINT32_MAX)}, .height = {1},
   };
   err = tiles_attach(c, o, &layout);
   if (err) {
      kh_obj_release(o);
      return err;
   }
   o->mtl = kh_x_new_tiled_buffer(c->host->device, size);
   const uint64_t gpu = o->mtl ? mtl_buffer_get_gpu_address(o->mtl) : 0;
   if (o->mtl) {
      o->gpu = gpu;
      o->size = size;
      if (!buf_range_add(c, o)) {
         kh_obj_release(o);
         return KOSM_ERR_NO_MEMORY;
      }
      tiled_resident(c, o);
   }
   err = publish(c, o);
   value_write(c, b->id, b->serial, gpu,
               err ? err : gpu ? KOSM_ERR_NONE : KOSM_ERR_NO_MEMORY);
   return err;
}

static bool
tiled_written(const struct kosm_create_texture *t)
{
   return t->usage & (MTL_TEXTURE_USAGE_SHADER_WRITE | MTL_TEXTURE_USAGE_SHADER_ATOMIC);
}

/* A shader that asks a tiled texture which shaders may write for residency codes can
 * fault the GPU. The helper does not see what a shader asks. So it makes no such
 * texture for a guest that has not made the twin to ask in its place: one that never
 * heard of it, or that lost it on the way. */
static struct kh_obj *
tiled_twin(struct kh_ctx *c, const struct kosm_create_texture *t)
{
   struct kh_obj *twin = t->linear_stride ? kh_obj_get(c, t->linear_stride, KH_TEXTURE) : NULL;
   return twin && twin->mtl && twin->tiles && (twin->tiles->flags & KOSM_TEXTURE_CODES) &&
          twin->width == t->width && twin->height == t->height && twin->layers == t->layers &&
          twin->levels == t->levels && twin->type == t->type && twin->format == t->pixel_format ? twin : NULL;
}

/* Beside create_texture()'s own checks. */
static uint32_t
tiled_texture_check(struct kh_ctx *c, const struct kosm_create_texture *t)
{
   const struct kh_format *f = kh_format(t->pixel_format);
   if (!tiles_offered(c))
      return KOSM_ERR_OP;
   const bool type = t->type == MTL_TEXTURE_TYPE_2D || t->type == MTL_TEXTURE_TYPE_2D_ARRAY ||
                     t->type == MTL_TEXTURE_TYPE_CUBE || t->type == MTL_TEXTURE_TYPE_CUBE_ARRAY;
   /* depth yes, stencil no: Metal keeps it as a plane of its own */
   const bool format = f && (f->cls < KH_FMT_DEPTH || t->pixel_format == MTL_PIXEL_FORMAT_Z16_UNORM ||
                             t->pixel_format == MTL_PIXEL_FORMAT_Z32_FLOAT);
   if (!type || !format || t->samples != 1 || (t->flags != KOSM_TEXTURE_TILED && t->flags != (KOSM_TEXTURE_TILED | KOSM_TEXTURE_BLOCKS) &&
        t->flags != (KOSM_TEXTURE_TILED | KOSM_TEXTURE_CODES)) ||
       t->memory.region != KOSM_REGION_PRIVATE || t->memory.offset ||
       (t->linear_stride && (!tiled_written(t) || (t->flags & KOSM_TEXTURE_CODES)))) {
      kh_why(c, "a tiled texture of this type, format, sample count, flags or memory");
      return KOSM_ERR_RANGE;
   }
   if ((t->flags & KOSM_TEXTURE_BLOCKS) &&
       (f->bytes != 8 || f->cls >= KH_FMT_DEPTH || t->levels != 1 || t->width % 128 || t->height % 64 ||
        (t->type != MTL_TEXTURE_TYPE_2D && t->type != MTL_TEXTURE_TYPE_2D_ARRAY))) {
      kh_why(c, "a tiled texture of blocks of this type, format or size");
      return KOSM_ERR_RANGE;
   }
   if ((t->flags & KOSM_TEXTURE_CODES) && !tiled_written(t)) {
      kh_why(c, "a twin for the codes of a texture that needs none");
      return KOSM_ERR_RANGE;
   }
   return KOSM_ERR_NONE;
}

static uint32_t
tiled_texture_new(struct kh_ctx *c, const struct kosm_create_texture *t, struct kh_obj *o)
{
   const bool cube = t->type == MTL_TEXTURE_TYPE_CUBE || t->type == MTL_TEXTURE_TYPE_CUBE_ARRAY;
   uint64_t layout = 0;
   if (tiled_written(t) && !(t->flags & KOSM_TEXTURE_CODES)) {
      struct kh_obj *twin = tiled_twin(c, t);
      if (!twin) {
         kh_log(c->host, KOSM_HOST_LOG_WARN, "ctx %u: no tiled texture %u that shaders write without its twin",
                c->index, t->id);
         return KOSM_ERR_NONE; /* its value says that there is none */
      }
      lies_under(o, twin);
   }
   o->mtl = kh_x_new_tiled_texture(c->host->device, t, &layout);
   if (!o->mtl)
      return KOSM_ERR_NONE; /* its value says so */
   const uint32_t tail = MIN2(kosm_tiled_tail_level(layout), t->levels);
   struct kh_tiles n = {.slices = t->layers * (cube ? 6u : 1u), .levels = tail,
                        .flags = t->flags, .tail = (uint8_t)tail};
   for (uint32_t l = 0; l < tail; l++) {
      n.width[l] = DIV_ROUND_UP(minify(t->width, l), kosm_tiled_width(layout));
      n.height[l] = DIV_ROUND_UP(minify(t->height, l), kosm_tiled_height(layout));
   }
   if (tail < t->levels) {
      n.width[tail] = kosm_tiled_tail_tiles(layout);
      n.height[tail] = 1;
      n.levels++;
   }
   const uint32_t err = tiles_attach(c, o, &n);
   if (!err)
      tiled_resident(c, o);
   return err;
}

static uint32_t
query_tiled_texture(struct kh_ctx *c, const struct kosm_query_tiled_texture *q, uint32_t arg)
{
   if (arg || !tiles_offered(c))
      return KOSM_ERR_OP;
   if (!q->slot || q->slot >= c->values_count)
      return KOSM_ERR_ID;
   const struct kosm_create_texture t = {
      .width = q->width, .height = q->height, .depth = 1, .layers = q->layers,
      .pixel_format = q->pixel_format, .type = q->type, .samples = 1, .levels = q->levels,
      .usage = q->usage, .flags = KOSM_TEXTURE_TILED, .memory = {KOSM_REGION_PRIVATE, 0},
   };
   uint32_t err = tiled_texture_check(c, &t);
   if (!err)
      err = texture_shape_check(c, &t);
   if (err)
      return err;
   uint64_t layout = 0;
   void *mtl = kh_x_new_tiled_texture(c->host->device, &t, &layout);
   if (mtl)
      mtl_release(mtl);
   c->pass_extra += 16;
   value_write(c, q->slot, q->serial, mtl ? layout : 0, mtl ? KOSM_ERR_NONE : KOSM_ERR_RANGE);
   return KOSM_ERR_NONE;
}

/* The resource and heap of one operation, if it is all inside them. */
static uint32_t
tile_op_check(struct kh_ctx *c, const struct kosm_tile_op *op, struct kh_obj **resource,
              struct kh_obj **heap)
{
   struct kh_obj *o = kh_obj_get(c, op->resource, KH_NONE), *h = NULL;
   if (!o || !o->mtl || !o->tiles) {
      kh_why(c, "%u is no live tiled resource", op->resource);
      return KOSM_ERR_ID;
   }
   const struct kh_tiles *t = o->tiles;
   if (op->slice >= t->slices || op->level >= t->levels || !op->width || !op->height ||
       op->x >= t->width[op->level] || op->width > t->width[op->level] - op->x ||
       op->y >= t->height[op->level] || op->height > t->height[op->level] - op->y) {
      kh_why(c, "tiles %u+%u, %u+%u of level %u, slice %u of resource %u", op->x, op->width,
             op->y, op->height, op->level, op->slice, op->resource);
      return KOSM_ERR_RANGE;
   }
   if (op->heap) {
      h = kh_obj_get(c, op->heap, KH_HEAP);
      if (!h || !h->tile_heap || !h->mtl) {
         kh_why(c, "%u is no live heap of tiles", op->heap);
         return KOSM_ERR_ID;
      }
      const uint64_t end = op->heap_tile + (uint64_t)op->width * op->height;
      if (end > h->size / KOSM_TILE_BYTES) {
         kh_why(c, "tiles to %llu of heap %u", (unsigned long long)end, op->heap);
         return KOSM_ERR_RANGE;
      }
   } else if (op->heap_tile) {
      return KOSM_ERR_RANGE;
   }
   *resource = o;
   *heap = h;
   return KOSM_ERR_NONE;
}

/* The tile's hold on the heap goes over to the resource, for which one is enough. */
static bool
tiles_hold(struct kh_tiles *t, struct kh_obj *heap)
{
   for (uint32_t i = 0; i < t->held_count; i++)
      if (t->held[i] == heap) {
         heap->holds--; /* never the last: that is the resource's */
         return true;
      }
   if (t->held_count == t->held_cap) {
      const uint32_t cap = t->held_cap ? 2 * t->held_cap : 4;
      void *p = realloc(t->held, cap * sizeof(*t->held));
      if (!p)
         return false;
      t->held = p;
      t->held_cap = cap;
   }
   t->held[t->held_count++] = heap;
   return true;
}

/* Heaps that tiles leave with a commit, let go when it is complete. */
struct kh_tiles_left {
   struct kh_obj *heap;
   uint64_t refs;
};

static void
tiles_left_bury(struct kh_ctx *c, struct kh_tiles_left *left)
{
   if (!left->refs)
      return;
   struct kh_grave *g = calloc(1, sizeof(*g));
   if (g) { /* else the heap stays for good, as in kh_bury() */
      g->obj = left->heap;
      g->obj_refs = left->refs;
      bury_grave(c, g);
   }
   left->refs = 0;
}

/* After the commit was handed over: its graves then wait for it. */
static void
tile_op_note(struct kh_ctx *c, struct kh_obj *o, struct kh_obj *heap,
             const struct kosm_tile_op *op, uint32_t queue, uint64_t no,
             const uint64_t *done, struct kh_tiles_left *left)
{
   struct kh_tiles *t = o->tiles;
   const uint64_t now = (uint64_t)queue << 60 | no;
   for (uint32_t y = 0; y < op->height; y++) {
      struct kh_tile *tile = t->tile + (uint64_t)op->slice * t->per_slice + t->first[op->level] +
                             (uint64_t)(op->y + y) * t->width[op->level] + op->x;
      for (uint32_t x = 0; x < op->width; x++, tile++) {
         struct kh_obj *old = tile->heap;
         const uint32_t last_queue = (uint32_t)(tile->last >> 60);
         const bool open = tile->last && last_queue != queue &&
                           (tile->last & (UINT64_MAX >> 4)) > done[last_queue];
         if (old) {
            t->mapped--;
            if (open) {
               /* without room to note it, the heap keeps this reference for good */
               tiles_hold(t, old);
            } else {
               if (left->heap != old)
                  tiles_left_bury(c, left);
               left->heap = old;
               left->refs++;
            }
         }
         tile->heap = heap;
         tile->last = now;
         if (heap) {
            heap->holds++;
            t->mapped++;
         }
      }
   }
}

static uint32_t
commit_tiles(struct kh_ctx *c, const uint32_t *rec, uint32_t words, uint32_t arg, uint64_t end)
{
   const struct kosm_commit *cm = (const void *)rec;
   const uint32_t queue = arg & 0xf, flags = arg >> 8;
   const uint32_t each = KOSM_WORDS(struct kosm_tile_op);
   const uint32_t body = words - KOSM_WORDS(*cm), count = body / each;
   if (!tiles_offered(c) || words <= KOSM_WORDS(*cm) || body % each || (arg >> 4 & 0xf) ||
       count > KOSM_TILE_OPS_MAX || cm->pad ||
       (flags & ~(KOSM_COMMIT_FEEDBACK | KOSM_COMMIT_TILES)))
      return KOSM_ERR_OP;
   if (queue >= c->queues)
      return KOSM_ERR_RANGE;
   kh_staged_flush(c);
   const uint64_t no = kosm_u64_get(cm->commit_no);
   if (no != c->q[queue].handed + 1 || no >> 60)
      return KOSM_ERR_RANGE;

   struct kh_work *w = calloc(1, sizeof(*w));
   struct kh_tile_batch *b = malloc(sizeof(*b));
   struct kh_obj *resource[KOSM_TILE_OPS_MAX], *heap[KOSM_TILE_OPS_MAX];
   uint32_t err = w && b ? KOSM_ERR_NONE : KOSM_ERR_NO_MEMORY;
   uint64_t touched = 0;
   for (uint32_t i = 0; !err && i < count; i++) {
      memcpy(&b->ops[i].op, rec + KOSM_WORDS(*cm) + i * each, sizeof(b->ops[i].op));
      err = tile_op_check(c, &b->ops[i].op, &resource[i], &heap[i]);
      b->ops[i].resource = resource[i];
      if (!err) {
         struct kh_tiles *t = resource[i]->tiles;
         b->ops[i].flags = t->flags;
         b->ops[i].tail = t->tail;
         if (t->flags & KOSM_TEXTURE_CODES)
            b->ops[i].heap = kh_twin_tail(t, &b->ops[i].op, heap[i] != NULL) ? c->twin_tile : NULL;
         else
            b->ops[i].heap = heap[i] ? heap[i]->mtl : NULL;
      }
      touched += (uint64_t)b->ops[i].op.width * b->ops[i].op.height;
   }
   if (err) {
      free(b);
      free(w);
      return err;
   }
   b->count = count;
   w->op = KOSM_OP_COMMIT;
   w->flags = flags;
   w->commit_no = no;
   w->ring_end = end;
   w->tiles = b;
   if (c->residency_dirty) {
      mtl_residency_set_commit(c->residency);
      c->residency_dirty = false;
   }
   uint64_t done[KOSM_MAX_QUEUES] = {0};
   pthread_mutex_lock(&c->compl_lock);
   for (uint32_t q = 0; q < c->queues; q++)
      done[q] = c->q[q].done_upto;
   pthread_mutex_unlock(&c->compl_lock);
   /* the work is the encode thread's from here on */
   struct kosm_tile_op ops[KOSM_TILE_OPS_MAX];
   for (uint32_t i = 0; i < count; i++)
      ops[i] = b->ops[i].op;
   err = hand(c, queue, w);
   if (err)
      return err;
   struct kh_tiles_left left = {0};
   for (uint32_t i = 0; i < count; i++)
      if (resource[i]->tiles->tile)
         tile_op_note(c, resource[i], heap[i], &ops[i], queue, no, done, &left);
   tiles_left_bury(c, &left);
   c->pass_extra += (uint32_t)MIN2(touched / 1024, 1u << 16);
   atomic_fetch_add(&c->host->st.commits, 1);
   atomic_fetch_add_explicit(&c->commits_made, 1, memory_order_relaxed);
   return KOSM_ERR_NONE;
}
