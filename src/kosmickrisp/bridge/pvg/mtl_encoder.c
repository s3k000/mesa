/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_encoder.h: an encoder writes one wire segment, render or compute; a
 * copy on Metal 4's compute encoder closes the compute segment and goes into
 * a blit segment. KosmicKrisp sets a render pass's store actions when the
 * pass ends, and render command 26, which starts the segment, carries them,
 * so a render encoder keeps its commands and writes the segment at its end.
 *
 * The argument table's addresses become a buffer and an offset at an index
 * (render 125 and 110, compute 203) when a draw or a dispatch is encoded.
 * Everything of the device that a shader reaches by number is named by
 * useResource (render 137) at the start of a render segment.
 */

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_encoder.h"

#include "pvg_finalize.h"
#include "pvg_private.h"
#include "pvg_render.h"

#include "util/u_atomic.h"

#include <stdlib.h>
#include <string.h>

/* Memory for the arguments of 4096 draws with a base instance: a command
 * buffer's first heap of them. One that is full is kept until the command
 * buffer is begun again, and a next one of twice its size is written, up to
 * PVG_ARGS_MOST_BYTES each. */
#define PVG_ARGS_BYTES (64u * 1024u)
#define PVG_ARGS_MOST_BYTES (1024u * 1024u)

/* The most resources a segment names, emitted in batches of PVG_USE_BATCH;
 * a segment may name no more than the device's submit takes either. The
 * Linux kernel driver takes 8000 a submit, as many as a render segment of
 * Counter-Strike 2 names on de_dust2 (every buffer object, then the
 * textures its sets reach). Windows takes 7168. */
#define PVG_USE_BATCH 4096
#ifdef _WIN32
#define PVG_MOST_USED 7168
#else
#define PVG_MOST_USED 8192
#endif
#define PVG_USE_BATCHES (((PVG_MOST_USED) + (PVG_USE_BATCH) - 1) / (PVG_USE_BATCH))

/* What a render encoder keeps until its end. */
enum render_op_kind {
   OP_PIPELINE,
   OP_DEPTH_STENCIL,
   OP_VERTEX_BUFFER,
   OP_FRAGMENT_BUFFER,
   OP_VIEWPORT,
   OP_SCISSOR,
   OP_CULL,
   OP_WINDING,
   OP_FILL_MODE,
   OP_STENCIL_REFERENCE,
   OP_DRAW,
   OP_DRAW_INDEXED,
   OP_DRAW_INDIRECT,
   OP_DRAW_INDEXED_INDIRECT,
   OP_VISIBILITY,
   OP_DEPTH_BIAS,
   OP_DEPTH_CLIP_MODE,
   OP_VIEWPORTS,
   OP_SCISSORS,
};

struct render_op {
   enum render_op_kind kind;
   union {
      uint32_t id;
      struct {
         uint32_t index, buffer;
         uint64_t offset;
      } bind;
      double viewport[6];
      uint64_t scissor[4];
      uint32_t value[2];
      float bias[3];
      struct {
         uint32_t offset, count; /* into the encoder's lists */
      } list;
      struct {
         uint32_t primitive;
         uint64_t start, count, instances;
      } draw;
      struct {
         uint32_t primitive, index_type, buffer;
         uint64_t count, offset, instances, base_instance;
         int64_t base_vertex;
      } indexed;
      struct {
         uint32_t primitive, index_type, index_buffer, buffer;
         uint64_t index_offset, offset;
      } indirect;
      struct {
         uint32_t mode;
         uint64_t offset;
         /* Whose heap the offset is counted in: the pass's own visibility
          * buffer, or the one mtl_set_visibility_result_buffer named. Pages
          * of the device's table, never let go before a command buffer. */
         struct pvg_buffer *buffer;
      } visibility;
   };
};

struct pvg_render_encoder {
   struct pvg_encoder e;
   struct pvg_render_pass pass; /* a copy, with its textures retained */
   struct util_dynarray ops;    /* struct render_op */
   struct util_dynarray lists;  /* several viewports' or scissors' numbers */
   /* Where the visibility modes set from now on write, when it is not the
    * pass's visibility buffer (mtl_set_visibility_result_buffer). */
   struct pvg_buffer *visibility;
};

struct pvg_compute_encoder {
   struct pvg_encoder e;
   uint32_t pipeline; /* to set again after a blit segment */
   uint32_t threadgroup_memory[4];
   uint32_t emitted_bound;
   uint32_t emitted_bound_rw;
   bool emitted_all;
};

void
pvg_command_buffer_release_held(struct pvg_command_buffer *cmd)
{
   util_dynarray_foreach(&cmd->held, struct pvg_object *, object)
      mtl_release(*object);
   util_dynarray_clear(&cmd->held);
}

static void
add_op(struct pvg_render_encoder *encoder, struct render_op op)
{
   util_dynarray_append(&encoder->ops, op);
}

/* The argument table at the moment of a draw or a dispatch: a buffer and an
 * offset for each address that changed. */
static void
sync_table(struct pvg_encoder *encoder, struct pvg_render_encoder *render)
{
   struct pvg_argument_table *table = encoder->table;
   if (table == NULL)
      return;
   for (uint32_t b = 0; b < table->count; b++) {
      uint64_t address = table->addresses[b];
      if (address == 0)
         continue;
      uint64_t offset = 0;
      struct pvg_heap *heap =
         pvg_device_heap_at(encoder->cmd->dev, address, &offset);
      if (heap == NULL) {
         pvg_warn_once("an address in the argument table lies in no heap");
         encoder->cmd->failed = true;
         continue;
      }
      for (unsigned stage = 0; stage < 2; stage++) {
         if (render == NULL && stage == 1)
            break;
         if (render && !(encoder->table_stages & (1u << stage)))
            continue;
         if (encoder->bound_valid[stage][b] &&
             encoder->bound_object[stage][b] == heap->id &&
             encoder->bound_offset[stage][b] == offset)
            continue;
         encoder->bound_valid[stage][b] = true;
         encoder->bound_object[stage][b] = heap->id;
         encoder->bound_offset[stage][b] = offset;
         if (render) {
            add_op(render, (struct render_op){
                              .kind = stage == 0 ? OP_VERTEX_BUFFER
                                                 : OP_FRAGMENT_BUFFER,
                              .bind = {b, heap->id, offset},
                           });
         } else {
            pvg_wire_set_buffer(&encoder->cmd->wire, b, heap->id, offset);
         }
      }
   }
}

/* What a shader may reach by number: every heap and every texture of the
 * device, but the scratch page and a surface's texture. Each is named by
 * the segment and so in its submit's list; a surface's texture is listed
 * too, but stays out of useResource: it has no resource id, and a shader
 * reads it through a view (use_surface_views). False when there are more
 * than a submit can name: the command buffer is then failed. */
static bool
pvg_use_all_env(void)
{
   static int force_use_all = -1;
   if (force_use_all < 0) {
      const char *v = getenv("KK_PVG_USE_ALL");
      force_use_all = (v && v[0] == '1' && v[1] == '\0') ? 1 : 0;
   }
   return force_use_all != 0;
}

void
pvg_encoder_set_bound_tracking(void *encoder)
{
   struct pvg_encoder *e = encoder;
   if (e)
      e->has_bound_tracking = true;
}

void
pvg_encoder_set_use_all(void *encoder)
{
   struct pvg_encoder *e = encoder;
   if (e)
      e->use_all = true;
}

static inline bool
encoder_has_id(const struct util_dynarray *arr, const uint64_t *bits,
               uint32_t words, uint32_t id)
{
   if (id == 0)
      return false;
   if (bits == NULL) {
      const uint32_t *cur = arr->data;
      uint32_t n = util_dynarray_num_elements(arr, uint32_t);
      for (uint32_t i = 0; i < n; i++) {
         if (cur[i] == id)
            return true;
      }
      return false;
   }
   uint32_t word = id >> 6;
   return word < words && (bits[word] & (1ull << (id & 63u))) != 0;
}

static inline void
encoder_add_id_to(struct pvg_encoder *e, struct util_dynarray *arr,
                  uint64_t **bits_ptr, uint32_t *words_ptr, uint32_t id)
{
   if (id == 0 || e->use_all)
      return;
   /* A descriptor set's number whose image or buffer is gone: Vulkan lets
    * the set hold it while no shader reads it. */
   if (!pvg_device_is_resource(e->cmd->dev, id)) {
      pvg_count(e->cmd->dev, PVG_COUNT_use_gone, 1);
      return;
   }
   if (*bits_ptr == NULL) {
      uint32_t *cur = arr->data;
      uint32_t n = util_dynarray_num_elements(arr, uint32_t);
      for (uint32_t i = 0; i < n; i++) {
         if (cur[i] == id)
            return;
      }
      if (n < 16u) {
         util_dynarray_append(arr, id);
         return;
      }
      uint32_t max_id = id;
      for (uint32_t i = 0; i < n; i++) {
         if (cur[i] > max_id)
            max_id = cur[i];
      }
      uint32_t min_words = MAX2(e->cmd->dev->max_objects, 1024u) / 64u + 1u;
      uint32_t new_words = MAX2(min_words, (max_id >> 6) + 64u);
      uint64_t *bits = calloc(new_words, sizeof(uint64_t));
      if (bits == NULL) {
         e->use_all = true;
         return;
      }
      for (uint32_t i = 0; i < n; i++)
         bits[cur[i] >> 6] |= 1ull << (cur[i] & 63u);
      *bits_ptr = bits;
      *words_ptr = new_words;
   }
   uint32_t word = id >> 6;
   if (word >= *words_ptr) {
      uint32_t min_words = MAX2(e->cmd->dev->max_objects, 1024u) / 64u + 1u;
      uint32_t new_words = MAX2(min_words, word + 64u);
      uint64_t *new_bits = realloc(*bits_ptr, new_words * sizeof(uint64_t));
      if (new_bits == NULL) {
         e->use_all = true;
         return;
      }
      memset(new_bits + *words_ptr, 0,
             (new_words - *words_ptr) * sizeof(uint64_t));
      *bits_ptr = new_bits;
      *words_ptr = new_words;
   }
   uint64_t bit = 1ull << (id & 63u);
   if ((*bits_ptr)[word] & bit)
      return;
   (*bits_ptr)[word] |= bit;
   util_dynarray_append(arr, id);
}

void
pvg_encoder_use_resource_id(void *encoder, uint32_t id)
{
   struct pvg_encoder *e = encoder;
   if (e == NULL || e->use_all)
      return;
   encoder_add_id_to(e, &e->bound_ids, &e->bound_bits, &e->bound_bits_words,
                     id);
}

void
pvg_encoder_use_resource_ids(void *encoder, const uint32_t *ids,
                             uint32_t count)
{
   struct pvg_encoder *e = encoder;
   if (e == NULL || e->use_all)
      return;
   if (count > 0 &&
       !util_dynarray_ensure_cap(&e->bound_ids,
                                 e->bound_ids.size + count * sizeof(uint32_t))) {
      e->use_all = true;
      return;
   }
   for (uint32_t i = 0; i < count; i++) {
      encoder_add_id_to(e, &e->bound_ids, &e->bound_bits, &e->bound_bits_words,
                        ids[i]);
      if (e->use_all)
         return;
   }
}

void
pvg_encoder_use_vs_resource_ids(void *encoder, const uint32_t *ids,
                                uint32_t count)
{
   struct pvg_encoder *e = encoder;
   if (e == NULL || e->use_all)
      return;
   if (count > 0 &&
       !util_dynarray_ensure_cap(&e->bound_vs_ids,
                                 e->bound_vs_ids.size +
                                    count * sizeof(uint32_t))) {
      e->use_all = true;
      return;
   }
   for (uint32_t i = 0; i < count; i++) {
      encoder_add_id_to(e, &e->bound_vs_ids, &e->bound_vs_bits,
                        &e->bound_vs_bits_words, ids[i]);
      if (e->use_all)
         return;
   }
}

void
pvg_encoder_use_rw_resource_ids(void *encoder, const uint32_t *ids,
                                uint32_t count)
{
   struct pvg_encoder *e = encoder;
   if (e == NULL || e->use_all)
      return;
   if (count > 0 &&
       !util_dynarray_ensure_cap(&e->bound_rw_ids,
                                 e->bound_rw_ids.size +
                                    count * sizeof(uint32_t))) {
      e->use_all = true;
      return;
   }
   for (uint32_t i = 0; i < count; i++) {
      encoder_add_id_to(e, &e->bound_rw_ids, &e->bound_rw_bits,
                        &e->bound_rw_bits_words, ids[i]);
      if (e->use_all)
         return;
   }
}

bool
pvg_encoder_has_cached_set(void *encoder, const void *set, uint32_t gen,
                           uint8_t stages)
{
   struct pvg_encoder *e = encoder;
   if (e == NULL || set == NULL)
      return false;
   for (uint32_t i = 0; i < e->cached_set_count; i++) {
      if (e->cached_sets[i] == set && e->cached_gens[i] == gen &&
          (e->cached_stages[i] & stages) == stages)
         return true;
   }
   return false;
}

void
pvg_encoder_cache_set(void *encoder, const void *set, uint32_t gen,
                      uint8_t stages)
{
   struct pvg_encoder *e = encoder;
   if (e == NULL || set == NULL)
      return;
   for (uint32_t i = 0; i < e->cached_set_count; i++) {
      if (e->cached_sets[i] == set) {
         if (e->cached_gens[i] == gen) {
            e->cached_stages[i] |= stages;
         } else {
            e->cached_gens[i] = gen;
            e->cached_stages[i] = stages;
         }
         return;
      }
   }
   if (e->cached_set_count < PVG_ENCODER_SET_CACHE) {
      uint32_t idx = e->cached_set_count++;
      e->cached_sets[idx] = set;
      e->cached_gens[idx] = gen;
      e->cached_stages[idx] = stages;
      return;
   }
   uint32_t idx = e->cached_set_next;
   e->cached_set_next = (e->cached_set_next + 1u) % PVG_ENCODER_SET_CACHE;
   e->cached_sets[idx] = set;
   e->cached_gens[idx] = gen;
   e->cached_stages[idx] = stages;
}

/* useResource, render 137 and compute 135, counted for KK_PVG_STATS=path. */
static void
use_resources(struct pvg_command_buffer *cmd, const uint32_t *ids,
              uint32_t count, uint32_t usage, uint32_t stages)
{
   pvg_count(cmd->dev, PVG_COUNT_use_entries, count);
   pvg_wire_use_resources(&cmd->wire, ids, count, usage, stages);
}

static void
use_compute_resources(struct pvg_command_buffer *cmd, const uint32_t *ids,
                      uint32_t count, uint32_t usage)
{
   pvg_count(cmd->dev, PVG_COUNT_use_entries, count);
   pvg_wire_use_compute_resources(&cmd->wire, ids, count, usage);
}

static bool
reachable(struct pvg_command_buffer *cmd, uint32_t *ids, uint32_t most,
          uint32_t *count)
{
   struct pvg_device *dev = cmd->dev;
   uint32_t n = 0, total = 0;
   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->heaps, struct pvg_heap *, heap) {
      if (*heap == dev->scratch)
         continue;
      if (n < most)
         ids[n] = (*heap)->id;
      n++;
      total++;
      pvg_command_buffer_use(cmd, (*heap)->id, true);
   }
   util_dynarray_foreach(&dev->textures, struct pvg_texture *, texture) {
      if (!(*texture)->surface && p_atomic_read(&(*texture)->resource_id) == 0)
         continue;
      pvg_command_buffer_use(cmd, (*texture)->id, false);
      total++;
      /* A surface's texture is an attachment, or a blit's. */
      if ((*texture)->surface)
         continue;
      if (n < most)
         ids[n] = (*texture)->id;
      n++;
   }
   simple_mtx_unlock(&dev->lock);
   *count = MIN2(n, most);
   /* The submit's list, with the surfaces, is held to the device's number
    * at the commit. */
   if (total > most) {
      pvg_warn_once("a segment would name %u resources, and a submit takes %u",
                    total, most);
      cmd->failed = true;
      return false;
   }
   return true;
}

/* useResource, render 137, for what a shader reaches by number.
 * MTLResourceUsageRead | Write, MTLRenderStageVertex | Fragment. */
static void
use_everything(struct pvg_command_buffer *cmd)
{
   uint32_t limit = MIN2(cmd->dev->max_resources, PVG_MOST_USED);
   uint32_t *ids = limit ? malloc(limit * sizeof(*ids)) : NULL;
   uint32_t count = 0;
   if (ids == NULL) {
      cmd->failed = true;
      return;
   }
   if (reachable(cmd, ids, limit, &count)) {
      for (uint32_t off = 0; off < count; off += PVG_USE_BATCH) {
         uint32_t batch = MIN2(PVG_USE_BATCH, count - off);
         use_resources(cmd, ids + off, batch, 3, 3);
      }
      pvg_count(cmd->dev, PVG_COUNT_use_all, count);
   }
   free(ids);
}

/* The most views over surfaces a render segment names, as many numbers as
 * one useResource was seen to take. A compositor has one or two for each
 * buffer of each client that draws with the GPU, and for each buffer of a
 * screen it reads back. */
#define PVG_MOST_SURFACE_VIEWS 256

/* The surface a texture or a view lies over, or NULL. */
static struct pvg_heap *
surface_of(struct pvg_texture *texture)
{
   while (texture && texture->parent)
      texture = texture->parent;
   return texture && texture->surface ? texture->heap : NULL;
}

/* useResource for the views over surfaces' textures, which a fragment
 * shader reaches by number: MTLResourceUsageRead, MTLRenderStageFragment, as
 * tools/pvg-wire's surface-view-handle names one. A view of a surface the
 * pass draws into is left out: the pass may not read what it writes. A
 * kernel of a compute segment reaches none, as none was held against the
 * helper there.
 *
 * The command buffer holds the object of each view it names until it is
 * begun again: a segment names every such view of the device, also those
 * their maker lets go of before the segment has run (pvg_surface_view). */
static void
use_surface_views(struct pvg_command_buffer *cmd,
                  const struct pvg_render_pass *pass, const uint32_t *bound,
                  uint32_t bound_count, bool all_bound)
{
   struct pvg_device *dev = cmd->dev;
   uint32_t ids[PVG_MOST_SURFACE_VIEWS];
   uint32_t n = 0, left_out = 0;
   /* Only views over a surface whose texture the segment's descriptors
    * name, as with the textures themselves (KK_PVG_SURFACE_VIEWS=all: every
    * view). */
   uint64_t *map = NULL;
   if (dev->surface_views_bound && !all_bound) {
      if (cmd->bound_map == NULL)
         cmd->bound_map =
            calloc(DIV_ROUND_UP(dev->max_objects, 64), sizeof(uint64_t));
      map = cmd->bound_map;
      for (uint32_t i = 0; map && i < bound_count; i++) {
         if (bound[i] < dev->max_objects)
            map[bound[i] >> 6] |= 1ull << (bound[i] & 63u);
      }
   }

   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->surface_views, struct pvg_surface_view *,
                         view) {
      struct pvg_heap *surface = surface_of((*view)->texture);
      bool drawn = false;
      for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS && !drawn; i++)
         drawn = surface_of(pass->attachments[i].texture) == surface ||
                 surface_of(pass->attachments[i].resolve) == surface;
      if (drawn)
         continue;
      uint32_t texture = (*view)->texture ? (*view)->texture->id : 0;
      if (map && !(texture < dev->max_objects &&
                   (map[texture >> 6] >> (texture & 63u)) & 1u))
         continue;
      if (n == ARRAY_SIZE(ids)) {
         left_out++;
         continue;
      }
      struct pvg_object *held = mtl_retain(*view);
      util_dynarray_append(&cmd->held, held);
      ids[n++] = (*view)->id;
   }
   simple_mtx_unlock(&dev->lock);
   for (uint32_t i = 0; map && i < bound_count; i++) {
      if (bound[i] < dev->max_objects)
         map[bound[i] >> 6] = 0;
   }
   if (left_out)
      pvg_warn_once("a segment names %u views over surfaces, and %u more are "
                    "not read by its shaders",
                    n, left_out);
   pvg_count(dev, PVG_COUNT_use_surface, n);
   if (n)
      use_resources(cmd, ids, n, 1, 2);
}

void
pvg_encoder_use_heaps(struct pvg_encoder *encoder)
{
   use_everything(encoder->cmd);
}

static void
encoder_destroy(struct pvg_object *object)
{
   struct pvg_encoder *encoder = (struct pvg_encoder *)object;
   if (encoder->kind == PVG_ENCODER_RENDER) {
      struct pvg_render_encoder *render = (struct pvg_render_encoder *)encoder;
      for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
         mtl_release(render->pass.attachments[i].texture);
         mtl_release(render->pass.attachments[i].resolve);
      }
      mtl_release(render->pass.visibility);
      util_dynarray_fini(&render->ops);
      util_dynarray_fini(&render->lists);
   }
   util_dynarray_fini(&encoder->bound_ids);
   free(encoder->bound_bits);
   util_dynarray_fini(&encoder->bound_vs_ids);
   free(encoder->bound_vs_bits);
   util_dynarray_fini(&encoder->bound_rw_ids);
   free(encoder->bound_rw_bits);
   mtl_release(encoder->table);
   mtl_release(encoder->cmd);
}

static uint32_t
texture_id(struct pvg_texture *texture)
{
   return texture ? texture->render_id : 0;
}

/* What a texture is listed as: the texture a view is of, or for a texture
 * over a buffer (operation 9, mtl_heap.c) the buffer's heap, since such a
 * texture is no resource of its own and the kernel driver refuses it in a
 * list. */
static uint32_t
resource_of(struct pvg_texture *texture)
{
   while (texture->parent)
      texture = texture->parent;
   if (texture->linear)
      return texture->heap->id;
   return texture->id;
}

/* An attachment of a 3D texture names a depth plane where KosmicKrisp says
 * a slice (a 2D view of a 3D image, kk_image.c). */
static void
plane_of_3d(struct pvg_wire_attachment *attachment, struct pvg_texture *texture,
            struct pvg_texture *resolve)
{
   struct pvg_texture *base = texture && texture->parent ? texture->parent : texture;
   if (base && base->desc.type == MTL_TEXTURE_TYPE_3D) {
      attachment->depth_plane = attachment->slice;
      attachment->slice = 0;
   }
   base = resolve && resolve->parent ? resolve->parent : resolve;
   if (base && base->desc.type == MTL_TEXTURE_TYPE_3D) {
      attachment->resolve_depth_plane = attachment->resolve_slice;
      attachment->resolve_slice = 0;
   }
}

/* The texture that holds a Depth32Float_Stencil8's stencil (mtl_heap.c), or
 * the texture itself. */
static struct pvg_texture *
stencil_plane(struct pvg_texture *texture)
{
   if (texture == NULL)
      return NULL;
   struct pvg_texture *base = texture->parent ? texture->parent : texture;
   return base->stencil ? base->stencil : texture;
}

/* What a render segment's start takes before its commands: the segment's
 * head, command 26 of 592 bytes, batched useResource commands and
 * another of the views over surfaces. The state set again comes on top. */
#define PVG_RENDER_START                                                       \
   (8 + 592 + PVG_USE_BATCHES * 16 + 4 * PVG_MOST_USED + 16 +                  \
    4 * PVG_MOST_SURFACE_VIEWS)

/* The state an encoder has set before a given command, to set again at the
 * start of a segment that goes on with a pass. */
struct render_state {
   const struct render_op *pipeline, *depth_stencil, *viewport, *scissor,
      *cull, *winding, *fill_mode, *stencil, *visibility, *depth_bias,
      *clip_mode;
   const struct render_op *vertex[PVG_TABLE_BINDINGS],
      *fragment[PVG_TABLE_BINDINGS];
};

static void
keep_state(struct render_state *state, const struct render_op *op)
{
   switch (op->kind) {
   case OP_PIPELINE: state->pipeline = op; break;
   case OP_DEPTH_STENCIL: state->depth_stencil = op; break;
   /* One viewport or several, and one scissor or several: the last set. */
   case OP_VIEWPORT:
   case OP_VIEWPORTS: state->viewport = op; break;
   case OP_SCISSOR:
   case OP_SCISSORS: state->scissor = op; break;
   case OP_DEPTH_BIAS: state->depth_bias = op; break;
   case OP_DEPTH_CLIP_MODE: state->clip_mode = op; break;
   case OP_CULL: state->cull = op; break;
   case OP_WINDING: state->winding = op; break;
   case OP_FILL_MODE: state->fill_mode = op; break;
   case OP_STENCIL_REFERENCE: state->stencil = op; break;
   case OP_VISIBILITY: state->visibility = op; break;
   case OP_VERTEX_BUFFER:
      if (op->bind.index < PVG_TABLE_BINDINGS)
         state->vertex[op->bind.index] = op;
      break;
   case OP_FRAGMENT_BUFFER:
      if (op->bind.index < PVG_TABLE_BINDINGS)
         state->fragment[op->bind.index] = op;
      break;
   default:
      break;
   }
}

static void
write_op(struct pvg_wire *wire, const struct pvg_render_encoder *render,
         const struct render_op *op)
{
   switch (op->kind) {
   case OP_PIPELINE:
      pvg_wire_set_render_pipeline(wire, op->id);
      break;
   case OP_DEPTH_STENCIL:
      pvg_wire_set_depth_stencil(wire, op->id);
      break;
   case OP_VERTEX_BUFFER:
      pvg_wire_set_vertex_buffer(wire, op->bind.index, op->bind.buffer,
                                 op->bind.offset);
      break;
   case OP_FRAGMENT_BUFFER:
      pvg_wire_set_fragment_buffer(wire, op->bind.index, op->bind.buffer,
                                   op->bind.offset);
      break;
   case OP_VIEWPORT:
      pvg_wire_set_viewport(wire, op->viewport[0], op->viewport[1],
                            op->viewport[2], op->viewport[3], op->viewport[4],
                            op->viewport[5]);
      break;
   case OP_SCISSOR:
      pvg_wire_set_scissor(wire, op->scissor[0], op->scissor[1],
                           op->scissor[2], op->scissor[3]);
      break;
   case OP_CULL:
      pvg_wire_set_cull_mode(wire, op->value[0]);
      break;
   case OP_WINDING:
      pvg_wire_set_front_facing(wire, op->value[0]);
      break;
   case OP_FILL_MODE:
      pvg_wire_set_triangle_fill_mode(wire, op->value[0]);
      break;
   case OP_STENCIL_REFERENCE:
      pvg_wire_set_stencil_reference(wire, op->value[0], op->value[1]);
      break;
   case OP_DRAW:
      if (op->draw.instances == 1)
         pvg_wire_draw(wire, op->draw.primitive, op->draw.start,
                       op->draw.count);
      else
         pvg_wire_draw_instanced(wire, op->draw.primitive, op->draw.start,
                                 op->draw.count, op->draw.instances);
      break;
   case OP_DRAW_INDEXED:
      pvg_wire_draw_indexed_base(wire, op->indexed.primitive, op->indexed.count,
                                 op->indexed.index_type, op->indexed.buffer,
                                 op->indexed.offset, op->indexed.instances,
                                 op->indexed.base_vertex,
                                 op->indexed.base_instance);
      break;
   case OP_DRAW_INDIRECT:
      pvg_wire_draw_indirect(wire, op->indirect.primitive, op->indirect.buffer,
                             op->indirect.offset);
      break;
   case OP_DRAW_INDEXED_INDIRECT:
      pvg_wire_draw_indexed_indirect(
         wire, op->indirect.primitive, op->indirect.index_type,
         op->indirect.index_buffer, op->indirect.index_offset,
         op->indirect.buffer, op->indirect.offset);
      break;
   case OP_VISIBILITY:
      pvg_wire_set_visibility_result_mode(wire, op->visibility.mode,
                                          op->visibility.offset);
      break;
   case OP_DEPTH_BIAS:
      pvg_wire_set_depth_bias(wire, op->bias[0], op->bias[1], op->bias[2]);
      break;
   case OP_DEPTH_CLIP_MODE:
      pvg_wire_set_depth_clip_mode(wire, op->value[0]);
      break;
   case OP_VIEWPORTS:
      pvg_wire_set_viewports(
         wire,
         (const double(*)[6])((const uint8_t *)render->lists.data +
                              op->list.offset),
         op->list.count);
      break;
   case OP_SCISSORS:
      pvg_wire_set_scissors(
         wire,
         (const uint64_t(*)[4])((const uint8_t *)render->lists.data +
                                op->list.offset),
         op->list.count);
      break;
   }
}

/* How many bytes a command takes: written once into memory of its own. The
 * longest is render 131 with 16 viewports, 788 bytes. */
static size_t
op_size(const struct pvg_render_encoder *render, const struct render_op *op)
{
   uint8_t bytes[1024];
   struct pvg_wire scratch;
   pvg_wire_init(&scratch, bytes, sizeof(bytes));
   scratch.open = true;
   write_op(&scratch, render, op);
   return scratch.failed ? sizeof(bytes) : scratch.used;
}

static size_t
state_size(const struct pvg_render_encoder *render,
           const struct render_state *state)
{
   size_t size = 0;
   const struct render_op *ops[] = {
      state->pipeline,  state->depth_stencil, state->viewport,
      state->scissor,   state->cull,          state->winding,
      state->fill_mode, state->stencil,       state->visibility,
      state->depth_bias, state->clip_mode,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++)
      size += ops[i] ? op_size(render, ops[i]) : 0;
   for (unsigned b = 0; b < PVG_TABLE_BINDINGS; b++) {
      size += state->vertex[b] ? op_size(render, state->vertex[b]) : 0;
      size += state->fragment[b] ? op_size(render, state->fragment[b]) : 0;
   }
   return size;
}

static void
write_state(struct pvg_wire *wire, const struct pvg_render_encoder *render,
            const struct render_state *state)
{
   const struct render_op *ops[] = {
      state->pipeline,  state->depth_stencil, state->viewport,
      state->scissor,   state->cull,          state->winding,
      state->fill_mode, state->stencil,       state->visibility,
      state->depth_bias, state->clip_mode,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      if (ops[i])
         write_op(wire, render, ops[i]);
   }
   for (unsigned b = 0; b < PVG_TABLE_BINDINGS; b++) {
      if (state->vertex[b])
         write_op(wire, render, state->vertex[b]);
      if (state->fragment[b])
         write_op(wire, render, state->fragment[b]);
   }
}

static bool
op_draws(const struct render_op *op)
{
   return op->kind == OP_DRAW || op->kind == OP_DRAW_INDEXED ||
          op->kind == OP_DRAW_INDIRECT ||
          op->kind == OP_DRAW_INDEXED_INDIRECT;
}

/* A visibility mode that counts into its buffer. */
static bool
op_counts(const struct render_op *op)
{
   return op->kind == OP_VISIBILITY &&
          op->visibility.mode != MTL_VISIBILITY_RESULT_MODE_DISABLED;
}

/* Whether a draw comes at or after command `from` before another visibility
 * mode is set: whether the mode set before `from` still counts anything. */
static bool
visibility_goes_on(const struct render_op *ops, uint32_t from, uint32_t count)
{
   for (uint32_t i = from; i < count; i++) {
      if (ops[i].kind == OP_VISIBILITY)
         return false;
      if (op_draws(&ops[i]))
         return true;
   }
   return false;
}

static bool
render_has_draw(const struct pvg_render_encoder *render)
{
   util_dynarray_foreach(&render->ops, struct render_op, op) {
      switch (op->kind) {
      case OP_DRAW:
      case OP_DRAW_INDEXED:
      case OP_DRAW_INDIRECT:
      case OP_DRAW_INDEXED_INDIRECT:
         return true;
      default:
         break;
      }
   }
   return false;
}

static bool
collect_render_ids(struct pvg_render_encoder *render, uint32_t **ids_out,
                   uint32_t *id_count_out, uint32_t *rw_count_out,
                   uint32_t *wire_rw_count_out, uint32_t *wire_vs_count_out,
                   uint32_t **surf_out, uint32_t *surf_count_out,
                   uint32_t *heap_count_out)
{
   struct pvg_command_buffer *cmd = render->e.cmd;
   struct pvg_device *dev = cmd->dev;
   if (!render_has_draw(render)) {
      *ids_out = NULL;
      *id_count_out = 0;
      *rw_count_out = 0;
      *wire_rw_count_out = 0;
      *wire_vs_count_out = 0;
      *surf_out = NULL;
      *surf_count_out = 0;
      *heap_count_out = 0;
      return true;
   }
   uint32_t limit = MIN2(dev->max_resources, PVG_MOST_USED);
   bool use_all =
      render->e.use_all || !render->e.has_bound_tracking || pvg_use_all_env();

   if (limit > cmd->scratch_ids_cap) {
      uint32_t *tmp = realloc(cmd->scratch_ids, limit * sizeof(*tmp));
      if (tmp == NULL) {
         cmd->failed = true;
         return false;
      }
      cmd->scratch_ids = tmp;
      cmd->scratch_ids_cap = limit;
   }
   uint32_t *ids = cmd->scratch_ids;
   if (ids == NULL) {
      cmd->failed = true;
      return false;
   }
   uint32_t *surf_ids = NULL;
   uint32_t surf_n = 0, surf_cap = 0;
   uint32_t n = 0, total = 0;

   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->heaps, struct pvg_heap *, heap) {
      if (*heap == dev->scratch)
         continue;
      if (n < limit)
         ids[n] = (*heap)->id;
      n++;
      total++;
   }
   uint32_t heap_count = MIN2(n, limit);
   if (use_all) {
      util_dynarray_foreach(&dev->textures, struct pvg_texture *, texture) {
         if (!(*texture)->surface &&
             p_atomic_read(&(*texture)->resource_id) == 0)
            continue;
         total++;
         if ((*texture)->surface) {
            if (surf_n == surf_cap) {
               uint32_t new_cap = surf_cap ? surf_cap * 2 : 32;
               uint32_t *tmp = realloc(surf_ids, new_cap * sizeof(*tmp));
               if (tmp) {
                  surf_ids = tmp;
                  surf_cap = new_cap;
               }
            }
            if (surf_n < surf_cap)
               surf_ids[surf_n++] = (*texture)->id;
            continue;
         }
         if (n < limit)
            ids[n] = (*texture)->id;
         n++;
      }
   }
   simple_mtx_unlock(&dev->lock);

   uint32_t rw_count = heap_count;
   uint32_t vs_count = 0;
   if (!use_all) {
      util_dynarray_foreach(&render->e.bound_rw_ids, uint32_t, bid) {
         if (n < limit)
            ids[n] = *bid;
         n++;
         total++;
      }
      rw_count = MIN2(n, limit);
      util_dynarray_foreach(&render->e.bound_vs_ids, uint32_t, bid) {
         if (encoder_has_id(&render->e.bound_rw_ids, render->e.bound_rw_bits,
                            render->e.bound_rw_bits_words, *bid))
            continue;
         if (n < limit)
            ids[n] = *bid;
         n++;
         total++;
      }
      vs_count = MIN2(n, limit) - rw_count;
      util_dynarray_foreach(&render->e.bound_ids, uint32_t, bid) {
         if (encoder_has_id(&render->e.bound_rw_ids, render->e.bound_rw_bits,
                            render->e.bound_rw_bits_words, *bid) ||
             encoder_has_id(&render->e.bound_vs_ids, render->e.bound_vs_bits,
                            render->e.bound_vs_bits_words, *bid))
            continue;
         if (n < limit)
            ids[n] = *bid;
         n++;
         total++;
      }
   }

   if (total > limit) {
      pvg_warn_once("a segment would name %u resources, and a submit takes %u",
                    total, limit);
      free(surf_ids);
      cmd->failed = true;
      return false;
   }

   *ids_out = ids;
   *id_count_out = MIN2(n, limit);
   *rw_count_out = rw_count;
   *wire_rw_count_out = use_all ? *id_count_out : rw_count;
   *wire_vs_count_out = use_all ? 0 : vs_count;
   *surf_out = surf_ids;
   *surf_count_out = surf_n;
   *heap_count_out = heap_count;
   return true;
}

/* KK_PVG_STATS: passes written with no draw, or with fewer than four. */
static void
count_render_pass(const struct pvg_render_encoder *render)
{
   struct pvg_device *dev = render->e.cmd->dev;
   if (!dev->counts_on)
      return;
   uint32_t draws = 0;
   util_dynarray_foreach(&render->ops, struct render_op, op) {
      draws += op->kind == OP_DRAW || op->kind == OP_DRAW_INDEXED ||
               op->kind == OP_DRAW_INDIRECT ||
               op->kind == OP_DRAW_INDEXED_INDIRECT;
   }
   pvg_count(dev, draws ? PVG_COUNT_render_few_draws : PVG_COUNT_render_no_draw,
             draws < 4);
}

/* The useResource lists of a render segment: the read-write list (the
 * heaps, then the read-write textures, or with use_all every texture),
 * then the read-only textures of the vertex stages and of the fragment
 * stage. */
static void
declare(struct pvg_command_buffer *cmd, const uint32_t *ids, uint32_t id_count,
        uint32_t rw_count, uint32_t wire_rw_count, uint32_t wire_vs_count,
        uint32_t heap_count)
{
   uint32_t wire_fs_count = id_count - wire_rw_count - wire_vs_count;
   for (uint32_t off = 0; off < wire_rw_count; off += PVG_USE_BATCH) {
      uint32_t batch = MIN2(PVG_USE_BATCH, wire_rw_count - off);
      use_resources(cmd, ids + off, batch, 3, 3);
   }
   /* With every texture named (use_all), rw_count is the heaps alone. */
   pvg_count(cmd->dev, PVG_COUNT_use_heap, heap_count);
   pvg_count(cmd->dev,
             rw_count == heap_count && wire_rw_count > heap_count
                ? PVG_COUNT_use_all
                : PVG_COUNT_use_rw,
             wire_rw_count - heap_count);
   pvg_count(cmd->dev, PVG_COUNT_use_ro, wire_vs_count + wire_fs_count);
   for (uint32_t off = 0; off < wire_vs_count; off += PVG_USE_BATCH) {
      uint32_t batch = MIN2(PVG_USE_BATCH, wire_vs_count - off);
      use_resources(cmd, ids + wire_rw_count + off, batch, 1, 3);
   }
   for (uint32_t off = 0; off < wire_fs_count; off += PVG_USE_BATCH) {
      uint32_t batch = MIN2(PVG_USE_BATCH, wire_fs_count - off);
      use_resources(cmd, ids + wire_rw_count + wire_vs_count + off, batch, 1,
                    2);
   }
}

/* Declare-once: what a pass writes, its attachments and its read-write
 * list, is never left out of a later declaration. */
static void
note_pass_writes(struct pvg_command_buffer *cmd,
                 const struct pvg_render_pass *pass, const uint32_t *rw_ids,
                 uint32_t rw_count)
{
   pvg_finalize_shader_written(cmd->dev, rw_ids, rw_count);
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
      struct pvg_texture *t = pass->attachments[i].texture;
      struct pvg_texture *r = pass->attachments[i].resolve;
      if (i == PVG_PASS_STENCIL) {
         t = stencil_plane(t);
         r = stencil_plane(r);
      }
      uint32_t ids[2], n = 0;
      if (t)
         ids[n++] = resource_of(t);
      if (r)
         ids[n++] = resource_of(r);
      pvg_finalize_shader_written(cmd->dev, ids, n);
   }
}

/* Declare-once: the full lists, usage 3 then usage 1 with both stages, in
 * batches of PVG_FINALIZE_BATCH; the commit filters them. */
static void
write_lists(struct pvg_command_buffer *cmd, const uint32_t *ids,
            uint32_t n_rw, uint32_t n_ro)
{
   STATIC_ASSERT(PVG_USE_BATCH == PVG_FINALIZE_BATCH);
   for (uint32_t off = 0; off < n_rw; off += PVG_USE_BATCH)
      pvg_wire_use_resources(&cmd->wire, ids + off,
                             MIN2(PVG_USE_BATCH, n_rw - off), 3, 3);
   for (uint32_t off = 0; off < n_ro; off += PVG_USE_BATCH)
      pvg_wire_use_resources(&cmd->wire, ids + n_rw + off,
                             MIN2(PVG_USE_BATCH, n_ro - off), 1, 3);
}

/* Writes a render encoder's commands, as one segment or, when they are more
 * than one segment holds, as several: each after the first loads what the
 * one before it stored, and each but the last stores.
 *
 * Each part is a pass of its own to the host, and a pass has one visibility
 * buffer, into which the host writes a result for every offset a mode was
 * set with, a 0 where no draw followed. So:
 * - a part ends before a visibility mode that writes into another buffer
 *   than the part's (the device's table of occlusion queries is pages of
 *   32768 results, as many as the host writes from a heap's start);
 * - the mode kept from the part before is not set again where another mode
 *   comes before any draw: it would write 0 over a result that part wrote;
 * - where the room ends between a query's draws the part ends before the
 *   query's mode instead, if it can, for its second part would write over
 *   what its first counted. A query with more draws than a segment holds
 *   still loses those of its earlier parts. */
static void
write_render(struct pvg_render_encoder *render)
{
   struct pvg_command_buffer *cmd = render->e.cmd;
   struct pvg_wire *wire = &cmd->wire;
   struct pvg_wire_pass pass;

   pvg_wire_pass_init(&pass);
   for (unsigned i = 0; i < PVG_WIRE_MOST_COLOURS; i++) {
      struct pvg_pass_attachment *a =
         &render->pass.attachments[PVG_PASS_COLOUR + i];
      pass.colours[i] = a->wire;
      pass.colours[i].texture = texture_id(a->texture);
      pass.colours[i].resolve_texture = texture_id(a->resolve);
      plane_of_3d(&pass.colours[i], a->texture, a->resolve);
      if (a->texture)
         pvg_command_buffer_written(cmd, resource_of(a->texture));
      if (a->resolve)
         pvg_command_buffer_written(cmd, resource_of(a->resolve));
   }
   pass.depth = render->pass.attachments[PVG_PASS_DEPTH].wire;
   pass.depth.texture = texture_id(render->pass.attachments[PVG_PASS_DEPTH].texture);
   pass.depth.resolve_texture =
      texture_id(render->pass.attachments[PVG_PASS_DEPTH].resolve);
   pass.stencil = render->pass.attachments[PVG_PASS_STENCIL].wire;
   pass.stencil.texture = texture_id(
      stencil_plane(render->pass.attachments[PVG_PASS_STENCIL].texture));
   pass.stencil.resolve_texture = texture_id(
      stencil_plane(render->pass.attachments[PVG_PASS_STENCIL].resolve));
   for (unsigned i = PVG_PASS_DEPTH; i <= PVG_PASS_STENCIL; i++) {
      struct pvg_texture *t = render->pass.attachments[i].texture;
      struct pvg_texture *r = render->pass.attachments[i].resolve;
      if (i == PVG_PASS_STENCIL) {
         t = stencil_plane(t);
         r = stencil_plane(r);
      }
      if (t)
         pvg_command_buffer_written(cmd, resource_of(t));
      if (r)
         pvg_command_buffer_written(cmd, resource_of(r));
   }
   pass.width = render->pass.width;
   pass.height = render->pass.height;
   pass.array_length = render->pass.array_length;
   /* The visibility buffer is its heap's object; the offsets of render 132
    * are counted from the heap's start. Each part names its own below. */

   const struct render_op *ops = render->ops.data;
   uint32_t op_count =
      util_dynarray_num_elements(&render->ops, struct render_op);
   uint32_t *ids = NULL, *surf_ids = NULL;
   uint32_t id_count = 0, rw_count = 0, wire_rw_count = 0, wire_vs_count = 0,
            surf_count = 0, heap_count = 0;
   if (!collect_render_ids(render, &ids, &id_count, &rw_count, &wire_rw_count,
                           &wire_vs_count, &surf_ids, &surf_count, &heap_count))
      return;
   count_render_pass(render);
   uint32_t wire_fs_count = id_count - wire_rw_count - wire_vs_count;
   uint32_t rw_batches =
      wire_rw_count ? (wire_rw_count + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
   uint32_t vs_batches =
      wire_vs_count ? (wire_vs_count + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
   uint32_t fs_batches =
      wire_fs_count ? (wire_fs_count + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
   uint32_t batches = rw_batches + vs_batches + fs_batches;
   size_t start_base =
      8 + 592 + batches * 16 + 4 * id_count + 16 + 4 * PVG_MOST_SURFACE_VIEWS;
   struct render_state state = {0};
   uint32_t next = 0;
   bool first = true;
   do {
      if (!first && state.visibility &&
          !visibility_goes_on(ops, next, op_count))
         state.visibility = NULL;
      /* The buffer the kept mode counts into, and how far the commands from
       * `next` on count into one buffer: this part goes no further. */
      struct pvg_buffer *kept =
         !first && state.visibility && op_counts(state.visibility)
            ? state.visibility->visibility.buffer
            : NULL;
      struct pvg_buffer *counted = kept;
      uint32_t limit = next;
      for (; limit < op_count; limit++) {
         if (!op_counts(&ops[limit]))
            continue;
         if (counted && ops[limit].visibility.buffer != counted)
            break;
         counted = ops[limit].visibility.buffer;
      }
      /* What fits: the commands from `next` on that the room here takes, or
       * a fresh buffer object's when not all of them fit here. */
      size_t start = start_base + (first ? 0 : state_size(render, &state));
      uint32_t n = 0;
      for (int tries = 0; tries < 2; tries++) {
         if (!pvg_command_buffer_make_room(cmd, start + 128))
            break;
         size_t room = pvg_command_buffer_room(cmd) - start;
         if (next == 0 && limit == op_count &&
             (uint64_t)op_count * 96ull + render->lists.size <= room) {
            n = op_count;
         } else {
            size_t used = 0;
            for (n = 0; next + n < limit; n++) {
               size_t size = op_size(render, &ops[next + n]);
               if (used + size > room)
                  break;
               used += size;
            }
         }
         /* All of them, or as many as a fresh buffer object would take, or
          * all that count into this part's visibility buffer. */
         if (next + n == limit ||
             room + start >= pvg_command_buffer_fresh_room())
            break;
         /* Not all of them here: in the next buffer object. */
         if (!pvg_command_buffer_make_room(cmd, SIZE_MAX))
            break;
      }
      if (cmd->failed)
         break;
      /* A pass with no commands, that only clears, is one segment. */
      if (n == 0 && next < op_count) {
         pvg_warn_once("a render command does not fit a segment");
         cmd->failed = true;
         break;
      }
      if (next + n == limit && limit < op_count)
         pvg_count(cmd->dev, PVG_COUNT_passes_cut_queries, 1);
      /* The room ended between a query's draws: end before its mode. */
      if (next + n < limit && ops[next + n].kind != OP_VISIBILITY) {
         uint32_t at = n;
         while (at > 0 && ops[next + at - 1].kind != OP_VISIBILITY)
            at--;
         if (at > 1 && op_counts(&ops[next + at - 1]))
            n = at - 1;
      }
      /* What the part counts into: the kept mode's buffer, or that of the
       * first mode in it, or the pass's own as a pass with no query has. */
      counted = kept;
      for (uint32_t i = next; counted == NULL && i < next + n; i++) {
         if (op_counts(&ops[i]))
            counted = ops[i].visibility.buffer;
      }
      if (counted == NULL)
         counted = render->pass.visibility;
      bool last = next + n == op_count;
      struct pvg_wire_pass part = pass;
      part.visibility_buffer = counted ? counted->heap->id : 0;
      struct pvg_wire_attachment *all[2 + PVG_WIRE_MOST_COLOURS];
      all[0] = &part.depth;
      all[1] = &part.stencil;
      for (unsigned i = 0; i < PVG_WIRE_MOST_COLOURS; i++)
         all[2 + i] = &part.colours[i];
      for (unsigned i = 0; i < ARRAY_SIZE(all); i++) {
         if (all[i]->texture == 0)
            continue;
         if (!first)
            all[i]->load = MTL_LOAD_ACTION_LOAD;
         if (!last)
            all[i]->store = MTL_STORE_ACTION_STORE;
      }
      if (!first || !last)
         pvg_log("a render pass in parts: commands %u to %u of %u\n", next,
                 next + n, op_count);

      pvg_wire_begin_render(wire, &part);
      cmd->open_kind = PVG_SEGMENT_RENDER;
      size_t head_end = wire->used;
      uint32_t first_use =
         util_dynarray_num_elements(&cmd->uses, struct pvg_use);
      pvg_command_buffer_use_batch(cmd, ids, rw_count, true);
      if (id_count > rw_count)
         pvg_command_buffer_use_batch(cmd, ids + rw_count,
                                      id_count - rw_count, false);
      pvg_command_buffer_use_batch(cmd, surf_ids, surf_count, false);
      if (cmd->dev->finalize && id_count) {
         /* Declare-once: filtered at commit (pvg_finalize.h). */
         note_pass_writes(cmd, &render->pass, ids, rw_count);
         write_lists(cmd, ids, wire_rw_count, id_count - wire_rw_count);
         pvg_count(cmd->dev, PVG_COUNT_use_heap, heap_count);
         pvg_count(cmd->dev, PVG_COUNT_use_rw, wire_rw_count - heap_count);
         pvg_finalize_record(cmd, head_end, first_use, ids, wire_rw_count,
                             id_count - wire_rw_count);
      } else {
         declare(cmd, ids, id_count, rw_count, wire_rw_count, wire_vs_count,
                 heap_count);
      }
      use_surface_views(cmd, &render->pass, ids, id_count,
                        render->e.use_all || !render->e.has_bound_tracking ||
                           pvg_use_all_env());
      for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
         struct pvg_texture *t = render->pass.attachments[i].texture;
         struct pvg_texture *r = render->pass.attachments[i].resolve;
         if (i == PVG_PASS_STENCIL) {
            t = stencil_plane(t);
            r = stencil_plane(r);
         }
         if (t)
            pvg_command_buffer_use(cmd, resource_of(t), true);
         if (r)
            pvg_command_buffer_use(cmd, resource_of(r), true);
      }
      if (counted)
         pvg_command_buffer_use(cmd, counted->heap->id, true);
      if (!first)
         write_state(wire, render, &state);
      for (uint32_t i = next; i < next + n; i++) {
         write_op(wire, render, &ops[i]);
         keep_state(&state, &ops[i]);
      }
      pvg_command_buffer_segment_end(cmd);
      next += n;
      first = false;
   } while (next < op_count && !cmd->failed);
   free(surf_ids);
}

static bool
render_is_noop(const struct pvg_render_encoder *render)
{
   if (render_has_draw(render))
      return false;
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
      const struct pvg_pass_attachment *a = &render->pass.attachments[i];
      if (a->resolve != NULL)
         return false;
      if (a->texture != NULL && a->wire.load == MTL_LOAD_ACTION_CLEAR)
         return false;
   }
   return true;
}

/* Why `cur` cannot be merged into `prev`, or PVG_COUNT_MAX if it can. */
static enum pvg_count
coalesce_refusal(const struct pvg_render_encoder *prev,
                 const struct pvg_render_encoder *cur)
{
   if (prev->pass.array_length != cur->pass.array_length)
      return PVG_COUNT_nomerge_array;
   uint32_t prev_vis = prev->pass.visibility ? prev->pass.visibility->heap->id : 0;
   uint32_t cur_vis = cur->pass.visibility ? cur->pass.visibility->heap->id : 0;
   if (prev_vis != cur_vis)
      return PVG_COUNT_nomerge_visibility;
   uint32_t prev_ops = util_dynarray_num_elements(&prev->ops, struct render_op);
   uint32_t cur_ops = util_dynarray_num_elements(&cur->ops, struct render_op);
   if (prev_ops + cur_ops > 2048u)
      return PVG_COUNT_nomerge_ops;
   bool prev_clears = false;
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
      if (prev->pass.attachments[i].texture != NULL &&
          prev->pass.attachments[i].wire.load == MTL_LOAD_ACTION_CLEAR) {
         prev_clears = true;
         break;
      }
   }
   if (prev_clears &&
       (cur->pass.width > prev->pass.width || cur->pass.height > prev->pass.height))
      return PVG_COUNT_nomerge_clear_size;
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
      const struct pvg_pass_attachment *pa = &prev->pass.attachments[i];
      const struct pvg_pass_attachment *ca = &cur->pass.attachments[i];
      struct pvg_texture *pt =
         (i == PVG_PASS_STENCIL) ? stencil_plane(pa->texture) : pa->texture;
      struct pvg_texture *ct =
         (i == PVG_PASS_STENCIL) ? stencil_plane(ca->texture) : ca->texture;
      struct pvg_texture *pr =
         (i == PVG_PASS_STENCIL) ? stencil_plane(pa->resolve) : pa->resolve;
      if (texture_id(pr) != 0)
         return PVG_COUNT_nomerge_resolve;
      if (texture_id(pt) != texture_id(ct))
         return PVG_COUNT_nomerge_attachment;
      if (texture_id(ct) != 0) {
         if (pa->wire.level != ca->wire.level ||
             pa->wire.slice != ca->wire.slice ||
             pa->wire.depth_plane != ca->wire.depth_plane)
            return PVG_COUNT_nomerge_level;
         if (ca->wire.load == MTL_LOAD_ACTION_CLEAR)
            return PVG_COUNT_nomerge_cur_clears;
         if (pa->wire.store != MTL_STORE_ACTION_STORE &&
             ca->wire.load != MTL_LOAD_ACTION_DONT_CARE)
            return PVG_COUNT_nomerge_store_load;
      }
   }
   return PVG_COUNT_MAX;
}

static void
merge_render_into(struct pvg_render_encoder *prev,
                  struct pvg_render_encoder *cur)
{
   bool prev_has_draw = render_has_draw(prev);
   bool cur_has_draw = render_has_draw(cur);
   prev->pass.width = MAX2(prev->pass.width, cur->pass.width);
   prev->pass.height = MAX2(prev->pass.height, cur->pass.height);
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
      struct pvg_pass_attachment *pa = &prev->pass.attachments[i];
      const struct pvg_pass_attachment *ca = &cur->pass.attachments[i];
      pa->wire.store = ca->wire.store;
      pa->wire.store_options = ca->wire.store_options;
      if (ca->resolve != NULL) {
         pa->resolve = mtl_retain(ca->resolve);
         pa->wire.resolve_level = ca->wire.resolve_level;
         pa->wire.resolve_slice = ca->wire.resolve_slice;
         pa->wire.resolve_depth_plane = ca->wire.resolve_depth_plane;
         pa->wire.resolve_filter = ca->wire.resolve_filter;
      }
   }
   if (cur_has_draw) {
      if (!prev_has_draw) {
         prev->e.has_bound_tracking = cur->e.has_bound_tracking;
         prev->e.use_all = cur->e.use_all;
      } else {
         prev->e.has_bound_tracking =
            prev->e.has_bound_tracking && cur->e.has_bound_tracking;
         prev->e.use_all = prev->e.use_all || cur->e.use_all;
      }
      if (!prev->e.use_all) {
         uint32_t n_rw =
            util_dynarray_num_elements(&cur->e.bound_rw_ids, uint32_t);
         if (n_rw)
            pvg_encoder_use_rw_resource_ids(
               prev, util_dynarray_begin(&cur->e.bound_rw_ids), n_rw);
         uint32_t n_vs =
            util_dynarray_num_elements(&cur->e.bound_vs_ids, uint32_t);
         if (n_vs)
            pvg_encoder_use_vs_resource_ids(
               prev, util_dynarray_begin(&cur->e.bound_vs_ids), n_vs);
         uint32_t n_fs =
            util_dynarray_num_elements(&cur->e.bound_ids, uint32_t);
         if (n_fs)
            pvg_encoder_use_resource_ids(
               prev, util_dynarray_begin(&cur->e.bound_ids), n_fs);
      }
   }
   uint32_t list_base = prev->lists.size;
   if (cur->lists.size)
      util_dynarray_append_dynarray(&prev->lists, &cur->lists);
   util_dynarray_foreach(&cur->ops, struct render_op, op) {
      struct render_op copy = *op;
      if (copy.kind == OP_VIEWPORTS || copy.kind == OP_SCISSORS)
         copy.list.offset += list_base;
      util_dynarray_append(&prev->ops, copy);
   }
}

/* Writes the pass that waits for the next one, counting why. */
static void
flush_pending_render(struct pvg_command_buffer *cmd, enum pvg_count why)
{
   if (cmd == NULL || cmd->pending_render == NULL)
      return;
   struct pvg_render_encoder *r = cmd->pending_render;
   cmd->pending_render = NULL;
   pvg_count(cmd->dev, why, 1);
   write_render(r);
   mtl_release(r);
}

void
pvg_command_buffer_flush_pending_render(struct pvg_command_buffer *cmd)
{
   flush_pending_render(cmd, PVG_COUNT_flush_by_end);
}

/* Common encoder utils */
void
mtl_end_encoding(void *encoder)
{
   struct pvg_encoder *e = encoder;
   if (e->kind == PVG_ENCODER_RENDER) {
      struct pvg_render_encoder *render = (struct pvg_render_encoder *)e;
      struct pvg_command_buffer *cmd = e->cmd;
      if (render_is_noop(render)) {
         pvg_count(cmd->dev, PVG_COUNT_pass_noop, 1);
         e->open = PVG_OPEN_NONE;
         return;
      }
      enum pvg_count refusal =
         cmd->pending_render ? coalesce_refusal(cmd->pending_render, render)
                             : PVG_COUNT_MAX;
      if (cmd->pending_render != NULL && refusal == PVG_COUNT_MAX) {
         pvg_count(cmd->dev, PVG_COUNT_pass_merged, 1);
         merge_render_into(cmd->pending_render, render);
      } else {
         if (cmd->pending_render)
            pvg_count(cmd->dev, refusal, 1);
         flush_pending_render(cmd, PVG_COUNT_flush_by_pass);
         cmd->pending_render = mtl_retain(render);
      }
   } else if (e->open != PVG_OPEN_NONE) {
      flush_pending_render(e->cmd, PVG_COUNT_flush_by_compute);
      pvg_command_buffer_segment_end(e->cmd);
   }
   e->open = PVG_OPEN_NONE;
}

void
mtl_barrier_after_stages(void *encoder, enum mtl_stages after_stages,
                         enum mtl_stages before_queue_stages)
{
   /* Between segments the old encoders order their work themselves; whether
    * that holds for the helper's buffers is open. Inside a compute segment
    * compute 215. */
   struct pvg_encoder *e = encoder;
   if (e->kind == PVG_ENCODER_COMPUTE && e->open == PVG_OPEN_COMPUTE)
      pvg_wire_memory_barrier(&e->cmd->wire, MTL_BARRIER_SCOPE_BUFFERS |
                                                MTL_BARRIER_SCOPE_TEXTURES);
}

void
mtl_barrier_after_encoder_stages(void *encoder, enum mtl_stages after_stages,
                                 enum mtl_stages before_queue_stages)
{
   mtl_barrier_after_stages(encoder, after_stages, before_queue_stages);
}

void
mtl_barrier_after_queue_stages(void *encoder,
                               enum mtl_stages after_queue_stages,
                               enum mtl_stages before_stages)
{
   mtl_barrier_after_stages(encoder, after_queue_stages, before_stages);
}

void
mtl_update_fence(void *encoder, mtl_fence *fence, enum mtl_stages after_stages)
{
   /* Unused by the driver. */
}

void
mtl_wait_for_fence(void *encoder, mtl_fence *fence,
                   enum mtl_stages before_stages)
{
}

void
mtl_encoder_set_label(void *encoder, const char *label)
{
}

void
mtl_encoder_insert_debug_signpost(void *encoder, const char *label)
{
}

void
mtl_encoder_push_debug_group(void *encoder, const char *label)
{
}

void
mtl_encoder_pop_debug_group(void *encoder)
{
}

/* MTLComputeEncoder */

/* A compute or blit segment's commands are written as they come. When the
 * open one has less room than this, it ends, and the next command opens
 * another in the room that is left, or in the next buffer object. The most
 * a command takes is 96 bytes, compute 135 with 256 numbers 1040. */
#define PVG_COMPUTE_ROOM 2048
#define PVG_COMPUTE_START (4096 + PVG_USE_BATCHES * 16 + 4 * PVG_MOST_USED)

static uint32_t
collect_device_heaps(struct pvg_device *dev, uint32_t **heaps_out,
                     uint32_t *stack_buf, uint32_t stack_cap)
{
   uint32_t count = 0;
   uint32_t cap = stack_cap;
   uint32_t *heaps = stack_buf;
   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->heaps, struct pvg_heap *, heap) {
      if (*heap == dev->scratch)
         continue;
      if (count == cap) {
         uint32_t new_cap = cap * 2;
         uint32_t *tmp = heaps == stack_buf
                            ? malloc(new_cap * sizeof(*tmp))
                            : realloc(heaps, new_cap * sizeof(*tmp));
         if (!tmp)
            break;
         if (heaps == stack_buf)
            memcpy(tmp, stack_buf, count * sizeof(*tmp));
         heaps = tmp;
         cap = new_cap;
      }
      heaps[count++] = (*heap)->id;
   }
   simple_mtx_unlock(&dev->lock);
   *heaps_out = heaps;
   return count;
}

static void
open_compute_with_extra(struct pvg_compute_encoder *c, size_t extra_room)
{
   struct pvg_encoder *e = &c->e;
   flush_pending_render(e->cmd, PVG_COUNT_flush_by_compute);
   if (e->open == PVG_OPEN_COMPUTE &&
       pvg_command_buffer_room(e->cmd) >= MAX2((size_t)PVG_COMPUTE_ROOM, extra_room))
      return;
   if (e->open != PVG_OPEN_NONE)
      pvg_command_buffer_segment_end(e->cmd);
   e->open = PVG_OPEN_NONE;

   uint32_t stack_heaps[256];
   uint32_t *heaps = stack_heaps;
   uint32_t heap_count =
      collect_device_heaps(e->cmd->dev, &heaps, stack_heaps,
                           ARRAY_SIZE(stack_heaps));
   uint32_t heap_batches =
      heap_count ? (heap_count + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
   size_t need = 4096 + heap_batches * 16 + 4 * heap_count + extra_room;
   if (!pvg_command_buffer_make_room(e->cmd, need)) {
      if (heaps != stack_heaps)
         free(heaps);
      return;
   }
   pvg_wire_begin_compute(&e->cmd->wire);
   e->cmd->open_kind = PVG_SEGMENT_COMPUTE;
   e->open = PVG_OPEN_COMPUTE;
   memset(e->bound_valid, 0, sizeof(e->bound_valid));
   c->emitted_bound = 0;
   c->emitted_bound_rw = 0;
   c->emitted_all = false;
   if (c->pipeline)
      pvg_wire_set_compute_pipeline(&e->cmd->wire, c->pipeline);
   for (unsigned i = 0; i < ARRAY_SIZE(c->threadgroup_memory); i++) {
      if (c->threadgroup_memory[i])
         pvg_wire_set_threadgroup_memory_length(&e->cmd->wire, i,
                                                c->threadgroup_memory[i]);
   }
   for (uint32_t i = 0; i < heap_count; i++)
      pvg_command_buffer_use(e->cmd, heaps[i], true);
   for (uint32_t off = 0; off < heap_count; off += PVG_USE_BATCH) {
      uint32_t batch = MIN2(PVG_USE_BATCH, heap_count - off);
      use_compute_resources(e->cmd, heaps + off, batch, 3);
   }
   pvg_count(e->cmd->dev, PVG_COUNT_use_heap, heap_count);
   if (heaps != stack_heaps)
      free(heaps);
}

static void
open_compute(struct pvg_compute_encoder *c)
{
   open_compute_with_extra(c, 0);
}

static void
flush_compute_uses(struct pvg_compute_encoder *c)
{
   struct pvg_encoder *e = &c->e;
   struct pvg_command_buffer *cmd = e->cmd;
   if (cmd->failed || e->open != PVG_OPEN_COMPUTE)
      return;

   bool use_all = e->use_all || !e->has_bound_tracking || pvg_use_all_env();
   if (use_all) {
      if (c->emitted_all)
         return;
      struct pvg_device *dev = cmd->dev;
      uint32_t limit = MIN2(dev->max_resources, PVG_MOST_USED);
      uint32_t *ids = limit ? malloc(limit * sizeof(*ids)) : NULL;
      if (ids == NULL) {
         cmd->failed = true;
         return;
      }
      uint32_t count = 0;
      simple_mtx_lock(&dev->lock);
      util_dynarray_foreach(&dev->textures, struct pvg_texture *, texture) {
         if (!(*texture)->surface &&
             p_atomic_read(&(*texture)->resource_id) == 0)
            continue;
         pvg_command_buffer_use(cmd, (*texture)->id, false);
         if ((*texture)->surface)
            continue;
         if (count < limit)
            ids[count] = (*texture)->id;
         count++;
      }
      simple_mtx_unlock(&dev->lock);
      uint32_t emit_n = MIN2(count, limit);
      uint32_t batches =
         emit_n ? (emit_n + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
      size_t need = batches * 16 + 4 * emit_n + PVG_COMPUTE_ROOM;
      if (emit_n && pvg_command_buffer_room(cmd) < need) {
         pvg_command_buffer_segment_end(cmd);
         e->open = PVG_OPEN_NONE;
         open_compute_with_extra(c, batches * 16 + 4 * emit_n);
         if (cmd->failed || e->open != PVG_OPEN_COMPUTE) {
            free(ids);
            return;
         }
         for (uint32_t i = 0; i < emit_n; i++)
            pvg_command_buffer_use(cmd, ids[i], false);
      }
      for (uint32_t off = 0; off < emit_n; off += PVG_USE_BATCH) {
         uint32_t batch = MIN2(PVG_USE_BATCH, emit_n - off);
         use_compute_resources(cmd, ids + off, batch, 3);
      }
      pvg_count(cmd->dev, PVG_COUNT_use_all, emit_n);
      free(ids);
      c->emitted_all = true;
      return;
   }

   uint32_t total = util_dynarray_num_elements(&e->bound_ids, uint32_t);
   uint32_t rw_total = util_dynarray_num_elements(&e->bound_rw_ids, uint32_t);
   if (c->emitted_bound >= total && c->emitted_bound_rw >= rw_total)
      return;
   uint32_t *all_ids = util_dynarray_begin(&e->bound_ids);
   uint32_t *all_rw_ids = util_dynarray_begin(&e->bound_rw_ids);
   uint32_t remaining = total - c->emitted_bound;
   uint32_t rw_remaining = rw_total - c->emitted_bound_rw;
   uint32_t ro_batches =
      remaining ? (remaining + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
   uint32_t rw_batches =
      rw_remaining ? (rw_remaining + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
   size_t need = (ro_batches + rw_batches) * 16 +
                 4 * (remaining + rw_remaining) + PVG_COMPUTE_ROOM;
   if (pvg_command_buffer_room(cmd) < need) {
      uint32_t all_ro_b =
         total ? (total + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
      uint32_t all_rw_b =
         rw_total ? (rw_total + PVG_USE_BATCH - 1) / PVG_USE_BATCH : 0;
      pvg_command_buffer_segment_end(cmd);
      e->open = PVG_OPEN_NONE;
      open_compute_with_extra(c, (all_ro_b + all_rw_b) * 16 +
                                    4 * (total + rw_total));
      if (cmd->failed || e->open != PVG_OPEN_COMPUTE)
         return;
   }
   for (uint32_t off = c->emitted_bound; off < total; ) {
      uint32_t batch_buf[PVG_USE_BATCH];
      uint32_t bn = 0;
      while (off < total && bn < PVG_USE_BATCH) {
         uint32_t id = all_ids[off++];
         if (!encoder_has_id(&e->bound_rw_ids, e->bound_rw_bits,
                             e->bound_rw_bits_words, id))
            batch_buf[bn++] = id;
      }
      if (bn) {
         pvg_command_buffer_use_batch(cmd, batch_buf, bn, false);
         use_compute_resources(cmd, batch_buf, bn, 1);
         pvg_count(cmd->dev, PVG_COUNT_use_ro, bn);
      }
   }
   for (uint32_t off = c->emitted_bound_rw; off < rw_total;
        off += PVG_USE_BATCH) {
      uint32_t batch = MIN2(PVG_USE_BATCH, rw_total - off);
      pvg_command_buffer_use_batch(cmd, all_rw_ids + off, batch, true);
      use_compute_resources(cmd, all_rw_ids + off, batch, 3);
      pvg_count(cmd->dev, PVG_COUNT_use_rw, batch);
      pvg_finalize_shader_written(cmd->dev, all_rw_ids + off, batch);
   }
   c->emitted_bound = total;
   c->emitted_bound_rw = rw_total;
}

static void
open_blit(struct pvg_compute_encoder *c)
{
   struct pvg_encoder *e = &c->e;
   flush_pending_render(e->cmd, PVG_COUNT_flush_by_blit);
   if (e->open == PVG_OPEN_BLIT &&
       pvg_command_buffer_room(e->cmd) >= PVG_COMPUTE_ROOM)
      return;
   if (e->open != PVG_OPEN_NONE)
      pvg_command_buffer_segment_end(e->cmd);
   e->open = PVG_OPEN_NONE;
   if (!pvg_command_buffer_make_room(e->cmd, PVG_COMPUTE_ROOM))
      return;
   pvg_wire_begin_blit(&e->cmd->wire);
   e->cmd->open_kind = PVG_SEGMENT_BLIT;
   e->open = PVG_OPEN_BLIT;
}

mtl_compute_encoder *
mtl_new_compute_command_encoder(mtl_command_buffer *cmd_buffer)
{
   struct pvg_compute_encoder *c =
      pvg_object_new(sizeof(*c), PVG_TYPE_ENCODER, encoder_destroy);
   if (c == NULL)
      return NULL;
   c->e.kind = PVG_ENCODER_COMPUTE;
   c->e.cmd = mtl_retain(cmd_buffer);
   util_dynarray_init(&c->e.bound_ids, NULL);
   util_dynarray_init(&c->e.bound_vs_ids, NULL);
   util_dynarray_init(&c->e.bound_rw_ids, NULL);
   return c;
}

static bool
buffer_at(struct pvg_encoder *e, struct pvg_buffer *buffer, uint32_t *id,
          uint64_t *offset)
{
   if (buffer == NULL)
      return false;
   *id = buffer->heap->id;
   *offset += buffer->heap->parent_offset + buffer->offset;
   return true;
}

void
mtl_copy_from_buffer_to_buffer(mtl_compute_encoder *encoder,
                               mtl_buffer *src_buf, size_t src_offset,
                               mtl_buffer *dst_buf, size_t dst_offset,
                               size_t size)
{
   struct pvg_compute_encoder *c = encoder;
   uint32_t src, dst;
   uint64_t so = src_offset, d = dst_offset;
   if (!buffer_at(&c->e, src_buf, &src, &so) ||
       !buffer_at(&c->e, dst_buf, &dst, &d))
      return;
   open_blit(c);
   pvg_wire_copy_buffer(&c->e.cmd->wire, src, so, dst, d, size);
   pvg_command_buffer_use(c->e.cmd, src, false);
   pvg_command_buffer_use(c->e.cmd, dst, true);
}

static uint32_t
base_id(struct pvg_texture *texture)
{
   return texture->render_id;
}

/* The plane of a Depth32Float_Stencil8 a blit's options name. */
static struct pvg_texture *
blit_plane(struct pvg_texture *texture, enum mtl_blit_options options)
{
   if (options & MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL)
      return stencil_plane(texture);
   return texture;
}

static bool
is_bc_mtl_format(uint32_t fmt)
{
   return fmt >= 130 && fmt <= 153;
}

static uint32_t
level_dim(uint32_t dim, uint32_t level)
{
   uint32_t d = dim >> level;
   return d ? d : 1;
}

void
mtl_copy_from_buffer_to_texture(mtl_compute_encoder *encoder,
                                struct mtl_buffer_image_copy *data)
{
   struct pvg_compute_encoder *c = encoder;
   struct pvg_texture *texture = data->image;
   uint32_t buffer;
   uint64_t offset = data->buffer_offset_B;
   if (!buffer_at(&c->e, data->buffer, &buffer, &offset) || texture == NULL)
      return;
   texture = blit_plane(texture, data->options);
   if (data->image_level >= texture->desc.levels)
      return;
   uint64_t size[3] = {data->image_size.x, data->image_size.y,
                       data->image_size.z};
   uint64_t origin[3] = {data->image_origin.x, data->image_origin.y,
                         data->image_origin.z};
   if (is_bc_mtl_format(texture->desc.format)) {
      uint32_t lw = level_dim(texture->desc.width, data->image_level);
      uint32_t lh = level_dim(texture->desc.height, data->image_level);
      if (size[0] < 4 && lw > origin[0]) {
         uint64_t avail = lw - origin[0];
         size[0] = avail < 4 ? avail : 4;
      }
      if (size[1] < 4 && lh > origin[1]) {
         uint64_t avail = lh - origin[1];
         size[1] = avail < 4 ? avail : 4;
      }
   }
   open_blit(c);
   pvg_wire_copy_buffer_to_texture(&c->e.cmd->wire, buffer, offset,
                                   data->buffer_stride_B,
                                   data->buffer_2d_image_size_B, size,
                                   base_id(texture), data->image_slice,
                                   data->image_level, origin);
   pvg_command_buffer_use(c->e.cmd, buffer, false);
   pvg_command_buffer_use(c->e.cmd, resource_of(texture), true);
   pvg_command_buffer_written(c->e.cmd, resource_of(texture));
}

void
mtl_copy_from_texture_to_buffer(mtl_compute_encoder *encoder,
                                struct mtl_buffer_image_copy *data)
{
   struct pvg_compute_encoder *c = encoder;
   struct pvg_texture *texture = data->image;
   uint32_t buffer;
   uint64_t offset = data->buffer_offset_B;
   if (!buffer_at(&c->e, data->buffer, &buffer, &offset) || texture == NULL)
      return;
   texture = blit_plane(texture, data->options);
   if (data->image_level >= texture->desc.levels)
      return;
   uint64_t size[3] = {data->image_size.x, data->image_size.y,
                       data->image_size.z};
   uint64_t origin[3] = {data->image_origin.x, data->image_origin.y,
                         data->image_origin.z};
   open_blit(c);
   pvg_wire_copy_texture_to_buffer(&c->e.cmd->wire, base_id(texture),
                                   data->image_slice, data->image_level, origin,
                                   size, buffer, offset, data->buffer_stride_B,
                                   data->buffer_2d_image_size_B);
   pvg_command_buffer_use(c->e.cmd, resource_of(texture), false);
   pvg_command_buffer_use(c->e.cmd, buffer, true);
}

void
mtl_copy_from_texture_to_texture(
   mtl_compute_encoder *encoder, mtl_texture *src_tex_handle, size_t src_slice,
   size_t src_level, struct mtl_origin src_origin, struct mtl_size src_size,
   mtl_texture *dst_tex_handle, size_t dst_slice, size_t dst_level,
   struct mtl_origin dst_origin)
{
   struct pvg_texture *src_tex = src_tex_handle;
   struct pvg_texture *dst_tex = dst_tex_handle;
   if (src_tex == NULL || dst_tex == NULL ||
       src_level >= src_tex->desc.levels || dst_level >= dst_tex->desc.levels)
      return;
   struct pvg_compute_encoder *c = encoder;
   uint64_t so[3] = {src_origin.x, src_origin.y, src_origin.z};
   uint64_t size[3] = {src_size.x, src_size.y, src_size.z};
   uint64_t d[3] = {dst_origin.x, dst_origin.y, dst_origin.z};
   open_blit(c);
   pvg_wire_copy_texture(&c->e.cmd->wire, base_id(src_tex_handle), src_slice,
                         src_level, so, size, base_id(dst_tex_handle),
                         dst_slice, dst_level, d);
   pvg_command_buffer_use(c->e.cmd, resource_of(src_tex_handle), false);
   pvg_command_buffer_use(c->e.cmd, resource_of(dst_tex_handle), true);
   pvg_command_buffer_written(c->e.cmd, resource_of(dst_tex_handle));
   /* A Depth32Float_Stencil8's stencil is a texture of its own. */
   struct pvg_texture *src_stencil = stencil_plane(src_tex_handle);
   struct pvg_texture *dst_stencil = stencil_plane(dst_tex_handle);
   if (src_stencil != (struct pvg_texture *)src_tex_handle &&
       dst_stencil != (struct pvg_texture *)dst_tex_handle) {
      pvg_wire_copy_texture(&c->e.cmd->wire, base_id(src_stencil), src_slice,
                            src_level, so, size, base_id(dst_stencil),
                            dst_slice, dst_level, d);
      pvg_command_buffer_use(c->e.cmd, resource_of(src_stencil), false);
      pvg_command_buffer_use(c->e.cmd, resource_of(dst_stencil), true);
      pvg_command_buffer_written(c->e.cmd, resource_of(dst_stencil));
   }
}

void
mtl_compute_set_pipeline_state(mtl_compute_encoder *encoder,
                               mtl_compute_pipeline_state *state_handle)
{
   struct pvg_compute_encoder *c = encoder;
   struct pvg_pipeline *pipeline = state_handle;
   if (pipeline == NULL || pipeline->id == 0) {
      pvg_warn_once("a compute pipeline with no code is not sent");
      c->e.cmd->failed = true;
      return;
   }
   c->pipeline = pipeline->id;
   if (c->e.open == PVG_OPEN_COMPUTE)
      pvg_wire_set_compute_pipeline(&c->e.cmd->wire, pipeline->id);
}

void
mtl_compute_set_argument_table(mtl_compute_encoder *encoder,
                               mtl_argument_table *table)
{
   struct pvg_compute_encoder *c = encoder;
   mtl_release(c->e.table);
   c->e.table = mtl_retain(table);
   memset(c->e.bound_valid, 0, sizeof(c->e.bound_valid));
}

void
mtl_set_threadgroup_memory_length(mtl_compute_encoder *encoder,
                                  uint32_t length, uint32_t index)
{
   struct pvg_compute_encoder *c = encoder;
   if (index < ARRAY_SIZE(c->threadgroup_memory))
      c->threadgroup_memory[index] = length;
   if (c->e.open == PVG_OPEN_COMPUTE)
      pvg_wire_set_threadgroup_memory_length(&c->e.cmd->wire, index, length);
}

void
mtl_dispatch_threads(mtl_compute_encoder *encoder, struct mtl_size grid_size,
                     struct mtl_size local_size)
{
   struct pvg_compute_encoder *c = encoder;
   open_compute(c);
   flush_compute_uses(c);
   sync_table(&c->e, NULL);
   if (local_size.x == 0 || local_size.y == 0 || local_size.z == 0) {
      pvg_warn_once("a dispatch with an empty group");
      c->e.cmd->failed = true;
      return;
   }
   uint64_t threads[3] = {local_size.x, local_size.y, local_size.z};
   /* Whole groups by 200, as before; a grid that is not made of them by
    * 202, which cuts the last groups short. */
   if (grid_size.x % local_size.x || grid_size.y % local_size.y ||
       grid_size.z % local_size.z) {
      uint64_t grid[3] = {grid_size.x, grid_size.y, grid_size.z};
      pvg_wire_dispatch_threads(&c->e.cmd->wire, grid, threads);
      return;
   }
   uint64_t groups[3] = {grid_size.x / local_size.x, grid_size.y / local_size.y,
                         grid_size.z / local_size.z};
   pvg_wire_dispatch(&c->e.cmd->wire, groups, threads);
}

void
mtl_dispatch_threadgroups_with_indirect_buffer(mtl_compute_encoder *encoder,
                                               uint64_t addr,
                                               struct mtl_size local_size)
{
   struct pvg_compute_encoder *c = encoder;
   open_compute(c);
   flush_compute_uses(c);
   sync_table(&c->e, NULL);
   uint64_t offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(c->e.cmd->dev, addr, &offset);
   if (heap == NULL) {
      pvg_warn_once("an indirect dispatch's address lies in no heap");
      c->e.cmd->failed = true;
      return;
   }
   uint64_t threads[3] = {local_size.x, local_size.y, local_size.z};
   pvg_wire_dispatch_indirect(&c->e.cmd->wire, heap->id, offset, threads);
}

void
mtl_dispatch_threads_with_indirect_buffer(mtl_compute_encoder *encoder,
                                          uint64_t addr)
{
   struct pvg_compute_encoder *c = encoder;
   pvg_warn_once("a dispatch of threads from an indirect buffer has no "
                 "counterpart");
   c->e.cmd->failed = true;
}

/* MTLRenderEncoder */
mtl_render_encoder *
mtl_new_render_command_encoder_with_descriptor(
   mtl_command_buffer *command_buffer, mtl_render_pass_descriptor *descriptor)
{
   struct pvg_render_encoder *r =
      pvg_object_new(sizeof(*r), PVG_TYPE_ENCODER, encoder_destroy);
   if (r == NULL)
      return NULL;
   r->e.kind = PVG_ENCODER_RENDER;
   r->e.cmd = mtl_retain(command_buffer);
   r->e.open = PVG_OPEN_RENDER;
   util_dynarray_init(&r->e.bound_ids, NULL);
   util_dynarray_init(&r->e.bound_vs_ids, NULL);
   util_dynarray_init(&r->e.bound_rw_ids, NULL);
   r->pass = *(struct pvg_render_pass *)descriptor;
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
      mtl_retain(r->pass.attachments[i].texture);
      mtl_retain(r->pass.attachments[i].resolve);
   }
   mtl_retain(r->pass.visibility);
   util_dynarray_init(&r->ops, NULL);
   util_dynarray_init(&r->lists, NULL);
   return r;
}

void
mtl_set_viewports(mtl_render_encoder *encoder, struct mtl_viewport *viewports,
                  uint32_t count)
{
   if (count == 0)
      return;
   if (count > 1) {
      /* Render 131, held against the helper and Metal's picture
       * (tools/pvg-wire's README, viewports). */
      struct pvg_render_encoder *r = encoder;
      struct render_op op = {.kind = OP_VIEWPORTS};
      op.list.offset = r->lists.size;
      op.list.count = count;
      for (uint32_t i = 0; i < count; i++) {
         const double v[6] = {viewports[i].originX, viewports[i].originY,
                              viewports[i].width,   viewports[i].height,
                              viewports[i].znear,   viewports[i].zfar};
         util_dynarray_append_array(&r->lists, double, v, 6);
      }
      add_op(r, op);
      return;
   }
   struct render_op op = {.kind = OP_VIEWPORT};
   op.viewport[0] = viewports[0].originX;
   op.viewport[1] = viewports[0].originY;
   op.viewport[2] = viewports[0].width;
   op.viewport[3] = viewports[0].height;
   op.viewport[4] = viewports[0].znear;
   op.viewport[5] = viewports[0].zfar;
   add_op(encoder, op);
}

void
mtl_set_scissor_rects(mtl_render_encoder *encoder,
                      struct mtl_scissor_rect *scissor_rects, uint32_t count)
{
   if (count == 0)
      return;
   if (count > 1) {
      /* Render 118, as render 131 above. */
      struct pvg_render_encoder *r = encoder;
      struct render_op op = {.kind = OP_SCISSORS};
      op.list.offset = r->lists.size;
      op.list.count = count;
      for (uint32_t i = 0; i < count; i++) {
         const uint64_t rect[4] = {scissor_rects[i].x, scissor_rects[i].y,
                                   scissor_rects[i].width,
                                   scissor_rects[i].height};
         util_dynarray_append_array(&r->lists, uint64_t, rect, 4);
      }
      add_op(r, op);
      return;
   }
   add_op(encoder, (struct render_op){
                      .kind = OP_SCISSOR,
                      .scissor = {scissor_rects[0].x, scissor_rects[0].y,
                                  scissor_rects[0].width,
                                  scissor_rects[0].height},
                   });
}

void
mtl_render_set_pipeline_state(mtl_render_encoder *encoder,
                              mtl_render_pipeline_state *pipeline)
{
   struct pvg_render_encoder *r = encoder;
   struct pvg_pipeline *p = pipeline;
   if (p == NULL || p->id == 0) {
      pvg_warn_once("a render pipeline with no code is not sent");
      r->e.cmd->failed = true;
      return;
   }
   pvg_log("render pipeline %u set\n", p->id);
   add_op(r, (struct render_op){.kind = OP_PIPELINE, .id = p->id});
}

void
mtl_set_depth_stencil_state(mtl_render_encoder *encoder,
                            mtl_depth_stencil_state *state)
{
   struct pvg_render_encoder *r = encoder;
   struct pvg_depth_stencil *s = state;
   if (s) {
      /* The driver releases a dynamic state when the next one is set, and
       * its object must still be there when the commands run. */
      struct pvg_object *held = mtl_retain(s);
      util_dynarray_append(&r->e.cmd->held, held);
      add_op(encoder, (struct render_op){.kind = OP_DEPTH_STENCIL, .id = s->id});
   }
}

void
mtl_set_stencil_references(mtl_render_encoder *encoder, uint32_t front,
                           uint32_t back)
{
   add_op(encoder, (struct render_op){.kind = OP_STENCIL_REFERENCE,
                                      .value = {front, back}});
}

void
mtl_set_front_face_winding(mtl_render_encoder *encoder,
                           enum mtl_winding winding)
{
   add_op(encoder, (struct render_op){.kind = OP_WINDING, .value = {winding}});
}

void
mtl_set_cull_mode(mtl_render_encoder *encoder, enum mtl_cull_mode mode)
{
   add_op(encoder, (struct render_op){.kind = OP_CULL, .value = {mode}});
}

void
mtl_set_triangle_fill_mode(mtl_render_encoder *encoder,
                           enum mtl_triangle_fill_mode mode)
{
   add_op(encoder, (struct render_op){.kind = OP_FILL_MODE, .value = {mode}});
}

void
mtl_set_visibility_result_mode(mtl_render_encoder *encoder,
                               enum mtl_visibility_result_mode mode,
                               size_t offset)
{
   struct pvg_render_encoder *r = encoder;
   struct pvg_buffer *visibility =
      r->visibility ? r->visibility : r->pass.visibility;
   if (visibility == NULL) {
      if (mode != MTL_VISIBILITY_RESULT_MODE_DISABLED)
         pvg_warn_once("a visibility mode with no visibility buffer");
      return;
   }
   uint64_t at = visibility->heap->parent_offset + visibility->offset + offset;
   /* The host writes a result only below PVG_VISIBILITY_BYTES from the
    * heap's start, Metal's bound on the offset, and says nothing of one
    * beyond: the query reads 0. */
   if (mode != MTL_VISIBILITY_RESULT_MODE_DISABLED &&
       at >= PVG_VISIBILITY_BYTES)
      pvg_warn_once("a visibility result past 256 KiB of its heap: the "
                    "host writes none there, the query reads 0");
   add_op(r, (struct render_op){
                .kind = OP_VISIBILITY,
                .visibility = {mode, at, visibility},
             });
}

void
mtl_set_visibility_result_buffer(mtl_render_encoder *encoder,
                                 mtl_buffer *buffer)
{
   struct pvg_render_encoder *r = encoder;
   r->visibility = buffer;
}

/* Render 108 and 109, as tools/pvg-wire writes them; the helper draws with
 * them what Metal draws (captures/pvg-desktop/X, "render 108, 109 and 124"). */
void
mtl_set_depth_bias(mtl_render_encoder *encoder, float depth_bias,
                   float slope_scale, float clamp)
{
   add_op(encoder, (struct render_op){
                      .kind = OP_DEPTH_BIAS,
                      .bias = {depth_bias, slope_scale, clamp},
                   });
}

void
mtl_set_depth_clip_mode(mtl_render_encoder *encoder,
                        enum mtl_depth_clip_mode mode)
{
   add_op(encoder,
          (struct render_op){.kind = OP_DEPTH_CLIP_MODE, .value = {mode}});
}

void
mtl_set_depth_test_bounds(mtl_render_encoder *encoder, float min, float max)
{
   /* No counterpart. */
}

void
mtl_set_vertex_amplification_count(mtl_render_encoder *encoder,
                                   uint32_t *layer_ids, uint32_t id_count)
{
   if (id_count > 1)
      pvg_warn_once("vertex amplification has no counterpart");
}

void
mtl_render_set_argument_table(mtl_render_encoder *encoder,
                              mtl_argument_table *table,
                              enum mtl_render_stages stages)
{
   struct pvg_render_encoder *r = encoder;
   mtl_release(r->e.table);
   r->e.table = mtl_retain(table);
   r->e.table_stages = stages;
   memset(r->e.bound_valid, 0, sizeof(r->e.bound_valid));
}

void
mtl_draw_primitives(mtl_render_encoder *encoder,
                    enum mtl_primitive_type primitve_type, uint32_t vertexStart,
                    uint32_t vertexCount, uint32_t instanceCount,
                    uint32_t baseInstance)
{
   struct pvg_render_encoder *r = encoder;
   struct pvg_command_buffer *cmd = r->e.cmd;
   sync_table(&r->e, r);
   if (baseInstance != 0) {
      /* The wire's draws with a base instance, render 4 and 5, have not been
       * through the helper; the indirect draw, render 16, has. Its four
       * words, MTLDrawPrimitivesIndirectArguments, go into memory of the
       * command buffer's, which is written again only after its submits. */
      if (cmd->args == NULL) {
         cmd->args = mtl_new_heap(cmd->dev, PVG_ARGS_BYTES, 0);
      } else if (cmd->args_used + 16 > cmd->args->size) {
         /* Full: the draws written so far read it when the command buffer
          * runs, so it is held until then, and the draws from here on have
          * a next one. The 4097th such draw of a command buffer failed it
          * before. */
         struct pvg_heap *next = mtl_new_heap(
            cmd->dev, MIN2(cmd->args->size * 2, PVG_ARGS_MOST_BYTES), 0);
         if (next) {
            struct pvg_object *full = &cmd->args->base;
            util_dynarray_append(&cmd->held, full);
            cmd->args = next;
            cmd->args_used = 0;
         }
      }
      if (cmd->args == NULL || cmd->args_used + 16 > cmd->args->size) {
         pvg_warn_once("no room for a draw's arguments");
         cmd->failed = true;
         return;
      }
      uint32_t *words = (uint32_t *)((uint8_t *)cmd->args->cpu + cmd->args_used);
      words[0] = vertexCount;
      words[1] = instanceCount;
      words[2] = vertexStart;
      words[3] = baseInstance;
      add_op(r, (struct render_op){
                   .kind = OP_DRAW_INDIRECT,
                   .indirect = {.primitive = primitve_type,
                                .buffer = cmd->args->id,
                                .offset = cmd->args->parent_offset +
                                          cmd->args_used},
                });
      cmd->args_used += 16;
      return;
   }
   add_op(r, (struct render_op){
                .kind = OP_DRAW,
                .draw = {primitve_type, vertexStart, vertexCount,
                         instanceCount},
             });
}

void
mtl_draw_indexed_primitives(mtl_render_encoder *encoder,
                            enum mtl_primitive_type primitve_type,
                            uint32_t index_count, enum mtl_index_type index_type,
                            uint64_t index_addr, uint64_t index_buffer_length,
                            uint32_t instance_count, int32_t base_vertex,
                            uint32_t base_instance)
{
   struct pvg_render_encoder *r = encoder;
   sync_table(&r->e, r);
   uint64_t offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(r->e.cmd->dev, index_addr, &offset);
   if (heap == NULL) {
      pvg_warn_once("an index buffer's address lies in no heap");
      r->e.cmd->failed = true;
      return;
   }
   add_op(r, (struct render_op){
                .kind = OP_DRAW_INDEXED,
                .indexed = {primitve_type, index_type, heap->id, index_count,
                            offset, instance_count, base_instance, base_vertex},
             });
}

void
mtl_draw_primitives_indirect(mtl_render_encoder *encoder,
                             enum mtl_primitive_type primitve_type,
                             uint64_t addr)
{
   struct pvg_render_encoder *r = encoder;
   sync_table(&r->e, r);
   uint64_t offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(r->e.cmd->dev, addr, &offset);
   if (heap == NULL) {
      pvg_warn_once("an indirect draw's address lies in no heap");
      r->e.cmd->failed = true;
      return;
   }
   add_op(r, (struct render_op){
                .kind = OP_DRAW_INDIRECT,
                .indirect = {.primitive = primitve_type,
                             .buffer = heap->id,
                             .offset = offset},
             });
}

void
mtl_draw_indexed_primitives_indirect(mtl_render_encoder *encoder,
                                     enum mtl_primitive_type primitve_type,
                                     enum mtl_index_type index_type,
                                     uint64_t index_addr,
                                     uint64_t index_buffer_length,
                                     uint64_t addr)
{
   struct pvg_render_encoder *r = encoder;
   sync_table(&r->e, r);
   uint64_t offset = 0, index_offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(r->e.cmd->dev, addr, &offset);
   struct pvg_heap *indices =
      pvg_device_heap_at(r->e.cmd->dev, index_addr, &index_offset);
   if (heap == NULL || indices == NULL) {
      pvg_warn_once("an indirect draw's or its indices' address lies in no "
                    "heap");
      r->e.cmd->failed = true;
      return;
   }
   add_op(r, (struct render_op){
                .kind = OP_DRAW_INDEXED_INDIRECT,
                .indirect = {primitve_type, index_type, indices->id, heap->id,
                             index_offset, offset},
             });
}

void
mtl_compute_write_timestamp(mtl_compute_encoder *encoder,
                            mtl_counter_heap *heap, uint32_t index,
                            bool precise)
{
   /* No counterpart. */
}

void
mtl_render_write_timestamp(mtl_render_encoder *encoder,
                           enum mtl_render_stages stage,
                           mtl_counter_heap *heap, uint32_t index)
{
}

/* The store actions go into command 26, which is written at the end. */
void
mtl_render_set_color_store_action(mtl_render_encoder *encoder,
                                  enum mtl_store_action action, uint32_t index)
{
   struct pvg_render_encoder *r = encoder;
   if (index < PVG_WIRE_MOST_COLOURS)
      r->pass.attachments[PVG_PASS_COLOUR + index].wire.store = action;
}

void
mtl_render_set_depth_store_action(mtl_render_encoder *encoder,
                                  enum mtl_store_action action)
{
   ((struct pvg_render_encoder *)encoder)
      ->pass.attachments[PVG_PASS_DEPTH]
      .wire.store = action;
}

void
mtl_render_set_stencil_store_action(mtl_render_encoder *encoder,
                                    enum mtl_store_action action)
{
   ((struct pvg_render_encoder *)encoder)
      ->pass.attachments[PVG_PASS_STENCIL]
      .wire.store = action;
}
