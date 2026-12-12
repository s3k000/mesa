/* SPDX-License-Identifier: MIT */

#include "kk_cmd_buffer.h"
#include "kk_shader.h"
#include "nir_builder.h"
#include "util/hash_table.h"

/* A record is private to one vertex or primitive of one mesh workgroup.
 * Pass its byte offset, never an address, as a flat input of the same
 * class. In particular rasterization picks the provoking vertex for us.
 * Interpolated triangle inputs use a primitive key to its three records.
 * The application can still set and read the complete PrimitiveID. */
struct mesh_spill {
   unsigned key, stride, records;
   unsigned offsets[32];
   uint32_t mask;
   bool primitive, interpolated;
   unsigned index_base, corners, label[2];
   unsigned payload, groups;
   nir_def *base, *size, *group_start;
   nir_def *fragment_record, *fragment_key;
   nir_def *vertices[3];
   nir_def *indices[3];
};

static nir_def *
linear_group(nir_builder *b)
{
   nir_def *id = nir_load_workgroup_id(b);
   nir_def *grid = nir_load_num_workgroups(b);
   nir_def *row = nir_iadd(b, nir_channel(b, id, 1),
                           nir_imul(b, nir_channel(b, grid, 1), nir_channel(b, id, 2)));
   return nir_iadd(b, nir_channel(b, id, 0), nir_imul(b, nir_channel(b, grid, 0), row));
}

/* Different tasks may emit grids of different sizes. Use a single upper
 * bound across all exits to leave their record ranges disjoint. */
static unsigned
task_bound(nir_shader *task)
{
   unsigned bound = 1;
   struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_block(block, nir_shader_get_entrypoint(task)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_launch_mesh_workgroups)
            continue;
         uint64_t groups = 1;
         for (unsigned i = 0; i < 3; ++i) {
            nir_scalar n = nir_scalar_resolved(intr->src[0].ssa, i);
            unsigned extent = nir_unsigned_upper_bound(task, ranges, n);
            groups *= MIN2(extent, 65535u);
         }
         bound = MAX2(bound, MIN2(groups, 1u << 22));
      }
   }
   _mesa_hash_table_destroy(ranges, NULL);
   return bound;
}

static bool
forward_task(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_launch_mesh_workgroups)
      return false;
   const struct mesh_spill *s = data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
   nir_def *draw = nir_load_per_draw_ptr_kk(b, 1, 64);
   nir_def *addr = nir_iadd_imm(b, draw, offsetof(struct kk_per_draw_data, mesh_batch_start));
   nir_def *first = nir_load_global(b, 1, 32, addr, .align_mul = 4);
   nir_def *index = nir_isub(b, linear_group(b), first);
   nir_store_task_payload(b, nir_imul_imm(b, index, s->groups),
                          nir_imm_int(b, s->payload), .align_mul = 4);
   nir_pop_if(b, NULL);
   nir_intrinsic_set_range(intr, s->payload + 4);
   return true;
}

static nir_def *
record_offset(nir_builder *b, const struct mesh_spill *s, nir_def *index)
{
   return nir_iadd(b, s->group_start, nir_imul_imm(b, index, s->stride));
}

static nir_def *
key_offset(nir_builder *b, const struct mesh_spill *s, nir_def *index)
{
   if (!s->interpolated)
      return record_offset(b, s, index);
   return nir_iadd_imm(b, nir_iadd(b, s->group_start, nir_imul_imm(b, index, 12)),
                       s->index_base);
}

/* Generate the key independently of the application's attribute writes.
 * A conditional store to one field need not dominate stores to the others.
 * As for the count itself, only invocation zero's arguments are used. */
static bool
emit_keys(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_set_vertex_and_primitive_count)
      return false;
   const struct mesh_spill *s = data;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *zero = nir_imm_int(b, 0);
   nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
   nir_def *count = nir_umin(b, intr->src[s->primitive ? 1 : 0].ssa,
                              nir_imm_int(b, s->records));
   nir_variable *var = nir_local_variable_create(b->impl, glsl_uint_type(), "record");
   nir_store_var(b, var, zero, 1);
   nir_push_loop(b);
   nir_def *i = nir_load_var(b, var);
   nir_break_if(b, nir_uge(b, i, count));
   nir_def *key = key_offset(b, s, i);
   nir_io_semantics sem = {.location = s->key, .num_slots = 1};
   if (s->primitive)
      nir_store_per_primitive_output(b, key, i, zero, .src_type = nir_type_uint32,
                                     .io_semantics = sem);
   else
      nir_store_per_vertex_output(b, key, i, zero, .src_type = nir_type_uint32,
                                  .io_semantics = sem);
   nir_store_var(b, var, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, NULL);
   if (s->label[0]) {
      /* Give each vertex a distinct binary label, one exact float per bit.
       * Vertices can be shared and indexed in any order. */
      nir_store_var(b, var, zero, 1);
      nir_push_loop(b);
      nir_def *v = nir_load_var(b, var);
      nir_break_if(b, nir_uge(b, v, intr->src[0].ssa));
      for (unsigned j = 0; j < 2; ++j) {
         nir_def *bits[4];
         for (unsigned k = 0; k < 4; ++k)
            bits[k] = nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, v, 4 * j + k), 1));
         nir_store_per_vertex_output(b, nir_vec(b, bits, 4), v, zero,
                                     .src_type = nir_type_float32,
                                     .io_semantics.location = s->label[j],
                                     .io_semantics.num_slots = 1);
      }
      nir_store_var(b, var, nir_iadd_imm(b, v, 1), 1);
      nir_pop_loop(b, NULL);
   }
   nir_pop_if(b, NULL);
   return true;
}

static nir_def *
record_address(nir_builder *b, const struct mesh_spill *s, nir_def *offset, unsigned bytes)
{
   /* Sizes and products were checked at recording. Also confine offsets
    * from undefined vertex data and helper invocations to this draw. */
   nir_def *last = nir_isub(b, s->size, nir_imm_int(b, bytes));
   return nir_iadd(b, s->base, nir_u2u64(b, nir_umin(b, offset, last)));
}

static nir_def *
label_weights(nir_builder *b, nir_intrinsic_instr *intr, const struct mesh_spill *s)
{
   /* Reuse the exact interpolation instruction, including sample/offset.
    * A bit unique to a corner interpolates to that corner's weight (or
    * its complement). Of three distinct labels at most one has no unique
    * bit: every nonconstant bit singles out a corner, and if all singled
    * out the same one, the other two labels would be identical. */
   nir_def *label[2];
   for (unsigned i = 0; i < 2; ++i) {
      label[i] = nir_load_interpolated_input(
         b, 4, 32, intr->src[0].ssa, nir_imm_int(b, 0), .dest_type = nir_type_float32,
         .io_semantics.location = s->label[i], .io_semantics.num_slots = 1);
   }
   nir_def *w[3], *missing[3];
   nir_def *one = nir_imm_float(b, 1);
   nir_def *remaining = one;
   for (unsigned i = 0; i < s->corners; ++i) {
      nir_def *index = s->indices[i];
      nir_def *mask = nir_ixor(b, index, s->indices[(i + 1) % s->corners]);
      if (s->corners == 3)
         mask = nir_iand(b, mask, nir_ixor(b, index, s->indices[(i + 2) % 3]));
      missing[i] = nir_ieq_imm(b, mask, 0);
      nir_def *bit = nir_find_lsb(b, nir_umax(b, mask, nir_imm_int(b, 1)));
      nir_def *vec = nir_bcsel(b, nir_ult_imm(b, bit, 4), label[0], label[1]);
      nir_def *x = nir_vector_extract(b, vec, nir_iand_imm(b, bit, 3));
      nir_def *set = nir_ine_imm(b, nir_iand_imm(b, nir_ushr(b, index, bit), 1), 0);
      nir_def *value = nir_bcsel(b, set, x, nir_fsub(b, one, x));
      w[i] = nir_bcsel(b, missing[i], nir_imm_float(b, 0), value);
      remaining = nir_fsub(b, remaining, w[i]);
   }
   for (unsigned i = 0; i < s->corners; ++i)
      w[i] = nir_bcsel(b, missing[i], remaining, w[i]);
   return nir_vec(b, w, s->corners);
}

static nir_def *
interpolate(nir_builder *b, nir_intrinsic_instr *intr,
            const struct mesh_spill *s, unsigned offset)
{
   nir_intrinsic_instr *interp = nir_src_as_intrinsic(intr->src[0]);
   enum glsl_interp_mode mode = nir_intrinsic_interp_mode(interp);
   nir_def *weights;
   if (s->label[0]) {
      weights = label_weights(b, intr, s);
   } else switch (interp->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
      weights = nir_load_barycentric_coord_pixel(b, 32, .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_centroid:
      weights = nir_load_barycentric_coord_centroid(b, 32, .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_sample:
      weights = nir_load_barycentric_coord_sample(b, 32, .interp_mode = mode);
      break;
   default:
      UNREACHABLE("unsupported interpolation in mesh record");
   }
   nir_def *result = NULL;
   for (unsigned i = 0; i < s->corners; ++i) {
      nir_def *addr = nir_iadd_imm(b, s->vertices[i], offset);
      nir_def *v = nir_build_load_global(b, intr->num_components, 32, addr, .align_mul = 4);
      nir_def *w = nir_channel(b, weights, i);
      result = i == 0 ? nir_fmul(b, v, w) : nir_ffma(b, v, w, result);
   }
   return result;
}

static bool
redirect_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct mesh_spill *s = data;
   if (!nir_intrinsic_has_io_semantics(intr) || &intr->def == s->fragment_key)
      return false;
   if (s->interpolated && intr->intrinsic == nir_intrinsic_store_per_primitive_output &&
       nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PRIMITIVE_INDICES) {
      /* Indices may be written by a different invocation from any vertex
       * field. Preserve component writes and the original vertex order. */
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *key = key_offset(b, s, intr->src[1].ssa);
      nir_def *dst = record_address(b, s, key, 12);
      u_foreach_bit(i, nir_intrinsic_write_mask(intr)) {
         unsigned component = nir_intrinsic_component(intr) + i;
         if (component >= s->corners)
            continue;
         nir_def *index = nir_channel(b, intr->src[0].ssa, i);
         nir_build_store_global(b, record_offset(b, s, index),
                                nir_iadd_imm(b, dst, 4 * component), .align_mul = 4);
      }
      return true;
   }
   unsigned slot = nir_intrinsic_io_semantics(intr).location - VARYING_SLOT_VAR0;
   if (slot >= 32 || !(s->mask & BITFIELD_BIT(slot)))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   unsigned field = s->offsets[slot] + 4 * nir_intrinsic_component(intr);
   if (b->shader->info.stage == MESA_SHADER_MESH) {
      nir_def *offset = record_offset(b, s, intr->src[1].ssa);
      nir_def *dst = nir_iadd_imm(b, record_address(b, s, offset, s->stride), field);
      /* Different invocations may own disjoint channels. Never perform
       * a read-modify-write of the complete record. */
      nir_build_store_global(b, intr->src[0].ssa, dst, .align_mul = 4,
                             .write_mask = nir_intrinsic_write_mask(intr));
      nir_instr_remove(&intr->instr);
   } else if (s->interpolated) {
      nir_def_replace(&intr->def, interpolate(b, intr, s, field));
   } else {
      nir_def *src = nir_iadd_imm(b, s->fragment_record, field);
      nir_def_replace(&intr->def, nir_build_load_global(b, intr->num_components,
                                                       32, src, .align_mul = 4));
   }
   return true;
}

static void
load_draw(nir_builder *b, struct mesh_spill *s)
{
   nir_def *draw = nir_load_per_draw_ptr_kk(b, 1, 64);
   nir_def *base = nir_iadd_imm(b, draw, offsetof(struct kk_per_draw_data, mesh_spill));
   nir_def *size = nir_iadd_imm(b, draw, offsetof(struct kk_per_draw_data, mesh_spill_size));
   s->base = nir_build_load_global_constant(b, 1, 64, base, .align_mul = 8);
   s->size = nir_build_load_global_constant(b, 1, 32, size, .align_mul = 4);
}

uint32_t
kk_nir_spill_mesh_outputs(nir_shader *task, nir_shader *mesh, nir_shader *fs,
                          bool primitive, bool interpolated, bool basis,
                          const uint8_t widths[32],
                          struct kk_mesh_assembly *assembly, unsigned assembly_bytes,
                          unsigned *groups_per_task)
{
   struct mesh_spill s = {
      .primitive = primitive || interpolated,
      .interpolated = interpolated,
      .corners = mesh->info.mesh.primitive_type == MESA_PRIM_LINES ? 2 : 3,
      .records = (primitive || interpolated) ? mesh->info.mesh.max_primitives_out :
                                               mesh->info.mesh.max_vertices_out,
      .groups = task ? task_bound(task) : 1,
   };
   for (unsigned i = 0; i < 32; ++i) {
      if (!widths[i])
         continue;
      s.mask |= BITFIELD_BIT(i);
      s.offsets[i] = s.stride;
      s.stride += 4 * widths[i];
   }
   if (s.mask)
      s.key = VARYING_SLOT_VAR0 + ffs(s.mask) - 1;
   if (basis) {
      uint32_t mask = s.mask & (s.mask - 1);
      if (util_bitcount(mask) < 2)
         return UINT32_MAX;
      s.label[0] = VARYING_SLOT_VAR0 + u_bit_scan(&mask);
      s.label[1] = VARYING_SLOT_VAR0 + u_bit_scan(&mask);
   }
   if (!s.records || s.records > 256 || mesh->info.mesh.max_vertices_out > 256)
      return UINT32_MAX;
   s.index_base = mesh->info.mesh.max_vertices_out * s.stride;
   /* The suffix belongs to exactly one physical group. Include it in
    * the stride before sizing a tile or encoding any record offsets. */
   unsigned records = interpolated ? s.index_base + 12 * s.records : s.records * s.stride;
   if (records > KK_MESH_BATCH_BYTES || assembly_bytes > KK_MESH_BATCH_BYTES - records)
      return UINT32_MAX;
   unsigned group_bytes = records + assembly_bytes;
   if (!group_bytes)
      return UINT32_MAX;
   *groups_per_task = s.groups;
   const bool tiled = kk_mesh_tile_groups(s.groups, group_bytes) != 0;
   if (task && !tiled) {
      s.payload = align(MAX2(task->info.task_payload_size, mesh->info.task_payload_size), 4);
      /* The task prepass moves this private suffix into global memory
       * before compiling either Metal stage. */
      if (s.payload > 16384)
         return UINT32_MAX;
      task->info.task_payload_size = mesh->info.task_payload_size = s.payload + 4;
      nir_shader_intrinsics_pass(task, forward_task, nir_metadata_none, &s);
   } else if (!task) {
      /* Rewrite application IDs before inserting the physical record index. */
      kk_nir_mesh_batches(mesh, 0);
   }

   nir_function_impl *ms = nir_shader_get_entrypoint(mesh);
   nir_builder b = nir_builder_at(nir_before_impl(ms));
   load_draw(&b, &s);
   nir_def *group = task ? linear_group(&b) : nir_channel(&b, nir_load_workgroup_id(&b), 0);
   if (tiled) {
      /* Only one task owns this tile. The application sees logical mesh
       * coordinates, but its spill storage starts at zero in every tile. */
      nir_def *draw = nir_load_per_draw_ptr_kk(&b, 1, 64);
      nir_def *addr = nir_iadd_imm(&b, draw, offsetof(struct kk_per_draw_data, mesh_tile_base));
      group = nir_isub(&b, group, nir_load_global_constant(&b, 1, 32, addr, .align_mul = 4));
   } else if (task) {
      nir_def *prefix = nir_load_task_payload(&b, 1, 32, nir_imm_int(&b, s.payload),
                                              .align_mul = 4);
      group = nir_iadd(&b, prefix, group);
   }
   s.group_start = nir_imul_imm(&b, group, group_bytes);
   if (assembly) {
      nir_def *block = record_address(&b, &s, s.group_start, group_bytes);
      kk_nir_assemble_mesh_outputs(mesh, fs, assembly, nir_iadd_imm(&b, block, records));
   }
   if (!s.mask) {
      nir_shader_gather_info(mesh, ms);
      nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
      return group_bytes;
   }
   nir_function_intrinsics_pass(ms, redirect_io, nir_metadata_none, &s);
   nir_function_intrinsics_pass(ms, emit_keys, nir_metadata_none, &s);
   b.cursor = nir_after_impl(ms);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_DEVICE,
               .memory_modes = nir_var_mem_global, .memory_semantics = NIR_MEMORY_ACQ_REL);
   nir_progress(true, ms, nir_metadata_none);
   NIR_PASS(_, mesh, nir_lower_vars_to_ssa);

   nir_function_impl *frag = nir_shader_get_entrypoint(fs);
   b = nir_builder_at(nir_before_impl(frag));
   load_draw(&b, &s);
   nir_barrier(&b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_DEVICE,
               .memory_modes = nir_var_mem_global, .memory_semantics = NIR_MEMORY_ACQUIRE);
   nir_io_semantics sem = {.location = s.key, .num_slots = 1};
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *key = s.primitive ?
      nir_load_per_primitive_input(&b, 1, 32, zero, .dest_type = nir_type_uint32, .io_semantics = sem) :
      nir_load_input(&b, 1, 32, zero, .dest_type = nir_type_uint32, .io_semantics = sem);
   s.fragment_record = record_address(&b, &s, key, interpolated ? 12 : s.stride);
   if (interpolated) {
      nir_def *indices = nir_build_load_global(&b, s.corners, 32, s.fragment_record,
                                               .align_mul = 4);
      for (unsigned i = 0; i < s.corners; ++i) {
         nir_def *offset = nir_channel(&b, indices, i);
         s.vertices[i] = record_address(&b, &s, offset, s.stride);
         if (basis)
            s.indices[i] = nir_udiv_imm(&b, nir_umod_imm(&b, offset, group_bytes), s.stride);
      }
   }
   s.fragment_key = key;
   nir_function_intrinsics_pass(frag, redirect_io, nir_metadata_none, &s);
   nir_progress(true, frag, nir_metadata_none);
   NIR_PASS(_, fs, nir_opt_dce);
   nir_shader_gather_info(mesh, ms);
   nir_shader_gather_info(fs, frag);
   return group_bytes;
}
