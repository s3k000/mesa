/* SPDX-License-Identifier: MIT */

#include "kk_shader.h"
#include "nir_builder.h"

/* Metal's mesh clip planes are rasterizer outputs only. Forward the actual
 * distances read by the fragment shader separately, with one scalar field
 * per plane so different invocations can write different components. */
struct mesh_distances {
   uint64_t available;
   unsigned slots[2][8];
   unsigned count, indices, flags, signs, stride;
   bool explicit_cull, failed;
};

static bool
distance_io(const nir_intrinsic_instr *intr, UNUSED const void *data)
{
   if (!nir_intrinsic_has_io_semantics(intr))
      return false;
   unsigned loc = nir_intrinsic_io_semantics(intr).location;
   return loc == VARYING_SLOT_CLIP_DIST0 || loc == VARYING_SLOT_CLIP_DIST1;
}

static void
prepare_distances(nir_shader *s, nir_variable_mode mode)
{
   NIR_PASS(_, s, nir_lower_io_to_scalar, mode, distance_io, NULL);
   NIR_PASS(_, s, nir_separate_merged_clip_cull_io);
}

static bool
link_distance(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct mesh_distances *d = data;
   bool input = b->shader->info.stage == MESA_SHADER_FRAGMENT;
   unsigned planes = b->shader->info.cull_distance_array_size;
   if (!input && planes &&
       intr->intrinsic == nir_intrinsic_set_vertex_and_primitive_count) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      nir_store_shared(b, intr->src[1].ssa, nir_imm_int(b, 0), .base = d->count);
      nir_pop_if(b, NULL);
      return true;
   }

   if (input ? !nir_is_input_load(intr) :
       intr->intrinsic != nir_intrinsic_store_per_vertex_output &&
       intr->intrinsic != nir_intrinsic_store_per_primitive_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned loc = sem.location;
   unsigned component = nir_intrinsic_component(intr);
   b->cursor = nir_before_instr(&intr->instr);

   if (!input && planes && intr->intrinsic == nir_intrinsic_store_per_primitive_output) {
      nir_def *prim = intr->src[1].ssa;
      if (loc == VARYING_SLOT_PRIMITIVE_INDICES) {
         nir_def *offset = nir_imul_imm(b, prim, d->stride);
         u_foreach_bit(i, nir_intrinsic_write_mask(intr)) {
            nir_def *index = nir_channel(b, intr->src[0].ssa, i);
            nir_store_shared(b, nir_u2u8(b, index), offset,
                             .base = d->indices + component + i, .align_mul = 1);
         }
         return true;
      }
      if (loc == VARYING_SLOT_CULL_PRIMITIVE) {
         nir_store_shared(b, nir_u2u8(b, intr->src[0].ssa), prim,
                          .base = d->flags, .align_mul = 1);
         nir_instr_remove(&intr->instr);
         d->explicit_cull = true;
         return true;
      }
   }
   if (loc < VARYING_SLOT_CLIP_DIST0 || loc > VARYING_SLOT_CULL_DIST1)
      return false;

   bool cull = loc >= VARYING_SLOT_CULL_DIST0;
   unsigned base = cull ? VARYING_SLOT_CULL_DIST0 : VARYING_SLOT_CLIP_DIST0;
   unsigned plane = (loc - base) * 4 + component;
   nir_src *offset = nir_get_io_offset_src(intr);
   if (!nir_src_is_const(*offset) || nir_src_as_uint(*offset) ||
       plane >= (cull ? planes : b->shader->info.clip_distance_array_size) ||
       plane >= 8) {
      d->failed = true;
      return false;
   }

   unsigned *slot = &d->slots[cull][plane];
   if (input) {
      if (!*slot) {
         if (!d->available) {
            d->failed = true;
            return false;
         }
         *slot = u_bit_scan64(&d->available);
         b->shader->info.inputs_read |= BITFIELD64_BIT(*slot);
      }
      sem.location = *slot;
      sem.num_slots = 1;
      nir_intrinsic_set_io_semantics(intr, sem);
      nir_intrinsic_set_component(intr, 0);
      return true;
   }

   nir_def *value = intr->src[0].ssa, *vertex = intr->src[1].ssa;
   if (*slot) {
      nir_store_per_vertex_output(b, value, vertex, nir_imm_int(b, 0),
                                  .src_type = nir_type_float32,
                                  .io_semantics.location = *slot,
                                  .io_semantics.num_slots = 1);
      b->shader->info.outputs_written |= BITFIELD64_BIT(*slot);
   }
   if (cull) {
      nir_def *negative = nir_b2i8(b, nir_flt_imm(b, value, 0.0f));
      nir_store_shared(b, negative, nir_imul_imm(b, vertex, planes),
                       .base = d->signs + plane, .align_mul = 1);
      nir_instr_remove(&intr->instr);
   }
   return cull || *slot;
}

static void
sync_shared(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

/* Index and distance stores may come from unrelated invocations. Resolve
 * them after all writes, before rasterization, even with no fragment inputs. */
static void
finish_culling(nir_shader *mesh, const struct mesh_distances *d)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(mesh);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_store_shared(&b, zero, zero, .base = d->count);
   nir_pop_if(&b, NULL);
   sync_shared(&b);

   b.cursor = nir_after_impl(impl);
   sync_shared(&b);
   nir_def *count = nir_load_shared(&b, 1, 32, zero, .base = d->count);
   unsigned planes = mesh->info.cull_distance_array_size;
   unsigned threads = nir_static_workgroup_size(mesh);
   nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "primitive");
   nir_store_var(&b, idx, tid, 1);
   nir_push_loop(&b);
   nir_def *prim = nir_load_var(&b, idx);
   nir_break_if(&b, nir_uge(&b, prim, count));
   nir_def *culled = nir_imm_false(&b);
   if (d->explicit_cull)
      culled = nir_ine_imm(&b, nir_load_shared(&b, 1, 8, prim, .base = d->flags,
                                               .align_mul = 1), 0);

   nir_def *vertex[3];
   for (unsigned i = 0; i < d->stride; ++i) {
      nir_def *v = nir_load_shared(&b, 1, 8, nir_imul_imm(&b, prim, d->stride),
                                   .base = d->indices + i, .align_mul = 1);
      vertex[i] = nir_imul_imm(&b, nir_u2u32(&b, v), planes);
   }
   for (unsigned p = 0; p < planes; ++p) {
      nir_def *all_negative = nir_imm_true(&b);
      for (unsigned i = 0; i < d->stride; ++i) {
         nir_def *sign = nir_load_shared(&b, 1, 8, vertex[i],
                                         .base = d->signs + p, .align_mul = 1);
         all_negative = nir_iand(&b, all_negative, nir_ine_imm(&b, sign, 0));
      }
      culled = nir_ior(&b, culled, all_negative);
   }
   nir_store_per_primitive_output(&b, nir_b2i32(&b, culled), prim, zero,
                                  .src_type = nir_type_uint32,
                                  .io_semantics.location = VARYING_SLOT_CULL_PRIMITIVE,
                                  .io_semantics.num_slots = 1);
   nir_store_var(&b, idx, nir_iadd_imm(&b, prim, threads), 1);
   nir_pop_loop(&b, NULL);
   mesh->info.outputs_written |= VARYING_BIT_CULL_PRIMITIVE;
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, mesh, nir_lower_vars_to_ssa);
}

bool
kk_nir_link_mesh_distances(nir_shader *mesh, nir_shader *fs)
{
   unsigned planes = mesh->info.cull_distance_array_size;
   if (!planes && !mesh->info.clip_distance_array_size)
      return true;
   struct mesh_distances d = {
      .available = BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32) &
                   ~(mesh->info.outputs_written | fs->info.inputs_read),
   };
   if (planes) {
      unsigned prims = mesh->info.mesh.max_primitives_out;
      d.stride = mesa_vertices_per_prim(mesh->info.mesh.primitive_type);
      if (!d.stride || d.stride > 3 || mesh->info.mesh.max_vertices_out > 256)
         return false;
      d.count = align(mesh->info.shared_size, 4);
      d.indices = d.count + 4;
      d.flags = d.indices + d.stride * prims;
      d.signs = d.flags + prims;
      unsigned bytes = d.signs + planes * mesh->info.mesh.max_vertices_out;
      if (bytes > 32768)
         return false;
      mesh->info.shared_size = bytes;
   }
   prepare_distances(fs, nir_var_shader_in);
   prepare_distances(mesh, nir_var_shader_out);
   nir_shader_intrinsics_pass(fs, link_distance, nir_metadata_control_flow, &d);
   nir_shader_intrinsics_pass(mesh, link_distance, nir_metadata_none, &d);
   if (d.failed)
      return false;
   if (planes)
      finish_culling(mesh, &d);
   return true;
}
