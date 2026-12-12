/* SPDX-License-Identifier: MIT */

#include "kk_shader.h"
#include "kk_cmd_buffer.h"
#include "nir_builder.h"

/* Distinguish the Metal grid limit from the Vulkan minimum. Also handle
 * task-payload atomics, which have no object-data equivalents in Metal. */
bool
kk_nir_needs_mesh_grid(nir_shader *task)
{
   bool candidate = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(task)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_task_payload_atomic ||
             intr->intrinsic == nir_intrinsic_task_payload_atomic_swap ||
             ((intr->intrinsic == nir_intrinsic_load_task_payload ||
               intr->intrinsic == nir_intrinsic_store_task_payload) &&
              (nir_intrinsic_access(intr) & ACCESS_ATOMIC)))
            return true;
         if (intr->intrinsic == nir_intrinsic_launch_mesh_workgroups) {
            /* With each axis <=65535, the only oversized legal grid has
             * three power-of-two dimensions. Exclude ordinary small grids. */
            unsigned fixed = 1, unknown = 0;
            for (unsigned i = 0; i < 3; ++i) {
               nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, i);
               if (!nir_scalar_is_const(s)) {
                  ++unknown;
                  continue;
               }
               unsigned n = nir_scalar_as_uint(s);
               if (!n || n > 65535 || !util_is_power_of_two_nonzero(n) ||
                   fixed > (1u << 22) / n) {
                  fixed = 0;
                  break;
               }
               fixed *= n;
            }
            /* The largest power of two in one 16-bit dimension is 2^15. */
            candidate |= fixed && ((uint64_t)fixed << (15 * unknown)) >= (1u << 22);
         }
      }
   }
   return candidate;
}

/* A Vulkan task may emit 2^22 groups, one more than an Apple10 object.
 * Pair adjacent object groups in X. Only duplicate a task if both evaluations
 * produce the same grid and payload and neither has externally visible writes.
 * A second invocation of a task with atomics, mutable inputs or subgroup
 * operations could change its result, even if its grid were constant. */
static bool
can_pair_objects(nir_shader *task)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(task)) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const:
         case nir_instr_type_alu:
         case nir_instr_type_phi:
         case nir_instr_type_jump:
         case nir_instr_type_undef:
            continue;
         case nir_instr_type_intrinsic:
            break;
         default:
            return false;
         }
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
            return false;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_workgroup_id:
         case nir_intrinsic_load_num_workgroups:
         case nir_intrinsic_load_local_invocation_id:
         case nir_intrinsic_load_local_invocation_index:
         case nir_intrinsic_load_workgroup_size:
         case nir_intrinsic_load_buffer_ptr_kk:
         case nir_intrinsic_load_per_draw_ptr_kk:
         case nir_intrinsic_load_global_constant:
         case nir_intrinsic_load_global_constant_offset:
         case nir_intrinsic_store_task_payload:
            break;
         case nir_intrinsic_launch_mesh_workgroups:
            break;
         default:
            return false;
         }
      }
   }
   return true;
}

/* Splitting the slowest non-unit dimension keeps the Vulkan primitive
 * order. At 2^22, at least two axes are non-unit and every one is even. */
static nir_def *
tile_extent(nir_builder *b, nir_def *grid)
{
   nir_def *z = nir_ugt_imm(b, nir_channel(b, grid, 2), 1);
   return nir_ushr(b, grid, nir_vec3(b, nir_imm_int(b, 0),
                                     nir_b2i32(b, nir_inot(b, z)), nir_b2i32(b, z)));
}

struct grid_pair {
   unsigned offset;
   bool forward_grid;
   bool linear;
};

static nir_def *
mesh_coordinates(nir_builder *b, nir_def *index, nir_def *grid)
{
   nir_def *nx = nir_channel(b, grid, 0);
   nir_def *ny = nir_channel(b, grid, 1);
   nir_def *row = nir_udiv(b, index, nx);
   return nir_vec3(b, nir_umod(b, index, nx), nir_umod(b, row, ny), nir_udiv(b, row, ny));
}

static bool
lower_grid_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_workgroup_id &&
       intr->intrinsic != nir_intrinsic_load_num_workgroups)
      return false;

   struct grid_pair *pair = data;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *result;
   if (b->shader->info.stage == MESA_SHADER_TASK) {
      result = nir_ushr(b, &intr->def, nir_imm_ivec3(b, 1, 0, 0));
   } else {
      pair->forward_grid = true;
      nir_def *header = nir_load_task_payload(b, 4, 32, nir_imm_int(b, pair->offset),
                                              .align_mul = 16);
      nir_def *grid = nir_trim_vector(b, header, 3);
      if (intr->intrinsic == nir_intrinsic_load_num_workgroups) {
         result = grid;
      } else if (pair->linear) {
         nir_def *index = nir_iadd(b, nir_channel(b, header, 3),
                                    nir_channel(b, &intr->def, 0));
         result = mesh_coordinates(b, index, grid);
      } else {
         nir_def *upper = nir_ine_imm(b, nir_channel(b, header, 3), 0);
         nir_def *offset = nir_isub(b, grid, tile_extent(b, grid));
         result = nir_iadd(b, &intr->def, nir_bcsel(b, upper, offset,
                                                    nir_imm_zero(b, 3, 32)));
      }
   }
   nir_def_rewrite_uses_after(&intr->def, result);
   return true;
}

static bool
lower_launch(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_launch_mesh_workgroups)
      return false;
   const struct grid_pair *pair = data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *grid = intr->src[0].ssa;
   nir_def *size = nir_imul(b, nir_channel(b, grid, 0), nir_channel(b, grid, 1));
   size = nir_imul(b, size, nir_channel(b, grid, 2));
   nir_def *split = nir_ieq_imm(b, size, 1u << 22);
   nir_def *side = nir_iand_imm(b, nir_channel(b, nir_load_workgroup_id(b), 0), 1);
   nir_def *upper = nir_ine_imm(b, side, 0);
   nir_def *unsplit = nir_bcsel(b, upper, nir_imm_zero(b, 3, 32), grid);
   nir_def *tile = nir_bcsel(b, split, tile_extent(b, grid), unsplit);
   if (pair->forward_grid) {
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      nir_store_task_payload(b, nir_vec4(b, nir_channel(b, grid, 0),
                                         nir_channel(b, grid, 1),
                                         nir_channel(b, grid, 2), side),
                             nir_imm_int(b, pair->offset), .align_mul = 16);
      nir_pop_if(b, NULL);
      nir_intrinsic_set_range(intr, pair->offset + 16);
   }
   nir_src_rewrite(&intr->src[0], tile);
   return true;
}

bool
kk_nir_pair_mesh_grid(nir_shader *task, nir_shader *mesh)
{
   if (!can_pair_objects(task))
      return false;

   unsigned existing = MAX2(task->info.task_payload_size, mesh->info.task_payload_size);
   struct grid_pair pair = {.offset = align(existing, 16)};
   /* A shader that never observes its grid needs no header. Keep the
    * full application payload available in that case. */
   if (pair.offset + 16 > 16384) {
      nir_foreach_block(block, nir_shader_get_entrypoint(mesh)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_workgroup_id ||
                op == nir_intrinsic_load_num_workgroups)
               return false;
         }
      }
   }

   nir_shader_intrinsics_pass(mesh, lower_grid_input, nir_metadata_control_flow, &pair);
   nir_shader_intrinsics_pass(task, lower_grid_input, nir_metadata_control_flow, &pair);
   nir_shader_intrinsics_pass(task, lower_launch, nir_metadata_none, &pair);
   if (pair.forward_grid)
      task->info.task_payload_size = mesh->info.task_payload_size = pair.offset + 16;
   NIR_PASS(_, task, nir_opt_constant_folding);
   NIR_PASS(_, task, nir_opt_dce);
   NIR_PASS(_, mesh, nir_opt_dce);
   return true;
}

/* A task that cannot be replayed runs exactly once as a compute group.
 * Its record contains a uint3 grid padded to 16 bytes, then the original
 * payload. Compute and render consume the same batch before the next batch
 * reuses this space. No task waits for another workgroup to finish. */
struct task_record {
   nir_def *physical_id;
   nir_def *original_id;
   nir_def *original_grid;
   nir_def *address;
};

static nir_def *
draw_field(nir_builder *b, unsigned offset, unsigned bits)
{
   nir_def *base = nir_load_per_draw_ptr_kk(b, 1, 64);
   return nir_load_global(b, 1, bits, nir_iadd_imm(b, base, offset),
                          .align_mul = bits / 8);
}

/* Only query consumers need a coherent 64-bit result. The command that
 * signals availability runs after both halves have been updated, so one
 * 32-bit atomic per group and an occasional carry suffice. */
static void
add_query(nir_builder *b, unsigned offset, nir_def *amount, bool paired)
{
   nir_def *addr = draw_field(b, offset, 64);
   nir_def *active = nir_ine_imm(b, addr, 0);
   nir_def *first = nir_ieq_imm(b, nir_load_local_invocation_index(b), 0);
   if (paired) {
      nir_def *x = nir_channel(b, nir_load_workgroup_id(b), 0);
      first = nir_iand(b, first, nir_ieq_imm(b, nir_iand_imm(b, x, 1), 0));
   }
   nir_push_if(b, nir_iand(b, first, active));
   nir_def *old = nir_global_atomic(b, 32, addr, amount, .atomic_op = nir_atomic_op_iadd);
   nir_push_if(b, nir_ult(b, nir_iadd(b, old, amount), old));
   nir_global_atomic(b, 32, nir_iadd_imm(b, addr, 4), nir_imm_int(b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}

static bool
count_primitives(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_set_vertex_and_primitive_count)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   add_query(b, offsetof(struct kk_per_draw_data, mesh_primitives),
             intr->src[1].ssa, false);
   return true;
}

void
kk_nir_mesh_queries(nir_shader *shader, bool paired)
{
   const bool mesh = shader->info.stage == MESA_SHADER_MESH;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   unsigned size = 1;
   for (unsigned i = 0; i < 3; ++i)
      size *= shader->info.workgroup_size[i];
   add_query(&b, mesh ? offsetof(struct kk_per_draw_data, mesh_invocations) :
                       offsetof(struct kk_per_draw_data, task_invocations),
             nir_imm_int(&b, size), paired);
   nir_progress(true, impl, nir_metadata_none);
   if (mesh)
      nir_shader_intrinsics_pass(shader, count_primitives, nir_metadata_none, NULL);
}

static nir_def *
record_address(nir_builder *b, nir_def *index, unsigned stride)
{
   nir_def *base = draw_field(b, offsetof(struct kk_per_draw_data, mesh_records), 64);
   return nir_iadd(b, base, nir_u2u64(b, nir_imul_imm(b, index, stride)));
}

static bool
lower_record(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct task_record *r = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
      if (!r || r->physical_id == &intr->def)
         return false;
      nir_def_replace(&intr->def, r->original_id);
      return true;
   case nir_intrinsic_load_num_workgroups:
      if (!r)
         return false;
      nir_def_replace(&intr->def, r->original_grid);
      return true;
   case nir_intrinsic_launch_mesh_workgroups:
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      nir_store_global(b, intr->src[0].ssa, r->address, .align_mul = 16);
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   case nir_intrinsic_barrier: {
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_mem_task_payload))
         return false;
      nir_intrinsic_set_memory_modes(intr, (modes & ~nir_var_mem_task_payload) |
                                           nir_var_mem_global);
      return true;
   }
   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_store_task_payload:
   case nir_intrinsic_task_payload_atomic:
   case nir_intrinsic_task_payload_atomic_swap:
      break;
   default:
      return false;
   }

   bool store = intr->intrinsic == nir_intrinsic_store_task_payload;
   nir_def *base = r ? r->address :
      nir_load_task_payload(b, 1, 64, nir_imm_int(b, 16), .align_mul = 16);
   nir_def *offset = nir_iadd_imm(b, intr->src[store ? 1 : 0].ssa,
                                  16 + nir_intrinsic_base(intr));
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, offset));
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   nir_def *value;
   if (store || intr->intrinsic == nir_intrinsic_load_task_payload) {
      unsigned alignment = MIN2(16, nir_intrinsic_align(intr));
      if (store) {
         nir_store_global(b, intr->src[0].ssa, addr, .align_mul = alignment,
                          .write_mask = nir_intrinsic_write_mask(intr), .access = access);
         nir_instr_remove(&intr->instr);
         return true;
      }
      value = nir_load_global(b, intr->def.num_components, intr->def.bit_size, addr,
                              .align_mul = alignment, .access = access);
   } else if (intr->intrinsic == nir_intrinsic_task_payload_atomic) {
      value = nir_global_atomic(b, intr->def.bit_size, addr, intr->src[1].ssa,
                                .atomic_op = nir_intrinsic_atomic_op(intr), .access = access);
   } else {
      value = nir_global_atomic_swap(b, intr->def.bit_size, addr, intr->src[1].ssa,
                                     intr->src[2].ssa,
                                     .atomic_op = nir_intrinsic_atomic_op(intr), .access = access);
   }
   nir_def_replace(&intr->def, value);
   return true;
}

void
kk_nir_mesh_batches(nir_shader *shader, unsigned stride)
{
   /* Recover the source workgroup coordinates from a linear batch. The
    * indirect grid is read on the GPU only when the command executes. */
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(shader)));
   struct task_record r = {0};
   r.physical_id = nir_load_workgroup_id(&b);
   nir_def *local = nir_channel(&b, r.physical_id, 0);
   nir_def *first = draw_field(&b, offsetof(struct kk_per_draw_data, mesh_batch_start), 32);
   nir_def *linear = nir_iadd(&b, first, local);
   nir_def *grid = draw_field(&b, offsetof(struct kk_per_draw_data, mesh_grid_addr), 64);
   r.original_grid = nir_load_global(&b, 3, 32, grid, .align_mul = 4);
   r.original_id = mesh_coordinates(&b, linear, r.original_grid);
   if (stride)
      r.address = record_address(&b, local, stride);
   nir_shader_intrinsics_pass(shader, lower_record, nir_metadata_none, &r);
}

nir_shader *
kk_nir_mesh_prepass(nir_shader *task, nir_shader *mesh, unsigned *record_bytes,
                    unsigned tile_groups)
{
   unsigned bytes = MAX2(task->info.task_payload_size, mesh->info.task_payload_size);
   unsigned stride = 16 + align(bytes, 16);
   *record_bytes = stride;
   kk_nir_mesh_batches(task, stride);
   task->info.stage = MESA_SHADER_COMPUTE;
   task->info.next_stage = MESA_SHADER_NONE;
   task->info.task_payload_size = 0;
   NIR_PASS(_, task, nir_opt_dce);

   /* Read application payloads from the record before inserting loads of
    * the private Metal payload used to carry the grid and record address. */
   nir_shader_intrinsics_pass(mesh, lower_record, nir_metadata_control_flow, NULL);
   struct grid_pair pair = {.linear = tile_groups != 0};
   nir_shader_intrinsics_pass(mesh, lower_grid_input, nir_metadata_control_flow, &pair);
   mesh->info.task_payload_size = 32;
   NIR_PASS(_, mesh, nir_opt_dce);

   nir_builder obj = nir_builder_init_simple_shader(MESA_SHADER_TASK, task->options,
                                                    "mesh_from_records");
   obj.shader->info.io_lowered = true;
   obj.shader->info.next_stage = MESA_SHADER_MESH;
   obj.shader->info.task_payload_size = 32;
   for (unsigned i = 0; i < 3; ++i)
      obj.shader->info.workgroup_size[i] = 1;
   nir_def *x = nir_channel(&obj, nir_load_workgroup_id(&obj), 0);
   nir_def *addr = record_address(&obj, tile_groups ? x : nir_ushr_imm(&obj, x, 1), stride);
   nir_def *size = nir_load_global(&obj, 3, 32, addr, .align_mul = 16);
   nir_store_task_payload(&obj, addr, nir_imm_int(&obj, 16), .align_mul = 16);
   if (tile_groups) {
      /* Retain the original grid even when the last tile ends in the
       * middle of a row. Empty tiles launch no mesh shader invocations. */
      nir_def *base = draw_field(&obj, offsetof(struct kk_per_draw_data, mesh_tile_base), 32);
      nir_def *nx = nir_channel(&obj, size, 0);
      nir_def *ny = nir_channel(&obj, size, 1);
      nir_def *nz = nir_channel(&obj, size, 2);
      nir_def *total = nir_imul(&obj, nir_imul(&obj, nx, ny), nz);
      nir_def *n = nir_umin(&obj, nir_usub_sat(&obj, total, base), nir_imm_int(&obj, tile_groups));
      nir_store_task_payload(&obj, nir_vec4(&obj, nx, ny, nz, base), nir_imm_int(&obj, 0),
                             .align_mul = 16);
      nir_def *one = nir_imm_int(&obj, 1);
      nir_launch_mesh_workgroups(&obj, nir_vec3(&obj, n, one, one), .range = 32);
      return obj.shader;
   }
   nir_launch_mesh_workgroups(&obj, size, .range = 32);
   nir_shader_intrinsics_pass(obj.shader, lower_launch, nir_metadata_none, &pair);
   return obj.shader;
}
