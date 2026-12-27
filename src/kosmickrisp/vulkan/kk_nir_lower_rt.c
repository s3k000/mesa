/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "kk_rt_pipeline.h"

#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_device.h"
#include "kk_physical_device.h"
#include "kk_shader.h"

#include "kosmickrisp/compiler/nir_to_msl.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_deref.h"
#include "compiler/spirv/spirv.h"

#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include "vk_pipeline_layout.h"

#include <stdlib.h>
#include <string.h>

#if KK_REMOTE && !defined(_WIN32)
static bool
kk_rt_keep_atomic(const nir_instr *instr, const void *data)
{
   (void)data;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_global_atomic ||
       intr->def.bit_size != 32)
      return true;

   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   return op != nir_atomic_op_fmin && op != nir_atomic_op_fmax;
}
#endif

/* Rewrite nir_var_shader_call_data_in and nir_var_ray_hit_attrib derefs to
 * 32-bit explicit-offset derefs so nir_lower_explicit_io lowers all arbitrary
 * struct/array/vector/dynamic-index accesses cleanly without bit-size changes:
 *
 * - call_data_in (AHIT/CHIT/Miss/Callable): nir_var_function_temp cast from
 *   the 32-bit signed-wrapping relative offset stored at [stack_ptr + 40].
 * - ray_hit_attrib in ClosestHit: nir_var_function_temp at offset 0 of the
 *   stage's own stack frame [stack_ptr + 0..31], preserved across recursion.
 * - ray_hit_attrib in AnyHit/Intersection: nir_var_mem_shared at offset 0..31
 *   (lowered in the Uber-Shader to worker_stack_base + 0..31).
 */
static bool
lower_rt_interface_derefs(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   const mesa_shader_stage stage = nir->info.stage;
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;

         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (!nir_deref_mode_is_one_of(
                deref, nir_var_shader_call_data_in | nir_var_ray_hit_attrib))
            continue;

         const bool is_call_data_in =
            nir_deref_mode_is(deref, nir_var_shader_call_data_in);
         const nir_variable_mode new_mode =
            (!is_call_data_in &&
             (stage == MESA_SHADER_ANY_HIT || stage == MESA_SHADER_INTERSECTION))
               ? nir_var_mem_shared
               : nir_var_function_temp;

         deref->modes = new_mode;
         progress = true;

         if (deref->deref_type == nir_deref_type_var) {
            b.cursor = nir_before_instr(&deref->instr);
            nir_def *offset;
            if (is_call_data_in) {
               offset = nir_load_scratch(&b, 1, 32,
                                         nir_imm_int(&b, KK_RT_FRAME_PAYLOAD_OFF),
                                         .align_mul = 4);
            } else {
               offset = nir_imm_int(&b, KK_RT_FRAME_HIT_ATTRIB_OFF);
            }
            nir_deref_instr *cast = nir_build_deref_cast(
               &b, offset, new_mode, deref->var->type, 0);
            nir_def_replace(&deref->def, &cast->def);
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* Move all ray-intrinsic loads that can be clobbered by nested trace_ray /
 * execute_callable calls to the top of the stage entrypoint BEFORE
 * nir_lower_shader_calls so live parent values are automatically spilled onto
 * the per-worker call stack. Never called on Intersection or AnyHit (which
 * cannot recurse and where gl_RayTmaxEXT can change across reportIntersection).
 */
static bool
hoist_rt_intrinsics_to_top(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cursor target = nir_before_impl(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_shader_record_ptr:
         case nir_intrinsic_load_ray_flags:
         case nir_intrinsic_load_ray_world_origin:
         case nir_intrinsic_load_ray_world_direction:
         case nir_intrinsic_load_ray_object_origin:
         case nir_intrinsic_load_ray_object_direction:
         case nir_intrinsic_load_ray_t_min:
         case nir_intrinsic_load_ray_t_max:
         case nir_intrinsic_load_ray_hit_kind:
         case nir_intrinsic_load_instance_id:
         case nir_intrinsic_load_ray_instance_custom_index:
         case nir_intrinsic_load_ray_geometry_index:
         case nir_intrinsic_load_primitive_id:
         case nir_intrinsic_load_ray_object_to_world:
         case nir_intrinsic_load_ray_world_to_object:
         case nir_intrinsic_load_cull_mask:
         case nir_intrinsic_load_ray_triangle_vertex_positions:
            nir_instr_move(target, instr);
            progress = true;
            break;
         default:
            break;
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

void
kk_rt_preprocess_stage(struct kk_device *dev, nir_shader *nir,
                       const struct vk_pipeline_robustness_state *rs,
                       uint32_t *est_stack_size_out)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   /* Reserve [0..KK_RT_FRAME_HEADER_SIZE) before any pass allocates scratch. */
   nir->scratch_size = MAX2(nir->scratch_size, KK_RT_FRAME_HEADER_SIZE);

   NIR_PASS(_, nir, kk_nir_lower_denorm_flush);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   msl_preprocess_nir_workarounds(nir, pdev->settings.disabled_workarounds);
   msl_preprocess_nir(nir);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_memory_model);
   /* Promote shaderRecordEXT (nir_var_mem_constant) to nir_var_mem_global so
    * reads lower to coherent AIR_AS_DEVICE loads alongside SBT handle loads. */
   {
      bool promoted_const = false;
      nir_foreach_variable_with_modes(var, nir, nir_var_mem_constant) {
         var->data.mode = nir_var_mem_global;
         promoted_const = true;
      }
      if (promoted_const)
         nir_fixup_deref_modes(nir);
   }

   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_global | nir_var_mem_constant,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            kk_buffer_addr_format(rs->storage_buffers));
#if KK_REMOTE && !defined(_WIN32)
   if (dev->vk.enabled_features.shaderBufferFloat32AtomicMinMax)
      NIR_PASS(_, nir, nir_lower_atomics, kk_rt_keep_atomic);
#endif
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            kk_buffer_addr_format(rs->uniform_buffers));

   /* Keep inline rayQueryEXT variables out of function_temp so
    * nir_lower_explicit_io does not lower their derefs to integer offsets;
    * kk_rt_lower_stage_descriptors restores them to locals afterwards. */
   {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      bool moved_rq = false;
      nir_foreach_function_temp_variable_safe(var, impl) {
         if (!var->data.ray_query)
            continue;
         exec_node_remove(&var->node);
         var->data.mode = nir_var_shader_temp;
         nir_shader_add_variable(nir, var);
         moved_rq = true;
      }
      if (moved_rq)
         nir_fixup_deref_modes(nir);
   }

   /* Lower call payloads, hit attributes, and any remaining function_temp
    * variables to explicit scratch offsets. */
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
            nir_var_function_temp | nir_var_shader_call_data_out |
               nir_var_shader_call_data_in | nir_var_ray_hit_attrib,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, lower_rt_interface_derefs);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_function_temp | nir_var_shader_call_data_out,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   /* Resolve BDA acceleration structures once while descriptors are intact. */
   NIR_PASS(_, nir, kk_nir_lower_rq_addresses);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_call_data_in |
               nir_var_shader_call_data_out | nir_var_ray_hit_attrib |
               nir_var_system_value | nir_var_mem_push_const |
               nir_var_mem_constant | nir_var_mem_shared,
            NULL);
   nir->info.shared_size = 0;

   if (est_stack_size_out)
      *est_stack_size_out = align(MAX2(nir->scratch_size, KK_RT_FRAME_HEADER_SIZE), 16u);
}

/* ------------------------------------------------------------------------
 * Uber-Compute Switch-Dispatch Builder
 * ------------------------------------------------------------------------ */

struct kk_rt_uber_vars {
   /* The stack is the function's own memory, not a part of the dispatch's */
   bool local_stack;

   nir_variable *worker_stack_base;
   nir_variable *stack_stride;
   nir_variable *max_recursion_depth;

   nir_variable *shader_id;
   nir_variable *stack_ptr;
   nir_variable *recursion_depth;
   nir_variable *shader_record_ptr;
   nir_variable *payload_abs_offset;

   /* A call that a shader asks for: the size of its frame, or 0 for none, the
    * shader to go on with, and the payload in the frame. See emit_transfer. */
   nir_variable *call_frame_size;
   nir_variable *call_resume_id;
   nir_variable *call_payload;

   nir_variable *launch_id;
   nir_variable *launch_size;

   /* Active trace_ray / hit parameters */
   nir_variable *accel_struct;
   /* Its instances' offsets into the hit table, or 0: ask the directory */
   nir_variable *sbt_offsets;
   nir_variable *flags;
   nir_variable *cull_mask;
   nir_variable *sbt_offset;
   nir_variable *sbt_stride;
   nir_variable *miss_index;
   nir_variable *origin;
   nir_variable *tmin;
   nir_variable *direction;
   nir_variable *ray_tmax;
   nir_variable *hit_tmax;

   /* Current candidate/committed hit state */
   nir_variable *hit_kind;
   nir_variable *comm_hit_kind;
   nir_variable *instance_id;
   nir_variable *instance_custom_index;
   nir_variable *geometry_index;
   nir_variable *primitive_index;
   nir_variable *otw[4];
   nir_variable *wto[4];
   nir_variable *obj_origin;
   nir_variable *obj_direction;
   nir_variable *tri_verts[3];

   /* AnyHit / Intersection control */
   nir_variable *ahit_accept;
   nir_variable *ahit_terminate;
   nir_variable *isec_terminated;
   nir_variable *isec_cand_opaque;
   nir_variable *isec_anyhit_id;

   /* Single hardware ray_query object (shader_temp until inlining completes). */
   nir_variable *rq;
};

struct kk_rt_switch_case {
   uint32_t shader_id;
   nir_function *fn;
};

struct kk_rt_uber_ctx {
   struct kk_device *dev;
   struct kk_rt_pipeline *pipeline;
   VkPipelineCreateFlags2KHR create_flags;
   nir_shader *uber;
   struct kk_rt_uber_vars vars;

   bool uses_anyhit;
   bool uses_isec;
   bool uses_chit;
   bool uses_miss;
   bool uses_callable;
   bool uses_otw;
   bool uses_wto;
   bool uses_obj_ray;
   bool uses_pos_fetch;
   /* Some trace has its structure from a descriptor */
   bool uses_sbt_directory;

   /* Every shader a ray calls is put in place of the trace that calls it, see
    * plan_inline_calls. The offsets are those of the frames on the stack. */
   bool inline_calls;
   uint32_t inline_levels; /* of traces, the ray generation shader's are 1 */
   uint32_t inline_callee_frame;
   uint32_t inline_leaf_sp;
   uint32_t inline_anyhit_sp;
   uint32_t inline_stack_size;
   struct {
      nir_function *traversal_fn;
      struct util_dynarray cases; /* hit and miss, struct kk_rt_switch_case */
   } level[KK_RT_MAX_RECURSION_DEPTH + 1];
   struct util_dynarray callable_cases; /* struct kk_rt_switch_case */

   struct util_dynarray main_cases;   /* struct kk_rt_switch_case */
   struct util_dynarray anyhit_cases; /* struct kk_rt_switch_case */
   struct util_dynarray isec_cases;   /* struct kk_rt_switch_case */
};

static nir_def *
load_rt_params_ptr(nir_builder *b)
{
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *addr =
      nir_iadd_imm(b, root, offsetof(struct kk_root_descriptor_table, cs.rt_params));
   return nir_load_global_constant(b, 1, 64, addr, .align_mul = 8);
}

static nir_def *
load_rt_param(nir_builder *b, unsigned num_components, unsigned bit_size,
              unsigned offset, unsigned align_mul)
{
   nir_def *params = load_rt_params_ptr(b);
   return nir_load_global_constant(b, num_components, bit_size,
                                   nir_iadd_imm(b, params, offset),
                                   .align_mul = align_mul);
}

static nir_def *
worker_addr_from_off(nir_builder *b, const struct kk_rt_uber_vars *v,
                     nir_def *byte_offset)
{
   return nir_iadd(b, nir_load_var(b, v->worker_stack_base),
                   nir_u2u64(b, byte_offset));
}

static nir_def *
frame_addr(nir_builder *b, const struct kk_rt_uber_vars *v, nir_def *sp,
           unsigned field_offset)
{
   nir_def *off = field_offset ? nir_iadd_imm(b, sp, field_offset) : sp;
   return worker_addr_from_off(b, v, off);
}

/* The stack by a byte offset from its start. */
static nir_def *
load_stack(nir_builder *b, const struct kk_rt_uber_vars *v,
           unsigned num_components, unsigned bit_size, nir_def *offset,
           unsigned align_mul, unsigned align_offset,
           enum gl_access_qualifier access)
{
   if (v->local_stack)
      return nir_load_scratch(b, num_components, bit_size, offset,
                              .align_mul = align_mul,
                              .align_offset = align_offset);
   return nir_load_global(b, num_components, bit_size,
                          worker_addr_from_off(b, v, offset),
                          .align_mul = align_mul, .align_offset = align_offset,
                          .access = access);
}

static void
store_stack(nir_builder *b, const struct kk_rt_uber_vars *v, nir_def *value,
            nir_def *offset, unsigned align_mul, unsigned align_offset,
            unsigned write_mask, enum gl_access_qualifier access)
{
   if (v->local_stack) {
      nir_store_scratch(b, value, offset, .align_mul = align_mul,
                        .align_offset = align_offset, .write_mask = write_mask);
      return;
   }
   nir_store_global(b, value, worker_addr_from_off(b, v, offset),
                    .align_mul = align_mul, .align_offset = align_offset,
                    .write_mask = write_mask, .access = access);
}

static void
copy_stack_32_bytes(nir_builder *b, const struct kk_rt_uber_vars *v,
                    nir_def *dst, nir_def *src)
{
   nir_def *w0 = load_stack(b, v, 4, 32, src, 16, 0, 0);
   nir_def *w1 = load_stack(b, v, 4, 32, nir_iadd_imm(b, src, 16), 16, 0, 0);
   store_stack(b, v, w0, dst, 16, 0, 0xf, 0);
   store_stack(b, v, w1, nir_iadd_imm(b, dst, 16), 16, 0, 0xf, 0);
}

/* What a shader leaves in shader_id for emit_transfer to return to its caller */
#define KK_RT_SHADER_ID_RETURN UINT32_MAX

static void
emit_rt_return(nir_builder *b, const struct kk_rt_uber_vars *v)
{
   nir_store_var(b, v->shader_id,
                 nir_imm_int(b, v->local_stack ? KK_RT_SHADER_ID_NONE
                                               : KK_RT_SHADER_ID_RETURN),
                 0x1);
}

static nir_def *
frame_in_stack(nir_builder *b, const struct kk_rt_uber_vars *v, nir_def *sp)
{
   nir_def *stride = nir_load_var(b, v->stack_stride);
   return nir_iand(
      b, nir_uge_imm(b, stride, KK_RT_FRAME_HEADER_SIZE),
      nir_uge(b, nir_iadd_imm(b, stride, -(int)KK_RT_FRAME_HEADER_SIZE), sp));
}

/* Calls and returns for the shader that just ran. There is one copy of this
 * behind all shaders, and not one in each: pipelines have hundreds of them, and
 * the time Metal's compiler takes goes with the square of the whole. */
static void
emit_transfer(nir_builder *b, const struct kk_rt_uber_vars *v)
{
   static_assert(KK_RT_FRAME_CALLER_SP_OFF == KK_RT_FRAME_RETURN_ID_OFF + 4 &&
                    KK_RT_FRAME_PAYLOAD_OFF == KK_RT_FRAME_RETURN_ID_OFF + 8 &&
                    KK_RT_FRAME_CALLER_DEPTH_OFF ==
                       KK_RT_FRAME_RETURN_ID_OFF + 12,
                 "one vector");

   nir_def *sp = nir_load_var(b, v->stack_ptr);
   nir_def *depth = nir_load_var(b, v->recursion_depth);
   nir_def *callee = nir_load_var(b, v->shader_id);
   nir_def *frame_size = nir_load_var(b, v->call_frame_size);

   nir_push_if(b, nir_ine_imm(b, frame_size, 0));
   {
      nir_def *new_sp = nir_iadd(b, sp, frame_size);
      nir_def *resume_id = nir_load_var(b, v->call_resume_id);
      nir_def *payload = nir_iadd(b, sp, nir_load_var(b, v->call_payload));
      nir_def *stride = nir_load_var(b, v->stack_stride);

      /* Only traces count as recursion */
      nir_def *trace = nir_ieq_imm(b, callee, KK_RT_SHADER_ID_TRAVERSAL);
      nir_def *depth_ok = nir_ior(
         b, nir_inot(b, trace),
         nir_ult(b, depth, nir_load_var(b, v->max_recursion_depth)));
      nir_def *stack_ok = nir_iand(
         b, nir_ult(b, sp, new_sp),
         nir_iand(b, nir_uge_imm(b, stride, KK_RT_FRAME_HEADER_SIZE),
                  nir_uge(b,
                          nir_iadd_imm(b, stride,
                                       -(int)KK_RT_FRAME_HEADER_SIZE),
                          new_sp)));
      nir_def *callable = nir_ine_imm(b, callee, KK_RT_SHADER_ID_NONE);

      nir_push_if(b, nir_iand(b, callable, nir_iand(b, depth_ok, stack_ok)));
      {
         nir_store_global(
            b,
            nir_vec4(b, resume_id, sp, nir_isub(b, payload, new_sp), depth),
            frame_addr(b, v, new_sp, KK_RT_FRAME_RETURN_ID_OFF),
            .align_mul = 16, .write_mask = 0xf);
         nir_store_var(b, v->stack_ptr, new_sp, 0x1);
         nir_store_var(b, v->payload_abs_offset, payload, 0x1);
         nir_store_var(b, v->recursion_depth,
                       nir_iadd(b, depth, nir_b2i32(b, trace)), 0x1);
      }
      nir_push_else(b, NULL);
      {
         nir_store_var(b, v->shader_id, resume_id, 0x1);
      }
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      nir_push_if(b, nir_ieq_imm(b, callee, KK_RT_SHADER_ID_RETURN));
      nir_push_if(b, frame_in_stack(b, v, sp));
      nir_def *frame = nir_load_global(
         b, 4, 32, frame_addr(b, v, sp, KK_RT_FRAME_RETURN_ID_OFF),
         .align_mul = 16);
      nir_store_var(b, v->shader_id, nir_channel(b, frame, 0), 0x1);
      nir_store_var(b, v->stack_ptr, nir_channel(b, frame, 1), 0x1);
      nir_store_var(b, v->recursion_depth, nir_channel(b, frame, 3), 0x1);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   /* A stack pointer outside of the worker's stack ends the invocation, and
    * nobody reads or writes there. */
   nir_push_if(b, nir_inot(b, frame_in_stack(b, v, nir_load_var(b, v->stack_ptr))));
   nir_store_var(b, v->shader_id, nir_imm_int(b, KK_RT_SHADER_ID_NONE), 0x1);
   nir_pop_if(b, NULL);
}

struct sbt_lookup_result {
   nir_def *general_or_chit_id;
   nir_def *anyhit_id;
   nir_def *isec_id;
   nir_def *record_ptr;
};

/* Bounds-checked SBT lookup for a region at `region_offset` in
 * struct kk_rt_dispatch_params. Null / out-of-bounds / wrong-magic entries
 * safely return all-zero IDs and record_ptr = 0 without reading OOB memory. */
static struct sbt_lookup_result
emit_sbt_lookup(nir_builder *b, unsigned region_offset, nir_def *index,
                bool load_hit_ids)
{
   nir_def *base_addr = load_rt_param(
      b, 1, 64, region_offset + offsetof(struct kk_rt_sbt_region, addr), 8);
   nir_def *stride = load_rt_param(
      b, 1, 64, region_offset + offsetof(struct kk_rt_sbt_region, stride), 8);
   nir_def *size = load_rt_param(
      b, 1, 64, region_offset + offsetof(struct kk_rt_sbt_region, size), 8);

   nir_def *byte_off = index ? nir_imul(b, nir_u2u64(b, index), stride)
                             : nir_imm_int64(b, 0);
   nir_def *has_space = nir_uge_imm(b, size, KK_RT_HANDLE_SIZE);
   nir_def *max_off = nir_iadd_imm(b, size, -(int64_t)KK_RT_HANDLE_SIZE);
   nir_def *in_bounds = nir_iand(
      b, nir_ine_imm(b, base_addr, 0),
      nir_iand(b, has_space, nir_uge(b, max_off, byte_off)));

   nir_def *z32 = nir_imm_int(b, 0);
   nir_def *z64 = nir_imm_int64(b, 0);

   nir_def *out_main = z32;
   nir_def *out_ahit = z32;
   nir_def *out_isec = z32;
   nir_def *out_rec = z64;

   nir_push_if(b, in_bounds);
   {
      nir_def *entry_addr = nir_iadd(b, base_addr, byte_off);
      /* Read SBT entries through coherent device memory (not constant cache)
       * since Vulkan permits GPU-written or recycled SBT buffers. */
      nir_def *hdr = nir_load_global(
         b, load_hit_ids ? 4 : 2, 32, entry_addr, .align_mul = 16);
      nir_def *magic_ok =
         nir_ieq_imm(b, nir_channel(b, hdr, 0), KK_RT_HANDLE_MAGIC);
      out_main = nir_bcsel(b, magic_ok, nir_channel(b, hdr, 1), z32);
      if (load_hit_ids) {
         out_ahit = nir_bcsel(b, magic_ok, nir_channel(b, hdr, 2), z32);
         out_isec = nir_bcsel(b, magic_ok, nir_channel(b, hdr, 3), z32);
      }
      out_rec = nir_bcsel(
         b, magic_ok, nir_iadd_imm(b, entry_addr, KK_RT_HANDLE_SIZE), z64);
   }
   nir_push_else(b, NULL);
   {
   }
   nir_pop_if(b, NULL);

   struct sbt_lookup_result res = {
      .general_or_chit_id = nir_if_phi(b, out_main, z32),
      .anyhit_id = load_hit_ids ? nir_if_phi(b, out_ahit, z32) : z32,
      .isec_id = load_hit_ids ? nir_if_phi(b, out_isec, z32) : z32,
      .record_ptr = nir_if_phi(b, out_rec, z64),
   };
   return res;
}

static int
cmp_switch_case(const void *a, const void *b)
{
   const struct kk_rt_switch_case *ca = a;
   const struct kk_rt_switch_case *cb = b;
   if (ca->shader_id < cb->shader_id)
      return -1;
   if (ca->shader_id > cb->shader_id)
      return 1;
   return 0;
}

/* Balanced binary-search switch dispatch over sorted shader IDs. */
static void
emit_switch_dispatch_range(nir_builder *b, nir_def *sid,
                           const struct kk_rt_switch_case *cases,
                           uint32_t lo, uint32_t hi, nir_variable *missing)
{
   if (lo + 1u == hi) {
      nir_push_if(b, nir_ieq_imm(b, sid, cases[lo].shader_id));
      if (missing)
         nir_store_var(b, missing, nir_imm_false(b), 0x1);
      nir_build_call(b, cases[lo].fn, 0, NULL);
      nir_pop_if(b, NULL);
      return;
   }

   uint32_t mid = lo + (hi - lo) / 2u;
   nir_push_if(b, nir_ult_imm(b, sid, cases[mid].shader_id));
   emit_switch_dispatch_range(b, sid, cases, lo, mid, missing);
   nir_push_else(b, NULL);
   emit_switch_dispatch_range(b, sid, cases, mid, hi, missing);
   nir_pop_if(b, NULL);
}

/* missing, if there is one, becomes false when a case has the ID. */
static void
emit_switch_dispatch_or(nir_builder *b, nir_def *sid,
                        struct util_dynarray *arr, nir_variable *missing)
{
   uint32_t count =
      util_dynarray_num_elements(arr, struct kk_rt_switch_case);
   if (count == 0)
      return;

   struct kk_rt_switch_case *cases = util_dynarray_begin(arr);
   qsort(cases, count, sizeof(*cases), cmp_switch_case);
   emit_switch_dispatch_range(b, sid, cases, 0, count, missing);
}

static void
emit_switch_dispatch(nir_builder *b, nir_def *sid, struct util_dynarray *arr)
{
   emit_switch_dispatch_or(b, sid, arr, NULL);
}

/* Writes what a thread knows between two steps into memory, or reads it from
 * there, at the same places in every kernel. The launch's own values and what
 * lives only within one step are not among them. */
static void
move_saved_vars(nir_builder *b, const struct kk_rt_uber_vars *v, nir_def *at,
                bool save)
{
   nir_variable *const vars[] = {
      v->shader_record_ptr, v->accel_struct, v->sbt_offsets, /* 64 bits */
      v->shader_id, v->stack_ptr, v->recursion_depth, v->payload_abs_offset,
      v->flags, v->cull_mask, v->sbt_offset, v->sbt_stride, v->miss_index,
      v->tmin, v->ray_tmax, v->hit_tmax, v->hit_kind, v->comm_hit_kind,
      v->instance_id, v->instance_custom_index, v->geometry_index,
      v->primitive_index, v->origin, v->direction,
      /* Not every kernel has these, they are vectors of three */
      v->otw[0], v->otw[1], v->otw[2], v->otw[3], v->wto[0], v->wto[1],
      v->wto[2], v->wto[3], v->obj_origin, v->obj_direction, v->tri_verts[0],
      v->tri_verts[1], v->tri_verts[2]};
   uint32_t offset = KK_RT_SAVED_VARS;
   for (uint32_t i = 0; i < ARRAY_SIZE(vars); i++) {
      const unsigned comps =
         vars[i] ? glsl_get_vector_elements(vars[i]->type) : 3u;
      const unsigned bits = vars[i] ? glsl_get_bit_size(vars[i]->type) : 32u;
      if (vars[i]) {
         nir_def *addr = nir_iadd_imm(b, at, offset);
         if (save)
            nir_store_global(b, nir_load_var(b, vars[i]), addr,
                             .align_mul = bits / 8u,
                             .write_mask = nir_component_mask(comps));
         else
            nir_store_var(b, vars[i],
                          nir_load_global(b, comps, bits, addr,
                                          .align_mul = bits / 8u),
                          nir_component_mask(comps));
      }
      offset += comps * bits / 8u;
   }
   assert(offset <= KK_RT_SAVED_SIZE);
}

static void
init_uber_vars(struct kk_rt_uber_ctx *ctx)
{
   nir_shader *s = ctx->uber;
   struct kk_rt_uber_vars *v = &ctx->vars;
   const struct glsl_type *u32 = glsl_uint_type();
   const struct glsl_type *u64 = glsl_uint64_t_type();
   const struct glsl_type *f32 = glsl_float_type();
   const struct glsl_type *b1 = glsl_bool_type();
   const struct glsl_type *vec3 = glsl_vec_type(3);
   const struct glsl_type *uvec3 = glsl_vector_type(GLSL_TYPE_UINT, 3);

   v->worker_stack_base = nir_variable_create(s, nir_var_shader_temp, u64, "rt.worker_base");
   v->stack_stride = nir_variable_create(s, nir_var_shader_temp, u32, "rt.stack_stride");
   v->max_recursion_depth = nir_variable_create(s, nir_var_shader_temp, u32, "rt.max_rec");

   v->shader_id = nir_variable_create(s, nir_var_shader_temp, u32, "rt.shader_id");
   v->stack_ptr = nir_variable_create(s, nir_var_shader_temp, u32, "rt.stack_ptr");
   v->recursion_depth = nir_variable_create(s, nir_var_shader_temp, u32, "rt.rec_depth");
   v->shader_record_ptr = nir_variable_create(s, nir_var_shader_temp, u64, "rt.record_ptr");
   v->payload_abs_offset = nir_variable_create(s, nir_var_shader_temp, u32, "rt.payload_abs");
   v->call_frame_size = nir_variable_create(s, nir_var_shader_temp, u32, "rt.call_frame");
   v->call_resume_id = nir_variable_create(s, nir_var_shader_temp, u32, "rt.call_resume");
   v->call_payload = nir_variable_create(s, nir_var_shader_temp, u32, "rt.call_payload");

   v->launch_id = nir_variable_create(s, nir_var_shader_temp, uvec3, "rt.launch_id");
   v->launch_size = nir_variable_create(s, nir_var_shader_temp, uvec3, "rt.launch_size");

   v->accel_struct = nir_variable_create(s, nir_var_shader_temp, u64, "rt.accel_struct");
   v->sbt_offsets = nir_variable_create(s, nir_var_shader_temp, u64, "rt.sbt_offsets");
   v->flags = nir_variable_create(s, nir_var_shader_temp, u32, "rt.flags");
   v->cull_mask = nir_variable_create(s, nir_var_shader_temp, u32, "rt.cull_mask");
   v->sbt_offset = nir_variable_create(s, nir_var_shader_temp, u32, "rt.sbt_offset");
   v->sbt_stride = nir_variable_create(s, nir_var_shader_temp, u32, "rt.sbt_stride");
   v->miss_index = nir_variable_create(s, nir_var_shader_temp, u32, "rt.miss_index");
   v->origin = nir_variable_create(s, nir_var_shader_temp, vec3, "rt.origin");
   v->tmin = nir_variable_create(s, nir_var_shader_temp, f32, "rt.tmin");
   v->direction = nir_variable_create(s, nir_var_shader_temp, vec3, "rt.direction");
   v->ray_tmax = nir_variable_create(s, nir_var_shader_temp, f32, "rt.ray_tmax");
   v->hit_tmax = nir_variable_create(s, nir_var_shader_temp, f32, "rt.hit_tmax");

   v->hit_kind = nir_variable_create(s, nir_var_shader_temp, u32, "rt.hit_kind");
   v->comm_hit_kind = nir_variable_create(s, nir_var_shader_temp, u32, "rt.comm_hit_kind");
   v->instance_id = nir_variable_create(s, nir_var_shader_temp, u32, "rt.instance_id");
   v->instance_custom_index = nir_variable_create(s, nir_var_shader_temp, u32, "rt.custom_idx");
   v->geometry_index = nir_variable_create(s, nir_var_shader_temp, u32, "rt.geom_idx");
   v->primitive_index = nir_variable_create(s, nir_var_shader_temp, u32, "rt.prim_idx");

   if (ctx->uses_otw) {
      for (unsigned c = 0; c < 4; c++) {
         char name[24];
         snprintf(name, sizeof(name), "rt.otw_%u", c);
         v->otw[c] = nir_variable_create(s, nir_var_shader_temp, vec3, name);
      }
   }
   if (ctx->uses_wto) {
      for (unsigned c = 0; c < 4; c++) {
         char name[24];
         snprintf(name, sizeof(name), "rt.wto_%u", c);
         v->wto[c] = nir_variable_create(s, nir_var_shader_temp, vec3, name);
      }
   }
   if (ctx->uses_obj_ray) {
      v->obj_origin = nir_variable_create(s, nir_var_shader_temp, vec3, "rt.obj_origin");
      v->obj_direction = nir_variable_create(s, nir_var_shader_temp, vec3, "rt.obj_dir");
   }
   if (ctx->uses_pos_fetch) {
      for (unsigned c = 0; c < 3; c++) {
         char name[24];
         snprintf(name, sizeof(name), "rt.tri_v%u", c);
         v->tri_verts[c] = nir_variable_create(s, nir_var_shader_temp, vec3, name);
      }
   }

   v->ahit_accept = nir_variable_create(s, nir_var_shader_temp, b1, "rt.ahit_accept");
   v->ahit_terminate = nir_variable_create(s, nir_var_shader_temp, b1, "rt.ahit_term");
   v->isec_terminated = nir_variable_create(s, nir_var_shader_temp, b1, "rt.isec_term");
   v->isec_cand_opaque = nir_variable_create(s, nir_var_shader_temp, b1, "rt.isec_opaque");
   v->isec_anyhit_id = nir_variable_create(s, nir_var_shader_temp, u32, "rt.isec_ahit_id");

   v->rq = nir_variable_create(s, nir_var_shader_temp, glsl_uint64_t_type(), "rt.rq");
   v->rq->data.ray_query = true;
}

static void
scan_stage_usage(struct kk_rt_uber_ctx *ctx, nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_ray_object_to_world:
            ctx->uses_otw = true;
            break;
         case nir_intrinsic_load_ray_world_to_object:
            ctx->uses_wto = true;
            break;
         case nir_intrinsic_load_ray_object_origin:
         case nir_intrinsic_load_ray_object_direction:
            ctx->uses_obj_ray = true;
            break;
         case nir_intrinsic_load_ray_triangle_vertex_positions:
            ctx->uses_pos_fetch = true;
            break;
         case nir_intrinsic_trace_ray:
            if (intr->src[0].ssa->num_components == 1)
               ctx->uses_sbt_directory = true;
            break;
         default:
            break;
         }
      }
   }
}

/* Clone `src`'s entrypoint into `ctx->uber` as a helper nir_function,
 * merging any constant_data and shifting load_constant bases.
 * Returns NULL on overflow or allocation failure. */
static nir_function *
clone_stage_into_uber(struct kk_rt_uber_ctx *ctx, nir_shader *src,
                      const char *fn_name)
{
   nir_shader *uber = ctx->uber;
   unsigned const_base = 0;
   if (src->constant_data_size > 0) {
      const uint64_t base64 = align64((uint64_t)uber->constant_data_size, 16ull);
      const uint64_t total64 = base64 + (uint64_t)src->constant_data_size;
      if (total64 > UINT32_MAX || total64 > (uint64_t)SIZE_MAX)
         return NULL;
      const_base = (unsigned)base64;
      unsigned new_size = (unsigned)total64;
      uint8_t *new_data = ralloc_size(uber, new_size);
      if (!new_data)
         return NULL;
      if (uber->constant_data && uber->constant_data_size > 0)
         memcpy(new_data, uber->constant_data, uber->constant_data_size);
      if (const_base > uber->constant_data_size)
         memset(new_data + uber->constant_data_size, 0,
                const_base - uber->constant_data_size);
      memcpy(new_data + const_base, src->constant_data, src->constant_data_size);
      ralloc_free(uber->constant_data);
      uber->constant_data = new_data;
      uber->constant_data_size = new_size;
   }

   nir_function_impl *src_impl = nir_shader_get_entrypoint(src);
   nir_function_impl *copy = nir_function_impl_clone(uber, src_impl);

   struct hash_table *var_remap = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_block(block, copy) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type == nir_deref_type_var &&
                deref->var->data.mode != nir_var_function_temp) {
               struct hash_entry *ent =
                  _mesa_hash_table_search(var_remap, deref->var);
               if (!ent) {
                  nir_variable *nv = nir_variable_clone(deref->var, uber);
                  nir_shader_add_variable(uber, nv);
                  ent = _mesa_hash_table_insert(var_remap, deref->var, nv);
               }
               deref->var = ent->data;
            }
         } else if (const_base > 0 && instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant) {
               nir_intrinsic_set_base(intr,
                                      nir_intrinsic_base(intr) + const_base);
            }
         }
      }
   }
   _mesa_hash_table_destroy(var_remap, NULL);

   nir_function *fn = nir_function_create(uber, fn_name);
   nir_function_set_impl(fn, copy);
   return fn;
}

/* The frame of a hit or miss shader that a trace of this level called */
static uint32_t
inline_callee_sp(const struct kk_rt_uber_ctx *ctx, uint32_t level)
{
   return ctx->inline_leaf_sp -
          (ctx->inline_levels + 1 - level) * ctx->inline_callee_frame;
}

struct lower_fn_ctx {
   struct kk_rt_uber_ctx *uber_ctx;
   mesa_shader_stage stage;
   uint32_t stage_frame_size;
   const uint32_t *resume_ids;
   uint32_t num_resumes;
   bool is_resume;
   /* Of the stage's frame when it is inlined, and how many traces led to it */
   uint32_t inline_sp;
   uint32_t level;
};

/* What kk_nir_lower_rq_addresses made of a trace's structure */
static void
store_accel_struct(nir_builder *b, const struct kk_rt_uber_vars *v, nir_def *as)
{
   nir_store_var(b, v->accel_struct, nir_channel(b, as, 0), 0x1);
   nir_store_var(b, v->sbt_offsets,
                 as->num_components > 1 ? nir_channel(b, as, 1)
                                        : nir_imm_int64(b, 0),
                 0x1);
}

static nir_def *
stage_sp(nir_builder *b, const struct lower_fn_ctx *lctx)
{
   return lctx->uber_ctx->inline_calls
             ? nir_imm_int(b, lctx->inline_sp)
             : nir_load_var(b, lctx->uber_ctx->vars.stack_ptr);
}

/* A trace whose traversal, hit and miss shaders stand right here. They are
 * copies for this level of traces, with frames of their own above the
 * caller's. Of the caller nothing is to be saved but what the shaders share: a
 * hit shader has read what it asks of its ray before it traces another
 * (hoist_rt_intrinsics_to_top). A trace beyond the declared depth is left out.
 */
static void
emit_inline_trace_ray(nir_builder *b, nir_intrinsic_instr *intr,
                      struct lower_fn_ctx *lctx)
{
   struct kk_rt_uber_ctx *uctx = lctx->uber_ctx;
   struct kk_rt_uber_vars *v = &uctx->vars;
   const uint32_t level = lctx->level + 1;
   if (level > uctx->inline_levels)
      return;

   nir_def *record_ptr = nir_load_var(b, v->shader_record_ptr);
   nir_def *payload = nir_load_var(b, v->payload_abs_offset);

   nir_store_var(b, v->payload_abs_offset,
                 nir_iadd_imm(b, intr->src[10].ssa, lctx->inline_sp), 0x1);
   store_accel_struct(b, v, intr->src[0].ssa);
   nir_store_var(b, v->flags, intr->src[1].ssa, 0x1);
   nir_store_var(b, v->cull_mask, nir_iand_imm(b, intr->src[2].ssa, 0xFFu), 0x1);
   nir_store_var(b, v->sbt_offset, nir_iand_imm(b, intr->src[3].ssa, 0xFu), 0x1);
   nir_store_var(b, v->sbt_stride, nir_iand_imm(b, intr->src[4].ssa, 0xFu), 0x1);
   nir_store_var(b, v->miss_index, nir_iand_imm(b, intr->src[5].ssa, 0xFFFFu), 0x1);
   nir_store_var(b, v->origin, intr->src[6].ssa, 0x7);
   nir_store_var(b, v->tmin, intr->src[7].ssa, 0x1);
   nir_store_var(b, v->direction, intr->src[8].ssa, 0x7);
   nir_store_var(b, v->ray_tmax, intr->src[9].ssa, 0x1);
   nir_store_var(b, v->hit_tmax, intr->src[9].ssa, 0x1);

   nir_build_call(b, uctx->level[level].traversal_fn, 0, NULL);
   emit_switch_dispatch(b, nir_load_var(b, v->shader_id),
                        &uctx->level[level].cases);

   nir_store_var(b, v->payload_abs_offset, payload, 0x1);
   nir_store_var(b, v->shader_record_ptr, record_ptr, 0x1);
}

static void
emit_inline_execute_callable(nir_builder *b, nir_intrinsic_instr *intr,
                             struct lower_fn_ctx *lctx)
{
   struct kk_rt_uber_ctx *uctx = lctx->uber_ctx;
   struct kk_rt_uber_vars *v = &uctx->vars;
   nir_def *record_ptr = nir_load_var(b, v->shader_record_ptr);
   nir_def *payload = nir_load_var(b, v->payload_abs_offset);

   struct sbt_lookup_result sbt = emit_sbt_lookup(
      b, offsetof(struct kk_rt_dispatch_params, callable), intr->src[0].ssa,
      false);
   nir_store_var(b, v->payload_abs_offset,
                 nir_iadd_imm(b, intr->src[1].ssa, lctx->inline_sp), 0x1);
   nir_store_var(b, v->shader_record_ptr, sbt.record_ptr, 0x1);
   emit_switch_dispatch(b, sbt.general_or_chit_id, &uctx->callable_cases);

   nir_store_var(b, v->payload_abs_offset, payload, 0x1);
   nir_store_var(b, v->shader_record_ptr, record_ptr, 0x1);
}

/* Asks emit_transfer for a call; the shader has to end behind this. */
static void
emit_call(nir_builder *b, struct lower_fn_ctx *lctx, nir_intrinsic_instr *intr,
          nir_def *callee, nir_def *payload)
{
   struct kk_rt_uber_vars *v = &lctx->uber_ctx->vars;
   const uint32_t call_idx = nir_intrinsic_call_idx(intr);
   assert(call_idx < lctx->num_resumes);
   const uint32_t frame_size =
      align(MAX2(nir_intrinsic_stack_size(intr), KK_RT_FRAME_HEADER_SIZE), 16u);

   nir_store_var(b, v->call_frame_size, nir_imm_int(b, frame_size), 0x1);
   nir_store_var(b, v->call_resume_id,
                 nir_imm_int(b, lctx->resume_ids[call_idx]), 0x1);
   nir_store_var(b, v->call_payload, payload, 0x1);
   nir_store_var(b, v->shader_id, callee, 0x1);
}

static void
emit_lower_rt_trace_ray(nir_builder *b, nir_intrinsic_instr *intr,
                        struct lower_fn_ctx *lctx)
{
   struct kk_rt_uber_vars *v = &lctx->uber_ctx->vars;

   store_accel_struct(b, v, intr->src[0].ssa);
   nir_store_var(b, v->flags, intr->src[1].ssa, 0x1);
   nir_store_var(b, v->cull_mask, nir_iand_imm(b, intr->src[2].ssa, 0xFFu), 0x1);
   nir_store_var(b, v->sbt_offset, nir_iand_imm(b, intr->src[3].ssa, 0xFu), 0x1);
   nir_store_var(b, v->sbt_stride, nir_iand_imm(b, intr->src[4].ssa, 0xFu), 0x1);
   nir_store_var(b, v->miss_index, nir_iand_imm(b, intr->src[5].ssa, 0xFFFFu), 0x1);
   nir_store_var(b, v->origin, intr->src[6].ssa, 0x7);
   nir_store_var(b, v->tmin, intr->src[7].ssa, 0x1);
   nir_store_var(b, v->direction, intr->src[8].ssa, 0x7);
   nir_store_var(b, v->ray_tmax, intr->src[9].ssa, 0x1);
   nir_store_var(b, v->hit_tmax, intr->src[9].ssa, 0x1);

   emit_call(b, lctx, intr, nir_imm_int(b, KK_RT_SHADER_ID_TRAVERSAL),
             intr->src[10].ssa);
}

static void
emit_lower_rt_execute_callable(nir_builder *b, nir_intrinsic_instr *intr,
                               struct lower_fn_ctx *lctx)
{
   struct kk_rt_uber_vars *v = &lctx->uber_ctx->vars;
   struct sbt_lookup_result sbt = emit_sbt_lookup(
      b, offsetof(struct kk_rt_dispatch_params, callable), intr->src[0].ssa,
      false);

   nir_store_var(b, v->shader_record_ptr, sbt.record_ptr, 0x1);
   emit_call(b, lctx, intr, sbt.general_or_chit_id, intr->src[1].ssa);
}

static nir_def *
emit_lower_report_intersection(nir_builder *b, nir_intrinsic_instr *intr,
                               struct lower_fn_ctx *lctx)
{
   struct kk_rt_uber_ctx *uctx = lctx->uber_ctx;
   struct kk_rt_uber_vars *v = &uctx->vars;

   nir_def *hit_t = intr->src[0].ssa;
   nir_def *hit_kind = nir_iand_imm(b, intr->src[1].ssa, 0xFFu);

   nir_variable *reported =
      nir_local_variable_create(b->impl, glsl_bool_type(), "rt.reported");
   nir_store_var(b, reported, nir_imm_false(b), 0x1);

   nir_def *cur_tmax = nir_load_var(b, v->hit_tmax);
   nir_def *ray_tmin = nir_load_var(b, v->tmin);
   nir_def *in_range =
      nir_iand(b, nir_fge(b, hit_t, ray_tmin), nir_fge(b, cur_tmax, hit_t));
   nir_def *active = nir_iand(b, in_range, nir_inot(b, nir_load_var(b, v->isec_terminated)));

   nir_push_if(b, active);
   {
      nir_def *term_on_first =
         nir_test_mask(b, nir_load_var(b, v->flags),
                       SpvRayFlagsTerminateOnFirstHitKHRMask);
      nir_store_var(b, v->ahit_accept, nir_imm_true(b), 0x1);
      nir_store_var(b, v->ahit_terminate, term_on_first, 0x1);

      if (uctx->uses_anyhit) {
         nir_def *ahit_id = nir_load_var(b, v->isec_anyhit_id);
         nir_def *run_ahit =
            nir_iand(b, nir_inot(b, nir_load_var(b, v->isec_cand_opaque)),
                     nir_ine_imm(b, ahit_id, 0));
         nir_push_if(b, run_ahit);
         {
            nir_store_var(b, v->hit_tmax, hit_t, 0x1);
            nir_store_var(b, v->hit_kind, hit_kind, 0x1);

            if (uctx->inline_calls) {
               emit_switch_dispatch(b, ahit_id, &uctx->anyhit_cases);
            } else {
               nir_def *saved_sp = nir_load_var(b, v->stack_ptr);
               nir_def *ahit_sp = nir_iadd_imm(b, saved_sp, lctx->stage_frame_size);
               nir_def *stride = nir_load_var(b, v->stack_stride);
               nir_def *stack_ok = nir_iand(
                  b, nir_ult(b, saved_sp, ahit_sp),
                  nir_iand(b, nir_uge_imm(b, stride, KK_RT_FRAME_HEADER_SIZE),
                           nir_uge(b,
                                   nir_iadd_imm(b, stride,
                                                -(int)KK_RT_FRAME_HEADER_SIZE),
                                   ahit_sp)));
               nir_push_if(b, stack_ok);
               {
                  nir_def *payload_rel =
                     nir_isub(b, nir_load_var(b, v->payload_abs_offset), ahit_sp);
                  nir_store_global(
                     b, payload_rel,
                     frame_addr(b, v, ahit_sp, KK_RT_FRAME_PAYLOAD_OFF),
                     .align_mul = 4, .write_mask = 1);
                  nir_store_var(b, v->stack_ptr, ahit_sp, 0x1);
                  emit_switch_dispatch(b, ahit_id, &uctx->anyhit_cases);
                  nir_store_var(b, v->stack_ptr, saved_sp, 0x1);
               }
               nir_pop_if(b, NULL);
            }
         }
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_load_var(b, v->ahit_accept));
      {
         nir_deref_instr *rq_deref = nir_build_deref_var(b, v->rq);
         nir_rq_generate_intersection(b, &rq_deref->def, hit_t);

         copy_stack_32_bytes(b, v, nir_imm_int(b, KK_RT_WORKER_COMM_ATTRIB_OFF),
                             nir_imm_int(b, KK_RT_WORKER_CAND_ATTRIB_OFF));
         nir_store_var(b, v->comm_hit_kind, hit_kind, 0x1);
         nir_store_var(b, v->hit_tmax, hit_t, 0x1);
         nir_store_var(b, reported, nir_imm_true(b), 0x1);

         nir_push_if(b, nir_load_var(b, v->ahit_terminate));
         {
            nir_deref_instr *rq_term = nir_build_deref_var(b, v->rq);
            nir_rq_terminate(b, &rq_term->def);
            nir_store_var(b, v->isec_terminated, nir_imm_true(b), 0x1);
            nir_jump(b, nir_jump_return);
         }
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      {
         nir_store_var(b, v->hit_tmax, cur_tmax, 0x1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, reported);
}

/* Lower all RT intrinsics, scratch accesses, shared (candidate hit attrib)
 * accesses, and halt jumps inside a single cloned helper function. */
static void
lower_stage_helper_fn(nir_function_impl *impl, struct lower_fn_ctx *lctx)
{
   struct kk_rt_uber_ctx *uctx = lctx->uber_ctx;
   struct kk_rt_uber_vars *v = &uctx->vars;
   nir_builder b = nir_builder_create(impl);

   const bool is_recursive_stage =
      lctx->stage == MESA_SHADER_RAYGEN ||
      lctx->stage == MESA_SHADER_CLOSEST_HIT ||
      lctx->stage == MESA_SHADER_MISS ||
      lctx->stage == MESA_SHADER_CALLABLE;

   /* Pass 1: lower non-CF intrinsics and halt jumps without splitting blocks,
    * and collect CF-modifying intrinsics to lower safely in Pass 2. */
   struct util_dynarray cf_instrs = UTIL_DYNARRAY_INIT;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            nir_jump_instr *jump = nir_instr_as_jump(instr);
            if (jump->type == nir_jump_halt)
               jump->type = nir_jump_return;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(instr);
         nir_def *def = NULL;
         bool remove = true;

         switch (intr->intrinsic) {
         case nir_intrinsic_trace_ray:
         case nir_intrinsic_execute_callable:
         case nir_intrinsic_rt_trace_ray:
         case nir_intrinsic_rt_execute_callable:
         case nir_intrinsic_report_ray_intersection:
         case nir_intrinsic_ignore_ray_intersection:
         case nir_intrinsic_terminate_ray:
            util_dynarray_append(&cf_instrs, intr);
            remove = false;
            break;
         case nir_intrinsic_rt_resume:
            /* RT_RETURN already restored stack_ptr to the caller's frame. */
            break;
         case nir_intrinsic_load_ray_launch_id:
            def = nir_load_var(&b, v->launch_id);
            break;
         case nir_intrinsic_load_ray_launch_size:
            def = nir_load_var(&b, v->launch_size);
            break;
         case nir_intrinsic_load_shader_record_ptr:
            def = nir_load_var(&b, v->shader_record_ptr);
            break;
         case nir_intrinsic_load_ray_flags:
            def = nir_load_var(&b, v->flags);
            break;
         case nir_intrinsic_load_cull_mask:
            def = nir_load_var(&b, v->cull_mask);
            break;
         case nir_intrinsic_load_ray_world_origin:
            def = nir_load_var(&b, v->origin);
            break;
         case nir_intrinsic_load_ray_world_direction:
            def = nir_load_var(&b, v->direction);
            break;
         case nir_intrinsic_load_ray_t_min:
            def = nir_load_var(&b, v->tmin);
            break;
         case nir_intrinsic_load_ray_t_max:
            def = nir_load_var(&b, v->hit_tmax);
            break;
         case nir_intrinsic_load_ray_hit_kind:
            def = nir_load_var(&b, v->hit_kind);
            break;
         case nir_intrinsic_load_instance_id:
            def = nir_load_var(&b, v->instance_id);
            break;
         case nir_intrinsic_load_ray_instance_custom_index:
            def = nir_load_var(&b, v->instance_custom_index);
            break;
         case nir_intrinsic_load_ray_geometry_index:
            def = nir_load_var(&b, v->geometry_index);
            break;
         case nir_intrinsic_load_primitive_id:
            def = nir_load_var(&b, v->primitive_index);
            break;
         case nir_intrinsic_load_ray_object_to_world: {
            unsigned col = nir_intrinsic_column(intr);
            assert(col < 4 && v->otw[col] != NULL);
            def = nir_load_var(&b, v->otw[col]);
            break;
         }
         case nir_intrinsic_load_ray_world_to_object: {
            unsigned col = nir_intrinsic_column(intr);
            assert(col < 4 && v->wto[col] != NULL);
            def = nir_load_var(&b, v->wto[col]);
            break;
         }
         case nir_intrinsic_load_ray_object_origin:
            assert(v->obj_origin != NULL);
            def = nir_load_var(&b, v->obj_origin);
            break;
         case nir_intrinsic_load_ray_object_direction:
            assert(v->obj_direction != NULL);
            def = nir_load_var(&b, v->obj_direction);
            break;
         case nir_intrinsic_load_ray_triangle_vertex_positions: {
            unsigned col = nir_intrinsic_column(intr);
            assert(col < 3 && v->tri_verts[col] != NULL);
            def = nir_load_var(&b, v->tri_verts[col]);
            break;
         }
         case nir_intrinsic_load_scratch: {
            /* No memory for the payload's place in an inlined shader */
            if (uctx->inline_calls && nir_src_is_const(intr->src[0]) &&
                nir_src_as_uint(intr->src[0]) == KK_RT_FRAME_PAYLOAD_OFF) {
               assert(intr->def.num_components == 1 && intr->def.bit_size == 32);
               def = nir_iadd_imm(&b, nir_load_var(&b, v->payload_abs_offset),
                                  -(int64_t)lctx->inline_sp);
               break;
            }
            unsigned align_mul = MIN2(MAX2(nir_intrinsic_align_mul(intr), 1u), 16u);
            def = load_stack(&b, v, intr->def.num_components, intr->def.bit_size,
                             nir_iadd(&b, stage_sp(&b, lctx), intr->src[0].ssa),
                             align_mul,
                             nir_intrinsic_align_offset(intr) % align_mul,
                             nir_intrinsic_access(intr));
            break;
         }
         case nir_intrinsic_store_scratch: {
            unsigned align_mul = MIN2(MAX2(nir_intrinsic_align_mul(intr), 1u), 16u);
            store_stack(&b, v, intr->src[0].ssa,
                        nir_iadd(&b, stage_sp(&b, lctx), intr->src[1].ssa),
                        align_mul, nir_intrinsic_align_offset(intr) % align_mul,
                        nir_intrinsic_write_mask(intr), 0);
            break;
         }
         case nir_intrinsic_load_shared: {
            /* Candidate hitAttributeEXT in AnyHit / Intersection. */
            unsigned align_mul = MIN2(MAX2(nir_intrinsic_align_mul(intr), 1u), 16u);
            def = load_stack(
               &b, v, intr->def.num_components, intr->def.bit_size,
               nir_iadd_imm(&b, intr->src[0].ssa,
                            nir_intrinsic_base(intr) + KK_RT_WORKER_CAND_ATTRIB_OFF),
               align_mul, nir_intrinsic_align_offset(intr) % align_mul,
               nir_intrinsic_access(intr));
            break;
         }
         case nir_intrinsic_store_shared: {
            /* Candidate hitAttributeEXT in Intersection. */
            unsigned align_mul = MIN2(MAX2(nir_intrinsic_align_mul(intr), 1u), 16u);
            store_stack(
               &b, v, intr->src[0].ssa,
               nir_iadd_imm(&b, intr->src[1].ssa,
                            nir_intrinsic_base(intr) + KK_RT_WORKER_CAND_ATTRIB_OFF),
               align_mul, nir_intrinsic_align_offset(intr) % align_mul,
               nir_intrinsic_write_mask(intr), nir_intrinsic_access(intr));
            break;
         }
         default:
            remove = false;
            break;
         }

         if (remove) {
            if (def)
               nir_def_rewrite_uses(&intr->def, def);
            nir_instr_remove(instr);
         }
      }
   }

   /* Pass 2: lower collected CF-modifying intrinsics (safe to split blocks). */
   util_dynarray_foreach(&cf_instrs, nir_intrinsic_instr *, intr_p) {
      nir_intrinsic_instr *intr = *intr_p;
      b.cursor = nir_before_instr(&intr->instr);
      nir_def *def = NULL;

      switch (intr->intrinsic) {
      case nir_intrinsic_trace_ray:
         emit_inline_trace_ray(&b, intr, lctx);
         break;
      case nir_intrinsic_execute_callable:
         emit_inline_execute_callable(&b, intr, lctx);
         break;
      case nir_intrinsic_rt_trace_ray: {
         emit_lower_rt_trace_ray(&b, intr, lctx);
         /* Exit the helper immediately so we never fall through to the
          * stage epilogue emit_rt_return() (nir_opt_dead_cf removes a
          * trailing nir_jump_halt in the last block of an entrypoint). */
         nir_instr *next = nir_instr_next(&intr->instr);
         if (!next || next->type != nir_instr_type_jump) {
            nir_push_if(&b, nir_imm_true(&b));
            nir_jump(&b, nir_jump_return);
            nir_pop_if(&b, NULL);
         }
         break;
      }
      case nir_intrinsic_rt_execute_callable: {
         emit_lower_rt_execute_callable(&b, intr, lctx);
         nir_instr *next = nir_instr_next(&intr->instr);
         if (!next || next->type != nir_instr_type_jump) {
            nir_push_if(&b, nir_imm_true(&b));
            nir_jump(&b, nir_jump_return);
            nir_pop_if(&b, NULL);
         }
         break;
      }
      case nir_intrinsic_report_ray_intersection:
         def = emit_lower_report_intersection(&b, intr, lctx);
         break;
      case nir_intrinsic_ignore_ray_intersection: {
         nir_store_var(&b, v->ahit_accept, nir_imm_false(&b), 0x1);
         nir_instr *next = nir_instr_next(&intr->instr);
         if (!next || next->type != nir_instr_type_jump) {
            nir_push_if(&b, nir_imm_true(&b));
            nir_jump(&b, nir_jump_return);
            nir_pop_if(&b, NULL);
         }
         break;
      }
      case nir_intrinsic_terminate_ray: {
         nir_store_var(&b, v->ahit_accept, nir_imm_true(&b), 0x1);
         nir_store_var(&b, v->ahit_terminate, nir_imm_true(&b), 0x1);
         nir_instr *next = nir_instr_next(&intr->instr);
         if (!next || next->type != nir_instr_type_jump) {
            nir_push_if(&b, nir_imm_true(&b));
            nir_jump(&b, nir_jump_return);
            nir_pop_if(&b, NULL);
         }
         break;
      }
      default:
         UNREACHABLE("unexpected CF intrinsic");
      }

      if (def)
         nir_def_rewrite_uses(&intr->def, def);
      nir_instr_remove(&intr->instr);
   }
   util_dynarray_fini(&cf_instrs);

   /* Normal completion of a recursive stage returns to its caller. Every
    * rt_trace_ray / rt_execute_callable path already returned above. */
   if (is_recursive_stage) {
      nir_block *last = nir_impl_last_block(impl);
      if (!nir_block_ends_in_jump(last)) {
         b.cursor = nir_after_block(last);
         emit_rt_return(&b, v);
      }
   }

   /* Guard stage entry against stack overflow before any scratch access. */
   if (!uctx->inline_calls && !lctx->is_resume &&
       lctx->stage_frame_size > KK_RT_FRAME_HEADER_SIZE) {
      nir_cf_list body;
      nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
      b.cursor = nir_before_impl(impl);
      nir_def *sp = nir_load_var(&b, v->stack_ptr);
      nir_def *end_sp = nir_iadd_imm(&b, sp, lctx->stage_frame_size);
      nir_def *fits = nir_iand(
         &b, nir_ult(&b, sp, end_sp),
         nir_uge(&b, nir_load_var(&b, v->stack_stride), end_sp));
      nir_push_if(&b, fits);
      b.cursor = nir_cf_reinsert(&body, b.cursor);
      if (is_recursive_stage) {
         nir_push_else(&b, NULL);
         emit_rt_return(&b, v);
      }
      nir_pop_if(&b, NULL);
   }

   nir_progress(true, impl, nir_metadata_none);
}

static void
populate_hit_state_from_rq(nir_builder *b, struct kk_rt_uber_ctx *ctx,
                           bool committed, nir_def *geom_idx)
{
   struct kk_rt_uber_vars *v = &ctx->vars;
   nir_deref_instr *rq = nir_build_deref_var(b, v->rq);

   nir_store_var(b, v->instance_id,
                 nir_rq_load(b, 1, 32, &rq->def, .committed = committed,
                             .ray_query_value = nir_ray_query_value_intersection_instance_id),
                 0x1);
   nir_store_var(b, v->instance_custom_index,
                 nir_rq_load(b, 1, 32, &rq->def, .committed = committed,
                             .ray_query_value = nir_ray_query_value_intersection_instance_custom_index),
                 0x1);
   nir_store_var(b, v->geometry_index, geom_idx, 0x1);
   nir_store_var(b, v->primitive_index,
                 nir_rq_load(b, 1, 32, &rq->def, .committed = committed,
                             .ray_query_value = nir_ray_query_value_intersection_primitive_index),
                 0x1);

   if (ctx->uses_otw) {
      for (unsigned c = 0; c < 4; c++) {
         nir_store_var(b, v->otw[c],
                       nir_rq_load(b, 3, 32, &rq->def, .committed = committed,
                                   .column = c,
                                   .ray_query_value = nir_ray_query_value_intersection_object_to_world),
                       0x7);
      }
   }
   if (ctx->uses_wto) {
      for (unsigned c = 0; c < 4; c++) {
         nir_store_var(b, v->wto[c],
                       nir_rq_load(b, 3, 32, &rq->def, .committed = committed,
                                   .column = c,
                                   .ray_query_value = nir_ray_query_value_intersection_world_to_object),
                       0x7);
      }
   }
   if (ctx->uses_obj_ray) {
      nir_store_var(b, v->obj_origin,
                    nir_rq_load(b, 3, 32, &rq->def, .committed = committed,
                                .ray_query_value = nir_ray_query_value_intersection_object_ray_origin),
                    0x7);
      nir_store_var(b, v->obj_direction,
                    nir_rq_load(b, 3, 32, &rq->def, .committed = committed,
                                .ray_query_value = nir_ray_query_value_intersection_object_ray_direction),
                    0x7);
   }
}

static nir_def *
compute_hit_sbt_index(nir_builder *b, struct kk_rt_uber_ctx *ctx,
                      nir_def *geom_idx, bool committed)
{
   struct kk_rt_uber_vars *v = &ctx->vars;
   nir_deref_instr *rq = nir_build_deref_var(b, v->rq);
   nir_def *offsets = nir_load_var(b, v->sbt_offsets);

   nir_push_if(b, nir_ine_imm(b, offsets, 0));
   nir_def *instance = nir_rq_load(
      b, 1, 32, &rq->def, .committed = committed,
      .ray_query_value = nir_ray_query_value_intersection_instance_id);
   nir_def *own = nir_iand_imm(
      b,
      nir_load_global(
         b, 1, 32,
         nir_iadd(b, offsets, nir_u2u64(b, nir_ishl_imm(b, instance, 2))),
         .align_mul = 4),
      0xffffff);
   nir_push_else(b, NULL);
   nir_def *found =
      ctx->uses_sbt_directory
         ? nir_rq_load(b, 1, 32, &rq->def, .committed = committed,
                       .ray_query_value =
                          nir_ray_query_value_intersection_instance_sbt_index)
         : nir_imm_int(b, 0);
   nir_pop_if(b, NULL);
   nir_def *inst_sbt = nir_if_phi(b, own, found);

   return nir_iadd(b,
                   nir_iadd(b, nir_load_var(b, v->sbt_offset),
                            nir_imul(b, nir_load_var(b, v->sbt_stride), geom_idx)),
                   inst_sbt);
}

/* The transform of a hit's instance in one word, to tell whether two hits lie
 * in triangles that were placed alike. */
static nir_def *
transform_hash(nir_builder *b, nir_def *rq, bool committed)
{
   nir_def *hash = nir_imm_int(b, 0x811c9dc5);
   for (unsigned c = 0; c < 4; c++) {
      nir_def *column = nir_rq_load(
         b, 3, 32, rq, .committed = committed, .column = c,
         .ray_query_value = nir_ray_query_value_intersection_object_to_world);
      for (unsigned r = 0; r < 3; r++) {
         hash = nir_imul_imm(b, nir_ixor(b, hash, nir_channel(b, column, r)),
                             0x01000193);
         hash = nir_ixor(b, hash, nir_ushr_imm(b, hash, 15));
      }
   }
   return hash;
}

/* Build the single hardware ray_query traversal helper function (shader_id = 1). */
static nir_function *
build_traversal_function(struct kk_rt_uber_ctx *ctx, uint32_t level)
{
   nir_function *fn = nir_function_create(ctx->uber, "rt_traversal");
   nir_function_impl *impl = nir_function_impl_create(fn);
   nir_builder b_ = nir_builder_at(nir_before_impl(impl));
   nir_builder *b = &b_;
   struct kk_rt_uber_vars *v = &ctx->vars;

   nir_variable *comm_type_var =
      nir_local_variable_create(impl, glsl_uint_type(), "rt.comm_type");
   nir_store_var(b, comm_type_var, nir_imm_int(b, 0), 0x1);
   nir_store_var(b, v->comm_hit_kind, nir_imm_int(b, 0), 0x1);
   nir_store_var(b, v->ahit_accept, nir_imm_false(b), 0x1);
   nir_store_var(b, v->ahit_terminate, nir_imm_false(b), 0x1);
   nir_store_var(b, v->isec_terminated, nir_imm_false(b), 0x1);

   /* The last hit on an edge that an any-hit shader ignored: its distance, its
    * place in the hit table plus one, or 0, the side of its triangle and its
    * instance's transform (transform_hash). */
   nir_variable *ignored_t = NULL, *ignored_sbt = NULL, *ignored_front = NULL;
   nir_variable *ignored_xform = NULL;
   if (ctx->uses_anyhit) {
      ignored_t = nir_local_variable_create(impl, glsl_float_type(), "rt.ign_t");
      ignored_sbt = nir_local_variable_create(impl, glsl_uint_type(), "rt.ign_sbt");
      ignored_front =
         nir_local_variable_create(impl, glsl_bool_type(), "rt.ign_front");
      ignored_xform =
         nir_local_variable_create(impl, glsl_uint_type(), "rt.ign_xform");
      nir_store_var(b, ignored_xform, nir_imm_int(b, 0), 0x1);
      nir_store_var(b, ignored_t, nir_imm_float(b, 0.0f), 0x1);
      nir_store_var(b, ignored_sbt, nir_imm_int(b, 0), 0x1);
      nir_store_var(b, ignored_front, nir_imm_false(b), 0x1);
   }

   nir_def *as_handle = nir_load_var(b, v->accel_struct);
   nir_push_if(b, nir_ine_imm(b, as_handle, 0));
   {
      nir_def *rq_flags = nir_load_var(b, v->flags);
      if (ctx->create_flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR)
         rq_flags = nir_ior_imm(b, rq_flags, SpvRayFlagsSkipTrianglesKHRMask);
      if (ctx->create_flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR)
         rq_flags = nir_ior_imm(b, rq_flags, SpvRayFlagsSkipAABBsKHRMask);

      nir_deref_instr *rq_init = nir_build_deref_var(b, v->rq);
      nir_rq_initialize(b, &rq_init->def, as_handle, rq_flags,
                        nir_load_var(b, v->cull_mask),
                        nir_load_var(b, v->origin),
                        nir_load_var(b, v->tmin),
                        nir_load_var(b, v->direction),
                        nir_load_var(b, v->ray_tmax));

      nir_def *term_on_first =
         nir_test_mask(b, rq_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);

      nir_loop *loop = nir_push_loop(b);
      {
         nir_deref_instr *rq_p = nir_build_deref_var(b, v->rq);
         nir_def *proceed = nir_rq_proceed(b, 1, &rq_p->def);
         nir_break_if(b, nir_inot(b, proceed));

         nir_deref_instr *rq_c = nir_build_deref_var(b, v->rq);
         nir_def *cand_type = nir_rq_load(
            b, 1, 32, &rq_c->def, .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_type);

         nir_push_if(b, nir_ieq_imm(b, cand_type, 0)); /* TRIANGLE */
         {
            if (ctx->uses_anyhit &&
                !(ctx->create_flags &
                  VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR)) {
               nir_def *geom_idx = nir_rq_load(
                  b, 1, 32, &rq_c->def, .committed = false,
                  .ray_query_value = nir_ray_query_value_intersection_geometry_index);
               nir_def *sbt_idx = compute_hit_sbt_index(b, ctx, geom_idx, false);
               struct sbt_lookup_result sbt = emit_sbt_lookup(
                  b, offsetof(struct kk_rt_dispatch_params, hit), sbt_idx, true);

               nir_def *force_opaque =
                  nir_test_mask(b, rq_flags, SpvRayFlagsOpaqueKHRMask);
               nir_def *run_ahit =
                  nir_iand(b, nir_ine_imm(b, sbt.anyhit_id, 0),
                           nir_inot(b, force_opaque));

               nir_push_if(b, run_ahit);
               {
                  nir_def *cand_t = nir_rq_load(
                     b, 1, 32, &rq_c->def, .committed = false,
                     .ray_query_value = nir_ray_query_value_intersection_t);
                  nir_def *front = nir_rq_load(
                     b, 1, 1, &rq_c->def, .committed = false,
                     .ray_query_value = nir_ray_query_value_intersection_front_face);
                  nir_def *bary = nir_rq_load(
                     b, 2, 32, &rq_c->def, .committed = false,
                     .ray_query_value = nir_ray_query_value_intersection_barycentrics);

                  /* Deduplicate hardware ray-triangle intersection rounding
                   * differences (1-4 ULPs) on shared edges/vertices of
                   * watertight meshes: if an adjacent triangle with the same
                   * hit SBT record and facing on a shared edge was already
                   * committed at comm_t >= cand_t within 4 ULPs, skip
                   * re-invoking AnyHit on the edge duplicate. Interior hits,
                   * different hit groups/facing, opaque triangles, and AABBs
                   * are unaffected. The same goes for a neighbour of a hit
                   * the AnyHit shader has just ignored on such an edge.
                   *
                   * Only triangles with identical transforms can share an
                   * edge. Vulkan asks for this within one instance, its
                   * conformance test closedFan2 between instances too. */
                  nir_def *cur_comm_type = nir_rq_load(
                     b, 1, 32, &rq_c->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_type);
                  nir_def *edge_eps = nir_imm_float(b, 1e-5f);
                  nir_def *edge_hi = nir_imm_float(b, 1.0f - 1e-5f);
                  nir_def *cand_u = nir_channel(b, bary, 0);
                  nir_def *cand_v = nir_channel(b, bary, 1);
                  nir_def *cand_on_edge = nir_ior(
                     b,
                     nir_ior(b, nir_fge(b, edge_eps, cand_u),
                             nir_fge(b, edge_eps, cand_v)),
                     nir_fge(b, nir_fadd(b, cand_u, cand_v), edge_hi));
                  nir_def *check_dup = nir_iand(
                     b, nir_ieq_imm(b, cur_comm_type, 1),
                     nir_iand(b, nir_fge_imm(b, cand_t, 0.0f), cand_on_edge));

                  nir_def *no_dup = nir_imm_false(b);
                  nir_def *dup_hit = no_dup;
                  nir_push_if(b, check_dup);
                  {
                     nir_def *comm_t = nir_rq_load(
                        b, 1, 32, &rq_c->def, .committed = true,
                        .ray_query_value = nir_ray_query_value_intersection_t);
                     nir_def *comm_front = nir_rq_load(
                        b, 1, 1, &rq_c->def, .committed = true,
                        .ray_query_value = nir_ray_query_value_intersection_front_face);
                     nir_def *comm_geom_idx = nir_rq_load(
                        b, 1, 32, &rq_c->def, .committed = true,
                        .ray_query_value = nir_ray_query_value_intersection_geometry_index);
                     nir_def *comm_sbt_idx =
                        compute_hit_sbt_index(b, ctx, comm_geom_idx, true);
                     nir_def *comm_bary = nir_rq_load(
                        b, 2, 32, &rq_c->def, .committed = true,
                        .ray_query_value = nir_ray_query_value_intersection_barycentrics);
                     nir_def *comm_u = nir_channel(b, comm_bary, 0);
                     nir_def *comm_v = nir_channel(b, comm_bary, 1);
                     nir_def *comm_on_edge = nir_ior(
                        b,
                        nir_ior(b, nir_fge(b, edge_eps, comm_u),
                                nir_fge(b, edge_eps, comm_v)),
                        nir_fge(b, nir_fadd(b, comm_u, comm_v), edge_hi));
                     nir_def *u_comm = nir_iand_imm(b, comm_t, 0x7fffffffu);
                     nir_def *u_cand = nir_iand_imm(b, cand_t, 0x7fffffffu);
                     nir_def *ulps_ok =
                        nir_ule_imm(b, nir_isub(b, u_comm, u_cand), 4u);
                     nir_def *same_group_and_face =
                        nir_iand(b, nir_ieq(b, comm_sbt_idx, sbt_idx),
                                 nir_ieq(b, comm_front, front));
                     nir_def *same_transform =
                        nir_ieq(b, transform_hash(b, &rq_c->def, true),
                                transform_hash(b, &rq_c->def, false));
                     dup_hit = nir_iand(
                        b, nir_iand(b, nir_fge(b, comm_t, cand_t), same_group_and_face),
                        nir_iand(b, nir_iand(b, ulps_ok, comm_on_edge),
                                 same_transform));
                  }
                  nir_push_else(b, NULL);
                  nir_pop_if(b, NULL);
                  nir_def *skip_edge_dup = nir_if_phi(b, dup_hit, no_dup);

                  nir_def *ignored_ulps = nir_iabs(
                     b, nir_isub(b, nir_load_var(b, ignored_t), cand_t));
                  nir_def *ignored_dup = nir_iand(
                     b,
                     nir_iand(b, cand_on_edge,
                              nir_ieq(b, nir_load_var(b, ignored_sbt),
                                      nir_iadd_imm(b, sbt_idx, 1))),
                     nir_iand(b, nir_ule_imm(b, ignored_ulps, 4u),
                              nir_ieq(b, nir_load_var(b, ignored_front), front)));
                  nir_push_if(b, ignored_dup);
                  nir_def *ignored_shares =
                     nir_ieq(b, nir_load_var(b, ignored_xform),
                             transform_hash(b, &rq_c->def, false));
                  nir_push_else(b, NULL);
                  nir_pop_if(b, NULL);
                  skip_edge_dup = nir_ior(
                     b, skip_edge_dup,
                     nir_if_phi(b, ignored_shares, no_dup));

                  nir_push_if(b, nir_inot(b, skip_edge_dup));
                  {
                     store_stack(b, v, bary,
                                 nir_imm_int(b, KK_RT_WORKER_CAND_ATTRIB_OFF), 8,
                                 0, 0x3, 0);

                     nir_store_var(b, v->hit_tmax, cand_t, 0x1);
                     nir_store_var(b, v->hit_kind,
                                   nir_bcsel(b, front, nir_imm_int(b, 0xFEu),
                                             nir_imm_int(b, 0xFFu)),
                                   0x1);
                     nir_store_var(b, v->shader_record_ptr, sbt.record_ptr, 0x1);
                     populate_hit_state_from_rq(b, ctx, false, geom_idx);

                     if (ctx->uses_pos_fetch) {
                        for (unsigned c = 0; c < 3; c++) {
                           nir_store_var(
                              b, v->tri_verts[c],
                              nir_rq_load(b, 3, 32, &rq_c->def, .committed = false,
                                          .column = c,
                                          .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions),
                              0x7);
                        }
                     }

                     nir_store_var(b, v->ahit_accept, nir_imm_true(b), 0x1);
                     nir_store_var(b, v->ahit_terminate, term_on_first, 0x1);
                     emit_switch_dispatch(b, sbt.anyhit_id, &ctx->anyhit_cases);

                     nir_push_if(b, nir_load_var(b, v->ahit_accept));
                     {
                        nir_rq_confirm_intersection(b, &rq_c->def);
                        nir_push_if(b, nir_load_var(b, v->ahit_terminate));
                        nir_rq_terminate(b, &rq_c->def);
                        nir_pop_if(b, NULL);
                     }
                     nir_push_else(b, NULL);
                     {
                        nir_push_if(b, cand_on_edge);
                        nir_store_var(b, ignored_t, cand_t, 0x1);
                        nir_store_var(b, ignored_sbt,
                                      nir_iadd_imm(b, sbt_idx, 1), 0x1);
                        nir_store_var(b, ignored_front, front, 0x1);
                        nir_store_var(b, ignored_xform,
                                      transform_hash(b, &rq_c->def, false), 0x1);
                        nir_pop_if(b, NULL);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);
               }
               nir_push_else(b, NULL);
               {
                  nir_rq_confirm_intersection(b, &rq_c->def);
                  nir_push_if(b, term_on_first);
                  nir_rq_terminate(b, &rq_c->def);
                  nir_pop_if(b, NULL);
               }
               nir_pop_if(b, NULL);
            } else {
               nir_rq_confirm_intersection(b, &rq_c->def);
               nir_push_if(b, term_on_first);
               nir_rq_terminate(b, &rq_c->def);
               nir_pop_if(b, NULL);
            }
         }
         nir_push_else(b, NULL); /* AABB (procedural) */
         {
            if (ctx->uses_isec &&
                !(ctx->create_flags &
                  VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR)) {
               nir_def *geom_idx = nir_rq_load(
                  b, 1, 32, &rq_c->def, .committed = false,
                  .ray_query_value = nir_ray_query_value_intersection_geometry_index);
               nir_def *sbt_idx = compute_hit_sbt_index(b, ctx, geom_idx, false);
               struct sbt_lookup_result sbt = emit_sbt_lookup(
                  b, offsetof(struct kk_rt_dispatch_params, hit), sbt_idx, true);

               nir_push_if(b, nir_ine_imm(b, sbt.isec_id, 0));
               {
                  nir_def *cur_comm_type = nir_rq_load(
                     b, 1, 32, &rq_c->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_type);
                  nir_def *ray_tmax_val = nir_load_var(b, v->ray_tmax);
                  nir_def *cur_comm_t = NULL;
                  nir_push_if(b, nir_ine_imm(b, cur_comm_type, 0));
                  {
                     cur_comm_t = nir_rq_load(
                        b, 1, 32, &rq_c->def, .committed = true,
                        .ray_query_value = nir_ray_query_value_intersection_t);
                  }
                  nir_push_else(b, NULL);
                  nir_pop_if(b, NULL);
                  nir_def *cur_tmax = nir_if_phi(b, cur_comm_t, ray_tmax_val);

                  nir_def *aabb_opaque = nir_rq_load(
                     b, 1, 1, &rq_c->def, .committed = false,
                     .ray_query_value = nir_ray_query_value_intersection_candidate_aabb_opaque);
                  nir_def *force_opaque =
                     nir_test_mask(b, rq_flags, SpvRayFlagsOpaqueKHRMask);
                  nir_def *force_no_opaque =
                     nir_test_mask(b, rq_flags, SpvRayFlagsNoOpaqueKHRMask);
                  aabb_opaque = nir_bcsel(b, force_opaque, nir_imm_true(b), aabb_opaque);
                  aabb_opaque = nir_bcsel(b, force_no_opaque, nir_imm_false(b), aabb_opaque);

                  nir_store_var(b, v->hit_tmax, cur_tmax, 0x1);
                  nir_store_var(b, v->isec_cand_opaque, aabb_opaque, 0x1);
                  nir_store_var(b, v->isec_anyhit_id, sbt.anyhit_id, 0x1);
                  nir_store_var(b, v->isec_terminated, nir_imm_false(b), 0x1);
                  nir_store_var(b, v->shader_record_ptr, sbt.record_ptr, 0x1);
                  populate_hit_state_from_rq(b, ctx, false, geom_idx);

                  emit_switch_dispatch(b, sbt.isec_id, &ctx->isec_cases);
               }
               nir_pop_if(b, NULL);
            }
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, loop);

      nir_deref_instr *rq_done = nir_build_deref_var(b, v->rq);
      nir_def *ct = nir_rq_load(
         b, 1, 32, &rq_done->def, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_type);
      nir_store_var(b, comm_type_var, ct, 0x1);
   }
   nir_pop_if(b, NULL);

   nir_def *comm_type = nir_load_var(b, comm_type_var);
   nir_push_if(b, nir_ieq_imm(b, comm_type, 0)); /* MISS */
   {
      if (ctx->uses_miss) {
         struct sbt_lookup_result miss_sbt = emit_sbt_lookup(
            b, offsetof(struct kk_rt_dispatch_params, miss),
            nir_load_var(b, v->miss_index), false);
         nir_push_if(b, nir_ine_imm(b, miss_sbt.general_or_chit_id, 0));
         {
            nir_store_var(b, v->hit_tmax, nir_load_var(b, v->ray_tmax), 0x1);
            nir_store_var(b, v->shader_record_ptr, miss_sbt.record_ptr, 0x1);
            nir_store_var(b, v->shader_id, miss_sbt.general_or_chit_id, 0x1);
         }
         nir_push_else(b, NULL);
         {
            emit_rt_return(b, v);
         }
         nir_pop_if(b, NULL);
      } else {
         emit_rt_return(b, v);
      }
   }
   nir_push_else(b, NULL); /* HIT (1 = TRIANGLE, 2 = GENERATED AABB) */
   {
      nir_def *skip_chit = nir_test_mask(b, nir_load_var(b, v->flags),
                                         SpvRayFlagsSkipClosestHitShaderKHRMask);
      if (ctx->uses_chit) {
         nir_push_if(b, nir_inot(b, skip_chit));
         {
            nir_deref_instr *rq_hit = nir_build_deref_var(b, v->rq);
            nir_def *geom_idx = nir_rq_load(
               b, 1, 32, &rq_hit->def, .committed = true,
               .ray_query_value = nir_ray_query_value_intersection_geometry_index);
            nir_def *sbt_idx = compute_hit_sbt_index(b, ctx, geom_idx, true);
            struct sbt_lookup_result hit_sbt = emit_sbt_lookup(
               b, offsetof(struct kk_rt_dispatch_params, hit), sbt_idx, true);

            nir_push_if(b, nir_ine_imm(b, hit_sbt.general_or_chit_id, 0));
            {
               nir_def *hit_t = nir_rq_load(
                  b, 1, 32, &rq_hit->def, .committed = true,
                  .ray_query_value = nir_ray_query_value_intersection_t);
               nir_store_var(b, v->hit_tmax, hit_t, 0x1);
               nir_store_var(b, v->shader_record_ptr, hit_sbt.record_ptr, 0x1);
               populate_hit_state_from_rq(b, ctx, true, geom_idx);

               nir_def *chit_attrib_off = nir_iadd_imm(
                  b,
                  ctx->inline_calls ? nir_imm_int(b, inline_callee_sp(ctx, level))
                                    : nir_load_var(b, v->stack_ptr),
                  KK_RT_FRAME_HIT_ATTRIB_OFF);

               nir_push_if(b, nir_ieq_imm(b, comm_type, 1)); /* TRIANGLE */
               {
                  nir_def *front = nir_rq_load(
                     b, 1, 1, &rq_hit->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_front_face);
                  nir_store_var(b, v->hit_kind,
                                nir_bcsel(b, front, nir_imm_int(b, 0xFEu),
                                          nir_imm_int(b, 0xFFu)),
                                0x1);
                  nir_def *bary = nir_rq_load(
                     b, 2, 32, &rq_hit->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_barycentrics);
                  store_stack(b, v, bary, chit_attrib_off, 8, 0, 0x3, 0);
                  if (ctx->uses_pos_fetch) {
                     for (unsigned c = 0; c < 3; c++) {
                        nir_store_var(
                           b, v->tri_verts[c],
                           nir_rq_load(b, 3, 32, &rq_hit->def, .committed = true,
                                       .column = c,
                                       .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions),
                           0x7);
                     }
                  }
               }
               nir_push_else(b, NULL); /* GENERATED AABB */
               {
                  nir_store_var(b, v->hit_kind, nir_load_var(b, v->comm_hit_kind), 0x1);
                  copy_stack_32_bytes(b, v, chit_attrib_off,
                                      nir_imm_int(b, KK_RT_WORKER_COMM_ATTRIB_OFF));
               }
               nir_pop_if(b, NULL);

               nir_store_var(b, v->shader_id, hit_sbt.general_or_chit_id, 0x1);
            }
            nir_push_else(b, NULL);
            {
               emit_rt_return(b, v);
            }
            nir_pop_if(b, NULL);
         }
         nir_push_else(b, NULL);
         {
            emit_rt_return(b, v);
         }
         nir_pop_if(b, NULL);
      } else {
         emit_rt_return(b, v);
      }
   }
   nir_pop_if(b, NULL);

   return fn;
}

/* The order in which a launch's invocations are handed out. The 32 threads of
 * a SIMD group get a tile of 8x4 neighbours, whose rays go much the same way,
 * or 32 in a row when the launch is less than four high. Slots of a tile that
 * lie outside of the launch run nothing. A launch so narrow and long that they
 * would not leave room for all of it goes without tiles.
 */
struct launch_grid {
   nir_def *size;
   nir_def *tile_w_log2, *tile_h_log2;
   nir_def *tiles_x, *tiles_per_layer;
   nir_def *dense;
   nir_def *slots;
};

#define KK_RT_TILE_LOG2 5

static struct launch_grid
build_launch_grid(nir_builder *b, nir_def *size)
{
   struct launch_grid g = {.size = size};
   nir_def *w = nir_channel(b, size, 0);
   nir_def *h = nir_channel(b, size, 1);
   nir_def *d = nir_channel(b, size, 2);

   nir_def *flat = nir_ult_imm(b, h, 4);
   g.tile_w_log2 = nir_bcsel(b, flat, nir_imm_int(b, 5), nir_imm_int(b, 3));
   g.tile_h_log2 = nir_isub_imm(b, KK_RT_TILE_LOG2, g.tile_w_log2);

   /* A launch has at most 2^30 invocations (maxRayDispatchInvocationCount), so
    * each of the products below fits with the up to 31 more a tile adds. What
    * asks for more than that is cut off here instead of running for ever. */
   nir_def *one = nir_imm_int(b, 1);
   g.tiles_x = nir_ushr(
      b, nir_iadd(b, w, nir_iadd_imm(b, nir_ishl(b, one, g.tile_w_log2), -1)),
      g.tile_w_log2);
   nir_def *tiles_y = nir_ushr(
      b, nir_iadd(b, h, nir_iadd_imm(b, nir_ishl(b, one, g.tile_h_log2), -1)),
      g.tile_h_log2);
   nir_def *layer64 =
      nir_imul(b, nir_u2u64(b, g.tiles_x), nir_u2u64(b, tiles_y));
   nir_def *most = nir_imm_int64(b, 1ull << (31 - KK_RT_TILE_LOG2));
   layer64 = nir_umin(b, layer64, most);
   nir_def *tiles64 = nir_imul(b, layer64, nir_u2u64(b, d));
   g.dense = nir_ult(b, most, tiles64);
   tiles64 = nir_umin(b, tiles64, most);
   nir_def *all = nir_imm_int64(b, 1ull << 31);
   nir_def *rays64 = nir_umin(
      b,
      nir_imul(b,
               nir_umin(b, nir_imul(b, nir_u2u64(b, w), nir_u2u64(b, h)), all),
               nir_u2u64(b, d)),
      all);
   g.tiles_per_layer = nir_umax(b, nir_u2u32(b, layer64), one);
   g.tiles_x = nir_umax(b, g.tiles_x, one);
   g.slots = nir_bcsel(
      b, g.dense, nir_u2u32(b, rays64),
      nir_ishl_imm(b, nir_u2u32(b, tiles64), KK_RT_TILE_LOG2));
   return g;
}

/* build_launch_grid's slots, for a size the CPU knows */
uint32_t
kk_rt_launch_slots(uint32_t width, uint32_t height, uint32_t depth)
{
   const uint32_t tile_w = height < 4 ? 32 : 8, tile_h = height < 4 ? 1 : 4;
   const uint64_t most = 1ull << (31 - KK_RT_TILE_LOG2);
   const uint64_t layer = MIN2((uint64_t)DIV_ROUND_UP(width, tile_w) *
                                  DIV_ROUND_UP(height, tile_h),
                               most);
   if (layer * depth > most) {
      const uint64_t all = 1ull << 31;
      return (uint32_t)MIN2(MIN2((uint64_t)width * height, all) * depth, all);
   }
   return (uint32_t)(layer * depth << KK_RT_TILE_LOG2);
}

static nir_def *
launch_grid_id(nir_builder *b, const struct launch_grid *g, nir_def *slot)
{
   nir_def *tile = nir_ushr_imm(b, slot, KK_RT_TILE_LOG2);
   nir_def *lane = nir_iand_imm(b, slot, (1u << KK_RT_TILE_LOG2) - 1u);

   nir_def *z = nir_udiv(b, tile, g->tiles_per_layer);
   nir_def *in_layer = nir_isub(b, tile, nir_imul(b, z, g->tiles_per_layer));
   nir_def *tile_y = nir_udiv(b, in_layer, g->tiles_x);
   nir_def *tile_x = nir_isub(b, in_layer, nir_imul(b, tile_y, g->tiles_x));

   nir_def *lane_y = nir_ushr(b, lane, g->tile_w_log2);
   nir_def *lane_x = nir_isub(b, lane, nir_ishl(b, lane_y, g->tile_w_log2));
   nir_def *tiled =
      nir_vec3(b, nir_iadd(b, nir_ishl(b, tile_x, g->tile_w_log2), lane_x),
               nir_iadd(b, nir_ishl(b, tile_y, g->tile_h_log2), lane_y), z);

   nir_push_if(b, g->dense);
   nir_def *one = nir_imm_int(b, 1);
   nir_def *w = nir_umax(b, nir_channel(b, g->size, 0), one);
   nir_def *h = nir_umax(b, nir_channel(b, g->size, 1), one);
   nir_def *row = nir_udiv(b, slot, w);
   nir_def *layer = nir_udiv(b, row, h);
   nir_def *dense =
      nir_vec3(b, nir_isub(b, slot, nir_imul(b, row, w)),
               nir_isub(b, row, nir_imul(b, layer, h)), layer);
   nir_push_else(b, NULL);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, dense, tiled);
}

static nir_def *
launch_grid_holds(nir_builder *b, const struct launch_grid *g, nir_def *id)
{
   return nir_iand(
      b, nir_ult(b, nir_channel(b, id, 0), nir_channel(b, g->size, 0)),
      nir_ult(b, nir_channel(b, id, 1), nir_channel(b, g->size, 1)));
}

static uint32_t
measure_max_call_stack(nir_shader *nir)
{
   uint32_t max_size = align(MAX2(nir->scratch_size, KK_RT_FRAME_HEADER_SIZE), 16u);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rt_trace_ray ||
             intr->intrinsic == nir_intrinsic_rt_execute_callable ||
             intr->intrinsic == nir_intrinsic_rt_resume) {
            max_size = MAX2(max_size, align(nir_intrinsic_stack_size(intr), 16u));
         }
      }
   }
   return max_size;
}

static void
optimize_uber_nir(nir_shader *nir)
{
   bool progress;
   unsigned iter = 0;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_undef);
      iter++;
   } while (progress && iter < 8);
}

/* Detect inline rayQueryEXT variables used in a resume shader without a
 * matching rq_initialize in that part (i.e. live across a shader call). */
static bool
stage_part_has_uninit_rq(const nir_shader *part)
{
   struct set *inited = _mesa_pointer_set_create(NULL);
   bool bad = false;

   nir_function_impl *impl = nir_shader_get_entrypoint(part);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rq_initialize) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
            if (v)
               _mesa_set_add(inited, v);
         }
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_rq_proceed:
         case nir_intrinsic_rq_terminate:
         case nir_intrinsic_rq_confirm_intersection:
         case nir_intrinsic_rq_generate_intersection:
         case nir_intrinsic_rq_load: {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
            if (!v || !_mesa_set_search(inited, v))
               bad = true;
            break;
         }
         default:
            break;
         }
      }
   }

   _mesa_set_destroy(inited, NULL);
   return bad;
}

uint32_t
kk_rt_measure_recursive_stage_stack(const nir_shader *nir)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_shader *work = nir_shader_clone(mem_ctx, nir);
   if (!work) {
      ralloc_free(mem_ctx);
      return align(MAX2(nir->scratch_size, KK_RT_FRAME_HEADER_SIZE), 16u);
   }

   NIR_PASS(_, work, hoist_rt_intrinsics_to_top);
   NIR_PASS(_, work, nir_opt_cse);

   const nir_lower_shader_calls_options call_opts = {
      .address_format = nir_address_format_32bit_offset,
      .stack_alignment = 16,
      .localized_loads = true,
   };
   nir_shader **resumes = NULL;
   uint32_t num_resumes = 0;
   nir_lower_shader_calls(work, &call_opts, &resumes, &num_resumes, mem_ctx);

   uint32_t max_stage_stack = measure_max_call_stack(work);
   for (uint32_t r = 0; r < num_resumes; r++)
      max_stage_stack = MAX2(max_stage_stack, measure_max_call_stack(resumes[r]));

   ralloc_free(mem_ctx);
   return align(MAX2(max_stage_stack, KK_RT_FRAME_HEADER_SIZE), 16u);
}

static void
uber_ctx_finish(struct kk_rt_uber_ctx *ctx)
{
   util_dynarray_fini(&ctx->main_cases);
   util_dynarray_fini(&ctx->anyhit_cases);
   util_dynarray_fini(&ctx->isec_cases);
   for (uint32_t i = 0; i < ARRAY_SIZE(ctx->level); i++)
      util_dynarray_fini(&ctx->level[i].cases);
   util_dynarray_fini(&ctx->callable_cases);
}

/* KK_KOSM_RT_INLINE=0 keeps every pipeline to the stack and the loop. */
DEBUG_GET_ONCE_BOOL_OPTION(rt_inline, "KK_KOSM_RT_INLINE", true)
/* KK_KOSM_RT_STATS=1 prints a line on the size of each pipeline. */
/* KK_KOSM_RT_STATS=1 leaves every kernel as it is: the host's store of compiled
 * ones would not know them otherwise. KK_KOSM_RT_STATS_GPU=1 beside it has the
 * kernels write down the shader that they found (kk_rt_table.h). */
DEBUG_GET_ONCE_BOOL_OPTION(rt_stats, "KK_KOSM_RT_STATS", false)
DEBUG_GET_ONCE_BOOL_OPTION(rt_stats_gpu, "KK_KOSM_RT_STATS_GPU", false)

/* What an inlined pipeline may grow to: the instructions a plan expects in
 * place of all traces and calls together, those that are really there, before
 * the optimizer sees them, and the bytes of the stack. */
#define KK_RT_INLINE_MAX_PLAN   32768u
#define KK_RT_INLINE_MAX_INSTRS 131072u
#define KK_RT_INLINE_MAX_STACK  4096u

/* Whether each trace can have its traversal, hit and miss shaders in place, and
 * their traces theirs, down to the declared recursion depth: no state goes
 * through memory, and no loop looks up which shader is next. That is one copy
 * of them for a ray generation shader with one trace and shaders that trace no
 * further, but grows with a power of the traces in the hit shaders. Callable
 * shaders that call others have no declared depth.
 *
 * Lays out the stack: the header, the ray generation shader's frame, one for a
 * hit or miss shader on each level, and on top those of the shaders that call
 * none: callable or intersection, and any-hit above intersection.
 */
static bool
plan_inline_calls(struct kk_rt_uber_ctx *ctx)
{
   const struct kk_rt_pipeline *pipeline = ctx->pipeline;
   uint32_t raygen = 0, callee = 32u, callable = 0, isec = 0, anyhit = 0;
   struct {
      uint64_t instrs, traces, calls, reports;
   } gen = {0}, hit = {0}, call = {0}, box = {0}, any = {0};

   if (!debug_get_option_rt_inline())
      return false;

   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      const struct kk_rt_stage *st = &pipeline->stages[i];
      if (!st->nir)
         continue;
      /* One that came through several libraries is there once. */
      bool dup = false;
      for (uint32_t prev = 0; prev < i && !dup; prev++)
         dup = pipeline->stages[prev].shader_id == st->shader_id;
      if (dup)
         continue;

      const uint32_t frame =
         align(MAX2(st->nir->scratch_size, KK_RT_FRAME_HEADER_SIZE), 16u);
      __typeof__(gen) *sum;
      switch (st->stage) {
      case MESA_SHADER_RAYGEN:
         raygen = MAX2(raygen, frame);
         sum = &gen;
         break;
      case MESA_SHADER_INTERSECTION:
         isec = MAX2(isec, frame);
         sum = &box;
         break;
      case MESA_SHADER_ANY_HIT:
         anyhit = MAX2(anyhit, frame);
         sum = &any;
         break;
      case MESA_SHADER_CALLABLE:
         callable = MAX2(callable, frame);
         sum = &call;
         break;
      default:
         callee = MAX2(callee, frame);
         sum = &hit;
         break;
      }

      nir_foreach_block(block, nir_shader_get_entrypoint(st->nir)) {
         nir_foreach_instr(instr, block) {
            /* A texture becomes some more when its descriptor is looked up. */
            sum->instrs += instr->type == nir_instr_type_tex ? 16 : 1;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            sum->traces += op == nir_intrinsic_trace_ray;
            sum->calls += op == nir_intrinsic_execute_callable;
            sum->reports += op == nir_intrinsic_report_ray_intersection;
         }
      }
   }
   if (call.calls || call.traces)
      return false;

   ctx->inline_levels = 0;
   if (gen.traces)
      ctx->inline_levels = hit.traces ? pipeline->max_recursion_depth : 1u;
   if (gen.traces && !pipeline->max_recursion_depth)
      return false;

   /* The traversal is a few hundred instructions itself. */
   const uint64_t traversal =
      512u + box.instrs + (1u + box.reports) * any.instrs;
   uint64_t below = 0; /* what a trace of the level below comes to */
   for (uint32_t i = 0; i < ctx->inline_levels; i++) {
      below = traversal + hit.instrs + hit.calls * call.instrs +
              hit.traces * below;
      if (below > KK_RT_INLINE_MAX_PLAN)
         return false;
   }
   if (gen.instrs + gen.traces * below + gen.calls * call.instrs >
       KK_RT_INLINE_MAX_PLAN)
      return false;

   ctx->inline_callee_frame = callee;
   ctx->inline_leaf_sp = KK_RT_WORKER_HEADER_SIZE + raygen +
                         ctx->inline_levels * callee;
   ctx->inline_anyhit_sp = ctx->inline_leaf_sp + isec;
   ctx->inline_stack_size = MAX2(ctx->inline_leaf_sp + callable,
                                 ctx->inline_anyhit_sp + anyhit);
   return ctx->inline_stack_size <= KK_RT_INLINE_MAX_STACK;
}

uint32_t
kk_rt_reach(const nir_shader *nir)
{
   uint32_t reach = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint((nir_shader *)nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_execute_callable)
            reach |= KK_RT_REACHES_CALLABLE;
         if (intr->intrinsic == nir_intrinsic_load_ray_object_to_world)
            reach |= KK_RT_READS_OTW;
         if (intr->intrinsic == nir_intrinsic_load_ray_world_to_object)
            reach |= KK_RT_READS_WTO;
         if (intr->intrinsic == nir_intrinsic_load_ray_object_origin ||
             intr->intrinsic == nir_intrinsic_load_ray_object_direction)
            reach |= KK_RT_READS_OBJ_RAY;
         if (intr->intrinsic ==
             nir_intrinsic_load_ray_triangle_vertex_positions)
            reach |= KK_RT_READS_POSITIONS;
         if (intr->intrinsic != nir_intrinsic_trace_ray)
            continue;
         reach |= KK_RT_REACHES_TRACE;
         if (intr->src[0].ssa->num_components == 1)
            reach |= KK_RT_READS_DIRECTORY;
         /* A ray's flags stand above those of instances and geometries. */
         const uint32_t flags =
            nir_src_is_const(intr->src[1]) ? nir_src_as_uint(intr->src[1]) : 0;
         if (!(flags & SpvRayFlagsSkipClosestHitShaderKHRMask))
            reach |= KK_RT_REACHES_CHIT;
         if (!(flags & SpvRayFlagsOpaqueKHRMask))
            reach |= KK_RT_REACHES_ANYHIT;
      }
   }
   return reach;
}

bool
kk_rt_plans_inline(const struct kk_rt_pipeline *pipeline)
{
   struct kk_rt_uber_ctx ctx = {.pipeline = (struct kk_rt_pipeline *)pipeline};
   return plan_inline_calls(&ctx);
}

/* As build_uber_shader does it at its end */
static VkResult
set_stack_sizes(struct kk_rt_pipeline *pipeline, uint32_t raygen, uint32_t chit,
                uint32_t miss, uint32_t isec, uint32_t ahit, uint32_t callable,
                bool uses_callable)
{
   const uint64_t max_call_stack =
      KK_RT_MAX_STACK_STRIDE - KK_RT_WORKER_HEADER_SIZE;
   const uint64_t rec = pipeline->max_recursion_depth;
   const uint64_t max_hit_or_miss =
      MAX3((uint64_t)chit, (uint64_t)miss, (uint64_t)isec + (uint64_t)ahit);
   const uint64_t default_call_stack =
      (uint64_t)raygen + rec * max_hit_or_miss +
      (uses_callable ? 4ull * (uint64_t)callable : 0ull);
   const uint64_t min_stack64 = align64(MAX2((uint64_t)raygen, 256ull), 16ull);
   if (min_stack64 > max_call_stack)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   const uint64_t def_stack64 =
      MIN2(align64(MAX2(default_call_stack, 256ull), 16ull), 1ull << 31);
   pipeline->default_stack_size = (uint32_t)def_stack64;
   pipeline->min_stack_size = (uint32_t)min_stack64;
   return VK_SUCCESS;
}

VkResult
kk_rt_measure_stacks(struct kk_rt_pipeline *pipeline)
{
   uint32_t most[MESA_SHADER_CALLABLE + 1] = {0};
   most[MESA_SHADER_RAYGEN] = KK_RT_FRAME_HEADER_SIZE;
   bool uses_callable = false;
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      struct kk_rt_stage *st = &pipeline->stages[i];
      if (st->stage == MESA_SHADER_ANY_HIT ||
          st->stage == MESA_SHADER_INTERSECTION)
         st->stack_size = align(
            MAX2(st->nir->scratch_size, KK_RT_FRAME_HEADER_SIZE), 16u);
      else {
         /* Another thread that measures it finds the same. */
         st->stack_size = p_atomic_read(&st->known->stack_size);
         if (!st->stack_size) {
            st->stack_size = kk_rt_measure_recursive_stage_stack(st->nir);
            p_atomic_set(&st->known->stack_size, st->stack_size);
         }
      }
      most[st->stage] = MAX2(most[st->stage], st->stack_size);
   }
   for (uint32_t g = 0; g < pipeline->group_count; g++) {
      const struct kk_rt_group *grp = &pipeline->groups[g];
      uses_callable |=
         grp->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR &&
         grp->general_or_chit != VK_SHADER_UNUSED_KHR &&
         pipeline->stages[grp->general_or_chit].stage == MESA_SHADER_CALLABLE;
   }
   return set_stack_sizes(
      pipeline, most[MESA_SHADER_RAYGEN], most[MESA_SHADER_CLOSEST_HIT],
      most[MESA_SHADER_MISS], most[MESA_SHADER_INTERSECTION],
      most[MESA_SHADER_ANY_HIT], most[MESA_SHADER_CALLABLE], uses_callable);
}

static uint32_t
count_instrs(nir_shader *nir)
{
   uint32_t count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl)
         count += exec_list_length(&block->instr_list);
   }
   return count;
}

struct stage_order {
   uint32_t id, index;
};

static int
cmp_stage_order(const void *a, const void *b)
{
   const struct stage_order *x = a, *y = b;
   if (x->id != y->id)
      return x->id < y->id ? -1 : 1;
   return x->index < y->index ? -1 : x->index > y->index;
}

/* The stages in the order of their IDs, so that a pipeline has the same code
 * in whatever order the program names its shaders. The first of several with
 * one ID stays the first. */
static uint32_t *
stages_by_id(void *mem_ctx, const struct kk_rt_pipeline *pipeline)
{
   const uint32_t count = pipeline->stage_count;
   struct stage_order *sorted =
      ralloc_array(mem_ctx, struct stage_order, MAX2(count, 1u));
   uint32_t *order = ralloc_array(mem_ctx, uint32_t, MAX2(count, 1u));
   if (!sorted || !order)
      return NULL;
   for (uint32_t i = 0; i < count; i++)
      sorted[i] = (struct stage_order){pipeline->stages[i].shader_id, i};
   qsort(sorted, count, sizeof(*sorted), cmp_stage_order);
   for (uint32_t i = 0; i < count; i++)
      order[i] = sorted[i].index;
   return order;
}

/* KK_KOSM_RT_MAX_STEPS=N: a lower bound than KK_RT_MAX_STEPS, for tests. */
DEBUG_GET_ONCE_NUM_OPTION(rt_max_steps, "KK_KOSM_RT_MAX_STEPS", KK_RT_MAX_STEPS)

bool
kk_rt_stats(void)
{
   return debug_get_option_rt_stats();
}

bool
kk_rt_stats_gpu(void)
{
   return debug_get_option_rt_stats() && debug_get_option_rt_stats_gpu();
}

uint32_t
kk_rt_max_steps(void)
{
   return (uint32_t)CLAMP(debug_get_option_rt_max_steps(), 1, KK_RT_MAX_STEPS);
}

static VkResult
build_uber_shader(struct kk_device *dev, struct kk_rt_pipeline *pipeline,
                  const struct vk_pipeline_layout *layout,
                  VkPipelineCreateFlags2KHR create_flags, bool may_inline,
                  nir_shader **uber_out);

/* *uber_out stays NULL when may_inline led to too large a shader. */
VkResult
kk_rt_build_uber_shader(struct kk_device *dev, struct kk_rt_pipeline *pipeline,
                        const struct vk_pipeline_layout *layout,
                        VkPipelineCreateFlags2KHR create_flags,
                        nir_shader **uber_out)
{
   *uber_out = NULL;
   VkResult result = build_uber_shader(dev, pipeline, layout, create_flags,
                                       true, uber_out);
   if (result == VK_SUCCESS && !*uber_out)
      result = build_uber_shader(dev, pipeline, layout, create_flags, false,
                                 uber_out);
   return result;
}

static VkResult
build_uber_shader(struct kk_device *dev, struct kk_rt_pipeline *pipeline,
                  const struct vk_pipeline_layout *layout,
                  VkPipelineCreateFlags2KHR create_flags, bool may_inline,
                  nir_shader **uber_out)
{
   struct kk_rt_uber_ctx ctx = {
      .dev = dev,
      .pipeline = pipeline,
      .create_flags = create_flags,
      .main_cases = UTIL_DYNARRAY_INIT,
      .anyhit_cases = UTIL_DYNARRAY_INIT,
      .isec_cases = UTIL_DYNARRAY_INIT,
      .callable_cases = UTIL_DYNARRAY_INIT,
   };

   /* Determine which stage kinds & hit intrinsics are actually referenced. */
   for (uint32_t g = 0; g < pipeline->group_count; g++) {
      const struct kk_rt_group *grp = &pipeline->groups[g];
      if (grp->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR) {
         if (grp->general_or_chit != VK_SHADER_UNUSED_KHR) {
            mesa_shader_stage st = pipeline->stages[grp->general_or_chit].stage;
            if (st == MESA_SHADER_MISS)
               ctx.uses_miss = true;
            else if (st == MESA_SHADER_CALLABLE)
               ctx.uses_callable = true;
         }
      } else {
         if (grp->general_or_chit != VK_SHADER_UNUSED_KHR)
            ctx.uses_chit = true;
         if (grp->anyhit != VK_SHADER_UNUSED_KHR)
            ctx.uses_anyhit = true;
         if (grp->isec != VK_SHADER_UNUSED_KHR)
            ctx.uses_isec = true;
      }
   }

   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      if (pipeline->stages[i].nir)
         scan_stage_usage(&ctx, pipeline->stages[i].nir);
   }
   const enum kk_rt_part part = pipeline->part;
   if (part == KK_RT_PART_HEAD) {
      ctx.uses_chit = true; /* in other kernels */
      ctx.uses_otw |= (pipeline->hits_read & KK_RT_READS_OTW) != 0;
      ctx.uses_wto |= (pipeline->hits_read & KK_RT_READS_WTO) != 0;
      ctx.uses_obj_ray |= (pipeline->hits_read & KK_RT_READS_OBJ_RAY) != 0;
      ctx.uses_pos_fetch |= (pipeline->hits_read & KK_RT_READS_POSITIONS) != 0;
      ctx.uses_sbt_directory |=
         (pipeline->hits_read & KK_RT_READS_DIRECTORY) != 0;
   }

   nir_builder ub = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &kk_nir_options, "kk_rt_uber");
   ub.shader->info.workgroup_size[0] = KK_RT_LOCAL_SIZE;
   ub.shader->info.workgroup_size[1] = 1;
   ub.shader->info.workgroup_size[2] = 1;
   ub.shader->info.io_lowered = true;
   ctx.uber = ub.shader;

   init_uber_vars(&ctx);
   ctx.inline_calls =
      may_inline && !pipeline->never_inline && !part && plan_inline_calls(&ctx);
   ctx.vars.local_stack = ctx.inline_calls;
   pipeline->inline_calls = ctx.inline_calls;

   /* First lower and add AnyHit helper functions (referenced by both
    * Intersection reportIntersection and Triangle candidate handling). */
   uint32_t max_raygen_stack = KK_RT_FRAME_HEADER_SIZE;
   uint32_t max_chit_stack = 0;
   uint32_t max_miss_stack = 0;
   uint32_t max_isec_stack = 0;
   uint32_t max_ahit_stack = 0;
   uint32_t max_callable_stack = 0;
   uint32_t used_tex_sets = 0;

   void *tmp_ctx = ralloc_context(NULL);

   uint32_t *order = stages_by_id(tmp_ctx, pipeline);
   if (!order) {
      uber_ctx_finish(&ctx);
      ralloc_free(tmp_ctx);
      ralloc_free(ctx.uber);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* Pass 1: AnyHit stages (must be ready before Intersection lowering). */
   for (uint32_t n = 0; n < pipeline->stage_count; n++) {
      const uint32_t i = order[n];
      struct kk_rt_stage *st = &pipeline->stages[i];
      if (!st->nir || st->stage != MESA_SHADER_ANY_HIT)
         continue;

      /* Deduplicate diamond library imports sharing the same shader_id. */
      bool dup = false;
      for (uint32_t prev = 0; prev < i; prev++) {
         if (pipeline->stages[prev].shader_id == st->shader_id) {
            st->stack_size = pipeline->stages[prev].stack_size;
            dup = true;
            break;
         }
      }
      if (dup)
         continue;

      nir_shader *work = nir_shader_clone(tmp_ctx, st->nir);
      uint32_t stage_tex_mask = 0;
      kk_rt_lower_stage_descriptors(dev, work, &st->robustness,
                                    layout ? layout->set_count : 0u,
                                    layout ? layout->set_layouts : NULL,
                                    &stage_tex_mask);
      used_tex_sets |= stage_tex_mask;
      NIR_PASS(_, work, nir_remove_dead_derefs);
      NIR_PASS(_, work, nir_remove_dead_variables,
               nir_var_uniform | nir_var_image | nir_var_mem_ubo |
                  nir_var_mem_ssbo | nir_var_mem_push_const |
                  nir_var_mem_constant,
               NULL);

      st->stack_size = align(MAX2(work->scratch_size, KK_RT_FRAME_HEADER_SIZE), 16u);
      max_ahit_stack = MAX2(max_ahit_stack, st->stack_size);

      char name[48];
      snprintf(name, sizeof(name), "rt_ahit_%u", st->shader_id);
      nir_function *fn = clone_stage_into_uber(&ctx, work, name);
      if (!fn) {
         uber_ctx_finish(&ctx);
         ralloc_free(tmp_ctx);
         ralloc_free(ctx.uber);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      struct lower_fn_ctx lctx = {
         .uber_ctx = &ctx,
         .stage = MESA_SHADER_ANY_HIT,
         .stage_frame_size = st->stack_size,
         .inline_sp = ctx.inline_anyhit_sp,
      };
      lower_stage_helper_fn(fn->impl, &lctx);

      struct kk_rt_switch_case sc = {.shader_id = st->shader_id, .fn = fn};
      util_dynarray_append(&ctx.anyhit_cases, sc);
   }

   /* Pass 2: Intersection stages (may invoke AnyHit via reportIntersection). */
   for (uint32_t n = 0; n < pipeline->stage_count; n++) {
      const uint32_t i = order[n];
      struct kk_rt_stage *st = &pipeline->stages[i];
      if (!st->nir || st->stage != MESA_SHADER_INTERSECTION)
         continue;

      bool dup = false;
      for (uint32_t prev = 0; prev < i; prev++) {
         if (pipeline->stages[prev].shader_id == st->shader_id) {
            st->stack_size = pipeline->stages[prev].stack_size;
            dup = true;
            break;
         }
      }
      if (dup)
         continue;

      nir_shader *work = nir_shader_clone(tmp_ctx, st->nir);
      uint32_t stage_tex_mask = 0;
      kk_rt_lower_stage_descriptors(dev, work, &st->robustness,
                                    layout ? layout->set_count : 0u,
                                    layout ? layout->set_layouts : NULL,
                                    &stage_tex_mask);
      used_tex_sets |= stage_tex_mask;
      NIR_PASS(_, work, nir_remove_dead_derefs);
      NIR_PASS(_, work, nir_remove_dead_variables,
               nir_var_uniform | nir_var_image | nir_var_mem_ubo |
                  nir_var_mem_ssbo | nir_var_mem_push_const |
                  nir_var_mem_constant,
               NULL);

      st->stack_size = align(MAX2(work->scratch_size, KK_RT_FRAME_HEADER_SIZE), 16u);
      max_isec_stack = MAX2(max_isec_stack, st->stack_size);

      char name[48];
      snprintf(name, sizeof(name), "rt_isec_%u", st->shader_id);
      nir_function *fn = clone_stage_into_uber(&ctx, work, name);
      if (!fn) {
         uber_ctx_finish(&ctx);
         ralloc_free(tmp_ctx);
         ralloc_free(ctx.uber);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      struct lower_fn_ctx lctx = {
         .uber_ctx = &ctx,
         .stage = MESA_SHADER_INTERSECTION,
         .stage_frame_size = st->stack_size,
         .inline_sp = ctx.inline_leaf_sp,
      };
      lower_stage_helper_fn(fn->impl, &lctx);

      struct kk_rt_switch_case sc = {.shader_id = st->shader_id, .fn = fn};
      util_dynarray_append(&ctx.isec_cases, sc);
   }

   /* Pass 3: Recursive stages (RayGen, ClosestHit, Miss, Callable) split via
    * nir_lower_shader_calls into entry + resume shaders. Inlined ones stay
    * whole, and those that are called come before those that call: callable
    * shaders, hit and miss shaders from the last level to the first, and the
    * ray generation shaders. */
   const uint32_t rounds = ctx.inline_calls ? ctx.inline_levels + 2u : 1u;
   nir_shader **lowered =
      rzalloc_array(tmp_ctx, nir_shader *, MAX2(pipeline->stage_count, 1u));
   for (uint32_t n = 0; n < pipeline->stage_count * rounds; n++) {
      const uint32_t i = order[n % pipeline->stage_count];
      const uint32_t round = n / pipeline->stage_count;
      const uint32_t level = rounds - 1u - round; /* 0 for ray generation */
      struct kk_rt_stage *st = &pipeline->stages[i];

      if (n % pipeline->stage_count == 0 && ctx.inline_calls && level >= 1u &&
          level <= ctx.inline_levels)
         ctx.level[level].traversal_fn = build_traversal_function(&ctx, level);
      if (!st->nir || st->stage == MESA_SHADER_ANY_HIT ||
          st->stage == MESA_SHADER_INTERSECTION)
         continue;
      if (ctx.inline_calls &&
          (st->stage == MESA_SHADER_CALLABLE ? round != 0
           : st->stage == MESA_SHADER_RAYGEN ? level != 0
                                             : round == 0 || level == 0))
         continue;

      bool dup = false;
      for (uint32_t prev = 0; prev < i; prev++) {
         if (pipeline->stages[prev].shader_id == st->shader_id) {
            st->stack_size = pipeline->stages[prev].stack_size;
            dup = true;
            break;
         }
      }
      if (dup)
         continue;

      /* Lowered already for another level */
      nir_shader *work = lowered[i];
      const bool again = work != NULL;
      if (!again) {
         work = nir_shader_clone(tmp_ctx, st->nir);

         /* Hoist ray intrinsics to top BEFORE nir_lower_shader_calls so live
          * parent values are spilled onto the stack across recursive calls. */
         NIR_PASS(_, work, hoist_rt_intrinsics_to_top);
         NIR_PASS(_, work, nir_opt_cse);
      }

      const nir_lower_shader_calls_options call_opts = {
         .address_format = nir_address_format_32bit_offset,
         .stack_alignment = 16,
         .localized_loads = true,
      };
      nir_shader **resumes = NULL;
      uint32_t num_resumes = 0;
      if (!ctx.inline_calls)
         nir_lower_shader_calls(work, &call_opts, &resumes, &num_resumes, tmp_ctx);

      uint32_t max_stage_stack = measure_max_call_stack(work);
      uint32_t *resume_ids = NULL;
      if (num_resumes > 0) {
         resume_ids = ralloc_array(tmp_ctx, uint32_t, num_resumes);
         if (!resume_ids) {
            uber_ctx_finish(&ctx);
            ralloc_free(tmp_ctx);
            ralloc_free(ctx.uber);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         const uint32_t first = kk_rt_resume_ids(dev, st->known, num_resumes);
         if (!first) {
            uber_ctx_finish(&ctx);
            ralloc_free(tmp_ctx);
            ralloc_free(ctx.uber);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         for (uint32_t r = 0; r < num_resumes; r++) {
            resume_ids[r] = first + r;
            max_stage_stack = MAX2(max_stage_stack,
                                   measure_max_call_stack(resumes[r]));
         }
      }
      st->stack_size = align(MAX2(max_stage_stack, KK_RT_FRAME_HEADER_SIZE), 16u);

      switch (st->stage) {
      case MESA_SHADER_RAYGEN:
         max_raygen_stack = MAX2(max_raygen_stack, st->stack_size);
         break;
      case MESA_SHADER_CLOSEST_HIT:
         max_chit_stack = MAX2(max_chit_stack, st->stack_size);
         break;
      case MESA_SHADER_MISS:
         max_miss_stack = MAX2(max_miss_stack, st->stack_size);
         break;
      case MESA_SHADER_CALLABLE:
         max_callable_stack = MAX2(max_callable_stack, st->stack_size);
         break;
      default:
         break;
      }

      /* Lower descriptors AFTER nir_lower_shader_calls so opaque texture /
       * sampler handles are never spilled across calls. */
      for (uint32_t p = 0; p <= num_resumes; p++) {
         nir_shader *part = (p == 0) ? work : resumes[p - 1];
         if (p > 0 && stage_part_has_uninit_rq(part)) {
            uber_ctx_finish(&ctx);
            ralloc_free(tmp_ctx);
            ralloc_free(ctx.uber);
            return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
         }
         if (!again) {
            uint32_t part_tex_mask = 0;
            kk_rt_lower_stage_descriptors(dev, part, &st->robustness,
                                          layout ? layout->set_count : 0u,
                                          layout ? layout->set_layouts : NULL,
                                          &part_tex_mask);
            used_tex_sets |= part_tex_mask;
            NIR_PASS(_, part, nir_remove_dead_derefs);
            NIR_PASS(_, part, nir_remove_dead_variables,
                     nir_var_uniform | nir_var_image | nir_var_mem_ubo |
                        nir_var_mem_ssbo | nir_var_mem_push_const |
                        nir_var_mem_constant,
                     NULL);
         }
         if (ctx.inline_calls)
            lowered[i] = part;

         const uint32_t part_id = (p == 0) ? st->shader_id : resume_ids[p - 1];
         char name[64];
         snprintf(name, sizeof(name), "rt_%s_%u%s%u",
                  _mesa_shader_stage_to_string(st->stage), st->shader_id,
                  ctx.inline_calls ? "_level" : p == 0 ? "_entry" : "_res",
                  ctx.inline_calls ? level : p);
         nir_function *fn = clone_stage_into_uber(&ctx, part, name);
         if (!fn) {
            uber_ctx_finish(&ctx);
            ralloc_free(tmp_ctx);
            ralloc_free(ctx.uber);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         struct lower_fn_ctx lctx = {
            .uber_ctx = &ctx,
            .stage = st->stage,
            .stage_frame_size = st->stack_size,
            .resume_ids = resume_ids,
            .num_resumes = num_resumes,
            .is_resume = (p > 0),
            .inline_sp = st->stage == MESA_SHADER_RAYGEN
                            ? KK_RT_WORKER_HEADER_SIZE
                         : st->stage == MESA_SHADER_CALLABLE
                            ? ctx.inline_leaf_sp
                            : inline_callee_sp(&ctx, level),
            .level = level,
         };
         lower_stage_helper_fn(fn->impl, &lctx);

         struct kk_rt_switch_case sc = {.shader_id = part_id, .fn = fn};
         if (!ctx.inline_calls || st->stage == MESA_SHADER_RAYGEN)
            util_dynarray_append(&ctx.main_cases, sc);
         else if (st->stage == MESA_SHADER_CALLABLE)
            util_dynarray_append(&ctx.callable_cases, sc);
         else
            util_dynarray_append(&ctx.level[level].cases, sc);
      }
   }

   /* Add the single hardware ray_query traversal function (shader_id = 1). */
   if (!ctx.inline_calls && part != KK_RT_PART_HITS) {
      nir_function *trav_fn = build_traversal_function(&ctx, 0);
      struct kk_rt_switch_case sc = {
         .shader_id = KK_RT_SHADER_ID_TRAVERSAL,
         .fn = trav_fn,
      };
      util_dynarray_append(&ctx.main_cases, sc);
   }

   /* Record computed stack sizes & descriptor set usage on pipeline. */
   pipeline->used_tex_sets_mask = used_tex_sets;
   if (set_stack_sizes(pipeline, max_raygen_stack, max_chit_stack,
                       max_miss_stack, max_isec_stack, max_ahit_stack,
                       max_callable_stack, ctx.uses_callable) != VK_SUCCESS) {
      uber_ctx_finish(&ctx);
      ralloc_free(tmp_ctx);
      ralloc_free(ctx.uber);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* Build Uber-Compute entrypoint with bounded persistent-worker grid-stride
    * loop and switch-dispatch state machine. */
   struct kk_rt_uber_vars *v = &ctx.vars;
   nir_def *worker_id = nir_channel(&ub, nir_load_global_invocation_id(&ub, 32), 0);
   nir_def *max_workers = load_rt_param(
      &ub, 1, 32, offsetof(struct kk_rt_dispatch_params, max_workers), 4);
   nir_def *stack_base = load_rt_param(
      &ub, 1, 64, offsetof(struct kk_rt_dispatch_params, stack_base), 8);
   nir_def *stack_stride = load_rt_param(
      &ub, 1, 32, offsetof(struct kk_rt_dispatch_params, stack_stride), 4);
   nir_def *max_rec = load_rt_param(
      &ub, 1, 32, offsetof(struct kk_rt_dispatch_params, max_recursion_depth), 4);
   nir_def *ind_dims_addr = load_rt_param(
      &ub, 1, 64, offsetof(struct kk_rt_dispatch_params, indirect_dims_addr), 8);

   nir_push_if(&ub, nir_ult(&ub, worker_id, max_workers));
   {
      nir_def *wbase = nir_iadd(
         &ub, stack_base,
         nir_imul(&ub, nir_u2u64(&ub, worker_id), nir_u2u64(&ub, stack_stride)));
      nir_store_var(&ub, v->worker_stack_base, wbase, 0x1);
      nir_store_var(&ub, v->stack_stride, stack_stride, 0x1);
      nir_store_var(&ub, v->max_recursion_depth, max_rec, 0x1);

      /* Read launch dimensions from indirect buffer or inline params. */
      nir_def *dims_inline = load_rt_param(
         &ub, 3, 32, offsetof(struct kk_rt_dispatch_params, launch_width), 4);
      nir_def *dims_ind = NULL;
      nir_push_if(&ub, nir_ine_imm(&ub, ind_dims_addr, 0));
      dims_ind = nir_load_global(&ub, 3, 32, ind_dims_addr, .align_mul = 4);
      nir_push_else(&ub, NULL);
      nir_pop_if(&ub, NULL);
      nir_def *dims = nir_if_phi(&ub, dims_ind, dims_inline);
      nir_store_var(&ub, v->launch_size, dims, 0x7);

      const struct launch_grid grid = build_launch_grid(&ub, dims);

      nir_def *num_wg_x = nir_channel(&ub, nir_load_num_workgroups(&ub), 0);
      nir_def *active_workers =
         nir_umin(&ub, nir_imul_imm(&ub, num_wg_x, KK_RT_LOCAL_SIZE), max_workers);
      nir_def *stride = nir_umax(&ub, active_workers, nir_imm_int(&ub, 1));

      struct sbt_lookup_result rg_sbt = emit_sbt_lookup(
         &ub, offsetof(struct kk_rt_dispatch_params, raygen), NULL, false);

      nir_def *can_run = nir_ine_imm(&ub, rg_sbt.general_or_chit_id, 0);
      if (kk_rt_stats_gpu()) {
         /* For kk_rt_tables_report */
         nir_def *found = load_rt_param(
            &ub, 1, 64, offsetof(struct kk_rt_dispatch_params, found_addr), 8);
         nir_push_if(&ub, nir_iand(&ub, nir_ieq_imm(&ub, worker_id, 0),
                                   nir_ine_imm(&ub, found, 0)));
         nir_store_global(&ub,
                          nir_bcsel(&ub, can_run, rg_sbt.general_or_chit_id,
                                    nir_imm_int(&ub, -1)),
                          found, .align_mul = 4, .write_mask = 0x1);
         nir_pop_if(&ub, NULL);
      }
      if (!ctx.inline_calls)
         can_run = nir_iand(
            &ub, can_run,
            nir_uge_imm(&ub, stack_stride,
                        KK_RT_WORKER_HEADER_SIZE + KK_RT_FRAME_HEADER_SIZE));

      /* A part goes on with what another one has left, and only then. */
      nir_def *saved = NULL, *again = NULL, *was = NULL;
      if (part) {
         saved = nir_iadd(
            &ub,
            load_rt_param(&ub, 1, 64,
                          offsetof(struct kk_rt_dispatch_params, saved_base), 8),
            nir_u2u64(&ub, nir_imul_imm(&ub, worker_id, KK_RT_SAVED_SIZE)));
         again = nir_ine_imm(
            &ub,
            load_rt_param(&ub, 1, 32,
                          offsetof(struct kk_rt_dispatch_params, again), 4),
            0);
         nir_push_if(&ub, again);
         nir_def *left = nir_load_global(&ub, 4, 32, saved, .align_mul = 16);
         nir_push_else(&ub, NULL);
         nir_def *fresh = nir_vec4(&ub, nir_imm_int(&ub, KK_RT_SAVED_NOTHING),
                                   worker_id, nir_imm_int(&ub, 0),
                                   nir_imm_int(&ub, 0));
         if (part == KK_RT_PART_HEAD)
            nir_store_global(&ub, fresh, saved, .align_mul = 16,
                             .write_mask = 0xf);
         nir_pop_if(&ub, NULL);
         was = nir_if_phi(&ub, left, fresh);
         nir_def *state = nir_channel(&ub, was, 0);
         can_run = nir_iand(
            &ub, can_run,
            part == KK_RT_PART_HEAD
               ? nir_ior(&ub, nir_inot(&ub, again),
                         nir_ine_imm(&ub, state, KK_RT_SAVED_NOTHING))
               : nir_iand(&ub, again,
                          nir_ieq_imm(&ub, state, KK_RT_SAVED_BY_HEAD)));
      }

      nir_push_if(&ub, can_run);
      {
         nir_variable *flat_var =
            nir_local_variable_create(ub.impl, glsl_uint_type(), "rt.flat");
         nir_store_var(&ub, flat_var, part ? nir_channel(&ub, was, 1) : worker_id,
                       0x1);

         /* resume: the first turn is one that was begun. missing: this kernel
          * does not have the shader. waits: so the thread ends here. ran: it had
          * one before. */
         nir_variable *resume_var = NULL, *missing_var = NULL, *waits_var = NULL;
         nir_variable *ran_var = NULL;
         if (part) {
            resume_var =
               nir_local_variable_create(ub.impl, glsl_bool_type(), "rt.resume");
            missing_var =
               nir_local_variable_create(ub.impl, glsl_bool_type(), "rt.missing");
            waits_var =
               nir_local_variable_create(ub.impl, glsl_bool_type(), "rt.waits");
            ran_var =
               nir_local_variable_create(ub.impl, glsl_bool_type(), "rt.ran");
            nir_store_var(&ub, ran_var, nir_imm_false(&ub), 0x1);
            nir_store_var(&ub, resume_var, again, 0x1);
            nir_store_var(&ub, waits_var, nir_imm_false(&ub), 0x1);
         }

         nir_variable *steps_var =
            nir_local_variable_create(ub.impl, glsl_uint_type(), "rt.steps");
         nir_variable *over_var =
            nir_local_variable_create(ub.impl, glsl_bool_type(), "rt.over");
         nir_def *max_steps = NULL;
         if (!ctx.inline_calls) {
            nir_store_var(&ub, over_var, nir_imm_false(&ub), 0x1);
            max_steps = nir_umin_imm(
               &ub,
               load_rt_param(&ub, 1, 32,
                             offsetof(struct kk_rt_dispatch_params, max_steps), 4),
               KK_RT_MAX_STEPS);
         }

         nir_loop *grid_loop = nir_push_loop(&ub);
         {
            nir_def *flat = nir_load_var(&ub, flat_var);
            nir_break_if(&ub, nir_uge(&ub, flat, grid.slots));

            nir_def *launch_id = launch_grid_id(&ub, &grid, flat);
            nir_store_var(&ub, v->launch_id, launch_id, 0x7);
            nir_push_if(&ub, launch_grid_holds(&ub, &grid, launch_id));

            /* Initialize RayGen root frame at stack_ptr = KK_RT_WORKER_HEADER_SIZE
             * and clear per-iteration state so no dispatch_loop PHI starts undef. */
            nir_def *root_sp = nir_imm_int(&ub, KK_RT_WORKER_HEADER_SIZE);
            if (!ctx.inline_calls)
               nir_store_global(&ub, nir_imm_ivec4(&ub, 0, 0, 0, 0),
                                frame_addr(&ub, v, root_sp, KK_RT_FRAME_RETURN_ID_OFF),
                                .align_mul = 16, .write_mask = 0xf);

            nir_def *z32 = nir_imm_int(&ub, 0);
            nir_def *z64 = nir_imm_int64(&ub, 0);
            nir_def *zf32 = nir_imm_float(&ub, 0.0f);
            nir_def *zvec3 = nir_imm_vec3(&ub, 0.0f, 0.0f, 0.0f);
            nir_def *bfalse = nir_imm_false(&ub);

            nir_store_var(&ub, v->stack_ptr, root_sp, 0x1);
            nir_store_var(&ub, v->recursion_depth, z32, 0x1);
            nir_store_var(&ub, v->shader_record_ptr, rg_sbt.record_ptr, 0x1);
            nir_store_var(&ub, v->payload_abs_offset, z32, 0x1);
            nir_store_var(&ub, v->call_resume_id, z32, 0x1);
            nir_store_var(&ub, v->call_payload, z32, 0x1);
            nir_store_var(&ub, v->accel_struct, z64, 0x1);
            nir_store_var(&ub, v->sbt_offsets, z64, 0x1);
            nir_store_var(&ub, v->flags, z32, 0x1);
            nir_store_var(&ub, v->cull_mask, z32, 0x1);
            nir_store_var(&ub, v->sbt_offset, z32, 0x1);
            nir_store_var(&ub, v->sbt_stride, z32, 0x1);
            nir_store_var(&ub, v->miss_index, z32, 0x1);
            nir_store_var(&ub, v->origin, zvec3, 0x7);
            nir_store_var(&ub, v->tmin, zf32, 0x1);
            nir_store_var(&ub, v->direction, zvec3, 0x7);
            nir_store_var(&ub, v->ray_tmax, zf32, 0x1);
            nir_store_var(&ub, v->hit_tmax, zf32, 0x1);
            nir_store_var(&ub, v->hit_kind, z32, 0x1);
            nir_store_var(&ub, v->comm_hit_kind, z32, 0x1);
            nir_store_var(&ub, v->instance_id, z32, 0x1);
            nir_store_var(&ub, v->instance_custom_index, z32, 0x1);
            nir_store_var(&ub, v->geometry_index, z32, 0x1);
            nir_store_var(&ub, v->primitive_index, z32, 0x1);
            if (ctx.uses_otw) {
               for (unsigned c = 0; c < 4; c++)
                  nir_store_var(&ub, v->otw[c], zvec3, 0x7);
            }
            if (ctx.uses_wto) {
               for (unsigned c = 0; c < 4; c++)
                  nir_store_var(&ub, v->wto[c], zvec3, 0x7);
            }
            if (ctx.uses_obj_ray) {
               nir_store_var(&ub, v->obj_origin, zvec3, 0x7);
               nir_store_var(&ub, v->obj_direction, zvec3, 0x7);
            }
            if (ctx.uses_pos_fetch) {
               for (unsigned c = 0; c < 3; c++)
                  nir_store_var(&ub, v->tri_verts[c], zvec3, 0x7);
            }
            nir_store_var(&ub, v->ahit_accept, bfalse, 0x1);
            nir_store_var(&ub, v->ahit_terminate, bfalse, 0x1);
            nir_store_var(&ub, v->isec_terminated, bfalse, 0x1);
            nir_store_var(&ub, v->isec_cand_opaque, bfalse, 0x1);
            nir_store_var(&ub, v->isec_anyhit_id, z32, 0x1);
            nir_store_var(&ub, v->shader_id, rg_sbt.general_or_chit_id, 0x1);

            /* Switch-dispatch loop: RayGen -> Traversal/Callable -> Resume -> 0. */
            if (ctx.inline_calls) {
               emit_switch_dispatch(&ub, rg_sbt.general_or_chit_id,
                                    &ctx.main_cases);
            } else {
               nir_store_var(&ub, steps_var, z32, 0x1);
               if (part) {
                  nir_push_if(&ub, nir_load_var(&ub, resume_var));
                  nir_store_var(&ub, resume_var, bfalse, 0x1);
                  nir_store_var(&ub, steps_var, nir_channel(&ub, was, 2), 0x1);
                  move_saved_vars(&ub, v, saved, false);
                  if (part == KK_RT_PART_HEAD) {
                     /* Every other kernel had its turn since, and none has the
                      * shader: it returns, as in emit_rt_return below. */
                     nir_push_if(&ub, nir_ieq_imm(&ub, nir_channel(&ub, was, 0),
                                                  KK_RT_SAVED_BY_HEAD));
                     emit_rt_return(&ub, v);
                     nir_store_var(&ub, v->call_frame_size, z32, 0x1);
                     emit_transfer(&ub, v);
                     nir_pop_if(&ub, NULL);
                  }
                  nir_pop_if(&ub, NULL);
               }
               nir_loop *dispatch_loop = nir_push_loop(&ub);
               {
                  nir_def *sid = nir_load_var(&ub, v->shader_id);
                  nir_break_if(&ub, nir_ieq_imm(&ub, sid, KK_RT_SHADER_ID_NONE));
                  nir_def *steps = nir_load_var(&ub, steps_var);
                  nir_def *over = nir_uge(&ub, steps, max_steps);
                  nir_store_var(&ub, over_var, over, 0x1);
                  nir_break_if(&ub, over);
                  nir_store_var(&ub, steps_var, nir_iadd_imm(&ub, steps, 1), 0x1);
                  /* An ID that no shader has returns */
                  emit_rt_return(&ub, v);
                  nir_store_var(&ub, v->call_frame_size, z32, 0x1);
                  if (part)
                     nir_store_var(&ub, missing_var, nir_imm_true(&ub), 0x1);
                  emit_switch_dispatch_or(&ub, sid, &ctx.main_cases, missing_var);
                  if (part) {
                     nir_def *missing = nir_load_var(&ub, missing_var);
                     nir_push_if(&ub, missing);
                     nir_store_var(&ub, v->shader_id, sid, 0x1);
                     nir_store_var(&ub, steps_var, steps, 0x1);
                     nir_store_var(&ub, waits_var, missing, 0x1);
                     nir_jump(&ub, nir_jump_break);
                     nir_pop_if(&ub, NULL);
                     nir_store_var(&ub, ran_var, nir_imm_true(&ub), 0x1);
                  }
                  emit_transfer(&ub, v);
               }
               nir_pop_loop(&ub, dispatch_loop);
            }
            nir_pop_if(&ub, NULL);

            /* A thread of its own for each slot of the launch */
            if (ctx.inline_calls) {
               nir_jump(&ub, nir_jump_break);
            } else {
               nir_break_if(&ub, nir_load_var(&ub, over_var));
               if (part)
                  nir_break_if(&ub, nir_load_var(&ub, waits_var));
               nir_store_var(&ub, flat_var, nir_iadd(&ub, flat, stride), 0x1);
            }
         }
         nir_pop_loop(&ub, grid_loop);

         if (part) {
            const bool head = part == KK_RT_PART_HEAD;
            nir_def *before = nir_channel(&ub, was, 3);
            nir_def *zero = nir_imm_int(&ub, 0);
            /* A hit kernel without the shader leaves all as it is: another one
             * has it, or the head has to see that none has. */
            nir_def *leaves =
               nir_iand(&ub, nir_load_var(&ub, waits_var),
                        nir_inot(&ub, nir_load_var(&ub, ran_var)));
            if (!head)
               nir_push_if(&ub, nir_inot(&ub, leaves));
            nir_push_if(&ub, nir_load_var(&ub, waits_var));
            nir_def *rounds =
               head ? nir_bcsel(&ub, again, nir_iadd_imm(&ub, before, 1), zero)
                    : before;
            nir_store_global(
               &ub,
               nir_vec4(&ub,
                        nir_imm_int(&ub, head ? KK_RT_SAVED_BY_HEAD
                                              : KK_RT_SAVED_BY_HITS),
                        nir_load_var(&ub, flat_var),
                        nir_load_var(&ub, steps_var), rounds),
               saved, .align_mul = 16, .write_mask = 0xf);
            move_saved_vars(&ub, v, saved, true);
            if (head) {
               /* Every thread that waits writes the same: the next round. */
               nir_def *next = nir_bcsel(
                  &ub, again,
                  nir_iadd_imm(&ub, nir_umod_imm(&ub, before, KK_RT_ROUNDS), 1),
                  zero);
               nir_def *commands = load_rt_param(
                  &ub, 1, 64,
                  offsetof(struct kk_rt_dispatch_params, rounds_addr), 8);
               nir_def *one = nir_imm_int(&ub, 1);
               nir_store_global(
                  &ub, nir_vec3(&ub, num_wg_x, one, one),
                  nir_iadd(&ub, commands,
                           nir_u2u64(&ub, nir_imul_imm(&ub, next, 12))),
                  .align_mul = 4, .write_mask = 0x7);
            }
            nir_push_else(&ub, NULL);
            nir_store_global(&ub, nir_imm_int(&ub, KK_RT_SAVED_NOTHING), saved,
                             .align_mul = 16, .write_mask = 0x1);
            nir_pop_if(&ub, NULL);
            if (!head)
               nir_pop_if(&ub, NULL);
         }

         if (!ctx.inline_calls) {
            /* For kk_rt_report_bound */
            nir_def *report = load_rt_param(
               &ub, 1, 64, offsetof(struct kk_rt_dispatch_params, report_addr), 8);
            nir_push_if(&ub, nir_iand(&ub, nir_load_var(&ub, over_var),
                                      nir_ine_imm(&ub, report, 0)));
            nir_store_global(&ub, nir_imm_int(&ub, 1), report, .align_mul = 4,
                             .write_mask = 0x1);
            nir_pop_if(&ub, NULL);
         }
      }
      nir_pop_if(&ub, NULL);
   }
   nir_pop_if(&ub, NULL);

   /* Flatten all helper functions and returns into a single entrypoint for AIR. */
   NIR_PASS(_, ctx.uber, nir_lower_returns);
   NIR_PASS(_, ctx.uber, nir_inline_functions);
   nir_remove_non_entrypoints(ctx.uber);
   const uint32_t raw_instrs = count_instrs(ctx.uber);
   if (ctx.inline_calls && raw_instrs > KK_RT_INLINE_MAX_INSTRS) {
      uber_ctx_finish(&ctx);
      ralloc_free(tmp_ctx);
      ralloc_free(ctx.uber);
      return VK_SUCCESS;
   }
   NIR_PASS(_, ctx.uber, nir_lower_continue_constructs);
   NIR_PASS(_, ctx.uber, nir_lower_global_vars_to_local);
   NIR_PASS(_, ctx.uber, nir_lower_returns);

   const nir_lower_compute_system_values_options csv_opts = {0};
   NIR_PASS(_, ctx.uber, nir_lower_compute_system_values, &csv_opts);

   optimize_uber_nir(ctx.uber);
   nir_rematerialize_derefs_in_use_blocks_impl(nir_shader_get_entrypoint(ctx.uber));
   NIR_PASS(_, ctx.uber, nir_remove_dead_derefs);
   NIR_PASS(_, ctx.uber, nir_remove_dead_variables,
            nir_var_shader_temp | nir_var_function_temp, NULL);

   ctx.uber->scratch_size = ctx.inline_calls ? ctx.inline_stack_size : 0;
   ctx.uber->info.shared_size = 0;
   nir_shader_gather_info(ctx.uber, nir_shader_get_entrypoint(ctx.uber));
   nir_validate_shader(ctx.uber, "after kk_rt_build_uber_shader");

   if (debug_get_option_rt_stats())
      mesa_logi("kk: ray tracing %s of %u stages, depth %u: %s, %u levels, "
                "%u instructions, %u optimized, stack %u",
                part == KK_RT_PART_HEAD   ? "head"
                : part == KK_RT_PART_HITS ? "hit kernel"
                                          : "pipeline",
                pipeline->stage_count, pipeline->max_recursion_depth,
                ctx.inline_calls ? "inlined" : "with a stack",
                ctx.inline_calls ? ctx.inline_levels : 0, raw_instrs,
                count_instrs(ctx.uber),
                ctx.inline_calls ? ctx.inline_stack_size
                                 : pipeline->default_stack_size);

   uber_ctx_finish(&ctx);
   ralloc_free(tmp_ctx);

   *uber_out = ctx.uber;
   return VK_SUCCESS;
}

static nir_def *
load_u64_align4(nir_builder *b, nir_def *addr, unsigned offset)
{
   return nir_pack_64_2x32(b, nir_load_global(b, 2, 32,
                                              nir_iadd_imm(b, addr, offset),
                                              .align_mul = 4));
}

/* Copies the shader binding tables a VkTraceRaysIndirectCommand2KHR names to
 * the parameters of the dispatch. */
static void
copy_indirect_tables(nir_builder *b, nir_def *tables_addr, nir_def *params_addr)
{
   static const struct {
      uint16_t addr, size, stride, region;
   } tables[] = {
#define TABLE(name, NAME, STRIDE)                                              \
   {offsetof(VkTraceRaysIndirectCommand2KHR, name##Address),                   \
    offsetof(VkTraceRaysIndirectCommand2KHR, name##Size),                      \
    offsetof(VkTraceRaysIndirectCommand2KHR, name##STRIDE),                    \
    offsetof(struct kk_rt_dispatch_params, NAME)}
      /* One record: its stride is its size. */
      TABLE(raygenShaderRecord, raygen, Size),
      TABLE(missShaderBindingTable, miss, Stride),
      TABLE(hitShaderBindingTable, hit, Stride),
      TABLE(callableShaderBindingTable, callable, Stride),
#undef TABLE
   };

   for (unsigned i = 0; i < ARRAY_SIZE(tables); i++) {
      nir_def *addr = load_u64_align4(b, tables_addr, tables[i].addr);
      nir_def *size = load_u64_align4(b, tables_addr, tables[i].size);
      nir_def *stride = load_u64_align4(b, tables_addr, tables[i].stride);
      nir_def *region = nir_iadd_imm(b, params_addr, tables[i].region);
      nir_store_global(
         b, addr,
         nir_iadd_imm(b, region, offsetof(struct kk_rt_sbt_region, addr)),
         .align_mul = 8);
      nir_store_global(
         b, stride,
         nir_iadd_imm(b, region, offsetof(struct kk_rt_sbt_region, stride)),
         .align_mul = 8);
      nir_store_global(
         b, size,
         nir_iadd_imm(b, region, offsetof(struct kk_rt_sbt_region, size)),
         .align_mul = 8);
   }
}

/* 1-thread compute kernel that converts VkTraceRaysIndirectCommandKHR
 * {width, height, depth} (plus optional conditional rendering predicate) into
 * a bounded Metal indirect threadgroup count {groups_x, 1, 1} or {0, 0, 0}. */
/* Looks at the ray generation shader's record and gives the launch to the one
 * kernel that was made for it, if that is among the tries. Returns the command
 * for the kernel of all shaders. A launch of nothing has no record that may be
 * read, and one whose record is none of ours runs nothing (emit_sbt_lookup). */
static nir_def *
choose_kernel(nir_builder *b, nir_def *root, nir_def *tables_addr,
              nir_def *out_addr, nir_def *command)
{
   static_assert(offsetof(VkTraceRaysIndirectCommand2KHR,
                          raygenShaderRecordAddress) == 0 &&
                    offsetof(VkTraceRaysIndirectCommand2KHR,
                             raygenShaderRecordSize) == 8,
                 "read below");
   static_assert(offsetof(struct kk_rt_group_handle, magic) == 0 &&
                    offsetof(struct kk_rt_group_handle, general_or_chit_id) == 4,
                 "read below");
#define ARG(member, bits)                                                      \
   nir_load_global_constant(                                                   \
      b, 1, bits,                                                              \
      nir_iadd_imm(b, root,                                                    \
                   offsetof(struct kk_rt_indirect_prep_args, member)),         \
      .align_mul = bits / 8)
   nir_def *given = ARG(record_addr, 64);
   nir_def *nobody = nir_imm_int(b, 0);
   nir_def *nowhere = nir_imm_int64(b, 0);
   nir_push_if(b, nir_ine_imm(b, nir_channel(b, command, 0), 0));
   nir_push_if(b, nir_ine_imm(b, tables_addr, 0));
   /* A command may stand at any multiple of 4. */
   nir_def *from_table = nir_bcsel(
      b, nir_uge_imm(b, load_u64_align4(b, tables_addr, 8), KK_RT_HANDLE_SIZE),
      load_u64_align4(b, tables_addr, 0), nowhere);
   nir_pop_if(b, NULL);
   nir_def *record = nir_if_phi(b, from_table, given);

   nir_push_if(b, nir_ine_imm(b, record, 0));
   nir_def *head = nir_load_global(b, 2, 32, record, .align_mul = 16);
   /* The memory may hold anything, also an ID that no shader has: ~0 says to
    * the driver that nothing runs. */
   nir_def *found = nir_bcsel(
      b,
      nir_iand(b, nir_ieq_imm(b, nir_channel(b, head, 0), KK_RT_HANDLE_MAGIC),
               nir_ult_imm(b, nir_channel(b, head, 1), KK_RT_SHADER_ID_END)),
      nir_channel(b, head, 1), nobody);
   nir_pop_if(b, NULL);
   nir_def *found_or_none = nir_if_phi(b, found, nobody);
   nir_pop_if(b, NULL);
   nir_def *id = nir_if_phi(b, found_or_none, nobody);

   nir_def *none = nir_imm_zero(b, 3, 32);
   nir_def *left = nir_ine_imm(b, id, 0);
   nir_def *left_any = left;
   command = nir_bcsel(b, left, command, none);
   for (uint32_t i = 0; i < KK_RT_TRIES; i++) {
      nir_def *hit = nir_iand(b, left, nir_ieq(b, id, ARG(tries[i], 32)));
      nir_store_global(
         b, nir_bcsel(b, hit, command, none),
         nir_iadd_imm(b, out_addr,
                      (1u + i) * sizeof(VkDispatchIndirectCommand)),
         .align_mul = 4, .write_mask = 0x7);
      command = nir_bcsel(b, hit, none, command);
      left = nir_iand(b, left, nir_inot(b, hit));
   }

   /* For kk_rt_split_heed */
   nir_def *seen = ARG(seen_addr, 64);
   nir_push_if(b, nir_iand(b, nir_ine_imm(b, seen, 0), left_any));
   nir_store_global(
      b, id,
      nir_iadd(b, seen,
               nir_u2u64(b, nir_imul_imm(
                               b, nir_iand_imm(b, id, KK_RT_SEEN_IDS - 1u), 4))),
      .align_mul = 4, .write_mask = 0x1);
   nir_pop_if(b, NULL);

   /* For kk_rt_cut_close */
   nir_def *answer = ARG(found_addr, 64);
   nir_push_if(b, nir_ine_imm(b, answer, 0));
   nir_store_global(b,
                    nir_bcsel(b, nir_ieq_imm(b, id, 0),
                              nir_imm_int(b, -1), id),
                    answer, .align_mul = 4, .write_mask = 0x1);
   nir_pop_if(b, NULL);
#undef ARG
   return command;
}

nir_shader *
kk_rt_build_indirect_prep_nir(bool choose)
{
   nir_builder b_ = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &kk_nir_options, "kk_rt_indirect_prep");
   nir_builder *b = &b_;
   /* It runs one thread. But it also stands in for a launch of nothing, whose
    * empty command has groups of this size (kk_rt_cut::idle). */
   b->shader->info.workgroup_size[0] = choose ? KK_RT_LOCAL_SIZE : 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;
   b->shader->info.io_lowered = true;

   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *dims_addr = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, indirect_dims_addr)),
      .align_mul = 8);
   nir_def *out_addr = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, dispatch_out_addr)),
      .align_mul = 8);
   nir_def *cond_addr = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, cond_addr)),
      .align_mul = 8);
   nir_def *max_groups = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, max_groups)),
      .align_mul = 4);
   nir_def *local_size = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, local_size)),
      .align_mul = 4);
   nir_def *cond_enabled = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, cond_enabled)),
      .align_mul = 4);
   nir_def *cond_inverted = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, cond_inverted)),
      .align_mul = 4);

   nir_def *always_true = nir_imm_true(b);
   nir_def *cond_pass = always_true;
   nir_push_if(b, nir_ine_imm(b, cond_enabled, 0));
   {
      nir_def *cval = nir_load_global(b, 1, 32, cond_addr, .align_mul = 4);
      nir_def *nz = nir_ine_imm(b, cval, 0);
      cond_pass = nir_bcsel(b, nir_ine_imm(b, cond_inverted, 0),
                            nir_inot(b, nz), nz);
   }
   nir_push_else(b, NULL);
   nir_pop_if(b, NULL);
   nir_def *run = nir_if_phi(b, cond_pass, always_true);

   nir_def *dims = nir_load_global(b, 3, 32, dims_addr, .align_mul = 4);
   nir_def *w = nir_channel(b, dims, 0);
   nir_def *h = nir_channel(b, dims, 1);
   nir_def *d = nir_channel(b, dims, 2);
   nir_def *any_zero = nir_ior(
      b, nir_ieq_imm(b, w, 0),
      nir_ior(b, nir_ieq_imm(b, h, 0), nir_ieq_imm(b, d, 0)));

   nir_def *ls64 = nir_u2u64(b, nir_umax(b, local_size, nir_imm_int(b, 1)));
   nir_def *mg64 = nir_u2u64(b, max_groups);
   nir_def *max_workers64 = nir_imul(b, mg64, ls64);

   /* Saturate intermediate product against max_workers64 so 64-bit math can
    * never overflow even if w, h, d are near UINT32_MAX. */
   nir_def *wh64 = nir_umin(b, nir_imul(b, nir_u2u64(b, w), nir_u2u64(b, h)),
                            max_workers64);
   nir_def *total64 = nir_umin(b, nir_imul(b, wh64, nir_u2u64(b, d)),
                               max_workers64);
   nir_def *groups64 =
      nir_udiv(b, nir_iadd(b, total64, nir_iadd_imm(b, ls64, -1)), ls64);

   /* An inlined pipeline runs a thread for each slot of the grid. */
   nir_def *per_slot = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, thread_per_slot)),
      .align_mul = 4);
   const struct launch_grid grid = build_launch_grid(b, dims);
   groups64 = nir_bcsel(
      b, nir_ine_imm(b, per_slot, 0),
      nir_u2u64(b, nir_udiv(b, nir_iadd(b, grid.slots, nir_iadd_imm(b, local_size, -1)),
                            local_size)),
      groups64);
   nir_def *groups_x = nir_bcsel(
      b, nir_iand(b, run, nir_inot(b, any_zero)),
      nir_u2u32(b, nir_umin(b, groups64, mg64)), nir_imm_int(b, 0));
   nir_def *yz = nir_bcsel(b, nir_ine_imm(b, groups_x, 0),
                           nir_imm_int(b, 1), nir_imm_int(b, 0));

   nir_def *command = nir_vec3(b, groups_x, yz, yz);

   nir_def *tables_addr = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, root, offsetof(struct kk_rt_indirect_prep_args, tables_addr)),
      .align_mul = 8);
   nir_push_if(b, nir_ine_imm(b, tables_addr, 0));
   {
      nir_def *params_addr = nir_load_global_constant(
         b, 1, 64,
         nir_iadd_imm(b, root,
                      offsetof(struct kk_rt_indirect_prep_args, params_out_addr)),
         .align_mul = 8);
      copy_indirect_tables(b, tables_addr, params_addr);
   }
   nir_pop_if(b, NULL);

   if (choose)
      command = choose_kernel(b, root, tables_addr, out_addr, command);
   nir_store_global(b, command, out_addr, .align_mul = 4, .write_mask = 0x7);

   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
   nir_shader_gather_info(b->shader, nir_shader_get_entrypoint(b->shader));
   nir_validate_shader(b->shader, "after kk_rt_build_indirect_prep_nir");
   return b->shader;
}
