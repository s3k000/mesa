/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * The back end for a guest with no Metal compiler: the NIR the driver's
 * lowering leaves goes to src/air, which writes a Metal library of one
 * function. In place of nir_to_msl, with -Dkosmickrisp-bridge=pvg.
 *
 * src/air takes NIR whose inputs and outputs are variables and whose
 * bindings are slots. KosmicKrisp's is lowered further: its inputs and
 * outputs are intrinsics, and everything is reached through memory from the
 * buffers at the argument table's indices. So this file puts the variables
 * back, turns what only nir_to_msl knows into plain loads, and tells src/air
 * which buffer slots the function has.
 */

#include "kk_air.h"

#include "kk_cmd_buffer.h"
#include "kk_debug.h"

#include "nir_to_air.h"

#include "nir.h"
#include "nir_builder.h"
#include "util/format/u_format.h"
#include "util/ralloc.h"
#include "util/u_debug.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The interpolation of each input location, from the barycentrics its load
 * named. */
struct kk_air_state {
   uint8_t interpolation[VARYING_SLOT_MAX];
   bool centroid[VARYING_SLOT_MAX];
   bool sample[VARYING_SLOT_MAX];
   bool interpolated[VARYING_SLOT_MAX];
   bool per_primitive[VARYING_SLOT_MAX];
   /* Read at an offset or at a sample by its number somewhere: every read
    * of the location is left a load_interpolated_input, which src/air
    * writes as a call on Metal's interpolant<T, P>. */
   bool interpolant[VARYING_SLOT_MAX];
   bool uses_slot[3];
   bool interlock;
   const char *error;
};

static nir_def *
global_load(nir_builder *b, nir_intrinsic_instr *intr, nir_def *address,
            unsigned align)
{
   return nir_load_global_constant(b, intr->def.num_components,
                                   intr->def.bit_size, address,
                                   .align_mul = align, .align_offset = 0);
}

/* One of the constant data's values at a place a load may name. */
static nir_def *
constant_at(nir_builder *b, nir_shader *nir, unsigned offset,
            unsigned components, unsigned bit_size)
{
   nir_const_value values[NIR_MAX_VEC_COMPONENTS];
   const uint8_t *data = nir->constant_data;
   for (unsigned i = 0; i < components; i++) {
      uint64_t word = 0;
      unsigned at = offset + i * bit_size / 8;
      if (at + bit_size / 8 <= nir->constant_data_size)
         memcpy(&word, data + at, bit_size / 8);
      values[i] = nir_const_value_for_uint(word, bit_size);
   }
   return nir_build_imm(b, components, bit_size, values);
}

/* KK_AIR_CONSTANTS=0: the switch back, read once. */
bool
kk_air_constants_as_array(void)
{
   static int array = -1;
   if (array < 0) {
      const char *env = getenv("KK_AIR_CONSTANTS");
      array = !(env && !strcmp(env, "0"));
   }
   return array;
}

DEBUG_GET_ONCE_BOOL_OPTION(atomic64_locks, "KK_KOSM_ATOMIC64_LOCKS", false)
DEBUG_GET_ONCE_BOOL_OPTION(r64_images, "KK_KOSM_R64_IMAGE", false)
DEBUG_GET_ONCE_BOOL_OPTION(sparse_r64_images, "KK_KOSM_SPARSE_R64", false)
DEBUG_GET_ONCE_BOOL_OPTION(sparse_r64_residency, "KK_KOSM_SPARSE_R64_RESIDENCY", false)
DEBUG_GET_ONCE_BOOL_OPTION(rate_probe, "KK_KOSM_TEST_PRIMITIVE_RATE", false)

bool
kk_air_rate_probe(void)
{
   return debug_get_option_rate_probe();
}

bool
kk_air_r64_images(void)
{
   return debug_get_option_r64_images() && kk_air_atomic64_lock_bytes() != 0;
}

bool
kk_air_sparse_r64_images(void)
{
   return debug_get_option_sparse_r64_images() && kk_air_r64_images();
}

bool
kk_air_sparse_r64_residency(void)
{
   return debug_get_option_sparse_r64_residency() && kk_air_sparse_r64_images();
}

uint32_t
kk_air_atomic64_lock_bytes(void)
{
   return debug_get_option_atomic64_locks()
             ? AIR_ATOMIC64_LOCK_COUNT * sizeof(uint32_t)
             : 0;
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct kk_air_state *state = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_instance_id: {
      /* kk_shader.c's msl_nir_lower_instance_id leaves load_instance_id
       * meaning nir_to_msl's [[instance_id]], which has the base instance
       * in it, and subtracts the base where NIR's number is wanted. src/air
       * takes NIR's, without the base, and subtracts it itself: the base
       * would be taken away twice. */
      if (b->shader->info.stage != MESA_SHADER_VERTEX)
         return false;
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *metal = nir_iadd(b, &intr->def, nir_load_base_instance(b));
      nir_def_rewrite_uses_after(&intr->def, metal);
      return true;
   }
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_constant_bounded: {
      /* The bound is robustness's; the address is the base plus the
       * offset. TODO: the bound. */
      nir_def *address =
         nir_iadd(b, intr->src[0].ssa, nir_u2u64(b, intr->src[1].ssa));
      nir_def_replace(&intr->def,
                      global_load(b, intr, address, nir_intrinsic_align(intr)));
      return true;
   }
   case nir_intrinsic_load_constant_agx: {
      /* (constant format_type *)base + index, read as the value's type, as
       * nir_to_msl writes it. */
      enum pipe_format format = nir_intrinsic_format(intr);
      unsigned element = util_format_get_blocksize(format);
      nir_def *offset = nir_imul_imm(b, intr->src[1].ssa, element);
      nir_def *address = nir_iadd(b, intr->src[0].ssa, nir_u2u64(b, offset));
      nir_def_replace(&intr->def, global_load(b, intr, address, element));
      return true;
   }
   case nir_intrinsic_load_constant: {
      /* The shader's constant data. A load at a place known here is the
       * value itself. One at a place the shader computes is left to src/air,
       * which puts the data in the module as an array and reads it there
       * (constant_pointer in nir_to_air.c). KK_AIR_CONSTANTS=0 gives the way
       * of before that: each place the load may name, as a choice among
       * immediates, and a refusal past 256 places. */
      if (!nir_src_is_const(intr->src[0]) && kk_air_constants_as_array())
         return false;
      unsigned bytes = intr->def.num_components * intr->def.bit_size / 8;
      unsigned align = MAX2(nir_intrinsic_align_mul(intr), 1);
      unsigned base = nir_intrinsic_base(intr);
      unsigned range = nir_intrinsic_range(intr);
      nir_def *offset = intr->src[0].ssa;
      nir_def *value;
      if (nir_src_is_const(intr->src[0])) {
         value = constant_at(b, b->shader, base + nir_src_as_uint(intr->src[0]),
                             intr->def.num_components, intr->def.bit_size);
      } else {
         if (range / align > 256) {
            state->error = "constant data that is too long to choose from";
            return false;
         }
         value = nir_undef(b, intr->def.num_components, intr->def.bit_size);
         for (unsigned at = 0; at + bytes <= range; at += align) {
            value = nir_bcsel(b, nir_ieq_imm(b, offset, at),
                              constant_at(b, b->shader, base + at,
                                          intr->def.num_components,
                                          intr->def.bit_size),
                              value);
         }
      }
      nir_def_replace(&intr->def, value);
      return true;
   }
   case nir_intrinsic_load_per_primitive_input: {
      if (b->shader->info.stage != MESA_SHADER_FRAGMENT)
         return false;
      nir_io_semantics io = nir_intrinsic_io_semantics(intr);
      unsigned first = 0, slots = MAX2(io.num_slots, 1);
      if (nir_src_is_const(intr->src[0])) {
         first = nir_src_as_uint(intr->src[0]);
         slots = first + 1;
      }
      for (unsigned s = first; s < slots; s++) {
         if (io.location + s < VARYING_SLOT_MAX)
            state->per_primitive[io.location + s] = true;
      }
      /* Metal passes a primitive attribute directly as a flat fragment input,
       * using a distinct user(prim_locnN) name so per-primitive and per-vertex
       * fragment shaders never alias in Metal's pipeline compiler/archive. */
      nir_def *value = nir_load_input(
         b, intr->def.num_components, intr->def.bit_size, intr->src[0].ssa,
         .base = nir_intrinsic_base(intr), .component = nir_intrinsic_component(intr),
         .dest_type = nir_intrinsic_dest_type(intr), .io_semantics = io);
      nir_def_replace(&intr->def, value);
      return true;
   }
   case nir_intrinsic_load_interpolated_input: {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      nir_io_semantics io = nir_intrinsic_io_semantics(intr);
      if (bary == NULL || io.location >= VARYING_SLOT_MAX) {
         state->error = "an input interpolated with no barycentrics";
         return false;
      }
      switch (bary->intrinsic) {
      case nir_intrinsic_load_barycentric_pixel:
         break;
      case nir_intrinsic_load_barycentric_centroid:
         state->centroid[io.location] = true;
         break;
      case nir_intrinsic_load_barycentric_sample:
         state->sample[io.location] = true;
         break;
      case nir_intrinsic_load_barycentric_at_offset:
      case nir_intrinsic_load_barycentric_at_sample:
         break;
      default:
         state->error = "an input interpolated with barycentrics of another "
                        "kind";
         return false;
      }
      state->interpolation[io.location] = nir_intrinsic_interp_mode(bary);
      state->interpolated[io.location] = true;
      if (state->interpolant[io.location])
         return false;
      nir_def *value = nir_load_input(
         b, intr->def.num_components, intr->def.bit_size, intr->src[1].ssa,
         .base = nir_intrinsic_base(intr),
         .component = nir_intrinsic_component(intr),
         .dest_type = nir_intrinsic_dest_type(intr), .io_semantics = io);
      nir_def_replace(&intr->def, value);
      return true;
   }
   case nir_intrinsic_load_buffer_ptr_kk:
      if (nir_intrinsic_binding(intr) < 3)
         state->uses_slot[nir_intrinsic_binding(intr)] = true;
      return false;
   case nir_intrinsic_load_per_draw_ptr_kk:
      state->uses_slot[2] = true;
      return false;
   case nir_intrinsic_load_sampler_handle_kk:
      state->uses_slot[1] = true;
      return false;
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
      state->interlock = true;
      return false;
   case nir_intrinsic_store_clip_distance_kk: {
      unsigned base = nir_intrinsic_base(intr);
      struct nir_io_semantics io = {
         .location = VARYING_SLOT_CLIP_DIST0 + base / 4,
         .num_slots = 1,
      };
      b->shader->info.clip_distance_array_size =
         MAX2(b->shader->info.clip_distance_array_size, base + 1);
      nir_store_output(b, intr->src[0].ssa, nir_imm_int(b, 0),
                       .write_mask = 1, .component = base % 4,
                       .src_type = nir_type_float32, .io_semantics = io);
      nir_instr_remove(&intr->instr);
      return true;
   }
   default:
      return false;
   }
}

/* The locations read at an offset or at a sample by its number. */
static bool
find_interpolants(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct kk_air_state *state = data;
   if (intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;
   nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
   nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   if (bary && io.location < VARYING_SLOT_MAX &&
       (bary->intrinsic == nir_intrinsic_load_barycentric_at_offset ||
        bary->intrinsic == nir_intrinsic_load_barycentric_at_sample)) {
      /* src/air takes the location as the load names it. */
      if (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]))
         state->error = "an input interpolated at an offset or a sample, "
                        "indexed by a variable";
      else
         state->interpolant[io.location] = true;
   }
   return false;
}

static const struct glsl_type *
io_type(nir_alu_type type, unsigned components)
{
   nir_alu_type base = nir_alu_type_get_base_type(type);
   unsigned bits = nir_alu_type_get_type_size(type);
   enum glsl_base_type glsl =
      base == nir_type_int    ? (bits == 16 ? GLSL_TYPE_INT16 : GLSL_TYPE_INT)
      : base == nir_type_uint ? (bits == 16 ? GLSL_TYPE_UINT16 : GLSL_TYPE_UINT)
      : base == nir_type_bool ? GLSL_TYPE_BOOL
                              : (bits == 16 ? GLSL_TYPE_FLOAT16 : GLSL_TYPE_FLOAT);
   return glsl_vector_type(glsl, components);
}

/* The variables src/air reads the interface from, one for each location
 * the intrinsics name. */
static void
add_io_variables(nir_shader *nir, struct kk_air_state *state)
{
   struct {
      unsigned components;
      nir_alu_type type;
      bool dual;
   } in[VARYING_SLOT_MAX] = {0}, out[FRAG_RESULT_MAX + VARYING_SLOT_MAX] = {0};

   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_input &&
             intr->intrinsic != nir_intrinsic_load_interpolated_input &&
             intr->intrinsic != nir_intrinsic_store_output)
            continue;
         nir_io_semantics io = nir_intrinsic_io_semantics(intr);
         bool input = intr->intrinsic != nir_intrinsic_store_output;
         unsigned components =
            nir_intrinsic_component(intr) +
            (input ? intr->def.num_components
                   : util_last_bit(nir_intrinsic_write_mask(intr)));
         nir_alu_type type = input ? nir_intrinsic_dest_type(intr)
                                   : nir_intrinsic_src_type(intr);
         /* num_slots is the size of the variable the load or store was
          * of, not what it reads or writes: poly's rasterization shader
          * stores gl_Position alone with num_slots 4, which made three
          * outputs (COL0, COL1, FOGC) that nothing wrote and that src/air
          * refuses. A constant offset names the one slot. */
         nir_src *offset = &intr->src[intr->intrinsic ==
                                            nir_intrinsic_load_input
                                         ? 0
                                         : 1];
         unsigned first = 0, slots = MAX2(io.num_slots, 1);
         if (nir_src_is_const(*offset)) {
            first = nir_src_as_uint(*offset);
            slots = first + 1;
         }
         for (unsigned s = first; s < slots; s++) {
            unsigned location = io.location + s;
            if (input && location < VARYING_SLOT_MAX) {
               in[location].components =
                  MAX2(in[location].components, MIN2(components, 4));
               in[location].type = type;
            } else if (!input && location < ARRAY_SIZE(out)) {
               out[location].components =
                  MAX2(out[location].components, MIN2(components, 4));
               out[location].type = type;
               out[location].dual |= io.dual_source_blend_index;
            }
         }
      }
   }

   for (unsigned location = 0; location < VARYING_SLOT_MAX; location++) {
      if (!in[location].components)
         continue;
      char name[32];
      snprintf(name, sizeof(name), "in%u", location);
      nir_variable *var =
         nir_variable_create(nir, nir_var_shader_in,
                             io_type(in[location].type, in[location].components),
                             name);
      var->data.location = location;
      var->data.driver_location = location;
      if (nir->info.stage == MESA_SHADER_FRAGMENT) {
         nir_alu_type base = nir_alu_type_get_base_type(in[location].type);
         bool integer = base == nir_type_int || base == nir_type_uint;
         var->data.interpolation = state->interpolated[location] && !integer
                                      ? state->interpolation[location]
                                      : INTERP_MODE_FLAT;
         var->data.centroid = state->centroid[location];
         var->data.sample = state->sample[location];
         var->data.per_primitive = state->per_primitive[location];
      }
   }
   if (out[VARYING_SLOT_CLIP_DIST1].components &&
       !out[VARYING_SLOT_CLIP_DIST0].components) {
      out[VARYING_SLOT_CLIP_DIST0].components = 1;
      out[VARYING_SLOT_CLIP_DIST0].type = nir_type_float32;
   }
   for (unsigned location = 0; location < ARRAY_SIZE(out); location++) {
      if (!out[location].components)
         continue;
      char name[32];
      snprintf(name, sizeof(name), "out%u", location);
      unsigned components = out[location].components;
      if (location == VARYING_SLOT_POS && nir->info.stage == MESA_SHADER_VERTEX)
         components = 4;
      nir_variable *var = nir_variable_create(
         nir, nir_var_shader_out, io_type(out[location].type, components), name);
      var->data.location = location;
      var->data.driver_location = location;
      var->data.index = out[location].dual;
   }
}

static void
add_buffer(struct air_shader_info *info, unsigned slot, unsigned size,
           const char *name)
{
   if (info->num_bindings == AIR_MAX_BINDINGS)
      return;
   struct air_binding *binding = &info->bindings[info->num_bindings++];
   memset(binding, 0, sizeof(*binding));
   binding->kind = AIR_BINDING_BUFFER;
   binding->set = UINT32_MAX;
   binding->binding = slot;
   binding->slot = slot;
   binding->count = 1;
   binding->size = size;
   snprintf(binding->type_name, sizeof(binding->type_name), "%s",
            slot == 1 ? "SamplerTable" : "Buffer");
   snprintf(binding->name, sizeof(binding->name), "%s", name);
}

bool
kk_compile_air(nir_shader *nir, struct msl_compile_data *data,
               uint32_t max_mesh_workgroups, bool ray_query)
{
   struct kk_air_state state = {0};
   struct air_shader_info *info = calloc(1, sizeof(*info));
   struct air_options options = {.function = "main_entrypoint",
                                 .max_mesh_workgroups = max_mesh_workgroups,
                                 .ray_query = ray_query};
   if (kk_air_atomic64_lock_bytes())
      options.atomic64_locks_offset =
         offsetof(struct kk_root_descriptor_table, atomic_locks);
   /* Defined by the guest once it populates the SBT directory pointer. */
#ifdef KK_QUERY_SBT_OFFSET
   options.query_sbt_offset = KK_QUERY_SBT_OFFSET;
#endif
   char *error = NULL;
   void *bitcode = NULL;
   size_t bitcode_size = 0;
   bool ok = false;

   if (info == NULL)
      return false;

   /* poly's lowering leaves a TCS a compute shader in all but its stage,
    * which nir_to_msl writes as a kernel; src/air takes it as one. */
   if (nir->info.stage == MESA_SHADER_TESS_CTRL) {
      nir->info.stage = MESA_SHADER_COMPUTE;
      memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      nir_shader_intrinsics_pass(nir, find_interpolants, nir_metadata_all,
                                 &state);
   if (!state.error)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_intrinsic,
               nir_metadata_control_flow, &state);
   if (state.error) {
      fprintf(stderr, "kk: air: %s\n", state.error);
      goto out;
   }
   /* Bindings are reached through memory: the variables are not bound. */
   nir_foreach_variable_with_modes_safe(var, nir,
                                        nir_var_mem_ubo | nir_var_mem_ssbo |
                                           nir_var_uniform | nir_var_image |
                                           nir_var_shader_in |
                                           nir_var_shader_out)
      exec_node_remove(&var->node);
   add_io_variables(nir, &state);

   if (KK_DEBUG(NIR)) {
      fprintf(stderr, "kk: NIR handed to src/air:\n");
      nir_print_shader(nir, stderr);
   }

   if (!air_lower_nir(nir, &options, info, &error)) {
      fprintf(stderr, "kk: air: %s\n", error ? error : "lowering failed");
      goto out;
   }
   if (info->uses_query_sbt && !options.query_sbt_offset) {
      fprintf(stderr, "kk: air: no instance SBT directory in the root table\n");
      goto out;
   }
   if (info->num_bindings) {
      fprintf(stderr, "kk: air: the shader still names %u bindings\n",
              info->num_bindings);
      goto out;
   }
   /* The argument table's buffers, as Metal's source declares them. */
   if (state.uses_slot[0] || info->uses_atomic64_locks || info->uses_query_sbt)
      add_buffer(info, 0, 8, "buf0");
   if (state.uses_slot[1])
      add_buffer(info, 1, 4096 * 8, "sampler_table");
   if (state.uses_slot[2])
      add_buffer(info, 2, 8, "per_draw");
   if (state.interlock) {
      add_buffer(info, 3, 4, "anchor");
      info->bindings[info->num_bindings - 1].written = true;
      info->bindings[info->num_bindings - 1].raster_order = true;
   }

   if (!nir_to_air(nir, &options, info, &bitcode, &bitcode_size, NULL,
                   &error)) {
      fprintf(stderr, "kk: air: %s\n", error ? error : "translation failed");
      goto out;
   }
   size_t size = 0;
   void *library = air_metallib(&options, info, bitcode, bitcode_size, &size);
   if (library == NULL || size == 0) {
      free(library);
      goto out;
   }
   data->code = ralloc_memdup(NULL, library, size);
   data->code_size = size;
   data->entrypoint_name = ralloc_strdup(NULL, info->function);
   free(library);
   if (KK_DEBUG(MSL)) {
      char *json = air_shader_info_json(info);
      fprintf(stderr, "kk: air: a library of %zu bytes, %zu of bitcode\n%s\n",
              size, bitcode_size, json ? json : "");
      free(json);
   }
   ok = true;

out:
   free(error);
   free(bitcode);
   free(info);
   return ok;
}
