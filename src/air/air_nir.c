/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * From the NIR that air_spirv_to_nir leaves to the NIR that nir_to_air
 * takes, and what the caller has to bind.
 *
 * What nir_to_air takes: one function in SSA form, vectors left whole, bools
 * of one bit. Inputs and outputs are load_input and store_output with the
 * outputs stored at the end. A constant buffer is read by load_ubo whose
 * first source is a constant: the number of its entry in
 * air_shader_info.bindings. A texture instruction has that number in
 * texture_index and its sampler's in sampler_index, and no deref.
 */

#include "air_private.h"

#include <math.h>

#include "nir_builder.h"
#include "nir_control_flow.h"
#include "nir_deref.h"
#include "compiler/spirv/spirv.h"
#include "util/memstream.h"
#include "util/u_dynarray.h"
#include "util/u_string.h"

const nir_shader_compiler_options air_nir_options = {
   .lower_fdph = true,
   /* SPIR-V's Fma is NIR's ffma_weak: kept, and written as air.fma, which
    * is what Apple's compiler writes for Metal's fma(). */
   .float_mul_add16 = nir_float_muladd_support_has_ffma | nir_float_muladd_support_keep_weak_ffma,
   .float_mul_add32 = nir_float_muladd_support_has_ffma | nir_float_muladd_support_keep_weak_ffma,
   .has_fsub = true,
   .has_isub = true,
   .lower_extract_word = true,
   .lower_extract_byte = true,
   .lower_insert_word = true,
   .lower_insert_byte = true,
   .lower_fmod = true,
   .discard_is_demote = true,
   .lower_device_index_to_zero = true,
   .lower_pack_64_2x32_split = true,
   .lower_unpack_64_2x32_split = true,
   .lower_pack_64_2x32 = true,
   .lower_pack_64_4x16 = true,
   .lower_pack_half_2x16 = true,
   .lower_pack_split = true,
   .lower_unpack_half_2x16 = true,
   .has_cs_global_id = true,
   .lower_fquantize2f16 = true,
   .lower_scmp = true,
   .lower_ifind_msb = true,
   .lower_ufind_msb = true,
   .lower_find_lsb = true,
   .has_uclz = true,
   .lower_mul_2x32_64 = true,
   .lower_hadd = true,
   .lower_fisnormal = true,
   .lower_bitfield_insert = true,
   .lower_bitfield_extract = true,
   .support_indirect_outputs = BITFIELD_BIT(MESA_SHADER_MESH),
   .lower_uadd_sat = true,
   .lower_usub_sat = true,
   .lower_iadd_sat = true,
   .lower_mul_high = true,
   .compact_arrays = true,
   /* Metal has no double. */
   .lower_doubles_options = (nir_lower_doubles_options)(~0),
};

void
air_type_name(char *out, size_t size, nir_alu_type base_type,
              unsigned bit_size, unsigned components)
{
   const char *base;
   switch (base_type) {
   case nir_type_float:
      base = bit_size == 16 ? "half" : "float";
      break;
   case nir_type_int:
      base = bit_size == 16 ? "short" : bit_size == 8 ? "char" : "int";
      break;
   case nir_type_bool:
      base = "bool";
      break;
   default:
      base = bit_size == 16 ? "ushort" : bit_size == 8 ? "uchar" : "uint";
      break;
   }
   if (components > 1)
      snprintf(out, size, "%s%u", base, components);
   else
      snprintf(out, size, "%s", base);
}

static nir_alu_type
base_type_of(const struct glsl_type *type)
{
   switch (glsl_get_base_type(type)) {
   case GLSL_TYPE_FLOAT:
   case GLSL_TYPE_FLOAT16:
   case GLSL_TYPE_DOUBLE:
      return nir_type_float;
   case GLSL_TYPE_INT:
   case GLSL_TYPE_INT8:
   case GLSL_TYPE_INT16:
   case GLSL_TYPE_INT64:
      return nir_type_int;
   case GLSL_TYPE_BOOL:
      return nir_type_bool;
   default:
      return nir_type_uint;
   }
}

void
air_gather_io(nir_shader *nir, nir_variable_mode mode,
              struct air_io_slot slots[AIR_IO_SLOTS])
{
   memset(slots, 0, AIR_IO_SLOTS * sizeof(slots[0]));

   nir_foreach_variable_with_modes(var, nir, mode) {
      const struct glsl_type *element = glsl_without_array_or_matrix(var->type);
      unsigned count = glsl_count_attribute_slots(var->type, false);
      if (glsl_type_is_struct_or_ifc(element))
         continue;

      for (unsigned i = 0; i < count; i++) {
         unsigned location = var->data.location + i;
         if (mode == nir_var_shader_out &&
             nir->info.stage == MESA_SHADER_FRAGMENT && var->data.index)
            location += AIR_DUAL_SOURCE;
         if (location >= AIR_IO_SLOTS)
            continue;
         struct air_io_slot *slot = &slots[location];
         unsigned components =
            var->data.location_frac + glsl_get_vector_elements(element);
         if (var->data.compact)
            components = MIN2(glsl_get_length(var->type) - 4 * i, 4);

         slot->used = true;
         slot->components = MAX2(slot->components, MIN2(components, 4));
         slot->base_type = base_type_of(element);
         slot->bit_size = glsl_get_bit_size(element);
         slot->interpolation = var->data.per_primitive ? INTERP_MODE_FLAT
                                                       : var->data.interpolation;
         slot->centroid = var->data.centroid;
         slot->sample = var->data.sample;
         slot->per_primitive |=
            var->data.per_primitive ||
            (mode == nir_var_shader_in &&
             nir->info.stage == MESA_SHADER_FRAGMENT && location < 64 &&
             (nir->info.per_primitive_inputs & BITFIELD64_BIT(location)));
         slot->name = var->name;
      }
   }
}

/*
 * Bindings.
 */

struct lower_state {
   struct air_shader_info *info;
   char *error;
   /* A storage buffer's length is asked for. */
   bool wants_sizes;
   nir_variable *query_flags;
   nir_variable *query_scenes;
   nir_variable *query_skip_boxes;
   struct util_dynarray skip_proceeds;
   uint32_t query_sbt_offset;
};

static void
fail(struct lower_state *state, const char *what)
{
   if (!state->error)
      state->error = strdup(what);
}

static int
find_binding(const struct air_shader_info *info, enum air_binding_kind kind,
             unsigned set, unsigned binding)
{
   for (unsigned i = 0; i < info->num_bindings; i++) {
      const struct air_binding *b = &info->bindings[i];
      if (b->kind == kind && b->set == set && b->binding == binding)
         return i;
   }
   return -1;
}

static struct air_binding *
add_binding(struct lower_state *state, enum air_binding_kind kind,
            unsigned set, unsigned binding)
{
   struct air_shader_info *info = state->info;
   int found = find_binding(info, kind, set, binding);
   if (found >= 0)
      return &info->bindings[found];
   if (info->num_bindings == AIR_MAX_BINDINGS) {
      fail(state, "too many bindings");
      return NULL;
   }
   struct air_binding *b = &info->bindings[info->num_bindings++];
   memset(b, 0, sizeof(*b));
   b->kind = kind;
   b->set = set;
   b->binding = binding;
   b->count = 1;
   return b;
}

static nir_variable *
find_block(nir_shader *nir, unsigned set, unsigned binding)
{
   nir_foreach_variable_with_modes(var, nir,
                                   nir_var_mem_ubo | nir_var_mem_ssbo) {
      if (var->data.descriptor_set == set && var->data.binding == binding)
         return var;
   }
   return NULL;
}

/* Lists a block's members, structs and arrays of structs taken apart. */
static void
add_members(struct air_binding *binding, const struct glsl_type *type,
            unsigned offset)
{
   if (binding->num_members == AIR_MAX_MEMBERS)
      return;

   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         int at = glsl_get_struct_field_offset(type, i);
         if (at >= 0)
            add_members(binding, glsl_get_struct_field(type, i), offset + at);
      }
      return;
   }

   const struct glsl_type *element = glsl_without_array(type);
   if (glsl_type_is_array(type) &&
       (glsl_type_is_struct_or_ifc(element) ||
        glsl_type_is_array(glsl_get_array_element(type)))) {
      unsigned stride = glsl_get_explicit_stride(type);
      unsigned count = glsl_get_length(type);
      for (unsigned i = 0; i < MIN2(MAX2(count, 1), 4); i++)
         add_members(binding, glsl_get_array_element(type),
                     offset + i * stride);
      return;
   }
   if (!glsl_type_is_vector_or_scalar(element) && !glsl_type_is_matrix(element))
      return;

   struct air_member *member = &binding->members[binding->num_members++];
   member->offset = offset;
   member->base_type = base_type_of(element);
   member->bit_size = glsl_get_bit_size(element);
   member->columns = glsl_get_matrix_columns(element);
   member->rows = glsl_get_vector_elements(element);
   member->matrix_stride =
      glsl_type_is_matrix(element) ? glsl_get_explicit_stride(element) : 0;
   if (glsl_type_is_matrix(element) && !member->matrix_stride)
      member->matrix_stride = member->rows == 3 ? 16 : 4 * member->rows;
   if (glsl_type_is_array(type)) {
      /* An array with no length is as long as the buffer bound. */
      member->count = MAX2(glsl_get_length(type), 1);
      member->stride = glsl_get_explicit_stride(type);
   }
}

static void
texture_type_name(char *out, size_t size, const struct glsl_type *type,
                  bool shadow, const char *access)
{
   const char *dim;
   bool array = glsl_sampler_type_is_array(type);
   bool multisample = false;

   switch (glsl_get_sampler_dim(type)) {
   case GLSL_SAMPLER_DIM_1D:
      dim = array ? "1d_array" : "1d";
      break;
   case GLSL_SAMPLER_DIM_3D:
      dim = "3d";
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      dim = array ? "cube_array" : "cube";
      break;
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      dim = array ? "2d_ms_array" : "2d_ms";
      multisample = true;
      break;
   default:
      dim = array ? "2d_array" : "2d";
      break;
   }

   const char *result;
   switch (glsl_get_sampler_result_type(type)) {
   case GLSL_TYPE_UINT64:
      result = "ulong";
      break;
   case GLSL_TYPE_INT:
      result = "int";
      break;
   case GLSL_TYPE_UINT:
      result = "uint";
      break;
   default:
      result = "float";
      break;
   }

   snprintf(out, size, "%s%s<%s, %s>", shadow ? "depth" : "texture", dim,
            result, access ? access : multisample ? "read" : "sample");
}

/* The variable behind a deref of a texture or a sampler: the variable
 * itself, or one element of an array of them. */
static nir_variable *
tex_variable(struct lower_state *state, nir_def *def, nir_src **index)
{
   nir_deref_instr *deref = nir_def_as_deref(def);
   if (index)
      *index = NULL;
   if (deref->deref_type == nir_deref_type_array) {
      nir_deref_instr *parent = nir_deref_instr_parent(deref);
      if (parent->deref_type == nir_deref_type_var &&
          glsl_type_is_array(parent->var->type) &&
          !glsl_type_is_array(glsl_get_array_element(parent->var->type)) &&
          glsl_get_length(parent->var->type) > 0) {
         if (index)
            *index = &deref->arr.index;
         return parent->var;
      }
   }
   if (deref->deref_type != nir_deref_type_var) {
      fail(state, "an array of textures or samplers that is not a plain one");
      return NULL;
   }
   return deref->var;
}

static bool
gather_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct lower_state *state = data;
   int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);

   if (texture >= 0) {
      nir_variable *var =
         tex_variable(state, tex->src[texture].src.ssa, NULL);
      if (!var)
         return false;
      struct air_binding *binding =
         add_binding(state, AIR_BINDING_TEXTURE, var->data.descriptor_set,
                     var->data.binding);
      if (!binding)
         return false;
      const struct glsl_type *type = glsl_without_array(var->type);
      if (glsl_type_is_array(var->type))
         binding->count = glsl_get_length(var->type);
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
          tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
         fail(state, "an input attachment");
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
         fail(state, "a texel buffer");
      /* A texture read with a comparison is a depth texture in Metal, for
       * every read of it. */
      bool shadow = tex->is_shadow ||
                    (glsl_type_is_sampler(type) &&
                     glsl_sampler_type_is_shadow(type)) ||
                    !strncmp(binding->type_name, "depth", 5);
      texture_type_name(binding->type_name, sizeof(binding->type_name), type,
                        shadow, NULL);
      snprintf(binding->name, sizeof(binding->name), "%s",
               var->name ? var->name : "texture");
   }
   if (sampler >= 0) {
      nir_variable *var =
         tex_variable(state, tex->src[sampler].src.ssa, NULL);
      if (!var)
         return false;
      struct air_binding *binding =
         add_binding(state, AIR_BINDING_SAMPLER, var->data.descriptor_set,
                     var->data.binding);
      if (!binding)
         return false;
      if (glsl_type_is_array(var->type))
         binding->count = glsl_get_length(var->type);
      snprintf(binding->type_name, sizeof(binding->type_name), "sampler");
      /* SPIRV-Cross's name for the sampler half of a combined one. */
      snprintf(binding->name, sizeof(binding->name), "%sSmplr",
               var->name ? var->name : "sampler");
   }
   return false;
}

static bool
gather_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *state = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      unsigned set = nir_intrinsic_desc_set(intr);
      unsigned binding = nir_intrinsic_binding(intr);
      if (!nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0])) {
         fail(state, "an array of buffers");
         return false;
      }
      struct air_binding *entry =
         add_binding(state, AIR_BINDING_BUFFER, set, binding);
      if (!entry)
         return false;
      if (nir_intrinsic_desc_type(intr) == nir_descriptor_type_acceleration_structure) {
         entry->acceleration_structure = true;
         snprintf(entry->type_name, sizeof(entry->type_name), "acceleration_structure<instancing>");
         snprintf(entry->name, sizeof(entry->name), "scene%u", binding);
         return false;
      }
      entry->written =
         nir_intrinsic_desc_type(intr) == nir_descriptor_type_storage_buffer;
      nir_variable *var = find_block(b->shader, set, binding);
      if (var) {
         const struct glsl_type *type = glsl_without_array(var->type);
         entry->size = glsl_get_explicit_size(type, false);
         if (!entry->num_members)
            add_members(entry, type, 0);
         snprintf(entry->type_name, sizeof(entry->type_name), "%s",
                  glsl_get_type_name(type));
         snprintf(entry->name, sizeof(entry->name), "%s",
                  var->name ? var->name : "buffer");
      }
      return false;
   }
   case nir_intrinsic_vulkan_resource_reindex:
      fail(state, "an array of buffers");
      return false;
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      /* A storage image is a texture that is read or written in place,
       * with no sampler. */
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (deref->deref_type != nir_deref_type_var) {
         fail(state, "an array of storage images");
         return false;
      }
      nir_variable *var = deref->var;
      struct air_binding *entry =
         add_binding(state, AIR_BINDING_TEXTURE, var->data.descriptor_set,
                     var->data.binding);
      if (!entry)
         return false;
      const char *access = var->data.access & ACCESS_NON_WRITEABLE
                              ? "read"
                              : var->data.access & ACCESS_NON_READABLE
                                   ? "write"
                                   : "read_write";
      texture_type_name(entry->type_name, sizeof(entry->type_name), var->type,
                        false, access);
      snprintf(entry->name, sizeof(entry->name), "%s",
               var->name ? var->name : "image");
      return false;
   }
   case nir_intrinsic_image_deref_samples:
      fail(state, "the samples of a storage image");
      return false;
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_deref_buffer_array_length:
      state->wants_sizes = true;
      return false;
   default:
      return false;
   }
}

static int
compare_bindings(const void *a, const void *b)
{
   const struct air_binding *x = a, *y = b;
   if (x->kind != y->kind)
      return (int)x->kind - (int)y->kind;
   if (x->push_constants != y->push_constants)
      return x->push_constants ? 1 : -1;
   if (x->set != y->set)
      return x->set < y->set ? -1 : 1;
   if (x->binding != y->binding)
      return x->binding < y->binding ? -1 : 1;
   return 0;
}

static void
assign_slots(struct lower_state *state, const struct air_options *options)
{
   struct air_shader_info *info = state->info;
   uint64_t taken[3][2] = {0};

   qsort(info->bindings, info->num_bindings, sizeof(info->bindings[0]),
         compare_bindings);

   /* The listed ones first, so that no other takes their slot. */
   for (unsigned i = 0; i < info->num_bindings; i++) {
      struct air_binding *b = &info->bindings[i];
      b->slot = UINT32_MAX;
      if (b->buffer_sizes) {
         b->slot = AIR_BUFFER_SIZES_SLOT;
         taken[b->kind][b->slot / 64] |= BITFIELD64_BIT(b->slot % 64);
         continue;
      }
      for (unsigned j = 0; j < options->num_slots; j++) {
         const struct air_slot *s = &options->slots[j];
         if (s->kind == b->kind && s->set == b->set &&
             s->binding == b->binding && !b->push_constants &&
             s->slot + b->count <= 128) {
            b->slot = s->slot;
            for (unsigned k = s->slot; k < s->slot + b->count; k++)
               taken[b->kind][k / 64] |= BITFIELD64_BIT(k % 64);
         }
      }
   }
   for (unsigned i = 0; i < info->num_bindings; i++) {
      struct air_binding *b = &info->bindings[i];
      if (b->slot != UINT32_MAX)
         continue;
      /* What the public compiler's module flags say a function may have. */
      unsigned limit = b->kind == AIR_BINDING_BUFFER    ? 31
                       : b->kind == AIR_BINDING_TEXTURE ? 128
                                                        : 16;
      unsigned slot =
         b->kind == AIR_BINDING_BUFFER ? options->first_buffer_slot : 0;
      for (; slot + b->count <= limit; slot++) {
         bool is_free = true;
         for (unsigned k = slot; k < slot + b->count; k++)
            is_free &= !(taken[b->kind][k / 64] & BITFIELD64_BIT(k % 64));
         if (is_free)
            break;
      }
      if (slot + b->count > limit) {
         fail(state, "more bindings of a kind than Metal has slots");
         return;
      }
      b->slot = slot;
      for (unsigned k = slot; k < slot + b->count; k++)
         taken[b->kind][k / 64] |= BITFIELD64_BIT(k % 64);
   }
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct lower_state *state = data;
   int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   nir_src *index;

   b->cursor = nir_before_instr(&tex->instr);

   /* An element of an array stays behind as texture_offset or
    * sampler_offset: which of the binding's slots is meant. */
   if (texture >= 0) {
      nir_variable *var =
         tex_variable(state, tex->src[texture].src.ssa, &index);
      nir_def *element = index ? index->ssa : NULL;
      tex->texture_index =
         find_binding(state->info, AIR_BINDING_TEXTURE,
                      var->data.descriptor_set, var->data.binding);
      nir_tex_instr_remove_src(tex, texture);
      if (element)
         nir_tex_instr_add_src(tex, nir_tex_src_texture_offset, element);
   }
   sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (sampler >= 0) {
      nir_variable *var =
         tex_variable(state, tex->src[sampler].src.ssa, &index);
      nir_def *element = index ? index->ssa : NULL;
      tex->sampler_index =
         find_binding(state->info, AIR_BINDING_SAMPLER,
                      var->data.descriptor_set, var->data.binding);
      nir_tex_instr_remove_src(tex, sampler);
      if (element)
         nir_tex_instr_add_src(tex, nir_tex_src_sampler_offset, element);
   }
   return texture >= 0 || sampler >= 0;
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *state = data;

   if (intr->intrinsic == nir_intrinsic_image_deref_load ||
       intr->intrinsic == nir_intrinsic_image_deref_store ||
       intr->intrinsic == nir_intrinsic_image_deref_size ||
       intr->intrinsic == nir_intrinsic_image_deref_levels ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      nir_variable *var = nir_src_as_deref(intr->src[0])->var;
      int entry = find_binding(state->info, AIR_BINDING_TEXTURE,
                               var->data.descriptor_set, var->data.binding);
      b->cursor = nir_before_instr(&intr->instr);
      nir_rewrite_image_intrinsic(intr, nir_imm_int(b, entry),
                                  nir_image_intrinsic_type_default);
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_load_buffer_ptr_kk &&
       nir_intrinsic_binding(intr) == UINT32_MAX && state->info->uses_query_sbt &&
       !state->query_sbt_offset) {
      int entry = find_binding(state->info, AIR_BINDING_BUFFER, UINT32_MAX,
                               UINT32_MAX - 2);
      assert(entry >= 0);
      nir_intrinsic_set_binding(intr, state->info->bindings[entry].slot);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;

   nir_intrinsic_instr *index = nir_src_as_intrinsic(intr->src[0]);
   assert(index && index->intrinsic == nir_intrinsic_vulkan_resource_index);
   int entry = find_binding(state->info, AIR_BINDING_BUFFER,
                            nir_intrinsic_desc_set(index),
                            nir_intrinsic_binding(index));
   assert(entry >= 0);

   b->cursor = nir_before_instr(&intr->instr);
   /* The address of a block: its entry, and an offset of nothing. */
   if (state->info->bindings[entry].acceleration_structure)
      nir_def_replace(&intr->def, nir_load_buffer_ptr_kk(b, 1, 64,
                               .binding = state->info->bindings[entry].slot));
   else
      nir_def_replace(&intr->def, nir_imm_ivec2(b, entry, 0));
   return true;
}

/* A storage buffer's length, get_ssbo_size, which nir_lower_explicit_io
 * makes of SPIR-V's OpArrayLength: the buffer's entry is the first word
 * of its address, which the descriptor's lowering made an immediate, and
 * its length is word SLOT of the buffer of lengths. */
static bool
lower_buffer_length(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *state = data;
   if (intr->intrinsic != nir_intrinsic_get_ssbo_size)
      return false;
   int sizes = -1;
   for (unsigned i = 0; i < state->info->num_bindings; i++) {
      if (state->info->bindings[i].buffer_sizes)
         sizes = i;
   }
   nir_scalar address = nir_scalar_resolved(intr->src[0].ssa, 0);
   if (sizes < 0 || !nir_scalar_is_const(address)) {
      fail(state, "a length of a storage buffer chosen by a variable");
      return false;
   }
   unsigned slot = state->info->bindings[nir_scalar_as_uint(address)].slot;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *length =
      nir_load_ubo(b, 1, 32, nir_imm_int(b, sizes), nir_imm_int(b, 4 * slot),
                   .align_mul = 4, .align_offset = 0, .range_base = 0,
                   .range = ~0);
   nir_def_replace(&intr->def, length);
   return true;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/*
 * GLSL's packing of floats as normalized integers, packUnorm4x8 and its kin,
 * both ways, made of shifts, masks and conversions, as NIR's algebraic rules
 * make them for a driver that sets lower_pack_unorm_4x8 and its kin. It is
 * done here and not by those options, as a driver's options are its own:
 * KosmicKrisp's are nir_to_msl's, whose Metal source has these functions,
 * and the translator writes none of them. ANGLE's shaders use them.
 */
static bool
lower_norm_packing(nir_builder *b, nir_alu_instr *alu, void *data)
{
   unsigned bits;
   bool is_signed, pack;
   switch (alu->op) {
   case nir_op_pack_unorm_4x8: pack = true, is_signed = false, bits = 8; break;
   case nir_op_pack_snorm_4x8: pack = true, is_signed = true, bits = 8; break;
   case nir_op_pack_unorm_2x16: pack = true, is_signed = false, bits = 16; break;
   case nir_op_pack_snorm_2x16: pack = true, is_signed = true, bits = 16; break;
   case nir_op_unpack_unorm_4x8: pack = false, is_signed = false, bits = 8; break;
   case nir_op_unpack_snorm_4x8: pack = false, is_signed = true, bits = 8; break;
   case nir_op_unpack_unorm_2x16: pack = false, is_signed = false, bits = 16; break;
   case nir_op_unpack_snorm_2x16: pack = false, is_signed = true, bits = 16; break;
   default:
      return false;
   }
   const unsigned n = 32 / bits;
   const uint32_t mask = (1u << bits) - 1;
   /* 255, 127, 65535 or 32767 */
   const float scale = (float)((1u << (bits - is_signed)) - 1);

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *result;
   if (pack) {
      nir_def *v = is_signed ? nir_fmin(b, nir_fmax(b, src, nir_imm_float(b, -1.0f)),
                                        nir_imm_float(b, 1.0f))
                             : nir_fsat(b, src);
      v = nir_fround_even(b, nir_fmul_imm(b, v, scale));
      v = is_signed ? nir_f2i32(b, v) : nir_f2u32(b, v);
      result = nir_imm_int(b, 0);
      for (unsigned i = 0; i < n; i++) {
         nir_def *c = nir_iand_imm(b, nir_channel(b, v, i), mask);
         result = nir_ior(b, result, nir_ishl_imm(b, c, i * bits));
      }
   } else {
      nir_def *c[4];
      for (unsigned i = 0; i < n; i++) {
         c[i] = is_signed
                   ? nir_ishr_imm(b, nir_ishl_imm(b, src, 32 - bits * (i + 1)),
                                  32 - bits)
                   : nir_iand_imm(b, nir_ushr_imm(b, src, i * bits), mask);
      }
      nir_def *v = nir_vec(b, c, n);
      v = is_signed ? nir_i2f32(b, v) : nir_u2f32(b, v);
      result = nir_fdiv(b, v, nir_imm_float(b, scale));
      if (is_signed)
         result = nir_fmin(b, nir_fmax(b, result, nir_imm_float(b, -1.0f)),
                           nir_imm_float(b, 1.0f));
   }
   nir_def_replace(&alu->def, result);
   return true;
}

/* Only one invocation may access the word during this step. In particular,
 * a failed compare-exchange reads the value without writing it back. */
static nir_def *
atomic64_step(nir_builder *b, nir_intrinsic_instr *intr, bool device)
{
   const bool store = intr->intrinsic == nir_intrinsic_store_shared ||
                      intr->intrinsic == nir_intrinsic_store_global;
   nir_def *offset = intr->src[store ? 1 : 0].ssa;
   const unsigned base = device ? 0 : nir_intrinsic_base(intr);
   const unsigned access = nir_intrinsic_access(intr) &
                           ~(ACCESS_ATOMIC | ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER);

   nir_def *old = NULL;
   if (!store) {
      old = device ? nir_load_global(b, 1, 64, offset,
                                     .align_mul = 8, .access = access)
                   : nir_load_shared(b, 1, 64, offset, .base = base,
                                     .align_mul = 8, .access = access);
   }
   if (intr->intrinsic == nir_intrinsic_load_shared ||
       intr->intrinsic == nir_intrinsic_load_global)
      return old;

   nir_if *match = NULL;
   nir_def *next;
   if (store) {
      next = intr->src[0].ssa;
   } else if (intr->intrinsic == nir_intrinsic_shared_atomic_swap ||
              intr->intrinsic == nir_intrinsic_global_atomic_swap) {
      match = nir_push_if(b, nir_ieq(b, old, intr->src[1].ssa));
      next = intr->src[2].ssa;
   } else {
      nir_atomic_op op = nir_intrinsic_atomic_op(intr);
      nir_def *arg = intr->src[1].ssa;
      next = op == nir_atomic_op_xchg
                ? arg
                : nir_build_alu2(b, nir_atomic_op_to_alu(op), old, arg);
   }
   if (device)
      nir_store_global(b, next, offset, .align_mul = 8, .access = access,
                       .write_mask = 1);
   else
      nir_store_shared(b, next, offset, .base = base, .align_mul = 8,
                       .access = access, .write_mask = 1);
   if (match)
      nir_pop_if(b, match);
   return old;
}

static void
shared64_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

static bool
is_atomic64(nir_intrinsic_instr *intr, bool device)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_store_global:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
      if (device != (intr->intrinsic == nir_intrinsic_load_global ||
                     intr->intrinsic == nir_intrinsic_store_global))
         return false;
      if (!(nir_intrinsic_access(intr) & ACCESS_ATOMIC))
         return false;
      break;
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_shared_atomic: {
      if (device != (intr->intrinsic == nir_intrinsic_global_atomic))
         return false;
      nir_atomic_op op = nir_intrinsic_atomic_op(intr);
      if (nir_atomic_op_type(op) == nir_type_float ||
          (op != nir_atomic_op_xchg && nir_atomic_op_to_alu(op) == nir_num_opcodes))
         return false;
      break;
   }
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_shared_atomic_swap:
      if (device != (intr->intrinsic == nir_intrinsic_global_atomic_swap))
         return false;
      if (nir_intrinsic_atomic_op(intr) != nir_atomic_op_cmpxchg)
         return false;
      break;
   default:
      return false;
   }
   const bool store = intr->intrinsic == nir_intrinsic_store_shared ||
                      intr->intrinsic == nir_intrinsic_store_global;
   nir_def *word = store ? intr->src[0].ssa : &intr->def;
   return word->bit_size == 64 && word->num_components == 1;
}

struct shared64_state {
   unsigned count;
   unsigned lock;
   uint32_t device_lock_offset;
   bool allow_combine;
};

struct global64_state {
   uint32_t lock_offset;
   bool allow_combine;
};

/* Signed and unsigned integer texels have the same physical bits.
 * The NIR atomic opcode selects signed or unsigned comparison after
 * both halves have been combined into the full 64-bit value. */
static bool
image64_integer_format(const nir_intrinsic_instr *intr)
{
   enum pipe_format format = nir_intrinsic_format(intr);
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   return (format == PIPE_FORMAT_R64_UINT || format == PIPE_FORMAT_R64_SINT) &&
          (dim == GLSL_SAMPLER_DIM_2D ||
           (dim == GLSL_SAMPLER_DIM_3D && !nir_intrinsic_image_array(intr)));
}

/* Plain R64 storage accesses use the same physical layout as the
 * locked operations. A one-channel load has a default alpha, which the
 * physical texture supplies even when robustness changes the result. */
static bool
lower_storage_image64(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool store = intr->intrinsic == nir_intrinsic_bindless_image_store;
   if (!store && intr->intrinsic != nir_intrinsic_bindless_image_load)
      return false;
   const unsigned access = nir_intrinsic_access(intr);
   const nir_def *word = store ? intr->src[3].ssa : &intr->def;
   nir_src lod = intr->src[store ? 4 : 3];
   if (word->bit_size != 64 || word->num_components > 4 ||
       !image64_integer_format(intr) ||
       !nir_src_is_const(lod) ||
       nir_src_as_uint(lod) != 0 || (access & (ACCESS_ATOMIC | ACCESS_VOLATILE)))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *texture = intr->src[0].ssa;
   nir_def *coord = intr->src[1].ssa;
   nir_def *zero = nir_imm_int(b, 0);
   if (store) {
      nir_def *x = nir_channel(b, intr->src[3].ssa, 0);
      nir_def *pixel = nir_vec4(b, nir_u2u32(b, x),
                                 nir_u2u32(b, nir_ushr_imm(b, x, 32)), zero, zero);
      nir_bindless_image_store(
         b, texture, coord, zero, pixel, zero, .access = access,
         .image_dim = nir_intrinsic_image_dim(intr),
         .image_array = nir_intrinsic_image_array(intr),
         .format = PIPE_FORMAT_R32G32_UINT,
         .src_type = nir_type_uint32);
      nir_instr_remove(&intr->instr);
   } else {
      nir_def *pixel = nir_bindless_image_load(
         b, 4, 32, texture, coord, zero, zero, .access = access,
         .image_dim = nir_intrinsic_image_dim(intr),
         .image_array = nir_intrinsic_image_array(intr),
         .format = PIPE_FORMAT_R32G32_UINT,
         .dest_type = nir_type_uint32);
      nir_def *lo = nir_u2u64(b, nir_channel(b, pixel, 0));
      nir_def *hi = nir_u2u64(b, nir_channel(b, pixel, 1));
      nir_def *x = nir_ior(b, lo, nir_ishl_imm(b, hi, 32));
      nir_def *z = nir_imm_int64(b, 0);
      nir_def *rgba = nir_vec4(b, x, z, z, nir_u2u64(b, nir_channel(b, pixel, 3)));
      nir_def_replace(&intr->def, nir_trim_vector(b, rgba, intr->def.num_components));
   }
   return true;
}

/* R64 integer texels use the low and high words of a Metal RG32Uint
 * read/write texture. Require a coherent handle, not a sampled view. */
static bool
image64_atomic(nir_intrinsic_instr *intr)
{
   const bool load = intr->intrinsic == nir_intrinsic_bindless_image_load;
   const bool store = intr->intrinsic == nir_intrinsic_bindless_image_store;
   if (!load && !store && intr->intrinsic != nir_intrinsic_bindless_image_atomic &&
       intr->intrinsic != nir_intrinsic_bindless_image_atomic_swap)
      return false;
   const nir_def *word = store ? intr->src[3].ssa : &intr->def;
   if (word->bit_size != 64 || (!store && word->num_components != 1) ||
       !image64_integer_format(intr) ||
       (nir_intrinsic_access(intr) &
        (ACCESS_VOLATILE | ACCESS_NON_READABLE | ACCESS_NON_WRITEABLE)))
      return false;
   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
   if (!handle || handle->intrinsic != nir_intrinsic_load_texture_handle_kk ||
       nir_intrinsic_flags(handle) != 3)
      return false;
   if (load || store) {
      nir_src lod = intr->src[store ? 4 : 3];
      return (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
             nir_src_is_const(lod) && nir_src_as_uint(lod) == 0;
   }
   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   if (intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap)
      return op == nir_atomic_op_cmpxchg;
   return op == nir_atomic_op_xchg ||
          (nir_atomic_op_type(op) != nir_type_float &&
           nir_atomic_op_to_alu(op) != nir_num_opcodes);
}

static nir_def *
image64_step(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *texture = intr->src[0].ssa;
   nir_def *coord = intr->src[1].ssa;
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *old = NULL, *next;
   nir_if *match = NULL;
   if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
      next = nir_channel(b, intr->src[3].ssa, 0);
   } else {
      nir_def *pixel = nir_bindless_image_load(
         b, 4, 32, texture, coord, zero, zero, .access = ACCESS_COHERENT,
         .image_dim = nir_intrinsic_image_dim(intr),
         .image_array = nir_intrinsic_image_array(intr),
         .format = PIPE_FORMAT_R32G32_UINT,
         .dest_type = nir_type_uint32);
      nir_def *lo = nir_u2u64(b, nir_channel(b, pixel, 0));
      nir_def *hi = nir_u2u64(b, nir_channel(b, pixel, 1));
      old = nir_ior(b, lo, nir_ishl_imm(b, hi, 32));
      if (intr->intrinsic == nir_intrinsic_bindless_image_load)
         return old;

      nir_atomic_op op = nir_intrinsic_atomic_op(intr);
      nir_def *arg = intr->src[3].ssa;
      if (op == nir_atomic_op_cmpxchg) {
         match = nir_push_if(b, nir_ieq(b, old, arg));
         next = intr->src[4].ssa;
      } else {
         next = op == nir_atomic_op_xchg
                   ? arg
                   : nir_build_alu2(b, nir_atomic_op_to_alu(op), old, arg);
      }
   }
   nir_def *value = nir_vec4(b, nir_u2u32(b, next),
                              nir_u2u32(b, nir_ushr_imm(b, next, 32)), zero, zero);
   nir_bindless_image_store(
      b, texture, coord, zero, value, zero, .access = ACCESS_COHERENT,
      .image_dim = nir_intrinsic_image_dim(intr),
      .image_array = nir_intrinsic_image_array(intr),
      .format = PIPE_FORMAT_R32G32_UINT,
      .src_type = nir_type_uint32);
   nir_bindless_image_fence_kk(b, texture);
   if (match)
      nir_pop_if(b, match);
   return old;
}

static void
atomic64_fence(nir_builder *b, bool device, bool device_lock, bool image)
{
   nir_variable_mode modes = device ? nir_var_mem_global : nir_var_mem_shared;
   if (device_lock)
      modes |= nir_var_mem_global;
   if (image)
      modes |= nir_var_image;
   nir_barrier(b, .execution_scope = SCOPE_NONE,
               .memory_scope = device_lock ? SCOPE_DEVICE : SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = modes);
}

/* Split the operand into 24 + 24 + 16 bits. Even 32 maximal values fit
 * in each 32-bit Metal sum. Recompose with addition so carries propagate
 * between chunks, discarding only overflow above bit 63. */
static nir_def *
atomic64_sum(nir_builder *b, nir_def *arg, bool scan)
{
   nir_def *sum = nir_imm_int64(b, 0);
   for (unsigned shift = 0; shift < 64; shift += 24) {
      nir_def *part = nir_u2u32(b, nir_ushr_imm(b, arg, shift));
      part = nir_iand_imm(b, part, 0xffffff);
      nir_def *s = scan ? nir_exclusive_scan(b, part, .reduction_op = nir_op_iadd)
                        : nir_reduce(b, part, .reduction_op = nir_op_iadd);
      sum = nir_iadd(b, sum, nir_ishl_imm(b, nir_u2u64(b, s), shift));
   }
   return sum;
}

/* Linearize relaxed additions and exchanges in active-lane order.
 * Combine only equal addresses, not colliding lock slots. No subgroup
 * operation runs while holding a lock. */
static nir_def *
atomic64_combine(nir_builder *b, nir_intrinsic_instr *intr, nir_def *lane,
                 nir_def **prefix)
{
   if (intr->intrinsic != nir_intrinsic_shared_atomic &&
       intr->intrinsic != nir_intrinsic_global_atomic)
      return NULL;
   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   if (op != nir_atomic_op_iadd && op != nir_atomic_op_isub &&
       op != nir_atomic_op_xchg)
      return NULL;

   nir_def *addr = intr->src[0].ssa;
   nir_def *arg = intr->src[1].ssa;
   nir_def *equal = nir_ieq(b, addr, nir_read_first_invocation(b, addr));
   nir_def *combine = nir_vote_all(b, 1, equal);
   const bool used = !nir_def_is_unused(&intr->def);
   nir_def *total;
   if (op == nir_atomic_op_xchg) {
      /* Only the last exchange's operand reaches memory. The first
       * active lane keeps the locked read. All others receive the
       * immediately preceding active operand, even across holes. */
      nir_def *mask = nir_ballot(b, 1, 32, nir_imm_true(b));
      nir_def *last = nir_isub(b, nir_imm_int(b, 31), nir_uclz(b, mask));
      total = nir_read_invocation(b, arg, last);
      if (used) {
         nir_def *lower = nir_iand(b, mask, nir_iadd_imm(b, lane, -1));
         /* Supply an active source also for the discarded first result. */
         nir_def *valid = nir_bcsel(b, nir_ieq_imm(b, lower, 0), lane, lower);
         nir_def *prev = nir_isub(b, nir_imm_int(b, 31), nir_uclz(b, valid));
         *prefix = nir_shuffle(b, arg, prev);
      }
   } else if (nir_src_is_const(intr->src[1])) {
      nir_def *mask = nir_ballot(b, 1, 32, nir_imm_true(b));
      nir_def *count = nir_u2u64(b, nir_bit_count(b, mask));
      total = nir_imul(b, arg, count);
      if (used) {
         nir_def *lower = nir_iand(b, mask, nir_iadd_imm(b, lane, -1));
         *prefix = nir_imul(b, nir_u2u64(b, nir_bit_count(b, lower)), arg);
      }
   } else if (used) {
      nir_def *mask = nir_ballot(b, 1, 32, nir_imm_true(b));
      nir_def *last = nir_isub(b, nir_imm_int(b, 31), nir_uclz(b, mask));
      *prefix = atomic64_sum(b, arg, true);
      total = nir_read_invocation(b, nir_iadd(b, *prefix, arg), last);
   } else {
      total = atomic64_sum(b, arg, false);
   }
   if (used && op == nir_atomic_op_isub)
      *prefix = nir_ineg(b, *prefix);
   nir_src_rewrite(&intr->src[1], nir_bcsel(b, combine, total, arg));
   return combine;
}

/* A workgroup has at most 1024 invocations. Its queue fits two
 * counters modulo 65536 in the original shared word. Reserve the high
 * half once, then poll the low half. No other applicant can overtake
 * this ticket, even across wrap. Poll in the common loop so that a
 * sibling holding the next ticket always gets to run before the vote.
 *
 * Do not reserve a place in a device lock across iterations. A suspended
 * workgroup might then block every other user of that slot. */
static nir_def *
shared64_turn(nir_builder *b, nir_def *slot, nir_variable *ticket)
{
   nir_if *request = nir_push_if(b, nir_ieq_imm(b, nir_load_var(b, ticket), -1));
   nir_def *prior = nir_shared_atomic(b, 32, slot, nir_imm_int(b, 0x10000),
                                      .atomic_op = nir_atomic_op_iadd);
   nir_store_var(b, ticket, nir_ushr_imm(b, prior, 16), 1);
   nir_push_else(b, request);
   nir_def *poll = nir_load_shared(b, 1, 32, slot, .access = ACCESS_ATOMIC,
                                   .align_mul = 4);
   nir_pop_if(b, request);
   nir_def *word = nir_if_phi(b, prior, poll);
   return nir_ieq(b, nir_iand_imm(b, word, 0xffff), nir_load_var(b, ticket));
}

static void
shared64_handoff(nir_builder *b, nir_def *slot, nir_def *ticket)
{
   /* Only the owner changes the head. XOR just the changed low bits,
    * including at wrap, independent of concurrent tail increments. */
   nir_def *next = nir_iand_imm(b, nir_iadd_imm(b, ticket, 1), 0xffff);
   nir_shared_atomic(b, 32, slot, nir_ixor(b, ticket, next),
                     .atomic_op = nir_atomic_op_ixor);
}

/* No rendezvous, retry or call to application code while holding a turn. */
static nir_def *
atomic64_locked(nir_builder *b, nir_intrinsic_instr *intr, nir_def *slot,
                bool device, bool allow_combine)
{
   /* A shared word may use either a local 32-bit offset or a 64-bit
    * device lock address. Global words always use a device lock. */
   const bool device_lock = slot->bit_size == 64;
   const bool image = image64_atomic(intr);
   assert(!device || device_lock);
   nir_variable *done = nir_local_variable_create(b->impl, glsl_bool_type(), "done");
   nir_variable *result = NULL;
   if (nir_intrinsic_infos[intr->intrinsic].has_dest &&
       !nir_def_is_unused(&intr->def)) {
      result = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "result");
      nir_store_var(b, result, nir_imm_int64(b, 0), 1);
   }
   nir_store_var(b, done, nir_imm_false(b), 1);
   nir_variable *ticket = NULL;
   if (!device_lock) {
      ticket = nir_local_variable_create(b->impl, glsl_uint_type(), "ticket");
      nir_store_var(b, ticket, nir_imm_int(b, -1), 1);
   }
   /* Elect just one applicant per SIMD group for a common slot.
    * Keep parallel attempts for unrelated slots. Device locks all lie
    * within a single table smaller than 2^32 bytes. */
   nir_def *same = NULL, *lane = NULL, *combine = NULL, *prefix = NULL;
   if (b->shader->info.stage == MESA_SHADER_COMPUTE) {
      lane = nir_ishl(b, nir_imm_int(b, 1), nir_load_subgroup_invocation(b));
      if (allow_combine && !(nir_intrinsic_access(intr) & ACCESS_VOLATILE))
         combine = atomic64_combine(b, intr, lane, &prefix);
      if (device) {
         nir_def *key = nir_u2u32(b, slot);
         same = nir_vote_all(b, 1, nir_ieq(b, key, nir_read_first_invocation(b, key)));
      }
   }
   nir_loop *loop = nir_push_loop(b);
   nir_def *attempt = nir_inot(b, nir_load_var(b, done));
   if (lane) {
      nir_def *mask = nir_ballot(b, 1, 32, attempt);
      nir_def *first = nir_ieq(b, lane, nir_iand(b, mask, nir_ineg(b, mask)));
      attempt = same ? nir_bcsel(b, same, first, attempt) : first;
   }
   nir_if *pending = nir_push_if(b, attempt);
   nir_def *turn;
   if (device_lock) {
      nir_def *busy = nir_global_atomic(b, 32, slot, nir_imm_int(b, 1),
                                        .atomic_op = nir_atomic_op_xchg);
      turn = nir_ieq_imm(b, busy, 0);
   } else {
      turn = shared64_turn(b, slot, ticket);
   }
   nir_if *owner = nir_push_if(b, turn);
   atomic64_fence(b, device, device_lock, image);
   nir_def *old = image ? image64_step(b, intr) : atomic64_step(b, intr, device);
   if (result)
      nir_store_var(b, result, old, 1);
   atomic64_fence(b, device, device_lock, image);
   if (device_lock)
      nir_store_global(b, nir_imm_int(b, 0), slot, .access = ACCESS_ATOMIC,
                       .align_mul = 4, .write_mask = 1);
   else
      shared64_handoff(b, slot, nir_load_var(b, ticket));
   nir_store_var(b, done, nir_imm_true(b), 1);
   nir_pop_if(b, owner);
   nir_pop_if(b, pending);
   /* Rejoin after release. With a lane-local break the compiler can sink
    * the critical section past the retry loop and stall the whole SIMD. */
   nir_def *finished = nir_load_var(b, done);
   nir_def *complete = nir_vote_all(b, 1, finished);
   if (combine)
      complete = nir_bcsel(b, combine, nir_vote_any(b, 1, finished), complete);
   nir_if *exit = nir_push_if(b, complete);
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, exit);
   nir_pop_loop(b, loop);
   nir_def *value = result ? nir_load_var(b, result) : NULL;
   if (prefix && nir_intrinsic_atomic_op(intr) == nir_atomic_op_xchg) {
      nir_def *first = nir_read_first_invocation(b, lane);
      nir_def *use_prev = nir_iand(b, combine, nir_ine(b, lane, first));
      value = nir_bcsel(b, use_prev, prefix, value);
   } else if (prefix) {
      nir_def *first = nir_read_first_invocation(b, value);
      value = nir_bcsel(b, combine, nir_iadd(b, first, prefix), value);
   }
   return value;
}

static nir_def *
device_lock_address(nir_builder *b, uint32_t lock_offset, nir_def *hash)
{
   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *locks = nir_load_global_constant(
      b, 1, 64, nir_iadd_imm(b, root, lock_offset), .align_mul = 8);
   nir_def *index = nir_iand_imm(b, hash, AIR_ATOMIC64_LOCK_COUNT - 1);
   return nir_iadd(b, locks, nir_u2u64(b, nir_ishl_imm(b, index, 2)));
}

static bool
lower_global64(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct global64_state *state = data;
   const bool image = image64_atomic(intr);
   if (!image && !is_atomic64(intr, true))
      return false;
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT &&
       (nir_intrinsic_access(intr) & ACCESS_INCLUDE_HELPERS))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   const bool store = intr->intrinsic == nir_intrinsic_store_global;
   nir_def *addr = intr->src[store ? 1 : 0].ssa;
   /* Test at the operation, after any application demote. A helper's
    * exchange need not perform a write or return a defined value. Keep
    * helpers out of the entire loop, including the completion vote, and
    * give any result they consume a defined placeholder. There is no
    * application code between acquiring and releasing the lock.
    */
   nir_if *live = NULL;
   nir_def *zero = NULL;
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      zero = nir_imm_int64(b, 0);
      live = nir_push_if(b, nir_inot(b, nir_is_helper_invocation(b, 1)));
   }
   nir_def *hash;
   if (image) {
      /* R64 views can rebase the mip, slice and layer, but never x/y
       * within a level. The same texel therefore gets the same lock
       * through an array, cube or single-layer view. Ignore the handle
       * and z. Different images/levels may harmlessly collide. */
      nir_def *coord = intr->src[1].ssa;
      nir_def *x = nir_channel(b, coord, 0);
      nir_def *y = nir_channel(b, coord, 1);
      hash = nir_iadd(b, x, nir_imul_imm(b, y, 31));
   } else {
      /* Use the target VA for aliased SSBO and texel buffer accesses. */
      hash = nir_ushr_imm(b, nir_u2u32(b, addr), 3);
   }
   nir_def *slot = device_lock_address(b, state->lock_offset, hash);
   nir_def *old = atomic64_locked(b, intr, slot, true, state->allow_combine);
   if (live) {
      nir_pop_if(b, live);
      if (old)
         old = nir_if_phi(b, old, zero);
   }
   if (old)
      nir_def_rewrite_uses(&intr->def, old);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_shared64(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct shared64_state *state = data;
   const unsigned count = state->count;
   if (!is_atomic64(intr, false))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *old;
   if (count == 1) {
      old = atomic64_step(b, intr, false);
   } else if (state->device_lock_offset) {
      /* No extra shared memory. Every access from this workgroup must
       * choose the same slot, including aliases in different branches. */
      nir_def *id = nir_load_workgroup_id(b);
      nir_def *hash = nir_ixor(b, nir_channel(b, id, 0),
                              nir_imul_imm(b, nir_channel(b, id, 1), 31));
      hash = nir_ixor(b, hash, nir_imul_imm(b, nir_channel(b, id, 2), 127));
      nir_def *slot = device_lock_address(b, state->device_lock_offset, hash);
      old = atomic64_locked(b, intr, slot, false, state->allow_combine);
   } else if (state->lock) {
      old = atomic64_locked(b, intr, nir_imm_int(b, state->lock), false,
                            state->allow_combine);
   } else {
      /* Uniform workgroups can use bounded turns without a lock. */
      const bool store = intr->intrinsic == nir_intrinsic_store_shared;
      nir_variable *turn =
         nir_local_variable_create(b->impl, glsl_uint_type(), "turn");
      nir_variable *result = NULL;
      if (!store && !nir_def_is_unused(&intr->def)) {
         result = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "old");
         nir_store_var(b, result, nir_imm_int64(b, 0), 1);
      }
      nir_def *id = nir_load_local_invocation_index(b);
      nir_store_var(b, turn, nir_imm_int(b, 0), 1);
      shared64_barrier(b);
      nir_loop *loop = nir_push_loop(b);
      nir_def *index = nir_load_var(b, turn);
      nir_if *owner = nir_push_if(b, nir_ieq(b, id, index));
      nir_def *value = atomic64_step(b, intr, false);
      if (result)
         nir_store_var(b, result, value, 1);
      nir_pop_if(b, owner);
      shared64_barrier(b);
      nir_def *next = nir_iadd_imm(b, index, 1);
      nir_store_var(b, turn, next, 1);
      nir_if *done = nir_push_if(b, nir_ieq_imm(b, next, count));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, done);
      nir_pop_loop(b, loop);
      old = result ? nir_load_var(b, result) : NULL;
   }
   if (old)
      nir_def_rewrite_uses(&intr->def, old);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
shared64_boundary(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP)
         return true;
   }
   return false;
}

/* A whole branch can execute one invocation at a time between two existing
 * workgroup rendezvous. No value can escape through a merge phi. Nothing in
 * the branch may wait on another invocation, including a loop controlled by
 * an atomic result. Limit such results to direct output stores. */
static bool
shared64_serializable(nir_cf_node *node)
{
   if (node->type != nir_cf_node_if)
      return false;
   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(node));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(node));
   if (!shared64_boundary(before) || !shared64_boundary(after) ||
       nir_block_first_instr(after)->type == nir_instr_type_phi)
      return false;

   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_alu:
         case nir_instr_type_load_const:
         case nir_instr_type_phi:
         case nir_instr_type_undef:
            continue;
         case nir_instr_type_jump:
            if (nir_instr_as_jump(instr)->type == nir_jump_break ||
                nir_instr_as_jump(instr)->type == nir_jump_continue)
               continue;
            return false;
         case nir_instr_type_intrinsic:
            break;
         default:
            return false;
         }
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_push_constant:
         case nir_intrinsic_load_buffer_ptr_kk:
         case nir_intrinsic_load_global_constant:
         case nir_intrinsic_load_local_invocation_index:
         case nir_intrinsic_load_local_invocation_id:
         case nir_intrinsic_load_workgroup_id:
         case nir_intrinsic_load_global_invocation_id:
            continue;
         case nir_intrinsic_store_ssbo:
         case nir_intrinsic_store_global:
            if (nir_intrinsic_access(intr) & (ACCESS_ATOMIC | ACCESS_VOLATILE))
               return false;
            continue;
         default:
            break;
         }
         if (!is_atomic64(intr, false))
            return false;
         if (intr->intrinsic == nir_intrinsic_store_shared)
            continue;
         nir_foreach_use_including_if(use, &intr->def) {
            if (nir_src_is_if(use) ||
                nir_src_use_instr(use)->type != nir_instr_type_intrinsic)
               return false;
            nir_intrinsic_instr *dst = nir_instr_as_intrinsic(nir_src_use_instr(use));
            if ((dst->intrinsic != nir_intrinsic_store_ssbo &&
                 dst->intrinsic != nir_intrinsic_store_global) ||
                use != &dst->src[0])
               return false;
         }
      }
   }
   return true;
}

static void
shared64_serialize(nir_function_impl *impl, nir_cf_node *node, unsigned count)
{
   nir_cf_list body;
   nir_cursor cursor = nir_cf_extract(&body, nir_before_cf_node(node),
                                      nir_after_cf_node(node));
   nir_builder b = nir_builder_at(cursor);
   nir_variable *turn = nir_local_variable_create(impl, glsl_uint_type(), "turn");
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_store_var(&b, turn, nir_imm_int(&b, 0), 1);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *index = nir_load_var(&b, turn);
   nir_if *owner = nir_push_if(&b, nir_ieq(&b, index, id));
   b.cursor = nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, owner);
   shared64_barrier(&b);
   nir_def *next = nir_iadd_imm(&b, index, 1);
   nir_store_var(&b, turn, next, 1);
   nir_if *done = nir_push_if(&b, nir_ieq_imm(&b, next, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, done);
   nir_pop_loop(&b, loop);
   nir_progress(true, impl, nir_metadata_none);
}

/* SPIR-V ordering is split into fences around the atomic. A subgroup
 * shuffle alone cannot transfer the other lanes' memory dependencies to
 * the leader. Inspect before inserting any implementation fences. */
static bool
atomic64_allow_combine(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_barrier &&
             nir_intrinsic_execution_scope(intr) < SCOPE_WORKGROUP &&
             nir_intrinsic_memory_semantics(intr))
            return false;
      }
   }
   return true;
}

static void
lower_shared64_atomics(nir_shader *nir, const struct air_options *options,
                       struct air_shader_info *info, bool allow_combine)
{
   if ((nir->info.stage != MESA_SHADER_COMPUTE &&
        nir->info.stage != MESA_SHADER_MESH && nir->info.stage != MESA_SHADER_TASK) ||
       !nir->info.shared_size ||
       nir->info.workgroup_size_variable)
      return;
   /* Metal reserves one aligned grid header for object shaders. Check the
    * total before choosing a path, including the lock-free cases. */
   const unsigned limit = nir->info.stage == MESA_SHADER_TASK ? 32768 - 16 : 32768;
   if (nir->info.shared_size > limit)
      return;
   struct shared64_state state = {.count = 1, .allow_combine = allow_combine};
   for (unsigned i = 0; i < 3; i++) {
      state.count *= nir->info.workgroup_size[i];
      if (state.count == 0 || state.count > 1024)
         return;
   }
   if (state.count > 1) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      bool found = false;
      /* Prefer bounded turns even above 128 when there is no space for
       * a local lock in an otherwise uniform compute shader. */
      bool needs_lock = state.count > 128 &&
                        (nir->info.stage != MESA_SHADER_COMPUTE ||
                         nir->info.shared_size <= limit - 4);
      bool one_region = nir->info.stage == MESA_SHADER_COMPUTE;
      nir_cf_node *region = NULL;
      nir_foreach_block(block, impl) {
         if (nir_block_ends_in_jump(block) || nir_block_get_following_loop(block))
            needs_lock = true;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (is_atomic64(intr, false)) {
               found = true;
               needs_lock |= block->cf_node.parent != &impl->cf_node;
               nir_cf_node *outer = &block->cf_node;
               while (outer->parent != &impl->cf_node)
                  outer = outer->parent;
               if (region && region != outer)
                  one_region = false;
               region = outer;
            }
            switch (intr->intrinsic) {
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
            case nir_intrinsic_abort:
            case nir_intrinsic_printf_abort:
               needs_lock = true;
               one_region = false;
               break;
            default:
               break;
            }
         }
      }
      if (!found)
         return;
      if (one_region && shared64_serializable(region)) {
         shared64_serialize(impl, region, state.count);
         state.count = 1;
      } else if (needs_lock && nir->info.shared_size > limit - 4) {
         if (!options->atomic64_locks_offset)
            return;
         state.device_lock_offset = options->atomic64_locks_offset;
         info->uses_atomic64_locks = true;
      } else if (needs_lock) {
         /* Initialize before any user branch, including an early return.
          * Do not change the layout of application storage. */
         state.lock = align(nir->info.shared_size, 4);
         nir->info.shared_size = state.lock + 4;
         nir_builder b = nir_builder_at(nir_before_impl(impl));
         nir_def *id = nir_load_local_invocation_index(&b);
         nir_if *first = nir_push_if(&b, nir_ieq_imm(&b, id, 0));
         nir_store_shared(&b, nir_imm_int(&b, 0), nir_imm_int(&b, state.lock),
                          .access = ACCESS_ATOMIC, .align_mul = 4, .write_mask = 1);
         nir_pop_if(&b, first);
         shared64_barrier(&b);
         nir_progress(true, impl, nir_metadata_none);
      }
   }
   bool progress = false;
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, lower_shared64,
            nir_metadata_none, &state);
   if (progress) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_dce);
   }
}

static void
optimize(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_var_copies);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_lower_pack);
      NIR_PASS(progress, nir, nir_shader_alu_pass, lower_norm_packing,
               nir_metadata_control_flow, NULL);
   } while (progress);
}

/*
 * A float's test for NaN or infinity as a test of its bits. Metal's compiler
 * takes a module with fast math, and a value made by an operation with
 * fast-math flags is one it may take as never NaN or infinite: then x != x
 * and |x| == inf are false before the shader runs, even where NIR asks for
 * them to be kept. Apple's public compiler writes isnan and isinf as tests
 * of the bits, (bits & ~sign) > exponent and == exponent, and so does this,
 * for each form NIR leaves the tests in: a != a, a == a, |a| == inf,
 * |a| != inf and |a| < inf.
 */
static bool
is_self_compare(nir_alu_instr *alu)
{
   return nir_alu_srcs_equal(alu, alu, 0, 1);
}

/* Whether source `i` is |a| and the other one infinity; *a is then a. */
static bool
is_abs_against_inf(nir_alu_instr *alu, unsigned i, nir_scalar *a)
{
   nir_scalar abs = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), i);
   nir_scalar other =
      nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1 - i);
   if (!nir_scalar_is_alu(abs) || nir_scalar_alu_op(abs) != nir_op_fabs ||
       !nir_scalar_is_const(other))
      return false;
   if (nir_scalar_as_float(other) != INFINITY)
      return false;
   *a = nir_scalar_chase_alu_src(abs, 0);
   return true;
}

static bool
lower_float_class(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.num_components != 1)
      return false;
   unsigned bits = nir_src_bit_size(alu->src[0].src);
   if (bits != 16 && bits != 32)
      return false;
   uint32_t magnitude = bits == 16 ? 0x7fff : 0x7fffffff;
   uint32_t exponent = bits == 16 ? 0x7c00 : 0x7f800000;
   b->cursor = nir_before_instr(&alu->instr);

   nir_def *top = nir_imm_intN_t(b, exponent, bits);
   nir_scalar a;
   nir_def *test = NULL;
   if ((alu->op == nir_op_fneu || alu->op == nir_op_feq) &&
       is_self_compare(alu)) {
      nir_def *m = nir_iand_imm(b, nir_mov_alu(b, alu->src[0], 1), magnitude);
      /* NaN: more than the exponent's bits all set. */
      test = alu->op == nir_op_fneu ? nir_ult(b, top, m) : nir_uge(b, top, m);
   } else if ((alu->op == nir_op_fneu || alu->op == nir_op_feq ||
               alu->op == nir_op_flt) &&
              is_abs_against_inf(alu, 0, &a)) {
      nir_def *m = nir_iand_imm(b, nir_mov_scalar(b, a), magnitude);
      test = alu->op == nir_op_feq    ? nir_ieq(b, m, top)
             : alu->op == nir_op_fneu ? nir_ine(b, m, top)
                                      : nir_ult(b, m, top);
   } else if ((alu->op == nir_op_fneu || alu->op == nir_op_feq) &&
              is_abs_against_inf(alu, 1, &a)) {
      nir_def *m = nir_iand_imm(b, nir_mov_scalar(b, a), magnitude);
      test = alu->op == nir_op_feq ? nir_ieq(b, m, top) : nir_ine(b, m, top);
   }
   if (!test)
      return false;
   nir_def_replace(&alu->def, test);
   return true;
}

static void
gather_interface(nir_shader *nir, struct air_shader_info *info)
{
   struct air_io_slot slots[AIR_IO_SLOTS];

   if (nir->info.stage == MESA_SHADER_VERTEX) {
      air_gather_io(nir, nir_var_shader_in, slots);
      for (unsigned i = VERT_ATTRIB_GENERIC0; i < AIR_IO_SLOTS; i++) {
         if (!slots[i].used || info->num_inputs == AIR_MAX_IO)
            continue;
         struct air_io *io = &info->inputs[info->num_inputs++];
         io->location = i - VERT_ATTRIB_GENERIC0;
         io->index = io->location;
         io->components = slots[i].components;
         io->base_type = slots[i].base_type;
         io->data_type =
            (slots[i].base_type == nir_type_float  ? 3
             : slots[i].base_type == nir_type_int ? 29
                                                  : 33) +
            slots[i].components - 1;
         snprintf(io->name, sizeof(io->name), "%s",
                  slots[i].name ? slots[i].name : "");
      }
      info->writes_point_size =
         nir->info.outputs_written & VARYING_BIT_PSIZ;
      info->reads_vertex_id =
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_VERTEX_ID) ||
         BITSET_TEST(nir->info.system_values_read,
                     SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
      info->reads_instance_id =
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID) ||
         BITSET_TEST(nir->info.system_values_read,
                     SYSTEM_VALUE_INSTANCE_INDEX);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      air_gather_io(nir, nir_var_shader_out, slots);
      for (unsigned i = FRAG_RESULT_DATA0; i <= FRAG_RESULT_DATA7; i++) {
         if (!slots[i].used)
            continue;
         struct air_io *io = &info->outputs[info->num_outputs++];
         io->location = i - FRAG_RESULT_DATA0;
         io->index = io->location;
         io->components = slots[i].components;
         io->base_type = slots[i].base_type;
         snprintf(io->name, sizeof(io->name), "%s",
                  slots[i].name ? slots[i].name : "");
      }
      info->writes_depth = slots[FRAG_RESULT_DEPTH].used;
      info->uses_discard = nir->info.fs.uses_discard;
   } else if (mesa_shader_stage_uses_workgroup(nir->info.stage)) {
      for (unsigned i = 0; i < 3; i++)
         info->local_size[i] = nir->info.workgroup_size[i];
   }
}

/* Which subgroup operations Metal has as one call of its own: a reduction or
 * a scan of 32 bits over the whole SIMD-group, of the operations below.
 * The rest NIR lowers to shuffles. */
static bool
lower_subgroups_filter(const nir_intrinsic_instr *intr, const void *data)
{
   bool scan = intr->intrinsic == nir_intrinsic_inclusive_scan ||
               intr->intrinsic == nir_intrinsic_exclusive_scan;
   if (intr->intrinsic != nir_intrinsic_reduce && !scan)
      return true;
   if (intr->def.bit_size != 32)
      return true;
   if (intr->intrinsic == nir_intrinsic_reduce &&
       nir_intrinsic_cluster_size(intr) != 0 &&
       nir_intrinsic_cluster_size(intr) < 32)
      return true;

   switch (nir_intrinsic_reduction_op(intr)) {
   case nir_op_iadd:
   case nir_op_fadd:
   case nir_op_imul:
   case nir_op_fmul:
      return false;
   case nir_op_imin:
   case nir_op_umin:
   case nir_op_fmin:
   case nir_op_imax:
   case nir_op_umax:
   case nir_op_fmax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      return scan;
   default:
      return true;
   }
}

/* Subgroups are Metal's SIMD-groups, 32 threads on Apple's GPUs, as
 * KosmicKrisp's msl_nir_lower_subgroups has them: a ballot is the 32 bits
 * of one word, and what Metal has no call for is made of shuffles. */
static const nir_lower_subgroups_options subgroups_options = {
   .filter = lower_subgroups_filter,
   .subgroup_size = 32,
   .ballot_bit_size = 32,
   .ballot_components = 1,
   .lower_to_scalar = true,
   .lower_vote_ieq = true,
   .lower_vote_feq = true,
   .lower_vote_bool_eq = true,
   .lower_subgroup_masks = true,
   .lower_relative_shuffle = true,
   .lower_shuffle_to_32bit = true,
   .lower_quad = true,
   .lower_rotate_to_shuffle = true,
   .lower_rotate_clustered_to_shuffle = true,
   .lower_inverse_ballot = true,
   .lower_reduce = true,
   .lower_boolean_reduce = true,
   .lower_boolean_shuffle = true,
};

static bool
has_function_temp_vars(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      if (!exec_list_is_empty(&impl->locals))
         return true;
   }
   return false;
}

static bool
uses_scratch(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_scratch ||
             op == nir_intrinsic_store_scratch)
            return true;
      }
   }
   return false;
}

/* How wide the derefs of the function's own memory are: 64 bits in an
 * OpenCL C kernel, 32 in Vulkan's shaders. */
static unsigned
function_temp_deref_bits(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->modes & nir_var_function_temp)
            return deref->def.bit_size;
      }
   }
   return 32;
}

/*
 * What a Vulkan driver lowers before its back end and airc has no driver
 * for: a subpass input, read as a texture at the fragment's place, which
 * is what SPIRV-Cross makes of one for a Mac (a texture2d read at
 * gl_FragCoord.xy); and the view's index, 0 where there is no multiview.
 * KosmicKrisp lowers both itself, so in the guest none is left.
 */
static bool
is_subpass(const struct glsl_type *type)
{
   type = glsl_without_array(type);
   return glsl_type_is_image(type) &&
          glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_SUBPASS;
}

static bool
lower_driver_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   if (intr->intrinsic == nir_intrinsic_load_view_index) {
      nir_def_replace(&intr->def, nir_imm_int(b, 0));
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_image_deref_load)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_SUBPASS)
      return false;
   nir_def *place = nir_f2i32(b, nir_trim_vector(b, nir_load_frag_coord(b), 2));
   nir_def *coord = nir_iadd(b, place, nir_trim_vector(b, intr->src[1].ssa, 2));
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_intrinsic_dest_type(intr);
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   nir_def_replace(&intr->def,
                   nir_trim_vector(b, &tex->def, intr->def.num_components));
   return true;
}

static bool
lower_driver_things(nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_driver_intrinsic,
                                              nir_metadata_control_flow, NULL);
   bool retyped = false;
   nir_foreach_variable_with_modes(var, nir, nir_var_image) {
      if (!is_subpass(var->type))
         continue;
      const struct glsl_type *texture = glsl_texture_type(
         GLSL_SAMPLER_DIM_2D, false,
         glsl_get_sampler_result_type(glsl_without_array(var->type)));
      var->type = glsl_type_wrap_in_arrays(texture, var->type);
      var->data.mode = nir_var_uniform;
      retyped = true;
   }
   if (retyped) {
      nir_fixup_deref_modes(nir);
      nir_fixup_deref_types(nir);
   }
   return progress || retyped;
}

static bool
lower_io_stores_to_return_block(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *last = nir_impl_last_block(impl);

   struct {
      unsigned loc;
      unsigned dual;
      unsigned bit_size;
      nir_alu_type src_type;
      unsigned base;
      nir_io_semantics sem;
      bool outside_last;
      bool skip;
      nir_variable *var;
      unsigned mask;
   } slots[64] = {0};
   unsigned num_slots = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             !nir_src_is_const(intr->src[1]))
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         unsigned loc = sem.location + nir_src_as_uint(intr->src[1]);
         unsigned dual = (nir->info.stage == MESA_SHADER_FRAGMENT)
                            ? sem.dual_source_blend_index
                            : 0;

         int idx = -1;
         for (unsigned i = 0; i < num_slots; i++) {
            if (slots[i].loc == loc && slots[i].dual == dual) {
               idx = (int)i;
               break;
            }
         }
         if (idx < 0) {
            if (num_slots >= ARRAY_SIZE(slots))
               continue;
            idx = (int)num_slots++;
            slots[idx].loc = loc;
            slots[idx].dual = dual;
            slots[idx].bit_size = intr->src[0].ssa->bit_size;
            slots[idx].src_type = nir_intrinsic_src_type(intr);
            slots[idx].base = nir_intrinsic_base(intr);
            slots[idx].sem = sem;
            slots[idx].sem.location = loc;
            slots[idx].sem.num_slots = 1;
         }

         unsigned bit_size = intr->src[0].ssa->bit_size;
         if ((bit_size != 16 && bit_size != 32) ||
             slots[idx].bit_size != bit_size)
            slots[idx].skip = true;
         if (block != last)
            slots[idx].outside_last = true;
      }
   }

   bool any = false;
   for (unsigned i = 0; i < num_slots; i++) {
      if (slots[i].outside_last && !slots[i].skip) {
         enum glsl_base_type base_type =
            slots[i].bit_size == 16 ? GLSL_TYPE_UINT16 : GLSL_TYPE_UINT;
         slots[i].var = nir_local_variable_create(
            impl, glsl_vector_type(base_type, 4), "air_out_tmp");
         any = true;
      }
   }
   if (!any)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             !nir_src_is_const(intr->src[1]))
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         unsigned loc = sem.location + nir_src_as_uint(intr->src[1]);
         unsigned dual = (nir->info.stage == MESA_SHADER_FRAGMENT)
                            ? sem.dual_source_blend_index
                            : 0;

         int idx = -1;
         for (unsigned i = 0; i < num_slots; i++) {
            if (slots[i].loc == loc && slots[i].dual == dual) {
               idx = (int)i;
               break;
            }
         }
         if (idx < 0 || !slots[idx].var)
            continue;

         unsigned first = nir_intrinsic_component(intr);
         unsigned wmask = nir_intrinsic_write_mask(intr);
         nir_def *src = intr->src[0].ssa;
         nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));

         nir_def *ch[4];
         for (unsigned c = 0; c < 4; c++) {
            if (c >= first && c < first + src->num_components &&
                (wmask & BITFIELD_BIT(c - first))) {
               ch[c] = nir_channel(&b, src, c - first);
            } else {
               ch[c] = nir_undef(&b, 1, slots[idx].bit_size);
            }
         }

         unsigned shifted = (wmask << first) & 0xfu;
         if (shifted) {
            nir_store_var(&b, slots[idx].var, nir_vec(&b, ch, 4), shifted);
            slots[idx].mask |= shifted;
         }
         nir_instr_remove(&intr->instr);
      }
   }

   nir_builder b = nir_builder_at(nir_after_block_before_jump(last));
   for (unsigned i = 0; i < num_slots; i++) {
      if (!slots[i].var || !slots[i].mask)
         continue;
      nir_def *val = nir_load_var(&b, slots[i].var);
      unsigned first = ffs(slots[i].mask) - 1;
      unsigned count = util_last_bit(slots[i].mask) - first;
      nir_def *packed = nir_channels(&b, val, BITFIELD_RANGE(first, count));
      nir_store_output(&b, packed, nir_imm_int(&b, 0),
                       .base = slots[i].base,
                       .component = first,
                       .write_mask = slots[i].mask >> first,
                       .src_type = slots[i].src_type,
                       .io_semantics = slots[i].sem);
   }

   return nir_progress(true, impl, nir_metadata_control_flow);
}

/* Metal exposes an instance ID but no intersection function table offset.
 * Look up the TLAS by its 64-bit resource ID, then index its array of
 * function_offset words by Metal instance ID. See README.md for the ABI. */
static nir_def *
query_sbt_index(nir_builder *b, struct lower_state *state, nir_def *scene,
                nir_def *instance)
{
   nir_def *table;
   if (state->query_sbt_offset) {
      nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
      table = nir_load_global_constant(
         b, 1, 64, nir_iadd_imm(b, root, state->query_sbt_offset), .align_mul = 8);
   } else {
      /* The standalone binding gets its slot in assign_slots. */
      table = nir_load_buffer_ptr_kk(b, 1, 64, .binding = UINT32_MAX);
   }
   nir_variable *lo = nir_local_variable_create(b->impl, glsl_uint_type(), "lo");
   nir_variable *hi = nir_local_variable_create(b->impl, glsl_uint_type(), "hi");
   nir_variable *result = nir_local_variable_create(b->impl, glsl_uint_type(), "offset");
   nir_store_var(b, result, nir_imm_int(b, 0), 1);
   nir_if *has_table = nir_push_if(b, nir_ine_imm(b, table, 0));
   nir_store_var(b, lo, nir_imm_int(b, 0), 1);
   nir_store_var(b, hi, nir_load_global(b, 1, 32, table, .align_mul = 8), 1);

   nir_loop *loop = nir_push_loop(b);
   nir_def *left = nir_load_var(b, lo);
   nir_def *right = nir_load_var(b, hi);
   nir_if *miss = nir_push_if(b, nir_uge(b, left, right));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, miss);
   nir_def *mid = nir_iadd(b, left, nir_ushr_imm(b, nir_isub(b, right, left), 1));
   nir_def *at = nir_iadd(b, nir_iadd_imm(b, table, 8),
                          nir_ishl_imm(b, nir_u2u64(b, mid), 4));
   nir_def *key = nir_load_global(b, 1, 64, at, .align_mul = 8);
   nir_if *hit = nir_push_if(b, nir_ieq(b, key, scene));
   nir_def *offsets = nir_load_global(b, 1, 64, nir_iadd_imm(b, at, 8),
                                      .align_mul = 8);
   nir_if *has_offsets = nir_push_if(b, nir_ine_imm(b, offsets, 0));
   nir_def *addr = nir_iadd(b, offsets, nir_u2u64(b, nir_ishl_imm(b, instance, 2)));
   nir_def *offset = nir_load_global(b, 1, 32, addr, .align_mul = 4);
   nir_store_var(b, result, nir_iand_imm(b, offset, 0xffffff), 1);
   nir_pop_if(b, has_offsets);
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, hit);
   nir_def *less = nir_ult(b, key, scene);
   nir_store_var(b, lo, nir_bcsel(b, less, nir_iadd_imm(b, mid, 1), left), 1);
   nir_store_var(b, hi, nir_bcsel(b, less, right, mid), 1);
   nir_pop_loop(b, loop);
   nir_pop_if(b, has_table);
   return nir_load_var(b, result);
}

/* Flatten each deref from the innermost subscript outwards. A traversal
 * object stays opaque to NIR, while the auxiliary values are ordinary
 * locals, so splitting and promoting constant elements works as usual.
 *
 * SkipAABBs never reaches Metal: on Apple10, culling bounding boxes while
 * the rays of a SIMD group differ in their forced opacity damages the
 * candidates of the whole group (intersection type 3, another primitive's
 * ID, distance and barycentrics). Metal hands every box to the shader as a
 * candidate and never commits one itself, so passing over them in proceed
 * is the same as culling them. */
static bool
number_query(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!nir_intrinsic_is_ray_query(intr->intrinsic))
      return false;
   struct lower_state *state = data;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *index = nir_imm_int(b, 0);
   unsigned stride = 1;
   while (deref && deref->deref_type == nir_deref_type_array) {
      nir_def *subscript = nir_u2u32(b, deref->arr.index.ssa);
      index = nir_iadd(b, index, nir_imul_imm(b, subscript, stride));
      deref = nir_deref_instr_parent(deref);
      stride *= glsl_get_length(deref->type);
   }
   if (!deref || deref->deref_type != nir_deref_type_var ||
       !deref->var->data.ray_query) {
      fail(state, "unsupported ray query deref");
      return false;
   }
   index = nir_iadd_imm(b, index, deref->var->index);
   nir_src_rewrite(&intr->src[0], index);
   if (intr->intrinsic == nir_intrinsic_rq_initialize) {
      if (state->query_flags)
         nir_store_array_var(b, state->query_flags, index, intr->src[2].ssa, 1);
      if (state->query_scenes)
         nir_store_array_var(b, state->query_scenes, index, intr->src[1].ssa, 1);
      if (state->query_skip_boxes) {
         nir_def *ray_flags = intr->src[2].ssa;
         nir_store_array_var(b, state->query_skip_boxes, index,
            nir_iand_imm(b, ray_flags, SpvRayFlagsSkipAABBsKHRMask), 1);
         nir_src_rewrite(&intr->src[2],
            nir_iand_imm(b, ray_flags, ~SpvRayFlagsSkipAABBsKHRMask));
      }
   } else if (intr->intrinsic == nir_intrinsic_rq_proceed &&
              state->query_skip_boxes) {
      nir_intrinsic_instr **slot =
         util_dynarray_grow(&state->skip_proceeds, nir_intrinsic_instr *, 1);
      if (!slot) {
         fail(state, "out of memory");
         return false;
      }
      *slot = intr;
   } else if (intr->intrinsic == nir_intrinsic_rq_load) {
      switch (nir_intrinsic_ray_query_value(intr)) {
      case nir_ray_query_value_flags:
         nir_def_replace(&intr->def, nir_load_array_var(b, state->query_flags, index));
         break;
      case nir_ray_query_value_intersection_instance_sbt_index: {
         nir_def *scene = nir_load_array_var(b, state->query_scenes, index);
         nir_def *instance = nir_rq_load(b, 1, 32, index,
            .ray_query_value = nir_ray_query_value_intersection_instance_id,
            .committed = nir_intrinsic_committed(intr));
         nir_def_replace(&intr->def, query_sbt_index(b, state, scene, instance));
         break;
      }
      default:
         break;
      }
   }
   return true;
}

/* A clipped triangle may be split across SIMD groups, even inside a
 * single quad. Only use the shuffle path when every possible position
 * store can be proved inside the homogeneous clip volume. */
static bool
rate_position_inside(const nir_intrinsic_instr *intr)
{
   if (intr->num_components != 4 || nir_intrinsic_component(intr) ||
       nir_intrinsic_write_mask(intr) != 0xf ||
       nir_intrinsic_src_type(intr) != nir_type_float32 ||
       !nir_src_is_const(intr->src[0]))
      return false;

   const nir_const_value *p = nir_src_as_const_value(intr->src[0]);
   float w = p[3].f32;
   return isfinite(w) && w > 0 && fabsf(p[0].f32) <= w &&
          fabsf(p[1].f32) <= w && p[2].f32 >= 0 && p[2].f32 <= w;
}

/* Single-sample experiment. Reserve one flat field in the linked mesh/fragment
 * pair. Rates are SPIR-V ShadingRate masks, independent of Metal's rate
 * maps, which would change the rasterization of every primitive. */
bool
air_nir_lower_primitive_rate(nir_shader *nir, bool linked, bool marker,
                             nir_block **fragment_body)
{
   const unsigned slot = VARYING_SLOT_VAR31;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (nir->info.stage == MESA_SHADER_MESH) {
      if ((!marker && (nir->info.outputs_written & BITFIELD64_BIT(slot))) ||
          nir->info.mesh.primitive_type != MESA_PRIM_TRIANGLES ||
          nir->info.clip_distance_array_size || nir->info.cull_distance_array_size)
         return false;
      bool written = false, position = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_per_vertex_output) {
               unsigned location = nir_intrinsic_io_semantics(intr).location;
               if (location == VARYING_SLOT_POS) {
                  if (!rate_position_inside(intr))
                     return false;
                  position = true;
               } else if (location == VARYING_SLOT_CLIP_DIST0 ||
                          location == VARYING_SLOT_CLIP_DIST1) {
                  return false;
               }
               continue;
            }
            if (intr->intrinsic != nir_intrinsic_store_per_primitive_output)
               continue;
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.location != (marker ? slot : VARYING_SLOT_PRIMITIVE_SHADING_RATE))
               continue;
            if (intr->num_components != 1 || nir_intrinsic_component(intr) ||
                nir_intrinsic_src_type(intr) != nir_type_int32)
               return false;
            sem.location = slot;
            nir_intrinsic_set_io_semantics(intr, sem);

            written = true;
         }
      }
      nir_shader_gather_info(nir, impl);
      return written && position;
   }

   if (nir->info.stage != MESA_SHADER_FRAGMENT ||
       (!marker && (nir->info.inputs_read & BITFIELD64_BIT(slot))) ||
       nir->info.fs.early_fragment_tests ||
       nir->info.fs.needs_full_quad_helper_invocations ||
       nir->info.fs.needs_coarse_quad_helper_invocations ||
       nir->info.fs.uses_sample_shading)
      return false;

   /* Keep the complete structured program, including phis and loops,
    * inside the elected lane. Only final colour exports may escape.
    * Interpolated inputs and derivatives need a coarse neighbourhood. */
   nir_intrinsic_instr *stores[8];
   unsigned count = 0;
   bool marked = false, demote = false, loop = false;
   nir_foreach_block(block, impl) {
      loop |= nir_block_get_following_loop(block) != NULL;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_alu ||
             instr->type == nir_instr_type_phi ||
             instr->type == nir_instr_type_undef)
            continue;
         if (instr->type == nir_instr_type_jump &&
             (nir_instr_as_jump(instr)->type == nir_jump_break ||
              nir_instr_as_jump(instr)->type == nir_jump_continue))
            continue;
         if (instr->type != nir_instr_type_intrinsic)
            return false;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_primitive_input:
            if (!nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]))
               return false;
            if (nir_intrinsic_io_semantics(intr).location != slot)
               break;
            if (!marker || intr->num_components != 1 || intr->def.bit_size != 32 ||
                nir_intrinsic_component(intr))
               return false;
            marked = true;
            break;
         case nir_intrinsic_load_frag_shading_rate:
            if (marker)
               return false;
            break;
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
            demote = true;
            break;
         case nir_intrinsic_global_atomic:
         case nir_intrinsic_store_global:
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_store_ssbo:
            /* Deferring demote must not make any later write visible. */
            if (demote)
               return false;
            break;
         case nir_intrinsic_load_front_face:
         case nir_intrinsic_load_push_constant:
         case nir_intrinsic_load_ubo:
         case nir_intrinsic_vulkan_resource_index:
         case nir_intrinsic_load_vulkan_descriptor:
         case nir_intrinsic_load_global:
         case nir_intrinsic_load_ssbo:
            break;
         case nir_intrinsic_store_output: {
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            unsigned n = intr->num_components;
            nir_alu_type type = nir_intrinsic_src_type(intr);
            if (block != nir_impl_last_block(impl) || count >= ARRAY_SIZE(stores) ||
                sem.location < FRAG_RESULT_DATA0 || sem.location > FRAG_RESULT_DATA7 ||
                sem.dual_source_blend_index || nir_intrinsic_component(intr) ||
                !n || n > 4 || nir_intrinsic_write_mask(intr) != BITFIELD_MASK(n) ||
                (type != nir_type_float32 && type != nir_type_int32 && type != nir_type_uint32) ||
                !nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]))
               return false;
            stores[count++] = intr;
            break;
         }
         default:
            return false;
         }
      }
   }
   if (!count || (marker && !marked) || (loop && demote))
      return false;

   nir_cf_list body;
   nir_cf_list_extract(&body, &impl->body);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *zero = nir_imm_int(&b, 0);
   nir_variable *discarded = NULL;
   if (demote) {
      discarded = nir_local_variable_create(impl, glsl_uint_type(), "coarse_discard");
      nir_store_var(&b, discarded, zero, 1);
   }
   nir_io_semantics sem = {.location = slot, .num_slots = 1};
   nir_def *raw;
   if (linked) {
      raw = nir_load_per_primitive_input(&b, 1, 32, zero,
                                         .dest_type = nir_type_int32, .io_semantics = sem);
   } else {
      nir_variable *input = nir_variable_create(nir, nir_var_shader_in,
                                                glsl_int_type(), "primitive_rate");
      input->data.location = slot;
      input->data.interpolation = INTERP_MODE_FLAT;
      input->data.per_primitive = true;
      raw = nir_load_input(&b, 1, 32, zero, .dest_type = nir_type_int32, .io_semantics = sem);
   }
   nir_def *x = nir_b2i32(&b, nir_ine_imm(&b, nir_iand_imm(&b, raw, 12), 0));
   nir_def *y = nir_b2i32(&b, nir_ine_imm(&b, nir_iand_imm(&b, raw, 3), 0));
   nir_def *rate = nir_ior(&b, nir_ishl_imm(&b, x, 2), y);

   /* The M5 numbers lanes within each quad by x + 2*y. Choose a covered
    * lane in the same row, column or quad, including at primitive edges.
    * In an all-helper group no lane executes the body. */
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *live = nir_inot(&b, nir_is_helper_invocation(&b, 1));
   nir_def *mask = nir_ior(&b, x, nir_ishl_imm(&b, y, 1));
   nir_def *base = nir_iand(&b, lane, nir_inot(&b, mask));
   nir_def *rows = nir_ior_imm(&b, nir_ishl_imm(&b, y, 2), 1);
   nir_def *cols = nir_ior_imm(&b, nir_ishl_imm(&b, x, 1), 1);
   nir_def *group = nir_ishl(&b, nir_imul(&b, rows, cols), base);
   nir_def *active = nir_iand(&b, nir_ballot(&b, 1, 32, live), group);
   /* Set the lowest bit of the group as a fallback for all-helper groups. */
   nir_def *fallback = nir_ishl(&b, nir_imm_int(&b, 1), base);
   nir_def *highest = nir_uclz(&b, nir_ior(&b, active, fallback));
   nir_def *leader = nir_isub(&b, nir_imm_int(&b, 31), highest);
   /* Shuffles transport the original 32-bit words. Leave format
    * conversion and any widening to the normal colour export path. */
   nir_def *black[ARRAY_SIZE(stores)];
   for (unsigned i = 0; i < count; i++)
      black[i] = nir_imm_zero(&b, stores[i]->num_components, 32);
   nir_if *guard = nir_push_if(&b, nir_iand(&b, live, nir_ieq(&b, lane, leader)));
   b.cursor = nir_cf_reinsert(&body, b.cursor);
   if (fragment_body)
      *fragment_body = nir_if_first_then_block(guard);
   nir_pop_if(&b, guard);

   nir_def *values[ARRAY_SIZE(stores)];
   for (unsigned i = 0; i < count; i++)
      values[i] = nir_if_phi(&b, stores[i]->src[0].ssa, black[i]);
   /* Keep the leader active for all shuffles. Apply its discard to the
    * entire fragment only after the values have been distributed. */
   nir_def *discard_group = demote ? nir_shuffle(&b, nir_load_var(&b, discarded), leader) : NULL;
   for (unsigned i = 0; i < count; i++) {
      unsigned n = stores[i]->num_components;
      nir_def *rgba[4];
      for (unsigned c = 0; c < n; c++)
         rgba[c] = nir_shuffle(&b, nir_channel(&b, values[i], c), leader);
      nir_def *result = nir_vec(&b, rgba, n);
      nir_src_rewrite(&stores[i]->src[0], result);
      nir_src_rewrite(&stores[i]->src[1], zero);
   }

   if (demote) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_demote &&
                intr->intrinsic != nir_intrinsic_demote_if)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *kill = intr->intrinsic == nir_intrinsic_demote ?
               nir_imm_int(&b, 1) : nir_b2i32(&b, intr->src[0].ssa);
            nir_store_var(&b, discarded, nir_ior(&b, nir_load_var(&b, discarded), kill), 1);
            nir_instr_remove(instr);
         }
      }
      b.cursor = nir_after_impl(impl);
      nir_demote_if(&b, nir_ine_imm(&b, discard_group, 0));
   }
   for (unsigned i = 0; i < count; i++)
      nir_instr_move(nir_after_impl(impl), &stores[i]->instr);

   /* The new raw load is the source of the rate. Replace only original
    * built-ins or the diagnostic field, leaving other flat inputs intact. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic || instr == nir_def_instr(raw))
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_frag_shading_rate ||
             (marker && intr->intrinsic == nir_intrinsic_load_per_primitive_input &&
              nir_intrinsic_io_semantics(intr).location == slot)) {
            nir_def_replace(&intr->def, rate);
         } else if (!linked && intr->intrinsic == nir_intrinsic_load_per_primitive_input) {
            /* Standalone airc has no later kk_air pass for flat fields. */
            b.cursor = nir_before_instr(instr);
            nir_def *flat = nir_load_input(
               &b, intr->def.num_components, intr->def.bit_size, zero,
               .base = nir_intrinsic_base(intr), .component = nir_intrinsic_component(intr),
               .dest_type = nir_intrinsic_dest_type(intr), .io_semantics = nir_intrinsic_io_semantics(intr));
            nir_def_replace(&intr->def, flat);
         }
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   if (demote) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   nir_shader_gather_info(nir, impl);
   nir_validate_shader(nir, "after primitive shading rate");
   return true;
}

static bool
lower_mesh_inner_indirect_store(nir_builder *b, nir_intrinsic_instr *intr,
                                UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref || !nir_deref_mode_is(deref, nir_var_shader_out))
      return false;

   nir_deref_path path;
   nir_deref_path_init(&path, deref, NULL);
   if (path.path[0]->deref_type != nir_deref_type_var ||
       !path.path[1] || path.path[1]->deref_type != nir_deref_type_array) {
      nir_deref_path_finish(&path);
      return false;
   }

   unsigned split = 0;
   for (unsigned i = 2; path.path[i]; ++i) {
      if (path.path[i]->deref_type == nir_deref_type_array &&
          !nir_src_is_const(path.path[i]->arr.index)) {
         split = i;
         break;
      }
   }
   if (!split || !glsl_type_is_array(path.path[split - 1]->type)) {
      nir_deref_path_finish(&path);
      return false;
   }
   for (unsigned j = split + 1; path.path[j]; ++j) {
      if (path.path[j]->deref_type != nir_deref_type_struct &&
          path.path[j]->deref_type != nir_deref_type_array) {
         nir_deref_path_finish(&path);
         return false;
      }
   }

   unsigned len = glsl_get_length(path.path[split - 1]->type);
   if (!len) {
      nir_deref_path_finish(&path);
      return false;
   }
   nir_def *idx = path.path[split]->arr.index.ssa;
   nir_def *val = intr->src[1].ssa;
   unsigned wrmask = nir_intrinsic_write_mask(intr);
   enum gl_access_qualifier access = nir_intrinsic_access(intr);

   b->cursor = nir_before_instr(&intr->instr);
   for (unsigned k = 0; k < len; ++k) {
      nir_push_if(b, nir_ieq_imm(b, idx, k));
      nir_deref_instr *cur =
         nir_build_deref_array_imm(b, path.path[split - 1], k);
      for (unsigned j = split + 1; path.path[j]; ++j) {
         nir_deref_instr *d = path.path[j];
         if (d->deref_type == nir_deref_type_struct)
            cur = nir_build_deref_struct(b, cur, d->strct.index);
         else if (d->deref_type == nir_deref_type_array)
            cur = nir_build_deref_array(b, cur, d->arr.index.ssa);
         else
            UNREACHABLE("unexpected mesh output deref");
      }
      nir_store_deref_with_access(b, cur, val, wrmask, access);
      nir_pop_if(b, NULL);
   }
   nir_instr_remove(&intr->instr);
   nir_deref_path_finish(&path);
   return true;
}

static bool
lower_per_primitive_input(nir_builder *b, nir_intrinsic_instr *intr,
                          UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_per_primitive_input)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = nir_load_input(
      b, intr->def.num_components, intr->def.bit_size, intr->src[0].ssa,
      .base = nir_intrinsic_base(intr),
      .component = nir_intrinsic_component(intr),
      .dest_type = nir_intrinsic_dest_type(intr),
      .io_semantics = nir_intrinsic_io_semantics(intr));
   nir_def_replace(&intr->def, value);
   return true;
}

/* A sparse read's def has the residency code behind its value: up to five
 * components, of two kinds. nir_to_air keeps the two apart and takes them from
 * ALU instructions that name one or the other. */
static bool
is_sparse_read(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return nir_instr_as_tex(instr)->is_sparse;
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_bindless_image_sparse_load;
}

static uint8_t
one_component(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return 1; /* every phi of the shader */
   const nir_alu_instr *alu = nir_instr_as_alu((nir_instr *)instr);
   if (alu->def.num_components > 4)
      return 1;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      if (is_sparse_read(nir_def_instr(alu->src[i].src.ssa)))
         return 1;
   return 0;
}

/* What a phi leaves of such a vector is a vec5 of its parts. An instruction
 * that takes several of them at once gets a vector of those alone. */
static bool
narrow_sources(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   bool progress = false;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      nir_def *def = alu->src[i].src.ssa;
      if (def->num_components <= 4 || is_sparse_read(nir_def_instr(def)))
         continue;
      const unsigned n = nir_ssa_alu_instr_src_components(alu, i);
      if (n == 1 && alu->op == nir_op_mov)
         continue;
      nir_def *c[NIR_MAX_VEC_COMPONENTS];
      b->cursor = nir_before_instr(&alu->instr);
      for (unsigned j = 0; j < n; j++)
         c[j] = nir_channel(b, def, alu->src[i].swizzle[j]);
      nir_src_rewrite(&alu->src[i].src, nir_vec(b, c, n));
      for (unsigned j = 0; j < n; j++)
         alu->src[i].swizzle[j] = j;
      progress = true;
   }
   return progress;
}

static void
split_sparse_reads(nir_shader *nir)
{
   bool any = false;
   nir_foreach_function_impl(impl, nir)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            any |= is_sparse_read(instr);
   if (!any)
      return;
   NIR_PASS(_, nir, nir_lower_phis_to_scalar, one_component, NULL);
   NIR_PASS(_, nir, nir_lower_alu_width, one_component, NULL);
   NIR_PASS(_, nir, nir_shader_alu_pass, narrow_sources, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
}

bool
air_lower_nir(nir_shader *nir, const struct air_options *options,
              struct air_shader_info *info, char **error)
{
   struct lower_state state = {.info = info};

   memset(info, 0, sizeof(*info));
   info->stage = nir->info.stage;
   snprintf(info->function, sizeof(info->function), "%s",
            options->function ? options->function : "main0");
   *error = NULL;

   if (nir->info.stage != MESA_SHADER_VERTEX &&
       nir->info.stage != MESA_SHADER_FRAGMENT &&
       nir->info.stage != MESA_SHADER_COMPUTE &&
       nir->info.stage != MESA_SHADER_TASK && nir->info.stage != MESA_SHADER_MESH) {
      *error = strdup("unsupported AIR shader stage");
      return false;
   }
   if (nir->info.stage == MESA_SHADER_MESH &&
       ((nir->info.mesh.primitive_type != MESA_PRIM_POINTS &&
         nir->info.mesh.primitive_type != MESA_PRIM_LINES &&
         nir->info.mesh.primitive_type != MESA_PRIM_TRIANGLES) ||
        nir->info.mesh.max_vertices_out > 256 ||
        nir->info.mesh.max_primitives_out > 256)) {
      *error = strdup("unsupported mesh topology or more than 256 vertices or primitives");
      return false;
   }
   if ((nir->info.stage == MESA_SHADER_MESH || nir->info.stage == MESA_SHADER_TASK) &&
       nir->info.task_payload_size > 16384) {
      *error = strdup("mesh payload exceeds 16 KiB");
      return false;
   }
   /* Derefs that nothing uses go first. A driver that reaches its bindings
    * through memory may have taken the variables out already, as
    * KosmicKrisp's kk_air.c does with an image whose loads and stores are
    * bindless: a dead deref_var of it is left, names a variable the shader
    * no longer has, and fails NIR's validation after the first pass that
    * changes something. */
   NIR_PASS(_, nir, nir_remove_dead_derefs);

   /* NIR whose inputs and outputs are intrinsics already, as a Vulkan
    * driver's lowering leaves it, keeps its io variables only to say what
    * the interface is: nothing reads or writes them. */
   bool io_lowered = nir->info.io_lowered;
   if (!io_lowered && nir->info.stage != MESA_SHADER_MESH)
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
               nir_shader_get_entrypoint(nir), nir_var_shader_out);
   else if (nir->info.stage != MESA_SHADER_MESH)
      NIR_PASS(_, nir, lower_io_stores_to_return_block);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(nir)) {
      if (var->data.ray_query) {
         if (!options->ray_query) {
            *error = strdup("ray query disabled");
            return false;
         }
         if (info->num_ray_queries == UINT32_MAX) {
            *error = strdup("too many ray queries");
            return false;
         }
         unsigned count = 1;
         for (const struct glsl_type *t = var->type; glsl_type_is_array(t);
              t = glsl_get_array_element(t)) {
            unsigned length = glsl_get_length(t);
            if (!length || length > (UINT32_MAX - info->num_ray_queries) / count) {
               *error = strdup("invalid ray query array size");
               return false;
            }
            count *= length;
         }
         var->index = info->num_ray_queries;
         info->num_ray_queries += count;
      }
   }
   if (info->num_ray_queries) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      bool flags = false, skip_boxes = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_rq_initialize)
               skip_boxes |= !nir_src_is_const(intr->src[2]) ||
                  (nir_src_as_uint(intr->src[2]) & SpvRayFlagsSkipAABBsKHRMask);
            if (intr->intrinsic != nir_intrinsic_rq_load)
               continue;
            nir_ray_query_value value = nir_intrinsic_ray_query_value(intr);
            flags |= value == nir_ray_query_value_flags;
            info->uses_query_sbt |=
               value == nir_ray_query_value_intersection_instance_sbt_index;
         }
      }
      if (flags)
         state.query_flags = nir_local_variable_create(impl,
            glsl_array_type(glsl_uint_type(), info->num_ray_queries, 0), "ray_flags");
      if (skip_boxes)
         state.query_skip_boxes = nir_local_variable_create(impl,
            glsl_array_type(glsl_uint_type(), info->num_ray_queries, 0), "ray_skip_boxes");
      if (info->uses_query_sbt) {
         state.query_sbt_offset = options->query_sbt_offset;
         state.query_scenes = nir_local_variable_create(impl,
            glsl_array_type(glsl_uint64_t_type(), info->num_ray_queries, 0), "ray_scenes");
      }
      util_dynarray_init(&state.skip_proceeds, NULL);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, number_query,
               nir_metadata_none, &state);
      if (!state.error && state.skip_proceeds.size > 0) {
         nir_builder b = nir_builder_create(impl);
         util_dynarray_foreach(&state.skip_proceeds, nir_intrinsic_instr *, p) {
            nir_intrinsic_instr *intr = *p;
            b.cursor = nir_before_instr(&intr->instr);
            nir_def *index = intr->src[0].ssa;
            nir_def *skip = nir_ine_imm(&b,
               nir_load_array_var(&b, state.query_skip_boxes, index), 0);
            nir_variable *more =
               nir_local_variable_create(impl, glsl_bool_type(), "ray_more");
            nir_loop *loop = nir_push_loop(&b);
            nir_def *proceed = nir_rq_proceed(&b, 1, index);
            nir_store_var(&b, more, proceed, 1);
            nir_break_if(&b, nir_inot(&b, proceed));
            nir_break_if(&b, nir_inot(&b, skip));
            nir_def *type = nir_rq_load(&b, 1, 32, index,
               .ray_query_value = nir_ray_query_value_intersection_type,
               .committed = false);
            nir_break_if(&b, nir_ine_imm(&b, type, 1));
            nir_pop_loop(&b, loop);
            nir_def_replace(&intr->def, nir_load_var(&b, more));
         }
         nir_progress(true, impl, nir_metadata_none);
      }
      util_dynarray_fini(&state.skip_proceeds);
      if (state.error) {
         *error = state.error;
         return false;
      }
   }
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, lower_driver_things);
   if (nir->info.stage == MESA_SHADER_COMPUTE ||
       nir->info.stage == MESA_SHADER_TASK ||
       nir->info.stage == MESA_SHADER_MESH) {
      /* A dispatch starts at 0: no base for a thread's or a group's place. */
      const nir_lower_compute_system_values_options options = {0};
      NIR_PASS(_, nir, nir_lower_compute_system_values, &options);
   }
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroups_options);

   /* A variable that is still in memory is an array indexed by something
    * that is not a constant. Those of more bytes than the caller says go to
    * the function's own memory. Each read and write of the rest becomes a
    * choice among the elements, and then it is a value like the rest.
    * Mesh outputs are arrayed by vertex/primitive index and lowered directly
    * to indexed per-vertex/per-primitive stores: do not explode the outer
    * array into a 256-leaf if-else tree. */
   if (options->scratch_threshold)
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, options->scratch_threshold,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   nir_variable_mode indirect_modes =
      nir_var_function_temp | nir_var_shader_in |
      (nir->info.stage == MESA_SHADER_MESH ? 0 : nir_var_shader_out);
   if (nir->info.stage == MESA_SHADER_MESH && !io_lowered) {
      NIR_PASS(_, nir, nir_split_per_member_structs);
      NIR_PASS(_, nir, nir_lower_array_deref_of_vec, nir_var_shader_out, NULL,
               nir_lower_direct_array_deref_of_vec_load |
               nir_lower_indirect_array_deref_of_vec_load |
               nir_lower_direct_array_deref_of_vec_store |
               nir_lower_indirect_array_deref_of_vec_store);
      bool lowered;
      do {
         lowered = false;
         NIR_PASS(lowered, nir, nir_shader_intrinsics_pass,
                  lower_mesh_inner_indirect_store, nir_metadata_none, NULL);
      } while (lowered);
   }
   NIR_PASS(_, nir, nir_split_array_vars, indirect_modes);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            indirect_modes, UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   const nir_lower_tex_options tex_options = {
      .lower_txp = ~0,
      .lower_invalid_implicit_lod = true,
   };
   NIR_PASS(_, nir, nir_lower_tex, &tex_options);

   optimize(nir);

   NIR_PASS(_, nir, nir_remove_dead_variables,
            (io_lowered ? 0 : nir_var_shader_in | nir_var_shader_out) |
               nir_var_system_value | nir_var_function_temp |
               nir_var_mem_push_const,
            NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   gather_interface(nir, info);

   /* Bindings: find them, give each a slot, and put its entry's number
    * where the instructions name a descriptor. */
   nir_shader_tex_pass(nir, gather_tex, nir_metadata_all, &state);
   nir_shader_intrinsics_pass(nir, gather_intrinsic, nir_metadata_all, &state);
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_push_const) {
      struct air_binding *entry =
         add_binding(&state, AIR_BINDING_BUFFER, UINT32_MAX, UINT32_MAX);
      if (!entry)
         break;
      entry->push_constants = true;
      entry->size = glsl_get_explicit_size(var->type, false);
      add_members(entry, var->type, 0);
      snprintf(entry->type_name, sizeof(entry->type_name), "%s",
               glsl_get_type_name(var->type));
      snprintf(entry->name, sizeof(entry->name), "%s",
               var->name ? var->name : "push_constants");
   }
   if (state.wants_sizes) {
      struct air_binding *entry =
         add_binding(&state, AIR_BINDING_BUFFER, UINT32_MAX, UINT32_MAX - 1);
      if (entry) {
         entry->buffer_sizes = true;
         entry->size = 4 * 31;
         entry->members[0] = (struct air_member){
            .base_type = nir_type_uint, .bit_size = 32, .columns = 1,
            .rows = 1, .count = 31, .stride = 4};
         entry->num_members = 1;
         snprintf(entry->type_name, sizeof(entry->type_name), "uint");
         snprintf(entry->name, sizeof(entry->name), "buffer_sizes");
      }
   }
   if (info->uses_query_sbt && !options->query_sbt_offset) {
      struct air_binding *entry =
         add_binding(&state, AIR_BINDING_BUFFER, UINT32_MAX, UINT32_MAX - 2);
      if (entry) {
         entry->query_sbt = true;
         entry->size = 8;
         snprintf(entry->type_name, sizeof(entry->type_name), "ulong");
         snprintf(entry->name, sizeof(entry->name), "query_sbt");
      }
   }
   if (!state.error)
      assign_slots(&state, options);
   if (state.error) {
      *error = state.error;
      return false;
   }
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex, nir_metadata_control_flow,
            &state);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_intrinsic,
            nir_metadata_control_flow, &state);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   if (state.wants_sizes) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_buffer_length,
               nir_metadata_control_flow, &state);
      if (state.error) {
         *error = state.error;
         return false;
      }
   }
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   /* Memory a thread group shares: one array of bytes, with offsets.
    * A driver that laid it out already (KosmicKrisp) leaves its variables
    * behind with no deref left; laid out again they would be placed after
    * info.shared_size, and the array would be twice as large as the
    * shader's memory. */
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_shared, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   /* The function's own memory that is still there, as OpenCL C's casts
    * of a local's address leave it: one array of bytes, scratch, with
    * offsets. The derefs keep their width, 32 or 64 bits. Locations are
    * given again from 0 where nothing is in scratch yet: a size the
    * shader brings along is for no layout of ours. */
   if (has_function_temp_vars(nir)) {
      if (!uses_scratch(nir))
         nir->scratch_size = 0;
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_function_temp,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp,
               function_temp_deref_bits(nir) == 64
                  ? nir_address_format_32bit_offset_as_64bit
                  : nir_address_format_32bit_offset);
   }
   /* Memory that the shader reaches by an address it was handed as a
    * number, Vulkan's buffer device address: load_global and store_global
    * with the address as it is. */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   if (!io_lowered &&
       (nir->info.stage == MESA_SHADER_TASK || nir->info.stage == MESA_SHADER_MESH)) {
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_task_payload, NULL);
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_task_payload,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload,
               nir_address_format_32bit_offset);
      if (nir->info.stage == MESA_SHADER_TASK) {
         const nir_lower_task_shader_options task_options = {0};
         NIR_PASS(_, nir, nir_lower_task_shader, task_options);
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      }
   }
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4, (nir_lower_io_options)0);
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_per_primitive_input,
               nir_metadata_control_flow, NULL);

   optimize(nir);
   split_sparse_reads(nir);
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_float_class,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_opt_dce);
   const bool allow_combine = atomic64_allow_combine(nir);
   lower_shared64_atomics(nir, options, info, allow_combine);
   if (options->atomic64_locks_offset &&
       (nir->info.stage == MESA_SHADER_COMPUTE ||
        nir->info.stage == MESA_SHADER_TASK ||
        nir->info.stage == MESA_SHADER_MESH ||
        nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_FRAGMENT)) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_storage_image64,
               nir_metadata_control_flow, NULL);
      bool progress = false;
      struct global64_state state = { options->atomic64_locks_offset, allow_combine };
      NIR_PASS(progress, nir, nir_shader_intrinsics_pass, lower_global64,
               nir_metadata_none, &state);
      if (progress) {
         info->uses_atomic64_locks = true;
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (nir_intrinsic_is_ray_query(op) &&
             !nir_src_is_const(nir_instr_as_intrinsic(instr)->src[0]))
            info->indirect_ray_queries = true;
         if (op == nir_intrinsic_load_global || op == nir_intrinsic_store_global ||
             op == nir_intrinsic_load_global_constant ||
             op == nir_intrinsic_global_atomic ||
             op == nir_intrinsic_global_atomic_swap)
            info->uses_addresses = true;
      }
   }

   return true;
}

/*
 * What the caller has to bind, as JSON.
 */

static const char *
base_type_name(nir_alu_type type)
{
   return type == nir_type_float ? "float"
          : type == nir_type_int ? "int"
                                 : "uint";
}

char *
air_shader_info_json(const struct air_shader_info *info)
{
   static const char *kinds[] = {"buffer", "texture", "sampler"};
   char *out = NULL;
   size_t size = 0;
   struct u_memstream mem;
   if (!u_memstream_open(&mem, &out, &size))
      return NULL;
   FILE *f = u_memstream_get(&mem);

   fprintf(f, "{\n \"stage\": \"%s\",\n \"function\": \"%s\",\n",
           info->stage == MESA_SHADER_VERTEX     ? "vertex"
           : info->stage == MESA_SHADER_TASK ? "object"
           : info->stage == MESA_SHADER_MESH ? "mesh"
           : info->stage == MESA_SHADER_FRAGMENT ? "fragment"
                                                 : "kernel",
           info->function);
   fprintf(f, " \"bindings\": [");
   for (unsigned i = 0; i < info->num_bindings; i++) {
      const struct air_binding *b = &info->bindings[i];
      fprintf(f, "%s\n  {\"kind\": \"%s\", ", i ? "," : "", b->acceleration_structure ? "acceleration_structure" : kinds[b->kind]);
      if (!b->push_constants && !b->buffer_sizes && !b->query_sbt)
         fprintf(f, "\"set\": %u, \"binding\": %u, ", b->set, b->binding);
      fprintf(f, "\"slot\": %u, \"name\": \"%s\", \"type\": \"%s\"", b->slot,
              b->name, b->type_name);
      if (b->count != 1)
         fprintf(f, ", \"count\": %u", b->count);
      if (b->kind == AIR_BINDING_BUFFER && !b->acceleration_structure) {
         fprintf(f, ", \"size\": %u, \"written\": %s%s", b->size,
                 b->written ? "true" : "false",
                 b->push_constants ? ", \"push_constants\": true"
                 : b->query_sbt ? ", \"query_sbt\": true"
                 : b->buffer_sizes ? ", \"buffer_sizes\": true"
                                   : "");
         fprintf(f, ",\n   \"members\": [");
         for (unsigned m = 0; m < b->num_members; m++) {
            const struct air_member *member = &b->members[m];
            fprintf(f,
                    "%s{\"offset\": %u, \"type\": \"%s\", \"bits\": %u, "
                    "\"columns\": %u, \"rows\": %u, \"matrix_stride\": %u, "
                    "\"count\": %u, \"stride\": %u}",
                    m ? ",\n    " : "", member->offset,
                    member->base_type == nir_type_bool
                       ? "bool"
                       : base_type_name(member->base_type),
                    member->bit_size, member->columns, member->rows,
                    member->matrix_stride, member->count, member->stride);
         }
         fprintf(f, "]");
      }
      fprintf(f, "}");
   }
   fprintf(f, "%s],\n", info->num_bindings ? "\n " : "");

   const struct {
      const char *name;
      const char *index;
      const struct air_io *io;
      unsigned count;
   } lists[] = {
      {"vertex_inputs", "attribute", info->inputs, info->num_inputs},
      {"render_targets", "attachment", info->outputs, info->num_outputs},
   };
   for (unsigned l = 0; l < ARRAY_SIZE(lists); l++) {
      fprintf(f, " \"%s\": [", lists[l].name);
      for (unsigned i = 0; i < lists[l].count; i++) {
         const struct air_io *io = &lists[l].io[i];
         fprintf(f,
                 "%s\n  {\"location\": %u, \"%s\": %u, \"type\": \"%s\", "
                 "\"components\": %u, \"name\": \"%s\"}",
                 i ? "," : "", io->location, lists[l].index, io->index,
                 base_type_name(io->base_type), io->components, io->name);
      }
      fprintf(f, "%s],\n", lists[l].count ? "\n " : "");
   }
   fprintf(f, " \"writes_depth\": %s,\n \"writes_point_size\": %s,\n"
              " \"uses_discard\": %s,\n \"reads_vertex_id\": %s,\n"
              " \"reads_instance_id\": %s,\n \"uses_addresses\": %s\n}\n",
           info->writes_depth ? "true" : "false",
           info->writes_point_size ? "true" : "false",
           info->uses_discard ? "true" : "false",
           info->reads_vertex_id ? "true" : "false",
           info->reads_instance_id ? "true" : "false",
           info->uses_addresses ? "true" : "false");
   u_memstream_close(&mem);
   return out;
}
