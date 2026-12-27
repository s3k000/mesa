/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * NIR to the LLVM form a Metal library holds, "AIR".
 *
 * The form was read off what Apple's public compiler prints for shaders of
 * ours (xcrun metal -S -emit-llvm): a module with one function whose
 * arguments and result are plain vectors and pointers, calls to functions
 * named air.something that the module only declares, and metadata beside the
 * function that says what each argument and each part of the result is.
 * Nothing here comes from a tool or a library of Apple's.
 *
 * The module is built in a form of our own, air_ir.h, and written as
 * bitcode by air_bitcode.c, with no LLVM.
 *
 * Values. An SSA value of NIR has no type beyond its width. Here each one
 * is kept in the type it was made with, an integer, a float or a vector of
 * either, and is cast where an instruction wants the other. A bool is an i1.
 *
 * Constants. The form's builder folds nothing, and LLVM's folded what had
 * constant operands. What this file makes of constants it folds itself
 * where that is plain: casts that keep the bits, the elements of a vector,
 * and integer arithmetic. The rest are instructions with constant operands,
 * which mean the same.
 */

#include "air_private.h"
#include "air_ir.h"

#include <math.h>

#include "util/half_float.h"
#include "util/ralloc.h"
#include "util/u_math.h"
#include "util/u_string.h"

/* The data layout the public compiler writes for every module. */
#define AIR_DATA_LAYOUT                                                        \
   "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-"       \
   "f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-"              \
   "v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-"          \
   "v1024:1024:1024-n8:16:32"

/* Address spaces of the dialect's pointers. */
#define AIR_AS_PRIVATE  0 /* memory of the function's own */
#define AIR_AS_DEVICE   1 /* textures, and buffers a shader may write */
#define AIR_AS_CONSTANT 2 /* samplers and constant buffers */
#define AIR_AS_THREADGROUP 3 /* memory a thread group shares */

/* What the public compiler's module flags say a function may have. */
#define AIR_MAX_BUFFERS            31
#define AIR_MAX_TEXTURES           128
#define AIR_MAX_READ_WRITE_TEXTURES 8
#define AIR_MAX_SAMPLERS           16

#define MAX_ARGS    (AIR_IO_SLOTS + AIR_MAX_BINDINGS + 32)
#define MAX_RESULTS 48

/* What a function is told beside its inputs, each an argument with a word
 * of its own in the metadata. */
enum air_sysval {
   AIR_SYSVAL_VERTEX_ID,
   AIR_SYSVAL_INSTANCE_ID,
   AIR_SYSVAL_BASE_VERTEX,
   AIR_SYSVAL_BASE_INSTANCE,
   AIR_SYSVAL_POSITION,
   AIR_SYSVAL_FRONT_FACING,
   AIR_SYSVAL_POINT_COORD,
   AIR_SYSVAL_SAMPLE_ID,
   AIR_SYSVAL_SAMPLE_MASK_IN,
   AIR_SYSVAL_PRIMITIVE_ID,
   AIR_SYSVAL_LAYER,
   AIR_SYSVAL_AMPLIFICATION_ID,
   AIR_SYSVAL_THREAD_POSITION_IN_GRID,
   AIR_SYSVAL_THREAD_POSITION_IN_THREADGROUP,
   AIR_SYSVAL_THREADGROUP_POSITION_IN_GRID,
   AIR_SYSVAL_THREADGROUPS_PER_GRID,
   AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP,
   /* Subgroups are Metal's SIMD-groups. */
   AIR_SYSVAL_THREAD_INDEX_IN_SIMDGROUP,
   AIR_SYSVAL_THREADS_PER_SIMDGROUP,
   AIR_SYSVAL_SIMDGROUP_INDEX_IN_THREADGROUP,
   AIR_SYSVAL_SIMDGROUPS_PER_THREADGROUP,
   /* A fragment's barycentric coordinates: at the centre, the centroid and
    * the sample, each with and without perspective, in that order. */
   AIR_SYSVAL_BARYCENTRIC,
   AIR_SYSVAL_BARYCENTRIC_LAST = AIR_SYSVAL_BARYCENTRIC + 5,
   AIR_NUM_SYSVALS,
};

static const struct {
   const char *word;
   const char *type_name;
   const char *name;
   uint8_t components;
} air_sysvals[AIR_NUM_SYSVALS] = {
   [AIR_SYSVAL_VERTEX_ID] = {"air.vertex_id", "uint", "gl_VertexIndex", 1},
   [AIR_SYSVAL_INSTANCE_ID] = {"air.instance_id", "uint", "gl_InstanceIndex",
                               1},
   [AIR_SYSVAL_BASE_VERTEX] = {"air.base_vertex", "uint", "gl_BaseVertex", 1},
   [AIR_SYSVAL_BASE_INSTANCE] = {"air.base_instance", "uint",
                                 "gl_BaseInstance", 1},
   [AIR_SYSVAL_POSITION] = {"air.position", "float4", "gl_FragCoord", 4},
   [AIR_SYSVAL_FRONT_FACING] = {"air.front_facing", "bool", "gl_FrontFacing",
                                1},
   [AIR_SYSVAL_POINT_COORD] = {"air.point_coord", "float2", "gl_PointCoord",
                               2},
   [AIR_SYSVAL_SAMPLE_ID] = {"air.sample_id", "uint", "gl_SampleID", 1},
   [AIR_SYSVAL_SAMPLE_MASK_IN] = {"air.sample_mask_in", "uint",
                                  "gl_SampleMaskIn", 1},
   [AIR_SYSVAL_PRIMITIVE_ID] = {"air.primitive_id", "uint", "gl_PrimitiveID",
                                1},
   [AIR_SYSVAL_LAYER] = {"air.render_target_array_index", "uint", "gl_Layer",
                         1},
   /* Which of a multiview draw's views this run of the function is for,
    * Metal's [[amplification_id]]. */
   [AIR_SYSVAL_AMPLIFICATION_ID] = {"air.amplification_id", "uint",
                                    "mtl_AmplificationID", 1},
   [AIR_SYSVAL_THREAD_POSITION_IN_GRID] = {"air.thread_position_in_grid",
                                           "uint3", "gl_GlobalInvocationID",
                                           3},
   [AIR_SYSVAL_THREAD_POSITION_IN_THREADGROUP] =
      {"air.thread_position_in_threadgroup", "uint3", "gl_LocalInvocationID",
       3},
   [AIR_SYSVAL_THREADGROUP_POSITION_IN_GRID] =
      {"air.threadgroup_position_in_grid", "uint3", "gl_WorkGroupID", 3},
   [AIR_SYSVAL_THREADGROUPS_PER_GRID] = {"air.threadgroups_per_grid", "uint3",
                                         "gl_NumWorkGroups", 3},
   [AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP] =
      {"air.thread_index_in_threadgroup", "uint", "gl_LocalInvocationIndex",
       1},
   [AIR_SYSVAL_THREAD_INDEX_IN_SIMDGROUP] =
      {"air.thread_index_in_simdgroup", "uint", "gl_SubgroupInvocationID", 1},
   [AIR_SYSVAL_THREADS_PER_SIMDGROUP] = {"air.threads_per_simdgroup", "uint",
                                         "gl_SubgroupSize", 1},
   [AIR_SYSVAL_SIMDGROUP_INDEX_IN_THREADGROUP] =
      {"air.simdgroup_index_in_threadgroup", "uint", "gl_SubgroupID", 1},
   [AIR_SYSVAL_SIMDGROUPS_PER_THREADGROUP] =
      {"air.simdgroups_per_threadgroup", "uint", "gl_NumSubgroups", 1},
   [AIR_SYSVAL_BARYCENTRIC + 0] = {"air.barycentric_coord", "float3",
                                   "gl_BaryCoord", 3},
   [AIR_SYSVAL_BARYCENTRIC + 1] = {"air.barycentric_coord", "float3",
                                   "gl_BaryCoordNoPersp", 3},
   [AIR_SYSVAL_BARYCENTRIC + 2] = {"air.barycentric_coord", "float3",
                                   "gl_BaryCoordCentroid", 3},
   [AIR_SYSVAL_BARYCENTRIC + 3] = {"air.barycentric_coord", "float3",
                                   "gl_BaryCoordNoPerspCentroid", 3},
   [AIR_SYSVAL_BARYCENTRIC + 4] = {"air.barycentric_coord", "float3",
                                   "gl_BaryCoordSample", 3},
   [AIR_SYSVAL_BARYCENTRIC + 5] = {"air.barycentric_coord", "float3",
                                   "gl_BaryCoordNoPerspSample", 3},
};

/* Which of the six barycentric arguments an intrinsic reads, or -1 for one
 * Metal has no argument for: at a sample by its number, at an offset.
 * Apple's compiler writes [[barycentric_coord]] as an argument of three
 * floats with "air.barycentric_coord", then "air.center", "air.centroid" or
 * "air.sample", then "air.perspective" or "air.no_perspective". */
static int
barycentric_sysval(const nir_intrinsic_instr *intr)
{
   unsigned where;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_coord_pixel:
      where = 0;
      break;
   case nir_intrinsic_load_barycentric_coord_centroid:
      where = 1;
      break;
   case nir_intrinsic_load_barycentric_coord_sample:
      where = 2;
      break;
   default:
      return -1;
   }
   bool linear =
      nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE;
   return AIR_SYSVAL_BARYCENTRIC + where * 2 + linear;
}

/* A vertex function's clip distances again, as user(clip_0) and
 * user(clip_1), four floats each, for a fragment function that reads
 * gl_ClipDistance: Metal's [[clip_distance]] is no fragment input. */
#define AIR_CLIP_VARYING0 (AIR_IO_SLOTS + 0)

struct air_result {
   /* VARYING_SLOT_*, FRAG_RESULT_* or AIR_CLIP_VARYING0 + n. */
   unsigned location;
   struct air_type *type;
   struct air_value *value;
   struct air_md *md;
};

struct air_ctx {
   nir_shader *nir;
   const struct air_options *options;
   const struct air_shader_info *info;

   struct air_module *m;
   struct air_builder b;
   struct air_function *fn;

   struct air_type *i1, *i8, *i16, *i32, *i64, *f16, *f32;

   struct air_value **defs;
   /* Of a sparse read, whose def has a component more than its value in defs:
    * that component, 0 when all that was read is there. */
   struct air_value **residency;
   struct air_value **queries;
   struct air_value *query_array;

   /* The function's arguments, in order. */
   unsigned mesh_arg, payload_arg, mesh_grid_arg;
   struct air_type *arg_types[MAX_ARGS];
   struct air_md *arg_md[MAX_ARGS];
   unsigned num_args;

   /* Which argument a stage input, a system value or a binding is. */
   int input_arg[AIR_IO_SLOTS];
   struct air_io_slot inputs[AIR_IO_SLOTS];
   /* A fragment input read by load_interpolated_input: an argument of
    * Metal's interpolant<T, P>, read by calls. */
   bool interpolant[AIR_IO_SLOTS];
   /* A fragment function's colour attachment read, load_output, as an
    * argument of its own: Metal's [[color(n)]]. -1 where none is read. */
   int fetch_arg[8];
   int sysval_arg[AIR_NUM_SYSVALS];
   int binding_arg[AIR_MAX_BINDINGS];

   /* A basic block for each of NIR's, by its index: where it starts and,
    * as an instruction may split it, where it ends. */
   struct air_block **block_start;
   struct air_block **block_end;
   nir_block *return_block;

   /* The phis, whose sources are filled in when every block is written. */
   struct {
      nir_phi_instr *phi;
      struct air_value *value;
   } *phis;
   unsigned num_phis;

   /* Memory a thread group shares: one array of bytes, or NULL. */
   struct air_global *shared;
   /* The shader's constant data, as one array of words in the constant
    * address space, made when first read: or NULL. */
   struct air_global *constant_data;
   /* Memory of the function's own, each an alloca in the entry block, made
    * when first needed: NIR's scratch as one array of bytes, and the word a
    * comparing exchange takes its expected value in. */
   struct air_value *scratch;
   struct air_value *expected;
   /* The same for a comparing exchange on a texture: a vector of four. */
   struct air_value *expected4;

   struct air_io_slot outputs[AIR_IO_SLOTS];
   uint8_t mesh_field[MAX_VARYING];
   struct air_result results[MAX_RESULTS];
   unsigned num_results;

   char *error;
};

static void
fail(struct air_ctx *ctx, const char *format, ...)
{
   if (ctx->error)
      return;
   va_list args;
   va_start(args, format);
   if (vasprintf(&ctx->error, format, args) < 0)
      ctx->error = NULL;
   va_end(args);
}

/*
 * Metadata.
 */

static struct air_md *
md_string(struct air_ctx *ctx, const char *text)
{
   return air_md_string(ctx->m, text, strlen(text));
}

static struct air_md *
md_i32(struct air_ctx *ctx, uint32_t value)
{
   return air_md_value(ctx->m, air_const_int(ctx->i32, value));
}

static struct air_md *
md_node(struct air_ctx *ctx, struct air_md **operands, unsigned count)
{
   return air_md_node(ctx->m, operands, count);
}

static void
md_named(struct air_ctx *ctx, const char *name, struct air_md *node)
{
   air_named_md_add(ctx->m, name, node);
}

/* A list of metadata operands that grows. */
struct md_list {
   struct air_md *operands[40];
   unsigned count;
};

static void
md_add(struct md_list *list, struct air_md *operand)
{
   assert(list->count < ARRAY_SIZE(list->operands));
   list->operands[list->count++] = operand;
}

static void
md_add_string(struct air_ctx *ctx, struct md_list *list, const char *text)
{
   md_add(list, md_string(ctx, text));
}

static void
md_add_i32(struct air_ctx *ctx, struct md_list *list, uint32_t value)
{
   md_add(list, md_i32(ctx, value));
}

static void
md_add_type_and_name(struct air_ctx *ctx, struct md_list *list,
                     const char *type, const char *name)
{
   md_add_string(ctx, list, "air.arg_type_name");
   md_add_string(ctx, list, type);
   if (name && name[0]) {
      md_add_string(ctx, list, "air.arg_name");
      md_add_string(ctx, list, name);
   }
}

/*
 * Types.
 */

static struct air_type *
int_type(struct air_ctx *ctx, unsigned bit_size)
{
   switch (bit_size) {
   case 1:
      return ctx->i1;
   case 8:
      return ctx->i8;
   case 16:
      return ctx->i16;
   case 64:
      return ctx->i64;
   default:
      return ctx->i32;
   }
}

static struct air_type *
float_type(struct air_ctx *ctx, unsigned bit_size)
{
   return bit_size == 16 ? ctx->f16 : ctx->f32;
}

static struct air_type *
vec_type(struct air_ctx *ctx, struct air_type *element, unsigned components)
{
   return components > 1 ? air_type_vector(ctx->m, element, components)
                         : element;
}

static struct air_type *
pointer_type(struct air_ctx *ctx, unsigned address_space)
{
   return air_type_pointer(ctx->m, address_space);
}

/* A texture's or a sampler's pointer, as the public compiler types it: to
 * a named struct of its kind, %struct._texture_2d_t addrspace(1)* and
 * %struct._sampler_t addrspace(2)*. The name comes from Metal's: texture2d
 * gives _texture_2d_t, depthcube_array _depth_cube_array_t. Metal's
 * compiler finds a texture or a sampler read from memory only so typed. */
static struct air_type *
object_type(struct air_ctx *ctx, const char *metal_name)
{
   char base[48], name[64];
   size_t length = strcspn(metal_name, "<");
   snprintf(base, sizeof(base), "%.*s", (int)MIN2(length, sizeof(base) - 1),
            metal_name);
   if (!strncmp(base, "sampler", 7))
      return air_type_typed_pointer(
         ctx->m, air_type_opaque_struct(ctx->m, "struct._sampler_t"),
         AIR_AS_CONSTANT);
   const char *prefix = !strncmp(base, "depth", 5) ? "depth" : "texture";
   const char *rest = base + strlen(prefix);
   if (*rest == '_')
      rest++;
   snprintf(name, sizeof(name), "struct._%s_%s_t", prefix, rest);
   return air_type_typed_pointer(ctx->m, air_type_opaque_struct(ctx->m, name),
                                 AIR_AS_DEVICE);
}

static struct air_type *
sampler_type(struct air_ctx *ctx)
{
   return object_type(ctx, "sampler");
}

static struct air_type *
type_for(struct air_ctx *ctx, nir_alu_type base_type, unsigned bit_size,
         unsigned components)
{
   struct air_type *element = base_type == nir_type_float
                                 ? float_type(ctx, bit_size)
                                 : int_type(ctx, base_type == nir_type_bool
                                                    ? 1
                                                    : bit_size);
   return vec_type(ctx, element, components);
}

static unsigned
components_of(const struct air_value *value)
{
   return air_type_components(value->type);
}

static struct air_type *
element_type_of(const struct air_value *value)
{
   return air_type_scalar(value->type);
}

static bool
type_is_float(const struct air_type *type)
{
   return air_type_is_float(air_type_scalar((struct air_type *)type));
}

static bool
is_float(const struct air_value *value)
{
   return type_is_float(value->type);
}

static unsigned
bit_size_of(const struct air_value *value)
{
   return air_type_bit_size(value->type);
}

/* "f32", "v3f32", "i32", "v4i32": how the dialect's function names end. */
static void
type_suffix(char *out, size_t size, const struct air_type *type)
{
   unsigned components = air_type_components(type);
   const struct air_type *element = air_type_scalar((struct air_type *)type);
   char name[8];
   switch (element->kind) {
   case AIR_TYPE_HALF:
      snprintf(name, sizeof(name), "f16");
      break;
   case AIR_TYPE_FLOAT:
      snprintf(name, sizeof(name), "f32");
      break;
   default:
      snprintf(name, sizeof(name), "i%u", element->n);
      break;
   }
   if (components > 1)
      snprintf(out, size, "v%u%s", components, name);
   else
      snprintf(out, size, "%s", name);
}

/*
 * Constants, and what is folded.
 */

static struct air_value *
const_i32(struct air_ctx *ctx, uint32_t value)
{
   return air_const_int(ctx->i32, value);
}

static struct air_value *
const_f32(struct air_ctx *ctx, double value)
{
   return air_const_float(ctx->f32, value);
}

static struct air_value *
const_bool(struct air_ctx *ctx, bool value)
{
   return air_const_int(ctx->i1, value);
}

/* The bits of a scalar integer or float constant, or of a null. */
static bool
scalar_bits(const struct air_value *value, uint64_t *bits)
{
   switch (value->kind) {
   case AIR_VALUE_CONST_INT:
      *bits = value->integer;
      return true;
   case AIR_VALUE_CONST_FLOAT:
      *bits = value->float_bits;
      return true;
   case AIR_VALUE_CONST_NULL:
      *bits = 0;
      return true;
   default:
      return false;
   }
}

/* A scalar constant of a type, from its bits. */
static struct air_value *
const_from_bits(struct air_type *type, uint64_t bits)
{
   unsigned bit_size = air_type_bit_size(type);
   if (bit_size < 64)
      bits &= BITFIELD64_MASK(bit_size);
   return air_type_is_float(type) ? air_const_float_bits(type, bits)
                                  : air_const_int(type, bits);
}

/* The element of a constant vector, or NULL where it can't be told. */
static struct air_value *
const_element(struct air_value *vector, unsigned index)
{
   struct air_type *element = air_type_scalar(vector->type);
   switch (vector->kind) {
   case AIR_VALUE_CONST_VECTOR:
      return index < vector->aggregate.count
                ? vector->aggregate.elements[index]
                : NULL;
   case AIR_VALUE_CONST_NULL:
      return air_const_null(element);
   case AIR_VALUE_CONST_UNDEF:
      return air_const_undef(element);
   case AIR_VALUE_CONST_POISON:
      return air_const_poison(element);
   default:
      if (vector->type->kind != AIR_TYPE_VECTOR &&
          air_value_is_constant(vector) && index == 0)
         return vector;
      return NULL;
   }
}

/* A constant of the same bits in another type of the same width and, for
 * a vector, the same number of elements. NULL where it can't be folded. */
static struct air_value *
fold_bitcast(struct air_value *value, struct air_type *type)
{
   switch (value->kind) {
   case AIR_VALUE_CONST_NULL:
      return air_const_null(type);
   case AIR_VALUE_CONST_UNDEF:
      return air_const_undef(type);
   case AIR_VALUE_CONST_POISON:
      return air_const_poison(type);
   default:
      break;
   }
   if (air_type_components(value->type) != air_type_components(type))
      return NULL;
   if (type->kind == AIR_TYPE_VECTOR) {
      if (value->kind != AIR_VALUE_CONST_VECTOR)
         return NULL;
      struct air_value *elements[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < type->n; i++) {
         elements[i] = fold_bitcast(value->aggregate.elements[i], type->element);
         if (!elements[i])
            return NULL;
      }
      return air_const_vector(elements, type->n);
   }
   uint64_t bits;
   if (!scalar_bits(value, &bits))
      return value->kind == AIR_VALUE_CONST_UNDEF ? air_const_undef(type)
                                                  : NULL;
   return const_from_bits(type, bits);
}

static struct air_value *
build_bitcast(struct air_ctx *ctx, struct air_value *value,
              struct air_type *type)
{
   if (value->type == type)
      return value;
   struct air_value *folded =
      air_value_is_constant(value) ? fold_bitcast(value, type) : NULL;
   return folded ? folded : air_build_cast(&ctx->b, AIR_OP_BITCAST, value, type);
}

/* Integer arithmetic on two constants, element by element, as LLVM's
 * builder folded it. NULL where it is not folded here. */
static struct air_value *
fold_int_binop(enum air_op op, struct air_value *x, struct air_value *y)
{
   struct air_type *type = x->type;
   unsigned count = air_type_components(type);
   struct air_type *element = air_type_scalar(type);
   struct air_value *elements[NIR_MAX_VEC_COMPONENTS];

   if (element->kind != AIR_TYPE_INT || count > NIR_MAX_VEC_COMPONENTS)
      return NULL;
   unsigned width = element->n;
   for (unsigned i = 0; i < count; i++) {
      struct air_value *ex = const_element(x, i), *ey = const_element(y, i);
      uint64_t a, b, r;
      if (!ex || !ey || !scalar_bits(ex, &a) || !scalar_bits(ey, &b))
         return NULL;
      switch (op) {
      case AIR_OP_ADD:
         r = a + b;
         break;
      case AIR_OP_SUB:
         r = a - b;
         break;
      case AIR_OP_MUL:
         r = a * b;
         break;
      case AIR_OP_AND:
         r = a & b;
         break;
      case AIR_OP_OR:
         r = a | b;
         break;
      case AIR_OP_XOR:
         r = a ^ b;
         break;
      case AIR_OP_SHL:
         if (b >= width)
            return NULL;
         r = a << b;
         break;
      case AIR_OP_LSHR:
         if (b >= width)
            return NULL;
         r = a >> b;
         break;
      default:
         return NULL;
      }
      elements[i] = const_from_bits(element, r);
   }
   return count == 1 ? elements[0] : air_const_vector(elements, count);
}

static struct air_value *
build_binop(struct air_ctx *ctx, enum air_op op, struct air_value *x,
            struct air_value *y)
{
   if (air_value_is_constant(x) && air_value_is_constant(y)) {
      struct air_value *folded = fold_int_binop(op, x, y);
      if (folded)
         return folded;
   }
   return air_build_binop(&ctx->b, op, x, y);
}

/* An integer of another width: trunc, zext or sext, folded for constants. */
static struct air_value *
build_resize(struct air_ctx *ctx, enum air_op op, struct air_value *value,
             struct air_type *type)
{
   unsigned count = air_type_components(type);
   struct air_type *element = air_type_scalar(type);
   unsigned from = bit_size_of(value);
   struct air_value *elements[NIR_MAX_VEC_COMPONENTS];
   bool folded = air_value_is_constant(value);

   for (unsigned i = 0; folded && i < count; i++) {
      struct air_value *e = const_element(value, i);
      uint64_t bits;
      if (!e || !scalar_bits(e, &bits)) {
         folded = false;
         break;
      }
      if (op == AIR_OP_SEXT && from < 64 && (bits >> (from - 1)) & 1)
         bits |= ~BITFIELD64_MASK(from);
      elements[i] = const_from_bits(element, bits);
   }
   if (folded)
      return count == 1 ? elements[0] : air_const_vector(elements, count);
   return air_build_cast(&ctx->b, op, value, type);
}

static struct air_value *
build_extract_element(struct air_ctx *ctx, struct air_value *vector,
                      unsigned index)
{
   if (air_value_is_constant(vector)) {
      struct air_value *element = const_element(vector, index);
      if (element)
         return element;
   }
   return air_build_extract_element(&ctx->b, vector, const_i32(ctx, index));
}

static struct air_value *
build_insert_element(struct air_ctx *ctx, struct air_value *vector,
                     struct air_value *element, unsigned index)
{
   unsigned count = components_of(vector);
   if (air_value_is_constant(vector) && air_value_is_constant(element) &&
       count <= NIR_MAX_VEC_COMPONENTS) {
      struct air_value *elements[NIR_MAX_VEC_COMPONENTS];
      bool known = true;
      for (unsigned i = 0; i < count && known; i++) {
         elements[i] = i == index ? element : const_element(vector, i);
         known = elements[i] != NULL;
      }
      if (known)
         return air_const_vector(elements, count);
   }
   return air_build_insert_element(&ctx->b, vector, element,
                                   const_i32(ctx, index));
}

static struct air_value *
to_float(struct air_ctx *ctx, struct air_value *value)
{
   if (is_float(value))
      return value;
   unsigned bit_size = bit_size_of(value);
   if (bit_size != 16 && bit_size != 32) {
      fail(ctx, "a float of %u bits", bit_size);
      return air_const_undef(vec_type(ctx, ctx->f32, components_of(value)));
   }
   return build_bitcast(
      ctx, value,
      vec_type(ctx, float_type(ctx, bit_size), components_of(value)));
}

static struct air_value *
to_int(struct air_ctx *ctx, struct air_value *value)
{
   if (!is_float(value))
      return value;
   return build_bitcast(
      ctx, value,
      vec_type(ctx, int_type(ctx, bit_size_of(value)), components_of(value)));
}

/* The value in the kind of type another one has. */
static struct air_value *
to_kind_of(struct air_ctx *ctx, struct air_value *value,
           struct air_value *like)
{
   return is_float(like) ? to_float(ctx, value) : to_int(ctx, value);
}

/* A scalar in every component of a vector. */
static struct air_value *
splat(struct air_ctx *ctx, struct air_value *scalar, unsigned components)
{
   if (components == 1)
      return scalar;
   if (air_value_is_constant(scalar)) {
      struct air_value *elements[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < components; i++)
         elements[i] = scalar;
      return air_const_vector(elements, components);
   }
   struct air_type *type = air_type_vector(ctx->m, scalar->type, components);
   struct air_value *first = air_build_insert_element(
      &ctx->b, air_const_poison(type), scalar, const_i32(ctx, 0));
   return air_build_shuffle_vector(
      &ctx->b, first, air_const_poison(type),
      air_const_null(air_type_vector(ctx->m, ctx->i32, components)));
}

/* Some components of a vector, in any order. */
static struct air_value *
swizzle(struct air_ctx *ctx, struct air_value *value,
        const uint8_t *components, unsigned count)
{
   unsigned have = components_of(value);

   if (have == 1)
      return splat(ctx, value, count);
   if (count == 1)
      return build_extract_element(ctx, value, components[0]);

   bool identity = count == have;
   struct air_value *mask[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < count; i++) {
      identity &= components[i] == i;
      mask[i] = const_i32(ctx, components[i]);
   }
   if (identity)
      return value;
   if (air_value_is_constant(value)) {
      struct air_value *elements[NIR_MAX_VEC_COMPONENTS];
      bool known = true;
      for (unsigned i = 0; i < count && known; i++) {
         elements[i] = const_element(value, components[i]);
         known = elements[i] != NULL;
      }
      if (known)
         return air_const_vector(elements, count);
   }
   return air_build_shuffle_vector(&ctx->b, value, air_const_poison(value->type),
                                   air_const_vector(mask, count));
}

/*
 * Calls of the dialect's functions.
 */

static struct air_value *
air_call(struct air_ctx *ctx, const char *name, struct air_type *returns,
         struct air_value **args, unsigned count)
{
   struct air_type *types[18];
   assert(count <= ARRAY_SIZE(types));
   for (unsigned i = 0; i < count; i++)
      types[i] = args[i]->type;
   struct air_type *type =
      air_type_function(ctx->m, returns, types, count, false);

   struct air_function *function = air_get_function(ctx->m, name);
   if (!function)
      function = air_add_function(ctx->m, name, type);
   return air_build_call(&ctx->b, type, function, args, count);
}

/* A function whose name ends in its operands' type and that returns that
 * type: air.fast_sqrt.f32, air.mix.v3f32. The "fast_" twins are of 32-bit
 * floats only: for half, Apple's public compiler writes air.pow.f16,
 * air.sqrt.f16 and the like with fast math as without it
 * (tools/pvg-shader/probes/c2.metal). */
static struct air_value *
air_math(struct air_ctx *ctx, const char *name, bool has_fast, bool exact,
         struct air_value **args, unsigned count)
{
   char suffix[16], full[96];
   if (air_type_scalar(args[0]->type)->kind != AIR_TYPE_FLOAT)
      has_fast = false;
   type_suffix(suffix, sizeof(suffix), args[0]->type);
   snprintf(full, sizeof(full), "air.%s%s.%s",
            has_fast && !exact ? "fast_" : "", name, suffix);
   struct air_value *call = air_call(ctx, full, args[0]->type, args, count);
   if (!exact)
      air_set_fast_math(call, AIR_FAST_ALL);
   return call;
}

/* air.convert.<to kind>.<to type>.<from kind>.<from type>, the kinds being
 * f, s and u. */
static struct air_value *
air_convert(struct air_ctx *ctx, struct air_value *value, char from_kind,
            char to_kind, struct air_type *to_element)
{
   char from[16], to[16], name[96];
   struct air_type *to_type = vec_type(ctx, to_element, components_of(value));
   type_suffix(from, sizeof(from), value->type);
   type_suffix(to, sizeof(to), to_type);
   snprintf(name, sizeof(name), "air.convert.%c.%s.%c.%s", to_kind, to,
            from_kind, from);
   return air_call(ctx, name, to_type, &value, 1);
}

static struct air_value *
to_f32(struct air_ctx *ctx, struct air_value *value)
{
   value = to_float(ctx, value);
   if (bit_size_of(value) == 32)
      return value;
   if (components_of(value) == 1)
      return air_build_cast(&ctx->b, AIR_OP_FPEXT, value, ctx->f32);
   return air_convert(ctx, value, 'f', 'f', ctx->f32);
}

static struct air_value *
from_f32(struct air_ctx *ctx, struct air_value *value, unsigned bit_size)
{
   if (bit_size_of(value) == bit_size)
      return value;
   if (components_of(value) == 1)
      return air_build_cast(&ctx->b, AIR_OP_FPTRUNC, value,
                            float_type(ctx, bit_size));
   return air_convert(ctx, value, 'f', 'f', float_type(ctx, bit_size));
}

/*
 * Sources.
 */

/* The byte beside what a read returned is 0 when all of it was there. */
static void
set_residency(struct air_ctx *ctx, const nir_def *def, struct air_value *call)
{
   struct air_value *byte = air_build_extract_value(&ctx->b, call, 1);
   struct air_value *missing = air_build_icmp(&ctx->b, AIR_ICMP_NE, byte, air_const_int(ctx->i8, 0));
   ctx->residency[def->index] =
      air_convert(ctx, missing, 'u', 'u', int_type(ctx, def->bit_size));
}

static struct air_value *
get_src(struct air_ctx *ctx, nir_src src)
{
   struct air_value *value = ctx->defs[src.ssa->index];
   if (!value) {
      fail(ctx, "a value used before it is made");
      value = air_const_undef(vec_type(ctx, int_type(ctx, src.ssa->bit_size),
                                       src.ssa->num_components));
   }
   return value;
}

/* A sparse read's def as a source of anything but an ALU instruction has no
 * type here: kk_shader.c splits such vectors (kk_split_sparse_vectors). */
static bool
reads_residency(struct air_ctx *ctx, const nir_alu_instr *alu, unsigned index)
{
   const nir_def *def = alu->src[index].src.ssa;
   if (!ctx->residency[def->index])
      return false;
   bool code = false, value = false;
   for (unsigned i = 0; i < nir_ssa_alu_instr_src_components(alu, index); i++) {
      const bool last = alu->src[index].swizzle[i] == def->num_components - 1;
      code |= last;
      value |= !last;
   }
   if (code && value)
      fail(ctx, "a sparse read's code in a vector with its value");
   return code;
}

static struct air_value *
alu_src(struct air_ctx *ctx, nir_alu_instr *alu, unsigned index)
{
   if (reads_residency(ctx, alu, index))
      return splat(ctx, ctx->residency[alu->src[index].src.ssa->index],
                   nir_ssa_alu_instr_src_components(alu, index));
   return swizzle(ctx, get_src(ctx, alu->src[index].src),
                  alu->src[index].swizzle,
                  nir_ssa_alu_instr_src_components(alu, index));
}

/* Whether something reads a value as a float: what decides the type a load
 * or a phi is made with, so that fewer casts are written. */
static bool
def_is_float_depth(nir_def *def, unsigned depth)
{
   if (depth > 4)
      return false;

   nir_foreach_use(use, def) {
      nir_instr *instr = nir_src_use_instr(use);
      switch (instr->type) {
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_mov || nir_op_is_vec(alu->op) ||
             alu->op == nir_op_bcsel) {
            if (def_is_float_depth(&alu->def, depth + 1))
               return true;
            break;
         }
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (&alu->src[i].src == use &&
                nir_alu_type_get_base_type(
                   nir_op_infos[alu->op].input_types[i]) == nir_type_float)
               return true;
         }
         break;
      }
      case nir_instr_type_phi:
         if (def_is_float_depth(&nir_instr_as_phi(instr)->def, depth + 1))
            return true;
         break;
      case nir_instr_type_tex:
         return true;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output &&
             nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) ==
                nir_type_float)
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static bool
def_is_float(nir_def *def)
{
   return def_is_float_depth(def, 0);
}

/*
 * Arithmetic.
 */

/* Whether NIR asks anything of an operation's floating point: then it gets
 * the plain function and no fast-math flags. */
static bool
is_exact(const nir_alu_instr *alu)
{
   return alu->fp_math_ctrl != nir_fp_fast_math;
}

/* Which instructions take fast-math flags: those LLVM calls FPMathOperator,
 * the float operations and comparisons, and a select, a phi or a call of a
 * float or a vector of floats. */
static bool
takes_fast_math(const struct air_value *value)
{
   if (value->kind != AIR_VALUE_INSTR)
      return false;
   switch (value->instr.op) {
   case AIR_OP_FADD:
   case AIR_OP_FSUB:
   case AIR_OP_FMUL:
   case AIR_OP_FDIV:
   case AIR_OP_FREM:
   case AIR_OP_FNEG:
   case AIR_OP_FCMP:
      return true;
   case AIR_OP_SELECT:
   case AIR_OP_PHI:
   case AIR_OP_CALL:
      return type_is_float(value->type);
   default:
      return false;
   }
}

static void
set_fast(nir_alu_instr *alu, struct air_value *value)
{
   if (!is_exact(alu) && takes_fast_math(value))
      air_set_fast_math(value, AIR_FAST_ALL);
}

/* Float functions whose name ends in the type of their operands, which is
 * also what they return. */
static const struct {
   nir_op op;
   const char *name;
   /* Whether the name has a twin that starts with "fast_". */
   bool has_fast;
} math_functions[] = {
   {nir_op_fsqrt, "sqrt", true},
   {nir_op_frsq, "rsqrt", true},
   {nir_op_fabs, "fabs", true},
   {nir_op_fsin, "sin", true},
   {nir_op_fcos, "cos", true},
   {nir_op_fexp2, "exp2", true},
   {nir_op_flog2, "log2", true},
   {nir_op_fpow, "pow", true},
   {nir_op_ffloor, "floor", true},
   {nir_op_fceil, "ceil", true},
   {nir_op_ftrunc, "trunc", true},
   {nir_op_fround_even, "rint", true},
   {nir_op_ffract, "fract", true},
   {nir_op_fsat, "saturate", true},
   {nir_op_fmin, "fmin", true},
   {nir_op_fmax, "fmax", true},
   {nir_op_frem, "fmod", true},
   {nir_op_fsign, "sign", false},
   {nir_op_flrp, "mix", false},
   {nir_op_ffma, "fma", false},
   {nir_op_ffma_weak, "fma", false},
};

/* Integer functions: air.NAME.s.TYPE and air.NAME.u.TYPE, or with no sign
 * where sign is 0. */
static const struct {
   nir_op op;
   const char *name;
   char sign;
} int_functions[] = {
   {nir_op_imin, "min", 's'},      {nir_op_imax, "max", 's'},
   {nir_op_umin, "min", 'u'},      {nir_op_umax, "max", 'u'},
   {nir_op_iabs, "abs", 's'},      {nir_op_bit_count, "popcount", 0},
   {nir_op_bitfield_reverse, "reverse_bits", 0},
   {nir_op_imul_high, "mul_hi", 's'}, {nir_op_umul_high, "mul_hi", 'u'},
   {nir_op_iadd_sat, "add_sat", 's'}, {nir_op_uadd_sat, "add_sat", 'u'},
   {nir_op_isub_sat, "sub_sat", 's'}, {nir_op_usub_sat, "sub_sat", 'u'},
   {nir_op_ihadd, "hadd", 's'},       {nir_op_uhadd, "hadd", 'u'},
   {nir_op_irhadd, "rhadd", 's'},     {nir_op_urhadd, "rhadd", 'u'},
   /* isign: clamp(x, -1, 1), as Metal has no sign() for an integer. */
   {nir_op_isign, "clamp", 's'},
};

static struct air_value *
emit_compare(struct air_ctx *ctx, nir_op op, struct air_value *a,
             struct air_value *b)
{
   enum air_predicate predicate;
   bool real = false;

   switch (op) {
   case nir_op_flt:
      predicate = AIR_FCMP_OLT;
      real = true;
      break;
   case nir_op_fge:
      predicate = AIR_FCMP_OGE;
      real = true;
      break;
   case nir_op_feq:
      predicate = AIR_FCMP_OEQ;
      real = true;
      break;
   case nir_op_fneu:
      predicate = AIR_FCMP_UNE;
      real = true;
      break;
   case nir_op_ilt:
      predicate = AIR_ICMP_SLT;
      break;
   case nir_op_ige:
      predicate = AIR_ICMP_SGE;
      break;
   case nir_op_ult:
      predicate = AIR_ICMP_ULT;
      break;
   case nir_op_uge:
      predicate = AIR_ICMP_UGE;
      break;
   case nir_op_ieq:
      predicate = AIR_ICMP_EQ;
      break;
   default:
      predicate = AIR_ICMP_NE;
      break;
   }
   if (real) {
      a = to_float(ctx, a);
      b = to_float(ctx, b);
      return air_build_fcmp(&ctx->b, predicate, a, b);
   }
   a = to_int(ctx, a);
   b = to_int(ctx, b);
   return air_build_icmp(&ctx->b, predicate, a, b);
}

/* An integer of another width. */
static struct air_value *
resize_int(struct air_ctx *ctx, struct air_value *value, unsigned bit_size,
           bool is_signed)
{
   value = to_int(ctx, value);
   unsigned have = bit_size_of(value);
   struct air_type *type =
      vec_type(ctx, int_type(ctx, bit_size), components_of(value));

   if (have == bit_size)
      return value;
   if (have > bit_size)
      return build_resize(ctx, AIR_OP_TRUNC, value, type);
   return build_resize(ctx, is_signed ? AIR_OP_SEXT : AIR_OP_ZEXT, value, type);
}

/* A shift: NIR counts with 32 bits whatever is shifted and takes the count
 * modulo the width, and so does Metal's source. */
static struct air_value *
emit_shift(struct air_ctx *ctx, nir_op op, struct air_value *value,
           struct air_value *count)
{
   value = to_int(ctx, value);
   unsigned bit_size = bit_size_of(value);
   count = resize_int(ctx, count, bit_size, false);
   struct air_value *mask =
      splat(ctx, air_const_int(int_type(ctx, bit_size), bit_size - 1),
            components_of(value));
   count = build_binop(ctx, AIR_OP_AND, count, mask);

   switch (op) {
   case nir_op_ishl:
      return build_binop(ctx, AIR_OP_SHL, value, count);
   case nir_op_ishr:
      return build_binop(ctx, AIR_OP_ASHR, value, count);
   default:
      return build_binop(ctx, AIR_OP_LSHR, value, count);
   }
}

/* any() or all() of a vector of bools. */
static struct air_value *
reduce_bools(struct air_ctx *ctx, struct air_value *bools, bool all)
{
   char suffix[16], name[32];
   if (components_of(bools) == 1)
      return bools;
   type_suffix(suffix, sizeof(suffix), bools->type);
   snprintf(name, sizeof(name), "air.%s.%s", all ? "all" : "any", suffix);
   return air_call(ctx, name, ctx->i1, &bools, 1);
}

/* Where an operand is cast, the casts are made in the order of the
 * operands: C leaves the order of a call's arguments to the compiler, and
 * GCC and clang choose differently, which would give two builds two
 * modules. */
static struct air_value *
fbinop(struct air_ctx *ctx, enum air_op op, struct air_value *x,
       struct air_value *y)
{
   x = to_float(ctx, x);
   y = to_float(ctx, y);
   return air_build_binop(&ctx->b, op, x, y);
}

static struct air_value *
ibinop(struct air_ctx *ctx, enum air_op op, struct air_value *x,
       struct air_value *y)
{
   x = to_int(ctx, x);
   y = to_int(ctx, y);
   return build_binop(ctx, op, x, y);
}

static void
emit_alu(struct air_ctx *ctx, nir_alu_instr *alu)
{
   struct air_value *src[NIR_MAX_VEC_COMPONENTS];
   unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
   unsigned components = alu->def.num_components;
   unsigned bit_size = alu->def.bit_size;
   struct air_value *result = NULL;

   assert(num_inputs <= ARRAY_SIZE(src));
   for (unsigned i = 0; i < num_inputs; i++)
      src[i] = alu_src(ctx, alu, i);

   for (unsigned i = 0; i < ARRAY_SIZE(math_functions); i++) {
      if (math_functions[i].op != alu->op)
         continue;
      for (unsigned j = 0; j < num_inputs; j++)
         src[j] = to_float(ctx, src[j]);
      if (alu->op == nir_op_ffract &&
          (nir_alu_instr_is_inf_preserve(alu) ||
           nir_alu_instr_is_nan_preserve(alu))) {
         /* Metal's fract clamps even infinities. Use NIR's definition so
          * that fract(+/-Inf) produces a NaN. */
         struct air_value *floor = air_math(ctx, "floor", true, true, src, 1);
         ctx->defs[alu->def.index] = fbinop(ctx, AIR_OP_FSUB, src[0], floor);
         return;
      }

      result = air_math(ctx, math_functions[i].name, math_functions[i].has_fast,
                        is_exact(alu), src, num_inputs);
      if ((alu->op == nir_op_fmin || alu->op == nir_op_fmax) &&
          nir_alu_instr_is_signed_zero_preserve(alu)) {
         /* Metal can pick either sign on a zero tie. An OR equal to the
          * sign bit identifies two zeros with at least one negative zero,
          * independent of the target's denormal mode. */
         struct air_value *a = to_int(ctx, src[0]);
         struct air_value *b = to_int(ctx, src[1]);
         struct air_value *bits = build_binop(ctx, AIR_OP_OR, a, b);
         struct air_value *sign =
            splat(ctx, air_const_int(int_type(ctx, bit_size),
                                     BITFIELD64_BIT(bit_size - 1)), components);
         struct air_value *tie =
            air_build_icmp(&ctx->b, AIR_ICMP_EQ, bits, sign);
         if (alu->op == nir_op_fmax)
            bits = build_binop(ctx, AIR_OP_AND, a, b);
         result = air_build_select(&ctx->b, tie, to_float(ctx, bits), result);
      }
      ctx->defs[alu->def.index] = result;
      return;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(int_functions); i++) {
      char suffix[16], name[64];
      if (int_functions[i].op != alu->op)
         continue;
      unsigned count = num_inputs;
      for (unsigned j = 0; j < num_inputs; j++)
         src[j] = to_int(ctx, src[j]);
      if (alu->op == nir_op_isign) {
         struct air_type *type = src[0]->type;
         src[1] = splat(ctx, air_const_int(air_type_scalar(type), -1),
                        components_of(src[0]));
         src[2] = splat(ctx, air_const_int(air_type_scalar(type), 1),
                        components_of(src[0]));
         count = 3;
      }
      type_suffix(suffix, sizeof(suffix), src[0]->type);
      if (int_functions[i].sign)
         snprintf(name, sizeof(name), "air.%s.%c.%s", int_functions[i].name,
                  int_functions[i].sign, suffix);
      else
         snprintf(name, sizeof(name), "air.%s.%s", int_functions[i].name,
                  suffix);
      result = air_call(ctx, name, src[0]->type, src, count);
      /* NIR counts bits into 32 bits whatever it counts in. */
      if (alu->op == nir_op_bit_count)
         result = resize_int(ctx, result, bit_size, false);
      ctx->defs[alu->def.index] = result;
      return;
   }

   switch (alu->op) {
   case nir_op_mov:
      result = src[0];
      break;
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4: {
      bool any_float = false, all_constant = true;
      for (unsigned i = 0; i < num_inputs; i++) {
         any_float |= is_float(src[i]);
         all_constant &= air_value_is_constant(src[i]);
      }
      for (unsigned i = 0; i < num_inputs; i++)
         src[i] = any_float ? to_float(ctx, src[i]) : to_int(ctx, src[i]);
      if (all_constant) {
         result = air_const_vector(src, num_inputs);
         break;
      }
      result = air_const_poison(
         air_type_vector(ctx->m, src[0]->type, num_inputs));
      for (unsigned i = 0; i < num_inputs; i++)
         result = build_insert_element(ctx, result, src[i], i);
      break;
   }

   case nir_op_fneg:
      result = air_build_fneg(&ctx->b, to_float(ctx, src[0]));
      break;
   case nir_op_fadd:
      result = fbinop(ctx, AIR_OP_FADD, src[0], src[1]);
      break;
   case nir_op_fsub:
      result = fbinop(ctx, AIR_OP_FSUB, src[0], src[1]);
      break;
   case nir_op_fmul:
      result = fbinop(ctx, AIR_OP_FMUL, src[0], src[1]);
      break;
   case nir_op_fdiv:
      result = fbinop(ctx, AIR_OP_FDIV, src[0], src[1]);
      break;
   case nir_op_frcp:
      result = fbinop(
         ctx, AIR_OP_FDIV,
         splat(ctx, air_const_float(float_type(ctx, bit_size), 1.0),
               components),
         src[0]);
      break;

   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4: {
      char suffix[16], name[64];
      src[0] = to_float(ctx, src[0]);
      src[1] = to_float(ctx, src[1]);
      type_suffix(suffix, sizeof(suffix), src[0]->type);
      snprintf(name, sizeof(name), "air.dot.%s", suffix);
      result = air_call(ctx, name, float_type(ctx, bit_size), src, 2);
      break;
   }

   case nir_op_fisfinite: {
      /* Neither a NaN nor an infinity: its size is ordered and not equal
       * to infinity. */
      struct air_value *size = air_math(
         ctx, "fabs", false, true, (struct air_value *[]){to_float(ctx, src[0])},
         1);
      result = air_build_fcmp(
         &ctx->b, AIR_FCMP_ONE, size,
         splat(ctx, air_const_float(element_type_of(size), INFINITY),
               components_of(size)));
      break;
   }

   case nir_op_ineg:
      src[0] = to_int(ctx, src[0]);
      result = build_binop(ctx, AIR_OP_SUB, air_const_null(src[0]->type),
                           src[0]);
      break;
   case nir_op_inot:
      src[0] = to_int(ctx, src[0]);
      result = build_binop(
         ctx, AIR_OP_XOR, src[0],
         splat(ctx, air_const_int(element_type_of(src[0]), ~0ull),
               components_of(src[0])));
      break;
   case nir_op_iadd:
      result = ibinop(ctx, AIR_OP_ADD, src[0], src[1]);
      break;
   case nir_op_isub:
      result = ibinop(ctx, AIR_OP_SUB, src[0], src[1]);
      break;
   case nir_op_imul:
      result = ibinop(ctx, AIR_OP_MUL, src[0], src[1]);
      break;
   case nir_op_idiv:
      result = ibinop(ctx, AIR_OP_SDIV, src[0], src[1]);
      break;
   case nir_op_udiv:
      result = ibinop(ctx, AIR_OP_UDIV, src[0], src[1]);
      break;
   case nir_op_irem:
      result = ibinop(ctx, AIR_OP_SREM, src[0], src[1]);
      break;
   case nir_op_umod:
      result = ibinop(ctx, AIR_OP_UREM, src[0], src[1]);
      break;
   case nir_op_imod: {
      /* The remainder with the divisor's sign: the plain remainder, and
       * the divisor added where the two signs differ and it is not 0. */
      struct air_value *a = to_int(ctx, src[0]);
      struct air_value *b = to_int(ctx, src[1]);
      struct air_value *zero = air_const_null(a->type);
      struct air_value *rem = build_binop(ctx, AIR_OP_SREM, a, b);
      struct air_value *differ =
         air_build_icmp(&ctx->b, AIR_ICMP_SLT,
                        build_binop(ctx, AIR_OP_XOR, rem, b), zero);
      struct air_value *not_zero =
         air_build_icmp(&ctx->b, AIR_ICMP_NE, rem, zero);
      struct air_value *both = build_binop(ctx, AIR_OP_AND, differ, not_zero);
      struct air_value *sum = build_binop(ctx, AIR_OP_ADD, rem, b);
      result = air_build_select(&ctx->b, both, sum, rem);
      break;
   }
   case nir_op_iand:
      result = ibinop(ctx, AIR_OP_AND, src[0], src[1]);
      break;
   case nir_op_ior:
      result = ibinop(ctx, AIR_OP_OR, src[0], src[1]);
      break;
   case nir_op_ixor:
      result = ibinop(ctx, AIR_OP_XOR, src[0], src[1]);
      break;
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
      result = emit_shift(ctx, alu->op, src[0], src[1]);
      break;
   case nir_op_uclz: {
      /* The count of leading zeroes, and whether 0 is undefined. */
      char suffix[16], name[32];
      struct air_value *args[] = {to_int(ctx, src[0]), const_bool(ctx, false)};
      type_suffix(suffix, sizeof(suffix), args[0]->type);
      snprintf(name, sizeof(name), "air.clz.%s", suffix);
      result = air_call(ctx, name, args[0]->type, args, 2);
      break;
   }

   case nir_op_bitfield_insert: {
      /* As NIR lowers it where there is no bfm or bfi: insert's low `bits`
       * bits shifted by offset, over base's, and insert whole for a field
       * as wide as the value (the shifts take their count modulo it). */
      struct air_value *base = to_int(ctx, src[0]);
      struct air_value *insert = to_int(ctx, src[1]);
      struct air_value *bits = to_int(ctx, src[3]);
      struct air_type *element = element_type_of(base);
      struct air_value *one = splat(ctx, air_const_int(element, 1), components);
      struct air_value *mask = emit_shift(
         ctx, nir_op_ishl,
         build_binop(ctx, AIR_OP_SUB, emit_shift(ctx, nir_op_ishl, one, bits),
                     one),
         src[2]);
      struct air_value *outside = build_binop(
         ctx, AIR_OP_XOR, mask,
         splat(ctx, air_const_int(element, ~0ull), components));
      struct air_value *field = build_binop(
         ctx, AIR_OP_OR, build_binop(ctx, AIR_OP_AND, base, outside),
         build_binop(ctx, AIR_OP_AND,
                     emit_shift(ctx, nir_op_ishl, insert, src[2]), mask));
      struct air_value *whole = emit_compare(
         ctx, nir_op_ult,
         splat(ctx,
               air_const_int(element_type_of(bits), bit_size_of(base) - 1),
               components),
         bits);
      result = air_build_select(&ctx->b, whole, insert, field);
      break;
   }

   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract: {
      /* Metal's extract_bits, as Apple's public compiler writes it
       * (air.extract_bits.u.i32(value, offset, bits)): 0 for no bits,
       * undefined past the value's width, as NIR's. Its offset and count
       * are one for the whole vector, NIR's are one a component, so a
       * vector is extracted component by component. */
      char name[48], suffix[16];
      struct air_value *value = to_int(ctx, src[0]);
      struct air_value *offset = resize_int(ctx, src[1], 32, false);
      struct air_value *bits = resize_int(ctx, src[2], 32, false);
      struct air_type *element = element_type_of(value);
      type_suffix(suffix, sizeof(suffix), element);
      snprintf(name, sizeof(name), "air.extract_bits.%c.%s",
               alu->op == nir_op_ibitfield_extract ? 's' : 'u', suffix);
      result = components == 1 ? NULL
                               : air_const_poison(vec_type(ctx, element,
                                                           components));
      for (unsigned i = 0; i < components; i++) {
         uint8_t c = i;
         struct air_value *args[3] = {swizzle(ctx, value, &c, 1),
                                      swizzle(ctx, offset, &c, 1),
                                      swizzle(ctx, bits, &c, 1)};
         struct air_value *part = air_call(ctx, name, element, args, 3);
         result = components == 1 ? part
                                  : build_insert_element(ctx, result, part, i);
      }
      break;
   }

   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ieq:
   case nir_op_ine:
      result = emit_compare(ctx, alu->op, src[0], src[1]);
      break;

   case nir_op_ball_fequal2:
   case nir_op_ball_fequal3:
   case nir_op_ball_fequal4:
      result = reduce_bools(
         ctx, emit_compare(ctx, nir_op_feq, src[0], src[1]), true);
      break;
   case nir_op_ball_iequal2:
   case nir_op_ball_iequal3:
   case nir_op_ball_iequal4:
      result = reduce_bools(
         ctx, emit_compare(ctx, nir_op_ieq, src[0], src[1]), true);
      break;
   case nir_op_bany_fnequal2:
   case nir_op_bany_fnequal3:
   case nir_op_bany_fnequal4:
      result = reduce_bools(
         ctx, emit_compare(ctx, nir_op_fneu, src[0], src[1]), false);
      break;
   case nir_op_bany_inequal2:
   case nir_op_bany_inequal3:
   case nir_op_bany_inequal4:
      result = reduce_bools(
         ctx, emit_compare(ctx, nir_op_ine, src[0], src[1]), false);
      break;

   case nir_op_bcsel:
      src[2] = to_kind_of(ctx, src[2], src[1]);
      result = air_build_select(&ctx->b, src[0], src[1], src[2]);
      break;

   case nir_op_b2f16:
   case nir_op_b2f32: {
      struct air_type *element = float_type(ctx, bit_size);
      result = air_build_select(
         &ctx->b, src[0], splat(ctx, air_const_float(element, 1.0), components),
         splat(ctx, air_const_float(element, 0.0), components));
      break;
   }
   case nir_op_b2b1:
      if (bit_size_of(src[0]) == 1) {
         result = src[0];
      } else {
         struct air_value *val = to_int(ctx, src[0]);
         struct air_value *zero =
            splat(ctx, air_const_int(int_type(ctx, bit_size_of(val)), 0),
                  components);
         result = emit_compare(ctx, nir_op_ine, val, zero);
      }
      break;
   case nir_op_b2b32: {
      struct air_value *b1 = src[0];
      if (bit_size_of(b1) != 1) {
         struct air_value *val = to_int(ctx, b1);
         struct air_value *zero =
            splat(ctx, air_const_int(int_type(ctx, bit_size_of(val)), 0),
                  components);
         b1 = emit_compare(ctx, nir_op_ine, val, zero);
      }
      result = build_resize(ctx, AIR_OP_SEXT, b1,
                            vec_type(ctx, int_type(ctx, bit_size), components));
      break;
   }

   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
   case nir_op_b2i64:
      result = build_resize(ctx, AIR_OP_ZEXT, src[0],
                            vec_type(ctx, int_type(ctx, bit_size), components));
      break;

   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i64:
      result = air_convert(ctx, to_float(ctx, src[0]), 'f', 's',
                           int_type(ctx, bit_size));
      break;
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u64:
      result = air_convert(ctx, to_float(ctx, src[0]), 'f', 'u',
                           int_type(ctx, bit_size));
      break;
   case nir_op_i2f16:
   case nir_op_i2f32:
      result = air_convert(ctx, to_int(ctx, src[0]), 's', 'f',
                           float_type(ctx, bit_size));
      break;
   case nir_op_u2f16:
   case nir_op_u2f32:
      result = air_convert(ctx, to_int(ctx, src[0]), 'u', 'f',
                           float_type(ctx, bit_size));
      break;
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f32:
      /* As Apple's public compiler writes half(x) and float(h): a cast for
       * one value, air.convert for a vector (probes/c3.metal). */
      src[0] = to_float(ctx, src[0]);
      if (bit_size_of(src[0]) == bit_size)
         result = src[0];
      else if (components_of(src[0]) == 1)
         result = air_build_cast(&ctx->b,
                                 bit_size < bit_size_of(src[0]) ? AIR_OP_FPTRUNC
                                                                : AIR_OP_FPEXT,
                                 src[0], float_type(ctx, bit_size));
      else
         result = air_convert(ctx, src[0], 'f', 'f', float_type(ctx, bit_size));
      break;
   case nir_op_i2i8:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_i2i64:
      result = resize_int(ctx, src[0], bit_size, true);
      break;
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64:
      result = resize_int(ctx, src[0], bit_size, false);
      break;

   default:
      fail(ctx, "the operation %s", nir_op_infos[alu->op].name);
      result =
         air_const_undef(vec_type(ctx, int_type(ctx, bit_size), components));
      break;
   }

   set_fast(alu, result);
   ctx->defs[alu->def.index] = result;
}

static void
emit_load_const(struct air_ctx *ctx, nir_load_const_instr *load)
{
   struct air_type *element = int_type(ctx, load->def.bit_size);
   struct air_value *values[NIR_MAX_VEC_COMPONENTS];

   for (unsigned i = 0; i < load->def.num_components; i++) {
      uint64_t value = load->def.bit_size == 1
                          ? load->value[i].b
                          : nir_const_value_as_uint(load->value[i],
                                                    load->def.bit_size);
      values[i] = air_const_int(element, value);
   }
   ctx->defs[load->def.index] =
      load->def.num_components == 1
         ? values[0]
         : air_const_vector(values, load->def.num_components);
}

/*
 * Inputs, outputs and buffers.
 */

static struct air_value *
arg(struct air_ctx *ctx, int index)
{
   if (index < 0) {
      fail(ctx, "an argument that was not declared");
      return air_const_undef(ctx->i32);
   }
   return air_function_param(ctx->fn, index);
}

static struct air_value *
sysval(struct air_ctx *ctx, enum air_sysval value)
{
   return arg(ctx, ctx->sysval_arg[value]);
}

static void
emit_load_input(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[0])) {
      fail(ctx, "an input indexed by a variable");
      return;
   }
   unsigned location =
      nir_intrinsic_io_semantics(intr).location + nir_src_as_uint(intr->src[0]);
   unsigned first = nir_intrinsic_component(intr);

   if (location >= AIR_IO_SLOTS || ctx->input_arg[location] < 0) {
      fail(ctx, "input %u, which no variable declares", location);
      return;
   }
   uint8_t components[4];
   for (unsigned i = 0; i < intr->def.num_components; i++)
      components[i] = first + i;
   ctx->defs[intr->def.index] =
      swizzle(ctx, arg(ctx, ctx->input_arg[location]), components,
              intr->def.num_components);
}

/*
 * A fragment input read where the shader says, at an offset or at a sample
 * by its number (interpolateAtOffset, interpolateAtSample): load_interpolated_input
 * on Metal's interpolant<T, P>, as Apple's public compiler writes
 *
 *   in.a.interpolate_at_offset(o)  air.interpolate_offset_perspective.v4f32(
 *                                     %struct._interpolant_t addrspace(1)*,
 *                                     <2 x float>)
 *   in.a.interpolate_at_sample(s)  air.interpolate_sample_perspective.v4f32(
 *                                     ..., i32)
 *
 * and _center_ and _centroid_ with no operand (probes p1.metal). Every read
 * of such an input goes through the interpolant, at the centre, the centroid
 * or the shader's sample too.
 */
static void
emit_load_interpolated_input(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
   unsigned location = nir_intrinsic_io_semantics(intr).location;
   if (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1])) {
      fail(ctx, "an interpolated input indexed by a variable");
      return;
   }
   if (location >= AIR_IO_SLOTS || ctx->input_arg[location] < 0 ||
       !ctx->interpolant[location] || bary == NULL) {
      fail(ctx, "interpolated input %u, which no interpolant declares",
           location);
      return;
   }
   const struct air_io_slot *slot = &ctx->inputs[location];
   struct air_type *type =
      type_for(ctx, nir_type_float, slot->bit_size, slot->components);
   struct air_value *args[2] = {arg(ctx, ctx->input_arg[location]), NULL};
   unsigned count = 1;
   const char *where;
   switch (bary->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
      where = "center";
      break;
   case nir_intrinsic_load_barycentric_centroid:
      where = "centroid";
      break;
   case nir_intrinsic_load_barycentric_sample:
      where = "sample";
      args[count++] = sysval(ctx, AIR_SYSVAL_SAMPLE_ID);
      break;
   case nir_intrinsic_load_barycentric_at_sample:
      where = "sample";
      args[count++] =
         resize_int(ctx, to_int(ctx, get_src(ctx, bary->src[0])), 32, true);
      break;
   case nir_intrinsic_load_barycentric_at_offset: {
      /* Vulkan's offset is from the pixel's centre, Metal's from its
       * corner, as nir_to_msl writes it. */
      struct air_value *offset = to_float(ctx, get_src(ctx, bary->src[0]));
      where = "offset";
      args[count++] = fbinop(
         ctx, AIR_OP_FADD, offset,
         splat(ctx, air_const_float(element_type_of(offset), 0.5),
               components_of(offset)));
      break;
   }
   default:
      fail(ctx, "an input interpolated by %s",
           nir_intrinsic_infos[bary->intrinsic].name);
      return;
   }
   char suffix[16], name[80];
   type_suffix(suffix, sizeof(suffix), type);
   snprintf(name, sizeof(name), "air.interpolate_%s_%s.%s", where,
            slot->interpolation == INTERP_MODE_NOPERSPECTIVE
               ? "no_perspective"
               : "perspective",
            suffix);
   struct air_value *value = air_call(ctx, name, type, args, count);
   uint8_t components[4];
   unsigned first = nir_intrinsic_component(intr);
   for (unsigned i = 0; i < intr->def.num_components; i++)
      components[i] = first + i;
   ctx->defs[intr->def.index] =
      swizzle(ctx, value, components, intr->def.num_components);
}

static void
emit_load_output(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   unsigned location = nir_intrinsic_io_semantics(intr).location;
   if (ctx->nir->info.stage != MESA_SHADER_FRAGMENT ||
       location < FRAG_RESULT_DATA0 || location > FRAG_RESULT_DATA7 ||
       !nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) != 0 ||
       ctx->fetch_arg[location - FRAG_RESULT_DATA0] < 0) {
      fail(ctx, "an output read back that is no colour attachment");
      return;
   }
   unsigned first = nir_intrinsic_component(intr);
   uint8_t components[4];
   for (unsigned i = 0; i < intr->def.num_components; i++)
      components[i] = first + i;
   ctx->defs[intr->def.index] =
      swizzle(ctx, arg(ctx, ctx->fetch_arg[location - FRAG_RESULT_DATA0]),
              components, intr->def.num_components);
}

static void
emit_store_output(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[1])) {
      fail(ctx, "an output indexed by a variable");
      return;
   }
   /* The outputs are kept as values and returned at the end, so a store
    * has to be where the function ends. nir_lower_io_vars_to_temporaries
    * sees to that. */
   if (intr->instr.block != ctx->return_block) {
      fail(ctx, "an output stored inside control flow");
      return;
   }
   unsigned location =
      nir_intrinsic_io_semantics(intr).location + nir_src_as_uint(intr->src[1]);
   if (ctx->nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir_intrinsic_io_semantics(intr).dual_source_blend_index)
      location += AIR_DUAL_SOURCE;
   unsigned first = nir_intrinsic_component(intr);
   unsigned mask = nir_intrinsic_write_mask(intr);
   struct air_value *value = get_src(ctx, intr->src[0]);

   /* The clip distances are one array, four to a slot. */
   if (ctx->nir->info.stage == MESA_SHADER_VERTEX &&
       (location == VARYING_SLOT_CLIP_DIST0 ||
        location == VARYING_SLOT_CLIP_DIST1)) {
      first += 4 * (location - VARYING_SLOT_CLIP_DIST0);
      location = VARYING_SLOT_CLIP_DIST0;
   }

   struct air_result *result = NULL;
   for (unsigned i = 0; i < ctx->num_results; i++) {
      if (ctx->results[i].location == location)
         result = &ctx->results[i];
   }
   if (!result) {
      fail(ctx, "output %u, which no variable declares", location);
      return;
   }

   if (result->type->kind == AIR_TYPE_ARRAY) {
      value = to_float(ctx, value);
      for (unsigned i = 0; i < intr->src[0].ssa->num_components; i++) {
         if (!(mask & BITFIELD_BIT(i)) || first + i >= result->type->n)
            continue;
         uint8_t component = i;
         struct air_value *part = swizzle(ctx, value, &component, 1);
         result->value =
            air_build_insert_value(&ctx->b, result->value, part, first + i);
         /* And into user(clip_N) for the fragment function. */
         for (unsigned r = 0; r < ctx->num_results; r++) {
            struct air_result *user = &ctx->results[r];
            if (user->location == AIR_CLIP_VARYING0 + (first + i) / 4)
               user->value = build_insert_element(ctx, user->value, part,
                                                  (first + i) % 4);
         }
      }
      return;
   }

   value = type_is_float(result->type) ? to_float(ctx, value)
                                       : to_int(ctx, value);

   unsigned have = air_type_components(result->type);
   if (have == 1) {
      if (mask & 1)
         result->value = swizzle(ctx, value, (uint8_t[]){0}, 1);
      return;
   }
   if (first == 0 && components_of(value) == have &&
       mask == BITFIELD_MASK(have)) {
      result->value = value;
      return;
   }
   for (unsigned i = 0; i < intr->src[0].ssa->num_components; i++) {
      if (!(mask & BITFIELD_BIT(i)) || first + i >= have)
         continue;
      uint8_t component = i;
      result->value =
         build_insert_element(ctx, result->value,
                              swizzle(ctx, value, &component, 1), first + i);
   }
}

static struct air_value *
gep_bytes(struct air_ctx *ctx, struct air_value *pointer,
          struct air_value *offset)
{
   return air_build_gep(&ctx->b, ctx->i8, pointer, &offset, 1);
}

/* A place in a buffer: the argument of a binding's entry and a byte offset. */
static struct air_value *
buffer_pointer(struct air_ctx *ctx, unsigned entry, struct air_value *offset)
{
   return gep_bytes(ctx, arg(ctx, ctx->binding_arg[entry]),
                    to_int(ctx, offset));
}

static struct air_value *
pointer_at(struct air_ctx *ctx, struct air_value *pointer, unsigned bytes)
{
   return bytes ? gep_bytes(ctx, pointer, const_i32(ctx, bytes)) : pointer;
}

/* Reads a value of NIR's from memory. Three components are read one by
 * one: a vector of three is as long as one of four in this data layout, and
 * the fourth may lie behind the buffer's end. A bool in memory is 32 bits. */
static struct air_value *
load_value(struct air_ctx *ctx, nir_def *def, struct air_value *pointer,
           unsigned align, bool is_volatile)
{
   unsigned bit_size = def->bit_size == 1 ? 32 : def->bit_size;
   unsigned bytes = bit_size / 8;
   struct air_type *element =
      def_is_float(def) && (bit_size == 32 || bit_size == 16)
         ? float_type(ctx, bit_size)
         : int_type(ctx, bit_size);
   struct air_value *value;

   align = MIN2(align ? align : bytes, bytes);
   if (def->num_components == 3) {
      value = air_const_poison(air_type_vector(ctx->m, element, 3));
      for (unsigned i = 0; i < 3; i++) {
         struct air_value *part = air_build_load(
            &ctx->b, element, pointer_at(ctx, pointer, i * bytes), align);
         part->instr.is_volatile = is_volatile;
         value = build_insert_element(ctx, value, part, i);
      }
   } else {
      /* What the offset is known to be a multiple of, and no more than a
       * component's size: a block's members lie as its layout says and not
       * as LLVM's vectors would like. */
      value = air_build_load(&ctx->b,
                             vec_type(ctx, element, def->num_components),
                             pointer, align);
      value->instr.is_volatile = is_volatile;
   }
   if (def->bit_size == 1)
      value = air_build_icmp(&ctx->b, AIR_ICMP_NE, value,
                             air_const_null(value->type));
   return value;
}

/*
 * SPIR-V's OpAtomicLoad and OpAtomicStore, which NIR leaves as loads and
 * stores with ACCESS_ATOMIC, as Metal's atomic_load_explicit and
 * atomic_store_explicit with memory_order_relaxed (probes mm.metal):
 *
 *   air.atomic.local.load.i32(pointer, 0, 1, 0, true)
 *   air.atomic.local.store.i32(pointer, value, 0, 1, 0, true)
 *
 * AIR 2.9 takes separate order, scope, memory flags and volatile
 * operands. Global uses scope 2. A plain load or store is not
 * enough: Apple's GPU does not order a plain access to the memory a thread
 * group shares against atomic_thread_fence at the thread group's scope, so
 * a guard written and read plainly between two such fences can be seen
 * set while the payload it guards is not yet (memory_model's
 * message_passing, a fence at workgroup scope). Only words of 32 bits in
 * the device's or the thread group's memory. Metal has no public 64-bit
 * atomic load or store.
 */
static bool
is_atomic_word(nir_intrinsic_instr *intr, nir_def *value,
               struct air_value *pointer)
{
   unsigned space = pointer->type->n;
   if (!nir_intrinsic_has_access(intr) ||
       !(nir_intrinsic_access(intr) & ACCESS_ATOMIC) ||
       value->num_components != 1)
      return false;
   return value->bit_size == 64 ||
          (value->bit_size == 32 &&
           (space == AIR_AS_DEVICE || space == AIR_AS_THREADGROUP));
}

static struct air_value *
atomic_word(struct air_ctx *ctx, struct air_value *pointer,
            struct air_value *store)
{
   bool local = pointer->type->n == AIR_AS_THREADGROUP;
   pointer = air_build_cast(
      &ctx->b, AIR_OP_BITCAST, pointer,
      air_type_typed_pointer(ctx->m, ctx->i32, pointer->type->n));
   char name[48];
   snprintf(name, sizeof(name), "air.atomic.%s.%s.i32",
            local ? "local" : "global", store ? "store" : "load");
   struct air_value *scope = const_i32(ctx, local ? 1 : 2);
   struct air_value *flags = const_i32(ctx, 0);
   if (store) {
      struct air_value *args[] = {pointer, to_int(ctx, store),
                                  const_i32(ctx, 0), scope, flags,
                                  const_bool(ctx, true)};
      air_call(ctx, name, air_type_void(ctx->m), args, ARRAY_SIZE(args));
      return NULL;
   }
   struct air_value *args[] = {pointer, const_i32(ctx, 0), scope, flags,
                               const_bool(ctx, true)};
   return air_call(ctx, name, ctx->i32, args, ARRAY_SIZE(args));
}

/* load_value, or an atomic load where the access asks for one. */
static struct air_value *
load_access(struct air_ctx *ctx, nir_intrinsic_instr *intr,
            struct air_value *pointer)
{
   if (!is_atomic_word(intr, &intr->def, pointer))
      return load_value(ctx, &intr->def, pointer, nir_intrinsic_align(intr),
                        nir_intrinsic_has_access(intr) &&
                        (nir_intrinsic_access(intr) & ACCESS_VOLATILE));
   if (intr->def.bit_size == 64) {
      fail(ctx, "a 64-bit atomic load (%s)",
           nir_intrinsic_infos[intr->intrinsic].name);
      return NULL;
   }
   struct air_value *value = atomic_word(ctx, pointer, NULL);
   return def_is_float(&intr->def) ? to_float(ctx, value) : value;
}

static int
push_constants_entry(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->info->num_bindings; i++) {
      if (ctx->info->bindings[i].push_constants)
         return i;
   }
   return -1;
}

static void
emit_load_buffer(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   struct air_value *offset;
   int entry;

   if (intr->intrinsic == nir_intrinsic_load_push_constant) {
      entry = push_constants_entry(ctx);
      offset = build_binop(ctx, AIR_OP_ADD,
                           to_int(ctx, get_src(ctx, intr->src[0])),
                           const_i32(ctx, nir_intrinsic_base(intr)));
   } else {
      if (!nir_src_is_const(intr->src[0])) {
         fail(ctx, "a buffer chosen by a variable");
         return;
      }
      entry = nir_src_as_uint(intr->src[0]);
      offset = get_src(ctx, intr->src[1]);
   }
   if (entry < 0 || entry >= (int)ctx->info->num_bindings) {
      fail(ctx, "a buffer that is no binding");
      return;
   }
   ctx->defs[intr->def.index] =
      load_access(ctx, intr, buffer_pointer(ctx, entry, offset));
}

/* A 64-bit number as a pointer: what Metal's source writes as a cast to a
 * pointer, and the public compiler as a plain inttoptr. Memory that is only
 * read is in the constant address space, the rest in the device's. */
static struct air_value *
address_pointer(struct air_ctx *ctx, nir_src address, bool constant)
{
   struct air_value *number = to_int(ctx, get_src(ctx, address));
   struct air_type *type =
      pointer_type(ctx, constant ? AIR_AS_CONSTANT : AIR_AS_DEVICE);
   if (bit_size_of(number) != 64 || components_of(number) != 1) {
      fail(ctx, "an address that is not one number of 64 bits");
      return air_const_undef(type);
   }
   return air_build_cast(&ctx->b, AIR_OP_INTTOPTR, number, type);
}

/* A place in the memory a thread group shares: a byte offset and a base. */
static struct air_value *
shared_pointer(struct air_ctx *ctx, nir_src offset, unsigned base)
{
   if (!ctx->shared) {
      fail(ctx, "memory a thread group shares, of no size");
      return air_const_undef(pointer_type(ctx, AIR_AS_THREADGROUP));
   }
   struct air_value *at = to_int(ctx, get_src(ctx, offset));
   if (base)
      at = build_binop(ctx, AIR_OP_ADD, at, const_i32(ctx, base));
   return gep_bytes(ctx, &ctx->shared->value, at);
}

/* Object and mesh functions share the payload in Metal address space 6. */
static struct air_value *
payload_pointer(struct air_ctx *ctx, nir_src offset, unsigned base)
{
   struct air_value *at = to_int(ctx, get_src(ctx, offset));
   if (base)
      at = build_binop(ctx, AIR_OP_ADD, at, const_i32(ctx, base));
   return gep_bytes(ctx, air_function_param(ctx->fn, ctx->payload_arg), at);
}

/* A place in the shader's constant data: a byte offset and a base.
 *
 * The data is one array of 32-bit words with its values, internal and in
 * the constant address space, and a read goes through its address as one of
 * bytes. That is what Apple's public compiler writes for the source
 * KosmicKrisp's nir_to_msl makes of the same NIR,
 *
 *   constant uint constant_data[N] = {...};
 *   *(constant T *)((constant uchar *)constant_data + base + offset)
 *
 * which is `@constant_data = internal unnamed_addr addrspace(2) constant
 * [N x i32] [...], align 4`, a getelementptr of i8 on the array's address
 * cast to a pointer to i8, and a load of T through another cast.
 *
 * An offset past the last place a value of that size has is read as the
 * last place: a shader's wrong index gets a value of the table's and not
 * what lies behind it. */
static struct air_value *
constant_pointer(struct air_ctx *ctx, nir_src offset, unsigned base,
                 unsigned bytes)
{
   unsigned size = ctx->nir->constant_data_size;
   unsigned words = DIV_ROUND_UP(size, 4);
   if (base + bytes > words * 4) {
      fail(ctx, "constant data read past its end");
      return air_const_undef(pointer_type(ctx, AIR_AS_CONSTANT));
   }
   if (!ctx->constant_data) {
      const uint8_t *data = ctx->nir->constant_data;
      struct air_type *type = air_type_array(ctx->m, ctx->i32, words);
      struct air_value **elements =
         ralloc_array(ctx->m, struct air_value *, words);
      for (unsigned i = 0; i < words; i++) {
         uint32_t word = 0;
         memcpy(&word, data + i * 4, MIN2(4, size - i * 4));
         elements[i] = air_const_int(ctx->i32, word);
      }
      ctx->constant_data =
         air_add_global(ctx->m, "constant_data", type, AIR_AS_CONSTANT);
      ctx->constant_data->initializer =
         air_const_aggregate(type, elements, words);
      ctx->constant_data->constant = true;
      ctx->constant_data->linkage = AIR_LINKAGE_INTERNAL;
      ctx->constant_data->unnamed_addr = true;
      ctx->constant_data->align = 4;
   }
   struct air_value *at = to_int(ctx, get_src(ctx, offset));
   struct air_value *last = const_i32(ctx, words * 4 - base - bytes);
   at = air_build_select(&ctx->b,
                         air_build_icmp(&ctx->b, AIR_ICMP_ULT, at, last), at,
                         last);
   if (base)
      at = build_binop(ctx, AIR_OP_ADD, at, const_i32(ctx, base));
   return gep_bytes(ctx, &ctx->constant_data->value, at);
}

/*
 * Subgroups, as Apple's public compiler writes Metal's SIMD-group functions
 * (tools/pvg-shader/probes/a3.metal):
 *
 *   air.simd_shuffle.T(value, i16 lane)        read_invocation, shuffle
 *   air.simd_broadcast_first.T(value)          read_first_invocation
 *   i64 air.simd_ballot.i64(i1)                ballot, of which NIR wants
 *                                              the low 32 bits
 *   i1 air.simd_any(i1), air.simd_all(i1)      vote_any, vote_all
 *   i1 air.simd_is_first()                     elect
 *   air.simd_OP.T(value)                       reduce: sum, product, min,
 *                                              max, and, or, xor
 *   air.simd_prefix_inclusive_OP.T(value)      inclusive_scan: sum, product
 *   air.simd_prefix_exclusive_OP.T(value)      exclusive_scan
 *
 * T is u.i32 or s.i32 for an integer, f32 for a float. The public compiler
 * declares them convergent, nounwind and willreturn, and so does this; and
 * air.wg.barrier the same (emit_barrier). A barrier that is not convergent
 * may be copied into the arms of a branch before it by Metal's compiler:
 * then the threads of a SIMD-group that took the other arm pass it before
 * the first thread is done with what comes before it.
 */
static struct air_value *
convergent_call(struct air_ctx *ctx, const char *name, struct air_type *returns,
          struct air_value **args, unsigned count)
{
   bool known = air_get_function(ctx->m, name) != NULL;
   struct air_value *call = air_call(ctx, name, returns, args, count);
   if (!known) {
      struct air_function *function = air_get_function(ctx->m, name);
      static const enum air_attr_kind kinds[] = {
         AIR_ATTR_CONVERGENT, AIR_ATTR_NOUNWIND, AIR_ATTR_WILLRETURN};
      for (unsigned i = 0; i < ARRAY_SIZE(kinds); i++)
         air_function_add_attr(function,
                               &(struct air_attr){.at = AIR_ATTR_AT_FUNCTION,
                                                  .kind = kinds[i]});
   }
   return call;
}

static void
emit_subgroup(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   struct air_value **def = &ctx->defs[intr->def.index];
   char name[96], suffix[16];

   switch (intr->intrinsic) {
   case nir_intrinsic_ballot: {
      struct air_value *condition = get_src(ctx, intr->src[0]);
      struct air_value *bits =
         convergent_call(ctx, "air.simd_ballot.i64", ctx->i64, &condition, 1);
      *def = resize_int(ctx, bits, 32, false);
      return;
   }
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all: {
      struct air_value *condition = get_src(ctx, intr->src[0]);
      *def = convergent_call(ctx,
                       intr->intrinsic == nir_intrinsic_vote_any
                          ? "air.simd_any"
                          : "air.simd_all",
                       ctx->i1, &condition, 1);
      return;
   }
   case nir_intrinsic_elect:
      *def = convergent_call(ctx, "air.simd_is_first", ctx->i1, NULL, 0);
      return;
   default:
      break;
   }

   /* A read of another thread's 64 bits, as KosmicKrisp's kernels make for
    * an address: two reads of 32. */
   if (intr->def.num_components == 1 && intr->def.bit_size == 64 &&
       (intr->intrinsic == nir_intrinsic_read_invocation ||
        intr->intrinsic == nir_intrinsic_shuffle ||
        intr->intrinsic == nir_intrinsic_read_first_invocation)) {
      struct air_value *whole = to_int(ctx, get_src(ctx, intr->src[0]));
      struct air_value *halves[2] = {
         resize_int(ctx, whole, 32, false),
         resize_int(ctx,
                    build_binop(ctx, AIR_OP_LSHR, whole,
                                air_const_int(ctx->i64, 32)),
                    32, false),
      };
      bool first = intr->intrinsic == nir_intrinsic_read_first_invocation;
      struct air_value *lane =
         first ? NULL
               : resize_int(ctx, to_int(ctx, get_src(ctx, intr->src[1])), 16,
                            false);
      for (unsigned i = 0; i < 2; i++) {
         struct air_value *args[2] = {halves[i], lane};
         halves[i] = resize_int(
            ctx,
            convergent_call(ctx,
                      first ? "air.simd_broadcast_first.u.i32"
                            : "air.simd_shuffle.u.i32",
                      ctx->i32, args, first ? 1 : 2),
            64, false);
      }
      *def = build_binop(ctx, AIR_OP_OR, halves[0],
                         build_binop(ctx, AIR_OP_SHL, halves[1],
                                     air_const_int(ctx->i64, 32)));
      return;
   }

   if (intr->def.num_components != 1 ||
       (intr->def.bit_size != 32 && intr->def.bit_size != 16)) {
      fail(ctx, "a subgroup operation on %u x %u bits",
           intr->def.num_components, intr->def.bit_size);
      return;
   }

   /* What the operation is, and whether it wants floats and which sign. */
   const char *op = NULL;
   char sign = 'u';
   bool real = false;
   if (intr->intrinsic == nir_intrinsic_reduce ||
       intr->intrinsic == nir_intrinsic_inclusive_scan ||
       intr->intrinsic == nir_intrinsic_exclusive_scan) {
      switch (nir_intrinsic_reduction_op(intr)) {
      case nir_op_iadd: op = "sum"; break;
      case nir_op_fadd: op = "sum"; real = true; break;
      case nir_op_imul: op = "product"; break;
      case nir_op_fmul: op = "product"; real = true; break;
      case nir_op_imin: op = "min"; sign = 's'; break;
      case nir_op_umin: op = "min"; break;
      case nir_op_fmin: op = "min"; real = true; break;
      case nir_op_imax: op = "max"; sign = 's'; break;
      case nir_op_umax: op = "max"; break;
      case nir_op_fmax: op = "max"; real = true; break;
      case nir_op_iand: op = "and"; break;
      case nir_op_ior: op = "or"; break;
      case nir_op_ixor: op = "xor"; break;
      default: break;
      }
      if (!op) {
         fail(ctx, "the subgroup reduction %s",
              nir_op_infos[nir_intrinsic_reduction_op(intr)].name);
         return;
      }
   }

   struct air_value *value = get_src(ctx, intr->src[0]);
   if (op)
      value = real ? to_float(ctx, value) : to_int(ctx, value);
   type_suffix(suffix, sizeof(suffix), value->type);
   char kind[24];
   if (is_float(value))
      snprintf(kind, sizeof(kind), "%s", suffix);
   else
      snprintf(kind, sizeof(kind), "%c.%s", sign, suffix);

   struct air_value *args[2] = {value, NULL};
   unsigned count = 1;
   switch (intr->intrinsic) {
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_shuffle:
      snprintf(name, sizeof(name), "air.simd_shuffle.%s", kind);
      args[1] = resize_int(ctx, to_int(ctx, get_src(ctx, intr->src[1])), 16,
                           false);
      count = 2;
      break;
   case nir_intrinsic_read_first_invocation:
      snprintf(name, sizeof(name), "air.simd_broadcast_first.%s", kind);
      break;
   case nir_intrinsic_reduce:
      snprintf(name, sizeof(name), "air.simd_%s.%s", op, kind);
      break;
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      if (strcmp(op, "sum") && strcmp(op, "product")) {
         fail(ctx, "a subgroup scan of %s", op);
         return;
      }
      snprintf(name, sizeof(name), "air.simd_prefix_%s_%s.%s",
               intr->intrinsic == nir_intrinsic_inclusive_scan ? "inclusive"
                                                               : "exclusive",
               op, kind);
      break;
   default:
      UNREACHABLE("not a subgroup operation");
   }
   *def = convergent_call(ctx, name, value->type, args, count);
}

/* An alloca at the start of the entry block, where LLVM wants it, made from
 * wherever the translation is. */
static struct air_value *
entry_alloca(struct air_ctx *ctx, struct air_type *type, unsigned align)
{
   struct air_builder saved = ctx->b;
   struct air_block *entry = ctx->block_start[0];
   if (list_is_empty(&entry->instrs))
      air_position_at_end(&ctx->b, entry);
   else
      air_position_before(&ctx->b,
                          list_first_entry(&entry->instrs, struct air_value,
                                           instr.link));
   struct air_value *memory = air_build_alloca(&ctx->b, type, align);
   ctx->b = saved;
   return memory;
}

/* A place in NIR's scratch, the function's own memory: a byte offset, and a
 * base, which load_scratch and store_scratch have none of. */
static struct air_value *
scratch_pointer(struct air_ctx *ctx, nir_src offset, unsigned base)
{
   if (!ctx->nir->scratch_size) {
      fail(ctx, "scratch memory of no size");
      return air_const_undef(pointer_type(ctx, AIR_AS_PRIVATE));
   }
   if (!ctx->scratch)
      ctx->scratch = entry_alloca(
         ctx, air_type_array(ctx->m, ctx->i8, align(ctx->nir->scratch_size, 16)),
         16);
   struct air_value *at = to_int(ctx, get_src(ctx, offset));
   if (base)
      at = build_binop(ctx, AIR_OP_ADD, at, const_i32(ctx, base));
   return gep_bytes(ctx, ctx->scratch, at);
}

/*
 * Barriers and atomics, as the public compiler writes them for Metal's
 * threadgroup_barrier and atomic_*_explicit with memory_order_relaxed
 * (tools/pvg-shader/probes/t4.metal and SPIRV-Cross's source for the
 * set's compute shaders):
 *
 *   air.wg.barrier(flags, 5, scope)   flags: 1 device, 2 threadgroup,
 *   air.atomic.fence(flags, 5, scope) 4 texture, or'ed
 *   air.atomic.global.OP.T(pointer, value, 0, 2, 0, false)
 *   air.atomic.local.OP.T(pointer, value, 0, 1, 0, false)
 *
 * with OP add.u, min.s, max.u, and.u, xchg and so on, and T i32. A
 * comparing exchange, atomic_compare_exchange_weak_explicit
 * (tools/pvg-shader/probes/a1.metal), takes the expected value through a
 * pointer to memory of the function's own and returns the old value:
 *
 *   air.atomic.global.cmpxchg.weak.i32(pointer, expected, desired, 0, 0,
 *                                       2, 0, false)
 *
 * and local with 1. The public compiler takes the exchange as done where
 * the old value is the expected one, which is NIR's meaning as well.
 */

static void
emit_barrier(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
   unsigned flags = 0;
   if (modes & (nir_var_mem_ssbo | nir_var_mem_global))
      flags |= 1;
   if (modes & nir_var_mem_shared)
      flags |= 2;
   /* In an object function the payload is a separate address space.
    * Metal's mem_object_data is independent of mem_threadgroup. */
   if (ctx->nir->info.stage == MESA_SHADER_TASK &&
       ctx->nir->info.task_payload_size && (modes & nir_var_mem_task_payload))
      flags |= 16;
   if (modes & nir_var_image)
      flags |= 4;
   if (nir_intrinsic_memory_scope(intr) == SCOPE_NONE)
      flags = 0;

   const char *name;
   if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP)
      name = "air.wg.barrier";
   else if (flags)
      name = "air.atomic.fence";
   else
      return;
   /* Metal's thread_scope: 1 the thread group, 2 the device (probes
    * mm.metal). A fence at the thread group's scope does not make a write
    * to a buffer or a texture seen by another thread group, nor by another
    * vertex or fragment; Vulkan's queue family and device scopes ask for
    * that. */
   unsigned scope =
      nir_intrinsic_memory_scope(intr) >= SCOPE_QUEUE_FAMILY ? 2 : 1;
   struct air_value *args[] = {const_i32(ctx, flags), const_i32(ctx, 5),
                               const_i32(ctx, scope)};
   if (!strcmp(name, "air.wg.barrier"))
      convergent_call(ctx, name, air_type_void(ctx->m), args, 3);
   else
      air_call(ctx, name, air_type_void(ctx->m), args, 3);
}

/* The first access to a buffer of a raster order group waits for the earlier
 * fragments of the pixel, the last lets the later ones go on. */
static void
emit_interlock(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->info->num_bindings; i++) {
      if (!ctx->info->bindings[i].raster_order)
         continue;
      air_build_load(&ctx->b, ctx->i32, arg(ctx, ctx->binding_arg[i]), 4)
         ->instr.is_volatile = true;
      return;
   }
   fail(ctx, "an interlock without a buffer of a raster order group");
}

static bool
is_mask_constant64(nir_scalar s)
{
   return nir_scalar_is_const(s) &&
          (nir_scalar_as_uint(s) == 0 || nir_scalar_as_uint(s) == UINT64_MAX);
}

/* A whole-word mask can vary by invocation. Prove it is zero or all ones
 * from the NIR expression, never from a sample of the input data. */
static bool
is_mask64(nir_scalar s)
{
   if (!nir_scalar_is_alu(s))
      return is_mask_constant64(s);

   switch (nir_scalar_alu_op(s)) {
   case nir_op_bcsel:
      return is_mask_constant64(nir_scalar_chase_alu_src(s, 1)) &&
             is_mask_constant64(nir_scalar_chase_alu_src(s, 2));
   case nir_op_ineg: {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      return nir_scalar_is_alu(x) && nir_scalar_alu_op(x) == nir_op_b2i64;
   }
   case nir_op_ishr: {
      nir_scalar shift = nir_scalar_chase_alu_src(s, 1);
      return nir_scalar_is_const(shift) && nir_scalar_as_uint(shift) == 63;
   }
   default:
      return false;
   }
}

/* Metal's ulong min and max modify a whole word without returning its
 * previous value. Keep the original data operand and surrounding barriers,
 * including for identities such as add(0) that still require an atomic RMW. */
static bool
select_atomic64(struct air_ctx *ctx, nir_intrinsic_instr *intr, nir_atomic_op *op)
{
   const char *name = nir_intrinsic_infos[intr->intrinsic].name;
   /* Mixing native min/max with the lock protocol on aliases would lose
    * updates. Refuse all 64-bit atomics left outside the protocol. */
   if (ctx->options->atomic64_locks_offset) {
      fail(ctx, "a 64-bit atomic outside the device lock protocol (%s)", name);
      return false;
   }
   if (intr->def.num_components != 1) {
      fail(ctx, "a vector 64-bit atomic (%s)", name);
      return false;
   }
   if (*op == nir_atomic_op_cmpxchg || *op == nir_atomic_op_fcmpxchg) {
      fail(ctx, "a 64-bit atomic compare-exchange (%s)", name);
      return false;
   }
   unsigned data;
   switch (intr->intrinsic) {
   case nir_intrinsic_global_atomic:
      data = 1;
      break;
   case nir_intrinsic_ssbo_atomic:
      data = 2;
      break;
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_bindless_image_atomic:
      data = 3;
      break;
   default:
      fail(ctx, "a 64-bit atomic in unsupported storage (%s)", name);
      return false;
   }
   nir_scalar operand = nir_scalar_resolved(intr->src[data].ssa, 0);
   if (*op == nir_atomic_op_xchg && is_mask_constant64(operand)) {
      *op = nir_scalar_is_zero(operand) ? nir_atomic_op_umin : nir_atomic_op_umax;
   } else if ((*op == nir_atomic_op_iand || *op == nir_atomic_op_ior) &&
              is_mask64(operand)) {
      /* For either mask m, x & m = min(x, m) and x | m = max(x, m). */
      *op = *op == nir_atomic_op_iand ? nir_atomic_op_umin : nir_atomic_op_umax;
   } else if ((*op == nir_atomic_op_iadd || *op == nir_atomic_op_isub ||
               *op == nir_atomic_op_ixor) && nir_scalar_is_zero(operand)) {
      *op = nir_atomic_op_umax;
   }
   if (*op != nir_atomic_op_umin && *op != nir_atomic_op_umax) {
      nir_op alu = nir_atomic_op_to_alu(*op);
      const char *operation = *op == nir_atomic_op_xchg ? "exchange"
                              : alu != nir_num_opcodes ? nir_op_infos[alu].name
                                                       : "modify";
      fail(ctx, "a 64-bit atomic %s (%s)", operation, name);
      return false;
   }
   if (!nir_def_is_unused(&intr->def)) {
      fail(ctx, "a 64-bit atomic requiring the previous value (%s)", name);
      return false;
   }
   return true;
}

static void
emit_atomic(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   static const struct {
      nir_atomic_op op;
      const char *name;
   } ops[] = {
      {nir_atomic_op_iadd, "add.u"}, {nir_atomic_op_imin, "min.s"},
      {nir_atomic_op_umin, "min.u"}, {nir_atomic_op_imax, "max.s"},
      {nir_atomic_op_umax, "max.u"}, {nir_atomic_op_iand, "and.u"},
      {nir_atomic_op_ior, "or.u"},   {nir_atomic_op_ixor, "xor.u"},
      {nir_atomic_op_xchg, "xchg"},  {nir_atomic_op_cmpxchg, "cmpxchg.weak"},
      /* VK_EXT_shader_atomic_float's add: Metal's atomic<float>,
       * air.atomic.global.add.f32 on a float pointer (probes p3.metal). */
      {nir_atomic_op_fadd, "add"},
   };
   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   bool wide = intr->def.bit_size == 64;
   if (wide && !select_atomic64(ctx, intr, &op))
      return;
   const char *op_name = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      if (ops[i].op == op)
         op_name = ops[i].name;
   }
   if (!op_name) {
      fail(ctx, "the atomic operation %u", op);
      return;
   }
   if (!wide && (intr->def.bit_size != 32 || intr->def.num_components != 1)) {
      fail(ctx, "an atomic operation on %u bits", intr->def.bit_size);
      return;
   }

   struct air_value *pointer;
   unsigned data;
   bool local = false;
   switch (intr->intrinsic) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      if (!nir_src_is_const(intr->src[0])) {
         fail(ctx, "a buffer chosen by a variable");
         return;
      }
      pointer = buffer_pointer(ctx, nir_src_as_uint(intr->src[0]),
                               get_src(ctx, intr->src[1]));
      data = 2;
      break;
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      pointer = shared_pointer(ctx, intr->src[0], nir_intrinsic_base(intr));
      data = 1;
      local = true;
      break;
   default:
      pointer = address_pointer(ctx, intr->src[0], false);
      data = 1;
      break;
   }
   /* Each AIR atomic takes a pointer to its operand type. */
   bool real = op == nir_atomic_op_fadd;
   struct air_type *word = wide ? ctx->i64 : real ? ctx->f32 : ctx->i32;
   pointer = air_build_cast(
      &ctx->b, AIR_OP_BITCAST, pointer,
      air_type_typed_pointer(ctx->m, word, pointer->type->n));
   char name[64];
   snprintf(name, sizeof(name), "air.atomic.%s.%s.%s",
            local ? "local" : "global", op_name,
            wide ? "i64" : real ? "f32" : "i32");
   if (real) {
      struct air_value *args[] = {
         pointer, to_float(ctx, get_src(ctx, intr->src[data])),
         const_i32(ctx, 0), const_i32(ctx, local ? 1 : 2), const_i32(ctx, 0),
         const_bool(ctx, false),
      };
      ctx->defs[intr->def.index] = air_call(ctx, name, word, args, 6);
      return;
   }
   if (op == nir_atomic_op_cmpxchg) {
      /* The value to write comes after the expected one. */
      nir_src desired = intr->src[data + 1];
      if (!ctx->expected)
         ctx->expected = entry_alloca(ctx, ctx->i32, 4);
      struct air_value *expected = air_build_cast(
         &ctx->b, AIR_OP_BITCAST, ctx->expected,
         air_type_typed_pointer(ctx->m, ctx->i32, 0));
      air_build_store(&ctx->b, to_int(ctx, get_src(ctx, intr->src[data])),
                      expected, 4);
      struct air_value *args[] = {
         pointer,           expected,           to_int(ctx, get_src(ctx, desired)),
         const_i32(ctx, 0), const_i32(ctx, 0),  const_i32(ctx, local ? 1 : 2),
         const_i32(ctx, 0), const_bool(ctx, false),
      };
      ctx->defs[intr->def.index] = air_call(ctx, name, ctx->i32, args, 8);
      return;
   }
   bool is_volatile = wide && (nir_intrinsic_access(intr) & ACCESS_VOLATILE);
   struct air_value *args[] = {
      pointer, to_int(ctx, get_src(ctx, intr->src[data])), const_i32(ctx, 0),
      const_i32(ctx, local ? 1 : 2), const_i32(ctx, 0), const_bool(ctx, is_volatile),
   };
   if (wide)
      air_call(ctx, name, air_type_void(ctx->m), args, 6);
   else
      ctx->defs[intr->def.index] = air_call(ctx, name, ctx->i32, args, 6);
}

static void
emit_store_ssbo(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   struct air_value *pointer;

   if (intr->intrinsic == nir_intrinsic_store_global) {
      pointer = address_pointer(ctx, intr->src[1], false);
   } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
      pointer = scratch_pointer(ctx, intr->src[1], 0);
   } else if (intr->intrinsic == nir_intrinsic_store_task_payload) {
      pointer = payload_pointer(ctx, intr->src[1], nir_intrinsic_base(intr));
   } else if (intr->intrinsic == nir_intrinsic_store_shared) {
      pointer = shared_pointer(ctx, intr->src[1], nir_intrinsic_base(intr));
   } else {
      if (!nir_src_is_const(intr->src[1])) {
         fail(ctx, "a buffer chosen by a variable");
         return;
      }
      pointer = buffer_pointer(ctx, nir_src_as_uint(intr->src[1]),
                               get_src(ctx, intr->src[2]));
   }
   struct air_value *value = get_src(ctx, intr->src[0]);
   if (is_atomic_word(intr, intr->src[0].ssa, pointer)) {
      if (intr->src[0].ssa->bit_size == 64) {
         fail(ctx, "a 64-bit atomic store (%s)",
              nir_intrinsic_infos[intr->intrinsic].name);
         return;
      }
      atomic_word(ctx, pointer, value);
      return;
   }
   unsigned components = intr->src[0].ssa->num_components;
   unsigned mask = nir_intrinsic_write_mask(intr);
   unsigned bit_size = intr->src[0].ssa->bit_size;

   if (bit_size == 1) {
      value = build_resize(ctx, AIR_OP_ZEXT, value,
                           vec_type(ctx, ctx->i32, components));
      bit_size = 32;
   }
   unsigned bytes = bit_size / 8;
   unsigned align = MIN2(nir_intrinsic_align(intr), bytes);

   bool is_volatile = nir_intrinsic_has_access(intr) &&
                      (nir_intrinsic_access(intr) & ACCESS_VOLATILE);
   if (mask == BITFIELD_MASK(components) && components != 3) {
      struct air_value *store = air_build_store(&ctx->b, value, pointer, align);
      store->instr.is_volatile = is_volatile;
      return;
   }
   for (unsigned i = 0; i < components; i++) {
      if (!(mask & BITFIELD_BIT(i)))
         continue;
      uint8_t component = i;
      struct air_value *part = swizzle(ctx, value, &component, 1);
      struct air_value *store =
         air_build_store(&ctx->b, part, pointer_at(ctx, pointer, i * bytes), align);
      store->instr.is_volatile = is_volatile;
   }
}

/* A call that makes no value, in a block of its own that is entered where
 * the condition holds. What follows goes on in a new block. */
static void
emit_void_call_if(struct air_ctx *ctx, struct air_value *condition,
                  const char *name, struct air_value **args, unsigned count)
{
   if (!condition) {
      air_call(ctx, name, air_type_void(ctx->m), args, count);
      return;
   }
   struct air_block *then = air_append_block(ctx->fn);
   struct air_block *after = air_append_block(ctx->fn);
   air_build_cond_br(&ctx->b, condition, then, after);
   air_position_at_end(&ctx->b, then);
   air_call(ctx, name, air_type_void(ctx->m), args, count);
   air_build_br(&ctx->b, after);
   air_position_at_end(&ctx->b, after);
}

static void
emit_derivative(struct air_ctx *ctx, nir_intrinsic_instr *intr,
                const char *name)
{
   struct air_value *value = to_float(ctx, get_src(ctx, intr->src[0]));
   ctx->defs[intr->def.index] = air_math(ctx, name, false, true, &value, 1);
}

/*
 * KosmicKrisp's driver intrinsics. Its shaders reach everything through
 * memory: the buffers bound at the argument table's indices are the only
 * arguments, and a texture or a sampler is read from memory as Metal's
 * source reads one from an argument buffer.
 */

/* The binding of a buffer at a buffer slot, -1 if none. */
static int
buffer_at_slot(struct air_ctx *ctx, unsigned slot)
{
   for (unsigned i = 0; i < ctx->info->num_bindings; i++) {
      const struct air_binding *binding = &ctx->info->bindings[i];
      if (binding->kind == AIR_BINDING_BUFFER && binding->slot == slot &&
          !binding->push_constants)
         return i;
   }
   return -1;
}

/* load_buffer_ptr_kk and load_per_draw_ptr_kk: the address of the buffer
 * bound at a slot, as Metal's source writes (ulong)&buf.contents[0]. */
static struct air_value *
buffer_address(struct air_ctx *ctx, unsigned slot)
{
   int entry = buffer_at_slot(ctx, slot);
   if (entry < 0) {
      fail(ctx, "an address of buffer %u, which is no binding", slot);
      return air_const_undef(ctx->i64);
   }
   return air_build_cast(&ctx->b, AIR_OP_PTRTOINT,
                         arg(ctx, ctx->binding_arg[entry]), ctx->i64);
}

/* load_texture_handle_kk and load_depth_texture_kk: the texture whose
 * handle lies at an address, *(constant texture2d<...> *)address, which
 * the public compiler writes as a load of the 64-bit handle and an
 * inttoptr of it to the texture's typed pointer. A texel buffer is Metal's
 * texture_buffer, %struct._texture_buffer_1d_t. */
static struct air_value *
texture_from_memory(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   static const char *const dims[] = {
      [GLSL_SAMPLER_DIM_1D] = "1d",     [GLSL_SAMPLER_DIM_2D] = "2d",
      [GLSL_SAMPLER_DIM_3D] = "3d",     [GLSL_SAMPLER_DIM_CUBE] = "cube",
      [GLSL_SAMPLER_DIM_MS] = "2d_ms",  [GLSL_SAMPLER_DIM_BUF] = "_buffer_1d",
      [GLSL_SAMPLER_DIM_RECT] = "2d",   [GLSL_SAMPLER_DIM_EXTERNAL] = "2d",
      [GLSL_SAMPLER_DIM_SUBPASS] = "2d", [GLSL_SAMPLER_DIM_SUBPASS_MS] = "2d_ms",
   };
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   char name[48];
   snprintf(name, sizeof(name), "%s%s%s",
            intr->intrinsic == nir_intrinsic_load_depth_texture_kk ? "depth"
                                                                   : "texture",
            dim < ARRAY_SIZE(dims) && dims[dim] ? dims[dim] : "2d",
            nir_intrinsic_image_array(intr) ? "_array" : "");
   struct air_value *handle = air_build_load(
      &ctx->b, ctx->i64, address_pointer(ctx, intr->src[0], true), 8);
   return air_build_cast(&ctx->b, AIR_OP_INTTOPTR, handle,
                         object_type(ctx, name));
}

/* load_sampler_handle_kk: element `index` of the sampler table, the buffer
 * at slot 1 that Metal's source declares as sampler handles[4096]. */
static struct air_value *
sampler_from_table(struct air_ctx *ctx, nir_src index)
{
   int entry = buffer_at_slot(ctx, 1);
   if (entry < 0) {
      fail(ctx, "a sampler with no sampler table bound");
      return air_const_undef(sampler_type(ctx));
   }
   struct air_value *element = to_int(ctx, get_src(ctx, index));
   if (bit_size_of(element) != 64)
      element = build_resize(ctx, AIR_OP_ZEXT, element, ctx->i64);
   struct air_value *offset =
      build_binop(ctx, AIR_OP_MUL, element, air_const_int(ctx->i64, 8));
   struct air_value *place =
      gep_bytes(ctx, arg(ctx, ctx->binding_arg[entry]), offset);
   return air_build_load(&ctx->b, sampler_type(ctx), place, 8);
}

static struct air_type *
scene_type(struct air_ctx *ctx)
{
   return air_type_typed_pointer(ctx->m,
      air_type_opaque_struct(ctx->m, "struct._instance_acceleration_structure_t"),
      AIR_AS_DEVICE);
}

static struct air_value *
query_call(struct air_ctx *ctx, const char *op, struct air_type *type,
           struct air_value **args, unsigned count)
{
   char name[128];
   snprintf(name, sizeof(name), "air.%s_intersection_query.instancing.triangle_data", op);
   return air_call(ctx, name, type, args, count);
}

static struct air_value *
query_flags(struct air_ctx *ctx, struct air_value *flags, unsigned shift,
            unsigned mask)
{
   return build_binop(ctx, AIR_OP_AND,
                      build_binop(ctx, AIR_OP_LSHR, flags, const_i32(ctx, shift)),
                      const_i32(ctx, mask));
}

static struct air_value *
query_element(struct air_ctx *ctx, struct air_value *index)
{
   struct air_value *indices[] = {const_i32(ctx, 0), index};
   struct air_type *array = air_type_array(ctx->m, ctx->queries[0]->type,
                                          ctx->info->num_ray_queries);
   return air_build_gep(&ctx->b, array, ctx->query_array, indices, 2);
}

static struct air_value *
query_load(struct air_ctx *ctx, nir_intrinsic_instr *intr, struct air_value *q)
{
   bool committed = nir_intrinsic_committed(intr);
   nir_ray_query_value value = nir_intrinsic_ray_query_value(intr);
   struct air_type *vec3 = air_type_vector(ctx->m, ctx->f32, 3);
   struct air_type *type = ctx->i32;
   const char *field;
   const char *verb = "get";
   switch (value) {
   case nir_ray_query_value_tmin:
      return query_call(ctx, "get_ray_min_distance", ctx->f32, &q, 1);
   case nir_ray_query_value_world_ray_origin:
      return query_call(ctx, "get_world_space_ray_origin", vec3, &q, 1);
   case nir_ray_query_value_world_ray_direction:
      return query_call(ctx, "get_world_space_ray_direction", vec3, &q, 1);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return air_build_not(&ctx->b, query_call(ctx, "is_candidate_non_opaque_bounding_box",
                                               ctx->i1, &q, 1));
   case nir_ray_query_value_intersection_type: field = "intersection_type"; break;
   case nir_ray_query_value_intersection_t:
      field = committed ? "distance" : "triangle_distance";
      type = ctx->f32;
      break;
   case nir_ray_query_value_intersection_primitive_index: field = "primitive_id"; break;
   case nir_ray_query_value_intersection_instance_id: field = "instance_id"; break;
   case nir_ray_query_value_intersection_instance_custom_index: field = "user_instance_id"; break;
   case nir_ray_query_value_intersection_geometry_index: field = "geometry_id"; break;
   case nir_ray_query_value_intersection_barycentrics:
      field = "triangle_barycentric_coord";
      type = air_type_vector(ctx->m, ctx->f32, 2);
      break;
   case nir_ray_query_value_intersection_front_face:
      verb = "is";
      field = "triangle_front_facing";
      type = ctx->i1;
      break;
   case nir_ray_query_value_intersection_object_ray_origin:
      field = "ray_origin";
      type = vec3;
      break;
   case nir_ray_query_value_intersection_object_ray_direction:
      field = "ray_direction";
      type = vec3;
      break;
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object: {
      field = value == nir_ray_query_value_intersection_object_to_world
                 ? "object_to_world_transform" : "world_to_object_transform";
      /* AIR returns an unpacked aggregate of four float3 columns. */
      struct air_type *columns[] = {vec3, vec3, vec3, vec3};
      type = air_type_struct(ctx->m, columns, ARRAY_SIZE(columns), false);
      break;
   }
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      field = "primitive_data";
      type = pointer_type(ctx, AIR_AS_DEVICE);
      break;
   default:
      fail(ctx, "unlowered ray query value %u", value);
      return NULL;
   }
   char op[80];
   snprintf(op, sizeof(op), "%s_%s_%s", verb, committed ? "committed" : "candidate", field);
   struct air_value *result = query_call(ctx, op, type, &q, 1);
   switch (value) {
   case nir_ray_query_value_intersection_type:
      return committed ? result : build_binop(ctx, AIR_OP_SUB, result, const_i32(ctx, 1));
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object:
      return air_build_extract_value(&ctx->b, result, nir_intrinsic_column(intr));
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      /* RT v2 stores three packed float3s, with no trailing padding. */
      return load_value(ctx, &intr->def,
                        pointer_at(ctx, result, nir_intrinsic_column(intr) * 12), 4, false);
   default:
      return result;
   }
}

static void
emit_query(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   struct air_value *q;
   if (nir_src_is_const(intr->src[0]) &&
       nir_src_as_uint(intr->src[0]) < ctx->info->num_ray_queries) {
      q = ctx->queries[nir_src_as_uint(intr->src[0])];
   } else if (ctx->query_array && !nir_src_is_const(intr->src[0])) {
      struct air_value *index = to_int(ctx, get_src(ctx, intr->src[0]));
      q = air_build_load(&ctx->b, ctx->queries[0]->type, query_element(ctx, index), 8);
   } else {
      fail(ctx, "a ray query with no traversal object");
      return;
   }
   struct air_type *nothing = air_type_void(ctx->m);
   switch (intr->intrinsic) {
   case nir_intrinsic_rq_initialize: {
      struct air_value *flags = to_int(ctx, get_src(ctx, intr->src[2]));
      struct air_value *scene = air_build_cast(&ctx->b, AIR_OP_INTTOPTR,
         get_src(ctx, intr->src[1]), scene_type(ctx));
      struct air_value *tmin = to_float(ctx, get_src(ctx, intr->src[5]));
      struct air_value *tmax = to_float(ctx, get_src(ctx, intr->src[7]));
      /* Metal skips AABB candidates when min_distance == max_distance == 0,
       * whereas Vulkan uses an inclusive [tMin, tMax] interval. Use FLT_MIN
       * (smallest positive normal float32) when both endpoints are zero. */
      struct air_value *zero = const_f32(ctx, 0.0);
      struct air_value *both_zero = build_binop(
         ctx, AIR_OP_AND, air_build_fcmp(&ctx->b, AIR_FCMP_OEQ, tmin, zero),
         air_build_fcmp(&ctx->b, AIR_FCMP_OEQ, tmax, zero));
      tmax = air_build_select(&ctx->b, both_zero,
                              const_f32(ctx, 1.1754943508222875e-38), tmax);
      struct air_value *args[] = {
         q, to_float(ctx, get_src(ctx, intr->src[4])),
         to_float(ctx, get_src(ctx, intr->src[6])),
         tmin,
         tmax, scene,
         build_binop(ctx, AIR_OP_AND, to_int(ctx, get_src(ctx, intr->src[3])), const_i32(ctx, 255)),
         const_i32(ctx, 0), /* clockwise front face */
         /* Metal front/back = 1/2, Vulkan back/front = bits 4/5. */
         build_binop(ctx, AIR_OP_OR, query_flags(ctx, flags, 5, 1),
                     build_binop(ctx, AIR_OP_SHL, query_flags(ctx, flags, 4, 1), const_i32(ctx, 1))),
         query_flags(ctx, flags, 8, 3), /* cull triangles / boxes */
         query_flags(ctx, flags, 6, 3), /* cull opaque / non-opaque */
         query_flags(ctx, flags, 0, 3), /* force opaque / non-opaque */
         const_i32(ctx, 3), /* assume both geometry types */
         /* Curve basis, type and control point count are unrestricted. */
         const_i32(ctx, -1), const_i32(ctx, -1), const_i32(ctx, 0),
         air_const_int(ctx->i1, 0), /* do not assume identity transforms */
         /* Accept any hit. SkipClosestHitShader has no inline effect. */
         air_build_icmp(&ctx->b, AIR_ICMP_NE, query_flags(ctx, flags, 2, 1), const_i32(ctx, 0)),
      };
      query_call(ctx, "reset", nothing, args, ARRAY_SIZE(args));
      return;
   }
   case nir_intrinsic_rq_proceed:
      ctx->defs[intr->def.index] = query_call(ctx, "next", ctx->i1, &q, 1);
      return;
   case nir_intrinsic_rq_terminate:
      query_call(ctx, "abort", nothing, &q, 1);
      return;
   case nir_intrinsic_rq_confirm_intersection:
      query_call(ctx, "commit_triangle_intersection", nothing, &q, 1);
      return;
   case nir_intrinsic_rq_generate_intersection: {
      struct air_value *args[] = {q, to_float(ctx, get_src(ctx, intr->src[1]))};
      query_call(ctx, "commit_bounding_box_intersection", nothing, args, 2);
      return;
   }
   case nir_intrinsic_rq_load:
      ctx->defs[intr->def.index] = query_load(ctx, intr, q);
      return;
   default: UNREACHABLE("ray query opcode");
   }
}

static void emit_image(struct air_ctx *ctx, nir_intrinsic_instr *intr);

/* Metal gives these primitive attributes dedicated setters. They are part
 * of the primitive layout but do not consume user field indices. */
static const struct {
   unsigned location;
   const char *attribute;
   const char *setter;
   const char *name;
} mesh_primitive_builtins[] = {
   {VARYING_SLOT_PRIMITIVE_ID, "air.primitive_id",
    "air.set_primitive_id_mesh", "id"},
   {VARYING_SLOT_VIEWPORT, "air.viewport_array_index",
    "air.set_viewport_array_index_mesh.i32", "viewport"},
   {VARYING_SLOT_LAYER, "air.render_target_array_index",
    "air.set_render_target_array_index_mesh.i32", "layer"},
   {VARYING_SLOT_CULL_PRIMITIVE, "air.primitive_culled",
    "air.set_primitive_culled_mesh", "culled"},
};

/* Only invocation zero supplies the output counts and task grid. */
static struct air_value *
first_mesh_invocation(struct air_ctx *ctx)
{
   return air_build_icmp(&ctx->b, AIR_ICMP_EQ,
                         sysval(ctx, AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP),
                         const_i32(ctx, 0));
}

static void
emit_mesh_output(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   if (ctx->nir->info.stage != MESA_SHADER_MESH) {
      fail(ctx, "arrayed output outside a mesh shader");
      return;
   }
   struct air_type *none = air_type_void(ctx->m);
   struct air_value *args[] = {air_function_param(ctx->fn, ctx->mesh_arg), NULL, NULL};
   args[1] = build_bitcast(ctx, get_src(ctx, intr->src[1]), ctx->i32);
   if (intr->intrinsic == nir_intrinsic_set_vertex_and_primitive_count) {
      emit_void_call_if(ctx, first_mesh_invocation(ctx),
                        "air.set_primitive_count_mesh", args, 2);
      return;
   }
   unsigned loc = nir_intrinsic_io_semantics(intr).location;
   unsigned mask = nir_intrinsic_write_mask(intr);
   unsigned component = nir_intrinsic_component(intr);
   struct air_value *value = get_src(ctx, intr->src[0]);
   unsigned bits = intr->src[0].ssa->bit_size;
   if (!nir_src_is_const(intr->src[2]) || nir_src_as_uint(intr->src[2]) ||
       (bits != 32 &&
        !(bits == 16 && loc >= VARYING_SLOT_VAR0 && loc <= VARYING_SLOT_VAR31))) {
      fail(ctx, "unsupported mesh output offset or width");
      return;
   }
   if (intr->intrinsic == nir_intrinsic_store_per_primitive_output &&
       intr->num_components == 1 && mask == 1 && component == 0) {
      for (unsigned i = 0; i < ARRAY_SIZE(mesh_primitive_builtins); ++i) {
         if (mesh_primitive_builtins[i].location != loc)
            continue;
         args[2] = build_bitcast(ctx, value, ctx->i32);
         if (loc == VARYING_SLOT_CULL_PRIMITIVE)
            args[2] = air_build_icmp(&ctx->b, AIR_ICMP_NE, args[2],
                                     const_i32(ctx, 0));
         air_call(ctx, mesh_primitive_builtins[i].setter, none, args, 3);
         return;
      }
   }
   if (loc == VARYING_SLOT_POS && mask == 15 && component == 0 &&
       intr->intrinsic == nir_intrinsic_store_per_vertex_output) {
      args[2] = build_bitcast(ctx, value, vec_type(ctx, ctx->f32, 4));
      air_call(ctx, "air.set_position_mesh", none, args, 3);
      if (ctx->nir->info.mesh.primitive_type == MESA_PRIM_POINTS &&
          !(ctx->nir->info.outputs_written & VARYING_BIT_PSIZ)) {
         args[2] = const_f32(ctx, 1.0);
         air_call(ctx, "air.set_point_size_mesh", none, args, 3);
      }
   } else if ((loc == VARYING_SLOT_CLIP_DIST0 || loc == VARYING_SLOT_CLIP_DIST1) &&
              intr->intrinsic == nir_intrinsic_store_per_vertex_output) {
      unsigned first = (loc - VARYING_SLOT_CLIP_DIST0) * 4 + component;
      u_foreach_bit(i, mask) {
         if (first + i >= ctx->nir->info.clip_distance_array_size) {
            fail(ctx, "mesh clip distance outside declared array");
            return;
         }
         struct air_value *v = intr->num_components == 1 ? value :
                               build_extract_element(ctx, value, i);
         struct air_value *data[] = {
            args[0], const_i32(ctx, first + i), args[1], build_bitcast(ctx, v, ctx->f32)
         };
         air_call(ctx, "air.set_clip_distance_mesh", none, data, ARRAY_SIZE(data));
      }
   } else if (loc == VARYING_SLOT_PSIZ && mask == 1 && component == 0 &&
              intr->intrinsic == nir_intrinsic_store_per_vertex_output &&
              intr->num_components == 1) {
      if (ctx->nir->info.mesh.primitive_type == MESA_PRIM_POINTS) {
         args[2] = build_bitcast(ctx, value, ctx->f32);
         air_call(ctx, "air.set_point_size_mesh", none, args, 3);
      }
   } else if (loc >= VARYING_SLOT_VAR0 && loc <= VARYING_SLOT_VAR31) {
      const struct air_io_slot *slot = &ctx->outputs[loc];
      assert(slot->used);
      bool primitive = intr->intrinsic == nir_intrinsic_store_per_primitive_output;
      struct air_type *type =
         type_for(ctx, slot->base_type, slot->bit_size, slot->components);
      char suffix[16], name[64];
      type_suffix(suffix, sizeof(suffix), type);
      snprintf(name, sizeof(name), "air.set_%s_data_mesh.%s",
               primitive ? "primitive" : "vertex", suffix);
      struct air_value *data[] = {
         args[0], const_i32(ctx, ctx->mesh_field[loc - VARYING_SLOT_VAR0]),
         args[1], build_bitcast(ctx, value, type)
      };
      air_call(ctx, name, none, data, ARRAY_SIZE(data));
   } else if (loc == VARYING_SLOT_PRIMITIVE_INDICES &&
              intr->intrinsic == nir_intrinsic_store_per_primitive_output) {
      unsigned stride = mesa_vertices_per_prim(ctx->nir->info.mesh.primitive_type);
      if ((mask << component) & ~BITFIELD_MASK(stride)) {
         fail(ctx, "mesh index exceeds primitive width");
         return;
      }
      struct air_value *base =
         build_binop(ctx, AIR_OP_MUL, args[1], const_i32(ctx, stride));
      u_foreach_bit(i, mask) {
         args[1] = build_binop(ctx, AIR_OP_ADD, base, const_i32(ctx, component + i));
         struct air_value *idx = intr->num_components == 1 ? value : build_extract_element(ctx, value, i);
         args[2] = build_resize(ctx, AIR_OP_TRUNC, build_bitcast(ctx, idx, ctx->i32), ctx->i8);
         air_call(ctx, "air.set_index_mesh", none, args, 3);
      }
   } else {
      fail(ctx, "unsupported mesh output at slot %u", loc);
   }
}

static void
emit_intrinsic(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   struct air_value **def =
      nir_intrinsic_infos[intr->intrinsic].has_dest ? &ctx->defs[intr->def.index]
                                                    : NULL;

   if (nir_intrinsic_is_ray_query(intr->intrinsic)) {
      emit_query(ctx, intr);
      return;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
      emit_load_input(ctx, intr);
      break;
   case nir_intrinsic_load_interpolated_input:
      emit_load_interpolated_input(ctx, intr);
      break;
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
      /* Read where load_interpolated_input reads them. */
      break;
   case nir_intrinsic_launch_mesh_workgroups: {
      if (nir_intrinsic_base(intr)) {
         fail(ctx, "multiple task payloads");
         break;
      }
      struct air_value *args[] = {
         air_function_param(ctx->fn, ctx->mesh_grid_arg),
         build_bitcast(ctx, get_src(ctx, intr->src[0]), vec_type(ctx, ctx->i32, 3)),
      };
      /* Each invocation reaches EmitMeshTasksEXT, but NIR takes the grid
       * dimensions from invocation zero, even across multiple SIMD groups.
       * Keep payload writes outside this condition.
       */
      emit_void_call_if(ctx, first_mesh_invocation(ctx),
                        "air.set_threadgroups_per_grid_mesh_properties", args, 2);
      break;
   }
   case nir_intrinsic_load_task_payload:
      *def = load_access(ctx, intr, payload_pointer(ctx, intr->src[0], nir_intrinsic_base(intr)));
      break;
   case nir_intrinsic_store_task_payload:
      emit_store_ssbo(ctx, intr);
      break;
   case nir_intrinsic_set_vertex_and_primitive_count:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output:
      emit_mesh_output(ctx, intr);
      break;
   case nir_intrinsic_store_output:
      emit_store_output(ctx, intr);
      break;
   case nir_intrinsic_load_output:
      emit_load_output(ctx, intr);
      break;
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_push_constant:
      emit_load_buffer(ctx, intr);
      break;
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_global:
      emit_store_ssbo(ctx, intr);
      break;
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
      *def = load_access(
         ctx, intr,
         address_pointer(ctx, intr->src[0],
                         intr->intrinsic == nir_intrinsic_load_global_constant));
      break;
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_levels:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_bindless_image_fence_kk:
      emit_image(ctx, intr);
      break;

   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
      emit_interlock(ctx);
      break;

   case nir_intrinsic_load_buffer_ptr_kk:
      *def = buffer_address(ctx, nir_intrinsic_binding(intr));
      break;
   case nir_intrinsic_load_per_draw_ptr_kk:
      *def = buffer_address(ctx, 2);
      break;
   case nir_intrinsic_load_texture_handle_kk:
   case nir_intrinsic_load_depth_texture_kk:
      *def = texture_from_memory(ctx, intr);
      break;
   case nir_intrinsic_load_sampler_handle_kk:
      *def = sampler_from_table(ctx, intr->src[0]);
      break;

   case nir_intrinsic_load_vertex_id:
      *def = sysval(ctx, AIR_SYSVAL_VERTEX_ID);
      break;
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      *def = sysval(ctx, AIR_SYSVAL_BASE_VERTEX);
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      *def = build_binop(ctx, AIR_OP_SUB, sysval(ctx, AIR_SYSVAL_VERTEX_ID),
                         sysval(ctx, AIR_SYSVAL_BASE_VERTEX));
      break;
   case nir_intrinsic_load_instance_id:
      /* Metal's number has the base instance in it, as Vulkan's
       * gl_InstanceIndex has. NIR's is without. */
      *def = build_binop(ctx, AIR_OP_SUB, sysval(ctx, AIR_SYSVAL_INSTANCE_ID),
                         sysval(ctx, AIR_SYSVAL_BASE_INSTANCE));
      break;
   case nir_intrinsic_load_base_instance:
      *def = sysval(ctx, AIR_SYSVAL_BASE_INSTANCE);
      break;
   case nir_intrinsic_load_frag_coord:
      *def = sysval(ctx, AIR_SYSVAL_POSITION);
      break;
   case nir_intrinsic_load_front_face:
      *def = sysval(ctx, AIR_SYSVAL_FRONT_FACING);
      break;
   case nir_intrinsic_load_point_coord:
      *def = sysval(ctx, AIR_SYSVAL_POINT_COORD);
      break;
   case nir_intrinsic_load_sample_id:
      *def = sysval(ctx, AIR_SYSVAL_SAMPLE_ID);
      break;
   case nir_intrinsic_load_sample_mask_in:
      *def = sysval(ctx, AIR_SYSVAL_SAMPLE_MASK_IN);
      break;
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
      /* Metal's simd_is_helper_thread(), as nir_to_msl writes both and as
       * Apple's public compiler writes it: a convergent call of no operand
       * (probes p3.metal). KosmicKrisp's nir_lower_helper_writes asks it
       * around every store of a fragment shader. */
      *def = convergent_call(ctx, "air.simd_is_helper_thread", ctx->i1, NULL,
                             0);
      break;
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_from_id: {
      /* Metal's get_sample_position(index), as Apple's compiler writes it:
       * the sample's number and a zero. gl_SamplePosition is that of the
       * sample the function runs for. */
      struct air_value *args[] = {
         intr->intrinsic == nir_intrinsic_load_sample_pos
            ? sysval(ctx, AIR_SYSVAL_SAMPLE_ID)
            : to_int(ctx, get_src(ctx, intr->src[0])),
         const_i32(ctx, 0)};
      *def = air_call(ctx, "air.get_sample_position.v2f32",
                      type_for(ctx, nir_type_float, 32, 2), args, 2);
      break;
   }
   case nir_intrinsic_load_primitive_id:
      *def = sysval(ctx, AIR_SYSVAL_PRIMITIVE_ID);
      break;
   case nir_intrinsic_load_layer_id:
      *def = sysval(ctx, AIR_SYSVAL_LAYER);
      break;
   case nir_intrinsic_load_amplification_id_kk:
      *def = sysval(ctx, AIR_SYSVAL_AMPLIFICATION_ID);
      break;
   case nir_intrinsic_load_global_invocation_id:
      *def = sysval(ctx, AIR_SYSVAL_THREAD_POSITION_IN_GRID);
      break;
   case nir_intrinsic_load_local_invocation_id:
      *def = sysval(ctx, AIR_SYSVAL_THREAD_POSITION_IN_THREADGROUP);
      break;
   case nir_intrinsic_load_workgroup_id:
      *def = sysval(ctx, AIR_SYSVAL_THREADGROUP_POSITION_IN_GRID);
      break;
   case nir_intrinsic_load_num_workgroups:
      *def = sysval(ctx, AIR_SYSVAL_THREADGROUPS_PER_GRID);
      break;
   case nir_intrinsic_load_local_invocation_index:
      *def = sysval(ctx, AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP);
      break;
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_coord_sample:
      *def = sysval(ctx, barycentric_sysval(intr));
      break;
   case nir_intrinsic_load_subgroup_invocation:
      *def = sysval(ctx, AIR_SYSVAL_THREAD_INDEX_IN_SIMDGROUP);
      break;
   case nir_intrinsic_load_subgroup_size:
      *def = sysval(ctx, AIR_SYSVAL_THREADS_PER_SIMDGROUP);
      break;
   case nir_intrinsic_load_subgroup_id:
      *def = sysval(ctx, AIR_SYSVAL_SIMDGROUP_INDEX_IN_THREADGROUP);
      break;
   case nir_intrinsic_load_num_subgroups:
      *def = sysval(ctx, AIR_SYSVAL_SIMDGROUPS_PER_THREADGROUP);
      break;
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_ballot:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_elect:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      emit_subgroup(ctx, intr);
      break;

   case nir_intrinsic_demote:
   case nir_intrinsic_terminate:
      emit_void_call_if(ctx, NULL, "air.discard_fragment", NULL, 0);
      break;
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate_if:
      emit_void_call_if(ctx, get_src(ctx, intr->src[0]), "air.discard_fragment",
                        NULL, 0);
      break;

   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      emit_derivative(ctx, intr, "dfdx");
      break;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      emit_derivative(ctx, intr, "dfdy");
      break;

   case nir_intrinsic_load_shared:
      *def = load_access(
         ctx, intr,
         shared_pointer(ctx, intr->src[0], nir_intrinsic_base(intr)));
      break;
   case nir_intrinsic_load_constant:
      *def = load_value(
         ctx, &intr->def,
         constant_pointer(ctx, intr->src[0], nir_intrinsic_base(intr),
                          intr->def.num_components *
                             (intr->def.bit_size == 1 ? 4
                                                      : intr->def.bit_size / 8)),
         nir_intrinsic_align(intr), false);
      break;
   case nir_intrinsic_store_shared:
      emit_store_ssbo(ctx, intr);
      break;
   case nir_intrinsic_barrier:
      emit_barrier(ctx, intr);
      break;
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_global_atomic_swap:
      emit_atomic(ctx, intr);
      break;
   case nir_intrinsic_load_scratch:
      *def = load_value(ctx, &intr->def,
                        scratch_pointer(ctx, intr->src[0], 0),
                        nir_intrinsic_align(intr), false);
      break;
   case nir_intrinsic_store_scratch:
      emit_store_ssbo(ctx, intr);
      break;

   default:
      fail(ctx, "the intrinsic %s", nir_intrinsic_infos[intr->intrinsic].name);
      break;
   }
}

/*
 * Textures.
 *
 * The functions' names and what they take were read off the public
 * compiler's output for every kind of texture and every way of reading one
 * (tools/pvg-shader/probes/tex.metal in the project this was written in):
 *
 *   air.sample_texture_DIM.T(texture, sampler, where, [layer],
 *                            [true, offset], level given, level or bias,
 *                            least level, access)
 *   air.sample_texture_DIM_grad.T(texture, sampler, where, [layer], ddx,
 *                                 ddy, least level, [true, offset], access)
 *   air.read_texture_DIM.T(texture, air.get_read_sampler(), where,
 *                          [face], [layer], [offset], level or sample,
 *                          access)
 *   air.gather_texture_DIM.T(texture, sampler, where, [layer],
 *                            [true, offset], component, access)
 *   air.get_width_texture_DIM(texture, [level])  and its kin
 *
 * A cube has no offset. A depth texture's functions say depth for texture,
 * take a 1 before the place, return one float, and compare where the name
 * says so, with the value to compare against behind the place and the
 * layer. T is v4f32, s.v4i32 or u.v4i32. Access is 0 for a texture that is
 * sampled and 1 for one that is only read, which a multisampled one is.
 *
 * A uniform texel buffer is a texture_buffer, which is only read, by its
 * handle (the build's own probe of texture_buffer, 2026-11-27):
 *
 *   air.read_texture_buffer_1d.T(texture, air.get_read_sampler(), where, 1)
 *   air.get_width_texture_buffer_1d(texture)
 *
 * with the place one i32, and no level.
 */

struct tex_kind {
   /* "2d", "cube_array" and so on. */
   const char *dim;
   /* How many components say where, without the layer. */
   unsigned coords;
   bool array;
   bool cube;
   bool multisample;
   bool depth;
   bool buffer;
};

/* A texture read from memory by its handle is no binding: whether it is a
 * depth texture is the instruction's to say. */
static bool
get_tex_kind(struct air_ctx *ctx, nir_tex_instr *tex, bool handle,
             struct tex_kind *kind)
{
   memset(kind, 0, sizeof(*kind));
   kind->array = tex->is_array;
   if (handle) {
      kind->depth = tex->is_shadow;
   } else {
      if (tex->texture_index >= ctx->info->num_bindings) {
         fail(ctx, "a texture that is no binding");
         return false;
      }
      const struct air_binding *binding =
         &ctx->info->bindings[tex->texture_index];
      kind->depth = !strncmp(binding->type_name, "depth", 5) ||
                    strstr(binding->type_name, "<depth") != NULL;
   }
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      kind->dim = kind->array ? "1d_array" : "1d";
      kind->coords = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      kind->dim = kind->array ? "2d_array" : "2d";
      kind->coords = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
      kind->dim = "3d";
      kind->coords = 3;
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      kind->dim = kind->array ? "cube_array" : "cube";
      kind->coords = 3;
      kind->cube = true;
      break;
   case GLSL_SAMPLER_DIM_MS:
      kind->dim = kind->array ? "2d_ms_array" : "2d_ms";
      kind->coords = 2;
      kind->multisample = true;
      break;
   case GLSL_SAMPLER_DIM_BUF:
      if (!handle || kind->array || kind->depth) {
         fail(ctx, "a texel buffer that is not reached by its handle");
         return false;
      }
      kind->dim = "buffer_1d";
      kind->coords = 1;
      kind->buffer = true;
      break;
   default:
      fail(ctx, "a texture of dimension %u", tex->sampler_dim);
      return false;
   }
   return true;
}

/* The texture or the sampler itself: the argument, or for an array of them
 * the element that the instruction names. */
static struct air_value *
tex_object(struct air_ctx *ctx, unsigned entry, struct air_value *element)
{
   const struct air_binding *binding = &ctx->info->bindings[entry];
   struct air_value *argument = arg(ctx, ctx->binding_arg[entry]);

   if (binding->count == 1)
      return argument;

   struct air_type *pointer = object_type(
      ctx, binding->kind == AIR_BINDING_TEXTURE ? binding->type_name : "sampler");
   struct air_value *indices[] = {
      const_i32(ctx, 0),
      element ? to_int(ctx, element) : const_i32(ctx, 0),
   };
   struct air_value *place =
      air_build_gep(&ctx->b, air_type_array(ctx->m, pointer, binding->count),
                    argument, indices, 2);
   return air_build_load(&ctx->b, pointer, place, 8);
}

struct call_args {
   struct air_value *values[16];
   unsigned count;
};

static void
push(struct call_args *args, struct air_value *value)
{
   assert(args->count < ARRAY_SIZE(args->values));
   args->values[args->count++] = value;
}

static struct air_value *
read_sampler(struct air_ctx *ctx)
{
   return air_call(ctx, "air.get_read_sampler", sampler_type(ctx), NULL, 0);
}

/* A vector of numbers of 32 bits, put together from calls; components that
 * no call says are 1. */
static struct air_value *
gather_parts(struct air_ctx *ctx, struct air_value **parts, unsigned count,
             unsigned components)
{
   if (components == 1)
      return parts[0];
   struct air_value *value =
      air_const_poison(air_type_vector(ctx->m, ctx->i32, components));
   for (unsigned i = 0; i < components; i++)
      value = build_insert_element(ctx, value,
                                   i < count ? parts[i] : const_i32(ctx, 1), i);
   return value;
}

/* A uniform texel buffer: its texels read by number, and its width. */
static void
emit_tex_buffer(struct air_ctx *ctx, nir_tex_instr *tex,
                struct air_value *texture, struct air_value *coord)
{
   if (tex->op == nir_texop_txs) {
      struct air_value *width = air_call(
         ctx, "air.get_width_texture_buffer_1d", ctx->i32, &texture, 1);
      ctx->defs[tex->def.index] =
         gather_parts(ctx, &width, 1, tex->def.num_components);
      return;
   }
   if (tex->op != nir_texop_txf || !coord) {
      fail(ctx, "the texture operation %u on a texel buffer", tex->op);
      return;
   }
   static const uint8_t first[] = {0, 1, 2, 3};
   nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
   const char *returns_name = base == nir_type_int    ? "s.v4i32"
                              : base == nir_type_uint ? "u.v4i32"
                                                      : "v4f32";
   struct air_type *members[] = {
      air_type_vector(ctx->m, base == nir_type_float ? ctx->f32 : ctx->i32, 4),
      ctx->i8,
   };
   struct air_value *args[] = {
      texture,
      read_sampler(ctx),
      swizzle(ctx, resize_int(ctx, coord, 32, false), first, 1),
      const_i32(ctx, 1),
   };
   char name[64];
   snprintf(name, sizeof(name), "air.read_texture_buffer_1d.%s", returns_name);
   struct air_value *call = air_call(
      ctx, name, air_type_struct(ctx->m, members, 2, false), args, 4);
   struct air_value *value = air_build_extract_value(&ctx->b, call, 0);
   const unsigned want = tex->def.num_components - tex->is_sparse;
   if (tex->is_sparse)
      set_residency(ctx, &tex->def, call);
   if (want < 4)
      value = swizzle(ctx, value, first, want);
   if (tex->def.bit_size != 32)
      value = base == nir_type_float
                 ? from_f32(ctx, value, tex->def.bit_size)
                 : resize_int(ctx, value, tex->def.bit_size,
                              base == nir_type_int);
   ctx->defs[tex->def.index] = value;
}

/* Apple's compiler (macOS 27.3, M6) crashes on some shaders with ray queries
 * that sample at a place it knows, as in sampling a small table at 0.5, 0.5.
 * One known component is enough. The pipeline is lost then, and with it some
 * of those that are compiled at the time. So the place goes through memory that the
 * compiler may not look into. */
static struct air_value *
hide_known_coord(struct air_ctx *ctx, nir_tex_instr *tex, struct air_value *coord)
{
   if (!ctx->info->num_ray_queries)
      return coord;

   int src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   bool known = false;
   for (unsigned i = 0; i < tex->coord_components; i++)
      known |= nir_scalar_is_const(
         nir_scalar_resolved(tex->src[src].src.ssa, i));
   if (!known)
      return coord;

   struct air_value *memory = entry_alloca(ctx, coord->type, 16);
   air_build_store(&ctx->b, coord, memory, 16)->instr.is_volatile = true;
   struct air_value *hidden = air_build_load(&ctx->b, coord->type, memory, 16);
   hidden->instr.is_volatile = true;
   return hidden;
}

static void
emit_tex(struct air_ctx *ctx, nir_tex_instr *tex)
{
   struct air_value *coord = NULL, *bias = NULL, *lod = NULL, *comparator = NULL;
   struct air_value *offset = NULL, *ddx = NULL, *ddy = NULL, *sample = NULL;
   struct air_value *min_lod = NULL, *max_lod = NULL, *texture_element = NULL;
   struct air_value *sampler_element = NULL;
   struct air_value *texture_handle = NULL, *sampler_handle = NULL;
   struct tex_kind kind;

   for (unsigned i = 0; i < tex->num_srcs; i++) {
      struct air_value *value = get_src(ctx, tex->src[i].src);
      switch (tex->src[i].src_type) {
      case nir_tex_src_coord:
         coord = value;
         break;
      case nir_tex_src_bias:
         bias = to_f32(ctx, value);
         break;
      case nir_tex_src_lod:
         lod = value;
         break;
      case nir_tex_src_comparator:
         comparator = to_f32(ctx, value);
         break;
      case nir_tex_src_offset:
         offset = resize_int(ctx, value, 32, true);
         break;
      case nir_tex_src_ddx:
         ddx = to_f32(ctx, value);
         break;
      case nir_tex_src_ddy:
         ddy = to_f32(ctx, value);
         break;
      case nir_tex_src_ms_index:
         sample = resize_int(ctx, value, 32, false);
         break;
      case nir_tex_src_min_lod:
         min_lod = to_f32(ctx, value);
         break;
      case nir_tex_src_max_lod_kk:
         max_lod = to_f32(ctx, value);
         break;
      case nir_tex_src_texture_offset:
         texture_element = value;
         break;
      case nir_tex_src_sampler_offset:
         sampler_element = value;
         break;
      case nir_tex_src_texture_handle:
         texture_handle = value;
         break;
      case nir_tex_src_sampler_handle:
         sampler_handle = value;
         break;
      default:
         fail(ctx, "a texture read with a source of kind %u",
              tex->src[i].src_type);
         return;
      }
   }
   if (!get_tex_kind(ctx, tex, texture_handle != NULL, &kind))
      return;
   if (kind.buffer) {
      emit_tex_buffer(ctx, tex, texture_handle, coord);
      return;
   }

   struct air_value *texture =
      texture_handle ? texture_handle
                     : tex_object(ctx, tex->texture_index, texture_element);
   const char *prefix = kind.depth ? "depth" : "texture";
   nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
   const char *returns_name = kind.depth               ? "f32"
                              : base == nir_type_int   ? "s.v4i32"
                              : base == nir_type_uint  ? "u.v4i32"
                                                       : "v4f32";
   struct air_type *returns_value =
      kind.depth ? ctx->f32
                 : air_type_vector(ctx->m,
                                   base == nir_type_float ? ctx->f32 : ctx->i32,
                                   4);
   struct air_value *access = const_i32(ctx, kind.multisample ? 1 : 0);
   struct air_value *no_offset =
      kind.coords == 1
         ? const_i32(ctx, 0)
         : air_const_null(air_type_vector(ctx->m, ctx->i32, kind.coords));
   static const uint8_t first[] = {0, 1, 2, 3};
   struct call_args args = {0};
   char name[96];

   /* How large, how many levels, how many samples: numbers of 32 bits. */
   if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_texture_samples) {
      static const char *sizes[] = {"width", "height", "depth"};
      struct air_value *parts[4];
      unsigned count = 0;
      struct air_value *level =
         lod ? resize_int(ctx, lod, 32, false) : const_i32(ctx, 0);

      if (tex->op == nir_texop_txs) {
         unsigned dims = kind.cube ? 2 : kind.coords;
         for (unsigned i = 0; i < dims; i++) {
            struct air_value *with_level[] = {texture, level};
            snprintf(name, sizeof(name), "air.get_%s_%s_%s", sizes[i], prefix,
                     kind.dim);
            parts[count++] = air_call(ctx, name, ctx->i32, with_level,
                                      kind.multisample ? 1 : 2);
         }
         if (kind.array) {
            snprintf(name, sizeof(name), "air.get_array_size_%s_%s", prefix,
                     kind.dim);
            parts[count++] = air_call(ctx, name, ctx->i32, &texture, 1);
         }
      } else {
         snprintf(name, sizeof(name), "air.get_num_%s_%s_%s",
                  tex->op == nir_texop_query_levels ? "mip_levels" : "samples",
                  prefix, kind.dim);
         parts[count++] = air_call(ctx, name, ctx->i32, &texture, 1);
      }
      ctx->defs[tex->def.index] =
         gather_parts(ctx, parts, count, tex->def.num_components);
      return;
   }

   if (!coord) {
      fail(ctx, "a texture read with no coordinate");
      return;
   }

   bool fetch = tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms;
   struct air_value *where, *layer = NULL;
   if (fetch) {
      coord = resize_int(ctx, coord, 32, true);
      where = swizzle(ctx, coord, first, kind.cube ? 2 : kind.coords);
      if (kind.array) {
         uint8_t last = tex->coord_components - 1;
         layer = swizzle(ctx, coord, &last, 1);
      }
   } else {
      coord = hide_known_coord(ctx, tex, to_f32(ctx, coord));
      where = swizzle(ctx, coord, first, kind.coords);
      if (kind.array) {
         /* The layer is the nearest whole number. */
         uint8_t last = tex->coord_components - 1;
         struct air_value *rounded = air_math(
            ctx, "rint", true, false,
            (struct air_value *[]){swizzle(ctx, coord, &last, 1)}, 1);
         layer = air_convert(ctx, rounded, 'f', 'u', ctx->i32);
      }
   }

   struct air_value *sampler =
      fetch            ? read_sampler(ctx)
      : sampler_handle ? sampler_handle
                       : tex_object(ctx, tex->sampler_index, sampler_element);

   push(&args, texture);
   push(&args, sampler);
   if (kind.depth)
      push(&args, const_i32(ctx, 1));
   push(&args, where);

   struct air_type *result_members[] = {returns_value, ctx->i8};

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd: {
      bool grad = tex->op == nir_texop_txd;
      if (layer)
         push(&args, layer);
      if (comparator)
         push(&args, comparator);
      if (grad) {
         push(&args, ddx);
         push(&args, ddy);
         push(&args, min_lod ? min_lod : const_f32(ctx, 0.0));
      }
      if (!kind.cube) {
         push(&args, const_bool(ctx, true));
         push(&args, offset ? offset : no_offset);
      }
      if (!grad) {
         push(&args, const_bool(ctx, lod != NULL));
         push(&args, lod    ? to_f32(ctx, lod)
                     : bias ? bias
                            : const_f32(ctx, 0.0));
         push(&args, min_lod ? min_lod : const_f32(ctx, 0.0));
      }
      push(&args, access);
      snprintf(name, sizeof(name), "air.sample_%s%s_%s%s.%s",
               comparator ? "compare_" : "", prefix, kind.dim,
               grad ? "_grad" : "", returns_name);
      break;
   }
   case nir_texop_txf:
   case nir_texop_txf_ms:
      if (kind.cube) {
         /* A cube is read by a place on a face. */
         uint8_t face = 2;
         push(&args, swizzle(ctx, coord, &face, 1));
      }
      if (layer)
         push(&args, layer);
      if (!kind.cube && !kind.multisample && kind.coords > 1)
         push(&args, offset ? offset : no_offset);
      push(&args, kind.multisample
                     ? (sample ? sample : const_i32(ctx, 0))
                     : (lod ? resize_int(ctx, lod, 32, false)
                            : const_i32(ctx, 0)));
      push(&args, access);
      snprintf(name, sizeof(name), "air.read_%s_%s.%s", prefix, kind.dim,
               returns_name);
      break;
   case nir_texop_tg4:
      if (layer)
         push(&args, layer);
      if (comparator)
         push(&args, comparator);
      if (!kind.cube) {
         push(&args, const_bool(ctx, true));
         push(&args, offset ? offset : no_offset);
      }
      /* Which component is gathered; a depth texture has one. */
      if (!kind.depth)
         push(&args, const_i32(ctx, tex->component));
      push(&args, access);
      result_members[0] = air_type_vector(
         ctx->m, base == nir_type_float || kind.depth ? ctx->f32 : ctx->i32, 4);
      snprintf(name, sizeof(name), "air.gather_%s%s_%s.%s",
               comparator ? "compare_" : "", prefix, kind.dim,
               kind.depth && !comparator ? "v4f32" : returns_name);
      break;
   case nir_texop_lod: {
      /* The level that would be read, and the level before it is held to
       * the texture's levels. */
      struct air_value *both[2];
      push(&args, access);
      for (unsigned i = 0; i < 2; i++) {
         snprintf(name, sizeof(name), "air.calculate_%s_lod_%s_%s",
                  i ? "unclamped" : "clamped", prefix, kind.dim);
         both[i] = air_call(ctx, name, ctx->f32, args.values, args.count);
      }
      if (bias)
         both[0] = fbinop(ctx, AIR_OP_FADD, both[0], bias);
      if (min_lod)
         both[0] = air_math(ctx, "fmax", true, false,
                            (struct air_value *[]){both[0], min_lod}, 2);
      if (max_lod)
         both[0] = air_math(ctx, "fmin", true, false,
                            (struct air_value *[]){both[0], max_lod}, 2);
      struct air_value *value =
         air_const_poison(air_type_vector(ctx->m, ctx->f32, 2));
      for (unsigned i = 0; i < 2; i++)
         value = build_insert_element(ctx, value, both[i], i);
      if (tex->def.bit_size != 32)
         value = from_f32(ctx, value, tex->def.bit_size);
      ctx->defs[tex->def.index] = value;
      return;
   }
   default:
      fail(ctx, "the texture operation %u", tex->op);
      return;
   }

   struct air_type *returns =
      air_type_struct(ctx->m, result_members, 2, false);
   struct air_value *call =
      air_call(ctx, name, returns, args.values, args.count);
   /* What is read, and a byte beside it that says whether it was there. */
   struct air_value *value = air_build_extract_value(&ctx->b, call, 0);
   const unsigned want = tex->def.num_components - tex->is_sparse;
   if (tex->is_sparse)
      set_residency(ctx, &tex->def, call);

   unsigned have = components_of(value);
   if (have == 1 && want > 1) {
      /* A depth texture read as a colour: the depth, then 0, 0 and 1. */
      struct air_value *wide = air_const_vector(
         (struct air_value *[]){const_f32(ctx, 0.0), const_f32(ctx, 0.0),
                                const_f32(ctx, 0.0), const_f32(ctx, 1.0)},
         4);
      wide = build_insert_element(ctx, wide, value, 0);
      value = swizzle(ctx, wide, first, want);
   } else if (want < have) {
      value = swizzle(ctx, value, first, want);
   }
   if (tex->def.bit_size != 32)
      value = (base == nir_type_float || kind.depth)
                 ? from_f32(ctx, value, tex->def.bit_size)
                 : resize_int(ctx, value, tex->def.bit_size,
                              base == nir_type_int);
   ctx->defs[tex->def.index] = value;
}

/*
 * Storage images: textures read and written in place.
 *
 *   air.read_texture_DIM[.device_coherent].T(texture, air.get_read_sampler(),
 *                          where, [face], [layer], [offset], level, access)
 *   air.write_texture_DIM[.device_coherent].T(texture, where, [face], [layer],
 *                           value, level, access)
 *
 * with access 1 for a texture that is read, 2 written, 3 both. And
 * (tools/pvg-shader/probes/t4.metal and c1.metal):
 *
 *   air.atomic_fetch_OP_explicit_texture_DIM.T(texture, where, [layer],
 *                                              <N x i32> 0, value, 0, access)
 *   air.atomic_exchange_explicit_texture_DIM.T(the same)
 *   air.atomic_compare_exchange_weak_explicit_texture_DIM.T(texture, where,
 *       [layer], <N x i32> 0, <4 x i32> *expected, desired, 0, 0, access)
 *   air.fence_texture_DIM(texture)
 *   air.get_num_mip_levels_texture_DIM(texture)
 *
 * for DIM 2d, 2d_array and 3d, with OP add, min, max, and, or, xor, the
 * value in every component of a vector of four, and the old value in the
 * first component of what it returns; the comparing exchange leaves the old
 * value where the expected one was, and returns whether it was done
 * (emit_image_exchange). What the zeroes after the place say is
 * not known; they are written as the public compiler writes them.
 *
 * A storage texel buffer is a texture_buffer, DIM buffer_1d, by its handle
 * (the build's own probe of texture_buffer, 2026-11-27): the place is one
 * i32, there is no level, its read takes the read sampler, its atomics have
 * no vector of zeroes after the place, and its size is get_width with no
 * level.
 *
 * A storage image is an argument of the function, image_*, or a texture
 * whose handle the shader read from memory, bindless_image_* on what
 * load_texture_handle_kk gave, as KosmicKrisp has them. That load's flags
 * are nir_to_msl's access, MSL_ACCESS_READ 1, WRITE 2 and READ_WRITE 3, the
 * numbers Metal's access takes; nir_to_msl declares a texture that is read
 * and written memory_coherence_device, which names its reads and writes
 * .device_coherent, and so does this.
 */

struct image_ref {
   struct air_value *texture;
   const char *dim;
   unsigned coords;
   bool array, cube;
   unsigned access;
   bool coherent;
   /* The texture's texels are signed integers. */
   bool is_signed;
   /* A texel buffer: no level, and one i32 for the place. */
   bool buffer;
};

/* The load_texture_handle_kk a handle came from, or NULL. */
static nir_intrinsic_instr *
handle_load(nir_src src)
{
   nir_intrinsic_instr *load = nir_src_as_intrinsic(src);
   if (load && load->intrinsic == nir_intrinsic_load_texture_handle_kk)
      return load;
   return NULL;
}

static bool
image_ref(struct air_ctx *ctx, nir_intrinsic_instr *intr, struct image_ref *ref)
{
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool array = nir_intrinsic_image_array(intr);
   bool by_handle = intr->intrinsic != nir_intrinsic_image_load &&
                    intr->intrinsic != nir_intrinsic_image_store &&
                    intr->intrinsic != nir_intrinsic_image_size &&
                    intr->intrinsic != nir_intrinsic_image_atomic &&
                    intr->intrinsic != nir_intrinsic_image_atomic_swap &&
                    intr->intrinsic != nir_intrinsic_image_levels;
   *ref = (struct image_ref){0};

   if (by_handle) {
      nir_intrinsic_instr *load = handle_load(intr->src[0]);
      ref->texture = get_src(ctx, intr->src[0]);
      ref->access = 3;
      if (load) {
         /* The fence has no dimension of its own. */
         dim = nir_intrinsic_image_dim(load);
         array = nir_intrinsic_image_array(load);
         if (nir_intrinsic_flags(load) >= 1 && nir_intrinsic_flags(load) <= 3)
            ref->access = nir_intrinsic_flags(load);
         ref->is_signed =
            nir_alu_type_get_base_type(nir_intrinsic_dest_type(load)) ==
            nir_type_int;
      } else if (intr->intrinsic == nir_intrinsic_bindless_image_fence_kk) {
         fail(ctx, "a fence on a texture that is not loaded by its handle");
         return false;
      }
      ref->coherent = ref->access == 3;
   } else {
      if (!nir_src_is_const(intr->src[0])) {
         fail(ctx, "a storage image chosen by a variable");
         return false;
      }
      unsigned entry = nir_src_as_uint(intr->src[0]);
      const struct air_binding *binding = &ctx->info->bindings[entry];
      ref->texture = arg(ctx, ctx->binding_arg[entry]);
      ref->access = strstr(binding->type_name, ", read>")    ? 1
                    : strstr(binding->type_name, ", write>") ? 2
                                                             : 3;
      ref->is_signed = strstr(binding->type_name, "<int") != NULL;
   }

   ref->array = array;
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      ref->dim = array ? "1d_array" : "1d";
      ref->coords = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
      ref->dim = array ? "2d_array" : "2d";
      ref->coords = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
      ref->dim = "3d";
      ref->coords = 3;
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      ref->dim = array ? "cube_array" : "cube";
      ref->coords = 2;
      ref->cube = true;
      break;
   case GLSL_SAMPLER_DIM_BUF:
      if (!by_handle || array) {
         fail(ctx, "a storage texel buffer that is not reached by its handle");
         return false;
      }
      ref->dim = "buffer_1d";
      ref->coords = 1;
      ref->buffer = true;
      break;
   default:
      fail(ctx, "a storage image of dimension %u", dim);
      return false;
   }
   return true;
}

/* NIR packs the cube face and array layer into a single coordinate. */
static void
push_image_coords(struct air_ctx *ctx, struct call_args *args,
                  const struct image_ref *ref, struct air_value *coord)
{
   static const uint8_t first[] = {0, 1, 2};
   push(args, swizzle(ctx, coord, first, ref->coords));
   if (ref->cube) {
      /* NIR's third coordinate is the face, or six times the layer and
       * the face. */
      uint8_t third = 2;
      struct air_value *face = swizzle(ctx, coord, &third, 1);
      if (ref->array) {
         push(args, build_binop(ctx, AIR_OP_UREM, face, const_i32(ctx, 6)));
         push(args, build_binop(ctx, AIR_OP_UDIV, face, const_i32(ctx, 6)));
      } else {
         push(args, face);
      }
   } else if (ref->array) {
      uint8_t last = ref->coords;
      push(args, swizzle(ctx, coord, &last, 1));
   }
}

/* A comparing exchange on a texel. Metal has only the weak one: it may fail for
 * no reason. And it may compare the whole texel, of which NIR gives one
 * component; the others of a texture with one are 0, 0 and 1. Whatever made it
 * fail, it leaves the texel where the expected value was, so while that has the
 * component asked for, the texel itself is tried next. Not for ever. */
#define IMAGE_EXCHANGE_TRIES 64u

static struct air_value *
emit_image_exchange(struct air_ctx *ctx, const char *name,
                    struct air_value **args, unsigned count,
                    struct air_value *expected, struct air_value *wanted)
{
   struct air_type *v4i32 = air_type_vector(ctx->m, ctx->i32, 4);
   struct air_value *texel = splat(ctx, const_i32(ctx, 0), 4);
   texel = build_insert_element(ctx, texel, wanted, 0);
   texel = build_insert_element(ctx, texel, const_i32(ctx, 1), 3);
   air_build_store(&ctx->b, texel, expected, 16);

   struct air_block *before = air_get_insert_block(&ctx->b);
   struct air_block *attempt = air_append_block(ctx->fn);
   struct air_block *failed = air_append_block(ctx->fn);
   struct air_block *after = air_append_block(ctx->fn);
   air_build_br(&ctx->b, attempt);

   air_position_at_end(&ctx->b, attempt);
   struct air_value *tries = air_build_phi(&ctx->b, ctx->i32);
   air_phi_add_incoming(tries, const_i32(ctx, 1), before);
   struct air_value *done = air_call(ctx, name, ctx->i1, args, count);
   air_build_cond_br(&ctx->b, done, after, failed);

   air_position_at_end(&ctx->b, failed);
   struct air_value *seen = build_extract_element(
      ctx, air_build_load(&ctx->b, v4i32, expected, 16), 0);
   struct air_value *again = build_binop(
      ctx, AIR_OP_AND, air_build_icmp(&ctx->b, AIR_ICMP_EQ, seen, wanted),
      air_build_icmp(&ctx->b, AIR_ICMP_ULT, tries,
                     const_i32(ctx, IMAGE_EXCHANGE_TRIES)));
   air_phi_add_incoming(tries,
                        build_binop(ctx, AIR_OP_ADD, tries, const_i32(ctx, 1)),
                        failed);
   air_build_cond_br(&ctx->b, again, attempt, after);

   air_position_at_end(&ctx->b, after);
   return build_extract_element(
      ctx, air_build_load(&ctx->b, v4i32, expected, 16), 0);
}

static void
emit_image_atomic(struct air_ctx *ctx, nir_intrinsic_instr *intr,
                  const struct image_ref *ref)
{
   static const struct {
      nir_atomic_op op;
      const char *name;
   } ops[] = {
      {nir_atomic_op_iadd, "fetch_add"}, {nir_atomic_op_imin, "fetch_min"},
      {nir_atomic_op_umin, "fetch_min"}, {nir_atomic_op_imax, "fetch_max"},
      {nir_atomic_op_umax, "fetch_max"}, {nir_atomic_op_iand, "fetch_and"},
      {nir_atomic_op_ior, "fetch_or"},   {nir_atomic_op_ixor, "fetch_xor"},
      {nir_atomic_op_xchg, "exchange"},
      {nir_atomic_op_cmpxchg, "compare_exchange_weak"},
   };
   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   bool wide = intr->def.bit_size == 64;
   if (wide && !select_atomic64(ctx, intr, &op))
      return;
   if (wide && (nir_intrinsic_format(intr) != PIPE_FORMAT_R64_UINT ||
                ref->access != 3 ||
                (nir_intrinsic_access(intr) & ACCESS_VOLATILE))) {
      fail(ctx, "a 64-bit atomic on %s outside non-volatile read/write R64_UINT",
           ref->dim);
      return;
   }
   const char *op_name = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      if (ops[i].op == op)
         op_name = ops[i].name;
   }
   bool known_dim = !strcmp(ref->dim, "2d") || !strcmp(ref->dim, "2d_array") ||
                    !strcmp(ref->dim, "3d") || ref->buffer;
   if (!op_name || (!wide && (!known_dim || intr->def.bit_size != 32))) {
      fail(ctx, "an atomic operation %u on a storage image of kind %s", op,
           ref->dim);
      return;
   }
   /* A minimum or a maximum says how it compares; the others are the
    * same either way, and take the texture's kind. */
   bool is_signed = op == nir_atomic_op_imin || op == nir_atomic_op_imax ||
                    ((op != nir_atomic_op_umin && op != nir_atomic_op_umax) &&
                     ref->is_signed);

   struct air_value *coord = to_int(ctx, get_src(ctx, intr->src[1]));
   struct call_args args = {0};
   push(&args, ref->texture);
   push_image_coords(ctx, &args, ref, coord);
   if (!ref->cube && ref->coords > 1)
      push(&args, air_const_null(air_type_vector(ctx->m, ctx->i32, ref->coords)));

   char name[112];
   if (wide) {
      snprintf(name, sizeof(name), "air.atomic_%s_explicit_texture_%s.u.v4i64",
               op == nir_atomic_op_umin ? "min" : "max", ref->dim);
   } else {
      snprintf(name, sizeof(name), "air.atomic_%s_explicit_texture_%s.%c.v4i32",
               op_name, ref->dim, is_signed ? 's' : 'u');
   }
   struct air_type *v4i32 = air_type_vector(ctx->m, ctx->i32, 4);
   if (op == nir_atomic_op_cmpxchg) {
      if (!ctx->expected4)
         ctx->expected4 = entry_alloca(ctx, v4i32, 16);
      struct air_value *expected =
         air_build_cast(&ctx->b, AIR_OP_BITCAST, ctx->expected4,
                        air_type_typed_pointer(ctx->m, v4i32, 0));
      push(&args, expected);
      push(&args, splat(ctx, to_int(ctx, get_src(ctx, intr->src[4])), 4));
      push(&args, const_i32(ctx, 0));
      push(&args, const_i32(ctx, 0));
      push(&args, const_i32(ctx, ref->access));
      ctx->defs[intr->def.index] =
         emit_image_exchange(ctx, name, args.values, args.count, expected,
                             to_int(ctx, get_src(ctx, intr->src[3])));
      return;
   }
   push(&args, splat(ctx, to_int(ctx, get_src(ctx, intr->src[3])), 4));
   push(&args, const_i32(ctx, 0));
   push(&args, const_i32(ctx, ref->access));
   if (wide) {
      air_call(ctx, name, air_type_void(ctx->m), args.values, args.count);
      return;
   }
   struct air_value *old =
      air_call(ctx, name, v4i32, args.values, args.count);
   ctx->defs[intr->def.index] = build_extract_element(ctx, old, 0);
}

static void
emit_image(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   struct image_ref ref;
   if (!image_ref(ctx, intr, &ref))
      return;
   struct air_value *texture = ref.texture;
   struct air_value *access = const_i32(ctx, ref.access);
   const char *dim = ref.dim;
   unsigned coords = ref.coords;
   bool array = ref.array, cube = ref.cube;
   static const uint8_t first[] = {0, 1, 2, 3};
   struct call_args args = {0};
   char name[112];

   switch (intr->intrinsic) {
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      emit_image_atomic(ctx, intr, &ref);
      return;
   case nir_intrinsic_bindless_image_fence_kk:
      snprintf(name, sizeof(name), "air.fence_texture_%s", dim);
      air_call(ctx, name, air_type_void(ctx->m), &texture, 1);
      return;
   case nir_intrinsic_image_levels:
   case nir_intrinsic_bindless_image_levels:
      if (ref.buffer) {
         ctx->defs[intr->def.index] = const_i32(ctx, 1);
         return;
      }
      snprintf(name, sizeof(name), "air.get_num_mip_levels_texture_%s", dim);
      ctx->defs[intr->def.index] = air_call(ctx, name, ctx->i32, &texture, 1);
      return;
   default:
      break;
   }

   if (intr->intrinsic == nir_intrinsic_image_size ||
       intr->intrinsic == nir_intrinsic_bindless_image_size) {
      static const char *sizes[] = {"width", "height", "depth"};
      struct air_value *parts[4];
      unsigned count = 0;
      struct air_value *with_level[] = {texture,
                                        to_int(ctx, get_src(ctx, intr->src[1]))};
      for (unsigned i = 0; i < coords; i++) {
         snprintf(name, sizeof(name), "air.get_%s_texture_%s", sizes[i], dim);
         parts[count++] =
            air_call(ctx, name, ctx->i32, with_level, ref.buffer ? 1 : 2);
      }
      if (array) {
         snprintf(name, sizeof(name), "air.get_array_size_texture_%s", dim);
         parts[count++] = air_call(ctx, name, ctx->i32, &texture, 1);
      }
      ctx->defs[intr->def.index] =
         gather_parts(ctx, parts, count, intr->def.num_components);
      return;
   }

   struct air_value *coord = to_int(ctx, get_src(ctx, intr->src[1]));
   bool store = intr->intrinsic == nir_intrinsic_image_store ||
                intr->intrinsic == nir_intrinsic_bindless_image_store;
   if ((store ? intr->src[3].ssa->bit_size : intr->def.bit_size) == 64) {
      fail(ctx, "a 64-bit %sstorage image %s (%s)",
           nir_intrinsic_access(intr) & ACCESS_ATOMIC ? "atomic " : "",
           store ? "store" : "load", dim);
      return;
   }
   nir_alu_type base = nir_alu_type_get_base_type(
      store ? nir_intrinsic_src_type(intr) : nir_intrinsic_dest_type(intr));
   const char *returns_name = base == nir_type_int    ? "s.v4i32"
                              : base == nir_type_uint ? "u.v4i32"
                                                      : "v4f32";
   const char *coherent = ref.coherent ? ".device_coherent" : "";
   struct air_type *value_type = air_type_vector(
      ctx->m, base == nir_type_float ? ctx->f32 : ctx->i32, 4);

   push(&args, texture);
   if (!store)
      push(&args, read_sampler(ctx));
   push_image_coords(ctx, &args, &ref, coord);

   if (store) {
      struct air_value *value = get_src(ctx, intr->src[3]);
      value = base == nir_type_float ? to_float(ctx, value)
                                     : to_int(ctx, value);
      if (components_of(value) != 4) {
         fail(ctx, "a storage image written with fewer than four components");
         return;
      }
      push(&args, value);
      if (!ref.buffer)
         push(&args, to_int(ctx, get_src(ctx, intr->src[4])));
      push(&args, access);
      snprintf(name, sizeof(name), "air.write_texture_%s%s.%s", dim, coherent,
               returns_name);
      air_call(ctx, name, air_type_void(ctx->m), args.values, args.count);
      return;
   }

   if (!cube && coords > 1)
      push(&args, air_const_null(air_type_vector(ctx->m, ctx->i32, coords)));
   if (!ref.buffer)
      push(&args, to_int(ctx, get_src(ctx, intr->src[3])));
   push(&args, access);
   snprintf(name, sizeof(name), "air.read_texture_%s%s.%s", dim, coherent,
            returns_name);
   struct air_type *members[] = {value_type, ctx->i8};
   struct air_value *call =
      air_call(ctx, name, air_type_struct(ctx->m, members, 2, false),
               args.values, args.count);
   struct air_value *value = air_build_extract_value(&ctx->b, call, 0);
   const bool sparse = intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;
   const unsigned want = intr->def.num_components - sparse;
   if (sparse)
      set_residency(ctx, &intr->def, call);
   if (want < 4)
      value = swizzle(ctx, value, first, want);
   ctx->defs[intr->def.index] = value;
}

/*
 * The function: its arguments, its result, its metadata.
 */

static int
add_arg(struct air_ctx *ctx, struct air_type *type, struct md_list *md)
{
   assert(ctx->num_args < MAX_ARGS);
   int index = ctx->num_args++;
   ctx->arg_types[index] = type;
   /* Each argument's node starts with its number. */
   md->operands[0] = md_i32(ctx, index);
   ctx->arg_md[index] = md_node(ctx, md->operands, md->count);
   return index;
}

/*
 * A colour attachment read in a fragment function, load_output, as
 * KosmicKrisp's blending in the shader (nir_lower_blend) and Zink's
 * framebuffer fetch make it: an argument of four components of the
 * attachment's kind, which Apple's public compiler writes for Metal's
 * `float4 have [[color(0)]]` as
 *
 *   !{i32 ARG, !"air.render_target", i32 N, !"air.arg_type_name",
 *     !"float4", !"air.arg_name", !"have"}
 *
 * (tools/pvg-shader/probes/t4.metal, t4_fetch).
 */
static void
add_fetch_inputs(struct air_ctx *ctx)
{
   nir_alu_type base[8] = {0};
   unsigned bits[8] = {0};

   for (unsigned i = 0; i < 8; i++)
      ctx->fetch_arg[i] = -1;
   nir_foreach_function_impl(impl, ctx->nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_output)
               continue;
            unsigned location = nir_intrinsic_io_semantics(intr).location;
            if (location < FRAG_RESULT_DATA0 || location > FRAG_RESULT_DATA7)
               continue;
            unsigned n = location - FRAG_RESULT_DATA0;
            base[n] = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr));
            if (!base[n])
               base[n] = nir_type_float;
            bits[n] = intr->def.bit_size;
         }
      }
   }
   for (unsigned n = 0; n < 8; n++) {
      if (!bits[n])
         continue;
      struct md_list md = {.count = 1};
      char type_name[16], name[16];
      air_type_name(type_name, sizeof(type_name), base[n], bits[n], 4);
      snprintf(name, sizeof(name), "color_%u", n);
      md_add_string(ctx, &md, "air.render_target");
      md_add_i32(ctx, &md, n);
      md_add_type_and_name(ctx, &md, type_name, name);
      ctx->fetch_arg[n] = add_arg(ctx, type_for(ctx, base[n], bits[n], 4), &md);
   }
}

/* The name that ties a vertex output to the fragment input of the same
 * name, for the slots that are passed as the user's: a generic location by
 * the name SPIRV-Cross gives it, so a function of ours goes with one from
 * its source, and the slots KosmicKrisp emulates cull distances with
 * (msl_nir_lower_clip_cull_distance: the distances themselves, and the
 * primitive's cull values the fragment shader demotes by) by the names
 * nir_to_msl gives them. false for a slot that is no user's. */
static bool
user_name(char *out, size_t size, unsigned location, bool per_primitive)
{
   if (location >= VARYING_SLOT_VAR0)
      snprintf(out, size, per_primitive ? "user(prim_locn%u)" : "user(locn%u)",
               location - VARYING_SLOT_VAR0);
   else if (location == VARYING_SLOT_CULL_DIST0 ||
            location == VARYING_SLOT_CULL_DIST1)
      snprintf(out, size, "user(cull_%u)", location - VARYING_SLOT_CULL_DIST0);
   else if (location == VARYING_SLOT_CULL_PRIMITIVE ||
            location == VARYING_SLOT_CULL_PRIMITIVE + 1)
      snprintf(out, size, "user(cull_primitive_%u)",
               location - VARYING_SLOT_CULL_PRIMITIVE);
   else if (location == VARYING_SLOT_CLIP_DIST0 ||
            location == VARYING_SLOT_CLIP_DIST1)
      snprintf(out, size, "user(clip_%u)", location - VARYING_SLOT_CLIP_DIST0);
   else
      return false;
   return true;
}

static unsigned
mesh_field_align(unsigned bit_size, unsigned components)
{
   unsigned elem = bit_size / 8;
   return components >= 3 ? 4 * elem : components * elem;
}

/* Mesh outputs have already been lowered to indexed stores. AIR numbers
 * vertex and primitive fields independently, starting at zero in each
 * record. Only the user name carries the Vulkan location. Emit fields in
 * descending alignment order to avoid internal struct padding and make
 * mesh record size deterministic. */
static void
add_mesh_fields(struct air_ctx *ctx, struct md_list *vertices,
                struct md_list *primitives)
{
   bool per_primitive[32] = {false};
   unsigned builtins = vertices->count;
   nir_foreach_block(block, nir_shader_get_entrypoint(ctx->nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         bool primitive =
            intr->intrinsic == nir_intrinsic_store_per_primitive_output;
         if (!primitive && intr->intrinsic != nir_intrinsic_store_per_vertex_output)
            continue;
         unsigned loc = nir_intrinsic_io_semantics(intr).location;
         if (loc < VARYING_SLOT_VAR0 || loc > VARYING_SLOT_VAR31)
            continue;

         unsigned varying = loc - VARYING_SLOT_VAR0;
         nir_alu_type base =
            nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));
         unsigned n = intr->num_components;
         unsigned bits = intr->src[0].ssa->bit_size;
         if (!n || n > 4 || (bits != 32 && bits != 16) ||
             nir_intrinsic_component(intr) ||
             nir_intrinsic_write_mask(intr) != BITFIELD_MASK(n) ||
             (base != nir_type_float && base != nir_type_int && base != nir_type_uint)) {
            fail(ctx, "unsupported mesh field at location %u", varying);
            return;
         }
         struct air_io_slot *slot = &ctx->outputs[loc];
         if (slot->used) {
            if (slot->components != n || slot->base_type != base ||
                slot->bit_size != bits || per_primitive[varying] != primitive) {
               fail(ctx, "inconsistent mesh field at location %u", varying);
               return;
            }
            continue;
         }
         *slot = (struct air_io_slot){
            .used = true, .base_type = base, .components = n, .bit_size = bits
         };
         per_primitive[varying] = primitive;
      }
   }

   for (unsigned align = 16; align >= 2; align >>= 1) {
      for (unsigned varying = 0; varying < 32; ++varying) {
         unsigned loc = VARYING_SLOT_VAR0 + varying;
         const struct air_io_slot *slot = &ctx->outputs[loc];
         if (!slot->used ||
             mesh_field_align(slot->bit_size, slot->components) != align)
            continue;

         bool primitive = per_primitive[varying];
         struct md_list *fields = primitive ? primitives : vertices;
         /* Built-ins have their own setters and consume no user indices. */
         unsigned index = primitive ? primitives->count : vertices->count - builtins;
         ctx->mesh_field[varying] = index;
         struct md_list field = {0};
         char user[32], type[16], name[16];
         user_name(user, sizeof(user), loc, primitive);
         air_type_name(type, sizeof(type), slot->base_type, slot->bit_size,
                       slot->components);
         snprintf(name, sizeof(name), "field%u", index);
         md_add_string(ctx, &field, primitive ? "air.mesh_primitive_data"
                                              : "air.mesh_vertex_data");
         md_add_i32(ctx, &field, index);
         md_add_string(ctx, &field, user);
         md_add_type_and_name(ctx, &field, type, name);
         md_add(fields, md_node(ctx, field.operands, field.count));
      }
   }
}

static void
add_stage_inputs(struct air_ctx *ctx)
{
   bool fragment = ctx->nir->info.stage == MESA_SHADER_FRAGMENT;

   for (unsigned location = 0; location < AIR_IO_SLOTS; location++)
      ctx->input_arg[location] = -1;
   if ((ctx->nir->info.stage == MESA_SHADER_TASK || ctx->nir->info.stage == MESA_SHADER_MESH) &&
       ctx->nir->info.task_payload_size) {
      unsigned bytes = ctx->nir->info.task_payload_size;
      struct md_list md = {.count = 1};
      md_add_string(ctx, &md, "air.payload");
      struct air_md *field[] = {md_i32(ctx, 0), md_i32(ctx, 1), md_i32(ctx, bytes),
                                md_string(ctx, "uchar"), md_string(ctx, "data")};
      md_add_string(ctx, &md, "air.struct_type_info");
      md_add(&md, md_node(ctx, field, ARRAY_SIZE(field)));
      md_add_string(ctx, &md, "air.arg_type_size");
      md_add_i32(ctx, &md, bytes);
      md_add_string(ctx, &md, "air.arg_type_align_size");
      md_add_i32(ctx, &md, 1);
      md_add_type_and_name(ctx, &md, "Payload", "payload");
      ctx->payload_arg = add_arg(ctx, pointer_type(ctx, 6), &md);
   }
   if (ctx->nir->info.stage == MESA_SHADER_TASK) {
      struct md_list md = {.count = 1};
      md_add_string(ctx, &md, "air.mesh_grid_properties");
      md_add_type_and_name(ctx, &md, "mesh_grid_properties", "grid");
      struct air_type *grid = air_type_opaque_struct(ctx->m, "struct._mesh_grid_properties_t");
      ctx->mesh_grid_arg = add_arg(ctx, air_type_typed_pointer(ctx->m, grid, 3), &md);
      return;
   }
   if (ctx->nir->info.stage == MESA_SHADER_MESH) {
      const struct shader_info *info = &ctx->nir->info;
      struct md_list position = {0};
      md_add_string(ctx, &position, "air.position");
      md_add_type_and_name(ctx, &position, "float4", "position");
      struct md_list vertices = {0}, primitives = {0};
      md_add(&vertices, md_node(ctx, position.operands, position.count));
      bool points = info->mesh.primitive_type == MESA_PRIM_POINTS;
      bool lines = info->mesh.primitive_type == MESA_PRIM_LINES;
      if (points) {
         struct md_list size = {0};
         md_add_string(ctx, &size, "air.point_size");
         md_add_type_and_name(ctx, &size, "float", "size");
         md_add(&vertices, md_node(ctx, size.operands, size.count));
      }
      if (info->clip_distance_array_size) {
         struct md_list clip = {0};
         md_add_string(ctx, &clip, "air.clip_distance");
         md_add_string(ctx, &clip, "air.clip_distance_array_size");
         md_add_i32(ctx, &clip, info->clip_distance_array_size);
         md_add_type_and_name(ctx, &clip, "float", "distances");
         md_add(&vertices, md_node(ctx, clip.operands, clip.count));
      }
      add_mesh_fields(ctx, &vertices, &primitives);
      for (unsigned i = 0; i < ARRAY_SIZE(mesh_primitive_builtins); ++i) {
         unsigned loc = mesh_primitive_builtins[i].location;
         if (!(info->outputs_written & BITFIELD64_BIT(loc)))
            continue;
         struct md_list field = {0};
         md_add_string(ctx, &field, mesh_primitive_builtins[i].attribute);
         md_add_type_and_name(ctx, &field,
                              loc == VARYING_SLOT_CULL_PRIMITIVE ? "bool" : "uint",
                              mesh_primitive_builtins[i].name);
         md_add(&primitives, md_node(ctx, field.operands, field.count));
      }
      struct air_md *layout[] = {
         md_string(ctx, "air.mesh_type_info"),
         md_node(ctx, vertices.operands, vertices.count),
         md_node(ctx, primitives.operands, primitives.count),
         md_i32(ctx, info->mesh.max_vertices_out),
         md_i32(ctx, info->mesh.max_primitives_out),
         md_string(ctx, points ? "air.point" : lines ? "air.line" : "air.triangle"),
      };
      struct md_list md = {.count = 1};
      md_add_string(ctx, &md, "air.mesh");
      md_add(&md, md_node(ctx, layout, ARRAY_SIZE(layout)));
      char type_name[80];
      snprintf(type_name, sizeof(type_name), "mesh<Vertex, %s, %u, %u, %s>",
               primitives.count ? "Primitive" : "void",
               info->mesh.max_vertices_out, info->mesh.max_primitives_out,
               points ? "point" : lines ? "line" : "triangle");
      md_add_type_and_name(ctx, &md, type_name, "out");
      struct air_type *handle = air_type_opaque_struct(ctx->m, "struct._mesh_t");
      ctx->mesh_arg = add_arg(ctx, air_type_typed_pointer(ctx->m, handle, 7), &md);
      return;
   }
   if (ctx->nir->info.stage == MESA_SHADER_COMPUTE)
      return;

   air_gather_io(ctx->nir, nir_var_shader_in, ctx->inputs);
   if (fragment) {
      nir_foreach_function_impl(impl, ctx->nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_interpolated_input)
                  continue;
               unsigned location = nir_intrinsic_io_semantics(intr).location;
               if (location < AIR_IO_SLOTS)
                  ctx->interpolant[location] = true;
            }
         }
      }
   }
   for (unsigned location = 0; location < AIR_IO_SLOTS; location++) {
      struct air_io_slot *slot = &ctx->inputs[location];
      struct md_list md = {.count = 1};
      char type_name[16], user[32];

      if (!slot->used)
         continue;
      /* gl_ClipDistance and gl_CullDistance: the vertex function's
       * user(clip_N) and user(cull_N) have four, whatever the array's size
       * on either side. */
      if (fragment && (location == VARYING_SLOT_CLIP_DIST0 ||
                       location == VARYING_SLOT_CLIP_DIST1 ||
                       location == VARYING_SLOT_CULL_DIST0 ||
                       location == VARYING_SLOT_CULL_DIST1)) {
         slot->components = 4;
         slot->base_type = nir_type_float;
         slot->bit_size = 32;
      }
      air_type_name(type_name, sizeof(type_name), slot->base_type,
                    slot->bit_size, slot->components);

      if (!fragment) {
         if (location < VERT_ATTRIB_GENERIC0) {
            fail(ctx, "vertex input %u", location);
            continue;
         }
         md_add_string(ctx, &md, "air.vertex_input");
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, location - VERT_ATTRIB_GENERIC0);
         md_add_i32(ctx, &md, 1);
      } else if (location == VARYING_SLOT_PRIMITIVE_ID) {
         md_add_string(ctx, &md, "air.primitive_id");
      } else if (location == VARYING_SLOT_LAYER) {
         md_add_string(ctx, &md, "air.render_target_array_index");
      } else if (location == VARYING_SLOT_VIEWPORT) {
         /* gl_ViewportIndex: a uint with [[viewport_array_index]], as the
          * public compiler writes it (probes p1.metal). */
         md_add_string(ctx, &md, "air.viewport_array_index");
         snprintf(type_name, sizeof(type_name), "uint");
      } else {
         if (!user_name(user, sizeof(user), location, slot->per_primitive)) {
            fail(ctx, "the fragment input %s",
                 gl_varying_slot_name_for_stage(location,
                                                MESA_SHADER_FRAGMENT));
            continue;
         }
         md_add_string(ctx, &md, "air.fragment_input");
         md_add_string(ctx, &md, user);
         bool is_int = slot->base_type != nir_type_float;
         if (ctx->interpolant[location]) {
            if (is_int || slot->interpolation == INTERP_MODE_FLAT) {
               fail(ctx, "a flat input interpolated");
               continue;
            }
            md_add_string(ctx, &md, "air.interpolation_function");
            md_add_string(ctx, &md,
                          slot->interpolation == INTERP_MODE_NOPERSPECTIVE
                             ? "air.no_perspective"
                             : "air.perspective");
            md_add_type_and_name(ctx, &md, type_name, slot->name);
            ctx->input_arg[location] = add_arg(
               ctx,
               air_type_typed_pointer(
                  ctx->m, air_type_opaque_struct(ctx->m, "struct._interpolant_t"),
                  AIR_AS_DEVICE),
               &md);
            continue;
         } else if (slot->interpolation == INTERP_MODE_FLAT || is_int) {
            md_add_string(ctx, &md, "air.flat");
         } else {
            md_add_string(ctx, &md, slot->sample     ? "air.sample"
                                    : slot->centroid ? "air.centroid"
                                                     : "air.center");
            md_add_string(ctx, &md,
                          slot->interpolation == INTERP_MODE_NOPERSPECTIVE
                             ? "air.no_perspective"
                             : "air.perspective");
         }
      }
      md_add_type_and_name(ctx, &md, type_name, slot->name);
      ctx->input_arg[location] = add_arg(
         ctx,
         type_for(ctx, slot->base_type, slot->bit_size, slot->components),
         &md);
   }
   if (fragment)
      add_fetch_inputs(ctx);
}

/* Which of the function's extra arguments an intrinsic reads. */
static void
sysvals_of(const nir_intrinsic_instr *intr, bool need[AIR_NUM_SYSVALS])
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
      need[AIR_SYSVAL_VERTEX_ID] = true;
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      need[AIR_SYSVAL_VERTEX_ID] = true;
      need[AIR_SYSVAL_BASE_VERTEX] = true;
      break;
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      need[AIR_SYSVAL_BASE_VERTEX] = true;
      break;
   case nir_intrinsic_load_instance_id:
      need[AIR_SYSVAL_INSTANCE_ID] = true;
      need[AIR_SYSVAL_BASE_INSTANCE] = true;
      break;
   case nir_intrinsic_load_base_instance:
      need[AIR_SYSVAL_BASE_INSTANCE] = true;
      break;
   case nir_intrinsic_load_frag_coord:
      need[AIR_SYSVAL_POSITION] = true;
      break;
   case nir_intrinsic_load_front_face:
      need[AIR_SYSVAL_FRONT_FACING] = true;
      break;
   case nir_intrinsic_load_point_coord:
      need[AIR_SYSVAL_POINT_COORD] = true;
      break;
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_barycentric_sample:
      need[AIR_SYSVAL_SAMPLE_ID] = true;
      break;
   case nir_intrinsic_load_sample_mask_in:
      need[AIR_SYSVAL_SAMPLE_MASK_IN] = true;
      break;
   case nir_intrinsic_load_primitive_id:
      need[AIR_SYSVAL_PRIMITIVE_ID] = true;
      break;
   case nir_intrinsic_load_layer_id:
      need[AIR_SYSVAL_LAYER] = true;
      break;
   case nir_intrinsic_load_amplification_id_kk:
      need[AIR_SYSVAL_AMPLIFICATION_ID] = true;
      break;
   case nir_intrinsic_load_global_invocation_id:
      need[AIR_SYSVAL_THREAD_POSITION_IN_GRID] = true;
      break;
   case nir_intrinsic_load_local_invocation_id:
      need[AIR_SYSVAL_THREAD_POSITION_IN_THREADGROUP] = true;
      break;
   case nir_intrinsic_load_workgroup_id:
      need[AIR_SYSVAL_THREADGROUP_POSITION_IN_GRID] = true;
      break;
   case nir_intrinsic_load_num_workgroups:
      need[AIR_SYSVAL_THREADGROUPS_PER_GRID] = true;
      break;
   case nir_intrinsic_launch_mesh_workgroups:
   case nir_intrinsic_set_vertex_and_primitive_count:
   case nir_intrinsic_load_local_invocation_index:
      need[AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP] = true;
      break;
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_coord_sample:
      need[barycentric_sysval(intr)] = true;
      break;
   case nir_intrinsic_load_subgroup_invocation:
      need[AIR_SYSVAL_THREAD_INDEX_IN_SIMDGROUP] = true;
      break;
   case nir_intrinsic_load_subgroup_size:
      need[AIR_SYSVAL_THREADS_PER_SIMDGROUP] = true;
      break;
   case nir_intrinsic_load_subgroup_id:
      need[AIR_SYSVAL_SIMDGROUP_INDEX_IN_THREADGROUP] = true;
      break;
   case nir_intrinsic_load_num_subgroups:
      need[AIR_SYSVAL_SIMDGROUPS_PER_THREADGROUP] = true;
      break;
   default:
      break;
   }
}

static void
add_system_values(struct air_ctx *ctx)
{
   bool need[AIR_NUM_SYSVALS] = {0};

   nir_foreach_block(block, nir_shader_get_entrypoint(ctx->nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic)
            sysvals_of(nir_instr_as_intrinsic(instr), need);
      }
   }

   for (unsigned i = 0; i < AIR_NUM_SYSVALS; i++) {
      struct md_list md = {.count = 1};
      struct air_type *type;

      ctx->sysval_arg[i] = -1;
      if (!need[i])
         continue;
      md_add_string(ctx, &md, air_sysvals[i].word);
      if (i == AIR_SYSVAL_SAMPLE_MASK_IN && ctx->nir->info.fs.post_depth_coverage)
         md_add_string(ctx, &md, "air.post_depth_coverage");
      if (i == AIR_SYSVAL_POSITION) {
         md_add_string(ctx, &md, "air.center");
         md_add_string(ctx, &md, "air.no_perspective");
         type = air_type_vector(ctx->m, ctx->f32, 4);
      } else if (i >= AIR_SYSVAL_BARYCENTRIC &&
                 i <= AIR_SYSVAL_BARYCENTRIC_LAST) {
         static const char *const where[] = {"air.center", "air.centroid",
                                             "air.sample"};
         unsigned n = i - AIR_SYSVAL_BARYCENTRIC;
         md_add_string(ctx, &md, where[n / 2]);
         md_add_string(ctx, &md,
                       n % 2 ? "air.no_perspective" : "air.perspective");
         type = air_type_vector(ctx->m, ctx->f32, 3);
      } else if (i == AIR_SYSVAL_POINT_COORD) {
         type = air_type_vector(ctx->m, ctx->f32, 2);
      } else if (i == AIR_SYSVAL_FRONT_FACING) {
         type = ctx->i1;
      } else {
         type = vec_type(ctx, ctx->i32, air_sysvals[i].components);
      }
      md_add_type_and_name(ctx, &md, air_sysvals[i].type_name,
                           air_sysvals[i].name);
      ctx->sysval_arg[i] = add_arg(ctx, type, &md);
   }
}

/* What a block holds, a member at a time: its offset, its size, how many
 * elements if it is an array, its type's name, its name. Left out for a
 * block whose members this can't name. */
static struct air_md *
struct_type_info(struct air_ctx *ctx, const struct glsl_type *type)
{
   struct md_list md = {0};

   if (!glsl_type_is_struct_or_ifc(type) || glsl_get_length(type) > 7)
      return NULL;
   for (unsigned i = 0; i < glsl_get_length(type); i++) {
      const struct glsl_type *member = glsl_get_struct_field(type, i);
      const struct glsl_type *element = glsl_without_array(member);
      char name[24];

      if (glsl_type_is_matrix(element)) {
         if (glsl_get_base_type(element) != GLSL_TYPE_FLOAT)
            return NULL;
         snprintf(name, sizeof(name), "float%ux%u",
                  glsl_get_matrix_columns(element),
                  glsl_get_vector_elements(element));
      } else if (glsl_type_is_vector_or_scalar(element)) {
         nir_alu_type base = nir_get_nir_type_for_glsl_type(element);
         air_type_name(name, sizeof(name), nir_alu_type_get_base_type(base),
                       glsl_get_bit_size(element),
                       glsl_get_vector_elements(element));
      } else {
         return NULL;
      }
      md_add_i32(ctx, &md, glsl_get_struct_field_offset(type, i));
      md_add_i32(ctx, &md, glsl_get_explicit_size(member, false));
      md_add_i32(ctx, &md, glsl_type_is_array(member)
                              ? glsl_get_length(member)
                              : 0);
      md_add_string(ctx, &md, name);
      md_add_string(ctx, &md, glsl_get_struct_elem_name(type, i));
   }
   return md_node(ctx, md.operands, md.count);
}

static const struct glsl_type *
block_type(nir_shader *nir, const struct air_binding *binding)
{
   nir_variable_mode modes = binding->push_constants
                                ? nir_var_mem_push_const
                                : nir_var_mem_ubo | nir_var_mem_ssbo;
   nir_foreach_variable_with_modes(var, nir, modes) {
      if (binding->push_constants ||
          (var->data.descriptor_set == binding->set &&
           var->data.binding == binding->binding))
         return glsl_without_array(var->type);
   }
   return NULL;
}

/* An array of textures or of samplers is handed over as a pointer to a copy
 * of the array: the parameter attribute byval with the array's type. */
static struct air_type *
binding_array_type(struct air_ctx *ctx, const struct air_binding *binding)
{
   struct air_type *pointer = object_type(
      ctx, binding->kind == AIR_BINDING_TEXTURE ? binding->type_name : "sampler");
   return air_type_array(ctx->m, pointer, binding->count);
}

static void
add_bindings(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->info->num_bindings; i++) {
      const struct air_binding *binding = &ctx->info->bindings[i];
      struct md_list md = {.count = 1};
      char array_name[80];
      const char *type_name = binding->type_name;
      struct air_type *type;

      if (binding->count > 1) {
         snprintf(array_name, sizeof(array_name), "array<%s, %u>",
                  binding->type_name, binding->count);
         type_name = array_name;
      }

      switch (binding->kind) {
      case AIR_BINDING_BUFFER: {
         if (binding->acceleration_structure) {
            md_add_string(ctx, &md, "air.instance_acceleration_structure");
            md_add_string(ctx, &md, "air.location_index");
            md_add_i32(ctx, &md, binding->slot);
            md_add_i32(ctx, &md, 1);
            md_add_string(ctx, &md, "air.read");
            md_add_type_and_name(ctx, &md, type_name, binding->name);
            type = scene_type(ctx);
            break;
         }
         unsigned address_space =
            binding->written ? AIR_AS_DEVICE : AIR_AS_CONSTANT;
         const struct glsl_type *block = block_type(ctx->nir, binding);
         struct air_md *members = block ? struct_type_info(ctx, block) : NULL;

         md_add_string(ctx, &md, "air.buffer");
         if (!binding->written) {
            md_add_string(ctx, &md, "air.buffer_size");
            md_add_i32(ctx, &md, binding->size);
         }
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, binding->slot);
         md_add_i32(ctx, &md, 1);
         md_add_string(ctx, &md,
                       binding->written ? "air.read_write" : "air.read");
         md_add_string(ctx, &md, "air.address_space");
         md_add_i32(ctx, &md, address_space);
         if (binding->raster_order) {
            md_add_string(ctx, &md, "air.raster_order_group");
            md_add_i32(ctx, &md, 0);
         }
         if (members) {
            md_add_string(ctx, &md, "air.struct_type_info");
            md_add(&md, members);
         }
         md_add_string(ctx, &md, "air.arg_type_size");
         md_add_i32(ctx, &md, binding->size);
         md_add_string(ctx, &md, "air.arg_type_align_size");
         md_add_i32(ctx, &md, 16);
         md_add_type_and_name(ctx, &md, type_name, binding->name);
         type = pointer_type(ctx, address_space);
         break;
      }
      case AIR_BINDING_TEXTURE:
         /* The slot, and how many slots from there. */
         md_add_string(ctx, &md, "air.texture");
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, binding->slot);
         md_add_i32(ctx, &md, binding->count);
         md_add_string(ctx, &md,
                       strstr(binding->type_name, ", read>")    ? "air.read"
                       : strstr(binding->type_name, ", write>") ? "air.write"
                       : strstr(binding->type_name, ", read_write>")
                          ? "air.read_write"
                          : "air.sample");
         md_add_type_and_name(ctx, &md, type_name, binding->name);
         type = object_type(ctx, binding->type_name);
         break;
      default:
         md_add_string(ctx, &md, "air.sampler");
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, binding->slot);
         md_add_i32(ctx, &md, binding->count);
         md_add_type_and_name(ctx, &md, type_name, binding->name);
         type = sampler_type(ctx);
         break;
      }
      /* An array is a pointer, in no address space of the dialect's, to
       * the array of the textures' or samplers' pointers, the type its
       * byval attribute names. */
      if (binding->count > 1)
         type = air_type_typed_pointer(ctx->m, binding_array_type(ctx, binding),
                                       0);
      ctx->binding_arg[i] = add_arg(ctx, type, &md);
   }
}

static void
add_result(struct air_ctx *ctx, unsigned location, struct md_list *md,
           const char *name)
{
   const struct air_io_slot *slot = &ctx->outputs[location];
   char type_name[16];

   if (ctx->num_results == MAX_RESULTS) {
      fail(ctx, "too many outputs");
      return;
   }
   air_type_name(type_name, sizeof(type_name), slot->base_type,
                 slot->bit_size, slot->components);
   md_add_type_and_name(ctx, md, type_name, name ? name : slot->name);

   struct air_result *result = &ctx->results[ctx->num_results++];
   result->location = location;
   result->type =
      type_for(ctx, slot->base_type, slot->bit_size, slot->components);
   result->value = air_const_null(result->type);
   result->md = md_node(ctx, md->operands, md->count);
}

/* A result of four floats that no NIR variable declares. */
static void
add_vec4_result(struct air_ctx *ctx, unsigned location, struct md_list *md,
                const char *name)
{
   if (ctx->num_results == MAX_RESULTS) {
      fail(ctx, "too many outputs");
      return;
   }
   md_add_type_and_name(ctx, md, "float4", name);
   struct air_result *result = &ctx->results[ctx->num_results++];
   result->location = location;
   result->type = type_for(ctx, nir_type_float, 32, 4);
   result->value = air_const_null(result->type);
   result->md = md_node(ctx, md->operands, md->count);
}

static void
add_results(struct air_ctx *ctx)
{
   if (mesa_shader_stage_uses_workgroup(ctx->nir->info.stage))
      return;

   air_gather_io(ctx->nir, nir_var_shader_out, ctx->outputs);

   if (ctx->nir->info.stage == MESA_SHADER_VERTEX &&
       ctx->nir->info.cull_distance_array_size &&
       !ctx->outputs[VARYING_SLOT_CULL_PRIMITIVE].used) {
      /* Metal has no cull distance: a driver emulates them by a value the
       * fragment shader demotes by, as KosmicKrisp does. Without it the
       * distances would be written and no primitive culled. */
      fail(ctx, "cull distances with no primitive cull values beside them");
      return;
   }
   if (ctx->nir->info.stage == MESA_SHADER_VERTEX) {
      /* user(cull_N) has four floats, as the fragment function reads it. */
      for (unsigned l = VARYING_SLOT_CULL_DIST0; l <= VARYING_SLOT_CULL_DIST1;
           l++) {
         if (ctx->outputs[l].used)
            ctx->outputs[l].components = 4;
      }
      /* A vertex function has a position, written or not. */
      struct air_io_slot *position = &ctx->outputs[VARYING_SLOT_POS];
      position->used = true;
      position->components = 4;
      position->base_type = nir_type_float;
      position->bit_size = 32;
      if (!position->name)
         position->name = "gl_Position";
   }

   for (unsigned location = 0; location < AIR_IO_SLOTS; location++) {
      struct air_io_slot *slot = &ctx->outputs[location];
      struct md_list md = {0};
      char user[32];
      bool widened = false;

      if (!slot->used)
         continue;

      if (ctx->nir->info.stage == MESA_SHADER_VERTEX) {
         if (location == VARYING_SLOT_POS) {
            md_add_string(ctx, &md, "air.position");
         } else if (location == VARYING_SLOT_PSIZ) {
            md_add_string(ctx, &md, "air.point_size");
         } else if (location == VARYING_SLOT_LAYER) {
            slot->base_type = nir_type_uint;
            md_add_string(ctx, &md, "air.render_target_array_index");
         } else if (location == VARYING_SLOT_VIEWPORT) {
            slot->base_type = nir_type_uint;
            md_add_string(ctx, &md, "air.viewport_array_index");
         } else if (location == VARYING_SLOT_CLIP_DIST0) {
            /* One result, an array of floats, as the public compiler
             * writes [[clip_distance]] (tools/pvg-shader/probes/t4.metal). */
            unsigned count = ctx->nir->info.clip_distance_array_size;
            md_add_string(ctx, &md, "air.clip_distance");
            md_add_string(ctx, &md, "air.clip_distance_array_size");
            md_add_i32(ctx, &md, count);
            slot->components = 1;
            add_result(ctx, location, &md, NULL);
            struct air_result *clip = &ctx->results[ctx->num_results - 1];
            clip->type = air_type_array(ctx->m, ctx->f32, count);
            clip->value = air_const_null(clip->type);
            for (unsigned n = 0; n < DIV_ROUND_UP(count, 4); n++) {
               struct md_list user_md = {0};
               char user_clip[32], name[16];
               snprintf(user_clip, sizeof(user_clip), "user(clip_%u)", n);
               snprintf(name, sizeof(name), "clip_%u", n);
               md_add_string(ctx, &user_md, "air.vertex_output");
               md_add_string(ctx, &user_md, user_clip);
               add_vec4_result(ctx, AIR_CLIP_VARYING0 + n, &user_md, name);
            }
            continue;
         } else if (location == VARYING_SLOT_CLIP_DIST1) {
            /* The rest of the clip distances' array. */
            continue;
         } else if (user_name(user, sizeof(user), location, false)) {
            md_add_string(ctx, &md, "air.vertex_output");
            md_add_string(ctx, &md, user);
         } else {
            fail(ctx, "the vertex output %s",
                 gl_varying_slot_name_for_stage(location, MESA_SHADER_VERTEX));
            continue;
         }
      } else {
         /* A colour output has four components, whatever the shader's
          * variable has: Metal makes no pipeline of a function whose output
          * has fewer components than the attachment's format ("fragment
          * shader color output does not have enough components for the
          * pixel format"), which Vulkan allows, and takes one with more.
          * What the shader does not write is zero, and one for alpha, so
          * that blending by the source's alpha keeps what is drawn. */
         if (((location >= FRAG_RESULT_DATA0 &&
               location <= FRAG_RESULT_DATA7) ||
              (location >= FRAG_RESULT_DATA0 + AIR_DUAL_SOURCE &&
               location <= FRAG_RESULT_DATA7 + AIR_DUAL_SOURCE)) &&
             slot->components < 4) {
            slot->components = 4;
            widened = true;
         }

         if (location >= FRAG_RESULT_DATA0 && location <= FRAG_RESULT_DATA7) {
            /* The attachment's index, and which source of a blend. */
            md_add_string(ctx, &md, "air.render_target");
            md_add_i32(ctx, &md, location - FRAG_RESULT_DATA0);
            md_add_i32(ctx, &md, 0);
         } else if (location >= FRAG_RESULT_DATA0 + AIR_DUAL_SOURCE &&
                    location <= FRAG_RESULT_DATA7 + AIR_DUAL_SOURCE) {
            md_add_string(ctx, &md, "air.render_target");
            md_add_i32(ctx, &md,
                       location - FRAG_RESULT_DATA0 - AIR_DUAL_SOURCE);
            md_add_i32(ctx, &md, 1);
         } else if (location == FRAG_RESULT_DEPTH) {
            enum gl_frag_depth_layout layout = ctx->nir->info.fs.depth_layout;
            md_add_string(ctx, &md, "air.depth");
            md_add_string(ctx, &md, "air.depth_qualifier");
            md_add_string(ctx, &md,
                          layout == FRAG_DEPTH_LAYOUT_GREATER ? "air.greater"
                          : layout == FRAG_DEPTH_LAYOUT_LESS  ? "air.less"
                                                              : "air.any");
         } else if (location == FRAG_RESULT_SAMPLE_MASK) {
            slot->base_type = nir_type_uint;
            md_add_string(ctx, &md, "air.sample_mask");
         } else if (location == FRAG_RESULT_STENCIL) {
            /* gl_FragStencilRefARB (VK_EXT_shader_stencil_export): a uint
             * with [[stencil]], as the public compiler writes it. ANGLE
             * copies stencil with it, for WebGL in Chromium. */
            slot->base_type = nir_type_uint;
            md_add_string(ctx, &md, "air.stencil");
         } else {
            fail(ctx, "the fragment output %s",
                 gl_frag_result_name(location));
            continue;
         }
      }
      unsigned before = ctx->num_results;
      add_result(ctx, location, &md, NULL);
      if (widened && ctx->num_results > before) {
         struct air_result *result = &ctx->results[before];
         struct air_type *element =
            slot->base_type == nir_type_float
               ? float_type(ctx, slot->bit_size)
               : int_type(ctx, slot->bit_size);
         struct air_value *zero = air_const_null(element);
         struct air_value *one = slot->base_type == nir_type_float
                                    ? air_const_float(element, 1.0)
                                    : air_const_int(element, 1);
         struct air_value *parts[4] = {zero, zero, zero, one};
         result->value = air_const_vector(parts, 4);
      }
   }
}

/*
 * Blocks. NIR's control flow is structured, and each of its blocks knows
 * what follows it, so every block becomes one of the module's and ends in
 * the branch that NIR's successors say.
 */

static void
emit_phi(struct air_ctx *ctx, nir_phi_instr *phi)
{
   struct air_type *element =
      def_is_float(&phi->def) && phi->def.bit_size >= 16 &&
            phi->def.bit_size <= 32
         ? float_type(ctx, phi->def.bit_size)
         : int_type(ctx, phi->def.bit_size);
   struct air_value *value = air_build_phi(
      &ctx->b, vec_type(ctx, element, phi->def.num_components));

   ctx->defs[phi->def.index] = value;
   ctx->phis[ctx->num_phis].phi = phi;
   ctx->phis[ctx->num_phis].value = value;
   ctx->num_phis++;
}

static void
fill_phis(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->num_phis; i++) {
      struct air_value *phi = ctx->phis[i].value;

      nir_foreach_phi_src(src, ctx->phis[i].phi) {
         struct air_block *from = ctx->block_end[src->pred->index];
         struct air_value *value = ctx->defs[src->src.ssa->index];
         if (!value || !from) {
            fail(ctx, "a phi whose source was not written");
            return;
         }
         /* A cast, if the source was made as the other kind of type, goes
          * to the end of the block it comes from. */
         air_position_before(&ctx->b, air_block_terminator(from));
         value = to_kind_of(ctx, value, phi);
         air_phi_add_incoming(phi, value, from);
      }
   }
}

static void emit_return(struct air_ctx *ctx);

static void
emit_block(struct air_ctx *ctx, nir_block *block)
{
   nir_function_impl *impl = nir_cf_node_get_function(&block->cf_node);
   nir_jump_instr *jump = NULL;

   air_position_at_end(&ctx->b, ctx->block_start[block->index]);

   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_alu:
         emit_alu(ctx, nir_instr_as_alu(instr));
         break;
      case nir_instr_type_load_const:
         emit_load_const(ctx, nir_instr_as_load_const(instr));
         break;
      case nir_instr_type_intrinsic:
         emit_intrinsic(ctx, nir_instr_as_intrinsic(instr));
         break;
      case nir_instr_type_tex:
         emit_tex(ctx, nir_instr_as_tex(instr));
         break;
      case nir_instr_type_phi:
         emit_phi(ctx, nir_instr_as_phi(instr));
         break;
      case nir_instr_type_jump:
         jump = nir_instr_as_jump(instr);
         break;
      case nir_instr_type_undef: {
         nir_undef_instr *undef = nir_instr_as_undef(instr);
         ctx->defs[undef->def.index] = air_const_undef(vec_type(
            ctx, int_type(ctx, undef->def.bit_size), undef->def.num_components));
         break;
      }
      case nir_instr_type_deref:
         /* What is left of a variable that nothing reads any more. */
         break;
      default:
         fail(ctx, "an instruction of type %u", instr->type);
         break;
      }
      if (ctx->error)
         return;
   }

   nir_if *following = nir_block_get_following_if(block);
   if (jump && jump->type != nir_jump_break &&
       jump->type != nir_jump_continue) {
      fail(ctx, "a jump that is neither break nor continue");
   } else if (block == ctx->return_block) {
      emit_return(ctx);
   } else if (!jump && following) {
      air_build_cond_br(&ctx->b, get_src(ctx, following->condition),
                        ctx->block_start[block->successors[0]->index],
                        ctx->block_start[block->successors[1]->index]);
   } else if (block->successors[0] && block->successors[0] != impl->end_block) {
      air_build_br(&ctx->b, ctx->block_start[block->successors[0]->index]);
   } else {
      fail(ctx, "a block that ends the function early");
   }
   ctx->block_end[block->index] = air_get_insert_block(&ctx->b);
}

static void
emit_return(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->info->num_ray_queries; i++)
      query_call(ctx, "deallocate", air_type_void(ctx->m), &ctx->queries[i], 1);
   if (!ctx->num_results) {
      air_build_ret(&ctx->b, NULL);
      return;
   }
   struct air_value *whole =
      air_const_undef(air_function_return_type(ctx->fn));
   for (unsigned i = 0; i < ctx->num_results; i++) {
      struct air_value *part = ctx->results[i].value;
      if (ctx->options->flip_y &&
          ctx->nir->info.stage == MESA_SHADER_VERTEX &&
          ctx->results[i].location == VARYING_SLOT_POS) {
         struct air_value *y = build_extract_element(ctx, part, 1);
         struct air_value *turned = air_build_fneg(&ctx->b, y);
         part = build_insert_element(ctx, part, turned, 1);
      }
      whole = air_build_insert_value(&ctx->b, whole, part, i);
   }
   air_build_ret(&ctx->b, whole);
}

static void
emit_module_metadata(struct air_ctx *ctx)
{
   const struct air_options *options = ctx->options;
   uint8_t air_major = options->air_version[0] ? options->air_version[0] : 2;
   uint8_t air_minor = options->air_version[0] ? options->air_version[1] : 9;
   uint8_t language_major =
      options->language_version[0] ? options->language_version[0] : 4;
   uint8_t language_minor =
      options->language_version[0] ? options->language_version[1] : 1;

   /* Module flags of behaviour 7, the greatest of the modules linked,
    * written as the named list they are. */
   static const struct {
      const char *name;
      unsigned value;
   } flags[] = {
      {"air.max_device_buffers", AIR_MAX_BUFFERS},
      {"air.max_constant_buffers", AIR_MAX_BUFFERS},
      {"air.max_threadgroup_buffers", AIR_MAX_BUFFERS},
      {"air.max_textures", AIR_MAX_TEXTURES},
      {"air.max_read_write_textures", AIR_MAX_READ_WRITE_TEXTURES},
      {"air.max_samplers", AIR_MAX_SAMPLERS},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(flags); i++) {
      struct air_md *flag[] = {md_i32(ctx, 7), md_string(ctx, flags[i].name),
                               md_i32(ctx, flags[i].value)};
      md_named(ctx, "llvm.module.flags", md_node(ctx, flag, 3));
   }

   /* The function, what it returns, what it takes. */
   struct air_md *results[MAX_RESULTS];
   for (unsigned i = 0; i < ctx->num_results; i++)
      results[i] = ctx->results[i].md;
   struct air_md *function[5] = {
      air_md_value(ctx->m, &ctx->fn->value),
      md_node(ctx, results, ctx->num_results),
      md_node(ctx, ctx->arg_md, ctx->num_args),
   };
   unsigned n = 3;
   if (ctx->nir->info.stage == MESA_SHADER_TASK || ctx->nir->info.stage == MESA_SHADER_MESH) {
      const uint16_t *size = ctx->nir->info.workgroup_size;
      struct air_md *limit[] = {md_string(ctx, "air.max_work_group_size"),
                                md_i32(ctx, size[0] * size[1] * size[2])};
      function[n++] = md_node(ctx, limit, ARRAY_SIZE(limit));
   }
   if (ctx->nir->info.stage == MESA_SHADER_TASK && options->max_mesh_workgroups) {
      struct air_md *limit[] = {md_string(ctx, "air.max_mesh_work_groups"),
                                md_i32(ctx, options->max_mesh_workgroups)};
      function[n++] = md_node(ctx, limit, ARRAY_SIZE(limit));
   }
   if (ctx->nir->info.stage == MESA_SHADER_FRAGMENT && ctx->nir->info.fs.early_fragment_tests)
      function[n++] = md_string(ctx, "early_fragment_tests");
   md_named(ctx,
            ctx->nir->info.stage == MESA_SHADER_VERTEX     ? "air.vertex"
            : ctx->nir->info.stage == MESA_SHADER_TASK ? "air.object"
            : ctx->nir->info.stage == MESA_SHADER_MESH ? "air.mesh"
            : ctx->nir->info.stage == MESA_SHADER_FRAGMENT ? "air.fragment"
                                                           : "air.kernel",
            md_node(ctx, function, n));

   /* As the public compiler has them when nothing is asked of it. */
   static const char *compile_options[] = {
      "air.compile.denorms_disable",
      "air.compile.fast_math_enable",
      "air.compile.framebuffer_fetch_enable",
   };
   for (unsigned i = 0; i < ARRAY_SIZE(compile_options); i++) {
      struct air_md *option = md_string(ctx, compile_options[i]);
      md_named(ctx, "air.compile_options", md_node(ctx, &option, 1));
   }

   struct air_md *version[] = {md_i32(ctx, air_major), md_i32(ctx, air_minor),
                               md_i32(ctx, 0)};
   md_named(ctx, "air.version", md_node(ctx, version, 3));

   struct air_md *language[] = {md_string(ctx, "Metal"),
                                md_i32(ctx, language_major),
                                md_i32(ctx, language_minor), md_i32(ctx, 0)};
   md_named(ctx, "air.language_version", md_node(ctx, language, 4));
}

/* Checks the module and writes it with our writer. */
static bool
write_module(struct air_module *m, void **bitcode, size_t *size, char **error)
{
   char *complaint = NULL;
   if (!air_module_type_pointers(m, &complaint)) {
      if (asprintf(error, "the pointers are not typed: %s", complaint) < 0)
         *error = NULL;
      free(complaint);
      return false;
   }
   if (!air_module_check(m, &complaint)) {
      if (asprintf(error, "the module is not whole: %s", complaint) < 0)
         *error = NULL;
      free(complaint);
      return false;
   }
   if (!air_write_bitcode(m, bitcode, size, &complaint)) {
      if (asprintf(error, "the bitcode is not written: %s", complaint) < 0)
         *error = NULL;
      free(complaint);
      return false;
   }
   return true;
}

bool
nir_to_air(nir_shader *nir, const struct air_options *options,
           const struct air_shader_info *info, void **bitcode, size_t *size,
           char **text, char **error)
{
   struct air_ctx ctx = {.nir = nir, .options = options, .info = info};
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   *bitcode = NULL;
   *size = 0;
   *error = NULL;
   if (text)
      *text = NULL;

   ctx.m = air_module_create(info->function);
   ctx.b.module = ctx.m;
   ctx.i1 = air_type_int(ctx.m, 1);
   ctx.i8 = air_type_int(ctx.m, 8);
   ctx.i16 = air_type_int(ctx.m, 16);
   ctx.i32 = air_type_int(ctx.m, 32);
   ctx.i64 = air_type_int(ctx.m, 64);
   ctx.f16 = air_type_half(ctx.m);
   ctx.f32 = air_type_float(ctx.m);

   uint8_t air_major = options->air_version[0] ? options->air_version[0] : 2;
   uint8_t air_minor = options->air_version[0] ? options->air_version[1] : 9;
   uint8_t os_major = options->os_version[0] ? options->os_version[0] : 27;
   uint8_t os_minor = options->os_version[0] ? options->os_version[1] : 2;
   char triple[64];
   snprintf(triple, sizeof(triple), "air64_v%u%u-apple-macosx%u.%u.0",
            air_major, air_minor, os_major, os_minor);
   air_module_set_triple(ctx.m, triple);
   air_module_set_data_layout(ctx.m, AIR_DATA_LAYOUT);

   nir_metadata_require(impl, nir_metadata_block_index);
   nir_index_ssa_defs(impl);

   add_stage_inputs(&ctx);
   add_system_values(&ctx);
   add_bindings(&ctx);
   add_results(&ctx);

   /* The result is a packed struct of its parts, also when it has one. */
   struct air_type *members[MAX_RESULTS];
   for (unsigned i = 0; i < ctx.num_results; i++)
      members[i] = ctx.results[i].type;
   struct air_type *returns =
      ctx.num_results
         ? air_type_struct(ctx.m, members, ctx.num_results, true)
         : air_type_void(ctx.m);
   struct air_type *type =
      air_type_function(ctx.m, returns, ctx.arg_types, ctx.num_args, false);
   ctx.fn = air_add_function(ctx.m, info->function, type);
   if (nir->info.shared_size) {
      /* As the public compiler has a threadgroup array: internal, of no
       * value at the start, in the threadgroup's address space. */
      ctx.shared = air_add_global(
         ctx.m, "air_threadgroup_memory",
         air_type_array(ctx.m, ctx.i8, align(nir->info.shared_size, 16)),
         AIR_AS_THREADGROUP);
      ctx.shared->initializer = air_const_undef(ctx.shared->value_type);
      ctx.shared->linkage = AIR_LINKAGE_INTERNAL;
      ctx.shared->unnamed_addr = true;
      ctx.shared->align = 16;
   }
   for (unsigned i = 0; i < info->num_bindings; i++) {
      if (info->bindings[i].count > 1) {
         struct air_attr byval = {
            .at = AIR_ATTR_AT_PARAM(ctx.binding_arg[i]),
            .kind = AIR_ATTR_BYVAL,
            .type = binding_array_type(&ctx, &info->bindings[i]),
         };
         air_function_add_attr(ctx.fn, &byval);
      }
   }

   ctx.defs = calloc(impl->ssa_alloc, sizeof(ctx.defs[0]));
   ctx.residency = calloc(impl->ssa_alloc, sizeof(ctx.residency[0]));
   ctx.block_start = calloc(impl->num_blocks + 1, sizeof(ctx.block_start[0]));
   ctx.block_end = calloc(impl->num_blocks + 1, sizeof(ctx.block_end[0]));
   unsigned phi_count = 0;
   nir_foreach_block(block, impl) {
      ctx.block_start[block->index] = air_append_block(ctx.fn);
      nir_foreach_phi(phi, block)
         phi_count++;
      /* Where the function ends: the block that leads to NIR's end block.
       * With the returns lowered there is one. */
      if (block->successors[0] == impl->end_block)
         ctx.return_block = block;
   }
   if (info->num_ray_queries) {
      ctx.queries = calloc(info->num_ray_queries, sizeof(*ctx.queries));
      if (!ctx.queries)
         fail(&ctx, "out of memory for ray queries");
      else {
         air_position_at_end(&ctx.b, ctx.block_start[nir_start_block(impl)->index]);
         struct air_type *type = air_type_typed_pointer(ctx.m,
            air_type_opaque_struct(ctx.m, "struct._intersection_query_t"), 0);
         /* Like Metal's own array, store the allocated handles, never
          * copies of the opaque traversal objects. Constant uses and
          * deallocation can still name the original SSA handles. */
         if (info->indirect_ray_queries)
            ctx.query_array = air_build_alloca(&ctx.b,
               air_type_array(ctx.m, type, info->num_ray_queries), 8);
         for (unsigned i = 0; i < info->num_ray_queries; i++) {
            ctx.queries[i] = query_call(&ctx, "allocate", type, NULL, 0);
            if (ctx.query_array)
               air_build_store(&ctx.b, ctx.queries[i],
                               query_element(&ctx, const_i32(&ctx, i)), 8);
         }
      }
   }
   ctx.phis = calloc(phi_count + 1, sizeof(ctx.phis[0]));

   if (!ctx.error) {
      nir_foreach_block(block, impl) {
         emit_block(&ctx, block);
         if (ctx.error)
            break;
      }
   }
   if (!ctx.error)
      fill_phis(&ctx);

   emit_module_metadata(&ctx);

   if (!ctx.error)
      write_module(ctx.m, bitcode, size, &ctx.error);

   free(ctx.queries);
   free(ctx.phis);
   free(ctx.block_start);
   free(ctx.block_end);
   free(ctx.defs);
   free(ctx.residency);
   air_module_destroy(ctx.m);

   *error = ctx.error;
   return !ctx.error;
}
