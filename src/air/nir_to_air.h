/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef NIR_TO_AIR_H
#define NIR_TO_AIR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nir.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * NIR to "AIR": the LLVM bitcode a Metal library holds for one function.
 *
 * A shader's resources are plain arguments of the function, each with a slot
 * of its kind: buffer N is what setVertexBuffer:offset:atIndex: N or its
 * fragment or compute twin binds, texture N and sampler N likewise. Nothing
 * here asks Metal for reflection: what the caller has to bind, and where, is
 * in struct air_shader_info.
 */

#define AIR_MAX_BINDINGS 96
#define AIR_MAX_IO       32

enum air_binding_kind {
   AIR_BINDING_BUFFER,
   AIR_BINDING_TEXTURE,
   AIR_BINDING_SAMPLER,
};

#define AIR_MAX_MEMBERS 24
#define AIR_BUFFER_SIZES_SLOT 25

/* One member of a buffer's block, for a caller that wants to fill or to
 * print one: where it lies and what it is. A struct's members are listed
 * each on its own, and of an array of structs the first few elements. */
struct air_member {
   uint32_t offset;
   /* nir_type_float, nir_type_int, nir_type_uint or nir_type_bool. */
   nir_alu_type base_type;
   uint8_t bit_size;
   /* A vector has one column, a scalar one row too. */
   uint8_t columns;
   uint8_t rows;
   /* Bytes from one column of a matrix to the next. */
   uint16_t matrix_stride;
   /* An array's elements and the bytes from one to the next; 0 if none. */
   uint32_t count;
   uint32_t stride;
};

/* One argument of the function that the caller binds. A combined image and
 * sampler of Vulkan's gives two: a texture and a sampler with the same set
 * and binding. */
struct air_binding {
   enum air_binding_kind kind;
   /* Vulkan's names for it. */
   uint32_t set;
   uint32_t binding;
   /* Metal's index among its kind, for this stage. */
   uint32_t slot;
   /* How many slots from there: more than one for an array of textures or
    * samplers. */
   uint32_t count;
   /* A buffer: how many bytes the shader may read, and whether it is a
    * storage buffer, which the shader may write. */
   uint32_t size;
   bool written;
   /* Raster order group 0: what begin_ and end_invocation_interlock read. */
   bool raster_order;
   bool acceleration_structure;
   /* A buffer that holds Vulkan's push constants. It has no set and no
    * binding: the caller binds a buffer with the constants in it. */
   bool push_constants;
   /* A buffer of the byte lengths of the storage buffers, a 32-bit word
    * for each buffer slot, at AIR_BUFFER_SIZES_SLOT: where a shader asks
    * for a buffer's length. It is SPIRV-Cross's spvBufferSizeConstants,
    * at the slot SPIRV-Cross gives it. */
   bool buffer_sizes;
   bool query_sbt;
   /* A texture: its type as Metal's source would name it. */
   char type_name[48];
   char name[48];
   /* A buffer: the first members of its block. */
   struct air_member members[AIR_MAX_MEMBERS];
   unsigned num_members;
};

/* A vertex input or a fragment output. */
struct air_io {
   /* Vulkan's location. */
   uint32_t location;
   /* A vertex input: the attribute's index in Metal's vertex descriptor.
    * A fragment output: the colour attachment's index. */
   uint32_t index;
   uint8_t components;
   /* nir_type_float, nir_type_int or nir_type_uint. */
   nir_alu_type base_type;
   /* The type as Metal's public MTLDataType numbers it: 3 to 6 for float to
    * float4, 29 to 32 for int, 33 to 36 for uint. */
   uint8_t data_type;
   /* A vertex input that the function declares and does not read. */
   bool unused;
   char name[48];
};

struct air_shader_info {
   mesa_shader_stage stage;
   char function[64];

   struct air_binding bindings[AIR_MAX_BINDINGS];
   unsigned num_bindings;
   unsigned num_ray_queries;
   bool indirect_ray_queries;
   bool uses_query_sbt;

   /* Vertex: the attributes the function reads. */
   struct air_io inputs[AIR_MAX_IO];
   unsigned num_inputs;

   /* Fragment: the colour attachments the function writes. */
   struct air_io outputs[AIR_MAX_IO];
   unsigned num_outputs;

   bool writes_depth;
   bool writes_point_size;
   bool uses_discard;
   /* Vertex: whether the function asks which vertex and which instance it
    * is drawing. */
   bool reads_vertex_id;
   bool reads_instance_id;
   /* The function reads or writes through 64-bit addresses that it is
    * handed as numbers: what they point at is the caller's to keep there. */
   bool uses_addresses;
   bool uses_atomic64_locks;

   /* Compute: threads in a group. */
   uint32_t local_size[3];
};

struct air_slot {
   enum air_binding_kind kind;
   uint32_t set;
   uint32_t binding;
   uint32_t slot;
};

#define AIR_ATOMIC64_LOCK_COUNT 1024

struct air_options {
   /* Nonzero: slot 0's root holds a device address of zero-initialized
    * uint locks here, shared across draws and dispatches on this device. */
   uint32_t atomic64_locks_offset;

   /* The function's name in the library. "main0" if NULL. */
   const char *function;

   /* Metal object-stage limit; zero uses the compiler default. */
   uint32_t max_mesh_workgroups;

   /* The dialect's version and the Metal language's, as the public compiler
    * writes them for the system the library is meant for. Zeroes mean 2.9
    * and 4.1 for macOS 27.2, the only ones seen so far. */
   uint8_t air_version[2];
   uint8_t language_version[2];
   uint8_t os_version[2];

   /* Where each binding goes. One that is not listed gets the lowest free
    * slot of its kind, in the order of set and binding. */
   const struct air_slot *slots;
   unsigned num_slots;

   /* The first buffer slot given out to an unlisted buffer. A vertex
    * function shares its buffer slots with the vertex buffers. */
   uint32_t first_buffer_slot;

   /* Vertex: write the position with y turned over. Vulkan's clip space
    * has y down and Metal's has it up; a caller that doesn't turn the
    * picture by its matrix or its viewport asks for this, and then draws
    * with the winding turned too. */
   bool flip_y;
   bool ray_query;
   /* Byte offset of the query SBT directory pointer in buffer 0. With
    * zero, standalone shaders take the directory as a separate binding. */
   uint32_t query_sbt_offset;

   /* A local array of more bytes than this that is indexed by a variable
    * goes to the function's own memory, an alloca, in place of a choice
    * among its elements. 0 leaves every such array to the choice. */
   uint32_t scratch_threshold;
};

/* The NIR options the back end wants spirv_to_nir and the passes to see. */
extern const nir_shader_compiler_options air_nir_options;

/* Address formats for spirv_to_nir's options. */
#define AIR_UBO_ADDR_FORMAT  nir_address_format_32bit_index_offset
#define AIR_SSBO_ADDR_FORMAT nir_address_format_32bit_index_offset

/* Experimental mesh/fragment lowering, before linking or in standalone airc.
 * Marker mode takes the rate from a reserved per-primitive field. */
bool air_nir_lower_primitive_rate(nir_shader *nir, bool linked, bool marker,
                                  nir_block **fragment_body);

/* Lowers a shader as air_spirv_to_nir leaves it to what nir_to_air takes,
 * and fills in what the caller has to know. Returns false, with a line in
 * *error that the caller frees, where the shader uses what is not there yet. */
bool air_lower_nir(nir_shader *nir, const struct air_options *options,
                   struct air_shader_info *info, char **error);

/* Translates. On success *bitcode is malloc'ed bitcode of *size bytes.
 * There is no text of the module: if text is not NULL, *text is set to NULL.
 * The argument is kept for the callers that pass it; llvm-dis of the bitcode
 * prints the module on a machine that has LLVM. */
bool nir_to_air(nir_shader *nir, const struct air_options *options,
                const struct air_shader_info *info, void **bitcode,
                size_t *size, char **text, char **error);

/* A Metal library file with this one function in it. Returns malloc'ed
 * bytes, or NULL with *size zero for an unsupported stage. */
void *air_metallib(const struct air_options *options,
                   const struct air_shader_info *info, const void *bitcode,
                   size_t bitcode_size, size_t *size);

/* Says what the caller has to bind, as JSON. Returns a malloc'ed string. */
char *air_shader_info_json(const struct air_shader_info *info);

#ifdef __cplusplus
}
#endif

#endif
