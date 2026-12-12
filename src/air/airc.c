/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * SPIR-V for Vulkan in, a Metal library with one function out, and what the
 * caller has to bind where.
 *
 * Usage: airc [options] FILE.spv
 *   -o FILE            the Metal library
 *   --reflect FILE     the bindings and the inputs, as JSON ("-" for stdout)
 *   --bitcode FILE     the bitcode alone, which llvm-dis prints as text
 *   --wrap KIND NAME   make no shader: FILE is bitcode, and -o gets the
 *                      library around it. KIND is vertex, fragment, kernel or mesh
 *   --attribute NAME INDEX TYPE USED
 *                      with --wrap: a vertex attribute for the library's
 *                      list. TYPE is Metal's MTLDataType number
 *   --stage STAGE      vert, mesh, frag or comp; else from the file's name
 *   --primitive-rate   experimental single-sample mesh/fragment pair
 *   --entry NAME       the entry point in the SPIR-V, "main" if not given
 *   --name NAME        the function's name in the library, "main0" if not
 *   --slot KIND SET BINDING SLOT
 *                      where a binding goes: KIND is buffer, texture or
 *                      sampler. The others get the lowest free slots
 *   --first-buffer N   the first buffer slot given out
 *   --scratch BYTES    a local array of more bytes, indexed by a variable,
 *                      goes to the function's own memory
 *   --flip-y           a vertex function writes its position with y turned
 *                      over, from Vulkan's clip space to Metal's
 *   --nir              print the NIR that is translated, to stderr
 *   --triangle-merge   a fragment function: KosmicKrisp's pass that keeps
 *                      Metal from merging triangles, run on the lowered NIR
 *                      as the driver runs it, for a test of the pass
 *   --blend            a fragment function blends its first colour output
 *                      itself, source alpha and one minus it, as
 *                      KosmicKrisp's nir_lower_blend has it do: the
 *                      attachment is read by load_output. For a test of
 *                      that read against Metal's own blending
 *   --scalar           every operation made one of single values, as
 *                      KosmicKrisp's msl_optimize_nir leaves them, for a
 *                      test of what that costs on the GPU
 *   --atomic64-locks   test the BDA path with the device lock table
 *                      address at byte offset 8 of buffer slot 0
 *   --images-by-handle every storage image and every texel buffer is
 *                      reached by its handle in memory, as KosmicKrisp
 *                      reaches it: the push constants are one 64-bit
 *                      address of a table, and binding B's handle is at
 *                      8 * B in it. For a test of the translator's
 *                      bindless_image_* and texel buffers on the Mac
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "air_spirv.h"
#include "nir_to_air.h"
#include "nir_to_msl.h"

#include "nir_builder.h"
#include "nir_lower_blend.h"

static int
write_file(const char *path, const void *data, size_t size)
{
   FILE *f = !strcmp(path, "-") ? stdout : fopen(path, "wb");
   if (!f) {
      fprintf(stderr, "airc: can't write %s\n", path);
      return 1;
   }
   fwrite(data, 1, size, f);
   if (f != stdout)
      fclose(f);
   return 0;
}

static void *
read_file(const char *path, size_t *size)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      return NULL;
   fseek(f, 0, SEEK_END);
   *size = ftell(f);
   fseek(f, 0, SEEK_SET);
   void *data = malloc(*size ? *size : 1);
   if (fread(data, 1, *size, f) != *size) {
      free(data);
      data = NULL;
   }
   fclose(f);
   return data;
}

static int
write_library(const char *out, const struct air_options *options,
              const struct air_shader_info *info, const void *bitcode,
              size_t bitcode_size)
{
   size_t size;
   void *library = air_metallib(options, info, bitcode, bitcode_size, &size);
   if (!library) {
      fprintf(stderr, "airc: unsupported library stage\n");
      return 1;
   }
   int status = write_file(out, library, size);
   free(library);
   return status;
}

static void
debug_callback(void *priv, enum nir_spirv_debug_level level, size_t offset,
               const char *message)
{
   if (level >= NIR_SPIRV_DEBUG_LEVEL_WARNING)
      fprintf(stderr, "airc: SPIR-V at %zu: %s\n", offset, message);
}

/*
 * --images-by-handle: what KosmicKrisp's kk_nir_lower_descriptors and
 * kk_nir_lower_textures make of a storage image, for 2D, 2D arrays and 3D:
 * the handle loaded by load_texture_handle_kk from an address, with the
 * variable's access as nir_to_msl's flags, bindless_image_* on it, a value
 * written padded to four components, and a fence after a write or an
 * atomic on an image that is also read. The address is the table's in the
 * push constants, plus 8 bytes a binding. A uniform texel buffer's fetch
 * and size are texture instructions on such a handle, with no level, as
 * kk_nir_lower_descriptors and kk_nir_lower_textures leave them.
 */
struct by_handle {
   nir_variable *table;
};

static nir_def *
handle_address(nir_builder *b, struct by_handle *state, nir_variable *var)
{
   nir_def *table = nir_load_deref(
      b, nir_build_deref_struct(b, nir_build_deref_var(b, state->table), 0));
   return nir_iadd_imm(b, table, 8 * var->data.binding);
}

static bool
texel_buffer_by_handle(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
      return false;
   int index = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (index < 0)
      return false;
   nir_variable *var =
      nir_deref_instr_get_variable(nir_src_as_deref(tex->src[index].src));
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *handle = nir_load_texture_handle_kk(
      b, 1, 64, handle_address(b, data, var), .dest_type = tex->dest_type,
      .image_dim = GLSL_SAMPLER_DIM_BUF, .image_array = false);
   nir_tex_instr_remove_src(tex, index);
   index = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (index >= 0)
      nir_tex_instr_remove_src(tex, index);
   nir_steal_tex_src(tex, nir_tex_src_lod);
   nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
   return true;
}

static bool
image_by_handle(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct by_handle *state = data;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      break;
   default:
      return false;
   }
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *address = handle_address(b, state, var);

   nir_alu_type type;
   if (nir_intrinsic_has_atomic_op(intr))
      type = nir_atomic_op_type(nir_intrinsic_atomic_op(intr)) |
             intr->src[3].ssa->bit_size;
   else if (nir_intrinsic_has_dest_type(intr))
      type = nir_intrinsic_dest_type(intr);
   else if (nir_intrinsic_has_src_type(intr))
      type = nir_intrinsic_src_type(intr);
   else
      type = nir_type_uint32;
   nir_def *handle = nir_load_texture_handle_kk(
      b, 1, 64, address, .dest_type = type,
      .image_dim = nir_intrinsic_image_dim(intr),
      .image_array = nir_intrinsic_image_array(intr),
      .access = nir_intrinsic_access(intr) | var->data.access,
      .flags = msl_convert_access_flag(var->data.access));
   nir_rewrite_image_intrinsic(intr, handle, nir_image_intrinsic_type_bindless);

   if (intr->intrinsic == nir_intrinsic_bindless_image_store)
      nir_src_rewrite(&intr->src[3], nir_pad_vec4(b, intr->src[3].ssa));
   if ((intr->intrinsic == nir_intrinsic_bindless_image_store ||
        intr->intrinsic == nir_intrinsic_bindless_image_atomic ||
        intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap) &&
       !((nir_intrinsic_access(intr) | var->data.access) & ACCESS_NON_READABLE)) {
      b->cursor = nir_after_instr(&intr->instr);
      nir_bindless_image_fence_kk(b, handle);
   }
   return true;
}

static bool
images_by_handle(nir_shader *nir)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_push_const) {
      fprintf(stderr, "airc: --images-by-handle wants a shader with no push "
                      "constants\n");
      return false;
   }
   struct glsl_struct_field field = {
      .type = glsl_uint64_t_type(),
      .name = "table",
      .offset = 0,
   };
   struct by_handle state = {
      .table = nir_variable_create(nir, nir_var_mem_push_const,
                                   glsl_struct_type(&field, 1, "Table", false),
                                   "images"),
   };
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, image_by_handle,
            nir_metadata_control_flow, &state);
   NIR_PASS(_, nir, nir_shader_tex_pass, texel_buffer_by_handle,
            nir_metadata_control_flow, &state);
   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_image | nir_var_uniform, NULL);
   return true;
}

int
main(int argc, char **argv)
{
   const char *file = NULL, *out = NULL, *reflect = NULL;
   const char *bitcode_file = NULL, *stage_name = NULL, *entry = "main";
   const char *wrap_kind = NULL;
   struct air_options options = {0};
   const char *rq = getenv("KK_KOSM_RAY_QUERY");
   options.ray_query = rq && !strcmp(rq, "1");
   struct air_slot slots[AIR_MAX_BINDINGS];
   struct air_shader_info wrapped = {0};
   bool print_nir = false, triangle_merge = false, by_handle = false;
   bool scalar = false, blend = false, rate = false;

   options.slots = slots;
   for (int i = 1; i < argc; i++) {
      const char *a = argv[i];
      bool more = i + 1 < argc;
      if (!strcmp(a, "-o") && more) {
         out = argv[++i];
      } else if (!strcmp(a, "--reflect") && more) {
         reflect = argv[++i];
      } else if (!strcmp(a, "--bitcode") && more) {
         bitcode_file = argv[++i];
      } else if (!strcmp(a, "--stage") && more) {
         stage_name = argv[++i];
      } else if (!strcmp(a, "--entry") && more) {
         entry = argv[++i];
      } else if (!strcmp(a, "--name") && more) {
         options.function = argv[++i];
      } else if (!strcmp(a, "--scratch") && more) {
         options.scratch_threshold = atoi(argv[++i]);
      } else if (!strcmp(a, "--first-buffer") && more) {
         options.first_buffer_slot = atoi(argv[++i]);
      } else if (!strcmp(a, "--wrap") && i + 2 < argc) {
         wrap_kind = argv[++i];
         options.function = argv[++i];
      } else if (!strcmp(a, "--attribute") && i + 4 < argc &&
                 wrapped.num_inputs < AIR_MAX_IO) {
         struct air_io *io = &wrapped.inputs[wrapped.num_inputs++];
         snprintf(io->name, sizeof(io->name), "%s", argv[++i]);
         io->index = atoi(argv[++i]);
         io->data_type = atoi(argv[++i]);
         io->unused = !atoi(argv[++i]);
      } else if (!strcmp(a, "--slot") && i + 4 < argc &&
                 options.num_slots < AIR_MAX_BINDINGS) {
         struct air_slot *slot = &slots[options.num_slots++];
         const char *kind = argv[++i];
         slot->kind = !strcmp(kind, "texture")   ? AIR_BINDING_TEXTURE
                      : !strcmp(kind, "sampler") ? AIR_BINDING_SAMPLER
                                                 : AIR_BINDING_BUFFER;
         slot->set = atoi(argv[++i]);
         slot->binding = atoi(argv[++i]);
         slot->slot = atoi(argv[++i]);
      } else if (!strcmp(a, "--triangle-merge")) {
         triangle_merge = true;
      } else if (!strcmp(a, "--primitive-rate")) {
         rate = true;
         triangle_merge = true;
      } else if (!strcmp(a, "--atomic64-locks")) {
         options.atomic64_locks_offset = 8;
      } else if (!strcmp(a, "--images-by-handle")) {
         by_handle = true;
      } else if (!strcmp(a, "--scalar")) {
         scalar = true;
      } else if (!strcmp(a, "--blend")) {
         blend = true;
      } else if (!strcmp(a, "--flip-y")) {
         options.flip_y = true;
      } else if (!strcmp(a, "--nir")) {
         print_nir = true;
      } else if (a[0] == '-' && a[1]) {
         fprintf(stderr, "airc: unknown option %s\n", a);
         return 1;
      } else {
         file = a;
      }
   }
   if (!file) {
      fprintf(stderr, "Usage: airc [-o OUT.metallib] [--reflect FILE] "
                      "[--bitcode FILE] [--stage vert|frag] FILE.spv\n");
      return 1;
   }

   if (wrap_kind) {
      struct air_shader_info info = wrapped;
      if (!strcmp(wrap_kind, "vertex"))
         info.stage = MESA_SHADER_VERTEX;
      else if (!strcmp(wrap_kind, "fragment"))
         info.stage = MESA_SHADER_FRAGMENT;
      else if (!strcmp(wrap_kind, "kernel") || !strcmp(wrap_kind, "compute"))
         info.stage = MESA_SHADER_COMPUTE;
      else if (!strcmp(wrap_kind, "mesh"))
         info.stage = MESA_SHADER_MESH;
      else {
         fprintf(stderr, "airc: unknown --wrap kind %s\n", wrap_kind);
         return 2;
      }
      size_t size;
      void *bitcode = read_file(file, &size);
      if (!bitcode || !out) {
         fprintf(stderr, "airc: --wrap needs bitcode to read and -o\n");
         free(bitcode);
         return 2;
      }
      snprintf(info.function, sizeof(info.function), "%s", options.function);
      int status = write_library(out, &options, &info, bitcode, size);
      free(bitcode);
      return status;
   }

   size_t word_count;
   uint32_t *words = air_read_spirv(file, &word_count);
   if (!words)
      return 2;
   mesa_shader_stage stage =
      air_stage_from_name(stage_name ? stage_name : file);
   if (stage == MESA_SHADER_NONE) {
      fprintf(stderr, "airc: no stage in the name %s; say --stage\n", file);
      return 2;
   }

   const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      .debug = {.func = debug_callback},
      .ubo_addr_format = AIR_UBO_ADDR_FORMAT,
      .ssbo_addr_format = AIR_SSBO_ADDR_FORMAT,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .shared_addr_format = nir_address_format_32bit_offset,
   };
   glsl_type_singleton_init_or_ref();
   nir_shader *nir = air_spirv_to_nir(words, word_count, stage, entry,
                                      &spirv_options, &air_nir_options);
   if (!nir) {
      fprintf(stderr, "airc: %s: no NIR from the SPIR-V\n", file);
      return 3;
   }

   struct air_shader_info info;
   char *error = NULL;
   void *bitcode = NULL;
   size_t bitcode_size = 0;
   int status = 0;

   if (by_handle && !images_by_handle(nir))
      return 4;
   bool ok = air_lower_nir(nir, &options, &info, &error);
   if (ok && rate && (blend || !air_nir_lower_primitive_rate(nir, false, false, NULL))) {
      fprintf(stderr, "airc: unsupported primitive shading rate experiment\n");
      return 4;
   }
   /* Reproduce KosmicKrisp's argument table for descriptor-free tests.
    * Slot zero is the root. A standalone push block occupies slot one. */
   if (ok && info.uses_atomic64_locks &&
       (!info.num_bindings ||
        (info.num_bindings == 1 && info.bindings[0].push_constants))) {
      if (info.num_bindings)
         info.bindings[0].slot = 1;
      info.bindings[info.num_bindings++] = (struct air_binding){
         .kind = AIR_BINDING_BUFFER, .set = UINT32_MAX, .slot = 0,
         .count = 1, .size = 16, .type_name = "Buffer", .name = "root",
      };
   }
   if (ok && blend && nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_lower_blend_options opts = {0};
      for (unsigned i = 0; i < 8; i++)
         opts.rt[i].format = PIPE_FORMAT_NONE;
      opts.rt[0] = (nir_lower_blend_rt){
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .rgb = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
                 PIPE_BLENDFACTOR_INV_SRC_ALPHA},
         .alpha = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
                   PIPE_BLENDFACTOR_INV_SRC_ALPHA},
         .colormask = 0xf,
      };
      NIR_PASS(_, nir, nir_lower_blend, &opts);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (ok && scalar) {
      NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (ok && triangle_merge && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, msl_disable_triangle_merge);
   if (print_nir)
      nir_print_shader(nir, stderr);
   if (ok)
      ok = nir_to_air(nir, &options, &info, &bitcode, &bitcode_size,
                      NULL, &error);
   if (!ok) {
      fprintf(stderr, "airc: %s: not there yet: %s\n", file,
              error ? error : "?");
      return 4;
   }

   if (bitcode_file)
      status |= write_file(bitcode_file, bitcode, bitcode_size);
   if (out)
      status |= write_library(out, &options, &info, bitcode, bitcode_size);
   if (reflect) {
      char *json = air_shader_info_json(&info);
      status |= write_file(reflect, json, strlen(json));
      free(json);
   }

   free(bitcode);
   free(error);
   ralloc_free(nir);
   glsl_type_singleton_decref();
   return status;
}
