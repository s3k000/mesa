/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "air_spirv.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

uint32_t *
air_read_spirv(const char *filename, size_t *word_count)
{
   FILE *input = fopen(filename, "rb");
   if (!input) {
      fprintf(stderr, "Could not open file %s: %s\n", filename,
              strerror(errno));
      return NULL;
   }
   fseek(input, 0, SEEK_END);
   long size = ftell(input);
   fseek(input, 0, SEEK_SET);
   uint32_t *words = malloc(size > 0 ? size : 1);
   *word_count = fread(words, 4, size / 4, input);
   fclose(input);
   if (*word_count < 5 || words[0] != 0x07230203) {
      fprintf(stderr, "%s is not a SPIR-V file?\n", filename);
      free(words);
      return NULL;
   }
   return words;
}

mesa_shader_stage
air_stage_from_name(const char *name)
{
   static const struct {
      const char *word;
      mesa_shader_stage stage;
   } stages[] = {
      {"frag", MESA_SHADER_FRAGMENT},
      {"vert", MESA_SHADER_VERTEX},
      {"comp", MESA_SHADER_COMPUTE},
      {"mesh", MESA_SHADER_MESH},
   };
   /* The word that comes last: a set's file is named NAME.STAGE.spv, and
    * NAME may hold another stage's word, as "fragmentshaderbarycentrics". */
   const char *last = NULL;
   mesa_shader_stage stage = MESA_SHADER_NONE;
   for (int i = 0; i < ARRAY_SIZE(stages); i++) {
      for (const char *at = strstr(name, stages[i].word); at;
           at = strstr(at + 1, stages[i].word)) {
         if (!last || at > last) {
            last = at;
            stage = stages[i].stage;
         }
      }
   }
   return stage;
}

/* What vk_spirv_to_nir does after the translation, without a device. */
nir_shader *
air_spirv_to_nir(const uint32_t *words, size_t word_count,
                 mesa_shader_stage stage, const char *entry,
                 const struct spirv_to_nir_options *spirv_options,
                 const nir_shader_compiler_options *nir_options)
{
   nir_shader *nir = spirv_to_nir(words, word_count, NULL, stage, entry,
                                  spirv_options, nir_options);
   if (!nir)
      return NULL;

   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);

   nir_remove_non_entrypoints(nir);

   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);

   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);

   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value,
            NULL);

   nir_gather_clip_cull_distance_sizes_from_vars(nir);
   NIR_PASS(_, nir, nir_merge_clip_cull_distance_vars);

   NIR_PASS(_, nir, nir_propagate_invariant, false);

   return nir;
}
