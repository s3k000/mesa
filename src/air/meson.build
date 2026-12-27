# Copyright 2026 Guesthouse contributors
# SPDX-License-Identifier: MIT

# A compiler from NIR to the form a Metal library holds: LLVM bitcode in
# Apple's dialect, "AIR", in a container of our own writing. No tool and no
# library of Apple's is used. See README.md.

# The form of a module of our own, air_ir.h, and what writes it as bitcode.
# Neither needs LLVM.
libair_ir = static_library(
  'air_ir',
  files('air_ir.c', 'air_bitcode.c', 'air_typed.c'),
  include_directories : [inc_include, inc_src],
  dependencies : [idep_mesautil],
  gnu_symbol_visibility : 'hidden',
)

idep_air_ir = declare_dependency(
  link_with : libair_ir,
  include_directories : include_directories('.'),
  dependencies : [idep_mesautil],
)

# A module with every part of the form, checked and written.
air_ir_test = executable(
  'air_ir_test',
  files('air_ir_test.c'),
  include_directories : [inc_include, inc_src],
  dependencies : [idep_air_ir],
)
test('air_ir', air_ir_test, suite : ['air'])

# A texture read by its handle in memory, written in four ways, for
# tools/pvg-shader/texhandle.m.
executable(
  'air_handle_test',
  files('air_handle_test.c'),
  include_directories : [inc_include, inc_src],
  dependencies : [idep_air_ir],
)

air_files = files(
  'air_metallib.c',
  'air_nir.c',
  'air_spirv.c',
  'nir_to_air.c',
)
air_deps = [idep_nir, idep_vtn, idep_mesautil, idep_air_ir]

libair = static_library(
  'air',
  air_files,
  include_directories : [inc_include, inc_src],
  c_args : [no_override_init_args],
  dependencies : air_deps,
  gnu_symbol_visibility : 'hidden',
)

idep_air = declare_dependency(
  link_with : libair,
  include_directories : include_directories('.'),
  dependencies : air_deps,
)

# airc also runs one of KosmicKrisp's passes, for a test: its file is built
# here as it is.
airc = executable(
  'airc',
  files('airc.c', '../kosmickrisp/compiler/msl_nir_lower_common.c'),
  include_directories : [inc_include, inc_src,
                         include_directories('../kosmickrisp/compiler')],
  dependencies : [idep_air],
  install : true,
)

# The oracle is for development on a Mac: it prints Metal source for a SPIR-V
# shader through KosmicKrisp's nir_to_msl, whose files are built here as they
# are, so that the Vulkan driver is not needed.
if host_machine.system() == 'darwin'
  air_msl_dir = '../kosmickrisp/compiler'

  air_msl_nir_algebraic_c = custom_target(
    input : air_msl_dir / 'msl_nir_algebraic.py',
    output : 'msl_nir_algebraic.c',
    command : [
      prog_python, '@INPUT@', '-p', dir_compiler_nir,
    ],
    capture : true,
    depend_files : nir_algebraic_depends,
  )

  air_oracle = executable(
    'air_oracle',
    files(
      'air_oracle.c',
      'air_spirv.c',
      air_msl_dir / 'nir_to_msl.c',
      air_msl_dir / 'msl_type_inference.c',
      air_msl_dir / 'msl_iomap.c',
      air_msl_dir / 'msl_nir_gather_common.c',
      air_msl_dir / 'msl_nir_lower_common.c',
      air_msl_dir / 'msl_nir_lower_subgroups.c',
    ) + [air_msl_nir_algebraic_c],
    include_directories : [inc_include, inc_src, include_directories('../kosmickrisp', '../kosmickrisp/compiler')],
    c_args : [no_override_init_args],
    dependencies : [idep_nir, idep_vtn, idep_mesautil],
    gnu_symbol_visibility : 'hidden',
  )
endif

air_query_test = executable(
  'air_query_test',
  files('tests/query_test.c'),
  include_directories : [inc_include, inc_src],
  dependencies : [idep_air],
)
test('air_query', air_query_test, suite : ['air'])

air_rt_pipeline_test = executable(
  'air_rt_pipeline_test',
  files('tests/rt_pipeline_test.c'),
  include_directories : [inc_include, inc_src],
  dependencies : [idep_air],
)
test('air_rt_pipeline', air_rt_pipeline_test, suite : ['air'])

if host_machine.system() == 'darwin'
  air_rt_pipeline_metal = executable(
    'air_rt_pipeline_metal',
    files('tests/rt_pipeline_metal.m'),
    objc_args : ['-fobjc-arc'],
    dependencies : dependency('appleframeworks', modules : ['Foundation', 'Metal']),
  )
  test(
    'air_rt_pipeline_metal',
    prog_python,
    args : [files('tests/rt_pipeline.py'), air_rt_pipeline_test, air_rt_pipeline_metal],
    suite : ['air'],
  )
endif

# The NIR test above works without glslang or an Apple SDK.
if prog_glslang.found() and _glslang_version.version_compare('>= 14.0')
  query_args = [
    files('tests/query.py'), prog_glslang.full_path(), airc, air_query_test,
  ]
  if host_machine.system() == 'darwin'
    query_args += executable(
      'air_query_metal',
      files('tests/query_metal.m'),
      objc_args : ['-fobjc-arc'],
      dependencies : dependency('appleframeworks', modules : ['Foundation', 'Metal']),
    )
  endif
  test('air_query_stages', prog_python, args : query_args, suite : ['air'])

  if with_tools.contains('air')
    test(
      'air_exchange_msl', prog_python,
      args : [files('tests/exchange.py'), prog_glslang.full_path(), air_oracle, meson.get_compiler('c').cmd_array()[0]],
      suite : ['air'],
    )
  endif

  mesh_args = [
    files('tests/mesh.py'), prog_glslang.full_path(), airc,
  ]
  if host_machine.system() == 'darwin'
    mesh_args += executable(
      'air_mesh_metal',
      files('tests/mesh_metal.m'),
      objc_args : ['-fobjc-arc'],
      dependencies : dependency('appleframeworks', modules : ['Foundation', 'Metal']),
    )
  endif
  test('air_mesh_stages', prog_python, args : mesh_args, suite : ['air'])
endif
