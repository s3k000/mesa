# Copyright 2025 LunarG, Inc.
# Copyright 2025 Google LLC
# SPDX-License-Identifier: MIT

# With the bridge for Apple's paravirtualized graphics device the shaders go
# to src/air, since a guest has no Metal compiler.
# Kosmodrom (bridge/remote) is the same guest with another way to the Mac:
# AIR, the card node, dma-bufs; KK_REMOTE says what differs.
kk_bridge_opt = get_option('kosmickrisp-bridge')
kk_remote = kk_bridge_opt == 'kosm'
kk_air = kk_bridge_opt == 'pvg' or kk_remote
kk_metal = kk_bridge_opt == 'metal' or (kk_bridge_opt == 'auto' and host_machine.system() == 'darwin')
kk_c_args = ['-DKK_AIR=@0@'.format(kk_air ? 1 : 0)]
kk_c_args += ['-DKK_REMOTE=@0@'.format(kk_remote ? 1 : 0)]
kk_c_args += ['-DKK_METAL=@0@'.format(kk_metal ? 1 : 0)]
# What else only that bridge has: the display through its card node, and
# memory that goes out as a dma-buf.
kk_c_args += ['-DKK_PVG=@0@'.format(kk_air ? 1 : 0)]
# Windows consumes the Darwin stubs build of libkk.spv, including the AS
# kernels. Older Linux SPIR-V caches may lack these entry points.
kk_ray_query = kk_remote and (
  host_machine.system() in ['windows', 'darwin'] or
  (host_machine.system() == 'linux' and not with_kosmickrisp_kept_spirv)
)
kk_c_args += ['-DKK_RAY_QUERY=@0@'.format(kk_ray_query ? 1 : 0)]

# The generated trampolines dereference kk_cmd_buffer. They must use the
# same layout as libkk, including all bridge-specific fields.
kk_device_dispatch_table_dependencies = declare_dependency(
  sources : [
    kk_dispatch_trampolines[1],
    kk_dispatch_cmd[1],
  ],
)

# Unsure if needed, just making sure we don't royally mess up the dependencies
kk_device_dispatch_table_dependencies_list = [
  vulkan_lite_runtime_deps,
  kk_device_dispatch_table_dependencies,
  idep_nir,
  idep_mesautil,
  idep_vulkan_runtime,
  idep_vulkan_util,
  idep_vulkan_wsi,
  idep_vulkan_wsi_headers,
  idep_libkk_shaders_h,
]

libkk_device_dispatch_table = static_library(
  'kk_device_dispatch_table',
  kk_dispatch_trampolines,
  include_directories : [inc_include, inc_src],
  dependencies : kk_device_dispatch_table_dependencies_list,
  c_args : c_msvc_compat_args + kk_c_args,
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)


libkk_device_cmd_dispatch_table = static_library(
  'kk_device_cmd_dispatch_table',
  kk_dispatch_cmd,
  include_directories : [inc_include, inc_src],
  dependencies : kk_device_dispatch_table_dependencies_list,
  c_args : c_msvc_compat_args + kk_c_args,
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

idep_kk_device_dispatch_table = declare_dependency(
  # Instruct users of this library to link with --whole-archive.  Otherwise,
  # our weak function overloads may not resolve properly.
  link_whole : [libkk_device_dispatch_table, libkk_device_cmd_dispatch_table]
)

kk_files = files(
  'kk_bo.h',
  'kk_bo.c',
  'kk_buffer_view.h',
  'kk_buffer_view.c',
  'kk_buffer.h',
  'kk_buffer.c',
  'kk_cmd_buffer.h',
  'kk_cmd_buffer.c',
  'kk_cmd_clear.c',
  'kk_cmd_copy.c',
  'kk_cmd_dgc.c',
  'kk_cmd_dispatch.c',
  'kk_cmd_draw.c',
  'kk_cmd_meta.c',
  'kk_cmd_pool.h',
  'kk_cmd_pool.c',
  'kk_debug.h',
  'kk_debug.c',
  'kk_descriptor_set_layout.h',
  'kk_descriptor_set_layout.c',
  'kk_descriptor_set.h',
  'kk_descriptor_set.c',
  'kk_device_lib.c',
  'kk_device_memory.h',
  'kk_device_memory.c',
  'kk_device.h',
  'kk_device.c',
  'kk_event.h',
  'kk_event.c',
  'kk_format.h',
  'kk_format.c',
  'kk_host_bridge.h',
  'kk_host_bridge.c',
  'kk_image_layout.h',
  'kk_image_layout.c',
  'kk_image_view.h',
  'kk_image_view.c',
  'kk_image.h',
  'kk_image.c',
  'kk_instance.h',
  'kk_instance.c',
  'kk_nir_conservative.c',
  'kk_nir_lower_custom_border.c',
  'kk_nir_lower_denorm_flush.c',
  'kk_nir_lower_descriptors.c',
  'kk_nir_lower_image_view_min_lod.c',
  'kk_nir_lower_interlock.c',
  'kk_nir_lower_mesh_distances.c',
  'kk_nir_mesh_grid.c',
  'kk_nir_statistics.c',
  'kk_nir_pack_mesh_outputs.c',
  'kk_nir_spill_mesh_outputs.c',
  'kk_nir_lower_multiview.c',
  'kk_nir_lower_null_images.c',
  'kk_nir_lower_textures.c',
  'kk_nir_lower_vbo.h',
  'kk_nir_lower_vbo.c',
  'kk_nir_xfb.c',
  'kk_physical_device.h',
  'kk_physical_device.c',
  'kk_query_pool.h',
  'kk_gpu_time.c',
  'kk_query_pool.c',
  'kk_query_table.h',
  'kk_query_table.c',
  'kk_queue.h',
  'kk_queue.c',
  'kk_sampler.h',
  'kk_sampler.c',
  'kk_shader.h',
  'kk_shader.c',
  'kk_sync.h',
  'kk_sync.c',
  'kk_wsi.h',
  'kk_wsi.c',
  'kk_xfb.h',
)

if kk_ray_query
  kk_files += files('kk_acceleration.c')
endif
if kk_ray_query and kk_air
  kk_files += files('kk_rt_pipeline.h', 'kk_rt_pipeline.c', 'kk_nir_lower_rt.c',
                    'kk_nir_bound_loops.c',
                    'kk_rt_table.h', 'kk_rt_table.c',
                    'kk_rt_split.h', 'kk_rt_split_priv.h', 'kk_rt_split.c',
                    'kk_rt_rule.c')
endif
if kk_air
  kk_files += files('kk_air.c', 'kk_air.h')
endif
if kk_remote
  kk_files += files('kk_tiled.c', 'kk_tiled.h')
endif
if kk_metal
  kk_files += files('kk_mtl_archive.h', 'kk_mtl_archive.m')
endif

kk_drirc = custom_target(
  'kk_drirc',
  input  : [files('kk_drirc_gen.py'), drirc_gen, '00-kk-defaults.conf'],
  output : ['kk_drirc.c', 'kk_drirc.h'],
  command : [
    prog_python, '@INPUT0@',
    '--import-path', join_paths(dir_source_root, 'src/util'),
    '--drirc-src', '@OUTPUT0@',
    '--drirc-hdr', '@OUTPUT1@',
    '--validate', '@INPUT2@',
  ] + (kk_remote ? ['--kosm'] : []),
)

kk_entrypoints = custom_target(
  'kk_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['kk_entrypoints.h', 'kk_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'kk',
    vulkan_gen_beta_arg,
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

relative_dir = fs.relative_to(meson.global_source_root(), meson.global_build_root())

kk_deps = [
  idep_nir,
  idep_mesautil,
  idep_vulkan_runtime,
  idep_vulkan_util,
  idep_vulkan_wsi,
  idep_vulkan_wsi_headers,
  kk_device_dispatch_table_dependencies,
  idep_kk_device_dispatch_table,
  idep_msl_to_nir,
  idep_mtl_bridge,
  idep_libkk,
  idep_libkk_shaders_h,
]
if kk_air
  kk_deps += [idep_air]
  if host_machine.system() != 'windows'
    kk_deps += [dep_libdrm]
  endif
endif

if host_machine.system() == 'windows'
  kk_deps += [
    cc.find_library('gdi32'),
    cc.find_library('uuid'),
  ]
elif host_machine.system() == 'darwin'
  kk_deps += dependency(
    'appleframeworks',
    modules : ['CoreGraphics', 'Foundation', 'Metal', 'QuartzCore'],
  )
endif

libkk = static_library(
  'kk',
  [
    kk_files,
    kk_entrypoints,
    kk_drirc,
    sha1_h,
  ],
  include_directories : [
    inc_include,
    inc_src,
  ],
  dependencies : [kk_deps],
  c_args : kk_c_args,
  objc_args : kk_c_args + ['-Wno-unguarded-availability-new'],
  gnu_symbol_visibility : 'hidden',
)

# Happens with macOS ld linker:
# "-Wl,-undefined,dynamic_lookup" required, otherwise, linker will complain about undefined symbols
libvulkan_kosmickrisp = shared_library(
  'vulkan_kosmickrisp',
  link_whole: [libkk],
  vs_module_defs : vulkan_api_def,
  link_args: host_machine.system() == 'windows' ? [] : [ld_args_build_id, kk_link_args_undefined],
  gnu_symbol_visibility : 'hidden',
  name_prefix : host_machine.system() == 'windows' ? '' : [],
  install : true,
)

icd_file_name = libname_prefix + 'vulkan_kosmickrisp.' + libname_suffix

kosmickrisp_mesa_icd = custom_target(
  'kosmickrisp_mesa_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'kosmickrisp_mesa_icd.' + vulkan_manifest_suffix,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--icd-lib-path', vulkan_icd_lib_path,
    '--icd-filename', icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

kosmickrisp_icd = custom_target(
  'kosmickrisp_mesa_devenv_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'kosmickrisp_mesa_devenv_icd.@0@.json'.format(host_machine.cpu()),
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', kosmickrisp_icd.full_path())
