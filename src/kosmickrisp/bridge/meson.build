# Copyright 2025 LunarG, Inc.
# Copyright 2025 Google LLC
# SPDX-License-Identifier: MIT

mtl_bridge_files = files(
  'vk_to_mtl_map.h',
  'vk_to_mtl_map.c',
  'mtl_format.h',
)

kk_bridge = get_option('kosmickrisp-bridge')
if kk_bridge == 'auto'
  kk_bridge = host_machine.system() == 'darwin' ? 'metal' : 'stubs'
endif

if kk_bridge == 'metal'
  mtl_bridge_files += files(
    'mtl_argument_table.m',
    'mtl_bridge.m',
    'mtl_buffer.m',
    'mtl_command_buffer.m',
    'mtl_command_queue.m',
    'mtl_compiler.m',
    'mtl_device.m',
    'mtl_encoder.m',
    'mtl_heap.m',
    'mtl_render_state.m',
    'mtl_residency_set.m',
    'mtl_sampler.m',
    'mtl_sync.m',
    'mtl_texture.m',
    'ns_process_info.m',
  )
elif kk_bridge == 'pvg'
  # The wire of Apple's paravirtualized graphics device, through the guest's
  # kernel driver pvg. pvg/wire/ holds tools/pvg-wire and the driver's
  # interface, uapi/pvg_drm.h, as copies.
  mtl_bridge_files += files(
    'pvg/mtl_command_queue.c',
    'pvg/mtl_compiler.c',
    'pvg/mtl_device.c',
    'pvg/mtl_encoder.c',
    'pvg/mtl_heap.c',
    'pvg/mtl_render_state.c',
    'pvg/mtl_sampler.c',
    'pvg/pvg_finalize.c',
    'pvg/pvg_stats.c',
    'pvg/pvg_waits.c',
    'pvg/wire/pvg_wire.c',
    host_machine.system() == 'windows' ? 'pvg/pvg_platform_win.c' : 'pvg/pvg_platform_linux.c',
  )
elif kk_bridge == 'kosm'
  # Kosmodrom: the seam carried to the Mac helper's Metal through memory the
  # guest shares with it (remote/PROTOCOL.md), beside PVG for the display.
  mtl_bridge_files += files(
    'remote/kosm_command.c',
    'remote/kosm_compiler.c',
    'remote/kosm_device.c',
    'remote/kosm_pvg_hooks.c',
    'remote/kosm_resource.c',
    'remote/kosm_tiles.c',
  )
  if host_machine.system() == 'windows'
    mtl_bridge_files += files('remote/kosm_guest_kernel_win.c', 'remote/kosm_wsi_win.c')
  elif host_machine.system() == 'darwin'
    # tests only: both halves in one process
    mtl_bridge_files += files('remote/host/tests/kosm_in_process.c')
  else
    mtl_bridge_files += files('remote/kosm_guest_kernel.c', 'remote/kosm_wsi.c')
  endif
else
  mtl_bridge_files += files(
    'stubs/mtl_argument_table.c',
    'stubs/mtl_bridge.c',
    'stubs/mtl_buffer.c',
    'stubs/mtl_command_buffer.c',
    'stubs/mtl_command_queue.c',
    'stubs/mtl_compiler.c',
    'stubs/mtl_device.c',
    'stubs/mtl_encoder.c',
    'stubs/mtl_heap.c',
    'stubs/mtl_render_state.c',
    'stubs/mtl_residency_set.c',
    'stubs/mtl_sampler.c',
    'stubs/mtl_sync.c',
    'stubs/mtl_texture.c',
    'stubs/ns_process_info.c',
  )
endif

mtl_bridge_dependencies = [
  idep_vulkan_lite_runtime_headers,
  idep_vulkan_util
]

if kk_bridge == 'pvg' or kk_bridge == 'kosm'
  mtl_bridge_dependencies += [idep_mesautil]
  if host_machine.system() != 'windows'
    mtl_bridge_dependencies += [dep_libdrm]
  endif
endif

if kk_bridge == 'metal'
  mtl_bridge_dependencies += dependency(
    'appleframeworks',
    modules : ['Foundation']
  )
endif

libmtl_bridge = static_library(
  'mtl_bridge',
  [mtl_bridge_files],
  include_directories : [include_directories('../vulkan/', 'pvg'), inc_include, inc_src],
  dependencies : mtl_bridge_dependencies,
  gnu_symbol_visibility: 'hidden',
  build_by_default: false,
  objc_args: ['-Wno-unguarded-availability-new'],
)

idep_mtl_bridge = declare_dependency(
  link_with : libmtl_bridge,
)
