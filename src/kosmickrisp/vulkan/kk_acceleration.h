/* SPDX-License-Identifier: MIT */
#ifndef KK_ACCELERATION_H
#define KK_ACCELERATION_H
#include "kosmickrisp/bridge/mtl_types.h"
#include "vulkan/vulkan.h"
#include <stdbool.h>
#include <stdint.h>

struct kk_buffer;
struct kk_cmd_buffer;
struct kk_device;
struct vk_properties;

bool kk_has_ray_query(mtl_device *device);
bool kk_has_rt_v2(mtl_device *device);
bool kk_has_rt_render(mtl_device *device);
void kk_as_get_properties(mtl_device *device, struct vk_properties *properties);
bool kk_as_vertex_format_supported(mtl_device *device, VkFormat format);
void kk_as_device_finish(struct kk_device *dev);
uint64_t kk_as_resource_id(VkAccelerationStructureKHR handle);
uint64_t kk_as_query_sbt_addr(struct kk_device *dev);
uint64_t kk_as_cmd_use_sbt_dir(struct kk_cmd_buffer *cmd);
/* A buffer that builds may read got its address, or is about to go. */
void kk_as_note_input(struct kk_device *dev, struct kk_buffer *buffer);
void kk_as_forget_input(struct kk_device *dev, struct kk_buffer *buffer);
/* What commands do to structures depends on what ran before them. Fills that
 * into the commands, in the order of submission. */
bool kk_as_cmd_has_ops(const struct kk_cmd_buffer *cmd);
VkResult kk_as_submit(struct kk_cmd_buffer *cmd);
void kk_as_cmd_forget(struct kk_cmd_buffer *cmd);
void kk_as_track_buffer_copy(struct kk_cmd_buffer *cmd, uint64_t src_va,
                             uint64_t dst_va, uint64_t size);
#endif
