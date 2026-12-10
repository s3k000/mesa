/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom helper: textures over the guest's surfaces (PROTOCOL.md section
 * 7).
 *
 * A swapchain image (and a dumb buffer or an imported dma-buf that is a
 * surface) arrives as K_REGION_NEW kind KOSM_REGION_SURFACE with the mapper's
 * mapping id, size, pitch and format. The IOSurface mapper lives in the Rust
 * helper; it hands the surface's IOSurface over by mapping id through a
 * callback (kosm_host_surface_retain_fn). This module keeps that IOSurface for
 * the region's life and makes MTLTextures on it
 * (newTextureWithDescriptor:iosurface:plane:), so a render pass writes
 * straight into the guest's pages, no copy.
 *
 * Threads: open and close are called by the ring thread (in kernel ring
 * order), texture by the ring thread at CREATE_TEXTURE; a handle is used by
 * one thread at a time, different handles from any threads. Nothing here
 * waits for the GPU.
 *
 * Trust: the record is the kernel's (kernel ring), the texture record the
 * process's (context ring); both are copies the decoder made (read once).
 * Every field is checked against the IOSurface the mapper gave; a mismatch is
 * NULL with a reason, never a texture larger than the surface.
 */
#ifndef KOSM_HOST_SURFACE_H
#define KOSM_HOST_SURFACE_H 1

#include <stddef.h>
#include <stdint.h>

#include "../kosm_protocol.h"
#include "../../mtl_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mapping id -> the mapper's IOSurfaceRef, retained for the caller (+1, the
 * module CFRelease()s it), or NULL if the mapper has no surface under that id
 * (yet, or any more). Given by the Rust helper (bypass/surface.rs) through the
 * dylib's config; called on the ring thread only, at K_REGION_NEW. Must not
 * block for long. */
typedef void *(*kosm_host_surface_retain_fn)(void *user, uint32_t mapping_id);

/* One per SURFACE region. */
struct kosm_host_surface;

/* At K_REGION_NEW kind KOSM_REGION_SURFACE (flags may carry
 * KOSM_REGION_IMPORTED: same way). Retains the IOSurface by rec->mapping_id and
 * checks it against the record: width and height equal, pitch equal to the
 * IOSurface's bytes per row, bytes per element matching the pixel format,
 * pitch * height within
 * rec->size and within the IOSurface. NULL (the region is refused, the
 * decoder writes no base) with a reason in why (may be NULL) otherwise. */
struct kosm_host_surface *
kosm_host_surface_open(const struct kosm_k_region_new *rec,
                      kosm_host_surface_retain_fn retain, void *user,
                      char *why, size_t why_room);

/* The same for a surface of the helper's own keeping (protocol 1.9, the
 * record's mapping id has KOSM_SURFACE_OWN): no IOSurface, but `buffer`, an
 * id<MTLBuffer> over the surface's pages that the caller made for this
 * region and keeps until after kosm_host_surface_close(). The caller has
 * held the record against the surface (kh_own_region_buffer()); the record's
 * own words are checked here as above. Textures are then linear textures
 * over the buffer, at offset 0 with the surface's pitch. */
struct kosm_host_surface *
kosm_host_surface_open_over(const struct kosm_k_region_new *rec, void *buffer,
                           char *why, size_t why_room);

/* A texture to read a surface of the helper's own through, for the display:
 * 2D, one level, shader read, over `buffer` (an id<MTLBuffer> over the
 * surface's pages) with `pitch` bytes a row. Retained (+1), or NULL. */
void *kosm_host_surface_read_texture(void *buffer, uint32_t format,
                                    uint32_t width, uint32_t height,
                                    uint32_t pitch);

/* At CREATE_TEXTURE whose memory names a SURFACE region (offset must be 0).
 * Makes a texture over the surface's IOSurface, plane 0: type 2D, one level,
 * one sample, one layer. Each texture row must fit the surface's pitch and
 * the height must fit the surface. An A8/R8 texture can use one byte per
 * texel over a four-byte RGBA8/BGRA8 surface, as Windows glyph masks do.
 * rec->usage is kept as far as Metal knows it (render target is added).
 * Several textures over one surface are allowed (a view's twin). Returns a
 * retained mtl_texture (mtl_release() it; its resource id comes from
 * mtl_texture_get_gpu_resource_id()), or NULL with a reason.
 *
 * The texture holds the IOSurface too (Metal retains it), but the pages
 * under it are the guest's: the decoder must drop every texture of the
 * region (DESTROY completed) before it answers the region's K_REGION_FREE,
 * as for any region. */
mtl_texture *
kosm_host_surface_texture(struct kosm_host_surface *surface,
                         mtl_device *device,
                         const struct kosm_create_texture *rec,
                         char *why, size_t why_room);

/* At K_REGION_FREE of the region (after its textures are gone): releases
 * the IOSurface and the handle. NULL is ignored. */
void kosm_host_surface_close(struct kosm_host_surface *surface);

/* What the surface is, for logs, the scope tool and tests. */
struct kosm_host_surface_info {
   uint32_t mapping_id;
   uint32_t iosurface_id;     /* IOSurfaceGetID; 0 for one of the helper's own */
   uint32_t width, height;
   uint32_t pitch;            /* bytes a row */
   uint32_t format;           /* MTLPixelFormat */
   uint32_t textures;         /* made so far */
   uint32_t pad;
};
void kosm_host_surface_get_info(const struct kosm_host_surface *surface,
                               struct kosm_host_surface_info *out);

/* Open handles in the process now (leak check). */
uint32_t kosm_host_surface_count(void);

#ifdef __cplusplus
}
#endif

#endif /* KOSM_HOST_SURFACE_H */
