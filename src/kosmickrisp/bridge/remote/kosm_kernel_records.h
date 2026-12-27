/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom kernel ring records. Split out of kosm_protocol.h, which includes this
 * file, so that every wire header stays under 1,000 lines. Its rules hold here.
 */

#ifndef KOSM_KERNEL_RECORDS_H
#define KOSM_KERNEL_RECORDS_H 1

#include "kosm_protocol.h"

/* ------------------------------------------------------------------------
 * Kernel ring records (guest kernel -> helper), final
 * ------------------------------------------------------------------------ */

/* KOSM_OP_K_CTX_OPEN, arg = ctx index. Carries the block's layout (1.1):
 * the helper uses these numbers, never the process-writable header, and
 * checks each area lies inside size and none overlaps another. */
struct kosm_k_ctx_open {
   uint32_t hdr;
   uint32_t version;          /* the agreed KOSM_VERSION */
   struct kosm_u64 gpa;        /* where the block is, by kind (below) */
   uint32_t size;             /* bytes */
   uint32_t pid;              /* for the helper's log only */
   uint32_t open_serial;      /* echoed in kosm_kernel_ctx.closed */
   uint32_t queues;
   uint32_t ring_offset, ring_size;
   uint32_t compl_offset, compl_count;
   uint32_t values_offset, values_count;
   uint32_t events_offset, events_count;
   uint32_t regions_offset, regions_count;
   uint32_t kind;             /* KOSM_REGION_GUEST: gpa is a guest physical
                                 address; KOSM_REGION_WINDOW: gpa is an offset
                                 in the BAR window (1.2); KOSM_REGION_PAGES:
                                 gpa is that of a table of pieces (1.5) */
   uint32_t pad;              /* PAGES: the number of pieces in the table */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_ctx_open) == 80, "k ctx open");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_ctx_open, kind) == 72, "kco");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_ctx_open, ring_offset) == 32, "kco");

/* KOSM_OP_K_CTX_CLOSE, arg = ctx index. The helper stops reading the ring,
 * lets the context's commits finish, releases its objects and regions, then
 * writes kosm_kernel_ctx.closed = open_serial; only then the kernel frees the
 * block (1.1). */
struct kosm_k_ctx_close {
   uint32_t hdr;
   uint32_t open_serial;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_ctx_close) == 8, "k ctx close");

/* kosm_k_region_new.kind */
#define KOSM_REGION_GUEST  1u /* contiguous guest RAM at gpa */
#define KOSM_REGION_WINDOW 2u /* helper memory shown as BAR (pattern 2) */
#define KOSM_REGION_SURFACE 3u /* a mapper surface (display), by mapping id */
#define KOSM_REGION_PAGES  4u /* guest RAM in pieces, listed in a table (1.5) */

/* A KOSM_REGION_PAGES region's bytes, in order, are pieces of contiguous
 * guest RAM: the kernel need not find the whole region in one stretch. The
 * table is kosm_k_region_new.mapping_id entries at the guest physical
 * address `where`, in contiguous guest RAM that only the kernel writes and
 * keeps until the region is freed. The pieces' pages sum to the region's
 * size. The helper shows them to Metal as one range (1.5). */
struct kosm_region_piece {
   struct kosm_u64 gpa;       /* guest physical, KOSM_HOST_PAGE aligned */
   uint32_t pages;            /* of KOSM_HOST_PAGE, 1 or more */
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_region_piece) == 16, "region piece");
#define KOSM_REGION_PIECES_MOST 65536u

/* kosm_k_region_new.flags */
#define KOSM_REGION_WRITE_COMBINED (1u << 0)
#define KOSM_REGION_STREAMS       (1u << 1) /* holds command stream chunks */
#define KOSM_REGION_IMPORTED      (1u << 2) /* from a dma-buf */

/* KOSM_OP_K_REGION_NEW, arg = ctx index */
struct kosm_k_region_new {
   uint32_t hdr;
   uint32_t region;           /* id in the context */
   uint32_t serial;           /* echoed in kosm_region_slot */
   uint32_t kind;             /* KOSM_REGION_GUEST .. PAGES */
   uint32_t flags;
   uint32_t size;             /* bytes, multiple of KOSM_HOST_PAGE */
   struct kosm_u64 where;      /* GUEST: gpa. WINDOW: offset in the BAR.
                                 PAGES: gpa of the table of pieces. */
   uint32_t mapping_id;       /* SURFACE: the mapper's mapping id, or with
                                 KOSM_SURFACE_OWN a surface of the
                                 helper's own keeping (1.9).
                                 PAGES: the number of pieces in the table */
   uint32_t width;            /* SURFACE: pixels */
   uint32_t height;
   uint32_t pitch;            /* SURFACE: bytes a row */
   uint32_t format;           /* SURFACE: MTLPixelFormat */
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_region_new) == 56, "k region new");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_region_new, where) == 24, "krn");

/* KOSM_OP_K_REGION_FREE, arg = ctx index. free_seq counts frees per context
 * from 1; the kernel keeps the pages until kosm_kernel_ctx.free_done reaches
 * it (1.1). */
struct kosm_k_region_free {
   uint32_t hdr;
   uint32_t region;
   uint32_t serial;
   uint32_t free_seq;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_region_free) == 16, "k region free");

/* KOSM_OP_K_SHOW, arg = 0 (1.7): the display shows this mapper surface from
 * now on, all of it. Sent only to a helper with KOSM_FEATURE_DISPLAY. seq
 * counts the guest's shows from 1 and only grows. The helper answers every
 * record: kosm_kernel_block.shown_seq reaches seq once the picture is on its
 * way to the screen or the record was not shown (show_refused is then one
 * more), and vector 2 is raised. Of records that pile up the helper may show
 * the newest only. The surface's pages must hold the picture until the next
 * record's answer. */
struct kosm_k_show {
   uint32_t hdr;
   uint32_t mapping_id;       /* the mapper's mapping id */
   uint32_t width;            /* pixels, as the surface was mapped */
   uint32_t height;
   uint32_t pitch;            /* bytes a row */
   uint32_t format;           /* BGRA8Unorm (80), or owned RGBA16Float (115)
                                 with KOSM_FEATURE_SURFACE_FP16 */
   struct kosm_u64 seq;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_show) == 32, "k show");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_show, seq) == 24, "ks");

/* KOSM_OP_K_SHOW with KOSM_SHOW_WAIT_COMMIT (arg bit 1): sent only to a
 * helper with KOSM_FEATURE_SHOW_WAIT. Extends kosm_k_show with a producer
 * queue commit that the display export waits for on the GPU before reading
 * the surface. If wait_commit_no is 0, or the context is gone, reopened
 * (open_serial mismatch), refused, or already completed through
 * wait_commit_no, the helper shows the surface without a GPU wait. */
struct kosm_k_show_wait {
   struct kosm_k_show show;
   uint32_t wait_ctx;         /* 0..KOSM_MAX_CONTEXTS-1 */
   uint32_t wait_queue;       /* 0..KOSM_MAX_QUEUES-1 */
   struct kosm_u64 wait_commit_no; /* 0: no wait; else commit_no on queue */
   uint32_t wait_open_serial; /* K_CTX_OPEN.open_serial of wait_ctx */
   uint32_t pad;              /* must be 0 */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_show_wait) == 56, "k show wait");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_show_wait, wait_ctx) == 32, "ksw");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_show_wait, wait_queue) == 36, "ksw");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_show_wait, wait_commit_no) == 40, "ksw");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_show_wait, wait_open_serial) == 48, "ksw");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_show_wait, pad) == 52, "ksw");

/* KOSM_OP_K_DISPLAY, arg = 0 (1.8): whose the display is from now on. Sent
 * only to a helper with KOSM_FEATURE_DISPLAY_ALL. With take 1 the guest
 * shows every frame with K_SHOW, whatever its surface and size (the helper's
 * frames follow the record's size), tells the cursor with K_CURSOR and reads
 * the mode list from the kernel block: the helper hands the device's display
 * no mode list any more and writes its newest list into the block at once.
 * With take 0 all of that is the device's again. A guest that set up anew
 * has taken nothing. No answer. */
struct kosm_k_display {
   uint32_t hdr;
   uint32_t take;             /* 1 or 0 */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_display) == 8, "k display");

/* kosm_k_cursor.flags */
#define KOSM_CURSOR_SHOWN (1u << 0) /* the cursor shows */
#define KOSM_CURSOR_GLYPH (1u << 1) /* a new picture: width .. glyph count */
#define KOSM_CURSOR_MOST_SIDE 256u

/* KOSM_OP_K_CURSOR, arg = 0 (1.8): the display's cursor, after K_DISPLAY
 * with take 1. x and y are where its hot spot is on the picture. With
 * KOSM_CURSOR_GLYPH the cursor has a new picture: width by height pixels
 * (each 1..KOSM_CURSOR_MOST_SIDE) of four bytes, blue first and alpha last,
 * rows one behind the other with no gap, at guest physical address glyph
 * (16 KiB aligned) in contiguous memory of the kernel's that the helper reads
 * while it takes the record; hot_x and hot_y are the hot spot in it. Without the flag those
 * words are 0 and the picture stays. No answer. */
struct kosm_k_cursor {
   uint32_t hdr;
   uint32_t flags;            /* KOSM_CURSOR_* */
   int32_t x;
   int32_t y;
   uint32_t width;
   uint32_t height;
   uint32_t hot_x;
   uint32_t hot_y;
   struct kosm_u64 glyph;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_cursor) == 40, "k cursor");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_cursor, glyph) == 32, "kc");

/* KOSM_OP_K_UNSHOW, arg = 0 (1.8): the guest gives up a surface it showed
 * with K_SHOW and is about to unmap it. The helper lets go of what it keeps
 * of that surface for the display (the mapper unmaps none the helper still
 * has a use of). Sent only to a helper with KOSM_FEATURE_DISPLAY_ALL. No
 * answer: the guest asks the mapper again in its own time. */
struct kosm_k_unshow {
   uint32_t hdr;
   uint32_t mapping_id;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_unshow) == 8, "k unshow");

/* A surface of the helper's own keeping (1.9): its id, 1..KOSM_SURFACES_MOST
 * - 1, chosen by the guest kernel, with KOSM_SURFACE_OWN set stands where a
 * mapper's mapping id may: kosm_k_region_new.mapping_id of a SURFACE region,
 * kosm_k_show.mapping_id, kosm_k_unshow.mapping_id. A mapper's ids never have
 * the bit. */
#define KOSM_SURFACE_OWN   0x80000000u
#define KOSM_SURFACES_MOST 16384u

/* Reserved own-surface ID range for zero-copy host video decode IOSurfaces.
 * Lies inside 1..KOSM_SURFACES_MOST-1 without overlapping guest kernel IDs. */
#define KOSM_VDEC_SURFACE_BASE  16000u
#define KOSM_VDEC_SURFACE_SLOTS 32u
#define KOSM_VDEC_PLANE_Y       0u /* NV12 R8Unorm or P010 R16Unorm */
#define KOSM_VDEC_PLANE_UV      1u /* NV12 RG8Unorm or P010 RG16Unorm */
#define KOSM_VDEC_PLANE_BGRA    2u /* GPU-converted BGRA8Unorm */

/* KOSM_OP_K_SURFACE_NEW, arg = 0 (1.9): a surface the helper keeps itself,
 * with no device's mapper: width by height pixels of the given format, pitch bytes
 * a row, in size bytes of guest RAM in pieces. The table is as a
 * KOSM_REGION_PAGES region's: `pieces` entries of kosm_region_piece at guest
 * physical address `table`, contiguous memory only the kernel writes and
 * keeps until the surface's free is answered; the pieces' pages sum to size.
 * The helper shows them to Metal as one range and lays its textures over
 * that: a SURFACE region's (whose record names the surface with
 * KOSM_SURFACE_OWN and repeats its size, pitch and format) and the display's
 * at K_SHOW. Sent only to a helper with KOSM_FEATURE_SURFACES. No answer: a
 * surface the helper could not take is unknown to it, and a region or a show
 * that names it is refused. */
struct kosm_k_surface_new {
   uint32_t hdr;
   uint32_t surface;          /* 1..KOSM_SURFACES_MOST - 1, without the bit */
   uint32_t width;            /* pixels, 1..16384 */
   uint32_t height;
   uint32_t pitch;            /* bytes a row: at least bytes/pixel * width, a multiple
                                 of the format's linear alignment */
   uint32_t format;           /* BGRA8Unorm (80), or owned RGBA16Float (115)
                                 with KOSM_FEATURE_SURFACE_FP16 */
   uint32_t size;             /* bytes, a multiple of KOSM_HOST_PAGE, at least
                                 pitch * height */
   uint32_t pieces;           /* entries in the table, 1..KOSM_REGION_PIECES_MOST */
   struct kosm_u64 table;      /* guest physical, KOSM_HOST_PAGE aligned */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_surface_new) == 40, "k surface new");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_surface_new, table) == 32, "ksn");

/* KOSM_OP_K_SURFACE_FREE, arg = 0 (1.9): the guest gives the surface up.
 * free_seq counts these records from 1, one more each. The kernel has freed
 * every region over the surface first (their free_done); it keeps the pages
 * and the id until kosm_kernel_surfaces.free_done reaches free_seq, which the
 * helper writes, with vector 2, once Metal has let go of everything it laid
 * over the surface: the display's texture too, and a copy of a frame on its
 * way. A record for a surface the helper does not know is answered as well. */
struct kosm_k_surface_free {
   uint32_t hdr;
   uint32_t surface;          /* without the bit */
   struct kosm_u64 free_seq;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_surface_free) == 16, "k surface free");

#endif /* KOSM_KERNEL_RECORDS_H */
