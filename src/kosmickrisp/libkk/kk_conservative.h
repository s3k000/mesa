/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_CONSERVATIVE_H
#define KK_CONSERVATIVE_H

/* A triangle cut by at most seven planes, and four corners more: in the 16
 * places of libkk_conservative_corners(), with their number in the last. */
#define KK_CONSERVATIVE_CORNERS 14
#define KK_CONSERVATIVE_COUNT   15
/* Of both parts together: the line between them has two in each. */
#define KK_CONSERVATIVE_VERTICES (KK_CONSERVATIVE_CORNERS + 4)

/* What the strips' corners have of 1 / w at least, and with several samples. */
#define KK_CONSERVATIVE_LEAST_OVER_W       (1.0f / 16.0f)
#define KK_CONSERVATIVE_LEAST_OVER_W_COVER (1.0f / 32.0f)

/* The GPU cuts a triangle that leaves the viewport, and shades the pixels where
 * two pieces meet once for each with several samples. The one triangle does leave
 * it, so the viewport is a square then, with this many times its longer side. */
#define KK_CONSERVATIVE_WIDE 4.0f

#define KK_CONSERVATIVE_CLIP         (1u << 0) /* depth clipping is on */
#define KK_CONSERVATIVE_NEGATIVE_ONE (1u << 1) /* z from -w, not from 0 */
#define KK_CONSERVATIVE_SAMPLES      (1u << 2) /* several a pixel */
#define KK_CONSERVATIVE_LINES        (1u << 3) /* a wireframe: the triangles as they are */

#endif
