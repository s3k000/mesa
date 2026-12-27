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

#define KK_CONSERVATIVE_CLIP         (1u << 0) /* depth clipping is on */
#define KK_CONSERVATIVE_NEGATIVE_ONE (1u << 1) /* z from -w, not from 0 */

#endif
