/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Triangles of every kind through the outline and its two parts: never more
 * corners than the geometry shader has room for, and none of an outline is lost.
 * Returns the kinds of faults as bits, and the most corners there were.
 */
#include "kosmickrisp/libkk/kk_conservative.h"

float16 libkk_conservative_planes(float4 p0, float4 p1, float4 p2, float2 size);
ulong16 libkk_conservative_corners(float4 p0, float4 p1, float4 p2, float2 size, uint flags, float16 planes);
ulong16 libkk_conservative_part(ulong16 outline, float16 planes, uint part);

static uint
next(uint *s)
{
   *s = *s * 1664525u + 1013904223u;
   return *s >> 8;
}

static float
unit(uint *s)
{
   return (float)(next(s) % 2000001) * 1e-6f - 1.0f;
}

static float2
corner(ulong16 list, uint i)
{
   return as_float2(list[i]);
}


uint
check_triangle(uint *seed, uint kind, uint *most_part, uint *most_both)
{
   uint bad = 0;
   float4 p[3];
   const float2 size = (float2)(64 << next(seed) % 6, 64 << next(seed) % 6);
   for (uint i = 0; i < 3; i++) {
      p[i] = (float4)(unit(seed), unit(seed), unit(seed) * 0.5f + 0.5f, 1);
      if (kind & 1)
         p[i].w = 1.0f + unit(seed) * 1.2f; /* some behind the eye */
      if (kind & 2)
         p[i].xy = p[0].xy + (p[i].xy - p[0].xy) * 1e-3f; /* small */
      if (kind & 4)
         p[i].xy *= 40.0f;
      if ((kind & 8) && i == 2) /* thin: the third beside the line of the others */
         p[2] = p[0] + (p[1] - p[0]) * (float)(unit(seed) * 0.5f + 0.5f) + (float4)(unit(seed), unit(seed), 0, unit(seed)) * 1e-5f;
      if ((kind & 16) && i)
         p[i].w = p[0].w * (1 + 1e-6f * unit(seed));
   }
   const uint flags = next(seed) % 8;
   const float16 planes = libkk_conservative_planes(p[0], p[1], p[2], size);
   const ulong16 outline = libkk_conservative_corners(p[0], p[1], p[2], size, flags, planes);
   if (outline.sf > KK_CONSERVATIVE_CORNERS)
      bad |= 1;
   const ulong16 one = libkk_conservative_part(outline, planes, 0), two = libkk_conservative_part(outline, planes, 1);
   const uint both = (uint)(one.sf + two.sf);
   if (one.sf > KK_CONSERVATIVE_COUNT || two.sf > KK_CONSERVATIVE_COUNT)
      bad |= 2;
   if (both > KK_CONSERVATIVE_VERTICES)
      bad |= 4;
   if (outline.sf >= 3 && both == 0)
      bad |= 8;
   *most_part = max(*most_part, (uint)max((uint)one.sf, (uint)two.sf));
   *most_both = max(*most_both, both);
   return bad;
}

/* A regular polygon and planes whose sum is LEAST_OVER_W all over it but for
 * rounding: the worst there is for the line between the parts. */
uint
check_level(uint *seed, uint *most_part, uint *most_both)
{
   ulong16 outline = (ulong16)(0);
   const uint n = 3 + next(seed) % 12;
   const float r = (float)(1 + next(seed) % 500);
   for (uint i = 0; i < n; i++) {
      const float t = 6.2831853f * i / n;
      const float2 at = (float2)(__builtin_cosf(t), __builtin_sinf(t)) * r;
      outline[i] = as_ulong(at);
   }
   outline.sf = n;
   const float big = __builtin_ldexpf(1, (int)(next(seed) % 24));
   const float3 a = (float3)(unit(seed), unit(seed), unit(seed)) * big, b = (float3)(unit(seed), unit(seed), unit(seed)) * big;
   const float3 c = (float3)(0, 0, KK_CONSERVATIVE_LEAST_OVER_W) - a - b;
   const float16 planes = (float16)(a, b, c, unit(seed), unit(seed), unit(seed), 1, 0, 0, 0);
   const ulong16 one = libkk_conservative_part(outline, planes, 0), two = libkk_conservative_part(outline, planes, 1);
   const uint part = (uint)max((uint)one.sf, (uint)two.sf), both = (uint)(one.sf + two.sf);
   *most_part = max(*most_part, part);
   *most_both = max(*most_both, both);
   return (part > KK_CONSERVATIVE_COUNT ? 2 : 0) | (both > KK_CONSERVATIVE_VERTICES ? 4 : 0);
}
