/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Overestimating conservative rasterization on a rasterizer that tests pixel
 * centres (kk_nir_conservative.c calls this for each triangle).
 *
 * A pixel's square touches a convex polygon where the pixel's centre is in the
 * sum of the polygon and such a square. Walking round the polygon, the sum's
 * outline is every corner of the polygon moved by half a pixel in x and in y,
 * to the side that the edges next to it face; a corner where that side changes
 * is there once for each side. The four sides are passed once in all, which is
 * four corners more than the polygon has.
 *
 * The corners stay in the plane of the triangle, so depth and varyings come out
 * as the triangle's own planes go on: with M the matrix of the three (x, y, w),
 * (X, Y, 1) M^-1 are the weights of the three vertices at the pixel (X, Y), each
 * over w, and their sum is 1 / w.
 *
 * No arrays and no pointers: what a function has in private memory would come
 * out as a tree of branches for each access. Lists are vectors of 16.
 */
#include "compiler/libcl/libcl.h"
#include "kk_conservative.h"

#pragma OPENCL FP_CONTRACT OFF

/* The rasterizer puts a corner on its grid of 1/256 pixel, and all this is
 * rounded: so much more is drawn. Half a pixel would still be allowed. */
#define MARGIN      (1.0f / 64.0f)
#define MOST_MARGIN (1.0f / 4.0f)

/* What is this close to the eye's plane is cut off: of the largest w. */
#define LEAST_W 0x1p-20f

/* 1 / w is 1 and more on the triangle, with the largest w as 1. Half a pixel
 * beside it the plane may be behind the eye already: no varying means anything
 * there, but the pixel is touched. So it is not less than this. */
#define LEAST_OVER_W KK_CONSERVATIVE_LEAST_OVER_W

/* mad() is rounded once here: NIR's ffma_weak, which stays one operation as long
 * as it may not be contracted, and Metal's fma then. */

/* A quarter of a step beside the rasterizer's grid, so that no later rounding
 * takes a corner to another place of it. */
static float2
on_grid(float2 p)
{
   return (floor(p * 256.0f) + 0.25f) / 256.0f;
}

/* Every sample of a pixel is to be covered, and none is further from its centre
 * than half a pixel. The fragment shader leaves out what that is too much. */
#define SAMPLE_REACH (0.5f + MARGIN)

/* a * b - c * d, rounded about once */
static float
difference(float a, float b, float c, float d)
{
   const float cd = c * d, lost = mad(-c, d, cd);
   return mad(a, b, -cd) + lost;
}

static float3
crossed(float3 a, float3 b)
{
   return (float3)(difference(a.y, b.z, a.z, b.y), difference(a.z, b.x, a.x, b.z),
                   difference(a.x, b.y, a.y, b.x));
}

#define PLACES ((uint16)(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))

static float
get(float16 list, uint i)
{
   return shuffle(list, (uint16)(i)).s0;
}

static float16
put(float16 list, uint i, float value)
{
   return select(list, (float16)(value), PLACES == (uint16)(i));
}

struct points {
   float16 x, y;
};

/* The points at those places, and how many they are in the last one. */
static ulong16
packed(struct points p, uint16 place, uint count)
{
   ulong16 out = convert_ulong16(as_uint16(shuffle(p.x, place))) |
                 convert_ulong16(as_uint16(shuffle(p.y, place))) << 32;
   out.sf = count;
   return out;
}

struct corners {
   float16 x, y, z, w;
};

static float4
corner_at(struct corners c, uint i)
{
   return (float4)(get(c.x, i), get(c.y, i), get(c.z, i), get(c.w, i));
}

static struct corners
with_corner(struct corners c, uint i, float4 p)
{
   c.x = put(c.x, i, p.x);
   c.y = put(c.y, i, p.y);
   c.z = put(c.z, i, p.z);
   c.w = put(c.w, i, p.w);
   return c;
}

/* How far p is inside of plane k. xy is in pixels from the viewport's middle. */
static float
inside(uint k, float4 p, float least_w, float2 most, bool negative)
{
   if (k == 0)
      return p.w - least_w;
   if (k < 5) {
      const float side = k & 1 ? 1.0f : -1.0f;
      return k < 3 ? mad(most.x, p.w, side * p.x) : mad(most.y, p.w, side * p.y);
   }
   return k == 6 ? p.w - p.z : negative ? p.z + p.w : p.z;
}

/* The corner of the square, counterclockwise from the upper right one, that an
 * edge of a counterclockwise polygon faces. d is the edge's direction. */
static uint
faces(float2 d)
{
   if (d.y > 0)
      return d.x > 0 ? 3 : 0;
   if (d.y < 0)
      return d.x < 0 ? 1 : 2;
   return d.x < 0 ? 0 : 2;
}

/* Twice the area that a, b and c turn round, > 0 counterclockwise. */
static float
turn(float2 a, float2 b, float2 c)
{
   return difference(b.x - a.x, c.y - a.y, b.y - a.y, c.x - a.x);
}

static float
most_w(float4 p0, float4 p1, float4 p2)
{
   return max(max(p0.w, p1.w), p2.w);
}

/*
 * The planes of the three weights: each three numbers from places 0, 3 and 6 on.
 * They count from the place in 9 and 10, near the triangle, and with the largest
 * w as 1. Place 11 has twice the triangle's area, 0 for none.
 */
float16
libkk_conservative_planes(float4 p0, float4 p1, float4 p2, float2 size)
{
   const float2 half_size = size * 0.5f;
   const float largest = most_w(p0, p1, p2), scale = 1.0f / largest;
   const float4 nearest = p0.w == largest ? p0 : p1.w == largest ? p1 : p2;
   const float2 origin = nearest.xy * half_size / nearest.w;
   const float3 r0 = (float3)(mad(-origin, (float2)(p0.w), p0.xy * half_size), p0.w) * scale;
   const float3 r1 = (float3)(mad(-origin, (float2)(p1.w), p1.xy * half_size), p1.w) * scale;
   const float3 r2 = (float3)(mad(-origin, (float2)(p2.w), p2.xy * half_size), p2.w) * scale;
   float3 c0 = crossed(r1, r2), c1 = crossed(r2, r0), c2 = crossed(r0, r1);
   float area = dot(c0, r0);
   if (area == 0 || !isfinite(area) || !isfinite(1.0f / area))
      area = 0;
   c0 /= area;
   c1 /= area;
   c2 /= area;
   return (float16)(c0, c1, c2, origin, area, scale, 0, 0, 0);
}

/*
 * p0, p1, p2: the vertices in clip space. size: the viewport's, in pixels.
 * The outline's corners, two floats each, counterclockwise. None when nothing of
 * the triangle is in view, or when it has no area.
 */
ulong16
libkk_conservative_corners(float4 p0, float4 p1, float4 p2, float2 size, uint flags,
                           float16 planes)
{
   const ulong16 none = (ulong16)(0);
   const float2 half_size = size * 0.5f;
   const float4 to_pixels = (float4)(half_size, 1, 1);
   const float area = planes.sb, largest = most_w(p0, p1, p2);
   if (area == 0 || !(largest > 0) || !(half_size.x > 0) || !(half_size.y > 0) ||
       !all(isfinite(p0)) || !all(isfinite(p1)) || !all(isfinite(p2)))
      return none;

   /* What is in front of the eye, not far beside the viewport, and in the
    * depth range if that is clipped. */
   struct corners cut = {(float16)(0), (float16)(0), (float16)(0), (float16)(0)};
   cut = with_corner(cut, 0, p0 * to_pixels);
   cut = with_corner(cut, 1, p1 * to_pixels);
   cut = with_corner(cut, 2, p2 * to_pixels);
   uint n = 3;
   const float far = max(max(max(fabs(cut.x.s0), fabs(cut.y.s0)), max(fabs(cut.x.s1), fabs(cut.y.s1))),
                         max(fabs(cut.x.s2), fabs(cut.y.s2)));
   const float least_w = largest * LEAST_W;
   const float2 most = half_size * 8.0f + 64.0f;
   const bool negative = flags & KK_CONSERVATIVE_NEGATIVE_ONE;
   const uint count_planes = flags & KK_CONSERVATIVE_CLIP ? 7 : 5;
   for (uint k = 0; k < count_planes; k++) {
      uint in = 0;
      for (uint i = 0; i < n; i++)
         in += inside(k, corner_at(cut, i), least_w, most, negative) >= 0;
      if (in == 0)
         return none;
      if (in == n)
         continue;
      struct corners next = cut;
      uint m = 0;
      float4 a = corner_at(cut, n - 1);
      float da = inside(k, a, least_w, most, negative);
      for (uint i = 0; i < n; i++) {
         const float4 b = corner_at(cut, i);
         const float db = inside(k, b, least_w, most, negative);
         if ((da >= 0) != (db >= 0)) {
            /* from the end that is nearer, both ways round the same */
            const float4 cross = fabs(da) < fabs(db) ? mad(b - a, (float4)(da / (da - db)), a)
                                                     : mad(a - b, (float4)(db / (db - da)), b);
            next = with_corner(next, m++, cross);
         }
         if (db >= 0)
            next = with_corner(next, m++, b);
         a = b;
         da = db;
      }
      cut = next;
      n = min(m, 10u);
   }

   /* On the screen, and counterclockwise. */
   const bool turned = area < 0;
   struct points at = {(float16)(0), (float16)(0)};
   float cut_w = INFINITY;
   for (uint i = 0; i < n; i++) {
      const float4 p = corner_at(cut, turned ? n - 1 - i : i);
      const float w = max(p.w, least_w);
      at.x = put(at.x, i, p.x / w);
      at.y = put(at.y, i, p.y / w);
      cut_w = min(cut_w, w);
   }

   const float reach = 0.5f + min(MARGIN + far / cut_w * 0x1p-21f, MOST_MARGIN) +
                       (flags & KK_CONSERVATIVE_SAMPLES ? SAMPLE_REACH : 0.0f);
   const float2 start = (float2)(at.x.s0, at.y.s0);
   uint side = 0;
   for (uint i = 1; i < n; i++) {
      const float2 d = start - (float2)(get(at.x, i), get(at.y, i));
      if (any(d != 0))
         side = faces(d); /* the last of them stays */
   }

   struct points sum = {(float16)(0), (float16)(0)};
   uint count = 0, sides = 0;
   float2 before = 0, last = 0; /* the two corners in the list's end */
   for (uint i = 0; i < n; i++) {
      const uint j = i + 1 == n ? 0 : i + 1;
      const float2 p = (float2)(get(at.x, i), get(at.y, i));
      const float2 d = (float2)(get(at.x, j), get(at.y, j)) - p;
      uint steps = all(d == 0) ? 0 : (faces(d) - side) & 3;
      if (steps == 3)
         steps = 0; /* turned back a little, by rounding */
      sides += steps;
      for (uint s = 0; s <= steps; s++) {
         const uint q = (side + s) & 3;
         const float2 moved = p + (float2)(q == 0 || q == 3 ? reach : -reach, q < 2 ? reach : -reach);
         const float2 c = on_grid(moved);
         /* What is then no corner goes: the strip must not fold. */
         while (count >= 2 && turn(before, last, c) <= 0) {
            count--;
            last = before;
            before = (float2)(get(sum.x, max(count, 2u) - 2), get(sum.y, max(count, 2u) - 2));
         }
         if (count < KK_CONSERVATIVE_CORNERS) {
            sum.x = put(sum.x, count, c.x);
            sum.y = put(sum.y, count, c.y);
            count++;
            before = last;
            last = c;
         }
      }
      side = (side + steps) & 3;
   }
   if (sides != 4)
      return none; /* no more than a line on the rasterizer's grid */
   uint first = 0;
   while (count > 3) {
      const uint b = max(count, 2u) - 2;
      if (turn((float2)(get(sum.x, b), get(sum.y, b)), last, (float2)(sum.x.s0, sum.y.s0)) > 0)
         break;
      count--;
      last = (float2)(get(sum.x, count - 1), get(sum.y, count - 1));
   }
   while (count - first > 3 &&
          turn(last, (float2)(get(sum.x, first), get(sum.y, first)),
               (float2)(get(sum.x, first + 1), get(sum.y, first + 1))) <= 0)
      first++;
   count -= first;

   return packed(sum, PLACES + (uint16)(first), count);
}

static float
over_w(float16 planes, float2 corner)
{
   const float3 sum = planes.s012 + planes.s345 + planes.s678;
   return dot(sum, (float3)(corner - planes.s9a, 1));
}

/*
 * Part 0 of the outline is where the triangle's plane is in front of the eye, as
 * good as always all of it. Part 1 is the rest. Both have the line between them,
 * the very same two corners. In the order of a triangle strip that shows the
 * triangle's side.
 *
 * The outline is convex, so it meets a line twice at most. For a very thin triangle
 * rounding can say otherwise, and KK_CONSERVATIVE_VERTICES would not do: after the
 * second time a corner stays on the side of the last.
 */
ulong16
libkk_conservative_part(ulong16 outline, float16 planes, uint part)
{
   const uint n = outline.sf;
   const struct points all_of_it = {as_float16(convert_uint16(outline)),
                                    as_float16(convert_uint16(outline >> 32))};
   struct points own = all_of_it;
   uint count = 0;
   float2 a = (float2)(get(all_of_it.x, max(n, 1u) - 1), get(all_of_it.y, max(n, 1u) - 1));
   float over_a = over_w(planes, a) - LEAST_OVER_W;
   bool front = over_a >= 0;
   uint met = 0;
   for (uint i = 0; i < n; i++) {
      const float2 b = (float2)(get(all_of_it.x, i), get(all_of_it.y, i));
      const float over_b = over_w(planes, b) - LEAST_OVER_W;
      const bool crosses = met < 2 && front != (over_b >= 0);
      if (crosses) {
         const float2 c = clamp(mad(b - a, (float2)(over_a / (over_a - over_b)), a), min(a, b), max(a, b));
         const float2 cut = on_grid(c);
         own.x = put(own.x, count, cut.x);
         own.y = put(own.y, count, cut.y);
         count++;
         met++;
         front = !front;
      }
      if (front == (part == 0)) {
         own.x = put(own.x, count, b.x);
         own.y = put(own.y, count, b.y);
         count++;
      }
      a = b;
      over_a = over_b;
   }
   if (count < 3)
      return (ulong16)(0);

   /* From both sides of the first corner in turn. */
   const bool turned = planes.sb < 0;
   const uint16 forth = (PLACES + 1) / 2, back = (uint16)(count) - forth;
   uint16 place = select(back, forth, (PLACES & 1) != (uint16)(turned));
   place.s0 = 0;
   return packed(own, place, count);
}

/* The weights over w of the three vertices at a corner, and how large w is. */
static float4
weights(float16 planes, float2 corner, float least)
{
   const float3 x = (float3)(corner - planes.s9a, 1);
   const float3 q = (float3)(dot(planes.s012, x), dot(planes.s345, x), dot(planes.s678, x));
   /* below 0 it is the same everywhere */
   return (float4)(q, least < 0 ? -1.0f / least : 1.0f / max(q.x + q.y + q.z, least));
}

float4
libkk_conservative_position(float4 p0, float4 p1, float4 p2, float2 size, float16 planes, float2 corner,
                            float least)
{
   const float4 q = weights(planes, corner, least);
   const float w = q.w / planes.sc;
   return (float4)(corner / (size * 0.5f) * w, (q.x * p0.z + q.y * p1.z + q.z * p2.z) * q.w, w);
}

/* Of the second and the third vertex, for smooth varyings and for those without
 * perspective. The first has the rest. */
float4
libkk_conservative_weights(float4 p1, float4 p2, float16 planes, float2 corner, float least)
{
   const float4 q = weights(planes, corner, least);
   return (float4)(q.yz * q.w, q.yz * (float2)(p1.w, p2.w) * planes.sc);
}

/* ---- several samples a pixel ---- */

static float4
box_of(ulong16 outline)
{
   const uint16 last = min(PLACES, (uint16)((uint)outline.sf - 1));
   const float16 x = shuffle(as_float16(convert_uint16(outline)), last);
   const float16 y = shuffle(as_float16(convert_uint16(outline >> 32)), last);
   const float8 x0 = min(x.lo, x.hi), y0 = min(y.lo, y.hi), x1 = max(x.lo, x.hi), y1 = max(y.lo, y.hi);
   const float4 a = min(x0.lo, x0.hi), b = min(y0.lo, y0.hi), c = max(x1.lo, x1.hi), d = max(y1.lo, y1.hi);
   return (float4)(min(min(a.x, a.y), min(a.z, a.w)), min(min(b.x, b.y), min(b.z, b.w)),
                   max(max(c.x, c.y), max(c.z, c.w)), max(max(d.x, d.y), max(d.z, d.w)));
}

/*
 * Where two triangles meet inside a pixel, each has some of its samples and the
 * pixel is shaded twice. So it is one triangle round the outline, and the fragment
 * shader leaves out what is too much. Where the outline goes behind the eye it is
 * two that lie over each other, and a line that each pixel is on one side of: 1 / w
 * at the line, or 0 if one is enough.
 */
float
libkk_conservative_line(ulong16 outline, float16 planes)
{
   float least = INFINITY;
   for (uint i = 0; i < outline.sf; i++)
      least = min(least, over_w(planes, as_float2(shuffle(outline, (ulong16)(i)).s0)));
   if (least >= KK_CONSERVATIVE_LEAST_OVER_W_COVER)
      return 0;
   /* what it changes by to the furthest sample of a pixel on the line */
   const float2 rise = planes.s01 + planes.s34 + planes.s67;
   return KK_CONSERVATIVE_LEAST_OVER_W_COVER + (fabs(rise.x) + fabs(rise.y)) * SAMPLE_REACH;
}

/*
 * The one triangle, or the one for the pixels in front of the line (part 0) and
 * the one for those behind it (part 1), in the form of libkk_conservative_part().
 *
 * It has the sides of an equilateral triangle round the circle of all that is in
 * the viewport. In part 0 the third side is where 1 / w is what is least, so that
 * no corner has less.
 */
ulong16
libkk_conservative_cover(ulong16 outline, float16 planes, float2 size, float line, uint part)
{
   const ulong16 none = (ulong16)(0);
   if (outline.sf == 0 || (part == 1 && line == 0))
      return none;
   const float4 box = box_of(outline);
   const float2 low = max(box.xy, size * -0.5f - 2.0f), high = min(box.zw, size * 0.5f + 2.0f);
   if (any(low >= high))
      return none;
   const float2 middle = (low + high) * 0.5f;
   const float around = sqrt(dot(high - low, high - low)) * 0.5f + 1.0f;
   const float2 rise = planes.s01 + planes.s34 + planes.s67;
   const float steep = sqrt(dot(rise, rise));
   const bool flat = steep <= 0x1p-40f;
   const float2 up = flat ? (float2)(1, 0) : rise / steep;
   float down = around;
   if (part == 0 && !flat)
      down = min(around, (over_w(planes, middle) - KK_CONSERVATIVE_LEAST_OVER_W_COVER) / steep);
   if (down <= -2.0f * around)
      return none; /* all in view is behind the line */
   const float2 side = (float2)(-up.y, up.x) * ((2.0f * around + down) * 0.57735027f + 0.5f);
   const float2 a = on_grid(middle + up * (2.0f * around + 1.0f)), b = on_grid(middle - up * down + side),
                c = on_grid(middle - up * down - side);
   const bool swap = planes.sb < 0;
   struct points p = {(float16)(0), (float16)(0)};
   p.x.s012 = (float3)(a.x, swap ? c.x : b.x, swap ? b.x : c.x);
   p.y.s012 = (float3)(a.y, swap ? c.y : b.y, swap ? b.y : c.y);
   return packed(p, PLACES, 3);
}

/*
 * What the fragment shader needs to tell which pixels the triangle touches, all
 * of it relative to one place in the target: the three edges, 0 to 8, the place,
 * 9 and a, and the box round the triangle's part in view, b to e. place: the
 * viewport's middle in the target, and 1 or -1 as y goes there. The last is the
 * line, above 0 for the pixels in front of it and below for those behind.
 */
float16
libkk_conservative_edges(ulong16 outline, float16 planes, float4 place, float line, uint part)
{
   const float3 axes = (float3)(1, place.z, 1);
   const float2 origin = planes.s9a;
   float4 box = box_of(outline) + (float4)(SAMPLE_REACH, SAMPLE_REACH, -SAMPLE_REACH, -SAMPLE_REACH);
   box = (box - origin.xyxy) * (float4)(1, place.z, 1, place.z);
   return (float16)(planes.s012 * axes, planes.s345 * axes, planes.s678 * axes, place.xy + origin * axes.xy,
                    min(box.xy, box.zw), max(box.xy, box.zw), part == 0 ? line : -line);
}

/* The plane of the depth from 0 to 1, for the same. The last number says which
 * viewport it is, and is below 0 when the triangle ends at 0 and 1. */
float4
libkk_conservative_depth(float4 p0, float4 p1, float4 p2, float16 planes, float4 place, uint flags, uint port)
{
   float3 d = (planes.s012 * p0.z + planes.s345 * p1.z + planes.s678 * p2.z) * planes.sc *
              (float3)(1, place.z, 1);
   if (flags & KK_CONSERVATIVE_NEGATIVE_ONE)
      d = d * 0.5f + (float3)(0, 0, 0.5f);
   return (float4)(d, flags & KK_CONSERVATIVE_CLIP ? -1.0f - port : (float)port);
}

/* Whether the pixel whose middle is at `middle` touches what the two above gave. */
bool
libkk_conservative_touches(float16 edges, float4 depth, float2 middle)
{
   const float reach = 0.5f + MARGIN;
   const float2 p = middle - edges.s9a;
   const float3 x = (float3)(p, 1);
#define TOUCHES(plane) (dot(plane, x) + reach * (fabs((plane).x) + fabs((plane).y)) >= 0)
   const float3 e0 = edges.s012, e1 = edges.s345, e2 = edges.s678;
   const float3 near = depth.w < 0 ? depth.xyz : (float3)(0, 0, 1), far = (float3)(0, 0, 1) - near;
   const float to_line = dot(e0 + e1 + e2, x) - fabs(edges.sf);
   return (edges.sf == 0 || (to_line >= 0) == (edges.sf > 0)) && TOUCHES(e0) && TOUCHES(e1) && TOUCHES(e2) && TOUCHES(near) && (depth.w >= 0 || TOUCHES(far)) &&
          all(p >= edges.sbc) && all(p <= edges.sde);
}

/* The depth at a place in the target: from the first number of `range`, where the
 * triangle's own is 0, to the second. */
float
libkk_conservative_depth_at(float16 edges, float4 depth, float2 at, float2 range)
{
   const float d = dot(depth.xyz, (float3)(at - edges.s9a, 1));
   return mad(d, range.y - range.x, range.x);
}
