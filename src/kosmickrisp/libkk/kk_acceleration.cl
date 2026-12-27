/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl_vk.h"

/* Matches enum kosm_as_format in kosm_records.h. */
#define KK_AS_FMT_RG8_UNORM     7u
#define KK_AS_FMT_RGBA8_UNORM   9u
#define KK_AS_FMT_RG8_SNORM     10u
#define KK_AS_FMT_RGBA8_SNORM   12u
#define KK_AS_FMT_RG16_UNORM    19u
#define KK_AS_FMT_RGBA16_UNORM  21u
#define KK_AS_FMT_RG16_SNORM    22u
#define KK_AS_FMT_RGBA16_SNORM  24u
#define KK_AS_FMT_RG16_FLOAT    25u
#define KK_AS_FMT_RGBA16_FLOAT  27u
#define KK_AS_FMT_RG32_FLOAT    29u
#define KK_AS_FMT_RGB32_FLOAT   30u
#define KK_AS_FMT_RGBA32_FLOAT  31u
#define KK_AS_FMT_RGB10A2_UNORM 41u

static inline uint
as_load_u16(global const uchar *p)
{
   return (uint)p[0] | ((uint)p[1] << 8);
}

static inline uint
as_load_u32(global const uchar *p)
{
   return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) |
          ((uint)p[3] << 24);
}

static inline float
as_snorm8(uchar b)
{
   int s = (char)b;
   return max((float)s / 127.0f, -1.0f);
}

static inline float
as_snorm16(uint u)
{
   int s = (short)(ushort)u;
   return max((float)s / 32767.0f, -1.0f);
}

static inline float3
as_unpack_vertex(global const uchar *p, uint format)
{
   switch (format) {
   case KK_AS_FMT_RG8_UNORM:
      return (float3)((float)p[0] / 255.0f, (float)p[1] / 255.0f, 0.0f);
   case KK_AS_FMT_RGBA8_UNORM:
      return (float3)((float)p[0] / 255.0f, (float)p[1] / 255.0f,
                      (float)p[2] / 255.0f);
   case KK_AS_FMT_RG8_SNORM:
      return (float3)(as_snorm8(p[0]), as_snorm8(p[1]), 0.0f);
   case KK_AS_FMT_RGBA8_SNORM:
      return (float3)(as_snorm8(p[0]), as_snorm8(p[1]), as_snorm8(p[2]));
   case KK_AS_FMT_RG16_UNORM:
      return (float3)((float)as_load_u16(p) / 65535.0f,
                      (float)as_load_u16(p + 2) / 65535.0f, 0.0f);
   case KK_AS_FMT_RGBA16_UNORM:
      return (float3)((float)as_load_u16(p) / 65535.0f,
                      (float)as_load_u16(p + 2) / 65535.0f,
                      (float)as_load_u16(p + 4) / 65535.0f);
   case KK_AS_FMT_RG16_SNORM:
      return (float3)(as_snorm16(as_load_u16(p)),
                      as_snorm16(as_load_u16(p + 2)), 0.0f);
   case KK_AS_FMT_RGBA16_SNORM:
      return (float3)(as_snorm16(as_load_u16(p)),
                      as_snorm16(as_load_u16(p + 2)),
                      as_snorm16(as_load_u16(p + 4)));
   case KK_AS_FMT_RG16_FLOAT:
      return (float3)(_mesa_half_to_float((ushort)as_load_u16(p)),
                      _mesa_half_to_float((ushort)as_load_u16(p + 2)), 0.0f);
   case KK_AS_FMT_RGBA16_FLOAT:
      return (float3)(_mesa_half_to_float((ushort)as_load_u16(p)),
                      _mesa_half_to_float((ushort)as_load_u16(p + 2)),
                      _mesa_half_to_float((ushort)as_load_u16(p + 4)));
   case KK_AS_FMT_RG32_FLOAT:
      return (float3)(as_float(as_load_u32(p)), as_float(as_load_u32(p + 4)),
                      0.0f);
   case KK_AS_FMT_RGB32_FLOAT:
   case KK_AS_FMT_RGBA32_FLOAT:
      return (float3)(as_float(as_load_u32(p)), as_float(as_load_u32(p + 4)),
                      as_float(as_load_u32(p + 8)));
   case KK_AS_FMT_RGB10A2_UNORM: {
      uint w = as_load_u32(p);
      return (float3)((float)(w & 0x3ffu) / 1023.0f,
                      (float)((w >> 10) & 0x3ffu) / 1023.0f,
                      (float)((w >> 20) & 0x3ffu) / 1023.0f);
   }
   default:
      return (float3)(0.0f, 0.0f, 0.0f);
   }
}

/* Write the 64-byte kosm_as_header at an acceleration structure's device
 * address (token@0, resource_id@8, size@16, type@24, version@28, the table of
 * its instances' shader binding table offsets@32, zero@40..63). */
KERNEL(1)
libkk_as_write_header(global uint *header, ulong token, ulong resource_id,
                      ulong size, uint type, uint version, ulong sbt_offsets)
{
   if (cl_global_id.x != 0)
      return;
   header[0] = (uint)token;
   header[1] = (uint)(token >> 32);
   header[2] = (uint)resource_id;
   header[3] = (uint)(resource_id >> 32);
   header[4] = (uint)size;
   header[5] = (uint)(size >> 32);
   header[6] = type;
   header[7] = version;
   header[8] = (uint)sbt_offsets;
   header[9] = (uint)(sbt_offsets >> 32);
   for (uint i = 10; i < 16; i++)
      header[i] = 0u;
}

/* Convert at execution time. Vulkan permits the previous dispatch to produce
 * both the instances and their BLAS addresses. The first word at every AS
 * device address is its helper-issued token, published by its build. Also
 * populates the per-TLAS instance SBT offset table when sbt_offsets != 0 and
 * records each instance's 64-bit BLAS device address when blas_addrs != 0. */
KERNEL(32)
libkk_as_instances(global uint *out, global const uchar *input, uint pointers,
                   uint count, global ulong *header, ulong token,
                   global uint *sbt_offsets, global ulong *blas_addrs)
{
   uint i = cl_global_id.x;
   if (i == 0 && header)
      *header = token;
   if (i >= count)
      return;
   global const uint *src =
      pointers ? (global const uint *)(uintptr_t)((global const ulong *)input)[i]
               : (global const uint *)(input + (ulong)64 * i);
   out += (ulong)18 * i;
   if (!src) {
      for (uint k = 0; k < 16; k++)
         out[k] = 0u;
      out[16] = 0xffffffffu;
      out[17] = 0xffffffffu;
      if (sbt_offsets)
         sbt_offsets[i] = 0u;
      if (blas_addrs)
         blas_addrs[i] = 0ul;
      return;
   }
   for (uint c = 0; c < 4; c++)
      for (uint r = 0; r < 3; r++)
         out[3 * c + r] = src[4 * r + c];
   uint options = (src[13] >> 24) & 15u;
   uint mask = src[12] >> 24;
   uint fn_off = src[13] & 0x00ffffffu;
   uint user_id = src[12] & 0x00ffffffu;
   out[12] = options;
   out[13] = mask;
   out[14] = fn_off;
   out[15] = user_id;
   ulong child = ((global const ulong *)src)[7];
   ulong child_token =
      child ? *(global const ulong *)(uintptr_t)child : ~(ulong)0;
   out[16] = (uint)child_token;
   out[17] = (uint)(child_token >> 32);
   if (sbt_offsets)
      sbt_offsets[i] = (child && (options & 12u) != 12u) ? fn_off : 0u;
   if (blas_addrs)
      blas_addrs[i] = child;
}

/* Unpack `count` triangles (from any of the 14 RT v2 vertex formats, indexed
 * or non-indexed, with optional 3x4 row-major geometry transform matrix) into
 * tightly packed float3 triples (36 bytes/triangle). Used both as 4-byte-aligned
 * RGB32_FLOAT vertex input (matrix == 0) when a geometry's address/stride cannot
 * be passed directly to Metal, and as 36-byte object-space primitive_data for
 * VK_KHR_ray_tracing_position_fetch (with matrix applied when present). */
KERNEL(32)
libkk_as_unpack_triangles(global float *out, global const uchar *vertices,
                          global const uchar *indices, uint index_bytes,
                          uint format, ulong stride, uint first_vertex,
                          ulong matrix, uint count)
{
   uint i = cl_global_id.x;
   if (i >= count)
      return;
   global const float *m =
      matrix ? (global const float *)(uintptr_t)matrix : (global const float *)0;
   global float *dst = out + (ulong)9 * i;
   for (uint v = 0; v < 3; v++) {
      ulong n = (ulong)3 * i + v;
      uint idx;
      if (index_bytes == 2u) {
         idx = as_load_u16(indices + n * 2u);
      } else if (index_bytes == 4u) {
         idx = as_load_u32(indices + n * 4u);
      } else {
         idx = (uint)n;
      }
      global const uchar *src =
         vertices + ((ulong)idx + (ulong)first_vertex) * stride;
      float3 pos = as_unpack_vertex(src, format);
      if (m) {
         pos = (float3)(m[0] * pos.x + m[1] * pos.y + m[2] * pos.z + m[3],
                        m[4] * pos.x + m[5] * pos.y + m[6] * pos.z + m[7],
                        m[8] * pos.x + m[9] * pos.y + m[10] * pos.z + m[11]);
      }
      dst[3 * v + 0] = pos.x;
      dst[3 * v + 1] = pos.y;
      dst[3 * v + 2] = pos.z;
   }
}

static inline float
as_expand_min(float v)
{
   uint u = as_uint(v);
   if (u == 0xff7fffffu || (u & 0x7fffffffu) == 0x7f800000u)
      return v;
   if ((u & 0x7fffffffu) < 0x00800000u)
      return as_float(0x80800000u); /* -FLT_MIN */
   if (u == 0x00800000u)
      return 0.0f;
   return as_float((u & 0x80000000u) ? (u + 1u) : (u - 1u));
}

static inline float
as_expand_max(float v)
{
   uint u = as_uint(v);
   if (u == 0x7f7fffffu || (u & 0x7fffffffu) == 0x7f800000u)
      return v;
   if ((u & 0x7fffffffu) < 0x00800000u)
      return as_float(0x00800000u); /* +FLT_MIN */
   if (u == 0x80800000u)
      return 0.0f;
   return as_float((u & 0x80000000u) ? (u - 1u) : (u + 1u));
}

/* Pack `count` AABBs (6 floats = 24 bytes each) tightly into 4-byte-aligned
 * scratch. Conservatively expand valid ordered AABBs outward by 1 normal ULP
 * so Metal's ray-box slab intersector reports candidate hits for axis-aligned
 * rays lying exactly on a box face, edge, or corner (where dir[i] == 0 and
 * bound[i] == origin[i]), while leaving inactive (NaN) AABBs untouched. */
KERNEL(32)
libkk_as_unpack_aabbs(global float *out, global const uchar *input,
                      ulong stride, uint count)
{
   uint i = cl_global_id.x;
   if (i >= count)
      return;
   global const uchar *src = input + (ulong)i * stride;
   global float *dst = out + (ulong)6 * i;
   float b[6];
   for (uint j = 0; j < 6; j++)
      b[j] = as_float(as_load_u32(src + j * 4u));
   if (b[0] <= b[3] && b[1] <= b[4] && b[2] <= b[5]) {
      dst[0] = as_expand_min(b[0]);
      dst[1] = as_expand_min(b[1]);
      dst[2] = as_expand_min(b[2]);
      dst[3] = as_expand_max(b[3]);
      dst[4] = as_expand_max(b[4]);
      dst[5] = as_expand_max(b[5]);
   } else {
      for (uint j = 0; j < 6; j++)
         dst[j] = b[j];
   }
}

/* Finalize AS property queries: clamp compacted size to at least min_bytes (64
 * for kosm_as_header) or overwrite with min_bytes, and mark queries available. */
KERNEL(32)
libkk_as_finish_query(global ulong *reports, global uint *avail,
                      uint first_query, uint count, ulong min_bytes,
                      uint overwrite)
{
   uint i = cl_global_id.x;
   if (i >= count)
      return;
   uint q = first_query + i;
   if (reports) {
      if (overwrite)
         reports[q] = min_bytes;
      else if (reports[q] < min_bytes)
         reports[q] = min_bytes;
   }
   if (avail)
      avail[q] = 1u;
}

/* Write per-query 64-bit AS property sizes (e.g. serialization sizes) and mark
 * each query available. */
KERNEL(32)
libkk_as_write_query_sizes(global ulong *reports, global uint *avail,
                           global const ulong *sizes, uint first_query,
                           uint count)
{
   uint i = cl_global_id.x;
   if (i >= count)
      return;
   uint q = first_query + i;
   if (reports)
      reports[q] = sizes[i];
   if (avail)
      avail[q] = 1u;
}

/* Write the 56-byte Vulkan AS serialization header, `handles` 64-bit BLAS
 * addresses starting at byte offset 56, optional 8-byte alignment pad, and
 * the 64-byte Kosmodrom internal payload at the 16-byte-aligned offset. */
KERNEL(32)
libkk_as_serialize(global ulong *dst, global const ulong *blas_addrs,
                   ulong uuid0, ulong uuid1, ulong uuid2, ulong uuid3,
                   ulong serialized_size, ulong deserialized_size,
                   ulong snapshot_id, ulong checksum,
                   uint role, uint handles, uint magic, uint version)
{
   uint i = cl_global_id.x;
   if (i == 0) {
      dst[0] = uuid0;
      dst[1] = uuid1;
      dst[2] = uuid2;
      dst[3] = uuid3;
      dst[4] = serialized_size;
      dst[5] = deserialized_size;
      dst[6] = (ulong)handles;

      ulong end_handles = 7ul + (ulong)handles;
      ulong payload_idx = (end_handles + 1ul) & ~1ul;
      if (payload_idx != end_handles)
         dst[end_handles] = 0ul;

      dst[payload_idx + 0ul] = (ulong)magic | ((ulong)version << 32);
      dst[payload_idx + 1ul] = snapshot_id;
      dst[payload_idx + 2ul] = deserialized_size;
      dst[payload_idx + 3ul] = (ulong)role | ((ulong)handles << 32);
      dst[payload_idx + 4ul] = checksum;
      dst[payload_idx + 5ul] = 0ul;
      dst[payload_idx + 6ul] = 0ul;
      dst[payload_idx + 7ul] = 0ul;
   }
   if (i < handles)
      dst[7ul + (ulong)i] = blas_addrs ? blas_addrs[i] : 0ul;
}

/* The tables beside a top structure: of each instance its offset into the hit
 * table and the address of its bottom structure. Either may be left out. */
KERNEL(32)
libkk_as_copy_tables(global uint *dst_offsets, global const uint *src_offsets,
                     global ulong *dst_addrs, global const ulong *src_addrs,
                     uint count)
{
   uint i = cl_global_id.x;
   if (i >= count)
      return;
   if (dst_offsets && src_offsets)
      dst_offsets[i] = src_offsets[i];
   if (dst_addrs && src_addrs)
      dst_addrs[i] = src_addrs[i];
}

/* Legacy RT v1 single-geometry conversion kernel (fallback without RT v2). */
KERNEL(32)
libkk_as_geometry(global float *out, global const uchar *input,
                  global const uchar *indices, uint index_bytes, ulong stride,
                  uint first_vertex, global const float *matrix, uint boxes,
                  uint count, global ulong *header, ulong token)
{
   uint i = cl_global_id.x;
   if (i == 0)
      *header = token;
   if (i >= count)
      return;
   if (boxes) {
      global const float *src = (global const float *)(input + (ulong)i * stride);
      for (uint j = 0; j < 6; j++)
         out[(ulong)6 * i + j] = src[j];
      return;
   }
   for (uint v = 0; v < 3; v++) {
      ulong n = (ulong)3 * i + v;
      uint idx = index_bytes == 2 ? ((global const ushort *)indices)[n]
                 : index_bytes == 4 ? ((global const uint *)indices)[n] : (uint)n;
      global const float *src = (global const float *)(input + ((ulong)idx + (ulong)first_vertex) * stride);
      for (uint j = 0; j < 3; j++) {
         out[3 * n + j] = matrix ? matrix[4*j] * src[0] + matrix[4*j+1] * src[1] +
                                   matrix[4*j+2] * src[2] + matrix[4*j+3] : src[j];
      }
   }
}
