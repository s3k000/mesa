/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * The OpenCL built-ins that kk_conservative.cl uses, for the CPU.
 */
#define F __attribute__((overloadable, const))
#define EACH(n, e) for (int i = 0; i < n; i++) r[i] = e; return r;
#define OF(T, U, n)                                                                       \
   T##n F mad(T##n a, T##n b, T##n c) { T##n r; EACH(n, __builtin_fmaf(a[i], b[i], c[i])) } \
   T##n F fabs(T##n a) { T##n r; EACH(n, __builtin_fabsf(a[i])) }                         \
   T##n F floor(T##n a) { T##n r; EACH(n, __builtin_floorf(a[i])) }                       \
   T##n F min(T##n a, T##n b) { T##n r; EACH(n, a[i] < b[i] ? a[i] : b[i]) }              \
   T##n F max(T##n a, T##n b) { T##n r; EACH(n, a[i] > b[i] ? a[i] : b[i]) }              \
   T##n F clamp(T##n a, T##n b, T##n c) { return min(max(a, b), c); }                     \
   int##n F isfinite(T##n a) { int##n r; EACH(n, __builtin_isfinite(a[i]) ? -1 : 0) }     \
   int F any(int##n a) { int r = 0; for (int i = 0; i < n; i++) r |= a[i] < 0; return r; } \
   int F all(int##n a) { int r = 1; for (int i = 0; i < n; i++) r &= a[i] < 0; return r; }
OF(float, uint, 2)
OF(float, uint, 4)
OF(float, uint, 8)
float F mad(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
float F fabs(float a) { return __builtin_fabsf(a); }
float F floor(float a) { return __builtin_floorf(a); }
float F sqrt(float a) { return __builtin_sqrtf(a); }
float F min(float a, float b) { return a < b ? a : b; }
float F max(float a, float b) { return a > b ? a : b; }
uint F min(uint a, uint b) { return a < b ? a : b; }
uint F max(uint a, uint b) { return a > b ? a : b; }
int F isfinite(float a) { return __builtin_isfinite(a); }
/* one fused operation for each channel, as Metal has it */
float F dot(float2 a, float2 b) { return mad(a.y, b.y, a.x * b.x); }
float F dot(float3 a, float3 b) { return mad(a.z, b.z, mad(a.y, b.y, a.x * b.x)); }
uint16 F min(uint16 a, uint16 b) { uint16 r; EACH(16, a[i] < b[i] ? a[i] : b[i]) }
float16 F select(float16 a, float16 b, int16 c) { float16 r; EACH(16, c[i] < 0 ? b[i] : a[i]) }
uint16 F select(uint16 a, uint16 b, int16 c) { uint16 r; EACH(16, c[i] < 0 ? b[i] : a[i]) }
float16 F shuffle(float16 a, uint16 m) { float16 r; EACH(16, a[m[i] & 15]) }
ulong16 F shuffle(ulong16 a, uint16 m) { ulong16 r; EACH(16, a[m[i] & 15]) }
ulong16 F convert_ulong16(uint16 a) { ulong16 r; EACH(16, a[i]) }
uint16 F convert_uint16(ulong16 a) { uint16 r; EACH(16, (uint)a[i]) }
uint16 F convert_uint16(int16 a) { uint16 r; EACH(16, (uint)a[i]) }
ulong16 F shuffle(ulong16 a, ulong16 m) { ulong16 r; EACH(16, a[m[i] & 15]) }
