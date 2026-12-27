/* What kk_dgc.cl takes from Mesa's own, which wants its OpenCL target. */
#pragma once
typedef uint uint32_t;
typedef ushort uint16_t;
typedef uchar uint8_t;
typedef ulong uint64_t;
#define DEVICE(type_) global type_ *
#define KERNEL(x) kernel void
extern uint group, thread, part;
#define cl_global_id ((uint3)(thread, 0, 0))
#define cl_group_id  ((uint3)(group, 0, 0))
#define cl_local_id  ((uint3)(part, 0, 0))
