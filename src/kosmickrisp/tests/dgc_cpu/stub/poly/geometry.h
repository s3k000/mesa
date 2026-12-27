/* The heap alone, as poly/geometry.h has it. */
#pragma once
struct poly_heap {
   global uchar *base;
   uint bottom, size;
};
