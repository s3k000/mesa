#version 460
// Loops that a program may have round its writes. Each ends by itself for an invocation that takes part, and after
// LAST rounds whatever comes: then the colour is red.
#define LAST 6000
layout(location = 0) out vec4 c;
layout(set = 0, binding = 1, std430) readonly buffer Mask { uint m[]; }; /* not coherent: no loop waits for it */
layout(set = 0, binding = 2, std430) coherent buffer List { uint o[]; };
void main() {
   const uint at = (uint(gl_FragCoord.y) * 64 + uint(gl_FragCoord.x)) * 48;
   bool all_ended = true;
   uint n = 0;
#ifdef SUM
   /* a sum of floats, tried until no one was in between */
   for (; n < LAST; n++) {
      const uint was = o[at];
      if (atomicCompSwap(o[at], was, floatBitsToUint(uintBitsToFloat(was) + 1.0)) == was) break;
   }
   all_ended = all_ended && n < LAST;
   atomicAdd(o[at + 1], 1); /* how often in all */
#endif
#ifdef UP_TO
   atomicAdd(o[at + 1], 1);
   /* up to a number that others count too */
   for (n = 0; n < LAST && atomicAdd(o[at + 2], 1) < 50; n++);
   all_ended = all_ended && n < LAST;
#endif
#ifdef LOCK
   atomicAdd(o[at + 1], 1);
   /* a lock, with a sum behind it that is no atomic; no other triangle is there at the same time, as two in one
    * SIMD group could wait for each other on any GPU */
   for (n = 0; n < LAST && atomicExchange(o[at + 3], 1) != 0; n++);
   all_ended = all_ended && n < LAST;
   o[at + 4] = o[at + 4] + 1;
   memoryBarrierBuffer();
   atomicExchange(o[at + 3], 0);
#endif
#ifdef SUM
   /* what an atomic says as an index and as a bound */
   const uint i = atomicAdd(o[at + 5], 1);
   uint sum = 0;
   for (n = 0; n < i && n < LAST; n++) sum += m[n & 7];
#else
   const uint sum = 0;
#endif
   c = vec4(all_ended ? 0 : 1, sum == 0xffffffffu ? 1 : 0, 0, 1);
}
