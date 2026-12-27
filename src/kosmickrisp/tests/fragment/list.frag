#version 460
#extension GL_ARB_fragment_shader_interlock : require
// Each triangle puts its number at the end of the pixel's list, plainly, and mixes it into a texel.
#ifdef SAMPLE
layout(sample_interlock_ordered) in;
#else
layout(pixel_interlock_ordered) in;
#endif
layout(location = 0) flat in uint number;
layout(set = 0, binding = 2, std430) coherent buffer List { uint l[]; };
layout(set = 0, binding = 3, r32ui) coherent uniform uimage2D t;
layout(location = 0) out vec4 c;
void main() {
   const ivec2 p = ivec2(gl_FragCoord.xy);
   const uint at = (p.y * 64 + p.x) * 48, k = (number * 13 + p.x * 5 + p.y) % 150;
   beginInvocationInterlockARB();
   const uint n = l[at], h = imageLoad(t, p).x;
   uint y = n;
   for (uint z = 0; z < k; z++) /* time for others to come in between */
      y = y * 1664525u + 1013904223u;
   if (n < 46) {
      l[at + 1 + n] = number + (y == 12345u ? 64u : 0u);
      l[at] = n + 1;
   }
   imageStore(t, p, uvec4(h * 31 + number + 1));
   endInvocationInterlockARB();
   c = vec4(1);
}
