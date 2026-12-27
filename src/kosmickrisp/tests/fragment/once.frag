#version 460
// One more for every run of the shader that may write.
#ifdef EARLY
layout(early_fragment_tests) in;
#endif
layout(set = 0, binding = 1, std430) buffer Count { uint m[]; };
layout(set = 0, binding = 3, r32ui) uniform uimage2D t;
layout(location = 0) out vec4 c;
void main() {
   const ivec2 p = ivec2(gl_FragCoord.xy);
   atomicAdd(m[p.y * 64 + p.x], 1);
   imageAtomicAdd(t, p, 3);
   c = vec4(1);
}
