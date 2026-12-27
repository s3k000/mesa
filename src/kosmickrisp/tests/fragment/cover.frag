#version 460
// The coverage that Vulkan gives a shader with early tests: that before them.
layout(early_fragment_tests) in;
layout(location = 0) out vec4 c;
layout(set = 0, binding = 1, std430) buffer Count { uint m[]; };
void main() {
   atomicOr(m[uint(gl_FragCoord.y) * 64 + uint(gl_FragCoord.x)], uint(gl_SampleMaskIn[0]));
   c = vec4(1);
}
