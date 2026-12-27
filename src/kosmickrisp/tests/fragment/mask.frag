#version 460
// Which samples of each pixel each triangle covers. The colour says that there was one.
layout(location = 0) flat in uint number;
layout(set = 0, binding = 1, std430) buffer Mask { uint m[]; };
layout(location = 0) out vec4 c;
void main() {
   atomicOr(m[(uint(gl_FragCoord.y) * 64 + uint(gl_FragCoord.x)) * 32 + number], uint(gl_SampleMaskIn[0]));
   c = vec4(1);
}
