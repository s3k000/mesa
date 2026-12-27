#version 460
// Writes two targets, there or not, and counts what is drawn.
layout(early_fragment_tests) in;
layout(push_constant) uniform K { uint at, right; };
layout(set = 0, binding = 0, std430) buffer N { uint n[]; };
layout(location = 0) out vec4 a;
layout(location = 1) out uint b;
void main() {
   atomicAdd(n[at * 2 + right], 1);
   a = vec4(51, 102, 153, 204) / 255;
   b = 7;
}
