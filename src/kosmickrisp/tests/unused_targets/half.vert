#version 460
// The left half of the target or the right one, at depth 0.5.
layout(push_constant) uniform K { uint at, right; };
void main() {
   const vec2 p = vec2(gl_VertexIndex >> 1 & 1, gl_VertexIndex & 1);
   gl_Position = vec4(p.x - (right != 0 ? 0 : 1), p.y * 2 - 1, 0.5, 1);
}
