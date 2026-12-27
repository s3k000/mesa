#version 460
// Vertex i is the middle of pixel i of 256 by 256; what is past them is outside.
void main() {
   const uint i = uint(gl_VertexIndex);
   gl_Position = i < 65536u ? vec4((vec2(i & 255u, i >> 8) + 0.5) / 128 - 1, 0.5, 1) : vec4(9, 9, 0.5, 1);
   gl_PointSize = 1;
}
