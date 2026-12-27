#version 460
// Triangles from a buffer; each knows its number.
layout(set = 0, binding = 0, std430) readonly buffer In { vec4 p[]; };
layout(location = 0) flat out uint number;
void main() { gl_Position = p[gl_VertexIndex]; number = gl_VertexIndex / 3; }
