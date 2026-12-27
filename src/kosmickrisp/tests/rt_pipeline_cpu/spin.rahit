#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer Out { uint o[]; };
layout(set = 0, binding = 2, rgba8) uniform writeonly image2D img;
struct P { uint a, b, c, depth; vec4 v; };
layout(location = 0) rayPayloadInEXT P p;
void main() { uint n = gl_PrimitiveID; while (o[4000] == 0) { n = n * 3 + 1; o[1000 + gl_LaunchIDEXT.x] = n | 1; } p.a = 9; }
