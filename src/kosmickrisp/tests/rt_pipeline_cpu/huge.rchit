#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer Out { uint o[]; };
layout(set = 0, binding = 2, rgba8) uniform writeonly image2D img;
struct P { uint a, b, c, depth; vec4 v; };
layout(location = 0) rayPayloadInEXT P p;
void main() { uint v[40000]; for (uint k = 0; k < 40000; k++) v[k] = k * gl_PrimitiveID; p.a = v[p.b % 40000] + v[(p.b * 7) % 40000]; }
