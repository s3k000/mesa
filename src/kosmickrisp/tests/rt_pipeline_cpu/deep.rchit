#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer Out { uint o[]; };
layout(set = 0, binding = 2, rgba8) uniform writeonly image2D img;
struct P { uint a, b, c, depth; vec4 v; };
layout(location = 0) rayPayloadInEXT P p;
layout(location = 1) rayPayloadEXT P q;
void main() { uint mine = gl_PrimitiveID; q = P(0, 0, 0, p.depth + 1, vec4(0)); if (p.depth < 30) traceRayEXT(tlas, 0u, 0xff, 0, 1, 0, gl_WorldRayOriginEXT + vec3(0, 0, gl_HitTEXT + 0.01), 0.001, vec3(0, 0, 1), 100.0, 1); p.a = mine + q.a * 3; p.b = q.b + 1; p.c = max(p.depth, q.c); }
