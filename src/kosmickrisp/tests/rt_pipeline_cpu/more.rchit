#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer Out { uint o[]; };
layout(set = 0, binding = 2, rgba8) uniform writeonly image2D img;
struct P { uint a, b, c, depth; vec4 v; };
layout(location = 0) rayPayloadInEXT P p;
layout(location = 1) rayPayloadEXT P q;
layout(shaderRecordEXT, std430) buffer Rec { uint r[]; };
void main() { uint mine = r[0] + gl_PrimitiveID; float t = gl_HitTEXT; q = P(5, 5, 5, p.depth + 1, vec4(0)); if (p.depth < 2) traceRayEXT(tlas, 0u, 0xff, 0, 1, 0, gl_WorldRayOriginEXT + vec3(0, 0, t + 0.01), 0.001, vec3(0, 0, 1), 100.0, 1); p.a = mine + q.a * 3; p.b = q.b + gl_InstanceID; p.c = q.c + 1; p.v = q.v + t; }
