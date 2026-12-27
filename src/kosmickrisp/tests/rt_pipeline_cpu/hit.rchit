#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer Out { uint o[]; };
layout(set = 0, binding = 2, rgba8) uniform writeonly image2D img;
struct P { uint a, b, c, depth; vec4 v; };
layout(location = 0) rayPayloadInEXT P p;
layout(shaderRecordEXT, std430) buffer Rec { uint r[]; };
hitAttributeEXT vec2 bc;
void main() { p.a = r[0] + gl_PrimitiveID; p.b = gl_InstanceCustomIndexEXT; p.c = gl_GeometryIndexEXT; p.v = vec4(gl_HitTEXT, bc, 0); }
