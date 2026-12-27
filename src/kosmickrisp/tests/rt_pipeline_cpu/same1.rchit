#version 460
#extension GL_EXT_ray_tracing : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) buffer Out { uint o[]; };
layout(set = 0, binding = 2, rgba8) uniform writeonly image2D img;
struct P { uint a, b, c, depth; vec4 v; };
layout(location = 0) rayPayloadInEXT P p;
layout(constant_id = 0) const uint S = 1u;
layout(shaderRecordEXT, std430) buffer Rec { uint r[]; };
void main() { p.a = (r[4] + gl_PrimitiveID) + 0u; p.b = 9 + S - S; }
