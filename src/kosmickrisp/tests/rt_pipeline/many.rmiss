#version 460
#extension GL_EXT_ray_tracing : require

layout(constant_id = 0) const uint ID = 0u;
layout(constant_id = 1) const uint COUNT = 1u;
layout(constant_id = 2) const bool NESTED = false;
/* Other each time, so that no cache has the pipeline */
layout(constant_id = 3) const uint SALT = 0u;
layout(set = 0, binding = 0) uniform accelerationStructureEXT topLevelAS;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { uint words[]; } inBuf;

struct Many { uint value; uint left; };
layout(location = 0) rayPayloadInEXT Many p;
layout(location = 1) rayPayloadEXT Many next;

void main()
{
   /* Something of its own for each shader, not only a number */
   uint own = ID + SALT;
   for (uint i = 0u; i < 1u + ID % 3u; i++)
      own += inBuf.words[(ID + i) % 64u];
   if (NESTED && p.left > 0u) {
      next.value = 0u;
      next.left = p.left - 1u;
      traceRayEXT(topLevelAS, gl_RayFlagsNoneEXT, 0xFFu, 0u, 0u,
                  (ID + 1u) % COUNT, vec3(0.0), 0.0, vec3(0.0, 0.0, 1.0), 1.0, 1);
      own += 1000u * next.value;
   }
   p.value = own;
}
