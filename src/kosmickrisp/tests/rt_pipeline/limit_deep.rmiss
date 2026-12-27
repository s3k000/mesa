#version 460
#extension GL_EXT_ray_tracing : require

/* Keeps 17 KiB over a trace: 31 of these are more than half a MiB for each
 * thread. Every level adds one, and one more if what it kept is unharmed. */
layout(set = 0, binding = 0) uniform accelerationStructureEXT topLevelAS;

struct Deep { uint left; uint sum; };
layout(location = 0) rayPayloadInEXT Deep p;
layout(location = 1) rayPayloadEXT Deep next;

void main()
{
   uint kept[4352];
   uint seed = p.left * 7919u + gl_LaunchIDEXT.x;
   for (uint i = 0u; i < 4352u; i++)
      kept[i] = seed + i;

   uint below = 0u;
   if (p.left > 0u) {
      next.left = p.left - 1u;
      next.sum = 0u;
      traceRayEXT(topLevelAS, gl_RayFlagsNoneEXT, 0xFFu, 0u, 0u, 0u, vec3(0.0),
                  0.0, vec3(0.0, 0.0, 1.0), 1.0, 1);
      below = next.sum;
   }
   uint good = 0u;
   for (uint i = 0u; i < 4352u; i++)
      good += kept[(i * 17u + p.left) % 4352u] ==
              seed + (i * 17u + p.left) % 4352u ? 1u : 0u;
   p.sum = below + 1u + (good == 4352u ? 1u : 0u);
}
