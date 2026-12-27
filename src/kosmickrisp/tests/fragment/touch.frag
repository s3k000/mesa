#version 460
// Every fragment counts, and leaves what it was given: a pixel a layer of 6 words for each triangle.
layout(location = 0) flat in uint number;
layout(location = 1) in vec2 smooth_xy;
layout(location = 2) noperspective in float straight;
layout(set = 0, binding = 2, std430) buffer Out { uint o[]; };
layout(location = 0) out vec4 c;
void main() {
   const uint at = ((uint(gl_FragCoord.y) * 64 + uint(gl_FragCoord.x)) * 8 + number) * 6;
   atomicAdd(o[at], (gl_FrontFacing ? 1 : 65536) + (bitCount(gl_SampleMaskIn[0]) << 8)); /* and the samples covered */
   o[at + 1] = floatBitsToUint(smooth_xy.x);
   o[at + 2] = floatBitsToUint(smooth_xy.y);
   o[at + 3] = floatBitsToUint(straight);
   o[at + 4] = floatBitsToUint(gl_FragCoord.z);
   o[at + 5] = floatBitsToUint(gl_FragCoord.w) ^ uint(gl_PrimitiveID != number);
   c = vec4(1);
}
