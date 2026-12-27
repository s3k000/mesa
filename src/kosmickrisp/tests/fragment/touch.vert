#version 460
// As tri.vert, with varyings of every kind: affine in clip space, so that their planes are known.
layout(set = 0, binding = 0, std430) readonly buffer In { vec4 p[]; };
layout(location = 0) flat out uint number;
layout(location = 1) out vec2 smooth_xy;
layout(location = 2) noperspective out float straight;
void main() {
   const vec4 v = p[gl_VertexIndex];
   gl_Position = v;
   number = gl_VertexIndex / 3;
   smooth_xy = vec2(v.x * 0.5 + v.w, v.y - v.w * 2);
   straight = v.w > 0 ? v.x / v.w : 0;
}
