#version 460
// The application's own geometry shader: a strip of the triangle and its mirror image as the second one.
layout(triangles) in;
layout(triangle_strip, max_vertices = 6) out;
layout(location = 0) flat in uint number_in[];
layout(location = 1) in vec2 smooth_in[];
layout(location = 2) noperspective in float straight_in[];
layout(location = 0) flat out uint number;
layout(location = 1) out vec2 smooth_xy;
layout(location = 2) noperspective out float straight;
void main() {
   for (int i = 0; i < 3; i++) {
      gl_Position = gl_in[i].gl_Position;
      gl_PrimitiveID = gl_PrimitiveIDIn;
      number = number_in[i]; smooth_xy = smooth_in[i]; straight = straight_in[i];
      EmitVertex();
   }
   EndPrimitive();
}
