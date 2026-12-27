#version 460
// What each vertex was, for transform feedback.
layout(xfb_buffer = 0, xfb_stride = 4, xfb_offset = 0, location = 0) out uint at;
void main() {
   at = uint(gl_VertexIndex);
   gl_Position = vec4(1 / 256.0, 1 / 256.0, 0.5, 1); // the middle of a pixel of 256 by 256
   gl_PointSize = 1;
}
