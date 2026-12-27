#version 460
layout(push_constant) uniform K { uint value; };
layout(location = 0) out uint o;
void main() { o = value; }
