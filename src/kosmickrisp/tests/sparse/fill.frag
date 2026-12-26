#version 460
layout(location = 0) out uvec4 c;
layout(push_constant) uniform P { uvec2 tiles, tile, size; uint level, layer, off, write; };
void main() { uvec2 t = uvec2(gl_FragCoord.xy) / tile; c = uvec4(5000 + t.y * tiles.x + t.x); }
