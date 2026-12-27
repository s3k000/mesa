#version 460
#extension GL_ARB_sparse_texture2 : require
#extension GL_ARB_sparse_texture_clamp : require
// The texel of a sparse image under each pixel, by a sampled read with derivatives and a least level, and its code.
layout(set = 0, binding = 4) uniform usampler2DArray t;
layout(push_constant) uniform P { uvec2 tiles, tile, size; uint level, layer, off, write; };
layout(location = 0) out uvec4 c;
void main() {
   uvec4 a, b;
   const vec3 uv = vec3(gl_FragCoord.xy / vec2(size), layer);
   const int k = sparseTextureClampARB(t, uv, float(level), a), l = sparseTextureARB(t, uv, b);
   c = uvec4(a.x << 8 | (a == b ? 4 : 0) | (sparseTexelsResidentARB(k) ? 1 : 0) | (sparseTexelsResidentARB(l) ? 2 : 0));
}
