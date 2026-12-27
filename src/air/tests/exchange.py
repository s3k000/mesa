#!/usr/bin/env python3
"""Copyright 2026 Guesthouse contributors
SPDX-License-Identifier: MIT

exchange.py GLSLANG AIR_ORACLE CC: imageAtomicCompSwap in the Metal source of nir_to_msl, run on the CPU.

Metal's exchange on a texture is the weak one, and it may compare all four channels of a texel, of which a texture with one has 0, 0 and 1 for the others. The
stand-in does both, and only the first channel in turn, and fails now and then for no reason. The statement is taken from the source as it stands."""
import re
import subprocess
import sys
import tempfile

SHADER = '''#version 460
layout(local_size_x = 8) in;
layout(set = 0, binding = 0, r32ui) uniform uimage2D a;
layout(set = 0, binding = 1, r32ui) uniform uimage3D b;
layout(set = 0, binding = 2, std430) buffer O { uint o[]; };
void main() {
   uint i = gl_LocalInvocationID.x;
   o[i] = imageAtomicCompSwap(a, ivec2(i, 1), o[100 + i], o[200 + i]);
   o[8 + i] = imageAtomicCompSwap(b, ivec3(i, 1, 2), o[100 + i], o[200 + i]);
}
'''
MOCK = '''
#include <stdio.h>
#include <string.h>
typedef unsigned uint;
struct uint4 { uint x, y, z, w; uint4(uint v) : x(v), y(v), z(v), w(v) {} uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {} };
static uint texel, whole, never, could, calls;
struct { bool atomic_compare_exchange_weak(int, uint4 *want, uint4 value) {
   const uint4 is(texel, 0, 0, 1);
   calls++;
   if (!memcmp(want, &is, whole ? 16 : 4) && !never && ++could % 3) { texel = value.x; return true; }
   *want = is;
   return false; } } image;
EXCHANGE
int main() {
   int bad = 0;
   for (whole = 0; whole < 2; whole++)
      for (uint i = 0; i < 99; i++) {
         texel = 507; bad += exchange(507, 60 + i) != 507 || texel != 60 + i;
         texel = 507; bad += exchange(508, 60) != 507 || texel != 507;
      }
   never = 1; calls = 0; texel = 507; bad += exchange(507, 60) != 507 || calls > 1000;
   printf("%d wrong\\n", bad);
   return bad != 0; }
'''
glslang, oracle, cc = sys.argv[1:4]
with tempfile.TemporaryDirectory() as d:
    open(d + '/x.comp', 'w').write(SHADER)
    subprocess.run([glslang, '-V', '--target-env', 'vulkan1.3', d + '/x.comp', '-o', d + '/x.spv'], check=True, stdout=subprocess.DEVNULL)
    source = subprocess.run([oracle, '--stage', 'comp', d + '/x.spv'], check=True, capture_output=True, text=True).stdout
    lines = [l for l in source.splitlines() if 'atomic_compare_exchange_weak' in l]
    if len(lines) != 2:
        sys.exit('no two exchanges in the source:\n' + source)
    for line in lines:
        texture, value = re.search(r'(t\d+)\.atomic_compare_exchange_weak\([^,]*, &\w+, (t\d+)\)', line).groups()
        wanted = re.search(r'uint4 ta\d+ = (?:uint4\()?(t\d+)', line)[1]
        result = re.search(r'uint (t\d+) = ta\d+\.x;', line)[1]
        line = re.sub(r'(atomic_compare_exchange_weak\()[^,]*', r'\g<1>0', line).replace(texture + '.', 'image.')
        body = 'static uint exchange(uint %s, uint %s) {\n%s\n   return %s; }' % (wanted, value, line, result)
        open(d + '/run.cpp', 'w').write(MOCK.replace('EXCHANGE', body))
        subprocess.run([cc, '-w', '-x', 'c++', '-std=c++14', d + '/run.cpp', '-o', d + '/run'], check=True)
        r = subprocess.run([d + '/run'], capture_output=True, text=True, timeout=20)
        print(r.stdout.strip() + ': ' + line.strip())
        if r.returncode:
            sys.exit(1)
