#!/bin/sh
# usage: build.sh GLSLANG VULKAN_HEADERS OUT [CC [FLAGS...]]    (sparse.c with its shaders; CC for Windows too)
set -e
g=$1 inc=$2 out=$3; shift 3; d=$(cd "$(dirname "$0")" && pwd); mkdir -p "$(dirname "$out")/gen"; gen=$(dirname "$out")/gen
for s in buffer.comp image_uint.comp image_float.comp fill.vert fill.frag feedback.frag odd_texel.comp odd_r64.comp; do
	"$g" -V --target-env vulkan1.3 "$d/$s" --vn "$(echo $s | tr . _)" -o "$gen/$(echo $s | tr . _).h" >/dev/null || exit 1
done
for s in border cube; do
	"$g" -V --target-env vulkan1.3 "-D$(echo $s | tr a-z A-Z)" "$d/odd_image.comp" --vn odd_${s}_comp -o "$gen/odd_${s}_comp.h" >/dev/null || exit 1
done
"${@:-cc}" -std=c11 -O1 -g -Wall -I"$inc" -I"$gen" "$d/sparse.c" -o "$out"
