#!/bin/sh
# usage: build.sh GLSLANG VULKAN_HEADERS OUT [CC [FLAGS...]]    (unused_targets.c with its shaders; CC for Windows too)
set -e
g=$1 inc=$2 out=$3; shift 3; d=$(cd "$(dirname "$0")" && pwd); gen=$(dirname "$out")/gen; mkdir -p "$gen"
one() { "$g" -V --target-env vulkan1.3 "$d/$1" --vn "$2" -o "$gen/$2.h" >/dev/null || exit 1; }
one half.vert half_vert; one two.frag two_frag
"${@:-cc}" -std=c11 -O1 -g -Wall -I"$inc" -I"$gen" "$d/unused_targets.c" -o "$out"
