#!/bin/sh
# usage: build.sh GLSLANG VULKAN_HEADERS OUT [CC [FLAGS...]]    (fragment.c with its shaders; CC for Windows too)
set -e
g=$1 inc=$2 out=$3; shift 3; d=$(cd "$(dirname "$0")" && pwd); mkdir -p "$(dirname "$out")/gen"; gen=$(dirname "$out")/gen
one() { "$g" -V --target-env vulkan1.3 $3 "$d/$1" --vn "$2" -o "$gen/$2.h" >/dev/null || exit 1; }
one tri.vert tri_vert; one mask.frag mask_frag; one plain.frag plain_frag
one list.frag list_pixel_frag; one list.frag list_sample_frag -DSAMPLE
one touch.vert touch_vert; one touch.frag touch_frag; one pass.geom pass_geom
one loops.frag loops_sum_frag -DSUM; one loops.frag loops_up_to_frag -DUP_TO; one loops.frag loops_lock_frag -DLOCK; one cover.frag cover_frag
one once.frag once_frag; one once.frag once_early_frag -DEARLY
"${@:-cc}" -std=c11 -O1 -g -Wall -I"$inc" -I"$gen" "$d/fragment.c" -o "$out"
