#!/bin/sh
# Usage: ./run.sh [direct|indirect|count|count-skip|task]
# SPDX-License-Identifier: MIT
set -eu
if [ "$#" -eq 0 ]; then
    set -- direct indirect count count-skip task
fi
for mode do
    case "$mode" in
        direct|indirect|count|count-skip|task) ;;
        *) echo "unknown case: $mode" >&2; exit 2 ;;
    esac
done
src=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kosm-mesh.XXXXXXXX")
tmp=$(cd "$tmp" && pwd)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra "$src/mesh.c" -lvulkan -o mesh
for shader in triangle.mesh triangle.frag emit.task payload.mesh; do
    glslangValidator --quiet -V --target-env vulkan1.2 "$src/$shader" -o "$shader.spv"
    spirv-val --target-env vulkan1.2 "$shader.spv"
done
passed=0
for mode do
    if ./mesh "$mode"; then
        echo "PASS: $mode"
        passed=$((passed + 1))
    else
        rc=$?
        if [ "$rc" -ne 77 ]; then
            echo "FAIL: $mode" >&2
            exit "$rc"
        fi
    fi
done
if [ "$passed" -eq 0 ]; then
    exit 77
fi
