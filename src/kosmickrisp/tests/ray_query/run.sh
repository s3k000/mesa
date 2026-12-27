#!/bin/sh
# Usage: ./run.sh [case ...]
# SPDX-License-Identifier: MIT
set -eu

ALL_CASES="compute render-stages position-fetch sbt-directory copy-compact refit vertex-formats multi-queue cache-viewport fixed-texel"

if [ "$#" -eq 0 ]; then
    # shellcheck disable=SC2086
    set -- $ALL_CASES
fi

shaders_for_case() {
    case "$1" in
        compute|copy-compact|refit)
            echo "rq_compute.comp rq_posfetch.comp" ;;
        position-fetch|vertex-formats)
            echo "rq_posfetch.comp rq_frag.vert rq_frag.frag" ;;
        sbt-directory)
            echo "rq_compute.comp rq_array.comp rq_bda_as.comp rq_frag.vert rq_frag.frag" ;;
        render-stages)
            echo "rq_vert.vert rq_vert.frag rq_frag.vert rq_frag.frag rq_task.task rq_task.mesh rq_mesh_only.mesh rq_render.frag" ;;
        multi-queue)
            echo "rq_compute.comp rq_frag.vert rq_frag.frag" ;;
        cache-viewport)
            echo "rq_compute.comp rq_viewport.vert rq_viewport.frag" ;;
        fixed-texel)
            echo "rq_fixed_texel.comp" ;;
        *)
            echo "unknown case: $1" >&2
            exit 2 ;;
    esac
}

shaders=""
for mode do
    case_shaders=$(shaders_for_case "$mode")
    for s in $case_shaders; do
        case " $shaders " in
            *" $s "*) ;;
            *) shaders="$shaders $s" ;;
        esac
    done
done

compiler=""
if command -v glslangValidator >/dev/null 2>&1; then
    compiler="glslangValidator"
elif command -v glslc >/dev/null 2>&1; then
    compiler="glslc"
else
    echo "missing shader compiler: install glslangValidator or glslc" >&2
    exit 1
fi

have_spirv_val=0
if command -v spirv-val >/dev/null 2>&1; then
    have_spirv_val=1
fi

compile_shader() {
    shader=$1
    if [ "$compiler" = "glslangValidator" ]; then
        glslangValidator --quiet -V --target-env vulkan1.2 "$src/$shader" -o "$shader.spv"
    else
        stage=${shader##*.}
        glslc --target-env=vulkan1.2 --target-spv=spv1.5 -fshader-stage="$stage" \
            "$src/$shader" -o "$shader.spv"
    fi
    if [ "$have_spirv_val" -eq 1 ]; then
        spirv-val --target-env vulkan1.2 "$shader.spv"
    fi
}

src=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kosm-rq.XXXXXXXX")
tmp=$(cd "$tmp" && pwd)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

"${CC:-cc}" -std=c11 -O2 -Wall -Wextra "$src/ray_query.c" -lvulkan -lm -o ray_query

for shader in $shaders; do
    compile_shader "$shader"
done

passed=0
skipped=0
failed=0
for mode do
    set +e
    ./ray_query "$mode"
    rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
        echo "PASS: $mode"
        passed=$((passed + 1))
    elif [ "$rc" -eq 77 ]; then
        echo "SKIP: $mode"
        skipped=$((skipped + 1))
    else
        echo "FAIL: $mode (rc=$rc)" >&2
        failed=$((failed + 1))
    fi
done

echo "Summary: $passed passed, $skipped skipped, $failed failed"
if [ "$failed" -ne 0 ]; then
    exit 1
fi
if [ "$passed" -eq 0 ]; then
    exit 77
fi
