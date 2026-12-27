#!/bin/sh
# Usage: ./run.sh [--check-kill-switch] [case ...]
# SPDX-License-Identifier: MIT
set -eu

ALL_CASES="raygen-miss triangle-hit sbt-records anyhit procedural-aabb callable recursion indirect shaders-from-lib as-serialize watertightness incoming-flags limits many"

check_kill_switch=0
cases=""
for arg do
    if [ "$arg" = "--check-kill-switch" ]; then
        check_kill_switch=1
    else
        cases="$cases $arg"
    fi
done

if [ -z "$cases" ] && [ "$check_kill_switch" -eq 0 ]; then
    cases="$ALL_CASES"
fi

shaders_for_case() {
    case "$1" in
        raygen-miss)
            echo "miss_test.rgen miss_test.rmiss" ;;
        triangle-hit)
            echo "tri_hit.rgen tri_hit.rmiss tri_hit.rchit" ;;
        sbt-records)
            echo "sbt_rec.rgen sbt_rec_alt.rgen sbt_rec.rmiss sbt_rec.rchit" ;;
        anyhit)
            echo "anyhit.rgen anyhit.rmiss anyhit.rchit anyhit.rahit" ;;
        procedural-aabb)
            echo "proc_aabb.rgen proc_aabb.rmiss proc_aabb.rint proc_aabb.rahit proc_aabb.rchit" ;;
        callable)
            echo "callable.rgen callable_add.rcall callable_mul.rcall" ;;
        recursion)
            echo "recursion.rgen recursion.rmiss recursion.rchit" ;;
        indirect)
            echo "indirect.rgen indirect.rmiss indirect.rchit" ;;
        shaders-from-lib)
            echo "tri_hit.rgen tri_hit.rmiss tri_hit.rchit" ;;
        as-serialize)
            echo "tri_hit.rgen tri_hit.rmiss tri_hit.rchit" ;;
        watertightness)
            echo "watertight.rgen watertight.rmiss watertight.rchit watertight.rahit" ;;
        many)
            echo "many.rgen many.rmiss proc_aabb.rgen proc_aabb.rint proc_aabb.rahit proc_aabb.rchit" ;;
        limits)
            echo "limit_deep.rgen limit_deep.rmiss limit_narrow.rgen watertight.rgen watertight.rmiss ignore_all.rahit" ;;
        incoming-flags)
            echo "inc_flags.rgen inc_flags.rmiss inc_flags.rchit inc_flags.rahit" ;;
        *)
            echo "unknown case: $1" >&2
            exit 2 ;;
    esac
}

shaders=""
for mode in $cases; do
    case_shaders=$(shaders_for_case "$mode")
    for s in $case_shaders; do
        case " $shaders " in
            *" $s "*) ;;
            *) shaders="$shaders $s" ;;
        esac
    done
done

compiler=""
if [ -n "$shaders" ]; then
    if command -v glslangValidator >/dev/null 2>&1; then
        compiler="glslangValidator"
    elif command -v glslc >/dev/null 2>&1; then
        compiler="glslc"
    else
        echo "missing shader compiler: install glslangValidator or glslc" >&2
        exit 1
    fi
fi

have_spirv_val=0
if command -v spirv-val >/dev/null 2>&1; then
    have_spirv_val=1
fi

compile_shader() {
    shader=$1
    if [ "$compiler" = "glslangValidator" ]; then
        glslangValidator --quiet -V --target-env vulkan1.3 "$src/$shader" -o "$shader.spv"
    else
        stage=${shader##*.}
        glslc --target-env=vulkan1.3 --target-spv=spv1.6 -fshader-stage="$stage" \
            "$src/$shader" -o "$shader.spv"
    fi
    if [ "$have_spirv_val" -eq 1 ]; then
        spirv-val --target-env vulkan1.3 "$shader.spv"
    fi
}

src=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kosm-rt-pipe.XXXXXXXX")
tmp=$(cd "$tmp" && pwd)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

"${CC:-cc}" -std=c11 -O2 -Wall -Wextra "$src/rt_pipeline.c" -lvulkan -lm -o rt_pipeline

for shader in $shaders; do
    compile_shader "$shader"
done

passed=0
skipped=0
failed=0

if [ "$check_kill_switch" -eq 1 ]; then
    set +e
    env -u KK_KOSM_RAY_QUERY KK_KOSM_RT_PIPELINE=0 ./rt_pipeline --check-kill-switch
    rc_off=$?
    env -u KK_KOSM_RT_PIPELINE KK_KOSM_RAY_QUERY=0 ./rt_pipeline --check-kill-switch
    rc_rq_off=$?
    env -u KK_KOSM_RT_PIPELINE -u KK_KOSM_RAY_QUERY ./rt_pipeline --check-default-on
    rc_on=$?
    set -e
    if [ "$rc_off" -eq 0 ] && [ "$rc_rq_off" -eq 0 ] && [ "$rc_on" -eq 0 ]; then
        echo "PASS: kill-switch"
        passed=$((passed + 1))
    elif { [ "$rc_off" -ne 0 ] && [ "$rc_off" -ne 77 ]; } ||
         { [ "$rc_rq_off" -ne 0 ] && [ "$rc_rq_off" -ne 77 ]; } ||
         { [ "$rc_on" -ne 0 ] && [ "$rc_on" -ne 77 ]; }; then
        echo "FAIL: kill-switch (rc_off=$rc_off rc_rq_off=$rc_rq_off rc_on=$rc_on)" >&2
        failed=$((failed + 1))
    else
        echo "SKIP: kill-switch"
        skipped=$((skipped + 1))
    fi
fi

for mode in $cases; do
    set +e
    ./rt_pipeline "$mode"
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
