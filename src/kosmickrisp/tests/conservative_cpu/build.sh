#!/bin/sh
# usage: build.sh CLANG OUT    (a clang that has OpenCL's headers, for this machine)
set -e
clang=$1 out=$2; d=$(cd "$(dirname "$0")" && pwd); src=$d/../../..; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
for f in "$d/../../libkk/kk_conservative.cl" "$d/builtins.cl" "$d/cases.cl"; do
	"$clang" -x cl -cl-std=CL2.0 -target "$("$clang" -dumpmachine)" -Xclang -finclude-default-header -ffp-contract=off -O2 \
		-Wno-psabi -I"$d/stub" -I"$src" -I"$d/../../libkk" -c "$f" -o "$t/$(basename "$f").o"
done
"$clang" -O2 -Wall "$d/run.c" "$t"/*.o -o "$out"
