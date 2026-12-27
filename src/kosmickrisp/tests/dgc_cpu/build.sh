#!/bin/sh
# usage: build.sh CLANG OUT MESA_BUILD VULKAN_INCLUDE    (a clang that has OpenCL's headers, for this machine;
# a build folder of Mesa, for the headers it makes)
set -e
clang=$1 out=$2 build=$3 vk=$4; d=$(cd "$(dirname "$0")" && pwd); src=$d/../../..; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
"$clang" -x cl -cl-std=CL2.0 -target "$("$clang" -dumpmachine)" -Xclang -finclude-default-header -D__OPENCL_VERSION__=200 -O2 \
	-I"$d/stub" -c "$d/cases.cl" -o "$t/cases.o"
"$clang" -std=gnu11 -O2 -Wall ${SAN:-} -DHAVE_PTHREAD -DHAVE_STRUCT_TIMESPEC -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0 \
	-I"$src" -I"$src/../include" -I"$src/vulkan/runtime" -I"$src/vulkan/util" -I"$build/src" -I"$build/src/vulkan/util" -I"$build/src/vulkan/runtime" -I"$vk" \
	"$d/run.c" "$t/cases.o" -lpthread -o "$out"
