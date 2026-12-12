# Vulkan 64-bit atomic readback

Build this standalone test with a C11 compiler, Vulkan 1.2 headers and loader,
and glslang. Run the following commands in this directory. The generated
shader headers and executable go into a temporary directory.

```sh
out=$(mktemp -d)
glslang -V --target-env vulkan1.2 -DSHARED --vn shared_spv -o "$out/shared.h" atomic64.comp
glslang -V --target-env vulkan1.2 --vn buffer_spv -o "$out/buffer.h" atomic64.comp
cc -std=c11 -O2 -Wall -Wextra -I"$out" atomic64.c -lvulkan -o "$out/atomic64"
"$out/atomic64" shared
"$out/atomic64" buffer
```

Each invocation selects the first Vulkan physical device. To choose a specific
driver, set `VK_DRIVER_FILES` to its ICD manifest before running the executable.
Both modes require Vulkan 1.2, shaderInt64, bufferDeviceAddress, a compute
queue and host-visible coherent buffer memory. The shader receives device
addresses through push constants and uses no descriptor sets.

- `shared` requires shaderSharedInt64Atomics and 32 KiB of workgroup memory.
  Each of four 8 × 8 workgroups fills its own 32 KiB allocation up to the
  last word and copies the final values out after a workgroup barrier.
- `buffer` requires shaderBufferInt64Atomics. The same four workgroups
  contend on one set of counters. Two device addresses, offset by eight
  bytes, reach the same counter through different array indices.

The test checks the old values of two counters under divergent loops,
a carry across bit 31, one successful compare-and-swap per target, the
following atomic loads, signed minima and untouched output slots. A third
counter adds varying 64-bit steps. Every step is 1 modulo 1024, so the low
ten bits of each old value reveal its position in the actual order. The
host replays the steps in that order and checks all 64 bits and the final
sum. No particular subgroup width or invocation order is required.

Exit 0 means the selected case passed. Exit 77 means a prerequisite is
unavailable. The program returns 1 for Vulkan or readback failures and
2 for invalid arguments. The fence wait is limited to five seconds.
