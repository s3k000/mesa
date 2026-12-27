# Denormals

`denorm` runs one compute shader twice, with `DenormFlushToZero` and with
`DenormPreserve` for 32-bit floats: arithmetic, signs, subgroup operations and
an atomic add have to flush or keep, moved bits stay in both.

    glslang -V --target-env vulkan1.3 -DFLUSH denorm.comp -o denorm.flush.spv
    glslang -V --target-env vulkan1.3 denorm.comp -o denorm.keep.spv
    cc -std=c11 denorm.c -lvulkan -o denorm && ./denorm

Exit code 0 and `PASS`, 77 where the device has no such control, else 1.
