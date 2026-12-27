# Long texel buffer views

`texel_buffer` makes views of the largest buffer the device offers (at most a
little over 4 GiB), in formats of one to four components, at its start and one
texel on. A compute shader reads the size, the last element and the one past
it. Metal's textures end at 2^28 texels, so most views are cut: the size has
to be that of whole elements, and the last one has to be right.

    glslang -V --target-env vulkan1.3 texel_buffer.comp -o texel_buffer.comp.spv
    cc -std=c11 texel_buffer.c -lvulkan -o texel_buffer && ./texel_buffer

Exit code 0 and `PASS`, 77 if the memory is not to be had, else 1.
