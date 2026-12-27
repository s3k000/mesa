# Timestamps

`timestamps` writes them between 200 small dispatches, the last ones of a pool
of 10000: none, of the top of the pipe, and of all commands. They have to rise
with every dispatch. It prints what each run took.

    glslang -V --target-env vulkan1.3 timestamps.comp -o timestamps.comp.spv
    cc -std=c11 timestamps.c -lvulkan -o timestamps && ./timestamps
