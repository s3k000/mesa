# Ray tracing kernels on the CPU

`run.py` lets the driver make ray tracing pipelines, turns their kernels into functions for this CPU and runs them with stand-ins for Metal's
calls. It gives no work to a GPU. It needs a Mac, LLVM (`LLVM=/path/bin/`), glslang and the Vulkan headers.

It checks that launches end by themselves, long ones too, that they print the same whatever unwritten memory holds, that one without an end
reaches `KK_RT_MAX_STEPS` and says so, and that a pipeline has the same bytes in whatever order its shaders come. It says nothing about what
Metal's compiler or a GPU make of a kernel.

With a driver that has `KK_KOSM_RT_SPLIT` it also checks the kernels for one ray generation shader each against the kernel of all, that a grown pipeline
makes only the kernels that changed, and the step before a launch that chooses among them (`step.c`), on the code that the driver made for it.

With `KK_KOSM_RT_PARTS` in the driver, too, launches in parts have to print the same as the kernel of all. The hit kernels run here one behind the
other: that they need barriers between them on a GPU does not show. `ONLY=parts` runs only these.

`shape` can also submit what it records (`RECORD=1 SUBMIT=1`), for a helper that gives a GPU nothing.
