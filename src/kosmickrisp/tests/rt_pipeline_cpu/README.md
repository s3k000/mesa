# Ray tracing kernels on the CPU

`run.py` lets the driver make ray tracing pipelines, turns their kernels into functions for this CPU and runs them with stand-ins for Metal's
calls. It gives no work to a GPU. It needs a Mac, LLVM (`LLVM=/path/bin/`), glslang and the Vulkan headers.

It checks that launches end by themselves, long ones too, that they print the same whatever unwritten memory holds, that one without an end
reaches `KK_RT_MAX_STEPS` and says so, and that a pipeline has the same bytes in whatever order its shaders come. It says nothing about what
Metal's compiler or a GPU make of a kernel.

With a driver that has `KK_KOSM_RT_SPLIT` it also checks the kernels for one ray generation shader each: against the kernel of all, on a record that
names another shader, where nothing may run, and that a grown pipeline makes only the kernels that changed. The choice of a kernel at submission is in
`tests/rt_table_cpu`.
