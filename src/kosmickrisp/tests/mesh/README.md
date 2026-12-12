# Headless mesh and task shader regression test

From this directory on Linux run

```sh
./run.sh
./run.sh count-skip task
```

Use a C11 compiler, Vulkan 1.3 headers and loader, glslangValidator
with GL_EXT_mesh_shader, and spirv-val. The runner compiles in a fresh
temporary directory. No display, installed game or Mesa build is needed.
Set VK_DRIVER_FILES to an absolute ICD manifest to restrict the device.
Otherwise each case uses the first device supporting its features.

Each case needs VK_EXT_mesh_shader, dynamic rendering, synchronization2,
a BGRA8 UNORM colour attachment with transfer support and coherent
host-visible readback memory. Indirect cases need multiDrawIndirect
and a limit of at least two draws. The count cases also need
drawIndirectCount. Only the task case requires taskShader.

| Case | Expected result |
| --- | --- |
| direct | A single mesh group draws one red triangle. |
| indirect | The GPU writes two padded commands at a nonzero offset. Only the second draws. |
| count | A count of two allows the second command to draw. |
| count-skip | A count of one leaves the entire target clear. |
| task | One task emits two mesh groups. Their payload selects green on the left and red on the right. |

The CPU computes the expected colour of all 256 × 256 pixel centres
from integer triangle coordinates. All four bytes must match. A failure
prints the first mismatch and the total count. Each case runs in a new
process with a five-second fence timeout.

Unsupported cases print SKIP. The runner exits 77 when all selected
cases skip, 0 when at least one ran and every executed case passed,
and nonzero on errors. A driver without mesh support cannot provide
a positive run. A software Vulkan device with the required features
can serve as a reference.
