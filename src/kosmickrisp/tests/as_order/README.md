# Acceleration structures out of order

`as_order` records commands on acceleration structures in another order than
they run in, on two threads, and once for several submissions, and checks with
an inline ray query what is there in the end. It passes for vkd3d-proton by its
engine name, so the driver places structures by address; `plain-` before a case
leaves that out.

| Case | What it does |
|---|---|
| `compact-update` | compacts both levels and updates them in place |
| `reversed` | records trace, deserialize, buffer copy, serialize, update from another, clone and queries before the build |
| `again` | runs the same clone, query and trace after builds of 1, 10, 100 and 1000 instances |
| `threads` | two threads record builds of either level at one address, 200 times |
| `alternate` | 70000 builds of either level in turn at one address |
| `max-vertex` | a triangle at the end of a buffer with `maxVertex` one too many, and other buffers around |
| `size` | the size told of structures of 1000, 1100 and 10 instances at one address, and of their clones |

    glslang -V --target-env vulkan1.3 as_order.comp -o as_order.comp.spv
    cc -std=c11 as_order.c -lvulkan -lpthread -o as_order
    ./as_order reversed

Exit code 0 and `PASS`, or 1 and the first thing that was wrong.
