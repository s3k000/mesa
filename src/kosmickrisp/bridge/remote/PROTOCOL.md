# Kosmodrom

Kosmodrom carries Vulkan from a Linux guest to the Mac's GPU. In the guest, KosmicKrisp (Vulkan in
Mesa) calls about 200 functions at its Metal seam (`bridge/mtl_*.h`); `bridge/pvg/` turns them into
Apple's ParavirtualizedGraphics wire, which Apple's GPU task on the Mac decodes again for Metal.
Kosmodrom (`bridge/remote/`) instead writes them, folded and compact, as records into memory the guest
shares with the Mac's helper process: command streams and a ring in guest RAM, plus a doorbell. The
helper (`libkosm_host`, built from `bridge/remote/host/` and this tree's own `bridge/*.m`) replays
them on Metal 4. Apple's ParavirtualizedGraphics stays for the display of a guest that still uses it;
since 1.9 a guest whose kernel sends its surfaces itself needs none of it (sections 7 and 10).

Version 1.12 (`KOSM_VERSION` in `kosm_protocol.h`). That header holds the shared constants, pages and
kernel-ring records, and includes `kosm_records.h` (context-ring and stream records) outside kernel
builds; this file holds the rules.
A change to a final record layout is a major version step; a new record, or a planned record made
final, a minor one. The code prefix is `kosm`; the magic `KOSM_MAGIC` still spells "KKR1", from the
protocol's working name.

## Version history

### Host-memory PCI BAR 2 window (`KOSM_FEATURE_HOSTMEM_BAR`)

The optional `KOSM_FEATURE_HOSTMEM_BAR` (bit 24) advertises that `KOSM_REGION_WINDOW`
regions may be backed by a PCI BAR 2 host-memory window (`kosm_device_page.hostmem_bytes`
on line 2, offset 280, carved from `pad2`, preserving all existing offsets and
`sizeof(struct kosm_device_page)`).

When the host helper starts with a nonzero `hostmem_bytes` configuration, it sets
`KOSM_FEATURE_HOSTMEM_BAR` in `caps.features` and publishes `hostmem_bytes` in the
device page. The guest kernel allocates 2 MiB slabs out of BAR 2 for `>= 2 MiB` data
regions, emits `K_REGION_NEW` with `kind = KOSM_REGION_WINDOW` and `where` equal to
the byte offset in BAR 2, maps the BAR 2 PFNs Normal WB Cacheable to userspace, and
triggers host discard via BAR 4 page 1 registers (`DISCARD_OFF` at 0x38, `DISCARD_LEN`
at 0x40) after both all guest VMAs and host `free_done`/`closed` have retired. The
guest ICD tells a host-visible Vulkan heap of at least `hostmem_bytes`, within the Mac's
working set; the window never lowers what the guest's own memory gives, since regions beyond
it, and all regions of a kernel driver that does not know it, are the guest's pages. For the
same reason the budget (`VK_EXT_memory_budget`) does not count on the window: the kernel driver
may not use it, and has no call that says how much of it is free. The budget is never more than
the process holds and the Mac's working set has room for.

### Control-plane IRQ coalescing (`KOSM_FEATURE_IRQ_ARMED`)

The optional `KOSM_FEATURE_IRQ_ARMED` (bit 22) enables self-negotiating
coalescing of MSI vector 2 interrupts through `kosm_kernel_block.irq_state`
(line 0, offset 16, carved from `pad0`, preserving all existing offsets and
`sizeof(struct kosm_kernel_block)`).

`irq_state` uses three states:

- `KOSM_IRQ_LEGACY` (`0`): default on zero-initialized kernel blocks and older
  guests; the helper always raises vector 2 unconditionally.
- `KOSM_IRQ_ARMED` (`1`): the guest is ready to receive vector 2; the helper
  atomically compares-and-exchanges `1 -> 2` and raises vector 2 once.
- `KOSM_IRQ_FIRED` (`2`): vector 2 is already in flight or being serviced; the
  helper suppresses further vector 2 raises until the guest re-arms.

A guest that observes `KOSM_FEATURE_IRQ_ARMED` sets `irq_state = KOSM_IRQ_ARMED`
with release semantics and a full memory barrier after setup (and after restart
after clearing `gone`) and at the start of its vector 2 interrupt handler,
before reading `shown_seq`, `modes_seq`, surface `free_done`, reap counters,
`ctx_wait[]`, `completed[]`, `events_seq`, `values_seq`, `consumed`,
`compl_head`, or `state`. The helper issues a sequentially consistent fence
after publishing state and before loading or CASing `irq_state`, guaranteeing
zero lost wakeups by Dekker's protocol.

### Direct cross-context GPU-wait (`KOSM_FEATURE_QUEUE_WAIT_CTX`)

The optional `KOSM_FEATURE_QUEUE_WAIT_CTX` (bit 21) adds context-ring record
`KOSM_OP_QUEUE_WAIT_CTX` (0x1b, 7 words, `struct kosm_queue_wait_ctx`, 28 bytes,
4-byte aligned, `arg` = consumer queue index). It orders a consumer queue's
subsequent Metal commits directly after a producer context/queue's
`producer_commit_no` on the host GPU using the producer queue's per-commit
monotonic `MTLSharedEvent`, eliminating the `BYPASS_GATE` event slot,
`dma_fence` callback, guest completion IRQ, and gate doorbell round trip.

Fields: `hdr` (`op = 0x1b`, `words = 7`, `arg = consumer_queue`), `producer_ctx`
(`0..KOSM_MAX_CONTEXTS-1`), `producer_queue` (`0..KOSM_MAX_QUEUES-1`),
`producer_open_serial` (`K_CTX_OPEN.open_serial`), `producer_commit_no`
(`kosm_u64`), and `pad` (must be zero per the zero rule). Invalid
`consumer_queue`, nonzero `pad`, or out-of-range `producer_ctx`/`producer_queue`
refuse the consumer context (`KOSM_ERR_OP`/`KOSM_ERR_RANGE`).

If `producer_commit_no` is zero, or the producer context is absent, reopened
(`open_serial` mismatch), refused, has fewer queues than `producer_queue + 1`,
is already completed through `producer_commit_no`, or names the same
`(context, queue)` as the consumer (Metal queues are already FIFO in commit
order), the record is a clean no-op and never refuses the consumer context. If
`producer_commit_no` has not yet been handed on the producer queue, the ring
thread drains the producer's ring in a bounded loop first; if the commit has
still not arrived, the helper logs a rate-limited warning and skips the wait so
a consumer can never stall on an unarrived commit. Refused or closing producer
contexts advance their per-queue `MTLSharedEvent` from the CPU so pending
cross-context waits never deadlock.

### Display GPU-fence pipelining (`KOSM_FEATURE_SHOW_WAIT`)

The optional `KOSM_FEATURE_SHOW_WAIT` (bit 20) allows `K_SHOW` to carry a
producer queue commit dependency so the host display exporter orders its GPU
read after the guest's render commit on Metal without stalling the guest CPU on
a `BYPASS_FENCE` completion IRQ before sending `K_SHOW`.

Ordinary `K_SHOW` records (`arg` bit 1 clear, 8 words, `struct kosm_k_show`)
are unchanged, including `KOSM_SHOW_PQ` (`arg` bit 0). When `KOSM_SHOW_WAIT_COMMIT`
(`arg` bit 1) is set, the record is 14 words (`struct kosm_k_show_wait`, 56 bytes),
extending `struct kosm_k_show` with `wait_ctx`, `wait_queue`, `wait_commit_no`,
`wait_open_serial` and `pad` (must be zero per the zero rule). It may be combined
with `KOSM_SHOW_PQ` and is sent only to a helper advertising `KOSM_FEATURE_SHOW_WAIT`.

The helper keeps a per-queue `MTLSharedEvent` signaled to each commit's
`commit_no` on that queue's `MTL4CommandQueue`. On `K_SHOW` with
`KOSM_SHOW_WAIT_COMMIT`, if `wait_commit_no` is nonzero and `wait_ctx` names a
live, unrefused context matching `wait_open_serial` whose `wait_queue` has not
yet completed `wait_commit_no`, the helper passes the retained shared event and
`wait_commit_no` to the display exporter, which encodes
`encodeWaitForEvent:value:` before reading the surface. If the context is gone,
reopened, refused, or already completed through `wait_commit_no`, the surface is
shown without a GPU wait. Skipped commits, refused contexts, and context closes
advance the shared event monotonically so pending display waits never stall.

### Output merger logic operations

The optional `KOSM_FEATURE_LOGIC_OP` (bit 23) enables D3D bitwise output merging on
`CREATE_RENDER_PIPELINE` and `CREATE_MESH_PIPELINE`. Record sizes stay at 104
and 108 bytes. The guest checks the bit before requesting a logic pipeline.
Bit 4 of `arg` enables the operation. Bits 5 to 8 hold its D3D value (0 to 15)
and must be zero when disabled. In order, the operations are CLEAR, SET, COPY,
COPY_INVERTED, NOOP, INVERT, AND, NAND, OR, NOR, XOR, EQUIV, AND_REVERSE,
AND_INVERTED, OR_REVERSE and OR_INVERTED. The operation applies to every
colour attachment. Arithmetic blending must be off. Bit 0 still selects
per-attachment write masks. Bit 3 enables alpha to coverage on logic pipelines
and retains its existing meaning on mesh pipelines. Mesh logic pipelines use
the first two reserved bytes after `max_amplification` for the split depth
(0, 250 or 252) and stencil (0 or 253) formats. Both bytes remain zero on
ordinary pipelines. In both render and mesh logic records the pair (252, 253)
denotes a single Depth32Float_Stencil8 texture. The host sets both classic
pipeline attachment formats to 260. A single depth or stencil aspect keeps
its own format.

The helper checks the optional selectors on classic Metal descriptors before
advertising the bit. It compiles logic pipelines from the same shader libraries
as ordinary pipelines and omits them from the Metal 4 pipeline archive.

### Bounded mesh draws

The helper offers `KOSM_FEATURE_MESH` (bit 14) and `KOSM_FEATURE_MESH_RANGE`
(bit 19) together, on every GPU, unless it starts with `KK_KOSM_MESH=0`.
That kill switch leaves both bits out. Without its bit each mesh record is
`KOSM_ERR_OP`, in a render encoder or not: `CREATE_MESH_PIPELINE`,
`S_DRAW_MESH` and `S_DRAW_MESH_INDIRECT` go by the first, `S_MESH_RANGE` and
`S_MESH_NEXT` by the second. No side of an object or mesh threadgroup may be
above 1,024, nor may their product (`KOSM_ERR_RANGE`).

The optional `KOSM_FEATURE_MESH_RANGE` accompanies mesh support.
The guest uses it for task batches whose worst-case expansion exceeds
4,096 passes. Hosts without the bit continue to accept ordinary mesh draws.

`S_MESH_RANGE` (0x8c, three words) carries the GPU address of one aligned
32-bit batch count in a CPU-mapped data region. The host submits the
preceding work and waits for that count. It saves the position after
the record, then executes the body through `S_MESH_NEXT` (0x8d, one word)
`max(1, count)` times, submitting and waiting periodically on large replay
counts (every 1,024 encoders or 1 MiB of records) to bound command-buffer
memory. For zero batches the GPU writes zero indirect
dimensions, so the single body preserves attachment and binding state
without launching application work. Both records have argument zero and
require closed encoders. Ranges cannot nest or cross a stream end.

The guest seeds each argument binding with an absolute address in the
body before using deltas. Only the GPU advances the task cursor. A task
prepass can feed several mesh tiles without repeating task side effects.
The decoder checks records again on every iteration, accepts counts up to
2^22 and limits expanded range data across the stream to 64 MiB. The
ordinary stream jump limit still applies.

### Many indirect draws in two records

Direct3D 12's `ExecuteIndirect` names the most commands there can be and a
count in GPU memory. One indirect draw record a command costs the guest, the
decoder and Metal's encoder time for each, drawn or not. With
`KOSM_FEATURE_MULTI_DRAW` (bit 27) two records stand for up to 2^18 draws of one
primitive type, index buffer and argument stride.

`S_MULTI_PREPARE` (0x8e, 14 words, in a compute encoder) names a slot, the
arguments, their stride, the index range and an optional count address. The GPU
builds `max_count` commands in an indirect command buffer of the helper's, or
with a count address the first `*count - first` of them if that is less (none if
it is not above 0); `first` is how many commands of the application's list went
before in other records. `S_MULTI_DRAW` (0x8f, one word, in a render encoder)
draws the slot and empties it. Slots live within one commit. Preparing a slot
again before its draw replaces what it had. After a prepare the compute encoder
has the guest's argument table again and no pipeline.

The order is split so:

- The guest orders the prepare behind whatever writes the arguments and the
  count, as it orders a dispatch that reads them: `S_BARRIER` or a fence before
  the dispatch stage of the prepare's encoder, or an encoder barrier behind a
  write in the same encoder. The helper adds none for this. Writes of a render
  pass can only be ordered before a prepare in a later encoder, so a guest that
  places its prepares before the pass has to end the pass first.
- The indices are read by the draw, not by the prepare: they are ordered as for
  any indexed draw.
- The helper orders the draw behind the prepare, and its own memory when it uses
  that again.

The pipeline must have been created with `KOSM_PL_MULTI_DRAW` (arg bit 9), or the
draw is `KOSM_ERR_STREAM`. Where Metal refuses a function for indirect command
buffers (one with textures bound to it, for example), and with vertex
amplification, the helper builds the pipeline without, and draws the slot one
indirect draw after another from a copy of the arguments that is zero past the
count. The guest cannot tell, except by the time it takes, which then grows with
`max_count`.

The arguments, the count and the indices must lie in the context's memory. The
kernels read each value once and cut an indexed draw at `index_length`. The slots
of a commit that wait for their draw may hold 2^20 commands together, by
`max_count` and in any split (`KOSM_ERR_LIMIT` above that), since Metal takes
about 700 bytes for each. The helper uses that memory again behind a barrier once
the draws are encoded, and frees it after 1,024 commits without a prepare. When
Metal has no memory for it a slot's draws are left out and counted as a refusal.
`GUESTHOUSE_KOSM_MULTI_DRAW=0` in the helper's environment leaves the bit out. A
guest without the bit goes on with one record a draw.

### Inline ray queries

`KK_KOSM_RAY_QUERY` in the helper's environment decides on all of ray
tracing: this version, the second one below and `KOSM_FEATURE2_RT_RENDER`.

| `KK_KOSM_RAY_QUERY` | Apple10 and later | before Apple10 |
|---|---|---|
| unset, empty or anything else | on | off |
| `1` | on | on |
| `0` | off | off |

On always means where Metal's `supportsRaytracing` says so too. Then the
helper offers `KOSM_FEATURE_RAY_QUERY` (bit 18). Off, it sets none of the
three bits, leaves `kosm_rt_caps` zero, builds nothing at its start and
answers every record of both versions, and `KOSM_COMMIT_AS`, with
`KOSM_ERR_OP`. The variable of the same name in a guest process is another
one, which the driver there reads. The feature bit negotiates these records
independently of the minor version, and a guest that knows neither version,
or the first alone, goes on as before beside the second.

- `QUERY_AS_SIZES` (0x0c) takes shape in arg and a count up to 65535.
  The low 32 bits of the value give AS bytes and the high 32 bits give
  scratch bytes. Shapes are packed float3 triangles (0), instances (1)
  and pairs of float3 bounds (2).
- `CREATE_AS` (0x0d, arg 0) allocates the specified number of bytes.
  The object ID slot receives the Metal resource ID for shader descriptors.
  A second value slot receives a 64-bit allocation token for instances.
  Both replies use the supplied serial. Tokens are local to the context and
  expire when the object ID is destroyed, even when the slot is reused.
- `S_BUILD_AS` (0x7a) is a command-buffer record on queue zero, between
  encoders. Arg selects the shape. The record carries the object ID, count,
  opacity, and disjoint prepared input and 256-byte-aligned scratch ranges.
  A storage object can be rebuilt in the same BLAS or TLAS role.
- `S_BIND_AS` (0x7b) binds a built TLAS by ID to the argument table's buffer
  slot in arg, in a queue-zero compute encoder.

The ICD publishes the allocation token in the first 64 bits of the Vulkan
AS backing buffer. A conversion dispatch reads the current Vulkan geometry
and BLAS tokens into the caller's scratch. A prepared instance has the
72-byte Metal indirect descriptor layout with the token in its last eight
bytes. All-ones denotes an inactive Vulkan instance. Zero is invalid.

The helper copies prepared instances into its own buffer after the producer
commands complete on the GPU. It checks every active token against a live,
successfully built BLAS in the same context and substitutes the corresponding
Metal ID in that copy. The build consumes only the checked copy. A TLAS keeps
its children resident through traversal, including after a child handle is
destroyed. Rebuilding the TLAS replaces its child set once the build succeeds.
Earlier submissions finish before their old child set is released.

### Acceleration structures, second version (`KOSM_FEATURE2_RT_V2`)

What Vulkan's `VK_KHR_acceleration_structure` asks beyond the inline ray queries above: several
geometries, every vertex format, 64-bit sizes, updates, copies, compaction, any queue, and top
structures built without the CPU looking at their instances. **State: the layouts are final;
the helper sets `KOSM_FEATURE2_RT_V2` and `KOSM_FEATURE2_RT_RENDER` by default from Apple10 on (the
table above), and has all of what follows, the ring order of `KOSM_COMMIT_AS` over all queues and the
child bitmaps among it.** The version number does not change; the bits alone say what there is.

**Bits.** `caps.features` has four bits left (28 to 31), kept for what a guest kernel must know.
The caps word at offset 180 was `pad0` and 0 from every helper so far; it is now
`caps.features2`, so a set bit there needs no other sign and an old helper reads as "none". The next
word, when `features2` is full, is a caps block like the one below, not a change of `kosm_caps`.

- `KOSM_FEATURE2_RT_V2` (bit 0): the helper takes the five records below, `KOSM_COMMIT_AS`, and has
  filled `struct kosm_rt_caps` (128 bytes at `KOSM_RT_CAPS_OFFSET`, 1408, in the device page, on a
  line behind `kosm_device_page`; written before `magic`). Without the bit nobody reads that line.
  It holds the helper's limits, a mask of the vertex formats it takes, and the memory budget. A
  helper sets the bit all or not at all: nothing below is optional. It goes by the same switch as v1,
  but for one case: a helper that cannot build the empty structure at its start, or whose GPU has not
  done so after 5 seconds, says so in its log and offers v1 without this bit and `kosm_rt_caps`.
- `KOSM_FEATURE2_RT_RENDER` (bit 1): Metal's `supportsRaytracingFromRender`. The guest offers ray
  queries in vertex, fragment, task and mesh stages only with it; without it only in compute. It
  holds for v1's structures too: it is there with `KOSM_FEATURE_RAY_QUERY`, with or without
  `KOSM_FEATURE2_RT_V2`.

v1 stays as it is. The two versions do not mix: v1's records name structures of `CREATE_AS`, v2's
those of `CREATE_AS2`, anything else is `KOSM_ERR_ID`, and neither's tokens are good in the other's
instances. All records keep the zero rule; the geometry array and `kosm_rt_caps.flags` do too.

| Record | Op | Where | Bytes | |
|---|---|---|---|---|
| `kosm_query_as_sizes2` | 0x0e | context ring | 40 | three 64-bit sizes into three value slots |
| `kosm_create_as2` | 0x0f | context ring | 32 | storage; resource ID and token into two value slots |
| `kosm_s_build_as2` | 0x7c | compute encoder | 64 | build or update, bottom or top |
| `kosm_s_copy_as` | 0x7d | compute encoder | 12 | clone or compact |
| `kosm_s_write_as_size` | 0x7e | compute encoder | 16 | compacted size, 64 bits, into guest memory |
| `kosm_as_geometry` | | array in a region | 80 each | one geometry |
| `kosm_as_instance` | | guest memory | 72 each | one instance, token in the last 8 bytes |
| `kosm_as_header` | | guest memory | 64 | at a structure's device address |

#### Geometries

A query and a build of a bottom structure name an array of `count` geometries by `kosm_ref`: 4-byte
aligned, in a GUEST, WINDOW or PAGES region (`KOSM_REGION_STREAMS` or not, no
`KOSM_REF_BUFFER_BIT`). The helper copies the array into its own memory once and checks and uses that
copy only. A query's array may be reused once `consumed` passes the record; a build's is part of its
stream and stays as long as the stream does.

- `type` is `KOSM_AS_TRIANGLES` (0) or `KOSM_AS_BOXES` (2), **the same in every geometry of the array**:
  Vulkan has that rule and Metal ends the process without it. Both kinds may be in one scene, in
  different bottom structures. `count` 0 is an empty structure; the helper gives Metal one empty
  geometry for it (Metal asserts on none).
- `vertex_format` has `MTLAttributeFormat`'s values. In Vulkan's names: `R32G32B32_SFLOAT` 30,
  `R32G32B32A32_SFLOAT` 31, `R32G32_SFLOAT` 29, `R16G16B16A16_SFLOAT` 27, `R16G16_SFLOAT` 25,
  `R16G16B16A16_SNORM` 24, `R16G16_SNORM` 22, `R16G16B16A16_UNORM` 21, `R16G16_UNORM` 19,
  `R8G8B8A8_SNORM` 12, `R8G8_SNORM` 10, `R8G8B8A8_UNORM` 9, `R8G8_UNORM` 7,
  `A2B10G10R10_UNORM_PACK32` 41. A fourth component is ignored, a missing third is 0. A format whose
  bit in `kosm_rt_caps.vertex_formats` is clear is `KOSM_ERR_RANGE`.
- `stride` is at least the format's size and a multiple of its component's (4 for the packed one);
  for boxes at least 24 and a multiple of 4. `input` is 4-byte aligned, `indices` aligned to an index,
  `transform` and `data` to 4. Vulkan allows less (a stride below the format's size, 2-byte aligned
  vertices); the guest converts such input into the caller's scratch first, as v1 does with all,
  and counts those bytes into the scratch sizes it reports.
- `input` already has the range's `primitiveOffset` and `firstVertex * stride` in it, `indices` its
  `primitiveOffset`. `input_bytes` runs from `input` to the end of the last vertex used, whose
  stride need not be filled (the helper rounds the length it tells Metal up to whole strides, which
  the validation layer wants). For boxes it is 0: the length follows from `primitives`.
- `data` is `data_bytes` bytes a primitive that Metal keeps in the structure and hands to the shader
  with a hit. For `VK_KHR_ray_tracing_position_fetch` the guest puts the three positions there (36
  bytes, before `transform`), written by a dispatch of its own ahead of the build.
- `KOSM_AS_GEOMETRY_TRANSFORM` is in the flags of a query too, where the address is 0, since sizes
  may depend on it.

**Addresses.** Every address in these records is one the guest's own API gives it: a GPU address.
The helper never takes a pointer, an object of Metal's or a resource ID from the guest. For each it
computes the length it needs in 64 bits, refuses an overflow, and looks the range up **in the
context's own tables**: it must lie, whole, in one GUEST, WINDOW or PAGES region or in one live
`CREATE_BUFFER` buffer of the same context (`KOSM_ERR_REGION` otherwise, as for indirect arguments).

| Range | Length |
|---|---|
| vertices, no indices | `max(input_bytes, 3 * primitives * stride)`, with `input_bytes` at least `(3 * primitives - 1) * stride + format size` |
| vertices, indexed | `input_bytes`, at least one vertex |
| boxes | `primitives * stride` |
| indices | `3 * primitives * index size` |
| transform | 48 |
| data | `(primitives - 1) * data_stride + data_bytes` |
| instances | `72 * count` |
| scratch | `scratch_bytes`, at least what the query says for this build |
| compacted size | 8 |

A geometry without primitives has every address 0 and no lookup. What the helper cannot check is an
index in guest memory past `input_bytes`, just as in an indexed draw (section 14, 1).

**Limits.** At most 65,536 geometries and 2^28 - 1 primitives a structure, 2^24 - 1 instances, 4,096
bytes of data a primitive, 2^20 geometries a commit (`KOSM_AS2_*_MOST`); `kosm_rt_caps` may say less,
never more. Above the first ones `KOSM_ERR_RANGE`, above the commit's `KOSM_ERR_LIMIT`. Primitive and
instance counts are Metal's own, on which it asserts. Counts are added in 64 bits, and `count` is
checked before the array is copied. Vulkan demands higher values of some limits; a guest that
advertises those answers a query above the helper's with sizes no memory has.

#### Sizes, storage, header

`QUERY_AS_SIZES2` writes the structure's size, the build's scratch and the update's scratch, in that
order, into three different value slots, each with `serial`. The update's is 0 without
`KOSM_AS2_ALLOW_UPDATE`, and may be 0 with it (it is on an M6): a slot is an answer by its `serial`, not
by a value above 0. When Metal has no size, or one above `max_as_bytes`, all three have
status `KOSM_ERR_RANGE` and the context goes on. Flags have Vulkan's bit values:

| Flag | Metal |
|---|---|
| `ALLOW_UPDATE` | `UsageRefit` |
| `ALLOW_COMPACTION` | none; the helper wants it for `S_WRITE_AS_SIZE` and `COMPACT` |
| `PREFER_FAST_TRACE` | `UsagePreferFastIntersection` |
| `PREFER_FAST_BUILD` | `UsagePreferFastBuild`; with the one above `KOSM_ERR_RANGE` |
| `LOW_MEMORY` | `UsageMinimizeMemory` |

Geometry flags: `OPAQUE` is Metal's `opaque`, `NO_DUPLICATE` is `allowDuplicateIntersectionFunctionInvocation`
off. A build asks Metal for the sizes again, from the same words, and refuses storage or scratch
below them (`KOSM_ERR_RANGE`).

`CREATE_AS2` makes storage of `size` bytes, at `id` below `values_count`. The value at `id` is the
`MTLResourceID`, the value at `token_slot` (another slot) the token, both with `serial`. `type`
`KOSM_AS2_GENERIC` leaves the role to the first build or copy into it; from then on, or from the start
with another type, the role is fixed until `DESTROY`. If there is no memory, or no budget (below),
both slots have value 0 and the status, **the context goes on**, and the id is taken by an empty object:
the guest destroys it as any other, and naming it in a stream is `KOSM_ERR_ID`.

**The token** is 64 bits the guest passes on and never takes apart. It names one `CREATE_AS2`: never 0
or `KOSM_AS_INACTIVE`, never given out twice while the helper runs, and worth nothing in another
context.

**The header** (`kosm_as_header`) is what lies at the structure's device address, at the start of the
Vulkan buffer range:

| Offset | Field | |
|---|---|---|
| 0 | `token` | where v1 has it, so the same guest kernels prepare instances for both |
| 8 | `resource_id` | what `OpConvertUToAccelerationStructureKHR` loads: address + 8 |
| 16 | `size` | `CREATE_AS2`'s |
| 24 | `type` | `KOSM_AS2_BOTTOM` or `KOSM_AS2_TOP`, as built |
| 28 | `version` | `KOSM_AS_HEADER_VERSION` (2) |
| 32 | `sbt_offsets` | the guest's own: of a top structure, the address of its instances' offsets into the shader binding table, a word each |
| 40 | | 0, to 64 |

The guest writes it, by a dispatch ahead of each build of and copy into the structure (the buffer may
be private memory), from the values the helper returned. It is the guest's note to its own
shaders. **The helper never reads it**, on the CPU or the GPU, so nothing in it needs to be true for
the helper's sake: a forged token is caught where instances are read, a forged resource ID misleads
only the shader that loads it. A guest reports at least 64 bytes for any structure.

#### Builds, updates, copies

All three stream records stand in a compute encoder, as dispatches do, on any queue, in a `COMMIT`
with `KOSM_COMMIT_AS` (`KOSM_ERR_STREAM` otherwise). Builds with no barrier between them may run side by
side, which is how `vkCmdBuildAccelerationStructuresKHR` with many entries is written. There is no second
`S_BIND_AS`: shaders find a structure by the resource ID in a descriptor or a header. After a build
of a top structure the encoder has the guest's argument table again and no pipeline, as after
`S_MULTI_PREPARE`; the other records leave both alone.

- **Build**: `dst` gets new contents. `src` 0.
- **Update**: `src` was built with `ALLOW_UPDATE`; `dst` is `src`, or of the same role and at least
  `src`'s size. `type`, `flags`, `count` and every geometry's `type`, `flags`, `primitives`,
  `vertex_format`, `index_type` and `data_bytes` are those of `src`'s last build, which the helper
  keeps and compares (`KOSM_ERR_RANGE`); addresses and strides may differ, and a top structure's instances
  in all they hold, their children too. It is Metal's refit, never a build in its place: a compacted
  structure has no room for one.
- **Clone**: `dst` is at least `src`'s size. **Compact**: `src` was built with `ALLOW_COMPACTION`, and
  `dst` is at least `src`'s size or at least the compacted size the helper *itself* has read for
  `src`'s present contents. Otherwise `KOSM_ERR_RANGE`: neither the encoder nor the validation layer
  looks at the destination's size, and the GPU would write past it. `src` and `dst` differ; `dst` has
  `src`'s role or none yet. A copy takes over flags, what an update compares, and children.
- **`S_WRITE_AS_SIZE`**: `id` was built with `ALLOW_COMPACTION`. Metal writes the size into a word of the
  helper's own, and a copy behind it brings it to `dst`. So when the guest's CPU has seen the size, the
  helper's word has it too, and a later `COMPACT` finds it while encoding with no wait and no
  feedback. Any build, update or copy into the structure forgets the word. This is
  `VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`; the value is one for `CREATE_AS2.size`.

Vulkan's serialize and deserialize copies, builds on the host, indirect builds and motion are not in this
version (`arg` 2 and 3 of `S_COPY_AS` stay refused); ray tracing pipelines need no record of their own
(below). `pad` of
`kosm_s_build_as2` and of `kosm_as_geometry` is where the later ones find room.

**Barriers.** The guest orders its builds with `S_BARRIER` and fences, by the stage
`ACCELERATION_STRUCTURE`. The helper does part of the work in other stages: it reads instances in a
dispatch, and copies a compacted size in a blit. So a helper with this bit takes
`ACCELERATION_STRUCTURE` on either side of any barrier or fence as
`ACCELERATION_STRUCTURE | DISPATCH | BLIT`, and the guest need not know. What the helper adds of its own
(between check and build, for example) it orders itself.

#### Top structures without a CPU wait

v1 submits what came before, waits for it, reads the instances and submits again. v2 has the GPU do
the reading, in the encoder the record is in:

1. The guest's kernel writes `count` `kosm_as_instance` into guest memory: each Vulkan instance with its
   matrix turned to columns, its flags as `options`, and for `accelerationStructureReference` the token
   loaded from the header at that address, or `KOSM_AS_INACTIVE` for a null reference.
2. A kernel of the helper's reads each instance **once** and writes it, checked, to a buffer of the
   helper's own. Metal builds from that buffer, never from guest memory. The guest may overwrite its
   instances meanwhile; it changes nothing the check has passed.
3. A barrier, then Metal's build.

**The table.** The check goes against the context's live table, in memory of the helper's: 65,536
entries of 16 bytes, `{token, resource ID}`. A token is `generation << 20 | slot`; `generation` counts
every `CREATE_AS2` of the helper process, from 1, and `slot` is one the *helper* picks (not the id, which a
guest may use again at once). For instance `i`:

| Token | Result |
|---|---|
| `slot` in the table and `entry[slot].token` equals all 64 bits | taken: the entry's resource ID in its place, `options & 15`, `mask & 255`, and bit `slot` set in the build's child bitmap |
| `KOSM_AS_INACTIVE` | neutral |
| anything else: 0, unknown, destroyed, another context's, a top structure's, one never built; or options with opaque and non-opaque both | neutral, and counted |

*Neutral* is an instance no ray can hit: mask 0, options 0, the identity matrix, and the resource ID of
an empty bottom structure the helper made at its start, which every context's residency set holds. It
stays in the array, so `gl_InstanceID` of the others is right, and `user_id` stays. A build with counted
instances adds one to the context's `refusals` and is logged with a limit on the rate. It does not refuse
the context, as v1 does: nobody knows at the time of the record. The number of instances never changes,
so neither does the size.

The helper keeps such a table for each queue that builds, all from the one list of live structures: a
queue's next build adds those that have come to live, and a table that has a withdrawn one is given up
for a new one, at once or at the end of the commit being encoded. So an entry is written once in the life
of its table, and a table given up lies untouched until the builds that read it are done.

**When an entry is live.** Four steps, each in this order:

1. *Published* when an encode thread encodes the first build of, or copy into, a structure as a bottom
   one, unless its `DESTROY` has been read: resource ID first, then token (release). Before that the entry has token 0, so a structure never
   built is unknown. `CREATE_AS2` only reserves the slot.
2. *Withdrawn* when the ring thread reads `DESTROY`: off the list, and the tables that have it are given
   up. No build of a later commit can take it. One in flight may still, which is right, because of
3. *Released* when the storage goes (next paragraph): by then every table with the entry has been given
   up, so no table has the resource ID.
4. *Free again* only when every commit handed over before step 3 has completed, by the rule for graves
   (section 3). So no kernel ever pairs a new token with an old resource ID, though GPU and CPU touch the
   table at once and no lock spans them.

**How long a child lives.** A bottom structure's storage goes when nothing of this holds it:

- its `DESTROY` has not been read;
- a commit handed over before that `DESTROY`, on any queue, has not completed. Any top structure build
  that could still have found the token is among these, so *every* structure of the table is pinned,
  with its generation, for as long as a build that can see it is in flight; the CPU need not know which
  ones the build takes;
- a top structure has it as a child.

The third takes over from the second with no gap. When Metal's feedback for the build's commit comes, the
helper reads the child bitmap **before** it counts the commit as completed, and takes a reference on each
structure whose bit is set. Bits are looked up in the slots as they were pinned; one that names none is
ignored. When the commit ended with an error, nobody knows what the GPU got to write: the set is then the
whole table's. A bitmap is as long as the table has slots, and each build has its own, up to 1 MiB of them
in a commit; the builds after that share one, and each keeps what any of them took.
The set is an object of its own, shared by a structure and its clones (which may be encoded
before the set is filled), and dropped when the last of them is rebuilt or destroyed, by the grave rule.
So a guest may destroy a child while its parent's build or a trace is in flight: both end with the
storage they began with, and traces of the parent in *later* commits do too. A structure is traced by
resource ID, which no record names; that is why the helper keeps every live structure and every kept
child in the residency set of all the context's queues, and why the guest's own rule (section 3: no
`DESTROY` while a stream that uses the object is not done) covers traces of the destroyed one itself.

The checked copies are not guest memory and not in the budget. At most 256 MiB of them wait for the GPU
on a queue: past that the encode thread waits for its queue's earlier commits, as it does at 128 commits
in flight, and one build may exceed it alone.

#### Any queue

Structures belong to the context. A queue may build what another traces, compacts or updates, and the
guest orders the two as it orders anything else: `QUEUE_SIGNAL` and `QUEUE_WAIT`, or `QUEUE_WAIT_CTX`, all
on the GPU. No record here waits for the GPU on a CPU, on either side.

The helper's own account of a structure (role, flags, what an update compares, children, the table's
entry) moves on as streams are encoded, and queues are encoded by threads of their own. Two rules keep it
right:

- **Helper:** commits with `KOSM_COMMIT_AS` are numbered in ring order, over all queues of the context. An
  encode thread begins one only when all with lower numbers have been *encoded* or given up. That is a wait
  for another thread's encoding, never for the GPU, and before it sleeps the thread submits what its queue
  has encoded, on which another queue's commits may wait. Commits without the flag do not take part, traces
  among them.
- **Guest:** when it writes a `COMMIT` with the flag, nothing before it on its queue depends on a signal that
  is not in the ring yet, neither itself nor through the queue that signals. The plain way to keep this is to
  write no `QUEUE_WAIT` at all before the `QUEUE_SIGNAL` or `EVENT_SET` that ends it: a submission that waits
  for a signal still to come (Vulkan's wait before signal) is held in the guest's submit thread until
  then. Gates and waits for other contexts are free of this: nothing later in this ring ends them. A guest
  with one queue has only signals from the application's CPU to look out for.

With both, ring order is an order the GPU can run in, so the first rule cannot lock up. An encode thread may
wait for its queue's earlier commits to complete (128 in flight); those depend only on what is before
them in the ring, whose encoding waits for nothing later. A guest that breaks
the second may stop its own queues; a refusal or a close ends that as it ends any wait. A guest that leaves
a barrier or a semaphore out gets a structure read while it is written: wrong pictures, or a GPU error that
loses its context.

#### Memory budget

Each context may hold `kosm_rt_caps.budget_bytes` of structures: half of Metal's recommended working set, or
`GUESTHOUSE_KOSM_AS_BUDGET_MB` in the helper's environment (at least 64, at most the working set).

- **What counts:** `allocatedSize` of the storage of every `CREATE_AS2`, from its creation until the storage
  is *released*. After `DESTROY` it still counts while a commit or a parent holds it, so a guest cannot get
  past the budget by destroying children. v1's structures count too, but a `CREATE_AS` is never refused for
  it.
- **When it is used up:** the helper first releases what is ready to go, then tries once more. If that does
  not do, both value slots have status `KOSM_ERR_LIMIT`; when Metal itself has no memory,
  `KOSM_ERR_NO_MEMORY`. The context goes on in both cases, and `refusals` does not count it. The guest waits
  for its own commits in flight and tries once more, then returns `VK_ERROR_OUT_OF_DEVICE_MEMORY`. The
  same holds at `max_structures`.
- **Close:** the storage goes with the context's other objects once its commits are done, and the account
  with the context. A feedback that comes after the ring thread let go of the context still fills child
  sets, which are the helper's memory; once the block may go (`gone`) it touches nothing but the count of
  commits, and what builds it had yet to look at goes with the rest of the close.
- **`kh_no_gpu`** (the fuzz harness: encoded, never submitted): sizes, storage, budget, lookups and
  every check are as ever, since they need a device but no GPU work. No kernel runs, so child sets stay
  empty, compacted sizes stay unknown (a `COMPACT` into less than `src`'s size is refused) and graves are
  reaped at once. Nothing may submit or wait: v2 has no place that does, unlike v1's `S_BUILD_AS`,
  which ends with `KOSM_ERR_STREAM` there. `S_MESH_RANGE` reads its count as the input left it and replays
  its body at most 64 times.

#### What is refused

| | |
|---|---|
| `KOSM_ERR_OP` | the bit is not set; a pad, unknown flag, unknown `arg`, or a field its type or mode does not use is not 0; wrong length |
| `KOSM_ERR_ID` | no such structure, one of v1, an empty one, the wrong role; an update's, copy's or size's `src` never built |
| `KOSM_ERR_REGION` | the array or a range is not whole in the context's memory |
| `KOSM_ERR_RANGE` | a limit, format, type, stride, alignment or size above; what the build needs of its scratch over an input of its geometries; value slots equal or past the table |
| `KOSM_ERR_STREAM` | no compute encoder, or a `COMMIT` without `KOSM_COMMIT_AS` |
| `KOSM_ERR_LIMIT` | 2^20 geometries in a commit |

These refuse the context (section 9). Statuses in value slots and neutral instances do not.

**What this does not promise.** The checks keep a wrong, stale or forged *record or token* from reaching
Metal. They are no wall against a guest's *shader*: one Metal device runs all guest processes, and a shader
can already reach any address in it, the live table and a build's scratch included (section 14, 1). The
helper's CPU therefore never uses a value the GPU wrote as an index or a size without checking it: child
bits against its own slots, a compacted size against 1 and `src`'s size.

#### Read off Metal

On an M6 with macOS 27.3, 2026-12-25, with programs of their own under the validation layer:

- A bottom build, the check against a table, the top build and a trace ran in one command buffer, for
  each of the 14 vertex formats. A stale token, a forged one and an inactive one beside a good one were
  neutral, and the good one was hit with its own instance index.
- 1,000 triangles: 92,608 bytes, 94,272 with `UsageRefit`, 88,920 compacted; scratch 8,064 to build, 0
  to refit. 36 bytes of data a triangle: 194,752. An empty structure: 576. 65,536 geometries: 6.8 MB for
  one triangle each. 2^24 - 1 instances: 3.7 GB.
- A compacted structure can be refitted in place. A top structure of 64 instances, compacted or not,
  refitted to other children and to neutral ones and back, gave every ray the hit of its new child.
- Metal asserts on no geometry, two types in one structure, 2^28 primitives, 2^24 instances, a stride
  below the format's size or off its component's, vertices not 4-byte aligned, storage below the size.
- Metal does **not** object to a clone into storage that is too small, to a refit of a structure built
  without `UsageRefit`, or to fast build and fast intersection together. Those checks are the helper's.

### Ray tracing pipelines

`VK_KHR_ray_tracing_pipeline` needs no record, bit or version of its own: a helper of 1.12 with
`KOSM_FEATURE2_RT_V2` has all of it. The guest makes one compute kernel of a pipeline's shaders, a loop
around a switch with ray queries, and dispatches that. What it relies on:

**Memory.** Every region, every `CREATE_BUFFER` buffer that is not placed in a heap, every heap and every
structure of the context is resident on all of its queues from the `COMMIT` that follows it in the ring
until the commits before its `DESTROY` or free are done. So the shader binding table, the stack and the
structures need only their addresses and resource IDs in memory, and no record that names them; a
bottom structure lives as long as a scene that took it (above). Addresses in memory are not checked
(section 14, 1).

**Sizes of a dispatch.** Checked before Metal has any of it:

| Record | Refused | Left out, and counted in `refusals` | Nothing to do |
|---|---|---|---|
| `S_DISPATCH`, `S_DISPATCH_GROUPS` | `KOSM_ERR_RANGE`: a group of 0 threads or more than 1,024; more than 2^32 - 1 threads in a dimension, in whole groups | a group of more threads than the pipeline's `maxTotalThreadsPerThreadgroup`; a pipeline Metal refused | a 0 in the grid |
| `S_DISPATCH_INDIRECT` | the same of the group; `KOSM_ERR_RANGE`: `indirect` not 4-byte aligned; `KOSM_ERR_REGION`: its **12** bytes not whole in one region or buffer of the context | the same | a 0 in memory |
| `S_DISPATCH_THREADS_INDIRECT` | the same of `indirect`, with **24** bytes | a pipeline Metal refused | a 0 in memory, or a group in memory of 0 threads or more than the pipeline takes |

The 24 bytes are Metal's `MTLDispatchThreadsIndirectArguments`: the grid in threads, then the threads of a
group. Before 2026-12-25 the helper checked the first 12 alone, and the GPU could read past the region.
A dispatch without a pipeline is `KOSM_ERR_STREAM`. `refusals` in the context's header counts each
dispatch left out, as it does draws; until then only the helper's own statistics had the dispatches.

**`maxTotalThreadsPerThreadgroup`** is of the pipeline, not of the device: a large kernel may take fewer
than 1,024. The guest cannot ask for it, but it can say what it needs: `max_threads` of
`CREATE_COMPUTE_PIPELINE` goes into Metal's descriptor, and on an M6 the pipeline then has that very
number (1 to 400 matrices held at once; 32, 512, 1,024 asked for). So the guest names the threads of its
largest group there, and keeps the group small (32 or 64) for a kernel of many shaders. The helper never
makes a group smaller: the shader has its size built in.

**Contents of indirect arguments** are the GPU's business, and the helper never reads them. The guest may
write them by a dispatch before, and even while they are read: any mix of old and new words is some
size, and no size harms the helper. But the size is not bounded either, and macOS does not end a dispatch
that is far too large: on an M6 one held the GPU for more than 40 minutes after its process had ended,
until the Mac was restarted, and ray queries of all other processes took many times as long. A guest that dispatches by the application's
numbers (`vkCmdTraceRaysIndirectKHR`) therefore writes them by a kernel that holds them to
`maxRayDispatchInvocationCount`, and frees the memory of the arguments only when the dispatch is done.

**Order.** `S_BARRIER` and fences, with these stages:

| Before | After | Stages |
|---|---|---|
| build, update or copy of a structure | trace | `ACCELERATION_STRUCTURE` before `DISPATCH`; the helper adds what its own part of a build ran in |
| dispatch that writes a size, a table or a stack | trace that reads it | `DISPATCH` before `DISPATCH`: Metal reads indirect arguments in the stage of their dispatch |
| trace | build into the same memory | `DISPATCH` before `ACCELERATION_STRUCTURE` |

Each may stand in the encoder (`KOSM_BARRIER_ENCODER_STAGES`), at the end of the one before
(`KOSM_BARRIER_STAGES`) or at the begin of the one behind (`KOSM_BARRIER_QUEUE_STAGES`). Between queues
the order is an event's, `QUEUE_SIGNAL` and `QUEUE_WAIT`; a trace needs no `KOSM_COMMIT_AS`. After a
build of a top structure the encoder has no pipeline (above): the guest sets it again before it traces.

**One table, one queue.** An argument table is state that `S_ADDR` changes while a stream is encoded, and
the helper encodes the queues side by side. Streams of two queues that may be encoded at once need a
table each, whatever events order their work on the GPU: with one for both, a dispatch can run with the
other's address, with no error.

**Large kernels.** A blob has at most 256 MiB, and is checked in the helper's own copy. The copies that
wait for the workers have 512 MiB in all, over every context; the library after that is made by the
ring thread itself, which holds the ring back meanwhile and is no error. The cache of libraries keeps no
more than 256 of them, nor more than 512 MiB of blobs. A pipeline may be destroyed while it builds or runs,
and a close does not sit through a pipeline's build.

`kosm_host_fuzz rt-pipeline` runs all of this against Metal.

### Sparse buffers

An experimental helper started with `GUESTHOUSE_KOSM_SPARSE_BUFFER_TEST=1`
sets `KOSM_FEATURE_SPARSE_BUFFER_BIND` when Metal supports 16 KiB placement
sparse buffers. A client checks this bit before sending any of the following
records. On Linux, setting `KOSM_SPARSE_BUFFER_TEST=1` in the guest process
additionally enables experimental Vulkan buffer binds on its graphics/compute
queue. The guest suballocates a 64 MiB placement heap per context. Its
device-local memory type backs sparse buffers in units of 16 KiB. Queue
commits order each bind between the submission's semaphore waits and signals.
Sparse aliasing stays disabled. The Linux AIR driver can also use this
same transport for two narrower experiments. Both require the two buffer
switches above, `KK_KOSM_ATOMIC64_LOCKS=1` and `KK_KOSM_R64_IMAGE=1`.

- `KK_KOSM_SPARSE_R64=1` accepts opaque page bindings for optimal R64_UINT
  and R64_SINT images, including 1D, arrays, cubes and 3D. Bind the entire
  image before use. Each mip starts at a page boundary. Layers and depth
  slices within a linear mip are tightly packed.
- Adding `KK_KOSM_SPARSE_R64_RESIDENCY=1` permits partial bindings for 2D
  and 3D images and for R64 storage texel buffers. Each 64 by 32 by 1
  texel block occupies one 16 KiB page, including partial edge blocks.
  The first mip narrower or shorter than one block and all smaller mips
  share an opaque tail across all layers.

Both modes support single-sample storage, clear and transfer operations.
Sampling and sparse aliasing remain disabled. Mapping uses the buffer commits
below. In the residency profile a regular S_FILL_BUFFER stream follows each
tracked mapping on the same queue, before the submission signals. It writes
one 32-bit word per page, all ones for mapped pages and zero otherwise.
R64 descriptors carry the page table and original VA so a view may start
within a page. Shaders skip accesses to holes and can distinguish an absent
page from stored zero in internal sparse-read probes. The driver does not
advertise general shader residency or strict non-resident access.

The Linux Vulkan path submits mappings and transfers on one queue. The
helper tracks each sparse buffer's mapped pages in queue encode order.
S_COPY_BUFFER and S_FILL_BUFFER skip holes at the destination, and a
copy from a hole zero-fills the mapped destination range. This covers
R64 image transfers and clears lowered to buffer copies, including
replayed streams. It does not cover arbitrary Metal texture operations.

- `CREATE_HEAP` with kind `KOSM_HEAP_SPARSE_BACKING` creates a private
  placement heap. Its nonzero byte size is a multiple of 16 KiB, up to 1 GiB.
- `CREATE_BUFFER` with arg `KOSM_BUFFER_SPARSE` creates an initially unmapped
  buffer. Supply that heap's ID, offset 0, private options (0x20), and a
  nonzero whole-page virtual size. The usual value slot returns its GPU address.
  The buffer holds the heap through destruction, including GPU retirement.
- `COMMIT` with flag `KOSM_COMMIT_SPARSE_BUFFER` carries exactly one inline
  `kosm_sparse_buffer_range` after the usual header. The stream-count nibble
  is zero. `first_page` and `page_count` describe the virtual interval.
  `heap_page` selects physical pages in the associated heap, or
  `KOSM_SPARSE_UNMAP` removes the mapping. Completion numbers and feedback
  use the same queue and sequence as stream commits.

### Tiled resources (`KOSM_FEATURE2_TILES`)

Buffers and textures whose memory is given and taken in tiles of 64 KiB while they live: Vulkan's sparse
resources, Direct3D 12's reserved ones. A helper sets the bit (`caps.features2` bit 2) and
`caps.sparse_tile_bytes` = 65,536 when Metal has placement sparse resources (macOS 26.4) with tiles of that
size in the standard shapes for 2D textures of one sample (128 by 128 texels of 4 bytes, 256 by 256 of BC7
...). `GUESTHOUSE_KOSM_TILES=0` keeps it from doing so. No record of before changes. A helper without
the bit refuses the new ones, and a guest that does not know it never sends them. The records are in
`kosm_tiles.h`. The experimental sparse buffers above stay as they are and have nothing to do with these.

| Record | Makes | Refused |
|---|---|---|
| `CREATE_HEAP`, kind `KOSM_HEAP_TILES` | a private placement heap, in which buffers can also be placed as in kind 0 | not whole tiles, more than `max_buffer_length`, not private |
| `CREATE_BUFFER`, arg `KOSM_BUFFER_TILED` | addresses with nothing behind them | a heap or an offset, not whole tiles |
| `CREATE_TEXTURE`, flag `KOSM_TEXTURE_TILED` | a 2D, 2D array, cube or cube array texture with nothing behind it | other types, more than one sample, stencil, memory, LINEAR |
| ... with `KOSM_TEXTURE_BLOCKS` too | one of 8 bytes a texel whose tiles show the same as those of a texture compressed in blocks of 8 bytes | more than one level, a tile that is not full, other formats, a cube |
| ... with `KOSM_TEXTURE_CODES` too | a read-only twin of a texture shaders write, for its residency codes | no write usage |
| `QUERY_TILED_TEXTURE` (0x98) | in a value slot: tile size, first level of the mip tail, tiles of one slice's tail | as the texture |
| `COMMIT`, flag `KOSM_COMMIT_TILES` | 1 to 32 operations: a box of tiles gets tiles of a heap, or loses what it has | a box not inside its level, heap tiles not inside the heap, a commit number out of turn |

A resource has at most 4,194,304 tiles, a context 16,777,216 (`KOSM_ERR_LIMIT`). The query needs no object
and tells what the texture would be: the tail depends on size, format, levels and usage (Metal begins it a
level later for a texture shaders write), so the guest does not calculate it.

**Order.** The operations are done one after another, at the commit's place in its queue: after all the
queue's earlier commits, before all later ones. The commit has a number, a completion and feedback like
any other. Between two queues the guest needs an event, as ever.

**What is where nothing is.** Reads give 0, also in copies, sampling and render passes, and a shader's read,
sample or gather of a texture says that it was not resident. Writes are dropped, but only at the next
barrier: until then the same address can read back what was written there. Direct3D 12 allows that at
tier 2. The contents of a heap's tile stay when it leaves a resource. Two resources with the same
tile see the same bytes if both are buffers (placed ones too), or both textures of the same tile shape,
format size and level kind, with a barrier between. A compressed texture and one of its blocks' size do too
where every tile is full: with 16 bytes a block as they are, with 8 bytes if the other one has
`KOSM_TEXTURE_BLOCKS`. The GPU has the middle two quarters of a tile the other way round then, and the helper
maps that texture in pages of 16 KiB. Operations count tiles of 64 KiB all the same.

**Lives.** The helper keeps a table of what is behind each tile. A heap the guest destroys lives until the last
tile of it was taken away, or given again elsewhere, by a completed commit, or its resource is gone. If a tile is
changed from one queue while its last change on another is not complete, the helper cannot know which comes
last, and the heap that was there stays until the resource is gone. What is placed in a heap keeps the heap,
a texture over a buffer keeps the buffer, and a view its texture, all in the residency set too, also when the
guest has destroyed them. A view of a texture over a surface does not: the surface's region would stay, and
region frees are answered in order. A linear 2D texture over a tiled or sparse buffer is refused (`KOSM_ERR_RANGE`), a texel buffer over a
tiled one is not.

**What Metal needs** (macOS 27.3, an M6; the helper sees to it):

- No order holds between two mapping calls on a queue. An event is signalled and waited for between them.
- Taking tiles away does not clear the GPU's address cache: reads and writes go on in the old page. A tile
  given again where a resident resource already has it does. The helper gives one of its own after each commit
  that took any away.
- A tiled render target without `MTLTextureUsagePixelFormatView` is compressed, with a part of the data outside
  its tiles. The helper adds the usage always.
- A texel buffer over a tiled buffer needs the page size in its descriptor.
- Aliases are only consistent behind barriers with `MTL4VisibilityOptionResourceAlias`, which all of a
  stream's are.

- **A shader must not ask a tiled texture with write usage for residency codes.** Metal's are wrong there: with
  2 and 8 bytes a texel for half of the tiles, with other sizes for some holes and for the mip tail. The place
  the GPU looks at can be outside of all memory, and then it is a page fault, the context is lost and the GPU
  restarted. Read-only ones were right in 38,000 of 38,000 tiles. So the guest's driver makes a twin with
  `KOSM_TEXTURE_CODES`, does every operation to both, reads the value from the one and the code from the other.
  The helper maps the twin in pages of 16 KiB, as its mip tail then never begins before the first one's.
  - It cannot see what a shader asks. So it makes a tiled texture with write usage only for a guest that names a
    twin of the same type, format, size and levels in `linear_stride`; else the texture's value has a status and
    there is none. The twin stays as long as the texture.
  - **What stays open:** a guest that means harm can still have a shader ask the texture itself, and the GPU
    restarts. That gives it nothing new: a shader with a wild address or without an end does the same with every
    guest. `GUESTHOUSE_KOSM_TILES=0` at the helper turns tiled resources off.
  - The heap an operation names is checked for a twin too, but it is never behind it: all its pages that say
    "resident" are one tile of the context's own. So whatever two queues do to a twin, it points to no heap the
    guest has destroyed. A copy from a twin reads nothing useful.
  - From the mip tail on the twin says "resident" when all tiles of the slice's tail are mapped. Which tile
    of it is behind which level is not known, and this way no hole is called resident. Only when a tail has more
    than one tile and two queues change it at the same time can its code be that of either order, until the next
    operation on the slice's tail.

`kosm_host_fuzz tiles` compares what the GPU reads with a model of all this.

**1.9**, a further addition (no record, no layout and no feature bit changes): a helper that takes
the place of one that died while the guest runs. Section 9's "Helper restart" says how; it needs a
helper process that was handed the first one's connection to QEMU and the SETUP it was sent, and a
guest kernel that sets up anew when it finds the helper gone but QEMU's `STATUS` without the gone
bit. Either side without the other is what it was: a kernel that does not set up anew stays
without Kosmodrom, as when QEMU says the helper has gone; a helper that was not handed the
connection never comes, and QEMU says so.

**1.9** (additive; no layout change of an existing record): surfaces without a device. A helper
that keeps surfaces itself sets `KOSM_FEATURE_SURFACES` (`caps.features` bit 10); it does so only
for a kernel block whose ring starts behind one more helper-written line after the contexts' lines
(`kosm_kernel_surfaces`, at `sizeof(struct kosm_kernel_block)`), which holds `free_done`. To such a
helper the guest kernel may send two more kernel ring records (`arg` 0): `K_SURFACE_NEW` (0x38)
names a surface by an id of the kernel's choosing (1..16,383), its width, height, pitch, format
(BGRA8) and size, and a table of pieces of guest RAM as a `PAGES` region has; `K_SURFACE_FREE`
(0x39) gives it up, with `free_seq` counting these records from 1. The helper shows the pieces as
one range of its own and lays every texture over the surface on a buffer over that range, as a
linear texture with the surface's pitch. The id with `KOSM_SURFACE_OWN` (bit 31) then stands where
the mapper's mapping id stood: in `K_REGION_NEW` of kind `SURFACE`, in `K_SHOW` and in `K_UNSHOW`
(which such a surface does not need). Nothing above the kernel changes: a process asks for a
`SURFACE` region and makes its texture over it as before. The free is answered: `free_done`
reaches `free_seq`, with vector 2, once Metal has let go of every buffer over the surface, and the
kernel keeps the pages and the id until then. With this a guest's display and its shared buffers
need no surface mapper, so no ParavirtualizedGraphics device at all (section 7, and section 10 for
the device with Kosmodrom's part alone). A helper without the bit never gets the records, and a
guest kernel that does not send them keeps the mapper's surfaces, at any helper.

**1.9**, a further addition (no record layout change): `KOSM_FEATURE_ETC2` (`caps.features` bit 11)
and `KOSM_FEATURE_ASTC` (bit 12). A helper that sets the first takes a `CREATE_TEXTURE` of the ETC2
and EAC formats (never 3D), one that sets the second of the ASTC formats, LDR (unorm, sRGB) and
HDR; their views and their copies are checked as BC's are, on the format's blocks (4x4 for ETC2 and
EAC, 4x4 to 12x12 for ASTC): origins on blocks, sizes in whole blocks that may run to the end of the
edge block, buffer rows as rows of blocks; a texture copy only between formats of the same block. The
guest offers the formats (`textureCompressionETC2`, `textureCompressionASTC_LDR` and `_HDR`) only
when the bit is set; a helper without them refuses such a texture with `KOSM_ERR_RANGE` as before,
and a guest that does not know the bits never asks.

**1.8** (additive; no layout change of an existing record): the whole display. A helper that can be
all of a guest's display sets `KOSM_FEATURE_DISPLAY_ALL` (`caps.features` bit 9, only together with
bit 8). To such a helper the guest kernel may send three more kernel ring records (`arg` 0, none has
an answer): `K_DISPLAY` (0x35) with `take` 1 says the display is Kosmodrom's from now on, with 0
that it is the device's again; `K_CURSOR` (0x36) is the cursor (shown or not, where its hot spot is,
and with `KOSM_CURSOR_GLYPH` a new picture of at most 256 by 256 pixels in contiguous memory of
the kernel's, named by its guest physical address, which the helper copies while it takes the record);
`K_UNSHOW` (0x37) names a surface the guest showed and is about to unmap, so the helper lets go of
what it keeps of it. After `K_DISPLAY` 1, `K_SHOW` may name any mapped surface of any size (the
console's copied picture, the first frame of a mode): the helper's frames follow the record's size,
and a record it cannot show is tried again by the next frame, not handed to the device. The mode
list comes the other way, in the kernel block (line 2, after `show_refused`, where there was
padding): `modes_seq` (odd while written, two more a list, 0 none), `modes_count` and up to twelve
modes (width, height, hertz), with vector 2; while the display is taken the helper hands the
device's display no list. A helper without the bit never gets the records (it would skip them as
ops it does not know) and a guest that never sends `K_DISPLAY` 1 keeps 1.7's rules, so either of
them old leaves modes, cursor and those frames on the device as before (section 7).

**1.7** (additive; no layout change of an existing record): the display's flip over the kernel
ring. A helper that can show a surface sets `KOSM_FEATURE_DISPLAY` (`caps.features` bit 8). To such
a helper the guest kernel may send `K_SHOW` (0x34, kernel ring, `arg` 0): the mapper's mapping id of
a surface, its width, height, pitch and format (BGRA8), and `seq`, which counts the guest's shows
from 1. The helper puts that surface's picture where it puts the device's own frames and answers in
the kernel block: `shown_seq` (line 2, after `kring_tail`; 0 until now) reaches `seq`, `show_refused`
(the word after it) is one more if it showed nothing for the record, and vector 2 is raised either
way. No register is read or written for a frame and the guest waits for nothing but that word. The
device's display stays as it is: the boot screen, copied frames, the mode list, a change of size and
the cursor still go through it, and a guest may go back to its swap command at any frame
(section 7). A helper without the bit never gets the record (it would skip it as an op it does not
know), and a guest kernel that does not know the bit never sends it; both then show through the
device as before.

**1.6** (additive; no layout change of an existing record): a heap of kind `KOSM_HEAP_RANGE`.
`CREATE_HEAP` with `kind` 1 (the byte after `storage_mode`, 0 until now) makes no `MTLHeap` but a
range of the helper's own addresses, `size` bytes (a multiple of 16 KiB, at most the device's
longest buffer, `storage_mode` 0), with nothing behind them. `CREATE_BUFFER` with such a heap's id
makes a buffer over the range's pages from `offset` on (`offset` and `size` multiples of 16 KiB;
shared storage, no copy), counted as a buffer of the helper's own. Metal holds the pages of each such
buffer from its first use; pages no buffer lay over cost nothing. Buffers over the same pages are the
same bytes to the GPU, each at its own address, and a page keeps its bytes until the heap and every
buffer over it are gone. Only `CREATE_BUFFER` may name such a heap (a texture placed in it is
refused with `KOSM_ERR_ID`). A guest sends the kind only to a helper whose device page says 1.6 or
later; the guest kernel is not involved. Use: buffers bound to private memory (section 6).

**1.5** (additive; no layout change of an existing record): a region of kind `KOSM_REGION_PAGES`
(4), guest RAM in pieces. `K_REGION_NEW` then carries in `where` the guest physical address of a
table of `kosm_region_piece` (guest physical address and a count of 16 KiB pages, 16 bytes each) and
in `mapping_id` the number of entries (1..65,536); the table is contiguous guest RAM that only the
kernel writes and that it keeps until the region is freed. The pieces in table order are the
region's bytes; their pages sum to `size`. The helper shows them as one range of its own addresses
and wraps that as the region's one `MTLBuffer`, so everything above the kernel is as for `GUEST`
(section 6). A guest kernel sends the kind only to a helper whose device page says 1.5 or later; a
1.5 helper takes `GUEST` regions as before. A context block may be in pieces too: `K_CTX_OPEN`
with `kind` `KOSM_REGION_PAGES`, `gpa` the table's address and `pad` the number of entries (the one
case where `pad` is not 0).

**1.4**, guest only (no record or helper change): the guest asks `DRM_PVG_BYPASS_OPEN` for 65,536
event slots (was the kernel's default, 4,096), so a program may have 65,472 fences and semaphores
alive at once (was 4,032). The kernel takes up to 1M and the helper only checks the area lies in
the block; a kernel that refuses gets the defaults again (section 5).

**1.4**, guest only (no record or helper change): event slots are used again after their event is
destroyed, each new event counting from the old one's highest value (section 5).

**1.4**, a further addition (no record layout change): `KOSM_FEATURE_SURFACE_RGBA8`
(`caps.features` bit 6). A helper that sets it takes a `CREATE_TEXTURE` of RGBA8 (unorm or sRGB)
over a `SURFACE` region whose format is BGRA8, and the other way round; the texture's bytes lie in
the guest's pages in the texture's own order (section 7). The guest offers an RGBA8 image as a
dma-buf (`DRM_FORMAT_ABGR8888`, the one modifier LINEAR) only when the bit is set; a helper without
it refuses such a texture with `KOSM_ERR_RANGE` as before, and a guest that does not know the bit
never asks.

**1.4**, a further addition (no record layout change): `KOSM_FEATURE_SURFACE_TEXTURE_WIDTH`
(`caps.features` bit 7). A helper that sets it takes a `CREATE_TEXTURE` over a `SURFACE` region
that is narrower than the surface, and the guest then makes the texture as wide as its image, not as
the surface the kernel made wider for its rows (section 7). A helper without the bit gets the
surface's width as before, and a guest that does not know the bit sends the surface's width to
either.

**1.4**, later additions (no record layout change). The helper refuses, with `KOSM_ERR_RANGE`
before any Metal call, a `CREATE_TEXTURE` Metal asserts on: a linear texture over guest memory that
is not 2D, a cube of more than one slice, a 1D or 1D-array texture of more than one level, a depth or
stencil format on a 1D, 3D or texel-buffer texture, a BC format on a 1D or texel-buffer texture
(section 6). A record that names a region the helper does not know gets `KOSM_ERR_REGION`
(section 3); a surface texture may be smaller than its surface (section 7). Guest: a region is
freed only after the helper read the records that name it (section 3); an optimal image that needs
pages is made linear only as one 2D layer, a 2D array of one layer as a 2D texture (section 6).

**1.4** (additive, backward compatible with 1.3): host-side heaps, buffers, and stream additions
for Direct3D executors (`winemetal`):
- `KOSM_OP_CREATE_HEAP` (0x80): creates a placement `MTLHeap` (`storage_mode` 0 Shared or 2 Private).
- `KOSM_OP_CREATE_BUFFER` (0x81): creates a standalone or heap-placed `MTLBuffer`, returning its
  `gpuAddress` in `values[id]`.
- `KOSM_TEXTURE_HEAP` (`1u << 2`) on `KOSM_OP_CREATE_TEXTURE`: places a texture in `KH_HEAP` at
  `memory.region = heap_id`, `memory.offset = offset`.
- `KOSM_REF_BUFFER_BIT` (`1u << 31`) on `kosm_ref.region`: allows `kosm_ref` to name a `KH_BUFFER`
  object id in `CREATE_TEXTURE` (linear / texel-buffer), `S_RENDER_BEGIN` (visibility),
  `S_VISIBILITY_MODE`, `S_COPY_BUFFER`, `S_COPY_BUFFER_TEXTURE`, `S_COPY_TEXTURE_BUFFER`, and
  `S_FILL_BUFFER`. Indirect argument addresses (`addr_check`) also accept `KH_BUFFER` ranges.
- `KOSM_OP_CREATE_ARGUMENT_TABLE`: `arg` (`0..128`) specifies `maxTextureBindCount` (`0` preserves
  1.3 behavior).
- `KOSM_OP_CREATE_RENDER_PIPELINE`: bit 0 of `arg` enables `blend[i].pad` as `MTLColorWriteMask`
  (`0..0xf`). With bit 0 clear, the mask defaults to `MTLColorWriteMaskAll`.
- New/final stream ops: `KOSM_OP_S_FENCE_UPDATE` (0x47), `KOSM_OP_S_FENCE_WAIT` (0x48),
  `KOSM_OP_S_THREADGROUP_MEMORY` (0x74), `KOSM_OP_S_TEXTURE` (0x82), `KOSM_OP_S_FILL_BUFFER` (0x83),
  `KOSM_OP_S_GENERATE_MIPMAPS` (0x84), `KOSM_OP_S_BLEND_COLOR` (0x85),
  `KOSM_OP_S_DISPATCH_GROUPS` (0x86), `KOSM_OP_S_FILL_MODE` (0x87).
- Guest: `S_THREADGROUP_MEMORY` (`arg` the index, `length` in bytes) goes only to a helper of 1.4 or
  later (KosmicKrisp's KK_WORKAROUND_19 sets 16 bytes at index 0 before a geometry or tessellation
  draw's compute work on M1 and M2); towards an older helper the command buffer still fails there.

**1.3**, later additions (no record layout change). The helper takes `CREATE_TEXTURE` type 9
(texture buffer: linear over a region, height/depth/layers/levels/samples 1, `memory.offset % 16 ==
0`, `linear_stride` = the view's byte range ≥ width × bytes, width up to 16384²); atomic usage (0x20)
only on R32Uint, R32Sint, RG32Uint. A `CREATE_VIEW` the helper cannot make fails alone
(`KOSM_ERR_RANGE`/`KOSM_ERR_NO_MEMORY` in its value slot; the context is not refused); a 2D or
2D-array view of a 3D texture names depth planes from `base_layer` at `base_level`, usable only as an
attachment or in copies, its value the 3D texture's resource id; a 3D attachment's `slice` is its
depth plane. `S_DEPTH_BOUNDS` is clamped to [0, 1], min > max is no refusal; a dispatch larger than
its pipeline's `maxTotalThreadsPerThreadgroup` is skipped and counted in `refusals`. A pipeline an
encode thread waits for is built first at user-initiated QoS. A refused context's handed commits
that were not yet submitted complete with `NOT_PERMITTED` without running, so its frees and close are
answered. A long commit is submitted in parts while it is encoded (`GUESTHOUSE_KOSM_SPLIT_ENCODERS`
encoders each, 32 by default, 0 for whole commits): one refused on the way has run up to its last
submitted part, and completes, with an error, only when those parts have. A pass's raster
sample count is its attachments'; a draw whose pipeline's sample count differs is skipped (a pass
count of 1 under 4-sample pipelines restarted the Mac's GPU in the CTS's renderpass group). A draw
whose pipeline was built for other attachments than the pass has is `KOSM_ERR_STREAM`, before any of
it reaches Metal: each of the eight colour slots wants the very format the pass has there (sRGB and
not are two), and none where the pass has none. Depth and stencil are held against it only for a
`CREATE_RENDER_PIPELINE` with a logic operation, whose Metal descriptor names them; elsewhere a pass
may have either. A pipeline that does not rasterize goes with any attachments and any sample count.
One that was to rasterize and names no attachment at all, neither colour nor depth nor stencil, is
skipped and counted in a pass that has colours: a static `rasterizerDiscardEnable` leaves a Vulkan
driver without formats, and that draw is valid. A guest that needs what its vertex function writes
to memory sends a function that returns nothing for it, which does not rasterize. A mesh
draw whose groups a logic pipeline does not take (more threads than its functions allow, or no multiple
of the execution width where `CREATE_MESH_PIPELINE` promised one) is skipped and counted. A binding
that was never set or lies past the table's `max_buffers`, one set to address 0, and a stage without a table lead to memory of the context's
own, zero until the guest writes there: Metal takes none of these. Nor does it take a draw of no
instance or a dispatch with a 0 in its grid, which do nothing here. `S_THREADGROUP_MEMORY` is
`KOSM_ERR_RANGE` past index 30, over `caps.max_threadgroup_memory` and for no multiple of 16 bytes; so is
a dispatch of more than 2^32 - 1 threads in a dimension, counted in whole groups, and a copy between a
buffer and a texture whose buffer offset is no multiple of a texel's or block's bytes. A `CREATE_VIEW` in another format than the texture's,
sRGB or not aside, fails alone when the texture's usage lacks 0x10 (`PixelFormatView`). Every
pass with a visibility region accumulates (`visibilityResultType`): under Metal 4's default reset
about 16,383 results of a command buffer's passes in a row are kept and later ones read 0; the guest
zeroes queries when it resets them. Metal writes a visibility result only below 256 KiB from the start
of the pass's visibility buffer, which is the whole region (or buffer) the pass names; a result's place
further in is taken without an error and the result is lost (the query reads 0). Guest: its occlusion
results lie in regions of their own, pages of 32,768 results (256 KiB); a pass names the page of its
queries as its visibility region and restarts where its queries go on in another page; a pass also
restarts before its 16,000th occlusion query (kept from before the accumulate rule); timestamps carry no record — a resolve names guest memory and the
guest writes the commit's `gpu_end_ns` there, rising per device, all timestamps of one commit equal,
the clock the Mac's GPU end time; the guest asks for 262,144 value slots in `BYPASS_OPEN`; the common
WSI's dma-buf sync check is answered yes, so present puts the queue's `BYPASS_FENCE` on the swapchain
dma-buf and acquire waits on it (without it, KWin and Xwayland showed half-drawn frames).

**1.3** (no layout change of an existing final record): planned stream records made final, their
layouts in the header's last section: `S_DRAW_INDIRECT` (0x6d) and `S_DISPATCH_THREADS_INDIRECT`
(0x76) as `kosm_s_indirect`, `S_DRAW_INDEXED_INDIRECT` (0x6e), `S_DISPATCH_INDIRECT` (0x75),
`S_VISIBILITY_MODE` (0x62, names its result's place in the pass's visibility region, so
`S_VISIBILITY_BUFFER` stays planned and unused), `S_DEPTH_BOUNDS` (0x61, Metal 4's
`setDepthTestMinBound:maxBound:`), `S_COPY_TEXTURE` (0x78, one sample only). Indirect argument
addresses are checked against the context's regions (draw and index addresses still are not,
section 9). Rules: a command buffer the guest could not record whole is never handed over as it is:
its first chunk becomes an empty stream and its commit's feedback says the device is lost (the
helper would read on into a chunk's stale bytes). The helper checks what Metal takes before it calls
Metal: sample counts against the caps, multisampled textures only 2D (array) of one level, no buffer
copies or blits of multisampled textures, a resolve only from several samples into one of the same
format, attachments of one sample count whose levels hold the render area and layers, BC copies on
4x4 blocks, 2D sizes up to 32768 from Apple10 on, and of a pipeline's colour formats that they are
render targets, blend where blending is on, and hold no integers in attachment 0 under alpha to
coverage. `caps.sample_counts` offers 1, 2, 4 and 8 samples
(`GUESTHOUSE_KOSM_MSAA=0`: one only; `GUESTHOUSE_KOSM_SAMPLES8=0`: up to 4; 8 was offered only
with `GUESTHOUSE_KOSM_SAMPLES8=1` until 1.9). A context offers 16
queues (the guest's `KOSM_QUEUES`), the helper starts a queue at its first work. A guest uses the 1.3
records only when the device page's version is 1.3 or later.

**1.2** (room for other guest APIs, after a comparison with DXMT's winemetal for later Windows
guests; nothing on the hot path). Text: the header builds in the kernel unchanged (`__KERNEL__`
includes); the last 64 event slots of a context are the kernel's gate slots (§7); BAR 4 is 32 KiB
without a window and `CLOCK` is a socket message after each `SETUP` (§10); §8's archive is
`MTL4Archive` generations written by `MTL4PipelineDataSetSerializer` one build at a time, the library
cache is keyed by the helper's own SHA-256, the app identity comes from an embedded Info.plist.
`S_COPY_TEXTURE_BUFFER` (0x77) is final, in the form of `kosm_s_copy_buffer_texture`
(`vkCmdCopyImageToBuffer`); new constant `KOSM_GATE_SLOTS` (64); the low id range is for values and
stream-named objects (§3); `DRM_PVG_BYPASS_GATE` hands out the value the kernel writes into the gate
slot (`kosm_drm.h`), and the guest waits for that value.

Layout changes:
- `KOSM_MAX_QUEUES` 4 → 16. `kosm_ctx_header`: `completed[16]` fills line 3 (384) alone; `compl_head`
  moves 416 → 512, `values_seq` 424 → 520, new line 4; size 512 → 640. `kosm_kernel_ctx`: two lines,
  `completed[16]` alone in line 0; line 1 has `events_seq` (128), `values_seq` (136), `consumed`
  (144), `free_done` (152), `state` (160), `closed` (164); size 128 → 256.
- `KOSM_MAX_CONTEXTS` 64 → 256, a fixed constant (no new header word, no variable stride).
  `kosm_kernel_block`: `ctx_wait[256]` from 384, `ctx[]` moves 640 → 1408; size 8,832 → 66,944 (the
  kernel ring follows at `kring_offset`).
- `kosm_k_ctx_open`: new `kind` (72) and `pad` (76), 72 → 80 bytes. `kind` is `KOSM_REGION_GUEST`
  (`gpa` a guest physical address, as before) or `KOSM_REGION_WINDOW` (`gpa` an offset in the BAR
  window), so the block can live in the window. All other offsets unchanged.

Rule changes:
- **The zero rule:** every pad field, reserved word and undefined arg bit is written 0; the helper
  refuses a record with anything else there (`KOSM_ERR_OP`). New meanings for such bits come only
  where 0 keeps today's meaning.
- **Stream dialect:** `S_BEGIN`'s arg is the stream's dialect, `KOSM_STREAM_DIALECT_KK` (0) today;
  the helper refuses a dialect it does not know.
- **Op ranges:** 0x40-0x7f stay KosmicKrisp's stream records; 0x80-0xbf are for API additions
  (`KOSM_OP_API_FIRST`..`LAST`); 0xc0-0xfe reserved and refused; 0xff (`KOSM_OP_EXTENDED`) an escape
  whose second word carries a 16-bit extended op (bits 16-31 zero), counted in the record's length.

**1.1** (after an independent review of 1.0; nothing had shipped):

Layout changes:
- `kosm_caps`: `os_version` (the Mac's macOS) and `pad0` after `max_region_size`;
  `linear_align_log2` moves from 176 to 184; size 816 → 824.
- `kosm_device_page`: new line 2 (256) `allocated_bytes`, `private_bytes` (device-wide budget); new
  line 3 (384) the clock seqlock (`clock_seq`, `host_counter`, `gpu_ts`, `counter_offset`,
  `counter_frequency`); `caps` moves from 256 to 512.
- `kosm_kernel_ctx`: `compl_head` dropped; new `values_seq` (40), `consumed` (48), `free_done`
  (56), `closed` (68); `state` moves to 64; still one 128-byte line.
- `kosm_k_ctx_open`: 24 → 72 bytes, adds `open_serial`, `queues` and the block layout (offsets and
  counts of ring, completion ring, value table, event slots, region table).
- `kosm_k_ctx_close`: adds `open_serial` (4 → 8 bytes).
- `kosm_k_region_free`: adds `free_seq` (12 → 16 bytes).
- `kosm_ctx_header`: line 3 adds `values_seq` (424); line 0 is no longer read by the helper.
- New constants: `KOSM_WAIT_VALUE`, `KOSM_WAIT_CONSUMED`, `KOSM_WAIT_CLOSE`, `KOSM_ERR_TIMEOUT`,
  `KOSM_VALUES_DEFAULT` (65,536), `KOSM_MAX_STREAM_CHUNKS` (1,024), `KOSM_FENCE_TIMEOUT_NS` (30 s).
- `KOSM_OP_QUEUE_WAIT_GATE` is final (`kosm_queue_event`, event = gate slot).

Rule changes: delayed `DESTROY` and a device-wide depth-stencil cache in the guest (§2, §3);
pipeline builds hold their functions and libraries (§8); context close and region free answered in
the kernel block, layout only from `K_CTX_OPEN` (§3, §9, §10); event slots mirrored from Metal's
event notification (§5); publish after every `EVENT_SET`/`QUEUE_*` and before every wait (§5);
helper reads heads, then the kernel ring, then decodes (§5); exported fences fail after 30 s
(§7, §9); W1 rows and counts fixed, W2 at creation for samplers and texel buffer views, W4 gone
(clock in the device page), every wait sleepable and ended by a lost helper (§4); value table 65,536
by default (§3); images that need pages and `VK_IMAGE_CREATE_ALIAS_BIT` (§6); creation worker per
context allowed (§5); `ns_is_os_version_at_least` in the table; completion ring and stream chunk
caps (§2, §5); estimate with 7 commits and re-sent encoder state (§11).

**1.0** the first version.

## 0. Decisions at a glance

| Question | Decision |
|---|---|
| Where calls go | 202 seam functions: 41 become stream records (inside a command buffer), 21 context-ring records, 6 guest-kernel calls, 59 fold into a later record, 50 stay in the guest, 17 read caps, 3 read a value without waiting, 5 may wait. Table in section 13. |
| Object ids | The guest's own, per process, 1..2^20-1, no answer awaited. `DESTROY` only after every command buffer that recorded the id has completed; reuse right after it in ring order. |
| Values only Metal makes | GPU addresses: region base + offset, one base per region, arrives in the region table. `MTLResourceID` of textures, views, samplers: in a value slot by id, read at first need. Both written by the helper when it makes the object, long before the guest usually reads them. |
| Command bytes | Per command buffer in **streams** (chunks of guest memory the guest writes once, no lock); the **context ring** carries only object records and one `COMMIT` per Metal commit. Nothing is copied: the helper reads the guest's bytes in place. |
| Size | CS2 image (the middle case of section 11) **~86 KiB** (68 low, 152 high at 4,000 draws). Section 11. |
| Ring | One ring per process (context), single consumer (the helper's ring thread), producers behind a guest mutex; release/acquire on head and tail; records never wrap; doorbell only when the helper says it sleeps. |
| Doorbell | A write to a page of a new BAR of `pvg-fwd` that QEMU turns into an eventfd (`memory_region_add_eventfd`), the guest never waits on it. |
| Completion | Helper writes `completed[queue]` (commit numbers) into the process's page and the kernel's page, plus a completion record when asked; shared-event values from Metal's own event notification; an MSI on a new vector only when the kernel says a thread or a fence waits. Exported fences fail after 30 s. |
| Memory | Regions: guest RAM, contiguous or in pieces listed in a table (pattern 1), or helper memory shown through the BAR (pattern 2), all `region id + offset`; one `MTLBuffer` per region over the same bytes. Optimal textures are the helper's alone (private memory type, no guest pages). |
| Display | Swapchain images are textures over **surface regions** named by the mapper's mapping id; the helper renders into the guest's surface through its IOSurface; the fence back is `completed[]` turned into a `sync_file` by the kernel. |
| Shaders | The guest compiler's AIR in a metallib via `newLibraryWithData` (MSL text allowed as a second form). Pipelines build async on the helper's own queue at utility QoS by default, ids usable at once, a missing one holds its command buffer on the encode thread, never the ring. |
| Discovery | New ioctls on the guest's pvg DRM node (`linux-pvg`), a kernel ring to the helper, one device page with caps. No new PCI device: `pvg-fwd` gets BAR 4 and MSI vector 2. |
| Errors | One state word per context (`OK`, `REFUSED`, `LOST`, `HELPER_GONE`); the kernel only compares numbers it reads from the helper, in its own block; the helper takes a context's layout only from the kernel. |
| Helper side | A dylib `libkosm_host` built from this Mesa tree (decoder + upstream `bridge/*.m`), loaded by the Rust helper. Section 12. |

## 1. The pieces

```
guest process (KosmicKrisp + bridge/remote)          Mac: guesthouse-pvg-host
  writes streams (chunks) ------------- guest RAM -------> encode thread per queue (libkosm_host)
  writes context ring, ring_head ------ context block ---> ring thread polls, reads, ring_tail
  reads completed[], value slots <----- context block ---- writes when objects/commits are done
  doorbell write (only if sleeping) --- BAR 4 page 0 ----> eventfd -> ring thread wakes
guest kernel (linux-pvg)
  kernel ring: CTX_OPEN, REGION_NEW --- kernel block ----> ring thread drains it first
  sleeps threads, signals sync_files <- MSI vector 2 ----- only when ctx_wait[] says so
```

Four kinds of shared memory (structures in the header):

1. **Device page** (`kosm_device_page`, one a guest, 16 KiB, helper-written, mapped read-only into
   every process): `helper_epoch`, `helper_state`, `helper_sleeping` (the doorbell word, its own cache
   line), the device-wide memory figures (`allocated_bytes`, `private_bytes`), the clock line (so
   W4 needs no message), and the caps (`kosm_caps`): everything `mtl_device_*` and
   `ns_is_os_version_at_least` ask.
2. **Kernel block** (`kosm_kernel_block`, one a guest, kernel-only): the kernel ring, `ctx_wait[64]`
   (kernel-written: who sleeps; 256 contexts), and per context two lines the helper writes (`completed[]`,
   `events_seq`, `values_seq`, `consumed`, `free_done`, `state`, `closed`). The kernel trusts only
   this copy, for fences, sleepers, freeing regions and closing contexts.
3. **Context block** (`kosm_ctx_header` + context ring + completion ring + value table + event slots +
   region table), one a process with a device open, mapped read-write into that process only.
4. **Regions**: guest-visible memory for buffers, linear textures, streams, blobs, query results.

Cache lines are 128 bytes (the Mac's); words of different writers never share a line.

## 2. Records

Every record, in a ring or a stream, starts with one 32-bit header: `op` (bits 0-7), length in
4-byte words including the header (bits 8-15, 1..255), `arg` (bits 16-31, a small operand). Records
are 4-byte aligned; 64-bit values inside records are `kosm_u64` (two words), places in memory are
`kosm_ref` (region, 32-bit offset). All fields little-endian; enums travel as fixed-width integers
with Metal's or Vulkan's values as the seam already uses them (`mtl_*` enums, `MTLPixelFormat`,
`VkCompareOp`, `VkStencilOp`, `VkImageViewType`, pipe swizzles). The header asserts every size and
key offset; it has no implicit padding (`-Wpadded` is silent on aarch64 and x86_64).

**The context ring** (ops 0x01-0x2f) carries: object creation, `DESTROY`, `COMMIT`, queue-level
signal and waits, CPU event sets. **The kernel ring** (0x30-0x3f) carries contexts and regions, and since 1.7 the display's flips (`K_SHOW`), since 1.8 the rest of the display (`K_DISPLAY`, `K_CURSOR`, `K_UNSHOW`).
**Streams** (0x40-0xbf) carry everything recorded into a command buffer.

**Streams.** A Vulkan command buffer's `mtl_*` encoder calls append records to its own stream: a
chain of chunks (guest picks the size, 64 KiB suggested) in a region flagged `KOSM_REGION_STREAMS`.
A chunk ends with `S_JUMP` to the next chunk; the stream starts with `S_BEGIN` (its arg the
stream's dialect, 0 today) and ends with
`S_END`. One thread records one command buffer, so streams need no lock and no atomics. A chunk is
written once and read once by the helper in place: no copy, no intermediate buffer. A stream has at
most `KOSM_MAX_STREAM_CHUNKS` (1,024) chunks; the helper refuses the context at the jump past it, so a
jump cycle cannot keep an encode thread busy.
`S_JUMP` may also name a record in the middle of a chunk, the jump's own chunk included, and the
guest may point a jump it has written somewhere else until the stream is committed. The guest uses
this to run a draw's count predicate, and the compute work of geometry shaders, tessellation and
index buffers that Metal cannot read, before the render encoder it was asked in: a jump stands
before `S_RENDER_BEGIN`, the dispatches are written after the encoder's end with a jump back, and
the first jump is turned to them. The helper counts every jump it takes against the same limit, a
mesh range's body once per replay, so the guest puts none inside a body and stops at half the limit.
`COMMIT` names each command buffer by the place of its first chunk. A stream may be committed again
unchanged (Vulkan's resubmission of a command buffer): the helper encodes it again; the guest does
not re-record. The guest reuses a chunk once `consumed` (context header) has passed the `COMMIT`
that last named it.

**Blobs.** Library bytes (and, planned, texture data for host image copy) lie in a guest region; the
record names them by `kosm_ref` and size; they may be reused once `consumed` passes the record.

**Encoding rules for the guest** (they are what keeps CS2 under 100 KiB):
- Fold descriptors: render pass, render pipeline, depth-stencil, sampler and argument-table
  descriptors are built in the guest and leave as one record when the object is made or the pass
  begins (`S_RENDER_BEGIN` with all attachments, clear values and sample positions).
- Drop what does not change: the guest keeps the encoder's state and sends a state record only when
  the value differs (pipeline, depth-stencil, raster word, stencil refs, bias, viewports, scissors,
  tables, store actions, amplification; a new encoder has one layer with offset 0).
- Short forms: `S_DRAW_SHORT` (12 B), `S_DRAW_INDEXED_SHORT` (16 B: count, first byte from an index
  base slot, base vertex; 4 slots set by `S_INDEX_BASE`), `S_ADDR_DELTA` (4 B: the root table's new
  address as a 14-bit step of 16 B from that binding's last address), object ids below 65,536 in the
  header's `arg` (`S_RENDER_PIPELINE` etc. in 4 B), raster state in one 4-byte word.
- An argument-table binding set outside a command buffer (KosmicKrisp sets the sampler table at
  binding 1 when it makes a command buffer) is kept in the guest and sent as `S_ADDR` at the start of
  each stream that binds the table.
- Labels and debug groups are dropped unless the guest is built with `KOSM_DEBUG` (`S_DEBUG`, planned).
- Depth-stencil states: KosmicKrisp makes and releases a dynamic depth-stencil state while it
  records (`kk_cmd_draw.c`, `kk_cmd_buffer.c`). `bridge/remote` keeps a device-wide cache of
  depth-stencil states keyed by their whole descriptor and hands out the cached object: a
  `CREATE_DEPTH_STENCIL` only for a descriptor never seen, none in a steady image.

**The zero rule.** Every pad field, reserved word and arg bit an op does not define is written 0;
the helper refuses anything else (`KOSM_ERR_OP`), so later versions can give such bits a meaning
where 0 keeps today's. **Op ranges:** 0x01-0x2f context ring, 0x30-0x3f kernel ring, 0x40-0x7f
KosmicKrisp's stream records, 0x80-0xbf API additions (records other guest APIs need, given out by
minor versions), 0xc0-0xfe reserved, 0xff an escape with a 16-bit extended op in the next word.

**Helper rules for reading** (records are in memory the guest can still write): copy each record
(at most 1020 B) into the helper's own memory before checking it; check op, length, zero rule, ids (range,
existing, right kind), refs (region known, `offset + size` inside it), counts and enums against
what Metal accepts, before any Metal call. Anything wrong refuses the context (section 9), never
crashes the helper.

## 3. Objects: ids and lifetime

- The guest chooses every id (`kosm_*`'s `id` fields), per context, from 1 to `KOSM_ID_MAX`
  (2^20 - 1). One id space for all kinds; the helper's table remembers the kind and refuses a wrong
  one. Objects that carry a value back (textures, views, samplers; texel-buffer views are textures)
  take ids below `values_count` (`KOSM_VALUES_DEFAULT` 65,536, a 1 MiB table; set at open, sent in
  `K_CTX_OPEN`). CS2 had 15,780 numbered objects at most on the PVG path, where views took a number
  only when read; under Kosmodrom each texture, view and sampler takes one at creation. When none is
  left, the guest fails the create with `VK_ERROR_OUT_OF_DEVICE_MEMORY` (no record is written).
  The low range is "values and stream-named objects": pipelines and depth-stencil states take low
  ids too, so that streams name them in the 4-byte forms; their value slots stay unused.
- Objects the helper makes: textures, views, samplers, libraries, functions, render and compute
  pipelines, depth-stencil states, argument tables, fences, events, shared events, counter heaps.
  Everything else at the seam is guest-only: buffers (region + offset), heaps (ranges of regions),
  descriptors of all kinds, commit options, command buffers and allocators (streams), queues (an
  index 0..15), residency sets (the helper keeps every region and private texture of a context
  resident by itself), the compiler.
- **Creation** never waits. The record goes into the ring and the guest goes on; later records may
  name the id at once, because the helper reads the ring in order.
- **Destroy, guest side.** When the guest's own count of an object reaches zero (`mtl_release`),
  the object is not yet destroyed: KosmicKrisp releases objects while command buffers that named
  them are still being recorded or are not yet committed (dynamic depth-stencil states,
  `kk_cmd_draw.c`, `kk_cmd_buffer.c`). So `bridge/remote` keeps, per helper object,
  the last command buffer (stream) that recorded its id, and writes `DESTROY` (up to 250 ids in one
  record) only when that command buffer has completed, or was reset or freed without a commit. Until
  then the id is not free.
- **Destroy, helper side.** The helper takes the id out of its table when it reads `DESTROY`, and
  releases the Metal object when every commit read before that `DESTROY` has completed and no
  pipeline build holds it (§8) (Metal 4 command buffers do not retain resources, so the helper keeps
  a list per queue keyed by commit number).
- **Reuse.** The guest may give the same id to a new object right after writing `DESTROY`: the
  helper sees destroy and create in ring order, and by the guest rule above no stream that names the
  old object is still to be decoded. Value slots tell new from old by `serial` (next section), never
  by id.
- Regions are the kernel's: it picks their ids, announces them (`K_REGION_NEW`) and frees them
  (`K_REGION_FREE`, with `free_seq` counting frees per context from 1) after the process freed them
  or is gone. The helper releases a region's `MTLBuffer` or surface texture when the commits read
  before the free have completed, then writes `free_done = free_seq` into the kernel block's line for
  the context (in order: it holds a later value back until the earlier ones are released). The
  kernel keeps the pages until `free_done` reaches the free's `free_seq` (`KOSM_WAIT_CLOSE`), and
  never trusts the process-writable `kosm_region_slot.status` for that. A surface is thus never
  written after the guest freed it.
- **A region's free never overtakes a record written before it.** The free goes through the
  kernel ring, and the helper drains the kernel ring in each pass before it decodes the context
  rings; a `CREATE_TEXTURE` that names the region and is still unread would find it gone (or, once
  the kernel gave the id again, another region). So the guest frees a region (a surface, a dumb or
  imported buffer, a region of its own) only after the helper's `ring_tail` passed the last record
  that names it: it keeps that position per heap and waits for it, a pass of the helper at most,
  ending the wait when the context is lost or the helper gone, and after 5 s anyway
  (`kosm_ring_read_wait`). A record that names a region the helper does not know gets
  `KOSM_ERR_REGION` ("region N not known"); the helper first drains the kernel ring once more and
  decodes the record again, for a region announced after the pass's drain.
- **Close.** When a process closes its device, the kernel writes `K_CTX_CLOSE` with the context's
  `open_serial`. The helper stops reading its ring, lets its commits finish, releases its objects
  and regions, writes nothing more into the block, then writes `closed = open_serial` in the kernel
  block. Only then the kernel frees the context block and the regions. If the helper is gone, its
  Metal work died with it and the kernel frees at once. (Guesthouse's helper takes the context out
  of its ring thread's tables at `K_CTX_CLOSE` and does the rest on a thread of its own, so a close
  that waits for its commits holds no other record of the kernel ring, `K_SHOW` among them.)
- **Layout.** The helper takes a context block's layout (offsets and counts of ring, completion
  ring, value table, event slots, region table) only from `K_CTX_OPEN`, checks every area lies
  inside the block and none overlaps another, and never reads the process-writable header line 0.
  Every index the helper writes at (value slot, event slot, region slot, completion record) is
  checked against those counts.

## 4. Values the host makes, and every wait that remains

The first rule: no round trip a call. These are all the places where the guest reads something
only the Mac knows, and what happens when it is not there yet.

| | What | How the guest knows it | When it can wait | Why not per image |
|---|---|---|---|---|
| — | caps (`mtl_device_*` limits, features, linear alignment per format, timestamp frequency) | device page, filled once at helper start | the kernel's probe waits for `magic` once a boot | once a boot |
| W1 | GPU address of a buffer | region `gpu_base` + offset (`kosm_region_slot`) | if the region is new and its slot not filled yet. `kk_bo.c` reads the address right after a heap is made, so **every heap with a region of its own waits once at allocation**: heaps larger than an arena, exported memory, query tables; and **imports that are not surfaces** (`kk_device_memory.c`). Arena heaps wait only if the spare arena was not ready | the guest sub-allocates heaps in arena regions and asks for the next arena when the last has less than a quarter free; own-region allocations happen at load or swapchain time, ~3-50 µs each |
| W2 | `MTLResourceID` of a texture, view or sampler | value slot at the id, valid when `serial` matches | if the helper has not read the create yet. **Image views:** at the first descriptor write (read lazily, as on the PVG path). **Samplers** (`kk_device.c`), **texel buffer views** (`kk_buffer_view.c`) and **WSI planes** (`kk_wsi.c`): right after the create, so the wait is the helper's record latency | the create leaves at once with a doorbell; ~1 object made an image in CS2's steady state, so at most ~1 short wait an image (µs while the helper polls, ~50 µs when it slept), in the middle of recording if that object is a texel buffer view. A burst of image views at map load waits once for everything before it; samplers and texel buffer views wait one by one. The one wait outside a Vulkan sync point (section 14) |
| — | `mtl_device_current_allocated_size` | `allocated_bytes` in the context header | never | a number, may be a frame old |
| — | shared event value (`get_signaled_value`) | event slot, max with the guest's own last set | never | |
| — | command buffer done, feedback | `completed[queue]`, completion records | only at Vulkan waits (W5) | |
| — | sizes of textures and buffers in memory | guest rules: linear textures exact (stride from caps alignment), private textures a model for accounting only (the helper places them itself), buffers `caps.buffer_align` | never | |
| W3 | `mtl_texture_get_bytes` (host image copy to memory) | `TEXTURE_READ` (planned) into a blob, wait for `consumed` | always | not in frames (CS2: none); write direction never waits |
| (W4) | `mtl_device_get_gpu_timestamp` | since 1.1 computed: guest counter + the device page's clock line (seqlock), no message | never | |
| W5 | Vulkan's own waits: fences, semaphores, queue/device idle, query results with WAIT, present wait | spin briefly on the slot, then `DRM_PVG_BYPASS_WAIT` | by definition | the application's sync points (~5 an image in CS2) |
| W6 | ring or chunk pool full; commits awaiting feedback at `compl_count` | spin, doorbell, then `DRM_PVG_BYPASS_WAIT` (`KOSM_WAIT_CONSUMED`, `KOSM_WAIT_COMPL`) | only when the helper is a whole ring behind | ring holds control records only (~1 KiB an image), streams live in chunks |

Nothing else in the table of section 13 waits. Pipeline and library failures do not come back to the
call (section 8).

**Every wait ends.** Before any wait W1-W6 the guest publishes `ring_head` and rings the doorbell if
the helper sleeps (§5), so the record it waits for is on its way. A wait spins a short while (W1
and W2 up to 100 µs, as the ring thread answers a create in a few µs and the sleep and interrupt cost
~85 µs; the others not at all by default), then sleeps in `DRM_PVG_BYPASS_WAIT`: W1 and W2 on
`KOSM_WAIT_VALUE` (the helper bumps `values_seq` after writing any value or region slot and
interrupts if the bit is set), W5 on queue or event, W6 on consumed or completions (the helper
interrupts when it moves `consumed` and the bit `KOSM_WAIT_CONSUMED` is set). Every spin iteration
and every wake checks the context's `state` and the device page's `helper_state` and
`helper_epoch`: any change ends the wait with `VK_ERROR_DEVICE_LOST`. The kernel ends every sleeper
when it marks a context `HELPER_GONE` or `LOST`.

**Per-image system work that is not a wait** (presentation through KMS or a compositor): one
`BYPASS_FENCE` ioctl (present fence out), one `BYPASS_GATE` ioctl (acquire fence in, when the
compositor hands one) and up to one interrupt (for that fence). These are syscalls of the guest,
not round trips to the helper.

## 5. Ring, doorbell, completion

**Context ring.** `ring_size` bytes (power of two, 64 KiB suggested) at `ring_offset`.
Positions are byte counts that only grow; the index is `pos & (ring_size - 1)`. Producer: any guest
thread, behind one mutex a context (ring writes are a few an image: creates, commits, signals; the hot
path writes streams). It writes the record bytes, then `ring_head` with store-release (`stlr`). Room:
`ring_head - load_acquire(ring_tail) + len <= ring_size`. A record never wraps: if it does not fit
before the end, the producer writes `PAD` with length 0 ("to the end") and starts at 0. Consumer: the
helper's ring thread, `load_acquire(ring_head)`, reads, then `ring_tail` store-release. `consumed`
(also helper-written) is the position up to which records and the streams they name are decoded.

**Batches and publishing.** A batch is whatever lies between two head updates. The guest publishes
`ring_head` (then rings the doorbell if `helper_sleeping`) after every `COMMIT`, `EVENT_SET`,
`QUEUE_SIGNAL`, `QUEUE_WAIT` and `QUEUE_WAIT_GATE`; after every create whose value it will read
(textures, views, samplers); before every wait W1-W6; and otherwise at most every 16 records. No
record that work on the Mac or a guest wait depends on stays unpublished (a CPU signal with nothing
after it would otherwise deadlock a wait-before-signal).

**Order of the helper's pass.** In each pass the ring thread first reads every context's
`ring_head` (load-acquire), then drains the kernel ring, then decodes each context up to the head it
read. A process publishes a record naming a region only after its ioctl returned, and the kernel
wrote `K_REGION_NEW` before returning, so the region is known when the record is decoded. Before it
refuses a record for an unknown region, the helper drains the kernel ring once more.

**Doorbell.** The helper's ring thread polls all contexts while work comes (spin ~100 µs, then
short naps; the helper tunes it), and before it sleeps: `helper_sleeping = 1`, full
barrier, re-reads every context's `ring_head` and the kernel ring's head; only if nothing is new it
waits in `poll` on the doorbell eventfd. The guest, after its store-release of `ring_head`: full
barrier, and if `helper_sleeping` reads 1 it writes any value to the doorbell page (BAR 4 page 0,
mapped into the process). QEMU has that page as an ioeventfd (`memory_region_add_eventfd`, handled by
QEMU itself under HVF): the write is one exit and an eventfd write, the guest does not wait for the
helper. The helper clears `helper_sleeping` when it wakes. No wake is lost: either the helper's
re-read sees the new head, or the guest's read sees `sleeping`. Kernel-ring writes follow the same
rule.

**Completion.** For every `COMMIT` the helper, when Metal's feedback for it arrives:
1. writes `completed[queue] = commit_no` (store-release) into the context header and the kernel
   block's line for the context; commits on one queue complete in order (the helper holds back a
   later feedback until the earlier ones are written);
2. if `KOSM_COMMIT_FEEDBACK` was set, writes a `kosm_completion` (GPU start and end in ns, error) to the
   completion ring and bumps `compl_head`. The guest keeps at most `compl_count` commits with
   feedback in flight (W6), so the completion ring never overflows;
3. full barrier, then reads `ctx_wait[ctx]`; if non-zero it raises MSI vector 2 (through its socket
   to `pvg-fwd`, like the PVG device's interrupts today), at most once per pass over its completions.

Metal keeps the feedback of a commit back while a wait queued behind it is not over, though the work is
done. So before a `QUEUE_WAIT` or `QUEUE_WAIT_CTX` the helper puts an empty commit of its own when the
queue has a commit that is not complete: a guest may wait for that one first and end the wait then.

**Shared events.** Event slots are not written from commit feedback (a submit with only waits and
signals has none, and a queue wait between commit and signal would make the copy early). For every
`QUEUE_SIGNAL` on a shared event and every `EVENT_SET` the helper registers Metal's own notification
for that value (`MTLSharedEvent notifyListener:atValue:block:`); the block writes
`slot = max(slot, signaledValue)` (store-release), bumps `events_seq` in both copies and, if
`ctx_wait` has `KOSM_WAIT_EVENT`, raises the interrupt.

**An event slot is used again.** A context has `events_count` slots (4,096 by the kernel's default,
65,536 as the Linux guest library asks; the last 64 the kernel's), and every Vulkan fence and
semaphore is a shared event, so a program that makes one an image would run out. The guest hands a slot to a new event once the event that had it is
destroyed. Because the helper only ever raises a slot, the old event's value stays in it; the new
event therefore counts from `base`, the highest value the old one was ever set or signalled to
(which bounds what records still on their way can write): the guest adds `base` to every value it
sends for the event (`EVENT_SET`, `QUEUE_SIGNAL`, `QUEUE_WAIT`, `DRM_PVG_BYPASS_WAIT`) and takes it
from every value it reads. Two events may so name one slot for a while (the old one's `DESTROY` is
delayed, section 3); the helper needs no change for that. A slot whose event was taken beyond 2^62
is not used again.

The guest runs KosmicKrisp's feedback callbacks (device-lost check, release of re-recorded command
buffers) from the completion ring: at each submit, at each wait, and in a drain thread that sleeps in
`DRM_PVG_BYPASS_WAIT` (`KOSM_WAIT_COMPL`) only while callbacks that must run in time are outstanding.

**Sleeping guest threads.** `DRM_PVG_BYPASS_WAIT(ctx, what, index, value, timeout)` in the kernel:
check the kernel block (`completed[]`) or the event slot; set the bit in `ctx_wait[ctx]`; full
barrier; check again; sleep on the context's wait queue. The interrupt handler wakes every context
with a bit set; each sleeper checks again. The bit is cleared when no one waits. Interrupts are thus
sent only while someone sleeps; a game that waits on fences at most once an image costs at most one
interrupt an image. On HVF the MSI reaches a vCPU in WFI through QEMU's kick, as the PVG device's do.

**Processes and queues.** One context (block, ring, completion ring) per process that opens a device,
up to 256 a guest (`KOSM_MAX_CONTEXTS`). One ring per context, shared by its queues (KosmicKrisp makes one); `COMMIT` and
queue records carry the queue index; `completed[]` has one word per queue. The helper has one ring
thread for all contexts and one encode thread per context queue: the ring thread reads records,
makes objects and hands `COMMIT`s and queue records to the queue's encode thread in order; encoding
(Metal's own CPU work, ~90 % of the cost) runs there, so a slow encode never stops the ring.
An encode thread encodes ahead of Metal: it waits only when 128 of its queue's commits have not
completed (it was 8); behind that wait the ring fills, which is the queue's back pressure (W6).
The helper may also make objects on a creation worker per context (so one process's library-heavy
load does not delay another's commits); that is the helper's choice, as long as a context's records
take effect in ring order (a `COMMIT` is handed on only after the creates before it are done, a
value slot is written only after its object exists).

## 6. Memory

- A **region** is a range of memory both sides see: `K_REGION_NEW` with `kind`
  `GUEST` (contiguous guest RAM at a guest physical address, 16 KiB aligned, pattern 1),
  `WINDOW` (memory the helper made and QEMU shows through BAR 4, pattern 2), `SURFACE` (a mapper
  surface, section 7), or `PAGES` (1.5: guest RAM in pieces, below). Size a multiple of 16 KiB, at
  most 4 GiB - 16 KiB. Only pattern 1 is built; nothing above the kernel would change with pattern 2.
- **Regions in pieces (`PAGES`).** Contiguous guest RAM in a game's sizes is to be had only from a
  reservation made at boot (Linux: CMA, `cma=` on the kernel's command line), which is lost to the
  rest of the guest, too small for one game and too large for the next. A `PAGES` region is made of
  whatever runs of pages the guest's allocator has (Linux: 2 MiB where there are such, down to
  16 KiB), so it needs no reservation and its pages go back to the guest when it is freed. The
  kernel lists the runs in a table (`kosm_region_piece`: guest physical address, pages of 16 KiB;
  `K_REGION_NEW.where` the table's address, `.mapping_id` its entries). The helper copies the
  table, checks every piece (16 KiB aligned, guest RAM, pages summing to the size), and maps the
  pieces a second time, one after the other in a range of its own (`mach_vm_remap`, shared, no
  copy: 0.9 µs a piece, 3.5 ms for 64 MiB in 16 KiB pieces); a table or piece it cannot take gets
  `KOSM_ERR_REGION` in the region slot. From there the region is as a `GUEST` one: one `MTLBuffer`
  over the range, one GPU address, streams and blobs read in place. The process maps the same
  pieces in a row through the DRM node.
- **A buffer object's pages as a region.** `BYPASS_REGION` of kind `GUEST` with the handle of a
  surface buffer (`PVG_FEATURE_BO_MEMORY`) announces that buffer's pages as a `PAGES` region with
  `KOSM_REGION_IMPORTED`; nothing is new for the helper. So a dma-buf that is no BGRA8 picture comes
  in: KosmicKrisp makes the planes of a video frame linear textures (R8 and RG8, or R16 and RG16) at
  their offsets in it. The kernel refuses a buffer that the helper knows as a surface, whose content
  may lie in memory of the helper's.
- The helper wraps a GUEST, WINDOW or PAGES region as one `MTLBuffer` over the same bytes
  (`newBufferWithBytesNoCopy`, storage shared, default cache, untracked) and writes its
  `gpuAddress` into the region slot. Buffers are `region + offset`; their GPU address is base +
  offset; their CPU pointer is the process's mapping (`mmap` of the region through the DRM node) +
  offset. Coherent both ways without flushes.
- **Buffers in private memory** (1.4 records, 1.6 heaps). A buffer bound to memory of the pageless
  type has no region; the guest gives it bytes the helper owns, in one of three ways
  (`KOSM_PRIVATE_BUFFERS` in the guest's environment):
  - `pages`, the default with a 1.6 helper. The memory is a heap of kind `KOSM_HEAP_RANGE`, made at
    the first buffer bound to it that needs an address. Buffers wholly inside a 2 MiB aligned slab
    share one on-demand `CREATE_BUFFER` for that slab (clamped at the range end; disabled with
    `KOSM_RANGE_SLABS=0`); buffers crossing a slab boundary or larger than 2 MiB get a `CREATE_BUFFER`
    over the exact 16 KiB pages they cover. Because both cover pages of the same `KOSM_HEAP_RANGE`,
    buffers bound over the same bytes share them however they overlap and whichever came first, and
    bytes stay when a buffer goes, as Vulkan promises, while untouched slabs cost nothing.
  - `heap`, the default before 1.6. One private buffer as large as the whole memory, made at the
    first buffer bound to it, each bound buffer at its offset in it. The same promises, but Metal
    backs a private buffer (and a private placement heap, and a buffer over untouched pages) whole
    once one byte of it is used (8 private buffers of 256 MiB with 16 MiB written in each: 2,077 MiB
    of footprint), so a game that makes its pools of this type for textures and buffers alike
    weighs on the Mac a second time (Counter-Strike 2: 2.1-2.4 GB in 12-13 such buffers).
  - `own`. Each bound buffer gets bytes of its own size apart from the memory (up to 1 MiB a range
    of a 4 MiB private buffer that such buffers share, above that a buffer to itself). As light as
    `pages`, on a 1.4 helper too, but two buffers bound over the same range do not share bytes and
    bytes do not outlive the buffer bound there
    (`dEQP-VK.memory.binding.aliasing.suballocated.buffer_*` and the `maintenance6` twins fail).

  In each way the buffer's GPU address and its place in copies and linear textures
  (`KOSM_REF_BUFFER_BIT`) are those of the helper buffer it lies in.
- **Arenas.** The guest suballocates heaps up to 32 MiB from 64 MiB regions. Larger heaps get
  their own region. By default the driver tries to reserve the next arena when every arena
  is over 75% full. An empty arena is returned unless it is the last one. On Linux,
  `KOSM_COMPACT_ARENAS=1` at device creation selects 32 MiB regions when fewer than two arenas
  are live. If the first heap on the device is at most 64 KiB after page alignment, the first
  region grows by its size so that a full 32 MiB still fits after the device table. Compact
  clients grow on demand at all sizes, so a new arena can incur a W1 wait. The 32 MiB heap
  limit stays the same.
  On 32-bit Windows the guest uses 4 MiB arenas without advance allocation and gives heaps of
  2 MiB or more their own region.
- **Textures.** Linear textures (tiling linear, texel buffers, staging) are made over the region's
  `MTLBuffer` at the offset with the row stride (`newTextureWithDescriptor:offset:bytesPerRow:`), same
  bytes. Optimal textures live in memory the helper owns alone (`KOSM_REGION_PRIVATE`): the guest
  offers a memory type without host access for them (the pageless type,
  `mtl_device_has_pageless_heaps`), keeps an accounting size from its own model, and the helper places
  them in its own private heaps with Metal's true size. Aliasing two optimal images in one memory
  range gives each its own storage (correct for Vulkan's undefined-contents rule, more memory).
- **Optimal images that need pages** (exported memory, host image transfer: the cases where
  `vulkan/kk_image.c` keeps them out of the pageless type) cannot be private. The guest makes them
  linear over a GUEST region when Metal can place the texture over a buffer: type 2D, one layer,
  one mip level, one sample, a colour format that is not compressed and not depth or stencil (and
  not a format with `linear_align_log2` 0xff). A 2D array of one layer (a 2D image that may be an
  input attachment) is made a linear 2D texture; it is read only through views, and Metal makes
  2D-array views of it. The helper refuses a linear 1D or 2D-array texture with `KOSM_ERR_RANGE`
  (Metal asserts on it: "Linear texture: must be of type MTLTextureType2D"), so the guest makes
  none: binding a 2D-array image of more layers fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY` (its
  format properties still offer it). Every other such image is refused: its format reports
  no export or host-transfer support (`vkGetPhysicalDeviceImageFormatProperties2`), so a correct
  application never asks.
- **`VK_IMAGE_CREATE_ALIAS_BIT` is not offered** (it needs shared contents between
  aliased images, which separate private storage cannot give).
- **Budget.** `mtl_device_current_allocated_size` reads the device page's `allocated_bytes`, all
  contexts together (Metal's `currentAllocatedSize` of the helper's device, which includes the
  private textures), so KosmicKrisp's 95 % rule (`vulkan/kk_bo.c`) holds across processes. What a
  process has placed in its private memory is therefore in that figure already: the guest counts
  the larger of `allocated_bytes` and its own private memory, not their sum
  (`kk_device_memory_held`; the sum refused a game at a third of the working set). The device
  page's `private_bytes` is not written by the helper so far and reads 0. What a Linux guest is
  told: the heap of guest pages by the guest's own memory (a quarter of it), the private heap as
  what the working set has beyond the guest's memory and its host-memory window, and no less than
  the other heap (`vulkan/kk_guest_heap.h`, `vulkan/kk_physical_device.c`, `kk_guest_heap` and `kk_get_texture_heap_size`).
- **Not offered:** `mtl_new_buffer_with_bytes_no_copy` on process memory (`VK_EXT_external_memory_host`):
  a process's pages are not the kernel's to pin and list (a `PAGES` region of pinned process pages
  would be the way).
- Guest physical addresses come only from the kernel, never from a process: a process can name only
  regions its kernel made for it. A `PAGES` region's table is the kernel's memory too.

## 7. Display

- A swapchain image is a texture (`CREATE_TEXTURE`) over a `SURFACE` region. The kernel makes the
  surface as today (mapper surface through PVG, now **mapped at creation**, not at first show) and
  announces it with its mapping id, size, pitch and format. The helper takes the surface's IOSurface
  by mapping id and makes the texture on it (`newTextureWithDescriptor:iosurface:plane:`); the
  pixels land in the guest's pages, no copy (9 µs Mac CPU an image at 1920x1080). Dumb buffers
  and imported dma-bufs that are surfaces take the same way (`K_REGION_NEW` with `IMPORTED`).
  The texture may be smaller than the surface (a surface is as wide as the next multiple of four
  pixels, so a 1x1 image lies in a 4x1 surface and one of 1249 in 1252); it starts at the surface's
  first texel and keeps its pitch. With `KOSM_FEATURE_SURFACE_TEXTURE_WIDTH` the guest makes the
  texture as wide as the image: a sample counts in the texture's width, so over the whole surface
  the image's column x is read at x * surface width / image width, up to three pixels right of its
  place, and an X server that copies by sampling (glamor) moves the picture with every copy. Without
  the bit the guest makes it the surface's width, which every helper takes.
  The texture's format is the surface's or its sRGB twin; with `KOSM_FEATURE_SURFACE_RGBA8` it may
  also be RGBA8 over a BGRA8 surface (every surface the kernel makes is BGRA8). Metal lays a texture
  of any format of four bytes an element over an IOSurface and writes its bytes in the texture's
  order, so such a surface holds R, G, B, A: a dma-buf of `DRM_FORMAT_ABGR8888` to whoever maps it or
  takes it in (GBM's buffers for Chromium's canvases). The display takes a surface as BGRA8, so a
  swapchain image stays BGRA8.
- **The flip (1.7, `KOSM_FEATURE_DISPLAY`).** Rendering lands in the surface without a copy, and
  what was left on the device was the flip itself: a swap command on its first ring that waits for
  the device, and the device's interrupt with its register reads. With the feature the guest kernel
  writes `K_SHOW` for a frame whose buffer is a surface and rings the doorbell if the helper sleeps;
  it waits for nothing. The helper checks the record (a mapping id the mapper knows, the size and
  pitch the mapper's IOSurface has, BGRA8, the size of the picture it publishes now) and copies the
  surface on the GPU into the frame it hands to whoever shows the guest's screen, exactly where the
  device's own frames go. Then `shown_seq` reaches the record's `seq` and vector 2 is raised: the
  guest's flip logic takes that as the device's "frame shown" word. A record that fails a check
  shows nothing, counts in `show_refused` and is answered the same way; the guest then sends its
  next frame through the device's swap command, which also tells the helper the picture's size
  again. Of records that pile up only the newest is shown, and only the newest `seq` is answered.
  Rules for the guest: `K_SHOW` only for a surface of the size the device's display last swapped
  to (a change of size, and the first surface after a copied frame, go through the device, so the
  mode and the helper's frames follow as before); when it stops using `K_SHOW` it swaps the
  device's display to the surface on show, so the device's own picture is current again. The
  helper never reads a `K_SHOW` surface after a later frame of either kind was shown. The cursor,
  the mode list and copied frames (the console) are the device's as before.
- **The whole display (1.8, `KOSM_FEATURE_DISPLAY_ALL`).** What 1.7 left on the device were commands
  too: a swap for each copied frame and for the first frame of a size, the cursor's glyph, show and
  place, the acknowledgement of a mode list, and one swap now and then so that the device would
  unmap surfaces the helper still kept a texture of. A guest kernel that wants none of them says
  `K_DISPLAY` with `take` 1 once its display is up (and 0 when it wants the device back). From then:
  - every frame is a `K_SHOW`, the path's own surface with the copied picture included. The helper
    makes the frames it hands out anew when a record's size is not theirs; the device's display is
    not told and keeps whatever it last showed. A record the helper cannot show (no such mapping
    any more, Metal refused) counts in `show_refused` as before, and the guest sends its next frame
    as a `K_SHOW` again; only after three refusals in a row does one frame go through the device.
  - the cursor is `K_CURSOR`: the place of its hot spot and whether it shows, in each record, and
    its picture when that changed. The picture lies in contiguous memory of the kernel's own; the
    helper checks its address (16 KiB aligned guest RAM, all of the picture's pages) and the size
    (1..256 a side, the hot spot inside) and copies width x height x 4 bytes before it goes on, so a
    later picture written into the same memory can at worst be seen torn for the one record that
    follows anyway.
  - a surface that was shown and is given up is told with `K_UNSHOW` before the mapper is asked to
    unmap it. The helper keeps textures over the surfaces it last copied from, and the mapper
    refuses to unmap a surface something still uses; with the record the helper drops its texture,
    and the guest's next try at the mapper (it asks again after 20 ms, then twice as long each
    time) finds the surface free. No frame of the device's is needed for that any more.
  - the mode list is the kernel block's: the helper writes it whenever the window's size or the
    list changes, and at once when it takes `K_DISPLAY` 1, and raises vector 2; the guest reads it
    under `modes_seq`, checks every mode (1..16384 a side) and takes the first as the preferred
    one. The helper hands the device's display no list while the display is taken, so no mode
    event and no acknowledgement pass through the device; at `K_DISPLAY` 0, or when the guest sets
    up anew, it hands the device the newest list.
  What is still Apple's device then: the mapper (a surface is mapped once when it is made and
  unmapped once when it is freed, on the mapper's own ring), the firmware's picture before the
  kernel driver, and the device object in the helper that both hang on.
- **Surfaces of the helper's own keeping (1.9, `KOSM_FEATURE_SURFACES`).** The mapper is the last
  of these that a running guest needs, and it is only a way to name pages. With the feature the
  guest kernel names them itself: `K_SURFACE_NEW` carries the surface's id, size, pitch and format
  and a table of its pieces (the kernel's own contiguous memory, kept until the free is answered).
  The helper copies the table, checks every word (an id not in use, 1..16384 a side, BGRA8, a pitch
  that holds the width and is a multiple of the format's linear alignment, rows within the size,
  pieces that are guest RAM and sum to the size) and maps the pieces in a row
  (`mach_vm_remap`, as for a `PAGES` region: about 1.8 µs a 16 KiB piece on an M5, 0.9 ms for
  1920x1080). A surface it cannot take stays unknown, and whatever names it later is refused.
  - A `SURFACE` region whose `mapping_id` has `KOSM_SURFACE_OWN` is held against the surface (same
    width, height, pitch, format and size). The helper makes a buffer of that region's over the
    surface's range and lays the region's textures on it
    (`newTextureWithDescriptor:offset:bytesPerRow:`, offset 0, the surface's pitch): render target,
    sampled, the source or target of a copy, in BGRA8, RGBA8 or their sRGB forms, narrower than the
    surface if the guest says so, as over an IOSurface. Probed on an M5 with macOS 27.2 from 1x1
    to 16384 a side and under Metal's debug layer: what one buffer's texture renders, the guest
    reads in its pages and a texture over another buffer of the same pages samples, with no copy
    and no flush. Two contexts that hold the same surface (a client and the compositor) each have
    a region, a buffer and textures of their own over the same pages. The buffer is not the
    region's `MTLBuffer` in the sense of section 6: a ref into a surface region is still refused.
  - `K_SHOW` with such an id is checked by the helper itself (the surface is kept, and has the
    record's width, height and pitch); the display's copy reads it through a texture of its own
    over a third buffer, made at the surface's first show and kept until its free.
  - Each buffer holds the surface's range until Metal has let go of it, which is after every
    texture over it is released and every command buffer that used one is done. A residency set
    holds what was taken out of it until it is committed, so the helper commits a context's set
    when it releases what the context destroyed, not only at that context's next `COMMIT`: a
    context that goes quiet would otherwise keep a surface's pages from the guest for as long as
    it is quiet. `K_SURFACE_FREE`
    takes the helper's own hold away; when the last hold goes the range is given back and
    `free_done` is written, in the records' order. The kernel frees a surface only after every
    region over it was freed and answered, so what can still hold it then is the display's copy
    of a frame on its way.
  What is still Apple's device then is nothing a running guest uses: on the ParavirtualizedGraphics
  device a kernel with a switch for it (`pvg.kosm_surfaces=1` in Guesthouse's driver) sends the
  mapper no command, and the device with Kosmodrom's part alone (section 10) has no mapper.
- **Fence helper to guest.** `mtl_device_get_last_fence` asks the kernel for a `sync_file` of
  (context, queue, last `commit_no`); the kernel signals it from its interrupt handler when
  `completed[queue]` reaches it. Mesa's WSI puts it on the dma-buf as today, so KMS and KWin wait for
  the helper. **Bound:** a fence the kernel exported and that is not signalled after
  `KOSM_FENCE_TIMEOUT_NS` (30 s: a held pipeline build, a hung helper, or a commit number never
  written) is signalled with an error (`-ETIMEDOUT`), and the kernel marks the context `LOST`
  (`KOSM_ERR_TIMEOUT`) in the process's header and ends its sleepers; the compositor and KMS go on. A GPU blit into the surface is the fallback inside the helper; the protocol does
  not change.
- **Fence guest to helper.** `mtl_device_add_fence_in` gives the kernel a `sync_file`
  (`DRM_PVG_BYPASS_GATE`); the kernel picks a gate slot and returns it with a value (the slot's own
  count, one more than its last use), writes that value into the slot when the fence signals and
  rings the doorbell; the guest writes `QUEUE_WAIT_GATE` (slot, value) before the queue's next
  `COMMIT`; the helper's encode thread holds that queue's later commits until the slot has reached
  the value. The ring goes on.
- **Gate slots are the kernel's:** the last 64 event slots of a context (`events_count - 64` to
  `events_count - 1`) belong to the kernel for `BYPASS_GATE`; the guest library never uses them for
  its shared events. The kernel frees a gate slot as soon as its fence has signalled and it has
  written the value; because a slot's values only grow, a later gate on the same slot can never be
  opened by an earlier value, so reuse is safe without waiting for the helper.

## 8. Shaders and pipelines

- **Form:** the guest compiler's AIR in a metallib (`KOSM_LIBRARY_METALLIB`, `mtl_new_library_with_data`): it is what
  the guest compiler makes and what CS2's 4,243 pipelines already replay with; the Mac skips the MSL
  front-end. MSL text from upstream `nir_to_msl.c` (`KOSM_LIBRARY_MSL`) stays possible for debugging
  and as a fallback (AIR against MSL is not measured, section 14). `CREATE_LIBRARY` carries a hash
  of the bytes, which the helper does not trust: its library cache across processes is keyed by its
  own SHA-256 of the bytes, never by the guest's hash.
- **Async.** `CREATE_RENDER_PIPELINE` and `CREATE_COMPUTE_PIPELINE` return nothing. The id is valid at
  once. Two workers handle library misses, one creates functions and one queues pipelines.
  `GUESTHOUSE_KOSM_PIPE_ASYNC=0` moves these steps back to the ring thread. Metal builds up to
  32 queued pipelines concurrently. An encode thread blocked on an object temporarily boosts
  the workers and can start a queued build immediately at user-initiated QoS.
  `GUESTHOUSE_KOSM_BG_QOS` defaults to `utility`, since a program often waits for a pipeline within
  the same image. `background` limits competition with encoding and display but keeps the builds on
  the efficiency cores; `default` or `initiated` gained little more in Counter-Strike 2. The class
  is also that of the mapping, closing and Split-ICD compile workers. `inherit` leaves worker thread
  QoS unspecified and uses utility for the pipeline queue. Archive saves stay at background QoS.
- **Optional render reuse** (`GUESTHOUSE_KOSM_REUSE_RENDER=1` in the helper, off by default).
  The ring retains the last 64 render builds in insertion order. Identical requests share
  the handle even during compilation. Refused builds are skipped. The key compares the
  Metal libraries and entry point names plus the entire record except its three guest IDs.
  Mesh requests bypass reuse.
- **Optional compute reuse** (`GUESTHOUSE_KOSM_REUSE_COMPUTE=1` in the helper, off by default).
  A separate FIFO holds 16 compute builds so render traffic cannot evict recurring kernels.
  The key uses Metal library identity, entry point name and the requested threadgroup limit
  (including zero). Guest IDs can change across contexts. As for render, pending and built
  handles can be shared, and refused builds are skipped. With `GUESTHOUSE_KOSM_STATS_MS`,
  `render_hits` and `compute_hits` count requests that skip the Metal build and archive lookup.
- **What a build holds:** when the ring thread reads `CREATE_RENDER_PIPELINE` or
  `CREATE_COMPUTE_PIPELINE`, it turns the function ids (and through them the libraries) into Metal
  objects it retains and hands to the build; the build keeps them until it ends. KosmicKrisp
  releases functions and libraries right after making a pipeline (`kk_shader.c`,
  `kk_device_lib.c`), so a `DESTROY` of them may come before the build runs; the retained objects
  make that harmless.
- **Not built yet:** the encode thread that reaches a draw or dispatch with that pipeline waits for
  its build; it holds that command buffer and the queue's later commits, never the ring thread,
  never another context. There is no watchdog on the hold itself (the PVG path's 10 s limit does not
  apply); only an exported fence that the hold keeps unsignalled for 30 s ends the context (§7).
- **Failed:** a pipeline or library Metal refuses is logged, its draws are skipped, `refusals` is
  counted; the context stays `OK` (Vulkan has no way back to a create call that returned).
  When one shader crashes Metal's compiler service, the builds beside it fail too and Metal keeps
  that answer for the rest of the process. The helper therefore builds such a pipeline once more,
  alone and with new names for its functions; only what fails again alone counts as refused. It
  does so for at most 16 failures alone (one is forgotten a minute), so a guest cannot stall it.
- **Cache and archive:** the helper runs with one fixed app identity so that Metal's own shader
  cache persists (30-37x on the second run). The identity comes from an Info.plist embedded in
  the helper binary; a code-signature identifier alone is not enough, and a program in an app's
  `Helpers` folder has none (its compiled functions then lie in the cache every program without an
  identity shares). The archive is Metal 4's `MTL4Archive`, kept in generations in a store: the
  folder named after the archive path without its extension, and in it one folder a macOS build
  and GPU (`<build>-<GPU architecture>-1`; the folders of others are removed at start). Each
  flush writes a generation with only the pipelines missing from the open archives, through
  `MTL4PipelineDataSetSerializer` on a separate archiver compiler, one build at a time (the
  serializer crashes with several async builds in flight).
  - **A generation's name is the SHA-256 of its bytes** (the first 16 bytes, hex). At start the
    helper opens every generation, in the background (builds wait for it; 80-100 ms for the
    80 MB of three Counter-Strike 2 sessions), after it hashed the file: one whose bytes are not what was written is
    removed unopened, because `newArchiveWithURL` crashes on some damaged files (random bytes, a
    damaged header: SIGSEGV; others it refuses or opens). While it opens a file a marker lies
    beside it (`<name>.opening`, the process's number); a file whose marker is still there at
    the next start (and whose process is gone) is removed, so a file Metal dies on costs one
    start, not every one.
  - **Metal uses private paths.** Each helper links generations into its own directory
    beside the store before checking and opening them. Metal can reopen them during a
    later compile, even after another helper has evicted the shared names. A failed
    link is a cache miss. The serializer also writes there, then the helper renames
    the finished archive into the store. A helper removes its directory on shutdown
    and reclaims those of dead helpers at startup. Evicted bytes can stay on disk
    until the last reader releases its link. The same budgets separately bound each
    helper's pinned generations. The [archive test](host/tests/README.md)
    exercises eviction with a live reader and recovery after a reader dies.
  - **The store cleans itself.** A generation's first hit in a process updates its modification
    time. At startup and after each save the helper evicts the least recently used generations
    above 512 MiB (`GUESTHOUSE_KOSM_ARCHIVE_MB`) or 128 files (`GUESTHOUSE_KOSM_ARCHIVE_FILES`).
    Set the file limit to `0` to use only the byte budget. More files cost time at startup and
    on each lookup miss. A flush larger than the entire budget is discarded.
    Pipelines from evicted generations are built again once and land
    in a new generation. Entries are found by what they are made of (library bytes, entry
    points, the pipeline's descriptor), so those of different games, guests and guest driver
    versions lie in one store and never serve one another.
  - Archives of the layout before the store (`ARCHIVE`, `ARCHIVE.<n>`) move into it at start.
  **Never** an async build together with `MTLPipelineOptionFailOnBinaryArchiveMiss` (crashes in
  Apple's driver).
- Depth-stencil states and samplers are made at once by the ring thread (no compiler).

## 9. Errors

`kosm_ctx_header.state` and the kernel's copy:

| State | Who sets it | When | What the guest does |
|---|---|---|---|
| `OK` | | | |
| `REFUSED` | helper | a record broke a rule of section 2 (`error`: `KOSM_ERR_*`, `error_pos`, `error_op`); or a per-context limit (objects, regions, bytes) | `VK_ERROR_DEVICE_LOST`; the helper reads nothing more of that context |
| `LOST` | helper | Metal reported a command buffer error (`error_detail`: the `MTLCommandBufferError`; out of memory, page fault, timeout, access revoked) | `VK_ERROR_DEVICE_LOST`; the completion record carries the error too |
| `LOST` | kernel | an exported fence of the context ran past 30 s (`KOSM_ERR_TIMEOUT`, §7) | `VK_ERROR_DEVICE_LOST`; the kernel signals the context's fences with an error and wakes every sleeper |
| `HELPER_GONE` | kernel | QEMU tells the kernel the helper's socket closed (BAR 4 status bit and vector 2), a helper that took the dead one's place says so (`helper_state` `GONE` and vector 2, "Helper restart" below), or `helper_epoch` changed | `VK_ERROR_DEVICE_LOST`; the kernel signals every fence of the context with an error and wakes every sleeper |
| `CLOSED` | kernel | the process closed its device | |

Non-fatal: `refusals` (failed pipelines), the helper's log.

**What the guest kernel reads from the helper**, and only that:
- in the kernel block: `kring_tail` (checked to be between the kernel's tail and head, else
  `HELPER_GONE`); per context `completed[]`, `events_seq`, `values_seq`, `consumed` (compared with
  values a sleeper or a fence waits for), `free_done` (compared with `free_seq` before pages are
  freed), `closed` (compared with `open_serial` before the block is freed), `state`; since 1.7
  `shown_seq` (compared for equality with the last `seq` it sent, which ends that flip) and
  `show_refused` (compared with the count it last saw: a change sends the next frame through the
  device);
- event slots in the context block, compared only (for waits on events; a process can fool only its
  own waits there);
- in the device page: `helper_state`, `helper_epoch`, `magic`, `version` (the processes read the
  rest, caps, memory and clock).

None of them is used as an index, a size, a pointer or a length to copy; `free_done` and `closed`
only decide *when* the kernel frees what it allocated itself. The interrupt carries no data: the
handler wakes the contexts with `ctx_wait` bits and looks at `shown_seq`. A helper that never
answers a `K_SHOW` costs that flip its 100 ms limit, after which it ends without the word. A helper that stops answering costs sleepers their
timeout and exported fences their 30 s, never the kernel; a helper that never answers a close or a
free leaks those pages until it is gone (then they are freed).

**Helper restart:** a helper process that takes the place of one that died is handed that one's
connection to QEMU, which therefore never closed, and the last `SETUP` it was sent (Guesthouse:
`mac/pvg-host`'s keeper). QEMU has noticed nothing, so the new helper tells the guest's kernel what
QEMU tells it when the connection closes: it writes `helper_state` `GONE` into the device page
that `SETUP` names and raises vector 2. It reads nothing else of the two pages, which are in the
state the dead helper left them in, and serves nothing until a new `SETUP` comes.

The kernel marks every context `HELPER_GONE`, signals their fences with an error and wakes every
sleeper, as for a helper that has gone for good. Then it reads `STATUS`: with the gone bit there is
no helper any more. Without it, it makes the device page and the kernel block what they were at
probe (zeroed, its own words written, the kernel ring empty) and writes `SETUP` again; the helper's
answer is the device page filled anew, with `helper_epoch` one more than the one it found there,
`magic` last. A helper of another major version, or without a display feature the one before had,
is not taken. The new helper finds no contexts. The contexts of before stay `HELPER_GONE` until
their processes close them (their regions are kept until then and freed without a word to the
helper), and no record of theirs enters the kernel ring again: the kernel keeps the epoch a context
was opened with. What the kernel itself had told the helper it tells again, before any other
record: every surface of the helper's keeping that still lives, with `K_SURFACE_NEW` under its old
id (surfaces given up and not yet answered are freed, and `free_seq` counts from 1 again), then
`K_DISPLAY` if the display was taken, which brings the mode list, and a `K_SHOW` of the surface
shown last, with `seq` from 1 again. New devices work. Programs see `VK_ERROR_DEVICE_LOST` on what
they had and can make a new device (the guest library opens a new context for a `VkDevice` made
after its physical device's context was lost; devices of before keep the old one until destroyed); a compositor that cannot is started again by the guest's
session (Guesthouse: the kernel's change event `KOSM=restarted`). A kernel that has set up anew
five times in a minute leaves the next helper alone until its vector 2 comes again.

**Between processes:** each context has its own ids and regions; a record naming another context's
region is refused. GPU addresses are not checked by anyone: a shader of one process can reach any
address Metal mapped for the helper, so another process's regions too, as on any GPU without
per-process page tables in one Metal device (section 14). A GPU fault loses that
context's commit; many faults can make macOS revoke the helper's GPU access, which loses all
contexts.

## 10. Discovery and kernel interface

- **QEMU `pvg-fwd`**: BAR 4, 32 KiB, not prefetchable, no window (pattern 2 is not built; a window
  comes later as its own part of the BAR if it is needed): page 0 the doorbell (ioeventfd, any
  write), page 1 control registers (handled by QEMU: `SETUP` forwarded to the helper with the kernel
  block's and device page's guest addresses, `STATUS` with the helper-gone bit). MSI grows from 2 to
  4 vectors; vector 2 is Kosmodrom's (since 1.7 it also says that `shown_seq` moved). The doorbell eventfd's read end goes to the helper with its greeting
  (SCM_RIGHTS).
- **The device with Kosmodrom's part alone (with 1.9).** A guest whose kernel sends the helper its
  surfaces itself and has taken the whole display needs nothing of the paravirtualized graphics
  device, so `pvg-fwd` can be made without it (`kosm-only=on`, for a helper that was started for
  it and says so in its READY): a PCI function of another identity (1af4:10f1, from the range
  QEMU keeps for devices without a registered id) with BAR 4 and the four MSI vectors and no other
  BAR. Page 0 and the registers of page 1 are as above. Page 1 also holds, from 0x100, the eight
  32-bit registers of the paravirtualized graphics device's early framebuffer, in its order and
  meaning, for the firmware's picture: QEMU keeps them, offers one mode, and tells the helper
  where the framebuffer is in guest memory when the firmware shows it and when that ends (a socket
  message, `EARLY_FB`); the helper copies that memory for whoever shows the screen until the
  guest's first `K_SHOW`. A guest kernel driver on this device has no other display to fall back
  to: it takes the display at once, shows every frame with `K_SHOW`, and turns the firmware's
  framebuffer off when it starts.
- **`CLOCK`:** a socket message from QEMU to the helper, sent after each `SETUP`, with the guest's
  vtimer offset; the helper keeps the device page's `counter_offset` from it.
- **Header in the kernel:** `kosm_protocol.h` builds unchanged in the guest kernel: under
  `__KERNEL__` it skips `kosm_records.h` (no user-space ring/stream records or `float` fields) and
  includes `<linux/types.h>` and `<linux/stddef.h>` (the fixed-width types and `offsetof`) instead
  of `<stdint.h>` and `<stddef.h>`. Under `_KERNEL_MODE` (Windows) it also skips `kosm_records.h`.
- **Probe:** the kernel allocates the device page and kernel block, writes `SETUP`, waits (bounded)
  for `device_page.magic` (W0, once a boot). No helper or wrong major version: no bypass, the
  driver stays PVG-only.
- **New ioctls on the `linux-pvg` DRM node** (numbers from 0x10):
  `BYPASS_OPEN` (version in, context block and doorbell mmap offsets out; kernel ring `K_CTX_OPEN`),
  `BYPASS_REGION` (size, kind, or a BO/dma-buf to import; region id, serial, mmap offset out;
  `K_REGION_NEW`), `BYPASS_REGION_FREE` (`K_REGION_FREE` with `free_seq`; pages kept until
  `free_done`), `BYPASS_WAIT` (§5: what = queue, event, value, consumed, completions; with a timeout;
  ends on `LOST`/`HELPER_GONE`), `BYPASS_FENCE` (sync_file of a commit, signalled with an error after
  30 s), `BYPASS_GATE` (sync_file in, event slot out). Closing the file closes the context
  (`K_CTX_CLOSE` with `open_serial`; block and regions freed when `closed` answers).
- **`K_CTX_OPEN`** carries the context block's layout (offsets and counts), `open_serial` and the
  block's memory kind (`GUEST`: `gpa` is guest physical; `WINDOW`: an offset in the BAR window, so
  with pattern 2 the block can live there too; `PAGES`, 1.5: `gpa` is that of a table of pieces
  and `pad` their number, section 6, as a block of 4 MiB and more is no easier to find in one
  stretch than a region); the kernel also writes the same layout into header
  line 0 for the process. The kernel's block header (640 bytes since 1.2) comes first in the block.
- **Device page** lines the helper keeps current: `allocated_bytes` (at each create and release;
  `private_bytes` is not written so far, section 6), the clock line (every few seconds, seqlock; `counter_offset` is QEMU's vtimer
  offset of the guest, from QEMU's `CLOCK` message after each `SETUP`).
- **Optional GPU usage.** At byte 272 of the device page, the helper publishes
  `gpu_busy_sample` about once a second. Read the 64-bit word atomically with
  acquire ordering. Bits 63–32 carry the tag `0x31555047` (GPU1), bits 31–16 a
  wrapping sample sequence, and bits 15–0 the percentage in hundredths (0–10000).
  A missing tag means the counter is absent. A tagged value of `0xffff` means
  there is no measurement yet or the history is incomplete. The counter measures
  the union of completed Metal submission intervals for this VM in a one-second
  window ending 100 ms before sampling. Work still in flight appears only after
  its completion and only while its timestamps overlap the window.
- **Version handshake:** `BYPASS_OPEN` carries the process's `KOSM_VERSION`; the kernel refuses
  another major than the helper's (`device_page.version`); a higher minor on either side only uses
  records both know (the lower minor rules). The kernel writes the agreed version into the context
  header.
- **x86_64 programs under FEX** use the aarch64 driver through FEX's Vulkan thunk, so normally
  only aarch64 builds talk Kosmodrom; an x86_64 build of `bridge/remote` writes the same bytes (the header
  is checked for both).

## 11. Compact encoding: one CS2 image

One image of CS2 as counted on the PVG path (227 segments, 7 command buffers, 4 submits, ~1 object
made; estimated: the split into encoders, 2,000 draws and dispatches, 40 % pipeline changes), in
Kosmodrom's records:

| Kind (middle case: 110 render passes, 70 compute and 27 blit encoders, 1,800 draws, 200 dispatches) | Bytes | Rule |
|---|---:|---|
| Draws (85 % short 16 B, 15 % full 36 B) | 33.4 KiB | short indexed form |
| Index base changes (15 % of draws, 20 B) | 5.3 KiB | 4 base slots |
| Root rebind per draw and dispatch (4 B; 5 % full 16 B) | 9.0 KiB | `S_ADDR_DELTA` |
| Pipeline changes (40 %): pipeline 4 B, raster 4 B, depth-stencil half 4 B, bias quarter 16 B | 9.8 KiB | ids in `arg`, folded raster |
| Render passes: begin with two attachments and half the clears ~62 B, viewport, scissor, table, barrier, store actions, end | 15.3 KiB | folded pass |
| Compute encoders (begin, table, 2 barriers, end) | 2.7 KiB | |
| Dispatches (24 B, pipeline 4 B, threadgroup memory 30 %) | 5.9 KiB | |
| Blit encoders (two copies each) | 2.6 KiB | |
| Command buffers (begin, end, table re-emit, jump) | 0.3 KiB | |
| State re-sent at each render encoder (pipeline, raster, depth-stencil: 12 B × 110) | 1.3 KiB | |
| Occlusion queries (1.87 an image, mode on and off) | 0.03 KiB | planned records, 8 B |
| Context ring (7 commits, one a command buffer as `kk_queue.c` commits; 6 signals and waits, 1 create, 1 destroy) | 0.3 KiB | |
| Dynamic depth-stencil states | ~0 | device-wide cache (§2): a `CREATE_DEPTH_STENCIL` (28 B) only for a descriptor never seen |
| **Total** | **86.0 KiB** | low case 68.1, high case (3,700 draws, 300 dispatches) 151.5 |

Against ~250 KiB in a simple encoding, ~510 KiB on today's wire with naming lists; Kosmodrom has no
per-submit resource list (residency is the helper's). The middle case is under 100 KiB; the high
case is not, and is not pushed further: at 31 images/s 152 KiB is 4.6 MB/s, nothing for the ring,
and the cost that remains is the number of records (~6,500 an image) the helper decodes and the
Metal calls behind them, not their bytes. The draw count is still an estimate; a counter of records
by op in `bridge/remote` would settle it.

## 12. Where the parts live

- **Guest:** `bridge/remote/*.c` with `kosm_guest*.h`, built when `-Dkosmickrisp-bridge=kosm`
  (KosmicKrisp's own changes are behind `KK_REMOTE`: a resubmitted command buffer is committed as it
  is, the pass restart before 16,000 occlusion queries, the dma-buf sync answer). The memory type
  without pages (§6) is KosmicKrisp's, offered where the bridge says it has such heaps.
- **Helper:** a dylib, `libkosm_host`, built on macOS by meson from `bridge/remote/host/` and the
  tree's `bridge/*.m`, loaded by the helper at start; its C interface is `host/kosm_host.h`. Why in
  this tree: the decoder calls ~120 seam functions with their own C types; in the same tree it calls
  them directly, where another language would need a second copy of every signature, and the `.m`
  files are MIT. `host/kosm_host_extra.m` adds the Metal calls the tree's `.m` files lack; the
  pipeline module (`host/kosm_host_pipeline.{h,m}`) and the surface module
  (`host/kosm_host_surface.{h,m}`) are their own files.
- **Guest kernel:** the `linux-pvg` DRM driver of Guesthouse carries the ioctls, regions, kernel
  ring, interrupt, fences and gates; `kosm_drm.h` is its interface, and it builds `kosm_protocol.h`
  unchanged (`__KERNEL__` skips `kosm_records.h`). Those headers are copied between the trees as they are.
- **QEMU and the Rust helper (Guesthouse):** `pvg-fwd` gets BAR 4 (doorbell) and MSI vector 2; the
  Rust helper keeps QEMU's socket, guest RAM, interrupts and the IOSurface mapper, and calls the
  dylib.

### vkcube, the first acceptance

What vkcube does through Kosmodrom, in order: `BYPASS_OPEN`; arena regions (`K_REGION_NEW`); libkk's
compute pipelines and vkcube's two shaders (`CREATE_LIBRARY` metallib, `CREATE_FUNCTION`,
`CREATE_COMPUTE_PIPELINE`, `CREATE_RENDER_PIPELINE`); depth-stencil state, sampler (W2 right
after its create), the texture (linear, or optimal with a staging copy `S_COPY_BUFFER_TEXTURE`),
its view (W2 at the descriptor write), argument tables, shared events for fences and semaphores;
swapchain images over surface regions; per image one stream (`S_BEGIN`, `S_ADDR`, `S_RENDER_BEGIN`
with clear, state, `S_DRAW_SHORT` of 36 vertices, `S_END_ENCODER`, `S_END`), `COMMIT`,
`QUEUE_SIGNAL`, fence out for present (`BYPASS_FENCE`), acquire fence in (`BYPASS_GATE`,
`QUEUE_WAIT_GATE`); `EVENT_SET` and waits on the event slots. Every record it needs
is final in the header; 153 of the 202 functions lie on its path, 51 of them make a record or a
kernel call (table, column vkcube).

## 13. Every seam function

Kinds: **S** stream record, **R** context-ring record, **K** guest kernel (ioctl, the kernel may
write a kernel-ring record), **F** folded into a later record, **L** guest only, **C** caps in the
device page, **V** a value read without waiting, **W** may wait (section 4). Counted from this
tree's `bridge/mtl_*.h` and `bridge/ns_process_info.h` (static inline functions included):
**202 functions**: S 41, R 21, K 6, F 59, L 50, C 17, V 3, W 5. vkcube's path: 153 (S 30, R 15, K 6, F 53, L 28, C 15, V 2, W 4).

| # | Function | Header | Kind | Record or answer | vkcube |
|---:|---|---|:-:|---|:-:|
| 1 | `mtl_new_argument_table_descriptor` | argument_table | F | into CREATE_ARGUMENT_TABLE | yes |
| 2 | `mtl_set_max_buffer_binding_count` | argument_table | F | into CREATE_ARGUMENT_TABLE | yes |
| 3 | `mtl_new_argument_table` | argument_table | R | CREATE_ARGUMENT_TABLE | yes |
| 4 | `mtl_set_address` | argument_table | S | S_ADDR / S_ADDR_DELTA; outside a stream: guest shadow, sent at the next S_BEGIN that uses the table | yes |
| 5 | `mtl_drawable_get_texture` | bridge | L | CAMetalLayer drawables do not exist in the guest; WSI uses surface regions; returns NULL |  |
| 6 | `mtl_retain` | bridge | L | guest refcount | yes |
| 7 | `mtl_release` | bridge | L | guest refcount; at zero DESTROY (R) for helper objects, sent only after every command buffer that recorded the id has completed (1.1); nothing for guest-only ones | yes |
| 8 | `mtl_buffer_get_length` | buffer | L | guest object | yes |
| 9 | `mtl_buffer_get_gpu_address` | buffer | W | W1: region gpu_base + offset; waits only while the region slot is not filled (a region the guest has just made) | yes |
| 10 | `mtl_get_contents` | buffer | L | guest mapping of the region + offset | yes |
| 11 | `mtl_new_texture_with_descriptor_linear` | buffer | R | CREATE_TEXTURE, LINEAR, memory = the buffer's region+offset | yes |
| 12 | `mtl_command_allocator_reset` | command_buffer | L | helper recycles its allocators per commit | yes |
| 13 | `mtl_begin_command_buffer` | command_buffer | S | S_BEGIN in a new stream | yes |
| 14 | `mtl_end_command_buffer` | command_buffer | S | S_END | yes |
| 15 | `mtl_command_resolve_counter_heap` | command_buffer | L | no record (1.3): names guest memory; the guest writes the commit's GPU end time there at completion |  |
| 16 | `mtl_command_buffer_set_label` | command_buffer | L | dropped; S_DEBUG when KOSM_DEBUG (planned) |  |
| 17 | `mtl_command_buffer_push_debug_group` | command_buffer | L | dropped; S_DEBUG when KOSM_DEBUG (planned) |  |
| 18 | `mtl_command_buffer_pop_debug_group` | command_buffer | L | dropped; S_DEBUG when KOSM_DEBUG (planned) |  |
| 19 | `mtl_new_commit_options` | command_queue | L | guest object | yes |
| 20 | `mtl_commit_options_add_feedback_handler` | command_queue | L | callback kept in the guest by commit_no; COMMIT gets KOSM_COMMIT_FEEDBACK; run when the kosm_completion arrives | yes |
| 21 | `mtl_new_command_queue` | command_queue | L | queue index 0..15 of the context; the helper makes its MTL4CommandQueue at CTX_OPEN or first COMMIT | yes |
| 22 | `mtl_command_queue_add_residency_set` | command_queue | L | helper keeps one residency set a context | yes |
| 23 | `mtl_command_queue_remove_residency_set` | command_queue | L | helper keeps one residency set a context | yes |
| 24 | `mtl_signal_event` | command_queue | R | QUEUE_SIGNAL | yes |
| 25 | `mtl_wait_for_event` | command_queue | R | QUEUE_WAIT | yes |
| 26 | `mtl_command_queue_commit` | command_queue | R | COMMIT (first chunk of each command buffer) | yes |
| 27 | `mtl_command_queue_wait_for_drawable` | command_queue | L | macOS drawables only; not reached on Linux |  |
| 28 | `mtl_command_queue_signal_drawable` | command_queue | L | macOS drawables only; not reached on Linux |  |
| 29 | `mtl_new_compiler` | compiler | L | one helper compiler a context, made at CTX_OPEN | yes |
| 30 | `mtl_new_library` | compiler | R | CREATE_LIBRARY, MSL text in a blob |  |
| 31 | `mtl_new_library_with_data` | compiler | R | CREATE_LIBRARY, metallib bytes in a blob | yes |
| 32 | `mtl_new_library_function_descriptor` | compiler | R | CREATE_FUNCTION | yes |
| 33 | `mtl_new_compute_pipeline_state` | compiler | R | CREATE_COMPUTE_PIPELINE (built async) | yes |
| 34 | `mtl_new_render_pipeline_descriptor` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 35 | `mtl_render_pipeline_descriptor_set_vertex_shader` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 36 | `mtl_render_pipeline_descriptor_set_fragment_shader` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 37 | `mtl_render_pipeline_descriptor_set_input_primitive_topology` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 38 | `mtl_render_pipeline_descriptor_set_color_attachment_format` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 39 | `mtl_render_pipeline_descriptor_set_color_attachment_blend` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 40 | `mtl_render_pipeline_descriptor_set_depth_attachment_format` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 41 | `mtl_render_pipeline_descriptor_set_stencil_attachment_format` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 42 | `mtl_render_pipeline_descriptor_set_raster_sample_count` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 43 | `mtl_render_pipeline_descriptor_set_rasterization_enabled` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 44 | `mtl_render_pipeline_descriptor_set_max_vertex_amplification_count` | compiler | F | into CREATE_RENDER_PIPELINE | yes |
| 45 | `mtl_new_render_pipeline` | compiler | R | CREATE_RENDER_PIPELINE (built async, id usable at once) | yes |
| 46 | `mtl_device_create` | device | K | open the DRM node, DRM_PVG_BYPASS_OPEN (kernel ring CTX_OPEN); caps from the device page; no wait on the helper | yes |
| 47 | `mtl_start_gpu_capture` | device | R | CAPTURE (planned, debug) |  |
| 48 | `mtl_stop_gpu_capture` | device | R | CAPTURE (planned, debug) |  |
| 49 | `mtl_device_get_name` | device | C | caps.name | yes |
| 50 | `mtl_device_get_architecture_name` | device | C | caps.architecture |  |
| 51 | `mtl_device_get_gpu_apple_family` | device | C | caps.apple_family | yes |
| 52 | `mtl_device_get_registry_id` | device | C | caps.registry_id | yes |
| 53 | `mtl_device_supports_sample_count` | device | C | caps.sample_counts | yes |
| 54 | `mtl_device_max_threads_per_threadgroup` | device | C | caps.max_threads_per_group | yes |
| 55 | `mtl_device_max_threadgroup_memory_length` | device | C | caps.max_threadgroup_memory | yes |
| 56 | `mtl_device_max_buffer_length` | device | C | caps.max_buffer_length | yes |
| 57 | `mtl_device_recommended_max_working_set_size` | device | C | caps.recommended_working_set | yes |
| 58 | `mtl_device_current_allocated_size` | device | V | device page allocated_bytes, all contexts (1.1) | yes |
| 59 | `mtl_device_max_argument_buffer_sampler_count` | device | C | caps.max_argument_sampler_count | yes |
| 60 | `mtl_device_supports_bc_texture_compression` | device | C | caps.features BC | yes |
| 61 | `mtl_device_supports_32_bit_float_filtering` | device | C | caps.features FLOAT32_FILTERING | yes |
| 62 | `mtl_device_get_drm_fd` | device | L | the guest's own DRM fd | yes |
| 63 | `mtl_device_get_last_fence` | device | K | DRM_PVG_BYPASS_FENCE: sync_file for the last commit_no, signalled from completed[] by interrupt | yes |
| 64 | `mtl_device_add_fence_in` | device | K | DRM_PVG_BYPASS_GATE: kernel opens an event slot when the sync_file signals; QUEUE_WAIT_GATE (R, final) holds the queue | yes |
| 65 | `mtl_device_has_pageless_heaps` | device | C | caps.features PRIVATE_TEXTURES | yes |
| 66 | `mtl_device_pageless_allocated_size` | device | L | guest accounting of private memory | yes |
| 67 | `mtl_device_get_gpu_timestamp` | device | V | computed from the guest counter and the device page's clock line (1.1; was W4) |  |
| 68 | `mtl_device_timestamp_frequency` | device | C | caps.timestamp_frequency | yes |
| 69 | `mtl_new_timestamp_counter_heap` | device | L | guest object (1.3: timestamps carry no record) |  |
| 70 | `mtl_heap_buffer_size_and_align_with_length` | device | L | guest rule: caps.buffer_align; heaps caps.region_align | yes |
| 71 | `mtl_minimum_linear_texture_alignment_for_pixel_format` | device | C | caps.linear_align_log2[format] | yes |
| 72 | `mtl_heap_texture_size_and_align_with_descriptor` | device | L | guest model: exact for linear, accounting for private textures | yes |
| 73 | `mtl_sparse_tile_size_in_bytes` | device | C | caps.sparse_tile_bytes (0: no sparse textures) |  |
| 74 | `mtl_sparse_tile_size` | device | L | computed from caps; no sparse textures yet |  |
| 75 | `mtl_sparse_tile_count` | device | L | computed from caps; no sparse textures yet |  |
| 76 | `mtl_new_buffer_with_bytes_no_copy` | device | L | not offered: the guest turns VK_EXT_external_memory_host off (process pages are not contiguous) |  |
| 77 | `mtl_new_command_allocator` | device | L | helper's own allocators | yes |
| 78 | `mtl_new_command_buffer` | device | L | guest stream object; no helper object until COMMIT | yes |
| 79 | `mtl_device_get_luid` | device | L | Windows guests only (PVG); not called on Linux |  |
| 80 | `mtl_device_query_my_surfaces` | device | L | Windows guests only (PVG); not called on Linux |  |
| 81 | `mtl_end_encoding` | encoder | S | S_END_ENCODER | yes |
| 82 | `mtl_barrier_after_stages` | encoder | S | S_BARRIER STAGES | yes |
| 83 | `mtl_barrier_after_encoder_stages` | encoder | S | S_BARRIER ENCODER_STAGES | yes |
| 84 | `mtl_barrier_after_queue_stages` | encoder | S | S_BARRIER QUEUE_STAGES |  |
| 85 | `mtl_update_fence` | encoder | S | S_FENCE_UPDATE (planned) |  |
| 86 | `mtl_wait_for_fence` | encoder | S | S_FENCE_WAIT (planned) |  |
| 87 | `mtl_encoder_set_label` | encoder | L | dropped; S_DEBUG when KOSM_DEBUG (planned) |  |
| 88 | `mtl_encoder_insert_debug_signpost` | encoder | L | dropped; S_DEBUG when KOSM_DEBUG (planned) |  |
| 89 | `mtl_encoder_push_debug_group` | encoder | L | dropped; S_DEBUG when KOSM_DEBUG (planned) |  |
| 90 | `mtl_encoder_pop_debug_group` | encoder | L | dropped; S_DEBUG when KOSM_DEBUG (planned) |  |
| 91 | `mtl_new_compute_command_encoder` | encoder | S | S_COMPUTE_BEGIN; the handle is guest-local | yes |
| 92 | `mtl_copy_from_buffer_to_buffer` | encoder | S | S_COPY_BUFFER | yes |
| 93 | `mtl_copy_from_buffer_to_texture` | encoder | S | S_COPY_BUFFER_TEXTURE | yes |
| 94 | `mtl_copy_from_texture_to_buffer` | encoder | S | S_COPY_TEXTURE_BUFFER (final in 1.2, form of S_COPY_BUFFER_TEXTURE) | yes |
| 95 | `mtl_copy_from_texture_to_texture` | encoder | S | S_COPY_TEXTURE (1.3) |  |
| 96 | `mtl_compute_set_pipeline_state` | encoder | S | S_COMPUTE_PIPELINE | yes |
| 97 | `mtl_compute_set_argument_table` | encoder | S | S_COMPUTE_TABLE | yes |
| 98 | `mtl_set_threadgroup_memory_length` | encoder | S | S_THREADGROUP_MEMORY (1.4); the guest sends it to a 1.4 helper or later |  |
| 99 | `mtl_dispatch_threads` | encoder | S | S_DISPATCH | yes |
| 100 | `mtl_dispatch_threadgroups_with_indirect_buffer` | encoder | S | S_DISPATCH_INDIRECT (1.3) |  |
| 101 | `mtl_dispatch_threads_with_indirect_buffer` | encoder | S | S_DISPATCH_THREADS_INDIRECT (1.3) |  |
| 102 | `mtl_new_render_command_encoder_with_descriptor` | encoder | S | S_RENDER_BEGIN with the whole pass; the handle is guest-local | yes |
| 103 | `mtl_set_viewports` | encoder | S | S_VIEWPORTS | yes |
| 104 | `mtl_set_scissor_rects` | encoder | S | S_SCISSORS | yes |
| 105 | `mtl_render_set_pipeline_state` | encoder | S | S_RENDER_PIPELINE | yes |
| 106 | `mtl_set_depth_stencil_state` | encoder | S | S_DEPTH_STENCIL | yes |
| 107 | `mtl_set_stencil_references` | encoder | S | S_STENCIL_REF | yes |
| 108 | `mtl_set_front_face_winding` | encoder | S | S_RASTER (guest folds cull, winding, clip into one) | yes |
| 109 | `mtl_set_cull_mode` | encoder | S | S_RASTER | yes |
| 110 | `mtl_set_visibility_result_mode` | encoder | S | S_VISIBILITY_MODE (1.3) |  |
| 111 | `mtl_set_depth_bias` | encoder | S | S_DEPTH_BIAS | yes |
| 112 | `mtl_set_depth_clip_mode` | encoder | S | S_RASTER | yes |
| 113 | `mtl_set_depth_test_bounds` | encoder | S | S_DEPTH_BOUNDS (1.3) |  |
| 114 | `mtl_set_vertex_amplification_count` | encoder | S | S_AMPLIFICATION (guest drops it while it is what the encoder has) | yes |
| 115 | `mtl_render_set_argument_table` | encoder | S | S_RENDER_TABLE | yes |
| 116 | `mtl_draw_primitives` | encoder | S | S_DRAW_SHORT or S_DRAW | yes |
| 117 | `mtl_draw_indexed_primitives` | encoder | S | S_DRAW_INDEXED_SHORT (+ S_INDEX_BASE on change) or S_DRAW_INDEXED | yes |
| 118 | `mtl_draw_primitives_indirect` | encoder | S | S_DRAW_INDIRECT (1.3) |  |
| 119 | `mtl_draw_indexed_primitives_indirect` | encoder | S | S_DRAW_INDEXED_INDIRECT (1.3) |  |
| 120 | `mtl_compute_write_timestamp` | encoder | L | nothing on the Mac (1.3): the resolve writes the commit's end time |  |
| 121 | `mtl_render_write_timestamp` | encoder | L | nothing on the Mac (1.3): the resolve writes the commit's end time |  |
| 122 | `mtl_render_set_color_store_action` | encoder | S | S_STORE_ACTION | yes |
| 123 | `mtl_render_set_depth_store_action` | encoder | S | S_STORE_ACTION | yes |
| 124 | `mtl_render_set_stencil_store_action` | encoder | S | S_STORE_ACTION | yes |
| 125 | `mtl_new_heap` | heap | L | guest sub-allocates in arena regions; a new region is K (REGION_NEW), W1 only if no arena has room and the reserve is empty | yes |
| 126 | `mtl_new_heap_surface` | heap | K | surface BO as today, then REGION_NEW kind SURFACE (mapping id, pitch from the kernel) | yes |
| 127 | `mtl_new_heap_pageless` | heap | L | private memory: guest accounting only, textures in it use KOSM_REGION_PRIVATE | yes |
| 128 | `mtl_new_heap_from_dma_buf` | heap | K | import: kernel resolves the dma-buf to a SURFACE or GUEST region (REGION_NEW, IMPORTED); a GUEST import waits W1 at once (kk_device_memory.c), a surface does not | yes |
| 129 | `mtl_heap_get_size` | heap | L | guest object | yes |
| 130 | `mtl_heap_export_dma_buf` | heap | K | the region's BO exported by the kernel | yes |
| 131 | `mtl_new_buffer_with_length` | heap | L | region + offset; no helper object | yes |
| 132 | `mtl_new_texture_with_descriptor` | heap | R | CREATE_TEXTURE (PRIVATE, SURFACE or LINEAR by the heap's kind; optimal images that need pages only in the forms of section 6) | yes |
| 133 | `mtl_heap_set_label` | heap | L | dropped | yes |
| 134 | `mtl_resource_set_label` | heap | L | dropped | yes |
| 135 | `mtl_new_heap_from_surface_token` | heap | L | Windows guests only (PVG); not called on Linux |  |
| 136 | `mtl_new_render_pass_descriptor` | render_state | F | into S_RENDER_BEGIN | yes |
| 137 | `mtl_render_pass_descriptor_get_color_attachment` | render_state | F | into S_RENDER_BEGIN | yes |
| 138 | `mtl_render_pass_descriptor_get_depth_attachment` | render_state | F | into S_RENDER_BEGIN | yes |
| 139 | `mtl_render_pass_descriptor_get_stencil_attachment` | render_state | F | into S_RENDER_BEGIN | yes |
| 140 | `mtl_render_pass_attachment_descriptor_set_texture` | render_state | F | into S_RENDER_BEGIN | yes |
| 141 | `mtl_render_pass_attachment_descriptor_set_level` | render_state | F | into S_RENDER_BEGIN | yes |
| 142 | `mtl_render_pass_attachment_descriptor_set_slice` | render_state | F | into S_RENDER_BEGIN | yes |
| 143 | `mtl_render_pass_attachment_descriptor_set_load_action` | render_state | F | into S_RENDER_BEGIN | yes |
| 144 | `mtl_render_pass_attachment_descriptor_set_store_action` | render_state | F | into S_RENDER_BEGIN | yes |
| 145 | `mtl_render_pass_attachment_descriptor_set_clear_color` | render_state | F | into S_RENDER_BEGIN (clear value) | yes |
| 146 | `mtl_render_pass_attachment_descriptor_set_clear_depth` | render_state | F | into S_RENDER_BEGIN (clear value) | yes |
| 147 | `mtl_render_pass_attachment_descriptor_set_clear_stencil` | render_state | F | into S_RENDER_BEGIN (clear value) | yes |
| 148 | `mtl_render_pass_attachment_descriptor_set_depth_resolve_filter` | render_state | F | into S_RENDER_BEGIN |  |
| 149 | `mtl_render_pass_attachment_descriptor_set_stencil_resolve_filter` | render_state | F | into S_RENDER_BEGIN |  |
| 150 | `mtl_render_pass_attachment_descriptor_set_resolve_texture` | render_state | F | into S_RENDER_BEGIN |  |
| 151 | `mtl_render_pass_attachment_descriptor_set_resolve_level` | render_state | F | into S_RENDER_BEGIN |  |
| 152 | `mtl_render_pass_attachment_descriptor_set_resolve_slice` | render_state | F | into S_RENDER_BEGIN |  |
| 153 | `mtl_render_pass_attachment_descriptor_set_resolve_depth_plane` | render_state | F | into S_RENDER_BEGIN (not called by KK today) |  |
| 154 | `mtl_render_pass_descriptor_set_render_target_array_length` | render_state | F | into S_RENDER_BEGIN | yes |
| 155 | `mtl_render_pass_descriptor_set_render_target_width` | render_state | F | into S_RENDER_BEGIN | yes |
| 156 | `mtl_render_pass_descriptor_set_render_target_height` | render_state | F | into S_RENDER_BEGIN | yes |
| 157 | `mtl_render_pass_descriptor_set_default_raster_sample_count` | render_state | F | into S_RENDER_BEGIN | yes |
| 158 | `mtl_render_pass_descriptor_set_sample_positions` | render_state | F | into S_RENDER_BEGIN (sample positions) | yes |
| 159 | `mtl_render_pass_descriptor_set_visibility_buffer` | render_state | F | into S_RENDER_BEGIN (visibility ref) | yes |
| 160 | `mtl_new_stencil_descriptor` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 161 | `mtl_stencil_descriptor_set_stencil_failure_operation` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 162 | `mtl_stencil_descriptor_set_depth_failure_operation` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 163 | `mtl_stencil_descriptor_set_depth_stencil_pass_operation` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 164 | `mtl_stencil_descriptor_set_stencil_compare_function` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 165 | `mtl_stencil_descriptor_set_read_mask` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 166 | `mtl_stencil_descriptor_set_write_mask` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 167 | `mtl_new_depth_stencil_descriptor` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 168 | `mtl_depth_stencil_descriptor_set_depth_compare_function` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 169 | `mtl_depth_stencil_descriptor_set_depth_write_enabled` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 170 | `mtl_depth_stencil_descriptor_set_back_face_stencil` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 171 | `mtl_depth_stencil_descriptor_set_front_face_stencil` | render_state | F | into CREATE_DEPTH_STENCIL | yes |
| 172 | `mtl_new_depth_stencil_state` | render_state | R | CREATE_DEPTH_STENCIL once per distinct descriptor: device-wide cache in the guest (1.1) | yes |
| 173 | `mtl_new_residency_set` | residency_set | L | helper keeps every live region and private texture of a context resident | yes |
| 174 | `mtl_residency_set_add_allocation` | residency_set | L | helper adds at create | yes |
| 175 | `mtl_residency_set_remove_allocation` | residency_set | L | helper removes at destroy | yes |
| 176 | `mtl_residency_set_commit` | residency_set | L | helper commits before its next commit | yes |
| 177 | `mtl_residency_set_request_residency` | residency_set | L | helper | yes |
| 178 | `mtl_residency_set_end_residency` | residency_set | L | helper |  |
| 179 | `mtl_new_sampler_descriptor` | sampler | F | into CREATE_SAMPLER | yes |
| 180 | `mtl_sampler_descriptor_set_normalized_coordinates` | sampler | F | into CREATE_SAMPLER | yes |
| 181 | `mtl_sampler_descriptor_set_address_mode` | sampler | F | into CREATE_SAMPLER | yes |
| 182 | `mtl_sampler_descriptor_set_border_color` | sampler | F | into CREATE_SAMPLER | yes |
| 183 | `mtl_sampler_descriptor_set_filters` | sampler | F | into CREATE_SAMPLER | yes |
| 184 | `mtl_sampler_descriptor_set_lod_clamp` | sampler | F | into CREATE_SAMPLER | yes |
| 185 | `mtl_sampler_descriptor_set_max_anisotropy` | sampler | F | into CREATE_SAMPLER | yes |
| 186 | `mtl_sampler_descriptor_set_compare_function` | sampler | F | into CREATE_SAMPLER | yes |
| 187 | `mtl_sampler_descriptor_set_lod_bias` | sampler | F | into CREATE_SAMPLER | yes |
| 188 | `mtl_sampler_descriptor_set_reduction_mode` | sampler | F | into CREATE_SAMPLER | yes |
| 189 | `mtl_new_sampler` | sampler | R | CREATE_SAMPLER | yes |
| 190 | `mtl_sampler_get_gpu_resource_id` | sampler | W | W2: value slot at the sampler's id, read right after the create (kk_device.c) | yes |
| 191 | `mtl_new_fence` | sync | R | CREATE_SYNC FENCE |  |
| 192 | `mtl_new_event` | sync | R | CREATE_SYNC EVENT |  |
| 193 | `mtl_new_shared_event` | sync | R | CREATE_SYNC SHARED_EVENT with an event slot | yes |
| 194 | `mtl_shared_event_wait_until_signaled_value` | sync | W | W5: a Vulkan wait: spin on the event slot, then DRM_PVG_BYPASS_WAIT | yes |
| 195 | `mtl_shared_event_get_signaled_value` | sync | V | max(event slot, the guest's own last EVENT_SET) | yes |
| 196 | `mtl_shared_event_set_signaled_value` | sync | R | EVENT_SET | yes |
| 197 | `mtl_texture_get_gpu_resource_id` | texture | W | W2: value slot; image views at the first descriptor write, texel buffer views and WSI planes right after the create (kk_buffer_view.c, kk_wsi.c) | yes |
| 198 | `mtl_texture_first_mipmap_in_tail` | texture | L | sparse only; 0 (as bridge/pvg) |  |
| 199 | `mtl_new_texture_view_with` | texture | R | CREATE_VIEW | yes |
| 200 | `mtl_texture_get_bytes` | texture | W | W3: TEXTURE_READ (R, planned) into a blob; host image copy, never in a frame |  |
| 201 | `mtl_texture_replace_region` | texture | R | TEXTURE_WRITE (planned): the guest copies into a blob and goes on |  |
| 202 | `ns_is_os_version_at_least` | ns_process_info | C | caps.os_version, the Mac's macOS (1.1) | yes |

## 14. Known limits

1. **Isolation between guest processes on the GPU.** One helper process, one Metal device: a shader
   of one guest process can reach another's regions by address, and enough GPU faults can make macOS
   revoke the helper's GPU access for all of them. Fine for a single-user VM; one helper process
   (Metal device) per guest process would close it.
2. **Aliased optimal images** get separate storage on the Mac (more memory when a game aliases render
   targets), and `VK_IMAGE_CREATE_ALIAS_BIT` is not offered.
3. **W2 (resource ids)** keeps up to ~1 short wait an image in CS2's steady state, 3–50 µs. The way
   to none: descriptor writes of a not-yet-known id are recorded and patched at the next submit (a
   Vulkan sync point).
4. **Not measured:** AIR against MSL on the Mac; the MSI path's latency (helper socket → QEMU →
   vCPU); the CS2 draw count behind section 11 is an estimate. The encode thread's Metal CPU, not the
   protocol's bytes, is the cost to watch (~2.5 ms an image for CS2 natively).
5. **Memory pattern 2** (helper memory shown through the BAR window) is specified, not built.
