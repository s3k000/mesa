# Headless RT v2 and Ray Query regression test

From this directory on Linux run

```sh
./run.sh
./run.sh compute position-fetch
```

On Apple10+ hosts that advertise RT v2 and mesh shading, both extensions are
enabled by default (`KK_KOSM_RAY_QUERY=0` / `KK_KOSM_MESH=0` disable them).
On older Apple families or legacy RT v1 hosts, opt in with
`KK_KOSM_RAY_QUERY=1` and `KK_KOSM_MESH=1`.

Requires a C11 compiler, Vulkan 1.3/1.4 headers and loader, and either
`glslangValidator` or `glslc` with `GL_EXT_ray_query`,
`GL_EXT_ray_tracing_position_fetch`, and `GL_EXT_mesh_shader` support
(plus `spirv-val` when available). Set `VK_DRIVER_FILES` to an absolute
ICD manifest to restrict the device.

| Case | Expected result |
| --- | --- |
| compute | Multi-geometry BLAS (opaque + non-opaque, indexed + non-indexed, geometry transform), AABB procedural hits (tight, stride < 24, padded stride = 32 touching quadrants, exact corner ray, and `tMin == tMax == 0` inside AABB), TLAS transforms, `arrayOfPointers`, `rayFlags`, `cullMask`, `RAY_TRACING_SHADER_BIT_KHR` barriers, candidate confirm/skip/terminate, empty BLAS/TLAS, and inactive instances. |
| render-stages | Ray queries in Vertex, Fragment, Task, and Mesh shaders (`KOSM_FEATURE2_RT_RENDER`), verifying pixel and SSBO readback with SBT offsets and position fetch. |
| position-fetch | `VK_KHR_ray_tracing_position_fetch` exact vertex position readback (candidate and committed) across multi-geometry, multi-instance, indexed/non-indexed, `firstVertex`, `primitiveOffset`, and `transformData` scenes in compute and fragment stages. |
| sbt-directory | Multi-instance and multi-TLAS SBT directory lookup (`instanceCustomIndex`, `sbtRecordOffset`, inactive instances, dynamic `rayQueryEXT[2]`, out-of-order `GENERIC` TLAS, `OpConvertUToAccelerationStructureKHR` including null address & mixed `bcsel`, and TLAS create/destroy churn). |
| copy-compact | `CLONE_KHR`, `COMPACT_KHR`, `COMPACTED_SIZE_KHR` (host get + cmd copy), `SERIALIZATION_SIZE_KHR`, tracing cloned/compacted BLAS & TLAS after original destruction. |
| refit | `ALLOW_UPDATE_BIT_KHR` in-place and out-of-place BLAS refit (both native `R32G32B32_SFLOAT` and pre-converted `R16G16B16A16_SFLOAT`, with position fetch) and TLAS refit (moved transform, updated custom index and SBT offset). |
| vertex-formats | All 14 RT v2 vertex formats (`R8G8_*`, `R8G8B8A8_*`, `R16G16_*`, `R16G16B16A16_*`, `R32G32_SFLOAT`, `R32G32B32_SFLOAT`, `R32G32B32A32_SFLOAT`, `A2B10G10R10_UNORM_PACK32`), non-indexed, `UINT16`/`UINT32` indexed, 2-byte/1-byte unaligned addresses, and odd strides verified via hits and position fetch. |
| multi-queue | Queue family verification (`family[0]` gfx/compute/transfer, `family[1]` transfer), timeline semaphore staging handoff, and `family[1]` AS build/copy with timeline handoff to `family[0]` compute & graphics ray queries. |
| cache-viewport | `VkPipelineCache` serialize/deserialize + UUID mismatch invalidation, plus `VK_KHR_maintenance1` positive vs negative viewport height flip with fragment ray query. |
| fixed-texel | A texture sampled at a constant place between two ray queries, which crashes Apple's shader compiler unless the driver hides the constant. |
