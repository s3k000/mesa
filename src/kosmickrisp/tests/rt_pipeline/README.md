# Headless VK_KHR_ray_tracing_pipeline regression test

From this directory on Linux run

```sh
./run.sh
./run.sh --check-kill-switch
./run.sh raygen-miss triangle-hit recursion
```

`VK_KHR_ray_tracing_pipeline` and `VK_KHR_pipeline_library` are enabled by
default on Apple10+ RT v2 hosts (`KK_KOSM_RT_PIPELINE=0` acts as a kill-switch
that hides both extensions). `run.sh` runs the functional cases with
`KK_KOSM_RT_PIPELINE` unset to verify default-on behavior, and
`--check-kill-switch` verifies `KK_KOSM_RT_PIPELINE=0` hides both extensions
while unset exposes them on Apple10+.

Requires a C11 compiler, Vulkan 1.3+ headers and loader, and either
`glslangValidator` or `glslc` with `GL_EXT_ray_tracing` support (plus
`spirv-val` when available). Set `VK_DRIVER_FILES` to an absolute ICD manifest
to target a specific driver.

| Case | Expected result |
| --- | --- |
| `--check-kill-switch` | With `KK_KOSM_RT_PIPELINE=0`, neither `VK_KHR_ray_tracing_pipeline` nor `VK_KHR_pipeline_library` is advertised; with `KK_KOSM_RT_PIPELINE` unset on Apple10+ RT v2, both are advertised. |
| `raygen-miss` | Empty TLAS traversal enters the Miss shader and writes exact payload values to both an SSBO and an `rgba8` storage image. |
| `triangle-hit` | Multi-geometry BLAS + multi-instance scaled/translated TLAS verifying barycentrics, `gl_InstanceID`, `gl_InstanceCustomIndexEXT`, `gl_GeometryIndexEXT`, `gl_PrimitiveID`, `gl_ObjectToWorldEXT`, `gl_WorldToObjectEXT`, `gl_HitTEXT`, and `gl_HitKindEXT`. |
| `sbt-records` | Inline `shaderRecordEXT` per group, non-minimal SBT strides/offsets, multiple raygen/miss/hit groups, `sbtRecordOffset` and `sbtRecordStride` selection, plus `VK_PIPELINE_CREATE_LIBRARY_BIT_KHR` library linking and handle matching. |
| `anyhit` | Non-opaque stacked triangles exercising `ignoreIntersectionEXT` cutout, `gl_RayFlagsOpaqueEXT` AnyHit bypass, all-ignored fallthrough to Miss, and `terminateRayEXT` early stop. |
| `procedural-aabb` | AABB BLAS with analytic sphere Intersection shader calling `reportIntersectionEXT(t, customHitKind)`, 16-byte `hitAttributeEXT`, AnyHit front-face ignore fallback to back-face hit, ClosestHit, and AABB-corner Miss. |
| `callable` | Sequential and nested `executeCallableEXT` with `callableDataEXT`, inline callable SBT records, `vkGetRayTracingShaderGroupStackSizeKHR`, and dynamic `vkCmdSetRayTracingPipelineStackSizeKHR`. |
| `recursion` | ClosestHit firing secondary hit and miss `traceRayEXT` rays (`maxRayRecursionDepth >= 2`) and verifying parent `gl_PrimitiveID`, `gl_WorldRayOriginEXT`, `gl_HitTEXT`, and `shaderRecordEXT` remain intact after the nested call. |
| `indirect` | Direct and `vkCmdTraceRaysIndirectKHR` zero-dimension no-ops preserve buffer sentinels, followed by a 3D `4x3x2` indirect ray dispatch verifying all 24 invocations without overrun, and the same launch with `vkCmdTraceRaysIndirect2KHR` when `VK_KHR_ray_tracing_maintenance1` is there. |
| `shaders-from-lib` | Pipeline library containing Miss/ClosestHit stages (`groupCount=0`) linked into an executable pipeline whose `pGroups` index those imported library stages. |
| `as-serialize` | BLAS + TLAS serialization size queries, `vkCmdCopyAccelerationStructureToMemoryKHR`, `vkGetDeviceAccelerationStructureCompatibilityKHR` (valid & corrupted UUIDs), 56-byte header + duplicate/distinct TLAS bottom addresses, patched bottom-address round-trip, `vkCmdCopyMemoryToAccelerationStructureKHR` (including after destroying originals & same-CB), and tracing rays against the deserialized TLAS. |
| `watertightness` | 64-triangle closed fan (`closedFan` single-BLAS multi-geometry & `closedFan2` multi-BLAS multi-instance) with `VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR` + AnyHit counting exactly 1 hit on center vertex and all 64 shared radial edges. |
| `incoming-flags` | `gl_IncomingRayFlagsEXT` across all 256 flag combinations with pipeline `SKIP_AABBS` / `SKIP_TRIANGLES` via both `VkPipelineCreateFlags` and `VkPipelineCreateFlags2CreateInfoKHR` plus repeated back-to-back dispatches. |
| `limits` | A miss shader that keeps 17 KiB over 31 nested traces, a 1 x 32768 x 8193 launch, and an any-hit shader on two surfaces two units in the last place apart. |
| `many` | Pipelines of 4, 32 and 300 miss shaders, each called, with and without traces of their own four deep, and one of 8 intersection and 20 any-hit shaders. Prints how long each took to make. |
