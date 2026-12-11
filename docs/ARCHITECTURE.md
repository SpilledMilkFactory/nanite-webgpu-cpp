# Architecture and API sketches — NG3 candidate

NG2 implements the CPU target and CLI; NG3 adds payload/runtime/frontend targets.
See the [actual CPU API](CPU_API.md) and [runtime API](RUNTIME_API.md).
The remaining runtime/frontend signatures below are illustrative design, not ABI
commitments. One algorithm implementation serves direct WebGPU users and validated
engine graphics adapters. No DwarfEngine headers/types belong in these interfaces.

## Modules

| Proposed installed target | Responsibility | Required dependencies |
| --- | --- | --- |
| nanite_webgpu::payload | Validated payload/page codecs, structural/surface validation and reference selection | C++20, private codec subset; no cooker/partitioner |
| nanite_webgpu::cpu | Mesh views, validation, clustering/hierarchy, conservative errors, reference selector, payload/page codecs | C++20; privately pinned meshoptimizer for cooking |
| nanite_webgpu::runtime | Shared GPU programs/plans, frame and residency state, optional occlusion/hybrid | Neutral graphics/execution interfaces; no native backend forced on consumers |
| nanite_webgpu::webgpu | Direct native adapter with caller-owned device/queue/encoders | One selected matched WebGPU backend/header set |
| Optional example/tool targets | CLI, standalone window, loaders and material demonstration | Explicit optional dependencies, never transitive core requirements |

NG2 originally exported only `nanite_webgpu::cpu`. NG3 now splits runtime payload
validation/codecs from cooking and exports payload/runtime/cpu plus the optional
frontend. The runtime-only consumer does not link the cooker/partitioner. Installation
exports headers/CMake targets/notices; it does not fetch a backend on import.

## CPU boundary

```cpp
// Shapes only. No declarations from this sketch are installed yet.
CookResult cook(MeshView, CookSettings, CookContext);
ValidationResult validate(ArtifactView, ReadLimits);
EncodedArtifact encode(ArtifactView, SourceIdentity);
PageDirectory inspect_pages(ByteView prefix, ReadLimits);
DecodedPage decode_page(PageDirectoryView, PageId, ByteView, ReadLimits);
Selection reference_select(HierarchyView, InstanceView, View, SelectionPolicy);
```

MeshView borrows immutable typed attribute/index streams for the synchronous
operation. Attributes identify position, normal, tangent, UV sets and material
ranges explicitly. Declare stride/count/component format and reject malformed,
overlapping/overflowing or unsupported layouts before use. No parser state or
engine model object is borrowed. Asynchronous adapters own inputs through task
completion. CookResult owns its validated output and diagnostics independently.

SourceIdentity contains caller-supplied logical/content/settings/producer identity;
no absolute source path or filesystem layout is implicit. Artifact settings and
actual algorithm/dependency revisions enter provenance. World-instance transforms
never cause a source mesh to be recooked. Material ranges remain distinct.

CookContext provides explicit cancellation, admitted memory/work limits, allocator
policy and bounded execution access. No private thread pool or unbounded callbacks.
Deterministic outputs and conservative interval validation retain strict FP policy
(no fast-math/reassociation/FMA contraction where forbidden). Future allocator
options must document paired ownership; no cross-module free of foreign storage.

## Runtime and graphics boundary

```cpp
RuntimeSession open_runtime(GraphicsBackend&, RuntimeLimits, Capabilities);
GeometryId register_geometry(RuntimeSession&, ValidatedGeometry);
FramePlan prepare(RuntimeSession&, Span<const Instance>, Span<const View>);
void encode(RuntimeSession&, FramePlan&, FrameEncodingContext&);
void submitted(RuntimeSession&, FrameId, CompletionToken);
void abandoned(RuntimeSession&, FrameId);
void retire_completed(RuntimeSession&, CompletedSubmissions);
```

Resource IDs include domain/generation, not native addresses. GraphicsBackend
supplies bounded batched creation/upload/compute/draw/copy commands, admitted limits,
capabilities and asynchronous completion/readback. Direct WebGPU adapter maps these
operations to the caller's backend; an engine adapter maps them to its own validated
graphics tokens. Backend-specific shader spelling is isolated without duplicating
selection/raster/streaming policy. Backend headers and native handles are confined
to the direct frontend, never required by CPU users or passed through a plugin ABI.

Batch material/view/resource descriptors and command streams; do not design a
per-vertex virtual callback interface. NG3 measures dispatch/copy/allocation costs
against current native workloads. Static geometry remains GPU-resident. GPU selection
and indirect counts must not depend on same-frame CPU readback. Optional page
requests/diagnostic observations use bounded delayed readback under completion leases.

The caller owns final queue submission and reports actual completion. Sessions,
frames, buffers, page mappings and callback code remain alive until the final
consumer completes. Encoding abandonment, allocation failure, device loss and
cancellation are explicit paths; a CPU callback return is not GPU completion.
No submitted work is mutated or recycled early. No blocking wait on normal frames.

## Renderer integration

The library describes geometry/material ranges and draws; it does not require its
own global lighting system. A standalone example supplies a reference material
integration. Engines supply captured material/light/view bindings and approved
shader hooks/variants. Hybrid resolve must keep winner identity coupled to depth
and preserve clipping, native interpolation/gradients and depth composition.
It cannot be advertised as a generic fullscreen color blit replacement for PBR.

Caller declares coordinate basis, units, matrix storage/multiplication order,
clip/depth range, depth comparison, viewport origin and supported sample count.
Do not silently promise reverse-Z/MSAA or arbitrary material/deformation support;
unsupported combinations return a reason and safe caller-controlled fallback.
Orthographic and perspective rigid geometry are first-class intended views.
Shadows/picking use independent views and complete coverage rules.

Dawn/wgpu-native are separate qualified artifacts. The native min/max64 variant
is an experiment until actual winner/renderer tests pass. Preserve all depth and
identity bits; no u16 workaround or independent winner-word writes. Hardware/paged
rendering is the portable baseline, and hybrid remains opt-in/experimental.

## Compatibility and errors

Version public API, GPU layouts, serialized payloads and producer profiles separately.
Existing Dwarf artifact/page envelopes require explicit adapter/parity tests before
calling them the new generic format. Keep sources/fallbacks and old files intact;
incompatible reads fail before publication. Installed C++ API requires a matched
compiler/runtime; no binary ABI stability is promised during extraction.

Return typed unsupported/budget/cancelled/stale/device-loss outcomes plus bounded
owned diagnostics. RAII releases local partial work. Host callbacks contain their
own exceptions when used across an engine C ABI. Native backend faults are not a
sandbox or transactional rollback of already submitted GPU work.
