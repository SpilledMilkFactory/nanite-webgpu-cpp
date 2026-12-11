# GPU/runtime API (NG3, experimental)

The CPU target remains independently usable. `nanite_webgpu::runtime` adds neutral
packing, planning, shader programs, page residency/scheduling and completion leases.
`nanite_webgpu::webgpu` is an optional native frontend; it never creates a device,
submits an application queue, owns an IO/job pool or chooses project assets.
The runtime links only `nanite_webgpu::payload` (validation/readers/codecs/reference
selection), with no cooker or meshlet-builder/partitioner dependency. The separate
`nanite_webgpu::cpu` target adds cooking for authoring tools/tests. The standalone
authoring demo links it explicitly; the installed runtime consumer instead reads
offline artifacts, with the cooker archive/tools hidden and symbols audited.
No frozen C++ ABI or backend binary distribution is implied.

## Build and install

```sh
cmake -S . -B build-runtime -DCMAKE_BUILD_TYPE=Release \
  -DNANITE_WEBGPU_BUILD_WEBGPU=ON -DNANITE_WEBGPU_BACKEND=dawn \
  -DNANITE_WEBGPU_PACKAGE=/absolute/path/to/matching/backend-package \
  -DNANITE_WEBGPU_BUILD_RUNTIME_DEMO=ON
cmake --build build-runtime --parallel 4
cmake --install build-runtime --prefix /absolute/path/to/install
```

For wgpu use `NANITE_WEBGPU_BACKEND=wgpu` and its exact header/library package.
No backend is fetched or rebuilt. The native frontend's CMake recipe currently
selects Linux `.so` packages; other native platforms and browser are unqualified.

An installed CPU/runtime consumer uses `find_package(nanite_webgpu CONFIG REQUIRED)`
and links `nanite_webgpu::cpu` or `nanite_webgpu::runtime` without any backend.
A direct consumer uses `find_package(nanite_webgpu CONFIG REQUIRED COMPONENTS webgpu)`
and links `nanite_webgpu::webgpu`, supplying `NANITE_WEBGPU_PACKAGE` at configure time.
The installed frontend rejects different native header/library SHA256 identities;
repeated discovery accepts only the same profile. Backend binaries/notices are not
copied into this source repository. Installed targets do not retain source/build paths.

## Shared graphics boundary and direct frontend

`PackGpuHierarchy`, `PackGpuInstance`, `PlanGpuFrame`, `PackGpuMetadata` and
`PlanGpuPageArena` use owned values, borrowed spans and `GraphicsLimits`. Keep the
validated immutable source through all consumers. Limits/capacities and strict
floating point rules retain the original implementation's envelopes.

`EncodeSelection` validates and stages the same instance/material/configuration
records, then emits select/prefix/emit dispatches through `GraphicsOperations`.
Adapters resolve semantic slots/stages to their own validated native resources.
Write spans expire when each callback returns; asynchronous transports copy them.
No per-bundle CPU selector, map or wait drives the GPU cut. On callback failure,
discard the partially encoded command stream. Resource creation, shader/layout
binding and draw submission belong to the consumer/graphics adapter.

The optional direct frontend implements those operations with native WebGPU.
It provides immutable hardware upload, GPU-driven geometry/frame objects, baseline
raster pipelines, GPU page arenas/delayed requests, occlusion and optional hybrid.
Ordinary hardware needs no optional atomic feature. Upload/encoding/destruction
must use the constructing graphics owner. The consumer pumps native events.
Revision-transition all-resident upload may wait for validation; per-frame selection
and streaming never wait for a CPU-selected current-frame cut.

## Coordinates and material contract

Coordinates are supplied explicitly. Default coordinate basis is identity.
`SourceInfo::nodeTransform` carries arbitrary supported affine transforms. The
optional render-coordinate basis is a validated signed axis permutation; this
preserves exact existing adapter arithmetic, including reflected tangent handedness.
It is applied exactly once when preparing hardware/page vertices. `sourceToRender`
relates source hierarchy bounds to those baked vertices for view interval packing.

Material modules supply `VertexOut` with clipPos/worldPos/n/uv/uv1/tangent/clusterDebug,
`frame.viewProj`, `transformed_normal` and `orientation_sign`. Geometry storage uses
group3; the frame/material and shadow layouts are caller-owned. Baseline shading
supplies `fragment_shader_main`. Hybrid also supplies `hybrid_shade` with explicit
UV0/UV1 derivatives. The library neither guesses texture roles nor rewrites/parses
consumer shader bodies. See `examples/runtime_demo/Material.h` for a minimal module.
`tests/LegacyMaterialAdapter.h` is deliberately test-only: it adapts a frozen original
material implementation to compare unchanged PBR, clipping and sampler assertions.
It is not linked into the library or exported as its material policy.

Hybrid requires explicit device feature enablement and a positive executed profile.
Dawn uses atomic-vec2u-min-max. The pinned wgpu implementation uses native u64 min/max
with exactly the same high32-depth/low32-reference bits, clear values and tie order.
The wgpu Vulkan Depth24Plus experiment failed one-ULP mixed-depth ordering: that
hybrid profile is rejected before shader encoding. The candidate wgpu profile uses
Depth32Float and must pass the same exact winner/material assertions. This does not
alter any engine depth format. The baseline hardware path remains available.
Eight-ULP depth bounds are unchanged; no u16 packing or independent-word atomics.

## Completion, pooling and paging

The application captures exact device/domain/source/mapping generations.
`SubmissionRetirement::Retain` runs before submission. After the final consuming
host submit, `ObserveSubmittedWork` (or the generic completion signal) records actual
queue completion. Only owner-thread `Pump` releases resources. Pending and failed
signals do not qualify reuse. Close stops admission without freeing work. Explicit
`RetireDestroyedDevice` requires destruction/drain of that device, never a timeout.
Discard encoders/commands before abandoning unsubmitted leases. Drain before
registry/pool destruction; destroying a live registry is a programming error.

`GpuFramePool` enforces eight frames and 64MiB transient storage. Reuse requires
successful final-consumer completion and release of every external generation lease.
Call Acquire, Encode, PrepareSubmission, host submit, Submitted, then Pump. Explicit
abandonment requires encoder discard. Trim completed frames when reclaiming page
mappings. No native GPU operation occurs from a completion callback. Hybrid uses a
separate shared 64MiB `MemoryBudget`; reserve `HybridFrame::RequiredBytes` and retain
that lease across cached/submitted generations. The demo uses that admission path.

`PageResidency` owns weak slot generations, pinned roots and immutable captures.
Physical buffers belong to the graphics adapter. Eviction changes future mappings;
a captured mapping keeps its slots unavailable until its final GPU consumer retires.
`PageStreaming` owns one immutable source registration and bounded requests/results.
Across at most eight sources, the caller shares at most two read starts and two
upload starts per pump and supplies contained IO, cancellation, decode scheduling
and staging admission. Completion tickets reject stale/duplicate/canceled results.
Decoded pages retain caller byte-budget leases. Integrity failures are terminal for
that source; a new immutable source is required for recovery. Publish only after all
pinned pages are resident. Fine demand comes from matching delayed GPU requests.
Advance instance config.w's request rotation by64 modulo page count between admitted
readbacks, as in the original runtime, to avoid starving a stable >64-page miss set.
No current-frame readback is required to render complete resident coarse coverage.

## Qualification limits

NG3 is verified within Linux x86_64/GCC15.2 Release RTX3080/Vulkan scope. Complete
user regression passes Dawn19/19, wgpu19/19 and integration4/4, with zero failures,
skips or inventory discrepancies and matching source/binary/package identities.
Both source-denied installed runtime consumers build/render without cooker/tools.
Focused Debug CPU/runtime, scoped ASan/UBSan/LSan and legacy byte parity also pass.
The engine NG3 report records exact checks, source identities, original failures and
limits. No browser, Windows, broad driver, full-engine integration,
performance promotion, stable ABI or optional-engine-plugin claim follows.
Historical NG2 provenance/runner describe their frozen CPU-only candidate. Use the
NG3 manifest/runner for the expanded candidate; do not weaken historical hash guards.
