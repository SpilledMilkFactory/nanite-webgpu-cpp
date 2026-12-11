# CPU library — NG2 candidate

The C++20 target `nanite_webgpu::cpu` cooks neutral rigid triangle meshes, validates
hierarchies/cuts, selects reference cuts, and reads/writes legacy-compatible
artifact and paged payloads. GPU/runtime/frontends are later phases. API/ABI is
experimental 0.1; compile against the same headers/toolchain. There is no native
plugin ABI in this library.

```cpp
#include <nanite_webgpu/GeometryPages.h>
nanite_webgpu::Mesh mesh; // fill neutral typed vertices, indices, primitive ranges
const auto result = nanite_webgpu::cpu::CookMesh(nanite_webgpu::MeshView(mesh));
if (!result) { /* report result.error; keep caller fallback */ }
```

`MeshView` borrows contiguous typed `Vertex`, uint32 triangle indices and `Primitive`
ranges only for the synchronous call. Other strides/formats are explicitly converted
by the caller; the API never guesses byte strides. Validation/admission precedes
copying borrowed arrays. The result owns copied geometry independently of inputs.
Vertex position/normal/UV0/UV1/tangent and authored flags are explicit; joint/weight
and deformation flags preserve rejection of ineligible content. Material IDs are
opaque caller-table slots, with -1 meaning no material. The caller decides opacity
and eligibility before cooking; there is no material parser or texture lookup.

No coordinate or unit conversion is performed. Matrix storage is column-major,
multiplying column vectors. Reference selection currently admits the preserved
right-handed perspective or orthographic zero-to-one-depth projection forms.
Unsupported/nonfinite/singular/projective transforms fail with an empty cut and
reason. Complete coverage, conservative error, reflection/shear, near/inside
refinement and capacity rejection retain the existing algorithm. This is a CPU
reference oracle, not a runtime substitute for GPU-selected draws.

`Settings` retains its original count/work/byte ceilings and defaults (128 MiB
input, 512 MiB working); embedding hosts can impose tighter limits. Measurements
report admitted working bytes and peak private meshoptimizer allocation. Admission
is a conservative policy, not a process RSS hard cap. There is no hidden job pool,
clock or IO. Independent calls may run concurrently. Cancellation is a caller
`std::stop_token` or a noexcept polling callback with a context borrowed through the
call; source objects can also supply a retaining standard stop token. It is cooperative,
not a hard CPU deadline. Cancellation returns no partial hierarchy. Readers and
selection return/throw existing bounded diagnostics; they never repair corrupt data.
The source and output are not persistent across a foreign C ABI.

Strict FP options apply to the library including its private pinned meshoptimizer;
do not enable linker-level fast-math startup/flush-to-zero modes. Core admission
rejects unsupported subnormal handling. No approximation bound is loosened.

`DWVGCPU1` format1/cooker1/layout2 and `DWVGPAG1` format1/runtime1/profile1 remain
byte-compatible on the qualified matched producer profile. `AlgorithmProfile`
intentionally retains its legacy `gltf-owned-static-v1` spelling as a compatibility
tag; the API has no glTF dependency. SourceInfo carries caller logical identity,
content/settings/producer, material-table count and original transform. Legacy
logical-key constraints (bounded, nonempty, relative/non-URI) remain explicit.
These are payload compatibility rules, not required filesystem locations. SHA256,
semantic validation and budgets apply on reads; rehashed corruption is rejected.
No filesystem cache policy, source parser, asset manager or publication service
moves into core. Native importer/Ozz and engine fallback remain engine-owned.

The private meshoptimizer source is pinned, MIT, locally vendored for offline builds,
and symbol-prefixed, including allocator storage. It never changes another user's
meshoptimizer callbacks. Do not expose its private symbols as a supported API.
A future runtime-only target is NG3 work; this phase exports the CPU target only.

The optional `nanite_cpu_tool` supports `inspect INPUT.vgc`,
`cook-grid N NEW.vgc` (procedural demo, N=2..64), and
`pages INPUT.vgc NEW.vgpages` (validates every page). It refuses existing outputs,
stages before rename, and cleans owned partial output on exceptions. It is an
explicit offline tool, not a general mesh-file importer or a project cache manager.
Callers must serialize CLI writes to a destination; no interprocess writer lock is promised.
