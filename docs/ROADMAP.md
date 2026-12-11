# Delivery sequence and feature disposition

NG0 design/scaffolding is complete. NG2 now implements the independent CPU target,
CLI and tests. NG2 is verified within Linux x86_64/GCC15.2 CPU scope after the
user complete eight-library/three-integration regression, with zero failures/skips
and matching source/binary identities. The initial include-audit false positive
was repaired without changing library algorithms or weakening numerical checks.
NG3 GPU/runtime/frontend extraction is verified within Linux x86_64/GCC15.2 Release
RTX3080/Vulkan scope after complete user Dawn19/19, wgpu19/19 and integration4/4
regression, with zero failures/skips and matching source/binary/package identities.
NG4+ remains unstarted. The
consumer orchestration roadmap lives in the DwarfEngine repository at
`docs/systems/virtualized_geometry/NANITE_CPP_AND_VG_PLUGIN_IMPLEMENTATION_ROADMAP.md`.
This project remains independently buildable and its architecture must not require
that private development checkout.

1. NG1: independent native precision feasibility; no big backend build before the
   chosen feature/shader path is shown to work.
2. NG2: neutral CPU library, validation/cook/payload/page tests and installed consumer.
3. NG3: shared runtime with direct WebGPU frontend and standalone rendering example.
4. NG4: pinned backend Debug/Release candidates and fresh delivery qualification.
5. NG5–NG10: DwarfEngine adoption, backend qualification, generic integration and
   optional provider; these steps live in the consumer, not this library's core.
6. NG11: separately qualified expanded features and actual browser/WASM delivery.

| Reference/expanded capability | Disposition |
| --- | --- |
| Meshlets, automatic hierarchy/LOD, shared multi-instance geometry, textured material ranges | Retain current native algorithms and expose independently in NG2/NG3. |
| Conservative errors/coverage validation and stalled simplification | Retain native additions; do not degrade them to mirror a simpler reference. |
| GPU selection, frustum culling, indirect hardware drawing | Retain NG3; same-frame CPU oracle is not a production substitute. |
| Bounded paging, coarse coverage, completion-safe eviction/reload | Retain native additions in NG3 even though reference lacks full streaming. |
| Optional occlusion | Retain current qualified semantics, including current paged/hybrid bypasses; expanded per-meshlet/cone/two-pass variants need separate evidence. |
| Hybrid compute visibility/material resolve | Retain full32-bit depth plus32-bit identity; Dawn/wgpu parity is an NG1/NG3 execution gate, not an assumed feature. |
| Shadows, material/depth composition and editor picking integration | Preserve consumer integration; generic hooks do not transfer entire engine rendering ownership. |
| Diagnostics, freeze/error/quality/culling controls | Library exposes values/settings; optional example exposes controls; no GUI dependency in core. |
| Billboard impostors | Scheduled NG11 expansion, not currently promised by native baseline or silently enabled in consumer. |
| Quantized vertex positions/octahedral encoding | Scheduled NG11 optional codec exploration; no silent lossy change to existing payloads. |
| OBJ/glTF loaders and standalone demo | Optional example/tool adapters; neutral core accepts geometry from any caller. |
| Browser UI, Deno and WASM preprocessing | Deno/TS runtime is intentionally not a native dependency; browser C++/WASM frontend is NG11, separately tested. |
| Skinned/morph/soft-body VG | Outside initial rigid-mesh scope. Conventional consumer rendering continues. |
| Epic Nanite files/APIs | Unsupported; this is an independent implementation. |

MIT reference inspiration does not imply identical API or full feature parity.
Record Passed/Failed/Not Run/Unsupported per backend/OS/API/driver/configuration.
No public feature, portability or performance claim precedes evidence.

## NG3 accepted GPU/runtime extraction

Shared GPU packing/planning/shaders, graphics operations, page scheduling/residency,
completion retirement and the optional native WebGPU frontend pass complete user
Dawn19/19, wgpu19/19 and integration4/4 checks. Both installed runtime consumers
build/render with original sources and the authoring cooker unavailable. Exact
source/binary/package identities reconcile; existing numerical assertions remain.
wgpu hybrid requires the tested Depth32Float profile; failed Depth24Plus remains
rejected. See RUNTIME_API.md for limits. Engine adoption, backend distributions and
optional plugin integration remain NG4 and later; none has started.
