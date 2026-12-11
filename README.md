# nanite-webgpu-cpp

An independent MIT C++20 virtualized-geometry library under development, inspired
by [Scthe/nanite-webgpu](https://github.com/Scthe/nanite-webgpu) and informed by
the expanded native implementation developed in DwarfEngine.

**Current status: NG2 CPU extraction is verified within its recorded Linux scope.
NG3 adds payload/runtime targets, an optional direct WebGPU frontend and standalone
GPU examples. NG3 is verified within Linux x86_64/GCC15.2 Release RTX3080/Vulkan scope after
complete user Dawn19/19, wgpu19/19 and integration4/4 checks, with no failures/skips
and matching source/binary/package identities. Engine adoption, backend distribution
and optional plugin integration remain later work.**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel 4
# Full regression execution is reserved for the user:
ctest --test-dir build --output-on-failure
cmake --install build --prefix /your/prefix
```

Offline build: pinned private meshoptimizer sources are included with their MIT
notice; no backend, parser, network fetch or engine checkout is required.
Installed consumers use `find_package(nanite_webgpu CONFIG REQUIRED)` and
`target_link_libraries(game PRIVATE nanite_webgpu::cpu)`.
See [CPU API and limits](docs/CPU_API.md).

The intended library accepts neutral mesh streams and caller-managed rendering
integration. It will provide meshlet/hierarchy cooking, GPU-selected hardware
rendering, bounded page streaming, and an optional full-precision hybrid path.
Dawn and wgpu-native are intended native backends; exact supported profiles require
execution tests. Hardware rendering must not require optional 64-bit atomics.
Browser/WASM and additional reference features are a separately qualified track.
No Epic Nanite asset/API compatibility or universal performance claim is made.

- [Architecture and API sketches](docs/ARCHITECTURE.md)
- [Feature disposition and delivery sequence](docs/ROADMAP.md)
- [Third-party provenance policy](THIRD_PARTY_NOTICES.md)
- [MIT license](LICENSE)

Other engines must be able to consume the library without DwarfEngine, its ECS,
plugin SDK, UI, asset layout or source checkout. DwarfEngine is a planned consumer;
its integration and plugin lifecycle remain in its own repository.

Repository publication does not by itself establish support for any platform or backend.

## NG3 GPU/runtime extraction in progress

The optional GPU/runtime implementation and standalone offscreen demo are being
qualified. See [runtime API and ownership](docs/RUNTIME_API.md) for neutral graphics
operations, explicit material/coordinate integration, caller-owned submission/IO,
completion-safe pooling and paged coverage. Dawn and wgpu are explicit separate
native frontend builds; wgpu hybrid requires the qualified Depth32Float profile.
No backend binaries or engine-private headers are bundled. NG3 is not signed off;
full user qualification and later engine/plugin adoption remain separate gates.
