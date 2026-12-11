# nanite-webgpu-cpp

An independent MIT C++20 virtualized-geometry library under development, inspired
by [Scthe/nanite-webgpu](https://github.com/Scthe/nanite-webgpu) and informed by
the expanded native implementation developed in DwarfEngine.

**Current status: NG2 CPU-library phase verified on Linux x86_64/GCC15.2.
Full regression suite passes eight library and three integration checks, with
matching source/binary identities. GPU rendering/runtime extraction is unstarted.**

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
