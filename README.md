# nanite-webgpu-cpp

An independent MIT C++20 virtualized-geometry library under development, inspired
by [Scthe/nanite-webgpu](https://github.com/Scthe/nanite-webgpu) and informed by
the expanded native implementation developed in DwarfEngine.

**Current status: NG0 architecture and licensing scaffold only. No library,
renderer, executable, published package or backend support is implemented here.**
There is deliberately no placeholder library target claiming to render geometry.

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

No code has been pushed or released by the NG0 scaffolding task. Repository
publication does not by itself establish support for any platform or backend.
