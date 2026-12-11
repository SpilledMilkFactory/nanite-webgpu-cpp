# Third-party provenance

The repository's original contributions are MIT licensed; see LICENSE.
Dependency and adapted-source notices remain separate and are not relicensed.
NG2 copies original native C++ CPU algorithms and procedural tests from the owner’s
DwarfEngine checkout under the explicitly requested MIT extraction. No third-party
shader, binary or art is copied. Exact source/destination hashes and adaptations
are in `docs/NG2_SOURCE_PROVENANCE.json`.

| Source | Reviewed reference | Current incorporation |
| --- | --- | --- |
| Scthe/nanite-webgpu | b9cd33f65bb3cdba0464717e0fa621d330d2116f; MIT; Copyright (c) 2024 Marcin Matuszczyk | Reference inspiration only at NG0. No TypeScript/WGSL copied. |
| DwarfEngine native VG | 0074c1b39945b7b933c85927710172c3b48df046 | NG2 CPU algorithm/reference/codec and procedural test extraction from d7fa1f7cb43426e5fe22ef5afe18f200aeb85ba4; Copyright (c) 2026 Chris Sutton; MIT by owner authorization. |
| meshoptimizer | 6daea4695c48338363b08022d2fb15deaef6ac09; MIT | Private CPU source dependency vendored under third_party/meshoptimizer with full LICENSE.md. External symbols/allocator storage are prefixed at compile time; source otherwise unchanged. |
| Dawn / wgpu-native | Exact source, header and binary pins to be qualified separately | Planned optional backends, none bundled here. Each keeps its licenses and transitive notices. |

Reference license: https://github.com/Scthe/nanite-webgpu/blob/b9cd33f65bb3cdba0464717e0fa621d330d2116f/LICENSE

Before moving code, record original repository/commit/path, content digest,
copyright/license, copied versus independently implemented provenance, adaptations
and destination. Substantial adapted Scthe code/shaders retain its original full
MIT notice; the reference author's notice is not replaced by the new author line.
Do not infer that the entire expanded C++ implementation is a literal TS port.

No Epic code, proprietary engine project, original character/demo art, approval
store, user asset, browser dependency payload or private screenshot is included.
New examples use procedural or separately documented redistributable fixtures.
The code license does not grant permission to redistribute third-party art.
METIS and browser WASM preprocessors are not compulsory dependencies: current
native cooking uses meshoptimizer's native partitioning and validation.
