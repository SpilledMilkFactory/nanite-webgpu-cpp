# Third-party provenance

The repository's original contributions are MIT licensed; see LICENSE.
Dependency and adapted-source notices remain separate and are not relicensed.
NG0 adds documentation only: no algorithm, shader, third-party binary or art has
been copied into this repository.

| Source | Reviewed reference | Current incorporation |
| --- | --- | --- |
| Scthe/nanite-webgpu | b9cd33f65bb3cdba0464717e0fa621d330d2116f; MIT; Copyright (c) 2024 Marcin Matuszczyk | Reference inspiration only at NG0. No TypeScript/WGSL copied. |
| DwarfEngine native VG | 0074c1b39945b7b933c85927710172c3b48df046 | Planned extraction; code not yet copied. Audit each moved contribution and dependencies before incorporation. |
| meshoptimizer | 6daea4695c48338363b08022d2fb15deaef6ac09; MIT | Planned CPU dependency, not fetched or vendored. Preserve upstream license on incorporation/distribution. |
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
