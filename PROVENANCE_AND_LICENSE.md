# Provenance, Dependencies, and License Grant (#22881)

## 1. Originality Statement

All task specifications, vulnerable baseline starter code (`workspace/gfx_engine/`), hardened reference implementation (`solution/gfx_engine/`), deterministic synthetic scene generator and assets (`workspace/data/`), hidden security grading tests (`tests/`), mutation testing harness (`scripts/run_mutations.py`), executable rubric (`rubric/`), and audit scripts contained in this package (`deliveries/22881/`) were authored originally for ClawHunt Order **#22881** (`B6 Security Patching·图形渲染引擎·专家·#13868`).

No private customer source code, production keys, third-party meshes/textures, personally identifiable information (PII), or copyrighted external repository code is included.

## 2. Public Standards & SPDX Dependency Table

| Component / Reference | Version / Standard | License / SPDX | Usage |
| --- | --- | --- | --- |
| Python Runtime & Standard Library (`base64`, `binascii`, `dataclasses`, `hashlib`, `json`, `math`, `os`, `pathlib`, `re`, `struct`, `subprocess`, `tempfile`, `time`, `tracemalloc`, `typing`, `zlib`, `ast`) | `3.12.10` | `PSF-2.0` | Engine parsers, texture loader, macro preprocessor, test runner, and AST audit |
| `numpy` | `2.5.5` | `BSD-3-Clause` | Mesh arrays, vector math, barycentric rasterization, and Z-buffer |
| `pytest` | `8.3.4` | `MIT` | Smoke and hidden evaluation suite execution |
| Wavefront `.obj` / `.mtl` Text Format | Public historical specification | Public format reference | Minimal mesh/material parsing |
| Khronos glTF 2.0 Specification (minimal subset) | glTF 2.0 (2017/2021) | Open standard reference (`CC-BY-4.0` spec documentation; clean-room minimal parser) | Minimal embedded/local `.bin` buffer, `bufferView`, and `accessor` parsing |
| Container Base Image (`python:3.12-slim`) | Reference only in `Dockerfile` | `PSF-2.0` / Debian DFSG | Offline container portability (`network_mode: "none"`) |

## 3. Written Authorization & License Grant

The original author hereby grants the client and authorized downstream recipients a **perpetual, worldwide, irrevocable, royalty-free, non-exclusive license** to use, copy, modify, distribute, execute, and create derivative works from this entire task package (`#22881`)—including:

1. **AI Model Training**: Pre-training, supervised fine-tuning (SFT), reinforcement learning from verifiable rewards (RLVR / RLHF), and synthetic curriculum authoring.
2. **Benchmark Evaluation**: Internal and external model capability evaluation, security regression testing, leaderboard execution, and automated rubric grading.
3. **Derivative Rewriting**: Editing, translating, refactoring, containerizing, or adapting the task specification, baseline, reference solution, test suite, mutation harness, and scoring rubric for downstream work.

This package is provided "AS IS", without warranty of any kind. The `gfx_engine` software rasterizer is designed strictly for offline security benchmarking and model training, not as a production GPU graphics engine.
