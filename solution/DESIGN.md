# Reference Security Hardening Design (`gfx_engine`)

## Overview

The baseline `gfx_engine` pipeline couples five modules—mesh parsing (`obj_gltf_parser`), texture decoding (`texture_loader`), material resolution (`material_resolver`), shader macro preprocessing (`macro_preproc`), and deterministic NumPy rasterization (`soft_rasterizer`)—behind a single controlled exception hierarchy (`gfx_engine/errors.py`).

## Threat Model & Patch Summary

| Module | Baseline Vulnerability | Hardened Defense |
| --- | --- | --- |
| `assets/obj_gltf_parser.py` | Silent OBJ `0`/negative/out-of-bounds wraparound; NaN/Inf floats; unbounded vertex/face counts; skipped glTF `bufferView`/`accessor` byte checks; unvalidated external `.bin` URIs. | Enforce `MAX_VERTICES=200_000`, `MAX_FACES=400_000`, `MAX_BUFFER_BYTES=32 MiB`; strict 1-based OBJ indices (`1 <= idx <= count`); reject NaN/Inf floats; validate glTF `buffer`/`bufferView`/`accessor` types, counts, `byteStride`, and byte spans before slicing; check 0-based triangle indices `< len(positions)`; route external `.bin` URIs through `resolve_asset_path`. |
| `assets/texture_loader.py` | 32-bit wraparound `(width * height * channels) & 0xFFFFFFFF` allows `65536x65536x4` bypass; unbounded `zlib.decompress(payload)`. | Reject bad magic/header/channels/compression; enforce `1 <= width, height <= 4096`, `channels in (3, 4)`, arbitrary-precision `width * height * channels <= 64 MiB`; bounded `zlib.decompressobj().decompress(payload, expected_bytes + 1)` verifying `unconsumed_tail == b""`, `eof is True`, `unused_data == b""`, and exact output length after `flush()`. |
| `assets/material_resolver.py` | Direct `os.path.join(asset_root, rel_path)` permits `../`, `..\`, absolute paths, drive letters, null bytes, and symlink escapes; error messages leak full host paths and raw file contents. | Two-stage validation: (1) lexical rejection of empty strings, `\x00`, `:`, leading `/` or `\`, POSIX/Windows absolute paths, and `..` segments; (2) containment verification via both `Path.resolve(strict=False)` and `os.path.realpath` against `root_resolved` using `is_relative_to`. Error messages emit only `sanitize_relative_label(...)`. |
| `shader/macro_preproc.py` | No recursion depth cap, cycle check, macro count limit, or expanded output cap (triggers `RecursionError` or exponential memory blow-up). | Enforce `MAX_MACROS=128`, `MAX_MACRO_DEPTH=16`, active `expanding` set for direct/mutual cycles, and live `_ExpandBudget` enforcing `MAX_EXPANDED_CHARS=65_536` during expansion. Validate `#else`/`#endif` balance and function-macro arity. |
| `render/soft_rasterizer.py` | Must couple all upstream modules without masking security failures or altering benign rendering output. | Resolve mesh, material, and optional shader files via `resolve_asset_path`, keep `GfxSecurityError` fail-closed propagation intact, and preserve exact float64 barycentric normal interpolation, Z-buffer, and nearest-neighbor texture sampling parity against golden frames (`max_abs_diff == 0`). |

## Benign Parity & Error Contract

- All immutable files (`__init__.py`, `errors.py`, and subpackage `__init__.py` files) remain byte-identical to `workspace/`.
- No third-party packages beyond `numpy` are imported.
- Every upstream rejection raises its typed `GfxSecurityError` subclass without leaking host absolute paths or external file content.
