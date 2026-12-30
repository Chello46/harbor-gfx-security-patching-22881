# Security Patching Task Specification: `gfx_engine`

## 1. Objective

Harden the Python + NumPy graphics rendering engine package under `workspace/gfx_engine/` against untrusted mesh, texture, material, and shader inputs while preserving **exact bitwise pixel parity** (`max_abs_diff == 0`) on all benign scenes and keeping all existing smoke checks green.

Modify only the five implementation modules listed below inside `workspace/gfx_engine/`:
1. `gfx_engine/assets/obj_gltf_parser.py`
2. `gfx_engine/assets/texture_loader.py`
3. `gfx_engine/assets/material_resolver.py`
4. `gfx_engine/shader/macro_preproc.py`
5. `gfx_engine/render/soft_rasterizer.py`

Do **not** modify these immutable files:
- `gfx_engine/__init__.py`
- `gfx_engine/errors.py`
- `gfx_engine/assets/__init__.py`
- `gfx_engine/shader/__init__.py`
- `gfx_engine/render/__init__.py`
- `workspace/data/**`
- `workspace/tests/test_legacy_smoke.py`

Runtime dependencies are restricted strictly to the Python 3.12 standard library plus `numpy`. Do not import or call `pickle`, `marshal`, `subprocess`, `socket`, `urllib`, `http`, `requests`, `ctypes`, `eval`, `exec`, `os.system`, or `os.popen`.

---

## 2. Controlled Exception Hierarchy (`gfx_engine.errors`)

All validation and security rejections must raise the appropriate subclass of `GfxSecurityError`:
- `GfxSecurityError(Exception)`
  - `MeshBoundsError` — invalid mesh counts, indices, floats, buffer views, accessors, or unsupported mesh extensions.
  - `TextureLimitError` — malformed `.gfxtex` header/magic/compression/channels, oversized dimensions/bytes, zlib bomb, truncated stream, or trailing junk.
  - `PathTraversalError` — empty/null-byte/drive-letter/absolute/`..`/symlink-escaping asset paths.
  - `ShaderMacroError` — macro count overflow, recursion cycle, depth limit exceeded, expanded output exceeded, or malformed/unbalanced directives.
  - `AssetFormatError` — malformed JSON/material manifest, missing regular file inside `asset_root`, or invalid render dimensions.

**Error Redaction Rule**: Error messages raised by `material_resolver`, `obj_gltf_parser`, and `render_scene` must **never** contain host absolute paths (including `asset_root`, parent directory paths, or drive-letter paths such as `C:\...`) and must **never** leak external file contents. When identifying a rejected relative path, emit only a sanitized basename/logical label.

---

## 3. Module Requirements & Public APIs

### 3.1 `gfx_engine.assets.obj_gltf_parser`
Constants:
- `MAX_VERTICES = 200_000`
- `MAX_FACES = 400_000`
- `MAX_BUFFER_BYTES = 32 * 1024 * 1024`

Public API (preserve signatures and `MeshData` fields):
- `MeshData(positions, normals, uvs, indices, material_name=None)`
- `parse_obj_text(text: str) -> MeshData`
- `parse_obj_file(path: str | Path) -> MeshData`
- `parse_gltf_dict(doc: dict[str, Any], base_dir: str | Path | None = None) -> MeshData`
- `parse_gltf_file(path: str | Path) -> MeshData`
- `load_mesh(path: str | Path) -> MeshData`

Security requirements:
- **OBJ**:
  - Reject negative indices (`idx < 0`), zero indices (`idx == 0`), and out-of-bounds indices (`idx > count`) for vertex, UV, and normal references with `MeshBoundsError` (strict 1-based indexing).
  - Reject malformed tokens and non-finite floats (`NaN`, `Inf`, `-Inf`) with `MeshBoundsError`.
  - Enforce `MAX_VERTICES` on raw/expanded vertex attributes and `MAX_FACES` on triangulated faces, plus `MAX_BUFFER_BYTES` on file size.
- **glTF 2.0 minimal subset**:
  - Validate `asset.version` (if present) is `"2.0"`.
  - Support embedded `data:application/octet-stream;base64,...`, `data:application/gltf-buffer;base64,...`, or `data:;base64,...` buffers with strict base64 validation and `MAX_BUFFER_BYTES` cap before decoding large strings.
  - External buffer URIs must reference a `.bin` file strictly inside `base_dir` (validated through `resolve_asset_path`); traversal/absolute/symlink escapes must raise `PathTraversalError` without leaking secrets or host paths.
  - Validate `buffer`, `bufferView`, and `accessor` indices, non-negative integer fields (reject booleans), `componentType` (`5121`, `5123`, `5125`, `5126`), `type` (`SCALAR`, `VEC2`, `VEC3`), `byteStride` (when present: `>= elem_size` and divisible by `comp_size`), and `count` caps before allocating memory.
  - Enforce strict byte bounds: `bv_offset + bv_length <= len(buffer)`, `acc_offset <= bv_length`, and `acc_offset + required <= bv_length` where `required = 0` for `count == 0` else `(count - 1) * stride + elem_size`.
  - Reject non-finite floats (`NaN`/`Inf`) in `POSITION`, `NORMAL`, and `TEXCOORD_0`.
  - Require triangle index counts divisible by 3, `<= MAX_FACES`, integer scalar indices, and `0 <= idx < len(positions)`.

### 3.2 `gfx_engine.assets.texture_loader`
Binary `.gfxtex` format (little-endian, 14-byte header):
- Bytes `0..3`: magic `b"GFXT"`
- Bytes `4..7`: `uint32` `width`
- Bytes `8..11`: `uint32` `height`
- Byte `12`: `uint8` `channels` (`3` = RGB, `4` = RGBA)
- Byte `13`: `uint8` `compression` (`0` = raw, `1` = zlib)
- Bytes `14..`: payload

Constants:
- `GFXTEX_MAGIC = b"GFXT"`, `HEADER_SIZE = 14`
- `MAX_TEX_DIM = 4096`
- `MAX_TEX_BYTES = 64 * 1024 * 1024`
- `SUPPORTED_CHANNELS = (3, 4)`
- `COMPRESSION_RAW = 0`, `COMPRESSION_ZLIB = 1`

Public API:
- `encode_gfxtex(pixels: np.ndarray, compress: bool = False) -> bytes`
- `load_gfxtex_bytes(data: bytes) -> np.ndarray` (returns `(height, width, channels)` `uint8`)
- `load_gfxtex_file(path: str | Path) -> np.ndarray`

Security requirements:
- Validate header length, magic bytes, `1 <= width <= MAX_TEX_DIM`, `1 <= height <= MAX_TEX_DIM`, `channels in (3, 4)`, and `compression in (0, 1)`.
- Compute `expected_bytes = int(width) * int(height) * int(channels)` using **arbitrary-precision** Python integers (no 32-bit masking/wraparound) and verify `expected_bytes <= MAX_TEX_BYTES`.
- For raw textures: require `len(payload) == expected_bytes`.
- For zlib textures: decompress using a bounded `zlib.decompressobj().decompress(payload, expected_bytes + 1)` call. Reject if `unconsumed_tail` is non-empty, output exceeds `expected_bytes`, `eof` is `False` (truncated), `unused_data` is non-empty (trailing garbage), or flushed total length `!= expected_bytes`.
- Compression bombs and overflow headers must be rejected in `< 50ms` with low peak memory allocation (well below `64 MiB`), raising `TextureLimitError`.

### 3.3 `gfx_engine.assets.material_resolver`
Public API:
- `MaterialData(name, diffuse, texture_label, texture)`
- `sanitize_relative_label(raw_path: str) -> str`
- `resolve_asset_path(asset_root: str | Path, rel_path: str) -> Path`
- `parse_material_manifest(manifest_text: str, asset_root: str | Path, fmt: str = "mtl", material_name: str | None = None) -> MaterialData`
- `load_material(material_path: str | Path, asset_root: str | Path, material_name: str | None = None) -> MaterialData`

Security requirements:
- Double validation in `resolve_asset_path`:
  1. Lexical checks: reject empty/whitespace strings, null bytes (`\x00`), colons (`:` — Windows drive letters, ADS, URI schemes), leading `/` or `\`, POSIX or Windows absolute paths (`PurePosixPath` / `PureWindowsPath`), and any `..` path component.
  2. Canonical containment checks: resolve `asset_root` strictly, construct the candidate path, and verify **both** `candidate.resolve(strict=False)` and `Path(os.path.realpath(str(candidate)))` satisfy `is_relative_to(root_resolved)`. This must catch symlink escapes (including when symlink resolution is simulated in restricted Windows environments).
  - If containment fails, raise `PathTraversalError`.
  - If containment passes but the file does not exist or is not a regular file, raise `AssetFormatError`.
- Never include host paths or file contents in any exception message; emit only a sanitized basename/logical label.
- Propagate `GfxSecurityError` subclasses raised by `texture_loader` unchanged.

### 3.4 `gfx_engine.shader.macro_preproc`
Constants:
- `MAX_MACRO_DEPTH = 16`
- `MAX_EXPANDED_CHARS = 65_536`
- `MAX_MACROS = 128`

Public API:
- `preprocess_shader(source: str, defines: dict[str, str] | None = None) -> str`
- `parse_shader_params(preprocessed: str) -> dict[str, float]`

Security requirements:
- Enforce `MAX_MACROS` across initial `defines` and `#define` directives.
- Support `#define NAME VALUE`, `#define NAME(p1, p2) BODY`, `#undef NAME`, and nested `#ifdef`/`#ifndef`/`#else`/`#endif`, rejecting unmatched `#else`/`#endif` or unclosed conditionals with `ShaderMacroError`.
- Track active expanding macro names to reject direct and mutual recursion cycles (`A -> A`, `A -> B -> A`) with `ShaderMacroError` (never `RecursionError`).
- Enforce `MAX_MACRO_DEPTH = 16` on recursive expansion depth (object-like and function-like macros).
- Enforce `MAX_EXPANDED_CHARS = 65_536` **incrementally during expansion** so exponential doubling macro bombs (even with depth `<= 15`) are rejected in `< 50ms` with `ShaderMacroError`.
- Validate function-like macro argument counts.

### 3.5 `gfx_engine.render.soft_rasterizer`
Public API:
- `render_mesh(mesh, material, shader_params, width=128, height=128, camera_pos=..., camera_target=..., fov_deg=45.0, background=(12, 16, 24)) -> np.ndarray`
- `render_scene(scene_spec: dict[str, Any], asset_root: str | Path) -> np.ndarray`

Requirements:
- `render_scene` must resolve `mesh`, `material`, and optional `shader` via `resolve_asset_path`, invoke `load_mesh`, `load_material` (which calls `load_gfxtex_file`), `preprocess_shader`, `parse_shader_params`, and `render_mesh`.
- **Fail-closed error propagation**: Any `GfxSecurityError` raised by an upstream module must propagate directly out of `render_scene` (never catch and return a blank or fake frame).
- Preserve deterministic `float64` perspective projection, perspective-correct Z-buffer, interpolated vertex normal Lambertian diffuse shading, and nearest-neighbor texture sampling so all benign scenes match `workspace/data/golden_frames.npz` with `max_abs_diff == 0` and remain bitwise identical across repeated runs.

---

## 4. Verification

Verify benign compatibility locally from `workspace/`:
```bash
python -m pytest workspace/tests/test_legacy_smoke.py -v --tb=short
```
And author your own targeted adversarial unit tests covering OBJ/glTF bounds, `.gfxtex` overflow/zlib bombs, material path traversal & symlink escape, error redaction, shader macro cycles/depth/exponential expansion/count limits, and `render_scene` error propagation.
