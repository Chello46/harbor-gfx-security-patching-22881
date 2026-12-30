"""Minimal OBJ and glTF 2.0 mesh parser with strict bounds validation."""

from __future__ import annotations

import base64
import binascii
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gfx_engine.assets.material_resolver import resolve_asset_path
from gfx_engine.errors import AssetFormatError, MeshBoundsError

MAX_VERTICES = 200_000
MAX_FACES = 400_000
MAX_BUFFER_BYTES = 32 * 1024 * 1024

_COMPONENT_DTYPES: dict[int, tuple[np.dtype[Any], int]] = {
    5121: (np.dtype("<u1"), 1),
    5123: (np.dtype("<u2"), 2),
    5125: (np.dtype("<u4"), 4),
    5126: (np.dtype("<f4"), 4),
}
_TYPE_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
}
_ALLOWED_DATA_PREFIXES = (
    "data:application/octet-stream;base64,",
    "data:application/gltf-buffer;base64,",
    "data:;base64,",
)


@dataclass(frozen=True)
class MeshData:
    """Normalized triangle mesh ready for software rasterization."""

    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    indices: np.ndarray
    material_name: str | None = None


def _compute_vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(positions, dtype=np.float32)
    if len(indices) == 0:
        return normals
    v0 = positions[indices[:, 0]]
    v1 = positions[indices[:, 1]]
    v2 = positions[indices[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, indices[:, 0], face_normals)
    np.add.at(normals, indices[:, 1], face_normals)
    np.add.at(normals, indices[:, 2], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-8, lengths, 1.0)
    normals = normals / safe
    return normals.astype(np.float32)


def _parse_finite_float(token: str, kind: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise MeshBoundsError(f"Malformed float in OBJ {kind}") from exc
    if not math.isfinite(value):
        raise MeshBoundsError(f"Non-finite float in OBJ {kind}")
    return value


def _parse_obj_token(token: str) -> tuple[int, int | None, int | None]:
    parts = token.split("/")
    if len(parts) > 3 or parts[0] == "":
        raise MeshBoundsError("Malformed OBJ face index token")
    try:
        v_idx = int(parts[0])
        vt_idx = int(parts[1]) if len(parts) > 1 and parts[1] != "" else None
        vn_idx = int(parts[2]) if len(parts) > 2 and parts[2] != "" else None
    except ValueError as exc:
        raise MeshBoundsError("Non-integer OBJ face index") from exc
    return v_idx, vt_idx, vn_idx


def _validate_obj_index(raw_idx: int, count: int, kind: str) -> int:
    if raw_idx < 0:
        raise MeshBoundsError(f"Negative OBJ {kind} index is forbidden")
    if raw_idx == 0 or raw_idx > count:
        raise MeshBoundsError(f"OBJ {kind} index out of bounds")
    return raw_idx - 1


def _append_obj_face(
    tokens: list[str],
    raw_pos: list[tuple[float, float, float]],
    raw_uv: list[tuple[float, float]],
    raw_nrm: list[tuple[float, float, float]],
    out_pos: list[tuple[float, float, float]],
    out_uv: list[tuple[float, float]],
    out_nrm: list[tuple[float, float, float]],
    out_idx: list[tuple[int, int, int]],
    vert_cache: dict[tuple[int, int | None, int | None], int],
) -> None:
    corners: list[int] = []
    for tok in tokens:
        rv, rvt, rvn = _parse_obj_token(tok)
        vi = _validate_obj_index(rv, len(raw_pos), "vertex")
        vti = _validate_obj_index(rvt, len(raw_uv), "uv") if rvt is not None else None
        vni = _validate_obj_index(rvn, len(raw_nrm), "normal") if rvn is not None else None
        key = (vi, vti, vni)
        if key not in vert_cache:
            if len(out_pos) >= MAX_VERTICES:
                raise MeshBoundsError("Mesh vertex count exceeds MAX_VERTICES")
            vert_cache[key] = len(out_pos)
            out_pos.append(raw_pos[vi])
            out_uv.append(raw_uv[vti] if vti is not None else (0.0, 0.0))
            out_nrm.append(raw_nrm[vni] if vni is not None else (0.0, 0.0, 1.0))
        corners.append(vert_cache[key])
    tri_count = len(corners) - 2
    if len(out_idx) + tri_count > MAX_FACES:
        raise MeshBoundsError("Mesh face count exceeds MAX_FACES")
    for fan in range(1, len(corners) - 1):
        out_idx.append((corners[0], corners[fan], corners[fan + 1]))


def _append_vec(target: list[Any], values: tuple[float, ...], limit: int, label: str) -> None:
    if len(target) >= limit:
        raise MeshBoundsError(f"OBJ {label} count exceeds MAX_VERTICES")
    target.append(values)


def parse_obj_text(text: str) -> MeshData:
    """Parse minimal Wavefront OBJ text with strict index, float, and count checks."""
    raw_pos: list[tuple[float, float, float]] = []
    raw_uv: list[tuple[float, float]] = []
    raw_nrm: list[tuple[float, float, float]] = []
    out_pos: list[tuple[float, float, float]] = []
    out_uv: list[tuple[float, float]] = []
    out_nrm: list[tuple[float, float, float]] = []
    out_idx: list[tuple[int, int, int]] = []
    vert_cache: dict[tuple[int, int | None, int | None], int] = {}
    material_name: str | None = None
    has_explicit_normals = False

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            vals = (_parse_finite_float(parts[1], "v"), _parse_finite_float(parts[2], "v"), _parse_finite_float(parts[3], "v"))
            _append_vec(raw_pos, vals, MAX_VERTICES, "vertex")
        elif tag == "vt" and len(parts) >= 3:
            vals2 = (_parse_finite_float(parts[1], "vt"), _parse_finite_float(parts[2], "vt"))
            _append_vec(raw_uv, vals2, MAX_VERTICES, "uv")
        elif tag == "vn" and len(parts) >= 4:
            vals_n = (_parse_finite_float(parts[1], "vn"), _parse_finite_float(parts[2], "vn"), _parse_finite_float(parts[3], "vn"))
            _append_vec(raw_nrm, vals_n, MAX_VERTICES, "normal")
            has_explicit_normals = True
        elif tag == "usemtl" and len(parts) >= 2:
            material_name = parts[1]
        elif tag == "f" and len(parts) >= 4:
            _append_obj_face(parts[1:], raw_pos, raw_uv, raw_nrm, out_pos, out_uv, out_nrm, out_idx, vert_cache)

    positions = np.asarray(out_pos, dtype=np.float32) if out_pos else np.zeros((0, 3), dtype=np.float32)
    uvs = np.asarray(out_uv, dtype=np.float32) if out_uv else np.zeros((0, 2), dtype=np.float32)
    indices = np.asarray(out_idx, dtype=np.int64) if out_idx else np.zeros((0, 3), dtype=np.int64)
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(uvs)):
        raise MeshBoundsError("OBJ geometry contains non-finite floats")
    if has_explicit_normals and out_nrm:
        normals = np.asarray(out_nrm, dtype=np.float32)
        if not np.all(np.isfinite(normals)):
            raise MeshBoundsError("OBJ normals contain non-finite floats")
    else:
        normals = _compute_vertex_normals(positions, indices)
    return MeshData(positions=positions, normals=normals, uvs=uvs, indices=indices, material_name=material_name)


def parse_obj_file(path: str | Path) -> MeshData:
    """Load and parse a Wavefront OBJ file with size bounds."""
    file_path = Path(path)
    if file_path.stat().st_size > MAX_BUFFER_BYTES:
        raise MeshBoundsError("OBJ file exceeds MAX_BUFFER_BYTES")
    return parse_obj_text(file_path.read_text(encoding="utf-8"))


def _decode_gltf_buffer(buf_def: dict[str, Any], base_dir: Path | None) -> bytes:
    if not isinstance(buf_def, dict):
        raise AssetFormatError("glTF buffer entry must be an object")
    uri = buf_def.get("uri")
    if not isinstance(uri, str) or not uri:
        raise AssetFormatError("glTF buffer missing URI")
    if uri.startswith("data:"):
        b64_part = ""
        for prefix in _ALLOWED_DATA_PREFIXES:
            if uri.startswith(prefix):
                b64_part = uri[len(prefix) :]
                break
        else:
            raise AssetFormatError("Unsupported glTF data URI media type")
        max_b64_len = ((MAX_BUFFER_BYTES + 2) // 3) * 4 + 16
        if len(b64_part) > max_b64_len:
            raise MeshBoundsError("glTF embedded buffer exceeds MAX_BUFFER_BYTES")
        try:
            raw = base64.b64decode(b64_part, validate=True)
        except binascii.Error as exc:
            raise AssetFormatError("Malformed base64 payload in glTF buffer") from exc
    else:
        if base_dir is None:
            raise AssetFormatError("External glTF buffer requires base directory")
        if not uri.lower().endswith(".bin"):
            raise AssetFormatError("External glTF buffer URI must reference a .bin file")
        resolved = resolve_asset_path(base_dir, uri)
        if resolved.stat().st_size > MAX_BUFFER_BYTES:
            raise MeshBoundsError("glTF binary buffer exceeds MAX_BUFFER_BYTES")
        raw = resolved.read_bytes()
    if len(raw) > MAX_BUFFER_BYTES:
        raise MeshBoundsError("glTF buffer exceeds MAX_BUFFER_BYTES")
    declared = buf_def.get("byteLength")
    if declared is not None:
        if not isinstance(declared, int) or isinstance(declared, bool) or declared < 0 or declared > len(raw):
            raise MeshBoundsError("glTF buffer byteLength out of bounds")
        raw = raw[:declared]
    return raw


def _validate_int_field(mapping: dict[str, Any], key: str, default: int | None = None) -> int:
    val = mapping.get(key, default)
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise MeshBoundsError(f"glTF field {key!r} must be a non-negative integer")
    return val


def _check_accessor_bounds(
    buf_len: int,
    bv_offset: int,
    bv_length: int,
    acc_offset: int,
    count: int,
    elem_size: int,
    stride: int,
) -> int:
    if bv_offset + bv_length > buf_len:
        raise MeshBoundsError("glTF bufferView exceeds buffer byteLength")
    if acc_offset > bv_length:
        raise MeshBoundsError("glTF accessor byteOffset exceeds bufferView byteLength")
    required = 0 if count == 0 else (count - 1) * stride + elem_size
    if acc_offset + required > bv_length:
        raise MeshBoundsError("glTF accessor exceeds bufferView bounds")
    return required


def _read_accessor(doc: dict[str, Any], buffers: list[bytes], accessor_idx: int) -> np.ndarray:
    accessors = doc.get("accessors") or []
    buffer_views = doc.get("bufferViews") or []
    if not isinstance(accessor_idx, int) or isinstance(accessor_idx, bool) or not (0 <= accessor_idx < len(accessors)):
        raise MeshBoundsError("glTF accessor index out of bounds")
    acc = accessors[accessor_idx]
    bv_idx = _validate_int_field(acc, "bufferView")
    if bv_idx >= len(buffer_views):
        raise MeshBoundsError("glTF bufferView index out of bounds")
    bv = buffer_views[bv_idx]
    buf_idx = _validate_int_field(bv, "buffer")
    if buf_idx >= len(buffers):
        raise MeshBoundsError("glTF buffer index out of bounds")
    raw = buffers[buf_idx]
    comp_type = acc.get("componentType")
    acc_type = acc.get("type")
    if comp_type not in _COMPONENT_DTYPES or acc_type not in _TYPE_COMPONENTS:
        raise MeshBoundsError("Unsupported glTF accessor componentType or type")
    dtype, comp_size = _COMPONENT_DTYPES[comp_type]
    ncomp = _TYPE_COMPONENTS[acc_type]
    count = _validate_int_field(acc, "count")
    max_elems = MAX_FACES * 3 if acc_type == "SCALAR" else MAX_VERTICES
    if count > max_elems:
        raise MeshBoundsError("glTF accessor count exceeds limit")
    elem_size = ncomp * comp_size
    bv_offset = _validate_int_field(bv, "byteOffset", 0)
    bv_length = _validate_int_field(bv, "byteLength")
    acc_offset = _validate_int_field(acc, "byteOffset", 0)
    stride = _validate_int_field(bv, "byteStride", elem_size)
    if stride < elem_size or stride % comp_size != 0:
        raise MeshBoundsError("Invalid glTF bufferView byteStride")
    required = _check_accessor_bounds(len(raw), bv_offset, bv_length, acc_offset, count, elem_size, stride)
    if count == 0:
        return np.zeros((0,) if ncomp == 1 else (0, ncomp), dtype=dtype)
    start = bv_offset + acc_offset
    slice_bytes = raw[start : start + required]
    if stride == elem_size:
        arr = np.frombuffer(slice_bytes, dtype=dtype, count=count * ncomp).copy()
    else:
        rows = [slice_bytes[i * stride : i * stride + elem_size] for i in range(count)]
        arr = np.frombuffer(b"".join(rows), dtype=dtype, count=count * ncomp).copy()
    return arr if ncomp == 1 else arr.reshape((count, ncomp))


def _extract_gltf_indices(
    doc: dict[str, Any],
    buffers: list[bytes],
    prim: dict[str, Any],
    vertex_count: int,
) -> np.ndarray:
    if "indices" in prim:
        raw_idx = _read_accessor(doc, buffers, prim["indices"])
        if raw_idx.ndim != 1 or raw_idx.dtype == np.dtype("<f4"):
            raise MeshBoundsError("glTF indices accessor must be SCALAR integer")
        flat_idx = raw_idx.astype(np.int64)
        if len(flat_idx) % 3 != 0:
            raise MeshBoundsError("glTF triangle index count must be divisible by 3")
        if len(flat_idx) // 3 > MAX_FACES:
            raise MeshBoundsError("glTF face count exceeds MAX_FACES")
        if len(flat_idx) > 0 and (int(np.min(flat_idx)) < 0 or int(np.max(flat_idx)) >= vertex_count):
            raise MeshBoundsError("glTF face index out of vertex bounds")
        return flat_idx.reshape((-1, 3))
    if vertex_count % 3 != 0:
        raise MeshBoundsError("glTF non-indexed vertex count must be divisible by 3")
    if vertex_count // 3 > MAX_FACES:
        raise MeshBoundsError("glTF face count exceeds MAX_FACES")
    return np.arange(vertex_count, dtype=np.int64).reshape((-1, 3))


def parse_gltf_dict(doc: dict[str, Any], base_dir: str | Path | None = None) -> MeshData:
    """Parse a minimal glTF 2.0 JSON dictionary with strict buffer/accessor bounds."""
    if not isinstance(doc, dict):
        raise AssetFormatError("glTF document must be a JSON object")
    asset = doc.get("asset")
    if isinstance(asset, dict) and asset.get("version") not in (None, "2.0"):
        raise AssetFormatError("Unsupported glTF version")
    root = Path(base_dir) if base_dir is not None else None
    raw_buffers = doc.get("buffers")
    if not isinstance(raw_buffers, list) or not raw_buffers:
        raise AssetFormatError("glTF document missing buffers")
    buffers = [_decode_gltf_buffer(b, root) for b in raw_buffers]
    meshes = doc.get("meshes") or []
    if not meshes or not meshes[0].get("primitives"):
        raise AssetFormatError("glTF document missing mesh primitive")
    prim = meshes[0]["primitives"][0]
    attrs = prim.get("attributes") or {}
    if "POSITION" not in attrs:
        raise AssetFormatError("glTF primitive missing POSITION attribute")
    positions = _read_accessor(doc, buffers, attrs["POSITION"]).astype(np.float32)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise MeshBoundsError("glTF POSITION accessor must be VEC3")
    if len(positions) > MAX_VERTICES or not np.all(np.isfinite(positions)):
        raise MeshBoundsError("glTF positions exceed limits or contain NaN/Inf")
    indices = _extract_gltf_indices(doc, buffers, prim, len(positions))
    if "NORMAL" in attrs:
        normals = _read_accessor(doc, buffers, attrs["NORMAL"]).astype(np.float32)
        if normals.shape != positions.shape or not np.all(np.isfinite(normals)):
            raise MeshBoundsError("glTF NORMAL attribute invalid or non-finite")
    else:
        normals = _compute_vertex_normals(positions, indices)
    if "TEXCOORD_0" in attrs:
        uvs = _read_accessor(doc, buffers, attrs["TEXCOORD_0"]).astype(np.float32)
        if uvs.shape != (len(positions), 2) or not np.all(np.isfinite(uvs)):
            raise MeshBoundsError("glTF TEXCOORD_0 attribute invalid or non-finite")
    else:
        uvs = np.zeros((len(positions), 2), dtype=np.float32)
    mat_idx = prim.get("material")
    mat_name: str | None = None
    if isinstance(mat_idx, int) and not isinstance(mat_idx, bool) and 0 <= mat_idx < len(doc.get("materials", [])):
        mat_name = str(doc["materials"][mat_idx].get("name", f"mat_{mat_idx}"))
    return MeshData(positions=positions, normals=normals, uvs=uvs, indices=indices, material_name=mat_name)


def parse_gltf_file(path: str | Path) -> MeshData:
    """Load and parse a minimal glTF 2.0 JSON file from disk."""
    file_path = Path(path)
    if file_path.stat().st_size > MAX_BUFFER_BYTES:
        raise MeshBoundsError("glTF JSON file exceeds MAX_BUFFER_BYTES")
    try:
        doc = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AssetFormatError("Malformed glTF JSON") from exc
    return parse_gltf_dict(doc, base_dir=file_path.parent)


def load_mesh(path: str | Path) -> MeshData:
    """Dispatch mesh loading by file extension (.obj or .gltf)."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".obj":
        return parse_obj_file(file_path)
    if suffix == ".gltf":
        return parse_gltf_file(file_path)
    raise MeshBoundsError("Unsupported mesh file extension")
