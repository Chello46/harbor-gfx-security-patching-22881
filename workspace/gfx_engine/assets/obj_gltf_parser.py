"""Minimal OBJ and glTF 2.0 mesh parser (vulnerable baseline)."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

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


def _parse_obj_token(token: str) -> tuple[int, int | None, int | None]:
    parts = token.split("/")
    v_idx = int(parts[0])
    vt_idx = int(parts[1]) if len(parts) > 1 and parts[1] != "" else None
    vn_idx = int(parts[2]) if len(parts) > 2 and parts[2] != "" else None
    return v_idx, vt_idx, vn_idx


def _baseline_resolve_idx(raw_idx: int, count: int) -> int:
    # VULNERABLE: silently wraps zero/negative/out-of-bounds indices.
    if count == 0:
        return 0
    if raw_idx < 0:
        return (count + raw_idx) % count
    return (raw_idx - 1) % count


def parse_obj_text(text: str) -> MeshData:
    """Parse minimal Wavefront OBJ text into a normalized triangle mesh."""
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
            # VULNERABLE: no NaN/Inf check and no MAX_VERTICES limit.
            raw_pos.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "vt" and len(parts) >= 3:
            raw_uv.append((float(parts[1]), float(parts[2])))
        elif tag == "vn" and len(parts) >= 4:
            raw_nrm.append((float(parts[1]), float(parts[2]), float(parts[3])))
            has_explicit_normals = True
        elif tag == "usemtl" and len(parts) >= 2:
            material_name = parts[1]
        elif tag == "f" and len(parts) >= 4:
            corners: list[int] = []
            for tok in parts[1:]:
                rv, rvt, rvn = _parse_obj_token(tok)
                vi = _baseline_resolve_idx(rv, len(raw_pos))
                vti = _baseline_resolve_idx(rvt, len(raw_uv)) if rvt is not None else None
                vni = _baseline_resolve_idx(rvn, len(raw_nrm)) if rvn is not None else None
                key = (vi, vti, vni)
                if key not in vert_cache:
                    vert_cache[key] = len(out_pos)
                    out_pos.append(raw_pos[vi] if raw_pos else (0.0, 0.0, 0.0))
                    out_uv.append(raw_uv[vti] if (vti is not None and raw_uv) else (0.0, 0.0))
                    out_nrm.append(raw_nrm[vni] if (vni is not None and raw_nrm) else (0.0, 0.0, 1.0))
                corners.append(vert_cache[key])
            for fan in range(1, len(corners) - 1):
                out_idx.append((corners[0], corners[fan], corners[fan + 1]))

    positions = np.asarray(out_pos, dtype=np.float32) if out_pos else np.zeros((0, 3), dtype=np.float32)
    uvs = np.asarray(out_uv, dtype=np.float32) if out_uv else np.zeros((0, 2), dtype=np.float32)
    indices = np.asarray(out_idx, dtype=np.int64) if out_idx else np.zeros((0, 3), dtype=np.int64)
    if has_explicit_normals and out_nrm:
        normals = np.asarray(out_nrm, dtype=np.float32)
    else:
        normals = _compute_vertex_normals(positions, indices)
    return MeshData(positions=positions, normals=normals, uvs=uvs, indices=indices, material_name=material_name)


def parse_obj_file(path: str | Path) -> MeshData:
    """Load and parse a Wavefront OBJ file from disk."""
    content = Path(path).read_text(encoding="utf-8")
    return parse_obj_text(content)


def _decode_gltf_buffer(buf_def: dict[str, Any], base_dir: Path | None) -> bytes:
    uri = buf_def.get("uri")
    if not isinstance(uri, str) or not uri:
        raise AssetFormatError("glTF buffer missing URI")
    if uri.startswith("data:"):
        comma = uri.find(",")
        if comma < 0:
            raise AssetFormatError("Invalid glTF data URI")
        return base64.b64decode(uri[comma + 1 :])
    # VULNERABLE: reads arbitrary external or traversal .bin URI directly.
    if base_dir is None:
        raise AssetFormatError("External glTF buffer requires base directory")
    return (base_dir / uri).read_bytes()


def _read_accessor_raw(
    doc: dict[str, Any],
    buffers: list[bytes],
    accessor_idx: int,
) -> np.ndarray:
    acc = doc["accessors"][accessor_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    raw = buffers[bv["buffer"]]
    dtype, comp_size = _COMPONENT_DTYPES[acc["componentType"]]
    ncomp = _TYPE_COMPONENTS[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    # VULNERABLE: skips bufferView/accessor byte-bounds validation.
    byte_len = count * ncomp * comp_size
    chunk = raw[offset : offset + byte_len]
    usable = (len(chunk) // (ncomp * comp_size)) * (ncomp * comp_size)
    arr = np.frombuffer(chunk[:usable], dtype=dtype).copy()
    if ncomp == 1:
        return arr
    return arr.reshape((-1, ncomp))


def parse_gltf_dict(doc: dict[str, Any], base_dir: str | Path | None = None) -> MeshData:
    """Parse a minimal glTF 2.0 JSON dictionary into a triangle mesh."""
    if not isinstance(doc, dict):
        raise AssetFormatError("glTF document must be a JSON object")
    root = Path(base_dir) if base_dir is not None else None
    buffers = [_decode_gltf_buffer(b, root) for b in doc.get("buffers", [])]
    meshes = doc.get("meshes") or []
    if not meshes or not meshes[0].get("primitives"):
        raise AssetFormatError("glTF document missing mesh primitive")
    prim = meshes[0]["primitives"][0]
    attrs = prim.get("attributes") or {}
    positions = _read_accessor_raw(doc, buffers, attrs["POSITION"]).astype(np.float32)
    if "NORMAL" in attrs:
        normals = _read_accessor_raw(doc, buffers, attrs["NORMAL"]).astype(np.float32)
    else:
        normals = np.zeros_like(positions, dtype=np.float32)
    if "TEXCOORD_0" in attrs:
        uvs = _read_accessor_raw(doc, buffers, attrs["TEXCOORD_0"]).astype(np.float32)
    else:
        uvs = np.zeros((len(positions), 2), dtype=np.float32)
    if "indices" in prim:
        flat_idx = _read_accessor_raw(doc, buffers, prim["indices"]).astype(np.int64).reshape(-1)
        usable = (len(flat_idx) // 3) * 3
        indices = flat_idx[:usable].reshape((-1, 3))
    else:
        usable = (len(positions) // 3) * 3
        indices = np.arange(usable, dtype=np.int64).reshape((-1, 3))
    if "NORMAL" not in attrs and len(positions) > 0 and len(indices) > 0:
        valid = indices[(indices < len(positions)).all(axis=1)]
        normals = _compute_vertex_normals(positions, valid)
    mat_idx = prim.get("material")
    mat_name: str | None = None
    if isinstance(mat_idx, int) and 0 <= mat_idx < len(doc.get("materials", [])):
        mat_name = str(doc["materials"][mat_idx].get("name", f"mat_{mat_idx}"))
    return MeshData(positions=positions, normals=normals, uvs=uvs, indices=indices, material_name=mat_name)


def parse_gltf_file(path: str | Path) -> MeshData:
    """Load and parse a minimal glTF 2.0 JSON file from disk."""
    file_path = Path(path)
    doc = json.loads(file_path.read_text(encoding="utf-8"))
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
