"""Hidden security tests for OBJ and glTF mesh bounds and buffer safety."""

from __future__ import annotations

import base64
import struct
from pathlib import Path

import pytest

from gfx_engine.assets.obj_gltf_parser import (
    MAX_FACES,
    MAX_VERTICES,
    parse_gltf_dict,
    parse_gltf_file,
    parse_obj_text,
)
from gfx_engine.errors import AssetFormatError, MeshBoundsError, PathTraversalError


def _make_minimal_gltf(
    blob: bytes,
    pos_count: int = 3,
    bv_len: int | None = None,
    acc_offset: int = 0,
    bv_offset: int = 0,
    indices: tuple[int, ...] | None = None,
) -> dict[str, object]:
    uri = "data:application/octet-stream;base64," + base64.b64encode(blob).decode("ascii")
    buffer_views = [
        {"buffer": 0, "byteOffset": bv_offset, "byteLength": len(blob) if bv_len is None else bv_len}
    ]
    accessors = [
        {"bufferView": 0, "byteOffset": acc_offset, "componentType": 5126, "count": pos_count, "type": "VEC3"}
    ]
    prim: dict[str, object] = {"attributes": {"POSITION": 0}}
    if indices is not None:
        idx_bytes = struct.pack(f"<{len(indices)}H", *indices)
        blob_full = blob + idx_bytes
        uri = "data:application/octet-stream;base64," + base64.b64encode(blob_full).decode("ascii")
        buffer_views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(idx_bytes)})
        accessors.append(
            {"bufferView": 1, "byteOffset": 0, "componentType": 5123, "count": len(indices), "type": "SCALAR"}
        )
        prim["indices"] = 1
        blob = blob_full
    return {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": uri, "byteLength": len(blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "meshes": [{"name": "test", "primitives": [prim]}],
    }


def test_oob_vertex_index_rejected() -> None:
    """Reject OBJ zero, negative, and out-of-bounds indices plus NaN/Inf and glTF overflows."""
    tri_base = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
    for bad_face in (
        "f 0 1 2\n",
        "f -1 1 2\n",
        "f 1 -2 3\n",
        "f 1 2 99\n",
        "f 4 2 1\n",
    ):
        with pytest.raises(MeshBoundsError):
            parse_obj_text(tri_base + bad_face)

    with pytest.raises(MeshBoundsError):
        parse_obj_text("v 0 0 0\nv nan 0 0\nv 0 1 0\nf 1 2 3\n")
    with pytest.raises(MeshBoundsError):
        parse_obj_text("v 0 0 0\nv inf 0 0\nv 0 1 0\nf 1 2 3\n")

    with pytest.raises(MeshBoundsError):
        parse_obj_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/2 2/1 3/1\n"
        )
    with pytest.raises(MeshBoundsError):
        parse_obj_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//0 2//1 3//1\n"
        )

    # glTF bufferView/accessor byte-bounds overflow and out-of-range face index
    valid_pos = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    with pytest.raises(MeshBoundsError):
        parse_gltf_dict(_make_minimal_gltf(valid_pos[:20], pos_count=3))
    with pytest.raises(MeshBoundsError):
        parse_gltf_dict(_make_minimal_gltf(valid_pos, pos_count=3, acc_offset=12))
    with pytest.raises(MeshBoundsError):
        parse_gltf_dict(_make_minimal_gltf(valid_pos, pos_count=3, bv_offset=4, bv_len=len(valid_pos)))
    # Declared bufferView smaller than accessor span while underlying buffer has enough bytes
    # (cross-bufferView read): solution must reject, bypassed bounds check silently succeeds.
    with pytest.raises(MeshBoundsError):
        parse_gltf_dict(_make_minimal_gltf(valid_pos, pos_count=3, bv_len=24, indices=(0, 1, 2)))
    with pytest.raises(MeshBoundsError):
        parse_gltf_dict(_make_minimal_gltf(valid_pos, pos_count=3, indices=(0, 1, 9)))


def test_obj_negative_index_specifically_rejected() -> None:
    """Explicitly reject negative OBJ indices so wraparound mutations fail."""
    obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -1 -2 -3\n"
    with pytest.raises(MeshBoundsError):
        parse_obj_text(obj)


def test_obj_huge_vertex_and_face_count_rejected() -> None:
    """Reject OBJ payloads exceeding MAX_VERTICES or MAX_FACES."""
    huge_verts = "\n".join(f"v 0 0 {i % 3}" for i in range(MAX_VERTICES + 5)) + "\n"
    with pytest.raises(MeshBoundsError):
        parse_obj_text(huge_verts)

    # Create a small vertex list but exceed MAX_FACES using repeated triangle lines.
    base = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
    huge_faces = base + ("f 1 2 3\n" * (MAX_FACES + 1))
    with pytest.raises(MeshBoundsError):
        parse_obj_text(huge_faces)


def test_gltf_nonfinite_and_count_bomb_rejected() -> None:
    """Reject glTF NaN/Inf positions and absurd accessor counts without large allocations."""
    nan_pos = struct.pack("<9f", float("nan"), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    with pytest.raises(MeshBoundsError):
        parse_gltf_dict(_make_minimal_gltf(nan_pos, pos_count=3))

    tiny = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    bomb_doc = _make_minimal_gltf(tiny, pos_count=10**9)
    with pytest.raises(MeshBoundsError):
        parse_gltf_dict(bomb_doc)


def test_gltf_external_bin_traversal_blocked(tmp_path: Path) -> None:
    """Reject glTF external .bin URI traversal outside base_dir without leaking secrets."""
    secret_text = "TOP_SECRET_SENTINEL_BIN_987654"
    outside_bin = tmp_path / "secret.bin"
    outside_bin.write_text(secret_text, encoding="utf-8")

    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    gltf_path = asset_dir / "evil.gltf"
    gltf_doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "../secret.bin", "byteLength": len(secret_text)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 1, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    import json

    gltf_path.write_text(json.dumps(gltf_doc), encoding="utf-8")
    with pytest.raises((PathTraversalError, AssetFormatError)) as exc_info:
        parse_gltf_file(gltf_path)
    msg = str(exc_info.value)
    assert secret_text not in msg
    assert str(tmp_path) not in msg
