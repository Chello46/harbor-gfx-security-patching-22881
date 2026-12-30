"""Deterministic generator for synthetic benign rendering scenes and golden frames."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = DATA_DIR.parent
SCENES_DIR = DATA_DIR / "scenes"

if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from gfx_engine.assets.texture_loader import encode_gfxtex  # noqa: E402
from gfx_engine.render.soft_rasterizer import render_scene  # noqa: E402


def _build_uv_sphere(
    rings: int,
    segments: int,
    radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions: list[list[float]] = []
    normals: list[list[float]] = []
    uvs: list[list[float]] = []
    indices: list[list[int]] = []

    for r in range(rings + 1):
        v = r / rings
        theta = v * math.pi
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        for s in range(segments + 1):
            u = s / segments
            phi = u * 2.0 * math.pi
            nx = sin_t * math.cos(phi)
            ny = cos_t
            nz = sin_t * math.sin(phi)
            positions.append([radius * nx, radius * ny, radius * nz])
            normals.append([nx, ny, nz])
            uvs.append([u, 1.0 - v])

    stride = segments + 1
    for r in range(rings):
        for s in range(segments):
            i0 = r * stride + s
            i1 = i0 + 1
            i2 = (r + 1) * stride + s
            i3 = i2 + 1
            if r != 0:
                indices.append([i0, i2, i1])
            if r != rings - 1:
                indices.append([i1, i2, i3])

    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(indices, dtype=np.int32),
    )


def _write_obj(
    path: Path,
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    material_name: str,
) -> None:
    lines = [
        "# Deterministic synthetic mesh generated for gfx_engine",
        f"usemtl {material_name}",
    ]
    for p in positions:
        lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    for uv in uvs:
        lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")
    for n in normals:
        lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    for tri in indices:
        a, b, c = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
        lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _make_checker_gradient_texture(size: int = 64) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            checker = ((x // 8) + (y // 8)) % 2
            if checker == 0:
                img[y, x] = (
                    int(60 + (180 * x) / (size - 1)),
                    int(90 + (140 * y) / (size - 1)),
                    220,
                )
            else:
                img[y, x] = (
                    int(235 - (120 * y) / (size - 1)),
                    int(175 - (80 * x) / (size - 1)),
                    75,
                )
    return img


def _make_stripe_rgba_texture(size: int = 64) -> np.ndarray:
    img = np.zeros((size, size, 4), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            band = (x + y) // 8
            if band % 2 == 0:
                img[y, x] = (70, int(110 + (130 * y) / (size - 1)), int(190 + (50 * x) / (size - 1)), 255)
            else:
                img[y, x] = (int(220 - (60 * x) / (size - 1)), 135, int(90 + (120 * y) / (size - 1)), 255)
    return img


def _build_scene_obj_textured() -> dict[str, Any]:
    sdir = SCENES_DIR / "scene_obj_textured"
    sdir.mkdir(parents=True, exist_ok=True)
    # Tilted cube-like quad box with smooth vertex normals per corner
    base = np.array(
        [
            [-0.75, -0.75, 0.75],
            [0.75, -0.75, 0.75],
            [0.75, 0.75, 0.75],
            [-0.75, 0.75, 0.75],
            [-0.75, -0.75, -0.75],
            [0.75, -0.75, -0.75],
            [0.75, 0.75, -0.75],
            [-0.75, 0.75, -0.75],
        ],
        dtype=np.float32,
    )
    yaw, pitch = 0.62, 0.42
    ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]], dtype=np.float32)
    rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]], dtype=np.float32)
    rot = rx @ ry
    pos = base @ rot.T
    nrm = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    uvs = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        dtype=np.float32,
    )
    idx = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [1, 5, 6], [1, 6, 2],
            [5, 4, 7], [5, 7, 6],
            [4, 0, 3], [4, 3, 7],
            [3, 2, 6], [3, 6, 7],
            [4, 5, 1], [4, 1, 0],
        ],
        dtype=np.int32,
    )
    _write_obj(sdir / "cube.obj", pos, nrm, uvs, idx, "cube_mat")
    (sdir / "checker.gfxtex").write_bytes(encode_gfxtex(_make_checker_gradient_texture(64), compress=False))
    (sdir / "cube.mtl").write_text(
        "newmtl cube_mat\nKd 0.9 0.9 0.9\nmap_Kd checker.gfxtex\n",
        encoding="utf-8",
        newline="\n",
    )
    (sdir / "shader.txt").write_text(
        "#define BASE_AMBIENT 0.22\n"
        "#define BASE_DIFFUSE 0.78\n"
        "AMBIENT = BASE_AMBIENT\n"
        "DIFFUSE_STRENGTH = BASE_DIFFUSE\n"
        "LIGHT_X = 0.50\n"
        "LIGHT_Y = 0.65\n"
        "LIGHT_Z = 0.60\n",
        encoding="utf-8",
        newline="\n",
    )
    spec: dict[str, Any] = {
        "name": "scene_obj_textured",
        "width": 96,
        "height": 96,
        "mesh": "cube.obj",
        "material": "cube.mtl",
        "material_name": "cube_mat",
        "shader": "shader.txt",
        "camera_pos": [0.0, 0.2, 3.2],
        "camera_target": [0.0, 0.0, 0.0],
        "fov_deg": 45.0,
        "background": [14, 18, 28],
    }
    (sdir / "scene.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8", newline="\n")
    return spec


def _build_scene_gltf_compressed() -> dict[str, Any]:
    sdir = SCENES_DIR / "scene_gltf_compressed"
    sdir.mkdir(parents=True, exist_ok=True)
    pos, nrm, uvs, idx = _build_uv_sphere(rings=12, segments=18, radius=0.95)
    pos_bytes = np.ascontiguousarray(pos, dtype="<f4").tobytes()
    nrm_bytes = np.ascontiguousarray(nrm, dtype="<f4").tobytes()
    uv_bytes = np.ascontiguousarray(uvs, dtype="<f4").tobytes()
    idx_bytes = np.ascontiguousarray(idx.reshape(-1), dtype="<u2").tobytes()
    blob = pos_bytes + nrm_bytes + uv_bytes + idx_bytes
    off_pos = 0
    off_nrm = off_pos + len(pos_bytes)
    off_uv = off_nrm + len(nrm_bytes)
    off_idx = off_uv + len(uv_bytes)
    uri = "data:application/octet-stream;base64," + base64.b64encode(blob).decode("ascii")
    gltf_doc = {
        "asset": {"version": "2.0", "generator": "gfx_engine-synthetic"},
        "buffers": [{"uri": uri, "byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(nrm_bytes)},
            {"buffer": 0, "byteOffset": off_uv, "byteLength": len(uv_bytes)},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx_bytes)},
        ],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": int(len(pos)), "type": "VEC3"},
            {"bufferView": 1, "byteOffset": 0, "componentType": 5126, "count": int(len(nrm)), "type": "VEC3"},
            {"bufferView": 2, "byteOffset": 0, "componentType": 5126, "count": int(len(uvs)), "type": "VEC2"},
            {"bufferView": 3, "byteOffset": 0, "componentType": 5123, "count": int(idx.size), "type": "SCALAR"},
        ],
        "materials": [{"name": "sphere_stripe"}],
        "meshes": [
            {
                "name": "sphere",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
    }
    (sdir / "sphere.gltf").write_text(json.dumps(gltf_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    (sdir / "stripe_comp.gfxtex").write_bytes(encode_gfxtex(_make_stripe_rgba_texture(64), compress=True))
    (sdir / "sphere_mat.json").write_text(
        json.dumps(
            {
                "name": "sphere_stripe",
                "diffuse": [1.0, 1.0, 1.0],
                "texture": "stripe_comp.gfxtex",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (sdir / "shader.txt").write_text(
        "#define USE_KEY_LIGHT\n"
        "#ifdef USE_KEY_LIGHT\n"
        "#define AMB 0.18\n"
        "#define DIF 0.82\n"
        "#else\n"
        "#define AMB 0.50\n"
        "#define DIF 0.30\n"
        "#endif\n"
        "AMBIENT = AMB\n"
        "DIFFUSE_STRENGTH = DIF\n"
        "LIGHT_X = -0.55\n"
        "LIGHT_Y = 0.60\n"
        "LIGHT_Z = 0.58\n",
        encoding="utf-8",
        newline="\n",
    )
    spec: dict[str, Any] = {
        "name": "scene_gltf_compressed",
        "width": 96,
        "height": 96,
        "mesh": "sphere.gltf",
        "material": "sphere_mat.json",
        "material_name": "sphere_stripe",
        "shader": "shader.txt",
        "camera_pos": [0.0, 0.0, 3.0],
        "camera_target": [0.0, 0.0, 0.0],
        "fov_deg": 45.0,
        "background": [10, 14, 22],
    }
    (sdir / "scene.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8", newline="\n")
    return spec


def _build_scene_macro_lit() -> dict[str, Any]:
    sdir = SCENES_DIR / "scene_macro_lit"
    sdir.mkdir(parents=True, exist_ok=True)
    pos, nrm, uvs, idx = _build_uv_sphere(rings=14, segments=20, radius=1.0)
    _write_obj(sdir / "lit_orb.obj", pos, nrm, uvs, idx, "orb_mat")
    (sdir / "orb.mtl").write_text(
        "newmtl orb_mat\nKd 0.86 0.72 0.52\n",
        encoding="utf-8",
        newline="\n",
    )
    # Legal nested macro chain with depth <= 4 plus conditional branches.
    (sdir / "shader.txt").write_text(
        "#define LEVEL_0 0.14\n"
        "#define LEVEL_1 LEVEL_0\n"
        "#define LEVEL_2 LEVEL_1\n"
        "#define LEVEL_3 LEVEL_2\n"
        "#ifdef ENABLE_SOFT_LIGHT\n"
        "#define DIFF_BASE 0.86\n"
        "#define DIFF_VAL DIFF_BASE\n"
        "#ifndef OVERRIDE_LIGHT\n"
        "#define LX 0.72\n"
        "#define LY 0.48\n"
        "#define LZ 0.50\n"
        "#else\n"
        "#define LX 0.0\n"
        "#define LY 0.0\n"
        "#define LZ 1.0\n"
        "#endif\n"
        "#else\n"
        "#define DIFF_VAL 0.25\n"
        "#define LX 0.0\n"
        "#define LY 1.0\n"
        "#define LZ 0.0\n"
        "#endif\n"
        "AMBIENT = LEVEL_3\n"
        "DIFFUSE_STRENGTH = DIFF_VAL\n"
        "LIGHT_X = LX\n"
        "LIGHT_Y = LY\n"
        "LIGHT_Z = LZ\n",
        encoding="utf-8",
        newline="\n",
    )
    spec: dict[str, Any] = {
        "name": "scene_macro_lit",
        "width": 96,
        "height": 96,
        "mesh": "lit_orb.obj",
        "material": "orb.mtl",
        "material_name": "orb_mat",
        "shader": "shader.txt",
        "defines": {"ENABLE_SOFT_LIGHT": "1"},
        "camera_pos": [0.0, 0.0, 3.0],
        "camera_target": [0.0, 0.0, 0.0],
        "fov_deg": 45.0,
        "background": [8, 12, 20],
    }
    (sdir / "scene.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8", newline="\n")
    return spec


def generate_all() -> dict[str, str]:
    """Generate all 3 synthetic scenes, golden_frames.npz, and golden_hashes.json."""
    builders = [
        _build_scene_obj_textured,
        _build_scene_gltf_compressed,
        _build_scene_macro_lit,
    ]
    frames: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    for builder in builders:
        spec = builder()
        name = spec["name"]
        frame = render_scene(spec, SCENES_DIR / name)
        frames[name] = frame
        hashes[name] = hashlib.sha256(frame.tobytes()).hexdigest()

    npz_path = DATA_DIR / "golden_frames.npz"
    np.savez(npz_path, **frames)
    hashes_path = DATA_DIR / "golden_hashes.json"
    hashes_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return hashes


if __name__ == "__main__":
    summary = generate_all()
    print(json.dumps(summary, indent=2))
