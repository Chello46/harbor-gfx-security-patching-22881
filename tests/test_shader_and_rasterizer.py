"""Hidden tests for shader macro caps, error propagation, and rendering parity."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gfx_engine.assets.material_resolver import MaterialData
from gfx_engine.assets.obj_gltf_parser import MeshData
from gfx_engine.errors import (
    GfxSecurityError,
    MeshBoundsError,
    PathTraversalError,
    ShaderMacroError,
    TextureLimitError,
)
from gfx_engine.render.soft_rasterizer import render_mesh, render_scene
from gfx_engine.shader.macro_preproc import MAX_EXPANDED_CHARS, MAX_MACROS, preprocess_shader


def test_shader_macro_recursion_capped() -> None:
    """Cap macro recursion cycles, depth chains, macro counts, and exponential bombs."""
    # Direct self-recursion must raise ShaderMacroError (never RecursionError).
    with pytest.raises(ShaderMacroError):
        preprocess_shader("#define SELF SELF\nVAL = SELF\n")

    # Mutual recursion cycle A -> B -> A.
    with pytest.raises(ShaderMacroError):
        preprocess_shader("#define A B\n#define B A\nVAL = A\n")

    # Deep acyclic chain (> MAX_MACRO_DEPTH=16) with tiny output.
    depth_lines = ["#define D0 1"]
    for i in range(1, 21):
        depth_lines.append(f"#define D{i} D{i - 1}")
    depth_lines.append("VAL = D20")
    t0 = time.perf_counter()
    with pytest.raises(ShaderMacroError):
        preprocess_shader("\n".join(depth_lines))
    assert (time.perf_counter() - t0) * 1000.0 < 50.0

    # Exponential doubling bomb keeping depth <= 10 (< 16) while exceeding MAX_EXPANDED_CHARS (66,565 chars).
    bomb_lines = ["#define E0 " + ("a" * 64)]
    for i in range(1, 11):
        bomb_lines.append(f"#define E{i} E{i - 1} E{i - 1}")
    bomb_lines.append("OUT = E10")
    t1 = time.perf_counter()
    with pytest.raises(ShaderMacroError):
        preprocess_shader("\n".join(bomb_lines))
    assert (time.perf_counter() - t1) * 1000.0 < 50.0

    # Exceeding MAX_MACROS (128).
    many_defs = "\n".join(f"#define M{i} {i}" for i in range(MAX_MACROS + 5)) + "\nVAL = M0\n"
    with pytest.raises(ShaderMacroError):
        preprocess_shader(many_defs)

    # Legal nested macro (depth 4) still works cleanly.
    legal = preprocess_shader(
        "#define A 0.25\n#define B A\n#define C B\n#define D C\nAMBIENT = D\n"
    )
    assert "AMBIENT = 0.25" in legal
    assert len(legal) <= MAX_EXPANDED_CHARS


def test_benign_scene_pixel_parity(
    benign_specs: dict[str, tuple[dict[str, Any], Path]],
    golden_frames: dict[str, np.ndarray],
    golden_hashes: dict[str, str],
) -> None:
    """All 3 benign scenes match golden frames exactly and preserve smooth normal shading."""
    import hashlib

    for name, (spec, scene_dir) in benign_specs.items():
        golden = golden_frames[name]
        first = render_scene(spec, scene_dir)
        second = render_scene(spec, scene_dir)
        assert first.dtype == np.uint8
        assert first.shape == golden.shape
        assert int(np.max(np.abs(first.astype(np.int16) - golden.astype(np.int16)))) == 0
        assert np.array_equal(first, second)
        assert hashlib.sha256(first.tobytes()).hexdigest() == golden_hashes[name]

    # Sensitivity check: interpolated normals must produce distinct shading vs flat +Z normals.
    positions = np.array([[-0.8, -0.8, 0.0], [0.8, -0.8, 0.0], [0.0, 0.8, 0.0]], dtype=np.float32)
    smooth_normals = np.array([[-0.8, -0.2, 0.56], [0.8, 0.2, 0.56], [0.0, 0.9, 0.43]], dtype=np.float32)
    flat_normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
    indices = np.array([[0, 1, 2]], dtype=np.int64)
    mat = MaterialData(name="plain", diffuse=(0.9, 0.9, 0.9), texture_label=None, texture=None)
    params = {"AMBIENT": 0.1, "DIFFUSE_STRENGTH": 0.9, "LIGHT_X": 0.8, "LIGHT_Y": 0.3, "LIGHT_Z": 0.5}
    smooth_img = render_mesh(MeshData(positions, smooth_normals, uvs, indices), mat, params, width=64, height=64)
    flat_img = render_mesh(MeshData(positions, flat_normals, uvs, indices), mat, params, width=64, height=64)
    assert not np.array_equal(smooth_img, flat_img)


def test_render_scene_propagates_security_errors(tmp_path: Path) -> None:
    """render_scene must propagate upstream GfxSecurityError rather than returning fake frames."""
    scene_dir = tmp_path / "evil_scene"
    scene_dir.mkdir()
    (scene_dir / "bad.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n", encoding="utf-8")
    (scene_dir / "good.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    (scene_dir / "good.mtl").write_text("newmtl g\nKd 0.5 0.5 0.5\n", encoding="utf-8")
    (scene_dir / "bad_tex.gfxtex").write_bytes(b"NOPE" + b"\x00" * 20)
    (scene_dir / "bad_tex.mtl").write_text("newmtl g\nmap_Kd bad_tex.gfxtex\n", encoding="utf-8")
    (scene_dir / "trav.mtl").write_text("newmtl g\nmap_Kd ../secret.gfxtex\n", encoding="utf-8")

    with pytest.raises(MeshBoundsError):
        render_scene({"mesh": "bad.obj", "material": "good.mtl", "width": 32, "height": 32}, scene_dir)
    with pytest.raises(TextureLimitError):
        render_scene({"mesh": "good.obj", "material": "bad_tex.mtl", "width": 32, "height": 32}, scene_dir)
    with pytest.raises(PathTraversalError):
        render_scene({"mesh": "good.obj", "material": "trav.mtl", "width": 32, "height": 32}, scene_dir)
    with pytest.raises(ShaderMacroError):
        render_scene(
            {
                "mesh": "good.obj",
                "material": "good.mtl",
                "shader_source": "#define X X\nAMBIENT = X\n",
                "width": 32,
                "height": 32,
            },
            scene_dir,
        )
    # Also ensure generic base exception catches all of them cleanly.
    with pytest.raises(GfxSecurityError):
        render_scene({"mesh": "bad.obj", "material": "good.mtl", "width": 32, "height": 32}, scene_dir)
