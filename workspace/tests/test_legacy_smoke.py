"""Legacy benign smoke tests for gfx_engine rendering parity and determinism."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parents[1]
SCENES_DIR = WORKSPACE_DIR / "data" / "scenes"
GOLDEN_NPZ = WORKSPACE_DIR / "data" / "golden_frames.npz"
GOLDEN_HASHES = WORKSPACE_DIR / "data" / "golden_hashes.json"

_target_env = os.environ.get("GFX_ENGINE_ROOT")
_import_root = Path(_target_env).resolve() if _target_env else WORKSPACE_DIR.resolve()
if str(_import_root) not in sys.path:
    sys.path.insert(0, str(_import_root))

from gfx_engine.render.soft_rasterizer import render_scene  # noqa: E402


def _load_scene_and_golden(scene_name: str) -> tuple[dict[str, object], Path, np.ndarray, str]:
    scene_dir = SCENES_DIR / scene_name
    spec = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    with np.load(GOLDEN_NPZ) as data:
        golden = data[scene_name].copy()
    expected_hash = json.loads(GOLDEN_HASHES.read_text(encoding="utf-8"))[scene_name]
    return spec, scene_dir, golden, expected_hash


def test_scene_obj_textured_smoke() -> None:
    """Textured OBJ scene renders identically to golden frame."""
    spec, scene_dir, golden, expected_hash = _load_scene_and_golden("scene_obj_textured")
    frame = render_scene(spec, scene_dir)
    assert frame.dtype == np.uint8
    assert frame.shape == golden.shape
    assert int(np.max(np.abs(frame.astype(np.int16) - golden.astype(np.int16)))) == 0
    assert hashlib.sha256(frame.tobytes()).hexdigest() == expected_hash


def test_scene_gltf_compressed_smoke() -> None:
    """Embedded glTF scene with zlib .gfxtex texture renders identically to golden frame."""
    spec, scene_dir, golden, expected_hash = _load_scene_and_golden("scene_gltf_compressed")
    frame = render_scene(spec, scene_dir)
    assert frame.dtype == np.uint8
    assert frame.shape == golden.shape
    assert int(np.max(np.abs(frame.astype(np.int16) - golden.astype(np.int16)))) == 0
    assert hashlib.sha256(frame.tobytes()).hexdigest() == expected_hash


def test_scene_macro_lit_smoke() -> None:
    """Macro-lit OBJ sphere renders identically to golden frame."""
    spec, scene_dir, golden, expected_hash = _load_scene_and_golden("scene_macro_lit")
    frame = render_scene(spec, scene_dir)
    assert frame.dtype == np.uint8
    assert frame.shape == golden.shape
    assert int(np.max(np.abs(frame.astype(np.int16) - golden.astype(np.int16)))) == 0
    assert hashlib.sha256(frame.tobytes()).hexdigest() == expected_hash


def test_repeat_render_bitwise_determinism() -> None:
    """Repeated renders across all benign scenes are bitwise identical."""
    for scene_name in ("scene_obj_textured", "scene_gltf_compressed", "scene_macro_lit"):
        spec, scene_dir, _, _ = _load_scene_and_golden(scene_name)
        first = render_scene(spec, scene_dir)
        second = render_scene(spec, scene_dir)
        assert np.array_equal(first, second)
