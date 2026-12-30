"""Pytest configuration for the hidden gfx_engine security evaluation suite."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HARBOR_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = HARBOR_ROOT / "workspace" / "data"
SCENES_DIR = DATA_DIR / "scenes"
GOLDEN_NPZ = DATA_DIR / "golden_frames.npz"
GOLDEN_HASHES = DATA_DIR / "golden_hashes.json"

_env_root = os.environ.get("GFX_ENGINE_ROOT")
TARGET_ROOT = Path(_env_root).resolve() if _env_root else (HARBOR_ROOT / "workspace").resolve()
if not (TARGET_ROOT / "gfx_engine").is_dir():
    raise RuntimeError(f"Invalid GFX_ENGINE_ROOT: missing gfx_engine package under {TARGET_ROOT}")
if str(TARGET_ROOT) not in sys.path:
    sys.path.insert(0, str(TARGET_ROOT))


@pytest.fixture(scope="session")
def golden_frames() -> dict[str, np.ndarray]:
    """Load golden reference frames generated from benign synthetic scenes."""
    with np.load(GOLDEN_NPZ) as data:
        return {name: data[name].copy() for name in data.files}


@pytest.fixture(scope="session")
def golden_hashes() -> dict[str, str]:
    """Load SHA-256 hashes of golden reference frames."""
    return json.loads(GOLDEN_HASHES.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def benign_specs() -> dict[str, tuple[dict[str, Any], Path]]:
    """Load scene specifications and asset directories for all benign scenes."""
    out: dict[str, tuple[dict[str, Any], Path]] = {}
    for name in ("scene_obj_textured", "scene_gltf_compressed", "scene_macro_lit"):
        sdir = SCENES_DIR / name
        spec = json.loads((sdir / "scene.json").read_text(encoding="utf-8"))
        out[name] = (spec, sdir)
    return out
