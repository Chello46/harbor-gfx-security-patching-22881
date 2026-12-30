"""Material manifest resolver and texture binder (vulnerable baseline)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gfx_engine.assets.texture_loader import load_gfxtex_file
from gfx_engine.errors import AssetFormatError


@dataclass(frozen=True)
class MaterialData:
    """Resolved material properties and optional decoded texture."""

    name: str
    diffuse: tuple[float, float, float]
    texture_label: str | None
    texture: np.ndarray | None


def resolve_asset_path(asset_root: str | Path, rel_path: str) -> Path:
    """Resolve an asset path relative to asset_root."""
    # VULNERABLE: no traversal/symlink/null-byte validation and leaks full path.
    joined = os.path.join(str(asset_root), rel_path)
    return Path(joined)


def _parse_mtl(text: str, target_name: str | None) -> tuple[str, tuple[float, float, float], str | None]:
    name = "default"
    diffuse = (0.8, 0.8, 0.8)
    tex_ref: str | None = None
    found = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(maxsplit=1)
        key = parts[0]
        val = parts[1] if len(parts) > 1 else ""
        if key == "newmtl":
            if found and target_name is not None:
                break
            name = val.strip() or "default"
            found = target_name is None or name == target_name
        elif key == "Kd" and (found or target_name is None):
            nums = [float(x) for x in val.split()[:3]]
            if len(nums) == 3:
                diffuse = (nums[0], nums[1], nums[2])
        elif key == "map_Kd" and (found or target_name is None):
            tex_ref = val.strip()
    return name, diffuse, tex_ref


def _parse_json_manifest(text: str, target_name: str | None) -> tuple[str, tuple[float, float, float], str | None]:
    doc = json.loads(text)
    if "materials" in doc and isinstance(doc["materials"], dict):
        mats = doc["materials"]
        chosen_name = target_name if (target_name in mats) else next(iter(mats))
        entry = mats[chosen_name]
    else:
        chosen_name = str(doc.get("name", "default"))
        entry = doc
    rgb = entry.get("diffuse", [0.8, 0.8, 0.8])
    diffuse = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    tex_ref = entry.get("texture")
    return chosen_name, diffuse, str(tex_ref) if tex_ref is not None else None


def parse_material_manifest(
    manifest_text: str,
    asset_root: str | Path,
    fmt: str = "mtl",
    material_name: str | None = None,
) -> MaterialData:
    """Parse material manifest text and load any referenced .gfxtex texture."""
    if fmt == "json":
        name, diffuse, tex_ref = _parse_json_manifest(manifest_text, material_name)
    elif fmt == "mtl":
        name, diffuse, tex_ref = _parse_mtl(manifest_text, material_name)
    else:
        raise AssetFormatError(f"Unsupported material format: {fmt}")

    texture: np.ndarray | None = None
    if tex_ref:
        tex_path = resolve_asset_path(asset_root, tex_ref)
        try:
            texture = load_gfxtex_file(tex_path)
        except Exception as exc:
            # VULNERABLE: leaks full resolved path and raw file content snippet.
            snippet = ""
            if tex_path.is_file():
                snippet = tex_path.read_text(encoding="utf-8", errors="replace")[:80]
            raise AssetFormatError(f"Failed to load {tex_path}: {exc} | content={snippet}") from exc
    return MaterialData(name=name, diffuse=diffuse, texture_label=tex_ref, texture=texture)


def load_material(
    material_path: str | Path,
    asset_root: str | Path,
    material_name: str | None = None,
) -> MaterialData:
    """Load a material manifest file (.mtl or .json) relative to asset_root."""
    path = Path(material_path)
    text = path.read_text(encoding="utf-8")
    fmt = "json" if path.suffix.lower() == ".json" else "mtl"
    return parse_material_manifest(text, asset_root=asset_root, fmt=fmt, material_name=material_name)
