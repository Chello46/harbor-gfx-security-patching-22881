"""Hardened material manifest resolver with traversal protection and error redaction."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np

from gfx_engine.assets.texture_loader import load_gfxtex_file
from gfx_engine.errors import AssetFormatError, GfxSecurityError, PathTraversalError

_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]")
_MAX_LABEL_LEN = 64


@dataclass(frozen=True)
class MaterialData:
    """Resolved material properties and optional decoded texture."""

    name: str
    diffuse: tuple[float, float, float]
    texture_label: str | None
    texture: np.ndarray | None


def sanitize_relative_label(raw_path: str) -> str:
    """Return a short, path-free logical label safe for inclusion in error messages."""
    cleaned = raw_path.replace("\x00", "").replace("\\", "/").strip()
    leaf = cleaned.rsplit("/", 1)[-1] if cleaned else "asset"
    safe = _SAFE_LABEL_RE.sub("_", leaf)[:_MAX_LABEL_LEN]
    return safe or "asset"


def _raise_traversal(label: str, reason: str) -> Path:
    raise PathTraversalError(f"Rejected asset path {label!r}: {reason}")


def _extract_safe_parts(raw_path: str, label: str) -> list[str]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        _raise_traversal(label, "empty path")
    if "\x00" in raw_path:
        _raise_traversal(label, "null byte forbidden")
    if ":" in raw_path:
        _raise_traversal(label, "drive letter or scheme forbidden")
    if raw_path.startswith(("/", "\\")):
        _raise_traversal(label, "absolute path forbidden")
    if PurePosixPath(raw_path).is_absolute() or PureWindowsPath(raw_path).is_absolute():
        _raise_traversal(label, "absolute path forbidden")
    normalized = raw_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts:
        _raise_traversal(label, "no relative path component")
    if any(part == ".." for part in parts):
        _raise_traversal(label, "parent traversal forbidden")
    return parts


def _verify_containment(root_resolved: Path, candidate: Path, label: str) -> Path:
    resolved_path = candidate.resolve(strict=False)
    real_path = Path(os.path.realpath(str(candidate)))
    if not resolved_path.is_relative_to(root_resolved):
        _raise_traversal(label, "resolved path escapes asset root")
    if not real_path.is_relative_to(root_resolved):
        _raise_traversal(label, "realpath escapes asset root")
    if not resolved_path.is_file():
        raise AssetFormatError(f"Asset {label!r} not found or not a regular file")
    return resolved_path


def resolve_asset_path(asset_root: str | Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside asset_root without leaking host paths."""
    label = sanitize_relative_label(rel_path if isinstance(rel_path, str) else "asset")
    parts = _extract_safe_parts(rel_path, label)
    root_resolved = Path(asset_root).resolve(strict=True)
    candidate = root_resolved.joinpath(*parts)
    return _verify_containment(root_resolved, candidate, label)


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
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AssetFormatError("Malformed JSON material manifest") from exc
    if not isinstance(doc, dict):
        raise AssetFormatError("Material manifest must be a JSON object")
    if "materials" in doc and isinstance(doc["materials"], dict):
        mats = doc["materials"]
        if not mats:
            raise AssetFormatError("Empty materials dictionary")
        chosen_name = target_name if (target_name in mats) else next(iter(mats))
        entry = mats[chosen_name]
    else:
        chosen_name = str(doc.get("name", "default"))
        entry = doc
    if not isinstance(entry, dict):
        raise AssetFormatError("Material entry must be an object")
    rgb = entry.get("diffuse", [0.8, 0.8, 0.8])
    if not isinstance(rgb, list) or len(rgb) != 3:
        raise AssetFormatError("Material diffuse color must have 3 floats")
    diffuse = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    tex_ref = entry.get("texture")
    return chosen_name, diffuse, str(tex_ref) if tex_ref is not None else None


def parse_material_manifest(
    manifest_text: str,
    asset_root: str | Path,
    fmt: str = "mtl",
    material_name: str | None = None,
) -> MaterialData:
    """Parse material manifest text and safely load any referenced .gfxtex texture."""
    if fmt == "json":
        name, diffuse, tex_ref = _parse_json_manifest(manifest_text, material_name)
    elif fmt == "mtl":
        name, diffuse, tex_ref = _parse_mtl(manifest_text, material_name)
    else:
        raise AssetFormatError("Unsupported material format")

    texture: np.ndarray | None = None
    safe_label: str | None = None
    if tex_ref is not None:
        safe_label = sanitize_relative_label(tex_ref)
        tex_path = resolve_asset_path(asset_root, tex_ref)
        try:
            texture = load_gfxtex_file(tex_path)
        except GfxSecurityError:
            raise
        except OSError as exc:
            raise AssetFormatError(f"Failed to read texture {safe_label!r}") from exc
    return MaterialData(name=name, diffuse=diffuse, texture_label=safe_label, texture=texture)


def load_material(
    material_path: str | Path,
    asset_root: str | Path,
    material_name: str | None = None,
) -> MaterialData:
    """Load a material manifest file (.mtl or .json) relative to asset_root."""
    path = Path(material_path)
    label = sanitize_relative_label(path.name)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AssetFormatError(f"Failed to read material {label!r}") from exc
    fmt = "json" if path.suffix.lower() == ".json" else "mtl"
    return parse_material_manifest(text, asset_root=asset_root, fmt=fmt, material_name=material_name)
