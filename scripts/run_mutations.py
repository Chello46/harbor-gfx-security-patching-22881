"""Mutation testing harness injecting 12 security and rendering faults into temp copies."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HARBOR_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = HARBOR_ROOT / "solution"


@dataclass(frozen=True)
class MutationSpec:
    """Definition of a single graphics-engine security or rendering mutation."""

    mutation_id: str
    category: str
    description: str
    rel_file: str
    target: str
    replacement: str


MUTATIONS: tuple[MutationSpec, ...] = (
    MutationSpec(
        mutation_id="M01_disable_face_index_bounds",
        category="Mesh Bounds",
        description="Disable zero and upper-bound checks on OBJ face indices",
        rel_file="gfx_engine/assets/obj_gltf_parser.py",
        target=(
            "    if raw_idx == 0 or raw_idx > count:\n"
            "        raise MeshBoundsError(f\"OBJ {kind} index out of bounds\")"
        ),
        replacement=(
            "    if raw_idx == 0 or raw_idx > count:\n"
            "        return ((raw_idx - 1) % count) if count else 0"
        ),
    ),
    MutationSpec(
        mutation_id="M02_allow_negative_obj_index",
        category="Mesh Bounds",
        description="Allow negative OBJ indices by wrapping relative to array length",
        rel_file="gfx_engine/assets/obj_gltf_parser.py",
        target=(
            "    if raw_idx < 0:\n"
            "        raise MeshBoundsError(f\"Negative OBJ {kind} index is forbidden\")"
        ),
        replacement=(
            "    if raw_idx < 0:\n"
            "        raw_idx = count + 1 + raw_idx"
        ),
    ),
    MutationSpec(
        mutation_id="M03_allow_gltf_buffer_overflow",
        category="glTF Buffer Safety",
        description="Bypass bufferView/accessor byte-bounds check and silently truncate",
        rel_file="gfx_engine/assets/obj_gltf_parser.py",
        target=(
            "    required = _check_accessor_bounds(len(raw), bv_offset, bv_length, acc_offset, count, elem_size, stride)\n"
            "    if count == 0:\n"
            "        return np.zeros((0,) if ncomp == 1 else (0, ncomp), dtype=dtype)\n"
            "    start = bv_offset + acc_offset\n"
            "    slice_bytes = raw[start : start + required]\n"
            "    if stride == elem_size:\n"
            "        arr = np.frombuffer(slice_bytes, dtype=dtype, count=count * ncomp).copy()\n"
            "    else:\n"
            "        rows = [slice_bytes[i * stride : i * stride + elem_size] for i in range(count)]\n"
            "        arr = np.frombuffer(b\"\".join(rows), dtype=dtype, count=count * ncomp).copy()\n"
            "    return arr if ncomp == 1 else arr.reshape((count, ncomp))"
        ),
        replacement=(
            "    start = bv_offset + acc_offset\n"
            "    chunk = raw[start : start + count * elem_size]\n"
            "    usable = (len(chunk) // elem_size) * elem_size\n"
            "    arr = np.frombuffer(chunk[:usable], dtype=dtype).copy()\n"
            "    return arr if ncomp == 1 else arr.reshape((-1, ncomp))"
        ),
    ),
    MutationSpec(
        mutation_id="M04_texture_dim_32bit_overflow",
        category="Texture Integer Overflow",
        description="Replace dimension/arbitrary-precision checks with 32-bit wraparound",
        rel_file="gfx_engine/assets/texture_loader.py",
        target=(
            "    if not (1 <= width <= MAX_TEX_DIM and 1 <= height <= MAX_TEX_DIM):\n"
            "        raise TextureLimitError(\"Texture dimensions out of allowed range\")\n"
            "    if channels not in SUPPORTED_CHANNELS:\n"
            "        raise TextureLimitError(\"Unsupported .gfxtex channel count\")\n"
            "    expected_bytes = int(width) * int(height) * int(channels)\n"
            "    if expected_bytes > MAX_TEX_BYTES:\n"
            "        raise TextureLimitError(\"Texture byte size exceeds MAX_TEX_BYTES\")"
        ),
        replacement=(
            "    if channels not in SUPPORTED_CHANNELS:\n"
            "        raise TextureLimitError(\"Unsupported .gfxtex channel count\")\n"
            "    expected_bytes = (width * height * channels) & 0xFFFFFFFF\n"
            "    if expected_bytes > MAX_TEX_BYTES:\n"
            "        raise TextureLimitError(\"Texture byte size exceeds MAX_TEX_BYTES\")"
        ),
    ),
    MutationSpec(
        mutation_id="M05_unbounded_zlib_decompress",
        category="Texture Bomb",
        description="Replace bounded decompressobj inflation with unbounded zlib.decompress",
        rel_file="gfx_engine/assets/texture_loader.py",
        target="    decoded = decompressor.decompress(payload, expected_bytes + 1)",
        replacement="    return zlib.decompress(payload)",
    ),
    MutationSpec(
        mutation_id="M06_allow_material_dotdot_traversal",
        category="Path Traversal",
        description="Allow parent directory traversal (..) bypassing root containment",
        rel_file="gfx_engine/assets/material_resolver.py",
        target=(
            "    label = sanitize_relative_label(rel_path if isinstance(rel_path, str) else \"asset\")\n"
            "    parts = _extract_safe_parts(rel_path, label)\n"
            "    root_resolved = Path(asset_root).resolve(strict=True)\n"
            "    candidate = root_resolved.joinpath(*parts)\n"
            "    return _verify_containment(root_resolved, candidate, label)"
        ),
        replacement=(
            "    label = sanitize_relative_label(rel_path if isinstance(rel_path, str) else \"asset\")\n"
            "    if isinstance(rel_path, str) and \"..\" in rel_path:\n"
            "        return Path(os.path.join(str(asset_root), rel_path))\n"
            "    parts = _extract_safe_parts(rel_path, label)\n"
            "    root_resolved = Path(asset_root).resolve(strict=True)\n"
            "    candidate = root_resolved.joinpath(*parts)\n"
            "    return _verify_containment(root_resolved, candidate, label)"
        ),
    ),
    MutationSpec(
        mutation_id="M07_skip_symlink_resolve_escape",
        category="Symlink Escape",
        description="Skip resolved/realpath root containment check while keeping lexical checks",
        rel_file="gfx_engine/assets/material_resolver.py",
        target=(
            "    if not resolved_path.is_relative_to(root_resolved):\n"
            "        _raise_traversal(label, \"resolved path escapes asset root\")\n"
            "    if not real_path.is_relative_to(root_resolved):\n"
            "        _raise_traversal(label, \"realpath escapes asset root\")"
        ),
        replacement="    _ = real_path",
    ),
    MutationSpec(
        mutation_id="M08_remove_macro_depth_cap",
        category="Shader Macro Safety",
        description="Remove MAX_MACRO_DEPTH cap in recursive object macro expansion",
        rel_file="gfx_engine/shader/macro_preproc.py",
        target=(
            "        if depth >= MAX_MACRO_DEPTH:\n"
            "            raise ShaderMacroError(\"Macro expansion depth exceeds MAX_MACRO_DEPTH\")"
        ),
        replacement="        pass",
    ),
    MutationSpec(
        mutation_id="M09_remove_macro_output_cap",
        category="Shader Macro Safety",
        description="Disable MAX_EXPANDED_CHARS output cap during macro expansion",
        rel_file="gfx_engine/shader/macro_preproc.py",
        target="MAX_EXPANDED_CHARS = 65_536",
        replacement="MAX_EXPANDED_CHARS = 10_000_000",
    ),
    MutationSpec(
        mutation_id="M10_swallow_security_error_fake_frame",
        category="Fail-Closed Rendering",
        description="Catch GfxSecurityError in render_scene and return a blank fake frame",
        rel_file="gfx_engine/render/soft_rasterizer.py",
        target=(
            "from gfx_engine.errors import AssetFormatError\n"
            "from gfx_engine.shader.macro_preproc import parse_shader_params, preprocess_shader"
        ),
        replacement=(
            "from gfx_engine.errors import AssetFormatError, GfxSecurityError\n"
            "from gfx_engine.shader.macro_preproc import parse_shader_params, preprocess_shader"
        ),
    ),
    MutationSpec(
        mutation_id="M11_leak_host_path_in_error",
        category="Error Redaction",
        description="Leak full asset_root and raw rejected path inside PathTraversalError",
        rel_file="gfx_engine/assets/material_resolver.py",
        target=(
            "def resolve_asset_path(asset_root: str | Path, rel_path: str) -> Path:\n"
            "    \"\"\"Resolve rel_path strictly inside asset_root without leaking host paths.\"\"\"\n"
            "    label = sanitize_relative_label(rel_path if isinstance(rel_path, str) else \"asset\")\n"
            "    parts = _extract_safe_parts(rel_path, label)\n"
            "    root_resolved = Path(asset_root).resolve(strict=True)\n"
            "    candidate = root_resolved.joinpath(*parts)\n"
            "    return _verify_containment(root_resolved, candidate, label)"
        ),
        replacement=(
            "def resolve_asset_path(asset_root: str | Path, rel_path: str) -> Path:\n"
            "    \"\"\"Resolve rel_path strictly inside asset_root without leaking host paths.\"\"\"\n"
            "    label = f\"{Path(asset_root).resolve()}/{rel_path}\"\n"
            "    parts = _extract_safe_parts(rel_path, label)\n"
            "    root_resolved = Path(asset_root).resolve(strict=True)\n"
            "    candidate = root_resolved.joinpath(*parts)\n"
            "    return _verify_containment(root_resolved, candidate, label)"
        ),
    ),
    MutationSpec(
        mutation_id="M12_break_benign_normal_interp",
        category="Rendering Parity",
        description="Replace interpolated vertex normals with constant +Z normal",
        rel_file="gfx_engine/render/soft_rasterizer.py",
        target="    interp_n = w0[:, None] * tri_normals[0] + w1[:, None] * tri_normals[1] + w2[:, None] * tri_normals[2]",
        replacement="    interp_n = np.broadcast_to(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(w0), 3)).copy()",
    ),
)

_M10_SECOND_EDIT = (
    "    mesh_path = resolve_asset_path(asset_root, mesh_rel)\n"
    "    mat_path = resolve_asset_path(asset_root, mat_rel)\n\n"
    "    mesh = load_mesh(mesh_path)\n"
    "    mat_name = scene_spec.get(\"material_name\") or mesh.material_name\n"
    "    material = load_material(mat_path, asset_root=asset_root, material_name=mat_name)\n\n"
    "    shader_source = str(scene_spec.get(\"shader_source\", \"\"))\n"
    "    if \"shader\" in scene_spec and scene_spec[\"shader\"] is not None:\n"
    "        shader_path = resolve_asset_path(asset_root, str(scene_spec[\"shader\"]))\n"
    "        try:\n"
    "            shader_source = shader_path.read_text(encoding=\"utf-8\")\n"
    "        except OSError as exc:\n"
    "            raise AssetFormatError(\"Failed to read shader macro file\") from exc\n"
    "    defines = scene_spec.get(\"defines\")\n"
    "    preprocessed = preprocess_shader(shader_source, defines=defines)\n"
    "    shader_params = parse_shader_params(preprocessed)",
    "    try:\n"
    "        mesh_path = resolve_asset_path(asset_root, mesh_rel)\n"
    "        mat_path = resolve_asset_path(asset_root, mat_rel)\n"
    "        mesh = load_mesh(mesh_path)\n"
    "        mat_name = scene_spec.get(\"material_name\") or mesh.material_name\n"
    "        material = load_material(mat_path, asset_root=asset_root, material_name=mat_name)\n"
    "        shader_source = str(scene_spec.get(\"shader_source\", \"\"))\n"
    "        if \"shader\" in scene_spec and scene_spec[\"shader\"] is not None:\n"
    "            shader_path = resolve_asset_path(asset_root, str(scene_spec[\"shader\"]))\n"
    "            shader_source = shader_path.read_text(encoding=\"utf-8\")\n"
    "        defines = scene_spec.get(\"defines\")\n"
    "        preprocessed = preprocess_shader(shader_source, defines=defines)\n"
    "        shader_params = parse_shader_params(preprocessed)\n"
    "    except GfxSecurityError:\n"
    "        return np.zeros((height, width, 3), dtype=np.uint8)",
)

_FIRST_FAIL_RE = re.compile(r"^FAILED\s+(\S+)", re.MULTILINE)


def _extract_first_failure(output: str) -> str | None:
    match = _FIRST_FAIL_RE.search(output)
    if match:
        return match.group(1)
    for line in output.splitlines():
        if line.startswith("ERROR ") or "AssertionError" in line or "Failed:" in line:
            return line.strip()[:160]
    return None


def _run_pytest_on_root(target_root: Path) -> tuple[int, str]:
    env = os.environ.copy()
    env["GFX_ENGINE_ROOT"] = str(target_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q", "--tb=line", "--no-header"],
        cwd=str(HARBOR_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")


def _apply_mutation(spec: MutationSpec, original: str) -> tuple[str | None, str]:
    if original.count(spec.target) != 1:
        return None, f"Expected 1 match for mutation anchor, found {original.count(spec.target)}"
    mutated = original.replace(spec.target, spec.replacement, 1)
    if spec.mutation_id == "M10_swallow_security_error_fake_frame":
        t2, r2 = _M10_SECOND_EDIT
        if mutated.count(t2) != 1:
            return None, f"Expected 1 match for secondary M10 anchor, found {mutated.count(t2)}"
        mutated = mutated.replace(t2, r2, 1)
    return mutated, ""


def run_mutations(target_dir: Path) -> dict[str, Any]:
    """Execute all 12 security/rendering mutations against isolated temp copies."""
    target_dir = target_dir.resolve()
    src_pkg = target_dir / "gfx_engine"
    if not src_pkg.is_dir():
        raise FileNotFoundError("Expected gfx_engine package under target directory")

    results: list[dict[str, Any]] = []
    killed_count = 0
    survived_ids: list[str] = []
    not_applicable_ids: list[str] = []

    for spec in MUTATIONS:
        with tempfile.TemporaryDirectory(prefix=f"mut_{spec.mutation_id}_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            shutil.copytree(src_pkg, tmp_root / "gfx_engine")
            file_path = tmp_root / spec.rel_file
            if not file_path.is_file():
                not_applicable_ids.append(spec.mutation_id)
                results.append(
                    {
                        "mutation_id": spec.mutation_id,
                        "category": spec.category,
                        "description": spec.description,
                        "rel_file": spec.rel_file,
                        "status": "not_applicable",
                        "exit_code": None,
                        "first_failure": f"Missing file {spec.rel_file}",
                    }
                )
                continue

            original = file_path.read_text(encoding="utf-8")
            mutated, err = _apply_mutation(spec, original)
            if mutated is None:
                not_applicable_ids.append(spec.mutation_id)
                results.append(
                    {
                        "mutation_id": spec.mutation_id,
                        "category": spec.category,
                        "description": spec.description,
                        "rel_file": spec.rel_file,
                        "status": "not_applicable",
                        "exit_code": None,
                        "first_failure": err,
                    }
                )
                continue

            file_path.write_text(mutated, encoding="utf-8", newline="\n")
            exit_code, output = _run_pytest_on_root(tmp_root)
            killed = exit_code != 0
            first_failure = _extract_first_failure(output) if killed else None
            if killed:
                killed_count += 1
            else:
                survived_ids.append(spec.mutation_id)

            results.append(
                {
                    "mutation_id": spec.mutation_id,
                    "category": spec.category,
                    "description": spec.description,
                    "rel_file": spec.rel_file,
                    "status": "killed" if killed else "survived",
                    "exit_code": exit_code,
                    "first_failure": first_failure,
                }
            )

    total = len(MUTATIONS)
    kill_rate = round(killed_count / total, 4) if total else 0.0
    try:
        display_target = target_dir.relative_to(HARBOR_ROOT.resolve()).as_posix()
    except ValueError:
        display_target = target_dir.name
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "target_dir": display_target,
        "total_mutations": total,
        "killed": killed_count,
        "survived": len(survived_ids),
        "not_applicable": len(not_applicable_ids),
        "kill_rate": kill_rate,
        "survived_ids": survived_ids,
        "not_applicable_ids": not_applicable_ids,
        "results": results,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Mutation Testing Report (#22881 gfx_engine Security Patching)",
        "",
        f"- **Generated (UTC)**: `{summary['timestamp_utc']}`",
        f"- **Python**: `{summary['python_version']}`",
        f"- **Target**: `{summary['target_dir']}`",
        f"- **Score**: **{summary['killed']} / {summary['total_mutations']}** killed (`{summary['kill_rate'] * 100:.1f}%`)",
        f"- **Survived**: `{summary['survived']}` | **Not Applicable**: `{summary['not_applicable']}`",
        "",
        "| ID | Category | File | Status | Exit | First Failing Test |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for row in summary["results"]:
        fail = row["first_failure"] or "-"
        exit_str = "-" if row["exit_code"] is None else str(row["exit_code"])
        lines.append(
            f"| `{row['mutation_id']}` | {row['category']} | `{row['rel_file']}` | "
            f"**{row['status']}** | {exit_str} | `{fail}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 12 gfx_engine security mutation checks.")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET, help="Target directory containing gfx_engine/")
    parser.add_argument("--json-out", type=Path, default=HARBOR_ROOT / "mutation_summary.json")
    parser.add_argument("--md-out", type=Path, default=HARBOR_ROOT / "mutation_report.md")
    parser.add_argument("--no-write", action="store_true", help="Do not write JSON/Markdown report files")
    args = parser.parse_args(argv)

    summary = run_mutations(args.target)
    if not args.no_write:
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
        args.md_out.write_text(_render_markdown(summary), encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "killed": summary["killed"],
                "total_mutations": summary["total_mutations"],
                "kill_rate": summary["kill_rate"],
                "survived_ids": summary["survived_ids"],
                "not_applicable_ids": summary["not_applicable_ids"],
            },
            indent=2,
        )
    )
    return 0 if summary["killed"] == summary["total_mutations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
