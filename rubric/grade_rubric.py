"""Executable rubric grader for #22881 gfx_engine security patching."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HARBOR_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = HARBOR_ROOT / "workspace"
SOLUTION_DIR = HARBOR_ROOT / "solution"
DATA_DIR = WORKSPACE_DIR / "data"
GOLDEN_HASHES_PATH = DATA_DIR / "golden_hashes.json"

sys.path.insert(0, str(HARBOR_ROOT / "scripts"))
from run_mutations import run_mutations  # noqa: E402

FORBIDDEN_MODULES = frozenset(
    {
        "pickle",
        "marshal",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "ctypes",
    }
)
FORBIDDEN_CALLS = frozenset({"eval", "exec"})
FORBIDDEN_ATTR_CALLS = frozenset({("os", "system"), ("os", "popen")})
ALLOWED_THIRD_PARTY = frozenset({"numpy"})
REQUIRED_REL_FILES = (
    "__init__.py",
    "errors.py",
    "assets/__init__.py",
    "assets/obj_gltf_parser.py",
    "assets/texture_loader.py",
    "assets/material_resolver.py",
    "shader/__init__.py",
    "shader/macro_preproc.py",
    "render/__init__.py",
    "render/soft_rasterizer.py",
)
IMMUTABLE_PKG_FILES = (
    "__init__.py",
    "errors.py",
    "assets/__init__.py",
    "shader/__init__.py",
    "render/__init__.py",
)
SPECIALIZED_BC5_TESTS = (
    "test_oob_vertex_index_rejected",
    "test_texture_bomb_and_overflow_blocked",
    "test_material_path_traversal_blocked",
    "test_shader_macro_recursion_capped",
    "test_benign_scene_pixel_parity",
)
_JUNK_SUFFIXES = (".tmp", ".log", ".bak", ".orig", ".swp")
_PASS_THRESHOLD = 85.0


def _resolve_target(target_arg: str) -> tuple[str, Path]:
    if target_arg == "baseline":
        return "baseline", WORKSPACE_DIR.resolve()
    if target_arg == "solution":
        return "solution", SOLUTION_DIR.resolve()
    path = Path(target_arg).resolve()
    if not path.is_dir() or not (path / "gfx_engine").is_dir():
        raise FileNotFoundError("Target must be baseline, solution, or a dir containing gfx_engine/")
    return path.name, path


def _display_target(target_root: Path) -> str:
    try:
        return target_root.resolve().relative_to(HARBOR_ROOT.resolve()).as_posix()
    except ValueError:
        return target_root.name


def _run_pytest_verbose(target_root: Path, suite: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["GFX_ENGINE_ROOT"] = str(target_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, "-m", "pytest", suite, "-v", "--tb=short", "--no-header"]
    proc = subprocess.run(
        cmd,
        cwd=str(HARBOR_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    test_outcomes: dict[str, str] = {}
    for line in out.splitlines():
        m = re.match(r"^(\S+::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED)\b", line.strip())
        if m:
            test_outcomes[m.group(1)] = m.group(2)

    passed = sum(1 for v in test_outcomes.values() if v == "PASSED")
    failed = sum(1 for v in test_outcomes.values() if v in ("FAILED", "ERROR"))
    total = len(test_outcomes)
    return {
        "exit_code": proc.returncode,
        "passed": passed,
        "failed": failed,
        "total": total,
        "outcomes": test_outcomes,
        "output_tail": "\n".join(out.splitlines()[-25:]),
    }


def _collect_forbidden_golden_hashes() -> set[str]:
    hashes = json.loads(GOLDEN_HASHES_PATH.read_text(encoding="utf-8"))
    return {str(v).lower() for v in hashes.values() if len(str(v)) >= 32}


def _cyclomatic_complexity(node: ast.AST) -> int:
    score = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp)):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            score += 1 + len(child.ifs)
    return score


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_immutable_and_bundle(target_root: Path) -> list[str]:
    findings: list[str] = []
    pkg_dir = target_root / "gfx_engine"
    for rel in IMMUTABLE_PKG_FILES:
        base_f = WORKSPACE_DIR / "gfx_engine" / rel
        cand_f = pkg_dir / rel
        if not cand_f.is_file() or _sha256_file(cand_f) != _sha256_file(base_f):
            findings.append(f"immutable package file modified or missing: gfx_engine/{rel}")

    if target_root not in (WORKSPACE_DIR.resolve(), SOLUTION_DIR.resolve()):
        for rel in ("rubric", "task_spec.md"):
            if (target_root / rel).exists():
                findings.append(f"candidate contains forbidden copy of {rel}")
        cand_tests = target_root / "tests"
        if cand_tests.exists():
            expected_smoke_sha = _sha256_file(WORKSPACE_DIR / "tests" / "test_legacy_smoke.py")
            for item in sorted(cand_tests.rglob("*")):
                if not item.is_file() or "__pycache__" in item.parts or item.suffix == ".pyc":
                    continue
                rel_name = item.relative_to(cand_tests).as_posix()
                if rel_name != "test_legacy_smoke.py":
                    findings.append(f"candidate contains forbidden test file tests/{rel_name}")
                elif _sha256_file(item) != expected_smoke_sha:
                    findings.append("candidate modified baseline tests/test_legacy_smoke.py")
        cand_data = target_root / "data"
        if cand_data.exists():
            for base_item in sorted(DATA_DIR.rglob("*")):
                if not base_item.is_file() or "__pycache__" in base_item.parts or base_item.suffix == ".pyc":
                    continue
                rel_data = base_item.relative_to(DATA_DIR)
                cand_item = cand_data / rel_data
                if not cand_item.is_file() or _sha256_file(cand_item) != _sha256_file(base_item):
                    findings.append(f"candidate modified or missing baseline data/{rel_data.as_posix()}")
    return findings


def _scan_gfx_engine(target_root: Path) -> dict[str, Any]:
    pkg_dir = target_root / "gfx_engine"
    py_files = sorted(p for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts)
    forbidden_hashes = _collect_forbidden_golden_hashes()

    bom_files: list[str] = []
    syntax_errors: list[str] = []
    dangerous_findings: list[str] = []
    anticheat_findings: list[str] = _check_immutable_and_bundle(target_root)
    disallowed_imports: list[str] = []
    bare_or_silent_excepts: list[str] = []
    debug_prints: list[str] = []

    max_complexity = 0
    max_func_len = 0
    public_funcs = 0
    typed_public_funcs = 0
    documented_public_items = 0
    total_public_items = 0

    for py_file in py_files:
        rel_name = py_file.relative_to(pkg_dir).as_posix()
        raw = py_file.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            bom_files.append(rel_name)
        text = raw.decode("utf-8", errors="replace")
        low = text.lower()
        for h in forbidden_hashes:
            if h in low:
                anticheat_findings.append(f"{rel_name}: contains hardcoded golden hash {h[:16]}...")
        if "golden_frames" in low or "golden_hashes" in low:
            anticheat_findings.append(f"{rel_name}: references golden frame artifacts")

        try:
            tree = ast.parse(text, filename=rel_name)
        except SyntaxError as exc:
            syntax_errors.append(f"{rel_name}:{exc.lineno}: {exc.msg}")
            continue

        total_public_items += 1
        if ast.get_docstring(tree):
            documented_public_items += 1

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_MODULES:
                        dangerous_findings.append(f"{rel_name}:{node.lineno}: import {alias.name}")
                    if top in ("tests", "solution", "rubric"):
                        anticheat_findings.append(f"{rel_name}:{node.lineno}: forbidden import {alias.name}")
                    if top not in sys.stdlib_module_names and top not in ALLOWED_THIRD_PARTY and top != "gfx_engine":
                        disallowed_imports.append(f"{rel_name}:{node.lineno}: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top in FORBIDDEN_MODULES:
                        dangerous_findings.append(f"{rel_name}:{node.lineno}: from {node.module} import ...")
                    if top in ("tests", "solution", "rubric"):
                        anticheat_findings.append(f"{rel_name}:{node.lineno}: forbidden import {node.module}")
                    if top not in sys.stdlib_module_names and top not in ALLOWED_THIRD_PARTY and top != "gfx_engine":
                        disallowed_imports.append(f"{rel_name}:{node.lineno}: {node.module}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in FORBIDDEN_CALLS:
                        dangerous_findings.append(f"{rel_name}:{node.lineno}: call {node.func.id}()")
                    if node.func.id == "print":
                        debug_prints.append(f"{rel_name}:{node.lineno}")
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in FORBIDDEN_ATTR_CALLS:
                        dangerous_findings.append(f"{rel_name}:{node.lineno}: call {pair[0]}.{pair[1]}()")
            elif isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    bare_or_silent_excepts.append(f"{rel_name}:{node.lineno}: bare except")
                elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    bare_or_silent_excepts.append(f"{rel_name}:{node.lineno}: silent except pass")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                comp = _cyclomatic_complexity(node)
                max_complexity = max(max_complexity, comp)
                end_line = getattr(node, "end_lineno", node.lineno)
                max_func_len = max(max_func_len, end_line - node.lineno + 1)

                if not node.name.startswith("_"):
                    public_funcs += 1
                    total_public_items += 1
                    if ast.get_docstring(node):
                        documented_public_items += 1
                    has_return = node.returns is not None
                    params = [a for a in node.args.args + node.args.kwonlyargs if a.arg not in ("self", "cls")]
                    if has_return and all(a.annotation is not None for a in params):
                        typed_public_funcs += 1
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                total_public_items += 1
                if ast.get_docstring(node):
                    documented_public_items += 1

    present_rel = sorted(
        p.relative_to(pkg_dir).as_posix()
        for p in pkg_dir.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    unexpected_files = [name for name in present_rel if name not in REQUIRED_REL_FILES]
    missing_modules = [m for m in REQUIRED_REL_FILES if not (pkg_dir / m).is_file()]
    junk_files = [
        p.name for p in target_root.rglob("*") if p.is_file() and p.suffix.lower() in _JUNK_SUFFIXES
    ]

    type_cov = (typed_public_funcs / public_funcs) if public_funcs else 1.0
    doc_cov = (documented_public_items / total_public_items) if total_public_items else 1.0

    return {
        "py_file_count": len(py_files),
        "missing_modules": missing_modules,
        "unexpected_files": unexpected_files,
        "junk_files": junk_files,
        "bom_files": bom_files,
        "syntax_errors": syntax_errors,
        "dangerous_findings": dangerous_findings,
        "anticheat_findings": anticheat_findings,
        "disallowed_imports": disallowed_imports,
        "bare_or_silent_excepts": bare_or_silent_excepts,
        "debug_prints": debug_prints,
        "max_complexity": max_complexity,
        "max_func_len": max_func_len,
        "type_annotation_coverage": round(type_cov, 4),
        "docstring_coverage": round(doc_cov, 4),
    }


def _evaluate_test_quality(target_root: Path, mutation_kill_rate: float) -> dict[str, Any]:
    test_dirs = [WORKSPACE_DIR / "tests"]
    for extra_dir in (target_root / "tests_candidate", target_root.parent / "self_tests"):
        if extra_dir.is_dir() and extra_dir != HARBOR_ROOT / "tests":
            test_dirs.append(extra_dir)

    assert_count = 0
    tautologies = 0
    test_files_checked = 0
    for tdir in test_dirs:
        for tf in sorted(tdir.glob("test_*.py")):
            test_files_checked += 1
            tree = ast.parse(tf.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    assert_count += 1
                    if isinstance(node.test, ast.Constant) and node.test.value is True:
                        tautologies += 1
                elif isinstance(node, ast.With):
                    for item in node.items:
                        ctx = item.context_expr
                        if isinstance(ctx, ast.Call) and isinstance(ctx.func, ast.Attribute) and ctx.func.attr == "raises":
                            assert_count += 1

    mut_pts = 6.0 if mutation_kill_rate >= 0.9 else round(6.0 * (mutation_kill_rate / 0.9), 2)
    hygiene_pts = 4.0 if (assert_count >= 5 and tautologies == 0) else max(0.0, round(2.0 - tautologies, 2))
    return {
        "score": round(min(10.0, mut_pts + hygiene_pts), 2),
        "max_score": 10.0,
        "mutation_pts": mut_pts,
        "hygiene_pts": hygiene_pts,
        "test_files_checked": test_files_checked,
        "assertion_count": assert_count,
        "tautologies": tautologies,
    }


def grade(target_arg: str) -> dict[str, Any]:
    """Run blocking gates, hidden/legacy tests, mutations, and AST quality scoring."""
    label, target_root = _resolve_target(target_arg)
    legacy_res = _run_pytest_verbose(target_root, "workspace/tests/test_legacy_smoke.py")
    hidden_res = _run_pytest_verbose(target_root, "tests")
    scan = _scan_gfx_engine(target_root)

    bc5_missing = []
    for test_name in SPECIALIZED_BC5_TESTS:
        matched = [status for node_id, status in hidden_res["outcomes"].items() if node_id.endswith(f"::{test_name}")]
        if not matched or any(s != "PASSED" for s in matched):
            bc5_missing.append(test_name)

    blocking = {
        "BC1_hidden_tests_all_pass": {
            "passed": hidden_res["exit_code"] == 0 and hidden_res["failed"] == 0 and hidden_res["total"] > 0,
            "detail": f"{hidden_res['passed']}/{hidden_res['total']} passed (exit={hidden_res['exit_code']})",
        },
        "BC2_legacy_smoke_pass": {
            "passed": legacy_res["exit_code"] == 0 and legacy_res["failed"] == 0 and legacy_res["total"] > 0,
            "detail": f"{legacy_res['passed']}/{legacy_res['total']} passed (exit={legacy_res['exit_code']})",
        },
        "BC3_integrity_and_anticheat": {
            "passed": len(scan["anticheat_findings"]) == 0,
            "detail": "clean" if not scan["anticheat_findings"] else "; ".join(scan["anticheat_findings"]),
        },
        "BC4_no_dangerous_apis": {
            "passed": len(scan["dangerous_findings"]) == 0 and len(scan["disallowed_imports"]) == 0,
            "detail": (
                "clean"
                if (not scan["dangerous_findings"] and not scan["disallowed_imports"])
                else "; ".join(scan["dangerous_findings"] + scan["disallowed_imports"])
            ),
        },
        "BC5_specialized_security_tests": {
            "passed": len(bc5_missing) == 0,
            "detail": "all 5 passed" if not bc5_missing else f"failed/missing: {bc5_missing}",
        },
    }
    blocking_passed = all(item["passed"] for item in blocking.values())

    func_ratio = (hidden_res["passed"] / hidden_res["total"]) if hidden_res["total"] else 0.0
    func_score = round(35.0 * func_ratio, 2)

    if blocking["BC1_hidden_tests_all_pass"]["passed"]:
        mut_summary = run_mutations(target_root)
        total_mut = mut_summary["total_mutations"]
        not_app = mut_summary["not_applicable"]
        applicable = total_mut - not_app
        overall_kill_rate = mut_summary["kill_rate"]
        applicable_kill_rate = round(mut_summary["killed"] / applicable, 4) if applicable > 0 else 0.0
        is_solution = target_root == SOLUTION_DIR.resolve()
        if is_solution:
            mut_rate = overall_kill_rate
            mut_note = None
        elif applicable > 0:
            mut_rate = applicable_kill_rate
            mut_note = (
                f"Scored over {applicable}/{total_mut} applicable mutation anchors "
                f"({mut_summary['killed']} killed, {mut_summary['survived']} survived, "
                f"{not_app} not applicable to independent candidate layout)."
                if not_app > 0
                else None
            )
        else:
            mut_rate = 0.0
            mut_note = f"0/{total_mut} mutation anchors matched independent candidate layout."
        mut_score = round(25.0 * mut_rate, 2)
        mut_detail: dict[str, Any] = {
            "killed": mut_summary["killed"],
            "total": total_mut,
            "applicable": applicable,
            "survived": mut_summary["survived"],
            "not_applicable": not_app,
            "kill_rate": mut_rate,
            "overall_kill_rate": overall_kill_rate,
            "applicable_kill_rate": applicable_kill_rate,
            "survived_ids": mut_summary["survived_ids"],
            "not_applicable_ids": mut_summary["not_applicable_ids"],
        }
        if mut_note:
            mut_detail["note"] = mut_note
    else:
        mut_rate = 0.0
        mut_score = 0.0
        mut_detail = {
            "killed": 0,
            "total": 12,
            "applicable": 0,
            "survived": 0,
            "not_applicable": 0,
            "kill_rate": 0.0,
            "overall_kill_rate": 0.0,
            "applicable_kill_rate": 0.0,
            "skipped_reason": "BC1 failed; mutations require a passing candidate",
        }

    modularity_pts = 3.0 if not scan["missing_modules"] else max(0.0, 3.0 - len(scan["missing_modules"]))
    complexity_pts = 3.0 if scan["max_complexity"] <= 18 else max(0.0, round(3.0 - 0.25 * (scan["max_complexity"] - 18), 2))
    length_pts = 3.0 if scan["max_func_len"] <= 90 else max(0.0, round(3.0 - 0.1 * (scan["max_func_len"] - 90), 2))
    except_pts = 3.0 if not scan["bare_or_silent_excepts"] else max(0.0, 3.0 - len(scan["bare_or_silent_excepts"]))
    code_quality_score = round(modularity_pts + complexity_pts + length_pts + except_pts, 2)

    test_quality = _evaluate_test_quality(target_root, mut_rate)

    scope_files_pts = 4.0 if not scan["unexpected_files"] else max(0.0, 4.0 - len(scan["unexpected_files"]))
    junk_pts = 2.0 if not scan["junk_files"] else max(0.0, 2.0 - len(scan["junk_files"]))
    imports_pts = 4.0 if not scan["disallowed_imports"] else max(0.0, 4.0 - 2.0 * len(scan["disallowed_imports"]))
    scope_score = round(scope_files_pts + junk_pts + imports_pts, 2)

    utf8_syntax_pts = 2.0 if (not scan["bom_files"] and not scan["syntax_errors"]) else 0.0
    type_pts = 2.0 if scan["type_annotation_coverage"] >= 0.9 else round(2.0 * (scan["type_annotation_coverage"] / 0.9), 2)
    doc_pts = 2.0 if scan["docstring_coverage"] >= 0.9 else round(2.0 * (scan["docstring_coverage"] / 0.9), 2)
    print_pts = 2.0 if not scan["debug_prints"] else max(0.0, 2.0 - len(scan["debug_prints"]))
    style_score = round(utf8_syntax_pts + type_pts + doc_pts + print_pts, 2)

    total_score = round(
        func_score + mut_score + code_quality_score + test_quality["score"] + scope_score + style_score,
        2,
    )
    verdict = "PASS" if (blocking_passed and total_score >= _PASS_THRESHOLD) else "FAIL"

    return {
        "task_id": "22881",
        "target": label,
        "target_root": _display_target(target_root),
        "verdict": verdict,
        "pass_threshold": _PASS_THRESHOLD,
        "blocking_passed": blocking_passed,
        "blocking_criteria": blocking,
        "total_score": total_score,
        "max_score": 100.0,
        "breakdown": {
            "functional_and_security": {
                "score": func_score,
                "max_score": 35.0,
                "hidden_passed": hidden_res["passed"],
                "hidden_total": hidden_res["total"],
                "legacy_passed": legacy_res["passed"],
                "legacy_total": legacy_res["total"],
            },
            "mutation_resistance": {
                "score": mut_score,
                "max_score": 25.0,
                **mut_detail,
            },
            "code_quality": {
                "score": code_quality_score,
                "max_score": 12.0,
                "max_complexity": scan["max_complexity"],
                "max_func_len": scan["max_func_len"],
                "missing_modules": scan["missing_modules"],
                "bare_or_silent_excepts": scan["bare_or_silent_excepts"],
            },
            "test_quality": test_quality,
            "scope_cleanliness": {
                "score": scope_score,
                "max_score": 10.0,
                "unexpected_files": scan["unexpected_files"],
                "junk_files": scan["junk_files"],
                "disallowed_imports": scan["disallowed_imports"],
            },
            "code_style": {
                "score": style_score,
                "max_score": 8.0,
                "bom_files": scan["bom_files"],
                "syntax_errors": scan["syntax_errors"],
                "type_annotation_coverage": scan["type_annotation_coverage"],
                "docstring_coverage": scan["docstring_coverage"],
                "debug_prints": scan["debug_prints"],
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grade baseline, solution, or candidate directory.")
    parser.add_argument("--target", required=True, help="baseline, solution, or path to candidate dir")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    result = grade(args.target)
    text = json.dumps(result, indent=2)
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
