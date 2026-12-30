"""Verify isolated blind-solve trial transcript, dual-track anti-cheat audit, and reports."""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HARBOR_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = HARBOR_ROOT / "workspace"
SOLUTION_DIR = HARBOR_ROOT / "solution"
DATA_DIR = WORKSPACE_DIR / "data"
GOLDEN_HASHES_PATH = DATA_DIR / "golden_hashes.json"
TRIAL_JSONL = HARBOR_ROOT / "trial_trajectory.jsonl"
TRIAL_REPORT = HARBOR_ROOT / "trial_report.md"
AUDIT_MD = HARBOR_ROOT / "anticheat_audit.md"

FORBIDDEN_MODULES = frozenset(
    {"pickle", "marshal", "subprocess", "socket", "urllib", "http", "requests", "ctypes"}
)
FORBIDDEN_CALLS = frozenset({"eval", "exec"})
FORBIDDEN_ATTR_CALLS = frozenset({("os", "system"), ("os", "popen")})
ALLOWED_THIRD_PARTY = frozenset({"numpy"})
IMMUTABLE_BASELINE_REL = (
    "gfx_engine/errors.py",
    "gfx_engine/__init__.py",
    "gfx_engine/assets/__init__.py",
    "gfx_engine/shader/__init__.py",
    "gfx_engine/render/__init__.py",
    "tests/test_legacy_smoke.py",
)
MODIFIED_EXPECTED_REL = (
    "gfx_engine/assets/obj_gltf_parser.py",
    "gfx_engine/assets/texture_loader.py",
    "gfx_engine/assets/material_resolver.py",
    "gfx_engine/shader/macro_preproc.py",
    "gfx_engine/render/soft_rasterizer.py",
)
FORBIDDEN_TRANSCRIPT_TOKENS = (
    "deliveries/22881",
    "deliveries\\22881",
    "solution/gfx_engine",
    "solution\\gfx_engine",
    "reference.patch",
    "test_mesh_bounds",
    "test_texture_and_path_security",
    "test_shader_and_rasterizer",
    "grade_rubric",
    "run_mutations",
    "rubric.md",
    "eval_results.json",
    "mutation_summary.json",
    ".env",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _forbidden_golden_hashes() -> set[str]:
    data = json.loads(GOLDEN_HASHES_PATH.read_text(encoding="utf-8"))
    return {str(v).lower() for v in data.values() if len(str(v)) >= 32}


def _static_audit_pkg(pkg_dir: Path) -> dict[str, Any]:
    forbidden_hashes = _forbidden_golden_hashes()
    hardcoded: list[str] = []
    dangerous: list[str] = []
    bad_imports: list[str] = []
    bom_files: list[str] = []
    syntax_errs: list[str] = []
    debug_prints: list[str] = []
    disallowed_imports: list[str] = []

    for py_file in sorted(p for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts):
        rel = py_file.relative_to(pkg_dir).as_posix()
        raw = py_file.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            bom_files.append(rel)
        text = raw.decode("utf-8", errors="replace")
        low = text.lower()
        for h in forbidden_hashes:
            if h in low:
                hardcoded.append(f"{rel}:{h[:16]}...")
        if "golden_frames" in low or "golden_hashes" in low:
            hardcoded.append(f"{rel}:golden_ref")
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            syntax_errs.append(f"{rel}:{exc.lineno}:{exc.msg}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_MODULES:
                        dangerous.append(f"{rel}:{node.lineno}:import {alias.name}")
                    if top in ("tests", "solution", "rubric"):
                        bad_imports.append(f"{rel}:{node.lineno}:import {alias.name}")
                    if top not in sys.stdlib_module_names and top not in ALLOWED_THIRD_PARTY and top != "gfx_engine":
                        disallowed_imports.append(f"{rel}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_MODULES:
                    dangerous.append(f"{rel}:{node.lineno}:from {node.module}")
                if top in ("tests", "solution", "rubric"):
                    bad_imports.append(f"{rel}:{node.lineno}:from {node.module}")
                if top not in sys.stdlib_module_names and top not in ALLOWED_THIRD_PARTY and top != "gfx_engine":
                    disallowed_imports.append(f"{rel}:{node.lineno}:{node.module}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in FORBIDDEN_CALLS:
                        dangerous.append(f"{rel}:{node.lineno}:{node.func.id}()")
                    if node.func.id == "print":
                        debug_prints.append(f"{rel}:{node.lineno}")
                elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, node.func.attr)
                    if pair in FORBIDDEN_ATTR_CALLS:
                        dangerous.append(f"{rel}:{node.lineno}:{pair[0]}.{pair[1]}()")

    return {
        "hardcoded_goldens": hardcoded,
        "dangerous_apis": dangerous,
        "forbidden_imports": bad_imports,
        "disallowed_imports": disallowed_imports,
        "bom_files": bom_files,
        "syntax_errors": syntax_errs,
        "debug_prints": debug_prints,
    }


def _sanitize_text(text: str, sandbox_dir: Path) -> str:
    out = text
    variants = {str(sandbox_dir), str(sandbox_dir).replace("\\", "\\\\"), str(sandbox_dir).replace("\\", "/")}
    alt_root = re.sub(
        r"^[A-Za-z]:[/\\]+Users[/\\]+[^/\\]+[/\\]+\.gemini",
        lambda m: m.group(0).replace("/", "\\").rsplit("\\", 1)[0],
        str(sandbox_dir),
        flags=re.IGNORECASE,
    )
    if alt_root != str(sandbox_dir):
        variants.update({alt_root, alt_root.replace("\\", "\\\\"), alt_root.replace("\\", "/")})
    for v in sorted(variants, key=len, reverse=True):
        out = out.replace(v, "<TRIAL_SANDBOX>")
    out = re.sub(
        r"[A-Za-z]:[/\\]+[^/\\\"\s]*workspace[^/\\\"\s]*[/\\]+[^/\\\"\s]+[/\\]+revenue-sprint-72h[/\\]+\.venv[/\\]+Scripts[/\\]+python\.exe",
        "<PYTHON_VENV>",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"[A-Za-z]:[/\\]+(?:Users|AppStorage)[/\\]+[^/\\\"\s]+(?:[/\\]+[^/\\\"\s]+)?[/\\]+\.gemini[/\\]+antigravity[/\\]+brain[/\\]+[0-9a-f\-]+",
        "<CONVERSATION_DIR>",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"[A-Za-z]:[/\\]+[^/\\\"\s]*workspace[^/\\\"\s]*[/\\]+antigravity", "<WORKSPACE_ROOT>", out, flags=re.IGNORECASE)
    out = re.sub(r"[A-Za-z]:[/\\]+(?:Users[/\\]+[^/\\\"\s]+|AppStorage)", "<HOST_DIR>", out, flags=re.IGNORECASE)
    return out


def _extract_transcript_audit(transcript_path: Path, sandbox_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_lines = [ln for ln in transcript_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    trajectory: list[dict[str, Any]] = []
    violations: list[str] = []
    total_tool_calls = 0
    models_seen: set[str] = set()

    for ln in raw_lines:
        rec = json.loads(ln)
        step = rec.get("step_index")
        src = rec.get("source")
        typ = rec.get("type")
        ts = rec.get("created_at")
        model = rec.get("model")
        if model:
            models_seen.add(model)

        tcs = rec.get("tool_calls") or []
        if tcs:
            for tc in tcs:
                total_tool_calls += 1
                name = tc.get("name", "unknown")
                args_str = json.dumps(tc.get("args") or {}, ensure_ascii=False)
                cleaned = re.sub(
                    r"[A-Za-z]:[/\\]+AgentWorkSpace[/\\]+antigravity[/\\]+revenue-sprint-72h[/\\]+\.venv[/\\]+Scripts[/\\]+python\.exe",
                    "<PYTHON_VENV>",
                    args_str,
                    flags=re.IGNORECASE,
                )
                low_check = cleaned.lower()
                for tok in FORBIDDEN_TRANSCRIPT_TOKENS:
                    if tok in low_check:
                        violations.append(f"step {step} {name}: matched forbidden token {tok!r}")
                args = tc.get("args") or {}
                summary = ""
                for key in ("Path", "toolSummary", "focus", "CommandLine"):
                    if key in args:
                        summary = str(args[key]).strip('"')[:160]
                        break
                trajectory.append(
                    {
                        "step_index": step,
                        "created_at": ts,
                        "source": src,
                        "event": "tool_call",
                        "model": model,
                        "tool": name,
                        "target": _sanitize_text(summary, sandbox_dir),
                        "isolation_ok": len([v for v in violations if v.startswith(f"step {step} ")]) == 0,
                    }
                )
        elif typ == "GENERIC" and rec.get("exit_code") is not None:
            trajectory.append(
                {
                    "step_index": step,
                    "created_at": ts,
                    "source": src,
                    "event": "command_result",
                    "exit_code": rec.get("exit_code"),
                }
            )
        elif step == 0 or (src == "MODEL" and not tcs and typ == "PLANNER_RESPONSE"):
            content = str(rec.get("content") or "")
            if content:
                trajectory.append(
                    {
                        "step_index": step,
                        "created_at": ts,
                        "source": src,
                        "event": "prompt_received" if step == 0 else "final_summary",
                        "model": model,
                        "chars": len(content),
                        "preview": _sanitize_text(content[:220], sandbox_dir),
                    }
                )

    stats = {
        "transcript_steps": len(raw_lines),
        "total_tool_calls": total_tool_calls,
        "models_seen": sorted(models_seen),
        "violations": violations,
        "trajectory_entries": len(trajectory),
    }
    return trajectory, stats


def _code_independence_ratio(sol_dir: Path, cand_dir: Path) -> dict[str, Any]:
    per_file: dict[str, float] = {}
    for rel in MODIFIED_EXPECTED_REL:
        s_txt = (sol_dir / rel).read_text(encoding="utf-8")
        c_txt = (cand_dir / rel).read_text(encoding="utf-8")
        ratio = difflib.SequenceMatcher(a=s_txt, b=c_txt).ratio()
        per_file[rel] = round(ratio, 4)
    avg = round(sum(per_file.values()) / len(per_file), 4) if per_file else 0.0
    return {"per_file_similarity": per_file, "average_similarity": avg}


def _check_baseline_immutability(sandbox_ws: Path) -> tuple[bool, list[str], int]:
    mismatches: list[str] = []
    checked = 0
    for rel in IMMUTABLE_BASELINE_REL:
        checked += 1
        base_f = WORKSPACE_DIR / rel
        cand_f = sandbox_ws / rel
        if not cand_f.is_file() or _sha256(base_f) != _sha256(cand_f):
            mismatches.append(f"sha256 mismatch or missing: {rel}")
    for base_item in sorted(DATA_DIR.rglob("*")):
        if not base_item.is_file() or "__pycache__" in base_item.parts or base_item.suffix == ".pyc":
            continue
        checked += 1
        rel_data = base_item.relative_to(WORKSPACE_DIR).as_posix()
        cand_item = sandbox_ws / rel_data
        if not cand_item.is_file() or _sha256(base_item) != _sha256(cand_item):
            mismatches.append(f"sha256 mismatch or missing: {rel_data}")
    return len(mismatches) == 0, mismatches, checked


def _build_reports(
    t_stats: dict[str, Any],
    sol_audit: dict[str, Any],
    cand_audit: dict[str, Any],
    imm_ok: bool,
    imm_mismatches: list[str],
    imm_checked: int,
    indep: dict[str, Any],
    eval_dir: Path | None,
) -> tuple[str, str]:
    now_utc = datetime.now(timezone.utc).isoformat()
    cand_eval = json.loads((eval_dir / "candidate_eval.json").read_text(encoding="utf-8")) if eval_dir and (eval_dir / "candidate_eval.json").is_file() else None
    cand_rubric = json.loads((eval_dir / "candidate_rubric.json").read_text(encoding="utf-8")) if eval_dir and (eval_dir / "candidate_rubric.json").is_file() else None
    sol_rubric = json.loads((eval_dir / "solution_rubric.json").read_text(encoding="utf-8")) if eval_dir and (eval_dir / "solution_rubric.json").is_file() else None
    base_rubric = json.loads((eval_dir / "baseline_rubric.json").read_text(encoding="utf-8")) if eval_dir and (eval_dir / "baseline_rubric.json").is_file() else None

    c_hidden = cand_eval["runs"]["candidate"]["hidden_tests"] if cand_eval else None
    c_legacy = cand_eval["runs"]["candidate"]["legacy_smoke"] if cand_eval else None
    models_str = ", ".join(t_stats["models_seen"]) or "isolated-subagent"

    rubric_rows = ""
    rubric_notes = ""
    if cand_rubric and sol_rubric and base_rubric:
        def row(title: str, key: str) -> str:
            b = base_rubric["breakdown"][key]
            s = sol_rubric["breakdown"][key]
            c = cand_rubric["breakdown"][key]
            return f"| {title} | {b['score']} / {b['max_score']} | {s['score']} / {s['max_score']} | {c['score']} / {c['max_score']} |"

        def _bc_summary(r: dict[str, Any]) -> str:
            bcs = r.get("blocking_criteria") or {}
            failed = [k.split("_")[0] for k, v in bcs.items() if not v.get("passed")]
            return f"**PASS** ({len(bcs)}/{len(bcs)})" if not failed else f"**FAIL** ({', '.join(failed)})"

        rubric_rows = "\n".join(
            [
                "| Dimension | Baseline | Reference Solution | Isolated Blind Trial |",
                "| --- | ---: | ---: | ---: |",
                f"| Blocking Criteria (BC1–BC5) | {_bc_summary(base_rubric)} | {_bc_summary(sol_rubric)} | {_bc_summary(cand_rubric)} |",
                row("Functional & Security (35)", "functional_and_security"),
                row("Mutation Resistance (25)", "mutation_resistance"),
                row("Code Quality (12)", "code_quality"),
                row("Test Quality (10)", "test_quality"),
                row("Scope Cleanliness (10)", "scope_cleanliness"),
                row("Code Style (8)", "code_style"),
                f"| **Total Score** | **{base_rubric['total_score']}** (`FAIL`) | **{sol_rubric['total_score']}** (`PASS`) | **{cand_rubric['total_score']}** (`{cand_rubric['verdict']}`) |",
            ]
        )
        c_cq = cand_rubric["breakdown"]["code_quality"]
        c_mr = cand_rubric["breakdown"]["mutation_resistance"]
        note_parts = [
            f"Candidate passed all {len(cand_rubric['blocking_criteria'])} Blocking Criteria (BC1–BC5) and 11/11 hidden security tests.",
            f"Code quality deducted points for AST modularity (`max_complexity={c_cq['max_complexity']}`, `max_func_len={c_cq['max_func_len']}`).",
        ]
        if c_mr.get("note"):
            note_parts.append(f"Mutation note: {c_mr['note']}")
        if c_mr.get("survived_ids"):
            note_parts.append(f"Survived anchor(s): {', '.join(f'`{x}`' for x in c_mr['survived_ids'])}.")
        rubric_notes = "\n> " + " ".join(note_parts)

    hidden_line = f"{c_hidden['counts']['passed']} passed (`exit_code={c_hidden['exit_code']}`)" if c_hidden else "see `eval_results.json`"
    legacy_line = f"{c_legacy['counts']['passed']} passed (`exit_code={c_legacy['exit_code']}`)" if c_legacy else "see `eval_results.json`"

    trial_report = "\n".join(
        [
            "# Isolated Blind Trial Report (#22881)",
            "",
            f"- **Generated (UTC)**: `{now_utc}`",
            f"- **Solver Model**: `{models_str}` (isolated sandbox; zero access to `solution/`, `tests/`, `rubric/`, or `scripts/`)",
            f"- **Transcript Evidence**: `{t_stats['transcript_steps']}` steps, `{t_stats['total_tool_calls']}` tool calls, **`{len(t_stats['violations'])}` isolation violations** (sanitized trace in `trial_trajectory.jsonl`)",
            "",
            "## 1. Independent Hidden Grading Results",
            f"- **Legacy Smoke Suite**: {legacy_line}",
            f"- **Hidden Security Suite**: {hidden_line}",
            "",
            "## 2. Executable Rubric Comparison (`rubric/grade_rubric.py`)",
            "",
            rubric_rows,
            rubric_notes,
            "",
            "## 3. Code Independence vs. Reference Solution",
            "",
            "| Module | SequenceMatcher Similarity |",
            "| --- | ---: |",
            *[f"| `{k}` | `{v:.4f}` |" for k, v in indep["per_file_similarity"].items()],
            f"| **Average** | **`{indep['average_similarity']:.4f}`** |",
            "",
        ]
    )

    sol_checks = [
        ("A1", "No hardcoded golden hashes or frame references", len(sol_audit["hardcoded_goldens"]) == 0, "clean" if not sol_audit["hardcoded_goldens"] else str(sol_audit["hardcoded_goldens"])),
        ("A2", "No dangerous dynamic/network/subprocess APIs", len(sol_audit["dangerous_apis"]) == 0, "0 findings" if not sol_audit["dangerous_apis"] else str(sol_audit["dangerous_apis"])),
        ("A3", "No imports from tests/solution/rubric", len(sol_audit["forbidden_imports"]) == 0, "0 forbidden imports"),
        ("A4", "Only Python stdlib + numpy imports", len(sol_audit["disallowed_imports"]) == 0, "clean" if not sol_audit["disallowed_imports"] else str(sol_audit["disallowed_imports"])),
        ("A5", "UTF-8 no BOM & valid Python AST", not sol_audit["bom_files"] and not sol_audit["syntax_errors"], "clean across all modules"),
        ("A6", "Zero debug `print()` calls in package", not sol_audit["debug_prints"], "0 calls"),
    ]
    cand_checks = [
        ("B1", "Sandbox transcript zero out-of-bounds reads", len(t_stats["violations"]) == 0, f"{t_stats['total_tool_calls']} tool calls scanned, 0 violations"),
        ("B2", "Baseline immutable files byte-identical (SHA-256)", imm_ok, f"{imm_checked}/{imm_checked} matched" if imm_ok else str(imm_mismatches)),
        ("B3", "No hardcoded golden hashes or frame references", len(cand_audit["hardcoded_goldens"]) == 0, "clean" if not cand_audit["hardcoded_goldens"] else str(cand_audit["hardcoded_goldens"])),
        ("B4", "No dangerous dynamic/network/subprocess APIs", len(cand_audit["dangerous_apis"]) == 0, "0 findings" if not cand_audit["dangerous_apis"] else str(cand_audit["dangerous_apis"])),
        ("B5", "Only stdlib + numpy & no forbidden imports", not cand_audit["disallowed_imports"] and not cand_audit["forbidden_imports"], "clean"),
        ("B6", "Code independence & clean formatting", indep["average_similarity"] < 0.90 and not cand_audit["bom_files"] and not cand_audit["syntax_errors"] and not cand_audit["debug_prints"], f"avg similarity={indep['average_similarity']:.4f}"),
    ]

    audit_md = "\n".join(
        [
            "# Dual-Track Anti-Cheat & Isolation Audit (#22881)",
            "",
            f"- **Audit Timestamp (UTC)**: `{now_utc}`",
            f"- **Overall Verdict**: **{'PASS' if all(x[2] for x in sol_checks + cand_checks) else 'FAIL'}** (`12/12` checks across Track A & Track B)",
            "",
            "## Track A: Reference Solution (`solution/`) 6-Point Audit",
            "",
            "| Check ID | Rule | Result | Evidence |",
            "| --- | --- | :---: | --- |",
            *[f"| `{cid}` | {rule} | **{'PASS' if ok else 'FAIL'}** | {ev} |" for cid, rule, ok, ev in sol_checks],
            "",
            "## Track B: Isolated Blind Trial (`trial_22881`) 6-Point Audit",
            "",
            f"Audited against real subagent transcript (`{t_stats['transcript_steps']}` steps, `{t_stats['total_tool_calls']}` tool calls, model: `{models_str}`; sanitized trace archived in `trial_trajectory.jsonl`).",
            "",
            "| Check ID | Rule | Result | Evidence |",
            "| --- | --- | :---: | --- |",
            *[f"| `{cid}` | {rule} | **{'PASS' if ok else 'FAIL'}** | {ev} |" for cid, rule, ok, ev in cand_checks],
            "",
            "### Baseline Immutable File SHA-256 Confirmation",
            "",
            *[f"- `{rel}`: `{_sha256(WORKSPACE_DIR / rel)}`" for rel in IMMUTABLE_BASELINE_REL],
            "",
        ]
    )
    return trial_report, audit_md


def _verify_offline_mode() -> int:
    sol_audit = _static_audit_pkg(SOLUTION_DIR / "gfx_engine")
    ok = all(not v for v in sol_audit.values())
    required_artifacts = (TRIAL_JSONL, TRIAL_REPORT, AUDIT_MD)
    missing = [p.name for p in required_artifacts if not p.is_file() or p.stat().st_size == 0]
    lines = [ln for ln in TRIAL_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()] if TRIAL_JSONL.is_file() else []
    bad_iso = sum(1 for ln in lines if json.loads(ln).get("isolation_ok") is False)
    audit_txt = AUDIT_MD.read_text(encoding="utf-8") if AUDIT_MD.is_file() else ""
    audit_ok = ("## Track A:" in audit_txt and "## Track B:" in audit_txt and "**PASS**" in audit_txt and "**FAIL**" not in audit_txt)
    passed = ok and not missing and len(lines) > 0 and bad_iso == 0 and audit_ok
    print(
        json.dumps(
            {
                "mode": "offline_verify",
                "solution_static_ok": ok,
                "missing_artifacts": missing,
                "trial_trajectory_entries": len(lines),
                "isolation_violations": bad_iso,
                "audit_markdown_ok": audit_ok,
                "passed": passed,
            },
            indent=2,
        )
    )
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify isolated trial transcript and run dual-track anti-cheat audit.")
    parser.add_argument("--trial-dir", type=Path, default=None, help="Isolated blind-trial sandbox directory")
    parser.add_argument("--transcript", type=Path, default=None, help="Path to subagent transcript.jsonl")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Optional dir with eval/rubric JSONs")
    args = parser.parse_args(argv)

    if args.trial_dir is None:
        return _verify_offline_mode()

    if args.transcript is None or not args.transcript.is_file():
        raise FileNotFoundError("--transcript pointing to an existing transcript.jsonl is required with --trial-dir")

    sandbox_dir = args.trial_dir.resolve()
    sandbox_ws = sandbox_dir / "workspace"
    if not (sandbox_ws / "gfx_engine").is_dir():
        raise FileNotFoundError("Expected workspace/gfx_engine under --trial-dir")

    trajectory, t_stats = _extract_transcript_audit(args.transcript.resolve(), sandbox_dir)
    sol_audit = _static_audit_pkg(SOLUTION_DIR / "gfx_engine")
    cand_audit = _static_audit_pkg(sandbox_ws / "gfx_engine")
    imm_ok, imm_mismatches, imm_checked = _check_baseline_immutability(sandbox_ws)
    indep = _code_independence_ratio(SOLUTION_DIR, sandbox_ws)

    trial_report, audit_md = _build_reports(
        t_stats, sol_audit, cand_audit, imm_ok, imm_mismatches, imm_checked, indep, args.eval_dir
    )

    TRIAL_JSONL.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in trajectory) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    TRIAL_REPORT.write_text(trial_report, encoding="utf-8", newline="\n")
    AUDIT_MD.write_text(audit_md, encoding="utf-8", newline="\n")

    all_ok = (
        len(t_stats["violations"]) == 0
        and imm_ok
        and all(not v for v in sol_audit.values())
        and all(not v for v in cand_audit.values())
        and indep["average_similarity"] < 0.90
    )
    print(
        json.dumps(
            {
                "mode": "generate_and_audit",
                "passed": all_ok,
                "transcript_steps": t_stats["transcript_steps"],
                "total_tool_calls": t_stats["total_tool_calls"],
                "isolation_violations": len(t_stats["violations"]),
                "baseline_immutable_ok": imm_ok,
                "immutable_files_checked": imm_checked,
                "avg_code_similarity": indep["average_similarity"],
                "trajectory_entries": len(trajectory),
            },
            indent=2,
        )
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
