"""Harbor evaluation runner for #22881 gfx_engine security patching task."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HARBOR_ROOT = Path(__file__).resolve().parent
WORKSPACE_DIR = HARBOR_ROOT / "workspace"
SOLUTION_DIR = HARBOR_ROOT / "solution"
DEFAULT_OUTPUT = HARBOR_ROOT / "eval_results.json"

_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+failed")
_ERROR_RE = re.compile(r"(\d+)\s+error")
_SKIPPED_RE = re.compile(r"(\d+)\s+skipped")


def _parse_counts(output: str) -> dict[str, int]:
    def grab(pattern: re.Pattern[str]) -> int:
        matches = pattern.findall(output)
        return int(matches[-1]) if matches else 0

    return {
        "passed": grab(_PASSED_RE),
        "failed": grab(_FAILED_RE),
        "errors": grab(_ERROR_RE),
        "skipped": grab(_SKIPPED_RE),
    }


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    root = HARBOR_ROOT.resolve()
    if resolved == root:
        return "."
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.name


def _sanitize_output(text: str) -> str:
    out = text.replace(str(sys.executable), "python")
    for raw in (str(HARBOR_ROOT), str(HARBOR_ROOT).replace("\\", "/")):
        out = out.replace(raw, ".")
    out = re.sub(
        r"[A-Za-z]:[/\\]+AgentWorkSpace[/\\]+antigravity[^\s\"']*",
        "<WORKSPACE_PATH>",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"[A-Za-z]:[/\\]+(?:Users|AppStorage)[/\\]+[^\s\"']+",
        "<HOST_PATH>",
        out,
        flags=re.IGNORECASE,
    )
    return out


def _run_suite(target_root: Path, suite_path: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["GFX_ENGINE_ROOT"] = str(target_root.resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, "-m", "pytest", suite_path, "-v", "--tb=short"]
    display_cmd = f"python -m pytest {suite_path} -v --tb=short"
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
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    counts = _parse_counts(combined)
    summary_line = ""
    for line in reversed(combined.splitlines()):
        stripped = line.strip()
        if stripped and ("passed" in stripped or "failed" in stripped or "error" in stripped):
            summary_line = _sanitize_output(stripped)
            break

    return {
        "suite": suite_path,
        "command": display_cmd,
        "cwd": ".",
        "exit_code": proc.returncode,
        "counts": counts,
        "summary": summary_line,
        "stdout_tail": _sanitize_output("\n".join(combined.splitlines()[-40:])),
    }


def evaluate_target(label: str, target_root: Path) -> dict[str, Any]:
    """Run legacy smoke and hidden evaluation suites against ``target_root``."""
    legacy = _run_suite(target_root, "workspace/tests/test_legacy_smoke.py")
    hidden = _run_suite(target_root, "tests")
    return {
        "label": label,
        "target_root": _display_path(target_root),
        "legacy_smoke": legacy,
        "hidden_tests": hidden,
        "overall_exit_code": 0 if (legacy["exit_code"] == 0 and hidden["exit_code"] == 0) else 1,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate baseline, solution, or candidate gfx_engine.")
    parser.add_argument(
        "--mode",
        choices=("baseline", "solution", "both"),
        default="solution",
        help="Evaluation mode when --candidate-dir is omitted.",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=None,
        help="Optional directory containing gfx_engine/ to evaluate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for eval_results.json output.",
    )
    args = parser.parse_args(argv)

    env_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.system(),
        "executable": "python",
        "cwd": ".",
        "runtime_env": "offline-python-venv (Dockerfile/docker-compose.yml with network_mode:none provided for portability)",
    }

    runs: dict[str, Any] = {}
    if args.candidate_dir is not None:
        cand = args.candidate_dir.resolve()
        if not (cand / "gfx_engine").is_dir():
            print("Error: candidate directory does not contain gfx_engine/", file=sys.stderr)
            return 2
        runs["candidate"] = evaluate_target("candidate", cand)
        exit_code = runs["candidate"]["overall_exit_code"]
    else:
        if args.mode in ("baseline", "both"):
            runs["baseline"] = evaluate_target("baseline", WORKSPACE_DIR)
        if args.mode in ("solution", "both"):
            runs["solution"] = evaluate_target("solution", SOLUTION_DIR)
        if args.mode == "baseline":
            exit_code = runs["baseline"]["overall_exit_code"]
        elif args.mode == "solution":
            exit_code = runs["solution"]["overall_exit_code"]
        else:
            b = runs["baseline"]
            s = runs["solution"]
            exit_code = (
                0
                if (
                    b["legacy_smoke"]["exit_code"] == 0
                    and b["hidden_tests"]["exit_code"] != 0
                    and s["legacy_smoke"]["exit_code"] == 0
                    and s["hidden_tests"]["exit_code"] == 0
                )
                else 1
            )

    payload = {
        "task_id": "22881",
        "title": "Graphics Rendering Engine Security Patching (gfx_engine)",
        "mode": "candidate" if args.candidate_dir is not None else args.mode,
        "environment": env_meta,
        "runs": runs,
        "runner_exit_code": exit_code,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    compact = {
        label: {
            "legacy_exit": data["legacy_smoke"]["exit_code"],
            "legacy_counts": data["legacy_smoke"]["counts"],
            "hidden_exit": data["hidden_tests"]["exit_code"],
            "hidden_counts": data["hidden_tests"]["counts"],
        }
        for label, data in runs.items()
    }
    print(json.dumps(compact, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
