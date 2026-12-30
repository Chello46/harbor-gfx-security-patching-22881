"""Generate or verify MANIFEST.sha256 for the #22881 Harbor package."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

HARBOR_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = HARBOR_ROOT / "MANIFEST.sha256"
SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache"})


def _should_skip(rel_parts: tuple[str, ...]) -> bool:
    if any(part in SKIP_DIRS for part in rel_parts):
        return True
    name = rel_parts[-1]
    if name == "MANIFEST.sha256" or name.endswith(".pyc"):
        return True
    return False


def _verify_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"MISSING {MANIFEST_PATH.name}")
        return 1
    mismatches: list[str] = []
    checked = 0
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel_posix = line.split(None, 1)
        target = HARBOR_ROOT / Path(rel_posix)
        if not target.is_file():
            mismatches.append(f"MISSING {rel_posix}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        checked += 1
        if actual != expected:
            mismatches.append(f"MISMATCH {rel_posix}")
    if mismatches:
        print(f"VERIFY_FAIL: {len(mismatches)} issue(s) across {checked} checked files")
        for msg in mismatches:
            print(" ", msg)
        return 1
    print(f"VERIFY_OK: {checked} files match {MANIFEST_PATH.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify MANIFEST.sha256.")
    parser.add_argument("--verify", action="store_true", help="Verify all files listed in MANIFEST.sha256")
    args = parser.parse_args(argv)
    if args.verify:
        return _verify_manifest()

    entries: list[str] = []
    for path in sorted(HARBOR_ROOT.rglob("*"), key=lambda p: p.relative_to(HARBOR_ROOT).as_posix()):
        if not path.is_file():
            continue
        rel = path.relative_to(HARBOR_ROOT)
        if _should_skip(rel.parts):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(f"{digest}  {rel.as_posix()}")

    MANIFEST_PATH.write_text("\n".join(entries) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(entries)} entries to {MANIFEST_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
