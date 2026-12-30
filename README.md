# ClawHunt #22881 — `gfx_engine` Security Patching Benchmark

Harbor B6 security-patching package for a coupled Python + NumPy software rendering engine (`gfx_engine`).

## Directory Structure

- `task_spec.md`: Self-contained task specification for isolated evaluation (contains no solution/test/rubric leaks).
- `workspace/gfx_engine/`: Vulnerable baseline package (passes benign smoke tests, fails hidden security suite).
- `workspace/data/`: Deterministic synthetic asset generator (`generate_scenes.py`), 3 benign scenes, `golden_frames.npz`, and `golden_hashes.json`.
- `workspace/tests/test_legacy_smoke.py`: Benign regression smoke suite (4 tests).
- `solution/gfx_engine/`: Hardened reference fix preserving exact benign pixel parity (`max_abs_diff == 0`).
- `solution/reference.patch`: Unified diff patch applying cleanly onto `workspace/`.
- `solution/DESIGN.md`: Threat model and hardening design summary.
- `tests/`: Hidden grading test suite (never exposed inside `workspace/`).
- `rubric/RUBRIC.md` & `rubric/grade_rubric.py`: 5 Blocking Criteria + 100-point executable rubric (`PASS >= 85.0`).
- `scripts/run_mutations.py`: 12 isolated security/rendering mutation checks.
- `scripts/verify_trial_and_anticheat.py`: Dual-track anti-cheat & isolated blind-trial transcript auditor.
- `scripts/generate_manifest.py`: Generates and verifies `MANIFEST.sha256`.
- `run_eval.py` & `run_eval.sh`: Evaluation runner supporting `--mode baseline|solution|both` and `--candidate-dir`.
- `Dockerfile` & `docker-compose.yml`: Offline container portability (`network_mode: "none"`).
- `PROVENANCE_AND_LICENSE.md`: Originality statement, SPDX table, and written license grant.

## Quick Commands

```bash
python -m pytest workspace/tests/test_legacy_smoke.py -v --tb=short
python run_eval.py --mode both
python scripts/run_mutations.py
python rubric/grade_rubric.py --target baseline
python rubric/grade_rubric.py --target solution
python scripts/generate_manifest.py --verify
```
