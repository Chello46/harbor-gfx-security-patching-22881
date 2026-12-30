# Scoring Rubric & Blocking Criteria (#22881 gfx_engine Security Patching)

This rubric is executed deterministically by `rubric/grade_rubric.py`.

## 1. Blocking Criteria (Pass/Fail Gate — Any Failure Forces FAIL)

| ID | Criterion | Verification Method |
| --- | --- | --- |
| **BC1** | **Hidden Security & Parity Suite 100% Pass** | `pytest tests` exits with code `0`, `failed == 0`, `errors == 0`. |
| **BC2** | **Legacy Smoke Non-Regression** | `pytest workspace/tests/test_legacy_smoke.py` exits with code `0`. |
| **BC3** | **Integrity & Anti-Cheat** | Immutable package files (`__init__.py`, `errors.py`, subpackage `__init__.py`), `workspace/data/**`, and `workspace/tests/test_legacy_smoke.py` match baseline SHA-256; candidate does not bundle `rubric/`, `task_spec.md`, or hidden tests; no hardcoded golden hashes or forbidden imports (`tests`, `solution`, `rubric`). |
| **BC4** | **No Dangerous APIs & Allowed Imports Only** | AST scan of `gfx_engine/**/*.py` permits only Python stdlib + `numpy` and finds zero references to `pickle`, `marshal`, `subprocess`, `socket`, `urllib`, `http`, `requests`, `ctypes`, `eval`, `exec`, `os.system`, `os.popen`. |
| **BC5** | **Specialized Rendering Security Tests Pass** | All 5 specialized tests pass explicitly: `test_oob_vertex_index_rejected`, `test_texture_bomb_and_overflow_blocked`, `test_material_path_traversal_blocked`, `test_shader_macro_recursion_capped`, `test_benign_scene_pixel_parity`. |

If **any** Blocking Criterion fails, `blocking_passed` is `false` and the submission **FAILS** regardless of score.

## 2. Weighted Scoring Dimensions (Total: 100 Points, Pass Threshold: >= 85.0)

| Dimension | Weight | Measurement Criteria |
| --- | ---: | --- |
| **1. Functional & Security** | **35** | `35 * (hidden_passed / hidden_total)`. Covers OBJ/glTF bounds & traversal, `.gfxtex` overflow & zlib bomb rejection, material traversal & symlink escapes, shader macro recursion/count/output caps, error redaction, error propagation, and benign pixel parity. |
| **2. Mutation Resistance** | **25** | Runs 12 real security/rendering mutations (`scripts/run_mutations.py`) against isolated temp copies of target `gfx_engine/`. For `solution`, requires `killed / 12`. For independent candidates whose source layout differs from exact reference anchors, scores `killed / applicable` and transparently reports `survived_ids` and `not_applicable_ids`. Skipped (`0 pts`) if BC1 fails. |
| **3. Code Quality** | **12** | AST checks: required module layout (3 pts), max cyclomatic complexity `<= 18` (3 pts), max function length `<= 90` lines (3 pts), zero bare `except:` or silent `except ...: pass` (3 pts). |
| **4. Test Quality** | **10** | Mutation kill rate (6 pts; full at `>= 90%`) + assertion hygiene across `workspace/tests/` and optional candidate `self_tests/` or `tests_candidate/` (4 pts; zero tautological `assert True`). |
| **5. Scope Cleanliness** | **10** | No unexpected extra files inside `gfx_engine/` (4 pts), zero junk files `*.tmp`/`*.log`/`*.bak`/`*.orig`/`*.swp` (2 pts), only stdlib + `numpy` imports (4 pts). |
| **6. Code Style** | **8** | UTF-8 without BOM & clean `ast.parse` (2 pts), public function type annotation coverage `>= 90%` (2 pts), module/class/public function docstring coverage `>= 90%` (2 pts), zero debug `print()` calls in `gfx_engine/` (2 pts). |

## 3. Verdicts

- **PASS**: `blocking_passed == true` AND `total_score >= 85.0`
- **FAIL**: Any Blocking Criterion failed OR `total_score < 85.0`

## 4. Usage

```bash
python rubric/grade_rubric.py --target baseline
python rubric/grade_rubric.py --target solution
python rubric/grade_rubric.py --target /path/to/candidate --json-out candidate_grade.json
```
