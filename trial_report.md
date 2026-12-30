# Isolated Blind Trial Report (#22881)

- **Generated (UTC)**: `2026-12-30T13:45:11.046797+00:00`
- **Solver Model**: `gemini-helium-xhigh` (isolated sandbox; zero access to `solution/`, `tests/`, `rubric/`, or `scripts/`)
- **Transcript Evidence**: `54` steps, `41` tool calls, **`0` isolation violations** (sanitized trace in `trial_trajectory.jsonl`)

## 1. Independent Hidden Grading Results
- **Legacy Smoke Suite**: 4 passed (`exit_code=0`)
- **Hidden Security Suite**: 11 passed (`exit_code=0`)

## 2. Executable Rubric Comparison (`rubric/grade_rubric.py`)

| Dimension | Baseline | Reference Solution | Isolated Blind Trial |
| --- | ---: | ---: | ---: |
| Blocking Criteria (BC1–BC5) | **FAIL** (BC1, BC5) | **PASS** (5/5) | **PASS** (5/5) |
| Functional & Security (35) | 3.18 / 35.0 | 35.0 / 35.0 | 35.0 / 35.0 |
| Mutation Resistance (25) | 0.0 / 25.0 | 25.0 / 25.0 | 16.67 / 25.0 |
| Code Quality (12) | 9.25 / 12.0 | 10.0 / 12.0 | 6.0 / 12.0 |
| Test Quality (10) | 4.0 / 10.0 | 10.0 / 10.0 | 8.44 / 10.0 |
| Scope Cleanliness (10) | 10.0 / 10.0 | 10.0 / 10.0 | 10.0 / 10.0 |
| Code Style (8) | 8.0 / 8.0 | 8.0 / 8.0 | 8.0 / 8.0 |
| **Total Score** | **34.43** (`FAIL`) | **98.0** (`PASS`) | **84.11** (`FAIL`) |

> Candidate passed all 5 Blocking Criteria (BC1–BC5) and 11/11 hidden security tests. Code quality deducted points for AST modularity (`max_complexity=41`, `max_func_len=122`). Mutation note: Scored over 3/12 applicable mutation anchors (2 killed, 1 survived, 9 not applicable to independent candidate layout). Survived anchor(s): `M08_remove_macro_depth_cap`.

## 3. Code Independence vs. Reference Solution

| Module | SequenceMatcher Similarity |
| --- | ---: |
| `gfx_engine/assets/obj_gltf_parser.py` | `0.2948` |
| `gfx_engine/assets/texture_loader.py` | `0.3212` |
| `gfx_engine/assets/material_resolver.py` | `0.4896` |
| `gfx_engine/shader/macro_preproc.py` | `0.1298` |
| `gfx_engine/render/soft_rasterizer.py` | `0.5158` |
| **Average** | **`0.3502`** |
