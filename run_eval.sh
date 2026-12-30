#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="solution"
CANDIDATE_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --candidate-dir)
      CANDIDATE_ARGS=("--candidate-dir" "$2")
      shift 2
      ;;
    --output)
      CANDIDATE_ARGS+=("--output" "$2")
      shift 2
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ${#CANDIDATE_ARGS[@]} -gt 0 ]]; then
  exec python3 "${SCRIPT_DIR}/run_eval.py" "${CANDIDATE_ARGS[@]}"
fi
exec python3 "${SCRIPT_DIR}/run_eval.py" --mode "${MODE}"
