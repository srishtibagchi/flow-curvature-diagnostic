#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  printf 'Usage: bash scripts/run_image_suite.sh CONFIG [PHASE] [suite CLI options...]\n' >&2
  printf 'PHASE defaults to plan; all runs training/validation/reporting, plus finalists only with --selection.\n' >&2
  exit 2
fi
config=$(realpath "$1")
shift
phase=${1:-plan}
if [[ $# -gt 0 ]]; then
  shift
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${FLOW_SUITE_PYTHON:-"$project/.venv/bin/python"}
if [[ ! -x "$python" ]]; then
  printf 'Interpreter not found: %s. Set FLOW_SUITE_PYTHON to the prepared Python executable.\n' "$python" >&2
  exit 2
fi
if [[ "$phase" == download-assets ]]; then
  unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
else
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
exec "$python" -m flow_curvature.image_suite --config "$config" --phase "$phase" "$@"
