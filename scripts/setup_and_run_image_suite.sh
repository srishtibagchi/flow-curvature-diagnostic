#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s {cpu-smoke|cuda-research} [options]\n' "$0"
  printf 'Options: --download-assets --plan-only --cuda-index URL --output-dir PATH --cache-dir PATH --selection PATH\n'
  printf 'Prepares dependencies, checks resources, then runs all. Asset downloads require --download-assets.\n'
}

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 2
fi
if [[ "$1" == --help || "$1" == -h ]]; then
  usage
  exit 0
fi
profile=$1
shift
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
download=false
plan_only=false
cuda_index=${CUDA_INDEX:-}
output=""
cache="$project/data/images"
selection=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --download-assets) download=true; shift ;;
    --plan-only) plan_only=true; shift ;;
    --cuda-index|--output-dir|--cache-dir|--selection)
      option=$1
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        printf 'Missing value for %s\n' "$option" >&2
        exit 2
      fi
      case "$option" in
        --cuda-index) cuda_index=$2 ;;
        --output-dir) output=$2 ;;
        --cache-dir) cache=$2 ;;
        --selection) selection=$(realpath "$2") ;;
      esac
      shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ "$plan_only" == true && "$download" == true ]]; then
  printf '%s\n' '--plan-only cannot be combined with --download-assets.' >&2
  exit 2
fi
case "$profile" in
  cpu-smoke)
    config="$project/configs/image-suite-smoke.json"
    environment="$project/.venv"
    output=${output:-"$project/results/suite-smoke"}
    ;;
  cuda-research)
    if [[ ! "$cuda_index" =~ ^https://download\.pytorch\.org/whl/cu[0-9]+/?$ ]]; then
      printf 'CUDA requires --cuda-index https://download.pytorch.org/whl/cu... or CUDA_INDEX from the PyTorch installation selector.\n' >&2
      exit 2
    fi
    config="$project/configs/image-suite-research.json"
    environment="$project/.venv-cuda"
    output=${output:-"$project/results/suite-research"}
    ;;
  *) printf 'Unknown profile: %s\n' "$profile" >&2; usage >&2; exit 2 ;;
esac
output=$(realpath -m "$output")
cache=$(realpath -m "$cache")
if command -v uv >/dev/null 2>&1; then
  uv=$(command -v uv)
elif [[ -x "$project/.venv-suite-tools/bin/uv" ]]; then
  uv="$project/.venv-suite-tools/bin/uv"
else
  if ! command -v python3 >/dev/null 2>&1; then
    printf 'Install Python 3 with venv/pip support (or uv) before running setup.\n' >&2
    exit 2
  fi
  printf 'Installing uv into the repository-local .venv-suite-tools environment.\n'
  python3 -m venv "$project/.venv-suite-tools"
  "$project/.venv-suite-tools/bin/python" -m pip install 'uv==0.13.10'
  uv="$project/.venv-suite-tools/bin/uv"
fi
python="$environment/bin/python"
printf 'Preparing %s in %s\n' "$profile" "$environment"
if [[ "$profile" == cpu-smoke ]]; then
  UV_PROJECT_ENVIRONMENT="$environment" "$uv" sync --project "$project" --locked \
    --extra image --extra quality --extra notebook
else
  if [[ ! -x "$python" ]]; then
    if [[ -e "$environment" ]]; then
      printf 'Incomplete CUDA environment: %s. Repair it rather than overwriting existing files.\n' "$environment" >&2
      exit 2
    fi
    "$uv" venv --python "$(tr -d '\n' < "$project/.python-version")" "$environment"
  fi
  constraints=()
  reinstall=(--reinstall-package torch --reinstall-package torchvision)
  if [[ -f "$environment/suite-cuda-constraints.txt" ]]; then
    constraints=(--constraint "$environment/suite-cuda-constraints.txt")
    reinstall=()
  fi
  "$uv" pip install --python "$python" --index-url "$cuda_index" "${constraints[@]}" \
    "${reinstall[@]}" \
    'torch>=2.14,<3' 'torchvision>=0.29.1,<=0.29.2'
  "$python" -c 'import torch; import sys; sys.exit(0 if torch.version.cuda and torch.cuda.is_available() else "CUDA build/device unavailable; check the wheel index and NVIDIA driver. No CPU fallback.")'
  "$python" -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' \
    > "$environment/suite-cuda-constraints.txt"
  "$uv" pip install --python "$python" --constraint "$environment/suite-cuda-constraints.txt" \
    -e "$project[image,quality,notebook]"
  "$python" -c 'import torch; import sys; sys.exit(0 if torch.version.cuda and torch.cuda.is_available() else "CUDA unavailable after dependency setup. No CPU fallback.")'
fi
export FLOW_SUITE_PYTHON="$python"
runner="$project/scripts/run_image_suite.sh"
arguments=(--output-dir "$output" --cache-dir "$cache")
bash "$runner" "$config" plan "${arguments[@]}" > "$environment/suite-plan.json"
"$python" - "$environment/suite-plan.json" "$plan_only" <<'PY'
import json
import sys

with open(sys.argv[1]) as source:
    plan = json.load(source)
print(f"Training streams: {plan['training_streams']}; checkpoints: {plan['evaluated_checkpoints']}")
print(json.dumps(plan["resources"], indent=2))
if sys.argv[2] != "true" and not all(plan["resources"][name] for name in ("fits_disk_budget", "fits_free_disk", "fits_ram")):
    sys.exit("Resource checks failed; adjust the profile/resources before running.")
PY
if [[ "$plan_only" == true ]]; then
  printf 'Setup and preview complete; no model/data downloads or experiments. Full plan: %s/suite-plan.json\n' "$environment"
  exit 0
fi
bash "$runner" "$config" asset-manifest "${arguments[@]}"
if [[ "$download" == true ]]; then
  bash "$runner" "$config" download-assets "${arguments[@]}"
fi
if [[ -n "$selection" ]]; then
  arguments+=(--selection "$selection")
fi
printf 'Starting offline experiments; repeat this command to resume.\n'
exec bash "$runner" "$config" all "${arguments[@]}"
