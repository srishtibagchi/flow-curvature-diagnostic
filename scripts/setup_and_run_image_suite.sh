#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s {auto-research|cpu-smoke|cuda-research} [options]\n' "$0"
  printf 'Options: --download-assets --plan-only --cuda-index URL --output-dir PATH --cache-dir PATH --selection PATH --recovery-interval N\n'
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
cuda_index_option=false
output=""
cache="$project/data/images"
selection=""
recovery_interval=100
while [[ $# -gt 0 ]]; do
  case "$1" in
    --download-assets) download=true; shift ;;
    --plan-only) plan_only=true; shift ;;
    --cuda-index|--output-dir|--cache-dir|--selection|--recovery-interval)
      option=$1
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        printf 'Missing value for %s\n' "$option" >&2
        exit 2
      fi
      case "$option" in
        --cuda-index) cuda_index=$2; cuda_index_option=true ;;
        --output-dir) output=$2 ;;
        --cache-dir) cache=$2 ;;
        --selection) selection=$(realpath "$2") ;;
        --recovery-interval) recovery_interval=$2 ;;
      esac
      shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ ! "$recovery_interval" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' '--recovery-interval must be a positive integer.' >&2
  exit 2
fi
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
  auto-research)
    if [[ "$cuda_index_option" == true ]]; then
      printf '%s\n' 'auto-research selects the CUDA index automatically; do not specify --cuda-index.' >&2
      exit 2
    fi
    if [[ -n "$cuda_index" ]]; then
      printf 'Ignoring CUDA_INDEX for auto-research.\n' >&2
    fi
    cuda_index=""
    config="$project/configs/image-suite-research.json"
    output=${output:-"$project/results/suite-research"}
    device=cpu
    driver=""
    if command -v nvidia-smi >/dev/null 2>&1; then
      if driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1); then
        driver=${driver%%$'\n'*}
        if [[ "$driver" =~ ^([0-9]+)\.[0-9]+ ]]; then
          major=${BASH_REMATCH[1]}
          if (( 10#$major >= 580 )); then
            cuda_index=https://download.pytorch.org/whl/cu130
          elif (( 10#$major >= 525 )); then
            cuda_index=https://download.pytorch.org/whl/cu126
          fi
        else
          printf 'Cannot parse NVIDIA driver version: %s\n' "$driver" >&2
          exit 2
        fi
      else
        printf 'NVIDIA driver/device unavailable; selecting CPU. nvidia-smi: %s\n' "$driver" >&2
      fi
    fi
    if [[ -n "$cuda_index" ]]; then
      device=cuda
      cuda_tag=${cuda_index##*/}
      environment="$project/.venv-cuda-$cuda_tag"
      printf 'Detected NVIDIA driver %s; selecting %s.\n' "$driver" "$cuda_tag"
    else
      environment="$project/.venv"
      printf 'No compatible NVIDIA driver/device detected; selecting CPU for the full research suite.\n' >&2
    fi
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
prepare_cpu() {
  environment="$project/.venv"
  python="$environment/bin/python"
  UV_PROJECT_ENVIRONMENT="$environment" "$uv" sync --project "$project" --locked \
    --extra image --extra quality --extra notebook
}
probe_cuda() {
  "$python" - <<'PY'
import sys
import torch

if not torch.version.cuda or not torch.cuda.is_available():
    sys.exit(10)
try:
    x = torch.ones((2, 2), device="cuda")
    (x @ x).cpu()
    torch.cuda.synchronize()
except RuntimeError as error:
    if "no kernel image is available" in str(error).lower():
        print(f"GPU architecture is unsupported by this wheel: {error}", file=sys.stderr)
        sys.exit(10)
    raise
print(f"CUDA ready: {torch.cuda.get_device_name()}, runtime {torch.version.cuda}")
PY
}
if [[ "$profile" == cpu-smoke || ( "$profile" == auto-research && "$device" == cpu ) ]]; then
  prepare_cpu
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
  if [[ "$profile" == auto-research ]]; then
    torch_requirements=('torch==2.14.1' 'torchvision==0.29.1')
  else
    torch_requirements=('torch>=2.14,<3' 'torchvision>=0.29.1,<=0.29.2')
  fi
  "$uv" pip install --python "$python" --index-url "$cuda_index" "${constraints[@]}" \
    "${reinstall[@]}" "${torch_requirements[@]}"
  if probe_cuda; then
    "$python" -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' \
      > "$environment/suite-cuda-constraints.txt.tmp"
    mv "$environment/suite-cuda-constraints.txt.tmp" "$environment/suite-cuda-constraints.txt"
    "$uv" pip install --python "$python" --index "$cuda_index" --constraint "$environment/suite-cuda-constraints.txt" \
      -e "$project[image,quality,notebook]"
    if probe_cuda; then
      :
    else
      status=$?
      printf 'CUDA probe failed after dependency setup (exit %s).\n' "$status" >&2
      exit "$status"
    fi
  else
    status=$?
    if [[ "$profile" == auto-research && "$status" == 10 ]]; then
      printf 'CUDA device unavailable or unsupported; using CPU for the full research suite.\n' >&2
      device=cpu
      prepare_cpu
    else
      printf 'CUDA probe failed (exit %s); no fallback for this error.\n' "$status" >&2
      exit "$status"
    fi
  fi
fi
export FLOW_SUITE_PYTHON="$python"
runner="$project/scripts/run_image_suite.sh"
arguments=(--output-dir "$output" --cache-dir "$cache" --recovery-interval "$recovery_interval")
if [[ "$profile" == auto-research ]]; then
  arguments+=(--device "$device" --allow-device-change)
  if [[ "$device" == cpu ]]; then
    printf 'Warning: the full research suite can be extremely slow on CPU.\n' >&2
  fi
fi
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
