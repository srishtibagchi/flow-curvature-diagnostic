import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def setup_project(tmp_path):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).parents[1] / "scripts/setup_and_run_image_suite.sh"
    shutil.copy2(source, scripts / source.name)
    (project / ".python-version").write_text("3.12\n")
    (project / "configs").mkdir()
    log = tmp_path / "calls.jsonl"
    binary = tmp_path / "bin"
    binary.mkdir()
    for name in ("bash", "dirname", "realpath", "tr", "mv"):
        (binary / name).symlink_to(shutil.which(name))
    python_stub = f"""#!/bin/bash
if [[ "$1" == "-" && $# -eq 1 ]]; then
  exit "${{FAKE_CUDA_FAIL:-0}}"
elif [[ "$1" == -c && "$2" == *"importlib.metadata"* ]]; then
  printf 'torch==2.15.0+cu130\\ntorchvision==0.29.2+cu130\\n'
else
  exec "{sys.executable}" "$@"
fi
"""
    stub_path = tmp_path / "python-stub"
    stub_path.write_text(python_stub)
    stub_path.chmod(0o755)
    uv_source = f"""#!{sys.executable}
import json, os, pathlib, shutil, sys
args = sys.argv[1:]
with open(os.environ["CALL_LOG"], "a") as log:
    log.write(json.dumps({{"tool": "uv", "args": args, "target": os.environ.get("UV_PROJECT_ENVIRONMENT")}}) + "\\n")
if args[0] in ("sync", "venv"):
    target = pathlib.Path(os.environ["UV_PROJECT_ENVIRONMENT"] if args[0] == "sync" else args[-1])
    (target / "bin").mkdir(parents=True, exist_ok=True)
    shutil.copy2({str(stub_path)!r}, target / "bin/python")
"""
    uv_template = tmp_path / "uv-template"
    uv_template.write_text(uv_source)
    uv_template.chmod(0o755)
    shutil.copy2(uv_template, binary / "uv")
    runner_source = f"""#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
with open(os.environ["CALL_LOG"], "a") as log:
    log.write(json.dumps({{"tool": "runner", "args": args, "python": os.environ["FLOW_SUITE_PYTHON"]}}) + "\\n")
if args[1] == "plan":
    good = os.environ.get("FAKE_RESOURCE_FAIL") != "1"
    print(json.dumps({{"training_streams": 2, "evaluated_checkpoints": 4,
                      "resources": {{"fits_disk_budget": good, "fits_free_disk": good, "fits_ram": good}}}}))
"""
    runner_python = tmp_path / "runner.py"
    runner_python.write_text(runner_source)
    (scripts / "run_image_suite.sh").write_text(f'#!/bin/bash\nexec "{sys.executable}" "{runner_python}" "$@"\n')
    outside = tmp_path / "outside"
    outside.mkdir()
    env = {**os.environ, "PATH": str(binary), "CALL_LOG": str(log)}
    env.pop("CUDA_INDEX", None)
    return project, log, env, outside, uv_template


def invoke(fixture, *args, extra_env=None):
    project, _, env, outside, _ = fixture
    return subprocess.run(
        [shutil.which("bash"), str(project / "scripts/setup_and_run_image_suite.sh"), *args],
        cwd=outside, env={**env, **(extra_env or {})}, text=True, capture_output=True,
    )


def calls(fixture):
    path = fixture[1]
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_cpu_setup_download_and_execution_are_one_command(setup_project):
    result = invoke(setup_project, "cpu-smoke", "--download-assets", "--output-dir", "my results")
    assert result.returncode == 0, result.stderr
    recorded = calls(setup_project)
    sync = recorded[0]
    assert sync["args"][0] == "sync"
    assert "--locked" in sync["args"]
    assert sync["target"] == str(setup_project[0] / ".venv")
    phases = [row["args"][1] for row in recorded if row["tool"] == "runner"]
    assert phases == ["plan", "asset-manifest", "download-assets", "all"]
    run = recorded[-1]
    assert run["python"] == str(setup_project[0] / ".venv/bin/python")
    assert str(setup_project[3] / "my results") in run["args"]


def test_preview_download_policy_and_resource_failure(setup_project):
    preview = invoke(setup_project, "cpu-smoke", "--plan-only", extra_env={"FAKE_RESOURCE_FAIL": "1"})
    assert preview.returncode == 0, preview.stderr
    assert [row["args"][1] for row in calls(setup_project) if row["tool"] == "runner"] == ["plan"]
    conflict = invoke(setup_project, "cpu-smoke", "--plan-only", "--download-assets")
    assert conflict.returncode == 2
    assert "cannot be combined" in conflict.stderr
    setup_project[1].unlink()
    failed = invoke(setup_project, "cpu-smoke", "--download-assets", extra_env={"FAKE_RESOURCE_FAIL": "1"})
    assert failed.returncode != 0
    assert "Resource checks failed" in failed.stderr
    assert [row["args"][1] for row in calls(setup_project) if row["tool"] == "runner"] == ["plan"]
    setup_project[1].unlink()
    cached = invoke(setup_project, "cpu-smoke")
    assert cached.returncode == 0, cached.stderr
    assert [row["args"][1] for row in calls(setup_project) if row["tool"] == "runner"] == ["plan", "asset-manifest", "all"]


def test_cuda_setup_pins_wheels_and_never_cpu_syncs(setup_project):
    index = "https://download.pytorch.org/whl/cu130"
    missing = invoke(setup_project, "cuda-research")
    assert missing.returncode == 2
    assert not calls(setup_project)
    selected = setup_project[3] / "selected.json"
    selected.write_text("{}")
    result = invoke(setup_project, "cuda-research", "--cuda-index", index, "--selection", str(selected))
    assert result.returncode == 0, result.stderr
    recorded = calls(setup_project)
    installs = [row["args"] for row in recorded if row["tool"] == "uv" and row["args"][0] == "pip"]
    assert len(installs) == 2
    assert "--index-url" in installs[0] and index in installs[0]
    assert "--reinstall-package" in installs[0]
    assert "--constraint" in installs[1]
    assert not any(row["tool"] == "uv" and row["args"][0] == "sync" for row in recorded)
    assert recorded[-1]["python"] == str(setup_project[0] / ".venv-cuda/bin/python")
    assert str(selected) in recorded[-1]["args"]
    pinned = (setup_project[0] / ".venv-cuda/suite-cuda-constraints.txt").read_text()
    assert "torch==2.15.0+cu130" in pinned
    setup_project[1].unlink()
    repeated = invoke(setup_project, "cuda-research", "--cuda-index", index, "--plan-only")
    assert repeated.returncode == 0, repeated.stderr
    install = next(row["args"] for row in calls(setup_project) if row["tool"] == "uv" and row["args"][0] == "pip")
    assert "--constraint" in install
    assert "--reinstall-package" not in install


def test_missing_cuda_stops_before_assets_or_experiments(setup_project):
    failed = invoke(
        setup_project, "cuda-research", "--cuda-index", "https://download.pytorch.org/whl/cu130",
        "--download-assets", extra_env={"FAKE_CUDA_FAIL": "1"},
    )
    assert failed.returncode != 0
    assert not any(row["tool"] == "runner" for row in calls(setup_project))


def test_missing_uv_bootstraps_only_local_tools(setup_project):
    project, log, env, _, uv_template = setup_project
    (Path(env["PATH"]) / "uv").unlink()
    bootstrap_source = f"""#!{sys.executable}
import json, os, pathlib, shutil, sys
args = sys.argv[1:]
with open(os.environ["CALL_LOG"], "a") as log:
    log.write(json.dumps({{"tool": "bootstrap", "args": args}}) + "\\n")
target = pathlib.Path({str(project / '.venv-suite-tools')!r})
if args[:2] == ["-m", "venv"]:
    assert pathlib.Path(args[2]) == target
    (target / "bin").mkdir(parents=True)
    shutil.copy2(__file__, target / "bin/python")
elif args[:3] == ["-m", "pip", "install"]:
    assert args[3] == "uv==0.13.10"
    shutil.copy2({str(uv_template)!r}, target / "bin/uv")
else:
    raise AssertionError(args)
"""
    bootstrap = Path(env["PATH"]) / "python3"
    bootstrap.write_text(bootstrap_source)
    bootstrap.chmod(0o755)
    result = invoke(setup_project, "cpu-smoke", "--plan-only")
    assert result.returncode == 0, result.stderr
    recorded = calls(setup_project)
    assert recorded[0]["args"] == ["-m", "venv", str(project / ".venv-suite-tools")]
    assert recorded[1]["args"] == ["-m", "pip", "install", "uv==0.13.10"]
    assert (project / ".venv-suite-tools/bin/uv").is_file()


@pytest.mark.parametrize(("driver", "index"), [("580.65.06", "cu130"), ("550.54.14", "cu126")])
def test_auto_research_selects_driver_wheel_and_preserves_full_profile(setup_project, driver, index):
    binary = Path(setup_project[2]["PATH"])
    smi = binary / "nvidia-smi"
    smi.write_text(f"#!/bin/bash\nprintf '{driver}\\n'\n")
    smi.chmod(0o755)
    result = invoke(setup_project, "auto-research", "--plan-only")
    assert result.returncode == 0, result.stderr
    recorded = calls(setup_project)
    install = next(row["args"] for row in recorded if row["tool"] == "uv" and row["args"][0] == "pip")
    assert f"https://download.pytorch.org/whl/{index}" in install
    assert "torch==2.14.1" in install and "torchvision==0.29.1" in install
    plan = next(row for row in recorded if row["tool"] == "runner")
    assert "image-suite-research.json" in plan["args"][0]
    assert plan["args"][plan["args"].index("--device") + 1] == "cuda"
    assert plan["args"][plan["args"].index("--recovery-interval") + 1] == "100"
    assert "--allow-device-change" in plan["args"]


def test_auto_research_cpu_fallback_and_probe_errors(setup_project):
    result = invoke(setup_project, "auto-research", "--plan-only")
    assert result.returncode == 0, result.stderr
    recorded = calls(setup_project)
    plan = next(row for row in recorded if row["tool"] == "runner")
    assert "image-suite-research.json" in plan["args"][0]
    assert plan["args"][plan["args"].index("--device") + 1] == "cpu"
    assert "extremely slow" in result.stderr
    smi = Path(setup_project[2]["PATH"]) / "nvidia-smi"
    smi.write_text("#!/bin/bash\nprintf '580.65.06\\n'\n")
    smi.chmod(0o755)
    setup_project[1].unlink()
    result = invoke(setup_project, "auto-research", "--plan-only", extra_env={"FAKE_CUDA_FAIL": "10"})
    assert result.returncode == 0, result.stderr
    assert any(row["tool"] == "uv" and row["args"][0] == "sync" for row in calls(setup_project))
    setup_project[1].unlink()
    result = invoke(setup_project, "auto-research", "--plan-only", extra_env={"FAKE_CUDA_FAIL": "1"})
    assert result.returncode != 0
    assert not any(row["tool"] == "runner" for row in calls(setup_project))


def test_auto_research_rejects_bad_interval(setup_project):
    result = invoke(setup_project, "auto-research", "--recovery-interval", "0")
    assert result.returncode == 2
    assert "positive integer" in result.stderr
    assert not calls(setup_project)


def test_auto_research_old_driver_uses_cpu_and_custom_interval(setup_project):
    smi = Path(setup_project[2]["PATH"]) / "nvidia-smi"
    smi.write_text("#!/bin/bash\nprintf '510.47.03\\n'\n")
    smi.chmod(0o755)
    result = invoke(setup_project, "auto-research", "--plan-only", "--recovery-interval", "25")
    assert result.returncode == 0, result.stderr
    plan = next(row for row in calls(setup_project) if row["tool"] == "runner")
    assert plan["args"][plan["args"].index("--device") + 1] == "cpu"
    assert plan["args"][plan["args"].index("--recovery-interval") + 1] == "25"


def test_auto_research_ignores_inherited_index(setup_project):
    result = invoke(
        setup_project, "auto-research", "--plan-only",
        extra_env={"CUDA_INDEX": "https://download.pytorch.org/whl/cu130"},
    )
    assert result.returncode == 0, result.stderr
    assert "Ignoring CUDA_INDEX" in result.stderr
    plan = next(row for row in calls(setup_project) if row["tool"] == "runner")
    assert plan["args"][plan["args"].index("--device") + 1] == "cpu"
