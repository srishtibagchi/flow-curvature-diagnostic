from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("torchmetrics")
pytest.importorskip("torch_fidelity")

from flow_curvature.image_suite import (
    CapacityProfile, SuiteConfig, finalist_entries, prepare_suite_data, run_suite, suite_plan,
)
from flow_curvature.integration import integrate, integrate_endpoint
from flow_curvature.quality import QualityConfig, QualityEvaluator, feature_metrics, quality_images
from flow_curvature.quality_assets import verify_assets
from flow_curvature.representations import Pixels
from flow_curvature.sweep_results import load_results, representation_contrasts


@pytest.fixture(autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


class FixtureFeatures(torch.nn.Module):
    num_features = 3

    def forward(self, images):
        return images.mean((2, 3))


def small_quality():
    return QualityConfig(
        metrics=("fid", "kid", "psnr", "ssim", "ms_ssim"), validation_samples=2,
        test_samples=2, reconstruction_samples=2, batch_size=2,
        kid_subset_size=2, kid_subsets=3,
    )


def test_suite_grid_expansion_and_invalid_configs(tmp_path):
    config = SuiteConfig(
        training_sizes=(2, 4), training_seeds=(42, 43), couplings=("ot",),
        capacities=(CapacityProfile("small", 8, 1, heads=2), CapacityProfile("wide", 16, 2)),
        n_validation=2, quality=small_quality(),
    )
    plan = suite_plan(config, tmp_path / "outputs", tmp_path / "cache")
    assert len(plan["children"]) == 4
    assert plan["training_streams"] == 8
    assert plan["evaluated_checkpoints"] == 16
    assert plan["total_training_updates"] == 16
    assert plan["validation_generated_images"] == 32
    for values in (
        {"representations": []}, {"couplings": ["invalid"]}, {"training_sizes": [4, 2]},
        {"solver_grids": [2, 3, 8]}, {"n_trajectories": 2.5},
    ):
        with pytest.raises(ValueError):
            SuiteConfig.from_dict(values)
    with pytest.raises(ValueError, match="override"):
        CapacityProfile("bad", 8, 1, overrides={"pixels": {"mystery": 4}})
    with pytest.raises(ValueError, match="KID"):
        replace(small_quality(), kid_subset_size=3)


def test_split_sizes_are_nested_validation_fixed_and_test_reserved(tmp_path, monkeypatch):
    from PIL import Image

    opened = []

    class FixtureCIFAR:
        def __init__(self, root, train, download):
            assert download is False
            opened.append(train)

        def __getitem__(self, index):
            return Image.fromarray(np.full((32, 32, 3), index % 255, dtype=np.uint8)), 0

    monkeypatch.setattr("torchvision.datasets.CIFAR10", FixtureCIFAR)
    config = SuiteConfig(training_sizes=(2, 4), n_validation=2, quality=small_quality())
    first, metadata = prepare_suite_data(config, tmp_path)
    assert opened == [True]
    assert "test" not in first
    assert len(first["train"]) == 4
    assert not set(metadata["indices"]["train"]) & set(metadata["indices"]["validation"])
    smaller, small_metadata = prepare_suite_data(replace(config, training_sizes=(2,)), tmp_path)
    np.testing.assert_array_equal(first["train"][:2], smaller["train"])
    np.testing.assert_array_equal(first["validation"], smaller["validation"])
    assert metadata["indices"]["validation"] == small_metadata["indices"]["validation"]
    final, repeated_metadata = prepare_suite_data(config, tmp_path, include_test=True)
    assert repeated_metadata == metadata
    assert len(final["test_native"]) == 2
    assert opened[-1] is False


def test_streaming_rk4_and_quality_transform_preserve_geometry_input():
    times = np.linspace(0, 1, 17)
    initial = np.array([[1.0, 2.0], [3.0, 4.0]])
    velocity = lambda t, x: x * (1 + t)
    np.testing.assert_array_equal(integrate_endpoint(velocity, initial, times), integrate(velocity, initial, times)[-1])
    images = torch.full((2, 3, 256, 256), 1.5)
    original = images.clone()
    rendered, outside, count = quality_images(images, 32)
    assert rendered.shape == (2, 3, 32, 32)
    assert rendered.max() == 1
    assert outside == count
    torch.testing.assert_close(images, original, rtol=0, atol=0)


def test_feature_quality_reconstruction_and_offline_cache(tmp_path, monkeypatch):
    rng = np.random.default_rng(12)
    real = rng.normal(size=(20, 3)).astype(np.float32)
    config = replace(small_quality(), validation_samples=20, test_samples=20, kid_subset_size=10)
    identical = feature_metrics(real, real.copy(), config)
    shifted = feature_metrics(real, real + 2, config)
    assert abs(identical["fid"]) < 1e-10
    assert shifted["fid"] > 10
    assert feature_metrics(real, real + 2, config) == shifted
    with pytest.raises(ValueError, match="subset"):
        feature_metrics(real[:2], real[:2], config)
    evaluator = QualityEvaluator(config, tmp_path, extractor=FixtureFeatures())
    images = rng.random((2, 3, 256, 256), dtype=np.float32)
    reconstruction = evaluator.reconstruction(Pixels(256), images)
    assert reconstruction["exact_reconstruction_count"] == 2
    assert reconstruction["metrics"]["psnr"]["per_image"] == [None, None]
    assert reconstruction["metrics"]["ssim"]["mean"] == pytest.approx(1)
    assert reconstruction["metrics"]["ms_ssim"]["mean"] == pytest.approx(1)
    features, _ = evaluator.extract([torch.from_numpy(images)], 2, tmp_path / "features.npy", {"split": "validation"})
    restored, _ = evaluator.extract([], 2, tmp_path / "features.npy", {"split": "validation"})
    np.testing.assert_array_equal(features, restored)
    with pytest.raises(ValueError, match="identity"):
        evaluator.extract([], 2, tmp_path / "features.npy", {"split": "test"})
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: pytest.fail("Unexpected network access"))
    with pytest.raises(FileNotFoundError, match="download-assets"):
        verify_assets(tmp_path / "missing", ("fid", "lpips"))
    with pytest.raises(FileNotFoundError, match="download-assets"):
        QualityEvaluator(config, tmp_path / "missing")


def test_offline_suite_resume_outputs_and_explicit_finalists(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    images = {key: rng.random((2, 3, 16, 16), dtype=np.float32) for key in ("train", "validation", "test")}
    images.update({f"{key}_native": value for key, value in list(images.items())})
    metadata = {"split_identity": {"fixture": True}, "indices": {"train": [0, 1], "validation": [2, 3], "test": [0, 1]}}
    monkeypatch.setattr("flow_curvature.image_sweeps.load_representation", lambda *args, **kwargs: Pixels(16))
    monkeypatch.setattr("flow_curvature.image_suite.load_representation", lambda *args, **kwargs: Pixels(16))
    config = SuiteConfig(training_sizes=(2,), n_validation=2, quality=small_quality())
    evaluator = QualityEvaluator(config.quality, tmp_path / "assets", extractor=FixtureFeatures())
    root, cache = tmp_path / "run", tmp_path / "cache"
    result = run_suite(config, root, cache, image_data=(images, metadata), evaluator=evaluator)
    assert result["status"] == "complete"
    assert result["test_status"] == "reserved_without_selection"
    assert not result["finalists"]
    manifest, rows = load_results(root)
    assert len(rows) == 2 * 2 * 3 * 2
    assert all(row["relative_length_excess"] is not None and row["normalized_bending"] >= 0 for row in rows)
    assert all(row["fid"] is not None for row in rows)
    evaluation = root / "n2-small-pixels/pixels-ot-w8-d1-s42/evaluation-2/summary.json"
    saved = json.loads(evaluation.read_text())
    assert saved["pixel_solver_status"] != "not_checked_independently"
    assert (root / "quality.csv").is_file()
    notebook = json.loads((Path(__file__).parents[1] / "notebooks/02_image_sweeps.ipynb").read_text())
    namespace = {
        "manifest": manifest, "rows": rows, "RESULT_ROOT": root, "json": json,
        "display": lambda *args: None, "Markdown": lambda text: text,
    }
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and (
            "counts = {}" in source or "runtime_path = RESULT_ROOT" in source
        ):
            exec(source, namespace)
    snapshot = root / "n2-small-pixels/pixels-ot-w8-d1-s42/checkpoints/step-2.pt"
    modified = snapshot.stat().st_mtime_ns
    run_suite(config, root, cache, image_data=(images, metadata), evaluator=evaluator)
    assert snapshot.stat().st_mtime_ns == modified
    suite_path = root / "suite.json"
    saved_suite = json.loads(suite_path.read_text())
    saved_suite["config"]["device"] = "cuda"
    suite_path.write_text(json.dumps(saved_suite))
    for sweep_path in root.glob("*/sweep.json"):
        saved_sweep = json.loads(sweep_path.read_text())
        saved_sweep["config"]["device"] = "cuda"
        sweep_path.write_text(json.dumps(saved_sweep))
    with pytest.raises(ValueError, match="mismatch"):
        run_suite(config, root, cache, image_data=(images, metadata), evaluator=evaluator)
    resumed = run_suite(
        config, root, cache, image_data=(images, metadata), evaluator=evaluator, allow_device_change=True,
    )
    assert resumed["config"]["device"] == "cuda"
    assert resumed["execution_provenance"][-1]["device"] == "cpu"
    selected = {
        "schema_version": 2, "reason": "Fixture selection from validation only",
        "finalists": [{"child": "n2-small-pixels", "stream": "pixels-ot-w8-d1-s42", "update": 2}],
    }
    final = run_suite(
        config, root, cache, "finalists", selected, image_data=(images, metadata), evaluator=evaluator,
        allow_device_change=True,
    )
    assert final["test_status"] == "explicit_finalists_evaluated"
    assert len(final["finalists"]) == 1
    quality = json.loads((root / "n2-small-pixels/pixels-ot-w8-d1-s42/test-2/quality.json").read_text())
    assert quality["split"] == "test"
    assert quality["model_sha256"] == saved["quality"]["model_sha256"]
    with pytest.raises(ValueError, match="explicit"):
        run_suite(config, root, cache, "finalists")
    with pytest.raises(ValueError, match="Unknown"):
        finalist_entries(config, {**selected, "finalists": [{**selected["finalists"][0], "update": 3}]})
    with pytest.raises(ValueError, match="mismatch"):
        run_suite(
            replace(config, training_sizes=(3,)), root, cache, image_data=(images, metadata),
            evaluator=evaluator, allow_device_change=True,
        )


def test_representation_effects_do_not_pool_data_or_capacity_profiles():
    base = dict(
        n_train=1000, capacity_profile="wide", control="shared", coupling="ot", seed=42,
        update=1000, grid=128, space="pixel", parameter_count=100,
        grid_status="two_successive_checks_passed", solver_status="two_successive_checks_passed",
        relative_length_excess=0.2, normalized_bending=2.0, fid=10.0, kid_mean=0.01,
    )
    rich = {**base, "representation": "dinov2", "normalized_bending": 1.0, "relative_length_excess": 0.1}
    baseline = {**base, "representation": "pixels"}
    rows = [rich, baseline, {**baseline, "n_train": 10000}, {**baseline, "capacity_profile": "small"}]
    effects = representation_contrasts(rows)
    assert len(effects) == 1
    assert effects[0]["normalized_bending_difference"] == -1
    assert effects[0]["relative_length_excess_difference"] == pytest.approx(-0.1)
