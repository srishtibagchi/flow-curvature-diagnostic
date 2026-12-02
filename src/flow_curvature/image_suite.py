"""JSON-driven image research suites. Planning is the default; runs are offline."""

import argparse
from dataclasses import asdict, dataclass, field, replace
import gc
import hashlib
import json
from pathlib import Path
import re
import platform
import resource
import time

import numpy as np
import torch

from .dit import DiTConfig, TinyDiT, as_image_velocity
from .image_data import CIFAR_MD5, image_tensor, write_json
from .image_experiment import (
    ImageConfig, download_assets, download_manifest, resource_preflight, save_image_grid,
)
from .image_sweeps import SweepConfig, compatible_config, directory_bytes, run_sweep, work_plan
from .integration import integrate_endpoint
from .quality import QualityConfig, QualityEvaluator, feature_metrics
from .quality_assets import asset_manifest, setup_assets
from .representations import NAMES, SPECS, load_representation


@dataclass(frozen=True)
class CapacityProfile:
    name: str
    width: int
    depth: int
    heads: int = 4
    learning_rate: float = 1e-3
    batch_size: int = 8
    overrides: dict[str, dict] = field(default_factory=dict)
    control: str = "shared_backbone_not_matched_total_compute"

    def architecture(self, representation: str) -> dict:
        values = {
            "width": self.width, "depth": self.depth, "heads": self.heads,
            "learning_rate": self.learning_rate, "batch_size": self.batch_size,
        }
        values.update(self.overrides.get(representation, {}))
        return values

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.name) or not self.control:
            raise ValueError("Capacity profile needs a safe name and explicit control label.")
        if set(self.overrides) - set(NAMES):
            raise ValueError("Unknown representation in capacity overrides.")
        for name in NAMES:
            values = self.architecture(name)
            if set(values) != {"width", "depth", "heads", "learning_rate", "batch_size"}:
                raise ValueError("Unknown capacity override field.")
            if any(type(values[key]) is not int for key in ("width", "depth", "heads", "batch_size")):
                raise ValueError("Capacity dimensions and batch size must be integers.")
            DiTConfig((3, 256, 256), 16, **values)


@dataclass(frozen=True)
class SuiteConfig:
    schema_version: int = 2
    label: str = "smoke"
    representations: tuple[str, ...] = ("pixels",)
    couplings: tuple[str, ...] = ("independent", "ot")
    training_sizes: tuple[int, ...] = (4,)
    training_seeds: tuple[int, ...] = (42,)
    checkpoints: tuple[int, ...] = (1, 2)
    capacities: tuple[CapacityProfile, ...] = (CapacityProfile("small", 8, 1, heads=2, batch_size=2),)
    solver_grids: tuple[int, ...] = (2, 4, 8)
    measurement_grids: tuple[int, ...] = (2, 4, 8)
    n_validation: int = 8
    n_trajectories: int = 2
    n_decoded_trajectories: int = 1
    dataset_seed: int = 42
    noise_seed: int = 123
    validation_seed: int = 456
    device: str = "cpu"
    threads: int = 2
    disk_budget_gb: float = 20
    relative_tolerance: float = 0.05
    absolute_tolerance: float = 1e-6
    quality: QualityConfig = QualityConfig(
        validation_samples=8, test_samples=8, reconstruction_samples=4,
        batch_size=2, kid_subset_size=4, kid_subsets=5,
    )

    def __post_init__(self):
        if self.schema_version != 2 or not re.fullmatch(r"[A-Za-z0-9_-]+", self.label):
            raise ValueError("Suite requires schema_version=2 and a safe label.")
        if (
            not self.representations or not self.couplings
            or any(type(value) is not int for value in (
                *self.training_seeds, *self.checkpoints, *self.solver_grids, *self.measurement_grids,
                self.n_validation, self.n_trajectories, self.n_decoded_trajectories,
                self.dataset_seed, self.noise_seed, self.validation_seed, self.threads,
            ))
        ):
            raise ValueError("Suite axes must be nonempty and counts/seeds/grids must be integers.")
        if (
            not self.training_sizes or tuple(sorted(set(self.training_sizes))) != self.training_sizes
            or any(type(size) is not int for size in self.training_sizes)
            or min(self.training_sizes) < 2 or max(self.training_sizes) + self.n_validation > 50000
            or self.n_validation < max(self.quality.validation_samples, self.quality.reconstruction_samples)
            or self.quality.reconstruction_samples > self.quality.test_samples
            or not self.capacities or len({profile.name for profile in self.capacities}) != len(self.capacities)
        ):
            raise ValueError("Invalid training sizes, fixed holdout sizes or capacity profiles.")
        for _, config, _ in self.children():
            # Child validation enforces seeds, grids, representations and resource settings.
            if config.n_validation != self.n_validation:
                raise ValueError("Inconsistent holdout size.")

    @classmethod
    def from_dict(cls, values: dict):
        values = dict(values)
        for key in (
            "representations", "couplings", "training_sizes", "training_seeds",
            "checkpoints", "solver_grids", "measurement_grids",
        ):
            if key in values:
                values[key] = tuple(values[key])
        if "capacities" in values:
            values["capacities"] = tuple(CapacityProfile(**item) for item in values["capacities"])
        if "quality" in values:
            values["quality"] = QualityConfig.from_dict(values["quality"])
        return cls(**values)

    def children(self):
        for size in self.training_sizes:
            for profile in self.capacities:
                for name in self.representations:
                    architecture = profile.architecture(name)
                    child = SweepConfig(
                        dataset_seed=self.dataset_seed, noise_seed=self.noise_seed,
                        validation_seed=self.validation_seed, training_seeds=self.training_seeds,
                        checkpoints=self.checkpoints, capacities=((architecture["width"], architecture["depth"]),),
                        grids=self.solver_grids, measurement_grids=self.measurement_grids,
                        representations=(name,), couplings=self.couplings, n_train=size,
                        n_validation=self.n_validation, n_eval=self.n_trajectories,
                        n_decode=self.n_decoded_trajectories, device=self.device, threads=self.threads,
                        disk_budget_gb=self.disk_budget_gb, relative_tolerance=self.relative_tolerance,
                        absolute_tolerance=self.absolute_tolerance, decoded_solver_checks=True,
                        heads=architecture["heads"], learning_rate=architecture["learning_rate"],
                        batch_size=architecture["batch_size"],
                    )
                    yield f"n{size}-{profile.name}-{name}", child, profile


def suite_plan(config: SuiteConfig, root: Path, cache: Path) -> dict:
    children = []
    retained_outputs = checkpoints_bytes = model_ram = recovery_bytes = 0
    pixel_dimension = 3 * 256**2
    dimensions = {**{s.name: int(np.prod(s.shape)) for s in SPECS}, "pixels": pixel_dimension}
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        for child_id, child, profile in config.children():
            name = child.representations[0]
            spec = next((s for s in SPECS if s.name == name), None)
            shape, patch = (spec.shape, spec.patch_size) if spec else ((3, 256, 256), 16)
            width, depth = child.capacities[0]
            model = TinyDiT(DiTConfig(shape, patch, width=width, depth=depth, heads=child.heads))
            parameters = sum(p.numel() for p in model.parameters())
            plan = work_plan(child)
            children.append({
                "id": child_id, "control": profile.control, "parameters": parameters,
                "patch_features": shape[0] * patch**2, "width": width, **plan,
            })
            count = plan["evaluated_checkpoints"]
            retained_outputs += count * (
                (config.solver_grids[-1] + 1) * (
                    config.n_trajectories * dimensions[name] + 2 * config.n_decoded_trajectories * pixel_dimension
                ) * 4 + config.quality.validation_samples * 2048 * 4 + 5_000_000
            )
            checkpoints_bytes += count * parameters * 12
            model_ram = max(model_ram, parameters * 16)
            recovery_bytes = max(recovery_bytes, parameters * 12 * 3)
    streams = sum(child["training_streams"] for child in children)
    checkpoints = sum(child["evaluated_checkpoints"] for child in children)
    rendered_cache = (max(config.training_sizes) + config.n_validation + config.quality.test_samples) * (pixel_dimension + 3 * 32**2) * 4
    latent_cache = sum(
        (sum(config.training_sizes) + config.n_validation) * dimensions[name] * 4
        for name in config.representations
    )
    weights = sum(size for spec in SPECS if spec.name in config.representations for _, size in spec.files)
    quality_weights = asset_manifest(cache / "quality", config.quality.metrics)["download_bytes"]
    final_features = streams * config.quality.test_samples * 2048 * 4
    output_reserve = retained_outputs + checkpoints_bytes + final_features + recovery_bytes
    cache_reserve = rendered_cache + latent_cache + weights + quality_weights
    split_identity = data_identity(config)
    split_digest = hashlib.sha256(json.dumps(split_identity, sort_keys=True).encode()).hexdigest()[:20]
    present_cache = directory_bytes(cache / f"suite-splits-{split_digest}")
    for name in config.representations:
        spec = next((asdict(s) for s in SPECS if s.name == name), {"name": name})
        for split, counts in (("train", config.training_sizes), ("validation", (config.n_validation,))):
            for count in counts:
                latent_identity = {"split": split, "dataset": split_identity, "count": count, "representation": spec}
                digest = hashlib.sha256(json.dumps(latent_identity, sort_keys=True).encode()).hexdigest()[:20]
                present_cache += directory_bytes(cache / "sweep-latents" / digest)
    image_manifest = download_manifest(
        ImageConfig(representations=config.representations, disk_budget_gb=config.disk_budget_gb), cache / "models",
    )
    present_cache += sum(item["bytes"] for item in image_manifest["models"] if item["cached"])
    for asset in asset_manifest(cache / "quality", config.quality.metrics)["assets"].values():
        path = Path(asset["path"])
        if path.is_file() and path.stat().st_size == asset["bytes"]:
            present_cache += asset["bytes"]
    reserve = max(0, output_reserve - directory_bytes(root)) + max(0, cache_reserve - present_cache)
    used = directory_bytes(root) + directory_bytes(cache)
    available = resource_preflight(root)
    particle_workspace = (config.solver_grids[-1] + 1) * max(dimensions[name] for name in config.representations) * 24
    minimum_ram = (
        model_ram + particle_workspace + 512 * 1024**2
        + (4 * 1024**3 if any(name != "pixels" for name in config.representations) else 0)
    )
    return {
        "schema_version": 2, "config": asdict(config), "children": children,
        "training_streams": streams, "evaluated_checkpoints": checkpoints,
        "total_training_updates": sum(child["total_training_updates"] for child in children),
        "validation_generated_images": checkpoints * config.quality.validation_samples,
        "finalist_generated_images_per_selected_checkpoint": config.quality.test_samples,
        "resources": {
            "retained_bytes": used, "conservative_additional_reserved_bytes": reserve,
            "planned_output_bytes": output_reserve, "planned_cache_bytes": cache_reserve,
            "minimum_ram_bytes": minimum_ram, **available,
            "fits_disk_budget": used + reserve <= config.disk_budget_gb * 1e9,
            "fits_free_disk": reserve <= available["free_disk_bytes"],
            "fits_ram": available["available_ram_bytes"] is not None and minimum_ram <= available["available_ram_bytes"],
            "note": "Conservative reservation includes test features for every stream; no test evaluation without selection.",
        },
        "control_warning": "Shared widths/updates are not matched total parameters or measured compute.",
    }


def suite_guard(config: SuiteConfig, root: Path, cache: Path) -> dict:
    plan = suite_plan(config, root, cache)
    resources = plan["resources"]
    if not resources["fits_disk_budget"] or not resources["fits_free_disk"]:
        raise OSError(f"Suite does not fit disk limits: {resources}")
    if not resources["fits_ram"]:
        raise MemoryError(f"Suite does not fit available RAM: {resources}")
    return plan


def data_identity(config: SuiteConfig) -> dict:
    return {
        "dataset": "CIFAR-10", "archive_md5": CIFAR_MD5, "seed": config.dataset_seed,
        "max_train": max(config.training_sizes), "validation": config.n_validation,
        "test": config.quality.test_samples, "render": "PIL RGB bicubic 256; original RGB 32",
    }


def prepare_suite_data(config: SuiteConfig, cache: Path, *, include_test: bool = False) -> tuple[dict, dict]:
    from torchvision.datasets import CIFAR10

    identity = data_identity(config)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    directory = cache / f"suite-splits-{digest}"
    directory.mkdir(parents=True, exist_ok=True)
    rng, test_rng = [np.random.default_rng(seed) for seed in np.random.SeedSequence(config.dataset_seed).spawn(2)]
    selected = rng.permutation(50000)[:identity["max_train"] + config.n_validation]
    indices = {
        "validation": selected[:config.n_validation].tolist(),
        "train": selected[config.n_validation:].tolist(),
        "test": test_rng.choice(10000, config.quality.test_samples, replace=False).tolist(),
    }
    metadata = {"split_identity": identity, "indices": indices}
    metadata_path = directory / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Suite split cache identity mismatch.")
    splits = ("train", "validation", "test") if include_test else ("train", "validation")
    datasets = {"train": CIFAR10(cache / "raw", train=True, download=False)}
    if include_test:
        datasets["test"] = CIFAR10(cache / "raw", train=False, download=False)
    arrays = {}
    for split in splits:
        for size, suffix in ((256, ""), (32, "_native")):
            destination = directory / f"{split}{suffix}.npy"
            shape = (len(indices[split]), 3, size, size)
            if not destination.is_file():
                temporary = destination.with_suffix(".tmp.npy")
                images = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
                dataset = datasets["test" if split == "test" else "train"]
                for index, source_index in enumerate(indices[split]):
                    images[index] = image_tensor(dataset[source_index][0], size)[0].numpy()
                images.flush()
                del images
                temporary.replace(destination)
            arrays[f"{split}{suffix}"] = np.load(destination, mmap_mode="r", allow_pickle=False)
            if arrays[f"{split}{suffix}"].shape != shape:
                raise ValueError("Suite image cache shape mismatch.")
    write_json(metadata_path, metadata)
    return arrays, metadata


def batches(images: np.ndarray, count: int, batch_size: int):
    if len(images) < count:
        raise ValueError("Insufficient real quality samples.")
    for start in range(0, count, batch_size):
        yield torch.from_numpy(np.array(images[start:min(count, start + batch_size)], copy=True))


def model_digest(state: dict) -> str:
    digest = hashlib.sha256()
    for key, tensor in state["model"].items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def reference_quality(config: SuiteConfig, evaluator: QualityEvaluator, images: dict, metadata: dict, root: Path, cache: Path) -> dict:
    before = time.perf_counter()
    count = min(config.quality.validation_samples, len(images["train"]), len(images["validation"]))
    reference_config = replace(config.quality, kid_subset_size=min(config.quality.kid_subset_size, count))
    result = {
        "samples_per_split": count, "splits": "disjoint train versus validation; no test data",
        "real_pixel_variance_mean": pixel_variance(images["validation"], config.quality.validation_samples, config.quality.batch_size),
    }
    if set(config.quality.metrics) & {"fid", "kid"}:
        features = []
        for split in ("train", "validation"):
            identity = {"reference": True, "dataset": metadata, "split": split, "count": count}
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
            values, _ = evaluator.extract(
                batches(images[f"{split}_native"], count, config.quality.batch_size), count,
                cache / "quality-features" / f"reference-{digest}.npy", identity,
            )
            features.append(values)
        result["real_vs_real"] = feature_metrics(*features, reference_config)
        result["kid_subset_size"] = reference_config.kid_subset_size
    result["seconds"] = time.perf_counter() - before
    write_json(root / "quality-reference.json", result)
    return result


def pixel_variance(images: np.ndarray, count: int, batch_size: int) -> float:
    total = np.zeros(images.shape[1:], dtype=np.float64)
    squared = np.zeros_like(total)
    for batch in batches(images, count, batch_size):
        values = batch.numpy().astype(np.float64)
        total += values.sum(axis=0)
        squared += np.square(values).sum(axis=0)
    return float(np.maximum(squared / count - np.square(total / count), 0).mean())


def evaluate_quality(
    state: dict, transform, representation, evaluator: QualityEvaluator,
    config: SuiteConfig, images: dict, metadata: dict, directory: Path, cache: Path, split: str,
    representation_name: str,
    reference_variance: float | None = None,
) -> dict:
    before = time.perf_counter()
    quality = config.quality
    count = quality.validation_samples if split == "validation" else quality.test_samples
    model = TinyDiT(DiTConfig(**state["config"])).to(config.device).eval()
    model.load_state_dict(state["model"])
    velocity = as_image_velocity(model)
    noise = np.random.default_rng(np.random.SeedSequence([quality.seed, 0 if split == "validation" else 1]))
    times = np.linspace(0, 1, config.solver_grids[-1] + 1)
    total = squared = None
    generated_count = 0
    examples = []
    outside = elements = 0

    def generated_batches():
        nonlocal total, squared, generated_count, outside, elements
        for start in range(0, count, quality.batch_size):
            size = min(quality.batch_size, count - start)
            initial = noise.standard_normal((size, *representation.shape), dtype=np.float32)
            endpoint = integrate_endpoint(velocity, initial.reshape(size, -1), times)
            native = transform.invert(endpoint.reshape(size, *representation.shape))
            decoded = representation.decode(torch.from_numpy(native))
            if not torch.isfinite(decoded).all():
                raise FloatingPointError("Nonfinite generated endpoints.")
            values = decoded.numpy().astype(np.float64)
            if total is None:
                total = np.zeros(values.shape[1:], dtype=np.float64)
                squared = np.zeros_like(total)
            total += values.sum(axis=0)
            squared += np.square(values).sum(axis=0)
            outside += int(((values < 0) | (values > 1)).sum())
            elements += values.size
            generated_count += size
            if len(examples) < 16:
                examples.extend(decoded[:16 - len(examples)].numpy())
            yield decoded

    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "split": split, "dataset": metadata, "count": count,
        "indices": metadata["indices"][split][:count],
    }
    generation = {}
    if set(quality.metrics) & {"fid", "kid"}:
        real_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        real, _ = evaluator.extract(
            batches(images[f"{split}_native"], count, quality.batch_size), count,
            cache / "quality-features" / f"real-{real_key}.npy", identity,
        )
        fake_path = directory / "generated-features.npy"
        # A completed quality report is resumed as a unit, not a partly consumed generator.
        if fake_path.with_suffix(".json").exists():
            fake_path.with_suffix(".json").unlink()
        fake, feature_record = evaluator.extract(
            generated_batches(), count, fake_path,
            {"model": model_digest(state), "seed": quality.seed, "split": split, "solver_grids": config.solver_grids},
        )
        generation = feature_metrics(real, fake, quality)
        generation["feature_out_of_range_fraction"] = feature_record["out_of_range_fraction"]
    else:
        for _ in generated_batches():
            pass
        generation.update(generated_samples=count, real_samples=count, feature_metrics="not_requested")
    if generated_count != count:
        raise ValueError("Quality generation produced the wrong number of images.")
    variance = np.maximum(squared / count - np.square(total / count), 0)
    generation.update(
        continuous_pixel_variance_mean=float(variance.mean()),
        out_of_range_fraction=outside / elements,
        solver_steps=config.solver_grids[-1],
        variance_ratio_to_real=(
            float(variance.mean()) / reference_variance if reference_variance is not None and reference_variance > 0 else None
        ),
        warning="FID/KID, diversity and visual grids assess generation; reconstruction metrics do not.",
    )
    save_image_grid(np.stack(examples), directory / "generated.png")
    save_image_grid(images[split][:16], directory / "real.png")
    reconstruction_key = hashlib.sha256(json.dumps({
        **identity, "representation": next(
            (asdict(spec) for spec in SPECS if spec.name == representation_name),
            {"name": representation_name, "shape": representation.shape},
        ), "quality": evaluator.provenance(),
        "reconstruction_count": quality.reconstruction_samples,
    }, sort_keys=True).encode()).hexdigest()[:20]
    reconstruction_path = cache / "quality-reconstructions" / f"{reconstruction_key}.json"
    if reconstruction_path.is_file():
        reconstruction = json.loads(reconstruction_path.read_text())
    else:
        reconstruction_path.parent.mkdir(parents=True, exist_ok=True)
        reconstruction = evaluator.reconstruction(representation, images[split][:quality.reconstruction_samples])
        write_json(reconstruction_path, reconstruction)
    reference = torch.from_numpy(np.array(images[split][:min(16, quality.reconstruction_samples)], copy=True))
    save_image_grid(representation.decode(representation.encode(reference)).numpy(), directory / "reconstructions.png")
    result = {
        "split": split, "generation": generation, "reconstruction": reconstruction,
        "model_sha256": model_digest(state), "completed_updates": state["completed_updates"],
        "provenance": evaluator.provenance(), "seconds": time.perf_counter() - before,
    }
    write_json(directory / "quality.json", result)
    return result


def finalist_entries(config: SuiteConfig, selection: dict | None) -> list[dict]:
    if selection is None:
        return []
    if (
        selection.get("schema_version") != 2 or not selection.get("reason")
        or not isinstance(selection.get("finalists"), list) or not selection["finalists"]
    ):
        raise ValueError("Finalist selection needs schema_version=2, reason and nonempty finalists.")
    allowed = {}
    for child_id, child, _ in config.children():
        width, depth = child.capacities[0]
        for seed in child.training_seeds:
            for coupling in child.couplings:
                stream = f"{child.representations[0]}-{coupling}-w{width}-d{depth}-s{seed}"
                for update in child.checkpoints:
                    allowed[(child_id, stream, update)] = {
                        "child": child_id, "stream": stream, "update": update,
                    }
    result = []
    for entry in selection["finalists"]:
        if set(entry) != {"child", "stream", "update"}:
            raise ValueError("Finalists require exact child, stream and update fields.")
        key = (entry["child"], entry["stream"], entry["update"])
        if key not in allowed or entry in result:
            raise ValueError(f"Unknown or duplicate finalist: {entry}")
        result.append(allowed[key])
    return result


def run_suite(
    config: SuiteConfig, root: Path, cache: Path, phase: str = "all", selection: dict | None = None,
    *, image_data: tuple[dict, dict] | None = None, evaluator: QualityEvaluator | None = None,
    recovery_interval: int | None = None, allow_device_change: bool = False,
) -> dict:
    from .sweep_results import summarize_suite

    if phase not in ("all", "train", "evaluate", "finalists", "aggregate"):
        raise ValueError("Unknown suite execution phase.")
    finalists = finalist_entries(config, selection)
    if phase == "aggregate":
        return summarize_suite(root)
    if phase == "finalists" and not finalists:
        raise ValueError("Finalist evaluation requires an explicit selection JSON.")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use a CUDA PyTorch environment.")
    before = time.perf_counter()
    torch.set_num_threads(config.threads)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "suite.json"
    identity = json.loads(json.dumps(asdict(config)))
    manifest = json.loads(path.read_text()) if path.is_file() else {
        "schema_version": 2, "config": identity, "children": {}, "finalists": {},
    }
    if not compatible_config(manifest["config"], identity, allow_device_change):
        raise ValueError("Suite config mismatch; use a new output directory.")
    manifest["work_plan"] = suite_guard(config, root, cache)
    manifest["status"] = "in_progress"
    manifest.pop("current_child", None)
    manifest.setdefault("execution_provenance", []).append({
        "phase": phase, "python": platform.python_version(), "torch": torch.__version__,
        "device": config.device, "precision": "float32 model; float64 RK4/geometry/FID",
        "source_sha256": {source.name: hashlib.sha256(source.read_bytes()).hexdigest() for source in Path(__file__).parent.glob("*.py")},
    })
    manifest.pop("error", None)
    manifest["test_status"] = "reserved_without_selection" if not finalists else "selected_finalists_only"
    write_json(path, manifest)
    try:
        include_test = bool(finalists) and phase in ("all", "finalists")
        if phase != "train":
            evaluator = evaluator or QualityEvaluator(config.quality, cache / "quality", config.device)
            manifest["quality_provenance"] = evaluator.provenance()
        images, metadata = (
            prepare_suite_data(config, cache, include_test=include_test) if image_data is None else image_data
        )
        manifest["dataset"] = metadata
        if phase in ("all", "evaluate"):
            manifest["quality_reference"] = reference_quality(config, evaluator, images, metadata, root, cache)
        if include_test:
            manifest["test_real_pixel_variance_mean"] = pixel_variance(
                images["test"], config.quality.test_samples, config.quality.batch_size,
            )
        children = {child_id: (child, profile) for child_id, child, profile in config.children()}
        for child_id, (child, profile) in children.items():
            name = child.representations[0]
            if phase in ("all", "train", "evaluate"):
                manifest["current_child"] = child_id
                manifest["children"][child_id] = {
                    "path": child_id, "status": "running", "n_train": child.n_train,
                    "capacity_profile": profile.name, "control": profile.control,
                }
                write_json(path, manifest)
                subset = {
                    "train": images["train"][:child.n_train], "validation": images["validation"],
                    "test": images.get("test", np.empty((0, 3, 256, 256), dtype=np.float32)),
                }

                def validation_quality(state, transform, representation, directory):
                    return evaluate_quality(
                        state, transform, representation, evaluator, config,
                        images, metadata, directory / "quality-validation", cache, "validation", name,
                        manifest["quality_reference"]["real_pixel_variance_mean"],
                    )

                result = run_sweep(
                    child, root / child_id, cache, phase if phase != "all" else "all",
                    image_data=(subset, metadata),
                    quality_callback=validation_quality if phase != "train" else None,
                    recovery_interval=recovery_interval, allow_device_change=allow_device_change,
                )
                manifest["children"][child_id] = {
                    "path": child_id, "status": result["status"], "n_train": child.n_train,
                    "capacity_profile": profile.name, "control": profile.control,
                }
                write_json(path, manifest)
            selected = [entry for entry in finalists if entry["child"] == child_id]
            if selected and include_test:
                representation = load_representation(name, cache / "models", device=config.device)
                for entry in selected:
                    checkpoint = root / child_id / entry["stream"] / "checkpoints" / f"step-{entry['update']}.pt"
                    if not checkpoint.is_file():
                        raise FileNotFoundError(f"Missing selected checkpoint: {checkpoint}")
                    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
                    if state["completed_updates"] != entry["update"]:
                        raise ValueError("Finalist checkpoint update does not match selected identity.")
                    from .image_data import ScalarTransform
                    transform = ScalarTransform(**state["identity"]["transform"])
                    destination = root / child_id / entry["stream"] / f"test-{entry['update']}"
                    saved = destination / "quality.json"
                    if saved.is_file():
                        quality_result = json.loads(saved.read_text())
                        if quality_result["model_sha256"] != model_digest(state):
                            raise ValueError("Frozen finalist weights changed after evaluation.")
                    else:
                        quality_result = evaluate_quality(
                            state, transform, representation, evaluator, config,
                            images, metadata, destination, cache, "test", name,
                            manifest["test_real_pixel_variance_mean"],
                        )
                    key = f"{child_id}/{entry['stream']}/step-{entry['update']}"
                    manifest["finalists"][key] = {
                        **entry, "quality_path": str(saved.relative_to(root)), "model_sha256": model_digest(state),
                    }
                    manifest["selection"] = selection
                    write_json(path, manifest)
                del representation
            gc.collect()
        manifest["status"] = (
            "complete" if manifest["children"] and all(
                entry["status"] == "complete" for entry in manifest["children"].values()
            ) and len(manifest["children"]) == len(children) else "trained_not_evaluated"
        )
        if manifest["finalists"]:
            manifest["test_status"] = "explicit_finalists_evaluated"
        manifest.pop("current_child", None)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        if "current_child" in manifest:
            manifest["children"][manifest["current_child"]]["status"] = "failed"
        raise
    finally:
        manifest["execution_provenance"][-1]["wall_seconds"] = time.perf_counter() - before
        manifest["execution_provenance"][-1]["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        write_json(path, manifest)
    summarize_suite(root)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/image-suite"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override the configured execution device.")
    parser.add_argument("--recovery-interval", type=int, help="Save a recovery snapshot every N updates.")
    parser.add_argument("--allow-device-change", action="store_true", help="Allow resuming on a different device type.")
    parser.add_argument("--phase", choices=(
        "plan", "asset-manifest", "download-assets", "train", "evaluate", "finalists", "aggregate", "all",
    ), default="plan")
    args = parser.parse_args()
    config = SuiteConfig.from_dict(json.loads(args.config.read_text()))
    if args.recovery_interval is not None and args.recovery_interval < 1:
        parser.error("--recovery-interval must be positive")
    if args.device:
        config = replace(config, device=args.device)
    if args.phase == "plan":
        print(json.dumps(suite_plan(config, args.output_dir, args.cache_dir), indent=2))
    elif args.phase in ("asset-manifest", "download-assets"):
        image_config = ImageConfig(representations=config.representations, disk_budget_gb=config.disk_budget_gb)
        print(json.dumps({
            "representations_and_dataset": download_manifest(image_config, args.cache_dir / "models"),
            "quality": asset_manifest(args.cache_dir / "quality", config.quality.metrics),
        }, indent=2))
        if args.phase == "download-assets":
            payload = download_manifest(image_config, args.cache_dir / "models")
            missing = sum(item["bytes"] for item in payload["models"] if not item["cached"])
            missing += payload["dataset"]["bytes"] + asset_manifest(args.cache_dir / "quality", config.quality.metrics)["download_bytes"]
            if directory_bytes(args.cache_dir) + missing > config.disk_budget_gb * 1e9:
                raise OSError("Asset setup exceeds cumulative cache/disk budget.")
            resource_preflight(args.cache_dir, missing)
            download_assets(args.cache_dir, image_config, approved=True)
            setup_assets(args.cache_dir / "quality", config.quality.metrics)
    else:
        selection = json.loads(args.selection.read_text()) if args.selection else None
        run_suite(
            config, args.output_dir, args.cache_dir, args.phase, selection,
            recovery_interval=args.recovery_interval, allow_device_change=args.allow_device_change,
        )


if __name__ == "__main__":
    main()
