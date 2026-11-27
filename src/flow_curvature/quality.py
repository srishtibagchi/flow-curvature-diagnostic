"""Paired reconstruction and unpaired generation quality, with explicit provenance."""

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .image_data import write_json
from .quality_assets import ASSETS, verify_assets


@dataclass(frozen=True)
class QualityConfig:
    metrics: tuple[str, ...] = ("fid", "kid", "psnr", "ssim", "ms_ssim", "lpips")
    validation_samples: int = 1000
    test_samples: int = 10000
    reconstruction_samples: int = 1000
    batch_size: int = 16
    kid_subset_size: int = 1000
    kid_subsets: int = 50
    seed: int = 789

    def __post_init__(self):
        if (
            len(set(self.metrics)) != len(self.metrics)
            or set(self.metrics) - {"fid", "kid", "psnr", "ssim", "ms_ssim", "lpips"}
            or any(type(value) is not int for value in (
                self.validation_samples, self.test_samples, self.reconstruction_samples,
                self.batch_size, self.kid_subset_size, self.kid_subsets, self.seed,
            ))
            or min(self.validation_samples, self.test_samples, self.reconstruction_samples) < 2
            or max(self.validation_samples, self.test_samples, self.reconstruction_samples) > 10000
            or min(self.batch_size, self.kid_subsets) < 1 or self.seed < 0
            or not 2 <= self.kid_subset_size <= min(self.validation_samples, self.test_samples)
        ):
            raise ValueError("Invalid quality metrics, sample counts or KID settings.")

    @classmethod
    def from_dict(cls, values: dict):
        values = dict(values)
        if "metrics" in values:
            values["metrics"] = tuple(values["metrics"])
        return cls(**values)


def quality_images(images: torch.Tensor, size: int) -> tuple[torch.Tensor, int, int]:
    if images.ndim != 4 or images.shape[1] != 3 or not torch.isfinite(images).all():
        raise ValueError("Quality images must be finite NCHW RGB tensors.")
    outside = int(((images < 0) | (images > 1)).sum())
    count = images.numel()
    rendered = images.clamp(0, 1)
    if rendered.shape[-2:] != (size, size):
        rendered = F.interpolate(rendered, (size, size), mode="bicubic", align_corners=False, antialias=True)
        rendered = rendered.clamp(0, 1)
    return rendered, outside, count


class InceptionFeatures(nn.Module):
    num_features = 2048

    def __init__(self, root: Path):
        super().__init__()
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

        self.network = FeatureExtractorInceptionV3(
            "inception-v3-compat", ["2048"],
            feature_extractor_weights_path=str(root / ASSETS["inception"]["filename"]),
        ).eval().requires_grad_(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Match torch-fidelity's uint8 input convention, without touching geometry.
        quantized = (images * 255).round().to(torch.uint8)
        return self.network(quantized)[0]


class _FeatureIdentity(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.num_features = dimension

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values


def feature_metrics(real: np.ndarray, fake: np.ndarray, config: QualityConfig) -> dict:
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    if (
        real.ndim != 2 or fake.ndim != 2 or real.shape[1] != fake.shape[1]
        or min(len(real), len(fake)) < 2
        or not np.isfinite(real).all() or not np.isfinite(fake).all()
    ):
        raise ValueError("Invalid real/generated feature matrices.")
    if "kid" in config.metrics and config.kid_subset_size > min(len(real), len(fake)):
        raise ValueError("KID subset exceeds available real/generated samples.")
    result = {}
    for name in ("fid", "kid"):
        if name not in config.metrics:
            continue
        extractor = _FeatureIdentity(real.shape[1])
        metric = (
            FrechetInceptionDistance(feature=extractor).set_dtype(torch.float64)
            if name == "fid" else KernelInceptionDistance(
                feature=extractor, subsets=config.kid_subsets, subset_size=config.kid_subset_size,
            )
        )
        for values, is_real in ((real, True), (fake, False)):
            for start in range(0, len(values), config.batch_size):
                batch = torch.from_numpy(np.array(values[start:start + config.batch_size], copy=True))
                metric.update(batch, real=is_real)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            value = metric.compute()
        if name == "fid":
            result["fid"] = float(value)
        else:
            result["kid_mean"], result["kid_subset_std"] = map(float, value)
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError("Nonfinite FID/KID estimate.")
    return {
        **result, "real_samples": len(real), "generated_samples": len(fake),
        "feature_dimension": real.shape[1],
        "sample_status": "research_sample_count" if min(len(real), len(fake)) >= 10000 else "exploratory_small_sample",
        "warning": "FID is finite-sample biased; KID subset std is not training-seed uncertainty.",
    }


class QualityEvaluator:
    def __init__(self, config: QualityConfig, root: Path, device: str = "cpu", *, extractor: nn.Module | None = None):
        self.config, self.root, self.device = config, root, torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA quality evaluation requested but unavailable.")
        required_metrics = config.metrics if extractor is None else tuple(name for name in config.metrics if name == "lpips")
        self.assets = verify_assets(root, required_metrics)
        self.extractor = extractor
        if extractor is None and set(config.metrics) & {"fid", "kid"}:
            self.extractor = InceptionFeatures(root)
        if self.extractor is not None:
            self.extractor.to(self.device).eval().requires_grad_(False)
        self.lpips = None
        if "lpips" in config.metrics:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

            previous = torch.hub.get_dir()
            try:
                torch.hub.set_dir(str(root))
                self.lpips = LearnedPerceptualImagePatchSimilarity(
                    net_type="alex", normalize=True, reduction="none",
                ).to(self.device).eval()
            finally:
                torch.hub.set_dir(previous)

    def provenance(self) -> dict:
        return {
            "config": asdict(self.config), "assets": self.assets,
            "libraries": {name: version(name) for name in ("torchmetrics", "torch-fidelity", "torchvision")},
            "generation_resolution": 32, "reconstruction_resolution": 256,
            "range": "clamp [0,1] for quality only; report original out-of-range fraction",
            "resize": "PyTorch bicubic, antialias=True, align_corners=False, clamp interpolation overshoot",
            "features": (
                "torch-fidelity Inception-v3-compat 2048; round to uint8; library Inception resize"
                if isinstance(self.extractor, InceptionFeatures)
                else f"custom extractor {type(self.extractor).__name__}; not standard Inception FID"
            ),
        }

    @torch.inference_mode()
    def extract(
        self, batches: Iterable[torch.Tensor], count: int, path: Path, identity: dict,
    ) -> tuple[np.ndarray, dict]:
        if self.extractor is None:
            raise ValueError("No feature extractor configured.")
        identity = json.loads(json.dumps({"source": identity, "quality": self.provenance()}, sort_keys=True))
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        metadata = path.with_suffix(".json")
        if metadata.is_file():
            saved = json.loads(metadata.read_text())
            if saved["identity_sha256"] != fingerprint or saved["count"] != count:
                raise ValueError("Feature cache identity mismatch.")
            features = np.load(path, mmap_mode="r", allow_pickle=False)
            if features.shape != (count, saved["dimension"]) or not np.isfinite(features).all():
                raise ValueError("Corrupt feature cache.")
            return features, saved
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npy")
        offset = outside = elements = 0
        features = None
        try:
            for images in batches:
                if offset + len(images) > count:
                    raise ValueError("Feature stream exceeded requested sample count.")
                rendered, bad, total = quality_images(images, 32)
                values = self.extractor(rendered.to(self.device)).cpu().numpy()
                if values.ndim != 2 or len(values) != len(images) or not np.isfinite(values).all():
                    raise ValueError("Feature extractor returned invalid features.")
                if features is None:
                    features = np.lib.format.open_memmap(
                        temporary, mode="w+", dtype=np.float32, shape=(count, values.shape[1]),
                    )
                features[offset:offset + len(values)] = values
                offset += len(values)
                outside += bad
                elements += total
            if offset != count or features is None:
                raise ValueError("Feature stream did not produce the requested sample count.")
            dimension = features.shape[1]
            features.flush()
            del features
            temporary.replace(path)
            saved = {
                "identity_sha256": fingerprint, "count": count, "dimension": dimension,
                "out_of_range_fraction": outside / elements,
            }
            write_json(metadata, saved)
        finally:
            temporary.unlink(missing_ok=True)
        return np.load(path, mmap_mode="r", allow_pickle=False), saved

    @torch.inference_mode()
    def reconstruction(self, representation, images: np.ndarray) -> dict:
        from torchmetrics.functional.image import (
            multiscale_structural_similarity_index_measure, structural_similarity_index_measure,
        )

        values = {name: [] for name in self.config.metrics if name not in ("fid", "kid")}
        errors, continuous_errors, exact = [], [], 0
        outside = elements = 0
        for start in range(0, len(images), self.config.batch_size):
            reference = torch.from_numpy(np.array(images[start:start + self.config.batch_size], copy=True))
            decoded = representation.decode(representation.encode(reference))
            continuous_errors.extend((decoded.double() - reference.double()).square().mean((1, 2, 3)).tolist())
            reconstructed, bad, count = quality_images(decoded, 256)
            original, _, _ = quality_images(reference, 256)
            mse = (reconstructed.double() - original.double()).square().mean((1, 2, 3))
            errors.extend(mse.tolist())
            exact += int((mse == 0).sum())
            outside += bad
            elements += count
            if "psnr" in values:
                values["psnr"].extend([float(-10 * torch.log10(item)) if item > 0 else None for item in mse])
            a, b = reconstructed.to(self.device), original.to(self.device)
            if "ssim" in values:
                values["ssim"].extend(structural_similarity_index_measure(a, b, data_range=1.0, reduction="none").cpu().tolist())
            if "ms_ssim" in values:
                values["ms_ssim"].extend(multiscale_structural_similarity_index_measure(a, b, data_range=1.0, reduction="none").cpu().tolist())
            if "lpips" in values:
                values["lpips"].extend(self.lpips(a, b).reshape(-1).cpu().tolist())
        summaries = {}
        for name, data in values.items():
            finite = [item for item in data if item is not None]
            if not np.isfinite(finite).all():
                raise FloatingPointError(f"Nonfinite reconstruction metric: {name}")
            summaries[name] = {
                "mean": float(np.mean(finite)) if finite else None,
                "median": float(np.median(finite)) if finite else None,
                "per_image": data,
            }
        return {
            "metrics": summaries, "mse": errors, "continuous_mse": continuous_errors, "exact_reconstruction_count": exact,
            "psnr_exact_convention": "Exact reconstruction is +infinity, encoded as null with explicit count.",
            "samples": len(images), "out_of_range_fraction": outside / elements,
            "pairing": "decode(encode(real image)) versus the same real image; not generation quality",
        }
