"""Explicit metric-weight setup; experiment-time verification is offline."""

import hashlib
from importlib.metadata import version
from pathlib import Path
import json
from urllib.request import urlopen

from .image_data import write_json


ASSETS = {
    "inception": {
        "filename": "weights-inception-2015-12-05-6726825d.pth",
        "url": "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth",
        "bytes": 95628359,
        "license": "Review torch-fidelity and original TensorFlow Inception weight terms.",
    },
    "alexnet": {
        "filename": "alexnet-owt-7be5be79.pth",
        "url": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        "bytes": 244408911,
        "license": "Review torchvision and original AlexNet weight terms.",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundled_lpips() -> Path:
    import torchmetrics

    path = Path(torchmetrics.__file__).parent / "functional/image/lpips_models/alex.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Missing bundled LPIPS distance weights: {path}")
    return path


def required_assets(metrics: tuple[str, ...]) -> set[str]:
    required = set()
    if set(metrics) & {"fid", "kid"}:
        required.add("inception")
    if "lpips" in metrics:
        required.add("alexnet")
    return required


def asset_manifest(root: Path, metrics: tuple[str, ...] = ("fid", "kid", "lpips")) -> dict:
    required = required_assets(metrics)
    return {
        "assets": {
            name: {**spec, "path": str(root / spec["filename"])}
            for name, spec in ASSETS.items() if name in required
        },
        "download_bytes": sum(spec["bytes"] for name, spec in ASSETS.items() if name in required),
        "lpips_distance_weights": "Bundled in pinned torchmetrics wheel; verified and hashed during setup.",
        "trust": "Downloaded files are size-checked and their SHA256 is recorded; this is not publisher signature verification.",
    }


def setup_assets(root: Path, metrics: tuple[str, ...] = ("fid", "kid", "lpips")) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    record = {"schema_version": 1, "assets": {}}
    for name, spec in ASSETS.items():
        if name not in required_assets(metrics):
            continue
        destination = root / spec["filename"]
        if not destination.exists():
            temporary = destination.with_suffix(".download")
            try:
                with urlopen(spec["url"], timeout=120) as response, temporary.open("wb") as output:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(chunk)
                if temporary.stat().st_size != spec["bytes"]:
                    raise ValueError(f"Wrong metric asset size: {name}")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        if destination.stat().st_size != spec["bytes"]:
            raise ValueError(f"Wrong metric asset size: {destination}")
        digest = sha256(destination)
        if name == "alexnet" and not digest.startswith("7be5be79"):
            raise ValueError("AlexNet publisher hash prefix does not match.")
        record["assets"][name] = {**spec, "sha256": digest}
    if "lpips" in metrics:
        record["lpips_distance_sha256"] = sha256(bundled_lpips())
    record["torchmetrics"] = version("torchmetrics")
    if "lpips" in metrics:
        checkpoints = root / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        alexnet = checkpoints / ASSETS["alexnet"]["filename"]
        if not alexnet.exists():
            alexnet.hardlink_to(root / ASSETS["alexnet"]["filename"])
        if sha256(alexnet) != record["assets"]["alexnet"]["sha256"]:
            raise ValueError("Torchvision AlexNet cache conflicts with approved asset.")
    write_json(root / "assets.json", record)
    return record


def verify_assets(root: Path, metrics: tuple[str, ...]) -> dict:
    required = required_assets(metrics)
    if not required:
        return {}
    manifest = root / "assets.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing metric assets in {root}; run scripts/run_image_suite.sh CONFIG download-assets first."
        )
    record = json.loads(manifest.read_text())
    for name in required:
        spec = ASSETS[name]
        path = root / spec["filename"]
        if (
            not path.is_file() or path.stat().st_size != spec["bytes"]
            or record.get("assets", {}).get(name, {}).get("sha256") != sha256(path)
        ):
            raise ValueError(f"Missing/corrupt metric asset: {path}; rerun explicit asset setup.")
    if "lpips" in metrics and record.get("lpips_distance_sha256") != sha256(bundled_lpips()):
        raise ValueError("Bundled LPIPS weights changed; rerun explicit asset setup.")
    if "lpips" in metrics:
        path = root / "checkpoints" / ASSETS["alexnet"]["filename"]
        if not path.is_file() or sha256(path) != record["assets"]["alexnet"]["sha256"]:
            raise ValueError("Missing/corrupt torchvision AlexNet cache; rerun explicit asset setup.")
    return record
