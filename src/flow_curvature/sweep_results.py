"""Read-only aggregation for image sweeps and the results notebook."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .image_data import write_json


def load_results(root: Path) -> tuple[dict, list[dict]]:
    if (root / "suite.json").is_file():
        return load_suite_results(root)
    manifest_path = root / "sweep.json"
    if not manifest_path.exists():
        return {}, []
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported result schema: {manifest_path}")
    rows = []
    for stream_id, entry in manifest["streams"].items():
        for update, relative_path in entry.get("evaluations", {}).items():
            path = root / relative_path
            if not path.exists():
                raise FileNotFoundError(f"Manifest references missing evaluation: {path}")
            result = json.loads(path.read_text())
            for grid in manifest["config"].get("measurement_grids") or manifest["config"]["grids"]:
                for space in ("native", "pixel"):
                    metrics = result[space][str(grid)]
                    rows.append({
                        "stream_id": stream_id, "representation": entry["representation"],
                        "coupling": entry["coupling"], "width": entry["width"],
                        "depth": entry["depth"], "seed": entry["seed"], "update": int(update),
                        "grid": grid, "space": space,
                        "normalized_bending": metrics["normalized_bending"]["median"],
                        "bending_energy": metrics["bending_energy"]["median"],
                        "relative_length_excess": metrics["relative_length_excess"]["median"],
                        "validation_loss": result["validation_history"][-1]["loss"],
                        "endpoint_mmd2": result["endpoint_quality_validation"]["pixel_mmd2_unbiased"],
                        "particles": result["native_particles"] if space == "native" else len(result["decoded_particles"]),
                        "grid_status": result["grid_checks"][f"{space}_measurement"]["status"],
                        "solver_status": result["grid_checks"].get(
                            "native_solver" if space == "native" else "pixel_solver",
                            {"status": "not_checked_independently"},
                        )["status"],
                        "parameter_count": result.get("parameter_count"),
                        "solver_steps_for_quality": result.get("quality", {}).get("generation", {}).get("solver_steps"),
                        **quality_columns(result.get("quality", {})),
                        "path": str(path),
                    })
    return manifest, rows


def seed_summaries(rows: list[dict]) -> list[dict]:
    names = ("representation", "coupling", "width", "depth", "update", "grid", "space")
    if rows and "n_train" in rows[0]:
        names += ("n_train", "capacity_profile", "control")
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in names)
        groups.setdefault(key, []).append(row)
    result = []
    for key, items in groups.items():
        values = np.asarray([row["normalized_bending"] for row in items], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite seed-level bending.")
        record = dict(zip(names, key))
        record.update(
            n_training_seeds=len(items), seed_values=values.tolist(),
            mean=float(values.mean()), minimum=float(values.min()), maximum=float(values.max()),
            uncertainty_unit="trained model seed; particles are not training replications",
        )
        relative = [row.get("relative_length_excess") for row in items]
        defined = [value for value in relative if value is not None and np.isfinite(value)]
        record["relative_length_excess"] = {
            "seed_values": relative, "defined_seeds": len(defined),
            "mean": float(np.mean(defined)) if defined else None,
        }
        if len(items) >= 5:
            rng = np.random.default_rng(42)
            means = rng.choice(values, (2000, len(values)), replace=True).mean(axis=1)
            record["bootstrap_mean_interval_95"] = np.quantile(means, [0.025, 0.975]).tolist()
            record["interval_caveat"] = "Seed bootstrap; exploratory with few models."
            if len(defined) >= 5:
                means = rng.choice(defined, (2000, len(defined)), replace=True).mean(axis=1)
                record["relative_length_excess"]["bootstrap_mean_interval_95"] = np.quantile(means, [0.025, 0.975]).tolist()
        result.append(record)
    return result


def paired_differences(rows: list[dict]) -> list[dict]:
    names = ("representation", "width", "depth", "seed", "update", "grid", "space")
    if rows and "n_train" in rows[0]:
        names += ("n_train", "capacity_profile", "control")
    pairs = {}
    for row in rows:
        key = tuple(row[name] for name in names)
        pairs.setdefault(key, {})[row["coupling"]] = row["normalized_bending"]
    return [
        {
            **dict(zip(names, key)),
            "ot_minus_independent": values["ot"] - values["independent"],
        }
        for key, values in pairs.items() if set(values) == {"independent", "ot"}
    ]


def runtime_report(manifest: dict, rows: list[dict]) -> dict:
    config = manifest["config"]
    stages = {"setup": manifest.get("setup_seconds", 0) + sum(manifest.get("representation_setup_seconds", {}).values())}
    stages["training_validation_serialization"] = sum(
        entry.get("training_wall_seconds", 0) for entry in manifest["streams"].values()
    )
    stages["integration"] = stages["decoding"] = stages["diagnostics_io"] = stages["quality"] = 0.0
    assignments = 0.0
    evaluated = set()
    by_shape = []
    for stream, entry in manifest["streams"].items():
        assignments += entry.get("training_timings", {}).get("assignment_seconds", 0)
        by_shape.append({
            "stream": stream, "training_wall_seconds": entry.get("training_wall_seconds"),
            "timings": entry.get("training_timings", {}),
        })
    for row in rows:
        if row["path"] in evaluated:
            continue
        evaluated.add(row["path"])
        evaluation = json.loads(Path(row["path"]).read_text())
        timing = evaluation["timings"]
        stages["quality"] += evaluation.get("quality", {}).get("seconds", 0)
        stages["integration"] += timing["integration_seconds"]
        stages["decoding"] += timing["decode_seconds"]
        stages["diagnostics_io"] += timing["diagnostics_and_io_seconds"]
    total = sum(stages.values())
    fixed = min(total, assignments + stages["diagnostics_io"])
    scenarios = []
    # These are sensitivity assumptions, not measured A100 performance.
    for assumed_speedup in (5, 15, 30):
        scenarios.append({
            "hardware_scenario": "one NVIDIA A100 40GB; unmeasured",
            "assumed_accelerable_stage_speedup": assumed_speedup,
            "assumed_fixed_cpu_seconds": fixed,
            "estimated_seconds_for_same_work": fixed + (total - fixed) / assumed_speedup,
            "warning": "Not an A100 benchmark. Transfers, batch efficiency and storage may invalidate this assumption.",
        })
    return {
        "schema_version": 1, "measured_device": config["device"], "hardware": manifest["hardware"],
        "stage_seconds": stages, "accounted_seconds": total, "per_stream_training": by_shape,
        "coverage": {"evaluated_checkpoints": len(evaluated), "training_seeds": config["training_seeds"]},
        "cpu_warm_cache_projection": {
            "same_measured_work_seconds": total,
            "illustrative_variability_range_seconds": [total * 0.75, total * 1.5],
            "caveat": "Scenario range, not a statistical confidence interval. New shapes require fresh benchmarks.",
        } if config["device"] == "cpu" else None,
        "gpu_sensitivity_scenarios": scenarios if config["device"] == "cpu" else [],
        "gpu_measured": config["device"] == "cuda",
        "cache_policy": "Existing frozen assets; setup may include new subset encoding. Download time excluded.",
        "cuda_benchmark_instruction": "Run the same sweep config with device=cuda in a separate CUDA environment; compare stage_seconds.",
    }


def summarize_sweep(root: Path) -> dict:
    manifest, rows = load_results(root)
    if not manifest:
        raise FileNotFoundError(f"No sweep manifest in {root}")
    aggregation = {
        "schema_version": 1, "status": manifest["status"], "rows": len(rows),
        "seed_summaries": seed_summaries(rows), "paired_differences": paired_differences(rows),
    }
    write_json(root / "aggregate.json", aggregation)
    write_json(root / "runtime.json", runtime_report(manifest, rows))
    if rows:
        with (root / "measurements.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return aggregation


def plot_results(rows: list[dict], view: str = "grid", metric: str = "normalized_bending") -> Figure:
    if view not in ("grid", "training", "capacity", "seed", "data"):
        raise ValueError(f"Unknown plot view: {view}")
    if metric not in ("normalized_bending", "relative_length_excess"):
        raise ValueError("Unknown geometry plot metric.")
    representations = sorted({row["representation"] for row in rows})
    figure = Figure(figsize=(14, 4 * max(1, len(representations))))
    axes = figure.subplots(max(1, len(representations)), 2, squeeze=False)
    x_key = {"grid": "grid", "training": "update", "capacity": "width", "seed": "seed", "data": "n_train"}[view]
    for pair, representation in zip(axes, representations):
        for axis, space in zip(pair, ("native", "pixel")):
            groups = {}
            dimensions = ["coupling", "width", "depth", "seed", "update", "grid"]
            if rows and "n_train" in rows[0]:
                dimensions += ["n_train", "capacity_profile"]
            dimensions.remove(x_key)
            if view == "capacity":
                dimensions.remove("depth")
            for row in rows:
                if row["space"] == space and row["representation"] == representation:
                    key = tuple(row[name] for name in dimensions)
                    groups.setdefault(key, []).append(row)
            for key, items in groups.items():
                items.sort(key=lambda row: (row[x_key], row["depth"]))
                xs = [f'w{row["width"]}/d{row["depth"]}' if view == "capacity" else row[x_key] for row in items]
                axis.plot(xs, [np.nan if row.get(metric) is None else row[metric] for row in items], ".-", label=str(key))
            axis.set(xlabel={"grid": "RK4 / measurement steps", "training": "Training updates",
                             "capacity": "Backbone capacity", "seed": "Training seed", "data": "Training images"}[view],
                     ylabel=f"Median {metric.replace('_', ' ')}", title=f"{representation}: {space}")
            axis.set_yscale("symlog", linthresh=1e-6)
            if axis.lines:
                axis.legend(title=", ".join(dimensions), fontsize=5, title_fontsize=6, ncol=2)
    figure.tight_layout()
    return figure


def quality_columns(quality: dict) -> dict:
    generation = quality.get("generation", {})
    reconstruction = quality.get("reconstruction", {}).get("metrics", {})
    return {
        "fid": generation.get("fid"), "kid_mean": generation.get("kid_mean"),
        "kid_subset_std": generation.get("kid_subset_std"),
        "generated_samples": generation.get("generated_samples"),
        "real_samples": generation.get("real_samples"),
        "generated_pixel_variance": generation.get("continuous_pixel_variance_mean"),
        "generated_variance_ratio_to_real": generation.get("variance_ratio_to_real"),
        **{f"reconstruction_{name}": reconstruction.get(name, {}).get("mean")
           for name in ("psnr", "ssim", "ms_ssim", "lpips")},
    }


def load_suite_results(root: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((root / "suite.json").read_text())
    if manifest.get("schema_version") != 2:
        raise ValueError("Unsupported suite result schema.")
    rows = []
    for child_id, entry in manifest["children"].items():
        child_path = root / entry["path"]
        if not (child_path / "sweep.json").is_file():
            raise FileNotFoundError(f"Missing child sweep: {child_path}")
        _, child_rows = load_results(child_path)
        rows.extend({
            **row, "stream_id": f"{child_id}/{row['stream_id']}", "child": child_id,
            "n_train": entry["n_train"], "capacity_profile": entry["capacity_profile"],
            "control": entry["control"],
        } for row in child_rows)
    return manifest, rows


def representation_contrasts(rows: list[dict]) -> list[dict]:
    names = ("n_train", "capacity_profile", "control", "coupling", "seed", "update", "grid", "space")
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in names)
        groups.setdefault(key, {})[row["representation"]] = row
    result = []
    for key, items in groups.items():
        for rich in ("dinov2", "siglip2", "mae"):
            for baseline in ("sd_vae", "pixels"):
                if rich not in items or baseline not in items:
                    continue
                a, b = items[rich], items[baseline]
                effects = {}
                for metric in ("normalized_bending", "relative_length_excess", "fid", "kid_mean"):
                    effects[f"{metric}_difference"] = (
                        a[metric] - b[metric] if a.get(metric) is not None and b.get(metric) is not None else None
                    )
                result.append({
                    **dict(zip(names, key)), "rich": rich, "baseline": baseline, **effects,
                    "rich_parameters": a["parameter_count"], "baseline_parameters": b["parameter_count"],
                    "convergence_resolved": all(
                        row[status] == "two_successive_checks_passed"
                        for row in (a, b) for status in ("grid_status", "solver_status")
                    ),
                    "warning": "Matched profile labels are not proof of equal total parameters or compute.",
                })
    return result


def contrast_summaries(contrasts: list[dict]) -> list[dict]:
    names = ("n_train", "capacity_profile", "control", "coupling", "update", "grid", "space", "rich", "baseline")
    groups = {}
    for row in contrasts:
        groups.setdefault(tuple(row[name] for name in names), []).append(row)
    result = []
    for key, items in groups.items():
        record = {**dict(zip(names, key)), "n_training_seeds": len(items), "metrics": {}}
        for metric in ("normalized_bending", "relative_length_excess", "fid", "kid_mean"):
            values = [row[f"{metric}_difference"] for row in items]
            defined = [value for value in values if value is not None]
            summary = {"seed_effects": values, "mean": float(np.mean(defined)) if defined else None}
            if len(defined) >= 5:
                rng = np.random.default_rng(42)
                means = rng.choice(defined, (2000, len(defined)), replace=True).mean(axis=1)
                summary["exploratory_bootstrap_interval_95"] = np.quantile(means, [0.025, 0.975]).tolist()
            record["metrics"][metric] = summary
        result.append(record)
    return result


def quality_seed_summaries(rows: list[dict]) -> list[dict]:
    names = ("n_train", "capacity_profile", "representation", "coupling", "update", "split")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[name] for name in names), []).append(row)
    result = []
    for key, items in groups.items():
        if len({row["seed"] for row in items}) != len(items):
            raise ValueError("Duplicate trained-model seed in quality summaries.")
        record = {**dict(zip(names, key)), "n_training_seeds": len(items), "metrics": {}}
        for metric in ("fid", "kid_mean", "generated_pixel_variance"):
            values = [row.get(metric) for row in items]
            defined = [value for value in values if value is not None]
            summary = {"seed_values": values, "mean": float(np.mean(defined)) if defined else None}
            if len(defined) >= 5:
                rng = np.random.default_rng(42)
                means = rng.choice(defined, (2000, len(defined)), replace=True).mean(axis=1)
                summary["exploratory_bootstrap_interval_95"] = np.quantile(means, [0.025, 0.975]).tolist()
            record["metrics"][metric] = summary
        result.append(record)
    return result


def plot_quality_scatter(rows: list[dict]) -> Figure:
    figure = Figure(figsize=(11, 4))
    axes = figure.subplots(1, 2)
    for axis, space in zip(axes, ("native", "pixel")):
        finest = {}
        for row in rows:
            if row["space"] == space:
                key = (row["stream_id"], row["update"])
                if row["grid"] > finest.get(key, {}).get("grid", 0):
                    finest[key] = row
        for representation in sorted({row["representation"] for row in finest.values()}):
            values = [row for row in finest.values() if row["representation"] == representation and row.get("fid") is not None]
            axis.scatter([row["fid"] for row in values], [row["normalized_bending"] for row in values], label=representation)
        axis.set(xlabel="Validation FID (lower is better)", ylabel="Median normalized bending",
                 title=f"{space}: quality vs straightness")
        axis.set_yscale("symlog", linthresh=1e-6)
        if axis.collections:
            axis.legend(fontsize=7)
    figure.tight_layout()
    return figure


def summarize_suite(root: Path) -> dict:
    manifest, rows = load_suite_results(root)
    quality_rows = []
    seen = set()
    for row in rows:
        if row["path"] in seen:
            continue
        seen.add(row["path"])
        quality_rows.append({
            **{name: row[name] for name in (
                "stream_id", "representation", "coupling", "seed", "update", "n_train", "capacity_profile",
            )}, "split": "validation",
            **quality_columns(json.loads(Path(row["path"]).read_text()).get("quality", {})),
        })
    for entry in manifest.get("finalists", {}).values():
        child_manifest = json.loads((root / entry["child"] / "sweep.json").read_text())
        stream = child_manifest["streams"][entry["stream"]]
        child = manifest["children"].get(entry["child"])
        if child is None:
            raise ValueError("Finalist references a child without training provenance.")
        quality_rows.append({
            "stream_id": f"{entry['child']}/{entry['stream']}", "representation": stream["representation"],
            "coupling": stream["coupling"], "seed": stream["seed"], "update": entry["update"],
            "n_train": child["n_train"], "capacity_profile": child["capacity_profile"], "split": "test",
            **quality_columns(json.loads((root / entry["quality_path"]).read_text())),
        })
    contrasts = representation_contrasts(rows)
    result = {
        "schema_version": 2, "status": manifest["status"], "measurement_rows": len(rows),
        "seed_summaries": seed_summaries(rows), "coupling_differences": paired_differences(rows),
        "representation_contrasts": contrasts, "representation_effect_summaries": contrast_summaries(contrasts),
        "quality_seed_summaries": quality_seed_summaries(quality_rows),
        "test_status": manifest.get("test_status"),
        "interpretation": "No universal good-image threshold. Compare FID/KID, diversity, visual grids and convergence; do not rank raw native bending.",
    }
    write_json(root / "aggregate.json", result)
    for filename, values in (("measurements.csv", rows), ("quality.csv", quality_rows), ("representation_contrasts.csv", contrasts)):
        if values:
            with (root / filename).open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
    runtimes = {}
    for child_id, entry in manifest["children"].items():
        child_manifest, child_rows = load_results(root / entry["path"])
        runtimes[child_id] = runtime_report(child_manifest, child_rows)
    write_json(root / "runtime.json", {
        "schema_version": 2, "children": runtimes,
        "measured_device": manifest["config"]["device"],
        "accounted_seconds": sum(record.get("wall_seconds", 0) for record in manifest.get("execution_provenance", [])),
        "accounting_note": "Sum of recorded suite execution wall time, excluding subsequent aggregation; child stage totals use different accounting.",
        "gpu_measured": manifest["config"]["device"] == "cuda",
        "suite_executions": manifest.get("execution_provenance", []),
        "latest_reference_quality_seconds": manifest.get("quality_reference", {}).get("seconds"),
        "finalist_quality_seconds": sum(
            json.loads((root / entry["quality_path"]).read_text())["seconds"]
            for entry in manifest.get("finalists", {}).values()
        ),
    })
    if rows:
        plot_quality_scatter(rows).savefig(root / "quality_vs_bending.png", dpi=130)
        for metric in ("normalized_bending", "relative_length_excess"):
            plot_results(rows, metric=metric).savefig(root / f"{metric}.png", dpi=130)
    return result


def plot_losses(rows: list[dict]) -> Figure:
    latest = {}
    for row in rows:
        if row["update"] >= latest.get(row["stream_id"], {}).get("update", -1):
            latest[row["stream_id"]] = row
    representations = sorted({row["representation"] for row in rows})
    figure = Figure(figsize=(14, 3 * max(1, len(representations))))
    axes = figure.subplots(max(1, len(representations)), 2, squeeze=False)
    for pair, representation in zip(axes, representations):
        for axis, coupling in zip(pair, ("independent", "ot")):
            for row in latest.values():
                if row["representation"] != representation or row["coupling"] != coupling:
                    continue
                result = json.loads(Path(row["path"]).read_text())
                label = f'w{row["width"]}/d{row["depth"]}/s{row["seed"]}'
                if "n_train" in row:
                    label += f'/n{row["n_train"]}/{row["capacity_profile"]}'
                line, = axis.plot(np.arange(1, len(result["training_loss"]) + 1), result["training_loss"], label=label)
                history = result["validation_history"]
                axis.plot([value["update"] for value in history], [value["loss"] for value in history],
                          "x--", color=line.get_color(), label=f"{label} validation")
            axis.set(title=f"{representation}: {coupling}", xlabel="Training updates", ylabel="Velocity MSE")
            if axis.lines:
                axis.legend(fontsize=6, ncol=2)
    figure.tight_layout()
    return figure
