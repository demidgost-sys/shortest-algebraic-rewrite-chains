import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance

from proof_length.evaluate import dump_json, evaluate
from proof_length.pilot import BANDS

from .model_run import _digest


BOOTSTRAP_SEED = 20261201
BOOTSTRAP_DRAWS = 5_000
TARGET_HALFWIDTH = 0.05


def _read_run(directory: Path) -> tuple[dict, dict, dict]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["run_status"] != "complete":
        raise ValueError("Paired analysis requires a complete run.")
    checked = {}
    for name in ("tasks.json", "attempts.jsonl", "results.json"):
        payload = (directory / name).read_bytes()
        if _digest(payload) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"{directory / name} differs from the run manifest.")
        checked[name] = payload
    dataset = json.loads(checked["tasks.json"])
    rows = [json.loads(line) for line in checked["attempts.jsonl"].splitlines()]
    result = evaluate(dataset, rows)
    if dump_json(result).encode() != checked["results.json"]:
        raise ValueError("The saved scores do not match the logged responses.")
    return dataset, result, manifest


def _grouped(dataset: dict, result: dict) -> dict[tuple[int, int, bool], list[dict]]:
    components = {task["component_sha256"] for task in dataset["cases"]}
    if len(components) != len(dataset["cases"]):
        raise ValueError("This stratified analysis expects one pair per component.")
    by_id = {row["id"]: row["best_excess_by_block"] for row in result["tasks"]}
    groups: dict[tuple[int, int, bool], list[dict]] = defaultdict(list)
    for task in dataset["cases"]:
        lo, hi = next(band for band in BANDS if band[0] <= task["minimum"] <= band[1])
        equal = task["leaves"][0] == task["leaves"][1]
        groups[lo, hi, equal].append(by_id[task["id"]])
    return dict(groups)


def _rate(excesses: list[int | None], threshold: int | None) -> float:
    return mean(
        excess is not None and (threshold is None or excess <= threshold)
        for excess in excesses
    )


def _calibration(dataset: dict, results: dict) -> dict:
    grouped = _grouped(dataset, results)
    comparisons = results["two_attempt"]
    fixed = max(
        ("forward_repeat", "reverse_repeat"),
        key=lambda arm: comparisons[arm]["optimal"],
    )
    samples = [
        [_rate(row["mixed"], 0) - _rate(row["random_repeat"], 0) for row in group]
        for group in grouped.values()
    ]
    size = sum(map(len, samples))
    variance_estimate = None
    if all(len(group) >= 2 for group in samples):
        variance_estimate = sum(len(group) * variance(group) for group in samples) / size
    suggested = None
    if variance_estimate is not None and variance_estimate > 0:
        suggested = math.ceil(1.96**2 * variance_estimate / TARGET_HALFWIDTH**2)
    return {
        "strong_fixed_baseline": fixed,
        "calibration_components": size,
        "within_strata_variance": variance_estimate,
        "normal_approx_sample_size": suggested,
        "target_halfwidth": TARGET_HALFWIDTH,
    }


def _percentile(sorted_values: list[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower = int(position)
    fraction = position - lower
    return sorted_values[lower] + fraction * (sorted_values[lower + 1] - sorted_values[lower])


def controlled_compare(heldout: Path, calibration: Path) -> dict:
    dataset, results, manifest = _read_run(heldout)
    cal_data, cal_result, cal_manifest = _read_run(calibration)
    matching = ("request_config", "fixed_options", "server_version")
    if manifest["model"]["digest"] != cal_manifest["model"]["digest"] or any(
        manifest[key] != cal_manifest[key] for key in matching
    ):
        raise ValueError("The held-out run and its calibration must use the same model and settings.")
    heldout_components = {case["component_sha256"] for case in dataset["cases"]}
    if heldout_components.intersection(case["component_sha256"] for case in cal_data["cases"]):
        raise ValueError("Held-out components overlap the calibration.")
    grouped = _grouped(dataset, results)
    cal_info = _calibration(cal_data, cal_result)
    fixed = cal_info["strong_fixed_baseline"]
    endpoints = {"valid": None, "optimal": 0, "within_one": 1, "within_two": 2}
    comparisons = {name: {} for name in endpoints}
    for name, threshold in endpoints.items():
        for baseline in ("random_repeat", fixed):
            effects = [
                [_rate(row["mixed"], threshold) - _rate(row[baseline], threshold) for row in group]
                for group in grouped.values()
            ]
            rng = random.Random(BOOTSTRAP_SEED)
            n = sum(map(len, effects))
            draws = sorted(
                sum(sum(rng.choices(group, k=len(group))) for group in effects) / n
                for _ in range(BOOTSTRAP_DRAWS)
            )
            comparisons[name][f"mixed_minus_{baseline}"] = {
                "estimate": sum(map(sum, effects)) / n,
                "interval_95": [_percentile(draws, p) for p in (0.025, 0.975)],
            }
    return {
        **cal_info,
        "heldout_components": len(heldout_components),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "paired_differences": comparisons,
        "heldout_rates": results["two_attempt"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan or analyze paired outcomes with fixed directions and strata.")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--heldout", type=Path)
    args = parser.parse_args()
    if args.heldout is None:
        data, result, _ = _read_run(args.calibration)
        output = _calibration(data, result)
    else:
        output = controlled_compare(args.heldout, args.calibration)
    print(dump_json(output), end="")


if __name__ == "__main__":
    main()
