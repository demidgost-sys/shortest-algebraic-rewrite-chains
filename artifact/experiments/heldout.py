import argparse
import json
import random
from collections import Counter
from pathlib import Path

from proof_length.algebra import MAX_LEAVES, Term, leaf_count, neighbors, render
from proof_length.evaluate import dump_json
from proof_length.oracle import STATE_LIMIT, shortest_chain
from proof_length.pilot import BANDS, _certificate, _random_term

from .calibration import _start_term, component_distances, component_id
from .model_run import _digest


DATASET_SEED = 20261130
ROOT_LIMIT = 2_048
STRATA = tuple((lo, hi, equal) for lo, hi in BANDS for equal in (True, False))


def _target_groups(
    start: Term, distances: dict[Term, int], counts: Counter, quota: int,
) -> dict[tuple[int, int, bool], list[Term]]:
    start_size = leaf_count(start)
    choices = {}
    for lo, hi, equal in STRATA:
        group = (lo, hi, equal)
        if counts[group] < quota:
            goals = [
                end for end, length in distances.items()
                if lo <= length <= hi and (leaf_count(end) == start_size) == equal
            ]
            if goals:
                choices[group] = goals
    return choices


def _case(index: int, source: Term, target: Term, distance: int, component: str) -> dict:
    a, b = sorted((source, target), key=lambda term: (leaf_count(term), render(term)))
    forward = shortest_chain(a, b, MAX_LEAVES, STATE_LIMIT)
    reverse = shortest_chain(b, a, MAX_LEAVES, STATE_LIMIT)
    if (forward.distance, reverse.distance) != (distance, distance):
        raise RuntimeError("Reference distances disagree with the complete component search.")
    return {
        "source": "independent_component",
        "candidate_number": index,
        "component_sha256": component,
        "a": render(a),
        "b": render(b),
        "minimum": distance,
        "leaves": [leaf_count(a), leaf_count(b)],
        "degrees": [len(neighbors(a)), len(neighbors(b))],
        "forward_oracle": _certificate(forward, a, b, MAX_LEAVES),
        "reverse_oracle": _certificate(reverse, b, a, MAX_LEAVES),
    }


def prepare(pool: Path, controls: Path, output: Path, quota: int, seed: int = DATASET_SEED) -> dict:
    if quota < 1:
        raise ValueError("Expected a positive per-stratum quota.")
    pool_data, controls_data = pool.read_bytes(), controls.read_bytes()
    excluded = {row["component_sha256"] for row in json.loads(pool_data)["cases"]}
    excluded.update(row["component_sha256"] for row in json.loads(controls_data)["controls"])
    initial_components = len(excluded)
    if initial_components == 0:
        raise ValueError("Expected pinned calibration and control components to exclude.")

    rng = random.Random(seed)
    seen = set(excluded)
    counts: Counter = Counter()
    rejections: Counter = Counter()
    cases: dict[tuple[int, int, bool], list[dict]] = {group: [] for group in STRATA}
    for index in range(1, ROOT_LIMIT + 1):
        source = _start_term(rng) if index % 2 else _random_term(rng, rng.randint(5, MAX_LEAVES))
        try:
            distances = component_distances(source)
        except OverflowError:
            rejections["component_limit"] += 1
            continue
        fingerprint = component_id(distances)
        if fingerprint in seen:
            reason = "previously_exposed" if fingerprint in excluded else "duplicate_component"
            rejections[reason] += 1
            continue

        choices = _target_groups(source, distances, counts, quota)
        if not choices:
            rejections["no_open_eligible_stratum"] += 1
            continue
        seen.add(fingerprint)
        group = min(choices, key=lambda item: (counts[item], item))
        goal = rng.choice(sorted(choices[group], key=render))
        cases[group].append(_case(index, source, goal, distances[goal], fingerprint))
        counts[group] += 1
        if sum(counts.values()) == len(STRATA) * quota:
            break

    rows = []
    for group in STRATA:
        for case in cases[group]:
            case["id"] = f"h{len(rows) + 1:03d}"
            rows.append(case)
    dataset = {
        "protocol": "v0.1-independent-components",
        "max_leaves": MAX_LEAVES,
        "task_generator_seed": seed,
        "roots_checked": index,
        "state_limit": STATE_LIMIT,
        "rejections": dict(rejections),
        "excluded_component_count": initial_components,
        "excluded_sources_sha256": {"calibration_pool": _digest(pool_data), "one_step_controls": _digest(controls_data)},
        "strata": [
            {"distance_band": [lo, hi], "equal_leaves": equal, "count": counts[lo, hi, equal], "quota": quota}
            for lo, hi, equal in STRATA
        ],
        "cases": rows,
    }
    output.mkdir(parents=True)
    (output / "tasks.json").write_bytes(dump_json(dataset).encode())
    return {
        "tasks": len(rows), "strata": dataset["strata"], "roots_checked": index,
        "excluded_components": initial_components, "rejections": dict(rejections),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fresh pairs from disjoint components before inference.")
    parser.add_argument("--pool", type=Path, default=Path("calibration-v0.1/pool.json"))
    parser.add_argument("--controls", type=Path, default=Path("calibration-v0.2/one-step-controls.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quota", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    args = parser.parse_args()
    print(dump_json(prepare(args.pool, args.controls, args.output, args.quota, args.seed)), end="")


if __name__ == "__main__":
    main()
