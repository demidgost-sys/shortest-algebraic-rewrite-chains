"""Prepare the local GPT-OSS distance-three pilot without querying a model."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from proof_length.algebra import MAX_LEAVES, check_chain, leaf_count, neighbors, parse_term, render
from proof_length.evaluate import SLOTS, dump_json
from proof_length.pilot import _random_term

from .calibration import _start_term, component_distances, component_id
from .confirm_gpt_oss_d2_design import _excluded, load as load_distance_two
from .heldout import ROOT_LIMIT, _case
from .model_run import _digest, _prompts
from .replication_pilot_design import _schedule, _validate, _write_new
from .replication_pilot_run import PROJECT


PILOT = "replication-gpt-oss-d3-pilot-v0.1"
DISTANCE_TWO = "confirm-gpt-oss-d2-v0.1-amendment-1"
QUOTA_PER_STRATUM = 24
SEEDS = {"tasks": 20261291, "task_order": 20261292, "slot_order": 20261293, "requests": 20261294}


def _sample(excluded: set[str]) -> tuple[list[dict], int]:
    rng = Random(SEEDS["tasks"])
    counts = Counter()
    seen = set(excluded)
    cases = []
    for index in range(1, ROOT_LIMIT + 1):
        source = _start_term(rng) if index % 2 else _random_term(rng, rng.randint(5, MAX_LEAVES))
        try:
            distances = component_distances(source)
        except OverflowError:
            continue
        component = component_id(distances)
        if component in seen:
            continue
        source_size = leaf_count(source)
        eligible = {
            equal: [end for end, distance in distances.items()
                    if distance == 3 and (leaf_count(end) == source_size) == equal]
            for equal in (False, True) if counts[equal] < QUOTA_PER_STRATUM
        }
        groups = [equal for equal, targets in eligible.items() if targets]
        if not groups:
            continue
        group = min(groups, key=lambda equal: (counts[equal], equal))
        target = rng.choice(sorted(eligible[group], key=render))
        case = _case(index, source, target, 3, component)
        case["id"] = f"g3{len(cases) + 1:03d}"
        cases.append(case)
        counts[group] += 1
        seen.add(component)
        if counts == {False: QUOTA_PER_STRATUM, True: QUOTA_PER_STRATUM}:
            return cases, index
    raise ValueError(f"The bounded generator filled these distance-three quotas: {dict(counts)}.")


def _verify_distances(cases: list[dict]) -> int:
    shortcuts_outside_cap = 0
    for case in cases:
        a, b = (parse_term(case[side]) for side in ("a", "b"))
        one_step_a = set(neighbors(a, max_leaves=2 * leaf_count(a)))
        one_step_b = set(neighbors(b, max_leaves=2 * leaf_count(b)))
        common = one_step_a & one_step_b
        if a == b or b in one_step_a or any(leaf_count(term) <= MAX_LEAVES for term in common):
            raise ValueError(f"The distance-three case {case['id']} has a shorter path inside the task graph.")
        for name, start, target in (("forward_oracle", a, b), ("reverse_oracle", b, a)):
            chain = [parse_term(term) for term in case[name]["chain"]]
            if len(check_chain(chain, start, target)) != 3:
                raise ValueError(f"The distance-three case {case['id']} has an invalid certificate.")
        shortcuts_outside_cap += bool(common)
    return shortcuts_outside_cap


def _frozen() -> tuple[dict[str, bytes], dict]:
    base = PROJECT / DISTANCE_TWO
    previous, previous_sha, earlier_tasks, _ = load_distance_two(base)
    excluded, exposure_hashes = _excluded()
    excluded.update(case["component_sha256"] for case in earlier_tasks["cases"])
    exposure_hashes[f"{DISTANCE_TWO}/tasks.json"] = previous["artifacts_sha256"]["tasks.json"]
    cases, roots_checked = _sample(excluded)
    if excluded & {case["component_sha256"] for case in cases}:
        raise ValueError("The pilot overlaps an exposed component.")
    dataset = {"protocol": PILOT, "max_leaves": MAX_LEAVES, "cases": cases}
    slot_count = len(cases) * len(SLOTS)
    request_seeds = Random(SEEDS["requests"]).sample(range(2**31), slot_count)
    schedule = _schedule(cases, SLOTS, Random(SEEDS["task_order"]), Random(SEEDS["slot_order"]), request_seeds)
    _prompts(dataset, schedule)
    artifacts = {
        "tasks.json": dump_json(dataset).encode(),
        "schedule.json": dump_json(schedule).encode(),
    }
    inherited_settings = ("model", "endpoint", "server_version", "request_config", "fixed_options",
                          "request_timeout_seconds")
    design = {
        "protocol": PILOT, "purpose": "distance_three_feasibility",
        "design_source_sha256": _digest(Path(__file__).read_bytes()),
        "profile_source": f"{DISTANCE_TWO}/prereg.json", "profile_source_sha256": previous_sha,
        **{key: previous[key] for key in inherited_settings},
        "distance": 3, "task_count": len(cases), "slot_count": slot_count, "max_requests_per_policy": 2,
        "recommended_active_budget_seconds": 3600, "generation_seeds": SEEDS, "roots_checked": roots_checked,
        "strata": {"equal_leaves": QUOTA_PER_STRATUM, "unequal_leaves": QUOTA_PER_STRATUM},
        "excluded_components": len(excluded), "excluded_sources_sha256": exposure_hashes,
        "certificates_checked": 2 * len(cases), "two_step_shortcuts_outside_leaf_cap": _verify_distances(cases),
        "primary_feasibility_measure": "tasks_with_at_least_one_shortest_chain_among_four_slots",
        "artifacts_sha256": {name: _digest(data) for name, data in artifacts.items()},
    }
    return {**artifacts, "design.json": dump_json(design).encode()}, design


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    args = parser.parse_args()
    if Path.cwd().resolve() != PROJECT:
        parser.error("Run from the project root.")
    folder = PROJECT / PILOT
    artifacts, design = _frozen()
    if args.action == "prepare":
        folder.mkdir(exist_ok=True)
    for name, payload in artifacts.items():
        path = folder / name
        if args.action == "prepare":
            _write_new(path, payload)
        else:
            _validate(path, payload)
    keys = ("task_count", "slot_count", "strata", "excluded_components", "roots_checked",
            "certificates_checked", "two_step_shortcuts_outside_leaf_cap")
    print(dump_json({"design_sha256": _digest(artifacts["design.json"]), **{key: design[key] for key in keys}}), end="")


if __name__ == "__main__":
    main()
