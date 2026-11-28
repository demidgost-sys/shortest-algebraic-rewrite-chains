import argparse
import json
import platform
import random
from collections import Counter
from pathlib import Path

from proof_length.algebra import MAX_LEAVES, Term, leaf_count, parse_term, render
from proof_length.evaluate import dump_json
from proof_length.oracle import STATE_LIMIT
from proof_length.pilot import _random_term

from .calibration import _start_term, component_distances, component_id
from .heldout import ROOT_LIMIT, _case
from .model_run import _atomic_json, _digest, _run_lock, _schedule


PROTOCOL = "replication-calibration-v0.1"
QUOTA = 10
STRATA = ((2, True), (2, False), (3, True), (3, False))
DATA_SEED = 20261208
ORIENTATION_SEED = 20261209
TASK_ORDER_SEED = 20261210
SLOT_SEED = 20261211
EXPOSURES = {
    "pilot-v0.1/tasks.json": "cases",
    "pilot-v0.1/examples.json": None,
    "calibration-v0.1/pool.json": "cases",
    "calibration-v0.1/tasks.json": "cases",
    "calibration-v0.1/qwen3-4b-plain/tasks.json": "cases",
    "calibration-v0.1/qwen3-4b-schema/tasks.json": "cases",
    "calibration-v0.2/one-step-controls.json": "controls",
    "calibration-v0.2/qwen3-4b-actions/tasks.json": "cases",
    "calibration-v0.3/qwen3-14b-schema/tasks.json": "cases",
    "calibration-v0.4/qwen3-14b-term-syntax/tasks.json": "cases",
    "heldout-v0.1/tasks.json": "cases",
    "heldout-v0.2/tasks.json": "cases",
    "heldout-v0.2/qwen3-14b-pattern/tasks.json": "cases",
    "confirm-d2-v0.1/tasks.json": "cases",
}
SOURCES = (
    "experiments/replication_calibration.py", "experiments/calibration.py", "experiments/heldout.py",
    "experiments/model_run.py", "proof_length/algebra.py", "proof_length/evaluate.py",
    "proof_length/oracle.py", "proof_length/pilot.py",
)


def prior_components() -> tuple[set[str], dict[str, str]]:
    excluded = set()
    provenance = {}
    for filename, field in EXPOSURES.items():
        payload = Path(filename).read_bytes()
        data = json.loads(payload)
        rows = data if field is None else data[field]
        if not rows:
            raise ValueError(f"The previous exposure dataset {filename} is empty.")
        for row in rows:
            if "component_sha256" in row:
                excluded.add(row["component_sha256"])
            else:
                names = ("start", "goal") if field is None else ("a", "b")
                for name in names:
                    excluded.add(component_id(component_distances(parse_term(row[name]))))
        provenance[filename] = _digest(payload)
    return excluded, provenance


def _sample(excluded: set[str]) -> tuple[list[dict], int, dict]:
    data_rng = random.Random(DATA_SEED)
    orientation_rng = random.Random(ORIENTATION_SEED)
    seen = set(excluded)
    counts: Counter = Counter()
    rejections: Counter = Counter()
    cases = []
    for index in range(1, ROOT_LIMIT + 1):
        start = _start_term(data_rng) if index % 2 else _random_term(data_rng, data_rng.randint(5, MAX_LEAVES))
        try:
            distances = component_distances(start)
        except OverflowError:
            rejections["component_limit"] += 1
            continue
        key = component_id(distances)
        if key in seen:
            rejections["previously_exposed" if key in excluded else "duplicate_component"] += 1
            continue
        start_size = leaf_count(start)
        goals: dict[tuple[int, bool], list[Term]] = {group: [] for group in STRATA if counts[group] < QUOTA}
        for end, distance in distances.items():
            group = (distance, leaf_count(end) == start_size)
            if group in goals:
                goals[group].append(end)
        available = [group for group, options in goals.items() if options]
        if not available:
            rejections["no_open_eligible_stratum"] += 1
            continue
        group = min(available, key=lambda item: (counts[item], item))
        end = data_rng.choice(sorted(goals[group], key=render))
        case = _case(index, start, end, group[0], key)
        if orientation_rng.getrandbits(1):
            case["a"], case["b"] = case["b"], case["a"]
            case["forward_oracle"], case["reverse_oracle"] = case["reverse_oracle"], case["forward_oracle"]
            case["leaves"].reverse()
            case["degrees"].reverse()
        case["id"] = f"rc{len(cases) + 1:03d}"
        cases.append(case)
        counts[group] += 1
        seen.add(key)
        if len(cases) == len(STRATA) * QUOTA:
            return cases, index, dict(rejections)
    raise RuntimeError(f"The fixed root-search budget did not fill the calibration quotas: {dict(counts)}.")


def prepare(output: Path) -> dict:
    excluded, prior_sources = prior_components()
    cases, examined, rejected = _sample(excluded)
    dataset = {"protocol": PROTOCOL, "calibration_only": True, "max_leaves": MAX_LEAVES, "cases": cases}
    ordered = cases.copy()
    random.Random(TASK_ORDER_SEED).shuffle(ordered)
    schedule = _schedule({**dataset, "cases": ordered}, SLOT_SEED)
    artifacts = {"tasks.json": dataset, "schedule.json": schedule}
    manifest = {
        "protocol": PROTOCOL,
        "protocol_document": "ARTICLE_REPLICATION.md",
        "purpose": "candidate_model_calibration",
        "status": "prepared_without_model_calls",
        "model_calls": 0,
        "max_leaves": MAX_LEAVES,
        "state_limit": STATE_LIMIT,
        "root_limit": ROOT_LIMIT,
        "roots_checked": examined,
        "rejections": rejected,
        "strata": [{"distance": distance, "equal_leaves": equal, "count": QUOTA} for distance, equal in STRATA],
        "cases": len(cases),
        "scheduled_slots": len(schedule),
        "seeds": {"task_generator": DATA_SEED, "orientation": ORIENTATION_SEED, "task_order": TASK_ORDER_SEED,
                  "slot_order_and_requests": SLOT_SEED},
        "excluded_component_count": len(excluded),
        "excluded_sources_sha256": prior_sources,
        "future_test_exclusion": {"artifact": "tasks.json", "field": "cases[].component_sha256", "count": len(cases)},
        "source_sha256": {name: _digest(Path(name).read_bytes()) for name in SOURCES},
        "artifacts_sha256": {name: _digest(dump_json(data).encode()) for name, data in artifacts.items()},
        "python_version": platform.python_version(),
    }
    artifacts["manifest.json"] = manifest
    with _run_lock(output):
        for name, data in artifacts.items():
            path = output / name
            if path.exists() and path.read_bytes() != dump_json(data).encode():
                raise ValueError(f"The existing calibration artifact {path} differs from the frozen output.")
        for name, data in artifacts.items():
            path = output / name
            if not path.exists():
                _atomic_json(path, data)
    return {"manifest_sha256": _digest(dump_json(manifest).encode()), **manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the fixed replication calibration without model calls.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--output", type=Path, default=Path(PROTOCOL))
    args = parser.parse_args()
    print(dump_json(prepare(args.output)), end="")


if __name__ == "__main__":
    main()
