import argparse
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from proof_length.algebra import MAX_LEAVES, Term, leaf_count, parse_term, render
from proof_length.evaluate import FORWARD_PAIR, SLOTS, dump_json, prompt_hash
from proof_length.oracle import STATE_LIMIT, shortest_chain
from proof_length.pilot import _certificate, _random_term

from .calibration import _start_term, component_distances, component_id
from .model_run import _digest
from .replication_calibration import PROTOCOL as CALIBRATION, prior_components


PROTOCOL = "replication-pilot-v0.1"
STRATA = ((2, True), (2, False), (3, True), (3, False))
QUOTA = 12
ROOT_LIMIT = 12_000
PREVIOUS_COUNT = 480
CALIBRATION_COUNT = 40
DATA_SEED = 20261231
ORIENTATION_SEED = 20261232
TASK_ORDER_SEED = 20261233
SLOT_ORDER_SEED = 20261234
REQUEST_SEED = 20261235
SMOKE_SEED = 20261236
SMOKE_SLOTS = ("F1", "R1")
SOURCES = (
    "REPLICATION_PILOT.md",
    "experiments/replication_pilot_design.py",
    "experiments/replication_calibration.py",
    "experiments/calibration.py",
    "experiments/model_run.py",
    "proof_length/algebra.py",
    "proof_length/evaluate.py",
    "proof_length/oracle.py",
    "proof_length/pilot.py",
)


def _group(case: dict) -> tuple[int, bool]:
    first, second = case["leaves"]
    return case["minimum"], first == second


def _case(identifier: str, a: Term, b: Term, minimum: int, component: str) -> dict:
    forward = shortest_chain(a, b, MAX_LEAVES, STATE_LIMIT)
    reverse = shortest_chain(b, a, MAX_LEAVES, STATE_LIMIT)
    if any(result.status != "exact" or result.distance != minimum for result in (forward, reverse)):
        raise ValueError(f"Exact reference distances disagree for {identifier}.")
    return {
        "id": identifier,
        "a": render(a),
        "b": render(b),
        "minimum": minimum,
        "leaves": [leaf_count(a), leaf_count(b)],
        "component_sha256": component,
        "forward_oracle": _certificate(forward, a, b, MAX_LEAVES),
        "reverse_oracle": _certificate(reverse, b, a, MAX_LEAVES),
    }


def _exclusions() -> tuple[set[str], list[dict], dict[str, str]]:
    previous, sources = prior_components()
    if len(previous) != PREVIOUS_COUNT:
        raise ValueError(f"Expected {PREVIOUS_COUNT} previously exposed components, found {len(previous)}.")
    calibration_dir = Path(CALIBRATION)
    tasks_path = calibration_dir / "tasks.json"
    manifest_path = calibration_dir / "manifest.json"
    tasks_bytes = tasks_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["artifacts_sha256"]["tasks.json"] != _digest(tasks_bytes):
        raise ValueError("The independent calibration does not match its frozen manifest.")
    calibration_cases = json.loads(tasks_bytes)["cases"]
    calibration = {row["component_sha256"] for row in calibration_cases}
    if (
        len(calibration_cases) != CALIBRATION_COUNT
        or len(calibration) != CALIBRATION_COUNT
        or calibration & previous
        or Counter(map(_group, calibration_cases))
        != {group: CALIBRATION_COUNT // len(STRATA) for group in STRATA}
    ):
        raise ValueError("Expected 40 separate calibration components balanced across four strata.")
    return previous | calibration, calibration_cases, {
        **sources,
        tasks_path.as_posix(): _digest(tasks_bytes),
        manifest_path.as_posix(): _digest(manifest_bytes),
    }


def _sample(excluded: set[str]) -> tuple[list[dict], int, dict[str, int]]:
    rng = random.Random(DATA_SEED)
    counts: Counter = Counter()
    rejected: Counter = Counter()
    seen = set(excluded)
    selected = []
    for index in range(1, ROOT_LIMIT + 1):
        start = _start_term(rng) if index % 2 else _random_term(rng, rng.randint(5, MAX_LEAVES))
        try:
            distances = component_distances(start)
        except OverflowError:
            rejected["component_limit"] += 1
            continue
        key = component_id(distances)
        if key in seen:
            reason = "previously_exposed" if key in excluded else "duplicate_component"
            rejected[reason] += 1
            continue
        start_size = leaf_count(start)
        goals = {group: [] for group in STRATA if counts[group] < QUOTA}
        for end, distance in distances.items():
            group = (distance, leaf_count(end) == start_size)
            if group in goals:
                goals[group].append(end)
        available = [group for group, candidates in goals.items() if candidates]
        if not available:
            rejected["no_open_eligible_stratum"] += 1
            continue
        group = min(available, key=lambda candidate: (counts[candidate], candidate))
        end = rng.choice(sorted(goals[group], key=render))
        selected.append((start, end, group[0], key))
        counts[group] += 1
        seen.add(key)
        if len(selected) == len(STRATA) * QUOTA:
            break
    else:
        raise RuntimeError(f"The root-search budget did not fill the four test strata: {dict(counts)}.")

    # Select all unordered pairs before making any decision about the prompt orientation.
    orientation = random.Random(ORIENTATION_SEED)
    cases = []
    for number, (start, end, distance, component) in enumerate(selected, 1):
        pair = sorted((start, end), key=lambda term: (leaf_count(term), render(term)))
        a, b = pair if orientation.getrandbits(1) == 0 else pair[::-1]
        cases.append(_case(f"rp{number:03d}", a, b, distance, component))
    return cases, index, dict(rejected)


def _schedule(
    cases: list[dict],
    slots: tuple[str, ...],
    order_rng: random.Random,
    slot_rng: random.Random,
    seeds: list[int],
) -> list[dict]:
    ordered = cases.copy()
    order_rng.shuffle(ordered)
    requests = iter(seeds)
    schedule = []
    for case in ordered:
        a, b = parse_term(case["a"]), parse_term(case["b"])
        block = list(slots)
        slot_rng.shuffle(block)
        for slot in block:
            start, goal = (a, b) if slot in FORWARD_PAIR else (b, a)
            schedule.append({
                "task_id": case["id"],
                "slot": slot,
                "seed": next(requests),
                "prompt_sha256": prompt_hash(start, goal),
            })
    return schedule


def _smoke(calibration: list[dict], test_seeds: set[int]) -> dict:
    rng = random.Random(SMOKE_SEED)
    cases = []
    for group in STRATA:
        candidates = sorted(
            (case for case in calibration if _group(case) == group),
            key=lambda case: case["id"],
        )
        old = rng.choice(candidates)
        a, b = parse_term(old["a"]), parse_term(old["b"])
        component = component_id(component_distances(a))
        if component != old["component_sha256"]:
            raise ValueError(f"Calibration component mismatch for {old['id']}.")
        cases.append(_case(old["id"], a, b, old["minimum"], component))
    size = len(cases) * len(SMOKE_SLOTS)
    candidates = rng.sample(range(2**31), len(test_seeds) + size)
    seeds = [seed for seed in candidates if seed not in test_seeds][:size]
    return {"cases": cases, "schedule": _schedule(cases, SMOKE_SLOTS, rng, rng, seeds)}


def _frozen() -> tuple[dict[str, bytes], dict]:
    excluded, calibration, exposure_hashes = _exclusions()
    cases, examined, rejected = _sample(excluded)
    seeds = random.Random(REQUEST_SEED).sample(range(2**31), len(cases) * len(SLOTS))
    schedule = _schedule(cases, SLOTS, random.Random(TASK_ORDER_SEED), random.Random(SLOT_ORDER_SEED), seeds)
    smoke = _smoke(calibration, set(seeds))
    artifacts = {
        "tasks.json": dump_json({"cases": cases}).encode("utf-8"),
        "schedule.json": dump_json(schedule).encode("utf-8"),
        "smoke.json": dump_json(smoke).encode("utf-8"),
    }
    design = {
        "protocol": PROTOCOL,
        "status": "prepared_without_model_calls",
        "model_calls": 0,
        "max_leaves": MAX_LEAVES,
        "state_limit": STATE_LIMIT,
        "root_limit": ROOT_LIMIT,
        "roots_checked": examined,
        "rejections": rejected,
        "strata": [
            {"distance": distance, "equal_leaves": equal, "test_pairs": QUOTA, "smoke_pairs": 1}
            for distance, equal in STRATA
        ],
        "test_pairs": len(cases),
        "test_slots": len(schedule),
        "smoke_pairs": len(smoke["cases"]),
        "smoke_slots": len(smoke["schedule"]),
        "seeds": {
            "task_generator": DATA_SEED,
            "orientation": ORIENTATION_SEED,
            "task_order": TASK_ORDER_SEED,
            "slot_order": SLOT_ORDER_SEED,
            "request_seeds": REQUEST_SEED,
            "smoke": SMOKE_SEED,
        },
        "excluded_component_count": len(excluded),
        "excluded_previous_components": PREVIOUS_COUNT,
        "excluded_calibration_components": CALIBRATION_COUNT,
        "excluded_sources_sha256": exposure_hashes,
        "smoke_source_ids": [row["id"] for row in smoke["cases"]],
        "source_sha256": {name: _digest(Path(name).read_bytes()) for name in SOURCES},
        "artifacts_sha256": {name: _digest(contents) for name, contents in artifacts.items()},
    }
    artifacts["design.json"] = dump_json(design).encode("utf-8")
    return artifacts, design


def _validate(path: Path, expected: bytes) -> None:
    if path.read_bytes() != expected:
        raise ValueError(f"The existing replication artifact {path} differs from the frozen output.")


def _write_new(path: Path, contents: bytes) -> None:
    # Stage and close the file first. A hard link publishes the complete bytes without overwriting.
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        pending = Path(handle.name)
    try:
        pending.write_bytes(contents)
        try:
            path.hardlink_to(pending)
        except FileExistsError:
            _validate(path, contents)
    finally:
        pending.unlink()


def _design(output: Path, *, write_missing: bool) -> dict:
    artifacts, design = _frozen()
    missing = []
    for name, contents in artifacts.items():
        path = output / name
        if path.exists():
            _validate(path, contents)
        elif write_missing:
            missing.append((path, contents))
        else:
            raise ValueError(f"Missing frozen replication artifact {path}.")
    if missing:
        output.mkdir(parents=True, exist_ok=True)
        for path, contents in missing:
            _write_new(path, contents)
    return {"design_sha256": _digest(artifacts["design.json"]), **design}


def prepare(output: Path) -> dict:
    return _design(output, write_missing=True)


def verify(output: Path) -> dict:
    return _design(output, write_missing=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or verify the replication pilot design offline.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, default=Path(PROTOCOL))
    args = parser.parse_args()
    action = prepare if args.command == "prepare" else verify
    print(dump_json(action(args.output)), end="")


if __name__ == "__main__":
    main()
