"""Generate and verify the sealed 800-pair GPT-OSS distance-two study."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

from proof_length.algebra import MAX_LEAVES, check_chain, leaf_count, neighbors, parse_term, render
from proof_length.evaluate import SLOTS, dump_json
from proof_length.pilot import _random_term

from .calibration import _start_term, component_distances, component_id
from .heldout import _case
from .confirm_gpt_oss_d2_io import atomic_json as _atomic_json
from .model_run import _digest, _prompts, _run_lock, _timestamp
from .replication_calibration import prior_components
from .replication_pilot_design import _schedule
from .replication_pilot_run import PROJECT, _verify_files


PROTOCOL = "confirm-gpt-oss-d2-v0.1"
QUOTA = 400
ROOT_LIMIT = 12_000
SEEDS = {"tasks": 20261271, "task_order": 20261272, "slot_order": 20261273,
         "requests": 20261274, "bootstrap": 20261275}
CALIBRATION = "replication-calibration-v0.1/gpt-oss-20b-chat"
EXTRA_EXPOSURES = ("replication-calibration-v0.1/tasks.json", "replication-pilot-v0.1/tasks.json")
SOURCES = (
    "CONFIRM_GPT_OSS_D2.md", "experiments/confirm_gpt_oss_d2_design.py",
    "experiments/confirm_gpt_oss_d2_run.py", "experiments/confirm_gpt_oss_d2_analysis.py",
    "experiments/confirm_gpt_oss_d2_supervise.py", "experiments/confirm_gpt_oss_d2_start.ps1",
    "experiments/confirm_gpt_oss_d2_io.py",
    "experiments/calibration.py", "experiments/heldout.py",
    "experiments/model_run.py", "experiments/ollama.py", "experiments/paired.py",
    "experiments/replication_calibration.py", "experiments/replication_chat_screen.py",
    "experiments/replication_pilot_design.py", "experiments/replication_pilot_run.py",
    "experiments/replication_screen.py", "proof_length/algebra.py", "proof_length/evaluate.py",
    "proof_length/oracle.py", "proof_length/pilot.py", f"{CALIBRATION}/prereg.json", f"{CALIBRATION}/analysis.json",
)


def _excluded() -> tuple[set[str], dict[str, str]]:
    excluded, fingerprints = prior_components()
    for name in EXTRA_EXPOSURES:
        payload = (PROJECT / name).read_bytes()
        excluded.update(case["component_sha256"] for case in json.loads(payload)["cases"])
        fingerprints[name] = _digest(payload)
    if len(excluded) != 568:
        raise ValueError("Expected the recorded 568 prior components.")
    return excluded, fingerprints


def _sample(excluded: set[str]) -> tuple[list[dict], int, dict]:
    rng = random.Random(SEEDS["tasks"])
    seen = set(excluded)
    counts: Counter = Counter()
    rejected: Counter = Counter()
    cases = []
    for index in range(1, ROOT_LIMIT + 1):
        start = _start_term(rng) if index % 2 else _random_term(rng, rng.randint(5, MAX_LEAVES))
        try:
            component = component_distances(start)
        except OverflowError:
            rejected["component_limit"] += 1
            continue
        key = component_id(component)
        if key in seen:
            rejected["excluded_or_duplicate"] += 1
            continue
        start_size = leaf_count(start)
        targets = {equal: [term for term, distance in component.items()
                           if distance == 2 and (leaf_count(term) == start_size) == equal]
                   for equal in (True, False) if counts[equal] < QUOTA}
        groups = [equal for equal, terms in targets.items() if terms]
        if not groups:
            rejected["no_open_stratum_at_distance_two"] += 1
            continue
        equal = min(groups, key=lambda flag: (counts[flag], flag))
        goal = rng.choice(sorted(targets[equal], key=render))
        case = _case(index, start, goal, 2, key)
        case["id"] = f"g{len(cases) + 1:04d}"
        cases.append(case)
        counts[equal] += 1
        seen.add(key)
        if len(cases) == 2 * QUOTA:
            return cases, index, dict(rejected)
    raise RuntimeError(f"The generator gave {len(cases)} pairs with quotas {dict(counts)}.")


def _validate_roster(dataset: dict, schedule: list[dict]) -> None:
    cases = dataset["cases"]
    strata = Counter(first == second for first, second in (case["leaves"] for case in cases))
    if (dataset["max_leaves"] != MAX_LEAVES or len(cases) != 2 * QUOTA
            or len({case["component_sha256"] for case in cases}) != len(cases)
            or strata != {False: QUOTA, True: QUOTA} or any(case["minimum"] != 2 for case in cases)):
        raise ValueError("The task file must have two groups of 400 distinct distance-two components.")
    if (len(schedule) != len(cases) * len(SLOTS)
            or any(type(row["seed"]) is not int or not 0 <= row["seed"] < 2**31 for row in schedule)):
        raise ValueError("Unexpected number of scheduled slots or invalid seed.")
    _prompts(dataset, schedule)


def _validate_certificates(dataset: dict) -> None:
    for case in dataset["cases"]:
        a, b = (parse_term(case[side]) for side in ("a", "b"))
        if case["leaves"] != [leaf_count(a), leaf_count(b)] or not (leaf_count(a), render(a)) < (leaf_count(b), render(b)):
            raise ValueError(f"Inconsistent endpoint sizes or order for {case['id']}.")
        first, second = set(neighbors(a)), set(neighbors(b))
        if a == b or b in first or a in second or not first & second:
            raise ValueError(f"An independent neighbor check rejects the distance for {case['id']}.")
        for field, start, goal in (("forward_oracle", a, b), ("reverse_oracle", b, a)):
            chain = [parse_term(term) for term in case[field]["chain"]]
            if len(check_chain(chain, start, goal)) != 2:
                raise ValueError(f"The two-step certificate fails for {case['id']} and {field}.")


def _iso_utc(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError("The run deadline needs an explicit UTC offset.")
    return value.astimezone(timezone.utc)


def prepare(output: Path, deadline: str) -> dict:
    cutoff = _iso_utc(deadline)
    if Path.cwd().resolve() != PROJECT:
        raise ValueError("Prepare the test from the project root.")
    source_bytes = {name: (PROJECT / name).read_bytes() for name in SOURCES}
    calibration_bytes = source_bytes[f"{CALIBRATION}/prereg.json"]
    calibration = json.loads(calibration_bytes)
    result = json.loads(source_bytes[f"{CALIBRATION}/analysis.json"])
    if (result["decision"] != "passed" or result["prereg_sha256"] != _digest(calibration_bytes)
            or calibration["endpoint"] != "/api/chat"):
        raise ValueError("The sealed successful Ollama Chat calibration is required.")
    excluded, fingerprints = _excluded()
    cases, checked, rejected = _sample(excluded)
    if excluded & {case["component_sha256"] for case in cases}:
        raise ValueError("The test shares a component with the prior datasets.")
    dataset = {"protocol": PROTOCOL, "max_leaves": MAX_LEAVES, "cases": cases}
    request_seeds = random.Random(SEEDS["requests"]).sample(range(2**31), len(cases) * len(SLOTS))
    schedule = _schedule(cases, SLOTS, random.Random(SEEDS["task_order"]), random.Random(SEEDS["slot_order"]), request_seeds)
    _validate_roster(dataset, schedule)
    _validate_certificates(dataset)
    artifacts = {"tasks.json": dataset, "schedule.json": schedule}
    plan = {
        "protocol": PROTOCOL, "model": calibration["model"], "endpoint": calibration["endpoint"],
        "server_version": calibration["server_version"], "request_config": calibration["request_config"],
        "fixed_options": calibration["fixed_options"], "request_timeout_seconds": 90, "session_limit_seconds": 1500,
        "run_deadline_utc": cutoff.isoformat(), "task_count": len(cases), "slot_count": len(schedule),
        "bootstrap_seed": SEEDS["bootstrap"], "bootstrap_draws": 10_000, "threshold_pp": 5,
        "generation_seeds": SEEDS, "roots_checked": checked, "generator_rejections": rejected,
        "excluded_component_count": len(excluded), "excluded_sources_sha256": fingerprints,
        "source_sha256": {name: _digest(payload) for name, payload in source_bytes.items()},
        "artifacts_sha256": {name: _digest(dump_json(value).encode()) for name, value in artifacts.items()},
    }
    with _run_lock(output):
        prereg = output / "prereg.json"
        if prereg.exists():
            old = json.loads(prereg.read_bytes())
            if {key: value for key, value in old.items() if key != "prepared_utc"} != plan:
                raise ValueError("Existing preregistration differs from the requested plan.")
            _verify_files(output, plan["artifacts_sha256"])
        else:
            if cutoff <= datetime.now(timezone.utc):
                raise ValueError("A new test requires a future cutoff.")
            prior = [name for name in ("run", "worker", "analysis.json", "report.md") if (output / name).exists()]
            if prior:
                raise ValueError(f"Untracked run artifacts already exist: {', '.join(prior)}.")
            for name, value in artifacts.items():
                path = output / name
                if path.exists():
                    _verify_files(output, {name: plan["artifacts_sha256"][name]})
                else:
                    _atomic_json(path, value)
            _atomic_json(prereg, {**plan, "prepared_utc": _timestamp()})
    return {"prereg_sha256": _digest(prereg.read_bytes()), "model": plan["model"], "tasks": len(cases),
            "slots": len(schedule), "excluded_components": len(excluded), "roots_checked": checked,
            "run_deadline_utc": plan["run_deadline_utc"]}


def load(output: Path) -> tuple[dict, str, dict, list[dict]]:
    payload = (output / "prereg.json").read_bytes()
    plan = json.loads(payload)
    if (plan["protocol"] != PROTOCOL or plan["endpoint"] != "/api/chat" or plan["task_count"] != 2 * QUOTA
            or plan["slot_count"] != 2 * QUOTA * len(SLOTS) or plan["request_timeout_seconds"] != 90
            or plan["session_limit_seconds"] != 1500 or plan["bootstrap_draws"] != 10_000
            or plan["bootstrap_seed"] != SEEDS["bootstrap"] or plan["threshold_pp"] != 5
            or set(plan["source_sha256"]) != set(SOURCES)
            or set(plan["artifacts_sha256"]) != {"tasks.json", "schedule.json"}):
        raise ValueError("The preregistration does not match the fixed study design.")
    sources = _verify_files(PROJECT, plan["source_sha256"])
    _verify_files(PROJECT, plan["excluded_sources_sha256"])
    calibration = json.loads(sources[f"{CALIBRATION}/prereg.json"])
    fields = ("model", "endpoint", "server_version", "request_config", "fixed_options")
    if any(plan[field] != calibration[field] for field in fields):
        raise ValueError("The study must reuse the successful local calibration settings.")
    artifacts = _verify_files(output, plan["artifacts_sha256"])
    dataset = json.loads(artifacts["tasks.json"])
    schedule = json.loads(artifacts["schedule.json"])
    _validate_roster(dataset, schedule)
    return plan, _digest(payload), dataset, schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "verify"):
        action = actions.add_parser(name)
        action.add_argument("--output", type=Path, required=True)
        if name == "prepare":
            action.add_argument("--deadline", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        report = prepare(args.output, args.deadline)
    else:
        plan, sha, dataset, schedule = load(args.output)
        _validate_certificates(dataset)
        report = {"prereg_sha256": sha, "tasks": len(dataset["cases"]), "slots": len(schedule),
                  "certificates": len(dataset["cases"]) * 2, "run_deadline_utc": plan["run_deadline_utc"]}
    print(dump_json(report), end="")


if __name__ == "__main__":
    main()
