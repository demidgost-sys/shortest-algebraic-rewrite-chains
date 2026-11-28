"""Summarize recorded GPT-OSS outcomes by shortest-chain composition."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

from proof_length.algebra import RULE_PAIRS, Term, leaf_count, neighbors, parse_term
from proof_length.evaluate import PAIRINGS, SLOTS, evaluate


PROJECT = Path(__file__).resolve().parents[1]
DEPTH = "replication-gpt-oss-depth-v0.1"
DISTANCE_TWO = "confirm-gpt-oss-d2-v0.1-amendment-1"
POLICIES = ("forward_repeat", "mixed", "reverse_repeat")


@dataclass(frozen=True)
class Task:
    distance: int
    leaves: tuple[int, int]
    distribution_counts: tuple[int, ...]
    shortest_paths: int
    blocks: dict
    attempt_outcomes: tuple[str, ...]
    truncations_at_token_limit: int


def shortest_paths(start: Term, goal: Term, bound: int) -> list[tuple[Term, ...]]:
    first = set(neighbors(start, bound))
    last = set(neighbors(goal, bound))
    if start == goal or goal in first:
        raise ValueError("This analysis expects distance two or three.")
    common = first & last
    if common:
        return [(start, middle, goal) for middle in common]
    return [
        (start, left, right, goal)
        for left in first
        for right in set(neighbors(left, bound)) & last
    ]


def distribution_count(path: tuple[Term, ...]) -> int:
    # Associativity preserves the leaf count. Distribution duplicates a nonempty
    # factor and its inverse removes that duplicate, including below the root.
    sizes = [leaf_count(term) for term in path]
    return sum(left != right for left, right in zip(sizes, sizes[1:]))


def read_verified_run(folder: Path) -> tuple[dict, dict, dict, Counter, dict[str, str]]:
    plan_bytes = (folder / "prereg.json").read_bytes()
    plan = json.loads(plan_bytes)
    manifest = json.loads((folder / "run/manifest.json").read_bytes())
    journal = (folder / "run/attempts.jsonl").read_bytes()
    fingerprint = manifest.get("design_sha256") or manifest["prereg_sha256"]
    if (manifest["status"] != "complete" or sha256(plan_bytes).hexdigest() != fingerprint
            or sha256(journal).hexdigest() != manifest["attempts_sha256"]
            or manifest["model_digest"] != plan["model"]["digest"]):
        raise ValueError(f"{folder.name} does not match a completed run.")
    inputs = {}
    fingerprints = {"prereg.json": fingerprint, "run/attempts.jsonl": manifest["attempts_sha256"]}
    for name in ("tasks.json", "schedule.json"):
        payload = (folder / name).read_bytes()
        fingerprints[name] = sha256(payload).hexdigest()
        if fingerprints[name] != plan["artifacts_sha256"][name]:
            raise ValueError(f"Checksum mismatch in {folder.name}/{name}.")
        inputs[name] = json.loads(payload)
    dataset, schedule = inputs["tasks.json"], inputs["schedule.json"]
    attempts = [json.loads(line) for line in journal.splitlines()]
    components = {case["component_sha256"] for case in dataset["cases"]}
    if (len(components) != len(dataset["cases"])
            or not len(attempts) == len(schedule) == manifest["recorded_slots"]
            == manifest["planned_slots"] == len(components) * len(SLOTS)):
        raise ValueError(f"Coverage mismatch in {folder.name}.")
    truncations_at_limit = Counter()
    token_limit = plan["fixed_options"]["num_predict"]
    for expected, attempt in zip(schedule, attempts, strict=True):
        if any(attempt.get(field) != value for field, value in expected.items()):
            raise ValueError(f"A request in {folder.name} differs from its scheduled slot.")
        if (attempt["status"] == "truncated" and attempt.get("completion_reason") == "length"
                and (attempt.get("usage") or {}).get("eval_count") == token_limit):
            truncations_at_limit[attempt["task_id"]] += 1

    checked = evaluate(dataset, attempts)
    return dataset, plan, checked, truncations_at_limit, fingerprints


def describe_tasks(dataset: dict, checked: dict, truncations_at_limit: Counter) -> list[Task]:
    bound = dataset["max_leaves"]
    tasks = []
    for case, row in zip(dataset["cases"], checked["tasks"], strict=True):
        start, goal = (parse_term(case[key], bound) for key in ("a", "b"))
        paths = shortest_paths(start, goal, bound)
        sizes = leaf_count(start), leaf_count(goal)
        if (case["id"] != row["id"] or sizes != tuple(case["leaves"])
                or not paths or len(paths[0]) - 1 != case["minimum"]):
            raise ValueError(f"Inconsistent distance or task metadata for {case['id']}.")
        outcomes = tuple(
            "optimal" if attempt["excess"] == 0 else
            "valid_nonoptimal" if attempt["status"] == "valid" else attempt["status"]
            for attempt in row["attempts"].values()
        )
        tasks.append(Task(case["minimum"], sizes,
                          tuple(sorted({distribution_count(path) for path in paths})), len(paths),
                          row["best_excess_by_block"], outcomes, truncations_at_limit[case["id"]]))
    return tasks


def load_run(folder: Path) -> tuple[list[Task], dict, dict, set[str]]:
    dataset, plan, checked, truncations_at_limit, _ = read_verified_run(folder)
    tasks = describe_tasks(dataset, checked, truncations_at_limit)
    saved = json.loads((folder / "analysis.json").read_bytes())
    return tasks, plan, saved, {case["component_sha256"] for case in dataset["cases"]}


def policy_rates(tasks: list[Task], *, optimal: bool) -> dict[str, float]:
    return {
        policy: sum(
            value == 0 if optimal else value is not None
            for task in tasks for value in task.blocks[policy]
        ) / (len(tasks) * len(PAIRINGS[policy]))
        for policy in POLICIES
    }


def gain(rates: dict[str, float]) -> float:
    return rates["mixed"] - max(rates["forward_repeat"], rates["reverse_repeat"])


def describe(tasks: list[Task]) -> dict:
    optimal = policy_rates(tasks, optimal=True)
    by_profile = defaultdict(list)
    for task in tasks:
        by_profile[task.distribution_counts].append(task)
    profiles = {}
    for profile, members in sorted(by_profile.items()):
        rates = policy_rates(members, optimal=True)
        profiles[",".join(map(str, profile))] = {
            "tasks": len(members), "optimal": rates, "gain": gain(rates),
        }
    return {
        "tasks": len(tasks), "optimal": optimal, "gain": gain(optimal),
        "any_valid": policy_rates(tasks, optimal=False),
        "attempt_outcomes": Counter(outcome for task in tasks for outcome in task.attempt_outcomes),
        "truncations_at_token_limit": sum(task.truncations_at_token_limit for task in tasks),
        "mean_shortest_paths": mean(task.shortest_paths for task in tasks),
        "by_distribution_count": profiles,
    }


def standardize(groups: dict[int, list[Task]], *, exact_sizes: bool) -> dict:
    by_length = {distance: defaultdict(list) for distance in groups}
    for distance, tasks in groups.items():
        for task in tasks:
            key = (task.distribution_counts, task.leaves if exact_sizes else ())
            by_length[distance][key].append(task)
    common = sorted(by_length[2].keys() & by_length[3].keys())
    if not common:
        raise ValueError("The two lengths have no comparable strata.")
    strata = []
    for profile, leaves in common:
        members = {d: rows[profile, leaves] for d, rows in by_length.items()}
        sizes = {d: len(rows) for d, rows in members.items()}
        strata.append({
            "distribution_counts": profile, "leaves": leaves, "tasks": sizes,
            "weight": min(sizes.values()),
            "optimal": {d: policy_rates(rows, optimal=True) for d, rows in members.items()},
        })
    weight = sum(row["weight"] for row in strata)
    rates = {
        d: {policy: sum(row["weight"] * row["optimal"][d][policy] for row in strata) / weight
            for policy in POLICIES}
        for d in groups
    }
    return {
        "common_strata": strata, "weight_per_distance": weight,
        "covered_tasks": {d: sum(row["tasks"][d] for row in strata) for d in groups},
        "optimal": rates, "gain": {d: gain(row) for d, row in rates.items()},
        "gain_change_3_minus_2": gain(rates[3]) - gain(rates[2]),
    }


def check_rates(observed: dict, saved: dict) -> None:
    if any(not isclose(observed[policy], saved[policy], abs_tol=1e-12) for policy in POLICIES):
        raise ValueError("Recomputed strategy rates disagree with the saved primary analysis.")


def summarize_runs(depth: list[Task], earlier: list[Task]) -> dict:
    groups = {d: [task for task in depth if task.distance == d] for d in (2, 3)}
    return {
        "by_distance": {d: describe(tasks) for d, tasks in groups.items()},
        "standardized_by_rules": standardize(groups, exact_sizes=False),
        "standardized_by_rules_and_endpoint_sizes": standardize(groups, exact_sizes=True),
        "separate_distance_two_run": describe(earlier),
    }


def main() -> None:
    if {(forward, reverse) for forward, reverse, _, _ in RULE_PAIRS} != {
        ("assoc_right", "assoc_left"), ("distribute", "factor"),
    }:
        raise ValueError("Check the rule-family classification for the changed rule set.")
    depth, depth_plan, depth_analysis, depth_components = load_run(PROJECT / DEPTH)
    earlier, earlier_plan, earlier_analysis, earlier_components = load_run(PROJECT / DISTANCE_TWO)
    if depth_components & earlier_components:
        raise ValueError("The two saved samples share a connected component.")
    fields = ("model", "endpoint", "server_version", "request_config", "fixed_options")
    if any(depth_plan[name] != earlier_plan[name] for name in fields):
        raise ValueError("The two saved runs used different model or request settings.")
    result = summarize_runs(depth, earlier)
    for d, summary in result["by_distance"].items():
        check_rates(summary["optimal"], depth_analysis["by_distance"][str(d)]["strategy_rates"])
    check_rates(result["separate_distance_two_run"]["optimal"], earlier_analysis["primary"]["strategy_rates"])
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
