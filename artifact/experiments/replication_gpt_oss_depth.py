"""Freeze and analyze a balanced comparison of GPT-OSS on two and three steps."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from random import Random
from statistics import mean

from proof_length.algebra import MAX_LEAVES, check_chain, leaf_count, neighbors, parse_term, render
from proof_length.evaluate import SLOTS, dump_json, evaluate
from proof_length.pilot import _random_term

from .calibration import _start_term, component_distances, component_id
from .confirm_gpt_oss_d2_analysis import _policy_scores
from .confirm_gpt_oss_d2_design import _excluded
from .confirm_gpt_oss_d2_io import atomic_json
from .heldout import ROOT_LIMIT, _case
from .model_run import _digest, _prompts, _run_lock
from .paired import _percentile
from .replication_gpt_oss_d3_design import DISTANCE_TWO, PILOT
from .replication_gpt_oss_d3_run import _inputs as load_pilot, analyze as analyze_pilot
from .replication_pilot_design import _schedule, _write_new
from .replication_pilot_run import PROJECT, _check_checkpoint, _verify_files


NAME = "replication-gpt-oss-depth-v0.1"
COLLECTOR = PROJECT / "experiments/replication_gpt_oss_d3_run.py"
STRATA = ((2, False), (2, True), (3, False), (3, True))
SEEDS = {"tasks": 20261301, "task_order": 20261302, "slot_order": 20261303, "requests": 20261304,
         "bootstrap": 20261305}
DRAWS = 10_000
CONTRAST_TAIL = 0.05 / (2 * 4)


def _json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def read_campaign(output: Path) -> dict:
    campaign = _json(output / "campaign.json")
    started, limit, collect_until = (datetime.fromisoformat(campaign[key]) for key in
                                    ("started_utc", "deadline_utc", "latest_collection_deadline_utc"))
    if (campaign["schema"] != 1 or campaign["pilot_package"] != PILOT or campaign["pilot_task_count"] != 48
            or campaign["pilot_slot_count"] != 192 or campaign["minimum_successful_pilot_tasks"] != 10
            or limit - started != timedelta(hours=6) or limit - collect_until != timedelta(minutes=30)
            or campaign["stage_two_max_seconds"] != 4 * 3600):
        raise ValueError("Invalid six-hour campaign definition.")
    return campaign


def _cohort(case: dict) -> tuple[int, bool]:
    return case["minimum"], case["leaves"][0] == case["leaves"][1]


def _sample(excluded: set[str], quota: int) -> tuple[list[dict], int]:
    rng = Random(SEEDS["tasks"])
    counts = Counter()
    seen = set(excluded)
    cases = []
    for index in range(1, ROOT_LIMIT + 1):
        start = _start_term(rng) if index % 2 else _random_term(rng, rng.randint(5, MAX_LEAVES))
        try:
            distances = component_distances(start)
        except OverflowError:
            continue
        component = component_id(distances)
        if component in seen:
            continue
        options = {stratum: [] for stratum in STRATA if counts[stratum] < quota}
        start_size = leaf_count(start)
        for term, distance in distances.items():
            stratum = distance, leaf_count(term) == start_size
            if stratum in options:
                options[stratum].append(term)
        filled = [key for key, goals in options.items() if goals]
        if not filled:
            continue
        key = min(filled, key=lambda stratum: (counts[stratum], stratum))
        goal = rng.choice(sorted(options[key], key=render))
        case = _case(index, start, goal, key[0], component)
        case["id"] = f"gd{len(cases) + 1:04d}"
        cases.append(case)
        counts[key] += 1
        seen.add(component)
        if len(cases) == len(STRATA) * quota:
            return cases, index
    raise ValueError(f"Bounded task generation did not fill the four strata: {dict(counts)}.")


def _check_distances(cases: list[dict]) -> None:
    for case in cases:
        a, b = (parse_term(case[field]) for field in ("a", "b"))
        first, second = set(neighbors(a)), set(neighbors(b))
        if a == b or b in first or bool(first & second) != (case["minimum"] == 2):
            raise ValueError(f"The neighbor check rejected {case['id']}.")
        for field, start, end in (("forward_oracle", a, b), ("reverse_oracle", b, a)):
            terms = [parse_term(term) for term in case[field]["chain"]]
            if len(check_chain(terms, start, end)) != case["minimum"]:
                raise ValueError(f"The distance certificate failed for {case['id']}.")


def _artifacts(excluded: set[str], quota: int) -> tuple[dict[str, bytes], int]:
    cases, starts = _sample(excluded, quota)
    _check_distances(cases)
    dataset = {"protocol": NAME, "max_leaves": MAX_LEAVES, "cases": cases}
    seeds = Random(SEEDS["requests"]).sample(range(2**31), len(cases) * len(SLOTS))
    schedule = _schedule(cases, SLOTS, Random(SEEDS["task_order"]), Random(SEEDS["slot_order"]), seeds)
    _prompts(dataset, schedule)
    return {"tasks.json": dump_json(dataset).encode(), "schedule.json": dump_json(schedule).encode()}, starts


def _previous_d2_seconds() -> float:
    report = PROJECT / DISTANCE_TWO / "run"
    journal = (report / "attempts.jsonl").read_bytes()
    manifest = _json(report / "manifest.json")
    if manifest["status"] != "complete" or _digest(journal) != manifest["attempts_sha256"]:
        raise ValueError("The finished distance-two timing reference failed its SHA-256 check.")
    rows = [json.loads(line) for line in journal.splitlines()]
    return mean(row["wall_seconds"] for row in rows if isinstance(row.get("wall_seconds"), (int, float)))


def prepare(output: Path, pilot_path: Path) -> dict:
    campaign = read_campaign(output)
    pilot = analyze_pilot(pilot_path)
    pilot_plan, pilot_sha, pilot_tasks, _ = load_pilot(pilot_path)
    if (pilot["status"] != "complete" or pilot_sha != campaign["pilot_design_sha256"]
            or pilot["tasks"] != campaign["pilot_task_count"] or pilot["recorded_slots"] != campaign["pilot_slot_count"]
            or pilot["tasks_with_shortest_chain"] < campaign["minimum_successful_pilot_tasks"]):
        raise ValueError("The fixed pilot gate does not permit the second stage.")
    excluded, _ = _excluded()
    d2 = _json(PROJECT / DISTANCE_TWO / "tasks.json")
    for dataset in (d2, pilot_tasks):
        excluded.update(case["component_sha256"] for case in dataset["cases"])

    prereg = output / "prereg.json"
    original = _json(prereg) if prereg.is_file() else None
    if original:
        quota = original["pairs_per_stratum"]
        design = original
    else:
        now = datetime.now(timezone.utc)
        collection_end = min(now + timedelta(seconds=campaign["stage_two_max_seconds"]),
                             datetime.fromisoformat(campaign["latest_collection_deadline_utc"]))
        d2_seconds = _previous_d2_seconds()
        d3_seconds = pilot["recorded_call_timings"]["mean_seconds"]
        if not isinstance(d3_seconds, (int, float)) or d3_seconds <= 0:
            raise ValueError("No measured pilot pace for sizing the second stage.")
        planning_seconds = max(10.0, mean((d2_seconds, d3_seconds)) * 1.2)
        # Leave five minutes within the collection phase for startup and checkpoints.
        quota = int(((collection_end - now).total_seconds() - 300) / (16 * planning_seconds))
        if quota < 1:
            raise TimeoutError("The remaining collection window cannot fit even one pair in each stratum.")
        model_fields = ("model", "endpoint", "server_version", "request_config", "fixed_options",
                        "request_timeout_seconds")
        design = {
            "protocol": NAME, "frozen_utc": now.isoformat(), "collection_deadline_utc": collection_end.isoformat(),
            "campaign_sha256": _digest((output / "campaign.json").read_bytes()),
            "pilot_analysis_sha256": _digest((pilot_path / "analysis.json").read_bytes()),
            "pilot_successful_tasks": pilot["tasks_with_shortest_chain"],
            "design_source_sha256": _digest(Path(__file__).read_bytes()),
            "collector_source_sha256": _digest(COLLECTOR.read_bytes()),
            "pairs_per_stratum": quota, "task_count": 4 * quota, "slot_count": 16 * quota,
            "excluded_components": len(excluded), "generation_seeds": SEEDS,
            "recommended_active_budget_seconds": campaign["stage_two_max_seconds"],
            "seconds_per_call_for_planning": planning_seconds,
            "observed_mean_seconds": {"2": d2_seconds, "3": d3_seconds},
            "bootstrap_draws": DRAWS, "simultaneous_contrast_tail": CONTRAST_TAIL,
            "primary": "mixed_minus_stronger_fixed_at_distance_3_minus_the_same_contrast_at_distance_2",
            **{name: pilot_plan[name] for name in model_fields},
        }
    files, starts = _artifacts(excluded, quota)
    hashes = {name: _digest(data) for name, data in files.items()}
    if original and (design["artifacts_sha256"] != hashes or design["roots_checked"] != starts):
        raise ValueError("Reconstruction differs from the stage-two preregistration.")
    design.update(artifacts_sha256=hashes, roots_checked=starts)
    _write_new(prereg, dump_json(design).encode())
    for name, contents in files.items():
        _write_new(output / name, contents)
    load(output)
    return design


def load(output: Path) -> tuple[dict, str, dict, list[dict]]:
    payload = (output / "prereg.json").read_bytes()
    design = json.loads(payload)
    campaign = read_campaign(output)
    frozen = datetime.fromisoformat(design["frozen_utc"])
    deadline = datetime.fromisoformat(design["collection_deadline_utc"])
    quota = design["pairs_per_stratum"]
    if (design["protocol"] != NAME or type(quota) is not int or quota < 1
            or design["task_count"] != quota * 4 or design["slot_count"] != quota * 16
            or design["campaign_sha256"] != _digest((output / "campaign.json").read_bytes())
            or design["design_source_sha256"] != _digest(Path(__file__).read_bytes())
            or design["collector_source_sha256"] != _digest(COLLECTOR.read_bytes())
            or design["pilot_analysis_sha256"] != _digest((output.parent / PILOT / "analysis.json").read_bytes())
            or design["generation_seeds"] != SEEDS or design["bootstrap_draws"] != DRAWS
            or design["simultaneous_contrast_tail"] != CONTRAST_TAIL
            or not frozen < deadline <= datetime.fromisoformat(campaign["latest_collection_deadline_utc"])
            or deadline - frozen > timedelta(seconds=campaign["stage_two_max_seconds"])
            or set(design["artifacts_sha256"]) != {"tasks.json", "schedule.json"}):
        raise ValueError("The checked design differs from the frozen campaign or its collection window.")
    artifacts = _verify_files(output, design["artifacts_sha256"])
    dataset, schedule = (json.loads(artifacts[name]) for name in ("tasks.json", "schedule.json"))
    cases = dataset["cases"]
    if (Counter(map(_cohort, cases)) != {group: quota for group in STRATA}
            or len(set(case["component_sha256"] for case in cases)) != len(cases)
            or len(schedule) != design["slot_count"]):
        raise ValueError("The data do not match the balanced distance-by-leaf-count study.")
    _prompts(dataset, schedule)
    return design, _digest(payload), dataset, schedule


def _estimate(dataset: dict, checked: dict, plan: dict) -> dict:
    tasks = {row["id"]: row["attempts"] for row in checked["tasks"]}
    scores = {group: [] for group in STRATA}
    for case in dataset["cases"]:
        scores[_cohort(case)].append(_policy_scores(tasks[case["id"]]))
    # Joint draws preserve each task's two contrasts and maintain the fixed strata.
    differences = {group: [(mixed - forward, mixed - reverse) for forward, reverse, mixed in data]
                   for group, data in scores.items()}
    quota = plan["pairs_per_stratum"]
    total = 2 * quota
    replicates = {2: [[], []], 3: [[], []]}
    random = Random(plan["generation_seeds"]["bootstrap"])
    for _ in range(plan["bootstrap_draws"]):
        for distance in (2, 3):
            paired = random.choices(differences[distance, False], k=quota)
            paired += random.choices(differences[distance, True], k=quota)
            for index, contrast in enumerate(zip(*paired, strict=True)):
                replicates[distance][index].append(sum(contrast) / total)
    by_distance = {}
    tail = plan["simultaneous_contrast_tail"]
    for distance in (2, 3):
        rows = scores[distance, False] + scores[distance, True]
        forward, reverse, mixed = map(mean, zip(*rows, strict=True))
        ordered_draws = [sorted(draws) for draws in replicates[distance]]
        intervals = [[_percentile(draws, probability) for probability in (tail, 1 - tail)]
                     for draws in ordered_draws]
        bounds = [min(endpoint) for endpoint in zip(*intervals, strict=True)]
        threshold_status = "supported" if bounds[0] > 0.05 else ("excluded" if bounds[1] < 0.05 else "unresolved")
        by_distance[str(distance)] = {
            "tasks": total, "strategy_rates": {"forward_repeat": forward, "reverse_repeat": reverse, "mixed": mixed},
            "mixed_minus_stronger_repeat": mixed - max(forward, reverse),
            "interval_95_simultaneous": bounds, "threshold_5pp": threshold_status,
            "intervals_vs_fixed_repeats": {"forward_repeat": intervals[0], "reverse_repeat": intervals[1]},
        }
    two, three = by_distance["2"], by_distance["3"]
    low2, high2 = two["interval_95_simultaneous"]
    low3, high3 = three["interval_95_simultaneous"]
    return {"by_distance": by_distance, "depth_interaction": {
        "estimate": three["mixed_minus_stronger_repeat"] - two["mixed_minus_stronger_repeat"],
        "interval_95_simultaneous": [low3 - high2, high3 - low2],
    }}


def analyze(output: Path) -> dict:
    with _run_lock(output):
        plan, fingerprint, dataset, schedule = load(output)
        run = output / "run"
        manifest = _json(run / "manifest.json")
        if manifest["design_sha256"] != fingerprint or manifest["model_digest"] != plan["model"]["digest"]:
            raise ValueError("The model or design fingerprint differs from the recorded run.")
        _check_checkpoint(run, manifest)
        if manifest["status"] != "complete":
            return {name: manifest[name] for name in ("status", "reason", "recorded_slots", "planned_slots")}
        attempts = [json.loads(line) for line in (run / "attempts.jsonl").read_bytes().splitlines()]
        for booked, row in zip(schedule, attempts, strict=True):
            if any(row.get(key) != val for key, val in booked.items()):
                raise ValueError("The complete journal differs from the planned slot order.")
        outcomes = evaluate(dataset, attempts)
        by_task = {row["id"]: row for row in outcomes["tasks"]}
        examples = {}
        for line, row in enumerate(attempts, 1):
            proof = by_task[row["task_id"]]["attempts"][row["slot"]]
            if proof["excess"] == 0:
                examples.setdefault("optimum", {"task": row["task_id"], "slot": row["slot"], "journal_line": line})
            elif proof["status"] == "step":
                examples.setdefault("illegal_step", {"task": row["task_id"], "slot": row["slot"], "journal_line": line})
        report = {
            "status": "complete", "tasks": len(dataset["cases"]), "recorded_slots": len(attempts),
            "design_sha256": fingerprint, "attempts_sha256": manifest["attempts_sha256"],
            "verification_counts": outcomes["status_counts"], "examples": examples,
            **_estimate(dataset, outcomes, plan),
        }
        atomic_json(output / "analysis.json", report)
        return report
