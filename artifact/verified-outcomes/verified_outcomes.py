import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
from statistics import mean
import sys


PACKAGE = Path(__file__).resolve().parent
SOURCE = Path("confirm-d2-v0.1")
SLOTS = ("F1", "F2", "R1")
STRATA = ("equal", "different")
TASKS = tuple(f"c{i:03d}" for i in range(1, 401))
SEED = 20261204
DRAWS = 10_000
INCOMPLETE = {"refused", "truncated", "provider_error", "timeout"}
CHECKED = {"valid", "format", "size", "term_syntax", "no_chain", "endpoints", "step"}
SOURCE_HASHES = {
    "prereg.json": "fea122be904192f1336a790dc532cd49056dba596279306e85e161f015860274",
    "run/attempts.jsonl": "7bfdc54bd2d8e797e6ff252244f51fd775d28ce6f4689ef59a149f9853781cd9",
    "analysis.json": "b87c9750d7a95d11e2035cd2209dc387d94f4eb1dffaf71167f75c06b38dae66",
}
PACKAGE_FILES = ("README.md", "analysis.json", "outcomes.jsonl", "verified_outcomes.py")
ROW_FIELDS = {"task_id", "size_stratum", "slot", "coverage", "verdict", "length", "excess"}


def digest(payload):
    return sha256(payload).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def is_optimal(row):
    return row["verdict"] == "valid" and row["excess"] == 0


def read_table(payload):
    rows = [json.loads(line) for line in payload.splitlines()]
    grouped = {}
    for (task, slot), row in zip(product(TASKS, SLOTS), rows, strict=True):
        if set(row) != ROW_FIELDS or (row["task_id"], row["slot"]) != (task, slot):
            raise ValueError(f"Expected exactly one row for {task}/{slot} in task order.")
        coverage, verdict, length, excess = (
            row["coverage"], row["verdict"], row["length"], row["excess"],
        )
        if coverage not in {"checked", "incomplete", "skipped"} or not (
            coverage == "checked" and verdict in CHECKED
            or coverage == "incomplete" and verdict in INCOMPLETE
            or coverage == "skipped" and verdict is None
        ):
            raise ValueError(f"Inconsistent coverage or verdict for {task}/{slot}.")
        if verdict == "valid":
            if type(length) is not int or length < 2 or type(excess) is not int or excess != length - 2:
                raise ValueError(f"Invalid length or excess for {task}/{slot}.")
        elif length is not None or excess is not None:
            raise ValueError(f"A non-valid slot cannot have a verified length: {task}/{slot}.")
        grouped.setdefault(task, {})[slot] = row

    for task, slots in grouped.items():
        first = slots["F1"]
        stratum = first["size_stratum"]
        if stratum not in STRATA or any(row["size_stratum"] != stratum for row in slots.values()):
            raise ValueError(f"Inconsistent size stratum for {task}.")
        if first["coverage"] == "skipped" or any(
            (slots[slot]["coverage"] == "skipped") != is_optimal(first) for slot in ("F2", "R1")
        ):
            raise ValueError(f"Invalid stop after the common first attempt for {task}.")
    if Counter(slots["F1"]["size_stratum"] for slots in grouped.values()) != {stratum: 200 for stratum in STRATA}:
        raise ValueError("Expected 200 independent tasks in each size stratum.")
    return grouped


def percentile(samples, fraction):
    offset = fraction * (len(samples) - 1)
    index = int(offset)
    return samples[index] + (offset - index) * (samples[index + 1] - samples[index])


def compare(grouped, *, optimal):
    outcomes = {stratum: [] for stratum in STRATA}
    won = is_optimal if optimal else lambda row: row["verdict"] == "valid"
    for slots in grouped.values():
        first, second, reverse = (won(slots[slot]) for slot in SLOTS)
        outcomes[slots["F1"]["size_stratum"]].append((first or second, first or reverse))

    paired_deltas = [[int(mix) - int(direct) for direct, mix in group] for group in outcomes.values()]
    random = Random(SEED)
    draws = sorted(
        mean(mean(random.choices(group, k=len(group))) for group in paired_deltas)
        for _ in range(DRAWS)
    )
    per_stratum = {}
    for name, group in outcomes.items():
        joint = Counter(group)
        per_stratum[name] = {
            "pairs": len(group),
            "fixed_forward": mean(direct for direct, _ in group),
            "mixed": mean(mix for _, mix in group),
            "joint_outcomes": {
                "both": joint[True, True],
                "only_fixed": joint[True, False],
                "only_mixed": joint[False, True],
                "neither": joint[False, False],
            },
        }
    return {
        "fixed_forward": mean(group["fixed_forward"] for group in per_stratum.values()),
        "mixed": mean(group["mixed"] for group in per_stratum.values()),
        "difference": mean(mean(group) for group in paired_deltas),
        "interval_95": [percentile(draws, bound) for bound in (0.025, 0.975)],
        "by_size": per_stratum,
    }


def summarize(payload):
    grouped = read_table(payload)
    rows = [row for slots in grouped.values() for row in slots.values()]
    coverage = {
        slot: dict(Counter(row["coverage"] for row in rows if row["slot"] == slot))
        for slot in SLOTS
    }
    skipped = sum(counts.get("skipped", 0) for counts in coverage.values())
    return {
        "completed_pairs": len(grouped),
        "recorded_slots": len(rows),
        "charged_requests": len(rows) - skipped,
        "skipped_requests": skipped,
        "coverage_by_slot": coverage,
        "attempt_verdicts": dict(Counter(row["verdict"] for row in rows if row["verdict"] is not None)),
        "comparisons": {name: compare(grouped, optimal=name == "optimal") for name in ("optimal", "any_valid")},
    }


def export_from_source():
    # The original checker and its pinned relative paths are loaded only in this mode.
    sys.path.insert(0, str(Path.cwd()))
    from experiments import confirm_d2

    inputs = {name: (SOURCE / name).read_bytes() for name in SOURCE_HASHES}
    for name, payload in inputs.items():
        if digest(payload) != SOURCE_HASHES[name]:
            raise ValueError(f"Unexpected source SHA-256 for {SOURCE / name}.")

    plan, prereg_digest, cases, trials = confirm_d2._load(SOURCE)
    manifest = json.loads((SOURCE / "run/manifest.json").read_bytes())
    if (
        (plan["bootstrap_seed"], plan["bootstrap_draws"]) != (SEED, DRAWS)
        or manifest["status"] != "complete"
        or manifest["prereg_sha256"] != prereg_digest
        or manifest["attempts_sha256"] != SOURCE_HASHES["run/attempts.jsonl"]
        or manifest["model_digest"] != plan["model_digest"]
    ):
        raise ValueError("The source is not the registered and completed confirmation.")

    grades = {}
    for trial, line in zip(trials, inputs["run/attempts.jsonl"].splitlines(), strict=True):
        confirm_d2._record(grades, trial, json.loads(line))
    table = []
    for case, slot in product(cases, SLOTS):
        verdict = grades[case["id"]][slot]
        status = None if verdict is None else verdict.status
        if verdict is None:
            coverage = "skipped"
        else:
            coverage = "incomplete" if status in INCOMPLETE else "checked"
        table.append({
            "task_id": case["id"],
            "size_stratum": "equal" if case["leaves"][0] == case["leaves"][1] else "different",
            "slot": slot,
            "coverage": coverage,
            "verdict": status,
            "length": None if verdict is None else verdict.length,
            "excess": None if verdict is None else verdict.excess,
        })
    payload = b"".join((json.dumps(row, sort_keys=True) + "\n").encode("utf-8") for row in table)
    results = summarize(payload)
    original_analysis = json.loads(inputs["analysis.json"])
    for field, value in results.items():
        if field != "coverage_by_slot" and value != original_analysis[field]:
            raise ValueError(f"Derived {field} does not match the sealed analysis.")

    (PACKAGE / "outcomes.jsonl").write_bytes(payload)
    (PACKAGE / "analysis.json").write_bytes(json_bytes(results))
    (PACKAGE / "provenance.json").write_bytes(json_bytes({
        "format_version": 1,
        "model_digest": plan["model_digest"],
        "reference": {"distance": 2, "maximum_leaves": 8, "bootstrap_seed": SEED, "bootstrap_draws": DRAWS},
        "python_version_at_export": platform.python_version(),
        "source_sha256": {(SOURCE / name).as_posix(): hash_value for name, hash_value in SOURCE_HASHES.items()}
            | {f"{SOURCE.as_posix()}/{name}": hash_value for name, hash_value in plan["artifacts_sha256"].items()}
            | plan["source_sha256"],
        "package_sha256": {name: digest((PACKAGE / name).read_bytes()) for name in PACKAGE_FILES},
    }))
    return results


def reproduce():
    provenance = json.loads((PACKAGE / "provenance.json").read_bytes())
    if set(provenance["package_sha256"]) != set(PACKAGE_FILES):
        raise ValueError("The manifest must list exactly the expected package files.")
    for name, sha256_expected in provenance["package_sha256"].items():
        if digest((PACKAGE / name).read_bytes()) != sha256_expected:
            raise ValueError(f"Package SHA-256 mismatch for {name}.")
    results = summarize((PACKAGE / "outcomes.jsonl").read_bytes())
    if json_bytes(results) != (PACKAGE / "analysis.json").read_bytes():
        raise ValueError("Recomputed results differ from analysis.json.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify and reproduce the distance-two outcome table.")
    parser.add_argument("command", choices=("reproduce", "export-from-source"), default="reproduce", nargs="?")
    args = parser.parse_args()
    report = reproduce() if args.command == "reproduce" else export_from_source()
    print(json_bytes(report).decode("utf-8"), end="")
