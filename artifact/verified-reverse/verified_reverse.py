import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import mean
import sys


PACKAGE = Path(__file__).resolve().parent
REVERSE = Path("confirm-reverse-v0.1")
POLICIES = ("fixed_forward", "mixed", "fixed_reverse")
STRATA = ("equal", "different")
TASKS = tuple(f"c{i:03d}" for i in range(1, 401))
SEEDS = {"fixed_forward": 20261204, "fixed_reverse": 20261205}
DRAWS = 10_000
ROWS = {"task_id", "size_stratum", *POLICIES}
FILES = ("README.md", "analysis.json", "outcomes.jsonl", "verified_reverse.py")
SOURCE_HASHES = {
    "confirm-d2-v0.1/prereg.json": "fea122be904192f1336a790dc532cd49056dba596279306e85e161f015860274",
    "confirm-d2-v0.1/run/attempts.jsonl": "7bfdc54bd2d8e797e6ff252244f51fd775d28ce6f4689ef59a149f9853781cd9",
    "confirm-d2-v0.1/analysis.json": "b87c9750d7a95d11e2035cd2209dc387d94f4eb1dffaf71167f75c06b38dae66",
    "confirm-reverse-v0.1/prereg.json": "c7c4703ed3db95eb60218d6b2963abebad392c3bee1516d70a56b1afcb24492e",
    "confirm-reverse-v0.1/run/attempts.jsonl": "6647f1c5e6f84ec82ae5a3d964964b84e7e56e2968eb76bf97fb7827dc3ec5fe",
    "confirm-reverse-v0.1/analysis.json": "94fc84f40a786e8de6c93b6d10bac76df524265881ec4651f62f26832f1a1f9b",
}


def digest(payload):
    return sha256(payload).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def read_table(payload):
    strata = {name: [] for name in STRATA}
    for task, line in zip(TASKS, payload.splitlines(), strict=True):
        row = json.loads(line)
        if (
            set(row) != ROWS
            or row["task_id"] != task
            or row["size_stratum"] not in strata
            or any(type(row[policy]) is not bool for policy in POLICIES)
        ):
            raise ValueError(f"Expected all three Boolean outcomes for {task}.")
        strata[row["size_stratum"]].append(row)
    if any(len(group) != 200 for group in strata.values()):
        raise ValueError("Expected 200 tasks in each size stratum.")
    return strata


def percentile(samples, fraction):
    offset = fraction * (len(samples) - 1)
    index = int(offset)
    return samples[index] + (offset - index) * (samples[index + 1] - samples[index])


def compare(strata, baseline):
    against_reverse = baseline == "fixed_reverse"
    measured_policies = POLICIES if against_reverse else POLICIES[:2]
    only_baseline = "only_reverse" if against_reverse else "only_fixed"
    per_stratum = {}
    paired_deltas = []
    for stratum, group in strata.items():
        joint = Counter((row[baseline], row["mixed"]) for row in group)
        paired_deltas.append([int(row["mixed"]) - int(row[baseline]) for row in group])
        per_stratum[stratum] = {
            "pairs": len(group),
            **{policy: mean(row[policy] for row in group) for policy in measured_policies},
            "joint_outcomes": {
                "both": joint[True, True],
                only_baseline: joint[True, False],
                "only_mixed": joint[False, True],
                "neither": joint[False, False],
            },
        }

    random = Random(SEEDS[baseline])
    draws = sorted(
        mean(mean(random.choices(group, k=len(group))) for group in paired_deltas)
        for _ in range(DRAWS)
    )
    return {
        **{policy: mean(group[policy] for group in per_stratum.values()) for policy in measured_policies},
        "difference": mean(mean(group) for group in paired_deltas),
        "interval_95": [percentile(draws, bound) for bound in (0.025, 0.975)],
        "by_size": per_stratum,
    }


def summarize(payload):
    strata = read_table(payload)
    return {
        "pairs": sum(map(len, strata.values())),
        "optimal_counts": {
            policy: sum(row[policy] for group in strata.values() for row in group)
            for policy in POLICIES
        },
        "comparisons": {baseline: compare(strata, baseline) for baseline in SEEDS},
    }


def export_from_source():
    # Only source export needs the original project and pinned verification code.
    sys.path.insert(0, str(Path.cwd()))
    from experiments import confirm_reverse

    inputs = {name: Path(name).read_bytes() for name in SOURCE_HASHES}
    for name, payload in inputs.items():
        if digest(payload) != SOURCE_HASHES[name]:
            raise ValueError(f"Unexpected source SHA-256 for {name}.")
    control, prereg = confirm_reverse._design(REVERSE)
    run = REVERSE / "run"
    manifest = json.loads((run / "manifest.json").read_bytes())
    if (
        manifest["status"] != "complete"
        or manifest["prereg_sha256"] != prereg
        or manifest["attempts_sha256"] != SOURCE_HASHES["confirm-reverse-v0.1/run/attempts.jsonl"]
        or manifest["model_digest"] != control.prereg["model_digest"]
    ):
        raise ValueError("The secondary analysis requires the pinned complete run.")
    confirm_reverse._check_checkpoint(run / "attempts.jsonl", manifest)
    rows = [json.loads(line) for line in inputs["confirm-reverse-v0.1/run/attempts.jsonl"].splitlines()]
    if len(rows) != len(control.trials):
        raise ValueError("The reverse run does not cover all registered slots.")
    grades = confirm_reverse._replay(control, rows)
    optimal = confirm_reverse._optimal
    table = []
    for case in control.cases:
        task = case["id"]
        first, second, shared_reverse = (control.previous[task][slot] for slot in ("F1", "F2", "R1"))
        table.append({
            "task_id": task,
            "size_stratum": "equal" if case["leaves"][0] == case["leaves"][1] else "different",
            "fixed_forward": optimal(first) or optimal(second),
            "mixed": optimal(first) or optimal(shared_reverse),
            "fixed_reverse": optimal(grades[task]["R1"]) or optimal(grades[task]["R2"]),
        })
    payload = b"".join((json.dumps(row, sort_keys=True) + "\n").encode("utf-8") for row in table)
    results = summarize(payload)
    baseline_analysis = json.loads(inputs["confirm-d2-v0.1/analysis.json"])
    control_analysis = json.loads(inputs["confirm-reverse-v0.1/analysis.json"])
    if results["comparisons"] != {
        "fixed_forward": baseline_analysis["comparisons"]["optimal"],
        "fixed_reverse": control_analysis["comparison"],
    }:
        raise ValueError("The independent table analysis disagrees with the sealed results.")
    (PACKAGE / "outcomes.jsonl").write_bytes(payload)
    (PACKAGE / "analysis.json").write_bytes(json_bytes(results))
    (PACKAGE / "provenance.json").write_bytes(json_bytes({
        "format_version": 1,
        "model_digest": control.prereg["model_digest"],
        "reference": {"distance": 2, "maximum_leaves": 8, "bootstrap_seeds": SEEDS, "bootstrap_draws": DRAWS},
        "python_version_at_export": platform.python_version(),
        "source_sha256": SOURCE_HASHES | {"confirm-reverse-v0.1/schedule.json": control.prereg["schedule_sha256"]},
        "replay_code_sha256": {
            name: digest(Path(name).read_bytes())
            for name in ("experiments/confirm_d2.py", "experiments/confirm_reverse.py", "proof_length/evaluate.py")
        },
        "package_sha256": {name: digest((PACKAGE / name).read_bytes()) for name in FILES},
    }))
    return results


def reproduce():
    provenance = json.loads((PACKAGE / "provenance.json").read_bytes())
    if set(provenance["package_sha256"]) != set(FILES):
        raise ValueError("The manifest must list exactly the expected package files.")
    for name, expected in provenance["package_sha256"].items():
        if digest((PACKAGE / name).read_bytes()) != expected:
            raise ValueError(f"Package SHA-256 mismatch for {name}.")
    results = summarize((PACKAGE / "outcomes.jsonl").read_bytes())
    if json_bytes(results) != (PACKAGE / "analysis.json").read_bytes():
        raise ValueError("Recomputed results differ from analysis.json.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify and reproduce the three-policy outcome table.")
    parser.add_argument("command", choices=("reproduce", "export-from-source"), default="reproduce", nargs="?")
    args = parser.parse_args()
    report = reproduce() if args.command == "reproduce" else export_from_source()
    print(json_bytes(report).decode("utf-8"), end="")
