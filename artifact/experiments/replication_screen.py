"""Screen one pinned local model on the frozen distance-two calibration tasks."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import monotonic

from proof_length.evaluate import dump_json, evaluate

from .model_run import _append, _atomic_json, _digest, _prompts, _restore_attempts, _run_lock, _timestamp
from .ollama import REQUEST_SECONDS, _capture, _request
from .replication_pilot_run import PROJECT, _reserve, _valid_record, _verify_files


CALIBRATION = "replication-calibration-v0.1"
PILOT_CONFIG = "replication-pilot-v0.1/prereg.json"
SOURCE_FILES = (
    f"{CALIBRATION}/manifest.json", f"{CALIBRATION}/tasks.json", f"{CALIBRATION}/schedule.json",
    PILOT_CONFIG, "experiments/replication_screen.py", "experiments/replication_pilot_run.py",
    "experiments/model_run.py", "experiments/ollama.py", "proof_length/algebra.py", "proof_length/evaluate.py",
)
LIMITS = {"pairs": 20, "slots": 80, "seconds": 25 * 60, "request_seconds": REQUEST_SECONDS,
          "minimum_optimal_pairs": 4, "maximum_transport_failures": 4}
TRANSPORT_FAILURES = {"timeout", "provider_error"}


def _inputs(files: dict[str, bytes]) -> tuple[dict, list[dict], list[str]]:
    artifacts = json.loads(files[f"{CALIBRATION}/manifest.json"])["artifacts_sha256"]
    for name in ("tasks.json", "schedule.json"):
        if _digest(files[f"{CALIBRATION}/{name}"]) != artifacts[name]:
            raise ValueError(f"Calibration artifact does not match its original manifest: {name}.")
    dataset = json.loads(files[f"{CALIBRATION}/tasks.json"])
    cases = [case for case in dataset["cases"] if case["minimum"] == 2]
    strata = Counter(case["leaves"][0] == case["leaves"][1] for case in cases)
    if len({case["component_sha256"] for case in cases}) != LIMITS["pairs"] or strata != {True: 10, False: 10}:
        raise ValueError("Expected 20 distinct distance-two components in the two fixed strata.")
    ids = {case["id"] for case in cases}
    schedule = [slot for slot in json.loads(files[f"{CALIBRATION}/schedule.json"]) if slot["task_id"] in ids]
    if len(schedule) != LIMITS["slots"]:
        raise ValueError("The calibration subset requires the original 80 scheduled slots.")
    subset = {**dataset, "cases": cases}
    return subset, schedule, _prompts(subset, schedule)


def _request_config(pilot: dict, model: dict) -> dict:
    config = {**pilot["request_config"], "model": model["tag"]}
    if "think" in model:
        config["think"] = model["think"]
    return config


def prepare(output: Path, tag: str, digest: str, think: str | None) -> dict:
    if not re.fullmatch(r"[\w./-]+:[\w.-]+", tag, re.ASCII) or tag.endswith("-cloud"):
        raise ValueError("Use an explicit local Ollama tag.")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Use the full model manifest SHA-256.")
    model = {"tag": tag, "digest": digest}
    if think is not None:
        model["think"] = False if think == "off" else think
    files = {name: (PROJECT / name).read_bytes() for name in SOURCE_FILES}
    _inputs(files)
    pilot = json.loads(files[PILOT_CONFIG])
    plan = {
        "model": model, "server_version": pilot["server_version"], "limits": LIMITS,
        "request_config": _request_config(pilot, model), "fixed_options": pilot["fixed_options"],
        "source_sha256": {name: _digest(payload) for name, payload in files.items()},
    }
    with _run_lock(output):
        path = output / "prereg.json"
        if path.exists():
            previous = json.loads(path.read_bytes())
            if {key: value for key, value in previous.items() if key != "prepared_utc"} != plan:
                raise ValueError("The existing calibration preregistration differs.")
        else:
            _atomic_json(path, {**plan, "prepared_utc": _timestamp()})
        payload = path.read_bytes()
    return {"prereg_sha256": _digest(payload), "model": model, "limits": LIMITS}


def _load(output: Path) -> tuple[dict, str, dict, list[dict], list[str]]:
    payload = (output / "prereg.json").read_bytes()
    plan = json.loads(payload)
    if plan["limits"] != LIMITS or set(plan["source_sha256"]) != set(SOURCE_FILES):
        raise ValueError("The preregistration does not match the calibration criteria and source list.")
    files = _verify_files(PROJECT, plan["source_sha256"])
    pilot = json.loads(files[PILOT_CONFIG])
    if (plan["server_version"] != pilot["server_version"] or plan["fixed_options"] != pilot["fixed_options"]
            or plan["request_config"] != _request_config(pilot, plan["model"])):
        raise ValueError("The calibration request differs from the fixed pilot configuration.")
    return plan, _digest(payload), *_inputs(files)


def _snapshot_matches(plan: dict) -> bool:
    version = _request("/api/version", timeout=2)["version"]
    snapshots = _request("/api/tags", timeout=2)["models"]
    model = plan["model"]
    return version == plan["server_version"] and any(
        row["name"] == model["tag"] and row["digest"] == model["digest"] for row in snapshots
    )


def _score(dataset: dict, rows: list[dict]) -> dict:
    evaluation = evaluate(dataset, rows)
    optimal_pairs = [case["id"] for case in evaluation["tasks"]
                     if any(attempt["excess"] == 0 for attempt in case["attempts"].values())]
    valid_pairs = [case["id"] for case in evaluation["tasks"]
                   if any(attempt["excess"] is not None for attempt in case["attempts"].values())]
    return {"optimal_pairs": optimal_pairs, "valid_pairs": valid_pairs,
            "verdicts": evaluation["status_counts"]}


def _analysis(output: Path) -> dict:
    plan, digest, dataset, schedule, _ = _load(output)
    manifest = json.loads((output / "run/manifest.json").read_bytes())
    if manifest["prereg_sha256"] != digest:
        raise ValueError("The log is bound to a different preregistration.")
    log = output / "run/attempts.jsonl"
    rows = _restore_attempts(log, schedule, {})
    for row in rows:
        _valid_record(row)
    complete = manifest["status"] == "complete"
    if manifest["status"] != "running" and (manifest["recorded_slots"] != len(rows)
            or manifest["attempts_sha256"] != _digest(log.read_bytes())):
        raise ValueError("The stored responses do not match the final checkpoint.")
    failures = sum(row["status"] in TRANSPORT_FAILURES for row in rows)
    count_by_transport = dict(Counter(row["status"] for row in rows))
    report = {"prereg_sha256": digest, "model": plan["model"], "recorded_slots": len(rows),
              "transport": count_by_transport, "transport_failures": failures,
              "reason": manifest["reason"], "elapsed_seconds": manifest.get("elapsed_seconds"),
              "decision": "incomplete"}
    if manifest["status"] == "running":
        pending = log.with_name("pending.json")
        reserved = json.loads(pending.read_bytes()).get("reserved_slot") if pending.exists() else None
        report["reason"] = "run_interrupted"
        if reserved is not None and len(rows) < len(schedule) and reserved == schedule[len(rows)]:
            report["uncertain_slot"] = reserved
    if complete:
        if len(rows) != LIMITS["slots"] or not manifest["snapshot_verified"]:
            raise ValueError("A complete calibration requires every slot and the pinned snapshot.")
        report.update(_score(dataset, rows))
        if failures > LIMITS["maximum_transport_failures"]:
            report["decision"] = "too_many_transport_failures"
        else:
            report["decision"] = ("passed" if len(report["optimal_pairs"]) >= LIMITS["minimum_optimal_pairs"]
                                  else "below_threshold")
    return report


def _write_report(output: Path) -> dict:
    report = _analysis(output)
    _atomic_json(output / "analysis.json", report)
    return report


def analyze(output: Path) -> dict:
    with _run_lock(output):
        return _write_report(output)


def run(output: Path) -> dict:
    with _run_lock(output):
        started = monotonic()
        deadline = started + LIMITS["seconds"]
        plan, digest, _, schedule, prompts = _load(output)
        location = output / "run"
        manifest = location / "manifest.json"
        logfile = location / "attempts.jsonl"
        pending = location / "pending.json"
        if manifest.exists():
            return _write_report(output)
        if (logfile.exists() and logfile.stat().st_size) or pending.exists():
            raise ValueError("Calibration has untracked previous attempts. Use a fresh version for a new run.")
        if not _snapshot_matches(plan):
            raise ValueError("The local server or model digest differs from the preregistration.")
        location.mkdir(exist_ok=True)
        logfile.touch()
        checkpoint = {"prereg_sha256": digest, "started_utc": _timestamp(), "status": "running", "reason": "started"}
        _atomic_json(manifest, checkpoint)
        failures = recorded = 0
        reason = "complete"
        with logfile.open("ab") as log:
            for slot, prompt in zip(schedule, prompts, strict=True):
                if deadline - monotonic() < REQUEST_SECONDS + 8:
                    reason = "time_limit"
                    break
                _reserve(pending, slot)
                if deadline - monotonic() < REQUEST_SECONDS + 8:
                    _atomic_json(pending, {})
                    reason = "time_limit"
                    break
                row = {**slot, **_capture({**plan["request_config"], "prompt": prompt,
                                          "options": {**plan["fixed_options"], "seed": slot["seed"]}}, REQUEST_SECONDS)}
                _valid_record(row)
                _append(log, row)
                _atomic_json(pending, {})
                recorded += 1
                failures += row["status"] in TRANSPORT_FAILURES
                if recorded % 8 == 0 or row["status"] in TRANSPORT_FAILURES:
                    print(f"{recorded}/{LIMITS['slots']} slots recorded, {failures} transport failures.", flush=True)
                if failures > LIMITS["maximum_transport_failures"]:
                    reason = "transport_failure_limit"
                    break
        try:
            verified = _snapshot_matches(plan) and _load(output)[1] == digest
        except (OSError, ValueError):
            verified = False
        if not verified:
            reason = "snapshot_or_inputs_unconfirmed"
        checkpoint.update(status="complete" if verified and recorded == len(schedule) else "incomplete",
                          reason=reason, snapshot_verified=verified, ended_utc=_timestamp(),
                          elapsed_seconds=round(monotonic() - started, 4), recorded_slots=recorded,
                          attempts_sha256=_digest(logfile.read_bytes()))
        _atomic_json(manifest, checkpoint)
        return _write_report(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--model", required=True)
            command.add_argument("--digest", required=True)
            command.add_argument("--think", choices=("off", "low", "medium", "high"))
    args = parser.parse_args()
    if args.command == "prepare":
        summary = prepare(args.output, args.model, args.digest, args.think)
    else:
        summary = run(args.output) if args.command == "run" else analyze(args.output)
    print(dump_json(summary), end="")


if __name__ == "__main__":
    main()
