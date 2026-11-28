"""Run or score the frozen distance-three feasibility pilot on local Ollama."""

import argparse
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
from statistics import mean, median, variance
import subprocess
from time import monotonic, sleep

from proof_length.evaluate import dump_json, evaluate

from .confirm_gpt_oss_d2_analysis import _policy_scores
from .confirm_gpt_oss_d2_io import atomic_json
from .confirm_gpt_oss_d2_run import INTEGRITY_ERRORS, STOP_STATUSES, SessionWindow, _collect, _finish, _snapshot_matches
from .confirm_gpt_oss_d2_supervise import CREATE_NO_WINDOW, _local_version
from .model_run import _digest, _prompts, _restore_attempts, _run_lock, _timestamp
from .replication_gpt_oss_d3_design import PILOT
from .replication_gpt_oss_d3_design import _frozen as _frozen_design
from .replication_pilot_design import _validate
from .replication_pilot_run import PROJECT, _check_checkpoint, _valid_record


def _inputs(output: Path) -> tuple[dict, str, dict, list[dict]]:
    artifacts, design = _frozen_design()
    for name, payload in artifacts.items():
        _validate(output / name, payload)
    return (design, _digest(artifacts["design.json"]), json.loads(artifacts["tasks.json"]),
            json.loads(artifacts["schedule.json"]))


def _manifest(location: Path, design: dict, design_sha: str) -> dict:
    path = location / "manifest.json"
    fixed_deadline = design.get("collection_deadline_utc")
    identity = {"protocol": design["protocol"], "design_sha256": design_sha, "model_digest": design["model"]["digest"],
                "server_version": design["server_version"], "planned_slots": design["slot_count"]}
    if path.is_file():
        state = json.loads(path.read_bytes())
        if any(state.get(name) != value for name, value in identity.items()):
            raise ValueError("The checkpoint belongs to a different design or model.")
        if (state["status"] not in {"incomplete", "complete"}
                or state["charged_requests"] != state["recorded_slots"]
                or not 0 <= state["recorded_slots"] <= design["slot_count"]
                or (fixed_deadline is not None and state["deadline_utc"] != fixed_deadline)):
            raise ValueError("The checkpoint has invalid counters or status.")
        return state
    log = location / "attempts.jsonl"
    if (log.is_file() and log.stat().st_size) or (location / "pending.json").exists():
        raise ValueError("An abandoned journal has no matching pilot checkpoint.")
    location.mkdir(exist_ok=True)
    log.touch(exist_ok=True)
    now = datetime.now(timezone.utc)
    state = {
        **identity, "status": "incomplete", "reason": "started", "started_utc": _timestamp(),
        "deadline_utc": fixed_deadline or (now + timedelta(seconds=design["recommended_active_budget_seconds"])).isoformat(),
        "recorded_slots": 0, "charged_requests": 0, "uncertain_requests": 0,
        "attempts_sha256": _digest(b""), "elapsed_seconds": 0.0,
    }
    atomic_json(path, state)
    return state


@contextmanager
def _local_server(location: Path, window: SessionWindow, model_tag: str):
    if _local_version() is not None:
        yield
        return
    executable = shutil.which("ollama")
    if executable is None:
        raise RuntimeError("The local Ollama executable is unavailable.")
    environment = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_NO_CLOUD": "1",
                   "OLLAMA_NUM_PARALLEL": "1"}
    with (location / "ollama.log").open("ab") as stream:
        process = subprocess.Popen([executable, "serve"], env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW)
        try:
            ready_by = monotonic() + min(35.0, window.available())
            while monotonic() < ready_by and process.poll() is None:
                if _local_version() is not None:
                    yield
                    return
                sleep(1)
            raise RuntimeError("The local Ollama server did not start within the pilot window.")
        finally:
            if process.poll() is None:
                try:
                    subprocess.run([executable, "stop", model_tag], env=environment, timeout=6,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def _snapshot_issue(design: dict, window: SessionWindow) -> str | None:
    try:
        matches = _snapshot_matches(design, window)
    except (OSError, ValueError, KeyError):
        return "snapshot_unconfirmed"
    return None if matches else "model_or_server_drift"


def collect(output: Path, load_inputs: Callable[[Path], tuple[dict, str, dict, list[dict]]]) -> dict:
    started = monotonic()
    with _run_lock(output):
        design, fingerprint, dataset, schedule = load_inputs(output)
        location = output / "run"
        manifest = _manifest(location, design, fingerprint)
        if manifest["reason"] in INTEGRITY_ERRORS:
            raise ValueError("An integrity failure prevents resuming this pilot.")
        _check_checkpoint(location, manifest)
        journal, pending = location / "attempts.jsonl", location / "pending.json"
        reservation = json.loads(pending.read_bytes()) if pending.is_file() else {}
        rows = _restore_attempts(journal, schedule, reservation)
        for row in rows:
            _valid_record(row)
        if manifest["status"] == "complete":
            return manifest
        atomic_json(pending, {})
        deadline = datetime.fromisoformat(manifest["deadline_utc"])
        window = SessionWindow(started + design["recommended_active_budget_seconds"], deadline)
        if (reason := window.stop_reason()) is not None:
            return _finish(location, manifest, rows, reason, started)
        prompts = _prompts(dataset, schedule)
        with _local_server(location, window, design["model"]["tag"]):
            if (issue := _snapshot_issue(design, window)) is not None:
                return _finish(location, manifest, rows, issue, started)
            consecutive_errors = 0
            while True:
                before = len(rows)
                reason = _collect(journal, pending, design, schedule, prompts, rows, window, len(schedule))
                if reason not in STOP_STATUSES:
                    break
                consecutive_errors = consecutive_errors + 1 if len(rows) == before + 1 else 1
                if consecutive_errors == 3 or (issue := _snapshot_issue(design, window)) is not None:
                    break
            try:
                load_inputs(output)
            except (OSError, ValueError):
                return _finish(location, manifest, rows, "inputs_changed", started)
            issue = issue or _snapshot_issue(design, window)
            if issue is not None:
                reason = issue
            elif len(rows) == len(schedule):
                reason = "complete"
            return _finish(location, manifest, rows, reason, started)


def run(output: Path) -> dict:
    return collect(output, _inputs)


def analyze(output: Path) -> dict:
    with _run_lock(output):
        design, fingerprint, dataset, schedule = _inputs(output)
        location = output / "run"
        checkpoint = location / "manifest.json"
        if not checkpoint.is_file():
            return {"status": "not_started", "recorded_slots": 0, "planned_slots": len(schedule)}
        manifest = json.loads(checkpoint.read_bytes())
        if manifest["design_sha256"] != fingerprint or manifest["model_digest"] != design["model"]["digest"]:
            raise ValueError("The journal belongs to a different design or model.")
        _check_checkpoint(location, manifest)
        if manifest["status"] != "complete":
            return {name: manifest[name] for name in ("status", "reason", "recorded_slots", "planned_slots")}
        rows = [json.loads(line) for line in (location / "attempts.jsonl").read_bytes().splitlines()]
        for slot, actual in zip(schedule, rows, strict=True):
            if any(actual.get(name) != value for name, value in slot.items()):
                raise ValueError("The complete journal does not match the scheduled slots.")
        result = evaluate(dataset, rows)
        scores = result["tasks"]
        task_by_id = {task["id"]: task for task in scores}
        strata = {"equal_leaves": [], "unequal_leaves": []}
        for case in dataset["cases"]:
            group = "equal_leaves" if case["leaves"][0] == case["leaves"][1] else "unequal_leaves"
            strata[group].append(task_by_id[case["id"]]["attempts"])
        variance_by_stratum = {}
        for group, attempts in strata.items():
            policies = [_policy_scores(task) for task in attempts]
            variance_by_stratum[group] = {
                "mixed_minus_forward": variance(mixed - forward for forward, _, mixed in policies),
                "mixed_minus_reverse": variance(mixed - reverse for _, reverse, mixed in policies),
            }
        timings = [row["wall_seconds"] for row in rows if isinstance(row.get("wall_seconds"), (int, float))]
        summary = {
            "status": "complete", "design_sha256": fingerprint, "attempts_sha256": manifest["attempts_sha256"],
            "tasks": len(scores), "recorded_slots": len(rows),
            "tasks_with_shortest_chain": sum(any(a["excess"] == 0 for a in task["attempts"].values()) for task in scores),
            "tasks_with_valid_chain": sum(any(a["excess"] is not None for a in task["attempts"].values()) for task in scores),
            "verdict_counts": result["status_counts"], "transport_counts": dict(Counter(row["status"] for row in rows)),
            "recorded_call_timings": {"count": len(timings), "mean_seconds": mean(timings) if timings else None,
                                      "median_seconds": median(timings) if timings else None},
            "paired_variance_by_stratum": variance_by_stratum,
            "strategy_descriptives": {
                name: result["two_attempt"][name] for name in ("forward_repeat", "reverse_repeat", "mixed")
            },
        }
        atomic_json(output / "analysis.json", summary)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "analyze"))
    args = parser.parse_args()
    output = PROJECT / PILOT
    if args.action == "run":
        state = run(output)
        result = analyze(output) if state["status"] == "complete" else state
    else:
        result = analyze(output)
    print(dump_json(result), end="")


if __name__ == "__main__":
    main()
