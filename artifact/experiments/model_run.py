import argparse
import json
import os
import random
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic

from proof_length.algebra import parse_term
from proof_length.evaluate import FORWARD_PAIR, SLOTS, dump_json, evaluate, make_prompt

from .ollama import REQUEST_SECONDS, _capture, _request


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _digest(contents: bytes) -> str:
    return sha256(contents).hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    pending = path.with_suffix(".next")
    pending.write_bytes(dump_json(value).encode())
    os.replace(pending, path)


@contextmanager
def _run_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as handle:
        if os.name == "nt":
            from msvcrt import LK_NBLCK, locking

            handle.seek(0)
            locking(handle.fileno(), LK_NBLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, flock

            flock(handle, LOCK_EX | LOCK_NB)
        yield


def _model(name: str) -> dict:
    for row in _request("/api/tags")["models"]:
        if row["name"] == name:
            return row
    raise ValueError(f"The local server does not have the requested model {name}.")


def _model_in_memory(name: str) -> dict | None:
    for row in _request("/api/ps")["models"]:
        if row["name"] == name:
            keys = ("size", "size_vram", "digest", "context_length")
            return {key: row[key] for key in keys if key in row}
    return None


def _schedule(dataset: dict, seed: int) -> list[dict]:
    rng = random.Random(seed)
    seeds = iter(rng.sample(range(2**31), len(dataset["cases"]) * len(SLOTS)))
    schedule = []
    cap = dataset["max_leaves"]
    for task in dataset["cases"]:
        a, b = parse_term(task["a"], cap), parse_term(task["b"], cap)
        slots = list(SLOTS)
        rng.shuffle(slots)
        for slot in slots:
            start, goal = (a, b) if slot in FORWARD_PAIR else (b, a)
            schedule.append({
                "task_id": task["id"], "slot": slot, "seed": next(seeds),
                "prompt_sha256": _digest(make_prompt(start, goal, cap).encode()),
            })
    return schedule


def _prompts(dataset: dict, schedule: list[dict]) -> list[str]:
    cap = dataset["max_leaves"]
    cases = {task["id"]: task for task in dataset["cases"]}
    keys = [(row["task_id"], row["slot"]) for row in schedule]
    expected = {(case, slot) for case in cases for slot in SLOTS}
    if len(cases) != len(dataset["cases"]) or len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("A run requires one of each scheduled slot for every task.")
    if len({row["seed"] for row in schedule}) != len(schedule):
        raise ValueError("Sampling seeds must be distinct.")
    prompts = []
    for row in schedule:
        task = cases[row["task_id"]]
        a, b = parse_term(task["a"], cap), parse_term(task["b"], cap)
        start, goal = (a, b) if row["slot"] in FORWARD_PAIR else (b, a)
        prompt = make_prompt(start, goal, cap)
        if row["prompt_sha256"] != _digest(prompt.encode()):
            raise ValueError(f"Prompt hash differs for {row['task_id']}/{row['slot']}.")
        prompts.append(prompt)
    return prompts


def _append(log, row: dict) -> None:
    log.write((json.dumps(row, sort_keys=True) + "\n").encode())
    log.flush()
    os.fsync(log.fileno())


def _restore_attempts(log_path: Path, schedule: list[dict], manifest: dict) -> list[dict]:
    attempts = [json.loads(line) for line in log_path.read_bytes().splitlines()]
    if len(attempts) > len(schedule) or any(
        any(row.get(key) != value for key, value in slot.items())
        for row, slot in zip(attempts, schedule)
    ):
        raise ValueError("Saved attempts do not match the scheduled prefix.")
    reserved = manifest.pop("reserved_slot", None)
    if reserved is None:
        return attempts
    if attempts and reserved == schedule[len(attempts) - 1]:
        return attempts
    if len(attempts) < len(schedule) and reserved == schedule[len(attempts)]:
        row = {
            **reserved, "status": "provider_error", "raw": None,
            "error": "Prior execution ended after dispatch was reserved. Completion is unknown.",
        }
        with log_path.open("ab") as log:
            _append(log, row)
        attempts.append(row)
        return attempts
    raise ValueError("The reserved slot is inconsistent with the saved run.")


def _run_slots(
    directory: Path, manifest: dict, dataset: dict, prompts: list[str], seconds: int,
) -> dict:
    manifest_path = directory / "manifest.json"
    log_path = directory / "attempts.jsonl"
    schedule = manifest["scheduled_slots"]
    attempts = _restore_attempts(log_path, schedule, manifest)
    name = manifest["model"]["name"]
    started = monotonic()
    reason = "session_limit"
    with log_path.open("ab") as log:
        for slot, prompt in zip(schedule[len(attempts):], prompts[len(attempts):]):
            remaining = seconds - (monotonic() - started)
            if remaining <= 0:
                break
            manifest["reserved_slot"] = slot
            manifest["run_status"] = "started"
            _atomic_json(manifest_path, manifest)
            response = _capture({
                **manifest["request_config"], "prompt": prompt,
                "options": {**manifest["fixed_options"], "seed": slot["seed"]},
            }, min(REQUEST_SECONDS, remaining))
            row = {**slot, **response}
            _append(log, row)
            attempts.append(row)
            manifest.pop("reserved_slot")
            if manifest.get("observed_loaded_model") is None and row["status"] in ("ok", "truncated"):
                try:
                    manifest["observed_loaded_model"] = _model_in_memory(name)
                except (OSError, ValueError):
                    pass
            if len(attempts) % 4 == 0 or row["status"] in ("timeout", "provider_error"):
                print(f"{len(attempts)}/{len(schedule)} slots, last completion {row['status']}.", flush=True)
            if row["status"] in ("timeout", "provider_error"):
                reason = row["status"]
                break

    try:
        frozen = _model(name)["digest"] == manifest["model"]["digest"]
    except (OSError, ValueError):
        frozen = False
    complete = len(attempts) == len(schedule) and frozen
    manifest.update(
        completed_slots=len(attempts), model_digest_unchanged=frozen,
        run_status="complete" if complete else "incomplete",
        stop_reason="complete" if complete else reason if frozen else "snapshot_unconfirmed",
        elapsed_seconds=round(manifest.get("elapsed_seconds", 0) + monotonic() - started, 4),
        updated_utc=_timestamp(),
    )
    manifest["artifacts_sha256"]["attempts.jsonl"] = _digest(log_path.read_bytes())
    if complete:
        results = evaluate(dataset, attempts)
        _atomic_json(directory / "results.json", results)
        manifest["artifacts_sha256"]["results.json"] = _digest((directory / "results.json").read_bytes())
    _atomic_json(manifest_path, manifest)
    return {"status": manifest["run_status"], "slots": len(attempts), "reason": manifest["stop_reason"]}


def run(
    baseline: Path, destination: Path, name: str, digest_prefix: str, seconds: int,
    slot_limit: int, tasks_path: Path | None = None, seed: int = 20261130,
) -> dict:
    if not 0 < seconds <= 35 * 60 or not 0 < slot_limit <= 256:
        raise ValueError("Expected a session within 35 minutes and at most 256 planned slots.")
    base_bytes = (baseline / "manifest.json").read_bytes()
    base = json.loads(base_bytes)
    if (base["profile"], base["run_status"]) != ("schema", "complete"):
        raise ValueError("Use the completed full-term JSON Schema calibration as configuration.")
    if tasks_path is None:
        tasks_bytes = (baseline / "tasks.json").read_bytes()
        if _digest(tasks_bytes) != base["artifacts_sha256"]["tasks.json"]:
            raise ValueError("The baseline task file differs from its manifest.")
        dataset = json.loads(tasks_bytes)
        schedule = base["scheduled_slots"]
    else:
        tasks_bytes = tasks_path.read_bytes()
        dataset = json.loads(tasks_bytes)
        schedule = _schedule(dataset, seed)
    if not 0 < len(schedule) <= slot_limit:
        raise ValueError(f"Scheduled {len(schedule)} slots with an approved limit of {slot_limit}.")
    prompts = _prompts(dataset, schedule)

    model = _model(name)
    if not model["digest"].startswith(digest_prefix):
        raise ValueError(f"{name} does not match the expected snapshot {digest_prefix}.")
    config = {**base["request_config"], "model": name}
    root = Path(__file__).resolve().parents[1]
    files = (
        "experiments/model_run.py", "experiments/ollama.py",
        "proof_length/algebra.py", "proof_length/evaluate.py",
    )
    identity = {
        "protocol": "v0.3-full-terms-schema",
        "baseline_manifest_sha256": _digest(base_bytes),
        "server_version": _request("/api/version")["version"],
        "request_config": config,
        "fixed_options": base["fixed_options"],
        "scheduled_slots": schedule,
        "source_sha256": {file: _digest((root / file).read_bytes()) for file in files},
    }
    with _run_lock(destination):
        manifest_path = destination / "manifest.json"
        task_destination = destination / "tasks.json"
        log_path = destination / "attempts.jsonl"
        if task_destination.exists() and task_destination.read_bytes() != tasks_bytes:
            raise ValueError("The destination contains a different dataset.")
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_bytes())
            if manifest["model"]["digest"] != model["digest"] or any(
                manifest.get(key) != value for key, value in identity.items()
            ):
                raise ValueError("The destination belongs to a different immutable run.")
            if manifest["run_status"] == "complete":
                for file, digest in manifest["artifacts_sha256"].items():
                    if _digest((destination / file).read_bytes()) != digest:
                        raise ValueError(f"{file} differs from the completed run manifest.")
                return {"status": "complete", "slots": len(schedule), "reason": "already_complete"}
        else:
            if log_path.exists() and log_path.stat().st_size:
                raise ValueError("The destination contains responses without a manifest.")
            if not task_destination.exists():
                task_destination.write_bytes(tasks_bytes)
            log_path.touch(exist_ok=True)
            manifest = {
                **identity, "model": model, "started_utc": _timestamp(), "run_status": "started",
                "artifacts_sha256": {"tasks.json": _digest(tasks_bytes)},
            }
            _atomic_json(manifest_path, manifest)
        return _run_slots(destination, manifest, dataset, prompts, seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or resume a pinned local Ollama comparison.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--digest-prefix", required=True)
    parser.add_argument("--seconds", type=int, default=960)
    parser.add_argument("--slot-limit", type=int, default=48)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    print(dump_json(run(
        args.baseline, args.output, args.model, args.digest_prefix, args.seconds,
        args.slot_limit, args.tasks, args.seed,
    )), end="")


if __name__ == "__main__":
    main()
