import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

from proof_length.algebra import MAX_LEAVES
from proof_length.evaluate import dump_json

from .confirm_gpt_oss_d2_io import atomic_json as _atomic_json, reserve as _reserve
from .model_run import _append, _digest, _prompts, _restore_attempts, _run_lock, _timestamp
from .ollama import _request
from .replication_chat_screen import ENDPOINT, REQUEST_SECONDS, _capture_chat
from .replication_pilot_run import PROJECT, _check_checkpoint, _valid_record, _verify_files


SESSION_SECONDS = 25 * 60
SESSION_RESERVE_SECONDS = 15
PROGRESS_EVERY = 16
TASK_COUNT = 800
SLOT_COUNT = 3200
STOP_STATUSES = {"timeout", "provider_error"}
INTEGRITY_ERRORS = {"model_or_server_drift", "inputs_changed"}
UNCERTAIN_ERROR = "Prior execution ended after dispatch was reserved. Completion is unknown."


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class SessionWindow:
    local_end: float
    global_end: datetime

    def available(self) -> float:
        return min(self.local_end - monotonic(), (self.global_end - _now_utc()).total_seconds())

    def stop_reason(self) -> str | None:
        needed = REQUEST_SECONDS + SESSION_RESERVE_SECONDS
        if (self.global_end - _now_utc()).total_seconds() < needed:
            return "global_deadline"
        if self.local_end - monotonic() < needed:
            return "session_time_limit"
        return None


def _load(output: Path) -> tuple[dict, str, dict, list[dict]]:
    from .confirm_gpt_oss_d2_design import load

    return load(output)


def _verify_inputs(output: Path, plan: dict, prereg_sha: str) -> None:
    if _digest((output / "prereg.json").read_bytes()) != prereg_sha:
        raise ValueError("The GPT-OSS preregistration hash changed.")
    _verify_files(PROJECT, plan["source_sha256"])
    _verify_files(output, plan["artifacts_sha256"])


def _check_plan(plan: dict, dataset: dict, schedule: list[dict]) -> datetime:
    request = plan["request_config"]
    deadline = datetime.fromisoformat(plan["run_deadline_utc"])
    if (
        not plan["protocol"] or plan["endpoint"] != ENDPOINT
        or request.get("model") != plan["model"]["tag"] or request.get("think") != plan["model"]["think"]
        or request.get("stream") is not False or plan["request_timeout_seconds"] != REQUEST_SECONDS
        or plan["session_limit_seconds"] != SESSION_SECONDS or deadline.utcoffset() != timedelta(0)
        or plan["task_count"] != TASK_COUNT or len(dataset["cases"]) != TASK_COUNT
        or plan["slot_count"] != SLOT_COUNT or len(schedule) != SLOT_COUNT
        or dataset.get("max_leaves", MAX_LEAVES) != MAX_LEAVES
    ):
        raise ValueError("The GPT-OSS design has a different endpoint, snapshot, budget or slot count.")
    return deadline


def _snapshot_matches(plan: dict, window: SessionWindow) -> bool:
    def lookup(endpoint: str) -> dict:
        remaining = window.available()
        if remaining <= 0:
            raise TimeoutError("No wall time remains to verify the local snapshot.")
        return _request(endpoint, timeout=min(5, remaining))

    version = lookup("/api/version")["version"]
    models = lookup("/api/tags")["models"]
    return version == plan["server_version"] and any(
        model["name"] == plan["model"]["tag"] and model["digest"] == plan["model"]["digest"]
        for model in models
    )


def _open_manifest(location: Path, plan: dict, prereg_sha: str) -> dict:
    path = location / "manifest.json"
    logfile = location / "attempts.jsonl"
    identity = {
        "protocol": plan["protocol"], "prereg_sha256": prereg_sha, "endpoint": ENDPOINT,
        "model_digest": plan["model"]["digest"], "server_version": plan["server_version"],
        "planned_slots": SLOT_COUNT,
    }
    if path.exists():
        meta = json.loads(path.read_bytes())
        if any(meta.get(key) != value for key, value in identity.items()):
            raise ValueError("The saved run does not match the pinned GPT-OSS design.")
        if meta["reason"] in INTEGRITY_ERRORS:
            raise ValueError(f"The GPT-OSS run records a terminal integrity error: {meta['reason']}.")
        recorded = meta["recorded_slots"]
        if (meta["status"] not in {"complete", "incomplete"} or meta["charged_requests"] != recorded
                or not 0 <= recorded <= SLOT_COUNT):
            raise ValueError("The saved run counters do not match the pinned schedule.")
        return meta

    if (logfile.exists() and logfile.stat().st_size) or (location / "pending.json").exists():
        raise ValueError("The GPT-OSS run contains untracked responses or a reservation.")
    location.mkdir(exist_ok=True)
    logfile.touch(exist_ok=True)
    stamp = _timestamp()
    meta = {
        **identity, "status": "incomplete", "reason": "started", "started_utc": stamp, "updated_utc": stamp,
        "recorded_slots": 0, "charged_requests": 0, "uncertain_requests": 0,
        "attempts_sha256": _digest(b""), "elapsed_seconds": 0.0,
    }
    _atomic_json(path, meta)
    return meta


def _finish(location: Path, meta: dict, rows: list[dict], reason: str, started: float) -> dict:
    complete = reason == "complete"
    meta.update(
        status="complete" if complete else "incomplete", reason=reason, recorded_slots=len(rows),
        charged_requests=len(rows), uncertain_requests=sum(row.get("error") == UNCERTAIN_ERROR for row in rows),
        attempts_sha256=_digest((location / "attempts.jsonl").read_bytes()), updated_utc=_timestamp(),
        elapsed_seconds=round(meta["elapsed_seconds"] + monotonic() - started, 4),
    )
    _atomic_json(location / "manifest.json", meta)
    return meta


def _collect(
    logfile: Path, pending: Path, plan: dict, schedule: list[dict], prompts: list[str], rows: list[dict],
    window: SessionWindow, limit: int,
) -> str:
    spent = 0
    with logfile.open("ab") as log:
        for slot, prompt in zip(schedule[len(rows):], prompts[len(rows):], strict=True):
            if spent >= limit:
                return "session_request_limit"
            reason = window.stop_reason()
            if reason is not None:
                return reason
            options = {**plan["fixed_options"], "seed": slot["seed"]}
            _reserve(pending, slot)
            reason = window.stop_reason()
            if reason is not None:
                _atomic_json(pending, {})
                return reason
            row = {**slot, **_capture_chat(plan["request_config"], prompt, options)}
            _valid_record(row)
            _append(log, row)
            rows.append(row)
            _atomic_json(pending, {})
            spent += 1
            if len(rows) % PROGRESS_EVERY == 0:
                print(json.dumps({"recorded_slots": len(rows), "planned_slots": len(schedule)}), flush=True)
            if row["status"] in STOP_STATUSES:
                return row["status"]
    return "complete"


def run(output: Path, seconds: int, requests: int | None = None) -> dict:
    if (not REQUEST_SECONDS <= seconds <= SESSION_SECONDS or (requests is not None and requests <= 0)):
        raise ValueError(f"Expected a positive request limit and a session of {REQUEST_SECONDS} to {SESSION_SECONDS} seconds.")
    started = monotonic()
    if not (output / "prereg.json").is_file():
        raise ValueError("A fixed preregistration is required before the GPT-OSS run.")
    with _run_lock(output):
        plan, prereg_sha, dataset, schedule = _load(output)
        _verify_inputs(output, plan, prereg_sha)
        window = SessionWindow(started + seconds, _check_plan(plan, dataset, schedule))
        prompts = _prompts({**dataset, "max_leaves": MAX_LEAVES}, schedule)
        location = output / "run"
        logfile = location / "attempts.jsonl"
        pending = location / "pending.json"
        meta = _open_manifest(location, plan, prereg_sha)
        _check_checkpoint(location, meta)
        cursor = json.loads(pending.read_bytes()) if pending.exists() else {}
        rows = _restore_attempts(logfile, schedule, cursor)
        for row in rows:
            _valid_record(row)
        if meta["status"] == "complete":
            if len(rows) != len(schedule):
                raise ValueError("A complete run must have the full scheduled journal.")
            return meta

        _atomic_json(pending, {})
        if len(rows) < len(schedule) and (reason := window.stop_reason()) is not None:
            return _finish(location, meta, rows, reason, started)
        try:
            initial_match = _snapshot_matches(plan, window)
        except (OSError, ValueError):
            return _finish(location, meta, rows, "snapshot_unconfirmed", started)
        if not initial_match:
            return _finish(location, meta, rows, "preflight_snapshot_mismatch", started)

        reason = _collect(logfile, pending, plan, schedule, prompts, rows, window, requests or len(schedule))
        try:
            if not _snapshot_matches(plan, window):
                reason = "model_or_server_drift"
        except (OSError, ValueError):
            reason = "snapshot_unconfirmed"
        try:
            _verify_inputs(output, plan, prereg_sha)
        except (OSError, ValueError):
            reason = "inputs_changed"
        if len(rows) == len(schedule) and reason not in INTEGRITY_ERRORS | {"snapshot_unconfirmed"}:
            reason = "complete"
        return _finish(location, meta, rows, reason, started)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume the fixed local GPT-OSS confirmation run.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--requests", type=int)
    args = parser.parse_args()
    print(dump_json(run(args.output, args.seconds, args.requests)), end="")


if __name__ == "__main__":
    main()
