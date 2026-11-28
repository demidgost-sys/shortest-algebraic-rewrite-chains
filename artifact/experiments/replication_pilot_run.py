import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from proof_length.algebra import MAX_LEAVES, leaf_count, parse_term
from proof_length.evaluate import FORWARD_PAIR, INCOMPLETE, SLOTS, dump_json, make_prompt

from .model_run import _append, _atomic_json, _digest, _restore_attempts, _run_lock, _timestamp
from .ollama import _capture, _request


PROJECT = Path(__file__).resolve().parents[1]
REQUIRED_ARTIFACTS = {"tasks.json", "schedule.json", "smoke.json", "design.json"}
REQUEST_SECONDS = 90
SESSION_SECONDS = 25 * 60
STAGE_CASES = {"smoke": 4, "test": 48}
STAGE_SLOTS = {"smoke": ("F1", "R1"), "test": SLOTS}
FIXED_OPTIONS = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "num_ctx": 4096, "num_predict": 1024}
RESPONSE_STATUSES = {"ok", "truncated"}
TERMINAL_REASONS = {"inputs_changed", "model_or_server_drift"}


@dataclass(frozen=True)
class Stage:
    schedule: list[dict]
    prompts: list[str]


@dataclass(frozen=True)
class Design:
    prereg: dict
    sha256: str
    model_key: str
    model: dict
    stages: dict[str, Stage]

    def identity(self, stage: str) -> dict:
        return {
            "prereg_sha256": self.sha256, "model_digest": self.model["digest"],
            "model_key": self.model_key, "stage": stage, "server_version": self.prereg["server_version"],
            "planned_slots": len(self.stages[stage].schedule),
        }


def _verify_files(directory: Path, checksums: dict) -> dict[str, bytes]:
    relative_root = directory.resolve()
    payloads = {}
    for name, expected in checksums.items():
        relative = Path(name)
        path = (relative_root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(relative_root):
            raise ValueError(f"A pinned file is outside its expected directory: {name}.")
        payload = path.read_bytes()
        if _digest(payload) != expected:
            raise ValueError(f"A pinned pilot file differs from its SHA-256: {name}.")
        payloads[name] = payload
    return payloads


def _frozen_inputs(output: Path, prereg: dict) -> dict[str, bytes]:
    if not prereg["source_sha256"] or not REQUIRED_ARTIFACTS <= prereg["artifacts_sha256"].keys():
        raise ValueError("The pilot preregistration must pin its sources and all design files.")
    _verify_files(PROJECT, prereg["source_sha256"])
    return _verify_files(output, prereg["artifacts_sha256"])


def _stage(name: str, dataset: dict, schedule: list[dict]) -> Stage:
    cases = dataset["cases"]
    by_id = {case["id"]: case for case in cases}
    keys = [(slot["task_id"], slot["slot"]) for slot in schedule]
    expected_keys = {(task, slot) for task in by_id for slot in STAGE_SLOTS[name]}
    if (len(cases) != STAGE_CASES[name] or len(by_id) != len(cases)
            or len(keys) != len(expected_keys) or set(keys) != expected_keys):
        raise ValueError(f"The {name} stage differs from its fixed slot roster.")
    terms = {}
    for task, case in by_id.items():
        a, b = parse_term(case["a"], MAX_LEAVES), parse_term(case["b"], MAX_LEAVES)
        if case["leaves"] != [leaf_count(a), leaf_count(b)] or case["minimum"] not in (2, 3):
            raise ValueError(f"The pilot task {task} has inconsistent endpoint metadata.")
        terms[task] = (a, b)
    prompts = []
    for slot in schedule:
        a, b = terms[slot["task_id"]]
        start, goal = (a, b) if slot["slot"] in FORWARD_PAIR else (b, a)
        prompt = make_prompt(start, goal, MAX_LEAVES)
        if _digest(prompt.encode()) != slot["prompt_sha256"]:
            raise ValueError(f"The pinned prompt digest differs for {slot['task_id']}/{slot['slot']}.")
        prompts.append(prompt)
    return Stage(schedule, prompts)


def _load(output: Path, model_key: str) -> Design:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", model_key):
        raise ValueError("The pilot model key must be a local directory name.")
    payload = (output / "prereg.json").read_bytes()
    prereg = json.loads(payload)
    files = _frozen_inputs(output, prereg)
    if model_key not in prereg["models"]:
        raise ValueError(f"The pilot preregistration has no model named {model_key}.")
    model = prereg["models"][model_key]
    request = prereg["request_config"]
    overrides = model["request_overrides"]
    if (
        not re.fullmatch("[0-9a-f]{64}", model["digest"]) or not model["tag"] or not prereg["server_version"]
        or prereg["request_timeout_seconds"] != REQUEST_SECONDS
        or any(prereg["fixed_options"].get(key) != value for key, value in FIXED_OPTIONS.items())
        or not request.keys() <= {"format", "keep_alive", "stream"}
        or request.get("stream") is not False or not isinstance(request.get("format"), dict)
        or not overrides.keys() <= {"think"} or any(type(value) is not bool for value in overrides.values())
    ):
        raise ValueError("The pilot request configuration differs from the fixed model and per-call budget.")
    smoke = json.loads(files["smoke.json"])
    stages = {
        "smoke": _stage("smoke", smoke, smoke["schedule"]),
        "test": _stage("test", json.loads(files["tasks.json"]), json.loads(files["schedule.json"])),
    }
    seeds = [slot["seed"] for stage in stages.values() for slot in stage.schedule]
    if any(type(seed) is not int or not 0 <= seed < 2**31 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("The pilot must reserve distinct sampling seeds across both stages.")
    return Design(prereg, _digest(payload), model_key, model, stages)


def _snapshot_matches(design: Design, deadline: float) -> bool:
    def lookup(path: str) -> dict:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("There is no wall time left to verify the local server snapshot.")
        return _request(path, timeout=min(5, remaining))

    version = lookup("/api/version")["version"]
    tags = lookup("/api/tags")["models"]
    return version == design.prereg["server_version"] and any(
        entry["name"] == design.model["tag"] and entry["digest"] == design.model["digest"]
        for entry in tags
    )


def _valid_record(row: dict) -> None:
    status = row.get("status")
    if status not in INCOMPLETE | {"ok"} or "raw" not in row:
        raise ValueError("A pilot result has no recognized response status.")
    if status in RESPONSE_STATUSES and not isinstance(row["raw"], str):
        raise ValueError("A delivered pilot response must carry its raw text.")


def _responses(rows: list[dict]) -> int:
    return sum(row["status"] in RESPONSE_STATUSES for row in rows)


def _read_meta(location: Path, identity: dict) -> dict:
    meta = json.loads((location / "manifest.json").read_bytes())
    if any(meta.get(key) != value for key, value in identity.items()):
        raise ValueError("The saved pilot manifest differs from the pinned stage and model.")
    if meta["reason"] in TERMINAL_REASONS:
        raise ValueError(f"The pilot manifest records a terminal integrity error: {meta['reason']}.")
    recorded = meta["recorded_slots"]
    if (meta["status"] not in {"incomplete", "complete"} or meta["charged_requests"] != recorded
            or not 0 <= recorded <= identity["planned_slots"]):
        raise ValueError("The pilot manifest counters do not fit the registered schedule.")
    return meta


def _check_checkpoint(location: Path, meta: dict) -> None:
    lines = (location / "attempts.jsonl").read_bytes().splitlines(keepends=True)
    size = meta["recorded_slots"]
    if (len(lines) < size or _digest(b"".join(lines[:size])) != meta["attempts_sha256"]
            or (meta["status"] == "complete" and len(lines) != size)):
        raise ValueError("The saved pilot journal differs from its checkpoint.")


def _complete_rows(location: Path, meta: dict, schedule: list[dict]) -> list[dict]:
    if meta["status"] != "complete" or meta["recorded_slots"] != len(schedule):
        raise ValueError("The required pilot stage has not completed all scheduled slots.")
    _check_checkpoint(location, meta)
    rows = _restore_attempts(location / "attempts.jsonl", schedule, {})
    for row in rows:
        _valid_record(row)
    return rows


def _require_smoke(run_root: Path, design: Design) -> None:
    location = run_root / "smoke"
    if not (location / "manifest.json").is_file():
        raise ValueError("Complete the technical smoke stage for this model before test.")
    meta = _read_meta(location, design.identity("smoke"))
    rows = _complete_rows(location, meta, design.stages["smoke"].schedule)
    if not _responses(rows):
        raise ValueError("The smoke stage recorded no delivered provider response for this model.")


def _reserve(path: Path, slot: dict) -> None:
    _atomic_json(path, {"reserved_slot": slot})
    with path.open("r+b") as reservation:
        os.fsync(reservation.fileno())


def _collect(output: Path, location: Path, design: Design, stage: str, meta: dict, deadline: float, limit: int) -> dict:
    logfile = location / "attempts.jsonl"
    pending = location / "pending.json"
    trials = design.stages[stage]
    _check_checkpoint(location, meta)
    cursor = json.loads(pending.read_bytes()) if pending.exists() else {}
    rows = _restore_attempts(logfile, trials.schedule, cursor)
    for row in rows:
        _valid_record(row)
    _atomic_json(pending, {})
    started = monotonic()
    spent = 0
    reason = "complete"
    with logfile.open("ab") as log:
        for slot, prompt in zip(trials.schedule[len(rows):], trials.prompts[len(rows):], strict=True):
            if spent == limit:
                reason = "session_request_limit"
                break
            if deadline - monotonic() < REQUEST_SECONDS:
                reason = "session_time_limit"
                break
            _reserve(pending, slot)
            if deadline - monotonic() < REQUEST_SECONDS:
                _atomic_json(pending, {})
                reason = "session_time_limit"
                break
            payload = {
                **design.prereg["request_config"], **design.model["request_overrides"],
                "model": design.model["tag"], "prompt": prompt,
                "options": {**design.prereg["fixed_options"], "seed": slot["seed"]},
            }
            row = {**slot, **_capture(payload, REQUEST_SECONDS)}
            _valid_record(row)
            _append(log, row)
            rows.append(row)
            spent += 1
            _atomic_json(pending, {})
            if len(rows) % 8 == 0:
                print(json.dumps({"model_key": design.model_key, "stage": stage,
                                  "recorded_slots": len(rows), "planned_slots": len(trials.schedule)}), flush=True)
            if row["status"] in {"timeout", "provider_error"}:
                reason = row["status"]
                break

    try:
        snapshot_matches = _snapshot_matches(design, deadline)
    except (OSError, ValueError):
        snapshot_matches = False
        reason = "snapshot_unconfirmed"
    else:
        if not snapshot_matches:
            reason = "model_or_server_drift"
    try:
        if _digest((output / "prereg.json").read_bytes()) != design.sha256:
            raise ValueError("The pilot preregistration changed during collection.")
        _frozen_inputs(output, design.prereg)
    except (OSError, ValueError):
        snapshot_matches = False
        reason = "inputs_changed"
    complete = len(rows) == len(trials.schedule) and snapshot_matches
    meta.update(
        status="complete" if complete else "incomplete",
        reason="complete" if complete else reason,
        recorded_slots=len(rows), charged_requests=len(rows), technical_responses=_responses(rows),
        attempts_sha256=_digest(logfile.read_bytes()),
        updated_utc=_timestamp(), elapsed_seconds=round(meta.get("elapsed_seconds", 0) + monotonic() - started, 4),
    )
    _atomic_json(location / "manifest.json", meta)
    return meta


def run(output: Path, model_key: str, stage: str, seconds: int, requests: int | None = None) -> dict:
    if stage not in STAGE_SLOTS or not REQUEST_SECONDS <= seconds <= SESSION_SECONDS:
        raise ValueError(f"Expected a registered stage and a session of {REQUEST_SECONDS} to {SESSION_SECONDS} seconds.")
    if requests is not None and requests < 1:
        raise ValueError("The session request limit must be positive.")
    deadline = monotonic() + seconds
    with _run_lock(output):
        design = _load(output, model_key)
        run_root = output / "run" / model_key
        if stage == "test":
            _require_smoke(run_root, design)
        location = run_root / stage
        manifest_path = location / "manifest.json"
        logfile = location / "attempts.jsonl"
        identity = design.identity(stage)
        if manifest_path.exists():
            meta = _read_meta(location, identity)
            if meta["status"] == "complete":
                _complete_rows(location, meta, design.stages[stage].schedule)
                return meta
        else:
            if logfile.exists() and logfile.stat().st_size:
                raise ValueError("The stage directory contains untracked pilot responses.")
            meta = {**identity, "status": "incomplete", "reason": "started", "started_utc": _timestamp(),
                    "recorded_slots": 0, "charged_requests": 0, "attempts_sha256": _digest(b"")}
        if not _snapshot_matches(design, deadline):
            raise ValueError("The local Ollama version or model digest differs from the preregistration.")
        if not manifest_path.exists():
            location.mkdir(parents=True, exist_ok=True)
            logfile.touch(exist_ok=True)
            _atomic_json(manifest_path, meta)
        return _collect(output, location, design, stage, meta, deadline, requests or identity["planned_slots"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect a sealed local stage of the replication pilot.")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("run")
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--model-key", required=True)
    collect.add_argument("--stage", choices=STAGE_SLOTS, required=True)
    collect.add_argument("--seconds", type=int, required=True)
    collect.add_argument("--requests", type=int)
    args = parser.parse_args()
    print(dump_json(run(args.output, args.model_key, args.stage, args.seconds, args.requests)), end="")


if __name__ == "__main__":
    main()
