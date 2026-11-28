"""Calibrate the same fixed tasks via Ollama chat after verifying the format failure."""

import argparse
import json
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError, URLError

from proof_length.evaluate import dump_json

from . import replication_screen as screen
from .model_run import _append, _atomic_json, _digest, _run_lock, _timestamp
from .ollama import REQUEST_SECONDS, USAGE_FIELDS, _request
from .replication_pilot_run import _reserve, _valid_record


ENDPOINT = "/api/chat"


def prepare(output: Path, baseline: Path) -> dict:
    plan, parent_sha, *_ = screen._load(baseline)
    analysis = json.loads((baseline / "analysis.json").read_bytes())
    diagnostic = (baseline / "format-diagnostic.json").read_bytes()
    trials = json.loads(diagnostic)["results"]
    if (analysis != screen._analysis(baseline) or analysis["prereg_sha256"] != parent_sha
            or analysis["verdicts"] != {"format": screen.LIMITS["slots"]}
            or not any(row["endpoint"] == "chat" and row["schema"] == "strict" and row.get("expected_json")
                       for row in trials)):
        raise ValueError("A completed format failure and a successful strict chat control are required.")
    registered = {**plan, "endpoint": ENDPOINT, "parent_prereg_sha256": parent_sha,
                  "format_diagnostic_sha256": _digest(diagnostic),
                  "adapter_sha256": _digest(Path(__file__).read_bytes())}
    with _run_lock(output):
        path = output / "prereg.json"
        if path.exists():
            previous = json.loads(path.read_bytes())
            if (previous | {"prepared_utc": plan["prepared_utc"]}) != registered:
                raise ValueError("The existing chat preregistration differs.")
        else:
            _atomic_json(path, {**registered, "prepared_utc": _timestamp()})
        return {"endpoint": ENDPOINT, "prereg_sha256": _digest(path.read_bytes()), "parent_prereg_sha256": parent_sha}


def _load(output: Path) -> tuple[dict, str, dict, list[dict], list[str]]:
    design = screen._load(output)
    plan = design[0]
    if plan["endpoint"] != ENDPOINT or plan["adapter_sha256"] != _digest(Path(__file__).read_bytes()):
        raise ValueError("The registered chat adapter has changed.")
    return design


def _write_report(output: Path) -> dict:
    manifest = json.loads((output / "run/manifest.json").read_bytes())
    if manifest.get("endpoint") != ENDPOINT:
        raise ValueError("The journal was not collected through the registered chat endpoint.")
    return screen._write_report(output)


def _capture_chat(config: dict, prompt: str, options: dict) -> dict:
    started = monotonic()
    record = {"status": "provider_error", "raw": None}
    try:
        answer = _request(ENDPOINT, {**config, "messages": [{"role": "user", "content": prompt}],
                                     "options": options}, timeout=REQUEST_SECONDS)
        message = answer.get("message", {})
        if not isinstance(message, dict):
            raise ValueError("Ollama did not return a chat message.")
        record.update(raw=message.get("content"), completion_reason=answer.get("done_reason"),
                      usage={field: answer[field] for field in USAGE_FIELDS if field in answer})
        if "thinking" in message:
            record["thinking"] = message["thinking"]
        if answer.get("done") is True and isinstance(record["raw"], str):
            record["status"] = "truncated" if record["completion_reason"] == "length" else "ok"
    except TimeoutError as error:
        record.update(status="timeout", error=str(error))
    except HTTPError as error:
        record["error"] = f"HTTP {error.code}: {error.read(500).decode('utf-8', 'replace')}"
    except (URLError, ValueError) as error:
        record["error"] = str(error)
    record["wall_seconds"] = round(monotonic() - started, 4)
    return record


def run(output: Path) -> dict:
    with _run_lock(output):
        started = monotonic()
        deadline = started + screen.LIMITS["seconds"]
        plan, digest, _, schedule, prompts = _load(output)
        root = output / "run"
        manifest, logfile, pending = (root / name for name in ("manifest.json", "attempts.jsonl", "pending.json"))
        if manifest.exists():
            return _write_report(output)
        if (logfile.exists() and logfile.stat().st_size) or pending.exists():
            raise ValueError("Untracked prior responses prevent a new calibration dispatch.")
        if not screen._snapshot_matches(plan):
            raise ValueError("The local model or server differs from the preregistration.")
        root.mkdir(exist_ok=True)
        logfile.touch()
        checkpoint = {"prereg_sha256": digest, "endpoint": ENDPOINT, "started_utc": _timestamp(),
                      "status": "running", "reason": "started"}
        _atomic_json(manifest, checkpoint)
        recorded = failures = 0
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
                options = {**plan["fixed_options"], "seed": slot["seed"]}
                row = {**slot, **_capture_chat(plan["request_config"], prompt, options)}
                _valid_record(row)
                _append(log, row)
                _atomic_json(pending, {})
                recorded += 1
                failures += row["status"] in screen.TRANSPORT_FAILURES
                if recorded % 8 == 0 or row["status"] in screen.TRANSPORT_FAILURES:
                    print(f"{recorded}/{len(schedule)} chat slots recorded, {failures} transport failures.", flush=True)
                if failures > screen.LIMITS["maximum_transport_failures"]:
                    reason = "transport_failure_limit"
                    break
        try:
            verified = screen._snapshot_matches(plan) and _load(output)[1] == digest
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
            command.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        report = prepare(args.output, args.baseline)
    elif args.command == "run":
        report = run(args.output)
    else:
        with _run_lock(args.output):
            _load(args.output)
            report = _write_report(args.output)
    print(dump_json(report), end="")


if __name__ == "__main__":
    main()
