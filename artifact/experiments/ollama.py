import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from proof_length.algebra import parse_term
from proof_length.evaluate import (
    FORWARD_PAIR, MODEL_TOKEN_LIMIT, SLOTS, dump_json, evaluate, make_prompt, verify_response,
)


OLLAMA_URL = "http://127.0.0.1:11434"
OPENER = build_opener(ProxyHandler({}))
MODEL = "qwen3:4b"
SCHEDULE_SEED = 20261128
RUN_SECONDS = 480
REQUEST_SECONDS = 90
MAX_SLOTS = 48
OPTIONS = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "num_ctx": 4096,
    "num_predict": MODEL_TOKEN_LIMIT,
}
CHAIN_SCHEMA = {
    "type": "object",
    "properties": {"chain": {"type": "array", "items": {"type": "string"}}},
    "required": ["chain"],
    "additionalProperties": False,
}
USAGE_FIELDS = (
    "total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
    "eval_count", "eval_duration",
)


def _request(endpoint: str, payload: dict | None = None, timeout: float = 5) -> dict:
    request = Request(
        OLLAMA_URL + endpoint,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(request, timeout=timeout) as response:
        data = json.load(response)
    if data.get("error"):
        raise ValueError(data["error"])
    return data


def _model_snapshot() -> dict:
    models = _request("/api/tags")["models"]
    return next(row for row in models if row["name"] == MODEL)


def _capture(payload: dict, timeout: float) -> dict:
    start = monotonic()
    result = {"raw": None, "status": "provider_error"}
    try:
        answer = _request("/api/generate", payload, timeout=timeout)
        result.update(raw=answer.get("response"), completion_reason=answer.get("done_reason"))
        result["usage"] = {field: answer[field] for field in USAGE_FIELDS if field in answer}
        if "thinking" in answer:
            result["thinking"] = answer["thinking"]
        if answer.get("done") is True and isinstance(result["raw"], str):
            result["status"] = "truncated" if answer.get("done_reason") == "length" else "ok"
    except TimeoutError as error:
        result.update(status="timeout", error=str(error))
    except HTTPError as error:
        detail = error.read(500).decode("utf-8", errors="replace")
        result["error"] = f"HTTP {error.code}: {detail}"
    except (URLError, ValueError) as error:
        result["error"] = str(error)
    result["wall_seconds"] = round(monotonic() - start, 4)
    return result


def _loaded_model() -> dict | None:
    for row in _request("/api/ps")["models"]:
        if row["name"] == MODEL:
            return {key: row[key] for key in ("size", "size_vram", "digest") if key in row}
    return None


def run(tasks_path: Path, output: Path, profile: str) -> dict:
    tasks_bytes = tasks_path.read_bytes()
    dataset = json.loads(tasks_bytes)
    scheduled_count = len(dataset["cases"]) * len(SLOTS)
    if not 0 < scheduled_count <= MAX_SLOTS:
        raise ValueError("This calibration accepts between 1 and 48 scheduled slots.")

    snapshot = _model_snapshot()
    server_version = _request("/api/version")["version"]
    seed_rng = random.Random(SCHEDULE_SEED)
    seeds = iter(seed_rng.sample(range(2**31), scheduled_count))
    format_settings = {"format": CHAIN_SCHEMA} if profile == "schema" else {}
    config = {
        "model": MODEL,
        "stream": False,
        "think": profile == "thinking",
        "keep_alive": "30s",
        **format_settings,
    }
    cap = dataset["max_leaves"]
    schedule = []
    for task in dataset["cases"]:
        a, b = parse_term(task["a"], cap), parse_term(task["b"], cap)
        slots = list(SLOTS)
        seed_rng.shuffle(slots)
        for slot in slots:
            start, goal = (a, b) if slot in FORWARD_PAIR else (b, a)
            prompt = make_prompt(start, goal, cap)
            schedule.append((task, slot, next(seeds), start, goal, prompt))

    output.mkdir(parents=True)
    (output / "tasks.json").write_bytes(tasks_bytes)
    root = Path(__file__).resolve().parents[1]
    sources = [
        path
        for directory in ("experiments", "proof_length")
        for path in sorted((root / directory).glob("*.py"))
    ]
    manifest = {
        "protocol": dataset["protocol"],
        "profile": profile,
        "model": snapshot,
        "server": "Ollama",
        "server_version": server_version,
        "request_config": config,
        "fixed_options": OPTIONS,
        "schedule_seed": SCHEDULE_SEED,
        "scheduled_slots": [
            {"task_id": task["id"], "slot": slot, "seed": seed, "prompt_sha256": sha256(prompt.encode()).hexdigest()}
            for task, slot, seed, _, _, prompt in schedule
        ],
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "run_seconds_limit": RUN_SECONDS,
        "request_seconds_limit": REQUEST_SECONDS,
        "source_sha256": {
            path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest() for path in sources
        },
        "artifacts_sha256": {"tasks.json": sha256(tasks_bytes).hexdigest()},
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_bytes(dump_json({**manifest, "run_status": "started"}).encode())
    print(f"Ollama {server_version}, {MODEL} {snapshot['digest'][:12]}, {profile}, {scheduled_count} slots.",
          flush=True)

    deadline = monotonic() + RUN_SECONDS
    started = monotonic()
    attempts = []
    statuses: Counter = Counter()
    model_loaded = None
    log_path = output / "attempts.jsonl"
    with log_path.open("xb") as log:
        for task, slot, seed, start, goal, prompt in schedule:
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            options = {**OPTIONS, "seed": seed}
            response = _capture({**config, "options": options, "prompt": prompt},
                                min(REQUEST_SECONDS, remaining))
            row = {
                "task_id": task["id"],
                "slot": slot,
                "seed": seed,
                "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                **response,
            }
            log.write((json.dumps(row, sort_keys=True) + "\n").encode())
            log.flush()
            attempts.append(row)
            verdict = verify_response(row["raw"], row["status"], start, goal, task["minimum"], cap)
            statuses[verdict.status] += 1
            if len(attempts) == 1 and row["status"] == "ok":
                model_loaded = _loaded_model()
            if len(attempts) % 4 == 0 or row["status"] in ("timeout", "provider_error"):
                print(f"{len(attempts)}/{scheduled_count} slots, {dict(statuses)}", flush=True)
            if row["status"] in ("timeout", "provider_error"):
                break

    complete = len(attempts) == scheduled_count
    frozen_snapshot = _model_snapshot()["digest"] == snapshot["digest"]
    manifest.update(
        completed_slots=len(attempts),
        run_status="complete" if complete and frozen_snapshot else "incomplete",
        model_digest_unchanged=frozen_snapshot,
        observed_loaded_model=model_loaded,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(monotonic() - started, 4),
    )
    manifest["artifacts_sha256"]["attempts.jsonl"] = sha256(log_path.read_bytes()).hexdigest()
    if complete and frozen_snapshot:
        results = evaluate(dataset, attempts)
        results_bytes = dump_json(results).encode()
        (output / "results.json").write_bytes(results_bytes)
        manifest["artifacts_sha256"]["results.json"] = sha256(results_bytes).hexdigest()
    manifest_path.write_bytes(dump_json(manifest).encode())
    return {"status": manifest["run_status"], "slots": len(attempts), "verdicts": dict(statuses)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate on the fixed task subset using local Ollama.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("plain", "schema", "thinking"), default="plain")
    args = parser.parse_args()
    result = run(args.tasks, args.output, args.profile)
    print(dump_json(result), end="")
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
