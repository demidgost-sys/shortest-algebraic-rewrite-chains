"""Keep the local study running in bounded, resumable sessions and finalize it offline."""

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep

from .confirm_gpt_oss_d2_design import _iso_utc, load
from .confirm_gpt_oss_d2_io import atomic_json as _atomic_json
from .model_run import _run_lock, _timestamp
from .ollama import _request
from .replication_pilot_run import PROJECT


CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SESSION_SECONDS = 1420
NO_PROGRESS_LIMIT = 3
TRANSPORT_FAILURES = {"timeout", "provider_error"}
INTEGRITY_FAILURES = {"model_or_server_drift", "inputs_changed"}


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes()) if path.exists() else {}


def _local_version() -> str | None:
    try:
        return _request("/api/version", timeout=2)["version"]
    except (OSError, ValueError):
        return None


def _power_request():
    if os.name != "nt":
        return None
    function = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_uint
    return function


def _run_child(module: str, output: Path, args: list[str], deadline_seconds: int, update) -> int:
    command = [sys.executable, "-B", "-u", "-m", module, "--output", str(output), *args]
    child = subprocess.Popen(command, cwd=PROJECT, creationflags=CREATE_NO_WINDOW)
    try:
        update(child_pid=child.pid, child_started_utc=_timestamp())
        try:
            return child.wait(timeout=deadline_seconds)
        except subprocess.TimeoutExpired:
            return 124
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        update(child_pid=None, child_started_utc=None)


def supervise(output: Path) -> int:
    output = output.resolve()
    plan, sha, _, _ = load(output)
    stop_at = _iso_utc(plan["run_deadline_utc"])
    state_path = output / "worker/status.json"
    checkpoint = output / "run/manifest.json"
    with _run_lock(output / "worker"):
        previous = _read(state_path)
        if previous and previous["prereg_sha256"] != sha:
            raise ValueError("The saved worker belongs to a different study.")
        state = {"pid": os.getpid(), "started_utc": _timestamp(), "prereg_sha256": sha,
                 "deadline_utc": plan["run_deadline_utc"], "state": "running", "reason": "starting",
                 "recorded_slots": _read(checkpoint).get("recorded_slots", 0), "planned_slots": plan["slot_count"],
                 "worker_attempt": previous.get("worker_attempt", 0) + 1, "session_count": 0}

        def update(**changes) -> None:
            state.update(**changes, updated_utc=_timestamp())
            _atomic_json(state_path, state)

        def finish() -> int:
            update(reason="offline_analysis")
            result = _run_child("experiments.confirm_gpt_oss_d2_analysis", output, [], 180, update)
            if result != 0 or not (output / "analysis.json").is_file() or not (output / "report.md").is_file():
                raise RuntimeError("The completed run has no verified offline report.")
            update(state="complete", reason="report_ready", recorded_slots=plan["slot_count"])
            return 0

        server = None
        executable = None
        power = _power_request()
        power_held = False
        server_env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_NO_CLOUD": "1",
                      "OLLAMA_NUM_PARALLEL": "1"}
        try:
            if _read(checkpoint).get("status") == "complete":
                return finish()
            if datetime.now(timezone.utc) >= stop_at:
                update(state="deadline", reason="run_deadline")
                return 2
            power_held = bool(power and power(0x80000001))
            update(reason="checking_local_server", keep_awake=power_held)
            version = _local_version()
            if version is None:
                executable = shutil.which("ollama")
                if executable is None:
                    raise RuntimeError("Local Ollama is unavailable.")
                with (state_path.parent / "ollama.log").open("ab") as stream:
                    server = subprocess.Popen([executable, "serve"], cwd=PROJECT, env=server_env,
                                              stdout=stream, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
                update(server_owned_pid=server.pid, server_started_utc=_timestamp())
                ready_by = monotonic() + 35
                while monotonic() < ready_by and server.poll() is None:
                    version = _local_version()
                    if version is not None:
                        break
                    sleep(1)
            if version != plan["server_version"]:
                raise RuntimeError("Local Ollama does not match the registered server version.")
            update(reason="collecting", server_version=version)

            no_progress = consecutive_failures = 0
            while True:
                saved = _read(checkpoint)
                if saved.get("status") == "complete":
                    return finish()
                remaining = int((stop_at - datetime.now(timezone.utc)).total_seconds())
                if remaining < plan["request_timeout_seconds"] + 25:
                    update(state="deadline", reason="run_deadline", recorded_slots=saved.get("recorded_slots", 0))
                    return 2
                expected = saved.get("recorded_slots", 0)
                seconds = min(SESSION_SECONDS, remaining - 10)
                update(reason="collecting", session_count=state["session_count"] + 1)
                code = _run_child("experiments.confirm_gpt_oss_d2_run", output, ["--seconds", str(seconds)], seconds + 25, update)
                last = _read(checkpoint)
                recorded = last.get("recorded_slots", expected)
                reason = last.get("reason")
                update(recorded_slots=recorded, last_session_exit=code, last_session_reason=reason)
                no_progress = 0 if recorded > expected else no_progress + 1
                consecutive_failures = consecutive_failures + 1 if reason in TRANSPORT_FAILURES and recorded <= expected + 1 else 0
                if last.get("status") != "complete":
                    if reason in INTEGRITY_FAILURES:
                        raise RuntimeError(f"Collection stopped after a registered integrity error: {reason}.")
                    if no_progress >= NO_PROGRESS_LIMIT or consecutive_failures >= NO_PROGRESS_LIMIT:
                        raise RuntimeError("Three collection sessions ended without a usable provider response.")
                if code or reason in TRANSPORT_FAILURES:
                    sleep(8)
        except (OSError, ValueError, RuntimeError) as error:
            update(state="failed", reason=str(error))
            print(str(error), file=sys.stderr, flush=True)
            return 1
        finally:
            if server is not None and server.poll() is None:
                try:
                    subprocess.run([executable, "stop", plan["model"]["tag"]], env=server_env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=8, creationflags=CREATE_NO_WINDOW, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)
            if power_held:
                power(0x80000000)
            update(ended_utc=_timestamp(), keep_awake=False, server_owned_pid=None, child_pid=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(supervise(parser.parse_args().output))


if __name__ == "__main__":
    main()
