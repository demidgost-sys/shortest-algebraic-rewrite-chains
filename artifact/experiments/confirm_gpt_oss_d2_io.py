"""Retry transient Windows sharing violations without changing the atomic journal protocol."""

import os
from pathlib import Path
from time import sleep

from .model_run import _atomic_json as _write_json


def _retry_sharing(operation, *args):
    for delay in (0.02, 0.05, 0.10, 0.20):
        try:
            return operation(*args)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            sleep(delay)
    return operation(*args)


def atomic_json(path: Path, value: object) -> None:
    _retry_sharing(_write_json, path, value)


def atomic_replace(source: Path, destination: Path) -> None:
    _retry_sharing(os.replace, source, destination)


def _fsync(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def reserve(path: Path, slot: dict) -> None:
    atomic_json(path, {"reserved_slot": slot})
    _retry_sharing(_fsync, path)
