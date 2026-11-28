import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .algebra import (
    MAX_LEAVES, RULE_PAIRS, SYMBOLS, ChainError, Term, TermSizeError,
    TermSyntaxError, check_chain, leaf_count, parse_term, render,
)


SLOTS = ("F1", "F2", "R1", "R2")
FORWARD_PAIR = ("F1", "F2")
REVERSE_PAIR = ("R1", "R2")
PAIRINGS = {
    "forward_repeat": (FORWARD_PAIR,),
    "reverse_repeat": (REVERSE_PAIR,),
    "random_repeat": (FORWARD_PAIR, REVERSE_PAIR),
    "mixed": tuple((forward, reverse) for forward in FORWARD_PAIR for reverse in REVERSE_PAIR),
}
INCOMPLETE = {"refused", "truncated", "provider_error", "timeout"}
MODEL_TOKEN_LIMIT = 1024

PROMPT_TEMPLATE = """Find a shortest legal chain of algebraic rewrites.
Terms use the variables {symbols}. Write every binary operation (+ or *) in parentheses.
Use only these rules in either direction:
{rules}
x, y, and z stand for arbitrary subtrees. Repeated placeholders must match exactly.
Each step replaces one subtree at one position. Each term has at most {max_leaves} leaves,
counting every variable occurrence. Emit the starting term, each intermediate term, and the target.
Return one JSON object with only the key "chain" and an array of term strings.
Return {{"chain":[]}} if you cannot find a chain.

Start: {start}
Target: {goal}
"""


def make_prompt(start: Term, goal: Term, max_leaves: int = MAX_LEAVES) -> str:
    rules = "\n".join(f"{render(left)} <-> {render(right)}" for _, _, left, right in RULE_PAIRS)
    return PROMPT_TEMPLATE.format(
        symbols=", ".join(SYMBOLS), rules=rules, max_leaves=max_leaves,
        start=render(start), goal=render(goal),
    )


def prompt_hash(start: Term, goal: Term, max_leaves: int = MAX_LEAVES) -> str:
    return sha256(make_prompt(start, goal, max_leaves).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Verdict:
    status: str
    length: int | None = None
    excess: int | None = None
    peak_leaves: int | None = None
    detail: str | None = None


def _unique_fields(items: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("JSON contains a duplicate key.")
    return fields


def verify_response(
    raw: str | None,
    status: str,
    start: Term,
    goal: Term,
    minimum: int,
    max_leaves: int = MAX_LEAVES,
) -> Verdict:
    if status in INCOMPLETE:
        return Verdict(status)
    if status != "ok" or not isinstance(raw, str):
        raise ValueError("An attempt must have a known status and completed output must be text.")

    try:
        answer = json.loads(raw, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as error:
        return Verdict("format", detail=str(error))
    if not isinstance(answer, dict) or set(answer) != {"chain"}:
        return Verdict("format", detail="Expected a JSON object with only the key 'chain'.")
    entries = answer["chain"]
    if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
        return Verdict("format", detail="Expected an array of term strings.")

    chain = []
    for index, entry in enumerate(entries, start=1):
        try:
            chain.append(parse_term(entry, max_leaves))
        except TermSizeError as error:
            return Verdict("size", detail=f"Term {index}: {error}")
        except TermSyntaxError as error:
            return Verdict("term_syntax", detail=f"Term {index}: {error}")
    try:
        steps = check_chain(chain, start, goal, max_leaves)
    except ChainError as error:
        return Verdict(error.status, detail=str(error))
    length = len(steps)
    if length < minimum:
        raise ValueError("A checked chain is shorter than the recorded minimum.")
    return Verdict("valid", length, length - minimum, max(map(leaf_count, chain)))


def _metrics(best_excesses: list[int | None]) -> dict[str, int | float | None]:
    valid = [value for value in best_excesses if value is not None]
    count = len(best_excesses)
    return {
        "blocks": count,
        "valid": len(valid) / count,
        "optimal": sum(value == 0 for value in valid) / count,
        "within_one": sum(value <= 1 for value in valid) / count,
        "within_two": sum(value <= 2 for value in valid) / count,
        "mean_excess_given_valid": mean(valid) if valid else None,
    }


def evaluate(dataset: dict, attempts: list[dict]) -> dict:
    max_leaves = dataset["max_leaves"]
    if type(max_leaves) is not int or max_leaves < 1:
        raise ValueError("The dataset must specify a positive integer leaf bound.")
    cases = {}
    for record in dataset["cases"]:
        task_id = record["id"]
        minimum = record["minimum"]
        if task_id in cases or type(minimum) is not int or minimum < 0:
            raise ValueError(f"Duplicate task ID or invalid minimum for {task_id}.")
        cases[task_id] = (
            parse_term(record["a"], max_leaves), parse_term(record["b"], max_leaves), minimum,
        )
    if not cases:
        raise ValueError("At least one task is needed to evaluate a run.")

    scores: dict[tuple[str, str], Verdict] = {}
    for row in attempts:
        task_id, slot = row["task_id"], row["slot"]
        key = (task_id, slot)
        if task_id not in cases or slot not in SLOTS or key in scores:
            raise ValueError(f"Unknown or duplicate task slot {key}.")
        a, b, minimum = cases[task_id]
        start, goal = (a, b) if slot in FORWARD_PAIR else (b, a)
        if row["prompt_sha256"] != prompt_hash(start, goal, max_leaves):
            raise ValueError(f"Prompt hash does not match task slot {key}.")
        scores[key] = verify_response(row["raw"], row["status"], start, goal, minimum, max_leaves)

    missing = [(task_id, slot) for task_id in cases for slot in SLOTS if (task_id, slot) not in scores]
    if missing:
        raise ValueError(f"{len(missing)} attempt slots are missing, starting with {missing[0]}.")

    by_strategy: dict[str, list[int | None]] = {name: [] for name in PAIRINGS}
    task_rows = []
    for task_id in cases:
        verdicts = {slot: scores[task_id, slot] for slot in SLOTS}
        blocks = {
            name: [
                min((verdicts[slot].excess for slot in pair if verdicts[slot].excess is not None),
                    default=None)
                for pair in pairs
            ]
            for name, pairs in PAIRINGS.items()
        }
        for name, excesses in blocks.items():
            by_strategy[name].extend(excesses)
        task_rows.append({
            "id": task_id,
            "attempts": {slot: asdict(verdict) for slot, verdict in verdicts.items()},
            "best_excess_by_block": blocks,
        })

    two_attempt = {name: _metrics(values) for name, values in by_strategy.items()}
    return {
        "cases": len(cases),
        "status_counts": dict(Counter(verdict.status for verdict in scores.values())),
        "single_attempt": {
            "forward": _metrics([value.excess for (_, slot), value in scores.items() if slot in FORWARD_PAIR]),
            "reverse": _metrics([value.excess for (_, slot), value in scores.items() if slot in REVERSE_PAIR]),
        },
        "two_attempt": two_attempt,
        "mixed_minus_random_repeat": {
            metric: two_attempt["mixed"][metric] - two_attempt["random_repeat"][metric]
            for metric in ("valid", "optimal", "within_one", "within_two")
        },
        "tasks": task_rows,
    }


def dump_json(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute scores from a pinned dataset and attempt log.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--attempts", type=Path, help="Score a new log against the same pinned dataset.")
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_bytes())
    tasks = (args.run_dir / "tasks.json").read_bytes()
    if sha256(tasks).hexdigest() != manifest["artifacts_sha256"]["tasks.json"]:
        parser.error("tasks.json differs from the manifest.")
    log = (args.attempts or args.run_dir / "attempts.jsonl").read_bytes()
    if args.attempts is None and sha256(log).hexdigest() != manifest["artifacts_sha256"]["attempts.jsonl"]:
        parser.error("attempts.jsonl differs from the manifest.")
    attempts = [json.loads(line) for line in log.decode("utf-8").splitlines()]
    print(dump_json(evaluate(json.loads(tasks), attempts)), end="")


if __name__ == "__main__":
    main()
