import argparse
import heapq
import json
import platform
import random
from collections import Counter
from dataclasses import asdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import count
from pathlib import Path
from typing import Iterator

from .algebra import MAX_LEAVES, SYMBOLS, Term, check_chain, leaf_count, neighbors, parse_term, render
from .evaluate import (
    FORWARD_PAIR, MODEL_TOKEN_LIMIT, PROMPT_TEMPLATE, SLOTS, dump_json, evaluate,
    prompt_hash, verify_response,
)
from .oracle import STATE_LIMIT, SearchResult, reconstruct, shortest_chain


PROTOCOL = "v0.1"
GENERATOR_SEED = 20261125
CONTROL_SEED = 20261126
MAX_CANDIDATES = 2_000
POP_LIMIT = 16
CAP_SENSITIVITY = 9
BANDS = ((2, 3), (4, 5), (6, 8))
QUOTA = 5

ANCHOR_TWO = (
    "((a*(b+c))+(a*d))",
    "(a*((b+c)+d))",
    "(a*(b+(c+d)))",
)
ANCHOR_FOUR = (
    ANCHOR_TWO[0],
    "(((a*b)+(a*c))+(a*d))",
    "((a*b)+((a*c)+(a*d)))",
    "((a*b)+(a*(c+d)))",
    ANCHOR_TWO[-1],
)


def _random_term(rng: random.Random, leaves: int) -> Term:
    if leaves == 1:
        return rng.choice(SYMBOLS)
    split = rng.randrange(1, leaves)
    op = rng.choice("++*")
    return op, _random_term(rng, split), _random_term(rng, leaves - split)


def _proposals() -> Iterator[tuple[Term, Term, int]]:
    yield parse_term(ANCHOR_TWO[0]), parse_term(ANCHOR_TWO[-1]), 2
    rng = random.Random(GENERATOR_SEED)
    for _ in range(MAX_CANDIDATES):
        start = current = _random_term(rng, rng.randint(5, MAX_LEAVES))
        seen = {start}
        for _ in range(rng.randint(3, 14)):
            options = [term for term in neighbors(current) if term not in seen]
            if not options:
                break
            current = rng.choice(options)
            seen.add(current)
        yield start, current, len(seen) - 1


def _renamed_pair_id(a: Term, b: Term) -> tuple[str, str]:
    a_text, b_text = render(a), render(b)

    def normalize(first: str, second: str) -> tuple[str, str]:
        variables = dict.fromkeys(char for char in first + second if char in SYMBOLS)
        rename = str.maketrans(dict(zip(variables, SYMBOLS)))
        return first.translate(rename), second.translate(rename)

    return min(normalize(a_text, b_text), normalize(b_text, a_text))


def _certificate(result: SearchResult, start: Term, goal: Term, cap: int) -> dict:
    if result.chain is None:
        raise ValueError("An exact search result must carry a chain.")
    steps = check_chain(result.chain, start, goal, cap)
    return {
        "visited": result.visited,
        "chain": list(map(render, result.chain)),
        "steps": [asdict(step) for step in steps],
    }


def build_dataset() -> dict:
    counts: Counter = Counter()
    rejected: Counter = Counter()
    cases = []
    seen = set()
    candidates = 0
    for number, (start, goal, walk_length) in enumerate(_proposals()):
        candidates = number + 1
        if start == goal:
            rejected["same_endpoint"] += 1
            continue
        a, b = sorted((start, goal), key=lambda term: (leaf_count(term), render(term)))
        deduplication_key = _renamed_pair_id(a, b)
        if deduplication_key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(deduplication_key)

        forward = shortest_chain(a, b)
        distance = forward.distance
        if forward.status == "disconnected":
            raise RuntimeError("A generated walk connects endpoints that BFS marked disconnected.")
        if distance is None:
            rejected["oracle_limit"] += 1
            continue
        band = next(((lo, hi) for lo, hi in BANDS if lo <= distance <= hi), None)
        if band is None:
            rejected["outside_distance_bands"] += 1
            continue
        sizes = leaf_count(a), leaf_count(b)
        stratum = band, sizes[0] == sizes[1]
        if counts[stratum] == QUOTA:
            rejected["stratum_full"] += 1
            continue

        reverse = shortest_chain(b, a)
        if reverse.status == "limit":
            rejected["oracle_limit"] += 1
            continue
        if reverse.distance != distance:
            raise RuntimeError("Exact distances must agree in both directions.")
        sensitivity = shortest_chain(a, b, CAP_SENSITIVITY)
        if sensitivity.status == "disconnected":
            raise RuntimeError("An increase in the leaf bound cannot disconnect the endpoints.")
        if sensitivity.distance is not None:
            if sensitivity.distance > distance:
                raise RuntimeError("An increase in the leaf bound cannot increase the distance.")
            _certificate(sensitivity, a, b, CAP_SENSITIVITY)

        cases.append({
            "id": f"p{len(cases) + 1:02d}",
            "source": "readme" if number == 0 else "synthetic_walk",
            "candidate_number": number,
            "walk_length": walk_length,
            "a": render(a),
            "b": render(b),
            "minimum": distance,
            "leaves": sizes,
            "degrees": (len(neighbors(a)), len(neighbors(b))),
            "forward_oracle": _certificate(forward, a, b, MAX_LEAVES),
            "reverse_oracle": _certificate(reverse, b, a, MAX_LEAVES),
            "cap_sensitivity": {
                "max_leaves": CAP_SENSITIVITY,
                "status": sensitivity.status,
                "minimum": sensitivity.distance,
                "visited": sensitivity.visited,
            },
        })
        counts[stratum] += 1
        if len(cases) == 2 * QUOTA * len(BANDS):
            break

    return {
        "protocol": PROTOCOL,
        "max_leaves": MAX_LEAVES,
        "state_limit": STATE_LIMIT,
        "generator_seed": GENERATOR_SEED,
        "max_generated_candidates": MAX_CANDIDATES,
        "candidates_checked_including_anchor": candidates,
        "rejections": dict(rejected),
        "strata": [
            {"band": band, "equal_leaves": equal, "accepted": counts[band, equal], "target": QUOTA}
            for band in BANDS for equal in (True, False)
        ],
        "cases": cases,
    }


def _control_answer(start: Term, goal: Term, seed: int) -> tuple[str, int]:
    """Bounded best-first control that sees no reference solution or distance."""
    tie_breaker = random.Random(seed)
    insertion_order = count()
    goal_text = render(goal)
    parents: dict[Term, Term | None] = {start: None}
    queue = [(0.0, 0.0, next(insertion_order), start)]
    popped = 0
    while queue and popped < POP_LIMIT:
        current = heapq.heappop(queue)[-1]
        popped += 1
        if current == goal:
            chain = list(map(render, reconstruct(parents, goal)))
            return json.dumps({"chain": chain}), popped
        for neighbor in neighbors(current):
            if neighbor in parents:
                continue
            parents[neighbor] = current
            similarity = SequenceMatcher(None, render(neighbor), goal_text, autojunk=False).ratio()
            heapq.heappush(queue, (-similarity, tie_breaker.random(), next(insertion_order), neighbor))
    return json.dumps({"chain": []}), popped


def collect_controls(dataset: dict) -> list[dict]:
    schedule = random.Random(CONTROL_SEED)
    rows = []
    for task in dataset["cases"]:
        a, b = map(parse_term, (task["a"], task["b"]))
        slots = list(SLOTS)
        schedule.shuffle(slots)
        for slot in slots:
            start, goal = (a, b) if slot in FORWARD_PAIR else (b, a)
            seed = schedule.getrandbits(64)
            raw, popped = _control_answer(start, goal, seed)
            rows.append({
                "source": "symbolic_control",
                "task_id": task["id"],
                "slot": slot,
                "seed": seed,
                "prompt_sha256": prompt_hash(start, goal),
                "queue_pops": popped,
                "status": "ok",
                "raw": raw,
            })
    return rows


def anchor_examples() -> list[dict]:
    start, goal = ANCHOR_TWO[0], ANCHOR_TWO[-1]
    code_fence = "```"
    examples = (
        ("readme_shortest", ANCHOR_TWO, "ok", "valid", 2),
        ("readme_detour", ANCHOR_FOUR, "ok", "valid", 4),
        ("combined_two_steps", (start, goal), "ok", "step", None),
        ("wrong_factor", (start, "(((a*b)+(d*c))+(a*d))", goal), "ok", "step", None),
        ("wrong_endpoints", ANCHOR_TWO[::-1], "ok", "endpoints", None),
        ("bad_term_syntax", (start, "(a*b)+c", goal), "ok", "term_syntax", None),
        ("oversized_term", (start, "((((a+b)+c)+d)+(a+(b+(c+(d+a)))))", goal), "ok", "size", None),
        ("code_fenced_json", code_fence + 'json\n{"chain":[]}\n' + code_fence, "ok", "format", None),
        ("duplicate_json_key", '{"chain":[],"chain":[]}', "ok", "format", None),
        ("empty_answer", (), "ok", "no_chain", None),
        ("truncated_answer", '{"chain":[', "truncated", "truncated", None),
        ("provider_failure", None, "provider_error", "provider_error", None),
    )
    parsed_start, parsed_goal = map(parse_term, (start, goal))
    exact = shortest_chain(parsed_start, parsed_goal)
    if exact.distance != 2:
        raise RuntimeError("The README example should have distance two.")
    rows = []
    for name, answer, status, expected_status, expected_length in examples:
        raw = json.dumps({"chain": answer}) if isinstance(answer, tuple) else answer
        verdict = verify_response(raw, status, parsed_start, parsed_goal, exact.distance)
        if (verdict.status, verdict.length) != (expected_status, expected_length):
            raise RuntimeError(f"Unexpected verdict for the fixed example {name}: {verdict}.")
        rows.append({
            "id": name,
            "start": start,
            "goal": goal,
            "minimum": exact.distance,
            "raw": raw,
            "completion_status": status,
            "verdict": asdict(verdict),
        })
    return rows


def write_pilot(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    dataset = build_dataset()
    attempts = collect_controls(dataset)
    results = evaluate(dataset, attempts)
    files = {
        "tasks.json": dump_json(dataset).encode(),
        "attempts.jsonl": "".join(json.dumps(row, sort_keys=True) + "\n" for row in attempts).encode(),
        "examples.json": dump_json(anchor_examples()).encode(),
        "results.json": dump_json(results).encode(),
    }
    root = Path(__file__).resolve().parents[1]
    sources = [root / "PLAN.md", *sorted((root / "proof_length").glob("*.py"))]
    manifest = {
        "protocol": PROTOCOL,
        "protocol_date": "2026-11-25",
        "python": platform.python_version(),
        "execution": "local_symbolic_control",
        "external_model_calls": 0,
        "control_queue_pop_limit": POP_LIMIT,
        "control_seed": CONTROL_SEED,
        "planned_model_token_limit": MODEL_TOKEN_LIMIT,
        "prompt_template_sha256": sha256(PROMPT_TEMPLATE.encode()).hexdigest(),
        "source_sha256": {
            path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest() for path in sources
        },
        "artifacts_sha256": {name: sha256(content).hexdigest() for name, content in files.items()},
    }
    output.mkdir(parents=True)
    for name, content in files.items():
        (output / name).write_bytes(content)
    (output / "manifest.json").write_bytes(dump_json(manifest).encode())
    return {
        "cases": results["cases"],
        "attempts": len(attempts),
        "status_counts": results["status_counts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and score the bounded, offline proof-length pilot.")
    parser.add_argument("--output", required=True, type=Path, help="A new run directory.")
    args = parser.parse_args()
    print(dump_json(write_pilot(args.output)), end="")


if __name__ == "__main__":
    main()
