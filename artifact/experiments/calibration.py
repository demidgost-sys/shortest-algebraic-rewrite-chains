import argparse
import json
import random
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path

from proof_length.algebra import MAX_LEAVES, SYMBOLS, Term, leaf_count, neighbors, parse_term, render
from proof_length.evaluate import dump_json
from proof_length.oracle import STATE_LIMIT, shortest_chain
from proof_length.pilot import BANDS, CAP_SENSITIVITY, _certificate, _renamed_pair_id


SEED = 20261127
ROOT_LIMIT = 256
SUPPLEMENT_TARGET = 4
PER_STRATUM = 2


def _sum_tree(rng: random.Random, terms: list[Term]) -> Term:
    if len(terms) == 1:
        return terms[0]
    split = rng.randrange(1, len(terms))
    return "+", _sum_tree(rng, terms[:split]), _sum_tree(rng, terms[split:])


def _start_term(rng: random.Random) -> Term:
    inner_leaves = rng.randint(2, 5)
    multiplier = rng.choice(SYMBOLS)
    inner = _sum_tree(rng, rng.choices(SYMBOLS, k=inner_leaves))
    outer: list[Term] = [("*", multiplier, inner), *rng.choices(SYMBOLS, k=6 - inner_leaves)]
    rng.shuffle(outer)
    return _sum_tree(rng, outer)


def component_distances(start: Term) -> dict[Term, int]:
    distances = {start: 0}
    frontier = deque([start])
    while frontier:
        term = frontier.popleft()
        for neighbor in neighbors(term):
            if neighbor in distances:
                continue
            if len(distances) >= STATE_LIMIT:
                raise OverflowError("Component exceeds the reference search budget.")
            distances[neighbor] = distances[term] + 1
            frontier.append(neighbor)
    return distances


def component_id(distances: dict[Term, int]) -> str:
    representative = min(_renamed_pair_id(term, term)[0] for term in distances)
    return sha256(representative.encode()).hexdigest()


def _supplement(index: int, start: Term, target: Term, distance: int, component: str) -> dict:
    a, b = sorted((start, target), key=lambda term: (leaf_count(term), render(term)))
    forward = shortest_chain(a, b)
    reverse = shortest_chain(b, a)
    if (forward.distance, reverse.distance) != (distance, distance):
        raise RuntimeError("The target layer and the reference distances disagree.")
    higher_cap = shortest_chain(a, b, CAP_SENSITIVITY)
    if higher_cap.distance is not None:
        _certificate(higher_cap, a, b, CAP_SENSITIVITY)
    return {
        "source": "calibration_layer",
        "candidate_number": index,
        "component_sha256": component,
        "a": render(a),
        "b": render(b),
        "minimum": distance,
        "leaves": [leaf_count(a), leaf_count(b)],
        "degrees": [len(neighbors(a)), len(neighbors(b))],
        "forward_oracle": _certificate(forward, a, b, MAX_LEAVES),
        "reverse_oracle": _certificate(reverse, b, a, MAX_LEAVES),
        "cap_sensitivity": {
            "max_leaves": CAP_SENSITIVITY,
            "status": higher_cap.status,
            "minimum": higher_cap.distance,
            "visited": higher_cap.visited,
        },
    }


def prepare(pilot: Path, output: Path) -> dict:
    source_bytes = (pilot / "tasks.json").read_bytes()
    manifest = json.loads((pilot / "manifest.json").read_bytes())
    source_sha256 = sha256(source_bytes).hexdigest()
    if source_sha256 != manifest["artifacts_sha256"]["tasks.json"]:
        raise ValueError("The pilot dataset differs from its manifest.")

    pool = json.loads(source_bytes)["cases"]
    seen_components = set()
    for task in pool:
        distances = component_distances(parse_term(task["a"]))
        if distances.get(parse_term(task["b"])) != task["minimum"]:
            raise ValueError(f"Pilot reference distance differs for {task['id']}.")
        key = component_id(distances)
        task["component_sha256"] = key
        seen_components.add(key)

    rng = random.Random(SEED)
    rejections: Counter = Counter()
    added = 0
    for index in range(1, ROOT_LIMIT + 1):
        source = _start_term(rng)
        try:
            distances = component_distances(source)
        except OverflowError:
            rejections["component_limit"] += 1
            continue
        key = component_id(distances)
        if key in seen_components:
            rejections["known_component"] += 1
            continue
        seen_components.add(key)
        goals = sorted(
            (term for term, distance in distances.items()
             if 6 <= distance <= 8 and leaf_count(term) != leaf_count(source)), key=render,
        )
        if not goals:
            rejections["no_eligible_target"] += 1
            continue
        goal = rng.choice(goals)
        task = _supplement(index, source, goal, distances[goal], key)
        task["id"] = f"p{len(pool) + 1:02d}"
        pool.append(task)
        added += 1
        if added == SUPPLEMENT_TARGET:
            break

    selected = []
    strata = []
    for lo, hi in BANDS:
        for equal in (True, False):
            stratum = [
                task for task in pool
                if lo <= task["minimum"] <= hi and (task["leaves"][0] == task["leaves"][1]) == equal
            ]
            chosen = stratum[:PER_STRATUM]
            selected.extend(chosen)
            strata.append({
                "distance_band": [lo, hi],
                "equal_leaves": equal,
                "pool_count": len(stratum),
                "selected_ids": [task["id"] for task in chosen],
            })

    metadata = {
        "protocol": "v0.1-local-calibration",
        "calibration_only": True,
        "max_leaves": MAX_LEAVES,
        "seed": SEED,
        "pilot_tasks_sha256": source_sha256,
        "supplement_roots": index,
        "supplement_added": added,
        "supplement_rejections": dict(rejections),
        "strata": strata,
    }
    output.mkdir(parents=True)
    (output / "pool.json").write_bytes(dump_json({**metadata, "cases": pool}).encode())
    (output / "tasks.json").write_bytes(dump_json({**metadata, "cases": selected}).encode())
    return {**metadata, "pool_size": len(pool), "run_size": len(selected)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the calibration pool and fixed run subset.")
    parser.add_argument("--pilot", type=Path, default=Path("pilot-v0.1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(dump_json(prepare(args.pilot, args.output)), end="")


if __name__ == "__main__":
    main()
