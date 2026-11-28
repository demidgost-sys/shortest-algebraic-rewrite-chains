"""Build or reproduce the local article bundle of verified outcomes."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from proof_length.algebra import check_chain, parse_term
from proof_length.evaluate import INCOMPLETE, PAIRINGS, SLOTS, dump_json
from proof_length.oracle import shortest_chain

from experiments.confirm_gpt_oss_d2_analysis import _primary
from experiments.replication_gpt_oss_depth import _estimate

from .gpt_oss_depth_data import DEPTH, DISTANCE_TWO, describe_tasks, read_verified_run, summarize_runs


ROOT = Path(__file__).resolve().parents[1]
VERSION = "verified-zenodo-candidate-v0.4"
VERDICT_FIELDS = ("status", "length", "excess")
VERDICTS = INCOMPLETE | {"valid", "format", "size", "term_syntax", "endpoints", "step", "no_chain"}
CASE_FIELDS = ("id", "a", "b", "minimum", "leaves", "component_sha256")
STUDIES = {
    "distance-two": (DISTANCE_TWO, ("bootstrap_seed", "bootstrap_draws", "threshold_pp")),
    "distance-comparison": (DEPTH, ("pairs_per_stratum", "bootstrap_draws", "generation_seeds",
                                    "simultaneous_contrast_tail")),
}


def encoded(value: object) -> bytes:
    return dump_json(value).encode()


def verify_manifest(root: Path) -> dict:
    manifest = json.loads((root / "MANIFEST.json").read_bytes())
    if manifest["artifact"] != VERSION:
        raise ValueError("Unexpected bundle version.")
    for name, expected in manifest["file_sha256"].items():
        file = (root / name).resolve()
        if not file.is_relative_to(root) or sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Bundle checksum mismatch in {name}.")
    return manifest


def verify_distances(dataset: dict) -> int:
    bound = dataset["max_leaves"]
    for case in dataset["cases"]:
        a, b = (parse_term(case[key], bound) for key in ("a", "b"))
        for direction, start, end in (("forward_oracle", a, b), ("reverse_oracle", b, a)):
            supplied = [parse_term(term, bound) for term in case[direction]["chain"]]
            witness_length = len(check_chain(supplied, start, end, bound))
            computed = shortest_chain(start, end, bound)
            if computed.status != "exact" or witness_length != case["minimum"] or computed.distance != witness_length:
                raise ValueError(f"Incorrect minimum for {case['id']}/{direction}.")
    return len(dataset["cases"])


def decode_outcomes(dataset: dict, records: list[dict]) -> tuple[dict, Counter]:
    tasks, truncated = [], Counter()
    seen = set()
    for case, record in zip(dataset["cases"], records, strict=True):
        task_id = case["id"]
        attempts = record["attempts"]
        if (set(record) != {"id", "attempts", "truncations_at_token_limit"}
                or record["id"] != task_id or task_id in seen or set(attempts) != set(SLOTS)):
            raise ValueError(f"Invalid outcome roster for {task_id}.")
        seen.add(task_id)
        for verdict in attempts.values():
            if set(verdict) != set(VERDICT_FIELDS) or verdict["status"] not in VERDICTS:
                raise ValueError(f"Invalid verdict fields for {task_id}.")
            length, excess = verdict["length"], verdict["excess"]
            if verdict["status"] == "valid":
                if type(length) is not int or type(excess) is not int or excess < 0 or length != case["minimum"] + excess:
                    raise ValueError(f"Incorrect excess for {task_id}.")
            elif length is not None or excess is not None:
                raise ValueError(f"Rejected response has length data for {task_id}.")
        count = record["truncations_at_token_limit"]
        if type(count) is not int or not 0 <= count <= sum(v["status"] == "truncated" for v in attempts.values()):
            raise ValueError(f"Invalid truncation count for {task_id}.")
        truncated[task_id] = count
        blocks = {
            name: [min((attempts[slot]["excess"] for slot in pair if attempts[slot]["excess"] is not None),
                       default=None) for pair in combinations]
            for name, combinations in PAIRINGS.items()
        }
        tasks.append({"id": task_id, "attempts": attempts, "best_excess_by_block": blocks})
    return {"tasks": tasks}, truncated


def reproduce() -> dict:
    manifest = verify_manifest(ROOT)
    qwen = verify_distances(json.loads((ROOT / "tasks.json").read_bytes()))
    for name in ("verified-outcomes", "verified-reverse"):
        command = [sys.executable, "-B", "-I", str(ROOT / name / f"{name.replace('-', '_')}.py"), "reproduce"]
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True)

    counts, estimates, studies = {}, {}, {}
    for name, estimator in (("distance-two", _primary), ("distance-comparison", _estimate)):
        folder = ROOT / "gpt-oss" / name
        dataset, records, plan, expected = (json.loads((folder / file).read_bytes()) for file in (
            "tasks.json", "outcomes.json", "bootstrap.json", "expected.json",
        ))
        counts[name] = verify_distances(dataset)
        evaluated, truncations = decode_outcomes(dataset, records)
        estimates[name] = estimator(dataset, evaluated, plan)
        if estimates[name] != expected:
            raise ValueError(f"The primary estimates changed for {name}.")
        studies[name] = describe_tasks(dataset, evaluated, truncations)

    result = summarize_runs(studies["distance-comparison"], studies["distance-two"])
    if sha256(encoded(result)).hexdigest() != manifest["data_review_sha256"]:
        raise ValueError("The post hoc analysis differs from the sealed report calculation.")
    if {"qwen": qwen, **counts} != manifest["task_pairs"]:
        raise ValueError("The task counts differ from the manifest.")
    return {
        "pairs": manifest["task_pairs"], "directional_certificates": 2 * (qwen + sum(counts.values())),
        "gpt_oss_verdicts": 4 * sum(counts.values()), "qwen_analyses": 2,
        "distance_interaction": estimates["distance-comparison"]["depth_interaction"],
        "standardized_change": result["standardized_by_rules_and_endpoint_sizes"]["gain_change_3_minus_2"],
    }


def dependency_sources() -> set[str]:
    packages = ("analysis", "experiments", "proof_length")
    pending = ["analysis/verified_article_artifact.py"]
    sources = set()
    while pending:
        name = pending.pop()
        if name in sources:
            continue
        sources.add(name)
        package = name.split("/")[0]
        if (ROOT / package / "__init__.py").is_file():
            sources.add(f"{package}/__init__.py")
        for node in ast.walk(ast.parse((ROOT / name).read_bytes())):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level == 1 and node.module is None:
                targets = [f"{package}.{alias.name}" for alias in node.names]
            else:
                targets = [f"{package}.{node.module}" if node.level == 1 else node.module or ""]
            for target in targets:
                if target.split(".")[0] not in packages or "." not in target:
                    continue
                dependency = target.replace(".", "/") + ".py"
                if (ROOT / dependency).is_file():
                    pending.append(dependency)
    return sources


def export() -> dict:
    with ZipFile(ROOT / "article-package/verified-zenodo-candidate-v0.2.zip") as base:
        original = json.loads(base.read("MANIFEST.json"))
        files = {name: base.read(name) for name in original["file_sha256"]}
        if any(sha256(payload).hexdigest() != original["file_sha256"][name] for name, payload in files.items()):
            raise ValueError("The base Qwen candidate failed its manifest check.")
    files.update({name: (ROOT / name).read_bytes() for name in dependency_sources()})
    counts = {"qwen": original["task_pairs"]}
    sources, studies = {}, {}
    for name, (directory, keys) in STUDIES.items():
        folder = ROOT / directory
        dataset, plan, evaluation, truncations, fingerprints = read_verified_run(folder)
        payload = {
            "max_leaves": dataset["max_leaves"],
            "cases": [
                {**{key: case[key] for key in CASE_FIELDS},
                 **{key: {"chain": case[key]["chain"]} for key in ("forward_oracle", "reverse_oracle")}}
                for case in dataset["cases"]
            ],
        }
        records = [
            {"id": task["id"], "truncations_at_token_limit": truncations[task["id"]],
             "attempts": {slot: {key: verdict[key] for key in VERDICT_FIELDS}
                          for slot, verdict in task["attempts"].items()}}
            for task in evaluation["tasks"]
        ]
        sealed = json.loads((folder / "analysis.json").read_bytes())
        expected = sealed["primary"] if name == "distance-two" else {
            key: sealed[key] for key in ("by_distance", "depth_interaction")
        }
        for key, value in (("tasks", payload), ("outcomes", records), ("expected", expected),
                           ("bootstrap", {key: plan[key] for key in keys})):
            files[f"gpt-oss/{name}/{key}.json"] = encoded(value)
        counts[name] = len(payload["cases"])
        sources[directory] = fingerprints
        studies[name] = describe_tasks(payload, evaluation, truncations)
    result = summarize_runs(studies["distance-comparison"], studies["distance-two"])
    for name, source in (("README.md", "verified-article-readme.md"),
                         ("LICENSES.md", "verified-article-licenses.md"),
                         ("LICENSE-MIT.txt", "verified-article-mit.txt")):
        files[name] = (ROOT / "article-package" / source).read_bytes()
    files["MANIFEST.json"] = encoded({
        "artifact": VERSION, "task_pairs": counts, "gpt_oss_source_sha256": sources,
        "data_review_sha256": sha256(encoded(result)).hexdigest(),
        "file_sha256": {name: sha256(data).hexdigest() for name, data in sorted(files.items())},
    })
    archive_name = f"{VERSION}.zip"
    with TemporaryDirectory(prefix="proof-article-bundle-") as temporary:
        stage = Path(temporary).resolve()
        if not stage.is_relative_to(Path(gettempdir()).resolve()):
            raise ValueError("Unexpected archive staging path.")
        archive = stage / archive_name
        with ZipFile(archive, "x") as zipped:
            for name, data in sorted(files.items()):
                zipped.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)
        clean = stage / "unpacked"
        clean.mkdir()
        with ZipFile(archive) as zipped:
            if zipped.testzip() or set(zipped.namelist()) != files.keys():
                raise ValueError("Invalid archive structure or integrity.")
            zipped.extractall(clean)
        command = [sys.executable, "-B", "-m", "analysis.verified_article_artifact", "reproduce"]
        check = subprocess.run(command, cwd=clean, capture_output=True, text=True, encoding="utf-8")
        if check.returncode:
            raise RuntimeError(check.stderr)
        verified = json.loads(check.stdout)
        data = archive.read_bytes()
    output = ROOT / "article-package" / archive_name
    if output.is_file():
        if output.read_bytes() != data:
            raise FileExistsError(f"A different {archive_name} already exists. Choose a new version.")
    else:
        with output.open("xb") as handle:
            handle.write(data)
    return {**verified, "zip_members": len(files), "sha256": sha256(data).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "reproduce"))
    args = parser.parse_args()
    print(dump_json(export() if args.action == "export" else reproduce()), end="")


if __name__ == "__main__":
    main()
