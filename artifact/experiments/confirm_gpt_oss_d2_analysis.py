"""Validate a sealed GPT-OSS run and reproduce its paired analyses offline."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from proof_length.evaluate import FORWARD_PAIR, INCOMPLETE, REVERSE_PAIR, dump_json, evaluate

from .confirm_gpt_oss_d2_io import atomic_json as _atomic_json, atomic_replace
from .paired import _percentile


STRATEGIES = ("forward_repeat", "reverse_repeat", "mixed")
BASELINES = STRATEGIES[:2]
TRANSPORT_STATUSES = INCOMPLETE | {"ok"}
UNCERTAIN_DISPATCH = "Prior execution ended after dispatch was reserved. Completion is unknown."


def _sha(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def _policy_scores(scores: dict) -> tuple[float, float, float]:
    f = sum(scores[slot]["excess"] == 0 for slot in FORWARD_PAIR)
    r = sum(scores[slot]["excess"] == 0 for slot in REVERSE_PAIR)
    return float(f > 0), float(r > 0), 1.0 - (2 - f) * (2 - r) / 4


def _paired_intervals(groups: list[list[tuple[float, float]]], seed: int, draws: int) -> dict:
    rng = Random(seed)
    count = sum(map(len, groups))
    samples = [[], []]
    for _ in range(draws):
        forward = reverse = 0.0
        for group in groups:
            paired = rng.choices(group, k=len(group))
            forward += sum(pair[0] for pair in paired)
            reverse += sum(pair[1] for pair in paired)
        samples[0].append(forward / count)
        samples[1].append(reverse / count)
    intervals = {}
    for index, baseline in enumerate(BASELINES):
        ordered = sorted(samples[index])
        intervals[f"mixed_minus_{baseline}"] = {
            "estimate": sum(pair[index] for group in groups for pair in group) / count,
            "interval_97_5": [_percentile(ordered, p) for p in (0.0125, 0.9875)],
        }
    return intervals


def _best_fixed(contrasts: dict, threshold: float) -> dict:
    contrasts = list(contrasts.values())
    lower, upper = (min(row["interval_97_5"][i] for row in contrasts) for i in (0, 1))
    above_threshold, below_threshold = lower > threshold, upper < threshold
    threshold_status = "inconclusive"
    if above_threshold:
        threshold_status = "supported"
    elif below_threshold:
        threshold_status = "excluded"
    return {
        "estimate": min(row["estimate"] for row in contrasts),
        "interval_95": [lower, upper],
        "lower_above_zero": lower > 0,
        "lower_above_threshold": above_threshold,
        "upper_below_threshold": below_threshold,
        "threshold_status": threshold_status,
        "threshold": threshold,
    }


def _rates(scores: list[tuple[float, float, float]]) -> dict:
    return {name: sum(row[i] for row in scores) / len(scores) for i, name in enumerate(STRATEGIES)}


def _primary(dataset: dict, evaluation: dict, plan: dict) -> dict:
    verified = {task["id"]: task["attempts"] for task in evaluation["tasks"]}
    groups = {"equal": [], "different": []}
    for case in dataset["cases"]:
        stratum = "equal" if case["leaves"][0] == case["leaves"][1] else "different"
        groups[stratum].append(_policy_scores(verified[case["id"]]))
    equal, different = groups.values()
    if not equal or len(equal) != len(different):
        raise ValueError("The primary analysis requires two equal-sized, nonempty strata.")
    paired = _paired_intervals(
        [[(m - f, m - r) for f, r, m in group] for group in groups.values()],
        plan["bootstrap_seed"],
        plan["bootstrap_draws"],
    )
    rates = _rates(equal + different)
    stronger = "tie"
    if rates[BASELINES[0]] != rates[BASELINES[1]]:
        stronger = max(BASELINES, key=rates.__getitem__)
    return {
        "strategy_rates": rates,
        "stronger_fixed_repeat": stronger,
        "paired_differences": paired,
        "mixed_minus_best_fixed_repeat": _best_fixed(paired, plan["threshold_pp"] / 100),
        "by_size": {
            name: {
                "tasks": len(group),
                "strategy_rates": _rates(group),
                "mixed_minus_forward_repeat": sum(m - f for f, _, m in group) / len(group),
                "mixed_minus_reverse_repeat": sum(m - r for _, r, m in group) / len(group),
            }
            for name, group in groups.items()
        },
        "bootstrap_seed": plan["bootstrap_seed"],
        "bootstrap_draws": plan["bootstrap_draws"],
    }


def _is_uncertain(row: dict) -> bool:
    return row["status"] == "provider_error" and row.get("error") == UNCERTAIN_DISPATCH


def _token_total(rows: list[dict], field: str) -> tuple[int | None, int]:
    reported = []
    for row in rows:
        usage = row.get("usage")
        value = usage.get(field) if isinstance(usage, dict) else None
        if type(value) is int and value >= 0:
            reported.append(value)
    return (sum(reported) if reported else None), len(reported)


def _usage(rows: list[dict], manifest: dict, uncertain: int) -> dict:
    input_tokens, input_reports = _token_total(rows, "prompt_eval_count")
    output_tokens, output_reports = _token_total(rows, "eval_count")
    return {
        "charged_requests": len(rows),
        "uncertain_requests": uncertain,
        "reported_input_tokens": input_tokens,
        "reported_output_tokens": output_tokens,
        "input_token_reports": input_reports,
        "output_token_reports": output_reports,
        "elapsed_seconds": manifest["elapsed_seconds"],
    }


def _examples(dataset: dict, evaluation: dict, rows: list[dict]) -> dict:
    cases = {task["id"]: task for task in dataset["cases"]}
    scores = {task["id"]: task["attempts"] for task in evaluation["tasks"]}
    optimal = valid = checked_failure = other_failure = None
    for i, row in enumerate(rows, 1):
        task, slot = row["task_id"], row["slot"]
        case, verdict = cases[task], scores[task][slot]
        start, goal = (case["a"], case["b"]) if slot in FORWARD_PAIR else (case["b"], case["a"])
        raw = row["raw"]
        example = {
            "task_id": task,
            "slot": slot,
            "seed": row["seed"],
            "log_line": i,
            "prompt_sha256": row["prompt_sha256"],
            "start": start,
            "goal": goal,
            "minimum": case["minimum"],
            "transport_status": row["status"],
            "verdict": verdict["status"],
            "length": verdict["length"],
            "excess": verdict["excess"],
            "detail": verdict["detail"],
            "raw": raw,
            "raw_sha256": _sha(raw.encode("utf-8")) if isinstance(raw, str) else None,
        }
        if verdict["status"] == "valid":
            if verdict["excess"] == 0 and optimal is None:
                optimal = example
            if valid is None:
                valid = example
        else:
            if row["status"] == "ok" and checked_failure is None:
                checked_failure = example
            if other_failure is None:
                other_failure = example
        if optimal is not None and checked_failure is not None:
            break
    return {"success": optimal or valid, "failure": checked_failure or other_failure}


def _analyze(directory: Path, plan: dict, prereg_sha: str, dataset: dict, schedule: list[dict]) -> dict:
    run = directory / "run"
    log = run / "attempts.jsonl"
    manifest_path = run / "manifest.json"
    if plan["slot_count"] != len(schedule) or plan["task_count"] != len(dataset["cases"]):
        raise ValueError("The design does not give the registered task and slot counts.")
    base = {
        "status": "not_started", "reason": None, "prereg_sha256": prereg_sha,
        "endpoint": plan["endpoint"], "model": plan["model"],
        "coverage": {
            "planned_tasks": plan["task_count"], "completed_tasks": 0,
            "planned_slots": len(schedule), "recorded_slots": 0, "remaining_slots": len(schedule),
        },
        "run": None,
    }
    if not manifest_path.exists():
        if log.exists() and log.stat().st_size:
            raise ValueError("An attempt log exists without a run manifest.")
        return base

    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["status"] not in {"complete", "incomplete"}
        or manifest["prereg_sha256"] != prereg_sha
        or manifest["endpoint"] != plan["endpoint"]
        or manifest["model_digest"] != plan["model"]["digest"]
        or not manifest["server_version"]
        or "server_version" in plan and manifest["server_version"] != plan["server_version"]
    ):
        raise ValueError("The run manifest does not match the registered model, endpoint, or design.")
    status = manifest["status"]
    recorded = manifest["recorded_slots"]
    lines = log.read_bytes().splitlines(keepends=True)
    if not 0 <= recorded <= min(len(lines), len(schedule)) or (
        status == "complete" and recorded != len(lines)
    ):
        raise ValueError("The attempt count does not match the recorded checkpoint.")
    payload = b"".join(lines[:recorded])
    if _sha(payload) != manifest["attempts_sha256"]:
        raise ValueError("The attempt journal does not match the checkpoint SHA-256.")
    rows = [json.loads(line) for line in lines[:recorded]]
    for actual, booked in zip(rows, schedule):
        if any(actual.get(key) != value for key, value in booked.items()):
            raise ValueError("The attempt journal is not the registered slot prefix.")
        if (
            actual["status"] not in TRANSPORT_STATUSES or "raw" not in actual
            or actual["status"] == "ok" and not isinstance(actual["raw"], str)
        ):
            raise ValueError("An attempt has an unsupported status or final response type.")
    uncertain = sum(map(_is_uncertain, rows))
    if manifest.get("charged_requests", recorded) != recorded or manifest.get("uncertain_requests", uncertain) != uncertain:
        raise ValueError("The manifest request counts do not match the recorded slots.")

    planned_counts = Counter(slot["task_id"] for slot in schedule)
    task_counts = Counter(row["task_id"] for row in rows)
    base["coverage"].update(
        completed_tasks=sum(task_counts[task] == count for task, count in planned_counts.items()),
        recorded_slots=recorded, remaining_slots=len(schedule) - recorded,
    )
    base.update(
        status=status, reason=manifest["reason"],
        run={key: manifest[key] for key in ("attempts_sha256", "server_version", "started_utc", "updated_utc", "elapsed_seconds")},
    )
    if status == "incomplete":
        return base
    if recorded != len(schedule):
        raise ValueError("A complete run must cover all registered slots.")
    evaluation = evaluate(dataset, rows)
    primary = _primary(dataset, evaluation, plan)
    secondary = {
        "two_attempt": {name: evaluation["two_attempt"][name] for name in STRATEGIES},
        "single_attempt": evaluation["single_attempt"],
        "attempt_verdict_counts": evaluation["status_counts"],
        "transport_status_counts": dict(Counter(row["status"] for row in rows)),
    }
    return {
        **base, "primary": primary, "secondary": secondary, "usage": _usage(rows, manifest, uncertain),
        "examples": _examples(dataset, evaluation, rows),
    }


def analyze(directory: Path) -> dict:
    from .confirm_gpt_oss_d2_design import load

    return _analyze(directory, *load(directory))


def _points(value: float, signed: bool = True) -> str:
    return format(100 * value, "+.2f" if signed else ".2f").replace(".", ",")


def _interval(interval: list[float]) -> str:
    return f"от {_points(interval[0])} до {_points(interval[1])} п.п."


def _example_text(title: str, example: dict | None) -> list[str]:
    if example is None:
        return [f"### {title}", "", "Такого случая в журнале нет.", ""]
    reference = f"строка {example['log_line']}"
    verdict = example["verdict"]
    length = f" Длина {example['length']}, точный минимум {example['minimum']}." if example["length"] is not None else ""
    raw = json.dumps(example["raw"], ensure_ascii=True)
    return [
        f"### {title}",
        "",
        f"Задача `{example['task_id']}/{example['slot']}`, {reference} журнала. "
        f"Транспортный статус `{example['transport_status']}`, вердикт `{verdict}`.{length} "
        "[Журнал](run/attempts.jsonl), [детали проверки](analysis.json).",
        "",
        f"Начальный терм `{example['start']}`. Конечный терм `{example['goal']}`.",
        "",
        "```text",
        raw,
        "```",
        "",
    ]


def render_report(analysis: dict) -> str:
    primary = analysis["primary"]
    combined = primary["mixed_minus_best_fixed_repeat"]
    rates = primary["strategy_rates"]
    limits = combined["interval_95"]
    threshold = _points(combined["threshold"])
    threshold_text = {
        "supported": f"Интервал подтверждает выигрыш свыше {threshold} п.п.",
        "excluded": f"Интервал исключает выигрыш в {threshold} п.п.",
        "inconclusive": f"Порог {threshold} п.п. остаётся неопределённым.",
    }[combined["threshold_status"]]
    sign_text = "Интервал целиком выше нуля." if combined["lower_above_zero"] else (
        "Интервал целиком ниже нуля." if limits[1] < 0 else "Интервал включает ноль."
    )
    strategy_names = {
        "forward_repeat": "Два прямых запроса", "reverse_repeat": "Два обратных запроса",
        "mixed": "По одному запросу в каждую сторону",
    }
    model, coverage = analysis["model"], analysis["coverage"]
    lines = [
        "# Проверка смены направления на GPT-OSS",
        "",
        f"На {coverage['completed_tasks']} двушаговых задачах разность между смешанной политикой и сильнейшим "
        f"фиксированным повтором составила **{_points(combined['estimate'])} п.п.** Консервативный 95%-й "
        f"интервал составил {_interval(limits)}. {sign_text} {threshold_text} [Числа](analysis.json).",
        "",
        f"Снимок `{model['tag']}` с хешем `{model['digest']}`, режим think `{model['think']}`, "
        f"интерфейс `{analysis['endpoint']}`. Доли относятся к этой выборке и заданным правилам. "
        "Каждая политика имеет до двух запросов на задачу. Для смешанной политики четыре межнаправленные пары "
        "усредняются внутри задачи. [Дизайн](prereg.json), [задачи](tasks.json).",
        "",
        "| Политика | Оптимальная цепочка | Любая допустимая | Средний избыток при успехе |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in STRATEGIES:
        metrics = analysis["secondary"]["two_attempt"][name]
        excess = metrics["mean_excess_given_valid"]
        formatted_excess = "нет успехов" if excess is None else f"{excess:.2f}".replace(".", ",")
        lines.append(
            f"| {strategy_names[name]} | {_points(rates[name], False)}% | {_points(metrics['valid'], False)}% "
            f"| {formatted_excess} |"
        )
    lines.extend(["", "## Парные разности", ""])
    for baseline in BASELINES:
        comparison = primary["paired_differences"][f"mixed_minus_{baseline}"]
        lines.append(
            f"- Относительно политики «{strategy_names[baseline]}» разность составила "
            f"{_points(comparison['estimate'])} п.п. Отдельный 97,5%-й интервал {_interval(comparison['interval_97_5'])}."
        )
    stronger = primary["stronger_fixed_repeat"]
    stronger_text = "Оба фиксированных повтора дали одинаковую долю оптимумов."
    if stronger != "tie":
        stronger_text = f"На этой выборке из двух фиксированных политик чаще находила оптимум политика «{strategy_names[stronger]}»."
    lines.extend([
        "",
        f"{stronger_text} "
        f"Обе разности пересчитаны совместно в {primary['bootstrap_draws']} бутстрэп-повторах по задачам "
        "внутри двух страт. Для разности с сильнейшим повтором взяты минимумы нижних и верхних границ "
        "по двум отдельным интервалам. [Предрегистрация](prereg.json).",
        "",
        "## Ответы и расход",
        "",
    ])
    usage = analysis["usage"]
    lines.append(
        f"Зарегистрировано {usage['charged_requests']} попыток, включая {usage['uncertain_requests']} "
        f"попыток с неопределённым исходом отправки. Время по манифесту {usage['elapsed_seconds']:.2f} с. "
        f"Входные токены зарегистрированы для {usage['input_token_reports']} попыток, "
        f"выходные для {usage['output_token_reports']}. [Манифест](run/manifest.json)."
    )
    input_tokens = usage["reported_input_tokens"]
    output_tokens = usage["reported_output_tokens"]
    lines.extend([
        "",
        f"Учтено входных токенов {input_tokens if input_tokens is not None else 'нет данных'}. "
        f"Учтено выходных токенов {output_tokens if output_tokens is not None else 'нет данных'}.",
        "",
        "| Вердикт проверки | Число |",
        "| --- | ---: |",
        *(f"| `{name}` | {count} |" for name, count in sorted(analysis["secondary"]["attempt_verdict_counts"].items())),
        "",
        "## Проверяемые примеры",
        "",
        *_example_text("Корректная цепочка", analysis["examples"]["success"]),
        *_example_text("Неуспешная попытка", analysis["examples"]["failure"]),
        "## Пересчёт",
        "",
        "```powershell",
        "python -B -m experiments.confirm_gpt_oss_d2_analysis --output confirm-gpt-oss-d2-v0.1",
        "```",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.output)
    if report["status"] == "complete":
        report_path = args.output / "report.md"
        pending = report_path.with_suffix(".next")
        pending.write_bytes(render_report(report).encode("utf-8"))
        atomic_replace(pending, report_path)
        _atomic_json(args.output / "analysis.json", report)
    print(dump_json(report), end="")


if __name__ == "__main__":
    main()
