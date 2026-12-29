#!/usr/bin/env python3
"""Summarize a saved EvaMM evaluation without loading models or datasets."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evamm.evaluation import accuracy


def summarize(payload: dict, group_by: str = "type") -> dict:
    records = payload["records"]
    if len({str(row["id"]) for row in records}) != len(records):
        raise ValueError("Duplicate question IDs in evaluation results")
    groups = defaultdict(list)
    metrics = defaultdict(list)
    statuses = Counter()
    for row in records:
        statuses[row["status"]] += 1
        groups[str(row.get(group_by) or "unknown")].append(row)
        usage = row.get("usage", {}).get("agent", {})
        values = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "seconds": row.get("timing", {}).get("total"),
            "retrieval_rounds": row.get("evidence", {}).get("retrieval_rounds"),
        }
        for key, value in values.items():
            if value is not None:
                metrics[key].append(value)

    return {
        "accuracy": accuracy(records),
        "selected": payload.get("summary", {}).get("selected", len(records)),
        "statuses": dict(sorted(statuses.items())),
        "group_by": group_by,
        "groups": {label: accuracy(rows) for label, rows in sorted(groups.items())},
        "means": {k: {"value": round(mean(v), 2), "count": len(v)} for k, v in metrics.items()},
    }


def print_summary(report: dict) -> None:
    def score_line(label, score):
        percent = "n/a" if score["percent"] is None else f"{score['percent']:.2f}%"
        print(f"{label:<24} {score['correct']:>5}/{score['scored']:<5} {percent:>8}")

    score_line("Overall", report["accuracy"])
    print(f"Processed {report['accuracy']['scored']}/{report['selected']}")
    print("  ".join(f"{name}={count}" for name, count in report["statuses"].items()))
    if report["groups"]:
        print(f"\nBy {report['group_by']}")
        for label, score in report["groups"].items():
            score_line(label, score)
    if report["means"]:
        print("\nMean per question with recorded values")
        for name, stat in report["means"].items():
            print(f"{name:<24} {stat['value']:>10.2f}  (n={stat['count']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Evaluation JSON file, including partial runs.")
    parser.add_argument(
        "--group-by",
        choices=["type", "domain", "sub_category", "subject_id", "split"],
        default="type",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable results.")
    args = parser.parse_args()
    try:
        with args.results.open(encoding="utf-8") as stream:
            report = summarize(json.load(stream), args.group_by)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot read evaluation results: {exc}")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_summary(report)


if __name__ == "__main__":
    main()
