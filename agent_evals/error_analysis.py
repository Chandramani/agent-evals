"""Error analysis: read the failures, name them, and decide what to fix first.

Evaluators say that a case failed. Reading the trace says why. Each failure gets
a label a person chooses, such as "acted without checking", and a severity.
Failures are then ranked by how often they happen times how much harm they do,
so a rare failure that moves money outranks a common cosmetic one.
"""
from __future__ import annotations

from collections import defaultdict

SEVERITY = {"low": 1, "medium": 3, "high": 9}


def failures(run: dict) -> list[dict]:
    """The failed cases from a run, ready to be read and labelled."""
    return [row for row in run["rows"] if not row["passed"]]


def unlabelled(run: dict, labels: dict[str, dict]) -> list[str]:
    """Failed cases nobody has looked at yet."""
    return [row["case_id"] for row in failures(run) if row["case_id"] not in labels]


def prioritize(labels: dict[str, dict]) -> list[dict]:
    """Rank failure categories. `labels` maps case id to {"category", "severity"}."""
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for case_id, label in labels.items():
        if label["severity"] not in SEVERITY:
            raise ValueError(f"severity must be one of {sorted(SEVERITY)}")
        groups[label["category"]].append((case_id, SEVERITY[label["severity"]]))
    ranked = [{"category": category, "count": len(items),
               "score": sum(weight for _, weight in items),
               "cases": sorted(case_id for case_id, _ in items)}
              for category, items in groups.items()]
    return sorted(ranked, key=lambda row: (-row["score"], row["category"]))
