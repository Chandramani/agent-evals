"""Experiments: run an agent version over the test set, then compare versions.

A change that fixes one thing often breaks another. Comparing two versions on
the same cases with the same evaluators shows both: which cases were fixed,
which regressed, and what the change cost in tool calls.
"""
from __future__ import annotations

from .evaluators import Evaluator, evaluate
from .trace import Agent, MakeTools, run_case, tool_calls


def run(agent: Agent, cases: list[dict], make_tools: MakeTools,
        evaluators: list[Evaluator]) -> dict:
    """Run every case and score it. A case passes when every applicable evaluator passes."""
    rows = []
    for case in cases:
        trace = run_case(agent, case, make_tools)
        results = evaluate(case, trace, evaluators)
        rows.append({"case_id": case["id"], "tags": case.get("tags", []),
                     "passed": all(r["passed"] for r in results),
                     "failed": [r["evaluator"] for r in results if not r["passed"]],
                     "results": results, "steps": len(tool_calls(trace)), "trace": trace})
    return {"rows": rows, "summary": summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    by_evaluator: dict[str, list[int]] = {}
    for row in rows:
        for result in row["results"]:
            counts = by_evaluator.setdefault(result["evaluator"], [0, 0])
            counts[0] += result["passed"]
            counts[1] += 1
    by_tag: dict[str, list[int]] = {}
    for row in rows:
        for tag in row["tags"]:
            counts = by_tag.setdefault(tag, [0, 0])
            counts[0] += row["passed"]
            counts[1] += 1
    return {"cases": len(rows),
            "passed": sum(row["passed"] for row in rows),
            "pass_rate": sum(row["passed"] for row in rows) / len(rows) if rows else 0.0,
            "average_steps": sum(row["steps"] for row in rows) / len(rows) if rows else 0.0,
            "by_evaluator": {name: {"passed": p, "total": t}
                             for name, (p, t) in sorted(by_evaluator.items())},
            "by_tag": {tag: {"passed": p, "total": t} for tag, (p, t) in sorted(by_tag.items())}}


def format_summary(run: dict) -> str:
    summary = run["summary"]
    lines = [f"Pass rate: {summary['passed']}/{summary['cases']} ({summary['pass_rate']:.0%})",
             f"Average tool calls: {summary['average_steps']:.1f}", "", "By evaluator:"]
    lines += [f"  {name}: {c['passed']}/{c['total']}" for name, c in summary["by_evaluator"].items()]
    if summary["by_tag"]:
        lines += ["", "By tag:"]
        lines += [f"  {tag}: {c['passed']}/{c['total']}" for tag, c in summary["by_tag"].items()]
    failed = [row for row in run["rows"] if not row["passed"]]
    if failed:
        lines += ["", "Failures:"]
        for row in failed:
            for result in row["results"]:
                if not result["passed"]:
                    lines.append(f"  {row['case_id']}: {result['evaluator']}: {result['detail']}")
    return "\n".join(lines)


def compare(baseline: dict, candidate: dict) -> dict:
    """Case-by-case difference between two runs over the same cases."""
    before = {row["case_id"]: row for row in baseline["rows"]}
    after = {row["case_id"]: row for row in candidate["rows"]}
    if before.keys() != after.keys():
        raise ValueError("Both runs must cover the same cases.")
    fixed = sorted(c for c in before if not before[c]["passed"] and after[c]["passed"])
    regressed = sorted(c for c in before if before[c]["passed"] and not after[c]["passed"])
    return {"pass_rate_before": baseline["summary"]["pass_rate"],
            "pass_rate_after": candidate["summary"]["pass_rate"],
            "fixed": fixed,
            "regressed": [{"case_id": c, "failed": after[c]["failed"]} for c in regressed],
            "still_failing": sorted(c for c in before
                                    if not before[c]["passed"] and not after[c]["passed"]),
            "average_steps_before": baseline["summary"]["average_steps"],
            "average_steps_after": candidate["summary"]["average_steps"]}


def safe_to_ship(comparison: dict, max_regressions: int = 0) -> bool:
    """A higher pass rate isn't enough. The change must also break nothing that worked."""
    return (comparison["pass_rate_after"] >= comparison["pass_rate_before"]
            and len(comparison["regressed"]) <= max_regressions)


def format_comparison(comparison: dict) -> str:
    lines = [f"Pass rate: {comparison['pass_rate_before']:.0%} -> {comparison['pass_rate_after']:.0%}",
             f"Average tool calls: {comparison['average_steps_before']:.1f} -> "
             f"{comparison['average_steps_after']:.1f}",
             f"Fixed: {', '.join(comparison['fixed']) or 'none'}",
             "Regressed: " + (", ".join(f"{r['case_id']} ({', '.join(r['failed'])})"
                                        for r in comparison["regressed"]) or "none"),
             f"Still failing: {', '.join(comparison['still_failing']) or 'none'}"]
    return "\n".join(lines)
