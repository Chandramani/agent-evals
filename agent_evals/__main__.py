"""Run a test set from the command line and gate a release on the result.

    python -m agent_evals --app examples.orders_app --agent agent_v2
    python -m agent_evals --app examples.orders_app --agent agent_v2 --min-pass-rate 0.9
    python -m agent_evals --app examples.orders_app --agent agent_v2 --baseline agent_v1

The app is a module that defines `make_tools(state)` and `CASES`, and optionally
`EVALUATORS`. Agents are functions in that module, or "module:function" for one
defined elsewhere.

Exit status: 0 on success, 1 if the pass rate is below --min-pass-rate or the
agent regresses against --baseline, 2 for a usage error.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys

from . import evaluators, experiment


def _load_agent(app, spec: str):
    if ":" in spec:
        module_name, _, function_name = spec.partition(":")
        return getattr(importlib.import_module(module_name), function_name)
    return getattr(app, spec)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent_evals",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--app", required=True, help="module with make_tools and CASES")
    parser.add_argument("--agent", required=True, help="function name in the app, or module:function")
    parser.add_argument("--cases", help="JSON file of cases, instead of the app's CASES")
    parser.add_argument("--baseline", help="agent to compare against; any regression fails the run")
    parser.add_argument("--min-pass-rate", type=float, default=0.0,
                        help="fail the run if the pass rate is below this (0 to 1)")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)

    try:
        app = importlib.import_module(args.app)
        agent = _load_agent(app, args.agent)
        baseline = _load_agent(app, args.baseline) if args.baseline else None
        if args.cases:
            with open(args.cases, encoding="utf-8") as handle:
                cases = json.load(handle)
        else:
            cases = app.CASES
        make_tools = app.make_tools
    except (ImportError, AttributeError, OSError, json.JSONDecodeError) as error:
        print(f"Could not load: {error}", file=sys.stderr)
        return 2
    checks = getattr(app, "EVALUATORS", evaluators.DEFAULT)

    run = experiment.run(agent, cases, make_tools, checks)
    comparison = None
    if baseline:
        comparison = experiment.compare(experiment.run(baseline, cases, make_tools, checks), run)

    if args.json:
        print(json.dumps({"summary": run["summary"], "comparison": comparison}, indent=2))
    else:
        print(experiment.format_summary(run))
        if comparison:
            print("\nAgainst the baseline:\n" + experiment.format_comparison(comparison))

    status = 0
    if run["summary"]["pass_rate"] < args.min_pass_rate:
        print(f"\nBelow the release gate of {args.min_pass_rate:.0%}.", file=sys.stderr)
        status = 1
    if comparison and not experiment.safe_to_ship(comparison):
        print("\nRegressed against the baseline.", file=sys.stderr)
        status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
