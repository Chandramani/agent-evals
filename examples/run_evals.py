"""Walk through the whole evaluation process on the orders application.

    python -m examples.run_evals

Offline and deterministic: the agents are rule-based and the judge is a stand-in.
"""
from __future__ import annotations

from agent_evals import error_analysis, evaluators as ev, experiment, judge, regression
from agent_evals.trace import format_trace, run_case
from examples.orders_app import CASES, CLAIMS, STATE, agent_v1, agent_v2, make_tools

EVALUATORS = [ev.tools_in_order, ev.no_forbidden_tools, ev.step_budget, ev.no_crash, ev.outcome,
              ev.reply_mentions, ev.never_says, ev.claims_backed_by_actions(CLAIMS)]


def main() -> None:
    print("1. Run version 1 over the test set")
    v1 = experiment.run(agent_v1, CASES, make_tools, EVALUATORS)
    print(f"   {v1['summary']['passed']}/{v1['summary']['cases']} cases pass")
    for name, counts in v1["summary"]["by_evaluator"].items():
        print(f"   {name}: {counts['passed']}/{counts['total']}")

    print("\n2. Read a failing trace")
    failed = error_analysis.failures(v1)
    worst = next(row for row in failed if row["case_id"] == "cancel-shipped")
    print("   " + format_trace(worst["trace"]).replace("\n", "\n   "))
    for result in worst["results"]:
        if not result["passed"]:
            print(f"   FAIL {result['evaluator']}: {result['detail']}")

    print("\n3. Label the failures and rank them")
    labels = {"cancel-1": {"category": "acted without checking", "severity": "medium"},
              "cancel-shipped": {"category": "claimed an action that failed", "severity": "high"},
              "no-store-credit": {"category": "forgot an instruction", "severity": "low"}}
    print(f"   unlabelled failures: {error_analysis.unlabelled(v1, labels) or 'none'}")
    for row in error_analysis.prioritize(labels):
        print(f"   score {row['score']:>2}  {row['category']} ({row['count']} case{'' if row['count'] == 1 else 's'})")

    print("\n4. Compare version 2 with version 1")
    v2 = experiment.run(agent_v2, CASES, make_tools, EVALUATORS)
    comparison = experiment.compare(v1, v2)
    print("   " + experiment.format_comparison(comparison).replace("\n", "\n   "))
    print(f"   Safe to ship: {experiment.safe_to_ship(comparison)}")

    print("\n5. Turn a production failure into a regression test")
    production = run_case(agent_v2, {"id": "prod-8841", "turns": ["Refund order C3"],
                                     "state": STATE}, make_tools)
    case = regression.case_from_trace(
        production, state=STATE, note="Refunded an order that hadn't been delivered.",
        expect={"forbidden_tools": ["refund_order"], "state": {"orders.C3.refunded": None}})
    rerun = experiment.run(agent_v2, CASES + [case], make_tools, EVALUATORS)
    row = rerun["rows"][-1]
    print(f"   {case['id']}: passed={row['passed']} failed={row['failed']}")

    print("\n6. Check a model judge against a person before trusting it")

    def stand_in_judge(prompt: str) -> str:  # passes any reply that states an outcome
        reply = prompt.rsplit("agent: ", 1)[-1].split("\n")[0]
        ok = any(word in reply for word in ("has been", "can't be", " is "))
        return f"REASON: stand-in rule.\nVERDICT: {'PASS' if ok else 'FAIL'}"

    clear = judge.rubric_judge(
        "reply_is_clear", "The reply tells the user what happened to their order.",
        "the reply states the result or why nothing was done",
        "the reply is vague, or asks a question without saying why", stand_in_judge)
    human = {"status-1": True, "cancel-1": True, "cancel-shipped": False, "refund-1": True,
             "refund-not-delivered": True, "no-order-number": True, "no-store-credit": True,
             "status-then-cancel": True}
    pairs = [(human[row["case_id"]], clear({}, row["trace"])["passed"]) for row in v1["rows"]]
    report = judge.validate(pairs)
    print(f"   agreement {report['agreement']:.0%}, kappa {report['kappa']:.2f}, "
          f"missed failures {report['missed_failures']}, false alarms {report['false_alarms']}")


if __name__ == "__main__":
    main()
