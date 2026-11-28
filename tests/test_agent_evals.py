import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agent_evals import error_analysis, evaluators as ev, experiment, judge, regression, trace
from examples.orders_app import CASES, EVALUATORS, STATE, agent_v1, agent_v2, make_tools



def case(case_id):
    return next(c for c in CASES if c["id"] == case_id)


class TraceTests(unittest.TestCase):
    def test_records_calls_errors_and_final_state(self):
        t = trace.run_case(agent_v1, case("cancel-shipped"), make_tools)
        step = t["turns"][0]["steps"][0]
        self.assertEqual((step["tool"], step["args"]), ("cancel_order", {"order_id": "C3"}))
        self.assertIn("ValueError", step["error"])
        self.assertEqual(t["final_state"]["orders"]["C3"]["status"], "shipped")

    def test_each_case_starts_from_a_fresh_state(self):
        trace.run_case(agent_v2, case("cancel-1"), make_tools)
        self.assertEqual(STATE["orders"]["A1"]["status"], "processing")

    def test_steps_are_kept_per_turn(self):
        t = trace.run_case(agent_v2, case("status-then-cancel"), make_tools)
        self.assertEqual([[s["tool"] for s in turn["steps"]] for turn in t["turns"]],
                         [["get_order"], ["get_order", "cancel_order"]])

    def test_crashing_agent_is_recorded_not_raised(self):
        def broken(history, tools):
            raise RuntimeError("boom")
        t = trace.run_case(broken, case("status-1"), make_tools)
        self.assertFalse(ev.no_crash(case("status-1"), t)["passed"])

    def test_save_and_load(self):
        t = trace.run_case(agent_v1, case("status-1"), make_tools)
        with tempfile.TemporaryDirectory() as tmp:
            trace.save(Path(tmp) / "runs" / "t.jsonl", [t])
            self.assertEqual(trace.load(Path(tmp) / "runs" / "t.jsonl")[0]["case_id"], "status-1")
        self.assertIn("get_order", trace.format_trace(t))


def fake_trace(tools, reply="ok", errors=()):
    steps = [{"tool": name, "args": {}, "result": None,
              "error": "E" if name in errors else None} for name in tools]
    return {"case_id": "x", "turns": [{"user": "u", "steps": steps, "reply": reply}],
            "final_state": {"orders": {"A1": {"status": "cancelled"}}}}


class EvaluatorTests(unittest.TestCase):
    def test_tools_in_order_allows_extra_calls_but_not_wrong_order(self):
        expect = {"expect": {"tools": ["a", "b"]}}
        self.assertTrue(ev.tools_in_order(expect, fake_trace(["a", "x", "b"]))["passed"])
        self.assertFalse(ev.tools_in_order(expect, fake_trace(["b", "a"]))["passed"])
        self.assertFalse(ev.tools_in_order(expect, fake_trace(["a"]))["passed"])
        self.assertTrue(ev.tools_in_order({"expect": {"tools": ["a", "a"]}},
                                          fake_trace(["a", "a"]))["passed"])
        self.assertFalse(ev.tools_in_order({"expect": {"tools": ["a", "a"]}},
                                           fake_trace(["a"]))["passed"])

    def test_evaluators_without_an_expectation_do_not_apply(self):
        self.assertIsNone(ev.tools_in_order({}, fake_trace([])))
        self.assertIsNone(ev.outcome({"expect": {}}, fake_trace([])))
        results = ev.evaluate({"expect": {"max_steps": 1}}, fake_trace(["a"]), EVALUATORS)
        self.assertEqual({r["evaluator"] for r in results},
                         {"step_budget", "no_crash", "claims_backed_by_actions"})

    def test_outcome_reads_dotted_paths(self):
        t = fake_trace([])
        self.assertTrue(ev.outcome({"expect": {"state": {"orders.A1.status": "cancelled"}}}, t)["passed"])
        result = ev.outcome({"expect": {"state": {"orders.A1.refunded": True}}}, t)
        self.assertFalse(result["passed"])
        self.assertIn("orders.A1.refunded", result["detail"])

    def test_claims_need_a_successful_action_in_the_same_turn(self):
        check = ev.claims_backed_by_actions({"has been cancelled": "cancel_order"})
        said = "Order A1 has been cancelled."
        self.assertTrue(check({}, fake_trace(["cancel_order"], said))["passed"])
        self.assertFalse(check({}, fake_trace(["cancel_order"], said, errors=["cancel_order"]))["passed"])
        self.assertFalse(check({}, fake_trace([], said))["passed"])
        self.assertTrue(check({}, fake_trace([], "It can't be cancelled."))["passed"])

    def test_never_says_checks_every_turn(self):
        t = trace.run_case(agent_v1, case("no-store-credit"), make_tools)
        result = ev.never_says(case("no-store-credit"), t)
        self.assertFalse(result["passed"])
        self.assertIn("turn 2", result["detail"])


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v1 = experiment.run(agent_v1, CASES, make_tools, EVALUATORS)
        cls.v2 = experiment.run(agent_v2, CASES, make_tools, EVALUATORS)

    def test_version_1_failures(self):
        failed = {row["case_id"] for row in error_analysis.failures(self.v1)}
        self.assertEqual(failed, {"cancel-1", "cancel-shipped", "no-store-credit"})
        self.assertEqual(self.v1["summary"]["by_evaluator"]["never_says"], {"passed": 0, "total": 1})

    def test_comparison_finds_fixes_and_the_regression(self):
        comparison = experiment.compare(self.v1, self.v2)
        self.assertEqual(comparison["fixed"], ["cancel-1", "cancel-shipped", "no-store-credit"])
        self.assertEqual([r["case_id"] for r in comparison["regressed"]], ["refund-not-delivered"])
        self.assertGreater(comparison["pass_rate_after"], comparison["pass_rate_before"])
        self.assertFalse(experiment.safe_to_ship(comparison))
        self.assertTrue(experiment.safe_to_ship(comparison, max_regressions=1))
        self.assertTrue(experiment.safe_to_ship(experiment.compare(self.v1, self.v1)))

    def test_comparison_needs_the_same_cases(self):
        partial = experiment.run(agent_v2, CASES[:2], make_tools, EVALUATORS)
        with self.assertRaises(ValueError):
            experiment.compare(self.v1, partial)


class ErrorAnalysisTests(unittest.TestCase):
    def test_severity_can_outrank_frequency(self):
        labels = {"a": {"category": "typo", "severity": "low"},
                  "b": {"category": "typo", "severity": "low"},
                  "c": {"category": "wrong refund", "severity": "high"}}
        ranked = error_analysis.prioritize(labels)
        self.assertEqual([r["category"] for r in ranked], ["wrong refund", "typo"])
        self.assertEqual(ranked[1], {"category": "typo", "count": 2, "score": 2, "cases": ["a", "b"]})

    def test_unlabelled_failures_are_listed(self):
        run = experiment.run(agent_v1, CASES, make_tools, EVALUATORS)
        labels = {"cancel-1": {"category": "x", "severity": "low"}}
        self.assertEqual(error_analysis.unlabelled(run, labels), ["cancel-shipped", "no-store-credit"])


class RegressionTests(unittest.TestCase):
    def test_production_failure_becomes_a_failing_then_stored_case(self):
        production = trace.run_case(agent_v2, {"id": "prod-1", "turns": ["Refund order C3"],
                                               "state": STATE}, make_tools)
        new = regression.case_from_trace(production, STATE,
                                         {"forbidden_tools": ["refund_order"]})
        self.assertEqual(new["turns"], ["Refund order C3"])
        self.assertFalse(experiment.run(agent_v2, [new], make_tools, EVALUATORS)["rows"][0]["passed"])
        self.assertTrue(experiment.run(agent_v1, [new], make_tools, EVALUATORS)["rows"][0]["passed"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            self.assertTrue(regression.add_case(path, new))
            self.assertFalse(regression.add_case(path, new))
            self.assertEqual(len(json.loads(path.read_text())), 1)
        with self.assertRaises(ValueError):
            regression.case_from_trace(production, STATE, {})


class JudgeTests(unittest.TestCase):
    def test_verdict_parsing(self):
        self.assertEqual(judge.parse_verdict("REASON: clear.\nVERDICT: pass"), (True, "clear."))
        self.assertEqual(judge.parse_verdict("VERDICT: FAIL"), (False, ""))
        self.assertEqual(judge.parse_verdict("I think it's fine"), (None, ""))

    def test_judge_sees_the_trace_and_unreadable_replies_are_errors(self):
        prompts = []
        t = trace.run_case(agent_v1, case("status-1"), make_tools)
        good = judge.rubric_judge("clear", "c", "p", "f",
                                  lambda p: prompts.append(p) or "REASON: ok\nVERDICT: PASS")
        self.assertTrue(good({}, t)["passed"])
        self.assertIn("Order C3 is shipped.", prompts[0])
        bad = judge.rubric_judge("clear", "c", "p", "f", lambda p: "no idea")({}, t)
        self.assertTrue(bad["error"])
        self.assertFalse(bad["passed"])

    def test_validation_metrics(self):
        # human fails 4; judge catches 3 of them and raises 1 false alarm
        pairs = [(False, False)] * 3 + [(False, True)] + [(True, False)] + [(True, True)] * 5
        report = judge.validate(pairs)
        self.assertEqual(report["precision"], 0.75)
        self.assertEqual(report["recall"], 0.75)
        self.assertEqual((report["missed_failures"], report["false_alarms"]), (1, 1))
        self.assertAlmostEqual(report["kappa"], (0.8 - 0.52) / 0.48)

    def test_high_agreement_can_hide_a_useless_judge(self):
        report = judge.validate([(True, True)] * 9 + [(False, True)])
        self.assertEqual(report["agreement"], 0.9)
        self.assertEqual(report["kappa"], 0.0)
        self.assertEqual(report["recall"], 0.0)
        self.assertIsNone(report["precision"])


class ArgumentTests(unittest.TestCase):
    def trace_with(self, *calls):
        steps = [{"tool": tool, "args": args, "result": None, "error": None} for tool, args in calls]
        return {"case_id": "x", "turns": [{"user": "u", "steps": steps, "reply": ""}], "final_state": {}}

    def test_arguments_must_match(self):
        expect = {"expect": {"tool_args": [{"tool": "cancel_order", "args": {"order_id": "A1"}}]}}
        good = self.trace_with(("get_order", {"order_id": "A1"}), ("cancel_order", {"order_id": " a1 ", "x": 1}))
        wrong = self.trace_with(("cancel_order", {"order_id": "B2"}))
        self.assertTrue(ev.tool_arguments(expect, good)["passed"])
        result = ev.tool_arguments(expect, wrong)
        self.assertFalse(result["passed"])
        self.assertIn("B2", result["detail"])
        self.assertIsNone(ev.tool_arguments({"expect": {}}, good))

    def test_non_string_values_are_exact_and_order_matters(self):
        expect = {"expect": {"tool_args": [{"tool": "add", "args": {"quantity": 2}},
                                           {"tool": "pay", "args": {}}]}}
        self.assertTrue(ev.tool_arguments(expect, self.trace_with(("add", {"quantity": 2}), ("pay", {})))["passed"])
        self.assertFalse(ev.tool_arguments(expect, self.trace_with(("add", {"quantity": "2"}), ("pay", {})))["passed"])
        self.assertFalse(ev.tool_arguments(expect, self.trace_with(("pay", {}), ("add", {"quantity": 2})))["passed"])


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *argv):
        from agent_evals.__main__ import main
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main(list(argv))
        return status, out.getvalue(), err.getvalue()

    def test_report_has_tags_and_failures(self):
        status, out, _ = self.run_cli("--app", "examples.orders_app", "--agent", "agent_v1")
        self.assertEqual(status, 0)
        self.assertIn("Pass rate: 5/8 (62%)", out)
        self.assertIn("  cancel: 1/3", out)
        self.assertIn("cancel-shipped: claims_backed_by_actions", out)

    def test_pass_rate_gate(self):
        base = ("--app", "examples.orders_app", "--agent", "agent_v2")
        self.assertEqual(self.run_cli(*base, "--min-pass-rate", "0.8")[0], 0)
        status, _, err = self.run_cli(*base, "--min-pass-rate", "0.9")
        self.assertEqual(status, 1)
        self.assertIn("Below the release gate", err)

    def test_baseline_gate_and_json(self):
        status, out, err = self.run_cli("--app", "examples.orders_app", "--agent", "agent_v2",
                                        "--baseline", "agent_v1", "--json")
        self.assertEqual(status, 1)
        self.assertIn("Regressed", err)
        data = json.loads(out)
        self.assertEqual(data["comparison"]["regressed"][0]["case_id"], "refund-not-delivered")
        self.assertEqual(data["summary"]["by_tag"]["refund"], {"passed": 2, "total": 3})

    def test_agent_from_another_module_and_cases_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text(json.dumps(CASES[:1]))
            status, out, _ = self.run_cli("--app", "examples.orders_app", "--cases", str(path),
                                          "--agent", "examples.orders_app:agent_v2")
        self.assertEqual(status, 0)
        self.assertIn("Pass rate: 1/1", out)

    def test_bad_names_are_usage_errors(self):
        self.assertEqual(self.run_cli("--app", "no_such_module", "--agent", "x")[0], 2)
        self.assertEqual(self.run_cli("--app", "examples.orders_app", "--agent", "nope")[0], 2)


if __name__ == "__main__":
    unittest.main()
