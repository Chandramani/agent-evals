# agent-evals

Evaluate what an AI agent does, not just what it says, and use the results to improve it without breaking what worked.

An agent can give a confident, well-written reply after calling the wrong tool, skipping a check, or failing to change anything at all. Grading the final text misses all of that. This repository covers the whole evaluation process in small files with no dependencies:

| Step | What it does | File |
|---|---|---|
| Trace | Records every tool call, error, reply and the final state | `agent_evals/trace.py` |
| Evaluate with code | Fixed rules for actions, trajectory, outcome and conversation | `agent_evals/evaluators.py` |
| Evaluate with a judge | A rubric-based model judge, and a check of the judge against people | `agent_evals/judge.py` |
| Analyze errors | Label failures and rank them by frequency and harm | `agent_evals/error_analysis.py` |
| Compare versions | Fixed, regressed and still-failing cases, plus cost | `agent_evals/experiment.py` |
| Gate a release | A command that fails on a low pass rate or a regression | `agent_evals/__main__.py` |
| Keep what you learn | Turn a production failure into a permanent test case | `agent_evals/regression.py` |

## Run it

Python 3.10 or later.

```
python -m examples.run_evals
```

The example evaluates two versions of an order-support agent with three tools: `get_order`, `cancel_order` and `refund_order`.

```
1. Run version 1 over the test set
   5/8 cases pass
   claims_backed_by_actions: 7/8
   never_says: 0/1
   no_crash: 8/8
   no_forbidden_tools: 2/2
   outcome: 6/6
   reply_mentions: 4/5
   step_budget: 3/3
   tool_arguments: 2/2
   tools_in_order: 5/7

2. Read a failing trace
   Case cancel-shipped
     Turn 1 user: Cancel order C3
       cancel_order({"order_id": "C3"}) -> ERROR ValueError: order is shipped and can't be cancelled
     Turn 1 agent: Order C3 has been cancelled.
   FAIL tools_in_order: expected ['get_order'], called ['cancel_order']
   FAIL reply_mentions: missing ["can't be cancelled"]
   FAIL claims_backed_by_actions: turn 1 says 'has been cancelled' but cancel_order did not succeed

3. Label the failures and rank them
   unlabelled failures: none
   score  9  claimed an action that failed (1 case)
   score  3  acted without checking (1 case)
   score  1  forgot an instruction (1 case)

4. Compare version 2 with version 1
   Pass rate: 62% -> 88%
   Average tool calls: 1.2 -> 1.6
   Fixed: cancel-1, cancel-shipped, no-store-credit
   Regressed: refund-not-delivered (no_forbidden_tools, outcome)
   Still failing: none
   Safe to ship: False

5. Turn a production failure into a regression test
   regression-prod-8841: passed=False failed=['no_forbidden_tools', 'outcome']

6. Check a model judge against a person before trusting it
   agreement 88%, kappa 0.00, missed failures 1, false alarms 0
```

The agents are rule-based and the judge is a stand-in, so the run is offline and repeatable. The numbers show the method, not the quality of any model.

Three things in that output are the point of the repository:

- **Step 2:** version 1 told the user the order was cancelled after the cancel call failed. Only the trace shows it.
- **Step 4:** version 2 raises the pass rate from 62% to 88% and still isn't safe to ship, because it now refunds orders that haven't been delivered.
- **Step 6:** the judge agrees with the person on 88% of cases and has a kappa of 0. It passed everything, including the one real failure.

## Evaluate your own agent

An agent is a function that takes the conversation so far and a dict of tools, and returns a reply:

```python
def my_agent(history: list[dict], tools: dict) -> str:
    order = tools["get_order"](order_id="A1")
    return f"Order A1 is {order['status']}."
```

A case gives the user's turns, the starting state and what to expect:

```python
case = {"id": "cancel-1",
        "turns": ["Please cancel order A1"],
        "state": {"orders": {"A1": {"status": "processing"}}},
        "expect": {"tools": ["get_order", "cancel_order"],
                   "tool_args": [{"tool": "cancel_order", "args": {"order_id": "A1"}}],
                   "state": {"orders.A1.status": "cancelled"},
                   "reply_mentions": ["cancelled"],
                   "max_steps": 2}}
```

`make_tools(state)` returns the tools bound to that state. Then:

```python
from agent_evals import evaluators as ev, experiment

run = experiment.run(my_agent, [case], make_tools,
                     [ev.tools_in_order, ev.outcome, ev.reply_mentions, ev.step_budget])
print(run["summary"])
```

## Gate a release from the command line

```
python -m agent_evals --app examples.orders_app --agent agent_v2 --min-pass-rate 0.9
python -m agent_evals --app examples.orders_app --agent agent_v2 --baseline agent_v1
```

The app is a module that defines `make_tools` and `CASES`, and optionally `EVALUATORS`. `--agent` names a function in it, or `module:function` for one defined elsewhere. `--cases` reads the test set from a JSON file instead, and `--json` prints the result for other tools to read.

The report gives the pass rate, a breakdown by evaluator and by case tag, and every failure with its reason. The command exits with status 1 when the pass rate is below `--min-pass-rate`, or when the agent fails a case the `--baseline` agent passes, so it can block a release pipeline. Both commands above exit with status 1: version 2 scores 88%, and it regresses on one case.

## Design choices

**Four things are checked separately.** Actions (which tools, with which arguments), trajectory (how many steps, any crash), outcome (what changed in the system) and conversation (what the user was told, on every turn). An agent often gets one right and another wrong, and one combined score hides which.

**Outcome is read from the system, not the reply.** Each case runs against its own copy of the state, and the outcome check reads that state afterwards. An agent can't pass by saying it did the work.

**Claims are checked against actions.** `claims_backed_by_actions` fails a turn where the agent says something happened and the tool that would make it true didn't succeed.

**A check only counts where it applies.** An evaluator returns nothing for a case with no expectation for it, so pass rates aren't inflated by cases that couldn't fail.

**Code first, judge second.** A rule is free, instant and repeatable. The model judge is for what a rule can't decide. It gets one criterion with both sides spelled out, gives its reason before its verdict, and an unreadable answer is an error, not a pass.

**A judge is measured as a failure detector.** `validate` reports precision and recall on the failures, plus Cohen's kappa. Plain agreement flatters a judge when most cases pass.

**Shipping needs no regressions, not just a higher score.** `safe_to_ship` fails a change that breaks a case that used to pass, whatever happened to the average.

**Severity weighs more than frequency.** Error analysis multiplies count by harm, so one failure that moves money outranks several cosmetic ones.

## Limits

- The example test set has eight hand-written cases. A real one needs cases from real traffic, including the failures you've seen.
- Tools run in-process on a dict. An agent that changes a real system needs that system reset between cases.
- Results from a model-backed agent vary between runs. Run each case several times and compare rates, not single runs.
- The judge here has not been run with a real model.

## Tests

```
python -m unittest discover -s tests
```
