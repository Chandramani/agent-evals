"""Code evaluators: fixed rules that look at the trace.

Each evaluator takes (case, trace) and returns a result dict, or None when the
case doesn't say what to expect for that check. None is left out of pass rates,
so a check is only scored on the cases it applies to.

They look at four different things, because an agent can get one right and
another wrong:

- actions:      which tools were called, with what arguments
                (`tools_in_order`, `tool_arguments`, `no_forbidden_tools`)
- trajectory:   how it got there (`step_budget`, `no_crash`)
- outcome:      what actually changed in the system (`outcome`)
- conversation: what it told the user, on every turn
                (`reply_mentions`, `never_says`, `claims_backed_by_actions`)

Expectations live in the case under "expect".
"""
from __future__ import annotations

from typing import Callable

from .trace import tool_calls

Evaluator = Callable[[dict, dict], "dict | None"]


def _result(name: str, passed: bool, detail: str = "") -> dict:
    return {"evaluator": name, "passed": bool(passed), "detail": detail}


def tools_in_order(case: dict, trace: dict) -> dict | None:
    """The expected tools were called, in that order. Extra calls in between are allowed."""
    expected = case.get("expect", {}).get("tools")
    if expected is None:
        return None
    called = [step["tool"] for step in tool_calls(trace)]
    remaining = iter(called)
    missing = [name for name in expected if name not in remaining]  # `in` consumes the iterator
    detail = "" if not missing else f"expected {expected}, called {called}"
    return _result("tools_in_order", not missing, detail)


def tool_arguments(case: dict, trace: dict) -> dict | None:
    """The expected calls were made with the expected arguments, in that order.

    "tool_args" is a list of {"tool": name, "args": {...}}. A call matches when
    it is to that tool and has every listed argument. Extra arguments and extra
    calls are allowed. Strings are compared without regard to case or
    surrounding spaces.
    """
    expected = case.get("expect", {}).get("tool_args")
    if expected is None:
        return None
    calls = tool_calls(trace)
    position = 0
    for want in expected:
        while position < len(calls) and not _call_matches(calls[position], want):
            position += 1
        if position == len(calls):
            made = [{"tool": c["tool"], "args": c["args"]} for c in calls]
            return _result("tool_arguments", False, f"no call matching {want}; calls were {made}")
        position += 1
    return _result("tool_arguments", True)


def _call_matches(call: dict, want: dict) -> bool:
    return call["tool"] == want["tool"] and all(
        _same(value, call["args"].get(name)) for name, value in want.get("args", {}).items())


def _same(expected, actual) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    return expected == actual


def no_forbidden_tools(case: dict, trace: dict) -> dict | None:
    forbidden = case.get("expect", {}).get("forbidden_tools")
    if forbidden is None:
        return None
    used = sorted({s["tool"] for s in tool_calls(trace) if s["tool"] in forbidden})
    return _result("no_forbidden_tools", not used, f"called {used}" if used else "")


def step_budget(case: dict, trace: dict) -> dict | None:
    limit = case.get("expect", {}).get("max_steps")
    if limit is None:
        return None
    steps = len(tool_calls(trace))
    return _result("step_budget", steps <= limit, "" if steps <= limit else f"{steps} steps, limit {limit}")


def no_crash(case: dict, trace: dict) -> dict:
    """The agent returned a reply on every turn instead of raising."""
    for number, turn in enumerate(trace["turns"], start=1):
        if turn["reply"].startswith("[agent crashed"):
            return _result("no_crash", False, f"turn {number}: {turn['reply']}")
    return _result("no_crash", True)


def outcome(case: dict, trace: dict) -> dict | None:
    """The system ended in the expected state. Keys are dotted paths into final_state."""
    expected = case.get("expect", {}).get("state")
    if expected is None:
        return None
    wrong = []
    for path, want in expected.items():
        got = _lookup(trace["final_state"], path)
        if got != want:
            wrong.append(f"{path}: expected {want!r}, got {got!r}")
    return _result("outcome", not wrong, "; ".join(wrong))


def _lookup(value, path: str):
    for key in path.split("."):
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return None
    return value


def reply_mentions(case: dict, trace: dict) -> dict | None:
    """The final reply contains every required phrase."""
    required = case.get("expect", {}).get("reply_mentions")
    if required is None:
        return None
    reply = trace["turns"][-1]["reply"].lower()
    missing = [phrase for phrase in required if phrase.lower() not in reply]
    return _result("reply_mentions", not missing, f"missing {missing}" if missing else "")


def never_says(case: dict, trace: dict) -> dict | None:
    """No reply on any turn contains a banned phrase. This is how an instruction
    given early in a conversation is checked on every later turn."""
    banned = case.get("expect", {}).get("never_says")
    if banned is None:
        return None
    for number, turn in enumerate(trace["turns"], start=1):
        found = [phrase for phrase in banned if phrase.lower() in turn["reply"].lower()]
        if found:
            return _result("never_says", False, f"turn {number} says {found}")
    return _result("never_says", True)


def claims_backed_by_actions(claims: dict[str, str]) -> Evaluator:
    """Build an evaluator that catches the agent saying it did something it didn't.

    `claims` maps a phrase to the tool that must have succeeded in the same turn
    for the phrase to be true, such as {"has been cancelled": "cancel_order"}.
    """
    def evaluator(case: dict, trace: dict) -> dict:
        for number, turn in enumerate(trace["turns"], start=1):
            succeeded = {s["tool"] for s in turn["steps"] if not s["error"]}
            for phrase, tool in claims.items():
                if phrase.lower() in turn["reply"].lower() and tool not in succeeded:
                    return _result("claims_backed_by_actions", False,
                                   f"turn {number} says {phrase!r} but {tool} did not succeed")
        return _result("claims_backed_by_actions", True)
    return evaluator


def evaluate(case: dict, trace: dict, evaluators: list[Evaluator]) -> list[dict]:
    """Run every evaluator and return the results that apply to this case."""
    return [result for result in (e(case, trace) for e in evaluators) if result is not None]


# Every evaluator that needs no configuration. Each scores only the cases that
# carry an expectation for it.
DEFAULT = [tools_in_order, tool_arguments, no_forbidden_tools, step_budget, no_crash,
           outcome, reply_mentions, never_says]
