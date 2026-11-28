"""Traces: a record of everything the agent did while handling a case.

A trace is a plain dict, so it can be saved as JSON and read by anything:

    {"case_id": "cancel-1",
     "turns": [{"user": "...",
                "steps": [{"tool": "get_order", "args": {...}, "result": ..., "error": None, "ms": 0.1}],
                "reply": "..."}],
     "final_state": {...}}

`run_case` produces one. It wraps each tool so every call is recorded, including
calls that raise, and runs the agent once per user turn.

An agent is any function `agent(history, tools) -> reply`, where `history` is the
conversation so far as [{"role", "content"}] and `tools` maps names to functions.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Callable

Agent = Callable[[list[dict], dict[str, Callable]], str]
MakeTools = Callable[[dict], dict[str, Callable]]


def run_case(agent: Agent, case: dict, make_tools: MakeTools) -> dict:
    """Run one case from a fresh copy of its starting state and return the trace."""
    state = copy.deepcopy(case.get("state", {}))
    steps: list[dict] = []
    tools = {name: _recorded(name, function, steps)
             for name, function in make_tools(state).items()}
    history: list[dict] = []
    turns = []
    for user_message in case["turns"]:
        del steps[:]
        history.append({"role": "user", "content": user_message})
        try:
            reply = str(agent(list(history), tools))
        except Exception as error:  # a crashed agent is a failed case, not a failed run
            reply = f"[agent crashed: {type(error).__name__}: {error}]"
        history.append({"role": "assistant", "content": reply})
        turns.append({"user": user_message, "steps": list(steps), "reply": reply})
    return {"case_id": case["id"], "turns": turns, "final_state": state}


def _recorded(name: str, function: Callable, steps: list[dict]) -> Callable:
    def call(**args):
        started = time.perf_counter()
        step = {"tool": name, "args": args, "result": None, "error": None}
        try:
            step["result"] = function(**args)
            return step["result"]
        except Exception as error:
            step["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            step["ms"] = round((time.perf_counter() - started) * 1000, 3)
            steps.append(step)
    return call


def tool_calls(trace: dict) -> list[dict]:
    """Every tool call in the trace, in order, across all turns."""
    return [step for turn in trace["turns"] for step in turn["steps"]]


def format_trace(trace: dict) -> str:
    """A trace as text, for reading during error analysis."""
    lines = [f"Case {trace['case_id']}"]
    for number, turn in enumerate(trace["turns"], start=1):
        lines.append(f"  Turn {number} user: {turn['user']}")
        for step in turn["steps"]:
            outcome = f"ERROR {step['error']}" if step["error"] else json.dumps(step["result"])
            lines.append(f"    {step['tool']}({json.dumps(step['args'])}) -> {outcome}")
        lines.append(f"  Turn {number} agent: {turn['reply']}")
    return "\n".join(lines)


def save(path: str | Path, traces: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace) + "\n")


def load(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
