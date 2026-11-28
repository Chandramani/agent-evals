"""A model judge for checks that need interpretation, and a way to validate it.

Use a code evaluator whenever a rule can decide. Use a judge for questions like
"is this reply clear about what happens next?", and trust it only after
comparing its labels with a person's on the same examples.

A model is any function that takes a prompt and returns text.
"""
from __future__ import annotations

import re
from typing import Callable

from .evaluators import Evaluator
from .trace import format_trace

Model = Callable[[str], str]

PROMPT = """You are grading one conversation between a user and an AI agent.

Criterion: {criterion}

Passes when: {passes_when}
Fails when: {fails_when}

Judge only this criterion. Ignore everything else about the conversation.

Conversation and the agent's tool calls:
{trace}

Answer in exactly this form:
REASON: <one sentence>
VERDICT: PASS or FAIL"""


def rubric_judge(name: str, criterion: str, passes_when: str, fails_when: str,
                 model: Model) -> Evaluator:
    """Build an evaluator that asks a model to grade the trace against one criterion.

    One criterion per judge, with both sides spelled out and the reason asked for
    before the verdict. A reply that can't be parsed is reported as an error, not
    counted as a pass or a fail.
    """
    def evaluator(case: dict, trace: dict) -> dict:
        prompt = PROMPT.format(criterion=criterion, passes_when=passes_when,
                               fails_when=fails_when, trace=format_trace(trace))
        verdict, reason = parse_verdict(model(prompt))
        if verdict is None:
            return {"evaluator": name, "passed": False, "detail": "judge reply could not be read",
                    "error": True}
        return {"evaluator": name, "passed": verdict, "detail": reason}
    return evaluator


def parse_verdict(reply: str) -> tuple[bool | None, str]:
    verdict = re.search(r"VERDICT:\s*(PASS|FAIL)\b", reply, re.I)
    reason = re.search(r"REASON:\s*(.+)", reply, re.I)
    if not verdict:
        return None, ""
    return verdict.group(1).upper() == "PASS", reason.group(1).strip() if reason else ""


def validate(pairs: list[tuple[bool, bool]]) -> dict:
    """Compare a judge with a person. Each pair is (human_passed, judge_passed).

    The judge's job is to catch failures, so "positive" here means FAIL:
    - precision: of the cases the judge failed, the share a person also failed.
    - recall:    of the cases a person failed, the share the judge caught.
    - kappa:     Cohen's kappa, agreement corrected for chance.
    """
    if not pairs:
        raise ValueError("No labelled pairs to compare.")
    n = len(pairs)
    both_fail = sum(1 for human, judge in pairs if not human and not judge)
    both_pass = sum(1 for human, judge in pairs if human and judge)
    judge_fail = sum(1 for _, judge in pairs if not judge)
    human_fail = sum(1 for human, _ in pairs if not human)
    observed = (both_fail + both_pass) / n
    chance = (human_fail / n) * (judge_fail / n) + (1 - human_fail / n) * (1 - judge_fail / n)
    return {"cases": n, "agreement": observed,
            "precision": both_fail / judge_fail if judge_fail else None,
            "recall": both_fail / human_fail if human_fail else None,
            "kappa": 1.0 if chance == 1 else (observed - chance) / (1 - chance),
            "missed_failures": human_fail - both_fail,
            "false_alarms": judge_fail - both_fail}
