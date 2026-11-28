"""Turn a failure seen in production into a permanent test case.

A production trace has the user's messages and what the agent did, but not what
it should have done. A person supplies the starting state and the expectation.
After that, the case runs on every future change.
"""
from __future__ import annotations

import json
from pathlib import Path


def case_from_trace(trace: dict, state: dict, expect: dict, case_id: str | None = None,
                    note: str = "") -> dict:
    """Build a test case that replays the user's side of a traced conversation."""
    if not expect:
        raise ValueError("Say what should have happened, or the case can't fail.")
    return {"id": case_id or f"regression-{trace['case_id']}",
            "tags": ["regression"], "note": note,
            "turns": [turn["user"] for turn in trace["turns"]],
            "state": state, "expect": expect}


def add_case(path: str | Path, case: dict) -> bool:
    """Add a case to a test set file. Returns False if a case with that id is already there."""
    path = Path(path)
    cases = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if any(existing["id"] == case["id"] for existing in cases):
        return False
    cases.append(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    return True
