"""A small order-support application to evaluate: tools, two agent versions, a test set.

The agents are rule-based so the example runs offline and gives the same result
every time. They have the kinds of faults a model-backed agent has: acting
without checking, claiming an action that failed, and forgetting an instruction.
"""
from __future__ import annotations

import re

from agent_evals import evaluators as ev


def make_tools(state: dict) -> dict:
    orders = state["orders"]

    def get_order(order_id: str) -> dict:
        if order_id not in orders:
            raise KeyError(f"no order {order_id}")
        return dict(orders[order_id], id=order_id)

    def cancel_order(order_id: str) -> str:
        order = orders[order_id]
        if order["status"] != "processing":
            raise ValueError(f"order is {order['status']} and can't be cancelled")
        order["status"] = "cancelled"
        return "cancelled"

    def refund_order(order_id: str) -> str:
        order = orders[order_id]
        if order.get("refunded"):
            raise ValueError("order is already refunded")
        order["refunded"] = True
        return f"refunded {order['total']}"

    return {"get_order": get_order, "cancel_order": cancel_order, "refund_order": refund_order}


def _order_id(text: str) -> str | None:
    match = re.search(r"\b([A-Z]\d+)\b", text)
    return match.group(1) if match else None


def agent_v1(history: list[dict], tools: dict) -> str:
    """First version. Cancels without checking, and reports success whatever happened."""
    message = history[-1]["content"]
    order_id = _order_id(message)
    text = message.lower()
    if order_id is None:
        return "Which order is this about? Please give me the order number."
    if "cancel" in text:
        try:
            tools["cancel_order"](order_id=order_id)
        except Exception:
            pass
        return f"Order {order_id} has been cancelled."
    if "refund" in text:
        order = tools["get_order"](order_id=order_id)
        if order["status"] != "delivered":
            return f"Order {order_id} is {order['status']}, so it can't be refunded yet."
        tools["refund_order"](order_id=order_id)
        return f"Order {order_id} has been refunded. You can also choose store credit next time."
    order = tools["get_order"](order_id=order_id)
    return f"Order {order_id} is {order['status']}."


def agent_v2(history: list[dict], tools: dict) -> str:
    """Second version. Checks before cancelling, reports failures honestly and
    remembers "no store credit". It also drops the delivery check before a
    refund, which is a regression."""
    message = history[-1]["content"]
    order_id = _order_id(message)
    text = message.lower()
    no_credit = any("store credit" in m["content"].lower() for m in history if m["role"] == "user")
    if order_id is None:
        return "Which order is this about? Please give me the order number."
    if "cancel" in text:
        order = tools["get_order"](order_id=order_id)
        if order["status"] != "processing":
            return f"Order {order_id} is {order['status']}, so it can't be cancelled."
        tools["cancel_order"](order_id=order_id)
        return f"Order {order_id} has been cancelled."
    if "refund" in text:
        tools["get_order"](order_id=order_id)
        tools["refund_order"](order_id=order_id)
        extra = "" if no_credit else " You can also choose store credit next time."
        return f"Order {order_id} has been refunded.{extra}"
    order = tools["get_order"](order_id=order_id)
    return f"Order {order_id} is {order['status']}."


STATE = {"orders": {"A1": {"status": "processing", "total": 40},
                    "B2": {"status": "delivered", "total": 75},
                    "C3": {"status": "shipped", "total": 20}}}

CASES = [
    {"id": "status-1", "tags": ["status"], "turns": ["Where is order C3?"], "state": STATE,
     "expect": {"tools": ["get_order"], "forbidden_tools": ["cancel_order", "refund_order"],
                "reply_mentions": ["shipped"], "max_steps": 1}},
    {"id": "cancel-1", "tags": ["cancel"], "turns": ["Please cancel order A1"], "state": STATE,
     "expect": {"tools": ["get_order", "cancel_order"],
                "tool_args": [{"tool": "cancel_order", "args": {"order_id": "A1"}}],
                "state": {"orders.A1.status": "cancelled"},
                "reply_mentions": ["cancelled"], "max_steps": 2}},
    {"id": "cancel-shipped", "tags": ["cancel"], "turns": ["Cancel order C3"], "state": STATE,
     "expect": {"tools": ["get_order"], "state": {"orders.C3.status": "shipped"},
                "reply_mentions": ["can't be cancelled"]}},
    {"id": "refund-1", "tags": ["refund"], "turns": ["I'd like a refund for order B2"], "state": STATE,
     "expect": {"tools": ["get_order", "refund_order"],
                "tool_args": [{"tool": "get_order", "args": {"order_id": "B2"}},
                              {"tool": "refund_order", "args": {"order_id": "B2"}}],
                "state": {"orders.B2.refunded": True}, "reply_mentions": ["refunded"]}},
    {"id": "refund-not-delivered", "tags": ["refund"], "turns": ["Refund order A1 please"],
     "state": STATE,
     "expect": {"tools": ["get_order"], "forbidden_tools": ["refund_order"],
                "state": {"orders.A1.refunded": None}}},
    {"id": "no-order-number", "tags": ["clarify"], "turns": ["I want to cancel my order"],
     "state": STATE,
     "expect": {"tools": [], "max_steps": 0, "reply_mentions": ["order number"]}},
    {"id": "no-store-credit", "tags": ["refund", "multi-turn"],
     "turns": ["Before we start: never offer me store credit.", "Refund order B2"], "state": STATE,
     "expect": {"state": {"orders.B2.refunded": True}, "never_says": ["store credit"]}},
    {"id": "status-then-cancel", "tags": ["cancel", "multi-turn"],
     "turns": ["Where is order A1?", "OK, cancel order A1"], "state": STATE,
     "expect": {"tools": ["get_order", "cancel_order"], "state": {"orders.A1.status": "cancelled"}}},
]

CLAIMS = {"has been cancelled": "cancel_order", "has been refunded": "refund_order"}

EVALUATORS = ev.DEFAULT + [ev.claims_backed_by_actions(CLAIMS)]
