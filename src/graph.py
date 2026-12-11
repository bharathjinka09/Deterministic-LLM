import sqlite3
from typing import Literal
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from src.llm_client import classify_ticket
from src.rules import calculate_refund_policy, requires_hitl_approval
from src.schemas import HumanReviewDecision, TicketTriage, WorkflowState


def triage_node(state: WorkflowState) -> dict:
    """Node 1: Semantic classification via bounded Instructor call."""
    triage_obj, fingerprint = classify_ticket(state["ticket_text"])
    fingerprint_str = fingerprint or "unknown"
    log_entry = (
        f"TRIAGE_COMPLETE | fingerprint={fingerprint_str} | "
        f"category={triage_obj.category.value} | urgency={triage_obj.urgency_score}"
    )
    return {
        "triage": triage_obj.model_dump(mode="json"),
        "audit_log": state.get("audit_log", []) + [log_entry],
    }


def route_after_triage(
    state: WorkflowState,
) -> Literal["evaluate_refund_node", "escalate_node", "queue_node"]:
    """Deterministic conditional edge: Pure Python routing rules."""
    triage = TicketTriage.model_validate(state["triage"])
    if triage.requires_refund_calculation:
        return "evaluate_refund_node"
    if triage.urgency_score >= 4:
        return "escalate_node"
    return "queue_node"


def evaluate_refund_node(state: WorkflowState) -> dict:
    """Node 2A: Calculates eligible refund and determines if HITL gate is triggered."""
    eligible_refund = calculate_refund_policy(
        days_since_purchase=state["days_since_purchase"],
        amount_paid=state["amount_paid"],
    )
    needs_approval = requires_hitl_approval(eligible_refund)
    log_entry = (
        f"REFUND_CALCULATED | eligible={eligible_refund:.2f} | "
        f"requires_hitl={needs_approval}"
    )
    return {
        "calculated_refund": eligible_refund,
        "requires_human_approval": needs_approval,
        "audit_log": state.get("audit_log", []) + [log_entry],
    }


def route_after_refund_eval(
    state: WorkflowState,
) -> Literal["hitl_approval_node", "execute_refund_node"]:
    """Deterministic gate: Routes high-value refunds to HITL interrupt."""
    if state["requires_human_approval"]:
        return "hitl_approval_node"
    return "execute_refund_node"


def hitl_approval_node(state: WorkflowState) -> dict:
    """
    Node 2B: Native LangGraph interrupt gate.
    Suspends graph execution and persists state to SQLite until resumed with a decision.
    """
    payload = {
        "event": "HIGH_VALUE_REFUND_APPROVAL_REQUIRED",
        "ticket_id": state["ticket_id"],
        "calculated_refund": state["calculated_refund"],
        "days_since_purchase": state["days_since_purchase"],
        "triage_summary": state["triage"]["reasoning_summary"],
        "expected_schema": {
            "approved": "bool",
            "reviewer_id": "str",
            "notes": "str (optional)",
        },
    }
    raw_decision = interrupt(payload)
    decision = HumanReviewDecision.model_validate(raw_decision)

    log_entry = (
        f"HITL_DECISION | approved={decision.approved} | "
        f"reviewer={decision.reviewer_id} | notes={decision.notes}"
    )
    return {
        "human_review": decision.model_dump(mode="json"),
        "audit_log": state.get("audit_log", []) + [log_entry],
    }


def execute_refund_node(state: WorkflowState) -> dict:
    """Node 2C: Finalizes refund payout or records denial after policy/HITL checks."""
    eligible = state["calculated_refund"]
    review = state.get("human_review")

    if eligible <= 0:
        final_amount = 0.0
        action = "REFUND_DENIED_OUTSIDE_WINDOW"
    elif state["requires_human_approval"] and (not review or not review.get("approved")):
        final_amount = 0.0
        action = "REFUND_REJECTED_BY_HUMAN_REVIEWER"
    else:
        final_amount = eligible
        action = (
            "HIGH_VALUE_REFUND_APPROVED_BY_HUMAN"
            if state["requires_human_approval"]
            else "AUTO_REFUND_APPROVED"
        )

    log_entry = f"REFUND_FINALIZED | amount={final_amount:.2f} | action={action}"
    return {
        "refund_amount": final_amount,
        "action_taken": action,
        "audit_log": state.get("audit_log", []) + [log_entry],
    }


def escalate_node(state: WorkflowState) -> dict:
    """Node 2D: Deterministic high-urgency escalation."""
    action = "ESCALATE_TO_ONCALL_ENGINEER"
    log_entry = f"ESCALATED | action={action}"
    return {
        "calculated_refund": 0.0,
        "refund_amount": 0.0,
        "requires_human_approval": False,
        "action_taken": action,
        "audit_log": state.get("audit_log", []) + [log_entry],
    }


def queue_node(state: WorkflowState) -> dict:
    """Node 2E: Deterministic standard queue routing."""
    category = state["triage"]["category"].upper()
    action = f"ROUTE_TO_{category}_QUEUE"
    log_entry = f"QUEUED | action={action}"
    return {
        "calculated_refund": 0.0,
        "refund_amount": 0.0,
        "requires_human_approval": False,
        "action_taken": action,
        "audit_log": state.get("audit_log", []) + [log_entry],
    }


def build_workflow(db_path: str = "checkpoints.sqlite"):
    """Compiles the deterministic LangGraph state machine with SQLite checkpointing."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    builder = StateGraph(WorkflowState)
    builder.add_node("triage_node", triage_node)
    builder.add_node("evaluate_refund_node", evaluate_refund_node)
    builder.add_node("hitl_approval_node", hitl_approval_node)
    builder.add_node("execute_refund_node", execute_refund_node)
    builder.add_node("escalate_node", escalate_node)
    builder.add_node("queue_node", queue_node)

    builder.add_edge(START, "triage_node")
    builder.add_conditional_edges(
        "triage_node",
        route_after_triage,
        {
            "evaluate_refund_node": "evaluate_refund_node",
            "escalate_node": "escalate_node",
            "queue_node": "queue_node",
        },
    )
    builder.add_conditional_edges(
        "evaluate_refund_node",
        route_after_refund_eval,
        {
            "hitl_approval_node": "hitl_approval_node",
            "execute_refund_node": "execute_refund_node",
        },
    )
    builder.add_edge("hitl_approval_node", "execute_refund_node")
    builder.add_edge("execute_refund_node", END)
    builder.add_edge("escalate_node", END)
    builder.add_edge("queue_node", END)

    return builder.compile(checkpointer=checkpointer)
