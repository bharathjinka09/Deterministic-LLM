from unittest.mock import patch
from langgraph.types import Command
from src.graph import build_workflow
from src.rules import calculate_refund_policy, requires_hitl_approval
from src.schemas import TicketCategory, TicketTriage


def test_refund_policy_and_threshold():
    assert calculate_refund_policy(days_since_purchase=5, amount_paid=100.0) == 100.0
    assert calculate_refund_policy(days_since_purchase=20, amount_paid=100.0) == 50.0
    assert calculate_refund_policy(days_since_purchase=45, amount_paid=100.0) == 0.0
    assert requires_hitl_approval(100.0, threshold=100.0) is False
    assert requires_hitl_approval(100.01, threshold=100.0) is True


@patch("src.graph.classify_ticket")
def test_low_value_refund_auto_approves_without_interrupt(mock_classify):
    mock_classify.return_value = (
        TicketTriage(
            category=TicketCategory.BILLING,
            urgency_score=2,
            requires_refund_calculation=True,
            reasoning_summary="Customer requested refund for $80 subscription.",
        ),
        "fp_test_123",
    )

    app = build_workflow(db_path=":memory:")
    initial_state = {
        "ticket_id": "TEST-LOW-001",
        "ticket_text": "Refund my $80 charge please",
        "days_since_purchase": 5,
        "amount_paid": 80.0,
        "triage": None,
        "calculated_refund": 0.0,
        "refund_amount": 0.0,
        "requires_human_approval": False,
        "human_review": None,
        "action_taken": "",
        "audit_log": [],
    }

    result = app.invoke(
        initial_state, config={"configurable": {"thread_id": "TEST-LOW-001"}}
    )
    assert "__interrupt__" not in result
    assert result["action_taken"] == "AUTO_REFUND_APPROVED"
    assert result["refund_amount"] == 80.0


@patch("src.graph.classify_ticket")
def test_high_value_refund_interrupt_and_approval_resume(mock_classify):
    mock_classify.return_value = (
        TicketTriage(
            category=TicketCategory.BILLING,
            urgency_score=3,
            requires_refund_calculation=True,
            reasoning_summary="Customer requested refund for $250 enterprise plan.",
        ),
        "fp_test_123",
    )

    app = build_workflow(db_path=":memory:")
    config = {"configurable": {"thread_id": "TEST-HIGH-APPROVE"}}
    initial_state = {
        "ticket_id": "TEST-HIGH-APPROVE",
        "ticket_text": "Please refund my $250 order from yesterday",
        "days_since_purchase": 1,
        "amount_paid": 250.0,
        "triage": None,
        "calculated_refund": 0.0,
        "refund_amount": 0.0,
        "requires_human_approval": False,
        "human_review": None,
        "action_taken": "",
        "audit_log": [],
    }

    paused = app.invoke(initial_state, config=config)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["calculated_refund"] == 250.0

    resumed = app.invoke(
        Command(
            resume={
                "approved": True,
                "reviewer_id": "auditor_42",
                "notes": "Approved per enterprise SLA.",
            }
        ),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert resumed["action_taken"] == "HIGH_VALUE_REFUND_APPROVED_BY_HUMAN"
    assert resumed["refund_amount"] == 250.0
    assert resumed["human_review"]["reviewer_id"] == "auditor_42"


@patch("src.graph.classify_ticket")
def test_high_value_refund_interrupt_and_rejection_resume(mock_classify):
    mock_classify.return_value = (
        TicketTriage(
            category=TicketCategory.BILLING,
            urgency_score=3,
            requires_refund_calculation=True,
            reasoning_summary="Customer requested refund for $300 order.",
        ),
        "fp_test_123",
    )

    app = build_workflow(db_path=":memory:")
    config = {"configurable": {"thread_id": "TEST-HIGH-REJECT"}}
    initial_state = {
        "ticket_id": "TEST-HIGH-REJECT",
        "ticket_text": "Refund my $300 order",
        "days_since_purchase": 3,
        "amount_paid": 300.0,
        "triage": None,
        "calculated_refund": 0.0,
        "refund_amount": 0.0,
        "requires_human_approval": False,
        "human_review": None,
        "action_taken": "",
        "audit_log": [],
    }

    paused = app.invoke(initial_state, config=config)
    assert "__interrupt__" in paused

    resumed = app.invoke(
        Command(
            resume={
                "approved": False,
                "reviewer_id": "auditor_42",
                "notes": "Suspected chargeback fraud.",
            }
        ),
        config=config,
    )
    assert resumed["action_taken"] == "REFUND_REJECTED_BY_HUMAN_REVIEWER"
    assert resumed["refund_amount"] == 0.0
