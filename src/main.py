import json
from dotenv import load_dotenv
from langgraph.types import Command
from src.graph import build_workflow


def run_demo():
    load_dotenv()
    app = build_workflow(db_path="checkpoints.sqlite")

    # $149.00 exceeds the $100.00 default threshold -> triggers HITL interrupt
    initial_state = {
        "ticket_id": "TCK-2001",
        "ticket_text": "I was double-charged $149.00 two days ago and want a refund immediately.",
        "days_since_purchase": 2,
        "amount_paid": 149.00,
        "triage": None,
        "calculated_refund": 0.0,
        "refund_amount": 0.0,
        "requires_human_approval": False,
        "human_review": None,
        "action_taken": "",
        "audit_log": [],
    }

    config = {"configurable": {"thread_id": initial_state["ticket_id"]}}

    print("=== Step 1: Invoking Workflow ===")
    state_snapshot = app.invoke(initial_state, config=config)

    if "__interrupt__" in state_snapshot:
        interrupt_info = state_snapshot["__interrupt__"][0].value
        print("\n=== Step 2: Execution Paused at HITL Interrupt ===")
        print(json.dumps(interrupt_info, indent=2))

        print("\n=== Step 3: Resuming with Human Approval ===")
        final_state = app.invoke(
            Command(
                resume={
                    "approved": True,
                    "reviewer_id": "finance_lead_01",
                    "notes": "Verified duplicate Stripe charge in billing dashboard.",
                }
            ),
            config=config,
        )
    else:
        final_state = state_snapshot

    print("\n=== Final Deterministic Workflow State ===")
    print(json.dumps(final_state, indent=2))


if __name__ == "__main__":
    run_demo()
