from enum import Enum
from typing import Optional, TypedDict
from pydantic import BaseModel, Field


class TicketCategory(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"


class TicketTriage(BaseModel):
    """Strict Pydantic schema enforced via Instructor constrained decoding."""

    category: TicketCategory = Field(
        description="Primary category of the support request."
    )
    urgency_score: int = Field(
        ge=1,
        le=5,
        description="Urgency score from 1 (low) to 5 (critical outage/security).",
    )
    requires_refund_calculation: bool = Field(
        description="True ONLY if the customer explicitly requests a refund or credit."
    )
    reasoning_summary: str = Field(
        max_length=200,
        description="Concise 1-sentence factual summary of the customer's issue.",
    )


class HumanReviewDecision(BaseModel):
    """Validated human review payload passed when resuming an interrupted graph."""

    approved: bool
    reviewer_id: str = Field(min_length=1)
    notes: str = ""


class WorkflowState(TypedDict):
    """Deterministic state passed across LangGraph nodes."""

    ticket_id: str
    ticket_text: str
    days_since_purchase: int
    amount_paid: float
    triage: Optional[dict]
    calculated_refund: float
    refund_amount: float
    requires_human_approval: bool
    human_review: Optional[dict]
    action_taken: str
    audit_log: list[str]
