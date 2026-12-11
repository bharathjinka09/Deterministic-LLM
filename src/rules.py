import os


def get_high_value_threshold() -> float:
    return float(os.environ.get("HIGH_VALUE_REFUND_THRESHOLD", "100.00"))


def calculate_refund_policy(days_since_purchase: int, amount_paid: float) -> float:
    """
    100% deterministic financial calculation. Never delegated to the LLM.
    - <= 14 days: 100% refund
    - 15 to 30 days: 50% refund
    - > 30 days: 0% refund
    """
    if amount_paid <= 0 or days_since_purchase < 0:
        return 0.0
    if days_since_purchase <= 14:
        return round(amount_paid, 2)
    if days_since_purchase <= 30:
        return round(amount_paid * 0.5, 2)
    return 0.0


def requires_hitl_approval(refund_amount: float, threshold: float | None = None) -> bool:
    """Deterministic gate determining if a refund requires human sign-off."""
    limit = get_high_value_threshold() if threshold is None else threshold
    return refund_amount > limit
