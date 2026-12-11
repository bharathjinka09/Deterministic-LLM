import logging
import os
from typing import Optional

import instructor
from openai import OpenAI, OpenAIError
from src.schemas import TicketTriage

logger = logging.getLogger(__name__)


def get_instructor_client() -> instructor.Instructor:
    """
    Initializes and returns an Instructor-wrapped OpenAI client.
    
    Raises:
        ValueError: If OPENAI_API_KEY environment variable is not set.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "Please configure it in your .env file or environment."
        )
    raw_client = OpenAI(api_key=api_key)
    return instructor.from_openai(raw_client)


def classify_ticket(ticket_text: str) -> tuple[TicketTriage, Optional[str]]:
    """
    Runs a bounded, low-variance LLM call via Instructor.
    Returns both the validated Pydantic model and the system fingerprint for auditing.
    
    Args:
        ticket_text: The raw support ticket text to classify.
    
    Returns:
        A tuple of (TicketTriage validated model, system_fingerprint for determinism auditing).
        system_fingerprint may be None if not provided by the API.
    
    Raises:
        ValueError: If required environment variables are missing.
        OpenAIError: If the API call fails after retries.
        instructor.ValidationError: If Pydantic validation fails despite retries.
    """
    if not ticket_text or not ticket_text.strip():
        raise ValueError("ticket_text cannot be empty.")
    
    try:
        client = get_instructor_client()
    except ValueError as e:
        logger.error(f"Failed to initialize Instructor client: {e}")
        raise

    model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    seed = int(os.environ.get("LLM_SEED", "42"))
    max_retries = int(os.environ.get("LLM_MAX_RETRIES", "2"))

    logger.debug(
        f"Classifying ticket with model={model_name}, seed={seed}, max_retries={max_retries}"
    )

    try:
        triage, raw_completion = client.chat.completions.create_with_completion(
            model=model_name,
            temperature=0.0,
            seed=seed,
            max_retries=max_retries,
            response_model=TicketTriage,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict support ticket classifier. "
                        "Extract structured metadata strictly from the user text. Do not assume or hallucinate."
                    ),
                },
                {"role": "user", "content": ticket_text},
            ],
        )
    except OpenAIError as e:
        logger.error(f"OpenAI API error during ticket classification: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during ticket classification: {e}")
        raise

    fingerprint = getattr(raw_completion, "system_fingerprint", None)
    if fingerprint:
        logger.info(f"Ticket classified successfully. Fingerprint: {fingerprint}")
    else:
        logger.warning("system_fingerprint not provided by API (non-deterministic response)")

    return triage, fingerprint
