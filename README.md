# Deterministic LLM Workflow (LangGraph + Instructor + HITL)

A production-ready template demonstrating how to wrap inherently probabilistic LLMs inside deterministic software architectures using **LangGraph** (stateful graphs with SQLite checkpointing, conditional routing, and Human-in-the-Loop `interrupt` gates) and **Instructor** (strict Pydantic schema validation, automatic retries, and constrained decoding).

## Architecture Overview

1. **Bounded Inference (`src/llm_client.py`)**: Uses `instructor` with `temperature=0.0` and `seed=42` to enforce strict Pydantic models (`TicketTriage`) with automatic validation retries and `system_fingerprint` auditing.
2. **Pure Code Business Logic (`src/rules.py`)**: Isolates financial math, eligibility policies, high-value thresholds, and queue routing in deterministic Python functions—never inside prompts.
3. **Deterministic State Machine & HITL Interrupts (`src/graph.py`)**:
   - Uses `LangGraph` with explicit `TypedDict` state and SQLite checkpointing (`SqliteSaver`).
   - Refunds exceeding `HIGH_VALUE_REFUND_THRESHOLD` (default `$100.00`) automatically pause via `langgraph.types.interrupt()` before execution.
   - Execution resumes deterministically via `Command(resume=...)` once a human reviewer approves or rejects the payout.
4. **Unit Testing (`tests/test_workflow.py`)**: Verifies deterministic routing, refund math, HITL interrupt pausing, and resume approval/rejection without live API calls.

## Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Add your OPENAI_API_KEY in .env

# 4. Run the workflow (demonstrates HITL interrupt & resume)
python -m src.main

# 5. Run deterministic unit tests
pytest -v
```
