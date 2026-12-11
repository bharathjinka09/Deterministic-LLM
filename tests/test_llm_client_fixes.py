"""
Tests demonstrating the fixes applied to llm_client.py
"""
import os
import pytest
from unittest.mock import patch, MagicMock
from openai import OpenAIError

from src.llm_client import get_instructor_client, classify_ticket
from src.schemas import TicketCategory, TicketTriage


class TestGetInstructorClient:
    """Test get_instructor_client error handling"""

    def test_missing_api_key_raises_error(self):
        """Should raise ValueError with helpful message when OPENAI_API_KEY is missing"""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="OPENAI_API_KEY environment variable is not set"):
                get_instructor_client()

    @patch("src.llm_client.OpenAI")
    def test_valid_api_key_succeeds(self, mock_openai):
        """Should successfully create client when OPENAI_API_KEY is set"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}):
            with patch("src.llm_client.instructor.from_openai") as mock_instructor:
                mock_instructor.return_value = MagicMock()
                result = get_instructor_client()
                assert result is not None
                mock_openai.assert_called_once_with(api_key="sk-test-key")


class TestClassifyTicket:
    """Test classify_ticket error handling and robustness"""

    def test_empty_ticket_raises_error(self):
        """Should raise ValueError for empty or whitespace-only ticket_text"""
        with pytest.raises(ValueError, match="cannot be empty"):
            classify_ticket("")
        
        with pytest.raises(ValueError, match="cannot be empty"):
            classify_ticket("   ")

    def test_missing_api_key_in_classify_ticket(self):
        """Should raise ValueError when OPENAI_API_KEY is missing during classification"""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="OPENAI_API_KEY environment variable is not set"):
                classify_ticket("test ticket")

    @patch("src.llm_client.get_instructor_client")
    def test_api_error_handling(self, mock_get_client):
        """Should catch and re-raise OpenAI API errors with logging"""
        mock_client = MagicMock()
        mock_client.chat.completions.create_with_completion.side_effect = OpenAIError("API rate limit exceeded")
        mock_get_client.return_value = mock_client

        with pytest.raises(OpenAIError, match="API rate limit exceeded"):
            classify_ticket("test ticket")

    @patch("src.llm_client.get_instructor_client")
    def test_fingerprint_none_handling(self, mock_get_client):
        """Should handle None fingerprint gracefully and return Optional[str]"""
        mock_client = MagicMock()
        mock_triage = TicketTriage(
            category=TicketCategory.BILLING,
            urgency_score=2,
            requires_refund_calculation=True,
            reasoning_summary="Customer wants refund",
        )
        mock_completion = MagicMock()
        # Simulate missing system_fingerprint
        mock_completion.system_fingerprint = None
        
        mock_client.chat.completions.create_with_completion.return_value = (
            mock_triage,
            mock_completion,
        )
        mock_get_client.return_value = mock_client

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            triage, fingerprint = classify_ticket("test ticket")
            assert triage is not None
            assert fingerprint is None  # Should be None, not "unknown"

    @patch("src.llm_client.get_instructor_client")
    def test_fingerprint_success_handling(self, mock_get_client):
        """Should properly extract and return fingerprint when present"""
        mock_client = MagicMock()
        mock_triage = TicketTriage(
            category=TicketCategory.BILLING,
            urgency_score=2,
            requires_refund_calculation=True,
            reasoning_summary="Customer wants refund",
        )
        mock_completion = MagicMock()
        mock_completion.system_fingerprint = "fp_1234567890abcdef"
        
        mock_client.chat.completions.create_with_completion.return_value = (
            mock_triage,
            mock_completion,
        )
        mock_get_client.return_value = mock_client

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            triage, fingerprint = classify_ticket("test ticket")
            assert triage is not None
            assert fingerprint == "fp_1234567890abcdef"

    @patch("src.llm_client.get_instructor_client")
    def test_configurable_max_retries(self, mock_get_client):
        """Should use LLM_MAX_RETRIES environment variable if set"""
        mock_client = MagicMock()
        mock_triage = TicketTriage(
            category=TicketCategory.BILLING,
            urgency_score=2,
            requires_refund_calculation=True,
            reasoning_summary="Customer wants refund",
        )
        mock_completion = MagicMock()
        mock_completion.system_fingerprint = "fp_test"
        
        mock_client.chat.completions.create_with_completion.return_value = (
            mock_triage,
            mock_completion,
        )
        mock_get_client.return_value = mock_client

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test", "LLM_MAX_RETRIES": "5"}):
            classify_ticket("test ticket")
            
            # Verify max_retries=5 was passed to the API call
            call_kwargs = mock_client.chat.completions.create_with_completion.call_args[1]
            assert call_kwargs["max_retries"] == 5

    @patch("src.llm_client.get_instructor_client")
    def test_configurable_model_and_seed(self, mock_get_client):
        """Should use OPENAI_MODEL and LLM_SEED environment variables if set"""
        mock_client = MagicMock()
        mock_triage = TicketTriage(
            category=TicketCategory.BILLING,
            urgency_score=2,
            requires_refund_calculation=True,
            reasoning_summary="Customer wants refund",
        )
        mock_completion = MagicMock()
        mock_completion.system_fingerprint = "fp_test"
        
        mock_client.chat.completions.create_with_completion.return_value = (
            mock_triage,
            mock_completion,
        )
        mock_get_client.return_value = mock_client

        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_MODEL": "gpt-4",
            "LLM_SEED": "999",
        }):
            classify_ticket("test ticket")
            
            call_kwargs = mock_client.chat.completions.create_with_completion.call_args[1]
            assert call_kwargs["model"] == "gpt-4"
            assert call_kwargs["seed"] == 999
