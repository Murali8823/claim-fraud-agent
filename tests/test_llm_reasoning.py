"""Tests for the LLMReasoningAgent module."""

import os
import pytest

from agents.llm_reasoning import LLMReasoningAgent
from core.exceptions import LLMReasoningError


class TestLLMReasoningAgent:
    """Test suite for LLMReasoningAgent."""

    @pytest.fixture
    def mock_agent(self) -> LLMReasoningAgent:
        """Fixture to provide a LLMReasoningAgent in mock mode."""
        os.environ["MOCK_LLM"] = "1"
        agent = LLMReasoningAgent(api_key=None)
        return agent

    def test_mock_narrative_generation(self, mock_agent: LLMReasoningAgent) -> None:
        """Test that the agent in mock mode returns structured dict of correct fields."""
        claim_data = {"CUSTOMER_NAME": "John Doe", "CLAIM_AMOUNT": 5000}
        risk_assessment = {
            "risk_score": 0.85,
            "risk_level": "CRITICAL",
            "anomaly_score": 0.9,
        }
        evidence = [
            "Claim amount exceeds premium by 10.0x",
            "Incident occurred late at night (02:00)",
        ]

        result = mock_agent.generate_narrative(claim_data, risk_assessment, evidence)

        assert isinstance(result, dict)
        assert result["confidence"] == "CRITICAL"
        assert "MOCK REPORT" in result["summary"]
        assert "simulated investigation narrative" in result["reasoning"]
        assert "validation of policyholder" in result["recommendation"].lower()
        assert "raw_response" in result

    def test_parse_response_xml_tags(self, mock_agent: LLMReasoningAgent) -> None:
        """Test parsing of a structured XML response from LLM."""
        raw_llm_output = (
            "Some introductory text\n"
            "<confidence>HIGH</confidence>\n"
            "<summary>Summary sentence here.</summary>\n"
            "<reasoning>Detailed reasoning narrative.\nLine 2.</reasoning>\n"
            "<recommendation>Verify vendor invoice details.</recommendation>\n"
            "Footer text"
        )
        parsed = mock_agent.parse_response(raw_llm_output)

        assert parsed["confidence"] == "HIGH"
        assert parsed["summary"] == "Summary sentence here."
        assert parsed["reasoning"] == "Detailed reasoning narrative.\nLine 2."
        assert parsed["recommendation"] == "Verify vendor invoice details."
        assert parsed["raw_response"] == raw_llm_output

    def test_parse_response_missing_tags_fallback(
        self, mock_agent: LLMReasoningAgent
    ) -> None:
        """Test parsing fallback behavior when tags are missing."""
        raw_llm_output = "No tags here, just general text description."
        parsed = mock_agent.parse_response(raw_llm_output)

        assert parsed["confidence"] == "MEDIUM"  # fallback default
        assert parsed["summary"] == ""  # fallback empty
        assert (
            parsed["reasoning"] == "No tags here, just general text description."
        )  # fallback uses raw text
        assert "adjuster to review" in parsed["recommendation"].lower()

    def test_execute_interface(self, mock_agent: LLMReasoningAgent) -> None:
        """Test that the execute method routes correctly."""
        claim_data = {"CUSTOMER_NAME": "Jane Doe", "CLAIM_AMOUNT": 1000}
        risk_assessment = {
            "risk_score": 0.1,
            "risk_level": "LOW",
            "anomaly_score": 0.05,
        }
        evidence = []

        result_direct = mock_agent.generate_narrative(
            claim_data, risk_assessment, evidence
        )
        result_execute = mock_agent.execute(claim_data, risk_assessment, evidence)

        assert result_direct["confidence"] == result_execute["confidence"]
        assert result_direct["summary"] == result_execute["summary"]
        assert result_direct["reasoning"] == result_execute["reasoning"]
