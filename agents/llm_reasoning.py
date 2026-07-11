"""LLM reasoning agent module using the Gemini API to analyze claim fraud risk."""

import logging
import os
import re
from typing import Any

import google.generativeai as genai

from core.tool import Tool
from core.exceptions import LLMReasoningError
from agents.prompts import PromptManager


class LLMReasoningAgent(Tool):
    """Interfaces with the Gemini API to generate fraud narrative reports and reasoning."""

    def __init__(self, api_key: str | None = None, model_name: str = "gemini-1.5-flash") -> None:
        """Initialise the LLMReasoningAgent.

        Args:
            api_key: Optional Gemini API key. If not provided, it is read from the
                     GEMINI_API_KEY environment variable.
            model_name: The Gemini model identifier to use (default: gemini-1.5-flash).
        """
        super().__init__()
        self._logger = logging.getLogger(self.__class__.__name__)
        self._model_name = model_name
        self._prompt_manager = PromptManager()

        # Resolve API key
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self._api_key:
            self._logger.warning(
                "GEMINI_API_KEY is not set. LLMReasoningAgent will run in MOCK mode."
            )
        else:
            try:
                genai.configure(api_key=self._api_key)
                self._logger.info("Gemini API client configured successfully")
            except Exception as e:
                self._logger.error("Failed to configure Gemini API client: %s", e)

    def generate_narrative(
        self,
        claim_data: dict[str, Any],
        risk_assessment: dict[str, Any],
        evidence: list[str],
    ) -> dict[str, str]:
        """Generate a structured fraud investigation narrative from claim details and evidence.

        Args:
            claim_data: Dictionary of raw claim attributes.
            risk_assessment: Dictionary containing score and level keys.
            evidence: List of human-readable evidence statements.

        Returns:
            dict[str, str]: Structured dictionary containing:
                            - confidence: LLM assessed fraud confidence level
                            - summary: Concise executive summary
                            - reasoning: In-depth narrative explanation
                            - recommendation: Actionable adjuster advice
                            - raw_response: Full string output from Gemini

        Raises:
            LLMReasoningError: If prompt formatting or API generation fails.
        """
        try:
            # 1. Format the user prompt
            user_prompt = self._prompt_manager.format_investigation_prompt(
                claim_data, risk_assessment, evidence
            )
            system_prompt = self._prompt_manager.get_system_prompt()

            # 2. Check if we should execute in MOCK mode
            if not self._api_key or os.environ.get("MOCK_LLM") == "1":
                self._logger.debug("Generating mock LLM narrative response")
                return self._generate_mock_response(risk_assessment, evidence)

            # 3. Call Generative Model
            self._logger.info("Sending prompt to Gemini model: %s", self._model_name)
            model = genai.GenerativeModel(
                model_name=self._model_name,
                system_instruction=system_prompt,
            )

            response = model.generate_content(user_prompt)
            raw_text = response.text

            # 4. Parse output tags
            parsed = self.parse_response(raw_text)
            self._logger.info("Narrative report generated successfully via Gemini API")
            return parsed

        except Exception as exc:
            self._logger.error("Failed to generate LLM narrative: %s", exc)
            raise LLMReasoningError(f"LLM reasoning generation failed: {exc}") from exc

    def parse_response(self, text: str) -> dict[str, str]:
        """Extract structured tags from the raw Gemini response.

        Args:
            text: Raw string response from the LLM.

        Returns:
            dict[str, str]: Parsed fields.
        """
        confidence = self._parse_tag(text, "confidence")
        summary = self._parse_tag(text, "summary")
        reasoning = self._parse_tag(text, "reasoning")
        recommendation = self._parse_tag(text, "recommendation")

        # Fallbacks if tags are missing or model didn't format output as XML
        if not reasoning:
            reasoning = text.strip()
        if not confidence:
            confidence = "MEDIUM"
        if not recommendation:
            recommendation = "Adjuster to review the flagged evidence dossier."

        return {
            "confidence": confidence,
            "summary": summary,
            "reasoning": reasoning,
            "recommendation": recommendation,
            "raw_response": text,
        }

    def _parse_tag(self, text: str, tag: str) -> str:
        """Regex helper to parse contents of XML/HTML style tags."""
        pattern = f"<{tag}>(.*?)</{tag}>"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""

    def _generate_mock_response(
        self, risk_assessment: dict[str, Any], evidence: list[str]
    ) -> dict[str, str]:
        """Generate a simulated response matching the standard schema for tests/mocks."""
        level = risk_assessment.get("risk_level", "LOW")
        evidence_str = "; ".join(evidence) if evidence else "No warnings flagged."

        mock_text = (
            f"<confidence>{level}</confidence>\n"
            f"<summary>MOCK REPORT: Automated review conducted. Claim classified as {level} risk.</summary>\n"
            f"<reasoning>This is a simulated investigation narrative for claim evaluation. "
            f"The system processed the following evidence: {evidence_str}. The model anomaly score "
            f"was calculated at {risk_assessment.get('anomaly_score', 0.0):.1%}.</reasoning>\n"
            f"<recommendation>Conduct routine validation of policyholder claims history.</recommendation>"
        )
        return self.parse_response(mock_text)

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the reasoning agent.

        Delegates to `generate_narrative`.
        """
        return self.generate_narrative(*args, **kwargs)
