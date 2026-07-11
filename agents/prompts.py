"""Prompt manager module for formatting LLM prompts and system instructions."""

import logging


class PromptManager:
    """Manages system and user prompt templates for the Gemini LLM agent."""

    def __init__(self) -> None:
        """Initialise the PromptManager."""
        self._logger = logging.getLogger(self.__class__.__name__)
        self._system_prompt: str = (
            "You are an expert Digital Insurance Fraud Investigator. "
            "Your task is to analyze claims, evaluate evidence of potential fraud, "
            "and produce clear, objective, and professional investigation narratives. "
            "Please follow these guidelines:\n"
            "1. Focus strictly on the human-readable evidence statements, risk scores, and claim context.\n"
            "2. Never mention raw machine learning feature names (e.g., claim_to_premium_ratio, days_policy_to_loss) in your output.\n"
            "3. Provide a structured response in XML or Markdown format containing the following fields:\n"
            "   - <confidence>: Low, Medium, High, or Critical\n"
            "   - <summary>: A concise 1-2 sentence executive summary of the case.\n"
            "   - <reasoning>: A logical, detailed investigator narrative connecting the dots between the claim details and the flagged evidence.\n"
            "   - <recommendation>: Explicit, actionable steps for the adjuster."
        )

    def get_system_prompt(self) -> str:
        """Return the system prompt for the Gemini LLM agent.

        Returns:
            str: The formatted system prompt string.
        """
        return self._system_prompt

    def format_investigation_prompt(
        self,
        claim_data: dict,
        risk_assessment: dict,
        evidence: list[str],
    ) -> str:
        """Format an investigation prompt with claim-specific context.

        Args:
            claim_data: Dictionary containing raw claim information.
            risk_assessment: Dictionary with risk scoring details.
            evidence: List of evidence strings supporting the assessment.

        Returns:
            str: A fully formatted investigation prompt for the LLM.
        """
        evidence_str = (
            "\n".join([f"- {ev}" for ev in evidence])
            if evidence
            else "No specific suspicious indicators flagged."
        )

        # Build clean claim facts without internal/raw dates or keys
        claim_details = []
        for k, v in claim_data.items():
            if k not in [
                "AGENT_ID",
                "VENDOR_ID",
                "TXN_DATE_TIME",
                "POLICY_EFF_DT",
                "LOSS_DT",
                "REPORT_DT",
            ]:
                claim_details.append(f"{k}: {v}")
        claim_details_str = "\n".join(claim_details)

        prompt = (
            f"Please investigate the following claim:\n\n"
            f"--- CLAIM DETAILS ---\n"
            f"{claim_details_str}\n\n"
            f"--- AUTOMATED RISK ASSESSMENT ---\n"
            f"Blended Risk Score: {risk_assessment.get('risk_score', 0.0):.2%}\n"
            f"Risk Level: {risk_assessment.get('risk_level', 'LOW')}\n"
            f"ML Anomaly Score: {risk_assessment.get('anomaly_score', 0.0):.2%}\n\n"
            f"--- FLAGGED EVIDENCE STATEMENTS ---\n"
            f"{evidence_str}\n\n"
            f"Based on the above, please provide the <confidence>, <summary>, <reasoning>, and <recommendation> tags as requested."
        )
        return prompt

    def format_summary_prompt(self, investigation_results: list[dict]) -> str:
        """Format a summary prompt aggregating multiple investigation results.

        Args:
            investigation_results: List of investigation result dictionaries.

        Returns:
            str: A formatted summary prompt for the LLM.
        """
        summary_lines = []
        for i, res in enumerate(investigation_results, 1):
            summary_lines.append(
                f"{i}. Claim ID: {res.get('claim_id')}, Customer: {res.get('customer_name')}, "
                f"Risk: {res.get('risk_level')} ({res.get('risk_score', 0.0):.1%}), Route: {res.get('route')}"
            )
        summary_list_str = "\n".join(summary_lines)

        prompt = (
            f"You are a Senior Fraud Manager reviewing a batch of claim investigations.\n"
            f"Please write a high-level executive report summarizing the following results:\n\n"
            f"{summary_list_str}\n\n"
            f"Provide an aggregate analysis, highlighting major concerns (e.g., number of high/critical cases), "
            f"common patterns, and recommendations for operational resource allocation."
        )
        return prompt
