"""Report generator module for producing structured claims fraud investigation reports."""

from pathlib import Path
import logging
import json
from datetime import datetime
from typing import Any

from core.tool import Tool
from core.exceptions import FraudAgentError


class ReportGenerationError(FraudAgentError):
    """Raised when report generation fails due to invalid data or I/O errors."""


class ReportGenerator(Tool):
    """Generates structured investigation reports in JSON and Markdown formats."""

    def __init__(self, output_dir: Path = Path("reports/output")) -> None:
        """Initialise the ReportGenerator.

        Args:
            output_dir: Path to directory where reports will be saved on disk.
        """
        super().__init__()
        self._output_dir = Path(output_dir)
        self._logger = logging.getLogger(self.__class__.__name__)

    def generate_json_report(self, investigation: Any) -> dict:
        """Generate a JSON-serialisable report dictionary from an investigation.

        Args:
            investigation: The completed investigation result (InvestigationResult).

        Returns:
            dict: A dictionary representation suitable for JSON export.

        Raises:
            ReportGenerationError: If required fields are missing from the investigation.
        """
        try:
            return {
                "claim_id": getattr(investigation, "claim_id"),
                "customer_name": getattr(investigation, "customer_name"),
                "risk_score": float(getattr(investigation, "risk_score")),
                "risk_level": getattr(investigation, "risk_level"),
                "anomaly_score": float(getattr(investigation, "anomaly_score")),
                "evidence": list(getattr(investigation, "evidence")),
                "recommendation": getattr(investigation, "recommendation"),
                "agent_narrative": getattr(investigation, "agent_narrative"),
                "timestamp": datetime.now().isoformat(),
            }
        except AttributeError as exc:
            self._logger.error("Invalid investigation object structure: %s", exc)
            raise ReportGenerationError(
                f"Failed to generate JSON report: investigation is missing fields: {exc}"
            ) from exc

    def generate_markdown_report(self, investigation: Any) -> str:
        """Generate a human-readable Markdown report from an investigation.

        Args:
            investigation: The completed investigation result (InvestigationResult).

        Returns:
            str: A Markdown-formatted report string.

        Raises:
            ReportGenerationError: If generation fails.
        """
        try:
            claim_id = getattr(investigation, "claim_id")
            customer_name = getattr(investigation, "customer_name")
            risk_score = float(getattr(investigation, "risk_score"))
            risk_level = getattr(investigation, "risk_level")
            anomaly_score = float(getattr(investigation, "anomaly_score"))
            evidence = list(getattr(investigation, "evidence"))
            recommendation = getattr(investigation, "recommendation")
            agent_narrative = getattr(investigation, "agent_narrative")

            evidence_bullets = (
                "\n".join([f"- {ev}" for ev in evidence])
                if evidence
                else "- No suspicious indicators were flagged by automated rules."
            )

            date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Determine risk alert callout style based on risk level
            if risk_level == "LOW":
                badge = "🟢 LOW RISK"
            elif risk_level == "MEDIUM":
                badge = "🟡 MEDIUM RISK"
            elif risk_level == "HIGH":
                badge = "🟠 HIGH RISK"
            else:
                badge = "🔴 CRITICAL RISK"

            markdown_report = (
                f"# Fraud Investigation Report\n\n"
                f"### CASE: Claim {claim_id}\n"
                f"Generated on: `{date_str}`\n\n"
                f"--- \n\n"
                f"## 📋 Executive Assessment\n"
                f"- **Customer Name**: {customer_name}\n"
                f"- **Risk Classification**: **{badge}**\n"
                f"- **Blended Risk Score**: `{risk_score:.2%}`\n"
                f"- **ML Anomaly Score**: `{anomaly_score:.2%}`\n\n"
                f"## 🔍 Flagged Evidence\n"
                f"{evidence_bullets}\n\n"
                f"## ✍️ Investigator Narrative\n"
                f"{agent_narrative}\n\n"
                f"## 📌 Action Recommendation\n"
                f"> **{recommendation}**\n\n"
                f"--- \n"
                f"*PS079 Insurance Fraud Claims Agent* \n"
            )
            return markdown_report

        except Exception as exc:
            self._logger.error("Failed to generate Markdown report: %s", exc)
            raise ReportGenerationError(f"Markdown report generation failed: {exc}") from exc

    def generate_batch_report(self, investigations: list) -> str:
        """Generate a combined Markdown report for multiple investigations.

        Args:
            investigations: List of InvestigationResult objects.

        Returns:
            str: A single Markdown string covering all investigations.

        Raises:
            ReportGenerationError: If batch aggregation fails.
        """
        if not investigations:
            return "# Fraud Investigation Batch Report\n\nNo claims processed in this batch."

        try:
            total_cases = len(investigations)
            low_count = sum(1 for inv in investigations if getattr(inv, "risk_level") == "LOW")
            medium_count = sum(1 for inv in investigations if getattr(inv, "risk_level") == "MEDIUM")
            high_count = sum(1 for inv in investigations if getattr(inv, "risk_level") == "HIGH")
            critical_count = sum(
                1 for inv in investigations if getattr(inv, "risk_level") == "CRITICAL"
            )

            date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Create tabular format of claims summary
            table_rows = []
            for inv in investigations:
                claim_id = getattr(inv, "claim_id")
                cust = getattr(inv, "customer_name")
                level = getattr(inv, "risk_level")
                score = float(getattr(inv, "risk_score"))
                rec = getattr(inv, "recommendation")
                table_rows.append(f"| {claim_id} | {cust} | {level} | {score:.2%} | {rec} |")

            table_str = "\n".join(table_rows)

            markdown_report = (
                f"# Batch Claims Fraud Investigation Report\n\n"
                f"Generated on: `{date_str}`\n\n"
                f"## 📊 Batch Analytics Overview\n"
                f"- **Total Claims Investigated**: {total_cases}\n"
                f"- **🟢 Low Risk**: {low_count}\n"
                f"- **🟡 Medium Risk**: {medium_count}\n"
                f"- ** 🟠 High Risk**: {high_count}\n"
                f"- **🔴 Critical Risk**: {critical_count}\n\n"
                f"## 🔎 Case Inventory Summary Table\n"
                f"| Claim ID | Customer | Risk Level | Blended Score | Action Recommendation |\n"
                f"| --- | --- | --- | --- | --- |\n"
                f"{table_str}\n\n"
                f"--- \n"
                f"*PS079 Insurance Fraud Claims Agent* \n"
            )
            return markdown_report

        except Exception as exc:
            self._logger.error("Failed to generate batch report: %s", exc)
            raise ReportGenerationError(f"Batch report generation failed: {exc}") from exc

    def save_report(self, content: str, filename: str) -> Path:
        """Persist report content to disk.

        Args:
            content: The report text to write.
            filename: Target filename (relative to output_dir).

        Returns:
            Path: The absolute path of the saved report file.

        Raises:
            ReportGenerationError: If saving the report encounters I/O errors.
        """
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            report_path = self._output_dir / filename

            with report_path.open("w", encoding="utf-8") as f:
                f.write(content)

            self._logger.info("Report saved successfully at %s", report_path)
            return report_path.resolve()

        except Exception as exc:
            self._logger.error("Failed to save report: %s", exc)
            raise ReportGenerationError(f"Failed to write report to disk: {exc}") from exc

    def execute(self, data: Any, format: str = "markdown", filename: str | None = None) -> Any:
        """Execute the report generator.

        Args:
            data: Single investigation result or list of results.
            format: Output format ('markdown', 'json', 'batch').
            filename: Optional filename to save output to disk.

        Returns:
            Any: The report content (dict for JSON, str for Markdown).
        """
        if format == "json":
            content = self.generate_json_report(data)
            if filename:
                self.save_report(json.dumps(content, indent=4), filename)
            return content
        elif format == "batch":
            content = self.generate_batch_report(data)
            if filename:
                self.save_report(content, filename)
            return content
        else:
            content = self.generate_markdown_report(data)
            if filename:
                self.save_report(content, filename)
            return content
